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


# --- Track 1A: Feeder Closure, Dead Subspace Peel, Local Refinement, Tail-KL, Prenorm, 2A/2B ---


def test_track1a_residual_local_refinement_offset_and_tie_argmax():
    """Case 1d (residual refinement + offset domain + nullable) and Case 1a (residual + tie-tolerant argmax)."""
    from tga_algzoo.decompile.ledger import LedgerStream
    from tga_algzoo.decompile.ledger.local import _lift_local_banks

    B, T, d, C = 64, 4, 8, 4
    vs = B // 2
    rng = np.random.default_rng(1101)
    W_U = np.zeros((C, d), dtype=np.float64)
    W_U[:, :C] = np.eye(C, dtype=np.float64) * 3.0
    G_U = W_U.T @ W_U
    wu_rms_col = float(np.sqrt(np.trace(G_U) / d))
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    lst = asm.Listing(
        arch="btga", n=T, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=8, out=C,
        embed=np.zeros((8, d), dtype=np.float32), pos=None, layers=[ly],
        reads=W_U.astype(np.float32),
    )
    lst.routing_block_size = 0
    cfg = DecompileConfig()

    # 1. Case 1d residual-aware offset domain (s1 in 4..7 with 'none -> class 3, domain=8 > C=4)
    cls_true = rng.integers(0, C, size=(B, T))
    is_none = rng.random((B, T)) < 0.15
    s1_sym = np.where(is_none, 0.0, (cls_true + 4).astype(np.float64))
    tgt_eff = np.where(is_none, C - 1, cls_true)
    # s1.delta gives correct logit ONLY for classes {0, 1}; delta_mlp alone gives only {2, 3}; their SUM is 100% exact!
    oh_tgt = np.eye(C, dtype=np.float64)[tgt_eff]
    d_s1 = np.zeros((B, T, d), dtype=np.float64)
    d_s1[:, :, :2] = oh_tgt[:, :, :2] * 2.0
    d_mlp = np.zeros((B, T, d), dtype=np.float64)
    d_mlp[:, :, 2:4] = oh_tgt[:, :, 2:4] * 2.0
    d_mlp[:, :, 0] -= 0.2  # slight shift so isolated d_mlp argmax != tgt_eff on classes 0..1
    ledger_1d = {
        "s1": LedgerStream(
            name="s1", kind="int", expr="s1", delta=d_s1.astype(np.float32),
            sym=s1_sym, domain=8, is_none=is_none, bank=0,
        ),
    }
    items_1d = [{
        "unit": "L0 MLP 0", "reads": ("s1",), "wd": np.array([0.0, 0.0, 1.0, 1.0, 0, 0, 0, 0], dtype=np.float64),
        "write": d_mlp, "dof": 24, "check_null_temp": False,
    }]
    banks_1d, _ = _lift_local_banks(
        lst, 0, ly, {}, items_1d, ledger_1d, W_U, G_U, wu_rms_col,
        is_final_layer=True, vs=vs, cfg=cfg,
    )
    assert len(banks_1d) == 1
    assert banks_1d[0]["kind"] == "int" and banks_1d[0]["expr"] == ["-", "s1", 4]

    # 2. Case 1a residual-aware & tie-tolerant argmax on vec stream (exact ties within 1e-4)
    vec_sym = np.zeros((B, T, C), dtype=np.float64)
    tie_pick = np.zeros((B, T), dtype=np.int64)
    for b in range(B):
        for t in range(T):
            k0 = int(rng.integers(0, C))
            k1 = (k0 + 1) % C
            vec_sym[b, t, k0] = 0.5
            if (b + t) % 2 == 0:
                # Exact tie between k0 and k1; model chooses k1 (not first index k0!)
                vec_sym[b, t, k1] = 0.5 - 1e-5
                tie_pick[b, t] = k1
            else:
                tie_pick[b, t] = k0
    oh_pick = np.eye(C, dtype=np.float64)[tie_pick]
    d_vec = np.zeros((B, T, d), dtype=np.float64)
    d_vec[:, :, :2] = oh_pick[:, :, :2] * 2.0
    d_mlp_v = np.zeros((B, T, d), dtype=np.float64)
    d_mlp_v[:, :, 2:4] = oh_pick[:, :, 2:4] * 2.0
    ledger_1a = {
        "v0": LedgerStream(
            name="v0", kind="vec", expr="v0", delta=d_vec.astype(np.float32),
            sym=vec_sym, domain=C, bank=0,
        ),
    }
    items_1a = [{
        "unit": "L0 MLP 0", "reads": ("v0",), "wd": np.array([0.0, 0.0, 1.0, 1.0, 0, 0, 0, 0], dtype=np.float64),
        "write": d_mlp_v, "dof": 24, "check_null_temp": False,
    }]
    banks_1a, _ = _lift_local_banks(
        lst, 0, ly, {}, items_1a, ledger_1a, W_U, G_U, wu_rms_col,
        is_final_layer=True, vs=vs, cfg=cfg,
    )
    assert len(banks_1a) == 1
    assert banks_1a[0]["kind"] == "int" and banks_1a[0]["expr"] == ["argmax", "v0"]


def test_track1a_bgdn_prenorm_nonconstant_wg_and_zero_val_leak():
    """`bgdn_prenorm` handles position-varying and Y_feats-fitted non-constant `W_g` with zero val leakage."""
    from tga_algzoo.decompile.ledger.types import _SubspacePatcher
    from tga_algzoo.etaoin import interp

    B, T, d, D = 80, 6, 8, 4
    vs = B // 2
    rng = np.random.default_rng(1103)
    ly = asm.Layer(
        mixer="bgdn",
        q=np.zeros((1, D, d), dtype=np.float32),
        k=np.zeros((1, D, d), dtype=np.float32),
        B=np.eye(D, dtype=np.float32)[None],
        ov=np.zeros((1, D, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        a_read=np.zeros((1, d), dtype=np.float32),
        b_read=np.zeros((1, d), dtype=np.float32),
        A_log=np.zeros((1,), dtype=np.float32),
        dt_bias=np.zeros((1,), dtype=np.float32),
        q_conv=np.zeros((1, D, 2), dtype=np.float32),
        k_conv=np.zeros((1, D, 2), dtype=np.float32),
        v_conv=np.zeros((1, D, 2), dtype=np.float32),
    )
    reads = np.eye(4, d, dtype=np.float32) * 3.0
    lst = asm.Listing(
        arch="bgdn", n=T, readout="all", causal=True, pos_embed=True,
        heads=1, head_dim=D, mlp_dim=0, d=d, vocab=None, out=4, conv_size=2,
        embed=np.zeros((1, d), dtype=np.float32), val_bias=np.zeros((d,), dtype=np.float32),
        pos=np.zeros((T, d), dtype=np.float32), layers=[ly], reads=reads,
    )
    lst.routing_block_size = 0
    x = torch.randn(B, T, generator=torch.Generator().manual_seed(1104))
    s = x.numpy().astype(np.float64)
    Y_feats = s[..., None]

    # Nonlinear RMSNorm_D in prenorm space + strongly position-varying gate g_pos (std_all ~ 0.35!)
    out_raw_h = np.zeros((B, T, D), dtype=np.float64)
    out_raw_h[:, :, 0] = 4.0 * s
    out_raw_h[:, :, 1] = 0.25  # fixed anchor makes RMSNorm_D strongly nonlinear (tanh-like saturation!)
    g_pos = np.linspace(0.05, 0.98, T, dtype=np.float64)[None, :, None]
    g_act = np.broadcast_to(g_pos, (B, T, 1)).copy()
    assert float(np.std(g_act[:vs])) > 0.25  # would previously have been rejected by std < 0.05!
    Wo_cols = np.array([[1.5, -1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(out_raw_h ** 2, axis=-1, keepdims=True) + asm.EPS)
    delta_bank = ((out_raw_h * inv_rms)[:, :, [0]] * g_act) @ Wo_cols

    base_resid = torch.as_tensor(delta_bank, dtype=torch.float32)
    base_logits = torch.nn.functional.rms_norm(base_resid, (d,), None, asm.EPS) @ torch.as_tensor(reads.T)
    base_run = interp.Run(logits=base_logits, resid={"output": base_resid}, layers=[{}], writes={}, units={})
    patcher = _SubspacePatcher(lst, x, base_run, dtype=torch.float32)

    prenorm_info = {"out_raw_h": out_raw_h, "cols": [0], "g_act": g_act, "Wo_cols": Wo_cols}
    pr = patcher.verify_bank_patch(0, "attn", delta_bank, Y_feats, np.random.default_rng(0), bgdn_prenorm=prenorm_info)
    assert pr["used_prenorm"] is True
    assert pr["subspace_r2"] > 0.99
    assert pr["causal_kl"] < 1e-4
    assert pr["ctrl_kl"] > 0.20

    # Zero val leakage: corrupting g_act[vs:] must NOT affect predictions at all!
    g_corrupt = g_act.copy()
    g_corrupt[vs:] = rng.uniform(0.0, 1.0, size=g_corrupt[vs:].shape)
    pr_cor = patcher.verify_bank_patch(
        0, "attn", delta_bank, Y_feats, np.random.default_rng(0),
        bgdn_prenorm={"out_raw_h": out_raw_h, "cols": [0], "g_act": g_corrupt, "Wo_cols": Wo_cols},
    )
    assert pr_cor["used_prenorm"] is True
    assert abs(pr_cor["causal_kl"] - pr["causal_kl"]) < 1e-6


def test_track1a_stage2a_vs_2b_handoff_blocks_low_agree_lexical_fallback(monkeypatch: pytest.MonkeyPatch):
    """Stage 2B must NOT overwrite Stage 2A when Stage 2B produces low agreement (< 0.30 or None / 0-refine)."""
    import tga_algzoo.decompile as dec_mod
    from tga_algzoo.decompile import DecompileResult

    d, V, T = 8, 6, 6
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    lst = asm.Listing(
        arch="btga", n=T, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=np.eye(V, d, dtype=np.float32), pos=None, layers=[ly],
        reads=np.eye(V, d, dtype=np.float32),
    )
    x = torch.randint(0, V, (16, T), generator=torch.Generator().manual_seed(1105))
    dummy_prog = shrdlu.Program(arch="btga", n=T, vocab=V, out=V, readout="all", body=["in"])

    def _mk(tag: str, ag: float | None, hf: float, ref: int = 2, act: float = 0.5) -> DecompileResult:
        return DecompileResult(
            program=dummy_prog, text=tag, provenance=[], eval_agree=ag, hole_fraction=hf,
            stats={
                "pass": tag, "check_issues": [], "circuits_lifted": 4, "refine_rules": ref,
                "symbolic_eval": {"symbolic_active_pos_frac": act},
            },
        )

    # Low-agreement Stage 2B (0.18, 0.29, None, or 0.33 with 0 refine_rules) must NOT overwrite Stage 2A!
    monkeypatch.setattr(dec_mod, "_lift_ledger_peel_loop", lambda *a, **kw: (_mk("ledger", None, 0.85), {}))
    for bad_res in (
        _mk("dual_lens", 0.18, 0.60, ref=3, act=1.0),
        _mk("dual_lens", 0.29, 0.60, ref=3, act=1.0),
        _mk("dual_lens", None, 0.65, ref=3, act=0.0),
        _mk("dual_lens", 0.33, 0.60, ref=0, act=0.5),
    ):
        monkeypatch.setattr(dec_mod, "_lift_dual_lens_pass", lambda *a, _r=bad_res, **kw: _r)
        out = decompile(lst, x, config=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False))
        assert out.stats["pass"] == "ledger"

    # Strong Stage 2B (agree >= 0.50) genuinely beats empty Stage 2A -> allowed!
    monkeypatch.setattr(dec_mod, "_lift_dual_lens_pass", lambda *a, **kw: _mk("dual_lens", 0.78, 0.35, ref=3, act=0.4))
    out_ok = decompile(lst, x, config=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False))
    assert out_ok.stats["pass"] == "dual_lens"


def test_track1a_dead_subspace_peel_and_scale_temp_deadness():
    """Subspace peel with causally dead `delta_perp` credits all units to `s_sym`, and dead `W_U`-null MLP is pruned."""
    d, T = 8, 6
    # Build a 1-layer scalar btga listing where:
    # - L0 OV 0.0 writes `mean(x)` along dim 0 (read by W_U) AND an orthogonal noise nuisance along dim 5 (W_U null space!)
    # - L0 MLP 0 writes ONLY into dim 6 (W_U null space, causally dead)
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 0] = 1.0
    embed[0, 1] = 0.0
    val_bias = np.zeros((d,), dtype=np.float32)
    val_bias[1] = 2.0
    reads = np.zeros((1, d), dtype=np.float32)
    reads[0, 2] = 3.0
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        gamma=np.ones((1, 2), dtype=np.float32),
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((1, 3, d), dtype=np.float32),
    )
    # OV 0.0: uniform mean of x (dim 0) -> writes into dim 2 (active W_U)
    ly.ov[0, 0, 1, 0] = 1.0
    ly.ov[0, 0, 2, 2] = 2.0
    # MLP 0: tiny write strictly in W_U null space (dim 6) -> goes to scale_temp_items and is causally dead!
    ly.mlp[0, 0, 1] = 1.0
    ly.mlp[0, 1, 1] = 1.0
    ly.mlp[0, 2, 6] = 0.01
    lst = asm.Listing(
        arch="btga", n=T, readout="last", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=1, d=d, vocab=None, out=1,
        embed=embed, val_bias=val_bias, pos=None, layers=[ly], reads=reads,
    )
    lst.routing_block_size = 0
    x = torch.randn(64, T, generator=torch.Generator().manual_seed(1107))
    res = decompile(lst, x, simplify_first=False)
    assert res.stats["check_issues"] == []
    assert res.hole_fraction == 0.0
    st_pv = [pv for pv in res.provenance if pv.get("name") == "__scale_temp__"]
    assert st_pv and st_pv[0]["kind"] == "dead" and not st_pv[0]["is_hole"]


def test_track1a_subspace_peel_dead_perp_and_transitive_closed_cone(monkeypatch: pytest.MonkeyPatch):
    """Subspace peel with causally dead `delta_perp` credits units to `s_sym`; transitive closed-cone promotes 2-hop feeders and respects open-hole boundaries."""
    from tga_algzoo.decompile.ledger import _lift_ledger_pass

    # 1. End-to-end 2-layer btga on discrete vocab=4 (`out=2`) with two statistically independent bits:
    #    dim 0 = (in >= 2), dim 3 = (in % 2 == 1). L0 OV 0.0 writes `mean(dim 0)` -> dim 2 (read by W_U),
    #    while L0 OV 0.1 writes a local `dim 3` nuisance -> dim 5 (W_U null space, 0% correlation with bit 1!).
    #    Whole-bank r2_sub < 0.50 -> enters subspace peeling -> delta_perp (dim 5) is causally dead ->
    #    all units credited to s_sym and s_res marked dead!
    d, T = 8, 6
    embed_p = np.zeros((4, d), dtype=np.float32)
    for tok_i in range(4):
        embed_p[tok_i, 0] = 1.0 if tok_i >= 2 else -1.0
        embed_p[tok_i, 1] = 10.0  # strong norm anchor so dim 5 nuisance has negligible RMSNorm effect
        embed_p[tok_i, 3] = 1.0 if (tok_i % 2) == 1 else -1.0
    reads_p = np.zeros((2, d), dtype=np.float32)
    reads_p[0, 2] = -12.0
    reads_p[1, 2] = 12.0

    def _empty_btga_layer() -> asm.Layer:
        return asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            gamma=np.ones((1, 2), dtype=np.float32),
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
        )

    ly0 = _empty_btga_layer()
    ly1 = _empty_btga_layer()
    # L0 OV 0.0 writes (frac (>= in 2)) along dim 2; L0 OV 0.1 gates on independent bit0 (dim 3) -> dim 5 (W_U null!)
    ly0.ov[0, 0, 1, 0] = 1.0
    ly0.ov[0, 0, 2, 2] = 2.0
    ly0.ov[0, 1, 0, 3] = 10.0  # independent of bit1 (in >= 2)!
    ly0.ov[0, 1, 1, 1] = 1.0
    ly0.ov[0, 1, 2, 5] = 0.15  # variance > dim 2 -> whole-bank r2 ~ 0.40 < 0.50, while W_U-null RMS impact is tiny!
    ly1.mlp[0, 0, 2] = 1e-5
    lst_peel = asm.Listing(
        arch="btga", n=T, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=4, out=2,
        embed=embed_p, pos=None, layers=[ly0, ly1], reads=reads_p,
    )
    lst_peel.routing_block_size = 0
    x_half = torch.randint(0, 4, (32, T), generator=torch.Generator().manual_seed(1109))
    x_p_disc = torch.cat([x_half, x_half ^ 1, x_half, x_half ^ 1], dim=0)  # exact 0 sample covariance between bit0 & bit1!
    import tga_algzoo.decompile.ledger as ledger_mod
    orig_ov_lift = ledger_mod._lift_btga_ov_groups

    def _pooled_ov_lift(lst_a, l_a, *args, **kwargs):
        if l_a == 0:
            return ([{
                "expr": ["frac", [">=", "in", 2]], "kind": "real", "domain": None,
                "ov_units": [(0, 0), (0, 1)], "note": "synthetic 2d bank",
            }], [])
        return orig_ov_lift(lst_a, l_a, *args, **kwargs)

    monkeypatch.setattr(ledger_mod, "_lift_btga_ov_groups", _pooled_ov_lift)
    res_p, _ = _lift_ledger_pass(
        lst_peel, x_p_disc, cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
        dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    assert res_p.hole_fraction == 0.0, f"expected dead delta_perp peel to leave 0 holes, got {res_p.provenance}"
    assert any("dead residual" in str(pv.get("notes", "")) for pv in res_p.provenance)
    assert any(pv.get("kind") == "dead" and str(pv.get("name", "")).endswith("_res") for pv in res_p.provenance)

    # 2. Transitive 2-hop closed-cone feeder promotion:
    #    L0 OV (hole) -> L0 MLP (hole) -> L1 OV (verified composite), with L0 writes in W_U null space (downstream-inactive).
    #    Case A: closed cone -> BOTH L0 OV and L0 MLP promoted to `feeder`!
    #    Case B: add an open hole L1 MLP reading L0 MLP -> NEITHER L0 OV nor L0 MLP promoted!
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 0] = 1.0
    val_bias = np.zeros((d,), dtype=np.float32)
    val_bias[1] = 2.5
    reads = np.zeros((1, d), dtype=np.float32)
    reads[0, 2] = 4.0
    x_p = torch.randn(64, T, generator=torch.Generator().manual_seed(1110))
    ly0_c = _empty_btga_layer()
    ly1_c = _empty_btga_layer()
    ly0_c.ov[0, 0, 1, 0] = 1.0
    ly0_c.ov[0, 0, 2, 5] = 0.01  # tiny write in W_U null space -> downstream-inactive
    ly0_c.mlp[0, 0, 5] = 1.0
    ly0_c.mlp[0, 1, 0] = 1.0
    ly0_c.mlp[0, 2, 6] = 0.01    # tiny write in W_U null space -> downstream-inactive
    ly1_c.ov[0, 0, 1, 0] = 1.0
    ly1_c.ov[0, 0, 2, 2] = 2.0   # verified composite writing `mean(x)` to W_U (dim 2)
    lst_cone = asm.Listing(
        arch="btga", n=T, readout="last", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=None, out=1,
        embed=embed, val_bias=val_bias, pos=None, layers=[ly0_c, ly1_c], reads=reads,
    )
    lst_cone.routing_block_size = 0

    def _cone_ov_lift(lst_a, l_a, *args, **kwargs):
        if l_a == 0:
            return ([{
                "expr": ["?", ["from", "x"], ["type", "real"]], "kind": "hole", "domain": None,
                "ov_units": [(0, 0)], "note": "L0 hole",
            }], [])
        return ([{
            "expr": ["mean", "x"], "kind": "real", "domain": None,
            "ov_units": [(0, 0)], "note": "L1 composite", "is_composite": True,
        }], [])

    orig_local_lift = ledger_mod._lift_local_banks

    def _cone_local_lift(lst_a, l_a, ly_a, l_cache_a, items_raw_a, *args, **kwargs):
        if l_a == 0 and items_raw_a:
            return ([{
                "kind": "hole", "expr": ["?", ["from", "x"], ["type", "real"]],
                "read_streams": ["x"], "units": ["L0 MLP 0"],
                "delta": items_raw_a[0]["write"], "dof": items_raw_a[0]["dof"],
                "note": "L0 mlp hole",
            }], [])
        if l_a == 1 and items_raw_a:
            return ([{
                "kind": "hole", "expr": ["?", ["from", "x"], ["type", "real"]],
                "read_streams": ["x"], "units": ["L1 MLP 0"],
                "delta": items_raw_a[0]["write"], "dof": items_raw_a[0]["dof"],
                "note": "L1 mlp open hole",
            }], [])
        return orig_local_lift(lst_a, l_a, ly_a, l_cache_a, items_raw_a, *args, **kwargs)

    monkeypatch.setattr(ledger_mod, "_lift_btga_ov_groups", _cone_ov_lift)
    monkeypatch.setattr(ledger_mod, "_lift_local_banks", _cone_local_lift)

    edges_closed = [
        {"source": "L0 OV 0.0", "target": "L0 MLP 0", "side": "gate", "share": 0.8},
        {"source": "L0 MLP 0", "target": "L1 OV 0.0", "side": "v", "share": 0.8},
    ]
    res_closed, _ = _lift_ledger_pass(
        lst_cone, x_p, cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
        dt=torch.float32, ug_edges=edges_closed, rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    feeders_c = [pv for pv in res_closed.provenance if pv.get("kind") == "feeder"]
    assert len(feeders_c) == 2, f"expected BOTH L0 OV and L0 MLP promoted via 2-hop closure, got {res_closed.provenance}"
    assert res_closed.hole_fraction == 0.0

    # Case B: add an active open hole at L1 MLP reading L0 MLP -> cone is NOT closed, neither promotes!
    ly1_c.mlp[0, 0, 6] = 1.0
    ly1_c.mlp[0, 1, 0] = 1.0
    ly1_c.mlp[0, 2, 7] = 0.05
    edges_open = edges_closed + [
        {"source": "L0 MLP 0", "target": "L1 MLP 0", "side": "gate", "share": 0.8},
    ]
    res_open, _ = _lift_ledger_pass(
        lst_cone, x_p, cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
        dt=torch.float32, ug_edges=edges_open, rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    feeders_o = [pv for pv in res_open.provenance if pv.get("kind") == "feeder"]
    assert len(feeders_o) == 0, f"open downstream hole must block upstream cone promotion, got {res_open.provenance}"


def test_track1a_scale_relative_tail_kl_gate(monkeypatch: pytest.MonkeyPatch):
    """Scale-relative tail_kl gate accepts decisive causal patches (r2>=0.70, ctrl>=5*kl) and rejects weak controls."""
    from tga_algzoo.decompile.ledger import _lift_ledger_pass
    from tga_algzoo.decompile.ledger.types import _SubspacePatcher

    lst = compile_program("(btga (n 6) (in 4) (out 4) (readout all) bidirectional ape (gather in (- (- n 1) pos)))")
    x = torch.randint(0, 4, (64, 6), generator=torch.Generator().manual_seed(1111))

    def _run_with_metrics(fake_pr: dict) -> float:
        monkeypatch.setattr(_SubspacePatcher, "verify_bank_patch", lambda self, *a, **kw: dict(fake_pr))
        res, _ = _lift_ledger_pass(
            lst, x, cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
            dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
        )
        return res.hole_fraction

    # 1. Decisive causal patch with tail_kl=3.5 > 1.0, but ctrl_kl=6x causal_kl and tail <= 0.55 * ctrl_tail -> PASSES!
    hf_pass1 = _run_with_metrics({
        "subspace_r2": 0.88, "causal_kl": 0.05, "causal_tail_kl": 3.5, "causal_r2": None,
        "agree_drop": 0.03, "mean_kl": 1.0, "mean_tail_kl": 10.0, "mean_r2": None,
        "ctrl_kl": 0.30, "ctrl_tail_kl": 8.0, "ctrl_r2": None,
        "used_prenorm": False, "used_curved": False, "bridge_extra_dof": 0,
    })
    assert hf_pass1 == 0.0

    # 2. FM1 regression: unbounded `agree_drop <= 0.02` must NEVER bypass huge `causal_tail_kl`!
    hf_fail_fm1 = _run_with_metrics({
        "subspace_r2": 0.95, "causal_kl": 0.04, "causal_tail_kl": 20.0, "causal_r2": None,
        "agree_drop": 0.0, "mean_kl": 1.0, "mean_tail_kl": 10.0, "mean_r2": None,
        "ctrl_kl": 5.0, "ctrl_tail_kl": 50.0, "ctrl_r2": None,
        "used_prenorm": False, "used_curved": False, "bridge_extra_dof": 0,
    })
    assert hf_fail_fm1 == 1.0

    # 2b. Final-layer discrete classification decisive override: r2=0.46, kl=0.059, ctrl=2.68, tail=2.34 <= 3.0 -> PASSES!
    hf_pass_fld = _run_with_metrics({
        "subspace_r2": 0.46, "causal_kl": 0.059, "causal_tail_kl": 2.34, "causal_r2": None,
        "agree_drop": 0.0, "mean_kl": 2.5, "mean_tail_kl": 10.0, "mean_r2": None,
        "ctrl_kl": 2.68, "ctrl_tail_kl": 10.2, "ctrl_r2": None,
        "used_prenorm": False, "used_curved": False, "bridge_extra_dof": 0,
    })
    assert hf_pass_fld == 0.0

    # 2c. Final-layer decisive override stays strictly bounded: tail=3.5 > 3.0 * max_causal_tail_kl -> REJECTED!
    hf_fail_fld_tail = _run_with_metrics({
        "subspace_r2": 0.46, "causal_kl": 0.059, "causal_tail_kl": 3.5, "causal_r2": None,
        "agree_drop": 0.0, "mean_kl": 2.5, "mean_tail_kl": 10.0, "mean_r2": None,
        "ctrl_kl": 2.68, "ctrl_tail_kl": 10.2, "ctrl_r2": None,
        "used_prenorm": False, "used_curved": False, "bridge_extra_dof": 0,
    })
    assert hf_fail_fld_tail == 1.0

    # 3. Weak-control / random-like candidate (ctrl_kl = 2x causal_kl < 5x) with tail_kl=3.5 -> REJECTED!
    hf_fail = _run_with_metrics({
        "subspace_r2": 0.85, "causal_kl": 0.05, "causal_tail_kl": 3.5, "causal_r2": None,
        "agree_drop": 0.01, "mean_kl": 1.0, "mean_tail_kl": 10.0, "mean_r2": None,
        "ctrl_kl": 0.10, "ctrl_tail_kl": 8.0, "ctrl_r2": None,
        "used_prenorm": False, "used_curved": False, "bridge_extra_dof": 0,
    })
    assert hf_fail == 1.0


def test_track1a_real_models_hole_reduction_and_exact_fidelity():
    """Real export/tga-algzoo models show sharp hole reductions while keeping check_issues == [] and high agree."""
    from pathlib import Path

    cases = [
        ("reverse", "export/tga-algzoo/reverse/h32_n6/seed0/simplified.etaoin", 0.0, 0.99),
        ("kv_overflow", "export/tga-algzoo/kv_overflow/h8_n21/seed0/simplified.etaoin", 0.0, 0.99),
        ("mode", "export/tga-algzoo/mode/h8_n6/seed0/simplified.etaoin", 0.0, 0.98),
        ("sort", "export/tga-algzoo/sort/h32_n6/seed0/simplified.etaoin", 0.10, 0.98),
        ("2nd_argmax", "export/tga-algzoo/2nd_argmax/h8_n5/seed4/simplified.etaoin", 0.60, 0.98),
        ("median", "export/tga-algzoo/median/h8_n5/seed3/simplified.etaoin", 1.0, 0.99),
    ]
    for task_nm, rel_path, max_hole, min_ag in cases:
        p = Path(rel_path)
        if not p.exists():
            continue
        lst = asm.parse(p.read_text())
        x, _ = sample_batch(task_nm, lst.n, 256, generator=torch.Generator().manual_seed(42), input_range=lst.vocab)
        res = decompile(lst, x, simplify_first=False)
        assert res.stats["check_issues"] == [], f"{task_nm}: {res.stats['check_issues']}\n{res.text}"
        assert res.hole_fraction <= max_hole + 1e-6, f"{task_nm}: hole={res.hole_fraction} > {max_hole}"
        assert res.eval_agree is not None and res.eval_agree >= min_ag, (
            f"{task_nm}: agree={res.eval_agree} < {min_ag}\n{res.text}"
        )
        if task_nm == "median":
            st_pv = [pv for pv in res.provenance if pv.get("name") == "__scale_temp__"]
            assert st_pv and st_pv[0]["kind"] == "dead" and not st_pv[0]["is_hole"]


def test_audit_fix_1a_structural_dl_kinds_and_hole_unit_accounting(monkeypatch: pytest.MonkeyPatch):
    """Fix 1 + Fix 2: `_STRUCTURAL_DL_KINDS` matches emitted Stage 2B kinds, and sibling holes
    sharing head-control units (`Q`/`K`) never clobber already-lifted units in `hole_units_set`."""
    import tga_algzoo.decompile as dec_mod
    import tga_algzoo.decompile.ledger as ledger_mod
    from tga_algzoo.decompile.ledger import _lift_ledger_pass
    from tga_algzoo.decompile.ledger.types import DecompileResult, _KernelInfo, _SubspacePatcher

    # 1. Stage 2B structural kind `btga-route` / `bgdn-latch` triggers takeover over empty 100%-hole ledger
    lst_t = compile_program("(btga (n 6) (in 4) (out 4) (readout all) bidirectional ape (gather in (- (- n 1) pos)))")
    x_t = torch.randint(0, 4, (32, 6), generator=torch.Generator().manual_seed(1201))
    prog_empty = shrdlu.parse_program("(btga (n 6) (in 4) (out 4) (readout all) bidirectional ape (? (from in) (type (vec out))))")
    prog_dl = shrdlu.parse_program("(btga (n 6) (in 4) (out 4) (readout all) bidirectional ape (vec-of (c out) 0.0))")
    res_ld = DecompileResult(prog_empty, shrdlu.format_program(prog_empty), [], None, 1.0, {"pass": "ledger", "check_issues": []})
    res_dl = DecompileResult(
        prog_dl,
        shrdlu.format_program(prog_dl),
        [{"name": "c0", "kind": "bgdn-latch", "units": ["L0 OV 0.0"], "is_hole": False}],
        None,
        0.50,
        {"pass": "dual_lens", "circuits_lifted": 1, "refine_rules": 0, "check_issues": [], "symbolic_eval": {"symbolic_active_pos_frac": 0.40}},
    )
    monkeypatch.setattr(dec_mod, "_lift_ledger_peel_loop", lambda *a, **kw: (res_ld, {}))
    monkeypatch.setattr(dec_mod, "_lift_dual_lens_pass", lambda *a, **kw: res_dl)
    out_dl = decompile(lst_t, x_t, simplify_first=False, config=DecompileConfig(trace_edges=False, fit_rs_lens=False))
    assert out_dl.stats["pass"] == "dual_lens"

    # 2. Shared Q/K control units across a lifted OV channel and a sibling hole OV channel stay lifted!
    d, T = 8, 6
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        gamma=np.ones((1, 2), dtype=np.float32),
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
    )
    ly0.q[0, 0, 0] = 1.0
    ly0.k[0, 0, 0] = 1.0
    ly0.ov[0, 0, 1, 0] = 1.0
    ly0.ov[0, 0, 2, 2] = 2.0
    ly0.ov[0, 1, 1, 1] = 1.0
    ly0.ov[0, 1, 2, 3] = 2.0
    lst_sh = asm.Listing(
        arch="btga", n=T, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=0, d=d, vocab=4, out=4,
        embed=np.eye(4, d, dtype=np.float32), pos=None,
        layers=[ly0], reads=np.eye(4, d, dtype=np.float32),
    )
    lst_sh.routing_block_size = 0
    x_sh = torch.randint(0, 4, (64, T), generator=torch.Generator().manual_seed(1203))
    ki = _KernelInfo(expr="uniform", score_expr=0, kind="uniform", units=["L0 Q 0.0", "L0 K 0.0"], bank_dof=16)
    monkeypatch.setattr(ledger_mod, "_factor_btga_head_kernel", lambda *a, **kw: ki)
    monkeypatch.setattr(
        ledger_mod,
        "_lift_btga_ov_groups",
        lambda *a, **kw: ([
            {"expr": ["mean", "in"], "kind": "real", "domain": None, "ov_units": [(0, 0)], "note": "lifted ch0"},
            {"expr": ["?", ["from", "in"], ["type", "real"]], "kind": "hole", "domain": None, "ov_units": [(0, 1)], "note": "sibling hole ch1"},
        ], []),
    )
    monkeypatch.setattr(
        _SubspacePatcher,
        "verify_bank_patch",
        lambda self, *a, **kw: {
            "subspace_r2": 0.99, "causal_kl": 0.001, "causal_tail_kl": 0.01, "causal_r2": None,
            "agree_drop": 0.0, "mean_kl": 1.0, "mean_tail_kl": 5.0, "mean_r2": None,
            "ctrl_kl": 1.0, "ctrl_tail_kl": 5.0, "ctrl_r2": None,
            "used_prenorm": False, "used_curved": False, "bridge_extra_dof": 0,
        },
    )
    res_sh, _ = _lift_ledger_pass(
        lst_sh, x_sh, cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
        dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    # 4 unique active units: L0 Q 0.0, L0 K 0.0, L0 OV 0.0 (all lifted) + L0 OV 0.1 (only hole!) => 1/4 = 0.25!
    assert res_sh.stats["active_units"] == 4
    assert res_sh.stats["hole_units"] == 1
    assert abs(res_sh.hole_fraction - 0.25) < 1e-6


def test_audit_fix_1a_prenorm_nope_guard_and_dof_accounting():
    """Fix 4: NoPE models forbid `prenorm_g_mode='pos'`; `fit` and APE `pos` report honest `bridge_extra_dof`;
    `_SubspacePatcher.base_preds_val` is cached once."""
    from tga_algzoo.decompile.ledger.types import _SubspacePatcher

    B, T, d, D = 64, 6, 8, 2
    rng = np.random.default_rng(1211)
    x = torch.randint(0, 4, (B, T), generator=torch.Generator().manual_seed(1211))

    def _make_bgdn_listing(*, pos_embed: bool) -> asm.Listing:
        ly = asm.Layer(
            mixer="bgdn",
            q=np.zeros((1, D, d), dtype=np.float32),
            k=np.zeros((1, D, d), dtype=np.float32),
            B=np.eye(D, dtype=np.float32)[None],
            ov=np.zeros((1, D, 3, d), dtype=np.float32),
            mlp=np.zeros((0, 3, d), dtype=np.float32),
            q_conv=np.zeros((1, D, 2), dtype=np.float32),
            k_conv=np.zeros((1, D, 2), dtype=np.float32),
            v_conv=np.zeros((1, D, 2), dtype=np.float32),
            a_read=np.zeros((1, d), dtype=np.float32),
            b_read=np.zeros((1, d), dtype=np.float32),
            A_log=np.zeros((1,), dtype=np.float32),
            dt_bias=np.zeros((1,), dtype=np.float32),
        )
        lst = asm.Listing(
            arch="bgdn", n=T, readout="all", causal=True, pos_embed=pos_embed,
            heads=1, head_dim=D, mlp_dim=0, d=d, vocab=4, out=4, conv_size=2,
            embed=np.eye(4, d, dtype=np.float32),
            pos=(np.zeros((T, d), dtype=np.float32) if pos_embed else None),
            layers=[ly], reads=np.eye(4, d, dtype=np.float32),
        )
        lst.routing_block_size = 0
        return lst

    # Construct synthetic pre-norm bGDN output where `g_act` varies ONLY with position `t` (independent of `Y_feats`)
    Y_feats = np.eye(4, dtype=np.float64)[x.numpy()]  # [B, T, 4]
    or_raw = np.zeros((B, T, D), dtype=np.float64)
    or_raw[:, :, 0] = (x.numpy().astype(np.float64) - 1.5) * 2.0
    or_raw[:, :, 1] = 1.0  # constant orthogonal channel making RMSNorm nonlinear
    inv_rms = 1.0 / np.sqrt(np.mean(or_raw ** 2, axis=-1, keepdims=True) + asm.EPS)
    o_norm = or_raw * inv_rms
    g_pos = np.linspace(0.1, 0.95, T, dtype=np.float64)[None, :, None]
    g_pos_full = np.broadcast_to(g_pos, (B, T, 1)).copy()
    Wo_c = np.zeros((1, d), dtype=np.float64)
    Wo_c[0, 0] = 3.0
    delta_pos = (o_norm[:, :, :1] * g_pos_full) @ Wo_c
    prenorm_pos = {"out_raw_h": or_raw, "cols": [0], "g_act": g_pos_full, "Wo_cols": Wo_c}

    # 1. NoPE model: MUST NOT pick `pos` mode!
    lst_nope = _make_bgdn_listing(pos_embed=False)
    run_nope = asm.interpret(lst_nope, x, dtype=torch.float32)
    p_nope = _SubspacePatcher(lst_nope, x, run_nope, dtype=torch.float32)
    assert p_nope.base_preds_val is not None
    assert torch.equal(p_nope.base_preds_val, p_nope.base_logits_val.argmax(-1))
    pr_nope = p_nope.verify_bank_patch(0, "attn", delta_pos, Y_feats, rng, bgdn_prenorm=prenorm_pos)
    assert not pr_nope["used_prenorm"]

    # 2. APE model (`pos_embed=True`): picks `pos` mode AND charges `Tq * n_pc = 6` extra DOF!
    lst_ape = _make_bgdn_listing(pos_embed=True)
    run_ape = asm.interpret(lst_ape, x, dtype=torch.float32)
    p_ape = _SubspacePatcher(lst_ape, x, run_ape, dtype=torch.float32)
    pr_ape = p_ape.verify_bank_patch(0, "attn", delta_pos, Y_feats, rng, bgdn_prenorm=prenorm_pos)
    assert pr_ape["used_prenorm"] and pr_ape["bridge_extra_dof"] == T * 1

    # 3. NoPE model with input-dependent `g_act` (`fit` mode) on continuous 1D `Y_feats`:
    #    picks `fit` AND charges `F_dim * n_pc = 1` extra DOF!
    x_c = torch.randn(B, T, generator=torch.Generator().manual_seed(1213))
    s_c = x_c.numpy().astype(np.float64)
    Y_c = s_c[..., None]  # F_dim = 1
    or_c = np.zeros((B, T, D), dtype=np.float64)
    or_c[:, :, 0] = 4.0 * s_c
    or_c[:, :, 1] = 0.25
    o_norm_c = or_c / np.sqrt(np.mean(or_c ** 2, axis=-1, keepdims=True) + asm.EPS)
    g_fit = np.clip(0.5 + 0.3 * s_c, 0.05, 0.95)[..., None]
    delta_fit = (o_norm_c[:, :, :1] * g_fit) @ Wo_c
    prenorm_fit = {"out_raw_h": or_c, "cols": [0], "g_act": g_fit, "Wo_cols": Wo_c}
    pr_fit = p_nope.verify_bank_patch(0, "attn", delta_fit, Y_c, rng, bgdn_prenorm=prenorm_fit)
    assert pr_fit["used_prenorm"] and pr_fit["bridge_extra_dof"] == 1 * 1


def test_audit_fix_1a_scalar_scale_temp_anti_fm1():
    """Fix 5: Final-layer scalar W_U-null-space bank with `|T_med - 1| > 0.05` must NOT be silently
    credited without wrapping `final_expr` and verifying `R² >= 0.995`."""
    d, T = 8, 4
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        gamma=np.ones((1, 2), dtype=np.float32),
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((1, 3, d), dtype=np.float32),
    )
    # OV 0.0 computes uniform mean(x) onto dim 2 (aligned with reads[0, 2]=1)
    ly0.ov[0, 0, 1, 0] = 1.0
    ly0.ov[0, 0, 2, 2] = 2.0
    # MLP 0 writes a strong constant vector into W_U null space (dim 5), inflating RMSNorm denominator T_med > 1.3!
    ly0.mlp[0, 0, 1] = 2.0
    ly0.mlp[0, 1, 1] = 2.0
    ly0.mlp[0, 2, 5] = 3.5
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 0] = 1.0
    val_bias = np.zeros((d,), dtype=np.float32)
    val_bias[1] = 2.0
    reads = np.zeros((1, d), dtype=np.float32)
    reads[0, 2] = 1.0
    lst_st = asm.Listing(
        arch="btga", n=T, readout="last", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=1, d=d, vocab=None, out=1,
        embed=embed, val_bias=val_bias, pos=None, layers=[ly0], reads=reads,
    )
    lst_st.routing_block_size = 0
    x_st = torch.randn(64, T, generator=torch.Generator().manual_seed(1217))
    res = decompile(lst_st, x_st, simplify_first=False, config=DecompileConfig(trace_edges=False, fit_rs_lens=False))
    st_pvs = [pv for pv in res.provenance if pv.get("name") == "__scale_temp__"]
    assert st_pvs
    st_pv = st_pvs[0]
    # Either it is honestly kept as a hole, OR it is `scale_temp` with an explicit `(/ ... T)` reflected in program text!
    if not st_pv["is_hole"] and st_pv["kind"] == "scale_temp":
        assert "(/" in res.text
        assert res.eval_agree is not None and res.eval_agree >= 0.995


def test_audit_fix_1a_residual_cancel_feeder_and_local_mechanisms(monkeypatch: pytest.MonkeyPatch):
    """Fix 6A + 6B:
    1. Residual-cancellation-aware joint `F + C` feeder verification promotes same-bank canceling cone
       and REJECTS an independent readout-active hole;
    2. `local.py` minor-hole >= 80% clean-share bypass, multi-dim `(int (+ vec))` lifting,
       and cross-layer same-bank `(s.delta + delta_mlp)` residual refinement."""
    import tga_algzoo.decompile.ledger as ledger_mod
    from tga_algzoo.decompile.ledger import _lift_ledger_pass
    from tga_algzoo.decompile.ledger.local import _lift_local_banks
    from tga_algzoo.decompile.ledger.types import LedgerStream

    # --- Part 1: Residual-cancellation-aware joint F + C feeder test (accept canceling, reject independent) ---
    d, T = 8, 4
    B = 64

    def _empty_ly() -> asm.Layer:
        return asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            gamma=np.ones((1, 2), dtype=np.float32),
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((1, 3, d), dtype=np.float32),
        )

    ly0, ly1 = _empty_ly(), _empty_ly()
    # L0 OV 0.0 writes a huge readout-aligned signal on dim 0..3 (mean-ablating L0 alone breaks logits!)
    ly0.ov[0, 0, 1, 0] = 1.0
    ly0.ov[0, 0, 2, 0] = 3.0
    # L1 MLP 0 writes a refinement in the SAME residual bank
    ly1.mlp[0, 0, 0] = 2.0
    ly1.mlp[0, 1, 0] = 2.0
    ly1.mlp[0, 2, 1] = 3.0
    lst_rc = asm.Listing(
        arch="btga", n=T, readout="last", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=1, d=d, vocab=4, out=4,
        embed=np.eye(4, d, dtype=np.float32), pos=None,
        layers=[ly0, ly1], reads=np.eye(4, d, dtype=np.float32) * 4.0,
    )
    lst_rc.routing_block_size = 0
    x_rc = torch.randint(0, 4, (B, T), generator=torch.Generator().manual_seed(1221))
    # Build synthetic base_run where L0 hole + L1 composite sum to a clean one-hot of x[:, -1]
    base_run_rc = asm.interpret(lst_rc, x_rc, dtype=torch.float32)
    target_tok = x_rc[:, -1:].numpy()  # [B, 1]
    clean_sig = np.eye(4, dtype=np.float64)[target_tok] @ (lst_rc.reads.astype(np.float64) * 3.0)  # [B, 1, d]
    # L0 hole writes `0.6 * clean_sig` (readout-active!), L1 composite writes `0.4 * clean_sig` (same bank!)
    delta_l0_cancel = np.broadcast_to((0.6 * clean_sig).astype(np.float32), (B, T, d)).copy()
    delta_l1_comp = (0.4 * clean_sig).astype(np.float32)
    base_run_rc.resid["output"] = torch.as_tensor(clean_sig, dtype=torch.float32)
    base_run_rc.logits = (
        torch.nn.functional.rms_norm(base_run_rc.resid["output"], (d,), None, asm.EPS)
        @ torch.as_tensor(lst_rc.reads.T, dtype=torch.float32)
    )[:, -1]

    # Case 1a: L0 hole IS a same-bank residual-canceling piece of `in` -> joint F + C patch PROMOTES it!
    monkeypatch.setattr(asm, "interpret", lambda l_arg, x_arg, **kw: base_run_rc if l_arg is lst_rc else asm.interp.interpret(l_arg, x_arg, **kw))
    monkeypatch.setattr(
        ledger_mod,
        "_lift_btga_ov_groups",
        lambda l_arg, l_i, *a, **kw: (
            [{"expr": ["?", ["from", "in"], ["type", "real"]], "kind": "hole", "domain": None, "ov_units": [(0, 0)], "note": "L0 cancel hole"}]
            if l_i == 0 else [],
            [],
        ),
    )
    monkeypatch.setattr(
        ledger_mod,
        "_lift_local_banks",
        lambda l_arg, l_i, *a, **kw: (
            [{
                "kind": "int", "domain": 4, "expr": "in", "read_streams": ["in"],
                "units": ["L1 MLP 0"], "delta": delta_l1_comp, "dof": 24,
                "is_composite": True, "note": "L1 composite",
            }] if l_i == 1 else [],
            [],
        ),
    )
    # Use 2-class binary signal with an orthogonal RMSNorm anchor on dim 4 so both L0 and L1 are causally alive!
    base_run_rc.layers[0]["ov"] = torch.zeros((B, T, 2), dtype=torch.float32)
    bin_tok = (x_rc[:, -1:].numpy() % 2).astype(np.int64)
    w_bin = np.array([1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    w_anchor = np.array([0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0], dtype=np.float32)
    ly0.ov[0, 0, 2] = w_bin
    sig_bin = np.where(bin_tok == 0, 1.0, -1.0).astype(np.float32)  # [B, 1]
    base_run_rc.layers[0]["ov"][:, :, 0] = torch.from_numpy(np.broadcast_to(2.0 * sig_bin, (B, T)).copy())
    delta_l1_bin = (1.5 * sig_bin[..., None] * w_bin[None, None, :]).astype(np.float32)
    base_run_rc.resid["output"] = torch.as_tensor(
        3.5 * sig_bin[..., None] * w_bin[None, None, :] + w_anchor[None, None, :], dtype=torch.float32
    )
    base_run_rc.logits = (
        torch.nn.functional.rms_norm(base_run_rc.resid["output"], (d,), None, asm.EPS)
        @ torch.as_tensor(lst_rc.reads.T, dtype=torch.float32)
    )[:, -1]
    monkeypatch.setattr(
        ledger_mod,
        "_lift_local_banks",
        lambda l_arg, l_i, *a, **kw: (
            [{
                "kind": "bool", "domain": 2, "expr": ["=", ["%", "in", 2], 0], "read_streams": ["in"],
                "units": ["L1 MLP 0"], "delta": delta_l1_bin, "dof": 24,
                "is_composite": True, "note": "L1 composite bin",
            }] if l_i == 1 else [],
            [],
        ),
    )
    edges_rc = [{"source": "L0 OV 0.0", "target": "L1 MLP 0", "side": "gate", "share": 0.9}]
    res_rc_ok, _ = _lift_ledger_pass(
        lst_rc, x_rc, cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
        dt=torch.float32, ug_edges=edges_rc, rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    assert any(pv.get("kind") == "feeder" for pv in res_rc_ok.provenance), f"expected canceling feeder promotion, got {res_rc_ok.provenance}"
    assert res_rc_ok.hole_fraction == 0.0

    # Case 1b (anti-FM1): L0 hole writes an INDEPENDENT readout-active feature (x[:, 0] >= 2) orthogonal to L1's feature!
    w_indep = np.array([0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    ly0.ov[0, 0, 2] = w_indep
    sig_indep = np.where((x_rc[:, 0:1].numpy() >= 2), 1.0, -1.0).astype(np.float32)
    base_run_rc.layers[0]["ov"][:, :, 0] = torch.from_numpy(np.broadcast_to(2.5 * sig_indep, (B, T)).copy())
    base_run_rc.resid["output"] = torch.as_tensor(
        2.5 * sig_indep[..., None] * w_indep[None, None, :]
        + 1.5 * sig_bin[..., None] * w_bin[None, None, :]
        + w_anchor[None, None, :],
        dtype=torch.float32,
    )
    base_run_rc.logits = (
        torch.nn.functional.rms_norm(base_run_rc.resid["output"], (d,), None, asm.EPS)
        @ torch.as_tensor(lst_rc.reads.T, dtype=torch.float32)
    )[:, -1]
    res_rc_bad, _ = _lift_ledger_pass(
        lst_rc, x_rc, cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
        dt=torch.float32, ug_edges=edges_rc, rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    assert not any(pv.get("kind") == "feeder" for pv in res_rc_bad.provenance), f"independent hole must NOT promote: {res_rc_bad.provenance}"
    monkeypatch.undo()

    # --- Part 2: `local.py` minor-hole >= 80% clean share + multi-dim `(int (+ vec))` + residual refinement ---
    rng_l = np.random.default_rng(1225)
    B_l, T_l, d_l, V_l, C_l = 64, 4, 8, 4, 5
    vs_l = B_l // 2
    W_U_l = np.eye(C_l, d_l, dtype=np.float64)
    G_U_l = W_U_l.T @ W_U_l
    wu_rms = float(np.sqrt(np.trace(G_U_l) / d_l))
    ly_l = _empty_ly()
    lst_l = asm.Listing(
        arch="btga", n=T_l, readout="last", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=1, d=d_l, vocab=V_l, out=C_l,
        embed=np.eye(V_l, d_l, dtype=np.float32), pos=None,
        layers=[ly_l], reads=W_U_l.astype(np.float32),
    )
    lst_l.routing_block_size = 0
    # 0/1 presence vector `s1` of length 4 -> sum in 0..4 (C_l = 5)
    pres = rng_l.integers(0, 2, size=(B_l, 1, V_l)).astype(np.float64)
    cnt = pres.sum(axis=-1).astype(np.int64)  # [B_l, 1] in 0..4
    delta_cnt = (np.eye(C_l, dtype=np.float64)[cnt] @ W_U_l) * 3.0  # multi-dim rank-4 write!
    led_l = {
        "s1": LedgerStream("s1", "vec", ["hist", "in"], np.zeros((B_l, 1, d_l), dtype=np.float32), pres, domain=V_l, bank=0),
        "h0": LedgerStream("h0", "real", ["?", ["from", "in"], ["type", "real"]], np.zeros((B_l, 1, d_l), dtype=np.float32), np.zeros((B_l, 1)), is_hole=True, bank=0),
    }
    # Bank reads `(h0, s1)` with 90% clean share on `s1` (>= 80%!) -> bypasses minor hole & lifts `(int (+ s1))`!
    items_l = [{
        "unit": "L0 MLP 0",
        "reads": ("h0", "s1"),
        "read_shares": {"s1": 0.90, "h0": 0.10},
        "wd": np.ones(d_l, dtype=np.float64),
        "write": delta_cnt,
        "dof": 24,
        "check_null_temp": False,
    }]
    bks_l, _ = _lift_local_banks(
        lst_l, 0, ly_l, {}, items_l, led_l, W_U_l, G_U_l, wu_rms,
        is_final_layer=True, vs=vs_l, cfg=DecompileConfig(),
    )
    assert len(bks_l) == 1 and bks_l[0]["kind"] == "int" and bks_l[0]["expr"] == ["int", ["+", "s1"]]

    # Same bank with ONLY 50% clean share (< 80%) MUST NOT silently drop the major hole `h0`!
    items_l_low = [dict(items_l[0], read_shares={"s1": 0.50, "h0": 0.50})]
    bks_low, _ = _lift_local_banks(
        lst_l, 0, ly_l, {}, items_l_low, led_l, W_U_l, G_U_l, wu_rms,
        is_final_layer=True, vs=vs_l, cfg=DecompileConfig(),
    )
    assert len(bks_low) == 1 and bks_low[0]["kind"] == "hole"


def test_scalar_scale_temp_wrap_selects_strictly_on_train_split(monkeypatch):
    """Round-2 regression: scalar `scale_temp` wrapping selects `wrapped_expr` strictly on `x[:vs]` (zero val peek)."""
    from tga_algzoo.decompile import ledger as ledger_mod
    from tga_algzoo.decompile.ledger import _lift_ledger_pass

    B, T, d = 64, 4, 4
    vs = B // 2
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        gamma=np.ones((1, 2), dtype=np.float32),
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((1, 3, d), dtype=np.float32),
    )
    ly0.mlp[0, 0, 0] = 1.0
    ly0.mlp[0, 1, 0] = 1.0
    ly0.mlp[0, 2, 1] = 1.0  # pure W_U-null-space output on dim 1
    W_U = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    lst = asm.Listing(
        arch="btga", n=T, readout="last", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=1, d=d, vocab=None, out=1,
        embed=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        pos=None, layers=[ly0], reads=W_U,
    )
    lst.routing_block_size = 0
    x = 0.5 * torch.tanh(torch.randn(B, T, generator=torch.Generator().manual_seed(2026)))
    base_run = asm.interpret(lst, x, dtype=torch.float32)

    # Construct output residual with constant `rho_without == 1.0` and constant orthogonal `nt_delta`
    # giving `rho_with == 2.0` (`t_med == 2`, `std == 0`, mean-ablation `m_r2 == 1.0`).
    # Train split `[:vs]` writes `x_last` -> logit `0.5 * x_last` (matches `(/ x 2)`);
    # Val split `[vs:]` writes `0.5 * x_last` -> logit `0.25 * x_last` (matches `(/ (* 0.5 x) 2)`).
    r_without = np.zeros((B, 1, d), dtype=np.float64)
    r_without[:vs, 0, 0] = x[:vs, -1].numpy()
    r_without[vs:, 0, 0] = 0.5 * x[vs:, -1].numpy()
    r_without[:, 0, 2] = np.sqrt(np.maximum(d - r_without[:, 0, 0] ** 2, 1e-6))
    nt_delta = np.zeros((B, 1, d), dtype=np.float64)
    nt_delta[:, 0, 1] = np.sqrt(3.0 * d)
    r_out = r_without + nt_delta
    base_run.resid["output"] = torch.as_tensor(r_out, dtype=torch.float32)
    base_run.logits = (
        torch.nn.functional.rms_norm(base_run.resid["output"], (d,), None, asm.EPS)
        @ torch.as_tensor(W_U.T, dtype=torch.float32)
    )[:, -1]

    scale_item = {
        "unit": "L0 MLP 0", "reads": (), "read_shares": {},
        "wd": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64),
        "write": nt_delta, "dof": 12, "check_null_temp": True,
    }
    monkeypatch.setattr(asm, "interpret", lambda l_arg, x_arg, **kw: base_run if l_arg is lst else asm.interp.interpret(l_arg, x_arg, **kw))
    monkeypatch.setattr(ledger_mod, "_lift_btga_ov_groups", lambda *a, **kw: ([], []))
    monkeypatch.setattr(ledger_mod, "_lift_local_banks", lambda *a, **kw: ([], [scale_item]))
    monkeypatch.setattr(
        ledger_mod,
        "_extract_final_readout",
        lambda *a, **kw: (["*", 0.5, "x"], "real", "mock scalar readout", False),
    )

    seen_eval_batches: list[torch.Tensor] = []
    orig_eval_env = ledger_mod._eval_expr_on_env

    def _spy_eval_env(l_arg, ex_arg, x_arg, *a, **kw):
        seen_eval_batches.append(x_arg.detach().clone())
        return orig_eval_env(l_arg, ex_arg, x_arg, *a, **kw)

    monkeypatch.setattr(ledger_mod, "_eval_expr_on_env", _spy_eval_env)

    res, _ = _lift_ledger_pass(
        lst, x, cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
        dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    assert len(seen_eval_batches) >= 2, "expected cand_wraps evaluation in scalar scale_temp path"
    for xb in seen_eval_batches:
        assert xb.shape[0] == vs and torch.equal(xb, x[:vs]), "scale_temp selection leaked validation split!"
    assert res.program.body[-1] == ["/", "x", 2] or res.program.body[-1] == ["/", "x", 2.0], (
        f"expected train-selected (/ x 2), got {res.program.body[-1]}"
    )


# --- Wave 2A Regression Tests ([Z1], [Z2], [Z3], and nested attend+gather eval) -----------------


def test_shrdlu_eval_nested_attend_gather_exact_max():
    """`shrdlu.eval_program` preserves outer `j` axis across nested `attend`/`gather` (computes exact max, not mean)."""
    x = torch.tensor([[1.0, 5.0, 2.0, 3.0], [-4.0, -1.0, -9.0, -2.0], [3.5, 3.5, 1.0, 2.0]])

    # Bidirectional APE -> exact max(x)
    p_bi = shrdlu.parse_program(
        "(btga (n 4) val (out real) (readout last) bidirectional ape "
        "(attend (j) (at j x) (gather x (at j (cur-pos)))))"
    )
    assert shrdlu.check_program(p_bi) == []
    ev_bi = shrdlu.eval_program(p_bi, x)
    assert torch.allclose(ev_bi.preds.float(), x.max(dim=1).values)

    # Causal NoPE hybrid (readout all) -> exact running cummax(x)
    p_ca = shrdlu.parse_program(
        "(hybrid (n 4) val (out real) (readout all) "
        "(attend (j) (at j x) (gather x (at j (cur-pos)))))"
    )
    assert shrdlu.check_program(p_ca) == []
    ev_ca = shrdlu.eval_program(p_ca, x)
    assert torch.allclose(ev_ca.preds.float(), x.cummax(dim=1).values)

    # `let`-bound outer `(at j ...)` passed into nested `gather`
    p_let = shrdlu.parse_program(
        "(btga (n 4) val (out real) (readout last) bidirectional ape "
        "(attend (j) (at j x) (let ((p (at j (cur-pos)))) (gather x p))))"
    )
    assert shrdlu.check_program(p_let) == []
    ev_let = shrdlu.eval_program(p_let, x)
    assert torch.allclose(ev_let.preds.float(), x.max(dim=1).values)


def test_wave2a_z1_quotient_indicator_sharpener_and_pooled_decoder():
    """[Z1] Functional-equivalence input quotienting, `'none`-aware indicator, vec-argmax sharpener, and pooled 1D->C decoder."""
    from tga_algzoo.decompile.ledger.local import (
        _analyze_discrete_indicator,
        _lift_local_banks,
        _quotient_clean_inputs,
    )
    from tga_algzoo.decompile.ledger.types import LedgerStream

    rng = np.random.default_rng(2027)
    B, T, d = 64, 8, 8
    vs = B // 2

    # 1. Input quotienting collapses `(s0, s2, step)` -> `("step",)`, but does NOT collapse independent `(in, prev_in)`
    step_arr = np.broadcast_to(np.arange(T, dtype=np.float64)[None, :], (B, T)).copy()
    s0_arr = np.minimum(step_arr, 1.0)
    s2_arr = np.minimum(step_arr, 3.0)
    in_arr = rng.integers(0, 4, size=(B, T)).astype(np.float64)
    prev_arr = np.roll(in_arr, 1, axis=1)
    prev_arr[:, 0] = 0.0
    zeros_d = np.zeros((B, T, d), dtype=np.float32)
    led_q = {
        "step": LedgerStream("step", "int", ["step-index"], zeros_d, step_arr, domain=T, is_pos=True, is_pos_clock=True, layer=0),
        "s0": LedgerStream("s0", "int", ["min", ["step-index"], 1], zeros_d, s0_arr, domain=2, layer=0),
        "s2": LedgerStream("s2", "int", ["min", ["step-index"], 3], zeros_d, s2_arr, domain=4, layer=0),
        "in": LedgerStream("in", "int", "in", zeros_d, in_arr, domain=4, layer=-1),
        "p1": LedgerStream("p1", "int", ["prev", "in", 1], zeros_d, prev_arr, domain=4, layer=0),
    }
    sym_fn = lambda st: st.sym[:vs]
    none_fn = lambda st: None if st.is_none is None else st.is_none[:vs]
    assert _quotient_clean_inputs(("s0", "s2", "step"), led_q, sym_fn, none_fn) == ("step",)
    assert _quotient_clean_inputs(("in", "p1"), led_q, sym_fn, none_fn) == ("in", "p1")

    # 2. `'none`-aware discrete indicator separates `s0 == 0` from `s0 == 'none` (both stored as 0 in `sym`)
    s_lat = rng.integers(0, 2, size=(vs, T)).astype(np.float64)
    n_lat = rng.random(size=(vs, T)) < 0.35
    s_lat = np.where(n_lat, 0.0, s_lat)
    z_eq0 = np.where((~n_lat) & (s_lat == 0.0), 9.5, 0.0)
    res_ind = _analyze_discrete_indicator(s_lat, n_lat, z_eq0, "s0", domain=4)
    assert res_ind is not None and res_ind[0] == ["=", "s0", 0] and res_ind[2] == "bool"

    # 2-class subset `(in? s (vec 1 3))`
    s_cat = rng.integers(0, 6, size=(vs, T)).astype(np.float64)
    z_sub = np.where((s_cat == 1.0) | (s_cat == 3.0), 4.0, -1.0)
    res_sub = _analyze_discrete_indicator(s_cat, None, z_sub, "in", domain=6)
    assert res_sub is not None and res_sub[0] == ["in?", "in", ["vec", 1, 3]]

    # 3. `vec`-argmax-sharpener cleanup in `W_U` space when standalone argmax agreement < 0.95
    C = 4
    W_U = np.eye(C, d, dtype=np.float64)
    G_U = W_U.T @ W_U
    wu_rms = float(np.sqrt(np.trace(G_U) / d))
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        gamma=np.ones((1, 2), dtype=np.float32),
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
    )
    lst = asm.Listing(
        arch="btga", n=T, readout="last", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=C, out=C,
        embed=np.eye(C, d, dtype=np.float32), pos=None,
        layers=[ly], reads=W_U.astype(np.float32),
    )
    lst.routing_block_size = 0
    hist_v = rng.dirichlet(np.ones(C), size=(B, 1))
    am = hist_v.argmax(-1)
    # Sharpens classes 0, 1, 2 cleanly while adding constant bias on class 3 so standalone argmax ~ 75% < 95%,
    # yet `one-hot(argmax(s0))` fits `delta_tr` far better than `hist_v` and boosts true-class margin!
    bias_sh = np.array([0.0, 0.0, 0.0, 2.5], dtype=np.float64)
    delta_sh = (3.0 * np.eye(C, dtype=np.float64)[am] + bias_sh[None, None, :]) @ W_U
    led_v = {
        "s0": LedgerStream("s0", "vec", ["hist", "in"], np.zeros((B, 1, d), dtype=np.float32), hist_v, domain=C, bank=0),
    }
    items_v = [{
        "unit": "L0 MLP 0", "reads": ("s0",), "read_shares": {"s0": 1.0},
        "wd": np.ones(d, dtype=np.float64), "write": delta_sh, "dof": 24, "check_null_temp": False,
    }]
    bks_v, _ = _lift_local_banks(
        lst, 0, ly, {}, items_v, led_v, W_U, G_U, wu_rms,
        is_final_layer=True, vs=vs, cfg=DecompileConfig(),
    )
    assert len(bks_v) == 1 and bks_v[0]["expr"] == ["argmax", "s0"]

    # 4. Pooled final-layer `1D -> C` logit-decoder (merges multi-unit `s5`-reading MLPs cleanly)
    cnt_arr = rng.integers(0, C, size=(B, 1)).astype(np.float64)
    d_s5 = (0.3 * np.eye(C)[cnt_arr.astype(np.int64)] + np.array([0.8, 0.0, 0.0, 0.0])) @ W_U
    d_u0 = (2.0 * (cnt_arr == 1)[..., None] * W_U[1] + 2.0 * (cnt_arr == 2)[..., None] * W_U[2])
    d_u1 = (2.0 * (cnt_arr == 3)[..., None] * W_U[3] + 0.5 * (cnt_arr == 0)[..., None] * W_U[0])
    led_p = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, 1, d), dtype=np.float32), cnt_arr, domain=C, bank=0),
        "s5": LedgerStream("s5", "int", ["count-of", "in"], d_s5.astype(np.float32), cnt_arr, domain=C, bank=0),
    }
    items_p = [
        {"unit": "L0 MLP 0", "reads": ("s5",), "read_shares": {"s5": 1.0}, "wd": W_U[1], "write": d_u0, "dof": 16, "check_null_temp": False},
        {"unit": "L0 MLP 1", "reads": ("in", "s5"), "read_shares": {"s5": 0.7, "in": 0.3}, "wd": W_U[3], "write": d_u1, "dof": 16, "check_null_temp": False},
    ]
    bks_p, _ = _lift_local_banks(
        lst, 0, ly, {}, items_p, led_p, W_U, G_U, wu_rms,
        is_final_layer=True, vs=vs, cfg=DecompileConfig(),
    )
    assert len(bks_p) == 1 and bks_p[0]["kind"] in ("int", "cleanup")
    assert bks_p[0]["expr"] == ["bin", "s5", ["vec", 0.5, 1.5, 2.5]]
    assert set(bks_p[0]["units"]) == {"L0 MLP 0", "L0 MLP 1"}


def test_wave2a_z2_subspace_peel_inert_and_frobenius_credit(monkeypatch):
    """[Z2] Subspace peeling: inert `delta_perp` marks residual dead + credits all units; active `delta_perp` allocates >= 0.65 Frobenius credit."""
    from tga_algzoo.decompile import ledger as ledger_mod
    from tga_algzoo.decompile.ledger import _lift_ledger_pass

    B, T, d = 64, 4, 6
    x = torch.randn(B, T, generator=torch.Generator().manual_seed(2029))
    x_last = x[:, -1:].numpy().astype(np.float64)
    x_first = x[:, :1].numpy().astype(np.float64)

    def _make_1l_scalar(w0: np.ndarray, w1: np.ndarray, W_U_vec: np.ndarray):
        ly = asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            gamma=np.ones((1, 2), dtype=np.float32),
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
        )
        ly.mlp[0, 2] = w0.astype(np.float32)
        ly.mlp[1, 2] = w1.astype(np.float32)
        lst = asm.Listing(
            arch="btga", n=T, readout="last", causal=False, pos_embed=False,
            heads=1, head_dim=2, mlp_dim=2, d=d, vocab=None, out=1,
            embed=np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            pos=None, layers=[ly], reads=W_U_vec[None, :].astype(np.float32),
        )
        lst.routing_block_size = 0
        return lst

    orig_interpret = asm.interpret
    # Case A: Inert orthogonal residual (`delta_perp` along dim 2 orthogonal to `W_U = e_0`, tiny norm so RMSNorm R2 >= 0.999)
    w_sym = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    w_perp = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    w_anchor = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 10.0], dtype=np.float64)
    lst_a = _make_1l_scalar(w_sym, w_perp, w_sym)
    base_a = orig_interpret(lst_a, x, dtype=torch.float32)
    # Bank write: 42% variance along `w_sym` driven by `x_last` (< min_subspace_r2=0.50 so whole-bank fails
    # and triggers subspace peeling!), 58% variance along `w_perp` orthogonal to `W_U` (causally inert!)
    delta_a = 0.85 * x_last[..., None] * w_sym + 1.0 * x_first[..., None] * w_perp
    base_a.resid["output"] = torch.as_tensor(delta_a + w_anchor, dtype=torch.float32)
    base_a.logits = (
        torch.nn.functional.rms_norm(base_a.resid["output"], (d,), None, asm.EPS)
        @ torch.as_tensor(lst_a.reads.T, dtype=torch.float32)
    )[:, -1]
    bank_a = {
        "kind": "real", "domain": None, "expr": "x", "read_streams": ["x"],
        "units": ["L0 MLP 0", "L0 MLP 1"], "delta": delta_a, "dof": 24, "note": "test peel inert",
    }
    monkeypatch.setattr(asm, "interpret", lambda l_arg, x_arg, **kw: base_a if l_arg is lst_a else orig_interpret(l_arg, x_arg, **kw))
    monkeypatch.setattr(ledger_mod, "_lift_btga_ov_groups", lambda *a, **kw: ([], []))
    monkeypatch.setattr(ledger_mod, "_lift_local_banks", lambda *a, **kw: ([bank_a], []))
    res_a, _ = _lift_ledger_pass(
        lst_a, x, cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
        dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    assert res_a.hole_fraction == 0.0
    assert any(pv.get("kind") == "dead" and not pv.get("is_hole") for pv in res_a.provenance)
    assert any(not pv.get("is_hole") and set(pv.get("units", ())) == {"L0 MLP 0", "L0 MLP 1"} for pv in res_a.provenance)

    # Case B: Causally ACTIVE orthogonal residual (`W_U` reads BOTH dim 0 and dim 2!) ->
    # `L0 MLP 0` (`frac_u = 0.72 >= 0.65`) credits to `s_sym`, `L0 MLP 1` (`frac_u = 0.0 < 0.65`) stays on `s_res`!
    w_u0_b = np.array([np.sqrt(0.72), 0.0, np.sqrt(0.28), 0.0, 0.0, 0.0], dtype=np.float64)
    w_u1_b = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    W_U_b = np.array([1.0, 0.0, 0.35, 0.0, 0.0, 0.0], dtype=np.float64)
    lst_b = _make_1l_scalar(w_u0_b, w_u1_b, W_U_b)
    base_b = orig_interpret(lst_b, x, dtype=torch.float32)
    delta_b = 0.9 * x_last[..., None] * w_sym + 1.0 * x_first[..., None] * w_perp
    base_b.resid["output"] = torch.as_tensor(delta_b + w_anchor, dtype=torch.float32)
    base_b.logits = (
        torch.nn.functional.rms_norm(base_b.resid["output"], (d,), None, asm.EPS)
        @ torch.as_tensor(lst_b.reads.T, dtype=torch.float32)
    )[:, -1]
    bank_b = {
        "kind": "real", "domain": None, "expr": "x", "read_streams": ["x"],
        "units": ["L0 MLP 0", "L0 MLP 1"], "delta": delta_b, "dof": 24, "note": "test peel active",
    }
    monkeypatch.setattr(asm, "interpret", lambda l_arg, x_arg, **kw: base_b if l_arg is lst_b else orig_interpret(l_arg, x_arg, **kw))
    monkeypatch.setattr(ledger_mod, "_lift_local_banks", lambda *a, **kw: ([bank_b], []))
    res_b, _ = _lift_ledger_pass(
        lst_b, x, cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
        dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    pv_sym_b = [pv for pv in res_b.provenance if not pv.get("is_hole") and pv.get("kind") != "dead"]
    pv_res_b = [pv for pv in res_b.provenance if pv.get("is_hole")]
    assert len(pv_sym_b) == 1 and pv_sym_b[0]["units"] == ["L0 MLP 0"]
    assert len(pv_res_b) == 1 and pv_res_b[0]["units"] == ["L0 MLP 1"]
    assert abs(res_b.hole_fraction - 0.5) < 1e-6


def test_wave2a_z3_residual_default_merge_and_final_layer_joint_patch(monkeypatch):
    """[Z3] Residual-default merge `(if (none? s_a) in s_a)` at readout + same-final-layer `(L_last attn + L_last mlp)` joint patching."""
    from tga_algzoo.decompile import ledger as ledger_mod
    from tga_algzoo.decompile.ledger import _lift_ledger_pass
    from tga_algzoo.decompile.ledger.local import _extract_final_readout
    from tga_algzoo.decompile.ledger.types import LedgerStream, _expr_may_be_none

    # 1. Residual-default merge at readout (`0.02 < P_tr(none) < 0.95`) + `_expr_may_be_none` eliminates `'none`
    B, T, C, d = 64, 6, 6, 8
    vs = B // 2
    x = torch.randint(0, C, (B, T), generator=torch.Generator().manual_seed(2031))
    xv = x.numpy()
    # Rotate by xv[:, 0] when xv[:, 0] != 0, else 'none (covered by residual `in`!)
    shift = xv[:, 0:1]
    is_n = np.broadcast_to(shift == 0, (B, T)).copy()
    rot_val = np.empty_like(xv)
    for bi in range(B):
        k = int(shift[bi, 0])
        for ti in range(T):
            rot_val[bi, ti] = xv[bi, (ti + k) % T]
    s_a_sym = np.where(is_n, 0, rot_val).astype(np.float64)

    W_U = np.eye(C, d, dtype=np.float64)
    G_U = W_U.T @ W_U
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        gamma=np.ones((1, 2), dtype=np.float32),
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((1, 3, d), dtype=np.float32),
    )
    lst_ro = asm.Listing(
        arch="btga", n=T, readout="all", causal=False, pos_embed=True,
        heads=1, head_dim=2, mlp_dim=1, d=d, vocab=C, out=C,
        embed=np.eye(C, d, dtype=np.float32), pos=np.zeros((T, d), dtype=np.float32),
        layers=[ly0], reads=W_U.astype(np.float32),
    )
    lst_ro.routing_block_size = 0
    base_ro = asm.interpret(lst_ro, x, dtype=torch.float32)
    base_ro.resid["output"] = torch.as_tensor(np.eye(C)[rot_val] @ W_U, dtype=torch.float32)
    base_ro.logits = torch.as_tensor(5.0 * np.eye(C)[rot_val], dtype=torch.float32)
    led_ro = {
        "in": LedgerStream("in", "int", "in", (np.eye(C)[xv] @ W_U).astype(np.float32), xv.astype(np.float64), domain=C, layer=-1, sublayer="embed", bank=0),
        "s1": LedgerStream("s1", "int", ["gather", "in", 0, "'none"], (np.eye(C)[rot_val] @ W_U).astype(np.float32), s_a_sym, domain=C, is_none=is_n, layer=0, sublayer="attn", bank=0),
    }
    ex_ro, k_ro, note_ro, cbn_ro = _extract_final_readout(lst_ro, base_ro, led_ro, G_U, vs, x, DecompileConfig())
    assert ex_ro == ["if", ["none?", "s1"], "in", "s1"]
    assert k_ro == "int" and cbn_ro is False
    assert _expr_may_be_none(ex_ro, {"s1"}) is False

    # 2. Same-final-layer `(L_last attn + L_last mlp)` deferred joint patching when logits split additively
    # across `L_last attn` and `L_last mlp` (strictly excluding `L < L - 1`)!
    d2, C2 = 8, 4
    x2 = torch.randint(0, C2, (B, 4), generator=torch.Generator().manual_seed(2033))
    tgt2 = ((x2[:, 0] + x2[:, -1]) % C2).numpy()  # [B]
    W_U2 = np.eye(C2, d2, dtype=np.float64) * 3.0
    # Construct additive split with cancellation between L1 attn and L1 mlp:
    # L1 attn writes `0.5 * tgt_vec + nuisance` (so patching L1 attn alone fails!),
    # L1 mlp writes `0.5 * tgt_vec - nuisance` (so patching L1 attn + L1 mlp jointly equals `tgt_vec` cleanly!).
    rng_fl = np.random.default_rng(2035)
    nuisance = rng_fl.normal(0.0, 1.8, size=(B, 1, C2)) @ np.eye(C2, d2)
    tgt_vec = (np.eye(C2)[tgt2][:, None, :] @ np.eye(C2, d2)) * 2.5
    d_l1_attn = 0.5 * tgt_vec + nuisance
    d_l1_mlp = 0.5 * tgt_vec - nuisance
    anchor_fl = np.zeros((B, 1, d2), dtype=np.float64)
    anchor_fl[:, :, 7] = 1.5

    comp_expr = ["%", ["+", ["gather", "in", 0], "in"], C2]
    ov_bk_l1 = [{
        "ov_units": [(0, ci) for ci in range(C2)], "kind": "int", "domain": C2, "expr": comp_expr,
        "is_composite": True, "note": "test L1 attn composite",
    }]
    mlp_bk_l1 = [{
        "kind": "hole", "domain": None, "expr": ["?", ["from", "in"], ["type", ["vec", 4]]],
        "read_streams": ["in"], "units": ["L1 MLP 0"], "delta": d_l1_mlp, "dof": 24,
        "note": "test L1 mlp canceling hole",
    }]
    lst_fl2 = asm.Listing(
        arch="btga", n=4, readout="last", causal=False, pos_embed=True,
        heads=1, head_dim=d2, mlp_dim=2, d=d2, vocab=C2, out=C2,
        embed=np.eye(C2, d2, dtype=np.float32), pos=np.zeros((4, d2), dtype=np.float32),
        layers=[
            asm.Layer(
                mixer="btga", q=np.zeros((1, d2, d2), dtype=np.float32), k=np.zeros((1, d2, d2), dtype=np.float32),
                B=np.eye(d2, dtype=np.float32)[None], gamma=np.ones((1, d2), dtype=np.float32),
                ov=np.zeros((1, d2, 3, d2), dtype=np.float32), mlp=np.zeros((2, 3, d2), dtype=np.float32),
            ),
            asm.Layer(
                mixer="btga", q=np.zeros((1, d2, d2), dtype=np.float32), k=np.zeros((1, d2, d2), dtype=np.float32),
                B=np.eye(d2, dtype=np.float32)[None], gamma=np.ones((1, d2), dtype=np.float32),
                ov=np.zeros((1, d2, 3, d2), dtype=np.float32), mlp=np.zeros((2, 3, d2), dtype=np.float32),
            ),
        ],
        reads=W_U2.astype(np.float32),
    )
    lst_fl2.routing_block_size = 0
    for ci in range(C2):
        lst_fl2.layers[1].ov[0, ci, 2, ci] = 1.0
        lst_fl2.layers[1].ov[0, ci, 1, ci] = 1.0
    lst_fl2.layers[1].mlp[0, 2, 0] = 1.0
    base_fl2 = asm.interpret(lst_fl2, x2, dtype=torch.float32)
    base_fl2.layers[1]["ov"] = torch.as_tensor(d_l1_attn, dtype=torch.float32)
    base_fl2.resid["L1 mlp"] = torch.as_tensor(d_l1_attn + anchor_fl, dtype=torch.float32)
    base_fl2.resid["output"] = torch.as_tensor(d_l1_attn + d_l1_mlp + anchor_fl, dtype=torch.float32)
    base_fl2.logits = (
        torch.nn.functional.rms_norm(base_fl2.resid["output"], (d2,), None, asm.EPS)
        @ torch.as_tensor(lst_fl2.reads.T, dtype=torch.float32)
    )[:, -1]
    monkeypatch.setattr(asm, "interpret", lambda l_arg, x_arg, **kw: base_fl2 if l_arg is lst_fl2 else asm.interp.interpret(l_arg, x_arg, **kw))
    monkeypatch.setattr(
        ledger_mod, "_lift_btga_ov_groups",
        lambda lst_a, l_i, *a, **kw: (ov_bk_l1, []) if l_i == 1 else ([], []),
    )
    monkeypatch.setattr(
        ledger_mod, "_lift_local_banks",
        lambda lst_a, l_i, *a, **kw: (mlp_bk_l1, []) if l_i == 1 else ([], []),
    )
    res_fl, _ = _lift_ledger_pass(
        lst_fl2, x2, cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
        dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    assert res_fl.hole_fraction == 0.0, f"expected L1 attn+mlp joint patch to lift: {res_fl.provenance}"
    assert res_fl.eval_agree is not None and res_fl.eval_agree >= 0.99
    assert any("joint L1 attn+mlp" in pv.get("notes", "") for pv in res_fl.provenance)


# --- Wave 3B regression tests (zero val leakage, MPS float32, readout="last", nullable AST, strict_dof) ---

def test_wave3b_p0_extract_final_readout_zero_val_leakage():
    """P0: `_extract_final_readout` selects strictly on `[:vs]` and never peeks at `[vs:]` to switch candidates."""
    from tga_algzoo.decompile.ledger import LedgerStream
    from tga_algzoo.decompile.ledger.local import _extract_final_readout
    from tga_algzoo.etaoin import interp

    B, T, d, C = 64, 4, 8, 4
    vs = B // 2
    lst = asm.Listing(
        arch="btga", n=T, readout="all", causal=False, pos_embed=True,
        heads=1, head_dim=4, mlp_dim=0, d=d, vocab=C, out=C,
        embed=np.eye(C, d, dtype=np.float32), pos=np.zeros((T, d), dtype=np.float32),
        layers=[], reads=np.eye(C, d, dtype=np.float32),
    )
    x = torch.randint(0, C, (B, T), generator=torch.Generator().manual_seed(301))
    y_all = x.numpy().astype(np.int64)
    logits = np.zeros((B, T, C), dtype=np.float32)
    logits[np.arange(B)[:, None], np.arange(T)[None, :], y_all] = 5.0
    r_out = np.ones((B, T, d), dtype=np.float32)
    base_run = interp.Run(resid={"output": torch.from_numpy(r_out)}, logits=torch.from_numpy(logits), setup=())
    G_U = (lst.reads.T @ lst.reads).astype(np.float64)
    cfg = DecompileConfig(min_causal_agree=0.94)

    # Case A: `s_overfit` has 1.00 train agree and 0.00 val agree; `s_good` has 0.95 train agree and 1.00 val agree.
    # Zero-leakage selector MUST pick `s_overfit` on train, score it ONCE on val, fail, and return a HOLE
    # (NEVER continuing the loop to select `s_good`!).
    sym_overfit = y_all.astype(np.float64).copy()
    sym_overfit[vs:] = (sym_overfit[vs:] + 1) % C
    sym_good = y_all.astype(np.float64).copy()
    sym_good[:2, 0] = (sym_good[:2, 0] + 1) % C  # 126/128 = 0.984 < 1.0 on train, 1.0 on val
    delta_hi = np.zeros((B, T, d), dtype=np.float32)
    delta_hi[:, :, 0] = sym_overfit.astype(np.float32) * 2.0
    delta_lo = np.zeros((B, T, d), dtype=np.float32)
    delta_lo[:, :, 1] = sym_good.astype(np.float32)
    ledger_a = {
        "s_overfit": LedgerStream("s_overfit", "int", "in", delta_hi, sym_overfit, domain=C),
        "s_good": LedgerStream("s_good", "int", "in", delta_lo, sym_good, domain=C),
    }
    ex_a, k_a, _, _ = _extract_final_readout(lst, base_run, ledger_a, G_U, vs, x, cfg)
    assert k_a == "hole", f"leaked val split to skip s_overfit and pick {ex_a}"

    # Case B: Bool polarity (`b0` vs `(not b0)`) selected strictly on `tr_sl`
    lst_b = asm.Listing(
        arch="btga", n=T, readout="all", causal=False, pos_embed=True,
        heads=1, head_dim=4, mlp_dim=0, d=d, vocab=2, out=2,
        embed=np.eye(2, d, dtype=np.float32), pos=np.zeros((T, d), dtype=np.float32),
        layers=[], reads=np.eye(2, d, dtype=np.float32),
    )
    xb = torch.randint(0, 2, (B, T), generator=torch.Generator().manual_seed(302))
    yb = xb.numpy().astype(np.int64)
    lg_b = np.zeros((B, T, 2), dtype=np.float32)
    lg_b[np.arange(B)[:, None], np.arange(T)[None, :], yb] = 5.0
    run_b = interp.Run(resid={"output": torch.from_numpy(r_out)}, logits=torch.from_numpy(lg_b), setup=())
    sym_b = yb.astype(np.float64).copy()
    sym_b[vs:] = 1.0 - sym_b[vs:]  # matches `b0` on train, `(not b0)` on val!
    db = np.zeros((B, T, d), dtype=np.float32)
    db[:, :, 0] = sym_b.astype(np.float32)
    ex_b, k_b, _, _ = _extract_final_readout(
        lst_b, run_b, {"b0": LedgerStream("b0", "bool", ["=", "in", 1], db, sym_b, domain=2)},
        (lst_b.reads.T @ lst_b.reads).astype(np.float64), vs, xb, cfg,
    )
    assert k_b == "hole", f"leaked val split to invert bool polarity: {ex_b}"

    # Case C: `argmax` vs `argmin` selected strictly on `tr_sl`
    sym_vec = np.zeros((B, T, C), dtype=np.float64)
    sym_vec[np.arange(B)[:, None], np.arange(T)[None, :], y_all] = 1.0
    sym_vec[vs:] = -sym_vec[vs:]  # `argmax` on train, `argmin` on val!
    dv = np.zeros((B, T, d), dtype=np.float32)
    dv[:, :, :C] = sym_vec.astype(np.float32)
    ex_v, k_v, _, _ = _extract_final_readout(
        lst, base_run, {"v0": LedgerStream("v0", "vec", ["hist", "in"], dv, sym_vec, domain=C)},
        G_U, vs, x, cfg,
    )
    assert k_v == "hole", f"leaked val split to pick argmin: {ex_v}"

    # Case D: 0-MLP `cumsum` sort selected strictly on `tr_sl` (matching ONLY on `va_sl` must return HOLE!)
    hist_sym = np.eye(C, dtype=np.float64)[y_all].mean(axis=1, keepdims=True)
    hist_sym = np.broadcast_to(hist_sym, (B, T, C)).copy()
    pos_sym = np.broadcast_to(np.arange(T, dtype=np.float64)[None, :], (B, T)).copy()
    cdf = np.cumsum(hist_sym, axis=-1) * float(T)
    sorted_y = np.argmax(pos_sym[..., None] < cdf - 1e-6, axis=-1)
    sorted_y = np.where(~(pos_sym[..., None] < cdf - 1e-6).any(axis=-1), C - 1, sorted_y)
    tgt_d = sorted_y.copy()
    tgt_d[:vs] = (tgt_d[:vs] + 1) % C  # fails on train, exact on val!
    lg_d = np.zeros((B, T, C), dtype=np.float32)
    lg_d[np.arange(B)[:, None], np.arange(T)[None, :], tgt_d] = 5.0
    run_d = interp.Run(resid={"output": torch.from_numpy(r_out)}, logits=torch.from_numpy(lg_d), setup=())
    dv_d = np.zeros((B, T, d), dtype=np.float32)
    dv_d[:, :, :C] = hist_sym.astype(np.float32)
    dp_d = np.zeros((B, T, d), dtype=np.float32)
    dp_d[:, :, 0] = pos_sym.astype(np.float32)
    ex_d, k_d, _, _ = _extract_final_readout(
        lst, run_d,
        {
            "v0": LedgerStream("v0", "vec", ["hist", "in"], dv_d, hist_sym, domain=C),
            "pos": LedgerStream("pos", "int", "pos", dp_d, pos_sym, domain=T, is_pos=True, is_pos_clock=True),
        },
        G_U, vs, x, cfg,
    )
    assert k_d == "hole", f"leaked val split into 0-MLP cumsum sort: {ex_d}"


def test_wave3b_p1_decompile_readout_last_fallback_prepared_and_train_2a_vs_2b(monkeypatch: pytest.MonkeyPatch):
    """P1: `decompile` passes `prepared`, supports `readout='last'` + `vocab=None` with `inject_resid`,
    exposes `backbone_only`, and compares Stage 2A vs 2B strictly on `x[:vs]`."""
    import tga_algzoo.analysis.lens as lens_mod
    import tga_algzoo.decompile as dec_mod
    from tga_algzoo.decompile import DecompileResult
    from tga_algzoo.etaoin import interp

    # 1. `backbone_only` field on `DecompileConfig`
    assert DecompileConfig().backbone_only is False
    assert DecompileConfig(backbone_only=True).backbone_only is True

    # 2. `readout="last"` discrete with `inject_resid` runs Stage 2B cleanly (zero AssertionError!)
    lst_last = compile_program("(hybrid (n 6) (in 4) (out 4) (readout last) (prev in 1))")
    x_last = torch.randint(0, 4, (16, 6), generator=torch.Generator().manual_seed(310))
    inj_last = {(0, "attn"): torch.zeros((16, 6, lst_last.d), dtype=torch.float32)}
    prep_last = interp.prepare_listing(lst_last, torch.device("cpu"), torch.float32, logits_only=False)
    seen_prep: list[object] = []
    orig_fit = lens_mod.fit_rs_lenses

    def _spy_fit(*a, **kw):
        seen_prep.append(kw.get("prepared"))
        return orig_fit(*a, **kw)

    monkeypatch.setattr(lens_mod, "fit_rs_lenses", _spy_fit)
    res_last = decompile(
        lst_last, x_last,
        inject_resid=inj_last, prepared=prep_last,
        config=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=True, skip_local_causal=True, verify_subcircuit=False),
    )
    assert seen_prep and seen_prep[0] is prep_last, "fit_rs_lenses did not receive caller prepared listing"
    assert res_last.program.readout == "last"
    assert res_last.stats["check_issues"] == []

    # 3. `vocab=None` with `inject_resid` returns clean hole-only fallback (no AssertionError!)
    lst_val = compile_program("(hybrid (n 6) val (out real) (readout last) (max-of x))")
    x_val = torch.randn(16, 6, generator=torch.Generator().manual_seed(311))
    inj_val = {(0, "attn"): torch.zeros((16, 6, lst_val.d), dtype=torch.float32)}
    res_fb = decompile(
        lst_val, x_val,
        inject_resid=inj_val,
        config=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
    )
    assert res_fb.hole_fraction == 1.0
    assert res_fb.stats["pass"] == "fallback_hole"
    assert res_fb.stats["check_issues"] == []

    # 4. Stage 2A vs Stage 2B comparison uses train split `x[:vs]` (NOT held-out `eval_agree`!)
    d, V, T = 8, 4, 4
    ly0 = asm.Layer(
        mixer="btga", q=np.zeros((1, 2, d), dtype=np.float32), k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None], gamma=np.ones((1, 2), dtype=np.float32),
        ov=np.zeros((1, 2, 3, d), dtype=np.float32), mlp=np.zeros((2, 3, d), dtype=np.float32),
    )
    lst_cmp = asm.Listing(
        arch="btga", n=T, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=np.eye(V, d, dtype=np.float32), pos=None, layers=[ly0],
        reads=np.eye(V, d, dtype=np.float32) * 3.0,
    )
    x_cmp = torch.randint(0, V, (16, T), generator=torch.Generator().manual_seed(312))
    # Stage 2A program is `(% (+ in 1) 4)` (0% on x_tr!), yet has fake high `eval_agree=0.80` on val.
    # Stage 2B program is `(* (one-hot in) 4.0)` (100% on x_tr!), yet has fake low `eval_agree=0.10` on val.
    # Strictly train-based selector MUST pick Stage 2B!
    prog_2a = shrdlu.parse_program(f"(btga (n {T}) (in {V}) (out {V}) (readout all) (% (+ in 1) {V}))")
    prog_2b = shrdlu.parse_program(f"(btga (n {T}) (in {V}) (out {V}) (readout all) (* (one-hot in) 4.0))")
    r_2a = DecompileResult(prog_2a, shrdlu.format_program(prog_2a), [], 0.80, 0.20, {"pass": "ledger", "check_issues": []})
    r_2b = DecompileResult(
        prog_2b, shrdlu.format_program(prog_2b), [], 0.10, 0.10,
        {"pass": "dual_lens", "check_issues": [], "circuits_lifted": 2, "refine_rules": 1, "symbolic_eval": {"symbolic_active_pos_frac": 0.0}},
    )
    monkeypatch.setattr(dec_mod, "_lift_ledger_peel_loop", lambda *a, **kw: (r_2a, {}))
    monkeypatch.setattr(dec_mod, "_lift_dual_lens_pass", lambda *a, **kw: r_2b)
    out_cmp = decompile(lst_cmp, x_cmp, config=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False))
    assert out_cmp.stats["pass"] == "dual_lens", "prefer_dual must compare Stage 2A vs 2B on train split x[:vs]!"


def test_wave3b_p1_expr_may_be_none_nullable_operands():
    """P1: `_expr_may_be_none` propagates nullability from value/source operands, `ref` indices, arithmetic,
    `kth-largest`, and `ptr-hop` (`k >= 1`)."""
    from tga_algzoo.decompile.ledger import _expr_may_be_none

    p_null = ["prev", "in", 1]
    # Even with a concrete default `0`, a nullable value/source operand can still return `'none`!
    assert _expr_may_be_none(["gather", p_null, "pos", 0])
    assert _expr_may_be_none(["latch", ["=", "in", 1], p_null, 0])
    assert _expr_may_be_none(["prev-same", "in", p_null, 0])
    assert _expr_may_be_none(["dict-lookup", "in", p_null, "in", 0])
    assert _expr_may_be_none(["lookup", "in", p_null, "in", 0])
    assert _expr_may_be_none(["lookup-last", "in", p_null, "in", 0])
    assert _expr_may_be_none(["prev", p_null, 1, 0])
    # Non-nullable value/source + concrete default -> False
    assert not _expr_may_be_none(["gather", "in", "pos", 0])
    assert not _expr_may_be_none(["latch", ["=", "in", 1], "in", 0])
    assert not _expr_may_be_none(["prev", "in", 1, 0])
    # `ref` index argument nullability
    assert _expr_may_be_none(["ref", ["vec", 0, 1, 2], p_null])
    assert not _expr_may_be_none(["ref", ["vec", 0, 1, 2], "in"])
    # Arithmetic / min / max / abs
    for op in ("+", "-", "*", "/", "%", "min", "max"):
        assert _expr_may_be_none([op, p_null, 1])
        assert not _expr_may_be_none([op, "in", 1])
    assert _expr_may_be_none(["abs", p_null])
    assert not _expr_may_be_none(["abs", "in"])
    # `kth-largest` and `ptr-hop`
    assert _expr_may_be_none(["kth-largest", 2, "x"])
    assert _expr_may_be_none(["ptr-hop", 1, "in", "in"])
    assert _expr_may_be_none(["ptr-hop", 2, "in", "in"])
    assert not _expr_may_be_none(["ptr-hop", 0, "in", "in"])
    assert _expr_may_be_none(["ptr-hop", 0, p_null, "in"])


def test_wave3b_p2_subspace_peel_strict_dof_and_head_dof_attribution(monkeypatch: pytest.MonkeyPatch):
    """P2: Frobenius subspace peel re-checks `strict_dof` (`e_dof < sym_prov_dof`) and attributes `head_dof`
    strictly according to where head Q/K/ALPHA/BETA control units land."""
    import tga_algzoo.decompile.ledger as ledger_mod
    from tga_algzoo.decompile.ledger import _lift_ledger_pass
    from tga_algzoo.decompile.ledger.types import _KernelInfo

    B, T, d, C = 64, 4, 8, 4
    x = torch.randint(0, C, (B, T), generator=torch.Generator().manual_seed(320))
    iv = x.numpy()
    rng = np.random.default_rng(321)

    # Head 0 has 2 OV units: OV 0.0 writes strictly into dim 0 (aligned with `(= in 0)`),
    # OV 0.1 writes strictly into dim 4 (unrelated orthogonal residual -> active perp_kl!).
    # Because OV 0.1 lands in `res_units`, head 0's Q/K control units (high head_dof!) MUST land in `res_units`
    # so `sym_head_dof == 0` and `sym_prov_dof == sym_own`!
    lst = asm.Listing(
        arch="btga", n=T, readout="all", causal=False, pos_embed=True,
        heads=1, head_dim=2, mlp_dim=0, d=d, vocab=C, out=C,
        embed=np.eye(C, d, dtype=np.float32), pos=np.zeros((T, d), dtype=np.float32),
        layers=[asm.Layer(
            mixer="btga",
            q=np.ones((1, 2, d), dtype=np.float32),
            k=np.ones((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            gamma=np.ones((1, 2), dtype=np.float32),
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((0, 3, d), dtype=np.float32),
        )],
        reads=np.eye(C, d, dtype=np.float32) * 3.0,
    )
    lst.routing_block_size = 0
    # Give OV 0.0 tiny own_dof (only 2 nonzero weights) and OV 0.1 tiny own_dof (2 weights),
    # while Q/K have huge `head_dof` (~32). If `head_dof` were wrongly credited to `sym_units`,
    # `sym_prov_dof` would be 34 > e_dof; with strict attribution, `sym_prov_dof = 2 <= e_dof = 2`!
    lst.layers[0].ov[0, 0, 1, 0] = 1.0
    lst.layers[0].ov[0, 0, 2, 0] = 2.0
    lst.layers[0].ov[0, 1, 1, 1] = 1.0
    lst.layers[0].ov[0, 1, 2, 1] = 2.0

    sig_sym = (iv == 0).astype(np.float32)
    sig_perp = rng.normal(0.0, 1.5, size=(B, T)).astype(np.float32)
    ov_syn = np.stack([sig_sym, sig_perp], axis=-1)  # [B, T, 2]
    delta_syn = np.zeros((B, T, d), dtype=np.float32)
    delta_syn[:, :, 0] = 2.0 * sig_sym
    delta_syn[:, :, 1] = 2.0 * sig_perp
    anchor = np.zeros((B, T, d), dtype=np.float32)
    anchor[:, :, 7] = 1.0

    base_r = asm.interpret(lst, x, dtype=torch.float32)
    base_r.layers[0]["ov"] = torch.from_numpy(ov_syn)
    base_r.resid["output"] = torch.from_numpy(delta_syn + anchor)
    base_r.logits = (
        torch.nn.functional.rms_norm(base_r.resid["output"], (d,), None, asm.EPS)
        @ torch.from_numpy(lst.reads.T)
    )
    ki_h0 = _KernelInfo(expr="uniform", score_expr=0, kind="uniform", units=["L0 Q 0.0", "L0 K 0.0"], bank_dof=32)
    ov_bk = [{
        "ov_units": [(0, 0), (0, 1)], "kind": "bool", "domain": 2,
        "expr": ["=", "in", 0], "kernel": ki_h0, "note": "test peel strict_dof",
    }]
    monkeypatch.setattr(asm, "interpret", lambda l_arg, x_arg, **kw: base_r if l_arg is lst else asm.interp.interpret(l_arg, x_arg, **kw))
    monkeypatch.setattr(ledger_mod, "_factor_btga_head_kernel", lambda *a, **kw: ki_h0)
    monkeypatch.setattr(ledger_mod, "_lift_btga_ov_groups", lambda *a, **kw: (ov_bk, []))

    # With strict_dof=True: e_dof(["=", "in", 0]) == 2 == sym_prov_dof (2 own + 0 head_dof) -> MUST NOT commit split!
    res_strict, _ = _lift_ledger_pass(
        lst, x, cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False, strict_dof=True),
        dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    assert not any((not pv.get("is_hole")) and "subspace peel" in pv.get("notes", "") for pv in res_strict.provenance), (
        f"strict_dof=True should block Frobenius split when e_dof >= sym_prov_dof: {res_strict.provenance}"
    )

    # With strict_dof=False: split commits, and `head_dof` (32) lands on the hole `res_units`, NOT `st_sym`!
    res_lax, _ = _lift_ledger_pass(
        lst, x, cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False, strict_dof=False),
        dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    peel_sym = [pv for pv in res_lax.provenance if (not pv.get("is_hole")) and "subspace peel" in pv.get("notes", "")]
    peel_res = [pv for pv in res_lax.provenance if pv.get("is_hole") and "orthogonal residual" in pv.get("notes", "")]
    if peel_sym and peel_res:
        assert peel_sym[0]["bank_dof"] == 2, f"head_dof wrongly attributed to st_sym: {peel_sym[0]}"
        assert peel_res[0]["bank_dof"] == 34, f"head_dof missing from st_res: {peel_res[0]}"


def test_wave3b_p0_mps_build_ledger_env_no_float64():
    """P0: `_build_ledger_env` never constructs `torch.float64` tensors on MPS."""
    from tga_algzoo.decompile.ledger import LedgerStream
    from tga_algzoo.decompile.ledger import composite as dc

    B, T, d = 8, 4, 4
    ledger = {
        "r0": LedgerStream("r0", "real", "x", np.zeros((B, T, d), dtype=np.float32), np.ones((B, T), dtype=np.float64)),
        "v0": LedgerStream("v0", "vec", ["hist", "in"], np.zeros((B, T, d), dtype=np.float32), np.ones((B, T, 3), dtype=np.float64), domain=3),
    }
    x_cpu = torch.zeros((B, T), dtype=torch.long)
    env_cpu = dc._build_ledger_env(ledger, x_cpu, 4)
    assert env_cpu["r0"].data.dtype == torch.float64
    assert env_cpu["v0"].data.dtype == torch.float64
    if torch.backends.mps.is_available():
        x_mps = x_cpu.to("mps")
        env_mps = dc._build_ledger_env(ledger, x_mps, 4)
        assert env_mps["r0"].data.dtype == torch.float32 and env_mps["r0"].data.device.type == "mps"
        assert env_mps["v0"].data.dtype == torch.float32 and env_mps["v0"].data.device.type == "mps"


def test_wave4b_p0_vocab_size_not_overridden_by_lst_out(monkeypatch: pytest.MonkeyPatch):
    """P0: `_eval_expr_on_env` and `_eval_dual_on_train` preserve `lst.vocab` (never clobber with `lst.out`)."""
    import tga_algzoo.decompile as dec_mod
    from tga_algzoo.decompile import DecompileResult
    from tga_algzoo.decompile.ledger import _eval_expr_on_env

    B, T, V, C, d = 16, 6, 8, 2, 8  # majority-like: vocab=8 != out=2
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        gamma=np.ones((1, 2), dtype=np.float32),
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
    )
    reads = np.zeros((C, d), dtype=np.float32)
    reads[0, 0] = 4.0
    reads[1, 1] = 4.0
    embed = np.zeros((V, d), dtype=np.float32)
    # Tokens 0..3 -> class 0, tokens 4..7 -> class 1
    embed[:4, 0] = 1.0
    embed[4:, 1] = 1.0
    lst = asm.Listing(
        arch="btga", n=T, readout="last", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=C,
        embed=embed, pos=None, layers=[ly0], reads=reads,
    )
    x = torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(401))

    # 1. `_eval_expr_on_env`: `(domain in)` == 8 and `(hist in)` has width 8 with exact empirical counts!
    sv_dom = _eval_expr_on_env(lst, ["domain", "in"], x, [])
    assert sv_dom is not None
    assert int(sv_dom.data[0, 0].item()) == V

    sv_hist = _eval_expr_on_env(lst, ["hist", "in"], x, [])
    assert sv_hist is not None and sv_hist.kind == "vec"
    assert tuple(sv_hist.data.shape) == (B, T, V)
    want_hist = torch.nn.functional.one_hot(x, num_classes=V).to(torch.float64).mean(dim=1, keepdim=True).expand(B, T, V)
    assert torch.allclose(sv_hist.data.double(), want_hist, atol=1e-6)

    # 2. `_eval_dual_on_train`: Stage 2B program using `(domain in)` / `(hist in)` on `vocab=8, out=2`
    #    must evaluate cleanly without corrupting `(domain in)` to `lst.out=2`!
    prog_2a = shrdlu.parse_program(
        f"(btga (n {T}) (in {V}) (out {C}) (readout last) (? (from in) (type (int {C}))))"
    )
    # Build a valid score-vec of length `out=2` that reads `(hist in)` (width 8) and checks `(= (domain in) 8)`.
    prog_2b = shrdlu.parse_program(
        f"(btga (n {T}) (in {V}) (out {C}) (readout last) "
        f"(let ((h (hist in))) "
        f"(if (= (domain in) {V}) "
        f"(if (< in 4) (vec 2.0 0.0) (vec 0.0 2.0)) "
        f"(vec 0.0 0.0))))"
    )
    assert shrdlu.check_program(prog_2b) == []
    r_2a = DecompileResult(prog_2a, shrdlu.format_program(prog_2a), [], None, 1.0, {"pass": "ledger", "check_issues": []})
    r_2b = DecompileResult(
        prog_2b, shrdlu.format_program(prog_2b), [], 1.0, 0.0,
        {"pass": "dual_lens", "check_issues": [], "circuits_lifted": 1, "refine_rules": 1, "symbolic_eval": {"symbolic_active_pos_frac": 1.0}},
    )
    monkeypatch.setattr(dec_mod, "_lift_ledger_peel_loop", lambda *a, **kw: (r_2a, {}))
    monkeypatch.setattr(dec_mod, "_lift_dual_lens_pass", lambda *a, **kw: r_2b)
    res_d = decompile(lst, x, config=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False))
    assert res_d.stats["pass"] == "dual_lens", "Stage 2B program using (domain in)/(hist in) must succeed on vocab!=out"


def test_wave4b_p2_fold_macros_never_leaks_unbound_at_j():
    """P2: `_fold_macros_expr` never folds `attend` into `lookup`/`gather` if any subexpr keeps `(at j ...)`."""
    from tga_algzoo.decompile.ledger.local import _fold_macros_expr

    # 1. Both sides of `=` reference `(at j ...)` -> MUST NOT fold to illegal `(lookup (prev in 1) in (at j in))`!
    ex_bad_lu = ["attend", ["j"], ["if", ["=", ["at", "j", "in"], ["at", "j", ["prev", "in", 1]]], 0, float("-inf")], ["at", "j", "in"]]
    folded_lu = _fold_macros_expr(ex_bad_lu)
    assert folded_lu[0] == "attend", f"leaked unbound (at j ...): {folded_lu}"
    prog_lu = shrdlu.Program(arch="hybrid", n=6, vocab=4, out=4, readout="all", body=[folded_lu])
    assert shrdlu.check_program(prog_lu) == []

    # 2. `gather` pattern where query side still contains `(at j ...)` -> MUST NOT fold!
    ex_bad_g = ["attend", ["j"], ["if", ["=", ["at", "j", "in"], ["at", "j", "pos"]], 0, float("-inf")], ["at", "j", "in"]]
    assert _fold_macros_expr(ex_bad_g)[0] == "attend"

    # 3. Default argument contains `(at j ...)` -> MUST NOT fold!
    ex_bad_def = ["attend", ["j"], ["if", ["=", "in", ["at", "j", "pos"]], 0, float("-inf")], ["at", "j", "in"], ["at", "j", "in"]]
    assert _fold_macros_expr(ex_bad_def)[0] == "attend"

    # 4. Valid `lookup` and `gather` patterns (no unbound `j`) STILL fold cleanly!
    ex_ok_lu = ["attend", ["j"], ["if", ["=", "in", ["at", "j", ["prev", "in", 1]]], 0, float("-inf")], ["at", "j", "in"]]
    assert _fold_macros_expr(ex_ok_lu) == ["lookup", ["prev", "in", 1], "in", "in"]
    ex_ok_g = ["attend", ["j"], ["if", ["=", "in", ["at", "j", "pos"]], 0, float("-inf")], ["at", "j", "in"]]
    assert _fold_macros_expr(ex_ok_g) == ["gather", "in", "in"]


def test_wave4b_p2_caller_ug_edges_preserved_when_trace_edges_false():
    """P2: `decompile(..., ug_edges=custom, config=DecompileConfig(trace_edges=False))` preserves `ug_edges`."""
    lst = compile_program("(hybrid (n 5) (in 4) (out 4) (readout all) (prev in 1))")
    x = torch.randint(0, 4, (16, 5), generator=torch.Generator().manual_seed(403))
    custom_edges = [{"source": "token", "target": "output", "share": 0.75}]
    res = decompile(
        lst, x,
        ug_edges=custom_edges,
        config=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
    )
    assert res.edges == custom_edges
    assert res.stats["edges_traced"] == 1

    # Also verify `ug_edges=None` with `trace_edges=False` cleanly normalizes to `[]`.
    res_none = decompile(
        lst, x,
        ug_edges=None,
        config=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
    )
    assert res_none.edges == []


def test_wave4b_p2_algzoo_rnn_readout_all():
    """P2: `AlgZooRNN` respects `readout='all'` (returning `(B, T, out)`) and preserves `readout='last'`."""
    for task, expected_out in (("rank", 6), ("running_max", 1)):
        cfg_all = ModelConfig(task=task, seq_len=6, arch="rnn", d_model=8)
        assert cfg_all.readout == "all"
        m_all = build_model(cfg_all, seed=404)
        x = torch.randn(4, 6, generator=torch.Generator().manual_seed(405))
        y_all = m_all(x)
        yc_all, cache_all = m_all.forward_with_cache(x)
        assert tuple(y_all.shape) == (4, 6, expected_out)
        assert tuple(yc_all.shape) == (4, 6, expected_out)
        assert torch.allclose(y_all, yc_all, atol=1e-6)
        assert cache_all.final_hidden is not None and tuple(cache_all.final_hidden.shape) == (4, 6, 8)
        assert cache_all.rnn_states is not None and torch.allclose(cache_all.final_hidden, cache_all.rnn_states)

    cfg_last = ModelConfig(task="argmax", seq_len=6, arch="rnn", d_model=8)
    assert cfg_last.readout == "last"
    m_last = build_model(cfg_last, seed=406)
    x_l = torch.randn(4, 6, generator=torch.Generator().manual_seed(407))
    y_l = m_last(x_l)
    yc_l, cache_l = m_last.forward_with_cache(x_l)
    assert tuple(y_l.shape) == (4, 6)
    assert torch.allclose(y_l, yc_l, atol=1e-6)
    assert cache_l.final_hidden is not None and tuple(cache_l.final_hidden.shape) == (4, 8)


def test_wave4b_p1_incremental_ledger_env_equivalence_and_fallback(monkeypatch: pytest.MonkeyPatch):
    """P1-Perf: Incremental `ledger_env` passes `initial_env` in `_lift_ledger_pass`/`_extract_final_readout`
    and matches full `current_bindings()` evaluation identically (falling back only when a binding is absent)."""
    import tga_algzoo.decompile.ledger as ledger_mod
    from tga_algzoo.decompile.ledger import LedgerStream, _eval_expr_on_env, _lift_ledger_pass
    from tga_algzoo.decompile.ledger import local as local_mod
    from tga_algzoo.decompile.ledger.local import _extract_final_readout
    from tga_algzoo.decompile.ledger.types import _eval_expr_with_env

    lst = compile_program("(hybrid (n 6) (in 4) (out 4 none) (readout all) (prev in 1))")
    x = torch.randint(0, 4, (64, 6), generator=torch.Generator().manual_seed(408))

    # 1. Direct `_eval_expr_with_env` equivalence + fallback on missing binding
    b0 = [("s0", ["prev", "in", 1]), ("s1", ["if", ["=", "in", 0], 1, 0])]
    sv0 = _eval_expr_on_env(lst, b0[0][1], x, [])
    sv1 = _eval_expr_on_env(lst, b0[1][1], x, [])
    assert sv0 is not None and sv1 is not None
    env_full = {"s0": sv0, "s1": sv1}
    env_partial = {"s0": sv0}

    for cand in (["if", ["none?", "s0"], 0, "s0"], ["+", "s1", 1]):
        fast = _eval_expr_with_env(lst, cand, x, b0, env_full)
        slow = _eval_expr_on_env(lst, cand, x, b0)
        fb = _eval_expr_with_env(lst, cand, x, b0, env_partial)
        assert fast is not None and slow is not None and fb is not None
        assert torch.equal(fast.data, slow.data) and torch.equal(fb.data, slow.data)

    # 2. Verify `_lift_ledger_pass` actively passes non-None `initial_env` to `_eval_expr_on_env`
    seen_initial_envs: list[object] = []
    orig_eval = ledger_mod._eval_expr_on_env

    def _spy_eval(*a, **kw):
        seen_initial_envs.append(kw.get("initial_env"))
        return orig_eval(*a, **kw)

    monkeypatch.setattr(ledger_mod, "_eval_expr_on_env", _spy_eval)
    res, _ = _lift_ledger_pass(
        lst, x,
        cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
        dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    assert res.eval_agree is not None and res.eval_agree >= 0.99
    assert seen_initial_envs and all(e is not None for e in seen_initial_envs), (
        f"expected incremental initial_env on every _lift_ledger_pass eval, got {seen_initial_envs}"
    )

    # 3. Verify `_extract_final_readout` uses `shrdlu.slice_env(ledger_env, ...)` and passes `initial_env`
    base_r = asm.interpret(lst, x, dtype=torch.float32)
    W_U = lst.reads.astype(np.float64)
    G_U = W_U.T @ W_U
    vs = x.shape[0] // 2
    led = {
        "in": LedgerStream("in", "int", "in", base_r.writes["token"].numpy(), x.numpy().astype(np.float64), domain=4),
        "s0": LedgerStream(
            "s0", "int", ["if", ["=", "in", 0], ["prev", "in", 1], 0],
            base_r.resid["output"].numpy(), np.where(x.numpy() == 0, sv0.data.numpy(), 0).astype(np.float64),
            domain=4, is_none=sv0.is_none.numpy() if sv0.is_none is not None else None,
        ),
    }
    ex_no_env = _extract_final_readout(lst, base_r, led, G_U, vs, x, DecompileConfig())
    ro_envs: list[object] = []
    orig_local_eval = local_mod._eval_expr_on_env

    def _spy_local_eval(*a, **kw):
        ro_envs.append(kw.get("initial_env"))
        return orig_local_eval(*a, **kw)

    monkeypatch.setattr(local_mod, "_eval_expr_on_env", _spy_local_eval)
    ex_with_env = _extract_final_readout(lst, base_r, led, G_U, vs, x, DecompileConfig(), ledger_env={"s0": sv0})
    assert ex_with_env[:3] == ex_no_env[:3]
    assert ro_envs and all(e is not None for e in ro_envs)


def test_wave5b_p0_out_of_range_and_unmapped_none_not_clamped_in_eval_agree():
    """P0: Out-of-range int preds (-999 / +999) and unmapped 'none never match via clamping."""
    from tga_algzoo.decompile.ledger import _eval_program_vs_logits

    lst_all = compile_program("(hybrid (n 5) (in 4) (out 4) (readout all) in)")
    lst_last = compile_program("(hybrid (n 5) (in 4) (out 4) (readout last) in)")
    x = torch.randint(0, 4, (16, 5), generator=torch.Generator().manual_seed(501))

    # Logits firmly predicting class 0 or class 3 (lst.out - 1)
    logits_all_0 = torch.zeros((16, 5, 4), dtype=torch.float64)
    logits_all_0[..., 0] = 10.0
    logits_all_3 = torch.zeros((16, 5, 4), dtype=torch.float64)
    logits_all_3[..., 3] = 10.0
    logits_last_0 = logits_all_0[:, -1, :]
    logits_last_3 = logits_all_3[:, -1, :]

    # -999 must NOT clamp to 0; +999 must NOT clamp to out-1
    p_neg_all = shrdlu.Program(arch="hybrid", n=5, vocab=4, out=4, readout="all", body=[["-", "in", 1000]])
    p_pos_all = shrdlu.Program(arch="hybrid", n=5, vocab=4, out=4, readout="all", body=[["+", "in", 1000]])
    p_neg_last = shrdlu.Program(arch="hybrid", n=5, vocab=4, out=4, readout="last", body=[["-", "in", 1000]])
    p_pos_last = shrdlu.Program(arch="hybrid", n=5, vocab=4, out=4, readout="last", body=[["+", "in", 1000]])
    assert _eval_program_vs_logits(lst_all, p_neg_all, x, logits_all_0) == 0.0
    assert _eval_program_vs_logits(lst_all, p_pos_all, x, logits_all_3) == 0.0
    assert _eval_program_vs_logits(lst_last, p_neg_last, x, logits_last_0) == 0.0
    assert _eval_program_vs_logits(lst_last, p_pos_last, x, logits_last_3) == 0.0

    # Valid in-range predictions still score 1.0
    p_zero_last = shrdlu.Program(arch="hybrid", n=5, vocab=4, out=4, readout="last", body=[0])
    p_three_last = shrdlu.Program(arch="hybrid", n=5, vocab=4, out=4, readout="last", body=[3])
    assert _eval_program_vs_logits(lst_last, p_zero_last, x, logits_last_0) == 1.0
    assert _eval_program_vs_logits(lst_last, p_three_last, x, logits_last_3) == 1.0

    # Unmapped `'none` (none_class_index=None) must NOT match class 0, while mapped `(out 3 none)` matches class 3
    p_none_unmapped = shrdlu.Program(
        arch="hybrid", n=5, vocab=4, out=4, readout="all",
        body=[["prev", "in", 1]],
    )
    # At t=0 `prev in 1` is 'none; set x[:, :4] = 0 so t>=1 equals 0 while t=0 is unmapped 'none -> 4/5 = 0.8
    x_zero = torch.zeros((16, 5), dtype=torch.long)
    ag_unmapped = _eval_program_vs_logits(lst_all, p_none_unmapped, x_zero, logits_all_0)
    assert ag_unmapped is not None and abs(ag_unmapped - 0.8) < 1e-6

    p_none_mapped = shrdlu.parse_program(
        "(hybrid (n 5) (in 4) (out 3 none) (readout all) (prev in 1))"
    )
    # At t=0 `prev in 1` maps 'none -> class 3 (matches logits_all_3); at t>=1 it is 0 (mismatches class 3) -> 1/5 = 0.2
    ag_mapped = _eval_program_vs_logits(lst_all, p_none_mapped, x_zero, logits_all_3)
    assert ag_mapped is not None and abs(ag_mapped - 0.2) < 1e-6


def test_wave5b_p1_vec_tie_breaking_under_readout_last():
    """P1: `vec` tie-breaking uses `ev_res.logits` so it works under `readout='last'` (2D [B, C])."""
    from tga_algzoo.decompile.ledger import _eval_program_vs_logits

    lst_last = compile_program("(hybrid (n 5) (in 4) (out 4) (readout last) in)")
    x = torch.randint(0, 4, (16, 5), generator=torch.Generator().manual_seed(502))

    # Program returning a 4-dim vec with an exact max tie between classes 1 and 2 (argmax picks 1)
    prog_tie = shrdlu.Program(
        arch="hybrid", n=5, vocab=4, out=4, readout="last",
        body=[["vec", 0.0, 5.0, 5.0, 0.0]],
    )
    # Model prefers class 2 (tied for max in the symbolic vec) -> must score 1.0!
    logits_c2 = torch.zeros((16, 4), dtype=torch.float64)
    logits_c2[:, 2] = 10.0
    assert _eval_program_vs_logits(lst_last, prog_tie, x, logits_c2) == 1.0

    # Model prefers class 3 (NOT tied for max) -> must score 0.0!
    logits_c3 = torch.zeros((16, 4), dtype=torch.float64)
    logits_c3[:, 3] = 10.0
    assert _eval_program_vs_logits(lst_last, prog_tie, x, logits_c3) == 0.0

    # Constant vec must NOT trigger tie-breaking credit!
    prog_const = shrdlu.Program(
        arch="hybrid", n=5, vocab=4, out=4, readout="last",
        body=[["vec", 1.0, 1.0, 1.0, 1.0]],
    )
    assert _eval_program_vs_logits(lst_last, prog_const, x, logits_c2) == 0.0


def test_wave5b_p1_joint_multihead_btga_total_bank_dof_no_double_count(monkeypatch: pytest.MonkeyPatch):
    """P1: Joint multi-head bTGA promotion subtracts superseded holes' `own_dof` from `total_bank_dof`."""
    import tga_algzoo.decompile.ledger as ledger_mod
    from tga_algzoo.decompile.ledger import _lift_ledger_pass

    # Compile 1-layer reverse, then clone its single attention head into 2 heads that split the
    # true write 50/50 PLUS an equal-and-opposite nuisance write that cancels ONLY jointly!
    lst1 = compile_program(
        "(btga (n 6) (in 4) (out 4) (readout all) bidirectional ape (gather in (- (- n 1) pos)))"
    )
    ly1 = lst1.layers[0]
    d = lst1.d
    D1 = ly1.head_dim
    # Expand head_dim by +1 so we can add an equal-and-opposite nuisance channel on heads 0 & 1
    D2 = D1 + 1
    q2 = np.zeros((2, D2, d), dtype=np.float32)
    k2 = np.zeros((2, D2, d), dtype=np.float32)
    B2 = np.broadcast_to(np.eye(D2, dtype=np.float32), (2, D2, D2)).copy()
    g2 = np.ones((2, D2), dtype=np.float32)
    ov2 = np.zeros((2, D2, 3, d), dtype=np.float32)
    for h in range(2):
        q2[h, :D1] = ly1.q[0]
        k2[h, :D1] = ly1.k[0]
        B2[h, :D1, :D1] = ly1.B[0]
        g2[h, :D1] = ly1.gamma[0]
        ov2[h, :D1, 0] = ly1.ov[0, :, 0]
        ov2[h, :D1, 1] = ly1.ov[0, :, 1]
        ov2[h, :D1, 2] = 0.5 * ly1.ov[0, :, 2]
        # Nuisance OV channel: value reads zero-mean `pos[0] - pos[1]` (independent of `reverse(in)`),
        # writing +/- into (reads[0] - reads[1]): 100% symmetric across heads 0 & 1 so each head
        # fails KL as a near-miss (>= 3x ctrl), yet head 0 + head 1 cancel completely!
        ov2[h, D1, 0] = 0.0
        ov2[h, D1, 1] = 2.0 * (lst1.pos[0] - lst1.pos[1])
        sign_h = 1.0 if h == 0 else -1.0
        ov2[h, D1, 2] = sign_h * 6.0 * (lst1.reads[0] - lst1.reads[1])

    ly2 = asm.Layer(
        mixer="btga", q=q2, k=k2, B=B2, gamma=g2, ov=ov2, mlp=ly1.mlp.copy(),
        attn_router=ly1.attn_router, mlp_router=ly1.mlp_router,
    )
    lst2 = asm.Listing(
        arch="btga", n=lst1.n, readout=lst1.readout, causal=lst1.causal, pos_embed=lst1.pos_embed,
        heads=2, head_dim=D2, mlp_dim=lst1.mlp_dim, d=d, vocab=lst1.vocab, out=lst1.out,
        embed=lst1.embed.copy(), pos=lst1.pos.copy(), layers=[ly2], reads=lst1.reads.copy(),
        routing_block_size=0, readout_router=None,
    )
    # Keep head 0 and head 1 as separate OV banks so each hits single-head near-miss and triggers
    # the joint multi-head bTGA promotion path in `_lift_ledger_pass`!
    orig_ov_groups = ledger_mod._lift_btga_ov_groups

    def _split_per_head(*a, **kw):
        banks, ejected = orig_ov_groups(*a, **kw)
        out_banks = []
        for bk in banks:
            by_h: dict[int, list[tuple[int, int]]] = {}
            for hh, cc in bk["ov_units"]:
                by_h.setdefault(hh, []).append((hh, cc))
            for hh in sorted(by_h):
                out_banks.append({**bk, "ov_units": by_h[hh]})
        return out_banks, ejected

    monkeypatch.setattr(ledger_mod, "_lift_btga_ov_groups", _split_per_head)
    x = torch.randint(0, 4, (128, 6), generator=torch.Generator().manual_seed(503))
    res, _ = _lift_ledger_pass(
        lst2, x,
        cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False, max_causal_kl=0.0001),
        dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    mh_pvs = [pv for pv in res.provenance if "joint L0 multi-head" in pv.get("notes", "")]
    assert mh_pvs, f"expected joint multi-head bTGA promotion, got provenance={res.provenance}"
    feeder_pvs = [pv for pv in res.provenance if pv.get("kind") == "feeder"]
    assert len(feeder_pvs) == 2 and all(
        pv.get("bank_dof") == 0 and pv.get("original_bank_dof", 0) > 0 for pv in feeder_pvs
    ), f"expected 2 superseded feeder holes with zeroed bank_dof, got {feeder_pvs}"
    # Sum of live (non-dead, non-feeder) provenance bank_dof must equal `stats['bank_dof']` (no double-count!)
    live_prov_dof = sum(
        int(pv.get("bank_dof", 0))
        for pv in res.provenance
        if pv.get("kind") not in ("dead", "feeder")
    )
    assert res.stats["bank_dof"] == live_prov_dof, (
        f"bank_dof mismatch: stats={res.stats['bank_dof']} vs live_prov={live_prov_dof}, prov={res.provenance}"
    )


def test_wave5b_p1_peel_loop_no_val_selection_leak(monkeypatch: pytest.MonkeyPatch):
    """P1: `_lift_ledger_peel_loop` decides Round 2 vs Round 1 strictly on train `x_tr` without `fid_va_ok`."""
    import tga_algzoo.decompile.ledger as ledger_mod
    from tga_algzoo.decompile.ledger import DecompileResult, _lift_ledger_peel_loop

    # 1-layer listing where `L0 MLP 0` fires ONLY on token 3 and perturbs logits massively there.
    # Train split `x_tr` contains ONLY tokens {0, 1, 2} (so pruning `L0 MLP 0` has 0 KL on train),
    # while held-out `x_va` contains token 3 (where `lst_r2` diverges wildly from original `lst`).
    d, V, n = 4, 4, 4
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        gamma=np.ones((1, 2), dtype=np.float32),
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
    )
    # Gate/value fire strongly on token 3 (dim 3), zero on tokens 0..2 (dims 0..2)
    ly0.mlp[0, 0, 3] = 8.0
    ly0.mlp[0, 1, 3] = 8.0
    ly0.mlp[0, 2, 0] = 10.0
    ly0.mlp[0, 2, 3] = -10.0
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=np.eye(V, d, dtype=np.float32), pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly0], reads=np.eye(V, d, dtype=np.float32) * 5.0,
    )
    g = torch.Generator().manual_seed(504)
    x_tr = torch.randint(0, 3, (16, n), generator=g)
    x_va = torch.full((16, n), 3, dtype=torch.long)
    x = torch.cat([x_tr, x_va], dim=0)

    p_r1 = shrdlu.Program(arch="btga", n=n, vocab=V, out=V, readout="all", body=[0])
    p_r2 = shrdlu.Program(arch="btga", n=n, vocab=V, out=V, readout="all", body=["in"])
    res_r1 = DecompileResult(
        program=p_r1, text=shrdlu.format_program(p_r1),
        provenance=[{"name": "s0", "kind": "hole", "units": ["L0 MLP 0"], "bank_dof": 12, "is_hole": True}],
        eval_agree=0.3, hole_fraction=1.0, edges=[], stats={"check_issues": []},
    )
    res_r2 = DecompileResult(
        program=p_r2, text=shrdlu.format_program(p_r2),
        provenance=[], eval_agree=1.0, hole_fraction=0.0, edges=[], stats={"check_issues": []},
    )
    calls = {"n": 0}

    def _fake_pass(lst_arg, *a, **kw):
        calls["n"] += 1
        return (res_r1, {}) if calls["n"] == 1 else (res_r2, {})

    monkeypatch.setattr(ledger_mod, "_lift_ledger_pass", _fake_pass)

    # Also spy on `interp.interpret` to verify `lst_r2` is NEVER evaluated on `x_va`!
    orig_interp = ledger_mod.interp.interpret
    r2_on_va: list[bool] = []

    def _spy_interp(lst_arg, x_arg, *a, **kw):
        if lst_arg is not lst and torch.equal(x_arg, x_va):
            r2_on_va.append(True)
        return orig_interp(lst_arg, x_arg, *a, **kw)

    monkeypatch.setattr(ledger_mod.interp, "interpret", _spy_interp)

    out_res, _ = _lift_ledger_peel_loop(
        lst, x,
        cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False, ledger_peel_rounds=2),
        dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    assert out_res.stats["peel_rounds"] == 2, "Round 2 should be selected strictly on train x_tr (no fid_va_ok fallback)"
    assert not r2_on_va, "lst_r2 must never be run on held-out x_va for selection!"
    # Reported eval_agree must be scored against ORIGINAL `lst` on `x_va` (where `L0 MLP 0` flips token 3 -> class 0,
    # whereas `p_r2` predicts `in == 3`, so agreement against ORIGINAL `lst` on `x_va` is 0.0!)
    assert out_res.eval_agree == 0.0


def test_wave5b_p2_offset_readout_requires_98pct_in_range():
    """P2: `_extract_final_readout` rejects unclipped `(- name off)` when <98% of train `pred - off` is in `[0, C)`."""
    from tga_algzoo.decompile.ledger import LedgerStream
    from tga_algzoo.decompile.ledger.local import _extract_final_readout

    lst = compile_program("(hybrid (n 6) (in 8) (out 4) (readout all) 0)")
    W_U = lst.reads.astype(np.float64)
    G_U = W_U.T @ W_U
    B, T, C = 32, 6, 4
    vs = B // 2
    x = torch.arange(B * T, dtype=torch.long).reshape(B, T) % 8

    # Case A: Stream values span 0..7 and model predicts `clip(sym - 3, 0, 3)`:
    # 50% of `sym - 3` falls outside [0, 4) -> MUST NOT emit unclipped `["-", "s0", 3]`!
    sym_clip = x.numpy().astype(np.float64)
    tgt_clip = np.clip(x.numpy() - 3, 0, C - 1)
    logits_clip = torch.zeros((B, T, C), dtype=torch.float32)
    logits_clip.scatter_(-1, torch.as_tensor(tgt_clip).unsqueeze(-1), 10.0)
    base_clip = asm.interpret(lst, x, dtype=torch.float32)
    base_clip.logits = logits_clip
    led_clip = {
        "in": LedgerStream("in", "int", "in", base_clip.writes["token"].numpy(), sym_clip, domain=8),
        "s0": LedgerStream("s0", "int", "in", base_clip.resid["output"].numpy(), sym_clip, domain=8),
    }
    ex_a, _, _, _ = _extract_final_readout(lst, base_clip, led_clip, G_U, vs, x, DecompileConfig())
    assert ex_a != ["-", "s0", 3] and ex_a != ["-", "in", 3], f"accepted clipped-only offset candidate: {ex_a}"

    # Case B: Stream values lie strictly in 4..7 and model predicts `sym - 4` (100% in [0, 4)):
    # MUST accept `["-", "s0", 4]`!
    x_hi = 4 + (torch.arange(B * T, dtype=torch.long).reshape(B, T) % 4)
    sym_hi = x_hi.numpy().astype(np.float64)
    tgt_hi = x_hi.numpy() - 4
    logits_hi = torch.zeros((B, T, C), dtype=torch.float32)
    logits_hi.scatter_(-1, torch.as_tensor(tgt_hi).unsqueeze(-1), 10.0)
    base_hi = asm.interpret(lst, x_hi, dtype=torch.float32)
    base_hi.logits = logits_hi
    led_hi = {
        "in": LedgerStream("in", "int", "in", base_hi.writes["token"].numpy(), sym_hi, domain=8),
        "s0": LedgerStream("s0", "int", "in", base_hi.resid["output"].numpy(), sym_hi, domain=8),
    }
    ex_b, kind_b, _, _ = _extract_final_readout(lst, base_hi, led_hi, G_U, vs, x_hi, DecompileConfig())
    assert ex_b in (["-", "s0", 4], ["-", "in", 4]) and kind_b == "int"


def test_wave6b_p1_score_eval_result_rejects_non_integer_floats():
    """P1-5: `_score_eval_result` rejects non-integer floats (e.g. `0.99`, `0.5`, `NaN`) on discrete tasks (`out >= 2`)."""
    from tga_algzoo.decompile.ledger import _eval_program_vs_logits, _score_eval_result

    lst = compile_program("(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape in)")
    x_val = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.long)
    # Sharp logits strictly predicting class `x_val`
    logits_val = torch.zeros((2, 4, 4), dtype=torch.float32)
    logits_val.scatter_(-1, x_val.unsqueeze(-1), 10.0)

    # 1. `(+ (real in) 0.99)` used to truncate `0.99 -> 0` and falsely score 1.0!
    prog_frac = shrdlu.parse_program("(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape (+ (real in) 0.99))")
    assert _eval_program_vs_logits(lst, prog_frac, x_val, logits_val) == 0.0

    # 2. Half-integer `(+ (real in) 0.5)` must also score 0.0
    prog_half = shrdlu.parse_program("(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape (+ (real in) 0.5))")
    assert _eval_program_vs_logits(lst, prog_half, x_val, logits_val) == 0.0

    # 3. Direct `_score_eval_result` with NaN / Inf / near-out-of-range floats must NOT crash or match
    base_prog = shrdlu.parse_program("(btga (n 4) (in 4) (out 4) (readout all) bidirectional ape (real in))")
    ev_int_float = shrdlu.eval_program(base_prog, x_val, dtype=torch.float64)
    # Exact integer-valued floats match cleanly
    assert _score_eval_result(lst, base_prog, ev_int_float, logits_val) == 1.0

    # Tiny floating rounding noise (within 1e-4) rounds cleanly to the nearest integer class
    ev_near_int = shrdlu.EvalResult(
        value=ev_int_float.value,
        preds=ev_int_float.preds + torch.tensor([[1e-5, -1e-5, 2e-5, -2e-5], [-1e-5, 1e-5, -2e-5, 2e-5]]),
        logits=None,
        env=ev_int_float.env,
        has_holes=False,
    )
    assert _score_eval_result(lst, base_prog, ev_near_int, logits_val) == 1.0

    # Values outside `1e-4` tolerance, NaN, Inf, and `out - 1e-6` (rounds to `out`, out of range) must NEVER match
    bad_preds = torch.tensor(
        [[0.001, 0.99, float("nan"), float("inf")], [3.0 - 1e-6, -0.001, float("-inf"), 0.5]],
        dtype=torch.float64,
    )
    # Shift logits for (1, 0) to class 3 so `3.0 - 1e-6` would match ONLY if mistakenly clamped to 3,
    # and test `out - 1e-6` (`4.0 - 1e-6`) explicitly:
    bad_preds[1, 0] = 4.0 - 1e-6
    ev_bad = shrdlu.EvalResult(
        value=ev_int_float.value, preds=bad_preds, logits=None, env=ev_int_float.env, has_holes=False,
    )
    assert _score_eval_result(lst, base_prog, ev_bad, logits_val) == 0.0


def test_wave6b_p2_z3_and_nearmiss_strictly_train_selected(monkeypatch: pytest.MonkeyPatch):
    """P2-2a: `deferred_final_cands` / `last_near_miss_cell` never gate on held-out `ctrl_kl`,
    and `[Z3]` selects top-1 strictly on train `[:vs]` and calls `verify_multi_site_patch` AT MOST ONCE."""
    import tga_algzoo.decompile.ledger as ledger_mod
    from tga_algzoo.decompile.ledger import _lift_ledger_pass
    from tga_algzoo.decompile.ledger.types import _SubspacePatcher

    # 2-layer bTGA where L1 has 2 OV banks on head 0 + L1 MLP.
    # OV0 + OV1 + MLP sum to clean `W_U[in]`, while individually each bank fails single-bank patching.
    d, V, n = 6, 4, 4
    embed = np.zeros((V, d), dtype=np.float32)
    embed[:, :V] = np.eye(V, dtype=np.float32)
    reads = np.zeros((V, d), dtype=np.float32)
    reads[:, :V] = np.eye(V, dtype=np.float32) * 4.0
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        gamma=np.ones((1, 2), dtype=np.float32),
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
    )
    ly1 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        gamma=np.ones((1, 2), dtype=np.float32),
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
    )
    # Nonzero Q/K on head 0 so head 0 has nonzero qk_dof; OV gate W_g varies cleanly with `in`
    ly1.q[0, 0, :V] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    ly1.k[0, 0, :V] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    # OV 0.0 and OV 0.1 carry strong signal aligned with `in` + cancelling orthogonal nuisance on dim 4
    ly1.ov[0, 0, 0, :V] = np.array([-2.0, -0.5, 0.5, 2.0], dtype=np.float32)
    ly1.ov[0, 0, 1, :V] = 1.0
    ly1.ov[0, 0, 2, :V] = np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32)
    ly1.ov[0, 0, 2, 4] = 3.0
    ly1.ov[0, 1, 0, :V] = np.array([-2.0, -0.5, 0.5, 2.0], dtype=np.float32)
    ly1.ov[0, 1, 1, :V] = 1.0
    ly1.ov[0, 1, 2, :V] = np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32)
    ly1.ov[0, 1, 2, 4] = -3.0
    # L1 MLP 0 adds an active residual contribution
    ly1.mlp[0, 0, :V] = np.array([-1.0, 0.5, 1.0, 2.0], dtype=np.float32)
    ly1.mlp[0, 1, :V] = 1.0
    ly1.mlp[0, 2, 5] = 0.5
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=True,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.eye(n, d, dtype=np.float32) * 0.1,
        layers=[ly0, ly1], reads=reads, routing_block_size=0, readout_router=None,
    )
    x = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(601))

    # Emit 2 non-constant composite candidates on L1 attn:
    # - Candidate 0 (`"pos"`, listed FIRST, low train r2_tr on `in`-driven combined delta)
    # - Candidate 1 (`"in"`, listed SECOND, high train r2_tr on `in`-driven combined delta)
    def _fake_ov_groups(lst_a, l_a, *a, **kw):
        if l_a == 1:
            return [
                {"ov_units": [(0, 0)], "expr": "pos", "kind": "int", "domain": n,
                 "note": "cand_pos", "is_composite": True},
                {"ov_units": [(0, 1)], "expr": "in", "kind": "int", "domain": V,
                 "note": "cand_in", "is_composite": True},
            ], []
        return [], []

    def _fake_local_banks(lst_a, l_a, ly_a, l_cache_a, items_a, *a, **kw):
        if l_a == 1 and items_a:
            delta_m = sum(it["write"] for it in items_a)
            return [{
                "expr": ["?", "real"], "kind": "hole", "domain": None,
                "delta": delta_m, "units": [it["unit"] for it in items_a],
                "dof": sum(int(it["dof"]) for it in items_a), "note": "mlp_hole",
            }], []
        return [], []

    # Force single-bank `verify_bank_patch` to fail WITH `ctrl_kl = 0.0` (which used to block
    # `deferred_final_cands` via held-out `ctrl_kl >= 3 * causal_kl and ctrl_kl > 0.01`!)
    def _fail_single_bank(self, *a, **kw):
        return {
            "subspace_r2": 0.0, "causal_kl": 5.0, "causal_tail_kl": 5.0, "causal_r2": None,
            "agree_drop": 1.0, "mean_kl": 1.0, "mean_tail_kl": 1.0, "mean_r2": None,
            "ctrl_kl": 0.0, "ctrl_tail_kl": 0.0, "ctrl_r2": None, "bridge_extra_dof": 0,
        }

    z3_calls: list[dict[str, object]] = []

    def _spy_multi_site(self, sites_deltas, Y_feats, rng, **kw):
        # Record only `[Z3]` calls (all 3 final-layer holes: L1 attn + L1 attn + L1 mlp)
        subs = [s[1] for s in sites_deltas]
        if len(sites_deltas) == 3 and "mlp" in subs:
            # Check whether `Y_feats` varies across batch (true for `"in"`, zero across batch for `"pos"`)
            z3_calls.append({
                "n_sites": len(sites_deltas),
                "bank_dof": kw.get("bank_dof"),
                "batch_std": float(np.std(Y_feats, axis=0).mean()),
            })
        # Always fail on held-out to verify `[Z3]` does NOT loop and try candidate 2 after top-1 fails!
        return {
            "subspace_r2": 0.1, "causal_kl": 2.0, "causal_tail_kl": 2.0, "causal_r2": None,
            "agree_drop": 0.5, "mean_kl": 1.0, "mean_tail_kl": 1.0, "mean_r2": None,
            "ctrl_kl": 1.0, "ctrl_tail_kl": 1.0, "ctrl_r2": None, "bridge_extra_dof": 0,
        }

    monkeypatch.setattr(ledger_mod, "_lift_btga_ov_groups", _fake_ov_groups)
    monkeypatch.setattr(ledger_mod, "_lift_local_banks", _fake_local_banks)
    monkeypatch.setattr(_SubspacePatcher, "verify_bank_patch", _fail_single_bank)
    monkeypatch.setattr(_SubspacePatcher, "verify_multi_site_patch", _spy_multi_site)

    _lift_ledger_pass(
        lst, x,
        cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
        dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    # Must enter `[Z3]` despite `ctrl_kl == 0.0` on single-bank patch, rank `"in"` above `"pos"`
    # strictly on train `[:vs]`, and call `verify_multi_site_patch` strictly ONCE (no fallback loop)!
    assert len(z3_calls) == 1, f"expected strictly 1 `[Z3]` multi-site call on top-1 train candidate, got {z3_calls}"
    assert float(z3_calls[0]["batch_std"]) > 0.1, f"expected `[Z3]` to pick train top-1 (`in`), got {z3_calls[0]}"


def test_wave6b_p2_dedup_shared_head_dof_in_move1a_and_z3(monkeypatch: pytest.MonkeyPatch):
    """P2-2b: Both Move 1a and `[Z3]` deduplicate shared `(layer, head)` `qk_dof` across holes on the same head."""
    import tga_algzoo.decompile.ledger as ledger_mod
    from tga_algzoo.decompile.ledger import _lift_ledger_pass
    from tga_algzoo.decompile.ledger.types import _SubspacePatcher

    d, V, n = 6, 4, 4
    embed = np.zeros((V, d), dtype=np.float32)
    embed[:, :V] = np.eye(V, dtype=np.float32)
    reads = np.zeros((V, d), dtype=np.float32)
    reads[:, :V] = np.eye(V, dtype=np.float32) * 4.0
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        gamma=np.ones((1, 2), dtype=np.float32),
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
    )
    ly1 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        gamma=np.ones((1, 2), dtype=np.float32),
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
    )
    # Head 0 has nonzero Q/K/B weights so double-counting `qk_dof` is unmistakably obvious,
    # and OV gate W_g varies cleanly with `in` so train `r2_tr` on `in` is high!
    ly1.q[0, 0, :V] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    ly1.k[0, 0, :V] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    ly1.ov[0, 0, 0, :V] = np.array([-2.0, -0.5, 0.5, 2.0], dtype=np.float32)
    ly1.ov[0, 0, 1, :V] = 1.0
    ly1.ov[0, 0, 2, :V] = np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32)
    ly1.ov[0, 1, 0, :V] = np.array([-2.0, -0.5, 0.5, 2.0], dtype=np.float32)
    ly1.ov[0, 1, 1, :V] = 1.0
    ly1.ov[0, 1, 2, :V] = np.array([1.0, 0.5, -0.5, -1.0], dtype=np.float32)
    ly1.mlp[0, 0, :V] = np.array([-1.0, 0.5, 1.0, 2.0], dtype=np.float32)
    ly1.mlp[0, 1, :V] = 1.0
    ly1.mlp[0, 2, :V] = np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float32)
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=True,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.eye(n, d, dtype=np.float32) * 0.1,
        layers=[ly0, ly1], reads=reads, routing_block_size=0, readout_router=None,
    )
    x = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(602))
    cfg = DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False)

    # Exact per-component DOFs on L1 head 0 and L1 MLP 0
    ov0_dof = int(np.sum(np.abs(ly1.ov[0, 0]) > cfg.active_eps))
    ov1_dof = int(np.sum(np.abs(ly1.ov[0, 1]) > cfg.active_eps))
    mlp0_dof = int(np.sum(np.abs(ly1.mlp[0]) > cfg.active_eps))
    captured_qk_dof: list[int] = []
    orig_factor = ledger_mod._factor_btga_head_kernel

    def _spy_factor(*a, **kw):
        ki = orig_factor(*a, **kw)
        captured_qk_dof.append(int(ki.bank_dof))
        return ki

    def _fail_single(self, *a, **kw):
        return {
            "subspace_r2": 0.0, "causal_kl": 5.0, "causal_tail_kl": 5.0, "causal_r2": None,
            "agree_drop": 1.0, "mean_kl": 1.0, "mean_tail_kl": 1.0, "mean_r2": None,
            "ctrl_kl": 0.0, "ctrl_tail_kl": 0.0, "ctrl_r2": None, "bridge_extra_dof": 0,
        }

    captured_multi_dofs: list[int] = []

    def _pass_multi(self, sites_deltas, Y_feats, rng, **kw):
        captured_multi_dofs.append(int(kw.get("bank_dof", -1)))
        return {
            "subspace_r2": 0.99, "causal_kl": 0.001, "causal_tail_kl": 0.005, "causal_r2": None,
            "agree_drop": 0.0, "mean_kl": 1.0, "mean_tail_kl": 2.0, "mean_r2": None,
            "ctrl_kl": 1.5, "ctrl_tail_kl": 3.0, "ctrl_r2": None, "bridge_extra_dof": 0,
        }

    # --- Case A: `[Z3]` combining two holes sharing head `(1, 0)` + L1 MLP hole ---
    def _ov_groups_z3(lst_a, l_a, *a, **kw):
        if l_a == 1:
            return [
                {"ov_units": [(0, 0)], "expr": "in", "kind": "int", "domain": V,
                 "note": "z3_ov0", "is_composite": True},
                {"ov_units": [(0, 1)], "expr": ["?", "real"], "kind": "hole", "domain": None,
                 "note": "z3_ov1", "is_composite": False},
            ], []
        return [], []

    def _local_banks_z3(lst_a, l_a, ly_a, l_cache_a, items_a, *a, **kw):
        if l_a == 1 and items_a:
            return [{
                "expr": ["?", "real"], "kind": "hole", "domain": None,
                "delta": sum(it["write"] for it in items_a),
                "units": [it["unit"] for it in items_a],
                "dof": sum(int(it["dof"]) for it in items_a), "note": "z3_mlp_hole",
            }], []
        return [], []

    monkeypatch.setattr(ledger_mod, "_factor_btga_head_kernel", _spy_factor)
    monkeypatch.setattr(ledger_mod, "_lift_btga_ov_groups", _ov_groups_z3)
    monkeypatch.setattr(ledger_mod, "_lift_local_banks", _local_banks_z3)
    monkeypatch.setattr(_SubspacePatcher, "verify_bank_patch", _fail_single)
    monkeypatch.setattr(_SubspacePatcher, "verify_multi_site_patch", _pass_multi)

    res_z3, _ = _lift_ledger_pass(
        lst, x, cfg=cfg, dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    assert captured_qk_dof and captured_qk_dof[-1] > 0
    qk_dof = captured_qk_dof[-1]
    expected_dedup_dof = qk_dof + ov0_dof + ov1_dof + mlp0_dof
    assert captured_multi_dofs == [expected_dedup_dof], (
        f"[Z3] double-counted shared head_dof: got {captured_multi_dofs}, expected [{expected_dedup_dof}] (qk={qk_dof})"
    )
    z3_pvs = [pv for pv in res_z3.provenance if "joint L1 attn+mlp" in pv.get("notes", "")]
    assert len(z3_pvs) == 1 and z3_pvs[0]["bank_dof"] == expected_dedup_dof
    assert res_z3.stats["bank_dof"] == expected_dedup_dof

    # --- Case B: Move 1a on L1 MLP coupling two holes sharing head `(1, 0)` ---
    captured_multi_dofs.clear()

    def _ov_groups_m1a(lst_a, l_a, *a, **kw):
        if l_a == 1:
            return [
                {"ov_units": [(0, 0)], "expr": ["?", "real"], "kind": "hole", "domain": None,
                 "note": "m1a_ov0", "is_composite": False},
                {"ov_units": [(0, 1)], "expr": ["?", "real"], "kind": "hole", "domain": None,
                 "note": "m1a_ov1", "is_composite": False},
            ], []
        return [], []

    def _local_banks_m1a(lst_a, l_a, ly_a, l_cache_a, items_a, *a, **kw):
        if l_a == 1 and items_a:
            return [{
                "expr": "in", "kind": "int", "domain": V,
                "delta": sum(it["write"] for it in items_a),
                "units": [it["unit"] for it in items_a],
                "dof": sum(int(it["dof"]) for it in items_a),
                "note": "m1a_mlp_comp", "is_composite": True,
            }], []
        return [], []

    monkeypatch.setattr(ledger_mod, "_lift_btga_ov_groups", _ov_groups_m1a)
    monkeypatch.setattr(ledger_mod, "_lift_local_banks", _local_banks_m1a)

    res_m1a, _ = _lift_ledger_pass(
        lst, x, cfg=cfg, dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    assert captured_multi_dofs == [expected_dedup_dof], (
        f"Move 1a double-counted shared head_dof: got {captured_multi_dofs}, expected [{expected_dedup_dof}] (qk={qk_dof})"
    )
    m1a_pvs = [pv for pv in res_m1a.provenance if "coupled +2 holes" in pv.get("notes", "")]
    assert len(m1a_pvs) == 1 and m1a_pvs[0]["bank_dof"] == expected_dedup_dof
    assert res_m1a.stats["bank_dof"] == expected_dedup_dof


def test_score_eval_result_rejects_nan_and_all_none_vec_logits():
    """[P1-8] `_score_eval_result` must reject NaN, non-finite, and all-'none `vec` logits."""
    from tga_algzoo.decompile.ledger import _eval_program_vs_logits, _score_eval_result

    lst_last = compile_program(
        "(btga (n 4) (in 2) (out 2) (readout last) bidirectional ape (vec 1.0 0.0))"
    )
    lst_all = compile_program(
        "(btga (n 4) (in 2) (out 2) (readout all) bidirectional ape (vec 1.0 0.0))"
    )
    x = torch.zeros((4, 4), dtype=torch.long)
    base_lg_last = torch.tensor([[2.0, 0.0]] * 4, dtype=torch.float64)
    base_lg_all = torch.tensor([[[2.0, 0.0]] * 4] * 4, dtype=torch.float64)

    for ro, lst_cur, base_lg in (("last", lst_last, base_lg_last), ("all", lst_all, base_lg_all)):
        # NaN in vec logits must NEVER score 1.0 even though torch.argmax([nan, 0.0]) == 0
        p_nan = shrdlu.parse_program(
            f"(btga (n 4) (in 2) (out 2) (readout {ro}) bidirectional ape (vec (/ 0.0 0.0) 0.0))"
        )
        assert _eval_program_vs_logits(lst_cur, p_nan, x, base_lg) == 0.0

        # Non-finite -inf in vec logits must be rejected
        p_inf = shrdlu.parse_program(
            f"(btga (n 4) (in 2) (out 2) (readout {ro}) bidirectional ape (vec (- (/ 1.0 0.0)) 0.0))"
        )
        assert _eval_program_vs_logits(lst_cur, p_inf, x, base_lg) == 0.0

        # All-'none vec `(vec 'none 'none)` must NEVER score 1.0
        p_none = shrdlu.parse_program(
            f"(btga (n 4) (in 2) (out 2) (readout {ro}) bidirectional ape (vec 'none 'none))"
        )
        assert _eval_program_vs_logits(lst_cur, p_none, x, base_lg) == 0.0

        # Valid finite vec matching argmax 0 must still score 1.0
        p_ok = shrdlu.parse_program(
            f"(btga (n 4) (in 2) (out 2) (readout {ro}) bidirectional ape (vec 1.0 0.0))"
        )
        assert _eval_program_vs_logits(lst_cur, p_ok, x, base_lg) == 1.0

    # Direct EvalResult check: partial is_none where winning entry is valid vs 'none
    p_ref = shrdlu.parse_program(
        "(btga (n 4) (in 2) (out 2) (readout last) bidirectional ape (vec 0.0 1.0))"
    )
    data_v = torch.tensor([[[0.0, 1.0]] * 4] * 4, dtype=torch.float64)
    is_none_ok = torch.tensor([[[True, False]] * 4] * 4, dtype=torch.bool)
    ev_partial_ok = shrdlu.EvalResult(
        value=shrdlu.StreamVal(data=data_v, kind="vec", is_none=is_none_ok),
        preds=torch.ones(4, dtype=torch.long),
        logits=data_v[:, -1, :],
        env={},
        has_holes=False,
    )
    base_lg_cls1 = torch.tensor([[0.0, 2.0]] * 4, dtype=torch.float64)
    assert _score_eval_result(lst_last, p_ref, ev_partial_ok, base_lg_cls1) == 1.0

    # Winning entry itself marked 'none -> rejected (0.0)
    data_bad = torch.tensor([[[0.0, -1.0]] * 4] * 4, dtype=torch.float64)
    ev_picked_none = shrdlu.EvalResult(
        value=shrdlu.StreamVal(data=data_bad, kind="vec", is_none=is_none_ok),
        preds=torch.zeros(4, dtype=torch.long),
        logits=data_bad[:, -1, :],
        env={},
        has_holes=False,
    )
    assert _score_eval_result(lst_last, p_ref, ev_picked_none, base_lg_last) == 0.0


def test_move1a_no_self_coupling_final_layer_no_mlp(monkeypatch):
    """[P1-9] Move 1a on final layer with `mlp_dim=0` must never self-couple `grp_mh`'s own holes."""
    import tga_algzoo.decompile.ledger as ledger_mod
    from tga_algzoo.decompile.ledger import _lift_ledger_pass
    from tga_algzoo.decompile.ledger.types import _SubspacePatcher

    torch.manual_seed(7)
    V, T, B = 4, 4, 32
    cfg_m = ModelConfig(
        task="hist", arch="btga", d_model=8, n_heads=2, n_layers=2, mlp_dim=0,
        seq_len=T, input_range=V, readout="all", causal=False, pos_embed=True,
    )
    m = build_model(cfg_m)
    lst = asm.disassemble(m)
    # Align head 0 and head 1 OV write vectors on L1 so both near-misses cluster into one `grp_mh`
    w_shared = np.zeros(8, dtype=np.float32)
    w_shared[0] = 1.0
    lst.layers[1].ov[0, 0, 2] = w_shared
    lst.layers[1].ov[1, 0, 2] = w_shared
    lst.layers[1].ov[:, 1:, 2] = 0.0

    x = torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(11))
    cfg = DecompileConfig(simplify_first=False, strict_dof=False)
    orig_interp = asm.interpret

    def _interp_p19(lst_i, x_i, **kw):
        run = orig_interp(lst_i, x_i, **kw)
        ov_t = run.layers[1]["ov"].clone()
        ov_t.zero_()
        x_f = x_i.to(ov_t.dtype)
        D_h = lst_i.layers[1].head_dim
        ov_t[:, :, 0 * D_h + 0] = x_f - x_f.mean()
        ov_t[:, :, 1 * D_h + 0] = x_f - x_f.mean()
        run.layers[1]["ov"] = ov_t
        return run

    def _ov_groups_p19(lst_a, l_a, *a, **kw):
        if l_a == 1:
            return [
                {"ov_units": [(0, 0)], "expr": "in", "kind": "int", "domain": V,
                 "note": "p19_h0", "is_composite": True},
                {"ov_units": [(1, 0)], "expr": "in", "kind": "int", "domain": V,
                 "note": "p19_h1", "is_composite": False},
            ], []
        return [], []

    single_calls: list[int] = []

    def _near_miss_single(self, l_v, *a, **kw):
        single_calls.append(l_v)
        # Fails _check_gate (causal_kl > max_causal_kl) while qualifying as a near-miss
        # (`ctrl_kl >= 3.0 * causal_kl`, `subspace_r2 >= 0.40`).
        return {
            "subspace_r2": 0.60, "causal_kl": 0.50, "causal_tail_kl": 2.0, "causal_r2": None,
            "agree_drop": 0.20, "mean_kl": 2.5, "mean_tail_kl": 4.0, "mean_r2": None,
            "ctrl_kl": 2.5, "ctrl_tail_kl": 4.0, "ctrl_r2": None, "bridge_extra_dof": 0,
        }

    multi_calls: list[int] = []

    def _spy_multi(self, sites_deltas, Y_feats, rng, **kw):
        multi_calls.append(len(sites_deltas))
        return {
            "subspace_r2": 0.99, "causal_kl": 0.001, "causal_tail_kl": 0.005, "causal_r2": None,
            "agree_drop": 0.0, "mean_kl": 2.5, "mean_tail_kl": 4.0, "mean_r2": None,
            "ctrl_kl": 2.5, "ctrl_tail_kl": 4.0, "ctrl_r2": None, "bridge_extra_dof": 0,
        }

    monkeypatch.setattr(asm, "interpret", _interp_p19)
    monkeypatch.setattr(ledger_mod, "_lift_btga_ov_groups", _ov_groups_p19)
    monkeypatch.setattr(ledger_mod.composite, "lift_composite_mlp_bank", lambda *a, **kw: None)
    monkeypatch.setattr(_SubspacePatcher, "verify_bank_patch", _near_miss_single)
    monkeypatch.setattr(_SubspacePatcher, "verify_multi_site_patch", _spy_multi)

    res_p19, _ = _lift_ledger_pass(
        lst, x, cfg=cfg, dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    # 3 single-site verify calls on L1: head 0, head 1, and joint `grp_mh`
    assert single_calls.count(1) == 3, f"Expected grp_mh joint promote_or_hole on L1, got calls={single_calls}"
    # Move 1a must NEVER pull `grp_mh`'s own 2 holes back in (which would pass 3 sites / doubled 2*delta_mh)
    assert all(n_s <= 2 for n_s in multi_calls), (
        f"Move 1a self-coupled grp_mh's own holes on final layer (mlp_dim=0): {multi_calls}"
    )
    assert not any(
        "joint L1 multi-head" in pv.get("notes", "") and "coupled +" in pv.get("notes", "")
        for pv in res_p19.provenance
    ), f"Move 1a self-coupled grp_mh into provenance: {res_p19.provenance}"


def test_subspace_peel_exact_per_head_dof_split(monkeypatch):
    """[P2-2] Subspace peeling splits `head_dof` via exact per-head `head_dof_by_key`, not unit counts."""
    import tga_algzoo.decompile.ledger as ledger_mod
    from tga_algzoo.decompile.ledger import _lift_ledger_pass
    from tga_algzoo.decompile.ledger.types import _SubspacePatcher

    torch.manual_seed(13)
    V, T, B, d = 4, 4, 48, 8
    cfg_m = ModelConfig(
        task="hist", arch="btga", d_model=d, n_heads=2, n_layers=1, mlp_dim=0,
        seq_len=T, input_range=V, readout="all", causal=False, pos_embed=True,
    )
    m = build_model(cfg_m)
    lst = asm.disassemble(m)
    ly0 = lst.layers[0]
    # Make head 0 and head 1 write along orthogonal residual directions e0 vs e1:
    # head 0 OV 0.0 carries the symbolic `in` signal, head 1 OV 1.0 carries orthogonal nuisance.
    ly0.ov[:, :, 2] = 0.0
    ly0.ov[0, 0, 2, 0] = 1.0
    ly0.ov[1, 0, 2, 1] = 1.0
    # Give head 0 sparse Q/K (small head_dof) and head 1 dense Q/K (much larger head_dof)
    # with the SAME number of active Q/K units (1 Q + 1 K each) so proportional split would be 50/50!
    ly0.q[:] = 0.0
    ly0.k[:] = 0.0
    ly0.B[:] = 0.0
    ly0.q[0, 0, 0] = 1.0
    ly0.k[0, 0, 0] = 1.0
    ly0.B[0, 0, 0] = 1.0
    ly0.q[1, 0, :] = 1.0
    ly0.k[1, 0, :] = 1.0
    ly0.B[1, :, :] = 0.5

    x = torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(17))
    cfg = DecompileConfig(simplify_first=False, strict_dof=False)
    hdofs: dict[int, int] = {}
    orig_factor = ledger_mod._factor_btga_head_kernel

    def _spy_factor(lst_f, l_f, h_f, *a, **kw):
        ki = orig_factor(lst_f, l_f, h_f, *a, **kw)
        # Ensure both heads have equal control unit counts (2 each) but very different head DOFs
        ki.units = [f"L{l_f} Q {h_f}.0", f"L{l_f} K {h_f}.0"]
        ki.bank_dof = 5 if h_f == 0 else 45
        hdofs[h_f] = ki.bank_dof
        return ki

    def _ov_groups_p22(lst_a, l_a, *a, **kw):
        return [{
            "ov_units": [(0, 0), (1, 0)],
            "expr": "in",
            "kind": "int",
            "domain": V,
            "note": "p22_mixed",
            "is_composite": False,
        }], []

    # Craft deterministic delta where e0 tracks `in` and e1 is orthogonal independent noise
    orig_interp = asm.interpret

    def _interp_synth(lst_i, x_i, **kw):
        run = orig_interp(lst_i, x_i, **kw)
        rng_s = np.random.default_rng(123)
        ov_t = run.layers[0]["ov"].clone()
        ov_t.zero_()
        x_f = x_i.to(ov_t.dtype)
        D_h = lst_i.layers[0].head_dim
        ov_t[:, :, 0 * D_h + 0] = x_f - x_f.mean()
        noise = torch.as_tensor(rng_s.standard_normal(x_i.shape), dtype=ov_t.dtype, device=ov_t.device)
        ov_t[:, :, 1 * D_h + 0] = noise
        run.layers[0]["ov"] = ov_t
        return run

    call_idx = [0]

    def _verify_patch_p22(self, l_v, sub_v, delta_v, Y_v, rng_v, **kw):
        call_idx[0] += 1
        if call_idx[0] == 1:
            # Whole multi-dim bank fails -> triggers subspace peeling
            return {
                "subspace_r2": 0.40, "causal_kl": 0.80, "causal_tail_kl": 2.0, "causal_r2": None,
                "agree_drop": 0.30, "mean_kl": 2.0, "mean_tail_kl": 3.0, "mean_r2": None,
                "ctrl_kl": 0.90, "ctrl_tail_kl": 2.5, "ctrl_r2": None, "bridge_extra_dof": 0,
            }
        # Peeled projection `delta_proj` passes cleanly
        return {
            "subspace_r2": 0.99, "causal_kl": 0.001, "causal_tail_kl": 0.005, "causal_r2": None,
            "agree_drop": 0.0, "mean_kl": 2.0, "mean_tail_kl": 3.0, "mean_r2": None,
            "ctrl_kl": 2.0, "ctrl_tail_kl": 3.0, "ctrl_r2": None, "bridge_extra_dof": 0,
        }

    def _active_perp_ablate(self, *a, **kw):
        self.last_ablate_agree_drop = 0.25
        return 0.50, 1.0, None

    monkeypatch.setattr(asm, "interpret", _interp_synth)
    monkeypatch.setattr(ledger_mod, "_factor_btga_head_kernel", _spy_factor)
    monkeypatch.setattr(ledger_mod, "_lift_btga_ov_groups", _ov_groups_p22)
    monkeypatch.setattr(_SubspacePatcher, "verify_bank_patch", _verify_patch_p22)
    monkeypatch.setattr(_SubspacePatcher, "verify_delta_ablation", _active_perp_ablate)

    res, _ = _lift_ledger_pass(
        lst, x, cfg=cfg, dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    peeled = [pv for pv in res.provenance if "subspace peel" in pv.get("notes", "") and not pv.get("is_hole")]
    resid_holes = [pv for pv in res.provenance if "orthogonal residual of" in pv.get("notes", "") and pv.get("is_hole")]
    assert len(peeled) == 1 and len(resid_holes) == 1
    ov_dof_tot = int(np.sum(np.abs(ly0.ov[0, 0]) > cfg.active_eps)) + int(np.sum(np.abs(ly0.ov[1, 0]) > cfg.active_eps))
    sym_own_exp = int(round(ov_dof_tot * 0.5))
    res_own_exp = ov_dof_tot - sym_own_exp
    assert peeled[0]["bank_dof"] == sym_own_exp + hdofs[0], (
        f"Expected exact per-head DOF {sym_own_exp + hdofs[0]}, got {peeled[0]['bank_dof']}"
    )
    assert resid_holes[0]["bank_dof"] == res_own_exp + hdofs[1], (
        f"Expected exact residual DOF {res_own_exp + hdofs[1]}, got {resid_holes[0]['bank_dof']}"
    )


def test_decompile_bfloat16_end_to_end():
    """Top-level `decompile()` must run cleanly with `dtype=torch.bfloat16` without numpy ScalarType errors."""
    lst_hist = compile_program("(btga (n 6) (in 4) (out 7) (readout all) bidirectional ape (count-of in))")
    x_hist, _ = sample_batch("hist", 6, 32, generator=step_generator(9, 0), input_range=4)
    res_hist = decompile(lst_hist, x_hist, dtype=torch.bfloat16, simplify_first=False)
    assert shrdlu.check_program(res_hist.program) == []
    assert res_hist.hole_fraction == 0.0
    assert res_hist.eval_agree is not None and res_hist.eval_agree >= 0.95

    torch.manual_seed(42)
    cfg_hyb = ModelConfig(
        task="induction", arch="hybrid", d_model=8, n_heads=2, n_layers=2, mlp_dim=8,
        seq_len=6, input_range=4, readout="all", causal=True, pos_embed=False,
    )
    lst_hyb = asm.disassemble(build_model(cfg_hyb))
    x_hyb = torch.randint(0, 4, (12, 6), generator=torch.Generator().manual_seed(3))
    res_hyb = decompile(lst_hyb, x_hyb, dtype=torch.bfloat16, simplify_first=False)
    assert shrdlu.check_program(res_hyb.program) == []


def test_expr_may_be_none_deep_ast_iterative():
    """[P0-3] Iterative `_expr_may_be_none` handles depth-1500 `if` / `+` / `let` ASTs without RecursionError."""
    from tga_algzoo.decompile.ledger.types import _expr_may_be_none

    depth = 1500
    # Deep nested `if` chain without 'none
    ex_if_clean: object = 0
    for _ in range(depth):
        ex_if_clean = ["if", ["=", "in", 0], 1, ex_if_clean]
    assert _expr_may_be_none(ex_if_clean) is False

    # Deep nested `if` chain with 'none at the deepest leaf
    ex_if_none: object = "'none"
    for _ in range(depth):
        ex_if_none = ["if", ["=", "in", 0], 1, ex_if_none]
    assert _expr_may_be_none(ex_if_none) is True

    # Deep nested `if` chain with `(if (none? s) ... s)` eliminating 'none
    ex_if_elim: object = ["if", ["none?", "s"], 0, "s"]
    for _ in range(depth):
        ex_if_elim = ["if", ["=", "in", 0], 1, ex_if_elim]
    assert _expr_may_be_none(ex_if_elim, nullable_vars=frozenset({"s"})) is False

    # Deep nested `+` chain with and without 'none
    ex_add_clean: object = "in"
    ex_add_none: object = "'none"
    for _ in range(depth):
        ex_add_clean = ["+", 1, ex_add_clean]
        ex_add_none = ["+", 1, ex_add_none]
    assert _expr_may_be_none(ex_add_clean) is False
    assert _expr_may_be_none(ex_add_none) is True

    # Deep nested `let` body chain
    ex_let_none: object = "v"
    for _ in range(depth):
        ex_let_none = ["let", [["k", 1]], ex_let_none]
    assert _expr_may_be_none(ex_let_none, nullable_vars=frozenset({"v"})) is True
    assert _expr_may_be_none(ex_let_none) is False


def test_ledger_attn_router_causal_accounting_and_no_phantom_bank():
    """[P1-4] Ledger `attn_router` lift must verify causal necessity on x_va, record accounting/provenance,
    and never inject a phantom residual delta write into bank `1 + l // K_br`."""
    from tga_algzoo.decompile.ledger import _lift_ledger_pass

    V, T, B, d = 4, 6, 64, 8
    # Bank 0 embedding: dims 0..3 one-hot `in`, dim 4 sharp router trigger (+1 for in < 2, -1 for in >= 2),
    # dim 5 constant anchor so RMSNorm stays well-conditioned.
    emb = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        emb[t, t] = 2.0
        emb[t, 4] = 1.0 if t < 2 else -1.0
        emb[t, 5] = 1.0

    # Layer 0 (bgdn): stateless lag-1 shift `(prev in 1)` writing dims 0..3 into bank 1, with dim 4 = 0.
    ly0 = asm.Layer(
        mixer="bgdn",
        q=np.zeros((1, 4, d), dtype=np.float32),
        k=np.zeros((1, 4, d), dtype=np.float32),
        B=np.eye(4, dtype=np.float32)[None],
        ov=np.zeros((1, 4, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        q_conv=np.zeros((1, 4, 4), dtype=np.float32),
        k_conv=np.zeros((1, 4, 4), dtype=np.float32),
        v_conv=np.zeros((1, 4, 4), dtype=np.float32),
        a_read=np.zeros((1, d), dtype=np.float32),
        b_read=np.zeros((1, d), dtype=np.float32),
        A_log=np.full((1,), 3.0, dtype=np.float32),
        dt_bias=np.full((1,), 5.0, dtype=np.float32),
    )
    # Constant key/query on dim 5, beta ≈ 1 (b_read=0 -> 2*sigmoid(0)=1), alpha ≈ 0 -> stateless lag-1 copy
    ly0.q[0, 0, 5] = 2.0
    ly0.q_conv[0, 0, -1] = 1.0
    ly0.k[0, 0, 5] = 2.0
    ly0.k_conv[0, 0, -1] = 1.0
    for c_i in range(4):
        ly0.ov[0, c_i, 0, 5] = 6.0         # open gate
        ly0.ov[0, c_i, 1, c_i] = 2.0       # read token channel c_i
        ly0.v_conv[0, c_i, -2] = 1.0       # exact lag-1 shift
        ly0.ov[0, c_i, 2, c_i] = 2.5       # write token channel c_i into bank 1

    # Sharp dynamic L1 attn_router: selects bank 0 when in < 2 (dim 4 = +1), bank 1 when in >= 2 (dim 4 = -1)
    rq1 = np.zeros((d,), dtype=np.float32)
    rq1[4] = 24.0
    rb1 = np.array([0.0, 0.0], dtype=np.float32)

    def _make_ly1(*, mode: str) -> asm.Layer:
        ly1 = asm.Layer(
            mixer="btga",
            q=np.zeros((1, 4, d), dtype=np.float32),
            k=np.zeros((1, 4, d), dtype=np.float32),
            B=np.eye(4, dtype=np.float32)[None],
            gamma=np.ones((1, 4), dtype=np.float32),
            ov=np.zeros((1, 4, 3, d), dtype=np.float32),
            mlp=np.zeros((0, 3, d), dtype=np.float32),
            attn_router=(rq1.copy(), rb1.copy()),
        )
        if mode == "zero":
            return ly1
        # Uniform attention copying routed input channels 0..3
        for c_i in range(4):
            ly1.ov[0, c_i, 0, 5] = 6.0
            ly1.ov[0, c_i, 1, c_i] = 2.0
            if mode == "null":
                # Write strictly into dim 6 (orthogonal to W_U which reads dims 0..3) -> causally dead!
                ly1.ov[0, c_i, 2, 6] = 2.0
            else:
                # Write directly into readout dims 0..3 -> causally active!
                ly1.ov[0, c_i, 2, c_i] = 3.0
        return ly1

    reads = np.zeros((V, d), dtype=np.float32)
    for c_i in range(V):
        reads[c_i, c_i] = 3.0

    # Readout routers:
    # - `ro_b_bank1` routes readout from bank 1 (`L0` output), so L0 is causally live (`s0` lifted into bank 1)
    #   while L1's output (bank 2) is causally dead (`ctrl_kl == 0`), exercising `_verify_attn_router_patch`!
    # - `ro_b_bank2` routes readout from bank 2 (`L1` output), so L1 attn_router IS causally necessary!
    ro_b_bank1 = (np.zeros((d,), dtype=np.float32), np.array([-20.0, 20.0, -20.0], dtype=np.float32))
    ro_b_bank2 = (np.zeros((d,), dtype=np.float32), np.array([-20.0, -20.0, 20.0], dtype=np.float32))

    x = torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(911))
    cfg = DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False)

    # 1. Causally dead router on a zeroed layer (mixer_alive=False) must NOT be lifted or accounted,
    #    even though bank 0 (`in`) and bank 1 (`s0`) are both lifted and `_try_lift_ledger_router` triggers!
    lst_zero = asm.Listing(
        arch="hybrid", n=T, d=d, heads=1, head_dim=4, mlp_dim=0, vocab=V, out=V,
        readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=emb, pos=None, reads=reads, layers=[ly0, _make_ly1(mode="zero")],
        routing_block_size=1, readout_router=ro_b_bank1,
    )
    res_z, streams_z = _lift_ledger_pass(
        lst_zero, x, cfg=cfg, dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    assert any(st.bank == 1 and not st.is_hole for st in streams_z.values()), "bank-1 L0 stream must be lifted"
    assert not any("L1 attn_router" in pv.get("units", ()) for pv in res_z.provenance)
    assert not any("L1 attn_router" in st.units for st in streams_z.values())

    # 2. Causally dead router on a live-weight layer (`mixer_alive=True`, bank 2 ignored at readout) must ALSO be rejected!
    lst_null = asm.Listing(
        arch="hybrid", n=T, d=d, heads=1, head_dim=4, mlp_dim=0, vocab=V, out=V,
        readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=emb, pos=None, reads=reads, layers=[ly0, _make_ly1(mode="null")],
        routing_block_size=1, readout_router=ro_b_bank1,
    )
    res_n, streams_n = _lift_ledger_pass(
        lst_null, x, cfg=cfg, dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    assert any(st.bank == 1 and not st.is_hole for st in streams_n.values()), "bank-1 L0 stream must be lifted"
    assert not any("L1 attn_router" in pv.get("units", ()) for pv in res_n.provenance)
    assert not any("L1 attn_router" in st.units for st in streams_n.values())

    # 3. Causally active router must be verified, accounted in provenance/active_units/bank_dof,
    #    and recorded with bank=-1 and zero residual delta (no phantom write into bank 2)!
    lst_act = asm.Listing(
        arch="hybrid", n=T, d=d, heads=1, head_dim=4, mlp_dim=0, vocab=V, out=V,
        readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=emb, pos=None, reads=reads, layers=[ly0, _make_ly1(mode="active")],
        routing_block_size=1, readout_router=ro_b_bank2,
    )
    res_a, streams_a = _lift_ledger_pass(
        lst_act, x, cfg=cfg, dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    rt_pvs = [pv for pv in res_a.provenance if pv.get("sublayer") == "attn_router"]
    assert len(rt_pvs) == 1, f"expected 1 lifted attn_router provenance entry, got {res_a.provenance}"
    rt_pv = rt_pvs[0]
    expected_rt_dof = int(np.sum(np.abs(rq1) > cfg.active_eps)) + len(rb1)
    assert rt_pv["units"] == ["L1 attn_router"]
    assert rt_pv["bank_dof"] == expected_rt_dof
    assert rt_pv["is_hole"] is False
    assert rt_pv["control_kl"] > 1e-4
    assert rt_pv["causal_kl"] <= min(cfg.max_causal_kl, 0.35 * rt_pv["control_kl"])
    # Accounting includes L1 attn_router unit and its exact bank_dof
    rt_streams = [st for st in streams_a.values() if st.sublayer == "attn_router"]
    assert len(rt_streams) == 1
    rt_st = rt_streams[0]
    assert rt_st.bank == -1, f"attn_router must not occupy residual bank 1 + l // K_br, got bank={rt_st.bank}"
    assert float(np.max(np.abs(rt_st.delta))) == 0.0, "attn_router must not inject phantom residual delta"
    non_dead_units = {u for pv in res_a.provenance if pv.get("kind") != "dead" for u in pv.get("units", ())}
    assert "L1 attn_router" in non_dead_units
    assert res_a.stats["active_units"] == len(non_dead_units)
    assert res_a.stats["bank_dof"] >= expected_rt_dof

    # 4. Wrong/inverted symbolic router condition on the same active model must be rejected by causal KL!
    import tga_algzoo.decompile.ledger as ledger_mod

    orig_try_rt = ledger_mod._try_lift_ledger_router

    def _inverted_try_rt(*a, **kw):
        res_r = orig_try_rt(*a, **kw)
        if res_r is None:
            return None
        ex_r, k_r, dom_r, delta_r, note_r = res_r
        # Swap the two branches (`a` <-> `b`) so the symbolic router is inverted
        return ([ex_r[0], ex_r[1], ex_r[3], ex_r[2]], k_r, dom_r, delta_r, f"{note_r} [inverted]")

    ledger_mod._try_lift_ledger_router = _inverted_try_rt
    try:
        res_inv, streams_inv = _lift_ledger_pass(
            lst_act, x, cfg=cfg, dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
        )
    finally:
        ledger_mod._try_lift_ledger_router = orig_try_rt
    assert not any("L1 attn_router" in pv.get("units", ()) for pv in res_inv.provenance)
    assert not any("L1 attn_router" in st.units for st in streams_inv.values())


def test_bgdn_partial_head_joint_lift_no_double_count_ctrl_dof(monkeypatch):
    """[P2-1] Multi-head bGDN joint lift must not re-include already-spent `h_ctrl_dof` for a partially lifted head."""
    import tga_algzoo.decompile.ledger as ledger_mod
    from tga_algzoo.decompile.ledger import _lift_ledger_pass
    from tga_algzoo.decompile.ledger.types import _SubspacePatcher

    torch.manual_seed(29)
    V, T, B, d, H = 4, 6, 32, 8, 2
    cfg_m = ModelConfig(
        task="induction", arch="bgdn", d_model=d, n_heads=H, n_layers=1, mlp_dim=0,
        seq_len=T, input_range=V, readout="all", causal=True, pos_embed=False,
    )
    lst = asm.disassemble(build_model(cfg_m))
    ly0 = lst.layers[0]
    D = ly0.head_dim
    # Ensure all Q, K, B, a_read, b_read, convs, and OV weights are active on both heads
    rng = np.random.default_rng(923)
    ly0.q[:] = rng.normal(0.5, 0.2, ly0.q.shape).astype(np.float32)
    ly0.k[:] = rng.normal(0.5, 0.2, ly0.k.shape).astype(np.float32)
    ly0.B[:] = np.broadcast_to(np.eye(D, dtype=np.float32)[None], (H, D, D)).copy()
    ly0.a_read[:] = rng.normal(0.5, 0.2, ly0.a_read.shape).astype(np.float32)
    ly0.b_read[:] = rng.normal(0.5, 0.2, ly0.b_read.shape).astype(np.float32)
    ly0.q_conv[:] = 0.5
    ly0.k_conv[:] = 0.5
    ly0.v_conv[:] = 0.5
    ly0.ov[:] = rng.normal(0.5, 0.2, ly0.ov.shape).astype(np.float32)

    cfg = DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False, strict_dof=True)
    eps = cfg.active_eps
    nnz = lambda arr: int(np.sum(np.abs(arr) > eps))

    def _h_ctrl_dof(h_i: int) -> int:
        return (
            nnz(ly0.q[h_i]) + nnz(ly0.k[h_i]) + nnz(ly0.B[h_i])
            + nnz(ly0.a_read[h_i]) + nnz(ly0.b_read[h_i]) + 2
            + nnz(ly0.q_conv[h_i]) + nnz(ly0.k_conv[h_i])
        )

    def _ov_col_dof(h_i: int, cols: list[int]) -> int:
        return sum(
            nnz(ly0.ov[h_i, c, 0]) + nnz(ly0.ov[h_i, c, 1])
            + nnz(ly0.ov[h_i, c, 2]) + nnz(ly0.v_conv[h_i, c])
            for c in cols
        )

    all_cols = list(range(D))
    rest_cols = list(range(1, D))
    ctrl0, ctrl1 = _h_ctrl_dof(0), _h_ctrl_dof(1)
    ov0_c0, ov0_rest = _ov_col_dof(0, [0]), _ov_col_dof(0, rest_cols)
    ov1_all = _ov_col_dof(1, all_cols)
    expected_joint_dof = ov0_rest + ctrl1 + ov1_all
    expected_total_dof = ctrl0 + ov0_c0 + expected_joint_dof
    assert ctrl0 > 0 and ctrl1 > 0

    # Head 0 lifts col [0] per-head (leaving cols [1..D-1]); head 1 lifts nothing per-head (leaving [0..D-1]).
    def _mock_bgdn_head(lst_a, l_a, h_a, *a, **kw):
        if h_a == 0:
            return [("in", "int", V, [0], "h0_col0_lift", False)]
        return []

    def _mock_bgdn_joint(lst_a, l_a, ly_a, lc_a, hole_heads, *a, **kw):
        # Verify hole_heads itself already carries exact unspent DOFs
        by_h = {hh["h"]: hh for hh in hole_heads}
        assert by_h[0]["dof"] == ov0_rest and by_h[0]["head_dof"] == 0
        assert by_h[1]["dof"] == ctrl1 + ov1_all and by_h[1]["head_dof"] == ctrl1
        return ("in", "int", V, "joint_partial_lift", False)

    def _pass_bank_patch(self, *a, **kw):
        return {
            "subspace_r2": 0.99, "causal_kl": 0.001, "causal_tail_kl": 0.005, "causal_r2": None,
            "agree_drop": 0.0, "mean_kl": 1.0, "mean_tail_kl": 2.0, "mean_r2": None,
            "ctrl_kl": 1.5, "ctrl_tail_kl": 3.0, "ctrl_r2": None, "bridge_extra_dof": 0,
        }

    monkeypatch.setattr(ledger_mod, "_try_lift_bgdn_head", _mock_bgdn_head)
    monkeypatch.setattr(ledger_mod, "_try_lift_bgdn_layer_joint", _mock_bgdn_joint)
    monkeypatch.setattr(_SubspacePatcher, "verify_bank_patch", _pass_bank_patch)

    x = torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(925))
    res, _ = _lift_ledger_pass(
        lst, x, cfg=cfg, dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    pv_h0 = [pv for pv in res.provenance if pv.get("notes") == "h0_col0_lift"]
    pv_j = [pv for pv in res.provenance if pv.get("notes") == "joint_partial_lift"]
    assert len(pv_h0) == 1 and len(pv_j) == 1
    assert pv_h0[0]["bank_dof"] == ctrl0 + ov0_c0
    assert pv_j[0]["bank_dof"] == expected_joint_dof, (
        f"joint lift double-counted spent h0 ctrl DOF: got {pv_j[0]['bank_dof']}, expected {expected_joint_dof}"
    )
    assert res.stats["bank_dof"] == expected_total_dof
    assert sum(int(pv["bank_dof"]) for pv in res.provenance) == expected_total_dof

    # Also verify strict_dof gate uses exact unspent `expected_joint_dof` (rejects expr with dof == expected_joint_dof
    # which would have falsely passed against inflated `expected_joint_dof + ctrl0`).
    orig_expr_dof = shrdlu.expr_dof

    def _inflated_expr_dof(ex):
        if ex == ["%", "in", 2]:
            return expected_joint_dof
        return orig_expr_dof(ex)

    monkeypatch.setattr(shrdlu, "expr_dof", _inflated_expr_dof)
    monkeypatch.setattr(
        ledger_mod, "_try_lift_bgdn_layer_joint",
        lambda *a, **kw: (["%", "in", 2], "int", 2, "joint_over_budget", False),
    )
    res_rej, _ = _lift_ledger_pass(
        lst, x, cfg=cfg, dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    assert not any(pv.get("notes") == "joint_over_budget" for pv in res_rej.provenance)


def test_wave9b_p1_11_nope_bgdn_decompile_longer_seq_and_dead_joint_mh_guard(monkeypatch):
    """[Wave 9B P1-11] (1) Decompiling a NoPE `bgdn` listing on `T = 2 * lst.n` uses `n_eff = max(lst.n, T)`
    instead of crashing with `ValueError: input length T exceeds program n`.
    (2) A causally dead joint multi-head bank (`st_mh.name not in ledger`) never supersedes per-head
    holes or decrements `total_bank_dof`."""
    from tga_algzoo.decompile.ledger import _lift_ledger_pass
    from tga_algzoo.decompile.ledger.types import _SubspacePatcher

    # --- Part 1: NoPE `bgdn` listing compiled/built at n=6, decompiled on T = 2 * lst.n = 12 ---
    cfg_m = ModelConfig(
        task="prefix_parity", seq_len=6, arch="bgdn", d_model=8,
        n_layers=1, gdn_heads=2, gdn_head_dim=4, mlp_dim=0,
    )
    lst_nope = asm.disassemble(build_model(cfg_m, seed=911))
    assert not lst_nope.pos_embed and lst_nope.n == 6
    T_long = 2 * lst_nope.n
    x_long = torch.randint(0, 2, (16, T_long), generator=torch.Generator().manual_seed(911))
    res_long = decompile(
        lst_nope, x_long,
        config=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
    )
    assert res_long.program.n == T_long
    assert shrdlu.check_program(res_long.program) == []
    ev_long = shrdlu.eval_program(res_long.program, x_long)
    assert ev_long.value.data.shape[:2] == (16, T_long)

    # --- Part 2: Dead joint multi-head bank (`st_mh.name not in ledger`) must NOT decrement `total_bank_dof` ---
    # Compile a real 1-layer bTGA program and duplicate its head so both heads produce high train-CV R²
    # near-misses writing into the exact same subspace (`ovl == 1.0 >= 0.25`)
    lst_1h = compile_program(
        "(btga (n 4) (in 4) (out 5) (readout all) bidirectional ape (count-of in))"
    )
    ly_1h = lst_1h.layers[0]
    ly_2h = asm.Layer(
        mixer="btga",
        q=np.concatenate([ly_1h.q, ly_1h.q], axis=0),
        k=np.concatenate([ly_1h.k, ly_1h.k], axis=0),
        B=np.concatenate([ly_1h.B, ly_1h.B], axis=0),
        ov=np.concatenate([ly_1h.ov, ly_1h.ov], axis=0),
        mlp=np.zeros((0, 3, lst_1h.d), dtype=np.float32),
        gamma=np.concatenate([ly_1h.gamma, ly_1h.gamma], axis=0),
    )
    lst_mh = asm.Listing(
        arch=lst_1h.arch, n=lst_1h.n, readout=lst_1h.readout, causal=lst_1h.causal,
        pos_embed=lst_1h.pos_embed, heads=ly_2h.heads, head_dim=ly_2h.head_dim,
        mlp_dim=0, d=lst_1h.d, vocab=lst_1h.vocab, out=lst_1h.out,
        embed=lst_1h.embed.copy(), pos=lst_1h.pos.copy(), layers=[ly_2h], reads=lst_1h.reads.copy(),
    )
    x_mh = torch.randint(0, 4, (32, 4), generator=torch.Generator().manual_seed(912))
    # Force per-head lifts to fail the causal gate (becoming near-miss holes) while the joint multi-head
    # lift (combining both heads, larger `bank_dof`) appears causally dead (`mean_kl = 0.0`).
    seen_dofs: list[int] = []
    mh_calls = {"joint_dead": 0}

    def _mock_verify(self, l, sublayer, delta_bank, Y_feats, rng, **kw):
        bd = int(kw.get("bank_dof", 0))
        if sublayer == "attn":
            if seen_dofs and bd > max(seen_dofs):
                mh_calls["joint_dead"] += 1
                return {
                    "subspace_r2": 0.99, "causal_kl": 0.0, "causal_tail_kl": 0.0, "causal_r2": None,
                    "agree_drop": 0.0, "mean_kl": 0.0, "mean_tail_kl": 0.0, "mean_r2": None,
                    "ctrl_kl": 0.0, "ctrl_tail_kl": 0.0, "ctrl_r2": None, "bridge_extra_dof": 0,
                }
            seen_dofs.append(bd)
        return {
            "subspace_r2": 0.70, "causal_kl": 0.40, "causal_tail_kl": 1.2, "causal_r2": None,
            "agree_drop": 0.2, "mean_kl": 2.0, "mean_tail_kl": 4.0, "mean_r2": None,
            "ctrl_kl": 2.0, "ctrl_tail_kl": 4.0, "ctrl_r2": None, "bridge_extra_dof": 0,
        }

    monkeypatch.setattr(_SubspacePatcher, "verify_bank_patch", _mock_verify)
    res_mh, _ = _lift_ledger_pass(
        lst_mh, x_mh,
        cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
        dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    assert mh_calls["joint_dead"] >= 1, "expected joint multi-head dead-bank path to execute"
    # No per-head hole should be turned into a feeder for a dead joint bank, and `bank_dof` must stay consistent
    assert not any(
        pv.get("kind") == "feeder" and "joint L0 multi-head" in str(pv.get("notes", ""))
        for pv in res_mh.provenance
    )
    non_dead_dof = sum(int(pv.get("bank_dof", 0)) for pv in res_mh.provenance if pv.get("kind") != "dead")
    assert res_mh.stats["bank_dof"] == non_dead_dof
    assert res_mh.stats["bank_dof"] > 0














