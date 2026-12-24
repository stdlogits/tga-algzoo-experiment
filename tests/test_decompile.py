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
        ("prefix_parity", 8, 2, "(hybrid (n 8) (tok 2) (out 2) (readout all) causal nope (toggle (= tok 1) #f))"),
        ("flip_flop", 8, 8, "(hybrid (n 8) (tok 8) (out 3) (readout all) causal nope (latch (< tok 2) tok 'none))"),
        ("since_zero", 8, 4, "(hybrid (n 8) (tok 4) (out 9) (readout all) causal nope (reset-count (= tok 0)))"),
        (
            "kv_overwrite", 13, 8,
            """(hybrid (n 13) (tok 8) (out 4) (readout last) causal nope
                 (define k (shift 2 tok))
                 (define v (shift 1 tok))
                 (kv-get (kv-store (if (< k 4) k 'none) (- v 4)) tok))""",
        ),
        (
            "kv_overflow", 21, 20,
            """(hybrid (n 21) (tok 20) (out 10) (readout last) causal nope
                 (define prev-k (shift 1 tok))
                 (- (fetch (select (= tok (key prev-k))) tok) 10))""",
        ),
        (
            "induction", 6, 4,
            """(hybrid (n 6) (tok 4) (out 5) (readout all) causal nope
                 (kv-get (kv-store (shift 1 tok) tok) tok 'none))""",
        ),
        (
            "argmax", 8, None,
            """(hybrid (n 8) val (out 8) (readout last) causal nope
                 (define pos (step-index))
                 (fetch (select (key x)) pos))""",
        ),
        (
            "hist", 6, 4,
            """(btga (n 6) (tok 4) (out 7) (readout all)
                 (define freq (hist-of tok))
                 (quantize (* freq n) 6))""",
        ),
        (
            "mode", 6, 4,
            """(hybrid (n 6) (tok 4) (out 4) (readout last) causal nope
                 (argmax-vec (mean (one-hot tok))))""",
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
            """(btga (n 2) (tok 17) (out 17) (readout last)
                 (define a (gather 0 tok))
                 (% (+ a tok) 17))""",
        ),
        (
            "reverse", 6, 4,
            """(btga (n 6) (tok 4) (out 4) (readout all)
                 (gather (- (- n 1) pos) tok))""",
        ),
        (
            "hop8", 8, 8,
            """(btga (n 8) (tok 8) (out 8) (readout all)
                 (define f2 (gather tok tok))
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
        ("hop2", "export/tga-algzoo/hop2/h8_n6/seed0/simplified.etaoin"),
    ],
)
def test_decompile_real_simplified_models(task, rel_path):
    """Real trained & simplified models from export/tga-algzoo decompile cleanly."""
    if not os.path.exists(rel_path):
        pytest.skip(f"{rel_path} not present locally")
    lst = asm.parse(open(rel_path).read())
    x, _ = sample_batch(task, lst.n, 256, generator=step_generator(5, 0), input_range=lst.vocab)
    res = decompile(lst, x)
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
        (btga (n 8) (tok 100) (out 100) (readout all) causal
          (define prev (fetch (select (= (- pos 1) (key pos))) tok))
          (fetch (select (= tok (key prev))) tok))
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
    src_rev = "(btga (n 6) (tok 6) (out 6) (readout all) (gather (- (- n 1) pos) tok))"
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
    src = "(hybrid (n 8) (tok 4) (out 4) (readout all) causal nope (shift 1 tok))"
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
    src_ind = "(hybrid (n 6) (tok 4) (out 5) (readout all) causal nope (kv-get (kv-store (shift 1 tok) tok) tok 'none))"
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




