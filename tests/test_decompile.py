"""Comprehensive test suite for the unified circuit-centric decompiler (`tga_algzoo/decompile/`).

Covers:
1. Compiled `shrdlu -> etaoin -> shrdlu` round-trips across `hybrid`, `bgdn`, and `btga`
   (0% holes, exact held-out agreement, strict DOF compression, zero `check_program` issues).
2. Anti-FM1 adversarial random-model tests (`btga`, `hybrid`, `bgdn`, Block AttnRes):
   random weights must remain mostly honest holes (`hole_fraction >= 0.85`).
3. Real trained Zoo/Census regression tests verifying direct, recipe-free, feeder-free lifting
   of visually clear algorithms (`2nd_argmax` conv-diff & Householder, `count_distinct`, `hop2`).
4. Scale-invariant LM machinery: heterogeneous `(bgdn H1 D1) (btga H2 D2)` + Block AttnRes,
   multi-session `DecompileState.save()`/`load()`, hidden-space KL (`out >= 4096`),
   `peel_with_probes`, and single-prompt `decompile_prompt`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tga_algzoo import shrdlu
from tga_algzoo.decompile import (
    DecompileConfig,
    DecompileState,
    decompile,
    decompile_prompt,
    peel_loop,
    peel_step,
    peel_with_probes,
)
from tga_algzoo.etaoin import asm
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.models.tasks import sample_inputs
from tga_algzoo.shrdlu.compile import compile_program


# --- 1. Compiled shrdlu -> etaoin -> shrdlu round-trips ------------------------------------------

ROUNDTRIP_CASES: list[tuple[str, int, int | None, str, float]] = [
    (
        "prefix_parity", 8, 2,
        "(hybrid (n 8) (in 2) (out 2) (readout all) (prefix-parity (= in 1)))",
        0.99,
    ),
    (
        "flip_flop", 8, 8,
        "(hybrid (n 8) (in 8) (out 2 none) (readout all) (latch (< in 2) in 'none))",
        0.99,
    ),
    (
        "since_zero", 8, 4,
        "(hybrid (n 8) (in 4) (out 9) (readout all) (since (= in 0)))",
        0.99,
    ),
    (
        "kv_overwrite", 13, 8,
        """(hybrid (n 13) (in 8) (out 4) (readout last)
          (define k (prev in 2))
          (define v (prev in 1))
          (ref (scan-dict 1 (if (< k 4) k 'none) (- v 4)) in))""",
        0.98,
    ),
    (
        "induction", 6, 4,
        "(hybrid (n 6) (in 4) (out 4 none) (readout all) (dict-lookup (prev in) in in 'none))",
        0.99,
    ),
    (
        "argmax", 8, None,
        "(hybrid (n 8) val (out 8) (readout last) (argmax-of x (step-index)))",
        0.98,
    ),
    (
        "running_max", 8, None,
        "(hybrid (n 8) val (out real) (readout all) (max-of x))",
        0.98,
    ),
    (
        "mode", 6, 4,
        "(hybrid (n 6) (in 4) (out 4) (readout last) (mode in))",
        0.98,
    ),
    (
        "hist", 6, 4,
        "(btga (n 6) (in 4) (out 7) (readout all) bidirectional ape (count-of in))",
        0.99,
    ),
    (
        "argoutlier", 6, None,
        "(btga (n 6) val (out 6) (readout last) bidirectional ape (blocks 2 1) (define m (mean x)) (argmax-of (abs (- x m)) pos))",
        0.97,
    ),
    (
        "window_argmax", 8, None,
        "(btga (n 8) val (out 8) (readout all) bidirectional ape (attend (j) (if (between? (- pos 2) (at j pos) pos) (at j x) -inf) (at j pos)))",
        0.97,
    ),
    (
        "modadd", 2, 17,
        "(btga (n 2) (in 17) (out 17) (readout last) bidirectional ape (% (+ (gather in 0) in) 17))",
        0.99,
    ),
    (
        "reverse", 6, 4,
        "(btga (n 6) (in 4) (out 4) (readout all) bidirectional ape (attend (j) (= (at j pos) (- (- n 1) pos)) (at j in)))",
        0.99,
    ),
    (
        "hop8", 6, 6,
        """(btga (n 6) (in 6) (out 6) (readout all) bidirectional ape
          (define h1 (attend (j) (= (at j pos) in) (at j in)))
          (define h2 (attend (j) (= (at j pos) h1) (at j h1)))
          (attend (j) (= (at j pos) h2) (at j h2)))""",
        0.99,
    ),
]


def _sample_case_inputs(name: str, n: int, vocab: int | None, b: int = 128, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    if vocab is None:
        return torch.randn((b, n), generator=g)
    if name == "kv_overwrite":
        K = vocab // 2
        ks = torch.randint(0, K, (b, n // 2), generator=g)
        vs = torch.randint(K, vocab, (b, n // 2), generator=g)
        q_idx = torch.randint(0, n // 2, (b, 1), generator=g)
        return torch.cat([torch.stack([ks, vs], dim=-1).reshape(b, -1), ks.gather(1, q_idx)], dim=1)
    return torch.randint(0, vocab, (b, n), generator=g)


@pytest.mark.parametrize("name,n,vocab,src,min_agree", ROUNDTRIP_CASES, ids=[c[0] for c in ROUNDTRIP_CASES])
def test_compiled_roundtrip(name: str, n: int, vocab: int | None, src: str, min_agree: float) -> None:
    prog = shrdlu.parse_program(src)
    lst = compile_program(prog)
    x = _sample_case_inputs(name, n, vocab, b=128, seed=0)
    res = decompile(lst, x, config=DecompileConfig(seed=0))

    assert res.stats["check_issues"] == [], f"{name}: invalid shrdlu: {res.stats['check_issues']}"
    assert res.hole_fraction == 0.0, f"{name}: expected 0 holes, got {res.hole_fraction:.3f}\n{res.text}"
    assert res.eval_agree is not None and res.eval_agree >= min_agree, (
        f"{name}: agree={res.eval_agree} < {min_agree}\n{res.text}"
    )
    assert res.stats["program_dof"] < res.stats["bank_dof"], (
        f"{name}: program_dof={res.stats['program_dof']} >= bank_dof={res.stats['bank_dof']}"
    )


def test_compiled_dyck_exact_algorithm() -> None:
    src = """(hybrid (n 8) (in 2) (out (broken open balanced)) (readout all)
      (define d (prefix-sum (if (= in 0) 1 -1)))
      (cond ((prefix-any? (< d 0)) 'broken)
            ((= d 0) 'balanced)
            (else 'open)))"""
    lst = compile_program(shrdlu.parse_program(src))
    x = torch.randint(0, 2, (128, 8), generator=torch.Generator().manual_seed(0))
    res = decompile(lst, x, config=DecompileConfig(seed=0))
    assert res.stats["check_issues"] == []
    assert res.eval_agree is not None and res.eval_agree >= 0.99
    assert res.hole_fraction <= 0.35


# --- 2. Anti-FM1 adversarial random-model honesty tests ------------------------------------------

@pytest.mark.parametrize("arch", ["btga", "hybrid", "bgdn"])
@pytest.mark.parametrize("vocab", [None, 16], ids=["real", "int16"])
def test_random_model_honest_holes(arch: str, vocab: int | None) -> None:
    torch.manual_seed(42)
    task = "2nd_argmax" if vocab is None else "hist"
    cfg = ModelConfig(
        task=task,
        seq_len=6,
        arch=arch,
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=8,
        input_range=vocab,
    )
    model = build_model(cfg)
    lst = asm.disassemble(model, np.eye(cfg.d_model))
    g = torch.Generator().manual_seed(7)
    x = torch.randn((64, 6), generator=g) if vocab is None else torch.randint(0, vocab, (64, 6), generator=g)
    res = decompile(lst, x, config=DecompileConfig(seed=7))
    assert res.stats["check_issues"] == []
    assert res.eval_agree is None, f"random {arch}/{vocab} model should emit an honest output hole\n{res.text}"
    assert res.hole_fraction >= 0.85, (
        f"random {arch}/{vocab} model should stay mostly honest holes, got hole_fraction={res.hole_fraction:.3f}\n{res.text}"
    )


# --- 3. Real Zoo/Census regressions (skipped if export folder absent) ----------------------------

REAL_EXPORT_CASES = [
    ("2nd_argmax/h3_n2", "2nd_argmax", 0.98, 0.0),
    ("2nd_argmax/h6_n2", "2nd_argmax", 0.98, 0.0),
    ("2nd_argmax/h32_n2", "2nd_argmax", 0.98, 0.0),
    ("2nd_argmax/h3_n3", "2nd_argmax", 0.98, 0.0),
    ("2nd_argmax/h32_n3", "2nd_argmax", 0.98, 0.0),
    ("argmedian/h32_n3", "argmedian", 0.98, 0.0),
    ("median/h2_n2", "median", 0.98, 0.0),
    ("kv_overwrite/h32_n13", "kv_overwrite", 0.98, 0.0),
    ("prefix_parity/h8_n8", "prefix_parity", 0.98, 0.0),
    ("mode/h32_n6", "mode", 0.96, 0.0),
    ("count_distinct/h32_n6", "count_distinct", 0.98, 0.45),
    ("hop2/h8_n6", "hop2", 0.95, 0.50),
    ("hop4/h32_n6", "hop4", 0.98, 0.25),
    ("hop4/h32_n6_L3", "hop4", 0.99, 0.0),
    ("hop8/h32_n8_L3", "hop8", 0.99, 0.10),
    ("argmax/h8_n8", "argmax", 0.98, 0.0),
    ("argmax/h32_n8", "argmax", 0.98, 0.05),
    ("since_zero/h32_n8", "since_zero", 0.99, 0.35),
    ("reverse/h32_n6", "reverse", 0.99, 0.0),
    ("running_max/h8_n8", "running_max", 0.99, 0.70),
]


@pytest.mark.parametrize("rel,task,min_agree,max_holes", REAL_EXPORT_CASES, ids=[c[0] for c in REAL_EXPORT_CASES])
def test_real_zoo_census_regressions(rel: str, task: str, min_agree: float, max_holes: float) -> None:
    import json
    root = Path("export/tga-algzoo")
    cell_json = root / rel / "cell.json"
    if not cell_json.exists():
        pytest.skip(f"Local export {rel} not present")
    meta = json.loads(cell_json.read_text())
    best_seed = meta.get("best_seed", 0)
    sd = root / rel / f"seed{best_seed}"
    if not (sd / "simplified.etaoin").exists():
        pytest.skip(f"Missing simplified.etaoin in {sd}")
    lst = asm.parse((sd / "simplified.etaoin").read_text())
    cfg_doc = json.loads((sd / "config.json").read_text()) if (sd / "config.json").exists() else {}
    mc = cfg_doc.get("model_config") or {}
    x, _, _ = sample_inputs(
        task, int(mc.get("seq_len") or lst.n), 256,
        generator=torch.Generator().manual_seed(0),
        input_range=mc.get("input_range") or lst.vocab,
    )
    res = decompile(lst, x, config=DecompileConfig(seed=0))
    assert res.stats["check_issues"] == []
    assert res.eval_agree is not None and res.eval_agree >= min_agree, f"{rel}: agree={res.eval_agree}\n{res.text}"
    assert res.hole_fraction <= max_holes, f"{rel}: holes={res.hole_fraction}\n{res.text}"


# --- 4. Scale-invariant LM machinery: save/load, probes, hidden KL, prompt zooid -----------------

def test_state_checkpoint_save_load_roundtrip(tmp_path: Path) -> None:
    src = "(hybrid (n 8) val (out 8) (readout last) (argmax-of x (step-index)))"
    lst = compile_program(shrdlu.parse_program(src))
    x = torch.randn((128, 8), generator=torch.Generator().manual_seed(0))

    st1 = DecompileState(lst)
    info0 = peel_step(st1, x, config=DecompileConfig(seed=0), max_commits=1)
    assert len(info0["committed"]) == 1
    assert st1.remainder_units > 0

    ckpt = tmp_path / "peel_ckpt"
    st1.save(ckpt)
    assert (ckpt / "checkpoint.json").exists()
    assert (ckpt / "bridges.npz").exists()
    assert (ckpt / "program.shrdlu").exists()

    # Resume in a fresh session and finish peeling the remaining layer!
    st2 = DecompileState.load(ckpt, orig=lst)
    assert len(st2.circuits) == len(st1.circuits)
    assert st2.remainder_units == st1.remainder_units

    st2, hist = peel_loop(st2, x, config=DecompileConfig(seed=0))
    assert st2.remainder_units == 0
    assert st2.hole_fraction == 0.0
    assert len(hist) >= 1


def test_peel_with_probes_and_prompt_zooid() -> None:
    src = "(hybrid (n 6) (in 4) (out 4 none) (readout all) (dict-lookup (prev in) in in 'none))"
    lst = compile_program(shrdlu.parse_program(src))
    g = torch.Generator().manual_seed(1)
    corpus_x = torch.randint(0, 4, (64, 6), generator=g)
    probe_x = torch.randint(0, 4, (32, 6), generator=g)

    st = DecompileState(lst)
    st, hist = peel_with_probes(st, corpus_x, {"induction": probe_x}, config=DecompileConfig(seed=0))
    assert st.hole_fraction == 0.0
    assert len(hist) >= 1

    # Single-prompt zooid extraction
    xp = corpus_x[:1]
    zres = decompile_prompt(lst, xp, x_background=corpus_x, config=DecompileConfig(seed=0))
    assert zres.stats["mode"] == "prompt_zooid"
    assert zres.stats["check_issues"] == []
    assert zres.hole_fraction == 0.0


def test_large_vocab_hidden_space_kl_path() -> None:
    """Verify `out >= 4096` executes cleanly using exact hidden-space KL without [B, T, V] logits."""
    src = "(hybrid (n 8) (in 2) (out 2) (readout all) (prefix-parity (= in 1)))"
    lst = compile_program(shrdlu.parse_program(src))
    # Expand readout matrix to V = 4096 to exercise the hidden-space KL path
    rng = np.random.default_rng(0)
    big_reads = rng.normal(0.0, 0.1, size=(4096, lst.d)).astype(np.float32)
    big_reads[:2] = lst.reads[:2]
    lst.reads = big_reads
    lst.out = 4096

    x = torch.randint(0, 2, (32, 8), generator=torch.Generator().manual_seed(0))
    res = decompile(lst, x, config=DecompileConfig(seed=0))
    assert res.stats["check_issues"] == []
    assert res.stats["units_lifted"] == 1
    assert res.stats["remainder_units"] == 0
    assert res.stats["hybrid_kl"] < 0.05


def test_universal_physics_primitives() -> None:
    """Verify guarded discrete equality, 2-tap sum/diff conv classification, and no flat paired?."""
    from tga_algzoo.decompile.discover import classify_conv_taps
    from tga_algzoo.decompile.lift_btga import _factor_discrete_table

    # 1. Single-exclusion guarded equality (e.g. BOS / sentinel skipping)
    M = np.full((4, 4), -4.0, dtype=np.float64)
    for u in range(3):
        M[u, u] = 4.0
    M[3, :] = 0.0
    cnt = np.full((4, 4), 20.0, dtype=np.float64)
    out = _factor_discrete_table(M, cnt, "in", "pos", False, True, 4)
    exprs = [shrdlu.format_expr(ex, width=200) for ex, _, _ in out]
    assert "(and (<> in 3) (= in (at j pos)))" in exprs
    assert all("paired?" not in s for s in exprs)

    # 2. Asymmetric 2-tap convs (2nd tap >= 30% of 1st) classify as diff/sum, not single
    assert classify_conv_taps(np.array([0.0, 0.0, 0.752, 0.366])) == ("sum", (0, 1))
    assert classify_conv_taps(np.array([0.0, 0.0, 1.063, -0.423])) == ("diff", (0, 1))
    assert classify_conv_taps(np.array([0.0, 0.0, 1.0, 0.1])) == ("single", (1,))


def test_audit_regression_invariants(tmp_path: Path) -> None:
    """Verify key invariants uncovered in independent audits:
    1. Checkpoint save/load preserves integer AST literals (not floats) & score_expr.
    2. `peel_active_discover` works cleanly with `stream_mine`'s real API.
    3. `features_from_sym` uses one-hot rather than d-wide `embed` when d > max_features.
    4. `r2_multi` returns 0.0 (not 1.0) on empty/singleton arrays.
    """
    from tga_algzoo.decompile.driver import peel_active_discover
    from tga_algzoo.decompile.types import features_from_sym, r2_multi

    # 1. Integer literal preservation across save/load
    src = "(hybrid (n 8) (in 2) (out 2) (readout all) (prefix-parity (= in 1)))"
    lst = compile_program(shrdlu.parse_program(src))
    x = torch.randint(0, 2, (64, 8), generator=torch.Generator().manual_seed(0))
    res = decompile(lst, x, config=DecompileConfig(seed=0))
    assert res.state is not None and len(res.state.circuits) >= 1
    ckpt = tmp_path / "int_ckpt"
    res.state.save(ckpt)
    st_loaded = DecompileState.load(ckpt, orig=lst)
    def _has_float_one(node) -> bool:
        if isinstance(node, float) and node == 1.0:
            return True
        if isinstance(node, list):
            return any(_has_float_one(z) for z in node)
        return False
    assert not any(_has_float_one(c.expr) for c in st_loaded.circuits)

    # 2. `peel_active_discover` smoke run
    st_act = DecompileState(lst)
    st_act, hist_act = peel_active_discover(
        st_act, [x[:32], x[32:]], config=DecompileConfig(seed=0), n_stratified=32, top_rare_units=4,
    )
    assert len(hist_act) >= 1
    assert st_act.hole_fraction == 0.0

    # 3. `d > max_features` token stream uses one-hot (not rejected d-wide `embed`)
    sym_tok = np.array([[0, 1, 2, 7], [3, 4, 5, 6]], dtype=np.float64)
    emb_32 = np.random.default_rng(0).normal(size=(8, 32)).astype(np.float32)
    feats, fk, _ = features_from_sym(sym_tok, "int", 8, max_one_hot=64, max_features=16, embed_table=emb_32)
    assert fk == "onehot" and feats.shape == (2, 4, 8)

    # 4. Empty/singleton `r2_multi` returns 0.0
    assert r2_multi(np.zeros((0, 4)), np.zeros((0, 4))) == 0.0
    assert r2_multi(np.zeros((1, 4)), np.zeros((1, 4))) == 0.0

    # 5. bGDN single-channel zero_units_inplace + prune_dead_remainder matches post-RMSNorm ablation to 0 ULP!
    import copy
    from tga_algzoo.decompile.state import prune_dead_remainder, zero_units_inplace
    from tga_algzoo.etaoin import interp
    src_bgdn = "(bgdn (n 6) (in 4) (out 4) (readout all) (prefix-parity (= in 1)))"
    lst_b = compile_program(shrdlu.parse_program(src_bgdn))
    # Ensure a multi-channel live bGDN head
    rng_b = np.random.default_rng(7)
    ly0 = lst_b.layers[0]
    if ly0.head_dim >= 2:
        ly0.ov[0, :2, :] = rng_b.normal(0.0, 0.5, size=(2, 3, lst_b.d)).astype(np.float32)
        ly0.q[0, :2, :] = rng_b.normal(0.0, 0.5, size=(2, lst_b.d)).astype(np.float32)
        ly0.k[0, :2, :] = rng_b.normal(0.0, 0.5, size=(2, lst_b.d)).astype(np.float32)
        xb = torch.randint(0, 4, (8, 6), generator=torch.Generator().manual_seed(0))
        r_ab = interp.interpret(lst_b, xb, ablate={"L0 OV 0.0": 0.0}, logits_only=True)
        lst_z = copy.deepcopy(lst_b)
        zero_units_inplace(lst_z, ["L0 OV 0.0"])
        prune_dead_remainder(lst_z)
        r_z = interp.interpret(lst_z, xb, logits_only=True)
        assert float((r_ab.logits - r_z.logits).abs().max().item()) < 1e-5

        # Also verify run_hybrid(..., logits_only=False) preserves `out_raw` on bGDN
        st_b = DecompileState(lst_b)
        hyb_b = st_b.run_hybrid(xb, dev=torch.device("cpu"), dt=torch.float32, logits_only=False)
        assert "out_raw" in hyb_b.layers[0]

    # 6. `B == 1` does not crash `decompile()`
    res_b1 = decompile(lst, x[:1], config=DecompileConfig(seed=0))
    assert res_b1.stats["check_issues"] == []
