"""Tests for exact `shrdlu` v4 simplifier/linter/prettifier (`shrdlu_opt.py`) and Ghidra-style
modular iterative decompilation checkpoints (`peel.py`)."""

from __future__ import annotations

import copy
import json

import numpy as np
import torch

from tga_algzoo.etaoin import asm, interp, simplify
from tga_algzoo.analysis import lens, unit_graph
from tga_algzoo.decompile import peel
from tga_algzoo import shrdlu
from tga_algzoo.shrdlu import opt as shrdlu_opt
from tga_algzoo.shrdlu.compile import compile_program
from tga_algzoo.models.tasks import sample_batch, step_generator


def test_shrdlu_opt_simplify_lint_prettify_exact():
    """`simplify_shrdlu` preserves semantics bit-for-bit while folding identities, duplicates, and dead bindings."""
    raw_src = """
    (hybrid (n 6) (in 6) (out 6) (readout all)
      (define r1 (in? in (vec 1 3)))
      (define r2 (in? in (vec 1 3)))
      (define unused (= in 5))
      (define sqx (* (+ (if #t 1 0) 0) (+ (if (not (not r1)) 1 0) 0)))
      (define draft
        (-> (vote r1 (vec 2) 2.5)
            (+ (vote r2 (vec 2) -1.0))
            (+ (? (from r1 r2) (type (vec out))))))
      draft)
    """
    p_raw = shrdlu.parse_program(raw_src)
    lint_raw = shrdlu_opt.lint_shrdlu(p_raw)
    assert any("unused binding" in msg for msg in lint_raw)

    p_simp = shrdlu_opt.simplify_shrdlu(p_raw)
    assert shrdlu.check_program(p_simp) == []
    # Exact semantics match on random batch
    x = torch.randint(0, 6, (32, 6), generator=torch.Generator().manual_seed(0))
    ev_raw = shrdlu.eval_program(p_raw, x)
    ev_simp = shrdlu.eval_program(p_simp, x)
    assert torch.allclose(ev_raw.value.data, ev_simp.value.data, atol=1e-6)
    # Duplicate `r2` merged into `r1`, `unused` and `sqx` pruned; glosses & section headers rendered cleanly
    txt = shrdlu_opt.prettify_shrdlu(
        p_simp,
        glosses={"r1": "tokens 1 or 3"},
        sections={"r1": "Features", "draft": "Draft logits"},
    )
    assert "unused" not in txt
    assert "r2" not in txt
    assert "sqx" not in txt
    assert "; tokens 1 or 3" in txt
    assert ";; Features" in txt
    assert ";; Draft logits" in txt
    # Prettified output re-parses cleanly with 0 lint issues!
    p_re = shrdlu.parse_program(txt)
    assert shrdlu_opt.lint_shrdlu(p_re) == []


def test_peel_full_mechanistic_and_checkpoint_roundtrip(tmp_path):
    """Full mechanistic peel zeroes `remainder.etaoin`, saves pure v4 `.shrdlu` + sidecar, and reloads cleanly."""
    src = "(hybrid (n 8) (in 8) (out 2 none) (readout all) (latch (< in 2) in 'none))"
    lst = compile_program(src)
    x, _ = sample_batch("flip_flop", 8, 128, generator=step_generator(3, 0), input_range=8)

    ckpt = peel.DecompileCheckpoint(lst)
    rec = peel.peel_step(ckpt, x)
    assert rec["hole_fraction"] == 0.0
    assert rec["cum_kl"] <= 0.01 and rec["cum_tail_kl"] <= 0.05

    save_dir = ckpt.save(tmp_path / "ff_ckpt", write_etaoin=True, split_modules=True)
    assert (save_dir / "program.shrdlu").exists()
    assert (save_dir / "remainder.etaoin").exists()
    assert (save_dir / "bridges.etaoin").exists()
    assert (save_dir / "checkpoint.json").exists()

    reloaded = peel.DecompileCheckpoint.load(save_dir, orig=lst)
    assert reloaded.hole_fraction == 0.0
    assert reloaded.round_idx == 1
    comp = peel.compact_checkpoint(reloaded)
    assert comp["lint_errors"] == []


def test_peel_multi_session_incremental_and_bounded_search(tmp_path):
    """Multi-session peeling: Session 1 peels one bank, saves to disk; Session 2 reloads & peels next bank via bounded search!"""
    # Construct a 2-layer bTGA model with 2 distinct MLP circuits in L0 and L1 reading `in`:
    #   L0 MLP 0: fires on `in == 1`, writes to slot 6
    #   L1 MLP 0: fires on `in == 2`, writes to slot 7
    #   Readout reads in + slot 6 (boosts class 3) + slot 7 (boosts class 4)
    d, V, n = 8, 6, 6
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    pos = np.zeros((n, d), dtype=np.float32)

    def _empty_layer() -> asm.Layer:
        return asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )

    l0 = _empty_layer()
    l0.mlp[0, 0, 1] = 4.0   # gate on in==1
    l0.mlp[0, 1, 1] = 4.0   # up on in==1
    l0.mlp[0, 2, 6] = 2.0   # write slot 6
    # Redundant dense-ish weights so bank_dof > expr_dof
    l0.mlp[0, 0, 0] = -1.0
    l0.mlp[0, 1, 0] = -1.0
    l0.mlp[0, 0, 2] = -0.5

    l1 = _empty_layer()
    l1.mlp[0, 0, 2] = 4.0   # gate on in==2
    l1.mlp[0, 1, 2] = 4.0   # up on in==2
    l1.mlp[0, 2, 7] = 2.0   # write slot 7
    l1.mlp[0, 0, 0] = -1.0
    l1.mlp[0, 1, 0] = -1.0
    l1.mlp[0, 0, 3] = -0.5

    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 1.5
    reads[3, 6] = 5.0
    reads[4, 7] = 5.0

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=pos, layers=[l0, l1], reads=reads,
    )
    x = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(11))

    # Session 1: exercise Tier-2 bounded circuit-aware search directly (`use_mechanistic=False`, `max_commits_per_step=1`)
    ckpt = peel.DecompileCheckpoint(lst)
    cfg1 = peel.PeelConfig(use_mechanistic=False, max_commits_per_step=1, max_cum_kl=0.05, max_cum_tail_kl=0.10)
    r1 = peel.peel_step(ckpt, x, cfg=cfg1)
    assert len(r1["committed"]) == 1
    assert ckpt.remainder_units == 1
    assert r1["cum_kl"] < 0.01 and r1["cum_tail_kl"] < 0.05

    # Save to disk at end of Session 1 (with human-readable `remainder.etaoin` and `bridges.etaoin`!)
    sdir = ckpt.save(tmp_path / "sess_ckpt", write_etaoin=True)
    assert (sdir / "remainder.etaoin").exists()
    assert (sdir / "bridges.etaoin").exists()

    # Session 2: reload from disk and peel the remaining circuit!
    ckpt2 = peel.DecompileCheckpoint.load(sdir, orig=lst)
    assert len(ckpt2.circuits) == 1 and ckpt2.remainder_units == 1
    r2 = peel.peel_step(ckpt2, x, cfg=cfg1)
    assert len(r2["committed"]) == 1
    assert ckpt2.remainder_units == 0
    assert ckpt2.hole_fraction == 0.0
    assert r2["cum_kl"] < 0.01 and r2["cum_tail_kl"] < 0.05

    # Verify final hybrid run matches original logits closely and program lints cleanly!
    comp = peel.compact_checkpoint(ckpt2, x[32:])
    assert comp["lint_errors"] == []
    assert comp["fidelity"]["cum_kl"] < 0.01 and comp["fidelity"]["cum_tail_kl"] < 0.05


def test_peel_from_prompt_on_heterogeneous_routed_listing(tmp_path):
    """`peel_from_prompt` runs cleanly on a heterogeneous block-routed model and persists checkpoint."""
    from test_lm_decompile import _make_heterogeneous_routed_listing

    lst = _make_heterogeneous_routed_listing(seed=29)
    x = torch.randint(0, 32, (12, 12), generator=torch.Generator().manual_seed(31))
    ckpt = peel.DecompileCheckpoint(lst)
    rec = peel.peel_from_prompt(ckpt, x[0], x, cfg=peel.PeelConfig(max_commits_per_step=2))
    assert "cum_kl" in rec and "cum_tail_kl" in rec and "cum_agree" not in rec
    sdir = ckpt.save(tmp_path / "routed_ckpt", write_etaoin=False)
    ckpt_re = peel.DecompileCheckpoint.load(sdir, orig=lst)
    assert ckpt_re.round_idx == ckpt.round_idx


def test_peel_bans_dense_embed_bridges_on_large_vocab():
    """Large-vocab Tier-2 candidate enumeration must never emit bare `in` / dense `embed(d)` bridges."""
    d, V, n = 16, 128, 6
    rng = np.random.default_rng(7)
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=rng.normal(0, 0.2, (2, 3, d)).astype(np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=rng.normal(0, 0.5, (V, d)).astype(np.float32),
        pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly], reads=rng.normal(0, 0.5, (V, d)).astype(np.float32),
    )
    ckpt = peel.DecompileCheckpoint(lst)
    x = torch.randint(0, V, (16, n), generator=torch.Generator().manual_seed(3))
    ev = shrdlu.eval_program(ckpt.build_program(simplify=False, seq_len=n), x)
    assert ev.env["in"].kind == "int"
    hs = peel.Hotspot(layer=0, sublayer="mlp", units=["L0 MLP 0"], relp_score=1.0, parents=["in"], bank_dof=48)
    delta_tr = rng.normal(0, 1.0, (8, n, d))
    cands = peel._enumerate_bounded_candidates(ckpt, hs, ev.env, x[:8].numpy(), delta_tr, max_discrete_table=64)
    # Bare `"in"` must NOT be enumerated when V > max_discrete_table!
    assert all(ex != "in" for ex, _ in cands)


def test_peel_load_without_orig_does_not_alias_remainder(tmp_path):
    """Reloading a checkpoint without `orig=` must keep `orig` independent from `remainder`."""
    prog = shrdlu.parse_program("""
    (btga (n 4) (in 4) (out 2) (readout last)
      (if (= in 0) 1 0))
    """)
    lst = compile_program(prog)
    ckpt = peel.DecompileCheckpoint(lst)
    sdir = ckpt.save(tmp_path / "ckpt_no_orig")
    loaded = peel.DecompileCheckpoint.load(sdir)
    assert loaded.orig is not loaded.remainder
    peel._zero_units_inplace(loaded.remainder, ["L0 MLP 0"])
    if lst.layers[0].mlp.shape[0] > 0:
        assert not np.all(loaded.orig.layers[0].mlp[0, 2] == 0.0) or np.all(lst.layers[0].mlp[0, 2] == 0.0)


def test_shrdlu_opt_v4_fold_dedup_prune_preserves_holes_and_semantics():
    """v4 `simplify_shrdlu` folds exact identities, deduplicates pure bindings, prunes dead ones,
    and keeps live stateful/hole-referenced bindings intact with bit-identical semantics."""
    vocab_map = {" you": 0, " people": 1, " was": 2, " is": 3, ".": 4, " of": 5, " course": 6}
    enc = lambda s: [vocab_map[s]] if s in vocab_map else []
    src = """
    (hybrid (n 4) (tokenizer "mock/demo") (readout all)
      (define ctx-dot (scan~ 0.5 (if (= in ".") 1.0 0.0)))
      (define shared-rep (in? in (vec " of" " you")))
      (define shared-dup (in? in (vec " of" " you")))
      (define blind-dot (= in "."))
      (define dead-rule (in? in (vec " you" " people")))
      (define trivial-fold (prev (if #t shared-rep dead-rule) 0 0))
      (-> (vote trivial-fold (vec " course") (* 1 0.5))
          (+ (vote shared-dup (vec " was") (- 0.2 0)))
          (+ (vote (> ctx-dot 0.5) (vec " of") 0.3))
          (+ (? (from blind-dot shared-rep) (type (vec out))))))
    """
    prog = shrdlu.parse_program(src)
    simp = shrdlu_opt.simplify_shrdlu(prog, prune_dead=True, dedup_bindings=True, fold_constants=True)
    txt = shrdlu_opt.prettify_shrdlu(simp)
    # Dead binding and duplicate are removed; live stateful & hole-referenced bindings remain
    assert "dead-rule" not in txt
    assert "shared-dup" not in txt
    assert "(define ctx-dot" in txt
    assert "(define shared-rep" in txt
    assert "(define blind-dot" in txt
    assert shrdlu_opt.lint_shrdlu(simp, vocab_size=7) == []
    # Semantics are bit-for-bit identical!
    x = torch.tensor([[0, 1, 4, 5]])
    ev_raw = shrdlu.eval_program(prog, x, encode_token=enc, vocab_size=7)
    ev_simp = shrdlu.eval_program(simp, x, encode_token=enc, vocab_size=7)
    assert torch.allclose(ev_raw.value.data, ev_simp.value.data, atol=1e-12)


def test_peel_prune_dead_remainder_mean_ablate_gate_and_bottom_up_loop():
    """Verify exact `prune_dead_remainder`, Tier-1 per-unit mean-ablation rejection of bogus triggers,
    and bottom-up `peel_loop` end-to-end."""
    # 1. `prune_dead_remainder` cascades zeroed OV writes -> dead head Q/K/B/gamma/controls with 0 logit drift
    src = "(hybrid (n 6) (in 4) (out 4) (readout all) (prev in 1 0))"
    lst = compile_program(src)
    x = torch.randint(0, 4, (32, 6), generator=torch.Generator().manual_seed(61))
    rem = lst.copy()
    rem.layers[0].ov[0, :, 2, :] = 0.0  # kill all OV writes in head 0
    lg_before = asm.interpret(rem, x).logits
    info = peel.prune_dead_remainder(rem)
    lg_after = asm.interpret(rem, x).logits
    assert info["dead_heads"] >= 1
    assert not rem.layers[0].q[0].any() and not rem.layers[0].k[0].any()
    assert float((lg_before - lg_after).abs().max().item()) == 0.0

    # Partially-peeled bGDN head must ALSO have 0 logit drift (v/v_conv stay intact for RMSNorm!)
    rem_part = lst.copy()
    rem_part.layers[0].ov[0, 0, 2, :] = 0.0
    lg_p0 = asm.interpret(rem_part, x).logits
    peel.prune_dead_remainder(rem_part)
    lg_p1 = asm.interpret(rem_part, x).logits
    assert float((lg_p0 - lg_p1).abs().max().item()) == 0.0

    # 2. Per-unit mean-ablation gate rejects a bogus/uncorrelated trigger on a real causal unit!
    prog_if = shrdlu.parse_program("(btga (n 4) (in 4) (out 2) (readout all) (if (= in 0) 1 0))")
    lst_if = compile_program(prog_if)
    x_if = torch.randint(0, 4, (64, 4), generator=torch.Generator().manual_seed(67))
    ckpt = peel.DecompileCheckpoint(lst_if)
    x_va = x_if[32:]
    orig_lg = asm.interpret(lst_if, x_va).logits
    hyb_run = ckpt.run_hybrid(x_if, logits_only=False)
    active_u = [u for u in unit_graph.active_units(lst_if) if "MLP" in u or "OV" in u]
    if active_u:
        u0 = active_u[0]
        sl, ssub = peel._unit_site(u0)
        delta_s = peel._bank_delta_from_run(ckpt.remainder, hyb_run, [u0], sl, ssub)
        # Bogus trigger `(= in 3)` (orthogonal to actual `(= in 0)` unit!)
        bogus_ex = ["=", "in", 3]
        f_bogus = (x_if.numpy() == 3).astype(np.float64)[..., None]
        W_b, b_b = peel._fit_bridge(f_bogus[:32].reshape(-1, 1), delta_s[:32].reshape(-1, lst_if.d))
        mu_tr = delta_s[:32].reshape(-1, lst_if.d).mean(axis=0)
        mean_inj = {(sl, ssub): torch.as_tensor(np.broadcast_to(mu_tr.reshape(1, 1, lst_if.d), delta_s[32:].shape).copy(), dtype=torch.float32)}
        cand_bogus = peel.PeeledCircuit(
            name="bogus", kind="mlp-rule", expr=bogus_ex, def_head="define",
            units=[u0], bridges=[peel.SiteBridge(layer=sl, sublayer=ssub, feat_kind="scalar", domain=2, W=W_b, b=b_b)],
            bank_dof=10, expr_dof=2, round_added=1, source="mechanistic",
        )
        ok_b, _, _, reason_b = peel._commit_circuit_if_cum_ok(
            ckpt, cand_bogus, x_va, orig_lg, peel.PeelConfig(max_cum_kl=10.0, max_cum_tail_kl=100.0, max_step_kl_inc=10.0),
            cand_feats_val=f_bogus[32:], hyb_logits_val=hyb_run.logits[32:],
            mean_inject=mean_inj, active_mask_val=torch.as_tensor(f_bogus[32:, :, 0] > 0.5),
            device=torch.device("cpu"), dtype=torch.float32, cur_cum_kl=0.0,
        )
        assert not ok_b and reason_b == "mean_ablate"

    # 3. Bottom-up `peel_loop` runs cleanly end-to-end and returns structured sweep + dead-prune telemetry
    ckpt_loop = peel.DecompileCheckpoint(lst)
    loop_res = peel.peel_loop(ckpt_loop, x, layers_per_band=1, max_outer_rounds=2)
    assert "final" in loop_res and "sweeps" in loop_res and "pruned_dead_total" in loop_res
    assert loop_res["final"]["cum_kl"] <= 0.05 and loop_res["final"]["cum_tail_kl"] <= 0.25


def test_peel_score_exprs_bound_to_committed_circuits_and_roundtrip(tmp_path):
    """v4 `score_exprs` live on each committed `PeeledCircuit`, round-trip through save/load, and
    render cleanly into pure v4 `(-> (vote ...) (+ (? ...)))` programs."""
    lst = compile_program("(hybrid (n 6) (in 4) (out 4) (readout all) (prev in 1 0))")
    vote_expr = ["vote", "rule-a", ["vec", 1], 1.5]
    c1 = peel.PeeledCircuit(
        name="rule-a", kind="mlp-rule", expr=["=", "in", 0], def_head="define",
        units=["L0 OV 0.0"], bridges=[], bank_dof=16, expr_dof=2, round_added=1, source="mechanistic",
        score_exprs=[vote_expr],
    )
    ckpt = peel.DecompileCheckpoint(lst, circuits=[c1])
    prog = ckpt.build_program(simplify=True)
    assert shrdlu.check_program(prog) == []
    assert shrdlu_opt.lint_shrdlu(prog) == []
    txt = ckpt.format_program(simplify=True)
    assert "(define rule-a (= in 0))" in txt
    assert "(vote rule-a (vec 1) 1.5)" in txt
    assert "define-rep" not in txt and "(combine" not in txt

    sdir = ckpt.save(tmp_path / "bound_rules_ckpt")
    loaded = peel.DecompileCheckpoint.load(sdir, orig=lst)
    assert len(loaded.circuits) == 1
    assert loaded.circuits[0].score_exprs == [vote_expr]
    assert loaded.circuits[0].combine_rules == [vote_expr]
    assert "(vote rule-a (vec 1) 1.5)" in loaded.format_program(simplify=True)


def test_probes_and_peel_with_probes_and_seed_streams():
    """Verify multi-domain `probes.make_probe_batches` (6 domains including `syntax`),
    `_build_ckpt_seed_streams_and_inject`, and `peel_with_probes` guard-batch verification end-to-end."""
    from tga_algzoo.analysis import probes

    # Byte-level mock encoder (vocab 16)
    enc = lambda s: [b % 16 for b in s.encode("utf-8")]
    batches = probes.make_probe_batches(enc, seq_len=12)
    assert set(batches.keys()) == {"code", "math", "structured", "induction", "multilingual", "syntax"}
    for dom, t in batches.items():
        assert t.ndim == 2 and t.shape[1] == 12 and t.shape[0] >= 12 and t.shape[0] % 2 == 0

    lst = compile_program("(hybrid (n 12) (in 16) (out 16) (readout all) (prev in 1 0))")
    x_gen = torch.randint(0, 16, (16, 12), generator=torch.Generator().manual_seed(83))
    ckpt = peel.DecompileCheckpoint(lst)
    out = peel.peel_with_probes(
        ckpt, x_gen, {"code": batches["code"][:8], "math": batches["math"][:8]},
        layers_per_band=1, max_general_guard=4,
    )
    assert "final_general" in out and "domains" in out
    assert "cum_agree" not in out["final_general"]
    assert out["final_general"]["cum_kl"] <= 0.05 and out["final_general"]["cum_tail_kl"] <= 0.25
    guard_fid = ckpt.eval_cumulative_fidelity(x_gen[8:12])
    assert guard_fid["cum_kl"] <= 0.05 and guard_fid["cum_tail_kl"] <= 0.25


def test_peel_post_draft_r_refine_and_progressive_budget(tmp_path):
    """Verify post-draft `r-refine` commit, pure v4 two-stage `(define draft ...)` + `(define top (argmax draft))`,
    save/load round-trip, `run_hybrid` exactness (both logits and `return_hidden=True`), and progressive depth budget."""
    d, V, n = 8, 6, 6
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    pos = np.zeros((n, d), dtype=np.float32)

    def _empty_btga() -> asm.Layer:
        return asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )

    # Layer 0: passthrough; Layer 1 MLP 0: when draft top-1 == 1, suppresses class 1 and boosts class 2!
    l0 = _empty_btga()
    l1 = _empty_btga()
    l1.mlp[0, 0, 1] = 4.0
    l1.mlp[0, 1, 1] = 4.0
    l1.mlp[0, 2, 1] = -0.8
    l1.mlp[0, 2, 2] = 1.6
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 2.0

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=pos, layers=[l0, l1], reads=reads,
    )
    x = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(131))
    vs = 32
    x_va = x[vs:]

    ckpt = peel.DecompileCheckpoint(lst)
    dev = torch.device("cpu")
    dt = torch.float32
    prep = interp.prepare_listing(ckpt.remainder, device=dev, dtype=dt, logits_only=False)
    hyb_run = ckpt.run_hybrid(x, device=dev, dtype=dt, logits_only=False, prepared_rem=prep)
    orig_lg_va = hyb_run.logits[vs:].clone()

    # Fit exact post-draft output-space bridge from `nr_with - nr_draft` using `R_mlp[1]`!
    rsl = lens.fit_rs_lenses(lst, x[:vs], device=dev, dtype=dt)
    r_out = hyb_run.resid["output"].float()
    delta_l1 = peel._bank_delta_from_run_tensor(ckpt.remainder, hyb_run, ["L1 MLP 0"], 1, "mlp", prep=prep)
    R_l1 = torch.as_tensor(rsl.R_mlp[1], dtype=torch.float32, device=dev)
    nr_with = torch.nn.functional.rms_norm(r_out, (d,), None, asm.EPS)
    nr_draft = torch.nn.functional.rms_norm(r_out - delta_l1 @ R_l1.T, (d,), None, asm.EPS)
    delta_hid = (nr_with - nr_draft).numpy().astype(np.float64)
    draft_top1 = peel._draft_top1_from_hidden(nr_draft, prep.reads)
    feats = peel._isin_tensor(draft_top1, [1]).float().numpy().astype(np.float64)
    W_p, b_p = peel._fit_bridge(feats[:vs].reshape(-1, 1), delta_hid[:vs].reshape(-1, d))
    mu_p = delta_hid[:vs].reshape(-1, d).mean(axis=0).astype(np.float32)

    # Pure v4 post-draft refine rule using `(define top (argmax draft))`
    v4_refine = ["vote", ["=", "top", 1], ["vec", 2], 1.5]
    cand_pd = peel.PeeledCircuit(
        name="refine-1-2", kind="r-refine", expr=v4_refine, def_head="define",
        units=["L1 MLP 0"],
        bridges=[peel.SiteBridge(layer=1, sublayer="output", feat_kind="scalar", domain=2, W=W_p, b=b_p)],
        bank_dof=24, expr_dof=shrdlu.expr_dof(v4_refine), round_added=1, source="mechanistic",
        score_exprs=[v4_refine], draft_trig=[1],
    )
    mean_pd = [(
        [],
        peel.SiteBridge(layer=1, sublayer="output", feat_kind="scalar", domain=2, W=np.zeros((1, d), dtype=np.float32), b=mu_p),
    )]
    ok, cum_kl, cum_tkl, reason = peel._commit_circuit_if_cum_ok(
        ckpt, cand_pd, x_va, orig_lg_va,
        peel.PeelConfig(max_cum_kl=0.05, max_cum_tail_kl=0.10, device="cpu", dtype=dt),
        prepared_rem=prep, hyb_logits_val=orig_lg_va,
        mean_post_draft=mean_pd,
        active_mask_val=torch.as_tensor(feats[vs:, :, 0] > 0.5),
        device=dev, dtype=dt, cur_cum_kl=0.0,
    )
    assert ok and reason == "ok", f"r-refine commit failed: reason={reason}, kl={cum_kl}"
    assert cum_kl < 1e-4 and cum_tkl < 1e-3
    assert ckpt.remainder_units == 0

    # Verify `run_hybrid` exactness in both logits and `return_hidden=True` modes!
    lg_hyb = ckpt.run_hybrid(x_va, device=dev, dtype=dt, logits_only=True, return_hidden=False).logits
    hid_hyb = ckpt.run_hybrid(x_va, device=dev, dtype=dt, logits_only=True, return_hidden=True).logits
    assert torch.allclose(lg_hyb, hid_hyb @ prep.reads.T, atol=1e-5)
    assert torch.allclose(lg_hyb, orig_lg_va, atol=1e-3)

    # Verify two-stage v4 `(define draft ...)` + `(define top (argmax draft))` program builds, simplifies, lints, and evaluates!
    prog = ckpt.build_program(simplify=True)
    assert shrdlu.check_program(prog) == []
    assert shrdlu_opt.lint_shrdlu(prog) == []
    txt = ckpt.format_program(simplify=True)
    assert "(define draft" in txt
    assert "(define top (argmax draft))" in txt
    assert "(vote (= top 1) (vec 2) 1.5)" in txt
    assert "(combine" not in txt and "define-rep" not in txt
    ev_p = shrdlu.eval_program(prog, x_va[:4])
    assert ev_p.value.data.shape == (4, n, V)

    # Verify save/load round-trip preserves `draft_trig`, `score_exprs`, and hybrid logits bit-for-bit
    sdir = ckpt.save(tmp_path / "r_refine_ckpt", write_etaoin=True, split_modules=True)
    loaded = peel.DecompileCheckpoint.load(sdir, orig=lst)
    assert len(loaded.circuits) == 1
    assert loaded.circuits[0].kind == "r-refine"
    assert loaded.circuits[0].draft_trig == [1]
    assert loaded.circuits[0].score_exprs == [v4_refine]
    lg_re = loaded.run_hybrid(x_va, device=dev, dtype=dt, logits_only=True).logits
    assert torch.allclose(lg_re, lg_hyb, atol=1e-5)

    # Verify backward-compatibility with legacy checkpoint.json lacking `draft_trig` / using `combine_rules`
    manifest_p = sdir / "checkpoint.json"
    man = json.loads(manifest_p.read_text())
    man["circuits"][0].pop("draft_trig", None)
    man["circuits"][0]["combine_rules"] = man["circuits"][0].pop("score_exprs")
    manifest_p.write_text(json.dumps(man))
    legacy_re = peel.DecompileCheckpoint.load(sdir, orig=lst)
    assert legacy_re.circuits[0].draft_trig == []
    assert legacy_re.circuits[0].score_exprs == [v4_refine]

    # Mechanism 5B: Progressive depth budget scaling schedule
    base_cfg = peel.PeelConfig(max_cum_kl=0.10, max_cum_tail_kl=0.75, progressive_budget=True, progressive_budget_floor=0.55)
    c0 = peel._band_peel_cfg(base_cfg, 0, 16)
    c7 = peel._band_peel_cfg(base_cfg, 7, 16)
    c15 = peel._band_peel_cfg(base_cfg, 15, 16)
    assert abs(c0.max_cum_kl - 0.10 * (0.55 + 0.45 * (1 / 16))) < 1e-9
    assert abs(c7.max_cum_kl - 0.10 * (0.55 + 0.45 * (8 / 16))) < 1e-9
    assert abs(c15.max_cum_kl - 0.10) < 1e-9
    assert c0.max_cum_tail_kl < c7.max_cum_tail_kl < c15.max_cum_tail_kl == 0.75
    assert peel._band_peel_cfg(base_cfg, 0, 2).max_cum_kl == 0.10
    off_cfg = peel.PeelConfig(max_cum_kl=0.10, max_cum_tail_kl=0.75, progressive_budget=False)
    assert peel._band_peel_cfg(off_cfg, 0, 16).max_cum_kl == 0.10

    # End-to-end progressive budget recording inside 4-layer `peel_loop` on CPU
    l4 = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=pos, layers=[_empty_btga(), _empty_btga(), _empty_btga(), l1], reads=reads,
    )
    ckpt4 = peel.DecompileCheckpoint(l4)
    res4 = peel.peel_loop(
        ckpt4, x[:16], layers_per_band=1, max_outer_rounds=1,
        cfg=peel.PeelConfig(
            max_cum_kl=0.10, max_cum_tail_kl=0.40, progressive_budget=True, progressive_budget_floor=0.55,
            simplify_first=False, use_search=False, device="cpu", dtype=dt,
        ),
        device="cpu", dtype=dt,
    )
    b_recs = res4["sweeps"][0]["bands"]
    assert len(b_recs) == 4
    b_kls = [r["band_max_cum_kl"] for r in b_recs]
    assert b_kls[0] < b_kls[1] < b_kls[2] < b_kls[3] == 0.10


def test_peel_polysemantic_cond_and_rare_tail_stratified():
    """Verify `(cond (p1 1) (p2 2) (else 0))` multi-branch commit, gated continuous `(if pred cont 0)`
    feature bridging, partial-branch mean-ablation relaxation, and `peel_loop(..., x_stream=..., peel_rare_tail=True)`."""
    dev = torch.device("cpu")
    dt = torch.float32

    # 1. Polysemantic `(cond (p1 1) (p2 2) (else 0))` multi-branch commit (2 orthogonal writes require 1-hot!)
    d, V, n = 8, 6, 6
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    pos = np.zeros((n, d), dtype=np.float32)
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    # Branch 1 (in==1) writes dim 6; Branch 2 (in==2) writes orthogonal dim 7
    ly.mlp[0, 0, 1] = 4.0
    ly.mlp[0, 1, 1] = 4.0
    ly.mlp[0, 2, 6] = 2.0
    ly.mlp[1, 0, 2] = 4.0
    ly.mlp[1, 1, 2] = 4.0
    ly.mlp[1, 2, 7] = 2.0
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 1.5
    reads[3, 6] = 4.0
    reads[4, 7] = 4.0
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=pos, layers=[ly], reads=reads,
    )
    x = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(149))
    vs = 32
    cond_expr = ["cond", [["=", "in", 1], 1], [["=", "in", 2], 2], ["else", 0]]
    prog_cond = shrdlu.Program(
        arch="btga", n=n, vocab=V, out=V, readout="all", bidirectional=True, ape=False,
        body=[["define", "poly-12", cond_expr], 0],
    )
    assert shrdlu.check_program(prog_cond) == []
    ev_c = shrdlu.eval_program(prog_cond, x)
    assert ev_c.env["poly-12"].kind == "int"
    feats_c, fk_c, fd_c = peel._stream_to_features(ev_c.env["poly-12"], lst, expr=cond_expr)
    assert fk_c == "onehot" and fd_c == 3 and feats_c.shape == (64, n, 3)

    # Also verify `swiglu-gated` `(if pred cont 0.0)` produces a clean 1D scalar continuous feature in v4
    gated_expr = ["if", ["=", "in", 1], ["scan~", 0.5, ["if", ["=", "in", 0], 1.0, 0.0]], 0.0]
    prog_g = shrdlu.Program(
        arch="hybrid", n=n, vocab=V, out=V, readout="all", bidirectional=False, ape=False,
        body=[["define", "gate-c", gated_expr], 0],
    )
    assert shrdlu.check_program(prog_g) == []
    ev_g = shrdlu.eval_program(prog_g, x)
    feats_g, fk_g, _ = peel._stream_to_features(ev_g.env["gate-c"], lst, expr=gated_expr)
    assert fk_g == "scalar" and feats_g.shape == (64, n, 1)

    ckpt_p = peel.DecompileCheckpoint(lst)
    prep_p = interp.prepare_listing(ckpt_p.remainder, device=dev, dtype=dt, logits_only=False)
    hyb_p = ckpt_p.run_hybrid(x, device=dev, dtype=dt, logits_only=False, prepared_rem=prep_p)
    delta_p = peel._bank_delta_from_run(ckpt_p.remainder, hyb_p, ["L0 MLP 0", "L0 MLP 1"], 0, "mlp", prep=prep_p)
    W_c, b_c = peel._fit_bridge(feats_c[:vs].reshape(-1, 3), delta_p[:vs].reshape(-1, d))
    mu_c = delta_p[:vs].reshape(-1, d).mean(axis=0).astype(np.float32)
    cand_c = peel.PeeledCircuit(
        name="poly-12", kind="poly-branch", expr=cond_expr, def_head="define",
        units=["L0 MLP 0", "L0 MLP 1"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="onehot", domain=3, W=W_c, b=b_c)],
        bank_dof=48, expr_dof=shrdlu.expr_dof(cond_expr), round_added=1, source="mechanistic",
    )
    ok_c, kl_c, tkl_c, reason_c = peel._commit_circuit_if_cum_ok(
        ckpt_p, cand_c, x[vs:], hyb_p.logits[vs:],
        peel.PeelConfig(max_cum_kl=0.05, max_cum_tail_kl=0.10, device="cpu", dtype=dt),
        prepared_rem=prep_p, cand_feats_val=feats_c[vs:], hyb_logits_val=hyb_p.logits[vs:],
        mean_inject={(0, "mlp"): torch.as_tensor(mu_c.reshape(1, 1, d), device=dev, dtype=dt)},
        active_mask_val=torch.as_tensor((x[vs:] == 1) | (x[vs:] == 2)),
        device=dev, dtype=dt, cur_cum_kl=0.0,
    )
    assert ok_c and reason_c == "ok" and kl_c < 1e-4 and tkl_c < 1e-3
    assert ckpt_p.remainder_units == 0
    lg_hyb_c = ckpt_p.run_hybrid(x[vs:], device=dev, dtype=dt, logits_only=True).logits
    assert torch.allclose(lg_hyb_c, hyb_p.logits[vs:], atol=2e-3)

    # 2. Stratified rare-tail peeling via `peel_loop(..., x_stream=..., peel_rare_tail=True)` (decoupled from band width!)
    d_h, V_h, n_h = 16, 16, 8
    embed_h = np.eye(V_h, d_h, dtype=np.float32)
    pos_h = np.zeros((n_h, d_h), dtype=np.float32)
    l0_h = asm.Layer(
        mixer="bgdn",
        q=np.zeros((1, 2, d_h), dtype=np.float32),
        k=np.zeros((1, 2, d_h), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d_h), dtype=np.float32),
        mlp=np.zeros((2, 3, d_h), dtype=np.float32),
        a_read=np.zeros((1, d_h), dtype=np.float32),
        b_read=np.zeros((1, d_h), dtype=np.float32),
        A_log=np.zeros((1,), dtype=np.float32),
        dt_bias=np.zeros((1,), dtype=np.float32),
        q_conv=np.zeros((1, 2, 2), dtype=np.float32),
        k_conv=np.zeros((1, 2, 2), dtype=np.float32),
        v_conv=np.zeros((1, 2, 2), dtype=np.float32),
    )
    l0_h.mlp[0, 0, 15] = 4.0
    l0_h.mlp[0, 1, 15] = 4.0
    l0_h.mlp[0, 2, 14] = 3.0
    l0_h.mlp[0, 0, 0] = -0.5
    l0_h.mlp[0, 1, 0] = -0.5
    l1_h = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d_h), dtype=np.float32),
        k=np.zeros((1, 2, d_h), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d_h), dtype=np.float32),
        mlp=np.zeros((2, 3, d_h), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    reads_h = np.eye(V_h, d_h, dtype=np.float32) * 2.0
    lst_h = asm.Listing(
        arch="hybrid", n=n_h, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d_h, vocab=V_h, out=V_h, conv_size=2,
        embed=embed_h, pos=pos_h, layers=[l0_h, l1_h], reads=reads_h,
    )
    g_h = torch.Generator().manual_seed(157)
    x_gen = torch.randint(0, 15, (16, n_h), generator=g_h)
    x_stream = torch.randint(0, 15, (96, n_h), generator=g_h)
    for d_i in range(6):
        x_stream[d_i * 10, (d_i % (n_h - 1)) + 1] = 15

    ckpt_h = peel.DecompileCheckpoint(lst_h)
    loop_h = peel.peel_loop(
        ckpt_h, x_gen, layers_per_band=2, max_outer_rounds=1, x_stream=x_stream,
        cfg=peel.PeelConfig(
            peel_rare_tail=True, rare_max_fire_rate=0.02, rare_max_batches=2,
            simplify_first=False, max_cum_kl=0.05, max_cum_tail_kl=0.20,
            device="cpu", dtype=dt,
        ),
        device="cpu", dtype=dt,
    )
    b_recs_h = loop_h["sweeps"][0]["bands"]
    rare_recs = [r for r in b_recs_h if "rare_tail_batch" in r]
    assert len(rare_recs) >= 1
    assert any("L0 MLP 0" in r.get("rare_target_units", []) for r in rare_recs)
    assert loop_h["final"]["cum_kl"] <= 0.05 and loop_h["final"]["cum_tail_kl"] <= 0.20


def test_peel_zero_logit_alloc_when_large_vocab(monkeypatch):
    """When `out >= 4096`, `peel_step` and `eval_cumulative_fidelity` must NEVER allocate `[B, T, V]` logits."""
    d, V, n = 8, 4096, 6
    rng = np.random.default_rng(203)
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    # Single clean MLP circuit firing on token 1
    embed = rng.normal(0, 0.1, (V, d)).astype(np.float32)
    embed[1] = np.array([0.0, 2.0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    ly.mlp[0, 0, 1] = 3.0
    ly.mlp[0, 1, 1] = 3.0
    ly.mlp[0, 2, 6] = 1.5
    reads = rng.normal(0, 0.2, (V, d)).astype(np.float32)

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly], reads=reads,
    )
    x = torch.randint(0, 32, (16, n), generator=torch.Generator().manual_seed(211))
    ckpt = peel.DecompileCheckpoint(lst)

    seen_calls: list[tuple[bool, tuple[int, ...]]] = []
    orig_interpret = interp.interpret

    def _spy_interpret(*args, **kwargs):
        rh = bool(kwargs.get("return_hidden", False))
        out = orig_interpret(*args, **kwargs)
        seen_calls.append((rh, tuple(out.logits.shape)))
        assert rh, "Expected `return_hidden=True` for out >= 4096!"
        assert out.logits.shape[-1] == d, f"Unexpected materialized [B, T, V] logits: {out.logits.shape}"
        return out

    monkeypatch.setattr(interp, "interpret", _spy_interpret)

    rec = peel.peel_step(
        ckpt, x,
        cfg=peel.PeelConfig(
            use_mechanistic=False, use_search=True, simplify_first=False,
            max_commits_per_step=1, max_cum_kl=0.10, max_cum_tail_kl=0.50,
            device="cpu", dtype=torch.float32,
        ),
        device="cpu", dtype=torch.float32,
    )
    fid = ckpt.eval_cumulative_fidelity(x[8:], device="cpu", dtype=torch.float32)
    assert len(seen_calls) > 0
    assert all(rh and shape[-1] == d for rh, shape in seen_calls)
    assert np.isfinite(rec["cum_kl"]) and np.isfinite(fid["cum_kl"])


def test_peel_threads_inject_resid_and_router_peeling_on_block_attnres(monkeypatch):
    """`peel_loop` threads live `inject_resid` into `unit_graph.trace_listing`, `lens.fit_rs_lenses`,
    and `simplify.simplify` on a Block AttnRes model, and router peeling/pruning preserves 0-ULP semantics."""
    from test_lm_decompile import _make_heterogeneous_routed_listing

    lst = _make_heterogeneous_routed_listing(seed=307)
    d = lst.d
    x = torch.randint(0, lst.vocab, (12, 8), generator=torch.Generator().manual_seed(311))

    # 1. Verify router unit parsing, zeroing, and dead-sublayer router pruning at 0 ULP
    rem = lst.copy()
    assert peel._parse_router_unit("L0 attn_router") == (0, "attn_router")
    assert peel._parse_router_unit("L1 mlp_router") == (1, "mlp_router")
    assert peel._parse_router_unit("readout_router") == (None, "readout_router")
    # Kill all MLP writes in layer 0 -> dead sublayer router should be pruned cleanly with 0 logit drift
    rem.layers[0].mlp[:, 2, :] = 0.0
    lg_before = asm.interpret(rem, x).logits
    info = peel.prune_dead_remainder(rem)
    lg_after = asm.interpret(rem, x).logits
    assert "dead_routers" in info
    assert float((lg_before - lg_after).abs().max().item()) == 0.0
    # Direct zeroing of a router unit clears `router_q` cleanly
    rem2 = lst.copy()
    peel._zero_units_inplace(rem2, ["L0 attn_router", "readout_router"])
    if rem2.layers[0].attn_router is not None:
        assert not rem2.layers[0].attn_router[0].any()
    if rem2.readout_router is not None:
        assert not rem2.readout_router[0].any()

    # 2. Pre-seed 1 committed circuit with a live bridge at (0, "mlp") so `base_inject` is non-empty,
    #    then spy on `unit_graph.trace_listing`, `lens.fit_rs_lenses`, and `simplify.simplify`.
    W_seed = np.zeros((1, d), dtype=np.float32)
    W_seed[0, 0] = 0.05
    b_seed = np.zeros((d,), dtype=np.float32)
    c_seed = peel.PeeledCircuit(
        name="seed-tok0", kind="mlp-rule", expr=["=", "in", 0], def_head="define",
        units=[],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=W_seed, b=b_seed)],
        bank_dof=16, expr_dof=2, round_added=0, source="mechanistic",
    )
    ckpt = peel.DecompileCheckpoint(lst, circuits=[c_seed])

    ug_injects: list[dict | None] = []
    lens_injects: list[dict | None] = []
    simp_injects: list[dict | None] = []

    orig_trace = unit_graph.trace_listing
    orig_fit_rs = lens.fit_rs_lenses
    orig_simplify = simplify.simplify

    def _spy_trace(*args, **kwargs):
        ug_injects.append(kwargs.get("inject_resid"))
        return orig_trace(*args, **kwargs)

    def _spy_fit_rs(*args, **kwargs):
        lens_injects.append(kwargs.get("inject_resid"))
        return orig_fit_rs(*args, **kwargs)

    def _spy_simplify(*args, **kwargs):
        simp_injects.append(kwargs.get("inject_resid"))
        return orig_simplify(*args, **kwargs)

    monkeypatch.setattr(unit_graph, "trace_listing", _spy_trace)
    monkeypatch.setattr(lens, "fit_rs_lenses", _spy_fit_rs)
    monkeypatch.setattr(simplify, "simplify", _spy_simplify)

    peel.peel_loop(
        ckpt, x, layers_per_band=1, max_outer_rounds=1,
        run_simplify_remainder=True,
        cfg=peel.PeelConfig(
            simplify_first=True, simplify_max_rounds=1, use_search=False,
            max_commits_per_step=2, max_cum_kl=0.50, max_cum_tail_kl=2.0,
            device="cpu", dtype=torch.float32,
        ),
        device="cpu", dtype=torch.float32,
    )
    assert any(inj and (0, "mlp") in inj for inj in ug_injects), f"unit_graph missing inject_resid: {ug_injects}"
    assert any(inj and (0, "mlp") in inj for inj in lens_injects), f"lens missing inject_resid: {lens_injects}"
    assert any(inj and (0, "mlp") in inj for inj in simp_injects), f"simplify missing inject_resid: {simp_injects}"


def test_peel_metric_weighted_bridge_and_site_recalibration():
    """Metric-weighted bridge fitting (`_build_site_metric_factors` + `_fit_bridge`) and end-of-band
    joint site recalibration (`_recalibrate_site_bridges`) preserve or strictly improve held-out cumulative KL."""
    d, V, n = 40, 8, 6  # d >= 33 so metric-weighted fitting activates
    rng = np.random.default_rng(401)
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    pos = np.zeros((n, d), dtype=np.float32)

    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    # Two MLP units at (0, "mlp") with correlated triggers (`in in {1, 2}` and `in in {2, 3}`)
    # writing into readout-sensitive dims 8..11 AND irrelevant noise dims 20..39.
    ly.mlp[0, 0, 1] = 4.0
    ly.mlp[0, 0, 2] = 4.0
    ly.mlp[0, 1, 1] = 4.0
    ly.mlp[0, 1, 2] = 4.0
    ly.mlp[0, 2, 8] = 2.5
    ly.mlp[0, 2, 20:30] = rng.normal(0, 0.4, 10).astype(np.float32)

    ly.mlp[1, 0, 2] = 4.0
    ly.mlp[1, 0, 3] = 4.0
    ly.mlp[1, 1, 2] = 4.0
    ly.mlp[1, 1, 3] = 4.0
    ly.mlp[1, 2, 9] = 2.5
    ly.mlp[1, 2, 30:40] = rng.normal(0, 0.4, 10).astype(np.float32)

    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 1.5
    reads[4, 8] = 5.0
    reads[5, 9] = 5.0

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=pos, layers=[ly], reads=reads,
    )
    x = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(409))
    vs = 32
    dev = torch.device("cpu")
    dt = torch.float32

    rsl = lens.fit_rs_lenses(lst, x[:vs], device=dev, dtype=dt)
    metric = peel._build_site_metric_factors(lst, rsl, 0, "mlp")
    assert metric is not None
    lam, Q = metric
    assert lam.shape == (d,) and Q.shape == (d, d) and float(lam.max()) > 1.0

    # 1. Verify metric-weighted `_fit_bridge` matches readout-important coordinates tightly
    run0 = asm.interpret(lst, x, device=dev, dtype=dt, logits_only=False)
    delta0 = peel._bank_delta_from_run(lst, run0, ["L0 MLP 0"], 0, "mlp")
    delta1 = peel._bank_delta_from_run(lst, run0, ["L0 MLP 1"], 0, "mlp")
    f0 = np.isin(x.numpy(), [1, 2]).astype(np.float64)[..., None]
    f1 = np.isin(x.numpy(), [2, 3]).astype(np.float64)[..., None]
    W0_m, b0_m = peel._fit_bridge(f0[:vs].reshape(-1, 1), delta0[:vs].reshape(-1, d), site_metric=metric)
    W1_m, b1_m = peel._fit_bridge(f1[:vs].reshape(-1, 1), delta1[:vs].reshape(-1, d), site_metric=metric)

    # 2. Construct a checkpoint with slightly perturbed bridges for BOTH committed circuits at `(0, "mlp")`,
    #    then run `_recalibrate_site_bridges` and verify held-out cumulative KL strictly improves!
    ckpt = peel.DecompileCheckpoint(lst)
    peel._zero_units_inplace(ckpt.remainder, ["L0 MLP 0", "L0 MLP 1"])
    c0 = peel.PeeledCircuit(
        name="mlp-a", kind="mlp-rule", expr=["in?", "in", ["vec", 1, 2]], def_head="define",
        units=["L0 MLP 0"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=(W0_m * 0.75).astype(np.float32), b=b0_m)],
        bank_dof=40, expr_dof=3, round_added=1, source="mechanistic",
    )
    c1 = peel.PeeledCircuit(
        name="mlp-b", kind="mlp-rule", expr=["in?", "in", ["vec", 2, 3]], def_head="define",
        units=["L0 MLP 1"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=(W1_m * 0.75).astype(np.float32), b=b1_m)],
        bank_dof=40, expr_dof=3, round_added=1, source="mechanistic",
    )
    ckpt.circuits.extend([c0, c1])
    ckpt.invalidate_remainder_units(invalidate_cache=True)

    fid_before = ckpt.eval_cumulative_fidelity(x[vs:], device=dev, dtype=dt)
    kl_before = fid_before["cum_kl"]
    orig_lg_va = run0.logits[vs:].clone()
    orig_lse_va = peel._precompute_lse(orig_lg_va)
    prep_rem = interp.prepare_listing(ckpt.remainder, device=dev, dtype=dt, logits_only=True)
    site_records = {(0, "mlp"): [(c0, f0[:vs], delta0[:vs]), (c1, f1[:vs], delta1[:vs])]}
    n_recal, kl_after_ret, _, _ = peel._recalibrate_site_bridges(
        ckpt, site_records, x[vs:],
        orig_logits_val=orig_lg_va, orig_lse_val=orig_lse_va,
        orig_ent_val=None, orig_expw_val=None,
        cur_kl=kl_before, cur_tail_kl=fid_before["cum_tail_kl"], cur_r2=None,
        pcfg=peel.PeelConfig(device="cpu", dtype=dt),
        pos_mask_val=None,
        prepared_rem=prep_rem,
        site_metrics={(0, "mlp"): metric},
        device=dev, dtype=dt,
    )
    kl_after = ckpt.eval_cumulative_fidelity(x[vs:], device=dev, dtype=dt)["cum_kl"]
    assert n_recal == 1
    assert abs(kl_after - round(kl_after_ret, 5)) < 1e-6
    assert kl_after < kl_before and kl_after < 5e-3


def test_peel_prune_dead_remainder_preserves_base_inject_cache(monkeypatch):
    """`prune_dead_remainder` + `invalidate_remainder_units(invalidate_cache=False)` preserves
    `_base_inject_cache` without re-evaluating `.shrdlu` bindings."""
    lst = compile_program("(hybrid (n 6) (in 4) (out 4) (readout all) (prev in 1 0))")
    d = lst.d
    W0 = np.zeros((1, d), dtype=np.float32)
    W0[0, 0] = 0.25
    c0 = peel.PeeledCircuit(
        name="tok0", kind="mlp-rule", expr=["=", "in", 0], def_head="define",
        units=[],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=W0, b=np.zeros((d,), dtype=np.float32))],
        bank_dof=16, expr_dof=2, round_added=1, source="mechanistic",
    )
    ckpt = peel.DecompileCheckpoint(lst, circuits=[c0])
    x = torch.randint(0, 4, (16, 6), generator=torch.Generator().manual_seed(503))

    eval_calls = 0
    orig_eval = peel._eval_bindings_env

    def _spy_eval(*args, **kwargs):
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(peel, "_eval_bindings_env", _spy_eval)

    # First hybrid run populates `_base_inject_cache`
    ckpt.run_hybrid(x, logits_only=True)
    assert eval_calls == 1
    assert len(ckpt._base_inject_cache) == 1

    # Zero a head's OV writes, run `prune_dead_remainder`, and invalidate remainder ONLY (keeping cache!)
    ckpt.remainder.layers[0].ov[0, :, 2, :] = 0.0
    info = peel.prune_dead_remainder(ckpt.remainder)
    assert info["dead_heads"] >= 1
    ckpt.invalidate_remainder_units(invalidate_cache=False)

    # `_base_inject_cache` must STILL be populated AND hit on the next `run_hybrid(x)` call!
    assert len(ckpt._base_inject_cache) == 1
    ckpt.run_hybrid(x, logits_only=True)
    assert eval_calls == 1, f"Expected cache hit (eval_calls=1), got {eval_calls}"


def test_peel_tok_scalar_and_tok_proj_large_vocab_roundtrip(tmp_path):
    """Low-DOF `tok_scalar` (DOF<=4) and `tok_proj` (deterministic W_v SVD) bridges peel token-valued
    `prev`/`induction`/`vec-ema` circuits on large vocab (`V >= 4096`) and round-trip through save/load."""
    d, V, n = 16, 4096, 8
    rng = np.random.default_rng(601)
    embed = (rng.normal(0, 1.0, (V, d)) / np.sqrt(d)).astype(np.float32)
    reads = (rng.normal(0, 1.0, (V, d)) / np.sqrt(d)).astype(np.float32)
    pos = np.zeros((n, d), dtype=np.float32)

    # Layer 0: simple bTGA layer with OV head 0 having non-zero W_v so `_extract_bank_Wv_basis` works
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 4, d), dtype=np.float32),
        k=np.zeros((1, 4, d), dtype=np.float32),
        B=np.eye(4, dtype=np.float32)[None],
        ov=np.zeros((1, 4, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 4), dtype=np.float32),
    )
    # Orthogonal W_v rows for 4 OV channels
    Q_orth, _ = np.linalg.qr(rng.normal(0, 1.0, (d, 4)))
    for c_i in range(4):
        ly0.ov[0, c_i, 1, :] = Q_orth[:, c_i].astype(np.float32)
        ly0.ov[0, c_i, 2, :] = Q_orth[:, c_i].astype(np.float32) * 0.5

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=4, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=pos, layers=[ly0], reads=reads,
    )
    x = torch.randint(0, V, (32, n), generator=torch.Generator().manual_seed(607))
    dev = torch.device("cpu")
    dt = torch.float32

    # 1. `tok_scalar` bridge on `(prev in 1)` with `is_none` at t=0 (DOF = 2 scalars, zero [d, d] matrix!)
    prev_expr = ["prev", "in", 1, "'none"]
    br_ts = peel.SiteBridge(
        layer=0, sublayer="attn", feat_kind="tok_scalar", domain=V,
        W=np.full((1, d), 0.05, dtype=np.float32),
        b=np.full((d,), -0.02, dtype=np.float32),
        proj=np.array([0.8, -0.4], dtype=np.float32),
    )
    c_ts = peel.PeeledCircuit(
        name="ind-copy", kind="induction", expr=prev_expr, def_head="define",
        units=["L0 OV 0.0", "L0 OV 0.1"], bridges=[br_ts],
        bank_dof=64, expr_dof=shrdlu.expr_dof(prev_expr), round_added=1, source="mechanistic",
    )

    # 2. `tok_proj` bridge using deterministic W_v SVD basis `U_r` on `(prev in 1)` AND `vec-ema`
    U_r = peel._extract_bank_Wv_basis(lst, ["L0 OV 0.2", "L0 OV 0.3"], r_max=2)
    assert U_r is not None and U_r.shape == (d, 2)
    br_tp = peel.SiteBridge(
        layer=0, sublayer="attn", feat_kind="tok_proj", domain=V,
        W=rng.normal(0, 0.2, (3, d)).astype(np.float32),
        b=np.zeros((d,), dtype=np.float32),
        proj=U_r,
    )
    ema_expr = ["ema", 0.7, ["one-hot", "in", V]]
    c_ema = peel.PeeledCircuit(
        name="ema-tok-0", kind="vec-ema", expr=ema_expr, def_head="define",
        units=["L0 OV 0.2", "L0 OV 0.3"], bridges=[br_tp],
        bank_dof=64, expr_dof=shrdlu.expr_dof(ema_expr), round_added=1, source="mechanistic",
    )

    ckpt = peel.DecompileCheckpoint(lst, circuits=[c_ts, c_ema])
    peel._zero_units_inplace(ckpt.remainder, ["L0 OV 0.0", "L0 OV 0.1", "L0 OV 0.2", "L0 OV 0.3"])
    ckpt.invalidate_remainder_units(invalidate_cache=True)

    # `run_hybrid(..., return_hidden=True)` evaluates both `tok_scalar` AND large-vocab `vec-ema` `tok_proj`
    # with ZERO `[B, T, V]` allocation!
    hid_before = ckpt.run_hybrid(x, device=dev, dtype=dt, logits_only=True, return_hidden=True).logits
    assert hid_before.shape == (32, n, d)

    # Verify save() / load() round-trip preserves `br.proj` and hybrid hidden states bit-for-bit!
    sdir = ckpt.save(tmp_path / "tok_bridges_ckpt", write_etaoin=False)
    loaded = peel.DecompileCheckpoint.load(sdir, orig=lst)
    assert len(loaded.circuits) == 2
    assert loaded.circuits[0].bridges[0].feat_kind == "tok_scalar"
    assert loaded.circuits[0].bridges[0].proj is not None
    assert np.allclose(loaded.circuits[0].bridges[0].proj, br_ts.proj)
    assert loaded.circuits[1].bridges[0].feat_kind == "tok_proj"
    assert loaded.circuits[1].bridges[0].proj is not None
    assert np.allclose(loaded.circuits[1].bridges[0].proj, U_r)
    hid_after = loaded.run_hybrid(x, device=dev, dtype=dt, logits_only=True, return_hidden=True).logits
    assert torch.allclose(hid_before, hid_after, atol=1e-6)


def test_peel_max_cum_tail_kl_non_deadlock_and_progressive_baseline():
    """Post-simplify baseline tail KL exceeding `max_cum_tail_kl` must NOT deadlock Tier-1 commits,
    progressive depth budgets, or `_recalibrate_site_bridges`, and recalibration preserves merged W_old."""
    # 1. `_effective_tail_cap` & `_band_peel_cfg` baseline interpolation
    assert peel._effective_tail_cap(0.25, 0.10) == 0.25
    assert abs(peel._effective_tail_cap(0.25, 0.90) - 0.95) < 1e-9

    base_cfg = peel.PeelConfig(max_cum_kl=0.10, max_cum_tail_kl=0.75, progressive_budget=True, progressive_budget_floor=0.55)
    b0 = peel._band_peel_cfg(base_cfg, 0, 8, base_kl=0.04, base_tail_kl=0.40)
    b7 = peel._band_peel_cfg(base_cfg, 7, 8, base_kl=0.04, base_tail_kl=0.40)
    assert b0.max_cum_kl > 0.04 and b0.max_cum_tail_kl > 0.40
    assert abs(b7.max_cum_kl - 0.10) < 1e-9 and abs(b7.max_cum_tail_kl - 0.75) < 1e-9

    # 2. Construct a small model whose `remainder` is slightly perturbed so baseline `cur_tail_kl > max_cum_tail_kl`
    d, V, n = 8, 6, 6
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    ly.mlp[0, 0, 1] = 4.0
    ly.mlp[0, 1, 1] = 4.0
    ly.mlp[0, 2, 6] = 2.0
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 1.5
    reads[3, 6] = 4.0
    orig = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly], reads=reads,
    )
    # Slightly perturb remainder reads on token 5 so baseline tail KL exceeds tight `max_cum_tail_kl=0.05`
    rem = copy.deepcopy(orig)
    rem.reads[5, 5] = 0.2
    x = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(613))
    vs = 32
    dev, dt = torch.device("cpu"), torch.float32
    ckpt = peel.DecompileCheckpoint(orig, remainder=rem)
    fid0 = ckpt.eval_cumulative_fidelity(x[vs:], device=dev, dtype=dt)
    assert fid0["cum_tail_kl"] > 0.05

    hyb_run = ckpt.run_hybrid(x, device=dev, dtype=dt, logits_only=False)
    orig_lg_va = asm.interpret(orig, x[vs:], device=dev, dtype=dt).logits
    delta0 = peel._bank_delta_from_run(ckpt.remainder, hyb_run, ["L0 MLP 0"], 0, "mlp")
    f0 = (x.numpy() == 1).astype(np.float64)[..., None]
    W0, b0_v = peel._fit_bridge(f0[:vs].reshape(-1, 1), delta0[:vs].reshape(-1, d))
    mu0 = delta0[:vs].reshape(-1, d).mean(axis=0).astype(np.float32)
    cand0 = peel.PeeledCircuit(
        name="tok1", kind="mlp-rule", expr=["=", "in", 1], def_head="define",
        units=["L0 MLP 0"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=W0, b=b0_v)],
        bank_dof=24, expr_dof=2, round_added=1, source="mechanistic",
    )
    tight_cfg = peel.PeelConfig(
        max_cum_kl=fid0["cum_kl"] + 0.05, max_cum_tail_kl=0.05, max_step_kl_inc=0.05,
        device="cpu", dtype=dt,
    )
    ok, new_kl, new_tkl, reason = peel._commit_circuit_if_cum_ok(
        ckpt, cand0, x[vs:], orig_lg_va, tight_cfg,
        cand_feats_val=f0[vs:], hyb_logits_val=hyb_run.logits[vs:],
        mean_inject={(0, "mlp"): torch.as_tensor(mu0.reshape(1, 1, d), device=dev, dtype=dt)},
        active_mask_val=torch.as_tensor(x[vs:] == 1),
        device=dev, dtype=dt,
        cur_cum_kl=fid0["cum_kl"], cur_cum_tail_kl=fid0["cum_tail_kl"],
    )
    assert ok and reason == "ok", f"Deadlocked on over-cap baseline tail KL: reason={reason}, tkl={new_tkl}"
    assert abs(new_kl - fid0["cum_kl"]) < 1e-3


def test_peel_diagnostic_batch_filtering_and_cand_lse_reuse_parity(monkeypatch):
    """Diagnostic batch filtering drops failing items in ONE step without blind bisection, and
    `rslens_kl.hidden_lse` / `cand_lse` reuse matches uncached hidden KL to float32 precision."""
    from rslens import kl as rslens_kl

    # 1. `cand_lse` reuse parity on V = 4096
    d_l, V_l, B_l, T_l = 16, 4096, 4, 8
    g = torch.Generator().manual_seed(701)
    h_ref = torch.randn(B_l, T_l, d_l, generator=g)
    h_cand = h_ref + 0.1 * torch.randn(B_l, T_l, d_l, generator=g)
    W_U = torch.randn(V_l, d_l, generator=g) * 0.2
    pm = torch.ones(B_l, T_l, dtype=torch.bool)
    pm[:, 0] = False

    ref_ent, ref_expw = rslens_kl.precompute_hidden_kl_ref_from_hidden(h_ref, W_U)
    lse_c = peel._compute_cand_lse_hidden(h_cand, W_U)
    assert lse_c is not None
    kv_uncached = peel._kl_vec_hidden(ref_ent, ref_expw, h_cand, W_U)
    kv_cached = peel._kl_vec_hidden(ref_ent, ref_expw, h_cand, W_U, cand_lse=lse_c)
    assert torch.allclose(kv_uncached, kv_cached, atol=1e-5)
    st_uncached = peel._kl_tail_hidden(ref_ent, ref_expw, h_cand, W_U, pm)
    st_cached = peel._kl_tail_hidden(ref_ent, ref_expw, h_cand, W_U, pm, cand_lse=lse_c)
    assert abs(st_uncached[0] - st_cached[0]) < 1e-6 and abs(st_uncached[1] - st_cached[1]) < 1e-6

    # 2. Diagnostic batch filtering: batch of [good, bogus] drops bogus in 1 step and commits good!
    d, V, n = 8, 6, 6
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    ly.mlp[0, 0, 1] = 4.0
    ly.mlp[0, 1, 1] = 4.0
    ly.mlp[0, 2, 6] = 2.0
    ly.mlp[1, 0, 2] = 4.0
    ly.mlp[1, 1, 2] = 4.0
    ly.mlp[1, 2, 7] = 2.0
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 1.5
    reads[3, 6] = 4.0
    reads[4, 7] = 4.0
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly], reads=reads,
    )
    x = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(709))
    vs = 32
    dev, dt = torch.device("cpu"), torch.float32
    ckpt = peel.DecompileCheckpoint(lst)
    prep = interp.prepare_listing(ckpt.remainder, device=dev, dtype=dt, logits_only=False)
    hyb_run = ckpt.run_hybrid(x, device=dev, dtype=dt, logits_only=False, prepared_rem=prep)
    orig_lg_va = hyb_run.logits[vs:].clone()
    orig_lse_va = peel._precompute_lse(orig_lg_va)

    d0 = peel._bank_delta_from_run(ckpt.remainder, hyb_run, ["L0 MLP 0"], 0, "mlp", prep=prep)
    d1 = peel._bank_delta_from_run(ckpt.remainder, hyb_run, ["L0 MLP 1"], 0, "mlp", prep=prep)
    f_good = (x.numpy() == 1).astype(np.float64)[..., None]
    pos_grid = np.broadcast_to(np.arange(n)[None, :], (64, n))
    f_bad = (pos_grid == 0).astype(np.float64)[..., None]  # orthogonal/bogus trigger for L0 MLP 1!
    Wg, bg = peel._fit_bridge(f_good[:vs].reshape(-1, 1), d0[:vs].reshape(-1, d))
    Wb, bb = peel._fit_bridge(f_bad[:vs].reshape(-1, 1), d1[:vs].reshape(-1, d))
    mu0 = d0[:vs].reshape(-1, d).mean(axis=0).astype(np.float32)
    mu1 = d1[:vs].reshape(-1, d).mean(axis=0).astype(np.float32)

    it_good = peel._Tier1Candidate(
        cand=peel.PeeledCircuit(
            name="good-1", kind="mlp-rule", expr=["=", "in", 1], def_head="define",
            units=["L0 MLP 0"],
            bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=Wg, b=bg)],
            bank_dof=24, expr_dof=2, round_added=1, source="mechanistic",
        ),
        nm_orig="good-1", feats_all=f_good, feats_val=f_good[vs:],
        mean_inj={(0, "mlp"): torch.as_tensor(mu0.reshape(1, 1, d), device=dev, dtype=dt)},
        active_mask_val=torch.as_tensor(x[vs:] == 1),
        r2_va=0.99, deps=set(),
        unit_active_mask_val=torch.as_tensor(x[vs:] == 1),
    )
    it_bad = peel._Tier1Candidate(
        cand=peel.PeeledCircuit(
            name="bad-pos0", kind="mlp-rule", expr=["=", "pos", 0], def_head="define",
            units=["L0 MLP 1"],
            bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=Wb, b=bb)],
            bank_dof=24, expr_dof=2, round_added=1, source="mechanistic",
        ),
        nm_orig="bad-pos0", feats_all=f_bad, feats_val=f_bad[vs:],
        mean_inj={(0, "mlp"): torch.as_tensor(mu1.reshape(1, 1, d), device=dev, dtype=dt)},
        active_mask_val=torch.as_tensor(pos_grid[vs:] == 0),
        r2_va=0.0, deps=set(),
        unit_active_mask_val=torch.as_tensor(x[vs:] == 2),
    )

    state = peel._CommitBatchState(
        cur_kl=0.0, cur_tail_kl=0.0, last_hyb_ref_kl=0.0, last_commit_fid=None,
        hyb_logits_val_cur=orig_lg_va, hyb_hidden_val_cur=None, hyb_lse_val_cur=orig_lse_va,
        hyb_ent_val_cur=None, hyb_expw_val_cur=None, hyb_ref_stale=False,
        band_dirty_layer=None, used_nms=set(), committed=[],
    )
    fwd_calls = 0
    orig_run_hybrid = ckpt.run_hybrid

    def _spy_run_hybrid(*args, **kwargs):
        nonlocal fwd_calls
        fwd_calls += 1
        return orig_run_hybrid(*args, **kwargs)

    monkeypatch.setattr(ckpt, "run_hybrid", _spy_run_hybrid)
    peel._commit_circuits_batched(
        ckpt, [it_good, it_bad], state, x[vs:], orig_lg_va,
        peel.PeelConfig(max_cum_kl=10.0, max_cum_tail_kl=50.0, max_step_kl_inc=10.0, device="cpu", dtype=dt),
        use_guard=False, use_hidden_kl=False, pos_mask_val=None, prepared_rem=prep,
        orig_lse_val=orig_lse_va, orig_ent_val=None, orig_expw_val=None,
        base_val_segments=[(0, vs, hyb_run, vs, 64)],
        ensure_ev_val_env=lambda: {}, cache=peel._PeelCache(),
        encode_token=None, device=dev, dtype=dt, vs_tr=vs,
    )
    # `it_good` committed, `it_bad` rejected diagnostically (4 forwards: 2 for batch + 2 for single `it_good`,
    # instead of 6 forwards for blind bisection trying `it_bad` again!)
    assert state.committed == ["good-1"]
    assert state.rejected_mean_ablate == 1
    assert fwd_calls == 4, f"Expected 4 forwards (diagnostic drop of bad item), got {fwd_calls}"


def test_peel_case_amplitude_tiered_bridge_and_post_draft_and_router_accounting(tmp_path):
    """Verify `(case ...)` one-hot bridge extraction, `r-refine` `pred_in_expr` conjunct & `copy-suppress`
    post-draft bridges, and honest `router` accounting (`peeled_units` not inflated!)."""
    d, V, n = 8, 6, 6
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    ly.mlp[0, 0, 1] = 3.0
    ly.mlp[0, 1, 1] = 3.0
    ly.mlp[0, 2, 6] = 1.5
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 2.0
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly], reads=reads,
    )
    x = torch.randint(0, V, (16, n), generator=torch.Generator().manual_seed(727))

    # 1. `case` amplitude-tiered expressions get exact `k+1`-dim one-hot bridges!
    case_expr = ["case", "in", [1, 1], [["vec", 2, 3], 2], ["else", 0]]
    assert peel._cond_int_domain(case_expr) == 3
    prog_case = shrdlu.Program(
        arch="btga", n=n, vocab=V, out=V, readout="all", bidirectional=False, ape=False,
        body=[["define", "amp-tier", case_expr], 0],
    )
    assert shrdlu.check_program(prog_case) == []
    ev_case = shrdlu.eval_program(prog_case, x)
    feats_c, fk_c, fd_c = peel._stream_to_features(ev_case.env["amp-tier"], lst, expr=case_expr)
    assert fk_c == "onehot" and fd_c == 3 and feats_c.shape == (16, n, 3)

    # 2. `r-refine` with `pred_in_expr` conjunct AND `copy-suppress` post-draft `tok_scalar` bridge round-trip!
    pred_in = ["=", "in", 1]
    rule_rr = ["vote", ["and", ["=", "top", 1], pred_in], ["vec", 2], 1.5]
    W_rr = np.zeros((1, d), dtype=np.float32)
    W_rr[0, 2] = 0.75
    c_rr = peel.PeeledCircuit(
        name="ref-conj", kind="r-refine", expr=rule_rr, def_head="define",
        units=[],
        bridges=[peel.SiteBridge(layer=0, sublayer="output", feat_kind="scalar", domain=2, W=W_rr, b=np.zeros(d, dtype=np.float32))],
        bank_dof=16, expr_dof=4, round_added=1, source="mechanistic",
        score_exprs=[rule_rr], draft_trig=[1], pred_in_expr=pred_in,
    )
    rule_cs = ["vote", ["=", "top", ["prev", "in", 1]], ["vec", 0], -0.5]
    c_cs = peel.PeeledCircuit(
        name="copy-supp-0", kind="copy-suppress", expr=rule_cs, def_head="define",
        units=[],
        bridges=[peel.SiteBridge(
            layer=0, sublayer="output", feat_kind="tok_scalar", domain=V,
            W=np.zeros((1, d), dtype=np.float32), b=np.zeros(d, dtype=np.float32),
            proj=np.array([0.0, -0.3], dtype=np.float32),
        )],
        bank_dof=16, expr_dof=4, round_added=1, source="mechanistic",
        score_exprs=[rule_cs],
    )
    # 3. `router` circuit must NOT inflate `peeled_units` / `peeled_fraction`!
    c_rt = peel.PeeledCircuit(
        name="rt-0", kind="router", expr=["=", "in", 0], def_head="define",
        units=["L0 attn_router"], bridges=[], bank_dof=10, expr_dof=2, round_added=1, source="mechanistic",
    )
    ckpt = peel.DecompileCheckpoint(lst, circuits=[c_rr, c_cs, c_rt])
    assert len(ckpt.peeled_units) == 0
    assert ckpt.peeled_fraction == 0.0
    assert ckpt.peeled_routers == {"L0 attn_router"}
    assert ckpt.router_circuits == 1
    assert "total_explained_fraction" in ckpt.eval_cumulative_fidelity(x)

    lg_orig = ckpt.run_hybrid(x, logits_only=True).logits
    sdir = ckpt.save(tmp_path / "post_draft_and_router_ckpt", write_etaoin=False)
    loaded = peel.DecompileCheckpoint.load(sdir, orig=lst)
    assert loaded.circuits[0].pred_in_expr == pred_in
    assert loaded.circuits[1].kind == "copy-suppress"
    assert loaded.peeled_routers == {"L0 attn_router"}
    assert len(loaded.peeled_units) == 0
    lg_loaded = loaded.run_hybrid(x, logits_only=True).logits
    assert torch.allclose(lg_orig, lg_loaded, atol=1e-6)


def test_peel_hyb_ref_always_refreshes_between_commits():
    """Regression: `_refresh_hyb_ref_if_stale` MUST refresh `hyb_ent_val_cur`/`hyb_lse_val_cur`
    after EVERY commit (even when `ΔKL < 0.002` and `commits_since_hyb_ref < 8`), so a prior
    commit's KL offset never pollutes or falsely rejects a sparse subsequent commit!"""
    from rslens import kl as rslens_kl

    dev, dt = torch.device("cpu"), torch.float32
    for use_hidden_kl, V in [(True, 4096), (False, 8)]:
        d, n = 8, 6
        rng = np.random.default_rng(811 if use_hidden_kl else 821)
        embed = rng.normal(0, 0.15, (V, d)).astype(np.float32)
        embed[:, 1:3] = 0.0
        embed[1] = np.array([0.0, 2.0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        embed[2] = np.array([0.0, 0.0, 2.0, 0, 0, 0, 0, 0], dtype=np.float32)
        ly = asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )
        # Unit 0: common trigger (in == 1); Commit 1 uses a slightly scaled bridge so ΔKL ≈ 0.0005 (< 0.002!)
        ly.mlp[0, 0, 1] = 1.0
        ly.mlp[0, 1, 1] = 1.0
        ly.mlp[0, 2, 6] = 0.5
        # Unit 1: sparse trigger (in == 2, small weight -> true kl_mean ~ 1e-4 << 0.0005, true kl_sym ~ 0)
        ly.mlp[1, 0, 2] = 1.0
        ly.mlp[1, 1, 2] = 1.0
        ly.mlp[1, 2, 7] = 0.25

        reads = rng.normal(0, 0.2, (V, d)).astype(np.float32)
        reads[3, 6] = 2.5
        reads[4, 7] = 2.0
        lst = asm.Listing(
            arch="btga", n=n, readout="all", causal=False, pos_embed=False,
            heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
            embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly], reads=reads,
        )

        # Build controlled batch where token 1 is common (~25%) and token 2 is sparse (~2% of tokens)
        g = torch.Generator().manual_seed(827)
        x = torch.randint(3, min(V, 16), (64, n), generator=g)
        x[:, 0] = 1
        x[::2, 1] = 1
        x[0, 2] = 2
        x[32, 2] = 2
        x[35, 3] = 2
        vs = 32
        x_val = x[vs:]

        ckpt = peel.DecompileCheckpoint(lst)
        prep = interp.prepare_listing(ckpt.remainder, device=dev, dtype=dt, logits_only=False)
        hyb_run = ckpt.run_hybrid(x, device=dev, dtype=dt, logits_only=False, prepared_rem=prep)
        d0 = peel._bank_delta_from_run(ckpt.remainder, hyb_run, ["L0 MLP 0"], 0, "mlp", prep=prep)
        d1 = peel._bank_delta_from_run(ckpt.remainder, hyb_run, ["L0 MLP 1"], 0, "mlp", prep=prep)

        f0 = (x.numpy() == 1).astype(np.float64)[..., None]
        f1 = (x.numpy() == 2).astype(np.float64)[..., None]
        W0, b0 = peel._fit_bridge(f0[:vs].reshape(-1, 1), d0[:vs].reshape(-1, d))
        W1, b1 = peel._fit_bridge(f1[:vs].reshape(-1, 1), d1[:vs].reshape(-1, d))
        # Slightly under-scale W0 so Commit 1 leaves a real ~2e-4..1.5e-3 KL shift (< 0.002!) while still beating mean-ablate
        W0_imperfect = (W0 * 0.985).astype(np.float32)
        mu0 = d0[:vs].reshape(-1, d).mean(axis=0).astype(np.float32)
        mu1 = d1[:vs].reshape(-1, d).mean(axis=0).astype(np.float32)

        it1 = peel._Tier1Candidate(
            cand=peel.PeeledCircuit(
                name="u0-imperfect", kind="mlp-rule", expr=["=", "in", 1], def_head="define",
                units=["L0 MLP 0"],
                bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=W0_imperfect, b=b0)],
                bank_dof=24, expr_dof=2, round_added=1, source="mechanistic",
            ),
            nm_orig="u0-imperfect", feats_all=f0, feats_val=f0[vs:],
            mean_inj={(0, "mlp"): torch.as_tensor(mu0.reshape(1, 1, d), device=dev, dtype=dt)},
            active_mask_val=torch.as_tensor(x_val == 1),
            r2_va=0.95, deps=set(),
            unit_active_mask_val=torch.as_tensor(x_val == 1),
        )
        it2 = peel._Tier1Candidate(
            cand=peel.PeeledCircuit(
                name="u1-sparse", kind="mlp-rule", expr=["=", "in", 2], def_head="define",
                units=["L0 MLP 1"],
                bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=W1, b=b1)],
                bank_dof=24, expr_dof=2, round_added=1, source="mechanistic",
            ),
            nm_orig="u1-sparse", feats_all=f1, feats_val=f1[vs:],
            mean_inj={(0, "mlp"): torch.as_tensor(mu1.reshape(1, 1, d), device=dev, dtype=dt)},
            active_mask_val=torch.as_tensor(x_val == 2),
            r2_va=0.99, deps=set(),
            unit_active_mask_val=torch.as_tensor(x_val == 2),
        )

        if use_hidden_kl:
            orig_hid_va = ckpt.run_hybrid(x_val, device=dev, dtype=dt, logits_only=True, return_hidden=True, prepared_rem=prep).logits
            orig_ent_va, orig_expw_va = rslens_kl.precompute_hidden_kl_ref_from_hidden(orig_hid_va, prep.reads)
            orig_lg_va, orig_lse_va = None, None
            state = peel._CommitBatchState(
                cur_kl=0.0, cur_tail_kl=0.0, last_hyb_ref_kl=0.0, last_commit_fid=None,
                hyb_logits_val_cur=None, hyb_hidden_val_cur=orig_hid_va, hyb_lse_val_cur=None,
                hyb_ent_val_cur=orig_ent_va, hyb_expw_val_cur=orig_expw_va, hyb_ref_stale=False,
                band_dirty_layer=None, used_nms=set(), committed=[],
            )
            ent_before_c1 = orig_ent_va.clone()
        else:
            orig_lg_va = hyb_run.logits[vs:].clone()
            orig_lse_va = peel._precompute_lse(orig_lg_va)
            orig_ent_va, orig_expw_va = None, None
            state = peel._CommitBatchState(
                cur_kl=0.0, cur_tail_kl=0.0, last_hyb_ref_kl=0.0, last_commit_fid=None,
                hyb_logits_val_cur=orig_lg_va, hyb_hidden_val_cur=None, hyb_lse_val_cur=orig_lse_va,
                hyb_ent_val_cur=None, hyb_expw_val_cur=None, hyb_ref_stale=False,
                band_dirty_layer=None, used_nms=set(), committed=[],
            )
            lse_before_c1 = orig_lse_va.clone()

        pcfg = peel.PeelConfig(max_cum_kl=0.10, max_cum_tail_kl=1.0, max_step_kl_inc=0.05, device="cpu", dtype=dt)

        # Commit 1 alone -> shifts hybrid state by a small KL (< 0.002) and sets hyb_ref_stale=True
        peel._commit_circuits_batched(
            ckpt, [it1], state, x_val, orig_lg_va, pcfg,
            use_guard=False, use_hidden_kl=use_hidden_kl, pos_mask_val=None, prepared_rem=prep,
            orig_lse_val=orig_lse_va, orig_ent_val=orig_ent_va, orig_expw_val=orig_expw_va,
            base_val_segments=None, ensure_ev_val_env=lambda: {}, cache=peel._PeelCache(),
            encode_token=None, device=dev, dtype=dt, vs_tr=vs,
        )
        assert state.committed == ["u0-imperfect"]
        assert 0.0 < state.cur_kl < 0.002, f"Expected small sub-threshold KL shift from commit 1, got {state.cur_kl}"
        assert state.hyb_ref_stale is True
        kl_after_c1 = state.cur_kl

        # Commit 2: MUST refresh hyb_ref from post-commit-1 state (NOT reuse round-0 reference!)
        peel._commit_circuits_batched(
            ckpt, [it2], state, x_val, orig_lg_va, pcfg,
            use_guard=False, use_hidden_kl=use_hidden_kl, pos_mask_val=None, prepared_rem=prep,
            orig_lse_val=orig_lse_va, orig_ent_val=orig_ent_va, orig_expw_val=orig_expw_va,
            base_val_segments=None, ensure_ev_val_env=lambda: {}, cache=peel._PeelCache(),
            encode_token=None, device=dev, dtype=dt, vs_tr=vs,
        )
        assert state.committed == ["u0-imperfect", "u1-sparse"], (
            f"Sparse commit 2 was falsely rejected (use_hidden_kl={use_hidden_kl}, "
            f"local_kl={it2.cand.local_kl}, ctrl_kl={it2.cand.ctrl_kl}, kl_after_c1={kl_after_c1})"
        )
        # Crucially, commit 2's measured `local_kl` must be near 0 (NOT polluted by `kl_after_c1`!)
        assert it2.cand.local_kl < 1e-5 and it2.cand.local_kl < kl_after_c1 * 0.2
        if use_hidden_kl:
            assert state.hyb_ent_val_cur is not None and not torch.allclose(state.hyb_ent_val_cur, ent_before_c1)
        else:
            assert state.hyb_lse_val_cur is not None and not torch.allclose(state.hyb_lse_val_cur, lse_before_c1)


def test_peel_mean_ablate_thresholds_and_partial_r2_relaxation():
    """Verify 0.90x active / 0.98x-with-active vs 0.95x-without-active global thresholds,
    bf16 1e-5 eps_kl, and `subspace_r2 < 0.65` partial-branch relaxation on `unit_active_mask_val`."""
    B, T, V = 4, 8, 6
    base = torch.zeros((B, T, V), dtype=torch.float32)
    base_lse = peel._precompute_lse(base)

    # Construct cand vs mean logits where:
    #   - On active positions (1 out of 32 tokens): mean has large KL (~0.50), cand has tiny KL (~0.01) -> passes 0.90x!
    #   - On inactive positions: both have small identical KL (~0.30) so global kl_sym/kl_mean ≈ 0.965
    #     (between 0.95 and 0.98!)
    mean_lg = base.clone()
    cand_lg = base.clone()
    mean_lg[:, :, 0] = 1.8      # inactive KL ~ 0.28
    cand_lg[:, :, 0] = 1.8
    mean_lg[0, 0, 0] = 2.0      # active pos (0, 0): mean KL >> cand KL
    cand_lg[0, 0, 0] = 0.3
    act_mask = torch.zeros((B, T), dtype=torch.bool)
    act_mask[0, 0] = True

    # With active_mask_val present and passing 0.90x -> 0.98x global threshold allows pass!
    ok_with_act, ks, km = peel._check_mean_ablate_beat(
        cand_lg, mean_lg, use_hidden_kl=False, prepared_rem=None, pos_mask_val=None,
        active_mask_val=act_mask, hyb_logits_val=base, hyb_lse_val=base_lse,
        hyb_ent_val=None, hyb_expw_val=None,
    )
    assert 0.95 * km < ks < 0.98 * km, f"Expected ratio in (0.95, 0.98), got {ks / max(km, 1e-12):.4f}"
    assert ok_with_act is True

    # Without active_mask_val -> strict 0.95x global threshold rejects the same logits!
    ok_no_act, _, _ = peel._check_mean_ablate_beat(
        cand_lg, mean_lg, use_hidden_kl=False, prepared_rem=None, pos_mask_val=None,
        active_mask_val=None, hyb_logits_val=base, hyb_lse_val=base_lse,
        hyb_ent_val=None, hyb_expw_val=None,
    )
    assert ok_no_act is False

    # bf16 `eps_kl = 1e-5` tolerates tiny ~3e-6 rounding jitter, while fp32 `eps_kl = 1e-7` stays strict
    base_tiny = torch.zeros((2, 4, V), dtype=torch.float32)
    lse_tiny = peel._precompute_lse(base_tiny)
    mean_tiny = base_tiny.clone()
    cand_tiny = base_tiny.clone()
    cand_tiny[0, 0, 0] = 0.012  # KL ≈ 2.2e-6 on (0,0) -> global ≈ 2.8e-7 (> 1e-7 in fp32, < 1e-5 in bf16)
    ok_fp32_jit, _, _ = peel._check_mean_ablate_beat(
        cand_tiny, mean_tiny, use_hidden_kl=False, prepared_rem=None, pos_mask_val=None,
        active_mask_val=None, hyb_logits_val=base_tiny, hyb_lse_val=lse_tiny,
        hyb_ent_val=None, hyb_expw_val=None,
    )
    ok_bf16_jit, _, _ = peel._check_mean_ablate_beat(
        cand_tiny.to(torch.bfloat16), mean_tiny.to(torch.bfloat16), use_hidden_kl=False,
        prepared_rem=None, pos_mask_val=None, active_mask_val=None,
        hyb_logits_val=base_tiny.to(torch.bfloat16), hyb_lse_val=lse_tiny,
        hyb_ent_val=None, hyb_expw_val=None,
    )
    assert ok_fp32_jit is False and ok_bf16_jit is True

    # Partial-branch relaxation for `cand.subspace_r2 < 0.65` in `_commit_circuit_if_cum_ok`:
    # unit_active_mask_val contains an unlifted sibling token (where cand == mean), which fails 0.90x
    # if checked (`subspace_r2 >= 0.65`), so `subspace_r2 = 0.45` MUST skip `unit_active_mask_val`
    # while still enforcing active_mask_val!
    d, n = 8, 6
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    # Polysemantic unit firing on BOTH token 1 AND token 2; we lift only `(= in 1)` with r2 < 0.65!
    ly.mlp[0, 0, 1] = 1.5
    ly.mlp[0, 1, 1] = 1.5
    ly.mlp[0, 0, 2] = 1.5
    ly.mlp[0, 1, 2] = 1.5
    ly.mlp[0, 2, 6] = 1.0
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 1.5
    reads[3, 6] = 1.5
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly], reads=reads,
    )
    x = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(839))
    vs = 32
    dev, dt = torch.device("cpu"), torch.float32
    ckpt_hi_r2 = peel.DecompileCheckpoint(lst)
    hyb_r = ckpt_hi_r2.run_hybrid(x, device=dev, dtype=dt, logits_only=False)
    d0 = peel._bank_delta_from_run(ckpt_hi_r2.remainder, hyb_r, ["L0 MLP 0"], 0, "mlp")
    f1 = (x.numpy() == 1).astype(np.float64)[..., None]
    W1, b1 = peel._fit_bridge(f1[:vs].reshape(-1, 1), d0[:vs].reshape(-1, d))
    mu0 = d0[:vs].reshape(-1, d).mean(axis=0).astype(np.float32)
    # Deliberately set `unit_active_mask_val` strictly to the UNLIFTED sibling token (x == 2)
    sib_mask = torch.as_tensor(x[vs:] == 2)
    pcfg_poly = peel.PeelConfig(max_cum_kl=2.0, max_cum_tail_kl=10.0, max_step_kl_inc=2.0, device="cpu", dtype=dt)
    cand_hi = peel.PeeledCircuit(
        name="poly-hi", kind="mlp-rule", expr=["=", "in", 1], def_head="define",
        units=["L0 MLP 0"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=W1, b=b1)],
        bank_dof=24, expr_dof=2, round_added=1, source="mechanistic",
        subspace_r2=0.80,
    )
    ok_hi, _, _, reason_hi = peel._commit_circuit_if_cum_ok(
        ckpt_hi_r2, cand_hi, x[vs:], hyb_r.logits[vs:], pcfg_poly,
        cand_feats_val=f1[vs:], hyb_logits_val=hyb_r.logits[vs:],
        mean_inject={(0, "mlp"): torch.as_tensor(mu0.reshape(1, 1, d), device=dev, dtype=dt)},
        active_mask_val=torch.as_tensor(x[vs:] == 1),
        unit_active_mask_val=sib_mask,
        is_partial_branch=False,
        device=dev, dtype=dt, cur_cum_kl=0.0,
    )
    assert not ok_hi and reason_hi == "mean_ablate"

    ckpt_low_r2 = peel.DecompileCheckpoint(lst)
    cand_low = peel.PeeledCircuit(
        name="poly-part", kind="mlp-rule", expr=["=", "in", 1], def_head="define",
        units=["L0 MLP 0"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=W1, b=b1)],
        bank_dof=24, expr_dof=2, round_added=1, source="mechanistic",
        subspace_r2=0.45,
    )
    ok_low, _, _, reason_low = peel._commit_circuit_if_cum_ok(
        ckpt_low_r2, cand_low, x[vs:], hyb_r.logits[vs:], pcfg_poly,
        cand_feats_val=f1[vs:], hyb_logits_val=hyb_r.logits[vs:],
        mean_inject={(0, "mlp"): torch.as_tensor(mu0.reshape(1, 1, d), device=dev, dtype=dt)},
        active_mask_val=torch.as_tensor(x[vs:] == 1),
        unit_active_mask_val=sib_mask,
        is_partial_branch=False,
        device=dev, dtype=dt, cur_cum_kl=0.0,
    )
    assert ok_low and reason_low == "ok", f"Expected low-r2 partial relaxation to accept, got {reason_low}"


def test_peel_loop_tight_simplify_and_incremental_upper_layer_remine(monkeypatch):
    """Verify `_tight_simplify_remainder` passes `coarse_frac_r0=0.0`, skips when KL headroom < 0.002,
    and `peel_loop` re-mines ONLY upper layers `[hi..L-1]` via `merge_stream_stats` (and skips when `hi >= L`)."""
    from tga_algzoo.analysis import stream_mine

    d, V, n = 8, 6, 6
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0

    def _layer_with_two_mlps(tok_a: int, dst_a: int) -> asm.Layer:
        ly = asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )
        ly.mlp[0, 0, tok_a] = 4.0
        ly.mlp[0, 1, tok_a] = 4.0
        ly.mlp[0, 2, dst_a] = 2.0
        # Tiny near-zero unit 1 that `simplify` can drop cleanly!
        ly.mlp[1, 0, 0] = 0.01
        ly.mlp[1, 1, 0] = 0.01
        ly.mlp[1, 2, dst_a] = 0.001
        return ly

    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 1.5
    reads[3, 6] = 4.0
    reads[4, 7] = 4.0
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[_layer_with_two_mlps(1, 6), _layer_with_two_mlps(2, 7)],
        reads=reads,
    )
    x = torch.randint(0, V, (32, n), generator=torch.Generator().manual_seed(853))
    x_stream = torch.randint(0, V, (48, n), generator=torch.Generator().manual_seed(857))

    import functools

    simp_calls: list[dict] = []
    mine_layers_calls: list[list[int] | None] = []
    orig_simp = simplify.simplify
    orig_mine = stream_mine.mine_streaming_corpus

    @functools.wraps(orig_simp)
    def _spy_simp(*args, **kwargs):
        simp_calls.append(dict(kwargs))
        return orig_simp(*args, **kwargs)

    @functools.wraps(orig_mine)
    def _spy_mine(*args, **kwargs):
        mine_layers_calls.append(kwargs.get("layers"))
        return orig_mine(*args, **kwargs)

    monkeypatch.setattr(simplify, "simplify", _spy_simp)
    monkeypatch.setattr(stream_mine, "mine_streaming_corpus", _spy_mine)

    ckpt = peel.DecompileCheckpoint(lst)
    peel.peel_loop(
        ckpt, x, layers_per_band=1, max_outer_rounds=1,
        run_simplify_remainder=True, x_stream=x_stream,
        cfg=peel.PeelConfig(
            simplify_first=False, use_mechanistic=False, use_search=True,
            max_commits_per_step=1, max_cum_kl=0.10, max_cum_tail_kl=0.25,
            device="cpu", dtype=torch.float32,
        ),
        device="cpu", dtype=torch.float32,
    )
    assert len(simp_calls) >= 1
    assert all(kw.get("coarse_frac_r0", 0.0) == 0.0 for kw in simp_calls)
    # Initial mine covers all layers (`layers=None`); any post-band re-mine after band (0, 1) covers ONLY `[1]`
    assert mine_layers_calls[0] is None
    if len(mine_layers_calls) > 1:
        assert mine_layers_calls[1] == [1], f"Expected incremental upper-layer remine [1], got {mine_layers_calls}"
        # Never re-mines after final band (1, 2) where hi == L!
        assert len(mine_layers_calls) == 2


def test_tight_simplify_remainder_reads_change_invalidates_orig_expw(monkeypatch):
    """Bug P0-1: `_tight_simplify_remainder` invalidates `orig_expw_val` iff `reads` changes."""
    d, V, n = 8, 4096, 4
    rng = np.random.default_rng(911)
    embed = (rng.standard_normal((V, d)) * 0.1).astype(np.float32)
    reads = (rng.standard_normal((V, d)) * 0.1).astype(np.float32)
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    ly.mlp[0, 0, 0] = 1.0
    ly.mlp[0, 1, 0] = 1.0
    ly.mlp[0, 2, 1] = 0.5
    ly.mlp[1, 0, 1] = 0.01
    ly.mlp[1, 1, 1] = 0.01
    ly.mlp[1, 2, 1] = 0.001
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly], reads=reads,
    )
    x = torch.randint(0, V, (8, n), generator=torch.Generator().manual_seed(913))

    def _run_case(mutate_reads: bool):
        ckpt = peel.DecompileCheckpoint(lst)
        captured_cache: list[peel._PeelCache] = []
        passed_expws: list[torch.Tensor | None] = []
        sentinel_ent = torch.ones((4, n), dtype=torch.float32)
        sentinel_expw = torch.ones((4, n, d), dtype=torch.float32)

        def _fake_peel_step(c_obj, x_in, **kwargs):
            cache_obj = kwargs["_cache"]
            captured_cache.append(cache_obj)
            cache_obj.orig_ent_val = sentinel_ent
            cache_obj.orig_expw_val = sentinel_expw
            cache_obj.cur_fid = {"cum_kl": 0.0, "cum_tail_kl": 0.0}
            return {"committed": ["fake-c0"], "cum_kl": 0.0, "cum_tail_kl": 0.0}

        def _fake_simplify(rem_lst, x_cal, *, layers=None, **kwargs):
            import types
            new_lst = copy.deepcopy(rem_lst)
            new_lst.layers[0].mlp[1, 2, :] = 0.0
            if mutate_reads:
                new_lst.reads = new_lst.reads.copy()
                new_lst.reads[0, 0] += 1e-4
            return types.SimpleNamespace(
                listing=new_lst,
                report={"raw": {"units": 2}, "simplified": {"units": 1}, "kl": 0.0, "tail_kl": 0.0},
            )

        orig_eval_fid = ckpt.eval_cumulative_fidelity

        def _spy_eval_fid(*args, **kwargs):
            passed_expws.append(kwargs.get("orig_expw"))
            return {
                "cum_kl": 0.001,
                "cum_tail_kl": 0.005,
                "round": ckpt.round_idx,
                "n_circuits": len(ckpt.circuits),
                "remainder_units": ckpt.remainder_units,
                "total_units": ckpt._total_orig_units,
                "hole_fraction": ckpt.hole_fraction,
            }

        monkeypatch.setattr(peel, "peel_step", _fake_peel_step)
        monkeypatch.setattr(simplify, "simplify", _fake_simplify)
        monkeypatch.setattr(ckpt, "eval_cumulative_fidelity", _spy_eval_fid)

        res = peel.peel_loop(
            ckpt, x, layers_per_band=1, max_outer_rounds=1,
            run_simplify_remainder=True,
            cfg=peel.PeelConfig(simplify_first=False, max_cum_kl=0.10, max_cum_tail_kl=0.25, device="cpu", dtype=torch.float32),
            device="cpu", dtype=torch.float32,
        )
        _ = orig_eval_fid
        return res, captured_cache[0], passed_expws, sentinel_expw

    res_same, cache_same, expws_same, sent_same = _run_case(mutate_reads=False)
    assert res_same["sweeps"][0]["mid_band_simplifies"][0]["accepted"] is True
    assert len(expws_same) >= 1 and expws_same[0] is sent_same
    assert cache_same.orig_expw_val is sent_same

    res_diff, cache_diff, expws_diff, _ = _run_case(mutate_reads=True)
    assert res_diff["sweeps"][0]["mid_band_simplifies"][0]["accepted"] is True
    assert len(expws_diff) >= 1 and expws_diff[0] is None
    assert cache_diff.orig_expw_val is None


def test_router_seed_stream_layers_and_pass1_dangling_ref_guard(monkeypatch):
    """Bug P1-2 & P1-3: committed routers get exact `(L, 'readout')` / `(l, 'attn'|'mlp')` layers
    in `_build_ckpt_seed_streams_and_inject` (never `-1`), and Pass-1 routers referencing uncommitted
    Pass-1 names are NOT prematurely committed."""
    from tga_algzoo import decompile as dec_mod

    d, V, n = 8, 6, 5
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0

    def _mk_layer(tok_a: int, dst_a: int, n_attn_b: int, n_mlp_b: int) -> asm.Layer:
        ly = asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
            attn_router=(np.ones(d, dtype=np.float32), np.zeros(n_attn_b, dtype=np.float32)),
            mlp_router=(np.ones(d, dtype=np.float32), np.zeros(n_mlp_b, dtype=np.float32)),
        )
        ly.mlp[0, 0, tok_a] = 4.0
        ly.mlp[0, 1, tok_a] = 4.0
        ly.mlp[0, 2, dst_a] = 2.0
        return ly

    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 1.5
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[_mk_layer(1, 6, 1, 2), _mk_layer(2, 7, 2, 3)],
        reads=reads, routing_block_size=1,
        readout_router=(np.ones(d, dtype=np.float32), np.zeros(3, dtype=np.float32)),
    )
    x = torch.randint(0, V, (16, n), generator=torch.Generator().manual_seed(919))

    # Part 1: Bug P1-2 — exact router layer/sublayer inference (never -1!)
    ckpt_l = peel.DecompileCheckpoint(lst)
    ckpt_l.commit_circuit(peel.PeeledCircuit(
        name="rt-attn", kind="router", expr=["=", "in", 1], def_head="define",
        units=["L0 attn_router"], bridges=[], bank_dof=8, expr_dof=2, round_added=1, source="mechanistic",
    ))
    ckpt_l.commit_circuit(peel.PeeledCircuit(
        name="rt-mlp", kind="router", expr=["=", "in", 2], def_head="define",
        units=["L1 mlp_router"], bridges=[], bank_dof=8, expr_dof=2, round_added=1, source="mechanistic",
    ))
    ckpt_l.commit_circuit(peel.PeeledCircuit(
        name="rt-ro", kind="router", expr=["=", "in", 3], def_head="define",
        units=["readout_router"], bridges=[], bank_dof=8, expr_dof=2, round_added=1, source="mechanistic",
    ))
    seeds, _ = peel._build_ckpt_seed_streams_and_inject(ckpt_l, x)
    assert seeds["rt-attn"].layer == 0 and seeds["rt-attn"].sublayer == "attn"
    assert seeds["rt-mlp"].layer == 1 and seeds["rt-mlp"].sublayer == "mlp"
    assert seeds["rt-ro"].layer == lst.n_layers and seeds["rt-ro"].sublayer == "readout"
    assert all(s.layer >= 0 for s in seeds.values())

    # Part 2: Bug P1-3 — Pass-1 router referencing uncommitted Pass-1 name must NOT commit!
    # `c_uncommitted` fits `L0 MLP 0` with R^2 ~= 1 so it enters Pass-1 `orig_to_assigned` & `raw_t1_cands`,
    # then gets rejected in Pass 2 (`max_cum_kl=-1.0`); `rt_bad` MUST NOT commit in Pass 1!
    ckpt_g = peel.DecompileCheckpoint(lst)
    ckpt_g.commit_circuit(peel.PeeledCircuit(
        name="c_pre", kind="predicate", expr=["=", "in", 0], def_head="define",
        units=["L0 MLP 1"], bridges=[], bank_dof=8, expr_dof=2, round_added=1, source="mechanistic",
    ))
    fake_prog = dec_mod._make_program(
        lst, n,
        [
            ["define", "c_uncommitted", ["=", "in", 1]],
            ["define", "rt_bad", ["and", "c_uncommitted", ["=", "in", 1]]],
            ["define", "rt_good", ["and", "c_pre", ["=", "in", 0]]],
            dec_mod._hole_expr(["in"], ["vec", "out"]),
        ],
    )
    fake_dres = dec_mod.DecompileResult(
        program=fake_prog,
        text="",
        provenance=[
            {"name": "c_uncommitted", "kind": "predicate", "units": ["L0 MLP 0"], "bank_dof": 8, "expr_dof": 2},
            {"name": "rt_bad", "kind": "router", "units": ["L0 attn_router"], "bank_dof": 8, "expr_dof": 3},
            {"name": "rt_good", "kind": "router", "units": ["L1 mlp_router"], "bank_dof": 8, "expr_dof": 3},
        ],
        rep_graph={},
        hole_fraction=1.0,
        eval_agree=None,
        stats={},
    )
    monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: fake_dres)
    peel.peel_step(
        ckpt_g, x,
        cfg=peel.PeelConfig(
            simplify_first=False, use_mechanistic=True, use_search=False,
            max_commits_per_step=4, min_tier1_r2=0.5, max_cum_kl=-1.0,
            device="cpu", dtype=torch.float32,
        ),
        device="cpu", dtype=torch.float32,
    )
    circ_names = {c.name for c in ckpt_g.circuits}
    assert "c_uncommitted" not in circ_names
    assert "rt_good" in circ_names
    assert "L1 mlp_router" in ckpt_g.peeled_routers
    assert "rt_bad" not in circ_names
    assert "L0 attn_router" not in ckpt_g.peeled_routers
    # Program built from checkpoint must have zero dangling references
    ev_chk = shrdlu.eval_program(ckpt_g.build_program(simplify=False, seq_len=n), x)
    assert "rt_good" in ev_chk.env


def test_eval_inject_chunk_parity_cache_hygiene_and_defensive_nits():
    """Perf P0-1/P1-3 & P2 Nits 1-3: `eval_inject_chunk` matches `_get_cached_env_and_inject`
    without populating caches, `can_inc` never aliases cached tensors, failed `pred_in_expr`
    never fires unconditionally, and `readout=='last'` active-mask checks work cleanly."""
    d, V, n = 8, 6, 5
    rng = np.random.default_rng(929)
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)
    layers = [
        asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )
        for _ in range(2)
    ]
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=layers, reads=reads,
    )
    x = torch.randint(0, V, (16, n), generator=torch.Generator().manual_seed(937))
    ckpt = peel.DecompileCheckpoint(lst)

    W1 = rng.standard_normal((1, d)).astype(np.float32)
    b1 = rng.standard_normal(d).astype(np.float32)
    W2 = rng.standard_normal((1, d)).astype(np.float32)
    b2 = rng.standard_normal(d).astype(np.float32)
    W3 = rng.standard_normal((1, d)).astype(np.float32)
    b3 = rng.standard_normal(d).astype(np.float32)

    ckpt.commit_circuit(peel.PeeledCircuit(
        name="c1", kind="predicate", expr=["=", "in", 1], def_head="define",
        units=["L0 MLP 0"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=None, W=W1, b=b1)],
        bank_dof=8, expr_dof=2, round_added=1, source="mechanistic",
    ))
    ckpt.commit_circuit(peel.PeeledCircuit(
        name="c2", kind="predicate", expr=["=", "in", 2], def_head="define",
        units=["L0 MLP 1"],
        bridges=[
            peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=None, W=W2, b=b2),
            peel.SiteBridge(layer=1, sublayer="attn", feat_kind="scalar", domain=None, W=W3, b=b3),
        ],
        bank_dof=8, expr_dof=2, round_added=1, source="mechanistic",
    ))

    # 1. `eval_inject_chunk` matches `_get_cached_env_and_inject` and leaves both caches untouched!
    inj_c0 = ckpt.eval_inject_chunk(x[:8])
    inj_c1 = ckpt.eval_inject_chunk(x[8:])
    assert len(ckpt._env_cache) == 0
    assert len(ckpt._base_inject_cache) == 0

    _, inj_full = ckpt._get_cached_env_and_inject(x)
    assert set(inj_c0.keys()) == set(inj_full.keys()) == {(0, "mlp"), (1, "attn")}
    for k in inj_full:
        assert torch.allclose(inj_c0[k], inj_full[k][:8], atol=1e-6)
        assert torch.allclose(inj_c1[k], inj_full[k][8:], atol=1e-6)

    # 2. `can_inc` in-place `.add_()` never mutates the previously returned cached tensor!
    prev_ref = inj_full[(0, "mlp")]
    prev_snap = prev_ref.clone()
    W4 = rng.standard_normal((1, d)).astype(np.float32)
    b4 = rng.standard_normal(d).astype(np.float32)
    ckpt.commit_circuit(peel.PeeledCircuit(
        name="c3", kind="predicate", expr=["=", "in", 3], def_head="define",
        units=["L1 MLP 0"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=None, W=W4, b=b4)],
        bank_dof=8, expr_dof=2, round_added=2, source="mechanistic",
    ))
    env_inc, inj_inc = ckpt._get_cached_env_and_inject(x, need_env=True)
    assert torch.equal(prev_ref, prev_snap), "can_inc mutated previously cached tensor in place!"
    assert "c3" in env_inc
    inj_chunk_all = ckpt.eval_inject_chunk(x)
    assert torch.allclose(inj_inc[(0, "mlp")], inj_chunk_all[(0, "mlp")], atol=1e-6)

    # 3. Nit 2 + Perf P1-3: broken `pred_in_expr` (evaluating to None) must NOT fire unconditionally,
    #    and valid `pred_in_expr` populates `_pred_mask_cache`!
    base_lg = ckpt.run_hybrid(x, device="cpu", dtype=torch.float32).logits
    ckpt.commit_circuit(peel.PeeledCircuit(
        name="pd-bad", kind="r-refine", expr=["score", ["in-set", "top", [0, 1, 2, 3, 4, 5]], 0, 1.0],
        def_head="define", units=["L1 MLP 1"],
        bridges=[peel.SiteBridge(
            layer=1, sublayer="output", feat_kind="scalar", domain=None,
            W=np.full((1, d), 5.0, dtype=np.float32), b=np.zeros(d, dtype=np.float32),
        )],
        bank_dof=8, expr_dof=2, round_added=2, source="mechanistic",
        draft_trig=[0, 1, 2, 3, 4, 5],
        pred_in_expr=["=", "nonexistent_var_xyz", 1],
    ))
    after_bad_lg = ckpt.run_hybrid(x, device="cpu", dtype=torch.float32).logits
    assert torch.allclose(after_bad_lg, base_lg, atol=1e-5), "Failed pred_in_expr fired unconditionally!"
    assert len(ckpt._pred_mask_cache) == 1

    # 4. Nit 3: `_check_mean_ablate_beat` enforces active masks on 1D `[B]` (`readout=='last'`) logits!
    B_t = 12
    hyb_1d = torch.zeros((B_t, V), dtype=torch.float32)
    hyb_1d[:, 0] = 4.0
    # Candidate is great on inactive rows (0..5) and terrible on active rows (6..11); mean is opposite!
    cand_1d = hyb_1d.clone()
    cand_1d[6:, 1] = 8.0
    mean_1d = hyb_1d.clone()
    mean_1d[:6, 1] = 2.0
    act_2d_full = torch.zeros((B_t, n), dtype=torch.bool)
    act_2d_full[6:, -1] = True
    passed_last, _, _ = peel._check_mean_ablate_beat(
        cand_1d, mean_1d,
        use_hidden_kl=False, prepared_rem=None, pos_mask_val=None,
        active_mask_val=act_2d_full, hyb_logits_val=hyb_1d,
        hyb_lse_val=peel._precompute_lse(hyb_1d),
        hyb_ent_val=None, hyb_expw_val=None,
    )
    assert not passed_last, "Expected active-mask check to reject on 1D readout=='last' logits"


def test_rename_expr_handles_cond_and_case_clause_heads():
    """`_rename_expr` must rename bare variable references in `cond` and `case` clause test positions."""
    from tga_algzoo.shrdlu import opt as shrdlu_opt

    ex_cond = ["cond", ["feat-67", 1], [["=", "in", 2], 2], ["else", 0]]
    ren_cond = shrdlu_opt._rename_expr(ex_cond, {"feat-67": "feat-colon"})
    assert ren_cond == ["cond", ["feat-colon", 1], [["=", "in", 2], 2], ["else", 0]]

    ex_case = ["case", "feat-67", ["k1", "feat-67"], ["else", 0]]
    ren_case = shrdlu_opt._rename_expr(ex_case, {"feat-67": "feat-colon", "k1": "k2"})
    assert ren_case == ["case", "feat-colon", ["k2", "feat-colon"], ["else", 0]]


def test_refresh_prep_rem_layers_handles_routers_and_dtypes():
    """`_unit_site` & `_refresh_prep_rem_layers` refresh attn/mlp/readout routers cleanly across dtypes."""
    from tga_algzoo.decompile.peel.prune import (
        _refresh_prep_rem_layers,
        _unit_site,
        _zero_units_inplace,
        prune_dead_remainder,
    )

    assert _unit_site("L0 attn_router") is None
    assert _unit_site("L0 attn_router", include_routers=True) == (0, "attn")
    assert _unit_site("L1 mlp_router", include_routers=True) == (1, "mlp")
    assert _unit_site("readout_router", include_routers=True) is None

    # Build a 2-layer BAR listing with non-zero attn_router, mlp_router, and readout_router
    d, V, n = 8, 4, 4
    rng = np.random.default_rng(77)
    layers = []
    for li in range(2):
        ly = asm.Layer(
            mixer="btga",
            q=rng.standard_normal((1, 2, d)).astype(np.float32) * 0.3,
            k=rng.standard_normal((1, 2, d)).astype(np.float32) * 0.3,
            B=np.eye(2, dtype=np.float32)[None],
            ov=rng.standard_normal((1, 2, 3, d)).astype(np.float32) * 0.3,
            mlp=rng.standard_normal((2, 3, d)).astype(np.float32) * 0.3,
            gamma=np.ones((1, 2), dtype=np.float32),
            attn_router=(
                (rng.standard_normal(d).astype(np.float32), np.zeros(2, dtype=np.float32))
                if li == 1
                else None
            ),
            mlp_router=(rng.standard_normal(d).astype(np.float32), np.zeros(2, dtype=np.float32)),
        )
        layers.append(ly)
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=rng.standard_normal((V, d)).astype(np.float32),
        pos=None,
        layers=layers,
        reads=rng.standard_normal((V, d)).astype(np.float32),
        routing_block_size=2,
        readout_router=(rng.standard_normal(d).astype(np.float32), np.zeros(2, dtype=np.float32)),
    )
    x = torch.randint(0, V, (4, n), generator=torch.Generator().manual_seed(79))

    for dt in (torch.float64, torch.bfloat16):
        rem = copy.deepcopy(lst)
        prep = interp.prepare_listing(rem, device="cpu", dtype=dt, logits_only=False)
        units = ["L0 OV 0.0", "L0 mlp_router", "L1 attn_router", "readout_router"]
        touched = _zero_units_inplace(rem, units)
        _refresh_prep_rem_layers(prep, rem, units, touched)

        assert prep.layers[0].mlp_router_q is not None and float(prep.layers[0].mlp_router_q.abs().max()) == 0.0
        assert prep.layers[0].mlp_router_q_acc is not None and float(prep.layers[0].mlp_router_q_acc.abs().max()) == 0.0
        assert prep.layers[1].attn_router_q is not None and float(prep.layers[1].attn_router_q.abs().max()) == 0.0
        assert prep.readout_router_q is not None and float(prep.readout_router_q.abs().max()) == 0.0
        assert prep.readout_router_q_acc is not None and float(prep.readout_router_q_acc.abs().max()) == 0.0

        lg_prep = interp.interpret(rem, x, dtype=dt, prepared=prep).logits
        lg_fresh = interp.interpret(rem, x, dtype=dt).logits
        assert torch.allclose(lg_prep.float(), lg_fresh.float(), atol=1e-4)

    # Also verify `prune_dead_remainder` -> `_refresh_prep_rem_layers(prep, rem, [], touched)` refreshes routers
    rem2 = copy.deepcopy(lst)
    prep2 = interp.prepare_listing(rem2, device="cpu", dtype=torch.float64, logits_only=False)
    rem2.layers[0].mlp[:, 2, :] = 0.0
    touched2: set[int] = set()
    info2 = prune_dead_remainder(rem2, touched_out=touched2)
    assert info2["dead_routers"] >= 1 and 0 in touched2
    _refresh_prep_rem_layers(prep2, rem2, [], touched2)
    assert prep2.layers[0].mlp_router_q is not None and float(prep2.layers[0].mlp_router_q.abs().max()) == 0.0


def test_guarded_simplify_round_preserves_cache_on_reject(monkeypatch):
    """Rejected simplify candidate in `_run_guarded_simplify_round` must not corrupt `disc_cache` or `ckpt.remainder`,
    and accepted simplify reuses its prepared remainder without redundant recomputation."""
    from types import SimpleNamespace

    from tga_algzoo.decompile.peel import loop as loop_mod
    from tga_algzoo.etaoin import simplify as simp_mod

    d, V, n = 8, 4, 4
    rng = np.random.default_rng(131)
    ly = asm.Layer(
        mixer="btga",
        q=rng.standard_normal((1, 2, d)).astype(np.float32) * 0.2,
        k=rng.standard_normal((1, 2, d)).astype(np.float32) * 0.2,
        B=np.eye(2, dtype=np.float32)[None],
        ov=rng.standard_normal((1, 2, 3, d)).astype(np.float32) * 0.5,
        mlp=rng.standard_normal((2, 3, d)).astype(np.float32) * 0.5,
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=rng.standard_normal((V, d)).astype(np.float32),
        pos=None, layers=[ly],
        reads=rng.standard_normal((V, d)).astype(np.float32) * 2.0,
    )
    x = torch.randint(0, V, (16, n), generator=torch.Generator().manual_seed(132))
    ckpt = peel.DecompileCheckpoint(lst)
    orig_reads_copy = ckpt.remainder.reads.copy()

    def _fake_peel_loop(ckpt_arg, *_a, **_kw):
        # Simulate 1 corpus commit so Phase D triggers `_run_guarded_simplify_round`.
        return {
            "sweeps": [{"committed_count": 1}],
            "pruned_dead_total": {"dead_ov_channels": 0, "dead_mlp_units": 0},
            "final": {"cum_kl": 0.0, "cum_tail_kl": 0.0},
        }

    # 1. Rejection: mutated reads must NOT overwrite `ckpt.remainder` or `disc_cache.prep_rem`
    def _bad_simplify(listing, *_a, **_kw):
        bad = copy.deepcopy(listing)
        bad.reads = -bad.reads
        return SimpleNamespace(
            listing=bad,
            report={"raw": {"units": 4}, "simplified": {"units": 4}, "kl": 5.0, "tail_kl": 5.0},
            log=[],
        )

    captured_caches: list = []
    orig_cache_cls = loop_mod._PeelCache

    def _capture_cache(*a, **kw):
        c = orig_cache_cls(*a, **kw)
        captured_caches.append(c)
        return c

    monkeypatch.setattr(loop_mod, "peel_loop", _fake_peel_loop)
    monkeypatch.setattr(loop_mod, "_PeelCache", _capture_cache)
    monkeypatch.setattr(simp_mod, "simplify", _bad_simplify)
    pcfg = peel.PeelConfig(
        max_cum_kl=0.05, max_cum_tail_kl=0.25, simplify_first=False, device="cpu", dtype=torch.float32,
    )
    out = peel.peel_active_discover(
        ckpt, x, cfg=pcfg, max_rounds=1, simplify_between_rounds=True, verbose=False,
    )
    simp_info = out["rounds"][0]["simplify_round"]
    assert simp_info is not None and simp_info["accepted"] is False
    assert np.array_equal(ckpt.remainder.reads, orig_reads_copy)
    # `disc_cache.prep_rem` must still hold `orig_reads_copy` (NOT the rejected candidate's `-reads`!)
    assert len(captured_caches) == 1 and captured_caches[0].prep_rem is not None
    assert np.allclose(captured_caches[0].prep_rem.reads.cpu().numpy(), orig_reads_copy)

    # 2. Acceptance: `_run_guarded_simplify_round` prepares `cand_prep_rem` ONCE and passes it to `eval_cumulative_fidelity`
    prepped_for_cand: list = []
    fid_preps_seen: list = []
    good_ref: dict = {}
    orig_prep = interp.prepare_listing
    orig_eval_fid = ckpt.eval_cumulative_fidelity

    def _spy_prep(listing_arg, *a, **kw):
        pl = orig_prep(listing_arg, *a, **kw)
        if listing_arg is good_ref.get("lst"):
            prepped_for_cand.append(pl)
        return pl

    def _spy_eval_fid(*a, **kw):
        if kw.get("compute_program_dof") is False:
            fid_preps_seen.append(kw.get("prepared_rem"))
        return orig_eval_fid(*a, **kw)

    def _good_simplify(listing, *_a, **_kw):
        good = copy.deepcopy(listing)
        good.reads = good.reads * 1.0001
        good_ref["lst"] = good
        return SimpleNamespace(
            listing=good,
            report={"raw": {"units": 4}, "simplified": {"units": 4}, "kl": 0.0, "tail_kl": 0.0},
            log=[],
        )

    captured_caches.clear()
    monkeypatch.setattr(simp_mod, "simplify", _good_simplify)
    monkeypatch.setattr(interp, "prepare_listing", _spy_prep)
    monkeypatch.setattr(ckpt, "eval_cumulative_fidelity", _spy_eval_fid)
    out_ok = peel.peel_active_discover(
        ckpt, x, cfg=pcfg, max_rounds=1, max_prompts_per_domain=0, simplify_between_rounds=True, verbose=False,
    )
    assert out_ok["rounds"][0]["simplify_round"]["accepted"] is True
    assert captured_caches[0].prep_rem is not None
    assert np.allclose(captured_caches[0].prep_rem.reads.cpu().numpy(), ckpt.remainder.reads)
    # `_run_guarded_simplify_round` passed its locally prepared `cand_prep_rem` into `eval_cumulative_fidelity`
    # and reused it into `disc_cache.prep_rem` without re-preparing inside the simplify round!
    assert len(fid_preps_seen) >= 1 and fid_preps_seen[-1] is prepped_for_cand[0]


def test_bridges_uses_public_readout_gram_for():
    """`_build_site_metric_factors` uses public `rs_lenses.readout_gram_for` without touching private `_gram_cache`."""
    from tga_algzoo.analysis import lens
    from tga_algzoo.decompile.peel.bridges import _build_site_metric_factors

    d, V, n = 40, 8, 4
    rng = np.random.default_rng(193)
    ly = asm.Layer(
        mixer="btga",
        q=rng.standard_normal((1, 4, d)).astype(np.float32) * 0.1,
        k=rng.standard_normal((1, 4, d)).astype(np.float32) * 0.1,
        B=np.eye(4, dtype=np.float32)[None],
        ov=rng.standard_normal((1, 4, 3, d)).astype(np.float32) * 0.2,
        mlp=rng.standard_normal((4, 3, d)).astype(np.float32) * 0.2,
        gamma=np.ones((1, 4), dtype=np.float32),
    )
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=4, mlp_dim=4, d=d, vocab=V, out=V,
        embed=rng.standard_normal((V, d)).astype(np.float32),
        pos=None, layers=[ly],
        reads=rng.standard_normal((V, d)).astype(np.float32),
    )
    x = torch.randint(0, V, (8, n), generator=torch.Generator().manual_seed(194))
    rs = lens.fit_rs_lenses(lst, x)
    called = {"n": 0}
    orig_fn = rs.readout_gram_for

    def _spy(W_U):
        called["n"] += 1
        return orig_fn(W_U)

    rs.readout_gram_for = _spy  # type: ignore[method-assign]
    fac = _build_site_metric_factors(lst, rs, 0, "attn", min_d=33)
    assert fac is not None and called["n"] == 1
    assert fac[0].shape == (d,) and fac[1].shape == (d, d)





