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


def test_peel_post_draft_r_refine_and_rd_cap(tmp_path):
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

    # Scale-invariant rate-distortion cap: λ = rd_mult * (max_cum_kl / total_live_units)
    base_cfg = peel.PeelConfig(max_cum_kl=0.50)
    assert abs(peel._effective_max_cum_tail_kl(base_cfg) - 5.0) < 1e-9
    assert abs(peel._effective_max_step_kl_inc(base_cfg) - 0.10) < 1e-9
    assert abs(peel._effective_probe_max_kl_inc(base_cfg) - 0.10) < 1e-9
    rd_1k = peel._effective_rd_cap_per_unit(base_cfg, 1000)
    rd_10k = peel._effective_rd_cap_per_unit(base_cfg, 10000)
    assert rd_1k is not None and rd_10k is not None
    assert abs(rd_1k - 10.0 * rd_10k) < 1e-12
    assert peel._effective_rd_cap_per_unit(peel.PeelConfig(max_cum_kl=0.50, rd_cap_mult=0.0), 1000) is None

    # End-to-end RD cap & `kl_frac` entropy scaling inside 4-layer `peel_loop` on CPU
    l4 = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=pos, layers=[_empty_btga(), _empty_btga(), _empty_btga(), l1], reads=reads,
    )
    ckpt4 = peel.DecompileCheckpoint(l4)
    res4 = peel.peel_loop(
        ckpt4, x[:16], layers_per_band=1, max_outer_rounds=1,
        cfg=peel.PeelConfig(
            max_cum_kl=0.10, max_cum_tail_kl=0.40,
            simplify_first=False, use_search=False, device="cpu", dtype=dt,
        ),
        device="cpu", dtype=dt,
    )
    b_recs_t1 = res4["sweeps"][0]["bands"]
    assert len(b_recs_t1) == 4
    # Every band receives full `max_cum_kl=0.10` with Pass-1 backbone `rd_cap_per_unit = 8 * (0.10 / 1)`!
    assert all(abs(r["band_max_cum_kl"] - 0.10) < 1e-9 for r in b_recs_t1)
    assert abs(b_recs_t1[0]["rd_cap_per_unit"] - 0.8) < 1e-6

    # Verify dimensionless `kl_frac` resolves `resolved_max_cum_kl == kl_frac * base_entropy` end-to-end!
    ckpt4_f = peel.DecompileCheckpoint(l4)
    res4_f = peel.peel_loop(
        ckpt4_f, x[:16], layers_per_band=2, max_outer_rounds=1,
        cfg=peel.PeelConfig(
            kl_frac=0.15, simplify_first=False, use_search=False, device="cpu", dtype=dt,
        ),
        device="cpu", dtype=dt,
    )
    assert "base_entropy" in res4_f and res4_f["base_entropy"] > 0.1
    assert abs(res4_f["resolved_max_cum_kl"] - 0.15 * res4_f["base_entropy"]) < 1e-4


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


def test_peel_max_cum_tail_kl_non_deadlock():
    """Post-simplify baseline tail KL exceeding `max_cum_tail_kl` must NOT deadlock Tier-1 commits
    or `_recalibrate_site_bridges`, and recalibration preserves merged W_old."""
    # 1. `_effective_tail_cap` non-deadlock floor
    assert peel._effective_tail_cap(0.25, 0.10) == 0.25
    assert abs(peel._effective_tail_cap(0.25, 0.90) - 0.95) < 1e-9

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
            max_commits_per_step=4, min_explained=0.5, max_cum_kl=-1.0,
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


def test_peel_wu_space_tok_proj_induction_and_roundtrip(tmp_path, monkeypatch):
    """Track 2A #1: `_fit_t1_tok_proj_bridges` tests BOTH `W_E` and `W_U` bases, selects `basis='W_U'`
    when an induction head writes in `W_U` (R-space) orthogonal to `W_E`, scores R² in `M_site`, and
    round-trips `basis='W_U'` identically through `save()` / `load()`."""
    from tga_algzoo import decompile as dec_mod

    d, V, n = 40, 256, 8  # d >= 33 so M_site weighting activates!
    rng = np.random.default_rng(1009)
    # Construct orthogonal S-space (`W_E` in dims 0..19) and R-space (`W_U` in dims 20..39)
    embed = np.zeros((V, d), dtype=np.float32)
    reads = np.zeros((V, d), dtype=np.float32)
    embed[:, :20] = (rng.normal(0, 1.0, (V, 20)) / np.sqrt(20.0)).astype(np.float32)
    reads[:, 20:] = (rng.normal(0, 1.0, (V, 20)) / np.sqrt(20.0)).astype(np.float32)

    # Layer 0: bTGA head whose 4 OV channels read W_E[:, 0:4] and write W_U[:, 20:24] at lag 0 (or copy in)
    # Specifically, make Q/K attend sharply to prev position (or self via uniform/pos) and have W_v map W_E -> W_U!
    # Cleanest exact test: embed also carries a small linear map to W_U[:, 20:24] in dims 16..19 (orthogonal to W_E[:, :16])
    # Wait: even cleaner — put `W_U[t, 20:24]` in `embed[t, 20:24]`? No, we want `cos(W_E, W_U) == 0`!
    # Build a 1-layer bTGA where `embed` has dim 0..19 (and dim 20..39 = 0), and an upstream-free linear map
    # cannot produce `W_U` from `W_E` unless W_v reads `W_E` and W_o writes `W_U`:
    # Let `W_U[t, 20:24] = W_E[t, 0:4] @ R_orth` where `W_E` lives strictly in dims `0..19` and `W_U` lives
    # strictly in dims `20..39` (so `W_E @ W_U.T == 0` identically, `cos(W_E[t], W_U[t]) == 0`!).
    # Wait: if `W_v` projects `W_E[t, 0:4]` and `W_o` writes into dims `20..23`, then the OV bank's output is
    # literally `W_U[copied_tok, 20:24]` while `U_v` lies in dims `0..3` and `U_o` lies in dims `20..23`!
    # Wait: if `W_E[t, 0:4] == W_U[t, 20:24]`, then `W_E[t] @ U_v` would ALSO predict it!
    # To match atto's real L15 induction head (where `W_E[t] @ U_v` has `r2 ≈ 0` while `W_U[t] @ U_o` has `r2 ≈ 1`!),
    # put `W_U[t, 20:24]` into a hidden residual channel produced by L0 or into `embed` dims `20:24` ONLY in `hyb_t1`
    # via a clean 2-layer model where `W_v` of L1 reads `W_U[t, 20:24]` (from L0's residual) while `W_E[t]` is pure S-space!
    embed = np.zeros((V, d), dtype=np.float32)
    embed[:, :16] = (rng.normal(0, 1.0, (V, 16)) / np.sqrt(16.0)).astype(np.float32)
    # Give `embed` dims 20..23 an independent copy of `reads[:, 20:24]`? No, that would make `W_E @ U_v` correlate with `W_U`!
    # Instead, let `W_E` have dims 0..19 purely random and `W_U` have dims 20..39 purely random (independent of `W_E`!),
    # and directly verify `_fit_t1_tok_proj_bridges` inside `peel_step` by supplying `hyb_run` whose L0 OV output writes
    # `W_U[in, 20:24]` along `L0 OV 0.0..0.3`'s `W_o` rows!
    reads = np.zeros((V, d), dtype=np.float32)
    reads[:, 20:] = (rng.normal(0, 1.0, (V, 20)) / np.sqrt(20.0)).astype(np.float32)
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 4, d), dtype=np.float32),
        k=np.zeros((1, 4, d), dtype=np.float32),
        B=np.eye(4, dtype=np.float32)[None],
        ov=np.zeros((1, 4, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 4), dtype=np.float32),
    )
    # W_v reads S-space dims 0..3; W_o writes R-space dims 20..23!
    for ci in range(4):
        ly0.ov[0, ci, 0, 0] = 0.0  # gate sigmoid(0) = 0.5
        ly0.ov[0, ci, 1, ci] = 1.0
        ly0.ov[0, ci, 2, 20 + ci] = 1.0

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=4, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly0], reads=reads,
    )
    x = torch.randint(0, V, (48, n), generator=torch.Generator().manual_seed(1013))
    x_np = x.numpy()
    # Ground-truth OV activations write `reads[in, 20:24]` (completely independent of `embed[in]`!)
    ov_wu = np.zeros((48, n, 4), dtype=np.float32)
    for ci in range(4):
        ov_wu[:, :, ci] = reads[x_np, 20 + ci]

    # 1. Verify `_eval_tok_proj_features` cleanly switches between `W_E` and `W_U`
    U_o = peel._extract_bank_Wo_basis(lst, ["L0 OV 0.0", "L0 OV 0.1", "L0 OV 0.2", "L0 OV 0.3"], r_max=4)
    assert U_o is not None and U_o.shape == (d, 4)
    sv_in = shrdlu.StreamVal(data=x.float(), kind="int", domain=V)
    f_we = peel._eval_tok_proj_features(sv_in, None, U_o, lst, x, basis="W_E")
    f_wu = peel._eval_tok_proj_features(sv_in, None, U_o, lst, x, basis="W_U")
    assert f_we is not None and f_wu is not None
    assert float(np.abs(f_we[..., :4]).max()) < 1e-6  # W_E is 0 in dims 20..23
    assert float(np.abs(f_wu[..., :4]).max()) > 0.1   # W_U is strongly active in dims 20..23

    # 2. Run `peel_step` with a provenance induction/copy entry whose OV activations equal `reads[in, 20:24]`
    ckpt = peel.DecompileCheckpoint(lst)
    fake_prog = dec_mod._make_program(
        lst, n,
        [["define", "ind-wu", "in"], dec_mod._hole_expr(["in"], ["vec", "out"])],
    )
    fake_dres = dec_mod.DecompileResult(
        program=fake_prog, text="",
        provenance=[{
            "name": "ind-wu", "kind": "copy",
            "units": ["L0 OV 0.0", "L0 OV 0.1", "L0 OV 0.2", "L0 OV 0.3"],
            "bank_dof": 120, "expr_dof": 2,
        }],
        rep_graph={}, hole_fraction=1.0, eval_agree=None, stats={},
    )
    orig_run_hybrid = ckpt.run_hybrid

    def _patched_run_hybrid(x_in, *args, **kwargs):
        r = orig_run_hybrid(x_in, *args, **kwargs)
        if not kwargs.get("logits_only", True) and int(x_in.shape[0]) == 48 and r.layers:
            r.layers[0]["ov"] = torch.as_tensor(ov_wu, device=r.layers[0]["ov"].device, dtype=r.layers[0]["ov"].dtype)
        return r

    monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: fake_dres)
    monkeypatch.setattr(ckpt, "run_hybrid", _patched_run_hybrid)
    # Disable `tok_scalar` preference or check that `tok_proj` selects `basis="W_U"` cleanly:
    # By giving `ov_wu` a non-isotropic per-channel scaling (e.g., [1.0, -2.0, 3.0, -0.5]) so 2-scalar `tok_scalar`
    # gets low R^2 while `tok_proj` with `basis="W_U"` gets R^2 ~= 1.0!
    ov_wu[:, :, 1] *= -2.0
    ov_wu[:, :, 2] *= 3.0
    ov_wu[:, :, 3] *= -0.5

    rec = peel.peel_step(
        ckpt, x,
        cfg=peel.PeelConfig(
            simplify_first=False, use_mechanistic=True, use_search=False,
            tier1_beat_mean_ablate=False, min_explained=0.50,
            max_cum_kl=2.0, max_cum_tail_kl=10.0, max_step_kl_inc=2.0,
            device="cpu", dtype=torch.float32,
        ),
        device="cpu", dtype=torch.float32,
    )
    assert "ind-wu" in rec["committed"], f"Expected W_U tok_proj circuit to commit, got {rec}"
    c_ind = ckpt.circuits[0]
    assert len(c_ind.bridges) == 1
    assert c_ind.bridges[0].feat_kind == "tok_proj"
    assert c_ind.bridges[0].basis == "W_U"
    assert c_ind.subspace_r2 > 0.90

    # 3. Verify `save()` / `load()` round-trips `basis='W_U'` and reproduces `run_hybrid` identically!
    monkeypatch.setattr(ckpt, "run_hybrid", orig_run_hybrid)
    lg_before = ckpt.run_hybrid(x[24:], device="cpu", dtype=torch.float32, logits_only=True).logits
    sdir = ckpt.save(tmp_path / "wu_tok_proj_ckpt", write_etaoin=False)
    loaded = peel.DecompileCheckpoint.load(sdir, orig=lst)
    assert loaded.circuits[0].bridges[0].basis == "W_U"
    lg_after = loaded.run_hybrid(x[24:], device="cpu", dtype=torch.float32, logits_only=True).logits
    assert torch.allclose(lg_before, lg_after, atol=1e-6)


def test_peel_r_refine_non_final_layer_site_bridge_and_roundtrip(tmp_path, monkeypatch):
    """Track 2A #2: `r-refine` on intermediate late layer `sl < L - 1` (`L1` in a 3-layer model) is
    peeled directly at `(1, 'mlp')`, preserves causal fidelity through `L2`, and round-trips cleanly."""
    from tga_algzoo import decompile as dec_mod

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

    # 3-layer model (L=3):
    #   L0: passthrough
    #   L1 MLP 0 (sl=1 < L-1=2!): fires when draft top-1 == 1, writes dim 6
    #   L2 MLP 0: reads dim 6 (downstream consumer of L1 MLP 0!) and writes dim 2 to boost class 2!
    l0 = _empty_btga()
    l1 = _empty_btga()
    l1.mlp[0, 0, 1] = 4.0
    l1.mlp[0, 1, 1] = 4.0
    l1.mlp[0, 2, 6] = 1.8
    l2 = _empty_btga()
    l2.mlp[0, 0, 6] = 3.0
    l2.mlp[0, 1, 6] = 3.0
    l2.mlp[0, 2, 2] = 1.5
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 2.0

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=pos, layers=[l0, l1, l2], reads=reads,
    )
    x = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(1021))
    ckpt = peel.DecompileCheckpoint(lst)
    v4_rr = ["vote", ["=", "top", 1], ["vec", 2], 1.5]
    fake_prog = dec_mod._make_program(
        lst, n,
        [
            ["define", "draft", dec_mod._hole_expr(["in"], ["vec", "out"])],
            ["define", "top", ["argmax", "draft"]],
            ["->", "draft", ["+", v4_rr]],
        ],
    )
    fake_dres = dec_mod.DecompileResult(
        program=fake_prog, text="",
        provenance=[{
            "name": "ref-l1", "kind": "r-refine", "score_expr": v4_rr,
            "units": ["L1 MLP 0"], "bank_dof": 24, "expr_dof": shrdlu.expr_dof(v4_rr),
            "metrics": {"draft_trig": [1], "targets": [2], "pol": "boost"},
        }],
        rep_graph={}, hole_fraction=1.0, eval_agree=None, stats={},
    )
    monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: fake_dres)

    rec = peel.peel_step(
        ckpt, x,
        layer_range=(1, 2),
        cfg=peel.PeelConfig(
            simplify_first=False, use_mechanistic=True, use_search=False,
            min_explained=0.50, max_cum_kl=0.05, max_cum_tail_kl=0.10,
            device="cpu", dtype=torch.float32,
        ),
        device="cpu", dtype=torch.float32,
    )
    assert "ref-l1" in rec["committed"], f"L1 r-refine should commit, got {rec}"
    assert rec["cum_kl"] < 1e-3
    assert ckpt.remainder_units == 1  # L1 MLP 0 zeroed, L2 MLP 0 still live!
    c_rr = ckpt.circuits[0]
    assert c_rr.kind == "r-refine"
    assert len(c_rr.bridges) == 1 and c_rr.bridges[0].layer == 1 and c_rr.bridges[0].sublayer == "mlp"

    # Verify `run_hybrid` matches original logits on brand-new inputs AND round-trips through `save()`/`load()`!
    x_new = torch.randint(0, V, (16, n), generator=torch.Generator().manual_seed(1031))
    lg_orig = asm.interpret(lst, x_new, device="cpu", dtype=torch.float32).logits
    lg_hyb = ckpt.run_hybrid(x_new, device="cpu", dtype=torch.float32, logits_only=True).logits
    assert torch.allclose(lg_hyb, lg_orig, atol=2e-3)

    sdir = ckpt.save(tmp_path / "l1_r_refine_ckpt", write_etaoin=False)
    loaded = peel.DecompileCheckpoint.load(sdir, orig=lst)
    lg_re = loaded.run_hybrid(x_new, device="cpu", dtype=torch.float32, logits_only=True).logits
    assert torch.allclose(lg_re, lg_hyb, atol=1e-6)
    txt = loaded.format_program(simplify=True)
    assert "(define top (argmax draft))" in txt and "(vote (= top 1) (vec 2) 1.5)" in txt


def test_peel_unified_min_explained_kl_frac_and_rate_distortion_cap():
    """Unified 3-knob config & rate-distortion cap:
      1. `min_explained` consistently derives Tier-1/Tier-2/backbone/subspace/recruit R² floors,
         mean-ablation beat ratios, and weight-space double-gate causal necessity ratio.
      2. `kl_frac` scales `max_cum_kl` cleanly from base output entropy `H(p_orig)`.
      3. Rate-distortion cap `λ = rd_mult * (max_cum_kl / total_live_units)` rejects a 1-unit budget
         hog at a given ΔKL while accepting a multi-unit bank at the exact same total ΔKL!
    """
    import math
    from types import SimpleNamespace
    import pytest
    from tga_algzoo.decompile import ledger as ledger_mod
    from tga_algzoo.decompile.peel import commit as commit_mod

    # 0. `DecompileConfig` derives tail & simplify budgets cleanly from `max_causal_kl`
    dcfg_def = ledger_mod.DecompileConfig()
    assert abs(float(dcfg_def.max_causal_tail_kl) - 1.0) < 1e-6
    assert abs(float(dcfg_def.simplify_max_kl) - 0.025) < 1e-6
    assert abs(float(dcfg_def.simplify_max_tail_kl) - 0.20) < 1e-6
    dcfg_hi = ledger_mod.DecompileConfig(max_causal_kl=0.54)
    assert abs(float(dcfg_hi.max_causal_tail_kl) - 3.0) < 1e-5
    dcfg_lo = ledger_mod.DecompileConfig(max_causal_kl=0.05)
    assert float(dcfg_lo.simplify_max_kl) < 0.01 and float(dcfg_lo.max_causal_tail_kl) < 0.30

    # 1. Unified derivation from `min_explained`
    cfg_def = peel.PeelConfig()  # min_explained=0.15
    assert abs(peel._effective_tier1_r2(cfg_def) - 0.15) < 1e-9
    assert abs(peel._effective_search_r2(cfg_def) - 0.45) < 1e-9
    assert abs(peel._effective_backbone_r2(cfg_def) - 0.50) < 1e-9
    assert abs(peel._effective_subspace_r2(cfg_def) - 0.55) < 1e-9
    assert peel._effective_recruit_r2(cfg_def) == pytest.approx((0.35, 0.30))
    assert peel._effective_ma_ratios(0.15) == pytest.approx((0.90, 0.95, 0.98))
    assert peel._effective_ws_min_explained(0.15) == pytest.approx(1.0 / 3.0)
    # Tightening `min_explained=0.30` monotonically tightens every derived bar!
    cfg_hi = peel.PeelConfig(min_explained=0.30)
    assert peel._effective_search_r2(cfg_hi) > peel._effective_search_r2(cfg_def)
    assert peel._effective_backbone_r2(cfg_hi) > peel._effective_backbone_r2(cfg_def)
    assert peel._effective_subspace_r2(cfg_hi) > peel._effective_subspace_r2(cfg_def)
    assert peel._effective_ma_ratios(0.30)[0] < peel._effective_ma_ratios(0.15)[0]
    assert peel._effective_ws_min_explained(0.30) == pytest.approx(0.60)

    # Verify `_check_mean_ablate_beat` tightens smoothly with `min_explained`
    B, T, V = 4, 8, 6
    base = torch.zeros((B, T, V), dtype=torch.float32)
    base_lse = peel._precompute_lse(base)
    mean_lg = base.clone()
    mean_lg[:, :, 0] = 2.0  # kl_mean ≈ 0.36 globally
    cand_weak = base.clone()
    cand_weak[:, :, 0] = 1.75  # kl_sym / kl_mean ≈ 0.76 (passes min_explained=0.15 -> 0.95, fails 0.90 -> 0.70!)
    cand_strong = base.clone()
    cand_strong[:, :, 0] = 1.2  # kl_sym / kl_mean ≈ 0.36 (passes both!)

    ok_w_lo, ks_w, km_w = peel._check_mean_ablate_beat(
        cand_weak, mean_lg, use_hidden_kl=False, prepared_rem=None, pos_mask_val=None,
        active_mask_val=None, hyb_logits_val=base, hyb_lse_val=base_lse,
        hyb_ent_val=None, hyb_expw_val=None, min_explained=0.15,
    )
    ok_w_hi, _, _ = peel._check_mean_ablate_beat(
        cand_weak, mean_lg, use_hidden_kl=False, prepared_rem=None, pos_mask_val=None,
        active_mask_val=None, hyb_logits_val=base, hyb_lse_val=base_lse,
        hyb_ent_val=None, hyb_expw_val=None, min_explained=0.90,
    )
    ok_s_hi, _, _ = peel._check_mean_ablate_beat(
        cand_strong, mean_lg, use_hidden_kl=False, prepared_rem=None, pos_mask_val=None,
        active_mask_val=None, hyb_logits_val=base, hyb_lse_val=base_lse,
        hyb_ent_val=None, hyb_expw_val=None, min_explained=0.90,
    )
    assert 0.70 < (ks_w / km_w) < 0.95
    assert ok_w_lo is True and ok_w_hi is False and ok_s_hi is True

    # 2. `kl_frac` scales `max_cum_kl` from exact base output entropy `H(p_orig)`
    # Uniform over V=6 -> H = ln(6) ≈ 1.79176 nats
    orig_mock = SimpleNamespace(out=V)
    rcfg, h_ent = peel._resolve_kl_budget_from_entropy(
        peel.PeelConfig(kl_frac=0.15), orig_mock, orig_logits_val=base, orig_lse_val=base_lse,
    )
    assert h_ent is not None and abs(h_ent - math.log(V)) < 1e-5
    assert abs(rcfg.max_cum_kl - 0.15 * math.log(V)) < 1e-5 and rcfg.kl_frac is None

    # 3. Scale-invariant rate-distortion cap in `_eval_cum_and_split_kl`
    # Fake a 10,000-unit model with max_cum_kl=0.50 and rd_cap_mult=32 -> λ = 0.0016 nats/unit.
    # Perturb logits so ΔKL ≈ 0.012 nats (well below max_step_kl_inc=0.10 and max_cum_kl=0.50):
    #   - 1-unit commit: cap = 0.0016 < 0.012 -> REJECTED!
    #   - 16-unit bank:  cap = 0.0256 > 0.012 -> ACCEPTED!
    ckpt_mock = SimpleNamespace(orig=SimpleNamespace(out=V), live_after_simplify_units=10000)
    cand_rd = base.clone()
    cand_rd[:, :, 0] = 0.40  # ΔKL ≈ 0.012 nats
    cfg_rd = peel.PeelConfig(max_cum_kl=0.50)
    ok_1u, kl_rd, _, _, _, _, _, _ = commit_mod._eval_cum_and_split_kl(
        ckpt_mock, cand_rd, base, cfg_rd,
        use_hidden_kl=False, pos_mask_val=None, prepared_rem=None,
        orig_lse_val=base_lse, orig_ent_val=None, orig_expw_val=None,
        k_b=1, cur_cum_kl=0.0, cur_cum_tail_kl=0.0, batch_eff_units=1.0,
    )
    ok_16u, _, _, _, _, _, _, _ = commit_mod._eval_cum_and_split_kl(
        ckpt_mock, cand_rd, base, cfg_rd,
        use_hidden_kl=False, pos_mask_val=None, prepared_rem=None,
        orig_lse_val=base_lse, orig_ent_val=None, orig_expw_val=None,
        k_b=1, cur_cum_kl=0.0, cur_cum_tail_kl=0.0, batch_eff_units=16.0,
    )
    assert 0.002 < kl_rd < 0.025
    assert ok_1u is False and ok_16u is True


def test_peel_multibranch_union_aggregation_before_zeroing(monkeypatch):
    """Track 2A #3b: Multiple disjoint `poly-branch` proposals targeting the SAME unit are aggregated
    into ONE unified `(or ...)` / `(cond ...)` candidate BEFORE zeroing the unit."""
    from tga_algzoo import decompile as dec_mod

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
    # ONE polysemantic unit `L0 MLP 0` firing on BOTH `in == 1` (positive) AND `in == 2` (different amplitude!)
    ly.mlp[0, 0, 1] = 3.0
    ly.mlp[0, 1, 1] = 3.0
    ly.mlp[0, 0, 2] = 5.0
    ly.mlp[0, 1, 2] = 5.0
    ly.mlp[0, 2, 6] = 1.5
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 1.5
    reads[3, 6] = 2.0

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly], reads=reads,
    )
    x = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(1039))
    ckpt = peel.DecompileCheckpoint(lst)

    fake_prog = dec_mod._make_program(
        lst, n,
        [
            ["define", "br-tok1", ["=", "in", 1]],
            ["define", "br-tok2", ["=", "in", 2]],
            dec_mod._hole_expr(["in"], ["vec", "out"]),
        ],
    )
    fake_dres = dec_mod.DecompileResult(
        program=fake_prog, text="",
        provenance=[
            {"name": "br-tok1", "kind": "poly-branch", "units": ["L0 MLP 0"], "bank_dof": 24, "expr_dof": 2},
            {"name": "br-tok2", "kind": "poly-branch", "units": ["L0 MLP 0"], "bank_dof": 24, "expr_dof": 2},
        ],
        rep_graph={}, hole_fraction=1.0, eval_agree=None, stats={},
    )
    monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: fake_dres)

    rec = peel.peel_step(
        ckpt, x,
        cfg=peel.PeelConfig(
            simplify_first=False, use_mechanistic=True, use_search=False,
            min_explained=0.15, max_cum_kl=0.02, max_cum_tail_kl=0.05,
            device="cpu", dtype=torch.float32,
        ),
        device="cpu", dtype=torch.float32,
    )
    assert ckpt.remainder_units == 0
    assert len(ckpt.circuits) == 1
    c_u = ckpt.circuits[0]
    assert isinstance(c_u.expr, list) and c_u.expr[0] in ("cond", "or"), f"Expected unified cond/or, got {c_u.expr}"
    assert c_u.subspace_r2 > 0.95
    assert rec["cum_kl"] < 1e-4
    # Verify unified program passes strict v4 checker and linter!
    prog_u = ckpt.build_program(simplify=True)
    assert shrdlu.check_program(prog_u) == []


def test_peel_stream_fitted_rare_bridge_and_band_rare_packing(monkeypatch):
    """Track 2A #4: Rare-on-`x_tr` candidate refits its `SiteBridge` on stratified `x_stream` docs,
    verifies on BOTH `x_strat_val` and general prose `x_va`, and `_pack_band_rare_batches` packs
    multi-layer bands cleanly without O(layers_per_band) redundant passes."""
    from tga_algzoo import decompile as dec_mod
    from tga_algzoo.analysis import stream_mine
    from tga_algzoo.decompile.peel.loop import _pack_band_rare_batches

    d, V, n = 16, 16, 8
    embed = np.eye(V, d, dtype=np.float32)
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    ly0.mlp[0, 0, 15] = 4.0
    ly0.mlp[0, 1, 15] = 4.0
    ly0.mlp[0, 2, 14] = 2.5
    ly1 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    reads = np.eye(V, d, dtype=np.float32) * 2.0
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly0, ly1], reads=reads,
    )
    g = torch.Generator().manual_seed(1049)
    # General prose `x_gen`: token 15 NEVER fires in `x_gen[:16]` (0 active tokens in x_tr!), fires twice in x_va!
    x_gen = torch.randint(0, 15, (32, n), generator=g)
    x_gen[18, 3] = 15
    x_gen[25, 5] = 15
    # Streaming corpus `x_stream`: token 15 fires across 12 docs (~1.5% fire rate)
    x_stream = torch.randint(0, 15, (96, n), generator=g)
    for di in range(12):
        x_stream[di * 7, (di % (n - 1)) + 1] = 15

    st = stream_mine.mine_streaming_corpus(lst, x_stream, device="cpu", dtype=torch.float32)
    # Verify `_pack_band_rare_batches` packs multi-layer band (0, 2) cleanly in 1 batch!
    band_batches = _pack_band_rare_batches(
        x_stream, st, lst, 0, 2, max_fire_rate=0.05, batch_docs=32, max_batches=2, seed=0,
    )
    assert len(band_batches) == 1
    assert "L0 MLP 0" in band_batches[0][0]

    # Now verify `peel_step(..., x_stream=x_stream, stream_stats=st)` rescues `L0 MLP 0` even though
    # `x_tr` has ZERO firings of token 15 (would previously fail with r2=0.0)!
    ckpt = peel.DecompileCheckpoint(lst)
    fake_prog = dec_mod._make_program(
        lst, n,
        [["define", "rare-tok15", ["=", "in", 15]], dec_mod._hole_expr(["in"], ["vec", "out"])],
    )
    fake_dres = dec_mod.DecompileResult(
        program=fake_prog, text="",
        provenance=[{
            "name": "rare-tok15", "kind": "mlp-feature",
            "units": ["L0 MLP 0"], "bank_dof": 48, "expr_dof": 2,
        }],
        rep_graph={}, hole_fraction=1.0, eval_agree=None, stats={},
    )
    monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: fake_dres)

    rec = peel.peel_step(
        ckpt, x_gen, x_stream=x_stream, stream_stats=st,
        cfg=peel.PeelConfig(
            simplify_first=False, use_mechanistic=True, use_search=False,
            rare_bridge_min_tr_active=16, min_explained=0.50,
            max_cum_kl=0.05, max_cum_tail_kl=0.20,
            device="cpu", dtype=torch.float32,
        ),
        device="cpu", dtype=torch.float32,
    )
    assert "rare-tok15" in rec["committed"], f"Stream-fitted rare bridge should rescue L0 MLP 0, got {rec}"
    assert ckpt.remainder_units == 0
    assert rec["cum_kl"] < 1e-4
    # Verify bridge is accurate on BOTH general prose AND stratified active docs!
    fid_active = ckpt.eval_cumulative_fidelity(x_stream[:24], device="cpu", dtype=torch.float32)
    assert fid_active["cum_kl"] < 1e-3


def test_peel_with_probes_relative_probe_kl_and_tight_simplify_defaults(monkeypatch):
    """Track 2A #5 & #6: `peel_with_probes` gates OOD probes by relative `ΔKL` vs `probe_base_kl`
    while strictly enforcing `max_cum_kl` on general-prose `x_guard`, and `_effective_simplify_budgets`
    caps default `simplify_max_kl` at `min(0.015, 0.10 * max_cum_kl)` while preserving explicit overrides."""
    from tga_algzoo import decompile as dec_mod

    # Part 1: Track 2A #6 — tight default `simp_r0` budgets & explicit override preservation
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
    # Probe-specific unit firing on OOD token 5 (absent in general prose!)
    ly.mlp[0, 0, 5] = 4.0
    ly.mlp[0, 1, 5] = 4.0
    ly.mlp[0, 2, 6] = 2.0
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 2.0
    reads[4, 6] = 3.0
    orig = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly], reads=reads,
    )
    orig_lm_mock = copy.copy(orig)
    orig_lm_mock.out = 4096
    sk_025, st_025 = peel._effective_simplify_budgets(peel.PeelConfig(max_cum_kl=0.25, max_cum_tail_kl=0.75), orig_lm_mock)
    sk_010, _ = peel._effective_simplify_budgets(peel.PeelConfig(max_cum_kl=0.10, max_cum_tail_kl=0.75), orig_lm_mock)
    sk_ovr, st_ovr = peel._effective_simplify_budgets(
        peel.PeelConfig(max_cum_kl=0.25, simplify_max_kl=0.04, simplify_max_tail_kl=0.30), orig_lm_mock,
    )
    assert abs(sk_025 - 0.015) < 1e-9 and abs(st_025 - 0.15) < 1e-9
    assert abs(sk_010 - 0.010) < 1e-9
    assert abs(sk_ovr - 0.04) < 1e-9 and abs(st_ovr - 0.30) < 1e-9

    # Part 2: Track 2A #5 — `peel_with_probes` with high OOD `probe_base_kl > max_cum_kl` but low `guard_kl`!
    # General prose uses tokens 0..3; OOD `code` probe uses tokens 4..5.
    # Perturb `rem.reads[4, 4]` so `probe_base_kl` on `x_code` starts > 0.25 (> max_cum_kl=0.10!),
    # while `guard_kl` on `x_gen` is ~0.0 (< 0.10)!
    rem = copy.deepcopy(orig)
    rem.reads[4, 4] = -1.5
    g = torch.Generator().manual_seed(1061)
    x_gen = torch.randint(0, 4, (16, n), generator=g)
    x_code = torch.randint(4, 6, (16, n), generator=g)

    ckpt = peel.DecompileCheckpoint(orig, remainder=rem)
    fid_gen0 = ckpt.eval_cumulative_fidelity(x_gen[8:], device="cpu", dtype=torch.float32)
    fid_code0 = ckpt.eval_cumulative_fidelity(x_code[8:], device="cpu", dtype=torch.float32)
    assert fid_gen0["cum_kl"] < 0.05
    assert fid_code0["cum_kl"] > 0.20, f"Expected high OOD baseline KL > 0.20, got {fid_code0['cum_kl']}"

    fake_prog = dec_mod._make_program(
        orig, n,
        [["define", "code-tok5", ["=", "in", 5]], dec_mod._hole_expr(["in"], ["vec", "out"])],
    )
    fake_dres = dec_mod.DecompileResult(
        program=fake_prog, text="",
        provenance=[{
            "name": "code-tok5", "kind": "mlp-feature",
            "units": ["L0 MLP 0"], "bank_dof": 24, "expr_dof": 2,
        }],
        rep_graph={}, hole_fraction=1.0, eval_agree=None, stats={},
    )
    monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: fake_dres)

    out = peel.peel_with_probes(
        ckpt, x_gen, {"code": x_code},
        layers_per_band=1, max_general_guard=8,
        cfg=peel.PeelConfig(
            simplify_first=False, use_mechanistic=True, use_search=False,
            max_cum_kl=0.10, max_cum_tail_kl=0.25, probe_max_kl_inc=0.05,
            device="cpu", dtype=torch.float32,
        ),
        device="cpu", dtype=torch.float32,
    )
    assert out["domains"]["code"]["rolled_back"] is False
    assert "code-tok5" in out["domains"]["code"]["committed"], f"OOD probe commit was falsely killed: {out['domains']['code']}"
    assert ckpt.remainder_units == 0
    assert out["final_general"]["cum_kl"] <= 0.10
    band0 = out["domains"]["code"]["bands"][0]
    assert band0["probe_base_kl"] > 0.20
    assert band0["guard_kl"] <= 0.10
    assert band0["probe_kl"] <= band0["probe_base_kl"] + 0.05 + 1e-5


def test_site_r_refine_no_double_inject_next_band_and_single_pass(tmp_path):
    """Audit P0 #1 & Perf #8:
    - `_base_inject_cache` stays strictly pre-draft only (zero 2x double-injection after committing site-level `r-refine`).
    - `_build_ckpt_seed_streams_and_inject` merges committed site-level `r-refine` deltas (zero 0x drop on next band).
    - `_build_cand_extra_inject_and_post` includes earlier committed site-level `r-refine` deltas.
    - Single-pass `O(L)` `_eval_site_r_refine_injects` across multiple sites matches sequential reference forwards,
      and `save()`/`load()` shares deduplicated `R_site` `proj` arrays."""
    from tga_algzoo.decompile.peel.commit import (
        _CommitBatchState,
        _PeelCache,
        _Tier1Candidate,
        _build_cand_extra_inject_and_post,
        _commit_circuit_if_cum_ok,
        _commit_circuits_batched,
    )

    d, V, n = 8, 6, 5
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0

    def _mk_layer(src_dim: int, dst_dim: int, w_val: float) -> asm.Layer:
        ly = asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )
        ly.mlp[0, 0, src_dim] = 4.0
        ly.mlp[0, 1, src_dim] = 4.0
        ly.mlp[0, 2, dst_dim] = w_val
        return ly

    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 2.0
    reads[4, 6] = 2.5
    reads[5, 7] = 2.5
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[_mk_layer(1, 6, 1.5), _mk_layer(2, 7, 1.5), _mk_layer(3, 6, 0.5)],
        reads=reads,
    )
    x = torch.randint(0, V, (12, n), generator=torch.Generator().manual_seed(2026))
    x_val = x[6:]
    orig_logits_val = interp.interpret(lst, x_val, dtype=torch.float32, device="cpu", logits_only=True).logits
    orig_lse_val = torch.logsumexp(orig_logits_val.float(), dim=-1)

    ckpt = peel.DecompileCheckpoint(lst)
    # Commit a tiny pre-draft circuit & warm `_base_inject_cache` BEFORE committing site-level r-refine circuits!
    W_pre = np.zeros((1, d), dtype=np.float32)
    W_pre[0, 6] = 0.05
    ckpt.commit_circuit(peel.PeeledCircuit(
        name="pre-c", kind="predicate", expr=["=", "in", 0], def_head="define",
        units=[], bridges=[peel.SiteBridge(layer=0, sublayer="attn", feat_kind="scalar", domain=2, W=W_pre, b=np.zeros(d, dtype=np.float32))],
        bank_dof=8, expr_dof=2, round_added=1, source="mechanistic",
    ))
    _ = ckpt.run_hybrid(x_val, device="cpu", dtype=torch.float32, logits_only=True)
    assert len(ckpt._base_inject_cache) >= 1

    # Shared `R_site` projection matrix (used by BOTH L0 and L1 site-rr bridges to test deduplication!)
    R_shared = np.eye(d, dtype=np.float32)
    W0 = np.zeros((1, d), dtype=np.float32)
    W0[0, 6] = 1.8
    W1 = np.zeros((1, d), dtype=np.float32)
    W1[0, 7] = 1.6
    c0 = peel.PeeledCircuit(
        name="rr-L0", kind="r-refine",
        expr=["vote", ["=", "top", 1], ["vec", 4], 1.0],
        def_head="define", units=["L0 MLP 0"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=W0, b=np.zeros(d, dtype=np.float32), proj=R_shared.copy())],
        bank_dof=24, expr_dof=3, round_added=1, source="mechanistic",
        score_exprs=[["vote", ["=", "top", 1], ["vec", 4], 1.0]],
        draft_trig=[1],
    )
    c1 = peel.PeeledCircuit(
        name="rr-L1", kind="r-refine",
        expr=["vote", ["=", "top", 2], ["vec", 5], 1.0],
        def_head="define", units=["L1 MLP 0"],
        bridges=[peel.SiteBridge(layer=1, sublayer="mlp", feat_kind="scalar", domain=2, W=W1, b=np.zeros(d, dtype=np.float32), proj=R_shared.copy())],
        bank_dof=24, expr_dof=3, round_added=1, source="mechanistic",
        score_exprs=[["vote", ["=", "top", 2], ["vec", 5], 1.0]],
        draft_trig=[2],
    )
    pcfg = peel.PeelConfig(max_cum_kl=5.0, max_cum_tail_kl=10.0, max_step_kl_inc=5.0, device="cpu", dtype=torch.float32)
    prep_rem = interp.prepare_listing(ckpt.remainder, torch.device("cpu"), torch.float32, logits_only=False)

    # Commit c0 via `_commit_circuit_if_cum_ok`
    ok0, kl0, tail0, _ = _commit_circuit_if_cum_ok(
        ckpt, c0, x_val, orig_logits_val, pcfg,
        device=torch.device("cpu"), dtype=torch.float32,
        cur_cum_kl=0.0, orig_lse_val=orig_lse_val, prepared_rem=prep_rem,
    )
    assert ok0
    # `_base_inject_cache` must STILL have NO `(0, "mlp")` site-rr delta baked into it!
    for _, ent in ckpt._base_inject_cache.items():
        assert (0, "mlp") not in ent[6], "Site-level r-refine leaked into _base_inject_cache!"

    # Commit c1 via `_commit_circuits_batched`
    hyb_after0 = ckpt.run_hybrid(x_val, device="cpu", dtype=torch.float32, logits_only=True).logits
    st_b = _CommitBatchState(
        cur_kl=kl0,
        last_commit_fid=(kl0, tail0, None),
        hyb_logits_val_cur=hyb_after0,
        hyb_hidden_val_cur=None,
        hyb_lse_val_cur=torch.logsumexp(hyb_after0.float(), dim=-1),
        hyb_ent_val_cur=None,
        hyb_expw_val_cur=None,
        hyb_ref_stale=False,
        band_dirty_layer=None,
        used_nms={"pre-c", "rr-L0"},
        committed=[],
        cur_tail_kl=tail0,
    )
    tc1 = _Tier1Candidate(
        cand=c1, nm_orig="rr-L1", feats_all=np.zeros((12, n, 1)),
        feats_val=None, mean_inj=None, active_mask_val=None, r2_va=0.99, deps=set(),
        is_site_r_refine=True,
    )
    _commit_circuits_batched(
        ckpt, [tc1], st_b, x_val, orig_logits_val, pcfg,
        use_guard=False, use_hidden_kl=False, pos_mask_val=None,
        prepared_rem=prep_rem, orig_lse_val=orig_lse_val,
        orig_ent_val=None, orig_expw_val=None, base_val_segments=None,
        ensure_ev_val_env=lambda: {}, cache=_PeelCache(), encode_token=None,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    assert "rr-L1" in st_b.committed
    for _, ent in ckpt._base_inject_cache.items():
        assert (0, "mlp") not in ent[6] and (1, "mlp") not in ent[6]

    # Warm-cache `run_hybrid` MUST match fresh-cache `run_hybrid` (proving ZERO 2x double-injection!)
    warm_logits = ckpt.run_hybrid(x_val, device="cpu", dtype=torch.float32, logits_only=True).logits
    ckpt._base_inject_cache.clear()
    ckpt._site_rr_inject_cache.clear()
    fresh_logits = ckpt.run_hybrid(x_val, device="cpu", dtype=torch.float32, logits_only=True).logits
    assert torch.allclose(warm_logits, fresh_logits, atol=1e-6), (
        f"Double-injection detected! max diff={(warm_logits - fresh_logits).abs().max().item()}"
    )

    # `_build_ckpt_seed_streams_and_inject` MUST include both `(0, "mlp")` and `(1, "mlp")` site-rr deltas!
    _, seed_inj = peel._build_ckpt_seed_streams_and_inject(ckpt, x_val, device=torch.device("cpu"), dtype=torch.float32)
    assert (0, "mlp") in seed_inj and (1, "mlp") in seed_inj
    assert float(seed_inj[(0, "mlp")].abs().max().item()) > 0.5
    assert float(seed_inj[(1, "mlp")].abs().max().item()) > 0.5

    # Single-pass `O(L)` `_eval_site_r_refine_injects` across L0 & L1 must match sequential reference forwards!
    rr_multi = ckpt._eval_site_r_refine_injects(
        x_val, [c0, c1], device=torch.device("cpu"), dtype=torch.float32,
        inj_dev=torch.device("cpu"), inj_dt=torch.float32, use_cache=False,
    )
    rr_step0 = ckpt._eval_site_r_refine_injects(
        x_val, [c0], device=torch.device("cpu"), dtype=torch.float32,
        inj_dev=torch.device("cpu"), inj_dt=torch.float32, use_cache=False,
    )
    rr_step1 = ckpt._eval_site_r_refine_injects(
        x_val, [c1], base_inject=rr_step0, device=torch.device("cpu"), dtype=torch.float32,
        inj_dev=torch.device("cpu"), inj_dt=torch.float32, use_cache=False,
    )
    assert torch.allclose(rr_multi[(0, "mlp")], rr_step0[(0, "mlp")], atol=1e-5)
    assert torch.allclose(rr_multi[(1, "mlp")], rr_step1[(1, "mlp")], atol=1e-5)

    # `_build_cand_extra_inject_and_post` for an L2 candidate must include earlier committed site-rr deltas!
    c2 = peel.PeeledCircuit(
        name="rr-L2", kind="r-refine",
        expr=["vote", ["=", "top", 3], ["vec", 4], 1.0],
        def_head="define", units=["L2 MLP 0"],
        bridges=[peel.SiteBridge(layer=2, sublayer="mlp", feat_kind="scalar", domain=2, W=W0, b=np.zeros(d, dtype=np.float32), proj=None)],
        bank_dof=24, expr_dof=3, round_added=1, source="mechanistic",
        score_exprs=[["vote", ["=", "top", 3], ["vec", 4], 1.0]],
        draft_trig=[3],
    )
    ex_inj_c2, _, _ = _build_cand_extra_inject_and_post(
        ckpt, c2, x_val, pcfg,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    assert (2, "mlp") in ex_inj_c2
    # Compare against explicitly passing `base_inject` = pre-draft + rr_multi!
    _, pre_base_inj = ckpt._get_cached_env_and_inject(x_val, inj_dev=torch.device("cpu"), inj_dt=torch.float32)
    comb_base = dict(pre_base_inj)
    for k_m, v_m in rr_multi.items():
        comb_base[k_m] = v_m if k_m not in comb_base else (comb_base[k_m] + v_m)
    rr_c2_ref = ckpt._eval_site_r_refine_injects(
        x_val, [c2], base_inject=comb_base, device=torch.device("cpu"), dtype=torch.float32,
        inj_dev=torch.device("cpu"), inj_dt=torch.float32, use_cache=False,
    )
    assert torch.allclose(ex_inj_c2[(2, "mlp")], rr_c2_ref[(2, "mlp")], atol=1e-5)

    # `save()` / `load()` deduplicates identical `proj` matrices in memory!
    save_dir = tmp_path / "ckpt_rr_dedup"
    ckpt.save(save_dir)
    loaded = peel.DecompileCheckpoint.load(save_dir)
    rr_loaded = [c for c in loaded.circuits if c.kind == "r-refine"]
    assert len(rr_loaded) == 2
    assert rr_loaded[0].bridges[0].proj is rr_loaded[1].bridges[0].proj
    loaded_logits = loaded.run_hybrid(x_val, device="cpu", dtype=torch.float32, logits_only=True).logits
    assert torch.allclose(fresh_logits, loaded_logits, atol=1e-6)


def test_r_confidence_end_to_end_commit_build_save_load(monkeypatch, tmp_path):
    """Audit P0 #2: `r-confidence` (`draft-margin` & Action 3 `(* draft (if (< draft-margin tau) ...))`)
    lifts cleanly in `peel_step`, emits `(define draft-margin ...)` in `build_program` with 0 lint errors,
    and roundtrips `draft_margin_pred` through `save()`/`load()` with identical `run_hybrid` logits."""
    from tga_algzoo import decompile as dec_mod

    d, V, n = 8, 6, 6
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    # Tokens 0, 1 have a small draft margin (reads give ~2.2 vs ~1.9 -> margin ~0.3 < 1.0);
    # Tokens 2..5 have a large draft margin (~4.0 vs ~0.0 -> margin ~4.0 > 1.0).
    reads = np.zeros((V, d), dtype=np.float32)
    reads[0, 0] = 2.2
    reads[1, 0] = 1.9
    reads[1, 1] = 2.2
    reads[0, 1] = 1.9
    for t in range(2, V):
        reads[t, t] = 4.0
    # Keep L0's write small enough that tokens 0 and 1 STILL have `draft-margin < 1.0` at L1!
    reads[4, 6] = 0.05
    reads[5, 7] = 0.25

    def _mk_ly(dst_dim: int, w_val: float) -> asm.Layer:
        ly = asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )
        # Fires identically on tokens 0 and 1 (exact match to `(< draft-margin 1.0)`)!
        ly.mlp[0, 0, 0] = 2.0
        ly.mlp[0, 0, 1] = 2.0
        ly.mlp[0, 1, 0] = 2.0
        ly.mlp[0, 1, 1] = 2.0
        ly.mlp[0, 2, dst_dim] = w_val
        return ly

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[_mk_ly(6, 0.15), _mk_ly(7, 0.20)],
        reads=reads,
    )
    x = torch.randint(0, V, (24, n), generator=torch.Generator().manual_seed(3031))
    ckpt = peel.DecompileCheckpoint(lst)

    # Action 3 rule (`(* draft (if (< draft-margin 1.0) ...))`) on L1 (output bridge) + L0 (site-level bridge)!
    rule_l0 = ["*", "draft", ["if", ["<", "draft-margin", 1.0], 0.5, 0.0]]
    rule_l1 = ["*", "draft", ["if", ["<", "draft-margin", 1.0], 0.25, 0.0]]
    fake_prog = dec_mod._make_program(lst, n, [dec_mod._hole_expr(["in"], ["vec", "out"])])
    fake_dres = dec_mod.DecompileResult(
        program=fake_prog, text="",
        provenance=[
            {
                "name": "rconf-L0", "kind": "r-confidence", "units": ["L0 MLP 0"],
                "expr": rule_l0, "score_expr": rule_l0,
                "metrics": {"margin_op": "<", "margin_tau": 1.0},
                "bank_dof": 24, "expr_dof": 4,
            },
            {
                "name": "rconf-L1", "kind": "r-confidence", "units": ["L1 MLP 0"],
                "expr": rule_l1, "score_expr": rule_l1,
                "metrics": {"margin_op": "<", "margin_tau": 1.0},
                "bank_dof": 24, "expr_dof": 4,
            },
        ],
        rep_graph={}, hole_fraction=1.0, eval_agree=None, stats={},
    )
    monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: fake_dres)

    rec = peel.peel_step(
        ckpt, x,
        cfg=peel.PeelConfig(
            simplify_first=False, use_mechanistic=True, use_search=False,
            min_explained=0.5, max_cum_kl=0.1, max_cum_tail_kl=0.3,
            device="cpu", dtype=torch.float32,
        ),
        device="cpu", dtype=torch.float32,
    )
    assert "rconf-L0" in rec["committed"] and "rconf-L1" in rec["committed"], f"Expected both r-confidence circuits to commit: {rec}"
    assert ckpt.remainder_units == 0
    assert all(c.draft_margin_pred == ("<", 1.0) for c in ckpt.circuits)

    # `build_program` MUST emit `(define draft-margin ...)` and pass `lint_shrdlu` with 0 errors!
    prog = ckpt.build_program(simplify=False)
    def_names = [f[1] for f in prog.body[:-1] if isinstance(f, list) and len(f) == 3 and f[0] == "define"]
    assert "draft-margin" in def_names
    lint_errs = [m for m in shrdlu_opt.lint_shrdlu(prog) if not m.startswith("unused binding ")]
    assert lint_errs == [], f"Unexpected lint errors on r-confidence program: {lint_errs}"

    # `save()` / `load()` roundtrip preserves `draft_margin_pred` and exact `run_hybrid` logits!
    logits_before = ckpt.run_hybrid(x[12:], device="cpu", dtype=torch.float32, logits_only=True).logits
    save_dir = tmp_path / "ckpt_rconf"
    ckpt.save(save_dir)
    loaded = peel.DecompileCheckpoint.load(save_dir)
    assert [c.draft_margin_pred for c in loaded.circuits] == [("<", 1.0), ("<", 1.0)]
    logits_after = loaded.run_hybrid(x[12:], device="cpu", dtype=torch.float32, logits_only=True).logits
    assert torch.allclose(logits_before, logits_after, atol=1e-6)


def test_lazy_stream_inlining_without_silent_drop(monkeypatch):
    """Audit P0 #3: Circuits referencing a materialized `lazy_stream` (`feat-...`) in `dres.program`
    with NO provenance entry of its own must inline that definition instead of being silently dropped."""
    from tga_algzoo import decompile as dec_mod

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
    # L0 MLP 0 fires on token 1; L0 MLP 1 fires on token 2 (which is also top==2!)
    ly.mlp[0, 0, 1] = 2.0
    ly.mlp[0, 1, 1] = 2.0
    ly.mlp[0, 2, 6] = 0.05
    ly.mlp[1, 0, 2] = 2.0
    ly.mlp[1, 1, 2] = 2.0
    ly.mlp[1, 2, 7] = 0.02
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 2.0
    reads[4, 6] = 2.0
    reads[5, 7] = 2.0
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly], reads=reads,
    )
    x = torch.randint(0, V, (24, n), generator=torch.Generator().manual_seed(4041))
    ckpt = peel.DecompileCheckpoint(lst)

    # `feat-lazy-1` and `feat-lazy-2` are materialized in `dres.program` with NO provenance entries!
    rr_rule = ["vote", ["and", "feat-lazy-2", ["=", "top", 2]], ["vec", 5], 1.0]
    fake_prog = dec_mod._make_program(
        lst, n,
        [
            ["define", "feat-lazy-1", ["=", "in", 1]],
            ["define", "feat-lazy-2", ["=", "in", 2]],
            ["define", "dep-mlp", ["and", "feat-lazy-1", ["=", "in", 1]]],
            dec_mod._hole_expr(["in"], ["vec", "out"]),
        ],
    )
    fake_dres = dec_mod.DecompileResult(
        program=fake_prog, text="",
        provenance=[
            {"name": "dep-mlp", "kind": "mlp-feature", "units": ["L0 MLP 0"], "bank_dof": 24, "expr_dof": 3},
            {
                "name": "dep-rr", "kind": "r-refine", "units": ["L0 MLP 1"],
                "score_expr": rr_rule, "metrics": {"draft_trig": [2]},
                "bank_dof": 24, "expr_dof": 4,
            },
        ],
        rep_graph={}, hole_fraction=1.0, eval_agree=None, stats={},
    )
    monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: fake_dres)

    rec = peel.peel_step(
        ckpt, x,
        cfg=peel.PeelConfig(
            simplify_first=False, use_mechanistic=True, use_search=False,
            min_explained=0.5, max_cum_kl=0.1, max_cum_tail_kl=0.3,
            device="cpu", dtype=torch.float32,
        ),
        device="cpu", dtype=torch.float32,
    )
    assert "dep-mlp" in rec["committed"] and "dep-rr" in rec["committed"], f"Lazy-stream deps were dropped: {rec}"
    assert ckpt.remainder_units == 0
    prog = ckpt.build_program(simplify=False)
    lint_errs = [m for m in shrdlu_opt.lint_shrdlu(prog) if not m.startswith("unused binding ")]
    assert lint_errs == [], f"Unexpected lint errors after lazy-stream inlining: {lint_errs}"


def test_stage1b_rare_refit_deps_packed_last_readout_and_no_recal(monkeypatch):
    """Audit P0 #4: Stage 1B `rare_refit_queue` topologically prepends current-round dependencies,
    restricts to packed items (`packed_q_indices`), slices `readout='last'` cleanly, and skips recalibration."""
    from tga_algzoo import decompile as dec_mod
    from tga_algzoo.analysis import stream_mine

    d, V, n = 18, 16, 6
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((3, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    # MLP 0: common token 1; MLP 1: rare token 15; MLP 2: never fires in x_stream (token 14 absent from x_stream!)
    ly.mlp[0, 0, 1] = 4.0
    ly.mlp[0, 1, 1] = 4.0
    ly.mlp[0, 2, 16] = 1.5
    ly.mlp[1, 0, 15] = 4.0
    ly.mlp[1, 1, 15] = 4.0
    ly.mlp[1, 2, 17] = 2.0
    ly.mlp[2, 0, 14] = 4.0
    ly.mlp[2, 1, 14] = 4.0
    ly.mlp[2, 2, 17] = 2.0
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 1.5
    reads[2, 16] = 2.0
    reads[3, 17] = 2.5
    lst = asm.Listing(
        arch="btga", n=n, readout="last", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=3, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly], reads=reads,
    )
    g = torch.Generator().manual_seed(5051)
    # x_gen has tokens 0..13 only (neither 14 nor 15 fires in x_gen[:vs]!)
    x_gen = torch.randint(0, 14, (24, n), generator=g)
    # Put token 15 on last position of two val docs in x_gen[vs:]
    x_gen[14, -1] = 15
    x_gen[19, -1] = 15
    # x_stream has rare token 15 at last position in 16 docs, and ZERO token 14!
    x_stream = torch.randint(0, 14, (96, n), generator=g)
    for di in range(16):
        x_stream[di * 5, -1] = 15

    st = stream_mine.mine_streaming_corpus(lst, x_stream, device="cpu", dtype=torch.float32)
    ckpt = peel.DecompileCheckpoint(lst)
    fake_prog = dec_mod._make_program(
        lst, n,
        [
            ["define", "common-tok1", ["=", "in", 1]],
            # References current-round `common-tok1` (which must be topologically prepended into `q_binds`!)
            ["define", "rare-with-dep", ["and", ["not", "common-tok1"], ["=", "in", 15]]],
            ["define", "rare-unpacked", ["=", "in", 14]],
            dec_mod._hole_expr(["in"], ["vec", "out"]),
        ],
    )
    fake_dres = dec_mod.DecompileResult(
        program=fake_prog, text="",
        provenance=[
            {"name": "common-tok1", "kind": "mlp-feature", "units": ["L0 MLP 0"], "bank_dof": 54, "expr_dof": 2},
            {"name": "rare-with-dep", "kind": "mlp-feature", "units": ["L0 MLP 1"], "bank_dof": 54, "expr_dof": 4},
            {"name": "rare-unpacked", "kind": "mlp-feature", "units": ["L0 MLP 2"], "bank_dof": 54, "expr_dof": 2},
        ],
        rep_graph={}, hole_fraction=1.0, eval_agree=None, stats={},
    )
    monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: fake_dres)

    rec = peel.peel_step(
        ckpt, x_gen, x_stream=x_stream, stream_stats=st,
        cfg=peel.PeelConfig(
            simplify_first=False, use_mechanistic=True, use_search=False,
            rare_bridge_min_tr_active=16, min_explained=0.5,
            max_cum_kl=0.05, max_cum_tail_kl=0.20,
            device="cpu", dtype=torch.float32,
        ),
        device="cpu", dtype=torch.float32,
    )
    assert "common-tok1" in rec["committed"]
    assert "rare-with-dep" in rec["committed"], f"Stage 1B failed to rescue rare-with-dep: {rec}"
    assert "rare-unpacked" not in rec["committed"]
    # Verify bridge reproduces stratified active last-token predictions accurately!
    fid_st = ckpt.eval_cumulative_fidelity(x_stream[:25], device="cpu", dtype=torch.float32)
    assert fid_st["cum_kl"] < 1e-3


def test_ind_copy_pwo_subspace_and_final_layer_output_tok_scalar(monkeypatch):
    """Audit B #6: 0-extra-DOF `P_{W_o}` subspace-projected `tok_scalar` AND final-layer
    output-space `tok_scalar` (`sublayer='output'`, active-token `r2` + global causal KL beat)
    cleanly lift `L_{L-1}` `ind-copy`, and `run_hybrid` applies pre-draft `output` bridges
    BEFORE post-draft `r-refine`."""
    from tga_algzoo import decompile as dec_mod

    d, V, n = 8, 4, 6
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    # Unembedding `W_U` reads ONLY dims 0..3; dims 4..7 are strictly `W_U`-null!
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 2.0

    # Layer 0: identity pass-through (zero weights)
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    # Layer 1 (final layer): head 0 attends strongly to token 0 (the first token in sequence),
    # copying `in[0]` into dims 0..1 (`P_{W_o}` subspace) PLUS writing `W_U`-null noise on dims 4..5
    # when `in[t] == 3` (inactive in our synthetic copy rule `(if (!= in 3) (at 0 in) none)`).
    ly1 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 4, d), dtype=np.float32),
        k=np.zeros((1, 4, d), dtype=np.float32),
        B=np.eye(4, dtype=np.float32)[None],
        ov=np.zeros((1, 4, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 4), dtype=np.float32),
    )
    # Strong attention onto position 0 via `pos` dim 6!
    pos = np.zeros((n, d), dtype=np.float32)
    pos[0, 6] = 1.0
    ly1.gamma[0, 0] = 8.0
    ly1.q[0, 0, :] = 0.0
    for t in range(V):
        ly1.q[0, 0, t] = 2.0
    ly1.k[0, 0, 6] = 6.0
    # OV: index 0 = W_g (gate), index 1 = W_v (value), index 2 = W_o (output)!
    # Channels 0..1 copy dims 0..1 of `in[0]` (inside `W_o` subspace = span{e0, e1}!)
    ly1.ov[0, 0, 1, 0] = 2.0
    ly1.ov[0, 0, 2, 0] = 0.3
    ly1.ov[0, 1, 1, 1] = 2.0
    ly1.ov[0, 1, 2, 1] = 0.3
    # Make gate open (~1.0) on all tokens via dims 0..3
    for t in range(V):
        ly1.ov[0, 0, 0, t] = 4.0
        ly1.ov[0, 1, 0, t] = 4.0

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=True,
        heads=1, head_dim=4, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=pos, layers=[ly0, ly1], reads=reads,
    )
    x = torch.randint(0, V, (32, n), generator=torch.Generator().manual_seed(6061))
    # Force tokens at pos 0 to be in {0, 1} so `W_U[t]` projected onto `W_o = span{e0, e1}` is exact!
    x[:, 0] = torch.randint(0, 2, (32,), generator=torch.Generator().manual_seed(6062))

    ckpt = peel.DecompileCheckpoint(lst)
    ind_expr = ["attend", ["j"], ["if", ["=", ["at", "j", "pos"], 0], 10.0, -10.0], ["at", "j", "in"]]
    fake_prog = dec_mod._make_program(
        lst, n,
        [["define", "ind-copy-0", ind_expr], dec_mod._hole_expr(["in"], ["vec", "out"])],
    )
    fake_dres = dec_mod.DecompileResult(
        program=fake_prog, text="",
        provenance=[{
            "name": "ind-copy-0", "kind": "induction",
            "units": ["L1 OV 0.0", "L1 OV 0.1"],
            "bank_dof": 48, "expr_dof": 3,
        }],
        rep_graph={}, hole_fraction=1.0, eval_agree=None, stats={},
    )
    monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: fake_dres)

    rec = peel.peel_step(
        ckpt, x,
        cfg=peel.PeelConfig(
            simplify_first=False, use_mechanistic=True, use_search=False,
            max_discrete_table=2,
            min_explained=0.5, max_cum_kl=0.1, max_cum_tail_kl=0.3,
            device="cpu", dtype=torch.float32,
        ),
        device="cpu", dtype=torch.float32,
    )
    assert "ind-copy-0" in rec["committed"], f"L1 ind-copy failed to commit via P_{{W_o}} / output tok_scalar: {rec}"
    assert ckpt.remainder_units == 0
    assert rec["cum_kl"] < 0.05
    c_ind = ckpt.circuits[0]
    assert any(br.feat_kind == "tok_scalar" for br in c_ind.bridges)

    # Also explicitly verify pre-draft `sublayer="output"` bridge executes BEFORE post-draft `r-refine` in `run_hybrid`!
    ckpt_out = peel.DecompileCheckpoint(lst)
    br_pre_out = peel.SiteBridge(
        layer=1, sublayer="output", feat_kind="tok_scalar", domain=V,
        W=np.zeros((1, d), dtype=np.float32), b=np.zeros(d, dtype=np.float32),
        proj=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    ckpt_out.commit_circuit(peel.PeeledCircuit(
        name="ind-out", kind="induction", expr=ind_expr, def_head="define",
        units=["L1 OV 0.0", "L1 OV 0.1"], bridges=[br_pre_out],
        bank_dof=48, expr_dof=3, round_added=1, source="mechanistic",
    ))
    # Commit a post-draft `r-refine` circuit; `run_hybrid` must succeed with both pre-draft output & post-draft output!
    ckpt_out.commit_circuit(peel.PeeledCircuit(
        name="rr-out", kind="r-refine",
        expr=["vote", ["=", "top", 0], ["vec", 2], 1.0],
        def_head="define", units=[],
        bridges=[peel.SiteBridge(layer=1, sublayer="output", feat_kind="scalar", domain=2, W=np.ones((1, d), dtype=np.float32) * 0.1, b=np.zeros(d, dtype=np.float32))],
        bank_dof=8, expr_dof=3, round_added=1, source="mechanistic",
        score_exprs=[["vote", ["=", "top", 0], ["vec", 2], 1.0]],
        draft_trig=[0],
    ))
    hyb_both = ckpt_out.run_hybrid(x[16:], device="cpu", dtype=torch.float32, logits_only=True)
    assert hyb_both.logits.shape == (16, n, V)
    assert torch.isfinite(hyb_both.logits).all()


def test_zero_val_split_selection_leakage_and_recalibrate_guards(monkeypatch):
    """Audit C #7 & A #5:
    - Model selection in bridge fitters (`tok_scalar`, `tok_proj`, `r-refine`) uses strictly internal
      train split `[:vs]`; changing `x[vs:]` MUST NOT alter fitted `W`, `b`, `proj`, or `basis`!
    - `_recalibrate_site_bridges` enforces split probe/guard KL caps (`probe_max_kl_inc`) and skips
      ambiguous multi-basis `tok_proj` bridges at the same `(cid, sl, ssub)`."""
    from tga_algzoo import decompile as dec_mod

    d, V, n = 8, 6, 6
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 2.0
    reads[4, 6] = 2.0
    reads[5, 7] = 2.0
    # MLP 0 & 1: token-keyed write aligned with W_E/W_U dims 0..1 (tok_scalar/tok_proj);
    # MLP 2: site-level r-refine on top==1
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((3, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    ly0.mlp[0, 0, 0] = 3.0
    ly0.mlp[0, 1, 0] = 3.0
    ly0.mlp[0, 2, 0] = 0.5
    ly0.mlp[1, 0, 2] = 3.0
    ly0.mlp[1, 1, 2] = 3.0
    ly0.mlp[1, 2, 2] = 0.5
    ly0.mlp[2, 0, 1] = 3.0
    ly0.mlp[2, 1, 1] = 3.0
    ly0.mlp[2, 2, 7] = 0.5
    ly1 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((3, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=3, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly0, ly1], reads=reads,
    )

    x_tr = torch.randint(0, V, (16, n), generator=torch.Generator().manual_seed(7071))
    x_va_a = torch.randint(0, V, (16, n), generator=torch.Generator().manual_seed(7072))
    x_va_b = torch.randint(0, V, (16, n), generator=torch.Generator().manual_seed(9999))
    x_full_a = torch.cat([x_tr, x_va_a], dim=0)
    x_full_b = torch.cat([x_tr, x_va_b], dim=0)

    rr_rule = ["vote", ["=", "top", 1], ["vec", 5], 1.0]
    fake_prog = dec_mod._make_program(
        lst, n,
        [["define", "tok-copy", "in"], dec_mod._hole_expr(["in"], ["vec", "out"])],
    )
    fake_dres = dec_mod.DecompileResult(
        program=fake_prog, text="",
        provenance=[
            {"name": "tok-copy", "kind": "induction", "units": ["L0 MLP 0", "L0 MLP 1"], "bank_dof": 48, "expr_dof": 1},
            {
                "name": "rr-site", "kind": "r-refine", "units": ["L0 MLP 2"],
                "score_expr": rr_rule, "metrics": {"draft_trig": [1]},
                "bank_dof": 24, "expr_dof": 3,
            },
        ],
        rep_graph={}, hole_fraction=1.0, eval_agree=None, stats={},
    )
    monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: fake_dres)

    ckpt_a = peel.DecompileCheckpoint(lst)
    ckpt_b = peel.DecompileCheckpoint(lst)
    cfg_leak = peel.PeelConfig(
        simplify_first=False, use_mechanistic=True, use_search=False,
        recruit_ensembles=False,
        min_explained=0.3, max_cum_kl=0.5, max_cum_tail_kl=1.0,
        recalibrate_site_bridges=False,
        device="cpu", dtype=torch.float32,
    )
    peel.peel_step(ckpt_a, x_full_a, cfg=cfg_leak, device="cpu", dtype=torch.float32)
    peel.peel_step(ckpt_b, x_full_b, cfg=cfg_leak, device="cpu", dtype=torch.float32)

    assert len(ckpt_a.circuits) == 2 and len(ckpt_b.circuits) == 2
    for ca, cb in zip(ckpt_a.circuits, ckpt_b.circuits):
        assert ca.name == cb.name
        assert len(ca.bridges) == len(cb.bridges)
        for bra, brb in zip(ca.bridges, cb.bridges):
            assert bra.feat_kind == brb.feat_kind
            assert bra.basis == brb.basis
            assert np.allclose(bra.W, brb.W, atol=1e-6), f"Val leakage in {ca.name}.W!"
            assert np.allclose(bra.b, brb.b, atol=1e-6), f"Val leakage in {ca.name}.b!"
            if bra.proj is not None or brb.proj is not None:
                assert bra.proj is not None and brb.proj is not None
                assert np.allclose(bra.proj, brb.proj, atol=1e-6), f"Val leakage in {ca.name}.proj!"

    # Part B: `_recalibrate_site_bridges` multi-basis `tok_proj` collision guard + split probe/guard KL tracking
    ckpt_rec = peel.DecompileCheckpoint(lst)
    br_tp1 = peel.SiteBridge(
        layer=0, sublayer="mlp", feat_kind="tok_proj", domain=V,
        W=np.ones((2, d), dtype=np.float32) * 0.1, b=np.zeros(d, dtype=np.float32),
        proj=np.eye(d, 2, dtype=np.float32), basis="W_E",
    )
    br_tp2 = peel.SiteBridge(
        layer=0, sublayer="mlp", feat_kind="tok_proj", domain=V,
        W=np.ones((2, d), dtype=np.float32) * 0.2, b=np.zeros(d, dtype=np.float32),
        proj=np.eye(d, 2, dtype=np.float32), basis="W_U",
    )
    c_multi = peel.PeeledCircuit(
        name="multi-tp", kind="induction", expr="in", def_head="define",
        units=["L0 MLP 0"], bridges=[br_tp1, br_tp2],
        bank_dof=24, expr_dof=1, round_added=1, source="mechanistic",
    )
    c_other = peel.PeeledCircuit(
        name="other-sc", kind="predicate", expr=["=", "in", 1], def_head="define",
        units=["L0 MLP 1"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=np.ones((1, d), dtype=np.float32) * 0.1, b=np.zeros(d, dtype=np.float32))],
        bank_dof=24, expr_dof=2, round_added=1, source="mechanistic",
    )
    ckpt_rec.commit_circuit(c_multi)
    ckpt_rec.commit_circuit(c_other)
    w1_before, w2_before = br_tp1.W.copy(), br_tp2.W.copy()
    orig_val_r = interp.interpret(lst, x_va_a, dtype=torch.float32, device="cpu", logits_only=True).logits
    out_split: dict[str, float | None] = {}
    n_rec, *_ = peel._recalibrate_site_bridges(
        ckpt_rec,
        {
            (0, "mlp"): [
                (c_multi, np.ones((12, n, 2), dtype=np.float64), np.zeros((12, n, d), dtype=np.float32)),
                (c_other, np.ones((12, n, 1), dtype=np.float64), np.zeros((12, n, d), dtype=np.float32)),
            ],
        },
        x_va_a,
        orig_logits_val=orig_val_r,
        orig_lse_val=torch.logsumexp(orig_val_r.float(), dim=-1),
        orig_ent_val=None,
        orig_expw_val=None,
        cur_kl=0.5, cur_tail_kl=0.5, cur_r2=None,
        pcfg=cfg_leak, pos_mask_val=None, prepared_rem=None,
        device=torch.device("cpu"), dtype=torch.float32,
        probe_base_kl=0.2, n_probe_val=6,
        cur_guard_kl=0.05, cur_guard_tail_kl=0.1, cur_probe_kl=0.2,
        _out_split=out_split,
    )
    # Because `c_multi` has TWO `tok_proj` bridges at `(0, "mlp")`, it is safely skipped (`entries` < 2 -> `n_rec == 0`)!
    assert n_rec == 0
    assert np.array_equal(br_tp1.W, w1_before) and np.array_equal(br_tp2.W, w2_before)
    assert out_split["guard_kl"] == 0.05 and out_split["probe_kl"] == 0.2


def test_r2_multiblock_bar_prefix_eval_site_r_refine():
    """Round 2 Fix #1: Multi-block BAR prefix forward in `_eval_site_r_refine_injects` clears
    `readout_router` on truncated prefix listings so bank count never mismatches."""
    rng = np.random.default_rng(2101)
    d, V, n, L = 8, 6, 5, 3
    embed = rng.normal(0.0, 0.5, (V, d)).astype(np.float32)
    reads = rng.normal(0.0, 0.5, (V, d)).astype(np.float32)
    layers = []
    for l in range(L):
        # routing_block_size=1 -> after embedding + l finished layers, bank count is l + 1
        n_bk_attn = l + 1
        n_bk_mlp = l + 1
        ly = asm.Layer(
            mixer="btga",
            q=rng.normal(0.0, 0.2, (1, 2, d)).astype(np.float32),
            k=rng.normal(0.0, 0.2, (1, 2, d)).astype(np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=rng.normal(0.0, 0.2, (1, 2, 3, d)).astype(np.float32),
            mlp=rng.normal(0.0, 0.2, (2, 3, d)).astype(np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
            attn_router=(rng.normal(0.0, 0.2, (d,)).astype(np.float32), np.zeros((n_bk_attn,), dtype=np.float32)),
            mlp_router=(rng.normal(0.0, 0.2, (d,)).astype(np.float32), np.zeros((n_bk_mlp + 1,), dtype=np.float32)),
        )
        layers.append(ly)
    # Full model has L + 1 = 4 finished banks at readout!
    readout_router = (rng.normal(0.0, 0.2, (d,)).astype(np.float32), np.zeros((L + 1,), dtype=np.float32))
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=layers, reads=reads,
        routing_block_size=1, readout_router=readout_router,
    )
    x = torch.randint(0, V, (6, n), generator=torch.Generator().manual_seed(2102))
    ckpt = peel.DecompileCheckpoint(lst)
    W_rr = np.ones((1, d), dtype=np.float32) * 0.2
    c_l0 = peel.PeeledCircuit(
        name="bar-rr-l0", kind="r-refine",
        expr=["vote", ["=", "top", 1], ["vec", 2], 1.0],
        def_head="define", units=["L0 MLP 0"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=W_rr, b=np.zeros(d, dtype=np.float32))],
        bank_dof=24, expr_dof=3, round_added=1, source="mechanistic",
        draft_trig=[1],
    )
    c_l1 = peel.PeeledCircuit(
        name="bar-rr-l1", kind="r-refine",
        expr=["vote", ["=", "top", 2], ["vec", 3], 1.0],
        def_head="define", units=["L1 MLP 0"],
        bridges=[peel.SiteBridge(layer=1, sublayer="mlp", feat_kind="scalar", domain=2, W=W_rr, b=np.zeros(d, dtype=np.float32))],
        bank_dof=24, expr_dof=3, round_added=1, source="mechanistic",
        draft_trig=[2],
    )
    prep_rem = interp.prepare_listing(ckpt.remainder, torch.device("cpu"), torch.float32, logits_only=False)
    rem_rr_before = ckpt.remainder.readout_router
    rr_out = ckpt._eval_site_r_refine_injects(
        x, [c_l0, c_l1], prepared_rem=prep_rem,
        device=torch.device("cpu"), dtype=torch.float32,
        inj_dev=torch.device("cpu"), inj_dt=torch.float32,
        use_cache=False,
    )
    assert (0, "mlp") in rr_out and (1, "mlp") in rr_out
    assert rr_out[(0, "mlp")].shape == (6, n, d)
    assert rr_out[(1, "mlp")].shape == (6, n, d)
    # Original listing & prepared listing retain their readout_router untouched
    assert ckpt.remainder.readout_router is rem_rr_before and rem_rr_before is not None
    assert prep_rem.readout_router_q is not None and prep_rem.readout_router_b is not None


def test_r2_build_bindings_program_strips_draft_margin_and_step_skips_it():
    """Round 2 Fix #2: `_build_bindings_program` strips `draft-margin` so programs with
    `r-confidence` evaluate bindings cleanly without unbound `draft` errors."""
    from tga_algzoo.decompile.peel.bridges import _build_bindings_program, _eval_bindings_env

    prog = shrdlu.Program(
        arch="btga", n=6, vocab=8, out=8, readout="all",
        body=[
            ["define", "is-a", ["=", "in", 1]],
            ["define", "draft", ["vote", "is-a", ["vec", 2], 1.0]],
            ["define", "top", ["argmax", "draft"]],
            ["define", "draft-margin", ["-", ["max", "draft"], ["second-max", "draft"]]],
            ["+", "draft", ["vote", ["and", "is-a", ["<", "draft-margin", 1.0]], ["vec", 3], 0.5]],
        ],
    )
    p_bind = _build_bindings_program(prog, 6)
    def_names = [f[1] for f in p_bind.body[:-1] if isinstance(f, list) and f[0] == "define"]
    assert def_names == ["is-a"]
    x = torch.randint(0, 8, (4, 6), generator=torch.Generator().manual_seed(2201))
    ev = _eval_bindings_env(prog, x, skip_check=True)
    assert "is-a" in ev.env
    assert "draft-margin" not in ev.env


def test_r2_site_rr_cache_no_poisoning_with_pred_in_expr():
    """Round 2 Fix #3: `_build_cand_extra_inject_and_post` never poisons `_site_rr_inject_cache`
    when a later committed site-rr circuit has `pred_in_expr`."""
    from tga_algzoo.decompile.peel.commit import _build_cand_extra_inject_and_post

    d, V, n = 8, 6, 6
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 2.0
    reads[4, 6] = 1.5
    reads[5, 7] = 1.5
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
        for _ in range(3)
    ]
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=layers, reads=reads,
    )
    x = torch.tensor([[0, 1, 2, 1, 0, 1], [1, 1, 1, 2, 0, 2]], dtype=torch.long)
    ckpt = peel.DecompileCheckpoint(lst)
    W0 = np.zeros((1, d), dtype=np.float32)
    W0[0, 6] = 1.2
    W2 = np.zeros((1, d), dtype=np.float32)
    W2[0, 7] = 2.0
    # Committed L0 site-rr (no pred_in_expr)
    c_l0 = peel.PeeledCircuit(
        name="rr-l0", kind="r-refine",
        expr=["vote", ["=", "top", 1], ["vec", 4], 1.0],
        def_head="define", units=[],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=W0, b=np.zeros(d, dtype=np.float32))],
        bank_dof=8, expr_dof=3, round_added=1, source="mechanistic",
        draft_trig=[1],
    )
    # Committed L2 site-rr WITH `pred_in_expr` that is ALWAYS FALSE (`(= in 5)` never occurs in x!)
    c_l2 = peel.PeeledCircuit(
        name="rr-l2-pred", kind="r-refine",
        expr=["vote", ["and", ["=", "top", 1], ["=", "in", 5]], ["vec", 5], 1.0],
        def_head="define", units=[],
        bridges=[peel.SiteBridge(layer=2, sublayer="mlp", feat_kind="scalar", domain=2, W=W2, b=np.zeros(d, dtype=np.float32))],
        bank_dof=8, expr_dof=5, round_added=1, source="mechanistic",
        draft_trig=[1], pred_in_expr=["=", "in", 5],
    )
    ckpt.commit_circuit(c_l0)
    ckpt.commit_circuit(c_l2)
    ckpt._site_rr_inject_cache.clear()

    # Candidate at L1 sits strictly after c_l0 and strictly before c_l2!
    cand_l1 = peel.PeeledCircuit(
        name="rr-l1-cand", kind="r-refine",
        expr=["vote", ["=", "top", 2], ["vec", 4], 1.0],
        def_head="define", units=[],
        bridges=[peel.SiteBridge(layer=1, sublayer="mlp", feat_kind="scalar", domain=2, W=W0, b=np.zeros(d, dtype=np.float32))],
        bank_dof=8, expr_dof=3, round_added=1, source="mechanistic",
        draft_trig=[2],
    )
    pcfg = peel.PeelConfig(device="cpu", dtype=torch.float32)
    _build_cand_extra_inject_and_post(
        ckpt, cand_l1, x, pcfg,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    # `_site_rr_inject_cache` must NOT have been poisoned by `_build_cand_extra_inject_and_post`!
    assert len(ckpt._site_rr_inject_cache) == 0

    # Now `run_hybrid` must give identical logits to a fresh cache (with `c_l2` strictly masked to 0)!
    lg_after = ckpt.run_hybrid(x, device="cpu", dtype=torch.float32, logits_only=True).logits
    ckpt._site_rr_inject_cache.clear()
    lg_fresh = ckpt.run_hybrid(x, device="cpu", dtype=torch.float32, logits_only=True).logits
    assert torch.allclose(lg_after, lg_fresh, atol=1e-6)


def test_r2_max_resume_layer_mlp_non_stale_segments_and_cand_feats():
    """Round 2 Fixes #4 & #5:
    - `_eval_site_r_refine_injects` does NOT reuse stale `base_segments` at `(max_resume_layer, 'mlp')`
      after `(max_resume_layer, 'attn')` was modified.
    - `_build_cand_extra_inject_and_post` does NOT use stale `cand_feats_val` when `max_resume_layer`
      invalidates the candidate's site or when an earlier site-rr circuit is committed."""
    from tga_algzoo.decompile.peel.commit import _build_cand_extra_inject_and_post

    d, V, n = 8, 6, 5
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 2.0
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly0], reads=reads,
    )
    x = torch.tensor([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.long)
    # Pre-commit segment where token 0 has top1 == 0 at L0 mlp!
    pre_run = interp.interpret(lst, x, dtype=torch.float32, device="cpu")
    base_segs = [(0, 2, pre_run, 0, 2)]

    # Now commit a strong bridge at `(0, "attn")` that flips L0 mlp's residual from token 0 -> token 3!
    ckpt = peel.DecompileCheckpoint(lst)
    W_flip = np.zeros((1, d), dtype=np.float32)
    W_flip[0, 3] = 10.0
    ckpt.commit_circuit(peel.PeeledCircuit(
        name="flip-l0-attn", kind="predicate", expr=["=", "in", 0], def_head="define",
        units=[],
        bridges=[peel.SiteBridge(layer=0, sublayer="attn", feat_kind="scalar", domain=2, W=W_flip, b=np.zeros(d, dtype=np.float32))],
        bank_dof=8, expr_dof=2, round_added=1, source="mechanistic",
    ))

    W_rr = np.zeros((1, d), dtype=np.float32)
    W_rr[0, 5] = 3.0
    c_mlp = peel.PeeledCircuit(
        name="rr-l0-mlp", kind="r-refine",
        expr=["vote", ["=", "top", 3], ["vec", 5], 1.0],
        def_head="define", units=[],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=W_rr, b=np.zeros(d, dtype=np.float32))],
        bank_dof=8, expr_dof=3, round_added=1, source="mechanistic",
        draft_trig=[3],
    )
    _, base_inj = ckpt._get_cached_env_and_inject(x, inj_dev=torch.device("cpu"), inj_dt=torch.float32)
    # Fix #4: `max_resume_layer=0` MUST NOT reuse stale `base_segs` at `(0, "mlp")`!
    rr_res = ckpt._eval_site_r_refine_injects(
        x, [c_mlp], base_inject=base_inj,
        base_segments=base_segs, max_resume_layer=0,
        device=torch.device("cpu"), dtype=torch.float32,
        inj_dev=torch.device("cpu"), inj_dt=torch.float32,
        use_cache=False,
    )
    # After L0 attn flip, top1 at L0 mlp is 3, so rr_res must fire (+3.0 on dim 5), NOT 0.0 from stale pre_run!
    assert float(rr_res[(0, "mlp")][..., 5].min().item()) > 2.5

    # Fix #5: stale all-zero `cand_feats_val` MUST be ignored when `max_resume_layer=0` dirties `(0, "mlp")`!
    pcfg = peel.PeelConfig(device="cpu", dtype=torch.float32)
    stale_zeros = np.zeros((2, n, 1), dtype=np.float32)
    ex_inj, _, _ = _build_cand_extra_inject_and_post(
        ckpt, c_mlp, x, pcfg,
        cand_feats_val=stale_zeros,
        base_val_segments=base_segs,
        max_resume_layer=0,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    assert float(ex_inj[(0, "mlp")][..., 5].min().item()) > 2.5


def test_r2_shared_io_draft_top1_cache_hit_and_weakref_eviction():
    """Round 2 Fix #6: `shared_io["draft_top1_cache"]` keys by `(l, site)` with weakref guard,
    achieving cache hits on matching `base_run` and evicting on new `base_run` or GC."""
    import gc
    from tga_algzoo.analysis import relp
    from tga_algzoo.decompile.dual_lens import _lift_dual_lens_pass
    from tga_algzoo.decompile.ledger import DecompileConfig

    rng = np.random.default_rng(2601)
    d, V, n = 8, 12, 6
    layers = [
        asm.Layer(
            mixer="btga",
            q=rng.normal(0.0, 0.2, (1, 2, d)).astype(np.float32),
            k=rng.normal(0.0, 0.2, (1, 2, d)).astype(np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=rng.normal(0.0, 0.2, (1, 2, 3, d)).astype(np.float32),
            mlp=rng.normal(0.0, 0.2, (4, 3, d)).astype(np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )
        for _ in range(2)
    ]
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=4, d=d, vocab=V, out=V,
        embed=rng.normal(0.0, 0.5, (V, d)).astype(np.float32),
        pos=np.zeros((n, d), dtype=np.float32),
        layers=layers, reads=rng.normal(0.0, 0.5, (V, d)).astype(np.float32),
    )
    x1 = torch.randint(0, V, (8, n), generator=torch.Generator().manual_seed(2602))
    x2 = torch.randint(0, V, (8, n), generator=torch.Generator().manual_seed(2603))
    run1 = interp.interpret(lst, x1, dtype=torch.float32)
    sc1 = relp.relp_attribution(lst, x1, dtype=torch.float32)
    sio: dict = {}
    _lift_dual_lens_pass(
        lst, x1,
        cfg=DecompileConfig(top_k_qk_heads=1, top_k_btga_heads=1, top_k_mlp_units=4, skip_local_causal=True),
        dev=torch.device("cpu"), dt=torch.float32,
        scores=sc1, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
        base_run=run1, shared_io=sio,
    )
    assert sio["_draft_cache_run_ref"]() is run1
    assert all(isinstance(k, tuple) and len(k) == 2 for k in sio["draft_top1_cache"])
    saved_keys_1 = set(sio["draft_top1_cache"].keys())
    assert len(saved_keys_1) > 0
    # Inject a sentinel value for the same run -> second pass on `run1` hits cache!
    sentinel_k = next(iter(saved_keys_1))
    sentinel_arr = np.full((8, n), 7, dtype=np.int64)
    sio["draft_top1_cache"][sentinel_k] = sentinel_arr
    _lift_dual_lens_pass(
        lst, x1,
        cfg=DecompileConfig(top_k_qk_heads=1, top_k_btga_heads=1, top_k_mlp_units=4, skip_local_causal=True),
        dev=torch.device("cpu"), dt=torch.float32,
        scores=sc1, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
        base_run=run1, shared_io=sio,
    )
    assert sio["draft_top1_cache"][sentinel_k] is sentinel_arr

    # Deleting `run1` causes weakref to expire, and running with `run2` evicts old entries cleanly!
    ref1 = sio["_draft_cache_run_ref"]
    del run1
    gc.collect()
    assert ref1() is None

    run2 = interp.interpret(lst, x2, dtype=torch.float32)
    sc2 = relp.relp_attribution(lst, x2, dtype=torch.float32)
    _lift_dual_lens_pass(
        lst, x2,
        cfg=DecompileConfig(top_k_qk_heads=1, top_k_btga_heads=1, top_k_mlp_units=4, skip_local_causal=True),
        dev=torch.device("cpu"), dt=torch.float32,
        scores=sc2, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
        base_run=run2, shared_io=sio,
    )
    assert sio["_draft_cache_run_ref"]() is run2
    assert sio["draft_top1_cache"][sentinel_k] is not sentinel_arr


def test_r2_slice_hyb_run_batch_preserves_1d_unit_tensors_and_split_pos_mask():
    """Round 2 Fixes #7 & #8:
    - `_slice_hyb_run_batch` preserves 1D `[M]` per-unit tensors (`mlp_mu`, `mlp_sd`) untouched.
    - `_eval_cum_and_split_kl` passes sliced `pos_mask_val[:n_p]` / `pos_mask_val[n_p:]` to probe/guard KL."""
    from tga_algzoo.decompile.peel.commit import _eval_cum_and_split_kl
    from tga_algzoo.decompile.peel.loop import _slice_hyb_run_batch

    B, T, d, M = 10, 6, 8, 16
    run_full = interp.Run(
        logits=torch.randn(B, T, 5),
        resid={"L0 attn": torch.randn(B, T, d)},
        layers=[{
            "mixer": "btga",
            "ov": torch.randn(B, T, 2),
            "mlp_mu": torch.arange(M, dtype=torch.float32),
            "mlp_sd": torch.ones(M, dtype=torch.float32),
        }],
    )
    sliced = _slice_hyb_run_batch(run_full, 2, 7)
    assert sliced.logits.shape == (5, T, 5)
    assert sliced.resid["L0 attn"].shape == (5, T, d)
    assert sliced.layers[0]["ov"].shape == (5, T, 2)
    assert sliced.layers[0]["mlp_mu"].shape == (M,)
    assert sliced.layers[0]["mlp_sd"].shape == (M,)
    assert torch.equal(sliced.layers[0]["mlp_mu"], run_full.layers[0]["mlp_mu"])

    # Fix #8: `pos_mask_val` masks out corrupted positions on probe & guard slices!
    d2, V2 = 4, 4
    ly_min = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d2), dtype=np.float32),
        k=np.zeros((1, 2, d2), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d2), dtype=np.float32),
        mlp=np.zeros((1, 3, d2), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    lst_min = asm.Listing(
        arch="btga", n=T, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=1, d=d2, vocab=V2, out=V2,
        embed=np.eye(V2, d2, dtype=np.float32), pos=np.zeros((T, d2), dtype=np.float32),
        layers=[ly_min], reads=np.eye(V2, d2, dtype=np.float32),
    )
    ckpt_m = peel.DecompileCheckpoint(lst_min)
    orig_lg = torch.zeros((6, T, V2), dtype=torch.float32)
    cand_lg = orig_lg.clone()
    # Huge error ONLY at position t=0, which `pos_mask_val` masks out!
    cand_lg[:, 0, 0] = 8.0
    pm = torch.ones((6, T), dtype=torch.bool)
    pm[:, 0] = False
    pcfg = peel.PeelConfig(max_cum_kl=0.1, max_cum_tail_kl=0.2, probe_max_kl_inc=0.05)
    ok_m, cum_kl, _, _, _, g_kl, g_tail, p_kl = _eval_cum_and_split_kl(
        ckpt_m, cand_lg, orig_lg, pcfg,
        use_hidden_kl=False, pos_mask_val=pm, prepared_rem=None,
        orig_lse_val=torch.logsumexp(orig_lg, dim=-1),
        orig_ent_val=None, orig_expw_val=None,
        k_b=1, cur_cum_kl=0.0, cur_cum_tail_kl=0.0,
        probe_base_kl=0.0, n_probe_val=3,
        cur_guard_kl=0.0, cur_guard_tail_kl=0.0, cur_probe_kl=0.0,
    )
    assert ok_m is True
    assert cum_kl < 1e-6 and p_kl < 1e-6 and g_kl < 1e-6 and g_tail < 1e-6


def test_a1_operator_wo_subtraction_multiplexed_induction_and_roundtrip(tmp_path, monkeypatch):
    """[A1] Additive weight-space operator ΔW_O subtraction on a multiplexed induction + contextual
    bTGA head: whole-unit zeroing fails, operator ΔW_O subtraction passes BOTH hybrid fidelity &
    causal necessity beat (including permuted-sv control), rollback is bit-exact, honest accounting
    does not inflate `peeled_units`, and `save()`/`load()` roundtrips cleanly."""
    import types
    import tga_algzoo.decompile as dec_mod

    rng = np.random.default_rng(20261)
    n, d, V, D = 6, 22, 6, 12
    embed = np.zeros((V, d), dtype=np.float32)
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0          # dims 0..5: token identity
        reads[t, t] = 1.8          # readout on token dims 0..5
        reads[(t + 1) % V, 6 + t] = 3.2  # contextual readout boosts shifted class (t+1)%V!
    pos = np.zeros((n, d), dtype=np.float32)
    for p in range(n):
        pos[p, 16 + p] = 1.0       # dims 16..21: exact position one-hot

    # Head 0 (12 OV channels): attends sharply to `j = t - 1` (for t >= 1) and `j = 0` (for t == 0).
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, D, d), dtype=np.float32),
        k=np.zeros((1, D, d), dtype=np.float32),
        B=np.eye(D, dtype=np.float32)[None],
        ov=np.zeros((1, D, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, D), dtype=np.float32),
    )
    for p in range(n - 1):
        ly.q[0, p, 16 + p + 1] = 10.0
        ly.k[0, p, 16 + p] = 10.0
    ly.q[0, n - 1, 16] = 10.0
    ly.k[0, n - 1, 16] = 10.0

    G_base = np.zeros((D, d), dtype=np.float64)
    V_base = np.zeros((D, d), dtype=np.float64)
    Wo_base = np.zeros((D, d), dtype=np.float64)
    # Induction channels 0..5: gate opens on `t >= 1` (`pos[1..5]`), copies `in[t-1]` into `0.45 * W_U[prev_in]`
    for c in range(V):
        G_base[c, 17:22] = 6.0
        G_base[c, 16] = -12.0
        V_base[c, c] = 1.0
        Wo_base[c, :] = 0.45 * reads[c, :]
    # Contextual channels 6..11: gate reads CURRENT token `in[t] == c` (independent of `in[t-1]`!),
    # value reads constant `pos[0..5] = 1.0`, writes strong orthogonal signal into dims 6..11 (~80% of ||W_O||_F^2!)
    for c in range(V):
        G_base[6 + c, c] = 5.0
        G_base[6 + c, 16:22] = -2.0
        V_base[6 + c, 16:22] = 1.2
        Wo_base[6 + c, 6 + c] = 2.2

    # Rotate induction channels (0..5) densely via Q_ind ∈ O(6) so induction spans all 6 channels!
    Q_ind, _ = np.linalg.qr(rng.normal(0.0, 1.0, (V, V)))
    V_base[:V] = Q_ind @ V_base[:V]
    Wo_base[:V] = Q_ind @ Wo_base[:V]
    for c in range(D):
        ly.ov[0, c, 0, :] = G_base[c].astype(np.float32)
        ly.ov[0, c, 1, :] = V_base[c].astype(np.float32)
        ly.ov[0, c, 2, :] = Wo_base[c].astype(np.float32)

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=True,
        heads=1, head_dim=D, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=pos, layers=[ly], reads=reads,
    )
    x = torch.randint(0, V, (96, n), generator=torch.Generator().manual_seed(20262))
    vs = 48
    seed_u = [f"L0 OV 0.{c}" for c in range(D)]

    # Symbolic induction expression: `(prev in 1 'none)` (exact token-valued stream with `is_none` at t=0!)
    ind_expr = ["prev", "in", 1, "'none"]
    prog_ind = shrdlu.Program(
        arch="btga", n=n, vocab=V, out=V, readout="all",
        body=[["define", "ind-copy", ind_expr], ["*", ["one-hot", "ind-copy"], 1.0]],
        bidirectional=False, ape=True,
    )
    ev_ind = shrdlu.eval_program(prog_ind, x)
    sv_ind = ev_ind.env["ind-copy"]
    assert sv_ind.kind == "int" and sv_ind.is_none is not None

    # 1. Verify direct `_fit_operator_wo_peel` succeeds with bounded energy & high held-out R²
    run_orig = interp.interpret(lst, x, dtype=torch.float32, device="cpu")
    op_fit = peel._fit_operator_wo_peel(lst, lst, run_orig, seed_u, sv_ind, vs)
    assert op_fit is not None
    op_br, op_wd, op_efrac, op_r2_all, op_r2_act, _ = op_fit
    assert 0.02 <= op_efrac <= 0.90
    assert op_r2_all >= 0.85 and op_r2_act >= 0.85
    assert op_br.feat_kind == "tok_scalar" and op_br.proj is not None and op_br.proj.shape == (2, d, d)
    assert float(np.linalg.norm(op_br.proj[0])) < 1e-8 and float(np.linalg.norm(op_br.proj[1])) > 0.1

    # 2. Verify whole-unit zeroing destroys contextual transport (huge KL!) whereas operator peel stays tiny
    ckpt_fail = peel.DecompileCheckpoint(lst)
    orig_lg_va = run_orig.logits[vs:]
    ab_all = peel._zero_ablate_map(lst, seed_u, n, torch.device("cpu"), torch.float32)
    lg_whole_zero = ckpt_fail.run_hybrid(x[vs:], ablate=ab_all, logits_only=True).logits
    kl_whole_zero, _ = peel._kl_tail(orig_lg_va, lg_whole_zero)
    assert kl_whole_zero > 0.25, f"Expected whole-unit zeroing to hurt KL strongly, got {kl_whole_zero}"

    # 3. End-to-end `peel_step` commits operator peel via mocked deterministic provenance
    fake_dres = types.SimpleNamespace(
        program=prog_ind,
        provenance=[{
            "name": "ind-copy",
            "kind": "induction",
            "units": list(seed_u),
            "bank_dof": D * d * 3,
            "expr_dof": 3,
            "score_expr": ["*", ["one-hot", "ind-copy"], 1.0],
            "notes": "multiplexed induction copy",
        }],
        hole_fraction=1.0,
        eval_agree=None,
        rep_graph={},
    )
    monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: fake_dres)

    ckpt = peel.DecompileCheckpoint(lst)
    pcfg = peel.PeelConfig(
        use_mechanistic=True, use_search=False, simplify_first=False,
        max_cum_kl=0.10, max_cum_tail_kl=0.50, max_step_kl_inc=0.05,
        min_explained=0.15, device="cpu", dtype=torch.float32,
    )
    rec = peel.peel_step(ckpt, x, cfg=pcfg, device="cpu", dtype=torch.float32)
    assert len(rec["committed"]) == 1
    assert len(ckpt.circuits) == 1
    c_op = ckpt.circuits[0]
    assert c_op.peel_mode == "operator"
    assert 0.02 <= c_op.peeled_energy_frac <= 0.90
    assert rec["cum_kl"] < 0.05
    # Causal necessity verified: `ctrl_kl` (`M_{W_O - ΔW_O} + 0`) >= 1.5 * `local_kl`!
    assert c_op.ctrl_kl >= 1.5 * c_op.local_kl and c_op.ctrl_kl > 0.01
    # Honest unit accounting: contextual channels 6..11 are STILL LIVE in `remainder`, so they are NOT in `peeled_units`!
    assert ckpt.remainder_units >= V
    assert not any(f"L0 OV 0.{V + c}" in ckpt.peeled_units for c in range(V))
    st = ckpt.stats()
    assert st["operator_peels"] == 1 and st["subspace_peels"] == 0
    assert abs(st["peeled_energy_units"] - round(D * c_op.peeled_energy_frac, 4)) < 1e-4

    # 4. Rollback test: rejecting on tight budget OR causal-necessity failure restores W_O bit-for-bit!
    ckpt_rb = peel.DecompileCheckpoint(lst)
    wo_before_rb = ckpt_rb.remainder.layers[0].ov[0, :, 2, :].copy()
    bad_br = peel.SiteBridge(
        layer=0, sublayer="attn", feat_kind="tok_scalar", domain=V,
        W=np.zeros((1, d), dtype=np.float32), b=np.zeros(d, dtype=np.float32),
        proj=np.array([0.0, 0.0], dtype=np.float32),  # zero bridge -> fails causal necessity!
    )
    bad_cand = peel.PeeledCircuit(
        name="bad-op", kind="induction", expr=ind_expr, units=list(seed_u),
        bridges=[bad_br], peel_mode="operator", peeled_energy_frac=op_efrac,
    )
    ok_rb, _, _, reason_rb = peel._commit_circuit_if_cum_ok(
        ckpt_rb, bad_cand, x[vs:], orig_lg_va,
        peel.PeelConfig(max_cum_kl=10.0, max_cum_tail_kl=20.0, max_step_kl_inc=10.0, device="cpu", dtype=torch.float32),
        orig_lse_val=peel._precompute_lse(orig_lg_va),
        hyb_logits_val=orig_lg_va, hyb_lse_val=peel._precompute_lse(orig_lg_va),
        active_mask_val=(~sv_ind.is_none[vs:]),
        device="cpu", dtype=torch.float32, cur_cum_kl=0.0,
        weight_deltas=op_wd,
    )
    assert ok_rb is False and reason_rb == "causal_necessity"
    assert np.array_equal(ckpt_rb.remainder.layers[0].ov[0, :, 2, :], wo_before_rb)
    assert len(ckpt_rb.circuits) == 0

    # 5. Direct `commit_circuit(..., weight_deltas=...)` supports site-keyed `{(l, sub, h): dw_o}` format
    #    and zeroes residual rows below 1e-5 into `peeled_units` while leaving live rows out of `peeled_units`!
    ckpt_dir_wd = peel.DecompileCheckpoint(lst)
    dw_head = np.zeros((D, d), dtype=np.float32)
    dw_head[0] = ckpt_dir_wd.remainder.layers[0].ov[0, 0, 2].copy()   # exact full subtraction -> residual < 1e-5
    dw_head[6] = 0.25 * ckpt_dir_wd.remainder.layers[0].ov[0, 6, 2]   # partial subtraction -> stays live!
    ckpt_dir_wd.commit_circuit(
        peel.PeeledCircuit(
            name="direct-wd", kind="induction", expr=ind_expr,
            units=["L0 OV 0.0", "L0 OV 0.6"], bridges=[],
            peel_mode="operator", peeled_energy_frac=0.5,
        ),
        weight_deltas={(0, "attn", 0): dw_head},
    )
    assert ckpt_dir_wd.peeled_units == {"L0 OV 0.0"}
    assert "L0 OV 0.6" not in ckpt_dir_wd.peeled_units
    assert ckpt_dir_wd.stats()["operator_peels"] == 1
    assert abs(ckpt_dir_wd.stats()["peeled_energy_units"] - 1.0) < 1e-6

    # 6. Serialization roundtrip (`save()` / `load()`) preserves `peel_mode`, `peeled_energy_frac`, valid Listing, and logits!
    lg_before_save = ckpt.run_hybrid(x[vs:], logits_only=True).logits
    sdir = ckpt.save(tmp_path / "op_ckpt", write_etaoin=True)
    assert (sdir / "remainder.etaoin").exists()
    reloaded = peel.DecompileCheckpoint.load(sdir, orig=lst)
    assert len(reloaded.circuits) == 1
    assert reloaded.circuits[0].peel_mode == "operator"
    assert abs(reloaded.circuits[0].peeled_energy_frac - c_op.peeled_energy_frac) < 1e-6
    assert reloaded.stats() == ckpt.stats()
    lg_after_load = reloaded.run_hybrid(x[vs:], logits_only=True).logits
    assert float((lg_before_save - lg_after_load).abs().max().item()) < 1e-5


def test_a1_subspace_wo_projection_multiplexed_bank_and_double_gate(tmp_path, monkeypatch):
    """[A1] Static low-rank orthogonal subspace peel `W_O (I - U U^T)` on a multiplexed 6-unit MLP bank:
    projects `U` out orthogonally while leaving `U^⊥` exact, enforces Anti-FM1 Double Gate, preserves
    honest unit accounting, and roundtrips through `save()`/`load()`."""
    import types
    import tga_algzoo.decompile as dec_mod

    rng = np.random.default_rng(20263)
    d, V, n, M = 16, 8, 6, 6
    embed = np.zeros((V, d), dtype=np.float32)
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
        reads[t, t] = 1.5
    # Subspace U: dim 8 (boosts class 0); Orthogonal U^⊥: dims 9..13 (boosts classes 2..6 strongly!)
    reads[0, 8] = 1.5
    for k in range(5):
        reads[2 + k, 9 + k] = 2.0
    pos = np.zeros((n, d), dtype=np.float32)
    pos[0, 14] = 1.0    # BOS marker (statistically independent of token identity `in`!)
    pos[1:, 15] = 1.0   # non-BOS marker (keeps ||embed + pos|| constant across all t!)

    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((M, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    # 6 MLP units (realistic LM activation scale after RMSNorm's sqrt(d/2) factor!):
    #   - Unit 0 fires ONLY on BOS `(= pos 0)` (dim 14) and writes along dim 8 (subspace U, ~12% of bank write energy)
    #   - Units 1..5 fire on `in == 2..6` and write LARGE orthogonal signals along dims 9..13 (~88% of bank energy!)
    ly.mlp[0, 0, 14] = 1.0
    ly.mlp[0, 1, 14] = 1.0
    ly.mlp[0, 2, 8] = 0.30
    for k in range(5):
        u_i = 1 + k
        ly.mlp[u_i, 0, 2 + k] = 1.0
        ly.mlp[u_i, 1, 2 + k] = 1.0
        ly.mlp[u_i, 2, 9 + k] = 0.40

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=True,
        heads=1, head_dim=2, mlp_dim=M, d=d, vocab=V, out=V,
        embed=embed, pos=pos, layers=[ly], reads=reads,
    )
    x = torch.randint(0, V, (80, n), generator=torch.Generator().manual_seed(20264))
    vs = 40
    bank_u = [f"L0 MLP {m}" for m in range(M)]
    sub_expr = ["=", "pos", 0]
    prog_sub = shrdlu.Program(
        arch="btga", n=n, vocab=V, out=V, readout="all",
        body=[["define", "bos-sub", sub_expr], ["vote", "bos-sub", ["vec", 0], 1.0]],
        bidirectional=False, ape=True,
    )
    ev_sub = shrdlu.eval_program(prog_sub, x)
    feats_sub, fk_sub, fd_sub = peel._stream_to_features(ev_sub.env["bos-sub"], lst)
    run_orig = interp.interpret(lst, x, dtype=torch.float32, device="cpu")

    # 1. Verify `_fit_subspace_wo_peel` projects U out orthogonally and keeps U^⊥ exact
    sub_fit = peel._fit_subspace_wo_peel(lst, run_orig, bank_u, feats_sub, fk_sub, fd_sub, vs, min_r2_sub=0.55)
    assert sub_fit is not None
    sub_br, sub_wd, sub_efrac, r2_sub_tr, r2_sub_va, U_sub, _ = sub_fit
    assert U_sub.shape == (d, 1)
    assert r2_sub_tr >= 0.90 and r2_sub_va >= 0.90
    assert 0.02 <= sub_efrac <= 0.90
    W_O_orig = ly.mlp[:, 2, :].astype(np.float64)
    dW_O_mat = np.stack([w for _, w in sub_wd], axis=0).astype(np.float64)
    W_O_rem = W_O_orig - dW_O_mat
    # Exact orthogonality: `(W_O_rem @ U) ≈ 0` and `(W_O_rem @ U_perp) == (W_O_orig @ U_perp)`!
    assert float(np.max(np.abs(W_O_rem @ U_sub))) < 1e-5
    P_perp = np.eye(d, dtype=np.float64) - U_sub @ U_sub.T
    assert float(np.max(np.abs((W_O_rem - W_O_orig) @ P_perp))) < 1e-5
    # And because BOS is independent of `in`, `U` aligns closely with dim 8 (leaving dims 9..13 near-untouched!)
    assert abs(float(U_sub[8, 0])) > 0.98

    # 2. End-to-end `peel_step` commits `peel_mode == "subspace"` cleanly through Double Gate!
    fake_dres = types.SimpleNamespace(
        program=prog_sub,
        provenance=[{
            "name": "bos-sub",
            "kind": "subspace-bank",
            "units": list(bank_u),
            "bank_dof": M * d * 3,
            "expr_dof": 2,
            "score_expr": ["vote", "bos-sub", ["vec", 0], 1.0],
            "notes": "multiplexed subspace bank",
        }],
        hole_fraction=1.0,
        eval_agree=None,
        rep_graph={},
    )
    monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: fake_dres)

    ckpt = peel.DecompileCheckpoint(lst)
    pcfg = peel.PeelConfig(
        use_mechanistic=True, use_search=False, simplify_first=False,
        max_cum_kl=0.05, max_cum_tail_kl=0.25, max_step_kl_inc=0.05,
        min_explained=0.15, device="cpu", dtype=torch.float32,
    )
    rec = peel.peel_step(ckpt, x, cfg=pcfg, device="cpu", dtype=torch.float32)
    assert len(rec["committed"]) == 1
    c_sub = ckpt.circuits[0]
    assert c_sub.peel_mode == "subspace"
    assert rec["cum_kl"] < 0.01
    assert c_sub.ctrl_kl >= 1.5 * c_sub.local_kl and c_sub.ctrl_kl > 0.01
    # Still-live orthogonal units 1..5 are NOT falsely counted in `peeled_units`!
    assert ckpt.remainder_units >= 5
    assert not any(f"L0 MLP {k}" in ckpt.peeled_units for k in range(1, 6))
    st = ckpt.stats()
    assert st["subspace_peels"] == 1 and st["operator_peels"] == 0
    assert abs(st["peeled_energy_units"] - round(M * c_sub.peeled_energy_frac, 4)) < 1e-4

    # 3. Anti-FM1 Double Gate rejects spurious zero-bridge subspace peel and rolls back W_O bit-for-bit!
    ckpt_rb = peel.DecompileCheckpoint(lst)
    w_before_rb = ckpt_rb.remainder.layers[0].mlp[:, 2, :].copy()
    bad_sub_br = peel.SiteBridge(
        layer=0, sublayer="mlp", feat_kind=fk_sub, domain=fd_sub,
        W=np.zeros((1, d), dtype=np.float32), b=np.zeros(d, dtype=np.float32),
    )
    bad_sub_cand = peel.PeeledCircuit(
        name="bad-sub", kind="subspace-bank", expr=sub_expr, units=list(bank_u),
        bridges=[bad_sub_br], peel_mode="subspace", peeled_energy_frac=sub_efrac,
    )
    orig_lg_va = run_orig.logits[vs:]
    ok_rb, _, _, reason_rb = peel._commit_circuit_if_cum_ok(
        ckpt_rb, bad_sub_cand, x[vs:], orig_lg_va,
        peel.PeelConfig(max_cum_kl=10.0, max_cum_tail_kl=20.0, max_step_kl_inc=10.0, device="cpu", dtype=torch.float32),
        orig_lse_val=peel._precompute_lse(orig_lg_va),
        hyb_logits_val=orig_lg_va, hyb_lse_val=peel._precompute_lse(orig_lg_va),
        cand_feats_val=feats_sub[vs:],
        active_mask_val=torch.as_tensor(feats_sub[vs:, :, 0] > 0.5, dtype=torch.bool),
        device="cpu", dtype=torch.float32, cur_cum_kl=0.0,
        weight_deltas=sub_wd,
    )
    assert ok_rb is False and reason_rb == "causal_necessity"
    assert np.array_equal(ckpt_rb.remainder.layers[0].mlp[:, 2, :], w_before_rb)

    # 4. Save/load roundtrip preserves subspace peel & exact hybrid logits
    lg_pre = ckpt.run_hybrid(x[vs:], logits_only=True).logits
    sdir = ckpt.save(tmp_path / "sub_ckpt", write_etaoin=True)
    reloaded = peel.DecompileCheckpoint.load(sdir, orig=lst)
    assert reloaded.circuits[0].peel_mode == "subspace"
    assert reloaded.stats() == st
    lg_post = reloaded.run_hybrid(x[vs:], logits_only=True).logits
    assert float((lg_pre - lg_post).abs().max().item()) < 1e-5


def test_u8_two_tier_schedule_prioritizes_late_backbone_before_early_low_r2(monkeypatch):
    """[U8] Two-tier KL-efficiency schedule on a 4L model:
    Pass 1 commits late-layer high-R² (`>= 0.50`) and exempt structural/BOS circuits across `0..L-1`
    BEFORE Pass 2 spends budget on early-layer low-R² (`0.15..0.49`) plain lexical features;
    also verifies `max_bands` slicing and single-pass backwards compatibility for `L <= 3`."""
    import types
    import tga_algzoo.decompile as dec_mod

    d, V, n = 14, 8, 6
    embed = np.zeros((V, d), dtype=np.float32)
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
        reads[t, t] = 1.5
    pos = np.zeros((n, d), dtype=np.float32)
    pos[0, 11] = 1.0   # BOS marker on dim 11
    pos[1:, 12] = 1.0  # non-BOS marker on dim 12 (keeps residual norm uniform across positions!)
    reads[4, 8] = 2.0   # L0 noisy lexical write
    reads[5, 9] = 2.5   # L1 BOS write
    reads[6, 10] = 3.0  # L3 clean high-R² lexical write

    def _empty_ly() -> asm.Layer:
        return asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )

    # L0 MLP 0: polysemantic noisy lexical unit firing on `in in {1, 2, 3}` (so `(= in 1)` alone has R² ~ 0.25..0.35!)
    ly0 = _empty_ly()
    ly0.mlp[0, 0, 1] = 0.8
    ly0.mlp[0, 1, 1] = 0.8
    ly0.mlp[0, 0, 2] = 0.8
    ly0.mlp[0, 1, 2] = 0.8
    ly0.mlp[0, 0, 3] = 0.8
    ly0.mlp[0, 1, 3] = 0.8
    ly0.mlp[0, 2, 8] = 0.20

    # L1 MLP 0: structural BOS unit firing on `(= pos 0)` (dim 11) + secondary trigger on token 7 -> moderate R² ~ 0.40,
    # exempt from Pass-1 plain-lexical tightening!
    ly1 = _empty_ly()
    ly1.mlp[0, 0, 11] = 0.9
    ly1.mlp[0, 1, 11] = 0.9
    ly1.mlp[0, 0, 7] = 0.5
    ly1.mlp[0, 1, 7] = 0.5
    ly1.mlp[0, 2, 9] = 0.20

    # L2: empty
    ly2 = _empty_ly()

    # L3 MLP 0: clean high-R² (`~0.99`) lexical unit firing strictly on `(= in 0)`!
    ly3 = _empty_ly()
    ly3.mlp[0, 0, 0] = 1.0
    ly3.mlp[0, 1, 0] = 1.0
    ly3.mlp[0, 2, 10] = 0.30

    lst4 = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=True,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=pos, layers=[ly0, ly1, ly2, ly3], reads=reads,
    )
    x = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(20265))

    def _fake_decompile(_lst, _x, **kw):
        lr = kw.get("layer_range") or (0, 4)
        lo, hi = int(lr[0]), int(lr[1])
        body: list = []
        provs: list[dict] = []
        if lo <= 0 < hi:
            body.append(["define", "l0-noisy-lex", ["=", "in", 1]])
            provs.append({
                "name": "l0-noisy-lex", "kind": "mlp-feature",
                "units": ["L0 MLP 0"], "bank_dof": 36, "expr_dof": 2,
                "notes": "low-R2 early lexical feature",
            })
        if lo <= 1 < hi:
            body.append(["define", "l1-bos", ["=", "pos", 0]])
            provs.append({
                "name": "l1-bos", "kind": "bos",
                "units": ["L1 MLP 0"], "bank_dof": 36, "expr_dof": 2,
                "notes": "structural BOS anchor",
            })
        if lo <= 3 < hi:
            body.append(["define", "l3-clean-lex", ["=", "in", 0]])
            provs.append({
                "name": "l3-clean-lex", "kind": "mlp-feature",
                "units": ["L3 MLP 0"], "bank_dof": 36, "expr_dof": 2,
                "notes": "high-R2 late lexical feature",
            })
        body.append(0)
        prog = shrdlu.Program(
            arch="btga", n=n, vocab=V, out=V, readout="all",
            body=body, bidirectional=False, ape=True,
        )
        return types.SimpleNamespace(
            program=prog, provenance=provs, hole_fraction=1.0, eval_agree=None, rep_graph={},
        )

    monkeypatch.setattr(dec_mod, "decompile", _fake_decompile)

    ckpt4 = peel.DecompileCheckpoint(lst4)
    pcfg4 = peel.PeelConfig(
        two_tier_schedule=True, min_explained=0.15,
        max_cum_kl=0.50, max_cum_tail_kl=2.0, max_step_kl_inc=0.25,
        simplify_first=False, use_search=False,
        device="cpu", dtype=torch.float32,
    )
    res4 = peel.peel_loop(ckpt4, x, layers_per_band=1, max_outer_rounds=1, cfg=pcfg4, device="cpu", dtype=torch.float32)

    # Pass 1 (`schedule_tier == 1`) + Pass 2 (`schedule_tier == 2`) both ran, with tighter RD cap in Pass 1!
    assert len(res4["sweeps"]) == 2
    assert res4["sweeps"][0]["schedule_tier"] == 1
    assert res4["sweeps"][1]["schedule_tier"] == 2
    assert res4["sweeps"][0]["bands"][0]["rd_cap_per_unit"] < res4["sweeps"][1]["bands"][0]["rd_cap_per_unit"]

    pass1_committed = [nm for b in res4["sweeps"][0]["bands"] for nm in b["committed"]]
    pass2_committed = [nm for b in res4["sweeps"][1]["bands"] for nm in b["committed"]]
    # Pass 1 commits late-layer high-R² `l3-clean-lex` AND exempt structural `l1-bos`, skipping noisy `l0-noisy-lex`!
    assert "l3-clean-lex" in pass1_committed
    assert "l1-bos" in pass1_committed
    assert "l0-noisy-lex" not in pass1_committed
    # Pass 2 then commits `l0-noisy-lex` with the remaining budget!
    assert "l0-noisy-lex" in pass2_committed
    commit_order = [c.name for c in ckpt4.circuits]
    assert commit_order.index("l3-clean-lex") < commit_order.index("l0-noisy-lex")

    # Verify `max_bands=2` slices bands cleanly!
    ckpt4_mb = peel.DecompileCheckpoint(lst4)
    res_mb = peel.peel_loop(
        ckpt4_mb, x, layers_per_band=1, max_bands=2, max_outer_rounds=1,
        cfg=peel.PeelConfig(
            two_tier_schedule=False, min_explained=0.15, max_cum_kl=0.50, max_cum_tail_kl=2.0,
            simplify_first=False, use_search=False, device="cpu", dtype=torch.float32,
        ),
        device="cpu", dtype=torch.float32,
    )
    assert len(res_mb["sweeps"]) == 1 and len(res_mb["sweeps"][0]["bands"]) == 2

    # Verify L <= 3 stays single-pass even when `two_tier_schedule=True`!
    lst2 = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=True,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=pos, layers=[ly0, ly3], reads=reads,
    )
    ckpt2 = peel.DecompileCheckpoint(lst2)
    res2 = peel.peel_loop(ckpt2, x, layers_per_band=1, max_outer_rounds=1, cfg=pcfg4, device="cpu", dtype=torch.float32)
    assert len(res2["sweeps"]) == 1 and "schedule_tier" not in res2["sweeps"][0]


def test_wave3c_site_rr_cache_rollback_no_poison_and_max_resume_site():
    """[Wave 3C P0 + P2-Perf] Weight-space peel apply + rollback must bump `_site_rr_inject_cache`
    so rejected weight deltas never poison cached site-level `r-refine` injections, and
    `max_resume_site="L0 mlp"` skips `L0 attn` while matching full `run_hybrid` logits."""
    d, V, n = 10, 6, 6
    embed = np.zeros((V, d), dtype=np.float32)
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
        reads[t, t] = 2.0
    reads[2, 7] = 3.0
    reads[3, 8] = 3.0

    def _empty_ly() -> asm.Layer:
        return asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )

    # L0 MLP 0 pushes token 0 -> draft top1 becomes token 2 strongly; L1 MLP 0 is a site r-refine on top == 2!
    ly0 = _empty_ly()
    ly0.mlp[0, 0, 0] = 3.0
    ly0.mlp[0, 1, 0] = 3.0
    ly0.mlp[0, 2, 7] = 4.0
    ly1 = _empty_ly()
    ly1.mlp[1, 0, 1] = 2.0
    ly1.mlp[1, 1, 1] = 2.0
    ly1.mlp[1, 2, 9] = 1.0

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly0, ly1], reads=reads,
    )
    x = torch.randint(0, V, (32, n), generator=torch.Generator().manual_seed(30101))
    x[:, 0] = 0
    x_va = x[16:]

    # Commit a site-level r-refine at L1 mlp triggered by `top == 2`
    W_rr = np.zeros((1, d), dtype=np.float32)
    W_rr[0, 8] = 2.0
    c_rr = peel.PeeledCircuit(
        name="rr-l1", kind="r-refine", expr=["vote", ["=", "top", 2], ["vec", 3], 1.0],
        units=["L1 MLP 0"],
        bridges=[peel.SiteBridge(layer=1, sublayer="mlp", feat_kind="scalar", domain=2, W=W_rr, b=np.zeros(d, dtype=np.float32))],
        score_exprs=[["vote", ["=", "top", 2], ["vec", 3], 1.0]], draft_trig=[2],
    )
    ckpt = peel.DecompileCheckpoint(lst, circuits=[c_rr])
    peel._zero_units_inplace(ckpt.remainder, ["L1 MLP 0"])
    ckpt.invalidate_remainder_units(invalidate_cache=True)

    # Populate `_site_rr_inject_cache` on clean remainder
    prep = interp.prepare_listing(ckpt.remainder, device=torch.device("cpu"), dtype=torch.float32, logits_only=False)
    base_run = ckpt.run_hybrid(x_va, logits_only=False, prepared_rem=prep)
    lg_before = ckpt.run_hybrid(x_va, logits_only=True, prepared_rem=prep).logits.clone()
    assert len(ckpt._site_rr_inject_cache) == 1
    rr_ver_before = ckpt._rr_cache_version

    # Verify `max_resume_site="L0 mlp"` matches full `run_hybrid` logits cleanly
    lg_resume = ckpt.run_hybrid(
        x_va, logits_only=True, prepared_rem=prep,
        base_segments=[(0, 16, base_run, 0, 16)], max_resume_site="L0 mlp",
    ).logits
    assert torch.allclose(lg_resume, lg_before, atol=1e-5)

    # Attempt a weight-space peel at L0 MLP 0 that kills L0 MLP 0's write (so top1 != 2 during zero_out!)
    # with a zero bridge -> MUST fail `causal_necessity`, roll back W_O AND bump `_rr_cache_version`!
    wd_kill = [("L0 MLP 0", ckpt.remainder.layers[0].mlp[0, 2, :].copy())]
    bad_cand = peel.PeeledCircuit(
        name="bad-l0-sub", kind="subspace-bank", expr=["=", "in", 0],
        units=["L0 MLP 0"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=np.zeros((1, d), dtype=np.float32), b=np.zeros(d, dtype=np.float32))],
        peel_mode="subspace", peeled_energy_frac=0.5,
    )
    ok, _, _, reason = peel._commit_circuit_if_cum_ok(
        ckpt, bad_cand, x_va, lg_before,
        peel.PeelConfig(max_cum_kl=10.0, max_cum_tail_kl=20.0, max_step_kl_inc=10.0, device="cpu", dtype=torch.float32),
        prepared_rem=prep, orig_lse_val=peel._precompute_lse(lg_before),
        hyb_logits_val=lg_before, hyb_lse_val=peel._precompute_lse(lg_before),
        base_val_segments=[(0, 16, base_run, 0, 16)],
        device=torch.device("cpu"), dtype=torch.float32, cur_cum_kl=0.0,
        weight_deltas=wd_kill,
    )
    assert ok is False and reason == "causal_necessity"
    assert ckpt._rr_cache_version >= rr_ver_before + 2
    assert len(ckpt._site_rr_inject_cache) == 0
    # After rollback, `run_hybrid(x_va)` MUST match `lg_before` bit-for-bit (zero cache poisoning!)
    lg_after = ckpt.run_hybrid(x_va, logits_only=True, prepared_rem=prep).logits
    assert torch.allclose(lg_after, lg_before, atol=1e-6)


def test_wave3c_multihead_po_operator_peel_and_vec_ema_operator_peel(monkeypatch):
    """[Wave 3C P0] Multi-head `H=4, D=16, d=64` noiseless `P_O`-projected induction operator peel
    passes with `efrac >= 0.02` & `hyb/rem < 0.75`, builds unconditional `op_fb_pack` fallback,
    and 2-DOF `vec-ema` unigram-cache operator peel commits cleanly through Anti-FM1 Double Gate."""
    import types
    import tga_algzoo.decompile as dec_mod

    rng = np.random.default_rng(30201)
    n, d, V, H, D = 8, 64, 16, 4, 16
    # Dense random W_U across all 64 dims so 75% of W_U energy lies OUTSIDE Head 1's 16D rowspan(W_O)!
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    pos = np.zeros((n, d), dtype=np.float32)
    for p in range(n):
        pos[p, 48 + p] = 1.0
    reads = (rng.normal(0.0, 1.0, (V, d)) / np.sqrt(d) * 3.0).astype(np.float32)

    # Head 1's 16D orthogonal subspace Q_H1 (rows 0..7 for induction in span(Q_H1[:, :8]), rows 8..15 for contextual!)
    Q_H1, _ = np.linalg.qr(rng.normal(0.0, 1.0, (d, D)))
    Q_ind_sub = Q_H1[:, :8]       # [64, 8]
    Q_ctx_sub = Q_H1[:, 8:16]     # [64, 8]
    P_O_h1 = Q_H1 @ Q_H1.T        # [64, 64], rank 16 << 64!

    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32)[None], (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
    )
    # Head 1 attends sharply to j = t - 1 (for t >= 1) and j = 0 (for t == 0)
    for p in range(n - 1):
        ly.q[1, p, 48 + p + 1] = 10.0
        ly.k[1, p, 48 + p] = 10.0
    ly.q[1, n - 1, 48] = 10.0
    ly.k[1, n - 1, 48] = 10.0

    # Channels 0..7 of Head 1: write exact `alpha * (W_U[prev] @ P_O_h1)` in span(Q_ind_sub)
    # Using V_c = (W_U @ Q_ind_sub)[:, c] on embed dims 0..V-1 and W_O_c = alpha * Q_ind_sub[:, c]^T!
    alpha_true = 1.2
    U_in_ind = reads @ Q_ind_sub  # [V, 8]
    for c in range(8):
        ly.ov[1, c, 0, 49 : 48 + n] = 6.0
        ly.ov[1, c, 0, 48] = -12.0
        ly.ov[1, c, 1, :V] = U_in_ind[:, c].astype(np.float32)
        ly.ov[1, c, 2, :] = (alpha_true * Q_ind_sub[:, c]).astype(np.float32)
    # Channels 8..15 of Head 1: orthogonal contextual writes in span(Q_ctx_sub) (~70% of ||W_O||_F^2)
    for c in range(8):
        ch = 8 + c
        ly.ov[1, ch, 0, c] = 5.0
        ly.ov[1, ch, 0, 48 : 48 + n] = -1.5
        ly.ov[1, ch, 1, 48 : 48 + n] = 1.0
        ly.ov[1, ch, 2, :] = (2.0 * Q_ctx_sub[:, c]).astype(np.float32)
    # Also ensure reads only has nonzero energy inside Q_ind_sub vs full 64D — keep reads full 64D,
    # and zero Q_ctx_sub projection of reads so contextual channels don't cancel induction!
    reads_orth = (reads - (reads @ Q_ctx_sub) @ Q_ctx_sub.T).astype(np.float32)
    # Keep huge out-of-subspace energy in the remaining 48 dims (75% of d=64!)
    assert float(np.sum((reads_orth @ P_O_h1) ** 2)) / float(np.sum(reads_orth ** 2)) < 0.35
    # Re-align U_in_ind with reads_orth
    U_in_ind = reads_orth @ Q_ind_sub
    for c in range(8):
        ly.ov[1, c, 1, :V] = U_in_ind[:, c].astype(np.float32)

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=True,
        heads=H, head_dim=D, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=pos, layers=[ly], reads=reads_orth,
    )
    x = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(30202))
    vs = 32
    seed_u = [f"L0 OV 1.{c}" for c in range(D)]
    ind_expr = ["prev", "in", 1, "'none"]
    prog_ind = shrdlu.Program(
        arch="btga", n=n, vocab=V, out=V, readout="all",
        body=[["define", "ind-copy", ind_expr], ["*", ["one-hot", "ind-copy"], 1.0]],
        bidirectional=False, ape=True,
    )
    sv_ind = shrdlu.eval_program(prog_ind, x).env["ind-copy"]
    run_orig = interp.interpret(lst, x, dtype=torch.float32, device="cpu")

    op_fit = peel._fit_operator_wo_peel(lst, lst, run_orig, seed_u, sv_ind, vs)
    assert op_fit is not None, "Multi-head H=4 D=16 d=64 P_O-projected operator peel must succeed!"
    op_br, op_wd, op_efrac, op_r2_all, op_r2_act, _ = op_fit
    assert 0.02 <= op_efrac <= 0.90
    assert op_r2_all >= 0.90 and op_r2_act >= 0.90
    assert op_br.proj is not None and op_br.proj.shape == (2, d, d)
    assert float(np.linalg.norm(op_br.proj[0])) < 1e-8
    # Verify `op_br.proj[1]` lies strictly inside `rowspan(W_O)` (`P_O_h1 @ M == M`)!
    P_perp_h1 = np.eye(d, dtype=np.float64) - P_O_h1
    assert float(np.linalg.norm(op_br.proj[1].astype(np.float64) @ P_perp_h1)) < 1e-5

    # Also test 2-DOF `vec-ema` operator peel on a slow bGDN head!
    ema_rho = 0.75
    d_e, V_e, n_e, D_e = 32, 12, 10, 8
    rng_e = np.random.default_rng(30203)
    embed_e = np.eye(V_e, d_e, dtype=np.float32)
    reads_e = (rng_e.normal(0.0, 1.0, (V_e, d_e)) / np.sqrt(d_e) * 3.0).astype(np.float32)
    Q_e, _ = np.linalg.qr(rng_e.normal(0.0, 1.0, (d_e, D_e)))
    Q_ema = Q_e[:, :4]
    Q_ctx_e = Q_e[:, 4:8]
    reads_e = (reads_e - (reads_e @ Q_ctx_e) @ Q_ctx_e.T).astype(np.float32)

    ly_e = asm.Layer(
        mixer="btga",
        q=np.zeros((1, D_e, d_e), dtype=np.float32),
        k=np.zeros((1, D_e, d_e), dtype=np.float32),
        B=np.eye(D_e, dtype=np.float32)[None],
        ov=np.zeros((1, D_e, 3, d_e), dtype=np.float32),
        mlp=np.zeros((2, 3, d_e), dtype=np.float32),
        gamma=np.ones((1, D_e), dtype=np.float32),
    )
    for c in range(4):
        ly_e.ov[0, c, 2, :] = (1.0 * Q_ema[:, c]).astype(np.float32)
    for c in range(4):
        ly_e.ov[0, 4 + c, 2, :] = (1.8 * Q_ctx_e[:, c]).astype(np.float32)
    lst_e = asm.Listing(
        arch="btga", n=n_e, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=D_e, mlp_dim=2, d=d_e, vocab=V_e, out=V_e,
        embed=embed_e, pos=np.zeros((n_e, d_e), dtype=np.float32), layers=[ly_e], reads=reads_e,
    )
    x_e = torch.randint(0, V_e, (48, n_e), generator=torch.Generator().manual_seed(30204))
    ema_expr = ["ema", ema_rho, ["one-hot", "in", V_e]]
    F_ema_true = peel._eval_vec_ema_proj_features(
        ema_rho, "in", Q_ema.astype(np.float32), lst_e, x_e, include_none_col=False, basis="W_U",
    )
    assert F_ema_true is not None
    # Synthetic run where OV channels 0..3 carry `F_ema_true` and channels 4..7 carry independent contextual signal!
    ctx_sig = rng_e.normal(0.0, 1.0, (48, n_e, 4)).astype(np.float32)
    ov_synth = torch.as_tensor(np.concatenate([F_ema_true.astype(np.float32), ctx_sig], axis=-1), dtype=torch.float32)
    fake_run = interp.Run(logits=torch.zeros((48, n_e, V_e)), resid={}, layers=[{"ov": ov_synth}])
    vop = peel._fit_vec_ema_operator_wo_peel(
        lst_e, lst_e, fake_run, [f"L0 OV 0.{c}" for c in range(D_e)], ema_expr, x_e, None, 24,
    )
    assert vop is not None
    vop_br, vop_wd, vop_efrac, vop_r2, _, _ = vop
    assert vop_br.feat_kind == "tok_proj" and vop_br.basis == "W_U"
    assert 0.02 <= vop_efrac <= 0.90 and vop_r2 >= 0.90
    assert len(vop_wd) == D_e


def test_wave3c_tok_proj_permuted_control_non_bypass():
    """[Wave 3C P1] `_build_permuted_control_inject` must NOT bypass `tok_proj` subspace peels
    (even when `cand_feats_val=None`), and `_commit_circuit_if_cum_ok` must evaluate `kl_perm_active`."""
    rng = np.random.default_rng(30301)
    d, V, n, M = 16, 12, 6, 4
    embed = np.zeros((V, d), dtype=np.float32)
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
        reads[t, t] = 2.0
    reads[0, 12] = 2.5
    reads[1, 13] = 2.5

    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((M, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    ly.mlp[0, 0, 0] = 2.0
    ly.mlp[0, 1, 0] = 2.0
    ly.mlp[0, 2, 12] = 0.8
    for k in range(3):
        ly.mlp[1 + k, 0, 2 + k] = 2.0
        ly.mlp[1 + k, 1, 2 + k] = 2.0
        ly.mlp[1 + k, 2, 13 + (k % 3)] = 0.9
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=M, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly], reads=reads,
    )
    x = torch.randint(0, V, (48, n), generator=torch.Generator().manual_seed(30302))
    vs = 24
    x_va = x[vs:]
    U_r = np.zeros((d, 2), dtype=np.float32)
    U_r[0, 0] = 1.0
    U_r[1, 1] = 1.0
    ema_expr = ["ema", 0.5, ["one-hot", "in", V]]
    br_tp = peel.SiteBridge(
        layer=0, sublayer="mlp", feat_kind="tok_proj", domain=V,
        W=rng.normal(0.0, 0.5, (3, d)).astype(np.float32),
        b=np.zeros(d, dtype=np.float32),
        proj=U_r, basis="W_E",
    )
    cand_tp = peel.PeeledCircuit(
        name="tp-sub", kind="vec-ema", expr=ema_expr,
        units=[f"L0 MLP {m}" for m in range(M)],
        bridges=[br_tp], peel_mode="subspace", peeled_energy_frac=0.25,
    )
    ckpt = peel.DecompileCheckpoint(lst)
    pcfg = peel.PeelConfig(device="cpu", dtype=torch.float32)

    # 1. With `cand_feats_val=None`, `_build_permuted_control_inject` MUST still compute a non-empty permuted delta!
    perm_inj = peel._build_permuted_control_inject(
        ckpt, cand_tp, x_va, pcfg,
        sv_v=None, cand_feats_val=None, ev_val_env=None,
        encode_token=None, device=torch.device("cpu"), dtype=torch.float32,
    )
    assert (0, "mlp") in perm_inj
    orig_delta = peel._eval_bridge_delta(br_tp, None, lst, x_va, expr=ema_expr)
    assert orig_delta is not None
    assert not torch.allclose(perm_inj[(0, "mlp")], torch.as_tensor(orig_delta, dtype=torch.float32), atol=1e-5)

    # 2. End-to-end `_commit_circuit_if_cum_ok` on a real `tok_proj` subspace peel MUST populate `kl_perm_active`!
    run_orig = interp.interpret(lst, x, dtype=torch.float32, device="cpu")
    in_expr = "in"
    sv_in = shrdlu.StreamVal(x.to(torch.int64), kind="int", domain=V)
    feats_tp = peel._eval_tok_proj_features(sv_in, in_expr, U_r, lst, x, include_none_col=True, basis="W_E")
    assert feats_tp is not None
    sub_fit = peel._fit_subspace_wo_peel(
        lst, run_orig, [f"L0 MLP {m}" for m in range(M)], feats_tp, "tok_proj", V, vs,
        min_r2_sub=0.55, proj=U_r, basis="W_E",
    )
    assert sub_fit is not None
    sub_br, sub_wd, sub_efrac, _, _, _, _ = sub_fit
    cand_sub_tp = peel.PeeledCircuit(
        name="sub-tp-real", kind="subspace-bank", expr=in_expr,
        units=[f"L0 MLP {m}" for m in range(M)],
        bridges=[sub_br], peel_mode="subspace", peeled_energy_frac=sub_efrac,
    )
    out_m: dict = {}
    ok, _, _, reason = peel._commit_circuit_if_cum_ok(
        ckpt, cand_sub_tp, x_va, run_orig.logits[vs:],
        peel.PeelConfig(max_cum_kl=0.5, max_cum_tail_kl=2.0, max_step_kl_inc=0.5, device="cpu", dtype=torch.float32),
        orig_lse_val=peel._precompute_lse(run_orig.logits[vs:]),
        hyb_logits_val=run_orig.logits[vs:], hyb_lse_val=peel._precompute_lse(run_orig.logits[vs:]),
        cand_sv_val=shrdlu.StreamVal(x_va.to(torch.int64), kind="int", domain=V),
        device=torch.device("cpu"), dtype=torch.float32, cur_cum_kl=0.0,
        weight_deltas=sub_wd, _out_metrics=out_m,
    )
    assert ok and reason == "ok"
    assert "kl_perm_active" in out_m and out_m["kl_perm_active"] > out_m["kl_sym_active"] + 1e-4


def test_wave3c_rare_tail_high_xstrat_kl_does_not_abort_peel_loop(monkeypatch):
    """[Wave 3C P2] High `x_strat` KL in `peel_rare_tail` must break only out of the rare-tail
    batch loop, NEVER aborting remaining bands of `peel_loop` when general-val `guard_kl` is low."""
    import types

    d, V, n = 8, 8, 6
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32) * 2.0

    def _ly_live() -> asm.Layer:
        ly = asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )
        ly.mlp[0, 0, 1] = 1.0
        ly.mlp[0, 1, 1] = 1.0
        ly.mlp[0, 2, 2] = 0.5
        return ly

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[_ly_live(), _ly_live(), _ly_live()], reads=reads,
    )
    x_gen = torch.randint(0, V, (16, n), generator=torch.Generator().manual_seed(30401))
    x_stream = torch.randint(0, V, (32, n), generator=torch.Generator().manual_seed(30402))
    fake_stats = types.SimpleNamespace(
        ov_fire_rate={}, mlp_fire_rate={0: np.array([0.01, 0.0])},
        ov_max_abs={}, mlp_max_abs={0: np.array([1.0, 0.0])},
        unit_active_docs={(0, "mlp", 0): np.array([0, 1, 2, 3])},
        ov_head_dim={0: 2},
    )

    seen_bands: list[tuple[int, int, bool]] = []

    def _fake_peel_step(ckpt, x_in, **kw):
        lr = tuple(kw["layer_range"])
        is_rare = kw.get("x_eval_guard") is not None
        seen_bands.append((lr[0], lr[1], is_rare))
        cache = kw.get("_cache")
        if is_rare:
            # High x_strat KL (0.95 >= max_cum_kl * 0.95), but general-val guard_kl is tiny (0.005)!
            return {"committed": [], "cum_kl": 0.95, "cum_tail_kl": 1.5, "guard_kl": 0.005, "elapsed_s": 0.0}
        if cache is not None:
            cache.cur_fid = {"cum_kl": 0.005, "cum_tail_kl": 0.01}
        return {"committed": [], "cum_kl": 0.005, "cum_tail_kl": 0.01, "elapsed_s": 0.0}

    monkeypatch.setattr(peel, "peel_step", _fake_peel_step)

    ckpt = peel.DecompileCheckpoint(lst)
    peel.peel_loop(
        ckpt, x_gen, layers_per_band=1, max_outer_rounds=1,
        x_stream=x_stream, stream_stats=fake_stats,
        cfg=peel.PeelConfig(
            peel_rare_tail=True, rare_max_fire_rate=0.05, rare_max_batches=2,
            max_cum_kl=0.10, max_cum_tail_kl=0.50, simplify_first=False,
            two_tier_schedule=False, device="cpu", dtype=torch.float32,
        ),
        device="cpu", dtype=torch.float32,
    )
    # Band 0 ran normal + rare-tail (which hit high x_strat KL and broke out of rare batches),
    # AND Bands 1 and 2 STILL executed!
    assert (0, 1, False) in seen_bands
    assert (0, 1, True) in seen_bands
    assert (1, 2, False) in seen_bands
    assert (2, 3, False) in seen_bands


def test_wave3c_partial_overlap_peeled_energy_frac_normalization():
    """[Wave 3C P2] Partial-overlap merges in `commit_circuit` must normalize `peeled_energy_frac`
    uniformly by `tot_u` without overcounting overlapping units."""
    d, V, n = 8, 4, 4
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.ones((8, 3, d), dtype=np.float32) * 0.5,
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=8, d=d, vocab=V, out=V,
        embed=np.eye(V, d, dtype=np.float32), pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly], reads=np.eye(V, d, dtype=np.float32),
    )
    ckpt = peel.DecompileCheckpoint(lst)
    c1 = peel.PeeledCircuit(
        name="sub-a", kind="subspace-bank", expr=["=", "in", 1],
        units=["L0 MLP 0", "L0 MLP 1", "L0 MLP 2", "L0 MLP 3"],
        peel_mode="subspace", peeled_energy_frac=0.30,
    )
    c2 = peel.PeeledCircuit(
        name="sub-b", kind="subspace-bank", expr=["=", "in", 1],
        units=["L0 MLP 3", "L0 MLP 4", "L0 MLP 5", "L0 MLP 6"],
        peel_mode="subspace", peeled_energy_frac=0.30,
    )
    t1, m1 = ckpt.commit_circuit(c1)
    assert not m1
    t2, m2 = ckpt.commit_circuit(c2)
    assert m2 and t2 is t1
    assert len(t2.units) == 7
    expected = round(min(1.0, (0.30 * 4 + 0.30 * 4) / 7.0), 4)
    assert abs(t2.peeled_energy_frac - expected) < 1e-6


def test_wave3c_draft_entropy_r_confidence_roundtrip_and_check_program(tmp_path, monkeypatch):
    """[Wave 3C / 4C P0] `draft-entropy` in `r-confidence` computes the exact zero-DOF shrdlu v4
    dispersion stat `sum_v (1 / (1 + (lg_max - lg_v)^2)) - 1` from the single chunked `hid @ W_U.T`
    matmul, matches `shrdlu.eval_program` on the emitted `(define draft-entropy ...)` AST to `1e-5`,
    bridges both output & intermediate site circuits, passes `shrdlu.check_program == []`, and
    roundtrips cleanly through `save()`/`load()`."""
    import types
    import tga_algzoo.decompile as dec_mod

    # 1. Verify `_draft_stats_from_hidden` exact parity with formula AND `shrdlu.eval_program` on emitted AST
    g = torch.Generator().manual_seed(30601)
    hid = torch.randn(4, 6, 12, generator=g)
    W_U = torch.randn(16, 12, generator=g) * 0.5
    t1, mar, ent = peel._draft_stats_from_hidden(hid, W_U)
    lg_ref = (hid @ W_U.T).float()
    top2 = lg_ref.topk(2, dim=-1)
    d_lg_ref = top2.values[..., :1] - lg_ref
    ent_ref = (1.0 / (1.0 + d_lg_ref * d_lg_ref)).sum(dim=-1) - 1.0
    assert torch.equal(t1, top2.indices[..., 0])
    assert torch.allclose(mar, (top2.values[..., 0] - top2.values[..., 1]).float(), atol=1e-5)
    assert torch.allclose(ent, ent_ref, atol=1e-5)

    # 2. Construct a 2-layer model where L1 MLP 0 fires strictly when draft entropy > tau!
    # Tokens 0..2 produce sharp peaked draft (low dispersion ~ 0.01), tokens 3..5 produce flat draft (high ~ 3.6)!
    d, V, n = 10, 6, 6
    embed = np.zeros((V, d), dtype=np.float32)
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    for t in range(3):
        reads[t, t] = 8.0      # sharp peaked logits -> low draft-entropy (< 0.1)
    for t in range(3, V):
        reads[t, t] = 0.2      # flat near-uniform logits -> high draft-entropy (> 3.0)
    reads[0, 8] = 3.0          # L1 MLP 0 boosts class 0 when high-entropy!

    def _empty_ly() -> asm.Layer:
        return asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )

    ly0 = _empty_ly()
    ly1 = _empty_ly()
    for t in range(3, V):
        ly1.mlp[0, 0, t] = 3.0
        ly1.mlp[0, 1, t] = 3.0
    ly1.mlp[0, 2, 8] = 1.5

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly0, ly1], reads=reads,
    )
    x = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(30602))
    vs = 32
    x_va = x[vs:]

    ent_rule = ["vote", [">", "draft-entropy", 1.0], ["vec", 0], 1.5]
    fake_prog = shrdlu.Program(
        arch="btga", n=n, vocab=V, out=V, readout="all",
        body=[
            ["define", "draft", ["?", ["from", "in"], ["type", ["vec", "out"]]]],
            ["define", "top", ["argmax", "draft"]],
            ["define", "draft-entropy", ["?", ["from", "draft"], ["type", "real"]]],
            ["+", "draft", ent_rule],
        ],
        bidirectional=False, ape=False,
    )
    fake_dres = types.SimpleNamespace(
        program=fake_prog,
        provenance=[{
            "name": "conf-ent-0",
            "kind": "r-confidence",
            "units": ["L1 MLP 0"],
            "bank_dof": 30,
            "expr_dof": 4,
            "score_expr": ent_rule,
            "metrics": {"entropy_op": ">", "entropy_tau": 1.0},
            "notes": "high draft-entropy confidence boost",
        }],
        hole_fraction=1.0,
        eval_agree=None,
        rep_graph={},
    )
    monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: fake_dres)

    ckpt = peel.DecompileCheckpoint(lst)
    pcfg = peel.PeelConfig(
        use_mechanistic=True, use_search=False, simplify_first=False,
        max_cum_kl=0.05, max_cum_tail_kl=0.25, max_step_kl_inc=0.05,
        min_explained=0.30, device="cpu", dtype=torch.float32,
    )
    rec = peel.peel_step(ckpt, x, cfg=pcfg, device="cpu", dtype=torch.float32)
    assert len(rec["committed"]) == 1
    assert rec["cum_kl"] < 1e-3
    c_ent = ckpt.circuits[0]
    assert c_ent.kind == "r-confidence"
    assert c_ent.draft_stat_kind == "entropy"
    assert c_ent.draft_margin_pred == (">", 1.0)

    # Program builds cleanly with `(define draft-entropy ...)` and passes `shrdlu.check_program == []`!
    prog = ckpt.build_program(simplify=True)
    assert shrdlu.check_program(prog) == []
    txt = ckpt.format_program(simplify=True)
    assert "(define draft-entropy" in txt
    assert "(> draft-entropy 1.0)" in txt

    # Exact parity between emitted `(define draft-entropy ...)` evaluated via `shrdlu.eval_program`
    # and runtime `_draft_stats_from_hidden` on BOTH random logits and the model's real draft logits!
    de_def = next(
        st for st in prog.body
        if isinstance(st, list) and len(st) == 3 and st[0] == "define" and st[1] == "draft-entropy"
    )
    prog_check_rand = shrdlu.Program(
        arch="btga", n=6, vocab=16, out=16, readout="all",
        body=[["define", "top", ["argmax", "draft"]], de_def, "draft-entropy"],
        bidirectional=False, ape=False,
    )
    ev_rand = shrdlu.eval_program(
        prog_check_rand,
        torch.zeros((4, 6), dtype=torch.long),
        initial_env={"draft": shrdlu.StreamVal(lg_ref.double(), "vec")},
        skip_check=True,
    )
    assert torch.allclose(ev_rand.value.data.float(), ent, atol=1e-5)

    # Also verify parity on the actual model's draft logits from `ckpt.remainder`
    draft_run = interp.interpret(ckpt.remainder, x_va, dtype=torch.float32, device="cpu", logits_only=False)
    draft_hid = torch.nn.functional.rms_norm(draft_run.resid["output"], (d,), None, asm.EPS)
    W_U_m = torch.as_tensor(ckpt.remainder.reads, dtype=torch.float32)
    _, _, ent_rt = peel._draft_stats_from_hidden(draft_hid, W_U_m)
    prog_check_m = shrdlu.Program(
        arch="btga", n=n, vocab=V, out=V, readout="all",
        body=[["define", "top", ["argmax", "draft"]], de_def, "draft-entropy"],
        bidirectional=False, ape=False,
    )
    ev_m = shrdlu.eval_program(
        prog_check_m,
        x_va,
        initial_env={"draft": shrdlu.StreamVal(draft_run.logits.double(), "vec")},
        skip_check=True,
    )
    assert torch.allclose(ev_m.value.data.float(), ent_rt, atol=1e-5)

    # Exact hybrid distribution fidelity & save/load roundtrip (plus legacy default "margin" backward compatibility!)
    lg_hyb = ckpt.run_hybrid(x_va, logits_only=True).logits
    lg_orig = interp.interpret(lst, x_va, dtype=torch.float32, device="cpu").logits
    kl_ent, tkl_ent = peel._kl_tail(lg_orig, lg_hyb)
    assert kl_ent < 1e-3 and tkl_ent < 5e-3

    sdir = ckpt.save(tmp_path / "draft_ent_ckpt", write_etaoin=True)
    loaded = peel.DecompileCheckpoint.load(sdir, orig=lst)
    assert loaded.circuits[0].draft_stat_kind == "entropy"
    assert loaded.circuits[0].draft_margin_pred == (">", 1.0)
    lg_re = loaded.run_hybrid(x_va, logits_only=True).logits
    assert torch.allclose(lg_re, lg_hyb, atol=1e-6)

    # 3. Verify intermediate-layer (`L0 MLP 0`) site-level `draft-entropy` `r-confidence` bridge & save/load roundtrip
    ly0_s = _empty_ly()
    for t in range(3, V):
        ly0_s.mlp[0, 0, t] = 3.0
        ly0_s.mlp[0, 1, t] = 3.0
    ly0_s.mlp[0, 2, 8] = 1.5
    lst_site = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly0_s, _empty_ly()], reads=reads,
    )
    fake_dres_site = types.SimpleNamespace(
        program=fake_prog,
        provenance=[{
            "name": "conf-ent-site-0",
            "kind": "r-confidence",
            "units": ["L0 MLP 0"],
            "bank_dof": 30,
            "expr_dof": 4,
            "score_expr": ent_rule,
            "metrics": {"entropy_op": ">", "entropy_tau": 1.0},
            "notes": "intermediate site draft-entropy boost",
        }],
        hole_fraction=1.0,
        eval_agree=None,
        rep_graph={},
    )
    monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: fake_dres_site)
    ckpt_s = peel.DecompileCheckpoint(lst_site)
    rec_s = peel.peel_step(ckpt_s, x, cfg=pcfg, device="cpu", dtype=torch.float32)
    assert len(rec_s["committed"]) == 1 and rec_s["cum_kl"] < 1e-4
    assert ckpt_s.circuits[0].draft_stat_kind == "entropy"
    assert ckpt_s.circuits[0].bridges[0].sublayer == "mlp"
    assert shrdlu.check_program(ckpt_s.build_program(simplify=True)) == []
    lg_s_hyb = ckpt_s.run_hybrid(x_va, logits_only=True).logits
    lg_s_orig = interp.interpret(lst_site, x_va, dtype=torch.float32, device="cpu").logits
    assert torch.allclose(lg_s_hyb, lg_s_orig, atol=5e-3)
    sdir_s = ckpt_s.save(tmp_path / "draft_ent_site_ckpt", write_etaoin=True)
    loaded_s = peel.DecompileCheckpoint.load(sdir_s, orig=lst_site)
    assert loaded_s.circuits[0].draft_stat_kind == "entropy"
    assert torch.allclose(loaded_s.run_hybrid(x_va, logits_only=True).logits, lg_s_hyb, atol=1e-6)


def test_wave4c_commit_circuit_weight_deltas_invalidates_rr_cache():
    """[Wave 4C P0] Direct `commit_circuit(..., weight_deltas=...)` must invalidate
    `_site_rr_inject_cache` and bump `_rr_cache_version` unconditionally."""
    d, V, n = 8, 6, 4
    rng = np.random.default_rng(40401)
    embed = rng.normal(scale=0.5, size=(V, d)).astype(np.float32)
    reads = rng.normal(scale=0.5, size=(V, d)).astype(np.float32)

    def _mk_ly() -> asm.Layer:
        return asm.Layer(
            mixer="btga",
            q=rng.normal(scale=0.3, size=(1, 2, d)).astype(np.float32),
            k=rng.normal(scale=0.3, size=(1, 2, d)).astype(np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=rng.normal(scale=0.3, size=(1, 2, 3, d)).astype(np.float32),
            mlp=rng.normal(scale=0.3, size=(2, 3, d)).astype(np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[_mk_ly(), _mk_ly()], reads=reads,
    )
    ckpt = peel.DecompileCheckpoint(lst)
    rr_circ = peel.PeeledCircuit(
        name="rr-l0",
        kind="r-refine",
        expr=["=", "top", 0],
        units=["L0 MLP 1"],
        draft_trig=[0, 1],
        bridges=[
            peel.SiteBridge(
                layer=0, sublayer="mlp", feat_kind="scalar", domain=None,
                W=np.ones((1, d), dtype=np.float32) * 0.2,
                b=np.zeros(d, dtype=np.float32),
            )
        ],
    )
    ckpt.commit_circuit(rr_circ)
    x = torch.randint(0, V, (8, n), generator=torch.Generator().manual_seed(40402))
    _ = ckpt.run_hybrid(x, logits_only=True)
    assert len(ckpt._site_rr_inject_cache) == 1
    rr_ver_before = ckpt._rr_cache_version

    # Direct call with `weight_deltas` on L1 MLP 0 (even downstream of L0!) must still bump & clear cache
    cand_wd = peel.PeeledCircuit(
        name="op-l1",
        kind="mlp-rule",
        expr=["=", "in", 0],
        units=["L1 MLP 0"],
        peel_mode="operator",
        peeled_energy_frac=0.25,
    )
    dw = np.ones(d, dtype=np.float32) * 0.1
    ckpt.commit_circuit(cand_wd, weight_deltas=[("L1 MLP 0", dw)])
    assert ckpt._rr_cache_version > rr_ver_before
    assert len(ckpt._site_rr_inject_cache) == 0


def test_wave4c_nonsymmetric_rotation_R_l_operator_and_vec_ema_peel_parity():
    """[Wave 4C P0/P1] With a non-symmetric 90-degree orthogonal rotation `R_l` (`R_l.T == -R_l`),
    BOTH `_fit_operator_wo_peel` and `_fit_vec_ema_operator_wo_peel` must satisfy:
      - `np.allclose(_eval_bridge_delta(br, ...), C_sym, atol=1e-4)`
      - output-space transport `delta @ R_l.T` aligns positively (+1, never -1) with `W_U`!"""
    from tga_algzoo.decompile.peel.step import _fit_operator_wo_peel, _fit_vec_ema_operator_wo_peel

    d, V, n, B = 8, 12, 8, 32
    vs = 16
    rng = np.random.default_rng(40403)
    # Build exact 90-degree block-diagonal orthogonal rotation R_l with R_l.T == -R_l
    R_rot = np.zeros((d, d), dtype=np.float64)
    for j in range(0, d, 2):
        R_rot[j, j + 1] = -1.0
        R_rot[j + 1, j] = 1.0
    assert np.allclose(R_rot.T, -R_rot)
    assert np.allclose(R_rot @ R_rot.T, np.eye(d))

    embed = rng.normal(scale=0.5, size=(V, d)).astype(np.float32)
    reads = rng.normal(scale=0.8, size=(V, d)).astype(np.float32)
    # Orthonormal Q_O spanning first 4 dims (strict subspace of d=8 so P_O != I)
    Q_true = np.eye(d, 4, dtype=np.float64)
    P_true = Q_true @ Q_true.T

    def _mk_ly(w_o_rows: np.ndarray) -> asm.Layer:
        ov = np.zeros((1, 4, 3, d), dtype=np.float32)
        ov[0, :, 2, :] = w_o_rows.astype(np.float32)
        return asm.Layer(
            mixer="btga",
            q=np.zeros((1, 4, d), dtype=np.float32),
            k=np.zeros((1, 4, d), dtype=np.float32),
            B=np.eye(4, dtype=np.float32)[None],
            ov=ov,
            mlp=np.zeros((2, 3, d), dtype=np.float32),
            gamma=np.ones((1, 4), dtype=np.float32),
        )

    # Layer 0 has 4 OV units whose W_O rows span Q_true; Layer 1 is a dummy downstream layer so sl=0 < L-1
    W_O_l0 = Q_true.T.copy()  # [4, d]
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=4, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[_mk_ly(W_O_l0), _mk_ly(np.zeros((4, d), dtype=np.float32))],
        reads=reads,
    )
    eye_d = np.eye(d, dtype=np.float64)
    rs_l = lens.RSLenses(
        S_attn=np.stack([eye_d, eye_d], axis=0),
        S_mlp=np.stack([eye_d, eye_d], axis=0),
        R_attn=np.stack([R_rot, eye_d], axis=0),
        R_mlp=np.stack([R_rot, eye_d], axis=0),
        s2_attn=np.ones((2, d), dtype=np.float64),
        s2_mlp=np.ones((2, d), dtype=np.float64),
        s2_out=np.ones(d, dtype=np.float64),
    )

    x_cpu = torch.randint(0, V, (B, n), generator=torch.Generator().manual_seed(40404))
    units_l0 = [f"L0 OV 0.{c}" for c in range(4)]

    # --- Case 1: `_fit_operator_wo_peel` ---
    # Construct synthetic OV activations whose write `OV @ W_O = alpha_true * W_U[sv] @ (R_rot @ P_true) + noise_rem`
    sv_data = x_cpu.clone()
    is_none = torch.zeros((B, n), dtype=torch.bool)
    is_none[:, 0] = True  # inactive at position 0
    sv_full = shrdlu.StreamVal(sv_data.double(), "int", domain=V, is_none=is_none)

    alpha_true = 0.65
    U_pull_q = reads[sv_data.numpy()].astype(np.float64) @ (R_rot @ Q_true)  # [B, n, 4]
    U_pull_q[is_none.numpy()] = 0.0
    bg_act = rng.normal(scale=0.35, size=(B, n, 4))
    ov_act_1 = alpha_true * U_pull_q + bg_act  # Since W_O_l0 == Q_true.T, OV @ W_O == ov_act @ Q_true.T!
    fake_run_1 = interp.Run(
        logits=torch.zeros((B, n, V), dtype=torch.float32),
        resid={},
        layers=[{"ov": torch.as_tensor(ov_act_1, dtype=torch.float32)}, {}],
    )
    res_op = _fit_operator_wo_peel(
        lst, lst, fake_run_1, units_l0, sv_full, vs, rs_lenses=rs_l,
        min_energy_frac=0.01, max_energy_frac=0.95,
    )
    assert res_op is not None
    br_op, wd_op, efrac_op, r2_all_op, r2_act_op, _ = res_op
    assert r2_all_op > 0.70 and r2_act_op > 0.70 and len(wd_op) == 4
    delta_op = peel._eval_bridge_delta(br_op, sv_full, lst, x_cpu)
    assert delta_op is not None
    # Verify exact algebraic parity with `C_sym = alpha_fit * W_U[t] @ (R_rot @ P_true)`
    # Extract alpha_fit from `br_op.proj[1]` vs `R_rot @ P_true`
    ref_mat = (R_rot @ P_true).astype(np.float32)
    alpha_fit = float(np.sum(br_op.proj[1] * ref_mat) / np.sum(ref_mat * ref_mat))
    assert alpha_fit > 0.4, f"Expected positive alpha_fit, got {alpha_fit} (sign flip means R_l.T bug!)"
    c_sym_op = (alpha_fit * (reads[sv_data.numpy()].astype(np.float64) @ (R_rot @ P_true))).astype(np.float32)
    c_sym_op[is_none.numpy()] = 0.0
    assert np.allclose(delta_op, c_sym_op, atol=1e-4)
    # Transport bridge delta to output space via `delta @ R_rot.T` -> positive alignment with `W_U[t]`!
    act_m = ~is_none.numpy()
    out_align = float(np.sum((delta_op[act_m] @ R_rot.T) * (reads[sv_data.numpy()][act_m] @ (R_rot @ P_true @ R_rot.T))))
    assert out_align > 0.0

    # --- Case 2: `_fit_vec_ema_operator_wo_peel` ---
    rho = 0.7
    expr_ema = ["ema", rho, ["one-hot", "in"]]
    F_ema_true = peel._eval_vec_ema_proj_features(
        rho, "in", (R_rot @ Q_true).astype(np.float32), lst, x_cpu, include_none_col=False, basis="W_U",
    )
    assert F_ema_true is not None
    ov_act_2 = 1.5 * F_ema_true + rng.normal(scale=0.05, size=(B, n, 4))
    fake_run_2 = interp.Run(
        logits=torch.zeros((B, n, V), dtype=torch.float32),
        resid={},
        layers=[{"ov": torch.as_tensor(ov_act_2, dtype=torch.float32)}, {}],
    )
    res_ema = _fit_vec_ema_operator_wo_peel(
        lst, lst, fake_run_2, units_l0, expr_ema, x_cpu, None, vs, rs_lenses=rs_l,
        min_energy_frac=0.01, max_energy_frac=0.95,
    )
    assert res_ema is not None
    br_ema, wd_ema, efrac_ema, r2_ema, _, feats_ema = res_ema
    assert r2_ema > 0.70 and len(wd_ema) == 4
    delta_ema = peel._eval_bridge_delta(br_ema, None, lst, x_cpu, expr=expr_ema)
    assert delta_ema is not None
    c_sym_ema = (feats_ema.astype(np.float32) @ br_ema.W.astype(np.float32))
    assert np.allclose(delta_ema, c_sym_ema, atol=1e-4)
    # Check br_ema.proj == R_rot @ Q_O (not R_rot.T @ Q_O) and output-space transport aligns positively!
    W_U_ema_out = peel._eval_vec_ema_proj_features(
        rho, "in", (R_rot @ P_true @ R_rot.T).astype(np.float32), lst, x_cpu, include_none_col=False, basis="W_U",
    )
    assert W_U_ema_out is not None
    assert float(np.sum((delta_ema @ R_rot.T) * W_U_ema_out)) > 0.0


def test_wave4c_is_large_vec_ema_expr_catches_scan_dict_onehot():
    """[Wave 4C P0-Perf] `_is_large_vec_ema_expr` and `_build_bindings_program` must skip
    large-`C` `one-hot` inside `scan-dict~` (and `ema`) while keeping small-`C` `one-hot`."""
    from tga_algzoo.decompile.peel.bridges import _build_bindings_program

    ex_ema_big = ["ema", 0.9, ["one-hot", "in"]]
    ex_ema_small = ["ema", 0.9, ["one-hot", "in", 16]]
    ex_sd_big = ["scan-dict~", 0.9, "in", ["one-hot", "in"]]
    ex_sd_ref_big = ["ref", ["scan-dict~", 0.9, "in", ["one-hot", "in", 50000]], "in"]
    ex_sd_small = ["ref", ["scan-dict~", 0.9, "in", ["one-hot", "in", 16]], "in"]
    ex_sd_scalar = ["ref", ["scan-dict~", 0.9, "in", 1.0], "in"]

    assert peel._is_large_vec_ema_expr(ex_ema_big, 50257) is True
    assert peel._is_large_vec_ema_expr(ex_ema_small, 50257) is False
    assert peel._is_large_vec_ema_expr(ex_sd_big, 50257) is True
    assert peel._is_large_vec_ema_expr(ex_sd_ref_big, 50257) is True
    assert peel._is_large_vec_ema_expr(ex_sd_small, 50257) is False
    assert peel._is_large_vec_ema_expr(ex_sd_scalar, 50257) is False

    prog = shrdlu.Program(
        arch="hybrid", n=6, vocab=50257, out=50257, readout="all",
        body=[
            ["define", "big_sd", ex_sd_ref_big],
            ["define", "small_sd", ex_sd_small],
            ["define", "tok_eq", ["=", "in", 3]],
            ["vec-of", ["c", "out"], 0.0],
        ],
        bidirectional=False, ape=False,
    )
    p_bind = _build_bindings_program(prog, 6, vocab_size=50257)
    def_names = [st[1] for st in p_bind.body if isinstance(st, list) and st and st[0] == "define"]
    assert "big_sd" not in def_names
    assert "small_sd" in def_names
    assert "tok_eq" in def_names


def test_wave4c_run_hybrid_resid_only_and_cache_layers_chunked_and_unchunked():
    """[Wave 4C P0-Perf] `run_hybrid(..., resid_only=True)` and `cache_layers={1}` work identically
    across chunked and unchunked paths, match full-run logits/resid, drop off-band heavy keys, and
    remain compatible with `base_segments`."""
    d, V, n, B = 8, 6, 5, 6
    rng = np.random.default_rng(40405)
    embed = rng.normal(scale=0.4, size=(V, d)).astype(np.float32)
    reads = rng.normal(scale=0.4, size=(V, d)).astype(np.float32)

    def _mk_ly() -> asm.Layer:
        return asm.Layer(
            mixer="btga",
            q=rng.normal(scale=0.3, size=(1, 2, d)).astype(np.float32),
            k=rng.normal(scale=0.3, size=(1, 2, d)).astype(np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=rng.normal(scale=0.3, size=(1, 2, 3, d)).astype(np.float32),
            mlp=rng.normal(scale=0.3, size=(2, 3, d)).astype(np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[_mk_ly(), _mk_ly(), _mk_ly()], reads=reads,
    )
    ckpt = peel.DecompileCheckpoint(lst)
    x = torch.randint(0, V, (B, n), generator=torch.Generator().manual_seed(40406))

    r_full = ckpt.run_hybrid(x, logits_only=False, chunk_size=None)
    for cs in (None, 2):
        r_res = ckpt.run_hybrid(x, logits_only=False, chunk_size=cs, resid_only=True)
        assert r_res.layers == []
        assert torch.allclose(r_res.logits, r_full.logits, atol=1e-5)
        assert set(r_res.resid.keys()) == set(r_full.resid.keys())
        for rk in r_full.resid:
            assert torch.allclose(r_res.resid[rk], r_full.resid[rk], atol=1e-5)
        # Compatible with `base_segments` resume (graceful fallback when `layers` is empty!)
        r_seg = ckpt.run_hybrid(
            x, logits_only=True, chunk_size=cs,
            ablate={"L1 MLP 0": torch.zeros(1)},
            base_segments=[(0, B, r_res, 0, B)],
        )
        r_ref_ab = ckpt.run_hybrid(x, logits_only=True, ablate={"L1 MLP 0": torch.zeros(1)})
        assert torch.allclose(r_seg.logits, r_ref_ab.logits, atol=1e-5)

        r_cl = ckpt.run_hybrid(x, logits_only=False, chunk_size=cs, cache_layers={1})
        assert len(r_cl.layers) == 3
        assert torch.allclose(r_cl.logits, r_full.logits, atol=1e-5)
        # On-band layer 1 keeps heavy keys (`q`, `k`, `A`, `o`, `ov`, `mlp`); off-band layers 0 & 2 drop all of them
        assert "A" in r_cl.layers[1] and "q" in r_cl.layers[1] and "k" in r_cl.layers[1]
        assert "o" in r_cl.layers[1] and "ov" in r_cl.layers[1] and "mlp" in r_cl.layers[1]
        for off_l in (0, 2):
            for heavy_k in ("q", "q_routed", "k", "A", "attn write", "mlp write", "out_raw", "o", "ov", "mlp"):
                assert heavy_k not in r_cl.layers[off_l]
        # `base_segments` resume stays exact on BOTH on-band (L1) and off-band (L0) ablations
        for ab_u in ("L1 MLP 0", "L0 MLP 0"):
            r_seg_cl = ckpt.run_hybrid(
                x, logits_only=True, chunk_size=cs,
                ablate={ab_u: torch.zeros(1)},
                base_segments=[(0, B, r_cl, 0, B)],
            )
            r_ref_cl = ckpt.run_hybrid(x, logits_only=True, ablate={ab_u: torch.zeros(1)})
            assert torch.allclose(r_seg_cl.logits, r_ref_cl.logits, atol=1e-5)


def test_wave4c_tok_scalar_3d_unique_dedup_exact_parity():
    """[Wave 4C P1-Perf] Deduplicated `np.unique` 3D `tok_scalar` `_eval_bridge_delta` matches dense
    `embed[idx] @ P0 + reads[idx] @ P1` on repeated tokens (both `V_e == V_u` and `V_e != V_u`)."""
    d, n, B = 8, 12, 6
    rng = np.random.default_rng(40407)
    for V_e, V_u in ((10, 10), (10, 7)):
        embed = rng.normal(scale=0.5, size=(V_e, d)).astype(np.float32)
        reads = rng.normal(scale=0.5, size=(V_u, d)).astype(np.float32)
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
            arch="btga", n=n, readout="all", causal=True, pos_embed=False,
            heads=1, head_dim=2, mlp_dim=1, d=d, vocab=V_e, out=V_u,
            embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly], reads=reads,
        )
        P0 = rng.normal(scale=0.3, size=(d, d)).astype(np.float32)
        P1 = rng.normal(scale=0.3, size=(d, d)).astype(np.float32)
        b_vec = rng.normal(scale=0.1, size=(d,)).astype(np.float32)
        br = peel.SiteBridge(
            layer=0, sublayer="attn", feat_kind="tok_scalar", domain=V_e,
            W=np.zeros((1, d), dtype=np.float32), b=b_vec, proj=np.stack([P0, P1], axis=0),
        )
        # Heavily repeated token IDs (only 3 distinct tokens across 72 positions!)
        x_cpu = torch.randint(0, 3, (B, n), generator=torch.Generator().manual_seed(40408))
        sv = shrdlu.StreamVal(x_cpu.double(), "int", domain=V_e)
        got = peel._eval_bridge_delta(br, sv, lst, x_cpu)
        assert got is not None
        idx_np = x_cpu.numpy()
        ref = (embed[np.clip(idx_np, 0, V_e - 1)] @ P0 + reads[np.clip(idx_np, 0, V_u - 1)] @ P1 + b_vec)
        assert np.allclose(got, ref, atol=1e-5)


def test_wave4c_peel_rare_tail_updates_commit_dirty_history_for_downstream_bands(monkeypatch):
    """[Wave 4C P2] When `peel_rare_tail` commits in band `(0, 1)`, downstream band `(1, 2)` must
    NOT be skipped in the next outer round (commit dirty history records `(commit_ver, lo)`)."""
    from tga_algzoo.decompile.peel import loop as peel_loop_mod
    from tga_algzoo.analysis import stream_mine as sm_mod

    d, V, n, B = 8, 6, 4, 8
    rng = np.random.default_rng(40409)
    embed = rng.normal(scale=0.4, size=(V, d)).astype(np.float32)
    reads = rng.normal(scale=0.4, size=(V, d)).astype(np.float32)

    def _mk_ly() -> asm.Layer:
        return asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=rng.normal(scale=0.2, size=(1, 2, 3, d)).astype(np.float32),
            mlp=rng.normal(scale=0.2, size=(2, 3, d)).astype(np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[_mk_ly(), _mk_ly()], reads=reads,
    )
    ckpt = peel.DecompileCheckpoint(lst)
    x = torch.randint(0, V, (B, n), generator=torch.Generator().manual_seed(40410))
    x_stream = torch.randint(0, V, (12, n), generator=torch.Generator().manual_seed(40411))

    main_calls_by_band: list[tuple[int, int]] = []
    rare_fired = {"done": False}

    def _fake_peel_step(ckpt_i, x_i, *, layer_range=None, x_eval_guard=None, **kw):
        assert layer_range is not None
        if x_eval_guard is not None:
            # Rare-tail call on band (0, 1): commit once on outer round 0!
            if layer_range == (0, 1) and not rare_fired["done"]:
                rare_fired["done"] = True
                return {"committed": ["rare-c0"], "cum_kl": 0.001, "cum_tail_kl": 0.005, "elapsed_s": 0.0}
            return {"committed": [], "cum_kl": 0.001, "cum_tail_kl": 0.005, "elapsed_s": 0.0}
        main_calls_by_band.append(tuple(layer_range))
        return {"committed": [], "cum_kl": 0.001, "cum_tail_kl": 0.005, "elapsed_s": 0.0}

    monkeypatch.setattr(peel_loop_mod, "_call_peel_step", _fake_peel_step)
    monkeypatch.setattr(
        peel_loop_mod, "_pack_band_rare_batches",
        lambda xs, ss, rem, lo, hi, **kw: ([(["L0 MLP 0"], xs[:4])] if (lo, hi) == (0, 1) else []),
    )
    monkeypatch.setattr(sm_mod, "mine_streaming_corpus", lambda *a, **kw: {"dummy": True})

    pcfg = peel.PeelConfig(
        simplify_first=False, two_tier_schedule=False,
        peel_rare_tail=True, rare_max_batches=1,
        max_cum_kl=0.5, max_cum_tail_kl=1.0, device="cpu", dtype=torch.float32,
    )
    peel.peel_loop(
        ckpt, x, cfg=pcfg, layers_per_band=1, max_outer_rounds=2,
        run_simplify_remainder=False, x_stream=x_stream, device="cpu", dtype=torch.float32,
    )
    # Outer round 0: main runs (0,1), rare_tail commits on (0,1), main runs (1,2)
    # Outer round 1: (0,1) MUST re-run because rare_tail bumped commit_ver AFTER (0,1)'s band_last_full_ver!
    assert rare_fired["done"] is True
    assert main_calls_by_band.count((0, 1)) == 2


def test_wave4c_tight_simplify_preserves_prep_rem_and_rs_lenses_below_threshold(monkeypatch):
    """[Wave 4C P1-Perf] `_tight_simplify_remainder` preserves `prep_rem` incrementally via
    `with_layers` (zero full `prepare_listing`) and keeps `cached_rs_lenses` when `reads` are
    unchanged and cumulative removals stay below 8%."""
    import types
    from tga_algzoo.decompile.peel import loop as peel_loop_mod
    from tga_algzoo.etaoin import simplify as simp_mod

    d, V, n, B = 8, 6, 4, 8
    rng = np.random.default_rng(40412)
    embed = rng.normal(scale=0.3, size=(V, d)).astype(np.float32)
    reads = rng.normal(scale=0.3, size=(V, d)).astype(np.float32)

    def _mk_ly() -> asm.Layer:
        return asm.Layer(
            mixer="btga",
            q=rng.normal(scale=0.2, size=(1, 2, d)).astype(np.float32),
            k=rng.normal(scale=0.2, size=(1, 2, d)).astype(np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=rng.normal(scale=0.2, size=(1, 2, 3, d)).astype(np.float32),
            mlp=rng.normal(scale=0.2, size=(8, 3, d)).astype(np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=8, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[_mk_ly(), _mk_ly(), _mk_ly()], reads=reads,
    )
    ckpt = peel.DecompileCheckpoint(lst)
    x = torch.randint(0, V, (B, n), generator=torch.Generator().manual_seed(40413))

    orig_with_layers = interp.PreparedListing.with_layers
    with_layers_calls: list[list[int]] = []

    def _spy_with_layers(self, edit_layers, lst_arg, **kw):
        with_layers_calls.append(list(edit_layers))
        return orig_with_layers(self, edit_layers, lst_arg, **kw)

    monkeypatch.setattr(interp.PreparedListing, "with_layers", _spy_with_layers)

    def _fake_simplify(rem_l, x_cal, *, layers=None, **kw):
        # Return a copy with 0 units removed (well below 8% threshold) and identical reads
        return types.SimpleNamespace(
            listing=copy.deepcopy(rem_l),
            report={"raw": {"units": 30}, "simplified": {"units": 30}, "kl": 0.0, "tail_kl": 0.0},
        )

    monkeypatch.setattr(simp_mod, "simplify", _fake_simplify)

    # Seed an initial RS lens object and a fake commit on band (0, 1) to trigger mid-band simplify
    eye_d = np.eye(d, dtype=np.float64)
    sentinel_rs = lens.RSLenses(
        S_attn=np.stack([eye_d] * 3, axis=0),
        S_mlp=np.stack([eye_d] * 3, axis=0),
        R_attn=np.stack([eye_d] * 3, axis=0),
        R_mlp=np.stack([eye_d] * 3, axis=0),
        s2_attn=np.ones((3, d), dtype=np.float64),
        s2_mlp=np.ones((3, d), dtype=np.float64),
        s2_out=np.ones(d, dtype=np.float64),
    )

    fired = {"b0": False}

    def _fake_step(ckpt_i, x_i, *, layer_range=None, _cache=None, **kw):
        if _cache is not None and _cache.prep_rem is None:
            _cache.prep_rem = interp.prepare_listing(ckpt_i.remainder, torch.device("cpu"), torch.float32, logits_only=False)
        if layer_range == (0, 1) and not fired["b0"]:
            fired["b0"] = True
            return {"committed": ["c0"], "cum_kl": 0.001, "cum_tail_kl": 0.002, "elapsed_s": 0.0}
        return {"committed": [], "cum_kl": 0.001, "cum_tail_kl": 0.002, "elapsed_s": 0.0}

    monkeypatch.setattr(peel_loop_mod, "_call_peel_step", _fake_step)

    state_out: dict = {}
    pcfg = peel.PeelConfig(
        simplify_first=False, two_tier_schedule=False,
        max_cum_kl=0.5, max_cum_tail_kl=1.0, device="cpu", dtype=torch.float32,
    )
    peel.peel_loop(
        ckpt, x, cfg=pcfg, layers_per_band=1, max_outer_rounds=1,
        run_simplify_remainder=True, rs_lenses=sentinel_rs, rs_peeled_at_fit=0,
        device="cpu", dtype=torch.float32, _state_out=state_out,
    )
    # `with_layers([0], ...)` was used for band (0, 1)'s simplify and `sentinel_rs` was preserved!
    assert [0] in with_layers_calls
    assert state_out["rs_lenses"] is sentinel_rs


def _make_tiny_2layer_listing(seed: int = 17) -> asm.Listing:
    d, V, n = 8, 6, 5
    rng = np.random.default_rng(seed)
    embed = rng.normal(scale=0.3, size=(V, d)).astype(np.float32)
    reads = rng.normal(scale=0.3, size=(V, d)).astype(np.float32)

    def _mk_ly() -> asm.Layer:
        return asm.Layer(
            mixer="btga",
            q=rng.normal(scale=0.2, size=(1, 2, d)).astype(np.float32),
            k=rng.normal(scale=0.2, size=(1, 2, d)).astype(np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=rng.normal(scale=0.2, size=(1, 2, 3, d)).astype(np.float32),
            mlp=rng.normal(scale=0.2, size=(4, 3, d)).astype(np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )

    return asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=4, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[_mk_ly(), _mk_ly()], reads=reads,
    )


def test_refresh_site_in_inject_cache_evicts_stale_versions():
    """`refresh_site_in_inject_cache` must evict entries with stale cver/mver instead of re-stamping them."""
    lst = _make_tiny_2layer_listing(seed=17)
    x = torch.randint(0, 6, (4, 5), generator=torch.Generator().manual_seed(17))
    ckpt = peel.DecompileCheckpoint(lst)
    br0 = peel.SiteBridge(
        layer=0, sublayer="mlp", feat_kind="scalar", domain=2,
        W=np.ones((1, 8), dtype=np.float32) * 0.25,
        b=np.zeros(8, dtype=np.float32),
    )
    br1 = peel.SiteBridge(
        layer=1, sublayer="mlp", feat_kind="scalar", domain=2,
        W=np.ones((1, 8), dtype=np.float32) * 0.5,
        b=np.zeros(8, dtype=np.float32),
    )
    ckpt.commit_circuit(peel.PeeledCircuit(name="c0", kind="mlp", expr=["=", "in", 0], units=["L0 MLP 0"], bridges=[br0]))
    ckpt.commit_circuit(peel.PeeledCircuit(name="c1", kind="mlp", expr=["=", "in", 1], units=["L1 MLP 0"], bridges=[br1]))
    # Populate `_base_inject_cache` at current (cver, mver)
    ckpt.run_hybrid(x, logits_only=True)
    assert len(ckpt._base_inject_cache) == 1
    k_ent = next(iter(ckpt._base_inject_cache))
    x_c, cver_e, mver_e, n_e, cid_e, env_e, inj_e = ckpt._base_inject_cache[k_ent]
    # Simulate an entry from an older merge version (stale at another site!)
    ckpt._base_inject_cache[k_ent] = (x_c, cver_e, mver_e - 1, n_e, cid_e, env_e, inj_e)
    ckpt.refresh_site_in_inject_cache(0, "mlp")
    assert k_ent not in ckpt._base_inject_cache


def test_run_hybrid_negative_max_resume_layer_disables_resume(monkeypatch):
    """`max_resume_layer=-1` must force full forward from layer 0 instead of unbounded resume."""
    lst = _make_tiny_2layer_listing(seed=23)
    x = torch.randint(0, 6, (4, 5), generator=torch.Generator().manual_seed(23))
    ckpt = peel.DecompileCheckpoint(lst)
    seg_run = ckpt.run_hybrid(x, logits_only=False)
    base_segs = [(0, int(x.shape[0]), seg_run, 0, int(x.shape[0]))]

    start_sites_seen: list[str | None] = []
    orig_interp = interp.interpret

    def _spy_interp(*args, **kwargs):
        start_sites_seen.append(kwargs.get("start_site"))
        return orig_interp(*args, **kwargs)

    monkeypatch.setattr(interp, "interpret", _spy_interp)
    out_neg = ckpt.run_hybrid(
        x,
        ablate={"L1 MLP 0": 0.0},
        logits_only=True,
        base_segments=base_segs,
        max_resume_layer=-1,
    )
    assert start_sites_seen and start_sites_seen[-1] is None
    out_ref = ckpt.run_hybrid(x, ablate={"L1 MLP 0": 0.0}, logits_only=True)
    torch.testing.assert_close(out_neg.logits, out_ref.logits, atol=1e-5, rtol=1e-5)


def test_wave5c_peel_from_prompt_refreshes_hyb_c_and_local_kl_after_commit(monkeypatch):
    """[Wave 5C P0] After `idx_cs == 0` commits in `peel_from_prompt`, `hyb_c` (with scoped `cache_layers`)
    and `cur_kl_local`/`cur_tail_local` MUST be refreshed before `idx_cs == 1` runs `bounded_circuit_search`,
    even when `use_guard=True`."""
    import tga_algzoo.decompile as dec_mod
    from tga_algzoo.decompile.peel import loop as loop_mod

    d, V, n, B = 8, 6, 5, 6
    rng = np.random.default_rng(50501)
    embed = rng.normal(scale=0.4, size=(V, d)).astype(np.float32)
    reads = rng.normal(scale=0.4, size=(V, d)).astype(np.float32)

    def _mk_ly() -> asm.Layer:
        return asm.Layer(
            mixer="btga",
            q=rng.normal(scale=0.3, size=(1, 2, d)).astype(np.float32),
            k=rng.normal(scale=0.3, size=(1, 2, d)).astype(np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=rng.normal(scale=0.3, size=(1, 2, 3, d)).astype(np.float32),
            mlp=rng.normal(scale=0.3, size=(2, 3, d)).astype(np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[_mk_ly(), _mk_ly(), _mk_ly()], reads=reads,
    )
    ckpt = peel.DecompileCheckpoint(lst)
    x_corpus = torch.randint(0, V, (B, n), generator=torch.Generator().manual_seed(50502))
    x_guard = torch.randint(0, V, (4, n), generator=torch.Generator().manual_seed(50503))
    x_prompt = x_corpus[0:1]

    class _FakePromptRes:
        stats = {"zooids_traced": 2}
        provenance = [
            {"units": ["L0 MLP 0"], "relp_score": 1.0},
            {"units": ["L1 MLP 0"], "relp_score": 0.9},
        ]

    monkeypatch.setattr(dec_mod, "decompile_prompt", lambda *a, **kw: _FakePromptRes())

    seen_calls: list[dict[str, object]] = []

    def _fake_search(ckpt_s, hs, x_c, **kw):
        hyb_r = kw["hyb_run"]
        seen_calls.append({
            "layer": hs.layer,
            "hyb_obj": hyb_r,
            "cache_layers": getattr(hyb_r, "_cache_layers", None),
            "resid_l1_mlp": hyb_r.resid["L1 mlp"].detach().clone(),
            "logits": hyb_r.logits.detach().clone(),
            "cur_cum_kl": float(kw["cur_cum_kl"]),
            "cur_cum_tail_kl": float(kw["cur_cum_tail_kl"]),
        })
        if hs.layer == 0:
            # Return a circuit whose commit mutates L0 MLP 0 in-place and changes residuals & local KL
            br0 = peel.SiteBridge(
                layer=0, sublayer="mlp", feat_kind="scalar", domain=2,
                W=np.full((1, d), 0.15, dtype=np.float32),
                b=np.zeros(d, dtype=np.float32),
            )
            return peel.PeeledCircuit(
                name="p_l0", kind="mlp", expr=["=", "in", 0],
                units=["L0 MLP 0"], bridges=[br0], bank_dof=24, expr_dof=2,
            )
        return None

    monkeypatch.setattr(loop_mod, "bounded_circuit_search", _fake_search)

    cfg = peel.PeelConfig(
        simplify_first=False, max_cum_kl=10.0, max_step_kl_inc=10.0,
        max_commits_per_step=4, chunk_size=32,
    )
    rec = peel.peel_from_prompt(
        ckpt, x_prompt, x_corpus, x_eval_guard=x_guard, cfg=cfg, device="cpu", dtype=torch.float32,
    )
    assert rec["promoted_from_prompt"] == ["p_l0"]
    assert len(seen_calls) == 2

    # First call scoped `cache_layers` to {0, 1} (excluding layer 2!)
    assert seen_calls[0]["cache_layers"] == frozenset({0, 1})
    # Second call received a FRESH `hyb_c` scoped strictly to remaining candidate layer {1}!
    assert seen_calls[1]["hyb_obj"] is not seen_calls[0]["hyb_obj"]
    assert seen_calls[1]["cache_layers"] == frozenset({1})

    # Verify second call's `hyb_c` and `cur_cum_kl` match the POST-COMMIT checkpoint (not stale pre-commit!)
    fresh_post = ckpt.run_hybrid(x_corpus, device="cpu", dtype=torch.float32, logits_only=False)
    torch.testing.assert_close(seen_calls[1]["resid_l1_mlp"], fresh_post.resid["L1 mlp"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(seen_calls[1]["logits"], fresh_post.logits, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(seen_calls[0]["logits"], seen_calls[1]["logits"], atol=1e-4)

    vs = B // 2
    orig_loc = interp.interpret(ckpt.orig, x_corpus[vs:], device="cpu", dtype=torch.float32, logits_only=True).logits
    exp_loc_kl, exp_loc_tail = peel._kl_tail(orig_loc, fresh_post.logits[vs:], None)
    assert abs(seen_calls[1]["cur_cum_kl"] - exp_loc_kl) < 1e-4
    assert abs(seen_calls[1]["cur_cum_tail_kl"] - exp_loc_tail) < 1e-4
    assert seen_calls[1]["cur_cum_kl"] > 1e-4  # genuinely refreshed from 0.0!


def test_wave5c_site_r_refine_bridges_preserved_in_loop_guards_and_callers(monkeypatch):
    """[Wave 5C P1] Site-level `r-refine` bridges (with zero pre-draft circuits) must trigger all
    `has_pre_bridges` guards and be passed to `fit_rs_lenses`, `simplify`, `decompile_prompt`,
    `mine_streaming_corpus`, and `_select_active_prompts_by_residual`."""
    import tga_algzoo.decompile as dec_mod
    from tga_algzoo.analysis import lens as lens_mod, stream_mine as sm_mod
    from tga_algzoo.decompile.peel import loop as loop_mod
    from tga_algzoo.etaoin import simplify as simp_mod

    lst = _make_tiny_2layer_listing(seed=50504)
    d, V, n = lst.d, lst.vocab, lst.n
    x = torch.randint(0, V, (6, n), generator=torch.Generator().manual_seed(50505))
    ckpt = peel.DecompileCheckpoint(lst)
    # Commit ONLY a site-level `r-refine` circuit (NO pre-draft circuits!)
    br_rr = peel.SiteBridge(
        layer=0, sublayer="mlp", feat_kind="scalar", domain=2,
        W=np.full((1, d), 0.25, dtype=np.float32),
        b=np.zeros(d, dtype=np.float32),
    )
    rr_circ = peel.PeeledCircuit(
        name="rr0", kind="r-refine", expr=["=", "top", 0],
        units=["L0 MLP 0"], bridges=[br_rr], draft_trig=[0],
    )
    ckpt.commit_circuit(rr_circ)
    assert peel._has_site_r_refine_bridges(rr_circ)
    assert peel._is_post_draft(rr_circ)

    # 1. `_select_active_prompts_by_residual` must pass site-rr inject_resid to `interp.interpret`
    sel_injs: list[object] = []
    orig_interp = interp.interpret

    def _spy_interp(*a, **kw):
        sel_injs.append(kw.get("inject_resid"))
        return orig_interp(*a, **kw)

    monkeypatch.setattr(interp, "interpret", _spy_interp)
    loop_mod._select_active_prompts_by_residual(
        ckpt, x, max_k=2, dev=torch.device("cpu"), dt=torch.float32,
    )
    assert any(isinstance(inj, dict) and (0, "mlp") in inj for inj in sel_injs)
    monkeypatch.setattr(interp, "interpret", orig_interp)

    # 2. `peel_from_prompt` must pass site-rr inject_resid to BOTH `fit_rs_lenses` AND `decompile_prompt`
    rs_injs_prompt: list[object] = []
    dp_injs: list[object] = []
    orig_fit_rs = lens_mod.fit_rs_lenses

    def _spy_fit_rs(*a, **kw):
        rs_injs_prompt.append(kw.get("inject_resid"))
        return orig_fit_rs(*a, **kw)

    class _EmptyPromptRes:
        stats = {"zooids_traced": 0}
        provenance: list[dict[str, object]] = []

    def _spy_dp(*a, **kw):
        dp_injs.append(kw.get("inject_resid"))
        return _EmptyPromptRes()

    monkeypatch.setattr(lens_mod, "fit_rs_lenses", _spy_fit_rs)
    monkeypatch.setattr(dec_mod, "decompile_prompt", _spy_dp)
    cfg = peel.PeelConfig(
        simplify_first=False, use_search=False, use_mechanistic=False,
        max_cum_kl=10.0, chunk_size=32,
    )
    peel.peel_from_prompt(ckpt, x[0:1], x, cfg=cfg, device="cpu", dtype=torch.float32)
    assert rs_injs_prompt and isinstance(rs_injs_prompt[-1], dict) and (0, "mlp") in rs_injs_prompt[-1]
    assert dp_injs and isinstance(dp_injs[-1], dict) and (0, "mlp") in dp_injs[-1]

    # 3. `peel_loop` must pass `inject_fn` (yielding `(0, "mlp")`) to `mine_streaming_corpus`,
    #    and site-rr `inject_resid` to BOTH `fit_rs_lenses` (on refresh) AND `simplify`!
    mine_fn_results: list[object] = []
    simp_injs_loop: list[object] = []

    def _spy_mine(lst_m, x_s, *, inject_fn=None, **kw):
        mine_fn_results.append(inject_fn(0, 2) if callable(inject_fn) else None)
        return None

    class _NoopSimpRes:
        def __init__(self, listing):
            self.listing = listing
            self.report = {"raw": {"units": 0}, "simplified": {"units": 0}, "kl": 0.0, "tail_kl": 0.0}

    def _spy_simp(listing, x_cal, **kw):
        simp_injs_loop.append(kw.get("inject_resid"))
        return _NoopSimpRes(listing)

    rs_injs_loop: list[object] = []

    def _spy_fit_rs_loop(*a, **kw):
        rs_injs_loop.append(kw.get("inject_resid"))
        return orig_fit_rs(*a, **kw)

    def _fake_step_commit(*a, **kw):
        return {"committed": ["c_fake"], "cum_kl": 0.0, "cum_tail_kl": 0.0, "elapsed_s": 0.0}

    monkeypatch.setattr(sm_mod, "mine_streaming_corpus", _spy_mine)
    monkeypatch.setattr(simp_mod, "simplify", _spy_simp)
    monkeypatch.setattr(lens_mod, "fit_rs_lenses", _spy_fit_rs_loop)
    monkeypatch.setattr(peel, "peel_step", _fake_step_commit)
    rs0 = orig_fit_rs(ckpt.remainder, x[:2], device="cpu", dtype=torch.float32)
    peel.peel_loop(
        ckpt, x, cfg=cfg, layers_per_band=1, max_outer_rounds=1,
        run_simplify_remainder=True, x_stream=x,
        rs_lenses=rs0, rs_peeled_at_fit=0,  # `len(peeled_units)==1 >= ceil(0.08*live)` triggers RS refresh
        device="cpu", dtype=torch.float32,
    )
    assert mine_fn_results and isinstance(mine_fn_results[0], dict) and (0, "mlp") in mine_fn_results[0]
    assert simp_injs_loop and isinstance(simp_injs_loop[0], dict) and (0, "mlp") in simp_injs_loop[0]
    assert rs_injs_loop and isinstance(rs_injs_loop[0], dict) and (0, "mlp") in rs_injs_loop[0]

    # 4. `peel_with_probes` must pass `inject_fn` to `mine_streaming_corpus` AND site-rr `inject_resid` to `fit_rs_lenses`
    mine_fn_results.clear()
    rs_injs_loop.clear()
    peel.peel_with_probes(
        ckpt, x, {"d0": x}, cfg=cfg, layers_per_band=1, x_stream=x,
        device="cpu", dtype=torch.float32,
    )
    assert mine_fn_results and isinstance(mine_fn_results[0], dict) and (0, "mlp") in mine_fn_results[0]
    assert rs_injs_loop and isinstance(rs_injs_loop[0], dict) and (0, "mlp") in rs_injs_loop[0]

    # 5. `peel_active_discover` inter-round `_run_guarded_simplify_round` must pass site-rr `inject_resid` to `simplify`
    simp_injs_loop.clear()
    peel.peel_active_discover(
        ckpt, x, cfg=cfg, max_rounds=1, simplify_between_rounds=True,
        device="cpu", dtype=torch.float32,
    )
    assert simp_injs_loop and isinstance(simp_injs_loop[-1], dict) and (0, "mlp") in simp_injs_loop[-1]


def test_wave5c_base_inject_cache_cap4_bf16_and_scoped_dom_hyb(monkeypatch):
    """[Wave 5C P0-Perf] `_base_inject_cache` LRU caps at 4 entries, CPU storage uses `dt` (`bfloat16`
    when running in `bf16`, `float32` when `fp32`), unchunked offloads to CPU when `not keep_on_dev`,
    and `peel_with_probes` scopes `dom_hyb_full` to Band 0 layers."""
    lst = _make_tiny_2layer_listing(seed=50506)
    d, V, n = lst.d, lst.vocab, lst.n
    ckpt = peel.DecompileCheckpoint(lst)
    br0 = peel.SiteBridge(
        layer=0, sublayer="mlp", feat_kind="scalar", domain=2,
        W=np.full((1, d), 0.2, dtype=np.float32),
        b=np.zeros(d, dtype=np.float32),
    )
    ckpt.commit_circuit(
        peel.PeeledCircuit(name="c0", kind="mlp", expr=["=", "in", 0], units=["L0 MLP 0"], bridges=[br0])
    )

    # 1. LRU cap == 4
    for i in range(6):
        xi = torch.randint(0, V, (4, n), generator=torch.Generator().manual_seed(50510 + i))
        ckpt.run_hybrid(xi, device="cpu", dtype=torch.bfloat16, logits_only=True, chunk_size=2)
    assert len(ckpt._base_inject_cache) == 4
    # 2. CPU `_base_inject_cache` entries stored in `bfloat16` when running in `bf16`
    for _k, ent in ckpt._base_inject_cache.items():
        for _sk, t_inj in ent[6].items():
            assert t_inj.device.type == "cpu"
            assert t_inj.dtype == torch.bfloat16

    # 3. `peel_with_probes` scopes `dom_hyb_full` `cache_layers` to Band 0 (`{0}` when `layers_per_band=1`)
    seen_cl: list[object] = []
    orig_rh = ckpt.run_hybrid

    def _spy_rh(*a, **kw):
        if not kw.get("logits_only", True):
            seen_cl.append(kw.get("cache_layers"))
        return orig_rh(*a, **kw)

    monkeypatch.setattr(ckpt, "run_hybrid", _spy_rh)
    x_p = torch.randint(0, V, (4, n), generator=torch.Generator().manual_seed(50520))
    cfg = peel.PeelConfig(simplify_first=False, use_search=False, use_mechanistic=False, chunk_size=32)
    peel.peel_with_probes(ckpt, x_p, {"domA": x_p}, cfg=cfg, layers_per_band=1, device="cpu", dtype=torch.float32)
    assert seen_cl and seen_cl[0] == {0}

    # 4. Unchunked VRAM offload check on MPS/CUDA when `B * T > 8192` (`not keep_on_dev`)
    accel = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)
    if accel is not None:
        x_big = torch.randint(0, V, (32, 260), generator=torch.Generator().manual_seed(50521))
        lst_big = asm.Listing(
            arch="btga", n=260, readout="all", causal=True, pos_embed=False,
            heads=1, head_dim=2, mlp_dim=4, d=d, vocab=V, out=V,
            embed=lst.embed, pos=np.zeros((260, d), dtype=np.float32),
            layers=lst.layers, reads=lst.reads,
        )
        ckpt_big = peel.DecompileCheckpoint(lst_big)
        r_u = ckpt_big.run_hybrid(
            x_big, device=accel, dtype=torch.bfloat16, logits_only=False,
            chunk_size=64, cache_layers={1},  # B=32 <= 64 -> unchunked, B*T=8320 > 8192 -> not keep_on_dev!
        )
        assert all(v.device.type == "cpu" for v in r_u.resid.values())
        assert "ov" not in r_u.layers[0] and "mlp" not in r_u.layers[0] and "o" not in r_u.layers[0]
        assert r_u.layers[1]["ov"].device.type == "cpu"
        assert r_u.layers[1]["mlp"].device.type == "cpu"


def test_wave5c_multibranch_hoists_bank_delta_from_run(monkeypatch):
    """[Wave 5C P1-Perf] Stage 1C multi-branch union aggregation computes `_bank_delta_from_run` ONCE
    per unique `u_list_mb` instead of re-computing it for every branch in `grp_mb` + `or`/`cond`."""
    import tga_algzoo.decompile as dec_mod
    from tga_algzoo.decompile.peel import step as step_mod

    lst = _make_tiny_2layer_listing(seed=50530)
    d, V, n, B = lst.d, lst.vocab, lst.n, 16
    x = torch.randint(0, V, (B, n), generator=torch.Generator().manual_seed(50531))
    ckpt = peel.DecompileCheckpoint(lst)

    # Emit 4 disjoint partial boolean branches targeting the exact same unit `L0 MLP 0`!
    body = [
        ["define", "b0", ["=", "in", 0]],
        ["define", "b1", ["=", "in", 1]],
        ["define", "b2", ["=", "in", 2]],
        ["define", "b3", ["=", "in", 3]],
        0,
    ]
    prog = shrdlu.Program(
        arch="btga", n=n, vocab=V, out=V, readout="all",
        body=body,
    )
    provs = [
        {"name": f"b{i}", "kind": "poly-branch", "units": ["L0 MLP 0"], "bank_dof": 24, "is_hole": False}
        for i in range(4)
    ]

    class _FakeDecRes:
        program = prog
        provenance = provs
        rep_graph: dict[str, object] = {}
        hole_fraction = 0.5
        eval_agree = 0.5

    monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: _FakeDecRes())

    # Spy on `_bank_delta_from_run` calls specifically for `["L0 MLP 0"]`
    orig_bd = step_mod._bank_delta_from_run
    bd_calls: list[tuple[list[str], int, str]] = []

    def _spy_bd(rem_lst, run, units, layer, sublayer, **kw):
        bd_calls.append((list(units), int(layer), str(sublayer)))
        return orig_bd(rem_lst, run, units, layer, sublayer, **kw)

    monkeypatch.setattr(step_mod, "_bank_delta_from_run", _spy_bd)

    cfg = peel.PeelConfig(
        simplify_first=False, use_search=False, use_mechanistic=True,
        recruit_ensembles=False, min_explained=-1.0,
        tier1_beat_mean_ablate=False, max_cum_kl=10.0, max_step_kl_inc=10.0,
        chunk_size=32,
    )
    peel.peel_step(ckpt, x, cfg=cfg, layer_range=(0, 1), device="cpu", dtype=torch.float32)

    # 4 calls for initial Stage 1A `_fit_t1_bridges` (one per branch) + 1 hoisted call in Stage 1C
    # + at most 1 final `_fit_t1_bridges` on the winning union (<= 6 total; unhoisted was 4 + 6 + 1 = 11!).
    assert len(bd_calls) <= 6, f"Expected hoisted Stage 1C to call _bank_delta_from_run <=6 times, got {len(bd_calls)}"


def test_wave6c_vocab_size_when_vocab_ne_out(monkeypatch):
    """[Wave 6C P1-1] `_get_cached_env` (fresh & incremental) and `eval_inject_chunk` pass
    `vocab_size=orig.vocab` rather than `orig.out` when `vocab != out`."""
    d, V, C_out, n, B = 8, 10, 2, 6, 8
    rng = np.random.default_rng(60601)
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=rng.normal(scale=0.1, size=(2, 3, d)).astype(np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=C_out,
        embed=rng.normal(scale=0.3, size=(V, d)).astype(np.float32),
        pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly], reads=rng.normal(scale=0.3, size=(C_out, d)).astype(np.float32),
    )
    ckpt = peel.DecompileCheckpoint(lst)
    x = torch.randint(0, V, (B, n), generator=torch.Generator().manual_seed(60602))
    x[0, 0] = 9  # strictly >= C_out (2)

    seen_vocab_sizes: list[int | None] = []
    orig_eval_prog = shrdlu.eval_program

    def _spy_eval_prog(*a, **kw):
        seen_vocab_sizes.append(kw.get("vocab_size"))
        return orig_eval_prog(*a, **kw)

    monkeypatch.setattr(shrdlu, "eval_program", _spy_eval_prog)

    # Circuit 1 uses `(prev in 1 0)` whose domain inherits `in`'s domain (`eff_vocab == V == 10`, NOT `out == 2`)!
    c1 = peel.PeeledCircuit(
        name="p1", kind="mlp-rule", expr=["prev", "in", 1, 0], def_head="define",
        units=["L0 MLP 0"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="onehot", domain=V,
                                 W=np.zeros((V, d), dtype=np.float32), b=np.zeros(d, dtype=np.float32))],
        bank_dof=16, expr_dof=1, round_added=1, source="mechanistic",
    )
    ckpt.commit_circuit(c1)
    env1 = ckpt._get_cached_env(x)
    assert env1["in"].domain == V
    assert env1["p1"].domain == V

    # Circuit 2 exercises the incremental `_get_cached_env` path with `vocab_size == V (10)`!
    c2 = peel.PeeledCircuit(
        name="p2", kind="mlp-rule", expr=["prev", "in", 2, 0], def_head="define",
        units=["L0 MLP 1"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="onehot", domain=V,
                                 W=np.zeros((V, d), dtype=np.float32), b=np.zeros(d, dtype=np.float32))],
        bank_dof=16, expr_dof=1, round_added=1, source="mechanistic",
    )
    ckpt.commit_circuit(c2)
    env2 = ckpt._get_cached_env(x)
    assert env2["p2"].domain == V

    # `eval_inject_chunk` must also pass `vocab_size == V` and evaluate cleanly
    inj_c = ckpt.eval_inject_chunk(x[:4])
    assert (0, "mlp") in inj_c and inj_c[(0, "mlp")].shape == (4, n, d)
    assert seen_vocab_sizes and all(v == V for v in seen_vocab_sizes), f"Expected all vocab_size=={V}, got {seen_vocab_sizes}"


def test_wave6c_never_mix_predraft_and_site_r_refine_in_batch(monkeypatch):
    """[Wave 6C P1-2] `peel_step`'s batch chunking never mixes pre-draft and `is_site_r_refine`
    candidates (or `is_site_r_refine` candidates targeting different sites) in one commit batch."""
    import tga_algzoo.decompile as dec_mod
    from tga_algzoo.decompile.peel import step as step_mod

    lst = _make_tiny_2layer_listing(seed=60610)
    d, V, n, B = lst.d, lst.vocab, lst.n, 16
    x = torch.randint(0, V, (B, n), generator=torch.Generator().manual_seed(60611))
    ckpt = peel.DecompileCheckpoint(lst)

    body = [
        ["define", "pre0", ["=", "in", 0]],
        ["define", "draft", ["vote", "pre0", ["vec", 0], 1.0]],
        ["define", "top", ["argmax", "draft"]],
        ["+", "draft", ["vote", ["=", "top", 0], ["vec", 1], 1.0]],
    ]
    prog = shrdlu.Program(arch="btga", n=n, vocab=V, out=V, readout="all", body=body)
    provs = [
        {"name": "pre0", "kind": "mlp-rule", "units": ["L0 MLP 0"], "bank_dof": 24, "is_hole": False},
        {
            "name": "rr1",
            "kind": "r-refine",
            "units": ["L1 MLP 0"],
            "bank_dof": 24,
            "is_hole": False,
            "draft_trig": [0],
            "site_layer": 1,
            "site_sublayer": "mlp",
            "notes": "site r-refine",
        },
        {
            "name": "rr0",
            "kind": "r-refine",
            "units": ["L0 MLP 1"],
            "bank_dof": 24,
            "is_hole": False,
            "draft_trig": [1],
            "site_layer": 0,
            "site_sublayer": "mlp",
            "notes": "site r-refine L0",
        },
    ]

    class _FakeDecRes:
        program = prog
        provenance = provs
        rep_graph: dict[str, object] = {}
        hole_fraction = 0.5
        eval_agree = 0.5

    monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: _FakeDecRes())

    seen_batches: list[list[tuple[bool, set[tuple[int, str]]]]] = []
    orig_commit_b = step_mod._commit_circuits_batched

    def _spy_commit_b(ck, batch, *a, **kw):
        seen_batches.append(
            [
                (
                    bool(it.is_site_r_refine),
                    {(br.layer, br.sublayer) for br in it.cand.bridges if br.sublayer in ("attn", "mlp")},
                )
                for it in batch
            ]
        )
        return orig_commit_b(ck, batch, *a, **kw)

    monkeypatch.setattr(step_mod, "_commit_circuits_batched", _spy_commit_b)

    cfg = peel.PeelConfig(
        simplify_first=False, use_search=False, use_mechanistic=True,
        recruit_ensembles=False, min_explained=-1.0,
        tier1_beat_mean_ablate=False, max_cum_kl=10.0, max_step_kl_inc=10.0,
        commit_batch_size=8, chunk_size=32,
    )
    peel.peel_step(ckpt, x, cfg=cfg, device="cpu", dtype=torch.float32)

    assert seen_batches, "Expected at least one commit batch"
    for b_info in seen_batches:
        flags = {f for f, _ in b_info}
        assert len(flags) == 1, f"Mixed pre-draft and site_r_refine in one batch: {b_info}"
        if next(iter(flags)) is True:
            sites_set = {frozenset(s) for _, s in b_info}
            assert len(sites_set) == 1, f"Mixed site_r_refine target sites in one batch: {b_info}"


def test_wave6c_guard_b_lt_2():
    """[Wave 6C P2-1] `peel_step` and `bounded_circuit_search` raise ValueError when `B < 2`."""
    import pytest

    lst = _make_tiny_2layer_listing(seed=60620)
    ckpt = peel.DecompileCheckpoint(lst)
    x1 = torch.randint(0, lst.vocab, (1, lst.n), generator=torch.Generator().manual_seed(60621))

    with pytest.raises(ValueError, match="B >= 2"):
        peel.peel_step(ckpt, x1)

    hs = peel.Hotspot(layer=0, sublayer="mlp", units=["L0 MLP 0"], relp_score=1.0, parents=["in"], bank_dof=16)
    with pytest.raises(ValueError, match="B >= 2"):
        peel.bounded_circuit_search(ckpt, hs, x1)


def test_wave6c_interp_cache_layers_drop_writes_writes_only_and_token_chunking(monkeypatch):
    """[Wave 6C P0-1] `interp.interpret(..., cache_layers=..., drop_writes=..., writes_only=...)`,
    `_select_active_prompts_by_residual`, and token-budget chunking in `run_hybrid`."""
    from tga_algzoo.decompile.peel import loop as loop_mod

    d, V, n, B = 8, 6, 6, 8
    rng = np.random.default_rng(60630)
    embed = rng.normal(scale=0.4, size=(V, d)).astype(np.float32)
    reads = rng.normal(scale=0.4, size=(V, d)).astype(np.float32)

    def _mk_btga() -> asm.Layer:
        return asm.Layer(
            mixer="btga",
            q=rng.normal(scale=0.3, size=(1, 2, d)).astype(np.float32),
            k=rng.normal(scale=0.3, size=(1, 2, d)).astype(np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=rng.normal(scale=0.3, size=(1, 2, 3, d)).astype(np.float32),
            mlp=rng.normal(scale=0.3, size=(2, 3, d)).astype(np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )

    def _mk_bgdn() -> asm.Layer:
        return asm.Layer(
            mixer="bgdn",
            q=rng.normal(scale=0.3, size=(1, 2, d)).astype(np.float32),
            k=rng.normal(scale=0.3, size=(1, 2, d)).astype(np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=rng.normal(scale=0.3, size=(1, 2, 3, d)).astype(np.float32),
            mlp=rng.normal(scale=0.3, size=(2, 3, d)).astype(np.float32),
            q_conv=rng.normal(scale=0.2, size=(1, 2, 4)).astype(np.float32),
            k_conv=rng.normal(scale=0.2, size=(1, 2, 4)).astype(np.float32),
            v_conv=rng.normal(scale=0.2, size=(1, 2, 4)).astype(np.float32),
            a_read=rng.normal(scale=0.2, size=(1, d)).astype(np.float32),
            b_read=rng.normal(scale=0.2, size=(1, d)).astype(np.float32),
            A_log=np.zeros(1, dtype=np.float32),
            dt_bias=np.zeros(1, dtype=np.float32),
        )

    lst_hyb = asm.Listing(
        arch="hybrid", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V, conv_size=4,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[_mk_bgdn(), _mk_btga(), _mk_bgdn()], reads=reads,
    )
    x = torch.randint(0, V, (B, n), generator=torch.Generator().manual_seed(60631))
    prep = interp.prepare_listing(lst_hyb, device=torch.device("cpu"), dtype=torch.float32, logits_only=False)

    r_full = interp.interpret(lst_hyb, x, prepared=prep, defer_units=False)
    r_cl = interp.interpret(lst_hyb, x, prepared=prep, defer_units=False, cache_layers={0, 2}, drop_writes=True)
    assert torch.allclose(r_cl.logits, r_full.logits, atol=1e-5)
    assert set(r_cl.resid.keys()) == set(r_full.resid.keys())
    for rk in r_full.resid:
        assert torch.allclose(r_cl.resid[rk], r_full.resid[rk], atol=1e-5)
    assert r_cl.layers[1] == {}
    for l_on in (0, 2):
        assert "ov" in r_cl.layers[l_on] and "mlp" in r_cl.layers[l_on]
        assert "attn write" not in r_cl.layers[l_on]
        assert "mlp write" not in r_cl.layers[l_on]
        assert "out_raw" not in r_cl.layers[l_on]

    # Resume from off-band site `L1 attn` works identically (preserving `resid`, `br_state`, `br_banks`)
    r_res = interp.interpret(
        lst_hyb, x, prepared=prep, logits_only=True, base=r_cl, start_site="L1 attn",
    )
    assert torch.allclose(r_res.logits, r_full.logits, atol=1e-5)

    # `writes_only=True` keeps ONLY `"attn write"` and `"mlp write"` matching full run
    r_wo = interp.interpret(lst_hyb, x, prepared=prep, defer_units=False, writes_only=True)
    assert torch.allclose(r_wo.logits, r_full.logits, atol=1e-5)
    for l_i in range(3):
        assert set(r_wo.layers[l_i].keys()) <= {"attn write", "mlp write"}
        assert torch.allclose(r_wo.layers[l_i]["attn write"], r_full.layers[l_i]["attn write"], atol=1e-5)
        assert torch.allclose(r_wo.layers[l_i]["mlp write"], r_full.layers[l_i]["mlp write"], atol=1e-5)

    # `_select_active_prompts_by_residual` uses `defer_units=False, writes_only=True` and matches manual ranking
    ckpt = peel.DecompileCheckpoint(lst_hyb)
    sel = loop_mod._select_active_prompts_by_residual(
        ckpt, x, max_k=3, dev=torch.device("cpu"), dt=torch.float32, prep_rem=prep,
    )
    assert len(sel) == 3
    manual_sc = torch.zeros(B)
    for ly_d in r_full.layers:
        manual_sc += ly_d["attn write"].float().square().mean(dim=(-2, -1))
        manual_sc += ly_d["mlp write"].float().square().mean(dim=(-2, -1))
    top3_idx = torch.argsort(manual_sc, descending=True)[:3].tolist()
    for got_p, exp_i in zip(sel, top3_idx):
        assert torch.equal(got_p, x[exp_i])

    # Token-budget chunk sizing in `run_hybrid`: for `T=512` and `chunk_size=32`, chunks at `8192 // 512 == 16`!
    lst_long = asm.Listing(
        arch="btga", n=512, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((512, d), dtype=np.float32),
        layers=[_mk_btga()], reads=reads,
    )
    ckpt_long = peel.DecompileCheckpoint(lst_long)
    x_long = torch.randint(0, V, (20, 512), generator=torch.Generator().manual_seed(60632))
    chunk_bs: list[int] = []
    orig_interp = interp.interpret

    def _spy_interp(l_arg, x_arg, *a, **kw):
        chunk_bs.append(int(x_arg.shape[0]))
        return orig_interp(l_arg, x_arg, *a, **kw)

    monkeypatch.setattr(interp, "interpret", _spy_interp)
    ckpt_long.run_hybrid(x_long, device="cpu", dtype=torch.float32, logits_only=False, chunk_size=32, resid_only=True)
    assert chunk_bs == [16, 4], f"Expected token-budget chunks [16, 4], got {chunk_bs}"


def test_wave6c_byte_budget_lru_and_probe_cache_eviction():
    """[Wave 6C P0-2] `_evict_byte_budget` enforces entry & byte caps in LRU order, `_env_cache`/
    `_site_rr_inject_cache` cap at 4 entries, and `peel_with_probes` evicts probe caches between domains."""
    from tga_algzoo.decompile.peel import checkpoint as ckpt_mod

    # 1. Direct `_evict_byte_budget` test
    d_cache: dict[str, torch.Tensor] = {}
    for i in range(6):
        d_cache[f"k{i}"] = torch.zeros(100, dtype=torch.float32)  # 400 bytes each
    ev = ckpt_mod._evict_byte_budget(d_cache, max_entries=4, max_gpu_bytes=1024, max_cpu_bytes=1000)
    assert ev == 4  # first down to 4 (1600B), then evict 2 oldest down to 2 (800B <= 1000B)
    assert list(d_cache.keys()) == ["k4", "k5"]

    # 2. `_env_cache` caps at 4 entries and `peel_with_probes` evicts probe caches between domains
    lst = _make_tiny_2layer_listing(seed=60640)
    ckpt = peel.DecompileCheckpoint(lst)
    c1 = peel.PeeledCircuit(
        name="f0", kind="mlp-rule", expr=["=", "in", 0], def_head="define",
        units=["L0 MLP 0"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2,
                                 W=np.zeros((1, lst.d), dtype=np.float32), b=np.zeros(lst.d, dtype=np.float32))],
        bank_dof=16, expr_dof=1, round_added=1, source="mechanistic",
    )
    ckpt.commit_circuit(c1)
    for seed_i in range(7):
        xi = torch.randint(0, lst.vocab, (4, lst.n), generator=torch.Generator().manual_seed(60641 + seed_i))
        ckpt._get_cached_env(xi)
    assert len(ckpt._env_cache) <= 4

    x_gen = torch.randint(0, lst.vocab, (6, lst.n), generator=torch.Generator().manual_seed(60650))
    x_p1 = torch.randint(0, lst.vocab, (4, lst.n), generator=torch.Generator().manual_seed(60651))
    x_p2 = torch.randint(0, lst.vocab, (4, lst.n), generator=torch.Generator().manual_seed(60652))
    cfg = peel.PeelConfig(simplify_first=False, use_search=False, use_mechanistic=False, chunk_size=32)
    peel.peel_with_probes(
        ckpt, x_gen, {"dom1": x_p1, "dom2": x_p2}, cfg=cfg, layers_per_band=1, device="cpu", dtype=torch.float32,
    )
    ck_p1, _ = ckpt_mod._tensor_content_key(x_p1)
    ck_p2, _ = ckpt_mod._tensor_content_key(x_p2)
    assert ck_p1 not in ckpt._env_cache and ck_p2 not in ckpt._env_cache
    assert all(k[0] not in (ck_p1, ck_p2) for k in ckpt._base_inject_cache)
    assert all(k[0] not in (ck_p1, ck_p2) for k in ckpt._site_rr_inject_cache)


def test_wave6c_hyb_ref_diff_masked_incremental_refresh(monkeypatch):
    """[Wave 6C P1-1] `_refresh_hyb_ref_if_stale` recomputes hidden KL ref ONLY on rows that
    actually changed (and skips refresh altogether on budget-rejected batches) while staying bit-exact."""
    from rslens import kl as rslens_kl
    from tga_algzoo.decompile.peel import commit as commit_mod

    dev, dt = torch.device("cpu"), torch.float32
    d, V, n, B = 8, 4096, 6, 16
    rng = np.random.default_rng(60660)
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
    ly.mlp[0, 0, 1] = 1.0
    ly.mlp[0, 1, 1] = 1.0
    ly.mlp[0, 2, 6] = 0.5
    ly.mlp[1, 0, 2] = 1.0
    ly.mlp[1, 1, 2] = 1.0
    ly.mlp[1, 2, 7] = 0.5
    reads = rng.normal(0, 0.2, (V, d)).astype(np.float32)
    reads[3, 6] = 2.0
    reads[4, 7] = 2.0
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), layers=[ly], reads=reads,
    )
    x = torch.randint(3, 16, (B, n), generator=torch.Generator().manual_seed(60661))
    # Token 1 appears on ONLY 2 positions in `x_val` (out of 8 * 6 = 48 total positions!)
    x[0, 0] = 1
    x[8, 0] = 1
    x[9, 1] = 1
    x[1, 2] = 2
    x[10, 2] = 2
    vs = B // 2
    x_val = x[vs:]

    ckpt = peel.DecompileCheckpoint(lst)
    prep = interp.prepare_listing(ckpt.remainder, device=dev, dtype=dt, logits_only=False)
    hyb_run = ckpt.run_hybrid(x, device=dev, dtype=dt, logits_only=False, prepared_rem=prep)
    d0 = peel._bank_delta_from_run(ckpt.remainder, hyb_run, ["L0 MLP 0"], 0, "mlp", prep=prep)
    d1 = peel._bank_delta_from_run(ckpt.remainder, hyb_run, ["L0 MLP 1"], 0, "mlp", prep=prep)

    f0 = (x.numpy() == 1).astype(np.float64)[..., None]
    f1 = (x.numpy() == 2).astype(np.float64)[..., None]
    W0, _ = peel._fit_bridge(f0[:vs].reshape(-1, 1), d0[:vs].reshape(-1, d))
    W1, b1 = peel._fit_bridge(f1[:vs].reshape(-1, 1), d1[:vs].reshape(-1, d))
    # Zero bias so inactive positions have 0 delta -> only the 2 active positions in x_val change!
    b0_zero = np.zeros(d, dtype=np.float32)
    W0_imp = (W0 * 0.90).astype(np.float32)

    it1 = peel._Tier1Candidate(
        cand=peel.PeeledCircuit(
            name="s0", kind="mlp-rule", expr=["=", "in", 1], def_head="define", units=["L0 MLP 0"],
            bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=W0_imp, b=b0_zero)],
            bank_dof=24, expr_dof=2, round_added=1, source="mechanistic",
        ),
        nm_orig="s0", feats_all=f0, feats_val=f0[vs:],
        mean_inj={(0, "mlp"): torch.as_tensor(d0[:vs].mean(axis=(0, 1)).reshape(1, 1, d), device=dev, dtype=dt)},
        active_mask_val=torch.as_tensor(x_val == 1), r2_va=0.95, deps=set(),
        unit_active_mask_val=torch.as_tensor(x_val == 1),
    )
    it2 = peel._Tier1Candidate(
        cand=peel.PeeledCircuit(
            name="s1", kind="mlp-rule", expr=["=", "in", 2], def_head="define", units=["L0 MLP 1"],
            bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=W1, b=b1)],
            bank_dof=24, expr_dof=2, round_added=1, source="mechanistic",
        ),
        nm_orig="s1", feats_all=f1, feats_val=f1[vs:],
        mean_inj={(0, "mlp"): torch.as_tensor(d1[:vs].mean(axis=(0, 1)).reshape(1, 1, d), device=dev, dtype=dt)},
        active_mask_val=torch.as_tensor(x_val == 2), r2_va=0.99, deps=set(),
        unit_active_mask_val=torch.as_tensor(x_val == 2),
    )

    orig_hid_va = ckpt.run_hybrid(x_val, device=dev, dtype=dt, logits_only=True, return_hidden=True, prepared_rem=prep).logits
    orig_ent_va, orig_expw_va = rslens_kl.precompute_hidden_kl_ref_from_hidden(orig_hid_va, prep.reads)
    state = peel._CommitBatchState(
        cur_kl=0.0, cur_tail_kl=0.0, last_hyb_ref_kl=0.0, last_commit_fid=None,
        hyb_logits_val_cur=None, hyb_hidden_val_cur=orig_hid_va, hyb_lse_val_cur=None,
        hyb_ent_val_cur=orig_ent_va, hyb_expw_val_cur=orig_expw_va, hyb_ref_stale=False,
        band_dirty_layer=None, used_nms=set(), committed=[],
    )
    pcfg = peel.PeelConfig(max_cum_kl=0.10, max_cum_tail_kl=1.0, max_step_kl_inc=0.05, device="cpu", dtype=dt)

    ref_rows_seen: list[int] = []
    orig_pre = commit_mod._precompute_hidden_ref_from_hidden

    def _spy_pre(hid, W_U_dt, **kw):
        ref_rows_seen.append(int(hid.reshape(-1, int(hid.shape[-1])).shape[0]))
        return orig_pre(hid, W_U_dt, **kw)

    monkeypatch.setattr(commit_mod, "_precompute_hidden_ref_from_hidden", _spy_pre)

    peel._commit_circuits_batched(
        ckpt, [it1], state, x_val, None, pcfg,
        use_guard=False, use_hidden_kl=True, pos_mask_val=None, prepared_rem=prep,
        orig_lse_val=None, orig_ent_val=orig_ent_va, orig_expw_val=orig_expw_va,
        base_val_segments=None, ensure_ev_val_env=lambda: {}, cache=peel._PeelCache(),
        encode_token=None, device=dev, dtype=dt, vs_tr=vs,
    )
    assert state.committed == ["s0"]
    assert ref_rows_seen == []

    peel._commit_circuits_batched(
        ckpt, [it2], state, x_val, None, pcfg,
        use_guard=False, use_hidden_kl=True, pos_mask_val=None, prepared_rem=prep,
        orig_lse_val=None, orig_ent_val=orig_ent_va, orig_expw_val=orig_expw_va,
        base_val_segments=None, ensure_ev_val_env=lambda: {}, cache=peel._PeelCache(),
        encode_token=None, device=dev, dtype=dt, vs_tr=vs,
    )
    assert state.committed == ["s0", "s1"]
    # Only the 2 changed rows (out of 48!) ran the hidden ref vocab GEMMs!
    assert ref_rows_seen == [2], f"Expected incremental refresh on 2 changed rows, got {ref_rows_seen}"
    # Verify incremental ref matches full recomputation bit-for-bit!
    ent_full, expw_full = orig_pre(state.hyb_hidden_val_ref, prep.reads, lead_shape=orig_ent_va.shape)
    assert torch.allclose(state.hyb_ent_val_cur, ent_full, atol=1e-5)
    assert torch.allclose(state.hyb_expw_val_cur, expw_full, atol=1e-5)


def test_wave6c_batched_gemm_post_draft_and_site_rr_and_strict_past_cs():
    """[Wave 6C P1-2 & P2-1] Batched GEMM for post-draft & site-level r-refine bridges + O(B*T log T)
    `_strict_past_has_match_torch` parity."""
    from tga_algzoo.decompile.peel import bridges as bridges_mod

    # 1. `_strict_past_has_match_torch` exact parity vs brute-force `[B, T, T]` across CPU (and MPS if available)
    devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for dv in devs:
        g = torch.Generator().manual_seed(60670)
        k_t = torch.randint(0, 7, (6, 17), generator=g).to(dv)
        q_t = torch.randint(0, 9, (6, 17), generator=g).to(dv)
        got = bridges_mod._strict_past_has_match_torch(k_t, q_t)
        tril = torch.tril(torch.ones((17, 17), dtype=torch.bool, device=dv), diagonal=-1)
        exp = ((q_t.unsqueeze(-1) == k_t.unsqueeze(-2)) & tril).any(dim=-1)
        assert torch.equal(got, exp), f"Mismatch on {dv}"

    # 2. Batched GEMM in `_apply_post_draft_hidden` matches individual sum + caches stacked `(W_stack, b_sum)`
    d, V, B, T = 8, 12, 4, 6
    rng = np.random.default_rng(60671)
    h_in = torch.as_tensor(rng.normal(scale=0.5, size=(B, T, d)).astype(np.float32))
    W_U = torch.as_tensor(rng.normal(scale=0.5, size=(V, d)).astype(np.float32))
    entries = []
    for k_i in range(5):
        br = peel.SiteBridge(
            layer=0, sublayer="output", feat_kind="scalar", domain=2,
            W=rng.normal(scale=0.3, size=(1, d)).astype(np.float32),
            b=rng.normal(scale=0.1, size=(d,)).astype(np.float32),
        )
        entries.append(
            bridges_mod._PostDraftEntry(
                draft_trig=[k_i % V, (k_i + 1) % V],
                bridge=br,
                draft_margin_pred=(">", 0.2) if (k_i % 2 == 1) else None,
            )
        )
    sc: dict[object, tuple[torch.Tensor, torch.Tensor]] = {}
    h_batched = bridges_mod._apply_post_draft_hidden(h_in, entries, W_U, stack_cache=sc, cache_key=("v1",))
    assert ("v1",) in sc and sc[("v1",)][0].shape == (5, d)
    # Reference: sum each single-item delta independently
    delta_ref = torch.zeros_like(h_in)
    for ent in entries:
        delta_ref = delta_ref + (bridges_mod._apply_post_draft_hidden(h_in, [ent], W_U) - h_in)
    assert torch.allclose(h_batched, h_in + delta_ref, atol=1e-5)

    # 3. Batched GEMM in `_eval_site_r_refine_injects` matches per-circuit sum & populates `_rr_stack_cache`
    lst = _make_tiny_2layer_listing(seed=60672)
    ckpt = peel.DecompileCheckpoint(lst)
    x = torch.randint(0, lst.vocab, (6, lst.n), generator=torch.Generator().manual_seed(60673))
    rr_circs = []
    for k_i in range(4):
        c_rr = peel.PeeledCircuit(
            name=f"rr_{k_i}", kind="r-refine", expr=0, def_head="define",
            units=[f"L1 MLP {k_i % lst.mlp_dim}"],
            bridges=[
                peel.SiteBridge(
                    layer=1, sublayer="mlp", feat_kind="scalar", domain=2,
                    W=rng.normal(scale=0.2, size=(1, lst.d)).astype(np.float32),
                    b=rng.normal(scale=0.05, size=(lst.d,)).astype(np.float32),
                )
            ],
            bank_dof=16, expr_dof=2, round_added=1, source="mechanistic",
            draft_trig=[k_i % lst.vocab],
        )
        ckpt.commit_circuit(c_rr)
        rr_circs.append(c_rr)
    rr_all = ckpt._eval_site_r_refine_injects(
        x, rr_circs, device=torch.device("cpu"), dtype=torch.float32,
        inj_dev=torch.device("cpu"), inj_dt=torch.float32,
    )
    assert len(ckpt._rr_stack_cache) >= 1
    ref_sum = torch.zeros((6, lst.n, lst.d), dtype=torch.float32)
    for c_rr in rr_circs:
        one_inj = ckpt._eval_site_r_refine_injects(
            x, [c_rr], device=torch.device("cpu"), dtype=torch.float32,
            inj_dev=torch.device("cpu"), inj_dt=torch.float32, use_cache=False,
        )
        ref_sum = ref_sum + one_inj[(1, "mlp")]
    assert torch.allclose(rr_all[(1, "mlp")], ref_sum, atol=1e-5)


def test_wave6c_gpu_sylvester_metric_solve_parity():
    """[Wave 6C P1-4] GPU Sylvester metric solve in `_fit_t1_bridges` (`F=1` and `F>1`) matches
    CPU Sylvester solve and caches `(lam_g, Q_g)` in `site_metric_cache`."""
    accel = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)
    if accel is None:
        return
    rng = np.random.default_rng(60680)
    d = 40  # > 32 so `use_metric_bridges` activates
    N_tr, ridge = 64, 1e-4
    # Build an SPD metric `(lam_m, Q_m)`
    A_m = rng.normal(size=(d, d))
    Q_m, _ = np.linalg.qr(A_m)
    lam_m = np.linspace(0.5, 5.0, d)
    dev_g = torch.device(accel)
    Q_g = torch.as_tensor(np.ascontiguousarray(Q_m, dtype=np.float32), device=dev_g)
    lam_g = torch.as_tensor(np.ascontiguousarray(lam_m, dtype=np.float32), device=dev_g)

    for F_dim in (1, 3):
        X_np = rng.normal(size=(N_tr, F_dim)).astype(np.float64)
        Y_np = rng.normal(size=(N_tr, d)).astype(np.float64)
        # CPU reference Sylvester solve
        x_mu = X_np.mean(axis=0, keepdims=True)
        y_mu = Y_np.mean(axis=0, keepdims=True)
        Xc = X_np - x_mu
        Yc = Y_np - y_mu
        S_np = Xc.T @ Xc
        C_np = Xc.T @ Yc
        mu_x, U_x = np.linalg.eigh(0.5 * (S_np + S_np.T))
        mu_x = np.maximum(mu_x, 0.0)
        eff_r = max(ridge, 1e-4 * max(1.0, float(mu_x.mean()) * 1e-2))
        W_ref = (U_x @ ((lam_m[None, :] / (mu_x[:, None] * lam_m[None, :] + eff_r)) * ((U_x.T @ C_np) @ Q_m))) @ Q_m.T
        b_ref = (y_mu - x_mu @ W_ref).reshape(-1)

        # GPU Sylvester solve (exact same algebra as `_fit_t1_bridges`)
        X_t = torch.as_tensor(X_np.astype(np.float32), device=dev_g)
        Y_t = torch.as_tensor(Y_np.astype(np.float32), device=dev_g)
        xm_t = X_t.mean(dim=0, keepdim=True)
        ym_t = Y_t.mean(dim=0, keepdim=True)
        Xc_t = X_t - xm_t
        Yc_t = Y_t - ym_t
        S_t = Xc_t.T @ Xc_t
        C_q = (Xc_t.T @ Yc_t) @ Q_g
        if F_dim == 1:
            mx_t = S_t.reshape(1).clamp_min(0.0)
            er_t = ((mx_t.mean() * 1e-2).clamp_min(1.0) * 1e-4).clamp_min(ridge)
            W_uq_t = (lam_g.unsqueeze(0) / (mx_t.unsqueeze(1) * lam_g.unsqueeze(0) + er_t)) * C_q
            W_t = W_uq_t @ Q_g.T
        else:
            mx_np, ux_np = np.linalg.eigh(0.5 * (S_t.cpu().numpy().astype(np.float64) + S_t.cpu().numpy().astype(np.float64).T))
            mx_np = np.maximum(mx_np, 0.0)
            er_f = max(ridge, 1e-4 * max(1.0, float(mx_np.mean()) * 1e-2))
            mx_t = torch.as_tensor(mx_np.astype(np.float32), device=dev_g)
            ux_t = torch.as_tensor(np.ascontiguousarray(ux_np, dtype=np.float32), device=dev_g)
            W_uq_t = (lam_g.unsqueeze(0) / (mx_t.unsqueeze(1) * lam_g.unsqueeze(0) + er_f)) * (ux_t.T @ C_q)
            W_t = (ux_t @ W_uq_t) @ Q_g.T
        b_t = (ym_t - xm_t @ W_t).reshape(-1)
        assert np.allclose(W_t.cpu().numpy(), W_ref, atol=1e-4, rtol=1e-3)
        assert np.allclose(b_t.cpu().numpy(), b_ref, atol=1e-4, rtol=1e-3)

    # Also exercise the live `_fit_t1_bridges` GPU Sylvester code path inside `peel_step` (`d=40 > 32`)!
    V, n, B = 6, 6, 16
    embed = rng.normal(scale=0.3, size=(V, d)).astype(np.float32)
    embed[1, 1] = 2.5
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    ly.mlp[0, 0, 1] = 2.0
    ly.mlp[0, 1, 1] = 2.0
    ly.mlp[0, 2, 2] = 1.5
    lst40 = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly], reads=rng.normal(scale=0.3, size=(V, d)).astype(np.float32),
    )
    x40 = torch.randint(0, V, (B, n), generator=torch.Generator().manual_seed(60681))
    x40[:, 0] = 1
    ckpt40 = peel.DecompileCheckpoint(lst40)
    cache40 = peel._PeelCache(
        cached_rs_lenses=lens.fit_rs_lenses(lst40, x40[:8].to(dev_g), device=dev_g, dtype=torch.float32),
        site_metric_cache={(0, "mlp"): (lam_m, Q_m)},
    )
    cfg40 = peel.PeelConfig(
        simplify_first=False, use_search=False, use_mechanistic=True,
        use_metric_bridges=True, min_explained=-1.0, tier1_beat_mean_ablate=False,
        max_cum_kl=10.0, max_step_kl_inc=10.0, device=accel, dtype=torch.float32,
    )
    peel.peel_step(ckpt40, x40, cfg=cfg40, layer_range=(0, 1), device=dev_g, dtype=torch.float32, _cache=cache40)
    # GPU metric factors `(lam_g, Q_g)` were cached and reused on GPU when MLP candidates fit!
    if ((0, "mlp"), str(dev_g)) in cache40.site_metric_cache:
        lg_c, qg_c = cache40.site_metric_cache[((0, "mlp"), str(dev_g))]
        assert lg_c.device.type == dev_g.type and qg_c.device.type == dev_g.type


def test_wave7c_interp_ablated_readout_last_1_T():
    """[Wave 7C P0-2b] `interp.interpret` handles `(1, T)` ablation tensors on final-layer `readout='last'` (`Tq == 1`)."""
    d, V, T = 8, 6, 5
    rng = np.random.default_rng(70101)
    layers = [
        asm.Layer(
            mixer="btga",
            q=rng.normal(scale=0.3, size=(1, 2, d)).astype(np.float32),
            k=rng.normal(scale=0.3, size=(1, 2, d)).astype(np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=rng.normal(scale=0.3, size=(1, 2, 3, d)).astype(np.float32),
            mlp=rng.normal(scale=0.3, size=(2, 3, d)).astype(np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )
        for _ in range(2)
    ]
    lst = asm.Listing(
        arch="btga", n=T, readout="last", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=rng.normal(scale=0.5, size=(V, d)).astype(np.float32),
        pos=np.zeros((T, d), dtype=np.float32),
        layers=layers, reads=rng.normal(scale=0.5, size=(V, d)).astype(np.float32),
    )
    x = torch.randint(0, V, (4, T), generator=torch.Generator().manual_seed(70102))
    ab_full = {
        "L1 MLP 0": torch.linspace(0.0, 4.0, T, dtype=torch.float32).unsqueeze(0),
        "L1 OV 0.0": torch.linspace(-2.0, 2.0, T, dtype=torch.float32).unsqueeze(0),
    }
    ab_last = {
        "L1 MLP 0": torch.tensor([[4.0]], dtype=torch.float32),
        "L1 OV 0.0": torch.tensor([[2.0]], dtype=torch.float32),
    }
    r_full = interp.interpret(lst, x, ablate=ab_full, dtype=torch.float32)
    r_last = interp.interpret(lst, x, ablate=ab_last, dtype=torch.float32)
    assert torch.allclose(r_full.logits, r_last.logits, atol=1e-6)


def test_wave7c_interp_start_site_removes_upstream_inject_resid():
    """[Wave 7C P1-2] Removing `inject_resid` with `start_site` + `base` rewinds `start` on both standard and BAR listings."""
    d, V, T = 8, 6, 5
    rng = np.random.default_rng(70201)
    for use_br in (False, True):
        layers = [
            asm.Layer(
                mixer="btga",
                q=rng.normal(scale=0.3, size=(1, 2, d)).astype(np.float32),
                k=rng.normal(scale=0.3, size=(1, 2, d)).astype(np.float32),
                B=np.eye(2, dtype=np.float32)[None],
                ov=rng.normal(scale=0.3, size=(1, 2, 3, d)).astype(np.float32),
                mlp=rng.normal(scale=0.3, size=(2, 3, d)).astype(np.float32),
                gamma=np.ones((1, 2), dtype=np.float32),
            )
            for _ in range(2)
        ]
        lst = asm.Listing(
            arch="btga", n=T, readout="all", causal=False, pos_embed=False,
            heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
            embed=rng.normal(scale=0.5, size=(V, d)).astype(np.float32),
            pos=np.zeros((T, d), dtype=np.float32),
            layers=layers, reads=rng.normal(scale=0.5, size=(V, d)).astype(np.float32),
            routing_block_size=(1 if use_br else 0),
        )
        x = torch.randint(0, V, (4, T), generator=torch.Generator().manual_seed(70202))
        delta0 = torch.full((4, T, d), 2.0, dtype=torch.float32)
        base_inj = interp.interpret(lst, x, inject_resid={(0, "attn"): delta0}, dtype=torch.float32)
        clean = interp.interpret(lst, x, dtype=torch.float32)
        assert not torch.allclose(base_inj.logits, clean.logits, atol=1e-3)
        resumed = interp.interpret(lst, x, base=base_inj, start_site="L1 attn", inject_resid=None, dtype=torch.float32)
        assert torch.allclose(resumed.logits, clean.logits, atol=1e-5)


def test_wave7c_commit_circuit_merge_custom_encode_token():
    """[Wave 7C P1-3] `commit_circuit` forwards `encode_token` on merge and cleanly evicts cache on `ValueError`."""
    d, V, T = 8, 6, 5
    rng = np.random.default_rng(70301)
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
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=rng.normal(scale=0.5, size=(V, d)).astype(np.float32),
        pos=np.zeros((T, d), dtype=np.float32),
        layers=[ly], reads=rng.normal(scale=0.5, size=(V, d)).astype(np.float32),
    )
    x = torch.randint(0, V, (4, T), generator=torch.Generator().manual_seed(70302))
    enc = lambda tok: [1] if tok == "foo" else [0]

    ckpt = peel.DecompileCheckpoint(lst)
    w1 = rng.normal(scale=0.5, size=(1, d)).astype(np.float32)
    b1 = np.zeros((d,), dtype=np.float32)
    c1 = peel.PeeledCircuit(
        name="is_foo", kind="mlp-feature", expr=["=", "in", '"foo"'],
        units=["L0 MLP 0"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=None, W=w1, b=b1)],
    )
    ckpt.commit_circuit(c1, encode_token=enc)
    # Prime `_base_inject_cache` via `run_hybrid`
    _ = ckpt.run_hybrid(x, encode_token=enc, dtype=torch.float32)
    assert len(ckpt._base_inject_cache) == 1

    # (a) Merge with `encode_token=enc` updates cache cleanly and matches fresh run
    w2 = rng.normal(scale=0.5, size=(1, d)).astype(np.float32)
    c2 = peel.PeeledCircuit(
        name="is_foo_dup", kind="mlp-feature", expr=["=", "in", '"foo"'],
        units=["L0 MLP 1"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=None, W=w2, b=b1)],
    )
    _, merged = ckpt.commit_circuit(c2, encode_token=enc)
    assert merged is True
    out_cached = ckpt.run_hybrid(x, encode_token=enc, dtype=torch.float32).logits
    ckpt._base_inject_cache.clear()
    out_fresh = ckpt.run_hybrid(x, encode_token=enc, dtype=torch.float32).logits
    assert torch.allclose(out_cached, out_fresh, atol=1e-5)

    # (b) Merge WITHOUT `encode_token` when `env_d` is empty must catch `ValueError` and evict instead of crashing
    ckpt._env_cache.clear()
    for k_c, ent_c in list(ckpt._base_inject_cache.items()):
        ckpt._base_inject_cache[k_c] = (*ent_c[:5], {}, ent_c[6])
    c3 = peel.PeeledCircuit(
        name="is_foo_dup2", kind="mlp-feature", expr=["=", "in", '"foo"'],
        units=["L0 OV 0.0"],
        bridges=[peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=None, W=w2, b=b1)],
    )
    _, merged3 = ckpt.commit_circuit(c3)
    assert merged3 is True
    assert len(ckpt._base_inject_cache) == 0


def test_wave7c_peel_loop_b1_guard():
    """[Wave 7C P1-4] `peel_loop` rejects `B < 2` with a clear `ValueError`."""
    import pytest

    src = "(hybrid (n 4) (in 4) (out 2 none) (readout all) (latch (< in 2) in 'none))"
    lst = compile_program(src)
    ckpt = peel.DecompileCheckpoint(lst)
    x1 = torch.zeros((1, 4), dtype=torch.long)
    with pytest.raises(ValueError, match="B >= 2"):
        peel.peel_loop(ckpt, x1)


def test_wave7c_refresh_hyb_ref_lse_shape_and_no_drift(monkeypatch):
    """[Wave 7C P2-1] `_refresh_hyb_ref_if_stale` activates incremental LSE (`(*shape[:-1], 1)`) and prevents `< tol` drift."""
    from tga_algzoo.decompile.peel import bridges as bridges_mod, commit as commit_mod

    d, V, T, B = 8, 6, 4, 4
    rng = np.random.default_rng(70501)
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
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=rng.normal(scale=0.5, size=(V, d)).astype(np.float32),
        pos=np.zeros((T, d), dtype=np.float32),
        layers=[ly], reads=rng.normal(scale=0.5, size=(V, d)).astype(np.float32),
    )
    ckpt = peel.DecompileCheckpoint(lst)
    x_val = torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(70502))
    lg0 = torch.randn((B, T, V), dtype=torch.float32, generator=torch.Generator().manual_seed(70503))
    lse0 = bridges_mod._precompute_lse(lg0)
    assert lse0 is not None and lse0.shape == (B, T, 1)

    lse_call_shapes: list[tuple[int, ...]] = []
    orig_precompute = commit_mod._precompute_lse

    def _spy_lse(logits, **kw):
        lse_call_shapes.append(tuple(logits.shape))
        return orig_precompute(logits, **kw)

    monkeypatch.setattr(commit_mod, "_precompute_lse", _spy_lse)
    # Short-circuit `_commit_circuit_if_cum_ok` so `_commit_circuits_batched` only exercises `_refresh_hyb_ref_if_stale`
    monkeypatch.setattr(
        commit_mod,
        "_commit_circuit_if_cum_ok",
        lambda *a, **kw: (False, 0.0, 0.0, "stop"),
    )

    cand = peel.PeeledCircuit(name="c_dummy", kind="mlp-feature", expr=["=", "in", 1], units=["L0 MLP 0"])
    item = commit_mod._Tier1Candidate(
        cand=cand, nm_orig="c_dummy", feats_all=None, feats_val=None,
        mean_inj={(0, "mlp"): torch.zeros((B, T, d))},
        active_mask_val=None, r2_va=0.9, deps=set(),
    )
    pcfg = peel.PeelConfig(tier1_beat_mean_ablate=True, max_commits_per_step=1)
    cache = peel._PeelCache()
    state = commit_mod._CommitBatchState(
        committed=[], used_nms=set(), name_redirects={},
        cur_kl=0.0, cur_tail_kl=0.0,
        last_commit_fid=None, band_dirty_layer=None,
        hyb_logits_val_cur=lg0.clone(),
        hyb_hidden_val_cur=None,
        hyb_lse_val_cur=lse0.clone(),
        hyb_ent_val_cur=None,
        hyb_expw_val_cur=None,
        hyb_logits_val_ref=lg0.clone(),
        hyb_ref_stale=True,
    )

    # (a) Perturb ONLY 2 positions > tol_l: incremental fast path must compute LSE on shape `(2, V)`!
    lg1 = lg0.clone()
    lg1[0, 1] += 0.5
    lg1[2, 3] -= 0.5
    state.hyb_logits_val_cur = lg1
    state.hyb_ref_stale = True
    commit_mod._commit_circuits_batched(
        ckpt, [item], state, x_val, lg0, pcfg,
        use_guard=False, use_hidden_kl=False, pos_mask_val=None,
        prepared_rem=None, orig_lse_val=lse0, orig_ent_val=None, orig_expw_val=None,
        base_val_segments=None, ensure_ev_val_env=lambda: {}, cache=cache,
        encode_token=None, device=torch.device("cpu"), dtype=torch.float32,
    )
    assert lse_call_shapes == [(2, V)], f"Expected incremental LSE call (2, {V}), got {lse_call_shapes}"
    assert torch.allclose(state.hyb_lse_val_cur, orig_precompute(lg1), atol=1e-6)

    # (b) 20 small `< tol_l` steps (`4e-8` each = `8e-7` > `1e-7`) must NOT drift because `ref` stays pinned until refreshed!
    lg_drift = lg1.clone()
    for _ in range(20):
        lg_drift = lg_drift + 4e-8
        state.hyb_logits_val_cur = lg_drift
        state.hyb_ref_stale = True
        commit_mod._commit_circuits_batched(
            ckpt, [item], state, x_val, lg0, pcfg,
            use_guard=False, use_hidden_kl=False, pos_mask_val=None,
            prepared_rem=None, orig_lse_val=lse0, orig_ent_val=None, orig_expw_val=None,
            base_val_segments=None, ensure_ev_val_env=lambda: {}, cache=cache,
            encode_token=None, device=torch.device("cpu"), dtype=torch.float32,
        )
    max_err = float((state.hyb_lse_val_cur - orig_precompute(lg_drift)).abs().max().item())
    assert max_err <= 2e-7, f"LSE drifted by {max_err} (> tol_l)"

    # (c) Hidden-KL branch (`use_hidden_kl=True`) also leaves unchanged `hyb_hidden_val_ref` positions untouched
    prep_rem = interp.prepare_listing(lst, torch.device("cpu"), torch.float32, logits_only=True)
    h0 = torch.randn((B, T, d), dtype=torch.float32, generator=torch.Generator().manual_seed(70504))
    ent0, expw0 = bridges_mod._precompute_hidden_ref_from_hidden(h0, prep_rem.reads, lead_shape=(B, T))
    state_h = commit_mod._CommitBatchState(
        committed=[], used_nms=set(), name_redirects={},
        cur_kl=0.0, cur_tail_kl=0.0,
        last_commit_fid=None, band_dirty_layer=None,
        hyb_logits_val_cur=None,
        hyb_hidden_val_cur=h0.clone(),
        hyb_lse_val_cur=None,
        hyb_ent_val_cur=ent0.clone(),
        hyb_expw_val_cur=expw0.clone(),
        hyb_hidden_val_ref=h0.clone(),
        hyb_ref_stale=True,
    )
    h_drift = h0.clone()
    for _ in range(20):
        h_drift = h_drift + 4e-8
        state_h.hyb_hidden_val_cur = h_drift
        state_h.hyb_ref_stale = True
        commit_mod._commit_circuits_batched(
            ckpt, [item], state_h, x_val, None, pcfg,
            use_guard=False, use_hidden_kl=True, pos_mask_val=None,
            prepared_rem=prep_rem, orig_lse_val=None, orig_ent_val=ent0, orig_expw_val=expw0,
            base_val_segments=None, ensure_ev_val_env=lambda: {}, cache=cache,
            encode_token=None, device=torch.device("cpu"), dtype=torch.float32,
        )
    ent_exact, expw_exact = bridges_mod._precompute_hidden_ref_from_hidden(h_drift, prep_rem.reads, lead_shape=(B, T))
    assert float((state_h.hyb_ent_val_cur - ent_exact).abs().max().item()) <= 1e-5
    assert float((state_h.hyb_expw_val_cur - expw_exact).abs().max().item()) <= 1e-5


def test_wave7c_router_commit_invalidates_rr_cache():
    """[Wave 7C P2-2] Committing an upstream router circuit bumps `_rr_cache_version` and clears `_site_rr_inject_cache`."""
    d, V, T = 8, 6, 4
    rng = np.random.default_rng(70601)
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
        arch="btga", n=T, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=rng.normal(scale=0.5, size=(V, d)).astype(np.float32),
        pos=np.zeros((T, d), dtype=np.float32),
        layers=layers, reads=rng.normal(scale=0.5, size=(V, d)).astype(np.float32),
        routing_block_size=1,
    )
    ckpt = peel.DecompileCheckpoint(lst)
    # Commit a site-level `r-refine` bridge at `L1 mlp`
    c_rr = peel.PeeledCircuit(
        name="rr_l1", kind="r-refine", expr=["=", "in", 1],
        units=["L1 MLP 0"], draft_trig=[1],
        bridges=[peel.SiteBridge(layer=1, sublayer="mlp", feat_kind="scalar", domain=None, W=np.zeros((1, d), dtype=np.float32), b=np.zeros((d,), dtype=np.float32))],
    )
    ckpt.commit_circuit(c_rr)
    ckpt._site_rr_inject_cache[("dummy",)] = {(1, "mlp"): torch.zeros((2, T, d))}
    ver_before = ckpt._rr_cache_version

    # Commit an upstream router circuit at `L0 attn_router` (site <= L1 mlp)
    c_rt = peel.PeeledCircuit(
        name="rt_l0", kind="router", expr=["=", "in", 0],
        units=["L0 attn_router"], bridges=[],
    )
    ckpt.commit_circuit(c_rt)
    assert ckpt._rr_cache_version == ver_before + 1
    assert ckpt._site_rr_inject_cache == {}


def test_wave7c_lru_no_self_evict_dedup_and_pred_mask_key():
    """[Wave 7C P1-1] `_evict_byte_budget` never self-evicts, deduplicates shared `env_d`, and input-only `pred_in_expr` survives commits."""
    from tga_algzoo.decompile.peel import checkpoint as ckpt_mod

    assert ckpt_mod._BASE_INJECT_MAX_CPU_BYTES == 8 * (1024**3)
    assert ckpt_mod._BASE_INJECT_MAX_GPU_BYTES == 3 * (1024**3)
    assert ckpt_mod._SITE_RR_MAX_CPU_BYTES == 4 * (1024**3)
    assert ckpt_mod._SITE_RR_MAX_GPU_BYTES == 2 * (1024**3)
    assert ckpt_mod._PRED_MASK_CACHE_CAP == 2048

    # (a) Single oversized entry is NEVER self-evicted; inserting a 2nd evicts the 1st and keeps the 2nd
    cache: dict[str, torch.Tensor] = {"k1": torch.zeros(1024, dtype=torch.float32)}  # 4096 bytes
    ev0 = ckpt_mod._evict_byte_budget(cache, max_entries=4, max_gpu_bytes=1024, max_cpu_bytes=1024)
    assert ev0 == 0 and list(cache.keys()) == ["k1"]

    cache["k2"] = torch.zeros(1024, dtype=torch.float32)
    ev1 = ckpt_mod._evict_byte_budget(cache, max_entries=4, max_gpu_bytes=1024, max_cpu_bytes=1024)
    assert ev1 == 1 and list(cache.keys()) == ["k2"]

    # (b) Shared `env_d` tensors in `exclude_from` are NOT double-counted
    big_env_t = torch.zeros(1024, dtype=torch.float32)  # 4096 bytes
    env_cache_mock = {"ek": (("c0",), {"c0": big_env_t})}
    inj_cache_mock = {
        "e1": (big_env_t, torch.zeros(64, dtype=torch.float32)),  # 256 unique bytes
        "e2": (big_env_t, torch.zeros(64, dtype=torch.float32)),  # 256 unique bytes
    }
    ev2 = ckpt_mod._evict_byte_budget(
        inj_cache_mock, max_entries=4, max_gpu_bytes=1024, max_cpu_bytes=1024,
        exclude_from=env_cache_mock,
    )
    assert ev2 == 0 and len(inj_cache_mock) == 2

    # (c) Input-only `pred_in_expr` keys without `_circuits_version`, surviving unrelated commits
    ckey = (b"\x01" * 16, (4, 4), "torch.int64")
    c_in_only = peel.PeeledCircuit(
        name="rr_in", kind="r-refine", expr=["=", "in", 1],
        pred_in_expr=["and", ["=", "in", 1], ["<", "pos", 3]],
    )
    c_dep = peel.PeeledCircuit(
        name="rr_dep", kind="r-refine", expr=["=", "c0", 1],
        pred_in_expr=["=", "c0", 1],
    )
    k_in_v1 = peel.DecompileCheckpoint._pred_mask_key(ckey, c_in_only, 1)
    k_in_v9 = peel.DecompileCheckpoint._pred_mask_key(ckey, c_in_only, 9)
    assert k_in_v1 == k_in_v9 and k_in_v1[0] == ckey

    k_dep_v1 = peel.DecompileCheckpoint._pred_mask_key(ckey, c_dep, 1)
    k_dep_v9 = peel.DecompileCheckpoint._pred_mask_key(ckey, c_dep, 9)
    assert k_dep_v1 != k_dep_v9 and k_dep_v1[0] == ckey


def test_wave7c_search_passes_cache_layers(monkeypatch):
    """[Wave 7C P0-2] `bounded_circuit_search` passes `cache_layers={hotspot.layer}` when `hyb_run is None`."""
    d, V, T = 8, 6, 4
    rng = np.random.default_rng(70801)
    layers = [
        asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=rng.normal(scale=0.2, size=(2, 3, d)).astype(np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )
        for _ in range(3)
    ]
    lst = asm.Listing(
        arch="btga", n=T, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=rng.normal(scale=0.5, size=(V, d)).astype(np.float32),
        pos=np.zeros((T, d), dtype=np.float32),
        layers=layers, reads=rng.normal(scale=0.5, size=(V, d)).astype(np.float32),
    )
    ckpt = peel.DecompileCheckpoint(lst)
    x = torch.randint(0, V, (8, T), generator=torch.Generator().manual_seed(70802))
    hs = peel.Hotspot(
        layer=2, sublayer="mlp", units=["L2 MLP 0", "L2 MLP 1"],
        parents=[], relp_score=1.0, bank_dof=10,
    )

    seen_cache_layers: list[set[int] | None] = []
    orig_run_hybrid = ckpt.run_hybrid

    def _spy_run_hybrid(*args, **kwargs):
        if kwargs.get("logits_only") is False:
            seen_cache_layers.append(kwargs.get("cache_layers"))
        return orig_run_hybrid(*args, **kwargs)

    monkeypatch.setattr(ckpt, "run_hybrid", _spy_run_hybrid)
    peel.bounded_circuit_search(ckpt, hs, x, hyb_run=None, cfg=peel.PeelConfig(simplify_first=False))
    assert seen_cache_layers == [{2}]


def test_wave7c_subst_expr_iterative_deep_ast():
    """[Wave 7C P0-3] `_subst_expr` handles depth-1500 ASTs iteratively without `RecursionError` and preserves scoping."""
    from tga_algzoo.decompile.peel import step as step_mod

    # Build a depth-1500 alternating `+` / `if` AST with `"sym_leaf"` at the bottom
    deep: object = "sym_leaf"
    for i in range(1500):
        if i % 2 == 0:
            deep = ["+", deep, 1]
        else:
            deep = ["if", ["=", "in", 0], deep, 0]

    repl = ["+", "in", 7]
    out = step_mod._subst_expr(deep, {"sym_leaf": repl})
    cur = out
    for i in range(1499, -1, -1):
        assert isinstance(cur, list)
        if i % 2 == 0:
            assert cur[0] == "+" and cur[2] == 1
            cur = cur[1]
        else:
            assert cur[0] == "if" and cur[1] == ["=", "in", 0] and cur[3] == 0
            cur = cur[2]
    assert cur == repl and cur is not repl

    # Scoping / capture-avoidance check across `let`, `let*`, `vec-of`, `attend`, `cond`, `case`, `?`
    scoped = [
        "let", [["a", "x"], ["b", "a"]],
        ["let*", [["c", "a"], ["d", "c"]],
         ["attend", ["j"], ["=", "j", "x"], ["+", "a", "j"], "x"]],
    ]
    res_sc = step_mod._subst_expr(scoped, {"a": "A_SUB", "x": "X_SUB", "c": "C_SUB", "j": "J_SUB"})
    assert res_sc == [
        "let", [["a", "X_SUB"], ["b", "A_SUB"]],
        ["let*", [["c", "a"], ["d", "c"]],
         ["attend", ["j"], ["=", "j", "X_SUB"], ["+", "a", "j"], "X_SUB"]],
    ]


def test_wave8c_interp_slot_mask_all_modes_and_resume():
    """[Wave 8C P1-1] `slot_mask` is applied identically across `logits_only=True`, `logits_only=False`,
    `slim_cache=True`, intervened layers (`ablate`), and `base=` resumption across `btga`, `hybrid`,
    `bgdn`, `readout='all'/'last'`, and Block AttnRes (`layers_per_block=2`)."""
    from tga_algzoo.models.arch import ModelConfig, build_model

    def _zero_dead_slots(lst: asm.Listing, keep_mask_np: np.ndarray) -> asm.Listing:
        z = copy.deepcopy(lst)
        dead = keep_mask_np == 0
        z.embed = z.embed.copy()
        z.embed[..., dead] = 0.0
        if z.val_bias is not None:
            z.val_bias = z.val_bias.copy()
            z.val_bias[..., dead] = 0.0
        if z.pos_embed:
            z.pos = z.pos.copy()
            z.pos[..., dead] = 0.0
        for ly in z.layers:
            ly.ov = ly.ov.copy()
            ly.ov[:, :, 2, dead] = 0.0
            if ly.mlp.shape[0] > 0:
                ly.mlp = ly.mlp.copy()
                ly.mlp[:, 2, dead] = 0.0
        return z

    configs = [
        ("btga", "hist", 2, 0),
        ("btga", "2nd_argmax", 2, 0),
        ("hybrid", "hist", 2, 0),
        ("hybrid", "2nd_argmax", 2, 0),
        ("bgdn", "hist", 2, 0),
        ("bgdn", "2nd_argmax", 2, 0),
        ("hybrid", "hist", 2, 2),
        ("hybrid", "2nd_argmax", 2, 2),
        ("btga", "hist", 2, 2),
        ("bgdn", "hist", 2, 2),
    ]

    for idx_c, (arch, task, n_layers, lpb) in enumerate(configs):
        cfg_kw = dict(
            task=task,
            seq_len=6,
            arch=arch,
            d_model=8,
            n_heads=2,
            mlp_dim=6,
        )
        if lpb > 0:
            cfg_kw["n_blocks"] = 2
            cfg_kw["layers_per_block"] = lpb
        else:
            cfg_kw["n_layers"] = n_layers
        cfg = ModelConfig(**cfg_kw)
        model = build_model(cfg, seed=810 + idx_c).eval()
        # Perturb BAR routers so routing weights depend nontrivially on bank contents
        if lpb > 0:
            gen_r = torch.Generator().manual_seed(910 + idx_c)
            with torch.no_grad():
                for blk in model.blocks:
                    if getattr(blk, "attn_router", None) is not None:
                        blk.attn_router.query.normal_(0, 0.4, generator=gen_r)
                        blk.attn_router.bias.normal_(0, 0.2, generator=gen_r)
                    if getattr(blk, "mlp_router", None) is not None:
                        blk.mlp_router.query.normal_(0, 0.4, generator=gen_r)
                        blk.mlp_router.bias.normal_(0, 0.2, generator=gen_r)
                if getattr(model, "readout_router", None) is not None:
                    model.readout_router.query.normal_(0, 0.4, generator=gen_r)
                    model.readout_router.bias.normal_(0, 0.2, generator=gen_r)

        lst = asm.disassemble(model, np.eye(cfg.d_model))
        gen_x = torch.Generator().manual_seed(710 + idx_c)
        if lst.vocab is not None:
            x = torch.randint(0, lst.vocab, (6, lst.n), generator=gen_x)
        else:
            x = torch.randn((6, lst.n), generator=gen_x)

        # Pass CPU float32 mask while running float64 to also test cast/move at entry
        sm_np = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.float32)
        sm2_np = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.float32)
        sm = torch.from_numpy(sm_np)
        sm2 = torch.from_numpy(sm2_np)
        dead_idx = sm_np == 0

        lst_zeroed = _zero_dead_slots(lst, sm_np)
        ref = interp.interpret(lst_zeroed, x, dtype=torch.float64)

        r_lo = interp.interpret(lst, x, dtype=torch.float64, logits_only=True, slot_mask=sm)
        r_full = interp.interpret(lst, x, dtype=torch.float64, logits_only=False, slot_mask=sm)
        prep_lo = interp.prepare_listing(lst, device=torch.device("cpu"), dtype=torch.float64, logits_only=True)
        r_slim = interp.interpret(
            lst, x, dtype=torch.float64, logits_only=False, slim_cache=True, prepared=prep_lo, slot_mask=sm
        )

        # Verify ground-truth equivalence against zeroed listing AND across all execution modes
        assert torch.allclose(r_lo.logits, ref.logits, atol=1e-6), f"{arch}/{task}/lpb={lpb} logits_only mismatch"
        assert torch.allclose(r_full.logits, ref.logits, atol=1e-6), f"{arch}/{task}/lpb={lpb} full mismatch"
        assert torch.allclose(r_slim.logits, ref.logits, atol=1e-6), f"{arch}/{task}/lpb={lpb} slim_cache mismatch"

        # Verify residual streams & BAR banks are genuinely zeroed in dead slots
        for s_k, r_t in r_full.resid.items():
            assert float(r_t[..., dead_idx].abs().max().item()) == 0.0, f"unmasked resid at {s_k}"
        for b_k, b_t in r_full.br_banks.items():
            assert float(b_t[..., dead_idx].abs().max().item()) == 0.0, f"unmasked br_bank {b_k}"

        # Intervened layers (both attn OV and MLP ablation hit the full/intervened branch)
        ab = {"L0 OV 0.0": 0.0, "L0 MLP 0": 0.0}
        ref_ab = interp.interpret(lst_zeroed, x, dtype=torch.float64, ablate=ab)
        r_ab_lo = interp.interpret(lst, x, dtype=torch.float64, logits_only=True, ablate=ab, slot_mask=sm)
        r_ab_full = interp.interpret(lst, x, dtype=torch.float64, logits_only=False, ablate=ab, slot_mask=sm)
        assert torch.allclose(r_ab_lo.logits, ref_ab.logits, atol=1e-6), f"{arch}/{task}/lpb={lpb} ablate lo mismatch"
        assert torch.allclose(r_ab_full.logits, ref_ab.logits, atol=1e-6), f"{arch}/{task}/lpb={lpb} ablate full mismatch"

        # `_resume` / `base=` safety: must NEVER reuse differently-masked residual states
        r_no_sm = interp.interpret(lst, x, dtype=torch.float64, logits_only=False)
        assert not torch.allclose(r_no_sm.logits, ref.logits, atol=1e-4), "sanity: mask should change logits"

        # Direct `_resume` check: mismatched slot_mask returns None; equal slot_mask resumes cleanly
        assert (
            interp._resume(lst, x, torch.float64, torch.device("cpu"), {}, {}, {}, {}, {}, {}, r_no_sm, sm.to(torch.float64))
            is None
        )
        assert (
            interp._resume(lst, x, torch.float64, torch.device("cpu"), {}, {}, {}, {}, {}, {}, r_full, None)
            is None
        )
        assert (
            interp._resume(lst, x, torch.float64, torch.device("cpu"), {}, {}, {}, {}, {}, {}, r_full, sm2.to(torch.float64))
            is None
        )
        res_same = interp._resume(
            lst, x, torch.float64, torch.device("cpu"), {"L1 MLP 0": 0.0}, {}, {}, {}, {}, {}, r_full, sm.to(torch.float64).clone()
        )
        assert res_same is not None and res_same > 0

        r_from_unmasked = interp.interpret(lst, x, dtype=torch.float64, base=r_no_sm, slot_mask=sm)
        r_from_unmasked_ss = interp.interpret(
            lst, x, dtype=torch.float64, base=r_no_sm, start_site="L1 attn", slot_mask=sm
        )
        r_from_masked_none = interp.interpret(lst, x, dtype=torch.float64, base=r_full, slot_mask=None)
        r_from_masked_other = interp.interpret(lst, x, dtype=torch.float64, base=r_full, slot_mask=sm2)
        ref_sm2 = interp.interpret(_zero_dead_slots(lst, sm2_np), x, dtype=torch.float64)
        r_from_masked_same = interp.interpret(
            lst, x, dtype=torch.float64, base=r_full, ablate={"L1 MLP 0": 0.0}, slot_mask=sm.clone()
        )
        ref_l1_ab = interp.interpret(lst_zeroed, x, dtype=torch.float64, ablate={"L1 MLP 0": 0.0})

        assert torch.allclose(r_from_unmasked.logits, ref.logits, atol=1e-6)
        assert torch.allclose(r_from_unmasked_ss.logits, ref.logits, atol=1e-6)
        assert torch.allclose(r_from_masked_none.logits, r_no_sm.logits, atol=1e-6)
        assert torch.allclose(r_from_masked_other.logits, ref_sm2.logits, atol=1e-6)
        assert torch.allclose(r_from_masked_same.logits, ref_l1_ab.logits, atol=1e-6)


def test_wave8c_build_program_deep_ast_no_recursion_error():
    """[Wave 8C P0-1] `build_program` uses iterative `_deep_copy_expr` and never hits `RecursionError` on depth-1200 ASTs."""
    lst = compile_program("(hybrid (n 4) (in 4) (out 4) (readout all) (prev in 1 0))")

    def _deep_ast(leaf: object, depth: int = 1200) -> list:
        cur: object = leaf
        for _ in range(depth):
            cur = ["+", cur, 0]
        return cur  # type: ignore[return-value]

    deep_circ = _deep_ast(["if", ["=", "in", 1], 1.0, 0.0], depth=1200)
    deep_score = ["vote", ["=", _deep_ast("c_deep", depth=1200), 1.0], ["vec", 0], 1.0]
    deep_ref = ["vote", ["=", _deep_ast("top", depth=1200), 0], ["vec", 1], 0.5]

    ckpt = peel.DecompileCheckpoint(lst)
    ckpt.circuits.append(
        peel.PeeledCircuit(
            name="c_deep",
            kind="real",
            expr=deep_circ,
            def_head="define",
            units=[],
            bridges=[],
            bank_dof=2,
            expr_dof=2,
            round_added=1,
            source="mechanistic",
            score_exprs=[deep_score],
        )
    )
    ckpt.circuits.append(
        peel.PeeledCircuit(
            name="rr_deep",
            kind="r-refine",
            expr=deep_ref,
            def_head="define",
            units=[],
            bridges=[],
            bank_dof=2,
            expr_dof=2,
            round_added=1,
            source="r-refine",
            score_exprs=[deep_ref],
        )
    )

    prog = ckpt.build_program(simplify=False)
    # Verify deep copy independence (mutating returned AST does not mutate checkpoint)
    c_def = next(s for s in prog.body if isinstance(s, list) and s[0] == "define" and s[1] == "c_deep")
    assert c_def[2] is not deep_circ
    c_def[2][2] = 999
    assert deep_circ[2] == 0

    # Also test `final_expr` branch with a depth-1200 AST and zero remainder units
    ckpt_fin = peel.DecompileCheckpoint(lst)
    for ly in ckpt_fin.remainder.layers:
        ly.ov[:, :, 2] = 0.0
        if ly.mlp.shape[0] > 0:
            ly.mlp[:, 2] = 0.0
    deep_final = _deep_ast(["in"], depth=1200)
    ckpt_fin.final_expr = deep_final
    prog_fin = ckpt_fin.build_program(simplify=False)
    assert prog_fin.body[-1] is not deep_final


def test_wave8c_obj_gpu_cpu_bytes_chainmap_and_dict_state():
    """[Wave 8C P2-1] `_obj_gpu_cpu_bytes` accounts for `collections.ChainMap` / `Mapping` and
    `StreamVal.dict_state` (`_ScalarDictState` and `_ConditionalDictState`), enabling LRU eviction."""
    from collections import ChainMap
    from tga_algzoo.decompile.peel import checkpoint as ckpt_mod
    from tga_algzoo.shrdlu.eval import _ConditionalDictState, _ScalarDictState

    t_parent = torch.zeros((4, 8), dtype=torch.float32)  # 128 B
    t_child = torch.zeros((4, 16), dtype=torch.float32)  # 256 B
    t_shadow = torch.zeros((4, 4), dtype=torch.float32)  # 64 B (shadowed in parent but still referenced)
    cm = ChainMap(
        {"a": shrdlu.StreamVal(data=t_child, kind="real"), "shared": t_parent},
        {"a": shrdlu.StreamVal(data=t_shadow, kind="real"), "shared": t_parent},
    )
    gb, cb = ckpt_mod._obj_gpu_cpu_bytes(cm)
    assert gb == 0
    assert cb == 128 + 256 + 64

    # `_ScalarDictState` tensors (including `_wmat_cache` and `_seg_cache`)
    dec = torch.ones((2, 6), dtype=torch.float64)         # 96 B
    key = torch.zeros((2, 6), dtype=torch.int64)          # 96 B
    key_none = torch.zeros((2, 6), dtype=torch.bool)      # 12 B
    val = torch.ones((2, 6), dtype=torch.float64)         # 96 B
    wmat = torch.eye(6, dtype=torch.float64).unsqueeze(0).expand(2, 6, 6).contiguous()  # 576 B
    seg = torch.zeros((2, 6), dtype=torch.int64)          # 96 B
    sds = _ScalarDictState(
        dec=dec, key=key, key_none=key_none, val=val, val_none=None,
        mode="add", val_is_vec=False, use_real=True,
        _seg_cache=seg, _wmat_cache=wmat,
    )
    sv_data = torch.zeros((2, 6), dtype=torch.float32)    # 48 B
    sv_dict = shrdlu.StreamVal(data=sv_data, kind="dict", dict_state=sds)
    expected_sds_bytes = 48 + 96 + 96 + 12 + 96 + 576 + 96
    gb_s, cb_s = ckpt_mod._obj_gpu_cpu_bytes(sv_dict)
    assert gb_s == 0 and cb_s == expected_sds_bytes

    # `_ConditionalDictState` wrapping two dict `StreamVal`s
    cond_m = torch.ones((2, 6), dtype=torch.bool)         # 12 B
    f_data = torch.zeros((2, 6), dtype=torch.float32)     # 48 B
    sv_false = shrdlu.StreamVal(data=f_data, kind="dict", dict_state=None)
    cds = _ConditionalDictState(cond_mask=cond_m, true_sv=sv_dict, false_sv=sv_false)
    sv_cond = shrdlu.StreamVal(
        data=torch.zeros((2, 6), dtype=torch.float32), kind="dict", dict_state=cds
    )
    gb_c, cb_c = ckpt_mod._obj_gpu_cpu_bytes(sv_cond)
    assert gb_c == 0 and cb_c == 48 + 12 + expected_sds_bytes + 48

    # `_evict_byte_budget` actually evicts older `ChainMap` entries carrying `dict_state` when over CPU budget
    cache_d = {
        "old": ChainMap({"d": sv_cond}),
        "new": ChainMap({"d": shrdlu.StreamVal(data=torch.zeros((2, 6), dtype=torch.float32), kind="real")}),
    }
    evicted = ckpt_mod._evict_byte_budget(cache_d, max_entries=4, max_gpu_bytes=1024, max_cpu_bytes=512)
    assert evicted == 1 and list(cache_d.keys()) == ["new"]


def test_wave8c_seed_streams_shared_zero_delta_and_float32_sym():
    """[Wave 8C P2-3] `_build_ckpt_seed_streams_and_inject` shares a single read-only broadcast-zero
    `delta` view across all seed streams and keeps `sym` compact in `float32`."""
    lst = compile_program("(hybrid (n 6) (in 6) (out 6) (readout all) (prev in 1 0))")
    x = torch.randint(0, 6, (8, 6), generator=torch.Generator().manual_seed(808))
    ckpt = peel.DecompileCheckpoint(lst)
    ckpt.commit_circuit(
        peel.PeeledCircuit(
            name="c_eq1", kind="bool", expr=["=", "in", 1], def_head="define",
            units=["L0 OV 0.0"], bridges=[], bank_dof=4, expr_dof=2, round_added=1, source="mechanistic",
        )
    )
    ckpt.commit_circuit(
        peel.PeeledCircuit(
            name="c_eq2", kind="bool", expr=["=", "in", 2], def_head="define",
            units=["L0 OV 0.1"], bridges=[], bank_dof=4, expr_dof=2, round_added=1, source="mechanistic",
        )
    )
    seeds, _ = peel._build_ckpt_seed_streams_and_inject(ckpt, x)
    assert set(seeds.keys()) == {"c_eq1", "c_eq2"}
    s1, s2 = seeds["c_eq1"], seeds["c_eq2"]

    # Shared read-only broadcast-zero delta view
    assert s1.delta is s2.delta
    assert s1.delta.shape == (8, 6, 1) and s1.delta.dtype == np.float32
    assert s1.delta.strides == (0, 0, 0)
    assert not s1.delta.flags.writeable
    assert float(np.abs(s1.delta).max()) == 0.0

    # Compact float32 sym matching exact symbolic values
    assert s1.sym.dtype == np.float32 and s1.sym.shape == (8, 6)
    assert s2.sym.dtype == np.float32 and s2.sym.shape == (8, 6)
    np.testing.assert_allclose(s1.sym, (x.numpy() == 1).astype(np.float32))
    np.testing.assert_allclose(s2.sym, (x.numpy() == 2).astype(np.float32))


def test_wave9b_p0_1_weight_space_commit_refreshes_stale_hyb_ref(monkeypatch):
    """[Wave 9B P0-1] Weight-space (`operator`/`subspace`) peels in `_commit_single` MUST refresh
    stale `hyb_lse_val_cur` (logits-KL) and `(hyb_ent_val_cur, hyb_expw_val_cur)` (hidden-KL)
    after an earlier commit before invoking `_commit_circuit_if_cum_ok` / `_check_weight_space_double_gate`."""
    from rslens import kl as rslens_kl
    from tga_algzoo.decompile.peel import commit as commit_mod

    rng = np.random.default_rng(901)
    d, T, B = 8, 4, 6
    dev = torch.device("cpu")
    dt = torch.float32

    def _make_listing(out_c: int) -> asm.Listing:
        V = min(out_c, 8)
        ly = asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None].copy(),
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=(rng.standard_normal((2, 3, d)) * 0.2).astype(np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )
        return asm.Listing(
            arch="btga", n=T, readout="all", causal=True, pos_embed=False,
            heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=out_c,
            embed=(rng.standard_normal((V, d)) * 0.3).astype(np.float32),
            pos=None, layers=[ly],
            reads=(rng.standard_normal((out_c, d)) * 0.25).astype(np.float32),
        )

    def _make_wd_item(out_c: int) -> commit_mod._Tier1Candidate:
        cand = peel.PeeledCircuit(
            name="op_wd_test", kind="bool", expr=["=", "in", 1], def_head="define",
            units=[], bridges=[
                peel.SiteBridge(
                    layer=0, sublayer="mlp", feat_kind="scalar", domain=2,
                    W=np.zeros((1, d), dtype=np.float32), b=np.zeros(d, dtype=np.float32),
                )
            ],
            bank_dof=d, expr_dof=2, round_added=1, source="operator",
        )
        return commit_mod._Tier1Candidate(
            cand=cand,
            nm_orig="op_wd_test",
            feats_all=None,
            feats_val=None,
            mean_inj={},
            mean_post_draft=[],
            active_mask_val=torch.ones((B, T), dtype=torch.bool),
            r2_va=0.95,
            deps=set(),
            weight_deltas=[("L0 MLP 0", np.ones(d, dtype=np.float32) * 0.05)],
        )

    # --- Case 1: Logits-KL mode (`out < 4096`), stale `hyb_lse_val_cur` after earlier commit ---
    lst_lg = _make_listing(out_c=8)
    x_lg = torch.randint(0, 8, (B, T), generator=torch.Generator().manual_seed(11))
    ckpt_lg = peel.DecompileCheckpoint(lst_lg)
    prep_lg = interp.prepare_listing(ckpt_lg.remainder, dev, dt, logits_only=True)
    orig_lg = interp.interpret(lst_lg, x_lg, logits_only=True, prepared=prep_lg).logits.detach()
    orig_lse = rslens_kl.precompute_lse(orig_lg)
    # Simulate an earlier commit shifting `hyb_logits_val_cur` and leaving `hyb_lse_val_cur` stale
    hyb_lg_new = orig_lg + 2.5 * torch.linspace(-1.0, 1.0, 8).view(1, 1, 8)
    expected_new_lse = rslens_kl.precompute_lse(hyb_lg_new)
    assert not torch.allclose(orig_lse, expected_new_lse, atol=1e-2)

    state_lg = commit_mod._CommitBatchState(
        cur_kl=0.01, last_commit_fid=None,
        hyb_logits_val_cur=hyb_lg_new, hyb_logits_val_ref=orig_lg,
        hyb_hidden_val_cur=None, hyb_lse_val_cur=orig_lse.clone(),
        hyb_ent_val_cur=None, hyb_expw_val_cur=None,
        hyb_ref_stale=True, band_dirty_layer=None, used_nms=set(), committed=[],
    )
    seen_lg: dict[str, torch.Tensor | bool | None] = {}

    def _spy_commit_lg(*args, **kwargs):
        seen_lg["hyb_logits_val"] = kwargs.get("hyb_logits_val")
        seen_lg["hyb_lse_val"] = kwargs.get("hyb_lse_val")
        seen_lg["stale_at_call"] = state_lg.hyb_ref_stale
        return False, state_lg.cur_kl, state_lg.cur_tail_kl, "causal_necessity"

    monkeypatch.setattr(commit_mod, "_commit_circuit_if_cum_ok", _spy_commit_lg)
    commit_mod._commit_circuits_batched(
        ckpt_lg, [_make_wd_item(8)], state_lg, x_lg, orig_lg,
        peel.PeelConfig(tier1_beat_mean_ablate=True),
        use_guard=False, use_hidden_kl=False, pos_mask_val=None,
        prepared_rem=prep_lg, orig_lse_val=orig_lse,
        orig_ent_val=None, orig_expw_val=None, base_val_segments=None,
        ensure_ev_val_env=lambda: {}, cache=commit_mod._PeelCache(),
        encode_token=None, device=dev, dtype=dt,
    )
    assert seen_lg["stale_at_call"] is False
    assert seen_lg["hyb_lse_val"] is not None
    assert torch.allclose(seen_lg["hyb_lse_val"], expected_new_lse, atol=1e-5)

    # --- Case 2: Hidden-KL mode (`out >= 4096`), stale `(hyb_ent_val_cur, hyb_expw_val_cur)` ---
    lst_hd = _make_listing(out_c=4096)
    x_hd = torch.randint(0, 8, (B, T), generator=torch.Generator().manual_seed(12))
    ckpt_hd = peel.DecompileCheckpoint(lst_hd)
    prep_hd = interp.prepare_listing(ckpt_hd.remainder, dev, dt, logits_only=True)
    orig_h = interp.interpret(lst_hd, x_hd, logits_only=True, return_hidden=True, prepared=prep_hd).logits.detach()
    orig_ent, orig_expw = rslens_kl.precompute_hidden_kl_ref_from_hidden(orig_h, prep_hd.reads)
    hyb_h_new = orig_h + 1.5 * torch.linspace(-1.0, 1.0, d).view(1, 1, d)
    expected_ent, expected_expw = rslens_kl.precompute_hidden_kl_ref_from_hidden(hyb_h_new, prep_hd.reads)
    assert not torch.allclose(orig_ent, expected_ent, atol=1e-3)
    assert not torch.allclose(orig_expw, expected_expw, atol=1e-3)

    state_hd = commit_mod._CommitBatchState(
        cur_kl=0.01, last_commit_fid=None,
        hyb_logits_val_cur=None, hyb_hidden_val_cur=hyb_h_new, hyb_hidden_val_ref=orig_h,
        hyb_lse_val_cur=None,
        hyb_ent_val_cur=orig_ent.clone(), hyb_expw_val_cur=orig_expw.clone(),
        hyb_ref_stale=True, band_dirty_layer=None, used_nms=set(), committed=[],
    )
    seen_hd: dict[str, torch.Tensor | bool | None] = {}

    def _spy_commit_hd(*args, **kwargs):
        seen_hd["hyb_ent_val"] = kwargs.get("hyb_ent_val")
        seen_hd["hyb_expw_val"] = kwargs.get("hyb_expw_val")
        seen_hd["stale_at_call"] = state_hd.hyb_ref_stale
        return False, state_hd.cur_kl, state_hd.cur_tail_kl, "causal_necessity"

    monkeypatch.setattr(commit_mod, "_commit_circuit_if_cum_ok", _spy_commit_hd)
    commit_mod._commit_circuits_batched(
        ckpt_hd, [_make_wd_item(4096)], state_hd, x_hd, None,
        peel.PeelConfig(tier1_beat_mean_ablate=True),
        use_guard=False, use_hidden_kl=True, pos_mask_val=None,
        prepared_rem=prep_hd, orig_lse_val=None,
        orig_ent_val=orig_ent, orig_expw_val=orig_expw, base_val_segments=None,
        ensure_ev_val_env=lambda: {}, cache=commit_mod._PeelCache(),
        encode_token=None, device=dev, dtype=dt,
    )
    assert seen_hd["stale_at_call"] is False
    assert seen_hd["hyb_ent_val"] is not None and seen_hd["hyb_expw_val"] is not None
    assert torch.allclose(seen_hd["hyb_ent_val"], expected_ent, atol=1e-5)
    assert torch.allclose(seen_hd["hyb_expw_val"], expected_expw, atol=1e-5)


def test_wave9b_p2_1_copy_suppress_strict_past_kv_match_parity():
    """[Wave 9B P2-1] O(B*T log T) `_strict_past_kv_match` used in `_fit_copy_suppress_bridge`
    matches the dense `[B, T, T]` strictly-past broadcast bit-for-bit across `Tq_o <= T` and large `T`."""
    from tga_algzoo.decompile.lifters.btga import _strict_past_kv_match

    rng = np.random.default_rng(921)
    for B, T, Tq_o, V in [(4, 1, 1, 8), (6, 12, 12, 10), (5, 16, 8, 12), (8, 64, 64, 32)]:
        x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
        dt_np = rng.integers(0, V, size=(B, Tq_o), dtype=np.int64)
        tril_past = np.tril(np.ones((Tq_o, T), dtype=bool), k=-1)
        ref = ((dt_np[:, :, None] == x_np[:, None, :]) & tril_past[None, :, :]).any(axis=-1)
        got, _ = _strict_past_kv_match(x_np if Tq_o == T else x_np[:, :Tq_o], dt_np)
        np.testing.assert_array_equal(got, ref)


def test_wave10b_p1_1_bounded_candidates_typed_defaults_pass_check_program():
    """[Wave 10B P1-1] `_enumerate_bounded_candidates` picks typed defaults (`False` for `bool`,
    `0.0` for `real`, `'none` only for `int`) on bTGA `attend`/`lookup-last` so every candidate
    passes `shrdlu.check_program`."""
    from tga_algzoo.decompile.peel import search as search_mod
    from tga_algzoo.models.arch import ModelConfig, build_model

    model = build_model(ModelConfig(task="hist", seq_len=4, arch="btga", d_model=8, n_heads=2, mlp_dim=4, n_layers=1), seed=101).eval()
    lst = asm.disassemble(model, np.eye(8))
    ckpt = peel.DecompileCheckpoint(lst)
    B, T, d = 4, 4, lst.d
    x_np = np.array([[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2]], dtype=np.int64)
    delta_tr = np.ones((B, T, d), dtype=np.float64) * 0.1
    delta_tr[:, 0, :] *= -1.0

    env = {
        "in": shrdlu.StreamVal(torch.from_numpy(x_np), "int", domain=4),
        "qb": shrdlu.StreamVal(torch.from_numpy(x_np == 1), "bool"),
        "kb": shrdlu.StreamVal(torch.from_numpy(x_np == 2), "bool"),
        "qi": shrdlu.StreamVal(torch.from_numpy(x_np), "int", domain=4),
        "ki": shrdlu.StreamVal(torch.from_numpy((x_np + 1) % 4), "int", domain=4),
        "vb": shrdlu.StreamVal(torch.from_numpy(x_np == 3), "bool"),
        "vr": shrdlu.StreamVal(torch.from_numpy(x_np.astype(np.float32) * 0.25), "real"),
        "vi": shrdlu.StreamVal(torch.from_numpy(x_np), "int", domain=4),
    }
    base_defs = [
        ["define", "qb", ["=", "in", 1]],
        ["define", "kb", ["=", "in", 2]],
        ["define", "qi", "in"],
        ["define", "ki", ["if", ["=", "in", 3], 0, ["+", "in", 1]]],
        ["define", "vb", ["=", "in", 3]],
        ["define", "vr", ["*", ["real", "in"], 0.25]],
        ["define", "vi", "in"],
    ]

    for v_name, exp_def in [("vb", False), ("vr", 0.0), ("vi", "'none")]:
        for q_name, k_name in [("qb", "kb"), ("qi", "ki")]:
            hs = search_mod.Hotspot(
                layer=0,
                sublayer="attn",
                units=["L0 OV 0.0"],
                relp_score=1.0,
                parents=[v_name, q_name, k_name],
                q_parents=[q_name],
                k_parents=[k_name],
                bank_dof=8,
            )
            cands = search_mod._enumerate_bounded_candidates(ckpt, hs, env, x_np, delta_tr)
            attend_cands = [ex for ex, _ in cands if isinstance(ex, list) and ex and ex[0] in ("attend", "lookup-last")]
            assert attend_cands, f"expected attend/lookup-last candidates for v={v_name}, q={q_name}, k={k_name}"
            for ex in attend_cands:
                assert ex[-1] == exp_def, f"expected default {exp_def!r} for v={v_name}, got {ex!r}"
            for ex, _ in cands:
                prog = shrdlu.Program(
                    arch="btga", n=T, vocab=4, out=4, readout="all",
                    bidirectional=True, ape=True,
                    body=[*base_defs, ["define", "cand_test", ex], 0],
                )
                issues = shrdlu.check_program(prog)
                assert not issues, f"check_program failed for v={v_name}, expr={ex!r}: {issues}"


def test_wave10b_p1_2_large_vec_ema_uses_out_not_vocab():
    """[Wave 10B P1-2] `_build_bindings_program`, `_eval_bindings_env`, and `_get_cached_env`
    size omitted-C `(ema dec (one-hot ...))` against `out` (not `vocab`), while still passing
    `vocab` to `shrdlu.eval_program`."""
    from tga_algzoo.decompile.peel import bridges as bridges_mod

    def _make_listing(vocab_sz: int, out_sz: int) -> asm.Listing:
        rng = np.random.default_rng(102)
        d = 4
        ly = asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None].copy(),
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )
        return asm.Listing(
            arch="hybrid", n=4, readout="all", causal=True, pos_embed=False,
            heads=1, head_dim=2, mlp_dim=2, d=d, vocab=vocab_sz, out=out_sz,
            embed=(rng.standard_normal((vocab_sz, d)) * 0.1).astype(np.float32),
            pos=None, layers=[ly],
            reads=(rng.standard_normal((out_sz, d)) * 0.1).astype(np.float32),
        )

    # Case A: vocab=128 (> 64) but out=4 (<= 64) -> omitted-C `(one-hot ...)` has width 4, MUST NOT be skipped!
    lst_small_out = _make_listing(vocab_sz=128, out_sz=4)
    x_a = torch.tensor([[0, 1, 2, 3], [100, 120, 5, 7]], dtype=torch.int64)
    s_cls_expr = ["if", ["=", "in", 1], 1, ["if", ["=", "in", 2], 2, 0]]
    prog_a = shrdlu.Program(
        arch="hybrid", n=4, vocab=128, out=4, readout="all",
        body=[
            ["define", "s_cls", s_cls_expr],
            ["define", "ema_small", ["ema", 0.5, ["one-hot", "s_cls"]]],
            0,
        ],
    )
    p_bind_a = bridges_mod._build_bindings_program(prog_a, 4, vocab_size=128)
    defined_a = {f[1] for f in p_bind_a.body[:-1] if isinstance(f, list) and len(f) == 3 and f[0] == "define"}
    assert "ema_small" in defined_a
    ev_a = bridges_mod._eval_bindings_env(prog_a, x_a, vocab_size=128)
    assert "ema_small" in ev_a.env and ev_a.env["ema_small"].data.shape == (2, 4, 4)

    ckpt_a = peel.DecompileCheckpoint(lst_small_out)
    ckpt_a.circuits.append(
        peel.PeeledCircuit(
            name="s_cls", kind="int", expr=s_cls_expr, def_head="define",
            units=[], bridges=[], bank_dof=4, expr_dof=1, round_added=1, source="mechanistic",
        )
    )
    # Prime `_env_cache` with s_cls, then append ema_small to exercise incremental `_get_cached_env` path
    env_a0 = ckpt_a._get_cached_env(x_a)
    assert "s_cls" in env_a0
    ckpt_a.circuits.append(
        peel.PeeledCircuit(
            name="ema_small", kind="vec", expr=["ema", 0.5, ["one-hot", "s_cls"]], def_head="define",
            units=[], bridges=[], bank_dof=4, expr_dof=1, round_added=1, source="mechanistic",
        )
    )
    env_a1 = ckpt_a._get_cached_env(x_a)
    assert "ema_small" in env_a1 and env_a1["ema_small"].data.shape == (2, 4, 4)

    # Case B: vocab=8 (<= 64) but out=128 (> 64) -> omitted-C `(one-hot in)` has width 128, MUST be skipped!
    lst_large_out = _make_listing(vocab_sz=8, out_sz=128)
    x_b = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int64)
    prog_b = shrdlu.Program(
        arch="hybrid", n=4, vocab=8, out=128, readout="all",
        body=[
            ["define", "s_ok", ["=", "in", 1]],
            ["define", "ema_big", ["ema", 0.5, ["one-hot", "in"]]],
            0,
        ],
    )
    p_bind_b = bridges_mod._build_bindings_program(prog_b, 4, vocab_size=8)
    defined_b = {f[1] for f in p_bind_b.body[:-1] if isinstance(f, list) and len(f) == 3 and f[0] == "define"}
    assert "s_ok" in defined_b and "ema_big" not in defined_b
    ev_b = bridges_mod._eval_bindings_env(prog_b, x_b, vocab_size=8)
    assert "s_ok" in ev_b.env and "ema_big" not in ev_b.env

    ckpt_b = peel.DecompileCheckpoint(lst_large_out)
    ckpt_b.circuits.append(
        peel.PeeledCircuit(
            name="s_ok", kind="bool", expr=["=", "in", 1], def_head="define",
            units=[], bridges=[], bank_dof=4, expr_dof=1, round_added=1, source="mechanistic",
        )
    )
    _ = ckpt_b._get_cached_env(x_b)
    ckpt_b.circuits.append(
        peel.PeeledCircuit(
            name="ema_big", kind="vec", expr=["ema", 0.5, ["one-hot", "in"]], def_head="define",
            units=[], bridges=[], bank_dof=4, expr_dof=1, round_added=1, source="mechanistic",
        )
    )
    env_b1 = ckpt_b._get_cached_env(x_b)
    assert "s_ok" in env_b1 and "ema_big" not in env_b1


def test_wave10b_p1_3_env_cache_invalidation_and_expr_mutation_safety():
    """[Wave 10B P1-3] `invalidate_remainder_units(invalidate_cache=True)` clears `_env_cache`,
    and `_env_cache` keys on `(name, expr_key)` so mutating a circuit's `expr` under the same
    `name` (replacement or in-place mutation) never returns a stale cached `StreamVal`."""
    lst = compile_program("(hybrid (n 4) (in 4) (out 4) (readout all) (prev in 1 0))")
    ckpt = peel.DecompileCheckpoint(lst)
    x = torch.tensor([[0, 1, 2, 3], [1, 1, 2, 0]], dtype=torch.int64)
    c0 = peel.PeeledCircuit(
        name="tok_pred", kind="bool", expr=["=", "in", 1], def_head="define",
        units=[], bridges=[], bank_dof=4, expr_dof=1, round_added=1, source="mechanistic",
    )
    ckpt.circuits.append(c0)

    env1 = ckpt._get_cached_env(x)
    assert len(ckpt._env_cache) == 1
    assert torch.equal(env1["tok_pred"].data.bool(), x == 1)

    # 1. `invalidate_remainder_units(invalidate_cache=True)` MUST clear `_env_cache`
    ckpt.invalidate_remainder_units(invalidate_cache=True)
    assert len(ckpt._env_cache) == 0

    # 2. Re-populate cache, then mutate `c0.expr` in-place under the exact same `name`!
    env2 = ckpt._get_cached_env(x)
    assert torch.equal(env2["tok_pred"].data.bool(), x == 1)
    c0.expr[2] = 2  # in-place mutation: `(= in 1)` -> `(= in 2)` with identical `id(c0.expr)` and `c0.name`!
    env3 = ckpt._get_cached_env(x)
    assert torch.equal(env3["tok_pred"].data.bool(), x == 2)

    # 3. Replacing `c0.expr` under the same `name` also recomputes rather than reusing stale cache
    c0.expr = ["=", "in", 3]
    env4 = ckpt._get_cached_env(x)
    assert torch.equal(env4["tok_pred"].data.bool(), x == 3)

    # 4. Same `(name, expr)` still hits `_env_cache` directly (object identity preserved)
    env5 = ckpt._get_cached_env(x)
    assert env5 is env4


def test_wave10b_p1_4_router_commit_invalidates_ev_val_env(monkeypatch):
    """[Wave 10B P1-4] Committing a router circuit in `peel_step` invalidates `cache.ev_val_env`
    and resets `cache.ev_val_n_circuits = -1` instead of bumping `ev_val_n_circuits` over an env
    dict missing the new router circuit."""
    from tga_algzoo.decompile.peel import commit as commit_mod
    from tga_algzoo.decompile.peel import step as step_mod
    from tga_algzoo.models.arch import ModelConfig, build_model

    cfg_m = ModelConfig(task="hist", seq_len=4, arch="hybrid", d_model=8, n_heads=2, mlp_dim=4, n_blocks=2, layers_per_block=2)
    model = build_model(cfg_m, seed=104).eval()
    lst = asm.disassemble(model, np.eye(cfg_m.d_model))
    ckpt = peel.DecompileCheckpoint(lst)
    x = torch.randint(0, lst.vocab, (8, lst.n), generator=torch.Generator().manual_seed(104))
    cache = commit_mod._PeelCache()
    # Pre-seed `cache.ev_val_env` at `len(ckpt.circuits) == 0` so the old bug would bump `ev_val_n_circuits` to 1
    cache.ev_val_env = {"in": shrdlu.StreamVal(x[4:], "int", domain=lst.vocab)}
    cache.ev_val_n_circuits = 0

    fake_prog = shrdlu.Program(
        arch="hybrid", n=lst.n, vocab=lst.vocab, out=lst.out, readout=lst.readout,
        body=[["define", "rt_gate", ["=", "in", 1]], ["?", "real"]],
    )
    fake_dres = step_mod.dec_mod.DecompileResult(
        program=fake_prog,
        text="",
        provenance=[{
            "name": "rt_gate",
            "kind": "router",
            "units": ["L0 attn_router"],
            "metrics": {"r2_va": 0.9},
            "bank_dof": 2,
        }],
        rep_graph={},
        stats={},
        hole_fraction=1.0,
        eval_agree=None,
    )
    monkeypatch.setattr(step_mod.dec_mod, "decompile", lambda *a, **kw: fake_dres)

    peel.peel_step(
        ckpt, x,
        cfg=peel.PeelConfig(use_mechanistic=True, use_search=False, simplify_first=False, recalibrate_site_bridges=False),
        _cache=cache,
    )
    assert any(c.name == "rt_gate" for c in ckpt.circuits)
    # `cache.ev_val_env` must NOT be stale with `ev_val_n_circuits == len(ckpt.circuits)` missing `rt_gate`!
    assert (cache.ev_val_env is None and cache.ev_val_n_circuits == -1) or ("rt_gate" in cache.ev_val_env)
    # And evaluating fresh env on `x[4:]` contains `rt_gate`
    fresh_env = ckpt._get_cached_env(x[4:])
    assert "rt_gate" in fresh_env and torch.equal(fresh_env["rt_gate"].data.bool(), x[4:] == 1)


def test_wave10b_perf_env_only_calls_inj_dev_canonical_and_iter_score_terms(monkeypatch):
    """[Wave 10B P1-1 Perf + P2-2 Perf]
    1. Env-only callers (`bounded_circuit_search`, etc.) use `_get_cached_env` directly with 0 `_base_inject_cache` inserts.
    2. `_build_cand_extra_inject_and_post` uses canonical `keep_on_dev = (device.type in ('cuda','mps') and B*T <= 8192)`
       for `inj_dev` instead of hardcoding `inj_dev=device`.
    3. `_extract_v4_score_terms` is iterative (no `RecursionError` on depth-2500 left-nested binary `+` chains)
       and preserves exact left-to-right term order."""
    from tga_algzoo.decompile.peel import bridges as bridges_mod
    from tga_algzoo.decompile.peel import commit as commit_mod
    from tga_algzoo.decompile.peel import search as search_mod

    # 1. `_extract_v4_score_terms` on deep left-nested binary `+` chain (depth 2500) + `->` wrapper
    K = 2500
    terms_expected = [["vote", ["=", "in", i], ["vec", i % 4], 1.0] for i in range(K)]
    deep_sum = terms_expected[0]
    for t in terms_expected[1:]:
        deep_sum = ["+", deep_sum, t]
    got_terms = bridges_mod._extract_v4_score_terms(deep_sum)
    assert got_terms == terms_expected

    arrow_form = ["->", ["?", ["vec", 4]], ["+", deep_sum], ["+", ["vote", ["=", "in", 9999], ["vec", 0], 0.5]]]
    got_arrow = bridges_mod._extract_v4_score_terms(arrow_form)
    assert got_arrow == [*terms_expected, ["vote", ["=", "in", 9999], ["vec", 0], 0.5]]

    # 2. `bounded_circuit_search` with `base_ev=None` calls `_get_cached_env` without polluting `_base_inject_cache`
    from tga_algzoo.models.arch import ModelConfig, build_model

    model_s = build_model(ModelConfig(task="hist", seq_len=4, arch="btga", d_model=8, n_heads=2, mlp_dim=4, n_layers=1), seed=105).eval()
    lst = asm.disassemble(model_s, np.eye(8))
    ckpt = peel.DecompileCheckpoint(lst)
    ckpt.circuits.append(
        peel.PeeledCircuit(
            name="p0", kind="bool", expr=["=", "in", 1], def_head="define",
            units=[], bridges=[
                peel.SiteBridge(
                    layer=0, sublayer="mlp", feat_kind="scalar", domain=2,
                    W=np.zeros((1, lst.d), dtype=np.float32), b=np.zeros(lst.d, dtype=np.float32),
                )
            ],
            bank_dof=4, expr_dof=1, round_added=1, source="mechanistic",
        )
    )
    x = torch.randint(0, 4, (4, 4), generator=torch.Generator().manual_seed(105))
    hyb_r = ckpt.run_hybrid(x, logits_only=False)
    ckpt._base_inject_cache.clear()
    called_inject = {"n": 0}
    orig_get_env_inj = ckpt._get_cached_env_and_inject

    def _spy_env_inj(*a, **kw):
        called_inject["n"] += 1
        return orig_get_env_inj(*a, **kw)

    monkeypatch.setattr(ckpt, "_get_cached_env_and_inject", _spy_env_inj)
    hs = search_mod.Hotspot(
        layer=0, sublayer="mlp", units=["L0 MLP 0"], relp_score=1.0, parents=["p0"], bank_dof=8,
    )
    # Short-circuit after `_enumerate_bounded_candidates` so we strictly test the env fetch path
    monkeypatch.setattr(search_mod, "_enumerate_bounded_candidates", lambda *a, **kw: [])
    search_mod.bounded_circuit_search(ckpt, hs, x, hyb_run=hyb_r, base_ev=None)
    assert called_inject["n"] == 0
    assert len(ckpt._base_inject_cache) == 0

    # 3. `_build_cand_extra_inject_and_post` passes `inj_dev=cpu` when `B*T > 8192` even if `device.type == 'cuda'`
    class _FakeCudaDevice:
        type = "cuda"

    seen_inj_devs = []
    monkeypatch.setattr(
        ckpt,
        "_get_cached_env_and_inject",
        lambda *a, **kw: (seen_inj_devs.append(kw.get("inj_dev")), ({}, {}))[1],
    )
    monkeypatch.setattr(
        ckpt,
        "_eval_site_r_refine_injects",
        lambda *a, **kw: (seen_inj_devs.append(kw.get("inj_dev")), {})[1],
    )
    cand_rr = peel.PeeledCircuit(
        name="rr_site", kind="r-refine", expr=["vote", ["=", "top", 0], ["vec", 0], 1.0],
        def_head="define", units=[], bridges=[
            peel.SiteBridge(
                layer=0, sublayer="mlp", feat_kind="scalar", domain=2,
                W=np.zeros((1, lst.d), dtype=np.float32), b=np.zeros(lst.d, dtype=np.float32),
            )
        ],
        bank_dof=4, expr_dof=1, round_added=1, source="mechanistic", draft_trig=[0],
    )
    x_big = torch.zeros((32, 257), dtype=torch.int64)  # 32 * 257 = 8224 > 8192
    commit_mod._build_cand_extra_inject_and_post(
        ckpt, cand_rr, x_big, peel.PeelConfig(),
        cand_feats_val=None, sv_val_in=None, pred_mask_val=None,
        ev_val_env=None, prepared_rem=None, base_val_segments=None,
        max_resume_layer=None, encode_token=None,
        device=_FakeCudaDevice(),  # type: ignore[arg-type]
        dtype=torch.float32,
    )
    assert len(seen_inj_devs) == 2
    assert all(d == torch.device("cpu") for d in seen_inj_devs), f"expected cpu inj_dev for B*T>8192, got {seen_inj_devs}"


def test_wave11b_multi_site_r_refine_commit_no_double_count_and_solo_batch():
    """Wave 11B Fix #1 (P1-1 Track 2):
    1. `_build_cand_extra_inject_and_post` passes `ablate` for `cand.units` and includes committed
       site-`r-refine` bridges strictly earlier than `max_cand_idx` (e.g. `(0, "attn")` when `cand`
       spans `(0, "attn")` and `(0, "mlp")`), so commit-time evaluation matches post-commit `run_hybrid`
       with zero double-counting.
    2. `_commit_circuits_batched` commits multi-site `r-refine` candidates solo so two multi-site
       candidates never evaluate later sites on stale residuals in parallel."""
    from tga_algzoo.decompile.peel.commit import (
        _CommitBatchState,
        _PeelCache,
        _Tier1Candidate,
        _build_cand_extra_inject_and_post,
        _commit_circuits_batched,
    )
    from tga_algzoo.decompile.peel.prune import _zero_ablate_map, _zero_units_inplace

    d, V, n = 8, 6, 4
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 2.0

    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    # L0 OV 0.0 writes strongly along dim 2 whenever dim 0 is active (pushing top-1 from 0 -> 2 if NOT ablated!)
    ly0.ov[0, 0, 0, 0] = 3.0
    ly0.ov[0, 0, 1, 0] = 3.0
    ly0.ov[0, 0, 2, 2] = 6.0
    # L0 OV 0.1 writes modestly along dim 3 (used by cand_b, without overpowering dim 4 on token 0)
    ly0.ov[0, 1, 0, 1] = 3.0
    ly0.ov[0, 1, 1, 1] = 1.0
    ly0.ov[0, 1, 2, 3] = 0.5
    # L0 MLP 0 & 1 write along dim 6 & 7
    ly0.mlp[0, 0, 4] = 2.0
    ly0.mlp[0, 1, 4] = 2.0
    ly0.mlp[0, 2, 6] = 1.5
    ly0.mlp[1, 0, 5] = 2.0
    ly0.mlp[1, 1, 5] = 2.0
    ly0.mlp[1, 2, 7] = 1.5

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly0], reads=reads,
    )
    x_val = torch.tensor([[0, 1, 2, 3], [0, 0, 1, 4], [1, 0, 3, 5], [0, 2, 0, 1]], dtype=torch.long)
    ckpt = peel.DecompileCheckpoint(lst)
    pcfg = peel.PeelConfig(max_cum_kl=100.0, max_step_kl_inc=100.0, max_cum_tail_kl=100.0, tier1_beat_mean_ablate=False)

    # Pre-commit a site-level `r-refine` circuit at `(0, "attn")` that pushes dim 4 (+4.0) when top == 0.
    W_prev = np.zeros((1, d), dtype=np.float32)
    W_prev[0, 4] = 4.0
    c_prev = peel.PeeledCircuit(
        name="rr-prev-attn", kind="r-refine",
        expr=["vote", ["=", "top", 0], ["vec", 4], 1.0],
        def_head="define", units=[],
        bridges=[peel.SiteBridge(layer=0, sublayer="attn", feat_kind="scalar", domain=2, W=W_prev, b=np.zeros(d, dtype=np.float32))],
        bank_dof=8, expr_dof=2, round_added=0, source="mechanistic",
        draft_trig=[0],
    )
    ckpt.commit_circuit(c_prev)

    # Multi-site candidate spanning `(0, "attn")` + `(0, "mlp")` and ablating `L0 OV 0.0` + `L0 MLP 0`.
    # At `(0, "attn")`, cand injects +2.0 on dim 4 (NOT dim 2, unlike live `L0 OV 0.0` which writes +6.0 on dim 2!).
    # So ONLY when `L0 OV 0.0` is ablated AND `c_prev` is included does top-1 at `(0, "mlp")` become token 4 (instead of 2)!
    W_a = np.zeros((1, d), dtype=np.float32)
    W_a[0, 4] = 2.0
    W_m = np.zeros((1, d), dtype=np.float32)
    W_m[0, 5] = 3.0
    cand = peel.PeeledCircuit(
        name="rr-multi-0", kind="r-refine",
        expr=["vote", ["=", "top", 0], ["vec", 5], 1.0],
        def_head="define", units=["L0 OV 0.0", "L0 MLP 0"],
        bridges=[
            peel.SiteBridge(layer=0, sublayer="attn", feat_kind="scalar", domain=2, W=W_a, b=np.zeros(d, dtype=np.float32)),
            peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=W_m, b=np.zeros(d, dtype=np.float32)),
        ],
        bank_dof=16, expr_dof=2, round_added=1, source="mechanistic",
        draft_trig=[0, 4],
    )

    extra_inj, extra_post, _ = _build_cand_extra_inject_and_post(
        ckpt, cand, x_val, pcfg,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    assert (0, "attn") in extra_inj and (0, "mlp") in extra_inj
    # Verify that `(0, "mlp")` fired on token 0 positions (where top became 4 ONLY after ablating L0 OV 0.0 + adding c_prev)!
    tok0_mask = (x_val == 0)
    assert float(extra_inj[(0, "mlp")][tok0_mask, 5].min().item()) > 2.5

    ab_zero = _zero_ablate_map(ckpt.remainder, cand.units, int(x_val.shape[1]), torch.device("cpu"), torch.float32)
    pre_commit_logits = ckpt.run_hybrid(
        x_val, device="cpu", dtype=torch.float32, logits_only=True,
        ablate=ab_zero, extra_inject=extra_inj, extra_post_draft=extra_post or None,
    ).logits

    ckpt.commit_circuit(cand)
    _zero_units_inplace(ckpt.remainder, cand.units)
    ckpt.invalidate_remainder_units()
    ckpt._base_inject_cache.clear()
    ckpt._site_rr_inject_cache.clear()
    post_commit_logits = ckpt.run_hybrid(x_val, device="cpu", dtype=torch.float32, logits_only=True).logits
    assert torch.allclose(pre_commit_logits, post_commit_logits, atol=1e-5), (
        f"Commit-time multi-site r-refine drifted from post-commit run_hybrid: "
        f"max diff={(pre_commit_logits - post_commit_logits).abs().max().item()}"
    )

    # Now verify `_commit_circuits_batched` commits two multi-site `r-refine` candidates solo (sequentially)
    ckpt2 = peel.DecompileCheckpoint(lst)
    orig_logits = interp.interpret(lst, x_val, device="cpu", dtype=torch.float32, logits_only=True).logits
    orig_lse = torch.logsumexp(orig_logits.float(), dim=-1)
    W_a2 = np.zeros((1, d), dtype=np.float32)
    W_a2[0, 5] = 3.0
    W_m2 = np.zeros((1, d), dtype=np.float32)
    W_m2[0, 3] = 2.0
    cand_b = peel.PeeledCircuit(
        name="rr-multi-1", kind="r-refine",
        expr=["vote", ["=", "top", 1], ["vec", 5], 1.0],
        def_head="define", units=["L0 OV 0.1", "L0 MLP 1"],
        bridges=[
            peel.SiteBridge(layer=0, sublayer="attn", feat_kind="scalar", domain=2, W=W_a2, b=np.zeros(d, dtype=np.float32)),
            peel.SiteBridge(layer=0, sublayer="mlp", feat_kind="scalar", domain=2, W=W_m2, b=np.zeros(d, dtype=np.float32)),
        ],
        bank_dof=16, expr_dof=2, round_added=1, source="mechanistic",
        draft_trig=[1, 4, 5],
    )
    st_b = _CommitBatchState(
        cur_kl=0.0,
        last_commit_fid=(0.0, 0.0, None),
        hyb_logits_val_cur=orig_logits,
        hyb_hidden_val_cur=None,
        hyb_lse_val_cur=orig_lse,
        hyb_ent_val_cur=None,
        hyb_expw_val_cur=None,
        hyb_ref_stale=False,
        band_dirty_layer=None,
        used_nms=set(),
        committed=[],
        cur_tail_kl=0.0,
    )
    tc_a = _Tier1Candidate(
        cand=cand, nm_orig="rr-multi-0", feats_all=np.zeros((4, n, 1)),
        feats_val=None, mean_inj=None, active_mask_val=None, r2_va=0.99, deps=set(),
        is_site_r_refine=True,
    )
    tc_b = _Tier1Candidate(
        cand=cand_b, nm_orig="rr-multi-1", feats_all=np.zeros((4, n, 1)),
        feats_val=None, mean_inj=None, active_mask_val=None, r2_va=0.99, deps=set(),
        is_site_r_refine=True,
    )
    prep_rem = interp.prepare_listing(ckpt2.remainder, device="cpu", dtype=torch.float32, logits_only=False)
    _commit_circuits_batched(
        ckpt2, [tc_a, tc_b], st_b, x_val, orig_logits, pcfg,
        use_guard=False, use_hidden_kl=False, pos_mask_val=None,
        prepared_rem=prep_rem, orig_lse_val=orig_lse,
        orig_ent_val=None, orig_expw_val=None, base_val_segments=None,
        ensure_ev_val_env=lambda: {}, cache=_PeelCache(), encode_token=None,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    assert st_b.committed == ["rr-multi-0", "rr-multi-1"]
    ckpt2._base_inject_cache.clear()
    ckpt2._site_rr_inject_cache.clear()
    fresh_b = ckpt2.run_hybrid(x_val, device="cpu", dtype=torch.float32, logits_only=True).logits
    assert torch.allclose(st_b.hyb_logits_val_cur, fresh_b, atol=1e-5)


def test_wave11b_prune_dead_remainder_preserves_site_rr_block_attnres_routers():
    """Wave 11B Fix #2 (P1-2 Track 2): `prune_dead_remainder(..., keep_router_sites=...)` preserves
    Block AttnRes routers at sites read by committed site-`r-refine` bridges while still zeroing
    truly dead routers at other sites, and `loop._site_rr_router_sites` collects those sites."""
    from tga_algzoo.decompile.peel.loop import _site_rr_router_sites

    d, V, n = 8, 6, 4
    rng = np.random.default_rng(1102)
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32) * 2.0

    def _mk_br_layer(l_idx: int) -> asm.Layer:
        n_banks_attn = 1 + l_idx
        n_banks_mlp = 2 + l_idx
        return asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
            attn_router=(
                rng.normal(scale=2.0, size=(d,)).astype(np.float32),
                np.linspace(-2.0, 2.0, n_banks_attn, dtype=np.float32),
            ),
            mlp_router=(
                rng.normal(scale=2.0, size=(d,)).astype(np.float32),
                np.linspace(-3.0, 3.0, n_banks_mlp, dtype=np.float32),
            ),
        )

    ly0 = _mk_br_layer(0)
    ly1 = _mk_br_layer(1)
    # Give L0 attn a non-zero pre-draft injection bank so bank 0 vs bank 1 differ at L1 mlp!
    ly1.mlp_router = (
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([-5.0, 5.0, -5.0], dtype=np.float32),
    )
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly0, ly1], reads=reads,
        routing_block_size=1,
        readout_router=(np.zeros(d, dtype=np.float32), np.array([0.0, 0.0, 1.0], dtype=np.float32)),
    )
    ckpt = peel.DecompileCheckpoint(lst)
    # Pre-draft circuit writes at `(0, "attn")` so bank 1 holds token 4, distinct from bank 0 (input token)!
    W_pre = np.zeros((1, d), dtype=np.float32)
    W_pre[0, 4] = 5.0
    ckpt.commit_circuit(
        peel.PeeledCircuit(
            name="pre-b1", kind="bool", expr=["=", "in", 0], def_head="define",
            units=[],
            bridges=[peel.SiteBridge(layer=0, sublayer="attn", feat_kind="scalar", domain=2, W=W_pre, b=np.zeros(d, dtype=np.float32))],
            bank_dof=4, expr_dof=1, round_added=0, source="mechanistic",
        )
    )
    # Committed site-`r-refine` bridge at `(1, "mlp")` reads `ly1.mlp_router` (which selects bank 1 -> top == 4!)
    W_rr = np.zeros((1, d), dtype=np.float32)
    W_rr[0, 5] = 4.0
    ckpt.commit_circuit(
        peel.PeeledCircuit(
            name="rr-L1-mlp", kind="r-refine",
            expr=["vote", ["=", "top", 4], ["vec", 5], 1.0],
            def_head="define", units=[],
            bridges=[peel.SiteBridge(layer=1, sublayer="mlp", feat_kind="scalar", domain=2, W=W_rr, b=np.zeros(d, dtype=np.float32))],
            bank_dof=8, expr_dof=2, round_added=1, source="mechanistic",
            draft_trig=[4],
        )
    )

    x = torch.tensor([[0, 1, 2, 3], [0, 0, 1, 2]], dtype=torch.long)
    logits_before = ckpt.run_hybrid(x, device="cpu", dtype=torch.float32, logits_only=True).logits

    keep_sites = _site_rr_router_sites(ckpt)
    assert keep_sites == {(1, "mlp")}
    touched: set[int] = set()
    info = peel.prune_dead_remainder(ckpt.remainder, touched_out=touched, keep_router_sites=keep_sites)
    # L0 attn/mlp routers and L1 attn router are dead & pruned (3); L1 mlp router is preserved!
    assert info["dead_routers"] == 3
    assert np.allclose(ckpt.remainder.layers[0].attn_router[1], 0.0)
    assert np.allclose(ckpt.remainder.layers[1].attn_router[1], 0.0)
    assert np.allclose(ckpt.remainder.layers[1].mlp_router[1], np.array([-5.0, 5.0, -5.0], dtype=np.float32))

    ckpt._site_rr_inject_cache.clear()
    logits_after = ckpt.run_hybrid(x, device="cpu", dtype=torch.float32, logits_only=True).logits
    assert torch.allclose(logits_before, logits_after, atol=1e-6), (
        f"Pruned router drifted site-r-refine logits: max diff={(logits_before - logits_after).abs().max().item()}"
    )

    # Confirm that pruning WITHOUT `keep_router_sites` WOULD zero L1 mlp_router and drift logits!
    rem_unsafe = ckpt.remainder.copy()
    info_unsafe = peel.prune_dead_remainder(rem_unsafe)
    assert info_unsafe["dead_routers"] == 1
    assert np.allclose(rem_unsafe.layers[1].mlp_router[1], 0.0)


def test_wave11b_interp_use_br_dead_block_opener_broadcast_inject():
    """Wave 11B Fix #3 (P1-3 Track 2): `interp.interpret` with `use_br=True` and a dead block-opening
    layer receiving a broadcast `[1, 1, d]` `inject_resid` expands it to `(B, Tq, d)` before assigning
    to `attn_write_br` / `cell_partial` / `mlp_write_br`."""
    d, V, n, B = 8, 6, 4, 3
    rng = np.random.default_rng(1103)

    def _mk_dead_br_layer(l_idx: int) -> asm.Layer:
        return asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
            attn_router=(rng.normal(scale=0.3, size=(d,)).astype(np.float32), np.zeros(1 + l_idx, dtype=np.float32)),
            mlp_router=(rng.normal(scale=0.3, size=(d,)).astype(np.float32), np.zeros(2 + l_idx, dtype=np.float32)),
        )

    for readout in ("all", "last"):
        lst = asm.Listing(
            arch="btga", n=n, readout=readout, causal=True, pos_embed=False,
            heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
            embed=rng.normal(scale=0.5, size=(V, d)).astype(np.float32),
            pos=np.zeros((n, d), dtype=np.float32),
            layers=[_mk_dead_br_layer(0), _mk_dead_br_layer(1)],
            reads=rng.normal(scale=0.5, size=(V, d)).astype(np.float32),
            routing_block_size=1,
            readout_router=(rng.normal(scale=0.3, size=(d,)).astype(np.float32), np.zeros(3, dtype=np.float32)),
        )
        x = torch.randint(0, V, (B, n), generator=torch.Generator().manual_seed(1103))
        inj_a0 = torch.randn(1, 1, d, generator=torch.Generator().manual_seed(11))
        inj_m0 = torch.randn(1, 1, d, generator=torch.Generator().manual_seed(12))
        inj_a1 = torch.randn(1, 1, d, generator=torch.Generator().manual_seed(13))
        inj_m1 = torch.randn(1, 1, d, generator=torch.Generator().manual_seed(14))
        inj_bcast = {(0, "attn"): inj_a0, (0, "mlp"): inj_m0, (1, "attn"): inj_a1, (1, "mlp"): inj_m1}
        Tq1 = 1 if readout == "last" else n
        inj_full = {
            (0, "attn"): inj_a0.expand(B, n, d).clone(),
            (0, "mlp"): inj_m0.expand(B, n, d).clone(),
            (1, "attn"): inj_a1.expand(B, Tq1, d).clone(),
            (1, "mlp"): inj_m1.expand(B, Tq1, d).clone(),
        }
        for logits_only in (True, False):
            prep = interp.prepare_listing(lst, device="cpu", dtype=torch.float32, logits_only=logits_only)
            out_bcast = interp.interpret(
                lst, x, prepared=prep, logits_only=logits_only, inject_resid=inj_bcast,
            ).logits
            out_full = interp.interpret(
                lst, x, prepared=prep, logits_only=logits_only, inject_resid=inj_full,
            ).logits
            assert torch.allclose(out_bcast, out_full, atol=1e-6), (
                f"Broadcast inject mismatch (readout={readout}, logits_only={logits_only}): "
                f"max diff={(out_bcast - out_full).abs().max().item()}"
            )


def test_wave11b_post_draft_vocab_gemm_amortized_for_small_perturbation(monkeypatch):
    """Wave 11B Fix #4 (P1-2 Perf): In `peel_step`, final-layer `r-refine`/`r-confidence` draft vocab
    GEMMs reuse cached baseline `(base_dt1, base_dmar, base_dent)` (computed ONCE) when
    `||delta_r_out||_F / max(||r_out||_F, 1e-6) < 0.05`, and run exact leave-bank-out GEMM when `>= 0.05`."""
    from tga_algzoo import decompile as dec_mod
    from tga_algzoo.decompile.peel import step as step_mod

    d, V, n = 8, 6, 6
    # Large embedding norm (~10.0) so small MLP writes (< 0.05 relative perturbation) reuse cached baseline!
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 10.0
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 2.0
    reads[1, 0] = 1.7  # small margin on token 0

    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((1, 2, d), dtype=np.float32),
        k=np.zeros((1, 2, d), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None],
        ov=np.zeros((1, 2, 3, d), dtype=np.float32),
        mlp=np.zeros((4, 3, d), dtype=np.float32),
        gamma=np.ones((1, 2), dtype=np.float32),
    )
    # 3 small-perturbation MLP units (`||delta_r_out|| / ||r_out|| << 0.05`)
    for m in range(3):
        ly0.mlp[m, 0, m] = 1.0
        ly0.mlp[m, 1, m] = 1.0
        ly0.mlp[m, 2, 6] = 0.05
    # 1 large-perturbation MLP unit (`||delta_r_out|| / ||r_out|| >= 0.05`)
    ly0.mlp[3, 0, 3] = 2.0
    ly0.mlp[3, 1, 3] = 2.0
    ly0.mlp[3, 2, 7] = 2.0

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=4, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly0], reads=reads,
    )
    x = torch.randint(0, V, (16, n), generator=torch.Generator().manual_seed(1104))

    import sys
    orig_stats = step_mod._draft_stats_from_hidden
    orig_t1m = step_mod._draft_top1_and_margin_from_hidden
    orig_t1 = step_mod._draft_top1_from_hidden

    def _run_with_prov(prov_list):
        ckpt = peel.DecompileCheckpoint(lst)
        counts = {"stats": 0, "top1_mar": 0, "top1": 0}

        def _spy_stats(*a, **kw):
            if sys._getframe(1).f_code.co_name == "_compute_post_draft_delta_and_top1":
                counts["stats"] += 1
            return orig_stats(*a, **kw)

        def _spy_t1m(*a, **kw):
            if sys._getframe(1).f_code.co_name == "_compute_post_draft_delta_and_top1":
                counts["top1_mar"] += 1
            return orig_t1m(*a, **kw)

        def _spy_t1(*a, **kw):
            if sys._getframe(1).f_code.co_name == "_compute_post_draft_delta_and_top1":
                counts["top1"] += 1
            return orig_t1(*a, **kw)

        monkeypatch.setattr(step_mod, "_draft_stats_from_hidden", _spy_stats)
        monkeypatch.setattr(step_mod, "_draft_top1_and_margin_from_hidden", _spy_t1m)
        monkeypatch.setattr(step_mod, "_draft_top1_from_hidden", _spy_t1)
        fake_prog = dec_mod._make_program(lst, n, [dec_mod._hole_expr(["in"], ["vec", "out"])])
        fake_dres = dec_mod.DecompileResult(
            program=fake_prog, text="",
            provenance=prov_list,
            rep_graph={}, hole_fraction=1.0, eval_agree=None, stats={},
        )
        monkeypatch.setattr(dec_mod, "decompile", lambda *a, **kw: fake_dres)
        pcfg = peel.PeelConfig(
            simplify_first=False, use_mechanistic=True, use_search=False,
            min_explained=0.1, max_cum_kl=10.0, max_cum_tail_kl=10.0,
            tier1_beat_mean_ablate=False,
            device="cpu", dtype=torch.float32,
        )
        peel.peel_step(ckpt, x, cfg=pcfg, device="cpu", dtype=torch.float32)
        return counts

    small_prov = [
        {
            "name": "rr_small_0", "kind": "r-refine", "units": ["L0 MLP 0"],
            "expr": ["vote", ["=", "top", 0], ["vec", 6], 1.0],
            "score_expr": ["vote", ["=", "top", 0], ["vec", 6], 1.0],
            "metrics": {"draft_trig": [0]},
            "bank_dof": 16, "expr_dof": 3,
        },
        {
            "name": "rr_small_1", "kind": "r-confidence", "units": ["L0 MLP 1"],
            "expr": ["*", "draft", ["if", ["<", "draft-margin", 1.0], 1.0, 0.0]],
            "score_expr": ["*", "draft", ["if", ["<", "draft-margin", 1.0], 1.0, 0.0]],
            "metrics": {"margin_op": "<", "margin_tau": 1.0},
            "bank_dof": 16, "expr_dof": 4,
        },
        {
            "name": "rr_small_2", "kind": "r-confidence", "units": ["L0 MLP 2"],
            "expr": ["*", "draft", ["if", [">", "draft-entropy", 0.1], 1.0, 0.0]],
            "score_expr": ["*", "draft", ["if", [">", "draft-entropy", 0.1], 1.0, 0.0]],
            "metrics": {"margin_op": ">", "margin_tau": 0.1, "stat_kind": "entropy"},
            "bank_dof": 16, "expr_dof": 4,
        },
    ]
    c_small = _run_with_prov(small_prov)
    # All 3 small-perturbation candidates (`r-refine` + `margin` + `entropy`) share ONE amortized baseline GEMM!
    assert c_small == {"stats": 1, "top1_mar": 0, "top1": 0}, f"Expected 1 amortized baseline vocab GEMM, got {c_small}"

    # Adding the large-perturbation unit (`L0 MLP 3`, rel_pert >= 0.05) triggers exact leave-bank-out GEMM!
    large_prov = {
        "name": "rr_large_3", "kind": "r-refine", "units": ["L0 MLP 3"],
        "expr": ["vote", ["=", "top", 3], ["vec", 7], 1.0],
        "score_expr": ["vote", ["=", "top", 3], ["vec", 7], 1.0],
        "metrics": {"draft_trig": [3]},
        "bank_dof": 16, "expr_dof": 3,
    }
    c_mixed = _run_with_prov([*small_prov, large_prov])
    assert c_mixed == {"stats": 1, "top1_mar": 0, "top1": 1}, f"Expected exact leave-bank-out GEMM for large unit, got {c_mixed}"


def test_eval_cum_and_split_kl_hidden_probe_lse_shape():
    """`_compute_cand_lse_hidden` must preserve `alt_hidden.shape[:-1]` so Phase B probe/guard
    `[:n_p]` / `[n_p:]` slicing in `_eval_cum_and_split_kl` works on `[B, T, d]` hidden states."""
    from tga_algzoo.decompile.peel import bridges as bridges_mod, commit as commit_mod

    d, V, B, T = 8, 64, 12, 6
    rng = np.random.default_rng(77001)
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
        embed=rng.normal(scale=0.3, size=(V, d)).astype(np.float32),
        pos=np.zeros((T, d), dtype=np.float32),
        layers=[ly],
        reads=rng.normal(scale=0.3, size=(V, d)).astype(np.float32),
    )
    ckpt = peel.DecompileCheckpoint(lst)
    prep = interp.prepare_listing(lst, torch.device("cpu"), torch.float32, logits_only=False)
    h_ref = torch.as_tensor(rng.normal(scale=0.5, size=(B, T, d)).astype(np.float32))
    h_cand = h_ref + torch.as_tensor(rng.normal(scale=0.05, size=(B, T, d)).astype(np.float32))
    orig_ent, orig_expw = bridges_mod._precompute_hidden_ref_from_hidden(h_ref, prep.reads, lead_shape=(B, T))
    lse = bridges_mod._compute_cand_lse_hidden(h_cand, prep.reads)
    assert lse is not None and tuple(lse.shape) == (B, T)

    cum_ok, cum_kl, cum_tail, _, lse_ret, g_kl, g_tail, p_kl = commit_mod._eval_cum_and_split_kl(
        ckpt, h_cand, None, peel.PeelConfig(max_cum_kl=1.0, max_cum_tail_kl=5.0, probe_max_kl_inc=1.0),
        use_hidden_kl=True, pos_mask_val=None, prepared_rem=prep,
        orig_lse_val=None, orig_ent_val=orig_ent, orig_expw_val=orig_expw,
        k_b=1, cur_cum_kl=0.0, cur_cum_tail_kl=0.0,
        probe_base_kl=0.0, n_probe_val=4, cur_guard_kl=0.0, cur_guard_tail_kl=0.0, cur_probe_kl=0.0,
    )
    assert lse_ret is not None and tuple(lse_ret.shape) == (B, T)
    assert p_kl is not None and g_kl is not None and g_tail is not None
    # Verify exact match against direct logits KL on probe [:4] and guard [4:] slices!
    lg_ref = h_ref @ prep.reads.T
    lg_cand = h_cand @ prep.reads.T
    p_kl_ref, _ = bridges_mod._kl_tail(lg_ref[:4], lg_cand[:4], None)
    g_kl_ref, g_tail_ref = bridges_mod._kl_tail(lg_ref[4:], lg_cand[4:], None)
    assert abs(p_kl - p_kl_ref) < 1e-4
    assert abs(g_kl - g_kl_ref) < 1e-4
    assert abs(g_tail - g_tail_ref) < 1e-4


def test_peel_waterfill_band_and_probe_fair_share(monkeypatch):
    """Water-filling in `peel_loop` and `peel_with_probes` prevents early bands or the first probe
    domain from monopolizing the KL budget while preserving global RD/tail/step/probe caps and
    rolling unused headroom forward cleanly."""
    # 1. `_with_sub_budget` preserves global tail, step, probe, and per-unit RD caps!
    gcfg = peel.PeelConfig(max_cum_kl=1.0)
    rd_global = peel._effective_rd_cap_per_unit(gcfg, 10000)
    scfg = peel._with_sub_budget(gcfg, 0.25, 10000)
    assert abs(scfg.max_cum_kl - 0.25) < 1e-12
    assert abs(peel._effective_max_cum_tail_kl(scfg) - peel._effective_max_cum_tail_kl(gcfg)) < 1e-12
    assert abs(peel._effective_max_step_kl_inc(scfg) - peel._effective_max_step_kl_inc(gcfg)) < 1e-12
    assert abs(peel._effective_probe_max_kl_inc(scfg) - peel._effective_probe_max_kl_inc(gcfg)) < 1e-12
    assert abs(peel._effective_rd_cap_per_unit(scfg, 10000) - rd_global) < 1e-12

    # Build a 4-layer listing with 1 live MLP unit per layer (equal live weight across 4 bands)
    d, V, n = 8, 6, 6
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 1.5

    def _one_unit_layer() -> asm.Layer:
        ly = asm.Layer(
            mixer="btga",
            q=np.zeros((1, 2, d), dtype=np.float32),
            k=np.zeros((1, 2, d), dtype=np.float32),
            B=np.eye(2, dtype=np.float32)[None],
            ov=np.zeros((1, 2, 3, d), dtype=np.float32),
            mlp=np.zeros((2, 3, d), dtype=np.float32),
            gamma=np.ones((1, 2), dtype=np.float32),
        )
        ly.mlp[0, 0, 1] = 2.0
        ly.mlp[0, 1, 1] = 2.0
        ly.mlp[0, 2, 6] = 0.5
        return ly

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[_one_unit_layer() for _ in range(4)], reads=reads,
    )
    x = torch.randint(0, V, (16, n), generator=torch.Generator().manual_seed(77))

    # 2. `peel_loop` water-filling: greedy early bands are capped at 1.25 * w_b so L3 is never starved!
    band_caps_seen: list[tuple[tuple[int, int], float, float]] = []
    sim_kl = {"kl": 0.0}

    def _fake_peel_step_loop(ckpt, x_in, *, cfg, layer_range=None, **kw):
        rd_u = peel._effective_rd_cap_per_unit(cfg, ckpt.live_after_simplify_units)
        band_caps_seen.append((layer_range, float(cfg.max_cum_kl), float(rd_u)))
        # Simulate a greedy band spending right up to its band sub-cap
        sim_kl["kl"] = float(cfg.max_cum_kl)
        return {
            "committed": [f"c_{layer_range[0]}"],
            "cum_kl": sim_kl["kl"],
            "cum_tail_kl": sim_kl["kl"] * 2.0,
            "tier1_rejected_r2": 0,
            "tier1_rejected_budget": 0,
            "tier1_rejected_mean_ablate": 0,
            "elapsed_s": 0.01,
        }

    monkeypatch.setattr(peel, "peel_step", _fake_peel_step_loop)
    ckpt_l = peel.DecompileCheckpoint(lst)
    peel.peel_loop(
        ckpt_l, x, layers_per_band=1, max_outer_rounds=1,
        cfg=peel.PeelConfig(
            max_cum_kl=1.0, two_tier_schedule=False, simplify_first=False, use_search=False,
            device="cpu", dtype=torch.float32,
        ),
        device="cpu", dtype=torch.float32,
    )
    # All 4 bands ran! Band 0 capped at 1.25/4 = 0.3125, Band 3 got full remaining budget up to 1.0,
    # and every band kept the EXACT same global RD cap!
    assert len(band_caps_seen) == 4
    assert abs(band_caps_seen[0][1] - 0.3125) < 1e-6
    assert band_caps_seen[0][1] < band_caps_seen[1][1] < band_caps_seen[2][1] < band_caps_seen[3][1] == 1.0
    assert all(abs(c[2] - band_caps_seen[0][2]) < 1e-9 for c in band_caps_seen)

    # 3. `peel_with_probes` water-filling + cleanup rollover across 3 probe domains!
    probe_calls: list[tuple[int, float, float]] = []
    probe_kl_state = {"g_kl": 0.0}
    dom_order_seen: list[str] = []
    x_p1 = torch.randint(0, V, (8, n), generator=torch.Generator().manual_seed(101))
    x_p2 = torch.randint(0, V, (8, n), generator=torch.Generator().manual_seed(102))
    x_p3 = torch.randint(0, V, (8, n), generator=torch.Generator().manual_seed(103))
    id_to_dom = {id(x_p1): "code", id(x_p2): "math", id(x_p3): "syntax"}

    def _fake_peel_step_probe(ckpt, x_in, *, cfg, layer_range=None, probe_base_kl=0.0, **kw):
        dom_n = id_to_dom[id(x_in)]
        dom_order_seen.append(dom_n)
        rd_u = peel._effective_rd_cap_per_unit(cfg, ckpt.live_after_simplify_units)
        probe_calls.append((layer_range[0], float(cfg.max_cum_kl), float(rd_u)))
        if dom_n == "code":
            # Greedy first domain spends right up to its fair-share guard cap!
            probe_kl_state["g_kl"] = float(cfg.max_cum_kl)
            comm = [f"code_{len(probe_calls)}"]
        elif dom_n == "math":
            # Modest second domain spends only +0.05 guard KL
            probe_kl_state["g_kl"] = min(float(cfg.max_cum_kl), probe_kl_state["g_kl"] + 0.05)
            comm = ["math_1"]
        else:
            # Sparse third domain spends +0.01 guard KL (leaves plenty of leftover for cleanup!)
            probe_kl_state["g_kl"] = min(float(cfg.max_cum_kl), probe_kl_state["g_kl"] + 0.01)
            comm = ["syntax_1"]
        return {
            "committed": comm,
            "cum_kl": probe_kl_state["g_kl"],
            "cum_tail_kl": probe_kl_state["g_kl"] * 2.0,
            "guard_kl": probe_kl_state["g_kl"],
            "guard_tail_kl": probe_kl_state["g_kl"] * 2.0,
            "probe_kl": float(probe_base_kl) + 0.01,
            "tier1_rejected_r2": 0,
            "tier1_rejected_budget": 0,
            "tier1_rejected_mean_ablate": 0,
            "elapsed_s": 0.01,
        }

    monkeypatch.setattr(peel, "peel_step", _fake_peel_step_probe)
    ckpt_p = peel.DecompileCheckpoint(lst)
    res_p = peel.peel_with_probes(
        ckpt_p, x, {"code": x_p1, "math": x_p2, "syntax": x_p3},
        layers_per_band=4,
        cfg=peel.PeelConfig(max_cum_kl=1.0, simplify_first=False, use_search=False, device="cpu", dtype=torch.float32),
        device="cpu", dtype=torch.float32,
    )
    # First pass capped `code` at 1.25/3 = 0.41667 so `math` and `syntax` BOTH got committed,
    # then cleanup pass let capped `code` claim the remaining unused headroom up to 1.0!
    assert dom_order_seen == ["code", "math", "syntax", "code"]
    assert abs(probe_calls[0][1] - (1.25 / 3.0)) < 1e-5
    assert abs(probe_calls[-1][1] - 1.0) < 1e-5
    assert len(res_p["domains"]["math"]["committed"]) == 1
    assert len(res_p["domains"]["syntax"]["committed"]) == 1
    assert len(res_p["domains"]["code"]["committed"]) == 2


