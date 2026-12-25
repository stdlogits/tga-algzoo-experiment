"""Tests for exact `shrdlu` simplifier/linter/prettifier (`shrdlu_opt.py`) and Ghidra-style
modular iterative decompilation checkpoints (`peel.py`)."""

from __future__ import annotations

import numpy as np
import torch

from tga_algzoo import asm, interp, peel, shrdlu, shrdlu_opt
from tga_algzoo.compile import compile_program
from tga_algzoo.tasks import sample_batch, step_generator


def test_shrdlu_opt_simplify_lint_prettify_exact():
    """`simplify_shrdlu` preserves semantics bit-for-bit while folding identities, duplicates, and combine weights."""
    raw_src = """
    (hybrid (n 6) (in 6) (out 6) (readout all) causal nope
      (define-rep r1 (or (= in 3) (= in 1) (= in 3)))
      (define-rep r2 (in? in (1 3)))
      (define-rep unused (= in 5))
      (define sqx (* (+ (if #t 1 0) 0) (+ (if (not (not r1)) 1 0) 0)))
      (define lg
        (combine
          (boost r1 2 2.5)
          (suppress r2 2 1.0)
          (boost r1 4 0)
          (boost unused 5 0)
          (? (in r1 r2) (out 6))))
      (scale-temp lg 1))
    """
    p_raw = shrdlu.parse_program(raw_src)
    lint_raw = shrdlu_opt.lint_shrdlu(p_raw)
    codes = {f["code"] for f in lint_raw}
    assert "duplicate_binding" in codes or "unused_binding" in codes
    assert "noop_scale_temp" in codes

    p_simp = shrdlu_opt.simplify_shrdlu(p_raw)
    assert shrdlu.check_program(p_simp) == []
    # Exact semantics match on random batch
    x = torch.randint(0, 6, (32, 6), generator=torch.Generator().manual_seed(0))
    ev_raw = shrdlu.eval_program(p_raw, x)
    ev_simp = shrdlu.eval_program(p_simp, x)
    assert torch.allclose(ev_raw.value.data, ev_simp.value.data, atol=1e-6)
    # Duplicate `r2` merged into `r1`, `unused` and `sqx` pruned, `boost 2.5 + suppress 1.0 -> boost 1.5`, `scale-temp 1` gone
    txt = shrdlu_opt.prettify_shrdlu(p_simp, glosses={"r1": "tokens 1 or 3"}, sections=True)
    assert "unused" not in txt
    assert "r2" not in txt
    assert "scale-temp" not in txt
    assert "1.5" in txt
    assert "; tokens 1 or 3" in txt
    # Prettified output re-parses cleanly with 0 lint errors!
    p_re = shrdlu.parse_program(txt)
    assert [f for f in shrdlu_opt.lint_shrdlu(p_re) if f["severity"] == "error"] == []


def test_peel_full_mechanistic_and_checkpoint_roundtrip(tmp_path):
    """Full mechanistic peel zeroes `remainder.etaoin`, saves pure `.shrdlu` + sidecar, and reloads cleanly."""
    src = "(hybrid (n 8) (in 8) (out 3) (readout all) causal nope (latch (< in 2) in 'none))"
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
    # Construct a 2-layer bTGA model with 2 distinct MLP circuits in L0 and L1 reading `tok`:
    #   L0 MLP 0: fires on `tok == 1`, writes to slot 6
    #   L1 MLP 0: fires on `tok == 2`, writes to slot 7
    #   Readout reads tok + slot 6 (boosts class 3) + slot 7 (boosts class 4)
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
    l0.mlp[0, 0, 1] = 4.0   # gate on tok==1
    l0.mlp[0, 1, 1] = 4.0   # up on tok==1
    l0.mlp[0, 2, 6] = 2.0   # write slot 6
    # Redundant dense-ish weights so bank_dof > expr_dof
    l0.mlp[0, 0, 0] = -1.0
    l0.mlp[0, 1, 0] = -1.0
    l0.mlp[0, 0, 2] = -0.5

    l1 = _empty_layer()
    l1.mlp[0, 0, 2] = 4.0   # gate on tok==2
    l1.mlp[0, 1, 2] = 4.0   # up on tok==2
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
    """Large-vocab Tier-2 candidate enumeration must never emit bare `tok` / dense `embed(d)` bridges."""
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
    hs = peel.Hotspot(layer=0, sublayer="mlp", units=["L0 MLP 0"], relp_score=1.0, parents=["in"], bank_dof=48)
    delta_tr = rng.normal(0, 1.0, (8, n, d))
    cands = peel._enumerate_bounded_candidates(ckpt, hs, ev.env, x[:8].numpy(), delta_tr, max_discrete_table=64)
    # Bare `"tok"` must NOT be enumerated when V > max_discrete_table!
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


def test_shrdlu_opt_inlines_single_use_trivial_combine_rules_only():
    """Single-use trivial `(in? in ...)` rules inline into `(combine ...)`, while stateful `accum~`,
    reused reps, and readout-null `blind-rep` stay named `(define-rep ...)` bindings."""
    vocab_map = {" you": 0, " people": 1, " was": 2, " is": 3, ".": 4, " of": 5, " course": 6}
    enc = lambda s: [vocab_map[s]] if s in vocab_map else []
    src = """
    (hybrid (n 4) (tokenizer "mock/demo") (readout all) causal nope
      (define-rep ctx-dot (accum~ 0.5 (if (= in ".") 1 0)))
      (define-rep shared-rep (in? in (" of" " you")))
      (define-rep blind-dot (= in "."))
      (define-rep rule-once (in? in (" you" " people")))
      (combine
        (suppress rule-once (out (" was" " is")) 0.8)
        (boost shared-rep (out " course") 0.5)
        (suppress shared-rep (out " was") 0.2)
        (boost (> ctx-dot 0.5) (out " of") 0.3)
        (? (in blind-dot rule-once) (out 7))))
    """
    prog = shrdlu.parse_program(src)
    simp = shrdlu_opt.simplify_shrdlu(prog, prune_dead=False, dedup_bindings=False, inline_single_use_rules=True)
    txt = shrdlu_opt.prettify_shrdlu(simp)
    # Single-use trivial `rule-once` was inlined directly into `(suppress (in? in (...)) (out (...)) 0.8)`
    assert "rule-once" not in txt
    assert '(suppress (in? in (" you" " people")) (out (" was" " is")) 0.8)' in txt
    # Stateful `ctx-dot`, reused `shared-rep`, and readout-null `blind-dot` remain named!
    assert "(define-rep ctx-dot" in txt
    assert "(define-rep shared-rep" in txt
    assert "(define-rep blind-dot" in txt
    # Semantics are bit-for-bit identical!
    x = torch.tensor([[0, 1, 4, 5]])
    ev_raw = shrdlu.eval_program(prog, x, encode_token=enc, vocab_size=7)
    ev_simp = shrdlu.eval_program(simp, x, encode_token=enc, vocab_size=7)
    assert torch.allclose(ev_raw.value.data, ev_simp.value.data, atol=1e-12)


def test_peel_prune_dead_remainder_mean_ablate_gate_and_bottom_up_loop():
    """Verify exact `prune_dead_remainder`, Tier-1 per-unit mean-ablation rejection of bogus triggers,
    and bottom-up `peel_loop` end-to-end."""
    from tga_algzoo import unit_graph
    # 1. `prune_dead_remainder` cascades zeroed OV writes -> dead head Q/K/B/gamma/controls with 0 logit drift
    src = "(hybrid (n 6) (in 4) (out 4) (readout all) causal nope (shift 1 in))"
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
            name="bogus", kind="mlp-rule", expr=bogus_ex, def_head="define-rep",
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


def test_peel_combine_rules_bound_to_committed_circuits_and_roundtrip(tmp_path):
    """`combine_rules` live on each committed `PeeledCircuit`, round-trip through save/load, and
    never appear in `program.shrdlu` unless their owning circuit was actually committed."""
    lst = compile_program("(hybrid (n 6) (in 4) (out 4) (readout all) causal nope (shift 1 in))")
    c1 = peel.PeeledCircuit(
        name="rule-a", kind="mlp-rule", expr=["=", "in", 0], def_head="define-rep",
        units=["L0 OV 0.0"], bridges=[], bank_dof=16, expr_dof=2, round_added=1, source="mechanistic",
        combine_rules=[["boost", "rule-a", ["out", 1], 1.5]],
    )
    ckpt = peel.DecompileCheckpoint(lst, circuits=[c1])
    txt = ckpt.format_program(simplify=True)
    # Single-use trivial `rule-a` inlines directly into `(boost (= in 0) (out 1) 1.5)`!
    assert "(boost (= in 0) (out 1) 1.5)" in txt
    sdir = ckpt.save(tmp_path / "bound_rules_ckpt")
    loaded = peel.DecompileCheckpoint.load(sdir, orig=lst)
    assert len(loaded.circuits) == 1
    assert loaded.circuits[0].combine_rules == [["boost", "rule-a", ["out", 1], 1.5]]
    assert "(boost (= in 0) (out 1) 1.5)" in loaded.format_program(simplify=True)


def test_probes_and_peel_with_probes_and_seed_streams():
    """Verify multi-domain `probes.make_probe_batches`, `_build_ckpt_seed_streams_and_inject`,
    and `peel_with_probes` guard-batch verification end-to-end."""
    from tga_algzoo import probes

    # Byte-level mock encoder (vocab 256)
    enc = lambda s: [b % 16 for b in s.encode("utf-8")]
    batches = probes.make_probe_batches(enc, seq_len=12)
    assert set(batches.keys()) == {"code", "math", "structured", "induction", "multilingual"}
    for dom, t in batches.items():
        assert t.ndim == 2 and t.shape[1] == 12 and t.shape[0] >= 12 and t.shape[0] % 2 == 0

    lst = compile_program("(hybrid (n 12) (in 16) (out 16) (readout all) causal nope (shift 1 in))")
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
    """Verify post-draft `r-refine` commit, two-stage `(define draft ...)`, save/load round-trip,
    `run_hybrid` exactness (both logits and `return_hidden=True`), and progressive depth budget scaling."""
    import json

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
    from tga_algzoo import lens as lens_mod
    rsl = lens_mod.fit_rs_lenses(lst, x[:vs], device=dev, dtype=dt)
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

    # Also test rule normalization: `(argmax draft)` -> `out` inside `(combine draft ...)`
    raw_rule = ["boost", ["in?", ["argmax", "draft"], [1]], ["out", 2], 1.5]
    norm_rule = peel._normalize_refine_rule(raw_rule)
    cand_pd = peel.PeeledCircuit(
        name="refine-1-2", kind="r-refine", expr=norm_rule, def_head="define",
        units=["L1 MLP 0"],
        bridges=[peel.SiteBridge(layer=1, sublayer="output", feat_kind="scalar", domain=2, W=W_p, b=b_p)],
        bank_dof=24, expr_dof=shrdlu.expr_dof(norm_rule), round_added=1, source="mechanistic",
        combine_rules=[norm_rule], draft_trig=[1],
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

    # Verify two-stage `(define draft ...)` program builds, simplifies, lints, and evaluates cleanly!
    prog = ckpt.build_program(simplify=True)
    assert shrdlu.check_program(prog) == []
    assert [f for f in shrdlu_opt.lint_shrdlu(prog) if f["severity"] == "error"] == []
    txt = ckpt.format_program(simplify=True)
    assert "(define draft" in txt
    assert "(combine draft" in txt
    assert "define-rep refine-1-2" not in txt
    ev_p = shrdlu.eval_program(prog, x_va[:4])
    assert ev_p.value.data.shape == (4, n, V)

    # Verify save/load round-trip preserves `draft_trig` and hybrid logits bit-for-bit
    sdir = ckpt.save(tmp_path / "r_refine_ckpt", write_etaoin=True, split_modules=True)
    loaded = peel.DecompileCheckpoint.load(sdir, orig=lst)
    assert len(loaded.circuits) == 1
    assert loaded.circuits[0].kind == "r-refine"
    assert loaded.circuits[0].draft_trig == [1]
    lg_re = loaded.run_hybrid(x_va, device=dev, dtype=dt, logits_only=True).logits
    assert torch.allclose(lg_re, lg_hyb, atol=1e-5)

    # Verify backward-compatibility with legacy checkpoint.json lacking `draft_trig`
    manifest_p = sdir / "checkpoint.json"
    man = json.loads(manifest_p.read_text())
    man["circuits"][0].pop("draft_trig", None)
    manifest_p.write_text(json.dumps(man))
    legacy_re = peel.DecompileCheckpoint.load(sdir, orig=lst)
    assert legacy_re.circuits[0].draft_trig == []

    # Mechanism 5B: Progressive depth budget scaling schedule
    base_cfg = peel.PeelConfig(max_cum_kl=0.10, max_cum_tail_kl=0.75, progressive_budget=True, progressive_budget_floor=0.55)
    c0 = peel._band_peel_cfg(base_cfg, 0, 16)
    c7 = peel._band_peel_cfg(base_cfg, 7, 16)
    c15 = peel._band_peel_cfg(base_cfg, 15, 16)
    assert abs(c0.max_cum_kl - 0.10 * (0.55 + 0.45 * (1 / 16))) < 1e-9
    assert abs(c7.max_cum_kl - 0.10 * (0.55 + 0.45 * (8 / 16))) < 1e-9
    assert abs(c15.max_cum_kl - 0.10) < 1e-9
    assert c0.max_cum_tail_kl < c7.max_cum_tail_kl < c15.max_cum_tail_kl == 0.75
    # Disabled when < 4 bands or `progressive_budget=False`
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
    feature bridging, and `peel_loop(..., x_stream=..., peel_rare_tail=True)` on a synthetic hybrid model."""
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
    # Branch 1 (tok==1) writes dim 6; Branch 2 (tok==2) writes orthogonal dim 7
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
        arch="btga", n=n, vocab=V, out=V, readout="all", causal=False, nope=True,
        body=[["define-rep", "poly-12", cond_expr], 0],
    )
    assert shrdlu.check_program(prog_cond) == []
    ev_c = shrdlu.eval_program(prog_cond, x)
    feats_c, fk_c, fd_c = peel._stream_to_features(ev_c.env["poly-12"], lst, expr=cond_expr)
    assert fk_c == "onehot" and fd_c == 3 and feats_c.shape == (64, n, 3)

    # Also verify `swiglu-gated` `(if pred cont 0)` produces a clean 1D scalar continuous feature
    gated_expr = ["if", ["=", "in", 1], ["accum~", 0.5, ["=", "in", 0]], 0]
    prog_g = shrdlu.Program(
        arch="hybrid", n=n, vocab=V, out=V, readout="all", causal=True, nope=True,
        body=[["define-rep", "gate-c", gated_expr], 0],
    )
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
        name="poly-12", kind="poly-branch", expr=cond_expr, def_head="define-rep",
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

    # 2. Stratified rare-tail peeling via `peel_loop(..., x_stream=..., peel_rare_tail=True)` on a synthetic hybrid model
    d_h, V_h, n_h = 16, 16, 8
    embed_h = np.eye(V_h, d_h, dtype=np.float32)
    pos_h = np.zeros((n_h, d_h), dtype=np.float32)
    # Build a 2-layer hybrid model (L0=bgdn with a rare-token MLP unit, L1=btga empty/passthrough)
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
    # Rare unit `L0 MLP 0` fires ONLY on rare token 15 -> boosts token 14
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
    # General batch has NO rare token 15 (tokens 0..14 only)
    x_gen = torch.randint(0, 15, (16, n_h), generator=g_h)
    # Streaming corpus has 96 docs; rare token 15 appears once in each of 6 docs (~0.8% fire rate <= 0.015!)
    x_stream = torch.randint(0, 15, (96, n_h), generator=g_h)
    for d_i in range(6):
        x_stream[d_i * 10, (d_i % (n_h - 1)) + 1] = 15

    ckpt_h = peel.DecompileCheckpoint(lst_h)
    loop_h = peel.peel_loop(
        ckpt_h, x_gen, layers_per_band=1, max_outer_rounds=1, x_stream=x_stream,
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







