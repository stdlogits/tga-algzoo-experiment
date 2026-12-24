"""Tests for LM-scale `etaoin` extensions (heterogeneous H*D!=d, banked depth routing) & `lm_decompile`."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tga_algzoo import asm, relp, shrdlu
from tga_algzoo.compile import compile_program
from tga_algzoo.lm_decompile import LMDecompileConfig, decompile_lm


def _make_heterogeneous_routed_listing(seed: int = 0) -> asm.Listing:
    """Build a synthetic 4-layer hybrid listing with `H_l * D_l != d`, mixed `(H_l, D_l)`,
    and banked depth-routed residuals (`routing_block_size = 2`)."""
    rng = np.random.default_rng(seed)
    d, V, M, K = 12, 32, 16, 4
    # Periodic block_size=2 hybrid schedule: L0/L2 bgdn (H=2, D=8 -> 16 != 12), L1/L3 btga (H=1, D=16 -> 16 != 12)
    layers: list[asm.Layer] = []
    block_size = 2
    n_banks = 1  # token bank initially
    for l in range(4):
        mx = "btga" if (l + 1) % block_size == 0 else "bgdn"
        H, D = (1, 16) if mx == "btga" else (2, 8)
        opens = (l % block_size == 0)
        n_src_attn = n_banks if opens else (n_banks + 1)
        attn_rt = None if (l == 0) else (
            (rng.standard_normal(d) * 0.2).astype(np.float32),
            (rng.standard_normal(n_src_attn) * 0.1).astype(np.float32),
        )
        n_src_mlp = n_banks + 1
        mlp_rt = (
            (rng.standard_normal(d) * 0.2).astype(np.float32),
            (rng.standard_normal(n_src_mlp) * 0.1).astype(np.float32),
        )
        B_eye = np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy()
        B_w = B_eye + (rng.standard_normal((H, D, D)) * 0.05).astype(np.float32)
        if mx == "btga":
            ly = asm.Layer(
                mixer="btga",
                q=(rng.standard_normal((H, D, d)) * 0.2).astype(np.float32),
                k=(rng.standard_normal((H, D, d)) * 0.2).astype(np.float32),
                B=B_w,
                ov=(rng.standard_normal((H, D, 3, d)) * 0.15).astype(np.float32),
                mlp=(rng.standard_normal((M, 3, d)) * 0.15).astype(np.float32),
                gamma=(np.ones((H, D)) + rng.standard_normal((H, D)) * 0.1).astype(np.float32),
                attn_router=attn_rt,
                mlp_router=mlp_rt,
            )
        else:
            ly = asm.Layer(
                mixer="bgdn",
                q=(rng.standard_normal((H, D, d)) * 0.2).astype(np.float32),
                k=(rng.standard_normal((H, D, d)) * 0.2).astype(np.float32),
                B=B_w,
                ov=(rng.standard_normal((H, D, 3, d)) * 0.15).astype(np.float32),
                mlp=(rng.standard_normal((M, 3, d)) * 0.15).astype(np.float32),
                q_conv=(rng.standard_normal((H, D, K)) * 0.3).astype(np.float32),
                k_conv=(rng.standard_normal((H, D, K)) * 0.3).astype(np.float32),
                v_conv=(rng.standard_normal((H, D, K)) * 0.3).astype(np.float32),
                a_read=(rng.standard_normal((H, d)) * 0.2).astype(np.float32),
                b_read=(rng.standard_normal((H, d)) * 0.2).astype(np.float32),
                A_log=(rng.standard_normal(H) * 0.2).astype(np.float32),
                dt_bias=(rng.standard_normal(H) * 0.5).astype(np.float32),
                attn_router=attn_rt,
                mlp_router=mlp_rt,
            )
        layers.append(ly)
        if (l + 1) % block_size == 0:
            n_banks += 1

    readout_rt = (
        (rng.standard_normal(d) * 0.2).astype(np.float32),
        (rng.standard_normal(n_banks) * 0.1).astype(np.float32),
    )
    return asm.Listing(
        arch="hybrid",
        n=16,
        readout="all",
        causal=True,
        pos_embed=False,
        heads=2,
        head_dim=8,
        mlp_dim=M,
        d=d,
        vocab=V,
        out=V,
        embed=(rng.standard_normal((V, d)) * 0.3).astype(np.float32),
        pos=np.zeros((16, d), dtype=np.float32),
        layers=layers,
        reads=(rng.standard_normal((V, d)) * 0.2).astype(np.float32),
        conv_size=K,
        routing_block_size=block_size,
        readout_router=readout_rt,
    )


def test_etaoin_heterogeneous_routed_roundtrip_and_rotation_invariance():
    """Heterogeneous `(bgdn H1 D1) (btga H2 D2)` (`H*D != d`) + periodic `(block-routing K)` `(L l attn)` round-trips & is Q-invariant."""
    lst = _make_heterogeneous_routed_listing(seed=3)
    text = asm.format_listing(lst)
    assert "(bgdn 2 8) (btga 1 16)" in text
    assert "(block-routing 2)" in text
    assert "(L 0 attn" in text and "(L 3 attn" in text
    assert "(geom " not in text
    back = asm.parse(text)
    assert back.routing_block_size == 2
    assert back.layers[0].heads == 2 and back.layers[0].head_dim == 8 and back.layers[0].mixer == "bgdn"
    assert back.layers[1].heads == 1 and back.layers[1].head_dim == 16 and back.layers[1].mixer == "btga"
    assert back.layers[2].heads == 2 and back.layers[2].head_dim == 8 and back.layers[2].mixer == "bgdn"
    assert back.layers[3].heads == 1 and back.layers[3].head_dim == 16 and back.layers[3].mixer == "btga"

    x = torch.randint(0, 32, (8, 12))
    r1 = asm.interpret(lst, x, dtype=torch.float32)
    r2 = asm.interpret(back, x, dtype=torch.float32)
    assert torch.allclose(r1.logits, r2.logits, atol=1e-5)

    # Exact fast-path `logits_only` equivalence!
    prep = asm.prepare_listing(back, "cpu", torch.float32, logits_only=True)
    r_fast = asm.interpret(back, x, dtype=torch.float32, logits_only=True, prepared=prep)
    assert torch.allclose(r2.logits, r_fast.logits, atol=1e-5)

    # Exact orthogonal frame invariance of both `interpret` AND `relp_attribution`!
    rng = np.random.default_rng(11)
    Q, _ = np.linalg.qr(rng.standard_normal((lst.d, lst.d)))
    rot = asm.reframe(back, Q)
    r_rot = asm.interpret(rot, x, dtype=torch.float64)
    r_ref = asm.interpret(back, x, dtype=torch.float64)
    assert torch.allclose(r_ref.logits, r_rot.logits, atol=1e-5)

    sc_ref = relp.relp_attribution(back, x, dtype=torch.float64)
    sc_rot = relp.relp_attribution(rot, x, dtype=torch.float64)
    assert np.allclose(sc_ref["ov"], sc_rot["ov"], atol=1e-4, rtol=1e-3)
    assert np.allclose(sc_ref["mlp"], sc_rot["mlp"], atol=1e-4, rtol=1e-3)


def test_decompile_lm_lifts_compiled_hybrid_induction_and_latch():
    """`decompile_lm` lifts associative `kv-get` induction and sharp-reset `latch` cleanly."""
    # 1. Compiled hybrid induction (kv-store on bGDN)
    lst_ind = compile_program("""
        (hybrid (n 12) (tok 8) (out 9) (readout all) causal nope
          (kv-get (kv-store (shift 1 tok) tok) tok 'none))
    """)
    g = torch.Generator().manual_seed(5)
    x_ind = torch.randint(0, 8, (64, 12), generator=g)
    x_ind[:, 6:10] = x_ind[:, 1:5]
    res_ind = decompile_lm(lst_ind, x_ind, config=LMDecompileConfig(top_k_heads=4, top_k_mlps=4))
    assert res_ind.stats["check_issues"] == []
    assert any(c.kind == "kv-get" for c in res_ind.circuits)

    # 2. Compiled hybrid latch (sharp-reset alpha on bGDN)
    lst_lat = compile_program("""
        (hybrid (n 12) (tok 8) (out 3) (readout all) causal nope
          (latch (< tok 2) tok 'none))
    """)
    x_lat = torch.randint(0, 8, (64, 12), generator=g)
    res_lat = decompile_lm(lst_lat, x_lat, config=LMDecompileConfig(top_k_heads=4, top_k_mlps=4))
    assert res_lat.stats["check_issues"] == []
    assert any(c.kind == "latch" for c in res_lat.circuits)

    # 3. Compiled causal bTGA duplicate-token copy (`dup-copy` with W_U polarity + causal route patch!)
    lst_dup = compile_program("""
        (btga (n 12) (tok 8) (out 9) (readout all) causal
          (fetch (select (where (and (= tok (key tok)) (< (key pos) pos)) (key pos))) tok 'none))
    """)
    x_dup = torch.randint(0, 8, (64, 12), generator=g)
    x_dup[:, 6:10] = x_dup[:, 1:5]
    res_dup = decompile_lm(lst_dup, x_dup, config=LMDecompileConfig(top_k_heads=4, top_k_mlps=4))
    assert res_dup.stats["check_issues"] == []
    dup_cs = [c for c in res_dup.circuits if c.kind == "dup-copy"]
    assert dup_cs and dup_cs[0].causal_kl is not None and dup_cs[0].control_kl is not None
    assert dup_cs[0].causal_kl < dup_cs[0].control_kl
    # Verify emitted dup-copy expression actually returns `'none` on unmatched positions in `shrdlu.eval_program`!
    dup_prog = shrdlu.Program(arch="btga", n=12, vocab=8, out=9, readout="all", causal=True, nope=False, body=[dup_cs[0].expr])
    ev_dup = shrdlu.eval_program(dup_prog, torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3]]))
    assert ev_dup.value.is_none is not None
    assert bool(ev_dup.value.is_none[0, :8].all()) and bool((~ev_dup.value.is_none[0, 8:]).all())
    assert ev_dup.preds[0, 8:].tolist() == [0, 1, 2, 3]

    # 4. Random heterogeneous routed model emits honest holes
    lst_rand = _make_heterogeneous_routed_listing(seed=9)
    x_rand = torch.randint(0, 32, (16, 12), generator=g)
    res_rand = decompile_lm(lst_rand, x_rand, config=LMDecompileConfig(top_k_heads=4, top_k_mlps=4))
    assert res_rand.stats["check_issues"] == []
    assert "(?" in res_rand.text


def test_audit_regressions_etaoin_relp_and_lm_decompile():
    """Regressions for Gate 3 audit: parse/assemble validation, with_layer routers, relp pos_mask, input guards."""
    lst = _make_heterogeneous_routed_listing(seed=7)

    # 1. assemble / config must reject block-routing & heterogeneous listings explicitly
    with pytest.raises(ValueError, match="block|routing|depth"):
        asm.config(lst, "prefix_parity")

    # 2. PreparedListing.with_layer must preserve readout routers
    prep = asm.prepare_listing(lst, "cpu", torch.float64)
    prep2 = prep.with_layer(0, lst.layers[0], lst, part="attn")
    assert prep2.readout_router_q is not None and prep2.readout_router_b is not None

    # 3. parse must reject malformed header geometry, (geom ...), and bad router bias length
    txt = asm.format_listing(lst)
    with pytest.raises(SyntaxError, match="header"):
        asm.parse(txt.replace("(btga 1 16)", "(btga 1 16 99)"))
    with pytest.raises(SyntaxError, match="btga heads"):
        asm.parse(txt.replace("(btga 1 16)", "(btga 0 16)"))
    with pytest.raises(SyntaxError, match="geom"):
        asm.parse(txt.replace("(L 3 attn", "(L 3 attn\n  (geom 0 16)"))
    with pytest.raises(SyntaxError, match="bias|router"):
        asm.parse(txt.replace("(bias ", "(bias 0.0 ", 1))

    # 4. relp_attribution with pos_mask matches full-logits masked path (gather-before-projection)
    x = torch.randint(0, 32, (4, 8))
    pm = torch.zeros((4, 8), dtype=torch.float32)
    pm[:, -2:] = 1.0
    sc_fast = relp.relp_attribution(lst, x, dtype=torch.float64, pos_mask=pm)
    sc_trace, _ = relp._relp_pass(lst, x, dtype=torch.float64, collect_trace=True, pos_mask=pm)
    assert np.allclose(sc_fast["ov"], sc_trace["ov"], atol=1e-5, rtol=1e-4)
    assert np.allclose(sc_fast["mlp"], sc_trace["mlp"], atol=1e-5, rtol=1e-4)

    # 5. decompile_lm validates B >= 2, 2D shape, readout == 'all', vocab != None
    with pytest.raises(ValueError, match="B >= 2"):
        decompile_lm(lst, x[:1])
    with pytest.raises(ValueError, match="2D"):
        decompile_lm(lst, x[0])
    lst_last = compile_program("(btga (n 6) (tok 4) (out 4) (readout last) tok)")
    with pytest.raises(ValueError, match="readout='all'"):
        decompile_lm(lst_last, torch.randint(0, 4, (4, 6)))


def test_parseval_sharpness_scale_invariance_and_noise_rejection():
    """`_select_sharp_targets` detects 1-token aligned writes at V=50k, d=384 AND rejects Gaussian noise."""
    from tga_algzoo.lm_decompile import _select_sharp_targets

    rng = np.random.default_rng(42)
    V, d = 50_000, 384
    # Synthetic isotropic W_U [V, d]
    W_U = rng.standard_normal((V, d)).astype(np.float32) / np.sqrt(d)
    # 1. Pure direction aligned with token 1234 MUST be detected as sharp boost!
    u_pure = W_U @ W_U[1234]
    pol, tgts, ef, _ = _select_sharp_targets(u_pure, d_model=d, max_targets=4, min_energy_frac=0.15)
    assert pol == "boost" and 1234 in tgts and ef >= 0.50

    # 2. Random Gaussian direction in R^d MUST be rejected!
    w_rand = rng.standard_normal(d).astype(np.float32)
    u_rand = W_U @ w_rand
    pol_r, _, _, _ = _select_sharp_targets(u_rand, d_model=d, max_targets=4, min_energy_frac=0.15)
    assert pol_r == "none"


def test_lm_decompile_out_lt_vocab_and_short_seq_no_crash():
    """Gate 4 regressions: `out < vocab` induction/dup models must not IndexError, and `T=2` must not crash."""
    lst = compile_program("""
    (btga (n 12) (tok 10) (out 2) (readout all) causal
      (define prev (fetch (select (= (- pos 1) (key pos))) tok 'none))
      (define ind (fetch (select (where (= tok (key prev)) (key pos))) tok 'none))
      (if (= ind 1) 1 0))
    """)
    # Build repeated-context batch with tokens 0..9 (>= out=2!)
    rng = torch.Generator().manual_seed(13)
    half = torch.randint(0, 10, (12, 6), generator=rng)
    x = torch.cat([half, half], dim=1)
    res = decompile_lm(lst, x, config=LMDecompileConfig(top_k_heads=4, top_k_mlps=4, seed=0))
    assert res.stats["check_issues"] == []
    # Every lifted circuit must strictly compress DOF!
    for c in res.circuits:
        if not c.is_hole:
            assert c.expr_dof < c.bank_dof

    # Short sequence T=2 must not crash
    res2 = decompile_lm(lst, x[:, :2], config=LMDecompileConfig(top_k_heads=4, top_k_mlps=4, seed=0))
    assert res2.stats["check_issues"] == []


def test_lm_decompile_dual_lens_r_to_r_draft_refinement():
    """Late MLP reading draft output class in R-space lifts as `R->R` `(combine draft ...)` and runs symbolically."""
    from tga_algzoo import asm, shrdlu

    # Construct a clean 2-layer btga model where S-space (dims 0..15) and R-space (dims 16..31) are orthogonal!
    # Layer 0 MLP writes R-space draft class 7 when tok in {1, 2, 3, 4} (so draft=7 is distributed across 4 tokens).
    # Layer 1 MLP reads R-space draft class 7 directly (1 direction, firing on all 4 tokens via draft=7!)
    # and suppresses 7 / boosts 11 in R-space!
    d, V, C, H, D, M = 32, 16, 16, 1, 4, 8
    embed = np.zeros((V, d), dtype=np.float32)
    reads = np.zeros((C, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0          # input basis S sits in dims 0..15
        reads[t, 16 + t] = 2.0     # output basis R sits in dims 16..31

    layers = []
    for l in range(2):
        ly = asm.Layer(
            mixer="btga",
            q=np.zeros((H, D, d), dtype=np.float32),
            k=np.zeros((H, D, d), dtype=np.float32),
            B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
            gamma=np.ones((H, D), dtype=np.float32),
            ov=np.zeros((H, D, 3, d), dtype=np.float32),
            mlp=np.zeros((M, 3, d), dtype=np.float32),
        )
        if l == 0:
            # L0 MLP maps tokens 1..4 -> draft output class 7; other tokens -> their own class so draft varies!
            for idx_m, tid in enumerate((1, 2, 3, 4)):
                ly.mlp[idx_m, 0, tid] = 4.0
                ly.mlp[idx_m, 1, tid] = 4.0
                ly.mlp[idx_m, 2, 16 + 7] = 1.2
            for idx_m, (tid, dst) in enumerate(((5, 5), (6, 6), (8, 8), (9, 9)), start=4):
                ly.mlp[idx_m, 0, tid] = 4.0
                ly.mlp[idx_m, 1, tid] = 4.0
                ly.mlp[idx_m, 2, 16 + dst] = 1.2
        else:
            # L1 MLP 0 reads R-space draft class 7 ONLY (zero weights on dims 0..15!) and boosts output 11!
            # Give it a dense read mask across R-space dims so bank_dof >> expr_dof cleanly.
            ly.mlp[0, 0, 16 + 7] = 4.0
            ly.mlp[0, 1, 16 + 7] = 4.0
            ly.mlp[0, 0, 16:] += 0.02
            ly.mlp[0, 1, 16:] += 0.02
            ly.mlp[0, 2, 16 + 11] = 2.5
        layers.append(ly)

    lst = asm.Listing(
        arch="btga", n=16, d=d, heads=H, head_dim=D, mlp_dim=M,
        vocab=V, out=C, readout="all", causal=True, pos_embed=False,
        embed=embed, val_bias=None, pos=None, reads=reads, layers=layers,
    )
    rng = torch.Generator().manual_seed(11)
    x = torch.randint(0, V, (24, 16), generator=rng)
    res = decompile_lm(lst, x, config=LMDecompileConfig(top_k_mlp_units=16, top_k_ov_units=4, min_wu_energy_frac=0.15, seed=0))

    assert res.stats["check_issues"] == []
    r_refines = [c for c in res.circuits if c.kind == "r-refine"]
    assert len(r_refines) >= 1, f"expected R->R draft refinement circuit, got {[c.kind for c in res.circuits]}"
    assert r_refines[0].metrics["basis"] == "R->R"
    assert 7 in r_refines[0].metrics["draft_trig"]
    assert 11 in r_refines[0].metrics["targets"]
    assert "(define draft (combine" in res.text
    assert "(combine draft" in res.text
    assert "(argmax-vec draft)" in res.text
    # Program must execute cleanly in shrdlu.eval_program!
    ev = shrdlu.eval_program(res.program, x[:4])
    assert ev.value.kind == "logits" and ev.value.data.shape == (4, 16, C)




