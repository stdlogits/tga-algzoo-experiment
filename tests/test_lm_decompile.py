"""Tests for LM-scale `etaoin` extensions (heterogeneous H*D!=d, banked depth routing) & `lm_decompile`."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tga_algzoo.etaoin import asm, interp
from tga_algzoo.analysis import relp
from tga_algzoo import shrdlu
from tga_algzoo.shrdlu.compile import compile_program
from tga_algzoo.decompile import DecompileConfig, _select_sharp_targets, decompile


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
    """Heterogeneous `(bgdn H1 D1) (btga H2 D2)` (`H*D != d`) + periodic `(blocks B K)` `(L l attn)` round-trips & is Q-invariant."""
    lst = _make_heterogeneous_routed_listing(seed=3)
    text = asm.format_listing(lst)
    assert "(bgdn 2 8) (btga 1 16)" in text
    assert "(blocks 2 2)" in text
    assert "block-routing" not in text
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
    """Unified `decompile` lifts v4 associative `dict-lookup`/`scan-dict` induction, sharp-reset `latch`,
    causal `attend`/`prev-same` dup-copy, and honest holes."""
    # 1. Compiled hybrid induction (dict-lookup / scan-dict on bGDN)
    lst_ind = compile_program("""
        (hybrid (n 12) (in 8) (out 8 none) (readout all)
          (dict-lookup (prev in) in in 'none))
    """)
    g = torch.Generator().manual_seed(5)
    x_ind = torch.randint(0, 8, (64, 12), generator=g)
    x_ind[:, 6:10] = x_ind[:, 1:5]
    res_ind = decompile(lst_ind, x_ind, config=DecompileConfig(top_k_qk_heads=4, top_k_btga_heads=4, top_k_mlp_units=4))
    assert res_ind.stats["check_issues"] == []
    assert ("dict-lookup" in res_ind.text) or ("scan-dict" in res_ind.text)
    assert len(res_ind.edges) > 0

    # 2. Compiled hybrid latch (sharp-reset alpha on bGDN)
    lst_lat = compile_program("""
        (hybrid (n 12) (in 8) (out 2 none) (readout all)
          (latch (< in 2) in 'none))
    """)
    x_lat = torch.randint(0, 8, (64, 12), generator=g)
    res_lat = decompile(lst_lat, x_lat, config=DecompileConfig(top_k_qk_heads=4, top_k_btga_heads=4, top_k_mlp_units=4))
    assert res_lat.stats["check_issues"] == []
    assert "latch" in res_lat.text or any(p.get("kind") == "latch" for p in res_lat.provenance)

    # 3. Compiled causal bTGA duplicate-token copy (`prev-same` / `attend`!)
    lst_dup = compile_program("""
        (btga (n 12) (in 8) (out 8 none) (readout all) ape
          (prev-same in in 'none))
    """)
    x_dup = torch.randint(0, 8, (64, 12), generator=g)
    x_dup[:, 6:10] = x_dup[:, 1:5]
    res_dup = decompile(lst_dup, x_dup, config=DecompileConfig(top_k_qk_heads=4, top_k_btga_heads=4, top_k_mlp_units=4))
    assert res_dup.stats["check_issues"] == []
    assert any(tok in res_dup.text for tok in ("attend", "prev-same", "lookup-last"))

    # 4. Random heterogeneous routed model emits honest holes + real RelP edges
    lst_rand = _make_heterogeneous_routed_listing(seed=9)
    x_rand = torch.randint(0, 32, (16, 12), generator=g)
    res_rand = decompile(lst_rand, x_rand, config=DecompileConfig(top_k_qk_heads=4, top_k_btga_heads=4, top_k_mlp_units=4))
    assert res_rand.stats["check_issues"] == []
    assert "(?" in res_rand.text
    assert len(res_rand.edges) > 0


def test_audit_regressions_etaoin_relp_and_lm_decompile():
    """Regressions for Gate 3 audit: parse/assemble validation, with_layer routers, relp pos_mask, input guards."""
    lst = _make_heterogeneous_routed_listing(seed=7)

    # 1. assemble / config rejects mismatched task output size (while supporting minimal-width d != H*D!)
    with pytest.raises(ValueError, match="classes"):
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

    # 5. unified decompile validates B >= 2 and 2D shape
    with pytest.raises(ValueError, match="B >= 2"):
        decompile(lst, x[:1])
    with pytest.raises(ValueError, match="2D"):
        decompile(lst, x[0])


def test_parseval_sharpness_scale_invariance_and_noise_rejection():
    """`_select_sharp_targets` detects 1-token aligned writes at V=50k, d=384 AND rejects Gaussian noise."""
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
    """Gate 4 regressions (v4): `out < vocab` induction/dup models must not IndexError, and `T=2` must not crash."""
    lst = compile_program("""
    (btga (n 12) (in 10) (out 2) (readout all) ape
      (define p (prev in))
      (define ind (lookup-last p in in 'none))
      (if (= ind 1) 1 0))
    """)
    # Build repeated-context batch with tokens 0..9 (>= out=2!)
    rng = torch.Generator().manual_seed(13)
    half = torch.randint(0, 10, (12, 6), generator=rng)
    x = torch.cat([half, half], dim=1)
    res = decompile(lst, x, config=DecompileConfig(top_k_qk_heads=4, top_k_btga_heads=4, top_k_mlp_units=4, seed=0))
    assert res.stats["check_issues"] == []
    # Every lifted circuit must strictly compress DOF!
    for c in res.provenance:
        if not c.get("is_hole", False):
            assert c["expr_dof"] < max(1, c["bank_dof"])

    # Short sequence T=2 must not crash
    res2 = decompile(lst, x[:, :2], config=DecompileConfig(top_k_qk_heads=4, top_k_btga_heads=4, top_k_mlp_units=4, seed=0))
    assert res2.stats["check_issues"] == []


def test_lm_decompile_dual_lens_r_to_r_draft_refinement():
    """Late MLP reading draft output class in R-space lifts as v4 `R->R` `(define draft ...)` + `(define top (argmax draft))` + `(vote ...)`."""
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
    res = decompile(
        lst,
        x,
        config=DecompileConfig(
            top_k_mlp_units=16,
            top_k_ov_units=4,
            min_wu_energy_frac=0.15,
            max_discrete_table=8,
            seed=0,
        ),
    )

    assert res.stats["check_issues"] == []
    r_refines = [c for c in res.provenance if c.get("kind") == "r-refine"]
    assert len(r_refines) >= 1, f"expected R->R draft refinement circuit, got {[c.get('kind') for c in res.provenance]}"
    assert r_refines[0]["metrics"]["basis"] == "R->R"
    assert 7 in r_refines[0]["metrics"]["draft_trig"]
    assert 11 in r_refines[0]["metrics"]["targets"]
    assert "(define draft" in res.text
    assert "(define top (argmax draft))" in res.text
    assert "(vote " in res.text
    assert "(= top 7)" in res.text or "(in? top" in res.text
    assert "(vec 11)" in res.text
    assert len(res.edges) > 0
    # Program must execute cleanly in shrdlu.eval_program as v4 `vec`!
    ev = shrdlu.eval_program(res.program, x[:4])
    assert ev.value.kind == "vec" and ev.value.data.shape == (4, 16, C)


def test_lm_decompile_zero_btv_logit_allocations_large_vocab(monkeypatch):
    """When `out >= 4096`, `decompile()` uses `return_hidden=True` and allocates ZERO `[B, T, V]` logit tensors."""
    rng = np.random.default_rng(701)
    V, d, H, D, M, T = 4096, 8, 1, 4, 4, 6
    ly0 = asm.Layer(
        mixer="bgdn",
        q=(rng.standard_normal((H, D, d)) * 0.2).astype(np.float32),
        k=(rng.standard_normal((H, D, d)) * 0.2).astype(np.float32),
        B=np.eye(D, dtype=np.float32)[None],
        ov=(rng.standard_normal((H, D, 3, d)) * 0.15).astype(np.float32),
        mlp=(rng.standard_normal((M, 3, d)) * 0.15).astype(np.float32),
        q_conv=(rng.standard_normal((H, D, 2)) * 0.2).astype(np.float32),
        k_conv=(rng.standard_normal((H, D, 2)) * 0.2).astype(np.float32),
        v_conv=(rng.standard_normal((H, D, 2)) * 0.2).astype(np.float32),
        a_read=(rng.standard_normal((H, d)) * 0.2).astype(np.float32),
        b_read=(rng.standard_normal((H, d)) * 0.2).astype(np.float32),
        A_log=np.zeros(H, dtype=np.float32),
        dt_bias=np.zeros(H, dtype=np.float32),
    )
    ly1 = asm.Layer(
        mixer="btga",
        q=(rng.standard_normal((H, D, d)) * 0.2).astype(np.float32),
        k=(rng.standard_normal((H, D, d)) * 0.2).astype(np.float32),
        B=np.eye(D, dtype=np.float32)[None],
        gamma=np.ones((H, D), dtype=np.float32),
        ov=(rng.standard_normal((H, D, 3, d)) * 0.15).astype(np.float32),
        mlp=(rng.standard_normal((M, 3, d)) * 0.15).astype(np.float32),
    )
    lst = asm.Listing(
        arch="hybrid", n=T, d=d, heads=H, head_dim=D, mlp_dim=M,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=2,
        embed=(rng.standard_normal((V, d)) * 0.2).astype(np.float32),
        pos=np.zeros((T, d), dtype=np.float32),
        reads=(rng.standard_normal((V, d)) * 0.2).astype(np.float32),
        layers=[ly0, ly1],
    )
    x = torch.randint(0, V, (8, T), generator=torch.Generator().manual_seed(703))

    orig_interp = interp.interpret
    calls: list[tuple[bool, tuple[int, ...] | None]] = []

    def _spy_interpret(*args, **kwargs):
        res_run = orig_interp(*args, **kwargs)
        ret_hid = bool(kwargs.get("return_hidden", False))
        lg_shape = None if res_run.logits is None else tuple(res_run.logits.shape)
        calls.append((ret_hid, lg_shape))
        return res_run

    monkeypatch.setattr(interp, "interpret", _spy_interpret)
    monkeypatch.setattr(asm, "interpret", _spy_interpret)

    res = decompile(
        lst, x,
        simplify_first=False,
        config=DecompileConfig(top_k_qk_heads=2, top_k_btga_heads=2, top_k_mlp_units=2, top_k_ov_units=2, seed=0),
    )
    assert res.stats["check_issues"] == []
    assert len(calls) >= 1
    # Every interpret call during large-vocab decompile MUST use `return_hidden=True` and never allocate `[B, T, V]`!
    bad = [(rh, sh) for rh, sh in calls if (not rh) or (sh is not None and len(sh) == 3 and sh[-1] >= 4096)]
    assert bad == [], f"Unexpected [B, T, V] logit allocation(s) at out={V}: {bad}"


def test_lm_decompile_family4b_attn_neuron_includes_routed_ov_units():
    """Family 4b split-Q/K `attn-neuron` circuits must bind their routed OV units (for full Q/K/B -> OV peeling)."""
    d, V, C, H, D, M, T = 20, 16, 16, 1, 4, 2, 10
    embed = np.zeros((V, d), dtype=np.float32)
    reads = np.zeros((C, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
        embed[t, 16] = 1.0  # constant bias channel for open OV gate
        reads[t, t] = 2.0

    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.zeros((H, D, D), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((M, 3, d), dtype=np.float32),
    )
    # Plant a clean split-Q/K B_h steer pair: Q(0.0) fires on tok 5 -> K(0.1) fires on tok 9 via B[0, 0, 1] = 8.0!
    ly0.q[0, 0, 5] = 4.0
    ly0.k[0, 1, 9] = 4.0
    ly0.B[0, 0, 1] = 8.0
    # Route value of tok 9 through TWO open OV units (0.0 and 0.1) writing strongly to output class 13!
    for ch in (0, 1):
        ly0.ov[0, ch, 0, 16] = 6.0   # open sigmoid gate
        ly0.ov[0, ch, 1, 9] = 3.0    # read tok 9 from attended key position
        ly0.ov[0, ch, 2, 13] = 2.5   # boost class 13

    lst = asm.Listing(
        arch="btga", n=T, d=d, heads=H, head_dim=D, mlp_dim=M,
        vocab=V, out=C, readout="all", causal=True, pos_embed=False,
        embed=embed, pos=None, reads=reads, layers=[ly0],
    )
    g = torch.Generator().manual_seed(801)
    x = torch.randint(0, V, (32, T), generator=g)
    # Guarantee (tok 9 earlier, tok 5 later) occurs across both train and val batches
    for bi in range(0, 32, 2):
        x[bi, 1] = 9
        x[bi, 6] = 5
    # Force dual-lens path cleanly via `max_discrete_table=8 < C=16`
    res = decompile(
        lst, x,
        simplify_first=False,
        config=DecompileConfig(max_discrete_table=8, top_k_btga_heads=2, top_k_qk_units=4, top_k_ov_units=4, seed=0),
    )
    assert res.stats["check_issues"] == []
    an = [c for c in res.provenance if c.get("kind") == "attn-neuron"]
    assert len(an) >= 1, f"expected Family 4b attn-neuron circuit, got {[c.get('kind') for c in res.provenance]}"
    assert an[0]["metrics"]["routed_ov_count"] >= 1
    assert any(" OV " in u for u in an[0]["units"]), f"routed OV units missing from attn-neuron: {an[0]['units']}"
    assert any(" Q " in u for u in an[0]["units"]) and any(" K " in u for u in an[0]["units"]) and any(" B " in u for u in an[0]["units"])


def _make_btga_unit_layer(d: int, heads: int = 1, head_dim: int = 2, mlp_dim: int = 2) -> asm.Layer:
    return asm.Layer(
        mixer="btga",
        q=np.zeros((heads, head_dim, d), dtype=np.float32),
        k=np.zeros((heads, head_dim, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(head_dim, dtype=np.float32), (heads, head_dim, head_dim)).copy(),
        ov=np.zeros((heads, head_dim, 3, d), dtype=np.float32),
        mlp=np.zeros((mlp_dim, 3, d), dtype=np.float32),
        gamma=np.ones((heads, head_dim), dtype=np.float32),
    )


def _make_bgdn_unit_layer(d: int, heads: int = 1, head_dim: int = 2, mlp_dim: int = 2, conv_k: int = 4) -> asm.Layer:
    v_conv = np.zeros((heads, head_dim, conv_k), dtype=np.float32)
    v_conv[:, :, -1] = 1.0
    return asm.Layer(
        mixer="bgdn",
        q=np.zeros((heads, head_dim, d), dtype=np.float32),
        k=np.zeros((heads, head_dim, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(head_dim, dtype=np.float32), (heads, head_dim, head_dim)).copy(),
        ov=np.zeros((heads, head_dim, 3, d), dtype=np.float32),
        mlp=np.zeros((mlp_dim, 3, d), dtype=np.float32),
        q_conv=v_conv.copy(),
        k_conv=v_conv.copy(),
        v_conv=v_conv,
        a_read=np.zeros((heads, d), dtype=np.float32),
        b_read=np.zeros((heads, d), dtype=np.float32),
        A_log=np.zeros(heads, dtype=np.float32),
        dt_bias=np.zeros(heads, dtype=np.float32),
    )


def test_nope_cur_pos_bos_and_early_pos_lifting():
    """NoPE hybrid/bgdn models lift `(= (cur-pos) 0)` and `(< (cur-pos) k)` positional/BOS detectors."""
    from tga_algzoo.decompile.lifters.mlp import _lift_split_swiglu_circuits

    rng = np.random.default_rng(601)
    B, vs, T, d, V = 48, 32, 16, 16, 16
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)
    l0 = _make_bgdn_unit_layer(d, heads=1, head_dim=2, mlp_dim=2)
    l1 = _make_btga_unit_layer(d, heads=1, head_dim=2, mlp_dim=2)
    for m in range(2):
        l1.mlp[m, :, :] = rng.normal(0.0, 0.15, (3, d)).astype(np.float32)

    lst = asm.Listing(
        arch="hybrid", n=T, d=d, heads=1, head_dim=2, mlp_dim=2,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=[l0, l1], reads=reads,
    )
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    pos = np.arange(T)[None, :]
    mlp1 = np.zeros((B, T, 2), dtype=np.float32)
    mlp1[:, :, 0] = np.where(pos == 0, 5.0, 0.0) + 0.02 * rng.normal(size=(B, T)).astype(np.float32)
    mlp1[:, :, 1] = np.where(pos < 4, 5.0, 0.0) + 0.02 * rng.normal(size=(B, T)).astype(np.float32)
    run = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L0 attn": torch.zeros((B, T, d)), "L1 mlp": torch.zeros((B, T, d)), "output": torch.zeros((B, T, d))},
        layers=[
            {"mixer": "bgdn", "ov": torch.zeros((B, T, 2)), "mlp": torch.zeros((B, T, 2))},
            {"mixer": "btga", "ov": torch.zeros((B, T, 2)), "mlp": torch.from_numpy(mlp1)},
        ],
        writes={}, units={},
    )
    stream_exprs: list = []
    added = _lift_split_swiglu_circuits(
        lst, run, x_np[:vs], x_np[vs:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=False, skip_local_causal=True),
        scores={"ov": np.zeros((2, 1, 2)), "mlp": np.ones((2, 2))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(1, 2), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={}, stream_info={}, stream_exprs=stream_exprs,
        combine_rules=[], refine_rules=[], circuits=[], used_names=set(), rho_out_tr=1.0,
    )
    by_u = {u.rstrip("+-"): c for c in added for u in c.units}
    assert "L1 MLP 0" in by_u and by_u["L1 MLP 0"].expr == ["=", ["cur-pos"], 0]
    assert "L1 MLP 1" in by_u and by_u["L1 MLP 1"].expr == ["<", ["cur-pos"], 4]
    prog = shrdlu.Program(
        arch="hybrid", n=T, vocab=V, out=V, readout="all", bidirectional=False, ape=False,
        body=[["define", nm, ex] for nm, ex, _, _ in stream_exprs] + [["vec-of", ["c", "out"], 0.0]],
    )
    assert shrdlu.check_program(prog) == []


def test_bgdn_slow_ema_over_committed_upstream_streams_and_high_icc():
    """bGDN multislot lifter recovers slow `(ema dec upstream)` and high-ICC document topic token cluster EMAs."""
    from tga_algzoo.decompile.lifters.bgdn import _lift_bgdn_multislot_kv, _sim_ema_decay

    rng = np.random.default_rng(602)
    B, vs, T, d, V = 48, 32, 24, 16, 16
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)

    l0 = _make_bgdn_unit_layer(d, heads=1, head_dim=2, mlp_dim=2)
    l1 = _make_bgdn_unit_layer(d, heads=1, head_dim=2, mlp_dim=2)
    l1.ov[0, 0, 2] = rng.normal(0.0, 0.2, d).astype(np.float32)
    l1.ov[0, 1, 2] = rng.normal(0.0, 0.2, d).astype(np.float32)

    lst = asm.Listing(
        arch="bgdn", n=T, d=d, heads=1, head_dim=2, mlp_dim=2,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=[l0, l1], reads=reads,
    )
    # Build two document topics: even docs enriched in tokens {3, 4}, odd docs in {8, 9}
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    x_np[np.isin(x_np, [3, 4])] = 0
    for bi in range(0, B, 2):
        mask_t = rng.random(T) < 0.35
        x_np[bi, mask_t] = rng.choice([3, 4], size=int(mask_t.sum()))
    x_tr, x_va = x_np[:vs], x_np[vs:]

    up_sig = (x_np == 11).astype(np.float64)
    stream_info = {
        "feat_topic": {
            "kind": "bool",
            "act_tr": up_sig[:vs], "act_va": up_sig[vs:],
            "bool_tr": up_sig[:vs] > 0.5, "bool_va": up_sig[vs:] > 0.5,
            "layer": 0, "sublayer": "mlp", "write_dir": None,
        }
    }
    ov1 = np.zeros((B, T, 2), dtype=np.float32)
    ov1[:, :, 0] = _sim_ema_decay(0.92, up_sig).astype(np.float32) + 0.005 * rng.normal(size=(B, T)).astype(np.float32)
    ov1[:, :, 1] = _sim_ema_decay(0.92, np.isin(x_np, [3, 4]).astype(np.float64)).astype(np.float32) + 0.005 * rng.normal(size=(B, T)).astype(np.float32)
    alpha1 = np.full((B, T, 1), 0.92, dtype=np.float32)
    beta1 = np.full((B, T, 1), 0.3, dtype=np.float32)

    run = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L1 attn": torch.zeros((B, T, d)), "output": torch.zeros((B, T, d))},
        layers=[
            {"mixer": "bgdn", "ov": torch.zeros((B, T, 2)), "mlp": torch.zeros((B, T, 2))},
            {"mixer": "bgdn", "ov": torch.from_numpy(ov1), "alpha": torch.from_numpy(alpha1), "beta": torch.from_numpy(beta1), "mlp": torch.zeros((B, T, 2))},
        ],
        writes={}, units={},
    )
    stream_exprs: list = [("feat_topic", ["=", "in", 11], "feat", "tok 11")]
    added = _lift_bgdn_multislot_kv(
        lst, run, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=False, skip_local_causal=True),
        scores={"ov": np.ones((2, 1, 2)), "mlp": np.zeros((2, 2))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(1, 2), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={}, stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=[], circuits=[], used_names={"feat_topic"}, rho_out_tr=1.0,
    )
    by_u = {u.rstrip("+-"): c for c in added for u in c.units}
    assert "L1 OV 0.0" in by_u and by_u["L1 OV 0.0"].expr[0] == "ema" and "feat_topic" in repr(by_u["L1 OV 0.0"].expr)
    assert "L1 OV 0.1" in by_u and by_u["L1 OV 0.1"].expr[0] == "ema"
    assert by_u["L1 OV 0.0"].metrics["r2_va"] >= 0.85
    assert by_u["L1 OV 0.1"].metrics["r2_va"] >= 0.85


def test_btga_stopword_bos_sink_gated_induction():
    """`_detect_btga_induction_gating` discovers BOS-sink exclusion tokens directly from `A_tr` (zero string lists)."""
    from tga_algzoo.decompile.lifters.btga import _detect_btga_induction_gating
    from tga_algzoo.decompile.lifters.context import _lag_arr, _make_isin_lut
    from tga_algzoo.decompile.ledger.types import _in_set_expr

    rng = np.random.default_rng(603)
    vs, Bv, T, V = 24, 12, 16, 16
    x_tr = rng.integers(0, V, size=(vs, T), dtype=np.int64)
    x_va = rng.integers(0, V, size=(Bv, T), dtype=np.int64)
    # Plant repeated segments so both stopword token 0 and content tokens 3..15 have earlier matches
    x_tr[:, 8:14] = x_tr[:, 1:7]
    x_va[:, 8:14] = x_va[:, 1:7]
    x_tr[:, 2] = 0
    x_tr[:, 9] = 0
    x_tr[:, 5] = 0
    x_tr[:, 12] = 0
    prev1_tr, prev2_tr = _lag_arr(x_tr, 1), _lag_arr(x_tr, 2)
    prev1_va, prev2_va = _lag_arr(x_va, 1), _lag_arr(x_va, 2)
    tril = np.tril(np.ones((T, T), dtype=bool), k=-1)[None]
    ind_tr = (x_tr[:, :, None] == prev1_tr[:, None, :]) & (prev1_tr[:, None, :] >= 0) & tril
    ind_va = (x_va[:, :, None] == prev1_va[:, None, :]) & (prev1_va[:, None, :] >= 0) & tril
    has_tr, has_va = ind_tr.any(axis=-1), ind_va.any(axis=-1)

    A_tr = np.zeros((vs, T, T), dtype=np.float32)
    for b in range(vs):
        for t in range(T):
            if has_tr[b, t] and x_tr[b, t] != 0:
                s = int(np.flatnonzero(ind_tr[b, t])[-1])
                A_tr[b, t, s] = 0.90
                A_tr[b, t, 0] += 0.10
            else:
                A_tr[b, t, 0] = 1.0

    ex, _, _, _, _, mass, mode, sinks = _detect_btga_induction_gating(
        A_tr, x_tr, x_va, ind_tr, ind_va, has_tr, has_va,
        prev1_tr, prev2_tr, prev1_va, prev2_va, tril, ["cur-pos"],
        min_induction_mass=0.35, max_set_tokens=8,
        in_set_fn=lambda s, ts: _in_set_expr(s, ts),
        isin_lut=_make_isin_lut(V, x_tr, x_va),
    )
    assert mode == "bos-sink" and 0 in sinks and mass >= 0.80
    assert ex[0] == "if"


def test_btga_anchor_sink_head_lifting():
    """`_extract_anchor_sink_tokens` discovers non-BOS anchor key tokens directly from `A_h`."""
    from tga_algzoo.decompile.lifters.btga import _extract_anchor_sink_tokens

    rng = np.random.default_rng(604)
    vs, T, V = 24, 16, 16
    x_tr = rng.integers(1, V, size=(vs, T), dtype=np.int64)
    x_tr[:, 3] = 2
    x_tr[:, 9] = 2
    A_h = np.zeros((vs, T, T), dtype=np.float32)
    for b in range(vs):
        for t in range(T):
            ks = np.flatnonzero((x_tr[b, : t + 1] == 2) & (np.arange(t + 1) > 0))
            if ks.size > 0:
                A_h[b, t, ks[-1]] = 0.85
                A_h[b, t, 0] = 0.15
            else:
                A_h[b, t, 0] = 1.0
    anchors, anc_mass = _extract_anchor_sink_tokens(A_h, x_tr, causal=True, max_tokens=6)
    assert 2 in anchors and anc_mass >= 0.50


def test_rlens_draft_confidence_margin_and_midlate_layer_refinement():
    """`_lift_rlens_draft_refinement` lifts mid-late `r-confidence` rules conditioned on `draft-margin`."""
    from tga_algzoo.decompile.lifters.routers import _lift_rlens_draft_refinement

    rng = np.random.default_rng(605)
    B, vs, T, d, V = 48, 32, 8, 16, 16
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)
    l0 = _make_bgdn_unit_layer(d, 1, 2, 2)
    l1 = _make_btga_unit_layer(d, 1, 2, 2)
    l1.mlp[0, 2] = np.zeros(d, dtype=np.float32)
    l1.mlp[0, 2, 12] = 2.0  # sharp W_U vote on token 12

    lst = asm.Listing(
        arch="hybrid", n=T, d=d, heads=1, head_dim=2, mlp_dim=2,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=[l0, l1], reads=reads,
    )
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    draft_top1 = rng.integers(0, 8, size=(B, T), dtype=np.int64)
    hi_m = rng.random((B, T)) < 0.35
    draft_margin = np.where(hi_m, 3.5, 0.2).astype(np.float32)
    mlp1 = np.zeros((B, T, 2), dtype=np.float32)
    mlp1[:, :, 0] = np.where(hi_m, 4.0, 0.0) + 0.02 * rng.normal(size=(B, T)).astype(np.float32)
    run = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L1 mlp": torch.zeros((B, T, d)), "output": torch.zeros((B, T, d))},
        layers=[
            {"mixer": "bgdn", "ov": torch.zeros((B, T, 2)), "mlp": torch.zeros((B, T, 2))},
            {"mixer": "btga", "ov": torch.zeros((B, T, 2)), "mlp": torch.from_numpy(mlp1)},
        ],
        writes={}, units={},
    )
    added = _lift_rlens_draft_refinement(
        lst, run, x_np[:vs], x_np[vs:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=False, skip_local_causal=True),
        scores={"ov": np.zeros((2, 1, 2)), "mlp": np.ones((2, 2))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(1, 2), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, stream_info={}, refine_rules=[], circuits=[], used_names=set(),
        rho_out_tr=1.0,
        layer_draft_top1=lambda _l, _s: draft_top1,
        layer_draft_margin=lambda _l, _s: draft_margin,
    )
    assert any(c.kind == "r-confidence" and "draft-margin" in repr(c.expr) for c in added)


def test_wider_upstream_conjunction_and_multibranch_union_lifting():
    """Per-unit upstream matching lifts 2-stream conjunction, lag-1 x upstream, and 3-branch multi-branch unions."""
    from tga_algzoo.decompile.lifters.mlp import _lift_split_swiglu_circuits

    rng = np.random.default_rng(606)
    B, vs, T, d, V = 48, 32, 16, 20, 20
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)

    l1 = _make_btga_unit_layer(d, heads=1, head_dim=2, mlp_dim=3)
    for m in range(3):
        l1.mlp[m, :, :] = rng.normal(0.0, 0.15, (3, d)).astype(np.float32)
    l1.mlp[2, 0, 15] = 3.5
    l1.mlp[2, 0, 17] = 3.5

    lst = asm.Listing(
        arch="hybrid", n=T, d=d, heads=1, head_dim=2, mlp_dim=3,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=[_make_bgdn_unit_layer(d, 1, 2, 2), l1], reads=reads,
    )
    x_np = rng.integers(2, V, size=(B, T), dtype=np.int64)
    x_np[rng.random((B, T)) < 0.25] = 1
    x_tr, x_va = x_np[:vs], x_np[vs:]
    prev1_all = np.concatenate([np.full((B, 1), -1, dtype=np.int64), x_np[:, :-1]], axis=1)

    stream_info: dict = {}
    stream_exprs: list = []
    used_names: set = set()
    for di in range(16):
        sn = f"d_up_{di}"
        used_names.add(sn)
        bm = rng.random((B, T)) < 0.15
        stream_info[sn] = {
            "kind": "bool", "act_tr": bm[:vs].astype(np.float64), "act_va": bm[vs:].astype(np.float64),
            "bool_tr": bm[:vs], "bool_va": bm[vs:], "gloss": sn, "layer": 0, "sublayer": "mlp", "write_dir": None,
        }
    s_noun = np.isin(x_np, [5, 6, 7, 8])
    s_plur = np.isin(x_np, [7, 8, 9, 10])
    for sn, bm, ex_s in (
        ("s_noun", s_noun, ["in?", "in", ["vec", 5, 6, 7, 8]]),
        ("s_plur", s_plur, ["in?", "in", ["vec", 7, 8, 9, 10]]),
    ):
        used_names.add(sn)
        stream_info[sn] = {
            "kind": "bool", "act_tr": bm[:vs].astype(np.float64), "act_va": bm[vs:].astype(np.float64),
            "bool_tr": bm[:vs], "bool_va": bm[vs:], "gloss": sn, "layer": 0, "sublayer": "mlp", "write_dir": None,
        }
        stream_exprs.append((sn, ex_s, "feat", sn))

    mlp1_np = np.zeros((B, T, 3), dtype=np.float32)
    mlp1_np[:, :, 0] = 5.0 * (s_noun & s_plur).astype(np.float32) + 0.05 * rng.normal(size=(B, T)).astype(np.float32)
    mlp1_np[:, :, 1] = 5.0 * ((prev1_all == 1) & s_noun).astype(np.float32) + 0.05 * rng.normal(size=(B, T)).astype(np.float32)
    m_3br = (x_np == 15) | (prev1_all == 16) | (x_np == 17)
    mlp1_np[:, :, 2] = 5.0 * m_3br.astype(np.float32) + 0.05 * rng.normal(size=(B, T)).astype(np.float32)

    base_run = interp.Run(
        logits=torch.zeros((B, T, V), dtype=torch.float32),
        resid={"L0 attn": torch.zeros((B, T, d)), "L1 mlp": torch.zeros((B, T, d)), "output": torch.zeros((B, T, d))},
        layers=[
            {"mixer": "bgdn", "ov": torch.zeros((B, T, 2)), "mlp": torch.zeros((B, T, 2))},
            {"mixer": "btga", "ov": torch.zeros((B, T, 2)), "mlp": torch.from_numpy(mlp1_np)},
        ],
        writes={}, units={},
    )
    scores = {"ov": np.zeros((2, 1, 2), dtype=np.float64), "mlp": np.ones((2, 3), dtype=np.float64)}
    added = _lift_split_swiglu_circuits(
        lst, base_run, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=True),
        scores=scores, W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(1, 2), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={}, stream_info=stream_info,
        stream_exprs=stream_exprs, combine_rules=[], refine_rules=[], circuits=[],
        used_names=used_names, rho_out_tr=1.0, include_single_factor=True,
    )
    by_u = {u.rstrip("+-"): c for c in added for u in c.units}
    assert "L1 MLP 0" in by_u and "s_noun" in repr(by_u["L1 MLP 0"].expr) and "s_plur" in repr(by_u["L1 MLP 0"].expr)
    assert "L1 MLP 1" in by_u and "s_noun" in repr(by_u["L1 MLP 1"].expr) and "prev" in repr(by_u["L1 MLP 1"].expr)
    assert "L1 MLP 2" in by_u and by_u["L1 MLP 2"].metrics["r2_va"] >= 0.70
    assert "or" in repr(by_u["L1 MLP 2"].expr)
    for c_it in added:
        assert c_it.expr_dof < c_it.bank_dof

    body: list = [["define", nm, ex] for nm, ex, _, _ in stream_exprs] + [["vec-of", ["c", "out"], 0.0]]
    prog = shrdlu.Program(arch="hybrid", n=T, vocab=V, out=V, readout="all", bidirectional=False, ape=False, body=body)
    assert shrdlu.check_program(prog) == []
    ev = shrdlu.eval_program(prog, torch.from_numpy(x_va))
    assert ev.value.data.shape == (x_va.shape[0], T, V)


def test_audit_fix_2b_r_confidence_readout_last_and_shared_io_draft_cache():
    """Regressions (Item 1): `r-confidence` handles `readout='last'` (`Tq=1` MLP + `Tq=T` OV) without IndexError
    using float32 GEMM, and `_lift_dual_lens_pass` exports `draft_top1_cache` into `shared_io`."""
    from tga_algzoo.decompile.dual_lens import _lift_dual_lens_pass
    from tga_algzoo.decompile.lifters.routers import _lift_rlens_draft_refinement

    rng = np.random.default_rng(701)
    B, vs, T, d, V = 48, 32, 6, 16, 16
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)

    l0 = _make_bgdn_unit_layer(d, heads=1, head_dim=2, mlp_dim=2)
    l1 = _make_btga_unit_layer(d, heads=1, head_dim=2, mlp_dim=2)
    l1.mlp[0, 2] = np.zeros(d, dtype=np.float32)
    l1.mlp[0, 2, :8] = 0.25
    l1.ov[0, 0, 2] = np.zeros(d, dtype=np.float32)
    l1.ov[0, 0, 2, :8] = 0.25

    lst = asm.Listing(
        arch="hybrid", n=T, d=d, heads=1, head_dim=2, mlp_dim=2,
        vocab=V, out=V, readout="last", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=[l0, l1], reads=reads,
    )
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    x_tr, x_va = x_np[:vs], x_np[vs:]

    hi_conf = np.zeros((B, 1), dtype=bool)
    hi_conf[::2, 0] = True
    draft_top1 = rng.integers(0, 8, size=(B, 1), dtype=np.int64)
    draft_margin = np.where(hi_conf, 3.0, 0.2).astype(np.float32)

    # MLP at L1 has `Tq=1` (`readout="last"`), while OV at L1 has `Tq=T` (`6`) — previously crashed `au_tr[cm_tr]`!
    mlp1_np = np.zeros((B, 1, 2), dtype=np.float32)
    mlp1_np[:, :, 0] = np.where(hi_conf, 4.0, 0.0) + 0.02 * rng.normal(size=(B, 1)).astype(np.float32)
    ov1_np = np.zeros((B, T, 2), dtype=np.float32)
    ov1_np[:, -1:, 0] = np.where(hi_conf, 4.0, 0.0) + 0.02 * rng.normal(size=(B, 1)).astype(np.float32)

    r_out = np.ones((B, 1, d), dtype=np.float32) * 0.2
    for b_i in range(B):
        r_out[b_i, 0, draft_top1[b_i, 0]] += 1.0
    base_run = interp.Run(
        logits=torch.zeros((B, V), dtype=torch.float32),
        resid={
            "L0 attn": torch.zeros((B, T, d)),
            "L1 attn": torch.zeros((B, T, d)),
            "L1 mlp": torch.zeros((B, 1, d)),
            "output": torch.from_numpy(r_out),
        },
        layers=[
            {"mixer": "bgdn", "ov": torch.zeros((B, T, 2)), "mlp": torch.zeros((B, T, 2))},
            {"mixer": "btga", "ov": torch.from_numpy(ov1_np), "mlp": torch.from_numpy(mlp1_np)},
        ],
        writes={}, units={},
    )
    scores = {"ov": np.ones((2, 1, 2), dtype=np.float64), "mlp": np.ones((2, 2), dtype=np.float64)}
    causal_calls: list[dict[str, tuple[int, ...]]] = []

    def _mock_kl_on_off(mask_va_in, ablate=None):
        if ablate:
            causal_calls.append({k: tuple(v.shape) for k, v in ablate.items()})
        return 0.25, 0.01

    added = _lift_rlens_draft_refinement(
        lst, base_run, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=False, skip_local_causal=False, verify_subcircuit=False),
        scores=scores, W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(1, 2), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, stream_info={}, refine_rules=[], circuits=[], used_names=set(),
        rho_out_tr=1.0,
        val_kl_on_off=_mock_kl_on_off,
        layer_draft_top1=lambda _l, _s: draft_top1,
        layer_draft_margin=lambda _l, _s: draft_margin,
    )
    assert any(c.kind == "r-confidence" for c in added)
    assert causal_calls, "causal check should run cleanly on readout='last' without IndexError"

    # Also verify `shared_io["draft_top1_cache"]` is exported with `(l, site)` keys + weakref run guard
    lst_sm = _make_heterogeneous_routed_listing(seed=19)
    x_sm = torch.randint(0, 32, (12, 8))
    run_sm = asm.interpret(lst_sm, x_sm, dtype=torch.float32)
    sc_sm = relp.relp_attribution(lst_sm, x_sm, dtype=torch.float32)
    sio: dict = {}
    _lift_dual_lens_pass(
        lst_sm, x_sm,
        cfg=DecompileConfig(top_k_qk_heads=2, top_k_btga_heads=2, top_k_mlp_units=8, skip_local_causal=True),
        dev=torch.device("cpu"), dt=torch.float32,
        scores=sc_sm, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
        base_run=run_sm, shared_io=sio,
    )
    assert "draft_top1_cache" in sio and len(sio["draft_top1_cache"]) > 0
    assert callable(sio.get("_draft_cache_run_ref")) and sio["_draft_cache_run_ref"]() is run_sm
    for k_dt, v_dt in sio["draft_top1_cache"].items():
        assert isinstance(k_dt, tuple) and len(k_dt) == 2 and isinstance(k_dt[0], int) and k_dt[1] in ("attn", "mlp")
        assert isinstance(v_dt, np.ndarray) and v_dt.shape == (12, 8)


def test_audit_fix_2b_induction_channel_purity_filter():
    """Regression (Item 2): `_filter_pure_induction_channels` keeps pure induction channels and frees BOS-sink channels."""
    from tga_algzoo.decompile.dual_lens import _filter_pure_induction_channels

    rng = np.random.default_rng(702)
    vs, T, D = 24, 32, 12
    eff_has_ind = np.zeros((vs, T), dtype=bool)
    eff_has_ind[:, 10:15] = True

    ov_tr_h = np.zeros((vs, T, D), dtype=np.float64)
    for c in range(6):
        ov_tr_h[:, :, c] = np.where(eff_has_ind, 3.0 + 0.1 * rng.normal(size=(vs, T)), 0.1 * rng.normal(size=(vs, T)))
    for c in range(6, 12):
        ov_tr_h[:, :, c] = np.where(eff_has_ind, 1.5, 1.8) + 0.2 * rng.normal(size=(vs, T))

    pure = _filter_pure_induction_channels(list(range(D)), ov_tr_h, eff_has_ind)
    assert pure == [0, 1, 2, 3, 4, 5]

    dense_mask = np.zeros((vs, T), dtype=bool)
    dense_mask[:, :20] = True
    ov_const = np.ones((vs, T, 2), dtype=np.float64)
    assert _filter_pure_induction_channels([0, 1], ov_const, dense_mask) == []


def test_audit_fix_2b_ast_hygiene_cond_shadowing_and_commutativity():
    """Regressions (Item 3): strictly boolean `cond` predicates, zero shadowed `cond` branches,
    canonical commutative `and`/`or`, and train-only `use_or_union` selection."""
    from tga_algzoo.decompile.lifters.context import (
        _canon_comm_desc,
        _materialize_bool_desc,
        _prune_shadowed_cond_branches,
    )
    from tga_algzoo.decompile.lifters.mlp import _lift_polysemantic_branches
    from tga_algzoo.decompile.ledger.types import _in_set_expr

    in_set = lambda s, tids: _in_set_expr(s, tids)

    d_if0 = ("if0", ("seed", 0, "feat", True), ("cont", "bipolar", -1))
    pred_ex = _materialize_bool_desc(d_if0, in_set)
    assert pred_ex == ["and", "feat", ["<", "bipolar", -0.5]]
    assert pred_ex[0] != "if"
    prog = shrdlu.Program(
        arch="hybrid", n=6, vocab=8, out=8, readout="all", bidirectional=False, ape=False,
        body=[
            ["define", "feat", ["=", "in", 1]],
            ["define", "bipolar", ["cond", [["=", "in", 2], 1], [["=", "in", 3], 2], ["else", 0]]],
            ["define", "out_c", ["cond", [pred_ex, 1], ["else", 0]]],
            ["vec-of", ["c", "out"], 0.0],
        ],
    )
    assert shrdlu.check_program(prog) == []

    x_tr = np.array([[1, 2, 3, 4, 5, 6], [3, 2, 1, 4, 3, 0]], dtype=np.int64)
    descs = [
        ("tok", 0, (1, 2, 3)),
        ("tok", 0, (3,)),
        ("tok", 0, (3, 4)),
    ]
    masks = [np.isin(x_tr, d[2]) for d in descs]
    pruned = _prune_shadowed_cond_branches(descs, masks, x_tr_lags={0: x_tr})
    assert len(pruned) == 2
    assert pruned[0][1] == ("tok", 0, (1, 2, 3))
    assert pruned[1][1] == ("tok", 0, (4,))

    da = ("seed", 0, "feat-at", True)
    db = ("seed", 0, "feat-b-at", True)
    dtok = ("tok", 1, (5,))
    assert _canon_comm_desc("and", da, db) == _canon_comm_desc("and", db, da)
    assert _canon_comm_desc("or", da, db) == _canon_comm_desc("or", db, da)
    assert _canon_comm_desc("and", da, dtok) == _canon_comm_desc("and", dtok, da)

    # No val-split peeking in `_lift_polysemantic_branches`: perturbing `a_va` cannot flip `use_or` vs `poly-branch`
    rng = np.random.default_rng(703)
    B, vs, T, d, V = 48, 32, 16, 16, 16
    embed = np.eye(V, d, dtype=np.float32)
    l0 = _make_bgdn_unit_layer(d, 1, 2, 2)
    l1 = _make_btga_unit_layer(d, 1, 2, 1)
    l1.mlp[0, 0, 2] = 4.0
    l1.mlp[0, 0, 5] = 4.0
    l1.mlp[0, 2] = rng.normal(0.0, 0.2, d).astype(np.float32)
    lst = asm.Listing(
        arch="hybrid", n=T, d=d, heads=1, head_dim=2, mlp_dim=1,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=[l0, l1], reads=embed.copy(),
    )
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    x_np[x_np == 2] = 0
    x_np[x_np == 5] = 1
    m2 = rng.random((B, T)) < 0.03
    m5 = (~m2) & (rng.random((B, T)) < 0.03)
    x_np[m2] = 2
    x_np[m5] = 5
    mlp_a = np.zeros((B, T, 1), dtype=np.float32)
    mlp_a[:, :, 0] = np.where(m2, 2.0, np.where(m5, 9.0, 0.0)).astype(np.float32)
    mlp_b = mlp_a.copy()
    mlp_b[vs:, :, 0] = np.where(m2[vs:], 5.5, np.where(m5[vs:], 5.5, 0.0)).astype(np.float32)

    kinds_seen = []
    for mlp_arr in (mlp_a, mlp_b):
        run_p = interp.Run(
            logits=torch.zeros((B, T, V)),
            resid={"L1 mlp": torch.zeros((B, T, d))},
            layers=[
                {"mixer": "bgdn", "ov": torch.zeros((B, T, 2)), "mlp": torch.zeros((B, T, 2))},
                {"mixer": "btga", "ov": torch.zeros((B, T, 2)), "mlp": torch.from_numpy(mlp_arr)},
            ],
            writes={}, units={},
        )
        res_p = _lift_polysemantic_branches(
            lst, run_p, x_np[:vs], x_np[vs:],
            dev=torch.device("cpu"), dt=torch.float32,
            cfg=DecompileConfig(strict_dof=False, skip_local_causal=True),
            scores={"ov": np.zeros((2, 1, 2)), "mlp": np.ones((2, 1))},
            W_E_dt=torch.from_numpy(embed), rs_lenses=None,
            layer_range=(1, 2), claimed_ov=set(), claimed_mlp=set(),
            lifted_unit_dof={}, unit_to_stream={}, stream_info={}, stream_exprs=[],
            circuits=[], used_names=set(),
        )
        assert len(res_p) == 1
        kinds_seen.append(res_p[0].kind)
    assert kinds_seen[0] == kinds_seen[1] == "poly-branch"


def test_audit_fix_2b_randomized_eigh_and_linear_ema_parity():
    """Regressions (Item 4): randomized subspace iteration matches exact `eigh`, O(B*T) `lfilter` and
    chunked GPU EMA scan match naive exact recurrence, and `LiftContext.upstream_pool` slices without evicting."""
    from tga_algzoo.decompile.lifters.bgdn import _sim_accum_decay, _sim_ema_decay
    from tga_algzoo.decompile.lifters.context import (
        LiftContext,
        _chunked_ema_scan_torch,
        _rank_ema_upstream_streams,
        _top_eigvecs_subspace_iter,
    )

    gen = torch.Generator().manual_seed(704)
    d, r_proj = 96, 16
    Q_true, _ = torch.linalg.qr(torch.randn((d, d), generator=gen))
    # Realistic Gram covariance `Xc.T @ Xc` (squared singular values!)
    s_vals = torch.cat([torch.linspace(20.0, 4.0, r_proj), torch.linspace(0.8, 0.05, d - r_proj)]) ** 2
    G = (Q_true * s_vals.unsqueeze(0)) @ Q_true.T
    _, exact_vecs = torch.linalg.eigh(G)
    U_exact = exact_vecs[:, -r_proj:].flip(dims=[1])
    U_rand = _top_eigvecs_subspace_iter(G, r_proj, oversample=8, n_iter=3, seed=0)
    U_rand_2 = _top_eigvecs_subspace_iter(G, r_proj, oversample=8, n_iter=3, seed=0)
    assert torch.allclose(U_rand, U_rand_2), "subspace iteration must be deterministic"
    proj_err = float(torch.linalg.norm(U_rand @ U_rand.T - U_exact @ U_exact.T).item())
    assert proj_err < 1e-3, f"subspace mismatch: {proj_err}"
    assert torch.allclose(U_rand.T @ U_rand, torch.eye(r_proj), atol=1e-4)

    rng = np.random.default_rng(705)
    B_e, T_e, D_e = 4, 150, 5
    x_2d = rng.standard_normal((B_e, T_e)).astype(np.float64)
    x_3d = rng.standard_normal((B_e, T_e, D_e)).astype(np.float64)

    def _naive_accum(a: float, arr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr, dtype=np.float64)
        out[..., 0] = arr[..., 0]
        for t in range(1, arr.shape[-1]):
            out[..., t] = a * out[..., t - 1] + arr[..., t]
        return out

    for dec in (0.0, 0.5, 0.92, 0.99, 1.0):
        ref_2d = _naive_accum(dec, x_2d)
        got_2d = _sim_accum_decay(dec, x_2d)
        assert np.allclose(got_2d, ref_2d, atol=1e-11, rtol=1e-11), f"lfilter accum mismatch at dec={dec}"
        got_ema = _sim_ema_decay(dec, x_2d)
        assert np.allclose(got_ema, (1.0 - dec) * ref_2d, atol=1e-11, rtol=1e-11), f"lfilter ema mismatch at dec={dec}"

        t_2d = _chunked_ema_scan_torch(
            torch.from_numpy(x_2d.astype(np.float32)), dec, time_dim=-1, scale_one_minus_a=False, chunk=64,
        ).numpy()
        assert np.allclose(t_2d, ref_2d, atol=1e-3, rtol=1e-4), f"chunked 2D mismatch at dec={dec}"

        ref_3d = np.moveaxis(_naive_accum(dec, np.moveaxis(x_3d, 1, -1)), -1, 1) * (1.0 - dec)
        t_3d = _chunked_ema_scan_torch(
            torch.from_numpy(x_3d.astype(np.float32)), dec, time_dim=1, scale_one_minus_a=True, chunk=64,
        ).numpy()
        assert np.allclose(t_3d, ref_3d, atol=1e-3, rtol=1e-4), f"chunked 3D mismatch at dec={dec}"

    lst_c = _make_heterogeneous_routed_listing(seed=23)
    x_c = torch.randint(0, 32, (8, 16))
    run_c = asm.interpret(lst_c, x_c, dtype=torch.float32)
    lctx = LiftContext(
        lst_c, run_c, 4, torch.device("cpu"), torch.float32,
        torch.from_numpy(lst_c.embed), None,
        lambda li, ka: run_c.layers[li][ka].detach().float().cpu().numpy(),
        x_tr=x_c[:4].numpy(),
    )
    stream_info: dict = {}
    for si in range(30):
        arr = rng.standard_normal((4, 16)).astype(np.float64)
        stream_info[f"s{si}"] = {
            "kind": "real", "act_tr": arr, "act_va": arr,
            "bool_tr": arr > 0, "bool_va": arr > 0,
            "layer": 0, "sublayer": "mlp",
            "write_dir": rng.standard_normal(lst_c.d).astype(np.float32),
        }
    p_big = lctx.upstream_pool(stream_info, 1, "attn", (4, 16), max_pool=24)
    assert len(p_big["pool"]) == 24
    p_small = lctx.upstream_pool(stream_info, 1, "attn", (4, 16), max_pool=10)
    assert len(p_small["pool"]) == 10
    assert [x[1] for x in p_small["pool"]] == [x[1] for x in p_big["pool"][:10]]
    assert (1, "attn", 30, "cpu", 24) in lctx._upstream_pool_cache

    a_h0 = rng.standard_normal((4 * 16, 4)).astype(np.float32)
    a_h1 = rng.standard_normal((4 * 16, 4)).astype(np.float32)
    r0 = _rank_ema_upstream_streams(stream_info, 1, "attn", (4, 16), [0.9], a_tr_mat=a_h0, max_k=8, max_pool=20, lift_ctx=lctx)
    assert len(r0) == 8 and len(lctx._ema_scan_cache) == 1
    first_scan_obj = next(iter(lctx._ema_scan_cache.values()))
    r1 = _rank_ema_upstream_streams(stream_info, 1, "attn", (4, 16), [0.9], a_tr_mat=a_h1, max_k=8, max_pool=20, lift_ctx=lctx)
    assert len(r1) == 8 and len(lctx._ema_scan_cache) == 1
    assert next(iter(lctx._ema_scan_cache.values())) is first_scan_obj


def test_audit_fix_2b_bgdn_head_reset_trigger_lifting():
    """Regression (Item 5): head-shared `bGDN` state-reset triggers from `a_read`/`b_read` S-lens peaks
    lift `(since (in? in reset_toks))` and `(latch~ (if (in? in reset_toks) 1.0 0.0) v)` with held-out R² gating."""
    from tga_algzoo.decompile.lifters.bgdn import (
        _extract_head_reset_triggers,
        _lift_bgdn_multislot_kv,
        _sim_latch_val,
        _sim_reset_count,
    )
    from tga_algzoo.decompile.lifters.context import _build_token_index, _make_isin_lut

    rng = np.random.default_rng(706)
    B, vs, T, d, V = 48, 32, 24, 16, 16
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)

    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    x_np[(x_np == 2) | (x_np == 5)] = 0
    rst_m = rng.random((B, T)) < 0.12
    x_np[rst_m] = rng.choice([2, 5], size=int(rst_m.sum()))
    x_tr, x_va = x_np[:vs], x_np[vs:]

    alpha_h = np.where(rst_m, 0.05, 0.92).astype(np.float64)
    beta_h = np.where(rst_m, 1.45, 0.25).astype(np.float64)
    pmap0 = _build_token_index(x_tr)
    lut = _make_isin_lut(V, x_tr, x_va)
    trigs = _extract_head_reset_triggers(
        alpha_h[:vs], beta_h[:vs],
        ([2, 5, 7], []), ([2, 5, 9], []),
        x_tr, pmap0, lut, max_tokens=8,
    )
    assert trigs and set(trigs[0][1]) == {2, 5}

    ly0 = _make_bgdn_unit_layer(d, heads=1, head_dim=2, mlp_dim=2)
    ly0.q[0, :, :] = rng.normal(0.0, 0.5, (2, d)).astype(np.float32)
    ly0.k[0, :, :] = rng.normal(0.0, 0.5, (2, d)).astype(np.float32)
    ly0.a_read[0, :] = 0.0
    ly0.a_read[0, 2] = 5.0
    ly0.a_read[0, 5] = 5.0
    ly0.b_read[0, :] = 0.0
    ly0.b_read[0, 2] = 5.0
    ly0.b_read[0, 5] = 5.0
    ly0.ov[0, 1, 1, :] = 0.0
    ly0.ov[0, 1, 1, 7] = 5.0
    ly0.ov[0, 0, 2] = rng.normal(0.0, 0.2, d).astype(np.float32)
    ly0.ov[0, 1, 2] = rng.normal(0.0, 0.2, d).astype(np.float32)
    ly0.v_conv[:, :, :] = 0.0
    ly0.v_conv[:, :, -1] = 1.0
    ly0.v_conv[0, 1, :] = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    for b_i in range(B):
        for t_i in range(1, T):
            if rst_m[b_i, t_i] and (b_i + t_i) % 2 == 0:
                x_np[b_i, t_i - 1] = 7
    prev1 = np.concatenate([np.full((B, 1), -1, dtype=np.int64), x_np[:, :-1]], axis=1)
    rst_m = np.isin(x_np, [2, 5])
    x_tr, x_va = x_np[:vs], x_np[vs:]
    v_tok7 = (prev1 == 7).astype(np.float64)

    ov0 = np.zeros((B, T, 2), dtype=np.float32)
    ov0[:, :, 0] = _sim_reset_count(rst_m).astype(np.float32) + 0.02 * rng.normal(size=(B, T)).astype(np.float32)
    ov0[:, :, 1] = _sim_latch_val(rst_m, v_tok7)[0].astype(np.float32) + 0.02 * rng.normal(size=(B, T)).astype(np.float32)
    alpha_t = np.where(rst_m, 0.05, 0.92).astype(np.float32)[:, :, None]
    beta_t = np.where(rst_m, 1.45, 0.25).astype(np.float32)[:, :, None]

    lst = asm.Listing(
        arch="bgdn", n=T, d=d, heads=1, head_dim=2, mlp_dim=2,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=[ly0], reads=reads,
    )
    base_run = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L0 attn": torch.from_numpy(embed[x_np]), "output": torch.zeros((B, T, d))},
        layers=[{
            "mixer": "bgdn",
            "ov": torch.from_numpy(ov0),
            "alpha": torch.from_numpy(alpha_t),
            "beta": torch.from_numpy(beta_t),
            "mlp": torch.zeros((B, T, 2)),
        }],
        writes={}, units={},
    )
    stream_exprs: list = []
    added = _lift_bgdn_multislot_kv(
        lst, base_run, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=False, skip_local_causal=True),
        scores={"ov": np.ones((1, 1, 2)), "mlp": np.zeros((1, 2))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(0, 1), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={}, stream_info={}, stream_exprs=stream_exprs,
        combine_rules=[], circuits=[], used_names=set(), rho_out_tr=1.0,
    )
    by_u = {u.rstrip("+-"): c for c in added for u in c.units}
    assert "L0 OV 0.0" in by_u and by_u["L0 OV 0.0"].expr[0] == "since"
    assert "L0 OV 0.1" in by_u and by_u["L0 OV 0.1"].expr[0] == "latch~"
    assert by_u["L0 OV 0.0"].metrics["r2_va"] >= 0.90
    assert by_u["L0 OV 0.1"].metrics["r2_va"] >= 0.90

    body: list = [["define", nm, ex] for nm, ex, _, _ in stream_exprs] + [["vec-of", ["c", "out"], 0.0]]
    prog = shrdlu.Program(arch="bgdn", n=T, vocab=V, out=V, readout="all", bidirectional=False, ape=False, body=body)
    assert shrdlu.check_program(prog) == []


def test_wave2d_a3a_bos_anchor_pre_peel_and_tge1_rank_preservation():
    """[A3a] BOS-dedicated MLP/OV units (`E[t=0]/E[t>=1] >= 25`) pre-peel into zero-DOF `(= (cur-pos) 0)` banks
    (`mlp-pos`/`bgdn-pos`, `r2_va >= 0.70`), and `t >= 1` SVD/clustering preserves late-layer rank."""
    from tga_algzoo.decompile.lifters.mlp import _lift_bos_anchor_banks, _lift_subspace_coop_banks

    rng = np.random.default_rng(811)
    B, vs, T, d, V = 48, 32, 16, 16, 16
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)

    l0 = _make_bgdn_unit_layer(d, heads=1, head_dim=2, mlp_dim=2)
    l1 = _make_btga_unit_layer(d, heads=1, head_dim=2, mlp_dim=6)
    l0.ov[0, 0, 2] = rng.normal(0.0, 0.2, d).astype(np.float32)
    for m in range(6):
        l1.mlp[m, :, :] = rng.normal(0.0, 0.2, (3, d)).astype(np.float32)
    # Units 4, 5 read token 3 strongly
    l1.mlp[4, 0, 3] = 3.0
    l1.mlp[5, 0, 3] = 3.0

    lst = asm.Listing(
        arch="hybrid", n=T, d=d, heads=1, head_dim=2, mlp_dim=6,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=[l0, l1], reads=reads,
    )
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    x_np[:, 4] = 3
    x_np[:, 10] = 3
    x_tr, x_va = x_np[:vs], x_np[vs:]

    # L0 OV 0.0 is BOS-dedicated (`+50` at t=0, noise 0.02 at t>=1)
    ov0 = np.zeros((B, T, 2), dtype=np.float32)
    ov0[:, 0, 0] = 50.0 + 0.1 * rng.normal(size=B).astype(np.float32)
    ov0[:, 1:, 0] = 0.02 * rng.normal(size=(B, T - 1)).astype(np.float32)

    # L1 MLP 0..3 are BOS-dedicated (`+410` at t=0, noise 0.02 at t>=1 -> ratio >> 25)
    # L1 MLP 4, 5 fire cooperatively on `in == 3` for `t >= 1`, PLUS a mild +5 transient at `t=0`
    # (ratio ~ 15 < 25 so NOT BOS-dedicated, yet big enough to distort naive `t >= 0` SVD if `t=0` weren't excluded!)
    mlp1 = np.zeros((B, T, 6), dtype=np.float32)
    for m in range(4):
        mlp1[:, 0, m] = 410.0 + rng.normal(0.0, 1.0, size=B).astype(np.float32)
        mlp1[:, 1:, m] = 0.02 * rng.normal(size=(B, T - 1)).astype(np.float32)
    m_tok3 = (x_np == 3).astype(np.float32)
    mlp1[:, :, 4] = 3.0 * m_tok3 + 0.05 * rng.normal(size=(B, T)).astype(np.float32)
    mlp1[:, :, 5] = 2.8 * m_tok3 + 0.05 * rng.normal(size=(B, T)).astype(np.float32)
    mlp1[:, 0, 4] = 5.0
    mlp1[:, 0, 5] = 5.0

    run = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L0 attn": torch.zeros((B, T, d)), "L1 mlp": torch.zeros((B, T, d)), "output": torch.zeros((B, T, d))},
        layers=[
            {"mixer": "bgdn", "ov": torch.from_numpy(ov0), "mlp": torch.zeros((B, T, 2))},
            {"mixer": "btga", "ov": torch.zeros((B, T, 2)), "mlp": torch.from_numpy(mlp1)},
        ],
        writes={}, units={},
    )
    scores = {"ov": np.ones((2, 1, 2), dtype=np.float64), "mlp": np.ones((2, 6), dtype=np.float64)}
    claimed_ov: set = set()
    claimed_mlp: set = set()
    stream_exprs: list = []
    circuits: list = []

    added = _lift_subspace_coop_banks(
        lst, run, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=True),
        scores=scores, W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(0, 2), claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof={}, unit_to_stream={}, stream_info={}, stream_exprs=stream_exprs,
        combine_rules=[], circuits=circuits, used_names=set(), rho_out_tr=1.0,
    )
    bos_mlp = [c for c in added if c.kind == "mlp-pos" and c.metrics.get("bos_anchor")]
    bos_ov = [c for c in added if c.kind == "bgdn-pos" and c.metrics.get("bos_anchor")]
    assert len(bos_mlp) == 1
    assert set(bos_mlp[0].units) == {"L1 MLP 0", "L1 MLP 1", "L1 MLP 2", "L1 MLP 3"}
    assert bos_mlp[0].expr == ["=", ["cur-pos"], 0] and bos_mlp[0].expr_dof == 0
    assert bos_mlp[0].metrics["r2_va"] >= 0.90
    assert len(bos_ov) == 1 and bos_ov[0].units == ["L0 OV 0.0"] and bos_ov[0].expr == ["=", ["cur-pos"], 0]

    # Cooperative t >= 1 bank for L1 MLP 4 & 5 MUST be recovered cleanly on `in == 3` despite t=0 transient!
    coop_t3 = [c for c in added if c.kind == "subspace-bank" and set(c.units) == {"L1 MLP 4", "L1 MLP 5"}]
    assert len(coop_t3) == 1 and coop_t3[0].expr == ["=", "in", 3] and coop_t3[0].metrics["r2_va"] >= 0.85

    # Verify legality on hybrid program AND that NoPE btga refuses `(cur-pos)` BOS peel
    prog = shrdlu.Program(
        arch="hybrid", n=T, vocab=V, out=V, readout="all", bidirectional=False, ape=False,
        body=[["define", nm, ex] for nm, ex, _, _ in stream_exprs] + [["vec-of", ["c", "out"], 0.0]],
    )
    assert shrdlu.check_program(prog) == []

    lst_nope_btga = asm.Listing(
        arch="btga", n=T, d=d, heads=1, head_dim=2, mlp_dim=6,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False,
        embed=embed, pos=None, layers=[l1, l1], reads=reads,
    )
    nope_bos = _lift_bos_anchor_banks(
        lst_nope_btga, run, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=True),
        scores=scores, W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(1, 2), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={}, stream_info={}, stream_exprs=[],
        combine_rules=[], circuits=[], used_names=set(), rho_out_tr=1.0,
    )
    assert nope_bos == []


def test_wave2d_a3b_radial_draft_margin_scale_temp_and_shuffled_control():
    """[A3b] Late radial/W_U-null MLP units lift as `r-confidence` `(* draft (if (< draft-margin tau) delta 0.0))`
    with internal-train-only `tau` selection and strict shuffled-margin control rejection."""
    from tga_algzoo.decompile.lifters.routers import _lift_rlens_draft_refinement

    rng = np.random.default_rng(812)
    B, vs, T, d, V = 64, 40, 12, 24, 16
    embed = np.zeros((V, d), dtype=np.float32)
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
        reads[t, t] = 1.0  # dims 16..23 are exact W_U-null-space!

    l0 = _make_bgdn_unit_layer(d, 1, 2, 2)
    l1 = _make_btga_unit_layer(d, 1, 2, 4)
    # L1 MLP 0..3 write into W_U-null-space + radial mean_r_out direction (dims 16..23)
    w_null = np.zeros(d, dtype=np.float32)
    w_null[16:20] = 0.5
    for m in range(4):
        l1.mlp[m, 0] = rng.normal(0.0, 0.2, d).astype(np.float32)
        l1.mlp[m, 1] = rng.normal(0.0, 0.2, d).astype(np.float32)
        l1.mlp[m, 2] = w_null + 0.02 * rng.normal(size=d).astype(np.float32)

    lst = asm.Listing(
        arch="hybrid", n=T, d=d, heads=1, head_dim=2, mlp_dim=4,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=[l0, l1], reads=reads,
    )
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    draft_top1 = rng.integers(0, V, size=(B, T), dtype=np.int64)
    # Continuous draft_margin with clear high-entropy regime (< 1.2) where radial units fire
    hi_ent = rng.random((B, T)) < 0.40
    draft_margin = np.where(hi_ent, rng.uniform(0.1, 0.9, size=(B, T)), rng.uniform(1.8, 3.8, size=(B, T))).astype(np.float32)

    # Units have moderate individual SNR (|r| ~ 0.65 -> coherent bank SNR much higher) + BOS spike at t=0
    mlp1 = np.zeros((B, T, 4), dtype=np.float32)
    for m in range(4):
        mlp1[:, :, m] = np.where(hi_ent, 2.5, 0.0) + rng.normal(0.0, 0.8, size=(B, T)).astype(np.float32)
    mlp1[:, 0, :] = 15.0  # t=0 spike must not distort t>=1 radial lifting!

    # Construct residual output `r_out` containing the radial MLP contribution
    r_base = np.zeros((B, T, d), dtype=np.float32)
    for b_i in range(B):
        for t_i in range(T):
            r_base[b_i, t_i, draft_top1[b_i, t_i]] = 1.5
    r_base[:, :, 16:20] += 0.4
    delta_true = np.einsum("btm,md->btd", mlp1, l1.mlp[:, 2])
    r_out = r_base + delta_true

    run = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L1 mlp": torch.zeros((B, T, d)), "output": torch.from_numpy(r_out)},
        layers=[
            {"mixer": "bgdn", "ov": torch.zeros((B, T, 2)), "mlp": torch.zeros((B, T, 2))},
            {"mixer": "btga", "ov": torch.zeros((B, T, 2)), "mlp": torch.from_numpy(mlp1)},
        ],
        writes={}, units={},
    )
    G_U = (reads.T @ reads).astype(np.float64)
    wu_rms = float(np.sqrt(np.trace(G_U) / d))

    # 1. Real held-out signal -> lifts compact radial `scale-temp` circuit
    added_a = _lift_rlens_draft_refinement(
        lst, run, x_np[:vs], x_np[vs:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=True, seed=0),
        scores={"ov": np.zeros((2, 1, 2)), "mlp": np.ones((2, 4))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(1, 2), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, stream_info={}, refine_rules=[], circuits=[], used_names=set(),
        rho_out_tr=1.0, G_U=G_U, wu_rms_col=wu_rms,
        layer_draft_top1=lambda _l, _s: draft_top1,
        layer_draft_margin=lambda _l, _s: draft_margin,
    )
    rad_c = [c for c in added_a if c.kind == "r-confidence" and c.metrics.get("action") == "radial-temp-scale"]
    assert len(rad_c) == 1
    assert rad_c[0].expr[0] == "*" and rad_c[0].expr[1] == "draft" and rad_c[0].expr[2][0] == "if"
    assert rad_c[0].expr[2][1][0] == "<" and rad_c[0].expr[2][1][1] == "draft-margin"
    assert rad_c[0].metrics["r2_va"] >= 0.25
    assert rad_c[0].metrics["r2_va"] >= rad_c[0].metrics["r2_va_shuf"] + 0.15
    assert len(rad_c[0].units) == 4
    tau_a = rad_c[0].metrics["margin_tau"]

    # 2. Zero val-split threshold leakage: shifting val margin quantiles (preserving hi_ent separation) cannot change `tau`!
    dm_va_pert = draft_margin.copy()
    dm_va_pert[vs:] = np.where(hi_ent[vs:], 0.2, 4.5).astype(np.float32)
    added_b = _lift_rlens_draft_refinement(
        lst, run, x_np[:vs], x_np[vs:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=True, seed=0),
        scores={"ov": np.zeros((2, 1, 2)), "mlp": np.ones((2, 4))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(1, 2), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, stream_info={}, refine_rules=[], circuits=[], used_names=set(),
        rho_out_tr=1.0, G_U=G_U, wu_rms_col=wu_rms,
        layer_draft_top1=lambda _l, _s: draft_top1,
        layer_draft_margin=lambda _l, _s: dm_va_pert,
    )
    rad_b = [c for c in added_b if c.kind == "r-confidence" and c.metrics.get("action") == "radial-temp-scale"]
    assert len(rad_b) == 1 and rad_b[0].metrics["margin_tau"] == tau_a

    # 3. Shuffled held-out margin -> strictly REJECTED!
    dm_shuf_va = draft_margin.copy()
    dm_shuf_va[vs:] = rng.permutation(dm_shuf_va[vs:].reshape(-1)).reshape(dm_shuf_va[vs:].shape)
    added_shuf = _lift_rlens_draft_refinement(
        lst, run, x_np[:vs], x_np[vs:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=True, seed=0),
        scores={"ov": np.zeros((2, 1, 2)), "mlp": np.ones((2, 4))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(1, 2), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, stream_info={}, refine_rules=[], circuits=[], used_names=set(),
        rho_out_tr=1.0, G_U=G_U, wu_rms_col=wu_rms,
        layer_draft_top1=lambda _l, _s: draft_top1,
        layer_draft_margin=lambda _l, _s: dm_shuf_va,
    )
    assert not any(c.kind == "r-confidence" for c in added_shuf)


def test_wave2d_a3c_r_space_write_cosine_clustering_in_subspace_coop_banks():
    """[A3c] `_lift_subspace_coop_banks` clusters late-layer output-convergent units via `|cos(W_o @ R_l.T)| >= 0.35`
    even when pairwise activation correlation `|C_act| < 0.15` and `ug_edges=[]`, lifting a joint R-space vote bank."""
    from tga_algzoo.decompile.lifters.mlp import _lift_subspace_coop_banks

    rng = np.random.default_rng(813)
    B, vs, T, d, V = 48, 32, 16, 16, 16
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)

    l0 = _make_bgdn_unit_layer(d, 1, 2, 2)
    l1 = _make_btga_unit_layer(d, 1, 2, 4)
    # All 4 late MLP units write strongly to the SAME R-space output direction (token 13), so `|cos(W_o)| > 0.90`!
    for m, tok_m in enumerate((2, 5, 7, 9)):
        l1.mlp[m, 0] = rng.normal(0.0, 0.15, d).astype(np.float32)
        l1.mlp[m, 1] = rng.normal(0.0, 0.15, d).astype(np.float32)
        l1.mlp[m, 0, tok_m] = 3.0
        l1.mlp[m, 2] = 0.05 * rng.normal(size=d).astype(np.float32)
        l1.mlp[m, 2, 13] = 2.0

    lst = asm.Listing(
        arch="hybrid", n=T, d=d, heads=1, head_dim=2, mlp_dim=4,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=[l0, l1], reads=reads,
    )
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    x_tr, x_va = x_np[:vs], x_np[vs:]

    # Units fire on DISJOINT tokens {2}, {5}, {7}, {9} -> pairwise |C_act| < 0.15 (missed by act-ball!)
    mlp1 = np.zeros((B, T, 4), dtype=np.float32)
    for m, tok_m in enumerate((2, 5, 7, 9)):
        mlp1[:, :, m] = 3.0 * (x_np == tok_m).astype(np.float32) + 0.03 * rng.normal(size=(B, T)).astype(np.float32)
    a0 = mlp1[:vs, 1:, 0].reshape(-1) - mlp1[:vs, 1:, 0].mean()
    a1 = mlp1[:vs, 1:, 1].reshape(-1) - mlp1[:vs, 1:, 1].mean()
    assert abs(float(np.dot(a0, a1) / (np.linalg.norm(a0) * np.linalg.norm(a1)))) < 0.20

    run = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L0 attn": torch.zeros((B, T, d)), "L1 mlp": torch.zeros((B, T, d)), "output": torch.zeros((B, T, d))},
        layers=[
            {"mixer": "bgdn", "ov": torch.zeros((B, T, 2)), "mlp": torch.zeros((B, T, 2))},
            {"mixer": "btga", "ov": torch.zeros((B, T, 2)), "mlp": torch.from_numpy(mlp1)},
        ],
        writes={}, units={},
    )
    stream_exprs: list = []
    combine_rules: list = []
    added = _lift_subspace_coop_banks(
        lst, run, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=True, min_wu_energy_frac=0.15),
        scores={"ov": np.zeros((2, 1, 2)), "mlp": np.ones((2, 4))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(1, 2), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={}, stream_info={}, stream_exprs=stream_exprs,
        combine_rules=combine_rules, circuits=[], used_names=set(), rho_out_tr=1.0,
        ug_edges=[],
    )
    rw_banks = [c for c in added if c.metrics.get("source") == "r-write-cos"]
    assert len(rw_banks) == 1
    assert set(rw_banks[0].units) == {"L1 MLP 0", "L1 MLP 1", "L1 MLP 2", "L1 MLP 3"}
    assert rw_banks[0].metrics["r2_va"] >= 0.85
    assert 13 in rw_banks[0].metrics["r_out"]
    assert rw_banks[0].score_expr is not None and len(combine_rules) == 1
    assert rw_banks[0].expr_dof < rw_banks[0].bank_dof

    prog = shrdlu.Program(
        arch="hybrid", n=T, vocab=V, out=V, readout="all", bidirectional=False, ape=False,
        body=[["define", nm, ex] for nm, ex, _, _ in stream_exprs] + [combine_rules[0][0]],
    )
    assert shrdlu.check_program(prog) == []


def test_wave2d_a2a_bgdn_gate_opre_bilinear_factoring():
    """[A2a] High-kurtosis bGDN OV channels (`kurt(ov) > 15` and `> 1.5 * kurt(o_pre)`) lift as factored
    `(if g_expr o_expr 0.0)` / `(and g_expr o_expr)` ONLY when product beats BOTH g-only and o_pre-only by >= +0.05."""
    from tga_algzoo.decompile.lifters.bgdn import _lift_bgdn_multislot_kv, _sim_ema_decay

    rng = np.random.default_rng(814)
    B, vs, T, d, V = 64, 40, 24, 16, 16
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)

    ly0 = _make_bgdn_unit_layer(d, heads=1, head_dim=3, mlp_dim=2)
    for c in range(3):
        ly0.ov[0, c, :, :] = rng.normal(0.0, 0.12, (3, d)).astype(np.float32)
    # Channel 0: gate on tok 2, state = slow EMA on {6, 7} -> `(if (= in 2) (ema ...) 0.0)`
    ly0.ov[0, 0, 0, 2] = 4.0
    ly0.ov[0, 0, 1, 6] = 4.0
    ly0.ov[0, 0, 1, 7] = 4.0
    # Channel 1: gate on tok 3, state = lag-1 tok 8 -> `(and (= in 3) (= (prev in 1) 8))`
    ly0.ov[0, 1, 0, 3] = 4.0
    ly0.ov[0, 1, 1, 8] = 4.0
    ly0.v_conv[0, 1, :] = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    # Channel 2 (negative anti-FM1 control): `ov ≈ g` (constant o_pre = 1.0), so product CANNOT beat g-only!
    ly0.ov[0, 2, 0, 4] = 4.0

    lst = asm.Listing(
        arch="bgdn", n=T, d=d, heads=1, head_dim=3, mlp_dim=2,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=[ly0], reads=reads,
    )
    # Keep token 2 & 3 rare (~5%) so g*o_pre has kurt > 20 while g and o_pre individually have much lower kurtosis
    x_np = rng.integers(5, V, size=(B, T), dtype=np.int64)
    m_g0 = rng.random((B, T)) < 0.05
    m_g1 = (~m_g0) & (rng.random((B, T)) < 0.08)
    m_g2 = (~m_g0) & (~m_g1) & (rng.random((B, T)) < 0.04)
    x_np[m_g0] = 2
    x_np[m_g1] = 3
    x_np[m_g2] = 4
    # Enrich half of documents in {6, 7} so EMA varies strongly across documents
    for bi in range(0, B, 2):
        enr = (~m_g0[bi]) & (~m_g1[bi]) & (~m_g2[bi]) & (rng.random(T) < 0.45)
        x_np[bi, enr] = rng.choice([6, 7], size=int(enr.sum()))
    prev1 = np.concatenate([np.full((B, 1), -1, dtype=np.int64), x_np[:, :-1]], axis=1)
    # Ensure enough (prev1 == 8) & (in == 3) hits in both splits
    for bi in range(B):
        t_pos = 5 + (bi % 12)
        x_np[bi, t_pos - 1] = 8
        x_np[bi, t_pos] = 3
    prev1 = np.concatenate([np.full((B, 1), -1, dtype=np.int64), x_np[:, :-1]], axis=1)

    g_arr = np.zeros((B, T, 3), dtype=np.float32)
    o_true = np.zeros((B, T, 3), dtype=np.float32)
    g_arr[:, :, 0] = np.where(x_np == 2, 0.92, 0.02) + rng.uniform(0.0, 0.01, size=(B, T)).astype(np.float32)
    o_true[:, :, 0] = _sim_ema_decay(0.88, np.isin(x_np, [6, 7]).astype(np.float64)).astype(np.float32) + 0.01 * rng.normal(size=(B, T)).astype(np.float32)
    g_arr[:, :, 1] = np.where(x_np == 3, 0.90, 0.02) + rng.uniform(0.0, 0.01, size=(B, T)).astype(np.float32)
    o_true[:, :, 1] = np.where(prev1 == 8, 2.0, 0.0).astype(np.float32) + 0.02 * rng.normal(size=(B, T)).astype(np.float32)
    g_arr[:, :, 2] = np.where(x_np == 4, 0.92, 0.02).astype(np.float32)
    o_true[:, :, 2] = 1.0 + 0.01 * rng.normal(size=(B, T)).astype(np.float32)
    ov_arr = (g_arr * o_true).astype(np.float32)

    alpha_t = np.full((B, T, 1), 0.88, dtype=np.float32)
    beta_t = np.full((B, T, 1), 0.30, dtype=np.float32)
    # Expose ONLY `"gate"` and `"ov"` (not `"o"`) to also test `o_pre = ov / clamp(g, 1e-3)` reconstruction!
    run = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L0 attn": torch.zeros((B, T, d)), "output": torch.zeros((B, T, d))},
        layers=[{
            "mixer": "bgdn",
            "gate": torch.from_numpy(g_arr),
            "ov": torch.from_numpy(ov_arr),
            "alpha": torch.from_numpy(alpha_t),
            "beta": torch.from_numpy(beta_t),
            "mlp": torch.zeros((B, T, 2)),
        }],
        writes={}, units={},
    )
    stream_exprs: list = []
    added = _lift_bgdn_multislot_kv(
        lst, run, x_np[:vs], x_np[vs:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=True),
        scores={"ov": np.ones((1, 1, 3)), "mlp": np.zeros((1, 2))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(0, 1), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={}, stream_info={}, stream_exprs=stream_exprs,
        combine_rules=[], circuits=[], used_names=set(), rho_out_tr=1.0,
    )
    by_u = {u.rstrip("+-"): c for c in added for u in c.units}
    # Channel 0: gated EMA `(if (= in 2) (ema ...) 0.0)`
    assert "L0 OV 0.0" in by_u and by_u["L0 OV 0.0"].expr[0] == "if"
    # Channel 1: bilinear conjunction `(and ...)` beating both g-only and o-only by >= +0.05!
    assert "L0 OV 0.1" in by_u and by_u["L0 OV 0.1"].kind == "bgdn-bilinear"
    assert by_u["L0 OV 0.1"].expr[0] == "and"
    m1 = by_u["L0 OV 0.1"].metrics
    assert m1["r2_va"] >= 0.70 and m1["r2_va"] >= max(m1["r2_g_only_va"], m1["r2_o_only_va"]) + 0.05
    # Channel 2 (g-only control): MUST NOT be lifted as `bgdn-bilinear`!
    assert not ("L0 OV 0.2" in by_u and by_u["L0 OV 0.2"].kind == "bgdn-bilinear")

    prog = shrdlu.Program(
        arch="bgdn", n=T, vocab=V, out=V, readout="all", bidirectional=False, ape=False,
        body=[["define", nm, ex] for nm, ex, _, _ in stream_exprs] + [["vec-of", ["c", "out"], 0.0]],
    )
    assert shrdlu.check_program(prog) == []


def test_wave2d_a2b_bgdn_slow_head_spectral_signed_ema_topic_lifting():
    """[A2b] Slow bGDN head (`rho_eff >= 0.85`, `ac1 >= 0.65`) lifts top SVD mode of `o_pre` (t >= 1)
    as signed `(ema rho (- (if (in? in S_pos) 1.0 0.0) (if (in? in S_neg) 1.0 0.0)))` with held-out `r2_va >= 0.25`."""
    from tga_algzoo.decompile.lifters.bgdn import _lift_bgdn_multislot_kv, _sim_ema_decay

    rng = np.random.default_rng(815)
    B, vs, T, d, V, D = 64, 40, 32, 16, 16, 6
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)

    ly0 = _make_bgdn_unit_layer(d, heads=1, head_dim=D, mlp_dim=2)
    for c in range(D):
        ly0.ov[0, c, :, :] = rng.normal(0.0, 0.12, (3, d)).astype(np.float32)
    # Cooperative 4-channel topic subspace aligned positively with {2, 3} and negatively with {8, 9}
    v_load = np.array([0.6, 0.5, -0.45, 0.42, 0.0, 0.0], dtype=np.float32)
    for c in range(4):
        ly0.ov[0, c, 1, 2] = 3.5 * float(v_load[c])
        ly0.ov[0, c, 1, 3] = 3.5 * float(v_load[c])
        ly0.ov[0, c, 1, 8] = -3.5 * float(v_load[c])
        ly0.ov[0, c, 1, 9] = -3.5 * float(v_load[c])

    lst = asm.Listing(
        arch="bgdn", n=T, d=d, heads=1, head_dim=D, mlp_dim=2,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=[ly0], reads=reads,
    )
    # Build two document regimes: topic A enriched in {2, 3}, topic B enriched in {8, 9}
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    x_np[np.isin(x_np, [2, 3, 8, 9])] = 0
    for bi in range(B):
        if bi % 2 == 0:
            m_a = rng.random(T) < 0.35
            x_np[bi, m_a] = rng.choice([2, 3], size=int(m_a.sum()))
        else:
            m_b = rng.random(T) < 0.35
            x_np[bi, m_b] = rng.choice([8, 9], size=int(m_b.sum()))

    step_signed = np.isin(x_np, [2, 3]).astype(np.float64) - np.isin(x_np, [8, 9]).astype(np.float64)
    z_topic = _sim_ema_decay(0.94, step_signed).astype(np.float32)

    # Embed `z_topic` across channels 0..3 of `o_pre` with per-channel orthogonal noise so single-channel SNR is lower
    # while SVD mode-0 cleanly recovers the signed EMA! Also inject a mild t=0 transient (ratio < 25, ignored by t>=1 SVD).
    o_pre = np.zeros((B, T, 1, D), dtype=np.float32)
    for c in range(4):
        o_pre[:, :, 0, c] = v_load[c] * z_topic + 0.08 * rng.normal(size=(B, T)).astype(np.float32)
        o_pre[:, 0, 0, c] = 0.5
    o_pre[:, :, 0, 4] = 0.05 * rng.normal(size=(B, T)).astype(np.float32)
    o_pre[:, :, 0, 5] = 0.05 * rng.normal(size=(B, T)).astype(np.float32)
    # Modulate post-gate `ov` with a random gate so single-channel `ov` EMA misses it while `o_pre` SVD catches it cleanly!
    g_rand = rng.uniform(0.1, 0.9, size=(B, T, D)).astype(np.float32)
    ov_arr = o_pre.reshape(B, T, D) * g_rand
    alpha_t = np.full((B, T, 1), 0.94, dtype=np.float32)
    beta_t = np.full((B, T, 1), 0.20, dtype=np.float32)

    run = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L0 attn": torch.zeros((B, T, d)), "output": torch.zeros((B, T, d))},
        layers=[{
            "mixer": "bgdn",
            "o": torch.from_numpy(o_pre),
            "gate": torch.from_numpy(g_rand),
            "ov": torch.from_numpy(ov_arr),
            "alpha": torch.from_numpy(alpha_t),
            "beta": torch.from_numpy(beta_t),
            "mlp": torch.zeros((B, T, 2)),
        }],
        writes={}, units={},
    )
    stream_exprs: list = []
    added = _lift_bgdn_multislot_kv(
        lst, run, x_np[:vs], x_np[vs:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=True),
        scores={"ov": np.ones((1, 1, D)), "mlp": np.zeros((1, 2))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(0, 1), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={}, stream_info={}, stream_exprs=stream_exprs,
        combine_rules=[], circuits=[], used_names=set(), rho_out_tr=1.0,
    )
    spec = [c for c in added if c.metrics.get("spectral_ema")]
    assert len(spec) >= 1
    c0 = spec[0]
    assert c0.kind == "bgdn-ema"
    assert c0.metrics["signed"] is True
    assert c0.metrics["r2_va"] >= 0.80
    assert c0.metrics["n_pos"] + c0.metrics["n_neg"] <= 16
    assert set(c0.metrics["pos_toks"]) == {2, 3} or set(c0.metrics["pos_toks"]) == {8, 9}
    assert set(c0.metrics["pos_toks"]) | set(c0.metrics["neg_toks"]) == {2, 3, 8, 9}
    assert c0.expr[0] == "ema" and c0.expr[2][0] == "-"
    assert c0.expr_dof < c0.bank_dof

    prog = shrdlu.Program(
        arch="bgdn", n=T, vocab=V, out=V, readout="all", bidirectional=False, ape=False,
        body=[["define", nm, ex] for nm, ex, _, _ in stream_exprs] + [["vec-of", ["c", "out"], 0.0]],
    )
    assert shrdlu.check_program(prog) == []


def test_wave3d_readout_last_routers_safety_no_crash():
    """[P1-Bug] `readout='last'` with `l < L - 1` (`resid['output']` shape `[B, 1, d]`, `act` shape `[B, T, M]`)
    must never hit IndexError or NaN in radial `scale-temp` or Action 3."""
    from tga_algzoo.decompile.lifters.routers import _lift_rlens_draft_refinement

    rng = np.random.default_rng(901)
    B, vs, T, d, V = 32, 20, 12, 16, 16
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)
    l0 = _make_bgdn_unit_layer(d, 1, 2, 4)
    l1 = _make_btga_unit_layer(d, 1, 2, 4)
    l2 = _make_btga_unit_layer(d, 1, 2, 4)
    for m in range(4):
        l1.mlp[m, 2] = 0.0
        l1.mlp[m, 2, 0] = 2.0
        l2.mlp[m, 2] = 0.0
        l2.mlp[m, 2, 0] = 2.0
    lst = asm.Listing(
        arch="hybrid", n=T, d=d, heads=1, head_dim=2, mlp_dim=4,
        vocab=V, out=V, readout="last", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=[l0, l1, l2], reads=reads,
    )
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    draft_top1 = rng.integers(0, V, size=(B, T), dtype=np.int64)
    hi_unc = rng.random((B, T)) < 0.45
    draft_margin = np.where(hi_unc, 0.3, 3.8).astype(np.float32) + rng.normal(0.0, 0.05, size=(B, T)).astype(np.float32)
    draft_entropy = np.where(hi_unc, 2.4, 0.2).astype(np.float32) + rng.normal(0.0, 0.05, size=(B, T)).astype(np.float32)
    mlp1 = np.broadcast_to(np.where(hi_unc, 3.0, 0.1).astype(np.float32)[:, :, None], (B, T, 4)).copy()
    mlp2 = mlp1[:, -1:, :].copy()
    # Notice `resid["output"]` has shape `(B, 1, d)` for `readout="last"`, while `L1 mlp` has shape `(B, T, d)`!
    r_out = np.zeros((B, 1, d), dtype=np.float32)
    r_out[:, :, 0] = 5.0
    run = interp.Run(
        logits=torch.zeros((B, V)),
        resid={
            "L0 attn": torch.zeros((B, T, d)),
            "L1 mlp": torch.zeros((B, T, d)),
            "L1 attn": torch.zeros((B, T, d)),
            "L2 mlp": torch.zeros((B, 1, d)),
            "L2 attn": torch.zeros((B, 1, d)),
            "output": torch.from_numpy(r_out),
        },
        layers=[
            {"mixer": "bgdn", "ov": torch.zeros((B, T, 2)), "mlp": torch.zeros((B, T, 4))},
            {"mixer": "btga", "ov": torch.zeros((B, T, 2)), "mlp": torch.from_numpy(mlp1)},
            {"mixer": "btga", "ov": torch.zeros((B, 1, 2)), "mlp": torch.from_numpy(mlp2)},
        ],
        writes={}, units={},
    )
    added = _lift_rlens_draft_refinement(
        lst, run, x_np[:vs], x_np[vs:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=False, skip_local_causal=True, seed=0),
        scores={"ov": np.ones((3, 1, 2)), "mlp": np.ones((3, 4))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(1, 3), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, stream_info={}, refine_rules=[], circuits=[], used_names=set(),
        rho_out_tr=1.0,
        layer_draft_top1=lambda _l, _s: draft_top1,
        layer_draft_margin=lambda _l, _s: draft_margin,
        layer_draft_entropy=lambda _l, _s: draft_entropy,
    )
    # Must complete cleanly with zero IndexError / NaN (and no NaN metrics on any emitted circuit)
    for c in added:
        for v_m in c.metrics.values():
            if isinstance(v_m, float):
                assert np.isfinite(v_m)


def test_wave3d_kv_scan_ob_t_log_t_parity_vs_dense():
    """[P0-Perf] O(B * T log T) zero-`[B, T, T]` KV match & scan matches dense reference across
    `overwrite`, `add`, `flip`, scalar/array decays (with zeros), and negative keys."""
    from tga_algzoo.decompile.lifters.bgdn import _precompute_kv_decay, _sim_kv_get, _sim_kv_match

    def _dense_ref(k_arr, v_arr, q_arr, *, decay=1.0, mode="overwrite", k_valid=None, q_valid=None):
        B_s, T_s = k_arr.shape
        tril = np.tril(np.ones((T_s, T_s), dtype=bool))
        k_ok = (k_arr >= 0) if k_valid is None else np.asarray(k_valid, dtype=bool)
        q_ok = (q_arr >= 0) if q_valid is None else np.asarray(q_valid, dtype=bool)
        d_mat = (
            np.broadcast_to(np.asarray(decay, dtype=np.float64), (B_s, T_s))
            if isinstance(decay, np.ndarray)
            else np.full((B_s, T_s), float(decay), dtype=np.float64)
        )
        seg = np.cumsum(d_mat <= 0.0, axis=1, dtype=np.int64)
        valid = (
            tril[None]
            & (seg[:, :, None] == seg[:, None, :])
            & (q_arr[:, :, None] == k_arr[:, None, :])
            & q_ok[:, :, None]
            & k_ok[:, None, :]
        )
        found = valid.any(axis=-1)
        s_idx = np.arange(T_s, dtype=np.int64)[None, None, :]
        s_star = np.where(valid, s_idx, -1).max(axis=-1)
        v_f = np.asarray(v_arr, dtype=np.float64)
        # Build exact dense causal decay W[b, t, s] = prod_{u=s+1}^t decay[b, u]
        W = np.zeros((B_s, T_s, T_s), dtype=np.float64)
        for b in range(B_s):
            for s in range(T_s):
                prod = 1.0
                for t in range(s, T_s):
                    if t > s:
                        prod *= d_mat[b, t]
                    W[b, t, s] = prod
        if mode == "overwrite":
            out = np.zeros((B_s, T_s), dtype=np.float64)
            for b in range(B_s):
                for t in range(T_s):
                    if found[b, t]:
                        ss = int(s_star[b, t])
                        out[b, t] = v_f[b, ss] * W[b, t, ss]
            return out, found, s_star
        if mode == "add":
            vals = ((valid.astype(np.float64) * W) @ v_f[:, :, None])[:, :, 0]
            return np.where(found, vals, 0.0), found, s_star
        cum_m = np.cumsum(valid, axis=-1)
        m_after = cum_m[:, :, -1:] - cum_m
        sgn = np.where((m_after & 1) == 0, 2.0, -2.0)
        vals = ((np.where(valid, sgn, 0.0) * W) @ v_f[:, :, None])[:, :, 0]
        return np.where(found, vals, 0.0), found, s_star

    rng = np.random.default_rng(902)
    B, T = 8, 28
    k_arr = rng.integers(-1, 6, size=(B, T), dtype=np.int64)
    q_arr = rng.integers(-1, 6, size=(B, T), dtype=np.int64)
    v_arr = rng.normal(0.0, 1.5, size=(B, T)).astype(np.float64)

    # Confirm `need_index=False` caches ONLY `(None, found, s_star)`
    kv_none, f_ow, s_ow = _sim_kv_match(k_arr, q_arr, need_index=False)
    assert kv_none is None
    kv_idx, f_all, s_all = _sim_kv_match(k_arr, q_arr, need_index=True)
    assert isinstance(kv_idx, dict)
    assert np.array_equal(f_ow, f_all) and np.array_equal(s_ow, s_all)

    arr_dec_nz = rng.uniform(0.4, 0.98, size=(B, T)).astype(np.float64)
    arr_dec_z = arr_dec_nz.copy()
    arr_dec_z[:, 7] = 0.0
    arr_dec_z[:, 19] = 0.0

    for decay in (1.0, 0.0, 0.82, arr_dec_nz, arr_dec_z):
        for mode in ("overwrite", "add", "flip"):
            _, dec_meta = _precompute_kv_decay(decay, T, mode)
            pm = (kv_none, f_ow, s_ow) if mode == "overwrite" else (kv_idx, f_all, s_all)
            got_v, got_f = _sim_kv_get(
                k_arr, v_arr, q_arr,
                decay=decay, mode=mode, precomputed_match=pm, precomputed_log_c=dec_meta,
            )
            ref_v, ref_f, ref_s = _dense_ref(k_arr, v_arr, q_arr, decay=decay, mode=mode)
            assert np.array_equal(got_f, ref_f), f"found mismatch for mode={mode}"
            if (isinstance(decay, (int, float)) and float(decay) > 0.0) or (
                isinstance(decay, np.ndarray) and bool((decay > 0.0).all())
            ):
                assert np.array_equal(s_all, ref_s), f"s_star mismatch for mode={mode}"
            assert np.allclose(got_v, ref_v, atol=1e-10, rtol=1e-9), f"value mismatch for mode={mode}, decay={type(decay)}"

    # Signed negative keys with explicit `k_valid` / `q_valid` masks
    k_neg = rng.integers(-4, 3, size=(4, 16), dtype=np.int64)
    q_neg = rng.integers(-4, 3, size=(4, 16), dtype=np.int64)
    kv_m = rng.random((4, 16)) > 0.2
    qv_m = rng.random((4, 16)) > 0.2
    v_neg = rng.normal(size=(4, 16))
    pm_neg = _sim_kv_match(k_neg, q_neg, k_valid=kv_m, q_valid=qv_m, need_index=True)
    for mode in ("overwrite", "add", "flip"):
        got_v, got_f = _sim_kv_get(k_neg, v_neg, q_neg, decay=0.85, mode=mode, precomputed_match=pm_neg)
        ref_v, ref_f, _ = _dense_ref(k_neg, v_neg, q_neg, decay=0.85, mode=mode, k_valid=kv_m, q_valid=qv_m)
        assert np.array_equal(got_f, ref_f)
        assert np.allclose(got_v, ref_v, atol=1e-10, rtol=1e-9)


def test_wave3d_backbone_only_skips_heavy_lifters(monkeypatch):
    """[P0-Perf] `backbone_only=True` skips `_lift_subspace_coop_banks`, `_lift_polysemantic_branches`,
    and Family 6 coop while preserving high-precision backbone lifters and valid v4 output."""
    from tga_algzoo.decompile import dual_lens as dl_mod

    called = {"poly": 0, "subspace": 0}

    def _trap_poly(*args, **kwargs):
        called["poly"] += 1
        return []

    def _trap_subspace(*args, **kwargs):
        called["subspace"] += 1
        return []

    monkeypatch.setattr(dl_mod, "_lift_polysemantic_branches", _trap_poly)
    monkeypatch.setattr(dl_mod, "_lift_subspace_coop_banks", _trap_subspace)

    lst = _make_heterogeneous_routed_listing(seed=903)
    x = torch.randint(0, 32, (16, 12), generator=torch.Generator().manual_seed(904))
    cfg = DecompileConfig(
        top_k_qk_heads=2, top_k_btga_heads=2, top_k_mlp_units=4,
        top_k_ov_units=4, top_k_coop_contexts=4, skip_local_causal=True, seed=0,
    )
    setattr(cfg, "backbone_only", True)
    res = decompile(lst, x, simplify_first=False, config=cfg)
    assert res.stats["check_issues"] == []
    assert called["poly"] == 0 and called["subspace"] == 0
    assert res.subcircuit_metrics.get("backbone_only") is True
    assert not any(c.get("kind") == "coop-rule" for c in res.provenance)

    # Confirm default `backbone_only=False` invokes both heavy lifters!
    setattr(cfg, "backbone_only", False)
    res_full = decompile(lst, x, simplify_first=False, config=cfg)
    assert res_full.stats["check_issues"] == []
    assert called["poly"] >= 1 and called["subspace"] >= 1


def test_wave3d_draft_entropy_radial_calibration_and_v4_check():
    """[Item 7] `draft-entropy` is cached in `shared_io['draft_entropy_cache']` with exact Shannon entropy,
    selected cleanly in `routers.py` radial `scale-temp` on late MLP & OV units, emits valid v4 `(define draft-entropy ...)`,
    passes `check_program == []` & `eval_program`, and rejects shuffled control."""
    from tga_algzoo.decompile.lifters.routers import _lift_rlens_draft_refinement
    from tga_algzoo.decompile import dual_lens as dl_mod

    rng = np.random.default_rng(905)
    B, vs, T, d, V = 48, 32, 16, 16, 16
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)

    l0 = _make_bgdn_unit_layer(d, 1, 2, 2)
    l1 = _make_btga_unit_layer(d, 1, 4, 4)
    # Plant 4 radial late OV units whose write vectors point along `r_hat` (dim 0)
    for c in range(4):
        l1.ov[0, c, 2] = 0.0
        l1.ov[0, c, 2, 0] = 2.0
    lst = asm.Listing(
        arch="hybrid", n=T, d=d, heads=1, head_dim=4, mlp_dim=4,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=[l0, l1], reads=reads,
    )
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    draft_top1 = rng.integers(0, V, size=(B, T), dtype=np.int64)
    hi_ent = rng.random((B, T)) < 0.45
    # Make `draft_margin` pure noise while `draft_entropy` cleanly separates `hi_ent`!
    draft_margin = rng.uniform(0.5, 3.0, size=(B, T)).astype(np.float32)
    draft_entropy = np.where(hi_ent, 2.5, 0.3).astype(np.float32) + rng.normal(0.0, 0.08, size=(B, T)).astype(np.float32)
    ov1 = np.zeros((B, T, 4), dtype=np.float32)
    for c in range(4):
        ov1[:, :, c] = np.where(hi_ent, 2.4, 0.05).astype(np.float32) + rng.normal(0.0, 0.15, size=(B, T)).astype(np.float32)
    r_out = rng.normal(0.0, 0.25, size=(B, T, d)).astype(np.float32)
    r_out[:, :, 0] += 8.0 + ov1.sum(axis=-1) * 2.0

    run = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L0 attn": torch.zeros((B, T, d)), "L1 attn": torch.zeros((B, T, d)), "L1 mlp": torch.zeros((B, T, d)), "output": torch.from_numpy(r_out)},
        layers=[
            {"mixer": "bgdn", "ov": torch.zeros((B, T, 2)), "mlp": torch.zeros((B, T, 2))},
            {"mixer": "btga", "ov": torch.from_numpy(ov1), "mlp": torch.zeros((B, T, 4))},
        ],
        writes={}, units={},
    )
    G_U = (reads.T @ reads).astype(np.float64)
    wu_rms = float(np.sqrt(np.trace(G_U) / d))

    refine_rules: list = []
    added = _lift_rlens_draft_refinement(
        lst, run, x_np[:vs], x_np[vs:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=True, seed=0),
        scores={"ov": np.ones((2, 1, 4)), "mlp": np.zeros((2, 4))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(1, 2), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, stream_info={}, refine_rules=refine_rules, circuits=[], used_names=set(),
        rho_out_tr=1.0, G_U=G_U, wu_rms_col=wu_rms,
        layer_draft_top1=lambda _l, _s: draft_top1,
        layer_draft_margin=lambda _l, _s: draft_margin,
        layer_draft_entropy=lambda _l, _s: draft_entropy,
    )
    ent_c = [c for c in added if c.kind == "r-confidence" and c.metrics.get("stat") == "draft-entropy"]
    assert len(ent_c) == 1
    assert ent_c[0].sublayer == "attn"
    assert ent_c[0].expr[2][1][0] == ">" and ent_c[0].expr[2][1][1] == "draft-entropy"
    assert ent_c[0].metrics["r2_va"] >= 0.15
    assert ent_c[0].metrics["r2_va"] >= ent_c[0].metrics["r2_va_shuf"] + 0.10

    # Verify v4 `(define draft-entropy ...)` typechecks AND evaluates cleanly!
    prog = shrdlu.Program(
        arch="hybrid", n=T, vocab=V, out=V, readout="all", bidirectional=False, ape=False,
        body=[
            ["define", "draft", ["vote", ["=", "in", 0], ["vec", 1], 2.0]],
            ["define", "top", ["argmax", "draft"]],
            [
                "define",
                "draft-entropy",
                [
                    "let",
                    [["d", ["-", ["ref", "draft", "top"], "draft"]]],
                    ["-", ["+", ["/", 1.0, ["+", 1.0, ["*", "d", "d"]]]], 1.0],
                ],
            ],
            ["+", "draft", ent_c[0].expr],
        ],
    )
    assert shrdlu.check_program(prog) == []
    ev = shrdlu.eval_program(prog, torch.from_numpy(x_np[:4]))
    assert ev.value.kind == "vec" and ev.value.data.shape == (4, T, V)

    # Shuffled held-out entropy must be strictly rejected
    de_shuf = draft_entropy.copy()
    de_shuf[vs:] = rng.permutation(de_shuf[vs:].reshape(-1)).reshape(de_shuf[vs:].shape)
    added_shuf = _lift_rlens_draft_refinement(
        lst, run, x_np[:vs], x_np[vs:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=True, seed=0),
        scores={"ov": np.ones((2, 1, 4)), "mlp": np.zeros((2, 4))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(1, 2), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, stream_info={}, refine_rules=[], circuits=[], used_names=set(),
        rho_out_tr=1.0, G_U=G_U, wu_rms_col=wu_rms,
        layer_draft_top1=lambda _l, _s: draft_top1,
        layer_draft_margin=lambda _l, _s: draft_margin,
        layer_draft_entropy=lambda _l, _s: de_shuf,
    )
    assert not any(c.kind == "r-confidence" for c in added_shuf)

    # Verify `dual_lens` populates `shared_io["draft_entropy_cache"]` with exact Shannon entropy!
    lst_real = _make_heterogeneous_routed_listing(seed=906)
    x_real = torch.randint(0, 32, (8, 12), generator=torch.Generator().manual_seed(907))
    shared_io: dict = {}
    run_real = interp.interpret(lst_real, x_real, dtype=torch.float32, defer_units=False)
    sc_zero = {
        "ov": np.ones((lst_real.n_layers, 2, 16), dtype=np.float32),
        "mlp": np.ones((lst_real.n_layers, lst_real.mlp_dim), dtype=np.float32),
        "q": np.zeros((lst_real.n_layers, 2, 16), dtype=np.float32),
        "k": np.zeros((lst_real.n_layers, 2, 16), dtype=np.float32),
        "alpha": np.zeros((lst_real.n_layers, 2), dtype=np.float32),
        "beta": np.zeros((lst_real.n_layers, 2), dtype=np.float32),
    }
    dl_mod._lift_dual_lens_pass(
        lst_real, x_real,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(top_k_qk_heads=1, top_k_btga_heads=1, top_k_mlp_units=2, top_k_ov_units=2, skip_local_causal=True),
        scores=sc_zero, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
        base_run=run_real, shared_io=shared_io,
    )
    assert "draft_entropy_cache" in shared_io and len(shared_io["draft_entropy_cache"]) > 0
    (l_k, s_k), ent_got = next(iter(shared_io["draft_entropy_cache"].items()))
    lg_ref = (run_real.resid[f"L{l_k} {s_k}"].float() @ torch.from_numpy(lst_real.reads).float().T)
    d_ref = lg_ref.amax(dim=-1, keepdim=True) - lg_ref
    ent_ref = ((1.0 / (1.0 + d_ref * d_ref)).sum(dim=-1) - 1.0).numpy()
    assert np.allclose(ent_got, ent_ref, atol=1e-5, rtol=1e-5)


def test_wave3d_combined_bigram_bos_sink_and_non_bos_conditional_mass():
    """[Item 8] `_detect_btga_induction_gating` competes combined `bigram+bos-sink` AND scores non-BOS
    conditional induction mass `A_ind / (1 - A_bos)` so heavily BOS-parked `L15 H1`-like heads pass gating."""
    from tga_algzoo.decompile.lifters.btga import _detect_btga_induction_gating
    from tga_algzoo.decompile.lifters.context import _lag_arr, _make_isin_lut
    from tga_algzoo.decompile.ledger.types import _in_set_expr

    rng = np.random.default_rng(908)
    vs, Bv, T, V = 32, 16, 20, 16
    x_tr = rng.integers(1, V, size=(vs, T), dtype=np.int64)
    x_va = rng.integers(1, V, size=(Bv, T), dtype=np.int64)
    # Plant BOTH unigram repeats (diff prev) AND 2-token bigram repeats, plus stopword token 0!
    x_tr[:, 10:17] = x_tr[:, 2:9]
    x_va[:, 10:17] = x_va[:, 2:9]
    # Insert stopword token 0 inside the repeated block so it appears in BOTH unigram and bigram repeats!
    x_tr[:, 4] = 0
    x_tr[:, 12] = 0
    x_va[:, 4] = 0
    x_va[:, 12] = 0
    # Also plant isolated unigram repeats (without bigram match) at pos 18
    x_tr[:, 18] = x_tr[:, 3]
    x_tr[:, 17] = ((x_tr[:, 2] + 1) % (V - 1)) + 1

    prev1_tr, prev2_tr = _lag_arr(x_tr, 1), _lag_arr(x_tr, 2)
    prev1_va, prev2_va = _lag_arr(x_va, 1), _lag_arr(x_va, 2)
    tril = np.tril(np.ones((T, T), dtype=bool), k=-1)[None]
    ind_tr = (x_tr[:, :, None] == prev1_tr[:, None, :]) & (prev1_tr[:, None, :] >= 0) & tril
    ind_va = (x_va[:, :, None] == prev1_va[:, None, :]) & (prev1_va[:, None, :] >= 0) & tril
    has_tr, has_va = ind_tr.any(axis=-1), ind_va.any(axis=-1)
    bi_tr = ind_tr & (prev1_tr[:, :, None] == prev2_tr[:, None, :]) & (prev2_tr[:, None, :] >= 0) & tril

    # Simulate heavily BOS-parked `L15 H1`:
    # - Stopword 0 parks 98% on BOS even on bigram match (`A_ind = 0.01`).
    # - Content bigram matches park 69% on BOS and put 24% on exact bigram continuation -> conditional mass = 0.24 / 0.31 = 0.77!
    # - Unigram-only (non-bigram) matches park 90% on BOS (`A_ind = 0.02`, conditional = 0.20).
    A_tr = np.zeros((vs, T, T), dtype=np.float32)
    for b in range(vs):
        for t in range(T):
            if bi_tr[b, t].any() and x_tr[b, t] != 0:
                s = int(np.flatnonzero(bi_tr[b, t])[-1])
                A_tr[b, t, 0] = 0.69
                A_tr[b, t, s] = 0.24
                A_tr[b, t, max(0, t - 1)] += 0.07
            elif has_tr[b, t] and x_tr[b, t] == 0:
                A_tr[b, t, 0] = 0.98
                A_tr[b, t, int(np.flatnonzero(ind_tr[b, t])[-1])] = 0.01
                A_tr[b, t, max(0, t - 1)] += 0.01
            elif has_tr[b, t]:
                A_tr[b, t, 0] = 0.90
                A_tr[b, t, int(np.flatnonzero(ind_tr[b, t])[-1])] = 0.02
                A_tr[b, t, max(0, t - 1)] += 0.08
            else:
                A_tr[b, t, 0] = 1.0

    ex, _, _, _, _, mass, mode, sinks = _detect_btga_induction_gating(
        A_tr, x_tr, x_va, ind_tr, ind_va, has_tr, has_va,
        prev1_tr, prev2_tr, prev1_va, prev2_va, tril, ["cur-pos"],
        min_induction_mass=0.35, max_set_tokens=8,
        in_set_fn=lambda s, ts: _in_set_expr(s, ts),
        isin_lut=_make_isin_lut(V, x_tr, x_va),
    )
    assert mode == "bigram+bos-sink", f"expected bigram+bos-sink, got {mode!r} (mass={mass}, sinks={sinks})"
    assert 0 in sinks and mass >= 0.65
    prog = shrdlu.Program(
        arch="hybrid", n=T, vocab=V, out=V, readout="all", bidirectional=False, ape=False,
        body=[["define", "ind", ex], ["one-hot", "ind"]],
    )
    assert shrdlu.check_program(prog) == []


def test_wave3d_slow_bgdn_positional_decay_clock():
    """[Item 9a] `_lift_bgdn_slow_spectral_ema` lifts 0-vocab 1-DOF positional decay clock `(ema dec 1.0)`
    on slow bGDN SVD modes tracking sequence position (`pos_R2 >= 0.50`) with `check_program == []`."""
    from tga_algzoo.decompile.lifters.bgdn import _lift_bgdn_multislot_kv

    rng = np.random.default_rng(909)
    B, vs, T, d, V, D = 48, 32, 32, 16, 16, 4
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)
    ly0 = _make_bgdn_unit_layer(d, heads=1, head_dim=D, mlp_dim=2)
    for c in range(D):
        ly0.ov[0, c, :, :] = rng.normal(0.0, 0.12, (3, d)).astype(np.float32)
    lst = asm.Listing(
        arch="bgdn", n=T, d=d, heads=1, head_dim=D, mlp_dim=2,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=[ly0], reads=reads,
    )
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    # Plant a pure positional decay clock `1 - 0.90^(t+1)` across channels 0..2 of `o_pre` (zero vocab dependence!)
    t_clock = (1.0 - (0.90 ** np.arange(1, T + 1, dtype=np.float64))).astype(np.float32)
    v_load = np.array([0.7, -0.55, 0.45, 0.0], dtype=np.float32)
    o_pre = np.zeros((B, T, 1, D), dtype=np.float32)
    for c in range(3):
        o_pre[:, :, 0, c] = v_load[c] * t_clock[None, :] + 0.04 * rng.normal(size=(B, T)).astype(np.float32)
    o_pre[:, :, 0, 3] = 0.05 * rng.normal(size=(B, T)).astype(np.float32)
    g_rand = rng.uniform(0.2, 0.9, size=(B, T, D)).astype(np.float32)
    ov_arr = o_pre.reshape(B, T, D) * g_rand
    run = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L0 attn": torch.zeros((B, T, d)), "output": torch.zeros((B, T, d))},
        layers=[{
            "mixer": "bgdn",
            "o": torch.from_numpy(o_pre),
            "gate": torch.from_numpy(g_rand),
            "ov": torch.from_numpy(ov_arr),
            "alpha": torch.full((B, T, 1), 0.90, dtype=torch.float32),
            "beta": torch.full((B, T, 1), 0.25, dtype=torch.float32),
            "mlp": torch.zeros((B, T, 2)),
        }],
        writes={}, units={},
    )
    stream_exprs: list = []
    added = _lift_bgdn_multislot_kv(
        lst, run, x_np[:vs], x_np[vs:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=True),
        scores={"ov": np.ones((1, 1, D)), "mlp": np.zeros((1, 2))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(0, 1), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={}, stream_info={}, stream_exprs=stream_exprs,
        combine_rules=[], circuits=[], used_names=set(), rho_out_tr=1.0,
    )
    pclk = [c for c in added if c.metrics.get("pos_clock")]
    assert len(pclk) >= 1
    assert pclk[0].kind == "bgdn-pos"
    assert pclk[0].expr_dof <= 1
    assert pclk[0].metrics["r2_va"] >= 0.85
    prog = shrdlu.Program(
        arch="bgdn", n=T, vocab=V, out=V, readout="all", bidirectional=False, ape=False,
        body=[["define", nm, ex] for nm, ex, _, _ in stream_exprs] + [["vec-of", ["c", "out"], 0.0]],
    )
    assert shrdlu.check_program(prog) == []


def test_wave3d_g_masked_prev1_bgdn_bilinear():
    """[Item 9b] `_lift_bgdn_bilinear_factored` mines `prev(1)`/`prev(2)` token sets on `o_pre` strictly on
    train positions where `g` fires, lifting `(and (= in g_tok) (= (prev in 1) prev_tok))` even when
    off-gate `o_pre` is dominated by unrelated noise."""
    from tga_algzoo.decompile.lifters.bgdn import _lift_bgdn_multislot_kv

    rng = np.random.default_rng(910)
    B, vs, T, d, V = 64, 40, 24, 16, 16
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)
    ly0 = _make_bgdn_unit_layer(d, heads=1, head_dim=2, mlp_dim=2)
    ly0.ov[0, :, :, :] = rng.normal(0.0, 0.12, (2, 3, d)).astype(np.float32)
    ly0.ov[0, 0, 0, 2] = 4.0  # gate fires on tok 2
    # Keep W_v uninformative (no S-lens hint for tok 9!) so ONLY g-masked activation mining can discover prev(1)==9!
    ly0.ov[0, 0, 1, :] = 0.05 * rng.normal(size=d).astype(np.float32)
    lst = asm.Listing(
        arch="bgdn", n=T, d=d, heads=1, head_dim=2, mlp_dim=2,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=[ly0], reads=reads,
    )
    x_np = rng.integers(3, V, size=(B, T), dtype=np.int64)
    # Place gate tok 2 sparsely (~8%), half preceded by tok 9 and half preceded by random other tokens
    for bi in range(B):
        t_a = 3 + (bi % 8)
        t_b = 13 + (bi % 8)
        x_np[bi, t_a - 1] = 9
        x_np[bi, t_a] = 2
        x_np[bi, t_b - 1] = 4 + (bi % 4)
        x_np[bi, t_b] = 2
    prev1 = np.concatenate([np.full((B, 1), -1, dtype=np.int64), x_np[:, :-1]], axis=1)

    g_arr = np.zeros((B, T, 2), dtype=np.float32)
    o_pre = np.zeros((B, T, 1, 2), dtype=np.float32)
    m_g = x_np == 2
    g_arr[:, :, 0] = np.where(m_g, 0.92, 0.01) + rng.uniform(0.0, 0.005, size=(B, T)).astype(np.float32)
    # Off-gate `o_pre` is large unrelated noise so global lag-1 correlation with tok 9 is ~0,
    # whereas ON-gate (`m_g`), `o_pre` fires cleanly on `prev1 == 9`!
    o_noise = rng.normal(0.0, 2.5, size=(B, T)).astype(np.float32)
    o_pre[:, :, 0, 0] = np.where(m_g, np.where(prev1 == 9, 3.0, 0.0), o_noise).astype(np.float32)
    ov_arr = (g_arr * o_pre.reshape(B, T, 2)).astype(np.float32)

    run = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L0 attn": torch.zeros((B, T, d)), "output": torch.zeros((B, T, d))},
        layers=[{
            "mixer": "bgdn",
            "o": torch.from_numpy(o_pre),
            "gate": torch.from_numpy(g_arr),
            "ov": torch.from_numpy(ov_arr),
            "alpha": torch.full((B, T, 1), 0.70, dtype=torch.float32),
            "beta": torch.full((B, T, 1), 0.30, dtype=torch.float32),
            "mlp": torch.zeros((B, T, 2)),
        }],
        writes={}, units={},
    )
    stream_exprs: list = []
    added = _lift_bgdn_multislot_kv(
        lst, run, x_np[:vs], x_np[vs:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=True),
        scores={"ov": np.ones((1, 1, 2)), "mlp": np.zeros((1, 2))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(0, 1), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={}, stream_info={}, stream_exprs=stream_exprs,
        combine_rules=[], circuits=[], used_names=set(), rho_out_tr=1.0,
    )
    bilin = [c for c in added if c.kind == "bgdn-bilinear" and "L0 OV 0.0" in [u.rstrip("+-") for u in c.units]]
    assert len(bilin) == 1
    assert bilin[0].expr[0] == "and"
    m0 = bilin[0].metrics
    assert m0["r2_va"] >= 0.75 and m0["r2_va"] >= max(m0["r2_g_only_va"], m0["r2_o_only_va"]) + 0.05
    prog = shrdlu.Program(
        arch="bgdn", n=T, vocab=V, out=V, readout="all", bidirectional=False, ape=False,
        body=[["define", nm, ex] for nm, ex, _, _ in stream_exprs] + [["vec-of", ["c", "out"], 0.0]],
    )
    assert shrdlu.check_program(prog) == []


def test_wave3d_mid_layer_mlp_activation_first_bigram_seeding():
    """[Item 10] On mid-to-late layers (`l >= 2`) where S-lens Jacobian attenuates, activation-first seeding
    discovers exact 2-token bigrams `(and (= (prev in 1) t1) (= in t0))` strictly from `x_tr` activations
    on sparse MLP units and verifies strictly on held-out `x_va` (`r2_va >= 0.25`)."""
    from tga_algzoo.decompile.lifters.mlp import _lift_split_swiglu_circuits

    rng = np.random.default_rng(911)
    B, vs, T, d, V = 64, 40, 24, 16, 40
    embed = rng.normal(0.0, 0.2, size=(V, d)).astype(np.float32)
    reads = rng.normal(0.0, 0.2, size=(V, d)).astype(np.float32)
    layers = [_make_bgdn_unit_layer(d, 1, 2, 4) for _ in range(3)]
    # Make L2 MLP 0 have uninformative random W_g/W_u (attenuated S-lens!) and non-zero W_d
    layers[2].mlp[0, 0] = rng.normal(0.0, 0.05, size=d).astype(np.float32)
    layers[2].mlp[0, 1] = rng.normal(0.0, 0.05, size=d).astype(np.float32)
    layers[2].mlp[0, 2] = rng.normal(0.0, 0.5, size=d).astype(np.float32)

    lst = asm.Listing(
        arch="bgdn", n=T, d=d, heads=1, head_dim=2, mlp_dim=4,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=layers, reads=reads,
    )
    # Build sequences where tokens 7 and 13 appear frequently alone (~15% each) so unigram R² is low,
    # while the exact 2-token bigram (7 -> 13) drives L2 MLP 0 cleanly!
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    for bi in range(B):
        # Distractor occurrences of 7 and 13 separately
        x_np[bi, 2] = 7
        x_np[bi, 3] = 5
        x_np[bi, 6] = 4
        x_np[bi, 7] = 13
        x_np[bi, 14] = 7
        x_np[bi, 15] = 6
        x_np[bi, 18] = 3
        x_np[bi, 19] = 13
        # Exact bigram (7 -> 13)
        t_hit = 10 + (bi % 3)
        x_np[bi, t_hit - 1] = 7
        x_np[bi, t_hit] = 13
    prev1 = np.concatenate([np.full((B, 1), -1, dtype=np.int64), x_np[:, :-1]], axis=1)
    bi_mask = (prev1 == 7) & (x_np == 13)
    mlp2 = np.zeros((B, T, 4), dtype=np.float32)
    mlp2[:, :, 0] = np.where(bi_mask, 4.5, 0.0).astype(np.float32) + 0.05 * rng.normal(size=(B, T)).astype(np.float32)

    run = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L2 mlp": torch.zeros((B, T, d)), "output": torch.zeros((B, T, d))},
        layers=[
            {"mixer": "bgdn", "ov": torch.zeros((B, T, 2)), "mlp": torch.zeros((B, T, 4))},
            {"mixer": "bgdn", "ov": torch.zeros((B, T, 2)), "mlp": torch.zeros((B, T, 4))},
            {"mixer": "bgdn", "ov": torch.zeros((B, T, 2)), "mlp": torch.from_numpy(mlp2)},
        ],
        writes={}, units={},
    )
    stream_exprs: list = []
    added = _lift_split_swiglu_circuits(
        lst, run, x_np[:vs], x_np[vs:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=True),
        scores={"ov": np.zeros((3, 1, 2)), "mlp": np.ones((3, 4))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(2, 3), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={}, stream_info={}, stream_exprs=stream_exprs,
        combine_rules=[], refine_rules=[], circuits=[], used_names=set(), rho_out_tr=1.0,
        stream_stats=None, include_single_factor=False,
    )
    bi_c = [c for c in added if "L2 MLP 0" in [u.rstrip("+-") for u in c.units]]
    assert len(bi_c) == 1
    assert bi_c[0].kind == "swiglu-conj"
    assert bi_c[0].expr[0] == "and"
    assert bi_c[0].metrics["r2_va"] >= 0.90
    prog = shrdlu.Program(
        arch="bgdn", n=T, vocab=V, out=V, readout="all", bidirectional=False, ape=False,
        body=[["define", nm, ex] for nm, ex, _, _ in stream_exprs] + [["vec-of", ["c", "out"], 0.0]],
    )
    assert shrdlu.check_program(prog) == []


def test_wave4d_draft_entropy_exact_shrdlu_eval_parity():
    """[P0] Runtime `_compute_draft_top1_and_margin` `draft-entropy` matches emitted shrdlu AST
    `(let ((d (- (ref draft top) draft))) (- (+ (/ 1.0 (+ 1.0 (* d d)))) 1.0))` bit-for-bit to 1e-5."""
    from tga_algzoo.decompile import dual_lens as dl_mod

    rng = np.random.default_rng(4001)
    B, T, d, V = 8, 10, 12, 24
    embed = rng.normal(0.0, 0.3, size=(V, d)).astype(np.float32)
    reads = rng.normal(0.0, 0.4, size=(V, d)).astype(np.float32)
    layers = [_make_bgdn_unit_layer(d, 1, 4, 4) for _ in range(2)]
    lst = asm.Listing(
        arch="bgdn", n=T, d=d, heads=1, head_dim=4, mlp_dim=4,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=layers, reads=reads,
    )
    x = torch.randint(0, V, (B, T), generator=torch.Generator().manual_seed(4002))
    run = interp.interpret(lst, x, dtype=torch.float32, defer_units=False)
    shared_io: dict = {}
    sc = {
        "ov": np.ones((2, 1, 4), dtype=np.float32),
        "mlp": np.ones((2, 4), dtype=np.float32),
        "q": np.zeros((2, 1, 4), dtype=np.float32),
        "k": np.zeros((2, 1, 4), dtype=np.float32),
        "alpha": np.zeros((2, 1), dtype=np.float32),
        "beta": np.zeros((2, 1), dtype=np.float32),
    }
    dl_mod._lift_dual_lens_pass(
        lst, x,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(top_k_qk_heads=1, top_k_btga_heads=1, top_k_mlp_units=2, top_k_ov_units=2, skip_local_causal=True),
        scores=sc, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
        base_run=run, shared_io=shared_io,
    )
    assert "draft_entropy_cache" in shared_io and len(shared_io["draft_entropy_cache"]) > 0
    (l_k, s_k), ent_runtime = next(iter(shared_io["draft_entropy_cache"].items()))
    # Build exact draft logits at `(l_k, s_k)` and evaluate the EXACT emitted shrdlu `draft-entropy` AST!
    draft_lg = (run.resid[f"L{l_k} {s_k}"].float() @ torch.from_numpy(reads).float().T)  # [B, T, V]
    # Express draft_lg in shrdlu by evaluating the emitted AST on a 1-sample/multi-sample test program
    # using a clean token-keyed vec of the exact logits at each (b, t), or directly via shrdlu.eval_program!
    # Build a synthetic shrdlu program whose `draft` equals `draft_lg` for `x_idx` (`b=0, t=0..T-1`)
    draft_vec_cases = [
        [["=", "pos", t], ["vec", *[float(v) for v in draft_lg[0, t].tolist()]]]
        for t in range(T)
    ]
    prog = shrdlu.Program(
        arch="btga", n=T, vocab=V, out=V, readout="all", bidirectional=False, ape=True,
        body=[
            ["define", "draft", ["cond", *draft_vec_cases, ["else", ["vec-of", ["c", "out"], 0.0]]]],
            ["define", "top", ["argmax", "draft"]],
            [
                "define",
                "draft-entropy",
                [
                    "let",
                    [["d", ["-", ["ref", "draft", "top"], "draft"]]],
                    ["-", ["+", ["/", 1.0, ["+", 1.0, ["*", "d", "d"]]]], 1.0],
                ],
            ],
            ["vec-of", ["c", "out"], "draft-entropy"],
        ],
    )
    assert shrdlu.check_program(prog) == []
    ev = shrdlu.eval_program(prog, x[:1])
    ent_shrdlu = ev.value.data[0, :, 0].float().numpy()
    assert np.allclose(ent_runtime[0], ent_shrdlu, atol=1e-5, rtol=1e-5)
    assert float(ent_runtime.min()) >= -1e-5 and float(ent_runtime.max()) <= float(V - 1) + 1e-4


def test_wave4d_kv_scan_flip_decay_zero_non_write_step():
    """[P1] `_sim_kv_get` (`mode='flip'`, `'add'`, `'overwrite'`) with `decay == 0.0` on non-write steps
    segments uniformly by `(b, seg_id, key)` and matches the exact recurrence AND `shrdlu.eval_program`."""
    from tga_algzoo.decompile.lifters.bgdn import _precompute_kv_decay, _sim_kv_get, _sim_kv_match

    # Construct explicit non-write reset steps between writes to the same key k=1:
    # t:   0    1    2    3    4    5    6    7    8    9
    # k:   1    2    1   -1   -1    1    2    1   -1    1
    # dec: 1.0  0.9  0.8  0.0  0.9  0.7  0.0  0.8  0.9  0.6
    # Notice t=3 has dec=0.0 & k=-1 (non-write reset!), and t=6 has dec=0.0 & k=2 (write to different key!)
    k_arr = np.array([
        [1, 2, 1, -1, -1, 1, 2, 1, -1, 1],
        [0, 0, -1, 0, -1, 0, 0, -1, 0, 0],
    ], dtype=np.int64)
    q_arr = np.array([
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ], dtype=np.int64)
    v_arr = np.array([
        [1.5, 0.4, -0.7, 9.9, 8.8, 2.0, -1.2, 0.5, 7.7, -0.3],
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    ], dtype=np.float64)
    dec_arr = np.array([
        [1.0, 0.9, 0.8, 0.0, 0.9, 0.7, 0.0, 0.8, 0.9, 0.6],
        [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.5, 0.0, 1.0, 0.5],
    ], dtype=np.float64)

    def _exact_step_recurrence(k_a, v_a, q_a, d_a, mode):
        B_s, T_s = k_a.shape
        out = np.zeros((B_s, T_s), dtype=np.float64)
        fnd = np.zeros((B_s, T_s), dtype=bool)
        for b in range(B_s):
            S: dict[int, float] = {}
            for t in range(T_s):
                d_t = float(d_a[b, t])
                if d_t == 0.0:
                    S.clear()
                else:
                    for kk in list(S.keys()):
                        S[kk] *= d_t
                kt = int(k_a[b, t])
                if kt >= 0:
                    vt = float(v_a[b, t])
                    if mode == "overwrite":
                        S[kt] = vt
                    elif mode == "add":
                        S[kt] = S.get(kt, 0.0) + vt
                    elif mode == "flip":
                        S[kt] = 2.0 * vt - S.get(kt, 0.0)
                qt = int(q_a[b, t])
                if qt >= 0 and qt in S:
                    out[b, t] = S[qt]
                    fnd[b, t] = True
        return out, fnd

    # Test BOTH uncached AND precomputed (unsegmented) match passed into `_sim_kv_get`!
    pm_unseg = _sim_kv_match(k_arr, q_arr, need_index=True)
    for mode in ("overwrite", "add", "flip"):
        ref_v, ref_f = _exact_step_recurrence(k_arr, v_arr, q_arr, dec_arr, mode)
        got_v1, got_f1 = _sim_kv_get(k_arr, v_arr, q_arr, decay=dec_arr, mode=mode)
        _, dec_meta = _precompute_kv_decay(dec_arr, k_arr.shape[1], mode)
        got_v2, got_f2 = _sim_kv_get(
            k_arr, v_arr, q_arr, decay=dec_arr, mode=mode,
            precomputed_match=pm_unseg, precomputed_log_c=dec_meta,
        )
        assert np.array_equal(got_f1, ref_f), f"found mismatch (direct) for mode={mode}"
        assert np.array_equal(got_f2, ref_f), f"found mismatch (precomputed) for mode={mode}"
        assert np.allclose(got_v1, ref_v, atol=1e-12, rtol=1e-12), f"value mismatch (direct) for mode={mode}"
        assert np.allclose(got_v2, ref_v, atol=1e-12, rtol=1e-12), f"value mismatch (precomputed) for mode={mode}"
        # Specifically verify non-write reset steps (t=3, 4 and t=6 for batch 0) wiped key 1!
        assert not got_f1[0, 3] and not got_f1[0, 4] and not got_f1[0, 6]
        assert got_v1[0, 3] == 0.0 and got_v1[0, 4] == 0.0 and got_v1[0, 6] == 0.0

    # Cross-check `mode="flip"` with non-write `decay == 0.0` directly against `shrdlu.eval_program`!
    T_s = k_arr.shape[1]
    k_cases = [[["=", "pos", t], int(k_arr[0, t]) if k_arr[0, t] >= 0 else "'none"] for t in range(T_s)]
    v_cases = [[["=", "pos", t], float(v_arr[0, t])] for t in range(T_s)]
    d_cases = [[["=", "pos", t], float(dec_arr[0, t])] for t in range(T_s)]
    prog = shrdlu.Program(
        arch="hybrid", n=T_s, vocab=4, out=4, readout="all", bidirectional=False, ape=True,
        body=[
            ["define", "ks", ["cond", *k_cases, ["else", "'none"]]],
            ["define", "vs", ["cond", *v_cases, ["else", 0.0]]],
            ["define", "ds", ["cond", *d_cases, ["else", 1.0]]],
            ["define", "out-flip", ["ref", ["scan-dict~", "ds", "ks", "vs", "'flip"], 1, 0.0]],
            ["vec-of", ["c", "out"], "out-flip"],
        ],
    )
    assert shrdlu.check_program(prog) == []
    ev = shrdlu.eval_program(prog, torch.zeros((1, T_s), dtype=torch.long))
    got_flip, _ = _sim_kv_get(k_arr[:1], v_arr[:1], q_arr[:1], decay=dec_arr[:1], mode="flip")
    assert np.allclose(got_flip[0], ev.value.data[0, :, 0].double().numpy(), atol=1e-6, rtol=1e-6)


def test_wave4d_mid_layer_bigram_seeder_masks_t0_bos():
    """[P1] Activation-first mid-layer bigram seeder masks out `t == 0` so BOS spikes NEVER create
    spurious bigrams with token ID `0`, and real `t >= 1` bigrams still lift even alongside BOS spikes."""
    from tga_algzoo.decompile.lifters.mlp import _lift_split_swiglu_circuits

    rng = np.random.default_rng(4003)
    B, vs, T, d, V = 48, 32, 20, 16, 32
    embed = rng.normal(0.0, 0.2, size=(V, d)).astype(np.float32)
    reads = rng.normal(0.0, 0.2, size=(V, d)).astype(np.float32)
    layers = [_make_bgdn_unit_layer(d, 1, 2, 4) for _ in range(3)]
    for m_i in (0, 1):
        layers[2].mlp[m_i, 0] = rng.normal(0.0, 0.02, size=d).astype(np.float32)
        layers[2].mlp[m_i, 1] = rng.normal(0.0, 0.02, size=d).astype(np.float32)
        layers[2].mlp[m_i, 2] = rng.normal(0.0, 0.5, size=d).astype(np.float32)

    lst = asm.Listing(
        arch="bgdn", n=T, d=d, heads=1, head_dim=2, mlp_dim=4,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=layers, reads=reads,
    )
    # Build inputs where token 5 appears at t == 0 (BOS) AND also at t >= 1 preceded by random tokens (including 0!),
    # while MLP 0 fires ONLY at t == 0 on token 5 (pure BOS!).
    # MLP 1 fires massively at t == 0 (BOS) AND on exact t >= 1 bigram (7 -> 13).
    x_np = rng.integers(1, V, size=(B, T), dtype=np.int64)
    x_np[:, 0] = 5  # BOS token is 5 on every sequence
    for bi in range(B):
        # Put (0 -> 5) at t >= 1 so token 0 is present in lag-1, and also distractors for 7 and 13
        x_np[bi, 2] = 0
        x_np[bi, 3] = 5
        x_np[bi, 5] = 7
        x_np[bi, 6] = 4
        x_np[bi, 8] = 3
        x_np[bi, 9] = 13
        t_hit = 12 + (bi % 4)
        x_np[bi, t_hit - 1] = 7
        x_np[bi, t_hit] = 13

    prev1 = np.concatenate([np.full((B, 1), -1, dtype=np.int64), x_np[:, :-1]], axis=1)
    pos_t = np.broadcast_to(np.arange(T, dtype=np.int64)[None, :], (B, T))
    mlp2 = np.zeros((B, T, 4), dtype=np.float32)
    # MLP 0: pure t == 0 spike when in == 5 (must NEVER lift as `(and (= (prev in 1) 0) (= in 5))`!)
    mlp2[:, :, 0] = np.where((pos_t == 0) & (x_np == 5), 6.0, 0.0).astype(np.float32) + 0.02 * rng.normal(size=(B, T)).astype(np.float32)
    # MLP 1: huge BOS spike at t == 0 (would fill top-k_pk if t == 0 were not masked!) + clean (7 -> 13) bigram at t >= 1
    mlp2[:, :, 1] = (
        np.where((prev1 == 7) & (x_np == 13) & (pos_t >= 1), 4.0, 0.0).astype(np.float32)
        + np.where(pos_t == 0, 0.0, 0.0).astype(np.float32)
        + 0.02 * rng.normal(size=(B, T)).astype(np.float32)
    )
    # Put 10 massive t == 0 outlier spikes on MLP 1 (small enough not to ruin R^2 of the bigram, large enough to dominate top peaks!)
    mlp2[:6, 0, 1] = 8.0

    run = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L2 mlp": torch.zeros((B, T, d)), "output": torch.zeros((B, T, d))},
        layers=[
            {"mixer": "bgdn", "ov": torch.zeros((B, T, 2)), "mlp": torch.zeros((B, T, 4))},
            {"mixer": "bgdn", "ov": torch.zeros((B, T, 2)), "mlp": torch.zeros((B, T, 4))},
            {"mixer": "bgdn", "ov": torch.zeros((B, T, 2)), "mlp": torch.from_numpy(mlp2)},
        ],
        writes={}, units={},
    )
    added = _lift_split_swiglu_circuits(
        lst, run, x_np[:vs], x_np[vs:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=True),
        scores={"ov": np.zeros((3, 1, 2)), "mlp": np.ones((3, 4))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(2, 3), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={}, stream_info={}, stream_exprs=[],
        combine_rules=[], refine_rules=[], circuits=[], used_names=set(), rho_out_tr=1.0,
        stream_stats=None, include_single_factor=False,
    )
    # MLP 0 must NOT lift as a spurious bigram with token 0!
    m0_c = [c for c in added if "L2 MLP 0" in [u.rstrip("+-") for u in c.units]]
    for c in m0_c:
        assert "prev" not in repr(c.expr), f"spurious BOS bigram leaked on MLP 0: {c.expr}"
    # MLP 1 MUST cleanly discover the (7 -> 13) bigram despite t == 0 spikes!
    m1_c = [c for c in added if "L2 MLP 1" in [u.rstrip("+-") for u in c.units]]
    assert len(m1_c) == 1 and m1_c[0].kind == "swiglu-conj" and m1_c[0].expr[0] == "and"
    assert m1_c[0].metrics["r2_va"] >= 0.85


def test_wave4d_scan_dict_large_v_hard_kv_guard():
    """[P0-Perf] When `V > cfg.max_discrete_table` (even with `a_med < 0.98`), Family 3 associative QK-slot
    emits hard `dict-lookup` instead of dense `V`-dim `(scan-dict~ ... (one-hot ...))`."""
    from tga_algzoo.decompile import dual_lens as dl_mod

    rng = np.random.default_rng(4004)
    B, T, d, V, D = 16, 14, 12, 32, 12
    embed = rng.normal(0.0, 0.2, size=(V, d)).astype(np.float32)
    reads = rng.normal(0.0, 0.2, size=(V, d)).astype(np.float32)
    ly0 = _make_bgdn_unit_layer(d, heads=1, head_dim=D, mlp_dim=2)
    ly0.q_conv[0, :, :] = 0.0
    ly0.q_conv[0, :, -1] = 1.0  # q_lag = 0
    ly0.k_conv[0, :, :] = 0.0
    ly0.k_conv[0, :, -2] = 1.0  # k_lag = 1
    ly0.v_conv[0, :, :] = 0.0
    ly0.v_conv[0, :, -1] = 1.0  # dom_v_lag = 0
    ly0.ov[0, :, :, :] = rng.normal(0.0, 0.2, size=(D, 3, d)).astype(np.float32)
    lst = asm.Listing(
        arch="bgdn", n=T, d=d, heads=1, head_dim=D, mlp_dim=2,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=np.zeros((T, d), dtype=np.float32), layers=[ly0], reads=reads,
    )
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    x_np[:, 7:12] = x_np[:, 1:6]  # ensure plenty of induction matches
    # Build clean Q/K slot vectors where `q_routed[b, t] . k[b, s]` is large iff `x[b, t] == x[b, s-1]`
    slot_vecs = rng.normal(0.0, 1.0, size=(V, D)).astype(np.float32)
    slot_vecs /= np.linalg.norm(slot_vecs, axis=1, keepdims=True)
    q_routed = slot_vecs[x_np][:, :, None, :]  # [B, T, 1, D]
    prev1 = np.concatenate([np.full((B, 1), -1, dtype=np.int64), x_np[:, :-1]], axis=1)
    k_vec = np.zeros((B, T, 1, D), dtype=np.float32)
    k_vec[:, 1:, 0, :] = slot_vecs[prev1[:, 1:]]

    run = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L0 attn": torch.zeros((B, T, d)), "L0 mlp": torch.zeros((B, T, d)), "output": torch.zeros((B, T, d))},
        layers=[{
            "mixer": "bgdn",
            "q": torch.from_numpy(q_routed),
            "q_routed": torch.from_numpy(q_routed),
            "k": torch.from_numpy(k_vec),
            "ov": torch.from_numpy(rng.normal(0.0, 1.0, size=(B, T, D)).astype(np.float32)),
            "alpha": torch.full((B, T, 1), 0.85, dtype=torch.float32),  # < 0.98!
            "beta": torch.full((B, T, 1), 0.60, dtype=torch.float32),
            "mlp": torch.zeros((B, T, 2)),
        }],
        writes={}, units={},
    )
    sc = {
        "ov": np.ones((1, 1, D), dtype=np.float32),
        "mlp": np.zeros((1, 2), dtype=np.float32),
        "q": np.ones((1, 1, D), dtype=np.float32),
        "k": np.ones((1, 1, D), dtype=np.float32),
        "alpha": np.ones((1, 1), dtype=np.float32),
        "beta": np.ones((1, 1), dtype=np.float32),
    }
    # 1. With `max_discrete_table = 16 < V = 32`, the large-V guard MUST emit hard `dict-lookup` (NO `one-hot`!)
    res_hi = dl_mod._lift_dual_lens_pass(
        lst, torch.from_numpy(x_np),
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(
            top_k_qk_heads=2, top_k_btga_heads=0, top_k_mlp_units=0, top_k_ov_units=0,
            max_discrete_table=16, skip_local_causal=True,
        ),
        scores=sc, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
        base_run=run,
    )
    kv_entries = [c for c in res_hi.provenance if c.get("kind") == "kv-get"]
    assert len(kv_entries) >= 1
    assert "dict-lookup" in res_hi.text
    assert "scan-dict~" not in res_hi.text
    assert "(one-hot" not in res_hi.text
    assert res_hi.stats["check_issues"] == []

    # 2. Control: with `max_discrete_table = 64 >= V = 32`, decaying `a_med = 0.85` still emits `scan-dict~`!
    res_lo = dl_mod._lift_dual_lens_pass(
        lst, torch.from_numpy(x_np),
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(
            top_k_qk_heads=2, top_k_btga_heads=0, top_k_mlp_units=0, top_k_ov_units=0,
            max_discrete_table=64, skip_local_causal=True,
        ),
        scores=sc, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
        base_run=run,
    )
    assert "scan-dict~" in res_lo.text
    assert res_lo.stats["check_issues"] == []


def test_wave4d_soft_eq_ob_t_log_t_exact_parity_vs_dense():
    """[P1-Perf] O(B * T) (bool) / O(B * T log T) (int) `_sim_select_soft_eq` & `_precompute_soft_eq_index`
    match exact dense `[B, T, T]` softmax reference to < 1e-12 across bool, int (incl. negative), and float."""
    from tga_algzoo.decompile.lifters.btga import (
        _apply_soft_eq_index,
        _precompute_soft_eq_index,
        _sim_select_soft_eq,
    )

    def _dense_soft_eq_ref(fq, fk, v, *, causal):
        T_s = fq.shape[1]
        sc = (np.abs(fq[:, :, None] - fk[:, None, :]) < 1e-6).astype(np.float64)
        if causal:
            cm = np.triu(np.ones((T_s, T_s), dtype=bool), 1)[None]
            sc = np.where(cm, -1e9, sc)
        sc_max = sc.max(axis=-1, keepdims=True)
        ex = np.exp(sc - sc_max)
        if causal:
            ex = np.where(cm, 0.0, ex)
        w = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)
        return np.einsum("bts,bs->bt", w, v)

    rng = np.random.default_rng(4005)
    B, T = 6, 25
    v_arr = rng.normal(0.0, 2.0, size=(B, T)).astype(np.float64)

    # 1. Boolean streams (both fq == fk and fq != fk)
    bq = rng.random((B, T)) < 0.4
    bk = rng.random((B, T)) < 0.6
    for causal in (True, False):
        for fq_i, fk_i in ((bq, bq), (bq, bk), (bq.astype(np.float32), bk.astype(np.float32))):
            idx_o = _precompute_soft_eq_index(fq_i, fk_i, causal=causal)
            assert idx_o["mode"] == "bool"
            got1 = _apply_soft_eq_index(idx_o, v_arr)
            got2 = _sim_select_soft_eq(fq_i, fk_i, v_arr, causal=causal)
            ref = _dense_soft_eq_ref(fq_i.astype(np.float64), fk_i.astype(np.float64), v_arr, causal=causal)
            assert np.allclose(got1, ref, atol=1e-12, rtol=1e-12)
            assert np.allclose(got2, ref, atol=1e-12, rtol=1e-12)

    # 2. Multi-category integer streams (including negative values and missing keys!)
    iq = rng.integers(-3, 5, size=(B, T), dtype=np.int64)
    ik = rng.integers(-3, 5, size=(B, T), dtype=np.int64)
    for causal in (True, False):
        for fq_i, fk_i in ((iq, iq), (iq, ik)):
            idx_o = _precompute_soft_eq_index(fq_i, fk_i, causal=causal)
            assert idx_o["mode"] == "int"
            got = _sim_select_soft_eq(fq_i, fk_i, v_arr, causal=causal)
            ref = _dense_soft_eq_ref(fq_i.astype(np.float64), fk_i.astype(np.float64), v_arr, causal=causal)
            assert np.allclose(got, ref, atol=1e-12, rtol=1e-12)

    # 3. Discrete float streams
    levels = np.array([-1.25, 0.0, 0.5, 2.75], dtype=np.float64)
    fq_f = levels[rng.integers(0, len(levels), size=(B, T))]
    fk_f = levels[rng.integers(0, len(levels), size=(B, T))]
    for causal in (True, False):
        got = _sim_select_soft_eq(fq_f, fk_f, v_arr, causal=causal)
        ref = _dense_soft_eq_ref(fq_f, fk_f, v_arr, causal=causal)
        assert np.allclose(got, ref, atol=1e-12, rtol=1e-12)


def test_wave4d_recruit_cache_lru1_cpu_ava_and_chunked_kurtosis():
    """[P1/P2-Perf] `LiftContext._recruit_caches` caps to LRU=1 with `A_va` on CPU, and chunked
    `_excess_kurtosis` matches exact formula across > 256 columns."""
    from tga_algzoo.decompile.lifters.context import LiftContext, _excess_kurtosis

    # 1. Chunked `_excess_kurtosis` parity across 600 cols (> 256 chunk size)
    rng = np.random.default_rng(4006)
    mat = rng.standard_t(df=4.0, size=(200, 600)).astype(np.float32)
    got_k = _excess_kurtosis(mat)
    xf = mat.astype(np.float32)
    xc = xf - xf.mean(axis=0, keepdims=True)
    v = np.maximum(np.mean(xc * xc, axis=0), 1e-12)
    ref_k = (np.mean((xc * xc) ** 2, axis=0) / (v * v) - 3.0).astype(np.float64)
    assert np.allclose(got_k, ref_k, atol=1e-5, rtol=1e-5)

    # 2. `LiftContext.recruit_cache` LRU=1 + `A_va` stays on CPU
    lst = _make_heterogeneous_routed_listing(seed=4007)
    x = torch.randint(0, 32, (8, 10), generator=torch.Generator().manual_seed(4008))
    run = interp.interpret(lst, x, dtype=torch.float32, defer_units=False)
    evicted: list[int] = []
    ctx = LiftContext(
        lst, run, 4, torch.device("cpu"), torch.float32,
        torch.from_numpy(lst.embed), None,
        lambda li, ka: run.layers[li][ka].detach().float().cpu().numpy(),
        evict_cpu_fn=lambda li: evicted.append(li),
        x_tr=x[:4].numpy(),
    )
    rc0 = ctx.recruit_cache(0)
    assert rc0 is not None and rc0.A_va.device.type == "cpu"
    assert len(ctx._recruit_caches) == 1
    rc1 = ctx.recruit_cache(1)
    assert rc1 is not None and rc1.A_va.device.type == "cpu"
    assert len(ctx._recruit_caches) == 1 and 0 not in ctx._recruit_caches and 1 in ctx._recruit_caches
    ctx.evict_cpu(1)
    assert evicted == [1]

    # 3. Chunked `_lift_dual_lens_pass` (`B > chunk_size`) runs cleanly with immediate offload & non-band drop
    from tga_algzoo.decompile import dual_lens as dl_mod
    sc = {
        "ov": np.ones((lst.n_layers, 2, 16), dtype=np.float32),
        "mlp": np.ones((lst.n_layers, lst.mlp_dim), dtype=np.float32),
        "q": np.zeros((lst.n_layers, 2, 16), dtype=np.float32),
        "k": np.zeros((lst.n_layers, 2, 16), dtype=np.float32),
        "alpha": np.zeros((lst.n_layers, 2), dtype=np.float32),
        "beta": np.zeros((lst.n_layers, 2), dtype=np.float32),
    }
    res_ch = dl_mod._lift_dual_lens_pass(
        lst, x,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(
            chunk_size=3, top_k_qk_heads=1, top_k_btga_heads=1, top_k_mlp_units=2, top_k_ov_units=2,
            skip_local_causal=True,
        ),
        scores=sc, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
        layer_range=(1, 3),
    )
    assert res_ch.stats["check_issues"] == []


# --- Wave 5D Regression Tests (Round 5 Track 2 Correctness & 300M-Perf) -------------------------


def test_wave5d_copy_suppress_strict_past_ast_and_nope_guard():
    """[P0] `copy-suppress` emits strict-past `(prev in 1)` AST matching `bridges.py` bit-for-bit on APE btga & NoPE hybrid,
    and is guarded off on NoPE btga (where `prev` is illegal)."""
    from tga_algzoo.decompile.lifters.btga import _lift_btga_routing_circuits

    rng = np.random.default_rng(5001)
    d, V, H, D, T, B = 8, 8, 1, 4, 8, 16
    vs = B // 2
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    # Guarantee plenty of strict-past matches for draft == in
    x_np[:, 4] = x_np[:, 1]
    x_np[:, 6] = x_np[:, 2]
    x_tr, x_va = x_np[:vs], x_np[vs:]

    W_U = np.eye(V, d, dtype=np.float32)

    def _make_cs_listing(arch: str, pos_embed: bool) -> asm.Listing:
        ly0 = asm.Layer(
            mixer="bgdn" if arch == "hybrid" else "btga",
            q=np.zeros((H, D, d), dtype=np.float32),
            k=np.zeros((H, D, d), dtype=np.float32),
            B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
            ov=np.zeros((H, D, 3, d), dtype=np.float32),
            mlp=np.zeros((0, 3, d), dtype=np.float32),
            gamma=None if arch == "hybrid" else np.ones((H, D), dtype=np.float32),
            q_conv=np.zeros((H, D, 2), dtype=np.float32) if arch == "hybrid" else None,
            k_conv=np.zeros((H, D, 2), dtype=np.float32) if arch == "hybrid" else None,
            v_conv=np.zeros((H, D, 2), dtype=np.float32) if arch == "hybrid" else None,
            a_read=np.zeros((H, d), dtype=np.float32) if arch == "hybrid" else None,
            b_read=np.zeros((H, d), dtype=np.float32) if arch == "hybrid" else None,
            A_log=np.zeros(H, dtype=np.float32) if arch == "hybrid" else None,
            dt_bias=np.zeros(H, dtype=np.float32) if arch == "hybrid" else None,
        )
        ov1 = np.zeros((H, D, 3, d), dtype=np.float32)
        for c in range(D):
            ov1[0, c, 2] = 1.0  # non-zero W_o so all channels are unclaimed & aligned with W_U
        ly1 = asm.Layer(
            mixer="btga",
            q=np.zeros((H, D, d), dtype=np.float32),
            k=np.zeros((H, D, d), dtype=np.float32),
            B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
            ov=ov1,
            mlp=np.zeros((0, 3, d), dtype=np.float32),
            gamma=np.ones((H, D), dtype=np.float32),
        )
        return asm.Listing(
            arch=arch, n=T, readout="all", causal=True, pos_embed=pos_embed,
            heads=H, head_dim=D, mlp_dim=0, d=d, vocab=V, out=V,
            embed=W_U.copy(), pos=np.zeros((T, d), dtype=np.float32),
            layers=[ly0, ly1], reads=W_U.copy(), conv_size=2 if arch == "hybrid" else 0,
        )

    # Synthetic attention focusing strictly on past j < t matching draft_top1 (= x_np), and negative ov on hits
    A_syn = np.zeros((B, H, T, T), dtype=np.float32)
    ov_syn = np.zeros((B, T, H * D), dtype=np.float32)
    for b in range(B):
        for t in range(T):
            past_hits = [j for j in range(t) if x_np[b, j] == x_np[b, t]]
            if past_hits:
                A_syn[b, 0, t, past_hits[-1]] = 1.0
                ov_syn[b, t, :] = -2.0
            else:
                A_syn[b, 0, t, 0] = 1.0
    run_syn = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L1 attn": torch.zeros((B, T, d))},
        layers=[{}, {"ov": torch.from_numpy(ov_syn), "A": torch.from_numpy(A_syn)}],
        writes={}, units={},
    )
    scores_syn = {
        "ov": np.ones((2, H, D), dtype=np.float32),
        "q": np.zeros((2, H, D), dtype=np.float32),
        "k": np.zeros((2, H, D), dtype=np.float32),
    }

    for arch, pos_embed, expect_emit in [("hybrid", False, True), ("btga", True, True), ("btga", False, False)]:
        lst = _make_cs_listing(arch, pos_embed)
        circuits: list = []
        refine_rules: list = []
        _lift_btga_routing_circuits(
            lst, run_syn, x_tr, x_va,
            dev=torch.device("cpu"), dt=torch.float32,
            cfg=DecompileConfig(strict_dof=False, skip_local_causal=True),
            scores=scores_syn, W_E_dt=torch.from_numpy(W_U), W_U_dt=torch.from_numpy(W_U),
            rs_lenses=None, btga_credits={}, layer_range=(1, 2),
            claimed_ov=set(), claimed_mlp=set(), lifted_unit_dof={}, unit_to_stream={},
            stream_info={}, stream_exprs=[], combine_rules=[], refine_rules=refine_rules,
            circuits=circuits, used_names=set(), rho_out_tr=1.0,
            layer_draft_top1=lambda _l, _s: x_np,
        )
        cs_entries = [c for c in circuits if c.kind == "copy-suppress"]
        if not expect_emit:
            assert cs_entries == [], f"NoPE btga must not emit prev-based copy-suppress, got {cs_entries}"
            continue
        assert len(cs_entries) == 1
        rule_cs = cs_entries[0].expr
        rule_txt = shrdlu.format_expr(rule_cs)
        assert "(prev in 1)" in rule_txt, f"expected strict-past (prev in 1), got {rule_txt}"

        # Verify shrdlu check_program & eval_program match runtime bridges.py strict-past j < t semantics bit-for-bit!
        hdr = "(btga ape" if (arch == "btga" and pos_embed) else "(hybrid"
        src = (
            f"{hdr} (n 4) (in {V}) (out {V}) (readout all) "
            f"(define draft (* (one-hot in) 2.0)) "
            f"(define top (argmax draft)) "
            f"(+ draft {rule_txt}))"
        )
        prog = shrdlu.parse_program(src)
        assert shrdlu.check_program(prog) == []
        x_chk = torch.tensor([[0, 1, 2, 3], [0, 1, 0, 2], [0, 0, 0, 0]], dtype=torch.long)
        ev = shrdlu.eval_program(prog, x_chk)
        logits = ev.value.data
        draft = torch.zeros_like(logits)
        draft.scatter_(-1, x_chk.unsqueeze(-1), 2.0)
        delta = logits - draft
        # Distinct [0, 1, 2, 3]: never fires (delta == 0.0 everywhere, even at t=0!)
        assert torch.allclose(delta[0], torch.zeros_like(delta[0]), atol=1e-6)
        # Repeat [0, 1, 0, 2]: fires strictly at t=2 on token 0, zero elsewhere
        assert torch.allclose(delta[1, [0, 1, 3]], torch.zeros((3, V), dtype=delta.dtype), atol=1e-6)
        assert float(delta[1, 2, 0]) < -0.05
        assert torch.allclose(delta[1, 2, 1:], torch.zeros(V - 1, dtype=delta.dtype), atol=1e-6)
        # All-zeros [0, 0, 0, 0]: t=0 does NOT fire; t=1,2,3 fire on token 0
        assert torch.allclose(delta[2, 0], torch.zeros(V, dtype=delta.dtype), atol=1e-6)
        assert all(float(delta[2, t, 0]) < -0.05 for t in (1, 2, 3))


def test_wave5d_bgdn_hard_latch_bool_default_and_multich_val_no_leak():
    """[P0/P2] Hard `latch` on `bool` upstream stream emits `#f` (passes `check_program`), and
    multi-channel `bgdn` selection chooses `best_ch` strictly on train without held-out val leakage."""
    from tga_algzoo.decompile.lifters.bgdn import _lift_bgdn_multislot_kv, _sim_latch_val, _sim_reset_count

    rng = np.random.default_rng(5002)
    d, V, H, D, T, B = 8, 8, 1, 4, 10, 24
    vs = B // 2
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    x_tr, x_va = x_np[:vs], x_np[vs:]
    W_E = np.eye(V, d, dtype=np.float32)

    # 1. Hard latch on bool-typed upstream stream (`a_med = 0.96 >= 0.90`)
    ly = asm.Layer(
        mixer="bgdn",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        q_conv=np.zeros((H, D, 2), dtype=np.float32),
        k_conv=np.zeros((H, D, 2), dtype=np.float32),
        v_conv=np.zeros((H, D, 2), dtype=np.float32),
        a_read=np.zeros((H, d), dtype=np.float32),
        b_read=np.zeros((H, d), dtype=np.float32),
        A_log=np.zeros(H, dtype=np.float32),
        dt_bias=np.zeros(H, dtype=np.float32),
    )
    # Peak b_read on token 2 (control write trigger), W_v aligned with upstream write_dir e_0
    ly.b_read[0, 2] = 5.0
    ly.ov[0, 0, 1, 0] = 3.0
    ly.ov[0, 0, 2, 1] = 2.0
    ly.v_conv[0, 0, -1] = 1.0
    lst = asm.Listing(
        arch="hybrid", n=T, readout="all", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=0, d=d, vocab=V, out=V,
        embed=W_E.copy(), pos=np.zeros((T, d), dtype=np.float32),
        layers=[ly], reads=W_E.copy(), conv_size=2,
    )
    b_up_all = np.zeros_like(x_np, dtype=bool)
    b_up_all[:, 1:] = (x_np[:, :-1] >= 4)  # lagged bool stream that varies independently on x == 2
    latch_all, _ = _sim_latch_val(x_np == 2, b_up_all.astype(np.float64))
    ov_syn = np.zeros((B, T, H * D), dtype=np.float32)
    ov_syn[:, :, 0] = latch_all.astype(np.float32)
    alpha_syn = np.full((B, T, H), 0.96, dtype=np.float32)
    beta_syn = np.full((B, T, H), 0.5, dtype=np.float32)
    run_syn = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={},
        layers=[{"ov": torch.from_numpy(ov_syn), "alpha": torch.from_numpy(alpha_syn), "beta": torch.from_numpy(beta_syn)}],
        writes={}, units={},
    )
    wd0 = np.zeros(d, dtype=np.float32)
    wd0[0] = 1.0
    stream_info = {
        "b_up": {
            "kind": "bool",
            "act_tr": b_up_all[:vs].astype(np.float32),
            "act_va": b_up_all[vs:].astype(np.float32),
            "bool_tr": b_up_all[:vs],
            "bool_va": b_up_all[vs:],
            "gloss": "(= in 1)",
            "layer": -1,
            "sublayer": "embed",
            "write_dir": wd0,
        }
    }
    scores_syn = {
        "ov": np.ones((1, H, D), dtype=np.float32),
        "alpha": np.ones((1, H), dtype=np.float32),
        "beta": np.ones((1, H), dtype=np.float32),
    }
    circuits_l: list = []
    _lift_bgdn_multislot_kv(
        lst, run_syn, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=False, skip_local_causal=True),
        scores=scores_syn, W_E_dt=torch.from_numpy(W_E), W_U_dt=torch.from_numpy(W_E),
        rs_lenses=None, layer_range=(0, 1),
        claimed_ov=set(), claimed_mlp=set(), lifted_unit_dof={}, unit_to_stream={},
        stream_info=stream_info, stream_exprs=[], combine_rules=[],
        circuits=circuits_l, used_names=set(), rho_out_tr=1.0,
    )
    latch_c = [c for c in circuits_l if c.kind == "bgdn-latch"]
    assert len(latch_c) >= 1
    l_ex = latch_c[0].expr
    assert l_ex[0] == "latch" and l_ex[2] == "b_up" and l_ex[3] is False, f"expected hard bool latch with #f default, got {l_ex!r}"
    prog_l = shrdlu.parse_program(
        f"(hybrid (n {T}) (in {V}) (out {V}) (readout all) "
        f"(define b_up (>= (prev in 1) 4)) "
        f"(define l {shrdlu.format_expr(l_ex)}) "
        f"(* (one-hot in) (if l 1.0 0.0)))"
    )
    assert shrdlu.check_program(prog_l) == []
    assert shrdlu.eval_program(prog_l, torch.from_numpy(x_va[:2])).value.data.shape == (2, T, V)

    # 2. Multi-channel val-selection bias check: ch 0 wins train r2_tr (1.0) vs ch 1 (0.85),
    #    ch 0 is pure noise on val while ch 1 matches val -> must reject without falling back to ch 1!
    ly2 = asm.Layer(
        mixer="bgdn",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        q_conv=np.zeros((H, D, 2), dtype=np.float32),
        k_conv=np.zeros((H, D, 2), dtype=np.float32),
        v_conv=np.zeros((H, D, 2), dtype=np.float32),
        a_read=np.zeros((H, d), dtype=np.float32),
        b_read=np.zeros((H, d), dtype=np.float32),
        A_log=np.zeros(H, dtype=np.float32),
        dt_bias=np.zeros(H, dtype=np.float32),
    )
    ly2.a_read[0, 2] = -5.0  # triggers reset_cands on token 2
    ly2.ov[0, 0, 2, 0] = 2.0
    ly2.ov[0, 1, 2, 1] = 2.0
    lst2 = asm.Listing(
        arch="hybrid", n=T, readout="all", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=0, d=d, vocab=V, out=V,
        embed=W_E.copy(), pos=np.zeros((T, d), dtype=np.float32),
        layers=[ly2], reads=W_E.copy(), conv_size=2,
    )
    rc_all = _sim_reset_count(x_np == 2).astype(np.float32)
    ov2 = np.zeros((B, T, H * D), dtype=np.float32)
    ov2[:vs, :, 0] = rc_all[:vs]  # r2_tr = 1.0
    ov2[vs:, :, 0] = rng.normal(0.0, 2.0, size=(B - vs, T)).astype(np.float32)  # fails val
    ov2[:vs, :, 1] = rc_all[:vs] + rng.normal(0.0, 0.45, size=(vs, T)).astype(np.float32)  # lower r2_tr (~0.85)
    ov2[vs:, :, 1] = rc_all[vs:]  # would pass val if leaked!
    run2 = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L0 attn": torch.zeros((B, T, d))},
        layers=[{"ov": torch.from_numpy(ov2), "alpha": np.full((B, T, H), 0.85, dtype=np.float32), "beta": np.full((B, T, H), 0.5, dtype=np.float32)}],
        writes={}, units={},
    )
    run2.layers[0]["alpha"] = torch.from_numpy(run2.layers[0]["alpha"])
    run2.layers[0]["beta"] = torch.from_numpy(run2.layers[0]["beta"])
    circuits_nl: list = []
    _lift_bgdn_multislot_kv(
        lst2, run2, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=False, skip_local_causal=True),
        scores=scores_syn, W_E_dt=torch.from_numpy(W_E), W_U_dt=torch.from_numpy(W_E),
        rs_lenses=None, layer_range=(0, 1),
        claimed_ov=set(), claimed_mlp=set(), lifted_unit_dof={}, unit_to_stream={},
        stream_info={}, stream_exprs=[], combine_rules=[],
        circuits=circuits_nl, used_names=set(), rho_out_tr=1.0,
    )
    assert [c for c in circuits_nl if c.kind == "bgdn-counter"] == []


def test_wave5d_btga_route_wg_gated_stream_info_val_no_leak_and_int_stream():
    """[P1/P2] `btga-route` stores gated `act_tr`/`act_va` in `stream_info`, decides `W_g` gate & channel
    strictly on train (zero `x_va` leakage), and preserves `int`-kind upstream values & kind."""
    from tga_algzoo.decompile.lifters.btga import _lift_btga_routing_circuits, _sim_last_where

    rng = np.random.default_rng(5003)
    d, V, H, D, T, B = 8, 8, 1, 4, 10, 24
    vs = B // 2
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    # Ensure gate token 3 and key token 1 occur regularly in both splits
    x_np[:, 1] = 1
    x_np[:, 3] = 3
    x_np[:, 7] = 3
    x_tr, x_va = x_np[:vs], x_np[vs:]
    W_E = np.eye(V, d, dtype=np.float32)
    scores_syn = {
        "ov": np.ones((1, H, D), dtype=np.float32),
        "q": np.ones((1, H, D), dtype=np.float32),
        "k": np.ones((1, H, D), dtype=np.float32),
    }

    def _mk_btga_layer(k_tok: int = 1, g_tok: int | None = None, v_dir_dim: int | None = None) -> asm.Listing:
        ly = asm.Layer(
            mixer="btga",
            q=np.zeros((H, D, d), dtype=np.float32),
            k=np.zeros((H, D, d), dtype=np.float32),
            B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
            ov=np.zeros((H, D, 3, d), dtype=np.float32),
            mlp=np.zeros((0, 3, d), dtype=np.float32),
            gamma=np.ones((H, D), dtype=np.float32),
        )
        ly.k[0, 0, k_tok] = 5.0
        ly.q[0, 0, k_tok] = 1.0
        ly.ov[0, 0, 2, 0] = 2.0
        if g_tok is not None:
            ly.ov[0, 0, 0, g_tok] = 6.0  # S-lens W_g peak on g_tok
        if v_dir_dim is not None:
            ly.ov[0, 0, 1, v_dir_dim] = 5.0
        return asm.Listing(
            arch="btga", n=T, readout="all", causal=True, pos_embed=True,
            heads=H, head_dim=D, mlp_dim=0, d=d, vocab=V, out=V,
            embed=W_E.copy(), pos=np.zeros((T, d), dtype=np.float32),
            layers=[ly], reads=W_E.copy(),
        )

    # Part A1: W_g gate triggers -> stream_info stores GATED act_tr and act_va matching emitted expr!
    lst_g = _mk_btga_layer(k_tok=1, g_tok=3)
    ex_ungated = (np.cumsum((x_np == 1).astype(np.int32), axis=1) > 0).astype(np.float64)
    ex_gated = np.where(x_np == 3, ex_ungated, 0.0)
    ov_g = np.zeros((B, T, H * D), dtype=np.float32)
    ov_g[:, :, 0] = ex_gated.astype(np.float32)
    run_g = interp.Run(
        logits=torch.zeros((B, T, V)), resid={"L0 attn": torch.zeros((B, T, d))},
        layers=[{"ov": torch.from_numpy(ov_g)}], writes={}, units={},
    )
    sinfo_g: dict = {}
    circ_g: list = []
    _lift_btga_routing_circuits(
        lst_g, run_g, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=False, skip_local_causal=True),
        scores=scores_syn, W_E_dt=torch.from_numpy(W_E), W_U_dt=torch.from_numpy(W_E),
        rs_lenses=None, btga_credits={}, layer_range=(0, 1),
        claimed_ov=set(), claimed_mlp=set(), lifted_unit_dof={}, unit_to_stream={},
        stream_info=sinfo_g, stream_exprs=[], combine_rules=[], refine_rules=[],
        circuits=circ_g, used_names=set(), rho_out_tr=1.0,
    )
    gated_c = [c for c in circ_g if c.kind == "btga-route" and isinstance(c.expr, list) and c.expr[0] == "if"]
    assert len(gated_c) == 1
    cn_g = gated_c[0].name
    assert np.allclose(sinfo_g[cn_g]["act_tr"], ex_gated[:vs], atol=1e-6)
    assert np.allclose(sinfo_g[cn_g]["act_va"], ex_gated[vs:], atol=1e-6)
    # Ungated has non-zero entries where x != 3, while gated stream_info must be strictly 0 there!
    assert float(np.abs(sinfo_g[cn_g]["act_tr"][x_tr != 3]).max()) == 0.0
    assert float(np.abs(sinfo_g[cn_g]["act_va"][x_va != 3]).max()) == 0.0

    # Part A2: Val-set leakage check for W_g gate selection!
    # Train matches gated (r2_gt=1.0 >> r2_t), val matches UNGATED (r2_gv low, ungated r2_v=1.0) -> must reject!
    ov_leak = np.zeros((B, T, H * D), dtype=np.float32)
    ov_leak[:vs, :, 0] = ex_gated[:vs].astype(np.float32)
    ov_leak[vs:, :, 0] = ex_ungated[vs:].astype(np.float32)
    run_leak = interp.Run(
        logits=torch.zeros((B, T, V)), resid={"L0 attn": torch.zeros((B, T, d))},
        layers=[{"ov": torch.from_numpy(ov_leak)}], writes={}, units={},
    )
    circ_leak: list = []
    _lift_btga_routing_circuits(
        lst_g, run_leak, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=False, skip_local_causal=True),
        scores=scores_syn, W_E_dt=torch.from_numpy(W_E), W_U_dt=torch.from_numpy(W_E),
        rs_lenses=None, btga_credits={}, layer_range=(0, 1),
        claimed_ov=set(), claimed_mlp=set(), lifted_unit_dof={}, unit_to_stream={},
        stream_info={}, stream_exprs=[], combine_rules=[], refine_rules=[],
        circuits=circ_leak, used_names=set(), rho_out_tr=1.0,
    )
    assert [c for c in circ_leak if c.kind == "btga-route"] == []

    # Part B: `int`-kind upstream stream preserves integer values (not binary {0, 1}) and `"kind": "int"` for lookup-last!
    lst_int = _mk_btga_layer(k_tok=1, g_tok=None, v_dir_dim=2)
    cnt_all = np.cumsum((x_np >= 4).astype(np.int64), axis=1).astype(np.float64)  # takes values 0..6
    lw_int_all, _ = _sim_last_where(x_np == 1, cnt_all, causal=True)
    ov_int = np.zeros((B, T, H * D), dtype=np.float32)
    ov_int[:, :, 0] = lw_int_all.astype(np.float32)
    run_int = interp.Run(
        logits=torch.zeros((B, T, V)), resid={"L0 attn": torch.zeros((B, T, d))},
        layers=[{"ov": torch.from_numpy(ov_int)}], writes={}, units={},
    )
    wd_int = np.zeros(d, dtype=np.float32)
    wd_int[2] = 1.0
    sinfo_int: dict = {
        "cnt_up": {
            "kind": "int",
            "act_tr": cnt_all[:vs].astype(np.float32),
            "act_va": cnt_all[vs:].astype(np.float32),
            "bool_tr": cnt_all[:vs] > 0.5,
            "bool_va": cnt_all[vs:] > 0.5,
            "gloss": "int count",
            "layer": -1,
            "sublayer": "embed",
            "write_dir": wd_int,
        }
    }
    circ_int: list = []
    _lift_btga_routing_circuits(
        lst_int, run_int, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=False, skip_local_causal=True),
        scores=scores_syn, W_E_dt=torch.from_numpy(W_E), W_U_dt=torch.from_numpy(W_E),
        rs_lenses=None, btga_credits={}, layer_range=(0, 1),
        claimed_ov=set(), claimed_mlp=set(), lifted_unit_dof={}, unit_to_stream={},
        stream_info=sinfo_int, stream_exprs=[], combine_rules=[], refine_rules=[],
        circuits=circ_int, used_names=set(), rho_out_tr=1.0,
    )
    lw_c = [c for c in circ_int if c.kind == "btga-route" and c.metrics.get("sub_kind") == "lookup-last"]
    assert len(lw_c) >= 1
    cn_int = lw_c[0].name
    assert sinfo_int[cn_int]["kind"] == "int"
    assert float(sinfo_int[cn_int]["act_tr"].max()) > 1.5
    prog_int = shrdlu.parse_program(
        f"(btga ape (n {T}) (in {V}) (out {V}) (readout all) "
        f"(define cnt_up in) "
        f"(define out_i {shrdlu.format_expr(lw_c[0].expr)}) "
        f"(* (one-hot in) (real out_i)))"
    )
    assert shrdlu.check_program(prog_int) == []

    # Part C: Multi-channel val-selection bias check in btga-route!
    lst_mc = _mk_btga_layer(k_tok=1, g_tok=None)
    lst_mc.layers[0].ov[0, 1, 2, 1] = 2.0
    ov_mc = np.zeros((B, T, H * D), dtype=np.float32)
    ov_mc[:vs, :, 0] = ex_ungated[:vs].astype(np.float32)  # r2_tr = 1.0
    ov_mc[vs:, :, 0] = rng.normal(0.0, 2.0, size=(B - vs, T)).astype(np.float32)  # fails val
    ov_mc[:vs, :, 1] = (ex_ungated[:vs] + rng.normal(0.0, 0.2, size=(vs, T))).astype(np.float32)  # lower r2_tr
    ov_mc[vs:, :, 1] = ex_ungated[vs:].astype(np.float32)  # would pass val if leaked!
    run_mc = interp.Run(
        logits=torch.zeros((B, T, V)), resid={"L0 attn": torch.zeros((B, T, d))},
        layers=[{"ov": torch.from_numpy(ov_mc)}], writes={}, units={},
    )
    circ_mc: list = []
    _lift_btga_routing_circuits(
        lst_mc, run_mc, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=False, skip_local_causal=True),
        scores=scores_syn, W_E_dt=torch.from_numpy(W_E), W_U_dt=torch.from_numpy(W_E),
        rs_lenses=None, btga_credits={}, layer_range=(0, 1),
        claimed_ov=set(), claimed_mlp=set(), lifted_unit_dof={}, unit_to_stream={},
        stream_info={}, stream_exprs=[], combine_rules=[], refine_rules=[],
        circuits=circ_mc, used_names=set(), rho_out_tr=1.0,
    )
    assert [c for c in circ_mc if c.kind == "btga-route" and c.metrics.get("sub_kind") == "exists"] == []


def test_wave5d_nope_btga_dup_copy_guard():
    """[P2] Family 4a(ii) `dup-copy` is guarded by `can_cur_pos`: NoPE `btga` never emits illegal `(prev-same ...)`,
    while APE `btga` emits `dup-copy` cleanly."""
    from tga_algzoo.decompile import dual_lens as dl_mod

    rng = np.random.default_rng(5004)
    d, V, H, D, T, B = 8, 8, 1, 4, 8, 16
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    # Ensure duplicate tokens strictly past j >= 1
    x_np[:, 4] = x_np[:, 1]
    x_np[:, 6] = x_np[:, 2]
    W_U = np.eye(V, d, dtype=np.float32)

    A_syn = np.zeros((B, H, T, T), dtype=np.float32)
    ov_syn = np.zeros((B, T, H * D), dtype=np.float32)
    for b in range(B):
        for t in range(T):
            dups = [j for j in range(1, t) if x_np[b, j] == x_np[b, t]]
            if dups:
                A_syn[b, 0, t, dups[-1]] = 1.0
                ov_syn[b, t, :] = 2.0
            else:
                A_syn[b, 0, t, 0] = 1.0
    run_syn = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={"L0 attn": torch.zeros((B, T, d)), "output": torch.ones((B, T, d))},
        layers=[{
            "ov": torch.from_numpy(ov_syn),
            "A": torch.from_numpy(A_syn),
            "q": torch.zeros((B, T, H, D)),
            "k": torch.zeros((B, T, H, D)),
        }],
        writes={}, units={},
    )
    sc = {
        "ov": np.ones((1, H, D), dtype=np.float32),
        "mlp": np.zeros((1, 0), dtype=np.float32),
        "q": np.zeros((1, H, D), dtype=np.float32),
        "k": np.zeros((1, H, D), dtype=np.float32),
        "alpha": np.zeros((1, H), dtype=np.float32),
        "beta": np.zeros((1, H), dtype=np.float32),
    }

    for pos_embed, expect_dup in [(False, False), (True, True)]:
        ov_w = np.zeros((H, D, 3, d), dtype=np.float32)
        ov_w[0, :, 2, :] = 1.0
        ly = asm.Layer(
            mixer="btga",
            q=np.zeros((H, D, d), dtype=np.float32),
            k=np.zeros((H, D, d), dtype=np.float32),
            B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
            ov=ov_w,
            mlp=np.zeros((0, 3, d), dtype=np.float32),
            gamma=np.ones((H, D), dtype=np.float32),
        )
        lst = asm.Listing(
            arch="btga", n=T, readout="all", causal=True, pos_embed=pos_embed,
            heads=H, head_dim=D, mlp_dim=0, d=d, vocab=V, out=V,
            embed=W_U.copy(), pos=np.zeros((T, d), dtype=np.float32),
            layers=[ly], reads=W_U.copy(),
        )
        res = dl_mod._lift_dual_lens_pass(
            lst, torch.from_numpy(x_np),
            dev=torch.device("cpu"), dt=torch.float32,
            cfg=DecompileConfig(
                top_k_btga_heads=1, top_k_qk_heads=0, top_k_mlp_units=0, top_k_ov_units=0,
                min_induction_mass=0.99,
                skip_local_causal=True, verify_subcircuit=False,
            ),
            scores=sc, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
            base_run=run_syn,
        )
        dup_entries = [c for c in res.provenance if c.get("kind") == "dup-copy"]
        assert res.stats["check_issues"] == []
        if expect_dup:
            assert len(dup_entries) >= 1 and "prev-same" in res.text
        else:
            assert dup_entries == [] and "prev-same" not in res.text


def test_wave5d_dual_lens_nonband_drop_unchunked_offload_and_verify_subcircuit_cap(monkeypatch):
    """[P0/P1-Perf] Off-band `"o"`/`"ov"`/`"mlp"`/`"q"`/`"k"`/`"A"` are dropped in BOTH unchunked and chunked
    paths, and `verify_subcircuit=True` skips the full-model `ab_ov_only` dict when `total_ov_cnt > 2048`."""
    from tga_algzoo.decompile import dual_lens as dl_mod

    lst = _make_heterogeneous_routed_listing(seed=5005)
    x = torch.randint(0, 32, (6, 8), generator=torch.Generator().manual_seed(5006))
    sc = {
        "ov": np.ones((lst.n_layers, 2, 16), dtype=np.float32),
        "mlp": np.ones((lst.n_layers, lst.mlp_dim), dtype=np.float32),
        "q": np.zeros((lst.n_layers, 2, 16), dtype=np.float32),
        "k": np.zeros((lst.n_layers, 2, 16), dtype=np.float32),
        "alpha": np.zeros((lst.n_layers, 2), dtype=np.float32),
        "beta": np.zeros((lst.n_layers, 2), dtype=np.float32),
    }

    captured_runs: list[interp.Run] = []
    orig_lift_ctx = dl_mod.LiftContext

    class _SpyLiftContext(orig_lift_ctx):
        def __init__(self, lst_i, base_run_i, *args, **kwargs):
            captured_runs.append(base_run_i)
            super().__init__(lst_i, base_run_i, *args, **kwargs)

    monkeypatch.setattr(dl_mod, "LiftContext", _SpyLiftContext)

    dropped_nonband = {"q", "q_routed", "k", "A", "o", "ov", "mlp", "alpha", "beta", "out_raw", "attn write", "mlp write"}
    dropped_always = {"out_raw", "attn write", "mlp write"}

    # Test BOTH unchunked (`chunk_size=16 >= B=6`) and chunked (`chunk_size=2 < B=6`)!
    for cs in (16, 2):
        captured_runs.clear()
        res = dl_mod._lift_dual_lens_pass(
            lst, x,
            dev=torch.device("cpu"), dt=torch.float32,
            cfg=DecompileConfig(
                chunk_size=cs, top_k_qk_heads=1, top_k_btga_heads=1, top_k_mlp_units=2, top_k_ov_units=2,
                skip_local_causal=True, verify_subcircuit=True,
            ),
            scores=sc, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
            layer_range=(1, 3),
        )
        assert res.stats["check_issues"] == []
        assert len(captured_runs) == 1
        br = captured_runs[0]
        # Off-band layers 0 and 3 drop all heavy keys (including "o", "ov", "mlp")
        for off_l in (0, 3):
            assert dropped_nonband.isdisjoint(br.layers[off_l].keys()), (
                f"chunk_size={cs} leaked off-band keys on L{off_l}: {dropped_nonband & set(br.layers[off_l].keys())}"
            )
        # In-band layers 1 and 2 drop always-unused keys while retaining "ov" and "mlp"
        for in_l in (1, 2):
            assert dropped_always.isdisjoint(br.layers[in_l].keys())
            assert "ov" in br.layers[in_l] and "mlp" in br.layers[in_l]

    monkeypatch.undo()

    # Part B: `verify_subcircuit=True` skips `ab_ov_only` dict when `total_ov_cnt > 2048` (300M scale guard),
    #         and still runs it when `total_ov_cnt <= 2048` and `layer_range is None`!
    rng = np.random.default_rng(5007)
    d_s, V_s, T_s, B_s = 4, 8, 4, 4
    x_s = torch.randint(0, V_s, (B_s, T_s), generator=torch.Generator().manual_seed(5008))

    def _mk_tiny_ov_listing(L_n: int, H_n: int, D_n: int) -> asm.Listing:
        layers_n = [
            asm.Layer(
                mixer="btga",
                q=(rng.standard_normal((H_n, D_n, d_s)) * 0.1).astype(np.float32),
                k=(rng.standard_normal((H_n, D_n, d_s)) * 0.1).astype(np.float32),
                B=np.broadcast_to(np.eye(D_n, dtype=np.float32), (H_n, D_n, D_n)).copy(),
                ov=(rng.standard_normal((H_n, D_n, 3, d_s)) * 0.1).astype(np.float32),
                mlp=np.zeros((0, 3, d_s), dtype=np.float32),
                gamma=np.ones((H_n, D_n), dtype=np.float32),
            )
            for _ in range(L_n)
        ]
        return asm.Listing(
            arch="btga", n=T_s, readout="all", causal=True, pos_embed=True,
            heads=H_n, head_dim=D_n, mlp_dim=0, d=d_s, vocab=V_s, out=V_s,
            embed=(rng.standard_normal((V_s, d_s)) * 0.2).astype(np.float32),
            pos=np.zeros((T_s, d_s), dtype=np.float32),
            layers=layers_n,
            reads=(rng.standard_normal((V_s, d_s)) * 0.2).astype(np.float32),
        )

    # 4 * 8 * 65 = 2080 > 2048 -> capped!
    lst_big = _mk_tiny_ov_listing(4, 8, 65)
    sc_big = {
        "ov": np.ones((4, 8, 65), dtype=np.float32),
        "mlp": np.zeros((4, 0), dtype=np.float32),
        "q": np.zeros((4, 8, 65), dtype=np.float32),
        "k": np.zeros((4, 8, 65), dtype=np.float32),
        "alpha": np.zeros((4, 8), dtype=np.float32),
        "beta": np.zeros((4, 8), dtype=np.float32),
    }
    res_big = dl_mod._lift_dual_lens_pass(
        lst_big, x_s,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(
            verify_subcircuit=True, skip_local_causal=False,
            top_k_ov_units=4, top_k_qk_heads=0, top_k_btga_heads=0, top_k_mlp_units=0,
        ),
        scores=sc_big, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
    )
    assert res_big.subcircuit_metrics["n_total_ov_units"] == 2080
    assert "kept_ov_units_kl" not in res_big.subcircuit_metrics

    # 1 * 2 * 4 = 8 <= 2048 -> runs full-model verification as before!
    lst_sm = _mk_tiny_ov_listing(1, 2, 4)
    sc_sm = {
        "ov": np.ones((1, 2, 4), dtype=np.float32),
        "mlp": np.zeros((1, 0), dtype=np.float32),
        "q": np.zeros((1, 2, 4), dtype=np.float32),
        "k": np.zeros((1, 2, 4), dtype=np.float32),
        "alpha": np.zeros((1, 2), dtype=np.float32),
        "beta": np.zeros((1, 2), dtype=np.float32),
    }
    res_sm = dl_mod._lift_dual_lens_pass(
        lst_sm, x_s,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(
            verify_subcircuit=True, skip_local_causal=False,
            top_k_ov_units=2, top_k_qk_heads=0, top_k_btga_heads=0, top_k_mlp_units=0,
        ),
        scores=sc_sm, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
    )
    assert "kept_ov_units_kl" in res_sm.subcircuit_metrics


def test_wave6d_vocab_ne_out_eval_symbolic_and_b_lt_2_guard(monkeypatch):
    """[P1-1] `dual_lens` passes `vocab_size=lst.vocab` (not `C`) to `shrdlu.eval_program`; [P2-1] guards `B < 2`."""
    from tga_algzoo.decompile import dual_lens as dl_mod

    # 1. [P2-1] `B < 2` raises ValueError cleanly
    lst_sm = _make_heterogeneous_routed_listing(seed=71)
    sc_zero = {
        "ov": np.zeros((lst_sm.n_layers, 2, 16), dtype=np.float32),
        "mlp": np.zeros((lst_sm.n_layers, lst_sm.mlp_dim), dtype=np.float32),
        "q": np.zeros((lst_sm.n_layers, 2, 16), dtype=np.float32),
        "k": np.zeros((lst_sm.n_layers, 2, 16), dtype=np.float32),
        "alpha": np.zeros((lst_sm.n_layers, 2), dtype=np.float32),
        "beta": np.zeros((lst_sm.n_layers, 2), dtype=np.float32),
    }
    for b_bad in (0, 1):
        with pytest.raises(ValueError, match="requires B >= 2"):
            dl_mod._lift_dual_lens_pass(
                lst_sm,
                torch.zeros((b_bad, 4), dtype=torch.long),
                dev=torch.device("cpu"), dt=torch.float32,
                cfg=DecompileConfig(skip_local_causal=True),
                scores=sc_zero, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
            )

    # 2. [P1-1] `vocab=12 != out=4` passes `vocab_size=12` (not `C=4`) to `shrdlu.eval_program` with no eval_error
    rng_vo = np.random.default_rng(72)
    d_vo, V_vo, C_vo, T_vo, B_vo = 12, 12, 4, 8, 24
    emb_vo = np.eye(V_vo, d_vo, dtype=np.float32) * 2.0
    reads_vo = np.zeros((C_vo, d_vo), dtype=np.float32)
    for ci in range(C_vo):
        reads_vo[ci, ci] = 3.0
    # MLP unit 0 detects token 9 (`>= C=4`!) and boosts output class 2
    mlp_vo = np.zeros((4, 3, d_vo), dtype=np.float32)
    mlp_vo[0, 0, 9] = 3.0
    mlp_vo[0, 1, 9] = 3.0
    mlp_vo[0, 2, 2] = 4.0
    ly_vo = asm.Layer(
        mixer="btga",
        q=(rng_vo.standard_normal((1, 4, d_vo)) * 0.01).astype(np.float32),
        k=(rng_vo.standard_normal((1, 4, d_vo)) * 0.01).astype(np.float32),
        B=np.eye(4, dtype=np.float32)[None].copy(),
        ov=np.zeros((1, 4, 3, d_vo), dtype=np.float32),
        mlp=mlp_vo,
        gamma=np.ones((1, 4), dtype=np.float32),
    )
    lst_vo = asm.Listing(
        arch="btga", n=T_vo, readout="all", causal=True, pos_embed=True,
        heads=1, head_dim=4, mlp_dim=4, d=d_vo, vocab=V_vo, out=C_vo,
        embed=emb_vo, pos=np.zeros((T_vo, d_vo), dtype=np.float32),
        layers=[ly_vo], reads=reads_vo,
    )
    x_vo = torch.randint(0, V_vo, (B_vo, T_vo), generator=torch.Generator().manual_seed(72))

    seen_vocab_sizes: list[int | None] = []
    orig_eval = shrdlu.eval_program

    def _spy_eval(*args, **kwargs):
        seen_vocab_sizes.append(kwargs.get("vocab_size"))
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(shrdlu, "eval_program", _spy_eval)
    sc_vo = {
        "ov": np.zeros((1, 1, 4), dtype=np.float32),
        "mlp": np.array([[10.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        "q": np.zeros((1, 1, 4), dtype=np.float32),
        "k": np.zeros((1, 1, 4), dtype=np.float32),
        "alpha": np.zeros((1, 1), dtype=np.float32),
        "beta": np.zeros((1, 1), dtype=np.float32),
    }
    res_vo = dl_mod._lift_dual_lens_pass(
        lst_vo, x_vo,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(
            eval_symbolic=True, skip_local_causal=True,
            top_k_qk_heads=0, top_k_btga_heads=0, top_k_mlp_units=4, top_k_ov_units=0,
            min_wu_energy_frac=0.1,
        ),
        scores=sc_vo, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
    )
    assert res_vo.stats["check_issues"] == []
    assert seen_vocab_sizes, f"expected shrdlu.eval_program to execute on lifted combine rule:\n{res_vo.text}"
    assert all(v == 12 for v in seen_vocab_sizes), f"expected vocab_size=12, got {seen_vocab_sizes}"
    assert "eval_error" not in res_vo.stats.get("symbolic_eval", {})


def test_wave6d_nope_btga_never_emits_prev_or_ngram():
    """[P1-3] NoPE `btga` (`pos_embed=False`) produces `check_issues == []` in BOTH `decompile()` and `peel_loop()`."""
    from tga_algzoo.decompile.peel import PeelConfig, peel_loop

    rng = np.random.default_rng(601)
    d, V, M, H, D, T, B = 8, 8, 12, 2, 4, 8, 32
    layers = []
    for _ in range(2):
        layers.append(asm.Layer(
            mixer="btga",
            q=(rng.standard_normal((H, D, d)) * 0.25).astype(np.float32),
            k=(rng.standard_normal((H, D, d)) * 0.25).astype(np.float32),
            B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
            ov=(rng.standard_normal((H, D, 3, d)) * 0.25).astype(np.float32),
            mlp=(rng.standard_normal((M, 3, d)) * 0.25).astype(np.float32),
            gamma=np.ones((H, D), dtype=np.float32),
        ))
    # Strongly align one MLP unit and one OV unit with token 3 to ensure lifters fire
    emb = (rng.standard_normal((V, d)) * 0.4).astype(np.float32)
    emb[3] = np.array([2.5, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    layers[0].mlp[0, 0] = np.array([2.0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    layers[0].mlp[0, 1] = np.array([2.0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    layers[0].mlp[0, 2] = np.array([0, 2.0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    layers[1].ov[0, 0, 0] = np.array([2.0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    layers[1].ov[0, 0, 1] = np.array([0, 2.0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    layers[1].ov[0, 0, 2] = np.array([0, 0, 2.0, 0, 0, 0, 0, 0], dtype=np.float32)
    reads = (rng.standard_normal((V, d)) * 0.3).astype(np.float32)
    reads[5] = np.array([0, 0, 2.5, 0, 0, 0, 0, 0], dtype=np.float32)

    lst_nope = asm.Listing(
        arch="btga", n=T, readout="all", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=V, out=V,
        embed=emb, pos=np.zeros((T, d), dtype=np.float32),
        layers=layers, reads=reads,
    )
    # Build sequences with strong lag-1 bigram correlation (token 2 -> token 3) that would tempt `prev`/`ngram?`
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    for b_i in range(B):
        for t_i in range(1, T - 1, 2):
            x_np[b_i, t_i - 1] = 2
            x_np[b_i, t_i] = 3
    x_t = torch.as_tensor(x_np, dtype=torch.long)

    # 1. decompile()
    res = decompile(
        lst_nope, x_t,
        config=DecompileConfig(
            skip_local_causal=True, eval_symbolic=True,
            top_k_qk_heads=2, top_k_btga_heads=2, top_k_mlp_units=12, top_k_ov_units=8,
        ),
    )
    assert res.stats["check_issues"] == [], f"NoPE btga check_issues: {res.stats['check_issues']}\n{res.text}"
    assert "(prev " not in res.text and "(ngram?" not in res.text

    # 2. peel_loop()
    from tga_algzoo.decompile.peel import DecompileCheckpoint

    ckpt = DecompileCheckpoint(lst_nope)
    peel_loop(
        ckpt, x_t,
        cfg=PeelConfig(simplify_first=False, max_commits_per_step=4),
        decompile_cfg=DecompileConfig(
            skip_local_causal=True, top_k_qk_heads=2, top_k_btga_heads=2,
            top_k_mlp_units=12, top_k_ov_units=8,
        ),
        layers_per_band=2,
        max_outer_rounds=1,
    )
    prog_p = ckpt.build_program()
    txt_p = ckpt.format_program()
    assert shrdlu.check_program(prog_p) == [], f"NoPE btga peel issues: {shrdlu.check_program(prog_p)}\n{txt_p}"
    assert "(prev " not in txt_p and "(ngram?" not in txt_p


def test_wave6d_direct_dual_lens_readout_last_both_paths():
    """[P2-2] Direct `_lift_dual_lens_pass` works cleanly on `readout='last'` with BOTH `base_run=None` and a `readout='last'` `base_run`."""
    import copy
    from tga_algzoo.decompile import dual_lens as dl_mod

    lst_hyb = copy.copy(_make_heterogeneous_routed_listing(seed=73))
    lst_hyb.readout = "last"
    x = torch.randint(0, 32, (8, 10), generator=torch.Generator().manual_seed(74))
    sc_hyb = {
        "ov": np.ones((lst_hyb.n_layers, 2, 16), dtype=np.float32),
        "mlp": np.ones((lst_hyb.n_layers, lst_hyb.mlp_dim), dtype=np.float32),
        "q": np.ones((lst_hyb.n_layers, 2, 16), dtype=np.float32),
        "k": np.ones((lst_hyb.n_layers, 2, 16), dtype=np.float32),
        "alpha": np.ones((lst_hyb.n_layers, 2), dtype=np.float32),
        "beta": np.ones((lst_hyb.n_layers, 2), dtype=np.float32),
    }

    # Path A: `base_run=None` (entry shallow-copy normalization -> restored `readout="last"`)
    res_none = dl_mod._lift_dual_lens_pass(
        lst_hyb, x,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(
            top_k_qk_heads=2, top_k_btga_heads=2, top_k_mlp_units=8, top_k_ov_units=8,
            skip_local_causal=False, eval_symbolic=True,
        ),
        scores=sc_hyb, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
    )
    assert res_none.program.readout == "last"
    assert "(readout last)" in res_none.text
    assert res_none.stats["check_issues"] == []

    # Path B: `readout="last"` `base_run` passed directly (`Tq == 1` on L-1, 2D logits `[B, C]`)
    br_last = interp.interpret(lst_hyb, x, dtype=torch.float32, device="cpu", defer_units=False)
    assert br_last.logits.ndim == 2
    assert br_last.layers[-1]["ov"].shape[1] == 1
    res_direct = dl_mod._lift_dual_lens_pass(
        lst_hyb, x,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(
            top_k_qk_heads=2, top_k_btga_heads=2, top_k_mlp_units=8, top_k_ov_units=8,
            skip_local_causal=False, eval_symbolic=True,
        ),
        scores=sc_hyb, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
        base_run=br_last,
    )
    assert res_direct.program.readout == "last"
    assert res_direct.stats["check_issues"] == []

    # Also test pure `bgdn` with `readout="last"` direct `base_run` (hits L1957 `q_routed` Tq==1 guard)
    lst_bg = copy.copy(lst_hyb)
    lst_bg.arch = "bgdn"
    lst_bg.layers = [copy.copy(lst_hyb.layers[0]), copy.copy(lst_hyb.layers[2])]
    for ly_b in lst_bg.layers:
        ly_b.attn_router = None
        ly_b.mlp_router = None
    lst_bg.routing_block_size = 0
    lst_bg.readout_router = None
    sc_bg = {k: v[:2] for k, v in sc_hyb.items()}
    br_bg = interp.interpret(lst_bg, x, dtype=torch.float32, device="cpu", defer_units=False)
    assert br_bg.layers[-1]["q_routed"].shape[1] == 1
    res_bg = dl_mod._lift_dual_lens_pass(
        lst_bg, x,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(
            top_k_qk_heads=2, top_k_btga_heads=0, top_k_mlp_units=8, top_k_ov_units=8,
            skip_local_causal=True,
        ),
        scores=sc_bg, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
        base_run=br_bg,
    )
    assert res_bg.program.readout == "last"
    assert res_bg.stats["check_issues"] == []


def test_wave6d_cache_layers_chunked_r_read_and_family6_cap(monkeypatch):
    """[P0-1] `cache_layers`+`drop_writes=True` passed to `interp.interpret`; [P1-5] <=256 chunking; [P2-5] Family 6 <=1024 cap."""
    from tga_algzoo.decompile import dual_lens as dl_mod

    # 1. [P0-1] Verify `cache_layers` and `drop_writes=True` are passed into `interp.interpret` (both unchunked & chunked)
    lst_r = _make_heterogeneous_routed_listing(seed=75)
    x_r = torch.randint(0, 32, (6, 8), generator=torch.Generator().manual_seed(76))
    sc_r = {
        "ov": np.ones((lst_r.n_layers, 2, 16), dtype=np.float32),
        "mlp": np.ones((lst_r.n_layers, lst_r.mlp_dim), dtype=np.float32),
        "q": np.zeros((lst_r.n_layers, 2, 16), dtype=np.float32),
        "k": np.zeros((lst_r.n_layers, 2, 16), dtype=np.float32),
        "alpha": np.zeros((lst_r.n_layers, 2), dtype=np.float32),
        "beta": np.zeros((lst_r.n_layers, 2), dtype=np.float32),
    }
    seen_interp_calls: list[tuple[object, object]] = []
    orig_interp = interp.interpret

    def _spy_interp(*args, **kwargs):
        if not kwargs.get("logits_only", False):
            seen_interp_calls.append((kwargs.get("cache_layers"), kwargs.get("drop_writes")))
        return orig_interp(*args, **kwargs)

    monkeypatch.setattr(interp, "interpret", _spy_interp)
    for cs in (16, 2):
        seen_interp_calls.clear()
        dl_mod._lift_dual_lens_pass(
            lst_r, x_r,
            dev=torch.device("cpu"), dt=torch.float32,
            cfg=DecompileConfig(chunk_size=cs, skip_local_causal=True, top_k_mlp_units=2, top_k_ov_units=2),
            scores=sc_r, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
            layer_range=(1, 3),
        )
        assert seen_interp_calls
        assert all(cl == frozenset({1, 2}) and dw is True for cl, dw in seen_interp_calls), (
            f"chunk_size={cs}: unexpected interp kwargs {seen_interp_calls}"
        )
    monkeypatch.undo()

    # 2. [P1-5] & [P2-5] Wide tiny-d listing (`M=1100 > 1024`, `H*D=300 > 256`, `L=2`, `d=4, V=8`):
    #    verifies `_r_read_batch_tensor_for_layer` chunks `<= 256` rows AND Family 6 caps `superposed_mlp_pool <= 1024`!
    rng = np.random.default_rng(77)
    d_w, V_w, M_w, H_w, D_w, T_w, B_w = 4, 8, 1100, 1, 300, 4, 6
    x_w = torch.randint(0, V_w, (B_w, T_w), generator=torch.Generator().manual_seed(78))
    layers_w = [
        asm.Layer(
            mixer="bgdn",
            q=(rng.standard_normal((H_w, D_w, d_w)) * 0.1).astype(np.float32),
            k=(rng.standard_normal((H_w, D_w, d_w)) * 0.1).astype(np.float32),
            B=np.broadcast_to(np.eye(D_w, dtype=np.float32), (H_w, D_w, D_w)).copy(),
            ov=(rng.standard_normal((H_w, D_w, 3, d_w)) * 0.1).astype(np.float32),
            mlp=(rng.standard_normal((M_w, 3, d_w)) * 0.1).astype(np.float32),
            q_conv=np.zeros((H_w, D_w, 2), dtype=np.float32),
            k_conv=np.zeros((H_w, D_w, 2), dtype=np.float32),
            v_conv=np.ones((H_w, D_w, 2), dtype=np.float32) * 0.5,
            a_read=(rng.standard_normal((H_w, d_w)) * 0.1).astype(np.float32),
            b_read=(rng.standard_normal((H_w, d_w)) * 0.1).astype(np.float32),
            A_log=np.zeros(H_w, dtype=np.float32),
            dt_bias=np.zeros(H_w, dtype=np.float32),
        )
        for _ in range(2)
    ]
    lst_w = asm.Listing(
        arch="bgdn", n=T_w, readout="all", causal=True, pos_embed=False,
        heads=H_w, head_dim=D_w, mlp_dim=M_w, d=d_w, vocab=V_w, out=V_w,
        embed=(rng.standard_normal((V_w, d_w)) * 0.2).astype(np.float32),
        pos=np.zeros((T_w, d_w), dtype=np.float32),
        layers=layers_w,
        reads=(rng.standard_normal((V_w, d_w)) * 0.2).astype(np.float32),
        conv_size=2,
    )
    sc_w = {
        "ov": np.ones((2, H_w, D_w), dtype=np.float32),
        "mlp": np.linspace(0.1, 1.0, 2 * M_w, dtype=np.float32).reshape(2, M_w),
        "q": np.zeros((2, H_w, D_w), dtype=np.float32),
        "k": np.zeros((2, H_w, D_w), dtype=np.float32),
        "alpha": np.zeros((2, H_w), dtype=np.float32),
        "beta": np.zeros((2, H_w), dtype=np.float32),
    }

    r_read_chunks: list[int] = []
    orig_rr = dl_mod._r_read_batch_tensor_for_layer

    def _spy_rr(*args, **kwargs):
        W_arg = args[3]
        r_read_chunks.append(int(W_arg.shape[0]))
        return orig_rr(*args, **kwargs)

    monkeypatch.setattr(dl_mod, "_r_read_batch_tensor_for_layer", _spy_rr)

    # Spy on Family 6 `W_r_pool` rows via a tiny stub rs_lenses tracking batch size passed to `r_write_dvec`
    class _SpyLens:
        cov_mlp = None
        mean_readout_rw = None
        mean_attn_rw = None
        mean_mlp_rw = None
        S_attn: list[object] = []
        S_mlp: list[object] = []
        R_attn: list[object] = []
        R_mlp: list[object] = []
        max_mlp_write_batch = 0

        def s_read_batch_tensor(self, l, site, W_cov, W_E_dt):
            return torch.as_tensor(np.ascontiguousarray(W_cov, dtype=np.float32), device=W_E_dt.device, dtype=W_E_dt.dtype) @ W_E_dt.T

        def s_write_batch_tensor(self, l, site, W_vec, W_E_dt):
            assert int(W_vec.shape[0]) <= 256
            return torch.as_tensor(np.ascontiguousarray(W_vec, dtype=np.float32), device=W_E_dt.device, dtype=W_E_dt.dtype) @ W_E_dt.T

        def r_write_batch_tensor(self, l, site, W_vec, W_U_dt):
            assert int(W_vec.shape[0]) <= 256
            return torch.as_tensor(np.ascontiguousarray(W_vec, dtype=np.float32), device=W_U_dt.device, dtype=W_U_dt.dtype) @ W_U_dt.T

        def r_draft_read_batch_tensor(self, l, site, W_rd, W_U_dt):
            assert int(W_rd.shape[0]) <= 256
            return torch.as_tensor(np.ascontiguousarray(W_rd, dtype=np.float32), device=W_U_dt.device, dtype=W_U_dt.dtype) @ W_U_dt.T

        def r_write_dvec(self, l, site, v_d, W_U_dt):
            arr = np.asarray(v_d, dtype=np.float64)
            if site == "mlp" and arr.ndim == 2:
                self.max_mlp_write_batch = max(self.max_mlp_write_batch, int(arr.shape[0]))
            return arr

        def s_write_dvec(self, l, site, v_d, W_E_dt):
            return np.asarray(v_d, dtype=np.float64)

        def r_draft_conditioned(self, l, site, W_U_dev):
            return np.eye(d_w, dtype=np.float64)

        def r_conditioned(self, l, site, W_U_dev):
            return np.eye(d_w, dtype=np.float64)

    spy_lens = _SpyLens()
    # Skip expensive sub-lifters in this structural scaling unit test by focusing on layer 1 (late layer)
    res_w = dl_mod._lift_dual_lens_pass(
        lst_w, x_w,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(
            skip_local_causal=True, top_k_qk_heads=0, top_k_btga_heads=0,
            top_k_mlp_units=1100, top_k_ov_units=300, top_k_coop_contexts=4,
            eval_symbolic=False,
        ),
        scores=sc_w, ug_edges=[], rs_lenses=spy_lens, relp_s=0.0, lens_s=0.0,
        layer_range=(1, 2), scan_all_band_units=True,
    )
    assert res_w.stats["check_issues"] == []
    assert r_read_chunks, "expected chunked Family 5 R-read projections on late layer"
    assert max(r_read_chunks) <= 256, f"unchunked R-read projection > 256 rows: {max(r_read_chunks)}"
    assert spy_lens.max_mlp_write_batch <= 1024, (
        f"Family 6 superposed_mlp_pool exceeded 1024 cap: {spy_lens.max_mlp_write_batch}"
    )


def test_wave6d_no_heldout_val_selection_in_dual_lens_and_routers(monkeypatch):
    """[P2-3] Hypothesis selection in `dual_lens` and conditional `r-refine` in `routers.py` never select on held-out val."""
    from tga_algzoo.decompile import dual_lens as dl_mod
    from tga_algzoo.decompile.lifters import routers as rt_mod

    # 1. Verify `routers.py` calls `_heldout_r2_1d` on held-out `a_va` at most ONCE per candidate pole
    val_calls_rt: list[tuple[int, int]] = []
    orig_r2_rt = rt_mod._heldout_r2_1d

    def _spy_r2_rt(f_tr, y_tr, f_va, y_va):
        val_calls_rt.append((int(y_tr.shape[0]), int(y_va.shape[0])))
        return orig_r2_rt(f_tr, y_tr, f_va, y_va)

    monkeypatch.setattr(rt_mod, "_heldout_r2_1d", _spy_r2_rt)

    # Synthetic late-layer R-refine setup with `B=12` (`vs=6`, `B-vs=6`, internal train split `vs_in=3`)
    rng = np.random.default_rng(79)
    d, V, M, H, D, T, B = 6, 8, 4, 1, 4, 8, 12
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    x_t = torch.as_tensor(x_np, dtype=torch.long)
    layers = [
        asm.Layer(
            mixer="btga",
            q=(rng.standard_normal((H, D, d)) * 0.1).astype(np.float32),
            k=(rng.standard_normal((H, D, d)) * 0.1).astype(np.float32),
            B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
            ov=(rng.standard_normal((H, D, 3, d)) * 0.1).astype(np.float32),
            mlp=(rng.standard_normal((M, 3, d)) * 0.2).astype(np.float32),
            gamma=np.ones((H, D), dtype=np.float32),
        )
        for _ in range(2)
    ]
    reads = np.zeros((V, d), dtype=np.float32)
    for vi in range(min(V, d)):
        reads[vi, vi] = 2.0
    reads[6, 0] = -2.0
    reads[7, 1] = -2.0
    # Make L1 MLP 0 fire sharply when draft_top1 == 0 AND input token == 1
    layers[1].mlp[0, 0] = np.array([2.5, 0, 0, 0, 0, 0], dtype=np.float32)
    layers[1].mlp[0, 1] = np.array([2.5, 0, 0, 0, 0, 0], dtype=np.float32)
    layers[1].mlp[0, 2] = np.array([0, 2.5, 0, 0, 0, 0], dtype=np.float32)
    lst_rt = asm.Listing(
        arch="btga", n=T, readout="all", causal=True, pos_embed=True,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=V, out=V,
        embed=(rng.standard_normal((V, d)) * 0.2).astype(np.float32),
        pos=np.zeros((T, d), dtype=np.float32),
        layers=layers, reads=reads,
    )
    br_rt = interp.interpret(lst_rt, x_t, dtype=torch.float32, device="cpu", defer_units=False)
    # Inject synthetic MLP activation tightly coupled to draft==0 & in==1 on L1 MLP 0
    draft_l1 = (br_rt.resid["L1 mlp"] @ torch.as_tensor(reads).T).argmax(dim=-1).numpy()
    m_cond = (draft_l1 == 0) & (x_np == 1)
    # Ensure both unconditional and conditional have plenty of hits on both splits
    draft_l1_forced = np.where((x_np == 1) | (x_np == 2), 0, 3).astype(np.int64)
    a_syn = np.where((draft_l1_forced == 0) & (x_np == 1), 5.0, 0.0).astype(np.float32)
    br_rt.layers[1]["mlp"][:, :, 0] = torch.as_tensor(a_syn)
    # Zero other MLP units so only unit 0 can qualify
    br_rt.layers[1]["mlp"][:, :, 1:] = 0.0
    br_rt.layers[1]["ov"][:] = 0.0
    sc_rt = {
        "ov": np.zeros((2, H, D), dtype=np.float32),
        "mlp": np.array([[0, 0, 0, 0], [10.0, 0, 0, 0]], dtype=np.float32),
    }
    rt_mod._lift_rlens_draft_refinement(
        lst_rt, br_rt, x_np[:6], x_np[6:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(skip_local_causal=True, top_k_mlp_units=4),
        scores=sc_rt,
        W_E_dt=torch.as_tensor(lst_rt.embed), W_U_dt=torch.as_tensor(lst_rt.reads),
        rs_lenses=None, layer_range=(1, 2),
        claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={},
        stream_info={},
        refine_rules=[], circuits=[], used_names=set(),
        rho_out_tr=1.0,
        layer_draft_top1=lambda l, s: draft_l1_forced,
    )
    # Internal train split calls have `(3, 3)`; held-out val calls have `(6, 6)` and must happen AT MOST ONCE!
    heldout_rt_calls = [c for c in val_calls_rt if c == (6, 6)]
    assert len(heldout_rt_calls) == 1, f"expected exactly 1 held-out val eval (no val selection), got {val_calls_rt}"
    monkeypatch.undo()

    # 2. Verify `dual_lens` bGDN state-candidate hypothesis competition only evaluates held-out val ONCE per group
    val_calls_dl: list[tuple[int, int]] = []
    orig_r2_dl = dl_mod._heldout_r2_1d

    def _spy_r2_dl(f_tr, y_tr, f_va, y_va):
        val_calls_dl.append((int(y_tr.shape[0]), int(y_va.shape[0])))
        return orig_r2_dl(f_tr, y_tr, f_va, y_va)

    monkeypatch.setattr(dl_mod, "_heldout_r2_1d", _spy_r2_dl)

    d_dl, V_dl, T_dl, B_dl = 8, 8, 10, 16
    x_dl_np = np.random.default_rng(80).integers(0, V_dl, size=(B_dl, T_dl), dtype=np.int64)
    x_dl = torch.as_tensor(x_dl_np, dtype=torch.long)
    ly_dl = asm.Layer(
        mixer="bgdn",
        q=np.zeros((1, 2, d_dl), dtype=np.float32),
        k=np.zeros((1, 2, d_dl), dtype=np.float32),
        B=np.eye(2, dtype=np.float32)[None].copy(),
        ov=np.zeros((1, 2, 3, d_dl), dtype=np.float32),
        mlp=np.zeros((0, 3, d_dl), dtype=np.float32),
        q_conv=np.zeros((1, 2, 2), dtype=np.float32),
        k_conv=np.zeros((1, 2, 2), dtype=np.float32),
        v_conv=np.array([[[1.0, 0.2], [0.0, 0.0]]], dtype=np.float32),  # lag-1 dominant so hyp (b) also runs!
        a_read=np.zeros((1, d_dl), dtype=np.float32),
        b_read=np.zeros((1, d_dl), dtype=np.float32),
        A_log=np.zeros(1, dtype=np.float32),
        dt_bias=np.zeros(1, dtype=np.float32),
    )
    ly_dl.ov[0, 0, 0, 1] = 2.0
    ly_dl.ov[0, 0, 1, 1] = 2.0
    ly_dl.ov[0, 0, 2, 3] = 2.0
    lst_dl = asm.Listing(
        arch="bgdn", n=T_dl, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=0, d=d_dl, vocab=V_dl, out=V_dl,
        embed=np.eye(V_dl, d_dl, dtype=np.float32) * 2.0,
        pos=np.zeros((T_dl, d_dl), dtype=np.float32),
        layers=[ly_dl],
        reads=np.eye(V_dl, d_dl, dtype=np.float32) * 2.0,
        conv_size=2,
    )
    br_dl = interp.interpret(lst_dl, x_dl, dtype=torch.float32, device="cpu", defer_units=False)
    # Inject a single decaying OV channel (`alpha=0.7 >= 0.35`, `v_lag=1`) so ALL 4 hypotheses (a, b, c, d) compete!
    br_dl.layers[0]["alpha"][:] = 0.7
    ov_sig = np.zeros((B_dl, T_dl), dtype=np.float32)
    for ti in range(T_dl):
        ov_sig[:, ti] = (0.7 * ov_sig[:, ti - 1] if ti > 0 else 0.0) + (x_dl_np[:, ti] == 1).astype(np.float32) * 4.0
    br_dl.layers[0]["ov"][:, :, 0] = torch.as_tensor(ov_sig)
    br_dl.layers[0]["ov"][:, :, 1] = 0.0
    sc_dl = {
        "ov": np.array([[[10.0, 0.0]]], dtype=np.float32),
        "mlp": np.zeros((1, 0), dtype=np.float32),
        "q": np.zeros((1, 1, 2), dtype=np.float32),
        "k": np.zeros((1, 1, 2), dtype=np.float32),
        "alpha": np.zeros((1, 1), dtype=np.float32),
        "beta": np.zeros((1, 1), dtype=np.float32),
    }
    # Skip `_lift_bgdn_conv_circuits` so the channel reaches `bgdn_state_candidates` (4-hypothesis competition)
    monkeypatch.setattr(dl_mod, "_lift_bgdn_conv_circuits", lambda *a, **kw: [])
    res_dl = dl_mod._lift_dual_lens_pass(
        lst_dl, x_dl,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(
            skip_local_causal=True, top_k_qk_heads=0, top_k_btga_heads=0,
            top_k_mlp_units=0, top_k_ov_units=2, eval_symbolic=False,
        ),
        scores=sc_dl, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
        base_run=br_dl,
    )
    assert res_dl.stats["check_issues"] == []
    # `vs=8`, internal split `(4, 4)` used for selection across hypotheses; held-out `(8, 8)` evaluated ONCE on the winner!
    in_tr_calls = [c for c in val_calls_dl if c == (4, 4)]
    heldout_dl_calls = [c for c in val_calls_dl if c == (8, 8)]
    assert len(in_tr_calls) >= 2, f"expected >=2 internal-train hypothesis evals, got {val_calls_dl}"
    assert len(heldout_dl_calls) == 1, f"expected exactly 1 held-out val eval (no val selection), got {val_calls_dl}"


def test_wave7d_bgdn_bilinear_local_contrast_valid_shrdlu_and_nope_guard():
    """[P0-1] `_lift_bgdn_bilinear_factored` emits valid shrdlu for local-contrast (exact at t=0) and guards NoPE btga."""
    from tga_algzoo.decompile.lifters import bgdn as bgdn_mod
    from tga_algzoo.decompile.lifters.context import _build_token_index, _make_isin_lut
    from tga_algzoo.decompile.ledger.types import _in_set_expr, _make_program

    rng = np.random.default_rng(701)
    B, T, V, d, H, D = 64, 16, 8, 8, 1, 2
    vs = B // 2
    # Start with tokens in 1..V-1 with ~50% repeats so `chg` has ~50% density (near-zero kurtosis!)
    x_np = rng.integers(1, V, size=(B, T), dtype=np.int64)
    for ti in range(1, T):
        rep = rng.random(B) < 0.5
        x_np[rep, ti] = x_np[rep, ti - 1]
    # Plant token 0 at ~5% of positions:
    # - t=0 on 8 seqs per split (`prev1 == -1` -> chg=False, exercises t=0 `'none` guard!)
    # - t=4 and t=5 on 4 seqs per split (`t=4` has chg=True, `t=5` has prev1==0 -> chg=False)
    # - t=10 on 8 seqs per split (`prev1 != 0` -> chg=True)
    # Total `ov = (in==0) & chg` fires at 12 / (32*16) = 2.34% -> excess kurtosis ~39 > 15!
    for base_b in (0, vs):
        x_np[base_b : base_b + 8, 0] = 0
        x_np[base_b + 8 : base_b + 12, 4] = 0
        x_np[base_b + 8 : base_b + 12, 5] = 0
        x_np[base_b + 12 : base_b + 20, 10] = 0

    x_tr, x_va = x_np[:vs], x_np[vs:]
    prev1_tr = np.full_like(x_tr, -1)
    prev1_tr[:, 1:] = x_tr[:, :-1]
    prev1_va = np.full_like(x_va, -1)
    prev1_va[:, 1:] = x_va[:, :-1]

    g_tr = (x_tr == 0).astype(np.float32)
    g_va = (x_va == 0).astype(np.float32)
    chg_tr = ((x_tr != prev1_tr) & (prev1_tr >= 0)).astype(np.float32)
    chg_va = ((x_va != prev1_va) & (prev1_va >= 0)).astype(np.float32)
    ov_tr = np.zeros((vs, T, H * D), dtype=np.float32)
    ov_va = np.zeros((vs, T, H * D), dtype=np.float32)
    g_tr_3 = np.zeros_like(ov_tr)
    g_va_3 = np.zeros_like(ov_va)
    o_tr_3 = np.zeros_like(ov_tr)
    o_va_3 = np.zeros_like(ov_va)
    g_tr_3[:, :, 0] = g_tr
    g_va_3[:, :, 0] = g_va
    o_tr_3[:, :, 0] = chg_tr
    o_va_3[:, :, 0] = chg_va
    ov_tr[:, :, 0] = g_tr * chg_tr
    ov_va[:, :, 0] = g_va * chg_va

    ly = asm.Layer(
        mixer="bgdn",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.eye(D, dtype=np.float32)[None].copy(),
        ov=np.ones((H, D, 3, d), dtype=np.float32) * 0.2,
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        q_conv=np.zeros((H, D, 2), dtype=np.float32),
        k_conv=np.zeros((H, D, 2), dtype=np.float32),
        v_conv=np.zeros((H, D, 2), dtype=np.float32),
        a_read=np.zeros((H, d), dtype=np.float32),
        b_read=np.zeros((H, d), dtype=np.float32),
        A_log=np.zeros(H, dtype=np.float32),
        dt_bias=np.zeros(H, dtype=np.float32),
    )
    ly.ov[0, 0, 0] = np.eye(d, dtype=np.float32)[0] * 3.0
    ly.ov[0, 0, 2] = np.eye(d, dtype=np.float32)[1] * 3.0
    lst_bgdn = asm.Listing(
        arch="bgdn", n=T, readout="all", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=0, d=d, vocab=V, out=V,
        embed=np.eye(V, d, dtype=np.float32),
        pos=np.zeros((T, d), dtype=np.float32),
        layers=[ly],
        reads=np.eye(V, d, dtype=np.float32),
        conv_size=2,
    )
    W_E_t = torch.as_tensor(lst_bgdn.embed)
    W_U_t = torch.as_tensor(lst_bgdn.reads)
    x_tr_lags = {0: x_tr, 1: prev1_tr}
    x_va_lags = {0: x_va, 1: prev1_va}
    pos_maps_lags = {0: _build_token_index(x_tr), 1: _build_token_index(prev1_tr)}
    isin_lut = _make_isin_lut(V, x_tr, x_va)
    scores = {"ov": np.array([[[10.0, 0.0]]], dtype=np.float32)}

    circuits: list = []
    stream_exprs: list = []
    added = bgdn_mod._lift_bgdn_bilinear_factored(
        lst_bgdn, ly, 0,
        ov_tr_l=ov_tr, ov_va_l=ov_va,
        g_tr_l=g_tr_3, g_va_l=g_va_3,
        o_pre_tr_l=o_tr_3, o_pre_va_l=o_va_3,
        opre_from_div=False,
        x_tr=x_tr, x_va=x_va,
        x_tr_lags=x_tr_lags, x_va_lags=x_va_lags, pos_maps_lags=pos_maps_lags,
        head_dec_map={0: []}, head_bq95_map={0: 1.5},
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(skip_local_causal=True, strict_dof=False),
        scores=scores, W_U_dt=W_U_t,
        sr_batch_fn=lambda W: torch.as_tensor(W) @ W_E_t.T,
        rw_d_fn=lambda v: v.astype(np.float64),
        in_set_fn=lambda s, ts: _in_set_expr(s, ts),
        isin_lut=isin_lut,
        claimed_ov=set(), layer_taken=set(), lifted_unit_dof={},
        unit_to_stream={}, stream_info={}, stream_exprs=stream_exprs,
        combine_rules=[], circuits=circuits, used_names=set(), rho_out_tr=1.0,
    )
    assert len(added) == 1, f"expected bilinear local-contrast circuit, got {added}"
    ex = added[0].expr
    s_ex = str(ex)
    assert "!=" not in s_ex, f"invalid != form leaked into shrdlu expr: {ex}"
    assert "'none" in s_ex and "prev" in s_ex, f"expected guarded prev local-contrast expr, got {ex}"

    prog = _make_program(
        lst_bgdn, T,
        [["define", "c0", ex], ["if", "c0", ["one-hot", "in"], ["one-hot", 0]]],
    )
    assert shrdlu.check_program(prog) == []
    ev = shrdlu.eval_program(prog, torch.as_tensor(x_va, dtype=torch.long))
    got = ev.env["c0"].data.numpy().astype(bool)
    expected = (x_va == 0) & (x_va != prev1_va) & (prev1_va >= 0)
    assert np.array_equal(got, expected), "emitted local-contrast shrdlu expr must match exact mask including t=0"

    # NoPE btga guard: must NEVER emit `prev`!
    lst_nope_btga = asm.Listing(
        arch="btga", n=T, readout="all", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=0, d=d, vocab=V, out=V,
        embed=lst_bgdn.embed, pos=lst_bgdn.pos, layers=[ly], reads=lst_bgdn.reads, conv_size=2,
    )
    added_nope = bgdn_mod._lift_bgdn_bilinear_factored(
        lst_nope_btga, ly, 0,
        ov_tr_l=ov_tr, ov_va_l=ov_va,
        g_tr_l=g_tr_3, g_va_l=g_va_3,
        o_pre_tr_l=o_tr_3, o_pre_va_l=o_va_3,
        opre_from_div=False,
        x_tr=x_tr, x_va=x_va,
        x_tr_lags=x_tr_lags, x_va_lags=x_va_lags, pos_maps_lags=pos_maps_lags,
        head_dec_map={0: []}, head_bq95_map={0: 1.5},
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(skip_local_causal=True, strict_dof=False),
        scores=scores, W_U_dt=W_U_t,
        sr_batch_fn=lambda W: torch.as_tensor(W) @ W_E_t.T,
        rw_d_fn=lambda v: v.astype(np.float64),
        in_set_fn=lambda s, ts: _in_set_expr(s, ts),
        isin_lut=isin_lut,
        claimed_ov=set(), layer_taken=set(), lifted_unit_dof={},
        unit_to_stream={}, stream_info={}, stream_exprs=[],
        combine_rules=[], circuits=[], used_names=set(), rho_out_tr=1.0,
    )
    for c_e in added_nope:
        assert "prev" not in str(c_e.expr), f"NoPE btga emitted forbidden prev: {c_e.expr}"


def test_wave7d_readout_last_family5d_alignment_and_scalar_out1_hole():
    """[P0-2a] Family 5d aligns masks for `readout='last'` with explicit `base_run`; [P1-1] `out==1` emits `real` hole."""
    from tga_algzoo.decompile import dual_lens as dl_mod

    rng = np.random.default_rng(702)
    B, T, V, d, H, D, M = 16, 6, 8, 8, 1, 4, 4
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    # Ensure token 1 occurs at the final position on ~half of val sequences and off on ~half
    x_np[:, -1] = np.where(np.arange(B) % 2 == 0, 1, 2)
    x_t = torch.as_tensor(x_np, dtype=torch.long)

    # 1. `readout="last"` with explicit `base_run` (2D logits `[B, C]`) and active Family 5d causal KL checks!
    ly = asm.Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.eye(D, dtype=np.float32)[None].copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((M, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
    )
    # Make L0 MLP 0 fire strongly on token 1 (`in == 1`) and write sharply to output class 3 (`W_U[3]`)
    ly.mlp[0, 0] = np.eye(d, dtype=np.float32)[1] * 4.0
    ly.mlp[0, 1] = np.eye(d, dtype=np.float32)[1] * 4.0
    ly.mlp[0, 2] = np.eye(d, dtype=np.float32)[3] * 4.0
    # Make L0 MLP 1 an S->S feature on token 1 so Family 5d also tests stream composition KL alignment!
    ly.mlp[1, 0] = np.eye(d, dtype=np.float32)[1] * 3.0
    ly.mlp[1, 1] = np.eye(d, dtype=np.float32)[1] * 3.0
    ly.mlp[1, 2] = np.eye(d, dtype=np.float32)[5] * 3.0

    lst_last = asm.Listing(
        arch="btga", n=T, readout="last", causal=True, pos_embed=True,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=V, out=V,
        embed=np.eye(V, d, dtype=np.float32) * 2.0,
        pos=np.zeros((T, d), dtype=np.float32),
        layers=[ly],
        reads=np.eye(V, d, dtype=np.float32) * 2.0,
    )
    br_last = interp.interpret(lst_last, x_t, dtype=torch.float32, device="cpu", defer_units=False)
    assert br_last.logits.ndim == 2, f"expected 2D readout='last' logits, got {br_last.logits.shape}"
    scores_last = {
        "ov": np.zeros((1, H, D), dtype=np.float32),
        "mlp": np.array([[10.0, 8.0, 0.0, 0.0]], dtype=np.float32),
        "q": np.zeros((1, H, D), dtype=np.float32),
        "k": np.zeros((1, H, D), dtype=np.float32),
    }
    res_last = dl_mod._lift_dual_lens_pass(
        lst_last, x_t,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(
            skip_local_causal=False, top_k_qk_heads=0, top_k_btga_heads=0,
            top_k_ov_units=0, top_k_mlp_units=4, eval_symbolic=False,
        ),
        scores=scores_last,
        ug_edges=[{"source": "L0 MLP 1", "target": "L0 MLP 0", "share": 0.9}],
        rs_lenses=None, relp_s=0.0, lens_s=0.0,
        base_run=br_last,
    )
    assert res_last.stats["check_issues"] == []

    # 2. Scalar regression model (`out == 1`) emits `"real"` hole type and `check_issues == []`!
    lst_scalar = asm.Listing(
        arch="btga", n=T, readout="all", causal=True, pos_embed=True,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=V, out=1,
        embed=np.eye(V, d, dtype=np.float32),
        pos=np.zeros((T, d), dtype=np.float32),
        layers=[ly],
        reads=np.ones((1, d), dtype=np.float32) * 0.5,
    )
    res_sc = dl_mod._lift_dual_lens_pass(
        lst_scalar, x_t,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(
            skip_local_causal=True, top_k_qk_heads=0, top_k_btga_heads=0,
            top_k_ov_units=0, top_k_mlp_units=0, eval_symbolic=False,
        ),
        scores={"ov": np.zeros((1, H, D), dtype=np.float32), "mlp": np.zeros((1, M), dtype=np.float32),
                "q": np.zeros((1, H, D), dtype=np.float32), "k": np.zeros((1, H, D), dtype=np.float32)},
        ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
    )
    assert res_sc.stats["check_issues"] == [], f"scalar out==1 produced check issues: {res_sc.stats['check_issues']}"
    assert "(vec out)" not in res_sc.text and "real)" in res_sc.text


def test_wave7d_no_heldout_val_selection_in_lifters(monkeypatch):
    """[P2-3] Verify value manifold, gated-cont, amplitude-tiered, and bipolar lifters never select on held-out val."""
    from tga_algzoo.decompile.lifters import context as ctx_mod

    # 1. `_detect_value_manifold`: picks winner strictly on train, evaluates held-out `x_va` ONCE!
    vocab = [str(k) for k in range(10)] + [f" {k}" for k in range(10)] + [f"w{k}" for k in range(20)]
    fams = ctx_mod._build_ordered_token_families(len(vocab), lambda i: vocab[i])
    assert len(fams) >= 2
    rng = np.random.default_rng(703)
    x = rng.integers(0, 20, size=(32, 16), dtype=np.int64)
    x_tr, x_va = x[:16], x[16:]
    # Give BOTH digit (0..9) and space-digit (10..19) linear weights in `s`, with digit stronger on train
    # and space-digit artificially stronger ONLY on val!
    s_vec = rng.normal(0.0, 0.05, size=len(vocab))
    for k in range(10):
        s_vec[k] = 1.0 * k - 4.5
        s_vec[10 + k] = 1.0 * k - 4.5
    act_tr = np.where(x_tr < 10, 1.0 * x_tr - 4.5, 0.2 * (x_tr - 10) + rng.normal(0.0, 1.5, size=x_tr.shape))
    act_va = np.where(x_va < 10, 0.85 * x_va - 4.0 + rng.normal(0.0, 0.3, size=x_va.shape), 2.0 * (x_va - 10) - 9.0)
    res_vm = ctx_mod._detect_value_manifold(s_vec, act_tr, act_va, x_tr, x_va, fams, tlit_fn=lambda i: i)
    assert res_vm is not None and res_vm["family"] == "digit", (
        f"expected train-winning family 'digit', got {res_vm}"
    )

    # 2. `_find_best_gated_cont_upgrade`: internal train split selects; held-out `(16, 16)` called AT MOST ONCE!
    calls_gc: list[tuple[int, int]] = []
    orig_r2 = ctx_mod._heldout_r2_1d

    def _spy_r2(f_tr, y_tr, f_va, y_va):
        calls_gc.append((int(y_tr.shape[0]), int(y_va.shape[0])))
        return orig_r2(f_tr, y_tr, f_va, y_va)

    monkeypatch.setattr(ctx_mod, "_heldout_r2_1d", _spy_r2)
    pred_tr = (x_tr < 5).astype(np.float64)
    pred_va = (x_va < 5).astype(np.float64)
    c_good_tr = rng.uniform(0.2, 2.0, size=x_tr.shape)
    c_good_va = rng.uniform(0.2, 2.0, size=x_va.shape)
    # Decoy stream fits only on val (noise on train)
    c_decoy_tr = rng.normal(0.0, 1.0, size=x_tr.shape)
    c_decoy_va = c_good_va * 1.0
    a_tr = np.where(pred_tr > 0.5, 3.0 * c_good_tr, 0.0)
    a_va = np.where(pred_va > 0.5, 3.0 * c_good_va, 0.0)
    r2_p_tr = orig_r2(pred_tr, a_tr, pred_tr, a_tr)
    up_gc = ctx_mod._find_best_gated_cont_upgrade(
        ("tok", 0, (0, 1, 2, 3, 4)), pred_tr, pred_va, a_tr, a_va, r2_p_tr, 0.99,
        [
            ("decoy", {"act_tr": c_decoy_tr, "act_va": c_decoy_va, "kind": "real"}),
            ("good", {"act_tr": c_good_tr, "act_va": c_good_va, "kind": "real"}),
        ],
        b_dof=32, strict_dof=True,
    )
    assert up_gc is not None and up_gc[5] == "good"
    heldout_gc = [c for c in calls_gc if c == (16, 16)]
    assert len(heldout_gc) == 1, f"expected 1 held-out eval in gated-cont upgrade, got {calls_gc}"

    # 3. `_try_amplitude_tiered_case`: internal train split decides; held-out `(16, 16)` called AT MOST ONCE!
    calls_gc.clear()
    a_tier_tr = np.where(x_tr == 0, 4.0, np.where(x_tr == 1, 1.5, 0.0))
    a_tier_va = np.where(x_va == 0, 4.0, np.where(x_va == 1, 1.5, 0.0))
    up_tier = ctx_mod._try_amplitude_tiered_case(
        [0, 1], 0, x_tr, x_va, a_tier_tr, a_tier_va, 0.99,
        b_dof=32, strict_dof=True, tlit_fn=lambda i: i,
    )
    assert up_tier is not None and up_tier[5] == 2
    heldout_tier = [c for c in calls_gc if c == (16, 16)]
    assert len(heldout_tier) == 1, f"expected 1 held-out eval in amplitude-tiered case, got {calls_gc}"


def test_wave7d_eval_chunk_size_300m_budget():
    """[P0-2] Token-budget `cs_eval` cap bounds 300M `layer_range=None` at `T=512` to `cs_eval <= 8`."""
    from tga_algzoo.decompile.dual_lens import _eval_chunk_size

    cuda_dev = torch.device("cuda")
    # 24-layer 300M model, full-stack (`layer_range=None`), B=64, T=512 -> budget 4096 // 512 = 8
    cs_full, keep_full = _eval_chunk_size(64, B=64, T=512, L=24, layer_range=None, dev=cuda_dev)
    assert not keep_full and cs_full == 8

    # 24-layer 300M model, banded (`layer_range=(0, 4)`), B=64, T=512 -> budget 8192 // 512 = 16
    cs_band, keep_band = _eval_chunk_size(64, B=64, T=512, L=24, layer_range=(0, 4), dev=cuda_dev)
    assert not keep_band and cs_band == 16

    # Smaller explicit `cfg.chunk_size` is never increased above user setting
    cs_small, _ = _eval_chunk_size(4, B=64, T=512, L=24, layer_range=None, dev=cuda_dev)
    assert cs_small == 4

    # Small model on GPU (`B*T <= 8192`) keeps tensors on device and keeps `cfg.chunk_size`
    cs_tiny, keep_tiny = _eval_chunk_size(64, B=64, T=16, L=4, layer_range=None, dev=cuda_dev)
    assert keep_tiny and cs_tiny == 64


def test_wave7d_tokenizer_cache_reuse_and_routers_gu_hoist():
    """[P2-1] Tokenizer caches reuse across fresh wrappers; [P2-5] `routers.py` hoists `G_U` outside `(l, site)` loop."""
    from tga_algzoo.decompile.lifters import context as ctx_mod
    from tga_algzoo.decompile.lifters import routers as rt_mod

    # 1. [P2-1] Tokenizer cache hit across repeated `_resolve_tokenizer_io` calls & fresh wrapper lambdas
    class _CountingTok:
        name_or_path = "counting-test-tok"

        def __init__(self) -> None:
            self.dec_calls = 0
            self.enc_calls = 0
            self.vocab = [str(k) for k in range(10)] + [f" {k}" for k in range(10)] + ["(", ")", "\n", " Foo"] + [f"w{i}" for i in range(40)]

        def decode(self, ids: list[int]) -> str:
            self.dec_calls += 1
            return self.vocab[int(ids[0])]

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            self.enc_calls += 1
            return [self.vocab.index(s)] if s in self.vocab else []

    tok = _CountingTok()
    V_tok = len(tok.vocab)
    _, dec1, enc1 = ctx_mod._resolve_tokenizer_io(tok)
    _, dec2, enc2 = ctx_mod._resolve_tokenizer_io(tok)
    assert dec1 is dec2 and enc1 is enc2

    fams1 = ctx_mod._build_ordered_token_families(V_tok, dec1, enc1)
    sc1 = ctx_mod._build_structural_token_classes(V_tok, dec1)
    calls_after_first = (tok.dec_calls, tok.enc_calls)

    # Second call with wrapper OR brand-new lambda + `tokenizer=tok` must hit cache with ZERO new tokenizer calls!
    fams2 = ctx_mod._build_ordered_token_families(V_tok, dec2, enc2)
    sc2 = ctx_mod._build_structural_token_classes(V_tok, dec2)
    fams3 = ctx_mod._build_ordered_token_families(V_tok, lambda i: tok.decode([i]), lambda s: tok.encode(s), tokenizer=tok)
    sc3 = ctx_mod._build_structural_token_classes(V_tok, lambda i: tok.decode([i]), tokenizer=tok)
    assert fams2 is fams1 and fams3 is fams1
    assert sc2 is sc1 and sc3 is sc1
    assert (tok.dec_calls, tok.enc_calls) == calls_after_first

    # 2. [P2-5] `routers._lift_rlens_draft_refinement` computes fallback `G_U` at most ONCE across `(l, site)` iterations
    d, V, T, B, H, D, M = 8, 8, 6, 12, 1, 2, 2
    rng = np.random.default_rng(705)
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    x_t = torch.as_tensor(x_np, dtype=torch.long)

    def _mk_ly() -> asm.Layer:
        return asm.Layer(
            mixer="btga",
            q=np.zeros((H, D, d), dtype=np.float32),
            k=np.zeros((H, D, d), dtype=np.float32),
            B=np.eye(D, dtype=np.float32)[None].copy(),
            ov=(rng.standard_normal((H, D, 3, d)) * 0.2).astype(np.float32),
            mlp=(rng.standard_normal((M, 3, d)) * 0.2).astype(np.float32),
            gamma=np.ones((H, D), dtype=np.float32),
        )

    lst4 = asm.Listing(
        arch="btga", n=T, readout="all", causal=True, pos_embed=True,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=V, out=V,
        embed=np.eye(V, d, dtype=np.float32),
        pos=np.zeros((T, d), dtype=np.float32),
        layers=[_mk_ly() for _ in range(4)],
        reads=np.eye(V, d, dtype=np.float32),
    )
    br4 = interp.interpret(lst4, x_t, dtype=torch.float32, device="cpu", defer_units=False)
    scores4 = {
        "ov": np.ones((4, H, D), dtype=np.float32),
        "mlp": np.ones((4, M), dtype=np.float32),
    }

    class _SpyWUTensor:
        def __init__(self, base: torch.Tensor) -> None:
            self._base = base
            self.float_calls = 0

        def float(self) -> torch.Tensor:
            self.float_calls += 1
            return self._base.float()

        def __getattr__(self, name: str):
            return getattr(self._base, name)

        @property
        def T(self) -> torch.Tensor:
            return self._base.T

        def __rmatmul__(self, other: torch.Tensor) -> torch.Tensor:
            return other @ self._base

    spy_wu = _SpyWUTensor(torch.as_tensor(lst4.reads))
    draft_top = rng.integers(0, V, size=(B, T), dtype=np.int64)
    draft_margin = rng.uniform(0.1, 3.0, size=(B, T)).astype(np.float64)
    rt_mod._lift_rlens_draft_refinement(
        lst4, br4, x_np[: B // 2], x_np[B // 2 :],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(skip_local_causal=True, top_k_mlp_units=2, top_k_ov_units=2),
        scores=scores4,
        W_E_dt=torch.as_tensor(lst4.embed),
        W_U_dt=spy_wu,  # type: ignore[arg-type]
        rs_lenses=None,
        layer_range=(2, 4),  # 2 layers x 2 sites = 4 iterations!
        claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, stream_info={}, refine_rules=[], circuits=[], used_names=set(),
        rho_out_tr=1.0,
        layer_draft_top1=lambda l, s: draft_top,
        layer_draft_margin=lambda l, s: draft_margin,
        G_U=None, wu_rms_col=None,
    )
    assert spy_wu.float_calls == 1, f"expected fallback G_U computed at most once across 4 (l, site) iters, got {spy_wu.float_calls}"


def test_wave8d_p1_2_scalar_out1_causal_fidelity_and_lifting():
    """[P1-2] `out == 1` scalar models produce accurate non-zero variance-normalized MSE metrics
    in `_kl_stats`, `_kl_on_off_masked`, `_val_kl_stats`, `_val_kl_on_off`, and lift causal circuits
    under `skip_local_causal=False`."""
    from tga_algzoo.decompile import dual_lens as dl_mod

    # 1. Exact formula verification on `_kl_stats` and `_kl_on_off_masked` for `out == 1`
    rng = np.random.default_rng(841)
    B_s, T_s = 16, 8
    y_ref = torch.from_numpy(rng.standard_normal((B_s, T_s, 1)).astype(np.float32))
    # Identical -> 0.0 everywhere
    m0, t0 = dl_mod._kl_stats(y_ref, y_ref.clone())
    assert m0 == 0.0 and t0 == 0.0

    # Perturb ONLY on `mask == True` positions by +1.0 -> exact closed-form check
    mask_np = np.zeros((B_s, T_s), dtype=bool)
    mask_np[:, ::2] = True
    y_cand = y_ref.clone()
    y_cand[torch.from_numpy(mask_np)] += 1.0
    var_s = max(float(y_ref.var(unbiased=False).item()), 1e-8)
    expected_on = 1.0 / (2.0 * var_s)
    expected_mean = 0.5 * expected_on

    mean_d, tail_d = dl_mod._kl_stats(y_ref, y_cand)
    assert mean_d == pytest.approx(expected_mean, rel=1e-5)
    assert tail_d == pytest.approx(expected_on, rel=1e-5)
    assert tail_d >= mean_d > 0.0

    # Masked `_kl_stats` on `mask_np` vs `~mask_np`
    m_on, t_on = dl_mod._kl_stats(y_ref, y_cand, pos_mask=mask_np)
    m_off, t_off = dl_mod._kl_stats(y_ref, y_cand, pos_mask=~mask_np)
    assert m_on == pytest.approx(expected_on, rel=1e-5) and t_on == pytest.approx(expected_on, rel=1e-5)
    assert m_off == 0.0 and t_off == 0.0

    # `_kl_on_off_masked` separates on vs off cleanly
    kl_on, kl_off = dl_mod._kl_on_off_masked(y_ref, y_cand, mask_np)
    assert kl_on == pytest.approx(expected_on, rel=1e-5)
    assert kl_off == 0.0

    # Constant reference (`var == 0`) stays finite via `1e-8` floor
    y_const = torch.ones((4, 4, 1), dtype=torch.float32)
    y_pert = y_const.clone()
    y_pert[0, 0, 0] += 0.1
    mc, tc = dl_mod._kl_stats(y_const, y_pert)
    assert np.isfinite(mc) and np.isfinite(tc) and tc >= mc > 0.0

    # 2. End-to-end `_lift_dual_lens_pass` on a real `out == 1` model with `skip_local_causal=False`!
    d, V, T, B, H, D, M = 8, 8, 8, 32, 1, 2, 4
    embed = np.eye(V, d, dtype=np.float32)
    # Single scalar readout reading dimension 7 strongly
    reads = np.zeros((1, d), dtype=np.float32)
    reads[0, 7] = 3.0
    reads[0, 0] = 0.5  # small baseline variation across tokens

    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.eye(D, dtype=np.float32)[None].copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((M, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
    )
    # MLP 0 & MLP 1 fire selectively when `in == 3` and write strongly to scalar readout dim 7!
    for m_i in (0, 1):
        ly0.mlp[m_i, 0, 3] = 4.0
        ly0.mlp[m_i, 1, 3] = 4.0
        ly0.mlp[m_i, 2, 7] = 2.5
    # MLP 2 fires on `in == 5` and writes to dim 7 with negative sign
    ly0.mlp[2, 0, 5] = 4.0
    ly0.mlp[2, 1, 5] = 4.0
    ly0.mlp[2, 2, 7] = -2.5

    lst = asm.Listing(
        arch="btga", n=T, readout="all", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=V, out=1,
        embed=embed, pos=None, layers=[ly0], reads=reads,
    )
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    # Guarantee both splits have plenty of token 3 and token 5 occurrences
    x_np[:, 1] = 3
    x_np[:, 4] = 5
    x_t = torch.from_numpy(x_np)

    scores = {
        "q": np.zeros((1, H, D), dtype=np.float32),
        "k": np.zeros((1, H, D), dtype=np.float32),
        "ov": np.zeros((1, H, D), dtype=np.float32),
        "mlp": np.array([[10.0, 10.0, 8.0, 0.0]], dtype=np.float32),
    }
    res = dl_mod._lift_dual_lens_pass(
        lst, x_t,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(skip_local_causal=False, strict_dof=False, seed=0),
        scores=scores, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
    )
    lifted = [p for p in res.provenance if not p.get("is_hole")]
    assert len(lifted) >= 1, f"expected causal circuits lifted on out==1 model, got {res.provenance}"
    causal_kls = [float(p["ablate_kl"]) for p in lifted if p.get("ablate_kl") is not None]
    assert causal_kls and max(causal_kls) > 1e-3, f"expected non-zero causal ablate_kl on out==1, got {causal_kls}"
    assert any(
        p.get("ablate_kl") is not None
        and p.get("control_kl") is not None
        and float(p["ablate_kl"]) > 1.3 * float(p["control_kl"])
        for p in lifted
    ), f"expected selective causal ablate_kl > 1.3 * control_kl on out==1, got {lifted}"


def test_wave8d_p2_1_bank_route_w_readout_uses_mean_readout_rw(monkeypatch):
    """[P2-1] `_bank_route_w(src_layer, lst.n_layers, 'readout')` returns `mean_readout_rw[1 + src_layer // bs]`
    instead of falling through to `mean_mlp_rw` and returning `1.0`."""
    from types import SimpleNamespace
    from tga_algzoo.decompile import dual_lens as dl_mod

    rs = SimpleNamespace(
        mean_readout_rw=np.array([0.10, 0.25, 0.65], dtype=np.float64),
        mean_attn_rw=[
            None,
            None,
            np.array([0.15, 0.35, 0.50], dtype=np.float64),
            np.array([0.12, 0.28, 0.60], dtype=np.float64),
        ],
        mean_mlp_rw=[
            None,
            None,
            np.array([0.20, 0.30, 0.50], dtype=np.float64),
            np.array([0.18, 0.22, 0.60], dtype=np.float64),
        ],
    )
    # 1. Direct unit checks: divisible (`n_layers=4, bs=2`) and non-divisible (`n_layers=3, bs=2`)
    assert dl_mod._bank_route_weight(2, rs, 0, 4, "readout") == pytest.approx(0.25)
    assert dl_mod._bank_route_weight(2, rs, 1, 4, "readout") == pytest.approx(0.25)
    assert dl_mod._bank_route_weight(2, rs, 2, 4, "readout") == pytest.approx(0.65)
    assert dl_mod._bank_route_weight(2, rs, 3, 4, "readout") == pytest.approx(0.65)
    # Non-multiple n_layers=3, bs=2: `src_bi == 2 == dst_bi` MUST still return readout weight 0.65, NOT 1.0!
    assert dl_mod._bank_route_weight(2, rs, 2, 3, "readout") == pytest.approx(0.65)
    # Embed bank (-1 -> bi=0)
    assert dl_mod._bank_route_weight(2, rs, -1, 4, "readout") == pytest.approx(0.10)
    # Regular attn / mlp routing still returns 1.0 within same partial block and exact cross-block weight
    assert dl_mod._bank_route_weight(2, rs, 0, 1, "attn") == 1.0
    assert dl_mod._bank_route_weight(2, rs, 0, 2, "attn") == pytest.approx(0.35)
    assert dl_mod._bank_route_weight(2, rs, 0, 2, "mlp") == pytest.approx(0.30)

    # 2. Live `_lift_dual_lens_pass` with a real Block AttnRes `RSLenses` passes a `_bank_route_w` closure
    #    that returns `rs_real.mean_readout_rw[1 + l // bs]` for `"readout"` (not `1.0`)!
    from tga_algzoo.analysis import lens as lens_mod

    d, V, T, B, H, D, M = 8, 8, 6, 8, 1, 2, 2
    rng = np.random.default_rng(842)
    layers = [
        asm.Layer(
            mixer="btga",
            q=np.zeros((H, D, d), dtype=np.float32),
            k=np.zeros((H, D, d), dtype=np.float32),
            B=np.eye(D, dtype=np.float32)[None].copy(),
            ov=(rng.standard_normal((H, D, 3, d)) * 0.1).astype(np.float32),
            mlp=(rng.standard_normal((M, 3, d)) * 0.1).astype(np.float32),
            gamma=np.ones((H, D), dtype=np.float32),
        )
        for _ in range(4)
    ]
    lst = asm.Listing(
        arch="btga", n=T, readout="all", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=V, out=V,
        embed=np.eye(V, d, dtype=np.float32), pos=None, layers=layers,
        reads=np.eye(V, d, dtype=np.float32),
        routing_block_size=2,
    )
    x_t = torch.from_numpy(rng.integers(0, V, size=(B, T), dtype=np.int64))
    rs_real = lens_mod.fit_rs_lenses(lst, x_t, device="cpu")
    assert rs_real.mean_readout_rw is not None and len(rs_real.mean_readout_rw) >= 3
    # Set distinct non-1.0 readout weights to verify exact routing
    rs_real.mean_readout_rw = np.array([0.10, 0.25, 0.65], dtype=np.float64)
    captured_ro: list[tuple[float, float]] = []
    orig_rlens_lift = dl_mod._lift_rlens_draft_refinement

    def _spy_rlens(*args, **kwargs):
        fn = kwargs.get("bank_route_w_fn")
        assert fn is not None
        captured_ro.append((fn(0, lst.n_layers, "readout"), fn(2, lst.n_layers, "readout")))
        return []

    monkeypatch.setattr(dl_mod, "_lift_rlens_draft_refinement", _spy_rlens)
    try:
        dl_mod._lift_dual_lens_pass(
            lst, x_t,
            dev=torch.device("cpu"), dt=torch.float32,
            cfg=DecompileConfig(skip_local_causal=True, top_k_mlp_units=1, top_k_ov_units=1),
            scores={"q": np.zeros((4, H, D)), "k": np.zeros((4, H, D)), "ov": np.zeros((4, H, D)), "mlp": np.zeros((4, M))},
            ug_edges=[], rs_lenses=rs_real, relp_s=0.0, lens_s=0.0,
        )
    finally:
        monkeypatch.setattr(dl_mod, "_lift_rlens_draft_refinement", orig_rlens_lift)
    assert captured_ro == [(pytest.approx(0.25), pytest.approx(0.65))]


def test_wave8d_p0_3_unbanded_base_run_ram_drop_and_caller_immutability(monkeypatch):
    """[P0-3 Perf] Unbanded `layer_range=None` drops unused/finished intermediate tensors
    (`q`, `q_routed`, `k`, `A`, `o`, `alpha`, `beta`) when `dual_lens` owns `base_run`,
    while NEVER mutating a caller-supplied `base_run`."""
    from tga_algzoo.decompile import dual_lens as dl_mod

    rng = np.random.default_rng(843)
    d, V, T, B, H, D, M = 8, 8, 6, 12, 1, 2, 2
    layers = [
        _make_bgdn_unit_layer(d, heads=H, head_dim=D, mlp_dim=M),
        _make_bgdn_unit_layer(d, heads=H, head_dim=D, mlp_dim=M),
        _make_btga_unit_layer(d, heads=H, head_dim=D, mlp_dim=M),
        _make_btga_unit_layer(d, heads=H, head_dim=D, mlp_dim=M),
    ]
    lst = asm.Listing(
        arch="hybrid", n=T, readout="all", causal=True, pos_embed=False, conv_size=4,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=V, out=V,
        embed=np.eye(V, d, dtype=np.float32), pos=None, layers=layers,
        reads=np.eye(V, d, dtype=np.float32),
    )
    x_t = torch.from_numpy(rng.integers(0, V, size=(B, T), dtype=np.int64))
    scores = {
        "q": np.ones((4, H, D), dtype=np.float32),
        "k": np.ones((4, H, D), dtype=np.float32),
        "ov": np.ones((4, H, D), dtype=np.float32),
        "mlp": np.ones((4, M), dtype=np.float32),
        "alpha": np.ones((4, H), dtype=np.float32),
        "beta": np.ones((4, H), dtype=np.float32),
    }

    # Case A: `base_run=None` (`owns_base_run=True`) across BOTH unchunked (`chunk_size=16`) and chunked (`chunk_size=4`)
    for cs in (16, 4):
        snaps: dict[str, list[set[str]]] = {}
        orig_conv = dl_mod._lift_bgdn_conv_circuits
        orig_kv = dl_mod._lift_bgdn_multislot_kv
        orig_btga = dl_mod._lift_btga_routing_circuits
        orig_swiglu = dl_mod._lift_split_swiglu_circuits

        def _wrap(tag: str, fn):
            def _inner(lst_a, br_a, *args, **kwargs):
                snaps.setdefault(tag, [set(d_l.keys()) for d_l in br_a.layers])
                return fn(lst_a, br_a, *args, **kwargs)
            return _inner

        monkeypatch.setattr(dl_mod, "_lift_bgdn_conv_circuits", _wrap("conv", orig_conv))
        monkeypatch.setattr(dl_mod, "_lift_bgdn_multislot_kv", _wrap("kv", orig_kv))
        monkeypatch.setattr(dl_mod, "_lift_btga_routing_circuits", _wrap("btga", orig_btga))
        monkeypatch.setattr(dl_mod, "_lift_split_swiglu_circuits", _wrap("swiglu", orig_swiglu))
        try:
            dl_mod._lift_dual_lens_pass(
                lst, x_t,
                dev=torch.device("cpu"), dt=torch.float32,
                cfg=DecompileConfig(skip_local_causal=True, chunk_size=cs, top_k_mlp_units=2, top_k_ov_units=2),
                scores=scores, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
                layer_range=None, base_run=None,
            )
        finally:
            monkeypatch.setattr(dl_mod, "_lift_bgdn_conv_circuits", orig_conv)
            monkeypatch.setattr(dl_mod, "_lift_bgdn_multislot_kv", orig_kv)
            monkeypatch.setattr(dl_mod, "_lift_btga_routing_circuits", orig_btga)
            monkeypatch.setattr(dl_mod, "_lift_split_swiglu_circuits", orig_swiglu)

        # At creation time (visible in `conv`): never-used keys already skipped!
        for li in (0, 1):
            assert "q" not in snaps["conv"][li] and "out_raw_e2" not in snaps["conv"][li]
        for li in (2, 3):
            assert "q_routed" not in snaps["conv"][li] and "o" not in snaps["conv"][li]

        # Right before `_lift_bgdn_multislot_kv`: bGDN `q_routed` & `k` already dropped!
        for li in (0, 1):
            assert "q_routed" not in snaps["kv"][li] and "k" not in snaps["kv"][li]

        # Right before `_lift_btga_routing_circuits`: all bGDN intermediates dropped, bTGA `q`/`k` dropped, `A` still alive!
        for li in (0, 1):
            assert snaps["btga"][li].isdisjoint({"q", "q_routed", "k", "o", "alpha", "beta"})
        for li in (2, 3):
            assert "q" not in snaps["btga"][li] and "k" not in snaps["btga"][li]
            assert "A" in snaps["btga"][li]

        # By Family 5 (`swiglu`): ALL intermediate routing tensors dropped on EVERY layer, `ov`/`mlp` preserved!
        for li in range(4):
            assert snaps["swiglu"][li].isdisjoint({"q", "q_routed", "k", "A", "o", "alpha", "beta"})
            assert "ov" in snaps["swiglu"][li] and "mlp" in snaps["swiglu"][li]

    # Case B: Caller-owned `base_run` (`owns_base_run=False`) MUST NOT be mutated!
    caller_run = interp.interpret(lst, x_t, dtype=torch.float32, device="cpu", defer_units=False)
    orig_layer_keys = [set(d_l.keys()) for d_l in caller_run.layers]
    orig_layer_ids = [{k: id(v) for k, v in d_l.items()} for d_l in caller_run.layers]
    assert all("q_routed" in orig_layer_keys[li] and "k" in orig_layer_keys[li] for li in (0, 1))
    assert all("q" in orig_layer_keys[li] and "A" in orig_layer_keys[li] for li in (2, 3))

    dl_mod._lift_dual_lens_pass(
        lst, x_t,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(skip_local_causal=True, top_k_mlp_units=2, top_k_ov_units=2),
        scores=scores, ug_edges=[], rs_lenses=None, relp_s=0.0, lens_s=0.0,
        layer_range=None, base_run=caller_run,
    )
    assert [set(d_l.keys()) for d_l in caller_run.layers] == orig_layer_keys
    assert [{k: id(v) for k, v in d_l.items()} for d_l in caller_run.layers] == orig_layer_ids


def test_wave9b_p0_3_kl_on_off_from_vec_parity_and_family5d_single_pass(monkeypatch):
    """[Wave 9B P0-3] `_kl_on_off_from_vec` matches `rslens_kl.kl_on_off_masked*` and
    `_scalar_kl_on_off_masked` across `readout='all'/'last'`, `C==1`, `C<4096`, and `use_hidden_kl=True`,
    and Family 5d computes per-position `kl_pos` ONCE without retaining `lg_ab` or re-running vocab GEMMs."""
    from rslens import kl as rslens_kl
    from tga_algzoo.decompile import dual_lens as dl_mod

    g = torch.Generator().manual_seed(903)
    B_va, T, d = 6, 8, 12

    # --- Part A: Exact parity across all 3 divergence paths x both readouts x edge masks ---
    for readout in ("all", "last"):
        mask_2d = torch.rand((B_va, T), generator=g) > 0.45
        mask_eff = mask_2d if readout == "all" else mask_2d[:, -1]
        all_t = torch.ones_like(mask_eff)
        all_f = torch.zeros_like(mask_eff)

        # 1. Scalar (`C == 1`)
        sh_1 = (B_va, T, 1) if readout == "all" else (B_va, 1)
        ref_1 = torch.randn(sh_1, generator=g, dtype=torch.float32)
        cand_1 = ref_1 + 0.35 * torch.randn(sh_1, generator=g, dtype=torch.float32)
        kv_1 = dl_mod._scalar_div_vec(ref_1, cand_1)
        for m in (mask_eff, all_t, all_f):
            _, _, r_on, r_off = dl_mod._scalar_kl_on_off_masked(ref_1, cand_1, m)
            g_on, g_off = dl_mod._kl_on_off_from_vec(kv_1, m)
            assert g_on == pytest.approx(r_on, rel=1e-6, abs=1e-7)
            assert g_off == pytest.approx(r_off, rel=1e-6, abs=1e-7)

        # 2. Standard logits (`C < 4096`)
        C_sm = 24
        sh_lg = (B_va, T, C_sm) if readout == "all" else (B_va, C_sm)
        ref_lg = torch.randn(sh_lg, generator=g, dtype=torch.float32)
        cand_lg = ref_lg + 0.35 * torch.randn(sh_lg, generator=g, dtype=torch.float32)
        ref_lse = rslens_kl.precompute_lse(ref_lg)
        kv_lg = rslens_kl.kl_vec(ref_lg, cand_lg, ref_lse=ref_lse)
        for m in (mask_eff, all_t, all_f):
            _, _, r_on, r_off = rslens_kl.kl_on_off_masked(ref_lg, cand_lg, m, ref_lse=ref_lse)
            g_on, g_off = dl_mod._kl_on_off_from_vec(kv_lg, m)
            assert g_on == pytest.approx(r_on, rel=1e-6, abs=1e-7)
            assert g_off == pytest.approx(r_off, rel=1e-6, abs=1e-7)

        # 3. Hidden-KL (`use_hidden_kl=True`)
        C_hd = 64
        W_U = torch.randn((C_hd, d), generator=g, dtype=torch.float32) * 0.3
        sh_h = (B_va, T, d) if readout == "all" else (B_va, 1, d)
        ref_h = torch.randn(sh_h, generator=g, dtype=torch.float32)
        cand_h = ref_h + 0.35 * torch.randn(sh_h, generator=g, dtype=torch.float32)
        ref_ent, ref_expw = rslens_kl.precompute_hidden_kl_ref_from_hidden(ref_h, W_U)
        kv_hd = rslens_kl.kl_vec_hidden(cand_h, ref_ent, ref_expw, W_U)
        m_hd_list = [mask_2d[:, -1:] if readout == "last" else mask_2d, torch.ones_like(mask_eff), torch.zeros_like(mask_eff)]
        for m in m_hd_list:
            _, _, r_on, r_off = rslens_kl.kl_on_off_masked_hidden(cand_h, ref_ent, ref_expw, W_U, m)
            g_on, g_off = dl_mod._kl_on_off_from_vec(kv_hd, m)
            assert g_on == pytest.approx(r_on, rel=1e-6, abs=1e-7)
            assert g_off == pytest.approx(r_off, rel=1e-6, abs=1e-7)

    # --- Part B: Family 5d runs `kl_vec` ONCE per `mc_ready` group and ZERO extra `kl_on_off_masked` in Stage B ---
    # 2-layer model where L0 MLP 0 is an `S->S` feature (`stream_info`) firing on `in == 2` and L1 MLP 0 is
    # a composed `S->R` rule (`in_edges_by_target`: `L0 MLP 0 -> L1 MLP 0`) boosting token 5, so Family 5d
    # Stage A computes `kl_pos` ONCE and Stage B reuses `kl_pos` for `sv_va` with ZERO extra vocab GEMMs!
    V, d_m = 8, 8
    embed = np.eye(V, d_m, dtype=np.float32)
    reads = np.zeros((V, d_m), dtype=np.float32)
    reads[5, 3] = 4.0  # dim 3 -> token 5 ONLY; dim 7 is invisible to W_U (`pol_r == "none"`) so L0 MLP 0 -> Family 5c!
    reads[0, 0] = 1.0
    ly0 = _make_bgdn_unit_layer(d_m, heads=1, head_dim=1, mlp_dim=1)
    ly0.mlp[0, :, :] = 0.01
    ly0.mlp[0, 0, 2] = 6.0
    ly0.mlp[0, 1, 2] = 6.0
    ly0.mlp[0, 2, 0] = 0.0
    ly0.mlp[0, 2, 3] = 0.0
    ly0.mlp[0, 2, 7] = 4.0  # sharp in W_E (token 7), strictly null in W_U -> Family 5c `S->S` feature into `stream_info`!
    ly1 = _make_bgdn_unit_layer(d_m, heads=1, head_dim=1, mlp_dim=1)
    ly1.mlp[0, :, :] = 0.01
    ly1.mlp[0, 0, 7] = 6.0
    ly1.mlp[0, 1, 7] = 6.0
    ly1.mlp[0, 2, 3] = 4.0  # sharp in W_U (token 5) -> Family 5d `mlp-rule`, composed from L0 MLP 0!
    lst = asm.Listing(
        arch="bgdn", n=6, readout="all", causal=True, pos_embed=False, conv_size=4,
        heads=1, head_dim=1, mlp_dim=1, d=d_m, vocab=V, out=V,
        embed=embed, pos=None, layers=[ly0, ly1], reads=reads,
    )
    rng = np.random.default_rng(904)
    x_np = rng.integers(0, V - 1, size=(24, 6), dtype=np.int64)  # tokens 0..6 so dim 7 is exclusively L0 MLP 0
    x_np[:, 1] = 2  # guarantee token 2 appears on both train & val splits
    x_t = torch.from_numpy(x_np)
    scores = {
        "q": np.zeros((2, 1, 1), dtype=np.float32),
        "k": np.zeros((2, 1, 1), dtype=np.float32),
        "ov": np.zeros((2, 1, 1), dtype=np.float32),
        "mlp": np.ones((2, 1), dtype=np.float32),
        "alpha": np.zeros((2, 1), dtype=np.float32),
        "beta": np.zeros((2, 1), dtype=np.float32),
    }
    ug_edges = [{"source": "L0 MLP 0", "target": "L1 MLP 0", "share": 0.95}]

    n_direct_kl_vec = 0
    n_vec_mask_calls = 0
    in_rslens_agg = False
    orig_kl_vec = rslens_kl.kl_vec
    orig_kl_on_off_masked = rslens_kl.kl_on_off_masked
    orig_kl_stats = rslens_kl.kl_stats
    orig_kl_from_vec = dl_mod._kl_on_off_from_vec
    on_off_calls_after_direct_kl_vec = 0

    def _count_kl_vec(*args, **kwargs):
        nonlocal n_direct_kl_vec
        if not in_rslens_agg:
            n_direct_kl_vec += 1
        return orig_kl_vec(*args, **kwargs)

    def _count_kl_on_off(*args, **kwargs):
        nonlocal in_rslens_agg, on_off_calls_after_direct_kl_vec
        if n_direct_kl_vec > 0:
            on_off_calls_after_direct_kl_vec += 1
        in_rslens_agg = True
        try:
            return orig_kl_on_off_masked(*args, **kwargs)
        finally:
            in_rslens_agg = False

    def _wrap_kl_stats(*args, **kwargs):
        nonlocal in_rslens_agg
        in_rslens_agg = True
        try:
            return orig_kl_stats(*args, **kwargs)
        finally:
            in_rslens_agg = False

    def _count_from_vec(*args, **kwargs):
        nonlocal n_vec_mask_calls
        n_vec_mask_calls += 1
        return orig_kl_from_vec(*args, **kwargs)

    # Route MLPs directly to Family 5c/5d (bypassing split-SwiGLU Family 5 pre-claimer)
    monkeypatch.setattr(dl_mod, "_lift_split_swiglu_circuits", lambda *a, **kw: [])
    monkeypatch.setattr(rslens_kl, "kl_vec", _count_kl_vec)
    monkeypatch.setattr(rslens_kl, "kl_on_off_masked", _count_kl_on_off)
    monkeypatch.setattr(rslens_kl, "kl_stats", _wrap_kl_stats)
    monkeypatch.setattr(dl_mod, "_kl_on_off_from_vec", _count_from_vec)

    res = dl_mod._lift_dual_lens_pass(
        lst, x_t,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(
            skip_local_causal=False, verify_subcircuit=False, top_k_mlp_units=2, top_k_ov_units=1,
        ),
        scores=scores, ug_edges=ug_edges, rs_lenses=None, relp_s=0.0, lens_s=0.0,
    )
    mlp_rules = [pv for pv in res.provenance if pv.get("kind") == "mlp-rule"]
    assert len(mlp_rules) >= 1, f"expected Family 5d mlp-rule, got {res.provenance}"
    # Family 5d Stage A computed `kl_pos` ONCE directly via `kl_vec`, and Stage B masked `kl_pos` in O(B*T)
    # with ZERO extra `kl_on_off_masked` / `kl_vec` calls!
    assert n_direct_kl_vec == 1
    assert n_vec_mask_calls >= 2  # Stage A `va_in` + Stage B composed `sv_va`
    assert on_off_calls_after_direct_kl_vec == 0
    assert mlp_rules[0]["metrics"].get("composed_from") is not None
    assert mlp_rules[0]["ablate_kl"] > mlp_rules[0]["control_kl"]


def test_wave11c_no_layer_cpu_cache_thrashing_in_dual_lens_and_subspace(monkeypatch):
    """[Wave 11C P1-1 Perf] Zero `_layer_cpu_cache` 1-layer LRU thrashing:
    (A) `_lift_subspace_coop_banks` section 3 (`_parse_unclaimed_unit`, Phase 1, Phase 3) never calls
        `layer_act_cpu` for full-layer copies;
    (B) `dual_lens._lift_dual_lens_pass` at `B*T >= 8192` (`_max_cpu_cache_layers == 1`) performs ZERO
        full-layer `[B, T, M]` MLP cache-thrash copies across interleaved multi-layer score-sorted loops
        (Family 5 Stage A, 5f, 6, `bgdn_ov_pool`, cross-layer ablations)."""
    from tga_algzoo.decompile import dual_lens as dl_mod
    from tga_algzoo.decompile.lifters.mlp import _lift_subspace_coop_banks

    # --- Part A: `_lift_subspace_coop_banks` section 3 makes ZERO extra `layer_act_cpu` calls ---
    rng = np.random.default_rng(1101)
    B_a, vs_a, T_a, d_a, V_a = 48, 32, 16, 12, 12
    embed_a = np.eye(V_a, d_a, dtype=np.float32)
    reads_a = np.eye(V_a, d_a, dtype=np.float32)
    ly0_a = _make_bgdn_unit_layer(d_a, heads=1, head_dim=2, mlp_dim=4)
    ly1_a = _make_bgdn_unit_layer(d_a, heads=1, head_dim=2, mlp_dim=4)
    # Plant clean cross-layer community L0 OV 0.0 -> L1 MLP 0 firing on `in == 3`
    ly0_a.ov[0, 0, 1] = 0.0
    ly0_a.ov[0, 0, 1, 3] = 5.0
    ly0_a.ov[0, 0, 2] = 0.0
    ly0_a.ov[0, 0, 2, 7] = 3.0
    ly1_a.mlp[0, 0] = 0.0
    ly1_a.mlp[0, 0, 7] = 5.0
    ly1_a.mlp[0, 1] = 0.0
    ly1_a.mlp[0, 1, 7] = 5.0
    ly1_a.mlp[0, 2] = 0.0
    ly1_a.mlp[0, 2, 5] = 4.0
    lst_a = asm.Listing(
        arch="bgdn", n=T_a, d=d_a, heads=1, head_dim=2, mlp_dim=4,
        vocab=V_a, out=V_a, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed_a, pos=None, layers=[ly0_a, ly1_a], reads=reads_a,
    )
    x_a = rng.integers(0, V_a, size=(B_a, T_a), dtype=np.int64)
    x_a[:, 2] = 3
    m_trig = (x_a == 3).astype(np.float32)
    ov0_a = np.zeros((B_a, T_a, 2), dtype=np.float32)
    ov0_a[:, :, 0] = 3.0 * m_trig + 0.05 * rng.normal(size=(B_a, T_a)).astype(np.float32)
    mlp1_a = np.zeros((B_a, T_a, 4), dtype=np.float32)
    mlp1_a[:, :, 0] = 3.0 * m_trig + 0.05 * rng.normal(size=(B_a, T_a)).astype(np.float32)
    run_a = interp.Run(
        logits=torch.zeros((B_a, T_a, V_a)),
        resid={"L0 attn": torch.zeros((B_a, T_a, d_a)), "L1 mlp": torch.zeros((B_a, T_a, d_a)), "output": torch.zeros((B_a, T_a, d_a))},
        layers=[
            {"mixer": "bgdn", "ov": torch.from_numpy(ov0_a), "mlp": torch.zeros((B_a, T_a, 4))},
            {"mixer": "bgdn", "ov": torch.zeros((B_a, T_a, 2)), "mlp": torch.from_numpy(mlp1_a)},
        ],
        writes={}, units={},
    )
    # Provide many cross-layer edges spanning both layers to exercise `_parse_unclaimed_unit` + Phase 1 + Phase 3
    ug_edges_a = [
        {"source": "L0 OV 0.0", "target": "L1 MLP 0", "side": "gate", "share": 0.92},
        {"source": "L0 MLP 1", "target": "L1 MLP 2", "side": "up", "share": 0.35},
        {"source": "L0 OV 0.1", "target": "L1 OV 0.0", "side": "v", "share": 0.30},
    ]
    act_calls: list[tuple[int, str]] = []

    def _spy_act_cpu(li: int, ka: str) -> np.ndarray:
        act_calls.append((li, ka))
        return run_a.layers[li][ka].detach().float().cpu().numpy()

    added_a = _lift_subspace_coop_banks(
        lst_a, run_a, x_a[:vs_a], x_a[vs_a:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=False, verify_subcircuit=False),
        scores={"ov": np.ones((2, 1, 2)), "mlp": np.ones((2, 4))},
        W_E_dt=torch.from_numpy(embed_a), W_U_dt=torch.from_numpy(reads_a), rs_lenses=None,
        layer_range=(0, 2), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={}, stream_info={}, stream_exprs=[],
        combine_rules=[], circuits=[], used_names=set(), rho_out_tr=1.0,
        ug_edges=ug_edges_a,
        val_kl_on_off=lambda _m, **_kw: (0.25, 0.01),
        layer_act_cpu=_spy_act_cpu,
    )
    # Cross-layer community L0 OV 0.0 + L1 MLP 0 was lifted AND `layer_act_cpu` was NEVER called for section 3!
    assert any(c.kind == "subspace-bank" and len(c.layers) >= 2 for c in added_a)
    assert act_calls == [], f"expected ZERO full-layer `_act_cpu` calls in section 3, got {act_calls}"

    # --- Part B: `dual_lens._lift_dual_lens_pass` at B*T == 8192 (`_max_cpu_cache_layers == 1`) ---
    B_b, T_b, d_b, V_b, M_b, H_b, D_b = 64, 128, 8, 8, 8, 1, 2
    assert B_b * T_b >= 8192
    rng_b = np.random.default_rng(1102)
    embed_b = np.eye(V_b, d_b, dtype=np.float32)
    reads_b = np.eye(V_b, d_b, dtype=np.float32)
    layers_b = [
        _make_bgdn_unit_layer(d_b, heads=H_b, head_dim=D_b, mlp_dim=M_b),
        _make_bgdn_unit_layer(d_b, heads=H_b, head_dim=D_b, mlp_dim=M_b),
        _make_btga_unit_layer(d_b, heads=H_b, head_dim=D_b, mlp_dim=M_b),
    ]
    for ly in layers_b:
        ly.mlp[:, :, :] = rng_b.normal(0.0, 0.25, ly.mlp.shape).astype(np.float32)
        ly.ov[:, :, :, :] = rng_b.normal(0.0, 0.25, ly.ov.shape).astype(np.float32)
    lst_b = asm.Listing(
        arch="hybrid", n=T_b, d=d_b, heads=H_b, head_dim=D_b, mlp_dim=M_b,
        vocab=V_b, out=V_b, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed_b, pos=None, layers=layers_b, reads=reads_b,
    )
    x_b = torch.from_numpy(rng_b.integers(0, V_b, size=(B_b, T_b), dtype=np.int64))
    run_b = interp.interpret(lst_b, x_b, dtype=torch.float32, defer_units=False)

    # Spy on full-tensor vs sliced/indexed `.numpy()` conversions on `base_run.layers[l]["mlp"]` / `["ov"]`
    copy_events: list[tuple[int, str, tuple[int, ...], bool]] = []

    class _CopySpyTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor, layer_i: int, key_s: str, is_full: bool = True):
            raw = data.as_subclass(torch.Tensor).detach()
            obj = torch.Tensor._make_subclass(cls, raw, require_grad=False)
            obj._layer_i = layer_i
            obj._key_s = key_s
            obj._is_full = is_full
            return obj

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            plain_args = [a.as_subclass(torch.Tensor) if isinstance(a, cls) else a for a in args]
            plain_kwargs = {k: (v.as_subclass(torch.Tensor) if isinstance(v, cls) else v) for k, v in kwargs.items()}
            return func(*plain_args, **plain_kwargs)

        def detach(self):
            return _CopySpyTensor(self.as_subclass(torch.Tensor).detach(), self._layer_i, self._key_s, self._is_full)

        def float(self):
            return _CopySpyTensor(self.as_subclass(torch.Tensor).float(), self._layer_i, self._key_s, self._is_full)

        def cpu(self):
            return _CopySpyTensor(self.as_subclass(torch.Tensor).cpu(), self._layer_i, self._key_s, self._is_full)

        def index_select(self, dim, index):
            return _CopySpyTensor(self.as_subclass(torch.Tensor).index_select(dim, index), self._layer_i, self._key_s, False)

        def __getitem__(self, item):
            return _CopySpyTensor(self.as_subclass(torch.Tensor).__getitem__(item), self._layer_i, self._key_s, False)

        def numpy(self, *args, **kwargs):
            copy_events.append((self._layer_i, self._key_s, tuple(self.shape), self._is_full))
            return self.as_subclass(torch.Tensor).numpy(*args, **kwargs)

    for li in range(3):
        run_b.layers[li]["mlp"] = _CopySpyTensor(run_b.layers[li]["mlp"], li, "mlp", True)
        run_b.layers[li]["ov"] = _CopySpyTensor(run_b.layers[li]["ov"], li, "ov", True)

    # Interleave MLP scores strictly across layers (L0, L1, L2, L0, L1, L2, ...) so naive 1-layer LRU thrashes 100%!
    mlp_sc_b = np.zeros((3, M_b), dtype=np.float32)
    for m_i in range(M_b):
        for l_i in range(3):
            mlp_sc_b[l_i, m_i] = float((M_b - m_i) * 10 + (3 - l_i))
    ov_sc_b = np.zeros((3, H_b, D_b), dtype=np.float32)
    for c_i in range(D_b):
        for l_i in range(3):
            ov_sc_b[l_i, 0, c_i] = float((D_b - c_i) * 10 + (3 - l_i))
    scores_b = {
        "q": np.zeros((3, H_b, D_b), dtype=np.float32),
        "k": np.zeros((3, H_b, D_b), dtype=np.float32),
        "ov": ov_sc_b,
        "mlp": mlp_sc_b,
        "alpha": np.zeros((3, H_b), dtype=np.float32),
        "beta": np.zeros((3, H_b), dtype=np.float32),
    }
    ug_edges_b = [
        {"source": f"L{l_i} MLP {m_i}", "target": f"L{l_i + 1} Q 0.0", "side": "q", "share": 0.25}
        for l_i in (0, 1) for m_i in range(M_b)
    ]

    # Isolate `dual_lens.py`'s multi-layer score-sorted loops (bgdn_ov_pool, Family 5 Stage A, 5f, 6)
    for fn_nm in (
        "_lift_bgdn_conv_circuits",
        "_lift_bgdn_multislot_kv",
        "_lift_btga_routing_circuits",
        "_lift_split_swiglu_circuits",
        "_lift_rlens_draft_refinement",
        "_lift_bos_anchor_banks",
        "_lift_polysemantic_branches",
        "_lift_subspace_coop_banks",
    ):
        monkeypatch.setattr(dl_mod, fn_nm, lambda *a, **kw: [])

    res_b = dl_mod._lift_dual_lens_pass(
        lst_b, x_b,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(
            skip_local_causal=True,
            top_k_qk_heads=2, top_k_btga_heads=1,
            top_k_mlp_units=3 * M_b, top_k_ov_units=3 * D_b,
            top_k_coop_contexts=4,
        ),
        scores=scores_b, ug_edges=ug_edges_b, rs_lenses=None, relp_s=0.0, lens_s=0.0,
        base_run=run_b,
    )
    assert res_b.stats["check_issues"] == []

    full_mlp_copies = [e for e in copy_events if e[1] == "mlp" and e[3]]
    sliced_mlp_copies = [e for e in copy_events if e[1] == "mlp" and not e[3]]
    full_ov_copies = [e for e in copy_events if e[1] == "ov" and e[3]]
    # ZERO full-layer MLP LRU thrashing copies (previously >= 24 full copies in Stage A alone!)
    assert full_mlp_copies == [], f"unexpected full-layer MLP copies: {full_mlp_copies}"
    # At most 1 batched `_prefetch_cols_cpu` per layer per loop (Stage A + 5f + 2 rounds of Family 6 <= 12 total, NOT O(units)!)
    assert len(sliced_mlp_copies) <= 12, f"expected batched per-layer MLP transfers, got {len(sliced_mlp_copies)}"
    # Sequential kurtosis scan does at most 1 full OV copy per bGDN layer (2 layers) — ZERO thrashing in `bgdn_ov_pool`!
    assert len(full_ov_copies) <= 2, f"unexpected OV LRU thrashing: {full_ov_copies}"


def test_wave11c_site_filter_r_refine_and_r_confidence(monkeypatch):
    """[Wave 11C Track 2] `r-refine` and `r-confidence` circuits in `routers.py` and `mlp.py` pass
    `site_filter` to `recruit_units_for_features` so `(l, site)` circuits NEVER cross-recruit units
    from the opposite sublayer at the same layer `l`."""
    from tga_algzoo.decompile.lifters import mlp as mlp_mod, routers as routers_mod

    rng = np.random.default_rng(1103)
    B, vs, T, d, V = 64, 40, 16, 16, 16
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)

    l0 = _make_bgdn_unit_layer(d, heads=1, head_dim=4, mlp_dim=4)
    l1 = _make_btga_unit_layer(d, heads=1, head_dim=4, mlp_dim=4)
    # Plant BOTH `L1 MLP 0..1` and `L1 OV 0.0..0.1` with identical R-read on tok 1 and R-write boosting tok 3,
    # and BOTH `L1 MLP 2..3` and `L1 OV 0.2..0.3` firing on `draft-margin > tau` boosting tok 4!
    for m in (0, 1):
        l1.mlp[m, :, :] = 0.0
        l1.mlp[m, 0, 1] = 4.0
        l1.mlp[m, 1, 1] = 4.0
        l1.mlp[m, 2, 3] = 3.0
    for c in (0, 1):
        l1.ov[0, c, :, :] = 0.0
        l1.ov[0, c, 0, 1] = 4.0
        l1.ov[0, c, 1, 1] = 4.0
        l1.ov[0, c, 2, 3] = 3.0
    for m in (2, 3):
        l1.mlp[m, 0:2, :] = rng.normal(0.0, 0.05, size=(2, d)).astype(np.float32)
        l1.mlp[m, 2, :] = 0.0
        l1.mlp[m, 2, 4] = 3.0
    for c in (2, 3):
        l1.ov[0, c, 0:2, :] = rng.normal(0.0, 0.05, size=(2, d)).astype(np.float32)
        l1.ov[0, c, 2, :] = 0.0
        l1.ov[0, c, 2, 4] = 3.0

    lst = asm.Listing(
        arch="hybrid", n=T, d=d, heads=1, head_dim=4, mlp_dim=4,
        vocab=V, out=V, readout="all", causal=True, pos_embed=False, conv_size=4,
        embed=embed, pos=None, layers=[l0, l1], reads=reads,
    )
    x_np = rng.integers(0, V, size=(B, T), dtype=np.int64)
    # Independent `draft_top1` and `draft_margin` (not correlated with `in`)
    draft_top1 = rng.integers(0, V, size=(B, T), dtype=np.int64)
    draft_top1[:, 3] = 1
    draft_top1[:, 9] = 1
    m_rr = (draft_top1 == 1).astype(np.float32)

    raw_m = rng.uniform(0.0, 4.0, size=(B, T)).astype(np.float32)
    hi_margin = raw_m > 2.0
    draft_margin = raw_m
    m_conf = hi_margin.astype(np.float32)

    # Identical activations across MLP and OV at layer 1 so WITHOUT `site_filter`, recruitment would mix OV & MLP!
    sig_rr = 3.5 * m_rr + 0.05 * rng.normal(size=(B, T)).astype(np.float32)
    sig_cf = 3.5 * m_conf + 0.05 * rng.normal(size=(B, T)).astype(np.float32)
    mlp1 = np.stack([sig_rr, sig_rr, sig_cf, sig_cf], axis=-1).astype(np.float32)
    ov1 = np.stack([sig_rr, sig_rr, sig_cf, sig_cf], axis=-1).astype(np.float32)

    run = interp.Run(
        logits=torch.zeros((B, T, V)),
        resid={
            "L0 attn": torch.zeros((B, T, d)),
            "L1 attn": torch.zeros((B, T, d)),
            "L1 mlp": torch.zeros((B, T, d)),
            "output": torch.zeros((B, T, d)),
        },
        layers=[
            {"mixer": "bgdn", "ov": torch.zeros((B, T, 4)), "mlp": torch.zeros((B, T, 4))},
            {"mixer": "btga", "ov": torch.from_numpy(ov1), "mlp": torch.from_numpy(mlp1)},
        ],
        writes={}, units={},
    )
    G_U = (reads.T @ reads).astype(np.float64)
    wu_rms = float(np.sqrt(np.trace(G_U) / d))

    # --- Part A: `routers._lift_rlens_draft_refinement` passes `site_filter` for BOTH `r-refine` and `r-confidence` ---
    router_site_filters: list[str | None] = []
    orig_rec_routers = routers_mod.recruit_units_for_features

    def _spy_rec_routers(*args, **kwargs):
        router_site_filters.append(kwargs.get("site_filter"))
        return orig_rec_routers(*args, **kwargs)

    monkeypatch.setattr(routers_mod, "recruit_units_for_features", _spy_rec_routers)

    added_r = routers_mod._lift_rlens_draft_refinement(
        lst, run, x_np[:vs], x_np[vs:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=True, seed=0),
        scores={"ov": np.ones((2, 1, 4)), "mlp": np.ones((2, 4))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(1, 2), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, stream_info={}, refine_rules=[], circuits=[], used_names=set(),
        rho_out_tr=1.0, G_U=G_U, wu_rms_col=wu_rms,
        layer_draft_top1=lambda _l, _s: draft_top1,
        layer_draft_margin=lambda _l, _s: draft_margin,
        scan_all_band_units=True,
    )
    rr_mlp = [c for c in added_r if c.kind == "r-refine" and c.sublayer == "mlp"]
    rr_attn = [c for c in added_r if c.kind == "r-refine" and c.sublayer == "attn"]
    rc_mlp = [c for c in added_r if c.kind == "r-confidence" and c.sublayer == "mlp"]
    rc_attn = [c for c in added_r if c.kind == "r-confidence" and c.sublayer == "attn"]
    assert len(rr_mlp) >= 1 and len(rr_attn) >= 1
    assert len(rc_mlp) >= 1 and len(rc_attn) >= 1
    assert router_site_filters and all(sf in ("mlp", "ov") for sf in router_site_filters)
    assert "mlp" in router_site_filters and "ov" in router_site_filters
    for c in rr_mlp + rc_mlp:
        assert all(" MLP " in u for u in c.units), f"mlp circuit recruited non-MLP units: {c.units}"
    for c in rr_attn + rc_attn:
        assert all(" OV " in u for u in c.units), f"attn circuit recruited non-OV units: {c.units}"

    # --- Part B: `mlp._lift_split_swiglu_circuits` `r-refine` passes `site_filter='mlp'` ---
    mlp_site_filters: list[str | None] = []
    orig_rec_mlp = mlp_mod.recruit_units_for_features

    def _spy_rec_mlp(*args, **kwargs):
        mlp_site_filters.append(kwargs.get("site_filter"))
        return orig_rec_mlp(*args, **kwargs)

    monkeypatch.setattr(mlp_mod, "recruit_units_for_features", _spy_rec_mlp)

    added_m = mlp_mod._lift_split_swiglu_circuits(
        lst, run, x_np[:vs], x_np[vs:],
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=DecompileConfig(strict_dof=True, skip_local_causal=True, seed=0),
        scores={"ov": np.ones((2, 1, 4)), "mlp": np.ones((2, 4))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(1, 2), claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={}, stream_info={}, stream_exprs=[],
        combine_rules=[], refine_rules=[], circuits=[], used_names=set(), rho_out_tr=1.0,
        layer_draft_top1=lambda _l, _s: draft_top1,
        scan_all_band_units=True,
        include_single_factor=True,
    )
    mlp_rr = [c for c in added_m if c.kind == "r-refine"]
    assert len(mlp_rr) >= 1
    assert "mlp" in mlp_site_filters
    for c in mlp_rr:
        assert all(" MLP " in u for u in c.units), f"mlp r-refine recruited non-MLP units: {c.units}"






