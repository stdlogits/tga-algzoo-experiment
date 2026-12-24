"""Tests for `tga_algzoo/lens.py`: exact bGDN unrolling, RelP R/S-lens Jacobians, and unit edges."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from tga_algzoo import asm, interp, lens
from tga_algzoo.compile import compile_program
from test_lm_decompile import _make_heterogeneous_routed_listing


def test_unroll_bgdn_matches_interpret_and_slot_energy_sums_exactly():
    """Exact triangular solve `A_gdn = W L^{-1} diag(beta)` matches `interp.interpret` to < 1e-5."""
    lst = _make_heterogeneous_routed_listing(seed=4)
    x = torch.randint(0, 32, (4, 16))
    run = interp.interpret(lst, x, dtype=torch.float64)

    # Check layer 0 (bGDN)
    ly0 = lst.layers[0]
    r_in0 = run.resid["L0 attn"]
    un0 = lens.unroll_bgdn_layer(ly0, r_in0)
    o_norm_un = un0.o_raw * un0.inv_rms_o
    o_interp = run.layers[0]["o"]
    assert torch.allclose(o_norm_un, o_interp, atol=1e-5, rtol=1e-4)

    # Check per-QK-slot decomposition sums identically to o_raw!
    B, H, T, D = un0.u.shape
    scale = D ** -0.5
    recon = torch.zeros_like(un0.o_raw)  # [B, T, H, D]
    for c in range(D):
        # coef[b, h, t, r] = q_routed[t, c] * scale * gam[t, r] * k[r, c]
        coef = (un0.q_routed[:, :, :, c : c + 1] * scale) * un0.gam * un0.k[:, :, None, :, c]
        recon = recon + torch.matmul(coef, un0.u).transpose(1, 2)
    assert torch.allclose(recon, un0.o_raw, atol=1e-5, rtol=1e-4)

    # Check slot_to_ov_energy runs cleanly and has shape [H, D, D]
    en = lens.bgdn_slot_to_ov_energy(un0)
    assert en.shape == (ly0.heads, ly0.head_dim, ly0.head_dim)
    assert float(en.sum().item()) > 0.0


def test_fit_rs_lenses_rotation_invariance_and_exact_linear_transport():
    """R-lens & S-lens transform covariantly under orthogonal reframing `Q` and handle block-routing."""
    lst = _make_heterogeneous_routed_listing(seed=5)
    x = torch.randint(0, 32, (4, 10))
    rs_ref = lens.fit_rs_lenses(lst, x, dtype=torch.float64, skip_first=0)
    assert rs_ref.S_attn.shape == (4, lst.d, lst.d)
    assert rs_ref.R_mlp.shape == (4, lst.d, lst.d)
    assert rs_ref.mean_readout_rw is not None and abs(float(rs_ref.mean_readout_rw.sum()) - 1.0) < 1e-5

    # Orthogonal rotation invariance: K_rot = Q^T K Q and J_rot = Q^T J Q!
    rng = np.random.default_rng(19)
    Q, _ = np.linalg.qr(rng.standard_normal((lst.d, lst.d)))
    rot = asm.reframe(lst, Q)
    rs_rot = lens.fit_rs_lenses(rot, x, dtype=torch.float64, skip_first=0)
    for l in range(lst.n_layers):
        assert np.allclose(rs_rot.S_attn[l], Q.T @ rs_ref.S_attn[l] @ Q, atol=1e-4, rtol=1e-3)
        assert np.allclose(rs_rot.S_mlp[l], Q.T @ rs_ref.S_mlp[l] @ Q, atol=1e-4, rtol=1e-3)
        assert np.allclose(rs_rot.R_attn[l], Q.T @ rs_ref.R_attn[l] @ Q, atol=1e-4, rtol=1e-3)
        assert np.allclose(rs_rot.R_mlp[l], Q.T @ rs_ref.R_mlp[l] @ Q, atol=1e-4, rtol=1e-3)
        # Dual S/R-lens projections (`s_read`, `s_write`, `r_read`, `r_write`) MUST be strictly Q-invariant!
        w_r = lst.layers[l].mlp[0, 0]
        w_w = lst.layers[l].mlp[0, 2]
        w_r_rot = rot.layers[l].mlp[0, 0]
        w_w_rot = rot.layers[l].mlp[0, 2]
        assert np.allclose(rs_ref.s_read(l, "mlp", w_r, lst.embed), rs_rot.s_read(l, "mlp", w_r_rot, rot.embed), atol=1e-4, rtol=1e-3)
        assert np.allclose(rs_ref.s_write(l, "mlp", w_w, lst.embed), rs_rot.s_write(l, "mlp", w_w_rot, rot.embed), atol=1e-4, rtol=1e-3)
        assert np.allclose(rs_ref.r_read(l, "mlp", w_r, lst.reads), rs_rot.r_read(l, "mlp", w_r_rot, rot.reads), atol=1e-4, rtol=1e-3)
        assert np.allclose(rs_ref.r_write(l, "mlp", w_w, lst.reads), rs_rot.r_write(l, "mlp", w_w_rot, rot.reads), atol=1e-4, rtol=1e-3)


def test_trace_unit_edges_recovers_compiled_circuit_wiring():
    """Metric-weighted edges recover the actual OV -> MLP wiring in a compiled program."""
    lst = compile_program("""
        (hybrid (n 8) (tok 4) (out 2) (readout all) causal nope
          (if (= (shift 1 tok) 2) 1 0))
    """)
    x = torch.randint(0, 4, (8, 8))
    rs = lens.fit_rs_lenses(lst, x, dtype=torch.float64, skip_first=0)
    srcs = [(0, "ov", u, 1) for u in range(lst.layers[0].heads * lst.layers[0].head_dim) if lst.layers[0].ov.reshape(-1, 3, lst.d)[u, 2].any()]
    dsts = [(0, "mlp", m) for m in range(lst.mlp_dim) if lst.layers[0].mlp[m, 2].any()]
    if srcs and dsts:
        edges = lens.trace_unit_edges(lst, rs, srcs, dsts, min_abs_cos=0.1)
        assert len(edges) > 0


def test_trace_unit_edges_negative_mlp_pole_and_zero_sum_conv():
    """Gate 4 regressions: negative-pole MLP (`up = -gate`) and zero-sum differencing conv `[-1, +1]`."""
    lst = _make_heterogeneous_routed_listing(seed=11)
    d = lst.d
    # Plant a clean unit direction v in layer 0 OV 0.0 -> layer 0 MLP 0 with negative pole (up = -gate)!
    v = np.zeros(d, dtype=np.float32)
    v[0] = 1.0
    ly0 = lst.layers[0]
    ly0.ov[0, 0, 2] = v
    ly0.mlp[0, 0] = v       # gate = +v
    ly0.mlp[0, 1] = -v      # up = -v  -> negative pole active!
    # Also plant a zero-sum differencing bGDN conv filter `[-1, +1]` on layer 2 (bgdn) ov_v (head 0, ch 0) reading `v`
    ly2 = lst.layers[2]
    assert ly2.mixer == "bgdn"
    ly2.v_conv[0, 0] = np.array([0.0, 0.0, -1.0, 1.0], dtype=np.float32)
    ly2.ov[0, 0, 1] = v

    x = torch.randint(0, 32, (4, 10))
    rs = lens.fit_rs_lenses(lst, x, dtype=torch.float64, skip_first=0)

    # 1. Negative-pole MLP edge with dst_sign=-1 AND unsigned fallback must both recover strong edge!
    edges_neg = lens.trace_unit_edges(lst, rs, [(0, "ov", 0, 1)], [(0, "mlp", 0, -1)], min_abs_cos=0.1)
    assert len(edges_neg) == 1 and abs(edges_neg[0].score) > 0.1
    edges_uns = lens.trace_unit_edges(lst, rs, [(0, "ov", 0, 1)], [(0, "mlp", 0)], min_abs_cos=0.1)
    assert len(edges_uns) == 1 and abs(edges_uns[0].score) > 0.1

    # 2. Zero-sum differencing bGDN conv filter must NOT zero out the L0 OV -> L2 OV_v edge!
    edges_conv = lens.trace_unit_edges(lst, rs, [(0, "ov", 0, 1)], [(2, "ov_v", 0)], min_abs_cos=0.05)
    assert len(edges_conv) == 1 and abs(edges_conv[0].score) > 0.05


def test_btga_pair_credits_exact_variance_identity():
    """`btga_pair_credits` matches direct brute-force centered `(Q_i, K_j)` attention credit to < 1e-5."""
    lst = _make_heterogeneous_routed_listing(seed=17)
    x = torch.randint(0, 32, (4, 8))
    run = interp.interpret(lst, x, dtype=torch.float32)
    # Layer 1 is bTGA (H=1, D=16)
    ly = lst.layers[1]
    assert ly.mixer == "btga"
    q = run.layers[1]["q"]
    k = run.layers[1]["k"]
    A = run.layers[1]["A"]
    rms_c, signed_c = lens.btga_pair_credits(ly, q, k, A, causal=lst.causal)

    # Brute-force reference for (h=0, i=2, j=5): uniform-centered score contribution E_A[(raw - mean_unif_raw)^2]
    B, T, H, D = q.shape
    scale = D ** -0.5
    B_0 = float(ly.B[0, 2, 5])
    qi = q[:, :, 0, 2]           # [B, T]
    kj = k[:, :, 0, 5]           # [B, T]
    A0 = A[:, 0]                 # [B, T, T]
    k_unif = kj.cumsum(dim=1) / torch.arange(1, T + 1, dtype=torch.float32).view(1, T)
    diff = (B_0 * scale) * qi[:, :, None] * (kj[:, None, :] - k_unif[:, :, None])
    ref_rms = ((A0 * diff.square()).sum(dim=-1).mean()).sqrt().item()
    assert abs(float(rms_c[0, 2, 5].item()) - ref_rms) < 1e-5
    assert signed_c.shape == (H, D, D)


