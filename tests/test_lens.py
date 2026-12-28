"""Tests for `tga_algzoo/lens.py`: exact bGDN unrolling, RelP R/S-lens Jacobians, and unit edges."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from tga_algzoo.etaoin import asm, interp
from tga_algzoo.analysis import lens


def _make_heterogeneous_routed_listing(seed: int = 0) -> asm.Listing:
    """Build a synthetic 4-layer hybrid listing with `H_l * D_l != d`, mixed `(H_l, D_l)`,
    and banked depth-routed residuals (`routing_block_size = 2`)."""
    rng = np.random.default_rng(seed)
    d, V, M, K = 12, 32, 16, 4
    layers: list[asm.Layer] = []
    block_size = 2
    n_banks = 1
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

    # Orthogonal rotation invariance: raw Jacobians and covariances transform as Q^T M Q,
    # and given Q-transformed Hessians all four canonical readouts are strictly Q-invariant.
    rng = np.random.default_rng(19)
    Q, _ = np.linalg.qr(rng.standard_normal((lst.d, lst.d)))
    rot = asm.reframe(lst, Q)
    rs_rot = lens.fit_rs_lenses(rot, x, dtype=torch.float64, skip_first=0)
    assert rs_ref.HR_mlp_out is not None and rs_ref.HR_mlp_in is not None
    assert rs_ref.HS_mlp_out is not None and rs_ref.HS_mlp_in is not None

    def _rot_arr(a: np.ndarray | None) -> np.ndarray | None:
        if a is None:
            return None
        return np.einsum("ij,...jk,kl->...il", Q.T, a, Q)

    rs_q = lens.RSLenses(
        S_attn=_rot_arr(rs_ref.S_attn),  # type: ignore[arg-type]
        S_mlp=_rot_arr(rs_ref.S_mlp),  # type: ignore[arg-type]
        R_attn=_rot_arr(rs_ref.R_attn),  # type: ignore[arg-type]
        R_mlp=_rot_arr(rs_ref.R_mlp),  # type: ignore[arg-type]
        s2_attn=rs_rot.s2_attn,
        s2_mlp=rs_rot.s2_mlp,
        s2_out=rs_rot.s2_out,
        cov_attn=_rot_arr(rs_ref.cov_attn),
        cov_mlp=_rot_arr(rs_ref.cov_mlp),
        cov_out=_rot_arr(rs_ref.cov_out),
        S_out=_rot_arr(rs_ref.S_out),
        HR_attn_out=_rot_arr(rs_ref.HR_attn_out),
        HR_attn_in=_rot_arr(rs_ref.HR_attn_in),
        HR_mlp_out=_rot_arr(rs_ref.HR_mlp_out),
        HR_mlp_in=_rot_arr(rs_ref.HR_mlp_in),
        HS_attn_out=_rot_arr(rs_ref.HS_attn_out),
        HS_attn_in=_rot_arr(rs_ref.HS_attn_in),
        HS_mlp_out=_rot_arr(rs_ref.HS_mlp_out),
        HS_mlp_in=_rot_arr(rs_ref.HS_mlp_in),
        HS_out_out=_rot_arr(rs_ref.HS_out_out),
        HS_out_in=_rot_arr(rs_ref.HS_out_in),
        S_out_all=_rot_arr(rs_ref.S_out_all),
        R_in=_rot_arr(rs_ref.R_in),
        R_mid=_rot_arr(rs_ref.R_mid),
        HR_in_out=_rot_arr(rs_ref.HR_in_out),
        HR_in_in=_rot_arr(rs_ref.HR_in_in),
        HR_mid_out=_rot_arr(rs_ref.HR_mid_out),
        HR_mid_in=_rot_arr(rs_ref.HR_mid_in),
        HS_out_all_out=_rot_arr(rs_ref.HS_out_all_out),
        HS_out_all_in=_rot_arr(rs_ref.HS_out_all_in),
        is_bar=rs_ref.is_bar,
    )
    for l in range(lst.n_layers):
        assert np.allclose(rs_rot.S_attn[l], Q.T @ rs_ref.S_attn[l] @ Q, atol=1e-4, rtol=1e-3)
        assert np.allclose(rs_rot.S_mlp[l], Q.T @ rs_ref.S_mlp[l] @ Q, atol=1e-4, rtol=1e-3)
        assert np.allclose(rs_rot.R_attn[l], Q.T @ rs_ref.R_attn[l] @ Q, atol=1e-4, rtol=1e-3)
        assert np.allclose(rs_rot.R_mlp[l], Q.T @ rs_ref.R_mlp[l] @ Q, atol=1e-4, rtol=1e-3)
        # All four canonical Hessian-conditioned readouts (`s_read`, `s_write`, `r_read`, `r_write`)
        # MUST be strictly Q-invariant under joint frame rotation of weights, lenses, covs, and Hessians!
        for site, w_r, w_w, w_r_rot, w_w_rot in (
            ("mlp", lst.layers[l].mlp[0, 0], lst.layers[l].mlp[0, 2], rot.layers[l].mlp[0, 0], rot.layers[l].mlp[0, 2]),
            ("attn", lst.layers[l].q[0, 0], lst.layers[l].ov[0, 0, 2], rot.layers[l].q[0, 0], rot.layers[l].ov[0, 0, 2]),
        ):
            assert np.allclose(rs_ref.s_read(l, site, w_r, lst.embed), rs_q.s_read(l, site, w_r_rot, rot.embed), atol=1e-4, rtol=1e-3)
            assert np.allclose(rs_ref.s_write(l, site, w_w, lst.embed), rs_q.s_write(l, site, w_w_rot, rot.embed), atol=1e-4, rtol=1e-3)
            assert np.allclose(rs_ref.r_read(l, site, w_r, lst.reads), rs_q.r_read(l, site, w_r_rot, rot.reads), atol=1e-4, rtol=1e-3)
            assert np.allclose(rs_ref.r_write(l, site, w_w, lst.reads), rs_q.r_write(l, site, w_w_rot, rot.reads), atol=1e-4, rtol=1e-3)


def test_unit_graph_trace_listing_heterogeneous_block_routed_and_budgeted():
    """`unit_graph.trace_listing` traces real RelP edges across heterogeneous `(bgdn, btga)` + `block-routing`."""
    from tga_algzoo.analysis import unit_graph

    lst = _make_heterogeneous_routed_listing(seed=11)
    x = torch.randint(0, 32, (8, 10), generator=torch.Generator().manual_seed(0))

    g_full = unit_graph.trace_listing(lst, x, min_edge=0.02)
    sides = {e["side"] for e in g_full["edges"]}
    assert len(g_full["edges"]) > 0
    assert {"B", "route", "output", "v", "gate"} <= sides

    # Budgeted RelP trace focuses on top RelP units per role while still tracing real edges!
    budget = {"ov": 12, "mlp": 12, "q": 8, "k": 8, "alpha": 4, "beta": 4}
    g_bud = unit_graph.trace_listing(lst, x, min_edge=0.02, unit_budget=budget)
    assert len(g_bud["nodes"]) <= sum(budget.values())
    assert len(g_bud["edges"]) > 0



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


def test_block_routing_router_derivative_matches_finite_diff():
    """Verify `fit_rs_lenses` differentiates Block AttnRes routers (softmax + key norm) exactly."""
    lst = _make_heterogeneous_routed_listing(seed=7)
    # Zero out mixers/MLPs on layer 1 so layer 1's attn input depends ONLY on L0 writes + L1 attn_router!
    # Even simpler: keep layer 0 & layer 1 linear (no mixer/mlp nonlinearity) by zeroing mixers/MLPs
    # and placing nontrivial routing queries/biases, then test exact S_attn[1] and R_mlp[L-1] vs autograd!
    c = lst.copy()
    for ly in c.layers:
        ly.ov[:] = 0.0
        ly.mlp[:] = 0.0
    # Give layer 0 a tiny linear identity-like write? Even better: test full autograd on the router itself
    # via the exact residual at L0 mlp (when L0 attn is zero, bank=[tok], partial=0 -> router mixes [tok, 0])!
    # Put a constant linear write on L0 attn (ov gate=0 -> sig=0.5, uniform v, nonzero o) so partial != 0
    # and check R_mlp[L-1] (which is ∂top / ∂cell_last through readout_router!) against torch.autograd!
    c = lst.copy()
    x = torch.randint(0, c.vocab, (2, 6), generator=torch.Generator().manual_seed(9))
    rs = lens.fit_rs_lenses(c, x, dtype=torch.float64, skip_first=0, penultimate_r=False)

    # Compute exact autograd ∂top / ∂bank_last through readout_router on the primal banks!
    run = interp.interpret(c, x, dtype=torch.float64)
    # Reconstruct final bank sources cleanly from primal run
    d = c.d
    K_br = c.routing_block_size
    banks = [run.writes["token"].double()]
    for cell in range((c.n_layers + K_br - 1) // K_br):
        l0, l1 = cell * K_br, min(c.n_layers, (cell + 1) * K_br)
        part = torch.zeros_like(banks[0])
        for l_i in range(l0, l1):
            ly = c.layers[l_i]
            part = part + (run.layers[l_i]["ov"].double() @ torch.as_tensor(ly.ov[:, :, 2].reshape(-1, d), dtype=torch.float64))
            if c.mlp_dim > 0:
                part = part + (run.layers[l_i]["mlp"].double() @ torch.as_tensor(ly.mlp[:, 2], dtype=torch.float64))
        banks.append(part)

    # Differentiate readout_router(banks) w.r.t. banks[-1] (which equals R_mlp[L-1]!)
    b_last = banks[-1].detach().clone().requires_grad_(True)
    vals = torch.stack([*banks[:-1], b_last], dim=0)
    rq = torch.as_tensor(c.readout_router[0], dtype=torch.float64)
    rb = torch.as_tensor(c.readout_router[1], dtype=torch.float64)
    dots = (vals * rq).sum(dim=-1)
    inv_r = torch.rsqrt(vals.square().mean(dim=-1) + asm.EPS)
    w = (dots * inv_r + rb[:, None, None]).softmax(dim=0)
    top = (w.unsqueeze(-1) * vals).sum(dim=0)  # [B, T, d]

    pos_sl = slice(0, x.shape[1] - 1)
    J_auto = np.zeros((d, d), dtype=np.float64)
    for j in range(d):
        g = torch.autograd.grad(top[:, pos_sl, j].mean(), b_last, retain_graph=True)[0]
        J_auto[j] = g[:, pos_sl].sum(dim=(0, 1)).detach().numpy()

    assert np.allclose(rs.R_mlp[-1], J_auto, atol=1e-5, rtol=1e-4)
    # Also confirm it genuinely differs from the frozen-weight approximation (mean(w[-1]) * I)!
    frozen_approx = float(w[-1, :, pos_sl].mean().item()) * np.eye(d)
    assert float(np.linalg.norm(J_auto - frozen_approx)) > 1e-3


def test_polar_and_read_metric_properties():
    """Verify zero-tuning Hessian-floored `polar_matrix` and `read_metric_matrix` & Q-equivariance."""
    rng = np.random.default_rng(17)
    d, C = 10, 24
    K = rng.standard_normal((d, d))
    J = rng.standard_normal((d, d))
    W_E = rng.standard_normal((C, d))
    W_U = rng.standard_normal((C, d))
    A = rng.standard_normal((d, d))
    S_cov = A @ A.T + 0.1 * np.eye(d)
    B_out = rng.standard_normal((d, d))
    sigma_out = B_out @ B_out.T * 0.05
    B_in = rng.standard_normal((d, d))
    sigma_in = B_in @ B_in.T * 0.05

    gE = lens.embed_gram(W_E)
    P = lens.polar_matrix(K, gE, sigma_out)
    assert abs(float(np.mean(np.diag(P))) - 1.0) < 1e-10
    assert np.allclose(P, P.T, atol=1e-10)

    gram = lens.readout_gram(W_U)
    G = lens.read_metric_matrix(J, S_cov, gram, sigma_in)
    assert abs(float(np.mean(np.diag(G))) - 1.0) < 1e-10
    assert np.allclose(G, G.T, atol=1e-10)

    # Exact Q-rotation equivariance: P(Q K Q^T, Q gE Q^T, Q sigma_out Q^T) == Q P Q^T
    # and G(Q J Q^T, Q S Q^T, Q gram Q^T, Q sigma_in Q^T) == Q G Q^T.
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    assert np.allclose(
        lens.polar_matrix(Q @ K @ Q.T, Q @ gE @ Q.T, Q @ sigma_out @ Q.T),
        Q @ P @ Q.T,
        atol=1e-8,
    )
    assert np.allclose(
        lens.read_metric_matrix(Q @ J @ Q.T, Q @ S_cov @ Q.T, Q @ gram @ Q.T, Q @ sigma_in @ Q.T),
        Q @ G @ Q.T,
        atol=1e-8,
    )


def _relp_autograd_reference_lenses(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    skip_first: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact PyTorch autograd reference directly using `relp.py`'s primitives (`_relp_norm`,
    `_exact_norm`, `_relp_silu`, `_relp_half`, `_relp_route_bank`, `gdn_recurrence`, `F.rms_norm`)."""
    from tga_algzoo.analysis import relp
    from sprout.gdn_ops import causal_depthwise_conv, gdn_decay, gdn_recurrence

    B, T = x.shape
    L, d, M = lst.n_layers, lst.d, lst.mlp_dim
    use_br = lst.routing_block_size > 0
    K_br = lst.routing_block_size
    T_ = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64)

    drop_last = lst.causal and (lst.readout != "last") and (T > 1)
    t_hi = (T - 1) if drop_last else T
    t_lo = min(skip_first, max(0, t_hi - 1))
    pos_sl = slice(t_lo, t_hi)
    n_tot = float(B * (t_hi - t_lo))

    def _run_graph(
        d_in: torch.Tensor,
        d_attn_writes: list[torch.Tensor],
        d_mlp_writes: list[torch.Tensor],
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        if lst.vocab is not None:
            r = T_(lst.embed)[x]
        else:
            r = x.to(torch.float64).unsqueeze(-1) * T_(lst.embed[0])
            if lst.val_bias is not None:
                r = r + T_(lst.val_bias)
        if lst.pos_embed:
            r = r + T_(lst.pos)[:T].unsqueeze(0)
        r = r + d_in

        bank_sources: list[torch.Tensor] = [r] if use_br else []
        cell_partial: torch.Tensor | None = None
        attn_ins: list[torch.Tensor] = []
        mlp_ins: list[torch.Tensor] = []

        for l, ly in enumerate(lst.layers):
            H, D = ly.heads, ly.head_dim
            HD = H * D
            opens = use_br and (l % K_br == 0)
            if use_br:
                attn_srcs = bank_sources if opens else [*bank_sources, cell_partial]
                if ly.attn_router is not None:
                    r = relp._relp_route_bank(attn_srcs, T_(ly.attn_router[0]), T_(ly.attn_router[1]))
                else:
                    r = sum(attn_srcs[1:], attn_srcs[0])
            attn_ins.append(r)

            if not ly.ov[:, :, 2].any():
                aw = torch.zeros_like(r)
            else:
                nr = relp._relp_norm(r)
                if ly.mixer == "btga":
                    q_pre = nr @ T_(ly.q.reshape(HD, d)).T
                    k_pre = nr @ T_(ly.k.reshape(HD, d)).T
                    g_pre = relp._exact_norm(r) @ T_(ly.ov[:, :, 0].reshape(HD, d)).T
                    v_lin = nr @ T_(ly.ov[:, :, 1].reshape(HD, d)).T
                    qs = relp._relp_silu(q_pre).reshape(B, T, H, D)
                    ks = relp._relp_silu(k_pre).reshape(B, T, H, D)
                    q = qs * torch.rsqrt(qs.pow(2).mean(-1, keepdim=True) + asm.EPS) * T_(ly.gamma)
                    k = ks * torch.rsqrt(ks.pow(2).mean(-1, keepdim=True) + asm.EPS)
                    qr = torch.matmul(q.transpose(1, 2), T_(ly.B))
                    sc = torch.matmul(qr, k.permute(0, 2, 3, 1)) * (D ** -0.5)
                    if lst.causal:
                        cm = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
                        sc = sc.masked_fill(cm, float("-inf"))
                    A = sc.softmax(-1)
                    o = torch.matmul(A, v_lin.reshape(B, T, H, D).transpose(1, 2)).transpose(1, 2).reshape(B, T, HD)
                    act_ov = o * torch.sigmoid(g_pre)
                    aw = act_ov @ T_(ly.ov[:, :, 2].reshape(HD, d))
                else:
                    W_qkv = torch.cat([
                        T_(ly.q.reshape(HD, d)),
                        T_(ly.k.reshape(HD, d)),
                        T_(ly.ov[:, :, 1].reshape(HD, d)),
                    ], dim=0)
                    qkv_conv = torch.cat([
                        T_(ly.q_conv.reshape(HD, -1)),
                        T_(ly.k_conv.reshape(HD, -1)),
                        T_(ly.v_conv.reshape(HD, -1)),
                    ], dim=0)
                    qkv_pre = causal_depthwise_conv(nr @ W_qkv.T, qkv_conv)
                    q_act, k_act, v_act = relp._relp_silu(qkv_pre).split(HD, dim=-1)
                    q_act = q_act.reshape(B, T, H, D)
                    k_act = k_act.reshape(B, T, H, D)
                    v_act = v_act.reshape(B, T, H, D)
                    q_u = q_act * torch.rsqrt(q_act.square().sum(-1, keepdim=True) + asm.EPS)
                    k_u = k_act * torch.rsqrt(k_act.square().sum(-1, keepdim=True) + asm.EPS)
                    nr_s = relp._exact_norm(r)
                    raw_a = nr_s @ T_(ly.a_read).T
                    raw_b = nr_s @ T_(ly.b_read).T
                    decay = gdn_decay(raw_a, T_(ly.A_log), T_(ly.dt_bias))
                    alpha = decay.exp()
                    beta = 2.0 * torch.sigmoid(raw_b)
                    q_h = torch.matmul(q_u.transpose(1, 2), T_(ly.B)) * (D ** -0.5)
                    out_raw, _ = gdn_recurrence(
                        q_h, k_u.transpose(1, 2), v_act.transpose(1, 2),
                        alpha.transpose(1, 2), beta.transpose(1, 2),
                        decay_h=decay.transpose(1, 2), b_logits=raw_b,
                    )
                    o = F.rms_norm(out_raw, (D,), None, asm.EPS).reshape(B, T, HD)
                    g_pre = nr_s @ T_(ly.ov[:, :, 0].reshape(HD, d)).T
                    act_ov = o * torch.sigmoid(g_pre)
                    aw = act_ov @ T_(ly.ov[:, :, 2].reshape(HD, d))

            aw = aw + d_attn_writes[l]
            r = r + aw
            if use_br:
                cell_partial = aw if opens else (cell_partial + aw)
                mlp_srcs = [*bank_sources, cell_partial]
                if ly.mlp_router is not None:
                    r = relp._relp_route_bank(mlp_srcs, T_(ly.mlp_router[0]), T_(ly.mlp_router[1]))
                else:
                    r = sum(mlp_srcs[1:], mlp_srcs[0])
            mlp_ins.append(r)

            if M > 0 and ly.mlp[:, 2].any():
                nrm = relp._relp_norm(r)
                gm = nrm @ T_(ly.mlp[:, 0]).T
                um = nrm @ T_(ly.mlp[:, 1]).T
                act_m = relp._relp_half(relp._relp_silu(gm), um)
                mw = act_m @ T_(ly.mlp[:, 2])
            else:
                mw = torch.zeros_like(r)
            mw = mw + d_mlp_writes[l]
            r = r + mw
            if use_br:
                cell_partial = cell_partial + mw
                if (l + 1) % K_br == 0 or l == L - 1:
                    bank_sources.append(cell_partial)
                    cell_partial = None

        if use_br:
            if lst.readout_router is not None:
                r_out = relp._relp_route_bank(bank_sources, T_(lst.readout_router[0]), T_(lst.readout_router[1]))
            else:
                r_out = sum(bank_sources[1:], bank_sources[0])
        else:
            r_out = r
        return attn_ins, mlp_ins, r_out

    d_in = torch.zeros((B, T, d), dtype=torch.float64, requires_grad=True)
    d_aw = [torch.zeros((B, T, d), dtype=torch.float64, requires_grad=True) for _ in range(L)]
    d_mw = [torch.zeros((B, T, d), dtype=torch.float64, requires_grad=True) for _ in range(L)]
    attn_ins, mlp_ins, r_out = _run_graph(d_in, d_aw, d_mw)

    S_a = np.zeros((L, d, d), dtype=np.float64)
    S_m = np.zeros((L, d, d), dtype=np.float64)
    R_a = np.zeros((L, d, d), dtype=np.float64)
    R_m = np.zeros((L, d, d), dtype=np.float64)

    for l in range(L):
        for j in range(d):
            ga = torch.autograd.grad(attn_ins[l][:, pos_sl, j].sum(), d_in, retain_graph=True)[0]
            S_a[l, j] = (ga[:, pos_sl].sum(dim=(0, 1)) / n_tot).detach().numpy()
            gm = torch.autograd.grad(mlp_ins[l][:, pos_sl, j].sum(), d_in, retain_graph=True)[0]
            S_m[l, j] = (gm[:, pos_sl].sum(dim=(0, 1)) / n_tot).detach().numpy()

    for j in range(d):
        grads = torch.autograd.grad(r_out[:, pos_sl, j].sum(), [*d_aw, *d_mw], retain_graph=True)
        for l in range(L):
            R_a[l, j] = (grads[l][:, pos_sl].sum(dim=(0, 1)) / n_tot).detach().numpy()
            R_m[l, j] = (grads[L + l][:, pos_sl].sum(dim=(0, 1)) / n_tot).detach().numpy()

    return S_a, S_m, R_a, R_m


def test_fit_rs_lenses_exact_relp_autograd_parity():
    """`lens.fit_rs_lenses` analytical JVP/VJP matches PyTorch autograd through `relp.py`'s exact
    rules to machine precision (`< 1e-10`) across `hybrid`+BlockAttnRes, pure `btga`, pure `bgdn`,
    ballast OV channels (`W_o == 0`), dead heads, and `skip_first > 0`."""
    # 1. Heterogeneous hybrid with Block AttnRes, a dead bGDN head, and a denominator-ballast OV channel
    lst_h = _make_heterogeneous_routed_listing(seed=23)
    lst_h.layers[0].ov[0, 1, 2] = 0.0  # W_o == 0 ballast channel (v/v_conv still live in output_norm!)
    lst_h.layers[2].ov[1, :, 2] = 0.0  # dead head on layer 2
    x_h = torch.randint(0, lst_h.vocab, (2, 7), generator=torch.Generator().manual_seed(3))
    for sf in (0, 1):
        rs = lens.fit_rs_lenses(lst_h, x_h, dtype=torch.float64, skip_first=sf, penultimate_r=False)
        Sa, Sm, Ra, Rm = _relp_autograd_reference_lenses(lst_h, x_h, skip_first=sf)
        assert np.allclose(rs.S_attn, Sa, atol=1e-10, rtol=1e-9), f"hybrid S_attn max diff {np.max(np.abs(rs.S_attn - Sa))}"
        assert np.allclose(rs.S_mlp, Sm, atol=1e-10, rtol=1e-9), f"hybrid S_mlp max diff {np.max(np.abs(rs.S_mlp - Sm))}"
        assert np.allclose(rs.R_attn, Ra, atol=1e-10, rtol=1e-9), f"hybrid R_attn max diff {np.max(np.abs(rs.R_attn - Ra))}"
        assert np.allclose(rs.R_mlp, Rm, atol=1e-10, rtol=1e-9), f"hybrid R_mlp max diff {np.max(np.abs(rs.R_mlp - Rm))}"

    # 2. Pure non-causal bTGA (routing_block_size = 0) + pure causal bGDN (routing_block_size = 0)
    from tga_algzoo.models import ModelConfig, build_model

    for arch, causal, pos_embed in (("btga", False, True), ("bgdn", True, False)):
        cfg = ModelConfig(
            task="hist" if arch == "btga" else "induction",
            seq_len=6, arch=arch, d_model=8, n_layers=2, n_heads=2, mlp_dim=12,
            causal=causal, pos_embed=pos_embed, input_range=6, readout="all",
        )
        m = build_model(cfg, seed=11)
        lst = asm.disassemble(m, np.eye(cfg.d_model, dtype=np.float32))
        lst.routing_block_size = 0
        lst.readout_router = None
        for ly in lst.layers:
            ly.attn_router = None
            ly.mlp_router = None
        if arch == "bgdn":
            lst.layers[0].ov[0, 0, 2] = 0.0  # ballast channel
        x = torch.randint(0, 6, (2, 6), generator=torch.Generator().manual_seed(5))
        rs = lens.fit_rs_lenses(lst, x, dtype=torch.float64, skip_first=0, penultimate_r=False)
        Sa, Sm, Ra, Rm = _relp_autograd_reference_lenses(lst, x, skip_first=0)
        assert np.allclose(rs.S_attn, Sa, atol=1e-10, rtol=1e-9), f"{arch} S_attn max diff {np.max(np.abs(rs.S_attn - Sa))}"
        assert np.allclose(rs.S_mlp, Sm, atol=1e-10, rtol=1e-9), f"{arch} S_mlp max diff {np.max(np.abs(rs.S_mlp - Sm))}"
        assert np.allclose(rs.R_attn, Ra, atol=1e-10, rtol=1e-9), f"{arch} R_attn max diff {np.max(np.abs(rs.R_attn - Ra))}"
        assert np.allclose(rs.R_mlp, Rm, atol=1e-10, rtol=1e-9), f"{arch} R_mlp max diff {np.max(np.abs(rs.R_mlp - Rm))}"


def test_read_metric_matrix_uses_spd_metric_from_cov():
    """`lens.read_metric_matrix` converts raw covariance via `rslens.metric.from_cov` (Sigma^{1/2})."""
    from rslens import metric as rslens_metric

    rng = np.random.default_rng(42)
    d, V = 8, 20
    J = rng.standard_normal((d, d))
    W_U = rng.standard_normal((V, d))
    # Strongly anisotropic covariance so Sigma^{1/4} vs Sigma^{1/2} differs starkly
    U, _ = np.linalg.qr(rng.standard_normal((d, d)))
    eigs = np.geomspace(1e-2, 1e2, d)
    S_cov = (U * eigs) @ U.T
    B_in = rng.standard_normal((d, d))
    sigma_in = B_in @ B_in.T * 0.05

    gram = lens.readout_gram(W_U)
    G = lens.read_metric_matrix(J, S_cov, gram, sigma_in)

    S_spd, _, _ = rslens_metric.from_cov(torch.from_numpy(S_cov))
    G_core = rslens_metric.read_metric_matrix(
        torch.from_numpy(J), S_spd, torch.from_numpy(gram), torch.from_numpy(sigma_in)
    ).numpy()
    G_core_norm = G_core / np.mean(np.diag(G_core))
    assert np.allclose(G, G_core_norm, atol=1e-10, rtol=1e-10)

    # Confirm raw-cov bug (passing Sigma directly instead of Sigma^{1/2}) differs substantially
    G_wrong = rslens_metric.read_metric_matrix(
        torch.from_numpy(J), torch.from_numpy(S_cov), torch.from_numpy(gram), torch.from_numpy(sigma_in)
    ).numpy()
    G_wrong_norm = G_wrong / np.mean(np.diag(G_wrong))
    assert float(np.linalg.norm(G - G_wrong_norm)) > 0.2


def test_rs_lenses_site_pairing_matches_core_public_api_and_bounded_cache():
    """`RSLenses` aligns strictly with `rslens.metric.RSLenses`, exposes the 5 public methods,
    and bounds its internal weight caches."""
    from tga_algzoo.models import ModelConfig, build_model

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        af = a.reshape(-1).astype(np.float64)
        bf = b.reshape(-1).astype(np.float64)
        na, nb = float(np.linalg.norm(af)), float(np.linalg.norm(bf))
        if na < 1e-12 and nb < 1e-12:
            return 1.0
        return float(np.dot(af, bf) / max(na * nb, 1e-30))

    # Test both BAR (`hybrid` routed) and non-BAR (`bgdn` plain) models
    lst_bar = _make_heterogeneous_routed_listing(seed=31)
    x_bar = torch.randint(0, lst_bar.vocab, (4, 8), generator=torch.Generator().manual_seed(1))

    cfg_nb = ModelConfig(
        task="induction", seq_len=8, arch="bgdn", d_model=8, n_layers=3, n_heads=2,
        mlp_dim=12, causal=True, pos_embed=False, input_range=8, readout="all",
    )
    lst_nb = asm.disassemble(build_model(cfg_nb, seed=7), np.eye(cfg_nb.d_model, dtype=np.float32))
    lst_nb.routing_block_size = 0
    lst_nb.readout_router = None
    for ly in lst_nb.layers:
        ly.attn_router = None
        ly.mlp_router = None
    x_nb = torch.randint(0, 8, (4, 8), generator=torch.Generator().manual_seed(2))

    rng = np.random.default_rng(73)
    for label, lst, x in (("bar", lst_bar, x_bar), ("non_bar", lst_nb, x_nb)):
        rs = lens.fit_rs_lenses(lst, x, dtype=torch.float64, skip_first=0, penultimate_r=False)
        assert rs._core is not None
        W_E = torch.from_numpy(lst.embed.astype(np.float64))
        W_U = torch.from_numpy(lst.reads.astype(np.float64))
        v = rng.standard_normal(lst.d)
        V2 = rng.standard_normal((3, lst.d))
        vt = torch.from_numpy(v)

        for l in range(lst.n_layers):
            for site in ("attn", "mlp"):
                assert _cos(rs.s_read(l, site, v, W_E), rs._core.s_read(l, site, vt, W_E).numpy()) > 0.9999, (label, l, site, "s_read")
                assert _cos(rs.s_write(l, site, v, W_E), rs._core.s_write(l, site, vt, W_E).numpy()) > 0.9999, (label, l, site, "s_write")
                assert _cos(rs.r_read(l, site, v, W_U), rs._core.r_read(l, site, vt, W_U).numpy()) > 0.9999, (label, l, site, "r_read")
                assert _cos(rs.r_write(l, site, v, W_U), rs._core.r_write(l, site, vt, W_U).numpy()) > 0.9999, (label, l, site, "r_write")
            for sub in ("attn", "mlp"):
                assert _cos(rs.s_read_router(l, sub, v, W_E), rs._core.s_read_router(l, sub, vt, W_E).numpy()) > 0.9999
                assert _cos(rs.r_read_router(l, sub, v, W_U), rs._core.r_read_router(l, sub, vt, W_U).numpy()) > 0.9999
        assert _cos(rs.s_read_router(None, "readout", v, W_E), rs._core.s_read_router(None, "readout", vt, W_E).numpy()) > 0.9999
        assert _cos(rs.r_read_router(None, "readout", v, W_U), rs._core.r_read_router(None, "readout", vt, W_U).numpy()) > 0.9999

        # Verify all 5 public API methods on RSLenses
        for l in range(lst.n_layers):
            for site in ("in", "attn", "mid", "mlp", "out"):
                Rc = rs.r_conditioned(l, site, W_U)
                assert Rc.shape == (lst.d, lst.d) and Rc.dtype == np.float64
                rv1 = rs.r_write_dvec(l, site, v, W_U)
                rv2 = rs.r_write_dvec(l, site, V2, W_U)
                assert rv1.shape == (lst.d,) and rv2.shape == (3, lst.d)
                assert np.allclose(rv1, Rc @ v, atol=1e-12)
                assert np.allclose(rv2, V2 @ Rc.T, atol=1e-12)
            assert np.allclose(rs.s_write_basis(l, "attn"), rs.S_mlp[l])
            assert np.allclose(rs.s_write_basis(l, "mlp"), rs.S_out_all[l])
            assert np.allclose(rs.s_write_basis(l, "out"), rs.S_out_all[l])
            assert np.allclose(rs.s_write_basis(l, "in"), rs.S_attn[l])
            for site in ("attn", "mlp", "out", "in"):
                sv1 = rs.s_write_dvec(l, site, v, W_E)
                sv2 = rs.s_write_dvec(l, site, V2, W_E)
                assert sv1.shape == (lst.d,) and sv2.shape == (3, lst.d)
                assert np.allclose(rs.s_write(l, site, v, lst.embed), (lst.embed.astype(np.float64) @ sv1).astype(np.float32), atol=1e-5)

        gram_u = rs.readout_gram_for(W_U)
        assert gram_u.shape == (lst.d, lst.d) and gram_u.dtype == np.float64
        assert np.allclose(gram_u, lens.readout_gram(W_U), atol=1e-12)

    # Verify weight caches stay strictly bounded when called with many distinct W_U/W_E tensors
    rs = lens.fit_rs_lenses(lst_bar, x_bar, dtype=torch.float64, skip_first=0)
    v = rng.standard_normal(lst_bar.d)
    for idx in range(16):
        W_tmp = torch.randn((lst_bar.vocab, lst_bar.d), dtype=torch.float32)
        rs.r_read(0, "mlp", v, W_tmp)
        rs.s_write(0, "mlp", v, W_tmp)
    assert len(rs._gram_cache) <= lens._W_CACHE_MAX
    assert len(rs._embed_gram_cache) <= lens._W_CACHE_MAX
    assert len(rs._read_metric_cache) <= lens._W_CACHE_MAX
    assert len(rs._polar_cache) <= lens._W_CACHE_MAX


def test_fit_rs_lenses_bidirectional_and_readout_last_populate_hessians():
    """Bidirectional and `readout == 'last'` models accumulate full non-zero Hessians and match autograd."""
    from tga_algzoo.models import ModelConfig, build_model

    for arch, causal, readout in (("btga", False, "all"), ("btga", True, "last"), ("bgdn", True, "last")):
        cfg = ModelConfig(
            task="hist" if readout == "all" else "longest_cycle",
            seq_len=5, arch=arch, d_model=8, n_layers=2, n_heads=2, mlp_dim=12,
            causal=causal, pos_embed=(arch == "btga"), input_range=5, readout=readout,
        )
        m = build_model(cfg, seed=13)
        lst = asm.disassemble(m, np.eye(cfg.d_model, dtype=np.float32))
        x = torch.randint(0, 5, (4, 5), generator=torch.Generator().manual_seed(4))
        rs = lens.fit_rs_lenses(lst, x, dtype=torch.float64, skip_first=0, penultimate_r=False)
        assert rs.HR_mid_out is not None and float(np.linalg.norm(rs.HR_mid_out)) > 0.0
        assert rs.HR_mid_in is not None and float(np.linalg.norm(rs.HR_mid_in)) > 0.0
        assert rs.HS_mlp_out is not None and float(np.linalg.norm(rs.HS_mlp_out)) > 0.0
        assert rs.HS_out_all_out is not None and float(np.linalg.norm(rs.HS_out_all_out)) > 0.0
        Sa, Sm, Ra, Rm = _relp_autograd_reference_lenses(lst, x, skip_first=0)
        assert np.allclose(rs.S_attn, Sa, atol=1e-10, rtol=1e-9)
        assert np.allclose(rs.S_mlp, Sm, atol=1e-10, rtol=1e-9)
        assert np.allclose(rs.R_attn, Ra, atol=1e-10, rtol=1e-9)
        assert np.allclose(rs.R_mlp, Rm, atol=1e-10, rtol=1e-9)


def test_btga_pair_credits_single_query_last_readout():
    """`btga_pair_credits` handles `q.shape[1] == 1 < k.shape[1]` (e.g. `readout == 'last'`)."""
    lst = _make_heterogeneous_routed_listing(seed=19)
    x = torch.randint(0, 32, (4, 8), generator=torch.Generator().manual_seed(6))
    run = interp.interpret(lst, x, dtype=torch.float64)
    ly = lst.layers[1]
    assert ly.mixer == "btga"
    q_last = run.layers[1]["q"][:, -1:]         # [B, 1, H, D]
    k_all = run.layers[1]["k"]                  # [B, T, H, D]
    A_last = run.layers[1]["A"][:, :, -1:, :]   # [B, H, 1, T]

    rms_c, signed_c = lens.btga_pair_credits(ly, q_last, k_all, A_last, causal=True)
    D = k_all.shape[-1]
    scale = D ** -0.5
    B_0 = float(ly.B[0, 2, 5])
    qi = q_last[:, 0, 0, 2]           # [B]
    kj = k_all[:, :, 0, 5]            # [B, T]
    A0 = A_last[:, 0, 0, :]           # [B, T]
    k_unif = kj.mean(dim=1, keepdim=True)
    diff = (B_0 * scale) * qi[:, None] * (kj - k_unif)
    ref_rms = ((A0 * diff.square()).sum(dim=-1).mean()).sqrt().item()
    ref_signed = ((A0 * diff).sum(dim=-1).mean()).item()
    assert abs(float(rms_c[0, 2, 5].item()) - ref_rms) < 1e-6
    assert abs(float(signed_c[0, 2, 5].item()) - ref_signed) < 1e-6


def test_listing_to_spec_slim_prep_and_continuous_dead_l0_dtype():
    """`listing_to_spec` reuses `slim_prep` `W_*_sub` zero-copy and preserves float64 on continuous dead-L0 listings."""
    from tga_algzoo.models import ModelConfig, build_model

    # 1. Slim prepared listing (`logits_only=True`) reuses `W_*_sub` zero-copy on bTGA
    cfg_b = ModelConfig(
        task="hist", seq_len=5, arch="btga", d_model=8, n_layers=1, n_heads=2, mlp_dim=8, input_range=5
    )
    lst_b = asm.disassemble(build_model(cfg_b, seed=3), np.eye(cfg_b.d_model, dtype=np.float32))
    slim_prep = interp.prepare_listing(lst_b, device="cpu", dtype=torch.float32, logits_only=True)
    spec_b = lens.listing_to_spec(lst_b, prepared=slim_prep, device="cpu", dtype=torch.float32)
    assert spec_b.blocks[0].mixer is not None
    assert slim_prep.layers[0].W_q_sub is not None
    assert spec_b.blocks[0].mixer.wq.data_ptr() == slim_prep.layers[0].W_q_sub.data_ptr()

    # 2. Continuous listing with completely dead L0 still preserves float64 in `fit_rs_lenses`
    cfg_c = ModelConfig(
        task="2nd_argmax", seq_len=5, arch="btga", d_model=8, n_layers=2, n_heads=2, mlp_dim=8
    )
    lst_c = asm.disassemble(build_model(cfg_c, seed=4), np.eye(cfg_c.d_model, dtype=np.float32))
    lst_c.layers[0].ov[:] = 0.0
    lst_c.layers[0].mlp[:] = 0.0
    x_c = torch.randn((4, 5), generator=torch.Generator().manual_seed(8))
    rs_c = lens.fit_rs_lenses(lst_c, x_c, dtype=torch.float64, skip_first=0)
    assert rs_c._core is not None and rs_c._core.S_mid.dtype == torch.float64


def test_rs_lenses_weakref_cache_no_stale_collisions_on_reused_pointers():
    """Temporary `torch.Tensor` / `np.ndarray` allocations with reused `id()`/`data_ptr()` and
    in-place mutations never return stale cached Grams, polars, or read metrics, while live
    `torch.Tensor` caches stay bounded by `_W_CACHE_MAX`."""
    import gc

    lst = _make_heterogeneous_routed_listing(seed=37)
    x = torch.randint(0, lst.vocab, (4, 8), generator=torch.Generator().manual_seed(11))
    rs = lens.fit_rs_lenses(lst, x, dtype=torch.float64, skip_first=0, penultimate_r=False)
    rs_ref = lens.fit_rs_lenses(lst, x, dtype=torch.float64, skip_first=0, penultimate_r=False)

    rng = np.random.default_rng(101)
    v = rng.standard_normal(lst.d)
    V, d = lst.vocab, lst.d

    # 1. Repeated temporary torch.Tensor allocations triggering GC & id/data_ptr reuse
    #    Keep `rs`'s caches intact across all iterations so any missing weakref eviction would collide.
    seen_ptrs: set[int] = set()
    ptr_reused = False
    for idx in range(40):
        gen = torch.Generator().manual_seed(1000 + idx)
        # Distinct strongly anisotropic scales so stale Gram/polar/read-metric would differ dramatically
        scales = torch.linspace(0.2 + idx * 0.1, 3.0 + (idx % 5), d, dtype=torch.float32)
        W_tmp = torch.randn((V, d), generator=gen, dtype=torch.float32) * scales
        ptr = int(W_tmp.data_ptr())
        if ptr in seen_ptrs:
            ptr_reused = True
        seen_ptrs.add(ptr)

        got_gram = rs.readout_gram_for(W_tmp)
        ref_gram = lens.readout_gram(W_tmp)
        assert np.allclose(got_gram, ref_gram, atol=1e-12, rtol=1e-12)

        _, got_eg = rs._embed_gram_for(W_tmp)
        ref_eg = lens.embed_gram(W_tmp)
        assert np.allclose(got_eg, ref_eg, atol=1e-12, rtol=1e-12)

        got_rr = rs.r_read(0, "mlp", v, W_tmp)
        got_sw = rs.s_write(0, "mlp", v, W_tmp)
        got_rt = rs.r_read_router(None, "readout", v, W_tmp)

        # Verify against a cache-cleared reference instance on the exact same tensor
        rs_ref.clear_caches()
        assert np.allclose(got_rr, rs_ref.r_read(0, "mlp", v, W_tmp), atol=1e-6, rtol=1e-5)
        assert np.allclose(got_sw, rs_ref.s_write(0, "mlp", v, W_tmp), atol=1e-6, rtol=1e-5)
        assert np.allclose(got_rt, rs_ref.r_read_router(None, "readout", v, W_tmp), atol=1e-6, rtol=1e-5)

        del W_tmp
        if idx % 4 == 0:
            gc.collect()
    assert ptr_reused or len(rs._gram_cache) == 0

    # After temporaries are collected, weakref eviction leaves all 4 caches empty
    gc.collect()
    assert len(rs._gram_cache) == 0
    assert len(rs._embed_gram_cache) == 0
    assert len(rs._read_metric_cache) == 0
    assert len(rs._polar_cache) == 0

    # 2. Repeated temporary AND in-place mutated np.ndarray matrices (uncached; never stale)
    W_np = rng.standard_normal((V, d)).astype(np.float32)
    for idx in range(20):
        # Alternate between fresh temporary arrays and in-place mutation of W_np
        if idx % 2 == 0:
            W_cur = (rng.standard_normal((V, d)) * (idx + 1)).astype(np.float32)
        else:
            W_np[:] = (rng.standard_normal((V, d)) * (idx + 1)).astype(np.float32)
            W_cur = W_np

        assert np.allclose(rs.readout_gram_for(W_cur), lens.readout_gram(W_cur), atol=1e-12, rtol=1e-12)
        got_rr = rs.r_read(0, "mlp", v, W_cur)
        got_sw = rs.s_write(0, "mlp", v, W_cur)
        got_rt = rs.r_read_router(None, "readout", v, W_cur)

        # Cross-check against a fresh torch copy (different object, identical values)
        W_ref = torch.from_numpy(W_cur.copy())
        assert np.allclose(got_rr, rs.r_read(0, "mlp", v, W_ref), atol=1e-5, rtol=1e-4)
        assert np.allclose(got_sw, rs.s_write(0, "mlp", v, W_ref), atol=1e-5, rtol=1e-4)
        assert np.allclose(got_rt, rs.r_read_router(None, "readout", v, W_ref), atol=1e-5, rtol=1e-4)
        del W_ref

    gc.collect()
    assert len(rs._gram_cache) == 0
    assert len(rs._embed_gram_cache) == 0
    assert len(rs._read_metric_cache) == 0
    assert len(rs._polar_cache) == 0

    # 3. Live torch.Tensor LRU cap stays <= _W_CACHE_MAX and in-place mutation invalidates via _version
    live_ws = [
        torch.randn((V, d), generator=torch.Generator().manual_seed(500 + i), dtype=torch.float32)
        for i in range(lens._W_CACHE_MAX + 6)
    ]
    for W_t in live_ws:
        rs.r_read(0, "mlp", v, W_t)
        rs.s_write(0, "mlp", v, W_t)
    assert len(rs._gram_cache) == lens._W_CACHE_MAX
    assert len(rs._embed_gram_cache) == lens._W_CACHE_MAX
    assert len(rs._read_metric_cache) == lens._W_CACHE_MAX
    assert len(rs._polar_cache) == lens._W_CACHE_MAX

    W_mut = live_ws[-1]
    rr_before = rs.r_read(0, "mlp", v, W_mut)
    W_mut.copy_(torch.randn((V, d), generator=torch.Generator().manual_seed(999), dtype=torch.float32) * 5.0)
    rr_after = rs.r_read(0, "mlp", v, W_mut)
    assert np.allclose(rs.readout_gram_for(W_mut), lens.readout_gram(W_mut), atol=1e-12, rtol=1e-12)
    assert not np.allclose(rr_before, rr_after)






