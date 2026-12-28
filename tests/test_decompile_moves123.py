"""Unit tests for Stage 2A Moves 1a, 2a, and 3 in the mechanistic decompiler."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from tga_algzoo import shrdlu
from tga_algzoo.decompile import DecompileConfig, DecompileResult, decompile
from tga_algzoo.decompile.ledger import composite as decompile_composite
from tga_algzoo.decompile.ledger.bgdn import _try_lift_bgdn_layer_joint
from tga_algzoo.decompile.ledger.types import (
    LedgerStream,
    _SubspacePatcher,
    _curved_basis_1d,
    _expr_may_be_none,
    _fit_rank1_curved_proj,
    _select_1d_bridge_on_train,
)
from tga_algzoo.etaoin import asm, interp
from tga_algzoo.models import tasks


def _make_tiny_listing(
    *,
    arch_name: str = "btga",
    d: int = 8,
    n_layers: int = 2,
    n: int = 4,
    vocab: int | None = 4,
    out: int = 4,
    readout: str = "all",
    causal: bool = False,
    pos_embed: bool = True,
    routing_block_size: int = 0,
    seed: int = 0,
) -> asm.Listing:
    rng = np.random.default_rng(seed)
    H, D, M = 2, d // 2, d * 2
    scale = 0.25
    embed = (
        rng.normal(0.0, 0.5, size=(vocab, d)).astype(np.float32)
        if vocab is not None
        else rng.normal(0.0, 0.5, size=(1, d)).astype(np.float32)
    )
    val_bias = (
        rng.normal(0.0, 0.1, size=(d,)).astype(np.float32)
        if (vocab is None and not pos_embed)
        else None
    )
    pos = rng.normal(0.0, 0.5, size=(n, d)).astype(np.float32) if (pos_embed and arch_name == "btga") else None
    reads = rng.normal(0.0, 0.6, size=(out, d)).astype(np.float32)

    layers: list[asm.Layer] = []
    use_br = routing_block_size > 0
    for l in range(n_layers):
        mixer = "bgdn" if (arch_name == "bgdn" or (arch_name == "hybrid" and l < n_layers - 1)) else "btga"
        n_src_a = (1 + l // routing_block_size + (1 if (l % routing_block_size) > 0 else 0)) if use_br else 0
        attn_router = (
            (rng.normal(0.0, 0.1, size=(d,)).astype(np.float32), np.zeros(n_src_a, dtype=np.float32))
            if use_br
            else None
        )
        n_src_m = (1 + l // routing_block_size + 1) if use_br else 0
        mlp_router = (
            (rng.normal(0.0, 0.1, size=(d,)).astype(np.float32), np.zeros(n_src_m, dtype=np.float32))
            if use_br
            else None
        )
        if mixer == "btga":
            ly = asm.Layer(
                mixer="btga",
                q=rng.normal(0.0, scale, size=(H, D, d)).astype(np.float32),
                k=rng.normal(0.0, scale, size=(H, D, d)).astype(np.float32),
                B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
                gamma=np.ones((H, D), dtype=np.float32),
                ov=rng.normal(0.0, scale, size=(H, D, 3, d)).astype(np.float32),
                mlp=rng.normal(0.0, scale, size=(M, 3, d)).astype(np.float32),
                attn_router=attn_router,
                mlp_router=mlp_router,
            )
        else:
            ly = asm.Layer(
                mixer="bgdn",
                q=rng.normal(0.0, scale, size=(H, D, d)).astype(np.float32),
                k=rng.normal(0.0, scale, size=(H, D, d)).astype(np.float32),
                B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
                gamma=None,
                ov=rng.normal(0.0, scale, size=(H, D, 3, d)).astype(np.float32),
                mlp=rng.normal(0.0, scale, size=(M, 3, d)).astype(np.float32),
                q_conv=rng.normal(0.0, scale, size=(H, D, 4)).astype(np.float32),
                k_conv=rng.normal(0.0, scale, size=(H, D, 4)).astype(np.float32),
                v_conv=rng.normal(0.0, scale, size=(H, D, 4)).astype(np.float32),
                a_read=rng.normal(0.0, scale, size=(H, d)).astype(np.float32),
                b_read=rng.normal(0.0, scale, size=(H, d)).astype(np.float32),
                A_log=np.zeros((H,), dtype=np.float32),
                dt_bias=np.zeros((H,), dtype=np.float32),
                attn_router=attn_router,
                mlp_router=mlp_router,
            )
        layers.append(ly)

    n_blocks_tot = (n_layers // routing_block_size + 1) if use_br else 0
    readout_router = (
        (rng.normal(0.0, 0.1, size=(d,)).astype(np.float32), np.zeros(n_blocks_tot, dtype=np.float32))
        if use_br
        else None
    )
    lst = asm.Listing(
        arch=arch_name,
        n=n,
        d=d,
        heads=H,
        head_dim=D,
        mlp_dim=M,
        vocab=vocab,
        out=out,
        readout=readout,
        causal=causal,
        pos_embed=pos_embed and arch_name == "btga",
        embed=embed,
        val_bias=val_bias,
        pos=pos,
        reads=reads,
        layers=layers,
        conv_size=(4 if arch_name in ("hybrid", "bgdn") else 0),
        routing_block_size=routing_block_size,
        readout_router=readout_router,
    )
    if routing_block_size == 0:
        # Bypass __post_init__ auto-upgrade to explicitly test standard residual path
        lst.routing_block_size = 0
        lst.readout_router = None
        for ly in lst.layers:
            ly.attn_router = None
            ly.mlp_router = None
    return lst


# --- Move 1a: verify_multi_site_patch (standard residual & Block AttnRes) ------------------------

@pytest.mark.parametrize("routing_block_size", [0, 2, 1])
def test_verify_multi_site_patch_standard_and_block_attnres(routing_block_size: int) -> None:
    """Joint multi-site patching resolves cross-layer residual cancellation and beats joint-permuted control."""
    lst = _make_tiny_listing(
        arch_name="btga",
        d=8,
        n_layers=2,
        n=4,
        vocab=4,
        out=4,
        readout="all",
        causal=False,
        pos_embed=True,
        routing_block_size=routing_block_size,
        seed=7,
    )
    B, T, d = 64, 4, lst.d
    g = torch.Generator().manual_seed(11)
    x = torch.randint(0, 4, (B, T), generator=g)
    base_run = asm.interpret(lst, x, dtype=torch.float32)
    patcher = _SubspacePatcher(lst, x, base_run, dtype=torch.float32)

    # Construct true coupled residual cancellation across L0 and L1:
    #   delta_0 = +U_cancel (pure nuisance correlated with random noise)
    #   delta_1 = true_signal - U_cancel
    # So delta_0 + delta_1 = true_signal (clean linear function of Y_feats!),
    # while delta_1 alone has large cancellation error!
    rng_data = np.random.default_rng(123)
    d_l1m_true = (
        base_run.layers[1]["mlp"].detach().cpu().numpy() @ lst.layers[1].mlp[:, 2]
    ).astype(np.float64)
    # Make a synthetic coupled pair inside L1's bank whose sum IS d_l1m_true (exact match to Y_feats = d_l1m_true projected)
    # Use a 2-class symbolic signal Y_feats derived from x[:, :] % 2
    sym_bin = (x.numpy() % 2).astype(np.int64)
    Y_feats = np.eye(2, dtype=np.float64)[sym_bin]  # [B, T, 2]
    W_sig = lst.reads[:2].astype(np.float64) * 3.0  # [2, d] strong readout-aligned signal
    clean_sig = Y_feats @ W_sig  # [B, T, d]
    nuisance = rng_data.normal(0.0, 2.5, size=(B, T, d))

    b_l0 = (1 + 0 // routing_block_size) if routing_block_size > 0 else 0
    b_l1 = (1 + 1 // routing_block_size) if routing_block_size > 0 else 0
    # Put clean_sig into base_run's final bank so patching it back yields near-zero KL!
    if routing_block_size == 0:
        # Inject clean_sig into base_run.resid["output"] and recompute base logits on patched run
        base_run.resid["output"] = base_run.resid["output"] + torch.as_tensor(clean_sig, dtype=torch.float32)
        base_run.logits = torch.nn.functional.rms_norm(base_run.resid["output"], (d,), None, asm.EPS) @ torch.as_tensor(lst.reads.T, dtype=torch.float32)
    else:
        n_fin, _ = base_run.br_state["output"]
        base_run.br_banks[n_fin - 1] = base_run.br_banks[n_fin - 1] + torch.as_tensor(clean_sig, dtype=torch.float32)
        base_run.logits = interp.interpret(
            lst, x, start_site="output", br_init=([base_run.br_banks[k].clone() for k in range(n_fin)], None),
            logits_only=True,
        ).logits
    patcher = _SubspacePatcher(lst, x, base_run, dtype=torch.float32)

    # Same-bank cancellation pair `(0, "attn", b_l1, +nuisance)` and `(1, "mlp", b_l1, clean_sig - nuisance)`
    delta_0 = nuisance
    delta_1 = clean_sig - nuisance
    pr_single = patcher.verify_bank_patch(1, "mlp", delta_1, Y_feats, np.random.default_rng(0))
    pr_joint = patcher.verify_multi_site_patch(
        [(0, "attn", b_l1, delta_0), (1, "mlp", b_l1, delta_1)],
        Y_feats,
        np.random.default_rng(0),
    )

    for key in ("subspace_r2", "causal_kl", "causal_tail_kl", "causal_r2", "mean_kl", "ctrl_kl", "ctrl_tail_kl", "ctrl_r2"):
        assert key in pr_joint
    assert pr_single["causal_kl"] > 0.25, f"expected single-site cancellation failure, got {pr_single}"
    assert pr_joint["causal_kl"] < 1e-4, f"expected exact joint recovery, got {pr_joint}"
    assert pr_joint["subspace_r2"] > 0.999
    assert pr_joint["ctrl_kl"] > 0.25 and pr_joint["ctrl_kl"] > pr_joint["causal_kl"] * 100.0

    # Also test cross-bank mean ablation path when routing_block_size == 1 (b_l0 != b_l1)
    if routing_block_size == 1:
        zero_up = np.zeros((B, T, d), dtype=np.float64)
        pr_xbank = patcher.verify_multi_site_patch(
            [(0, "attn", b_l0, zero_up), (1, "mlp", b_l1, clean_sig)],
            Y_feats,
            np.random.default_rng(0),
        )
        assert pr_xbank["causal_kl"] < 1e-4
        assert pr_xbank["ctrl_kl"] > 0.25


def test_verify_multi_site_patch_block_attnres_readout_last_tq1() -> None:
    """P0-3: Block AttnRes `verify_multi_site_patch` with `readout='last'` (`Tq=1, T>1`) handles cross-bank shapes."""
    lst = _make_tiny_listing(
        arch_name="btga",
        d=8,
        n_layers=2,
        n=5,
        vocab=4,
        out=4,
        readout="last",
        causal=False,
        pos_embed=True,
        routing_block_size=1,
        seed=13,
    )
    B, T, d = 64, 5, lst.d
    x = torch.randint(0, 4, (B, T), generator=torch.Generator().manual_seed(19))
    base_run = asm.interpret(lst, x, dtype=torch.float32)

    # Bank 1 (L0) has full [B, T, d]; Bank 2 (L1, readout="last") has [B, 1, d]!
    n_fin, _ = base_run.br_state["output"]
    assert base_run.br_banks[1].shape == (B, T, d)
    assert base_run.br_banks[2].shape == (B, 1, d)

    sym_bin = (x[:, -1:].numpy() % 2).astype(np.int64)  # [B, 1]
    Y_feats = np.eye(2, dtype=np.float64)[sym_bin]  # [B, 1, 2]
    W_sig = lst.reads[:2].astype(np.float64) * 3.0
    clean_sig_last = Y_feats @ W_sig  # [B, 1, d]

    # Inject clean signal into bank 2 (final bank, shape [B, 1, d]) and recompute base logits
    base_run.br_banks[2] = base_run.br_banks[2] + torch.as_tensor(clean_sig_last, dtype=torch.float32)
    base_run.logits = interp.interpret(
        lst, x, start_site="output", br_init=([base_run.br_banks[k].clone() for k in range(n_fin)], None),
        logits_only=True,
    ).logits
    patcher = _SubspacePatcher(lst, x, base_run, dtype=torch.float32)

    # Cross-bank patch combining L0 (`bank=1`, full `[B, T, d]`) + L1 (`bank=2`, `[B, 1, d]`)
    delta_l0_full = np.zeros((B, T, d), dtype=np.float64)
    pr_xbank = patcher.verify_multi_site_patch(
        [(0, "attn", 1, delta_l0_full), (1, "mlp", 2, clean_sig_last)],
        Y_feats,
        np.random.default_rng(0),
    )
    assert pr_xbank["causal_kl"] < 1e-4, f"expected clean cross-bank Tq=1 patch, got {pr_xbank}"
    assert pr_xbank["subspace_r2"] > 0.999
    assert pr_xbank["ctrl_kl"] > 0.25 and pr_xbank["ctrl_kl"] > pr_xbank["causal_kl"] * 100.0


# --- Move 2a: Rank-1 Curved 3-Term Bridge (DOF Honesty, Train-CV Selection & Identical Control) ---

def test_curved_3term_bridge_train_cv_and_zero_val_leakage() -> None:
    """Rank-1 curved 3-term bridge has exact rank <= 1, +2 DOF, strict train CV, and identical control."""
    lst = _make_tiny_listing(
        arch_name="btga", d=8, n_layers=1, n=4, vocab=None, out=4, readout="all", seed=3,
    )
    B, T, d = 80, 4, lst.d
    g = torch.Generator().manual_seed(5)
    x = torch.randn(B, T, generator=g)
    base_run = asm.interpret(lst, x, dtype=torch.float32)

    s_np = x.numpy().astype(np.float64)
    silu_s = s_np / (1.0 + np.exp(-np.clip(s_np, -40.0, 40.0)))
    # Strongly curved rank-1 1D write into W_U subspace: (silu(x) + 0.8 * x^2) * w_dir
    w_dir = (lst.reads[0] - lst.reads[1]).astype(np.float64) * 2.5
    delta_curved = (silu_s + 0.8 * (s_np ** 2))[..., None] * w_dir[None, None, :]
    delta_linear = (2.0 * s_np)[..., None] * w_dir[None, None, :]

    # Verify _fit_rank1_curved_proj output is strictly rank-1 even on full-rank target data!
    B_tr_check = _curved_basis_1d(s_np[:40].reshape(-1, 1), 0.0, 1.0)
    B_va_check = _curved_basis_1d(s_np[40:].reshape(-1, 1), 0.0, 1.0)
    w_dir2 = (lst.reads[2] - lst.reads[3]).astype(np.float64) * 2.5
    delta_rank2 = (
        silu_s[..., None] * w_dir[None, None, :]
        + (s_np ** 2)[..., None] * w_dir2[None, None, :]
    )
    yh_r1, (c3, vd, b0) = _fit_rank1_curved_proj(
        B_tr_check, delta_rank2[:40].reshape(-1, d), B_va_check,
    )
    assert c3.shape == (3,) and vd.shape == (d,) and b0.shape == (d,)
    sv_r1 = np.linalg.svd(yh_r1 - yh_r1.mean(axis=0, keepdims=True), compute_uv=False)
    assert sv_r1[1] < 1e-10 * max(float(sv_r1[0]), 1.0), f"expected exact rank-1 prediction, got sv={sv_r1}"

    # Inject curved delta into base_run output so patching tests real logits
    base_run.resid["output"] = base_run.resid["output"] + torch.as_tensor(delta_curved, dtype=torch.float32)
    base_run.logits = torch.nn.functional.rms_norm(base_run.resid["output"], (d,), None, asm.EPS) @ torch.as_tensor(lst.reads.T, dtype=torch.float32)
    patcher = _SubspacePatcher(lst, x, base_run, dtype=torch.float32)
    Y_feats = s_np[..., None]  # [B, T, 1]

    # 1. With sufficient bank_dof >= 3*d + 10: selects rank-1 curved bridge and beats linear + control!
    pr_lin = patcher.verify_bank_patch(
        0, "mlp", delta_curved, Y_feats, np.random.default_rng(0),
        allow_curved=False, is_1d_cont=True, bank_dof=100,
    )
    pr_curv = patcher.verify_bank_patch(
        0, "mlp", delta_curved, Y_feats, np.random.default_rng(0),
        allow_curved=True, is_1d_cont=True, bank_dof=3 * d + 10,
    )
    assert not pr_lin["used_curved"]
    assert pr_curv["used_curved"]
    assert pr_curv["bridge_extra_dof"] == 2
    assert pr_curv["subspace_r2"] > 0.99 and pr_curv["subspace_r2"] > pr_lin["subspace_r2"] + 0.20
    assert pr_curv["causal_kl"] < 1e-3
    assert pr_curv["ctrl_kl"] > 0.25 and pr_curv["ctrl_kl"] > pr_curv["causal_kl"] * 100.0

    # 2. Insufficient bank_dof (< 3*d + 10) must refuse curved bridge!
    pr_low_dof = patcher.verify_bank_patch(
        0, "mlp", delta_curved, Y_feats, np.random.default_rng(0),
        allow_curved=True, is_1d_cont=True, bank_dof=3 * d + 9,
    )
    assert not pr_low_dof["used_curved"]
    assert pr_low_dof["bridge_extra_dof"] == 0

    # 3. Pure linear write stays linear (CV gain < 0.05)
    use_c_lin, _, _ = _select_1d_bridge_on_train(
        Y_feats[:40].reshape(-1, 1), delta_linear[:40].reshape(-1, d),
        vs=40, Tq=T, bank_dof=100, d=d, allow_curved=True, is_1d_cont=True,
    )
    assert not use_c_lin

    # 4. Zero validation leakage: corrupting validation delta_curved[vs:] cannot flip `used_curved`!
    delta_corrupt_val = delta_curved.copy()
    delta_corrupt_val[40:] = np.random.default_rng(99).normal(0.0, 5.0, size=delta_corrupt_val[40:].shape)
    pr_corrupt = patcher.verify_bank_patch(
        0, "mlp", delta_corrupt_val, Y_feats, np.random.default_rng(0),
        allow_curved=True, is_1d_cont=True, bank_dof=100,
    )
    assert pr_corrupt["used_curved"] == pr_curv["used_curved"]

    # 5. Basis shape sanity check
    Z = _curved_basis_1d(Y_feats[:10].reshape(-1, 1), 0.0, 1.0)
    assert Z.shape == (40, 3)


def test_curved_bridge_extra_dof_charged_to_program_dof(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-2: Accumulated `bridge_extra_dof` (+2 per curved stream) is added into `stats['program_dof']`."""
    from tga_algzoo.decompile.ledger import _lift_ledger_pass
    from tga_algzoo.shrdlu.compile import compile_program

    lst = compile_program("(btga (n 6) val (out 6) (readout last) bidirectional ape (argmax-of x pos))")
    x = torch.randn(32, 6, generator=torch.Generator().manual_seed(42))

    orig_verify = _SubspacePatcher.verify_bank_patch

    def _patched_verify(self, *args, **kwargs):
        res = orig_verify(self, *args, **kwargs)
        if res["causal_kl"] <= 0.18 and res["subspace_r2"] >= 0.50:
            res = dict(res)
            res["used_curved"] = True
            res["bridge_extra_dof"] = 2
        return res

    monkeypatch.setattr(_SubspacePatcher, "verify_bank_patch", _patched_verify)
    res, _ = _lift_ledger_pass(
        lst, x, cfg=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False),
        dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    assert res.stats["bridge_extra_dof"] >= 2
    assert res.stats["program_dof"] == shrdlu.program_dof(res.program) + res.stats["bridge_extra_dof"]


# --- Move 1a: Whole-Layer Multi-Head bGDN Joint Lifting (Operator-Gated) -------------------------

def test_whole_layer_multi_head_bgdn_joint_lifting() -> None:
    """Two bGDN hole heads with reflection `T_g` operator evidence jointly lift to `(scan-group s3-mul in)`."""
    lst = _make_tiny_listing(
        arch_name="hybrid", d=8, n_layers=2, n=6, vocab=6, out=6, readout="all", causal=True, pos_embed=False, seed=1,
    )
    B, T, d = 64, 6, lst.d
    vs = B // 2
    g = torch.Generator().manual_seed(21)
    x = torch.randint(0, 6, (B, T), generator=g)
    y_s3 = tasks.task_s3_compose(x).numpy()
    oh_s3 = np.eye(6, dtype=np.float64)[y_s3]

    # Split the 6-state S_3 representation across 2 heads: h0 gets classes 0..2, h1 gets classes 3..5
    rng = np.random.default_rng(4)
    W_all = rng.normal(0.0, 1.0, size=(6, d))
    delta_h0 = oh_s3[:, :, :3] @ W_all[:3]
    delta_h1 = oh_s3[:, :, 3:] @ W_all[3:]

    ly = lst.layers[0]
    D = ly.head_dim
    o_fake = np.zeros((B, T, ly.heads, D), dtype=np.float32)
    o_fake[:, :, 0, :3] = oh_s3[:, :, :3]
    o_fake[:, :, 1, :3] = oh_s3[:, :, 3:]

    # Build genuine non-commuting Householder reflection operator evidence (`alpha=1`, `beta=2` on odd gens, non-orthogonal keys)
    alpha_op = np.ones((B, T, ly.heads), dtype=np.float32)
    beta_op = np.zeros((B, T, ly.heads), dtype=np.float32)
    k_op = np.zeros((B, T, ly.heads, D), dtype=np.float32)
    x_np = x.numpy()
    k_protos = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.5, np.sqrt(0.75), 0.0, 0.0],
        [-0.5, np.sqrt(0.75), 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0],
    ], dtype=np.float32)
    for h_i in range(ly.heads):
        beta_op[:, :, h_i] = np.where(x_np > 0, 2.0, 0.0).astype(np.float32)
        k_op[:, :, h_i, :] = k_protos[x_np]

    ledger = {
        "in": LedgerStream(
            name="in", kind="int", expr="in", delta=np.zeros((B, T, d), dtype=np.float32),
            sym=x_np.astype(np.float64), domain=6,
        ),
    }
    hole_heads = [
        {"h": 0, "cols": list(range(D)), "delta": delta_h0},
        {"h": 1, "cols": list(range(D)), "delta": delta_h1},
    ]

    # 1. With real non-commuting reflection operator evidence -> lifts `(scan-group s3-mul in)`!
    layer_cache_op = {
        "o": torch.as_tensor(o_fake),
        "alpha": torch.as_tensor(alpha_op),
        "beta": torch.as_tensor(beta_op),
        "k": torch.as_tensor(k_op),
    }
    res = _try_lift_bgdn_layer_joint(lst, 0, ly, layer_cache_op, hole_heads, ledger, x[:vs], vs, DecompileConfig())
    assert res is not None
    ex, kind, dom, note, is_p = res
    assert ex == ["scan-group", "s3-mul", "in"]
    assert kind == "int" and dom == 6 and not is_p
    assert "joint multi-head" in note

    # 2. Without operator evidence (`alpha=0, beta=0` stateless) -> MUST return None (no black-box guessing!)
    layer_cache_no_op = {
        "o": torch.as_tensor(o_fake),
        "alpha": torch.zeros((B, T, ly.heads), dtype=torch.float32),
        "beta": torch.zeros((B, T, ly.heads), dtype=torch.float32),
        "k": torch.zeros((B, T, ly.heads, D), dtype=torch.float32),
    }
    res_no_op = _try_lift_bgdn_layer_joint(lst, 0, ly, layer_cache_no_op, hole_heads, ledger, x[:vs], vs, DecompileConfig())
    assert res_no_op is None


# --- Move 3 / P1-4: Stage 2A -> 2B Overwrite Guard -----------------------------------------------

def test_stage_2a_to_2b_overwrite_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """P1-4: Preserve genuine Stage 2A algebra (`hole_frac < 0.50`), allow Stage 2B when Stage 2A has 95% holes."""
    import tga_algzoo.decompile as dec_mod

    lst = _make_tiny_listing(
        arch_name="hybrid", d=8, n_layers=2, n=4, vocab=4, out=4, readout="all", causal=True, pos_embed=False, seed=2,
    )
    x = torch.randint(0, 4, (16, 4), generator=torch.Generator().manual_seed(0))
    dummy_prog = shrdlu.Program(arch="hybrid", n=4, vocab=4, out=4, readout="all", body=["in"])

    def _make_res(tag: str, agree: float | None, hole_frac: float) -> DecompileResult:
        return DecompileResult(
            program=dummy_prog, text=tag, provenance=[], eval_agree=agree,
            hole_fraction=hole_frac,
            stats={
                "pass": tag, "check_issues": [], "circuits_lifted": 3, "refine_rules": 2,
                "symbolic_eval": {"symbolic_active_pos_frac": 0.5},
            },
        )

    # Case 1: Stage 2A lifted real algebra (hole_fraction=0.30 < 0.50), Stage 2B has weak dl_ag=0.45 -> KEEP Stage 2A!
    monkeypatch.setattr(dec_mod, "_lift_ledger_peel_loop", lambda *a, **kw: (_make_res("ledger", None, 0.30), {}))
    monkeypatch.setattr(dec_mod, "_lift_dual_lens_pass", lambda *a, **kw: _make_res("dual_lens", 0.45, 0.50))
    out1 = decompile(lst, x, config=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False))
    assert out1.stats["pass"] == "ledger"

    # Case 2: Stage 2A real algebra (hole_fraction=0.30), Stage 2B achieves strong dl_ag=0.88 >= 0.75 -> ALLOW Stage 2B!
    monkeypatch.setattr(dec_mod, "_lift_dual_lens_pass", lambda *a, **kw: _make_res("dual_lens", 0.88, 0.40))
    out2 = decompile(lst, x, config=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False))
    assert out2.stats["pass"] == "dual_lens"

    # Case 3: Stage 2A has 95% holes (hole_fraction=0.95 >= 0.50, eval_agree=None), Stage 2B lifts clean token circuits -> ALLOW Stage 2B!
    monkeypatch.setattr(dec_mod, "_lift_ledger_peel_loop", lambda *a, **kw: (_make_res("ledger", None, 0.95), {}))
    monkeypatch.setattr(dec_mod, "_lift_dual_lens_pass", lambda *a, **kw: _make_res("dual_lens", 0.40, 0.50))
    out3 = decompile(lst, x, config=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False))
    assert out3.stats["pass"] == "dual_lens"

    # Case 4: Stage 2A lifted zero algebra (hole_fraction=1.0, eval_agree=None), Stage 2B has signal -> ALLOW Stage 2B!
    monkeypatch.setattr(dec_mod, "_lift_ledger_peel_loop", lambda *a, **kw: (_make_res("ledger", None, 1.0), {}))
    monkeypatch.setattr(dec_mod, "_lift_dual_lens_pass", lambda *a, **kw: _make_res("dual_lens", 0.30, 0.80))
    out4 = decompile(lst, x, config=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False))
    assert out4.stats["pass"] == "dual_lens"


# --- P1-5 & P0-1: Causal NoPE btga Arch Legality & Compositional Gating --------------------------

def test_causal_nope_btga_arch_legality_modadd_and_rank() -> None:
    """P1-5: Causal NoPE `btga` must NEVER emit illegal `gather` (`modadd`) or `(rank x)` in `composite.py`."""
    # 1. Causal NoPE btga on modadd (n=2, V=5, C=5)
    lst_mod = _make_tiny_listing(
        arch_name="btga", d=8, n_layers=2, n=2, vocab=5, out=5, readout="last",
        causal=True, pos_embed=False, seed=31,
    )
    B, d = 64, lst_mod.d
    vs = B // 2
    x_mod = torch.randint(0, 5, (B, 2), generator=torch.Generator().manual_seed(32))
    s_mod = ((x_mod[:vs, 0] + x_mod[:vs, 1]) % 5).numpy()
    W_U = lst_mod.reads.astype(np.float64)
    # Build delta_tr whose W_U projection matches (a+b)%5 with 100% accuracy
    W_pinv = np.linalg.pinv(W_U)  # [d, 5]
    delta_mod_tr = (np.eye(5, dtype=np.float64)[s_mod] @ W_pinv.T)[:, None, :] * 5.0
    ledger_mod = {
        "in": LedgerStream(
            name="in", kind="int", expr="in", delta=np.zeros((B, 2, d), dtype=np.float32),
            sym=x_mod.numpy().astype(np.float64), domain=5,
        ),
    }
    A_l0_pos0 = np.zeros((vs, lst_mod.heads, 2, 2), dtype=np.float64)
    A_l0_pos0[:, 0, :, 0] = 1.0  # L0 routes pos 0
    # Causal NoPE btga MUST refuse modadd even with L0 pos-0 attention (illegal `(gather in 0)`)!
    assert decompile_composite.lift_composite_mlp_bank(
        lst_mod, delta_mod_tr, W_U, ledger_mod, vs, 64, l0_attn_mats=[A_l0_pos0],
    ) is None

    # APE btga without L0 pos-0 attention and without lifted prev/gather MUST refuse modadd (P0-1)!
    lst_mod_ape = _make_tiny_listing(
        arch_name="btga", d=8, n_layers=2, n=2, vocab=5, out=5, readout="last",
        causal=False, pos_embed=True, seed=31,
    )
    W_U_ape = lst_mod_ape.reads.astype(np.float64)
    delta_mod_ape = (np.eye(5, dtype=np.float64)[s_mod] @ np.linalg.pinv(W_U_ape).T)[:, None, :] * 5.0
    assert decompile_composite.lift_composite_mlp_bank(
        lst_mod_ape, delta_mod_ape, W_U_ape, ledger_mod, vs, 64, l0_attn_mats=None,
    ) is None
    # APE btga WITH genuine L0 pos-0 attention cleanly lifts modadd!
    res_mod_ape = decompile_composite.lift_composite_mlp_bank(
        lst_mod_ape, delta_mod_ape, W_U_ape, ledger_mod, vs, 64, l0_attn_mats=[A_l0_pos0],
    )
    assert res_mod_ape is not None and res_mod_ape[0] == ["%", ["+", ["gather", "in", 0], "in"], 5]

    # 2. Causal NoPE btga on rank(x) (n=4, C=4, readout="all") MUST refuse (illegal `(cur-len)`!)
    lst_rk = _make_tiny_listing(
        arch_name="btga", d=8, n_layers=2, n=4, vocab=None, out=4, readout="all",
        causal=True, pos_embed=False, seed=33,
    )
    x_rk = torch.randn(B, 4, generator=torch.Generator().manual_seed(34))
    xv_tr = x_rk[:vs].numpy().astype(np.float64)
    tril = np.tril(np.ones((4, 4), dtype=bool))[None]
    rk_lt = ((xv_tr[:, None, :] < xv_tr[:, :, None]) & tril).sum(axis=-1)
    W_U_rk = lst_rk.reads.astype(np.float64)
    delta_rk_tr = (np.eye(4, dtype=np.float64)[rk_lt] @ np.linalg.pinv(W_U_rk).T) * 5.0
    ledger_rk = {
        "x": LedgerStream(
            name="x", kind="real", expr="x", delta=np.zeros((B, 4, d), dtype=np.float32),
            sym=x_rk.numpy().astype(np.float64),
        ),
    }
    assert decompile_composite.lift_composite_mlp_bank(
        lst_rk, delta_rk_tr, W_U_rk, ledger_rk, vs, 64,
    ) is None


# --- Move 3: Compositional shrdlu v4 AST Legality & Exactness ------------------------------------

@pytest.mark.parametrize(
    "case_name,arch_name,n,vocab,out,ro,bidir,ape,out_kind,expr,task_name",
    [
        ("count_distinct_hybrid", "hybrid", 6, 6, 7, "last", False, False, "int", ["let", [["_ps", ["prev-same", "in", "in", "'none"]]], decompile_composite._count_distinct_from_prev_same_expr("hybrid", "_ps")], "count_distinct"),
        ("count_distinct_btga", "btga", 6, 6, 7, "last", True, True, "int", ["let", [["_ps", ["prev-same", "in", "in", "'none"]]], decompile_composite._count_distinct_from_prev_same_expr("btga", "_ps")], "count_distinct"),
        ("greater_before_hybrid", "hybrid", 6, None, 6, "all", False, False, "int", ["rank", ["-", "x"]], "greater_before"),
        ("inversions_hybrid", "hybrid", 6, None, 16, "last", False, False, "int", ["prefix-sum", ["rank", ["-", "x"]]], "inversions"),
        ("nearest_smaller_hybrid", "hybrid", 6, None, 7, "all", False, False, "int_none", ["attend", ["j"], ["if", ["and", ["<", ["at", "j", ["cur-pos"]], ["cur-pos"]], ["<", ["at", "j", "x"], "x"]], ["at", "j", ["cur-pos"]], float("-inf")], ["at", "j", ["cur-pos"]], "'none"], "nearest_smaller"),
        ("window_argmax_hybrid", "hybrid", 8, None, 8, "all", False, False, "int", ["window-argmax", 3, "x"], "window_argmax"),
        ("prev_same_hybrid", "hybrid", 8, 4, 9, "all", False, False, "int_none", ["prev-same", "in", ["cur-pos"], "'none"], "prev_same"),
        ("induction_hybrid", "hybrid", 6, 4, 5, "all", False, False, "int_none", ["lookup-last", ["prev", "in", 1], "in", "in", "'none"], "induction"),
        ("kv_overflow_hybrid", "hybrid", 21, 20, 10, "last", False, False, "int", ["let", [["_k", ["if", [">=", "in", 10], ["prev", "in", 1], "'none"]]], ["-", ["lookup-last", "_k", "in", "in"], 10]], "kv_overflow"),
        ("longest_cycle_btga", "btga", 5, 5, 5, "last", True, True, "int", decompile_composite._longest_cycle_v4_expr(5), "longest_cycle"),
        ("s3_compose_hybrid", "hybrid", 8, 6, 6, "all", False, False, "int", ["scan-group", "s3-mul", "in"], "s3_compose"),
        ("modadd_btga", "btga", 2, 17, 17, "last", True, True, "int", ["%", ["+", ["gather", "in", 0], "in"], 17], "modadd"),
    ],
)
def test_move3_compositional_asts_legal_and_exact(
    case_name: str,
    arch_name: str,
    n: int,
    vocab: int | None,
    out: int,
    ro: str,
    bidir: bool,
    ape: bool,
    out_kind: str,
    expr: object,
    task_name: str,
) -> None:
    """Every compositional expression passes `check_program == []` and matches exact task targets."""
    prog = shrdlu.Program(
        arch=arch_name, n=n, vocab=vocab, out=out, readout=ro,
        body=[expr], bidirectional=bidir, ape=ape, out_kind=out_kind,
    )
    assert shrdlu.check_program(prog) == [], f"{case_name} failed check_program"
    spec = tasks.TASK_REGISTRY[task_name]
    g = torch.Generator().manual_seed(17)
    if spec.sampler is not None:
        x = spec.sampler(64, n, g)
    elif vocab is not None:
        x = torch.randint(0, vocab, (64, n), generator=g)
    else:
        x = torch.randn(64, n, generator=g)
    y = tasks.task_targets(spec, x, vocab)
    ev = shrdlu.eval_program(prog, x)
    assert not ev.has_holes
    assert float((ev.preds == y).float().mean().item()) == 1.0, f"{case_name} eval mismatch"


def test_expr_may_be_none_distinguishes_internal_vs_returned_none() -> None:
    """P1-3: `_expr_may_be_none` handles all 4 nullable cases while ignoring internal-only `'none`."""
    # Non-nullable internal `'none` (compared with `none?` / `=` inside `count` or `prefix-count`)
    assert not _expr_may_be_none(
        ["let", [["_ps", ["prev-same", "in", "in", "'none"]]], ["prefix-count", ["none?", "_ps"]]]
    )
    assert _expr_may_be_none(["-", ["lookup-last", ["prev", "in", 1], "in", "in"], 10])
    assert not _expr_may_be_none(["-", ["lookup-last", ["prev", "in", 1], "in", "in", 0], 10])

    # Case 1: `gather` (nullable without default or with nullable default; non-nullable with concrete default)
    assert _expr_may_be_none(["gather", "in", "pos"])
    assert _expr_may_be_none(["gather", "in", "pos", "'none"])
    assert not _expr_may_be_none(["gather", "in", "pos", 0])

    # Case 2: 4-arg `attend` with `-inf` score (or nullable val) vs without `-inf`
    assert _expr_may_be_none(
        ["attend", ["j"], ["if", ["=", "in", ["at", "j", "in"]], 0, float("-inf")], ["at", "j", "in"]]
    )
    assert not _expr_may_be_none(["attend", ["j"], 0, ["at", "j", "x"]])
    assert _expr_may_be_none(["attend", ["j"], 0, ["at", "j", ["prev", "in", 1]]])
    assert not _expr_may_be_none(
        ["attend", ["j"], ["if", ["=", "in", ["at", "j", "in"]], 0, float("-inf")], ["at", "j", "in"], 0]
    )
    assert _expr_may_be_none(
        ["attend", ["j"], ["if", ["=", "in", ["at", "j", "in"]], 0, float("-inf")], ["at", "j", "in"], "'none"]
    )

    # Case 3: `let`/`let*`-bound `dict` `ref` (3-arg `ref` on dict is nullable; 4-arg with concrete default is not)
    assert _expr_may_be_none(["let", [["_d", ["scan-dict", 1, "in", "in"]]], ["ref", "_d", "in"]])
    assert not _expr_may_be_none(["let", [["_d", ["scan-dict", 1, "in", "in"]]], ["ref", "_d", "in", 0]])
    assert not _expr_may_be_none(["let", [["_v", ["hist", "in"]]], ["ref", "_v", 0]])

    # Case 4: `let`/`let*`-bound nullable variable propagation (and shadowing)
    assert _expr_may_be_none(["let", [["_p", ["prev", "in", 1]]], "_p"])
    assert _expr_may_be_none(["let*", [["_p", ["prev", "in", 1]], ["_q", ["if", ["=", "in", 0], "_p", 1]]], "_q"])
    assert not _expr_may_be_none(["let*", [["_p", ["prev", "in", 1]], ["_p", 0]], "_p"])
    assert _expr_may_be_none(["prev-same", "in", ["cur-pos"], "'none"])
    assert _expr_may_be_none(["lookup-last", ["prev", "in", 1], "in", "in", "'none"])


def test_zero_models_tasks_imports_in_decompile() -> None:
    """P0-1: No module under `tga_algzoo/decompile/` may import `models.tasks`."""
    dec_root = Path(__file__).resolve().parents[1] / "tga_algzoo" / "decompile"
    offenders: list[str] = []
    for py_path in sorted(dec_root.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "models.tasks" in alias.name:
                        offenders.append(f"{py_path}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if "tasks" in mod.split("."):
                    offenders.append(f"{py_path}:{node.lineno} from {mod}")
                for alias in node.names:
                    if alias.name == "tasks" and ("models" in mod or node.level > 0):
                        offenders.append(f"{py_path}:{node.lineno} from {mod} import tasks")
    assert offenders == [], f"Forbidden models.tasks imports found in decompile/: {offenders}"
