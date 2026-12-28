"""Unit and integration tests for Track 1B mechanistic mixer & composite lifting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tga_algzoo import shrdlu
from tga_algzoo.decompile import DecompileConfig, decompile
from tga_algzoo.decompile.ledger import composite as decompile_composite
from tga_algzoo.decompile.ledger.bgdn import (
    _extract_diff_conv_lags,
    _try_lift_bgdn_head,
    _try_lift_bgdn_layer_joint,
)
from tga_algzoo.decompile.ledger.btga import (
    _factor_btga_head_kernel,
    _factor_discrete_score_table,
    _lift_btga_ov_groups,
    _try_lift_btga_layer_joint,
)
from tga_algzoo.decompile.ledger.types import DecompileConfig as LedgerCfg
from tga_algzoo.decompile.ledger.types import LedgerStream, _eval_expr_on_env, _KernelInfo
from tga_algzoo.etaoin import asm
from tga_algzoo.models import tasks
from tga_algzoo.shrdlu import opt as shrdlu_opt


def _make_listing(
    *,
    arch: str = "hybrid",
    d: int = 8,
    heads: int = 2,
    head_dim: int = 4,
    n_layers: int = 2,
    n: int = 6,
    vocab: int | None = None,
    out: int = 6,
    readout: str = "all",
    causal: bool = True,
    pos_embed: bool = False,
    seed: int = 0,
) -> asm.Listing:
    rng = np.random.default_rng(seed)
    M = d * 2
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
    pos = rng.normal(0.0, 0.5, size=(n, d)).astype(np.float32) if (pos_embed and arch == "btga") else None
    reads = rng.normal(0.0, 0.5, size=(out, d)).astype(np.float32)
    layers: list[asm.Layer] = []
    for l in range(n_layers):
        mixer = "bgdn" if (arch == "bgdn" or (arch == "hybrid" and l < n_layers - 1)) else "btga"
        if mixer == "btga":
            ly = asm.Layer(
                mixer="btga",
                q=rng.normal(0.0, 0.2, size=(heads, head_dim, d)).astype(np.float32),
                k=rng.normal(0.0, 0.2, size=(heads, head_dim, d)).astype(np.float32),
                B=np.broadcast_to(np.eye(head_dim, dtype=np.float32), (heads, head_dim, head_dim)).copy(),
                gamma=np.ones((heads, head_dim), dtype=np.float32),
                ov=rng.normal(0.0, 0.2, size=(heads, head_dim, 3, d)).astype(np.float32),
                mlp=rng.normal(0.0, 0.2, size=(M, 3, d)).astype(np.float32),
            )
        else:
            ly = asm.Layer(
                mixer="bgdn",
                q=rng.normal(0.0, 0.2, size=(heads, head_dim, d)).astype(np.float32),
                k=rng.normal(0.0, 0.2, size=(heads, head_dim, d)).astype(np.float32),
                B=np.broadcast_to(np.eye(head_dim, dtype=np.float32), (heads, head_dim, head_dim)).copy(),
                gamma=None,
                ov=rng.normal(0.0, 0.2, size=(heads, head_dim, 3, d)).astype(np.float32),
                mlp=rng.normal(0.0, 0.2, size=(M, 3, d)).astype(np.float32),
                q_conv=np.zeros((heads, head_dim, 4), dtype=np.float32),
                k_conv=np.zeros((heads, head_dim, 4), dtype=np.float32),
                v_conv=np.zeros((heads, head_dim, 4), dtype=np.float32),
                a_read=np.zeros((heads, d), dtype=np.float32),
                b_read=np.zeros((heads, d), dtype=np.float32),
                A_log=np.zeros((heads,), dtype=np.float32),
                dt_bias=np.zeros((heads,), dtype=np.float32),
            )
        layers.append(ly)
    lst = asm.Listing(
        arch=arch,
        n=n,
        d=d,
        heads=heads,
        head_dim=head_dim,
        mlp_dim=M,
        vocab=vocab,
        out=out,
        readout=readout,
        causal=causal,
        pos_embed=pos_embed and arch == "btga",
        embed=embed,
        val_bias=val_bias,
        pos=pos,
        reads=reads,
        layers=layers,
        conv_size=(4 if arch in ("hybrid", "bgdn") else 0),
        routing_block_size=0,
    )
    lst.routing_block_size = 0
    lst.readout_router = None
    for ly in lst.layers:
        ly.attn_router = None
        ly.mlp_router = None
    return lst


# --- 1. bGDN 4-tap rectified / comparator convs & Regime 4 ---------------------------------------

def test_extract_diff_conv_lags() -> None:
    assert _extract_diff_conv_lags(np.array([0.0, 0.0, -0.7, 0.7])) == (0, 1)
    assert _extract_diff_conv_lags(np.array([0.0, 2.6, 0.0, -2.6])) == (2, 0)
    assert _extract_diff_conv_lags(np.array([0.0, 0.0, 0.7, 0.7])) is None
    assert _extract_diff_conv_lags(np.array([0.0, 0.0, 0.0, 1.0])) is None


def test_bgdn_stateless_rectified_and_kconv_comparator() -> None:
    """Regime 1 derives rectified `(max 0 (- a b))` and `k_conv` comparators without early-return blocking."""
    lst = _make_listing(arch="hybrid", d=4, heads=2, head_dim=2, n_layers=2, n=4, vocab=None, out=4, seed=1)
    ly = lst.layers[0]
    ly.ov.fill(0.0)
    ly.k.fill(0.0)
    ly.q.fill(0.0)
    # Head 0: v_conv diff [0, 0, -0.7, +0.7], o_h computes rectified max(0, x - prev(x, 1))
    ly.ov[0, 0, 1, 0] = 1.0
    ly.ov[0, 0, 2, 0] = 1.0
    ly.v_conv[0, 0] = np.array([0.0, 0.0, -0.7, 0.7], dtype=np.float32)

    B, T = 96, 4
    vs = B // 2
    x = torch.randn(B, T, generator=torch.Generator().manual_seed(3))
    xv = x.numpy().astype(np.float64)
    xp1 = np.concatenate([np.zeros((B, 1)), xv[:, :-1]], axis=1)
    nr_x = np.zeros((vs, T, 4), dtype=np.float64)
    nr_x[:, :, 0] = xv[:vs]
    ledger = {
        "x": LedgerStream("x", "real", "x", np.zeros((B, T, 4), dtype=np.float32), xv),
        "one": LedgerStream("one", "real", 1, np.zeros((B, T, 4), dtype=np.float32), np.ones((B, T))),
    }

    # Case A: rectified v_conv output
    rect_out = np.maximum(0.0, xv - xp1)
    o_arr = np.zeros((B, T, 2, 2), dtype=np.float32)
    o_arr[:, :, 0, 0] = rect_out
    ov_arr = np.zeros((B, T, 4), dtype=np.float32)
    ov_arr[:, :, 0] = rect_out
    l_cache = {
        "alpha": torch.zeros((B, T, 2)),
        "beta": torch.ones((B, T, 2)),
        "k": torch.ones((B, T, 2, 2)),
        "q": torch.ones((B, T, 2, 2)),
        "o": torch.as_tensor(o_arr),
        "out_raw": torch.as_tensor(o_arr),
        "ov": torch.as_tensor(ov_arr),
    }
    res = _try_lift_bgdn_head(
        lst, 0, 0, ly, l_cache, ledger, {"x": nr_x}, nr_x, x[:vs], vs, LedgerCfg(),
    )
    assert res and res[0][0] == ["max", 0.0, ["-", "x", ["prev", "x", 1]]]

    # Case B: k_conv diff [0, 0, +5.14, -5.14] with antipodal keys (k_const < -0.85) & shift v_conv
    ly.ov[1, 0, 1, 0] = 1.0
    ly.ov[1, 0, 2, 0] = 1.0
    ly.v_conv[1, 0] = np.array([0.0, 0.0, 3.7, 0.0], dtype=np.float32)
    ly.k[1, 0, 0] = 1.0
    ly.k_conv[1, 0] = np.array([0.0, 0.0, 5.14, -5.14], dtype=np.float32)
    cmp_out = np.where(np.arange(T)[None, :] == 0, 0.0, np.where(xp1 < xv, 1.0, -1.0))
    o_arr[:, :, 1, 0] = cmp_out
    ov_arr[:, :, 2] = cmp_out
    k_anti = np.ones((B, T, 2, 2), dtype=np.float32)
    k_anti[:, 1::2, 1, :] = -1.0
    l_cache_b = {
        "alpha": torch.ones((B, T, 2)),
        "beta": torch.ones((B, T, 2)),
        "k": torch.as_tensor(k_anti / np.sqrt(2.0)),
        "q": torch.ones((B, T, 2, 2)),
        "o": torch.as_tensor(o_arr),
        "out_raw": torch.as_tensor(o_arr),
        "ov": torch.as_tensor(ov_arr),
    }
    res_b = _try_lift_bgdn_head(
        lst, 0, 1, ly, l_cache_b, ledger, {"x": nr_x}, nr_x, x[:vs], vs, LedgerCfg(),
    )
    assert res_b, "expected k_conv comparator lift"
    ex_s = shrdlu.format_expr(res_b[0][0])
    assert "<" in ex_s and "(prev x 1)" in ex_s


def test_bgdn_salience_latch_and_set_membership_single_head() -> None:
    """Regime 4a(iii) lifts alpha-anticorr salience `latch~` and Regime 4c lifts set-membership `scan-dict`."""
    # A. Salience-gated latch~ with alpha anti-correlated with x (r < -0.8) and beta correlated (r > 0.8)
    lst = _make_listing(arch="bgdn", d=4, heads=1, head_dim=2, n_layers=1, n=6, vocab=None, out=1, seed=5)
    ly = lst.layers[0]
    ly.ov.fill(0.0)
    ly.ov[0, 0, 1, 0] = 1.0
    ly.ov[0, 0, 2, 0] = 1.0
    ly.v_conv[0, 0] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    B, T = 96, 6
    vs = B // 2
    x = torch.randn(B, T, generator=torch.Generator().manual_seed(9))
    xv = x.numpy().astype(np.float64)
    # Salience alpha/beta with threshold theta = 0.5
    alpha_v = 1.0 / (1.0 + np.exp(2.0 * (xv - 0.5)))  # anti-correlated with x
    beta_v = 2.0 / (1.0 + np.exp(-2.0 * (xv - 0.5)))  # correlated with x
    p_l = shrdlu.parse_program("(bgdn (n 6) val (out real) (readout all) (latch~ (<~ 0.5 x) x))")
    latch_v = shrdlu.eval_program(p_l, x).value.data.numpy().astype(np.float32)

    nr_x = np.zeros((vs, T, 4), dtype=np.float64)
    nr_x[:, :, 0] = xv[:vs]
    ledger = {
        "x": LedgerStream("x", "real", "x", np.zeros((B, T, 4), dtype=np.float32), xv),
        "one": LedgerStream("one", "real", 1, np.zeros((B, T, 4), dtype=np.float32), np.ones((B, T))),
    }
    o_arr = np.zeros((B, T, 1, 2), dtype=np.float32)
    o_arr[:, :, 0, 0] = latch_v
    l_cache = {
        "alpha": torch.as_tensor(alpha_v[..., None], dtype=torch.float32),
        "beta": torch.as_tensor(beta_v[..., None], dtype=torch.float32),
        "k": torch.ones((B, T, 1, 2)),
        "q": torch.ones((B, T, 1, 2)),
        "o": torch.as_tensor(o_arr),
        "out_raw": torch.as_tensor(o_arr),
        "ov": torch.as_tensor(o_arr.reshape(B, T, 2)),
    }
    res = _try_lift_bgdn_head(lst, 0, 0, ly, l_cache, ledger, {"x": nr_x}, nr_x, x[:vs], vs, LedgerCfg())
    assert res and isinstance(res[0][0], list) and res[0][0][0] == "latch~"

    # B. Single-head set-membership `scan-dict`
    lst2 = _make_listing(arch="hybrid", d=6, heads=1, head_dim=4, n_layers=2, n=6, vocab=4, out=5, seed=6)
    ly2 = lst2.layers[0]
    ly2.ov.fill(0.0)
    for c in range(4):
        ly2.ov[0, c, 1, c] = 1.0
        ly2.ov[0, c, 2, c] = 1.0
        ly2.v_conv[0, c] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    x2 = torch.randint(0, 4, (B, T), generator=torch.Generator().manual_seed(11))
    iv2 = x2.numpy()
    inc = np.tril(np.ones((T, T), dtype=bool))[None]
    seen_vec = np.stack([((iv2[:, None, :] == v) & inc).any(axis=-1) for v in range(4)], axis=-1).astype(np.float32)
    nr_in = np.zeros((vs, T, 6), dtype=np.float64)
    nr_in[:, :, :4] = np.eye(4)[iv2[:vs]]
    ledger2 = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, T, 6), dtype=np.float32), iv2.astype(np.float64), domain=4),
        "one": LedgerStream("one", "real", 1, np.zeros((B, T, 6), dtype=np.float32), np.ones((B, T))),
    }
    l_cache2 = {
        "alpha": torch.ones((B, T, 1)),
        "beta": torch.full((B, T, 1), 0.05),
        "k": torch.ones((B, T, 1, 4)) / 2.0,
        "q": torch.ones((B, T, 1, 4)) / 2.0,
        "o": torch.as_tensor(seen_vec[:, :, None, :]),
        "out_raw": torch.as_tensor(seen_vec[:, :, None, :]),
        "ov": torch.as_tensor(seen_vec),
    }
    res2 = _try_lift_bgdn_head(lst2, 0, 0, ly2, l_cache2, ledger2, {"in": nr_in}, nr_in, x2[:vs], vs, LedgerCfg())
    assert res2 and "scan-dict" in shrdlu.format_expr(res2[0][0])


# --- 2. Multi-head bGDN associative `scan-dict` + set-membership `scan-dict` ---------------------

def test_bgdn_layer_joint_associative_and_set_membership() -> None:
    """`_try_lift_bgdn_layer_joint` lifts multi-head key-split `dict-lookup` and set-membership `scan-dict`."""
    # A. Multi-head key-split associative `dict-lookup` (`kv_overwrite`-like: keys 0..3, vals 4..7)
    lst = _make_listing(arch="hybrid", d=8, heads=2, head_dim=4, n_layers=2, n=9, vocab=8, out=4, readout="last", seed=2)
    B, T = 128, 9
    vs = B // 2
    rng = np.random.default_rng(17)
    # Build KV sequence: 4 pairs (k in 0..3, v in 4..7) + query q in 0..3 (guaranteed present)
    x_np = np.zeros((B, T), dtype=np.int64)
    y_np = np.zeros((B,), dtype=np.int64)
    for b in range(B):
        ks = rng.integers(0, 4, size=4)
        vs_row = rng.integers(4, 8, size=4)
        q_val = int(ks[rng.integers(0, 4)])
        x_np[b, 0:8:2] = ks
        x_np[b, 1:8:2] = vs_row
        x_np[b, 8] = q_val
        last_pos = int(np.where(ks == q_val)[0][-1])
        y_np[b] = vs_row[last_pos] - 4
    x = torch.as_tensor(x_np)
    # Orthogonal per-step keys (`kdot ≈ 0`), `alpha = 1, beta = 1`
    k_orth = np.zeros((B, T, 2, 4), dtype=np.float32)
    for t in range(T):
        k_orth[:, t, :, t % 4] = 1.0
    # h0 handles q in {0, 1}, h1 handles q in {2, 3}
    W_val = rng.normal(0.0, 1.0, size=(4, 8))
    d0 = np.zeros((B, T, 8), dtype=np.float64)
    d1 = np.zeros((B, T, 8), dtype=np.float64)
    m0 = x_np[:, -1] < 2
    d0[m0, -1] = W_val[y_np[m0]]
    d1[~m0, -1] = W_val[y_np[~m0]]
    ov_arr = np.zeros((B, T, 8), dtype=np.float32)
    ov_arr[m0, -1, :4] = np.eye(4)[y_np[m0]]
    ov_arr[~m0, -1, 4:] = np.eye(4)[y_np[~m0]]
    l_cache = {
        "alpha": torch.ones((B, T, 2)),
        "beta": torch.ones((B, T, 2)),
        "k": torch.as_tensor(k_orth),
        "o": torch.zeros((B, T, 2, 4)),
        "ov": torch.as_tensor(ov_arr),
    }
    ledger = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, T, 8), dtype=np.float32), x_np.astype(np.float64), domain=8),
    }
    hole_heads = [
        {"h": 0, "cols": [0, 1, 2, 3], "delta": d0},
        {"h": 1, "cols": [0, 1, 2, 3], "delta": d1},
    ]
    res = _try_lift_bgdn_layer_joint(lst, 0, lst.layers[0], l_cache, hole_heads, ledger, x[:vs], vs, LedgerCfg())
    assert res is not None
    ex, kind, dom, note, _ = res
    assert isinstance(ex, list) and ex[0] == "dict-lookup"
    assert kind == "int" and dom == 8 and "associative" in note

    # B. Multi-head set-membership `scan-dict`
    lst_s = _make_listing(arch="hybrid", d=6, heads=2, head_dim=3, n_layers=2, n=6, vocab=6, out=7, readout="all", seed=3)
    xs = torch.randint(0, 6, (B, 6), generator=torch.Generator().manual_seed(23))
    ivs = xs.numpy()
    inc = np.tril(np.ones((6, 6), dtype=bool))[None]
    seen_v = np.stack([((ivs[:, None, :] == v) & inc).any(axis=-1) for v in range(6)], axis=-1).astype(np.float64)
    d0s = np.zeros((B, 6, 6), dtype=np.float64)
    d1s = np.zeros((B, 6, 6), dtype=np.float64)
    d0s[:, :, :3] = seen_v[:, :, :3]
    d1s[:, :, 3:] = seen_v[:, :, 3:]
    lc_s = {
        "alpha": torch.ones((B, 6, 2)),
        "beta": torch.full((B, 6, 2), 0.2),
        "k": torch.ones((B, 6, 2, 3)) / np.sqrt(3.0),
        "o": torch.zeros((B, 6, 2, 3)),
    }
    ledger_s = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, 6, 6), dtype=np.float32), ivs.astype(np.float64), domain=6),
    }
    hh_s = [{"h": 0, "cols": [0, 1, 2], "delta": d0s}, {"h": 1, "cols": [0, 1, 2], "delta": d1s}]
    res_s = _try_lift_bgdn_layer_joint(lst_s, 0, lst_s.layers[0], lc_s, hh_s, ledger_s, xs[:vs], vs, LedgerCfg())
    assert res_s is not None and "scan-dict" in shrdlu.format_expr(res_s[0])


# --- 3 & 4. bTGA partial bijective, data-dependent cyclic shift, softmax-space & whole-kernel OV -

def test_btga_partial_bijective_and_cyclic_shift_factoring() -> None:
    """`_factor_discrete_score_table` lifts partial/masked bijective kernels and data-dependent cyclic shifts."""
    # A. 4/5 = 80% crisp diagonal with heterogeneous row scales (row 1 large, row 4 flat)
    M = np.array([
        [4.6, -2.0, -4.1, 0.6, 0.9],
        [-1.8, 13.3, -2.4, -10.6, 1.6],
        [-1.7, -2.8, 7.8, -2.2, -1.0],
        [-5.7, 0.5, 2.1, 6.3, -3.3],
        [-0.2, 1.9, 0.0, -1.3, -0.5],
    ], dtype=np.float64)
    C = np.full((5, 5), 50, dtype=np.int64)
    fac = _factor_discrete_score_table(M, C, "in", "pos", False, True, 5)
    assert fac is not None
    assert fac[0] == ["and", ["<", "in", 4], ["=", "in", ["at", "j", "pos"]]]
    assert fac[2] is True

    # B. Single excluded middle row (r = 2)
    M2 = np.eye(5) * 8.0 - 1.0
    M2[2] = np.array([0.2, 0.4, 0.1, 0.3, 0.0])
    fac2 = _factor_discrete_score_table(M2, C, "in", "pos", False, True, 5)
    assert fac2 is not None
    assert fac2[0] == ["and", ["<>", "in", 2], ["=", "in", ["at", "j", "pos"]]]

    # C. Data-dependent cyclic shift `(= (% (+ pos s0) n) (at j pos))` with shift=0 excluded (5/6 shifts crisp)
    n_seq = 6
    M3 = np.zeros((n_seq, n_seq, n_seq), dtype=np.float64)
    C3 = np.full((n_seq, n_seq, n_seq), 20, dtype=np.int64)
    for s in range(1, n_seq):
        for r in range(n_seq):
            M3[s, r, (r + s) % n_seq] = 6.0
    M_avg = M3.mean(axis=0)
    C_avg = C3.sum(axis=0)
    fac3 = _factor_discrete_score_table(
        M_avg, C_avg, "pos", "pos", True, True, n_seq,
        shift_tables=[("s0", M3, C3)],
    )
    assert fac3 is not None
    assert fac3[0] == ["and", ["<>", "s0", 0], ["=", ["%", ["+", "pos", "s0"], "n"], ["at", "j", "pos"]]]


def test_btga_softmax_space_continuous_kernel_and_whole_kernel_ov() -> None:
    """Softmax-space `(x, x)` factoring recovers `=~` despite negative-tail distortion, and whole-kernel OV consolidates."""
    lst = _make_listing(arch="btga", d=8, heads=1, head_dim=4, n_layers=1, n=6, vocab=None, out=6, causal=False, pos_embed=True, seed=7)
    ly = lst.layers[0]
    B, T = 96, 6
    vs = B // 2
    x = torch.randn(B, T, generator=torch.Generator().manual_seed(31))
    xv = x.numpy().astype(np.float64)

    # Set Q and K to read `x` (dim 0) and build `q_act`/`k_act` whose bilinear score is
    # `-4 * |x_j - x_i|` PLUS huge negative-tail distortion `-30 * (|diff| > 1.5) * diff^2`
    # so raw linear `S_c` correlation breaks while `softmax(S)` matches `=~` cleanly!
    ly.q.fill(0.0)
    ly.k.fill(0.0)
    ly.q[0, :, 0] = 1.0
    ly.k[0, :, 0] = 1.0
    ly.B[0] = np.eye(4, dtype=np.float32)

    # Build exact rank-3 bilinear score `S_ij = -4 * (sinh(x_i) - sinh(x_j))^2`:
    # symmetric around 0 with huge exponential negative tails that crush raw `S_c` correlation,
    # while `softmax(S)` sharply matches `=~` (`-|x_j - x_i|`)!
    u = np.sinh(np.clip(xv, -2.5, 2.5))
    q_act = np.zeros((B, T, 1, 4), dtype=np.float32)
    k_act = np.zeros((B, T, 1, 4), dtype=np.float32)
    q_act[:, :, 0, 0] = -4.0 * (u ** 2)
    k_act[:, :, 0, 0] = 1.0
    q_act[:, :, 0, 1] = 8.0 * u
    k_act[:, :, 0, 1] = u
    q_act[:, :, 0, 2] = 1.0
    k_act[:, :, 0, 2] = -4.0 * (u ** 2)
    S = np.matmul(q_act[:, :, 0], np.swapaxes(k_act[:, :, 0], -1, -2)) / 2.0
    S_shift = S - S.max(axis=-1, keepdims=True)
    A = np.exp(S_shift) / np.exp(S_shift).sum(axis=-1, keepdims=True)

    nr_x = np.zeros((vs, T, 8), dtype=np.float64)
    nr_x[:, :, 0] = xv[:vs]
    ledger = {
        "x": LedgerStream("x", "real", "x", np.zeros((B, T, 8), dtype=np.float32), xv),
        "one": LedgerStream("one", "real", 1, np.zeros((B, T, 8), dtype=np.float32), np.ones((B, T))),
    }
    lc = {
        "A": torch.as_tensor(A[:, None, :, :], dtype=torch.float32),
        "q": torch.as_tensor(q_act, dtype=torch.float32),
        "k": torch.as_tensor(k_act, dtype=torch.float32),
    }
    ki = _factor_btga_head_kernel(lst, 0, 0, ly, lc, ledger, {"x": nr_x}, nr_x, vs, LedgerCfg())
    assert not ki.is_hole, f"expected softmax-space =~ lift, got hole: {ki.notes}"
    assert isinstance(ki.score_expr, list) and ki.score_expr[0] == "=~"

    # Whole-kernel OV consolidation: 4 gated OV units sharing kernel `(at j x)` jointly write `(attend (j) (at j x) (at j x))`
    ly.ov.fill(0.0)
    rng = np.random.default_rng(41)
    for c in range(4):
        ly.ov[0, c, 0] = rng.normal(0.0, 2.0, size=8).astype(np.float32)  # heterogeneous gates that would shatter
        ly.ov[0, c, 1, 0] = 1.0
        ly.ov[0, c, 2] = rng.normal(0.0, 0.5, size=8).astype(np.float32)
    max_x = xv.max(axis=1, keepdims=True)
    max_x_full = np.broadcast_to(max_x, (B, T))
    # Solve `ov_all @ Wo = max_x_full[..., None] * w_target`
    w_tgt = rng.normal(0.0, 1.0, size=(8,))
    Wo = ly.ov[0, :, 2].astype(np.float64)  # [4, 8]
    # Project w_tgt into span(Wo) so exact linear bridge exists
    c_w, *_ = np.linalg.lstsq(Wo.T, w_tgt, rcond=None)
    ov_syn = max_x_full[..., None] * c_w[None, None, :]  # [B, T, 4]
    ki_max = _KernelInfo(expr=["at", "j", "x"], score_expr=["at", "j", "x"], kind="attend", k_streams=["x"])
    lc_ov = {
        "o": torch.as_tensor(ov_syn[:, :, None, :], dtype=torch.float32),
        "ov": torch.as_tensor(ov_syn, dtype=torch.float32),
    }
    banks, _ = _lift_btga_ov_groups(
        lst, 0, ly, lc_ov, {0: ki_max}, ledger, {"x": nr_x}, nr_x, vs, LedgerCfg(), x_tr=x[:vs],
    )
    assert len(banks) == 1, f"expected 1 consolidated whole-kernel bank, got {len(banks)}"
    assert len(banks[0]["ov_units"]) == 4
    assert banks[0]["kind"] == "real" and "whole-kernel" in banks[0]["note"]


# --- 5. Composite lifting generalizations --------------------------------------------------------

def test_composite_general_n_order_stats_modadd_dyck_kv_guarded() -> None:
    """Composite lifting covers n=2 & n>=8 order stats, uniform modadd, uniform-L1 dyck, and guarded kv_overflow."""
    # A. `_median_value_expr` exactness on n = 2, 5, 10
    for n_seq in (2, 5, 10):
        ex = decompile_composite._median_value_expr("x", n_seq)
        prog = shrdlu.parse_program(f"(hybrid (n {n_seq}) val (out real) (readout last) {shrdlu.format_expr(ex)})")
        x_m = torch.randn(16, n_seq, generator=torch.Generator().manual_seed(n_seq))
        got = shrdlu.eval_program(prog, x_m).value.data[:, -1].to(torch.float32)
        sx = x_m.sort(dim=1).values
        want = sx[:, n_seq // 2] if n_seq % 2 == 1 else 0.5 * (sx[:, n_seq // 2 - 1] + sx[:, n_seq // 2])
        assert torch.allclose(got, want, atol=1e-5)

    # B. `_is_lifted_prev1_key` on bare and guarded shifted keys
    assert decompile_composite._is_lifted_prev1_key(["prev", "in", 1])
    assert decompile_composite._is_lifted_prev1_key(["if", [">=", "in", 10], ["prev", "in", 1], 0])
    assert not decompile_composite._is_lifted_prev1_key(["prev", "in", 2])

    # C. `lift_composite_mlp_bank` for n=2 (2nd_argmax=argmin) and n=10 (2nd_argmax)
    for n_seq in (2, 10):
        lst = _make_listing(arch="hybrid", d=12, n_layers=2, n=n_seq, vocab=None, out=n_seq, readout="last", seed=n_seq)
        B = 128
        x = torch.randn(B, n_seq, generator=torch.Generator().manual_seed(n_seq + 10))
        xv = x.numpy().astype(np.float64)
        tgt = np.argsort(xv, axis=1)[:, n_seq - 2]  # 2nd largest (argmin for n=2)
        W_U = np.eye(n_seq, 12, dtype=np.float64)
        delta_tr = np.zeros((B, 1, 12), dtype=np.float64)
        delta_tr[np.arange(B), 0, tgt] = 5.0
        ledger = {"x": LedgerStream("x", "real", "x", np.zeros((B, n_seq, 12), dtype=np.float32), xv)}
        res = decompile_composite.lift_composite_mlp_bank(lst, delta_tr, W_U, ledger, B, 64)
        assert res is not None and res[1] == "int" and res[2] == n_seq

    # D. Uniform-pooling Fourier `modadd` (n=2, A0 uniform, partial-frequency r2_s > 0.72 with argmax < 0.92)
    p = 11
    lst_m = _make_listing(arch="btga", d=12, n_layers=2, n=2, vocab=p, out=p, readout="last", causal=False, pos_embed=True, seed=4)
    B = 128
    xm = torch.randint(0, p, (B, 2), generator=torch.Generator().manual_seed(55))
    ivm = xm.numpy()
    s_mod = (ivm[:, 0] + ivm[:, 1]) % p
    W_U_m = np.eye(p, 12, dtype=np.float64)
    # Single Fourier harmonic `cos(2*pi*(a+b)/p)` -> high r2_s (> 0.90) with low single-harmonic argmax acc (< 0.25)!
    ang = (2.0 * np.pi / p) * s_mod[:, None]
    k_vec = (2.0 * np.pi / p) * np.arange(p)[None, :]
    delta_m = np.zeros((B, 1, 12), dtype=np.float64)
    delta_m[:, 0, :p] = np.cos(ang - k_vec) + 0.3 * np.cos(2.0 * (ang - k_vec))
    A0_unif = np.full((B, 2, 2, 2), 0.5, dtype=np.float64)
    ledger_m = {"in": LedgerStream("in", "int", "in", np.zeros((B, 2, 12), dtype=np.float32), ivm.astype(np.float64), domain=p)}
    res_m = decompile_composite.lift_composite_mlp_bank(
        lst_m, delta_m, W_U_m, ledger_m, B, 64, l0_attn_mats=[A0_unif],
    )
    assert res_m is not None and res_m[0] == ["%", ["+", ["gather", "in", 0], "in"], p]

    # E. Uniform-L1 `dyck` (l0_bgdn_max_alpha = 1.0, exact causal uniform L1 attention)
    lst_d = _make_listing(arch="hybrid", d=6, n_layers=2, n=8, vocab=2, out=3, readout="all", causal=True, seed=8)
    xd = torch.randint(0, 2, (B, 8), generator=torch.Generator().manual_seed(77))
    ivd = xd.numpy()
    d_bal = np.cumsum(np.where(ivd == 0, 1, -1), axis=1)
    neg_ever = np.minimum.accumulate(d_bal, axis=1) < 0
    y_dyck = np.where(neg_ever, 0, np.where(d_bal == 0, 2, 1))
    W_U_d = np.eye(3, 6, dtype=np.float64)
    delta_d = np.zeros((B, 8, 6), dtype=np.float64)
    delta_d[np.arange(B)[:, None], np.arange(8)[None, :], y_dyck] = 4.0
    tril = np.tril(np.ones((8, 8), dtype=np.float64))
    A_unif_l1 = np.broadcast_to((tril / tril.sum(-1, keepdims=True))[None, None], (B, 2, 8, 8)).copy()
    ledger_d = {"in": LedgerStream("in", "int", "in", np.zeros((B, 8, 6), dtype=np.float32), ivd.astype(np.float64), domain=2)}
    res_d = decompile_composite.lift_composite_mlp_bank(
        lst_d, delta_d, W_U_d, ledger_d, B, 64, layer_attn_mats={1: A_unif_l1}, l0_bgdn_max_alpha=1.0,
    )
    assert res_d is not None and "uniform-L1" in res_d[3] and res_d[1] == "int" and res_d[2] == 3

    # F. Guarded shifted key `(if (>= in 10) (prev in 1) 0)` in `kv_overflow`
    lst_k = _make_listing(arch="hybrid", d=12, n_layers=2, n=11, vocab=20, out=10, readout="last", causal=True, seed=9)
    rng_k = np.random.default_rng(91)
    xk = np.zeros((B, 11), dtype=np.int64)
    yk = np.zeros((B,), dtype=np.int64)
    for b in range(B):
        ks = rng_k.integers(0, 10, size=5)
        vs_r = rng_k.integers(10, 20, size=5)
        qv = int(ks[rng_k.integers(0, 5)])
        xk[b, 0:10:2] = ks
        xk[b, 1:10:2] = vs_r
        xk[b, 10] = qv
        yk[b] = vs_r[int(np.where(ks == qv)[0][-1])] - 10
    W_U_k = np.eye(10, 12, dtype=np.float64)
    delta_k = np.zeros((B, 1, 12), dtype=np.float64)
    delta_k[np.arange(B), 0, yk] = 5.0
    prev1_k = np.concatenate([np.zeros((B, 1)), xk[:, :-1]], axis=1)
    guarded_sym = np.where(xk >= 10, prev1_k, 0.0)
    ledger_k = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, 11, 12), dtype=np.float32), xk.astype(np.float64), domain=20),
        "s0": LedgerStream(
            "s0", "int", ["if", [">=", "in", 10], ["prev", "in", 1], 0],
            np.zeros((B, 11, 12), dtype=np.float32), guarded_sym, domain=20,
        ),
    }
    res_k = decompile_composite.lift_composite_mlp_bank(lst_k, delta_k, W_U_k, ledger_k, B, 64)
    assert res_k is not None and "kv-lookup" in res_k[3] and "s0" in res_k[3]


# --- 6. Audit-Fix Lane 1B regression tests (env_tr, FM3, FM2 KV/median, joint bTGA, =~, gather, pre-norm clustering) ---

def test_cached_env_tr_types_nullable_and_fallback() -> None:
    """Task 1: `_build_ledger_env` + `_eval_expr_cached` match `_eval_expr_on_env` across all types & fall back safely."""
    lst = _make_listing(arch="btga", d=8, heads=2, head_dim=4, n_layers=2, n=6, vocab=5, out=6, causal=False, pos_embed=True, seed=10)
    B, T = 32, 6
    vs = 16
    x = torch.randint(0, 5, (B, T), generator=torch.Generator().manual_seed(101))
    iv = x.numpy().astype(np.float64)
    # Build streams of every type: int (nullable), bool, real, vec, plus a length-mismatched stream requiring fallback
    s_int_ex = ["if", ["<", "in", 3], "in", "'none"]
    s_bool_ex = ["=", "in", 1]
    s_real_ex = ["frac", ["=", "in", 1]]
    s_vec_ex = ["hist", "in"]
    s_short_ex = ["+", "in", 1]

    bindings = [
        ("s_int", s_int_ex),
        ("s_bool", s_bool_ex),
        ("s_real", s_real_ex),
        ("s_vec", s_vec_ex),
        ("s_short", s_short_ex),
    ]
    ledger: dict[str, LedgerStream] = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, T, 8), dtype=np.float32), iv, domain=5),
    }
    for nm, ex, knd, dom in (
        ("s_int", s_int_ex, "int", 5),
        ("s_bool", s_bool_ex, "bool", 2),
        ("s_real", s_real_ex, "real", None),
        ("s_vec", s_vec_ex, "vec", 5),
    ):
        sv = _eval_expr_on_env(lst, ex, x, [])
        assert sv is not None
        ledger[nm] = LedgerStream(
            nm, knd, ex, np.zeros((B, T, 8), dtype=np.float32),
            sv.data.numpy().astype(np.float64), domain=dom,
            is_none=None if sv.is_none is None else sv.is_none.numpy(),
        )
    # Intentionally length-mismatched (Tq=1 != T=6) so `_build_ledger_env` omits it and `_eval_expr_cached` falls back!
    ledger["s_short"] = LedgerStream(
        "s_short", "int", s_short_ex, np.zeros((B, 1, 8), dtype=np.float32),
        (iv[:, -1:] + 1), domain=6,
    )

    env_tr = decompile_composite._build_ledger_env(ledger, x[:vs], vs)
    assert set(env_tr.keys()) == {"s_int", "s_bool", "s_real", "s_vec"}
    assert env_tr["s_int"].is_none is not None

    for cand in (
        ["gather", "in", "s_int", "'none"],
        ["if", "s_bool", "s_real", 0.0],
        ["ref", "s_vec", "in"],
        ["+", "s_short", 1],  # triggers fallback to `bindings`
    ):
        sv_fast = decompile_composite._eval_expr_cached(lst, cand, x[:vs], bindings, env_tr)
        sv_slow = _eval_expr_on_env(lst, cand, x[:vs], bindings)
        assert sv_fast is not None and sv_slow is not None
        assert torch.allclose(sv_fast.data.double(), sv_slow.data.double(), atol=1e-6)
        if sv_slow.is_none is not None:
            assert sv_fast.is_none is not None and torch.equal(sv_fast.is_none, sv_slow.is_none)


def test_btga_whole_kernel_fm3_l0_guard_and_subhead_gate_preservation() -> None:
    """Task 2: Whole-kernel `wu_r2_w` is restricted to `l == L - 1` and distinct verified gate clusters stay separate."""
    B, T = 96, 6
    vs = B // 2
    rng = np.random.default_rng(123)

    # Part A: At l == 0 of a 2-layer out == 1 model, dim 0 matches `mean(x)` along `W_U`,
    # while dims 1..7 carry unrelated random signal (so full-d r2_w < 0.25). Must NOT consolidate at l=0,
    # MUST consolidate at l = L - 1 = 1!
    lst = _make_listing(arch="btga", d=8, heads=1, head_dim=4, n_layers=2, n=T, vocab=None, out=1, causal=False, pos_embed=True, seed=12)
    lst.reads = np.zeros((1, 8), dtype=np.float32)
    lst.reads[0, 0] = 1.0  # W_U only reads dim 0
    x = torch.randn(B, T, generator=torch.Generator().manual_seed(124))
    xv = x.numpy().astype(np.float64)
    mean_x = np.broadcast_to(xv.mean(axis=1, keepdims=True), (B, T))
    nr_x = np.zeros((vs, T, 8), dtype=np.float64)
    nr_x[:, :, 0] = xv[:vs]
    ledger_x = {
        "x": LedgerStream("x", "real", "x", np.zeros((B, T, 8), dtype=np.float32), xv),
        "one": LedgerStream("one", "real", 1, np.zeros((B, T, 8), dtype=np.float32), np.ones((B, T))),
    }
    ki_u = _KernelInfo(expr="uniform", score_expr=0, kind="uniform")
    for ly in lst.layers:
        ly.ov.fill(0.0)
        for c in range(4):
            ly.ov[0, c, 0] = rng.normal(0.0, 2.0, size=8).astype(np.float32)  # heterogeneous gates
            ly.ov[0, c, 1, 0] = 1.0
            ly.ov[0, c, 2, c] = 1.0  # unit c writes to dim c
    ov_syn = np.zeros((B, T, 4), dtype=np.float32)
    ov_syn[:, :, 0] = mean_x  # dim 0 = mean(x) -> wu_r2 = 1.0
    ov_syn[:, :, 1:4] = rng.normal(0.0, 3.0, size=(B, T, 3)).astype(np.float32)  # dims 1..3 unrelated -> full-d r2 < 0.2
    lc = {"o": torch.as_tensor(ov_syn[:, :, None, :]), "ov": torch.as_tensor(ov_syn)}

    banks_l0, _ = _lift_btga_ov_groups(lst, 0, lst.layers[0], lc, {0: ki_u}, ledger_x, {"x": nr_x}, nr_x, vs, LedgerCfg(), x_tr=x[:vs])
    assert not any("whole-kernel" in bk["note"] for bk in banks_l0), f"l=0 should not use scalar W_U shortcut: {banks_l0}"
    banks_l1, _ = _lift_btga_ov_groups(lst, 1, lst.layers[1], lc, {0: ki_u}, ledger_x, {"x": nr_x}, nr_x, vs, LedgerCfg(), x_tr=x[:vs])
    assert len(banks_l1) == 1 and "whole-kernel" in banks_l1[0]["note"]

    # Part B: Distinct verified gate clusters under one shared `uniform` kernel MUST remain separate (cures FM3!)
    lst_b = _make_listing(arch="btga", d=8, heads=1, head_dim=4, n_layers=2, n=T, vocab=3, out=3, causal=False, pos_embed=True, seed=13)
    ly_b = lst_b.layers[0]
    ly_b.ov.fill(0.0)
    xb = torch.randint(0, 3, (B, T), generator=torch.Generator().manual_seed(131))
    ivb = xb.numpy()
    nr_in = np.zeros((vs, T, 8), dtype=np.float64)
    nr_in[:, :, :3] = np.eye(3)[ivb[:vs]]
    # Units 0, 1: gate on `(= in 0)`, value `(= in 0)` -> `(if (= in 0) (frac (= in 0)) 0.0)`
    # Units 2, 3: gate on `(= in 1)`, value `(= in 1)` -> `(if (= in 1) (frac (= in 1)) 0.0)`
    for c in (0, 1):
        ly_b.ov[0, c, 0, 0] = 8.0
        ly_b.ov[0, c, 0, 1:3] = -8.0
        ly_b.ov[0, c, 1, 0] = 1.0
        ly_b.ov[0, c, 2, c] = 1.0
    for c in (2, 3):
        ly_b.ov[0, c, 0, 1] = 8.0
        ly_b.ov[0, c, 0, [0, 2]] = -8.0
        ly_b.ov[0, c, 1, 1] = 1.0
        ly_b.ov[0, c, 2, c] = 1.0
    frac0 = np.broadcast_to((ivb == 0).mean(axis=1, keepdims=True), (B, T))
    frac1 = np.broadcast_to((ivb == 1).mean(axis=1, keepdims=True), (B, T))
    ov_b = np.zeros((B, T, 4), dtype=np.float32)
    ov_b[:, :, 0] = np.where(ivb == 0, frac0, 0.0)
    ov_b[:, :, 1] = np.where(ivb == 0, frac0, 0.0)
    ov_b[:, :, 2] = np.where(ivb == 1, frac1, 0.0)
    ov_b[:, :, 3] = np.where(ivb == 1, frac1, 0.0)
    o_b = np.zeros((B, T, 1, 4), dtype=np.float32)
    o_b[:, :, 0, 0:2] = frac0[..., None]
    o_b[:, :, 0, 2:4] = frac1[..., None]
    ledger_b = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, T, 8), dtype=np.float32), ivb.astype(np.float64), domain=3),
        "one": LedgerStream("one", "real", 1, np.zeros((B, T, 8), dtype=np.float32), np.ones((B, T))),
    }
    lc_b = {"o": torch.as_tensor(o_b), "ov": torch.as_tensor(ov_b)}
    banks_b, _ = _lift_btga_ov_groups(lst_b, 0, ly_b, lc_b, {0: ki_u}, ledger_b, {"in": nr_in}, nr_in, vs, LedgerCfg(), x_tr=xb[:vs])
    nonhole_exprs = {shrdlu.format_expr(bk["expr"]) for bk in banks_b if bk["kind"] != "hole"}
    assert len(nonhole_exprs) == 2, f"expected 2 distinct sub-head gate circuits preserved, got {nonhole_exprs}"


def test_kv_write_inference_even_length_and_sparse_beta() -> None:
    """Task 3: KV lifting derives write predicate from sparse `beta` / domain split on EVEN `T = 8` (no `T % 2 == 1`!)."""
    # Even T = 8 with non-even/odd layout: [k0, v0, k_filler, k1, v1, k2, v2, q]
    # Value tokens (>= 4) sit at positions {1, 4, 6} (NOT 1::2!)
    B, T = 128, 8
    vs = B // 2
    rng = np.random.default_rng(202)
    x_np = np.zeros((B, T), dtype=np.int64)
    y_np = np.zeros((B,), dtype=np.int64)
    for b in range(B):
        ks = rng.integers(0, 4, size=3)
        vs_r = rng.integers(4, 8, size=3)
        filler = int(rng.integers(0, 4))
        q_val = int(ks[rng.integers(0, 3)])
        x_np[b] = [ks[0], vs_r[0], filler, ks[1], vs_r[1], ks[2], vs_r[2], q_val]
        last_idx = int(np.where(ks == q_val)[0][-1])
        y_np[b] = vs_r[last_idx] - 4
    x = torch.as_tensor(x_np)

    # A. bGDN joint lifting with sparse write-gate `beta = 1.0` on value tokens (`in >= 4`, frac = 3/8 = 0.375)
    lst = _make_listing(arch="hybrid", d=8, heads=2, head_dim=4, n_layers=2, n=T, vocab=8, out=4, readout="last", seed=20)
    beta_sparse = np.where(x_np >= 4, 1.0, 0.05).astype(np.float32)
    beta_t = np.stack([beta_sparse, beta_sparse], axis=-1)  # [B, T, 2]
    k_orth = np.zeros((B, T, 2, 4), dtype=np.float32)
    for t in range(T):
        k_orth[:, t, :, t % 4] = 1.0
    W_val = rng.normal(0.0, 1.0, size=(4, 8))
    d0 = np.zeros((B, T, 8), dtype=np.float64)
    d1 = np.zeros((B, T, 8), dtype=np.float64)
    m0 = x_np[:, -1] < 2
    d0[m0, -1] = W_val[y_np[m0]]
    d1[~m0, -1] = W_val[y_np[~m0]]
    l_cache = {
        "alpha": torch.ones((B, T, 2)),
        "beta": torch.as_tensor(beta_t),
        "k": torch.as_tensor(k_orth),
        "o": torch.zeros((B, T, 2, 4)),
    }
    ledger = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, T, 8), dtype=np.float32), x_np.astype(np.float64), domain=8),
    }
    hole_heads = [{"h": 0, "cols": [0, 1, 2, 3], "delta": d0}, {"h": 1, "cols": [0, 1, 2, 3], "delta": d1}]
    res = _try_lift_bgdn_layer_joint(lst, 0, lst.layers[0], l_cache, hole_heads, ledger, x[:vs], vs, LedgerCfg())
    assert res is not None and res[0] == ["dict-lookup", ["if", [">=", "in", 4], ["prev", "in", 1], "'none"], "in", "in", "'none"]
    assert "beta-gate" in res[3]

    # B. `composite.py` `lift_composite_mlp_bank` on the SAME even-length T = 8 non-even/odd sequence!
    W_U = np.eye(4, 8, dtype=np.float64)
    delta_mlp = np.zeros((vs, 1, 8), dtype=np.float64)
    delta_mlp[np.arange(vs), 0, y_np[:vs]] = 5.0
    prev1 = np.concatenate([np.zeros((B, 1)), x_np[:, :-1]], axis=1).astype(np.float64)
    ledger_m = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, T, 8), dtype=np.float32), x_np.astype(np.float64), domain=8),
        "s0": LedgerStream("s0", "int", ["prev", "in", 1], np.zeros((B, T, 8), dtype=np.float32), prev1, domain=8),
    }
    res_m = decompile_composite.lift_composite_mlp_bank(lst, delta_mlp, W_U, ledger_m, vs, 64)
    assert res_m is not None and "kv-lookup" in res_m[3]


def test_median_o1_order_statistic_no_peel_chain() -> None:
    """Task 4: `_median_value_expr` and `_kth_largest_score_expr` are exact, lint-clean, and `O(1)` AST size."""
    sizes_even: list[int] = []
    sizes_odd: list[int] = []
    for n_seq in (4, 5, 6, 7, 8, 10, 16):
        x = torch.randn(24, n_seq, generator=torch.Generator().manual_seed(300 + n_seq))
        # Also verify exact handling of tied values
        x[0, 1] = x[0, 0]
        sx = x.sort(dim=1).values
        want = sx[:, n_seq // 2] if n_seq % 2 == 1 else 0.5 * (sx[:, n_seq // 2 - 1] + sx[:, n_seq // 2])
        for bidir, hdr in (
            (False, f"(hybrid (n {n_seq}) val (out real) (readout last) {{body}})"),
            (True, f"(btga (n {n_seq}) val (out real) (readout last) bidirectional {{body}})"),
        ):
            ex = decompile_composite._median_value_expr("x", n_seq, bidirectional=bidir)
            s_ex = shrdlu.format_expr(ex)
            assert "_m1" not in s_ex and "_m2" not in s_ex, f"FM2 O(n) peel chain still present: {s_ex}"
            prog = shrdlu.parse_program(hdr.format(body=s_ex))
            assert shrdlu.check_program(prog) == []
            assert shrdlu_opt.lint_shrdlu(prog) == []
            got = shrdlu.eval_program(prog, x).value.data[:, -1].to(torch.float32)
            assert torch.allclose(got, want, atol=1e-5)
            if not bidir:
                (sizes_odd if n_seq % 2 == 1 else sizes_even).append(len(s_ex))
    # Constant O(1) AST size independent of `n` (digits in literal `k` grow at most O(log n))
    assert max(sizes_odd) - min(sizes_odd) <= 2
    assert max(sizes_even) - min(sizes_even) <= 4

    # Tie-exactness for `n = 3` median AND `k = 2` order statistic on `[5, 5, 3]` and `[5, 5, 5]`
    x_ties = torch.tensor(
        [[5.0, 5.0, 3.0], [5.0, 5.0, 5.0], [3.0, 5.0, 5.0], [5.0, 3.0, 5.0], [1.0, 4.0, 2.0]],
        dtype=torch.float32,
    )
    want_ties = torch.tensor([5.0, 5.0, 5.0, 5.0, 2.0], dtype=torch.float32)
    for bidir, hdr in (
        (False, "(hybrid (n 3) val (out real) (readout last) {body})"),
        (True, "(btga (n 3) val (out real) (readout last) bidirectional {body})"),
    ):
        ex_m3 = decompile_composite._median_value_expr("x", 3, bidirectional=bidir)
        prog_m3 = shrdlu.parse_program(hdr.format(body=shrdlu.format_expr(ex_m3)))
        assert shrdlu.check_program(prog_m3) == []
        assert shrdlu_opt.lint_shrdlu(prog_m3) == []
        got_m3 = shrdlu.eval_program(prog_m3, x_ties).value.data[:, -1].to(torch.float32)
        assert torch.allclose(got_m3, want_ties, atol=1e-5), f"n=3 median (bidir={bidir}) got {got_m3} != {want_ties}"

        sc_k2 = decompile_composite._kth_largest_score_expr("x", 2, bidirectional=bidir)
        ex_k2 = ["attend", ["j"], sc_k2, ["at", "j", "x"]]
        prog_k2 = shrdlu.parse_program(hdr.format(body=shrdlu.format_expr(ex_k2)))
        assert shrdlu.check_program(prog_k2) == []
        assert shrdlu_opt.lint_shrdlu(prog_k2) == []
        got_k2 = shrdlu.eval_program(prog_k2, x_ties).value.data[:, -1].to(torch.float32)
        assert torch.allclose(got_k2, want_ties, atol=1e-5), f"k=2 order stat (bidir={bidir}) got {got_k2} != {want_ties}"


def test_btga_layer_joint_kv_modadd_and_rotate() -> None:
    """Task 5A: `_try_lift_btga_layer_joint` lifts multi-head key-split KV, Fourier modadd, and shift-split rotate."""
    rng = np.random.default_rng(404)
    B = 128
    vs = B // 2

    # A. Shift-partitioned multi-head `rotate` (`n = 6`, shift `s0` split across 2 hole heads)
    T = 6
    lst_r = _make_listing(arch="btga", d=8, heads=2, head_dim=4, n_layers=2, n=T, vocab=6, out=6, readout="all", causal=False, pos_embed=True, seed=41)
    xr = torch.randint(0, 6, (B, T), generator=torch.Generator().manual_seed(411))
    ivr = xr.numpy()
    sh = np.broadcast_to(ivr[:, 0:1], (B, T))
    rot_y = np.take_along_axis(ivr, (np.arange(T)[None, :] + sh) % T, axis=1)
    W_emb = rng.normal(0.0, 1.0, size=(6, 8))
    ov_r = np.zeros((B, T, 8), dtype=np.float32)
    lst_r.layers[1].ov.fill(0.0)
    for c in range(4):
        lst_r.layers[1].ov[0, c, 2, c] = 1.0
        lst_r.layers[1].ov[1, c, 2, c + 4] = 1.0
    m_sh = ivr[:, 0] < 3
    tgt_r = W_emb[rot_y]  # [B, T, 8]
    ov_r[m_sh, :, :4] = tgt_r[m_sh, :, :4]
    ov_r[m_sh, :, 4:] = tgt_r[m_sh, :, 4:]
    ov_r[~m_sh, :, :4] = tgt_r[~m_sh, :, :4]
    ov_r[~m_sh, :, 4:] = tgt_r[~m_sh, :, 4:]
    # Split shift responsibility: h0 writes dims 0..3, h1 writes dims 4..7 (neither alone covers all 8 dims!)
    pos_sym = np.broadcast_to(np.arange(T, dtype=np.float64)[None, :], (B, T)).copy()
    ledger_r = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, T, 8), dtype=np.float32), ivr.astype(np.float64), domain=6),
        "pos": LedgerStream("pos", "int", "pos", np.zeros((B, T, 8), dtype=np.float32), pos_sym, domain=T, is_pos=True, is_pos_clock=True),
        "s0": LedgerStream("s0", "int", ["gather", "in", 0], np.zeros((B, T, 8), dtype=np.float32), sh.astype(np.float64), domain=6),
    }
    lc_r = {"ov": torch.as_tensor(ov_r), "o": torch.zeros((B, T, 2, 4))}
    pooled_u = [(0, c) for c in range(4)] + [(1, c) for c in range(4)]
    res_r = _try_lift_btga_layer_joint(lst_r, 1, lst_r.layers[1], lc_r, {}, pooled_u, ledger_r, xr[:vs], vs, LedgerCfg())
    assert res_r is not None and "rotate" in res_r[3] and res_r[0] == ["gather", "in", ["%", ["+", "pos", "s0"], "n"]]

    # B. Summed multi-head Fourier `modadd` (`p = 11`)
    p = 11
    lst_m = _make_listing(arch="btga", d=12, heads=2, head_dim=4, n_layers=2, n=2, vocab=p, out=p, readout="last", causal=False, pos_embed=True, seed=42)
    xm = torch.randint(0, p, (B, 2), generator=torch.Generator().manual_seed(422))
    ivm = xm.numpy()
    s_mod = (ivm[:, 0] + ivm[:, 1]) % p
    ang = (2.0 * np.pi / p) * s_mod
    lst_m.layers[1].ov.fill(0.0)
    for c in range(4):
        lst_m.layers[1].ov[0, c, 2, c] = 1.0
        lst_m.layers[1].ov[1, c, 2, c + 4] = 1.0
    ov_m = np.zeros((B, 1, 8), dtype=np.float32)
    ov_m[:, 0, 0] = np.cos(ang)
    ov_m[:, 0, 1] = np.sin(ang)
    ov_m[:, 0, 4] = np.cos(2.0 * ang)
    ov_m[:, 0, 5] = np.sin(2.0 * ang)
    ledger_m = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, 2, 12), dtype=np.float32), ivm.astype(np.float64), domain=p),
        "pos": LedgerStream("pos", "int", "pos", np.zeros((B, 2, 12), dtype=np.float32), np.broadcast_to(np.arange(2, dtype=np.float64)[None, :], (B, 2)), domain=2, is_pos=True, is_pos_clock=True),
    }
    lc_m = {"ov": torch.as_tensor(ov_m), "o": torch.zeros((B, 1, 2, 4))}
    res_m = _try_lift_btga_layer_joint(lst_m, 1, lst_m.layers[1], lc_m, {}, pooled_u, ledger_m, xm[:vs], vs, LedgerCfg())
    assert res_m is not None and res_m[0] == ["%", ["+", ["gather", "in", 0], "in"], p]


def test_btga_continuous_to_discrete_approx_eq_and_nullable_multihop_gather() -> None:
    """Task 5B: `(=~ (at j real_stream) int_or_pos)` and multi-hop nullable `(gather val ptr 'none)` across L >= 2."""
    B, T = 96, 6
    vs = B // 2

    # A. Continuous count stream `s0` matching `pos + 1` via `=~` (`kth_one`-like)
    lst = _make_listing(arch="btga", d=8, heads=1, head_dim=4, n_layers=2, n=T, vocab=2, out=T, readout="all", causal=False, pos_embed=True, seed=51)
    ly = lst.layers[1]
    ly.q.fill(0.0)
    ly.k.fill(0.0)
    ly.q[0, :3, 0] = 1.0  # reads pos (dim 0)
    ly.k[0, :3, 1] = 1.0  # reads s0 (dim 1)
    ly.B[0] = np.eye(4, dtype=np.float32)

    x = torch.randint(0, 2, (B, T), generator=torch.Generator().manual_seed(511))
    iv = x.numpy()
    pos_sym = np.broadcast_to(np.arange(T, dtype=np.float64)[None, :], (B, T)).copy()
    pc_real = np.cumsum(iv == 1, axis=1).astype(np.float64) + 0.05  # continuous real prefix count
    # Build exact rank-3 sharp bilinear score `S_ij = -8.0 * (pc_j - (pos_i + 1))^2`
    u_q = pos_sym + 1.0
    v_k = pc_real
    q_act = np.zeros((B, T, 1, 4), dtype=np.float32)
    k_act = np.zeros((B, T, 1, 4), dtype=np.float32)
    q_act[:, :, 0, 0] = -8.0 * (u_q ** 2)
    k_act[:, :, 0, 0] = 1.0
    q_act[:, :, 0, 1] = 16.0 * u_q
    k_act[:, :, 0, 1] = v_k
    q_act[:, :, 0, 2] = 1.0
    k_act[:, :, 0, 2] = -8.0 * (v_k ** 2)
    S = np.matmul(q_act[:, :, 0], np.swapaxes(k_act[:, :, 0], -1, -2)) / 2.0
    S_sh = S - S.max(axis=-1, keepdims=True)
    A = np.exp(S_sh) / np.exp(S_sh).sum(axis=-1, keepdims=True)

    nr_pos = np.zeros((vs, T, 8), dtype=np.float64)
    nr_pos[:, :, 0] = pos_sym[:vs]
    nr_s0 = np.zeros((vs, T, 8), dtype=np.float64)
    nr_s0[:, :, 1] = pc_real[:vs]
    nr_tot = nr_pos + nr_s0
    ledger = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, T, 8), dtype=np.float32), iv.astype(np.float64), domain=2),
        "pos": LedgerStream("pos", "int", "pos", np.zeros((B, T, 8), dtype=np.float32), pos_sym, domain=T, is_pos=True, is_pos_clock=True),
        "s0": LedgerStream("s0", "real", ["real", ["prefix-count", ["=", "in", 1]]], np.zeros((B, T, 8), dtype=np.float32), pc_real),
        "one": LedgerStream("one", "real", 1, np.zeros((B, T, 8), dtype=np.float32), np.ones((B, T))),
    }
    lc = {"A": torch.as_tensor(A[:, None, :, :]), "q": torch.as_tensor(q_act), "k": torch.as_tensor(k_act)}
    ki = _factor_btga_head_kernel(lst, 1, 0, ly, lc, ledger, {"pos": nr_pos, "s0": nr_s0}, nr_tot, vs, LedgerCfg())
    assert not ki.is_hole and isinstance(ki.score_expr, list) and ki.score_expr[0] == "=~"
    assert ki.score_expr == ["=~", ["at", "j", "s0"], ["+", "pos", 1]]

    # B. Multi-hop pointer doubling `(gather s1 s1 'none)` on a NULLABLE lifted pointer stream at l = 2 (depth L = 3)
    lst_h = _make_listing(arch="btga", d=8, heads=1, head_dim=4, n_layers=3, n=T, vocab=T + 1, out=T + 1, readout="all", causal=False, pos_embed=True, seed=52)
    ly_h = lst_h.layers[2]
    xh = torch.randint(0, T + 1, (B, T), generator=torch.Generator().manual_seed(522))
    ivh = xh.numpy()
    # Nullable pointer `s1 = (if (< in T) (gather in in 'none) 'none)` where token `T` means `'none`!
    s1_none = ivh >= T
    s1_idx = np.clip(ivh, 0, T - 1)
    s1_val = np.take_along_axis(ivh, s1_idx, axis=1)
    s1_none = s1_none | (s1_val >= T)
    s1_val = np.where(s1_none, 0, s1_val)
    # Build sharp pointer-gather attention `A_h` routing query `i -> j = s1_val[b, i]` on non-none rows
    A_ptr = np.full((B, T, T), 1.0 / T, dtype=np.float32)
    for b in range(B):
        for i in range(T):
            if not s1_none[b, i]:
                A_ptr[b, i, :] = 0.005
                A_ptr[b, i, int(s1_val[b, i])] = 1.0 - 0.005 * (T - 1)
    # Force Q/K per-group factoring to fail (pointing to an L0 hole) so `_try_pointer_gather_kernel` triggers!
    ly_h.q.fill(0.0)
    ly_h.k.fill(0.0)
    ly_h.q[0, :, 7] = 1.0
    ly_h.k[0, :, 7] = 1.0
    nr_hole = np.zeros((vs, T, 8), dtype=np.float64)
    nr_hole[:, :, 7] = np.random.default_rng(53).normal(size=(vs, T))
    ledger_h = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, T, 8), dtype=np.float32), ivh.astype(np.float64), domain=T + 1),
        "pos": LedgerStream("pos", "int", "pos", np.zeros((B, T, 8), dtype=np.float32), pos_sym, domain=T, is_pos=True, is_pos_clock=True),
        "s_h": LedgerStream("s_h", "real", ["?", ["from", "in"], ["type", "real"]], np.zeros((B, T, 8), dtype=np.float32), np.zeros((B, T)), is_hole=True),
        "s1": LedgerStream("s1", "int", ["if", ["<", "in", T], ["gather", "in", "in", "'none"], "'none"], np.zeros((B, T, 8), dtype=np.float32), s1_val.astype(np.float64), domain=T + 1, is_none=s1_none),
        "one": LedgerStream("one", "real", 1, np.zeros((B, T, 8), dtype=np.float32), np.ones((B, T))),
    }
    lc_h = {
        "A": torch.as_tensor(A_ptr[:, None, :, :]),
        "q": torch.randn((B, T, 1, 4)),
        "k": torch.randn((B, T, 1, 4)),
    }
    ki_ptr = _factor_btga_head_kernel(lst_h, 2, 0, ly_h, lc_h, ledger_h, {"s_h": nr_hole}, nr_hole, vs, LedgerCfg())
    assert not ki_ptr.is_hole and "pointer-gather" in ki_ptr.notes
    # Now lift OV units writing pointer-doubled `(gather s1 s1 'none)`!
    s2_val = np.take_along_axis(s1_val, np.clip(s1_val, 0, T - 1), axis=1)
    s2_none = s1_none | np.take_along_axis(s1_none, np.clip(s1_val, 0, T - 1), axis=1)
    s2_oh = np.where(s2_none[..., None], 0.0, np.eye(T + 1)[np.clip(s2_val, 0, T)])
    s2_feats = np.concatenate([s2_oh, s2_none.astype(np.float64)[..., None]], axis=-1)  # [B, T, 8]
    W_map = np.random.default_rng(54).normal(0.0, 1.0, size=(8, 4))
    ov_ptr = (s2_feats @ W_map).astype(np.float32)
    ly_h.ov.fill(0.0)
    for c in range(4):
        ly_h.ov[0, c, 2, c] = 1.0
    lc_h["o"] = torch.as_tensor(ov_ptr[:, :, None, :])
    lc_h["ov"] = torch.as_tensor(ov_ptr)
    banks_ptr, _ = _lift_btga_ov_groups(lst_h, 2, ly_h, lc_h, {0: ki_ptr}, ledger_h, {"s_h": nr_hole}, nr_hole, vs, LedgerCfg(), x_tr=xh[:vs])
    assert len(banks_ptr) == 1 and banks_ptr[0]["expr"] == ["gather", "s1", "s1", "'none"]


def test_bgdn_prenorm_subchannel_clustering_multiplexed_head() -> None:
    """Task 5C: Pre-norm sub-channel clustering separates a multiplexed bGDN head (`max-of` + `step-index`)."""
    lst = _make_listing(arch="hybrid", d=8, heads=1, head_dim=4, n_layers=2, n=8, vocab=None, out=1, readout="all", causal=True, seed=61)
    ly = lst.layers[0]
    ly.ov.fill(0.0)
    for c in range(4):
        ly.ov[0, c, 1, 0] = 1.0
        ly.ov[0, c, 2, c] = 1.0
        ly.v_conv[0, c] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    B, T = 96, 8
    vs = B // 2
    x = torch.randn(B, T, generator=torch.Generator().manual_seed(611))
    xv = x.numpy().astype(np.float64)
    rmax = np.maximum.accumulate(xv, axis=1)
    step = np.broadcast_to(np.arange(T, dtype=np.float64)[None, :], (B, T))
    # Pre-norm `out_raw`: channels 0, 1 carry running max `max-of(x)`, channels 2, 3 carry `step-index`!
    out_raw = np.zeros((B, T, 1, 4), dtype=np.float64)
    out_raw[:, :, 0, 0] = 5.0 * rmax
    out_raw[:, :, 0, 1] = -3.0 * rmax + 1.0
    out_raw[:, :, 0, 2] = 0.5 * step + 0.1
    out_raw[:, :, 0, 3] = -0.4 * step + 2.0
    # Post-RMSNorm_D `o_h` couples channels 0..3 via shared norm so post-norm `pos_R2` on channels 2,3 is degraded!
    rms = np.sqrt(np.mean(out_raw ** 2, axis=-1, keepdims=True) + 1e-6)
    o_norm = (out_raw / rms).astype(np.float32)
    # Confirm post-norm `pos_R2` on channels 2, 3 is genuinely corrupted (< 0.82)
    for c in (2, 3):
        oc = o_norm[:vs, :, 0, c]
        pm = oc.mean(axis=0, keepdims=True)
        assert float(np.var(pm) / (np.var(pm) + np.mean((oc - pm) ** 2) + 1e-12)) < 0.82

    nr_x = np.zeros((vs, T, 8), dtype=np.float64)
    nr_x[:, :, 0] = xv[:vs]
    ledger = {
        "x": LedgerStream("x", "real", "x", np.zeros((B, T, 8), dtype=np.float32), xv),
        "one": LedgerStream("one", "real", 1, np.zeros((B, T, 8), dtype=np.float32), np.ones((B, T))),
    }
    l_cache = {
        "alpha": torch.full((B, T, 1), 0.98),
        "beta": torch.full((B, T, 1), 0.25),
        "k": torch.ones((B, T, 1, 4)) / 2.0,
        "q": torch.ones((B, T, 1, 4)) / 2.0,
        "o": torch.as_tensor(o_norm),
        "out_raw": torch.as_tensor(out_raw.astype(np.float32)),
        "ov": torch.as_tensor(o_norm.reshape(B, T, 4)),
    }
    res = _try_lift_bgdn_head(lst, 0, 0, ly, l_cache, ledger, {"x": nr_x}, nr_x, x[:vs], vs, LedgerCfg())
    lifted_by_cols = {tuple(sorted(r[3])): shrdlu.format_expr(r[0]) for r in res}
    assert (0, 1) in lifted_by_cols and "max-of" in lifted_by_cols[(0, 1)], f"expected max-of on (0,1), got {lifted_by_cols}"
    assert (2, 3) in lifted_by_cols and "step-index" in lifted_by_cols[(2, 3)], f"expected step-index on (2,3), got {lifted_by_cols}"


# --- 6b. Wave 2B [Z4a / Z4b / Z4c] regression tests ----------------------------------------------

def test_btga_score_surface_anova_pos_plus_key_and_ov_lift() -> None:
    """[Z4a]: Exact zero-parameter ANOVA recovers mixed `pos + key` kernels and lifts OV count/attend."""
    B, T = 96, 8
    vs = B // 2
    x = torch.randint(0, 2, (B, T), generator=torch.Generator().manual_seed(701))
    iv = x.numpy()
    pos_sym = np.broadcast_to(np.arange(T, dtype=np.float64)[None, :], (B, T)).copy()

    # A. Bidirectional APE `btga` (`kth_one`-style): `S_ij = 5*(j <= i) + 5*(in_j == 1)`
    #    Mixed inside a single `(pos, pos)`-attributed Q/K block (so pure-pos `r2_pos ≈ 0.44 < 0.90`
    #    and pure-in both fail, while exact zero-parameter ANOVA achieves `r2_anova > 0.98`!).
    D_h = T + 1
    lst = _make_listing(
        arch="btga", d=12, heads=1, head_dim=D_h, n_layers=2, n=T, vocab=2, out=T + 1,
        readout="all", causal=False, pos_embed=True, seed=71,
    )
    ly = lst.layers[0]
    ly.q.fill(0.0)
    ly.k.fill(0.0)
    ly.B[0] = np.eye(D_h, dtype=np.float32)
    # Attribute all active Q and K channels to `pos` (dim 0..T-1) so `(pos, pos)` holds the mixed score
    for t_i in range(T):
        ly.q[0, t_i, t_i] = 1.0
        ly.k[0, t_i, t_i] = 1.0
    ly.q[0, T, 0] = 1.0
    ly.k[0, T, 0] = 1.0

    # Exact rank-(T+1) realization of `S_ij = 5*(j <= i) + 5*(in_j == 1)`:
    # channels 0..T-1 realize `5 * 1[j <= i]` via step indicator on query and one-hot on key;
    # channel T realizes `5 * 1[in_j == 1]` with constant query 1.
    scale = float(np.sqrt(D_h))
    q_act = np.zeros((B, T, 1, D_h), dtype=np.float32)
    k_act = np.zeros((B, T, 1, D_h), dtype=np.float32)
    for i_p in range(T):
        q_act[:, i_p, 0, : i_p + 1] = 5.0 * scale
        k_act[:, i_p, 0, i_p] = 1.0
    q_act[:, :, 0, T] = 5.0 * scale
    k_act[:, :, 0, T] = (iv == 1).astype(np.float32)

    S = np.matmul(q_act[:, :, 0], np.swapaxes(k_act[:, :, 0], -1, -2)) / scale
    S_sh = S - S.max(axis=-1, keepdims=True)
    A = np.exp(S_sh) / np.exp(S_sh).sum(axis=-1, keepdims=True)

    nr_pos = np.zeros((vs, T, 12), dtype=np.float64)
    nr_pos[:, :, :T] = np.eye(T)[np.arange(T)][None]
    nr_in = np.zeros((vs, T, 12), dtype=np.float64)
    nr_in[:, :, T : T + 2] = np.eye(2)[iv[:vs]]
    nr_tot = nr_pos + nr_in
    ledger = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, T, 12), dtype=np.float32), iv.astype(np.float64), domain=2),
        "pos": LedgerStream("pos", "int", "pos", np.zeros((B, T, 12), dtype=np.float32), pos_sym, domain=T, is_pos=True, is_pos_clock=True),
        "one": LedgerStream("one", "real", 1, np.zeros((B, T, 12), dtype=np.float32), np.ones((B, T))),
    }
    lc = {"A": torch.as_tensor(A[:, None]), "q": torch.as_tensor(q_act), "k": torch.as_tensor(k_act)}
    ki = _factor_btga_head_kernel(lst, 0, 0, ly, lc, ledger, {"pos": nr_pos, "in": nr_in}, nr_tot, vs, LedgerCfg())
    assert not ki.is_hole, f"expected ANOVA pos+key lift, got hole: {ki.notes}"
    sc_fmt = shrdlu.format_expr(ki.score_expr)
    assert "(<= (at j pos) pos)" in sc_fmt and "(= (at j in) 1)" in sc_fmt, f"unexpected score expr: {sc_fmt}"

    # Verify OV lifting under this combined kernel recovers causal matching-key count (arch-legal on btga!)
    ly.ov.fill(0.0)
    rng = np.random.default_rng(72)
    for c in range(4):
        ly.ov[0, c, 0] = rng.normal(0.0, 2.0, size=12).astype(np.float32)
        ly.ov[0, c, 1, T : T + 2] = 1.0
        ly.ov[0, c, 2, c] = 1.0
    pc_1 = np.cumsum(iv == 1, axis=1).astype(np.int64)
    pc_oh = np.eye(T + 1, dtype=np.float64)[pc_1]
    W_pc = rng.normal(0.0, 1.0, size=(T + 1, 4))
    ov_syn = (pc_oh @ W_pc).astype(np.float32)
    lc_ov = {"o": torch.as_tensor(ov_syn[:, :, None, :]), "ov": torch.as_tensor(ov_syn)}
    banks, _ = _lift_btga_ov_groups(lst, 0, ly, lc_ov, {0: ki}, ledger, {"pos": nr_pos, "in": nr_in}, nr_tot, vs, LedgerCfg(), x_tr=x[:vs])
    assert len(banks) == 1 and banks[0]["kind"] != "hole", f"expected ANOVA count OV lift, got {banks}"
    ov_prog = shrdlu.parse_program(
        f"(btga (n {T}) (in 2) (out {T + 1}) (readout all) bidirectional ape {shrdlu.format_expr(banks[0]['expr'])})"
    )
    assert shrdlu.check_program(ov_prog) == []
    assert shrdlu_opt.lint_shrdlu(ov_prog) == []

    # B. Causal `hybrid` head mixing recency score `1.5 * j` + key filter `6 * (in_j == 2)` on V = 4
    T_c = 6
    x_c = torch.randint(0, 4, (B, T_c), generator=torch.Generator().manual_seed(702))
    iv_c = x_c.numpy()
    pos_c = np.broadcast_to(np.arange(T_c, dtype=np.float64)[None, :], (B, T_c)).copy()
    lst_c = _make_listing(
        arch="hybrid", d=12, heads=1, head_dim=3, n_layers=2, n=T_c, vocab=4, out=T_c,
        readout="all", causal=True, pos_embed=False, seed=73,
    )
    ly_c = lst_c.layers[1]
    ly_c.q.fill(0.0)
    ly_c.k.fill(0.0)
    ly_c.B[0] = np.eye(3, dtype=np.float32)
    ly_c.q[0, :2, 0] = 1.0
    ly_c.k[0, :2, 0] = 1.0
    sc_c = float(np.sqrt(3.0))
    q_c = np.zeros((B, T_c, 1, 3), dtype=np.float32)
    k_c = np.zeros((B, T_c, 1, 3), dtype=np.float32)
    q_c[:, :, 0, 0] = 1.5 * sc_c
    k_c[:, :, 0, 0] = pos_c.astype(np.float32)
    q_c[:, :, 0, 1] = 6.0 * sc_c
    k_c[:, :, 0, 1] = (iv_c == 2).astype(np.float32)
    S_c_raw = np.matmul(q_c[:, :, 0], np.swapaxes(k_c[:, :, 0], -1, -2)) / sc_c
    tril_c = np.tril(np.ones((T_c, T_c), dtype=bool))[None]
    S_c_m = np.where(tril_c, S_c_raw, -1e9)
    S_c_m = S_c_m - S_c_m.max(axis=-1, keepdims=True)
    A_c = np.where(tril_c, np.exp(S_c_m), 0.0)
    A_c = A_c / np.maximum(A_c.sum(axis=-1, keepdims=True), 1e-12)
    nr_step = np.zeros((vs, T_c, 12), dtype=np.float64)
    nr_step[:, :, 0] = pos_c[:vs]
    nr_inc = np.zeros((vs, T_c, 12), dtype=np.float64)
    nr_inc[:, :, 1:5] = np.eye(4)[iv_c[:vs]]
    ledger_c = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, T_c, 12), dtype=np.float32), iv_c.astype(np.float64), domain=4),
        "s0": LedgerStream("s0", "int", ["step-index"], np.zeros((B, T_c, 12), dtype=np.float32), pos_c, domain=T_c, is_pos=True, is_pos_clock=True),
        "one": LedgerStream("one", "real", 1, np.zeros((B, T_c, 12), dtype=np.float32), np.ones((B, T_c))),
    }
    lc_c = {"A": torch.as_tensor(A_c[:, None]), "q": torch.as_tensor(q_c), "k": torch.as_tensor(k_c)}
    ki_c = _factor_btga_head_kernel(lst_c, 1, 0, ly_c, lc_c, ledger_c, {"s0": nr_step, "in": nr_inc}, nr_step + nr_inc, vs, LedgerCfg())
    assert not ki_c.is_hole, f"expected causal ANOVA pos_score+key_pred lift, got hole: {ki_c.notes}"
    sc_c_fmt = shrdlu.format_expr(ki_c.score_expr)
    assert "(= (at j in) 2)" in sc_c_fmt and "(at j s0)" in sc_c_fmt, f"unexpected causal score expr: {sc_c_fmt}"


def test_bgdn_conditional_write_depth_indexed_stack() -> None:
    """[Z4b]: Bimodal `beta` (`W` push / `R` read-only) lifts depth-indexed `scan-dict` stack and rejects echo."""
    B, T = 128, 8
    vs = B // 2
    x, _, _ = tasks.sample_inputs("dyck2", T, B, generator=torch.Generator().manual_seed(711), input_range=4)
    iv = x.numpy()

    lst = _make_listing(arch="hybrid", d=8, heads=1, head_dim=4, n_layers=2, n=T, vocab=4, out=3, readout="all", causal=True, seed=74)
    ly = lst.layers[0]
    ly.ov.fill(0.0)
    ly.k.fill(0.0)
    ly.q.fill(0.0)
    for c in range(4):
        ly.ov[0, c, 1, c] = 1.0
        ly.ov[0, c, 2, c] = 1.0
        ly.v_conv[0, c] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    # Exact target stack pop: open brackets {0, 2} push at `_d`, close brackets {1, 3} read `_d + 1`
    stk_expr_str = (
        "(let* ((_d (prefix-sum (if (in? in (vec 0 2)) 1 -1)))"
        "       (_stk (scan-dict 1 (if (in? in (vec 0 2)) _d 'none) in 'overwrite)))"
        "  (ref _stk (+ _d 1) 'none))"
    )
    stk_prog = shrdlu.parse_program(f"(hybrid (n {T}) (in 4) (out 3) (readout all) {stk_expr_str})")
    assert shrdlu.check_program(stk_prog) == []
    assert shrdlu_opt.lint_shrdlu(stk_prog) == []
    sv_stk = shrdlu.eval_program(stk_prog, x).value
    stk_val = sv_stk.data.numpy()
    stk_none = sv_stk.is_none.numpy()

    # Build synthetic `out_raw_h` / `o_h` encoding the exact popped stack token (and zero/distinct vector on `'none`)
    rng = np.random.default_rng(741)
    W_emb = rng.normal(0.0, 1.0, size=(5, 4))
    feats = np.concatenate([
        np.where(stk_none[..., None], 0.0, np.eye(4)[np.clip(stk_val, 0, 3)]),
        stk_none.astype(np.float64)[..., None],
    ], axis=-1)
    o_raw_syn = (feats @ W_emb).astype(np.float32)

    # Bimodal `beta`: open brackets {0, 2} -> beta > 1.2, close brackets {1, 3} -> beta < 0.1
    beta_map = np.array([1.64, 0.01, 1.28, 0.09], dtype=np.float32)
    beta_syn = beta_map[iv][..., None]
    alpha_syn = np.ones((B, T, 1), dtype=np.float32)

    nr_in = np.zeros((vs, T, 8), dtype=np.float64)
    nr_in[:, :, :4] = np.eye(4)[iv[:vs]]
    ledger = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, T, 8), dtype=np.float32), iv.astype(np.float64), domain=4),
        "one": LedgerStream("one", "real", 1, np.zeros((B, T, 8), dtype=np.float32), np.ones((B, T))),
    }
    l_cache = {
        "alpha": torch.as_tensor(alpha_syn),
        "beta": torch.as_tensor(beta_syn),
        "k": torch.ones((B, T, 1, 4)) / 2.0,
        "q": torch.ones((B, T, 1, 4)) / 2.0,
        "o": torch.as_tensor(o_raw_syn[:, :, None, :]),
        "out_raw": torch.as_tensor(o_raw_syn[:, :, None, :]),
        "ov": torch.as_tensor(o_raw_syn),
    }
    res = _try_lift_bgdn_head(lst, 0, 0, ly, l_cache, ledger, {"in": nr_in}, nr_in, x[:vs], vs, LedgerCfg())
    assert res, "expected conditional-write depth-indexed stack lift"
    ex_fmt = shrdlu.format_expr(res[0][0])
    assert "scan-dict" in ex_fmt and "prefix-sum" in ex_fmt and "(+ _d 1)" in ex_fmt, f"unexpected stack expr: {ex_fmt}"
    chk_prog = shrdlu.parse_program(f"(hybrid (n {T}) (in 4) (out 3) (readout all) {ex_fmt})")
    assert shrdlu.check_program(chk_prog) == []
    assert shrdlu_opt.lint_shrdlu(chk_prog) == []

    # Anti-echo guard: a head with the SAME bimodal beta that only echoes `in` MUST NOT lift a fake stack!
    echo_syn = np.eye(4, dtype=np.float32)[iv]
    l_cache_echo = {
        **l_cache,
        "o": torch.as_tensor(echo_syn[:, :, None, :]),
        "out_raw": torch.as_tensor(echo_syn[:, :, None, :]),
        "ov": torch.as_tensor(echo_syn),
    }
    stk_none_res = decompile_composite.analyze_bgdn_conditional_stack(
        lst, alpha_syn[:vs, :, 0], beta_syn[:vs, :, 0],
        echo_syn[:vs, :, None, :].astype(np.float64)[:, :, 0],
        echo_syn[:vs, :, None, :].astype(np.float64)[:, :, 0],
        echo_syn[:vs].astype(np.float64),
        None, [0, 1, 2, 3], ledger, x[:vs], [],
        lambda l_a, ex_a, x_a, b_a: _eval_expr_on_env(l_a, ex_a, x_a, b_a),
        vs, 64,
    )
    assert stk_none_res is None, f"echo head must not falsely lift a stack: {stk_none_res}"


def test_bgdn_state_quotient_group_with_multitap_kconv() -> None:
    """[Z4c]: `beta > 1.25` head with rotated `k_t` (collapsing `E[T_g]`) lifts canonical & relabeled `scan-group` + parity."""
    B, T = 128, 8
    vs = B // 2
    x = torch.randint(0, 6, (B, T), generator=torch.Generator().manual_seed(721))
    iv = x.numpy()

    lst = _make_listing(arch="hybrid", d=8, heads=1, head_dim=4, n_layers=2, n=T, vocab=6, out=6, readout="all", causal=True, seed=75)
    ly = lst.layers[0]
    ly.ov.fill(0.0)
    ly.k.fill(0.0)
    ly.q.fill(0.0)
    for c in range(4):
        ly.ov[0, c, 1, c] = 1.0
        ly.ov[0, c, 2, c] = 1.0
        ly.k[0, c, c] = 1.0
        ly.k_conv[0, c] = np.array([0.0, 1.5, -2.0, 1.2], dtype=np.float32)  # multi-tap k_conv
        ly.v_conv[0, c] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    # Context-rotated random unit keys `k_t` so `E[T_g]` collapses to isotropic scalar * I (`max_comm ≈ 0`, `det ≈ 0`)!
    rng = np.random.default_rng(751)
    k_rot = rng.normal(0.0, 1.0, size=(B, T, 1, 4)).astype(np.float32)
    k_rot /= np.linalg.norm(k_rot, axis=-1, keepdims=True) + 1e-8

    nr_in = np.zeros((vs, T, 8), dtype=np.float64)
    nr_in[:, :, :6] = np.eye(6)[iv[:vs]]
    ledger = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, T, 8), dtype=np.float32), iv.astype(np.float64), domain=6),
        "one": LedgerStream("one", "real", 1, np.zeros((B, T, 8), dtype=np.float32), np.ones((B, T))),
    }
    W_s = rng.normal(0.0, 1.0, size=(6, 4))

    # Case A: Canonical `s3-mul` with Householder `beta ≈ 2.0` on reflections {3, 4, 5}
    p_s3 = shrdlu.parse_program(f"(hybrid (n {T}) (in 6) (out 6) (readout all) (scan-group s3-mul in))")
    s3_states = shrdlu.eval_program(p_s3, x).value.data.numpy()
    o_raw_a = (np.eye(6)[s3_states] @ W_s).astype(np.float32)
    beta_a = np.where(np.isin(iv, [3, 4, 5]), 1.98, 0.05).astype(np.float32)[..., None]
    l_cache_a = {
        "alpha": torch.ones((B, T, 1)),
        "beta": torch.as_tensor(beta_a),
        "k": torch.as_tensor(k_rot),
        "q": torch.ones((B, T, 1, 4)) / 2.0,
        "o": torch.as_tensor(o_raw_a[:, :, None, :]),
        "out_raw": torch.as_tensor(o_raw_a[:, :, None, :]),
        "ov": torch.as_tensor(o_raw_a),
    }
    res_a = _try_lift_bgdn_head(lst, 0, 0, ly, l_cache_a, ledger, {"in": nr_in}, nr_in, x[:vs], vs, LedgerCfg())
    assert res_a and res_a[0][0] == ["scan-group", "s3-mul", "in"], f"expected canonical s3-mul, got {res_a}"

    # Case B: Relabeled `s3-mul` where tokens {0, 3, 4} are involutions (`beta ≈ 2.0`), token 1 is identity (`alpha=1, beta=0`)
    #         perm[tok] maps {1->0, 2->1, 5->2, 0->3, 3->4, 4->5}
    perm_b = [3, 0, 1, 4, 5, 2]
    p_s3_rel = shrdlu.parse_program(
        f"(hybrid (n {T}) (in 6) (out 6) (readout all) (scan-group s3-mul (ref (vec {' '.join(map(str, perm_b))}) in)))"
    )
    assert shrdlu.check_program(p_s3_rel) == []
    s3_rel_states = shrdlu.eval_program(p_s3_rel, x).value.data.numpy()
    o_raw_b = (np.eye(6)[s3_rel_states] @ W_s).astype(np.float32)
    alpha_b_map = np.array([0.99, 1.00, 0.72, 0.99, 0.99, 0.70], dtype=np.float32)
    beta_b_map = np.array([1.98, 0.01, 0.65, 1.97, 1.99, 0.70], dtype=np.float32)
    l_cache_b = {
        "alpha": torch.as_tensor(alpha_b_map[iv][..., None]),
        "beta": torch.as_tensor(beta_b_map[iv][..., None]),
        "k": torch.as_tensor(k_rot),
        "q": torch.ones((B, T, 1, 4)) / 2.0,
        "o": torch.as_tensor(o_raw_b[:, :, None, :]),
        "out_raw": torch.as_tensor(o_raw_b[:, :, None, :]),
        "ov": torch.as_tensor(o_raw_b),
    }
    res_b = _try_lift_bgdn_head(lst, 0, 0, ly, l_cache_b, ledger, {"in": nr_in}, nr_in, x[:vs], vs, LedgerCfg())
    assert res_b and isinstance(res_b[0][0], list) and res_b[0][0][:2] == ["scan-group", "s3-mul"], (
        f"expected relabeled s3-mul, got {res_b}"
    )
    rel_prog = shrdlu.parse_program(f"(hybrid (n {T}) (in 6) (out 6) (readout all) {shrdlu.format_expr(res_b[0][0])})")
    assert shrdlu.check_program(rel_prog) == []
    assert shrdlu_opt.lint_shrdlu(rel_prog) == []

    # Case C: Sign-parity quotient `(prefix-parity (in? in (vec 0 3 4)))` with rotated `k_t`
    p_par = shrdlu.parse_program(
        f"(hybrid (n {T}) (in 6) (out 6) (readout all) (prefix-parity (in? in (vec 0 3 4))))"
    )
    par_v = shrdlu.eval_program(p_par, x).value.data.numpy().astype(np.float64)
    w_p = rng.normal(0.0, 1.0, size=(1, 4))
    o_raw_c = ((2.0 * par_v[..., None] - 1.0) @ w_p).astype(np.float32)
    l_cache_c = {
        **l_cache_b,
        "o": torch.as_tensor(o_raw_c[:, :, None, :]),
        "out_raw": torch.as_tensor(o_raw_c[:, :, None, :]),
        "ov": torch.as_tensor(o_raw_c),
    }
    res_c = _try_lift_bgdn_head(lst, 0, 0, ly, l_cache_c, ledger, {"in": nr_in}, nr_in, x[:vs], vs, LedgerCfg())
    assert res_c and isinstance(res_c[0][0], list) and res_c[0][0][0] == "prefix-parity", (
        f"expected sign-parity quotient, got {res_c}"
    )


# --- 7. Real exported model spot-check regressions -----------------------------------------------

@pytest.mark.parametrize(
    "task_name,rel_path,min_agree,max_hole",
    [
        ("2nd_argmax", "2nd_argmax/h4_n3/seed2", 0.99, 0.05),
        ("2nd_argmax", "2nd_argmax/h8_n8/seed3", None, 0.90),
        ("kv_overwrite", "kv_overwrite/h8_n13/seed0", 0.99, 0.10),
        ("modadd", "modadd/h8_n2/seed0", 0.99, 0.30),
        ("dyck", "dyck/h8_n8/seed0", 0.99, 0.90),
        ("median", "median/h16_n10/seed0", 0.99, 1.00),
        ("count_distinct", "count_distinct/h8_n6/seed0", 0.99, 0.70),
        ("longest_cycle", "longest_cycle/h8_n5/seed0", None, 0.85),
        ("kv_overflow", "kv_overflow/h32_n21/seed0", None, 0.55),
    ],
)
def test_exported_model_mixer_regressions(
    task_name: str,
    rel_path: str,
    min_agree: float | None,
    max_hole: float,
) -> None:
    p = Path("export/tga-algzoo") / rel_path / "simplified.etaoin"
    if not p.exists():
        pytest.skip(f"exported listing not present: {p}")
    lst = asm.parse(p.read_text())
    x, _, _ = tasks.sample_inputs(
        task_name, lst.n, 256, generator=torch.Generator().manual_seed(0), input_range=lst.vocab,
    )
    res = decompile(lst, x, config=DecompileConfig(simplify_first=False, trace_edges=False, fit_rs_lens=False))
    if min_agree is not None:
        assert res.eval_agree is not None and res.eval_agree >= min_agree, (
            f"{rel_path}: expected agree >= {min_agree}, got {res.eval_agree}"
        )
    assert res.hole_fraction <= max_hole, (
        f"{rel_path}: expected hole_fraction <= {max_hole}, got {res.hole_fraction:.3f}"
    )


# --- 8. Wave 3B regression tests (group relabeling, tautology guard, NoPE guard, co-kernel, L>=2 gather, uniform W_g) ---

def test_wave3b_p1_gate_derived_group_relabelings_both_orientations() -> None:
    """P1: `_gate_derived_group_relabelings` never skips canonical involution sets and emits BOTH cycle orientations."""
    from tga_algzoo.decompile.ledger.bgdn import _gate_derived_group_relabelings

    # S_3 with S_inv == {3, 4, 5}: previously skipped completely! Must emit swapped 3-cycle `[0, 2, 1, 3, 4, 5]`.
    a_s3 = {0: 1.0, 1: 0.9, 2: 0.9, 3: 0.99, 4: 0.99, 5: 0.99}
    b_s3 = {0: 0.01, 1: 0.65, 2: 0.68, 3: 1.98, 4: 1.97, 5: 1.96}
    perms_s3_canon = _gate_derived_group_relabelings("s3-mul", 6, a_s3, b_s3)
    assert [0, 2, 1, 3, 4, 5] in perms_s3_canon
    assert [0, 1, 2, 3, 4, 5] not in perms_s3_canon

    # S_3 with permuted S_inv == {0, 2, 4}: must emit BOTH 3-cycle orientations for the identified identity!
    a_s3_p = {0: 0.99, 1: 1.0, 2: 0.99, 3: 0.85, 4: 0.99, 5: 0.85}
    b_s3_p = {0: 1.99, 1: 0.01, 2: 1.98, 3: 0.65, 4: 1.97, 5: 0.70}
    perms_s3_p = _gate_derived_group_relabelings("s3-mul", 6, a_s3_p, b_s3_p)
    c3_pairs = {(p[3], p[5]) for p in perms_s3_p if p[1] == 0}
    assert (1, 2) in c3_pairs and (2, 1) in c3_pairs, f"missing 3-cycle orientation: {perms_s3_p}"

    # D_4 with S_inv == {4, 5, 6, 7}: previously skipped completely! Must emit 5 non-identity perms
    # (3 reflection pairings x 2 rot90 orientations minus identity).
    a_d4 = {0: 1.0, 1: 0.9, 2: 0.95, 3: 0.9, 4: 0.99, 5: 0.99, 6: 0.99, 7: 0.99}
    b_d4 = {0: 0.01, 1: 0.50, 2: 1.05, 3: 0.52, 4: 1.98, 5: 1.97, 6: 1.96, 7: 1.95}
    perms_d4 = _gate_derived_group_relabelings("d4-mul", 8, a_d4, b_d4)
    assert len(perms_d4) == 5, f"expected 5 non-identity D4 perms, got {len(perms_d4)}: {perms_d4}"
    assert [0, 3, 2, 1, 4, 5, 6, 7] in perms_d4
    assert [0, 1, 2, 3, 4, 5, 6, 7] not in perms_d4


def test_wave3b_p2_no_pos_key_tautology_and_causal_nope_guard() -> None:
    """P2: Prevent `(= in in)` tautology in `_extract_pos_key_preds_from_kernel` / `prefix-count`,
    and prevent causal NoPE `btga` from emitting illegal `(gather x p)` -> `(cur-pos)`."""
    from tga_algzoo.decompile.ledger.btga import _has_bare_stream_ref

    B, T, d = 64, 6, 8
    vs = B // 2
    x = torch.randint(0, 4, (B, T), generator=torch.Generator().manual_seed(401))
    iv = x.numpy().astype(np.float64)
    step_arr = np.broadcast_to(np.arange(T, dtype=np.float64)[None, :], (B, T)).copy()
    ledger = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, T, d), dtype=np.float32), iv, domain=4),
        "step": LedgerStream("step", "int", ["step-index"], np.zeros((B, T, d), dtype=np.float32), step_arr, domain=T, is_pos=True, is_pos_clock=True),
    }
    assert _has_bare_stream_ref(["=", "in", ["at", "j", "in"]], ledger)
    assert not _has_bare_stream_ref(["=", ["at", "j", "in"], 1], ledger)

    # Construct hybrid L1 bTGA head whose kernel is `and(at(j, step) <= step, in == at(j, in))`
    # and whose OV output happens to equal `step + 1` (which would match bogus `(prefix-count (= in in))`!).
    lst_h = _make_listing(arch="hybrid", d=d, heads=1, head_dim=4, n_layers=2, n=T, vocab=4, out=T + 1, causal=True, seed=41)
    ly = lst_h.layers[1]
    ly.ov.fill(0.0)
    for c in range(4):
        ly.ov[0, c, 0, 0] = 0.0
        ly.ov[0, c, 1, 0] = 1.0
        ly.ov[0, c, 2, c] = 1.0
    cur_len = np.broadcast_to((np.arange(1, T + 1, dtype=np.float32))[None, :], (B, T))
    ov_syn = np.zeros((B, T, 4), dtype=np.float32)
    ov_syn[:, :, 0] = cur_len
    o_syn = ov_syn[:, :, None, :]
    ki_eq = _KernelInfo(
        expr=["if", ["and", ["<=", ["at", "j", "step"], "step"], ["=", "in", ["at", "j", "in"]]], 0, float("-inf")],
        score_expr=["if", ["and", ["<=", ["at", "j", "step"], "step"], ["=", "in", ["at", "j", "in"]]], 0, float("-inf")],
        kind="attend", soft=False, q_streams=["in", "step"], k_streams=["in", "step"], is_bool_score=True,
    )
    nr_in = np.zeros((vs, T, d), dtype=np.float64)
    nr_in[:, :, :4] = np.eye(4)[iv[:vs].astype(np.int64)]
    banks, _ = _lift_btga_ov_groups(
        lst_h, 1, ly, {"o": torch.from_numpy(o_syn), "ov": torch.from_numpy(ov_syn)},
        {0: ki_eq}, ledger, {"in": nr_in}, nr_in, vs, LedgerCfg(), x_tr=x[:vs],
    )
    for bk in banks:
        assert "(= in in)" not in shrdlu.format_expr(bk["expr"]), f"emitted tautology: {bk}"

    # Causal NoPE `btga` (`arch='btga', causal=True, pos_embed=False`) must NEVER emit illegal `(gather x p)` -> `(cur-pos)`!
    lst_cn = _make_listing(arch="btga", d=8, heads=1, head_dim=4, n_layers=2, n=5, vocab=None, out=1, readout="last", causal=True, pos_embed=False, seed=42)
    xr = torch.randn(B, 5, generator=torch.Generator().manual_seed(402))
    xv = xr.numpy().astype(np.float64)
    med_idx = np.argsort(xv, axis=1)[:, 2]
    A_med = np.zeros((B, 1, 5), dtype=np.float64)
    A_med[np.arange(B), 0, med_idx] = 1.0
    vm = np.ones((B, 1, 5), dtype=bool)
    led_x = {"x": LedgerStream("x", "real", "x", np.zeros((B, 5, 8), dtype=np.float32), xv)}
    ki_cn = decompile_composite.lift_composite_btga_kernel(
        lst_cn, 1, 0, A_med, vm, led_x, B, [], 0, _KernelInfo,
    )
    assert ki_cn is None or "gather" not in shrdlu.format_expr(ki_cn.score_expr)
    med_val = np.sort(xv, axis=1)[:, 2:3]
    delta_cn = np.zeros((B, 1, 8), dtype=np.float64)
    delta_cn[:, :, 0] = med_val
    W_U_cn = np.zeros((1, 8), dtype=np.float64)
    W_U_cn[0, 0] = 1.0
    res_cn = decompile_composite.lift_composite_mlp_bank(lst_cn, delta_cn, W_U_cn, led_x, B, 64)
    assert res_cn is None or "gather" not in shrdlu.format_expr(res_cn[0])


def test_wave3b_section_b_cokernel_l2_gather_uniform_wg_and_multihead_joint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Section B: Co-kernel open OV grouping, arbitrary-depth L>=2 lifted gather, uniform W_g indicator,
    and same-sublayer multi-head joint patching."""
    import tga_algzoo.decompile.ledger as ledger_mod
    from tga_algzoo.decompile.ledger import _lift_ledger_pass

    B, T, d = 96, 6, 8
    vs = B // 2
    x = torch.randint(0, T, (B, T), generator=torch.Generator().manual_seed(501))
    iv = x.numpy().astype(np.int64)
    pos_arr = np.broadcast_to(np.arange(T, dtype=np.float64)[None, :], (B, T)).copy()

    # 1. Co-kernel open-gated OV grouping + Arbitrary-depth L=2 lifted-stream `gather` (`(gather s1 s1)`):
    #    Normal (non-composite!) kernel `(= s1 (at j pos))` at L=2 with 4 open-gated OV units encoding
    #    orthogonal basis vectors of `s2 = s1[s1]`, even when channel 3's single-unit `W_v` is near-zero (`"one"`).
    lst = _make_listing(arch="btga", d=d, heads=1, head_dim=4, n_layers=3, n=T, vocab=T, out=T, causal=False, pos_embed=True, seed=51)
    s0_sym = iv[np.arange(B)[:, None], iv]  # (gather in in)
    s1_sym = s0_sym[np.arange(B)[:, None], s0_sym]  # (gather s0 s0)
    s2_sym = s1_sym[np.arange(B)[:, None], s1_sym]  # (gather s1 s1)
    ledger_l2 = {
        "in": LedgerStream("in", "int", "in", np.zeros((B, T, d), dtype=np.float32), iv.astype(np.float64), domain=T, layer=-1),
        "pos": LedgerStream("pos", "int", "pos", np.zeros((B, T, d), dtype=np.float32), pos_arr, domain=T, is_pos=True, is_pos_clock=True, layer=-1),
        "s0": LedgerStream("s0", "int", ["gather", "in", "in"], np.zeros((B, T, d), dtype=np.float32), s0_sym.astype(np.float64), domain=T, layer=0),
        "s1": LedgerStream("s1", "int", ["gather", "s0", "s0"], np.zeros((B, T, d), dtype=np.float32), s1_sym.astype(np.float64), domain=T, layer=1),
        "one": LedgerStream("one", "real", 1, np.zeros((B, T, d), dtype=np.float32), np.ones((B, T))),
    }
    ly2 = lst.layers[2]
    ly2.ov.fill(0.0)
    rng = np.random.default_rng(52)
    W_emb_s2 = rng.normal(0.0, 1.0, size=(T, 4))
    for c in range(4):
        ly2.ov[0, c, 0, :] = 0.0  # open gate (sigmoid(0) = 0.5)
        ly2.ov[0, c, 1, 0] = 1.0 if c < 3 else 0.0  # channel 3 attributes to "one"
        ly2.ov[0, c, 2, c] = 1.0
    ov_l2 = W_emb_s2[s2_sym].astype(np.float32)  # [B, T, 4]
    ki_l2 = _KernelInfo(
        expr=["if", ["=", "s1", ["at", "j", "pos"]], 0, float("-inf")],
        score_expr=["if", ["=", "s1", ["at", "j", "pos"]], 0, float("-inf")],
        kind="attend", soft=False, q_streams=["s1"], k_streams=["pos"], is_bool_score=True, notes="factored-gather",
    )
    nr_in = np.zeros((vs, T, d), dtype=np.float64)
    nr_in[:, :, :T] = np.eye(T)[iv[:vs]]
    banks_l2, _ = _lift_btga_ov_groups(
        lst, 2, ly2, {"o": torch.from_numpy(ov_l2[:, :, None, :]), "ov": torch.from_numpy(ov_l2)},
        {0: ki_l2}, ledger_l2, {"in": nr_in}, nr_in, vs, LedgerCfg(), x_tr=x[:vs],
    )
    assert len(banks_l2) == 1 and len(banks_l2[0]["ov_units"]) == 4, f"expected single 4-unit co-kernel bank: {banks_l2}"
    assert banks_l2[0]["expr"] == ["gather", "s1", "s1"], f"expected (gather s1 s1), got {banks_l2[0]}"

    # 2. Uniform-attention `W_g`-gated OV channel (`sigmoid(w_g · r) * const_v`) lifting `(none? s0)` over a nullable stream!
    lst_u = _make_listing(arch="btga", d=d, heads=1, head_dim=2, n_layers=2, n=T, vocab=T, out=T, causal=False, pos_embed=True, seed=53)
    ly_u = lst_u.layers[1]
    ly_u.ov.fill(0.0)
    s_null_mask = (iv == 0)
    nr_s0 = np.zeros((vs, T, d), dtype=np.float64)
    nr_s0[:, :, 0] = np.where(s_null_mask[:vs], 1.0, -1.0)
    ly_u.ov[0, 0, 0, 0] = 10.0  # gate fires iff s_null_mask
    ly_u.ov[0, 0, 1, :] = 0.0   # const_v (v_name == "one")
    ly_u.ov[0, 0, 2, 3] = 1.0
    g_u = 1.0 / (1.0 + np.exp(-np.where(s_null_mask, 10.0, -10.0)))
    const_v = 2.0 + rng.normal(0.0, 0.02, size=(B, T))  # tiny jitter around const_v=2.0
    act_u = (g_u * const_v).astype(np.float32)
    o_u = np.zeros((B, T, 1, 2), dtype=np.float32)
    o_u[:, :, 0, 0] = const_v.astype(np.float32)
    ov_u = np.zeros((B, T, 2), dtype=np.float32)
    ov_u[:, :, 0] = act_u
    ledger_u = {
        "s0": LedgerStream("s0", "int", ["gather", "in", "in", "'none"], np.zeros((B, T, d), dtype=np.float32), iv.astype(np.float64), domain=T, is_none=s_null_mask),
        "one": LedgerStream("one", "real", 1, np.zeros((B, T, d), dtype=np.float32), np.ones((B, T))),
    }
    ki_unif = _KernelInfo(expr="uniform", score_expr=0, kind="uniform")
    banks_u, ej_u = _lift_btga_ov_groups(
        lst_u, 1, ly_u, {"o": torch.from_numpy(o_u), "ov": torch.from_numpy(ov_u)},
        {0: ki_unif}, ledger_u, {"s0": nr_s0}, nr_s0, vs, LedgerCfg(), x_tr=x[:vs],
    )
    assert any(bk["expr"] == ["none?", "s0"] for bk in banks_u) or ej_u == [(0, 0)], f"expected (none? s0) lift: {banks_u}, {ej_u}"

    # 3. Same-sublayer multi-head joint patching in `ledger/__init__.py`:
    #    Two heads in L1 attn write into the same `W_U` subspace with canceling nuisance; each head individually
    #    fails `max_causal_kl` yet beats `ctrl_kl` by >= 3x, and jointly they lift cleanly with `hole_fraction == 0.0`!
    d3, C3 = 8, 4
    x3 = torch.randint(0, C3, (64, 4), generator=torch.Generator().manual_seed(504))
    tgt3 = ((x3[:, 0] + x3[:, -1]) % C3).numpy()
    W_U3 = np.eye(C3, d3, dtype=np.float64) * 3.0
    nuis3 = rng.normal(0.0, 0.95, size=(64, 1, C3)) @ np.eye(C3, d3)
    tgt_v3 = (np.eye(C3)[tgt3][:, None, :] @ np.eye(C3, d3)) * 3.5
    d_h0 = 0.5 * tgt_v3 + nuis3
    d_h1 = 0.5 * tgt_v3 - nuis3
    anch3 = np.zeros((64, 1, d3), dtype=np.float64)
    anch3[:, :, 7] = 1.5
    lst_mh = asm.Listing(
        arch="btga", n=4, readout="last", causal=False, pos_embed=True,
        heads=2, head_dim=4, mlp_dim=0, d=d3, vocab=C3, out=C3,
        embed=np.eye(C3, d3, dtype=np.float32), pos=np.zeros((4, d3), dtype=np.float32),
        layers=[
            asm.Layer(
                mixer="btga", q=np.zeros((2, 4, d3), dtype=np.float32), k=np.zeros((2, 4, d3), dtype=np.float32),
                B=np.broadcast_to(np.eye(4, dtype=np.float32), (2, 4, 4)).copy(), gamma=np.ones((2, 4), dtype=np.float32),
                ov=np.zeros((2, 4, 3, d3), dtype=np.float32), mlp=np.zeros((0, 3, d3), dtype=np.float32),
            ),
            asm.Layer(
                mixer="btga", q=np.zeros((2, 4, d3), dtype=np.float32), k=np.zeros((2, 4, d3), dtype=np.float32),
                B=np.broadcast_to(np.eye(4, dtype=np.float32), (2, 4, 4)).copy(), gamma=np.ones((2, 4), dtype=np.float32),
                ov=np.zeros((2, 4, 3, d3), dtype=np.float32), mlp=np.zeros((0, 3, d3), dtype=np.float32),
            ),
        ],
        reads=W_U3.astype(np.float32),
    )
    lst_mh.routing_block_size = 0
    for hh in (0, 1):
        for ci in range(C3):
            lst_mh.layers[1].ov[hh, ci, 1, ci] = 1.0
            lst_mh.layers[1].ov[hh, ci, 2, ci] = 1.0
    ov_mh = np.concatenate([d_h0[:, :, :4], d_h1[:, :, :4]], axis=-1).astype(np.float32)
    base_mh = asm.interpret(lst_mh, x3, dtype=torch.float32)
    base_mh.layers[1]["ov"] = torch.from_numpy(ov_mh)
    base_mh.resid["output"] = torch.as_tensor(d_h0 + d_h1 + anch3, dtype=torch.float32)
    base_mh.logits = (
        torch.nn.functional.rms_norm(base_mh.resid["output"], (d3,), None, asm.EPS)
        @ torch.as_tensor(lst_mh.reads.T, dtype=torch.float32)
    )[:, -1]
    ex_mh = ["%", ["+", ["gather", "in", 0], "in"], C3]
    ki_mh0 = _KernelInfo(expr="uniform", score_expr=0, kind="uniform")
    ov_bks_mh = [
        {"ov_units": [(0, ci) for ci in range(C3)], "kind": "int", "domain": C3, "expr": ex_mh, "is_composite": False, "kernel": ki_mh0, "note": "h0 split"},
        {"ov_units": [(1, ci) for ci in range(C3)], "kind": "int", "domain": C3, "expr": ex_mh, "is_composite": False, "kernel": ki_mh0, "note": "h1 split"},
    ]
    monkeypatch.setattr(asm, "interpret", lambda l_arg, x_arg, **kw: base_mh if l_arg is lst_mh else asm.interp.interpret(l_arg, x_arg, **kw))
    monkeypatch.setattr(ledger_mod, "_factor_btga_head_kernel", lambda *a, **kw: ki_mh0)
    monkeypatch.setattr(ledger_mod, "_lift_btga_ov_groups", lambda lst_a, l_i, *a, **kw: (ov_bks_mh, []) if l_i == 1 else ([], []))
    res_mh, _ = _lift_ledger_pass(
        lst_mh, x3, cfg=LedgerCfg(simplify_first=False, trace_edges=False, fit_rs_lens=False),
        dt=torch.float32, ug_edges=[], rs_lenses=None, t_start=0.0, simp_stats=None,
    )
    assert res_mh.hole_fraction == 0.0, f"expected same-sublayer multi-head joint patch to lift: {res_mh.provenance}"
    assert res_mh.eval_agree is not None and res_mh.eval_agree >= 0.99
    assert any("joint L1 multi-head" in pv.get("notes", "") for pv in res_mh.provenance)


def test_wave4b_p2_btga_is_none_sliced_to_train_split() -> None:
    """P2: `_lift_btga_ov_groups` checks `is_none[:vs].any()` so validation-only `'none` never leaks into lifting."""
    B, T, d = 64, 5, 8
    vs = B // 2
    lst = _make_listing(
        arch="btga", d=d, heads=1, head_dim=2, n_layers=2, n=T,
        vocab=T, out=T, readout="all", causal=False, pos_embed=True, seed=410,
    )
    ly = lst.layers[1]
    ly.ov.fill(0.0)
    # Open gate, value reads `in` (dim 0..T-1), writes to dim 0..1
    ly.ov[0, 0, 1, 0] = 1.0
    ly.ov[0, 0, 2, 0] = 1.0
    ly.ov[0, 1, 1, 1] = 1.0
    ly.ov[0, 1, 2, 1] = 1.0

    x = torch.randint(0, T, (B, T), generator=torch.Generator().manual_seed(411))
    iv = x.numpy()
    ptr_sym = ((iv + 1) % T).astype(np.float64)
    pos_sym = np.broadcast_to(np.arange(T, dtype=np.float64)[None, :], (B, T)).copy()

    # Train split `[:vs]` has ZERO `'none`; val split `[vs:]` flips `'none` to True on half of positions!
    is_none_clean = np.zeros((B, T), dtype=bool)
    is_none_val_only = np.zeros((B, T), dtype=bool)
    is_none_val_only[vs:, 0] = True

    nr_in = np.zeros((vs, T, d), dtype=np.float64)
    nr_in[:, :, :T] = np.eye(T)[iv[:vs]]
    nr_ptr = np.zeros((vs, T, d), dtype=np.float64)
    nr_ptr[:, :, :T] = np.eye(T)[ptr_sym[:vs].astype(np.int64)]
    nr_tot = nr_in + nr_ptr

    gathered = np.take_along_axis(iv, ptr_sym.astype(np.int64), axis=1).astype(np.float32)
    o_syn = np.zeros((B, T, 1, 2), dtype=np.float32)
    o_syn[:, :, 0, 0] = (gathered == 0).astype(np.float32)
    o_syn[:, :, 0, 1] = (gathered == 1).astype(np.float32)
    ov_syn = o_syn.reshape(B, T, 2).copy()
    lc = {"o": torch.from_numpy(o_syn), "ov": torch.from_numpy(ov_syn)}

    ki_gather = _KernelInfo(
        expr=["if", ["=", "p0", ["at", "j", "pos"]], 0, float("-inf")],
        score_expr=["if", ["=", "p0", ["at", "j", "pos"]], 0, float("-inf")],
        kind="attend", is_bool_score=True, q_streams=["p0"], k_streams=["pos"],
    )

    def _run_with_none(mask: np.ndarray) -> list[dict]:
        led = {
            "in": LedgerStream("in", "int", "in", np.zeros((B, T, d), dtype=np.float32), iv.astype(np.float64), domain=T),
            "pos": LedgerStream("pos", "int", "pos", np.zeros((B, T, d), dtype=np.float32), pos_sym, domain=T, is_pos=True, is_pos_clock=True),
            "p0": LedgerStream("p0", "int", ["%", ["+", "in", 1], T], np.zeros((B, T, d), dtype=np.float32), ptr_sym, domain=T, is_none=mask),
            "one": LedgerStream("one", "real", 1, np.zeros((B, T, d), dtype=np.float32), np.ones((B, T))),
        }
        bks, _ = _lift_btga_ov_groups(
            lst, 1, ly, lc, {0: ki_gather}, led, {"in": nr_in, "p0": nr_ptr}, nr_tot, vs, LedgerCfg(), x_tr=x[:vs],
        )
        return bks

    bks_clean = _run_with_none(is_none_clean)
    bks_val_only = _run_with_none(is_none_val_only)
    assert len(bks_clean) >= 1 and len(bks_clean) == len(bks_val_only)
    assert [b["expr"] for b in bks_clean] == [b["expr"] for b in bks_val_only], (
        f"val-split is_none leaked into bTGA lifting: clean={bks_clean} vs val_only={bks_val_only}"
    )
    # Neither should append `'none` default since train split `[:vs]` has zero `'none` and domain <= T!
    assert all("'none" not in shrdlu.format_expr(b["expr"]) for b in bks_val_only)


