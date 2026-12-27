"""Unit tests for Stage 2B RelP-community subspace banks (Move 1b), bGDN physics (Move 2b),
and automated active prompt-zooid discovery (`peel_active_discover`, Move 4a)."""

from __future__ import annotations

import numpy as np
import torch

from tga_algzoo import shrdlu
from tga_algzoo.decompile import ledger, lifters, peel, prompt as prompt_mod
from tga_algzoo.decompile.lifters.bgdn import (
    _lift_bgdn_multislot_kv,
    _sim_accum_decay,
    _sim_kv_get,
    _sim_kv_match,
    _sim_reset_count,
)
from tga_algzoo.decompile.lifters.context import _build_structural_token_classes
from tga_algzoo.decompile.lifters.mlp import _lift_subspace_coop_banks
from tga_algzoo.etaoin import asm, interp


def _make_btga_layer(d: int, heads: int = 1, head_dim: int = 2, mlp_dim: int = 4) -> asm.Layer:
    return asm.Layer(
        mixer="btga",
        q=np.zeros((heads, head_dim, d), dtype=np.float32),
        k=np.zeros((heads, head_dim, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(head_dim, dtype=np.float32), (heads, head_dim, head_dim)).copy(),
        ov=np.zeros((heads, head_dim, 3, d), dtype=np.float32),
        mlp=np.zeros((mlp_dim, 3, d), dtype=np.float32),
        gamma=np.ones((heads, head_dim), dtype=np.float32),
    )


def _make_bgdn_layer(d: int, heads: int = 1, head_dim: int = 2, mlp_dim: int = 2, conv_k: int = 4) -> asm.Layer:
    q_conv = np.zeros((heads, head_dim, conv_k), dtype=np.float32)
    k_conv = np.zeros((heads, head_dim, conv_k), dtype=np.float32)
    v_conv = np.zeros((heads, head_dim, conv_k), dtype=np.float32)
    q_conv[:, :, -1] = 1.0
    k_conv[:, :, -1] = 1.0
    v_conv[:, :, -1] = 1.0
    return asm.Layer(
        mixer="bgdn",
        q=np.zeros((heads, head_dim, d), dtype=np.float32),
        k=np.zeros((heads, head_dim, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(head_dim, dtype=np.float32), (heads, head_dim, head_dim)).copy(),
        ov=np.zeros((heads, head_dim, 3, d), dtype=np.float32),
        mlp=np.zeros((mlp_dim, 3, d), dtype=np.float32),
        a_read=np.zeros((heads, d), dtype=np.float32),
        b_read=np.zeros((heads, d), dtype=np.float32),
        A_log=np.zeros((heads,), dtype=np.float32),
        dt_bias=np.zeros((heads,), dtype=np.float32),
        q_conv=q_conv,
        k_conv=k_conv,
        v_conv=v_conv,
    )


def _make_shrdlu_program_for_streams(
    arch: str,
    n: int,
    vocab: int,
    stream_exprs: list[tuple[str, object, str, str]],
) -> shrdlu.Program:
    body: list[object] = [["define", nm, ex] for nm, ex, _, _ in stream_exprs]
    body.append(["vec-of", ["c", "out"], 0.0])
    return shrdlu.Program(
        arch=arch,
        n=n,
        vocab=vocab,
        out=vocab,
        readout="all",
        bidirectional=False,
        ape=(arch == "btga"),
        body=body,
    )


# ================================================================================================
# Move 1b: RelP-Community Subspace Banks (within-layer and cross-layer producer -> consumer)
# ================================================================================================


def test_relp_community_within_layer_and_cross_layer_subspace_banks():
    """`_lift_subspace_coop_banks` discovers BOTH within-layer RelP-community banks (even when
    `|C_act| < 0.45`) and cross-layer producer->consumer communities (`l -> l+1`), claims all
    participating units cleanly, enforces `expr_dof < bank_dof`, and emits legal v4 shrdlu."""
    rng = np.random.default_rng(101)
    d, V, n = 16, 16, 12
    B = 48
    vs = B // 2

    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)

    l0 = _make_btga_layer(d, heads=1, head_dim=2, mlp_dim=4)
    l1 = _make_btga_layer(d, heads=1, head_dim=2, mlp_dim=4)

    # Give non-zero weights to units so `bank_dof` is realistic (> expr_dof) and units are live
    for m in range(4):
        l0.mlp[m, 0] = rng.normal(0.0, 0.2, d).astype(np.float32)
        l0.mlp[m, 1] = rng.normal(0.0, 0.2, d).astype(np.float32)
        l0.mlp[m, 2] = rng.normal(0.0, 0.2, d).astype(np.float32)
        l1.mlp[m, 0] = rng.normal(0.0, 0.2, d).astype(np.float32)
        l1.mlp[m, 1] = rng.normal(0.0, 0.2, d).astype(np.float32)
        l1.mlp[m, 2] = rng.normal(0.0, 0.2, d).astype(np.float32)
    # Strong S-lens alignment for within-layer pair (L0 MLP 0, L0 MLP 1) on token 3
    l0.mlp[0, 0, 3] = 2.0
    l0.mlp[0, 1, 3] = 2.0
    l0.mlp[1, 0, 3] = 2.0
    l0.mlp[1, 1, 3] = 2.0
    # Strong S-lens alignment for cross-layer producer (L0 MLP 2 -> L1 MLP 0, L1 MLP 1) on token 5
    l0.mlp[2, 0, 5] = 2.5
    l0.mlp[2, 1, 5] = 2.5

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=True,
        heads=1, head_dim=2, mlp_dim=4, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[l0, l1], reads=reads,
    )

    x_np = rng.integers(0, V, size=(B, n), dtype=np.int64)
    # Guarantee enough fires for tokens 3 and 5 on both train and val splits
    x_np[:, 2] = 3
    x_np[:, 5] = 5
    x_tr, x_va = x_np[:vs], x_np[vs:]

    # Build synthetic activations:
    # 1) Within-layer RelP community: L0 MLP 0 and L0 MLP 1 BOTH respond to `in == 3`,
    #    but with orthogonal noise / split regimes so pairwise `|C_act(0, 1)| < 0.40` (missed by act-ball!),
    #    while their sum (rank-1 SVD direction) recovers `in == 3` with high R^2!
    m_tok3 = (x_np == 3).astype(np.float32)
    odd_pos = (np.arange(n)[None, :] % 2 == 1).astype(np.float32)
    even_pos = 1.0 - odd_pos
    mlp0 = np.zeros((B, n, 4), dtype=np.float32)
    # Unit 0 fires on token 3 at even positions + small baseline; Unit 1 fires on token 3 at odd positions
    # Pairwise correlation is slightly negative (~-0.05), so `|C_act| < 0.45`!
    mlp0[:, :, 0] = 3.0 * m_tok3 * even_pos + 0.05 * rng.normal(size=(B, n)).astype(np.float32)
    mlp0[:, :, 1] = 3.0 * m_tok3 * odd_pos + 0.05 * rng.normal(size=(B, n)).astype(np.float32)
    # Note: rank-1 SVD of `[m_tok3*even, m_tok3*odd]` has singular vector `[1/sqrt2, 1/sqrt2]` -> `m_tok3`!

    # 2) Cross-layer RelP producer -> consumer community:
    #    L0 MLP 2 (producer) -> L1 MLP 0, L1 MLP 1 (consumers), all firing cleanly on `in == 5`.
    #    Keep L1 MLP 0 and L1 MLP 1 uncorrelated in layer 1 alone by splitting across half-sequence
    #    so single-layer L1 act-ball doesn't swallow them first; cross-layer L0 MLP 2 -> L1 MLP 0/1 carries it!
    m_tok5 = (x_np == 5).astype(np.float32)
    mlp0[:, :, 2] = 3.0 * m_tok5 + 0.05 * rng.normal(size=(B, n)).astype(np.float32)
    mlp0[:, :, 3] = 0.0  # dead/silent
    mlp1 = np.zeros((B, n, 4), dtype=np.float32)
    mlp1[:, :, 0] = 2.5 * m_tok5 * even_pos + 0.05 * rng.normal(size=(B, n)).astype(np.float32)
    mlp1[:, :, 1] = 2.5 * m_tok5 * odd_pos + 0.05 * rng.normal(size=(B, n)).astype(np.float32)
    mlp1[:, :, 2] = 0.0
    mlp1[:, :, 3] = 0.0

    # Verify pairwise |corr(mlp0[0], mlp0[1])| < 0.45 so activation-ball clustering cannot group them
    a0 = mlp0[:vs, :, 0].reshape(-1) - mlp0[:vs, :, 0].mean()
    a1 = mlp0[:vs, :, 1].reshape(-1) - mlp0[:vs, :, 1].mean()
    assert abs(float(np.dot(a0, a1) / (np.linalg.norm(a0) * np.linalg.norm(a1)))) < 0.45

    ov_zero = torch.zeros((B, n, 2), dtype=torch.float32)
    base_run = interp.Run(
        logits=torch.zeros((B, n, V), dtype=torch.float32),
        resid={
            "L0 attn": torch.zeros((B, n, d)),
            "L0 mlp": torch.zeros((B, n, d)),
            "L1 attn": torch.zeros((B, n, d)),
            "L1 mlp": torch.zeros((B, n, d)),
            "output": torch.zeros((B, n, d)),
        },
        layers=[
            {"mixer": "btga", "ov": ov_zero, "mlp": torch.from_numpy(mlp0)},
            {"mixer": "btga", "ov": ov_zero, "mlp": torch.from_numpy(mlp1)},
        ],
        writes={},
        units={},
    )

    ug_edges = [
        # Within-layer co-target edges for L0 MLP 0 & L0 MLP 1 (same target & sign -> cos = 1.0)
        {"source": "L0 MLP 0", "target": "L1 MLP 3", "side": "up", "share": 0.35, "sign": 1.0},
        {"source": "L0 MLP 1", "target": "L1 MLP 3", "side": "up", "share": 0.35, "sign": 1.0},
        # Cross-layer carry edges L0 MLP 2 -> L1 MLP 0 and L1 MLP 1 (side in v/gate/up, share >= 0.08)
        {"source": "L0 MLP 2", "target": "L1 MLP 0", "side": "gate", "share": 0.42, "sign": 1.0},
        {"source": "L0 MLP 2", "target": "L1 MLP 1", "side": "up", "share": 0.38, "sign": 1.0},
    ]

    scores = {
        "ov": np.zeros((2, 1, 2), dtype=np.float64),
        "mlp": np.ones((2, 4), dtype=np.float64),
    }
    claimed_ov: set[tuple[int, int, int]] = set()
    claimed_mlp: set[tuple[int, int]] = set()
    lifted_unit_dof: dict[str, int] = {}
    unit_to_stream: dict[str, str] = {}
    stream_info: dict[str, dict] = {}
    stream_exprs: list[tuple[str, object, str, str]] = []
    combine_rules: list[tuple[object, str]] = []
    circuits: list[ledger._CircuitEntry] = []
    used_names: set[str] = set()

    causal_calls: list[list[str]] = []

    def _mock_kl_on_off(mask_va: np.ndarray, *, ablate: dict[str, torch.Tensor]) -> tuple[float, float]:
        causal_calls.append(sorted(ablate.keys()))
        return 0.05, 0.001

    cfg = ledger.DecompileConfig(strict_dof=True, verify_subcircuit=True, skip_local_causal=False)
    dev = torch.device("cpu")
    dt = torch.float32
    W_E_dt = torch.from_numpy(embed)
    W_U_dt = torch.from_numpy(reads)

    added = _lift_subspace_coop_banks(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=None,
        layer_range=(0, 2),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, circuits=circuits, used_names=used_names,
        rho_out_tr=1.0,
        val_kl_on_off=_mock_kl_on_off,
        ug_edges=ug_edges,
    )

    # Check within-layer RelP-community bank emitted
    within = [c for c in added if c.metrics.get("source") == "relp-community" and not c.metrics.get("cross_layer")]
    assert len(within) >= 1
    assert set(within[0].units) == {"L0 MLP 0", "L0 MLP 1"}
    assert within[0].layers == [0]
    assert within[0].expr_dof < within[0].bank_dof
    assert within[0].metrics["r2_va"] >= 0.22

    # Check cross-layer RelP-community bank emitted
    cross = [c for c in added if c.metrics.get("source") == "relp-community" and c.metrics.get("cross_layer")]
    assert len(cross) >= 1
    assert set(cross[0].units) == {"L0 MLP 2", "L1 MLP 0", "L1 MLP 1"}
    assert cross[0].layers == [0, 1]
    assert cross[0].expr_dof < cross[0].bank_dof
    assert cross[0].metrics["r2_va"] >= 0.22
    assert len(causal_calls) >= 2

    # Every unit cleanly claimed without double-claiming
    for u_l, u_m in [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]:
        assert (u_l, u_m) in claimed_mlp
        assert f"L{u_l} MLP {u_m}" in unit_to_stream

    # All emitted expressions form a 100% legal shrdlu v4 program
    prog = _make_shrdlu_program_for_streams("btga", n, V, stream_exprs)
    assert shrdlu.check_program(prog) == []


# ================================================================================================
# Move 2b: Stage 2B bGDN Physics (rho_eff, struct_classes EMA/since, depth counter, semantic KV)
# ================================================================================================


def test_bgdn_physics_rho_eff_struct_depth_and_semantic_kv():
    """`_lift_bgdn_multislot_kv` lifts:
    1. Effective decay `rho_eff` EMA even when raw `a_med` is near 0.99;
    2. Structural token-class EMA and delimiter `since` via `struct_classes`;
    3. Signed balanced depth counter (`prefix-sum` / `scan~` over `(cond ...)`);
    4. Semantic-keyed KV (`dict-lookup`) over a lifted upstream discrete/boolean stream.
    All emitted expressions pass `shrdlu.check_program == []` and `expr_dof < bank_dof`."""
    rng = np.random.default_rng(202)
    # Build a 24-token vocabulary with clear structural classes (newline, digits, punct, brackets, words)
    vocab_strs = [
        "<bos>", "\n", "0", "1", "2", "3", ".", ",", ";", "!",
        "(", "[", ")", "]", " ", "  ",
        " the", " cat", " sat", " on", " mat", " dog", " run", " end",
    ]
    V = len(vocab_strs)
    d = 24
    n = 20
    B = 64
    vs = B // 2
    decode_tok = lambda tid: vocab_strs[int(tid)]
    struct_classes = _build_structural_token_classes(V, decode_tok)
    assert any(sc["name"] == "newline" for sc in struct_classes)
    assert any(sc["name"] == "ascii_digit" for sc in struct_classes)
    assert any(sc["name"] == "open_bracket" for sc in struct_classes)

    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)

    # 4 bGDN heads in layer 0, each head testing one of the 4 new Move-2b mechanisms:
    #   Head 0: Effective decay `rho_eff ~ 0.60` EMA on token 16 (" the") while raw `alpha_med = 0.992`
    #   Head 1: Structural class `ascii_digit` EMA (ch 0) + structural `newline` `since` counter (ch 1)
    #   Head 2: Signed balanced bracket depth counter (`open_bracket` +1 vs `close_bracket` -1, `a_med = 0.98`)
    #   Head 3: Semantic-keyed KV (`dict-lookup`) keyed on an upstream boolean stream `sem_flag`
    H, D = 4, 2
    l0 = _make_bgdn_layer(d, heads=H, head_dim=D, mlp_dim=2, conv_k=4)
    for h in range(H):
        for c in range(D):
            l0.ov[h, c, 0] = rng.normal(0.0, 0.1, d).astype(np.float32)
            l0.ov[h, c, 1] = rng.normal(0.0, 0.1, d).astype(np.float32)
            l0.ov[h, c, 2] = rng.normal(0.0, 0.2, d).astype(np.float32)
            l0.k[h, c] = rng.normal(0.0, 0.1, d).astype(np.float32)
            l0.q[h, c] = rng.normal(0.0, 0.1, d).astype(np.float32)
        l0.a_read[h] = rng.normal(0.0, 0.1, d).astype(np.float32)
        l0.b_read[h] = rng.normal(0.0, 0.1, d).astype(np.float32)

    # Head 0: W_v[0, 0] reads token 16 strongly
    l0.ov[0, 0, 1] = 0.0
    l0.ov[0, 0, 1, 16] = 5.0
    l0.ov[0, 1, 2] = 0.0  # silence ch 1

    # Head 1: W_v[1, 0] strongly aligned with `ascii_digit` tokens [2, 3, 4, 5];
    #         a_read[1] strongly aligned with `newline` token [1]
    l0.ov[1, 0, 1] = 0.0
    for td in (2, 3, 4, 5):
        l0.ov[1, 0, 1, td] = 5.0
    l0.a_read[1] = 0.0
    l0.a_read[1, 1] = -6.0  # negative peak on newline -> reset

    # Head 2: W_v[2, 0] has strong positive peaks on open brackets (10, 11) and negative on close brackets (12, 13)
    l0.ov[2, 0, 1] = 0.0
    l0.ov[2, 0, 1, 10] = 6.0
    l0.ov[2, 0, 1, 11] = 6.0
    l0.ov[2, 0, 1, 12] = -6.0
    l0.ov[2, 0, 1, 13] = -6.0
    l0.ov[2, 1, 2] = 0.0

    # Head 3: k_read & q_read aligned to upstream semantic stream `sem_flag`'s write_dir (dim 23),
    #         k_conv has lag 1 (write value under previous token's semantic flag, query with current flag!),
    #         W_v[3, 0] reads token 17 (" cat")
    sem_write_dir = np.zeros(d, dtype=np.float32)
    sem_write_dir[23] = 1.0
    l0.k_conv[3, :, :] = 0.0
    l0.k_conv[3, :, -2] = 1.0  # lag-1 key conv
    l0.k[3, 0] = 0.0
    l0.k[3, 0, 23] = 5.0
    l0.q[3, 0] = 0.0
    l0.q[3, 0, 23] = 5.0
    l0.ov[3, 0, 1] = 0.0
    l0.ov[3, 0, 1, 17] = 5.0
    l0.ov[3, 1, 2] = 0.0

    lst = asm.Listing(
        arch="hybrid", n=n, readout="all", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=2, d=d, vocab=V, out=V, conv_size=4,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[l0], reads=reads,
    )

    # Sample token sequences with balanced frequency of structural tokens
    x_np = rng.integers(1, V, size=(B, n), dtype=np.int64)
    x_tr, x_va = x_np[:vs], x_np[vs:]

    # Upstream semantic boolean stream `sem_flag`: True when token is in {6, 7, 8, 9} (punctuation)
    sem_bool_all = np.isin(x_np, [6, 7, 8, 9])
    sem_bool_tr, sem_bool_va = sem_bool_all[:vs], sem_bool_all[vs:]

    # Build exact target activations per head:
    ov_np = np.zeros((B, n, H * D), dtype=np.float32)
    alpha_np = np.zeros((B, n, H), dtype=np.float32)
    beta_np = np.full((B, n, H), 0.5, dtype=np.float32)

    # Head 0: raw alpha = 0.992 (very high!), but actual OV follows EMA with rho_eff = 0.60!
    alpha_np[:, :, 0] = 0.992
    v_tok16 = (x_np == 16).astype(np.float64)
    ov_np[:, :, 0 * D + 0] = ((1.0 - 0.60) * _sim_accum_decay(0.60, v_tok16)).astype(np.float32)

    # Head 1: alpha = 0.80, ch 0 = EMA(0.80, is_digit), ch 1 = since(newline)
    alpha_np[:, :, 1] = 0.80
    v_digit = np.isin(x_np, [2, 3, 4, 5]).astype(np.float64)
    ov_np[:, :, 1 * D + 0] = ((1.0 - 0.80) * _sim_accum_decay(0.80, v_digit)).astype(np.float32)
    ov_np[:, :, 1 * D + 1] = _sim_reset_count(x_np == 1).astype(np.float32)

    # Head 2: alpha = 0.98 -> exact signed balanced bracket depth counter `(prefix-sum (cond ...))`
    alpha_np[:, :, 2] = 0.98
    step_br = np.isin(x_np, [10, 11]).astype(np.float64) - np.isin(x_np, [12, 13]).astype(np.float64)
    ov_np[:, :, 2 * D + 0] = _sim_accum_decay(1.0, step_br).astype(np.float32)

    # Head 3: alpha = 0.99 -> semantic-keyed dict-lookup on `prev(sem_flag, 1) -> in == 17`, queried by `sem_flag`
    alpha_np[:, :, 3] = 0.99
    v_tok17 = (x_np == 17).astype(np.float64)
    sem_k_lag1 = np.full_like(x_np, -1, dtype=np.int64)
    sem_k_lag1[:, 1:] = sem_bool_all[:, :-1].astype(np.int64)
    kv_sem_all, _ = _sim_kv_get(
        sem_k_lag1, v_tok17, sem_bool_all.astype(np.int64),
        decay=1.0, mode="overwrite",
    )
    ov_np[:, :, 3 * D + 0] = kv_sem_all.astype(np.float32)

    base_run = interp.Run(
        logits=torch.zeros((B, n, V), dtype=torch.float32),
        resid={"output": torch.zeros((B, n, d))},
        layers=[{
            "mixer": "bgdn",
            "ov": torch.from_numpy(ov_np),
            "alpha": torch.from_numpy(alpha_np),
            "beta": torch.from_numpy(beta_np),
            "mlp": torch.zeros((B, n, 2), dtype=torch.float32),
        }],
        writes={},
        units={},
    )

    scores = {
        "ov": np.ones((1, H, D), dtype=np.float64),
        "mlp": np.zeros((1, 2), dtype=np.float64),
    }
    claimed_ov: set[tuple[int, int, int]] = set()
    claimed_mlp: set[tuple[int, int]] = set()
    lifted_unit_dof: dict[str, int] = {}
    unit_to_stream: dict[str, str] = {}
    stream_info: dict[str, dict] = {
        "sem_flag": {
            "kind": "bool",
            "act_tr": sem_bool_tr.astype(np.float64),
            "act_va": sem_bool_va.astype(np.float64),
            "bool_tr": sem_bool_tr,
            "bool_va": sem_bool_va,
            "gloss": "punctuation semantic flag",
            "layer": -1,
            "sublayer": "embed",
            "write_dir": sem_write_dir,
        },
    }
    materialized: set[str] = set()
    stream_exprs: list[tuple[str, object, str, str]] = [
        ("sem_flag", ["in?", "in", ["vec", 6, 7, 8, 9]], "feat", "punctuation semantic flag"),
    ]
    combine_rules: list[tuple[object, str]] = []
    circuits: list[ledger._CircuitEntry] = []
    used_names: set[str] = {"sem_flag"}

    cfg = ledger.DecompileConfig(strict_dof=True, verify_subcircuit=True, skip_local_causal=False)
    added = _lift_bgdn_multislot_kv(
        lst, base_run, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32, cfg=cfg, scores=scores,
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(0, 1),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, circuits=circuits, used_names=used_names,
        rho_out_tr=1.0,
        decode_token=decode_tok,
        val_kl_on_off=lambda mask_va, **kw: (0.05, 0.001),
        materialize_stream=lambda sn: materialized.add(sn),
        struct_classes=struct_classes,
    )

    by_unit = {u: c for c in added for u in c.units}

    # 1. Head 0.0: effective decay rho_eff ~ 0.60 lifted as EMA (even though a_med=0.992!)
    assert "L0 OV 0.0" in by_unit
    c0 = by_unit["L0 OV 0.0"]
    assert c0.kind == "bgdn-ema"
    assert isinstance(c0.expr, list) and c0.expr[0] == "ema"
    assert 0.20 <= float(c0.expr[1]) <= 0.994
    assert float(c0.expr[1]) < 0.85  # came from rho_eff autocorrelation, not raw 0.992!
    assert "rho_eff" in c0.metrics

    # 2. Head 1.0 & 1.1: structural class EMA (digits) and delimiter `since` (newline)
    assert "L0 OV 1.0" in by_unit
    c10 = by_unit["L0 OV 1.0"]
    assert c10.kind == "bgdn-ema"
    assert "class:ascii_digit" in c10.gloss
    assert "L0 OV 1.1" in by_unit
    c11 = by_unit["L0 OV 1.1"]
    assert c11.kind == "bgdn-counter"
    assert isinstance(c11.expr, list) and c11.expr[0] == "since"

    # 3. Head 2.0: signed balanced depth counter (`prefix-sum` or `scan~` over `(cond ...)`)
    assert "L0 OV 2.0" in by_unit
    c20 = by_unit["L0 OV 2.0"]
    assert c20.kind == "bgdn-depth"
    assert isinstance(c20.expr, list) and c20.expr[0] in ("prefix-sum", "scan~")

    # 4. Head 3.0: semantic-keyed KV referencing upstream `sem_flag`
    assert "L0 OV 3.0" in by_unit
    c30 = by_unit["L0 OV 3.0"]
    assert c30.kind == "bgdn-kv"
    assert "sem_flag" in materialized
    assert "sem_flag" in repr(c30.expr)

    # All emitted expressions must strictly satisfy `expr_dof < bank_dof`, pass `shrdlu.check_program`,
    # and execute cleanly in `shrdlu.eval_program`!
    for c_item in added:
        assert c_item.expr_dof < c_item.bank_dof
    prog = _make_shrdlu_program_for_streams("hybrid", n, V, stream_exprs)
    assert shrdlu.check_program(prog) == []
    ev = shrdlu.eval_program(prog, torch.from_numpy(x_va))
    assert ev.value.data.shape == (x_va.shape[0], n, V)


def test_bgdn_decaying_signed_depth_counter_and_unroll_rho_eff():
    """`_lift_bgdn_multislot_kv` lifts a decaying signed depth counter `(scan~ dec (cond ...))` when
    `0.88 <= a_med < 0.96`, strictly beating positive-only and negative-only scans, and verifies
    exact `shrdlu.check_program == []` and `shrdlu.eval_program` execution."""
    rng = np.random.default_rng(209)
    d, V, n, B = 16, 16, 20, 48
    vs = B // 2
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)

    l0 = _make_bgdn_layer(d, heads=1, head_dim=2, mlp_dim=2, conv_k=4)
    l0.ov[0, 0, 1] = 0.0
    l0.ov[0, 0, 1, 2] = 6.0
    l0.ov[0, 0, 1, 3] = -6.0
    l0.ov[0, 0, 2] = rng.normal(0.0, 0.2, d).astype(np.float32)
    l0.ov[0, 1, 2] = 0.0

    lst = asm.Listing(
        arch="hybrid", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V, conv_size=4,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[l0], reads=reads,
    )
    x_np = rng.integers(0, V, size=(B, n), dtype=np.int64)
    x_tr, x_va = x_np[:vs], x_np[vs:]
    dec_true = 0.91
    step = (x_np == 2).astype(np.float64) - (x_np == 3).astype(np.float64)
    ov_np = np.zeros((B, n, 2), dtype=np.float32)
    ov_np[:, :, 0] = _sim_accum_decay(dec_true, step).astype(np.float32)
    alpha_np = np.full((B, n, 1), dec_true, dtype=np.float32)
    beta_np = np.full((B, n, 1), 0.3, dtype=np.float32)

    base_run = interp.Run(
        logits=torch.zeros((B, n, V), dtype=torch.float32),
        resid={"output": torch.zeros((B, n, d))},
        layers=[{
            "mixer": "bgdn",
            "ov": torch.from_numpy(ov_np),
            "alpha": torch.from_numpy(alpha_np),
            "beta": torch.from_numpy(beta_np),
            "mlp": torch.zeros((B, n, 2), dtype=torch.float32),
        }],
        writes={},
        units={},
    )
    stream_exprs: list[tuple[str, object, str, str]] = []
    added = _lift_bgdn_multislot_kv(
        lst, base_run, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=ledger.DecompileConfig(strict_dof=True, verify_subcircuit=True, skip_local_causal=False),
        scores={"ov": np.ones((1, 1, 2), dtype=np.float64), "mlp": np.zeros((1, 2), dtype=np.float64)},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(0, 1),
        claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={},
        stream_info={}, stream_exprs=stream_exprs,
        combine_rules=[], circuits=[], used_names=set(),
        rho_out_tr=1.0,
        val_kl_on_off=lambda mask_va, **kw: (0.04, 0.001),
    )
    assert len(added) == 1
    assert added[0].kind == "bgdn-depth"
    assert isinstance(added[0].expr, list) and added[0].expr[0] == "scan~"
    assert 0.20 <= float(added[0].expr[1]) <= 0.994
    assert added[0].expr_dof < added[0].bank_dof
    prog = _make_shrdlu_program_for_streams("hybrid", n, V, stream_exprs)
    assert shrdlu.check_program(prog) == []
    ev = shrdlu.eval_program(prog, torch.from_numpy(x_va))
    assert ev.value.data.shape == (x_va.shape[0], n, V)


# ================================================================================================
# Move 4a: `peel_active_discover` & hardened `peel_from_prompt`
# ================================================================================================


def test_peel_active_discover_end_to_end_on_hybrid_model():
    """`peel_active_discover` runs corpus + probe + active prompt-zooid discovery + inter-round
    simplification cleanly on a small 2-layer `hybrid` model, keeping cumulative KL bounded
    and producing a valid v4 `.shrdlu` program."""
    rng = np.random.default_rng(303)
    d, V, n = 12, 8, 8
    embed = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        reads[t, t] = 1.2
    reads[4, 8] = 4.0
    reads[5, 9] = 4.0

    # Layer 0: bGDN with one clean MLP circuit (fires on in == 1, writes slot 8) + one dead unit
    l0 = _make_bgdn_layer(d, heads=1, head_dim=2, mlp_dim=2, conv_k=2)
    l0.mlp[0, 0, 1] = 4.0
    l0.mlp[0, 1, 1] = 4.0
    l0.mlp[0, 2, 8] = 2.0
    l0.mlp[0, 0, 0] = -1.0
    l0.mlp[0, 1, 0] = -1.0
    l0.mlp[0, 0, 2] = -0.5

    # Layer 1: bTGA with one clean MLP circuit (fires on in == 2, writes slot 9)
    l1 = _make_btga_layer(d, heads=1, head_dim=2, mlp_dim=2)
    l1.mlp[0, 0, 2] = 4.0
    l1.mlp[0, 1, 2] = 4.0
    l1.mlp[0, 2, 9] = 2.0
    l1.mlp[0, 0, 0] = -1.0
    l1.mlp[0, 1, 0] = -1.0
    l1.mlp[0, 0, 3] = -0.5

    lst = asm.Listing(
        arch="hybrid", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V, conv_size=2,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[l0, l1], reads=reads,
    )

    gen = torch.Generator().manual_seed(42)
    x_general = torch.randint(0, V, (32, n), generator=gen)
    x_probe_code = torch.randint(0, V, (16, n), generator=gen)
    x_probe_code[:, 1] = 1
    x_probe_code[:, 3] = 2

    # 1. Verify hardened `peel_from_prompt` handles 1D `[T]`, 2D `[1, T]`, and `x_eval_guard` cleanly
    ckpt_p = peel.DecompileCheckpoint(lst)
    pcfg_p = peel.PeelConfig(max_commits_per_step=2, max_cum_kl=0.08, max_cum_tail_kl=0.15)
    rec_1d = peel.peel_from_prompt(ckpt_p, x_probe_code[0], x_general, x_eval_guard=x_general[16:24], cfg=pcfg_p)
    assert "cum_kl" in rec_1d and "pruned_dead" in rec_1d
    rec_2d = peel.peel_from_prompt(ckpt_p, x_probe_code[:1], x_general, cfg=pcfg_p)
    assert "cum_kl" in rec_2d

    # 2. Verify `peel_active_discover` end-to-end (with auto-selected active prompts `prompts=None`)
    ckpt = peel.DecompileCheckpoint(lst)
    pcfg = peel.PeelConfig(
        simplify_first=True,
        max_commits_per_step=4,
        max_cum_kl=0.08,
        max_cum_tail_kl=0.15,
    )
    report = peel.peel_active_discover(
        ckpt,
        x_general,
        prompts=None,
        probe_batches={"code": x_probe_code},
        cfg=pcfg,
        layers_per_band=1,
        max_rounds=2,
        max_prompts_per_domain=2,
        simplify_between_rounds=True,
    )

    assert "final" in report
    assert "rounds" in report and len(report["rounds"]) >= 1
    assert "peeled_units" in report
    assert "simplified_removed_units" in report
    assert "explained_fraction" in report
    assert "total_explained_fraction" in report
    assert "elapsed_s" in report

    for r_log in report["rounds"]:
        assert "corpus" in r_log
        assert "probes" in r_log
        assert "prompt_discovery" in r_log
        assert "simplify_round" in r_log

    # Cumulative KL must stay strictly bounded within budget
    assert float(report["final"]["cum_kl"]) <= pcfg.max_cum_kl + 1e-6

    # Built `.shrdlu` program must typecheck with zero errors
    prog = ckpt.build_program(simplify=True, seq_len=n)
    assert shrdlu.check_program(prog) == []

    # 3. Also verify explicit `prompts` dict (mixing 1D `[T]` and 2D `[1, T]` tensors)
    ckpt_exp = peel.DecompileCheckpoint(lst)
    report_exp = peel.peel_active_discover(
        ckpt_exp,
        x_general,
        prompts={"code": [x_probe_code[0], x_probe_code[1:2]]},
        probe_batches=None,
        cfg=pcfg,
        layers_per_band=2,
        max_rounds=1,
        max_prompts_per_domain=2,
        simplify_between_rounds=False,
    )
    assert float(report_exp["final"]["cum_kl"]) <= pcfg.max_cum_kl + 1e-6
    assert shrdlu.check_program(ckpt_exp.build_program(simplify=True, seq_len=n)) == []


# ================================================================================================
# Adversarial Audit Regression Tests (P0 / P1 / P2)
# ================================================================================================


def test_bgdn_depth_int_stream_feeds_downstream_scan_dict_tilde():
    """P0-1: Integer `bgdn-depth` (`prefix-sum`) is recorded as `kind == 'int'` (not `'real'`),
    and a downstream decaying `scan-dict~` reading it wraps it in `(real ...)` so
    `shrdlu.check_program == []` and `shrdlu.eval_program` executes cleanly. Also verifies
    `_sim_kv_match` handles negative integer keys when explicit valid masks are supplied."""
    rng = np.random.default_rng(401)
    d, V, n, B = 16, 16, 18, 48
    vs = B // 2
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)

    # Layer 0: integer balanced depth counter on tokens 2 (+1) vs 3 (-1), writing along dim 14
    l0 = _make_bgdn_layer(d, heads=1, head_dim=2, mlp_dim=2, conv_k=4)
    l0.ov[0, 0, 1] = 0.0
    l0.ov[0, 0, 1, 2] = 6.0
    l0.ov[0, 0, 1, 3] = -6.0
    l0.ov[0, 0, 2] = 0.0
    l0.ov[0, 0, 2, 14] = 2.0
    l0.ov[0, 1, 2] = 0.0

    # Layer 1: decaying `scan-dict~` (a_med=0.80 < 0.94) keyed on raw `in`, value read from dim 14 (`depth`)
    l1 = _make_bgdn_layer(d, heads=1, head_dim=2, mlp_dim=2, conv_k=4)
    l1.k_conv[0, :, :] = 0.0
    l1.k_conv[0, :, -2] = 1.0  # lag-1 key
    l1.k[0, 0] = rng.normal(0.0, 0.2, d).astype(np.float32)
    l1.q[0, 0] = rng.normal(0.0, 0.2, d).astype(np.float32)
    l1.ov[0, 0, 1] = 0.0
    l1.ov[0, 0, 1, 14] = 5.0  # strongly aligned with L0 depth's write_dir!
    l1.ov[0, 0, 2] = rng.normal(0.0, 0.2, d).astype(np.float32)
    l1.ov[0, 1, 2] = 0.0

    lst = asm.Listing(
        arch="hybrid", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V, conv_size=4,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[l0, l1], reads=reads,
    )

    x_np = rng.integers(0, V, size=(B, n), dtype=np.int64)
    x_tr, x_va = x_np[:vs], x_np[vs:]

    # Exact layer-0 integer balanced depth activation
    step_all = (x_np == 2).astype(np.float64) - (x_np == 3).astype(np.float64)
    depth_all = _sim_accum_decay(1.0, step_all)
    ov0 = np.zeros((B, n, 2), dtype=np.float32)
    ov0[:, :, 0] = depth_all.astype(np.float32)
    a0 = np.full((B, n, 1), 0.98, dtype=np.float32)
    b0 = np.full((B, n, 1), 0.5, dtype=np.float32)

    # Exact layer-1 decaying `scan-dict~` (decay=0.80, mode="overwrite") with value = depth_all!
    dec1 = 0.80
    k_lag1 = np.full_like(x_np, -1)
    k_lag1[:, 1:] = x_np[:, :-1]
    kv1_all, _ = _sim_kv_get(k_lag1, depth_all, x_np, decay=dec1, mode="overwrite")
    ov1 = np.zeros((B, n, 2), dtype=np.float32)
    ov1[:, :, 0] = kv1_all.astype(np.float32)
    a1 = np.full((B, n, 1), dec1, dtype=np.float32)
    b1 = np.full((B, n, 1), 0.5, dtype=np.float32)

    base_run = interp.Run(
        logits=torch.zeros((B, n, V), dtype=torch.float32),
        resid={"output": torch.zeros((B, n, d))},
        layers=[
            {"mixer": "bgdn", "ov": torch.from_numpy(ov0), "alpha": torch.from_numpy(a0), "beta": torch.from_numpy(b0), "mlp": torch.zeros((B, n, 2))},
            {"mixer": "bgdn", "ov": torch.from_numpy(ov1), "alpha": torch.from_numpy(a1), "beta": torch.from_numpy(b1), "mlp": torch.zeros((B, n, 2))},
        ],
        writes={},
        units={},
    )

    stream_info: dict[str, dict] = {}
    stream_exprs: list[tuple[str, object, str, str]] = []
    added = _lift_bgdn_multislot_kv(
        lst, base_run, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=ledger.DecompileConfig(strict_dof=True, verify_subcircuit=True, skip_local_causal=False),
        scores={"ov": np.ones((2, 1, 2), dtype=np.float64), "mlp": np.zeros((2, 2), dtype=np.float64)},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(0, 2),
        claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={},
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=[], circuits=[], used_names=set(),
        rho_out_tr=1.0,
        val_kl_on_off=lambda mask_va, **kw: (0.05, 0.001),
    )

    c_l0 = [c for c in added if c.layer == 0 and c.kind == "bgdn-depth"]
    c_l1 = [c for c in added if c.layer == 1 and c.kind == "bgdn-kv"]
    assert len(c_l0) == 1
    assert stream_info[c_l0[0].name]["kind"] == "int"
    assert len(c_l1) == 1
    assert "scan-dict~" in repr(c_l1[0].expr)
    assert ["real", c_l0[0].name] in c_l1[0].expr[1]

    prog = _make_shrdlu_program_for_streams("hybrid", n, V, stream_exprs)
    assert shrdlu.check_program(prog) == []
    ev = shrdlu.eval_program(prog, torch.from_numpy(x_va))
    assert ev.value.data.shape == (x_va.shape[0], n, V)

    # Also verify `_sim_kv_match` matches negative integer keys accurately when `k_valid`/`q_valid` are passed
    k_neg = np.array([[-2, -1, 0, -2]], dtype=np.int64)
    q_neg = np.array([[-2, -1, -2, -1]], dtype=np.int64)
    valid_m, found_m, s_star_m = _sim_kv_match(
        k_neg, q_neg, k_valid=np.ones_like(k_neg, dtype=bool), q_valid=np.ones_like(q_neg, dtype=bool),
    )
    assert found_m.all()
    assert s_star_m.tolist() == [[0, 1, 0, 1]]


def test_bgdn_dyn_dec_expr_materializes_rst_deps():
    """P0-2: When dynamic decay `dyn_dec_expr` embeds an upstream boolean stream `rst_stream`,
    its dependency is included in `deps` and materialized via `materialize_stream` before emission."""
    rng = np.random.default_rng(402)
    d, V, n, B = 16, 16, 18, 48
    vs = B // 2
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)

    rst_dir = np.zeros(d, dtype=np.float32)
    rst_dir[15] = 1.0

    l0 = _make_bgdn_layer(d, heads=1, head_dim=2, mlp_dim=2, conv_k=4)
    # Keep a_read aligned ONLY with upstream `rst_stream` (dim 15), zero on token dims 0..14
    l0.a_read[0] = 0.0
    l0.a_read[0, 15] = 5.0
    l0.b_read[0] = 0.0
    l0.k_conv[0, :, :] = 0.0
    l0.k_conv[0, :, -2] = 1.0  # lag-1 key
    l0.k[0, 0] = rng.normal(0.0, 0.2, d).astype(np.float32)
    l0.q[0, 0] = rng.normal(0.0, 0.2, d).astype(np.float32)
    l0.ov[0, 0, 1] = 0.0
    l0.ov[0, 0, 1, 4] = 6.0  # value token 4
    l0.ov[0, 0, 2] = rng.normal(0.0, 0.2, d).astype(np.float32)
    l0.ov[0, 1, 2] = 0.0

    lst = asm.Listing(
        arch="hybrid", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V, conv_size=4,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[l0], reads=reads,
    )

    x_np = rng.integers(0, 15, size=(B, n), dtype=np.int64)
    x_tr, x_va = x_np[:vs], x_np[vs:]
    # Upstream boolean reset stream defined by position parity / token combo (NOT a single token peak)
    rst_bool = ((x_np % 5) == 0) & (np.arange(n)[None, :] > 0)
    alpha_np = np.where(rst_bool, 0.20, 0.90).astype(np.float32)[:, :, None]
    beta_np = np.full((B, n, 1), 0.5, dtype=np.float32)

    k_lag1 = np.full_like(x_np, -1)
    k_lag1[:, 1:] = x_np[:, :-1]
    v_tok4 = (x_np == 4).astype(np.float64)
    kv_all, _ = _sim_kv_get(
        k_lag1, v_tok4, x_np,
        decay=np.where(rst_bool, 0.20, 0.90),
        mode="overwrite",
    )
    ov_np = np.zeros((B, n, 2), dtype=np.float32)
    ov_np[:, :, 0] = kv_all.astype(np.float32)

    base_run = interp.Run(
        logits=torch.zeros((B, n, V), dtype=torch.float32),
        resid={"output": torch.zeros((B, n, d))},
        layers=[{
            "mixer": "bgdn",
            "ov": torch.from_numpy(ov_np),
            "alpha": torch.from_numpy(alpha_np),
            "beta": torch.from_numpy(beta_np),
            "mlp": torch.zeros((B, n, 2), dtype=torch.float32),
        }],
        writes={},
        units={},
    )

    stream_info: dict[str, dict] = {
        "rst_up": {
            "kind": "bool",
            "act_tr": rst_bool[:vs].astype(np.float64),
            "act_va": rst_bool[vs:].astype(np.float64),
            "bool_tr": rst_bool[:vs],
            "bool_va": rst_bool[vs:],
            "gloss": "upstream reset boundary",
            "layer": -1,
            "sublayer": "embed",
            "write_dir": rst_dir,
        },
    }
    materialized: list[str] = []
    stream_exprs: list[tuple[str, object, str, str]] = [
        ("rst_up", ["and", ["in?", "in", ["vec", 0, 5, 10]], [">", ["cur-pos"], 0]], "feat", "upstream reset"),
    ]

    added = _lift_bgdn_multislot_kv(
        lst, base_run, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=ledger.DecompileConfig(strict_dof=True, verify_subcircuit=True, skip_local_causal=False),
        scores={"ov": np.ones((1, 1, 2), dtype=np.float64), "mlp": np.zeros((1, 2), dtype=np.float64)},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(0, 1),
        claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={},
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=[], circuits=[], used_names={"rst_up"},
        rho_out_tr=1.0,
        val_kl_on_off=lambda mask_va, **kw: (0.05, 0.001),
        materialize_stream=lambda sn: materialized.append(sn),
    )

    kv_circs = [c for c in added if c.kind == "bgdn-kv"]
    assert len(kv_circs) == 1
    assert "rst_up" in repr(kv_circs[0].expr)
    assert "rst_up" in materialized
    prog = _make_shrdlu_program_for_streams("hybrid", n, V, stream_exprs)
    assert shrdlu.check_program(prog) == []


def test_relp_community_prunes_unrelated_passenger_units():
    """P1-5/P1-6: An unrelated passenger unit attached via a spurious RelP edge (even with 20x
    larger activation variance!) MUST be pruned from both within-layer and cross-layer
    RelP-community banks rather than swallowed."""
    rng = np.random.default_rng(403)
    d, V, n, B = 16, 16, 12, 48
    vs = B // 2
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)

    l0 = _make_btga_layer(d, heads=1, head_dim=2, mlp_dim=5)
    l1 = _make_btga_layer(d, heads=1, head_dim=2, mlp_dim=4)
    for m in range(5):
        l0.mlp[m, 0] = rng.normal(0.0, 0.2, d).astype(np.float32)
        l0.mlp[m, 1] = rng.normal(0.0, 0.2, d).astype(np.float32)
        l0.mlp[m, 2] = rng.normal(0.0, 0.2, d).astype(np.float32)
    for m in range(4):
        l1.mlp[m, 0] = rng.normal(0.0, 0.2, d).astype(np.float32)
        l1.mlp[m, 1] = rng.normal(0.0, 0.2, d).astype(np.float32)
        l1.mlp[m, 2] = rng.normal(0.0, 0.2, d).astype(np.float32)
    l0.mlp[0, 0, 3] = l0.mlp[0, 1, 3] = 2.0
    l0.mlp[1, 0, 3] = l0.mlp[1, 1, 3] = 2.0
    l0.mlp[3, 0, 5] = l0.mlp[3, 1, 5] = 2.5

    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=True,
        heads=1, head_dim=2, mlp_dim=5, d=d, vocab=V, out=V,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[l0, l1], reads=reads,
    )
    # Match mlp_dim=5 on l1 as well
    l1.mlp = np.concatenate([l1.mlp, np.zeros((1, 3, d), dtype=np.float32)], axis=0)

    x_np = rng.integers(0, V, size=(B, n), dtype=np.int64)
    # Balance guaranteed fires across even and odd positions so both real units carry ~50% of fires
    x_np[::2, 2] = 3
    x_np[1::2, 3] = 3
    x_np[::2, 4] = 5
    x_np[1::2, 5] = 5
    x_tr, x_va = x_np[:vs], x_np[vs:]

    m_tok3 = (x_np == 3).astype(np.float32)
    m_tok5 = (x_np == 5).astype(np.float32)
    odd_pos = (np.arange(n)[None, :] % 2 == 1).astype(np.float32)
    even_pos = 1.0 - odd_pos

    mlp0 = np.zeros((B, n, 5), dtype=np.float32)
    # True within-layer pair on token 3
    mlp0[:, :, 0] = 2.0 * m_tok3 * even_pos + 0.05 * rng.normal(size=(B, n)).astype(np.float32)
    mlp0[:, :, 1] = 2.0 * m_tok3 * odd_pos + 0.05 * rng.normal(size=(B, n)).astype(np.float32)
    # Unrelated passenger in L0 with 20x larger random noise (NOT correlated with token 3!)
    mlp0[:, :, 2] = 40.0 * rng.normal(size=(B, n)).astype(np.float32)
    # True cross-layer producer on token 5
    mlp0[:, :, 3] = 2.5 * m_tok5 + 0.05 * rng.normal(size=(B, n)).astype(np.float32)
    mlp0[:, :, 4] = 0.0

    mlp1 = np.zeros((B, n, 5), dtype=np.float32)
    # True cross-layer consumers on token 5
    mlp1[:, :, 0] = 2.0 * m_tok5 * even_pos + 0.05 * rng.normal(size=(B, n)).astype(np.float32)
    mlp1[:, :, 1] = 2.0 * m_tok5 * odd_pos + 0.05 * rng.normal(size=(B, n)).astype(np.float32)
    # Unrelated cross-layer passenger in L1 with huge noise!
    mlp1[:, :, 2] = 40.0 * rng.normal(size=(B, n)).astype(np.float32)

    base_run = interp.Run(
        logits=torch.zeros((B, n, V), dtype=torch.float32),
        resid={"output": torch.zeros((B, n, d))},
        layers=[
            {"mixer": "btga", "ov": torch.zeros((B, n, 2)), "mlp": torch.from_numpy(mlp0)},
            {"mixer": "btga", "ov": torch.zeros((B, n, 2)), "mlp": torch.from_numpy(mlp1)},
        ],
        writes={},
        units={},
    )

    ug_edges = [
        # Within-layer fake co-target edge linking passenger L0 MLP 2 to L0 MLP 0 & L0 MLP 1
        {"source": "L0 MLP 0", "target": "L1 MLP 3", "side": "up", "share": 0.35, "sign": 1.0},
        {"source": "L0 MLP 1", "target": "L1 MLP 3", "side": "up", "share": 0.35, "sign": 1.0},
        {"source": "L0 MLP 2", "target": "L1 MLP 3", "side": "up", "share": 0.35, "sign": 1.0},
        # Cross-layer fake carry edge linking passenger L1 MLP 2 into L0 MLP 3 -> L1 MLP 0/1
        {"source": "L0 MLP 3", "target": "L1 MLP 0", "side": "gate", "share": 0.40, "sign": 1.0},
        {"source": "L0 MLP 3", "target": "L1 MLP 1", "side": "up", "share": 0.40, "sign": 1.0},
        {"source": "L0 MLP 3", "target": "L1 MLP 2", "side": "up", "share": 0.40, "sign": 1.0},
    ]

    claimed_mlp: set[tuple[int, int]] = set()
    unit_to_stream: dict[str, str] = {}
    added = _lift_subspace_coop_banks(
        lst, base_run, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=ledger.DecompileConfig(strict_dof=True, verify_subcircuit=True, skip_local_causal=False),
        scores={"ov": np.zeros((2, 1, 2)), "mlp": np.ones((2, 5))},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(0, 2),
        claimed_ov=set(), claimed_mlp=claimed_mlp,
        lifted_unit_dof={}, unit_to_stream=unit_to_stream,
        stream_info={}, stream_exprs=[], combine_rules=[], circuits=[], used_names=set(),
        rho_out_tr=1.0,
        val_kl_on_off=lambda mask_va, **kw: (0.05, 0.001),
        ug_edges=ug_edges,
    )

    within = [c for c in added if c.metrics.get("source") == "relp-community" and not c.metrics.get("cross_layer")]
    cross = [c for c in added if c.metrics.get("source") == "relp-community" and c.metrics.get("cross_layer")]
    assert len(within) == 1
    assert set(within[0].units) == {"L0 MLP 0", "L0 MLP 1"}
    assert "L0 MLP 2" not in within[0].units
    assert (0, 2) not in claimed_mlp

    assert len(cross) == 1
    assert set(cross[0].units) == {"L0 MLP 3", "L1 MLP 0", "L1 MLP 1"}
    assert "L1 MLP 2" not in cross[0].units
    assert (1, 2) not in claimed_mlp


def test_decompile_prompt_reuses_prepared_and_respects_inject_resid(monkeypatch):
    """P0-3: `decompile_prompt` reuses caller `prepared` without rebuilding it, and propagates
    `inject_resid` into base forward, RelP tracing, and causal ablations."""
    d, V, n = 12, 8, 6
    embed = np.zeros((V, d), dtype=np.float32)
    reads = np.zeros((V, d), dtype=np.float32)
    for t in range(V):
        embed[t, t] = 1.0
        reads[t, t] = 1.0
    l0 = _make_bgdn_layer(d, heads=1, head_dim=2, mlp_dim=2, conv_k=2)
    l0.mlp[0, 0, 1] = 3.0
    l0.mlp[0, 1, 1] = 3.0
    l0.mlp[0, 2, 2] = 2.0
    lst = asm.Listing(
        arch="hybrid", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V, conv_size=2,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[l0], reads=reads,
    )
    x_p = torch.tensor([[1, 2, 3, 1, 2, 1]], dtype=torch.long)
    prep = interp.prepare_listing(lst, torch.device("cpu"), torch.float32, logits_only=False)

    # Assert `prepare_listing` is NOT called when a matching `prepared` is passed
    def _fail_prepare(*args, **kwargs):
        raise AssertionError("prepare_listing should not be called when prepared is supplied")

    monkeypatch.setattr(interp, "prepare_listing", _fail_prepare)

    res_no_inj = prompt_mod.decompile_prompt(lst, x_p, prepared=prep, max_zooids=0)
    assert res_no_inj.stats["check_issues"] == []

    # Inject a strong residual push toward token 7 at (0, "mlp") -> top-1 answer must flip to 7!
    inj = {(0, "mlp"): torch.zeros((1, n, d), dtype=torch.float32)}
    inj[(0, "mlp")][:, :, 7] = 500.0
    res_with_inj = prompt_mod.decompile_prompt(lst, x_p, prepared=prep, inject_resid=inj, max_zooids=0)
    assert res_with_inj.stats["check_issues"] == []
    assert res_with_inj.subcircuit_metrics["ans_tok"] == 7
    assert res_with_inj.subcircuit_metrics["ans_tok"] != res_no_inj.subcircuit_metrics["ans_tok"]


def test_bgdn_dense_ema_causal_mask_quantile_fallback():
    """P1-7: When an EMA activation is nonzero (`> 1e-4`) on >95% of validation positions,
    `_lift_bgdn_multislot_kv` falls back to a train-fitted quantile mask instead of skipping
    or failing the causal check."""
    rng = np.random.default_rng(404)
    d, V, n, B = 16, 16, 20, 48
    vs = B // 2
    embed = np.eye(V, d, dtype=np.float32)
    reads = np.eye(V, d, dtype=np.float32)

    l0 = _make_bgdn_layer(d, heads=1, head_dim=2, mlp_dim=2, conv_k=4)
    l0.ov[0, 0, 1] = 0.0
    l0.ov[0, 0, 1, 1] = 6.0
    l0.ov[0, 0, 2] = rng.normal(0.0, 0.2, d).astype(np.float32)
    l0.ov[0, 1, 2] = 0.0

    lst = asm.Listing(
        arch="hybrid", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=2, d=d, vocab=V, out=V, conv_size=4,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[l0], reads=reads,
    )

    x_np = rng.integers(0, V, size=(B, n), dtype=np.int64)
    # Force token 1 at position 0 on EVERY sequence -> EMA(0.90, in == 1) is > 1e-4 at 100% of positions!
    x_np[:, 0] = 1
    x_tr, x_va = x_np[:vs], x_np[vs:]

    dec = 0.90
    ema_all = (1.0 - dec) * _sim_accum_decay(dec, (x_np == 1).astype(np.float64))
    assert float((np.abs(ema_all[vs:]) > 1e-4).mean()) == 1.0  # 100% dense!

    ov_np = np.zeros((B, n, 2), dtype=np.float32)
    ov_np[:, :, 0] = ema_all.astype(np.float32)
    base_run = interp.Run(
        logits=torch.zeros((B, n, V), dtype=torch.float32),
        resid={"output": torch.zeros((B, n, d))},
        layers=[{
            "mixer": "bgdn",
            "ov": torch.from_numpy(ov_np),
            "alpha": torch.full((B, n, 1), dec, dtype=torch.float32),
            "beta": torch.full((B, n, 1), 0.5, dtype=torch.float32),
            "mlp": torch.zeros((B, n, 2), dtype=torch.float32),
        }],
        writes={},
        units={},
    )

    seen_masks: list[tuple[float, float]] = []

    def _record_kl(mask_va: np.ndarray, **kw) -> tuple[float, float]:
        seen_masks.append((float(mask_va.mean()), float((~mask_va).mean())))
        return 0.05, 0.001

    stream_exprs: list[tuple[str, object, str, str]] = []
    added = _lift_bgdn_multislot_kv(
        lst, base_run, x_tr, x_va,
        dev=torch.device("cpu"), dt=torch.float32,
        cfg=ledger.DecompileConfig(strict_dof=True, verify_subcircuit=True, skip_local_causal=False),
        scores={"ov": np.ones((1, 1, 2), dtype=np.float64), "mlp": np.zeros((1, 2), dtype=np.float64)},
        W_E_dt=torch.from_numpy(embed), W_U_dt=torch.from_numpy(reads), rs_lenses=None,
        layer_range=(0, 1),
        claimed_ov=set(), claimed_mlp=set(),
        lifted_unit_dof={}, unit_to_stream={},
        stream_info={}, stream_exprs=stream_exprs,
        combine_rules=[], circuits=[], used_names=set(),
        rho_out_tr=1.0,
        val_kl_on_off=_record_kl,
    )

    assert len(added) == 1
    assert added[0].kind == "bgdn-ema"
    assert len(seen_masks) >= 1
    on_frac, off_frac = seen_masks[0]
    assert 0.05 <= on_frac <= 0.60 and off_frac >= 0.40
    assert shrdlu.check_program(_make_shrdlu_program_for_streams("hybrid", n, V, stream_exprs)) == []
