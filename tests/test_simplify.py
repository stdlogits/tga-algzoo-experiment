import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from tga_algzoo import asm, simplify as simp
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.tasks import sample_batch, step_generator


def _batch(cfg: ModelConfig, n: int = 128, seed: int = 0) -> torch.Tensor:
    x, _ = sample_batch(cfg.task, cfg.seq_len, n, generator=step_generator(seed, 0), input_range=cfg.input_range)
    return x


def test_canonicalize_gauge_exact():
    for cfg in (
        ModelConfig(task="hist", seq_len=6, arch="tga", d_model=8, n_layers=2, n_heads=2, mlp_dim=6),
        ModelConfig(task="median", seq_len=5, arch="tga", d_model=4, n_layers=2, n_heads=1, mlp_dim=4),
    ):
        model = build_model(cfg, seed=1).eval()
        lst = asm.disassemble(model, np.eye(cfg.d_model))
        x = _batch(cfg, 128)
        ref = asm.interpret(lst, x).logits
        canon = simp.canonicalize_gauge(lst)
        new = asm.interpret(canon, x).logits
        if cfg.task_type == "scalar":
            assert torch.allclose(ref, new, atol=1e-5)
        else:
            # Classification readout centering preserves exact softmax probabilities and margins
            assert torch.allclose(ref.softmax(-1), new.softmax(-1), atol=1e-5)
        # Active OV v vectors and MLP up vectors have unit L2 norm
        for l in range(canon.n_layers):
            for h in range(canon.heads):
                for c in range(canon.head_dim):
                    if canon.ov[l, h, c].any():
                        assert np.isclose(np.linalg.norm(canon.ov[l, h, c, 1]), 1.0, atol=1e-5)
            for c in range(canon.mlp_dim):
                if canon.mlp[l, c].any():
                    assert np.isclose(np.linalg.norm(canon.mlp[l, c, 1]), 1.0, atol=1e-5)


def test_simplify_strips_dead_layer_twins_and_unused_slots():
    # Hand-built exact uniform-OV classifier with deliberate redundancy:
    # - 2 layers (L1 completely tiny noise), 2 heads (h1 exact twin of h0), 2 duplicate OVs,
    # - tiny unused pos noise, 4 extra dead slots in d=12.
    rng = np.random.default_rng(7)
    d, H, D, M, L, n, V, C = 12, 2, 6, 4, 2, 6, 4, 4
    embed = np.zeros((V, d), dtype=np.float32)
    for v in range(V):
        embed[v, 0] = 20.0
        embed[v, 1 + v] = 1.0
    pos = (rng.normal(scale=1e-3, size=(n, d))).astype(np.float32)
    qk = (rng.normal(scale=1e-3, size=(L, H, D, 2, d))).astype(np.float32)
    gamma = np.ones((L, H, D), dtype=np.float32)
    ov = np.zeros((L, H, D, 3, d), dtype=np.float32)
    for h in range(2):  # twin heads
        for v in range(V):
            ov[0, h, v, 0, 0] = 4.0  # saturated open gate
            ov[0, h, v, 1, 1 + v] = 1.0
            ov[0, h, v, 2, 5 + v] = 15.0
    # Add tiny noise in dead L1
    ov[1] = rng.normal(scale=1e-3, size=(H, D, 3, d)).astype(np.float32)
    mlp = rng.normal(scale=1e-3, size=(L, M, 3, d)).astype(np.float32)
    reads = np.zeros((C, d), dtype=np.float32)
    for v in range(V):
        reads[v, 5 + v] = 10.0
        reads[v, 0] = 0.05 * v  # deterministic tie-break so tiny QK noise does not decide ties

    lst = asm.Listing(
        n=n, readout="all", causal=False, heads=H, head_dim=D, d=d, vocab=V, out=C,
        embed=embed, pos=pos, qk=qk, gamma=gamma, ov=ov, mlp=mlp, reads=reads,
    )
    cfg = ModelConfig(task="reverse", seq_len=n, arch="tga", d_model=d, n_layers=L, n_heads=H, mlp_dim=M, input_range=V)
    x_cal = _batch(cfg, 256, seed=10)
    x_test = _batch(cfg, 256, seed=11)

    res = simp.simplify(lst, x_cal, keep=0.99, sigfigs=2)
    st = res.report["simplified"]
    assert st["qk"] == 0                  # uniform heads snapped to 0 QK
    assert st["mlp"] == 0                 # dead MLPs removed
    assert st["layers"] == 1              # dead L1 removed
    assert st["heads"] == 1               # twin head merged into 1 head
    assert st["slots"] < d                # unused slots eliminated
    assert not res.listing.pos.any()      # unused pos removed
    assert res.report["agree"] >= 0.99

    # Held-out agreement matches (within finite-sample variance on 256 sequences) and round-trips
    ref_test = asm.interpret(lst, x_test).logits
    new_test = asm.interpret(res.listing, x_test).logits
    assert simp.agreement(ref_test, new_test) >= 0.98

    parsed = asm.parse(res.text(x_cal))
    assert simp.agreement(ref_test, asm.interpret(parsed, x_test).logits) >= 0.98


def test_simplify_preserves_static_positional_qk():
    # Pure static positional reverse head: QK depends ONLY on pos (0 input variance).
    n, d, H, D, V = 4, 8, 1, 8, 4
    embed = np.zeros((V, d), dtype=np.float32)
    pos = np.zeros((n, d), dtype=np.float32)
    for v in range(V):
        embed[v, v] = 2.0
    for t in range(n):
        pos[t, 4 + t] = 2.0
    qk = np.zeros((1, H, D, 2, d), dtype=np.float32)
    gamma = np.ones((1, H, D), dtype=np.float32)
    for t in range(n):
        qk[0, 0, t, 0, 4 + t] = 6.0
        qk[0, 0, t, 1, 4 + (n - 1 - t)] = 6.0
        gamma[0, 0, t] = 8.0
    ov = np.zeros((1, H, D, 3, d), dtype=np.float32)
    for v in range(V):
        ov[0, 0, v, 0, 4:] = 5.0  # open at every position
        ov[0, 0, v, 1, v] = 1.0
        ov[0, 0, v, 2, v] = 8.0
    mlp = np.zeros((1, 0, 3, d), dtype=np.float32)
    reads = np.zeros((V, d), dtype=np.float32)
    for v in range(V):
        reads[v, v] = 5.0
    lst = asm.Listing(
        n=n, readout="all", causal=False, heads=H, head_dim=D, d=d, vocab=V, out=V,
        embed=embed, pos=pos, qk=qk, gamma=gamma, ov=ov, mlp=mlp, reads=reads,
    )
    cfg = ModelConfig(task="reverse", seq_len=n, arch="tga", d_model=d, n_layers=1, n_heads=H, mlp_dim=0, input_range=V)
    x = _batch(cfg, 256, seed=3)
    res = simp.simplify(lst, x, keep=0.99, sigfigs=2)
    assert res.report["simplified"]["qk"] >= n - 1
    assert res.report["agree"] >= 0.99


@pytest.mark.parametrize("cfg", [
    ModelConfig(task="count_prev", seq_len=5, arch="tga", d_model=8, n_layers=2, n_heads=2, mlp_dim=6, causal=True),
    ModelConfig(task="median", seq_len=5, arch="tga", d_model=6, n_layers=2, n_heads=2, mlp_dim=4),
], ids=lambda c: c.task)
def test_simplify_deterministic_and_roundtrips(cfg):
    model = build_model(cfg, seed=2).eval()
    x = _batch(cfg, 128, seed=5)
    r1, _ = simp.simplify_model(model, keep=0.97, sigfigs=3, x=x)
    r2, _ = simp.simplify_model(model, keep=0.97, sigfigs=3, x=x)
    assert r1.report["agree"] >= 0.97
    assert r1.text(x) == r2.text(x)  # completely deterministic
    back = asm.parse(r1.text(x))
    assert torch.allclose(asm.interpret(back, x).logits, asm.interpret(r1.listing, x).logits, atol=1e-5)
    # Assembles back to a working TGATransformer matching interpreter logits
    rebuilt = asm.assemble(back, cfg.task)
    with torch.no_grad():
        assert torch.allclose(rebuilt(x), asm.interpret(back, x).logits.float(), atol=1e-4)


def test_cli_simplify_listing(tmp_path):
    cfg = ModelConfig(task="hist", seq_len=5, arch="tga", d_model=8, n_layers=2, n_heads=2, mlp_dim=4)
    model = build_model(cfg, seed=0).eval()
    src_path = tmp_path / "raw.etaoin"
    out_path = tmp_path / "clean.etaoin"
    rep_path = tmp_path / "report.json"
    src_path.write_text(asm.format_listing(asm.disassemble(model, np.eye(cfg.d_model))))

    proc = subprocess.run(
        [sys.executable, "-m", "tga_algzoo.cli", "simplify", str(src_path),
         "--task", "hist", "--n-samples", "128", "--keep", "0.97",
         "--out", str(out_path), "--json", str(rep_path)],
        capture_output=True, text=True, check=True,
    )
    assert "simplified" in proc.stdout
    rep = json.loads(rep_path.read_text())
    assert rep["agree"] >= 0.97
    assert asm.parse(out_path.read_text()).d == cfg.d_model


def test_simplify_preserves_null_space_temperature_unit():
    # Slot 0: constant anchor, Slot 1: signal read by W_U, Slot 2: W_U-null-space temperature slot.
    # MLP unit 0 writes strongly into slot 2 only for token 1 (inflating final RMSNorm rho and
    # flattening the output distribution without ever changing argmax).
    n, d, H, D, M, V, C = 4, 4, 1, 2, 2, 2, 2
    embed = np.zeros((V, d), dtype=np.float32)
    embed[0] = [1.0, 1.0, 0.0, 0.0]
    embed[1] = [1.0, 1.0, 0.0, 1.0]  # slot 3 marks token 1
    pos = np.zeros((n, d), dtype=np.float32)
    qk = np.zeros((1, H, D, 2, d), dtype=np.float32)
    gamma = np.ones((1, H, D), dtype=np.float32)
    ov = np.zeros((1, H, D, 3, d), dtype=np.float32)
    mlp = np.zeros((1, M, 3, d), dtype=np.float32)
    # Unit 0 fires on token 1 (slot 3 > 0) and writes 12.0 into W_U-null slot 2
    mlp[0, 0, 0, 3] = 8.0
    mlp[0, 0, 1, 0] = 1.0
    mlp[0, 0, 2, 2] = 12.0
    reads = np.zeros((C, d), dtype=np.float32)
    reads[0, 1] = 6.0
    reads[1, 1] = -6.0
    lst = asm.Listing(
        n=n, readout="all", causal=False, heads=H, head_dim=D, d=d, vocab=V, out=C,
        embed=embed, pos=pos, qk=qk, gamma=gamma, ov=ov, mlp=mlp, reads=reads,
    )
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, V, (128, n), generator=g)

    # Exact final-norm RelP gives the null-space temperature unit a nonzero attribution
    scores = simp.relp_attribution(lst, x)
    assert scores["mlp"][0, 0] > 0.1

    # Argmax-only drops it (rho scaling never changes argmax), while KL-only preserves it
    res_argmax = simp.simplify(lst, x, keep=0.99, max_kl=None, max_tail_kl=None, sigfigs=2)
    assert res_argmax.report["simplified"]["mlp"] == 0

    res_kl = simp.simplify(lst, x, keep=None, max_kl=0.05, max_tail_kl=None, sigfigs=2)
    assert res_kl.report["simplified"]["mlp"] == 1
    assert res_kl.report["kl"] <= 0.05


def test_simplify_preserves_rare_branch_unit():
    # Continuous 1-layer classifier: default class 0, but MLP unit 0 flips to class 1 on the
    # ~1.2% rare tail where x_t > 2.25. Argmax-only (keep=0.985) drops the rare branch; default
    # CVaR_99 tail-KL guard preserves it.
    n, d, H, D, M, C = 4, 4, 1, 2, 2, 2
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 1] = 1.0  # slot 1 carries x
    pos = np.zeros((n, d), dtype=np.float32)
    pos[:, 0] = 2.0    # slot 0 carries constant anchor 2.0
    qk = np.zeros((1, H, D, 2, d), dtype=np.float32)
    gamma = np.ones((1, H, D), dtype=np.float32)
    ov = np.zeros((1, H, D, 3, d), dtype=np.float32)
    mlp = np.zeros((1, M, 3, d), dtype=np.float32)
    # Gate fires iff x > 2.45 (~0.7% of standard normal, inside keep=0.985 argmax slack)
    mlp[0, 0, 0] = [-24.5, 20.0, 0.0, 0.0]
    mlp[0, 0, 1] = [1.0, 0.0, 0.0, 0.0]
    mlp[0, 0, 2] = [0.0, 0.0, 40.0, 0.0]
    reads = np.zeros((C, d), dtype=np.float32)
    reads[0, 0] = 4.0
    reads[1, 2] = 20.0
    lst = asm.Listing(
        n=n, readout="all", causal=False, heads=H, head_dim=D, d=d, vocab=None, out=C,
        embed=embed, pos=pos, qk=qk, gamma=gamma, ov=ov, mlp=mlp, reads=reads,
    )
    g = torch.Generator().manual_seed(1)
    x_cal = torch.randn(512, n, generator=g)
    x_rare = torch.full((64, n), 3.2)
    ref_rare = asm.interpret(lst, x_rare).logits.argmax(-1)
    assert (ref_rare == 1).all()

    res_v1 = simp.simplify(lst, x_cal, keep=0.985, max_kl=None, max_tail_kl=None, sigfigs=2)
    assert res_v1.report["simplified"]["mlp"] == 0

    res_v2 = simp.simplify(lst, x_cal, sigfigs=2)
    assert res_v2.report["simplified"]["mlp"] == 1
    new_rare = asm.interpret(res_v2.listing, x_rare).logits.argmax(-1)
    assert (new_rare == 1).all()


def test_simplify_kurtosis_guards_realign_heads():
    # Low-kurtosis Gaussian OV activations -> unprivileged (True)
    g = torch.Generator().manual_seed(0)
    gauss = torch.randn(512, 6, dtype=torch.float64, generator=g)
    assert simp._ov_basis_is_unprivileged(gauss)

    # Sparse high-kurtosis 1-hot OV activations -> privileged (False), protected from SVD rotation
    idx = torch.randint(0, 6, (512,), generator=g)
    onehot = torch.nn.functional.one_hot(idx, 6).double()
    assert not simp._ov_basis_is_unprivileged(onehot)

    # Constant-open unprivileged head storing a rank-1 map across 4 redundant OV units -> compressed to 1
    n, d, H, D = 4, 6, 1, 4
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 1] = 1.0
    pos = np.zeros((n, d), dtype=np.float32)
    pos[:, 0] = 10.0  # strong constant anchor so RMSNorm rho stays ~constant across keys
    qk = np.zeros((1, H, D, 2, d), dtype=np.float32)
    gamma = np.ones((1, H, D), dtype=np.float32)
    ov = np.zeros((1, H, D, 3, d), dtype=np.float32)
    for c in range(4):
        ov[0, 0, c, 0, 0] = 6.0  # constant open
        ov[0, 0, c, 1, 1] = 1.0
        ov[0, 0, c, 2, 2] = 2.0
    mlp = np.zeros((1, 0, 3, d), dtype=np.float32)
    reads = np.zeros((2, d), dtype=np.float32)
    reads[0, 2] = 4.0
    reads[1, 2] = -4.0
    lst = asm.Listing(
        n=n, readout="last", causal=False, heads=H, head_dim=D, d=d, vocab=None, out=2,
        embed=embed, pos=pos, qk=qk, gamma=gamma, ov=ov, mlp=mlp, reads=reads,
    )
    x = torch.randn(256, n, generator=g)
    res = simp.simplify(lst, x, keep=0.99, max_kl=0.02, max_tail_kl=0.2, sigfigs=2)
    assert res.report["simplified"]["ov"] == 1
    assert res.report["agree"] >= 0.99


def test_simplify_merges_qk_and_snaps_constant_q_and_k():
    # Discrete matching head with 4 QK channels:
    # - c0 & c1: identical duplicate QK channels (match tok 0)
    # - c2: distinct QK channel (match tok 1)
    # - c3: key-constant QK channel (k reads constant anchor slot 0 -> exact softmax invariance)
    n, d, H, D, V = 4, 6, 1, 4, 3
    embed = np.zeros((V, d), dtype=np.float32)
    embed[:, 0] = 6.0  # constant anchor slot 0
    for v in range(V):
        embed[v, 1 + v] = 2.0
    pos = np.zeros((n, d), dtype=np.float32)
    qk = np.zeros((1, H, D, 2, d), dtype=np.float32)
    gamma = np.ones((1, H, D), dtype=np.float32)
    # c0 and c1: identical duplicate channels matching tok 0
    for c in (0, 1):
        qk[0, 0, c, 0, 1] = 8.0
        qk[0, 0, c, 1, 1] = 8.0
        gamma[0, 0, c] = 5.0
    # c2: distinct channel matching tok 1
    qk[0, 0, 2, 0, 2] = 8.0
    qk[0, 0, 2, 1, 2] = 8.0
    gamma[0, 0, 2] = 5.0
    # c3: key-constant channel (k reads anchor slot 0 only -> cancels in softmax)
    qk[0, 0, 3, 0, 3] = 4.0
    qk[0, 0, 3, 1, 0] = 0.3
    gamma[0, 0, 3] = 2.0
    ov = np.zeros((1, H, D, 3, d), dtype=np.float32)
    for v in range(V):
        ov[0, 0, v, 0, 0] = 6.0
        ov[0, 0, v, 1, 1 + v] = 1.0
        ov[0, 0, v, 2, 1 + v] = 10.0
    mlp = np.zeros((1, 0, 3, d), dtype=np.float32)
    reads = np.zeros((V, d), dtype=np.float32)
    for v in range(V):
        reads[v, 1 + v] = 8.0
    lst = asm.Listing(
        n=n, readout="all", causal=False, heads=H, head_dim=D, d=d, vocab=V, out=V,
        embed=embed, pos=pos, qk=qk, gamma=gamma, ov=ov, mlp=mlp, reads=reads,
    )
    g = torch.Generator().manual_seed(4)
    x = torch.randint(0, V, (256, n), generator=g)
    res = simp.simplify(lst, x, keep=0.99, max_kl=0.05, max_tail_kl=0.5, sigfigs=2)
    # Duplicate c1 merges into c0 and key-constant c3 drops, leaving <= 2 QK channels
    assert res.report["simplified"]["qk"] <= 2
    assert res.report["agree"] >= 0.99


def test_simplify_drops_cancelling_sublayer_pair():
    # L0 MLP writes +15 into slot 2; L1 MLP writes -15 into slot 2 (exact cancellation when both
    # are present; solo-dropping either ruins classification). Stage 2a pair check drops both.
    n, d, H, D, M, V, C = 4, 4, 1, 2, 1, 2, 2
    embed = np.zeros((V, d), dtype=np.float32)
    embed[0] = [2.0, 1.0, 0.0, 0.0]
    embed[1] = [2.0, -1.0, 0.0, 0.0]
    pos = np.zeros((n, d), dtype=np.float32)
    qk = np.zeros((2, H, D, 2, d), dtype=np.float32)
    gamma = np.ones((2, H, D), dtype=np.float32)
    ov = np.zeros((2, H, D, 3, d), dtype=np.float32)
    mlp = np.zeros((2, M, 3, d), dtype=np.float32)
    # L0 MLP writes +8 into slot 2; L1 MLP independently reads slot 0 and writes -8 into slot 2
    mlp[0, 0, 0, 0] = 6.0
    mlp[0, 0, 1, 0] = 1.0
    mlp[0, 0, 2, 2] = 8.0
    mlp[1, 0, 0, 0] = 6.0
    mlp[1, 0, 1, 0] = 1.0
    reads = np.zeros((C, d), dtype=np.float32)
    reads[0] = [0.0, 4.0, 6.0, 0.0]
    reads[1] = [0.0, -4.0, -6.0, 0.0]
    lst = asm.Listing(
        n=n, readout="all", causal=False, heads=H, head_dim=D, d=d, vocab=V, out=C,
        embed=embed, pos=pos, qk=qk, gamma=gamma, ov=ov, mlp=mlp, reads=reads,
    )
    g = torch.Generator().manual_seed(2)
    x = torch.randint(0, V, (128, n), generator=g)
    # Solve exact cancellation weight for L1 MLP on x so L0+L1 cancel to 0 while solo-drop fails
    run0 = asm.interpret(lst, x)
    r_l1 = run0.resid["L1 mlp"]
    nr_l1 = r_l1 / torch.sqrt(r_l1.pow(2).mean(-1, keepdim=True) + asm.EPS)
    act_l1 = (torch.nn.functional.silu(6.0 * nr_l1[..., 0]) * nr_l1[..., 0]).mean().item()
    r2_l0 = r_l1[..., 2].mean().item()
    lst.mlp[1, 0, 2, 2] = np.float32(-r2_l0 / act_l1)

    # Confirm solo-dropping L0 MLP alone breaks agreement, while dropping both is exact
    c_solo = simp.canonicalize_gauge(lst)
    c_solo.mlp[0] = 0.0
    ref_lg = asm.interpret(lst, x).logits
    assert simp.agreement(ref_lg, asm.interpret(c_solo, x).logits) < 0.7

    res = simp.simplify(lst, x, keep=0.99, max_kl=0.05, max_tail_kl=0.5, sigfigs=2)
    assert res.report["simplified"]["mlp"] == 0
    assert res.report["agree"] == 1.0


def test_simplify_realigns_constant_open_ov_and_mlp_subsets_in_mixed_layers():
    # Mixed head (1 conditionally gated OV unit + 3 constant-open unprivileged OV units storing a
    # rank-1 map) AND mixed MLP layer (1 nonlinear gated MLP + 3 constant-open MLPs storing a
    # rank-1 map). Stage 3b should compress each 3-unit constant-open sub-bundle to 1 unit without
    # disturbing the conditionally gated units.
    n, d, H, D, M = 4, 8, 1, 4, 4
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 1] = 1.0
    pos = np.zeros((n, d), dtype=np.float32)
    pos[:, 0] = 10.0  # strong constant anchor
    qk = np.zeros((1, H, D, 2, d), dtype=np.float32)
    gamma = np.ones((1, H, D), dtype=np.float32)

    ov = np.zeros((1, H, D, 3, d), dtype=np.float32)
    # Unit 0: conditionally gated OV (fires iff x_last > 0) writing to slot 2
    ov[0, 0, 0, 0, 1] = 12.0
    ov[0, 0, 0, 1, 1] = 1.0
    ov[0, 0, 0, 2, 2] = 6.0
    # Units 1..3: 3 constant-open unprivileged OV units all implementing the same rank-1 map slot 1 -> slot 3
    for u in (1, 2, 3):
        ov[0, 0, u, 0, 0] = 6.0
        ov[0, 0, u, 1, 1] = 1.0
        ov[0, 0, u, 2, 3] = 2.0

    mlp = np.zeros((1, M, 3, d), dtype=np.float32)
    # Unit 0: nonlinear gated MLP firing on slot 2 -> slot 4
    mlp[0, 0, 0, 2] = 8.0
    mlp[0, 0, 1, 2] = 1.0
    mlp[0, 0, 2, 4] = 6.0
    # Units 1..3: 3 constant-open unprivileged MLPs all implementing rank-1 map slot 3 -> slot 5
    for u in (1, 2, 3):
        mlp[0, u, 0, 0] = 6.0
        mlp[0, u, 1, 3] = 1.0
        mlp[0, u, 2, 5] = 2.0

    reads = np.zeros((2, d), dtype=np.float32)
    reads[0] = [0.0, 0.0, 4.0, 3.0, 4.0, 3.0, 0.0, 0.0]
    reads[1] = -reads[0]
    lst = asm.Listing(
        n=n, readout="last", causal=False, heads=H, head_dim=D, d=d, vocab=None, out=2,
        embed=embed, pos=pos, qk=qk, gamma=gamma, ov=ov, mlp=mlp, reads=reads,
    )
    g = torch.Generator().manual_seed(5)
    x = torch.randn(256, n, generator=g)

    # Call Stage 3b directly after Stage 3a to verify subset realignment itself (before Stage 3d unit merge)
    ref_lg = asm.interpret(lst, x).logits
    ok = lambda c: simp.agreement(ref_lg, asm.interpret(c, x).logits) >= 0.99 and simp.kl_divergence(ref_lg, asm.interpret(c, x).logits)[0] <= 0.02
    snapped = simp._stage_snap_units(lst, x, ok)
    realigned = simp._stage_realign_subsets(snapped, x, ok, allow_same_rank=True)
    st = simp.listing_stats(realigned)
    assert st["ov"] == 2    # 1 gated + 1 realigned open (3 -> 1)
    assert st["mlp"] == 2   # 1 gated + 1 realigned open (3 -> 1)
    assert ok(realigned)


def test_simplify_merges_partially_overlapping_heads():
    # Two uniform heads with D=4, each carrying 3 live gated units (3 + 3 = 6 > D, so naive
    # slot migration cannot merge them!): h1 = {A0, A1, B}, h2 = {A0, A1, C}.
    # Folding overlap {A0, A1} across heads leaves 4 units total (<= D), collapsing into 1 head.
    n, d, H, D, V = 4, 10, 2, 4, 4
    embed = np.zeros((V, d), dtype=np.float32)
    embed[:, 0] = 8.0
    for v in range(V):
        embed[v, 1 + v] = 2.0
    pos = np.zeros((n, d), dtype=np.float32)
    qk = np.zeros((1, H, D, 2, d), dtype=np.float32)
    gamma = np.ones((1, H, D), dtype=np.float32)
    ov = np.zeros((1, H, D, 3, d), dtype=np.float32)
    # Overlap A0, A1 (gated on tok 0 and tok 1) appear in BOTH heads
    for h in (0, 1):
        for u in (0, 1):
            ov[0, h, u, 0, 1 + u] = 8.0   # distinct conditional gate (not constant-open)
            ov[0, h, u, 1, 1 + u] = 1.0
            ov[0, h, u, 2, 5 + u] = 6.0
    # B (tok 2) only in h0; C (tok 3) only in h1
    ov[0, 0, 2, 0, 3] = 8.0
    ov[0, 0, 2, 1, 3] = 1.0
    ov[0, 0, 2, 2, 7] = 10.0
    ov[0, 1, 2, 0, 4] = 8.0
    ov[0, 1, 2, 1, 4] = 1.0
    ov[0, 1, 2, 2, 8] = 10.0
    mlp = np.zeros((1, 0, 3, d), dtype=np.float32)
    reads = np.zeros((V, d), dtype=np.float32)
    for v in range(V):
        reads[v, 5 + v] = 8.0
    lst = asm.Listing(
        n=n, readout="all", causal=False, heads=H, head_dim=D, d=d, vocab=V, out=V,
        embed=embed, pos=pos, qk=qk, gamma=gamma, ov=ov, mlp=mlp, reads=reads,
    )
    g = torch.Generator().manual_seed(6)
    x = torch.randint(0, V, (256, n), generator=g)
    ref_lg = asm.interpret(lst, x).logits
    ok = lambda c: simp.agreement(ref_lg, asm.interpret(c, x).logits) >= 0.99 and simp.kl_divergence(ref_lg, asm.interpret(c, x).logits)[0] <= 0.02
    merged = simp._stage_merge_heads(lst, x, ok)
    st = simp.listing_stats(merged)
    assert st["heads"] == 1
    assert st["ov"] == 4
    assert ok(merged)


def test_simplify_merges_behaviorally_equivalent_head_remainders():
    # Two uniform heads with D=3:
    # - h0 has 1 clean unit B (gated on slot 1 + slot 2 via tok 0/1)
    # - h1 has 2 separate units C0, C1 (gated individually on tok 0 and tok 1) whose SUM equals
    #   0.5 * Y_B! Neither C0 nor C1 matches B unit-by-unit, yet Y_C == 0.5 * Y_B.
    # Stage 3c step 2 detects behavioral equivalence, scales B by 1.5, and drops h1.
    n, d, H, D, V = 4, 8, 2, 3, 3
    embed = np.zeros((V, d), dtype=np.float32)
    embed[:, 0] = 8.0
    for v in range(V):
        embed[v, 1 + v] = 2.0
    pos = np.zeros((n, d), dtype=np.float32)
    qk = np.zeros((1, H, D, 2, d), dtype=np.float32)
    gamma = np.ones((1, H, D), dtype=np.float32)
    ov = np.zeros((1, H, D, 3, d), dtype=np.float32)
    # h0 unit B: fires on tok 0 OR tok 1 (gate = 12*(d1 + d2) - 4*d0/8), reads (d1 + d2), writes d4
    ov[0, 0, 0, 0] = [-1.0, 12.0, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ov[0, 0, 0, 1] = [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ov[0, 0, 0, 2, 4] = 8.0
    # h1 units C0 (fires ONLY on tok 0) and C1 (fires ONLY on tok 1): together sum to ~0.5 * Y_B
    ov[0, 1, 0, 0] = [-1.0, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ov[0, 1, 0, 1] = [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ov[0, 1, 0, 2, 4] = 4.0
    ov[0, 1, 1, 0] = [-1.0, 0.0, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ov[0, 1, 1, 1] = [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ov[0, 1, 1, 2, 4] = 4.0
    mlp = np.zeros((1, 0, 3, d), dtype=np.float32)
    reads = np.zeros((V, d), dtype=np.float32)
    reads[0, 4] = 6.0
    reads[1, 4] = -6.0
    reads[2, 3] = 4.0
    lst = asm.Listing(
        n=n, readout="all", causal=False, heads=H, head_dim=D, d=d, vocab=V, out=V,
        embed=embed, pos=pos, qk=qk, gamma=gamma, ov=ov, mlp=mlp, reads=reads,
    )
    g = torch.Generator().manual_seed(8)
    x = torch.randint(0, V, (256, n), generator=g)
    ref_lg = asm.interpret(lst, x).logits
    ok = lambda c: simp.agreement(ref_lg, asm.interpret(c, x).logits) >= 0.99 and simp.kl_divergence(ref_lg, asm.interpret(c, x).logits)[0] <= 0.05
    merged = simp._stage_merge_heads(lst, x, ok)
    st = simp.listing_stats(merged)
    assert st["heads"] == 1
    assert st["ov"] == 1
    assert ok(merged)
