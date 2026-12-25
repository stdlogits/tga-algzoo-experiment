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


def _btga_layer(H: int, D: int, M: int, d: int) -> asm.Layer:
    return asm.Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((M, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
    )


def _bgdn_layer(H: int, D: int, M: int, d: int, K: int = 4) -> asm.Layer:
    return asm.Layer(
        mixer="bgdn",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((M, 3, d), dtype=np.float32),
        q_conv=np.zeros((H, D, K), dtype=np.float32),
        k_conv=np.zeros((H, D, K), dtype=np.float32),
        v_conv=np.zeros((H, D, K), dtype=np.float32),
        a_read=np.zeros((H, d), dtype=np.float32),
        b_read=np.zeros((H, d), dtype=np.float32),
        A_log=np.zeros((H,), dtype=np.float32),
        dt_bias=np.zeros((H,), dtype=np.float32),
    )


def _btga_listing(
    *, n: int, d: int, H: int, D: int, M: int, layers: list[asm.Layer],
    embed: np.ndarray, pos: np.ndarray, reads: np.ndarray,
    vocab: int | None, out: int, readout: str = "all", causal: bool = False, pos_embed: bool = True,
) -> asm.Listing:
    return asm.Listing(
        arch="btga", n=n, readout=readout, causal=causal, pos_embed=pos_embed,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=vocab, out=out,
        embed=embed, pos=pos, layers=layers, reads=reads,
    )


@pytest.mark.parametrize("cfg", [
    ModelConfig(task="hist", seq_len=6, arch="btga", d_model=8, n_layers=2, n_heads=2, mlp_dim=6),
    ModelConfig(task="median", seq_len=5, arch="btga", d_model=4, n_layers=2, n_heads=1, mlp_dim=4),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="hybrid", d_model=4, n_layers=2, n_heads=2, mlp_dim=4),
    ModelConfig(task="median", seq_len=5, arch="hybrid", d_model=4, n_layers=2, n_heads=1, mlp_dim=4),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="bgdn", d_model=4, n_layers=2, n_heads=2, mlp_dim=4),
], ids=lambda c: f"{c.arch}_{c.task}")
def test_canonicalize_gauge_exact(cfg):
    model = build_model(cfg, seed=1).eval()
    lst = asm.disassemble(model, np.eye(cfg.d_model))
    x = _batch(cfg, 128)
    ref = asm.interpret(lst, x).logits
    canon = simp.canonicalize_gauge(lst)
    new = asm.interpret(canon, x).logits
    if cfg.task_type == "scalar":
        assert torch.allclose(ref, new, atol=1e-5)
    else:
        assert torch.allclose(ref.softmax(-1), new.softmax(-1), atol=1e-5)
    for ly in canon.layers:
        for h in range(canon.heads):
            for c in range(canon.head_dim):
                if ly.mixer == "btga":
                    if ly.q[h, c].any():
                        assert np.isclose(np.linalg.norm(ly.B[h, c]), 1.0, atol=1e-5)
                    if ly.ov[h, c].any():
                        assert np.isclose(np.linalg.norm(ly.ov[h, c, 1]), 1.0, atol=1e-5)
                else:
                    if ly.q[h, c].any():
                        assert np.isclose(np.linalg.norm(ly.q[h, c]), 1.0, atol=1e-5)
                    if ly.k[h, c].any():
                        assert np.isclose(np.linalg.norm(ly.k[h, c]), 1.0, atol=1e-5)
                    if ly.ov[h, c, 1].any():
                        assert np.isclose(np.linalg.norm(ly.ov[h, c, 1]), 1.0, atol=1e-5)
        for c in range(canon.mlp_dim):
            if ly.mlp[c].any():
                assert np.isclose(np.linalg.norm(ly.mlp[c, 1]), 1.0, atol=1e-5)


def test_simplify_strips_dead_layer_twins_and_unused_slots():
    # Hand-built exact uniform-OV bTGA classifier with deliberate redundancy:
    # - 2 layers (L1 completely tiny noise), 2 heads (h1 exact twin of h0),
    # - tiny unused pos noise, 4 extra dead slots in d=12.
    rng = np.random.default_rng(7)
    d, H, D, M, L, n, V, C = 12, 2, 6, 4, 2, 6, 4, 4
    embed = np.zeros((V, d), dtype=np.float32)
    for v in range(V):
        embed[v, 0] = 20.0
        embed[v, 1 + v] = 1.0
    pos = rng.normal(scale=1e-3, size=(n, d)).astype(np.float32)

    ly0 = _btga_layer(H, D, M, d)
    ly1 = _btga_layer(H, D, M, d)
    for ly in (ly0, ly1):
        ly.q[:] = rng.normal(scale=1e-3, size=(H, D, d)).astype(np.float32)
        ly.k[:] = rng.normal(scale=1e-3, size=(H, D, d)).astype(np.float32)
        ly.mlp[:] = rng.normal(scale=1e-3, size=(M, 3, d)).astype(np.float32)
    for h in range(2):  # twin heads
        for v in range(V):
            ly0.ov[h, v, 0, 0] = 4.0  # saturated open gate
            ly0.ov[h, v, 1, 1 + v] = 1.0
            ly0.ov[h, v, 2, 5 + v] = 15.0
    ly1.ov[:] = rng.normal(scale=1e-3, size=(H, D, 3, d)).astype(np.float32)

    reads = np.zeros((C, d), dtype=np.float32)
    for v in range(V):
        reads[v, 5 + v] = 10.0
        reads[v, 0] = 0.05 * v

    lst = _btga_listing(
        n=n, d=d, H=H, D=D, M=M, layers=[ly0, ly1],
        embed=embed, pos=pos, reads=reads, vocab=V, out=C,
    )
    cfg = ModelConfig(task="reverse", seq_len=n, arch="btga", d_model=d, n_layers=L, n_heads=H, mlp_dim=M, input_range=V)
    x_cal = _batch(cfg, 256, seed=10)
    x_test = _batch(cfg, 256, seed=11)

    res = simp.simplify(lst, x_cal, max_kl=0.05, max_tail_kl=0.25, sigfigs=2)
    st = res.report["simplified"]
    assert st["k"] == 0 and st["q"] == 0  # uniform heads snapped to 0 K/Q
    assert st["mlp"] == 0                 # dead MLPs removed
    assert st["layers"] == 1              # dead L1 removed
    assert st["heads"] == 1               # twin head merged into 1 head
    assert st["slots"] < d                # unused slots eliminated
    assert not res.listing.pos.any()      # unused pos removed
    assert "agree" not in res.report and "keep" not in res.report
    assert res.report["metric"] == "kl"
    assert res.report["score"] is None
    assert res.report["kl"] <= 0.05
    assert res.report["tail_kl"] <= 0.25

    ref_test = asm.interpret(lst, x_test).logits
    new_test = asm.interpret(res.listing, x_test).logits
    assert simp.kl_divergence(ref_test, new_test)[0] <= 0.08

    parsed = asm.parse(res.text(x_cal))
    assert simp.kl_divergence(ref_test, asm.interpret(parsed, x_test).logits)[0] <= 0.08


def test_simplify_preserves_static_positional_kq():
    # Pure static positional reverse head: K and Q depend ONLY on pos (0 input variance).
    n, d, H, D, V = 4, 8, 1, 8, 4
    embed = np.zeros((V, d), dtype=np.float32)
    pos = np.zeros((n, d), dtype=np.float32)
    for v in range(V):
        embed[v, v] = 2.0
    for t in range(n):
        pos[t, 4 + t] = 2.0
    ly = _btga_layer(H, D, 0, d)
    for t in range(n):
        ly.q[0, t, 4 + t] = 6.0
        ly.k[0, t, 4 + (n - 1 - t)] = 6.0
        ly.gamma[0, t] = 8.0
    for v in range(V):
        ly.ov[0, v, 0, 4:] = 5.0
        ly.ov[0, v, 1, v] = 1.0
        ly.ov[0, v, 2, v] = 8.0
    reads = np.zeros((V, d), dtype=np.float32)
    for v in range(V):
        reads[v, v] = 5.0
    lst = _btga_listing(
        n=n, d=d, H=H, D=D, M=0, layers=[ly],
        embed=embed, pos=pos, reads=reads, vocab=V, out=V,
    )
    cfg = ModelConfig(task="reverse", seq_len=n, arch="btga", d_model=d, n_layers=1, n_heads=H, mlp_dim=0, input_range=V)
    x = _batch(cfg, 256, seed=3)
    scores = simp.relp_attribution(lst, x)
    assert (scores["k"][0, 0, :n] > 0).all()
    assert (scores["q"][0, 0, :n] > 0).all()
    res = simp.simplify(lst, x, max_kl=0.05, max_tail_kl=0.25, sigfigs=2)
    assert res.report["simplified"]["k"] >= 2
    assert res.report["simplified"]["q"] >= 2
    assert res.report["kl"] <= 0.05
    assert res.report["tail_kl"] <= 0.25
    x_test = _batch(cfg, 256, seed=4)
    assert simp.kl_divergence(asm.interpret(lst, x_test).logits, asm.interpret(res.listing, x_test).logits)[0] <= 0.08


@pytest.mark.parametrize("cfg", [
    ModelConfig(task="count_prev", seq_len=5, arch="btga", d_model=8, n_layers=2, n_heads=2, mlp_dim=6, causal=True),
    ModelConfig(task="median", seq_len=5, arch="btga", d_model=6, n_layers=2, n_heads=2, mlp_dim=4),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="hybrid", d_model=4, n_layers=2, n_heads=2, mlp_dim=4),
    ModelConfig(task="median", seq_len=5, arch="hybrid", d_model=4, n_layers=2, n_heads=1, mlp_dim=4),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="bgdn", d_model=4, n_layers=2, n_heads=2, mlp_dim=4),
], ids=lambda c: f"{c.arch}_{c.task}")
def test_simplify_deterministic_and_roundtrips(cfg):
    model = build_model(cfg, seed=2).eval()
    x = _batch(cfg, 128, seed=5)
    r1, _ = simp.simplify_model(model, max_kl=0.05, max_tail_kl=0.25, min_score=0.97, sigfigs=3, x=x)
    r2, _ = simp.simplify_model(model, max_kl=0.05, max_tail_kl=0.25, min_score=0.97, sigfigs=3, x=x)
    assert "agree" not in r1.report and "keep" not in r1.report
    assert all("agree" not in st for st in r1.report["stages"])
    if cfg.task_type == "scalar":
        assert r1.report["metric"] == "1 - RMSE/sd"
        assert r1.report["score"] >= 0.97
        assert r1.report["kl"] is None and r1.report["tail_kl"] is None
    else:
        assert r1.report["metric"] == "kl"
        assert r1.report["kl"] <= 0.05
        assert r1.report["tail_kl"] <= 0.25
        assert r1.report["score"] is None
    assert r1.text(x) == r2.text(x)  # completely deterministic
    back = asm.parse(r1.text(x))
    assert torch.allclose(asm.interpret(back, x).logits, asm.interpret(r1.listing, x).logits, atol=1e-5)
    rebuilt = asm.assemble(back, cfg.task)
    with torch.no_grad():
        assert torch.allclose(rebuilt(x), asm.interpret(back, x).logits.float(), atol=1e-4)


@pytest.mark.parametrize("cfg", [
    ModelConfig(task="hist", seq_len=5, arch="btga", d_model=8, n_layers=2, n_heads=2, mlp_dim=4),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="hybrid", d_model=4, n_layers=2, n_heads=2, mlp_dim=4),
], ids=lambda c: c.arch)
def test_cli_simplify_listing(tmp_path, cfg):
    model = build_model(cfg, seed=0).eval()
    src_path = tmp_path / f"raw_{cfg.arch}.etaoin"
    out_path = tmp_path / f"clean_{cfg.arch}.etaoin"
    rep_path = tmp_path / f"report_{cfg.arch}.json"
    src_path.write_text(asm.format_listing(asm.disassemble(model, np.eye(cfg.d_model))))

    proc = subprocess.run(
        [sys.executable, "-m", "tga_algzoo.cli", "simplify", str(src_path),
         "--task", cfg.task, "--n-samples", "128", "--max-kl", "0.05", "--max-tail-kl", "0.25",
         "--out", str(out_path), "--json", str(rep_path)],
        capture_output=True, text=True, check=True,
    )
    assert "simplified" in proc.stdout
    rep = json.loads(rep_path.read_text())
    assert "agree" not in rep and "keep" not in rep
    assert rep["kl"] <= 0.05
    assert rep["tail_kl"] <= 0.25
    parsed_out = asm.parse(out_path.read_text())
    assert 1 <= parsed_out.d <= cfg.d_model


def test_simplify_preserves_null_space_temperature_unit():
    # Slot 0: constant anchor, Slot 1: signal read by W_U, Slot 2: W_U-null-space temperature slot.
    n, d, H, D, M, V, C = 4, 4, 1, 2, 2, 2, 2
    embed = np.zeros((V, d), dtype=np.float32)
    embed[0] = [1.0, 1.0, 0.0, 0.0]
    embed[1] = [1.0, 1.0, 0.0, 1.0]
    pos = np.zeros((n, d), dtype=np.float32)
    ly = _btga_layer(H, D, M, d)
    ly.mlp[0, 0, 3] = 8.0
    ly.mlp[0, 1, 0] = 1.0
    ly.mlp[0, 2, 2] = 12.0
    reads = np.zeros((C, d), dtype=np.float32)
    reads[0, 1] = 6.0
    reads[1, 1] = -6.0
    lst = _btga_listing(
        n=n, d=d, H=H, D=D, M=M, layers=[ly],
        embed=embed, pos=pos, reads=reads, vocab=V, out=C,
    )
    x = torch.randint(0, V, (128, n), generator=torch.Generator().manual_seed(0))

    scores = simp.relp_attribution(lst, x)
    assert scores["mlp"][0, 0] > 0.1

    # Unconstrained KL drops the null-space temperature unit (only logit scale changes);
    # strict max_kl preserves it and keeps KL within budget.
    res_loose = simp.simplify(lst, x, max_kl=None, max_tail_kl=None, sigfigs=2)
    assert res_loose.report["simplified"]["mlp"] == 0

    res_kl = simp.simplify(lst, x, max_kl=0.05, max_tail_kl=0.25, sigfigs=2)
    assert res_kl.report["simplified"]["mlp"] == 1
    assert res_kl.report["kl"] <= 0.05
    assert res_kl.report["tail_kl"] <= 0.25


def test_simplify_preserves_rare_branch_unit():
    n, d, H, D, M, C = 4, 4, 1, 2, 2, 2
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 1] = 1.0
    pos = np.zeros((n, d), dtype=np.float32)
    pos[:, 0] = 2.0
    ly = _btga_layer(H, D, M, d)
    ly.mlp[0, 0] = [-24.5, 20.0, 0.0, 0.0]
    ly.mlp[0, 1] = [1.0, 0.0, 0.0, 0.0]
    ly.mlp[0, 2] = [0.0, 0.0, 40.0, 0.0]
    reads = np.zeros((C, d), dtype=np.float32)
    reads[0, 0] = 4.0
    reads[1, 2] = 20.0
    lst = _btga_listing(
        n=n, d=d, H=H, D=D, M=M, layers=[ly],
        embed=embed, pos=pos, reads=reads, vocab=None, out=C,
    )
    x_cal = torch.randn(512, n, generator=torch.Generator().manual_seed(1))
    x_rare = torch.full((64, n), 3.2)
    assert (asm.interpret(lst, x_rare).logits.argmax(-1) == 1).all()

    # Mean KL alone (no tail KL guard) allows dropping the rare (<=1%) conditional branch.
    res_mean_only = simp.simplify(lst, x_cal, max_kl=0.1, max_tail_kl=None, sigfigs=2)
    assert res_mean_only.report["simplified"]["mlp"] == 0

    # Default max_kl + max_tail_kl (CVaR_99) strictly protects the rare branch.
    res_v2 = simp.simplify(lst, x_cal, sigfigs=2)
    assert res_v2.report["simplified"]["mlp"] == 1
    assert res_v2.report["kl"] <= 0.05
    assert res_v2.report["tail_kl"] <= 0.25
    assert (asm.interpret(res_v2.listing, x_rare).logits.argmax(-1) == 1).all()


def test_simplify_kurtosis_guards_realign_heads():
    g = torch.Generator().manual_seed(0)
    gauss = torch.randn(512, 6, dtype=torch.float64, generator=g)
    assert simp._ov_basis_is_unprivileged(gauss)

    idx = torch.randint(0, 6, (512,), generator=g)
    onehot = torch.nn.functional.one_hot(idx, 6).double()
    assert not simp._ov_basis_is_unprivileged(onehot)

    n, d, H, D = 4, 6, 1, 4
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 1] = 1.0
    pos = np.zeros((n, d), dtype=np.float32)
    pos[:, 0] = 10.0
    ly = _btga_layer(H, D, 0, d)
    for c in range(4):
        ly.ov[0, c, 0, 0] = 6.0
        ly.ov[0, c, 1, 1] = 1.0
        ly.ov[0, c, 2, 2] = 2.0
    reads = np.zeros((2, d), dtype=np.float32)
    reads[0, 2] = 4.0
    reads[1, 2] = -4.0
    lst = _btga_listing(
        n=n, d=d, H=H, D=D, M=0, layers=[ly],
        embed=embed, pos=pos, reads=reads, vocab=None, out=2, readout="last",
    )
    x = torch.randn(256, n, generator=g)
    res = simp.simplify(lst, x, max_kl=0.02, max_tail_kl=0.2, sigfigs=2)
    assert res.report["simplified"]["ov"] == 1
    assert res.report["kl"] <= 0.02
    assert res.report["tail_kl"] <= 0.2


def test_simplify_merges_separate_k_and_q_and_prunes_B_wires():
    # Discrete matching head with D=4:
    # - k0 & k1: duplicate keys matching tok 0
    # - k2: distinct key matching tok 1
    # - k3: key-constant channel (k reads anchor slot 0 only -> cancels in softmax)
    # - q0 & q1: duplicate queries matching tok 0, wired via B_h to k0/k1 + tiny dead wire to k2
    # - q2: distinct query matching tok 1, wired to k2
    n, d, H, D, V = 4, 6, 1, 4, 3
    embed = np.zeros((V, d), dtype=np.float32)
    embed[:, 0] = 6.0
    for v in range(V):
        embed[v, 1 + v] = 2.0
    pos = np.zeros((n, d), dtype=np.float32)
    ly = _btga_layer(H, D, 0, d)
    ly.k[0, 0, 1] = 8.0
    ly.k[0, 1, 1] = 8.0   # duplicate of k0
    ly.k[0, 2, 2] = 8.0   # distinct key (tok 1)
    ly.k[0, 3, 0] = 0.3   # key-constant (cancels in softmax)

    ly.q[0, 0, 1] = 8.0
    ly.q[0, 1, 1] = 8.0   # duplicate of q0
    ly.q[0, 2, 2] = 8.0   # distinct query (tok 1)
    ly.q[0, 3, 3] = 4.0   # wired only to key-constant k3
    ly.gamma[0] = [5.0, 5.0, 5.0, 2.0]
    ly.B[0] = np.array([
        [0.6, 0.4, 1e-3, 0.0],
        [0.4, 0.6, 0.0,  0.0],
        [1e-3, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0,  1.0],
    ], dtype=np.float32)

    for v in range(V):
        ly.ov[0, v, 0, 0] = 6.0
        ly.ov[0, v, 1, 1 + v] = 1.0
        ly.ov[0, v, 2, 1 + v] = 10.0
    reads = np.zeros((V, d), dtype=np.float32)
    for v in range(V):
        reads[v, 1 + v] = 8.0

    lst = _btga_listing(
        n=n, d=d, H=H, D=D, M=0, layers=[ly],
        embed=embed, pos=pos, reads=reads, vocab=V, out=V,
    )
    x = torch.randint(0, V, (256, n), generator=torch.Generator().manual_seed(4))
    res = simp.simplify(lst, x, max_kl=0.05, max_tail_kl=0.5, sigfigs=2)
    st = res.report["simplified"]
    assert st["k"] <= 2
    assert st["q"] <= 2
    assert st["b_nnz"] <= 2  # tiny cross-wires pruned, leaving clean 1-to-1 tok0/tok1 wires
    assert res.report["kl"] <= 0.05
    assert res.report["tail_kl"] <= 0.5


def test_simplify_drops_cancelling_sublayer_pair():
    n, d, H, D, M, V, C = 4, 4, 1, 2, 1, 2, 2
    embed = np.zeros((V, d), dtype=np.float32)
    embed[0] = [2.0, 1.0, 0.0, 0.0]
    embed[1] = [2.0, -1.0, 0.0, 0.0]
    pos = np.zeros((n, d), dtype=np.float32)
    ly0 = _btga_layer(H, D, M, d)
    ly1 = _btga_layer(H, D, M, d)
    ly0.mlp[0, 0, 0] = 6.0
    ly0.mlp[0, 1, 0] = 1.0
    ly0.mlp[0, 2, 2] = 8.0
    ly1.mlp[0, 0, 0] = 6.0
    ly1.mlp[0, 1, 0] = 1.0
    reads = np.zeros((C, d), dtype=np.float32)
    reads[0] = [0.0, 4.0, 6.0, 0.0]
    reads[1] = [0.0, -4.0, -6.0, 0.0]
    lst = _btga_listing(
        n=n, d=d, H=H, D=D, M=M, layers=[ly0, ly1],
        embed=embed, pos=pos, reads=reads, vocab=V, out=C,
    )
    x = torch.randint(0, V, (128, n), generator=torch.Generator().manual_seed(2))
    run0 = asm.interpret(lst, x)
    r_l1 = run0.resid["L1 mlp"]
    nr_l1 = r_l1 / torch.sqrt(r_l1.pow(2).mean(-1, keepdim=True) + asm.EPS)
    act_l1 = (torch.nn.functional.silu(6.0 * nr_l1[..., 0]) * nr_l1[..., 0]).mean().item()
    r2_l0 = run0.layers[0]["mlp write"][..., 2].mean().item()
    lst.layers[1].mlp[0, 2, 2] = np.float32(-r2_l0 / act_l1)

    c_solo = simp.canonicalize_gauge(lst)
    c_solo.layers[0].mlp[:] = 0.0
    ref_lg = asm.interpret(lst, x).logits
    assert simp.kl_divergence(ref_lg, asm.interpret(c_solo, x).logits)[0] > 0.5

    res = simp.simplify(lst, x, max_kl=0.05, max_tail_kl=0.5, sigfigs=2)
    assert res.report["simplified"]["mlp"] == 0
    assert res.report["kl"] <= 0.05
    assert res.report["tail_kl"] <= 0.5


def test_simplify_realigns_constant_open_ov_and_mlp_subsets_in_mixed_layers():
    n, d, H, D, M = 4, 8, 1, 4, 4
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 1] = 1.0
    pos = np.zeros((n, d), dtype=np.float32)
    pos[:, 0] = 10.0
    ly = _btga_layer(H, D, M, d)
    ly.ov[0, 0, 0, 1] = 12.0
    ly.ov[0, 0, 1, 1] = 1.0
    ly.ov[0, 0, 2, 2] = 6.0
    for u in (1, 2, 3):
        ly.ov[0, u, 0, 0] = 6.0
        ly.ov[0, u, 1, 1] = 1.0
        ly.ov[0, u, 2, 3] = 2.0

    ly.mlp[0, 0, 2] = 8.0
    ly.mlp[0, 1, 2] = 1.0
    ly.mlp[0, 2, 4] = 6.0
    for u in (1, 2, 3):
        ly.mlp[u, 0, 0] = 6.0
        ly.mlp[u, 1, 3] = 1.0
        ly.mlp[u, 2, 5] = 2.0

    reads = np.zeros((2, d), dtype=np.float32)
    reads[0] = [0.0, 0.0, 4.0, 3.0, 4.0, 3.0, 0.0, 0.0]
    reads[1] = -reads[0]
    lst = _btga_listing(
        n=n, d=d, H=H, D=D, M=M, layers=[ly],
        embed=embed, pos=pos, reads=reads, vocab=None, out=2, readout="last",
    )
    x = torch.randn(256, n, generator=torch.Generator().manual_seed(5))

    ref_lg = asm.interpret(lst, x).logits
    ok = lambda c: simp.kl_divergence(ref_lg, asm.interpret(c, x).logits)[0] <= 0.02
    snapped = simp._stage_snap_units(lst, x, ok)
    realigned = simp._stage_realign_subsets(snapped, x, ok, allow_same_rank=True)
    st = simp.listing_stats(realigned)
    assert st["ov"] == 2
    assert st["mlp"] == 2
    assert ok(realigned)


def test_simplify_merges_partially_overlapping_heads():
    n, d, H, D, V = 4, 10, 2, 4, 4
    embed = np.zeros((V, d), dtype=np.float32)
    embed[:, 0] = 8.0
    for v in range(V):
        embed[v, 1 + v] = 2.0
    pos = np.zeros((n, d), dtype=np.float32)
    ly = _btga_layer(H, D, 0, d)
    for h in (0, 1):
        for u in (0, 1):
            ly.ov[h, u, 0, 1 + u] = 8.0
            ly.ov[h, u, 1, 1 + u] = 1.0
            ly.ov[h, u, 2, 5 + u] = 6.0
    ly.ov[0, 2, 0, 3] = 8.0
    ly.ov[0, 2, 1, 3] = 1.0
    ly.ov[0, 2, 2, 7] = 10.0
    ly.ov[1, 2, 0, 4] = 8.0
    ly.ov[1, 2, 1, 4] = 1.0
    ly.ov[1, 2, 2, 8] = 10.0
    reads = np.zeros((V, d), dtype=np.float32)
    for v in range(V):
        reads[v, 5 + v] = 8.0
    lst = _btga_listing(
        n=n, d=d, H=H, D=D, M=0, layers=[ly],
        embed=embed, pos=pos, reads=reads, vocab=V, out=V,
    )
    x = torch.randint(0, V, (256, n), generator=torch.Generator().manual_seed(6))
    ref_lg = asm.interpret(lst, x).logits
    ok = lambda c: simp.kl_divergence(ref_lg, asm.interpret(c, x).logits)[0] <= 0.02
    merged = simp._stage_merge_heads(lst, x, ok)
    st = simp.listing_stats(merged)
    assert st["heads"] == 1
    assert st["ov"] == 4
    assert ok(merged)


def test_simplify_merges_behaviorally_equivalent_head_remainders():
    n, d, H, D, V = 4, 8, 2, 3, 3
    embed = np.zeros((V, d), dtype=np.float32)
    embed[:, 0] = 8.0
    for v in range(V):
        embed[v, 1 + v] = 2.0
    pos = np.zeros((n, d), dtype=np.float32)
    ly = _btga_layer(H, D, 0, d)
    ly.ov[0, 0, 0] = [-1.0, 12.0, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ly.ov[0, 0, 1] = [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ly.ov[0, 0, 2, 4] = 8.0

    ly.ov[1, 0, 0] = [-1.0, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ly.ov[1, 0, 1] = [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ly.ov[1, 0, 2, 4] = 4.0
    ly.ov[1, 1, 0] = [-1.0, 0.0, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ly.ov[1, 1, 1] = [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ly.ov[1, 1, 2, 4] = 4.0

    reads = np.zeros((V, d), dtype=np.float32)
    reads[0, 4] = 6.0
    reads[1, 4] = -6.0
    reads[2, 3] = 4.0
    lst = _btga_listing(
        n=n, d=d, H=H, D=D, M=0, layers=[ly],
        embed=embed, pos=pos, reads=reads, vocab=V, out=V,
    )
    x = torch.randint(0, V, (256, n), generator=torch.Generator().manual_seed(8))
    ref_lg = asm.interpret(lst, x).logits
    ok = lambda c: simp.kl_divergence(ref_lg, asm.interpret(c, x).logits)[0] <= 0.05
    merged = simp._stage_merge_heads(lst, x, ok)
    st = simp.listing_stats(merged)
    assert st["heads"] == 1
    assert st["ov"] == 1
    assert ok(merged)


def test_simplify_bgdn_snaps_controls_convs_and_drops_dead_head():
    # 1-layer 2-head bGDN continuous NoPE model:
    # - Head 0 accumulates x (slot 1) with near-constant alpha (~0.95, tiny a_read noise),
    #   near-constant beta (~1.0, tiny b_read noise), lag-0-dominant convs (tiny older-tap noise),
    #   and writes to slot 2.
    # - Head 1 is pure tiny noise (should be completely dropped).
    rng = np.random.default_rng(12)
    n, d, H, D, K = 5, 6, 2, 3, 4
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 1] = 1.0
    val_bias = np.zeros(d, dtype=np.float32)
    val_bias[0] = 6.0

    ly = _bgdn_layer(H, D, 0, d, K)
    # Head 0: clean accumulator on k0, q0, ov0 with tiny noise on controls, older conv taps, and unused channels
    ly.a_read[0] = rng.normal(scale=1e-3, size=d).astype(np.float32)
    ly.A_log[0] = -2.0
    ly.dt_bias[0] = -1.0
    ly.b_read[0] = rng.normal(scale=1e-3, size=d).astype(np.float32)
    ly.k[0, 0, 0] = 2.0
    ly.k_conv[0, 0] = [1e-3, -1e-3, 1e-3, 1.0]
    ly.q[0, 0, 0] = 2.0
    ly.q_conv[0, 0] = [1e-3, 1e-3, -1e-3, 1.0]
    ly.ov[0, 0, 0, 0] = 6.0
    ly.ov[0, 0, 1, 1] = 2.0
    ly.ov[0, 0, 2, 2] = 8.0
    ly.v_conv[0, 0] = [1e-3, -1e-3, 1e-3, 1.0]
    # Unused noisy channel in head 0
    ly.k[0, 1] = rng.normal(scale=1e-3, size=d).astype(np.float32)
    ly.k_conv[0, 1] = rng.normal(scale=1e-3, size=K).astype(np.float32)
    ly.q[0, 1] = rng.normal(scale=1e-3, size=d).astype(np.float32)
    ly.q_conv[0, 1] = rng.normal(scale=1e-3, size=K).astype(np.float32)
    # Head 1: dead noise
    ly.k[1] = rng.normal(scale=1e-3, size=(D, d)).astype(np.float32)
    ly.k_conv[1] = rng.normal(scale=1e-3, size=(D, K)).astype(np.float32)
    ly.q[1] = rng.normal(scale=1e-3, size=(D, d)).astype(np.float32)
    ly.q_conv[1] = rng.normal(scale=1e-3, size=(D, K)).astype(np.float32)
    ly.ov[1] = rng.normal(scale=1e-3, size=(D, 3, d)).astype(np.float32)
    ly.v_conv[1] = rng.normal(scale=1e-3, size=(D, K)).astype(np.float32)

    reads = np.zeros((2, d), dtype=np.float32)
    reads[0, 2] = 6.0
    reads[1, 2] = -6.0
    lst = asm.Listing(
        arch="bgdn", n=n, readout="last", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=0, d=d, vocab=None, out=2,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly], reads=reads, conv_size=K, val_bias=val_bias,
    )
    x = torch.randn(256, n, generator=torch.Generator().manual_seed(9))
    res = simp.simplify(lst, x, max_kl=0.02, max_tail_kl=0.2, sigfigs=2)
    st = res.report["simplified"]
    ly_s = res.listing.layers[0]
    assert st["heads"] == 1
    assert st["k"] == 1 and st["q"] == 1 and st["ov"] == 1
    assert not ly_s.a_read[0].any()          # constant alpha snapped to a_read = 0
    assert not ly_s.b_read[0].any()          # constant beta ~ 1 snapped to b_read = 0
    assert not ly_s.v_conv[0, 0, :-1].any()  # older conv taps snapped to 0
    assert res.report["kl"] <= 0.02
    assert res.report["tail_kl"] <= 0.2
    # Round-trips cleanly through text -> parse -> interpret
    back = asm.parse(res.text(x))
    assert torch.allclose(asm.interpret(back, x).logits, asm.interpret(res.listing, x).logits, atol=1e-5)


def test_simplify_bgdn_merges_q_and_ov_and_compensates_rmsnorm():
    # 1-layer 1-head bGDN model with duplicate Q channels (q0 == q1, both reading k0 via B)
    # and duplicate OV channels (ov0 == ov1, identical gate/v/conv -> shared-write merge with
    # RMSNorm_D write compensation).
    n, d, H, D, K = 5, 6, 1, 4, 4
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 1] = 1.0
    val_bias = np.zeros(d, dtype=np.float32)
    val_bias[0] = 6.0

    ly = _bgdn_layer(H, D, 0, d, K)
    ly.A_log[0] = -2.0
    ly.dt_bias[0] = -1.0
    ly.k[0, 0, 0] = 1.0
    ly.k_conv[0, 0] = [0.0, 0.0, 0.0, 2.0]
    # Duplicate Q channels q0 & q1 (identical reads/convs, splitting weight in B[:, 0])
    for qi in (0, 1):
        ly.q[0, qi, 0] = 1.0
        ly.q_conv[0, qi] = [0.0, 0.0, 0.0, 2.0]
        ly.B[0, qi] = [1.0, 0.0, 0.0, 0.0]
    # Duplicate OV channels ov0 & ov1 (identical gate, v, v_conv) writing to slot 2
    for oi in (0, 1):
        ly.ov[0, oi, 0, 0] = 6.0
        ly.ov[0, oi, 1, 1] = 1.0
        ly.ov[0, oi, 2, 2] = 4.0
        ly.v_conv[0, oi] = [0.0, 0.0, 0.0, 2.0]
    # Third OV channel ov2 reading different direction (slot 0) so RMSNorm_D couples ov0/ov1 with ov2
    ly.ov[0, 2, 0, 0] = 6.0
    ly.ov[0, 2, 1, 0] = 1.0
    ly.ov[0, 2, 2, 3] = 2.0
    ly.v_conv[0, 2] = [0.0, 0.0, 0.0, 1.0]

    reads = np.zeros((2, d), dtype=np.float32)
    reads[0] = [0.0, 0.0, 6.0, 1.0, 0.0, 0.0]
    reads[1] = [0.0, 0.0, -6.0, -1.0, 0.0, 0.0]
    lst = asm.Listing(
        arch="bgdn", n=n, readout="last", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=0, d=d, vocab=None, out=2,
        embed=embed, pos=np.zeros((n, d), dtype=np.float32),
        layers=[ly], reads=reads, conv_size=K, val_bias=val_bias,
    )
    x = torch.randn(256, n, generator=torch.Generator().manual_seed(14))
    res = simp.simplify(lst, x, max_kl=0.02, max_tail_kl=0.2, sigfigs=2)
    st = res.report["simplified"]
    assert st["q"] == 1
    assert st["ov"] <= 2
    assert res.report["kl"] <= 0.02
    assert res.report["tail_kl"] <= 0.2


def test_simplify_folds_constant_pos_into_discrete_embed():
    # Discrete 1-layer bTGA where pos is constant across all positions and supplies the anchor
    # slot needed by the OV gate (zeroing pos alone breaks the model, folding mean(pos) into
    # embed drops pos cleanly with 100% agreement).
    n, d, H, D, V = 4, 6, 1, 2, 3
    embed = np.zeros((V, d), dtype=np.float32)
    for v in range(V):
        embed[v, 1 + v] = 2.0
    pos = np.zeros((n, d), dtype=np.float32)
    pos[:, 0] = 6.0  # constant across all positions
    ly = _btga_layer(H, D, 0, d)
    ly.ov[0, 0, 0, 0] = 6.0   # relies on anchor slot 0 (supplied by pos)
    ly.ov[0, 0, 1, 1] = 1.0
    ly.ov[0, 0, 2, 4] = 8.0
    reads = np.zeros((V, d), dtype=np.float32)
    reads[0, 4] = 6.0
    reads[1, 2] = 6.0
    reads[2, 3] = 6.0
    lst = _btga_listing(
        n=n, d=d, H=H, D=D, M=0, layers=[ly],
        embed=embed, pos=pos, reads=reads, vocab=V, out=V,
    )
    x = torch.randint(0, V, (256, n), generator=torch.Generator().manual_seed(15))
    res = simp.simplify(lst, x, max_kl=0.02, max_tail_kl=0.2, sigfigs=2)
    assert not res.listing.pos.any()
    assert res.report["kl"] <= 0.02
    assert res.report["tail_kl"] <= 0.2


def test_simplify_heterogeneous_block_routed_lm():
    """`simplify.simplify` supports heterogeneous `(bgdn H1 D1) (btga H2 D2)` + `(block-routing K)` LMs."""
    from test_lm_decompile import _make_heterogeneous_routed_listing

    lst = _make_heterogeneous_routed_listing(seed=3)
    x = torch.randint(0, 32, (8, 12), generator=torch.Generator().manual_seed(0))
    s0 = simp.listing_stats(lst)
    res = simp.simplify(lst, x, max_kl=0.1, max_tail_kl=0.25, max_rounds=1)
    s1 = simp.listing_stats(res.listing)
    assert s1["nnz"] <= s0["nnz"]
    assert "agree" not in res.report and "keep" not in res.report
    assert res.report["kl"] <= 0.1
    assert res.report["tail_kl"] <= 0.25
    # Simplified listing must round-trip cleanly through new header-geometry etaoin text!
    txt = asm.format_listing(res.listing)
    assert "(bgdn 2 8) (btga 1 16)" in txt and "(blocks 2 2)" in txt and "block-routing" not in txt
    back = asm.parse(txt)
    assert torch.allclose(asm.interpret(res.listing, x).logits, asm.interpret(back, x).logits, atol=1e-4)

    # Purely KL-governed Stage 2a respects both the round-1 coarse KL fraction and tail KL cap.
    res_kl = simp.simplify(lst, x, max_kl=0.5, max_tail_kl=1.0, max_rounds=1)
    st_2a = next(s for s in res_kl.report["stages"] if s["stage"] == "r1_2a_coarse_drop")
    assert "agree" not in st_2a
    assert st_2a["kl"] <= 0.5 * 0.02 + 1e-6
    assert st_2a["tail_kl"] <= 1.0 * 0.02 + 1e-6


def test_simplify_scaled_tail_kl_auto():
    """Default `max_tail_kl='auto'` scales proportionally as `20 * max_kl`, while `None` disables it."""
    assert simp.resolve_tail_kl(0.05, "auto") == pytest.approx(1.0)
    assert simp.resolve_tail_kl(0.02, "auto") == pytest.approx(0.4)
    assert simp.resolve_tail_kl(None, "auto") is None
    assert simp.resolve_tail_kl(0.05, None) is None
    assert simp.resolve_tail_kl(0.05, 0.25) == pytest.approx(0.25)

    cfg = ModelConfig(task="hist", seq_len=5, arch="btga", d_model=8, n_layers=2, n_heads=2, mlp_dim=4)
    model = build_model(cfg, seed=0).eval()
    x = _batch(cfg, 64, seed=1)
    res, _ = simp.simplify_model(model, max_kl=0.05, x=x)
    assert res.report["max_tail_kl"] == pytest.approx(1.0)
    assert res.report["kl"] <= 0.05
    assert res.report["tail_kl"] <= 1.0


def test_simplify_routers_B_diagonalization_and_width_pruning():
    """Simplifier drops dead routers, diagonalizes permutation `B_h`, shrinks `d -> k`, and assembles."""
    d, H, D, V, n = 8, 2, 4, 4, 5
    # Put all live signal in scattered slots {1, 4, 6}; leave {0, 2, 3, 5, 7} dead.
    embed = np.zeros((V, d), dtype=np.float32)
    embed[0, 1] = 3.0; embed[0, 4] = 2.0
    embed[1, 1] = 3.0; embed[1, 4] = -2.0
    embed[2, 1] = 3.0; embed[2, 6] = 2.0
    embed[3, 1] = 3.0; embed[3, 6] = -2.0

    # Layer 0: live bTGA head 0 with permuted 1-to-1 B_h (q0->k2, q1->k0), dead MLP with noisy router!
    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((4, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
        mlp_router=(np.full(d, 0.1234567, dtype=np.float32), np.array([-1.234567, 1.234567], dtype=np.float32)),
    )
    ly0.q[0, 0, 4] = 4.0
    ly0.q[0, 1, 6] = 4.0
    ly0.k[0, 2, 4] = 4.0
    ly0.k[0, 0, 6] = 4.0
    ly0.B[0] = 0.0
    ly0.B[0, 0, 2] = 1.0
    ly0.B[0, 1, 0] = 1.0
    ly0.ov[0, 0, 0, 1] = 6.0
    ly0.ov[0, 0, 1, 4] = 1.0
    ly0.ov[0, 0, 2, 4] = 3.0
    ly0.ov[0, 1, 0, 1] = 6.0
    ly0.ov[0, 1, 1, 6] = 1.0
    ly0.ov[0, 1, 2, 6] = 3.0

    # Layer 1: completely dead attention & MLP with noisy routers
    ly1 = asm.Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((4, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
        attn_router=(np.full(d, 0.05, dtype=np.float32), np.array([-0.5, 0.5], dtype=np.float32)),
        mlp_router=(np.full(d, -0.05, dtype=np.float32), np.array([0.4, -0.4], dtype=np.float32)),
    )
    reads = np.zeros((V, d), dtype=np.float32)
    reads[0, 4] = 5.0
    reads[1, 4] = -5.0
    reads[2, 6] = 5.0
    reads[3, 6] = -5.0
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=4, d=d, vocab=V, out=V,
        embed=embed, pos=None, layers=[ly0, ly1], reads=reads,
        routing_block_size=2,
        readout_router=(np.full(d, 0.001, dtype=np.float32), np.array([0.001, -0.001], dtype=np.float32)),
    )
    x = torch.randint(0, V, (128, n), generator=torch.Generator().manual_seed(7))
    res = simp.simplify(lst, x, max_kl=0.05, sigfigs=2)
    out = res.listing

    # Width shrunk d=8 -> <= 3, dead routers zeroed, B_h diagonalized, and assembles cleanly!
    assert out.d <= 3
    assert not out.layers[0].mlp_router[0].any() and not out.layers[0].mlp_router[1].any()
    assert not out.layers[1].attn_router[0].any() and not out.layers[1].attn_router[1].any()
    assert not out.layers[1].mlp_router[0].any() and not out.layers[1].mlp_router[1].any()
    # B_h on head 0 must be diagonal (zero off-diagonal entries!)
    B0 = out.layers[0].B[0]
    assert np.allclose(B0 - np.diag(np.diag(B0)), 0.0, atol=1e-6)
    # Round-trips through etaoin text AND assembles into a working minimal-width PyTorch model!
    back = asm.parse(asm.format_listing(out))
    m_asm = asm.assemble(back, "reverse")
    assert m_asm.cfg.d_model == out.d
    assert torch.allclose(m_asm(x[:16]), asm.interpret(back, x[:16], dtype=torch.float32).logits, atol=1e-3, rtol=1e-4)


def test_simplify_bgdn_convs_head_merge_and_collinear_swiglu():
    """Simplifier snaps lag-k convs, merges compatible bGDN heads, and snaps collinear SwiGLU units."""
    d, H, D, M, V, n, K = 4, 2, 4, 2, 4, 6, 4
    embed = np.zeros((V, d), dtype=np.float32)
    embed[:, 0] = 3.0
    embed[0, 1] = 2.0; embed[0, 2] = 2.0
    embed[1, 1] = 2.0; embed[1, 2] = -2.0
    embed[2, 1] = -2.0; embed[2, 2] = 2.0
    embed[3, 1] = -2.0; embed[3, 2] = -2.0

    # Layer 0 (bGDN): two compatible alpha=1, beta=1 heads with 1 OV channel each -> pack into 1 head,
    # plus a lag-1 conv with tiny older-tap noise and an unqueried K ballast channel!
    ly0 = asm.Layer(
        mixer="bgdn",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((M, 3, d), dtype=np.float32),
        q_conv=np.zeros((H, D, K), dtype=np.float32),
        k_conv=np.zeros((H, D, K), dtype=np.float32),
        v_conv=np.zeros((H, D, K), dtype=np.float32),
        a_read=np.zeros((H, d), dtype=np.float32),
        b_read=np.zeros((H, d), dtype=np.float32),
        A_log=np.zeros(H, dtype=np.float32),
        dt_bias=np.full(H, -25.0, dtype=np.float32),
    )
    # Head 0: well-conditioned lag-1 k_conv with small older-tap noise + unqueried k[0, 2] ballast
    ly0.q[0, 0, 0] = 2.0; ly0.q_conv[0, 0] = [0.02, -0.01, 0.0, 4.0]
    ly0.k[0, 0, 0] = 2.0; ly0.k_conv[0, 0] = [0.02, -0.01, 5.0, 0.0]  # dominant lag-1!
    ly0.k[0, 2, 0] = 0.05; ly0.k_conv[0, 2] = [0.0, 0.0, 0.0, 0.05]   # tiny unqueried K ballast
    ly0.B[0, 0] = [1.0, 0.0, 0.0, 0.0]
    ly0.ov[0, 0, 0, 0] = 6.0; ly0.ov[0, 0, 1] = [1.5, 0.5, 0.0, 0.0]; ly0.v_conv[0, 0] = [0.0, 0.0, 0.0, 3.0]; ly0.ov[0, 0, 2, 3] = 3.0

    # Head 1: twin alpha=1, beta=1 dynamics and matching Q/K, 1 OV channel -> should merge into Head 0!
    ly0.q[1, 0, 0] = 2.0; ly0.q_conv[1, 0] = [0.0, 0.0, 0.0, 4.0]
    ly0.k[1, 0, 0] = 2.0; ly0.k_conv[1, 0] = [0.0, 0.0, 5.0, 0.0]
    ly0.B[1, 0] = [1.0, 0.0, 0.0, 0.0]
    ly0.ov[1, 0, 0, 0] = 6.0; ly0.ov[1, 0, 1] = [1.5, 0.0, 0.5, 0.0]; ly0.v_conv[1, 0] = [0.0, 0.0, 0.0, 3.0]; ly0.ov[1, 0, 2, 3] = -2.0

    # Near-collinear SwiGLU unit in L0 MLP (`gate` and `up` nearly parallel!)
    ly0.mlp[0, 0] = [0.5, 1.5, -1.0, 2.0]
    ly0.mlp[0, 1] = [0.51, 1.49, -1.01, 2.0]
    ly0.mlp[0, 2] = [0.0, 0.0, 0.0, 4.0]

    reads = np.zeros((V, d), dtype=np.float32)
    reads[0, 3] = 4.0; reads[1, 3] = -4.0; reads[2, 1] = 3.0; reads[3, 2] = 3.0
    lst = asm.Listing(
        arch="bgdn", n=n, readout="all", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=V, out=V,
        embed=embed, pos=None, layers=[ly0], reads=reads, conv_size=K, routing_block_size=1,
    )
    x = torch.randint(0, V, (128, n), generator=torch.Generator().manual_seed(11))
    res = simp.simplify(lst, x, max_kl=0.05, sigfigs=3)
    out = res.listing
    assert res.report["kl"] <= 0.05
    # Compatible bGDN heads merged into 1 live head!
    live_heads = sum(1 for h in range(H) if out.layers[0].ov[h, :, 2].any())
    assert live_heads == 1
    # All surviving live convs snapped to single tap!
    for c_arr in (out.layers[0].q_conv, out.layers[0].k_conv, out.layers[0].v_conv):
        assert int((np.count_nonzero(c_arr, axis=-1) > 1).sum()) == 0
    # Surviving MLP unit has exact collinear gate & up!
    if out.layers[0].mlp[0, 2].any():
        wg = out.layers[0].mlp[0, 0].astype(np.float64)
        wu = out.layers[0].mlp[0, 1].astype(np.float64)
        cos_gu = abs(float(np.dot(wg, wu)) / (np.linalg.norm(wg) * np.linalg.norm(wu) + 1e-12))
        assert cos_gu >= 0.999


def test_simplify_mean_write_absorption_and_downstream_nullspace():
    """Mild mean-write absorption drops constant-write units that fail raw zero-ablation, and
    downstream-nullspace pruning clears unread final-layer write coordinates."""
    d, H, D, V, n = 4, 1, 4, 4, 4
    embed = np.zeros((V, d), dtype=np.float32)
    embed[:, 0] = 3.0
    embed[0, 1] = 2.0; embed[1, 1] = -2.0; embed[2, 2] = 2.0; embed[3, 2] = -2.0

    ly0 = asm.Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
    )
    # Unit 0: purely constant-value OV unit shifting slot 1 by a large constant +4 (zero-ablation hurts KL,
    # while absorbing its mean write into `embed` drops the unit cleanly!). Also writes into unread slot 3!
    ly0.ov[0, 0, 0, 0] = 8.0
    ly0.ov[0, 0, 1, 0] = 1.0
    ly0.ov[0, 0, 2, 1] = 4.0
    ly0.ov[0, 0, 2, 3] = 2.0  # slot 3 is never read by readout!

    reads = np.zeros((V, d), dtype=np.float32)
    reads[0, 1] = 4.0; reads[1, 1] = -4.0; reads[2, 2] = 4.0; reads[3, 2] = -4.0
    lst = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=0, d=d, vocab=V, out=V,
        embed=embed, pos=None, layers=[ly0], reads=reads, routing_block_size=1,
    )
    x = torch.randint(0, V, (128, n), generator=torch.Generator().manual_seed(19))
    res = simp.simplify(lst, x, max_kl=0.05, sigfigs=2)
    assert res.report["kl"] <= 0.05
    # Constant OV unit absorbed & dropped (0 live units), and unread slot 3 pruned (`d <= 3`)!
    assert simp.listing_stats(res.listing)["units"] == 0
    assert res.listing.d <= 3



