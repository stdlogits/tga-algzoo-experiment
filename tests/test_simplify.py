import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from tga_algzoo.etaoin import asm, simplify as simp
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.models.tasks import sample_batch, step_generator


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

    res = simp.simplify(lst, x_cal, max_kl=0.05, max_tail_kl=0.25)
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
    res = simp.simplify(lst, x, max_kl=0.05, max_tail_kl=0.25)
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
    r1, _ = simp.simplify_model(model, max_kl=0.05, max_tail_kl=0.25, min_score=0.97, x=x)
    r2, _ = simp.simplify_model(model, max_kl=0.05, max_tail_kl=0.25, min_score=0.97, x=x)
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
    res_loose = simp.simplify(lst, x, max_kl=None, max_tail_kl=None)
    assert res_loose.report["simplified"]["mlp"] == 0

    res_kl = simp.simplify(lst, x, max_kl=0.05, max_tail_kl=0.25)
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
    res_mean_only = simp.simplify(lst, x_cal, max_kl=0.1, max_tail_kl=None)
    assert res_mean_only.report["simplified"]["mlp"] == 0

    # Default max_kl + max_tail_kl (CVaR_99) strictly protects the rare branch.
    res_v2 = simp.simplify(lst, x_cal)
    assert res_v2.report["simplified"]["mlp"] == 1
    assert res_v2.report["kl"] <= 0.05
    assert res_v2.report["tail_kl"] <= 0.25
    assert (asm.interpret(res_v2.listing, x_rare).logits.argmax(-1) == 1).all()


def test_simplify_kurtosis_guards_realign_heads():
    g = torch.Generator().manual_seed(0)
    gauss = torch.randn(512, 6, dtype=torch.float64, generator=g)
    assert simp._basis_is_unprivileged(gauss)

    idx = torch.randint(0, 6, (512,), generator=g)
    onehot = torch.nn.functional.one_hot(idx, 6).double()
    assert not simp._basis_is_unprivileged(onehot)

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
    res = simp.simplify(lst, x, max_kl=0.02, max_tail_kl=0.2)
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
    res = simp.simplify(lst, x, max_kl=0.05, max_tail_kl=0.5)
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

    res = simp.simplify(lst, x, max_kl=0.05, max_tail_kl=0.5)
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
    res = simp.simplify(lst, x, max_kl=0.02, max_tail_kl=0.2)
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
    res = simp.simplify(lst, x, max_kl=0.02, max_tail_kl=0.2)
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
    res = simp.simplify(lst, x, max_kl=0.02, max_tail_kl=0.2)
    assert not res.listing.pos.any()
    assert res.report["kl"] <= 0.02
    assert res.report["tail_kl"] <= 0.2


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


def test_simplify_heterogeneous_block_routed_lm():
    """`simplify.simplify` supports heterogeneous `(bgdn H1 D1) (btga H2 D2)` + `(block-routing K)` LMs."""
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
    res = simp.simplify(lst, x, max_kl=0.05)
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
    res = simp.simplify(lst, x, max_kl=0.05)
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
    res = simp.simplify(lst, x, max_kl=0.05)
    assert res.report["kl"] <= 0.05
    # Constant OV unit absorbed & dropped (0 live units), and unread slot 3 pruned (`d <= 3`)!
    assert simp.listing_stats(res.listing)["units"] == 0
    assert res.listing.d <= 3


def test_simplify_round1_adversarial_regressions():
    """Regression suite for Round 1 adversarial audit fixes:
    - `_diagonalize_B_head` keeps dead Q rows at exact identity (zero phantom Q units),
    - `canonicalize_gauge` normalizes bGDN `B_h` global scale & sign (exact 0-KL) and folds
      constant-alpha `(A_log, dt_bias)` into `A_log = 0`,
    - `bTGA` `gamma ≈ 1.0` snaps to exact `1.0`,
    - per-position `pos` pruning drops dead positions while keeping BOS `pos[0]`,
    """
    d, H, D, V, n, K = 4, 2, 4, 4, 5, 4
    embed = np.zeros((V, d), dtype=np.float32)
    embed[:, 0] = 3.0
    embed[0, 1] = 2.0; embed[1, 1] = -2.0; embed[2, 2] = 2.0; embed[3, 2] = -2.0

    # 1. bGDN with nq=1, nk=2 (non-square B_h), scaled negative B_h = -0.73 * I, non-zero A_log with a_read=0
    ly_g = asm.Layer(
        mixer="bgdn",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        q_conv=np.zeros((H, D, K), dtype=np.float32),
        k_conv=np.zeros((H, D, K), dtype=np.float32),
        v_conv=np.zeros((H, D, K), dtype=np.float32),
        a_read=np.zeros((H, d), dtype=np.float32),
        b_read=np.zeros((H, d), dtype=np.float32),
        A_log=np.array([0.7, 0.0], dtype=np.float32),
        dt_bias=np.array([-1.5, 0.0], dtype=np.float32),
    )
    ly_g.q[0, 1, 0] = 2.0; ly_g.q_conv[0, 1, -1] = 3.0
    ly_g.k[0, 0, 1] = 2.0; ly_g.k_conv[0, 0, -1] = 3.0
    ly_g.k[0, 2, 0] = 2.0; ly_g.k_conv[0, 2, -1] = 3.0
    ly_g.B[0, 1] = [0.0, 0.0, -0.73, 0.0]  # q1 -> k2 with negative global scale
    ly_g.ov[0, 0, 0, 0] = 6.0; ly_g.ov[0, 0, 1, 1] = 2.0; ly_g.v_conv[0, 0, -1] = 3.0; ly_g.ov[0, 0, 2, 3] = 4.0

    reads = np.zeros((V, d), dtype=np.float32)
    reads[0, 3] = 4.0; reads[1, 3] = -4.0; reads[2, 1] = 3.0; reads[3, 2] = 3.0
    lst_g = asm.Listing(
        arch="bgdn", n=n, readout="all", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=0, d=d, vocab=V, out=V,
        embed=embed, pos=None, layers=[ly_g], reads=reads, conv_size=K, routing_block_size=1,
    )
    x = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(23))
    lg0 = asm.interpret(lst_g, x).logits
    canon = simp.canonicalize_gauge(lst_g)
    lg1 = asm.interpret(canon, x).logits
    assert torch.allclose(lg0, lg1, atol=1e-5, rtol=1e-5)
    # Dead Q rows must stay exact identity (only 1 live Q unit counted!)
    assert simp.listing_stats(canon)["q"] == 1
    # Sign normalized to positive in canonicalize_gauge, and global scale -> exact I in simplify()!
    assert float(canon.layers[0].B[0, 0, 0]) > 0.0
    # Constant-alpha A_log folded into exact 0.0!
    assert float(canon.layers[0].A_log[0]) == 0.0
    res_g = simp.simplify(lst_g, x, max_kl=0.05)
    assert res_g.report["kl"] <= 0.05
    assert np.allclose(res_g.listing.layers[0].B[0], np.eye(D), atol=1e-6)

    # 2. bTGA gamma ≈ 1.0 snap, BOS-only per-position pos pruning, and clean router rounding
    ly_t = asm.Layer(
        mixer="btga",
        q=np.zeros((1, D, d), dtype=np.float32),
        k=np.zeros((1, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (1, D, D)).copy(),
        ov=np.zeros((1, D, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        gamma=np.array([[1.03, 1.0, 1.0, 1.0]], dtype=np.float32),
    )
    ly_t.q[0, 0, 1] = 3.0; ly_t.k[0, 0, 1] = 3.0
    ly_t.ov[0, 0, 0, 0] = 6.0; ly_t.ov[0, 0, 1, 2] = 2.0; ly_t.ov[0, 0, 2, 3] = 4.0
    pos = np.zeros((n, d), dtype=np.float32)
    pos[0, 3] = 5.0           # load-bearing BOS signal
    pos[1:, 1] = 1e-3         # tiny dead non-BOS positions
    lst_t = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=True,
        heads=1, head_dim=D, mlp_dim=0, d=d, vocab=V, out=V,
        embed=embed, pos=pos, layers=[ly_t], reads=reads, routing_block_size=1,
        readout_router=(np.zeros(d, dtype=np.float32), np.array([1.23456, -0.56789], dtype=np.float32)),
    )
    res_t = simp.simplify(lst_t, x, max_kl=0.05)
    assert res_t.report["kl"] <= 0.05
    # Non-BOS positions pruned to exact 0 while BOS survives
    assert res_t.listing.pos[0].any() and not res_t.listing.pos[1:].any()
    # gamma ≈ 1.0 snapped to exact 1.0
    assert np.allclose(res_t.listing.layers[0].gamma, 1.0, atol=1e-6)


def test_simplify_round2_adversarial_regressions():
    """Regression suite for Round 2 adversarial audit fixes:
    - `canonicalize_gauge` is strictly 0-KL even with unwired bTGA Q/K RMSNorm ballast,
    - `canonicalize_gauge` orients bGDN dominant conv taps positive (0-KL),
    - `_constant_anchor_slot` picks true constant bias over higher-mean varying continuous input,
    - `pos` median offset folds into `embed` so BOS-only `pos[1:]` prunes cleanly,
    - softmax-invariant near-constant `reads` columns prune cleanly.
    """
    d, H, D, V, n = 4, 1, 4, 4, 5
    embed = np.zeros((V, d), dtype=np.float32)
    embed[:, 0] = 3.0
    embed[0, 1] = 2.0; embed[1, 1] = -2.0; embed[2, 2] = 2.0; embed[3, 2] = -2.0

    # 1. bTGA with unwired ballast Q channel (B[0, 1, :] == 0, q[0, 1] != 0) -> canonicalize_gauge MUST be 0-KL!
    ly = _btga_layer(H, D, 0, d)
    ly.q[0, 0, 1] = 3.0; ly.k[0, 0, 1] = 3.0
    ly.q[0, 1, 2] = 2.0  # nonzero ballast Q with zero B row!
    ly.B[0, 1] = 0.0
    ly.ov[0, 0, 0, 0] = 6.0; ly.ov[0, 0, 1, 2] = 2.0; ly.ov[0, 0, 2, 3] = 4.0
    reads = np.zeros((V, d), dtype=np.float32)
    reads[0, 3] = 4.0; reads[1, 3] = -4.0; reads[2, 1] = 3.0; reads[3, 2] = 3.0
    reads[:, 0] = 5.0  # pure softmax-invariant constant column!
    pos = np.zeros((n, d), dtype=np.float32)
    pos[:, 2] = 1.5    # constant offset across all positions
    pos[0, 3] = -8.0   # genuinely load-bearing BOS-only signal (flips slot 3 sign vs +4 OV write!)
    lst = _btga_listing(
        n=n, d=d, H=H, D=D, M=0, layers=[ly], embed=embed, pos=pos, reads=reads,
        vocab=V, out=V, readout="all",
    )
    x = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(31))
    lg0 = asm.interpret(lst, x).logits
    canon = simp.canonicalize_gauge(lst)
    kl_c, _ = simp.kl_divergence(lg0, asm.interpret(canon, x).logits)
    assert kl_c < 1e-10
    # Simplify folds median pos offset, prunes pos[1:] -> 0, and drops softmax-nullspace reads column!
    res = simp.simplify(lst, x, max_kl=0.05)
    assert res.report["kl"] <= 0.05
    assert res.listing.pos[0].any() and not res.listing.pos[1:].any()

    # 2. _constant_anchor_slot prefers true constant bias slot over high-mean varying input slot!
    x_cont = torch.rand(128, n, generator=torch.Generator().manual_seed(32)) * 10.0  # mean=5, std=2.9
    emb_c = np.zeros((1, d), dtype=np.float32)
    emb_c[0, 1] = 1.0  # slot 1 gets varying x ~ U(0, 10)
    vb_c = np.zeros(d, dtype=np.float32)
    vb_c[2] = 1.0      # slot 2 gets exact constant 1.0 (smaller |mean| than slot 1!)
    lst_c = asm.Listing(
        arch="bgdn", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=D, mlp_dim=0, d=d, vocab=None, out=2,
        embed=emb_c, pos=None, layers=[_bgdn_layer(1, D, 0, d, 4)], reads=np.zeros((2, d), dtype=np.float32),
        conv_size=4, val_bias=vb_c,
    )
    run_c = asm.interpret(lst_c, x_cont)
    assert simp._constant_anchor_slot(run_c, d) == 2


def test_simplify_round3_adversarial_regressions():
    """Regression suite for Round 3 adversarial audit fixes:
    - Bug 1: large-vocab `out=4096` `simplify` completes cleanly on CPU & MPS without float64 TypeError
      and matches fresh `interpret` KL/MAE,
    - Bug 2: `_FastEval.ensure_run` actually produces a `slim_cache=True` `Run` (no `q`/`k` keys),
    - Bug 4: `canonicalize_gauge` is strictly 0-KL on `bGDN` with nonzero `q`/`q_conv` ballast and `B[h, i, :] == 0`,
    - Track 2 #3: `simplify(lst_out1, x)` with default `scalar=False` auto-detects `scalar=True` and preserves `score >= 0.98`,
    - Track 2 #1: `bGDN` closed-OV fallback zeros gate + write while preserving `output_norm` ballast `v`/`v_conv`.
    """
    # 1. Bug 1: large-vocab out=4096 simplify on CPU (and MPS when available)
    rng = np.random.default_rng(41)
    d_b, H_b, D_b, M_b, V_in, V_out, n_b = 8, 1, 4, 4, 32, 4096, 4
    embed_b = rng.normal(scale=0.5, size=(V_in, d_b)).astype(np.float32)
    embed_b[:, 0] = 3.0
    ly_b = _btga_layer(H_b, D_b, M_b, d_b)
    ly_b.q[:] = rng.normal(scale=0.5, size=(H_b, D_b, d_b)).astype(np.float32)
    ly_b.k[:] = rng.normal(scale=0.5, size=(H_b, D_b, d_b)).astype(np.float32)
    ly_b.ov[:] = rng.normal(scale=0.4, size=(H_b, D_b, 3, d_b)).astype(np.float32)
    ly_b.mlp[:] = rng.normal(scale=0.4, size=(M_b, 3, d_b)).astype(np.float32)
    reads_b = rng.normal(scale=0.4, size=(V_out, d_b)).astype(np.float32)
    lst_big = _btga_listing(
        n=n_b, d=d_b, H=H_b, D=D_b, M=M_b, layers=[ly_b],
        embed=embed_b, pos=np.zeros((n_b, d_b), dtype=np.float32),
        reads=reads_b, vocab=V_in, out=V_out, readout="last", pos_embed=False,
    )
    x_big = torch.randint(0, V_in, (32, n_b), generator=torch.Generator().manual_seed(41))
    ref_big = asm.interpret(lst_big, x_big, dtype=torch.float32).logits
    devs = ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]
    for dev in devs:
        res_big = simp.simplify(lst_big, x_big, max_kl=0.05, max_rounds=1, device=dev, dtype=torch.float32)
        assert res_big.report["kl"] <= 0.05
        new_big = asm.interpret(res_big.listing, x_big, dtype=torch.float32).logits
        ref_kl, _ = simp.kl_divergence(ref_big, new_big)
        ref_mae = float((new_big - ref_big).abs().mean().item())
        assert abs(res_big.report["kl"] - ref_kl) < 1e-4
        assert abs(res_big.report["logit_mae"] - ref_mae) < 1e-4

    # 2. Bug 2 & Bug 4: slim_cache=True in ensure_run + 0-KL canonicalize_gauge with bGDN Q ballast
    d, H, D, V, n, K = 4, 1, 4, 4, 5, 4
    embed = np.zeros((V, d), dtype=np.float32)
    embed[:, 0] = 3.0
    embed[0, 1] = 2.0; embed[0, 2] = 0.0
    embed[1, 1] = -2.0; embed[1, 2] = 3.0
    embed[2, 1] = 1.5; embed[2, 2] = -2.5
    embed[3, 1] = -1.5; embed[3, 2] = 2.5
    ly_g = _bgdn_layer(H, D, 2, d, K)
    ly_g.dt_bias[0] = -1.0
    ly_g.q[0, 0] = [0.05, 0.05, 0.0, 0.0]; ly_g.q_conv[0, 0, -1] = 0.05
    ly_g.q[0, 1] = [0.0, 0.0, 10.0, 0.0]; ly_g.q_conv[0, 1, -1] = 20.0  # strong Q L2-norm ballast!
    ly_g.B[0, 0] = [1.0, 0.0, 0.0, 0.0]
    ly_g.B[0, 1] = [0.0, 0.0, 0.0, 0.0]                                # zero B row for ballast Q!
    ly_g.k[0, 0] = [1.0, 1.0, 0.0, 0.0]; ly_g.k_conv[0, 0, -1] = 3.0
    ly_g.ov[0, 0, 0, 0] = 6.0; ly_g.ov[0, 0, 1] = [0.0, 1.0, 0.0, 0.0]; ly_g.v_conv[0, 0, -1] = 0.1; ly_g.ov[0, 0, 2, 3] = 8.0
    ly_g.ov[0, 1, 0, 0] = 6.0; ly_g.ov[0, 1, 1] = [0.0, 0.0, 1.0, 0.0]; ly_g.v_conv[0, 1, -1] = 0.1; ly_g.ov[0, 1, 2, 1] = 6.0
    reads = np.zeros((V, d), dtype=np.float32)
    reads[0, 3] = 4.0; reads[1, 3] = -4.0; reads[2, 1] = 4.0; reads[3, 2] = 4.0
    lst_g = asm.Listing(
        arch="bgdn", n=n, readout="all", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed, pos=None, layers=[ly_g], reads=reads, conv_size=K,
    )
    x_g = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(42))

    # Bug 2: _FastEval.ensure_run produces slim_cache=True Run (no q/k/q_routed/out_raw)
    ev_g = simp._FastEval(
        lst_g, x_g, max_kl=0.05, max_tail_kl=0.5, min_score=None, scalar=False,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    run_slim = ev_g.ensure_run(lst_g)
    assert "q" not in run_slim.layers[0]
    assert "k" not in run_slim.layers[0]
    assert "q_routed" not in run_slim.layers[0]
    assert "out_raw" not in run_slim.layers[0]
    assert "out_raw_e2" in run_slim.layers[0]

    # Bug 4: canonicalize_gauge is strictly 0-KL (< 1e-10) on bGDN with Q ballast
    lg_g0 = asm.interpret(lst_g, x_g).logits
    # Confirm ballast Q actually affects output if naively dropped
    lst_no_bal = lst_g.copy()
    lst_no_bal.layers[0].q[0, 1] = 0.0
    lst_no_bal.layers[0].q_conv[0, 1] = 0.0
    assert simp.kl_divergence(lg_g0, asm.interpret(lst_no_bal, x_g).logits)[0] > 1e-3
    canon_g = simp.canonicalize_gauge(lst_g)
    assert simp.kl_divergence(lg_g0, asm.interpret(canon_g, x_g).logits)[0] < 1e-10

    # 3. Track 2 #3: simplify(lst_out1, x) with default scalar=False auto-detects scalar=True
    cfg_s = ModelConfig(task="median", seq_len=5, arch="btga", d_model=6, n_layers=1, n_heads=1, mlp_dim=4)
    model_s = build_model(cfg_s, seed=7).eval()
    lst_s = asm.disassemble(model_s, np.eye(cfg_s.d_model))
    x_s = _batch(cfg_s, 128, seed=7)
    res_s = simp.simplify(lst_s, x_s, max_rounds=1)  # default scalar=False!
    assert res_s.report["metric"] == "1 - RMSE/sd"
    assert res_s.report["kl"] is None
    assert res_s.report["score"] >= 0.98
    assert simp.listing_stats(res_s.listing)["units"] > 0

    # 4. Track 2 #1: bGDN closed-OV fallback zeros gate + write while keeping output_norm ballast v/v_conv
    ly_c = _bgdn_layer(1, D, 0, d, K)
    ly_c.dt_bias[0] = -1.0
    ly_c.q[0, 0, 0] = 2.0; ly_c.q_conv[0, 0, -1] = 3.0
    ly_c.k[0, 0, 0] = 2.0; ly_c.k_conv[0, 0, -1] = 3.0
    # OV 0: active signal unit
    ly_c.ov[0, 0, 0, 0] = 6.0
    ly_c.ov[0, 0, 1] = [0.0, 2.0, 0.0, 0.0]; ly_c.v_conv[0, 0, -1] = 2.0
    ly_c.ov[0, 0, 2, 3] = 8.0
    # OV 1: always-closed gate (sigmoid < 0.001) + useless write, but strong varying v/v_conv ballast!
    ly_c.ov[0, 1, 0, 0] = -10.0
    ly_c.ov[0, 1, 1] = [0.0, 0.0, 6.0, 0.0]; ly_c.v_conv[0, 1, -1] = 4.0
    ly_c.ov[0, 1, 2, 3] = 5.0
    reads_c = np.zeros((V, d), dtype=np.float32)
    reads_c[0, 3] = 5.0; reads_c[1, 3] = -5.0; reads_c[2, 3] = 1.0; reads_c[3, 1] = 4.0
    lst_closed = asm.Listing(
        arch="bgdn", n=n, readout="all", causal=True, pos_embed=False,
        heads=1, head_dim=D, mlp_dim=0, d=d, vocab=V, out=V,
        embed=embed, pos=None, layers=[ly_c], reads=reads_c, conv_size=K,
    )
    lg_c0 = asm.interpret(lst_closed, x_g).logits
    # Confirm naive full drop (even with RMSNorm compensation) fails tight KL because v1 is input-dependent ballast
    run_c0 = asm.interpret(lst_closed, x_g)
    cand_full_drop = simp._prune_bgdn_ov_layer(lst_closed, run_c0, 0, {(0, 0)}, compensate=True)
    assert simp.kl_divergence(lg_c0, asm.interpret(cand_full_drop, x_g).logits)[0] > 0.02
    ok_tight = lambda c: simp.kl_divergence(lg_c0, asm.interpret(c, x_g).logits)[0] <= 0.01
    snapped_c = simp._stage_snap_units(lst_closed, x_g, ok_tight)
    assert ok_tight(snapped_c)
    assert not snapped_c.layers[0].ov[0, 1, 0].any()   # closed gate zeroed!
    assert not snapped_c.layers[0].ov[0, 1, 2].any()   # dead write zeroed!
    assert snapped_c.layers[0].ov[0, 1, 1].any()       # ballast v preserved!
    assert snapped_c.layers[0].v_conv[0, 1].any()      # ballast v_conv preserved!


def test_simplify_round4_adversarial_regressions():
    """Regression suite for Round 4 fixes:
    - Track 1 Bug 1: 2-layer bGDN with live Q1 L2-norm ballast (`B[0,1]=0`) + tiny unqueried K1
      (`B[0,:,1]=0`) preserves ballast and keeps `abs(true_kl - reported_kl) < 1e-4` & `true_kl <= max_kl`,
    - Track 4 Bonus Bug: bGDN head-merge Case 2b (`c_ly.B[h1][np.ix_(q1, k1)]`) executes without ValueError,
    - Track 2 Gap 1b & Gap 2: sole-wire `B_h` ballast protection + bGDN RelP-weighted conv tap pruning & skip-over,
    - Track 3 M2 & W1: streaming `_streaming_sparsify_forward` matches exact thresholded `interpret` logits,
      and `_simplify_routers` with `with_router` simplifies multi-block routers and caches failures.
    """
    # 1. Track 1 Bug 1: 2-layer bGDN with live Q1 L2-norm ballast + tiny unqueried K1
    d, H, D, V, n, K = 4, 1, 4, 4, 5, 4
    embed = np.zeros((V, d), dtype=np.float32)
    embed[:, 0] = 3.0
    embed[0, 1] = 2.0; embed[0, 2] = 0.0
    embed[1, 1] = -2.0; embed[1, 2] = 3.0
    embed[2, 1] = 1.5; embed[2, 2] = -2.5
    embed[3, 1] = -1.5; embed[3, 2] = 2.5

    ly0 = _bgdn_layer(H, D, 0, d, K)
    ly0.dt_bias[0] = -1.0
    ly0.q[0, 0] = [0.05, 0.05, 0.0, 0.0]; ly0.q_conv[0, 0, -1] = 0.05
    ly0.q[0, 1] = [0.0, 0.0, 10.0, 0.0]; ly0.q_conv[0, 1, -1] = 20.0   # strong live Q1 L2-norm ballast!
    ly0.B[0, 0] = [1.0, 0.0, 0.0, 0.0]
    ly0.B[0, 1] = [0.0, 0.0, 0.0, 0.0]                                 # zero B row for ballast Q1
    ly0.k[0, 0] = [1.0, 1.0, 0.0, 0.0]; ly0.k_conv[0, 0, -1] = 3.0
    ly0.k[0, 1] = [0.02, 0.0, 0.0, 0.0]; ly0.k_conv[0, 1, -1] = 0.02   # tiny unqueried K1 (B[:, 1] == 0)
    ly0.ov[0, 0, 0, 0] = 6.0; ly0.ov[0, 0, 1] = [0.0, 1.0, 0.0, 0.0]; ly0.v_conv[0, 0, -1] = 0.1; ly0.ov[0, 0, 2, 3] = 8.0
    ly0.ov[0, 1, 0, 0] = 6.0; ly0.ov[0, 1, 1] = [0.0, 0.0, 1.0, 0.0]; ly0.v_conv[0, 1, -1] = 0.1; ly0.ov[0, 1, 2, 1] = 6.0

    ly1 = _bgdn_layer(H, D, 0, d, K)
    ly1.dt_bias[0] = -2.0
    ly1.q[0, 0] = [1.0, 0.0, 0.0, 1.0]; ly1.q_conv[0, 0, -1] = 2.0
    ly1.k[0, 0] = [1.0, 1.0, 0.0, 0.0]; ly1.k_conv[0, 0, -1] = 2.0
    ly1.B[0, 0] = [1.0, 0.0, 0.0, 0.0]
    ly1.ov[0, 0, 0, 0] = 6.0; ly1.ov[0, 0, 1] = [0.0, 0.0, 0.0, 1.0]; ly1.v_conv[0, 0, -1] = 2.0; ly1.ov[0, 0, 2, 3] = 3.0

    reads = np.zeros((V, d), dtype=np.float32)
    reads[0, 3] = 4.0; reads[1, 3] = -4.0; reads[2, 1] = 4.0; reads[3, 2] = 4.0
    lst_b1 = asm.Listing(
        arch="bgdn", n=n, readout="all", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=0, d=d, vocab=V, out=V,
        embed=embed, pos=None, layers=[ly0, ly1], reads=reads, conv_size=K,
    )
    x_b1 = torch.randint(0, V, (64, n), generator=torch.Generator().manual_seed(51))
    ref_b1 = asm.interpret(lst_b1, x_b1, dtype=torch.float32).logits
    # Confirm dropping Q1 ballast breaks fidelity while dropping K1 alone is tiny
    c_nob = lst_b1.copy()
    c_nob.layers[0].q[0, 1] = 0.0; c_nob.layers[0].q_conv[0, 1] = 0.0
    assert simp.kl_divergence(ref_b1, asm.interpret(c_nob, x_b1, dtype=torch.float32).logits)[0] > 0.02

    ev_b1 = simp._FastEval(
        lst_b1, x_b1, max_kl=0.05, max_tail_kl=0.5, min_score=None, scalar=False,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    pruned_b1 = simp._prune_bgdn_controls_and_convs(lst_b1, x_b1, ev_b1.bind(0.8))
    true_kl_p1, _ = simp.kl_divergence(ref_b1, asm.interpret(pruned_b1, x_b1, dtype=torch.float32).logits)
    assert not pruned_b1.layers[0].k[0, 1].any()   # tiny unqueried K1 pruned!
    assert pruned_b1.layers[0].q[0, 1].any()       # live Q1 ballast preserved!
    assert true_kl_p1 <= 0.05
    assert abs(true_kl_p1 - ev_b1.current_metrics(pruned_b1)[1]) < 1e-4

    res_b1 = simp.simplify(lst_b1, x_b1, max_kl=0.05, max_rounds=1, device="cpu", dtype=torch.float32)
    true_kl_b1, _ = simp.kl_divergence(ref_b1, asm.interpret(res_b1.listing, x_b1, dtype=torch.float32).logits)
    assert true_kl_b1 <= 0.05
    assert abs(true_kl_b1 - res_b1.report["kl"]) < 1e-4

    # 2. Track 4 Bonus Bug: bGDN head-merge Case 2b packing via c_ly.B[h1][np.ix_(q1, k1)]
    embed_m = np.zeros((V, d), dtype=np.float32)
    embed_m[:, 0] = 3.0
    embed_m[0, 1] = 2.0; embed_m[0, 2] = 2.0
    embed_m[1, 1] = 2.0; embed_m[1, 2] = -2.0
    embed_m[2, 1] = -2.0; embed_m[2, 2] = 2.0
    embed_m[3, 1] = -2.0; embed_m[3, 2] = -2.0
    ly_m = _bgdn_layer(2, D, 0, d, K)
    ly_m.dt_bias[:] = -25.0  # identical alpha=1, beta≈0.005 so heads pass da/db filter
    ly_m.b_read[:, 0] = -4.0
    # 2x2 Q/K per head with distinct energies & swapped V -> Subcase 2a fails (>0.50), Subcase 2b hits
    # c_ly.B[h1][np.ix_(q1, k1)] with b1_s != 1.0 without ValueError and merges cleanly!
    ly_m.q[0, 0] = [0.0, 2.0, 0.0, 0.0]; ly_m.q_conv[0, 0, -1] = 2.0
    ly_m.q[0, 1] = [0.0, -2.0, 0.0, 0.0]; ly_m.q_conv[0, 1, -1] = 2.0
    ly_m.k[0, 0] = [0.0, 2.0, 0.0, 0.0]; ly_m.k_conv[0, 0, -1] = 2.0
    ly_m.k[0, 1] = [0.0, -2.0, 0.0, 0.0]; ly_m.k_conv[0, 1, -1] = 2.0
    ly_m.ov[0, 0, 0, 0] = 6.0; ly_m.ov[0, 0, 1] = [0.0, 0.0, 2.0, 0.0]; ly_m.v_conv[0, 0, -1] = 2.0; ly_m.ov[0, 0, 2, 3] = 4.0

    ly_m.q[1, 0] = [0.0, 0.0, 3.0, 0.0]; ly_m.q_conv[1, 0, -1] = 3.0
    ly_m.q[1, 1] = [0.0, 0.0, -3.0, 0.0]; ly_m.q_conv[1, 1, -1] = 3.0
    ly_m.k[1, 0] = [0.0, 0.0, 3.0, 0.0]; ly_m.k_conv[1, 0, -1] = 3.0
    ly_m.k[1, 1] = [0.0, 0.0, -3.0, 0.0]; ly_m.k_conv[1, 1, -1] = 3.0
    ly_m.ov[1, 0, 0, 0] = 6.0; ly_m.ov[1, 0, 1] = [0.0, 2.0, 0.0, 0.0]; ly_m.v_conv[1, 0, -1] = 2.0; ly_m.ov[1, 0, 2, 1] = 3.0

    lst_m = asm.Listing(
        arch="bgdn", n=n, readout="all", causal=True, pos_embed=False,
        heads=2, head_dim=D, mlp_dim=0, d=d, vocab=V, out=V,
        embed=embed_m, pos=None, layers=[ly_m], reads=reads, conv_size=K,
    )
    ref_m = asm.interpret(lst_m, x_b1, dtype=torch.float32).logits
    saw_2b = [False]

    def ok_m(c: asm.Listing) -> bool:
        if int(c.layers[0].q[0].any(axis=-1).sum()) == 4:
            saw_2b[0] = True
        return simp.kl_divergence(ref_m, asm.interpret(c, x_b1, dtype=torch.float32).logits)[0] <= 0.40

    merged_m = simp._stage_merge_heads(lst_m, x_b1, ok_m)
    assert saw_2b[0]
    assert ok_m(merged_m)
    assert sum(1 for h in range(2) if merged_m.layers[0].ov[h, :, 2].any()) == 1

    # 3a. Track 2 Gap 1b: sole-wire B_h ballast protection + skip-over
    ly_w = _btga_layer(1, D, 0, d)
    ly_w.q[0, 0] = [0.0, 3.0, 0.0, 0.0]
    ly_w.q[0, 1] = [0.0, 0.0, 8.0, 0.0]  # strong Q1 ballast channel!
    ly_w.k[0, 0] = [0.0, 3.0, 0.0, 0.0]
    ly_w.k[0, 1] = [0.0, 0.0, 2.0, 0.0]
    ly_w.k[0, 2] = [1.0, 0.0, 0.0, 0.0]
    ly_w.B[0] = 0.0
    ly_w.B[0, 0, 0] = 2.0
    ly_w.B[0, 0, 1] = 0.01  # redundant multi-wire entry on Q0
    ly_w.B[0, 0, 2] = 0.01  # redundant multi-wire entry on Q0
    ly_w.B[0, 1, 1] = 1e-4  # sole wire keeping Q1 ballast alive!
    ly_w.ov[0, 0, 0, 0] = 6.0; ly_w.ov[0, 0, 1] = [0.0, 2.0, 0.0, 0.0]; ly_w.ov[0, 0, 2, 3] = 6.0
    lst_w = _btga_listing(
        n=n, d=d, H=1, D=D, M=0, layers=[ly_w],
        embed=embed, pos=np.zeros((n, d), dtype=np.float32), reads=reads,
        vocab=V, out=V, readout="all", pos_embed=False,
    )
    ev_w = simp._FastEval(
        lst_w, x_b1, max_kl=0.01, max_tail_kl=0.1, min_score=None, scalar=False,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    # Give (1, 1) the lowest raw B score, but high q_sc[1] so sole-wire weighting lifts it above redundant wires!
    fake_scores_w = {
        "q": np.array([[[10.0, 5.0, 0.0, 0.0]]], dtype=np.float64),
        "k": np.array([[[10.0, 5.0, 5.0, 0.0]]], dtype=np.float64),
        "B": np.array([[[[10.0, 0.01, 0.02, 0.0], [0.0, 1e-6, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]], dtype=np.float64),
        "ov": np.array([[[10.0, 0.0, 0.0, 0.0]]], dtype=np.float64),
        "mlp": np.zeros((1, 0), dtype=np.float64),
    }
    dropped_w = simp._stage_unit_drop(lst_w, x_b1, fake_scores_w, ev_w.bind(0.8), probe_last=True)
    # Both redundant wires (0, 1) and (0, 2) dropped cleanly!
    assert dropped_w.layers[0].B[0, 0, 1] == 0.0
    assert dropped_w.layers[0].B[0, 0, 2] == 0.0
    assert ev_w.current_metrics(dropped_w)[1] <= 0.01

    # 3b. Track 2 Gap 2: bGDN RelP-weighted conv tap pruning + skip-over
    ly_t = _bgdn_layer(2, D, 0, d, K)
    ly_t.dt_bias[:] = -1.0
    # Head 0: strongly load-bearing with a smaller relative older tap (dropping it fails tight KL!)
    ly_t.q[0, 0] = [1.0, 1.0, 0.0, 0.0]; ly_t.q_conv[0, 0, -1] = 2.0
    ly_t.k[0, 0] = [1.0, 1.0, 0.0, 0.0]; ly_t.k_conv[0, 0, -1] = 2.0
    ly_t.ov[0, 0, 0, 0] = 6.0; ly_t.ov[0, 0, 1] = [0.0, 2.0, 0.0, 0.0]; ly_t.v_conv[0, 0] = [0.0, 0.0, -1.5, 2.0]; ly_t.ov[0, 0, 2, 3] = 8.0
    # Head 1: negligible write with a LARGER relative older tap (dropping it passes tight KL!)
    ly_t.q[1, 0] = [1.0, 1.0, 0.0, 0.0]; ly_t.q_conv[1, 0, -1] = 2.0
    ly_t.k[1, 0] = [1.0, 1.0, 0.0, 0.0]; ly_t.k_conv[1, 0, -1] = 2.0
    ly_t.ov[1, 0, 0, 0] = 6.0; ly_t.ov[1, 0, 1] = [0.0, 0.0, 1.0, 0.0]; ly_t.v_conv[1, 0] = [0.0, 0.0, 1.8, 2.0]; ly_t.ov[1, 0, 2, 1] = 0.005
    lst_t = asm.Listing(
        arch="bgdn", n=n, readout="all", causal=True, pos_embed=False,
        heads=2, head_dim=D, mlp_dim=0, d=d, vocab=V, out=V,
        embed=embed, pos=None, layers=[ly_t], reads=reads, conv_size=K,
    )
    ev_t = simp._FastEval(
        lst_t, x_b1, max_kl=1e-3, max_tail_kl=1e-2, min_score=None, scalar=False,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    scores_t = {
        "q": np.array([[[5.0, 0.0, 0.0, 0.0], [1e-4, 0.0, 0.0, 0.0]]], dtype=np.float64),
        "k": np.array([[[5.0, 0.0, 0.0, 0.0], [1e-4, 0.0, 0.0, 0.0]]], dtype=np.float64),
        "ov": np.array([[[10.0, 0.0, 0.0, 0.0], [1e-4, 0.0, 0.0, 0.0]]], dtype=np.float64),
    }
    pruned_t = simp._prune_bgdn_controls_and_convs(lst_t, x_b1, ev_t.bind(0.8), scores=scores_t)
    assert pruned_t.layers[0].v_conv[1, 0, 2] == 0.0  # low-RelP head 1 non-dominant tap pruned!
    assert pruned_t.layers[0].v_conv[0, 0, 2] != 0.0  # load-bearing head 0 tap preserved!
    assert ev_t.current_metrics(pruned_t)[1] <= 1e-3

    # 4a. Track 3 M2: streaming `_streaming_sparsify_forward` bit-exact parity with `interpret(_thresh_listing)`
    rng = np.random.default_rng(52)
    ly_h0 = _bgdn_layer(2, D, 2, d, K)
    ly_h0.q[:] = rng.normal(scale=0.5, size=(2, D, d)).astype(np.float32)
    ly_h0.k[:] = rng.normal(scale=0.5, size=(2, D, d)).astype(np.float32)
    ly_h0.B[:] = np.eye(D, dtype=np.float32) + rng.normal(scale=0.1, size=(2, D, D)).astype(np.float32)
    ly_h0.ov[:] = rng.normal(scale=0.4, size=(2, D, 3, d)).astype(np.float32)
    ly_h0.mlp[:] = rng.normal(scale=0.4, size=(2, 3, d)).astype(np.float32)
    ly_h0.q_conv[:] = rng.normal(scale=0.5, size=(2, D, K)).astype(np.float32)
    ly_h0.k_conv[:] = rng.normal(scale=0.5, size=(2, D, K)).astype(np.float32)
    ly_h0.v_conv[:] = rng.normal(scale=0.5, size=(2, D, K)).astype(np.float32)
    ly_h0.a_read[:] = rng.normal(scale=0.3, size=(2, d)).astype(np.float32)
    ly_h0.b_read[:] = rng.normal(scale=0.3, size=(2, d)).astype(np.float32)
    ly_h0.attn_router = (rng.normal(scale=0.2, size=d).astype(np.float32), np.array([0.2], dtype=np.float32))
    ly_h0.mlp_router = (rng.normal(scale=0.2, size=d).astype(np.float32), np.array([-0.1, 0.1], dtype=np.float32))

    ly_h1 = _btga_layer(2, D, 2, d)
    ly_h1.q[:] = rng.normal(scale=0.5, size=(2, D, d)).astype(np.float32)
    ly_h1.k[:] = rng.normal(scale=0.5, size=(2, D, d)).astype(np.float32)
    ly_h1.B[:] = np.eye(D, dtype=np.float32) + rng.normal(scale=0.1, size=(2, D, D)).astype(np.float32)
    ly_h1.ov[:] = rng.normal(scale=0.4, size=(2, D, 3, d)).astype(np.float32)
    ly_h1.mlp[:] = rng.normal(scale=0.4, size=(2, 3, d)).astype(np.float32)
    ly_h1.attn_router = (rng.normal(scale=0.2, size=d).astype(np.float32), np.array([-0.3, 0.3], dtype=np.float32))
    ly_h1.mlp_router = (rng.normal(scale=0.2, size=d).astype(np.float32), np.array([-0.2, 0.0, 0.2], dtype=np.float32))

    pos_h = rng.normal(scale=0.3, size=(n, d)).astype(np.float32)
    vb_h = rng.normal(scale=0.2, size=d).astype(np.float32)
    for ro_mode in ("all", "last"):
        lst_hyb = asm.Listing(
            arch="hybrid", n=n, readout=ro_mode, causal=True, pos_embed=True,
            heads=2, head_dim=D, mlp_dim=2, d=d, vocab=V, out=V,
            embed=embed.copy(), pos=pos_h.copy(), val_bias=vb_h.copy(),
            layers=[ly_h0, ly_h1], reads=reads.copy(), conv_size=K, routing_block_size=1,
            readout_router=(rng.normal(scale=0.2, size=d).astype(np.float32), np.array([-0.1, 0.2, -0.1], dtype=np.float32)),
        )
        prep_h = asm.prepare_listing(lst_hyb, device="cpu", dtype=torch.float32, logits_only=True)
        norms_h = simp._prepare_sparsify_norms(lst_hyb, prep_h)
        tol_test = 0.12
        lg_stream, _ = simp._streaming_sparsify_forward(lst_hyb, x_b1, prep_h, tol_test, norms_h, return_hidden=False)
        lg_exact = asm.interpret(simp._thresh_listing(lst_hyb, tol_test), x_b1, dtype=torch.float32).logits
        assert torch.allclose(lg_stream, lg_exact, atol=1e-5, rtol=1e-5)
        hid_stream, reads_stream = simp._streaming_sparsify_forward(lst_hyb, x_b1, prep_h, tol_test, norms_h, return_hidden=True)
        assert reads_stream is not None
        lg_from_hid = hid_stream @ reads_stream.T
        if ro_mode == "last":
            lg_from_hid = lg_from_hid[:, -1]
        assert torch.allclose(lg_from_hid, lg_exact, atol=1e-5, rtol=1e-5)

    # 4b. Track 3 W1: `_simplify_routers` using `PreparedListing.with_router` + failure caching
    ly_r0 = _btga_layer(1, D, 2, d)
    ly_r0.ov[0, 0, 0, 0] = 6.0; ly_r0.ov[0, 0, 1, 1] = 2.0; ly_r0.ov[0, 0, 2, 3] = 4.0
    ly_r0.mlp[0, 0, 0] = 4.0; ly_r0.mlp[0, 1, 2] = 2.0; ly_r0.mlp[0, 2, 3] = 2.0
    ly_r0.attn_router = (np.full(d, 0.002, dtype=np.float32), np.array([0.0], dtype=np.float32))
    ly_r0.mlp_router = (np.full(d, 0.002, dtype=np.float32), np.array([-0.002, 0.002], dtype=np.float32))

    ly_r1 = _btga_layer(1, D, 2, d)
    ly_r1.ov[0, 0, 0, 0] = 6.0; ly_r1.ov[0, 0, 1, 3] = 2.0; ly_r1.ov[0, 0, 2, 3] = 3.0
    ly_r1.mlp[0, 0, 0] = 4.0; ly_r1.mlp[0, 1, 1] = 2.0; ly_r1.mlp[0, 2, 1] = 2.0
    # Hard single-bank router (bank 1 strongly dominant -> snaps to hard pick with q=0!)
    ly_r1.attn_router = (np.array([0.01, 0.0, 0.0, 0.0], dtype=np.float32), np.array([-8.0, 8.0], dtype=np.float32))
    # Load-bearing input-dependent router (strong q on varying slot 1/2 -> cannot drop!)
    ly_r1.mlp_router = (np.array([0.0, 6.0, -6.0, 0.0], dtype=np.float32), np.array([0.0, 0.0, 0.0], dtype=np.float32))

    lst_r = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=D, mlp_dim=2, d=d, vocab=V, out=V,
        embed=embed.copy(), pos=None, layers=[ly_r0, ly_r1], reads=reads.copy(),
        routing_block_size=1,
        readout_router=(np.full(d, 0.002, dtype=np.float32), np.array([0.001, -0.001, 0.0], dtype=np.float32)),
    )
    ev_r = simp._FastEval(
        lst_r, x_b1, max_kl=0.05, max_tail_kl=0.5, min_score=None, scalar=False,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    assert hasattr(ev_r.ensure_prep(lst_r, logits_only=True), "with_router")
    failed_cache_r: dict = {}
    out_r = simp._simplify_routers(lst_r, x_b1, ev_r.bind(0.8), failed_cache=failed_cache_r)
    assert ev_r.current_metrics(out_r)[1] <= 0.05
    # Near-uniform routers simplified to exact (0, 0), and hard router dropped q -> 0!
    assert not out_r.layers[0].mlp_router[0].any() and not out_r.layers[0].mlp_router[1].any()
    assert not out_r.readout_router[0].any() and not out_r.readout_router[1].any()
    assert not out_r.layers[1].attn_router[0].any()
    # Second call with same failed_cache skips unchanged failed routers cleanly
    out_r2 = simp._simplify_routers(out_r, x_b1, ev_r.bind(0.8), failed_cache=failed_cache_r)
    assert out_r2 is out_r


def test_simplify_round5_adversarial_regressions(monkeypatch):
    """Regression suite for Round 5 fixes:
    - Track 1 Bug 1: `_stage_reframe_slots` dropping dead slots on `V=4096` resets/resyncs
      `ev._ref_W_U` and `ev.ref_expected_w` (exact KL parity on subsequent checks, no stale columns),
    - Track 1 Latent Router Contract: `ev.set_current` pops stale post-router `cur_run.resid[site]`
      on routed sites while preserving pre-router `cur_run.br_state[site]` for suffix resumption,
    - Track 3 Spike #1: all-live `_stage_unit_drop` calls `prepare_listing` `<= 1` time and leaves
      caller's `lst` untouched,
    - Track 3 Spike #2: `ev._io_ref` holds zero layers (`len(_io_ref[0].layers) == 0`, `_io_ref[1].layers == []`)
      and `ev.release_prep(drop_io=True)` clears `cur_prep`, `_last_ok`, and `_io_ref`,
    - Track 2 Gap 2b: 1-channel Q/K head with load-bearing min-lag tap + 1-OV-channel invariant
      `v_conv` taps drops all invariant `v_conv` taps cleanly without poisoning probe-1 (both FastEval & CPU),
    - Track 3 Spike #5: `_compact_units` returns already-compact listings without copying.
    """
    # 1. Track 1 Bug 1: _stage_reframe_slots dropping dead slots on V=4096 (chunked-KL path)
    V_big, d_b, H_b, D_b, n_b = 4096, 4, 1, 2, 4
    rng = np.random.default_rng(105)
    embed_big = np.zeros((V_big, d_b), dtype=np.float32)
    embed_big[:, 0] = 2.0
    embed_big[:, 1] = rng.normal(scale=1.5, size=V_big).astype(np.float32)
    embed_big[:, 2] = rng.normal(scale=1.5, size=V_big).astype(np.float32)
    embed_big[:, 3] = 1e-4 * rng.normal(size=V_big).astype(np.float32)  # dead/negligible slot 3

    ly_big = _btga_layer(H_b, D_b, 0, d_b)
    ly_big.q[0, 0] = [0.0, 2.0, 0.0, 0.0]
    ly_big.k[0, 0] = [0.0, 0.0, 2.0, 0.0]
    ly_big.ov[0, 0, 0, 0] = 6.0
    ly_big.ov[0, 0, 1] = [0.0, 1.5, -1.0, 0.0]
    ly_big.ov[0, 0, 2] = [0.0, 0.0, 2.5, 1e-4]

    reads_big = np.zeros((V_big, d_b), dtype=np.float32)
    reads_big[:, 1] = rng.normal(scale=0.8, size=V_big).astype(np.float32)
    reads_big[:, 2] = rng.normal(scale=0.8, size=V_big).astype(np.float32)
    reads_big[:, 3] = 1e-3 * rng.normal(size=V_big).astype(np.float32)

    lst_big = _btga_listing(
        n=n_b, d=d_b, H=H_b, D=D_b, M=0, layers=[ly_big],
        embed=embed_big, pos=np.zeros((n_b, d_b), dtype=np.float32), reads=reads_big,
        vocab=V_big, out=V_big, readout="last", pos_embed=False,
    )
    x_big = torch.randint(0, V_big, (16, n_b), generator=torch.Generator().manual_seed(105))
    ref_big = asm.interpret(lst_big, x_big, dtype=torch.float32).logits

    ev_big = simp._FastEval(
        lst_big, x_big, max_kl=0.05, max_tail_kl=0.5, min_score=None, scalar=False,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    assert ev_big._chunked_kl is True
    # Spike #2 invariant right after init
    assert ev_big._io_ref is not None
    assert len(ev_big._io_ref[0].layers) == 0 and ev_big._io_ref[1].layers == []

    reframed_big = simp._stage_reframe_slots(
        lst_big, x_big, ev_big.bind(0.95), force_reframe=True,
    )
    assert simp.listing_stats(reframed_big)["slots"] < d_b
    # Bug 1: dead-slot zeroing cleared stale un-zeroed readout caches!
    assert ev_big._ref_reads_arr is None
    assert ev_big._ref_W_U is None
    assert ev_big.ref_expected_w is None

    # Exact KL parity on current_metrics and subsequent check (even with _io_ref cleared)
    _, mkl_ev, tkl_ev = ev_big.current_metrics(reframed_big)
    lg_rf = asm.interpret(reframed_big, x_big, dtype=torch.float32).logits
    mkl_exact, tkl_exact = simp.kl_divergence(ref_big, lg_rf)
    assert abs(mkl_ev - mkl_exact) < 1e-4
    assert abs(tkl_ev - tkl_exact) < 1e-4
    assert ev_big._ref_reads_arr is reframed_big.reads
    assert ev_big._ref_W_U is ev_big.cur_prep.reads
    assert ev_big._io_ref is not None and len(ev_big._io_ref[0].layers) == 0 and ev_big._io_ref[1].layers == []

    # Subsequent perturbed check after release_prep(drop_io=True) keeps exact KL parity and doesn't crash
    ev_big.release_prep(drop_io=True)
    assert ev_big.cur_prep is None and ev_big._last_ok is None and ev_big._io_ref is None
    cand_pert = reframed_big.copy(layers=(), copy_io=True)
    cand_pert.reads = cand_pert.reads * np.float32(0.98)
    ok_pert = ev_big.check(cand_pert, frac=1.0)
    assert ok_pert
    lg_pert = asm.interpret(cand_pert, x_big, dtype=torch.float32).logits
    mkl_pert_exact, _ = simp.kl_divergence(ref_big, lg_pert)
    assert abs(ev_big._last_metrics[1] - mkl_pert_exact) < 1e-4

    # 2. Track 1 Latent Router Contract: set_current pops stale post-router resid while keeping br_state
    d, H, D, V, n, K = 4, 1, 4, 4, 5, 4
    embed = np.zeros((V, d), dtype=np.float32)
    embed[:, 0] = 3.0
    embed[0, 1] = 2.0; embed[0, 2] = 0.5
    embed[1, 1] = -2.0; embed[1, 2] = 2.5
    embed[2, 1] = 1.5; embed[2, 2] = -2.5
    embed[3, 1] = -1.5; embed[3, 2] = -1.5
    reads = np.zeros((V, d), dtype=np.float32)
    reads[0, 3] = 4.0; reads[1, 3] = -4.0; reads[2, 1] = 4.0; reads[3, 2] = 4.0
    x_s = torch.randint(0, V, (32, n), generator=torch.Generator().manual_seed(106))

    ly_br0 = _btga_layer(1, 2, 0, d)
    ly_br0.ov[0, 0, 0, 0] = 6.0; ly_br0.ov[0, 0, 1, 1] = 2.0; ly_br0.ov[0, 0, 2, 3] = 3.0
    ly_br1 = _btga_layer(1, 2, 0, d)
    ly_br1.ov[0, 0, 0, 0] = 6.0; ly_br1.ov[0, 0, 1, 3] = 2.0; ly_br1.ov[0, 0, 2, 2] = 2.0
    ly_br1.attn_router = (np.array([0.0, 0.2, 0.0, 0.0], dtype=np.float32), np.array([-0.1, 0.1], dtype=np.float32))
    lst_br = asm.Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=False,
        heads=1, head_dim=2, mlp_dim=0, d=d, vocab=V, out=V,
        embed=embed.copy(), pos=None, layers=[ly_br0, ly_br1], reads=reads.copy(),
        routing_block_size=1,
    )
    ev_br = simp._FastEval(
        lst_br, x_s, max_kl=0.5, max_tail_kl=5.0, min_score=None, scalar=False,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    run_br0 = ev_br.ensure_run(lst_br)
    assert "L1 attn" in run_br0.resid and "L1 attn" in run_br0.br_state
    cand_br = lst_br.copy(layers={1}, copy_io=False)
    new_rt = (np.zeros(d, dtype=np.float32), np.zeros(2, dtype=np.float32))
    cand_br.layers[1].attn_router = new_rt
    assert ev_br.check_routers(cand_br, [(1, "attn", new_rt)], start_site="L1 attn", frac=1.0)
    ev_br.set_current(cand_br, start_site="L1 attn")
    assert ev_br.cur_run is not None
    assert "L1 attn" not in ev_br.cur_run.resid          # stale post-router resid popped!
    assert "L1 attn" in ev_br.cur_run.br_state           # pre-router bank state preserved!
    assert ev_br.cur_resid_valid_upto == ev_br.order["L1 attn"]
    run_br1 = ev_br.ensure_run(cand_br)
    exact_br1 = asm.interpret(cand_br, x_s, dtype=torch.float32)
    assert torch.allclose(run_br1.resid["L1 attn"], exact_br1.resid["L1 attn"], atol=1e-5)

    # 3. Track 3 Spike #1 & Spike #2: all-live _stage_unit_drop calls prepare_listing <= 1 time & keeps lst untouched
    ly_al0 = _btga_layer(1, 2, 2, d)
    ly_al0.q[0, 0] = [0.0, 3.0, 0.0, 0.0]; ly_al0.q[0, 1] = [0.0, 0.0, 3.0, 0.0]
    ly_al0.k[0, 0] = [0.0, 3.0, 0.0, 0.0]; ly_al0.k[0, 1] = [0.0, 0.0, 3.0, 0.0]
    ly_al0.ov[0, 0, 0, 0] = 6.0; ly_al0.ov[0, 0, 1, 1] = 2.0; ly_al0.ov[0, 0, 2, 3] = 5.0
    ly_al0.ov[0, 1, 0, 0] = 6.0; ly_al0.ov[0, 1, 1, 2] = 2.0; ly_al0.ov[0, 1, 2, 1] = 4.0
    ly_al0.mlp[0, 0] = [2.0, 2.0, 0.0, 0.0]; ly_al0.mlp[0, 1] = [0.0, 0.0, 2.0, 0.0]; ly_al0.mlp[0, 2, 3] = 4.0
    ly_al0.mlp[1, 0] = [2.0, -2.0, 0.0, 0.0]; ly_al0.mlp[1, 1] = [0.0, 2.0, 0.0, 0.0]; ly_al0.mlp[1, 2, 2] = 4.0
    ly_al1 = ly_al0.copy()
    lst_al = _btga_listing(
        n=n, d=d, H=1, D=2, M=2, layers=[ly_al0, ly_al1],
        embed=embed.copy(), pos=np.zeros((n, d), dtype=np.float32), reads=reads.copy(),
        vocab=V, out=V, readout="all", pos_embed=False,
    )
    snap_q0 = lst_al.layers[0].q.copy()
    snap_mlp1 = lst_al.layers[1].mlp.copy()
    ev_al = simp._FastEval(
        lst_al, x_s, max_kl=1e-7, max_tail_kl=1e-6, min_score=None, scalar=False,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    scores_al = simp.relp_attribution(lst_al, x_s, dtype=torch.float32, device="cpu", prepared=ev_al.ensure_prep(lst_al, logits_only=True))
    ev_al.release_prep(drop_io=False)  # force at most 1 re-prepare inside _stage_unit_drop!

    prep_calls = [0]
    orig_prepare = simp.prepare_listing

    def counting_prepare(*args, **kwargs):
        prep_calls[0] += 1
        return orig_prepare(*args, **kwargs)

    monkeypatch.setattr(simp, "prepare_listing", counting_prepare)
    out_al = simp._stage_unit_drop(lst_al, x_s, scores_al, ev_al.bind(0.8))
    monkeypatch.setattr(simp, "prepare_listing", orig_prepare)
    assert prep_calls[0] <= 1
    assert np.array_equal(lst_al.layers[0].q, snap_q0)
    assert np.array_equal(lst_al.layers[1].mlp, snap_mlp1)
    assert ev_al._io_ref is not None and len(ev_al._io_ref[0].layers) == 0 and ev_al._io_ref[1].layers == []
    # Spike #5: already-compact listing returns itself with zero clone
    compact_al = simp._compact_units(out_al)
    assert simp._compact_units(compact_al) is compact_al

    # 4. Track 2 Gap 2b: 1-channel Q/K head with load-bearing min-lag tap + 1-OV-channel invariant v_conv taps
    # Build 6 heads (head 0: load-bearing 1-channel Q/K with min-lag tap at index 3; heads 1..5: 1-OV-channel
    # invariant/negligible v_conv taps -> 15 + 2 = 17 taps >= 16 so probe-1 triggers!).
    H_g, D_g = 6, 4
    ly_g = _bgdn_layer(H_g, D_g, 0, d, K)
    ly_g.dt_bias[:] = -1.0
    # Head 0: 1 live Q channel + 1 live K channel with dominant tap at lag 1 (idx 2) and smaller
    # LOAD-BEARING min-lag tap at lag 0 (idx 3) — dropping tap 3 kills q(t=0) and k(t=0)!
    ly_g.q[0, 0] = [1.0, 0.0, 0.0, 0.0]; ly_g.q_conv[0, 0] = [0.0, 0.0, 2.0, 0.4]
    ly_g.k[0, 0] = [1.0, 0.0, 0.0, 0.0]; ly_g.k_conv[0, 0] = [0.0, 0.0, 2.0, 0.4]
    ly_g.ov[0, 0, 0, 0] = 6.0; ly_g.ov[0, 0, 1] = [0.0, 2.0, 0.0, 0.0]; ly_g.v_conv[0, 0] = [0.0, 0.0, 0.0, 2.0]; ly_g.ov[0, 0, 2, 3] = 8.0
    # Heads 1..5: 1-OV-channel heads with tiny writes and 3 non-dominant v_conv taps each (15 invariant taps!)
    for hh in range(1, H_g):
        ly_g.q[hh, 0] = [1.0, 0.0, 0.0, 0.0]; ly_g.q_conv[hh, 0, -1] = 2.0
        ly_g.k[hh, 0] = [1.0, 0.0, 0.0, 0.0]; ly_g.k_conv[hh, 0, -1] = 2.0
        ly_g.ov[hh, 0, 0, 0] = 6.0
        ly_g.ov[hh, 0, 1] = [0.0, 0.0, 1.0, 0.0]
        ly_g.v_conv[hh, 0] = [0.6, 0.7, 0.8, 2.0]  # 3 non-dominant taps (indices 0, 1, 2)
        ly_g.ov[hh, 0, 2, 1] = 1e-4

    lst_g = asm.Listing(
        arch="bgdn", n=n, readout="all", causal=True, pos_embed=False,
        heads=H_g, head_dim=D_g, mlp_dim=0, d=d, vocab=V, out=V,
        embed=embed.copy(), pos=None, layers=[ly_g], reads=reads.copy(), conv_size=K,
    )
    ref_g = asm.interpret(lst_g, x_s, dtype=torch.float32).logits
    # Confirm dropping head 0's min-lag q_conv tap breaks tight KL!
    c_drop_q0 = lst_g.copy()
    c_drop_q0.layers[0].q_conv[0, 0, 3] = 0.0
    assert simp.kl_divergence(ref_g, asm.interpret(c_drop_q0, x_s, dtype=torch.float32).logits)[0] > 0.01

    # Simulate Euler O(eps) collapse on 1-channel q_conv/k_conv min-lag taps (score 1e-12 << 1e-2 on v_conv!)
    scores_g = {
        "q": np.full((1, H_g, D_g), 1e-12, dtype=np.float64),
        "k": np.full((1, H_g, D_g), 1e-12, dtype=np.float64),
        "ov": np.full((1, H_g, D_g), 1e-2, dtype=np.float64),
        "q_conv": np.full((1, H_g, D_g, K), 1e-12, dtype=np.float64),
        "k_conv": np.full((1, H_g, D_g, K), 1e-12, dtype=np.float64),
        "v_conv": np.full((1, H_g, D_g, K), 1e-2, dtype=np.float64),
    }

    # Test BOTH _FastEval GPU/fast path and plain CPU fallback path!
    ev_g = simp._FastEval(
        lst_g, x_s, max_kl=1e-3, max_tail_kl=1e-2, min_score=None, scalar=False,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    pruned_g_fast = simp._prune_bgdn_controls_and_convs(lst_g, x_s, ev_g.bind(0.8), scores=scores_g)
    assert pruned_g_fast.layers[0].q_conv[0, 0, 3] != 0.0  # load-bearing min-lag Q tap preserved!
    assert pruned_g_fast.layers[0].k_conv[0, 0, 3] != 0.0  # load-bearing min-lag K tap preserved!
    for hh in range(1, H_g):
        assert not pruned_g_fast.layers[0].v_conv[hh, 0, :3].any()  # ALL 15 invariant v_conv taps dropped!
    assert ev_g.current_metrics(pruned_g_fast)[1] <= 1e-3

    def ok_g_cpu(c: asm.Listing) -> bool:
        return simp.kl_divergence(ref_g, asm.interpret(c, x_s, dtype=torch.float32).logits)[0] <= 1e-3

    pruned_g_cpu = simp._prune_bgdn_controls_and_convs(lst_g, x_s, ok_g_cpu, scores=scores_g)
    assert pruned_g_cpu.layers[0].q_conv[0, 0, 3] != 0.0
    assert pruned_g_cpu.layers[0].k_conv[0, 0, 3] != 0.0
    for hh in range(1, H_g):
        assert not pruned_g_cpu.layers[0].v_conv[hh, 0, :3].any()
    assert ok_g_cpu(pruned_g_cpu)


def test_eval_round1_audit_regressions(monkeypatch):
    """Regressions for Round-1 audit fixes in simplify/eval.py:
    - _FastEval.__init__ honors ref_reads on scalar=True and out < 4096 (even when d_ref != lst.d),
    - _step_skipped_layer_resid guards dead-write MLP (non-zero gate/up reads, zero down writes),
    - _logsumexp_f32 & kl_divergence delegate to rslens.kl, 0*(-inf) produces finite KL (no NaN),
      and _FastEval._orig_W_U does not pin a full FP32 copy when running in BF16 on V >= 4096,
    - _FastEval.check uses with_reads / with_readout_router fast-path on start_site='output'
      even after Listing.copy() creates a new readout_router tuple.
    """
    import math
    import rslens.kl as rslens_kl
    from tga_algzoo.etaoin.simplify import eval as eval_mod

    # 1. Delegation identity + 0*(-inf) NaN guard in kl_divergence and _FastEval
    assert eval_mod._logsumexp_f32 is rslens_kl.logsumexp_f32
    ref_ext = torch.tensor([[10.0, -1e9, 0.0], [0.0, 10.0, -1e9]], dtype=torch.float32)
    cand_ext = torch.tensor([[10.0, float("-inf"), 0.0], [0.0, 10.0, float("-inf")]], dtype=torch.float32)
    mkl_ext, tkl_ext = simp.kl_divergence(ref_ext, cand_ext)
    assert math.isfinite(mkl_ext) and math.isfinite(tkl_ext) and mkl_ext < 1e-5

    # 2. _FastEval.__init__ honors ref_reads on scalar=True and out < 4096 (including d_ref != lst.d!)
    cfg_sc = ModelConfig(task="median", seq_len=3, arch="btga", d_model=4, n_layers=1, n_heads=1, mlp_dim=4)
    lst_sc = asm.disassemble(build_model(cfg_sc, seed=1).eval(), np.eye(4))
    x_sc = torch.randn(8, 3, generator=torch.Generator().manual_seed(1))
    ref_h_wide = torch.randn(8, 1, 6, generator=torch.Generator().manual_seed(2))
    ref_reads_sc = torch.randn(1, 6, generator=torch.Generator().manual_seed(3))
    ev_sc = simp._FastEval(
        lst_sc, x_sc, max_kl=None, max_tail_kl=None, min_score=0.5, scalar=True,
        device=torch.device("cpu"), dtype=torch.float32,
        ref_hidden=ref_h_wide, ref_reads=ref_reads_sc,
    )
    assert torch.allclose(ev_sc.ref_logits, (ref_h_wide @ ref_reads_sc.T)[:, -1], atol=1e-6)

    cfg_cls = ModelConfig(task="hist", seq_len=3, arch="btga", d_model=4, n_layers=2, n_heads=1, mlp_dim=4)
    lst_cls = asm.disassemble(build_model(cfg_cls, seed=2).eval(), np.eye(4))
    x_cls = torch.randint(0, 3, (8, 3), generator=torch.Generator().manual_seed(4))
    ref_h_cls = torch.randn(8, 3, 6, generator=torch.Generator().manual_seed(5))
    ref_reads_cls = torch.randn(lst_cls.out, 6, generator=torch.Generator().manual_seed(6))
    ev_cls = simp._FastEval(
        lst_cls, x_cls, max_kl=0.5, max_tail_kl=2.0, min_score=None, scalar=False,
        device=torch.device("cpu"), dtype=torch.float32,
        ref_hidden=ref_h_cls, ref_reads=ref_reads_cls,
    )
    assert torch.allclose(ev_cls.ref_logits, ref_h_cls @ ref_reads_cls.T, atol=1e-6)

    # Also verify _FastEval.metrics / _eval_logits guard 0*(-inf) without NaN
    ev_nan = simp._FastEval(
        lst_cls, x_cls, max_kl=0.5, max_tail_kl=2.0, min_score=None, scalar=False,
        device=torch.device("cpu"), dtype=torch.float32,
        ref_logits=torch.full((8, 3, lst_cls.out), -1e9, dtype=torch.float32).scatter_(-1, torch.zeros((8, 3, 1), dtype=torch.long), 10.0),
    )
    cand_inf = torch.full((8, 3, lst_cls.out), float("-inf"), dtype=torch.float32).scatter_(-1, torch.zeros((8, 3, 1), dtype=torch.long), 10.0)
    _, m_nan, t_nan = ev_nan.metrics(cand_inf)
    assert math.isfinite(m_nan) and math.isfinite(t_nan) and m_nan < 1e-5
    assert ev_nan._eval_logits(cand_inf, None, frac=1.0, start_site=None, edit_layer=None, prep_c=None)

    # 3. _step_skipped_layer_resid does not crash on dead-write MLP (mlp[:, :2] != 0, mlp[:, 2] == 0)
    for use_bar_k in (2, 0):
        lst_dw = lst_cls.copy()
        lst_dw.routing_block_size = use_bar_k
        if use_bar_k == 0:
            lst_dw.readout_router = None
            for ly in lst_dw.layers:
                ly.attn_router = None
                ly.mlp_router = None
        lst_dw.layers[0].mlp[:, 2] = 0.0  # zero down writes while keeping gate/up reads nonzero!
        assert lst_dw.layers[0].mlp.any() and not lst_dw.layers[0].mlp[:, 2].any()
        ev_dw = simp._FastEval(
            lst_dw, x_cls, max_kl=0.5, max_tail_kl=2.0, min_score=None, scalar=False,
            device=torch.device("cpu"), dtype=torch.float32,
        )
        prep_dw = ev_dw.ensure_prep(lst_dw, logits_only=True)
        assert not prep_dw.layers[0].mlp_alive and prep_dw.layers[0].W_mlp_gu_sub is None
        r0 = eval_mod._init_resid_0(lst_dw, x_cls, prep_dw)
        r_after, banks_after, partial_after = eval_mod._step_skipped_layer_resid(
            lst_dw, ev_dw, 0,
            None if use_bar_k else r0,
            [r0] if use_bar_k else [],
            None,
            None,
            dirty_resid=True,
        )
        ref_dw = asm.interpret(lst_dw, x_cls, dtype=torch.float32)
        if use_bar_k:
            assert partial_after is not None
            assert torch.allclose(partial_after, ref_dw.br_state["L1 attn"][1], atol=1e-5)
        else:
            assert r_after is not None
            assert torch.allclose(r_after, ref_dw.resid["L1 attn"], atol=1e-5)

    # 4. _FastEval.check start_site='output' uses with_reads & with_readout_router after Listing.copy()
    ev_out = simp._FastEval(
        lst_cls, x_cls, max_kl=10.0, max_tail_kl=20.0, min_score=None, scalar=False,
        device=torch.device("cpu"), dtype=torch.float32,
    )
    ev_out.ensure_run(lst_cls)

    def _forbid_prepare_listing(*args, **kwargs):
        raise AssertionError("prepare_listing should not be called on output fast-path!")

    monkeypatch.setattr(eval_mod, "prepare_listing", _forbid_prepare_listing)
    cand_r = lst_cls.copy()
    assert cand_r.readout_router is not lst_cls.readout_router  # copy() creates a fresh tuple!
    cand_r.reads = cand_r.reads * np.float32(0.95)
    assert ev_out.check(cand_r, start_site="output")
    assert ev_out._last_ok is not None
    assert torch.allclose(
        ev_out._last_ok[1],
        asm.interpret(cand_r, x_cls, dtype=torch.float32).logits,
        atol=1e-5,
    )
    # Also compose with_reads + with_readout_router when BOTH changed!
    cand_both = lst_cls.copy()
    cand_both.reads = cand_both.reads * np.float32(0.9)
    cand_both.readout_router = (
        cand_both.readout_router[0] + np.float32(0.25),
        cand_both.readout_router[1] + np.float32(0.1),
    )
    assert ev_out.check(cand_both, start_site="output")
    assert ev_out._last_ok is not None
    assert torch.allclose(
        ev_out._last_ok[1],
        asm.interpret(cand_both, x_cls, dtype=torch.float32).logits,
        atol=1e-5,
    )

    # 5. BF16 V=4096 _FastEval does not pin a full FP32 W_U copy in _orig_W_U
    monkeypatch.undo()
    V_bf, d_bf = 4096, 4
    ly_bf = _btga_layer(1, 2, 0, d_bf)
    ly_bf.ov[0, 0, 0, 0] = 4.0
    ly_bf.ov[0, 0, 1, 1] = 1.0
    ly_bf.ov[0, 0, 2, 2] = 1.0
    rng_bf = np.random.default_rng(77)
    lst_bf = _btga_listing(
        n=3, d=d_bf, H=1, D=2, M=0, layers=[ly_bf],
        embed=rng_bf.normal(size=(V_bf, d_bf)).astype(np.float32),
        pos=np.zeros((3, d_bf), dtype=np.float32),
        reads=rng_bf.normal(scale=0.5, size=(V_bf, d_bf)).astype(np.float32),
        vocab=V_bf, out=V_bf, readout="last", pos_embed=False,
    )
    x_bf = torch.randint(0, V_bf, (8, 3), generator=torch.Generator().manual_seed(77))
    ev_bf = simp._FastEval(
        lst_bf, x_bf, max_kl=0.5, max_tail_kl=2.0, min_score=None, scalar=False,
        device=torch.device("cpu"), dtype=torch.bfloat16,
    )
    assert ev_bf._orig_W_U is not None and ev_bf._orig_W_U.dtype == torch.bfloat16
    assert ev_bf._orig_W_U is ev_bf.cur_prep.reads
    cand_bf = lst_bf.copy(layers=(), copy_io=True)
    cand_bf.reads = cand_bf.reads * np.float32(0.97)
    assert ev_bf.check(cand_bf)
    assert ev_bf._last_metrics[1] is not None and math.isfinite(ev_bf._last_metrics[1])


@pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
def test_eval_round2_chunked_hidden_kl_low_precision(dt):
    """Regression (Round-2 P1): BF16/FP16 chunked hidden-KL (`V >= 4096`) uses consistent FP32
    matmul precision across `ref_ent`, `ref_expected_w`, `_ref_logits_chunk`, and `lse` without
    pinning a full FP32 `[V, d]` copy in `_orig_W_U`."""
    from tga_algzoo.etaoin.simplify.eval import _project_logits_f32

    V, d = 4096, 32
    rng = np.random.default_rng(2026)
    ly = _btga_layer(2, 16, 0, d)
    ly.q[:] = rng.normal(scale=0.3, size=ly.q.shape).astype(np.float32)
    ly.k[:] = rng.normal(scale=0.3, size=ly.k.shape).astype(np.float32)
    ly.ov[:] = rng.normal(scale=0.3, size=ly.ov.shape).astype(np.float32)
    lst = _btga_listing(
        n=4, d=d, H=2, D=16, M=0, layers=[ly],
        embed=rng.normal(scale=0.5, size=(V, d)).astype(np.float32),
        pos=np.zeros((4, d), dtype=np.float32),
        reads=rng.normal(scale=2.0, size=(V, d)).astype(np.float32),
        vocab=V, out=V, readout="all", pos_embed=False,
    )
    x = torch.randint(0, V, (8, 4), generator=torch.Generator().manual_seed(42))
    ev = simp._FastEval(
        lst, x, max_kl=0.5, max_tail_kl=2.0, min_score=None, scalar=False,
        device=torch.device("cpu"), dtype=dt,
    )
    assert ev._chunked_kl
    assert ev._orig_W_U is not None and ev._orig_W_U.dtype == dt

    # Identical listing via reads_same=True and reads_same=False must have near-zero KL floor.
    assert ev.check(lst, start_site="output")
    _, mkl_same, tkl_same = ev._last_metrics
    assert mkl_same is not None and tkl_same is not None
    assert mkl_same < 1e-5 and tkl_same < 1e-4

    assert ev.check(lst.copy(), start_site="output")
    _, mkl_copy, tkl_copy = ev._last_metrics
    assert mkl_copy is not None and tkl_copy is not None
    assert mkl_copy < 1e-5 and tkl_copy < 1e-4

    # Perturbed candidate matches exact FP32 KL tightly across both reads_same branches and vocab chunking.
    cand_same = lst.copy(layers=(0,), copy_io=False)
    cand_same.layers[0].ov = cand_same.layers[0].ov * np.float32(0.85)
    ev_loose = simp._FastEval(
        lst, x, max_kl=10.0, max_tail_kl=50.0, min_score=None, scalar=False,
        device=torch.device("cpu"), dtype=dt,
    )
    assert ev_loose.check(cand_same)
    _, m_pert_same, t_pert_same = ev_loose._last_metrics
    cand_diff = lst.copy(layers=(0,), copy_io=True)
    cand_diff.layers[0].ov = cand_diff.layers[0].ov * np.float32(0.85)
    assert ev_loose.check(cand_diff)
    _, m_pert_diff, t_pert_diff = ev_loose._last_metrics

    h_ref = asm.interpret(lst, x, dtype=dt, logits_only=True, return_hidden=True).logits
    h_cnd = asm.interpret(cand_same, x, dtype=dt, logits_only=True, return_hidden=True).logits
    W_U = ev_loose._orig_W_U
    lg_ref = _project_logits_f32(h_ref.reshape(-1, d), W_U, v_chunk=1024)
    lg_cnd = _project_logits_f32(h_cnd.reshape(-1, d), W_U, v_chunk=1024)
    m_exact, t_exact = simp.kl_divergence(lg_ref, lg_cnd)
    assert abs(m_pert_same - m_exact) < 5e-5 and abs(t_pert_same - t_exact) < 2e-4
    assert abs(m_pert_diff - m_exact) < 5e-5 and abs(t_pert_diff - t_exact) < 2e-4


def test_eval_round2_nonchunked_fp16_upcast():
    """Regression (Round-2 P2): non-chunked `_FastEval` upcasts `float16` (not just `bfloat16`)
    to FP32 for reference probs, log-softmax, KL, and scalar RMSE."""
    V, d = 8, 16
    rng = np.random.default_rng(2027)
    ly = _btga_layer(2, 8, 8, d)
    ly.q[:] = rng.normal(scale=0.4, size=ly.q.shape).astype(np.float32)
    ly.k[:] = rng.normal(scale=0.4, size=ly.k.shape).astype(np.float32)
    ly.ov[:] = rng.normal(scale=0.4, size=ly.ov.shape).astype(np.float32)
    ly.mlp[:] = rng.normal(scale=0.4, size=ly.mlp.shape).astype(np.float32)
    lst = _btga_listing(
        n=6, d=d, H=2, D=8, M=8, layers=[ly],
        embed=rng.normal(scale=0.6, size=(V, d)).astype(np.float32),
        pos=np.zeros((6, d), dtype=np.float32),
        reads=rng.normal(scale=3.0, size=(V, d)).astype(np.float32),
        vocab=V, out=V, readout="all", pos_embed=False,
    )
    x = torch.randint(0, V, (16, 6), generator=torch.Generator().manual_seed(99))
    ev = simp._FastEval(
        lst, x, max_kl=10.0, max_tail_kl=50.0, min_score=None, scalar=False,
        device=torch.device("cpu"), dtype=torch.float16,
    )
    assert not ev._chunked_kl
    assert ev.ref_logits.dtype == torch.float32
    assert ev.ref_p.dtype == torch.float32 and ev.ref_ent.dtype == torch.float32

    cand = lst.copy()
    cand.layers[0].ov = cand.layers[0].ov * np.float32(0.8)
    lg_ref = asm.interpret(lst, x, dtype=torch.float16, logits_only=True).logits
    lg_cnd = asm.interpret(cand, x, dtype=torch.float16, logits_only=True).logits
    m_exact, t_exact = simp.kl_divergence(lg_ref, lg_cnd)

    _, m_met, t_met = ev.metrics(lg_cnd)
    assert abs(m_met - m_exact) < 1e-5 and abs(t_met - t_exact) < 1e-4

    assert ev.check(cand)
    _, m_chk, t_chk = ev._last_metrics
    assert abs(m_chk - m_exact) < 1e-5 and abs(t_chk - t_exact) < 1e-4

    # Scalar FP16 path also stores ref_logits in FP32 and matches scalar_score closely.
    cfg_sc = ModelConfig(task="median", seq_len=3, arch="btga", d_model=8, n_layers=1, n_heads=2, mlp_dim=4)
    lst_sc = asm.disassemble(build_model(cfg_sc, seed=5).eval(), np.eye(8))
    x_sc = torch.randn(16, 3, generator=torch.Generator().manual_seed(5))
    ev_sc = simp._FastEval(
        lst_sc, x_sc, max_kl=None, max_tail_kl=None, min_score=-10.0, scalar=True,
        device=torch.device("cpu"), dtype=torch.float16,
    )
    assert ev_sc.ref_logits.dtype == torch.float32
    cand_sc = lst_sc.copy()
    cand_sc.layers[0].ov = cand_sc.layers[0].ov * np.float32(0.85)
    lg_sc_ref = asm.interpret(lst_sc, x_sc, dtype=torch.float16, logits_only=True).logits
    lg_sc_cnd = asm.interpret(cand_sc, x_sc, dtype=torch.float16, logits_only=True).logits
    assert ev_sc.check(cand_sc)
    assert abs(ev_sc._last_metrics[0] - simp.scalar_score(lg_sc_ref, lg_sc_cnd)) < 1e-5









