import pytest
import torch

from tga_algzoo.asm import disassemble, interpret
from tga_algzoo.figures import circuit_title, draw_circuit
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.tasks import sample_batch, step_generator
from tga_algzoo.unit_graph import circuit_report, unit_graph, unit_key, unit_kind


@pytest.mark.parametrize(
    "cfg",
    [
        ModelConfig(task="2nd_argmax", seq_len=5, arch="btga", d_model=4, n_layers=2, n_heads=1, mlp_dim=8),
        ModelConfig(task="median", seq_len=5, arch="btga", d_model=4, n_layers=2, n_heads=2, mlp_dim=0),
        ModelConfig(task="longest_cycle", seq_len=4, arch="btga", d_model=4, n_layers=2, n_heads=2, mlp_dim=4, input_range=4),
    ],
)
def test_patching_a_constant_writer_changes_nothing(cfg):
    model = build_model(cfg, seed=0).eval()
    lst = disassemble(model)
    x, _ = sample_batch(cfg.task, cfg.seq_len, 64, generator=step_generator(0, 0), input_range=cfg.input_range)
    run = interpret(lst, x)
    pos = run.writes["pos"].mean(0)
    out = interpret(lst, x, patch={("L1 Q 0.0", "q"): {"pos": pos}, ("output", "read"): {"pos": pos}})
    assert torch.allclose(out.logits, run.logits, atol=1e-10)


def test_unit_names_and_keys():
    assert unit_kind("L1 K 0.3") == ("k", 1) and unit_kind("L1 Q 0.3") == ("q", 1)
    assert unit_kind("L0 ALPHA 1") == ("alpha", 0) and unit_kind("L0 BETA 1") == ("beta", 0)
    assert unit_kind("output") == ("out", -1)
    assert unit_key("L1 K 1.2", 4) == ["k", 1, 1, 2]
    assert unit_key("L1 Q 1.2", 4) == ["q", 1, 1, 2]
    assert unit_key("L0 ALPHA 1", 4) == ["alpha", 0, 1]
    assert unit_key("L0 BETA 1", 4) == ["beta", 0, 1]
    assert unit_key("L0 OV 1.2", 4) == ["ov", 0, 6]
    assert unit_key("L1 MLP 5", 4) == ["mlp", 1, 5]


@pytest.mark.parametrize(
    "cfg",
    [
        ModelConfig(task="2nd_argmax", seq_len=4, arch="btga", d_model=4, n_layers=2, n_heads=1, mlp_dim=4),
        ModelConfig(task="2nd_argmax", seq_len=4, arch="hybrid", d_model=4, n_layers=2, n_heads=1, mlp_dim=0),
        ModelConfig(task="2nd_argmax", seq_len=4, arch="bgdn", d_model=4, n_layers=2, n_heads=2, mlp_dim=4),
    ],
    ids=lambda c: c.arch,
)
def test_unit_graph_and_draw(cfg, tmp_path):
    lst = disassemble(build_model(cfg, seed=1).eval())
    g = unit_graph(lst, cfg, n_samples=256)
    assert g["arch"] == cfg.arch
    assert g["circuit_agree"] == pytest.approx(1.0)
    assert all(e["drop"] >= 0.01 for e in g["edges"])
    rep = circuit_report(lst, cfg, n_samples=256, simplify_samples=256, keep=0.9)
    assert rep["circuit_agree"] >= 0.85 or len(rep["nodes"]) == rep["n_units"]
    assert "simplify" in rep
    assert "x" in rep["profiles"] and rep["tok_label"].startswith("rank")
    rd = rep["readout"]
    if cfg.arch in ("btga", "hybrid"):
        assert 0.0 <= rd["pointer"]["attention_on_answer"] <= 1.0
    else:
        assert "pointer" not in rd
    if cfg.arch == "btga":
        assert 0.0 <= rd["self"]["block_l0_changed"] <= 1.0
    else:
        assert "self" not in rd
    png = tmp_path / f"{cfg.arch}.png"
    draw_circuit(rep, png, circuit_title(cfg.arch, rep), min_edge=0.01)
    assert png.exists() and png.stat().st_size > 1000


def test_unit_graph_judges_every_token_with_readout_all():
    cfg = ModelConfig(task="hist", seq_len=4, arch="btga", d_model=4, n_layers=2, n_heads=1, mlp_dim=4)
    lst = disassemble(build_model(cfg, seed=0).eval())
    rep = circuit_report(lst, cfg, n_samples=256, simplify_samples=256, keep=0.9)
    assert rep["circuit_agree"] >= 0.85 or len(rep["nodes"]) == rep["n_units"]
    assert rep["ans_label"] == "network answer"


def test_blocking_attention():
    cfg = ModelConfig(task="2nd_argmax", seq_len=4, arch="btga", d_model=4, n_layers=2, n_heads=1, mlp_dim=4)
    lst = disassemble(build_model(cfg, seed=0).eval())
    x, _ = sample_batch(cfg.task, cfg.seq_len, 64, generator=step_generator(0, 0))
    T = cfg.seq_len
    base = interpret(lst, x)
    none = interpret(lst, x, block={0: torch.zeros(T, T, dtype=torch.bool)})
    assert torch.allclose(none.logits, base.logits, atol=1e-12)
    A = interpret(lst, x, block={0: torch.eye(T, dtype=torch.bool)}).layers[0]["A"]
    assert A[:, :, torch.arange(T), torch.arange(T)].abs().max() == 0
    assert torch.allclose(A.sum(-1), torch.ones_like(A.sum(-1)), atol=1e-12)


def test_cycle_reached():
    from tga_algzoo.unit_graph import cycle_reached

    x = torch.tensor([[1, 0, 2, 2], [1, 2, 3, 0]])
    assert cycle_reached(x).tolist() == [[1, 1, 0, 0], [3, 3, 3, 3]]


@pytest.mark.parametrize(
    "cfg",
    [
        ModelConfig(task="hist", seq_len=4, arch="btga", d_model=8, n_layers=2, n_heads=2, mlp_dim=4),
        ModelConfig(task="2nd_argmax", seq_len=5, arch="hybrid", d_model=8, n_layers=2, n_heads=2, mlp_dim=4),
        ModelConfig(task="2nd_argmax", seq_len=5, arch="bgdn", d_model=8, n_layers=2, n_heads=2, mlp_dim=4),
        ModelConfig(task="count_prev", seq_len=5, arch="bgdn", d_model=8, n_layers=2, n_heads=2, mlp_dim=4),
    ],
    ids=lambda c: f"{c.arch}_{c.task}",
)
def test_unit_graph_fast_deltas_match_naive_interpret(cfg):
    """Rank-1 and single-head delta patching in unit_graph matches exact interpret patch/ablate."""
    model = build_model(cfg, seed=2).eval()
    # Perturb B_h off-identity so off-diagonal patch_B edges are active too.
    rng = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for blk in model.blocks:
            for p in blk.attn.qk_bilinear:
                p.add_(0.25 * torch.randn(p.shape, generator=rng))
    lst = disassemble(model)
    x, _ = sample_batch(cfg.task, cfg.seq_len, 128, generator=step_generator(7, 0), input_range=cfg.input_range)
    g = unit_graph(lst, cfg, x=x, min_edge=0.0, dtype=torch.float64)
    run = interpret(lst, x, dtype=torch.float64)
    ref = run.logits.argmax(-1)
    means = {u: run.units[u].mean(0) for u in run.units}
    wmeans = {s: run.writes[s].mean(0) for s in run.writes}
    if "pos" in wmeans:
        wmeans["pos"] = wmeans["pos"].clone()
        wmeans["pos"][: cfg.seq_len] = wmeans["pos"][: cfg.seq_len].mean(0)

    def judge(lg):
        return (lg.argmax(-1) == ref).float().mean().item()

    # Check every node kind (K, Q, OV, MLP, ALPHA, BETA) across layers
    for node in g["nodes"]:
        u = node["name"]
        exp = 1.0 - judge(interpret(lst, x, ablate={u: means[u]}, base=run).logits)
        assert node["inside"] == pytest.approx(exp, abs=1e-6), f"node mismatch: {u}"

    # Sample up to 6 edges per edge side so B, route, k, q, v, gate, a, b, up, read are all verified
    by_side: dict[str, list[dict]] = {}
    for e in g["edges"]:
        by_side.setdefault(e["side"], []).append(e)
    checked = [e for es in by_side.values() for e in es[:6]]
    for e in checked:
        src, tgt, side = e["source"], e["target"], e["side"]
        if side == "B":
            l = int(src.split()[0][1:])
            h, j = map(int, src.split()[2].split("."))
            _, i = map(int, tgt.split()[2].split("."))
            lg = interpret(lst, x, base=run, patch_B={(l, h, i, j): 0.0}).logits
        elif side == "route":
            l = int(tgt.split()[0][1:])
            h, c = map(int, tgt.split()[2].split("."))
            o_abl = interpret(lst, x, ablate={src: means[src]}, base=run).layers[l]["o"][:, :, h, c]
            lg = interpret(lst, x, base=run, patch_route={(l, h, c): o_abl}).logits
        else:
            read = ("output", "read") if tgt == "output" else (tgt, side)
            lg = interpret(lst, x, base=run, patch={read: {src: wmeans[src]}}).logits
        assert e["drop"] == pytest.approx(1.0 - judge(lg), abs=1e-6), f"edge mismatch: {src} -> {tgt} ({side})"


def test_unit_graph_attributes_constant_query_key_only_head():
    # Hand-built key-only bTGA argmax head: Q 0.0 reads only the constant anchor (zero batch
    # variance), K 0.0 reads x, and OV copies position tags. Zero-ablation fallback for constant
    # Q ensures L0 Q 0.0 gets strong inside importance and connects K -> Q -> OV in the graph.
    import numpy as np
    from tga_algzoo.asm import Layer, Listing

    n, d, H, D = 4, 6, 1, 4
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 1] = 1.0  # x
    pos = np.zeros((n, d), dtype=np.float32)
    pos[:, 0] = 4.0    # constant anchor
    for t in range(n):
        pos[t, 2 + t] = 2.0
    ly = Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
    )
    ly.q[0, 0, 0] = 6.0     # constant query on anchor slot 0
    ly.k[0, 0, 1] = 6.0     # key reads x
    ly.gamma[0, 0] = 12.0
    for t in range(n):
        ly.ov[0, t, 0, 0] = 6.0
        ly.ov[0, t, 1, 2 + t] = 1.0
        ly.ov[0, t, 2, 2 + t] = 8.0
    reads = np.zeros((n, d), dtype=np.float32)
    for t in range(n):
        reads[t, 2 + t] = 6.0
    lst = Listing(
        arch="btga", n=n, readout="last", causal=False, pos_embed=True,
        heads=H, head_dim=D, mlp_dim=0, d=d, vocab=None, out=n,
        embed=embed, pos=pos, layers=[ly], reads=reads,
    )
    cfg = ModelConfig(task="argmax", seq_len=n, arch="btga", d_model=d, n_layers=1, n_heads=H, mlp_dim=0)
    x, _ = sample_batch(cfg.task, n, 256, generator=step_generator(0, 0))
    g = unit_graph(lst, cfg, x=x, min_edge=0.05)
    by_name = {nd["name"]: nd["inside"] for nd in g["nodes"]}
    assert by_name["L0 Q 0.0"] > 0.4
    b_edges = [(e["source"], e["target"]) for e in g["edges"] if e["side"] == "B"]
    route_edges = [(e["source"], e["target"]) for e in g["edges"] if e["side"] == "route"]
    assert ("L0 K 0.0", "L0 Q 0.0") in b_edges
    assert any(src == "L0 Q 0.0" and tgt.startswith("L0 OV 0.") for src, tgt in route_edges)
