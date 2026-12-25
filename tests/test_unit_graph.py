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
    assert "circuit_agree" not in g
    assert g["metric"] == "kl"
    assert g["circuit_kl"] == pytest.approx(0.0)
    assert g["circuit_tail_kl"] == pytest.approx(0.0)
    assert all(e["drop"] >= 0.01 for e in g["edges"])
    rep = circuit_report(lst, cfg, n_samples=256, simplify_samples=256, max_kl=0.05, max_tail_kl=0.25)
    assert "circuit_agree" not in rep and "agree" not in rep["simplify"]
    assert rep["circuit_kl"] <= 0.15 or len(rep["nodes"]) == rep["n_units"]
    assert rep["kl"] <= 0.05 and rep["tail_kl"] <= 0.25
    assert "simplify" in rep
    assert "x" in rep["profiles"] and rep["tok_label"].startswith("rank")
    rd = rep["readout"]
    if cfg.arch in ("btga", "hybrid") and any(
        (n["name"] if isinstance(n, dict) else n).startswith(f"L{cfg.n_layers - 1} OV")
        for n in rep["nodes"]
    ):
        assert 0.0 <= rd["pointer"]["attention_on_answer"] <= 1.0
    elif cfg.arch == "bgdn":
        assert "pointer" not in rd
    if cfg.arch == "btga":
        assert 0.0 <= rd["self"]["block_l0_changed"] <= 1.0
    else:
        assert "self" not in rd
    png = tmp_path / f"{cfg.arch}.png"
    draw_circuit(rep, png, circuit_title(cfg.arch, rep), min_edge=0.01)
    assert png.exists() and png.stat().st_size > 1000


def test_unit_graph_2xh_hybrid_and_block_routing(tmp_path):
    """Per-layer `(ly.heads, ly.head_dim)` profiles & readout work on 2xH/0.5xD hybrid + block routing."""
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        arch="hybrid",
        d_model=16,
        n_blocks=2,
        layers_per_block=2,
        n_heads=2,
        mlp_dim=16,
    )
    assert cfg.gdn_heads == 4 and cfg.gdn_head_dim == 4
    lst = disassemble(build_model(cfg, seed=0).eval())
    rep = circuit_report(lst, cfg, n_samples=128, simplify_samples=128, max_kl=0.1, max_tail_kl=0.5)
    assert "L0 ALPHA 3" in rep["profiles"]  # 4 bGDN heads on layer 0
    assert "L1 K 1.7" in rep["profiles"]    # 2x8 bTGA heads on layer 1
    png = tmp_path / "hybrid_2xh_br.png"
    draw_circuit(rep, png, circuit_title("hybrid_2xh_br", rep), min_edge=0.01)
    assert png.exists() and png.stat().st_size > 1000


def test_unit_graph_judges_every_token_with_readout_all():
    cfg = ModelConfig(task="hist", seq_len=4, arch="btga", d_model=4, n_layers=2, n_heads=1, mlp_dim=4)
    lst = disassemble(build_model(cfg, seed=0).eval())
    rep = circuit_report(lst, cfg, n_samples=256, simplify_samples=256, max_kl=0.1, max_tail_kl=0.5)
    assert "circuit_agree" not in rep
    assert rep["circuit_kl"] <= 0.2 or len(rep["nodes"]) == rep["n_units"]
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
def test_unit_graph_relp_edges_rotation_invariant_and_normalized(cfg):
    """Neuron-lens-style RelP + residual push + routing edges are strictly invariant to orthogonal
    residual reframing and sum to 1.0 per target/group."""
    import numpy as np
    from tga_algzoo.asm import reframe

    model = build_model(cfg, seed=2).eval()
    rng = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for blk in model.blocks:
            for p in blk.attn.qk_bilinear:
                p.add_(0.25 * torch.randn(p.shape, generator=rng))
    lst = disassemble(model)
    # Random orthogonal residual rotation Q
    Q, _ = np.linalg.qr(np.random.default_rng(7).standard_normal((cfg.d_model, cfg.d_model)))
    lst_rot = reframe(lst, Q)

    x, _ = sample_batch(cfg.task, cfg.seq_len, 128, generator=step_generator(7, 0), input_range=cfg.input_range)
    g1 = unit_graph(lst, cfg, x=x, min_edge=0.0, dtype=torch.float64)
    g2 = unit_graph(lst_rot, cfg, x=x, min_edge=0.0, dtype=torch.float64)
    assert g1["edge_metric"] == "relp_share"

    # Node RelP importance is invariant to residual rotation
    n1 = {nd["name"]: (nd["inside"], nd["relp"]) for nd in g1["nodes"]}
    n2 = {nd["name"]: (nd["inside"], nd["relp"]) for nd in g2["nodes"]}
    assert set(n1) == set(n2)
    for u in n1:
        assert n1[u][0] == pytest.approx(n2[u][0], abs=1e-5), f"node inside drift: {u}"
        assert n1[u][1] == pytest.approx(n2[u][1], rel=1e-5, abs=1e-8), f"node relp drift: {u}"

    # Every edge share & score is invariant to residual rotation
    e1 = {(e["source"], e["target"], e["side"]): (e["share"], e["score"]) for e in g1["edges"]}
    e2 = {(e["source"], e["target"], e["side"]): (e["share"], e["score"]) for e in g2["edges"]}
    assert set(e1) == set(e2)
    for k in e1:
        assert e1[k][0] == pytest.approx(e2[k][0], abs=1e-5), f"edge share drift: {k}"

    # Incoming shares sum to 1.0 per (target, group)
    by_grp: dict[tuple[str, str], float] = {}
    for (src, tgt, side), (sh, _) in e1.items():
        grp = "B" if side == "B" else ("route" if side == "route" else "resid")
        by_grp[(tgt, grp)] = by_grp.get((tgt, grp), 0.0) + sh
    assert len(by_grp) > 0
    for (tgt, grp), tot in by_grp.items():
        assert tot == pytest.approx(1.0, abs=1e-6), f"share sum != 1 for {(tgt, grp)}: {tot}"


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


def test_trace_listing_signed_and_single_prompt_and_zooid():
    """`trace_listing` supports signed edges (`pos_frac`, `sign`), `B == 1` prompt tracing, and zooid `target_site`."""
    import numpy as np
    from tga_algzoo import asm
    from tga_algzoo.unit_graph import trace_listing

    cfg = ModelConfig(
        task="induction", seq_len=8, arch="hybrid", d_model=8, n_layers=2,
        n_heads=2, mlp_dim=16, causal=True, pos_embed=False, input_range=6, readout="all",
    )
    model = build_model(cfg, seed=7)
    lst = asm.disassemble(model, np.eye(cfg.d_model, dtype=np.float32))
    x_batch = torch.tensor([[1, 3, 2, 1, 4, 2, 5, 1], [2, 4, 1, 2, 3, 5, 1, 2]])
    g_signed = trace_listing(lst, x_batch, min_edge=0.01, signed=True)
    res_edges = [e for e in g_signed["edges"] if e["side"] not in ("B", "route")]
    assert res_edges and all("pos_frac" in e and "sign" in e for e in res_edges)

    # Single-prompt `B == 1` tracing must NOT collapse to zero via batch-mean centering!
    x_one = x_batch[:1]
    g_one = trace_listing(lst, x_one, min_edge=0.01, signed=True, target_tokens=(3, 0))
    assert len(g_one["edges"]) > 0
    assert any(e["target"] == "output" for e in g_one["edges"])

    # Siphonophore zooid trace targeting an intermediate layer direction
    z_dir = torch.as_tensor(lst.reads[3], dtype=torch.float32)
    g_z = trace_listing(lst, x_one, min_edge=0.01, signed=True, target_site=(0, 3, z_dir))
    assert any(nd["relp"] > 0 for nd in g_z["nodes"])

