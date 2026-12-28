import pytest
import torch

from tga_algzoo.etaoin.asm import disassemble, interpret
from tga_algzoo.models.figures import circuit_title, draw_circuit
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.models.tasks import sample_batch, step_generator
from tga_algzoo.analysis.unit_graph import circuit_report, unit_graph, unit_key, unit_kind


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
    from tga_algzoo.analysis.unit_graph import cycle_reached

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
    from tga_algzoo.etaoin.asm import reframe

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
    from tga_algzoo.etaoin.asm import Layer, Listing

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
    from tga_algzoo.etaoin import asm
    from tga_algzoo.analysis.unit_graph import trace_listing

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


def test_signed_unit_edge_per_position_non_cancellation():
    """P0-1: `_sparse_unit_signed_scores` splits positive/negative flow per position BEFORE
    summing over sequence positions so bimodal `+10 / -9.5` edges keep `pos_frac ~ 0.5`, NOT `1.0`."""
    import numpy as np

    from tga_algzoo.analysis.unit_graph import trace_listing
    from tga_algzoo.etaoin.asm import Layer, Listing

    n, d, H, D, M = 2, 4, 1, 2, 1
    embed = np.zeros((2, d), dtype=np.float32)
    pos = np.zeros((n, d), dtype=np.float32)
    # Slot 0: +1.0 at t=0, -0.95 at t=1 (slight asymmetry would collapse to pos_frac=1.0 if summed over t first!)
    pos[0, 0] = 1.0
    pos[1, 0] = -0.95
    # Slot 1: constant positive anchor so MLP gates are open at both positions
    pos[:, 1] = 2.0

    def _empty_layer() -> Layer:
        return Layer(
            mixer="btga",
            q=np.zeros((H, D, d), dtype=np.float32),
            k=np.zeros((H, D, d), dtype=np.float32),
            B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
            ov=np.zeros((H, D, 3, d), dtype=np.float32),
            mlp=np.zeros((M, 3, d), dtype=np.float32),
            gamma=np.ones((H, D), dtype=np.float32),
        )

    ly0 = _empty_layer()
    ly0.mlp[0, 0, 1] = 4.0   # gate reads constant anchor -> positive at both t=0 and t=1
    ly0.mlp[0, 1, 0] = 4.0   # up reads slot 0 -> + at t=0, - at t=1
    ly0.mlp[0, 2, 2] = 2.0   # writes to slot 2

    ly1 = _empty_layer()
    ly1.mlp[0, 0, 1] = 4.0   # constant open gate
    ly1.mlp[0, 1, 2] = 4.0   # reads slot 2 written by L0 MLP 0
    ly1.mlp[0, 2, 3] = 2.0   # writes to readout slot 3

    reads = np.zeros((1, d), dtype=np.float32)
    reads[0, 3] = 5.0
    lst = Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=True,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=2, out=1,
        embed=embed, pos=pos, layers=[ly0, ly1], reads=reads,
    )
    x = torch.zeros((4, n), dtype=torch.long)
    g = trace_listing(lst, x, scalar=True, min_edge=0.0, signed=True, dtype=torch.float64)
    bimodal = [
        e for e in g["edges"]
        if e["source"] == "L0 MLP 0" and e["target"] == "L1 MLP 0" and e["side"] == "up"
    ]
    assert len(bimodal) == 1
    assert 0.45 <= bimodal[0]["pos_frac"] <= 0.56, f"expected bimodal pos_frac ~0.51, got {bimodal[0]}"
    assert abs(bimodal[0]["sign"]) < 0.15


def test_block_attnres_router_mps_outgoing_edges_and_bt1():
    """P0-2, P1-4D, P1-7, P2-9: Block AttnRes `_record_router` runs cleanly on MPS (when available),
    emits connected outgoing `route_bank` edges with `include_routers=True`, stays nonzero at `B=1, T=1`,
    and captures `target_site` through the routed residual bank."""
    import numpy as np

    from tga_algzoo.analysis.unit_graph import trace_listing
    from tga_algzoo.etaoin.asm import Layer, Listing

    rng = np.random.default_rng(123)
    n, d, H, D, M, V = 4, 8, 2, 4, 4, 6
    embed = (rng.standard_normal((V, d)) * 0.8).astype(np.float32)
    reads = (rng.standard_normal((V, d)) * 0.8).astype(np.float32)

    layers = []
    for l in range(2):
        ly = Layer(
            mixer="btga",
            q=(rng.standard_normal((H, D, d)) * 0.5).astype(np.float32),
            k=(rng.standard_normal((H, D, d)) * 0.5).astype(np.float32),
            B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
            ov=(rng.standard_normal((H, D, 3, d)) * 0.5).astype(np.float32),
            mlp=(rng.standard_normal((M, 3, d)) * 0.5).astype(np.float32),
            gamma=np.ones((H, D), dtype=np.float32),
            attn_router=(
                (rng.standard_normal(d) * 1.2).astype(np.float32),
                np.linspace(-0.5, 0.5, l + 1, dtype=np.float32),
            ) if l > 0 else None,
            mlp_router=(
                (rng.standard_normal(d) * 1.2).astype(np.float32),
                np.linspace(-0.6, 0.6, l + 2, dtype=np.float32),
            ),
        )
        layers.append(ly)

    lst = Listing(
        arch="btga", n=n, readout="last", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=V, out=V,
        embed=embed, pos=None, layers=layers, reads=reads,
        routing_block_size=1,
        readout_router=(
            (rng.standard_normal(d) * 1.5).astype(np.float32),
            np.array([-0.8, 0.2, 0.7], dtype=np.float32),
        ),
    )
    x = torch.randint(0, V, (8, n), generator=torch.Generator().manual_seed(17))

    # 1. Connected outgoing `route_bank` edges on CPU
    g = trace_listing(lst, x, min_edge=0.01, signed=True, include_routers=True, dtype=torch.float32)
    rb_edges = [e for e in g["edges"] if e["side"] == "route_bank"]
    assert len(rb_edges) > 0
    assert any(e["source"] == "readout_router" and e["target"] == "output" for e in rb_edges)
    assert any(e["source"] == "L1 attn_router" and e["target"].startswith("L1 ") for e in rb_edges)
    assert any(e["source"] == "L0 mlp_router" and e["target"].startswith("L0 MLP ") for e in rb_edges)

    # 2. Single-prompt `B=1, T=1` with `readout="last"` must keep nonzero router importance & outgoing edges
    x_bt1 = x[:1, :1]
    g_bt1 = trace_listing(lst, x_bt1, min_edge=0.01, signed=True, include_routers=True, dtype=torch.float32)
    assert g_bt1["router_importance"]["readout_router"]["relp"] > 0.0
    assert any(
        e["source"] == "readout_router" and e["target"] == "output" and e["side"] == "route_bank"
        for e in g_bt1["edges"]
    )

    # 3. Block AttnRes `target_site` zooid capture routes through L1 attn_router (l=0) and readout_router (l=1)
    z_dir = torch.as_tensor(reads[0], dtype=torch.float32)
    g_z0 = trace_listing(lst, x[:4], min_edge=0.01, include_routers=True, target_site=(0, 2, z_dir), dtype=torch.float32)
    assert g_z0["router_importance"]["L1 attn_router"]["relp"] > 0.0
    g_z1 = trace_listing(lst, x[:4], min_edge=0.01, include_routers=True, target_site=(1, 0, z_dir), dtype=torch.float32)
    assert g_z1["router_importance"]["readout_router"]["relp"] > 0.0

    # 4. Apple Silicon MPS must run cleanly with zero float64 conversion crash
    if torch.backends.mps.is_available():
        g_mps = trace_listing(
            lst, x.to("mps"), device="mps", dtype=torch.float32,
            min_edge=0.01, signed=True, include_routers=True,
        )
        assert g_mps["router_importance"]["readout_router"]["relp"] > 0.0
        assert any(e["side"] == "route_bank" for e in g_mps["edges"])


def test_uncentered_positional_l0_writers_and_b1_unrouted_bgdn_key():
    """P0-3: Positional `L0+` writers (zero batch variance) and `B==1` / constant unrouted bGDN keys
    are NOT zeroed out by `mean(dim=0)` centering, and `val_bias` is tracked as `"bias"`."""
    import numpy as np

    from tga_algzoo.analysis.unit_graph import trace_listing
    from tga_algzoo.etaoin.asm import Layer, Listing

    # Part A: Positional L0 MLP writer (identical across batch elements, varies across positions)
    n, d, H, D, M = 4, 4, 1, 2, 1
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 3] = 0.05  # tiny batch-varying signal so x isn't constant
    pos = np.zeros((n, d), dtype=np.float32)
    pos[:, 0] = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)  # pure positional ramp
    pos[:, 1] = 2.0  # constant anchor

    def _btga_ly() -> Layer:
        return Layer(
            mixer="btga",
            q=np.zeros((H, D, d), dtype=np.float32),
            k=np.zeros((H, D, d), dtype=np.float32),
            B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
            ov=np.zeros((H, D, 3, d), dtype=np.float32),
            mlp=np.zeros((M, 3, d), dtype=np.float32),
            gamma=np.ones((H, D), dtype=np.float32),
        )

    ly0 = _btga_ly()
    ly0.mlp[0, 0, 1] = 4.0  # reads constant anchor
    ly0.mlp[0, 1, 0] = 4.0  # reads positional ramp -> zero batch variance!
    ly0.mlp[0, 2, 2] = 3.0  # writes positional feature to slot 2

    ly1 = _btga_ly()
    ly1.mlp[0, 0, 1] = 4.0
    ly1.mlp[0, 1, 2] = 4.0  # reads L0 MLP 0's positional write
    ly1.mlp[0, 2, 3] = 3.0

    reads = np.zeros((1, d), dtype=np.float32)
    reads[0, 3] = 4.0
    lst_pos = Listing(
        arch="btga", n=n, readout="all", causal=False, pos_embed=True,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=None, out=1,
        embed=embed, pos=pos, layers=[ly0, ly1], reads=reads,
    )
    x_pos = torch.randn((8, n), generator=torch.Generator().manual_seed(5))
    g_pos = trace_listing(lst_pos, x_pos, scalar=True, min_edge=0.01, dtype=torch.float64)
    l0_to_l1 = [
        e for e in g_pos["edges"]
        if e["source"] == "L0 MLP 0" and e["target"] == "L1 MLP 0" and e["side"] == "up"
    ]
    assert len(l0_to_l1) == 1 and l0_to_l1[0]["share"] > 0.3

    # Part B: Constant unrouted bGDN key & B == 1 + val_bias tracked as "bias"
    K_c = 2
    embed_g = np.zeros((1, d), dtype=np.float32)
    embed_g[0, 1] = 1.0  # value x in slot 1
    val_bias = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)
    q_conv = np.zeros((H, D, K_c), dtype=np.float32)
    k_conv = np.zeros((H, D, K_c), dtype=np.float32)
    v_conv = np.zeros((H, D, K_c), dtype=np.float32)
    q_conv[:, :, -1] = 1.0
    k_conv[:, :, -1] = 1.0
    v_conv[:, :, -1] = 1.0
    ly_g = Layer(
        mixer="bgdn",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        q_conv=q_conv,
        k_conv=k_conv,
        v_conv=v_conv,
        a_read=np.zeros((H, d), dtype=np.float32),
        b_read=np.zeros((H, d), dtype=np.float32),
        A_log=np.full((H,), -2.0, dtype=np.float32),
        dt_bias=np.zeros((H,), dtype=np.float32),
    )
    # Make K 0.0 genuinely unrouted (Q 0.0 is dead) while Q 0.1 & K 0.1 are live so K 0.0 acts
    # via the delta-rule erasure/write WY tangent path at both B=8 and B=1!
    ly_g.k[0, 0, 0] = 3.0       # constant accumulator key reading val_bias!
    ly_g.ov[0, 0, 0, 0] = 3.0   # gate open
    ly_g.ov[0, 0, 1, 1] = 2.0   # V reads x
    ly_g.ov[0, 0, 2, 2] = 3.0   # writes to slot 2
    ly_g.ov[0, 1, 0, 0] = 2.0
    ly_g.ov[0, 1, 1, 0] = 1.0   # ballast channel so output_norm doesn't cancel single-channel sign
    ly_g.ov[0, 1, 2, 3] = 0.5
    ly_g.q[0, 1, 0] = 3.0
    ly_g.k[0, 1, 0] = 2.0
    reads_g = np.zeros((1, d), dtype=np.float32)
    reads_g[0, 2] = 4.0
    lst_g = Listing(
        arch="bgdn", n=n, readout="all", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=0, d=d, vocab=None, out=1,
        embed=embed_g, val_bias=val_bias, pos=None, layers=[ly_g], reads=reads_g, conv_size=K_c,
    )
    for B_test in (8, 1):
        xg = torch.randn((B_test, n), generator=torch.Generator().manual_seed(9))
        gg = trace_listing(
            lst_g, xg, scalar=True, min_edge=0.01, dtype=torch.float64,
        )
        k_route = [
            e for e in gg["edges"]
            if e["source"] == "L0 K 0.0" and e["target"] == "L0 OV 0.0" and e["side"] == "route"
        ]
        assert len(k_route) == 1 and k_route[0]["score"] > 0.0, f"B={B_test} unrouted K 0.0 collapsed: {gg['edges']}"
        bias_edges = [e for e in gg["edges"] if e["source"] == "bias"]
        assert len(bias_edges) > 0, "val_bias should appear as 'bias' source"


def test_exact_rmsnorm_readout_temperature_neuron_and_gate_radial_cancellation():
    """P1-4A/4B: Exact RMSNorm radial-projection Jacobian gives nonzero `'output'` edge to a
    `W_U`-nullspace temperature neuron AND cancels radial ballast edges into `g_pre`."""
    import numpy as np

    from tga_algzoo.analysis.unit_graph import trace_listing
    from tga_algzoo.etaoin.asm import Layer, Listing

    # Part A: W_U-nullspace temperature neuron gets nonzero "output" edge
    n, d, H, D, M, V = 2, 4, 1, 2, 2, 2
    embed = np.zeros((V, d), dtype=np.float32)
    embed[0, 0] = 1.0
    embed[1, 0] = -1.0
    embed[:, 1] = 1.5  # constant anchor
    ly = Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((M, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
    )
    # MLP 0 writes into slot 0 (inside W_U span)
    ly.mlp[0, 0, 1] = 2.0
    ly.mlp[0, 1, 0] = 2.0
    ly.mlp[0, 2, 0] = 2.0
    # MLP 1 writes ONLY into slot 2 (strictly orthogonal to W_U -> pure temperature/RMS cooling neuron!)
    ly.mlp[1, 0, 1] = 2.0
    ly.mlp[1, 1, 1] = 2.0
    ly.mlp[1, 2, 2] = 4.0

    reads = np.zeros((V, d), dtype=np.float32)
    reads[0, 0] = 3.0
    reads[1, 0] = -3.0
    lst_temp = Listing(
        arch="btga", n=n, readout="last", causal=False, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=V, out=V,
        embed=embed, pos=None, layers=[ly], reads=reads,
    )
    x_t = torch.tensor([[0, 0], [1, 1], [0, 1], [1, 0]], dtype=torch.long)
    g_t = trace_listing(lst_temp, x_t, min_edge=0.0, dtype=torch.float64)
    temp_out = [e for e in g_t["edges"] if e["source"] == "L0 MLP 1" and e["target"] == "output"]
    assert len(temp_out) == 1 and temp_out[0]["score"] > 0.0 and temp_out[0]["share"] > 0.05

    # Part B: Exact radial cancellation zeros a radial ballast writer into `g_pre`
    # Construct layer 0 where total residual entering layer 1 is strictly along `[1, 1, 0, 0]`:
    #   emb writes `[1, 0, 0, 0]`, L0 MLP 0 writes `[0, 1, 0, 0]`, L0 MLP 1 writes `[1, 1, 0, 0]` (purely radial!).
    #   L1 OV 0.0 gate reads `[1, 0, 0, 0]` (orthogonal to nothing, nonzero dot with `[1, 1, 0, 0]`).
    #   Under exact RMSNorm Jacobian, L0 MLP 1 is strictly radial to `r_1`, so its gate flow cancels to ~O(EPS)!
    embed_r = np.zeros((1, d), dtype=np.float32)
    embed_r[0, 0] = 2.0  # emb = [2, 0, 0, 0] for x = 1
    ly0_r = Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((M, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
    )
    # MLP 0 writes along slot 1 so emb + MLP 0 = [2, 2, 0, 0] (proportional to [1, 1, 0, 0])
    # At nr = [2, 0, 0, 0], gate=u=2.0 -> act = silu(2)*2 = 3.523188; scale W_d so act*W_d[1] == 2.0
    act_val = float(torch.nn.functional.silu(torch.tensor(2.0)) * 2.0)
    ly0_r.mlp[0, 0, 0] = 1.0
    ly0_r.mlp[0, 1, 0] = 1.0
    ly0_r.mlp[0, 2, 1] = 2.0 / act_val  # writes [0, 2, 0, 0]
    # MLP 1 writes strictly along [1, 1, 0, 0] -> exact radial direction of r_1!
    ly0_r.mlp[1, 0, 0] = 1.0
    ly0_r.mlp[1, 1, 0] = 1.0
    ly0_r.mlp[1, 2, 0] = 1.0
    ly0_r.mlp[1, 2, 1] = 1.0

    ly1_r = Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
    )
    ly1_r.ov[0, 0, 0, 0] = 1.5  # gate reads slot 0
    ly1_r.ov[0, 0, 1, 1] = 2.0  # value reads slot 1
    ly1_r.ov[0, 0, 2, 2] = 3.0  # writes to slot 2
    reads_r = np.zeros((1, d), dtype=np.float32)
    reads_r[0, 2] = 4.0
    lst_rad = Listing(
        arch="btga", n=2, readout="last", causal=False, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=None, out=1,
        embed=embed_r, pos=None, layers=[ly0_r, ly1_r], reads=reads_r,
    )
    x_r = torch.ones((4, 2), dtype=torch.float32)
    g_r = trace_listing(lst_rad, x_r, scalar=True, min_edge=0.0, dtype=torch.float64)
    gate_by_src = {
        e["source"]: e["score"]
        for e in g_r["edges"]
        if e["target"] == "L1 OV 0.0" and e["side"] == "gate"
    }
    assert gate_by_src.get("L0 MLP 0", 0.0) > 0.1
    assert gate_by_src.get("L0 MLP 1", 0.0) < 1e-5 * gate_by_src["L0 MLP 0"]


def test_bgdn_out_raw_grad_and_no_denominator_inflation():
    """P1-5 & P1-6: bGDN `output_norm` uses exact `out_raw_grad` (giving route edges to
    denominator-ballast OV channels); noise-only `Q -> OV`, budgeted residual edges, and
    `inject_resid` bridges do NOT inflate to `share = 1.0`; 1D `inject_resid` never slices `d`."""
    import numpy as np
    from tga_algzoo.etaoin.asm import Layer, Listing
    from tga_algzoo.analysis.relp import relp_attribution
    from tga_algzoo.analysis.unit_graph import trace_listing

    # Part A: bGDN denominator-ballast OV channel gets nonzero route edge via exact `out_raw_grad`
    n, d, H, D, K_c, V = 4, 4, 1, 2, 2, 4
    embed = np.eye(V, d, dtype=np.float32)
    q_conv = np.zeros((H, D, K_c), dtype=np.float32)
    k_conv = np.zeros((H, D, K_c), dtype=np.float32)
    v_conv = np.zeros((H, D, K_c), dtype=np.float32)
    q_conv[:, :, -1] = 1.0
    k_conv[:, :, -1] = 1.0
    v_conv[:, :, -1] = 1.0
    ly_g = Layer(
        mixer="bgdn",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        q_conv=q_conv, k_conv=k_conv, v_conv=v_conv,
        a_read=np.zeros((H, d), dtype=np.float32),
        b_read=np.zeros((H, d), dtype=np.float32),
        A_log=np.full((H,), -1.5, dtype=np.float32),
        dt_bias=np.zeros((H,), dtype=np.float32),
    )
    # Channel 0 writes to slot 1 (read by W_U, orthogonal to embed[0]); fires when token 0 appears
    ly_g.q[0, 0, 0] = 2.0
    ly_g.k[0, 0, 0] = 2.0
    ly_g.ov[0, 0, 0, 0] = 2.0
    ly_g.ov[0, 0, 1, 0] = 2.0
    ly_g.ov[0, 0, 2, 1] = 3.0
    # Channel 1 has closed output gate (`sig_g ~ 1e-13`) so `inv_rms_o * sig_g * ov_grad ~ 0`,
    # while `out_raw[1]` is O(1) at the same positions as channel 0 and modulates `output_norm` -> `out_raw_grad[1] != 0`!
    ly_g.q[0, 1, 0] = 2.0
    ly_g.k[0, 1, 2] = 2.0
    ly_g.ov[0, 1, 0, 0] = -30.0
    ly_g.ov[0, 1, 1, 2] = 2.5
    ly_g.ov[0, 1, 2, 3] = 2.0
    ly_g.B[0, 1, 1] = 1.0
    reads_g = np.zeros((2, d), dtype=np.float32)
    reads_g[0, 0] = 3.0
    reads_g[1, 1] = 3.0
    lst_g = Listing(
        arch="bgdn", n=n, readout="all", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=0, d=d, vocab=V, out=2,
        embed=embed, pos=None, layers=[ly_g], reads=reads_g, conv_size=K_c,
    )
    xg = torch.tensor([[2, 0, 2, 0], [0, 2, 0, 2], [2, 2, 0, 0], [0, 0, 2, 0]], dtype=torch.long)
    gg = trace_listing(lst_g, xg, min_edge=0.01, dtype=torch.float64)
    ballast_route = [
        e for e in gg["edges"]
        if e["source"] == "L0 Q 0.1" and e["target"] == "L0 OV 0.1" and e["side"] == "route"
    ]
    assert len(ballast_route) == 1 and ballast_route[0]["score"] > 1e-3

    # Part B: Noise-only Q -> OV route edge must NOT inflate 1e-10 / 1e-10 to share = 1.0
    ly_n = Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((0, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
    )
    ly_n.q[0, 0, 0] = 1e-5   # tiny noise query -> virtually uniform attention
    ly_n.k[0, 0, 1] = 1e-5
    ly_n.gamma[0, 0] = 1e-4  # keeps QK score ~1e-9 so routing is pure noise vs V/gate
    ly_n.ov[0, 0, 0, 0] = 3.0
    ly_n.ov[0, 0, 1, 1] = 3.0
    ly_n.ov[0, 0, 2, 2] = 4.0
    reads_n = np.zeros((2, d), dtype=np.float32)
    reads_n[0, 2] = 4.0
    reads_n[1, 3] = 4.0
    lst_n = Listing(
        arch="btga", n=n, readout="last", causal=False, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=0, d=d, vocab=V, out=2,
        embed=embed, pos=None, layers=[ly_n], reads=reads_n,
    )
    g_n = trace_listing(lst_n, xg, min_edge=0.01, dtype=torch.float64)
    spurious_route = [e for e in g_n["edges"] if e["side"] == "route" and e["target"] == "L0 OV 0.0"]
    assert spurious_route == [], f"noise-only Q->OV should be gated out, got {spurious_route}"

    # Part C: Budgeted residual edges & inject_resid bridges must NOT inflate a 5% writer to share = 1.0
    ly0_b = Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
    )
    # MLP 0 contributes ~5% of slot 2, MLP 1 contributes ~95% of slot 2
    ly0_b.mlp[0, 0, 0] = 2.0
    ly0_b.mlp[0, 1, 0] = 2.0
    ly0_b.mlp[0, 2, 2] = 0.25
    ly0_b.mlp[1, 0, 0] = 2.0
    ly0_b.mlp[1, 1, 0] = 2.0
    ly0_b.mlp[1, 2, 2] = 4.75
    ly1_b = Layer(
        mixer="btga",
        q=np.zeros((H, D, d), dtype=np.float32),
        k=np.zeros((H, D, d), dtype=np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=np.zeros((H, D, 3, d), dtype=np.float32),
        mlp=np.zeros((2, 3, d), dtype=np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
    )
    ly1_b.mlp[0, 0, 1] = 2.0
    ly1_b.mlp[0, 1, 2] = 3.0
    ly1_b.mlp[0, 2, 3] = 3.0
    reads_b = np.zeros((1, d), dtype=np.float32)
    reads_b[0, 3] = 4.0
    embed_b = np.zeros((1, d), dtype=np.float32)
    embed_b[0, 0] = 1.0
    embed_b[0, 1] = 1.0
    lst_b = Listing(
        arch="btga", n=3, readout="last", causal=False, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=2, d=d, vocab=None, out=1,
        embed=embed_b, pos=None, layers=[ly0_b, ly1_b], reads=reads_b,
    )
    xb = torch.ones((4, 3), dtype=torch.float32) + 0.2 * torch.randn((4, 3), generator=torch.Generator().manual_seed(3))
    # Force budget=0 for mlp except explicitly including L0 MLP 0 & L1 MLP 0 (dropping the 95% writer L0 MLP 1!)
    g_bud = trace_listing(
        lst_b, xb, scalar=True, min_edge=0.0,
        unit_budget={"mlp": 0}, include_units={"L0 MLP 0", "L1 MLP 0"},
        dtype=torch.float64,
    )
    e_weak = [e for e in g_bud["edges"] if e["source"] == "L0 MLP 0" and e["target"] == "L1 MLP 0" and e["side"] == "up"]
    assert len(e_weak) == 1 and e_weak[0]["share"] < 0.15, f"budgeted weak writer inflated: {e_weak}"

    # 1D `(d,)` inject_resid when `B == d == 4` with microbatching must NOT slice channel dim `d` AND must enter denom!
    bridge_1d = torch.tensor([0.0, 0.0, 20.0, 0.0], dtype=torch.float64)
    sc_mb = relp_attribution(lst_b, xb, scalar=True, dtype=torch.float64, microbatch=2, inject_resid={(0, "mlp"): bridge_1d})
    assert np.isfinite(sc_mb["mlp"]).all()
    g_br = trace_listing(lst_b, xb, scalar=True, min_edge=0.0, dtype=torch.float64, inject_resid={(0, "mlp"): bridge_1d})
    e_with_br = [e for e in g_br["edges"] if e["source"] == "L0 MLP 0" and e["target"] == "L1 MLP 0" and e["side"] == "up"]
    assert len(e_with_br) == 1 and e_with_br[0]["share"] < 0.05


def test_simplify_threads_inject_resid_and_streaming_tail_agg_tiny_fp64(monkeypatch):
    """P2-8, P2-10, P2-11: `simplify.simplify` threads `ev.inject_resid` into every `relp_attribution`
    call (including 1D bridges under Block AttnRes), and `_StreamingTailAgg` has zero `1e-30` bias."""
    import numpy as np
    from tga_algzoo.etaoin import simplify as simplify_mod
    from tga_algzoo.etaoin.asm import Layer, Listing
    from tga_algzoo.analysis.relp import _StreamingTailAgg, _tail_agg

    # 1. Verify `_StreamingTailAgg` matches `_tail_agg` at tiny fp64 values (`1e-50`)
    tiny = torch.tensor([1e-50, 2e-50, 3e-50, 4e-50, 5e-50, 6e-50], dtype=torch.float64).unsqueeze(-1)
    ref = _tail_agg(tiny)
    agg = _StreamingTailAgg(tiny.shape[0])
    agg.update(tiny[:3])
    agg.update(tiny[3:])
    got = agg.finalize()
    assert np.allclose(got, ref, rtol=1e-12, atol=0.0), f"tiny fp64 bias: got={got}, ref={ref}"

    # 2. Verify `simplify.simplify` passes `inject_resid` to `relp_attribution` with a 1D bridge under Block AttnRes
    rng = np.random.default_rng(77)
    n, d, H, D, M, V = 4, 8, 1, 4, 2, 4
    ly = Layer(
        mixer="btga",
        q=(rng.standard_normal((H, D, d)) * 0.4).astype(np.float32),
        k=(rng.standard_normal((H, D, d)) * 0.4).astype(np.float32),
        B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
        ov=(rng.standard_normal((H, D, 3, d)) * 0.4).astype(np.float32),
        mlp=(rng.standard_normal((M, 3, d)) * 0.4).astype(np.float32),
        gamma=np.ones((H, D), dtype=np.float32),
        mlp_router=(
            (rng.standard_normal(d) * 0.5).astype(np.float32),
            np.zeros(2, dtype=np.float32),
        ),
    )
    lst = Listing(
        arch="btga", n=n, readout="all", causal=True, pos_embed=False,
        heads=H, head_dim=D, mlp_dim=M, d=d, vocab=V, out=V,
        embed=(rng.standard_normal((V, d)) * 0.6).astype(np.float32),
        pos=None, layers=[ly],
        reads=(rng.standard_normal((V, d)) * 0.6).astype(np.float32),
        routing_block_size=1,
        readout_router=(
            (rng.standard_normal(d) * 0.5).astype(np.float32),
            np.zeros(2, dtype=np.float32),
        ),
    )
    x = torch.randint(0, V, (8, n), generator=torch.Generator().manual_seed(13))
    bridge_1d = torch.full((d,), 0.25, dtype=torch.float32)

    seen_injects: list[dict | None] = []
    orig_relp_attr = simplify_mod.relp_attribution

    def _spy_relp(*args, **kwargs):
        seen_injects.append(kwargs.get("inject_resid"))
        return orig_relp_attr(*args, **kwargs)

    monkeypatch.setattr(simplify_mod, "relp_attribution", _spy_relp)
    simplify_mod.simplify(
        lst, x, max_kl=0.2, max_tail_kl=1.0, max_rounds=1,
        device="cpu", dtype=torch.float32,
        inject_resid={(0, "mlp"): bridge_1d},
    )
    assert len(seen_injects) >= 1
    assert all(inj is not None and (0, "mlp") in inj for inj in seen_injects), f"missing inject_resid: {seen_injects}"


def test_route_bank_exact_mechanistic_edges_and_trace_trim():
    """P1-1 & P2-2: Outgoing `route_bank` edges use exact centered `Δr_router` push (not `r_imp * t_frac`)
    and `relp_trace` drops full `[N_src, B, T, d]` `rv_bank` tensors in favor of compact `dr_router`/`rv_dot_g`."""
    import numpy as np
    from tga_algzoo.etaoin.asm import EPS, Layer, Listing, reframe
    from tga_algzoo.analysis.relp import _tail_agg
    from tga_algzoo.analysis.unit_graph import trace_listing

    n, d, H, D, M, V = 4, 4, 1, 2, 2, 4
    # Constant-norm token embeddings so bank 0 and bank 1 agree identically on dim 0
    # while differing strongly on dims 1 and 3.
    embed = np.array(
        [
            [1.0,  1.0, 1.0, 0.0],
            [1.0, -1.0, 1.0, 0.0],
            [1.0,  1.0, 1.0, 0.0],
            [1.0, -1.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    # L0's mlp_router is uniform [0.5, 0.5] over [embed, 0] -> r_mlp = 0.5 * embed.
    inv_rms_m = 1.0 / float(np.sqrt((3.0 / (4.0 * float(d))) + EPS))
    x_c = 0.5 * inv_rms_m
    act_c = float(torch.nn.functional.silu(torch.tensor(x_c, dtype=torch.float64)) * x_c)

    def _mk_listing(q_scale: float) -> Listing:
        ly0 = Layer(
            mixer="btga",
            q=np.zeros((H, D, d), dtype=np.float64),
            k=np.zeros((H, D, d), dtype=np.float64),
            B=np.broadcast_to(np.eye(D, dtype=np.float64), (H, D, D)).copy(),
            ov=np.zeros((H, D, 3, d), dtype=np.float64),
            mlp=np.zeros((M, 3, d), dtype=np.float64),
            gamma=np.ones((H, D), dtype=np.float64),
            mlp_router=None,
        )
        # L0 MLP 0 writes exact `[1.0, 0, 0, 0]` for every token -> bank 1[..., 0] == bank 0[..., 0] == 1.0
        ly0.mlp[0, 0, 2] = 1.0
        ly0.mlp[0, 1, 2] = 1.0
        ly0.mlp[0, 2, 0] = 1.0 / act_c
        # L0 MLP 1 writes token-varying signal into dim 3 (orthogonal to dim 0)
        ly0.mlp[1, 0, 2] = 1.0
        ly0.mlp[1, 1, 1] = 1.5
        ly0.mlp[1, 2, 3] = 1.2

        ly1 = Layer(
            mixer="btga",
            q=np.zeros((H, D, d), dtype=np.float64),
            k=np.zeros((H, D, d), dtype=np.float64),
            B=np.broadcast_to(np.eye(D, dtype=np.float64), (H, D, D)).copy(),
            ov=np.zeros((H, D, 3, d), dtype=np.float64),
            mlp=np.zeros((M, 3, d), dtype=np.float64),
            gamma=np.ones((H, D), dtype=np.float64),
            attn_router=(
                np.array([0.0, 2.5 * q_scale, 0.0, 1.5 * q_scale], dtype=np.float64),
                np.zeros(2, dtype=np.float64),
            ),
            mlp_router=(
                np.array([0.0, 0.0, 0.0, q_scale], dtype=np.float64),
                np.zeros(3, dtype=np.float64),
            ),
        )
        # L1 OV 0.0 reads ONLY dim 0 (via v, constant gate=0) -> strictly orthogonal to Δr_router!
        ly1.ov[0, 0, 1, 0] = 2.0
        ly1.ov[0, 0, 2, 2] = 2.5
        # L1 OV 0.1 reads dim 1 (where bank 0 != bank 1) via both v and gate -> live non-orthogonal target!
        ly1.ov[0, 1, 0, 1] = 1.5
        ly1.ov[0, 1, 1, 1] = 2.0
        ly1.ov[0, 1, 2, 3] = 2.5

        reads = np.zeros((2, d), dtype=np.float64)
        reads[0, 2] = 2.5
        reads[0, 3] = 2.0
        reads[1, 2] = -1.5
        reads[1, 3] = -2.0
        return Listing(
            arch="btga", n=n, readout="all", causal=True, pos_embed=False,
            heads=H, head_dim=D, mlp_dim=M, d=d, vocab=V, out=2,
            embed=embed, pos=None, layers=[ly0, ly1], reads=reads,
            routing_block_size=1,
            readout_router=(
                np.array([0.0, 2.0 * q_scale, 1.0 * q_scale, 2.0 * q_scale], dtype=np.float64),
                np.zeros(3, dtype=np.float64),
            ),
        )

    x = torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0], [0, 0, 1, 1], [1, 1, 0, 0]], dtype=torch.long)

    # 1. Near-dead router (`q = 1e-8`) emits NO phantom `share=1.0` `route_bank` edge + trace drops `rv_bank`
    lst_dead = _mk_listing(1e-8)
    g_dead, tr_dead = trace_listing(
        lst_dead, x, min_edge=0.01, include_routers=True, dtype=torch.float64, return_trace=True
    )
    assert [e for e in g_dead["edges"] if e["side"] == "route_bank"] == []
    assert "readout_rv_bank" not in tr_dead
    assert "attn_rv_bank" not in tr_dead["layers"][1]
    assert "mlp_rv_bank" not in tr_dead["layers"][0]
    assert tr_dead["readout_dr_router"].shape == (x.shape[0], n, d)
    assert tr_dead["readout_rv_dot_g"].shape == (3, x.shape[0], n)

    # 2. Orthogonal target (`L1 OV 0.0`) gets 0.0 `route_bank` edge; non-orthogonal target (`L1 OV 0.1`)
    #    gets exact Q-rotation-invariant & width-scale-invariant `route_bank` edge + first-order conservation.
    lst_live = _mk_listing(1.0)
    g_live, tr_live = trace_listing(
        lst_live, x, min_edge=0.0, include_routers=True, dtype=torch.float64, return_trace=True
    )
    rb_l1 = {
        e["target"]: (e["score"], e["share"])
        for e in g_live["edges"]
        if e["side"] == "route_bank" and e["source"] == "L1 attn_router"
    }
    assert rb_l1.get("L1 OV 0.0", (0.0, 0.0))[0] < 1e-12, f"orthogonal target leaked: {rb_l1}"
    assert "L1 OV 0.1" in rb_l1 and rb_l1["L1 OV 0.1"][0] > 1e-3 and rb_l1["L1 OV 0.1"][1] > 0.05

    # Exact first-order conservation at readout_router -> output:
    # sum_k w_cent[k] * dL/dw_k == (Δr_router · g_r_out)
    rb_ro = [
        e for e in g_live["edges"]
        if e["side"] == "route_bank" and e["source"] == "readout_router" and e["target"] == "output"
    ]
    assert len(rb_ro) == 1
    rw_ro = tr_live["readout_rw"].to(torch.float64)
    w_cent_ro = rw_ro - rw_ro.mean(dim=(1, 2), keepdim=True)
    cons_flow = (w_cent_ro * tr_live["readout_rw_grad"].to(torch.float64)).sum(dim=0)
    cons_sc = float(_tail_agg(cons_flow.abs().sum(dim=1)))
    assert rb_ro[0]["score"] == pytest.approx(cons_sc, rel=1e-10, abs=1e-12)

    # Q-rotation invariance of `route_bank` score & share
    Q, _ = np.linalg.qr(np.random.default_rng(42).standard_normal((d, d)))
    g_rot = trace_listing(
        reframe(lst_live, Q), x, min_edge=0.0, include_routers=True, dtype=torch.float64
    )
    rb_l1_rot = {
        e["target"]: (e["score"], e["share"])
        for e in g_rot["edges"]
        if e["side"] == "route_bank" and e["source"] == "L1 attn_router"
    }
    assert rb_l1_rot.get("L1 OV 0.0", (0.0, 0.0))[0] < 1e-6
    assert rb_l1_rot["L1 OV 0.1"][0] == pytest.approx(rb_l1["L1 OV 0.1"][0], rel=1e-5, abs=1e-8)
    assert rb_l1_rot["L1 OV 0.1"][1] == pytest.approx(rb_l1["L1 OV 0.1"][1], rel=1e-5, abs=1e-8)

    # Width-scale invariance of `route_bank` share (scaling W_U scales score linearly and leaves share invariant)
    lst_scaled = _mk_listing(1.0)
    lst_scaled.reads = lst_scaled.reads * 3.7
    g_scaled = trace_listing(lst_scaled, x, min_edge=0.0, include_routers=True, dtype=torch.float64)
    rb_l1_sc = {
        e["target"]: (e["score"], e["share"])
        for e in g_scaled["edges"]
        if e["side"] == "route_bank" and e["source"] == "L1 attn_router"
    }
    assert rb_l1_sc["L1 OV 0.1"][1] == pytest.approx(rb_l1["L1 OV 0.1"][1], rel=1e-6, abs=1e-10)

    # 3. `target_site` zooid targeting L0 output does NOT emit bogus edges to dead downstream L1 units or output
    z_dir = torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float64)
    g_z = trace_listing(
        lst_live, x, min_edge=0.0, include_routers=True, target_site=(0, 2, z_dir), dtype=torch.float64
    )
    assert g_z["router_importance"]["L1 attn_router"]["relp"] > 0.0
    bad_z = [
        e for e in g_z["edges"]
        if e["side"] == "route_bank" and e["source"] in ("L1 attn_router", "L1 mlp_router", "readout_router")
    ]
    assert bad_z == [], f"dead downstream zooid targets got bogus route_bank edges: {bad_z}"


def test_bgdn_qk_l2_norm_denominator_ballast_relp():
    """P1-2: `bGDN` Q/K L2-norm denominator-ballast channels (`B_0 = I`, partner key/query zero)
    get exact pre-norm RelP `|a_0 * dL/da_0|` in both single-batch and microbatched `relp_attribution`."""
    import numpy as np
    from tga_algzoo.etaoin.asm import EPS, Layer, Listing
    from sprout.gdn_ops import causal_depthwise_conv, gdn_decay, gdn_recurrence
    from tga_algzoo.analysis.relp import _exact_norm, _relp_silu, _tail_agg, relp_attribution

    d, H, D, K_c, V = 4, 1, 2, 2, 4
    embed = np.array(
        [
            [1.0, 0.0, 0.8, 0.0],
            [0.8, 1.2, 0.6, 0.0],
            [0.9, 0.0, 1.1, 0.0],
            [0.7, 1.0, 0.5, 0.0],
        ],
        dtype=np.float32,
    )

    def _mk_bgdn(n: int, *, ballast: str) -> Listing:
        q_conv = np.zeros((H, D, K_c), dtype=np.float32)
        k_conv = np.zeros((H, D, K_c), dtype=np.float32)
        v_conv = np.zeros((H, D, K_c), dtype=np.float32)
        q_conv[:, :, -1] = 1.0
        k_conv[:, :, -1] = 1.0
        v_conv[:, :, -1] = 1.0
        ly = Layer(
            mixer="bgdn",
            q=np.zeros((H, D, d), dtype=np.float32),
            k=np.zeros((H, D, d), dtype=np.float32),
            B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
            ov=np.zeros((H, D, 3, d), dtype=np.float32),
            mlp=np.zeros((0, 3, d), dtype=np.float32),
            q_conv=q_conv, k_conv=k_conv, v_conv=v_conv,
            a_read=np.zeros((H, d), dtype=np.float32),
            b_read=np.zeros((H, d), dtype=np.float32),
            A_log=np.full((H,), -1.5, dtype=np.float32),
            dt_bias=np.zeros((H,), dtype=np.float32),
        )
        # Channel 1 is the live signal channel; channel 0 is pure denominator ballast.
        ly.q[0, 1, 0] = 2.0
        ly.k[0, 1, 0] = 2.0
        ly.ov[0, 1, 0, 0] = 1.5
        ly.ov[0, 1, 2, 3] = 3.0
        if ballast == "q":
            # Small v so `output_norm` radial derivative (through EPS) is O(1) while k[0, 0] == 0 identically!
            ly.ov[0, 1, 1, 2] = 0.004
            ly.q[0, 0, 1] = 2.5
            ly.q[0, 0, 2] = 1.8
        else:
            # At T=2, token 0/2 have dim 1 == 0 (so S_0[0,:] == 0) while token 1/3 have dim 1 > 0
            # (so k_1[0] acts as pure denominator ballast on k_1[1]'s nonlinear delta-rule update; q[0,0]==0)!
            ly.ov[0, 1, 1, 2] = 2.0
            ly.ov[0, 0, 1, 0] = 1.5
            ly.ov[0, 0, 2, 2] = 1.0
            ly.k[0, 0, 1] = 2.5
        reads = np.zeros((1, d), dtype=np.float32)
        reads[0, 3] = 4.0
        return Listing(
            arch="bgdn", n=n, readout="all", causal=True, pos_embed=False,
            heads=H, head_dim=D, mlp_dim=0, d=d, vocab=V, out=1,
            embed=embed, pos=None, layers=[ly], reads=reads, conv_size=K_c,
            routing_block_size=0,
        )

    def _exact_pre_norm_relp(lst: Listing, x_in: torch.Tensor) -> tuple[float, float]:
        ly = lst.layers[0]
        T_ = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64)
        B_n, T_n = x_in.shape
        r = T_(lst.embed)[x_in].requires_grad_(True)
        inv_rms = torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + EPS).detach()
        nr = r * inv_rms
        nr_s = _exact_norm(r)
        W_all = T_(np.concatenate([ly.q.reshape(D, d), ly.k.reshape(D, d), ly.ov[:, :, 1].reshape(D, d), ly.a_read, ly.b_read], axis=0))
        W_g = T_(ly.ov[:, :, 0].reshape(D, d))
        qkv_conv = T_(np.concatenate([ly.q_conv.reshape(D, K_c), ly.k_conv.reshape(D, K_c), ly.v_conv.reshape(D, K_c)], axis=0))
        qkv_pre = causal_depthwise_conv(nr @ W_all[: 3 * D].T, qkv_conv)
        q_act, k_act, v_act = _relp_silu(qkv_pre).split(D, dim=-1)
        q_act = q_act.reshape(B_n, T_n, H, D)
        k_act = k_act.reshape(B_n, T_n, H, D)
        v_act = v_act.reshape(B_n, T_n, H, D)
        q_act.retain_grad()
        k_act.retain_grad()
        q_n = q_act * torch.rsqrt(q_act.square().sum(dim=-1, keepdim=True) + EPS)
        k_n = k_act * torch.rsqrt(k_act.square().sum(dim=-1, keepdim=True) + EPS)
        q_n.retain_grad()
        k_n.retain_grad()
        raw_a, raw_b = (nr_s @ W_all[3 * D :].T).split((H, H), dim=-1)
        decay = gdn_decay(raw_a, T_(ly.A_log), T_(ly.dt_bias))
        out_raw, _ = gdn_recurrence(
            q_n.transpose(1, 2) * (D ** -0.5),
            k_n.transpose(1, 2),
            v_act.transpose(1, 2),
            decay.exp().transpose(1, 2),
            (2.0 * torch.sigmoid(raw_b)).transpose(1, 2),
            decay_h=decay.transpose(1, 2),
            b_logits=raw_b,
            last_only=False,
        )
        o = torch.nn.functional.rms_norm(out_raw, (D,), None, EPS)
        act_ov = o.reshape(B_n, T_n, D) * torch.sigmoid(nr_s @ W_g.T)
        r_out = 0.5 * (r + act_ov @ T_(ly.ov[:, :, 2].reshape(D, d)))
        loss = (_exact_norm(r_out) @ T_(lst.reads)[0]).sum()
        loss.backward()
        assert float((q_n.detach() * q_n.grad.detach())[..., 0].abs().max()) < 1e-14 or float((k_n.detach() * k_n.grad.detach())[..., 0].abs().max()) < 1e-14
        q_ref = float(_tail_agg((q_act.detach() * q_act.grad.detach()).abs().sum(dim=1))[0, 0])
        k_ref = float(_tail_agg((k_act.detach() * k_act.grad.detach()).abs().sum(dim=1))[0, 0])
        return q_ref, k_ref

    # 1. Q denominator-ballast channel (T=4, B=6, single-batch & microbatched)
    lst_q = _mk_bgdn(4, ballast="q")
    x_q = torch.tensor(
        [[0, 2, 1, 0], [2, 0, 2, 1], [1, 2, 0, 2], [0, 1, 2, 0], [2, 1, 0, 1], [1, 0, 2, 2]],
        dtype=torch.long,
    )
    q_ref, _ = _exact_pre_norm_relp(lst_q, x_q)
    assert q_ref > 1e-3
    sc_q_single = relp_attribution(lst_q, x_q, scalar=True, dtype=torch.float64)
    sc_q_mb = relp_attribution(lst_q, x_q, scalar=True, dtype=torch.float64, microbatch=2)
    assert sc_q_single["q"][0, 0, 0] == pytest.approx(q_ref, rel=1e-10, abs=1e-12)
    assert sc_q_mb["q"][0, 0, 0] == pytest.approx(q_ref, rel=1e-10, abs=1e-12)

    # 2. K denominator-ballast channel (T=2, B=6, single-batch & microbatched)
    lst_k = _mk_bgdn(2, ballast="k")
    x_k = torch.tensor([[0, 1], [2, 3], [0, 3], [2, 1], [0, 1], [2, 3]], dtype=torch.long)
    _, k_ref = _exact_pre_norm_relp(lst_k, x_k)
    assert k_ref > 1e-2
    sc_k_single = relp_attribution(lst_k, x_k, scalar=True, dtype=torch.float64)
    sc_k_mb = relp_attribution(lst_k, x_k, scalar=True, dtype=torch.float64, microbatch=2)
    assert sc_k_single["k"][0, 0, 0] == pytest.approx(k_ref, rel=1e-10, abs=1e-12)
    assert sc_k_mb["k"][0, 0, 0] == pytest.approx(k_ref, rel=1e-10, abs=1e-12)


def test_budgeted_bgdn_k_has_q_and_tot_r_no_spurious_edges_or_inflation():
    """Budgeting out a live Q wired to K does not emit spurious K->OV edges or double-count `tot_r`,
    and budgeting out a truly-unrouted live K still keeps it in `tot_r`."""
    import numpy as np

    from tga_algzoo.analysis.unit_graph import trace_listing
    from tga_algzoo.etaoin.asm import Layer, Listing

    n, d, H, D, K_c = 4, 4, 1, 2, 2
    embed = np.zeros((1, d), dtype=np.float32)
    embed[0, 1] = 1.0
    val_bias = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)
    conv_id = np.zeros((H, D, K_c), dtype=np.float32)
    conv_id[:, :, -1] = 1.0
    reads = np.zeros((1, d), dtype=np.float32)
    reads[0, 2] = 4.0

    def _mk(q0_live: bool) -> Listing:
        ly = Layer(
            mixer="bgdn",
            q=np.zeros((H, D, d), dtype=np.float32),
            k=np.zeros((H, D, d), dtype=np.float32),
            B=np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy(),
            ov=np.zeros((H, D, 3, d), dtype=np.float32),
            mlp=np.zeros((0, 3, d), dtype=np.float32),
            q_conv=conv_id.copy(),
            k_conv=conv_id.copy(),
            v_conv=conv_id.copy(),
            a_read=np.zeros((H, d), dtype=np.float32),
            b_read=np.zeros((H, d), dtype=np.float32),
            A_log=np.full((H,), -2.0, dtype=np.float32),
            dt_bias=np.zeros((H,), dtype=np.float32),
        )
        if q0_live:
            ly.q[0, 0, 0] = 3.0
        ly.k[0, 0, 0] = 3.0
        ly.q[0, 1, 0] = 3.0
        ly.k[0, 1, 0] = 2.0
        ly.ov[0, 0, 0, 0] = 3.0
        ly.ov[0, 0, 1, 1] = 2.0
        ly.ov[0, 0, 2, 2] = 3.0
        ly.ov[0, 1, 0, 0] = 2.0
        ly.ov[0, 1, 1, 0] = 1.0
        ly.ov[0, 1, 2, 3] = 0.5
        return Listing(
            arch="bgdn", n=n, readout="all", causal=True, pos_embed=False,
            heads=H, head_dim=D, mlp_dim=0, d=d, vocab=None, out=1,
            embed=embed, val_bias=val_bias, pos=None, layers=[ly], reads=reads, conv_size=K_c,
        )

    x = torch.randn((8, n), generator=torch.Generator().manual_seed(9))

    # 1. Q 0.0 is live and wired to K 0.0: budgeting out Q must NOT emit a spurious K 0.0 -> OV route edge!
    lst_routed = _mk(q0_live=True)
    g_bud_q = trace_listing(lst_routed, x, scalar=True, min_edge=0.01, unit_budget={"q": 0}, dtype=torch.float64)
    spurious = [e for e in g_bud_q["edges"] if e["source"] == "L0 K 0.0" and e["side"] == "route"]
    assert spurious == [], f"Unexpected spurious K->OV route edge when Q 0.0 is live: {spurious}"

    # 2. K 0.0 is truly unrouted (Q 0.0 dead): budgeting out K keeps K 0.0 in `tot_r` so Q 0.1 share is uninflated!
    lst_unrouted = _mk(q0_live=False)
    g_full = trace_listing(lst_unrouted, x, scalar=True, min_edge=0.01, dtype=torch.float64)
    g_bud_k = trace_listing(lst_unrouted, x, scalar=True, min_edge=0.01, unit_budget={"k": 0}, dtype=torch.float64)
    sh_full = next(
        e["share"] for e in g_full["edges"]
        if e["source"] == "L0 Q 0.1" and e["target"] == "L0 OV 0.0" and e["side"] == "route"
    )
    sh_bud_k = next(
        e["share"] for e in g_bud_k["edges"]
        if e["source"] == "L0 Q 0.1" and e["target"] == "L0 OV 0.0" and e["side"] == "route"
    )
    assert sh_bud_k == pytest.approx(sh_full, rel=1e-10, abs=1e-12)


def test_relp_and_unit_graph_bf16_fp16_stability():
    """`relp_attribution` and `trace_listing` stay finite in FP16/BF16 even when `|r| > 300`."""
    import numpy as np

    from tga_algzoo.analysis.relp import relp_attribution
    from tga_algzoo.analysis.unit_graph import trace_listing
    from tga_algzoo.etaoin import asm
    from tga_algzoo.models import ModelConfig, build_model

    for arch in ("btga", "bgdn"):
        cfg = ModelConfig(
            task="hist" if arch == "btga" else "induction",
            seq_len=6, arch=arch, d_model=8, n_layers=2, n_heads=2, mlp_dim=12,
            causal=(arch == "bgdn"), pos_embed=(arch == "btga"), input_range=6, readout="all",
        )
        lst = asm.disassemble(build_model(cfg, seed=5), np.eye(cfg.d_model, dtype=np.float32))
        # Scale embeddings to |r| ~ 400 (where FP16 r.pow(2) overflows 65504!)
        lst.embed = lst.embed * 400.0
        x = torch.randint(0, 6, (4, 6), generator=torch.Generator().manual_seed(3))
        for dt in (torch.float16, torch.bfloat16):
            sc = relp_attribution(lst, x, dtype=dt, device="cpu")
            for k_name, arr in sc.items():
                assert np.isfinite(arr).all(), f"{arch} {dt} {k_name} had non-finite RelP scores"
            g = trace_listing(lst, x, min_edge=0.02, dtype=dt, device="cpu")
            assert len(g["edges"]) > 0
            for e in g["edges"]:
                assert np.isfinite(e["share"]) and np.isfinite(e["score"])


def test_relp_tail_agg_overflow_negative_and_nan():
    """`_tail_agg_tensor` and `_StreamingTailAgg` handle overflow, underflow, negatives, and NaN."""
    from tga_algzoo.analysis.relp import _StreamingTailAgg, _tail_agg_tensor

    # Large finite values that overflow float32 pow(2), subnormal values, and negative values
    pb = torch.tensor(
        [
            [1e30, 1e-25, -1e30, float("nan"), float("inf")],
            [1e30, 1e-25, -1e30, 1.0, 1.0],
            [1e30, 1e-25, -1e30, 2.0, 2.0],
            [1e30, 1e-25, -1e30, 3.0, 3.0],
            [1e30, 1e-25, -1e30, 4.0, 4.0],
            [1e30, 1e-25, -1e30, 5.0, 5.0],
        ],
        dtype=torch.float32,
    )
    out = _tail_agg_tensor(pb)
    assert out[0].item() == pytest.approx(1.5e30, rel=1e-5)
    assert out[1].item() == pytest.approx(1.5e-25, rel=1e-5)
    assert out[2].item() == pytest.approx(1.5e30, rel=1e-5)
    assert torch.isnan(out[3])
    assert torch.isinf(out[4]) and out[4].item() > 0

    agg = _StreamingTailAgg(pb.shape[0])
    agg.update(pb[:3])
    agg.update(pb[3:])
    out_s = agg.finalize_tensor()
    assert out_s[0].item() == pytest.approx(1.5e30, rel=1e-5)
    assert out_s[1].item() == pytest.approx(1.5e-25, rel=1e-5)
    assert out_s[2].item() == pytest.approx(1.5e30, rel=1e-5)
    assert torch.isnan(out_s[3])
    assert torch.isinf(out_s[4]) and out_s[4].item() > 0


def test_relp_tail_agg_large_fp32_fp64_and_multi_inf():
    """`_tail_agg_tensor` and `_StreamingTailAgg` avoid intermediate `sqrt(B_chunk) * c_max` overflow
    in float32, scale float64 overflow/underflow cleanly, and preserve `+inf`/`nan` with multiple `±inf`."""
    from tga_algzoo.analysis.relp import _StreamingTailAgg, _tail_agg_tensor

    # 1. float32 where sqrt(B_chunk) * c_max = 8 * 5e37 = 4e38 > FLT_MAX (3.4e38)
    big_f32 = torch.full((64, 2), 5e37, dtype=torch.float32)
    out_f32 = _tail_agg_tensor(big_f32)
    assert torch.isfinite(out_f32).all()
    assert out_f32[0].item() == pytest.approx(7.5e37, rel=1e-5)
    assert out_f32[1].item() == pytest.approx(7.5e37, rel=1e-5)

    for splits in ((64,), (32, 32), (16, 48)):
        agg = _StreamingTailAgg(big_f32.shape[0])
        off = 0
        for sz in splits:
            agg.update(big_f32[off : off + sz])
            off += sz
        got = agg.finalize_tensor()
        assert torch.isfinite(got).all(), f"overflow on splits={splits}: {got}"
        assert got[0].item() == pytest.approx(7.5e37, rel=1e-5)
        assert got[1].item() == pytest.approx(7.5e37, rel=1e-5)

    # 2. float64 overflow (`1e200`) and underflow (`1e-200`) for both k=1 (B=10) and k=0 (B=4)
    for val, B_n, mult in ((1e200, 10, 1.5), (1e-200, 10, 1.5), (1e200, 4, 1.0), (1e-200, 4, 1.0)):
        t64 = torch.full((B_n, 2), val, dtype=torch.float64)
        exp = mult * val
        out64 = _tail_agg_tensor(t64)
        assert torch.isfinite(out64).all()
        assert out64[0].item() == pytest.approx(exp, rel=1e-12)
        assert out64[1].item() == pytest.approx(exp, rel=1e-12)

        agg64 = _StreamingTailAgg(B_n)
        agg64.update(t64[: B_n // 2])
        agg64.update(t64[B_n // 2 :])
        got64 = agg64.finalize_tensor()
        assert torch.isfinite(got64).all()
        assert got64[0].item() == pytest.approx(exp, rel=1e-12)
        assert got64[1].item() == pytest.approx(exp, rel=1e-12)

    # 3. Multiple `±inf` entries (`[+inf, +inf]`, `[-inf, -inf]`) return `+inf`, and `[+inf, nan]` returns `nan`
    for dt in (torch.float32, torch.float64):
        for rows in (
            [[float("inf"), float("-inf"), float("inf")], [float("inf"), float("-inf"), float("nan")]],
            [
                [float("inf"), float("-inf"), float("inf")],
                [float("inf"), float("-inf"), float("nan")],
                [1.0, 1.0, 1.0],
                [2.0, 2.0, 2.0],
                [3.0, 3.0, 3.0],
                [4.0, 4.0, 4.0],
            ],
        ):
            pb_inf = torch.tensor(rows, dtype=dt)
            out_inf = _tail_agg_tensor(pb_inf)
            assert torch.isinf(out_inf[0]) and out_inf[0].item() > 0
            assert torch.isinf(out_inf[1]) and out_inf[1].item() > 0
            assert torch.isnan(out_inf[2])

            # Single-chunk and split-chunk streaming
            for split_idx in (None, 1):
                agg_inf = _StreamingTailAgg(pb_inf.shape[0])
                if split_idx is None:
                    agg_inf.update(pb_inf)
                else:
                    agg_inf.update(pb_inf[:split_idx])
                    agg_inf.update(pb_inf[split_idx:])
                got_inf = agg_inf.finalize_tensor()
                assert torch.isinf(got_inf[0]) and got_inf[0].item() > 0
                assert torch.isinf(got_inf[1]) and got_inf[1].item() > 0
                assert torch.isnan(got_inf[2])


def test_relp_readout_last_target_site_and_pos_mask():
    """`relp_attribution`/`relp_trace` with `readout='last'` handle `target_site=(L-1, T-1, d)` and `pos_mask`."""
    import numpy as np

    from tga_algzoo.analysis.relp import relp_attribution, relp_trace
    from tga_algzoo.etaoin import asm
    from tga_algzoo.models import ModelConfig, build_model

    cfg = ModelConfig(
        task="longest_cycle", seq_len=4, arch="btga", d_model=8, n_layers=2, n_heads=2,
        mlp_dim=8, input_range=4, readout="last",
    )
    lst = asm.disassemble(build_model(cfg, seed=2), np.eye(cfg.d_model, dtype=np.float32))
    x = torch.randint(0, 4, (4, 4), generator=torch.Generator().manual_seed(7))
    z_dir = torch.randn(lst.d, dtype=torch.float64, generator=torch.Generator().manual_seed(11))

    # target_site at (L-1, T-1, z_dir) must NOT raise IndexError when readout='last'
    sc_last, tr_last = relp_trace(lst, x, target_site=(lst.n_layers - 1, 3, z_dir), dtype=torch.float64)
    sc_neg1 = relp_attribution(lst, x, target_site=(lst.n_layers - 1, -1, z_dir), dtype=torch.float64)
    assert np.allclose(sc_last["ov"], sc_neg1["ov"], atol=1e-12)
    assert float(sc_last["ov"].sum()) > 0.0
    assert tr_last["logits"] is not None

    # pos_mask[:, -1] must actually mask out examples when readout='last'
    zero_mask = torch.zeros((4, 4), dtype=torch.float64)
    sc_zero = relp_attribution(lst, x, pos_mask=zero_mask, dtype=torch.float64)
    assert float(np.max(np.abs(sc_zero["ov"]))) == 0.0
    assert float(np.max(np.abs(sc_zero["mlp"]))) == 0.0

    # Masking only half the batch matches running on that half (up to B scaling) and differs from unmasked
    half_mask = torch.zeros((4, 4), dtype=torch.float64)
    half_mask[:2, -1] = 1.0
    sc_half = relp_attribution(lst, x, pos_mask=half_mask, dtype=torch.float64)
    sc_full = relp_attribution(lst, x, dtype=torch.float64)
    assert float(sc_half["ov"].sum()) > 0.0
    assert not np.allclose(sc_half["ov"], sc_full["ov"])


def test_readout_report_constant_scalar_output_no_nan():
    """`readout_report` clamps `ref.std()` so a constant scalar model does not return NaN/inf."""
    import numpy as np

    from tga_algzoo.analysis.unit_graph import readout_report
    from tga_algzoo.etaoin import asm
    from tga_algzoo.models import ModelConfig, build_model

    cfg = ModelConfig(
        task="running_max", seq_len=4, arch="btga", d_model=8, n_layers=1, n_heads=2, mlp_dim=8
    )
    lst = asm.disassemble(build_model(cfg, seed=1), np.eye(cfg.d_model, dtype=np.float32))
    lst.reads[:] = 0.0  # force identically zero scalar output -> ref.std() == 0
    x = torch.randn((8, 4), generator=torch.Generator().manual_seed(2))
    tok = torch.zeros((8, 4), dtype=torch.long)
    rep = readout_report(lst, cfg, x, tok, 4)
    assert "self" in rep and np.isfinite(rep["self"]["block_l0_changed"])


def test_make_probe_batches_max_rows_one():
    """`probes.make_probe_batches(..., max_rows=1)` returns 1-row tensors rather than `{}`."""
    from tga_algzoo.analysis import probes

    encode_fn = lambda s: [ord(ch) % 64 for ch in s]
    doms = list(probes.PROBE_TEXTS.keys())[:2]
    b1 = probes.make_probe_batches(encode_fn, seq_len=8, domains=doms, max_rows=1)
    assert set(b1.keys()) == set(doms)
    for d_name in doms:
        assert b1[d_name].shape == (1, 8)

    b3 = probes.make_probe_batches(encode_fn, seq_len=8, domains=[doms[0]], max_rows=3)
    assert b3[doms[0]].shape == (2, 8)




