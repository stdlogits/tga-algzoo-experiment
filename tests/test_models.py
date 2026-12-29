import pytest
import torch

from sprout import gdn_ops
from tga_algzoo.etaoin import interp
from tga_algzoo import runtime
from tga_algzoo.models import (
    BGDNTransformer,
    BKDATransformer,
    BTGAAttention,
    BTGATransformer,
    GatedDeltaNet,
    HybridTransformer,
    KimiDeltaAttention,
    ModelConfig,
    build_model,
    count_parameters,
)
from tga_algzoo.models.tasks import sample_batch, step_generator


def test_deterministic_seed_reproducible():
    cfg = ModelConfig(
        task="longest_cycle",
        seq_len=5,
        arch="btga",
        d_model=8,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        mlp_dim=16,
    )
    m1 = build_model(cfg, seed=123)
    m2 = build_model(cfg, seed=123)
    assert count_parameters(m1) == count_parameters(m2)
    for k in m1.state_dict():
        assert torch.equal(m1.state_dict()[k], m2.state_dict()[k]), f"Mismatch on {k}"


def _assert_l2_unit(u: torch.Tensor, pre: torch.Tensor) -> None:
    """GDN's per-head L2 norm gives unit rows, up to its eps where the SiLU activation is near zero."""
    act = torch.nn.functional.silu(pre.float()).square().sum(-1)
    expect = (act / (act + 1e-6)).sqrt()
    assert torch.allclose(u.float().norm(dim=-1), expect, atol=1e-4)


@pytest.mark.parametrize("mlp_dim", [0, 12])
@pytest.mark.parametrize("causal", [False, True])
def test_forward_with_cache_matches_forward_discrete(mlp_dim, causal):
    cfg = ModelConfig(
        task="longest_cycle",
        seq_len=4,
        arch="btga",
        d_model=8,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        mlp_dim=mlp_dim,
        causal=causal,
    )
    model = build_model(cfg, seed=0).eval()
    x, _ = sample_batch("longest_cycle", 4, 16, generator=step_generator(0, 0))
    out = model(x)
    out_c, cache = model.forward_with_cache(x)
    assert out.shape == (16, 4)
    assert torch.allclose(out, out_c, atol=1e-6)
    assert len(cache.layers) == 2


def test_btga_qk_rms_and_output_gate():
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        arch="btga",
        d_model=8,
        n_layers=1,
        n_heads=2,
        mlp_dim=16,
    )
    model = build_model(cfg, seed=42).eval()
    x, _ = sample_batch("2nd_argmax", 5, 16, generator=step_generator(1, 0))
    _, cache = model.forward_with_cache(x)
    lc = cache.layers[0]

    # At init, q_norm is ones and qk_bilinear is I, so Q, q_routed, and K are unit-RMS per head.
    q_rms = lc.q.pow(2).mean(dim=-1).sqrt()
    k_rms = lc.k.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(q_rms, torch.ones_like(q_rms), atol=1e-3)
    assert torch.allclose(k_rms, torch.ones_like(k_rms), atol=1e-3)
    assert lc.q_routed is not None and torch.allclose(lc.q_routed, lc.q, atol=1e-6)

    with torch.no_grad():
        model.blocks[0].attn.gate_proj.weight.zero_()
    _, cache_half = model.forward_with_cache(x)
    assert torch.allclose(
        cache_half.layers[0].attn_gate,
        torch.full_like(cache_half.layers[0].attn_gate, 0.5),
    )


def test_causal_mask_blocks_future_tokens():
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        arch="btga",
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=8,
        causal=True,
    )
    model = build_model(cfg, seed=7).eval()
    x1, _ = sample_batch("2nd_argmax", 5, 8, generator=step_generator(2, 0))
    x2 = x1.clone()
    x2[:, -1] += 10.0

    _, c1 = model.forward_with_cache(x1)
    _, c2 = model.forward_with_cache(x2)
    assert torch.allclose(
        c1.layers[-1].resid_out[:, :-1], c2.layers[-1].resid_out[:, :-1], atol=1e-6
    )
    assert not torch.allclose(c1.layers[-1].resid_out[:, -1], c2.layers[-1].resid_out[:, -1])


def test_algzoo_rnn_cache_matches_forward():
    cfg = ModelConfig(task="median", seq_len=5, arch="rnn", d_model=8)
    model = build_model(cfg, seed=0).eval()
    x, _ = sample_batch("median", 5, 12, generator=step_generator(0, 0))
    out = model(x)
    out_c, cache = model.forward_with_cache(x)
    assert out.shape == (12, 1)
    assert torch.allclose(out, out_c, atol=1e-6)
    assert cache.rnn_states is not None
    assert cache.rnn_states.shape == (12, 5, 8)


@pytest.mark.parametrize("n_layers", [2, 3])
@pytest.mark.parametrize("mlp_dim", [0, 12])
def test_hybrid_structure_nope_and_cache_equivalence(n_layers, mlp_dim):
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        arch="hybrid",
        d_model=8,
        n_layers=n_layers,
        n_heads=2,
        n_kv_heads=1,
        mlp_dim=mlp_dim,
    )
    assert cfg.pos_embed is False
    assert cfg.causal is True

    model = build_model(cfg, seed=11).eval()
    assert isinstance(model, HybridTransformer)
    assert model.pos_embed is None
    for idx, block in enumerate(model.blocks):
        if idx < n_layers - 1:
            assert isinstance(block.attn, GatedDeltaNet)
            assert block.mixer == "bgdn"
            assert len(block.attn.qk_bilinear) == 2
        else:
            assert isinstance(block.attn, BTGAAttention)
            assert block.mixer == "btga"
            assert len(block.attn.qk_bilinear) == 2

    x, _ = sample_batch("2nd_argmax", 5, 16, generator=step_generator(3, 0))
    out = model(x)
    out_c, cache = model.forward_with_cache(x)
    assert out.shape == (16, 5)
    assert torch.allclose(out, out_c, atol=1e-6)
    assert len(cache.layers) == n_layers
    for idx, lc in enumerate(cache.layers):
        if idx < n_layers - 1:
            assert lc.mixer == "bgdn"
            assert lc.attn_weights is None
            assert lc.q_routed is not None
            assert lc.gdn_alpha is not None and lc.gdn_beta is not None
        else:
            assert lc.mixer == "btga"
            assert lc.attn_weights is not None
            assert lc.q_routed is not None
            assert lc.gdn_alpha is None and lc.gdn_beta is None

    with pytest.raises(ValueError):
        ModelConfig(task="2nd_argmax", seq_len=5, arch="hybrid", n_layers=1)


def test_hybrid_gdn_negative_eigenvalues_and_causality():
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        arch="hybrid",
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=8,
    )
    model = build_model(cfg, seed=7).eval()
    x1, _ = sample_batch("2nd_argmax", 5, 12, generator=step_generator(4, 0))
    x2 = x1.clone()
    x2[:, -1] += 10.0

    _, c1 = model.forward_with_cache(x1)
    _, c2 = model.forward_with_cache(x2)
    for lc1, lc2 in zip(c1.layers, c2.layers):
        assert torch.allclose(lc1.resid_out[:, :-1], lc2.resid_out[:, :-1], atol=1e-6)
        assert not torch.allclose(lc1.resid_out[:, -1], lc2.resid_out[:, -1])

    gdn_lc = c1.layers[0]
    _assert_l2_unit(gdn_lc.q, gdn_lc.q_pre)
    _assert_l2_unit(gdn_lc.k, gdn_lc.k_pre)
    assert (gdn_lc.gdn_alpha > 0.0).all() and (gdn_lc.gdn_alpha <= 1.0).all()
    assert (gdn_lc.gdn_beta > 0.0).all() and (gdn_lc.gdn_beta < 2.0).all()
    # Beta = 2 * sigmoid(b_logits) spans (0, 2) so 1 - beta can be negative: with larger logits it
    # falls on both sides of 1.
    betas = []
    for scale in (50.0, -1.0):  # b_proj scaled by 50, then by -50
        with torch.no_grad():
            model.blocks[0].attn.b_proj.weight.mul_(scale)
        betas.append(model.forward_with_cache(x1)[1].layers[0].gdn_beta)
    beta = torch.cat(betas)
    assert (beta > 1.0).any() and (beta < 1.0).any()


def test_hybrid_deterministic_seed_reproducible():
    cfg = ModelConfig(
        task="longest_cycle",
        seq_len=5,
        arch="hybrid",
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=16,
    )
    m1 = build_model(cfg, seed=99)
    m2 = build_model(cfg, seed=99)
    assert count_parameters(m1) == count_parameters(m2)
    for k in m1.state_dict():
        assert torch.equal(m1.state_dict()[k], m2.state_dict()[k]), f"Mismatch on {k}"


def test_default_arch_is_btga_and_removed_arches_rejected():
    cfg = ModelConfig(task="2nd_argmax", seq_len=5)
    assert cfg.arch == "btga"
    assert cfg.pos_embed is True
    assert cfg.causal is False
    assert isinstance(build_model(cfg, seed=0), BTGATransformer)
    for old_arch in ("tga", "gdn", "bhybrid", "stga", "shybrid"):
        with pytest.raises(ValueError):
            ModelConfig(task="2nd_argmax", seq_len=5, arch=old_arch)  # type: ignore[arg-type]


@pytest.mark.parametrize("n_layers", [1, 2])
@pytest.mark.parametrize("mlp_dim", [0, 12])
def test_bgdn_structure_nope_causality_and_cache_equivalence(n_layers, mlp_dim):
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        arch="bgdn",
        d_model=8,
        n_layers=n_layers,
        n_heads=2,
        mlp_dim=mlp_dim,
    )
    assert cfg.pos_embed is False
    assert cfg.causal is True

    model = build_model(cfg, seed=13).eval()
    assert isinstance(model, BGDNTransformer)
    assert model.pos_embed is None
    for block in model.blocks:
        assert isinstance(block.attn, GatedDeltaNet)
        assert block.mixer == "bgdn"
        assert len(block.attn.qk_bilinear) == 2

    x1, _ = sample_batch("2nd_argmax", 5, 16, generator=step_generator(5, 0))
    out = model(x1)
    out_c, cache = model.forward_with_cache(x1)
    assert out.shape == (16, 5)
    assert torch.allclose(out, out_c, atol=1e-6)
    assert len(cache.layers) == n_layers
    for lc in cache.layers:
        assert lc.mixer == "bgdn"
        assert lc.attn_weights is None
        assert lc.q_routed is not None
        assert lc.gdn_alpha is not None and lc.gdn_beta is not None
        _assert_l2_unit(lc.q, lc.q_pre)
        _assert_l2_unit(lc.k, lc.k_pre)
        assert (lc.gdn_beta > 1.0).any()

    x2 = x1.clone()
    x2[:, -1] += 10.0
    _, c2 = model.forward_with_cache(x2)
    for lc1, lc2 in zip(cache.layers, c2.layers):
        assert torch.allclose(lc1.resid_out[:, :4], lc2.resid_out[:, :4], atol=1e-6)
        assert not torch.allclose(lc1.resid_out[:, 4], lc2.resid_out[:, 4])

    with pytest.raises(ValueError):
        ModelConfig(task="2nd_argmax", seq_len=5, arch="bgdn", n_layers=0)


@pytest.mark.parametrize("seq_len", [10, 70])
@pytest.mark.parametrize("last_only", [False, True])
def test_gdn_wy_chunked_matches_cpu_recurrence(seq_len, last_only):
    torch.manual_seed(0)
    B, H, D = 4, 2, 4
    q_f = torch.nn.functional.normalize(torch.randn(B, seq_len, H, D), dim=-1) * (D**-0.5)
    k_f = torch.nn.functional.normalize(torch.randn(B, seq_len, H, D), dim=-1)
    v_f = torch.randn(B, seq_len, H, D)
    decay = -torch.nn.functional.softplus(torch.randn(B, seq_len, H))
    beta = 2.0 * torch.sigmoid(torch.randn(B, seq_len, H))

    out_cpu, st_cpu = gdn_ops.gdn_recurrence_sequential(
        q_f, k_f, v_f, decay.exp(), beta, last_only=last_only, output_final_state=True
    )
    out_wy, st_wy = gdn_ops.gdn_recurrence_wy(
        q_f, k_f, v_f, decay, beta, last_only=last_only, output_final_state=True
    )
    assert torch.allclose(out_cpu, out_wy, atol=1e-5)
    assert st_cpu is not None and st_wy is not None
    assert torch.allclose(st_cpu, st_wy, atol=1e-5)


def test_gdn_ops_fused_qkv_and_decay_match_reference():
    torch.manual_seed(3)
    B, T, H, D, K = 3, 9, 2, 4, 4
    d = H * D
    qkv = torch.randn(B, T, 3 * d)
    w = torch.randn(3 * d, K)
    q, k, v = gdn_ops.fused_qkv_conv_silu_l2norm(qkv, w, n_heads=H, head_dim=D)
    q_in, k_in, v_in = qkv.split(d, dim=-1)
    wq, wk, wv = w.split(d, dim=0)
    q_ref = gdn_ops.l2norm(torch.nn.functional.silu(gdn_ops.causal_depthwise_conv(q_in, wq)).reshape(B, T, H, D))
    k_ref = gdn_ops.l2norm(torch.nn.functional.silu(gdn_ops.causal_depthwise_conv(k_in, wk)).reshape(B, T, H, D))
    v_ref = torch.nn.functional.silu(gdn_ops.causal_depthwise_conv(v_in, wv)).reshape(B, T, H, D)
    assert torch.allclose(q, q_ref, atol=1e-6)
    assert torch.allclose(k, k_ref, atol=1e-6)
    assert torch.allclose(v, v_ref, atol=1e-6)

    raw_a = torch.randn(B, T, H)
    A_log = torch.randn(H)
    dt_bias = torch.randn(H)
    dec = gdn_ops.gdn_decay(raw_a, A_log, dt_bias)
    dec_ref = -A_log.exp() * torch.nn.functional.softplus(raw_a + dt_bias)
    assert torch.allclose(dec, dec_ref, atol=1e-6)


def test_runtime_helpers_and_bf16_eval_smoke():
    from tga_algzoo.etaoin import asm, simplify
    from tga_algzoo.analysis import unit_graph

    assert runtime.parse_amp_dtype("none") is None
    assert runtime.parse_amp_dtype("bf16") is torch.bfloat16
    assert runtime.parse_eval_dtype("fp32") is torch.float32
    assert runtime.parse_eval_dtype("bf16") is torch.bfloat16
    assert asm.interpret is interp.interpret
    assert asm.prepare_listing is interp.prepare_listing

    dev, dt = runtime.resolve_eval_device_dtype("cpu", torch.bfloat16, fallback_device=torch.device("cpu"))
    assert dev.type == "cpu" and dt is torch.bfloat16

    cfg = ModelConfig(task="2nd_argmax", seq_len=4, arch="hybrid", d_model=4, n_layers=2, n_heads=1, mlp_dim=4)
    model = build_model(cfg, seed=0).eval()
    lst = asm.disassemble(model)
    x, _ = sample_batch(cfg.task, cfg.seq_len, 32, generator=step_generator(0, 0))
    simp = simplify.simplify(lst, x, max_kl=0.2, max_tail_kl=0.5, dtype=torch.bfloat16, device="cpu", max_rounds=1)
    assert simp.report["simplified"]["units"] <= simp.report["raw"]["units"]
    g = unit_graph.circuit_report(simp, cfg, n_samples=32, raw_listing=lst, dtype=torch.bfloat16, device="cpu")
    assert len(g["nodes"]) >= simp.report["simplified"]["units"]


def test_nope_layer0_sees_value_magnitude():
    # without the value embedding's constant, RMSNorm(x w) is sign(x) w / rms(w) for every x
    cfg = ModelConfig(task="2nd_argmax", seq_len=6, arch="hybrid", d_model=8, n_layers=2, n_heads=1, mlp_dim=8)
    model = build_model(cfg, seed=0).eval()
    x = torch.tensor([[0.3, -1.2, 0.8, 2.0, -0.1, 0.5]])
    with torch.no_grad():
        n0 = model.blocks[0].pre_attn_norm(model._embed_inputs(x))
        n1 = model.blocks[0].pre_attn_norm(model._embed_inputs(3.0 * x))
    assert (n0 - n1).abs().max() > 0.05


@pytest.mark.parametrize("readout", ["last", "all"])
def test_btga_bilinear_routing_and_cache_parity(readout):
    task = "hist" if readout == "all" else "2nd_argmax"
    cfg = ModelConfig(
        task=task,
        seq_len=5,
        arch="btga",
        d_model=8,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        mlp_dim=12,
    )
    model = build_model(cfg, seed=17).eval()
    assert isinstance(model, BTGATransformer)
    for blk in model.blocks:
        assert blk.mixer == "btga"
        assert isinstance(blk.attn, BTGAAttention)
        assert len(blk.attn.qk_bilinear) == 2
        for p in blk.attn.qk_bilinear:
            assert torch.equal(p, torch.eye(4))

    x, _ = sample_batch(task, 5, 16, generator=step_generator(9, 0))
    with torch.no_grad():
        out_id = model(x)
        gen = torch.Generator().manual_seed(23)
        for blk in model.blocks:
            for p in blk.attn.qk_bilinear:
                pert = torch.randn(4, 4, generator=gen)
                p.copy_(pert * (2.0 / pert.norm()))
        out = model(x)
        out_c, cache = model.forward_with_cache(x)
        assert torch.allclose(out, out_c, atol=1e-6)
        assert not torch.allclose(out, out_id, atol=1e-4)
        for blk, lc in zip(model.blocks, cache.layers):
            assert lc.mixer == "btga"
            assert lc.q_routed is not None
            b_mat = torch.stack(tuple(blk.attn.qk_bilinear), dim=0)
            expected_qr = torch.matmul(lc.q.transpose(1, 2), b_mat).transpose(1, 2)
            assert torch.allclose(lc.q_routed, expected_qr, atol=1e-6)


@pytest.mark.parametrize("arch", ["hybrid", "bgdn", "khybrid", "bkda"])
@pytest.mark.parametrize("n_layers", [2, 3])
@pytest.mark.parametrize("readout", ["last", "all"])
def test_hybrid_and_bgdn_bilinear_routing_and_cache_parity(arch, n_layers, readout):
    task = "hist" if readout == "all" else "2nd_argmax"
    cfg = ModelConfig(
        task=task,
        seq_len=5,
        arch=arch,
        d_model=8,
        n_layers=n_layers,
        n_heads=2,
        mlp_dim=12,
    )
    model = build_model(cfg, seed=19).eval()
    if arch in ("hybrid", "khybrid"):
        assert isinstance(model, HybridTransformer)
    elif arch == "bgdn":
        assert isinstance(model, BGDNTransformer)
    else:
        assert isinstance(model, BKDATransformer)

    is_kda = arch in ("bkda", "khybrid")
    for li, blk in enumerate(model.blocks):
        if arch in ("hybrid", "khybrid") and li == n_layers - 1:
            assert blk.mixer == "btga" and isinstance(blk.attn, BTGAAttention)
        elif is_kda:
            assert blk.mixer == "bkda" and isinstance(blk.attn, KimiDeltaAttention)
        else:
            assert blk.mixer == "bgdn" and isinstance(blk.attn, GatedDeltaNet)
        assert len(blk.attn.qk_bilinear) == 2
        for p in blk.attn.qk_bilinear:
            assert torch.equal(p, torch.eye(4))

    x, _ = sample_batch(task, 5, 16, generator=step_generator(11, 0))
    with torch.no_grad():
        out_id = model(x)
        gen = torch.Generator().manual_seed(31)
        for blk in model.blocks:
            for p in blk.attn.qk_bilinear:
                pert = torch.randn(4, 4, generator=gen)
                p.copy_(pert * (2.0 / pert.norm()))
        out = model(x)
        out_c, cache = model.forward_with_cache(x)
        assert torch.allclose(out, out_c, atol=1e-6)
        assert not torch.allclose(out, out_id, atol=1e-4)
        for blk, lc in zip(model.blocks, cache.layers):
            assert lc.q_routed is not None
            b_mat = torch.stack(tuple(blk.attn.qk_bilinear), dim=0)
            expected_qr = torch.matmul(lc.q.transpose(1, 2), b_mat).transpose(1, 2)
            assert torch.allclose(lc.q_routed, expected_qr, atol=1e-6)


def test_dbc_2xh_geometry_and_fallback():
    # D_btga = 16 // 2 = 8 >= 8 -> 2xH / 0.5xD: gdn_heads=4, gdn_head_dim=4
    cfg16 = ModelConfig(task="2nd_argmax", seq_len=6, arch="hybrid", d_model=16, n_layers=2, n_heads=2, mlp_dim=32)
    assert cfg16.gdn_heads == 4 and cfg16.gdn_head_dim == 4
    m16 = build_model(cfg16, seed=0).eval()
    assert m16.blocks[0].attn.n_heads == 4 and m16.blocks[0].attn.head_dim == 4
    assert m16.blocks[1].attn.n_heads == 2 and m16.blocks[1].attn.head_dim == 8

    # D_btga = 32 // 2 = 16 >= 8 -> gdn_heads=4, gdn_head_dim=8
    cfg32 = ModelConfig(task="2nd_argmax", seq_len=6, arch="hybrid", d_model=32, n_layers=2, n_heads=2, mlp_dim=64)
    assert cfg32.gdn_heads == 4 and cfg32.gdn_head_dim == 8

    # D_btga = 8 // 2 = 4 < 8 -> fallback to equal geometry (2, 4)
    cfg8 = ModelConfig(task="2nd_argmax", seq_len=6, arch="hybrid", d_model=8, n_layers=2, n_heads=2, mlp_dim=16)
    assert cfg8.gdn_heads == 2 and cfg8.gdn_head_dim == 4


@pytest.mark.parametrize("readout", ["last", "all"])
@pytest.mark.parametrize("n_blocks,k", [(1, 2), (2, 2), (2, 4)])
def test_dbc_multiblock_and_block_routing_cache_and_batched_parity(readout, n_blocks, k):
    from tga_algzoo.models.batched import BatchedModel

    task = "hist" if readout == "all" else "2nd_argmax"
    cfg = ModelConfig(
        task=task,
        seq_len=5,
        arch="hybrid",
        d_model=16,
        n_blocks=n_blocks,
        layers_per_block=k,
        n_heads=2,
        mlp_dim=16,
    )
    assert cfg.n_layers == n_blocks * k
    expected_mixers = (["bgdn"] * (k - 1) + ["btga"]) * n_blocks
    assert [b.mixer for b in build_model(cfg, seed=0).blocks] == expected_mixers

    models = [build_model(cfg, seed=s).eval() for s in (0, 1)]
    # Perturb router weights and branch scales so routing & scaling paths are non-trivial.
    gen = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for m in models:
            for blk in m.blocks:
                blk.attn_scale.fill_(1.3)
                if blk.mlp_scale is not None:
                    blk.mlp_scale.fill_(0.7)
                if blk.attn_router is not None:
                    blk.attn_router.query.normal_(0, 0.5, generator=gen)
                    blk.attn_router.bias.normal_(0, 0.5, generator=gen)
                if blk.mlp_router is not None:
                    blk.mlp_router.query.normal_(0, 0.5, generator=gen)
                    blk.mlp_router.bias.normal_(0, 0.5, generator=gen)
            assert m.readout_router is not None
            m.readout_router.query.normal_(0, 0.5, generator=gen)
            m.readout_router.bias.normal_(0, 0.5, generator=gen)

    x, _ = sample_batch(task, 5, 12, generator=step_generator(7, 0))
    out0 = models[0](x)
    out0_c, cache0 = models[0].forward_with_cache(x)
    assert torch.allclose(out0, out0_c, atol=1e-5)
    assert len(cache0.layers) == cfg.n_layers

    bm = BatchedModel(cfg, models).eval()
    x_s = torch.stack([x, x], dim=0)
    out_b = bm(x_s)
    assert torch.allclose(out_b[0], out0, atol=1e-5)
    assert torch.allclose(out_b[1], models[1](x), atol=1e-5)


@pytest.mark.parametrize("readout", ["last", "all"])
@pytest.mark.parametrize("n_kv_heads", [2, 1])
def test_batched_btga_custom_q_dim_and_gqa(readout, n_kv_heads):
    """Regression: _BatchedBTGAAttention uses q_dim (not d_model) when btga_head_dim != d_model // n_heads."""
    from tga_algzoo.models.batched import BatchedModel

    cfg = ModelConfig(
        task="hist",
        seq_len=5,
        arch="btga",
        d_model=8,
        n_layers=2,
        n_heads=2,
        n_kv_heads=n_kv_heads,
        btga_head_dim=6,  # q_dim = 12 != d_model = 8
        mlp_dim=16,
        readout=readout,
    )
    models = [build_model(cfg, seed=s).eval() for s in (0, 1)]
    x, _ = sample_batch("hist", 5, 10, generator=step_generator(19, 0))
    bm = BatchedModel(cfg, models).eval()
    out_b = bm(torch.stack([x, x], dim=0))
    for s, m in enumerate(models):
        assert torch.allclose(out_b[s], m(x), atol=1e-5)

    # Verify backward parity too.
    bm.train()
    loss_b = bm(torch.stack([x, x], dim=0)).square().sum()
    loss_b.backward()
    for p in bm.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    if torch.backends.mps.is_available():
        mps = torch.device("mps")
        bm_mps = BatchedModel(cfg, models).to(mps).eval()
        out_mps = bm_mps(torch.stack([x, x], dim=0).to(mps)).cpu()
        for s, m in enumerate(models):
            assert torch.allclose(out_mps[s], m(x), atol=1e-4)


@pytest.mark.parametrize("arch", ["hybrid", "bgdn", "khybrid", "bkda"])
@pytest.mark.parametrize("readout", ["last", "all"])
@pytest.mark.parametrize("gdn_v_heads,gdn_v_head_dim", [(4, 4), (2, 6), (4, 6)])
def test_batched_bgdn_gva_parity(arch, readout, gdn_v_heads, gdn_v_head_dim):
    """Regression: _BatchedGatedDeltaNet supports GVA (gdn_v_heads != gdn_heads, gdn_v_head_dim != gdn_head_dim)."""
    from tga_algzoo.models.batched import BatchedModel

    cfg = ModelConfig(
        task="hist",
        seq_len=5,
        arch=arch,
        d_model=8,
        n_layers=2,
        n_heads=2,
        gdn_heads=2,
        gdn_head_dim=4,
        gdn_v_heads=gdn_v_heads,
        gdn_v_head_dim=gdn_v_head_dim,
        mlp_dim=16,
        readout=readout,
    )
    models = [build_model(cfg, seed=s).eval() for s in (0, 1)]
    x, _ = sample_batch("hist", 5, 10, generator=step_generator(23, 0))
    bm = BatchedModel(cfg, models).eval()
    out_b = bm(torch.stack([x, x], dim=0))
    for s, m in enumerate(models):
        assert torch.allclose(out_b[s], m(x), atol=1e-5)

    # Verify export_state_dicts round-trips cleanly.
    exported = bm.export_state_dicts()
    for s, m in enumerate(models):
        m_copy = build_model(cfg, seed=99).eval()
        m_copy.load_state_dict(exported[s])
        assert torch.allclose(m_copy(x), m(x), atol=1e-6)

    if torch.backends.mps.is_available():
        mps = torch.device("mps")
        bm_mps = BatchedModel(cfg, models).to(mps).eval()
        out_mps = bm_mps(torch.stack([x, x], dim=0).to(mps)).cpu()
        for s, m in enumerate(models):
            assert torch.allclose(out_mps[s], m(x), atol=1e-4)


def test_train_batched_respects_base_train_cfg_compile_mode(tmp_path, monkeypatch):
    """Regression: train_batched uses base_train_cfg.compile_mode when compile_mode kwarg is omitted."""
    import tga_algzoo.models.batched as batched_mod
    from tga_algzoo.models.train import TrainConfig

    seen: dict[str, str] = {}
    orig_build_opts = batched_mod.build_batched_optimizers

    def spy_build_opts(model, **kwargs):
        seen["opt_compile_mode"] = kwargs["compile_mode"]
        return orig_build_opts(model, **{**kwargs, "compile": False})

    def spy_compile(mod, *, mode="default", **kwargs):
        seen["model_compile_mode"] = mode
        return mod

    monkeypatch.setattr(batched_mod, "build_batched_optimizers", spy_build_opts)
    monkeypatch.setattr(torch, "compile", spy_compile)

    cfg = ModelConfig(task="2nd_argmax", seq_len=3, arch="btga", d_model=4, n_layers=1, n_heads=1, mlp_dim=4)
    tc = TrainConfig(
        steps=1,
        batch_size=4,
        eval_every=1,
        eval_samples=4,
        device="cpu",
        compile=True,
        compile_mode="reduce-overhead",
    )
    batched_mod.train_batched(cfg, [0, 1], tc, [tmp_path / "s0", tmp_path / "s1"])
    assert seen["opt_compile_mode"] == "reduce-overhead"
    assert seen["model_compile_mode"] == "reduce-overhead"


def test_zoo_and_census_train_one_batch_indexed_cuda(tmp_path, monkeypatch):
    """Regression: zoo.train_one and census.train_one recognize indexed devices like 'cuda:1'."""
    from tga_algzoo.models import census, zoo

    zoo_calls: list[str] = []
    census_calls: list[str] = []

    def fake_zoo_batched(cfg, seeds, tc, dirs, **kwargs):
        zoo_calls.append(tc.device)
        return [{"eval_metrics": {"accuracy": 1.0}} for _ in seeds]

    def fake_census_batched(cfg, seeds, tc, dirs, **kwargs):
        census_calls.append(tc.device)
        return [{"eval_metrics": {"accuracy": 1.0}} for _ in seeds]

    monkeypatch.setattr(zoo, "train_batched", fake_zoo_batched)
    monkeypatch.setattr(census, "train_batched", fake_census_batched)
    monkeypatch.setattr(census, "worker_device", lambda default="cpu": "cuda:1")

    # d_model=32 (> 16) only uses train_batched if GPU device check succeeds.
    zoo_msg = zoo.train_one(
        ("2nd_argmax", 32, 3, (0, 1), str(tmp_path / "zoo"), "cuda:1", 1, 10, "hybrid", False, "default", "none")
    )
    assert "batched" in zoo_msg and zoo_calls == ["cuda:1"]

    entry = census.entries()[0]
    census_msg = census.train_one(
        (entry.name, "l", (0, 1), str(tmp_path / "census"), False, "default", "none")
    )
    assert "batched" in census_msg and census_calls == ["cuda:1"]


@pytest.mark.parametrize("arch", ["bkda", "khybrid"])
@pytest.mark.parametrize("lower_bound", [None, -5.0])
def test_bkda_and_khybrid_batched_train_parity(tmp_path, arch, lower_bound):
    from tga_algzoo.models.batched import train_batched
    from tga_algzoo.models.train import TrainConfig, load_checkpoint, train

    cfg = ModelConfig(
        task="flip_flop",
        seq_len=6,
        arch=arch,
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=8,
        kda_decay_lower_bound=lower_bound,
        kda_safe_gate=(lower_bound is not None),
    )
    base_tc = TrainConfig(steps=6, batch_size=32, lr=1e-3, eval_every=6, eval_samples=64, device="cpu")
    batched_dirs = [tmp_path / f"b_{s}" for s in (0, 1)]
    train_batched(cfg, [0, 1], base_tc, batched_dirs, verbose=False)
    for s, bdir in enumerate(batched_dirs):
        sdir = tmp_path / f"s_{s}"
        tc = TrainConfig(steps=6, batch_size=32, lr=1e-3, eval_every=6, eval_samples=64, seed=s, data_seed=s, device="cpu")
        train(cfg, tc, sdir, verbose=False)
        m_b, _, _ = load_checkpoint(bdir / "checkpoint.pt", device="cpu")
        m_s, _, _ = load_checkpoint(sdir / "checkpoint.pt", device="cpu")
        x, _ = sample_batch("flip_flop", 6, 16, generator=step_generator(42, 0), input_range=cfg.input_range)
        with torch.no_grad():
            assert torch.allclose(m_b(x), m_s(x), atol=1e-4)


@pytest.mark.parametrize("readout", ["last", "all"])
def test_khybrid_multiblock_t0_and_mps_grad_parity(readout):
    """Regression: multi-block khybrid BatchedModel parity, T=0 safety, and MPS grad parity."""
    from tga_algzoo.models.batched import BatchedModel

    task = "hist" if readout == "all" else "2nd_argmax"
    cfg = ModelConfig(
        task=task,
        seq_len=5,
        arch="khybrid",
        d_model=16,
        n_blocks=2,
        layers_per_block=2,
        n_heads=2,
        mlp_dim=16,
        kda_decay_lower_bound=-5.0,
        kda_safe_gate=True,
    )
    models = [build_model(cfg, seed=s).eval() for s in (0, 1)]
    x, _ = sample_batch(task, 5, 8, generator=step_generator(13, 0))
    bm = BatchedModel(cfg, models).eval()
    out_b = bm(torch.stack([x, x], dim=0))
    for s, m in enumerate(models):
        assert torch.allclose(out_b[s], m(x), atol=1e-5)

    # T == 0 safety on batched KDA and bTGA layers directly (both last_only=False and True).
    h0 = torch.empty((2, 4, 0, cfg.d_model))
    assert bm.blocks[0].attn(h0).shape == (2, 4, 0, cfg.d_model)
    assert bm.blocks[0].attn(h0, last_only=True).shape == (2, 4, 0, cfg.d_model)
    assert bm.blocks[1].attn(h0).shape == (2, 4, 0, cfg.d_model)
    assert bm.blocks[1].attn(h0, last_only=True).shape == (2, 4, 0, cfg.d_model)

    # MPS autograd parity (exercises rec_last_only=False guard on last-readout MPS training).
    if torch.backends.mps.is_available():
        mps = torch.device("mps")
        bm_mps = BatchedModel(cfg, [build_model(cfg, seed=s) for s in (0, 1)]).to(mps).train()
        m0_mps = build_model(cfg, seed=0).to(mps).train()
        x_mps = x.to(mps)
        loss_b = bm_mps(torch.stack([x_mps, x_mps], dim=0))[0].square().sum()
        loss_b.backward()
        loss_s = m0_mps(x_mps).square().sum()
        loss_s.backward()
        assert torch.allclose(loss_b.detach().cpu(), loss_s.detach().cpu(), atol=1e-4, rtol=1e-4)
        assert torch.allclose(
            bm_mps.blocks[0].attn.f_proj.grad[0].cpu(),
            m0_mps.blocks[0].attn.f_proj.weight.grad.cpu(),
            atol=1e-4,
            rtol=1e-4,
        )


def test_batched_amp_bf16_and_use_bilinear_false_parity():
    """Regression: BatchedModel derives rec_dtype from autocasted qkv (matching single-seed
    BKDAMixer/BGDNMixer under bf16 autocast) and handles use_bilinear=False across all mixers."""
    from sprout.models import BKDATransformer as SproutBKDA
    from sprout.models import BTGATransformer as SproutBTGA
    from sprout.models import HybridTransformer as SproutHybrid
    from sprout.models import OrganismConfig
    from tga_algzoo.models.batched import BatchedModel

    for arch in ("hybrid", "khybrid"):
        cfg = ModelConfig(task="flip_flop", seq_len=6, arch=arch, d_model=8, n_layers=2, n_heads=2, mlp_dim=8)
        models = [build_model(cfg, seed=s).eval() for s in (0, 1)]
        bm = BatchedModel(cfg, models).eval()
        x, _ = sample_batch("flip_flop", 6, 8, generator=step_generator(5, 0), input_range=cfg.input_range)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            out_b = bm(torch.stack([x, x], dim=0))
            for s, m in enumerate(models):
                assert torch.allclose(out_b[s].float(), m(x).float(), atol=5e-2, rtol=5e-2)

    x_disc = torch.randint(0, 4, (6, 5), generator=torch.Generator().manual_seed(9))
    for cls, arch, lm in (
        (SproutBTGA, "btga", "bgdn"),
        (SproutBKDA, "bkda", "bkda"),
        (SproutHybrid, "hybrid", "bkda"),
    ):
        org = OrganismConfig(
            arch=arch,
            linear_mixer=lm,
            d_model=8,
            n_layers=2,
            n_heads=2,
            mlp_dim=8,
            input_type="discrete",
            vocab_size=4,
            output_size=4,
            seq_len=5,
            use_bilinear=False,
        )
        ms = [cls(org).eval() for _ in range(2)]
        bm = BatchedModel(org, ms).eval()
        with torch.no_grad():
            out_b = bm(torch.stack([x_disc, x_disc], dim=0))
            for s, m in enumerate(ms):
                assert torch.allclose(out_b[s], m(x_disc), atol=1e-5)
        exported = bm.export_state_dicts()
        m_copy = cls(org).eval()
        m_copy.load_state_dict(exported[0])
        with torch.no_grad():
            assert torch.allclose(m_copy(x_disc), ms[0](x_disc), atol=1e-6)


