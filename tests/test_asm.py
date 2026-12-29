import copy
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from tga_algzoo.etaoin import asm
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.models.tasks import sample_batch, step_generator

CONFIGS = [
    ModelConfig(task="hist", seq_len=6, arch="btga", d_model=8, n_layers=2, n_heads=2, mlp_dim=6),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="btga", d_model=4, n_layers=2, n_heads=1, mlp_dim=0),
    ModelConfig(task="longest_cycle", seq_len=4, arch="btga", d_model=6, n_layers=3, n_heads=3, mlp_dim=4, input_range=4),
    ModelConfig(task="count_prev", seq_len=5, arch="btga", d_model=4, n_layers=2, n_heads=2, mlp_dim=3, causal=True),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="hybrid", d_model=4, n_layers=2, n_heads=1, mlp_dim=0),
    ModelConfig(task="dyck", seq_len=6, arch="hybrid", d_model=8, n_layers=2, n_heads=2, mlp_dim=4),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="bgdn", d_model=4, n_layers=2, n_heads=2, mlp_dim=4),
    ModelConfig(task="count_prev", seq_len=5, arch="bgdn", d_model=6, n_layers=2, n_heads=2, mlp_dim=0),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="khybrid", d_model=4, n_layers=2, n_heads=1, mlp_dim=0),
    ModelConfig(task="dyck", seq_len=6, arch="khybrid", d_model=8, n_layers=2, n_heads=2, mlp_dim=4),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="bkda", d_model=4, n_layers=2, n_heads=2, mlp_dim=4),
    ModelConfig(task="count_prev", seq_len=5, arch="bkda", d_model=6, n_layers=2, n_heads=2, mlp_dim=0),
    ModelConfig(
        task="flip_flop",
        seq_len=6,
        arch="bkda",
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=4,
        kda_decay_lower_bound=-5.0,
        kda_safe_gate=True,
    ),
]


def _batch(cfg, n=128):
    x, _ = sample_batch(cfg.task, cfg.seq_len, n, generator=step_generator(0, 0), input_range=cfg.input_range)
    return x


def _listings_equal(a: asm.Listing, b: asm.Listing) -> bool:
    for attr in (
        "arch", "n", "readout", "causal", "pos_embed", "heads", "head_dim",
        "mlp_dim", "d", "vocab", "out", "conv_size", "kda_decay_lower_bound", "kda_safe_gate",
    ):
        if getattr(a, attr) != getattr(b, attr):
            return False
    for arr in ("embed", "pos", "reads"):
        if not np.array_equal(getattr(a, arr), getattr(b, arr)):
            return False
    if (a.val_bias is None) != (b.val_bias is None):
        return False
    if a.val_bias is not None and not np.array_equal(a.val_bias, b.val_bias):
        return False
    if len(a.layers) != len(b.layers):
        return False
    for la, lb in zip(a.layers, b.layers):
        if la.mixer != lb.mixer:
            return False
        for arr in ("q", "k", "B", "ov", "mlp", "gamma", "q_conv", "k_conv", "v_conv", "a_read", "b_read", "A_log", "dt_bias"):
            va, vb = getattr(la, arr), getattr(lb, arr)
            if (va is None) != (vb is None):
                return False
            if va is not None and not np.array_equal(va, vb):
                return False
    return True


def _perturb_B(model, seed: int = 7):
    """Give qk_bilinear non-identity entries so routing formatting/parsing/interpretation are exercised."""
    rng = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for blk in model.blocks:
            for p in blk.attn.qk_bilinear:
                p.add_(0.25 * torch.randn(p.shape, generator=rng))
    return model


def test_reader():
    assert asm.read("(a (b 1.5) -2) ; note\n(c)") == [["a", ["b", 1.5], -2.0], ["c"]]
    with pytest.raises(SyntaxError):
        asm.read("(a (b)")
    with pytest.raises(SyntaxError):
        asm.read("a)")
    assert [asm.num(v) for v in (0.0, 30.0, 0.1, 1 / 3, 1e-8)] == ["0", "30", "0.1", "0.33333334", "1e-08"]


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"{c.arch}_{c.task}")
def test_round_trips(cfg):
    model = _perturb_B(build_model(cfg, seed=0).eval())
    x = _batch(cfg)
    lst = asm.disassemble(model)
    text = asm.format_listing(lst)
    back = asm.parse(text)
    assert asm.format_listing(back) == text
    assert _listings_equal(lst, back)
    again = asm.assemble(back, cfg.task)
    eye = np.eye(cfg.d_model)
    assert asm.format_listing(asm.disassemble(again, eye)) == text
    assert asm.format_listing(asm.disassemble(again)) == text
    with torch.no_grad():
        y = model(x)
        assert torch.allclose(again(x), y, atol=1e-4)
        assert torch.allclose(asm.interpret(back, x).logits.float(), y, atol=1e-4)
        Q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(cfg.d_model, cfg.d_model)))
        for R in (Q, eye):
            rot = asm.parse(asm.format_listing(asm.disassemble(model, R)))
            assert torch.allclose(asm.assemble(rot, cfg.task)(x), y, atol=1e-4)
        ref = asm.reframe(asm.disassemble(model, eye), Q)
        dis = asm.disassemble(model, Q)
        assert np.allclose(ref.layers[0].q, dis.layers[0].q, atol=1e-6)
        assert np.allclose(ref.layers[0].B, dis.layers[0].B, atol=1e-6)


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"{c.arch}_{c.task}")
def test_interpreter_ablation_and_patching(cfg):
    """Every intervention checked against an exact edit of the listing."""
    model = _perturb_B(build_model(cfg, seed=0).eval())
    x = _batch(cfg, 64)
    lst = asm.disassemble(model)
    run = asm.interpret(lst, x)
    close = lambda a, b: torch.allclose(a, b, atol=1e-9)
    D = cfg.head_dim

    # Zeroing an OV or MLP unit matches zeroing its write.
    edited = copy.deepcopy(lst)
    edited.layers[1].ov[0, 1, 2] = 0
    if cfg.mlp_dim:
        edited.layers[0].mlp[1, 2] = 0
    zero = {"L1 OV 0.1": 0.0, **({"L0 MLP 1": 0.0} if cfg.mlp_dim else {})}
    assert close(asm.interpret(lst, x, ablate=zero).logits, asm.interpret(edited, x).logits)

    # Ablating any unit with its own activation is a no-op.
    own_units = ["L0 K 0.1", "L0 Q 0.0", "L1 OV 0.0"]
    if lst.layers[0].mixer == "bgdn":
        own_units += ["L0 ALPHA 0", "L0 BETA 0"]
    own = {n: run.units[n] for n in own_units}
    assert close(asm.interpret(lst, x, ablate=own).logits, run.logits)

    # Patching every upstream writer on layer 0 (which reads bank 0 = embed directly) equals zeroing the read vector.
    src_writers = [w for w in ("token", "x", "bias", "pos") if w in run.writes]
    blank0 = {w: torch.zeros(cfg.d_model, dtype=torch.float64) for w in src_writers}
    ed0 = copy.deepcopy(lst)
    ed0.layers[0].k[0, 0] = 0
    ed0.layers[0].ov[0, 0, 0] = 0
    patches0: dict = {("L0 K 0.0", "k"): blank0, ("L0 OV 0.0", "gate"): blank0}
    if lst.layers[0].mixer == "bgdn":
        ed0.layers[0].a_read[0] = 0
        patches0[("L0 ALPHA 0", "a")] = blank0
    p0 = asm.interpret(lst, x, patch=patches0)
    assert close(p0.logits, asm.interpret(ed0, x).logits)

    # Patching a writer with its own write is a no-op.
    target = f"L1 OV {1 // D}.{1 % D}"
    src0 = "pos" if "pos" in run.writes else ("token" if "token" in run.writes else "x")
    same = asm.interpret(
        lst,
        x,
        patch={(target, "v"): {"L0 OV 0.0": run.writes["L0 OV 0.0"]}, ("output", "read"): {src0: run.writes[src0]}},
    )
    assert close(same.logits, run.logits)

    # patch_B matches editing B_h[i, j] directly.
    ed_b = copy.deepcopy(lst)
    ed_b.layers[0].B[0, 0, 1] = 0.0
    pb = asm.interpret(lst, x, patch_B={(0, 0, 0, 1): 0.0})
    assert close(pb.logits, asm.interpret(ed_b, x).logits)

    # patch_route with base's own o is a no-op; with zeros matches zeroing that OV unit.
    o_own = run.layers[1]["o"][:, :, 0, 1]
    assert close(asm.interpret(lst, x, patch_route={(1, 0, 1): o_own}).logits, run.logits)
    assert close(
        asm.interpret(lst, x, patch_route={(1, 0, 1): torch.zeros_like(o_own)}).logits,
        asm.interpret(lst, x, ablate={"L1 OV 0.1": 0.0}).logits,
    )


def test_the_doc_listing_round_trips():
    """docs/etaoin.md's hybrid example parses, round-trips through assemble/disassemble, and runs identically."""
    doc = (Path(__file__).parent.parent / "docs" / "etaoin.md").read_text()
    src = re.search(r"```scheme\n(.*?)```", doc, re.DOTALL).group(1)
    lst = asm.parse(src)
    assert lst.arch == "hybrid" and lst.d == 4 and lst.n_layers == 2 and lst.conv_size == 4
    assert lst.layers[0].mixer == "bgdn" and lst.layers[1].mixer == "btga"
    # Re-formatted canonical text round-trips identically through assemble -> disassemble(Q=I).
    fmt = asm.format_listing(lst)
    model = asm.assemble(lst, "2nd_argmax")
    assert asm.format_listing(asm.disassemble(model, np.eye(lst.d))) == fmt
    cfg = asm.config(lst, "2nd_argmax")
    x = _batch(cfg, 128)
    with torch.no_grad():
        assert torch.allclose(model(x), asm.interpret(lst, x).logits.float(), atol=1e-4)


@pytest.mark.parametrize("bad", [
    "(btga (n 2) (readout all) (blocks 1 1) (h 1 2) (mlp 0) (in 2) (out 3) (d 2))\n(embed (in 0 (d 2)))",
    "(btga (n 2) (readout all) (blocks 1 1) (h 1 2) (mlp 0) (in 2) (out 3) (d 2))\n(embed (in 0 (d 0 1)))",
    "(btga (n 2) (readout all) (blocks 1 1) (h 1 2) (mlp 0) (in 2) (out 3) (d 1 1))",
    "(btga (n 2) (readout all) (blocks 1 1) (h 1 2) (mlp 0) (in 2) (out 3) (d 2))\n(embed (in 0 (+ 1 (d 0))))",
    "(btga (n 2) (readout all) (blocks 1 1) (h 1 2) (mlp 0) (in 2) (out 3) (d 2))\n(embed (in 0 (* a (d 0))))",
    "(btga (n 2) (readout all) (h 1 2) (mlp 0) (in 2) (out 3) (d 2))\n(L 0 btga (h 0))",  # missing (blocks B K)
    "(btga (n 2) (readout all) (layers 1) (h 1 2) (mlp 0) (in 2) (out 3) (d 2))\n(L 0 btga (h 0))",  # removed (layers L)
    "(btga (n 2) (readout all) (blocks 1 1) (block-routing 1) (h 1 2) (mlp 0) (in 2) (out 3) (d 2))",  # removed (block-routing K)
    "(hybrid (n 2) (readout all) (blocks 1 2) (h 1 2) (mlp 0) (in 2) (out 3) (d 2))",  # missing (conv K)
    "(hybrid (n 2) (readout all) bidirectional (blocks 1 2) (h 1 2) (mlp 0) (conv 4) (in 2) (out 3) (d 2))",  # forbidden on hybrid
    "(bgdn (n 2) (readout all) ape (blocks 1 1) (h 1 2) (mlp 0) (conv 4) (in 2) (out 3) (d 2))",  # forbidden on bgdn
    "(btga (n 2) (readout all) causal (blocks 1 1) (h 1 2) (mlp 0) (in 2) (out 3) (d 2))",  # old flag
    "(btga (n 2) (readout all) nope (blocks 1 1) (h 1 2) (mlp 0) (in 2) (out 3) (d 2))",  # old flag
    "(bgdn (n 2) (readout all) (blocks 1 1) (h 1 2) (mlp 0) (conv 4) (in 2) (out 3) (d 2))\n(L 0 btga (h 0))",  # wrong mixer
    "(btga (n 0) (readout all) (blocks 1 1) (h 1 2) (mlp 0) (in 2) (out 3) (d 2))\n(L 0 btga (h 0))",  # n < 1
    "(btga (n 2) (readout all) (blocks 1 1) (h 0 2) (mlp 0) (in 2) (out 3) (d 2))\n(L 0 btga (h 0))",  # H < 1
    "(btga (n 2) (readout all) (blocks 1 1) (h 1 2) (mlp 0) (in 0) (out 3) (d 2))\n(L 0 btga (h 0))",  # vocab < 1
    "(btga (n 2) (readout all) (blocks 1 1) (h 1 2) (mlp 0) (in 2) (out 0) (d 2))\n(L 0 btga (h 0))",  # out < 1
    "(btga (n 2) (readout all) (blocks 1 1) causl (h 1 2) (mlp 0) (in 2) (out 3) (d 2))\n(L 0 btga (h 0))",  # unknown flag
    "(btga (n 2) (readout all) (blocks 1 1) (h 1 2) (mlp 0) (val 3) (out 3) (d 2))\n(L 0 btga (h 0))",  # flag with arg
    "(btga (n 2) (readout all) (blocks 1 1) (h 1 2) (mlp 0) (in 2) (out 3) (d 2))\n(btga (n 2))\n(L 0 btga (h 0))",  # duplicate arch
])
def test_bad_listings(bad):
    with pytest.raises(SyntaxError):
        asm.parse(bad)


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"{c.arch}_{c.task}")
def test_a_run_from_a_base_is_the_same_run(cfg):
    lst = asm.disassemble(_perturb_B(build_model(cfg, seed=0).eval()), np.eye(cfg.d_model))
    x = _batch(cfg, 64)
    base = asm.interpret(lst, x)
    means = asm.unit_means(base)
    last = lst.n_layers - 1
    last_ov = f"L{last} OV 0.0"
    writer = next(u for u in means if "OV" in u)
    src0 = "pos" if "pos" in base.writes else ("token" if "token" in base.writes else "x")
    cases = [
        {"ablate": {f"L{last} K 0.0": means[f"L{last} K 0.0"]}},
        {"ablate": {f"L{last} Q 0.0": means[f"L{last} Q 0.0"]}},
        {"ablate": {last_ov: means[last_ov]}},
        {"ablate": {"L0 OV 0.0": means["L0 OV 0.0"]}},
        {"patch": {("output", "read"): {writer: base.writes[writer].mean(0)}}},
        {"patch": {(f"L{last} Q 0.0", "q"): {src0: base.writes[src0].mean(0)}}},
        {"patch_B": {(last, 0, 0, 1): 0.0}},
        {"patch_route": {(last, 0, 0): torch.zeros_like(base.layers[last]["o"][:, :, 0, 0])}},
    ]
    if lst.layers[0].mixer == "bgdn":
        cases.append({"ablate": {"L0 ALPHA 0": means["L0 ALPHA 0"]}})
        cases.append({"ablate": {"L0 BETA 0": means["L0 BETA 0"]}})
    if lst.mlp_dim:
        mlp = f"L{last} MLP 0"
        cases.append({"ablate": {mlp: means[mlp]}})
    for kw in cases:
        fresh = asm.interpret(lst, x, **kw)
        again = asm.interpret(lst, x, base=base, **kw)
        assert torch.equal(fresh.logits, again.logits)
        assert all(torch.equal(fresh.resid[s], again.resid[s]) for s in fresh.resid)
        assert all(torch.equal(fresh.units[u], again.units[u]) for u in fresh.units)
        chained = asm.interpret(lst, x, base=again, **kw)
        assert torch.equal(chained.logits, fresh.logits)
    with pytest.raises(ValueError):
        asm.interpret(lst, x.clone(), base=base)


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"{c.arch}_{c.task}")
def test_fast_prepared_logits_only_and_write_means_exact(cfg):
    """PreparedListing + logits_only (including dead heads/MLPs/uniform heads) + start_site/r_init
    and write_means match full interpret exactly without populating Lazy unit writes."""
    lst = asm.disassemble(_perturb_B(build_model(cfg, seed=1).eval()), np.eye(cfg.d_model))
    # Zero one head and half the MLP units to exercise compact active-only slicing.
    if lst.heads > 1:
        lst.layers[0].ov[1] = 0.0
    if lst.layers[-1].mixer == "btga":
        lst.layers[-1].q[0] = 0.0  # make head 0 uniform
    if lst.mlp_dim > 1:
        lst.layers[0].mlp[1:] = 0.0

    x = _batch(cfg, 64)
    full = asm.interpret(lst, x, dtype=torch.float64)
    prep = asm.prepare_listing(lst, device="cpu", dtype=torch.float64)
    fast = asm.interpret(lst, x, prepared=prep, logits_only=True)
    assert torch.allclose(fast.logits, full.logits, atol=1e-11)

    # Suffix resume from start_site + br_init matches full run
    last_site = f"L{lst.n_layers - 1} attn"
    n_fin, cp = full.br_state[last_site]
    banks = [full.br_banks[i] for i in range(n_fin)]
    suf = asm.interpret(lst, x, br_init=(banks, cp), start_site=last_site, prepared=prep, logits_only=True)
    assert torch.allclose(suf.logits, full.logits, atol=1e-11)

    # write_means matches run.writes[s].mean(0) without materializing unit write tensors in run.writes._made
    wm = asm.write_means(lst, full)
    assert not any(k.startswith("L") for k in full.writes._made)
    for k, v in wm.items():
        assert torch.allclose(v, full.writes[k].mean(0), atol=1e-12)


@pytest.mark.parametrize("n_blocks,k,perturb_routers", [(1, 2, False), (1, 2, True), (2, 2, True), (2, 3, True)])
def test_dbc_blocks_header_routing_and_2xh_roundtrip(n_blocks, k, perturb_routers):
    """Multi-block hybrid, 2xH/0.5xD bGDN, always-on Block AttnRes, branch_scale, and mup_ratio round-trip through etaoin."""
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        arch="hybrid",
        d_model=16,
        n_blocks=n_blocks,
        layers_per_block=k,
        n_heads=2,
        mlp_dim=16,
    )
    model = _perturb_B(build_model(cfg, seed=3).eval())
    gen = torch.Generator().manual_seed(17)
    with torch.no_grad():
        for blk in model.blocks:
            blk.attn_scale.fill_(1.25)
            blk.mlp_scale.fill_(0.8)
            if perturb_routers:
                if blk.attn_router is not None:
                    blk.attn_router.query.normal_(0, 0.3, generator=gen)
                    blk.attn_router.bias.normal_(0, 0.2, generator=gen)
                if blk.mlp_router is not None:
                    blk.mlp_router.query.normal_(0, 0.3, generator=gen)
                    blk.mlp_router.bias.normal_(0, 0.2, generator=gen)
        if perturb_routers:
            model.readout_router.query.normal_(0, 0.3, generator=gen)
            model.readout_router.bias.normal_(0, 0.2, generator=gen)

    x = _batch(cfg, 32)
    lst = asm.disassemble(model, np.eye(cfg.d_model))
    text = asm.format_listing(lst)
    assert f"(blocks {n_blocks} {k})" in text
    assert "(bgdn 4 4) (btga 2 8)" in text
    assert "block-routing" not in text
    assert "bidirectional" not in text and "ape" not in text and "causal" not in text and "nope" not in text
    if perturb_routers:
        assert "(router " in text
    else:
        assert "(router " not in text  # zero-initialized routers are omitted as default

    back = asm.parse(text)
    assert back.routing_block_size == k
    assert asm.format_listing(back) == text
    again = asm.assemble(back, cfg.task)
    assert asm.format_listing(asm.disassemble(again, np.eye(cfg.d_model))) == text

    with torch.no_grad():
        y_ref = model(x)
        y_int = asm.interpret(back, x, dtype=torch.float32).logits
        y_asm = again(x)
        assert torch.allclose(y_int, y_ref, atol=1e-4)
        assert torch.allclose(y_asm, y_ref, atol=1e-4)


@pytest.mark.parametrize("dt", [torch.float64, torch.float32, torch.bfloat16])
def test_prepared_listing_with_readout_router_and_with_reads_and_bgdn_out_raw(dt):
    """PreparedListing.with_readout_router / with_reads reuse all layer tensors with zero re-uploads
    and match prepare_listing bit-for-bit; bgdn Run.layers stores pre-RMSNorm `out_raw`."""
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        arch="hybrid",
        d_model=16,
        n_blocks=2,
        layers_per_block=2,
        n_heads=2,
        mlp_dim=8,
    )
    model = _perturb_B(build_model(cfg, seed=5).eval())
    x = _batch(cfg, 16)
    lst = asm.disassemble(model, np.eye(cfg.d_model))

    prep = asm.prepare_listing(lst, device="cpu", dtype=dt, logits_only=True)

    # 1. with_readout_router (non-None) shares layers/IO and matches prepare_listing identically.
    rng = np.random.default_rng(12)
    new_rt = (
        rng.normal(0.0, 0.5, size=(lst.d,)).astype(np.float32),
        rng.normal(0.0, 0.3, size=lst.readout_router[1].shape).astype(np.float32),
    )
    prep_rt = prep.with_readout_router(new_rt)
    assert prep_rt.layers is prep.layers
    assert prep_rt.embed is prep.embed and prep_rt.reads is prep.reads
    assert prep_rt.pos is prep.pos and prep_rt.val_bias is prep.val_bias

    lst_rt = lst.copy()
    lst_rt.readout_router = new_rt
    prep_rt_ref = asm.prepare_listing(lst_rt, device="cpu", dtype=dt, logits_only=True)
    assert prep_rt.readout_router_q.dtype == prep_rt_ref.readout_router_q.dtype
    assert prep_rt.readout_router_q_acc.dtype == prep_rt_ref.readout_router_q_acc.dtype
    assert prep_rt.readout_router_b.dtype == prep_rt_ref.readout_router_b.dtype
    assert torch.equal(prep_rt.readout_router_q, prep_rt_ref.readout_router_q)
    assert torch.equal(prep_rt.readout_router_q_acc, prep_rt_ref.readout_router_q_acc)
    assert torch.equal(prep_rt.readout_router_b, prep_rt_ref.readout_router_b)
    y_rt = asm.interpret(lst_rt, x, prepared=prep_rt, logits_only=True).logits
    y_rt_ref = asm.interpret(lst_rt, x, prepared=prep_rt_ref, logits_only=True).logits
    assert torch.equal(y_rt, y_rt_ref)

    # with_readout_router(None) clears all three router tensors while sharing layers/IO.
    prep_none = prep.with_readout_router(None)
    assert prep_none.layers is prep.layers and prep_none.reads is prep.reads
    assert prep_none.readout_router_q is None and prep_none.readout_router_q_acc is None and prep_none.readout_router_b is None

    # 2. with_reads shares layers/router and matches prepare_listing identically (ndarray & Tensor).
    new_reads = rng.normal(0.0, 0.4, size=lst.reads.shape).astype(np.float32)
    lst_rd = lst.copy()
    lst_rd.reads = new_reads
    prep_rd_ref = asm.prepare_listing(lst_rd, device="cpu", dtype=dt, logits_only=True)
    for src in (new_reads, torch.from_numpy(new_reads)):
        prep_rd = prep.with_reads(src)
        assert prep_rd.layers is prep.layers and prep_rd.embed is prep.embed
        assert prep_rd.readout_router_q is prep.readout_router_q
        assert prep_rd.reads.dtype == prep_rd_ref.reads.dtype
        assert torch.equal(prep_rd.reads, prep_rd_ref.reads)
        assert torch.equal(
            asm.interpret(lst_rd, x, prepared=prep_rd, logits_only=True).logits,
            asm.interpret(lst_rd, x, prepared=prep_rd_ref, logits_only=True).logits,
        )

    # 3. bgdn Run.layers[l]["out_raw"] matches pre-RMSNorm o and survives base resumption.
    run = asm.interpret(lst, x, dtype=dt)
    for l, ly in enumerate(lst.layers):
        if ly.mixer == "bgdn":
            assert "out_raw" in run.layers[l]
            out_raw = run.layers[l]["out_raw"]
            o = run.layers[l]["o"]
            assert out_raw.shape == o.shape
            o_check = torch.nn.functional.rms_norm(out_raw, (ly.head_dim,), None, asm.EPS).to(o.dtype)
            assert torch.equal(o_check, o)
        else:
            assert "out_raw" not in run.layers[l]
    # Resuming from base at layer 1 preserves layer 0's bgdn out_raw.
    resumed = asm.interpret(lst, x, base=run, ablate={"L1 MLP 0": 0.0}, dtype=dt)
    assert torch.equal(resumed.layers[0]["out_raw"], run.layers[0]["out_raw"])


@pytest.mark.parametrize("cfg", [CONFIGS[0], CONFIGS[5], CONFIGS[6]], ids=lambda c: f"{c.arch}_{c.task}")
@pytest.mark.parametrize("dt", [torch.float64, torch.float32, torch.bfloat16])
def test_interpret_slim_cache(cfg, dt):
    model = _perturb_B(build_model(cfg, seed=2).eval())
    x = _batch(cfg, 16)
    lst = asm.disassemble(model, np.eye(cfg.d_model))

    full = asm.interpret(lst, x, dtype=dt)
    slim = asm.interpret(lst, x, dtype=dt, slim_cache=True)

    assert torch.equal(slim.logits, full.logits)
    for l, ly in enumerate(lst.layers):
        sl = slim.layers[l]
        fl = full.layers[l]
        # Default slim_cache=False retains full cache unchanged.
        assert "q" in fl and "k" in fl and "o" in fl
        if lst.mlp_dim:
            assert "mlp" in fl and "mlp_mu" not in fl and "mlp_sd" not in fl
        for dropped in ("q", "q_routed", "k", "out_raw", "mlp"):
            assert dropped not in sl
        assert sl["mixer"] == fl["mixer"]
        for key in ("ov", "attn write"):
            assert torch.equal(sl[key], fl[key])
        if ly.mixer == "btga":
            assert "o" not in sl
            assert torch.equal(sl["A"], fl["A"])
            assert "out_raw_e2" not in sl
        else:
            assert sl["A"] is None
            assert torch.equal(sl["o"], fl["o"])
            assert torch.equal(sl["alpha"], fl["alpha"])
            assert torch.equal(sl["beta"], fl["beta"])
            expected_e2 = fl["out_raw"].float().square().sum(dim=-1)
            assert sl["out_raw_e2"].dtype == torch.float32
            assert sl["out_raw_e2"].shape == fl["o"].shape[:-1]
            assert torch.equal(sl["out_raw_e2"], expected_e2)
        if lst.mlp_dim:
            m_f = fl["mlp"].float()
            assert sl["mlp_mu"].dtype == torch.float32 and sl["mlp_sd"].dtype == torch.float32
            assert sl["mlp_mu"].shape == (lst.mlp_dim,) and sl["mlp_sd"].shape == (lst.mlp_dim,)
            assert torch.equal(sl["mlp_mu"], m_f.mean(dim=(0, 1)))
            assert torch.equal(sl["mlp_sd"], m_f.std(dim=(0, 1), unbiased=False))
            assert torch.equal(sl["mlp write"], fl["mlp write"])

    # Base resumption from both slim and full bases with slim_cache=True preserves compact keys.
    ab = {"L1 MLP 0": 0.0} if lst.mlp_dim else {"L1 OV 0.0": 0.0}
    fresh = asm.interpret(lst, x, ablate=ab, dtype=dt, slim_cache=True)
    for base_run in (slim, full):
        resumed = asm.interpret(lst, x, base=base_run, ablate=ab, dtype=dt, slim_cache=True)
        assert torch.equal(resumed.logits, fresh.logits)
        for l, ly in enumerate(lst.layers):
            for dropped in ("q", "q_routed", "k", "out_raw", "mlp"):
                assert dropped not in resumed.layers[l]
            if ly.mixer == "btga":
                assert "o" not in resumed.layers[l]
            else:
                assert torch.equal(resumed.layers[l]["out_raw_e2"], fresh.layers[l]["out_raw_e2"])
            if lst.mlp_dim:
                assert torch.equal(resumed.layers[l]["mlp_mu"], fresh.layers[l]["mlp_mu"])
                assert torch.equal(resumed.layers[l]["mlp_sd"], fresh.layers[l]["mlp_sd"])


def test_reframe_chunked_small_and_large_vocab():
    rng = np.random.default_rng(42)

    def _exact_rot(a: np.ndarray, Q: np.ndarray) -> np.ndarray:
        out = a.astype(np.float64) @ Q
        out[np.abs(out) < 2.0**-24 * np.abs(out).max(-1, keepdims=True)] = 0.0
        return out.astype(np.float32)

    # Small listing
    cfg_small = CONFIGS[0]
    lst_small = asm.disassemble(build_model(cfg_small, seed=0).eval(), np.eye(cfg_small.d_model))
    Q_small = np.linalg.qr(rng.normal(size=(lst_small.d, lst_small.d)))[0]
    ref_small = asm.reframe(lst_small, Q_small, device="cpu")
    assert np.array_equal(ref_small.embed, _exact_rot(lst_small.embed, Q_small))
    assert np.array_equal(ref_small.reads, _exact_rot(lst_small.reads, Q_small))
    assert np.array_equal(ref_small.layers[0].q, _exact_rot(lst_small.layers[0].q, Q_small))
    assert np.array_equal(ref_small.layers[0].ov, _exact_rot(lst_small.layers[0].ov, Q_small))

    # Large-vocab listing (V > 4096) exercising row-wise chunking on CPU (and MPS when available).
    d, V = 16, 5000
    ly = asm.Layer(
        mixer="btga",
        q=rng.normal(size=(2, 8, d)).astype(np.float32),
        k=rng.normal(size=(2, 8, d)).astype(np.float32),
        B=np.broadcast_to(np.eye(8, dtype=np.float32), (2, 8, 8)).copy(),
        ov=rng.normal(size=(2, 8, 3, d)).astype(np.float32),
        mlp=rng.normal(size=(32, 3, d)).astype(np.float32),
        gamma=np.ones((2, 8), dtype=np.float32),
    )
    lst_big = asm.Listing(
        arch="btga", n=4, readout="last", causal=False, pos_embed=True,
        heads=2, head_dim=8, mlp_dim=32, d=d, vocab=V, out=V,
        embed=rng.normal(size=(V, d)).astype(np.float32),
        pos=rng.normal(size=(4, d)).astype(np.float32),
        layers=[ly],
        reads=rng.normal(size=(V, d)).astype(np.float32),
    )
    Q_big = np.linalg.qr(rng.normal(size=(d, d)))[0]
    ref_cpu = asm.reframe(lst_big, Q_big, device="cpu")
    exp_embed = _exact_rot(lst_big.embed, Q_big)
    exp_reads = _exact_rot(lst_big.reads, Q_big)
    assert np.array_equal(ref_cpu.embed, exp_embed)
    assert np.array_equal(ref_cpu.reads, exp_reads)
    assert np.array_equal(ref_cpu.layers[0].mlp, _exact_rot(lst_big.layers[0].mlp, Q_big))

    if torch.backends.mps.is_available():
        ref_mps = asm.reframe(lst_big, Q_big, device="mps")
        assert np.allclose(ref_mps.embed, exp_embed, atol=1e-4, rtol=1e-4)
        assert np.allclose(ref_mps.reads, exp_reads, atol=1e-4, rtol=1e-4)
        assert np.allclose(ref_mps.layers[0].mlp, _exact_rot(lst_big.layers[0].mlp, Q_big), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("dt", [torch.float64, torch.float32, torch.bfloat16])
def test_prepared_listing_with_router(dt):
    """Track 3 W1: `PreparedListing.with_router` replaces ONLY the target layer's `attn` or `mlp`
    router tensors (zero layer weight copies) and matches fresh `prepare_listing` bit-for-bit."""
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        arch="hybrid",
        d_model=16,
        n_blocks=2,
        layers_per_block=2,
        n_heads=2,
        mlp_dim=8,
    )
    model = _perturb_B(build_model(cfg, seed=9).eval())
    x = _batch(cfg, 16)
    lst = asm.disassemble(model, np.eye(cfg.d_model))
    prep = asm.prepare_listing(lst, device="cpu", dtype=dt, logits_only=True)
    rng = np.random.default_rng(77)

    with pytest.raises(ValueError):
        prep.with_router(0, "invalid", None)

    for layer_idx, kind in [(1, "attn"), (2, "attn"), (0, "mlp"), (3, "mlp")]:
        orig_rt = lst.layers[layer_idx].attn_router if kind == "attn" else lst.layers[layer_idx].mlp_router
        assert orig_rt is not None
        new_rt = (
            rng.normal(0.0, 0.5, size=(lst.d,)).astype(np.float32),
            rng.normal(0.0, 0.3, size=orig_rt[1].shape).astype(np.float32),
        )
        lst_mod = lst.copy()
        if kind == "attn":
            lst_mod.layers[layer_idx].attn_router = new_rt
        else:
            lst_mod.layers[layer_idx].mlp_router = new_rt

        prep_mod = prep.with_router(layer_idx, kind, new_rt)
        prep_ref = asm.prepare_listing(lst_mod, device="cpu", dtype=dt, logits_only=True)

        # Untouched layers and IO tensors are identical object references; edited layer shares weights.
        assert prep_mod.embed is prep.embed and prep_mod.reads is prep.reads
        for j in range(lst.n_layers):
            if j != layer_idx:
                assert prep_mod.layers[j] is prep.layers[j]
            else:
                assert prep_mod.layers[j] is not prep.layers[j]
                assert prep_mod.layers[j].Wo_sub is prep.layers[j].Wo_sub
                assert prep_mod.layers[j].W_mlp_gu_sub is prep.layers[j].W_mlp_gu_sub

        q_attr, qa_attr, b_attr = (
            ("attn_router_q", "attn_router_q_acc", "attn_router_b")
            if kind == "attn"
            else ("mlp_router_q", "mlp_router_q_acc", "mlp_router_b")
        )
        for attr in (q_attr, qa_attr, b_attr):
            t_mod = getattr(prep_mod.layers[layer_idx], attr)
            t_ref = getattr(prep_ref.layers[layer_idx], attr)
            assert t_mod.dtype == t_ref.dtype
            assert torch.equal(t_mod, t_ref)

        y_mod = asm.interpret(lst_mod, x, prepared=prep_mod, logits_only=True).logits
        y_ref = asm.interpret(lst_mod, x, prepared=prep_ref, logits_only=True).logits
        assert torch.equal(y_mod, y_ref)

        # Clearing router to None zeroes out all three fields cleanly and matches prepare_listing.
        lst_none = lst.copy()
        if kind == "attn":
            lst_none.layers[layer_idx].attn_router = None
        else:
            lst_none.layers[layer_idx].mlp_router = None
        prep_none = prep.with_router(layer_idx, kind, None)
        prep_none_ref = asm.prepare_listing(lst_none, device="cpu", dtype=dt, logits_only=True)
        for attr in (q_attr, qa_attr, b_attr):
            assert getattr(prep_none.layers[layer_idx], attr) is None
        assert torch.equal(
            asm.interpret(lst_none, x, prepared=prep_none, logits_only=True).logits,
            asm.interpret(lst_none, x, prepared=prep_none_ref, logits_only=True).logits,
        )


def _prepared_layer_bytes(prep: asm.PreparedListing) -> int:
    seen: set[int] = set()
    total = 0
    for pl in prep.layers:
        for val in pl.__dict__.values():
            if isinstance(val, torch.Tensor):
                sid = val.untyped_storage().data_ptr()
                if sid not in seen:
                    seen.add(sid)
                    total += val.untyped_storage().nbytes()
    return total


@pytest.mark.parametrize("cfg", [CONFIGS[0], CONFIGS[5], CONFIGS[6]], ids=lambda c: f"{c.arch}_{c.task}")
@pytest.mark.parametrize("dt", [torch.float64, torch.float32, torch.bfloat16])
def test_prepare_listing_slim_prep(cfg, dt):
    """Track 3 M5: `prepare_listing(..., slim_prep=True)` drops redundant full weight matrices
    alongside `_sub` weights (~50%+ layer memory savings on pruned listings) and runs cleanly
    through `interpret(..., slim_cache=True)` matching full `interpret`."""
    model = _perturb_B(build_model(cfg, seed=4).eval())
    x = _batch(cfg, 16)
    lst_full = asm.disassemble(model, np.eye(cfg.d_model))

    # 1. Unpruned listing: slim_prep drops full refs and matches full interpret bit-for-bit.
    prep_unpruned = asm.prepare_listing(lst_full, device="cpu", dtype=dt, slim_prep=True)
    for pl in prep_unpruned.layers:
        for attr in ("W_qg", "W_kv", "Wo", "gamma", "B", "W_all", "W_g", "qkv_conv", "A_log", "dt_bias_1d", "W_mlp_gu", "W_mlp_d"):
            assert getattr(pl, attr) is None
    ref_unpruned = asm.interpret(lst_full, x, dtype=dt, slim_cache=True)
    slim_unpruned = asm.interpret(lst_full, x, prepared=prep_unpruned, slim_cache=True, defer_units=False)
    slim_unpruned_def = asm.interpret(lst_full, x, prepared=prep_unpruned, slim_cache=True, defer_units=True)
    tol = 0.0 if dt == torch.float64 else (1e-5 if dt == torch.float32 else 1e-2)
    if dt == torch.float64:
        assert torch.allclose(slim_unpruned.logits, ref_unpruned.logits, atol=1e-12)
    else:
        assert torch.allclose(slim_unpruned.logits, ref_unpruned.logits, atol=tol, rtol=tol)
    assert torch.equal(slim_unpruned.logits, slim_unpruned_def.logits)

    # 2. Pruned listing (pruned head, pruned Q/K/OV cols, pruned MLP units, and dead MLP):
    #    slim_prep avoids full+sub duplication (~50%+ savings) and matches full interpret!
    lst_pruned = lst_full.copy()
    if lst_pruned.heads > 1:
        lst_pruned.layers[0].ov[1] = 0.0
    if lst_pruned.layers[-1].mixer == "btga":
        lst_pruned.layers[-1].q[:, 1:] = 0.0
        lst_pruned.layers[-1].k[:, 1:] = 0.0
        lst_pruned.layers[-1].ov[:, 1:] = 0.0
    if lst_pruned.mlp_dim > 1:
        lst_pruned.layers[0].mlp[1:] = 0.0
        lst_pruned.layers[-1].mlp[:] = 0.0  # completely dead MLP sublayer

    prep_std = asm.prepare_listing(lst_pruned, device="cpu", dtype=dt, slim_prep=False)
    prep_slim = asm.prepare_listing(lst_pruned, device="cpu", dtype=dt, slim_prep=True)
    for pl in prep_slim.layers:
        for attr in ("W_qg", "W_kv", "Wo", "gamma", "B", "W_all", "W_g", "qkv_conv", "A_log", "dt_bias_1d", "W_mlp_gu", "W_mlp_d"):
            assert getattr(pl, attr) is None
    std_bytes = _prepared_layer_bytes(prep_std)
    slim_bytes = _prepared_layer_bytes(prep_slim)
    assert slim_bytes < 0.65 * std_bytes, f"expected >=35% savings, got {slim_bytes} vs {std_bytes}"

    ref_pruned = asm.interpret(lst_pruned, x, dtype=dt, slim_cache=True)
    run_slim = asm.interpret(lst_pruned, x, prepared=prep_slim, slim_cache=True)
    assert torch.allclose(run_slim.logits, ref_pruned.logits, atol=1e-12 if dt == torch.float64 else tol, rtol=tol)
    for l, ly in enumerate(lst_pruned.layers):
        sl, rl = run_slim.layers[l], ref_pruned.layers[l]
        assert sl["mixer"] == rl["mixer"]
        assert torch.allclose(sl["attn write"], rl["attn write"], atol=1e-12 if dt == torch.float64 else tol, rtol=tol)
        if ly.mixer == "btga":
            assert sl["A"].shape == rl["A"].shape
        else:
            assert sl["out_raw_e2"].shape == rl["out_raw_e2"].shape
            assert torch.allclose(sl["out_raw_e2"][:, :, list(prep_slim.layers[l].live_heads)], rl["out_raw_e2"][:, :, list(prep_slim.layers[l].live_heads)], atol=1e-5, rtol=1e-4)
        if lst_pruned.mlp_dim:
            assert torch.allclose(sl["mlp write"], rl["mlp write"], atol=1e-12 if dt == torch.float64 else tol, rtol=tol)
            assert torch.allclose(sl["mlp_mu"], rl["mlp_mu"], atol=1e-5, rtol=1e-4)
            assert torch.allclose(sl["mlp_sd"], rl["mlp_sd"], atol=1e-5, rtol=1e-4)


def test_parse_nope_continuous_btga_val_bias_roundtrip():
    """Regression: parse() accepts (bias ...) emitted for NoPE continuous btga listings."""
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=4,
        arch="btga",
        d_model=6,
        n_layers=2,
        n_heads=2,
        mlp_dim=8,
        pos_embed=False,
    )
    model = build_model(cfg, seed=7).eval()
    assert model.val_embed is not None and model.val_embed.bias is not None
    lst = asm.disassemble(model, np.eye(cfg.d_model))
    assert lst.val_bias is not None and lst.val_bias.any()

    text = asm.format_listing(lst)
    assert "(bias " in text
    parsed = asm.parse(text)
    assert parsed.val_bias is not None
    assert np.allclose(parsed.val_bias, lst.val_bias, atol=1e-6)

    rebuilt = asm.assemble(parsed, "2nd_argmax")
    x = _batch(cfg, 32)
    with torch.no_grad():
        assert torch.allclose(rebuilt(x), model(x), atol=1e-5)
        assert torch.allclose(asm.interpret(parsed, x).logits.float(), model(x), atol=1e-5)


def test_disassemble_organism_config_compat_and_guards():
    """Regression: _listing handles sprout OrganismConfig (vocab_size, use_bilinear=False)
    and raises clear ValueError for unsupported qk_silu=False or use_bar=False."""
    from sprout.models import BGDNTransformer as SproutBGDN
    from sprout.models import BTGATransformer as SproutBTGA
    from sprout.models import OrganismConfig

    org_btga = OrganismConfig(
        arch="btga",
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=8,
        input_type="discrete",
        vocab_size=5,
        output_size=4,
        seq_len=4,
        use_bilinear=False,
    )
    m_btga = SproutBTGA(org_btga).eval()
    lst_btga = asm.disassemble(m_btga, np.eye(8))
    assert lst_btga.vocab == 5
    for ly in lst_btga.layers:
        assert np.allclose(ly.B, np.broadcast_to(np.eye(4), (2, 4, 4)))
    x_disc = torch.randint(0, 5, (16, 4), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        assert torch.allclose(asm.interpret(lst_btga, x_disc).logits.float(), m_btga(x_disc), atol=1e-5)

    org_bgdn = OrganismConfig(
        arch="bgdn",
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=8,
        input_type="discrete",
        vocab_size=5,
        output_size=4,
        seq_len=4,
        use_bilinear=False,
    )
    m_bgdn = SproutBGDN(org_bgdn).eval()
    lst_bgdn = asm.disassemble(m_bgdn, np.eye(8))
    assert lst_bgdn.vocab == 5
    with torch.no_grad():
        assert torch.allclose(asm.interpret(lst_bgdn, x_disc).logits.float(), m_bgdn(x_disc), atol=1e-5)

    m_no_silu = SproutBTGA(OrganismConfig(arch="btga", d_model=8, n_layers=1, n_heads=2, qk_silu=False)).eval()
    with pytest.raises(ValueError, match="qk_silu"):
        asm.disassemble(m_no_silu, np.eye(8))

    m_no_bar = SproutBTGA(OrganismConfig(arch="btga", d_model=8, n_layers=1, n_heads=2, use_bar=False)).eval()
    with pytest.raises(ValueError, match="use_bar"):
        asm.disassemble(m_no_bar, np.eye(8))


@pytest.mark.parametrize("readout", ["all", "last"])
@pytest.mark.parametrize("nonzero_routers", [False, True])
def test_bar_residual_patch_routes_through_bank(readout, nonzero_routers):
    """Regression: residual patch= on BAR models perturbs the writer's owning bank/partial and
    re-routes via _route_bank (not subtracting 1.0 * delta_write from the routed residual)."""
    from tga_algzoo.etaoin.interp import _route_bank

    # 3-layer, K_br=2 model: block 0 = L0+L1 (closed bank 1), block 1 = L2 (closed bank 2).
    cfg = ModelConfig(
        task="hist",
        seq_len=4,
        arch="btga",
        d_model=6,
        n_layers=4,
        n_heads=2,
        mlp_dim=4,
        n_blocks=2,
        layers_per_block=2,
        readout=readout,
    )
    model = build_model(cfg, seed=11).eval()
    if nonzero_routers:
        gen = torch.Generator().manual_seed(99)
        with torch.no_grad():
            for blk in model.blocks:
                if blk.attn_router is not None:
                    blk.attn_router.query.normal_(0, 0.8, generator=gen)
                    blk.attn_router.bias.normal_(0, 0.5, generator=gen)
                if blk.mlp_router is not None:
                    blk.mlp_router.query.normal_(0, 0.8, generator=gen)
                    blk.mlp_router.bias.normal_(0, 0.5, generator=gen)
            assert model.readout_router is not None
            model.readout_router.query.normal_(0, 0.8, generator=gen)
            model.readout_router.bias.normal_(0, 0.5, generator=gen)

    lst = asm.disassemble(model, np.eye(cfg.d_model))
    x = _batch(cfg, 12)
    base = asm.interpret(lst, x, dtype=torch.float64)
    at_out = slice(-1, None) if readout == "last" else slice(None)

    # 1. Patching L0 OV 0.0 -> 0 at ("output", "read"): writer L0 belongs to bank 1 (1 + 0 // 2).
    p_out = asm.interpret(
        lst, x, dtype=torch.float64,
        patch={("output", "read"): {"L0 OV 0.0": torch.zeros(cfg.d_model, dtype=torch.float64)}},
    )
    # Explicit reference: subtract L0 OV 0.0 write from bank 1 and re-route readout banks!
    banks_out = [
        base.br_banks[k][:, at_out] if (at_out != slice(None) and base.br_banks[k].shape[1] > 1) else base.br_banks[k]
        for k in range(3)
    ]
    banks_out[1] = banks_out[1] - base.writes["L0 OV 0.0"][:, at_out]
    rq = torch.as_tensor(lst.readout_router[0], dtype=torch.float64)
    rb = torch.as_tensor(lst.readout_router[1], dtype=torch.float64)
    r_ref = _route_bank(banks_out, rq, rb)
    nr_ref = torch.nn.functional.rms_norm(r_ref, (cfg.d_model,), None, asm.EPS)
    lg_ref = nr_ref @ torch.as_tensor(lst.reads, dtype=torch.float64).T
    lg_ref = lg_ref[:, -1] if readout == "last" else lg_ref
    assert torch.allclose(p_out.logits, lg_ref, atol=1e-11)

    # Confirm the old bug (r - 1.0 * delta) disagrees cleanly!
    r_buggy = base.resid["output"] - base.writes["L0 OV 0.0"][:, at_out]
    lg_buggy = torch.nn.functional.rms_norm(r_buggy, (cfg.d_model,), None, asm.EPS) @ torch.as_tensor(lst.reads, dtype=torch.float64).T
    lg_buggy = lg_buggy[:, -1] if readout == "last" else lg_buggy
    assert not torch.allclose(p_out.logits, lg_buggy, atol=1e-3)

    # 2. Patching L0 OV 0.0 -> 0 at an intra-block open partial read (L1 attn, same block 0):
    #    comparing single-unit patch vs explicitly zeroing L0 OV 0.0 ONLY inside L1 attn's cell_partial!
    p_l1 = asm.interpret(
        lst, x, dtype=torch.float64,
        patch={("L1 Q 0.0", "q"): {"L0 OV 0.0": torch.zeros(cfg.d_model, dtype=torch.float64)}},
    )
    n_fin1, cp1 = base.br_state["L1 attn"]
    assert n_fin1 == 1 and cp1 is not None
    rq1 = torch.as_tensor(lst.layers[1].attn_router[0], dtype=torch.float64)
    rb1 = torch.as_tensor(lst.layers[1].attn_router[1], dtype=torch.float64)
    r_l1_ref = _route_bank([base.br_banks[0], cp1 - base.writes["L0 OV 0.0"]], rq1, rb1)
    q_pre_ref = torch.nn.functional.rms_norm(r_l1_ref, (cfg.d_model,), None, asm.EPS) @ torch.as_tensor(lst.layers[1].q[0, 0], dtype=torch.float64)
    # Reconstruct L1 Q 0.0 pre-norm activation by checking L1 Q 0.0 unit directly!
    q_act_all = torch.nn.functional.silu(
        torch.nn.functional.rms_norm(base.resid["L1 attn"], (cfg.d_model,), None, asm.EPS)
        @ torch.as_tensor(lst.layers[1].q.reshape(6, cfg.d_model), dtype=torch.float64).T
    ).reshape(x.shape[0], x.shape[1], 2, 3)
    q_act_all[:, :, 0, 0] = torch.nn.functional.silu(q_pre_ref)
    q_ref = torch.nn.functional.rms_norm(q_act_all, (3,), None, asm.EPS) * torch.as_tensor(lst.layers[1].gamma, dtype=torch.float64)
    assert torch.allclose(p_l1.units["L1 Q 0.0"], q_ref[:, :, 0, 0], atol=1e-11)

    # 3. Patching L0 OV 0.0 -> 0 at L2 MLP (L0 is in closed bank 1, while L2 attn is in cell_partial):
    p_l2m = asm.interpret(
        lst, x, dtype=torch.float64,
        patch={("L2 MLP 0", "gate"): {"L0 OV 0.0": torch.zeros(cfg.d_model, dtype=torch.float64)}},
    )
    n_fin2m, cp2m = base.br_state["L2 mlp"]
    assert n_fin2m == 2 and cp2m is not None
    rq2m = torch.as_tensor(lst.layers[2].mlp_router[0], dtype=torch.float64)
    rb2m = torch.as_tensor(lst.layers[2].mlp_router[1], dtype=torch.float64)
    r_l2m_ref = _route_bank([base.br_banks[0], base.br_banks[1] - base.writes["L0 OV 0.0"], cp2m], rq2m, rb2m)
    nr_l2m_ref = torch.nn.functional.rms_norm(r_l2m_ref, (cfg.d_model,), None, asm.EPS)
    g_ref = nr_l2m_ref @ torch.as_tensor(lst.layers[2].mlp[0, 0], dtype=torch.float64)
    u_ref = torch.nn.functional.rms_norm(base.resid["L2 mlp"], (cfg.d_model,), None, asm.EPS) @ torch.as_tensor(lst.layers[2].mlp[0, 1], dtype=torch.float64)
    assert torch.allclose(p_l2m.units["L2 MLP 0"], torch.nn.functional.silu(g_ref) * u_ref, atol=1e-11)


def test_bar_patch_future_block_writer_raises():
    """Regression (Round-2 P2): patching a future-block BAR writer must raise ValueError rather
    than clamping its bank index into the current open block."""
    cfg = ModelConfig(
        task="hist",
        seq_len=4,
        arch="btga",
        d_model=6,
        n_layers=4,
        n_heads=2,
        mlp_dim=4,
        n_blocks=2,
        layers_per_block=2,
        readout="all",
    )
    lst = asm.disassemble(build_model(cfg, seed=17).eval(), np.eye(cfg.d_model))
    x = _batch(cfg, 8)
    base = asm.interpret(lst, x, dtype=torch.float32)

    # At ("L0 MLP 0", "gate"), bank 0 is embed and open block 0 (idx 1) holds L0 attn;
    # both future-block writers (L2 OV 0.0) and same-open-block future/unwritten writers
    # (L0 MLP 0, L1 OV 0.0, L1 MLP 0) must raise ValueError.
    for bad_site, bad_writer in (
        (("L0 MLP 0", "gate"), "L2 OV 0.0"),
        (("L0 MLP 0", "gate"), "L1 OV 0.0"),
        (("L0 MLP 0", "gate"), "L0 MLP 0"),
        (("L1 Q 0.0", "q"), "L1 OV 0.0"),
        (("L1 Q 0.0", "q"), "L1 MLP 0"),
    ):
        with pytest.raises(ValueError, match="has not written before site"):
            asm.interpret(
                lst,
                x,
                base=base,
                logits_only=True,
                dtype=torch.float32,
                patch={bad_site: {bad_writer: torch.zeros(cfg.d_model, dtype=torch.float32)}},
            )

    # Sanity check: patching current open block writer L0 OV 0.0 at ("L0 MLP 0", "gate") still works.
    out_ok = asm.interpret(
        lst,
        x,
        base=base,
        logits_only=True,
        dtype=torch.float32,
        patch={("L0 MLP 0", "gate"): {"L0 OV 0.0": torch.zeros(cfg.d_model, dtype=torch.float32)}},
    )
    assert out_ok.logits.shape == base.logits.shape


def test_bkda_interp_channel_alpha_ablation_unroll_and_relp_guards():
    from tga_algzoo.analysis import lens, relp, unit_graph
    from tga_algzoo.etaoin import simplify

    cfg = ModelConfig(task="flip_flop", seq_len=6, arch="khybrid", d_model=8, n_layers=2, n_heads=2, mlp_dim=8)
    model = _perturb_B(build_model(cfg, seed=5).eval())
    lst = asm.disassemble(model, np.eye(cfg.d_model))
    x = _batch(cfg, 16)

    names = asm.unit_names(lst)
    assert "L0 ALPHA 0.0" in names and "L0 ALPHA 1.3" in names and "L0 BETA 0" in names
    run = asm.interpret(lst, x, dtype=torch.float64)
    assert run.units["L0 ALPHA 0.0"].shape == (16, 6)
    assert run.layers[0]["alpha"].shape == (16, 6, 2, 4)

    # Per-channel alpha ablation changes logits deterministically.
    ab = asm.interpret(lst, x, ablate={"L0 ALPHA 0.1": 1.0}, dtype=torch.float64)
    assert not torch.allclose(ab.logits, run.logits, atol=1e-6)
    assert torch.allclose(ab.units["L0 ALPHA 0.1"], torch.ones(16, 6, dtype=torch.float64))

    # Unrolling matches exact interpreter recurrence pre-norm output.
    un = lens.unroll_bkda_layer(lst.layers[0], run.resid["L0 attn"])
    assert torch.allclose(un.o_raw, run.layers[0]["out_raw"], atol=1e-5)

    # RelP-dependent tools fail cleanly until bKDA RelP support is added (even with dead bkda heads).
    with pytest.raises(NotImplementedError):
        relp.relp_attribution(lst, x)
    with pytest.raises(NotImplementedError):
        simplify.simplify(lst, x)
    with pytest.raises(NotImplementedError):
        simplify.canonicalize_gauge(lst)
    with pytest.raises(NotImplementedError):
        unit_graph.unit_graph(lst, cfg, x=x)
    with pytest.raises(NotImplementedError):
        lens.listing_to_spec(lst)
    lst_dead = lst.copy()
    lst_dead.layers[0].ov[:] = 0.0
    with pytest.raises(NotImplementedError):
        lens.listing_to_spec(lst_dead)

    # active_units, unit_head, and unit_key handle per-channel bkda ALPHA units cleanly.
    au = unit_graph.active_units(lst)
    assert "L0 ALPHA 0.0" in au and "L0 ALPHA 1.3" in au and "L0 BETA 0" in au
    assert unit_graph.unit_head("L0 ALPHA 1.3") == 1
    assert unit_graph.unit_key("L0 ALPHA 1.3", 4) == ["alpha", 0, 1, 3]
    assert unit_graph.unit_head("L0 BETA 1") == 1
    assert unit_graph.unit_key("L0 BETA 1", 4) == ["beta", 0, 1]


def test_bkda_interp_patch_ablate_slim_and_frame():
    """Regression: bkda head-level/channel ALPHA patching & ablation (incl. T=1), slim_prep,
    logits_only, pruned/dead heads, and canonical frame fallback."""
    from tga_algzoo.etaoin import frame

    cfg = ModelConfig(
        task="flip_flop",
        seq_len=6,
        arch="khybrid",
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=8,
        kda_decay_lower_bound=-4.0,
        kda_safe_gate=True,
    )
    model = _perturb_B(build_model(cfg, seed=8).eval())
    lst = asm.disassemble(model, np.eye(cfg.d_model))
    x = _batch(cfg, 8)
    base = asm.interpret(lst, x, dtype=torch.float64)
    zero_w = torch.zeros(cfg.d_model, dtype=torch.float64)

    # 1. Head-level ALPHA patch on bkda expands to all D channels of that head, not head 0!
    p_head = asm.interpret(lst, x, dtype=torch.float64, patch={("L0 ALPHA 1", "a"): {"token": zero_w}})
    p_all_ch = asm.interpret(
        lst,
        x,
        dtype=torch.float64,
        patch={(f"L0 ALPHA 1.{c}", "a"): {"token": zero_w} for c in range(4)},
    )
    assert torch.allclose(p_head.logits, p_all_ch.logits, atol=1e-12)
    assert torch.allclose(p_head.layers[0]["alpha"][:, :, 0, :], base.layers[0]["alpha"][:, :, 0, :], atol=1e-12)
    assert not torch.allclose(p_head.layers[0]["alpha"][:, :, 1, :], base.layers[0]["alpha"][:, :, 1, :], atol=1e-6)

    # Single-channel ALPHA patch touches only that channel.
    p_ch = asm.interpret(lst, x, dtype=torch.float64, patch={("L0 ALPHA 0.2", "a"): {"token": zero_w}})
    assert not torch.allclose(p_ch.units["L0 ALPHA 0.2"], base.units["L0 ALPHA 0.2"], atol=1e-6)
    assert torch.allclose(p_ch.units["L0 ALPHA 0.0"], base.units["L0 ALPHA 0.0"], atol=1e-12)

    # Dotted BETA and dotted ALPHA on bgdn raise ValueError.
    with pytest.raises(ValueError, match="BETA"):
        asm.interpret(lst, x, patch={("L0 BETA 0.1", "b"): {"token": zero_w}})
    with pytest.raises(ValueError, match="BETA"):
        asm.interpret(lst, x, ablate={"L0 BETA 0.1": 1.0})
    cfg_gdn = ModelConfig(task="flip_flop", seq_len=6, arch="hybrid", d_model=8, n_layers=2, n_heads=2, mlp_dim=8)
    lst_gdn = asm.disassemble(build_model(cfg_gdn, seed=1).eval(), np.eye(8))
    with pytest.raises(ValueError, match="bkda"):
        asm.interpret(lst_gdn, x, ablate={"L0 ALPHA 0.1": 0.5})
    with pytest.raises(ValueError, match="bkda"):
        asm.interpret(lst_gdn, x, patch={("L0 ALPHA 0.1", "a"): {"token": zero_w}})

    # 2. Head-wide bkda ALPHA ablation with [T], [B, T], [B, 1], [D], and T=1 ([1, D], [B, 1]).
    ab_t = asm.interpret(lst, x, dtype=torch.float64, ablate={"L0 ALPHA 0": torch.linspace(0.2, 0.8, 6, dtype=torch.float64)})
    assert torch.allclose(ab_t.layers[0]["alpha"][0, :, 0, 0], torch.linspace(0.2, 0.8, 6, dtype=torch.float64))
    bt_val = torch.full((8, 6), 0.42, dtype=torch.float64)
    ab_bt = asm.interpret(lst, x, dtype=torch.float64, ablate={"L0 ALPHA 0": bt_val})
    assert torch.allclose(ab_bt.layers[0]["alpha"][:, :, 0, :], torch.full((8, 6, 4), 0.42, dtype=torch.float64))
    b1_val = torch.linspace(0.1, 0.8, 8, dtype=torch.float64).unsqueeze(1)
    ab_b1 = asm.interpret(lst, x, dtype=torch.float64, ablate={"L0 ALPHA 0": b1_val})
    assert torch.allclose(ab_b1.layers[0]["alpha"][:, :, 0, :], b1_val.unsqueeze(-1).expand(8, 6, 4))

    x1 = x[:, :1]
    ch_vec = torch.tensor([[0.1, 0.2, 0.3, 0.4]], dtype=torch.float64)
    ab_t1 = asm.interpret(lst, x1, dtype=torch.float64, ablate={"L0 ALPHA 0": ch_vec})
    assert torch.allclose(ab_t1.layers[0]["alpha"][0, 0, 0, :], ch_vec[0])

    # 3. slim_prep + slim_cache + logits_only on unpruned, partially pruned, and all-dead-head bkda.
    for variant in ("full", "partial", "dead"):
        lv = lst.copy()
        if variant == "partial":
            lv.layers[0].ov[1] = 0.0
        elif variant == "dead":
            lv.layers[0].ov[:] = 0.0
        ref = asm.interpret(lv, x, dtype=torch.float32)
        prep_lo = asm.prepare_listing(lv, device="cpu", dtype=torch.float32, logits_only=True)
        prep_sl = asm.prepare_listing(lv, device="cpu", dtype=torch.float32, slim_prep=True)
        r_lo = asm.interpret(lv, x, prepared=prep_lo, logits_only=True)
        r_sl = asm.interpret(lv, x, prepared=prep_sl, slim_cache=True)
        assert torch.allclose(r_lo.logits, ref.logits, atol=1e-5)
        assert torch.allclose(r_sl.logits, ref.logits, atol=1e-5)

    # 4. Canonical frame fallback runs cleanly on bkda/khybrid and preserves model logits.
    lst_can = asm.parse(frame.disassembly(model, x=x))
    with torch.no_grad():
        assert torch.allclose(asm.interpret(lst_can, x).logits.float(), model(x), atol=1e-5)

    # 5. Bounded-decay unroll_bkda_layer + bkda_slot_to_ov_energy and T == 0 BAR safety.
    from tga_algzoo.analysis import lens

    un_lb = lens.unroll_bkda_layer(
        lst.layers[0], base.resid["L0 attn"], decay_lower_bound=lst.kda_decay_lower_bound
    )
    assert torch.allclose(un_lb.o_raw, base.layers[0]["out_raw"], atol=1e-5)
    energy = lens.bkda_slot_to_ov_energy(un_lb)
    assert energy.shape == (lst.layers[0].heads, lst.layers[0].head_dim, lst.layers[0].head_dim)
    assert torch.isfinite(energy).all()

    r_t0 = asm.interpret(lst, torch.zeros((2, 0), dtype=torch.long), dtype=torch.float64)
    assert r_t0.logits.shape == (2, 0, cfg.output_size)


def test_bkda_asm_header_validation_and_heterogeneous_roundtrip():
    """Regression: decay_lb/safe_gate header validation, heterogeneous khybrid heads/head_dim,
    and sprout OrganismConfig(arch='hybrid', linear_mixer='bkda') disassembly."""
    from sprout.models import HybridTransformer as SproutHybrid
    from sprout.models import OrganismConfig

    # 1. Heterogeneous khybrid (d=16 -> bkda 4x4, btga 2x8) preserves heads/head_dim across text round-trip.
    cfg16 = ModelConfig(
        task="flip_flop",
        seq_len=6,
        arch="khybrid",
        d_model=16,
        n_layers=2,
        n_heads=2,
        mlp_dim=16,
        kda_decay_lower_bound=-4.5,
        kda_safe_gate=True,
    )
    m16 = build_model(cfg16, seed=3).eval()
    lst16 = asm.disassemble(m16, np.eye(16))
    txt16 = asm.format_listing(lst16)
    p16 = asm.parse(txt16)
    assert (p16.heads, p16.head_dim) == (lst16.heads, lst16.head_dim) == (2, 8)
    assert p16.kda_decay_lower_bound == pytest.approx(-4.5) and p16.kda_safe_gate is True
    x = _batch(cfg16, 12)
    with torch.no_grad():
        assert torch.allclose(asm.assemble(p16, "flip_flop")(x), m16(x), atol=1e-5)

    # 2. Custom-head pure bkda preserves heads/head_dim across text round-trip.
    cfg_bk = ModelConfig(
        task="flip_flop",
        seq_len=6,
        arch="bkda",
        d_model=16,
        n_layers=2,
        n_heads=2,
        gdn_heads=4,
        gdn_head_dim=4,
        mlp_dim=16,
    )
    lst_bk = asm.disassemble(build_model(cfg_bk, seed=2).eval(), np.eye(16))
    p_bk = asm.parse(asm.format_listing(lst_bk))
    assert (p_bk.heads, p_bk.head_dim) == (lst_bk.heads, lst_bk.head_dim) == (4, 4)

    # 3. Direct sprout HybridTransformer(arch="hybrid", linear_mixer="bkda") disassembles as "khybrid".
    org = OrganismConfig(
        arch="hybrid",
        linear_mixer="bkda",
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=8,
        input_type="discrete",
        vocab_size=3,
        output_size=2,
        seq_len=6,
    )
    m_org = SproutHybrid(org).eval()
    lst_org = asm.disassemble(m_org, np.eye(8))
    assert lst_org.arch == "khybrid"
    p_org = asm.parse(asm.format_listing(lst_org))
    assert p_org.arch == "khybrid"
    x_org = torch.randint(0, 3, (12, 6), generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        assert torch.allclose(asm.interpret(p_org, x_org).logits.float(), m_org(x_org), atol=1e-5)

    # 4. Header validation rejects invalid decay_lb / safe_gate combinations.
    base_txt = asm.format_listing(lst_org)
    with pytest.raises(SyntaxError, match="safe_gate"):
        asm.parse(base_txt.replace("(readout last)", "(readout last) safe_gate", 1))
    with pytest.raises(SyntaxError, match="decay_lb"):
        asm.parse(base_txt.replace("(readout last)", "(readout last) (decay_lb 1.0)", 1))
    with pytest.raises(SyntaxError, match="safe_gate"):
        asm.parse(base_txt.replace("(readout last)", "(readout last) (decay_lb -6.0) safe_gate", 1))

    btga_cfg = ModelConfig(task="flip_flop", seq_len=6, arch="btga", d_model=8, n_layers=1, n_heads=2, mlp_dim=8)
    btga_txt = asm.format_listing(asm.disassemble(build_model(btga_cfg, seed=0).eval(), np.eye(8)))
    with pytest.raises(SyntaxError, match="decay_lb"):
        asm.parse(btga_txt.replace("(readout all)", "(readout all) (decay_lb -5.0)", 1))


