import copy
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from tga_algzoo import asm
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.tasks import sample_batch, step_generator

CONFIGS = [
    ModelConfig(task="hist", seq_len=6, arch="btga", d_model=8, n_layers=2, n_heads=2, mlp_dim=6),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="btga", d_model=4, n_layers=2, n_heads=1, mlp_dim=0),
    ModelConfig(task="longest_cycle", seq_len=4, arch="btga", d_model=6, n_layers=3, n_heads=3, mlp_dim=4, input_range=4),
    ModelConfig(task="count_prev", seq_len=5, arch="btga", d_model=4, n_layers=2, n_heads=2, mlp_dim=3, causal=True),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="hybrid", d_model=4, n_layers=2, n_heads=1, mlp_dim=0),
    ModelConfig(task="dyck", seq_len=6, arch="hybrid", d_model=8, n_layers=2, n_heads=2, mlp_dim=4),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="bgdn", d_model=4, n_layers=2, n_heads=2, mlp_dim=4),
    ModelConfig(task="count_prev", seq_len=5, arch="bgdn", d_model=6, n_layers=2, n_heads=2, mlp_dim=0),
]


def _batch(cfg, n=128):
    x, _ = sample_batch(cfg.task, cfg.seq_len, n, generator=step_generator(0, 0), input_range=cfg.input_range)
    return x


def _listings_equal(a: asm.Listing, b: asm.Listing) -> bool:
    for attr in ("arch", "n", "readout", "causal", "pos_embed", "heads", "head_dim", "mlp_dim", "d", "vocab", "out", "conv_size"):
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
