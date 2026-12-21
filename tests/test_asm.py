import re
from pathlib import Path

import numpy as np
import pytest
import torch

from tga_algzoo import asm
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.tasks import sample_batch, step_generator
from tga_algzoo.unit_graph import unit_forward, unit_means

ARRAYS = ("embed", "pos", "qk", "gamma", "ov", "mlp", "reads")
CONFIGS = [
    ModelConfig(task="hist", seq_len=6, arch="tga", d_model=8, n_layers=2, n_heads=2, mlp_dim=6),
    ModelConfig(task="2nd_argmax", seq_len=5, arch="tga", d_model=4, n_layers=2, n_heads=1, mlp_dim=0),
    ModelConfig(task="longest_cycle", seq_len=4, arch="tga", d_model=6, n_layers=3, n_heads=3, mlp_dim=4,
                input_range=4),
    ModelConfig(task="count_prev", seq_len=5, arch="tga", d_model=4, n_layers=2, n_heads=2, mlp_dim=3, causal=True),
]


def _batch(cfg, n=128):
    x, _ = sample_batch(cfg.task, cfg.seq_len, n, generator=step_generator(0, 0), input_range=cfg.input_range)
    return x


def test_reader():
    assert asm.read("(a (b 1.5) -2) ; note\n(c)") == [["a", ["b", 1.5], -2.0], ["c"]]
    with pytest.raises(SyntaxError):
        asm.read("(a (b)")
    with pytest.raises(SyntaxError):
        asm.read("a)")
    assert [asm.num(v) for v in (0.0, 30.0, 0.1, 1 / 3, 1e-8)] == ["0", "30", "0.1", "0.33333334", "1e-08"]


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c.task)
def test_round_trips(cfg):
    model = build_model(cfg, seed=0).eval()
    x = _batch(cfg)
    lst = asm.disassemble(model)
    text = asm.format_listing(lst)
    back = asm.parse(text)
    assert asm.format_listing(back) == text
    assert all(np.array_equal(getattr(lst, k), getattr(back, k)) for k in ARRAYS)
    again = asm.assemble(back, cfg.task)
    assert asm.format_listing(asm.disassemble(again)) == text  # disassemble(assemble(P)) is P
    with torch.no_grad():
        y = model(x)
        assert torch.allclose(again(x), y, atol=1e-4)
        assert torch.allclose(asm.interpret(back, x).logits.float(), y, atol=1e-4)
        # any orthonormal frame, in blocks, assembles to the same function
        Q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(cfg.d_model, cfg.d_model)))
        rot = asm.disassemble(model, asm.Frame(Q, [1, cfg.d_model - 1]))
        assert "(d 1 " + str(cfg.d_model - 1) + ")" in asm.format_listing(rot)
        assert torch.allclose(asm.assemble(asm.parse(asm.format_listing(rot)), cfg.task)(x), y, atol=1e-4)


@pytest.mark.parametrize("cfg", [c for c in CONFIGS if not c.causal], ids=lambda c: c.task)
def test_interpreter_ablates_and_patches_like_unit_graph(cfg):
    model = build_model(cfg, seed=0).eval()
    x = _batch(cfg, 256)
    lst = asm.disassemble(model)
    with torch.no_grad():
        base = unit_forward(model, x)
        means = unit_means(base, model)
        keys = [("qk", 0, 0, 1), ("ov", 1, 0), ("mlp", 0, 1) if cfg.mlp_dim else ("ov", 0, 1)]
        y_ug = unit_forward(model, x, set(keys), means).logits
        wm = {k: v.mean(0) for k, v in base.writes.items()}
        target = ("ov", 1, 1)
        p_ug = unit_forward(model, x, patch={(target, "gate"): ["L0 OV 0.0"], (("out",), "output"): ["pos"]},
                            write_means=wm).logits
    run = asm.interpret(lst, x)
    m = asm.unit_means(run)
    dh = cfg.head_dim
    names = ["L0 QK 0.1", "L1 OV 0.0", "L0 MLP 1" if cfg.mlp_dim else "L0 OV 0.1"]
    y = asm.interpret(lst, x, ablate={n: m[n] for n in names}).logits
    wmi = {k: v.mean(0) for k, v in run.writes.items()}
    p = asm.interpret(lst, x, patch={(f"L1 OV {1 // dh}.{1 % dh}", "gate"): {"L0 OV 0.0": wmi["L0 OV 0.0"]},
                                     ("output", "read"): {"pos": wmi["pos"]}}).logits
    last = (lambda t: t[:, -1]) if cfg.readout == "all" else (lambda t: t)
    assert torch.allclose(last(y).float(), y_ug, atol=1e-4)
    assert torch.allclose(last(p).float(), p_ug, atol=1e-4)
    assert not torch.allclose(y_ug, base.logits, atol=1e-3)  # the ablation did something


def test_the_doc_listing_counts():
    """docs/L.md's hist listing, with its MLP letters filled in: layer 0's attention counts each value."""
    doc = (Path(__file__).parent.parent / "docs" / "L.md").read_text()
    src = re.search(r"```scheme\n(.*?)```", doc, re.DOTALL).group(1)
    src = re.sub(r"\b[abc]\b", "1", src).replace("...", "")
    lst = asm.parse(src)
    assert lst.blocks == [1, 4, 4, 1] and lst.vocab == 4 and lst.n_layers == 1
    cfg = ModelConfig(task="hist", seq_len=6)
    x = _batch(cfg, 512)
    run = asm.interpret(lst, x)
    r = run.writes["token"] + run.writes["pos"] + sum(run.writes[f"L0 OV 0.{c}"] for c in range(10))
    counts = torch.stack([(x == c).sum(-1) for c in range(4)], -1)[:, None, :].double()
    assert (r[..., 5:9] - counts).abs().max() < 0.01           # (d 2 c) is the count of c
    with torch.no_grad():
        assert torch.allclose(asm.assemble(lst, "hist")(x), run.logits.float(), atol=1e-4)


@pytest.mark.parametrize("bad", [
    "(tga (n 2) (readout all) (h 1 2) (mlp 0) (tok 2) (out 3) (d 2))\n(embed (tok 0 (d 0 2)))",
    "(tga (n 2) (readout all) (h 1 2) (mlp 0) (tok 2) (out 3) (d 2))\n(embed (tok 0 (+ 1 (d 0 0))))",
    "(tga (n 2) (readout all) (h 1 2) (mlp 0) (tok 2) (out 3) (d 2))\n(embed (tok 0 (* a (d 0 0))))",
    "(tga (n 2) (readout all) (h 1 3) (mlp 0) (tok 2) (out 3) (d 2))",
    "(tga (n 2) (readout all) (h 1 2) (mlp 0) (out 3) (d 2))",
])
def test_bad_listings(bad):
    with pytest.raises(SyntaxError):
        asm.parse(bad)
