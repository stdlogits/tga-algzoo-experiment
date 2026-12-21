import re
from pathlib import Path

import numpy as np
import pytest
import torch

from tga_algzoo import asm
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.tasks import sample_batch, step_generator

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


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c.task)
def test_interpreter_ablation_and_patching(cfg):
    """Each intervention against an edit of the listing that should do the same thing."""
    import copy

    model = build_model(cfg, seed=0).eval()
    x = _batch(cfg, 256)
    lst = asm.disassemble(model)
    run = asm.interpret(lst, x)
    close = lambda a, b: torch.allclose(a, b, atol=1e-9)
    D = cfg.head_dim
    # zeroing an OV or MLP unit is zeroing its write
    edited = copy.deepcopy(lst)
    edited.ov[1, 0, 1, 2] = 0
    if cfg.mlp_dim:
        edited.mlp[0, 1, 2] = 0
    zero = {"L1 OV 0.1": 0.0, **({"L0 MLP 1": 0.0} if cfg.mlp_dim else {})}
    assert close(asm.interpret(lst, x, ablate=zero).logits, asm.interpret(edited, x).logits)
    # ablating a unit with its own activation changes nothing
    own = {n: run.units[n] for n in ("L0 QK 0.1", "L1 OV 0.0")}
    assert close(asm.interpret(lst, x, ablate=own).logits, run.logits)
    # a read that sees every writer replaced by zero reads nothing: the same as zeroing that read
    writers = [w for w in run.writes if not w.startswith(("L1", "L2"))]  # everything written before layer 1
    blank = {w: torch.zeros(cfg.d_model, dtype=torch.float64) for w in writers}
    edited = copy.deepcopy(lst)
    edited.ov[1, 0, 1, 0] = 0      # L1 OV 0.1's gate read
    edited.qk[1, 0, 0, 0] = 0      # L1 QK 0.0's q read
    patched = asm.interpret(lst, x, patch={("L1 OV 0.1", "gate"): blank, ("L1 QK 0.0", "q"): blank})
    assert close(patched.logits, asm.interpret(edited, x).logits)
    # patching a writer with its own write changes nothing
    target = f"L1 OV {1 // D}.{1 % D}"
    same = asm.interpret(lst, x, patch={(target, "v"): {"L0 OV 0.0": run.writes["L0 OV 0.0"]},
                                       ("output", "read"): {"pos": run.writes["pos"]}})
    assert close(same.logits, run.logits)


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c.task)
def test_writer_frame(cfg):
    model = build_model(cfg, seed=0).eval()
    x = _batch(cfg, 512)
    lst = asm.disassemble(model)
    frame, names = asm.writer_frame(lst, x)
    assert np.allclose(frame.Q.T @ frame.Q, np.eye(cfg.d_model), atol=1e-9)
    assert sum(frame.blocks) == cfg.d_model and len(names) == len(frame.blocks) and names[0] == "one"
    moved = asm.reframe(lst, frame)
    assert np.allclose(moved.qk, asm.disassemble(model, frame).qk, atol=1e-6)
    assert torch.allclose(asm.interpret(moved, x).logits, asm.interpret(lst, x).logits, atol=1e-4)
    # the constant is the embedding's mean, and the first block holds it
    emb = sum(asm.interpret(moved, x).writes[s] for s in ("token", "x", "pos") if s in asm.interpret(moved, x).writes)
    mean = emb.reshape(-1, cfg.d_model).mean(0)
    assert mean[0] > 0 and mean[1:].abs().max() < 1e-6 * mean[0]
    assert asm.block_comment(names).startswith("; blocks by first writer: (d 0) the constant")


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
