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
    lst = asm.disassemble(model)                               # the canonical frame
    text = asm.format_listing(lst)
    back = asm.parse(text)
    assert asm.format_listing(back) == text
    assert all(np.array_equal(getattr(lst, k), getattr(back, k)) for k in ARRAYS)
    again = asm.assemble(back, cfg.task)
    eye = np.eye(cfg.d_model)
    assert asm.format_listing(asm.disassemble(again, eye)) == text   # disassemble(assemble(P)) is P
    assert asm.format_listing(asm.disassemble(again)) == text        # and P is still canonical
    with torch.no_grad():
        y = model(x)
        assert torch.allclose(again(x), y, atol=1e-4)
        assert torch.allclose(asm.interpret(back, x).logits.float(), y, atol=1e-4)
        # any orthonormal frame, and the model's own coordinates, assemble to the same function
        Q, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(cfg.d_model, cfg.d_model)))
        for R in (Q, eye):
            rot = asm.parse(asm.format_listing(asm.disassemble(model, R)))
            assert torch.allclose(asm.assemble(rot, cfg.task)(x), y, atol=1e-4)
        assert np.allclose(asm.reframe(asm.disassemble(model, eye), Q).qk, asm.disassemble(model, Q).qk, atol=1e-6)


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


def test_the_doc_listing_counts():
    """docs/etaoin.md's hist listing, with its MLP letters filled in: layer 0's attention counts each value."""
    doc = (Path(__file__).parent.parent / "docs" / "etaoin.md").read_text()
    src = re.search(r"```scheme\n(.*?)```", doc, re.DOTALL).group(1)
    src = re.sub(r"\b[abc]\b", "1", src).replace("...", "")
    lst = asm.parse(src)
    assert lst.d == 10 and lst.vocab == 4 and lst.n_layers == 1
    cfg = ModelConfig(task="hist", seq_len=6)
    x = _batch(cfg, 512)
    run = asm.interpret(lst, x)
    r = run.writes["token"] + run.writes["pos"] + sum(run.writes[f"L0 OV 0.{c}"] for c in range(10))
    counts = torch.stack([(x == c).sum(-1) for c in range(4)], -1)[:, None, :].double()
    assert (r[..., 5:9] - counts).abs().max() < 0.01           # (d 5 + c) is the count of c
    with torch.no_grad():
        assert torch.allclose(asm.assemble(lst, "hist")(x), run.logits.float(), atol=1e-4)


@pytest.mark.parametrize("bad", [
    "(tga (n 2) (readout all) (h 1 2) (mlp 0) (tok 2) (out 3) (d 2))\n(embed (tok 0 (d 2)))",
    "(tga (n 2) (readout all) (h 1 2) (mlp 0) (tok 2) (out 3) (d 2))\n(embed (tok 0 (d 0 1)))",
    "(tga (n 2) (readout all) (h 1 2) (mlp 0) (tok 2) (out 3) (d 1 1))",
    "(tga (n 2) (readout all) (h 1 2) (mlp 0) (tok 2) (out 3) (d 2))\n(embed (tok 0 (+ 1 (d 0))))",
    "(tga (n 2) (readout all) (h 1 2) (mlp 0) (tok 2) (out 3) (d 2))\n(embed (tok 0 (* a (d 0))))",
    "(tga (n 2) (readout all) (h 1 3) (mlp 0) (tok 2) (out 3) (d 2))",
    "(tga (n 2) (readout all) (h 1 2) (mlp 0) (out 3) (d 2))",
])
def test_bad_listings(bad):
    with pytest.raises(SyntaxError):
        asm.parse(bad)


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c.task)
def test_a_run_from_a_base_is_the_same_run(cfg):
    lst = asm.disassemble(build_model(cfg, seed=0).eval(), np.eye(cfg.d_model))
    x = _batch(cfg)
    base = asm.interpret(lst, x)
    means = asm.unit_means(base)
    last = lst.n_layers - 1
    last_ov = f"L{last} OV 0.0"
    writer = next(u for u in means if "OV" in u)
    cases = [{"ablate": {f"L{last} QK 0.0": means[f"L{last} QK 0.0"]}},
             {"ablate": {last_ov: means[last_ov]}},
             {"ablate": {"L0 OV 0.0": means["L0 OV 0.0"]}},
             {"patch": {("output", "read"): {writer: base.writes[writer].mean(0)}}},
             {"patch": {(f"L{last} QK 0.0", "q"): {"pos": base.writes["pos"].mean(0)}}}]
    if lst.mlp_dim:
        mlp = f"L{last} MLP 0"
        cases.append({"ablate": {mlp: means[mlp]}})
    for kw in cases:
        fresh = asm.interpret(lst, x, **kw)
        again = asm.interpret(lst, x, base=base, **kw)
        assert torch.equal(fresh.logits, again.logits)
        assert all(torch.equal(fresh.resid[s], again.resid[s]) for s in fresh.resid)
        assert all(torch.equal(fresh.units[u], again.units[u]) for u in fresh.units)
        chained = asm.interpret(lst, x, base=again, **kw)   # nothing differs: only the readout reruns
        assert torch.equal(chained.logits, fresh.logits)
    with pytest.raises(ValueError):
        asm.interpret(lst, x.clone(), base=base)
