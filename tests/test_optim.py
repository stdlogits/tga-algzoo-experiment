import copy
import math

import pytest
import torch

from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.models.optim import (
    CONTROL_LR_SCALE,
    DEFAULT_LR,
    FREE_CONTROL_GROUP,
    NORMUONH_LR_RATIO,
    NAdam,
    NorMuonH,
    WSDSchedule,
    apply_schedule,
    build_optimizers,
    split_parameters,
)
from tga_algzoo.models.tasks import sample_batch, step_generator


def test_parameter_partitioning_complete_and_disjoint():
    cfg = ModelConfig(
        task="longest_cycle",
        seq_len=5,
        arch="btga",
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=16,
    )
    model = build_model(cfg, seed=0)
    groups = split_parameters(model)

    by_id = {}
    for gname, params in groups.items():
        for p in params:
            assert id(p) not in by_id, f"Parameter assigned twice: {gname} and {by_id[id(p)]}"
            by_id[id(p)] = gname

    named = dict(model.named_parameters())
    assert len(by_id) == len(named)
    for name, p in named.items():
        assigned = by_id[id(p)]
        if name.endswith(".attn.gate_proj.weight"):
            assert assigned == FREE_CONTROL_GROUP
        elif name == "unembed.weight":
            assert assigned == "nadam"
        elif name in ("embed.weight", "pos_embed.weight") or name.endswith(
            (
                ".pre_attn_norm.weight",
                ".pre_mlp_norm.weight",
                "final_norm.weight",
                ".attn.q_norm.weight",
                ".attn_scale",
                ".mlp_scale",
                "_router.bias",
            )
        ):
            assert assigned == "nadam_gain"
        elif name.endswith("_router.query"):
            assert assigned == "nadam_router"
        else:
            assert assigned == "normuonh", f"Unexpected group {assigned} for {name}"


def test_hyperball_preserves_radius_while_control_moves():
    cfg = ModelConfig(
        task="longest_cycle",
        seq_len=4,
        arch="btga",
        d_model=8,
        n_layers=1,
        n_heads=2,
        mlp_dim=16,
    )
    model = build_model(cfg, seed=1)
    groups = split_parameters(model)
    init_hb_radii = [p.detach().norm().item() for p in groups["normuonh"]]
    init_ctrl_radii = [p.detach().norm().item() for p in groups[FREE_CONTROL_GROUP]]

    optimizers = build_optimizers(model, lr=1e-3)
    for step in range(5):
        x, y = sample_batch("longest_cycle", 4, 64, generator=step_generator(0, step))
        loss = torch.nn.functional.cross_entropy(model(x), y)
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        for opt in optimizers:
            opt.step()

    for p, r0 in zip(groups["normuonh"], init_hb_radii):
        assert math.isclose(p.detach().norm().item(), r0, rel_tol=1e-5, abs_tol=1e-6)

    # Free-norm control gate matrix should be allowed to change Frobenius norm.
    moved = any(
        not math.isclose(p.detach().norm().item(), r0, rel_tol=1e-4)
        for p, r0 in zip(groups[FREE_CONTROL_GROUP], init_ctrl_radii)
    )
    assert moved


def test_zero_lr_preserves_weights_byte_for_byte():
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=4,
        arch="btga",
        d_model=8,
        n_layers=1,
        n_heads=2,
        mlp_dim=8,
    )
    model = build_model(cfg, seed=3)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    optimizers = build_optimizers(model, lr=DEFAULT_LR)
    schedule = WSDSchedule(total_steps=10, warmup_frac=0.1, cooldown_frac=0.2)
    rates = apply_schedule(optimizers, schedule, step=10)
    assert all(r == 0.0 for r in rates.values())

    x, y = sample_batch("2nd_argmax", 4, 32, generator=step_generator(0, 0))
    loss = torch.nn.functional.cross_entropy(model(x), y)
    loss.backward()
    for opt in optimizers:
        opt.step()

    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k]), f"Zero-LR step modified {k}"


def test_nadam_constant_momentum_matches_formula():
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float32))
    lr, mu, beta2, eps = 0.01, 0.95, 0.95, 1e-8
    opt = NAdam([p], lr=lr, momentum=mu, beta2=beta2, eps=eps)

    g1 = torch.tensor([0.5, -0.25], dtype=torch.float32)
    p.grad = g1.clone()
    opt.step()

    m1 = (1 - mu) * g1
    v1 = (1 - beta2) * (g1**2)
    denom1 = torch.sqrt(v1 / (1 - beta2)) + eps
    expected1 = torch.tensor([1.0, -2.0]) - lr * (
        (1 - mu) * g1 / (1 - mu) + mu * m1 / (1 - mu**2)
    ) / denom1
    assert torch.allclose(p.detach(), expected1, atol=1e-6)


def test_wsd_schedule_phases_and_one_minus_sqrt():
    sched = WSDSchedule(total_steps=100, warmup_frac=0.02, cooldown_frac=0.25)
    assert sched.warmup_steps == 2
    assert sched.cooldown_steps == 25
    assert sched.stable_end == 75

    assert sched.phase(1) == "warmup"
    assert math.isclose(sched.multiplier(1), 0.5)
    assert math.isclose(sched.multiplier(2), 1.0)
    assert sched.phase(3) == "stable"
    assert math.isclose(sched.multiplier(75), 1.0)
    assert sched.phase(76) == "cooldown"
    assert math.isclose(sched.multiplier(76), 1.0 - math.sqrt(1 / 25))
    assert math.isclose(sched.multiplier(100), 0.0)


def test_optimizer_rate_ratios():
    cfg = ModelConfig(task="longest_cycle", seq_len=4, arch="btga", d_model=8, n_layers=1, n_heads=2, mlp_dim=8)
    model = build_model(cfg, seed=0)
    optimizers = build_optimizers(model, lr=DEFAULT_LR)
    by_name = {
        g["rate_name"]: g["stable_lr"]
        for opt in optimizers
        for g in opt.param_groups
    }
    assert math.isclose(by_name["nadam"], DEFAULT_LR)
    assert math.isclose(by_name["normuonh"], DEFAULT_LR * NORMUONH_LR_RATIO)
    assert math.isclose(by_name["nadam_gain"], DEFAULT_LR * NORMUONH_LR_RATIO)
    assert math.isclose(by_name[FREE_CONTROL_GROUP], DEFAULT_LR * NORMUONH_LR_RATIO * CONTROL_LR_SCALE)
    assert isinstance(optimizers[0], NorMuonH)
    assert isinstance(optimizers[1], NAdam)


def test_normuonh_state_dict_roundtrip_preserves_trajectory():
    cfg = ModelConfig(task="2nd_argmax", seq_len=4, arch="btga", d_model=8, n_layers=2, n_heads=2, mlp_dim=16)
    m1 = build_model(cfg, seed=5)
    m2 = build_model(cfg, seed=5)
    opts1 = build_optimizers(m1, lr=1e-3)
    opts2 = build_optimizers(m2, lr=1e-3)

    for step in range(3):
        x, y = sample_batch("2nd_argmax", 4, 64, generator=step_generator(0, step))
        for m, opts in ((m1, opts1), (m2, opts2)):
            loss = torch.nn.functional.cross_entropy(m(x), y)
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            loss.backward()
            for opt in opts:
                opt.step()

    # Reload m2 and its optimizers from deep-copied state dicts.
    m2.load_state_dict({k: v.clone() for k, v in m1.state_dict().items()})
    for o1, o2 in zip(opts1, opts2):
        o2.load_state_dict(copy.deepcopy(o1.state_dict()))

    for step in range(3, 6):
        x, y = sample_batch("2nd_argmax", 4, 64, generator=step_generator(0, step))
        for m, opts in ((m1, opts1), (m2, opts2)):
            loss = torch.nn.functional.cross_entropy(m(x), y)
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            loss.backward()
            for opt in opts:
                opt.step()

    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2, atol=1e-6)


@pytest.mark.parametrize("arch", ["hybrid", "bgdn"])
def test_hybrid_and_bgdn_parameter_partitioning_rates_and_hyperball(arch):
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        arch=arch,
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=16,
    )
    model = build_model(cfg, seed=0)
    groups = split_parameters(model)

    by_id = {}
    for gname, params in groups.items():
        for p in params:
            assert id(p) not in by_id
            by_id[id(p)] = gname

    named = dict(model.named_parameters())
    assert len(by_id) == len(named)
    for name, p in named.items():
        assigned = by_id[id(p)]
        if name.endswith(
            (".attn.gate_proj.weight", ".attn.a_proj.weight", ".attn.b_proj.weight", ".attn.g_proj.weight")
        ):
            assert assigned == FREE_CONTROL_GROUP, f"{name} -> {assigned}"
        elif name == "unembed.weight":
            assert assigned == "nadam"
        elif name in ("val_embed.weight", "val_embed.bias") or name.endswith(
            (
                ".pre_attn_norm.weight",
                ".pre_mlp_norm.weight",
                "final_norm.weight",
                ".attn.q_norm.weight",
                ".attn.output_norm.weight",
                ".attn.A_log",
                ".attn.dt_bias",
                ".attn.q_conv.weight",
                ".attn.k_conv.weight",
                ".attn.v_conv.weight",
                ".attn_scale",
                ".mlp_scale",
                "_router.bias",
            )
        ):
            assert assigned == "nadam_gain", f"{name} -> {assigned}"
        elif name.endswith("_router.query"):
            assert assigned == "nadam_router", f"{name} -> {assigned}"
        else:
            assert assigned == "normuonh", f"Unexpected group {assigned} for {name}"

    optimizers = build_optimizers(model, lr=DEFAULT_LR)
    by_name = {
        g["rate_name"]: g["stable_lr"]
        for opt in optimizers
        for g in opt.param_groups
    }
    assert math.isclose(by_name[FREE_CONTROL_GROUP], DEFAULT_LR * NORMUONH_LR_RATIO * CONTROL_LR_SCALE)

    init_hb = [p.detach().norm().item() for p in groups["normuonh"]]
    init_ctrl = [p.detach().norm().item() for p in groups[FREE_CONTROL_GROUP]]

    optimizers = build_optimizers(model, lr=1e-3)
    for step in range(5):
        x, y = sample_batch("2nd_argmax", 5, 64, generator=step_generator(0, step))
        loss = torch.nn.functional.cross_entropy(model(x), y)
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        for opt in optimizers:
            opt.step()

    for p, r0 in zip(groups["normuonh"], init_hb):
        assert math.isclose(p.detach().norm().item(), r0, rel_tol=1e-5, abs_tol=1e-6)
    assert any(not math.isclose(p.detach().norm().item(), r0, rel_tol=1e-4) for p, r0 in zip(groups[FREE_CONTROL_GROUP], init_ctrl))


@pytest.mark.parametrize("arch,expected_b", [("btga", 2), ("hybrid", 2), ("bgdn", 2)])
def test_bilinear_matrices_are_hyperball_and_move_off_identity(arch, expected_b):
    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=5,
        arch=arch,
        d_model=8,
        n_layers=2,
        n_heads=2,
        mlp_dim=12,
    )
    model = build_model(cfg, seed=2)
    groups = split_parameters(model)
    named = dict(model.named_parameters())

    b_params = [p for name, p in named.items() if name.endswith(".attn.qk_bilinear")]
    assert len(b_params) == expected_b
    hb_ids = {id(p) for p in groups["normuonh"]}
    for p in b_params:
        assert id(p) in hb_ids
        assert p.ndim == 3 and p.shape[0] == cfg.n_heads
        for head_b in p.detach():
            assert math.isclose(head_b.norm().item(), math.sqrt(cfg.head_dim), rel_tol=1e-6)

    init_hb = [p.detach().norm(dim=(-2, -1)).clone() for p in groups["normuonh"]]
    optimizers = build_optimizers(model, lr=1e-3)
    for step in range(5):
        x, y = sample_batch("2nd_argmax", 5, 64, generator=step_generator(0, step))
        loss = torch.nn.functional.cross_entropy(model(x), y)
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss.backward()
        for opt in optimizers:
            opt.step()

    for p, r0 in zip(groups["normuonh"], init_hb):
        assert torch.allclose(p.detach().norm(dim=(-2, -1)), r0, rtol=1e-5, atol=1e-6)
    eye = torch.eye(cfg.head_dim).unsqueeze(0).expand(cfg.n_heads, -1, -1)
    assert all(not torch.allclose(p, eye, atol=1e-4) for p in b_params)


def test_build_optimizers_from_named_forwards_compile_to_nadam(monkeypatch):
    """Regression: build_optimizers_from_named passes compile & compile_mode to NAdam too."""
    from tga_algzoo.models import optim as optim_mod

    seen: list[tuple[str, bool, str]] = []
    orig_nm = optim_mod.NorMuonH
    orig_na = optim_mod.NAdam

    def spy_nm(groups, **kwargs):
        seen.append(("NorMuonH", kwargs["compile"], kwargs["compile_mode"]))
        return orig_nm(groups, **{**kwargs, "compile": False})

    def spy_na(groups, **kwargs):
        seen.append(("NAdam", kwargs["compile"], kwargs["compile_mode"]))
        return orig_na(groups, **{**kwargs, "compile": False})

    monkeypatch.setattr(optim_mod, "NorMuonH", spy_nm)
    monkeypatch.setattr(optim_mod, "NAdam", spy_na)

    cfg = ModelConfig(task="2nd_argmax", seq_len=4, arch="btga", d_model=8, n_layers=1, n_heads=2, mlp_dim=8)
    model = build_model(cfg, seed=0)
    opts = optim_mod.build_optimizers_from_named(
        model.named_parameters(),
        lr=1e-3,
        compile=True,
        compile_mode="reduce-overhead",
    )
    assert len(opts) == 2
    assert seen == [
        ("NorMuonH", True, "reduce-overhead"),
        ("NAdam", True, "reduce-overhead"),
    ]


@pytest.mark.parametrize("arch", ["bkda", "khybrid"])
def test_bkda_parameter_partitioning_single_and_batched(arch):
    from tga_algzoo.models.batched import BatchedModel, build_batched_optimizers

    cfg = ModelConfig(task="flip_flop", seq_len=6, arch=arch, d_model=8, n_layers=2, n_heads=2, mlp_dim=8)
    model = build_model(cfg, seed=0)
    groups = split_parameters(model)
    by_id = {id(p): g for g, ps in groups.items() for p in ps}
    named = dict(model.named_parameters())
    assert len(by_id) == len(named)
    for name, p in named.items():
        if name.endswith((".f_proj.weight", ".b_proj.weight", ".g_proj.weight", ".gate_proj.weight")) and ".mlp." not in name:
            assert by_id[id(p)] == FREE_CONTROL_GROUP, f"{name} -> {by_id[id(p)]}"
        elif name.endswith((".A_log", ".dt_bias", ".q_conv.weight", ".k_conv.weight", ".v_conv.weight")):
            assert by_id[id(p)] == "nadam_gain", f"{name} -> {by_id[id(p)]}"
        elif name.endswith(".qk_bilinear"):
            assert by_id[id(p)] == "normuonh", f"{name} -> {by_id[id(p)]}"

    # BatchedModel optimizer grouping should put the same canonical names into the same rate groups.
    bm = BatchedModel(cfg, [model, build_model(cfg, seed=1)])
    b_opts = build_batched_optimizers(bm, lr=1e-3)
    b_by_id = {id(p): g["rate_name"] for opt in b_opts for g in opt.param_groups for p in g["params"]}
    for name, p in bm.canonical_parameters():
        assert b_by_id[id(p)] == by_id[id(named[name])], f"Batched mismatch on {name}"
