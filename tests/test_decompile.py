import numpy as np
import pytest
import torch

from tga_algzoo.decompile import (
    Decompiler,
    binned_r2,
    closed_form_z,
    decompile_report,
    format_decompile_report,
    output_tokens,
    run_position_free_l0,
)
from tga_algzoo.decompile_graph import all_functions, decompile_graph_report, format_decompile_graph_report, graph_features
from tga_algzoo.models import ModelConfig, build_model


def _tiny(eot: bool, heads: int, hidden: bool = False) -> tuple:
    cfg = ModelConfig(
        task="2nd_argmax", seq_len=6, arch="tga", d_model=8, n_layers=2, n_heads=heads, n_kv_heads=heads, mlp_dim=8, eot_token=eot,
        eot_hidden=hidden,
    )
    return build_model(cfg, seed=0).eval(), cfg


@pytest.mark.parametrize("eot,hidden", [(False, False), (True, False), (True, True)])
def test_position_free_l0_is_exact_when_positions_agree(eot, hidden):
    model, cfg = _tiny(eot, 2, hidden)
    with torch.no_grad():
        model.pos_embed.weight[: cfg.seq_len] = model.pos_embed.weight[0].clone()
    x = torch.randn(64, cfg.seq_len, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        logits, cache = model.forward_with_cache(x)
        assert torch.allclose(run_position_free_l0(model, cfg, x), logits, atol=1e-5)
        D = Decompiler(model, cfg, n_fit=2_000, n_bins=20)
        write = model.blocks[0].attn.o_proj(cache.layers[0].ov_units)[:, : cfg.seq_len]
        assert torch.allclose(D.l0_writes(x).sum(2), write, atol=1e-5)


def test_closed_form_reduces_to_mean_gap():
    # uniform weights and psi(d) = d (self term 0): z_i = (sum_{j != i} (x_j - x_i)) / n = mean(x) - x_i
    p = {k: torch.tensor(v) for k, v in dict(kappa=0.0, mu=0.0, sig=1.0, A=0.0, tau=1.0, B=1.0, C=0.0, ls=0.0, ps=0.0).items()}
    x = torch.randn(32, 7)
    assert torch.allclose(closed_form_z(x, p), x.mean(-1, keepdim=True) - x, atol=1e-5)


def test_binned_r2_of_a_function_of_an_integer_key():
    k = torch.randint(0, 5, (4000,))
    assert binned_r2(k.float() ** 2, k) == pytest.approx(1.0, abs=1e-6)
    assert binned_r2(torch.randn(4000), k) < 0.02
    # held out: many cells of pure noise do not raise R^2
    assert binned_r2(torch.randn(4000), torch.randn(4000), torch.randn(4000), bins=20) < 0.02
    # a key laid out like token positions (period 10 in the flattened order) is still read
    pos = torch.arange(10).repeat(400)
    assert binned_r2(pos.float().sin(), pos) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("eot,heads,hidden", [(False, 1, False), (True, 2, False), (True, 1, True)])
def test_decompile_report_and_format(eot, heads, hidden):
    model, cfg = _tiny(eot, heads, hidden)
    rep = decompile_report(model, cfg, n_eval=2_000, n_fit=2_000, fit_steps=10)
    for key in ("position_free_l0", "pointer"):
        assert 0.0 <= rep[key]["agree"] <= 1.0
    assert len(rep["context"]) == heads
    one = sum(h["numbers_kept"] for h in rep["context"]) == 1
    assert "ridge" in rep and (rep["ridge"].get("form") == "units") != one and ("closed_form" in rep) == one
    assert {u["unit"] for u in rep["units"]} == {"q", "k", "v", "gate", "OV", "MLP"}
    text = format_decompile_report(rep)
    assert "state program" in text and "units:" in text


def test_eot_state_is_exact_when_positions_agree():
    cfg = ModelConfig(task="median", seq_len=5, arch="tga", d_model=8, n_layers=2, n_heads=1, n_kv_heads=1, mlp_dim=8, eot_token=True)
    model = build_model(cfg, seed=0).eval()
    with torch.no_grad():
        model.pos_embed.weight[: cfg.seq_len] = model.pos_embed.weight[0].clone()
        x = torch.randn(64, cfg.seq_len, generator=torch.Generator().manual_seed(1))
        _, cache = model.forward_with_cache(x)
        D = Decompiler(model, cfg, n_fit=2_000, n_bins=20)
        assert torch.allclose(D.eot_resid(x), cache.layers[0].resid_out[:, -1], atol=1e-5)


@pytest.mark.parametrize("n", [5, 6])
def test_median_decompile_report(n):
    cfg = ModelConfig(task="median", seq_len=n, arch="tga", d_model=8, n_layers=2, n_heads=1, n_kv_heads=1, mlp_dim=8, eot_token=True)
    model = build_model(cfg, seed=0).eval()
    rep = decompile_report(model, cfg, n_eval=2_000, n_fit=2_000, fit_steps=10, units=False)
    assert rep["k"] == (2 if n % 2 == 0 else 1)
    for key in ("state_readout", "soft_pointer", "soft_pointer_readout_query"):
        assert rep["pointer"][key]["rmse_vs_network"] >= 0.0
    if "ridge" in rep:
        assert rep["ridge"]["soft"]["lambda"] > 0.0
        assert ("soft" in rep["closed_form"]) if rep["ridge"].get("form") != "units" else ("closed_form" not in rep)
    assert "soft pointer" in format_decompile_report(rep)


def test_output_tokens_picks_the_middle():
    x = torch.tensor([[3.0, -1.0, 0.5, 2.0, 0.0]])
    assert output_tokens(x, torch.tensor([0.5]), 1).nonzero()[:, 1].tolist() == [2]
    assert sorted(output_tokens(x, torch.tensor([0.25]), 2).nonzero()[:, 1].tolist()) == [2, 4]


def test_graph_features_of_a_known_function():
    f = graph_features(torch.tensor([[1, 2, 0, 0]]))  # cycle 0 -> 1 -> 2 -> 0, node 3 feeds node 0
    assert f["f2"].tolist() == [[2, 0, 1, 1]]
    assert f["indeg"].tolist() == [[2, 1, 1, 0]]
    assert f["preds"].tolist() == [[0b1100, 0b0001, 0b0010, 0]]
    assert f["on_cycle"].tolist() == [[1, 1, 1, 0]]
    assert f["cycle_len"].tolist() == [[3, 3, 3, 3]]
    assert len(all_functions(3)) == 27


def test_graph_decompile_is_exact_with_every_direction():
    cfg = ModelConfig(task="longest_cycle", seq_len=4, arch="tga", d_model=2, n_layers=2, n_heads=1, n_kv_heads=1, mlp_dim=0, eot_token=True)
    model = build_model(cfg, seed=0).eval()
    rep = decompile_graph_report(model, cfg)
    assert rep["n_inputs"] == 256
    assert rep["context_agree"][-1] == 1.0  # k = d keeps the whole write
    assert set(rep["l0_heads"][0]["mass_by_relation"]) >= {"successor", "predecessor", "eot"}
    assert "symbolic states" in format_decompile_graph_report(rep)
    assert rep["readout"]["rebuilt_agree"] == 1.0  # the layer-1 readout rebuilt by hand matches the network
    assert rep["readout"]["local_rule"]["acc"] == 1.0  # at n = 4 the largest local cycle (else 4) is exact


def test_pair_program_is_exact_up_to_six_nodes():
    from tga_algzoo.decompile_graph import pair_program, pair_tests
    from tga_algzoo.tasks import get_task

    # 0 -> 1 -> 2 -> 3 -> 0 (4-cycle), 4 <-> 5
    t = pair_tests(graph_features(torch.tensor([[1, 2, 3, 0, 5, 4]])))
    assert (t["four"].item(), t["five"].item(), t["n_cycle"].item()) == (4, 0, False)
    for n in (4, 5):
        x = all_functions(n)
        assert torch.equal(pair_program(graph_features(x)), get_task("longest_cycle").fn(x))


def test_graph_readout_mlp_stand_ins():
    cfg = ModelConfig(task="longest_cycle", seq_len=4, arch="tga", d_model=4, n_layers=2, n_heads=1, n_kv_heads=1, mlp_dim=4, eot_token=True)
    rep = decompile_graph_report(build_model(cfg, seed=0).eval(), cfg)
    assert set(rep["readout"]["readout_mlp_stand_in"]) == {"linear", "quadratic", "named"}
    assert rep["readout"]["pair_program"]["acc"] == 1.0
    assert "pair program" in format_decompile_graph_report(rep)


def test_cycle_class_reads_short_cycles_from_one_node():
    from tga_algzoo.decompile_graph import cycle_class, graph_features

    # 0 -> 0 (fixed), 1 <-> 2, 3 -> 4 -> 5 -> 3, 6 -> 3
    x = torch.tensor([[0, 2, 1, 4, 5, 3, 3]])
    assert cycle_class(graph_features(x)).tolist() == [[1, 2, 2, 3, 3, 3, 0]]


def test_zoo_plan_matches_arc_grid():
    from tga_algzoo.zoo import Cell, arc_params, cells, twin_config, tga_params

    assert len(cells()) == 116
    assert arc_params("2nd_argmax", 16, 10) == 432  # ARC's example model
    assert arc_params("median", 32, 5) == 1088
    cfg = twin_config("2nd_argmax", 16, 10)
    assert cfg.eot_token and cfg.n_layers == 2 and 0.8 < tga_params(cfg) / 432 < 1.25
    assert Cell("median", 2, 5).run(0) == Cell("median", 4, 5).run(0)  # cells below the smallest TGA share it
    assert Cell("median", 2, 5).run(0, 524_288) == Cell("median", 2, 5).run(0).replace("_s0", "_t524288_s0")
    # other readouts keep the EOT twin's shape and add a suffix
    for ro, suffix in (("none", "_noeot_s0"), ("hidden", "_eothid_s0")):
        c = Cell("2nd_argmax", 16, 10, ro)
        assert c.run(0) == Cell("2nd_argmax", 16, 10).run(0).replace("_s0", suffix)
        assert (c.config.d_model, c.config.mlp_dim) == (cfg.d_model, cfg.mlp_dim)
    assert not Cell("2nd_argmax", 16, 10, "none").config.eot_token and Cell("2nd_argmax", 16, 10, "hidden").config.eot_hidden


def test_exported_program_matches_closed_form():
    from tga_algzoo.decompile import closed_form_z
    from tga_algzoo.zoo import _program_text

    p = {"kappa": 2.2, "mu": 0.67, "sig": 0.83, "A": 1.17, "tau": 0.34, "B": 0.70, "C": -0.59, "ls": -0.51, "ps": 10.5}
    ctx = {"name": "program"}
    rep = {"task": "2nd_argmax", "seq_len": 6, "k": 1, "depth": "closed form", "n_eval": 1, "network_acc": 1.0,
           "position_free_l0": {"agree": 1.0}, "context": [{"numbers_kept": 1}], "pointer": {"head": 0, "agree": 1.0},
           "ridge": {"alpha": 1.9, "beta": -1.6, "agree": 1.0}, "closed_form": {"params": p, "agree": 1.0, "r2_vs_network_z": 1.0}}
    _, py = _program_text("cell", rep)
    exec(py, ctx)
    x = torch.randn(512, 6, generator=torch.Generator().manual_seed(3))
    ref = closed_form_z(x, {k: torch.tensor(v) for k, v in p.items()})
    assert np.allclose(ctx["z"](x.numpy()), ref.numpy(), atol=1e-4)
    assert (ctx["answer"](x.numpy())[:, 0] == ref.abs().argmin(-1).numpy()).all()


def test_zoo_export_ships_every_seed(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    pytest.importorskip("safetensors")
    import json
    from pathlib import Path

    from tga_algzoo.train import TrainConfig, save_checkpoint
    from tga_algzoo.zoo import FAMILIES, Cell, export, load_twin

    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    c = Cell("median", FAMILIES["median"]["hidden"][0], FAMILIES["median"]["seq"][0])
    scores = {"0": 0.3, "1": 0.1, "2": 0.2}
    for s in map(int, scores):
        model = build_model(c.config, seed=s)
        save_checkpoint(tmp_path / "runs" / c.run(s) / "checkpoint.pt", model, c.config, TrainConfig(seed=s),
                        step=0, eval_metrics={})
        (tmp_path / "summary").mkdir(exist_ok=True)
        (tmp_path / "summary" / f"{c.run(s)}.json").write_text(json.dumps(
            {"task": "median", "seq_len": c.seq_len, "error": "not decompiled in this test", "level": 0,
             "depth": "network only", "fidelity": None}))
    sel = [{"cell": c.name, "task": c.task, "hidden": c.hidden, "seq_len": c.seq_len, "best_seed": 1, "run": c.run(1),
            "metric": "rmse", "by_seed": scores}]
    (tmp_path / "select.json").write_text(json.dumps(sel))
    out = tmp_path / "export"
    rows = export(str(tmp_path / "select.json"), str(out), runs_dir=str(tmp_path / "runs"), summary_dir=str(tmp_path / "summary"))

    cell_dir = out / rows[0]["path"]
    meta = json.loads((cell_dir / "cell.json").read_text())
    assert meta["best_seed"] == 1 and [e["seed"] for e in meta["seeds"]] == [0, 1, 2]
    for s in (0, 1, 2):
        assert (cell_dir / f"seed{s}" / "model.safetensors").exists() and (cell_dir / f"seed{s}" / "program.md").exists()
    for seed, want in ((None, 1), (2, 2)):
        model, _ = load_twin(cell_dir, seed=seed)
        ref = build_model(c.config, seed=want)
        assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), ref.state_dict().values()))
    assert "(seed 1)" in (out / "README.md").read_text()


def test_unit_ridge_recovers_a_curved_ridge():
    from tga_algzoo.decompile import _agree, fit_unit_ridge, top_mask, unit_ridge_z

    g = torch.Generator().manual_seed(0)
    x = torch.randn(6000, 6, generator=g)
    c = torch.randn(6000, 6, 2, generator=g)
    z = c[..., 0] - torch.nn.functional.silu(2 * x) + 0.5 * c[..., 1]  # the answer is the token nearest this curved ridge
    ref = top_mask(-z.abs(), 1)
    u = torch.cat([c, x[..., None]], -1)
    _, a_lin = fit_unit_ridge(u, ref, K=0, steps=600, starts=1)
    prm, a_unit = fit_unit_ridge(u, ref, K=1, steps=600, starts=1)
    assert a_unit > 0.9 and a_unit > a_lin
    assert _agree(top_mask(-unit_ridge_z(u, prm).abs(), 1), ref) > 0.9
