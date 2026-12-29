import pytest
import torch

from tga_algzoo.analysis.inspect import format_report, inspect_model, unit_cleanliness
from tga_algzoo.models import ModelConfig
from tga_algzoo.models.train import (
    TrainConfig,
    evaluate,
    evaluate_weight_noise,
    load_checkpoint,
    train,
)


def test_unit_cleanliness_separates_sparse_from_gaussian():
    gen = torch.Generator(device="cpu").manual_seed(0)
    # Sparse coordinate-aligned spikes: high kurtosis before rotation, much lower after.
    mask = (torch.rand((4096, 16), generator=gen) < 0.05).float()
    sparse = mask * (torch.randn((4096, 16), generator=gen).abs() + 1.0)
    s_stats = unit_cleanliness(sparse, generator=gen)
    assert s_stats["kurt_med"] > 10.0
    assert s_stats["kurt_med"] > 3.0 * s_stats["rot_kurt_med"]

    # Isotropic Gaussian: ~0 excess kurtosis before and after rotation.
    gauss = torch.randn((4096, 16), generator=gen)
    g_stats = unit_cleanliness(gauss, generator=gen)
    assert abs(g_stats["kurt_med"]) < 0.3
    assert abs(g_stats["rot_kurt_med"]) < 0.3


def test_train_eval_inspect_smoke_discrete(tmp_path):
    model_cfg = ModelConfig(
        task="longest_cycle",
        seq_len=3,
        d_model=6,
        n_layers=2,
        n_heads=2,
        mlp_dim=8,
    )
    train_cfg = TrainConfig(
        steps=15,
        batch_size=64,
        lr=1e-3,
        eval_every=10,
        seed=0,
        data_seed=0,
        device="cpu",
    )
    run_dir = tmp_path / "lc3_smoke"
    res = train(model_cfg, train_cfg, run_dir, verbose=False)
    assert (run_dir / "checkpoint.pt").exists()
    assert (run_dir / "metrics.jsonl").exists()
    assert res["eval_metrics"]["exact"] is True
    assert res["eval_metrics"]["n_eval"] == 27

    model, cfg, payload = load_checkpoint(run_dir / "checkpoint.pt", device="cpu")
    assert payload["step"] == 15
    ev = evaluate(model, cfg, device="cpu")
    assert ev["exact"] is True
    assert 0.0 <= ev["accuracy"] <= 1.0

    noise_rows = evaluate_weight_noise(model, cfg, [0.01], n_trials=4)
    assert len(noise_rows) == 1
    assert "accuracy_mean" in noise_rows[0]

    report = inspect_model(model, cfg, top_examples=2, top_units=2)
    text = format_report(report)
    assert "L0" in text and "L1" in text


def test_every_token_readout(tmp_path):
    model_cfg = ModelConfig(task="hist", seq_len=4, d_model=8, n_layers=1, n_heads=1, mlp_dim=8)
    train_cfg = TrainConfig(steps=10, batch_size=64, lr=1e-3, eval_every=10, seed=0, data_seed=0, device="cpu")
    res = train(model_cfg, train_cfg, tmp_path / "hist_smoke", verbose=False)
    assert res["eval_metrics"]["exact"] is True
    assert res["eval_metrics"]["n_eval"] == 4**4 * 4  # every token of every input counts
    model, _cfg, _ = load_checkpoint(tmp_path / "hist_smoke" / "checkpoint.pt", device="cpu")
    assert model(torch.zeros(2, 4, dtype=torch.long)).shape == (2, 4, 5)  # counts 0..4 at each token


def test_train_eval_inspect_smoke_continuous_and_rnn(tmp_path):
    for arch, n_layers in (("btga", 1), ("hybrid", 2), ("bgdn", 1), ("khybrid", 2), ("bkda", 1), ("rnn", 1)):
        model_cfg = ModelConfig(
            task="2nd_argmax",
            seq_len=4,
            arch=arch,
            d_model=8,
            n_layers=n_layers,
            n_heads=2,
            mlp_dim=8,
        )
        train_cfg = TrainConfig(
            steps=10,
            batch_size=64,
            lr=1e-3,
            eval_every=10,
            eval_samples=256,
            device="cpu",
        )
        run_dir = tmp_path / f"2nd_{arch}"
        train(model_cfg, train_cfg, run_dir, verbose=False)
        model, cfg, _ = load_checkpoint(run_dir / "checkpoint.pt", device="cpu")
        report = inspect_model(model, cfg, n_samples=256, top_examples=2, top_units=2)
        text = format_report(report)
        assert len(text) > 0
        if arch == "btga":
            assert "L0" in text and "B_h:" in text
        if arch == "hybrid":
            assert (
                "L0(bgdn)" in text
                and "L1(btga)" in text
                and "GDN:" in text
                and "L0 B_h:" in text
                and "L1 B_h:" in text
            )
        if arch == "bgdn":
            assert "L0" in text and "GDN:" in text and "L0 B_h:" in text
        if arch == "khybrid":
            assert (
                "L0(bkda)" in text
                and "L1(btga)" in text
                and "KDA:" in text
                and "L0 B_h:" in text
                and "L1 B_h:" in text
            )
        if arch == "bkda":
            assert "L0" in text and "KDA:" in text and "L0 B_h:" in text


@pytest.mark.parametrize(
    "arch,task,n",
    [
        ("btga", "longest_cycle", 4),
        ("hybrid", "2nd_argmax", 5),
        ("hybrid", "dyck2", 6),
        ("bgdn", "running_max", 5),
    ],
)
def test_batched_multi_seed_matches_single_seed(tmp_path, arch: str, task: str, n: int):
    from tga_algzoo.models.batched import BatchedModel, train_batched
    from tga_algzoo.models import build_model
    from tga_algzoo.models.tasks import sample_batch, step_generator

    cfg = ModelConfig(task=task, seq_len=n, arch=arch, d_model=8, n_layers=2, n_heads=2, mlp_dim=16)
    seeds = [0, 1, 2]

    # Exact step-0 forward parity
    singles = [build_model(cfg, seed=s) for s in seeds]
    bm = BatchedModel(cfg, [build_model(cfg, seed=s) for s in seeds])
    xs = [sample_batch(task, n, 32, generator=step_generator(s, 0), input_range=cfg.input_range)[0] for s in seeds]
    out_b = bm(torch.stack(xs, dim=0))
    for i, s_mod in enumerate(singles):
        assert torch.allclose(out_b[i], s_mod(xs[i]), atol=1e-5)

    # Full batched training writes standard per-seed checkpoints matching single-seed training
    tc = TrainConfig(steps=15, batch_size=64, lr=1e-3, eval_every=15, eval_samples=256, device="cpu")
    b_dirs = [tmp_path / f"b_s{s}" for s in seeds]
    train_batched(cfg, seeds, tc, b_dirs, verbose=False)
    for s, bdir in zip(seeds, b_dirs):
        sdir = tmp_path / f"s_s{s}"
        train(cfg, TrainConfig(**{**tc.to_dict(), "seed": s, "data_seed": s}), sdir, verbose=False)
        _, _, pb = load_checkpoint(bdir / "checkpoint.pt", device="cpu")
        _, _, ps = load_checkpoint(sdir / "checkpoint.pt", device="cpu")
        assert abs(pb["eval_metrics"]["loss"] - ps["eval_metrics"]["loss"]) < 5e-3


def test_inspect_model_gva_bgdn_and_hybrid():
    """`inspect_model` supports GVA bGDN/bKDA/hybrid/khybrid and multi-block `format_report`."""
    from tga_algzoo.models import build_model

    for arch, v_dim, tag in (
        ("bgdn", 4, "GDN:"),
        ("hybrid", 6, "GDN:"),
        ("bkda", 4, "KDA:"),
        ("khybrid", 6, "KDA:"),
    ):
        cfg = ModelConfig(
            task="induction",
            seq_len=6,
            arch=arch,
            d_model=16,
            n_layers=2,
            n_heads=2,
            gdn_heads=2,
            gdn_head_dim=4,
            gdn_v_heads=4,
            gdn_v_head_dim=v_dim,
            mlp_dim=16,
            input_range=6,
        )
        m = build_model(cfg, seed=0)
        rep = inspect_model(m, cfg, n_samples=64, top_examples=2, top_units=2)
        assert len(rep["layers"]) == 2
        text = format_report(rep)
        assert tag in text

    cfg_mb = ModelConfig(
        task="flip_flop",
        seq_len=6,
        arch="khybrid",
        d_model=8,
        n_blocks=2,
        layers_per_block=2,
        n_heads=2,
        mlp_dim=8,
        kda_decay_lower_bound=-4.0,
        kda_safe_gate=True,
    )
    rep_mb = inspect_model(build_model(cfg_mb, seed=0), cfg_mb, n_samples=32, top_examples=1, top_units=1)
    txt_mb = format_report(rep_mb)
    assert "2 bKDA + 2 bTGA NoPE" in txt_mb and "decay_lb=-4.0 (safe_gate)" in txt_mb


def test_cli_khybrid_train_disasm_asm_inspect(tmp_path):
    """CLI smoke test for khybrid with bounded decay: train -> disasm -> asm -> inspect."""
    from tga_algzoo.cli import main

    run_dir = tmp_path / "khyb_run"
    lst_path = tmp_path / "khyb.etaoin"
    rebuilt_ckpt = tmp_path / "rebuilt.pt"

    main([
        "train",
        "--task", "flip_flop",
        "--seq-len", "6",
        "--arch", "khybrid",
        "--d-model", "8",
        "--n-layers", "2",
        "--n-heads", "2",
        "--mlp-dim", "8",
        "--kda-decay-lower-bound", "-4.5",
        "--kda-safe-gate",
        "--steps", "2",
        "--batch-size", "16",
        "--eval-every", "2",
        "--eval-samples", "32",
        "--device", "cpu",
        "--run", str(run_dir),
    ])
    ckpt = run_dir / "checkpoint.pt"
    assert ckpt.exists()

    main(["disasm", str(ckpt), "--n-samples", "32", "--out", str(lst_path)])
    txt = lst_path.read_text()
    assert "(khybrid" in txt and "(decay_lb -4.5) safe_gate" in txt

    main(["asm", str(lst_path), "--task", "flip_flop", "--out", str(rebuilt_ckpt)])
    assert rebuilt_ckpt.exists()

    main(["inspect", str(rebuilt_ckpt), "--n-samples", "32", "--top-examples", "1", "--top-units", "1"])


def test_census_khybrid_batch3_wiring_and_raw_export(tmp_path):
    """Batch 3 mirrors Batch 2 with arch='khybrid', namespaces export paths cleanly,
    exports raw artifacts when simplify/RelP is unavailable, and merges census_index.json."""
    import json
    from tga_algzoo.models import census, zoo

    b2 = census.BATCHES[2]
    b3 = census.BATCHES[3]
    assert len(b3) == len(b2)
    b2_paths = {e.export_path(w) for e in b2 for w in census.WIDTHS}
    b3_paths = {e.export_path(w) for e in b3 for w in census.WIDTHS}
    assert b2_paths.isdisjoint(b3_paths)
    for e2, e3 in zip(b2, b3):
        assert (e3.task, e3.n, e3.vocab, e3.layers) == (e2.task, e2.n, e2.vocab, e2.layers)
        assert e3.arch == "khybrid"
        assert e3.export_path("s").startswith(f"khybrid/{e3.task}/")
        assert census.find_entry(e3.run("s", 0)) == e3
        cfg_s = e3.config("s")
        assert cfg_s.arch == "khybrid" and cfg_s.causal is True and cfg_s.pos_embed is False

    # Train 1 tiny khybrid Batch 3 entry (1 step, 1 seed) and export into a dir with a pre-existing index.
    e = next(x for x in b3 if x.task == "flip_flop")
    runs_dir = tmp_path / "runs"
    out_dir = tmp_path / "export"
    out_dir.mkdir()
    existing_row = {
        "path": "flip_flop/h8_n8",
        "task": "flip_flop",
        "arch": "hybrid",
        "d_model": 8,
        "seq_len": 8,
        "layers": 2,
        "params": 1000,
        "metric": "accuracy",
        "best_seed": 0,
        "metric_value": 1.0,
        "raw_units": 64,
        "simplified_units": 12,
        "circuit_units": 12,
        "seeds": [{"seed": 0}],
    }
    (out_dir / "census_index.json").write_text(json.dumps([existing_row]) + "\n")

    tc = TrainConfig(steps=1, batch_size=16, eval_every=1, eval_samples=32, seed=0, data_seed=0, device="cpu")
    train(e.config("s"), tc, runs_dir / e.run("s", 0), verbose=False)

    rows = census.export(batches=[3], out=str(out_dir), runs_dir=str(runs_dir), workers=1, threads=1)
    assert len(rows) == 1
    row = rows[0]
    assert row["path"] == "khybrid/flip_flop/h8_n8"
    assert row["simplified_units"] is None and row["raw_units"] > 0

    cell_dir = out_dir / row["path"]
    assert (cell_dir / "cell.json").exists()
    assert (cell_dir / "seed0" / "model.safetensors").exists()
    assert (cell_dir / "seed0" / "model.etaoin").exists()
    assert (cell_dir / "seed0" / "config.json").exists()

    m_loaded, cfg_loaded = zoo.load_twin(cell_dir)
    assert cfg_loaded.arch == "khybrid" and m_loaded.cfg.arch == "khybrid"

    # Partial batch export preserves pre-existing Batch 1/2 rows and renders cleanly in card.
    merged = json.loads((out_dir / "census_index.json").read_text())
    assert {r["path"] for r in merged} == {"flip_flop/h8_n8", "khybrid/flip_flop/h8_n8"}
    sec = zoo._census_section(out_dir)
    assert "`khybrid`" in sec and "(raw)" in sec and "khybrid/flip_flop/h8_n8" in sec



