import torch

from tga_algzoo.inspect import format_report, inspect_model, unit_cleanliness
from tga_algzoo.models import ModelConfig
from tga_algzoo.train import (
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
    for arch, n_layers in (("btga", 1), ("hybrid", 2), ("bhybrid", 2), ("gdn", 1), ("bgdn", 1), ("rnn", 1)):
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
            assert "L0(gdn)" in text and "L1(btga)" in text and "GDN:" in text and "L1 B_h:" in text
        if arch == "bhybrid":
            assert (
                "L0(bgdn)" in text
                and "L1(btga)" in text
                and "GDN:" in text
                and "L0 B_h:" in text
                and "L1 B_h:" in text
            )
        if arch == "gdn":
            assert "L0" in text and "GDN:" in text
        if arch == "bgdn":
            assert "L0" in text and "GDN:" in text and "L0 B_h:" in text
