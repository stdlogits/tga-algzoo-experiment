"""Tests for the end-to-end HF decompile & detranspile export pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from tga_algzoo import cli, shrdlu
from tga_algzoo.etaoin import asm
from tga_algzoo.models import decompile_export
from tga_algzoo.models.decompile_export import _summarize_cells, decompile_seed_dir, export_decompiled
from tga_algzoo.shrdlu.compile import compile_program
from tga_algzoo.transpile.shrdlu_to_py import exec_detranspiled


DISCRETE_SRC = "(hybrid (n 8) (in 2) (out 2) (readout all) (prefix-parity (= in 1)))"
SCALAR_SRC = "(btga (n 4) val (out real) (readout last) bidirectional ape (mean x))"


def _write_seed_folder(
    seed_dir: Path,
    *,
    cell: str,
    task: str,
    seed: int,
    best: bool,
    src: str,
    input_range: int | None,
) -> dict:
    lst = compile_program(src)
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "simplified.etaoin").write_text(asm.format_listing(lst))
    cfg_doc = {
        "cell": cell,
        "task": task,
        "arch": lst.arch,
        "seed": seed,
        "best": best,
        "model_config": {
            "task": task,
            "seq_len": lst.n,
            "arch": lst.arch,
            "d_model": lst.d,
            "n_layers": lst.n_layers,
            "input_range": input_range,
            "readout": lst.readout,
        },
    }
    (seed_dir / "config.json").write_text(json.dumps(cfg_doc, indent=2) + "\n")
    return {
        "arch": lst.arch,
        "d_model": lst.d,
        "seq_len": lst.n,
        "n_layers": lst.n_layers,
        "model_config": cfg_doc["model_config"],
    }


def _build_mini_export(root: Path) -> Path:
    # Cell 1 (zoo): scalar regression (`median`, 1 seed)
    scalar_rel = "median/h4_n4"
    s_meta = _write_seed_folder(
        root / scalar_rel / "seed0",
        cell="zoo_median_h4_n4",
        task="median",
        seed=0,
        best=True,
        src=SCALAR_SRC,
        input_range=None,
    )
    zoo_index = [
        {
            "cell": "zoo_median_h4_n4",
            "task": "median",
            "arch": s_meta["arch"],
            "seq_len": s_meta["seq_len"],
            "arc_hidden_size": s_meta["d_model"],
            "model_config": s_meta["model_config"],
            "best_seed": 0,
            "path": scalar_rel,
            "seeds": [
                {"seed": 0, "path": f"{scalar_rel}/seed0"},
            ],
        }
    ]
    (root / "index.json").write_text(json.dumps(zoo_index, indent=2) + "\n")

    # Cell 2 (census): discrete classification (`prefix_parity`, 2 seeds, best=0)
    disc_rel = "prefix_parity/h4_n8"
    d_meta0 = _write_seed_folder(
        root / disc_rel / "seed0",
        cell="prefix_parity_h4_n8",
        task="prefix_parity",
        seed=0,
        best=True,
        src=DISCRETE_SRC,
        input_range=2,
    )
    _write_seed_folder(
        root / disc_rel / "seed1",
        cell="prefix_parity_h4_n8",
        task="prefix_parity",
        seed=1,
        best=False,
        src=DISCRETE_SRC,
        input_range=2,
    )
    census_index = [
        {
            "cell": "prefix_parity_h4_n8",
            "task": "prefix_parity",
            "arch": d_meta0["arch"],
            "d_model": d_meta0["d_model"],
            "seq_len": d_meta0["seq_len"],
            "layers": d_meta0["n_layers"],
            "model_config": d_meta0["model_config"],
            "best_seed": 0,
            "path": disc_rel,
            "seeds": [
                {"seed": 0, "path": f"{disc_rel}/seed0"},
                {"seed": 1, "path": f"{disc_rel}/seed1"},
            ],
        }
    ]
    (root / "census_index.json").write_text(json.dumps(census_index, indent=2) + "\n")
    return root


def test_export_decompiled_end_to_end_and_resume(tmp_path: Path) -> None:
    root = _build_mini_export(tmp_path / "mini_export")

    doc = export_decompiled(
        root,
        suite="all",
        best_only=True,
        workers=1,
        threads=1,
        n_samples=128,
        seed=0,
    )

    idx_path = root / "decompile_index.json"
    assert idx_path.exists()
    raw_idx_text = idx_path.read_text()
    idx_doc = json.loads(raw_idx_text)
    assert idx_doc == doc

    # No host or absolute local paths leak into decompile_index.json
    assert str(tmp_path) not in raw_idx_text
    assert str(root.resolve()) not in raw_idx_text
    assert "/Users/" not in raw_idx_text
    assert "/home/" not in raw_idx_text

    summary = idx_doc["summary"]
    assert summary["n_cells"] == 2
    assert summary["n_seeds"] == 2
    assert summary["n_check_issues"] == 0
    assert summary["n_py_ok"] == 2
    assert summary["n_zero_hole"] == 2
    assert summary["n_agree_94"] == 2
    assert summary["n_solved"] == 2
    assert summary["n_solved_zero_hole"] == 2
    assert summary["tasks_solved"] == ["median", "prefix_parity"]
    assert summary["tasks_solved_zero_hole"] == ["median", "prefix_parity"]
    assert set(summary["by_suite"].keys()) == {"zoo", "census"}
    assert summary["by_suite"]["zoo"]["n_seeds"] == 1
    assert summary["by_suite"]["census"]["n_seeds"] == 1
    assert set(summary["by_task"].keys()) == {"median", "prefix_parity"}

    # Best-only skipped prefix_parity/h4_n8/seed1
    assert not (root / "prefix_parity/h4_n8/seed1/decompile.json").exists()

    # Check every generated artifact for both best seeds
    for rel_seed in ("median/h4_n4/seed0", "prefix_parity/h4_n8/seed0"):
        sd = root / rel_seed
        assert (sd / "program.shrdlu").exists()
        assert (sd / "program.py").exists()
        assert (sd / "decompile.json").exists()

        dec_text = (sd / "decompile.json").read_text()
        assert str(tmp_path) not in dec_text
        dec = json.loads(dec_text)
        assert dec["check_issues"] == []
        assert dec["py_verified"] is True
        assert dec["py_error"] is None
        assert dec["eval_agree"] is not None and dec["eval_agree"] >= 0.94
        assert dec["hole_fraction"] == 0.0
        for req_key in (
            "task",
            "arch",
            "seed",
            "n_samples",
            "eval_seed",
            "dtype",
            "eval_agree",
            "hole_fraction",
            "check_issues",
            "py_verified",
            "py_error",
            "program_dof",
            "bank_dof",
            "active_units",
            "edges_traced",
            "elapsed_s",
            "stats",
            "provenance",
        ):
            assert req_key in dec

        prog = shrdlu.parse_program((sd / "program.shrdlu").read_text())
        assert shrdlu.check_program(prog) == []
        fn = exec_detranspiled((sd / "program.py").read_text())
        assert callable(fn)

    # Verify resume (overwrite=False) returns cached decompile.json without recomputing
    cached_json = root / "median/h4_n4/seed0/decompile.json"
    sentinel = json.loads(cached_json.read_text())
    sentinel["elapsed_s"] = 987.654
    cached_json.write_text(json.dumps(sentinel, indent=2) + "\n")

    resumed = decompile_seed_dir(
        root / "median/h4_n4/seed0",
        "median",
        n_samples=128,
        seed=0,
        overwrite=False,
    )
    assert resumed["elapsed_s"] == 987.654

    refreshed = decompile_seed_dir(
        root / "median/h4_n4/seed0",
        "median",
        n_samples=128,
        seed=0,
        overwrite=True,
    )
    assert refreshed["elapsed_s"] != 987.654
    assert refreshed["py_verified"] is True

    # Resume invalidation when n_samples changes
    sentinel = json.loads(cached_json.read_text())
    sentinel["elapsed_s"] = 555.555
    cached_json.write_text(json.dumps(sentinel, indent=2) + "\n")
    recomputed_n = decompile_seed_dir(
        root / "median/h4_n4/seed0",
        "median",
        n_samples=64,
        seed=0,
        overwrite=False,
    )
    assert recomputed_n["elapsed_s"] != 555.555
    assert recomputed_n["n_samples"] == 64

    # Resume invalidation when program.py is deleted even though cached py_verified is True
    sentinel = json.loads(cached_json.read_text())
    sentinel["elapsed_s"] = 666.666
    cached_json.write_text(json.dumps(sentinel, indent=2) + "\n")
    py_file = root / "median/h4_n4/seed0/program.py"
    assert py_file.exists()
    py_file.unlink()
    assert not py_file.exists()

    recomputed_py = decompile_seed_dir(
        root / "median/h4_n4/seed0",
        "median",
        n_samples=64,
        seed=0,
        overwrite=False,
    )
    assert recomputed_py["elapsed_s"] != 666.666
    assert recomputed_py["py_verified"] is True
    assert py_file.exists()


def test_cli_decompile_export_all_seeds_and_parallel(tmp_path: Path) -> None:
    root = _build_mini_export(tmp_path / "mini_cli_export")

    cli.main(
        [
            "decompile-export",
            "--export-dir",
            str(root),
            "--suite",
            "all",
            "--all-seeds",
            "--workers",
            "2",
            "--threads",
            "1",
            "--n-samples",
            "128",
            "--seed",
            "0",
            "--dtype",
            "fp32",
            "--device",
            "cpu",
        ]
    )

    idx_path = root / "decompile_index.json"
    assert idx_path.exists()
    raw_text = idx_path.read_text()
    assert str(tmp_path) not in raw_text

    idx_doc = json.loads(raw_text)
    s = idx_doc["summary"]
    assert s["best_only"] is False
    assert s["n_cells"] == 2
    assert s["n_seeds"] == 3
    assert s["n_check_issues"] == 0
    assert s["n_py_ok"] == 3

    assert (root / "prefix_parity/h4_n8/seed1/program.shrdlu").exists()
    assert (root / "prefix_parity/h4_n8/seed1/program.py").exists()
    assert (root / "prefix_parity/h4_n8/seed1/decompile.json").exists()

    # Filtered --suite / --tasks run merges into existing decompile_index.json without wiping other cells
    cli.main(
        [
            "decompile-export",
            "--export-dir",
            str(root),
            "--suite",
            "census",
            "--tasks",
            "prefix_parity",
            "--workers",
            "1",
            "--n-samples",
            "128",
        ]
    )
    merged_doc = json.loads(idx_path.read_text())
    assert merged_doc["summary"]["n_cells"] == 2
    assert {c["task"] for c in merged_doc["cells"]} == {"median", "prefix_parity"}
    assert merged_doc["summary"]["by_suite"]["zoo"]["n_cells"] == 1
    assert merged_doc["summary"]["by_suite"]["census"]["n_cells"] == 1
    # prefix_parity was updated with default best_only=True (1 seed), median kept its 1 seed
    assert merged_doc["summary"]["n_seeds"] == 2

    # Filtered --tasks run on a fresh export dir (no prior decompile_index.json) writes only matched cells
    fresh_root = _build_mini_export(tmp_path / "fresh_filtered")
    fresh_doc = export_decompiled(
        fresh_root,
        suite="census",
        tasks=["prefix_parity"],
        workers=1,
        n_samples=128,
    )
    assert fresh_doc["summary"]["suite"] == "census"
    assert fresh_doc["summary"]["n_cells"] == 1
    assert fresh_doc["summary"]["n_seeds"] == 1
    assert fresh_doc["cells"][0]["task"] == "prefix_parity"


def test_decompile_seed_dir_handles_holes_cleanly(tmp_path: Path) -> None:
    """An unfactored / random tiny listing with (?) holes still exports cleanly without crashing."""
    import numpy as np
    from tga_algzoo.models import ModelConfig, build_model

    cfg = ModelConfig(
        task="2nd_argmax",
        seq_len=3,
        arch="btga",
        d_model=4,
        n_layers=1,
        n_heads=1,
        mlp_dim=4,
    )
    model = build_model(cfg, seed=0)
    lst = asm.disassemble(model, np.eye(cfg.d_model))

    sd = tmp_path / "2nd_argmax" / "h4_n3" / "seed0"
    sd.mkdir(parents=True)
    (sd / "simplified.etaoin").write_text(asm.format_listing(lst))
    (sd / "config.json").write_text(
        json.dumps({"task": "2nd_argmax", "arch": "btga", "seed": 0, "model_config": cfg.to_dict()}) + "\n"
    )

    doc = decompile_seed_dir(sd, "2nd_argmax", n_samples=64, seed=0)
    assert (sd / "program.shrdlu").exists()
    assert (sd / "decompile.json").exists()
    assert doc["check_issues"] == []
    assert doc["hole_fraction"] > 0.0
    assert doc["py_verified"] is True
    assert doc["py_error"] is None
    assert (sd / "program.py").exists()


def test_stale_program_py_unlinked_when_verify_fails(tmp_path: Path, monkeypatch) -> None:
    """When verify_detranspiled fails or raises, program.py must NOT remain on disk."""
    root = _build_mini_export(tmp_path / "stale_py")
    sd = root / "median/h4_n4/seed0"
    py_path = sd / "program.py"

    # Case 1: verify_detranspiled returns exact=False with pre-existing stale program.py
    py_path.write_text("# stale broken python\n")
    calls = 0

    def _fake_verify_mismatch(prog, x, *, simplify=False):
        nonlocal calls
        calls += 1
        return {
            "exact": False,
            "agree": 0.5,
            "max_abs_err": 1.25,
            "n_seqs": int(x.shape[0]),
            "code": "def run(xs): return 0.0\n",
        }

    monkeypatch.setattr(decompile_export, "verify_detranspiled", _fake_verify_mismatch)
    doc = decompile_seed_dir(sd, "median", n_samples=64, seed=0, overwrite=True)
    assert calls == 1
    assert doc["py_verified"] is False
    assert doc["py_error"] is not None and "verify mismatch" in doc["py_error"]
    assert not py_path.exists()

    # Case 2: verify_detranspiled raises an exception with pre-existing stale program.py
    py_path.write_text("# another stale file\n")

    def _fake_verify_raises(prog, x, *, simplify=False):
        raise RuntimeError("boom in verify")

    monkeypatch.setattr(decompile_export, "verify_detranspiled", _fake_verify_raises)
    doc2 = decompile_seed_dir(sd, "median", n_samples=64, seed=0, overwrite=True)
    assert doc2["py_verified"] is False
    assert doc2["py_error"] is not None and "RuntimeError: boom in verify" in doc2["py_error"]
    assert not py_path.exists()


def test_export_decompiled_resilient_to_worker_errors(tmp_path: Path) -> None:
    """A failing seed is recorded as an error row without crashing export or leaking host paths."""
    root = _build_mini_export(tmp_path / "worker_err")
    # Remove simplified.etaoin from one seed to trigger a worker exception
    (root / "median/h4_n4/seed0/simplified.etaoin").unlink()

    doc = export_decompiled(
        root,
        suite="all",
        best_only=True,
        workers=2,
        threads=1,
        n_samples=64,
        seed=0,
    )
    idx_path = root / "decompile_index.json"
    assert idx_path.exists()
    raw = idx_path.read_text()
    assert str(tmp_path) not in raw
    assert "/Users/" not in raw

    assert doc["summary"]["n_cells"] == 2
    assert doc["summary"]["n_seeds"] == 2
    assert doc["summary"]["n_errors"] == 1
    assert doc["summary"]["n_solved"] == 1
    assert doc["summary"]["tasks_solved"] == ["prefix_parity"]

    by_task = {c["task"]: c for c in doc["cells"]}
    err_seed = by_task["median"]["seeds"][0]
    assert err_seed["error"] and "FileNotFoundError" in err_seed["error"]
    assert err_seed["eval_agree"] is None
    assert err_seed["hole_fraction"] == 1.0
    assert err_seed["py_verified"] is False
    assert by_task["prefix_parity"]["py_verified"] is True


def test_summarize_cells_honest_solved_and_zero_hole_metrics() -> None:
    """Partial Stage 2B active-only fallbacks and >=50%-hole circuits must not count as solved."""
    cells = [
        # 1. Truly solved, zero holes
        {
            "suite": "census",
            "path": "parity/h4",
            "task": "prefix_parity",
            "seeds": [
                {
                    "seed": 0,
                    "path": "parity/h4/seed0",
                    "eval_agree": 1.0,
                    "hole_fraction": 0.0,
                    "check_issues": [],
                    "py_verified": True,
                    "pass": "ledger",
                }
            ],
        },
        # 2. Solved with <50% holes (not zero-hole)
        {
            "suite": "census",
            "path": "hist/h8",
            "task": "hist",
            "seeds": [
                {
                    "seed": 0,
                    "path": "hist/h8/seed0",
                    "eval_agree": 0.96,
                    "hole_fraction": 0.25,
                    "check_issues": [],
                    "py_verified": True,
                    "pass": "ledger",
                }
            ],
        },
        # 3. 95%-hole circuit with high agree -> NOT solved!
        {
            "suite": "zoo",
            "path": "median/h8",
            "task": "median",
            "seeds": [
                {
                    "seed": 0,
                    "path": "median/h8/seed0",
                    "eval_agree": 0.99,
                    "hole_fraction": 0.95,
                    "check_issues": [],
                    "py_verified": True,
                    "pass": "ledger",
                }
            ],
        },
        # 4. Stage 2B active-only partial fallback (symbolic_active_pos_frac < 0.90) -> NOT agree_94 or solved!
        {
            "suite": "census",
            "path": "dyck2/h8",
            "task": "dyck2",
            "seeds": [
                {
                    "seed": 0,
                    "path": "dyck2/h8/seed0",
                    "eval_agree": 1.0,
                    "hole_fraction": 0.80,
                    "check_issues": [],
                    "py_verified": False,
                    "stats": {
                        "pass": "dual_lens",
                        "symbolic_eval": {"symbolic_active_pos_frac": 0.15},
                    },
                }
            ],
        },
        # 5. Stage 2B active-only partial fallback even with 0 holes -> NOT agree_94, NOT solved_zero_hole!
        {
            "suite": "census",
            "path": "mode/h8",
            "task": "mode",
            "seeds": [
                {
                    "seed": 0,
                    "path": "mode/h8/seed0",
                    "eval_agree": 0.99,
                    "hole_fraction": 0.0,
                    "check_issues": [],
                    "py_verified": False,
                    "pass": "dual_lens",
                    "symbolic_active_pos_frac": 0.12,
                }
            ],
        },
        # 6. Stage 2B with high active coverage (>=0.90) but hole_fraction >= 0.50 -> agree_94, NOT solved!
        {
            "suite": "census",
            "path": "sort/h8",
            "task": "sort",
            "seeds": [
                {
                    "seed": 0,
                    "path": "sort/h8/seed0",
                    "eval_agree": 0.97,
                    "hole_fraction": 0.55,
                    "check_issues": [],
                    "py_verified": True,
                    "pass": "dual_lens",
                    "symbolic_active_pos_frac": 0.95,
                }
            ],
        },
    ]

    s = _summarize_cells(cells)
    assert s["n_cells"] == 6
    assert s["n_seeds"] == 6
    assert s["n_zero_hole"] == 2  # prefix_parity + mode (holes == 0)
    assert s["n_agree_94"] == 4   # prefix_parity, hist, median, sort (dyck2 & mode excluded)
    assert s["n_solved"] == 2     # prefix_parity, hist
    assert s["n_solved_zero_hole"] == 1  # prefix_parity only
    assert s["tasks_solved"] == ["hist", "prefix_parity"]
    assert s["tasks_solved_zero_hole"] == ["prefix_parity"]
    assert s["by_task"]["dyck2"]["n_agree_94"] == 0
    assert s["by_task"]["dyck2"]["n_solved"] == 0
    assert s["by_task"]["median"]["n_agree_94"] == 1
    assert s["by_task"]["median"]["n_solved"] == 0
    assert s["by_task"]["sort"]["n_agree_94"] == 1
    assert s["by_task"]["sort"]["n_solved"] == 0

