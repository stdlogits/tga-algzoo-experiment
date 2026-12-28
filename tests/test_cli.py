"""CLI smoke tests for `eval-shrdlu`, `compile`, `detranspile`, and `transpile`."""

from __future__ import annotations

from pathlib import Path

from tga_algzoo.cli import main


def test_cli_shrdlu_compile_and_transpile(tmp_path: Path, capsys):
    src = tmp_path / "parity.shrdlu"
    src.write_text(
        "(hybrid (n 8) (in 2) (out 2) (readout all)\n"
        "  (prefix-parity (= in 1)))\n"
    )
    eta = tmp_path / "parity.etaoin"
    py_out = tmp_path / "parity.py"
    tr_shrdlu = tmp_path / "parity_tr.shrdlu"
    tr_eta = tmp_path / "parity_tr.etaoin"

    main(["eval-shrdlu", str(src), "--task", "prefix_parity", "--n-samples", "64"])
    assert "acc=1.00000" in capsys.readouterr().out

    main(["compile", str(src), "--out", str(eta), "--verify", "--n-samples", "64"])
    assert eta.exists()
    assert "verify: agree=1.00000" in capsys.readouterr().out

    main(["eval-shrdlu", str(src), "--etaoin", str(eta), "--n-samples", "64"])
    assert "agree=1.00000" in capsys.readouterr().out

    main(["eval-shrdlu", str(src), "--task", "prefix_parity", "--etaoin", str(eta), "--n-samples", "32"])
    both_out = capsys.readouterr().out
    assert "task prefix_parity acc=1.00000" in both_out and "agree=1.00000" in both_out

    main(["compile", str(src), "--verify", "--n-samples", "32"])
    cap = capsys.readouterr()
    assert "(hybrid" in cap.out and "verify:" not in cap.out
    assert "verify: agree=1.00000" in cap.err

    main(["detranspile", str(src), "--out", str(py_out)])
    capsys.readouterr()
    assert py_out.exists()
    assert "@shrdlu_program" in py_out.read_text()

    main(["transpile", str(py_out), "--out", str(tr_shrdlu), "--compile", str(tr_eta)])
    capsys.readouterr()
    assert tr_shrdlu.exists() and tr_eta.exists()

    main(["eval-shrdlu", str(tr_shrdlu), "--task", "prefix_parity", "--etaoin", str(tr_eta), "--n-samples", "64"])
    tr_out = capsys.readouterr().out
    assert "task prefix_parity acc=1.00000" in tr_out and "agree=1.00000" in tr_out
