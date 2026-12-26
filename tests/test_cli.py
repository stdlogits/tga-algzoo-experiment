"""CLI smoke tests for `eval-shrdlu`, `compile`, `decompile`, `decompile-lm`, `detranspile`, and `transpile`."""

from __future__ import annotations

import json
from pathlib import Path

from tga_algzoo.cli import main


def test_cli_compile_eval_decompile_and_lm(tmp_path: Path, capsys):
    src = tmp_path / "parity.shrdlu"
    src.write_text(
        "(hybrid (n 8) (in 2) (out 2) (readout all)\n"
        "  (prefix-parity (= in 1)))\n"
    )
    eta = tmp_path / "parity.etaoin"
    dec = tmp_path / "parity_dec.shrdlu"
    side = tmp_path / "parity_dec.json"
    lm_dec = tmp_path / "parity_lm.shrdlu"
    lm_side = tmp_path / "parity_lm.json"
    py_out = tmp_path / "parity.py"
    tr_shrdlu = tmp_path / "parity_tr.shrdlu"
    tr_eta = tmp_path / "parity_tr.etaoin"

    # 1. eval-shrdlu against task
    main(["eval-shrdlu", str(src), "--task", "prefix_parity", "--n-samples", "64"])
    out = capsys.readouterr().out
    assert "acc=1.00000" in out

    # 2. compile + verify
    main(["compile", str(src), "--out", str(eta), "--verify", "--n-samples", "64"])
    out = capsys.readouterr().out
    assert eta.exists()
    assert "verify: agree=1.00000" in out

    # 3. eval-shrdlu against compiled listing
    main(["eval-shrdlu", str(src), "--etaoin", str(eta), "--n-samples", "64"])
    out = capsys.readouterr().out
    assert "agree=1.00000" in out

    # 4. decompile compiled listing (both generic AND with --task, plus assembled .pt checkpoint!)
    main(["decompile", str(eta), "--n-samples", "128", "--out", str(dec), "--json", str(side)])
    out = capsys.readouterr().out
    assert dec.exists() and side.exists()
    assert "agree=1.0000" in out
    meta = json.loads(side.read_text())
    assert meta["hole_fraction"] == 0.0

    dec_task = tmp_path / "parity_task_dec.shrdlu"
    main(["decompile", str(eta), "--task", "prefix_parity", "--n-samples", "128", "--out", str(dec_task)])
    assert dec_task.exists()
    assert "agree=1.0000" in capsys.readouterr().out

    ckpt = tmp_path / "parity.pt"
    main(["asm", str(eta), "--task", "prefix_parity", "--out", str(ckpt)])
    capsys.readouterr()
    dec_pt = tmp_path / "parity_pt_dec.shrdlu"
    main(["decompile", str(ckpt), "--n-samples", "128", "--out", str(dec_pt)])
    assert dec_pt.exists()
    assert "agree=1.0000" in capsys.readouterr().out

    # 5. eval-shrdlu with BOTH --task and --etaoin runs both checks; compile --verify without --out uses stderr
    main(["eval-shrdlu", str(src), "--task", "prefix_parity", "--etaoin", str(eta), "--n-samples", "32"])
    both_out = capsys.readouterr().out
    assert "task prefix_parity acc=1.00000" in both_out and "agree=1.00000" in both_out

    main(["compile", str(src), "--verify", "--n-samples", "32"])
    cap = capsys.readouterr()
    assert "(hybrid" in cap.out and "verify:" not in cap.out
    assert "verify: agree=1.00000" in cap.err

    # 6. decompile-lm with --tokens .npy file
    import numpy as np
    tok_npy = tmp_path / "toks.npy"
    np.save(tok_npy, np.random.default_rng(0).integers(0, 2, size=(16, 8)))
    main(["decompile-lm", str(eta), "--tokens", str(tok_npy), "--top-k-heads", "2", "--out", str(lm_dec), "--json", str(lm_side)])
    capsys.readouterr()
    assert lm_dec.exists() and lm_side.exists()
    lm_meta = json.loads(lm_side.read_text())
    assert lm_meta["stats"]["check_issues"] == []

    # 7. detranspile (.shrdlu -> .py) + transpile (.py -> .shrdlu + --compile .etaoin) + eval-shrdlu verification
    main(["detranspile", str(dec), "--out", str(py_out)])
    capsys.readouterr()
    assert py_out.exists()
    assert "@shrdlu_program" in py_out.read_text()

    main(["transpile", str(py_out), "--out", str(tr_shrdlu), "--compile", str(tr_eta)])
    capsys.readouterr()
    assert tr_shrdlu.exists() and tr_eta.exists()

    main(["eval-shrdlu", str(tr_shrdlu), "--task", "prefix_parity", "--etaoin", str(tr_eta), "--n-samples", "64"])
    tr_out = capsys.readouterr().out
    assert "task prefix_parity acc=1.00000" in tr_out and "agree=1.00000" in tr_out
