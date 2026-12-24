"""CLI smoke tests for `eval-shrdlu`, `compile`, `decompile`, and `decompile-lm`."""

from __future__ import annotations

import json
from pathlib import Path

from tga_algzoo.cli import main


def test_cli_compile_eval_decompile_and_lm(tmp_path: Path, capsys):
    src = tmp_path / "parity.shrdlu"
    src.write_text(
        "(hybrid (n 8) (tok 2) (out 2) (readout all) causal nope\n"
        "  (if (= (toggle (= tok 1)) 1) 1 0))\n"
    )
    eta = tmp_path / "parity.etaoin"
    dec = tmp_path / "parity_dec.shrdlu"
    side = tmp_path / "parity_dec.json"
    lm_dec = tmp_path / "parity_lm.shrdlu"
    lm_side = tmp_path / "parity_lm.json"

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

    # 4. decompile compiled listing
    main(["decompile", str(eta), "--n-samples", "128", "--out", str(dec), "--json", str(side)])
    out = capsys.readouterr().out
    assert dec.exists() and side.exists()
    assert "agree=1.0000" in out
    meta = json.loads(side.read_text())
    assert meta["hole_fraction"] == 0.0

    # 5. decompile-lm on compiled listing
    main(["decompile-lm", str(eta), "--n-samples", "32", "--top-k-heads", "2", "--out", str(lm_dec), "--json", str(lm_side)])
    assert lm_dec.exists() and lm_side.exists()
    lm_meta = json.loads(lm_side.read_text())
    assert lm_meta["stats"]["check_issues"] == []
