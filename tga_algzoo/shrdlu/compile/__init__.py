"""Mechanistic, zero-search compiler from `shrdlu` v4 to `etaoin` (`docs/shrdlu.md`, `docs/compiler.md`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch

from ... import shrdlu
from ...etaoin import asm
from .alloc import _AllocMixin
from .attend import _AttendMixin
from .ir import (
    ATTN_SHARP,
    BIAS_AMP,
    CompileError,
    CompiledDict,
    GATE_OPEN,
    LinearStream,
    STEP_GAIN,
    VAL_EMBED_AMP,
    WRITE_SCALE,
    _HeadSpec,
    _LayerBuilder,
    _analyze_input_usage,
    _as_num,
    _compute_tok_quotient,
    _etf_frame,
    _etf_frame_cached,
    _hypercube_frame,
    _is_neg_inf,
    _mentions_var,
    _normal_quantile,
    _pad_vec,
    _scipy_cho_factor,
    _scipy_cho_solve,
    _scipy_eigh,
    _silu_inv,
    _silu_inv_neg,
    _simplex_frame,
    _thomson_frame,
    _thomson_frame_cached,
)
from .lower import _LowerMixin
from .passes import (
    _PassesMixin,
    _PROJ_CHOL_CACHE,
    _PROJ_CHOL_CACHE_MAX,
    _array_fp,
    project_combine_targets,
)
from .scans import _ScanMixin


class _Compiler(_AllocMixin, _LowerMixin, _ScanMixin, _AttendMixin, _PassesMixin):
    """Deterministic `shrdlu` v4 -> `etaoin` circuit compiler."""


# --- Public API ----------------------------------------------------------------------------------

def compile_program(
    prog: shrdlu.Program | str,
    *,
    conv_size: int = 4,
    tokenizer: Any | None = None,
    encode_token: Callable[[str], list[int] | tuple[int, ...] | int | None] | None = None,
    vocab_size: int | None = None,
) -> asm.Listing:
    """Deterministically compile a `shrdlu` v4 program (or source string) into an exact `etaoin` `Listing`."""
    p = shrdlu.parse_program(prog) if isinstance(prog, str) else prog
    return _Compiler(
        p,
        conv_size=conv_size,
        tokenizer=tokenizer,
        encode_token=encode_token,
        vocab_size=vocab_size,
    ).compile_program()


def compile_file(
    path: str | Path,
    *,
    conv_size: int = 4,
    tokenizer: Any | None = None,
    encode_token: Callable[[str], list[int] | tuple[int, ...] | int | None] | None = None,
    vocab_size: int | None = None,
) -> asm.Listing:
    """Read a `.shrdlu` v4 file from disk and compile it into an `asm.Listing`."""
    src = Path(path).read_text()
    return compile_program(
        src,
        conv_size=conv_size,
        tokenizer=tokenizer,
        encode_token=encode_token,
        vocab_size=vocab_size,
    )


def verify_compiled(
    prog: shrdlu.Program | str,
    lst: asm.Listing,
    x: torch.Tensor | None = None,
    *,
    n_samples: int = 128,
    seed: int = 0,
    tokenizer: Any | None = None,
    encode_token: Callable[[str], list[int] | tuple[int, ...] | int | None] | None = None,
    vocab_size: int | None = None,
) -> dict[str, float]:
    """Verify a compiled `asm.Listing` against `shrdlu.eval_program` on `x` (or random inputs)."""
    p = shrdlu.parse_program(prog) if isinstance(prog, str) else prog
    eff_v = vocab_size if vocab_size is not None else (p.vocab if p.vocab is not None else lst.vocab)
    if x is None:
        g = torch.Generator().manual_seed(seed)
        if eff_v is not None:
            x = torch.randint(0, eff_v, (n_samples, p.n), generator=g)
        else:
            x = torch.randn(n_samples, p.n, generator=g)
    ev = shrdlu.eval_program(p, x, tokenizer=tokenizer, encode_token=encode_token, vocab_size=eff_v)
    run = asm.interpret(lst, x, dtype=torch.float32)
    assert run.logits is not None
    if p.out_kind == "real":
        yv = ev.preds.float().reshape(-1)
        mv = run.logits.float().reshape(-1)
        diff = (yv - mv).abs()
        rmse = float(((yv - mv) ** 2).mean().sqrt().item())
        r2 = float(1.0 - ((yv - mv) ** 2).sum().item() / (((yv - yv.mean()) ** 2).sum().item() + 1e-12))
        return {"r2": r2, "rmse": rmse, "max_diff": float(diff.max().item())}
    agree = float((ev.preds == run.logits.argmax(-1)).float().mean().item())
    out = {"agree": agree}
    if ev.logits is not None:
        diff = (ev.logits.float() - run.logits.float()).abs()
        out["max_logit_diff"] = float(diff.max().item())
    return out


__all__ = [
    "ATTN_SHARP",
    "BIAS_AMP",
    "CompileError",
    "CompiledDict",
    "GATE_OPEN",
    "LinearStream",
    "STEP_GAIN",
    "VAL_EMBED_AMP",
    "WRITE_SCALE",
    "_Compiler",
    "_HeadSpec",
    "_LayerBuilder",
    "_PROJ_CHOL_CACHE",
    "_PROJ_CHOL_CACHE_MAX",
    "_analyze_input_usage",
    "_array_fp",
    "_as_num",
    "_compute_tok_quotient",
    "_etf_frame",
    "_etf_frame_cached",
    "_hypercube_frame",
    "_is_neg_inf",
    "_mentions_var",
    "_normal_quantile",
    "_pad_vec",
    "_scipy_cho_factor",
    "_scipy_cho_solve",
    "_scipy_eigh",
    "_silu_inv",
    "_silu_inv_neg",
    "_simplex_frame",
    "_thomson_frame",
    "_thomson_frame_cached",
    "compile_file",
    "compile_program",
    "project_combine_targets",
    "verify_compiled",
]
