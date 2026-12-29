"""Mechanistic, circuit-centric compiler from `shrdlu` v4 to `etaoin` (`docs/shrdlu.md`, `docs/compiler.md`).

5-stage architecture:
1. `analysis.py`: Algebraic AST simplification, arbitrary-arity modular & finite-group analysis,
   general domain quotienting, continuous-value scale analysis, and scope-safe CSE.
2. `lower.py`, `scans.py`, `attend.py`, `alloc.py`: Hardware-native circuit selection (exact dual
   of the decompiler's physical primitives across `bGDN`, `bTGA`, `SwiGLU`, and Block AttnRes).
3. `passes.py`: True `bGDN` head multiplexing, `bTGA` head/Q/K fusion, dead-unit pruning, and
   Block-AttnRes-aware liveness residual slot packing.
4. `gauge.py`: Exact `NorMuonH` Hyperball gauge normalization (`||B_h||_F == sqrt(D)`), bilinear
   `(v, o)` / `(up, down)` balancing, readout scaling, optional `O(d)` frame rotation, optional
   frozen-mask Hyperball polish, and realism diagnostics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch

from ... import shrdlu
from ...etaoin import asm
from .alloc import _AllocMixin
from .analysis import (
    analyze_program,
    compute_tok_quotient,
    expr_cse_key,
    extract_mod_additive_terms,
    simplify_program_body,
)
from .attend import _AttendMixin
from .gauge import (
    normalize_hyperball_gauge,
    polish_hyperball,
    realism_diagnostics,
    rotate_to_frame,
)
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
    _as_num,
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
    _PROJ_CHOL_CACHE,
    _PROJ_CHOL_CACHE_MAX,
    _PassesMixin,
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
    polish: bool = False,
    polish_steps: int = 60,
    realistic_frame: bool = False,
    frame_seed: int = 0,
) -> asm.Listing:
    """Deterministically compile a `shrdlu` v4 program (or source string) into an exact `etaoin` `Listing`.

    Optional flags:
    - `polish=True`: run a frozen-mask Hyperball calibration pass against `shrdlu.eval_program`.
    - `realistic_frame=True`: apply an exact orthonormal `O(d)` rotation to dense residual coordinates.
    """
    p = shrdlu.parse_program(prog) if isinstance(prog, str) else prog
    lst = _Compiler(
        p,
        conv_size=conv_size,
        tokenizer=tokenizer,
        encode_token=encode_token,
        vocab_size=vocab_size,
    ).compile_program()
    if polish:
        lst = polish_hyperball(
            p,
            lst,
            steps=polish_steps,
            tokenizer=tokenizer,
            encode_token=encode_token,
            vocab_size=vocab_size,
        )
    if realistic_frame:
        lst = rotate_to_frame(lst, seed=frame_seed)
    return lst


def compile_file(
    path: str | Path,
    *,
    conv_size: int = 4,
    tokenizer: Any | None = None,
    encode_token: Callable[[str], list[int] | tuple[int, ...] | int | None] | None = None,
    vocab_size: int | None = None,
    polish: bool = False,
    polish_steps: int = 60,
    realistic_frame: bool = False,
    frame_seed: int = 0,
) -> asm.Listing:
    """Read a `.shrdlu` v4 file from disk and compile it into an `asm.Listing`."""
    src = Path(path).read_text()
    return compile_program(
        src,
        conv_size=conv_size,
        tokenizer=tokenizer,
        encode_token=encode_token,
        vocab_size=vocab_size,
        polish=polish,
        polish_steps=polish_steps,
        realistic_frame=realistic_frame,
        frame_seed=frame_seed,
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
    """Verify a compiled `asm.Listing` against `shrdlu.eval_program` on `x` (or random inputs),
    reporting both functional fidelity and `NorMuonH` Hyperball realism diagnostics."""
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
    diag = realism_diagnostics(lst)
    if p.out_kind == "real":
        yv = ev.preds.float().reshape(-1)
        mv = run.logits.float().reshape(-1)
        diff = (yv - mv).abs()
        rmse = float(((yv - mv) ** 2).mean().sqrt().item())
        r2 = float(1.0 - ((yv - mv) ** 2).sum().item() / (((yv - yv.mean()) ** 2).sum().item() + 1e-12))
        return {
            "r2": r2,
            "rmse": rmse,
            "max_diff": float(diff.max().item()),
            "max_weight": diag["max_weight"],
            "max_B_frob_err": diag["max_B_frob_err"],
            "empty_layers": diag["empty_layers"],
        }
    agree = float((ev.preds == run.logits.argmax(-1)).float().mean().item())
    out = {
        "agree": agree,
        "max_weight": diag["max_weight"],
        "max_B_frob_err": diag["max_B_frob_err"],
        "empty_layers": diag["empty_layers"],
    }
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
    "_array_fp",
    "_as_num",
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
    "analyze_program",
    "compile_file",
    "compile_program",
    "compute_tok_quotient",
    "expr_cse_key",
    "extract_mod_additive_terms",
    "normalize_hyperball_gauge",
    "polish_hyperball",
    "project_combine_targets",
    "realism_diagnostics",
    "rotate_to_frame",
    "simplify_program_body",
    "verify_compiled",
]
