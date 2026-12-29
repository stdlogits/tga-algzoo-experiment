"""Single-prompt siphonophore zooid extractor built on the unified circuit-centric decompiler."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch

from ..analysis import unit_graph
from ..etaoin import asm
from ..runtime import resolve_eval_device_dtype
from .driver import decompile
from .state import live_writer_units, prune_dead_remainder, relp_unit_score, zero_units_inplace
from .types import DecompileConfig, DecompileResult


def decompile_prompt(
    lst: asm.Listing,
    x_prompt: torch.Tensor,
    *,
    x_background: torch.Tensor | None = None,
    target_pos: int | None = None,
    target_tokens: tuple[int, int] | int | None = None,
    min_unit_score: float = 0.02,
    config: DecompileConfig | None = None,
    tokenizer: str | None = None,
    decode_token: Any | None = None,
    encode_token: Any | None = None,
) -> DecompileResult:
    """Extract and decompile the prompt-specific active subgraph ("zooid") for `x_prompt`.

    1. Traces signed RelP unit scores on `x_prompt` (optionally focused on `target_pos` / `target_tokens`).
    2. Zeroes all writer units below `min_unit_score * max_score` in a cloned listing and prunes dead Q/K/heads.
    3. Runs the exact same unified `decompile()` pipeline on the zooid listing (using `x_background` if given,
       or slight perturbations / `x_prompt` batch otherwise).
    """
    cfg = config or DecompileConfig()
    dev, dt = resolve_eval_device_dtype(cfg.device, cfg.dtype, fallback_device=torch.device("cpu"))
    xp = x_prompt if x_prompt.ndim == 2 else x_prompt.unsqueeze(0)
    B, T = int(xp.shape[0]), int(xp.shape[1])

    pos_mask = None
    if target_pos is not None:
        pos_mask = torch.zeros((B, T), dtype=torch.bool, device=dev)
        pos_mask[:, int(target_pos) % T] = True

    _, scores = unit_graph.trace_listing(
        lst,
        xp.to(dev),
        scalar=(lst.out == 1),
        pos_mask=pos_mask,
        target_tokens=target_tokens,
        dtype=dt,
        device=dev,
        return_scores=True,
        signed=True,
        include_routers=any(
            (ly.attn_router is not None or ly.mlp_router is not None) for ly in lst.layers
        ) or (lst.readout_router is not None),
    )

    zooid = copy.copy(lst)
    zooid.layers = copy.deepcopy(lst.layers)
    all_writers = live_writer_units(zooid)
    if isinstance(scores, dict) and scores:
        abs_scores = {str(u): abs(relp_unit_score(scores, u)) for u in all_writers}
        max_sc = max(abs_scores.values(), default=0.0)
        if max_sc > 0.0:
            thresh = float(min_unit_score) * max_sc
            drop_units = [u for u, sc in abs_scores.items() if sc < thresh]
            if len(drop_units) < len(all_writers):
                zero_units_inplace(zooid, drop_units)
                prune_dead_remainder(zooid)

    if x_background is not None:
        xb = x_background if x_background.ndim == 2 else x_background.unsqueeze(0)
        if int(xb.shape[1]) == T:
            x_eval = torch.cat([xp, xb], dim=0)
        else:
            x_eval = xb
    else:
        x_eval = xp
    if int(x_eval.shape[0]) < 4:
        # Repeat prompt batch to satisfy train/val split when only a single prompt is passed
        reps = max(4, (4 + int(x_eval.shape[0]) - 1) // int(x_eval.shape[0]))
        x_eval = x_eval.repeat(reps, 1)

    res = decompile(
        zooid,
        x_eval,
        config=cfg,
        tokenizer=tokenizer,
        decode_token=decode_token,
        encode_token=encode_token,
    )
    res.stats["mode"] = "prompt_zooid"
    res.stats["orig_total_units"] = len(all_writers)
    res.stats["zooid_units"] = len(live_writer_units(zooid))
    return res
