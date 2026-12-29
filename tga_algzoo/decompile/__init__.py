"""Unified circuit-centric mechanistic decompiler (`etaoin -> shrdlu`)."""

from .driver import (
    decompile,
    peel_active_discover,
    peel_loop,
    peel_step,
    peel_with_probes,
)
from .prompt import decompile_prompt
from .state import DecompileState, kl_and_tail, live_writer_units, prune_dead_remainder, zero_units_inplace
from .types import (
    CircuitCandidate,
    CommittedCircuit,
    DecompileConfig,
    DecompileResult,
    LiftProposal,
    SiteBridge,
    Stream,
)

__all__ = [
    "CircuitCandidate",
    "CommittedCircuit",
    "DecompileConfig",
    "DecompileResult",
    "DecompileState",
    "LiftProposal",
    "SiteBridge",
    "Stream",
    "decompile",
    "decompile_prompt",
    "kl_and_tail",
    "live_writer_units",
    "peel_active_discover",
    "peel_loop",
    "peel_step",
    "peel_with_probes",
    "prune_dead_remainder",
    "zero_units_inplace",
]
