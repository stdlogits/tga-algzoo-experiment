"""Modular, multi-session iterative decompilation workbench (`DecompileCheckpoint`, `peel_step`,
`bounded_circuit_search`, `peel_from_prompt`).

Turns decompilation from a one-shot pass into a persistent Ghidra-style workflow:

    M_k(x) = P_sym^(k)(x) [pure .shrdlu]  +  M_rem^(k)(x) [shrinking remainder .etaoin]

Each peeled circuit is zeroed out of `remainder` (`M_rem`), added to the growing pure `.shrdlu`
program (`P_sym`), and bridged back into downstream unpeeled layers via lightweight sidecar
projections (`bridges.etaoin` / `bridges.npz`) that vanish once downstream readers are peeled.
Every commit must pass:
  1. Strict DOF compression (`expr_dof < bank_dof`).
  2. Held-out local causal verification beating a freedom-matched control in `U_B`.
  3. Cumulative fidelity check of the *entire* hybrid checkpoint (`P_sym + M_rem`) against the
     *original* unpeeled listing `orig` (preventing sequential drift).
"""

from __future__ import annotations

import copy
import json
import math
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import asm, decompile as dec_mod, interp, lens, shrdlu, shrdlu_opt, simplify as simp_mod, unit_graph
from .runtime import resolve_eval_device_dtype

try:
    from . import stream_mine
except ImportError:  # pragma: no cover
    stream_mine = None  # type: ignore[assignment]


# --- Data structures -----------------------------------------------------------------------------

@dataclass
class SiteBridge:
    """Linear sidecar bridge mapping one peeled circuit's symbolic stream into `(layer, sublayer)`."""

    layer: int
    sublayer: str                       # "attn" | "mlp" | "output"
    feat_kind: str                      # "scalar" | "onehot" | "vec" | "embed"
    domain: int | None
    W: np.ndarray                       # [F, d] float32
    b: np.ndarray                       # [d] float32


@dataclass
class PeeledCircuit:
    """One committed, causally verified circuit inside a `DecompileCheckpoint`."""

    name: str
    kind: str
    expr: Any
    def_head: str                       # "define-rep" | "define"
    units: list[str]
    bridges: list[SiteBridge]
    bank_dof: int
    expr_dof: int
    round_added: int
    source: str                         # "mechanistic" | "search" | "prompt"
    local_kl: float = 0.0
    ctrl_kl: float = 0.0
    subspace_r2: float = 1.0
    gloss: str = ""
    combine_rules: list[Any] = field(default_factory=list)
    draft_trig: list[int] = field(default_factory=list)


def _is_post_draft(c: PeeledCircuit) -> bool:
    """True for post-draft `r-refine` circuits that operate on `argmax(draft)` after final norm."""
    return c.kind == "r-refine" or bool(c.draft_trig)


def _normalize_refine_rule(rule: Any) -> Any:
    """Normalize `(argmax draft)` to shrdlu's built-in `out` draft-top1 identifier inside `(combine draft ...)`."""
    if not isinstance(rule, list):
        return rule
    if len(rule) == 2 and rule[0] == "argmax" and rule[1] == "draft":
        return "out"
    return [_normalize_refine_rule(x) for x in rule]


@dataclass
class PeelConfig:
    """Budgets and fidelity guardrails for iterative peeling & bounded circuit-aware search."""

    max_cum_kl: float = 0.10            # cumulative KL(orig || hybrid_k) ceiling on held-out [vs:]
    max_cum_tail_kl: float = 0.75       # cumulative 99th-percentile tail KL ceiling (auto-0.25 if out < 256)
    max_step_kl_inc: float = 0.025      # max incremental cumulative KL allowed per committed circuit
    min_cum_r2: float = 0.95            # cumulative R^2 floor vs orig (scalar out == 1 tasks only)
    min_subspace_r2: float = 0.45       # minimum held-out R^2 of Tier-2 candidate in bank subspace U_B
    min_tier1_r2: float = 0.15          # minimum held-out R^2 of Tier-1 bridge in bank subspace U_B
    tier1_beat_mean_ablate: bool = True # require Tier-1 commits to beat held-out mean-ablation of the same units
    chunk_size: int = 32                # mini-batch size for memory-safe streaming on multi-doc batches (B=128..256)
    max_hotspots: int = 8               # top unexplained RelP hotspots inspected per peel_step
    max_commits_per_step: int = 8       # cap commits per peel_step call
    max_hotspot_units: int = 12         # cap units grouped into one hotspot bank
    use_mechanistic: bool = True        # run Tier-1 mechanistic lifting on ckpt.remainder every round
    use_search: bool = True             # enable Tier-2 bounded circuit-aware search on hotspots
    max_bridge_features: int = 16       # hard cap on search bridge feature width F (bans dense embed(d) overfitting!)
    max_discrete_table: int = 64
    min_relp_edge: float = 0.015
    top_k_ov_units: int = 96
    top_k_mlp_units: int = 128
    simplify_first: bool = True
    simplify_max_kl: float = 0.025
    simplify_max_tail_kl: float = 0.20
    simplify_min_score: float = 0.985   # scalar (out == 1) 1 - RMSE/sd floor for simplify
    simplify_max_rounds: int = 1
    recruit_ensembles: bool = True
    recruit_min_r2_tr: float = 0.35
    recruit_min_r2_va: float = 0.30
    max_ensemble_units: int = 96
    commit_batch_size: int = 8
    scan_all_band_units: bool = True
    progressive_budget: bool = True
    progressive_budget_floor: float = 0.55
    peel_rare_tail: bool = False
    rare_max_fire_rate: float = 0.015
    rare_max_batches: int = 2
    seed: int = 0
    device: str | torch.device | None = None
    dtype: torch.dtype | None = None


def _band_peel_cfg(pcfg: PeelConfig, b_idx: int, n_bands: int) -> PeelConfig:
    """Scale `(max_cum_kl, max_cum_tail_kl)` smoothly across depth when `progressive_budget` is on and `n_bands >= 4`."""
    if not pcfg.progressive_budget or n_bands < 4:
        return pcfg
    floor = max(0.05, min(1.0, float(pcfg.progressive_budget_floor)))
    frac_depth = float(b_idx + 1) / float(n_bands)
    scale = floor + (1.0 - floor) * frac_depth
    bcfg = copy.copy(pcfg)
    bcfg.max_cum_kl = float(pcfg.max_cum_kl) * scale
    bcfg.max_cum_tail_kl = float(pcfg.max_cum_tail_kl) * scale
    return bcfg


def _resolve_peel_cfg(cfg: PeelConfig | None, orig: asm.Listing) -> PeelConfig:
    """Return `cfg` if given, else default `PeelConfig` with tight tail-KL (`0.25`) for `orig.out < 256`."""
    if cfg is not None:
        return cfg
    return PeelConfig(max_cum_tail_kl=(0.25 if orig.out < 256 else 0.75))


@dataclass
class Hotspot:
    """One unexplained high-RelP unit bank in `ckpt.remainder`, anchored to its real RelP parents."""

    layer: int
    sublayer: str                       # "attn" | "mlp"
    units: list[str]
    relp_score: float
    parents: list[str]                  # top 1-3 RelP parent streams (committed reps + tok/x/pos)
    q_parents: list[str] = field(default_factory=list)
    k_parents: list[str] = field(default_factory=list)
    bank_dof: int = 0
    note: str = ""


# --- Listing zeroing & serialization helpers -----------------------------------------------------

def _zero_units_inplace(lst: asm.Listing, units: list[str]) -> set[int]:
    """Zero the specified OV/MLP write rows in-place and return the modified layer indices."""
    touched: set[int] = set()
    for uid in units:
        parts = str(uid).rstrip("+-").split()
        if len(parts) != 3 or not parts[0].startswith("L"):
            continue
        l = int(parts[0][1:])
        if not (0 <= l < lst.n_layers):
            continue
        ly = lst.layers[l]
        if parts[1] == "OV" and "." in parts[2]:
            h, c = (int(z) for z in parts[2].split(".", 1))
            if 0 <= h < ly.heads and 0 <= c < ly.head_dim:
                ly.ov[h, c, 2, :] = 0.0
                touched.add(l)
        elif parts[1] == "MLP":
            m = int(parts[2])
            if 0 <= m < ly.mlp.shape[0]:
                ly.mlp[m, 2, :] = 0.0
                touched.add(l)
    return touched


def _zero_units_in_listing(lst: asm.Listing, units: list[str]) -> asm.Listing:
    """Return a copy of `lst` with the specified OV/MLP write rows zeroed out."""
    rem = copy.deepcopy(lst)
    _zero_units_inplace(rem, units)
    return rem


def prune_dead_remainder(
    lst: asm.Listing,
    *,
    eps: float = 1e-12,
    touched_out: set[int] | None = None,
) -> dict[str, int]:
    """Exact lossless dead-unit & dead-head cascade on `ckpt.remainder` (in-place, vectorized).

    Once peeled circuits zero out OV/MLP write rows, their upstream `gate`/`v` (and `v_conv`),
    `gate`/`up`, and entire heads whose OV writes are all zero (including `Q`, `K`, `B`, `gamma`,
    `a_read`, `b_read`, `A_log`, `dt_bias`, and causal convs) contribute zero to the residual stream
    and can be cleared cleanly without changing logits by even 1 ULP.
    """
    dead_ov = 0
    dead_mlp = 0
    dead_heads = 0
    for l_idx, ly in enumerate(lst.layers):
        H, D = ly.heads, ly.head_dim
        w_alive = np.max(np.abs(ly.ov[:, :, 2, :]), axis=-1) > eps  # [H, D]
        head_alive = w_alive.any(axis=-1)                           # [H]

        # 1. Dead heads (all OV write rows are zero)
        dead_h_idx = np.flatnonzero(~head_alive)
        if dead_h_idx.size > 0:
            eye_D = np.eye(D, dtype=np.float32)
            for h in dead_h_idx.tolist():
                had_any = (
                    bool(np.max(np.abs(ly.ov[h])) > eps)
                    or bool(np.max(np.abs(ly.q[h])) > eps)
                    or bool(np.max(np.abs(ly.k[h])) > eps)
                    or bool(np.max(np.abs(ly.B[h] - eye_D)) > eps)
                    or (ly.gamma is not None and bool(np.max(np.abs(ly.gamma[h] - 1.0)) > eps))
                    or (ly.a_read is not None and bool(np.max(np.abs(ly.a_read[h])) > eps))
                    or (ly.b_read is not None and bool(np.max(np.abs(ly.b_read[h])) > eps))
                    or (ly.q_conv is not None and bool(np.max(np.abs(ly.q_conv[h])) > eps))
                    or (ly.k_conv is not None and bool(np.max(np.abs(ly.k_conv[h])) > eps))
                    or (ly.v_conv is not None and bool(np.max(np.abs(ly.v_conv[h])) > eps))
                )
                if had_any:
                    simp_mod._zero_head(ly, h)
                    dead_heads += 1
                    if touched_out is not None:
                        touched_out.add(l_idx)

        # 2. Vectorized dead OV channels inside alive heads
        # Note: on `bgdn`, `o = rms_norm(out_raw, (D,))` couples all `D` value channels inside
        # an alive head, so only `gate` (`ov[:, :, 0]`, applied after RMSNorm) is 0-ULP lossless
        # to zero while the head still has live channels; `v` and `v_conv` clear once the whole
        # head dies in step 1 above.
        dead_c_mask = (~w_alive) & head_alive[:, None]
        if dead_c_mask.any():
            if ly.mixer == "bgdn":
                had_g = np.max(np.abs(ly.ov[:, :, 0, :]), axis=-1) > eps
                to_zero_ov = dead_c_mask & had_g
                n_z_ov = int(to_zero_ov.sum())
                if n_z_ov > 0:
                    ly.ov[to_zero_ov, 0, :] = 0.0
                    dead_ov += n_z_ov
                    if touched_out is not None:
                        touched_out.add(l_idx)
            else:
                had_ov = np.max(np.abs(ly.ov[:, :, :2, :]), axis=(-2, -1)) > eps
                if ly.v_conv is not None:
                    had_ov = had_ov | (np.max(np.abs(ly.v_conv), axis=-1) > eps)
                to_zero_ov = dead_c_mask & had_ov
                n_z_ov = int(to_zero_ov.sum())
                if n_z_ov > 0:
                    ly.ov[to_zero_ov] = 0.0
                    if ly.v_conv is not None:
                        ly.v_conv[to_zero_ov] = 0.0
                    dead_ov += n_z_ov
                    if touched_out is not None:
                        touched_out.add(l_idx)

        # 3. Vectorized dead MLP units
        if ly.mlp.shape[0] > 0:
            m_dead = np.max(np.abs(ly.mlp[:, 2, :]), axis=-1) <= eps
            if m_dead.any():
                m_had = np.max(np.abs(ly.mlp[:, :2, :]), axis=(-2, -1)) > eps
                to_zero_m = m_dead & m_had
                n_z_m = int(to_zero_m.sum())
                if n_z_m > 0:
                    ly.mlp[to_zero_m] = 0.0
                    dead_mlp += n_z_m
                    if touched_out is not None:
                        touched_out.add(l_idx)

    return {"dead_ov_channels": dead_ov, "dead_mlp_units": dead_mlp, "dead_heads": dead_heads}


def _slice_tensor_map(
    m: dict[Any, torch.Tensor] | None, s: int, e: int, B: int, dev: torch.device, dt: torch.dtype,
) -> dict[Any, torch.Tensor] | None:
    if not m:
        return None
    out: dict[Any, torch.Tensor] = {}
    for k, v in m.items():
        if v.ndim >= 1 and int(v.shape[0]) == 1:
            t = v
        elif v.ndim >= 1 and int(v.shape[0]) == B and (s != 0 or e != B):
            t = v[s:e]
        else:
            t = v
        out[k] = t if (t.device == dev and t.dtype == dt) else t.to(device=dev, dtype=dt)
    return out


def _expand_inject_for_br(
    inj: dict[tuple[int, str], torch.Tensor] | None,
    lst: asm.Listing,
    B_c: int,
    T_c: int,
) -> dict[tuple[int, str], torch.Tensor] | None:
    """Zero-copy `.expand(...)` of `[1, 1, d]` broadcast injections for block-routed `interp.interpret`."""
    if not inj or lst.routing_block_size <= 0:
        return inj
    out: dict[tuple[int, str], torch.Tensor] | None = None
    for k, v in inj.items():
        Tq_k = 1 if (lst.readout == "last" and k[0] == lst.n_layers - 1) else T_c
        if (
            v.ndim == 3
            and (int(v.shape[0]) == 1 or int(v.shape[1]) == 1)
            and (int(v.shape[0]) != B_c or int(v.shape[1]) != Tq_k)
        ):
            if out is None:
                out = dict(inj)
            out[k] = v.expand(B_c, Tq_k, int(v.shape[2]))
    return out if out is not None else inj


def _interpret_logits_chunked(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    chunk_size: int = 32,
    device: torch.device,
    dtype: torch.dtype,
    prepared: interp.PreparedListing | None = None,
    ablate: dict[str, torch.Tensor] | None = None,
    inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
    return_hidden: bool = False,
) -> torch.Tensor:
    """Memory-safe `interpret(..., logits_only=True)` over arbitrarily large batches `B`."""
    B = int(x.shape[0])
    T_seq = int(x.shape[1])
    if B <= chunk_size:
        ab_d = _slice_tensor_map(ablate, 0, B, B, device, dtype)
        inj_d = _expand_inject_for_br(_slice_tensor_map(inject_resid, 0, B, B, device, dtype), lst, B, T_seq)
        return interp.interpret(
            lst, x.to(device), dtype=dtype, device=device, logits_only=True,
            return_hidden=return_hidden, prepared=prepared, ablate=ab_d, inject_resid=inj_d,
        ).logits
    prep = prepared if prepared is not None else interp.prepare_listing(lst, device=device, dtype=dtype, logits_only=True)
    if return_hidden:
        lg_dev = device
    else:
        elem_bytes = 2 if dtype in (torch.bfloat16, torch.float16) else 4
        est_bytes = B * T_seq * int(lst.out) * elem_bytes
        lg_dev = device if (device.type != "cpu" and est_bytes <= 1_500_000_000) else torch.device("cpu")
    parts: list[torch.Tensor] = []
    for s in range(0, B, chunk_size):
        e = min(B, s + chunk_size)
        ab_c = _slice_tensor_map(ablate, s, e, B, device, dtype)
        inj_c = _expand_inject_for_br(_slice_tensor_map(inject_resid, s, e, B, device, dtype), lst, e - s, T_seq)
        lg = interp.interpret(
            lst, x[s:e].to(device), dtype=dtype, device=device, logits_only=True,
            return_hidden=return_hidden, prepared=prep, ablate=ab_c, inject_resid=inj_c,
        ).logits
        lg_d = lg.detach()
        parts.append(lg_d if lg_d.device == lg_dev else lg_d.to(lg_dev))
    return torch.cat(parts, dim=0)


def _eval_bindings_env(
    prog: shrdlu.Program,
    x_cpu: torch.Tensor,
    *,
    prepend_bindings: list[tuple[str, str, Any]] | None = None,
    tokenizer: Any | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
) -> shrdlu.EvalResult:
    """Evaluate ONLY top-level `define`/`define-rep` bindings without allocating `[B, T, V]` combine logits."""
    bind_body: list[Any] = []
    seen_nms: set[str] = set()
    if prepend_bindings:
        for dh, nm, ex in prepend_bindings:
            if nm not in seen_nms:
                bind_body.append([dh, nm, ex])
                seen_nms.add(nm)
    for f in prog.body[:-1]:
        if isinstance(f, list) and len(f) == 3 and f[0] in ("define", "define-rep") and f[1] != "draft":
            if str(f[1]) not in seen_nms:
                bind_body.append(f)
                seen_nms.add(str(f[1]))
    bind_body.append(0)
    p_bind = shrdlu.Program(
        arch=prog.arch, n=int(x_cpu.shape[1]), vocab=prog.vocab, out=prog.out,
        readout=prog.readout, causal=prog.causal, nope=prog.nope, body=bind_body,
        tokenizer=prog.tokenizer,
    )
    tok_obj = None if isinstance(tokenizer, str) else tokenizer
    return shrdlu.eval_program(p_bind, x_cpu, tokenizer=tok_obj, encode_token=encode_token, vocab_size=prog.out)


def _zero_ablate_map(lst: asm.Listing, units: list[str], T: int, dev: torch.device, dt: torch.dtype) -> dict[str, torch.Tensor]:
    """Build zero-ablation dict `{unit_name: zeros}` for fast GPU-resident candidate checks (0 deepcopy!)."""
    out: dict[str, torch.Tensor] = {}
    for uid in units:
        u = str(uid).rstrip("+-")
        st = _unit_site(u)
        if st is None:
            continue
        l, _ = st
        Tq = 1 if (lst.readout == "last" and l == lst.n_layers - 1) else T
        out[u] = torch.zeros((1, Tq), device=dev, dtype=dt)
    return out


def _unit_site(uid: str) -> tuple[int, str] | None:
    parts = str(uid).rstrip("+-").split()
    if len(parts) != 3 or not parts[0].startswith("L"):
        return None
    l = int(parts[0][1:])
    if parts[1] == "OV":
        return (l, "attn")
    if parts[1] == "MLP":
        return (l, "mlp")
    return None


def _count_ov_mlp_units(lst: asm.Listing) -> int:
    total = 0
    for ly in lst.layers:
        total += int(ly.ov[:, :, 2].any(axis=-1).sum())
        if ly.mlp.shape[0] > 0:
            total += int(ly.mlp[:, 2].any(axis=-1).sum())
    return total


def _save_listing_npz(lst: asm.Listing, path: Path) -> None:
    """Lossless compact binary serialization of any `Listing` (fast even at 86.5M+ scale)."""
    meta = {
        "arch": lst.arch,
        "n": lst.n,
        "readout": lst.readout,
        "causal": lst.causal,
        "pos_embed": lst.pos_embed,
        "heads": lst.heads,
        "head_dim": lst.head_dim,
        "mlp_dim": lst.mlp_dim,
        "d": lst.d,
        "vocab": lst.vocab,
        "out": lst.out,
        "conv_size": lst.conv_size,
        "routing_block_size": lst.routing_block_size,
        "has_val_bias": lst.val_bias is not None,
        "has_readout_router": lst.readout_router is not None,
        "mixers": [ly.mixer for ly in lst.layers],
        "layer_flags": [
            {
                "has_gamma": ly.gamma is not None,
                "has_a_read": ly.a_read is not None,
                "has_attn_router": ly.attn_router is not None,
                "has_mlp_router": ly.mlp_router is not None,
            }
            for ly in lst.layers
        ],
    }
    arrays: dict[str, np.ndarray] = {
        "__meta__": np.array(json.dumps(meta)),
        "embed": lst.embed,
        "pos": lst.pos,
        "reads": lst.reads,
    }
    if lst.val_bias is not None:
        arrays["val_bias"] = lst.val_bias
    if lst.readout_router is not None:
        arrays["rr_q"], arrays["rr_b"] = lst.readout_router
    for l, ly in enumerate(lst.layers):
        p = f"L{l}_"
        arrays[p + "q"] = ly.q
        arrays[p + "k"] = ly.k
        arrays[p + "B"] = ly.B
        arrays[p + "ov"] = ly.ov
        arrays[p + "mlp"] = ly.mlp
        if ly.gamma is not None:
            arrays[p + "gamma"] = ly.gamma
        if ly.a_read is not None:
            arrays[p + "a_read"] = ly.a_read
            arrays[p + "b_read"] = ly.b_read
            arrays[p + "A_log"] = ly.A_log
            arrays[p + "dt_bias"] = ly.dt_bias
            arrays[p + "q_conv"] = ly.q_conv
            arrays[p + "k_conv"] = ly.k_conv
            arrays[p + "v_conv"] = ly.v_conv
        if ly.attn_router is not None:
            arrays[p + "ar_q"], arrays[p + "ar_b"] = ly.attn_router
        if ly.mlp_router is not None:
            arrays[p + "mr_q"], arrays[p + "mr_b"] = ly.mlp_router
    np.savez(path, **arrays)


def _load_listing_npz(path: Path) -> asm.Listing:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"].item()))
        layers: list[asm.Layer] = []
        for l, (mx, lf) in enumerate(zip(meta["mixers"], meta["layer_flags"])):
            p = f"L{l}_"
            layers.append(
                asm.Layer(
                    mixer=mx,
                    q=z[p + "q"].copy(),
                    k=z[p + "k"].copy(),
                    B=z[p + "B"].copy(),
                    ov=z[p + "ov"].copy(),
                    mlp=z[p + "mlp"].copy(),
                    gamma=z[p + "gamma"].copy() if lf["has_gamma"] else None,
                    a_read=z[p + "a_read"].copy() if lf["has_a_read"] else None,
                    b_read=z[p + "b_read"].copy() if lf["has_a_read"] else None,
                    A_log=z[p + "A_log"].copy() if lf["has_a_read"] else None,
                    dt_bias=z[p + "dt_bias"].copy() if lf["has_a_read"] else None,
                    q_conv=z[p + "q_conv"].copy() if lf["has_a_read"] else None,
                    k_conv=z[p + "k_conv"].copy() if lf["has_a_read"] else None,
                    v_conv=z[p + "v_conv"].copy() if lf["has_a_read"] else None,
                    attn_router=(z[p + "ar_q"].copy(), z[p + "ar_b"].copy()) if lf["has_attn_router"] else None,
                    mlp_router=(z[p + "mr_q"].copy(), z[p + "mr_b"].copy()) if lf["has_mlp_router"] else None,
                )
            )
        return asm.Listing(
            arch=meta["arch"],
            n=meta["n"],
            readout=meta["readout"],
            causal=meta["causal"],
            pos_embed=meta["pos_embed"],
            heads=meta["heads"],
            head_dim=meta["head_dim"],
            mlp_dim=meta["mlp_dim"],
            d=meta["d"],
            vocab=meta["vocab"],
            out=meta["out"],
            conv_size=meta["conv_size"],
            embed=z["embed"].copy(),
            pos=z["pos"].copy(),
            layers=layers,
            reads=z["reads"].copy(),
            val_bias=z["val_bias"].copy() if meta["has_val_bias"] else None,
            routing_block_size=meta["routing_block_size"],
            readout_router=(z["rr_q"].copy(), z["rr_b"].copy()) if meta["has_readout_router"] else None,
        )


def _cond_int_domain(expr: Any, *, max_domain: int = 16) -> int | None:
    """Return `k + 1` when `expr` is a discrete integer-branched `(cond (p1 1) ... (else 0))`."""
    if not isinstance(expr, list) or len(expr) < 3 or expr[0] != "cond":
        return None
    vals: list[int] = []
    for cl in expr[1:]:
        if not isinstance(cl, list) or len(cl) != 2:
            return None
        v = cl[1]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not float(v).is_integer():
            return None
        iv = int(v)
        if iv < 0 or iv >= max_domain:
            return None
        vals.append(iv)
    dom = max(vals) + 1
    return dom if 2 <= dom <= max_domain else None


def _stream_to_features(
    sv: shrdlu.StreamVal,
    lst: asm.Listing,
    *,
    max_one_hot: int = 64,
    expr: Any | None = None,
) -> tuple[np.ndarray, str, int | None]:
    """Convert a `shrdlu.StreamVal` into a float64 feature matrix `[B, T, F]` for sidecar bridging."""
    arr = sv.data.detach().cpu().numpy().astype(np.float64)
    is_n = sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None
    if arr.ndim == 3:
        feats = arr
        if is_n is not None:
            feats = np.concatenate([feats, is_n.astype(np.float64)[..., None]], axis=-1)
        return feats, "vec", int(arr.shape[-1])
    if sv.kind in ("enum", "pos") and sv.domain is not None and 2 <= sv.domain <= max_one_hot:
        idx = np.clip(np.rint(arr).astype(np.int64), 0, sv.domain - 1)
        oh = np.eye(sv.domain, dtype=np.float64)[idx]
        if is_n is not None:
            oh = np.where(is_n[..., None], 0.0, oh)
            oh = np.concatenate([oh, is_n.astype(np.float64)[..., None]], axis=-1)
        return oh, "onehot", int(sv.domain)
    if expr is not None and arr.ndim == 2:
        cond_dom = _cond_int_domain(expr, max_domain=min(16, max_one_hot))
        if cond_dom is not None:
            idx = np.clip(np.rint(arr).astype(np.int64), 0, cond_dom - 1)
            oh = np.eye(cond_dom, dtype=np.float64)[idx]
            if is_n is not None:
                oh = np.where(is_n[..., None], 0.0, oh)
                oh = np.concatenate([oh, is_n.astype(np.float64)[..., None]], axis=-1)
            return oh, "onehot", int(cond_dom)
    if sv.kind == "enum" and lst.vocab is not None and sv.domain == lst.vocab:
        idx = np.clip(np.rint(arr).astype(np.int64), 0, lst.vocab - 1)
        emb = lst.embed[idx].astype(np.float64)
        if is_n is not None:
            emb = np.where(is_n[..., None], 0.0, emb)
        return emb, "embed", int(lst.vocab)
    feats = arr[..., None]
    if is_n is not None:
        feats = np.concatenate([feats, is_n.astype(np.float64)[..., None]], axis=-1)
    return feats, "scalar", sv.domain


def _isin_tensor(ids: torch.Tensor, vals: list[int]) -> torch.Tensor:
    """Return `[..., 1]` bool mask for `ids in vals` on `ids.device` (CPU/CUDA/MPS safe)."""
    if not vals:
        return torch.zeros((*ids.shape, 1), dtype=torch.bool, device=ids.device)
    if len(vals) == 1:
        return (ids == int(vals[0])).unsqueeze(-1)
    v_t = torch.tensor([int(v) for v in vals], dtype=ids.dtype, device=ids.device)
    return (ids.unsqueeze(-1) == v_t).any(dim=-1, keepdim=True)


def _draft_top1_from_hidden(
    hid: torch.Tensor,
    W_U_dt: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute `argmax(hid @ W_U.T)` in 256-token chunks on `W_U_dt.device` (zero `[B, T, V]` alloc)."""
    dev = W_U_dt.device
    dt = W_U_dt.dtype
    lead_shape = hid.shape[:-1]
    h_f = hid.detach()
    if h_f.device != dev or h_f.dtype != dt:
        h_f = h_f.to(device=dev, dtype=dt)
    h_f = h_f.reshape(-1, int(h_f.shape[-1]))
    n_tok = int(h_f.shape[0])
    out = torch.empty(n_tok, dtype=torch.long, device=dev)
    W_U_T = W_U_dt.T
    for s in range(0, n_tok, chunk_size):
        e = min(n_tok, s + chunk_size)
        out[s:e] = (h_f[s:e] @ W_U_T).argmax(dim=-1)
    return out.reshape(lead_shape)


def _apply_post_draft_hidden(
    draft_hidden: torch.Tensor,
    active_post_draft: list[tuple[list[int], SiteBridge]],
    W_U_dt: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Apply post-draft `r-refine` bridges onto post-norm `draft_hidden` `[B, Tq, d]` (zero `[B, T, V]` alloc)."""
    if not active_post_draft:
        return draft_hidden
    dev = W_U_dt.device
    dt = W_U_dt.dtype
    h_base = draft_hidden.to(device=dev, dtype=dt)
    draft_top1 = _draft_top1_from_hidden(h_base, W_U_dt, chunk_size=chunk_size)
    delta_post: torch.Tensor | None = None
    d = int(h_base.shape[-1])
    for d_trig, br in active_post_draft:
        if br.W.shape[0] != 1 or br.W.shape[1] != d:
            continue
        m = _isin_tensor(draft_top1, d_trig).to(dtype=dt)  # [B, Tq, 1]
        W_t = torch.as_tensor(np.ascontiguousarray(br.W, dtype=np.float32), device=dev, dtype=dt)  # [1, d]
        b_t = torch.as_tensor(np.ascontiguousarray(br.b, dtype=np.float32), device=dev, dtype=dt)  # [d]
        dp = m @ W_t + b_t
        delta_post = dp if delta_post is None else (delta_post + dp)
    return h_base if delta_post is None else (h_base + delta_post)


def _project_hidden_to_logits(
    hid: torch.Tensor,
    W_U_dt: torch.Tensor,
    *,
    readout: str,
    chunk_size: int = 32,
) -> torch.Tensor:
    """Project post-norm hidden `[B, Tq, d]` to `[B, Tq, V]` (or `[B, V]` for `readout == 'last'`)."""
    dev = W_U_dt.device
    dt = W_U_dt.dtype
    B = int(hid.shape[0])
    Tq = int(hid.shape[1])
    V = int(W_U_dt.shape[0])
    elem_bytes = 2 if dt in (torch.bfloat16, torch.float16) else 4
    est_bytes = B * Tq * V * elem_bytes
    lg_dev = dev if (dev.type != "cpu" and est_bytes <= 1_500_000_000) else torch.device("cpu")
    W_U_T = W_U_dt.T
    cs = max(1, int(chunk_size))
    if B <= cs and est_bytes <= 1_500_000_000:
        h_d = hid if (hid.device == dev and hid.dtype == dt) else hid.to(device=dev, dtype=dt)
        lg = h_d @ W_U_T
        if readout == "last":
            lg = lg[:, -1]
        return lg if lg.device == lg_dev else lg.to(lg_dev)
    parts: list[torch.Tensor] = []
    for s in range(0, B, cs):
        e = min(B, s + cs)
        hc = hid[s:e]
        if hc.device != dev or hc.dtype != dt:
            hc = hc.to(device=dev, dtype=dt)
        lg_c = (hc @ W_U_T).detach()
        if readout == "last":
            lg_c = lg_c[:, -1]
        parts.append(lg_c if lg_c.device == lg_dev else lg_c.to(lg_dev))
    return torch.cat(parts, dim=0)


def _fit_bridge(X_tr: np.ndarray, Y_tr: np.ndarray, ridge: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Fit `[F, d]` linear bridge + `[d]` bias strictly on train split `[:vs]`."""
    N, F_dim = X_tr.shape
    Xa = np.concatenate([X_tr, np.ones((N, 1), dtype=np.float64)], axis=1)
    G = Xa.T @ Xa + ridge * np.eye(F_dim + 1, dtype=np.float64)
    G[-1, -1] -= ridge * 0.999
    W_aug = np.linalg.solve(G, Xa.T @ Y_tr)
    return W_aug[:-1].astype(np.float32), W_aug[-1].astype(np.float32)


def _precompute_lse(
    logits: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> torch.Tensor | None:
    """Precompute `logsumexp [..., 1]` once on `logits.device` to halve KL cost."""
    lg = logits.detach()
    if lg.shape[-1] == 1:
        return None
    lead_shape = lg.shape[:-1]
    flat = lg.reshape(-1, lg.shape[-1])
    n_tok = int(flat.shape[0])
    calc_dt = torch.float64 if (flat.device.type == "cpu" and flat.shape[-1] < 4096) else torch.float32
    lse_out = torch.empty((n_tok, 1), dtype=calc_dt, device=lg.device)
    for s in range(0, n_tok, chunk_size):
        e = min(n_tok, s + chunk_size)
        c = flat[s:e].to(calc_dt)
        lse_out[s:e] = torch.logsumexp(c, dim=-1, keepdim=True)
    return lse_out.reshape(*lead_shape, 1)


def _scalar_r2(
    base_logits: torch.Tensor,
    alt_logits: torch.Tensor,
    pos_mask: torch.Tensor | None = None,
) -> float:
    """Compute exact held-out R^2 for scalar (`out == 1`) outputs."""
    b_t = base_logits.detach()
    a_t = alt_logits.detach()
    if a_t.device != b_t.device:
        a_t = a_t.to(device=b_t.device)
    if pos_mask is not None and b_t.ndim == 3:
        m = pos_mask.to(device=b_t.device).bool()
        if m.any():
            b_flat, a_flat = b_t[m], a_t[m]
        else:
            b_flat, a_flat = b_t.reshape(-1, 1), a_t.reshape(-1, 1)
    else:
        b_flat, a_flat = b_t.reshape(-1, 1), a_t.reshape(-1, 1)
    if int(b_flat.shape[0]) == 0:
        return 1.0
    return dec_mod._r2(b_flat.float().cpu().numpy(), a_flat.float().cpu().numpy())


def _kl_vec(
    base_logits: torch.Tensor,
    alt_logits: torch.Tensor,
    *,
    base_lse: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute per-token `kl_vec` on-device in ONE chunked pass with ZERO per-chunk syncs."""
    b_t = base_logits.detach()
    a_t = alt_logits.detach()
    if a_t.device != b_t.device:
        a_t = a_t.to(device=b_t.device)
    lead_shape = b_t.shape[:-1]
    b_flat = b_t.reshape(-1, b_t.shape[-1])
    a_flat = a_t.reshape(-1, a_t.shape[-1])
    n_tok = int(b_flat.shape[0])
    calc_dt = torch.float64 if (b_flat.device.type == "cpu" and b_flat.shape[-1] < 4096) else torch.float32
    blse_flat = (
        base_lse.detach().to(device=b_t.device, dtype=calc_dt).reshape(n_tok, 1)
        if base_lse is not None
        else None
    )
    kl_out = torch.empty(n_tok, dtype=torch.float32, device=b_t.device)
    for s in range(0, n_tok, chunk_size):
        e = min(n_tok, s + chunk_size)
        bc = b_flat[s:e].to(calc_dt)
        ac = a_flat[s:e].to(calc_dt)
        lp = (bc - blse_flat[s:e]) if blse_flat is not None else F.log_softmax(bc, dim=-1)
        lq = F.log_softmax(ac, dim=-1)
        kl_out[s:e] = (lp.exp() * (lp - lq)).sum(-1).clamp_min(0.0).float()
    return kl_out.reshape(lead_shape)


def _kl_tail(
    base_logits: torch.Tensor,
    alt_logits: torch.Tensor,
    pos_mask: torch.Tensor | None = None,
    *,
    base_lse: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> tuple[float, float]:
    """Return `(mean_kl, tail_kl_99)` memory-safely with ZERO per-chunk GPU syncs (or `(1 - r2, 1 - r2)` for scalar)."""
    b_t = base_logits.detach()
    a_t = alt_logits.detach()
    if a_t.device != b_t.device:
        a_t = a_t.to(device=b_t.device)
    use_mask = False
    m: torch.Tensor | None = None
    if pos_mask is not None and b_t.ndim == 3:
        m = pos_mask.to(device=b_t.device).bool()
        if m.any():
            use_mask = True
    if use_mask:
        assert m is not None
        b_flat, a_flat = b_t[m], a_t[m]
        blse_sel = base_lse.detach().to(device=b_t.device)[m] if base_lse is not None else None
    else:
        b_flat, a_flat = b_t.reshape(-1, b_t.shape[-1]), a_t.reshape(-1, a_t.shape[-1])
        blse_sel = base_lse.detach().to(device=b_t.device).reshape(-1, 1) if base_lse is not None else None
    n_tok = int(b_flat.shape[0])
    if n_tok == 0:
        return 0.0, 0.0
    if b_flat.shape[-1] == 1:
        r2 = dec_mod._r2(b_flat.float().cpu().numpy(), a_flat.float().cpu().numpy())
        err = max(0.0, 1.0 - r2)
        return err, err
    calc_dt = torch.float64 if (b_flat.device.type == "cpu" and b_flat.shape[-1] < 4096) else torch.float32
    if blse_sel is not None:
        blse_sel = blse_sel.to(dtype=calc_dt)
    kl_all = torch.empty(n_tok, dtype=torch.float32, device=b_flat.device)
    for s in range(0, n_tok, chunk_size):
        e = min(n_tok, s + chunk_size)
        bc = b_flat[s:e].to(calc_dt)
        ac = a_flat[s:e].to(calc_dt)
        lp = (bc - blse_sel[s:e]) if blse_sel is not None else F.log_softmax(bc, dim=-1)
        lq = F.log_softmax(ac, dim=-1)
        kl_all[s:e] = (lp.exp() * (lp - lq)).sum(-1).clamp_min(0.0).float()
    k_top = max(1, int(math.ceil(0.01 * n_tok)))
    stats = torch.stack([
        kl_all.mean(),
        kl_all.topk(k_top).values.mean(),
    ]).cpu().tolist()
    return float(stats[0]), float(stats[1])


def _precompute_hidden_ref_from_hidden(
    hid: torch.Tensor,
    W_U_dt: torch.Tensor,
    *,
    W_U_f32: torch.Tensor | None = None,
    lead_shape: tuple[int, ...] | None = None,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute `(ref_ent, ref_expected_w)` directly from post-norm `hid` without `[B, T, V]` alloc."""
    return dec_mod._precompute_hidden_kl_ref_from_hidden(
        hid, W_U_dt, W_U_f32=W_U_f32, lead_shape=lead_shape, chunk_size=chunk_size
    )


def _kl_vec_hidden(
    ref_ent: torch.Tensor,
    ref_expected_w: torch.Tensor,
    alt_hidden: torch.Tensor,
    W_U_dt: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute per-token `kl_vec` directly from post-norm `alt_hidden` (zero `[B, T, V]` alloc)."""
    dev = W_U_dt.device
    dt = W_U_dt.dtype
    d = int(W_U_dt.shape[1])
    lead_shape = ref_ent.shape
    ent_f = (ref_ent.detach() if ref_ent.device == dev else ref_ent.detach().to(dev)).reshape(-1)
    expw_f = (ref_expected_w.detach() if ref_expected_w.device == dev else ref_expected_w.detach().to(dev)).reshape(-1, d)
    h_t = alt_hidden.detach()
    if h_t.device != dev or h_t.dtype != dt:
        h_t = h_t.to(device=dev, dtype=dt)
    h_f = h_t.reshape(-1, d)
    n_tok = int(ent_f.shape[0])
    W_U_T = W_U_dt.T
    kl_out = torch.empty(n_tok, dtype=torch.float32, device=dev)
    for s in range(0, n_tok, chunk_size):
        e = min(n_tok, s + chunk_size)
        hc = h_f[s:e]
        lse = simp_mod._logsumexp_f32(hc @ W_U_T)
        dot = (expw_f[s:e] * hc.float()).sum(dim=-1)
        kl_out[s:e] = (ent_f[s:e] + lse - dot).clamp_min(0.0)
    return kl_out.reshape(lead_shape)


def _kl_tail_hidden(
    ref_ent: torch.Tensor,
    ref_expected_w: torch.Tensor,
    alt_hidden: torch.Tensor,
    W_U_dt: torch.Tensor,
    pos_mask: torch.Tensor | None = None,
    *,
    chunk_size: int = 256,
) -> tuple[float, float]:
    """Return `(mean_kl, tail_kl_99)` directly from post-norm `alt_hidden` (1 GPU sync, zero `[B, T, V]`)."""
    dev = W_U_dt.device
    dt = W_U_dt.dtype
    d = int(W_U_dt.shape[1])
    ent_t = ref_ent.detach() if ref_ent.device == dev else ref_ent.detach().to(dev)
    expw_t = ref_expected_w.detach() if ref_expected_w.device == dev else ref_expected_w.detach().to(dev)
    h_t = alt_hidden.detach()
    if h_t.device != dev or h_t.dtype != dt:
        h_t = h_t.to(device=dev, dtype=dt)
    if pos_mask is not None and ent_t.ndim == 2 and h_t.ndim == 3 and h_t.shape[:2] == ent_t.shape:
        m = pos_mask.to(device=dev).bool()
        if m.any():
            ent_f = ent_t[m]
            expw_f = expw_t[m]
            h_f = h_t[m]
        else:
            ent_f = ent_t.reshape(-1)
            expw_f = expw_t.reshape(-1, d)
            h_f = h_t.reshape(-1, d)
    else:
        ent_f = ent_t.reshape(-1)
        expw_f = expw_t.reshape(-1, d)
        h_f = h_t.reshape(-1, d)
    n_tok = int(ent_f.shape[0])
    if n_tok == 0:
        return 0.0, 0.0
    W_U_T = W_U_dt.T
    kl_all = torch.empty(n_tok, dtype=torch.float32, device=dev)
    for s in range(0, n_tok, chunk_size):
        e = min(n_tok, s + chunk_size)
        hc = h_f[s:e]
        lse = simp_mod._logsumexp_f32(hc @ W_U_T)
        dot = (expw_f[s:e] * hc.float()).sum(dim=-1)
        kl_all[s:e] = (ent_f[s:e] + lse - dot).clamp_min(0.0)
    k_top = max(1, int(math.ceil(0.01 * n_tok)))
    stats = torch.stack([
        kl_all.mean(),
        kl_all.topk(k_top).values.mean(),
    ]).cpu().tolist()
    return float(stats[0]), float(stats[1])


# --- Persistent Decompilation Checkpoint ---------------------------------------------------------

class DecompileCheckpoint:
    """Persistent Ghidra-style hybrid checkpoint (`program.shrdlu` + shrinking `remainder.etaoin` + bridges)."""

    def __init__(
        self,
        orig: asm.Listing,
        *,
        remainder: asm.Listing | None = None,
        circuits: list[PeeledCircuit] | None = None,
        combine_rules: list[Any] | None = None,
        final_expr: Any | None = None,
        glosses: dict[str, str] | None = None,
        history: list[dict[str, Any]] | None = None,
        round_idx: int = 0,
        rep_graph: dict[str, Any] | None = None,
        tokenizer: str | None = None,
        simplified_removed_units: int = 0,
        simplified_first_done: bool = False,
    ) -> None:
        self.orig = orig
        self._remainder = copy.deepcopy(orig) if (remainder is None or remainder is orig) else remainder
        self.circuits: list[PeeledCircuit] = list(circuits or [])
        self.combine_rules: list[Any] = list(combine_rules or [])
        self.final_expr: Any | None = final_expr
        self.glosses: dict[str, str] = dict(glosses or {})
        self.history: list[dict[str, Any]] = list(history or [])
        self.round_idx = round_idx
        self.rep_graph: dict[str, Any] = dict(rep_graph or {})
        self.tokenizer: str | None = tokenizer
        self.simplified_removed_units: int = int(simplified_removed_units)
        self.simplified_first_done: bool = bool(simplified_first_done)
        self._total_orig_units = max(1, _count_ov_mlp_units(orig))
        self._remainder_units_cache: int | None = None
        self._version: int = 0
        self._merge_version: int = 0
        # Maps (id(x), shape, max_one_hot, dev, dt) -> (weakref(x), version, merge_version, n_circuits, last_cid, env_dict, base_inject)
        self._base_inject_cache: dict[
            tuple[Any, ...],
            tuple[weakref.ref[torch.Tensor], int, int, int, int, dict[str, Any], dict[tuple[int, str], torch.Tensor]],
        ] = {}

    @property
    def remainder(self) -> asm.Listing:
        return self._remainder

    @remainder.setter
    def remainder(self, val: asm.Listing) -> None:
        self._remainder = val
        self._remainder_units_cache = None
        self._version += 1
        self._merge_version += 1

    def invalidate_remainder_units(self, *, invalidate_cache: bool = False) -> None:
        self._remainder_units_cache = None
        self._version += 1
        if invalidate_cache:
            self._merge_version += 1
            self._base_inject_cache.clear()

    def commit_circuit(self, cand: PeeledCircuit) -> tuple[PeeledCircuit, bool]:
        """Commit `cand` into `self.circuits`, merging cross-layer canonical duplicates cleanly.

        When an existing circuit `c_exist` has the same `def_head` and identical
        `shrdlu_opt._canonical_key(expr)`, merges units, bridges (summing `W` and `b` for
        matching `(layer, sublayer, feat_kind, W.shape)`), `bank_dof`, unit-weighted
        `subspace_r2`, and renamed `combine_rules` into `c_exist`.
        Returns `(committed_circuit, was_merged)`.
        """
        ck = shrdlu_opt._canonical_key(cand.expr)
        cand_is_pd = _is_post_draft(cand)
        cand_dt_key = tuple(sorted(set(int(t) for t in cand.draft_trig))) if cand_is_pd else ()
        target: PeeledCircuit | None = None
        if not cand_is_pd and isinstance(cand.expr, str):
            for c_ex in self.circuits:
                if not _is_post_draft(c_ex) and c_ex.name == cand.expr:
                    target = c_ex
                    break
        if target is None:
            for c_ex in self.circuits:
                if _is_post_draft(c_ex) != cand_is_pd:
                    continue
                if cand_is_pd:
                    if tuple(sorted(set(int(t) for t in c_ex.draft_trig))) == cand_dt_key and shrdlu_opt._canonical_key(c_ex.expr) == ck:
                        target = c_ex
                        break
                elif c_ex.def_head == cand.def_head and shrdlu_opt._canonical_key(c_ex.expr) == ck:
                    target = c_ex
                    break
        if target is None:
            self.circuits.append(cand)
            if cand.gloss:
                self.glosses[cand.name] = cand.gloss
            self._version += 1
            return cand, False

        old_n = len(target.units)
        seen_u = set(target.units)
        new_u = [u for u in cand.units if u not in seen_u]
        target.units.extend(new_u)
        new_n = len(new_u)

        for br in cand.bridges:
            merged_br = False
            for ex_br in target.bridges:
                if (
                    ex_br.layer == br.layer
                    and ex_br.sublayer == br.sublayer
                    and ex_br.feat_kind == br.feat_kind
                    and ex_br.W.shape == br.W.shape
                ):
                    ex_br.W = (ex_br.W.astype(np.float32) + br.W.astype(np.float32)).astype(np.float32)
                    ex_br.b = (ex_br.b.astype(np.float32) + br.b.astype(np.float32)).astype(np.float32)
                    merged_br = True
                    break
            if not merged_br:
                target.bridges.append(
                    SiteBridge(
                        layer=br.layer,
                        sublayer=br.sublayer,
                        feat_kind=br.feat_kind,
                        domain=br.domain,
                        W=br.W.astype(np.float32).copy(),
                        b=br.b.astype(np.float32).copy(),
                    )
                )

        target.bank_dof += int(cand.bank_dof)
        tot_u = old_n + new_n
        if tot_u > 0:
            target.subspace_r2 = round(
                (float(target.subspace_r2) * old_n + float(cand.subspace_r2) * new_n) / float(tot_u),
                4,
            )

        if cand.combine_rules:
            rename_map = {cand.name: target.name} if cand.name != target.name else {}
            existing_rks = {shrdlu.format_expr(r, width=10_000) for r in target.combine_rules}
            for r in cand.combine_rules:
                r_ren = shrdlu_opt._rename_expr(copy.deepcopy(r), rename_map) if rename_map else copy.deepcopy(r)
                rk = shrdlu.format_expr(r_ren, width=10_000)
                if rk not in existing_rks:
                    existing_rks.add(rk)
                    target.combine_rules.append(r_ren)

        self._version += 1
        self._merge_version += 1
        return target, True

    @property
    def peeled_units(self) -> set[str]:
        return {str(u).rstrip("+-") for c in self.circuits for u in c.units}

    @property
    def remainder_units(self) -> int:
        if self._remainder_units_cache is None:
            self._remainder_units_cache = _count_ov_mlp_units(self._remainder)
        return self._remainder_units_cache

    @property
    def live_after_simplify_units(self) -> int:
        return max(1, self._total_orig_units - self.simplified_removed_units)

    @property
    def peeled_fraction(self) -> float:
        return round(len(self.peeled_units) / self.live_after_simplify_units, 4)

    @property
    def peeled_of_orig(self) -> float:
        return round(len(self.peeled_units) / max(1, self._total_orig_units), 4)

    @property
    def explained_fraction(self) -> float:
        return round(
            min(1.0, (self.simplified_removed_units + len(self.peeled_units)) / max(1, self._total_orig_units)),
            4,
        )

    @property
    def hole_fraction(self) -> float:
        return round(self.remainder_units / max(1, self._total_orig_units), 4)

    def simplify_initial(
        self,
        x_cal: torch.Tensor,
        *,
        cfg: PeelConfig | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        """Run 1 tight round of `simplify.simplify` on `self.remainder` ONCE before peeling begins.

        Keeps `self.orig` 100% untouched and accounts for `simplified_removed_units` separately
        from `peeled_units` so simplification is never conflated with symbolic `.shrdlu` peeling.
        """
        t0 = time.perf_counter()
        before_u = self.remainder_units
        if (
            self.simplified_first_done
            or self.round_idx != 0
            or self.circuits
            or self.remainder.n_layers == 0
            or before_u == 0
        ):
            self.simplified_first_done = True
            return {
                "skipped": True,
                "raw_units": before_u,
                "simplified_units": before_u,
                "removed_ov_mlp": 0,
                "kl": 0.0,
                "tail_kl": 0.0,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }

        pcfg = _resolve_peel_cfg(cfg, self.orig)
        dev, dt = resolve_eval_device_dtype(
            device or pcfg.device,
            dtype or pcfg.dtype,
            fallback_device=x_cal.device,
            work_size=x_cal.numel() * self.orig.d,
        )
        max_kl_eff = pcfg.simplify_max_kl
        max_tail_eff = pcfg.simplify_max_tail_kl
        if self.orig.out < 256:
            # Auto-tighten on small/exact tasks so exact behavior stays preserved.
            max_kl_eff = min(float(max_kl_eff), 0.005)
            max_tail_eff = min(float(max_tail_eff), 0.02)

        cal_b = min(int(x_cal.shape[0]), max(1, int(pcfg.chunk_size)))
        s_res = simp_mod.simplify(
            self.remainder,
            x_cal[:cal_b],
            max_kl=max_kl_eff,
            max_tail_kl=max_tail_eff,
            min_score=pcfg.simplify_min_score,
            scalar=(self.orig.out == 1),
            sigfigs=None,
            max_rounds=max(1, int(pcfg.simplify_max_rounds)),
            prune_width=False,
            device=dev,
            dtype=dt,
        )
        after_u = _count_ov_mlp_units(s_res.listing)
        removed = max(0, before_u - after_u)
        self.remainder = s_res.listing
        self.simplified_removed_units = removed
        self.simplified_first_done = True
        self._base_inject_cache.clear()
        out_s: dict[str, Any] = {
            "skipped": False,
            "raw_units": int(s_res.report["raw"]["units"]),
            "simplified_units": int(s_res.report["simplified"]["units"]),
            "raw_ov_mlp": before_u,
            "simplified_ov_mlp": after_u,
            "removed_ov_mlp": removed,
            "kl": float(s_res.report.get("kl") or 0.0),
            "tail_kl": float(s_res.report.get("tail_kl") or 0.0),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        if self.orig.out == 1 and s_res.report.get("score") is not None:
            out_s["score"] = float(s_res.report["score"])
        return out_s

    def build_program(self, *, simplify: bool = True, seq_len: int | None = None) -> shrdlu.Program:
        """Assemble the current standalone pure `.shrdlu` program from committed circuits."""
        body: list[Any] = []
        names: list[str] = []
        base_combine_rules: list[Any] = []
        refine_rules_raw: list[Any] = []
        for c in self.circuits:
            if _is_post_draft(c):
                r_list = c.combine_rules if c.combine_rules else (
                    [c.expr] if (isinstance(c.expr, list) and c.expr and c.expr[0] in ("boost", "suppress", "copy")) else []
                )
                for r in r_list:
                    refine_rules_raw.append(_normalize_refine_rule(copy.deepcopy(r)))
                continue
            body.append([c.def_head, c.name, copy.deepcopy(c.expr)])
            names.append(c.name)
            base_combine_rules.extend(c.combine_rules)

        rem_live = self.remainder_units
        bound_now = set(names) | {"in", "out", "x", "pos", "n", "uniform"}
        all_combine_rules = base_combine_rules + list(self.combine_rules)

        refine_rules: list[Any] = []
        if refine_rules_raw:
            seen_rrk: set[str] = set()
            bound_ref = bound_now | {"draft", "out"}
            for r in refine_rules_raw:
                refs_r: set[str] = set()
                shrdlu_opt._collect_free_refs(r, refs_r)
                if refs_r <= bound_ref:
                    rk = shrdlu.format_expr(r, width=10_000)
                    if rk not in seen_rrk:
                        seen_rrk.add(rk)
                        refine_rules.append(copy.deepcopy(r))

        if self.final_expr is not None and rem_live == 0 and not refine_rules:
            body.append(copy.deepcopy(self.final_expr))
        elif self.orig.vocab is not None and self.orig.out > 1 and (all_combine_rules or refine_rules or rem_live > 0):
            rules: list[Any] = []
            seen_rk: set[str] = set()
            for r in all_combine_rules:
                refs: set[str] = set()
                shrdlu_opt._collect_free_refs(r, refs)
                if refs <= bound_now:
                    rk = shrdlu.format_expr(r, width=10_000)
                    if rk not in seen_rk:
                        seen_rk.add(rk)
                        rules.append(copy.deepcopy(r))
            if rem_live > 0 or not rules:
                hole_in = names[-8:] if names else ["in"]
                rules.append(["?", ["in", *hole_in], ["out", self.orig.out]])
            if refine_rules:
                body.append(["define", "draft", ["combine", *rules]])
                body.append(["combine", "draft", *refine_rules])
            else:
                body.append(["combine", *rules])
        else:
            hole_in = names[-8:] if names else (["in"] if self.orig.vocab is not None else ["x"])
            body.append(["?", ["in", *hole_in], ["out", self.orig.out]])

        prog = shrdlu.Program(
            arch=self.orig.arch,
            n=int(seq_len if seq_len is not None else self.orig.n),
            vocab=self.orig.vocab,
            out=self.orig.out,
            readout=self.orig.readout,
            causal=self.orig.causal,
            nope=(not self.orig.pos_embed),
            body=body,
            tokenizer=self.tokenizer,
        )
        if simplify:
            # Never prune committed circuits that are still feeding bridges into `remainder`,
            # while inlining single-use trivial `(in? in ...)` rules directly into `(combine ...)`!
            prog = shrdlu_opt.simplify_shrdlu(
                prog,
                prune_dead=(rem_live == 0),
                dedup_bindings=(rem_live == 0),
                inline_single_use_rules=True,
            )
        return prog

    def format_program(self, *, simplify: bool = True, sections: bool = True) -> str:
        prog = self.build_program(simplify=simplify)
        return shrdlu_opt.prettify_shrdlu(prog, glosses=self.glosses, sections=sections)

    def format_bridges_etaoin(self) -> str:
        """Human-readable `etaoin`-style s-expression manifest of active sidecar bridges."""
        lines = [f"(bridges (arch {self.orig.arch}) (d {self.orig.d}) (peeled {len(self.circuits)}) (rem-units {self.remainder_units})"]
        for c in self.circuits:
            u_str = " ".join(f'"{u}"' for u in c.units[:8])
            if len(c.units) > 8:
                u_str += f' "...+{len(c.units) - 8}"'
            sites = " ".join(f"(at L{b.layer} {b.sublayer} {b.feat_kind} {b.W.shape[0]}x{b.W.shape[1]})" for b in c.bridges)
            lines.append(
                f"  (bridge {c.name} (kind {c.kind}) (source {c.source}) (round {c.round_added}) "
                f"(dof {c.expr_dof}/{c.bank_dof}) {sites} (units {u_str}))"
            )
        return "\n".join(lines) + ")\n"

    def run_hybrid(
        self,
        x: torch.Tensor,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        logits_only: bool = True,
        return_hidden: bool = False,
        prepared_rem: interp.PreparedListing | None = None,
        ablate: dict[str, torch.Tensor] | None = None,
        extra_inject: dict[tuple[int, str], torch.Tensor] | None = None,
        extra_post_draft: list[tuple[list[int], SiteBridge]] | None = None,
        max_one_hot: int = 64,
        encode_token: Callable[[str], list[int]] | None = None,
        chunk_size: int | None = None,
        base_segments: list[tuple[int, int, interp.Run, int, int]] | None = None,
        max_resume_layer: int | None = None,
    ) -> interp.Run:
        """Execute `P_sym(x) + M_rem(x)` simultaneously in one forward pass via residual injection."""
        dev, dt = resolve_eval_device_dtype(device, dtype, fallback_device=x.device, work_size=x.numel() * self.orig.d)
        B = int(x.shape[0])
        T_seq = int(x.shape[1])
        do_chunk = chunk_size is not None and chunk_size > 0 and B > chunk_size
        keep_on_dev = (dev.type == "cuda") and (B * T_seq <= 8192)
        inj_dev = dev if (keep_on_dev or not (do_chunk or base_segments is not None)) else torch.device("cpu")
        inj_dt = dt if (keep_on_dev or not (do_chunk or base_segments is not None)) else torch.float32
        base_inject: dict[tuple[int, str], torch.Tensor] = {}

        # Separate post-draft `r-refine` circuits from pre-draft `base_inject` circuits!
        active_post_draft: list[tuple[list[int], SiteBridge]] = [
            (c.draft_trig, br)
            for c in self.circuits
            if _is_post_draft(c) and c.draft_trig
            for br in c.bridges
        ]
        if extra_post_draft:
            active_post_draft.extend(extra_post_draft)
        has_post_draft = bool(active_post_draft)
        W_U_post: torch.Tensor | None = None
        if has_post_draft:
            W_U_post = (
                prepared_rem.reads
                if prepared_rem is not None
                else torch.as_tensor(np.ascontiguousarray(self.remainder.reads), device=dev, dtype=dt)
            )
        need_hidden_inner = return_hidden or has_post_draft

        if self.circuits:
            n_cur = len(self.circuits)
            last_cid = id(self.circuits[-1])
            ver_cur = self._version
            mver_cur = self._merge_version
            cache_k = (
                id(x),
                tuple(x.shape),
                max_one_hot,
                str(inj_dev),
                str(inj_dt),
            )
            cached_ent = self._base_inject_cache.get(cache_k)
            can_hit = (
                cached_ent is not None
                and cached_ent[0]() is x
                and cached_ent[1] == ver_cur
                and cached_ent[3] == n_cur
                and cached_ent[4] == last_cid
            )
            can_inc = (
                cached_ent is not None
                and cached_ent[0]() is x
                and cached_ent[2] == mver_cur
                and 0 < cached_ent[3] < n_cur
                and id(self.circuits[cached_ent[3] - 1]) == cached_ent[4]
            )
            if can_hit:
                assert cached_ent is not None
                base_inject = cached_ent[6]
            elif can_inc:
                assert cached_ent is not None
                _, _, _, n_old, _, env_old, inj_old = cached_ent
                new_circs = [c for c in self.circuits[n_old:] if not _is_post_draft(c)]
                base_inject = dict(inj_old)
                env_new = env_old
                if new_circs:
                    inc_body: list[Any] = [[c.def_head, c.name, c.expr] for c in new_circs]
                    inc_body.append(0)
                    p_inc = shrdlu.Program(
                        arch=self.orig.arch, n=int(x.shape[1]), vocab=self.orig.vocab, out=self.orig.out,
                        readout=self.orig.readout, causal=self.orig.causal, nope=(not self.orig.pos_embed),
                        body=inc_body, tokenizer=self.tokenizer,
                    )
                    ev_inc = shrdlu.eval_program(
                        p_inc, x.detach().cpu(), encode_token=encode_token, vocab_size=self.orig.out,
                        initial_env=env_old, skip_check=True,
                    )
                    env_new = ev_inc.env
                    for c in new_circs:
                        sv = env_new.get(c.name)
                        if sv is None or not c.bridges:
                            continue
                        feats, _, _ = _stream_to_features(sv, self.orig, max_one_hot=max_one_hot, expr=c.expr)
                        feats_f32 = feats.astype(np.float32, copy=False)
                        for br in c.bridges:
                            if feats_f32.shape[-1] != br.W.shape[0]:
                                continue
                            delta_np = feats_f32 @ br.W.astype(np.float32, copy=False) + br.b.astype(np.float32, copy=False)
                            delta_t = torch.as_tensor(delta_np, device=inj_dev, dtype=inj_dt)
                            key = (br.layer, br.sublayer)
                            base_inject[key] = delta_t if key not in base_inject else (base_inject[key] + delta_t)
                try:
                    self._base_inject_cache[cache_k] = (
                        weakref.ref(x), ver_cur, mver_cur, n_cur, last_cid, env_new, base_inject,
                    )
                except TypeError:
                    pass
            else:
                pre_circs = [c for c in self.circuits if not _is_post_draft(c)]
                env_fresh: dict[str, Any] = {}
                if pre_circs:
                    prog = self.build_program(simplify=False, seq_len=int(x.shape[1]))
                    ev = _eval_bindings_env(prog, x.detach().cpu(), encode_token=encode_token)
                    env_fresh = ev.env
                    for c in pre_circs:
                        sv = env_fresh.get(c.name)
                        if sv is None or not c.bridges:
                            continue
                        feats, _, _ = _stream_to_features(sv, self.orig, max_one_hot=max_one_hot, expr=c.expr)
                        feats_f32 = feats.astype(np.float32, copy=False)
                        for br in c.bridges:
                            if feats_f32.shape[-1] != br.W.shape[0]:
                                continue
                            delta_np = feats_f32 @ br.W.astype(np.float32, copy=False) + br.b.astype(np.float32, copy=False)
                            delta_t = torch.as_tensor(delta_np, device=inj_dev, dtype=inj_dt)
                            key = (br.layer, br.sublayer)
                            base_inject[key] = delta_t if key not in base_inject else (base_inject[key] + delta_t)
                if len(self._base_inject_cache) >= 8:
                    self._base_inject_cache.pop(next(iter(self._base_inject_cache)))
                try:
                    self._base_inject_cache[cache_k] = (
                        weakref.ref(x), ver_cur, mver_cur, n_cur, last_cid, env_fresh, base_inject,
                    )
                except TypeError:
                    pass

        def _finalize_logits_only(raw_out: torch.Tensor) -> interp.Run:
            if not has_post_draft:
                return interp.Run(logits=raw_out)
            assert W_U_post is not None
            final_hid = _apply_post_draft_hidden(raw_out, active_post_draft, W_U_post)
            if return_hidden:
                return interp.Run(logits=final_hid)
            final_lg = _project_hidden_to_logits(
                final_hid, W_U_post, readout=self.remainder.readout,
                chunk_size=(chunk_size if chunk_size is not None and chunk_size > 0 else 32),
            )
            return interp.Run(logits=final_lg)

        # Fast rank-k single-site delta skip or exact start_site resume using cached `base_segments`!
        if logits_only and base_segments:
            prep = prepared_rem if prepared_rem is not None else interp.prepare_listing(self.remainder, device=dev, dtype=dt, logits_only=False)
            spec_d = dec_mod._try_single_site_delta_spec(self.remainder, ablate, extra_inject)
            cs_seg = int(chunk_size) if (chunk_size is not None and chunk_size > 0) else B
            order = interp._site_order(self.remainder.n_layers, self.remainder.mlp_dim)
            site_names = list(order)
            use_br = self.remainder.routing_block_size > 0
            max_site_idx = order.get(f"L{max_resume_layer} attn") if max_resume_layer is not None else None
            if spec_d is not None and max_site_idx is not None:
                spec_site_idx = order.get(f"L{spec_d[0]} {spec_d[1]}")
                if spec_site_idx is None or (spec_site_idx + 1) > max_site_idx:
                    spec_d = None
            st_site: str | None = None
            st_idx = 0
            if spec_d is None:
                min_idx: int | None = None
                if ablate:
                    for k_ab in ablate:
                        i_s = order.get(interp._site(str(k_ab)))
                        if i_s is not None and (min_idx is None or i_s < min_idx):
                            min_idx = i_s
                if extra_inject:
                    for (li, ki) in extra_inject:
                        s_i = f"L{li} mlp" if (ki == "mlp" and self.remainder.mlp_dim > 0) else f"L{li} attn"
                        i_s = order.get(s_i)
                        if i_s is not None and (min_idx is None or i_s < min_idx):
                            min_idx = i_s
                if max_site_idx is not None:
                    min_idx = max_site_idx if min_idx is None else min(min_idx, max_site_idx)
                if min_idx is not None and min_idx > 0:
                    st_site = site_names[min_idx]
                    st_idx = min_idx

            if need_hidden_inner:
                lg_dev = dev
            else:
                elem_bytes = 2 if dt in (torch.bfloat16, torch.float16) else 4
                est_bytes = B * T_seq * int(self.remainder.out) * elem_bytes
                lg_dev = dev if (dev.type != "cpu" and est_bytes <= 1_500_000_000) else torch.device("cpu")
            lg_parts_s: list[torch.Tensor] = []

            for x_s, x_e, seg_run, seg_b0, _seg_b1 in base_segments:
                for s in range(x_s, x_e, cs_seg):
                    e = min(x_e, s + cs_seg)
                    rb0 = seg_b0 + (s - x_s)
                    rb1 = seg_b0 + (e - x_s)
                    x_c = x[s:e].to(dev)
                    ab_c = _slice_tensor_map(ablate, s, e, B, dev, dt)
                    bi_c = _slice_tensor_map(base_inject or None, s, e, B, dev, dt)
                    ei_c = _slice_tensor_map(extra_inject, s, e, B, dev, dt)
                    lg_c: torch.Tensor | None = None
                    if spec_d is not None:
                        spec_c = dec_mod._try_single_site_delta_spec(self.remainder, ab_c, ei_c)
                        if spec_c is not None:
                            ei_t = ei_c.get((spec_c[0], spec_c[1])) if ei_c else None
                            lg_c = dec_mod._run_single_site_delta_chunk(
                                self.remainder, prep, x_c, seg_run, rb0, rb1, spec_c,
                                extra_inj_chunk=ei_t, base_inject_chunk=bi_c, dev=dev, dt=dt,
                                return_hidden=need_hidden_inner,
                            )
                    if lg_c is None:
                        inj_c: dict[tuple[int, str], torch.Tensor] = dict(bi_c) if bi_c else {}
                        if ei_c:
                            for k_e, v_e in ei_c.items():
                                inj_c[k_e] = v_e if k_e not in inj_c else (inj_c[k_e] + v_e)
                        if st_site is not None:
                            down_inj = dec_mod._filter_downstream_inject(self.remainder, inj_c or None, st_idx)
                            if use_br:
                                br_st = getattr(seg_run, "br_state", None)
                                if getattr(seg_run, "br_banks", None) is not None and br_st is not None and st_site in br_st:
                                    base_c = dec_mod._slice_br_run(seg_run, rb0, rb1, dev, dt, (st_site,))
                                    lg_c = interp.interpret(
                                        self.remainder, x_c, dtype=dt, device=dev, logits_only=True,
                                        return_hidden=need_hidden_inner, prepared=prep, ablate=ab_c,
                                        inject_resid=_expand_inject_for_br(down_inj, self.remainder, e - s, T_seq),
                                        base=base_c, start_site=st_site,
                                    ).logits
                            elif st_site in seg_run.resid:
                                lg_c = interp.interpret(
                                    self.remainder, x_c, dtype=dt, device=dev, logits_only=True,
                                    return_hidden=need_hidden_inner, prepared=prep, ablate=ab_c,
                                    inject_resid=down_inj, start_site=st_site,
                                    r_init=seg_run.resid[st_site][rb0:rb1].to(device=dev, dtype=dt),
                                ).logits
                        if lg_c is None:
                            lg_c = interp.interpret(
                                self.remainder, x_c, dtype=dt, device=dev, logits_only=True,
                                return_hidden=need_hidden_inner, prepared=prep, ablate=ab_c,
                                inject_resid=_expand_inject_for_br(inj_c or None, self.remainder, e - s, T_seq),
                            ).logits
                    lg_cd = lg_c.detach()
                    lg_parts_s.append(lg_cd if lg_cd.device == lg_dev else lg_cd.to(lg_dev))
            cat_out = lg_parts_s[0] if len(lg_parts_s) == 1 else torch.cat(lg_parts_s, dim=0)
            return _finalize_logits_only(cat_out)

        inject_resid: dict[tuple[int, str], torch.Tensor] = dict(base_inject)
        if extra_inject:
            for key, delta_t in extra_inject.items():
                dt_t = delta_t if (delta_t.device == inj_dev and delta_t.dtype == inj_dt) else delta_t.to(device=inj_dev, dtype=inj_dt)
                inject_resid[key] = dt_t if key not in inject_resid else (inject_resid[key] + dt_t)

        if do_chunk:
            assert chunk_size is not None
            if logits_only:
                lg_all = _interpret_logits_chunked(
                    self.remainder, x, chunk_size=chunk_size, device=dev, dtype=dt,
                    prepared=prepared_rem, ablate=ablate, inject_resid=inject_resid or None,
                    return_hidden=need_hidden_inner,
                )
                return _finalize_logits_only(lg_all)
            prep = prepared_rem if prepared_rem is not None else interp.prepare_listing(self.remainder, device=dev, dtype=dt, logits_only=False)
            elem_bytes = 2 if dt in (torch.bfloat16, torch.float16) else 4
            est_bytes = B * T_seq * int(self.remainder.out) * elem_bytes
            lg_dev = dev if (dev.type != "cpu" and est_bytes <= 1_500_000_000) else torch.device("cpu")
            lg_parts: list[torch.Tensor] = []
            sub_runs: list[interp.Run] = []
            for s in range(0, B, chunk_size):
                e = min(B, s + chunk_size)
                ab_c = _slice_tensor_map(ablate, s, e, B, dev, dt)
                inj_c = _expand_inject_for_br(
                    _slice_tensor_map(inject_resid or None, s, e, B, dev, dt), self.remainder, e - s, T_seq
                )
                r_c = interp.interpret(
                    self.remainder, x[s:e].to(dev), dtype=dt, device=dev, logits_only=False,
                    defer_units=False, prepared=prep, ablate=ab_c, inject_resid=inj_c,
                )
                lg_d = r_c.logits.detach()
                lg_parts.append(lg_d if lg_d.device == lg_dev else lg_d.to(lg_dev))
                sub_runs.append(r_c)
            br_dev = dev if dev.type == "cuda" else torch.device("cpu")
            if keep_on_dev:
                res_all = {k: torch.cat([r.resid[k].detach() for r in sub_runs], dim=0) for k in sub_runs[0].resid}
                layers_cat = [
                    {
                        kk: (
                            torch.cat([r.layers[l_i][kk].detach() for r in sub_runs], dim=0)
                            if isinstance(vv, torch.Tensor)
                            else vv
                        )
                        for kk, vv in sub_runs[0].layers[l_i].items()
                    }
                    for l_i in range(self.remainder.n_layers)
                ]
            else:
                res_all = {k: torch.cat([r.resid[k].detach().cpu() for r in sub_runs], dim=0) for k in sub_runs[0].resid}
                layers_cat = [
                    {
                        kk: (
                            torch.cat([r.layers[l_i][kk].detach().cpu() for r in sub_runs], dim=0)
                            if isinstance(vv, torch.Tensor)
                            else vv
                        )
                        for kk, vv in sub_runs[0].layers[l_i].items()
                    }
                    for l_i in range(self.remainder.n_layers)
                ]
            out_run = interp.Run(logits=torch.cat(lg_parts, dim=0), resid=res_all, layers=layers_cat)
            if self.remainder.routing_block_size > 0:
                if getattr(sub_runs[0], "br_banks", None) is not None:
                    out_run.br_banks = dec_mod._concat_br_objs([r.br_banks for r in sub_runs], target_dev=br_dev)
                if getattr(sub_runs[0], "br_state", None) is not None:
                    out_run.br_state = dec_mod._concat_br_objs([r.br_state for r in sub_runs], target_dev=br_dev)
            if has_post_draft and "output" in out_run.resid:
                assert W_U_post is not None
                r_o = out_run.resid["output"]
                if self.remainder.readout == "last" and r_o.shape[1] > 1:
                    r_o = r_o[:, -1:]
                draft_h = F.rms_norm(r_o.to(device=dev, dtype=dt), (self.remainder.d,), None, asm.EPS)
                final_h = _apply_post_draft_hidden(draft_h, active_post_draft, W_U_post)
                final_lg = _project_hidden_to_logits(
                    final_h, W_U_post, readout=self.remainder.readout, chunk_size=chunk_size,
                )
                out_run.logits = final_lg.to(out_run.logits.device)
            return out_run

        if logits_only:
            raw_r = interp.interpret(
                self.remainder,
                x.to(dev),
                dtype=dt,
                device=dev,
                logits_only=True,
                return_hidden=need_hidden_inner,
                defer_units=False,
                prepared=prepared_rem,
                ablate=ablate,
                inject_resid=_expand_inject_for_br(inject_resid or None, self.remainder, B, T_seq),
            )
            return _finalize_logits_only(raw_r.logits)

        full_r = interp.interpret(
            self.remainder,
            x.to(dev),
            dtype=dt,
            device=dev,
            logits_only=False,
            return_hidden=return_hidden,
            defer_units=False,
            prepared=prepared_rem,
            ablate=ablate,
            inject_resid=_expand_inject_for_br(inject_resid or None, self.remainder, B, T_seq),
        )
        if has_post_draft and "output" in full_r.resid:
            assert W_U_post is not None
            r_o = full_r.resid["output"]
            if self.remainder.readout == "last" and r_o.shape[1] > 1:
                r_o = r_o[:, -1:]
            draft_h = F.rms_norm(r_o.to(device=dev, dtype=dt), (self.remainder.d,), None, asm.EPS)
            final_h = _apply_post_draft_hidden(draft_h, active_post_draft, W_U_post)
            if return_hidden:
                full_r.logits = final_h
            else:
                final_lg = _project_hidden_to_logits(
                    final_h, W_U_post, readout=self.remainder.readout,
                    chunk_size=(chunk_size if chunk_size is not None and chunk_size > 0 else 32),
                )
                full_r.logits = final_lg.to(full_r.logits.device)
        return full_r

    def eval_cumulative_fidelity(
        self,
        x_val: torch.Tensor,
        *,
        orig_logits: torch.Tensor | None = None,
        orig_lse: torch.Tensor | None = None,
        orig_ent: torch.Tensor | None = None,
        orig_expw: torch.Tensor | None = None,
        hyb_logits: torch.Tensor | None = None,
        hyb_hidden: torch.Tensor | None = None,
        pos_mask: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        prepared_rem: interp.PreparedListing | None = None,
        encode_token: Callable[[str], list[int]] | None = None,
        chunk_size: int = 32,
    ) -> dict[str, Any]:
        """Measure simultaneous cumulative fidelity of `P_sym + M_rem` against the original model `orig`."""
        dev, dt = resolve_eval_device_dtype(device, dtype, fallback_device=x_val.device, work_size=x_val.numel() * self.orig.d)
        if orig_logits is None and (orig_ent is None or orig_expw is None):
            orig_logits = _interpret_logits_chunked(self.orig, x_val, chunk_size=chunk_size, device=dev, dtype=dt)
        use_hid = (
            self.orig.out >= 4096
            and hyb_logits is None
            and orig_ent is not None
            and orig_expw is not None
        )
        cum_r2: float | None = None
        if use_hid:
            assert orig_ent is not None and orig_expw is not None
            prep_e = prepared_rem if prepared_rem is not None else interp.prepare_listing(self.remainder, device=dev, dtype=dt, logits_only=True)
            if hyb_hidden is None:
                hyb_hidden = self.run_hybrid(
                    x_val, device=dev, dtype=dt, logits_only=True, return_hidden=True,
                    prepared_rem=prep_e, encode_token=encode_token, chunk_size=chunk_size,
                ).logits
            mkl, tkl = _kl_tail_hidden(orig_ent, orig_expw, hyb_hidden, prep_e.reads, pos_mask)
        else:
            assert orig_logits is not None
            if hyb_logits is None:
                hyb_logits = self.run_hybrid(
                    x_val, device=dev, dtype=dt, logits_only=True, prepared_rem=prepared_rem,
                    encode_token=encode_token, chunk_size=chunk_size,
                ).logits
            if self.orig.out == 1:
                cum_r2 = _scalar_r2(orig_logits, hyb_logits, pos_mask)
                mkl = max(0.0, 1.0 - cum_r2)
                tkl = mkl
            else:
                mkl, tkl = _kl_tail(orig_logits, hyb_logits, pos_mask, base_lse=orig_lse)
        prog = self.build_program(simplify=True)
        out: dict[str, Any] = {
            "round": self.round_idx,
            "n_circuits": len(self.circuits),
            "simplified_removed_units": self.simplified_removed_units,
            "live_after_simplify_units": self.live_after_simplify_units,
            "peeled_units": len(self.peeled_units),
            "remainder_units": self.remainder_units,
            "total_units": self._total_orig_units,
            "peeled_fraction": self.peeled_fraction,
            "peeled_of_orig": self.peeled_of_orig,
            "explained_fraction": self.explained_fraction,
            "hole_fraction": self.hole_fraction,
            "cum_kl": round(mkl, 5),
            "cum_tail_kl": round(tkl, 5),
            "program_dof": shrdlu.program_dof(prog),
        }
        if cum_r2 is not None:
            out["cum_r2"] = round(cum_r2, 4)
        return out

    def save(
        self,
        dir_path: str | Path,
        *,
        write_etaoin: bool | None = None,
        split_modules: bool = False,
    ) -> Path:
        """Persist checkpoint to `dir_path/` (`program.shrdlu`, `remainder.etaoin`/`.npz`, `bridges.*`, `checkpoint.json`)."""
        out_dir = Path(dir_path)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Pure standalone `.shrdlu`
        shrdlu_text = self.format_program(simplify=True, sections=True)
        (out_dir / "program.shrdlu").write_text(shrdlu_text)

        if split_modules and self.circuits:
            mod_dir = out_dir / "modules"
            mod_dir.mkdir(exist_ok=True)
            rep_lines = [
                shrdlu.format_expr([c.def_head, c.name, c.expr])
                + (f"  ; {c.gloss}" if c.gloss else "")
                for c in self.circuits if not _is_post_draft(c) and c.def_head == "define-rep"
            ]
            circ_lines = [
                shrdlu.format_expr([c.def_head, c.name, c.expr])
                + (f"  ; {c.gloss}" if c.gloss else "")
                for c in self.circuits if not _is_post_draft(c) and c.def_head != "define-rep"
            ]
            if rep_lines:
                (mod_dir / "representations.shrdlu").write_text(";; Extracted representations\n" + "\n".join(rep_lines) + "\n")
            if circ_lines:
                (mod_dir / "circuits.shrdlu").write_text(";; Extracted circuits\n" + "\n".join(circ_lines) + "\n")

        # 2. Shrinking remainder listing (`.etaoin` text when compact + lossless `.npz`)
        _save_listing_npz(self.remainder, out_dir / "remainder.npz")
        rem_nnz = simp_mod.listing_stats(self.remainder)["nnz"]
        should_write_txt = (rem_nnz <= 250_000) if write_etaoin is None else bool(write_etaoin)
        if should_write_txt:
            (out_dir / "remainder.etaoin").write_text(asm.format_listing(self.remainder))

        # 3. Sidecar bridges (human-readable `bridges.etaoin` + exact float32 `bridges.npz`)
        (out_dir / "bridges.etaoin").write_text(self.format_bridges_etaoin())
        bridge_arrays: dict[str, np.ndarray] = {}
        circuit_meta: list[dict[str, Any]] = []
        for ci, c in enumerate(self.circuits):
            br_meta: list[dict[str, Any]] = []
            for bi, br in enumerate(c.bridges):
                wk = f"c{ci}_b{bi}_W"
                bk = f"c{ci}_b{bi}_b"
                bridge_arrays[wk] = br.W.astype(np.float32)
                bridge_arrays[bk] = br.b.astype(np.float32)
                br_meta.append({
                    "layer": br.layer, "sublayer": br.sublayer,
                    "feat_kind": br.feat_kind, "domain": br.domain,
                    "W_key": wk, "b_key": bk,
                })
            circuit_meta.append({
                "name": c.name, "kind": c.kind, "expr": c.expr, "def_head": c.def_head,
                "units": c.units, "bridges": br_meta,
                "bank_dof": c.bank_dof, "expr_dof": c.expr_dof,
                "round_added": c.round_added, "source": c.source,
                "local_kl": c.local_kl, "ctrl_kl": c.ctrl_kl,
                "subspace_r2": c.subspace_r2, "gloss": c.gloss,
                "combine_rules": c.combine_rules,
                "draft_trig": [int(t) for t in c.draft_trig],
            })
        if bridge_arrays:
            np.savez(out_dir / "bridges.npz", **bridge_arrays)

        manifest = {
            "version": 1,
            "round_idx": self.round_idx,
            "total_orig_units": self._total_orig_units,
            "simplified_removed_units": self.simplified_removed_units,
            "simplified_first_done": self.simplified_first_done,
            "tokenizer": self.tokenizer,
            "circuits": circuit_meta,
            "combine_rules": self.combine_rules,
            "final_expr": self.final_expr,
            "glosses": self.glosses,
            "history": self.history,
            "rep_graph_summary": self.rep_graph.get("summary", {}),
            "has_remainder_etaoin": should_write_txt,
        }
        (out_dir / "checkpoint.json").write_text(json.dumps(manifest, indent=2))
        return out_dir

    @classmethod
    def load(cls, dir_path: str | Path, *, orig: asm.Listing | None = None) -> DecompileCheckpoint:
        """Reload a persisted `DecompileCheckpoint` from disk.

        Pass `orig` to measure subsequent sessions' cumulative fidelity against the original
        unpeeled model; when omitted, `orig` defaults to an independent snapshot of `remainder`.
        """
        in_dir = Path(dir_path)
        manifest = json.loads((in_dir / "checkpoint.json").read_text())
        rem = _load_listing_npz(in_dir / "remainder.npz")
        orig_lst = copy.deepcopy(rem) if orig is None else orig

        bridge_z = np.load(in_dir / "bridges.npz", allow_pickle=False) if (in_dir / "bridges.npz").exists() else None
        circuits: list[PeeledCircuit] = []
        try:
            for cm in manifest["circuits"]:
                brs: list[SiteBridge] = []
                for bm in cm["bridges"]:
                    if bridge_z is not None and bm["W_key"] in bridge_z:
                        brs.append(
                            SiteBridge(
                                layer=int(bm["layer"]), sublayer=str(bm["sublayer"]),
                                feat_kind=str(bm["feat_kind"]), domain=bm["domain"],
                                W=bridge_z[bm["W_key"]].copy(), b=bridge_z[bm["b_key"]].copy(),
                            )
                        )
                circuits.append(
                    PeeledCircuit(
                        name=str(cm["name"]), kind=str(cm["kind"]), expr=cm["expr"],
                        def_head=str(cm["def_head"]), units=list(cm["units"]),
                        bridges=brs, bank_dof=int(cm["bank_dof"]), expr_dof=int(cm["expr_dof"]),
                        round_added=int(cm["round_added"]), source=str(cm["source"]),
                        local_kl=float(cm.get("local_kl", 0.0)), ctrl_kl=float(cm.get("ctrl_kl", 0.0)),
                        subspace_r2=float(cm.get("subspace_r2", 1.0)), gloss=str(cm.get("gloss", "")),
                        combine_rules=list(cm.get("combine_rules", [])),
                        draft_trig=[int(t) for t in cm.get("draft_trig", [])],
                    )
                )
        finally:
            if bridge_z is not None:
                bridge_z.close()

        ckpt = cls(
            orig=orig_lst,
            remainder=rem,
            circuits=circuits,
            combine_rules=manifest.get("combine_rules", []),
            final_expr=manifest.get("final_expr"),
            glosses=manifest.get("glosses", {}),
            history=manifest.get("history", []),
            round_idx=int(manifest.get("round_idx", 0)),
            tokenizer=manifest.get("tokenizer"),
            simplified_removed_units=int(manifest.get("simplified_removed_units", 0)),
            simplified_first_done=bool(manifest.get("simplified_first_done", False)),
        )
        ckpt._total_orig_units = int(manifest.get("total_orig_units", max(1, _count_ov_mlp_units(orig_lst))))
        return ckpt


# --- Residual RelP Hotspot Discovery -------------------------------------------------------------

def _bank_act_and_W_from_run(
    lst: asm.Listing,
    run: interp.Run,
    units: list[str],
    layer: int,
    sublayer: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract `(act_k [B, Tq, k], W_k [k, d])` float64 factors for `units` at `(layer, sublayer)`."""
    ly = lst.layers[layer]
    d = lst.d
    if sublayer == "attn":
        ov_t = run.layers[layer]["ov"]
        D = ly.head_dim
        cols: list[int] = []
        W_rows: list[np.ndarray] = []
        for u in units:
            parts = str(u).rstrip("+-").split()
            if len(parts) == 3 and parts[1] == "OV" and "." in parts[2]:
                h, c = (int(z) for z in parts[2].split(".", 1))
                cols.append(h * D + c)
                W_rows.append(ly.ov[h, c, 2].astype(np.float64))
        if not cols:
            return np.zeros((int(ov_t.shape[0]), int(ov_t.shape[1]), 0), dtype=np.float64), np.zeros((0, d), dtype=np.float64)
        act_k = ov_t[:, :, cols].detach().float().cpu().numpy().astype(np.float64)
        return act_k, np.stack(W_rows, axis=0)
    mlp_t = run.layers[layer]["mlp"]
    m_cols: list[int] = []
    W_m: list[np.ndarray] = []
    for u in units:
        parts = str(u).rstrip("+-").split()
        if len(parts) == 3 and parts[1] == "MLP":
            m = int(parts[2])
            m_cols.append(m)
            W_m.append(ly.mlp[m, 2].astype(np.float64))
    if not m_cols:
        return np.zeros((int(mlp_t.shape[0]), int(mlp_t.shape[1]), 0), dtype=np.float64), np.zeros((0, d), dtype=np.float64)
    act_k = mlp_t[:, :, m_cols].detach().float().cpu().numpy().astype(np.float64)
    return act_k, np.stack(W_m, axis=0)


def _bank_delta_from_run_tensor(
    lst: asm.Listing,
    run: interp.Run,
    units: list[str],
    layer: int,
    sublayer: str,
    *,
    prep: interp.PreparedListing | None = None,
) -> torch.Tensor:
    """Compute exact residual write `Δ_B [B, Tq, d]` as a float32 tensor on `run.layers[layer]`'s device."""
    ly = lst.layers[layer]
    d = lst.d
    act_t = run.layers[layer]["ov"] if sublayer == "attn" else run.layers[layer]["mlp"]
    dev_a = act_t.device
    cols: list[int] = []
    W_rows: list[np.ndarray] = []
    W_full: torch.Tensor | None = None
    if prep is not None:
        W_full = prep.layers[layer].Wo if sublayer == "attn" else prep.layers[layer].W_mlp_d
    use_prep_W = W_full is not None and W_full.device == dev_a
    if sublayer == "attn":
        D = ly.head_dim
        for u in units:
            parts = str(u).rstrip("+-").split()
            if len(parts) == 3 and parts[1] == "OV" and "." in parts[2]:
                h, c = (int(z) for z in parts[2].split(".", 1))
                cols.append(h * D + c)
                if not use_prep_W:
                    W_rows.append(ly.ov[h, c, 2].astype(np.float32))
    else:
        for u in units:
            parts = str(u).rstrip("+-").split()
            if len(parts) == 3 and parts[1] == "MLP":
                m = int(parts[2])
                cols.append(m)
                if not use_prep_W:
                    W_rows.append(ly.mlp[m, 2].astype(np.float32))
    if not cols:
        return torch.zeros((int(act_t.shape[0]), int(act_t.shape[1]), d), device=dev_a, dtype=torch.float32)
    cols_t = torch.as_tensor(cols, device=dev_a, dtype=torch.long)
    act_k_t = act_t.index_select(-1, cols_t).detach().float()
    if use_prep_W:
        assert W_full is not None
        W_k_t = W_full.index_select(0, cols_t).float()
    else:
        W_k_t = torch.as_tensor(np.ascontiguousarray(np.stack(W_rows, axis=0), dtype=np.float32), device=dev_a)
    return act_k_t @ W_k_t


def _bank_delta_from_run(
    lst: asm.Listing,
    run: interp.Run,
    units: list[str],
    layer: int,
    sublayer: str,
    *,
    prep: interp.PreparedListing | None = None,
) -> np.ndarray:
    """Compute exact residual write `Δ_B [B, Tq, d]` contributed by `units` at `(layer, sublayer)`."""
    act_t = run.layers[layer]["ov"] if sublayer == "attn" else run.layers[layer]["mlp"]
    if act_t.device.type != "cpu":
        return _bank_delta_from_run_tensor(lst, run, units, layer, sublayer, prep=prep).cpu().numpy().astype(np.float64)
    act_k, W_k = _bank_act_and_W_from_run(lst, run, units, layer, sublayer)
    if W_k.shape[0] == 0:
        return np.zeros((act_k.shape[0], act_k.shape[1], lst.d), dtype=np.float64)
    return act_k @ W_k


def _units_dof(lst: asm.Listing, units: list[str], eps: float = 1e-4) -> int:
    tot = 0
    for uid in units:
        parts = str(uid).rstrip("+-").split()
        if len(parts) != 3 or not parts[0].startswith("L"):
            continue
        l = int(parts[0][1:])
        ly = lst.layers[l]
        if parts[1] == "OV" and "." in parts[2]:
            h, c = (int(z) for z in parts[2].split(".", 1))
            tot += int(np.count_nonzero(np.abs(ly.ov[h, c]) > eps))
        elif parts[1] == "MLP":
            m = int(parts[2])
            tot += int(np.count_nonzero(np.abs(ly.mlp[m]) > eps))
    return max(1, tot)


def find_hotspots(
    ckpt: DecompileCheckpoint,
    x_tr: torch.Tensor,
    *,
    cfg: PeelConfig | None = None,
    hyb_run_tr: interp.Run | None = None,
    pos_mask: torch.Tensor | None = None,
    layer_range: tuple[int, int] | None = None,
    relp_scores: dict[str, np.ndarray] | None = None,
    ug_edges: list[dict[str, Any]] | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[list[Hotspot], list[dict[str, Any]]]:
    """Run signed RelP on `ckpt.remainder` (peeled units zeroed!) and isolate top unexplained hotspots."""
    pcfg = _resolve_peel_cfg(cfg, ckpt.orig)
    dev, dt = resolve_eval_device_dtype(device or pcfg.device, dtype or pcfg.dtype, fallback_device=x_tr.device, work_size=x_tr.numel() * ckpt.orig.d)
    relp_b = min(int(x_tr.shape[0]), max(1, int(pcfg.chunk_size)))
    x_relp = x_tr[:relp_b].to(dev)
    pm_relp = None if pos_mask is None else pos_mask[:relp_b].to(dev)

    if ckpt.remainder_units == 0:
        return [], []

    if relp_scores is not None and ug_edges is not None:
        scores = relp_scores
        edges = ug_edges
    else:
        unit_budget = {
            "ov": pcfg.top_k_ov_units,
            "mlp": pcfg.top_k_mlp_units,
            "q": 48,
            "k": 48,
            "alpha": 16,
            "beta": 16,
        }
        ug, scores = unit_graph.trace_listing(
            ckpt.remainder,
            x_relp,
            scalar=(ckpt.orig.out == 1),
            min_edge=pcfg.min_relp_edge,
            unit_budget=unit_budget,
            pos_mask=pm_relp,
            dtype=dt,
            device=dev,
            return_scores=True,
            signed=True,
        )
        edges = ug["edges"]

    # Map every already-peeled unit to its committed circuit name (plus input sources)
    unit_to_parent: dict[str, str] = {"token": "in", "x": "x", "pos": "pos"}
    for c in ckpt.circuits:
        for u in c.units:
            unit_to_parent[str(u).rstrip("+-")] = c.name

    in_by_tgt: dict[str, list[dict[str, Any]]] = {}
    for e in edges:
        in_by_tgt.setdefault(str(e["target"]), []).append(e)

    lo_l = 0 if layer_range is None else max(0, int(layer_range[0]))
    hi_l = ckpt.remainder.n_layers if layer_range is None else min(ckpt.remainder.n_layers, int(layer_range[1]))

    # Collect top-256 unexplained active OV and MLP units per (layer, sublayer) with positive RelP!
    peeled = ckpt.peeled_units
    default_p = ("in",) if ckpt.orig.vocab is not None else ("x",)
    raw_units: list[tuple[float, int, str, str, tuple[str, ...]]] = []
    _top_cap = 256
    for l in range(lo_l, hi_l):
        ly = ckpt.remainder.layers[l]
        ov_alive = ly.ov[:, :, 2].any(axis=-1)
        ov_sc = scores["ov"][l, : ly.heads, : ly.head_dim]
        ov_coords = np.argwhere(ov_alive & (ov_sc > 0))
        if ov_coords.shape[0] > _top_cap:
            ov_vals = ov_sc[ov_coords[:, 0], ov_coords[:, 1]]
            top_i = np.argpartition(-ov_vals, _top_cap - 1)[:_top_cap]
            ov_coords = ov_coords[top_i]
        for h, c in ov_coords.tolist():
            unm = f"L{l} OV {h}.{c}"
            if unm in peeled:
                continue
            sc = float(ov_sc[h, c])
            p_scores: dict[str, float] = {}
            for e in in_by_tgt.get(unm, ()):
                pn = unit_to_parent.get(str(e["source"]).rstrip("+-"))
                if pn:
                    p_scores[pn] = p_scores.get(pn, 0.0) + float(e["share"])
            top_p = tuple(k for k, _ in sorted(p_scores.items(), key=lambda kv: -kv[1])[:3]) or default_p
            raw_units.append((sc, l, "attn", unm, top_p))
        if ly.mlp.shape[0] > 0:
            mlp_alive = ly.mlp[:, 2].any(axis=-1)
            mlp_sc = scores["mlp"][l, : ly.mlp.shape[0]]
            mlp_idxs = np.flatnonzero(mlp_alive & (mlp_sc > 0))
            if mlp_idxs.size > _top_cap:
                m_vals = mlp_sc[mlp_idxs]
                top_m = np.argpartition(-m_vals, _top_cap - 1)[:_top_cap]
                mlp_idxs = mlp_idxs[top_m]
            for m in mlp_idxs.tolist():
                unm = f"L{l} MLP {m}"
                if unm in peeled:
                    continue
                sc = float(mlp_sc[m])
                p_scores = {}
                for e in in_by_tgt.get(unm, ()):
                    pn = unit_to_parent.get(str(e["source"]).rstrip("+-"))
                    if pn:
                        p_scores[pn] = p_scores.get(pn, 0.0) + float(e["share"])
                top_p = tuple(k for k, _ in sorted(p_scores.items(), key=lambda kv: -kv[1])[:3]) or default_p
                raw_units.append((sc, l, "mlp", unm, top_p))

    # Group by `(layer, sublayer, parent_tuple)` then sub-cluster by co-firing activation cosine
    # (`>= 0.55`) so distinct monosemantic LM units sharing `tok` don't get mashed into one hotspot!
    grouped: dict[tuple[int, str, tuple[str, ...]], list[tuple[float, str]]] = {}
    for sc, l, sub, unm, top_p in raw_units:
        grouped.setdefault((l, sub, top_p), []).append((sc, unm))

    B_tr_n = int(x_tr.shape[0])
    # Cache per-layer flattened activations `[N, U]` in float32 once so co-firing avoids fp64 copies!
    layer_act_cache: dict[tuple[int, str], np.ndarray] = {}

    def _get_layer_act_tensor(l: int, sub: str) -> torch.Tensor | None:
        if hyb_run_tr is None or l >= len(hyb_run_tr.layers):
            return None
        t_key = "ov" if sub == "attn" else "mlp"
        if t_key not in hyb_run_tr.layers[l]:
            return None
        t_mat = hyb_run_tr.layers[l][t_key][:B_tr_n].detach()
        return t_mat.reshape(-1, t_mat.shape[-1])

    def _get_layer_act(l: int, sub: str) -> np.ndarray | None:
        key_a = (l, sub)
        arr = layer_act_cache.get(key_a)
        if arr is not None:
            return arr
        t_mat = _get_layer_act_tensor(l, sub)
        if t_mat is None:
            return None
        arr = t_mat.float().cpu().numpy()
        layer_act_cache[key_a] = arr
        return arr

    def _unit_col(l: int, sub: str, unm: str) -> int | None:
        parts = unm.split()
        if sub == "attn" and parts[1] == "OV" and "." in parts[2]:
            h, c = (int(z) for z in parts[2].split(".", 1))
            return h * ckpt.remainder.layers[l].head_dim + c
        if sub == "mlp" and parts[1] == "MLP":
            return int(parts[2])
        return None

    def _unit_act_flat(l: int, sub: str, unm: str) -> np.ndarray | None:
        mat = _get_layer_act(l, sub)
        if mat is None:
            return None
        col = _unit_col(l, sub, unm)
        if col is None or col >= mat.shape[1]:
            return None
        return mat[:, col]

    hotspots: list[Hotspot] = []
    for (l, sub, top_p), items in grouped.items():
        items.sort(key=lambda z: -z[0])
        pool = items[: max(pcfg.max_hotspot_units, 16)]
        # Co-firing sub-clustering when `hyb_run_tr` is available
        sub_clusters: list[list[tuple[float, str]]] = []
        if hyb_run_tr is not None and len(pool) > 1:
            vecs: list[np.ndarray | None] = [_unit_act_flat(l, sub, u) for _, u in pool]
            used_p: set[int] = set()
            for i in range(len(pool)):
                if i in used_p:
                    continue
                grp_i = [pool[i]]
                used_p.add(i)
                vi = vecs[i]
                ni = float(np.linalg.norm(vi)) + 1e-12 if vi is not None else 1.0
                for j in range(i + 1, len(pool)):
                    if j in used_p or len(grp_i) >= pcfg.max_hotspot_units:
                        continue
                    vj = vecs[j]
                    if vi is not None and vj is not None:
                        corr = abs(float(np.dot(vi, vj) / (ni * (float(np.linalg.norm(vj)) + 1e-12))))
                        if corr >= 0.55:
                            grp_i.append(pool[j])
                            used_p.add(j)
                sub_clusters.append(grp_i)
        else:
            sub_clusters.append(pool[: pcfg.max_hotspot_units])

        for chosen in sub_clusters:
            u_list = [u for _, u in chosen]
            max_sc = chosen[0][0]
            cluster_sc = max_sc * math.sqrt(len(chosen))
            q_ps: list[str] = []
            k_ps: list[str] = []
            if sub == "attn" and ckpt.remainder.layers[l].mixer == "btga":
                q_set: set[str] = set()
                k_set: set[str] = set()
                for u in u_list:
                    for e in in_by_tgt.get(u, ()):
                        if e.get("side") == "route":
                            q_u = str(e["source"])
                            for eq in in_by_tgt.get(q_u, ()):
                                if eq.get("side") == "q":
                                    pn = unit_to_parent.get(str(eq["source"]).rstrip("+-"))
                                    if pn:
                                        q_set.add(pn)
                                elif eq.get("side") == "B":
                                    k_u = str(eq["source"])
                                    for ek in in_by_tgt.get(k_u, ()):
                                        if ek.get("side") == "k":
                                            pn = unit_to_parent.get(str(ek["source"]).rstrip("+-"))
                                            if pn:
                                                k_set.add(pn)
                q_ps = sorted(q_set)[:2]
                k_ps = sorted(k_set)[:2]

            hotspots.append(
                Hotspot(
                    layer=l,
                    sublayer=sub,
                    units=u_list,
                    relp_score=cluster_sc,
                    parents=list(top_p),
                    q_parents=q_ps,
                    k_parents=k_ps,
                    bank_dof=_units_dof(ckpt.remainder, u_list),
                    note=f"L{l} {sub} ({len(u_list)} units, parents={','.join(top_p)})",
                )
            )
            if len(u_list) >= 2:
                u0 = u_list[0]
                hotspots.append(
                    Hotspot(
                        layer=l,
                        sublayer=sub,
                        units=[u0],
                        relp_score=max_sc * 1.05,
                        parents=list(top_p),
                        q_parents=q_ps,
                        k_parents=k_ps,
                        bank_dof=_units_dof(ckpt.remainder, [u0]),
                        note=f"L{l} {sub} (1 unit {u0}, parents={','.join(top_p)})",
                    )
                )

    # Vectorized on-device float32 per-layer excess kurtosis for high-sharpness monosemantic units!
    sharp_hotspots: list[Hotspot] = []
    if hyb_run_tr is not None and raw_units:
        seen_single = {tuple(h.units) for h in hotspots if len(h.units) == 1}
        layer_kurt_cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
        for sc, l, sub, unm, top_p in raw_units:
            if (unm,) in seen_single:
                continue
            key_k = (l, sub)
            kv_pair = layer_kurt_cache.get(key_k)
            if kv_pair is None:
                t_mat = _get_layer_act_tensor(l, sub)
                if t_mat is None or int(t_mat.shape[0]) < 16:
                    layer_kurt_cache[key_k] = (np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32))
                    continue
                mf = t_mat.float()
                mc = mf - mf.mean(dim=0, keepdim=True)
                v2_t = mc.square().mean(dim=0)
                k_t = torch.where(
                    v2_t >= 1e-10,
                    mc.square().square().mean(dim=0) / v2_t.square().clamp_min(1e-24) - 3.0,
                    torch.full_like(v2_t, -1e9),
                )
                kv_pair = (k_t.cpu().numpy(), v2_t.cpu().numpy())
                layer_kurt_cache[key_k] = kv_pair
            kurt_arr, v2_arr = kv_pair
            col = _unit_col(l, sub, unm)
            if col is None or col >= kurt_arr.size or v2_arr[col] < 1e-10:
                continue
            kurt = float(kurt_arr[col])
            if kurt < 8.0:
                continue
            sharp_sc = sc * math.log1p(kurt)
            sharp_hotspots.append(
                Hotspot(
                    layer=l,
                    sublayer=sub,
                    units=[unm],
                    relp_score=sharp_sc,
                    parents=list(top_p),
                    q_parents=[],
                    k_parents=[],
                    bank_dof=_units_dof(ckpt.remainder, [unm]),
                    note=f"L{l} {sub} sharp({unm}, kurt={kurt:.0f}, parents={','.join(top_p)})",
                )
            )
            seen_single.add((unm,))
        sharp_hotspots.sort(key=lambda h: -h.relp_score)

    hotspots.sort(key=lambda h: -h.relp_score)
    if sharp_hotspots:
        n_sharp = min(len(sharp_hotspots), max(1, pcfg.max_hotspots // 2))
        n_relp = pcfg.max_hotspots - n_sharp
        out_hs: list[Hotspot] = []
        seen_u: set[tuple[str, ...]] = set()
        for h in sharp_hotspots[:n_sharp] + hotspots:
            ku = tuple(h.units)
            if ku in seen_u:
                continue
            seen_u.add(ku)
            out_hs.append(h)
            if len(out_hs) >= pcfg.max_hotspots:
                break
        return out_hs, edges
    return hotspots[: pcfg.max_hotspots], edges


# --- Tier-2 Bounded, Circuit-Aware Search (Anchored to RelP Parents & Subspace U_B!) -------------

def _enumerate_bounded_candidates(
    ckpt: DecompileCheckpoint,
    hotspot: Hotspot,
    env: dict[str, Any],
    x_tr_np: np.ndarray,
    delta_tr: np.ndarray,
    *,
    hyb_run: interp.Run | None = None,
    act_tr_k: np.ndarray | None = None,
    W_k: np.ndarray | None = None,
    max_discrete_table: int = 64,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
) -> list[tuple[Any, str]]:
    """Enumerate a tiny, non-combinatorial depth-1/2 `shrdlu` grammar over `hotspot`'s 1–3 RelP parents."""
    use_str = bool(ckpt.tokenizer and decode_token is not None)
    _tlit = lambda tid: dec_mod._tok_lit(tid, use_str=use_str, decode_token=decode_token, encode_token=encode_token)
    parents = [p for p in hotspot.parents if p in env]
    if not parents:
        base_inp = "in" if ckpt.orig.vocab is not None else "x"
        if base_inp in env:
            parents = [base_inp]
    if not parents:
        return []

    cands: list[tuple[Any, str]] = []
    seen_keys: set[str] = set()

    def _add(ex: Any, def_head: str = "define") -> None:
        k = shrdlu.format_expr(ex, width=10_000)
        if k not in seen_keys:
            seen_keys.add(k)
            cands.append((ex, def_head))

    # Dominant 1D activity profile of `delta_tr = A_tr @ W_k` via rank-k `[k, k]` Gram eigendecomp
    # (0 ms for k=1, ~0.05 ms for k<=12 vs 7.4 ms for full 384x384 eigh — 100% mathematically exact!)
    B_tr, Tq, d = delta_tr.shape
    if act_tr_k is not None and W_k is not None and 1 <= W_k.shape[0] <= d:
        k_u = int(W_k.shape[0])
        A_flat = act_tr_k.reshape(-1, k_u).astype(np.float64)
        A_c = A_flat - A_flat.mean(axis=0, keepdims=True)
        if k_u == 1:
            w_norm = float(np.linalg.norm(W_k[0]))
            pc1 = (A_c[:, 0] * w_norm).reshape(B_tr, Tq)
        else:
            G_w = W_k @ W_k.T
            lam_w, Q_w = np.linalg.eigh(0.5 * (G_w + G_w.T))
            lam_w = np.maximum(lam_w, 0.0)
            R_w = np.sqrt(lam_w)[:, None] * Q_w.T  # [k, k], R_w.T @ R_w == W_k @ W_k.T
            G_a = A_c.T @ A_c
            M_k = R_w @ G_a @ R_w.T
            _, z_vecs = np.linalg.eigh(0.5 * (M_k + M_k.T))
            pc1 = (A_c @ (R_w.T @ z_vecs[:, -1])).reshape(B_tr, Tq)
    else:
        flat_d = delta_tr.reshape(-1, d).astype(np.float64)
        flat_c = flat_d - flat_d.mean(axis=0, keepdims=True)
        _, eigvecs = np.linalg.eigh(flat_c.T @ flat_c)
        pc1 = (flat_c @ eigvecs[:, -1]).reshape(B_tr, Tq)

    ly = ckpt.orig.layers[hotspot.layer]
    is_bgdn_attn = hotspot.sublayer == "attn" and ly.mixer == "bgdn"
    is_btga_attn = hotspot.sublayer == "attn" and ly.mixer == "btga"
    is_large_vocab = ckpt.orig.vocab is not None and ckpt.orig.vocab > max_discrete_table

    # Read actual median bGDN decay `alpha` for this hotspot's head when available (mechanistic prior!)
    bgdn_decays: list[float | int] = [0.7, 0.9, 1]
    if is_bgdn_attn and hyb_run is not None and "alpha" in hyb_run.layers[hotspot.layer]:
        heads_h = sorted({
            int(u.split()[2].split(".")[0])
            for u in hotspot.units
            if len(u.split()) == 3 and u.split()[1] == "OV" and "." in u.split()[2]
        })
        if heads_h:
            a_vals = hyb_run.layers[hotspot.layer]["alpha"][:B_tr, :, heads_h].detach().float().cpu().numpy()
            a_med = float(np.median(a_vals))
            if 0.15 <= a_med <= 0.999:
                dec_m = 1 if a_med >= 0.985 else round(a_med, 3)
                if dec_m not in bgdn_decays:
                    bgdn_decays.insert(0, dec_m)

    found_tok_preds: list[Any] = []

    # 1. Unary & 1D threshold/predicate forms over each RelP parent
    for p in parents[:3]:
        sv = env[p]
        if not isinstance(sv, shrdlu.StreamVal) or sv.data.ndim != 2:
            continue
        is_large_enum = sv.kind == "enum" and sv.domain is not None and sv.domain > max_discrete_table
        # Never emit bare large-vocab `tok` (would require dense embed(d) bridge -> overfitting!)
        if not is_large_enum:
            _add(p, "define-rep" if sv.kind == "bool" else "define")
        if sv.kind == "bool":
            _add(["not", p], "define-rep")
        if is_bgdn_attn:
            if not is_large_enum:
                for lag in (1, 2):
                    if lag < int(x_tr_np.shape[1]):
                        _add(["shift", lag, p], "define")
            if sv.kind in ("bool", "real"):
                for dec_v in bgdn_decays[:3]:
                    if dec_v == 1:
                        _add(["prefix-sum", p], "define")
                    else:
                        _add(["accum~", dec_v, p], "define-rep")
        if sv.kind in ("enum", "pos") and Tq == x_tr_np.shape[1]:
            p_np = sv.data[:B_tr].detach().cpu().numpy()
            if sv.domain is not None and sv.domain <= 32:
                # Top-firing discrete classes strictly from train pc1!
                top_pos = dec_mod._top_firing_tokens(pc1, p_np.astype(np.int64), max_tokens=4)
                top_neg = dec_mod._top_firing_tokens(-pc1, p_np.astype(np.int64), max_tokens=4)
                for ts in (top_pos, top_neg):
                    if ts:
                        _add(["=", p, ts[0]], "define-rep")
                        if len(ts) >= 2:
                            _add(["in?", p, ts[:4]], "define-rep")
                if sv.domain <= 16:
                    for cut in (1, 2, sv.domain // 2):
                        if 0 < cut < sv.domain:
                            _add(["<", p, cut], "define-rep")
            elif p == "in":
                top_pos = dec_mod._top_firing_tokens(pc1, x_tr_np.astype(np.int64), max_tokens=6)
                top_neg = dec_mod._top_firing_tokens(-pc1, x_tr_np.astype(np.int64), max_tokens=6)
                # Sparse monosemantic neurons can fire on ~1–2% of tokens; check `q_hi=0.985` if `0.96` was empty!
                if not top_pos:
                    top_pos = dec_mod._top_firing_tokens(pc1, x_tr_np.astype(np.int64), max_tokens=6, q_hi=0.985)
                if not top_neg:
                    top_neg = dec_mod._top_firing_tokens(-pc1, x_tr_np.astype(np.int64), max_tokens=6, q_hi=0.985)
                for ts in (top_pos, top_neg):
                    if not ts:
                        continue
                    p1_eq: Any = ["=", "in", _tlit(ts[0])]
                    _add(p1_eq, "define-rep")
                    found_tok_preds.append(p1_eq)
                    if len(ts) >= 2:
                        p_set: Any = ["in?", "in", [_tlit(t) for t in ts[:6]]]
                        _add(p_set, "define-rep")
                        found_tok_preds.append(p_set)
                    # LM-native bGDN decaying topic/state directly over token predicates!
                    if is_bgdn_attn or ckpt.orig.arch in ("hybrid", "bgdn"):
                        pred_b = ["in?", "in", [_tlit(t) for t in ts[:5]]] if len(ts) >= 2 else p1_eq
                        for dec_v in bgdn_decays[:3]:
                            _add(["accum~", dec_v, pred_b], "define-rep")
                # Lag-1 / lag-2 shifted token predicates & conjunctive bigrams on causal/bGDN models!
                if ckpt.orig.arch in ("hybrid", "bgdn") and Tq >= 3:
                    for lag in (1, 2):
                        x_lag = dec_mod._lag_arr(x_tr_np, lag)
                        lag_pos = dec_mod._top_firing_tokens(pc1, x_lag, max_tokens=4)
                        lag_neg = dec_mod._top_firing_tokens(-pc1, x_lag, max_tokens=4)
                        if not lag_pos:
                            lag_pos = dec_mod._top_firing_tokens(pc1, x_lag, max_tokens=4, q_hi=0.985)
                        if not lag_neg:
                            lag_neg = dec_mod._top_firing_tokens(-pc1, x_lag, max_tokens=4, q_hi=0.985)
                        for lts, cts in ((lag_pos, top_pos), (lag_neg, top_neg)):
                            if not lts:
                                continue
                            lp_ex: Any = ["=", ["shift", lag, "in"], _tlit(lts[0])] if len(lts) == 1 else ["in?", ["shift", lag, "in"], [_tlit(t) for t in lts[:4]]]
                            _add(lp_ex, "define-rep")
                            if cts:
                                cp_ex: Any = ["=", "in", _tlit(cts[0])] if len(cts) == 1 else ["in?", "in", [_tlit(t) for t in cts[:4]]]
                                _add(["and", lp_ex, cp_ex], "define")
        elif sv.kind == "real":
            _add(["abs", p], "define")
            _add(["sq", p], "define")
            _add([">", p, 0], "define-rep")

    # 1b. Multi-hop compositional predicates over committed reps (including train-correlated reps!)
    if ckpt.circuits:
        rep_parents = [p for p in parents if p in env and p not in ("in", "out", "x", "pos")]
        if not rep_parents:
            pc1_flat = pc1.reshape(-1)
            pc1_std = float(np.std(pc1_flat)) + 1e-12
            corr_reps: list[tuple[float, str]] = []
            for c_prev in ckpt.circuits:
                rsv_p = env.get(c_prev.name)
                if not isinstance(rsv_p, shrdlu.StreamVal) or rsv_p.data.ndim != 2 or rsv_p.kind not in ("bool", "real"):
                    continue
                rv = rsv_p.data[:B_tr].detach().float().cpu().numpy().reshape(-1).astype(np.float64)
                if rv.size != pc1_flat.size:
                    continue
                rv_std = float(np.std(rv))
                if rv_std < 1e-8:
                    continue
                cc = abs(float(np.mean((pc1_flat - pc1_flat.mean()) * (rv - rv.mean())) / (pc1_std * rv_std)))
                if cc >= 0.25:
                    corr_reps.append((cc, c_prev.name))
            corr_reps.sort(key=lambda z: -z[0])
            rep_parents = [nm_r for _, nm_r in corr_reps[:2]]
        for rp in rep_parents[:2]:
            rsv = env[rp]
            rp_bool: Any = rp if rsv.kind == "bool" else [">", rp, 0.5]
            _add(rp, "define-rep" if rsv.kind == "bool" else "define")
            if is_bgdn_attn or ckpt.orig.arch in ("hybrid", "bgdn"):
                for dec_v in bgdn_decays[:2]:
                    _add(["accum~", dec_v, rp_bool], "define-rep")
            for tp in found_tok_preds[:2]:
                _add(["and", rp_bool, tp], "define-rep")
                _add(["and", ["not", rp_bool], tp], "define-rep")

    # 2. Binary depth-2 compositions over pairs of RelP parents
    if len(parents) >= 2:
        for i in range(min(3, len(parents))):
            for j in range(i + 1, min(3, len(parents))):
                p1, p2 = parents[i], parents[j]
                s1, s2 = env[p1], env[p2]
                if not (isinstance(s1, shrdlu.StreamVal) and isinstance(s2, shrdlu.StreamVal)):
                    continue
                if s1.data.ndim != 2 or s2.data.ndim != 2:
                    continue
                if s1.kind == "bool" and s2.kind == "bool":
                    for op in ("and", "or", "xor"):
                        _add([op, p1, p2], "define-rep")
                elif s1.kind in ("real", "bool") and s2.kind in ("real", "bool"):
                    for op in ("+", "-", "*", "min", "max"):
                        _add([op, p1, p2], "define")
                    _add(["<", p1, p2], "define-rep")
                    if s1.kind == "bool":
                        _add(["if", p1, p2, 0], "define")
                    elif s2.kind == "bool":
                        _add(["if", p2, p1, 0], "define")
                elif s1.kind in ("enum", "pos") and s2.kind in ("enum", "pos"):
                    _add(["=", p1, p2], "define-rep")
                    _add(["<", p1, p2], "define-rep")

    # 3. Split-Q/K `steer` forms for `bTGA` attention hotspots
    if is_btga_attn:
        q_ps = [p for p in (hotspot.q_parents or parents[:1]) if p in env]
        k_ps = [p for p in (hotspot.k_parents or parents[:1]) if p in env]
        v_p = parents[0]
        v_is_large = isinstance(env.get(v_p), shrdlu.StreamVal) and env[v_p].kind == "enum" and (env[v_p].domain or 0) > max_discrete_table
        for qp in q_ps[:2]:
            for kp in k_ps[:2]:
                sq, sk = env[qp], env[kp]
                if not (isinstance(sq, shrdlu.StreamVal) and isinstance(sk, shrdlu.StreamVal)):
                    continue
                if sq.data.ndim != 2 or sk.data.ndim != 2:
                    continue
                if sq.kind == "bool" and sk.kind == "bool":
                    v_tgt: Any = 1 if v_is_large else v_p
                    _add(["fetch", ["select~", ["where", ["steer", qp, kp], 1]], v_tgt, 0 if v_is_large else "'none"], "define")
                    _add(["fetch", ["select", ["where", ["steer", qp, kp], 1]], v_tgt, 0 if v_is_large else "'none"], "define")
                elif sq.kind in ("enum", "pos") and sk.kind in ("enum", "pos") and not v_is_large:
                    _add(["fetch", ["select", ["where", ["=", qp, ["key", kp]], 1]], v_p, "'none"], "define")
                    _add(["fetch", ["select~", ["where", ["=", qp, ["key", kp]], 1]], v_p, "'none"], "define")
        if not v_is_large:
            _add(["mean", v_p], "define")
        elif is_large_vocab and len(found_tok_preds) >= 1:
            # Binary split-Q/K presence fetch over discovered token predicate (1D scalar output -> 1x384 bridge!)
            for tp in found_tok_preds[:2]:
                _add(["fetch", ["select~", ["where", ["steer", tp, tp], 1]], 1, 0], "define-rep")

    return cands


def bounded_circuit_search(
    ckpt: DecompileCheckpoint,
    hotspot: Hotspot,
    x: torch.Tensor,
    *,
    cfg: PeelConfig | None = None,
    hyb_run: interp.Run | None = None,
    base_ev: shrdlu.EvalResult | None = None,
    prepared_rem: interp.PreparedListing | None = None,
    orig_logits_val: torch.Tensor | None = None,
    orig_lse_val: torch.Tensor | None = None,
    orig_ent_val: torch.Tensor | None = None,
    orig_expw_val: torch.Tensor | None = None,
    hyb_lse_val: torch.Tensor | None = None,
    hyb_ent_val: torch.Tensor | None = None,
    hyb_expw_val: torch.Tensor | None = None,
    cur_cum_kl: float | None = None,
    base_val_segments: list[tuple[int, int, interp.Run, int, int]] | None = None,
    pos_mask: torch.Tensor | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    _out_metrics: dict[str, Any] | None = None,
) -> PeeledCircuit | None:
    """Tier-2 bounded, circuit-aware search over ONE isolated RelP hotspot and its 1–3 RelP parents.

    Enforces ALL THREE strict guardrails:
      1. `expr_dof < hotspot.bank_dof`
      2. Held-out subspace R^2 & local causal patch beating a joint-permuted control in `U_B`
      3. Cumulative fidelity check of the updated hybrid checkpoint against `ckpt.orig`!
    """
    if hotspot.bank_dof <= 2:
        return None
    pcfg = _resolve_peel_cfg(cfg, ckpt.orig)
    dev, dt = resolve_eval_device_dtype(device or pcfg.device, dtype or pcfg.dtype, fallback_device=x.device, work_size=x.numel() * ckpt.orig.d)
    B, T = x.shape
    vs = B // 2
    pm_val = None if pos_mask is None else pos_mask[vs:].to(dev)
    rng = np.random.default_rng(pcfg.seed + hotspot.layer * 31 + len(ckpt.circuits))

    # Run (or reuse cached) hybrid checkpoint on `x` to get exact bank write `Δ_B = A @ W`
    if hyb_run is None:
        hyb_run = ckpt.run_hybrid(
            x, device=dev, dtype=dt, logits_only=False, prepared_rem=prepared_rem,
            encode_token=encode_token, chunk_size=pcfg.chunk_size,
        )
    act_all_k, W_k = _bank_act_and_W_from_run(ckpt.remainder, hyb_run, hotspot.units, hotspot.layer, hotspot.sublayer)
    d = ckpt.orig.d
    delta_all = act_all_k @ W_k if W_k.shape[0] > 0 else np.zeros((act_all_k.shape[0], act_all_k.shape[1], d), dtype=np.float64)
    Tq = delta_all.shape[1]
    delta_tr = delta_all[:vs]
    delta_va = delta_all[vs:]
    if float(np.var(delta_tr)) < 1e-10:
        return None

    # Evaluate (or reuse cached) existing committed symbolic program on `x` to obtain parent StreamVals
    x_cpu = x.detach().cpu()
    if base_ev is None:
        base_prog = ckpt.build_program(simplify=False, seq_len=T)
        base_ev = _eval_bindings_env(base_prog, x_cpu, encode_token=encode_token)
    cands = _enumerate_bounded_candidates(
        ckpt, hotspot, base_ev.env, x_cpu[:vs].numpy(), delta_tr,
        hyb_run=hyb_run, act_tr_k=act_all_k[:vs], W_k=W_k,
        max_discrete_table=pcfg.max_discrete_table,
        decode_token=decode_token, encode_token=encode_token,
    )
    if not cands:
        return None

    # Score candidates strictly inside TRAIN split `[:vs]` ONLY using sliced `base_ev.env` (O(1) per cand!),
    # banning dense `embed(d)` / high-`F` bridges so overfitting can never rank #1!
    env_tr = shrdlu.slice_env(base_ev.env, 0, vs)
    x_tr_cpu = x_cpu[:vs]
    Y_tr = delta_tr.reshape(-1, d)
    Y_va = delta_va.reshape(-1, d)
    N_tr = Y_tr.shape[0]
    dev_cut = max(1, N_tr // 2)
    f_cap = min(pcfg.max_bridge_features, max(2, N_tr // 16))
    scored: list[tuple[float, int, Any, str, np.ndarray, np.ndarray, np.ndarray, str, int | None]] = []

    for ex, def_head in cands:
        e_dof = shrdlu.expr_dof(ex)
        if e_dof >= hotspot.bank_dof:
            continue
        sv_tr = dec_mod._eval_expr_on_env(
            ckpt.orig, ex, x_tr_cpu, [],
            tokenizer=ckpt.tokenizer, encode_token=encode_token, initial_env=env_tr,
        )
        if sv_tr is None:
            continue
        feats_tr, f_kind, f_dom = _stream_to_features(sv_tr, ckpt.orig, max_one_hot=pcfg.max_discrete_table, expr=ex)
        # Ban dense `embed(d)` bridges and overly wide bridges in Tier-2 search (Failure-Mode-1 guard!)
        if f_kind == "embed" or feats_tr.shape[-1] > f_cap:
            continue
        if Tq == 1 and feats_tr.shape[1] > 1:
            feats_tr = feats_tr[:, -1:]
        X_tr = feats_tr.reshape(-1, feats_tr.shape[-1])
        if float(np.var(X_tr)) < 1e-10:
            continue
        # Rank strictly by internal dev R^2 inside `[:vs]` (zero peeking at `[vs:]`!)
        W_dev, b_dev = _fit_bridge(X_tr[:dev_cut], Y_tr[:dev_cut])
        r2_dev = dec_mod._r2_multi(Y_tr[dev_cut:], X_tr[dev_cut:] @ W_dev.astype(np.float64) + b_dev.astype(np.float64))
        if r2_dev >= pcfg.min_subspace_r2 * 0.75:
            W_br, b_br = _fit_bridge(X_tr, Y_tr)
            scored.append((r2_dev, -e_dof, ex, def_head, X_tr, W_br, b_br, f_kind, f_dom))

    if not scored:
        return None
    scored.sort(key=lambda z: (-z[0], -z[1]))

    use_hidden_kl = ckpt.orig.out >= 4096
    prep_rem_eff = prepared_rem
    if use_hidden_kl and prep_rem_eff is None:
        prep_rem_eff = interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
    W_U_dt = prep_rem_eff.reads if (use_hidden_kl and prep_rem_eff is not None) else None

    if orig_logits_val is None and not (use_hidden_kl and orig_ent_val is not None and orig_expw_val is not None):
        orig_logits_val = _interpret_logits_chunked(
            ckpt.orig, x[vs:], chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
        )
    hyb_logits_val = hyb_run.logits[vs:]
    if use_hidden_kl:
        assert W_U_dt is not None
        if orig_ent_val is None or orig_expw_val is None:
            assert orig_logits_val is not None
            orig_ent_val, orig_expw_val = dec_mod._precompute_hidden_kl_ref(orig_logits_val, W_U_dt)
        if hyb_ent_val is None or hyb_expw_val is None:
            hyb_ent_val, hyb_expw_val = dec_mod._precompute_hidden_kl_ref(hyb_logits_val, W_U_dt)
        if cur_cum_kl is None:
            assert orig_logits_val is not None
            cur_cum_kl, _ = _kl_tail(orig_logits_val, hyb_logits_val, pm_val)
    else:
        assert orig_logits_val is not None
        if orig_lse_val is None:
            orig_lse_val = _precompute_lse(orig_logits_val)
        if hyb_lse_val is None:
            hyb_lse_val = _precompute_lse(hyb_logits_val)
        if cur_cum_kl is None:
            cur_cum_kl, _ = _kl_tail(
                orig_logits_val, hyb_logits_val, pm_val, base_lse=orig_lse_val,
            )

    env_va = shrdlu.slice_env(base_ev.env, vs, B)
    x_va_cpu = x_cpu[vs:]
    val_segs = base_val_segments if base_val_segments is not None else [(0, B - vs, hyb_run, vs, B)]
    used_names = {c.name for c in ckpt.circuits} | {"in", "out", "x", "pos", "n", "lg", "draft", "uniform"}

    # Evaluate & verify ONLY surviving top-3 train candidates on HELD-OUT `[vs:]`!
    for _, neg_dof, ex, def_head, X_tr, W_br, b_br, f_kind, f_dom in scored[:3]:
        e_dof = -neg_dof
        sv_va = dec_mod._eval_expr_on_env(
            ckpt.orig, ex, x_va_cpu, [],
            tokenizer=ckpt.tokenizer, encode_token=encode_token, initial_env=env_va,
        )
        if sv_va is None:
            continue
        feats_va, _, _ = _stream_to_features(sv_va, ckpt.orig, max_one_hot=pcfg.max_discrete_table, expr=ex)
        if Tq == 1 and feats_va.shape[1] > 1:
            feats_va = feats_va[:, -1:]
        if feats_va.shape[-1] != W_br.shape[0]:
            continue
        X_va = feats_va.reshape(-1, feats_va.shape[-1])
        Y_va_hat = X_va @ W_br.astype(np.float64) + b_br.astype(np.float64)
        r2_va = dec_mod._r2_multi(Y_va, Y_va_hat)
        if r2_va < pcfg.min_subspace_r2:
            continue

        # Freedom-matched joint-permuted control in U_B
        perm_tr = rng.permutation(X_tr.shape[0])
        perm_va = rng.permutation(X_va.shape[0])
        Wp, bp = _fit_bridge(X_tr[perm_tr], Y_tr)
        Yp_va = (X_va[perm_va] @ Wp.astype(np.float64) + bp.astype(np.float64)).reshape(B - vs, Tq, d)

        # Zero `hotspot.units` via fast GPU-resident rank-k delta skip (zero deepcopy!)
        ab_zero = _zero_ablate_map(ckpt.remainder, hotspot.units, T, dev, dt)
        k_h = (hotspot.layer, hotspot.sublayer)
        yh_t = torch.as_tensor(Y_va_hat.reshape(B - vs, Tq, d), device=dev, dtype=dt)
        yp_t = torch.as_tensor(Yp_va, device=dev, dtype=dt)

        out_cand = ckpt.run_hybrid(
            x[vs:], device=dev, dtype=dt, logits_only=True, return_hidden=use_hidden_kl,
            prepared_rem=prep_rem_eff, ablate=ab_zero, extra_inject={k_h: yh_t},
            max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
            chunk_size=pcfg.chunk_size, base_segments=val_segs,
        ).logits
        out_ctrl = ckpt.run_hybrid(
            x[vs:], device=dev, dtype=dt, logits_only=True, return_hidden=use_hidden_kl,
            prepared_rem=prep_rem_eff, ablate=ab_zero, extra_inject={k_h: yp_t},
            max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
            chunk_size=pcfg.chunk_size, base_segments=val_segs,
        ).logits

        cum_r2: float | None = None
        if use_hidden_kl:
            assert W_U_dt is not None and hyb_ent_val is not None and hyb_expw_val is not None
            assert orig_ent_val is not None and orig_expw_val is not None
            local_kl, _ = _kl_tail_hidden(
                hyb_ent_val, hyb_expw_val, out_cand, W_U_dt, pm_val,
            )
            ctrl_kl, _ = _kl_tail_hidden(
                hyb_ent_val, hyb_expw_val, out_ctrl, W_U_dt, pm_val,
            )
            cum_kl, cum_tail_kl = _kl_tail_hidden(
                orig_ent_val, orig_expw_val, out_cand, W_U_dt, pm_val,
            )
        else:
            assert orig_logits_val is not None
            local_kl, _ = _kl_tail(
                hyb_logits_val, out_cand, pm_val, base_lse=hyb_lse_val,
            )
            ctrl_kl, _ = _kl_tail(
                hyb_logits_val, out_ctrl, pm_val, base_lse=hyb_lse_val,
            )
            if ckpt.orig.out == 1:
                cum_r2 = _scalar_r2(orig_logits_val, out_cand, pm_val)
                cum_kl = max(0.0, 1.0 - cum_r2)
                cum_tail_kl = cum_kl
            else:
                cum_kl, cum_tail_kl = _kl_tail(
                    orig_logits_val, out_cand, pm_val, base_lse=orig_lse_val,
                )

        beats_ctrl = ctrl_kl > local_kl * 1.4 + 1e-4
        if ckpt.orig.out == 1:
            assert cum_r2 is not None
            cum_ok = cum_r2 >= pcfg.min_cum_r2
        else:
            cum_ok = (
                cum_kl <= pcfg.max_cum_kl
                and cum_tail_kl <= pcfg.max_cum_tail_kl
                and (cum_kl - cur_cum_kl) <= pcfg.max_step_kl_inc
            )
        if beats_ctrl and cum_ok:
            nm = dec_mod._slug_name("peel", [], decode_token, used_names)
            br = SiteBridge(layer=hotspot.layer, sublayer=hotspot.sublayer, feat_kind=f_kind, domain=f_dom, W=W_br, b=b_br)
            if _out_metrics is not None:
                _out_metrics["cum_kl"] = cum_kl
                _out_metrics["cum_tail_kl"] = cum_tail_kl
                if cum_r2 is not None:
                    _out_metrics["cum_r2"] = cum_r2
                _out_metrics["sv_va"] = sv_va
            return PeeledCircuit(
                name=nm, kind="search-circuit", expr=ex, def_head=def_head,
                units=list(hotspot.units), bridges=[br],
                bank_dof=hotspot.bank_dof, expr_dof=e_dof,
                round_added=ckpt.round_idx + 1, source="search",
                local_kl=round(local_kl, 5), ctrl_kl=round(ctrl_kl, 5),
                subspace_r2=round(r2_va, 4),
                gloss=f"circuit-search({hotspot.note}, R2={r2_va:.2f})",
            )

    return None


# --- Iterative Peeling Drivers (`peel_step`, `peel_from_prompt`, `compact_checkpoint`) -----------

def _refresh_prep_rem_layers(
    prepared_rem: interp.PreparedListing | None,
    rem: asm.Listing,
    units: list[str],
    touched: set[int],
) -> None:
    """Refresh only the touched `(layer, sublayer)` slices in `prepared_rem` in-place."""
    if prepared_rem is None or not touched:
        return
    edit_parts: dict[int, str] = {}
    for u in units:
        st_u = _unit_site(u)
        if st_u is None or st_u[0] not in touched:
            continue
        lu, subu = st_u
        prev_p = edit_parts.get(lu)
        edit_parts[lu] = subu if prev_p is None else (prev_p if prev_p == subu else "both")
    for tl in touched:
        edit_parts.setdefault(tl, "both")
    new_prep = prepared_rem.with_layers(edit_parts, rem, logits_only=False)
    for tl in touched:
        prepared_rem.layers[tl] = new_prep.layers[tl]


def _check_mean_ablate_beat(
    cand_out: torch.Tensor,
    mean_out: torch.Tensor,
    *,
    use_hidden_kl: bool,
    prepared_rem: interp.PreparedListing | None,
    pos_mask_val: torch.Tensor | None,
    active_mask_val: torch.Tensor | None,
    hyb_logits_val: torch.Tensor | None,
    hyb_lse_val: torch.Tensor | None,
    hyb_ent_val: torch.Tensor | None,
    hyb_expw_val: torch.Tensor | None,
) -> tuple[bool, float, float]:
    """Check whether `cand_out` beats `mean_out` globally AND on `active_mask_val` (pure KL / scalar err).

    Returns `(passed, kl_sym, kl_mean)`.
    """
    if not use_hidden_kl and hyb_logits_val is not None and hyb_logits_val.shape[-1] == 1:
        kl_sym, _ = _kl_tail(hyb_logits_val, cand_out, pos_mask_val)
        kl_mean, _ = _kl_tail(hyb_logits_val, mean_out, pos_mask_val)
        beats_global = kl_sym <= kl_mean * 0.95 + 1e-7
        beats_active = True
        if active_mask_val is not None and bool(active_mask_val.any()):
            eff_mask = active_mask_val if pos_mask_val is None else (active_mask_val.to(pos_mask_val.device) & pos_mask_val.bool())
            if bool(eff_mask.any()):
                kl_sa, _ = _kl_tail(hyb_logits_val, cand_out, eff_mask)
                kl_ma, _ = _kl_tail(hyb_logits_val, mean_out, eff_mask)
                beats_active = kl_sa <= kl_ma * 0.90 + 1e-7
        return (beats_global and beats_active), kl_sym, kl_mean

    if use_hidden_kl:
        assert hyb_ent_val is not None and hyb_expw_val is not None and prepared_rem is not None
        kl_sym_v = _kl_vec_hidden(
            hyb_ent_val, hyb_expw_val, cand_out, prepared_rem.reads,
        )
        kl_mean_v = _kl_vec_hidden(
            hyb_ent_val, hyb_expw_val, mean_out, prepared_rem.reads,
        )
    else:
        assert hyb_logits_val is not None
        kl_sym_v = _kl_vec(
            hyb_logits_val, cand_out, base_lse=hyb_lse_val,
        )
        kl_mean_v = _kl_vec(
            hyb_logits_val, mean_out, base_lse=hyb_lse_val,
        )
    pm_d = None
    if pos_mask_val is not None and kl_sym_v.ndim == 2:
        pm_c = pos_mask_val.to(device=kl_sym_v.device).bool()
        if pm_c.any():
            pm_d = pm_c
    eff_d = None
    if active_mask_val is not None and kl_sym_v.ndim == 2:
        am_c = active_mask_val.to(device=kl_sym_v.device).bool()
        eff_c = am_c if pm_d is None else (am_c & pm_d)
        if eff_c.any():
            eff_d = eff_c
    kl_sym_g = kl_sym_v[pm_d].mean() if pm_d is not None else kl_sym_v.mean()
    kl_mean_g = kl_mean_v[pm_d].mean() if pm_d is not None else kl_mean_v.mean()
    if eff_d is not None:
        vals = torch.stack([
            kl_sym_g, kl_mean_g,
            kl_sym_v[eff_d].mean(), kl_mean_v[eff_d].mean(),
        ]).cpu().tolist()
        kl_sym, kl_mean, kl_sa, kl_ma = (float(v) for v in vals)
        beats_active = kl_sa <= kl_ma * 0.90 + 1e-7
    else:
        vals = torch.stack([kl_sym_g, kl_mean_g]).cpu().tolist()
        kl_sym, kl_mean = (float(v) for v in vals)
        beats_active = True
    beats_global = kl_sym <= kl_mean * 0.95 + 1e-7
    return (beats_global and beats_active), kl_sym, kl_mean


@dataclass
class _Tier1Candidate:
    """One pure-linear-algebra Tier-1 candidate queued for unit-disjoint batched causal commit."""

    cand: PeeledCircuit
    nm_orig: str
    feats_all: np.ndarray
    feats_val: np.ndarray | None
    mean_inj: dict[tuple[int, str], torch.Tensor] | None
    active_mask_val: torch.Tensor | None
    r2_va: float
    deps: set[str]
    mean_post_draft: list[tuple[list[int], SiteBridge]] | None = None
    unit_active_mask_val: torch.Tensor | None = None
    sv_val: shrdlu.StreamVal | None = None
    seed_fallback: _Tier1Candidate | None = None


@dataclass
class _CommitBatchState:
    """Mutable commit loop state shared across recursive bisection inside `_commit_circuits_batched`."""

    cur_kl: float
    last_commit_fid: tuple[float, float, float | None] | None
    hyb_logits_val_cur: torch.Tensor | None
    hyb_hidden_val_cur: torch.Tensor | None
    hyb_lse_val_cur: torch.Tensor | None
    hyb_ent_val_cur: torch.Tensor | None
    hyb_expw_val_cur: torch.Tensor | None
    hyb_ref_stale: bool
    band_dirty_layer: int | None
    used_nms: set[str]
    committed: list[str]
    name_redirects: dict[str, str] = field(default_factory=dict)
    t1_committed: int = 0
    rejected_mean_ablate: int = 0
    rejected_budget: int = 0


def _commit_circuits_batched(
    ckpt: DecompileCheckpoint,
    batch: list[_Tier1Candidate],
    state: _CommitBatchState,
    x_val: torch.Tensor,
    orig_logits_val: torch.Tensor,
    pcfg: PeelConfig,
    *,
    use_guard: bool,
    use_hidden_kl: bool,
    pos_mask_val: torch.Tensor | None,
    prepared_rem: interp.PreparedListing | None,
    orig_lse_val: torch.Tensor | None,
    orig_ent_val: torch.Tensor | None,
    orig_expw_val: torch.Tensor | None,
    base_val_segments: list[tuple[int, int, interp.Run, int, int]] | None,
    ensure_ev_val_env: Callable[[], dict[str, Any]],
    cache: _PeelCache,
    encode_token: Callable[[str], list[int]] | None,
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    """Verify & commit a batch of unit-disjoint, dependency-free Tier-1 candidates in ONE forward pass,
    recursively bisecting on failure down to exact single-circuit `_commit_circuit_if_cum_ok`!
    """
    if not batch or len(state.committed) >= pcfg.max_commits_per_step:
        return
    rem_slots = pcfg.max_commits_per_step - len(state.committed)
    if len(batch) > rem_slots:
        batch = batch[:rem_slots]

    def _refresh_hyb_ref_if_stale() -> None:
        if pcfg.tier1_beat_mean_ablate and state.hyb_ref_stale:
            if use_hidden_kl:
                assert state.hyb_hidden_val_cur is not None and orig_ent_val is not None and prepared_rem is not None
                state.hyb_ent_val_cur, state.hyb_expw_val_cur = _precompute_hidden_ref_from_hidden(
                    state.hyb_hidden_val_cur, prepared_rem.reads, lead_shape=orig_ent_val.shape,
                )
            else:
                assert state.hyb_logits_val_cur is not None
                state.hyb_lse_val_cur = _precompute_lse(state.hyb_logits_val_cur)
            state.hyb_ref_stale = False

    def _commit_single(item: _Tier1Candidate) -> bool:
        if len(state.committed) >= pcfg.max_commits_per_step:
            return False
        peeled_now = ckpt.peeled_units
        if any(u in peeled_now for u in item.cand.units):
            return False
        _refresh_hyb_ref_if_stale()
        ev_v_env = ensure_ev_val_env() if use_guard else None
        c_met: dict[str, Any] = {}
        ok, new_kl, _, reason = _commit_circuit_if_cum_ok(
            ckpt, item.cand, x_val, orig_logits_val, pcfg,
            pos_mask_val=pos_mask_val, prepared_rem=prepared_rem,
            cand_feats_val=(item.feats_val if not use_guard else None),
            ev_val_env=ev_v_env,
            orig_lse_val=orig_lse_val,
            orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
            hyb_logits_val=(state.hyb_logits_val_cur if (pcfg.tier1_beat_mean_ablate and not use_hidden_kl) else None),
            hyb_lse_val=(state.hyb_lse_val_cur if (pcfg.tier1_beat_mean_ablate and not use_hidden_kl) else None),
            hyb_ent_val=(state.hyb_ent_val_cur if (pcfg.tier1_beat_mean_ablate and use_hidden_kl) else None),
            hyb_expw_val=(state.hyb_expw_val_cur if (pcfg.tier1_beat_mean_ablate and use_hidden_kl) else None),
            base_val_segments=base_val_segments,
            max_resume_layer=state.band_dirty_layer,
            mean_inject=(item.mean_inj if pcfg.tier1_beat_mean_ablate else None),
            mean_post_draft=(item.mean_post_draft if pcfg.tier1_beat_mean_ablate else None),
            active_mask_val=item.active_mask_val,
            encode_token=encode_token, device=device, dtype=dtype, cur_cum_kl=state.cur_kl,
            _out_metrics=c_met,
        )
        if ok:
            eff_nm = str(c_met.get("committed_name", item.cand.name))
            if eff_nm != item.cand.name:
                state.name_redirects[item.cand.name] = eff_nm
            state.cur_kl = new_kl
            state.used_nms.add(eff_nm)
            state.committed.append(eff_nm)
            state.t1_committed += 1
            state.last_commit_fid = (
                float(c_met["cum_kl"]),
                float(c_met["cum_tail_kl"]),
                (float(c_met["cum_r2"]) if "cum_r2" in c_met else None),
            )
            if ev_v_env is not None:
                cache.ev_val_n_circuits = len(ckpt.circuits)
            cand_ls = [st[0] for u in item.cand.units if (st := _unit_site(u)) is not None] + [br.layer for br in item.cand.bridges]
            if cand_ls:
                min_cl = min(cand_ls)
                state.band_dirty_layer = min_cl if state.band_dirty_layer is None else min(state.band_dirty_layer, min_cl)
            if "cand_out" in c_met:
                if use_hidden_kl:
                    state.hyb_hidden_val_cur = c_met["cand_out"]
                else:
                    state.hyb_logits_val_cur = c_met["cand_out"]
                state.hyb_ref_stale = True
            cache.failed_unit_sets.clear()
            return True
        if item.seed_fallback is not None:
            return _commit_single(item.seed_fallback)
        if reason == "mean_ablate":
            state.rejected_mean_ablate += 1
        else:
            state.rejected_budget += 1
        return False

    if len(batch) == 1:
        _commit_single(batch[0])
        return

    _refresh_hyb_ref_if_stale()
    T_v = int(x_val.shape[1])
    k_b = len(batch)
    all_units: list[str] = []
    extra_inj: dict[tuple[int, str], torch.Tensor] = {}
    extra_post_b: list[tuple[list[int], SiteBridge]] = []
    mean_inj_b: dict[tuple[int, str], torch.Tensor] = {}
    mean_post_b: list[tuple[list[int], SiteBridge]] = []
    active_mask_b: torch.Tensor | None = None
    ev_v_env = ensure_ev_val_env() if use_guard else None
    batch_svs: list[tuple[str, shrdlu.StreamVal | None]] = []

    for item in batch:
        all_units.extend(item.cand.units)
        if _is_post_draft(item.cand):
            batch_svs.append((item.cand.name, None))
            if item.cand.draft_trig:
                for br in item.cand.bridges:
                    extra_post_b.append((item.cand.draft_trig, br))
            if pcfg.tier1_beat_mean_ablate:
                if item.mean_post_draft:
                    mean_post_b.extend(item.mean_post_draft)
                if item.active_mask_val is not None:
                    active_mask_b = item.active_mask_val if active_mask_b is None else (active_mask_b | item.active_mask_val)
            continue
        sv_v: shrdlu.StreamVal | None = None
        cf_v: np.ndarray | None = item.feats_val if not use_guard else None
        if cf_v is None and item.cand.bridges:
            if item.sv_val is not None:
                sv_v = item.sv_val
            else:
                extra_b = [] if ev_v_env is not None else [(c.name, c.expr) for c in ckpt.circuits if not _is_post_draft(c)]
                sv_v = dec_mod._eval_expr_on_env(
                    ckpt.orig, item.cand.expr, x_val.detach().cpu(), extra_b,
                    tokenizer=ckpt.tokenizer, encode_token=encode_token, initial_env=ev_v_env,
                )
                item.sv_val = sv_v
            if sv_v is not None:
                cf_v, _, _ = _stream_to_features(sv_v, ckpt.orig, max_one_hot=pcfg.max_discrete_table, expr=item.cand.expr)
        batch_svs.append((item.cand.name, sv_v))
        if cf_v is not None:
            cf_f32 = cf_v.astype(np.float32, copy=False)
            for br in item.cand.bridges:
                if cf_f32.shape[-1] != br.W.shape[0]:
                    continue
                Tq_b = 1 if (ckpt.orig.readout == "last" and br.layer == ckpt.orig.n_layers - 1) else T_v
                fv = cf_f32[:, -1:] if (Tq_b == 1 and cf_f32.shape[1] > 1) else cf_f32
                dt_b = torch.as_tensor(
                    fv @ br.W.astype(np.float32, copy=False) + br.b.astype(np.float32, copy=False),
                    device=device, dtype=dtype,
                )
                kb = (br.layer, br.sublayer)
                extra_inj[kb] = dt_b if kb not in extra_inj else (extra_inj[kb] + dt_b)
        if pcfg.tier1_beat_mean_ablate:
            if item.mean_inj:
                for km, vm in item.mean_inj.items():
                    mean_inj_b[km] = vm if km not in mean_inj_b else (mean_inj_b[km] + vm)
            if item.active_mask_val is not None:
                active_mask_b = item.active_mask_val if active_mask_b is None else (active_mask_b | item.active_mask_val)

    ab_zero = _zero_ablate_map(ckpt.remainder, all_units, T_v, device, dtype)
    cand_out = ckpt.run_hybrid(
        x_val, device=device, dtype=dtype, logits_only=True, return_hidden=use_hidden_kl,
        prepared_rem=prepared_rem, ablate=ab_zero, extra_inject=extra_inj or None,
        extra_post_draft=extra_post_b or None,
        max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
        chunk_size=pcfg.chunk_size, base_segments=base_val_segments,
        max_resume_layer=state.band_dirty_layer,
    ).logits

    cum_r2: float | None = None
    if use_hidden_kl:
        assert orig_ent_val is not None and orig_expw_val is not None and prepared_rem is not None
        cum_kl, cum_tail_kl = _kl_tail_hidden(
            orig_ent_val, orig_expw_val, cand_out, prepared_rem.reads, pos_mask_val,
        )
    elif ckpt.orig.out == 1:
        cum_r2 = _scalar_r2(orig_logits_val, cand_out, pos_mask_val)
        cum_kl = max(0.0, 1.0 - cum_r2)
        cum_tail_kl = cum_kl
    else:
        cum_kl, cum_tail_kl = _kl_tail(
            orig_logits_val, cand_out, pos_mask_val, base_lse=orig_lse_val,
        )

    if ckpt.orig.out == 1:
        assert cum_r2 is not None
        cum_ok = cum_r2 >= pcfg.min_cum_r2
    else:
        step_inc = cum_kl - state.cur_kl
        batch_kl_cap = min(pcfg.max_step_kl_inc * k_b, pcfg.max_cum_kl - state.cur_kl)
        cum_ok = (
            cum_kl <= pcfg.max_cum_kl
            and cum_tail_kl <= pcfg.max_cum_tail_kl
            and step_inc <= batch_kl_cap + 1e-12
            and (step_inc / float(k_b)) <= pcfg.max_step_kl_inc
        )

    batch_ok = cum_ok
    kl_sym_b: float | None = None
    kl_mean_b: float | None = None
    has_hyb_ref = (
        (use_hidden_kl and state.hyb_ent_val_cur is not None and state.hyb_expw_val_cur is not None)
        or (not use_hidden_kl and state.hyb_logits_val_cur is not None)
    )
    if batch_ok and pcfg.tier1_beat_mean_ablate and (mean_inj_b or mean_post_b) and has_hyb_ref:
        mean_out = ckpt.run_hybrid(
            x_val, device=device, dtype=dtype, logits_only=True, return_hidden=use_hidden_kl,
            prepared_rem=prepared_rem, ablate=ab_zero, extra_inject=mean_inj_b or None,
            extra_post_draft=mean_post_b or None,
            max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
            chunk_size=pcfg.chunk_size, base_segments=base_val_segments,
            max_resume_layer=state.band_dirty_layer,
        ).logits
        if not use_hidden_kl and state.hyb_logits_val_cur is not None and state.hyb_logits_val_cur.shape[-1] == 1:
            batch_ok, kl_sym_b, kl_mean_b = _check_mean_ablate_beat(
                cand_out, mean_out,
                use_hidden_kl=False,
                prepared_rem=prepared_rem,
                pos_mask_val=pos_mask_val,
                active_mask_val=active_mask_b,
                hyb_logits_val=state.hyb_logits_val_cur,
                hyb_lse_val=state.hyb_lse_val_cur,
                hyb_ent_val=state.hyb_ent_val_cur,
                hyb_expw_val=state.hyb_expw_val_cur,
            )
            if batch_ok:
                for item in batch:
                    for m_it in (item.active_mask_val, item.unit_active_mask_val):
                        if m_it is not None and bool(m_it.any()):
                            eff_m = m_it if pos_mask_val is None else (m_it.to(pos_mask_val.device) & pos_mask_val.bool())
                            if bool(eff_m.any()):
                                ks_i, _ = _kl_tail(state.hyb_logits_val_cur, cand_out, eff_m)
                                km_i, _ = _kl_tail(state.hyb_logits_val_cur, mean_out, eff_m)
                                if not (ks_i <= km_i * 0.90 + 1e-7):
                                    batch_ok = False
                                    break
                    if not batch_ok:
                        break
        else:
            if use_hidden_kl:
                assert state.hyb_ent_val_cur is not None and state.hyb_expw_val_cur is not None and prepared_rem is not None
                kl_sym_v = _kl_vec_hidden(
                    state.hyb_ent_val_cur, state.hyb_expw_val_cur, cand_out, prepared_rem.reads,
                )
                kl_mean_v = _kl_vec_hidden(
                    state.hyb_ent_val_cur, state.hyb_expw_val_cur, mean_out, prepared_rem.reads,
                )
            else:
                assert state.hyb_logits_val_cur is not None
                kl_sym_v = _kl_vec(
                    state.hyb_logits_val_cur, cand_out, base_lse=state.hyb_lse_val_cur,
                )
                kl_mean_v = _kl_vec(
                    state.hyb_logits_val_cur, mean_out, base_lse=state.hyb_lse_val_cur,
                )
            pm_d = None
            if pos_mask_val is not None and kl_sym_v.ndim == 2:
                pm_c = pos_mask_val.to(device=kl_sym_v.device).bool()
                if pm_c.any():
                    pm_d = pm_c
            # Collect global + union-active + every individual circuit's symbolic & unit active masks
            # in ONE batched `.cpu().tolist()` sync (zero extra forward passes -> no free-riding!).
            stat_tensors: list[torch.Tensor] = [
                kl_sym_v[pm_d].mean() if pm_d is not None else kl_sym_v.mean(),
                kl_mean_v[pm_d].mean() if pm_d is not None else kl_mean_v.mean(),
            ]
            sub_masks: list[torch.Tensor] = []
            if kl_sym_v.ndim == 2:
                raw_ms: list[torch.Tensor | None] = [active_mask_b]
                for item in batch:
                    raw_ms.append(item.active_mask_val)
                    raw_ms.append(item.unit_active_mask_val)
                for m_raw in raw_ms:
                    if m_raw is None or m_raw.shape != kl_sym_v.shape:
                        continue
                    mc = m_raw.to(device=kl_sym_v.device).bool()
                    eff_c = mc if pm_d is None else (mc & pm_d)
                    if eff_c.any():
                        sub_masks.append(eff_c)
            for eff_m in sub_masks:
                stat_tensors.extend([
                    kl_sym_v[eff_m].mean(),
                    kl_mean_v[eff_m].mean(),
                ])
            vals = torch.stack(stat_tensors).cpu().tolist()
            kl_sym_b, kl_mean_b = float(vals[0]), float(vals[1])
            beats_g = kl_sym_b <= kl_mean_b * 0.95 + 1e-7
            beats_all_m = True
            for mi_idx in range(len(sub_masks)):
                base_i = 2 + 2 * mi_idx
                ks_i, km_i = float(vals[base_i]), float(vals[base_i + 1])
                if not (ks_i <= km_i * 0.90 + 1e-7):
                    beats_all_m = False
                    break
            batch_ok = beats_g and beats_all_m

    if batch_ok:
        touched = _zero_units_inplace(ckpt.remainder, all_units)
        ckpt.invalidate_remainder_units()
        _refresh_prep_rem_layers(prepared_rem, ckpt.remainder, all_units, touched)
        for item, (nm_sv, sv_v) in zip(batch, batch_svs):
            if kl_sym_b is not None and kl_mean_b is not None:
                item.cand.local_kl = round(kl_sym_b / float(k_b), 6)
                item.cand.ctrl_kl = round(kl_mean_b / float(k_b), 6)
            target_c, was_merged = ckpt.commit_circuit(item.cand)
            if target_c.name != item.cand.name:
                state.name_redirects[item.cand.name] = target_c.name
            if ev_v_env is not None and sv_v is not None and not was_merged:
                ev_v_env[target_c.name] = sv_v
            state.used_nms.add(target_c.name)
            state.committed.append(target_c.name)
            state.t1_committed += 1
        if ev_v_env is not None:
            cache.ev_val_n_circuits = len(ckpt.circuits)
        state.cur_kl = cum_kl
        state.last_commit_fid = (cum_kl, cum_tail_kl, cum_r2)
        cand_ls = [st[0] for u in all_units if (st := _unit_site(u)) is not None] + [
            br.layer for item in batch for br in item.cand.bridges
        ]
        if cand_ls:
            min_cl = min(cand_ls)
            state.band_dirty_layer = min_cl if state.band_dirty_layer is None else min(state.band_dirty_layer, min_cl)
        if use_hidden_kl:
            state.hyb_hidden_val_cur = cand_out
        else:
            state.hyb_logits_val_cur = cand_out
        state.hyb_ref_stale = True
        cache.failed_unit_sets.clear()
        return

    # Batch failed -> recursively bisect down to exact single-circuit verification!
    mid = k_b // 2
    _commit_circuits_batched(
        ckpt, batch[:mid], state, x_val, orig_logits_val, pcfg,
        use_guard=use_guard, use_hidden_kl=use_hidden_kl,
        pos_mask_val=pos_mask_val, prepared_rem=prepared_rem,
        orig_lse_val=orig_lse_val,
        orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
        base_val_segments=base_val_segments, ensure_ev_val_env=ensure_ev_val_env,
        cache=cache, encode_token=encode_token, device=device, dtype=dtype,
    )
    _commit_circuits_batched(
        ckpt, batch[mid:], state, x_val, orig_logits_val, pcfg,
        use_guard=use_guard, use_hidden_kl=use_hidden_kl,
        pos_mask_val=pos_mask_val, prepared_rem=prepared_rem,
        orig_lse_val=orig_lse_val,
        orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
        base_val_segments=base_val_segments, ensure_ev_val_env=ensure_ev_val_env,
        cache=cache, encode_token=encode_token, device=device, dtype=dtype,
    )


def _commit_circuit_if_cum_ok(
    ckpt: DecompileCheckpoint,
    cand: PeeledCircuit,
    x_val: torch.Tensor,
    orig_logits_val: torch.Tensor,
    pcfg: PeelConfig,
    *,
    pos_mask_val: torch.Tensor | None = None,
    prepared_rem: interp.PreparedListing | None = None,
    cand_feats_val: np.ndarray | None = None,
    ev_val_env: dict[str, Any] | None = None,
    orig_lse_val: torch.Tensor | None = None,
    orig_ent_val: torch.Tensor | None = None,
    orig_expw_val: torch.Tensor | None = None,
    hyb_logits_val: torch.Tensor | None = None,
    hyb_lse_val: torch.Tensor | None = None,
    hyb_ent_val: torch.Tensor | None = None,
    hyb_expw_val: torch.Tensor | None = None,
    base_val_segments: list[tuple[int, int, interp.Run, int, int]] | None = None,
    max_resume_layer: int | None = None,
    mean_inject: dict[tuple[int, str], torch.Tensor] | None = None,
    mean_post_draft: list[tuple[list[int], SiteBridge]] | None = None,
    active_mask_val: torch.Tensor | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    device: torch.device,
    dtype: torch.dtype,
    cur_cum_kl: float,
    _out_metrics: dict[str, Any] | None = None,
) -> tuple[bool, float, float, str]:
    """Commit `cand` into `ckpt` iff held-out per-unit mean-ablation (when provided) AND
    cumulative fidelity against `orig` stay within budget (0 deepcopy!).

    Returns `(committed, new_cum_kl, new_cum_tail_kl, reject_reason)`.
    """
    T_v = int(x_val.shape[1])
    ab_zero = _zero_ablate_map(ckpt.remainder, cand.units, T_v, device, dtype)
    extra_inj: dict[tuple[int, str], torch.Tensor] = {}
    extra_post: list[tuple[list[int], SiteBridge]] = []
    sv_v: shrdlu.StreamVal | None = None
    if _is_post_draft(cand):
        if cand.draft_trig:
            extra_post = [(cand.draft_trig, br) for br in cand.bridges]
    else:
        if cand_feats_val is None and cand.bridges:
            extra_b = [] if ev_val_env is not None else [(c.name, c.expr) for c in ckpt.circuits if not _is_post_draft(c)]
            sv_v = dec_mod._eval_expr_on_env(
                ckpt.orig, cand.expr, x_val.detach().cpu(), extra_b,
                tokenizer=ckpt.tokenizer, encode_token=encode_token, initial_env=ev_val_env,
            )
            if sv_v is not None:
                cand_feats_val, _, _ = _stream_to_features(sv_v, ckpt.orig, max_one_hot=pcfg.max_discrete_table, expr=cand.expr)
        if cand_feats_val is not None:
            cf_f32 = cand_feats_val.astype(np.float32, copy=False)
            for br in cand.bridges:
                if cf_f32.shape[-1] != br.W.shape[0]:
                    continue
                Tq_b = 1 if (ckpt.orig.readout == "last" and br.layer == ckpt.orig.n_layers - 1) else T_v
                fv = cf_f32[:, -1:] if (Tq_b == 1 and cf_f32.shape[1] > 1) else cf_f32
                dt_b = torch.as_tensor(fv @ br.W.astype(np.float32, copy=False) + br.b.astype(np.float32, copy=False), device=device, dtype=dtype)
                kb = (br.layer, br.sublayer)
                extra_inj[kb] = dt_b if kb not in extra_inj else (extra_inj[kb] + dt_b)

    use_hidden_kl = (
        ckpt.orig.out >= 4096
        and orig_ent_val is not None
        and orig_expw_val is not None
        and prepared_rem is not None
    )

    cand_out = ckpt.run_hybrid(
        x_val, device=device, dtype=dtype, logits_only=True, return_hidden=use_hidden_kl,
        prepared_rem=prepared_rem, ablate=ab_zero, extra_inject=extra_inj or None,
        extra_post_draft=extra_post or None,
        max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
        chunk_size=pcfg.chunk_size, base_segments=base_val_segments,
        max_resume_layer=max_resume_layer,
    ).logits

    # Check cumulative budget FIRST so rejected candidates skip the second `lg_mean` forward pass!
    cum_r2: float | None = None
    if use_hidden_kl:
        assert orig_ent_val is not None and orig_expw_val is not None and prepared_rem is not None
        cum_kl, cum_tail_kl = _kl_tail_hidden(
            orig_ent_val, orig_expw_val, cand_out, prepared_rem.reads, pos_mask_val,
        )
    elif ckpt.orig.out == 1:
        cum_r2 = _scalar_r2(orig_logits_val, cand_out, pos_mask_val)
        cum_kl = max(0.0, 1.0 - cum_r2)
        cum_tail_kl = cum_kl
    else:
        cum_kl, cum_tail_kl = _kl_tail(
            orig_logits_val, cand_out, pos_mask_val, base_lse=orig_lse_val,
        )
    if ckpt.orig.out == 1:
        assert cum_r2 is not None
        cum_ok = cum_r2 >= pcfg.min_cum_r2
    else:
        cum_ok = (
            cum_kl <= pcfg.max_cum_kl
            and cum_tail_kl <= pcfg.max_cum_tail_kl
            and (cum_kl - cur_cum_kl) <= pcfg.max_step_kl_inc
        )
    if not cum_ok:
        return False, cur_cum_kl, cum_tail_kl, "cum_budget"

    # Per-unit held-out mean-ablation gate: symbolic bridge must strictly beat replacing
    # `cand.units` by their constant train mean on held-out inputs (globally AND on active tokens)!
    has_hyb_ref = (
        (use_hidden_kl and hyb_ent_val is not None and hyb_expw_val is not None)
        or (not use_hidden_kl and hyb_logits_val is not None)
    )
    if (mean_inject is not None or mean_post_draft is not None) and has_hyb_ref:
        mean_out = ckpt.run_hybrid(
            x_val, device=device, dtype=dtype, logits_only=True, return_hidden=use_hidden_kl,
            prepared_rem=prepared_rem, ablate=ab_zero, extra_inject=mean_inject,
            extra_post_draft=mean_post_draft,
            max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
            chunk_size=pcfg.chunk_size, base_segments=base_val_segments,
            max_resume_layer=max_resume_layer,
        ).logits
        beats_ma, kl_sym, kl_mean = _check_mean_ablate_beat(
            cand_out, mean_out,
            use_hidden_kl=use_hidden_kl,
            prepared_rem=prepared_rem,
            pos_mask_val=pos_mask_val,
            active_mask_val=active_mask_val,
            hyb_logits_val=hyb_logits_val,
            hyb_lse_val=hyb_lse_val,
            hyb_ent_val=hyb_ent_val,
            hyb_expw_val=hyb_expw_val,
        )
        cand.local_kl = round(kl_sym, 6)
        cand.ctrl_kl = round(kl_mean, 6)
        if not beats_ma:
            return False, cur_cum_kl, cum_tail_kl, "mean_ablate"

    touched = _zero_units_inplace(ckpt.remainder, cand.units)
    ckpt.invalidate_remainder_units()
    _refresh_prep_rem_layers(prepared_rem, ckpt.remainder, cand.units, touched)
    target_c, was_merged = ckpt.commit_circuit(cand)
    if ev_val_env is not None and sv_v is not None and not was_merged:
        ev_val_env[target_c.name] = sv_v
    if _out_metrics is not None:
        _out_metrics["cum_kl"] = cum_kl
        _out_metrics["cum_tail_kl"] = cum_tail_kl
        if cum_r2 is not None:
            _out_metrics["cum_r2"] = cum_r2
        _out_metrics["cand_out"] = cand_out
        _out_metrics["committed_name"] = target_c.name
        _out_metrics["was_merged"] = was_merged
    return True, cum_kl, cum_tail_kl, "ok"


def _build_ckpt_seed_streams_and_inject(
    ckpt: DecompileCheckpoint,
    x: torch.Tensor,
    *,
    max_one_hot: int = 64,
    encode_token: Callable[[str], list[int]] | None = None,
) -> tuple[dict[str, dec_mod.LedgerStream], dict[tuple[int, str], torch.Tensor]]:
    """Evaluate all committed `ckpt.circuits` once on `x` and return:
      - `seed_streams`: external `LedgerStream`s carrying symbolic streams + bridge write directions
      - `inject_resid`: exact `[B, T, d]` residual injection map for `decompile(ckpt.remainder, ...)`
    """
    if not ckpt.circuits:
        return {}, {}
    B, T = int(x.shape[0]), int(x.shape[1])
    prog = ckpt.build_program(simplify=False, seq_len=T)
    ev = _eval_bindings_env(prog, x.detach().cpu(), encode_token=encode_token)
    seed_streams: dict[str, dec_mod.LedgerStream] = {}
    inject_resid: dict[tuple[int, str], torch.Tensor] = {}

    for c in ckpt.circuits:
        if _is_post_draft(c):
            continue
        sv = ev.env.get(c.name)
        if not isinstance(sv, shrdlu.StreamVal) or sv.data.ndim != 2:
            continue
        feats, _, _ = _stream_to_features(sv, ckpt.orig, max_one_hot=max_one_hot, expr=c.expr)
        w_dir: np.ndarray | None = None
        max_l = -1
        sub_l = "attn"
        for br in c.bridges:
            if feats.shape[-1] != br.W.shape[0]:
                continue
            delta_np = feats @ br.W.astype(np.float64) + br.b.astype(np.float64)
            dt_t = torch.as_tensor(delta_np, dtype=torch.float32)
            key = (br.layer, br.sublayer)
            inject_resid[key] = dt_t if key not in inject_resid else (inject_resid[key] + dt_t)
            if br.layer >= max_l:
                max_l = br.layer
                sub_l = br.sublayer
            # Dominant residual write direction of this circuit's bridge
            w_row = br.W[0].astype(np.float64) if br.W.shape[0] == 1 else np.mean(br.W.astype(np.float64), axis=0)
            w_dir = w_row if w_dir is None else (w_dir + w_row)
        sym_np = sv.data.detach().float().cpu().numpy().astype(np.float64)
        seed_streams[c.name] = dec_mod.LedgerStream(
            name=c.name,
            kind=sv.kind,
            expr=c.expr,
            delta=np.zeros((B, T, 1), dtype=np.float32),
            sym=sym_np,
            units=list(c.units),
            bank_dof=c.bank_dof,
            expr_dof=c.expr_dof,
            causal_kl=c.local_kl,
            control_kl=c.ctrl_kl,
            subspace_r2=c.subspace_r2,
            layer=max_l,
            sublayer=sub_l,
            notes=c.gloss or c.name,
            write_dir=w_dir,
            external=True,
        )
    return seed_streams, inject_resid


@dataclass
class _PeelCache:
    """Cross-band reusable state threaded through `peel_step` by `peel_loop` & `peel_with_probes`."""

    orig_logits_val: torch.Tensor | None = None
    orig_lse_val: torch.Tensor | None = None
    orig_ent_val: torch.Tensor | None = None
    orig_expw_val: torch.Tensor | None = None
    prep_rem: interp.PreparedListing | None = None
    cached_rs_lenses: lens.RSLenses | None = None
    cached_relp: tuple[dict[str, np.ndarray], list[dict[str, Any]]] | None = None
    cached_hyb_run: interp.Run | None = None
    hyb_guard_run: interp.Run | None = None
    hyb_guard_logits: torch.Tensor | None = None
    cur_fid: dict[str, Any] | None = None
    shared_io: dict[str, Any] = field(default_factory=dict)
    ev_val_env: dict[str, Any] | None = None
    ev_val_n_circuits: int = -1
    failed_unit_sets: set[frozenset[str]] = field(default_factory=set)


def peel_step(
    ckpt: DecompileCheckpoint,
    x: torch.Tensor,
    *,
    cfg: PeelConfig | None = None,
    decompile_cfg: dec_mod.DecompileConfig | None = None,
    pos_mask: torch.Tensor | None = None,
    layer_range: tuple[int, int] | None = None,
    x_eval_guard: torch.Tensor | None = None,
    stream_stats: Any | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    _cache: _PeelCache | None = None,
) -> dict[str, Any]:
    """Run ONE incremental Ghidra-style peeling round on `ckpt`, committing verified circuits.

    Pass `layer_range=(lo, hi)` to restrict lifting and hotspot discovery to one layer band
    (used by bottom-up `peel_loop`). Pass `x_eval_guard` (e.g. held-out general prose when
    discovering circuits on a targeted probe batch `x`) so every commit must preserve cumulative
    fidelity on BOTH `x[vs:]` AND `x_eval_guard`!
    """
    t0 = time.perf_counter()
    tok_id_eff, decode_token, encode_token = dec_mod._resolve_tokenizer_io(
        tokenizer if tokenizer is not None else ckpt.tokenizer, decode_token, encode_token
    )
    if tok_id_eff and ckpt.tokenizer is None:
        ckpt.tokenizer = tok_id_eff
    use_str_p = bool(ckpt.tokenizer and decode_token is not None)
    pcfg = _resolve_peel_cfg(cfg, ckpt.orig)
    dev, dt = resolve_eval_device_dtype(device or pcfg.device, dtype or pcfg.dtype, fallback_device=x.device, work_size=x.numel() * ckpt.orig.d)
    B, T = x.shape
    vs = B // 2
    x_val_local = x[vs:]
    use_guard = x_eval_guard is not None and x_eval_guard.shape[1] == T
    # Combine local held-out split with optional general-prose guard batch for cumulative checks!
    if use_guard:
        assert x_eval_guard is not None
        x_val = torch.cat([x_val_local, x_eval_guard.to(x_val_local.device)], dim=0)
        pm_val = None
    else:
        x_val = x_val_local
        pm_val = None if pos_mask is None else pos_mask[vs:]

    cache = _cache if _cache is not None else _PeelCache()
    if cache.prep_rem is None:
        cache.prep_rem = interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
    prep_rem = cache.prep_rem

    if cache.orig_logits_val is None:
        cache.orig_logits_val = _interpret_logits_chunked(
            ckpt.orig, x_val, chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
        )
    orig_logits_val = cache.orig_logits_val
    use_hidden_kl = ckpt.orig.out >= 4096
    if use_hidden_kl:
        if cache.orig_ent_val is None or cache.orig_expw_val is None:
            cache.orig_ent_val, cache.orig_expw_val = dec_mod._precompute_hidden_kl_ref(
                orig_logits_val, prep_rem.reads,
            )
    elif cache.orig_lse_val is None and orig_logits_val.shape[-1] > 1:
        cache.orig_lse_val = _precompute_lse(orig_logits_val)
    orig_lse_val = cache.orig_lse_val
    orig_ent_val = cache.orig_ent_val
    orig_expw_val = cache.orig_expw_val

    def _ensure_hyb_runs() -> tuple[
        interp.Run,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        list[tuple[int, int, interp.Run, int, int]],
    ]:
        if cache.cached_hyb_run is None:
            cache.cached_hyb_run = ckpt.run_hybrid(
                x, device=dev, dtype=dt, logits_only=False, prepared_rem=prep_rem,
                encode_token=encode_token, chunk_size=pcfg.chunk_size,
            )
        hyb_r = cache.cached_hyb_run
        n_loc = B - vs
        if use_guard:
            assert x_eval_guard is not None
            if cache.hyb_guard_run is None or cache.hyb_guard_logits is None:
                cache.hyb_guard_run = ckpt.run_hybrid(
                    x_eval_guard, device=dev, dtype=dt, logits_only=False, prepared_rem=prep_rem,
                    encode_token=encode_token, chunk_size=pcfg.chunk_size,
                )
                cache.hyb_guard_logits = cache.hyb_guard_run.logits
            n_g = int(x_eval_guard.shape[0])
            hyb_val_lg = torch.cat(
                [hyb_r.logits[vs:].to(cache.hyb_guard_logits.device), cache.hyb_guard_logits], dim=0
            )
            val_segs = [(0, n_loc, hyb_r, vs, B), (n_loc, n_loc + n_g, cache.hyb_guard_run, 0, n_g)]
        else:
            hyb_val_lg = hyb_r.logits[vs:]
            val_segs = [(0, n_loc, hyb_r, vs, B)]
        if use_hidden_kl:
            hent, hexpw = dec_mod._precompute_hidden_kl_ref(hyb_val_lg, prep_rem.reads)
            hlse = None
        else:
            hlse = _precompute_lse(hyb_val_lg)
            hent, hexpw = None, None
        return hyb_r, hyb_val_lg, hlse, hent, hexpw, val_segs

    def _ensure_ev_val_env() -> dict[str, Any]:
        if cache.ev_val_env is None or cache.ev_val_n_circuits != len(ckpt.circuits):
            ev_v = _eval_bindings_env(
                ckpt.build_program(simplify=False, seq_len=T), x_val.detach().cpu(), encode_token=encode_token
            )
            cache.ev_val_env = ev_v.env
            cache.ev_val_n_circuits = len(ckpt.circuits)
        return cache.ev_val_env

    hyb_t1: interp.Run | None = None
    hyb_logits_val_cur: torch.Tensor | None = None
    hyb_hidden_val_cur: torch.Tensor | None = None
    hyb_lse_val_cur: torch.Tensor | None = None
    hyb_ent_val_cur: torch.Tensor | None = None
    hyb_expw_val_cur: torch.Tensor | None = None
    cur_val_segs: list[tuple[int, int, interp.Run, int, int]] | None = None

    if cache.cur_fid is None:
        hyb_t1, hyb_logits_val_cur, hyb_lse_val_cur, hyb_ent_val_cur, hyb_expw_val_cur, cur_val_segs = _ensure_hyb_runs()
        cache.cur_fid = ckpt.eval_cumulative_fidelity(
            x_val, orig_logits=orig_logits_val, orig_lse=orig_lse_val,
            orig_ent=orig_ent_val, orig_expw=orig_expw_val,
            hyb_logits=hyb_logits_val_cur, pos_mask=pm_val, device=dev, dtype=dt,
            prepared_rem=prep_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
        )
    cur_fid = cache.cur_fid
    cur_kl = float(cur_fid["cum_kl"])
    committed: list[str] = []
    last_commit_fid: tuple[float, float, float | None] | None = None
    tier1_rejected_r2 = 0
    tier1_rejected_mean_ablate = 0
    tier1_rejected_budget = 0

    dcfg_base = copy.copy(decompile_cfg) if decompile_cfg is not None else dec_mod.DecompileConfig(device=dev, dtype=dt, chunk_size=pcfg.chunk_size)
    dcfg_base.chunk_size = pcfg.chunk_size
    if layer_range is not None or ckpt.round_idx > 0:
        dcfg_base.verify_subcircuit = False
        dcfg_base.eval_symbolic = False

    def _ensure_relp(lst_for_relp: asm.Listing) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
        if cache.cached_relp is None:
            relp_b = min(vs, max(2, int(pcfg.chunk_size)))
            x_relp_d = x[:relp_b].to(dev)
            pm_relp_d = None if pos_mask is None else pos_mask[:relp_b].to(dev)
            ub = {
                "ov": max(dcfg_base.top_k_ov_units, pcfg.top_k_ov_units),
                "mlp": max(dcfg_base.top_k_mlp_units, pcfg.top_k_mlp_units),
                "q": max(dcfg_base.top_k_qk_units, 48),
                "k": max(dcfg_base.top_k_qk_units, 48),
                "alpha": max(dcfg_base.top_k_ctrl_units, 16),
                "beta": max(dcfg_base.top_k_ctrl_units, 16),
            }
            ug_g, r_sc = unit_graph.trace_listing(
                lst_for_relp,
                x_relp_d,
                scalar=(ckpt.orig.out == 1),
                min_edge=min(dcfg_base.min_relp_edge, pcfg.min_relp_edge),
                unit_budget=ub,
                pos_mask=pm_relp_d,
                dtype=dt,
                device=dev,
                return_scores=True,
                signed=True,
                prepared=prep_rem,
                trace_bgdn_route=(not bool(ckpt.rep_graph)),
            )
            cache.cached_relp = (r_sc, ug_g["edges"])
        return cache.cached_relp

    # --- Tier 1: Mechanistic lifting on `ckpt.remainder` (runs in Session 1 AND Session 2+!) ---
    if pcfg.use_mechanistic and ckpt.remainder_units > 0:
        dcfg = dcfg_base
        target_lst = ckpt.remainder
        relp_sc_t1: dict[str, np.ndarray] | None = None
        ug_ed_t1: list[dict[str, Any]] | None = None
        if dcfg.trace_edges and target_lst.n_layers >= 1:
            relp_sc_t1, ug_ed_t1 = _ensure_relp(target_lst)
        if dcfg.fit_rs_lens and target_lst.n_layers >= 1 and cache.cached_rs_lenses is None:
            cache.cached_rs_lenses = lens.fit_rs_lenses(
                target_lst,
                x[:vs].to(dev),
                device=dev,
                dtype=dt,
                skip_first=min(4, max(0, T // 8)) if T >= 16 else 0,
                max_docs=min(vs, 16),
                max_seq=min(T, 128),
            )
        seed_streams_t1, inject_t1 = _build_ckpt_seed_streams_and_inject(
            ckpt, x, max_one_hot=pcfg.max_discrete_table, encode_token=encode_token,
        )
        # Ensure `cached_hyb_run` ONCE before `decompile()` and thread it directly (0 duplicate forward pass!)
        if hyb_t1 is None:
            hyb_t1, hyb_logits_val_cur, hyb_lse_val_cur, hyb_ent_val_cur, hyb_expw_val_cur, cur_val_segs = _ensure_hyb_runs()
        scan_all_band = bool(
            pcfg.scan_all_band_units
            and layer_range is not None
            and (layer_range[1] - layer_range[0]) <= 2
        )
        dres = dec_mod.decompile(
            target_lst, x, pos_mask=pos_mask, decode_token=decode_token, encode_token=encode_token,
            tokenizer=(tokenizer if tokenizer is not None else ckpt.tokenizer),
            layer_range=layer_range,
            seed_streams=seed_streams_t1 or None,
            inject_resid=inject_t1 or None,
            relp_scores=relp_sc_t1,
            ug_edges=ug_ed_t1,
            rs_lenses=cache.cached_rs_lenses,
            prepared=prep_rem,
            base_run=hyb_t1,
            base_logits_tr=hyb_t1.logits[:vs],
            base_logits_val=hyb_t1.logits[vs:],
            shared_io=cache.shared_io,
            stream_stats=stream_stats,
            scan_all_band_units=scan_all_band,
            config=dcfg, device=dev, dtype=dt,
        )
        if not ckpt.rep_graph:
            ckpt.rep_graph = dres.rep_graph

        # If Round 0 Ledger fully solved the model with 0 holes and high accuracy, commit directly!
        ledger_ok_thresh = pcfg.min_cum_r2 if ckpt.orig.out == 1 else 0.95
        if layer_range is None and ckpt.round_idx == 0 and not ckpt.circuits and dres.hole_fraction == 0.0 and dres.eval_agree is not None and dres.eval_agree >= ledger_ok_thresh:
            for form in dres.program.body[:-1]:
                if isinstance(form, list) and len(form) == 3 and form[0] in ("define", "define-rep"):
                    nm = str(form[1])
                    pv_match = next((p for p in dres.provenance if p.get("name") == nm), None)
                    u_list = [str(u) for u in (pv_match.get("units", []) if pv_match else [])]
                    target_f, _ = ckpt.commit_circuit(
                        PeeledCircuit(
                            name=nm, kind=str(pv_match.get("kind", "ledger")) if pv_match else "ledger",
                            expr=form[2], def_head=str(form[0]), units=u_list, bridges=[],
                            bank_dof=int(pv_match.get("bank_dof", 1)) if pv_match else 1,
                            expr_dof=shrdlu.expr_dof(form[2]), round_added=1, source="mechanistic",
                            gloss=str(pv_match.get("notes", "")) if pv_match else "",
                        )
                    )
                    committed.append(target_f.name)
            ckpt.final_expr = copy.deepcopy(dres.program.body[-1])
            ckpt.remainder = _zero_units_in_listing(ckpt.remainder, unit_graph.active_units(ckpt.remainder))
            ckpt.round_idx = 1
            cache.prep_rem = None
            cache.cached_relp = None
            cache.cached_hyb_run = None
            cache.hyb_guard_run = None
            cache.hyb_guard_logits = None
            cache.ev_val_env = None
            rec = ckpt.eval_cumulative_fidelity(
                x_val, orig_logits=orig_logits_val, orig_lse=orig_lse_val,
                pos_mask=pm_val, device=dev, dtype=dt, chunk_size=pcfg.chunk_size,
            )
            rec["cum_kl"] = 0.0
            rec["cum_tail_kl"] = 0.0
            if ckpt.orig.out == 1:
                rec["cum_r2"] = round(float(dres.eval_agree), 4)
            rec["committed"] = committed
            rec["source"] = "mechanistic-full"
            rec["elapsed_s"] = round(time.perf_counter() - t0, 3)
            cache.cur_fid = rec
            ckpt.history.append(rec)
            return rec

        # Partial mechanistic lift on `ckpt.remainder` (Session 1 AND Session 2+!):
        # Pass 1: Pure linear-algebra bridge fitting + optional co-firing ensemble recruitment
        # Pass 2: Greedy unit-disjoint selection + dependency-safe batched commit & bisection!
        ev_seed = _eval_bindings_env(
            dres.program, x.detach().cpu(),
            prepend_bindings=[(c.def_head, c.name, c.expr) for c in ckpt.circuits if not _is_post_draft(c)],
            encode_token=encode_token,
        )
        def_expr_by_name = {
            str(f[1]): (str(f[0]), f[2])
            for f in dres.program.body[:-1]
            if isinstance(f, list) and len(f) == 3 and f[0] in ("define", "define-rep")
        }

        def _extract_combine_rules(form_c: Any) -> list[Any]:
            out_cr: list[Any] = []
            if isinstance(form_c, list) and form_c and form_c[0] == "combine":
                for r in form_c[1:]:
                    if isinstance(r, list) and r and r[0] in ("boost", "suppress", "copy"):
                        out_cr.append(copy.deepcopy(r))
            return out_cr

        seed_combine_cands: list[Any] = []
        if "draft" in def_expr_by_name:
            seed_combine_cands.extend(_extract_combine_rules(def_expr_by_name["draft"][1]))
        else:
            seed_combine_cands.extend(_extract_combine_rules(dres.program.body[-1]))

        def _rename_ref(form_x: Any, old_nm: str, new_nm: str) -> Any:
            if old_nm == new_nm:
                return copy.deepcopy(form_x)
            if isinstance(form_x, str):
                return new_nm if form_x == old_nm else form_x
            if isinstance(form_x, list):
                return [_rename_ref(z, old_nm, new_nm) for z in form_x]
            return copy.deepcopy(form_x)

        rules_by_ref: dict[str, list[Any]] = {}
        for r in seed_combine_cands:
            refs_r: set[str] = set()
            shrdlu_opt._collect_free_refs(r, refs_r)
            if "draft" in refs_r:
                continue
            for ref_nm in refs_r - {"in", "out", "x", "pos", "n", "uniform"}:
                rules_by_ref.setdefault(ref_nm, []).append(r)

        _builtins = {"in", "out", "x", "pos", "n", "uniform"}
        used_nms = {c.name for c in ckpt.circuits} | {"in", "out", "x", "pos", "n", "lg", "draft", "uniform"}
        assigned_nms = set(used_nms)
        orig_to_assigned: dict[str, str] = {}
        f_cap_t1 = min(pcfg.max_bridge_features, max(2, (vs * T) // 16))
        x_cpu_full = x.detach().cpu()
        in_only_env = {"in": ev_seed.env["in"]} if "in" in ev_seed.env else None
        peeled_init = ckpt.peeled_units

        def _fit_t1_bridges(
            unit_list: list[str],
            feats_arr: np.ndarray,
            f_kind_s: str,
            f_dom_s: int | None,
            *,
            min_r2: float | None = None,
        ) -> tuple[list[SiteBridge], dict[tuple[int, str], torch.Tensor], float, torch.Tensor | None]:
            by_site: dict[tuple[int, str], list[str]] = {}
            for u_s in unit_list:
                st = _unit_site(u_s)
                if st is not None:
                    by_site.setdefault(st, []).append(u_s)
            if not by_site:
                return [], {}, 0.0, None
            d_m = ckpt.orig.d
            ridge = 1e-4
            first_sl, first_sub = next(iter(by_site))
            first_act = hyb_t1.layers[first_sl]["ov" if first_sub == "attn" else "mlp"]
            use_gpu = first_act.device.type != "cpu"

            brs: list[SiteBridge] = []
            mi_map: dict[tuple[int, str], torch.Tensor] = {}

            if use_gpu:
                dev_g = first_act.device
                acc_dt = torch.float64 if dev_g.type == "cuda" else torch.float32
                va_sse_t = torch.zeros((), device=dev_g, dtype=acc_dt)
                va_sst_t = torch.zeros((), device=dev_g, dtype=acc_dt)
                gpu_sites: list[tuple[int, str, int, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = []
                feats_g_cache: dict[int, torch.Tensor] = {}
                for (sl, ssub), s_units in sorted(by_site.items()):
                    delta_t = _bank_delta_from_run_tensor(ckpt.remainder, hyb_t1, s_units, sl, ssub, prep=prep_rem)
                    if delta_t.device != dev_g:
                        delta_t = delta_t.to(dev_g)
                    Tq_s = int(delta_t.shape[1])
                    f_t = feats_g_cache.get(Tq_s)
                    if f_t is None:
                        f_s = feats_arr[:, -1:] if (Tq_s == 1 and feats_arr.shape[1] > 1) else feats_arr
                        f_t = torch.as_tensor(np.ascontiguousarray(f_s, dtype=np.float32), device=dev_g)
                        feats_g_cache[Tq_s] = f_t
                    F_dim = int(f_t.shape[-1])
                    X_tr_t = f_t[:vs].reshape(-1, F_dim)
                    Y_tr_t = delta_t[:vs].reshape(-1, d_m)
                    X_va_t = f_t[vs:].reshape(-1, F_dim)
                    Y_va_t = delta_t[vs:].reshape(-1, d_m)
                    ones_tr = torch.ones((int(X_tr_t.shape[0]), 1), device=dev_g, dtype=torch.float32)
                    Xa_t = torch.cat([X_tr_t, ones_tr], dim=1)
                    if dev_g.type == "cuda":
                        G_t = (Xa_t.T @ Xa_t).to(torch.float64)
                        RHS_t = (Xa_t.T @ Y_tr_t).to(torch.float64)
                        rd = torch.full((F_dim + 1,), ridge, device=dev_g, dtype=torch.float64)
                        rd[-1] = ridge * 0.001
                        G_t = G_t + torch.diag(rd)
                        W_aug_t = torch.linalg.solve(G_t, RHS_t).to(torch.float32)
                    else:
                        G_np = (Xa_t.T @ Xa_t).cpu().numpy().astype(np.float64)
                        RHS_np = (Xa_t.T @ Y_tr_t).cpu().numpy().astype(np.float64)
                        G_np[np.diag_indices(F_dim + 1)] += ridge
                        G_np[-1, -1] -= ridge * 0.999
                        W_aug_t = torch.as_tensor(np.linalg.solve(G_np, RHS_np).astype(np.float32), device=dev_g)
                    W_t = W_aug_t[:-1]
                    b_t = W_aug_t[-1]
                    Y_hat_va_t = X_va_t @ W_t + b_t
                    va_sse_t = va_sse_t + (Y_va_t - Y_hat_va_t).square().sum(dtype=acc_dt)
                    Y_va_mu = Y_va_t.mean(dim=0, keepdim=True)
                    va_sst_t = va_sst_t + (Y_va_t - Y_va_mu).square().sum(dtype=acc_dt)
                    mu_tr_t = Y_tr_t.mean(dim=0) if pcfg.tier1_beat_mean_ablate else None
                    delta_va_t = delta_t[vs:] if (pcfg.tier1_beat_mean_ablate and Tq_s == T) else None
                    gpu_sites.append((sl, ssub, Tq_s, W_t, b_t, mu_tr_t, delta_va_t))
                sse_val, sst_val = torch.stack([va_sse_t, va_sst_t]).cpu().tolist()
                r2_v = 1.0 - float(sse_val) / max(float(sst_val), 1e-12) if float(sst_val) > 1e-12 else 0.0
                if min_r2 is not None and r2_v < min_r2:
                    return [], {}, r2_v, None
                unit_act_g: torch.Tensor | None = None
                for sl, ssub, Tq_s, W_t, b_t, mu_tr_t, delta_va_t in gpu_sites:
                    W_b = W_t.detach().cpu().numpy().astype(np.float32, copy=False)
                    b_b = b_t.detach().cpu().numpy().astype(np.float32, copy=False)
                    brs.append(SiteBridge(layer=sl, sublayer=ssub, feat_kind=f_kind_s, domain=f_dom_s, W=W_b, b=b_b))
                    if pcfg.tier1_beat_mean_ablate and mu_tr_t is not None:
                        mi_map[(sl, ssub)] = mu_tr_t.reshape(1, 1, d_m).to(device=dev, dtype=dt)
                        if delta_va_t is not None:
                            dev_n = torch.linalg.vector_norm(delta_va_t - mu_tr_t.reshape(1, 1, d_m), dim=-1)
                            thr_n = dev_n.reshape(-1).median() + 0.5 * dev_n.std(correction=0).clamp_min(1e-6)
                            um_s = dev_n > thr_n
                            unit_act_g = um_s if unit_act_g is None else (unit_act_g | um_s)
                unit_act_t: torch.Tensor | None = None
                if unit_act_g is not None:
                    if use_guard and int(x_val.shape[0]) > int(unit_act_g.shape[0]):
                        pad_u = torch.zeros(
                            (int(x_val.shape[0]) - int(unit_act_g.shape[0]), int(unit_act_g.shape[1])),
                            dtype=torch.bool, device=unit_act_g.device,
                        )
                        unit_act_g = torch.cat([unit_act_g, pad_u], dim=0)
                    if bool(unit_act_g.any().item()):
                        unit_act_t = unit_act_g
                return brs, mi_map, r2_v, unit_act_t

            va_sse = 0.0
            va_sst = 0.0
            cpu_sites: list[tuple[int, str, int, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]] = []
            for (sl, ssub), s_units in sorted(by_site.items()):
                delta_s = _bank_delta_from_run(ckpt.remainder, hyb_t1, s_units, sl, ssub, prep=prep_rem)
                Tq_s = delta_s.shape[1]
                f_s = feats_arr[:, -1:] if (Tq_s == 1 and feats_arr.shape[1] > 1) else feats_arr
                X_tr_s = f_s[:vs].reshape(-1, f_s.shape[-1])
                Y_tr_s = delta_s[:vs].reshape(-1, d_m)
                X_va_s = f_s[vs:].reshape(-1, f_s.shape[-1])
                Y_va_s = delta_s[vs:].reshape(-1, d_m)
                W_b, b_b = _fit_bridge(X_tr_s, Y_tr_s)
                Y_hat_va = X_va_s @ W_b.astype(np.float64) + b_b.astype(np.float64)
                va_sse += float(np.sum((Y_va_s - Y_hat_va) ** 2))
                va_sst += float(np.sum((Y_va_s - Y_va_s.mean(axis=0, keepdims=True)) ** 2))
                mu_tr_s = Y_tr_s.mean(axis=0, dtype=np.float64) if pcfg.tier1_beat_mean_ablate else None
                delta_va_s = delta_s[vs:] if (pcfg.tier1_beat_mean_ablate and Tq_s == T) else None
                cpu_sites.append((sl, ssub, Tq_s, W_b, b_b, mu_tr_s, delta_va_s))
            r2_v = 1.0 - va_sse / max(va_sst, 1e-12) if va_sst > 1e-12 else 0.0
            if min_r2 is not None and r2_v < min_r2:
                return [], {}, r2_v, None
            unit_act_np: np.ndarray | None = None
            for sl, ssub, Tq_s, W_b, b_b, mu_tr_s, delta_va_s in cpu_sites:
                brs.append(SiteBridge(layer=sl, sublayer=ssub, feat_kind=f_kind_s, domain=f_dom_s, W=W_b, b=b_b))
                if pcfg.tier1_beat_mean_ablate and mu_tr_s is not None:
                    mi_map[(sl, ssub)] = torch.as_tensor(
                        mu_tr_s.astype(np.float32).reshape(1, 1, d_m), device=dev, dtype=dt
                    )
                    if delta_va_s is not None:
                        dev_n = np.linalg.norm(delta_va_s - mu_tr_s.reshape(1, 1, d_m), axis=-1)
                        thr_n = float(np.median(dev_n)) + 0.5 * max(float(np.std(dev_n)), 1e-6)
                        um_s = dev_n > thr_n
                        unit_act_np = um_s if unit_act_np is None else (unit_act_np | um_s)
            unit_act_t = None
            if unit_act_np is not None:
                if use_guard and int(x_val.shape[0]) > unit_act_np.shape[0]:
                    pad_u = np.zeros((int(x_val.shape[0]) - unit_act_np.shape[0], unit_act_np.shape[1]), dtype=bool)
                    unit_act_np = np.concatenate([unit_act_np, pad_u], axis=0)
                if bool(unit_act_np.any()):
                    unit_act_t = torch.as_tensor(unit_act_np, dtype=torch.bool)
            return brs, mi_map, r2_v, unit_act_t

        def _fit_r_refine_bridge(
            unit_list: list[str],
            draft_trig: list[int],
            *,
            min_r2: float | None = None,
        ) -> tuple[
            list[SiteBridge],
            list[tuple[list[int], SiteBridge]],
            float,
            np.ndarray | None,
            torch.Tensor | None,
        ]:
            """Fit a post-draft `r-refine` bridge in post-final-norm output hidden space via `R_l`."""
            if not draft_trig or ckpt.orig.out <= 1 or "output" not in hyb_t1.resid:
                return [], [], 0.0, None, None
            by_site: dict[tuple[int, str], list[str]] = {}
            for u_s in unit_list:
                st = _unit_site(u_s)
                if st is not None:
                    by_site.setdefault(st, []).append(u_s)
            if not by_site:
                return [], [], 0.0, None, None

            d_m = ckpt.orig.d
            r_out_t = hyb_t1.resid["output"]
            if ckpt.orig.readout == "last" and int(r_out_t.shape[1]) > 1:
                r_out_t = r_out_t[:, -1:]
            Tq_o = int(r_out_t.shape[1])
            r_out_d = r_out_t.detach().to(device=dev, dtype=torch.float32)

            delta_r_out: torch.Tensor | None = None
            rs_l = cache.cached_rs_lenses
            for (sl, ssub), s_units in sorted(by_site.items()):
                ds_t = _bank_delta_from_run_tensor(ckpt.remainder, hyb_t1, s_units, sl, ssub, prep=prep_rem)
                if int(ds_t.shape[1]) > Tq_o:
                    ds_t = ds_t[:, -1:]
                ds_d = ds_t.to(device=dev, dtype=torch.float32)
                if rs_l is not None and 0 <= sl < rs_l.R_mlp.shape[0]:
                    R_mat = rs_l.R_attn[sl] if ssub == "attn" else rs_l.R_mlp[sl]
                    R_t = torch.as_tensor(np.ascontiguousarray(R_mat, dtype=np.float32), device=dev)
                    dr_s = ds_d @ R_t.T
                elif ckpt.remainder.routing_block_size > 0:
                    K_br = ckpt.remainder.routing_block_size
                    n_banks = 1 + (ckpt.remainder.n_layers + K_br - 1) // K_br
                    b_idx_s = 1 + sl // K_br
                    if ckpt.remainder.readout_router is not None:
                        rb_np = np.asarray(ckpt.remainder.readout_router[1], dtype=np.float64)
                        ew = np.exp(rb_np - rb_np.max())
                        w_b = float((ew / np.maximum(ew.sum(), 1e-12))[min(b_idx_s, len(ew) - 1)])
                    else:
                        w_b = 1.0 / float(max(1, n_banks))
                    dr_s = ds_d * w_b
                else:
                    dr_s = ds_d
                delta_r_out = dr_s if delta_r_out is None else (delta_r_out + dr_s)
            if delta_r_out is None:
                return [], [], 0.0, None, None

            nr_with = F.rms_norm(r_out_d, (d_m,), None, asm.EPS)
            nr_draft = F.rms_norm(r_out_d - delta_r_out, (d_m,), None, asm.EPS)
            delta_hid = (nr_with - nr_draft).cpu().numpy().astype(np.float64)  # [B, Tq_o, d]

            W_U_r = prep_rem.reads if prep_rem is not None else torch.as_tensor(np.ascontiguousarray(ckpt.remainder.reads), device=dev, dtype=dt)
            draft_top1 = _draft_top1_from_hidden(nr_draft.to(dtype=W_U_r.dtype), W_U_r)
            feats_pd = _isin_tensor(draft_top1, draft_trig).float().cpu().numpy().astype(np.float64)  # [B, Tq_o, 1]

            X_tr_s = feats_pd[:vs].reshape(-1, 1)
            Y_tr_s = delta_hid[:vs].reshape(-1, d_m)
            X_va_s = feats_pd[vs:].reshape(-1, 1)
            Y_va_s = delta_hid[vs:].reshape(-1, d_m)
            if float(np.var(X_tr_s)) < 1e-10 or float(np.var(Y_va_s)) < 1e-12:
                return [], [], 0.0, feats_pd, None

            W_p, b_p = _fit_bridge(X_tr_s, Y_tr_s)
            Y_hat_va = X_va_s @ W_p.astype(np.float64) + b_p.astype(np.float64)
            r2_v = dec_mod._r2_multi(Y_va_s, Y_hat_va)
            if min_r2 is not None and r2_v < min_r2:
                return [], [], r2_v, feats_pd, None

            br_post = SiteBridge(
                layer=max(0, ckpt.orig.n_layers - 1),
                sublayer="output",
                feat_kind="scalar",
                domain=2,
                W=W_p,
                b=b_p,
            )
            mean_pd: list[tuple[list[int], SiteBridge]] = []
            unit_act_t: torch.Tensor | None = None
            if pcfg.tier1_beat_mean_ablate:
                mu_tr_s = Y_tr_s.mean(axis=0, dtype=np.float64)
                mean_br = SiteBridge(
                    layer=max(0, ckpt.orig.n_layers - 1),
                    sublayer="output",
                    feat_kind="scalar",
                    domain=2,
                    W=np.zeros((1, d_m), dtype=np.float32),
                    b=mu_tr_s.astype(np.float32),
                )
                mean_pd.append(([], mean_br))
                if Tq_o == T:
                    dev_n = np.linalg.norm(delta_hid[vs:] - mu_tr_s.reshape(1, 1, d_m), axis=-1)
                    thr_n = float(np.median(dev_n)) + 0.5 * max(float(np.std(dev_n)), 1e-6)
                    um_np = dev_n > thr_n
                    if use_guard and int(x_val.shape[0]) > um_np.shape[0]:
                        pad_u = np.zeros((int(x_val.shape[0]) - um_np.shape[0], um_np.shape[1]), dtype=bool)
                        um_np = np.concatenate([um_np, pad_u], axis=0)
                    if bool(um_np.any()):
                        unit_act_t = torch.as_tensor(um_np, dtype=torch.bool)
            return [br_post], mean_pd, r2_v, feats_pd, unit_act_t

        raw_t1_cands: list[_Tier1Candidate] = []
        can_recruit = bool(pcfg.recruit_ensembles and hasattr(dec_mod, "recruit_units_for_features"))

        for pv in dres.provenance:
            if pv.get("is_hole") or pv.get("kind") == "dead":
                continue
            seed_u = [str(u).rstrip("+-") for u in pv.get("units", []) if _unit_site(str(u)) is not None]
            seed_u = [u for u in seed_u if u not in peeled_init]
            if layer_range is not None:
                lo_l, hi_l = layer_range
                seed_u = [u for u in seed_u if (st := _unit_site(u)) is not None and lo_l <= st[0] < hi_l]
            if not seed_u:
                continue

            nm_orig = str(pv["name"])
            kind_pv = str(pv.get("kind", "circuit"))

            # First-class post-draft `r-refine` peeling (`R->R` draft refinement)
            if kind_pv == "r-refine":
                meta_pv = pv.get("metrics", {}) or {}
                draft_trig = [int(t) for t in (meta_pv.get("draft_trig") or [])]
                if not draft_trig:
                    continue
                pv_rule = pv.get("combine_rule")
                if not (isinstance(pv_rule, list) and pv_rule and pv_rule[0] in ("boost", "suppress", "copy")):
                    targets_r = [int(t) for t in (meta_pv.get("targets") or [])]
                    pol_r = str(meta_pv.get("pol") or "boost")
                    if not targets_r:
                        continue
                    cond_r = dec_mod._in_set_expr(
                        "out", draft_trig,
                        use_str=use_str_p, decode_token=decode_token, encode_token=encode_token,
                    )
                    tgt_lits = [
                        dec_mod._tok_lit(t, use_str=use_str_p, decode_token=decode_token, encode_token=encode_token)
                        for t in targets_r
                    ]
                    tgt_r = ["out", tgt_lits[0] if len(tgt_lits) == 1 else tgt_lits]
                    pv_rule = [pol_r, cond_r, tgt_r, 1.0]
                r_own = _normalize_refine_rule(copy.deepcopy(pv_rule))
                refs_pd: set[str] = set()
                shrdlu_opt._collect_free_refs(r_own, refs_pd)
                avail_pd = used_nms | set(orig_to_assigned.keys()) | set(orig_to_assigned.values())
                if not (refs_pd <= (avail_pd | _builtins | {"draft", "out"})):
                    continue
                for r_ref_n in list(refs_pd):
                    if r_ref_n in orig_to_assigned and orig_to_assigned[r_ref_n] != r_ref_n:
                        r_own = _rename_ref(r_own, r_ref_n, orig_to_assigned[r_ref_n])
                deps_pd = {orig_to_assigned.get(r_n, r_n) for r_n in refs_pd} - (_builtins | {"draft", "out"})
                br_pd, mean_pd, r2_pd, feats_pd, ua_pd = _fit_r_refine_bridge(
                    seed_u, draft_trig, min_r2=pcfg.min_tier1_r2,
                )
                if not br_pd or feats_pd is None or r2_pd < pcfg.min_tier1_r2:
                    tier1_rejected_r2 += 1
                    continue

                act_mask_pd: torch.Tensor | None = None
                if pcfg.tier1_beat_mean_ablate:
                    m_pd = feats_pd[vs:, :, 0] > 0.5
                    if use_guard and int(x_val.shape[0]) > m_pd.shape[0]:
                        pad_m = np.zeros((int(x_val.shape[0]) - m_pd.shape[0], m_pd.shape[1]), dtype=bool)
                        m_pd = np.concatenate([m_pd, pad_m], axis=0)
                    if bool(m_pd.any()):
                        act_mask_pd = torch.as_tensor(m_pd, dtype=torch.bool)

                nm = nm_orig
                if nm in assigned_nms:
                    idx_n = 2
                    while f"{nm_orig}-r{idx_n}" in assigned_nms:
                        idx_n += 1
                    nm = f"{nm_orig}-r{idx_n}"
                assigned_nms.add(nm)
                orig_to_assigned[nm_orig] = nm
                base_gloss = str(pv.get("gloss") or pv.get("notes", ""))
                cand_pd = PeeledCircuit(
                    name=nm, kind="r-refine", expr=r_own, def_head="define",
                    units=list(seed_u), bridges=br_pd,
                    bank_dof=int(pv.get("bank_dof", _units_dof(ckpt.remainder, seed_u))),
                    expr_dof=int(pv.get("expr_dof", shrdlu.expr_dof(r_own))),
                    round_added=ckpt.round_idx + 1, source="mechanistic",
                    local_kl=float(pv.get("causal_kl") or pv.get("ablate_kl") or 0.0),
                    ctrl_kl=float(pv.get("control_kl") or 0.0),
                    subspace_r2=round(float(r2_pd), 4),
                    gloss=base_gloss,
                    combine_rules=[r_own],
                    draft_trig=draft_trig,
                )
                raw_t1_cands.append(
                    _Tier1Candidate(
                        cand=cand_pd, nm_orig=nm_orig, feats_all=feats_pd,
                        feats_val=None, mean_inj=None,
                        mean_post_draft=(mean_pd if pcfg.tier1_beat_mean_ablate else None),
                        active_mask_val=act_mask_pd, r2_va=float(r2_pd), deps=set(deps_pd),
                        unit_active_mask_val=ua_pd,
                    )
                )
                continue

            def_h = "define-rep"
            ex_c: Any = None
            sv: shrdlu.StreamVal | None = None
            deps_c: set[str] = set()

            if nm_orig in def_expr_by_name and nm_orig in ev_seed.env:
                def_h, ex_c = def_expr_by_name[nm_orig]
                refs_ex: set[str] = set()
                shrdlu_opt._collect_free_refs(ex_c, refs_ex)
                avail_nms = used_nms | set(orig_to_assigned.keys()) | set(orig_to_assigned.values())
                if not (refs_ex <= (avail_nms | _builtins)):
                    continue
                for r_ref_n in list(refs_ex):
                    if r_ref_n in orig_to_assigned and orig_to_assigned[r_ref_n] != r_ref_n:
                        ex_c = _rename_ref(ex_c, r_ref_n, orig_to_assigned[r_ref_n])
                deps_c = {orig_to_assigned.get(r_n, r_n) for r_n in refs_ex} - _builtins
                sv_raw = ev_seed.env[nm_orig]
                if isinstance(sv_raw, shrdlu.StreamVal):
                    sv = sv_raw
            elif kind_pv in ("mlp-rule", "coop-rule"):
                meta_pv = pv.get("metrics", {}) or {}
                trig_ids = meta_pv.get("trig") or ([meta_pv["trigger_tok"]] if "trigger_tok" in meta_pv else None)
                if trig_ids:
                    ex_c = dec_mod._in_set_expr(
                        "in", [int(t) for t in trig_ids],
                        use_str=use_str_p, decode_token=decode_token, encode_token=encode_token,
                    )
                    sv = dec_mod._eval_expr_on_env(
                        ckpt.orig, ex_c, x_cpu_full, [],
                        tokenizer=ckpt.tokenizer, encode_token=encode_token, initial_env=in_only_env,
                    )

            if ex_c is None or sv is None:
                continue

            feats, f_kind, f_dom = _stream_to_features(sv, ckpt.orig, max_one_hot=pcfg.max_discrete_table, expr=ex_c)
            if f_kind == "embed" or feats.shape[-1] > f_cap_t1:
                continue

            # Fit seed bridge first; skip redundant recruitment when `decompile.py` already recruited
            # or when seed units fail `min_tier1_r2`!
            already_recruited = bool(pv.get("recruited") or (pv.get("metrics") or {}).get("recruited"))
            ov_mlp_u = list(seed_u)
            seed_br, seed_mi, seed_r2, seed_ua = _fit_t1_bridges(
                seed_u, feats, f_kind, f_dom, min_r2=pcfg.min_tier1_r2,
            )
            if seed_r2 < pcfg.min_tier1_r2:
                tier1_rejected_r2 += 1
                continue

            bridges, mean_inj_t1, r2_va_t1, unit_act_va = seed_br, seed_mi, seed_r2, seed_ua
            recruited_extra = False
            seed_fb_tuple: tuple[list[SiteBridge], dict[tuple[int, str], torch.Tensor], float, torch.Tensor | None] | None = None

            if not already_recruited and can_recruit and len(seed_u) < pcfg.max_ensemble_units:
                layer_counts: dict[int, int] = {}
                for u_s in seed_u:
                    st_s = _unit_site(u_s)
                    if st_s is not None:
                        layer_counts[st_s[0]] = layer_counts.get(st_s[0], 0) + 1
                if layer_counts:
                    l_c = max(layer_counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                    seed_lc = [u_s for u_s in seed_u if (st_s := _unit_site(u_s)) is not None and st_s[0] == l_c]
                    Tq_lc = 1 if (ckpt.orig.readout == "last" and l_c == ckpt.orig.n_layers - 1) else T
                    feats_lc = feats[:, -1:] if (Tq_lc == 1 and feats.shape[1] > 1) else feats
                    rec_raw = dec_mod.recruit_units_for_features(
                        ckpt.remainder,
                        hyb_t1,
                        l_c,
                        feats_lc[:vs],
                        feats_lc[vs:],
                        vs,
                        seed_lc,
                        peeled_init,
                        min_r2_tr=pcfg.recruit_min_r2_tr,
                        min_r2_va=pcfg.recruit_min_r2_va,
                        max_units=pcfg.max_ensemble_units,
                        device=dev,
                    )
                    seen_ru = set(ov_mlp_u)
                    for ru in rec_raw:
                        ru_s = str(ru).rstrip("+-")
                        st_r = _unit_site(ru_s)
                        if st_r is None or ru_s in seen_ru or ru_s in peeled_init:
                            continue
                        if layer_range is not None and not (layer_range[0] <= st_r[0] < layer_range[1]):
                            continue
                        ov_mlp_u.append(ru_s)
                        seen_ru.add(ru_s)
                        if len(ov_mlp_u) >= pcfg.max_ensemble_units:
                            break
                    if len(ov_mlp_u) > len(seed_u):
                        rec_br, rec_mi, rec_r2, rec_ua = _fit_t1_bridges(
                            ov_mlp_u, feats, f_kind, f_dom, min_r2=pcfg.min_tier1_r2,
                        )
                        if rec_r2 >= pcfg.min_tier1_r2:
                            recruited_extra = True
                            bridges, mean_inj_t1, r2_va_t1, unit_act_va = rec_br, rec_mi, rec_r2, rec_ua
                            seed_fb_tuple = (seed_br, seed_mi, seed_r2, seed_ua)
                        else:
                            # Expanded ensemble failed held-out R^2 -> fall back cleanly to already-fitted `seed_u`!
                            ov_mlp_u = list(seed_u)

            # Active positions on held-out split (where this symbolic predicate/feature actually fires)
            act_mask_va: torch.Tensor | None = None
            if pcfg.tier1_beat_mean_ablate:
                f_va_0 = feats[vs:]
                if f_va_0.shape[-1] == 1:
                    f0 = f_va_0[..., 0]
                    med0 = float(np.median(f0))
                    m_np = np.abs(f0 - med0) > 0.25 * max(float(np.std(f0)), 1e-3)
                else:
                    mu_f = f_va_0.mean(axis=(0, 1), keepdims=True)
                    m_np = np.linalg.norm(f_va_0 - mu_f, axis=-1) > 0.25
                if use_guard and int(x_val.shape[0]) > m_np.shape[0]:
                    pad_m = np.zeros((int(x_val.shape[0]) - m_np.shape[0], m_np.shape[1]), dtype=bool)
                    m_np = np.concatenate([m_np, pad_m], axis=0)
                if bool(m_np.any()):
                    act_mask_va = torch.as_tensor(m_np, dtype=torch.bool)

            nm = nm_orig
            if nm in assigned_nms:
                idx_n = 2
                while f"{nm_orig}-r{idx_n}" in assigned_nms:
                    idx_n += 1
                nm = f"{nm_orig}-r{idx_n}"
            assigned_nms.add(nm)
            orig_to_assigned[nm_orig] = nm

            # Bind readout `combine` rules strictly to THIS `PeeledCircuit` so rejected circuits
            # never leak orphan rules and multi-sweep peeling never emits duplicate rules!
            cand_rules: list[Any] = []
            pv_rule = pv.get("combine_rule")
            if isinstance(pv_rule, list) and pv_rule and pv_rule[0] in ("boost", "suppress", "copy"):
                r_own = copy.deepcopy(pv_rule)
                if r_own[0] in ("boost", "suppress") and len(r_own) >= 3:
                    r_own[1] = nm
                elif r_own[0] == "copy" and len(r_own) >= 2:
                    r_own[1] = nm
                cand_rules.append(r_own)
            else:
                for r_ref in rules_by_ref.get(nm_orig, ()):
                    cand_rules.append(_rename_ref(r_ref, nm_orig, nm))

            base_gloss = str(pv.get("gloss") or pv.get("notes", ""))
            cand = PeeledCircuit(
                name=nm, kind=kind_pv, expr=ex_c, def_head=def_h,
                units=ov_mlp_u, bridges=bridges,
                bank_dof=(_units_dof(ckpt.remainder, ov_mlp_u) if recruited_extra else int(pv.get("bank_dof", _units_dof(ckpt.remainder, ov_mlp_u)))),
                expr_dof=int(pv.get("expr_dof", shrdlu.expr_dof(ex_c))),
                round_added=ckpt.round_idx + 1, source="mechanistic",
                local_kl=float(pv.get("causal_kl") or pv.get("ablate_kl") or 0.0),
                ctrl_kl=float(pv.get("control_kl") or 0.0),
                subspace_r2=round(float(r2_va_t1), 4),
                gloss=base_gloss,
                combine_rules=cand_rules,
            )
            fb_item: _Tier1Candidate | None = None
            if seed_fb_tuple is not None:
                fb_br, fb_mi, fb_r2, fb_ua = seed_fb_tuple
                fb_cand = PeeledCircuit(
                    name=nm, kind=kind_pv, expr=ex_c, def_head=def_h,
                    units=list(seed_u), bridges=fb_br,
                    bank_dof=int(pv.get("bank_dof", _units_dof(ckpt.remainder, seed_u))),
                    expr_dof=int(pv.get("expr_dof", shrdlu.expr_dof(ex_c))),
                    round_added=ckpt.round_idx + 1, source="mechanistic",
                    local_kl=float(pv.get("causal_kl") or pv.get("ablate_kl") or 0.0),
                    ctrl_kl=float(pv.get("control_kl") or 0.0),
                    subspace_r2=round(float(fb_r2), 4),
                    gloss=base_gloss,
                    combine_rules=cand_rules,
                )
                fb_item = _Tier1Candidate(
                    cand=fb_cand, nm_orig=nm_orig, feats_all=feats,
                    feats_val=(feats[vs:] if not use_guard else None),
                    mean_inj=(fb_mi if pcfg.tier1_beat_mean_ablate else None),
                    active_mask_val=act_mask_va, r2_va=float(fb_r2), deps=set(deps_c),
                    unit_active_mask_val=fb_ua,
                )
            raw_t1_cands.append(
                _Tier1Candidate(
                    cand=cand, nm_orig=nm_orig, feats_all=feats,
                    feats_val=(feats[vs:] if not use_guard else None),
                    mean_inj=(mean_inj_t1 if pcfg.tier1_beat_mean_ablate else None),
                    active_mask_val=act_mask_va, r2_va=float(r2_va_t1), deps=set(deps_c),
                    unit_active_mask_val=unit_act_va,
                    seed_fallback=fb_item,
                )
            )

        # Greedy unit-disjoint selection sorted by sharpness-weighted `(len(units) * r2_va^2, r2_va)`!
        raw_t1_cands.sort(key=lambda it: (-(len(it.cand.units) * (it.r2_va ** 2)), -it.r2_va))
        disjoint_sel: list[_Tier1Candidate] = []
        selected_units: set[str] = set()
        for it in raw_t1_cands:
            u_set = set(it.cand.units)
            chosen_it: _Tier1Candidate | None = None
            if not (u_set & selected_units):
                chosen_it = it
            elif it.seed_fallback is not None and not (set(it.seed_fallback.cand.units) & selected_units):
                trimmed_u = [u for u in it.cand.units if u not in selected_units]
                if len(trimmed_u) > len(it.seed_fallback.cand.units):
                    f_kind_t = it.cand.bridges[0].feat_kind if it.cand.bridges else "scalar"
                    f_dom_t = it.cand.bridges[0].domain if it.cand.bridges else None
                    tr_br, tr_mi, tr_r2, tr_ua = _fit_t1_bridges(
                        trimmed_u, it.feats_all, f_kind_t, f_dom_t, min_r2=pcfg.min_tier1_r2,
                    )
                    if tr_r2 >= pcfg.min_tier1_r2:
                        tr_cand = copy.copy(it.cand)
                        tr_cand.units = trimmed_u
                        tr_cand.bridges = tr_br
                        tr_cand.bank_dof = _units_dof(ckpt.remainder, trimmed_u)
                        tr_cand.subspace_r2 = round(float(tr_r2), 4)
                        chosen_it = _Tier1Candidate(
                            cand=tr_cand, nm_orig=it.nm_orig, feats_all=it.feats_all,
                            feats_val=it.feats_val,
                            mean_inj=(tr_mi if pcfg.tier1_beat_mean_ablate else None),
                            active_mask_val=it.active_mask_val, r2_va=float(tr_r2),
                            deps=set(it.deps), unit_active_mask_val=tr_ua,
                            seed_fallback=it.seed_fallback,
                        )
                    else:
                        chosen_it = it.seed_fallback
                else:
                    chosen_it = it.seed_fallback
            if chosen_it is not None:
                disjoint_sel.append(chosen_it)
                selected_units.update(chosen_it.cand.units)

        # Priority-preserving topological order so intra-pass expression references always commit parents first!
        base_committed_nms = {c.name for c in ckpt.circuits}
        rem_pool = list(disjoint_sel)
        while True:
            live_nms = base_committed_nms | {it.cand.name for it in rem_pool}
            nxt_pool = [it for it in rem_pool if it.deps <= live_nms]
            if len(nxt_pool) == len(rem_pool):
                break
            rem_pool = nxt_pool
        ordered_t1: list[_Tier1Candidate] = []
        sat_nms = set(base_committed_nms)
        rem_pool.sort(key=lambda it: (-(len(it.cand.units) * (it.r2_va ** 2)), -it.r2_va))
        while rem_pool:
            pick_i: int | None = None
            for idx_p, it in enumerate(rem_pool):
                if it.deps <= sat_nms:
                    pick_i = idx_p
                    break
            if pick_i is None:
                break
            chosen_o = rem_pool.pop(pick_i)
            ordered_t1.append(chosen_o)
            sat_nms.add(chosen_o.cand.name)

        # Batched disjoint-circuit commit & recursive bisection!
        b_state = _CommitBatchState(
            cur_kl=cur_kl,
            last_commit_fid=last_commit_fid,
            hyb_logits_val_cur=hyb_logits_val_cur,
            hyb_hidden_val_cur=hyb_hidden_val_cur,
            hyb_lse_val_cur=hyb_lse_val_cur,
            hyb_ent_val_cur=hyb_ent_val_cur,
            hyb_expw_val_cur=hyb_expw_val_cur,
            hyb_ref_stale=False,
            band_dirty_layer=None,
            used_nms=used_nms,
            committed=committed,
        )
        batch_cap = max(1, int(pcfg.commit_batch_size))
        idx_o = 0
        while idx_o < len(ordered_t1) and len(b_state.committed) < pcfg.max_commits_per_step:
            if ckpt.orig.out > 1 and (pcfg.max_cum_kl - b_state.cur_kl) < 1e-6:
                break
            committed_now = {c.name for c in ckpt.circuits}
            rem_budget = pcfg.max_commits_per_step - len(b_state.committed)
            lim_b = min(batch_cap, rem_budget)
            chunk_b: list[_Tier1Candidate] = []
            chunk_nms: set[str] = set()
            while idx_o < len(ordered_t1) and len(chunk_b) < lim_b:
                it_o = ordered_t1[idx_o]
                if b_state.name_redirects and (it_o.deps & b_state.name_redirects.keys()):
                    it_o.cand.expr = shrdlu_opt._rename_expr(it_o.cand.expr, b_state.name_redirects)
                    if it_o.seed_fallback is not None:
                        it_o.seed_fallback.cand.expr = shrdlu_opt._rename_expr(
                            it_o.seed_fallback.cand.expr, b_state.name_redirects
                        )
                    it_o.deps = {b_state.name_redirects.get(d_n, d_n) for d_n in it_o.deps}
                if it_o.deps & chunk_nms:
                    # Intra-batch dependency -> close current batch so parent commits first!
                    break
                if not (it_o.deps <= committed_now):
                    # Parent failed to commit in an earlier batch -> skip dependent child cleanly.
                    idx_o += 1
                    continue
                chunk_b.append(it_o)
                chunk_nms.add(it_o.cand.name)
                idx_o += 1
            if not chunk_b:
                break
            _commit_circuits_batched(
                ckpt, chunk_b, b_state, x_val, orig_logits_val, pcfg,
                use_guard=use_guard, use_hidden_kl=use_hidden_kl,
                pos_mask_val=pm_val, prepared_rem=prep_rem,
                orig_lse_val=orig_lse_val,
                orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
                base_val_segments=cur_val_segs, ensure_ev_val_env=_ensure_ev_val_env,
                cache=cache, encode_token=encode_token, device=dev, dtype=dt,
            )

        cur_kl = b_state.cur_kl
        last_commit_fid = b_state.last_commit_fid
        hyb_logits_val_cur = b_state.hyb_logits_val_cur
        hyb_hidden_val_cur = b_state.hyb_hidden_val_cur
        hyb_lse_val_cur = b_state.hyb_lse_val_cur
        hyb_ent_val_cur = b_state.hyb_ent_val_cur
        hyb_expw_val_cur = b_state.hyb_expw_val_cur
        t1_committed = b_state.t1_committed
        tier1_rejected_mean_ablate += b_state.rejected_mean_ablate
        tier1_rejected_budget += b_state.rejected_budget

        # Invalidate cached full hybrid runs ONCE after the Tier-1 loop finishes if anything committed!
        # (So Tier 2 refreshes at most once and ONLY if Tier 2 actually runs.)
        if t1_committed > 0:
            cache.cached_hyb_run = None
            cache.hyb_guard_run = None
            cache.hyb_guard_logits = None
            cur_val_segs = None

        # NOTE: Do NOT invalidate `cache.cached_relp` between Tier 1 & Tier 2 of the SAME band!
        # (`find_hotspots` already excludes `ckpt.peeled_units`, and end-of-band invalidates if committed.)

    # --- Tier 2: Residual RelP Hotspot Discovery + Bounded Circuit-Aware Search ---
    if (
        pcfg.use_search
        and ckpt.remainder_units > 0
        and len(committed) < pcfg.max_commits_per_step
        and (ckpt.orig.out == 1 or (pcfg.max_cum_kl - cur_kl) >= 1e-4)
    ):
        hyb_cached, hyb_logits_val_cur, hyb_lse_val_cur, hyb_ent_val_cur, hyb_expw_val_cur, cur_val_segs = _ensure_hyb_runs()
        ev_cached = _eval_bindings_env(ckpt.build_program(simplify=False, seq_len=T), x.detach().cpu(), encode_token=encode_token)
        relp_sc_t2, ug_ed_t2 = _ensure_relp(ckpt.remainder)
        hotspots, _ = find_hotspots(
            ckpt, x[:vs], cfg=pcfg, hyb_run_tr=hyb_cached,
            pos_mask=(None if pos_mask is None else pos_mask[:vs]),
            layer_range=layer_range,
            relp_scores=relp_sc_t2, ug_edges=ug_ed_t2,
            device=dev, dtype=dt,
        )
        n_loc = B - vs
        orig_loc = orig_logits_val[:n_loc] if use_guard else orig_logits_val
        orig_lse_loc = orig_lse_val[:n_loc] if (use_guard and orig_lse_val is not None) else orig_lse_val
        orig_ent_loc = orig_ent_val[:n_loc] if (use_guard and orig_ent_val is not None) else orig_ent_val
        orig_expw_loc = orig_expw_val[:n_loc] if (use_guard and orig_expw_val is not None) else orig_expw_val
        cur_cum_kl_loc = (
            _kl_tail(orig_loc, hyb_cached.logits[vs:], None if pos_mask is None else pos_mask[vs:],
                     base_lse=orig_lse_loc)[0]
            if use_guard
            else cur_kl
        )
        hyb_lse_loc = hyb_lse_val_cur[:n_loc] if (use_guard and hyb_lse_val_cur is not None) else hyb_lse_val_cur
        hyb_ent_loc = hyb_ent_val_cur[:n_loc] if (use_guard and hyb_ent_val_cur is not None) else hyb_ent_val_cur
        hyb_expw_loc = hyb_expw_val_cur[:n_loc] if (use_guard and hyb_expw_val_cur is not None) else hyb_expw_val_cur

        for hs in hotspots:
            if len(committed) >= pcfg.max_commits_per_step or (ckpt.orig.out > 1 and (pcfg.max_cum_kl - cur_kl) < 1e-4):
                break
            peeled_now = ckpt.peeled_units
            if any(u in peeled_now for u in hs.units):
                continue
            hs_key = frozenset(hs.units)
            if hs_key in cache.failed_unit_sets:
                continue
            s_met: dict[str, Any] = {}
            cand = bounded_circuit_search(
                ckpt, hs, x, cfg=pcfg, hyb_run=hyb_cached, base_ev=ev_cached, prepared_rem=prep_rem,
                orig_logits_val=orig_loc, orig_lse_val=orig_lse_loc,
                orig_ent_val=orig_ent_loc, orig_expw_val=orig_expw_loc,
                hyb_lse_val=hyb_lse_loc,
                hyb_ent_val=hyb_ent_loc, hyb_expw_val=hyb_expw_loc,
                cur_cum_kl=cur_cum_kl_loc,
                base_val_segments=[(0, n_loc, hyb_cached, vs, B)],
                pos_mask=pos_mask,
                decode_token=decode_token, encode_token=encode_token, device=dev, dtype=dt,
                _out_metrics=s_met,
            )
            if cand is None:
                cache.failed_unit_sets.add(hs_key)
                continue

            if not use_guard and "cum_kl" in s_met:
                # `bounded_circuit_search` ALREADY verified `cum_ok` on exact `x[vs:] == x_val`!
                touched_t2 = _zero_units_inplace(ckpt.remainder, cand.units)
                ckpt.invalidate_remainder_units()
                _refresh_prep_rem_layers(prep_rem, ckpt.remainder, cand.units, touched_t2)
                target_t2, _ = ckpt.commit_circuit(cand)
                committed_nm = target_t2.name
                cur_kl = float(s_met["cum_kl"])
                last_commit_fid = (
                    cur_kl,
                    float(s_met["cum_tail_kl"]),
                    (float(s_met["cum_r2"]) if "cum_r2" in s_met else None),
                )
                ok = True
            else:
                ev_v_env = _ensure_ev_val_env()
                c_met2: dict[str, Any] = {}
                ok, cur_kl, _, _ = _commit_circuit_if_cum_ok(
                    ckpt, cand, x_val, orig_logits_val, pcfg,
                    pos_mask_val=pm_val, prepared_rem=prep_rem, ev_val_env=ev_v_env,
                    orig_lse_val=orig_lse_val,
                    orig_ent_val=orig_ent_val, orig_expw_val=orig_expw_val,
                    base_val_segments=cur_val_segs,
                    encode_token=encode_token, device=dev, dtype=dt, cur_cum_kl=cur_kl,
                    _out_metrics=c_met2,
                )
                committed_nm = str(c_met2.get("committed_name", cand.name))
                if ok:
                    cache.ev_val_n_circuits = len(ckpt.circuits)
                    last_commit_fid = (
                        float(c_met2["cum_kl"]),
                        float(c_met2["cum_tail_kl"]),
                        (float(c_met2["cum_r2"]) if "cum_r2" in c_met2 else None),
                    )
            if ok:
                committed.append(committed_nm)
                cache.cached_hyb_run = None
                cache.hyb_guard_run = None
                cache.hyb_guard_logits = None
                cache.failed_unit_sets.clear()
                if len(committed) < pcfg.max_commits_per_step and (ckpt.orig.out == 1 or (pcfg.max_cum_kl - cur_kl) >= 1e-4):
                    hyb_cached, hyb_logits_val_cur, hyb_lse_val_cur, hyb_ent_val_cur, hyb_expw_val_cur, cur_val_segs = _ensure_hyb_runs()
                    ev_cached = _eval_bindings_env(ckpt.build_program(simplify=False, seq_len=T), x.detach().cpu(), encode_token=encode_token)
                    cur_cum_kl_loc = (
                        _kl_tail(orig_loc, hyb_cached.logits[vs:], None if pos_mask is None else pos_mask[vs:],
                                 base_lse=orig_lse_loc)[0]
                        if use_guard
                        else cur_kl
                    )
                    hyb_lse_loc = hyb_lse_val_cur[:n_loc] if (use_guard and hyb_lse_val_cur is not None) else hyb_lse_val_cur
                    hyb_ent_loc = hyb_ent_val_cur[:n_loc] if (use_guard and hyb_ent_val_cur is not None) else hyb_ent_val_cur
                    hyb_expw_loc = hyb_expw_val_cur[:n_loc] if (use_guard and hyb_expw_val_cur is not None) else hyb_expw_val_cur
            else:
                cache.failed_unit_sets.add(hs_key)

    ckpt.round_idx += 1
    if committed:
        cache.cached_relp = None
        if last_commit_fid is not None:
            mkl_f, tkl_f, r2_f = last_commit_fid
            prog_f = ckpt.build_program(simplify=True)
            rec = {
                "round": ckpt.round_idx,
                "n_circuits": len(ckpt.circuits),
                "simplified_removed_units": ckpt.simplified_removed_units,
                "live_after_simplify_units": ckpt.live_after_simplify_units,
                "peeled_units": len(ckpt.peeled_units),
                "remainder_units": ckpt.remainder_units,
                "total_units": ckpt._total_orig_units,
                "peeled_fraction": ckpt.peeled_fraction,
                "peeled_of_orig": ckpt.peeled_of_orig,
                "explained_fraction": ckpt.explained_fraction,
                "hole_fraction": ckpt.hole_fraction,
                "cum_kl": round(mkl_f, 5),
                "cum_tail_kl": round(tkl_f, 5),
                "program_dof": shrdlu.program_dof(prog_f),
            }
            if r2_f is not None:
                rec["cum_r2"] = round(r2_f, 4)
        else:
            rec = ckpt.eval_cumulative_fidelity(
                x_val, orig_logits=orig_logits_val, orig_lse=orig_lse_val,
                orig_ent=orig_ent_val, orig_expw=orig_expw_val,
                pos_mask=pm_val, device=dev, dtype=dt,
                prepared_rem=prep_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
            )
        cache.cur_fid = dict(rec)
    else:
        rec = dict(cur_fid)
        rec["round"] = ckpt.round_idx
        rec["simplified_removed_units"] = ckpt.simplified_removed_units
        rec["live_after_simplify_units"] = ckpt.live_after_simplify_units
        rec["peeled_units"] = len(ckpt.peeled_units)
        rec["remainder_units"] = ckpt.remainder_units
        rec["peeled_fraction"] = ckpt.peeled_fraction
        rec["peeled_of_orig"] = ckpt.peeled_of_orig
        rec["explained_fraction"] = ckpt.explained_fraction
        rec["hole_fraction"] = ckpt.hole_fraction
        cache.cur_fid = dict(rec)
    rec["committed"] = committed
    rec["layer_range"] = list(layer_range) if layer_range is not None else None
    rec["tier1_rejected_r2"] = tier1_rejected_r2
    rec["tier1_rejected_mean_ablate"] = tier1_rejected_mean_ablate
    rec["tier1_rejected_budget"] = tier1_rejected_budget
    rec["elapsed_s"] = round(time.perf_counter() - t0, 3)
    ckpt.history.append(rec)
    return rec


def peel_loop(
    ckpt: DecompileCheckpoint,
    x: torch.Tensor,
    *,
    cfg: PeelConfig | None = None,
    decompile_cfg: dec_mod.DecompileConfig | None = None,
    layers_per_band: int = 4,
    max_outer_rounds: int = 2,
    max_passes_per_band: int = 1,
    simplify_every_n_bands: int | None = None,
    run_simplify_remainder: bool = False,
    x_stream: torch.Tensor | None = None,
    pos_mask: torch.Tensor | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Bottom-up, layer-stratified decompile–simplify loop modeled on `simplify.py`.

    Runs mandatory tight initial simplification on `ckpt.remainder` (keeping `ckpt.orig` untouched
    and accounting for `simplified_removed_units` separately from `peeled_units`), optionally mines
    a streaming corpus `x_stream` ONCE across all layers, and sweeps layer bands bottom-up so early
    representations are peeled and committed before downstream layers are lifted.
    """
    t0 = time.perf_counter()
    tok_id_eff, decode_token, encode_token = dec_mod._resolve_tokenizer_io(
        tokenizer if tokenizer is not None else ckpt.tokenizer, decode_token, encode_token
    )
    if tok_id_eff and ckpt.tokenizer is None:
        ckpt.tokenizer = tok_id_eff
    pcfg = _resolve_peel_cfg(cfg, ckpt.orig)
    dev, dt = resolve_eval_device_dtype(device or pcfg.device, dtype or pcfg.dtype, fallback_device=x.device, work_size=x.numel() * ckpt.orig.d)
    L = ckpt.orig.n_layers
    band = max(1, int(layers_per_band))
    bands = [(lo, min(L, lo + band)) for lo in range(0, L, band)]
    vs = max(1, int(x.shape[0]) // 2)
    sweep_logs: list[dict[str, Any]] = []
    tot_dead_ov = 0
    tot_dead_mlp = 0
    tot_dead_heads = 0

    simplify_initial_info: dict[str, Any] | None = None
    if pcfg.simplify_first and not ckpt.simplified_first_done:
        simplify_initial_info = ckpt.simplify_initial(x[:vs], cfg=pcfg, device=dev, dtype=dt)

    # Thread one cross-band cache across all bands and outer sweeps!
    loop_cache = _PeelCache()

    def _mine_stream() -> Any | None:
        if x_stream is None:
            return None
        if loop_cache.prep_rem is None:
            loop_cache.prep_rem = interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
        sm_mod = stream_mine
        if sm_mod is None:
            from . import stream_mine as sm_mod
        return sm_mod.mine_streaming_corpus(
            ckpt.remainder,
            x_stream,
            prepared=loop_cache.prep_rem,
            chunk_size=max(32, int(pcfg.chunk_size)),
            device=dev,
            dtype=dt,
        )

    stream_stats: Any | None = _mine_stream()

    def _tight_simplify_remainder() -> dict[str, Any]:
        before_u = ckpt.remainder_units
        x_cal = x[: min(vs, max(1, int(pcfg.chunk_size)))]
        s_res = simp_mod.simplify(
            ckpt.remainder,
            x_cal,
            max_kl=max(0.003, min(0.015, pcfg.max_step_kl_inc * 0.5)),
            max_tail_kl=max(0.02, min(0.10, pcfg.max_step_kl_inc * 2.0)),
            min_score=pcfg.simplify_min_score,
            scalar=(ckpt.orig.out == 1),
            sigfigs=None,
            max_rounds=1,
            prune_width=False,
            device=dev,
            dtype=dt,
        )
        old_rem = ckpt.remainder
        ckpt.remainder = s_res.listing
        ckpt._base_inject_cache.clear()
        fid_s = ckpt.eval_cumulative_fidelity(
            x[vs:],
            orig_logits=loop_cache.orig_logits_val,
            orig_lse=loop_cache.orig_lse_val,
            pos_mask=(None if pos_mask is None else pos_mask[vs:]),
            device=dev,
            dtype=dt,
            encode_token=encode_token,
            chunk_size=pcfg.chunk_size,
        )
        if ckpt.orig.out == 1:
            fid_ok = float(fid_s.get("cum_r2", 1.0 - fid_s["cum_kl"])) >= pcfg.min_cum_r2
        else:
            fid_ok = (
                fid_s["cum_kl"] <= pcfg.max_cum_kl
                and fid_s["cum_tail_kl"] <= pcfg.max_cum_tail_kl
            )
        if fid_ok:
            after_u = ckpt.remainder_units
            removed_u = max(0, before_u - after_u)
            ckpt.simplified_removed_units += removed_u
            fid_s["simplified_removed_units"] = ckpt.simplified_removed_units
            fid_s["live_after_simplify_units"] = ckpt.live_after_simplify_units
            fid_s["peeled_fraction"] = ckpt.peeled_fraction
            fid_s["peeled_of_orig"] = ckpt.peeled_of_orig
            fid_s["explained_fraction"] = ckpt.explained_fraction
            # Remainder weights changed globally -> refresh remainder-derived caches (keep orig_logits_val!)
            loop_cache.prep_rem = None
            loop_cache.orig_expw_val = None
            loop_cache.orig_ent_val = None
            loop_cache.cached_rs_lenses = None
            loop_cache.cached_relp = None
            loop_cache.cached_hyb_run = None
            loop_cache.hyb_guard_run = None
            loop_cache.hyb_guard_logits = None
            loop_cache.cur_fid = fid_s
            loop_cache.shared_io.clear()
            loop_cache.failed_unit_sets.clear()
            out_acc: dict[str, Any] = {
                "accepted": True,
                "raw_units": s_res.report["raw"]["units"],
                "simplified_units": s_res.report["simplified"]["units"],
                "removed_ov_mlp": removed_u,
                "kl": s_res.report.get("kl"),
                "tail_kl": s_res.report.get("tail_kl"),
                "cum_kl": fid_s["cum_kl"],
                "cum_tail_kl": fid_s["cum_tail_kl"],
            }
            if "cum_r2" in fid_s:
                out_acc["cum_r2"] = fid_s["cum_r2"]
            return out_acc
        ckpt.remainder = old_rem
        ckpt._base_inject_cache.clear()
        out_rej: dict[str, Any] = {
            "accepted": False,
            "raw_units": s_res.report["raw"]["units"],
            "simplified_units": s_res.report["simplified"]["units"],
            "removed_ov_mlp": 0,
            "kl": s_res.report.get("kl"),
            "tail_kl": s_res.report.get("tail_kl"),
            "rejected_cum_kl": fid_s["cum_kl"],
            "rejected_cum_tail_kl": fid_s["cum_tail_kl"],
        }
        if "cum_r2" in fid_s:
            out_rej["rejected_cum_r2"] = fid_s["cum_r2"]
        return out_rej

    n_passes = max(1, int(max_passes_per_band))
    simp_every = int(simplify_every_n_bands) if (simplify_every_n_bands is not None and simplify_every_n_bands > 0) else None
    x_val_general = x[vs:]
    use_hidden_kl_loop = ckpt.orig.out >= 4096

    for outer in range(max(1, int(max_outer_rounds))):
        outer_commits = 0
        band_recs: list[dict[str, Any]] = []
        mid_simplifies: list[dict[str, Any]] = []
        bands_since_simp = 0
        commits_since_simp = 0
        hit_budget = False
        for b_idx, (lo, hi) in enumerate(bands):
            if ckpt.remainder_units == 0:
                break
            band_cfg = _band_peel_cfg(pcfg, b_idx, len(bands))
            band_commits = 0
            band_hit_cap = False
            for pass_i in range(n_passes):
                if ckpt.remainder_units == 0:
                    break
                rec = peel_step(
                    ckpt, x, cfg=band_cfg, decompile_cfg=decompile_cfg,
                    pos_mask=pos_mask, layer_range=(lo, hi),
                    stream_stats=stream_stats,
                    decode_token=decode_token, encode_token=encode_token,
                    tokenizer=tokenizer, device=dev, dtype=dt,
                    _cache=loop_cache,
                )
                touched_p: set[int] = set()
                dead_info = prune_dead_remainder(ckpt.remainder, touched_out=touched_p)
                if touched_p:
                    ckpt.invalidate_remainder_units(invalidate_cache=True)
                if loop_cache.prep_rem is not None and touched_p:
                    np_p = loop_cache.prep_rem.with_layers(touched_p, ckpt.remainder, logits_only=False)
                    for tl in touched_p:
                        loop_cache.prep_rem.layers[tl] = np_p.layers[tl]
                tot_dead_ov += dead_info["dead_ov_channels"]
                tot_dead_mlp += dead_info["dead_mlp_units"]
                tot_dead_heads += dead_info["dead_heads"]
                rec["pruned_dead"] = dead_info
                rec["band_pass"] = pass_i + 1
                rec["band_max_cum_kl"] = round(float(band_cfg.max_cum_kl), 5)
                rec["band_max_cum_tail_kl"] = round(float(band_cfg.max_cum_tail_kl), 5)
                band_recs.append(rec)
                n_c = len(rec.get("committed", ()))
                band_commits += n_c
                outer_commits += n_c
                cur_rec_kl = float(rec.get("cum_kl", 0.0))
                if cur_rec_kl >= pcfg.max_cum_kl * 0.95:
                    hit_budget = True
                    band_hit_cap = True
                    break
                if cur_rec_kl >= band_cfg.max_cum_kl * 0.95:
                    band_hit_cap = True
                    break
                if n_c == 0:
                    break

            # Mechanism 2: Stratified rare-tail peeling on single-layer bands using cached general guard!
            if (
                (hi - lo) == 1
                and pcfg.peel_rare_tail
                and x_stream is not None
                and stream_stats is not None
                and ckpt.remainder_units > 0
                and not hit_budget
                and not band_hit_cap
            ):
                sm_mod = stream_mine
                if sm_mod is None:
                    from . import stream_mine as sm_mod
                build_rare_fn = getattr(sm_mod, "build_rare_unit_batches", None)
                if build_rare_fn is not None:
                    rare_batches = build_rare_fn(
                        x_stream,
                        stream_stats,
                        lo,
                        max_fire_rate=pcfg.rare_max_fire_rate,
                        batch_docs=min(64, int(x.shape[0])),
                        max_batches=pcfg.rare_max_batches,
                        seed=pcfg.seed + lo,
                    )
                    if rare_batches:
                        if loop_cache.prep_rem is None:
                            loop_cache.prep_rem = interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
                        if loop_cache.orig_logits_val is None:
                            loop_cache.orig_logits_val = _interpret_logits_chunked(
                                ckpt.orig, x_val_general, chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
                            )
                        if use_hidden_kl_loop:
                            if loop_cache.orig_ent_val is None or loop_cache.orig_expw_val is None:
                                loop_cache.orig_ent_val, loop_cache.orig_expw_val = dec_mod._precompute_hidden_kl_ref(
                                    loop_cache.orig_logits_val, loop_cache.prep_rem.reads,
                                )
                        elif loop_cache.orig_lse_val is None and loop_cache.orig_logits_val.shape[-1] > 1:
                            loop_cache.orig_lse_val = _precompute_lse(loop_cache.orig_logits_val)

                        orig_lg_g = loop_cache.orig_logits_val
                        orig_lse_g = loop_cache.orig_lse_val
                        orig_ent_g = loop_cache.orig_ent_val
                        orig_expw_g = loop_cache.orig_expw_val

                        for rb_idx, (rare_units, x_strat) in enumerate(rare_batches):
                            if ckpt.remainder_units == 0 or hit_budget or band_hit_cap:
                                break
                            if x_strat.ndim != 2 or int(x_strat.shape[0]) < 2:
                                continue
                            if rare_units and all(u in ckpt.peeled_units for u in rare_units):
                                continue
                            vs_s = int(x_strat.shape[0]) // 2
                            orig_s_val = _interpret_logits_chunked(
                                ckpt.orig, x_strat[vs_s:], chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
                            )
                            orig_lse_s: torch.Tensor | None = None
                            orig_ent_s: torch.Tensor | None = None
                            orig_expw_s: torch.Tensor | None = None
                            if use_hidden_kl_loop:
                                orig_ent_s, orig_expw_s = dec_mod._precompute_hidden_kl_ref(
                                    orig_s_val, loop_cache.prep_rem.reads,
                                )
                            elif orig_s_val.shape[-1] > 1:
                                orig_lse_s = _precompute_lse(orig_s_val)

                            if int(x_strat.shape[1]) == int(x_val_general.shape[1]):
                                rare_orig_val = torch.cat([orig_s_val.to(orig_lg_g.device), orig_lg_g], dim=0)
                                rare_lse_val = (
                                    torch.cat([orig_lse_s.to(orig_lse_g.device), orig_lse_g], dim=0)
                                    if (orig_lse_s is not None and orig_lse_g is not None)
                                    else None
                                )
                                rare_ent_val = (
                                    torch.cat([orig_ent_s.to(orig_ent_g.device), orig_ent_g], dim=0)
                                    if (orig_ent_s is not None and orig_ent_g is not None)
                                    else None
                                )
                                rare_expw_val = (
                                    torch.cat([orig_expw_s.to(orig_expw_g.device), orig_expw_g], dim=0)
                                    if (orig_expw_s is not None and orig_expw_g is not None)
                                    else None
                                )
                                x_guard_arg: torch.Tensor | None = x_val_general
                            else:
                                rare_orig_val = orig_s_val
                                rare_lse_val = orig_lse_s
                                rare_ent_val = orig_ent_s
                                rare_expw_val = orig_expw_s
                                x_guard_arg = None

                            rare_cache = _PeelCache(
                                orig_logits_val=rare_orig_val,
                                orig_lse_val=rare_lse_val,
                                orig_ent_val=rare_ent_val,
                                orig_expw_val=rare_expw_val,
                                prep_rem=loop_cache.prep_rem,
                                cached_rs_lenses=loop_cache.cached_rs_lenses,
                                hyb_guard_run=loop_cache.hyb_guard_run,
                                hyb_guard_logits=loop_cache.hyb_guard_logits,
                                shared_io=loop_cache.shared_io,
                            )
                            rec_r = peel_step(
                                ckpt, x_strat, cfg=band_cfg, decompile_cfg=decompile_cfg,
                                layer_range=(lo, hi), x_eval_guard=x_guard_arg,
                                stream_stats=stream_stats,
                                decode_token=decode_token, encode_token=encode_token,
                                tokenizer=tokenizer, device=dev, dtype=dt,
                                _cache=rare_cache,
                            )
                            loop_cache.prep_rem = rare_cache.prep_rem
                            if rare_cache.cached_rs_lenses is not None:
                                loop_cache.cached_rs_lenses = rare_cache.cached_rs_lenses
                            loop_cache.hyb_guard_run = rare_cache.hyb_guard_run
                            loop_cache.hyb_guard_logits = rare_cache.hyb_guard_logits

                            touched_r: set[int] = set()
                            dead_r = prune_dead_remainder(ckpt.remainder, touched_out=touched_r)
                            if touched_r:
                                ckpt.invalidate_remainder_units(invalidate_cache=True)
                            if loop_cache.prep_rem is not None and touched_r:
                                np_r = loop_cache.prep_rem.with_layers(touched_r, ckpt.remainder, logits_only=False)
                                for tl in touched_r:
                                    loop_cache.prep_rem.layers[tl] = np_r.layers[tl]
                            tot_dead_ov += dead_r["dead_ov_channels"]
                            tot_dead_mlp += dead_r["dead_mlp_units"]
                            tot_dead_heads += dead_r["dead_heads"]
                            rec_r["pruned_dead"] = dead_r
                            rec_r["rare_tail_batch"] = rb_idx + 1
                            rec_r["rare_target_units"] = list(rare_units)
                            rec_r["band_max_cum_kl"] = round(float(band_cfg.max_cum_kl), 5)
                            rec_r["band_max_cum_tail_kl"] = round(float(band_cfg.max_cum_tail_kl), 5)
                            band_recs.append(rec_r)

                            n_cr = len(rec_r.get("committed", ()))
                            if n_cr > 0:
                                band_commits += n_cr
                                outer_commits += n_cr
                                loop_cache.cached_hyb_run = None
                                loop_cache.cached_relp = None
                                loop_cache.cur_fid = None
                                loop_cache.ev_val_env = None
                            cur_rk = float(rec_r.get("cum_kl", 0.0))
                            if cur_rk >= pcfg.max_cum_kl * 0.95:
                                hit_budget = True
                                band_hit_cap = True
                                break
                            if cur_rk >= band_cfg.max_cum_kl * 0.95:
                                band_hit_cap = True
                                break

            bands_since_simp += 1
            commits_since_simp += band_commits
            if simp_every is not None and bands_since_simp >= simp_every:
                bands_since_simp = 0
                if commits_since_simp > 0 and ckpt.remainder_units > 0 and not hit_budget:
                    commits_since_simp = 0
                    s_mid = _tight_simplify_remainder()
                    mid_simplifies.append({"after_band": [lo, hi], **s_mid})
                    if s_mid.get("accepted") and x_stream is not None and s_mid.get("removed_ov_mlp", 0) > 0:
                        stream_stats = _mine_stream()
            if hit_budget:
                break

        simp_info: dict[str, Any] | None = None
        if run_simplify_remainder and outer_commits > 0 and ckpt.remainder_units > 0:
            simp_info = _tight_simplify_remainder()
            if simp_info.get("accepted") and x_stream is not None and simp_info.get("removed_ov_mlp", 0) > 0:
                stream_stats = _mine_stream()

        comp = compact_checkpoint(ckpt)
        sweep_logs.append({
            "outer_round": outer + 1,
            "committed_count": outer_commits,
            "bands": band_recs,
            "mid_band_simplifies": mid_simplifies,
            "simplify_remainder": simp_info,
            "compact": comp,
        })
        if outer_commits == 0 or ckpt.remainder_units == 0:
            break
        last_kl = float(band_recs[-1].get("cum_kl", 0.0)) if band_recs else 0.0
        if last_kl >= pcfg.max_cum_kl * 0.95:
            break

    if loop_cache.cur_fid is not None:
        final_fid = dict(loop_cache.cur_fid)
        final_fid["round"] = ckpt.round_idx
        final_fid["simplified_removed_units"] = ckpt.simplified_removed_units
        final_fid["live_after_simplify_units"] = ckpt.live_after_simplify_units
        final_fid["peeled_units"] = len(ckpt.peeled_units)
        final_fid["remainder_units"] = ckpt.remainder_units
        final_fid["peeled_fraction"] = ckpt.peeled_fraction
        final_fid["peeled_of_orig"] = ckpt.peeled_of_orig
        final_fid["explained_fraction"] = ckpt.explained_fraction
        final_fid["hole_fraction"] = ckpt.hole_fraction
    else:
        final_fid = ckpt.eval_cumulative_fidelity(
            x[vs:], orig_logits=loop_cache.orig_logits_val,
            orig_lse=loop_cache.orig_lse_val,
            orig_ent=loop_cache.orig_ent_val, orig_expw=loop_cache.orig_expw_val,
            pos_mask=(None if pos_mask is None else pos_mask[vs:]),
            device=dev, dtype=dt, prepared_rem=loop_cache.prep_rem,
            encode_token=encode_token, chunk_size=pcfg.chunk_size,
        )
    return {
        "final": final_fid,
        "simplify_initial": simplify_initial_info,
        "sweeps": sweep_logs,
        "pruned_dead_total": {
            "dead_ov_channels": tot_dead_ov,
            "dead_mlp_units": tot_dead_mlp,
            "dead_heads": tot_dead_heads,
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def peel_with_probes(
    ckpt: DecompileCheckpoint,
    x_general: torch.Tensor,
    probe_batches: dict[str, torch.Tensor],
    *,
    cfg: PeelConfig | None = None,
    decompile_cfg: dec_mod.DecompileConfig | None = None,
    layers_per_band: int = 4,
    max_general_guard: int = 32,
    x_stream: torch.Tensor | None = None,
    stream_stats: Any | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Discover algorithmic circuits on targeted domain probes (`code`, `math`, `structured`,
    `induction`, `multilingual`) while verifying every commit against BOTH the probe's held-out
    split AND a held-out guard slice of `x_general` (preventing any regression on general text!).
    """
    t0 = time.perf_counter()
    tok_id_eff, decode_token, encode_token = dec_mod._resolve_tokenizer_io(
        tokenizer if tokenizer is not None else ckpt.tokenizer, decode_token, encode_token
    )
    if tok_id_eff and ckpt.tokenizer is None:
        ckpt.tokenizer = tok_id_eff
    pcfg = _resolve_peel_cfg(cfg, ckpt.orig)
    dev, dt = resolve_eval_device_dtype(device or pcfg.device, dtype or pcfg.dtype, fallback_device=x_general.device, work_size=x_general.numel() * ckpt.orig.d)
    L = ckpt.orig.n_layers
    band = max(1, int(layers_per_band))
    bands = [(lo, min(L, lo + band)) for lo in range(0, L, band)]
    vs_gen = max(1, int(x_general.shape[0]) // 2)
    x_guard = x_general[vs_gen : vs_gen + max(2, int(max_general_guard))]

    simplify_initial_info: dict[str, Any] | None = None
    if pcfg.simplify_first and not ckpt.simplified_first_done:
        simplify_initial_info = ckpt.simplify_initial(x_general[:vs_gen], cfg=pcfg, device=dev, dtype=dt)

    # Precompute `x_guard` original logits/refs, `prep_rem`, `shared_io`, `hyb_guard_run`,
    # and shared `rs_lenses` ONCE across all probe domains & bands!
    shared_prep_rem = interp.prepare_listing(ckpt.remainder, dev, dt, logits_only=False)
    if stream_stats is None and x_stream is not None:
        sm_mod = stream_mine
        if sm_mod is None:
            from . import stream_mine as sm_mod
        stream_stats = sm_mod.mine_streaming_corpus(
            ckpt.remainder,
            x_stream,
            prepared=shared_prep_rem,
            chunk_size=max(32, int(pcfg.chunk_size)),
            device=dev,
            dtype=dt,
        )
    orig_logits_guard = _interpret_logits_chunked(
        ckpt.orig, x_guard, chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
    )
    use_hidden_kl_p = ckpt.orig.out >= 4096
    orig_lse_guard: torch.Tensor | None = None
    orig_ent_guard: torch.Tensor | None = None
    orig_expw_guard: torch.Tensor | None = None
    if use_hidden_kl_p:
        orig_ent_guard, orig_expw_guard = dec_mod._precompute_hidden_kl_ref(
            orig_logits_guard, shared_prep_rem.reads,
        )
    else:
        orig_lse_guard = _precompute_lse(orig_logits_guard)
    shared_io: dict[str, Any] = {}
    shared_hyb_guard_run: interp.Run | None = None
    shared_hyb_guard_logits: torch.Tensor | None = None
    shared_rs_lenses: lens.RSLenses | None = None
    rs_peeled_at_fit = len(ckpt.peeled_units)
    if ckpt.remainder.n_layers >= 1 and (decompile_cfg is None or decompile_cfg.fit_rs_lens):
        T_g = int(x_general.shape[1])
        n_rs = max(1, vs_gen)
        shared_rs_lenses = lens.fit_rs_lenses(
            ckpt.remainder,
            x_general[:n_rs].to(dev),
            device=dev,
            dtype=dt,
            skip_first=min(4, max(0, T_g // 8)) if T_g >= 16 else 0,
            max_docs=min(n_rs, 16),
            max_seq=min(T_g, 128),
        )
        rs_peeled_at_fit = len(ckpt.peeled_units)

    domain_logs: dict[str, Any] = {}
    tot_dead_ov = tot_dead_mlp = tot_dead_heads = 0

    for dom, x_probe in probe_batches.items():
        if x_probe.ndim != 2 or x_probe.shape[0] < 2:
            continue
        # Refresh shared `rs_lenses` only if >5% of units have been peeled since last fit!
        if shared_rs_lenses is not None and (len(ckpt.peeled_units) - rs_peeled_at_fit) > 0.05 * ckpt._total_orig_units:
            T_g = int(x_general.shape[1])
            shared_rs_lenses = lens.fit_rs_lenses(
                ckpt.remainder,
                x_general[:vs_gen].to(dev),
                device=dev,
                dtype=dt,
                skip_first=min(4, max(0, T_g // 8)) if T_g >= 16 else 0,
                max_docs=min(vs_gen, 16),
                max_seq=min(T_g, 128),
            )
            rs_peeled_at_fit = len(ckpt.peeled_units)

        vs_p = int(x_probe.shape[0]) // 2
        orig_probe_val = _interpret_logits_chunked(
            ckpt.orig, x_probe[vs_p:], chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
        )
        orig_lse_p: torch.Tensor | None = None
        orig_ent_p: torch.Tensor | None = None
        orig_expw_p: torch.Tensor | None = None
        if use_hidden_kl_p:
            orig_ent_p, orig_expw_p = dec_mod._precompute_hidden_kl_ref(
                orig_probe_val, shared_prep_rem.reads,
            )
        else:
            orig_lse_p = _precompute_lse(orig_probe_val)
        if x_probe.shape[1] == x_guard.shape[1]:
            dom_orig_val = torch.cat([orig_probe_val.to(orig_logits_guard.device), orig_logits_guard], dim=0)
            dom_lse_val = (
                torch.cat([orig_lse_p.to(orig_lse_guard.device), orig_lse_guard], dim=0)
                if (orig_lse_p is not None and orig_lse_guard is not None)
                else None
            )
            dom_ent_val = (
                torch.cat([orig_ent_p.to(orig_ent_guard.device), orig_ent_guard], dim=0)
                if (orig_ent_p is not None and orig_ent_guard is not None)
                else None
            )
            dom_expw_val = (
                torch.cat([orig_expw_p.to(orig_expw_guard.device), orig_expw_guard], dim=0)
                if (orig_expw_p is not None and orig_expw_guard is not None)
                else None
            )
        else:
            dom_orig_val = orig_probe_val
            dom_lse_val = orig_lse_p
            dom_ent_val = orig_ent_p
            dom_expw_val = orig_expw_p
        dom_cache = _PeelCache(
            orig_logits_val=dom_orig_val,
            orig_lse_val=dom_lse_val,
            orig_ent_val=dom_ent_val,
            orig_expw_val=dom_expw_val,
            prep_rem=shared_prep_rem,
            cached_rs_lenses=shared_rs_lenses,
            hyb_guard_run=shared_hyb_guard_run,
            hyb_guard_logits=shared_hyb_guard_logits,
            shared_io=shared_io,
        )

        dom_recs: list[dict[str, Any]] = []
        dom_commits: list[str] = []
        for lo, hi in bands:
            if ckpt.remainder_units == 0:
                break
            rec = peel_step(
                ckpt, x_probe, cfg=pcfg, decompile_cfg=decompile_cfg,
                layer_range=(lo, hi), x_eval_guard=x_guard,
                stream_stats=stream_stats,
                decode_token=decode_token, encode_token=encode_token,
                tokenizer=tokenizer, device=dev, dtype=dt,
                _cache=dom_cache,
            )
            shared_prep_rem = dom_cache.prep_rem
            shared_hyb_guard_run = dom_cache.hyb_guard_run
            shared_hyb_guard_logits = dom_cache.hyb_guard_logits
            if dom_cache.cached_rs_lenses is not None:
                shared_rs_lenses = dom_cache.cached_rs_lenses
            touched_p: set[int] = set()
            dead_info = prune_dead_remainder(ckpt.remainder, touched_out=touched_p)
            if touched_p:
                ckpt.invalidate_remainder_units(invalidate_cache=True)
            if shared_prep_rem is not None and touched_p:
                np_sp = shared_prep_rem.with_layers(touched_p, ckpt.remainder, logits_only=False)
                for tl in touched_p:
                    shared_prep_rem.layers[tl] = np_sp.layers[tl]
            tot_dead_ov += dead_info["dead_ov_channels"]
            tot_dead_mlp += dead_info["dead_mlp_units"]
            tot_dead_heads += dead_info["dead_heads"]
            rec["pruned_dead"] = dead_info
            dom_recs.append(rec)
            dom_commits.extend(rec.get("committed", ()))
            if float(rec.get("cum_kl", 0.0)) >= pcfg.max_cum_kl * 0.95:
                break
        domain_logs[dom] = {"committed": dom_commits, "bands": dom_recs}

    same_gen_guard = int(x_general[vs_gen:].shape[0]) == int(x_guard.shape[0])
    final_gen = ckpt.eval_cumulative_fidelity(
        x_general[vs_gen:],
        orig_logits=(orig_logits_guard if same_gen_guard else None),
        orig_lse=(orig_lse_guard if same_gen_guard else None),
        orig_ent=(orig_ent_guard if same_gen_guard else None),
        orig_expw=(orig_expw_guard if same_gen_guard else None),
        hyb_logits=(shared_hyb_guard_logits if same_gen_guard else None),
        device=dev, dtype=dt, prepared_rem=shared_prep_rem,
        encode_token=encode_token, chunk_size=pcfg.chunk_size,
    )
    return {
        "final_general": final_gen,
        "simplify_initial": simplify_initial_info,
        "domains": domain_logs,
        "pruned_dead_total": {
            "dead_ov_channels": tot_dead_ov,
            "dead_mlp_units": tot_dead_mlp,
            "dead_heads": tot_dead_heads,
        },
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def peel_from_prompt(
    ckpt: DecompileCheckpoint,
    x_prompt: torch.Tensor,
    x_corpus: torch.Tensor,
    *,
    target_pos: int = -1,
    target_tokens: tuple[int, int] | int | None = None,
    cfg: PeelConfig | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Discover unexplained hotspots on one prompt via `decompile_prompt(ckpt.remainder, ...)`,
    then test promoting them into `ckpt` under held-out corpus + cumulative fidelity gates."""
    t0 = time.perf_counter()
    tok_id_eff, decode_token, encode_token = dec_mod._resolve_tokenizer_io(
        tokenizer if tokenizer is not None else ckpt.tokenizer, decode_token, encode_token
    )
    if tok_id_eff and ckpt.tokenizer is None:
        ckpt.tokenizer = tok_id_eff
    pcfg = _resolve_peel_cfg(cfg, ckpt.orig)
    dev, dt = resolve_eval_device_dtype(device or pcfg.device, dtype or pcfg.dtype, fallback_device=x_corpus.device, work_size=x_corpus.numel() * ckpt.orig.d)
    pres = dec_mod.decompile_prompt(
        ckpt.remainder, x_prompt, target_pos=target_pos, target_tokens=target_tokens,
        x_bg=x_corpus[: min(4, int(x_corpus.shape[0]))], decode_token=decode_token, encode_token=encode_token,
        tokenizer=(tokenizer if tokenizer is not None else ckpt.tokenizer),
        max_zooids=2, device=dev, dtype=dt,
    )

    vs = x_corpus.shape[0] // 2
    x_dev_c = x_corpus.to(dev)
    x_val = x_dev_c[vs:]
    T_c = int(x_corpus.shape[1])
    prep_rem = interp.prepare_listing(ckpt.remainder, device=dev, dtype=dt, logits_only=False)
    orig_logits_val = _interpret_logits_chunked(
        ckpt.orig, x_val, chunk_size=pcfg.chunk_size, device=dev, dtype=dt,
    )
    cur_kl = float(ckpt.eval_cumulative_fidelity(
        x_val, orig_logits=orig_logits_val, device=dev, dtype=dt,
        prepared_rem=prep_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
    )["cum_kl"])
    hyb_c = ckpt.run_hybrid(
        x_dev_c, device=dev, dtype=dt, logits_only=False,
        prepared_rem=prep_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
    )
    ev_c = _eval_bindings_env(ckpt.build_program(simplify=False, seq_len=T_c), x_corpus.detach().cpu(), encode_token=encode_token)

    promoted: list[str] = []
    for pv in pres.provenance:
        if len(promoted) >= pcfg.max_commits_per_step:
            break
        ov_mlp_u = [str(u).rstrip("+-") for u in pv.get("units", []) if _unit_site(str(u)) is not None]
        ov_mlp_u = [u for u in ov_mlp_u if u not in ckpt.peeled_units]
        if not ov_mlp_u:
            continue
        by_site: dict[tuple[int, str], list[str]] = {}
        for u in ov_mlp_u:
            st = _unit_site(u)
            if st is not None:
                by_site.setdefault(st, []).append(u)
        # Promote each single-site prompt cluster via bounded circuit search against the corpus!
        for (sl, ssub), s_units in by_site.items():
            hs = Hotspot(
                layer=sl, sublayer=ssub, units=s_units,
                relp_score=float(pv.get("relp_score", 1.0)),
                parents=["in"] if ckpt.orig.vocab is not None else ["x"],
                bank_dof=_units_dof(ckpt.remainder, s_units),
                note=f"prompt-zooid L{sl} {ssub}",
            )
            cand = bounded_circuit_search(
                ckpt, hs, x_corpus, cfg=pcfg, hyb_run=hyb_c, base_ev=ev_c, prepared_rem=prep_rem,
                orig_logits_val=orig_logits_val,
                decode_token=decode_token, encode_token=encode_token, device=dev, dtype=dt,
            )
            if cand is not None:
                cand.source = "prompt"
                c_met_p: dict[str, Any] = {}
                ok, cur_kl, _, _ = _commit_circuit_if_cum_ok(
                    ckpt, cand, x_val, orig_logits_val, pcfg,
                    prepared_rem=prep_rem, encode_token=encode_token, device=dev, dtype=dt, cur_cum_kl=cur_kl,
                    _out_metrics=c_met_p,
                )
                if ok:
                    promoted.append(str(c_met_p.get("committed_name", cand.name)))
                    hyb_c = ckpt.run_hybrid(
                        x_dev_c, device=dev, dtype=dt, logits_only=False,
                        prepared_rem=prep_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
                    )
                    ev_c = _eval_bindings_env(ckpt.build_program(simplify=False, seq_len=T_c), x_corpus.detach().cpu(), encode_token=encode_token)

    ckpt.round_idx += 1
    rec = ckpt.eval_cumulative_fidelity(
        x_val, orig_logits=orig_logits_val, device=dev, dtype=dt,
        prepared_rem=prep_rem, encode_token=encode_token, chunk_size=pcfg.chunk_size,
    )
    rec["promoted_from_prompt"] = promoted
    rec["prompt_zooids"] = pres.stats.get("zooids_traced", 0)
    rec["elapsed_s"] = round(time.perf_counter() - t0, 3)
    ckpt.history.append(rec)
    return rec


def compact_checkpoint(
    ckpt: DecompileCheckpoint,
    x_val: torch.Tensor | None = None,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Exact-simplify & lint `ckpt`'s `.shrdlu` program and optionally re-verify cumulative fidelity."""
    prog = ckpt.build_program(simplify=True)
    lint_issues = shrdlu_opt.lint_shrdlu(prog)
    out: dict[str, Any] = {
        "program_dof": shrdlu.program_dof(prog),
        "n_circuits": len(ckpt.circuits),
        "lint_errors": [f for f in lint_issues if f["severity"] == "error"],
        "lint_warnings": [f for f in lint_issues if f["severity"] == "warning"],
    }
    if x_val is not None:
        out["fidelity"] = ckpt.eval_cumulative_fidelity(x_val, device=device, dtype=dtype)
    return out
