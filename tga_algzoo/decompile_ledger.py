"""Typed Stream Ledger & v4 core AST/math utilities for the mechanistic decompiler.

Extracted from `tga_algzoo/decompile.py` to keep the codebase modular while every public and
internal symbol remains re-exported on `tga_algzoo.decompile`.

Covers:
- `DecompileConfig`, `LedgerStream`, `DecompileResult`, `_KernelInfo`, `_CircuitEntry`
- Pure shrdlu v4 AST & Program builders (`_make_program`, `_in_set_expr`, `_score_vote_expr`,
  `_score_copy_expr`, `_score_sum_expr`, `_hole_expr`, `_fold_macros_expr`, `_prune_dead_bindings`)
- Subspace-targeted causal patcher (`_SubspacePatcher`) with Block AttnRes support
- Native Block AttnRes bank-weighted attribution, static-overwrite detection & Dynamic Router Lifter
- Native v4 `bGDN`, `bTGA`, and MLP Ledger lifters (`_try_lift_bgdn_head`, `_factor_btga_head_kernel`,
  `_lift_btga_ov_groups`, `_lift_local_banks`, `_extract_final_readout`, `_lift_ledger_pass`)
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import asm, decompile_composite, interp, lens, metrics_kl, shrdlu, shrdlu_opt
from .gdn_ops import causal_mask, fused_qkv_conv_silu_l2norm, gdn_decay, gdn_recurrence

EPS = asm.EPS

# Canonical v4 free-ref collector (replaces legacy v3 `_collect_refs`)
_collect_refs = shrdlu_opt._collect_free_refs


# --- Configuration & Result Types ----------------------------------------------------------------

@dataclass
class DecompileConfig:
    """Unified thresholds, RelP unit budgets, and causal-gating knobs across all model scales."""

    # Causal gating & DOF compression
    min_causal_agree: float = 0.94     # Ledger discrete symbolic readout agreement floor (or R^2 for C=1)
    max_causal_kl: float = 0.18        # maximum KL(base || patched) (or 1-R^2 for C=1)
    max_causal_tail_kl: float = 1.0    # maximum 99th-percentile tail KL(base || patched) on held-out patch
    min_subspace_r2: float = 0.50      # minimum R^2 explaining bank write inside U_B
    read_var_frac: float = 0.08        # Ledger attribution cutoff relative to total read variance
    active_eps: float = 1e-4           # nonzero weight threshold for active units / bank DOF
    strict_dof: bool = True            # enforce expr_dof < bank_dof
    fold_macros: bool = True           # fold shrdlu v4 macros before emitting final program
    max_discrete_table: int = 64       # never materialize U x V tables or [B,T,C] logits above this
    # Real RelP unit circuit graph (`unit_graph.trace_listing`) & scale-invariant budgets
    trace_edges: bool = True           # trace real RelP unit edges via `unit_graph.trace_listing`
    min_relp_edge: float = 0.01        # minimum RelP edge share retained by `unit_graph.trace_listing`
    top_k_ov_units: int = 128          # max OV units traced & inspected when model exceeds budget
    top_k_mlp_units: int = 192         # max MLP units traced & inspected when model exceeds budget
    top_k_qk_units: int = 64           # max Q and K units traced in RelP graph when model exceeds budget
    top_k_ctrl_units: int = 32         # max ALPHA/BETA units traced in RelP graph when model exceeds budget
    top_k_attn_pairs: int = 24         # max bTGA (Q_i, K_j, B_ij) attention-neuron pairs to inspect
    top_k_qk_heads: int = 8            # max bGDN heads to unroll for QK-slot associative analysis
    top_k_btga_heads: int = 8          # max bTGA heads to inspect for sub-head induction/dup OV banks
    top_k_coop_contexts: int = 16      # max superposition-resolved cooperative circuits to derive
    # Dual S/R-lens selectivity & verification knobs
    min_relp_frac: float = 0.005
    min_induction_mass: float = 0.12
    min_copy_boost: float = 0.25
    max_set_tokens: int = 16           # cap token-class / target-set size (keeps DOF compressed & legible)
    min_wu_energy_frac: float = 0.15   # Parseval-normalized top-k logit energy fraction for S/R rules
    fit_rs_lens: bool = True           # compute exact RelP S-lens & R-lens
    verify_subcircuit: bool = True     # measure unit-level subcircuit faithfulness on held-out [vs:]
    eval_symbolic: bool = True         # execute pure symbolic .shrdlu via shrdlu.eval_program on [vs:]
    skip_local_causal: bool = False    # skip redundant per-unit local causal forward passes (used by peel_step)
    chunk_size: int = 32               # max mini-batch size for GPU RelP/ablation streaming on large B
    simplify_first: bool = True        # run mechanistic simplify.simplify before lifting (Stage 0)
    simplify_max_kl: float = 0.025     # auto-tightened to <= 0.001 when lst.out < 4096
    simplify_max_tail_kl: float = 0.20 # auto-tightened to <= 0.005 when lst.out < 4096
    simplify_min_score: float = 0.985  # scalar (out == 1) 1 - RMSE/sd floor for simplify
    simplify_max_rounds: int = 2
    ledger_peel_rounds: int = 2        # Stage 2A iterative peel-simplify rounds on tractable models
    device: str | torch.device | None = None
    dtype: torch.dtype | None = None
    seed: int = 0                      # deterministic permutation seed for freedom-matched controls


@dataclass
class LedgerStream:
    """One verified (or hole) stream tracked by the Stage 1 Stream Ledger (v4 types)."""

    name: str
    kind: str                          # v4: "real" | "bool" | "int" | "vec" | "dict"
    expr: Any                          # canonical shrdlu v4 S-expression
    delta: np.ndarray                  # [B, T_or_1, d] float32 residual write contributed by this stream
    sym: np.ndarray                    # [B, T_or_1] or [B, T_or_1, K] exact symbolic value on x
    domain: int | None = None
    is_none: np.ndarray | None = None  # [B, T_or_1] bool mask when 'none is possible
    units: list[str] = field(default_factory=list)
    bank_dof: int = 0
    expr_dof: int = 0
    causal_kl: float = 0.0
    causal_tail_kl: float = 0.0
    control_kl: float = 0.0
    control_tail_kl: float = 0.0
    subspace_r2: float = 1.0
    subspace_dim: int = 0
    is_hole: bool = False
    is_pos: bool = False               # metadata: True when stream represents sequence position / step-index
    is_pos_clock: bool = False
    layer: int = -1
    sublayer: str = "embed"
    bank: int = 0                      # Block AttnRes bank index (0 for embed/pos, 1 + l // K_br for layer l)
    notes: str = ""
    write_dir: np.ndarray | None = None  # optional [d] residual bridge direction for external committed reps
    external: bool = False               # True for already-committed peel circuits


@dataclass
class DecompileResult:
    """Standalone shrdlu v4 program plus unit-circuit provenance, real RelP `unit_graph` edges,
    representation graph (`carry` vs `steer`), and causal verification metrics."""

    program: shrdlu.Program
    text: str
    provenance: list[dict[str, Any]]
    eval_agree: float | None           # end-to-end (or active-position symbolic) agreement vs model
    hole_fraction: float               # fraction of active units still inside (?) holes
    stats: dict[str, Any]
    edges: list[dict[str, Any]] = field(default_factory=list)
    subcircuit_metrics: dict[str, Any] = field(default_factory=dict)
    rep_graph: dict[str, Any] = field(default_factory=dict)


@dataclass
class _KernelInfo:
    """Derived v4 attention kernel for one bTGA head."""

    expr: Any                          # canonical v4 score expression (or "uniform" / hole)
    score_expr: Any | None             # inner score expression inside (attend (j) score ...)
    kind: str                          # uniform | attend | attend~ | anti | anti~ | ema~ | hole
    anti: bool = False
    soft: bool = False
    temp: float = 1.0
    q_streams: list[str] = field(default_factory=list)
    k_streams: list[str] = field(default_factory=list)
    units: list[str] = field(default_factory=list)
    bank_dof: int = 0
    is_hole: bool = False
    is_bool_score: bool = False        # True when score_expr is a boolean filter predicate
    notes: str = ""


@dataclass
class _CircuitEntry:
    """Internal circuit entry for the dual S/R-lens unit-circuit pass (v4)."""

    name: str
    kind: str
    expr: Any
    units: list[str]
    layers: list[int]
    relp_score: float
    bank_dof: int
    expr_dof: int
    causal_kl: float | None = None
    control_kl: float | None = None
    ablate_kl: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    is_hole: bool = False
    notes: str = ""
    gloss: str = ""
    layer: int = -1
    sublayer: str = "circuit"
    head: int | None = None
    recruited: bool = False
    score_expr: Any = None             # native v4 score-vec term (e.g. `(vote ...)` or `(* (one-hot s) w)`)

    def to_provenance(self) -> dict[str, Any]:
        s_expr = self.score_expr
        if s_expr is None and isinstance(self.expr, list) and self.expr:
            if self.expr[0] == "vote" or (
                self.expr[0] == "*" and len(self.expr) == 3
                and isinstance(self.expr[1], list) and self.expr[1][:1] == ["one-hot"]
            ):
                s_expr = self.expr
        c_rule = copy.deepcopy(s_expr) if s_expr is not None else None
        pv: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "basis": self.metrics.get("basis"),
            "units": self.units,
            "layers": self.layers,
            "bank_dof": self.bank_dof,
            "expr_dof": self.expr_dof,
            "dof_ratio": round(self.expr_dof / max(1, self.bank_dof), 5),
            "causal_kl": self.causal_kl,
            "control_kl": self.control_kl,
            "ablate_kl": self.ablate_kl,
            "metrics": self.metrics,
            "is_hole": self.is_hole,
            "layer": self.layer,
            "sublayer": self.sublayer,
            "head": self.head,
            "relp_score": self.relp_score,
            "notes": self.notes,
            "gloss": self.gloss,
            "score_expr": c_rule,
            "combine_rule": c_rule,
        }
        if self.recruited:
            pv["recruited"] = True
        return pv


# --- Pure shrdlu v4 AST & Program Helpers --------------------------------------------------------

def _normalize_kind(kind: str) -> str:
    """Map any legacy kind label onto v4's 5 types (`real|bool|int|vec|dict`)."""
    if kind in ("enum", "pos"):
        return "int"
    if kind == "logits":
        return "vec"
    return kind if kind in shrdlu.STREAM_TYPES else "real"


def _expr_may_be_none(expr: Any) -> bool:
    """Return True if a v4 expression explicitly references `'none` or a nullable lookup/latch."""
    if expr == "'none":
        return True
    if not isinstance(expr, list) or not expr:
        return False
    h = expr[0]
    if h in ("latch", "dict-lookup", "lookup", "lookup-last", "prev-same"):
        return True
    if h == "ref" and len(expr) >= 3:
        # Dict lookup without non-none default can return 'none
        if isinstance(expr[1], list) and expr[1][:1] in (["scan-dict"], ["scan-dict~"]):
            return True
    return any(_expr_may_be_none(a) for a in expr[1:])


def _make_program(
    lst: asm.Listing,
    n: int,
    body: list[Any],
    *,
    readout: str | None = None,
    tokenizer: str | None = None,
    can_be_none: bool = False,
    force_out_kind: str | None = None,
) -> shrdlu.Program:
    """Construct a valid shrdlu v4 `Program` header from an `etaoin` `Listing`."""
    bidirectional = (not lst.causal) if lst.arch == "btga" else False
    ape = bool(lst.pos_embed) if lst.arch == "btga" else False
    ro = readout if readout is not None else lst.readout

    blocks: tuple[int, int] | None = None
    if lst.routing_block_size > 0 and lst.n_layers >= lst.routing_block_size:
        K_br = int(lst.routing_block_size)
        if lst.n_layers % K_br == 0 and (lst.arch != "hybrid" or K_br >= 2):
            blocks = (lst.n_layers // K_br, K_br)

    out_val: int | None
    if force_out_kind is not None:
        out_kind = force_out_kind
        out_val = None if out_kind in ("real", "tokenizer") else int(lst.out)
    elif lst.out == 1:
        out_val = None
        out_kind = "real"
    elif tokenizer is not None and lst.vocab is not None and lst.out == lst.vocab:
        out_val = None
        out_kind = "tokenizer"
    elif can_be_none and lst.out >= 2:
        # In shrdlu v4, `Program.out` holds total classes C (`format_program` prints `(out C-1 none)`,
        # and `none_class_index` is `C - 1`).
        out_val = int(lst.out)
        out_kind = "int_none"
    else:
        out_val = int(lst.out)
        out_kind = "int"

    return shrdlu.Program(
        arch=lst.arch,
        n=int(n),
        vocab=lst.vocab,
        out=out_val,
        readout=ro,
        body=body,
        bidirectional=bidirectional,
        ape=ape,
        out_kind=out_kind,
        blocks=blocks,
        tokenizer=tokenizer,
    )


def _hole_expr(in_names: list[str], hole_type: Any) -> list[Any]:
    """Emit canonical v4 honest hole `(? (from s1 ...) (type T))`."""
    uniq_ins = list(dict.fromkeys(str(nm) for nm in in_names if nm and nm != "one"))
    return ["?", ["from", *uniq_ins], ["type", hole_type]]


def _tok_lit(
    tid: int,
    *,
    use_str: bool = False,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
) -> str | int:
    if not use_str:
        return int(tid)
    return shrdlu.token_literal(int(tid), decode_token, encode_token)


def _in_set_expr(
    stream_expr: Any,
    tok_ids: list[int],
    *,
    use_str: bool = False,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
) -> Any:
    """Build v4 `(in? stream (vec c0 c1 ...))` (or `(= stream c0)` for singleton)."""
    uniq = [
        _tok_lit(t, use_str=use_str, decode_token=decode_token, encode_token=encode_token)
        for t in dict.fromkeys(int(t) for t in tok_ids)
    ]
    if not uniq:
        return "#f"
    if len(uniq) == 1:
        return ["=", stream_expr, uniq[0]]
    return ["in?", stream_expr, ["vec", *uniq]]


def _target_vec_expr(
    tok_ids: list[int],
    *,
    use_str: bool = False,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
) -> list[Any]:
    """Build v4 `(vec t0 t1 ...)` target list for `(vote ...)`."""
    uniq = [
        _tok_lit(t, use_str=use_str, decode_token=decode_token, encode_token=encode_token)
        for t in dict.fromkeys(int(t) for t in tok_ids)
    ]
    return ["vec", *uniq]


def _score_vote_expr(
    cond_expr: Any,
    tok_ids: list[int],
    weight: float,
    *,
    polarity: str = "boost",
    stream_is_real: bool = False,
    signed_real: bool = False,
    use_str: bool = False,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
) -> list[Any]:
    """Build a native v4 `(vote cond (vec t0 ...) w)` score-vector contribution of length `out`."""
    tvec = _target_vec_expr(tok_ids, use_str=use_str, decode_token=decode_token, encode_token=encode_token)
    w_signed = float(weight) if polarity == "boost" else -float(weight)
    w_c = _round_clean(w_signed)
    if float(w_c) == 0.0:
        w_c = round(w_signed, 4)
    if stream_is_real:
        w_term: Any = ["*", cond_expr, w_c]
        c_term: Any = "#t" if signed_real else [">", cond_expr, 0.0]
        return ["vote", c_term, tvec, w_term]
    return ["vote", cond_expr, tvec, w_c]


def _score_copy_expr(
    stream_expr: Any,
    weight: float,
    *,
    polarity: str = "copy",
) -> list[Any]:
    """Build a native v4 `(* (one-hot s) w)` score-vector copy/suppression contribution."""
    w_signed = float(weight) if polarity == "copy" else -float(weight)
    w_c = _round_clean(w_signed)
    if float(w_c) == 0.0:
        w_c = round(w_signed, 4)
    return ["*", ["one-hot", stream_expr], w_c]


def _score_sum_expr(terms: list[Any], init: Any | None = None) -> Any:
    """Sum v4 score-vec terms via binary `+` or readable `->` threading pipe."""
    all_t = ([init] if init is not None else []) + list(terms)
    if not all_t:
        return ["vec-of", ["_c", "out"], 0.0]
    if len(all_t) == 1:
        return all_t[0]
    if len(all_t) == 2:
        return ["+", all_t[0], all_t[1]]
    return ["->", all_t[0], *(["+", t] for t in all_t[1:])]


# --- Small Numerical Helpers ---------------------------------------------------------------------

def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = y_true.reshape(-1).astype(np.float64)
    yp = y_pred.reshape(-1).astype(np.float64)
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    if ss_tot < 1e-12:
        return 1.0 if float(np.sum((yt - yp) ** 2)) < 1e-10 else 0.0
    ss_res = float(np.sum((yt - yp) ** 2))
    return float(1.0 - ss_res / ss_tot)


def _r2_multi(Y_true: np.ndarray, Y_pred: np.ndarray) -> float:
    yt = Y_true.reshape(-1, Y_true.shape[-1]).astype(np.float64)
    yp = Y_pred.reshape(-1, Y_pred.shape[-1]).astype(np.float64)
    ss_tot = float(np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2))
    if ss_tot < 1e-12:
        return 1.0 if float(np.sum((yt - yp) ** 2)) < 1e-10 else 0.0
    ss_res = float(np.sum((yt - yp) ** 2))
    return float(1.0 - ss_res / ss_tot)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    af = af - af.mean()
    bf = bf - bf.mean()
    na, nb = float(np.linalg.norm(af)), float(np.linalg.norm(bf))
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _fit_linear_proj(
    X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray, ridge: float = 1e-5
) -> tuple[np.ndarray, np.ndarray]:
    """Fit `[F+1, D]` linear map (with unregularized intercept) on `(X_tr, Y_tr)`, predict on `X_va`."""
    N, F_dim = X_tr.shape
    Xa = np.concatenate([X_tr, np.ones((N, 1), dtype=np.float64)], axis=1)
    Xv = np.concatenate([X_va, np.ones((X_va.shape[0], 1), dtype=np.float64)], axis=1)
    G = Xa.T @ Xa + ridge * np.eye(F_dim + 1, dtype=np.float64)
    G[-1, -1] -= ridge * 0.999
    W = np.linalg.solve(G, Xa.T @ Y_tr)
    return Xv @ W, W


def _round_clean(val: float, tol: float = 0.04) -> int | float:
    """Snap near-integers and clean half-integers so emitted shrdlu stays crisp."""
    r_int = round(val)
    if abs(val - r_int) < tol:
        return int(r_int)
    r_half = round(val * 2.0) / 2.0
    if abs(val - r_half) < tol * 0.5:
        return float(r_half)
    return round(float(val), 3)


def _features_from_sym(
    sym: np.ndarray,
    kind: str,
    domain: int | None,
    is_none: np.ndarray | None = None,
    *,
    max_one_hot: int = 64,
    embed_table: np.ndarray | None = None,
) -> np.ndarray:
    """Convert symbolic stream value `[B, T]` or `[B, T, K]` into linear feature matrix `[B, T, F]`."""
    k_norm = _normalize_kind(kind)
    if sym.ndim == 3:
        feats = sym.astype(np.float64)
        if is_none is not None:
            feats = np.concatenate([feats, is_none.astype(np.float64)[..., None]], axis=-1)
        return feats
    if k_norm == "int" and domain is not None and domain >= 2:
        idx = np.clip(np.rint(sym).astype(np.int64), 0, domain - 1)
        if domain <= max_one_hot:
            oh = np.eye(domain, dtype=np.float64)[idx]
        elif embed_table is not None and embed_table.shape[0] >= domain:
            oh = embed_table[idx].astype(np.float64)
        else:
            oh = sym.astype(np.float64)[..., None]
        if is_none is not None:
            oh = np.where(is_none[..., None], 0.0, oh)
            oh = np.concatenate([oh, is_none.astype(np.float64)[..., None]], axis=-1)
        return oh
    out = sym.astype(np.float64)[..., None]
    if is_none is not None:
        out = np.concatenate([out, is_none.astype(np.float64)[..., None]], axis=-1)
    return out


def _nnz(arr: np.ndarray | None, eps: float = 1e-4) -> int:
    if arr is None:
        return 0
    return int(np.count_nonzero(np.abs(arr) > eps))


def _eval_expr_on_env(
    lst: asm.Listing,
    expr: Any,
    x: torch.Tensor,
    extra_bindings: list[tuple[str, Any]],
    *,
    tokenizer: Any | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    initial_env: dict[str, Any] | None = None,
) -> shrdlu.StreamVal | None:
    """Evaluate a candidate shrdlu v4 expression on batch `x` with current ledger bindings."""
    if initial_env is not None:
        body: list[Any] = [expr]
    else:
        body = [["define", nm, ex] for nm, ex in extra_bindings]
        body.append(expr)
    tok_id = tokenizer if isinstance(tokenizer, str) else getattr(tokenizer, "name_or_path", None)
    tok_obj = None if isinstance(tokenizer, str) else tokenizer
    prog = _make_program(
        lst,
        int(x.shape[1]),
        body,
        readout="all",
        tokenizer=tok_id,
        can_be_none=_expr_may_be_none(expr),
    )
    try:
        res = shrdlu.eval_program(
            prog, x, tokenizer=tok_obj, encode_token=encode_token, vocab_size=lst.out,
            initial_env=initial_env, skip_check=(initial_env is not None),
        )
        return res.value
    except (KeyError, ValueError, TypeError, IndexError, ZeroDivisionError, SyntaxError):
        return None


def _shift_array(arr: np.ndarray, k: int) -> np.ndarray:
    """Causal right shift by `k` along axis 1 (`[B, T, ...]`), zero-padded on left."""
    if k <= 0:
        return arr.copy()
    out = np.zeros_like(arr)
    if k < arr.shape[1]:
        out[:, k:] = arr[:, :-k]
    return out


def _cluster_by_write_dir(vecs: np.ndarray, cos_thresh: float = 0.30) -> list[list[int]]:
    """Connected-component clustering of unit write vectors `[N, d]` by cosine similarity."""
    N = vecs.shape[0]
    if N <= 1:
        return [list(range(N))]
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    unit_v = vecs / np.maximum(norms, 1e-12)
    sim = np.abs(unit_v @ unit_v.T)
    visited = [False] * N
    clusters: list[list[int]] = []
    for i in range(N):
        if visited[i]:
            continue
        comp: list[int] = []
        stack = [i]
        visited[i] = True
        while stack:
            cur = stack.pop()
            comp.append(cur)
            nbrs = np.flatnonzero(sim[cur] >= cos_thresh).tolist()
            for j in nbrs:
                if not visited[j]:
                    visited[j] = True
                    stack.append(j)
        clusters.append(sorted(comp))
    return clusters


# --- Block-Routing Resume & Rank-k Single-Site OV/MLP Delta Skip Helpers -------------------------

def _concat_br_objs(objs: list[Any], target_dev: torch.device | None = None) -> Any:
    """Concatenate chunked `Run.br_banks` / `Run.br_state` structures along batch dim 0."""
    first = objs[0]
    if first is None:
        return None
    if isinstance(first, torch.Tensor):
        if target_dev is None:
            return torch.cat([o.detach() for o in objs], dim=0)
        return torch.cat([o.detach() if o.device == target_dev else o.detach().to(target_dev) for o in objs], dim=0)
    if isinstance(first, list):
        return [_concat_br_objs([o[i] for o in objs], target_dev=target_dev) for i in range(len(first))]
    if isinstance(first, tuple):
        return tuple(_concat_br_objs([o[i] for o in objs], target_dev=target_dev) for i in range(len(first)))
    if isinstance(first, dict):
        return {k: _concat_br_objs([o[k] for o in objs], target_dev=target_dev) for k in first}
    return first


def _slice_br_obj(obj: Any, b0: int, b1: int, B_run: int, dev: torch.device, dt: torch.dtype) -> Any:
    """Slice any nested `br_banks` / `br_state` structure along batch dim 0 and move to `(dev, dt)`."""
    if obj is None:
        return None
    if isinstance(obj, torch.Tensor):
        t = obj[b0:b1] if (obj.ndim >= 1 and int(obj.shape[0]) == B_run and (b0 != 0 or b1 != B_run)) else obj
        if t.is_floating_point():
            return t if (t.device == dev and t.dtype == dt) else t.to(device=dev, dtype=dt)
        return t if t.device == dev else t.to(device=dev)
    if isinstance(obj, list):
        return [_slice_br_obj(z, b0, b1, B_run, dev, dt) for z in obj]
    if isinstance(obj, tuple):
        return tuple(_slice_br_obj(z, b0, b1, B_run, dev, dt) for z in obj)
    if isinstance(obj, dict):
        return {k: _slice_br_obj(v, b0, b1, B_run, dev, dt) for k, v in obj.items()}
    return obj


def _run_batch_size(run: interp.Run) -> int:
    br_banks = getattr(run, "br_banks", None)
    if br_banks:
        return int(br_banks[0].shape[0])
    if run.resid:
        return int(next(iter(run.resid.values())).shape[0])
    if run.logits is not None:
        return int(run.logits.shape[0])
    for ld in run.layers:
        for v in ld.values():
            if isinstance(v, torch.Tensor) and v.ndim >= 1:
                return int(v.shape[0])
    return 0


def _slice_br_run(
    base_run: interp.Run,
    b0: int,
    b1: int,
    dev: torch.device,
    dt: torch.dtype,
    sites: tuple[str, ...] | None = None,
) -> interp.Run:
    """Build a thin `Run` with sliced `br_banks`/`br_state` (and `setup=()`) for exact BR resume."""
    B_run = _run_batch_size(base_run)
    br_banks = getattr(base_run, "br_banks", None)
    br_state = getattr(base_run, "br_state", None)
    s_banks = _slice_br_obj(br_banks, b0, b1, B_run, dev, dt) if br_banks is not None else None
    if br_state is not None:
        if sites is not None:
            sub_state = {k: br_state[k] for k in sites if k in br_state}
        else:
            sub_state = br_state
        s_state = _slice_br_obj(sub_state, b0, b1, B_run, dev, dt)
    else:
        s_state = None
    s_resid: dict[str, torch.Tensor] = {}
    if sites is not None and base_run.resid:
        for k in sites:
            if k in base_run.resid:
                s_resid[k] = _slice_br_obj(base_run.resid[k], b0, b1, B_run, dev, dt)
    r_out = interp.Run(resid=s_resid, setup=())
    if s_banks is not None:
        r_out.br_banks = s_banks
    if s_state is not None:
        r_out.br_state = s_state
    return r_out


def _compute_br_router_weights(
    base_run: interp.Run,
    site: str,
    router: tuple[np.ndarray, np.ndarray] | None,
    *,
    b_slice: slice | None = None,
) -> np.ndarray | None:
    """Compute exact Block AttnRes router weights `[N_src, B_s, T]` for `site` from `base_run.br_banks`/`br_state`."""
    if router is None:
        return None
    br_banks = getattr(base_run, "br_banks", None)
    br_state = getattr(base_run, "br_state", None)
    if not br_banks or not br_state or site not in br_state:
        return None
    n_fin, cp = br_state[site]
    srcs: list[torch.Tensor] = []
    for k_b in range(n_fin):
        b_t = br_banks[k_b]
        srcs.append(b_t[b_slice] if b_slice is not None else b_t)
    if cp is not None:
        srcs.append(cp[b_slice] if b_slice is not None else cp)
    if not srcs:
        return None
    rq_np, rb_np = router
    # Align time dimension if some sources have T and others have 1
    t_min = min(int(s.shape[1]) for s in srcs)
    aligned = [
        (s[:, -1:] if int(s.shape[1]) > t_min else s).detach().float().cpu().numpy()
        for s in srcs
    ]
    S_arr = np.stack(aligned, axis=0).astype(np.float64)  # [N_src, B_s, T, d]
    inv_rms = 1.0 / np.sqrt(np.mean(S_arr * S_arr, axis=-1, keepdims=True) + EPS)
    S_norm = S_arr * inv_rms
    dots = np.einsum("nbtd,d->nbt", S_norm, rq_np.astype(np.float64))
    n_src = S_arr.shape[0]
    rb = rb_np.astype(np.float64)[:n_src]
    logits = dots + rb[:, None, None]
    logits = logits - logits.max(axis=0, keepdims=True)
    ex = np.exp(logits)
    return ex / np.maximum(ex.sum(axis=0, keepdims=True), 1e-12)


# --- Fast Subspace-Targeted Causal Patch Evaluator -----------------------------------------------

class _SubspacePatcher:
    """Fast resumed forward runner for Stage 4 subspace-targeted causal patching."""

    def __init__(self, lst: asm.Listing, x: torch.Tensor, base_run: interp.Run, dtype: torch.dtype) -> None:
        self.lst = lst
        self.x = x
        self.base_run = base_run
        self.dtype = dtype
        self.device = x.device
        self.prep = interp.prepare_listing(lst, self.device, dtype, logits_only=True)
        self.B, self.T = x.shape
        self.causal = causal_mask(self.T, self.device) if lst.causal else None
        self.val_start = self.B // 2
        self.base_logits_val = base_run.logits[self.val_start :].detach()
        self.base_lse_val = (
            metrics_kl.precompute_lse(self.base_logits_val) if lst.out > 1 else None
        )

    @torch.no_grad()
    def run_from_residual(self, start_layer: int, start_sublayer: str, r_val: torch.Tensor) -> torch.Tensor:
        """Resume forward pass from `(start_layer, start_sublayer)` on validation slice `val_start:`."""
        lst = self.lst
        L = lst.n_layers
        last = lst.readout == "last"
        every = slice(None)
        r = r_val.to(device=self.device, dtype=self.dtype)
        B_v = r.shape[0]
        T = self.T
        norm = lambda t: F.rms_norm(t, (lst.d,), None, EPS)

        for l in range(start_layer, L):
            pl = self.prep.layers[l]
            D = lst.layers[l].head_dim
            at = slice(-1, None) if last and l == L - 1 else every
            Tq = 1 if at != every else T
            is_last_only = last and l == L - 1

            if l > start_layer or start_sublayer == "attn":
                if not pl.mixer_alive:
                    r = r[:, at]
                else:
                    nr = norm(r)
                    Hl = len(pl.live_heads)
                    if pl.mixer == "btga":
                        Ol = len(pl.live_ov_cols)
                        if pl.all_uniform:
                            v = (nr @ pl.W_v_sub.T).reshape(B_v, T, Hl, Ol)
                            if lst.causal:
                                if is_last_only:
                                    o = v.mean(dim=1, keepdim=True)
                                else:
                                    cs = v.cumsum(dim=1)
                                    denom = torch.arange(1, T + 1, device=self.device, dtype=v.dtype).view(1, T, 1, 1)
                                    o = cs / denom
                            else:
                                o = v.mean(dim=1, keepdim=True).expand(B_v, Tq, Hl, Ol)
                        else:
                            Ql, Kl = len(pl.live_q_cols), len(pl.live_k_cols)
                            q_s = F.silu((nr[:, at] @ pl.W_q_sub.T).reshape(B_v, Tq, Hl, Ql))
                            if Ql == D:
                                q = F.rms_norm(q_s, (D,), None, EPS) * pl.gamma_sub
                            else:
                                q = q_s * torch.rsqrt(q_s.pow(2).sum(-1, keepdim=True) * (1.0 / D) + EPS) * pl.gamma_sub
                            k_s = F.silu((nr @ pl.W_k_sub.T).reshape(B_v, T, Hl, Kl))
                            if Kl == D:
                                k = F.rms_norm(k_s, (D,), None, EPS)
                            else:
                                k = k_s * torch.rsqrt(k_s.pow(2).sum(-1, keepdim=True) * (1.0 / D) + EPS)
                            v = (nr @ pl.W_v_sub.T).reshape(B_v, T, Hl, Ol)
                            q_h = torch.matmul(q.transpose(1, 2), pl.B_sub)
                            sc = torch.matmul(q_h, k.permute(0, 2, 3, 1)) * (1.0 / math.sqrt(D))
                            if lst.causal:
                                sc = sc.masked_fill(self.causal[at], float("-inf"))
                            A = sc.softmax(-1)
                            o = torch.matmul(A, v.transpose(1, 2)).transpose(1, 2)
                        g = torch.sigmoid(nr[:, at] @ pl.W_g_sub.T)
                        write = (g * o.reshape(B_v, Tq, Hl * Ol)) @ pl.Wo_sub
                        r = r[:, at] + write
                    else:  # bgdn
                        HlD = Hl * D
                        all_lin = nr @ pl.W_all_sub.T
                        qkv_lin, raw_a, raw_b = all_lin.split((3 * HlD, Hl, Hl), dim=-1)
                        g_pre = nr[:, at] @ pl.W_g_sub.T
                        q_full, k, v_act = fused_qkv_conv_silu_l2norm(
                            qkv_lin, pl.qkv_conv_sub, n_heads=Hl, head_dim=D, eps=EPS
                        )
                        q = q_full[:, at]
                        decay = gdn_decay(raw_a, pl.A_log_sub, pl.dt_bias_sub)
                        alpha = decay.exp()
                        beta = 2.0 * torch.sigmoid(
                            raw_b.float() if raw_b.dtype in (torch.float16, torch.bfloat16) else raw_b
                        )
                        q_h = torch.matmul(q.transpose(1, 2), pl.B_sub.to(q.dtype)) * (D**-0.5)
                        out_raw, _ = gdn_recurrence(
                            q_h,
                            k.transpose(1, 2),
                            v_act.transpose(1, 2),
                            alpha.transpose(1, 2),
                            beta.transpose(1, 2),
                            decay_h=decay.transpose(1, 2),
                            b_logits=raw_b,
                            raw_decay=raw_a,
                            A_log=pl.A_log_sub,
                            dt_bias=pl.dt_bias_sub,
                            last_only=is_last_only,
                        )
                        o = F.rms_norm(out_raw, (D,), None, EPS).to(self.dtype)
                        write = (torch.sigmoid(g_pre) * o.reshape(B_v, Tq, HlD)) @ pl.Wo_sub
                        r = r[:, at] + write

            if lst.mlp_dim and pl.mlp_alive and (l > start_layer or start_sublayer in ("attn", "mlp")):
                Ml = len(pl.live_mlp)
                gate, up = (norm(r) @ pl.W_mlp_gu_sub.T).split(Ml, dim=-1)
                r = r + (F.silu(gate) * up) @ pl.W_mlp_d_sub

        logits = norm(r) @ self.prep.reads.T
        return logits if lst.readout == "all" else logits[:, -1]

    def metrics(self, patched_logits: torch.Tensor) -> tuple[float, float, float | None]:
        """Return `(mean_kl_or_err, tail_kl_or_err, r2_or_none)` vs `base_logits_val`."""
        if self.lst.out == 1:
            r2 = metrics_kl.scalar_r2(self.base_logits_val, patched_logits)
            err = max(0.0, 1.0 - r2)
            return err, err, r2
        mean_kl, tail_kl = metrics_kl.kl_stats(
            self.base_logits_val, patched_logits, ref_lse=self.base_lse_val
        )
        return mean_kl, tail_kl, None

    def verify_bank_patch(
        self,
        l: int,
        sublayer: str,
        delta_bank: np.ndarray,
        Y_feats: np.ndarray,
        rng: np.random.Generator,
        *,
        bgdn_prenorm: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        """Stage 4: Subspace-targeted patch of `Y_feats` vs mean-ablate and joint-permuted control.

        When `bgdn_prenorm` is provided (`out_raw_h`, `cols`, `g_act`, `Wo_cols`), also tests
        fitting the linear bridge in pre-`RMSNorm_D` `out_raw` space and passing through the
        exact zero-parameter `RMSNorm_D -> g_act -> Wo_cols` map (strictly selected on internal
        train split `[:half] -> [half:vs]` and applied identically to the permuted control!).
        """
        if sublayer == "attn":
            if self.lst.mlp_dim > 0 and f"L{l} mlp" in self.base_run.resid:
                r_after = self.base_run.resid[f"L{l} mlp"][self.val_start :]
                next_l, next_sub = l, "mlp"
            elif l + 1 < self.lst.n_layers:
                r_after = self.base_run.resid[f"L{l + 1} attn"][self.val_start :]
                next_l, next_sub = l + 1, "attn"
            else:
                r_after = self.base_run.resid["output"][self.val_start :]
                next_l, next_sub = self.lst.n_layers, "output"
        else:
            if l + 1 < self.lst.n_layers:
                r_after = self.base_run.resid[f"L{l + 1} attn"][self.val_start :]
                next_l, next_sub = l + 1, "attn"
            else:
                r_after = self.base_run.resid["output"][self.val_start :]
                next_l, next_sub = self.lst.n_layers, "output"

        B, Tq, d = delta_bank.shape
        vs = self.val_start
        F_dim = Y_feats.shape[-1]

        X_tr = Y_feats[:vs].reshape(-1, F_dim).astype(np.float64)
        Y_tr = delta_bank[:vs].reshape(-1, d).astype(np.float64)
        X_va = Y_feats[vs:].reshape(-1, F_dim).astype(np.float64)
        Y_va = delta_bank[vs:].reshape(-1, d).astype(np.float64)

        def _apply_prenorm(
            pred_cols: np.ndarray,
            or_other_const: np.ndarray,
            cols_idx: list[int],
            g_const: np.ndarray,
            Wo_cols: np.ndarray,
        ) -> np.ndarray:
            """Zero-leakage pre-RMSNorm_D map using ONLY train-derived constants for gate & other dims."""
            buf = np.broadcast_to(or_other_const, (pred_cols.shape[0], pred_cols.shape[1], or_other_const.shape[-1])).copy()
            buf[:, :, cols_idx] = pred_cols
            inv_rms = 1.0 / np.sqrt(np.mean(buf * buf, axis=-1, keepdims=True) + EPS)
            o_hat = buf * inv_rms
            return (o_hat[:, :, cols_idx] * g_const) @ Wo_cols

        # Lever 1: Select linear vs pre-RMSNorm_D bGDN patching STRICTLY on train `[:vs]`,
        # ONLY when `g_act` is effectively constant on `[:vs]` (zero leakage from live `g_act[vs:]` or other cols!).
        use_prenorm = False
        g_const_pre: np.ndarray | None = None
        or_other_const: np.ndarray | None = None
        if bgdn_prenorm is not None and vs >= 4:
            or_h = bgdn_prenorm["out_raw_h"]
            p_cols = bgdn_prenorm["cols"]
            g_act = bgdn_prenorm["g_act"]
            Wo_c = bgdn_prenorm["Wo_cols"]
            if (
                or_h is not None and len(p_cols) > 0 and or_h.shape[:2] == (B, Tq)
                and float(np.std(g_act[:vs])) < 0.05
            ):
                g_const_pre = g_act[:vs].mean(axis=(0, 1), keepdims=True)
                or_other_const = or_h[:vs].mean(axis=(0, 1), keepdims=True)
                half = max(1, vs // 2)
                X_h0 = Y_feats[:half].reshape(-1, F_dim).astype(np.float64)
                X_h1 = Y_feats[half:vs].reshape(-1, F_dim).astype(np.float64)
                Y_h0 = delta_bank[:half].reshape(-1, d).astype(np.float64)
                Y_h1 = delta_bank[half:vs].reshape(-1, d).astype(np.float64)
                yh_lin_h1, _ = _fit_linear_proj(X_h0, Y_h0, X_h1)
                r2_tr_lin = _r2_multi(Y_h1, yh_lin_h1)

                OR_h0 = or_h[:half, :, p_cols].reshape(-1, len(p_cols)).astype(np.float64)
                or_hat_h1, _ = _fit_linear_proj(X_h0, OR_h0, X_h1)
                d_pre_h1 = _apply_prenorm(
                    or_hat_h1.reshape(vs - half, Tq, len(p_cols)),
                    or_other_const, p_cols, g_const_pre, Wo_c,
                )
                r2_tr_pre = _r2_multi(Y_h1, d_pre_h1.reshape(-1, d))
                if r2_tr_pre > r2_tr_lin + 0.02:
                    use_prenorm = True

        delta_true_val = torch.as_tensor(delta_bank[vs:], device=self.device, dtype=self.dtype)
        use_pos_decomp = False
        pos_mu = delta_bank[:vs].mean(axis=0, keepdims=True)

        if use_prenorm:
            assert bgdn_prenorm is not None and g_const_pre is not None and or_other_const is not None
            or_h = bgdn_prenorm["out_raw_h"]
            p_cols = bgdn_prenorm["cols"]
            Wo_c = bgdn_prenorm["Wo_cols"]
            OR_tr = or_h[:vs, :, p_cols].reshape(-1, len(p_cols)).astype(np.float64)
            or_hat_va, _ = _fit_linear_proj(X_tr, OR_tr, X_va)
            d_hat_va_np = _apply_prenorm(
                or_hat_va.reshape(B - vs, Tq, len(p_cols)),
                or_other_const, p_cols, g_const_pre, Wo_c,
            )
            r2_sub = _r2_multi(Y_va, d_hat_va_np.reshape(-1, d))
            delta_hat_val = torch.as_tensor(d_hat_va_np, device=self.device, dtype=self.dtype)
        else:
            Y_hat_va, _ = _fit_linear_proj(X_tr, Y_tr, X_va)
            r2_sub = _r2_multi(Y_va, Y_hat_va)
            if self.lst.readout == "last" and Tq > 1:
                r2_last = _r2_multi(
                    delta_bank[vs:, -1:].astype(np.float64),
                    Y_hat_va.reshape(B - vs, Tq, d)[:, -1:],
                )
                Yh_last_va, _ = _fit_linear_proj(
                    Y_feats[:vs, -1].reshape(-1, F_dim).astype(np.float64),
                    delta_bank[:vs, -1].reshape(-1, d).astype(np.float64),
                    Y_feats[vs:, -1].reshape(-1, F_dim).astype(np.float64),
                )
                r2_last_fit = _r2_multi(delta_bank[vs:, -1].astype(np.float64), Yh_last_va)
                r2_sub = max(r2_sub, r2_last, r2_last_fit)
            delta_hat_val = torch.as_tensor(
                Y_hat_va.reshape(B - vs, Tq, d), device=self.device, dtype=self.dtype
            )
            if self.lst.pos_embed and Tq > 1:
                x_var_batch = float(np.var(Y_feats[:vs], axis=0).mean())
                x_var_tot = float(np.var(Y_feats[:vs].reshape(-1, F_dim), axis=0).mean()) + 1e-12
                pos_var_frac = float(
                    np.var(pos_mu, axis=1).sum() / (float(np.var(delta_bank[:vs], axis=(0, 1)).sum()) + 1e-12)
                )
                if (x_var_batch / x_var_tot) >= 0.50 and pos_var_frac >= 0.12:
                    Y_tr_dyn = (delta_bank[:vs] - pos_mu).reshape(-1, d).astype(np.float64)
                    Yh_tr_raw, _ = _fit_linear_proj(X_tr, Y_tr, X_tr)
                    Yh_tr_dyn, _ = _fit_linear_proj(X_tr, Y_tr_dyn, X_tr)
                    if _r2_multi(Y_tr_dyn, Yh_tr_dyn) > _r2_multi(Y_tr, Yh_tr_raw) + 0.05:
                        use_pos_decomp = True
                        Y_va_dyn = (delta_bank[vs:] - pos_mu).reshape(-1, d).astype(np.float64)
                        Yh_dyn, _ = _fit_linear_proj(X_tr, Y_tr_dyn, X_va)
                        r2_sub = _r2_multi(Y_va_dyn, Yh_dyn)
                        delta_hat_val = torch.as_tensor(
                            Yh_dyn.reshape(B - vs, Tq, d) + pos_mu, device=self.device, dtype=self.dtype
                        )

        use_br = self.lst.routing_block_size > 0
        if use_br:
            site = f"L{l} {sublayer}"
            next_site = "output" if next_sub == "output" else f"L{next_l} {next_sub}"
            base_val = _slice_br_run(self.base_run, vs, B, self.device, self.dtype, (site, next_site))
            x_val = self.x[vs:]

            def _eval_delta(delta_new: torch.Tensor) -> torch.Tensor:
                ns, br_init = interp.br_state_with_delta(self.lst, base_val, site, delta_new - delta_true_val)
                return interp.interpret(
                    self.lst, x_val, start_site=ns, br_init=br_init, logits_only=True, prepared=self.prep
                ).logits
        else:
            def _eval_delta(delta_new: torch.Tensor) -> torch.Tensor:
                return self.run_from_residual(next_l, next_sub, r_after - delta_true_val + delta_new)

        lg_sym = _eval_delta(delta_hat_val)
        sym_kl, sym_tail_kl, sym_r2 = self.metrics(lg_sym)

        global_mu = delta_bank[:vs].mean(axis=(0, 1), keepdims=True)
        delta_mean = torch.as_tensor(global_mu, device=self.device, dtype=self.dtype).expand_as(delta_true_val)
        lg_mean = _eval_delta(delta_mean)
        mean_kl, mean_tail_kl, mean_r2 = self.metrics(lg_mean)

        perm_tr = rng.permutation(X_tr.shape[0])
        perm_va = rng.permutation(X_va.shape[0])
        if use_prenorm:
            assert bgdn_prenorm is not None and g_const_pre is not None and or_other_const is not None
            or_perm_va, _ = _fit_linear_proj(X_tr[perm_tr], OR_tr, X_va[perm_va])
            d_perm_np = _apply_prenorm(
                or_perm_va.reshape(B - vs, Tq, len(p_cols)),
                or_other_const, p_cols, g_const_pre, Wo_c,
            )
            delta_perm_val = torch.as_tensor(d_perm_np, device=self.device, dtype=self.dtype)
        elif use_pos_decomp:
            Yp_dyn, _ = _fit_linear_proj(X_tr[perm_tr], Y_tr_dyn, X_va[perm_va])
            delta_perm_val = torch.as_tensor(
                Yp_dyn.reshape(B - vs, Tq, d) + pos_mu, device=self.device, dtype=self.dtype
            )
        else:
            Yp_va, _ = _fit_linear_proj(X_tr[perm_tr], Y_tr, X_va[perm_va])
            delta_perm_val = torch.as_tensor(
                Yp_va.reshape(B - vs, Tq, d), device=self.device, dtype=self.dtype
            )
        lg_perm = _eval_delta(delta_perm_val)
        perm_kl, perm_tail_kl, perm_r2 = self.metrics(lg_perm)

        return {
            "subspace_r2": r2_sub,
            "causal_kl": sym_kl,
            "causal_tail_kl": sym_tail_kl,
            "causal_r2": sym_r2,
            "mean_kl": mean_kl,
            "mean_tail_kl": mean_tail_kl,
            "mean_r2": mean_r2,
            "ctrl_kl": perm_kl,
            "ctrl_tail_kl": perm_tail_kl,
            "ctrl_r2": perm_r2,
            "used_prenorm": bool(use_prenorm),
        }

    def verify_feeders_downstream_inactive(
        self,
        comp_l: int,
        comp_sublayer: str,
        feeders: list[tuple[int, np.ndarray]],
    ) -> tuple[float, float, float | None]:
        """Lever 2 causal check: JOINTLY mean-ablate upstream `feeders = [(bank_idx, delta_feeder), ...]`
        strictly AFTER `(comp_l, comp_sublayer)` on held-out `[vs:]`. Fails closed if any patch cannot apply.
        """
        if not feeders:
            return 99.0, 99.0, None
        if comp_sublayer == "attn":
            if self.lst.mlp_dim > 0 and f"L{comp_l} mlp" in self.base_run.resid:
                next_l, next_sub = comp_l, "mlp"
                r_after = self.base_run.resid[f"L{comp_l} mlp"][self.val_start :]
            elif comp_l + 1 < self.lst.n_layers:
                next_l, next_sub = comp_l + 1, "attn"
                r_after = self.base_run.resid[f"L{comp_l + 1} attn"][self.val_start :]
            else:
                next_l, next_sub = self.lst.n_layers, "output"
                r_after = self.base_run.resid["output"][self.val_start :]
        else:
            if comp_l + 1 < self.lst.n_layers:
                next_l, next_sub = comp_l + 1, "attn"
                r_after = self.base_run.resid[f"L{comp_l + 1} attn"][self.val_start :]
            else:
                next_l, next_sub = self.lst.n_layers, "output"
                r_after = self.base_run.resid["output"][self.val_start :]

        vs = self.val_start
        B = self.B
        Tq = r_after.shape[1]

        if self.lst.routing_block_size > 0:
            next_site = "output" if next_sub == "output" else f"L{next_l} {next_sub}"
            base_val = _slice_br_run(self.base_run, vs, B, self.device, self.dtype, (next_site,))
            n_fin, cp = base_val.br_state[next_site]
            br_banks = [base_val.br_banks[k].clone() for k in range(n_fin)]
            cp_new = None if cp is None else cp.clone()
            for feeder_bank_idx, delta_feeder in feeders:
                applied = False
                if 0 <= feeder_bank_idx < n_fin:
                    tb = br_banks[feeder_bank_idx]
                    mu_full = delta_feeder[:vs].mean(axis=(0, 1), keepdims=True)
                    d_b = torch.as_tensor(mu_full - delta_feeder[vs:], device=self.device, dtype=self.dtype)
                    if tb.shape[1] == 1 and d_b.shape[1] > 1:
                        d_b = d_b[:, -1:]
                    if tb.shape == d_b.shape:
                        br_banks[feeder_bank_idx] = tb + d_b
                        applied = True
                elif feeder_bank_idx == n_fin and cp_new is not None:
                    df = delta_feeder[:, -1:] if (Tq == 1 and delta_feeder.shape[1] > 1) else delta_feeder
                    if df.shape[1] == Tq:
                        mu_f = df[:vs].mean(axis=(0, 1), keepdims=True)
                        diff_t = torch.as_tensor(mu_f - df[vs:], device=self.device, dtype=self.dtype)
                        if cp_new.shape == diff_t.shape:
                            cp_new = cp_new + diff_t
                            applied = True
                if not applied:
                    return 99.0, 99.0, None
            lg_ab = interp.interpret(
                self.lst, self.x[vs:], start_site=next_site, br_init=(br_banks, cp_new),
                logits_only=True, prepared=self.prep,
            ).logits
        else:
            r_mod = r_after.clone()
            for _, delta_feeder in feeders:
                df = delta_feeder[:, -1:] if (Tq == 1 and delta_feeder.shape[1] > 1) else delta_feeder
                if df.shape[1] != Tq:
                    return 99.0, 99.0, None
                mu_f = df[:vs].mean(axis=(0, 1), keepdims=True)
                r_mod = r_mod + torch.as_tensor(mu_f - df[vs:], device=self.device, dtype=self.dtype)
            lg_ab = self.run_from_residual(next_l, next_sub, r_mod)
        return self.metrics(lg_ab)


# --- Stage 2: Weight-Driven Read Attribution & Conv Tap Typing -----------------------------------

def _classify_conv_taps(c: np.ndarray) -> tuple[str, list[int]]:
    """Classify 1D causal conv tap vector `c[0..K-1]` (`c[K-1]` = lag 0, `c[K-1-k]` = lag k)."""
    e = c.astype(np.float64) ** 2
    tot = float(e.sum())
    if tot < 1e-10:
        return "zero", []
    K = len(c)
    lags = np.arange(K - 1, -1, -1)
    fracs = e / tot
    top = int(np.argmax(fracs))
    if fracs[top] >= 0.72:
        return "shift", [int(lags[top])]
    order = np.argsort(-fracs)
    if len(order) >= 2 and fracs[order[0]] + fracs[order[1]] >= 0.85:
        i0, i1 = int(order[0]), int(order[1])
        if c[i0] * c[i1] < 0:
            return "diff", [int(lags[i0]), int(lags[i1])]
    return "smooth", [int(lags[i]) for i in order if fracs[i] >= 0.12]


def _attribute_vector(
    w: np.ndarray,
    nr_by_stream: dict[str, np.ndarray],
    nr_total: np.ndarray,
    *,
    var_frac: float = 0.08,
    max_streams: int = 2,
) -> list[tuple[str, float]]:
    """Stage 2: Return top `(stream_name, variance_share)` attributed to read vector `w ∈ R^d`."""
    if float(np.linalg.norm(w)) < 1e-6:
        return []
    wf = w.astype(np.float64)
    tot_proj = nr_total @ wf
    v_tot = float(np.var(tot_proj))
    if v_tot < 1e-9:
        return []
    scores: list[tuple[str, float]] = []
    sum_v = 0.0
    for name, nr_s in nr_by_stream.items():
        if name == "one":
            continue
        vs = float(np.var(nr_s @ wf))
        sum_v += vs
        if vs > 1e-10:
            scores.append((name, vs))
    denom = max(v_tot, sum_v, 1e-12)
    scores.sort(key=lambda kv: -kv[1])
    out: list[tuple[str, float]] = []
    for name, vs in scores:
        share = vs / denom
        if share >= var_frac:
            out.append((name, share))
        if len(out) >= max_streams:
            break
    return out


def _attribute_unit_read(
    unit_name: str,
    sides: tuple[str, ...],
    w: np.ndarray,
    nr_by_stream: dict[str, np.ndarray],
    nr_total: np.ndarray,
    in_edges_by_target: dict[str, list[dict[str, Any]]] | None,
    unit_to_stream: dict[str, str] | None,
    *,
    var_frac: float = 0.08,
    max_streams: int = 2,
) -> list[tuple[str, float]]:
    """Fuse Stage 1's real RelP incoming edges with residual variance attribution for one unit read."""
    var_attr = _attribute_vector(w, nr_by_stream, nr_total, var_frac=var_frac, max_streams=max_streams)
    if not var_attr or not in_edges_by_target or not unit_to_stream:
        return var_attr
    relp_shares: dict[str, float] = {}
    for e in in_edges_by_target.get(unit_name, ()):
        if str(e.get("side", "")) not in sides:
            continue
        src = str(e.get("source", ""))
        if src == "token":
            sname = "in"
        elif src in ("x", "pos"):
            sname = src
        else:
            sname = unit_to_stream.get(src, "")
        if sname and sname in nr_by_stream and sname != "one":
            relp_shares[sname] = relp_shares.get(sname, 0.0) + float(e.get("share", 0.0))
    if not relp_shares:
        return var_attr
    combined: dict[str, float] = {nm: 0.55 * sc for nm, sc in var_attr}
    for nm, rs in relp_shares.items():
        if rs >= 0.06:
            combined[nm] = combined.get(nm, 0.0) + 0.45 * rs
    if not combined:
        return var_attr
    ranked = sorted(combined.items(), key=lambda kv: -kv[1])
    return [(nm, sc) for nm, sc in ranked if sc >= var_frac * 0.65][:max_streams]


def _build_rep_graph(
    provenance: list[dict[str, Any]],
    ug_edges: list[dict[str, Any]],
    *,
    bos_ratios: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build a cumulative representation graph (`carry` vs `steer` edges + `inherent` vs `dependent` roots)."""
    steer_sides = {"q", "k", "B", "route", "a", "b", "router_q"}
    carry_sides = {"v", "gate", "up", "output"}

    nodes: list[dict[str, Any]] = []
    unit_to_rep: dict[str, str] = {"token": "in", "x": "x", "pos": "pos"}
    for pv in provenance:
        if pv.get("is_hole") or pv.get("kind") == "dead":
            continue
        nm = str(pv["name"])
        units = [str(u) for u in pv.get("units", [])]
        for u in units:
            base_u = u.rstrip("+-")
            unit_to_rep.setdefault(base_u, nm)
        br = None if bos_ratios is None else bos_ratios.get(nm)
        root_type = "inherent" if (br is not None and br >= 2.5) else "dependent"
        nodes.append({
            "name": nm,
            "kind": pv.get("kind"),
            "basis": pv.get("basis"),
            "layer": pv.get("layer", -1),
            "layers": pv.get("layers", [pv.get("layer", -1)]),
            "n_units": len(units),
            "root_type": root_type,
            "gloss": pv.get("gloss") or pv.get("notes", ""),
        })

    ctrl_to_targets: dict[str, list[tuple[str, float]]] = {}
    for e in ug_edges:
        side = str(e.get("side", ""))
        src_u = str(e.get("source", "")).rstrip("+-")
        dst_u = str(e.get("target", "")).rstrip("+-")
        sh = float(e.get("share", 0.0))
        if side == "route":
            dst_r = unit_to_rep.get(dst_u)
            if dst_r:
                ctrl_to_targets.setdefault(src_u, []).append((dst_r, sh))
    for e in ug_edges:
        if str(e.get("side", "")) == "B":
            src_k = str(e.get("source", "")).rstrip("+-")
            dst_q = str(e.get("target", "")).rstrip("+-")
            sh_b = float(e.get("share", 0.0))
            for dst_r, sh_r in ctrl_to_targets.get(dst_q, ()):
                ctrl_to_targets.setdefault(src_k, []).append((dst_r, sh_b * sh_r))

    agg: dict[tuple[str, str, str], dict[str, float]] = {}

    def _add_agg(src_r: str, dst_r: str, role: str, sh: float, pf: float) -> None:
        if not src_r or not dst_r or src_r == dst_r or sh <= 1e-6:
            return
        rec = agg.setdefault((src_r, dst_r, role), {"share": 0.0, "pos_w": 0.0, "neg_w": 0.0, "count": 0.0})
        rec["share"] += sh
        rec["pos_w"] += sh * pf
        rec["neg_w"] += sh * (1.0 - pf)
        rec["count"] += 1.0

    for e in ug_edges:
        src_u = str(e.get("source", "")).rstrip("+-")
        dst_u = str(e.get("target", "")).rstrip("+-")
        side = str(e.get("side", ""))
        src_r = unit_to_rep.get(src_u)
        dst_r = "output" if dst_u == "output" else unit_to_rep.get(dst_u)
        sh = float(e.get("share", 0.0))
        pf = float(e.get("pos_frac", 0.5))
        if src_r and dst_r:
            role = "steer" if side in steer_sides else ("carry" if side in carry_sides else "other")
            _add_agg(src_r, dst_r, role, sh, pf)
        elif src_r and side in ("q", "k", "a", "b", "router_q") and dst_u in ctrl_to_targets:
            for br_dst, br_sh in ctrl_to_targets[dst_u]:
                _add_agg(src_r, br_dst, "steer", sh * br_sh, pf)

    rep_edges: list[dict[str, Any]] = []
    for (src_r, dst_r, role), rec in sorted(agg.items(), key=lambda kv: -kv[1]["share"]):
        tot_w = rec["pos_w"] + rec["neg_w"]
        pf_agg = rec["pos_w"] / tot_w if tot_w > 1e-12 else 0.5
        rep_edges.append({
            "source": src_r,
            "target": dst_r,
            "role": role,
            "share": round(rec["share"], 4),
            "pos_frac": round(pf_agg, 4),
            "sign": round(2.0 * pf_agg - 1.0, 4),
            "edge_count": int(rec["count"]),
        })

    n_carry = sum(1 for e in rep_edges if e["role"] == "carry")
    n_steer = sum(1 for e in rep_edges if e["role"] == "steer")
    return {
        "nodes": nodes,
        "edges": rep_edges,
        "summary": {
            "n_reps": len(nodes),
            "n_edges": len(rep_edges),
            "n_carry_edges": n_carry,
            "n_steer_edges": n_steer,
            "n_inherent": sum(1 for n in nodes if n["root_type"] == "inherent"),
        },
    }


# --- Stage 3 Geometry Analyzers (v4 ASTs — Zero Search!) -----------------------------------------

def _eval_simple_1d_pred(expr: Any, arr: np.ndarray) -> np.ndarray:
    """Evaluate a simple v4 1D predicate AST (`=`, `<>`, `<`, `<=`, `>`, `>=`, `between?`, `and`, `*`, `abs`)."""
    if not isinstance(expr, list) or not expr:
        return arr.astype(np.float64)
    op = expr[0]
    if op == "between?" and len(expr) == 4:
        lo, hi = float(expr[1]), float(expr[3])
        return ((arr >= lo) & (arr <= hi)).astype(np.float64)
    if op == "and" and len(expr) == 3:
        a = _eval_simple_1d_pred(expr[1], arr) > 0.5
        b = _eval_simple_1d_pred(expr[2], arr) > 0.5
        return (a & b).astype(np.float64)
    if len(expr) == 3 and op in ("=", "<>", "<", "<=", ">", ">="):
        if isinstance(expr[1], (int, float)) and not isinstance(expr[1], bool):
            c = float(expr[1])
            if op == "<":
                return (c < arr).astype(np.float64)
            if op == "<=":
                return (c <= arr).astype(np.float64)
            if op == ">":
                return (c > arr).astype(np.float64)
            if op == ">=":
                return (c >= arr).astype(np.float64)
            if op == "=":
                return (np.rint(arr) == c).astype(np.float64)
            return (np.rint(arr) != c).astype(np.float64)
        c = float(expr[2])
        if op == "=":
            return (np.rint(arr) == c).astype(np.float64)
        if op == "<>":
            return (np.rint(arr) != c).astype(np.float64)
        if op == "<":
            return (arr < c).astype(np.float64)
        if op == "<=":
            return (arr <= c).astype(np.float64)
        if op == ">":
            return (arr > c).astype(np.float64)
        return (arr >= c).astype(np.float64)
    if op == "*" and len(expr) == 3 and expr[1] == expr[2]:
        c0 = float(expr[1][2]) if (isinstance(expr[1], list) and len(expr[1]) == 3 and expr[1][0] == "-" and isinstance(expr[1][2], (int, float)) and not isinstance(expr[1][2], bool)) else 0.0
        return (arr - c0) ** 2
    if op == "abs" and len(expr) == 2:
        c0 = float(expr[1][2]) if (isinstance(expr[1], list) and len(expr[1]) == 3 and expr[1][0] == "-" and isinstance(expr[1][2], (int, float)) and not isinstance(expr[1][2], bool)) else 0.0
        return np.abs(arr - c0)
    return arr.astype(np.float64)


def _analyze_1d_curve(
    s_val: np.ndarray,
    z: np.ndarray,
    s_name: str,
    s_kind: str,
    s_domain: int | None,
) -> tuple[Any, float, str] | None:
    """Derive a clean v4 1D expression `f(s)` directly from response geometry `(s_val, z)`."""
    k_norm = _normalize_kind(s_kind)
    sf = s_val.reshape(-1).astype(np.float64)
    zf = z.reshape(-1).astype(np.float64)
    if float(np.var(zf)) < 1e-10 or float(np.var(sf)) < 1e-10:
        return None

    c_lin = _corr(sf, zf)
    if c_lin * c_lin > 0.96:
        return (s_name, c_lin * c_lin, k_norm)

    if k_norm in ("int", "bool") and s_domain is not None and 2 <= s_domain <= 32:
        si = np.clip(np.rint(sf).astype(np.int64), 0, s_domain - 1)
        means = np.zeros(s_domain, dtype=np.float64)
        counts = np.zeros(s_domain, dtype=np.int64)
        for c in range(s_domain):
            m = si == c
            counts[c] = int(m.sum())
            if counts[c] > 0:
                means[c] = float(zf[m].mean())
        seen = np.where(counts > 0)[0]
        if len(seen) >= 2:
            mv = means[seen]
            hi, lo = float(mv.max()), float(mv.min())
            span = hi - lo
            if span > 1e-6:
                mid = 0.5 * (hi + lo)
                above = [int(c) for c in seen if means[c] > mid]
                below = [int(c) for c in seen if means[c] <= mid]
                if len(above) == 1:
                    ind = (si == above[0]).astype(np.float64)
                    r2_eq = _r2(zf, np.where(ind > 0.5, hi, float(mv[mv <= mid].mean())))
                    if r2_eq > 0.90:
                        return (["=", s_name, above[0]], r2_eq, "bool")
                if len(below) == 1:
                    ind = (si != below[0]).astype(np.float64)
                    r2_neq = _r2(zf, np.where(ind > 0.5, float(mv[mv > mid].mean()), lo))
                    if r2_neq > 0.90:
                        return (["<>", s_name, below[0]], r2_neq, "bool")
                if above and below:
                    if max(below) < min(above):
                        th = min(above)
                        ind = (si >= th).astype(np.float64)
                        r2_ge = _r2(zf, np.where(ind > 0.5, float(mv[mv > mid].mean()), float(mv[mv <= mid].mean())))
                        if r2_ge > 0.90:
                            return ([">=", s_name, th], r2_ge, "bool")
                    if max(above) < min(below):
                        th = min(below)
                        ind = (si < th).astype(np.float64)
                        r2_lt = _r2(zf, np.where(ind > 0.5, float(mv[mv > mid].mean()), float(mv[mv <= mid].mean())))
                        if r2_lt > 0.90:
                            return (["<", s_name, th], r2_lt, "bool")
                    a_lo, a_hi = min(above), max(above)
                    if set(above) == {c for c in seen if a_lo <= c <= a_hi}:
                        ind = ((si >= a_lo) & (si <= a_hi)).astype(np.float64)
                        r2_bd = _r2(zf, np.where(ind > 0.5, float(mv[mv > mid].mean()), float(mv[mv <= mid].mean())))
                        if r2_bd > 0.90:
                            return (["between?", a_lo, s_name, a_hi], r2_bd, "bool")

    order = np.argsort(sf)
    xs, ys = sf[order], zf[order]
    nb = min(32, max(8, len(xs) // 16))
    edges = np.linspace(0, len(xs), nb + 1, dtype=int)
    bx_l, by_l = [], []
    for i in range(nb):
        if edges[i + 1] > edges[i]:
            bx_l.append(float(xs[edges[i] : edges[i + 1]].mean()))
            by_l.append(float(ys[edges[i] : edges[i + 1]].mean()))
    if len(bx_l) < 4:
        return None
    bx, by = np.array(bx_l), np.array(by_l)
    nb = len(bx)
    span_y = float(by.max() - by.min())
    if span_y < 1e-6:
        return None

    mid_y = 0.5 * (float(by.max()) + float(by.min()))
    cross = np.where(np.diff(np.signbit(by - mid_y)))[0]
    if len(cross) == 1:
        ci = int(cross[0])
        th = _round_clean(0.5 * (float(bx[ci]) + float(bx[ci + 1])))
        for op, cond in ((">", sf > th), ("<", sf < th)):
            if cond.any() and (~cond).any():
                pred = np.where(cond, zf[cond].mean(), zf[~cond].mean())
                r2_st = _r2(zf, pred)
                if r2_st > 0.88:
                    return ([op, s_name, th], r2_st, "bool")

    if len(cross) == 2:
        c0, c1 = int(cross[0]), int(cross[1])
        lo = _round_clean(0.5 * (float(bx[c0]) + float(bx[c0 + 1])))
        hi = _round_clean(0.5 * (float(bx[c1]) + float(bx[c1 + 1])))
        if lo < hi:
            band = (sf > lo) & (sf < hi)
            if band.any() and (~band).any():
                pred = np.where(band, zf[band].mean(), zf[~band].mean())
                r2_b = _r2(zf, pred)
                if r2_b > 0.86:
                    return (["and", ["<", lo, s_name], ["<", s_name, hi]], r2_b, "bool")

    idx_ext = int(np.argmin(by)) if (by[0] + by[-1]) > 2 * by.min() else int(np.argmax(by))
    if 1 <= idx_ext <= nb - 2:
        c0 = _round_clean(float(bx[idx_ext]), tol=0.12)
        ds = sf - c0
        c_sq = _corr(ds * ds, zf)
        c_ab = _corr(np.abs(ds), zf)
        r2_sq, r2_ab = c_sq * c_sq, c_ab * c_ab
        inner = s_name if c0 == 0 else ["-", s_name, c0]
        if max(r2_sq, r2_ab) > 0.91:
            if r2_sq >= r2_ab:
                return (["*", inner, inner], r2_sq, "real")
            return (["abs", inner], r2_ab, "real")

    return None


def _analyze_2d_surface(
    s1: LedgerStream,
    s2: LedgerStream,
    z: np.ndarray,
) -> tuple[Any, float, str] | None:
    """Derive a clean v4 2-stream expression `f(s1, s2)` directly from geometry."""
    a = s1.sym.reshape(-1).astype(np.float64)
    b = s2.sym.reshape(-1).astype(np.float64)
    zf = z.reshape(-1).astype(np.float64)
    if float(np.var(zf)) < 1e-10:
        return None

    X_lin = np.stack([a, b, np.ones_like(a)], axis=1)
    coef, *_ = np.linalg.lstsq(X_lin, zf, rcond=None)
    r2_lin = _r2(zf, X_lin @ coef)
    if r2_lin > 0.96:
        c1, c2 = float(coef[0]), float(coef[1])
        if abs(c1) > 1e-4 and abs(c2) > 1e-4:
            ratio = c2 / c1
            out_k = "int" if (s1.kind == "int" and s2.kind == "int") else "real"
            if abs(ratio - 1.0) < 0.15:
                return (["+", s1.name, s2.name], r2_lin, out_k)
            if abs(ratio + 1.0) < 0.15:
                return (["-", s1.name, s2.name], r2_lin, out_k)
            return (["+", s1.name, ["*", s2.name, _round_clean(ratio)]], r2_lin, "real")

    if s1.kind == "bool" and s2.kind == "bool":
        ba, bb = a > 0.5, b > 0.5
        tt = {}
        for va in (0, 1):
            for vb in (0, 1):
                m = (ba == bool(va)) & (bb == bool(vb))
                tt[(va, vb)] = float(zf[m].mean()) if m.any() else 0.0
        vals = list(tt.values())
        mid = 0.5 * (max(vals) + min(vals))
        bits = tuple(1 if tt[(va, vb)] > mid else 0 for va in (0, 1) for vb in (0, 1))
        table_map = {
            (0, 0, 0, 1): ["and", s1.name, s2.name],
            (1, 1, 1, 0): ["not", ["and", s1.name, s2.name]],
            (0, 1, 1, 1): ["or", s1.name, s2.name],
            (1, 0, 0, 0): ["not", ["or", s1.name, s2.name]],
            (0, 1, 1, 0): ["<>", s1.name, s2.name],
            (1, 0, 0, 1): ["=", s1.name, s2.name],
            (0, 0, 1, 0): ["and", s1.name, ["not", s2.name]],
            (0, 1, 0, 0): ["and", ["not", s1.name], s2.name],
        }
        if bits in table_map:
            pred_b = np.array([bits[(1 if xa else 0) * 2 + (1 if xb else 0)] for xa, xb in zip(ba, bb)], dtype=np.float64)
            r2_b = _corr(pred_b, zf) ** 2
            if r2_b > 0.90:
                return (table_map[bits], r2_b, "bool")

    r2_mul = _corr(a * b, zf) ** 2
    diff = a - b
    r2_sqd = _corr(diff * diff, zf) ** 2
    r2_abd = _corr(np.abs(diff), zf) ** 2
    if max(r2_sqd, r2_abd) > 0.91 and max(r2_sqd, r2_abd) > r2_lin + 0.08 and max(r2_sqd, r2_abd) >= r2_mul:
        if r2_sqd >= r2_abd:
            return (["*", ["-", s1.name, s2.name], ["-", s1.name, s2.name]], r2_sqd, "real")
        return (["abs", ["-", s1.name, s2.name]], r2_abd, "real")
    if r2_mul > 0.92 and r2_mul > r2_lin + 0.08:
        return (["*", s1.name, s2.name], r2_mul, "real")

    r2_min = _corr(np.minimum(a, b), zf) ** 2
    r2_max = _corr(np.maximum(a, b), zf) ** 2
    if max(r2_min, r2_max) > 0.94 and max(r2_min, r2_max) > r2_lin + 0.05:
        if r2_min >= r2_max:
            return (["min", s1.name, s2.name], r2_min, "real")
        return (["max", s1.name, s2.name], r2_max, "real")

    for op, cond in (
        ("<", a < b),
        ("<=", a <= b),
        (">", a > b),
        (">=", a >= b),
        ("=", np.abs(a - b) < 0.25),
    ):
        if cond.any() and (~cond).any():
            r2_c = _corr(cond.astype(np.float64), zf) ** 2
            if r2_c > 0.90 and r2_c > r2_lin + 0.05:
                return ([op, s1.name, s2.name], r2_c, "bool")

    return None


def _derive_1d_bin_readout(s_val: np.ndarray, logits: np.ndarray, s_name: Any, n_classes: int) -> tuple[Any, float] | None:
    """Derive v4 `(bin s (vec c1 ... ck))` directly from contiguous class intervals along 1D stream `s`."""
    sf = s_val.reshape(-1).astype(np.float64)
    preds = logits.reshape(-1, n_classes).argmax(-1)
    if float(np.var(sf)) < 1e-10:
        return None
    present = sorted(set(int(c) for c in preds))
    if len(present) < 2 or present[-1] >= n_classes:
        return None
    if present != list(range(present[0], present[-1] + 1)):
        return None

    meds = [float(np.median(sf[preds == c])) for c in present]
    inc = all(meds[i] < meds[i + 1] for i in range(len(meds) - 1))
    dec = all(meds[i] > meds[i + 1] for i in range(len(meds) - 1))
    if not (inc or dec):
        return None

    s_eff = sf if inc else -sf
    expr_s = s_name if inc else ["-", s_name]
    cuts: list[int | float] = []
    for i in range(len(present) - 1):
        c_lo, c_hi = present[i], present[i + 1]
        v_lo = s_eff[preds == c_lo]
        v_hi = s_eff[preds == c_hi]
        th = 0.5 * (float(np.quantile(v_lo, 0.95)) + float(np.quantile(v_hi, 0.05)))
        cuts.append(_round_clean(th, tol=0.08))
    if present[0] > 0 and cuts:
        step = float(cuts[1] - cuts[0]) if len(cuts) >= 2 else 1.0
        if step <= 0:
            return None
        prefix = [_round_clean(float(cuts[0]) - step * (present[0] - j), tol=0.08) for j in range(present[0])]
        cuts = prefix + cuts
    if any(float(cuts[i]) >= float(cuts[i + 1]) for i in range(len(cuts) - 1)):
        return None
    b_idx = np.digitize(s_eff, cuts)
    agree = float((b_idx == preds).mean())
    if agree >= 0.95:
        return (["bin", expr_s, ["vec", *cuts]], agree)
    return None


# --- Stage 3a: bTGA Bilinear Kernel Algebraic Factoring (v4 Native) ------------------------------

def _factor_discrete_score_table(
    M: np.ndarray,
    counts: np.ndarray,
    u_name: Any,
    v_name: Any,
    u_is_pos: bool,
    v_is_pos: bool,
    n_seq: int,
    *,
    u_kind: str = "int",
    v_kind: str = "int",
) -> tuple[Any, float, bool] | None:
    """Factor a `U x V` bilinear score table `M[a, b]` algebraically into a v4 score factor.

    Returns `(factor_expr, margin_or_span, is_bool_pred)`.
    Uses v4 `(at j expr)`, `(between? ...)`, and `(paired? (vec ...) (vec ...) q (at j k))`.
    """
    U, V = M.shape
    seen_rows = np.where(counts.sum(axis=1) > 0)[0]
    seen_cols = np.where(counts.sum(axis=0) > 0)[0]
    if len(seen_rows) < 1 or len(seen_cols) < 2:
        return None
    Ms = M[np.ix_(seen_rows, seen_cols)]
    span = float(Ms.max() - Ms.min())
    if span < 0.05:
        return None

    at_v: Any = ["at", "j", v_name]
    row_argmax = [int(seen_cols[int(np.argmax(M[r, seen_cols]))]) for r in seen_rows]
    row_argmin = [int(seen_cols[int(np.argmin(M[r, seen_cols]))]) for r in seen_rows]

    # 1. Constant column peak
    if len(set(row_argmax)) == 1 and len(seen_rows) >= 2:
        c0 = row_argmax[0]
        margins = [float(M[r, c0] - np.max([M[r, c] for c in seen_cols if c != c0])) for r in seen_rows]
        if float(np.median(margins)) > 0.25 * span:
            return (["=", at_v, c0], float(np.median(margins)), True)

    # 2. Bijective / permutation peak per row
    if len(seen_rows) >= 2:
        margins = []
        for r, pk in zip(seen_rows, row_argmax):
            others = [M[r, c] for c in seen_cols if c != pk]
            margins.append(float(M[r, pk] - max(others)))
        med_margin = float(np.median(margins))
        diag_exact = sum(1 for r, pk in zip(seen_rows, row_argmax) if pk == r) == len(seen_rows)
        if med_margin > 0.20 * span or (diag_exact and med_margin >= 5.0 and med_margin > 0.015 * span):
            if sum(1 for r, pk in zip(seen_rows, row_argmax) if pk == r) >= 0.9 * len(seen_rows):
                return (["=", u_name, at_v], med_margin, True)
            if u_is_pos and v_is_pos:
                if sum(1 for r, pk in zip(seen_rows, row_argmax) if pk == (n_seq - 1 - r)) >= 0.9 * len(seen_rows):
                    return (["=", ["-", ["-", "n", 1], u_name], at_v], med_margin, True)
                diffs = [int(r - pk) for r, pk in zip(seen_rows, row_argmax) if r > pk]
                if diffs:
                    c_sh = int(round(float(np.median(diffs))))
                    if c_sh > 0:
                        elig = [(r, pk) for r, pk in zip(seen_rows, row_argmax) if r >= c_sh]
                        if len(elig) >= 2 and sum(1 for r, pk in elig if pk == r - c_sh) >= 0.9 * len(elig):
                            return (["=", ["-", u_name, c_sh], at_v], med_margin, True)
                rots = [(int(pk) - int(r)) % n_seq for r, pk in zip(seen_rows, row_argmax)]
                c_rot = max(set(rots), key=rots.count)
                if 0 < c_rot < n_seq and rots.count(c_rot) >= 0.9 * len(seen_rows):
                    return (["=", ["%", ["+", u_name, c_rot], "n"], at_v], med_margin, True)

    # 3. Unique diagonal minimum `(<> u (at j v))`
    if U == V and len(seen_rows) >= 2:
        if sum(1 for r, mn in zip(seen_rows, row_argmin) if mn == r) >= 0.9 * len(seen_rows):
            margins = [float(min(M[r, c] for c in seen_cols if c != r) - M[r, r]) for r in seen_rows]
            if float(np.median(margins)) > 0.25 * span:
                return (["<>", u_name, at_v], float(np.median(margins)), True)

    # 4. Triangular / positional window mask (using v4 `between?`)
    seen_pairs = [(int(r), int(c)) for r in seen_rows for c in seen_cols if counts[r, c] > 0]
    if len(seen_pairs) >= 4:
        def _match_pred(pred_fn) -> float:
            target = np.array([1.0 if pred_fn(r, c) else 0.0 for r, c in seen_pairs])
            if target.std() < 1e-6:
                return 0.0
            vals = np.array([M[r, c] for r, c in seen_pairs])
            return _corr(target, vals) ** 2

        best_op, best_r2 = None, 0.0
        for expr_c, fn in (
            (["<", at_v, u_name], lambda r, c: c < r),
            (["<=", at_v, u_name], lambda r, c: c <= r),
            ([">", at_v, u_name], lambda r, c: c > r),
            ([">=", at_v, u_name], lambda r, c: c >= r),
        ):
            r2_p = _match_pred(fn)
            if r2_p > best_r2:
                best_op, best_r2 = expr_c, r2_p
        if u_is_pos and v_is_pos:
            mid_v = 0.5 * (float(Ms.max()) + float(Ms.min()))
            hi_diffs = [r - c for r, c in seen_pairs if c <= r and M[r, c] > mid_v]
            if hi_diffs:
                w_est = int(max(hi_diffs))
                if 0 < w_est < n_seq - 1:
                    r2_w = _match_pred(lambda r, c, w=w_est: (r - w) <= c <= r)
                    if r2_w > best_r2:
                        best_op, best_r2 = ["between?", ["-", u_name, w_est], at_v, u_name], r2_w
        if best_op is not None and best_r2 > 0.85:
            return (best_op, span, True)

    # 5. Sparse non-bijective finite discrete relation -> v4 `(paired? (vec k0 ...) (vec v0 ...) u (at j v))`!
    if len(seen_pairs) >= 4:
        vals_sp = np.array([M[r, c] for r, c in seen_pairs], dtype=np.float64)
        hi_v, lo_v = float(vals_sp.max()), float(vals_sp.min())
        mid_v = 0.5 * (hi_v + lo_v)
        hi_pairs = [(r, c) for (r, c), vv in zip(seen_pairs, vals_sp.tolist()) if vv > mid_v]
        max_pairs = min(16, max(2, len(seen_pairs) // 3))
        if 2 <= len(hi_pairs) <= max_pairs:
            # Verify bimodal separation (high pairs clearly separated from low pairs)
            lo_vals = [vv for vv in vals_sp.tolist() if vv <= mid_v]
            hi_vals = [vv for vv in vals_sp.tolist() if vv > mid_v]
            if lo_vals and hi_vals:
                gap = float(min(hi_vals) - max(lo_vals))
                target_p = np.array([1.0 if vv > mid_v else 0.0 for vv in vals_sp.tolist()])
                r2_pair = _corr(target_p, vals_sp) ** 2
                if r2_pair > 0.88 and gap > 0.25 * span:
                    ks_vec = ["vec", *[r for r, _ in hi_pairs]]
                    vs_vec = ["vec", *[c for _, c in hi_pairs]]
                    return (["paired?", ks_vec, vs_vec, u_name, at_v], gap, True)

    # 6. Exponential positional decay `(* (- lam) (- u (at j v)))` on causal pairs c <= r
    if u_is_pos and v_is_pos:
        dists = [float(r - c) for r, c in seen_pairs if c <= r]
        vals = [float(M[r, c]) for r, c in seen_pairs if c <= r]
        if len(dists) >= 4:
            da, va = np.array(dists), np.array(vals)
            if da.std() > 1e-6 and va.std() > 1e-6:
                slope, intercept = np.polyfit(da, va, 1)
                r2_e = _r2(va, slope * da + intercept)
                if r2_e > 0.94 and slope < -0.05:
                    lam = _round_clean(-slope)
                    return (["*", ["-", lam], ["-", u_name, at_v]], span, False)

    # 7. Rank-1 & Rank-2 split-Q/K bilinear outer product -> v4 `(if (and q_pred (at j k_pred)) 1.0 0.0)`
    Mc = Ms - Ms.mean()
    U_svd, S_svd, Vt_svd = np.linalg.svd(Mc, full_matrices=False)
    tot_sv2 = max(1e-12, float(np.sum(S_svd**2)))
    if len(S_svd) >= 1 and float(S_svd[0] ** 2 / tot_sv2) > 0.88:
        u1, v1 = U_svd[:, 0], Vt_svd[0]
        if np.max(np.abs(u1)) > 1e-6 and np.max(np.abs(v1)) > 1e-6:
            if u1[np.argmax(np.abs(u1))] < 0:
                u1, v1 = -u1, -v1
            u_res = _analyze_1d_curve(seen_rows.astype(np.float64), u1, u_name, u_kind, U)
            v_res = _analyze_1d_curve(seen_cols.astype(np.float64), v1, v_name, v_kind, V)
            if u_res is not None and v_res is not None and u_res[2] == "bool" and v_res[2] == "bool":
                return (["and", u_res[0], ["at", "j", v_res[0]]], span, True)
    elif len(S_svd) >= 2 and float((S_svd[0] ** 2 + S_svd[1] ** 2) / tot_sv2) > 0.92:
        steers: list[Any] = []
        for rk in range(2):
            ur, vr = U_svd[:, rk], Vt_svd[:, rk] if False else Vt_svd[rk]
            if np.max(np.abs(ur)) <= 1e-6 or np.max(np.abs(vr)) <= 1e-6:
                continue
            if ur[np.argmax(np.abs(ur))] < 0:
                ur, vr = -ur, -vr
            u_r = _analyze_1d_curve(seen_rows.astype(np.float64), ur, u_name, u_kind, U)
            v_r = _analyze_1d_curve(seen_cols.astype(np.float64), vr, v_name, v_kind, V)
            if u_r is not None and v_r is not None and u_r[2] == "bool" and v_r[2] == "bool":
                steers.append(["if", ["and", u_r[0], ["at", "j", v_r[0]]], 1.0, 0.0])
        if len(steers) == 2:
            return (["+", steers[0], steers[1]], span, False)

    return None


def _factor_btga_head_kernel(
    lst: asm.Listing,
    l: int,
    h: int,
    ly: asm.Layer,
    layer_cache: dict[str, Any],
    ledger: dict[str, LedgerStream],
    nr_by_stream: dict[str, np.ndarray],
    nr_total: np.ndarray,
    vs: int,
    cfg: DecompileConfig,
    in_edges_by_target: dict[str, list[dict[str, Any]]] | None = None,
    unit_to_stream: dict[str, str] | None = None,
) -> _KernelInfo:
    """Stage 3a: Pair-credit-guided v4 algebraic factoring of `bTGA` Q/K/B_h units on train split `[:vs]`."""
    D = ly.head_dim
    A_h = layer_cache["A"][:vs, h].detach().cpu().numpy().astype(np.float64)  # [vs, Tq, T]
    B_tr, Tq, T = A_h.shape

    if lst.causal:
        if Tq == 1:
            A_unif = np.full((1, 1, T), 1.0 / T, dtype=np.float64)
            valid_mask = np.ones((B_tr, 1, T), dtype=bool)
        else:
            tril = np.tril(np.ones((T, T), dtype=np.float64))
            A_unif = (tril / tril.sum(axis=-1, keepdims=True))[None]
            valid_mask = np.broadcast_to(np.tril(np.ones((T, T), dtype=bool))[None], (B_tr, T, T))
    else:
        A_unif = np.full((1, Tq, T), 1.0 / T, dtype=np.float64)
        valid_mask = np.ones((B_tr, Tq, T), dtype=bool)

    active_q = [i for i in range(D) if np.linalg.norm(ly.q[h, i]) > cfg.active_eps]
    active_k = [j for j in range(D) if np.linalg.norm(ly.k[h, j]) > cfg.active_eps]
    qk_units = [f"L{l} Q {h}.{i}" for i in active_q] + [f"L{l} K {h}.{j}" for j in active_k]
    gamma_dof = sum(1 for i in active_q if abs(float(ly.gamma[h, i]) - 1.0) > cfg.active_eps) if ly.gamma is not None else 0
    qk_dof = (
        sum(_nnz(ly.q[h, i], cfg.active_eps) for i in active_q)
        + sum(_nnz(ly.k[h, j], cfg.active_eps) for j in active_k)
        + _nnz(ly.B[h][np.ix_(active_q, active_k)] if (active_q and active_k) else None, cfg.active_eps)
        + gamma_dof
    )

    if not active_q or not active_k or float(np.max(np.abs(A_h - A_unif))) < 0.03:
        return _KernelInfo(expr="uniform", score_expr=0, kind="uniform", units=qk_units, bank_dof=qk_dof)

    credit_mask: np.ndarray | None = None
    if Tq == T:
        rms_c, _ = lens.btga_pair_credits(
            ly, layer_cache["q"][:vs], layer_cache["k"][:vs], layer_cache["A"][:vs], causal=lst.causal,
        )
        c_h = rms_c[h].detach().cpu().numpy()
        c_max = float(c_h.max()) if c_h.size else 0.0
        if c_max > 1e-6:
            credit_mask = c_h >= (0.015 * c_max)
            active_q = [i for i in active_q if bool(credit_mask[i].any())]
            active_k = [j for j in active_k if bool(credit_mask[:, j].any())]
            if not active_q or not active_k:
                return _KernelInfo(expr="uniform", score_expr=0, kind="uniform", units=qk_units, bank_dof=qk_dof)

    nr_q_tot = nr_total[:, -1:] if (Tq == 1 and nr_total.shape[1] > 1) else nr_total
    nr_q_map = {
        nm: (arr[:, -1:] if (Tq == 1 and arr.shape[1] > 1) else arr)
        for nm, arr in nr_by_stream.items()
    }

    # Allow `max_streams = 2` for Q/K attribution so affine 2-stream combos (e.g. `pos - k`, `x - mu`) work!
    q_attr_raw = {
        i: _attribute_unit_read(
            f"L{l} Q {h}.{i}", ("q",), ly.q[h, i], nr_q_map, nr_q_tot,
            in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=2,
        )
        for i in active_q
    }
    k_attr_raw = {
        j: _attribute_unit_read(
            f"L{l} K {h}.{j}", ("k",), ly.k[h, j], nr_by_stream, nr_total,
            in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=2,
        )
        for j in active_k
    }

    # Build virtual 2-stream affine key/query entries when 2 real/int streams both carry >= 20% read variance
    virtual_streams: dict[str, LedgerStream] = {}

    def _resolve_stream_key(attr_list: list[tuple[str, float]], w_vec: np.ndarray, nr_t: np.ndarray, is_q: bool) -> str:
        if not attr_list:
            return "one"
        if len(attr_list) == 1 or attr_list[1][1] < 0.08:
            return attr_list[0][0]
        s1_n, s2_n = attr_list[0][0], attr_list[1][0]
        s1, s2 = ledger.get(s1_n), ledger.get(s2_n)
        if s1 is None or s2 is None or s1.kind == "vec" or s2.kind == "vec":
            return s1_n
        proj = nr_t @ w_vec.astype(np.float64)
        a_s = s1.sym[:vs, -1:] if (is_q and Tq == 1 and s1.sym.shape[1] > 1) else s1.sym[:vs]
        b_s = s2.sym[:vs, -1:] if (is_q and Tq == 1 and s2.sym.shape[1] > 1) else s2.sym[:vs]
        s1_tmp = LedgerStream(s1_n, s1.kind, s1.expr, s1.delta, a_s, s1.domain, is_pos=s1.is_pos)
        s2_tmp = LedgerStream(s2_n, s2.kind, s2.expr, s2.delta, b_s, s2.domain, is_pos=s2.is_pos)
        res2 = _analyze_2d_surface(s1_tmp, s2_tmp, proj)
        if res2 is not None and isinstance(res2[0], list) and res2[0][:1] in (["+"], ["-"]):
            op2 = res2[0][0]
            vk = f"__combo_{op2}_{s1_n}_{s2_n}"
            if vk not in virtual_streams:
                sym_full = (s1.sym + s2.sym) if op2 == "+" else (s1.sym - s2.sym)
                virtual_streams[vk] = LedgerStream(
                    name=vk, kind="real", expr=res2[0], delta=s1.delta,
                    sym=sym_full, domain=None, is_pos=False,
                )
            return vk
        return s1_n

    q_attr = {i: _resolve_stream_key(q_attr_raw[i], ly.q[h, i], nr_q_tot, True) for i in active_q}
    k_attr = {j: _resolve_stream_key(k_attr_raw[j], ly.k[h, j], nr_total, False) for j in active_k}
    all_streams = {**ledger, **virtual_streams}

    def _stream_expr_of(sn: str) -> Any:
        if sn in virtual_streams:
            return virtual_streams[sn].expr
        return sn

    def _real_in_names(sn_set: set[str]) -> list[str]:
        out_r: set[str] = set()
        for sn in sn_set:
            if sn == "one":
                continue
            if sn in virtual_streams:
                _collect_refs(virtual_streams[sn].expr, out_r)
            else:
                out_r.add(sn)
        return sorted(r for r in out_r if r in ledger and r != "one")

    q_act = layer_cache["q"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
    k_act = layer_cache["k"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
    B_h = ly.B[h].astype(np.float64)
    inv_sqrt_D = 1.0 / math.sqrt(D)

    q_by_s: dict[str, list[int]] = {}
    for i in active_q:
        q_by_s.setdefault(q_attr[i], []).append(i)
    k_by_s: dict[str, list[int]] = {}
    for j in active_k:
        k_by_s.setdefault(k_attr[j], []).append(j)

    # Whole-head pure positional attention check (checked ONCE outside per-group loop so
    # it never duplicates factors or hides unfactored groups!)
    pos_clock_nm = next(
        (nm_p for nm_p, st_p in ledger.items() if st_p.is_pos_clock and not st_p.is_hole),
        None,
    )
    if pos_clock_nm is not None and Tq > 1:
        a_var_tot = float(np.var(A_h[valid_mask]))
        if a_var_tot > 1e-8:
            a_pos_mu = A_h.mean(axis=0, keepdims=True)
            a_pos_r2 = 1.0 - float(np.mean(((A_h - a_pos_mu) ** 2)[valid_mask])) / (a_var_tot + 1e-12)
            if a_pos_r2 >= 0.92:
                M_ap = np.log(np.clip(a_pos_mu[0], 1e-9, 1.0))
                C_ap = np.where(valid_mask[0], B_tr, 0).astype(np.int64)
                fac_ap = _factor_discrete_score_table(
                    M_ap, C_ap, pos_clock_nm, pos_clock_nm, True, True, T,
                    u_kind="int", v_kind="int",
                )
                if fac_ap is not None:
                    sc_ap = ["if", fac_ap[0], 0, float("-inf")] if fac_ap[2] else fac_ap[0]
                    top_m_ap = float(np.max(a_pos_mu[0], axis=-1).mean())
                    if top_m_ap >= 0.84:
                        return _KernelInfo(
                            expr=sc_ap, score_expr=sc_ap, kind="attend", soft=False,
                            q_streams=[pos_clock_nm], k_streams=[pos_clock_nm],
                            units=qk_units, bank_dof=qk_dof, is_bool_score=fac_ap[2],
                        )
                    sc_ap_soft = ["if", fac_ap[0], 1.0, 0.0] if fac_ap[2] else fac_ap[0]
                    return _KernelInfo(
                        expr=sc_ap_soft, score_expr=sc_ap_soft, kind="attend~", soft=True,
                        q_streams=[pos_clock_nm], k_streams=[pos_clock_nm],
                        units=qk_units, bank_dof=qk_dof, is_bool_score=fac_ap[2],
                    )

    # (factor_expr, S_grp, dyn, is_bool_pred)
    factors: list[tuple[Any, np.ndarray, float, bool]] = []
    unfactored_groups: list[tuple[float, str]] = []
    used_q: set[str] = set()
    used_k: set[str] = set()

    for qs_name, qi_list in q_by_s.items():
        for ks_name, kj_list in k_by_s.items():
            if ks_name == "one":
                continue
            B_sub = B_h[np.ix_(qi_list, kj_list)]
            if credit_mask is not None:
                B_sub = np.where(credit_mask[np.ix_(qi_list, kj_list)], B_sub, 0.0)
            if np.max(np.abs(B_sub)) <= cfg.active_eps:
                continue
            q_sub = q_act[:, :, qi_list]
            k_sub = k_act[:, :, kj_list]
            S_grp = np.matmul(np.matmul(q_sub, B_sub), np.swapaxes(k_sub, -1, -2)) * inv_sqrt_D

            # Row-center `S_grp` over valid keys to remove the softmax-invariant per-query shift `c(q_i)`!
            v_cnt = np.maximum(valid_mask.sum(axis=-1, keepdims=True), 1)
            s_row_mu = np.where(valid_mask, S_grp, 0.0).sum(axis=-1, keepdims=True) / v_cnt
            S_c = np.where(valid_mask, S_grp - s_row_mu, 0.0)

            valid_vals = S_c[valid_mask]
            dyn = float(np.quantile(valid_vals, 0.998) - np.quantile(valid_vals, 0.002))
            if dyn < 0.05:
                continue

            ks = all_streams[ks_name]
            ks_ex = _stream_expr_of(ks_name)
            ks_sym_tr = ks.sym[:vs]
            var_over_q = float(np.var(S_c, axis=1).mean()) if Tq > 1 else 0.0
            var_over_k = float(np.var(S_c, axis=2).mean())

            # 0. Per-group pure positional shortcut (`pos_R2(S_c) >= 0.90`)
            if pos_clock_nm is not None and Tq > 1 and not (qs_name == pos_clock_nm and ks_name == pos_clock_nm):
                s_var_tot = float(np.var(S_c[valid_mask]))
                if s_var_tot > 1e-8:
                    s_pos_mu = S_c.mean(axis=0, keepdims=True)
                    s_pos_r2 = 1.0 - float(np.mean(((S_c - s_pos_mu) ** 2)[valid_mask])) / (s_var_tot + 1e-12)
                    if s_pos_r2 >= 0.90:
                        M_p = s_pos_mu[0]
                        C_p = np.where(valid_mask[0], B_tr, 0).astype(np.int64)
                        fac_p = _factor_discrete_score_table(
                            M_p, C_p, pos_clock_nm, pos_clock_nm, True, True, T,
                            u_kind="int", v_kind="int",
                        )
                        if fac_p is not None:
                            factors.append((fac_p[0], S_grp, dyn, fac_p[2]))
                            used_q.add(pos_clock_nm)
                            used_k.add(pos_clock_nm)
                            continue

            # 1. Key-only score `(at j f(v))` — works for `qs == "one"`, `Tq > 1` with low `var_over_q`,
            #    and `Tq == 1` ONLY when `S_c` has negligible dependence on `qs`!
            is_tq1_q_dep = False
            if Tq == 1 and qs_name != "one" and qs_name in all_streams:
                qs_chk = all_streams[qs_name]
                if qs_chk.kind in ("real", "int", "bool"):
                    q_v1 = np.broadcast_to(qs_chk.sym[:vs, -1:], (B_tr, T)).reshape(-1)
                    k_v1 = ks_sym_tr.reshape(-1)
                    s_v1 = S_c[:, 0, :].reshape(-1)
                    X_k1 = np.stack([k_v1, np.ones_like(k_v1)], axis=1)
                    X_qk1 = np.stack([k_v1, q_v1, k_v1 * q_v1, np.ones_like(k_v1)], axis=1)
                    wk1, *_ = np.linalg.lstsq(X_k1, s_v1, rcond=None)
                    wqk1, *_ = np.linalg.lstsq(X_qk1, s_v1, rcond=None)
                    if _r2(s_v1, X_qk1 @ wqk1) > _r2(s_v1, X_k1 @ wk1) + 0.04:
                        is_tq1_q_dep = True

            try_key_only = (
                qs_name == "one"
                or (Tq > 1 and var_over_q < 0.04 * max(var_over_k, 1e-12))
                or (Tq == 1 and not is_tq1_q_dep)
            )
            if try_key_only:
                # Use raw `S_grp` first for 1D key-only curves (avoids batch-varying `s_row_mu` noise on V-shaped `|x - mean(x)|`!)
                if lst.causal and Tq == T:
                    S_key_raw = (S_grp * valid_mask).sum(axis=1) / np.maximum(valid_mask.sum(axis=1), 1)
                    S_key_c = (S_c * valid_mask).sum(axis=1) / np.maximum(valid_mask.sum(axis=1), 1)
                else:
                    S_key_raw = S_grp.mean(axis=1)
                    S_key_c = S_c.mean(axis=1)
                min_ko_r2 = 0.85 if (Tq == 1 and qs_name != "one") else 0.0
                S_key = S_key_raw
                res_1d = _analyze_1d_curve(ks_sym_tr, S_key_raw, ks_ex, ks.kind, ks.domain)
                if res_1d is None or res_1d[1] < min_ko_r2:
                    res_1d_c = _analyze_1d_curve(ks_sym_tr, S_key_c, ks_ex, ks.kind, ks.domain)
                    if res_1d_c is not None and (res_1d is None or res_1d_c[1] > res_1d[1]):
                        res_1d = res_1d_c
                        S_key = S_key_c
                if res_1d is not None and res_1d[1] >= min_ko_r2:
                    f_expr, _r2v, fk = res_1d
                    if f_expr == ks_ex or f_expr == ks_name:
                        sgn = _corr(ks_sym_tr, S_key)
                        fac = ["at", "j", ks_ex] if sgn >= 0 else ["-", ["at", "j", ks_ex]]
                        is_b = (fk == "bool")
                    else:
                        ind = _eval_simple_1d_pred(f_expr, ks_sym_tr)
                        sgn = _corr(ind, S_key)
                        f_at = ["at", "j", f_expr]
                        if fk == "bool":
                            fac = f_at if sgn >= 0 else ["not", f_at]
                            is_b = True
                        else:
                            fac = f_at if sgn >= 0 else ["-", f_at]
                            is_b = False
                    factors.append((fac, S_grp, dyn, is_b))
                    used_k.add(ks_name)
                    continue
                if ks.kind == "real":
                    c_lin = _corr(ks_sym_tr, S_key_c)
                    # Any strictly monotone `SiLU(w*x)` preserves `argmax`/`argmin` identically!
                    s_key_m = np.where(valid_mask[:, 0, :] if Tq == 1 else np.ones_like(S_key_c, dtype=bool), S_key_c, -1e9)
                    argm_s = np.argmax(s_key_m, axis=-1)
                    argm_hi = float((argm_s == np.argmax(ks_sym_tr, axis=-1)).mean())
                    argm_lo = float((argm_s == np.argmin(ks_sym_tr, axis=-1)).mean())
                    if c_lin * c_lin > 0.72 or (max(argm_hi, argm_lo) >= 0.88 and abs(c_lin) >= 0.50):
                        pos_sgn = (argm_hi >= argm_lo) if max(argm_hi, argm_lo) >= 0.88 else (c_lin >= 0)
                        fac = ["at", "j", ks_ex] if pos_sgn else ["-", ["at", "j", ks_ex]]
                        factors.append((fac, S_grp, dyn, False))
                        used_k.add(ks_name)
                        continue
                if qs_name == "one":
                    unfactored_groups.append((dyn, f"unfactored key-only score ({ks_name})"))
                    continue

            qs = all_streams[qs_name]
            qs_ex = _stream_expr_of(qs_name)
            u_vals = qs.sym[:vs, -1:] if Tq == 1 else qs.sym[:vs]
            v_vals = ks_sym_tr

            # 2. Discrete x Discrete (small table OR LM-safe observed-pair equality!)
            #    Also test secondary attributed key/query stream (e.g. `position_of`: k reads both `pos` and `in`!)
            if qs.kind in ("int", "bool") and ks.kind in ("int", "bool"):
                cand_pairs: list[tuple[str, str]] = [(qs_name, ks_name)]
                sec_k = [
                    nm_s for j_k in kj_list for nm_s, sh_s in k_attr_raw.get(j_k, ())
                    if nm_s != ks_name and nm_s in all_streams and not all_streams[nm_s].is_hole and sh_s >= 0.10
                ]
                sec_q = [
                    nm_s for i_q in qi_list for nm_s, sh_s in q_attr_raw.get(i_q, ())
                    if nm_s != qs_name and nm_s in all_streams and not all_streams[nm_s].is_hole and sh_s >= 0.10
                ]
                for sk_n in dict.fromkeys(sec_k):
                    if all_streams[sk_n].kind in ("int", "bool"):
                        cand_pairs.append((qs_name, sk_n))
                for sq_n in dict.fromkeys(sec_q):
                    if all_streams[sq_n].kind in ("int", "bool"):
                        cand_pairs.append((sq_n, ks_name))

                matched_disc = False
                for cq_n, ck_n in cand_pairs:
                    cqs, cks = all_streams[cq_n], all_streams[ck_n]
                    cqs_ex, cks_ex = _stream_expr_of(cq_n), _stream_expr_of(ck_n)
                    cu_vals = cqs.sym[:vs, -1:] if Tq == 1 else cqs.sym[:vs]
                    cv_vals = cks.sym[:vs]
                    if (
                        cqs.domain is not None and cks.domain is not None
                        and cqs.domain <= cfg.max_discrete_table and cks.domain <= cfg.max_discrete_table
                    ):
                        U_d, V_d = cqs.domain, cks.domain
                        M = np.zeros((U_d, V_d), dtype=np.float64)
                        C_tab = np.zeros((U_d, V_d), dtype=np.int64)
                        ui = np.clip(np.rint(cu_vals).astype(np.int64), 0, U_d - 1)
                        vi = np.clip(np.rint(cv_vals).astype(np.int64), 0, V_d - 1)
                        ui_b = np.broadcast_to(ui[:, :, None], (B_tr, Tq, T))
                        vi_b = np.broadcast_to(vi[:, None, :], (B_tr, Tq, T))
                        vm_tab = valid_mask
                        if cqs.is_none is not None:
                            q_nm = cqs.is_none[:vs, -1:] if Tq == 1 else cqs.is_none[:vs]
                            vm_tab = vm_tab & (~q_nm[:, :, None])
                        if cks.is_none is not None:
                            vm_tab = vm_tab & (~cks.is_none[:vs, None, :])
                        np.add.at(M, (ui_b[vm_tab], vi_b[vm_tab]), S_c[vm_tab])
                        np.add.at(C_tab, (ui_b[vm_tab], vi_b[vm_tab]), 1)
                        M = np.divide(M, np.maximum(C_tab, 1))
                        fac_res = _factor_discrete_score_table(
                            M, C_tab, cqs_ex, cks_ex, cqs.is_pos, cks.is_pos, lst.n,
                            u_kind=cqs.kind, v_kind=cks.kind,
                        )
                        if fac_res is not None:
                            factors.append((fac_res[0], S_grp, dyn, fac_res[2]))
                            used_q.add(cq_n)
                            used_k.add(ck_n)
                            matched_disc = True
                            break
                    else:
                        eq_mask = (np.rint(cu_vals[:, :, None]) == np.rint(cv_vals[:, None, :])) & valid_mask
                        neq_mask = (~eq_mask) & valid_mask
                        if eq_mask.sum() >= 5 and neq_mask.sum() >= 10:
                            r2_eq = _corr(eq_mask[valid_mask].astype(np.float64), S_c[valid_mask]) ** 2
                            diff_m = float(S_c[eq_mask].mean() - S_c[neq_mask].mean())
                            if r2_eq > 0.70 or abs(diff_m) > 0.45 * dyn:
                                op = "=" if diff_m >= 0 else "<>"
                                factors.append(([op, cqs_ex, ["at", "j", cks_ex]], S_grp, dyn, True))
                                used_q.add(cq_n)
                                used_k.add(ck_n)
                                matched_disc = True
                                break
                if matched_disc:
                    continue

            # 3. Continuous x Continuous bilinear surface on row-centered `S_c`: width-free v4 `=~` / `<~` / `<`!
            if qs.kind == "real" and ks.kind == "real":
                diff = v_vals[:, None, :] - u_vals[:, :, None]
                df, sf_v = diff[valid_mask], S_c[valid_mask]
                df_std = max(float(np.std(df)), 1e-4)
                c_lin = _corr(df, sf_v)
                best_eq_c, best_eq_r2 = 0.0, 0.0
                for tau in (0.2, 0.5, 1.0, 2.0):
                    g_k = np.exp(-0.5 * ((df / (tau * df_std)) ** 2))
                    ce = _corr(g_k, sf_v)
                    if ce * ce > best_eq_r2:
                        best_eq_c, best_eq_r2 = ce, ce * ce
                c_lap = _corr(-np.abs(df), sf_v)
                if c_lap * c_lap > best_eq_r2:
                    best_eq_c, best_eq_r2 = c_lap, c_lap * c_lap
                best_mon_c, best_mon_r2, is_step = c_lin, c_lin * c_lin, False
                for tau in (0.15, 0.4, 1.0):
                    tm = np.tanh(df / (tau * df_std))
                    cm = _corr(tm, sf_v)
                    if cm * cm > best_mon_r2:
                        best_mon_c, best_mon_r2, is_step = cm, cm * cm, (tau <= 0.2)
                c_gt0 = _corr((df > 0.0).astype(np.float64), sf_v)
                if c_gt0 * c_gt0 > best_mon_r2:
                    best_mon_c, best_mon_r2, is_step = c_gt0, c_gt0 * c_gt0, True

                if best_eq_r2 > 0.60 and best_eq_r2 >= best_mon_r2:
                    fac_e: Any = ["=~", qs_ex, ["at", "j", ks_ex]]
                    if best_eq_c < 0:
                        fac_e = ["-", 1.0, fac_e]
                    factors.append((fac_e, S_grp, dyn, False))
                    used_q.add(qs_name)
                    used_k.add(ks_name)
                    continue
                if best_mon_r2 > 0.65:
                    op_m = "<" if (is_step and best_mon_r2 > 0.80) else "<~"
                    fac_m: Any = (
                        [op_m, qs_ex, ["at", "j", ks_ex]]
                        if best_mon_c > 0
                        else [op_m, ["at", "j", ks_ex], qs_ex]
                    )
                    factors.append((fac_m, S_grp, dyn, op_m == "<"))
                    used_q.add(qs_name)
                    used_k.add(ks_name)
                    continue
                prod_qk = (u_vals[:, :, None] * v_vals[:, None, :])[valid_mask]
                c_pr = _corr(prod_qk, sf_v)
                if c_pr * c_pr > 0.72:
                    pr_e: Any = ["*", qs_ex, ["at", "j", ks_ex]]
                    if c_pr < 0:
                        pr_e = ["-", pr_e]
                    factors.append((pr_e, S_grp, dyn, False))
                    used_q.add(qs_name)
                    used_k.add(ks_name)
                    continue

            # 4. Mixed `int` (especially `pos_clock`) x `real` (or `real` x `int`):
            #    rank-to-position matching (`argsort`), bilinear `pos * x`, & causal window-argmax!
            if (qs.kind == "int" and ks.kind == "real") or (qs.kind == "real" and ks.kind == "int"):
                sf_v = S_c[valid_mask]
                matched_mixed = False
                # 4a. Rank-to-position matching: `qs` (`pos`) matches `(at j (rank ks))`!
                if qs.kind == "int" and ks.kind == "real" and Tq == T and not lst.causal:
                    rk_lt = (v_vals[:, None, :] < v_vals[:, :, None]).sum(axis=-1).astype(np.float64)
                    rk_gt = (v_vals[:, None, :] > v_vals[:, :, None]).sum(axis=-1).astype(np.float64)
                    for rk_arr, rk_ex in ((rk_lt, ["rank", ks_ex]), (rk_gt, ["rank", ["-", ks_ex]])):
                        eq_rk = (np.rint(u_vals[:, :, None]) == rk_arr[:, None, :]) & valid_mask
                        neq_rk = (~eq_rk) & valid_mask
                        if eq_rk.sum() >= 5 and neq_rk.sum() >= 10:
                            r2_rk = _corr(eq_rk[valid_mask].astype(np.float64), sf_v) ** 2
                            argm_rk = np.argmax(np.where(valid_mask, S_c, -1e9), axis=-1)
                            rk_at_argm = np.take_along_axis(rk_arr, argm_rk, axis=-1)
                            acc_rk = float((rk_at_argm == np.rint(u_vals)).mean())
                            if r2_rk > 0.72 or acc_rk >= 0.90:
                                factors.append((["=", qs_ex, ["at", "j", rk_ex]], S_grp, dyn, True))
                                used_q.add(qs_name)
                                used_k.add(ks_name)
                                matched_mixed = True
                                break
                    if matched_mixed:
                        continue
                # 4b. Causal positional window + value extremum `(if (between? (- cp w-1) (at j cp) cp) (at j ks) -inf)`!
                if qs.kind == "int" and qs.is_pos_clock and ks.kind == "real" and lst.causal and Tq == T:
                    p_q = np.arange(T)[None, :, None]
                    p_k = np.arange(T)[None, None, :]
                    for w_win in range(2, T):
                        in_w = (p_k >= (p_q - (w_win - 1))) & (p_k <= p_q)
                        if float((A_h * in_w).sum(axis=-1).mean()) >= 0.92:
                            w_mask = np.broadcast_to(in_w, S_c.shape)
                            kv_b = np.broadcast_to(v_vals[:, None, :], S_c.shape)
                            c_wk = _corr(kv_b[w_mask], S_c[w_mask])
                            if c_wk * c_wk > 0.78:
                                val_k = ["at", "j", ks_ex] if c_wk >= 0 else ["-", ["at", "j", ks_ex]]
                                w_cond = ["between?", ["-", qs_ex, w_win - 1], ["at", "j", qs_ex], qs_ex]
                                factors.append((["if", w_cond, val_k, float("-inf")], S_grp, dyn, False))
                                used_q.add(qs_name)
                                used_k.add(ks_name)
                                matched_mixed = True
                                break
                    if matched_mixed:
                        continue
                # 4c. Bilinear product `(* qs (at j ks))`
                prod_m = (u_vals[:, :, None] * v_vals[:, None, :])[valid_mask]
                c_pm = _corr(prod_m, sf_v)
                if c_pm * c_pm > 0.80:
                    pm_e: Any = ["*", ["real", qs_ex] if qs.kind == "int" else qs_ex, ["at", "j", ["real", ks_ex] if ks.kind == "int" else ks_ex]]
                    if c_pm < 0:
                        pm_e = ["-", pm_e]
                    factors.append((pm_e, S_grp, dyn, False))
                    used_q.add(qs_name)
                    used_k.add(ks_name)
                    continue

            unfactored_groups.append((dyn, f"unfactored bilinear score ({qs_name}, {ks_name})"))

    if not factors:
        if l >= 1:
            comp_ki = decompile_composite.lift_composite_btga_kernel(
                lst, l, h, A_h, valid_mask, ledger, vs, qk_units, qk_dof, _KernelInfo,
            )
            if comp_ki is not None:
                return comp_ki
        note_uf = max(unfactored_groups, key=lambda t: t[0])[1] if unfactored_groups else "non-uniform head with no factored score groups"
        return _KernelInfo(
            expr=_hole_expr(_real_in_names(set(q_attr.values()) | set(k_attr.values())), "real"),
            score_expr=None, kind="hole",
            q_streams=_real_in_names(set(q_attr.values())),
            k_streams=_real_in_names(set(k_attr.values())),
            units=qk_units, bank_dof=qk_dof, is_hole=True,
            notes=note_uf,
        )

    if unfactored_groups:
        # Allow minor tie-breaker/nuisance groups (e.g. single `pos` tie-breaker channel `K6` in `position_of`!)
        # ONLY if the factored groups already dominate dynamics OR reproduce `A_h` accurately (`TV <= 0.14`)!
        S_fact = sum(f[1] for f in factors)
        sf_m = np.where(valid_mask, S_fact, -1e9)
        sf_m = sf_m - sf_m.max(axis=-1, keepdims=True)
        ex_f = np.where(valid_mask, np.exp(sf_m), 0.0)
        A_fact = ex_f / np.maximum(ex_f.sum(axis=-1, keepdims=True), 1e-12)
        tv_fact = float(0.5 * np.abs(A_h - A_fact).sum(axis=-1).mean())
        max_uf_dyn, note_uf = max(unfactored_groups, key=lambda t: t[0])
        max_f_dyn = max(f[2] for f in factors)
        if tv_fact > 0.14 and max_uf_dyn >= 0.30 * max_f_dyn:
            if l >= 1:
                comp_ki = decompile_composite.lift_composite_btga_kernel(
                    lst, l, h, A_h, valid_mask, ledger, vs, qk_units, qk_dof, _KernelInfo,
                )
                if comp_ki is not None:
                    return comp_ki
            return _KernelInfo(
                expr=_hole_expr(_real_in_names(set(q_attr.values()) | set(k_attr.values())), "real"),
                score_expr=None, kind="hole",
                q_streams=_real_in_names(set(q_attr.values())),
                k_streams=_real_in_names(set(k_attr.values())),
                units=qk_units, bank_dof=qk_dof, is_hole=True,
                notes=note_uf,
            )

    factors.sort(key=lambda t: -t[2])
    is_bool_sc = False
    if len(factors) == 1:
        sc_expr, _, _, is_bool_sc = factors[0]
        # Detect positional decay `(* (- lam) (- pos (at j pos)))` -> soft `attend~`
        if (
            isinstance(sc_expr, list) and len(sc_expr) == 3 and sc_expr[0] == "*"
            and isinstance(sc_expr[2], list) and sc_expr[2][:1] == ["-"]
        ):
            return _KernelInfo(
                expr=sc_expr, score_expr=sc_expr, kind="ema~", soft=True,
                q_streams=_real_in_names(used_q), k_streams=_real_in_names(used_k),
                units=qk_units, bank_dof=qk_dof, is_bool_score=False,
            )
    elif len(factors) == 2:
        (f1, _s1, d1, b1), (f2, _s2, d2, b2) = factors
        if b1 and d1 > 1.5 * d2:
            sc_expr = ["if", f1, (["if", f2, 0, float("-inf")] if b2 else f2), float("-inf")]
            is_bool_sc = False
        elif b1 and b2:
            sc_expr = ["and", f1, f2]
            is_bool_sc = True
        else:
            f1_num = ["if", f1, 1.0, 0.0] if b1 else f1
            f2_num = ["if", f2, 1.0, 0.0] if b2 else f2
            sc_expr = ["+", ["*", 100.0, f1_num], f2_num] if d1 > 1.8 * d2 else ["+", f1_num, f2_num]
            is_bool_sc = False
    else:
        acc_e: Any = None
        for idx_f, (f_i, _si, _di, bi) in enumerate(reversed(factors)):
            fn = ["if", f_i, 1.0, 0.0] if bi else f_i
            if acc_e is None:
                acc_e = fn
            else:
                acc_e = ["if", f_i, acc_e, float("-inf")] if bi else ["+", ["*", 100.0, fn], acc_e]
        sc_expr = acc_e
        is_bool_sc = False

    S_raw = sum(f[1] for f in factors)
    S_masked_hi = np.where(valid_mask, S_raw, -1e9)
    s_max = S_masked_hi.max(axis=-1, keepdims=True)
    is_top = valid_mask & (S_raw >= (s_max - 0.15))
    if is_bool_sc:
        # For boolean filter kernels (e.g. `(= pos (at j in))` in `position_of`), queries with NO matching key
        # have flat scores (mapping to `'none`); evaluate sharpness on queries that actually have a peak!
        S_masked_lo = np.where(valid_mask, S_raw, 1e9)
        s_span_q = s_max - S_masked_lo.min(axis=-1, keepdims=True)
        has_pk = s_span_q[..., 0] > max(1.0, 0.25 * float(np.quantile(s_span_q, 0.95)))
        if has_pk.any():
            top_mass = float((A_h * is_top).sum(axis=-1)[has_pk].mean())
        else:
            top_mass = float((A_h * is_top).sum(axis=-1).mean())
    else:
        top_mass = float((A_h * is_top).sum(axis=-1).mean())

    anti = False
    if isinstance(sc_expr, list) and sc_expr[0] == "-" and len(sc_expr) == 2:
        neg_masked = np.where(valid_mask, -S_raw, -1e9)
        s_inner_max = neg_masked.max(axis=-1, keepdims=True)
        is_inner_max = valid_mask & ((-S_raw) >= (s_inner_max - 0.15))
        inner_max_mass = float((A_h * is_inner_max).sum(axis=-1).mean())
        eff_keys = float(np.exp(-np.sum(np.where(valid_mask, A_h * np.log(np.clip(A_h, 1e-12, 1.0)), 0.0), axis=-1)).mean())
        if inner_max_mass < 0.06 and eff_keys > 1.6:
            anti = True
            sc_expr = sc_expr[1]

    if anti:
        temp_est = 1.0
        prefer_hard = top_mass < 0.55
        if (
            isinstance(sc_expr, list) and len(sc_expr) == 3 and sc_expr[0] == "at"
            and isinstance(sc_expr[2], str) and sc_expr[2] in ledger
        ):
            kv = ledger[sc_expr[2]].sym[:vs]
            logA = np.log(np.clip(A_h, 1e-12, 1.0))
            cnt = np.maximum(valid_mask.sum(axis=-1, keepdims=True), 1)
            mu_l = np.where(valid_mask, logA, 0.0).sum(axis=-1, keepdims=True) / cnt
            d_logA = np.where(valid_mask, logA - mu_l, 0.0)
            kv_b = np.broadcast_to(-kv[:, None, :], d_logA.shape)
            mu_k = np.where(valid_mask, kv_b, 0.0).sum(axis=-1, keepdims=True) / cnt
            dkv = np.where(valid_mask, kv_b - mu_k, 0.0)
            denom = float(np.sum(dkv * dkv))
            if denom > 1e-8:
                slope = float(np.sum(d_logA * dkv) / denom)
                if slope > 0.05:
                    temp_est = _round_clean(1.0 / slope)
                    sc_soft = np.where(valid_mask, kv_b / float(temp_est), -1e9)
                    sc_soft = sc_soft - sc_soft.max(axis=-1, keepdims=True)
                    ex_s = np.where(valid_mask, np.exp(sc_soft), 0.0)
                    A_soft = ex_s / np.maximum(ex_s.sum(axis=-1, keepdims=True), 1e-12)
                    tv_soft = float(0.5 * np.abs(A_h - A_soft).sum(axis=-1).mean())
                    kv_pos = np.where(valid_mask, -kv_b, -1e9)
                    kv_max = kv_pos.max(axis=-1, keepdims=True)
                    non_max = valid_mask & (kv_pos < kv_max - 1e-9)
                    nm_cnt = non_max.sum(axis=-1, keepdims=True)
                    A_hard = np.where(nm_cnt > 0, non_max / np.maximum(nm_cnt, 1), valid_mask / cnt)
                    tv_hard = float(0.5 * np.abs(A_h - A_hard).sum(axis=-1).mean())
                    prefer_hard = tv_hard < tv_soft
        if prefer_hard:
            return _KernelInfo(
                expr=sc_expr, score_expr=sc_expr, kind="anti", anti=True, soft=False,
                q_streams=_real_in_names(used_q), k_streams=_real_in_names(used_k),
                units=qk_units, bank_dof=qk_dof, is_bool_score=False,
            )
        return _KernelInfo(
            expr=sc_expr, score_expr=sc_expr, kind="anti~", anti=True, soft=True, temp=float(temp_est),
            q_streams=_real_in_names(used_q), k_streams=_real_in_names(used_k),
            units=qk_units, bank_dof=qk_dof, is_bool_score=False,
        )

    if top_mass >= 0.84:
        eff_sc = ["if", sc_expr, 0, float("-inf")] if is_bool_sc else sc_expr
        return _KernelInfo(
            expr=eff_sc, score_expr=eff_sc, kind="attend", anti=False, soft=False,
            q_streams=_real_in_names(used_q), k_streams=_real_in_names(used_k),
            units=qk_units, bank_dof=qk_dof, is_bool_score=is_bool_sc,
        )
    eff_sc_soft = ["if", sc_expr, 1.0, 0.0] if is_bool_sc else sc_expr
    return _KernelInfo(
        expr=eff_sc_soft, score_expr=eff_sc_soft, kind="attend~", anti=False, soft=True,
        q_streams=_real_in_names(used_q), k_streams=_real_in_names(used_k),
        units=qk_units, bank_dof=qk_dof, is_bool_score=is_bool_sc,
    )


# --- Stage 3b: bGDN Pre-Gate Regime Lifting (v4 Native) ------------------------------------------

def _try_lift_bgdn_head(
    lst: asm.Listing,
    l: int,
    h: int,
    ly: asm.Layer,
    layer_cache: dict[str, Any],
    ledger: dict[str, LedgerStream],
    nr_by_stream: dict[str, np.ndarray],
    nr_total: np.ndarray,
    x_tr: torch.Tensor,
    vs: int,
    cfg: DecompileConfig,
    in_edges_by_target: dict[str, list[dict[str, Any]]] | None = None,
    unit_to_stream: dict[str, str] | None = None,
    r_in_tr: torch.Tensor | None = None,
) -> list[tuple[Any, str, int | None, list[int], str, bool]]:
    """Stage 3b: Derive v4 candidate `(expr, kind, domain, ov_cols, note, is_pos)` circuits on `[:vs]`."""
    D = ly.head_dim
    active_ov = [c for c in range(D) if np.linalg.norm(ly.ov[h, c, 2]) > cfg.active_eps]
    if not active_ov:
        return []

    alpha_h = layer_cache["alpha"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
    beta_h = layer_cache["beta"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
    o_h = layer_cache["o"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
    ov_h = layer_cache["ov"][:vs, :, h * D : (h + 1) * D].detach().cpu().numpy().astype(np.float64)
    k_h = layer_cache["k"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
    B_tr, Tq, _ = o_h.shape
    T = alpha_h.shape[1]

    # True DeltaNet effective recurrence physics: S_t = alpha_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
    # Use median over time so 4-tap conv zero-padding transients at `t = 0, 1` don't skew steady-state `k_const`!
    if T >= 2:
        k_dot_prev = np.sum(k_h[:, 1:] * k_h[:, :-1], axis=-1)
        k_const = float(np.median(k_dot_prev))
        rho_eff_arr = alpha_h[:, 1:] * (1.0 - beta_h[:, 1:] * (k_dot_prev ** 2))
        rho_eff_med = float(np.median(rho_eff_arr))
        rho_eff_std = float(np.std(rho_eff_arr))
    else:
        k_const = 1.0
        rho_eff_arr = alpha_h * (1.0 - beta_h)
        rho_eff_med = float(np.median(rho_eff_arr))
        rho_eff_std = float(np.std(rho_eff_arr))

    nr_q = nr_total[:, -1:] if (Tq == 1 and nr_total.shape[1] > 1) else nr_total
    nr_q_map = {k: (v[:, -1:] if Tq == 1 and v.shape[1] > 1 else v) for k, v in nr_by_stream.items()}

    def _maybe_wrap_bgdn_gate(
        ex: Any, kind: str, dom: int | None, cols: list[int], note: str, is_p: bool
    ) -> tuple[Any, str, int | None, list[int], str, bool]:
        """If `W_g` cleanly binary-gates `cols` on a non-hole stream (e.g. `(= in 1)`), wrap as `(if pred ex 0)`."""
        if not cols or kind in ("vec", "dict"):
            return (ex, kind, dom, cols, note, is_p)
        g_stack = np.stack([
            1.0 / (1.0 + np.exp(-np.clip(nr_q @ ly.ov[h, c, 0].astype(np.float64), -40.0, 40.0)))
            for c in cols
        ], axis=-1)
        g_mean = g_stack.mean(axis=-1)
        if float(np.std(g_mean)) < 0.22:
            return (ex, kind, dom, cols, note, is_p)
        c_g0 = max(cols, key=lambda c: float(np.linalg.norm(ly.ov[h, c, 0])))
        g_at = _attribute_unit_read(
            f"L{l} OV {h}.{c_g0}", ("gate",), ly.ov[h, c_g0, 0], nr_q_map, nr_q,
            in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
        )
        if not g_at:
            return (ex, kind, dom, cols, note, is_p)
        gn = g_at[0][0]
        gs = ledger.get(gn)
        if gs is None or gs.is_hole or gs.kind in ("vec", "dict"):
            return (ex, kind, dom, cols, note, is_p)
        gs_q = gs.sym[:vs, -1:] if (Tq == 1 and gs.sym.shape[1] > 1) else gs.sym[:vs]
        g_res = _analyze_1d_curve(gs_q, g_mean, gn, gs.kind, gs.domain)
        if g_res is None or g_res[2] != "bool":
            return (ex, kind, dom, cols, note, is_p)
        g_pred = g_res[0]
        ind = _eval_simple_1d_pred(g_pred, gs_q)
        on_m = ind > 0.5
        if on_m.any() and (~on_m).any():
            m_on = float(g_mean[on_m].mean())
            m_off = float(g_mean[~on_m].mean())
            if m_off > m_on + 0.35:
                g_pred = ["not", g_pred]
                m_on, m_off = m_off, m_on
            if m_on >= 0.55 and m_off <= 0.18:
                z_lit: Any = 0.0 if kind == "real" else (False if kind == "bool" else 0)
                return (["if", g_pred, ex, z_lit], kind, dom, cols, f"{note} (W_g gated)", False)
        return (ex, kind, dom, cols, note, is_p)

    # Lever 1: Use exact cached pre-RMSNorm_D `out_raw` directly from `base_run` when available!
    out_raw_all = layer_cache.get("out_raw")
    o_raw_h: np.ndarray | None = (
        out_raw_all[:vs, :, h].detach().cpu().numpy().astype(np.float64)
        if out_raw_all is not None
        else None
    )
    if o_raw_h is None and r_in_tr is not None and Tq == T and len(active_ov) <= 4:
        try:
            un_l = lens.unroll_bgdn_layer(ly, r_in_tr)
            o_raw_h = un_l.o_raw[:, :, h].detach().cpu().numpy().astype(np.float64)
        except Exception:
            o_raw_h = None

    def _dual_bgdn_r2(feats_3d: np.ndarray, cols_eval: list[int]) -> float:
        """Lever 1 helper: max held-out train-split R² across post-norm `o_h` and pre-norm `out_raw_h`."""
        if B_tr < 2:
            return 0.0
        half_d = max(1, B_tr // 2)
        fdim_d = feats_3d.shape[-1]
        X_d0 = feats_3d[:half_d].reshape(-1, fdim_d)
        X_d1 = feats_3d[half_d:].reshape(-1, fdim_d)
        Y_o0 = o_h[:half_d, :, cols_eval].reshape(-1, len(cols_eval))
        Y_o1 = o_h[half_d:, :, cols_eval].reshape(-1, len(cols_eval))
        yh_o, _ = _fit_linear_proj(X_d0, Y_o0, X_d1)
        best_r = _r2_multi(Y_o1, yh_o)
        if o_raw_h is not None:
            Y_r0 = o_raw_h[:half_d, :, cols_eval].reshape(-1, len(cols_eval))
            Y_r1 = o_raw_h[half_d:, :, cols_eval].reshape(-1, len(cols_eval))
            yh_r, _ = _fit_linear_proj(X_d0, Y_r0, X_d1)
            best_r = max(best_r, _r2_multi(Y_r1, yh_r))
        return best_r

    def attr_conv_read(w: np.ndarray, c_tap: np.ndarray, unit_name: str = "", side: str = "v") -> tuple[str, str, list[int]]:
        ck, lags = _classify_conv_taps(c_tap)
        if unit_name:
            at = _attribute_unit_read(
                unit_name, (side,), w, nr_by_stream, nr_total,
                in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
            )
        else:
            at = _attribute_vector(w, nr_by_stream, nr_total, var_frac=cfg.read_var_frac, max_streams=1)
        return (at[0][0] if at else "one"), ck, lags

    def wrap_lag(sname: str, ck: str, lags: list[int]) -> Any:
        if ck == "shift" and lags and lags[0] > 0:
            return ["prev", sname, lags[0]]
        if ck == "diff" and len(lags) == 2:
            a_e = sname if lags[0] == 0 else ["prev", sname, lags[0]]
            b_e = sname if lags[1] == 0 else ["prev", sname, lags[1]]
            return ["-", a_e, b_e]
        return sname

    bindings_cur = [(k, v.expr) for k, v in ledger.items() if k not in ("in", "x", "pos", "one") and not v.is_hole]
    step_stream_nm = next((nm for nm, st in ledger.items() if st.is_pos_clock and not st.is_hole), None)

    # --- Regime 0: Per-Channel NoPE Positional Splitting (`pos_cols` vs `dyn_cols`) ---
    # Avoid FM3 (treating a multi-job head as one primitive): split out OV channels whose
    # activations are >= 82% batch-invariant (`pos_R2 >= 0.82`) into a positional circuit,
    # and run input-dependent Regimes 1..4c cleanly on the remaining `dyn_cols`!
    pos_results: list[tuple[Any, str, int | None, list[int], str, bool]] = []
    if (not lst.pos_embed) and Tq == T and T >= 2:
        pos_cols: list[int] = []
        dyn_cols: list[int] = []
        for c in active_ov:
            ov_c = ov_h[:, :, c]
            o_c = o_h[:, :, c]
            pm_ov_c = ov_c.mean(axis=0, keepdims=True)
            vp_ov_c = float(np.var(pm_ov_c))
            vr_ov_c = float(np.mean((ov_c - pm_ov_c) ** 2))
            r2_ov_c = vp_ov_c / (vp_ov_c + vr_ov_c + 1e-12) if vp_ov_c > 1e-8 else 0.0
            pm_o_c = o_c.mean(axis=0, keepdims=True)
            vp_o_c = float(np.var(pm_o_c))
            vr_o_c = float(np.mean((o_c - pm_o_c) ** 2))
            r2_o_c = vp_o_c / (vp_o_c + vr_o_c + 1e-12) if vp_o_c > 1e-8 else 0.0
            if max(r2_ov_c, r2_o_c) >= 0.82:
                pos_cols.append(c)
            else:
                dyn_cols.append(c)

        if pos_cols:
            ov_sub = ov_h[:, :, pos_cols]
            o_sub = o_h[:, :, pos_cols]
            pm_ov = ov_sub.mean(axis=0, keepdims=True)
            vp_ov = float(np.var(pm_ov))
            vr_ov = float(np.mean((ov_sub - pm_ov) ** 2))
            pos_r2_ov = vp_ov / (vp_ov + vr_ov + 1e-12) if vp_ov > 1e-8 else 0.0
            pm_o = o_sub.mean(axis=0, keepdims=True)
            vp_o = float(np.var(pm_o))
            vr_o = float(np.mean((o_sub - pm_o) ** 2))
            pos_r2_o = vp_o / (vp_o + vr_o + 1e-12) if vp_o > 1e-8 else 0.0
            pos_r2 = max(pos_r2_ov, pos_r2_o)
            p_arr = ov_sub if pos_r2_ov >= pos_r2_o else o_sub
            if pos_r2 > 0.84:
                p_ref = step_stream_nm if step_stream_nm is not None else ["step-index"]
                lifted_pos: tuple[Any, str, int | None, list[int], str, bool] | None = None
                if rho_eff_med < -0.50 and k_const > 0.85:
                    par_p = (np.arange(T) % 2 == 0).astype(np.float64)[None, :]
                    flat_p = p_arr.reshape(-1, len(pos_cols))
                    _, _, Vt_p = np.linalg.svd(flat_p - flat_p.mean(0), full_matrices=False)
                    pc1_p = (flat_p @ Vt_p[0]).reshape(B_tr, T)
                    r2_par_all = _corr(pc1_p, np.broadcast_to(par_p, (B_tr, T))) ** 2
                    r2_par_ss = _corr(pc1_p[:, 2:], np.broadcast_to(par_p[:, 2:], (B_tr, T - 2))) ** 2 if T >= 5 else 0.0
                    if r2_par_all > 0.85:
                        lifted_pos = (["=", ["%", p_ref, 2], 0], "bool", 2, pos_cols, "bgdn NoPE alternating parity", False)
                    elif r2_par_ss > 0.92:
                        # Steady-state `(-1)^step` with 4-tap conv startup phase at `t = 0, 1`:
                        mu_t = pc1_p.mean(axis=0)
                        mid_t = 0.5 * (float(mu_t.max()) + float(mu_t.min()))
                        bits_t = [bool(mu_t[ti] > mid_t) for ti in range(T)]
                        even_hi = bits_t[2]
                        par_expr: Any = ["=", ["%", p_ref, 2], 0 if even_hi else 1]
                        if bits_t[0] == even_hi and bits_t[1] != even_hi:
                            ex_par_ss = par_expr
                        else:
                            b0_e: Any = "#t" if bits_t[0] else "#f"
                            b1_e: Any = "#t" if bits_t[1] else "#f"
                            ex_par_ss = ["if", ["=", p_ref, 0], b0_e, ["if", ["=", p_ref, 1], b1_e, par_expr]]
                        lifted_pos = (ex_par_ss, "bool", 2, pos_cols, "bgdn NoPE alternating parity (conv-startup)", False)
                if lifted_pos is None and B_tr >= 2:
                    half = max(1, B_tr // 2)
                    pos_idx = np.broadcast_to(np.arange(T)[None, :], (B_tr, T))
                    centroids = p_arr[:half].mean(axis=0)
                    dists = np.sum((p_arr[half:, :, None, :] - centroids[None, None, :, :]) ** 2, axis=-1)
                    pos_acc = float((dists.argmin(-1) == pos_idx[half:]).mean())
                    if pos_acc >= 0.85:
                        ex_step: Any = ["step-index"] if step_stream_nm is None else step_stream_nm
                        lifted_pos = (ex_step, "int", T, pos_cols, f"bgdn NoPE step-index (probe={pos_acc:.2f})", True)
                if lifted_pos is None:
                    pos_idx = np.broadcast_to(np.arange(T)[None, :], (B_tr, T))
                    flat_p = p_arr.reshape(-1, len(pos_cols))
                    _, _, Vt_p = np.linalg.svd(flat_p - flat_p.mean(0), full_matrices=False)
                    pc1_p = (flat_p @ Vt_p[0]).reshape(B_tr, T)
                    rk1_p = float(np.var(pc1_p)) / (float(np.sum(np.var(flat_p, axis=0))) + 1e-12)
                    p_res = _analyze_1d_curve(pos_idx.astype(np.float64), pc1_p, p_ref, "int", T)
                    if p_res is not None and p_res[1] >= 0.985 and rk1_p >= 0.96:
                        pk = p_res[2]
                        lifted_pos = (p_res[0], pk, 2 if pk == "bool" else T, pos_cols, f"bgdn NoPE pos-feature (r2={p_res[1]:.2f})", False)
                    elif pos_r2 > 0.90 and B_tr >= 2:
                        half = max(1, B_tr // 2)
                        # 4-tap conv zero-padding prefix clock: `(min step k)` for `k in {1, 2, 3}` (strictly `k+1` states, never FM1 lookup!)
                        for k_clip in (1, 2, 3):
                            if k_clip >= T:
                                break
                            clip_idx = np.minimum(pos_idx, k_clip)
                            c_cents = np.stack([p_arr[:half][clip_idx[:half] == ci].mean(axis=0) for ci in range(k_clip + 1)], axis=0)
                            c_dists = np.sum((p_arr[half:, :, None, :] - c_cents[None, None, :, :]) ** 2, axis=-1)
                            if float((c_dists.argmin(-1) == clip_idx[half:]).mean()) >= 0.92:
                                lifted_pos = (["min", p_ref, k_clip], "int", k_clip + 1, pos_cols, f"bgdn NoPE conv-prefix min(step,{k_clip})", False)
                                break
                        if lifted_pos is None and 0.12 < rho_eff_med < 0.94:
                            dec_p = _round_clean(rho_eff_med)
                            lifted_pos = (["scan~", dec_p, 1.0], "real", None, pos_cols, f"bgdn NoPE pos-decay({dec_p})", False)
                    elif 0.12 < rho_eff_med < 0.94:
                        dec_p = _round_clean(rho_eff_med)
                        lifted_pos = (["scan~", dec_p, 1.0], "real", None, pos_cols, f"bgdn NoPE pos-decay({dec_p})", False)
                if lifted_pos is not None:
                    pos_results.append(lifted_pos)
                    if not dyn_cols:
                        return pos_results
                    active_ov = dyn_cols

    # --- Regime 1: Stateless causal shift/conv (`alpha ≈ 0` OR constant-key `beta ≈ 1` so `rho_eff ≈ 0`!) ---
    is_stateless = (
        float(np.quantile(alpha_h, 0.90)) < 0.15
        or (T >= 2 and k_const > 0.85 and abs(rho_eff_med) < 0.12 and rho_eff_std < 0.18)
    )
    if is_stateless:
        by_shift: dict[tuple[str, str, tuple[int, ...]], list[int]] = {}
        smooth_cols: list[tuple[int, str, list[int]]] = []
        for c in active_ov:
            sn, ck, lags = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c], f"L{l} OV {h}.{c}", "v")
            if sn != "one" and not ledger[sn].is_hole:
                if ck in ("shift", "diff"):
                    by_shift.setdefault((sn, ck, tuple(lags)), []).append(c)
                elif ck == "smooth" and lags:
                    smooth_cols.append((c, sn, lags))
        out: list[tuple[Any, str, int | None, list[int], str, bool]] = []
        for (sn, ck, lags_t), cols in by_shift.items():
            st = ledger[sn]
            ex = wrap_lag(sn, ck, list(lags_t))
            kind_s = st.kind if ck == "shift" else "real"
            dom_s = st.domain if ck == "shift" else None
            # Only lag-0 identity copy preserves `is_pos_clock` (lag > 0 is shifted, NOT `0..T-1`!)
            is_p_s = (st.is_pos_clock and (not lags_t or lags_t[0] == 0)) if ck == "shift" else False
            # Check rectified/thresholded `SiLU(v_conv)` for lag-0 continuous `x` or discrete indicator!
            if ck == "shift" and (not lags_t or lags_t[0] == 0) and len(cols) == 1:
                o_c = o_h[:, :, cols[0]]
                sq_s = st.sym[:vs, -1:] if (Tq == 1 and st.sym.shape[1] > 1) else st.sym[:vs]
                c_1d = _analyze_1d_curve(sq_s, o_c, sn, st.kind, st.domain)
                if c_1d is not None and c_1d[1] >= 0.88 and c_1d[0] != sn:
                    ex, kind_s = c_1d[0], c_1d[2]
                    dom_s = 2 if kind_s == "bool" else (st.domain if kind_s == "int" else None)
                    is_p_s = False
            out.append(_maybe_wrap_bgdn_gate(ex, kind_s, dom_s, cols, "bgdn stateless conv prev", is_p_s))
        # Multi-tap smooth conv on a single real/int stream: check top-2 lags
        if smooth_cols:
            by_sm: dict[str, list[tuple[int, list[int]]]] = {}
            for c, sn, lags in smooth_cols:
                by_sm.setdefault(sn, []).append((c, lags))
            for sn, c_list in by_sm.items():
                st = ledger[sn]
                cols = [c for c, _ in c_list]
                if st.kind == "real" and Tq == T:
                    # Fit linear combo of top 2 taps on `o_h[:, :, cols]`
                    lag_cands = sorted({lg for _, lgs in c_list for lg in lgs[:2]})[:2]
                    if len(lag_cands) == 1:
                        lg0 = lag_cands[0]
                        ex_sm: Any = sn if lg0 == 0 else ["prev", sn, lg0]
                        out.append(_maybe_wrap_bgdn_gate(ex_sm, "real", None, cols, "bgdn stateless conv smooth", False))
                    elif len(lag_cands) == 2:
                        l0, l1 = lag_cands[0], lag_cands[1]
                        s0 = _shift_array(st.sym[:vs], l0)
                        s1 = _shift_array(st.sym[:vs], l1)
                        e0: Any = sn if l0 == 0 else ["prev", sn, l0]
                        e1: Any = sn if l1 == 0 else ["prev", sn, l1]
                        flat_sm = o_h[:, :, cols].reshape(-1, len(cols))
                        _, _, Vt_sm = np.linalg.svd(flat_sm - flat_sm.mean(0), full_matrices=False)
                        pc1_sm = (flat_sm @ Vt_sm[0]).reshape(B_tr, T)
                        X_2l = np.stack([s0.reshape(-1), s1.reshape(-1), np.ones(B_tr * T)], axis=1)
                        w_2l, *_ = np.linalg.lstsq(X_2l, pc1_sm.reshape(-1), rcond=None)
                        if _r2(pc1_sm.reshape(-1), X_2l @ w_2l) >= 0.80 and abs(w_2l[0]) > 1e-4:
                            rat = float(w_2l[1] / w_2l[0])
                            if abs(rat - 1.0) < 0.25:
                                ex_sm = ["+", e0, e1]
                            elif abs(rat + 1.0) < 0.25:
                                ex_sm = ["-", e0, e1]
                            else:
                                ex_sm = ["+", e0, ["*", _round_clean(rat), e1]]
                            out.append(_maybe_wrap_bgdn_gate(ex_sm, "real", None, cols, "bgdn stateless 2-tap conv", False))
        if out:
            return pos_results + out

    # --- Regime 2: Negative-eigenvalue `prefix-parity` / `scan-group` (`max(beta) > 1.25`) ---
    if float(np.quantile(beta_h, 0.95)) > 1.25:
        b_attr = _attribute_unit_read(
            f"L{l} BETA {h}", ("b",), ly.b_read[h], nr_by_stream, nr_total,
            in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
        )
        # Constant `beta ≈ 2.0` Householder reflections (e.g. `s3_compose h1`!) carry the group element in `k`, NOT `b_read`!
        gen_name: str | None = b_attr[0][0] if (b_attr and not ledger[b_attr[0][0]].is_hole) else None
        if gen_name is None:
            k_votes: dict[str, float] = {}
            for j_k in range(D):
                if np.linalg.norm(ly.k[h, j_k]) <= cfg.active_eps:
                    continue
                sn_k, _, _ = attr_conv_read(ly.k[h, j_k], ly.k_conv[h, j_k], f"L{l} K {h}.{j_k}", "k")
                if sn_k != "one" and not ledger[sn_k].is_hole:
                    k_votes[sn_k] = k_votes.get(sn_k, 0.0) + float(np.linalg.norm(ly.k[h, j_k]))
            if k_votes:
                gen_name = max(k_votes, key=k_votes.get)

        if gen_name is not None:
            bs_name = gen_name
            bs = ledger[bs_name]
            bs_sym = bs.sym[:vs]
            if b_attr and b_attr[0][0] == bs_name:
                trig_res = _analyze_1d_curve(bs_sym, (beta_h > 1.2).astype(np.float64), bs_name, bs.kind, bs.domain)
                if trig_res is not None and trig_res[2] == "bool":
                    trig_expr = trig_res[0]
                    ex_par = ["prefix-parity", trig_expr]
                    sv_tog = _eval_expr_on_env(lst, ex_par, x_tr, bindings_cur)
                    if sv_tog is not None:
                        tog_v = sv_tog.data.cpu().numpy()
                        if Tq == 1:
                            tog_v = tog_v[:, -1:]
                        for is_post_g, o_cand in ((False, o_h[:, :, active_ov]), (True, ov_h[:, :, active_ov])):
                            flat_o = o_cand.reshape(-1, len(active_ov))
                            _, _, Vt = np.linalg.svd(flat_o - flat_o.mean(0), full_matrices=False)
                            pc1 = (flat_o @ Vt[0]).reshape(B_tr, Tq)
                            if _corr(pc1, tog_v) ** 2 > 0.85:
                                if is_post_g:
                                    return pos_results + [(ex_par, "bool", 2, active_ov, "bgdn Householder prefix-parity", False)]
                                return pos_results + [_maybe_wrap_bgdn_gate(ex_par, "bool", 2, active_ov, "bgdn Householder prefix-parity", False)]

            # 2b. Finite-group Cayley table & commutator verification (`(mod+ G)` / `s3-mul` / `d4-mul`)
            if bs.kind == "int" and bs.domain is not None and 2 <= bs.domain <= 8:
                kh = k_h
                G = bs.domain
                si = np.clip(np.rint(bs_sym).astype(np.int64), 0, G - 1)
                Ts: list[np.ndarray] = []
                for g in range(G):
                    mg = si == g
                    if mg.any():
                        kg = kh[mg]
                        ag = alpha_h[mg]
                        bg = beta_h[mg]
                        kkT = np.einsum("n,ni,nj->ij", ag * bg, kg, kg) / max(1, kg.shape[0])
                        Ts.append(float(ag.mean()) * np.eye(D) - kkT)
                    else:
                        Ts.append(np.eye(D))
                max_comm = max(
                    float(np.linalg.norm(Ts[i] @ Ts[j] - Ts[j] @ Ts[i]))
                    for i in range(G) for j in range(i + 1, G)
                )
                g_cands: list[Any] = []
                if G == 6 and max_comm > 0.15:
                    g_cands.append("s3-mul")
                elif G == 8 and max_comm > 0.15:
                    g_cands.append("d4-mul")
                g_cands.append(["mod+", G])
                for g_op in g_cands:
                    ex_g = ["scan-group", g_op, bs_name]
                    sv_g = _eval_expr_on_env(lst, ex_g, x_tr, bindings_cur)
                    if sv_g is not None:
                        gv = sv_g.data.cpu().numpy()
                        if Tq == 1:
                            gv = gv[:, -1:]
                        g_oh = np.eye(G, dtype=np.float64)[np.clip(np.rint(gv).astype(np.int64), 0, G - 1)]
                        if _dual_bgdn_r2(g_oh, active_ov) > 0.78:
                            return pos_results + [_maybe_wrap_bgdn_gate(ex_g, "int", G, active_ov, f"bgdn finite group {shrdlu.format_expr(g_op)}", False)]

    # --- Regime 3: Associative dict (`scan-dict` / `scan-dict~` / `dict-lookup`) ---
    active_k = [j for j in range(D) if np.linalg.norm(ly.k[h, j]) > cfg.active_eps]
    active_q = [i for i in range(D) if np.linalg.norm(ly.q[h, i]) > cfg.active_eps]
    if len(active_k) >= 2 and len(active_q) >= 2 and float(np.quantile(beta_h, 0.95)) > 0.15:
        def majority_stream(reads_mat: np.ndarray, convs_mat: np.ndarray, idxs: list[int], role: str) -> tuple[str, str, list[int]] | None:
            votes: dict[tuple[str, str, tuple[int, ...]], float] = {}
            side = "k" if role == "K" else "q"
            for idx in idxs:
                sn, ck, lags = attr_conv_read(reads_mat[idx], convs_mat[idx], f"L{l} {role} {h}.{idx}", side)
                if sn != "one" and ck == "shift":
                    votes[(sn, ck, tuple(lags))] = votes.get((sn, ck, tuple(lags)), 0.0) + float(np.linalg.norm(reads_mat[idx]))
            if not votes:
                return None
            best = max(votes.items(), key=lambda kv: kv[1])[0]
            return best[0], best[1], list(best[2])

        k_maj = majority_stream(ly.k[h], ly.k_conv[h], active_k, "K")
        q_maj = majority_stream(ly.q[h], ly.q_conv[h], active_q, "Q")

        if k_maj is not None and q_maj is not None:
            ks_n, k_ck, k_lags = k_maj
            qs_n, q_ck, q_lags = q_maj
            ks, qs = ledger[ks_n], ledger[qs_n]
            if ks.kind == "int" and qs.kind == "int" and ks.domain is not None and qs.domain is not None:
                k_lag = k_lags[0] if k_lags else 0
                q_lag = q_lags[0] if q_lags else 0
                qr_h = layer_cache["q_routed"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
                kh = layer_cache["k"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
                k_sym_lag = _shift_array(ks.sym[:vs], k_lag)
                q_sym_lag = _shift_array(qs.sym[:vs], q_lag)
                if Tq == 1:
                    q_sym_lag = q_sym_lag[:, -1:]
                K_dom = min(ks.domain, qs.domain)

                kv_matched = False
                best_matched: list[int] = []
                key_remap: dict[int, int] | None = None
                if K_dom <= cfg.max_discrete_table:
                    k_proto = np.zeros((K_dom, D), dtype=np.float64)
                    q_proto = np.zeros((K_dom, D), dtype=np.float64)
                    k_seen = np.zeros(K_dom, dtype=bool)
                    q_seen = np.zeros(K_dom, dtype=bool)
                    t0 = max(k_lag, 0)
                    ki_v = np.clip(np.rint(k_sym_lag[:, t0:]).astype(np.int64), 0, K_dom - 1)
                    qi_v = np.clip(np.rint(q_sym_lag).astype(np.int64), 0, K_dom - 1)
                    for c in range(K_dom):
                        mk = ki_v == c
                        if mk.any():
                            k_proto[c] = kh[:, t0:][mk].mean(axis=0)
                            k_seen[c] = True
                        mq = qi_v == c
                        if mq.any():
                            q_proto[c] = qr_h[mq].mean(axis=0)
                            q_seen[c] = True
                    sim = q_proto @ k_proto.T
                    for sgn in (1.0, -1.0):
                        S_m = sgn * sim
                        matched = []
                        for c in range(K_dom):
                            if not (k_seen[c] and q_seen[c]):
                                continue
                            others = [S_m[c, c2] for c2 in range(K_dom) if c2 != c and k_seen[c2]]
                            if others and S_m[c, c] > max(others) + 0.15 and S_m[c, c] > 0.25:
                                matched.append(c)
                        if len(matched) > len(best_matched):
                            best_matched = matched
                    kv_matched = len(best_matched) >= 2
                    # Non-diagonal B_h key remapping check when diagonal failed
                    if not kv_matched:
                        for sgn in (1.0, -1.0):
                            S_m = sgn * sim
                            rmap: dict[int, int] = {}
                            for c in range(K_dom):
                                if not q_seen[c]:
                                    continue
                                valid_k = [c2 for c2 in range(K_dom) if k_seen[c2]]
                                if len(valid_k) < 2:
                                    continue
                                pk = max(valid_k, key=lambda c2: float(S_m[c, c2]))
                                oth = [float(S_m[c, c2]) for c2 in valid_k if c2 != pk]
                                if float(S_m[c, pk]) > max(oth) + 0.18 and float(S_m[c, pk]) > 0.25:
                                    rmap[c] = pk
                            if len(rmap) >= 2 and any(k_c != v_c for k_c, v_c in rmap.items()):
                                key_remap = rmap
                                best_matched = sorted(rmap.values())
                                kv_matched = True
                                break
                else:
                    dots = np.matmul(qr_h, np.swapaxes(kh, -1, -2))
                    eq = np.rint(q_sym_lag[:, :, None]) == np.rint(k_sym_lag[:, None, :])
                    if Tq == T:
                        tril_b = np.tril(np.ones((T, T), dtype=bool))[None]
                        eq = eq & tril_b
                        neq = (~eq) & tril_b
                    else:
                        neq = ~eq
                    if eq.sum() >= 5 and neq.sum() >= 10:
                        if abs(float(dots[eq].mean() - dots[neq].mean())) > 0.35:
                            kv_matched = True
                            best_matched = list(range(K_dom))

                if kv_matched:
                    by_vlag: dict[tuple[str, str, tuple[int, ...]], list[int]] = {}
                    for c in active_ov:
                        sn, ck, lags = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c])
                        if sn != "one" and ck == "shift":
                            by_vlag.setdefault((sn, ck, tuple(lags)), []).append(c)
                    kv_results: list[tuple[Any, str, int | None, list[int], str, bool]] = []
                    k_expr_base = wrap_lag(ks_n, k_ck, k_lags)
                    q_expr: Any = wrap_lag(qs_n, q_ck, q_lags)
                    if key_remap is not None:
                        q_expr = ["case", q_expr, *[[kc, vc] for kc, vc in sorted(key_remap.items())], ["else", q_expr]]
                    k_expr: Any = k_expr_base
                    if K_dom <= cfg.max_discrete_table and len(best_matched) < K_dom and best_matched == list(range(len(best_matched))):
                        k_expr = ["if", ["<", k_expr_base, len(best_matched)], k_expr_base, "'none"]
                    else:
                        b_at = _attribute_vector(ly.b_read[h], nr_by_stream, nr_total, var_frac=cfg.read_var_frac, max_streams=1)
                        if b_at and float(np.std(beta_h)) > 0.25:
                            bs_n = b_at[0][0]
                            bs_s = ledger[bs_n]
                            g_res = _analyze_1d_curve(bs_s.sym[:vs], (beta_h > 0.4).astype(np.float64), bs_n, bs_s.kind, bs_s.domain)
                            if g_res is not None and g_res[2] == "bool":
                                k_expr = ["if", g_res[0], k_expr_base, "'none"]

                    # Check dynamic partial decay `(if reset? dec_lo dec_hi)` vs constant decay
                    a_med = float(np.median(alpha_h))
                    dec_expr: Any = 1 if a_med >= 0.94 else _round_clean(a_med)
                    if float(np.std(alpha_h)) > 0.08 and float(np.quantile(alpha_h, 0.10)) > 0.10:
                        a_at_d = _attribute_unit_read(
                            f"L{l} ALPHA {h}", ("a",), ly.a_read[h], nr_by_stream, nr_total,
                            in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
                        )
                        if a_at_d:
                            as_n = a_at_d[0][0]
                            as_s = ledger[as_n]
                            a_mid = float(np.median(alpha_h))
                            dr = _analyze_1d_curve(as_s.sym[:vs], (alpha_h < a_mid).astype(np.float64), as_n, as_s.kind, as_s.domain)
                            if dr is not None and dr[2] == "bool":
                                lo_m = alpha_h < a_mid
                                d_lo = _round_clean(float(np.median(alpha_h[lo_m])))
                                d_hi = _round_clean(float(np.median(alpha_h[~lo_m])))
                                if abs(float(d_hi) - float(d_lo)) >= 0.10:
                                    dec_expr = ["if", dr[0], d_lo, d_hi]

                    # Detect `'flip` (`beta_q95 > 1.5`) or `'add` (`beta_med < 0.35`) dict mode
                    b_med_kv = float(np.median(beta_h))
                    b_q95_kv = float(np.quantile(beta_h, 0.95))
                    dict_mode = "flip" if b_q95_kv > 1.5 else ("add" if b_med_kv < 0.35 else "overwrite")

                    for (vs_n, v_ck, v_lags_t), v_cols in by_vlag.items():
                        vs_s = ledger[vs_n]
                        v_expr = wrap_lag(vs_n, v_ck, list(v_lags_t))
                        is_hard_dec = (dec_expr == 1)
                        if is_hard_dec and dict_mode == "overwrite":
                            ex_kv: Any = ["dict-lookup", k_expr, v_expr, q_expr, "'none"]
                            kv_results.append((ex_kv, vs_s.kind, vs_s.domain, v_cols, "bgdn associative dict-lookup", vs_s.is_pos))
                        elif dict_mode in ("add", "flip"):
                            v_real = ["one-hot", v_expr, vs_s.domain] if (vs_s.kind == "int" and vs_s.domain is not None and vs_s.domain <= cfg.max_discrete_table) else ["real", v_expr]
                            op_d = "scan-dict" if is_hard_dec else "scan-dict~"
                            ex_kv = ["ref", [op_d, dec_expr, k_expr, v_real, f"'{dict_mode}"], q_expr]
                            rk = "vec" if (isinstance(v_real, list) and v_real[0] == "one-hot") else "real"
                            kv_results.append((ex_kv, rk, vs_s.domain if rk == "vec" else None, v_cols, f"bgdn associative {op_d} '{dict_mode}", False))
                        else:
                            # Soft decaying `scan-dict~` requires real or vec-of-real values
                            if vs_s.kind == "int" and vs_s.domain is not None and vs_s.domain <= cfg.max_discrete_table:
                                v_real = ["one-hot", v_expr, vs_s.domain]
                                ex_kv = ["ref", ["scan-dict~", dec_expr, k_expr, v_real], q_expr]
                                kv_results.append((ex_kv, "vec", vs_s.domain, v_cols, "bgdn soft scan-dict~", False))
                            else:
                                ex_kv = ["ref", ["scan-dict~", dec_expr, k_expr, ["real", v_expr]], q_expr]
                                kv_results.append((ex_kv, "real", None, v_cols, "bgdn soft scan-dict~", False))
                    if kv_results:
                        return pos_results + kv_results

    # --- Regime 4: Latches, Since (Reset-Count), NoPE step-index & Scans ---
    a_low = float(np.quantile(alpha_h, 0.10))
    a_high = float(np.quantile(alpha_h, 0.90))
    a_med = float(np.median(alpha_h))

    # 4a. Binary reset alpha (`latch` vs `since`)
    if a_low < 0.25 and a_high > 0.75:
        a_at = _attribute_unit_read(
            f"L{l} ALPHA {h}", ("a",), ly.a_read[h], nr_by_stream, nr_total,
            in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
        )
        if a_at:
            as_n = a_at[0][0]
            as_s = ledger[as_n]
            rst_res = _analyze_1d_curve(as_s.sym[:vs], (alpha_h < 0.5).astype(np.float64), as_n, as_s.kind, as_s.domain)
            if rst_res is not None and rst_res[2] == "bool":
                rst_expr = rst_res[0]
                is_rst = alpha_h < 0.5
                b_on_rst = float(beta_h[is_rst].mean()) if is_rst.any() else 0.0
                b_off_rst = float(beta_h[~is_rst].mean()) if (~is_rst).any() else 0.0
                if b_on_rst > b_off_rst + 0.35:
                    v_votes: dict[str, float] = {}
                    for c in active_ov:
                        sn, _, _ = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c])
                        if sn != "one":
                            v_votes[sn] = v_votes.get(sn, 0.0) + float(np.linalg.norm(ly.ov[h, c, 1]))
                    v_name = max(v_votes, key=v_votes.get) if v_votes else as_n
                    vs_s = ledger[v_name]
                    ex_l: Any = ["latch", rst_expr, v_name, "'none"]
                    nr_q = nr_total[:, -1:] if (Tq == 1 and nr_total.shape[1] > 1) else nr_total
                    rst_q = is_rst[:, -1:] if (Tq == 1 and is_rst.shape[1] > 1) else is_rst
                    if rst_q.any() and (~rst_q).any():
                        g_all = np.stack([
                            1.0 / (1.0 + np.exp(-np.clip(nr_q @ ly.ov[h, c, 0].astype(np.float64), -40.0, 40.0)))
                            for c in active_ov
                        ], axis=-1)
                        if float(g_all[rst_q].mean()) < 0.15 and float(g_all[~rst_q].mean()) > 0.70:
                            return pos_results + [(["if", ["not", rst_expr], ex_l, 0], vs_s.kind, vs_s.domain, active_ov, "bgdn gated hard latch", False)]
                    return pos_results + [(ex_l, vs_s.kind, vs_s.domain, active_ov, "bgdn hard latch", False)]
                else:
                    rc_expr = ["since", rst_expr]
                    sv_rc = _eval_expr_on_env(lst, rc_expr, x_tr, bindings_cur)
                    if sv_rc is not None:
                        rc_v = sv_rc.data.cpu().numpy()
                        if Tq == 1:
                            rc_v = rc_v[:, -1:]
                        rc_dom = int(lst.n) + 1
                        rc_oh = np.eye(rc_dom, dtype=np.float64)[np.clip(np.rint(rc_v).astype(np.int64), 0, rc_dom - 1)]
                        if _dual_bgdn_r2(rc_oh, active_ov) > 0.72:
                            return pos_results + [(rc_expr, "int", rc_dom, active_ov, "bgdn since (reset-count)", False)]

    # 4a(ii). Beta-modulated `prefix-any?` / `since` (trained or compiled bGDN with `alpha ≈ 1` and `beta` gated)
    b_low = float(np.quantile(beta_h, 0.10))
    b_high = float(np.quantile(beta_h, 0.90))
    if (b_high - b_low) > 0.35 and a_med > 0.50:
        b_at = _attribute_unit_read(
            f"L{l} BETA {h}", ("b",), ly.b_read[h], nr_by_stream, nr_total,
            in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
        )
        if b_at:
            bs_n = b_at[0][0]
            bs_s = ledger[bs_n]
            b_mid = 0.5 * (b_low + b_high)
            b_res = _analyze_1d_curve(bs_s.sym[:vs], (beta_h < b_mid).astype(np.float64), bs_n, bs_s.kind, bs_s.domain)
            if b_res is not None and b_res[2] == "bool":
                b_pred = b_res[0]
                if len(active_ov) == 1:
                    o_c = o_h[:, :, active_ov[0]]
                    for cand_p in (b_pred, ["not", b_pred]):
                        pa_ex_b = ["prefix-any?", cand_p]
                        sv_pa_b = _eval_expr_on_env(lst, pa_ex_b, x_tr, bindings_cur)
                        if sv_pa_b is None:
                            continue
                        pa_v_b = sv_pa_b.data.cpu().numpy()
                        if Tq == 1 and pa_v_b.shape[1] > 1:
                            pa_v_b = pa_v_b[:, -1:]
                        if _corr(o_c, pa_v_b) ** 2 > 0.90:
                            return pos_results + [(pa_ex_b, "bool", 2, active_ov, "bgdn beta-gated output_norm prefix-any?", False)]
                rc_dom = int(lst.n) + 1
                half = max(1, B_tr // 2)
                for cand_p in (b_pred, ["not", b_pred]):
                    rc_expr_b = ["since", cand_p]
                    sv_rc_b = _eval_expr_on_env(lst, rc_expr_b, x_tr, bindings_cur)
                    if sv_rc_b is None:
                        continue
                    rc_v_b = sv_rc_b.data.cpu().numpy()
                    if Tq == 1:
                        rc_v_b = rc_v_b[:, -1:]
                    rc_oh_b = np.eye(rc_dom, dtype=np.float64)[np.clip(np.rint(rc_v_b).astype(np.int64), 0, rc_dom - 1)]
                    if _dual_bgdn_r2(rc_oh_b, active_ov) > 0.72:
                        return pos_results + [(rc_expr_b, "int", rc_dom, active_ov, "bgdn beta-modulated since", False)]

    # 4a(iii). Salience-gated soft latch / running extrema (`beta_h` or `alpha_h` monotonic in continuous `x`)!
    if float(np.std(beta_h)) > 0.03 or float(np.std(alpha_h)) > 0.05:
        v_votes_s: dict[str, float] = {}
        for c in active_ov:
            sn_s, _, _ = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c])
            if sn_s != "one" and not ledger[sn_s].is_hole:
                v_votes_s[sn_s] = v_votes_s.get(sn_s, 0.0) + float(np.linalg.norm(ly.ov[h, c, 1]))
        if v_votes_s:
            vn_s = max(v_votes_s, key=v_votes_s.get)
            vs_s = ledger[vn_s]
            if vs_s.kind == "real":
                xs_tr = vs_s.sym[:vs]
                cb_x = _corr(beta_h, xs_tr) if float(np.std(beta_h)) > 0.03 else 0.0
                ca_x = _corr(alpha_h, xs_tr) if float(np.std(alpha_h)) > 0.05 else 0.0
                if max(abs(cb_x), abs(ca_x)) > 0.40:
                    half = max(1, B_tr // 2)
                    Y_o_tr = o_h[:half, :, active_ov].reshape(-1, len(active_ov))
                    Y_o_va = o_h[half:, :, active_ov].reshape(-1, len(active_ov))
                    # Test exact causal `(max-of x)` / `(- (max-of (- x)))` (only on `hybrid`/`btga`, forbidden on `bgdn`!)
                    # and closed-form `(latch~ (<~ theta x) x)` (legal on all architectures including `bgdn`)!
                    sal_cands: list[tuple[Any, str]] = []
                    if lst.arch != "bgdn":
                        if cb_x > 0.35 or ca_x < -0.35:
                            sal_cands.append((["max-of", vn_s], "bgdn running-max"))
                        if cb_x < -0.35 or ca_x > 0.35:
                            sal_cands.append((["-", ["max-of", ["-", vn_s]]], "bgdn running-min"))
                    if abs(cb_x) > 0.40:
                        p_b = np.clip(beta_h / 2.0, 0.01, 0.99)
                        logit_b = np.log(p_b / (1.0 - p_b)).reshape(-1)
                        xf_b = xs_tr.reshape(-1)
                        slope_b, int_b = np.polyfit(xf_b, logit_b, 1)
                        if abs(slope_b) > 0.15:
                            th_b = _round_clean(-int_b / slope_b)
                            g_ex = ["<~", th_b, vn_s] if slope_b > 0 else ["<~", vn_s, th_b]
                            sal_cands.append((["latch~", g_ex, vn_s], "bgdn salience latch~"))
                    best_sal: tuple[float, Any, str] | None = None
                    for ex_sal, nt_sal in sal_cands:
                        sv_sal = _eval_expr_on_env(lst, ex_sal, x_tr, bindings_cur)
                        if sv_sal is None:
                            continue
                        sv_np = sv_sal.data.cpu().numpy().astype(np.float64)
                        if Tq == 1 and sv_np.shape[1] > 1:
                            sv_np = sv_np[:, -1:]
                        r2_sal = _dual_bgdn_r2(sv_np[..., None], active_ov)
                        if r2_sal > 0.72 and (best_sal is None or r2_sal > best_sal[0]):
                            best_sal = (r2_sal, ex_sal, nt_sal)
                    if best_sal is not None:
                        return pos_results + [_maybe_wrap_bgdn_gate(best_sal[1], "real", None, active_ov, best_sal[2], False)]

    # 4b. Z-transform pole-zero cancelled `(prev s k)` + NoPE `(step-index)` mixed head splitting!
    has_pos_stream = any(st.is_pos for st in ledger.values())
    if float(np.std(alpha_h)) < 0.12 and float(np.std(beta_h)) < 0.12 and a_med > 0.15 and Tq == T and T >= 2:
        rho_rec = float(a_med * (1.0 - float(np.median(beta_h))))
        zt_shifts: dict[tuple[str, int], list[int]] = {}
        zt_used: set[int] = set()
        if 0.05 < rho_rec < 0.995:
            for c in active_ov:
                taps = np.asarray(ly.v_conv[h, c], dtype=np.float64)
                K_t = taps.size
                if K_t >= 3:
                    p_idx = int(np.argmax(np.abs(taps)))
                    k_lag = K_t - 1 - p_idx
                    if k_lag >= 1 and p_idx >= 1 and abs(taps[p_idx]) > 1e-8:
                        ratio = float(taps[p_idx - 1] / taps[p_idx])
                        other_e = float(np.sum(taps ** 2) - taps[p_idx] ** 2 - taps[p_idx - 1] ** 2)
                        if abs(ratio + rho_rec) < 0.12 and other_e <= 0.05 * float(np.sum(taps ** 2)):
                            sn_z, _, _ = attr_conv_read(ly.ov[h, c, 1], taps, f"L{l} OV {h}.{c}", "v")
                            if sn_z != "one" and not ledger[sn_z].is_hole:
                                zt_shifts.setdefault((sn_z, k_lag), []).append(c)
                                zt_used.add(c)
        if zt_shifts:
            mixed_out: list[tuple[Any, str, int | None, list[int], str, bool]] = []
            for (sn_z, k_lag), cols in zt_shifts.items():
                st_z = ledger[sn_z]
                mixed_out.append((["prev", sn_z, k_lag], st_z.kind, st_z.domain, cols, "bgdn Z-transform prev", st_z.is_pos))
            rem_ov = [c for c in active_ov if c not in zt_used]
            if rem_ov and (not lst.pos_embed) and not has_pos_stream:
                o_rem = o_h[:, :, rem_ov]
                pm_r = o_rem.mean(axis=0, keepdims=True)
                vp_r = float(np.var(pm_r))
                vr_r = float(np.mean((o_rem - pm_r) ** 2))
                if vp_r > 1e-8 and vp_r / (vp_r + vr_r) > 0.80:
                    half = max(1, B_tr // 2)
                    pos_idx = np.broadcast_to(np.arange(T)[None, :], (B_tr, T))
                    cents = o_rem[:half].mean(axis=0)
                    dists = np.sum((o_rem[half:, :, None, :] - cents[None, None, :, :]) ** 2, axis=-1)
                    p_acc = float((dists.argmin(-1) == pos_idx[half:]).mean())
                    if p_acc >= 0.85:
                        mixed_out.append((["step-index"], "int", T, rem_ov, f"bgdn NoPE step-index (probe={p_acc:.2f})", True))
            return pos_results + mixed_out

    # 4c. True effective-decay `scan` / `ema` / causal `hist` / signed counter / `output_norm` `prefix-any?`!
    eff_dec = rho_eff_med if (T >= 2 and k_const > 0.80) else a_med
    if float(np.std(alpha_h)) < 0.12 and eff_dec > 0.12:
        v_votes: dict[str, float] = {}
        for c in active_ov:
            sn, _, _ = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c])
            if sn != "one" and not ledger[sn].is_hole:
                v_votes[sn] = v_votes.get(sn, 0.0) + float(np.linalg.norm(ly.ov[h, c, 1]))
        if v_votes:
            v_name = max(v_votes, key=v_votes.get)
            vs_s = ledger[v_name]
            dec = 1 if eff_dec >= 0.94 else _round_clean(eff_dec)

            # Multi-channel `vec` causal `hist` (`dec == 1`), `output_norm`-curved integer `prefix-count`, or `ema`!
            if (
                len(active_ov) >= 2 and vs_s.kind == "int"
                and vs_s.domain is not None and 2 <= vs_s.domain <= cfg.max_discrete_table
            ):
                half = max(1, B_tr // 2)
                Y_tr_v = o_h[:half, :, active_ov].reshape(-1, len(active_ov))
                Y_va_v = o_h[half:, :, active_ov].reshape(-1, len(active_ov))
                # First check `output_norm`-curved discrete `(prefix-count (= v k))` (domain = T+1, e.g. `prefix_count h2` R2=0.96!)
                if eff_dec >= 0.80 and vs_s.domain == 2 and (T + 1) <= cfg.max_discrete_table:
                    for k_tok in (1, 0):
                        ex_pc = ["prefix-count", ["=", v_name, k_tok]]
                        sv_pc = _eval_expr_on_env(lst, ex_pc, x_tr, bindings_cur)
                        if sv_pc is None:
                            continue
                        pc_np = sv_pc.data.cpu().numpy()
                        if Tq == 1 and pc_np.shape[1] > 1:
                            pc_np = pc_np[:, -1:]
                        pc_oh = np.eye(T + 1, dtype=np.float64)[np.clip(np.rint(pc_np).astype(np.int64), 0, T)]
                        if _dual_bgdn_r2(pc_oh, active_ov) >= 0.88:
                            return pos_results + [_maybe_wrap_bgdn_gate(ex_pc, "int", T + 1, active_ov, "bgdn output_norm prefix-count", False)]

                vec_cands: list[tuple[Any, str, int | None, str]] = []
                if dec == 1:
                    if lst.arch != "bgdn":
                        vec_cands.append((["hist", v_name], "vec", vs_s.domain, "bgdn causal vec hist"))
                    else:
                        vec_cands.append((["/", ["prefix-sum", ["one-hot", v_name, vs_s.domain]], ["real", ["cur-len"]]], "vec", vs_s.domain, "bgdn causal vec hist"))
                    vec_cands.append((["prefix-sum", ["one-hot", v_name, vs_s.domain]], "vec", vs_s.domain, "bgdn causal vec prefix-sum"))
                    if vs_s.domain == 2:
                        vec_cands.append((["scan", 1, ["if", ["=", v_name, 0], 1, -1]], "int", None, "bgdn signed balance scan"))
                        vec_cands.append((["/", ["real", ["scan", 1, ["if", ["=", v_name, 0], 1, -1]]], ["real", ["cur-len"]]], "real", None, "bgdn normalized balance scan"))
                else:
                    vec_cands.append((["ema", dec, ["one-hot", v_name, vs_s.domain]], "vec", vs_s.domain, f"bgdn multi-channel vec ema({dec})"))
                best_vc: tuple[float, Any, str, int | None, str] | None = None
                for ex_v, kv_v, dom_v, nt_v in vec_cands:
                    sv_v = _eval_expr_on_env(lst, ex_v, x_tr, bindings_cur)
                    if sv_v is None:
                        continue
                    ev_np = sv_v.data.cpu().numpy().astype(np.float64)
                    if Tq == 1 and ev_np.shape[1] > 1:
                        ev_np = ev_np[:, -1:]
                    ev_3d = ev_np if ev_np.ndim == 3 else ev_np[..., None]
                    r2_v = _dual_bgdn_r2(ev_3d, active_ov)
                    if r2_v > 0.74 and (best_vc is None or r2_v > best_vc[0]):
                        best_vc = (r2_v, ex_v, kv_v, dom_v, nt_v)
                if best_vc is not None:
                    _, ex_v, kv_v, dom_v, nt_v = best_vc
                    return pos_results + [_maybe_wrap_bgdn_gate(ex_v, kv_v, dom_v, active_ov, nt_v, False)]

            # Inspect 1-channel `output_norm` saturation (`o_raw` vs post-norm `o_h`) for `prefix-any?`!
            if vs_s.kind in ("real", "bool"):
                if vs_s.kind == "bool" and len(active_ov) == 1 and dec == 1:
                    c0 = active_ov[0]
                    o_c = o_h[:, :, c0]
                    pa_ex = ["prefix-any?", v_name]
                    sv_pa = _eval_expr_on_env(lst, pa_ex, x_tr, bindings_cur)
                    if sv_pa is not None:
                        pa_v = sv_pa.data.cpu().numpy()
                        if Tq == 1:
                            pa_v = pa_v[:, -1:]
                        r2_pa = _corr(o_c, pa_v) ** 2
                        sv_pc = _eval_expr_on_env(lst, ["prefix-count", v_name], x_tr, bindings_cur)
                        r2_pc = _corr(o_c, sv_pc.data.cpu().numpy()[:, -1:] if (sv_pc and Tq == 1) else (sv_pc.data.cpu().numpy() if sv_pc else pa_v)) ** 2
                        if r2_pa > 0.90 and (r2_pa > r2_pc + 0.05 or (o_raw_h is not None and _corr(o_raw_h[:, :, c0], pa_v) ** 2 < r2_pa - 0.05)):
                            return pos_results + [_maybe_wrap_bgdn_gate(pa_ex, "bool", 2, active_ov, "bgdn output_norm prefix-any?", False)]
                if dec == 1:
                    ex_s = ["prefix-count", v_name] if vs_s.kind == "bool" else ["prefix-sum", v_name]
                    return pos_results + [_maybe_wrap_bgdn_gate(ex_s, "int" if vs_s.kind == "bool" else "real", (T + 1) if vs_s.kind == "bool" else None, active_ov, "bgdn scan", False)]
                return pos_results + [_maybe_wrap_bgdn_gate(["ema", dec, v_name] if k_const > 0.80 else ["scan~", dec, v_name], "real", None, active_ov, f"bgdn eff-decay({dec})", False)]

            c0 = max(active_ov, key=lambda c: float(np.linalg.norm(ly.ov[h, c, 1])))
            v_proj = nr_total @ ly.ov[h, c0, 1].astype(np.float64)
            v_1d = _analyze_1d_curve(vs_s.sym[:vs], v_proj, v_name, vs_s.kind, vs_s.domain)
            if v_1d is not None and v_1d[2] == "bool":
                pred_e = v_1d[0]
                ind = _eval_simple_1d_pred(pred_e, vs_s.sym[:vs])
                m1 = float(v_proj[ind > 0.5].mean()) if (ind > 0.5).any() else 0.0
                m0 = float(v_proj[ind <= 0.5].mean()) if (ind <= 0.5).any() else 0.0
                if len(active_ov) == 1 and dec == 1:
                    o_c = o_h[:, :, active_ov[0]]
                    pa_ex = ["prefix-any?", pred_e]
                    sv_pa = _eval_expr_on_env(lst, pa_ex, x_tr, bindings_cur)
                    if sv_pa is not None:
                        pa_v = sv_pa.data.cpu().numpy()
                        if Tq == 1:
                            pa_v = pa_v[:, -1:]
                        r2_pa = _corr(o_c, pa_v) ** 2
                        sv_pc = _eval_expr_on_env(lst, ["prefix-count", pred_e], x_tr, bindings_cur)
                        pc_v = sv_pc.data.cpu().numpy() if sv_pc is not None else pa_v
                        if Tq == 1 and pc_v.shape[1] > 1:
                            pc_v = pc_v[:, -1:]
                        if r2_pa > 0.90 and r2_pa > (_corr(o_c, pc_v) ** 2) + 0.05:
                            return pos_results + [_maybe_wrap_bgdn_gate(pa_ex, "bool", 2, active_ov, "bgdn output_norm prefix-any?", False)]
                if m1 * m0 < 0 and abs(m1 + m0) < 0.3 * max(abs(m1), abs(m0), 1e-6):
                    op_s = "scan" if dec == 1 else "scan~"
                    return pos_results + [_maybe_wrap_bgdn_gate([op_s, dec, ["if", pred_e, 1, -1]], "int" if dec == 1 else "real", None, active_ov, f"bgdn signed {op_s}", False)]
                if dec == 1:
                    return pos_results + [_maybe_wrap_bgdn_gate(["prefix-count", pred_e], "int", T + 1, active_ov, "bgdn prefix-count", False)]
                return pos_results + [_maybe_wrap_bgdn_gate(["scan~", dec, ["if", pred_e, 1.0, 0.0]], "real", None, active_ov, f"bgdn predicate scan~({dec})", False)]

    # --- Lever 4a: Spectral / Operator Analysis of bGDN Transition Matrices `T_g` ---
    op_gen_votes: dict[str, float] = {}
    b_at_op = _attribute_unit_read(
        f"L{l} BETA {h}", ("b",), ly.b_read[h], nr_by_stream, nr_total,
        in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
    )
    if b_at_op and not ledger[b_at_op[0][0]].is_hole:
        op_gen_votes[b_at_op[0][0]] = op_gen_votes.get(b_at_op[0][0], 0.0) + 2.0
    for j_k in range(D):
        if np.linalg.norm(ly.k[h, j_k]) <= cfg.active_eps:
            continue
        sn_k, _, _ = attr_conv_read(ly.k[h, j_k], ly.k_conv[h, j_k], f"L{l} K {h}.{j_k}", "k")
        if sn_k != "one" and not ledger[sn_k].is_hole:
            op_gen_votes[sn_k] = op_gen_votes.get(sn_k, 0.0) + float(np.linalg.norm(ly.k[h, j_k]))
    if op_gen_votes:
        op_gen = max(op_gen_votes, key=op_gen_votes.get)
        op_res = decompile_composite.analyze_bgdn_operators(
            lst, alpha_h, beta_h, k_h, o_raw_h, o_h, active_ov,
            op_gen, ledger[op_gen], x_tr, bindings_cur, _eval_expr_on_env, vs,
        )
        if op_res is not None:
            ex_op, k_op, dom_op, cols_op, nt_op, isp_op, _ = op_res
            return pos_results + [_maybe_wrap_bgdn_gate(ex_op, k_op, dom_op, cols_op, nt_op, isp_op)]

    # --- Lever 4b: Weight-Active 4-Tap Conv Local Comparator / Rectified Feature Analysis ---
    v_real_votes: dict[str, float] = {}
    for c in active_ov:
        sn_r, _, _ = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c], f"L{l} OV {h}.{c}", "v")
        if sn_r != "one" and not ledger[sn_r].is_hole and ledger[sn_r].kind == "real":
            v_real_votes[sn_r] = v_real_votes.get(sn_r, 0.0) + float(np.linalg.norm(ly.ov[h, c, 1]))
    if v_real_votes:
        xr_nm = max(v_real_votes, key=v_real_votes.get)
        cj_res = decompile_composite.analyze_bgdn_conv_jacobian(
            ly, h, o_raw_h, o_h, active_ov, xr_nm, ledger[xr_nm].sym[:vs], vs,
        )
        if cj_res is not None:
            ex_cj, k_cj, dom_cj, cols_cj, nt_cj, isp_cj, _ = cj_res
            return pos_results + [_maybe_wrap_bgdn_gate(ex_cj, k_cj, dom_cj, cols_cj, nt_cj, isp_cj)]

    # --- Lever 3c: Sub-Head Channel Splitting on `active_ov` by `(v_stream, conv_lag_signature)` ---
    if len(active_ov) >= 2:
        sub_groups: dict[tuple[str, str, tuple[int, ...]], list[int]] = {}
        for c in active_ov:
            sn_s, ck_s, lgs_s = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c], f"L{l} OV {h}.{c}", "v")
            if sn_s != "one" and not ledger[sn_s].is_hole:
                sub_groups.setdefault((sn_s, ck_s, tuple(lgs_s)), []).append(c)
        if len(sub_groups) >= 2:
            split_out: list[tuple[Any, str, int | None, list[int], str, bool]] = []
            for (sn_s, ck_s, lgs_t), s_cols in sub_groups.items():
                st_s = ledger[sn_s]
                if ck_s in ("shift", "diff"):
                    ex_sp = wrap_lag(sn_s, ck_s, list(lgs_t))
                    sv_sp = _eval_expr_on_env(lst, ex_sp, x_tr, bindings_cur)
                    if sv_sp is not None:
                        sp_np = sv_sp.data.cpu().numpy().astype(np.float64)
                        if Tq == 1 and sp_np.shape[1] > 1:
                            sp_np = sp_np[:, -1:]
                        sp_k = st_s.kind if ck_s == "shift" else "real"
                        sp_dom = st_s.domain if ck_s == "shift" else None
                        sp_feats = _features_from_sym(sp_np, sp_k, sp_dom, max_one_hot=cfg.max_discrete_table)
                        if _dual_bgdn_r2(sp_feats, s_cols) >= 0.85:
                            is_p_sp = (st_s.is_pos_clock and (not lgs_t or lgs_t[0] == 0)) if ck_s == "shift" else False
                            split_out.append(_maybe_wrap_bgdn_gate(ex_sp, sp_k, sp_dom, s_cols, "bgdn sub-head split conv", is_p_sp))
                            continue
                if st_s.kind == "real":
                    cj_sub = decompile_composite.analyze_bgdn_conv_jacobian(
                        ly, h, o_raw_h, o_h, s_cols, sn_s, st_s.sym[:vs], vs,
                    )
                    if cj_sub is not None:
                        ex_cj, k_cj, dom_cj, cols_cj, nt_cj, isp_cj, _ = cj_sub
                        split_out.append(_maybe_wrap_bgdn_gate(ex_cj, k_cj, dom_cj, cols_cj, f"split {nt_cj}", isp_cj))
            if split_out:
                return pos_results + split_out

    return pos_results


# --- Stage 3c: bTGA OV Grouping & Typing (v4 Native) ---------------------------------------------

def _lift_btga_ov_groups(
    lst: asm.Listing,
    l: int,
    ly: asm.Layer,
    layer_cache: dict[str, Any],
    head_kernels: dict[int, _KernelInfo],
    ledger: dict[str, LedgerStream],
    nr_by_stream: dict[str, np.ndarray],
    nr_total: np.ndarray,
    vs: int,
    cfg: DecompileConfig,
    in_edges_by_target: dict[str, list[dict[str, Any]]] | None = None,
    unit_to_stream: dict[str, str] | None = None,
    x_tr: torch.Tensor | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    """Stage 3c: Group active bTGA OV units across & inside heads on train split `[:vs]` (v4 ASTs)."""
    H, D, d = ly.heads, ly.head_dim, lst.d
    o_all = layer_cache["o"][:vs].detach().cpu().numpy().astype(np.float64)
    ov_all = layer_cache["ov"][:vs].detach().cpu().numpy().astype(np.float64)
    B_tr, Tq = o_all.shape[0], o_all.shape[1]

    nr_q = nr_total[:, -1:] if (Tq == 1 and nr_total.shape[1] > 1) else nr_total
    nr_q_map = {k: (v[:, -1:] if Tq == 1 and v.shape[1] > 1 else v) for k, v in nr_by_stream.items()}
    ejected: list[tuple[int, int]] = []

    def _build_attend_expr(ki: _KernelInfo, val_expr: Any, val_kind: str, default_expr: Any | None = None) -> tuple[Any, str]:
        """Build canonical v4 `(attend (j) ...)` / `(attend~ (j) ...)` from `_KernelInfo`."""
        at_val = ["at", "j", val_expr]
        if ki.kind == "uniform":
            if val_kind == "bool":
                return (["frac", val_expr], "real")
            return (["mean", val_expr], "vec" if val_kind == "vec" else "real")
        if ki.kind == "anti":
            # Hard anti-pointer on outlier: `(argmax-of s val)` when attending away from max!
            return (["attend", ["j"], ki.score_expr, at_val], val_kind)
        if ki.kind == "anti~":
            # Soft anti-pointer: `attend~` with negated temperature-scaled score
            sc_neg = ["-", ki.score_expr]
            sc_t = sc_neg if abs(ki.temp - 1.0) < 0.15 else ["/", sc_neg, _round_clean(ki.temp)]
            if val_expr == "pos" or (isinstance(val_expr, str) and val_expr in ledger and ledger[val_expr].is_pos):
                return (["attend~", ["j"], sc_t, ["*", ["one-hot", at_val, "n"], -1.0]], "vec")
            v_r = at_val if val_kind in ("real", "vec") else ["real", at_val]
            return (["attend~", ["j"], sc_t, v_r], "vec" if val_kind == "vec" else "real")
        if ki.soft or ki.kind in ("attend~", "ema~"):
            v_r = at_val if val_kind in ("real", "vec") else ["real", at_val]
            ex: list[Any] = ["attend~", ["j"], ki.score_expr, v_r]
            if default_expr is not None:
                ex.append(default_expr)
            return (ex, "vec" if val_kind == "vec" else "real")
        ex = ["attend", ["j"], ki.score_expr, at_val]
        if default_expr is not None:
            ex.append(default_expr)
        return (ex, val_kind)

    by_kernel: dict[str, list[tuple[int, int, _KernelInfo]]] = {}
    for h in range(H):
        ki = head_kernels.get(h)
        if ki is None:
            continue
        for c in range(D):
            if np.linalg.norm(ly.ov[h, c, 2]) <= cfg.active_eps:
                continue
            oc = o_all[:, :, h, c]
            act_c = ov_all[:, :, h * D + c]
            if float(np.var(oc)) < 0.02 * max(float(np.var(act_c)), 1e-10):
                ejected.append((h, c))
                continue
            k_sig = f"{ki.kind}:{shrdlu.format_expr(ki.expr)}:{ki.temp}"
            by_kernel.setdefault(k_sig, []).append((h, c, ki))

    banks: list[dict[str, Any]] = []
    bindings_ov = [(k, v.expr) for k, v in ledger.items() if k not in ("in", "x", "pos", "one") and not v.is_hole]
    can_cur_pos_ov = (lst.arch != "btga") or lst.pos_embed
    pos_clock_ov = next((nm_p for nm_p, st_p in ledger.items() if st_p.is_pos_clock and not st_p.is_hole), None)
    T_ov_len = int(nr_total.shape[1])

    def _try_composite_ov_value(ki_c: _KernelInfo, ulist_c: list[tuple[int, int]]) -> dict[str, Any] | None:
        """Lever 2: Derive value stream for an `l >= 1` composite/uniform bTGA bank reading L0 holes."""
        if l < 1 or B_tr < 2 or x_tr is None or not ulist_c:
            return None
        u_flat_c = [h_c * D + c_c for h_c, c_c in ulist_c]
        Wo_c = np.stack([ly.ov[h_c, c_c, 2].astype(np.float64) for h_c, c_c in ulist_c], axis=0)
        delta_c = ov_all[:, :, u_flat_c] @ Wo_c  # [vs, Tq, d]
        half_c = max(1, B_tr // 2)
        cands_v: list[tuple[Any, str, int | None, bool, str]] = []
        if ki_c.kind == "uniform":
            if "in" in ledger and not ledger["in"].is_hole and ledger["in"].domain is not None and ledger["in"].domain <= cfg.max_discrete_table:
                cands_v.append((["hist", "in"], "vec", ledger["in"].domain, False, "composite L1 uniform hist"))
                if can_cur_pos_ov:
                    cands_v.append((["count-of", "in"], "int", T_ov_len + 1, False, "composite L1 uniform count-of"))
            if "x" in ledger and not ledger["x"].is_hole:
                cands_v.append((["mean", "x"], "real", None, False, "composite L1 uniform mean(x)"))
        else:
            def_c = "'none" if (ki_c.kind == "attend" and ki_c.is_bool_score) else None
            if "x" in ledger and not ledger["x"].is_hole:
                ex_x, k_x = _build_attend_expr(ki_c, "x", "real")
                cands_v.append((ex_x, k_x, None, False, f"composite L{l} attend(x)"))
            if "in" in ledger and not ledger["in"].is_hole:
                ex_i, k_i = _build_attend_expr(ki_c, "in", "int", default_expr=def_c)
                cands_v.append((ex_i, k_i, ledger["in"].domain if k_i == "int" else None, False, f"composite L{l} attend(in)"))
                if ki_c.is_bool_score and can_cur_pos_ov:
                    cands_v.append((["count-of", "in"], "int", T_ov_len + 1, False, f"composite L{l} count-of(in)"))
                    cands_v.append((["-", ["count-of", "in"], 1], "int", T_ov_len, False, f"composite L{l} count-prev(in)"))
            p_ex_c: Any = pos_clock_ov if pos_clock_ov is not None else (["cur-pos"] if can_cur_pos_ov else None)
            if p_ex_c is not None:
                ex_p, k_p = _build_attend_expr(ki_c, p_ex_c, "int", default_expr=def_c)
                cands_v.append((ex_p, k_p, T_ov_len if k_p == "int" else None, True, f"composite L{l} attend(pos)"))

        best_cv: tuple[float, dict[str, Any]] | None = None
        for ex_cv, k_cv, dom_cv, isp_cv, nt_cv in cands_v:
            sv_cv = _eval_expr_on_env(lst, ex_cv, x_tr, bindings_ov)
            if sv_cv is None:
                continue
            sym_cv = sv_cv.data.detach().cpu().numpy().astype(np.float64)
            none_cv = sv_cv.is_none.detach().cpu().numpy() if sv_cv.is_none is not None else None
            if Tq == 1 and sym_cv.shape[1] > 1:
                sym_cv = sym_cv[:, -1:]
                if none_cv is not None:
                    none_cv = none_cv[:, -1:]
            feats_cv = _features_from_sym(sym_cv, k_cv, dom_cv, none_cv, max_one_hot=cfg.max_discrete_table)
            fdim_cv = feats_cv.shape[-1]
            yh_cv, _ = _fit_linear_proj(
                feats_cv[:half_c].reshape(-1, fdim_cv),
                delta_c[:half_c].reshape(-1, d),
                feats_cv[half_c:].reshape(-1, fdim_cv),
            )
            r2_cv = _r2_multi(delta_c[half_c:].reshape(-1, d), yh_cv)
            wu_r2_cv = (
                _corr(sym_cv, (delta_c @ lst.reads.astype(np.float64).T)[..., 0]) ** 2
                if (lst.out == 1 and sym_cv.ndim == 2)
                else 0.0
            )
            sc_cv = max(r2_cv, wu_r2_cv if wu_r2_cv >= 0.85 else 0.0)
            if (r2_cv >= 0.72 or wu_r2_cv >= 0.85) and (best_cv is None or sc_cv > best_cv[0]):
                best_cv = (sc_cv, {
                    "kind": k_cv, "domain": dom_cv, "expr": ex_cv,
                    "ov_units": ulist_c, "kernel": ki_c,
                    "is_pos": isp_cv, "is_pos_clock": False,
                    "is_composite": True,
                    "note": f"{nt_cv} (r2={r2_cv:.2f})",
                })
        return None if best_cv is None else best_cv[1]

    for _k_sig, items in by_kernel.items():
        ki = items[0][2]
        is_comp_ki = ki.notes.startswith("composite")
        if ki.is_hole:
            hole_u_ki = [(h, c) for h, c, _ in items]
            if l == lst.n_layers - 1 and l >= 1 and hole_u_ki:
                u_flat_kh = [h_c * D + c_c for h_c, c_c in hole_u_ki]
                Wo_kh = np.stack([ly.ov[h_c, c_c, 2].astype(np.float64) for h_c, c_c in hole_u_ki], axis=0)
                delta_kh = ov_all[:, :, u_flat_kh] @ Wo_kh
                comp_kh = decompile_composite.lift_composite_mlp_bank(
                    lst, delta_kh, lst.reads.astype(np.float64), ledger, vs, cfg.max_discrete_table,
                )
                if comp_kh is not None:
                    ex_kh, k_kh, dom_kh, nt_kh = comp_kh
                    banks.append({
                        "kind": k_kh, "domain": dom_kh, "expr": ex_kh,
                        "ov_units": hole_u_ki, "kernel": ki,
                        "is_composite": True,
                        "note": nt_kh.replace("composite L1", f"composite L{l} attn"),
                    })
                    continue
            banks.append({
                "kind": "hole",
                "expr": _hole_expr(sorted(set(ki.q_streams + ki.k_streams)), "real"),
                "ov_units": hole_u_ki,
                "kernel": ki,
                "note": ki.notes,
            })
            continue

        # Lever 2 shortcut: for an `l >= 1` composite kernel, lift the whole kernel's OV bank
        # directly against clean non-hole value streams!
        if is_comp_ki:
            all_u_comp = [(h, c) for h, c, _ in items]
            cv_bk = _try_composite_ov_value(ki, all_u_comp)
            if cv_bk is not None:
                banks.append(cv_bk)
                continue
        n_banks_before = len(banks)

        open_units: list[tuple[int, int, str, list[str]]] = []
        gated_units: list[tuple[int, int, str, str, np.ndarray]] = []
        unattr_units: list[tuple[int, int]] = []

        for h, c, _ in items:
            g_pre = nr_q @ ly.ov[h, c, 0].astype(np.float64)
            g_act = 1.0 / (1.0 + np.exp(-np.clip(g_pre, -40.0, 40.0)))
            v_at = _attribute_unit_read(
                f"L{l} OV {h}.{c}", ("v",), ly.ov[h, c, 1], nr_by_stream, nr_total,
                in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=2,
            )
            v_names = [s for s, _ in v_at]
            v_name = v_names[0] if v_names else "one"
            if float(np.mean(g_act)) >= 0.45 and (float(np.std(g_act)) < 0.08 or float(np.quantile(g_act, 0.05)) >= 0.35):
                if v_name == "one":
                    unattr_units.append((h, c))
                else:
                    open_units.append((h, c, v_name, v_names))
            else:
                g_at = _attribute_unit_read(
                    f"L{l} OV {h}.{c}", ("gate",), ly.ov[h, c, 0], nr_q_map, nr_q,
                    in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
                )
                g_name = g_at[0][0] if g_at else "one"
                if g_name == "one" or v_name == "one":
                    unattr_units.append((h, c))
                else:
                    gated_units.append((h, c, g_name, v_name, g_act))

        if unattr_units:
            banks.append({
                "kind": "hole",
                "expr": _hole_expr(sorted(set(ki.q_streams + ki.k_streams)), "real"),
                "ov_units": unattr_units,
                "kernel": ki,
                "note": "unattributed OV units",
            })

        # --- 1. Open-gated units ---
        by_v: dict[str, list[tuple[int, int]]] = {}
        counts_v: dict[str, int] = {}
        for _, _, vn, _ in open_units:
            counts_v[vn] = counts_v.get(vn, 0) + 1
        maj_v = max(counts_v, key=counts_v.get) if counts_v else "one"
        for h, c, vn, vns in open_units:
            eff_v = maj_v if (vn != maj_v and maj_v in vns and counts_v.get(maj_v, 0) >= 2) else vn
            by_v.setdefault(eff_v, []).append((h, c))

        for vn, ulist in by_v.items():
            vs_s = ledger[vn]
            if vs_s.is_hole:
                cv_bk = _try_composite_ov_value(ki, ulist) if (l >= 1 and (is_comp_ki or ki.kind == "uniform")) else None
                if cv_bk is not None:
                    banks.append(cv_bk)
                    continue
                banks.append({
                    "kind": "hole",
                    "expr": _hole_expr(sorted(set(ki.q_streams + ki.k_streams + [vn])), "real"),
                    "ov_units": ulist, "kernel": ki, "note": f"open OV reading hole ({vn})",
                })
                continue
            Wo_bank = np.stack([ly.ov[h, c, 2].astype(np.float64) for h, c in ulist], axis=0)
            svs = np.linalg.svd(Wo_bank, compute_uv=False)
            eff_rank = int(np.sum(svs > 0.05 * max(float(svs[0]), 1e-12)))

            if ki.kind == "uniform" and vs_s.kind == "int" and vs_s.domain is not None and vs_s.domain <= cfg.max_discrete_table:
                if eff_rank >= 2:
                    banks.append({
                        "kind": "vec", "domain": vs_s.domain,
                        "expr": ["hist", vn],
                        "ov_units": ulist, "kernel": ki, "note": "btga uniform vec hist",
                    })
                    continue

            # OV Fourier `(cos, sin)` quadrature detection for `(% (+ a b) p)` (strictly `T == 2, Tq == 1` & `cur-pos` legal!)
            T_ov = int(nr_total.shape[1])
            can_cur_pos = (lst.arch != "btga") or lst.pos_embed
            if (
                can_cur_pos and eff_rank >= 2 and vs_s.kind == "int" and vs_s.domain is not None
                and 3 <= vs_s.domain <= cfg.max_discrete_table and lst.out == vs_s.domain
                and T_ov == 2 and Tq == 1 and vs_s.sym.shape[1] == 2
            ):
                p = vs_s.domain
                u_flat_q = [h * D + c for h, c in ulist]
                delta_q = ov_all[:, :, u_flat_q] @ Wo_bank
                v0 = np.clip(np.rint(vs_s.sym[:vs, 0]).astype(np.int64), 0, p - 1)
                v1 = np.clip(np.rint(vs_s.sym[:vs, 1]).astype(np.int64), 0, p - 1)
                s_idx_q = (v0 + v1) % p
                half = max(1, B_tr // 2)
                dq_tgt = delta_q[:, 0]
                mu_q = np.zeros((p, d), dtype=np.float64)
                for kp in range(p):
                    mk = s_idx_q[:half] == kp
                    if mk.any():
                        mu_q[kp] = dq_tgt[:half][mk].mean(axis=0)
                fft_pw_q = np.sum(np.abs(np.fft.rfft(mu_q, axis=0)) ** 2, axis=-1)
                n_fq = max(1, min(3, len(fft_pw_q) - 1))
                top_kq = [int(k) + 1 for k in np.argsort(-fft_pw_q[1:])[:n_fq]]
                ang_s = (2.0 * math.pi / p) * s_idx_q
                B_q = np.stack([fn(k_f * ang_s) for k_f in top_kq for fn in (np.cos, np.sin)], axis=1)
                yh_q, _ = _fit_linear_proj(B_q[:half], dq_tgt[:half], B_q[half:])
                if _r2_multi(dq_tgt[half:], yh_q) > 0.85:
                    banks.append({
                        "kind": "int", "domain": p,
                        "expr": ["%", ["+", ["gather", vn, 0], vn], p],
                        "ov_units": ulist, "kernel": ki, "note": f"btga OV Fourier quadrature Z_{p}",
                    })
                    continue

            if eff_rank == 1 and vs_s.kind in ("int", "real"):
                h0, c0 = max(ulist, key=lambda hc: float(np.linalg.norm(ly.ov[hc[0], hc[1], 2])))
                v_proj = nr_total @ ly.ov[h0, c0, 1].astype(np.float64)
                res_v = _analyze_1d_curve(vs_s.sym[:vs], v_proj, vn, vs_s.kind, vs_s.domain)
                if res_v is not None and res_v[0] != vn:
                    ex_a, k_a = _build_attend_expr(ki, res_v[0], res_v[2])
                    banks.append({
                        "kind": k_a,
                        "domain": None if k_a == "real" else (2 if k_a == "bool" else vs_s.domain),
                        "expr": ex_a,
                        "ov_units": ulist, "kernel": ki, "note": "btga scalar predicate attend",
                    })
                    continue

            # Destructive write check `(- vn (attend ...))`
            u_flat = [h * D + c for h, c in ulist]
            delta_b = ov_all[:, :, u_flat] @ Wo_bank
            vn_delta = vs_s.delta[:vs, -1:] if (Tq == 1 and vs_s.delta.shape[1] > 1) else vs_s.delta[:vs]
            if _corr(delta_b, -vn_delta) > 0.65 and ki.kind in ("uniform", "attend~", "ema~"):
                ex_a, _ = _build_attend_expr(ki, vn, vs_s.kind)
                banks.append({
                    "kind": "real" if ki.kind in ("uniform", "attend~", "ema~") else vs_s.kind,
                    "domain": None if ki.kind in ("uniform", "attend~", "ema~") else vs_s.domain,
                    "expr": ["-", vn, ex_a],
                    "ov_units": ulist, "kernel": ki, "note": "btga destructive write",
                })
                continue

            # Default `'none` ONLY when a hard boolean filter can actually miss (not total `gather` on `domain <= T`!)
            is_total_gather = False
            if (
                ki.kind == "attend" and ki.is_bool_score and isinstance(ki.score_expr, list)
                and len(ki.score_expr) == 4 and ki.score_expr[0] == "if"
                and isinstance(ki.score_expr[1], list) and ki.score_expr[1][:1] == ["="]
                and not lst.causal and len(ki.k_streams) == 1 and ki.k_streams[0] in ledger
                and ledger[ki.k_streams[0]].is_pos_clock
                and len(ki.q_streams) == 1 and ki.q_streams[0] in ledger
            ):
                qst_g = ledger[ki.q_streams[0]]
                if qst_g.domain is not None and qst_g.domain <= int(nr_total.shape[1]) and (qst_g.is_none is None or not bool(qst_g.is_none.any())):
                    is_total_gather = True
            def_ex = "'none" if (ki.kind == "attend" and ki.is_bool_score and vs_s.kind == "int" and not is_total_gather) else None
            ex_a, k_a = _build_attend_expr(ki, vn, vs_s.kind, default_expr=def_ex)
            dom_a = (int(nr_total.shape[1]) if (ki.kind == "anti~" and vs_s.is_pos) else (vs_s.domain if k_a == vs_s.kind else None))
            banks.append({
                "kind": k_a, "domain": dom_a,
                "expr": ex_a,
                "ov_units": ulist, "kernel": ki,
                "is_pos": (vs_s.is_pos and k_a == "int"),
                "is_pos_clock": False,
                "note": f"btga open attend ({ki.kind})",
            })

        # --- 2. Gated units ---
        by_gv: dict[tuple[str, str], list[tuple[int, int, np.ndarray]]] = {}
        for h, c, gn, vn, ga in gated_units:
            by_gv.setdefault((gn, vn), []).append((h, c, ga))

        for (gn, vn), gulist in by_gv.items():
            gs, vs_s = ledger[gn], ledger[vn]
            ulist = [(h, c) for h, c, _ in gulist]

            # Never try to build expressions referencing hole streams (prevents `kl=99.0` dead patches!)
            if gs.is_hole or vs_s.is_hole:
                banks.append({
                    "kind": "hole",
                    "expr": _hole_expr(sorted({gn, vn}), "real"),
                    "ov_units": ulist, "kernel": ki, "note": f"gated OV reading hole ({gn}, {vn})",
                })
                continue

            # 2a. Disjoint discrete partition gate OR whole-bank linear-bridge -> v4 `(count-of gn)`!
            if gs.kind == "int" and gs.domain is not None and gn == vn and len(gulist) >= 2 and gs.domain <= 32 and ki.kind == "uniform":
                g_stack = np.stack([ga for _, _, ga in gulist], axis=-1)
                gs_q = gs.sym[:vs, -1:] if (Tq == 1 and gs.sym.shape[1] > 1) else gs.sym[:vs]
                gi = np.clip(np.rint(gs_q).astype(np.int64), 0, gs.domain - 1)
                peaks = [
                    int(np.argmax([float(g_stack[gi == k, u].mean()) if (gi == k).any() else -1.0 for k in range(gs.domain)]))
                    for u in range(len(gulist))
                ]
                g_sum = g_stack.sum(axis=-1)
                is_partition = len(set(peaks)) >= 2 and float(np.std(g_sum)) < 0.35 and float(np.mean(g_sum)) > 0.5
                if not is_partition and len(set(peaks)) >= 2:
                    # Also check whole-bank held-out linear bridge from `(count-of gn)` directly!
                    u_flat_c = [h * D + c for h, c in ulist]
                    Wo_c = np.stack([ly.ov[h, c, 2].astype(np.float64) for h, c in ulist], axis=0)
                    delta_c = ov_all[:, :, u_flat_c] @ Wo_c
                    gv_c = gs.sym[:vs]
                    T_c = gv_c.shape[1]
                    eq_c = (np.rint(gv_c[:, :, None]) == np.rint(gv_c[:, None, :]))
                    if lst.causal:
                        eq_c = eq_c & np.tril(np.ones((T_c, T_c), dtype=bool))[None]
                    cnt_c = eq_c.sum(axis=-1).astype(np.float64)
                    if Tq == 1:
                        cnt_c = cnt_c[:, -1:]
                    cnt_oh = np.eye(T_c + 1, dtype=np.float64)[np.clip(np.rint(cnt_c).astype(np.int64), 0, T_c)]
                    half = max(1, B_tr // 2)
                    Yh_c, _ = _fit_linear_proj(
                        cnt_oh[:half].reshape(-1, T_c + 1), delta_c[:half].reshape(-1, d),
                        cnt_oh[half:].reshape(-1, T_c + 1),
                    )
                    if _r2_multi(delta_c[half:].reshape(-1, d), Yh_c) >= 0.85:
                        is_partition = True
                if is_partition:
                    banks.append({
                        "kind": "int", "domain": lst.n + 1,
                        "expr": ["count-of", gn],
                        "ov_units": ulist, "kernel": ki, "note": "btga disjoint count-of",
                    })
                    continue

            # 2a(ii). `pos`-gated bidirectional uniform histogram bank -> v4 `cumsum` sort!
            T_ov_g = int(nr_total.shape[1])
            can_cur_pos_g = (lst.arch != "btga") or lst.pos_embed
            if (
                not lst.causal and gs.is_pos_clock and vs_s.kind == "int" and vs_s.domain is not None
                and vs_s.domain <= cfg.max_discrete_table and ki.kind == "uniform" and len(gulist) >= 2
                and T_ov_g == lst.n
            ):
                u_flat_s = [h * D + c for h, c in ulist]
                Wo_s = np.stack([ly.ov[h, c, 2].astype(np.float64) for h, c in ulist], axis=0)
                delta_s = ov_all[:, :, u_flat_s] @ Wo_s
                half = max(1, B_tr // 2)
                vi_s = np.clip(np.rint(vs_s.sym[:vs]).astype(np.int64), 0, vs_s.domain - 1)
                oh_s = np.eye(vs_s.domain, dtype=np.float64)[vi_s]
                hist_s = oh_s.mean(axis=1, keepdims=True)  # [B_tr, 1, V]
                cdf_s = np.cumsum(hist_s, axis=-1) * float(T_ov_g)
                pq_s = gs.sym[:vs, -1:] if (Tq == 1 and gs.sym.shape[1] > 1) else gs.sym[:vs]
                sort_p = np.argmax(pq_s[..., None] < cdf_s - 1e-6, axis=-1)
                sort_p = np.where(~(pq_s[..., None] < cdf_s - 1e-6).any(axis=-1), vs_s.domain - 1, sort_p)
                sort_oh = np.eye(vs_s.domain, dtype=np.float64)[sort_p]
                Yh_so, _ = _fit_linear_proj(
                    sort_oh[:half].reshape(-1, vs_s.domain), delta_s[:half].reshape(-1, d),
                    sort_oh[half:].reshape(-1, vs_s.domain),
                )
                if _r2_multi(delta_s[half:].reshape(-1, d), Yh_so) >= 0.85:
                    clauses = [
                        [["<", gn, ["*", ["ref", "_cdf", k], "n"]], k]
                        for k in range(vs_s.domain - 1)
                    ]
                    clauses.append(["else", vs_s.domain - 1])
                    banks.append({
                        "kind": "int", "domain": vs_s.domain,
                        "expr": ["let", [["_cdf", ["cumsum", ["hist", vn]]]], ["cond", *clauses]],
                        "ov_units": ulist, "kernel": ki, "note": "btga pos-gated cumsum sort",
                    })
                    continue

            # 2a(iii). Gated OV Fourier quadrature `sigmoid(W_g(in_cur)) * W_v(in_other)` -> `(% (+ (gather in 0) in) p)`!
            if (
                can_cur_pos_g and gn == vn and vs_s.kind == "int" and vs_s.domain is not None
                and 3 <= vs_s.domain <= cfg.max_discrete_table and lst.out == vs_s.domain
                and T_ov_g == 2 and Tq == 1 and vs_s.sym.shape[1] == 2 and len(gulist) >= 2
            ):
                p = vs_s.domain
                u_flat_fq = [h * D + c for h, c in ulist]
                Wo_fq = np.stack([ly.ov[h, c, 2].astype(np.float64) for h, c in ulist], axis=0)
                delta_fq = ov_all[:, :, u_flat_fq] @ Wo_fq
                v0 = np.clip(np.rint(vs_s.sym[:vs, 0]).astype(np.int64), 0, p - 1)
                v1 = np.clip(np.rint(vs_s.sym[:vs, 1]).astype(np.int64), 0, p - 1)
                s_idx_fq = (v0 + v1) % p
                half = max(1, B_tr // 2)
                dq_tgt = delta_fq[:, 0]
                mu_fq = np.zeros((p, d), dtype=np.float64)
                for kp in range(p):
                    mk = s_idx_fq[:half] == kp
                    if mk.any():
                        mu_fq[kp] = dq_tgt[:half][mk].mean(axis=0)
                fft_pw = np.sum(np.abs(np.fft.rfft(mu_fq, axis=0)) ** 2, axis=-1)
                n_f = max(1, min(3, len(fft_pw) - 1))
                top_ks = [int(k) + 1 for k in np.argsort(-fft_pw[1:])[:n_f]]
                ang_s = (2.0 * math.pi / p) * s_idx_fq
                B_fq = np.stack([fn(k_f * ang_s) for k_f in top_ks for fn in (np.cos, np.sin)], axis=1)
                yh_fq, _ = _fit_linear_proj(B_fq[:half], dq_tgt[:half], B_fq[half:])
                if _r2_multi(dq_tgt[half:], yh_fq) > 0.80:
                    banks.append({
                        "kind": "int", "domain": p,
                        "expr": ["%", ["+", ["gather", vn, 0], vn], p],
                        "ov_units": ulist, "kernel": ki, "note": f"btga gated OV Fourier quadrature Z_{p}",
                    })
                    continue

            # 2b. Staggered continuous `x`-gate -> v4 `(rank gn)` (strictly `j <= i` when `lst.causal`!)
            if gs.kind == "real" and len(gulist) >= 3:
                u_flat = [h * D + c for h, c in ulist]
                Wo_b = np.stack([ly.ov[h, c, 2].astype(np.float64) for h, c in ulist], axis=0)
                delta_b = ov_all[:, :, u_flat] @ Wo_b
                flat_d = delta_b.reshape(-1, d)
                _, _, Vt = np.linalg.svd(flat_d - flat_d.mean(0), full_matrices=False)
                pc1 = (flat_d @ Vt[0]).reshape(B_tr, Tq)
                gv = gs.sym[:vs]  # [B_tr, T]
                T_g = gv.shape[1]
                if lst.causal:
                    tril_g = np.tril(np.ones((T_g, T_g), dtype=bool))[None]
                    rk_lt = ((gv[:, None, :] < gv[:, :, None]) & tril_g).sum(axis=-1).astype(np.float64)
                    rk_gt = ((gv[:, None, :] > gv[:, :, None]) & tril_g).sum(axis=-1).astype(np.float64)
                else:
                    rk_lt = (gv[:, None, :] < gv[:, :, None]).sum(axis=-1).astype(np.float64)
                    rk_gt = (gv[:, None, :] > gv[:, :, None]).sum(axis=-1).astype(np.float64)
                if Tq == 1:
                    rk_lt, rk_gt = rk_lt[:, -1:], rk_gt[:, -1:]
                r2_lt, r2_gt = _corr(pc1, rk_lt) ** 2, _corr(pc1, rk_gt) ** 2
                best_rk_r2 = max(r2_lt, r2_gt)
                best_rk_ex: Any = ["rank", gn] if r2_lt >= r2_gt else ["rank", ["-", gn]]
                if best_rk_r2 <= 0.85 and T_g <= cfg.max_discrete_table:
                    half = max(1, B_tr // 2)
                    for rk_arr, rk_cand_ex in ((rk_lt, ["rank", gn]), (rk_gt, ["rank", ["-", gn]])):
                        rk_oh = np.eye(T_g, dtype=np.float64)[np.clip(np.rint(rk_arr).astype(np.int64), 0, T_g - 1)]
                        Yh_rk, _ = _fit_linear_proj(
                            rk_oh[:half].reshape(-1, T_g), delta_b[:half].reshape(-1, d),
                            rk_oh[half:].reshape(-1, T_g),
                        )
                        r2_oh = _r2_multi(delta_b[half:].reshape(-1, d), Yh_rk)
                        if r2_oh > best_rk_r2:
                            best_rk_r2, best_rk_ex = r2_oh, rk_cand_ex
                if best_rk_r2 > 0.80:
                    banks.append({
                        "kind": "int", "domain": T_g,
                        "expr": best_rk_ex,
                        "ov_units": ulist, "kernel": ki, "note": "btga staggered rank",
                    })
                    continue

            # 2c. Cluster gated units by gate activation correlation (v4: always `(if pred expr 0)`, never `(at pred expr)`!)
            g_vecs = np.stack([ga.reshape(-1) for _, _, ga in gulist], axis=0)
            g_clusters = _cluster_by_write_dir(g_vecs - g_vecs.mean(axis=-1, keepdims=True), cos_thresh=0.80)
            gs_q = gs.sym[:vs, -1:] if (Tq == 1 and gs.sym.shape[1] > 1) else gs.sym[:vs]
            for cl in g_clusters:
                sub_u = [ulist[idx] for idx in cl]
                g0 = gulist[cl[0]][2]
                g_pred = _analyze_1d_curve(gs_q, g0, gn, gs.kind, gs.domain)
                # Inspect `W_v` projection for discrete `uniform` heads so we emit `(frac (= vn c))` instead of bogus `(mean (real vn))`!
                v_ex_use: Any = vn
                v_k_use: str = vs_s.kind
                if ki.kind == "uniform" and vs_s.kind == "int" and vs_s.domain is not None and vs_s.domain <= cfg.max_discrete_table:
                    h_v0, c_v0 = max(sub_u, key=lambda hc: float(np.linalg.norm(ly.ov[hc[0], hc[1], 2])))
                    v_proj_c = nr_total @ ly.ov[h_v0, c_v0, 1].astype(np.float64)
                    res_vc = _analyze_1d_curve(vs_s.sym[:vs], v_proj_c, vn, vs_s.kind, vs_s.domain)
                    if res_vc is not None and res_vc[0] != vn:
                        v_ex_use, v_k_use = res_vc[0], res_vc[2]
                ex_inner, k_inner = _build_attend_expr(ki, v_ex_use, v_k_use)
                if g_pred is not None and g_pred[2] == "bool":
                    zero_lit: Any = 0.0 if k_inner == "real" else 0
                    ex = ["if", g_pred[0], ex_inner, zero_lit]
                    banks.append({
                        "kind": k_inner, "domain": vs_s.domain if k_inner == vs_s.kind else None,
                        "expr": ex,
                        "ov_units": sub_u, "kernel": ki, "note": "btga if-gated attend",
                    })
                elif gs.kind == "real" and k_inner == "real":
                    banks.append({
                        "kind": "real", "domain": None, "expr": ["*", gn, ex_inner],
                        "ov_units": sub_u, "kernel": ki, "note": "btga bilinear product",
                    })
                else:
                    # Fallback: try un-gated `(attend kernel val)` (e.g. `rotate` / `hop2` with soft positive gate scaling!)
                    # `verify_bank_patch` strictly falsifies this if the gate actually mattered!
                    def_f = "'none" if (ki.kind == "attend" and ki.is_bool_score and v_k_use == "int") else None
                    ex_ug, k_ug = _build_attend_expr(ki, v_ex_use, v_k_use, default_expr=def_f)
                    dom_ug = vs_s.domain if k_ug == vs_s.kind else None
                    banks.append({
                        "kind": k_ug, "domain": dom_ug, "expr": ex_ug,
                        "ov_units": sub_u, "kernel": ki,
                        "is_pos": (vs_s.is_pos and k_ug == "int"),
                        "is_pos_clock": False,
                        "note": f"btga softly-gated attend ({ki.kind})",
                    })

        # Lever 2 pooled fallback: for an `l >= 1` non-hole kernel, if per-(g,v) lifting
        # fragmented hole-reading OV units into holes, pool them and test `_try_composite_ov_value`!
        if l >= 1:
            hole_idxs = [
                idx_b for idx_b in range(n_banks_before, len(banks))
                if banks[idx_b].get("kind") == "hole"
            ]
            if hole_idxs:
                pooled_u = [hc for idx_b in hole_idxs for hc in banks[idx_b]["ov_units"]]
                cv_pool = _try_composite_ov_value(ki, pooled_u)
                if cv_pool is not None:
                    hole_set = set(hole_idxs)
                    banks = [bk for idx_b, bk in enumerate(banks) if idx_b not in hole_set]
                    banks.append(cv_pool)

    return banks, ejected


# --- Stage 3d: MLP Pole-Splitting, Write-Subspace Clustering & Local Derivation (v4 Native) ------

def _lift_local_banks(
    lst: asm.Listing,
    l: int,
    ly: asm.Layer,
    layer_cache: dict[str, Any],
    items_raw: list[dict[str, Any]],
    ledger: dict[str, LedgerStream],
    W_U: np.ndarray,
    G_U: np.ndarray,
    wu_rms_col: float,
    is_final_layer: bool,
    vs: int,
    cfg: DecompileConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Derive v4 local circuit banks from pre-attributed unit poles/writes."""
    d = lst.d
    C = lst.out
    null_temp: list[dict[str, Any]] = []
    by_reads: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    unattr: list[dict[str, Any]] = []

    for it in items_raw:
        if is_final_layer and it.get("check_null_temp", False):
            wd = it["wd"]
            wd_norm = float(np.linalg.norm(wd))
            if wd_norm > cfg.active_eps and wu_rms_col > 1e-10:
                proj_norm = math.sqrt(max(0.0, float(wd @ (G_U @ wd))))
                if proj_norm / (wu_rms_col * wd_norm) < 0.08:
                    null_temp.append(it)
                    continue
        rs = it["reads"]
        if not rs:
            unattr.append(it)
        else:
            by_reads.setdefault(rs, []).append(it)

    banks: list[dict[str, Any]] = []

    # Lever 2 pooled final-layer composite MLP check: before fragmenting hole-reading final-layer
    # MLP units across 10-25 distinct upstream-hole subsets, test their combined residual write!
    if is_final_layer and l >= 1:
        hole_rs_keys = [rs_k for rs_k in by_reads if any(ledger[rn].is_hole for rn in rs_k)]
        pooled_hole_items = [it for rs_k in hole_rs_keys for it in by_reads[rs_k]] + list(unattr)
        if pooled_hole_items:
            delta_pool = sum(it["write"] for it in pooled_hole_items)
            comp_pool = decompile_composite.lift_composite_mlp_bank(
                lst, delta_pool[:vs], W_U, ledger, vs, cfg.max_discrete_table,
            )
            if comp_pool is not None:
                ex_cp, k_cp, dom_cp, nt_cp = comp_pool
                all_rs = sorted({rn for rs_k in hole_rs_keys for rn in rs_k})
                banks.append({
                    "kind": k_cp, "domain": dom_cp, "expr": ex_cp,
                    "read_streams": all_rs,
                    "units": list(dict.fromkeys(it["unit"].rstrip("+-") for it in pooled_hole_items)),
                    "delta": delta_pool,
                    "dof": sum(it["dof"] for it in pooled_hole_items),
                    "is_composite": True,
                    "note": nt_cp,
                })
                for rs_k in hole_rs_keys:
                    del by_reads[rs_k]
                unattr = []

    if unattr:
        delta_u = sum(it["write"] for it in unattr)
        if float(np.var(delta_u[:vs])) < 1e-10:
            banks.append({
                "kind": "dead", "expr": 0, "read_streams": [],
                "units": list(dict.fromkeys(it["unit"].rstrip("+-") for it in unattr)),
                "delta": delta_u, "dof": sum(it["dof"] for it in unattr),
                "note": "zero-variance dead local units",
            })
        else:
            banks.append({
                "kind": "hole",
                "expr": _hole_expr([], "real"),
                "read_streams": [],
                "units": list(dict.fromkeys(it["unit"].rstrip("+-") for it in unattr)),
                "delta": delta_u,
                "dof": sum(it["dof"] for it in unattr),
                "note": "unattributed local units",
            })

    # Merge subset-read units (e.g. SwiGLU bias-cancellation neurons reading only `s1`)
    # into a superset-read bank `(s0, s1)` whenever they write strictly into the same subspace!
    sup_keys = [k for k in by_reads if len(k) == 2]
    for rs_sub in [k for k in list(by_reads) if len(k) == 1]:
        s_sub = rs_sub[0]
        cands_sup = [k for k in sup_keys if s_sub in k and k in by_reads]
        if not cands_sup:
            continue
        rem_sub: list[dict[str, Any]] = []
        for it in by_reads[rs_sub]:
            wd_v = it["wd"].astype(np.float64)
            wn2 = float(np.dot(wd_v, wd_v))
            merged = False
            if wn2 > 1e-12:
                for rs_sup in cands_sup:
                    W_sup = np.stack([x_i["wd"].astype(np.float64) for x_i in by_reads[rs_sup]], axis=0)
                    _, sv_s, Vt_s = np.linalg.svd(W_sup, full_matrices=False)
                    r_s = int(np.sum(sv_s > 1e-4 * max(float(sv_s[0]), 1e-12)))
                    if r_s > 0:
                        proj = Vt_s[:r_s] @ wd_v
                        if float(np.dot(proj, proj)) / wn2 >= 0.80:
                            by_reads[rs_sup].append(it)
                            merged = True
                            break
            if not merged:
                rem_sub.append(it)
        if rem_sub:
            by_reads[rs_sub] = rem_sub
        else:
            del by_reads[rs_sub]

    for r_streams, grp_items in by_reads.items():
        wd_mat = np.stack([it["wd"] for it in grp_items], axis=0)
        is_compressed_expand = (
            len(r_streams) == 1
            and ledger[r_streams[0]].kind == "int"
            and ledger[r_streams[0]].domain is not None
            and ledger[r_streams[0]].subspace_dim > 0
            and ledger[r_streams[0]].subspace_dim < ledger[r_streams[0]].domain - 1
        )
        if len(grp_items) > 1 and not is_final_layer and not is_compressed_expand:
            clusters = _cluster_by_write_dir(wd_mat, cos_thresh=0.25)
        else:
            clusters = [list(range(len(grp_items)))]

        for cl in clusters:
            sub_items = [grp_items[idx] for idx in cl]
            delta_b = sum(it["write"] for it in sub_items)
            delta_tr = delta_b[:vs]
            B_tr, Tq, _ = delta_tr.shape
            units = list(dict.fromkeys(it["unit"].rstrip("+-") for it in sub_items))
            bank_dof = sum(it["dof"] for it in sub_items)
            if float(np.var(delta_tr)) < 1e-10:
                banks.append({
                    "kind": "hole", "expr": _hole_expr(list(r_streams), "real"),
                    "read_streams": list(r_streams), "units": units, "delta": delta_b,
                    "dof": bank_dof, "note": "zero-variance local bank",
                })
                continue

            flat_tr = delta_tr.reshape(-1, d)
            _, svs, Vt = np.linalg.svd(flat_tr - flat_tr.mean(0), full_matrices=False)
            pc1_tr = (flat_tr @ Vt[0]).reshape(B_tr, Tq)
            rank1_frac = float(svs[0] ** 2 / max(1e-12, np.sum(svs**2)))
            eff_dim = int(np.sum(svs > 0.05 * max(float(svs[0]), 1e-12)))

            def sym_tr(st: LedgerStream) -> np.ndarray:
                s_v = st.sym[:vs]
                return s_v[:, -1:] if (Tq == 1 and s_v.shape[1] > 1) else s_v

            derived = False
            # Lever 2: When an `is_final_layer` MLP bank reads upstream hole streams (e.g. L0 Fourier trig products),
            # try input-anchored composite MLP lifting strictly on `[:vs]` before emitting a hole!
            if any(ledger[rn].is_hole for rn in r_streams):
                if is_final_layer and l >= 1:
                    comp_mlp = decompile_composite.lift_composite_mlp_bank(
                        lst, delta_tr, W_U, ledger, vs, cfg.max_discrete_table,
                    )
                    if comp_mlp is not None:
                        ex_cm, k_cm, dom_cm, nt_cm = comp_mlp
                        banks.append({
                            "kind": k_cm, "domain": dom_cm, "expr": ex_cm,
                            "read_streams": list(r_streams), "units": units, "delta": delta_b,
                            "dof": bank_dof, "is_composite": True, "note": nt_cm,
                        })
                        continue
                htype_h: Any = "real" if eff_dim <= 1 else ["vec", max(1, eff_dim)]
                banks.append({
                    "kind": "hole",
                    "expr": _hole_expr(list(r_streams), htype_h),
                    "read_streams": list(r_streams), "units": units, "delta": delta_b,
                    "dof": bank_dof, "note": f"local bank reading hole ({', '.join(r_streams)})",
                })
                continue

            # Pure positional clock cleanup: ONLY when ALL inputs are pure functions of the position clock
            # (never content-retrieved positions referencing `in`/`x`!) AND the bank preserves `0..T-1` (`pos_acc >= 0.85`)!
            def _is_pure_pos(nm_chk: str, _seen: set[str] | None = None) -> bool:
                st_chk = ledger.get(nm_chk)
                if st_chk is None or st_chk.is_hole:
                    return False
                if st_chk.is_pos_clock:
                    return True
                if nm_chk in ("in", "x", "one"):
                    return False
                seen = set() if _seen is None else _seen
                if nm_chk in seen:
                    return False
                seen.add(nm_chk)
                refs_c: set[str] = set()
                _collect_refs(st_chk.expr, refs_c)
                if "in" in refs_c or "x" in refs_c:
                    return False
                return bool(refs_c) and all(_is_pure_pos(r_c, seen) for r_c in refs_c if r_c in ledger)

            pos_canon = next((st_p for st_p in ledger.values() if st_p.is_pos_clock and not st_p.is_hole), None)
            if pos_canon is not None and Tq > 1 and all(_is_pure_pos(rn) for rn in r_streams):
                dm_pos = delta_tr.mean(axis=0, keepdims=True)
                vp_m = float(np.var(dm_pos))
                vr_m = float(np.mean((delta_tr - dm_pos) ** 2))
                if vp_m > 1e-10 and vp_m / (vp_m + vr_m + 1e-12) >= 0.94:
                    half_p = max(1, B_tr // 2)
                    p_idx_m = np.broadcast_to(np.arange(Tq)[None, :], (B_tr, Tq))
                    cents_m = delta_tr[:half_p].mean(axis=0)
                    dists_m = np.sum((delta_tr[half_p:, :, None, :] - cents_m[None, None, :, :]) ** 2, axis=-1)
                    if float((dists_m.argmin(-1) == p_idx_m[half_p:]).mean()) >= 0.85:
                        banks.append({
                            "kind": "cleanup", "expr": pos_canon.name, "domain": pos_canon.domain,
                            "read_streams": list(r_streams), "units": units, "delta": delta_b,
                            "dof": bank_dof, "note": f"positional basis cleanup of {pos_canon.name}",
                        })
                        continue

            # Collapse ONLY true duplicate `is_pos_clock` aliases (never content-retrieved `is_pos` streams!)
            if pos_canon is not None and len(r_streams) >= 2:
                dedup_r: list[str] = []
                seen_pos_r = False
                for rn in r_streams:
                    if ledger[rn].is_pos_clock:
                        if not seen_pos_r:
                            dedup_r.append(pos_canon.name)
                            seen_pos_r = True
                    else:
                        dedup_r.append(rn)
                r_streams = tuple(dedup_r)

            # --- Case 1: Single input stream `s1` ---
            if len(r_streams) == 1:
                s1 = ledger[r_streams[0]]
                sq1 = sym_tr(s1)

                # 1a. `vec` stream -> v4 `argmax` / `argmin` / `(ref v k)` / `(+ v)`
                if s1.kind == "vec" and sq1.ndim == 3:
                    V_len = int(sq1.shape[-1])
                    if C <= cfg.max_discrete_table and V_len == C:
                        lg_b = delta_tr @ W_U.T
                        if float((lg_b.argmax(-1) == sq1.argmax(-1)).mean()) >= 0.95:
                            banks.append({
                                "kind": "int", "domain": C, "expr": ["argmax", s1.name],
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": "mlp argmax",
                            })
                            derived = True
                        elif float((lg_b.argmax(-1) == sq1.argmin(-1)).mean()) >= 0.95:
                            banks.append({
                                "kind": "int", "domain": C, "expr": ["argmin", s1.name],
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": "mlp argmin",
                            })
                            derived = True
                    if not derived and rank1_frac > 0.78 and V_len <= cfg.max_discrete_table:
                        # Check single-component projection `(ref v k)` or total sum `(+ v)`
                        c_sum = _corr(sq1.sum(axis=-1), pc1_tr)
                        best_k_r2, best_k_idx = 0.0, -1
                        for kv in range(V_len):
                            ck = _corr(sq1[..., kv], pc1_tr)
                            if ck * ck > best_k_r2:
                                best_k_r2, best_k_idx = ck * ck, kv
                        if best_k_r2 >= 0.90 and best_k_r2 >= c_sum * c_sum + 0.05:
                            banks.append({
                                "kind": "real", "domain": None, "expr": ["ref", s1.name, best_k_idx],
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": f"mlp vec ref[{best_k_idx}]",
                            })
                            derived = True
                        elif c_sum * c_sum >= 0.90:
                            banks.append({
                                "kind": "real", "domain": None, "expr": ["+", s1.name],
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": "mlp vec sum",
                            })
                            derived = True

                # 1b. 1D -> C-class `bin` readout
                if not derived and is_final_layer and s1.kind in ("real", "int") and 3 <= C <= cfg.max_discrete_table:
                    lg_b = delta_tr @ W_U.T
                    bin_res = _derive_1d_bin_readout(sq1, lg_b, s1.name, C)
                    if bin_res is not None:
                        banks.append({
                            "kind": "int", "domain": C, "expr": bin_res[0],
                            "read_streams": list(r_streams), "units": units, "delta": delta_b,
                            "dof": bank_dof, "note": f"mlp 1D bin readout (agree={bin_res[1]:.3f})",
                        })
                        derived = True

                # 1c. 1D scalar response geometry
                if not derived and rank1_frac > 0.72 and s1.kind != "vec":
                    res_1d = _analyze_1d_curve(sq1, pc1_tr, s1.name, s1.kind, s1.domain)
                    if res_1d is not None:
                        ex1, _r2v, k1 = res_1d
                        banks.append({
                            "kind": k1, "domain": 2 if k1 == "bool" else s1.domain, "expr": ex1,
                            "read_streams": list(r_streams), "units": units, "delta": delta_b,
                            "dof": bank_dof, "note": "mlp 1D curve",
                        })
                        derived = True

                # 1d. Invertible identity re-encoding / readout cleanup of discrete `s1`
                if not derived and s1.kind == "int" and s1.domain is not None and 2 <= s1.domain <= 32:
                    if is_final_layer and s1.domain <= C <= cfg.max_discrete_table:
                        lg_b = delta_tr @ W_U.T
                        if float((lg_b.argmax(-1) == np.rint(sq1)).mean()) >= 0.96:
                            banks.append({
                                "kind": "cleanup", "expr": s1.name, "domain": s1.domain,
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": f"identity readout cleanup of {s1.name}",
                            })
                            derived = True
                    if not derived and s1.subspace_dim > 0 and s1.subspace_dim < s1.domain - 1 and eff_dim >= min(2, s1.domain - 1):
                        half = max(1, B_tr // 2)
                        si_tr = np.clip(np.rint(sq1).astype(np.int64), 0, s1.domain - 1)
                        oh_s1 = np.eye(s1.domain, dtype=np.float64)[si_tr]
                        pred_s1, _ = _fit_linear_proj(
                            delta_tr[:half].reshape(-1, d),
                            oh_s1[:half].reshape(-1, s1.domain),
                            delta_tr[half:].reshape(-1, d),
                        )
                        inv_acc = float((pred_s1.argmax(-1) == si_tr[half:].reshape(-1)).mean())
                        if inv_acc >= 0.96:
                            banks.append({
                                "kind": "cleanup", "expr": s1.name, "domain": s1.domain,
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": f"invertible expansion of {s1.name} (inv_acc={inv_acc:.3f})",
                            })
                            derived = True

            # --- Case 2: Two input streams `(s1, s2)` ---
            elif len(r_streams) == 2:
                s1, s2 = ledger[r_streams[0]], ledger[r_streams[1]]
                # 2a. `vec` + `pos` -> v4 `cumsum` + `ref` sort
                for v_cand, p_cand in ((s1, s2), (s2, s1)):
                    if v_cand.kind == "vec" and p_cand.is_pos and v_cand.domain is not None and v_cand.domain == C <= cfg.max_discrete_table:
                        vq, pq = sym_tr(v_cand), sym_tr(p_cand)
                        cdf = np.cumsum(vq, axis=-1) * float(lst.n)
                        sort_pred = np.argmax(pq[..., None] < cdf - 1e-6, axis=-1)
                        sort_pred = np.where(~(pq[..., None] < cdf - 1e-6).any(axis=-1), C - 1, sort_pred)
                        lg_b = delta_tr @ W_U.T
                        cdf_ind = (pq[..., None] < cdf[..., : C - 1] - 1e-6).astype(np.float64)
                        half = max(1, B_tr // 2)
                        Y_hat_s, _ = _fit_linear_proj(
                            cdf_ind[:half].reshape(-1, C - 1),
                            delta_tr[:half].reshape(-1, d),
                            cdf_ind[half:].reshape(-1, C - 1),
                        )
                        r2_sort = _r2_multi(delta_tr[half:].reshape(-1, d), Y_hat_s)
                        if float((lg_b.argmax(-1) == sort_pred).mean()) >= 0.93 or r2_sort >= 0.90:
                            clauses = [
                                [["<", p_cand.name, ["*", ["ref", "_cdf", k], "n"]], k]
                                for k in range(C - 1)
                            ]
                            clauses.append(["else", C - 1])
                            banks.append({
                                "kind": "int", "domain": C,
                                "expr": ["let", [["_cdf", ["cumsum", v_cand.name]]], ["cond", *clauses]],
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": "mlp cumsum sort",
                            })
                            derived = True
                            break

                # 2a(ii). `vec` + `int` index -> v4 `(ref vec_s idx_s)` (e.g. `hist`/`count_prev` lookup!)
                if not derived:
                    for v_cand, i_cand in ((s1, s2), (s2, s1)):
                        if (
                            v_cand.kind == "vec" and i_cand.kind == "int"
                            and v_cand.domain is not None and i_cand.domain is not None
                            and v_cand.domain == i_cand.domain
                        ):
                            vq = sym_tr(v_cand)
                            iq = np.clip(np.rint(sym_tr(i_cand)).astype(np.int64), 0, v_cand.domain - 1)
                            if vq.ndim == 3 and vq.shape[-1] == v_cand.domain:
                                ref_v = np.take_along_axis(vq, iq[..., None], axis=-1)[..., 0]
                                half = max(1, B_tr // 2)
                                Yh_rf, _ = _fit_linear_proj(
                                    ref_v[:half].reshape(-1, 1), delta_tr[:half].reshape(-1, d),
                                    ref_v[half:].reshape(-1, 1),
                                )
                                if _r2_multi(delta_tr[half:].reshape(-1, d), Yh_rf) >= 0.84:
                                    banks.append({
                                        "kind": "real", "domain": None, "expr": ["ref", v_cand.name, i_cand.name],
                                        "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                        "dof": bank_dof, "note": f"mlp vec ref ({v_cand.name}[{i_cand.name}])",
                                    })
                                    derived = True
                                    break

                # 2b. Fourier modular addition `(% (+ s1 s2) p)`
                if (
                    not derived and s1.kind == "int" and s2.kind == "int"
                    and s1.domain is not None and s1.domain == s2.domain
                    and s1.domain == C and 3 <= C <= cfg.max_discrete_table
                ):
                    p = C
                    sq1 = np.clip(np.rint(sym_tr(s1)).astype(np.int64), 0, p - 1)
                    sq2 = np.clip(np.rint(sym_tr(s2)).astype(np.int64), 0, p - 1)
                    ang_sum = (2.0 * math.pi / p) * ((sq1 + sq2) % p).reshape(-1)
                    ang_dif = (2.0 * math.pi / p) * ((sq1 - sq2) % p).reshape(-1)
                    B_sum = np.stack([np.cos(ang_sum), np.sin(ang_sum), np.cos(2 * ang_sum), np.sin(2 * ang_sum)], axis=1)
                    B_dif = np.stack([np.cos(ang_dif), np.sin(ang_dif), np.cos(2 * ang_dif), np.sin(2 * ang_dif)], axis=1)
                    half = max(1, B_tr // 2)
                    y_tr_f = pc1_tr[:half].reshape(-1, 1)
                    y_va_f = pc1_tr[half:].reshape(-1, 1)
                    n_h = y_tr_f.shape[0]
                    yh_sum, _ = _fit_linear_proj(B_sum[:n_h], y_tr_f, B_sum[n_h:])
                    yh_dif, _ = _fit_linear_proj(B_dif[:n_h], y_tr_f, B_dif[n_h:])
                    r2_sum = _r2(y_va_f, yh_sum)
                    r2_dif = _r2(y_va_f, yh_dif)
                    if r2_sum > 0.70 and r2_sum > r2_dif + 0.35:
                        lg_b = delta_tr @ W_U.T
                        if float((lg_b.argmax(-1) == ((sq1 + sq2) % p)).mean()) >= 0.95:
                            banks.append({
                                "kind": "int", "domain": p, "expr": ["%", ["+", s1.name, s2.name], p],
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": f"mlp Fourier Z_{p} sum (harm_R2={r2_sum:.2f})",
                            })
                            derived = True

                # 2c. 2D scalar response geometry
                if not derived and rank1_frac > 0.72 and s1.kind != "vec" and s2.kind != "vec":
                    s1_q = LedgerStream(s1.name, s1.kind, s1.expr, s1.delta, sym_tr(s1), s1.domain, is_pos=s1.is_pos)
                    s2_q = LedgerStream(s2.name, s2.kind, s2.expr, s2.delta, sym_tr(s2), s2.domain, is_pos=s2.is_pos)
                    res_2d = _analyze_2d_surface(s1_q, s2_q, pc1_tr)
                    if res_2d is not None:
                        ex2, _r2v, k2 = res_2d
                        banks.append({
                            "kind": k2, "domain": 2 if k2 == "bool" else None, "expr": ex2,
                            "read_streams": list(r_streams), "units": units, "delta": delta_b,
                            "dof": bank_dof, "note": "mlp 2D surface",
                        })
                        derived = True

            if not derived and is_final_layer and l >= 1:
                comp_mlp2 = decompile_composite.lift_composite_mlp_bank(
                    lst, delta_tr, W_U, ledger, vs, cfg.max_discrete_table,
                )
                if comp_mlp2 is not None:
                    ex_cm, k_cm, dom_cm, nt_cm = comp_mlp2
                    banks.append({
                        "kind": k_cm, "domain": dom_cm, "expr": ex_cm,
                        "read_streams": list(r_streams), "units": units, "delta": delta_b,
                        "dof": bank_dof, "is_composite": True, "note": nt_cm,
                    })
                    derived = True

            if not derived:
                htype: Any = "real" if eff_dim <= 1 else ["vec", max(1, eff_dim)]
                banks.append({
                    "kind": "hole",
                    "expr": _hole_expr(list(r_streams), htype),
                    "read_streams": list(r_streams), "units": units, "delta": delta_b,
                    "dof": bank_dof, "note": f"unfactored local bank ({', '.join(r_streams)})",
                })

    return banks, null_temp


# --- Stage 5: Dead-Stream Pruning & Native v4 Macro Folding --------------------------------------

def _fold_macros_expr(expr: Any) -> Any:
    """Recursively fold canonical core shrdlu v4 forms into readable standard v4 macros."""
    if not isinstance(expr, list) or not expr:
        return expr
    e = [_fold_macros_expr(a) for a in expr]
    h = e[0]

    # (step-index)
    if h == "-" and len(e) == 3 and e[1] in (["scan", 1, 1], ["prefix-sum", 1]) and e[2] == 1:
        return ["step-index"]
    # (prefix-any? pred)
    if (
        h == "<" and len(e) == 3 and e[1] == 0
        and isinstance(e[2], list) and len(e[2]) == 2 and e[2][0] == "prefix-count"
    ):
        return ["prefix-any?", e[2][1]]
    # (prefix-parity pred)
    if (
        h == "<" and len(e) == 3 and e[1] == 0
        and isinstance(e[2], list) and len(e[2]) == 4 and e[2][0] == "scan"
        and e[2][2] == 0 and e[2][3] == -1
        and isinstance(e[2][1], list) and len(e[2][1]) == 4 and e[2][1][0] == "if"
        and e[2][1][2] == -1 and e[2][1][3] == 1
    ):
        return ["prefix-parity", e[2][1][1]]
    # (prefix-count pred) / (prefix-sum x) / (since r)
    if h == "scan" and len(e) == 3:
        if e[1] == 1:
            if isinstance(e[2], list) and len(e[2]) == 4 and e[2][0] == "if" and e[2][2] == 1 and e[2][3] == 0:
                return ["prefix-count", e[2][1]]
            return ["prefix-sum", e[2]]
        if (
            e[1] == e[2] and isinstance(e[1], list) and len(e[1]) == 4
            and e[1][0] == "if" and e[1][2] == 0 and e[1][3] == 1
        ):
            return ["since", e[1][1]]
    # (dict-lookup k v q [def])
    if (
        h == "ref" and len(e) in (3, 4)
        and isinstance(e[1], list) and len(e[1]) == 4 and e[1][0] == "scan-dict" and e[1][1] == 1
    ):
        out_dl = ["dict-lookup", e[1][2], e[1][3], e[2]]
        if len(e) == 4:
            out_dl.append(e[3])
        return out_dl
    # (mode s)
    if h == "argmax" and len(e) == 2 and isinstance(e[1], list) and len(e[1]) == 2 and e[1][0] == "hist":
        return ["mode", e[1][1]]
    # (hist s)
    if (
        h == "mean" and len(e) == 2 and isinstance(e[1], list)
        and len(e[1]) == 3 and e[1][0] == "one-hot"
        and e[1][2] == ["domain", e[1][1]]
    ):
        return ["hist", e[1][1]]
    # (attend (j) ...) -> mean / frac / gather / argmax-of / lookup / lookup-last
    if h == "attend" and len(e) in (4, 5) and isinstance(e[1], list) and len(e[1]) == 1:
        jv = e[1][0]
        sc, val = e[2], e[3]
        has_def = len(e) == 5
        # (mean x) / (frac pred)
        if not has_def and sc == 0 and isinstance(val, list) and len(val) == 2 and val[0] == "real":
            inner = val[1]
            if isinstance(inner, list) and len(inner) == 3 and inner[0] == "at" and inner[1] == jv:
                v0 = inner[2]
                if isinstance(v0, list) and len(v0) == 4 and v0[0] == "if" and v0[2] == 1.0 and v0[3] == 0.0:
                    return ["frac", v0[1]]
                return ["mean", v0]
        if isinstance(val, list) and len(val) == 3 and val[0] == "at" and val[1] == jv:
            arr_e = val[2]
            # (argmax-of score val)
            if not has_def and isinstance(sc, list) and len(sc) == 3 and sc[0] == "at" and sc[1] == jv:
                return ["argmax-of", sc[2], arr_e]
            # (gather arr idx [def]) / (lookup k v q [def]) / (lookup-last k v q [def])
            if (
                isinstance(sc, list) and len(sc) == 4 and sc[0] == "if"
                and shrdlu._is_neg_inf(sc[3])
                and isinstance(sc[1], list) and len(sc[1]) == 3 and sc[1][0] == "="
            ):
                a1, a2 = sc[1][1], sc[1][2]
                # Identify query side vs key side `(at j ...)`
                q_side, k_inner = None, None
                if isinstance(a2, list) and len(a2) == 3 and a2[0] == "at" and a2[1] == jv:
                    q_side, k_inner = a1, a2[2]
                elif isinstance(a1, list) and len(a1) == 3 and a1[0] == "at" and a1[1] == jv:
                    q_side, k_inner = a2, a1[2]
                if q_side is not None and k_inner is not None:
                    is_pos_k = k_inner in ("pos", ["cur-pos"])
                    if sc[2] == 0:
                        if is_pos_k:
                            out_g = ["gather", arr_e, q_side]
                            if has_def:
                                out_g.append(e[4])
                            return out_g
                        out_lu = ["lookup", k_inner, arr_e, q_side]
                        if has_def:
                            out_lu.append(e[4])
                        return out_lu
                    if isinstance(sc[2], list) and len(sc[2]) == 3 and sc[2][0] == "at" and sc[2][1] == jv and sc[2][2] in ("pos", ["cur-pos"]):
                        out_ll = ["lookup-last", k_inner, arr_e, q_side]
                        if has_def:
                            out_ll.append(e[4])
                        return out_ll
    return e


def _prune_dead_bindings(bindings: list[tuple[str, Any]], final_expr: Any) -> list[Any]:
    """Walk backwards from `final_expr`, keeping only transitively referenced bindings."""
    needed: set[str] = set()
    _collect_refs(final_expr, needed)
    kept_rev: list[tuple[str, Any]] = []
    for name, expr in reversed(bindings):
        if name in needed:
            kept_rev.append((name, expr))
            _collect_refs(expr, needed)
    kept = list(reversed(kept_rev))
    body: list[Any] = [["define", name, expr] for name, expr in kept]
    body.append(final_expr)
    return body


# --- Final Readout Derivation (Block AttnRes Weighted, O(d^2) Gram Matrix) -----------------------

def _extract_final_readout(
    lst: asm.Listing,
    base_run: interp.Run,
    ledger: dict[str, LedgerStream],
    G_U: np.ndarray,
    vs: int,
    x: torch.Tensor,
    cfg: DecompileConfig,
) -> tuple[Any, str, str, bool]:
    """Derive `(final_expr, final_kind, readout_note, can_be_none)` on `[:vs]`, verified on `[vs:]`."""
    C = lst.out
    r_out = base_run.resid["output"].detach().cpu().numpy().astype(np.float64)
    rho = np.sqrt(np.mean(r_out**2, axis=-1, keepdims=True) + EPS)
    base_lg = base_run.logits.detach().cpu().numpy().astype(np.float64)
    base_lg_3 = base_lg[:, None, :] if base_lg.ndim == 2 else base_lg
    Tq = base_lg_3.shape[1]
    base_pred = base_lg_3.argmax(-1) if C > 1 else base_lg_3[..., 0]

    # Block AttnRes readout bank weights on `[:vs]`
    ro_rw = (
        _compute_br_router_weights(base_run, "output", lst.readout_router, b_slice=slice(0, vs))
        if (lst.routing_block_size > 0 and lst.readout_router is not None)
        else None
    )

    stream_energy: list[tuple[str, float]] = []
    for name, st in ledger.items():
        if name == "one":
            continue
        d_s = st.delta[:vs, -1:] if (Tq == 1 and st.delta.shape[1] > 1) else st.delta[:vs]
        if d_s.shape[1] != Tq:
            continue
        d_eff = d_s.astype(np.float64)
        if ro_rw is not None and 0 <= st.bank < ro_rw.shape[0]:
            w_b = ro_rw[st.bank]
            if float(w_b.mean()) < 0.01:
                continue  # Static overwrite router: skip dead early bank!
            if w_b.shape[1] > Tq and Tq == 1:
                w_b = w_b[:, -1:]
            d_eff = d_eff * w_b[..., None]
        nr_s = (d_eff / rho[:vs]).reshape(-1, lst.d)
        nr_sc = nr_s - nr_s.mean(axis=0, keepdims=True)
        en = float(np.mean(np.sum((nr_sc @ G_U) * nr_sc, axis=-1)))
        if en > 1e-10:
            stream_energy.append((name, en))
    stream_energy.sort(key=lambda kv: -kv[1])

    def sym_slice(st: LedgerStream, sl: slice) -> np.ndarray:
        sv = st.sym[sl]
        return sv[:, -1:] if (Tq == 1 and sv.shape[1] > 1) else sv

    def none_slice(st: LedgerStream, sl: slice) -> np.ndarray | None:
        if st.is_none is None:
            return None
        nv = st.is_none[sl]
        return nv[:, -1:] if (Tq == 1 and nv.shape[1] > 1) else nv

    tr_sl, va_sl = slice(0, vs), slice(vs, None)

    # Check ALL non-hole streams sorted by readout energy (plus any remaining non-hole ledger streams, e.g. L0 `since` refined in L1!)
    cand_names = [n for n, _ in stream_energy if not ledger[n].is_hole]
    seen_cn = set(cand_names)
    for n_l, st_l in ledger.items():
        if n_l != "one" and not st_l.is_hole and n_l not in seen_cn:
            cand_names.append(n_l)

    for name in cand_names:
        st = ledger[name]
        if st.is_hole:
            continue
        sq_tr, sq_va = sym_slice(st, tr_sl), sym_slice(st, va_sl)
        nq_tr, nq_va = none_slice(st, tr_sl), none_slice(st, va_sl)
        has_none = bool((nq_tr is not None and nq_tr.any()) or (nq_va is not None and nq_va.any()))

        if C == 1:
            if sq_tr.ndim == 2:
                c_tr = _corr(sq_tr, base_pred[tr_sl])
                if c_tr * c_tr >= 0.94:
                    sx = sq_tr.reshape(-1)
                    sy = base_pred[tr_sl].reshape(-1)
                    xm, ym = float(sx.mean()), float(sy.mean())
                    denom = float(np.sum((sx - xm) ** 2))
                    a_fit = float(np.sum((sx - xm) * (sy - ym)) / denom) if denom > 1e-12 else (1.0 if c_tr >= 0 else -1.0)
                    b_fit = ym - a_fit * xm
                    a_cl = float(_round_clean(a_fit))
                    b_cl = float(_round_clean(b_fit))
                    if abs(a_cl - 1.0) <= 0.05 and abs(b_cl) <= 0.05:
                        ex: Any = name
                        pred_v = sq_va
                    elif abs(a_cl + 1.0) <= 0.05 and abs(b_cl) <= 0.05:
                        ex = ["-", name]
                        pred_v = -sq_va
                    elif abs(b_cl) <= 0.05:
                        ex = ["*", a_cl, name]
                        pred_v = a_cl * sq_va
                    else:
                        ex = ["+", ["*", a_cl, name], b_cl]
                        pred_v = a_cl * sq_va + b_cl
                    r2_v = _r2(base_pred[va_sl], pred_v)
                    if r2_v >= 0.94:
                        return (ex, "real", f"scalar regression readout ({shrdlu.format_expr(ex)}, R2={r2_v:.3f})", False)
            continue

        if st.kind == "int" and sq_va.ndim == 2:
            pred_s = np.rint(sq_va).astype(np.int64)
            if nq_va is not None:
                pred_s = np.where(nq_va, C - 1, pred_s)
            agree = float((pred_s == base_pred[va_sl]).mean())
            if agree >= cfg.min_causal_agree:
                return (name, "int", f"direct discrete readout ({name}, agree={agree:.3f})", has_none or _expr_may_be_none(st.expr))
            if st.domain is not None and st.domain > C:
                pred_tr_s = np.rint(sq_tr).astype(np.int64)
                nq_tr = none_slice(st, tr_sl)
                valid_o = np.ones_like(pred_tr_s, dtype=bool) if nq_tr is None else (~nq_tr)
                if valid_o.any():
                    off = int(round(float(np.median(pred_tr_s[valid_o] - base_pred[tr_sl][valid_o]))))
                    if off > 0:
                        pred_off = np.clip(pred_s - off, 0, C - 1)
                        if nq_va is not None:
                            pred_off = np.where(nq_va, C - 1, pred_off)
                        agree_off = float((pred_off == base_pred[va_sl]).mean())
                        if agree_off >= cfg.min_causal_agree:
                            return (["-", name, off], "int", f"offset discrete readout (- {name} {off}, agree={agree_off:.3f})", has_none)
            if isinstance(st.expr, list) and len(st.expr) == 4 and st.expr[0] == "if" and st.expr[3] == 0:
                inner_ex = st.expr[2]
                b_list = [(k, v.expr) for k, v in ledger.items() if k not in ("in", "x", "pos", "one") and not v.is_hole]
                sv_in = _eval_expr_on_env(lst, inner_ex, x[va_sl], b_list)
                if sv_in is not None:
                    in_p = np.rint(sv_in.data.cpu().numpy()).astype(np.int64)
                    in_has_n = False
                    if sv_in.is_none is not None:
                        in_n_np = sv_in.is_none.cpu().numpy()
                        in_has_n = bool(in_n_np.any())
                        in_p = np.where(in_n_np, C - 1, in_p)
                    if Tq == 1 and in_p.shape[1] > 1:
                        in_p = in_p[:, -1:]
                    ag_in = float((in_p == base_pred[va_sl]).mean())
                    if ag_in >= cfg.min_causal_agree:
                        return (inner_ex, "int", f"residual-summed inner readout ({name}, agree={ag_in:.3f})", in_has_n or _expr_may_be_none(inner_ex))

        if st.kind == "bool" and C == 2:
            b_val = (sq_va > 0.5).astype(np.int64)
            ag_p = float((b_val == base_pred[va_sl]).mean())
            ag_n = float(((1 - b_val) == base_pred[va_sl]).mean())
            if ag_p >= cfg.min_causal_agree:
                return (name, "bool", f"bool readout ({name}, agree={ag_p:.3f})", False)
            if ag_n >= cfg.min_causal_agree:
                return (["not", name], "bool", f"inverted bool readout ((not {name}), agree={ag_n:.3f})", False)

        if st.kind == "vec" and sq_va.ndim == 3 and sq_va.shape[-1] == C:
            sq_at_b = np.take_along_axis(sq_va, base_pred[va_sl][..., None], axis=-1)[..., 0]
            non_const = (sq_va.max(-1) - sq_va.min(-1)) > 1e-6
            ag_max = float(((sq_va.argmax(-1) == base_pred[va_sl]) | (non_const & ((sq_va.max(-1) - sq_at_b) < 1e-6))).mean())
            ag_min = float(((sq_va.argmin(-1) == base_pred[va_sl]) | (non_const & ((sq_at_b - sq_va.min(-1)) < 1e-6))).mean())
            if ag_max >= cfg.min_causal_agree:
                return (["argmax", name], "int", f"argmax readout ({name}, agree={ag_max:.3f})", False)
            if ag_min >= cfg.min_causal_agree:
                return (["argmin", name], "int", f"argmin readout ({name}, agree={ag_min:.3f})", False)

        if st.kind in ("real", "int") and sq_tr.ndim == 2 and 3 <= C <= cfg.max_discrete_table:
            bin_res = _derive_1d_bin_readout(sq_tr, base_lg_3[tr_sl], name, C)
            if bin_res is not None:
                b_ex = bin_res[0]
                s_va_eff = -sq_va if (isinstance(b_ex[1], list) and b_ex[1][0] == "-") else sq_va
                cuts_v = b_ex[2][1:]  # skip `"vec"` head
                ag_va = float((np.digitize(s_va_eff, cuts_v) == base_pred[va_sl]).mean())
                if ag_va >= cfg.min_causal_agree:
                    return (b_ex, "int", f"1D bin readout ({name}, agree={ag_va:.3f})", False)
            bin_sc = _derive_1d_bin_readout(sq_tr * float(lst.n), base_lg_3[tr_sl], ["*", name, "n"], C)
            if bin_sc is not None:
                b_ex = bin_sc[0]
                cuts_v = b_ex[2][1:]
                ag_va = float((np.digitize(sq_va * float(lst.n), cuts_v) == base_pred[va_sl]).mean())
                if ag_va >= cfg.min_causal_agree:
                    return (b_ex, "int", f"scaled 1D bin readout (* {name} n, agree={ag_va:.3f})", False)

    # Multi-stream final readout: select strictly on `tr_sl`, THEN verify on held-out `va_sl` (zero val leakage!)
    top_live = [n for n, _ in stream_energy[:5] if not ledger[n].is_hole]
    T_seq = int(x.shape[1])
    can_cur_pos_ro = (lst.arch != "btga") or lst.pos_embed
    if len(top_live) >= 2:
        # 2a. `(ref vec_s idx_s)` -> scalar or scaled integer count (e.g. `hist`, `count_prev`!)
        for i_a in range(len(top_live)):
            for i_b in range(len(top_live)):
                if i_a == i_b:
                    continue
                sa, sb = ledger[top_live[i_a]], ledger[top_live[i_b]]
                if sa.kind == "vec" and sb.kind == "int" and sa.domain is not None and sb.domain == sa.domain:
                    vq_tr, vq_va = sym_slice(sa, tr_sl), sym_slice(sa, va_sl)
                    iq_tr = np.clip(np.rint(sym_slice(sb, tr_sl)).astype(np.int64), 0, sa.domain - 1)
                    iq_va = np.clip(np.rint(sym_slice(sb, va_sl)).astype(np.int64), 0, sa.domain - 1)
                    if vq_va.ndim == 3 and vq_va.shape[-1] == sa.domain:
                        rv_tr = np.take_along_axis(vq_tr, iq_tr[..., None], axis=-1)[..., 0]
                        rv_va = np.take_along_axis(vq_va, iq_va[..., None], axis=-1)[..., 0]
                        if C > 1:
                            # Unclipped exact match: select on `tr_sl`, verify on `va_sl`!
                            p_raw_tr = np.rint(rv_tr).astype(np.int64)
                            p_raw_va = np.rint(rv_va).astype(np.int64)
                            if (
                                float((p_raw_tr == base_pred[tr_sl]).mean()) >= cfg.min_causal_agree
                                and float((p_raw_va == base_pred[va_sl]).mean()) >= cfg.min_causal_agree
                            ):
                                return (["int", ["ref", sa.name, sb.name]], "int", f"readout vec ref ({sa.name}[{sb.name}])", False)
                            if (not lst.causal) or Tq == 1 or can_cur_pos_ro:
                                clen = (np.arange(1, T_seq + 1, dtype=np.float64)[None, :] if (lst.causal and Tq > 1) else np.full((1, Tq), float(T_seq)))
                                p_sc_tr = np.rint(rv_tr * clen).astype(np.int64)
                                p_sc_va = np.rint(rv_va * clen).astype(np.int64)
                                if (
                                    float((p_sc_tr == base_pred[tr_sl]).mean()) >= cfg.min_causal_agree
                                    and float((p_sc_va == base_pred[va_sl]).mean()) >= cfg.min_causal_agree
                                ):
                                    len_e: Any = ["cur-len"] if (lst.causal and Tq > 1) else "n"
                                    return (["int", ["*", ["ref", sa.name, sb.name], len_e]], "int", f"readout scaled vec ref ({sa.name}[{sb.name}])", False)
                            b_rv = _derive_1d_bin_readout(rv_tr, base_lg_3[tr_sl], ["ref", sa.name, sb.name], C)
                            if b_rv is not None:
                                cuts_rv = b_rv[0][2][1:]
                                s_eff_rv = -rv_va if (isinstance(b_rv[0][1], list) and b_rv[0][1][0] == "-") else rv_va
                                if float((np.digitize(s_eff_rv, cuts_rv) == base_pred[va_sl]).mean()) >= cfg.min_causal_agree:
                                    return (b_rv[0], "int", f"readout binned vec ref ({sa.name}[{sb.name}])", False)
        # 2b. Pairwise integer / real / bool combinations (strictly selected on `tr_sl`, verified on `va_sl`!)
        for i_a in range(min(4, len(top_live))):
            for i_b in range(i_a + 1, min(4, len(top_live))):
                sa, sb = ledger[top_live[i_a]], ledger[top_live[i_b]]
                if sa.kind in ("vec", "dict") or sb.kind in ("vec", "dict"):
                    continue
                qa_tr, qb_tr = sym_slice(sa, tr_sl), sym_slice(sb, tr_sl)
                qa_va, qb_va = sym_slice(sa, va_sl), sym_slice(sb, va_sl)
                if qa_va.ndim != 2 or qb_va.ndim != 2:
                    continue
                if C == 1:
                    for ex2, arr_tr, arr_va in (
                        (["+", sa.name, sb.name], qa_tr + qb_tr, qa_va + qb_va),
                        (["-", sa.name, sb.name], qa_tr - qb_tr, qa_va - qb_va),
                        (["-", sb.name, sa.name], qb_tr - qa_tr, qb_va - qa_va),
                        (["max", sa.name, sb.name], np.maximum(qa_tr, qb_tr), np.maximum(qa_va, qb_va)),
                        (["min", sa.name, sb.name], np.minimum(qa_tr, qb_tr), np.minimum(qa_va, qb_va)),
                    ):
                        if _r2(base_pred[tr_sl], arr_tr) >= 0.94 and _r2(base_pred[va_sl], arr_va) >= 0.94:
                            return (ex2, "real", f"readout 2-stream ({shrdlu.format_expr(ex2)})", False)
                elif C >= 3 and sa.kind == "int" and sb.kind == "int":
                    ia_tr, ib_tr = np.rint(qa_tr).astype(np.int64), np.rint(qb_tr).astype(np.int64)
                    ia_va, ib_va = np.rint(qa_va).astype(np.int64), np.rint(qb_va).astype(np.int64)
                    for ex2, pr_tr, pr_va in (
                        (["%", ["+", sa.name, sb.name], C], (ia_tr + ib_tr) % C, (ia_va + ib_va) % C),
                        (["%", ["-", sa.name, sb.name], C], (ia_tr - ib_tr) % C, (ia_va - ib_va) % C),
                        (["%", ["-", sb.name, sa.name], C], (ib_tr - ia_tr) % C, (ib_va - ia_va) % C),
                        (["+", sa.name, sb.name], ia_tr + ib_tr, ia_va + ib_va),
                        (["max", sa.name, sb.name], np.maximum(ia_tr, ib_tr), np.maximum(ia_va, ib_va)),
                        (["min", sa.name, sb.name], np.minimum(ia_tr, ib_tr), np.minimum(ia_va, ib_va)),
                    ):
                        if (
                            float((pr_tr == base_pred[tr_sl]).mean()) >= cfg.min_causal_agree
                            and float((pr_va == base_pred[va_sl]).mean()) >= cfg.min_causal_agree
                        ):
                            return (ex2, "int", f"readout 2-stream ({shrdlu.format_expr(ex2)})", False)
                elif C == 2 and sa.kind == "bool" and sb.kind == "bool":
                    ba_t, bb_t = qa_tr > 0.5, qb_tr > 0.5
                    ba_v, bb_v = qa_va > 0.5, qb_va > 0.5
                    for ex2, pr_tr, pr_va in (
                        (["and", sa.name, sb.name], (ba_t & bb_t).astype(np.int64), (ba_v & bb_v).astype(np.int64)),
                        (["or", sa.name, sb.name], (ba_t | bb_t).astype(np.int64), (ba_v | bb_v).astype(np.int64)),
                        (["<>", sa.name, sb.name], (ba_t ^ bb_t).astype(np.int64), (ba_v ^ bb_v).astype(np.int64)),
                        (["=", sa.name, sb.name], (ba_t == bb_t).astype(np.int64), (ba_v == bb_v).astype(np.int64)),
                    ):
                        if (
                            float((pr_tr == base_pred[tr_sl]).mean()) >= cfg.min_causal_agree
                            and float((pr_va == base_pred[va_sl]).mean()) >= cfg.min_causal_agree
                        ):
                            return (ex2, "bool", f"readout 2-bool ({shrdlu.format_expr(ex2)})", False)

    # Disjoint gated-frac streams -> v4 `(count-of v)` readout (guarded on `can_cur_pos_ro` & `arch != "bgdn"`, selected on `tr_sl`!)
    if C > 1 and lst.arch != "bgdn" and can_cur_pos_ro:
        frac_by_var: dict[str, list[LedgerStream]] = {}
        for nm_f, _ in stream_energy[:12]:
            st_f = ledger[nm_f]
            if st_f.is_hole:
                continue
            ex_f = st_f.expr
            if (
                isinstance(ex_f, list) and len(ex_f) == 4 and ex_f[0] == "if"
                and isinstance(ex_f[2], list) and len(ex_f[2]) == 2 and ex_f[2][0] == "frac"
                and isinstance(ex_f[1], list) and len(ex_f[1]) == 3 and ex_f[1][0] in ("=", "<>")
                and isinstance(ex_f[1][1], str) and ex_f[1][1] in ledger
            ):
                frac_by_var.setdefault(ex_f[1][1], []).append(st_f)
        b_list_ro = [(k, v.expr) for k, v in ledger.items() if k not in ("in", "x", "pos", "one") and not v.is_hole]
        for v_nm, st_list in frac_by_var.items():
            if len(st_list) >= 2 and ledger[v_nm].kind == "int":
                sv_co_tr = _eval_expr_on_env(lst, ["count-of", v_nm], x[tr_sl], b_list_ro)
                sv_co_va = _eval_expr_on_env(lst, ["count-of", v_nm], x[va_sl], b_list_ro)
                if sv_co_tr is not None and sv_co_va is not None:
                    co_tr = np.rint(sv_co_tr.data.cpu().numpy()).astype(np.int64)
                    co_va = np.rint(sv_co_va.data.cpu().numpy()).astype(np.int64)
                    if Tq == 1 and co_tr.shape[1] > 1:
                        co_tr, co_va = co_tr[:, -1:], co_va[:, -1:]
                    if (
                        float((co_tr == base_pred[tr_sl]).mean()) >= cfg.min_causal_agree
                        and float((co_va == base_pred[va_sl]).mean()) >= cfg.min_causal_agree
                    ):
                        return (["count-of", v_nm], "int", f"readout summed disjoint count-of ({v_nm})", False)

    # 0-MLP `cumsum` sort at readout
    vec_names = [n for n, _ in stream_energy[:6] if not ledger[n].is_hole and ledger[n].kind == "vec"]
    pos_cand = next((st for st in ledger.values() if st.is_pos and not st.is_hole), None)
    if vec_names and pos_cand is not None and C <= cfg.max_discrete_table:
        vn = vec_names[0]
        vs_s = ledger[vn]
        if vs_s.domain == C:
            vq, pq = sym_slice(vs_s, va_sl), sym_slice(pos_cand, va_sl)
            cdf = np.cumsum(vq, axis=-1) * float(lst.n)
            sp = np.argmax(pq[..., None] < cdf - 1e-6, axis=-1)
            sp = np.where(~(pq[..., None] < cdf - 1e-6).any(axis=-1), C - 1, sp)
            if float((sp == base_pred[va_sl]).mean()) >= cfg.min_causal_agree:
                clauses = [[["<", pos_cand.name, ["*", ["ref", "_cdf", k], "n"]], k] for k in range(C - 1)]
                clauses.append(["else", C - 1])
                return (["let", [["_cdf", ["cumsum", vn]]], ["cond", *clauses]], "int", "readout cumsum sort", False)

    top_in = [n for n, _ in stream_energy[:3]]
    htype: Any = "real" if C == 1 else ["vec", "out"]
    return (_hole_expr(top_in, htype), "hole", "unfactored readout", False)


# --- Dynamic Block AttnRes Router Lifter (Ledger Side) -------------------------------------------

def _try_lift_ledger_router(
    lst: asm.Listing,
    base_run: interp.Run,
    site: str,
    l: int | None,
    router: tuple[np.ndarray, np.ndarray] | None,
    ledger: dict[str, LedgerStream],
    vs: int,
    router_info: dict[str, Any] | None,
) -> tuple[Any, str, int | None, np.ndarray, str] | None:
    """Inspect a Block AttnRes router for dynamic bank switching (`Var(w_b(x)) > 0.02`).

    Returns `(expr, kind, domain, blended_delta, note)` when a clean `(if cond bank_a bank_b)`
    or `(if~ gate bank_a bank_b)` switch is found, else None.
    """
    if router is None:
        return None
    rw_all = _compute_br_router_weights(base_run, site, router)
    if rw_all is None or rw_all.shape[0] < 2:
        return None
    rw_tr = rw_all[:, :vs, :]  # [N_src, vs, Tq]
    var_by_bank = np.var(rw_tr, axis=(1, 2))
    max_var = float(var_by_bank.max())
    if max_var <= 0.02:
        return None

    # Find top 2 competing banks by variance
    order_b = np.argsort(-var_by_bank)
    b_hi, b_lo = int(order_b[0]), int(order_b[1])
    w_hi_tr = rw_tr[b_hi]

    # Find representative non-hole streams from bank `b_hi` and bank `b_lo`
    def _best_bank_stream(b_idx: int) -> LedgerStream | None:
        cands = [st for st in ledger.values() if not st.is_hole and st.name != "one" and st.bank == b_idx]
        if not cands:
            return None
        return max(cands, key=lambda st: float(np.var(st.delta[:vs])))

    st_a = _best_bank_stream(b_hi)
    st_b = _best_bank_stream(b_lo)
    if st_a is None or st_b is None or st_a.kind != st_b.kind or st_a.kind == "dict":
        return None

    # Attribute `w_hi_tr` against existing scalar ledger streams
    best_cond: tuple[Any, float, str] | None = None
    for sn, st in ledger.items():
        if st.is_hole or sn == "one" or st.kind in ("vec", "dict"):
            continue
        s_tr = st.sym[:vs, -1:] if (w_hi_tr.shape[1] == 1 and st.sym.shape[1] > 1) else st.sym[:vs]
        if s_tr.shape != w_hi_tr.shape:
            continue
        c1d = _analyze_1d_curve(s_tr, w_hi_tr, sn, st.kind, st.domain)
        if c1d is not None and c1d[1] >= 0.85:
            if best_cond is None or c1d[1] > best_cond[1]:
                best_cond = c1d

    if best_cond is None:
        return None
    cond_ex, r2_rt, cond_k = best_cond
    is_sharp = float(np.mean((w_hi_tr > 0.85) | (w_hi_tr < 0.15))) >= 0.80
    # Compute router's weighted output delta
    Tq = rw_all.shape[2]
    da = st_a.delta[:, -1:] if (Tq == 1 and st_a.delta.shape[1] > 1) else st_a.delta
    db = st_b.delta[:, -1:] if (Tq == 1 and st_b.delta.shape[1] > 1) else st_b.delta
    blend_delta = rw_all[b_hi][..., None] * da + rw_all[b_lo][..., None] * db

    if is_sharp and cond_k == "bool":
        ex_rt: Any = ["if", cond_ex, st_a.name, st_b.name]
        return (ex_rt, st_a.kind, st_a.domain, blend_delta, f"dynamic router sharp switch ({site}, bank {b_hi}/{b_lo}, r2={r2_rt:.2f})")
    if st_a.kind in ("real", "vec") and cond_k == "real":
        ex_rt = ["if~", cond_ex, st_a.name, st_b.name]
        return (ex_rt, st_a.kind, st_a.domain, blend_delta, f"dynamic router soft blend ({site}, bank {b_hi}/{b_lo}, r2={r2_rt:.2f})")
    return None


# --- Unified Stage 2A: Typed Stream Ledger Pass (v4 Native) --------------------------------------

def _lift_ledger_pass(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    cfg: DecompileConfig,
    dt: torch.dtype,
    ug_edges: list[dict[str, Any]],
    rs_lenses: lens.RSLenses | None,
    t_start: float,
    simp_stats: dict[str, Any] | None,
    router_importance: dict[str, dict[str, Any]] | None = None,
) -> tuple[DecompileResult, dict[str, LedgerStream]]:
    """RelP-guided Typed Stream Ledger + subspace-targeted causal patching pass (v4 Native)."""
    rng = np.random.default_rng(cfg.seed)

    base_run = asm.interpret(lst, x, dtype=dt)
    patcher = _SubspacePatcher(lst, x, base_run, dtype=dt)
    B, T = x.shape
    vs = patcher.val_start
    x_tr = x[:vs]
    d = lst.d
    L = lst.n_layers
    use_br = lst.routing_block_size > 0
    K_br = lst.routing_block_size

    in_edges_by_target: dict[str, list[dict[str, Any]]] = {}
    for e in ug_edges:
        in_edges_by_target.setdefault(str(e["target"]), []).append(e)
    unit_to_ledger: dict[str, str] = {"token": "in", "x": "x", "pos": "pos"}

    W_U = lst.reads.astype(np.float64)
    G_U = W_U.T @ W_U
    wu_rms_col = math.sqrt(max(0.0, float(np.trace(G_U)) / max(1, d)))

    # --- Stage 1: Initialize Typed Stream Ledger (v4 types!) ---
    ledger: dict[str, LedgerStream] = {}
    bindings: list[tuple[str, Any]] = []
    provenance: list[dict[str, Any]] = []

    if lst.vocab is not None:
        w_tok = base_run.writes["token"].detach().cpu().numpy().astype(np.float32)
        ledger["in"] = LedgerStream(
            name="in", kind="int", expr="in", delta=w_tok,
            sym=x.detach().cpu().numpy().astype(np.float64), domain=lst.vocab, bank=0,
        )
    else:
        w_x = base_run.writes["x"].detach().cpu().numpy().astype(np.float32)
        ledger["x"] = LedgerStream(
            name="x", kind="real", expr="x", delta=w_x,
            sym=x.detach().cpu().numpy().astype(np.float64), bank=0,
        )

    if lst.pos_embed and lst.arch == "btga" and "pos" in base_run.writes:
        w_pos = base_run.writes["pos"].detach().cpu().numpy().astype(np.float32)
        pos_sym = np.broadcast_to(np.arange(T, dtype=np.float64)[None, :], (B, T)).copy()
        ledger["pos"] = LedgerStream(
            name="pos", kind="int", expr="pos", delta=w_pos, sym=pos_sym,
            domain=T, is_pos=True, is_pos_clock=True, bank=0,
        )

    w_one = (
        base_run.writes["bias"].detach().cpu().numpy().astype(np.float32)
        if "bias" in base_run.writes
        else np.zeros((B, T, d), dtype=np.float32)
    )
    ledger["one"] = LedgerStream(
        name="one", kind="real", expr=1, delta=w_one, sym=np.ones((B, T), dtype=np.float64), bank=0,
    )

    stream_counter = 0
    counted_units: set[str] = set()
    hole_units_set: set[str] = set()
    counted_head_dof: set[tuple[int, int]] = set()
    total_bank_dof = 0
    scale_temp_items: list[dict[str, Any]] = []
    verified_composites: list[tuple[str, int, str, list[str]]] = []
    superseded_streams: set[str] = set()

    def next_name(prefix: str = "s") -> str:
        nonlocal stream_counter
        nm = f"{prefix}{stream_counter}"
        stream_counter += 1
        return nm

    def current_bindings() -> list[tuple[str, Any]]:
        return [(nm, ex) for nm, ex in bindings if not ledger[nm].is_hole]

    def build_nr_map_tr(
        r_tensor: torch.Tensor,
        *,
        site_name: str | None = None,
        router: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Build centered `Δ_s / ρ` strictly on `[:vs]`, weighted by actual Block AttnRes bank weights."""
        r_np = r_tensor[:vs].detach().cpu().numpy().astype(np.float64)
        rho = np.sqrt(np.mean(r_np**2, axis=-1, keepdims=True) + EPS)
        nr_tot = r_np / rho
        Tq = r_np.shape[1]

        rw_tr = (
            _compute_br_router_weights(base_run, site_name, router, b_slice=slice(0, vs))
            if (use_br and site_name is not None and router is not None)
            else None
        )
        # Detect static overwrite router (early banks w < 0.01, latest bank w > 0.99)
        dead_banks: set[int] = set()
        if rw_tr is not None and rw_tr.shape[0] >= 2:
            mw = rw_tr.mean(axis=(1, 2))
            if float(mw[-1]) > 0.99:
                for b_i in range(len(mw) - 1):
                    if float(mw[b_i]) < 0.01:
                        dead_banks.add(b_i)

        nr_map: dict[str, np.ndarray] = {}
        # Lever 3b: Consolidate exact same-expression aliases within the same Block AttnRes bank
        # so downstream read attribution doesn't split variance 50/50 across identical streams!
        alias_canon: dict[tuple[int, str], str] = {}
        for nm, st in ledger.items():
            if st.bank in dead_banks or nm in superseded_streams:
                continue
            ds = st.delta[:vs, -1:] if (Tq == 1 and st.delta.shape[1] > 1) else st.delta[:vs]
            if ds.shape[1] == Tq:
                ds64 = ds.astype(np.float64)
                if rw_tr is not None and 0 <= st.bank < rw_tr.shape[0]:
                    wb = rw_tr[st.bank]
                    if wb.shape[1] > Tq and Tq == 1:
                        wb = wb[:, -1:]
                    ds64 = ds64 * wb[..., None]
                ds_c = ds64 - ds64.mean(axis=(0, 1), keepdims=True)
                nr_s = ds_c / rho
                if not st.is_hole and nm != "one":
                    akey = (st.bank, shrdlu.format_expr(st.expr))
                    if akey in alias_canon and alias_canon[akey] in nr_map:
                        nr_map[alias_canon[akey]] = nr_map[alias_canon[akey]] + nr_s
                        continue
                    alias_canon[akey] = nm
                nr_map[nm] = nr_s
        return nr_map, nr_tot

    def record_accounting(units: list[str], is_hole: bool, bank_dof: int, head_keys: list[tuple[int, int]] | None = None, head_dof: int = 0) -> None:
        nonlocal total_bank_dof
        for u in units:
            counted_units.add(u)
            if is_hole:
                hole_units_set.add(u)
            else:
                hole_units_set.discard(u)
        own_dof = bank_dof - head_dof
        total_bank_dof += max(0, own_dof)
        if head_keys:
            unseen = [hk for hk in head_keys if hk not in counted_head_dof]
            if unseen:
                total_bank_dof += head_dof * len(unseen) // max(1, len(head_keys))
                counted_head_dof.update(unseen)
        elif head_dof:
            total_bank_dof += head_dof

    def promote_or_hole(
        *,
        l: int,
        sublayer: str,
        expr: Any,
        kind: str,
        domain: int | None,
        delta_bank: np.ndarray,
        units: list[str],
        bank_dof: int,
        note: str,
        is_already_hole: bool = False,
        force_name: str | None = None,
        is_pos: bool = False,
        is_pos_clock: bool | None = None,
        head_keys: list[tuple[int, int]] | None = None,
        head_dof: int = 0,
        bgdn_prenorm: dict[str, Any] | None = None,
        is_composite: bool = False,
        unit_write_vecs: dict[str, np.ndarray] | None = None,
    ) -> LedgerStream:
        k_norm = _normalize_kind(kind) if kind not in ("hole", "dead", "cleanup") else kind
        l_bank = (1 + (l // K_br)) if (use_br and l >= 0) else 0
        is_pos_clock = bool(is_pos) if is_pos_clock is None else bool(is_pos_clock)
        flat_tr = delta_bank[:vs].reshape(-1, d).astype(np.float64)
        svs = np.linalg.svd(flat_tr - flat_tr.mean(0), compute_uv=False)
        sub_dim = int(np.sum(svs > 0.05 * max(float(svs[0]), 1e-12)))
        nm = force_name or next_name()

        if k_norm == "dead":
            provenance.append({
                "name": nm, "kind": "dead", "units": units, "bank_dof": bank_dof,
                "expr_dof": 0, "dof_ratio": 0.0, "is_hole": False,
                "layer": l, "sublayer": sublayer, "notes": note,
            })
            return LedgerStream(
                name=nm, kind="real", expr=0, delta=delta_bank.astype(np.float32),
                sym=np.zeros(delta_bank.shape[:2], dtype=np.float64),
                units=units, bank_dof=bank_dof, is_hole=False, layer=l, sublayer=sublayer,
                bank=l_bank, notes=note,
            )

        if is_already_hole or k_norm == "hole":
            record_accounting(units, True, bank_dof, head_keys, head_dof)
            st = LedgerStream(
                name=nm, kind="real", expr=expr, delta=delta_bank.astype(np.float32),
                sym=np.zeros(delta_bank.shape[:2], dtype=np.float64),
                units=units, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(expr),
                subspace_dim=sub_dim, is_hole=True, layer=l, sublayer=sublayer,
                bank=l_bank, notes=note,
            )
            ledger[nm] = st
            bindings.append((nm, expr))
            for u_nm in units:
                unit_to_ledger[str(u_nm).rstrip("+-")] = nm
            provenance.append({
                "name": nm, "kind": "hole", "units": units, "bank_dof": bank_dof,
                "expr_dof": st.expr_dof, "dof_ratio": 1.0, "is_hole": True,
                "layer": l, "sublayer": sublayer, "notes": note,
            })
            return st

        sv = _eval_expr_on_env(lst, expr, x, current_bindings())
        e_dof = shrdlu.expr_dof(_fold_macros_expr(expr) if cfg.fold_macros else expr)
        dof_ok = (not cfg.strict_dof) or (e_dof < max(bank_dof, 1))

        def _check_gate(pr: dict[str, Any], *, allow_composite_scalar: bool = False) -> bool:
            if lst.out == 1:
                if allow_composite_scalar and pr["ctrl_kl"] >= 5.0 * pr["causal_kl"] + 0.25:
                    c_ok = pr["causal_r2"] is not None and pr["causal_kl"] <= cfg.max_causal_kl
                else:
                    c_ok = (
                        pr["causal_r2"] is not None
                        and pr["causal_r2"] >= cfg.min_causal_agree
                        and pr["causal_kl"] <= cfg.max_causal_kl
                    )
            else:
                is_cont_hard_attend = (
                    lst.vocab is None
                    and isinstance(expr, list)
                    and len(expr) >= 2
                    and expr[0] in ("attend", "argmax-of")
                )
                very_strong_causal = (
                    pr["subspace_r2"] >= 0.90
                    and pr["causal_kl"] <= cfg.max_causal_kl
                    and pr["ctrl_kl"] >= 20.0 * pr["causal_kl"] + 0.5
                )
                strong_causal = (
                    (pr["subspace_r2"] >= 0.70 and pr["ctrl_kl"] >= 10.0 * pr["causal_kl"] + 0.25)
                    or (pr["subspace_r2"] >= 0.55 and pr["ctrl_kl"] >= 20.0 * pr["causal_kl"] + 1.0)
                ) and pr["causal_kl"] <= cfg.max_causal_kl
                high_r2_sharp = (
                    (pr["subspace_r2"] >= 0.92 and pr["causal_kl"] <= min(cfg.max_causal_kl, 0.08) and pr["ctrl_kl"] >= 5.0 * pr["causal_kl"] + 0.1)
                    or strong_causal
                )
                if very_strong_causal:
                    tail_lim = max(cfg.max_causal_tail_kl, 0.65 * pr["ctrl_tail_kl"])
                elif is_cont_hard_attend and pr["causal_kl"] <= min(cfg.max_causal_kl, 0.06) and pr["subspace_r2"] >= 0.92:
                    tail_lim = max(cfg.max_causal_tail_kl, 0.6 * pr["ctrl_tail_kl"])
                elif high_r2_sharp:
                    tail_lim = max(cfg.max_causal_tail_kl, 0.5 * pr["ctrl_tail_kl"])
                else:
                    tail_lim = cfg.max_causal_tail_kl
                c_ok = pr["causal_kl"] <= cfg.max_causal_kl and pr["causal_tail_kl"] <= tail_lim
            ctrl_margin = min(0.005, 0.25 * float(pr["mean_kl"]))
            beats_ctrl = pr["ctrl_kl"] > pr["causal_kl"] * 1.5 + ctrl_margin
            r2_ok = pr["subspace_r2"] >= cfg.min_subspace_r2
            return c_ok and beats_ctrl and r2_ok

        passed = False
        patch_res: dict[str, Any] = {
            "subspace_r2": 0.0, "causal_kl": 99.0, "causal_tail_kl": 99.0, "causal_r2": None,
            "mean_kl": 0.0, "mean_tail_kl": 0.0, "mean_r2": None,
            "ctrl_kl": 0.0, "ctrl_tail_kl": 0.0, "ctrl_r2": None,
        }
        sym_np = np.zeros(delta_bank.shape[:2], dtype=np.float64)
        is_none_np: np.ndarray | None = None
        Y_feats: np.ndarray | None = None

        if sv is not None and dof_ok:
            sym_np = sv.data.detach().cpu().numpy().astype(np.float64)
            is_none_np = sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None
            Tq = delta_bank.shape[1]
            if Tq == 1 and sym_np.shape[1] > 1:
                sym_np = sym_np[:, -1:]
                if is_none_np is not None:
                    is_none_np = is_none_np[:, -1:]
            emb_tab = lst.embed if (k_norm == "int" and lst.vocab is not None and domain == lst.vocab) else None
            Y_feats = _features_from_sym(
                sym_np, k_norm, domain, is_none_np,
                max_one_hot=cfg.max_discrete_table, embed_table=emb_tab,
            )
            if (
                isinstance(expr, list) and len(expr) == 4 and expr[0] == "if"
                and (expr[3] == 0 or expr[3] == 0.0) and k_norm in ("int", "real")
            ):
                sv_p = _eval_expr_on_env(lst, expr[1], x, current_bindings())
                sv_in = _eval_expr_on_env(lst, expr[2], x, current_bindings())
                if sv_p is not None and sv_in is not None:
                    pm = (sv_p.data.detach().cpu().numpy() > 0.5).astype(np.float64)
                    in_s = sv_in.data.detach().cpu().numpy().astype(np.float64)
                    in_n = sv_in.is_none.detach().cpu().numpy() if sv_in.is_none is not None else None
                    if Tq == 1 and pm.shape[1] > 1:
                        pm, in_s = pm[:, -1:], in_s[:, -1:]
                        if in_n is not None:
                            in_n = in_n[:, -1:]
                    if k_norm == "int":
                        Y_feats = pm[..., None] * _features_from_sym(
                            in_s, k_norm, domain, in_n, max_one_hot=cfg.max_discrete_table, embed_table=emb_tab
                        )
                    else:
                        Y_feats = np.stack([pm, pm * in_s], axis=-1)

            patch_res = patcher.verify_bank_patch(
                l, sublayer, delta_bank, Y_feats, rng, bgdn_prenorm=bgdn_prenorm,
            )

            is_dead = (
                patch_res["mean_kl"] < 2e-4
                if lst.out == 1
                else (patch_res["mean_kl"] < 2e-4 and patch_res["mean_tail_kl"] < 2e-3)
            )
            if is_dead:
                provenance.append({
                    "name": nm, "kind": "dead", "units": units, "bank_dof": bank_dof,
                    "expr_dof": 0, "dof_ratio": 0.0, "is_hole": False,
                    "layer": l, "sublayer": sublayer, "notes": f"{note} (causally dead)",
                })
                return LedgerStream(
                    name=nm, kind=k_norm, expr=expr, delta=delta_bank.astype(np.float32), sym=sym_np,
                    domain=domain, is_none=is_none_np, units=units, bank_dof=bank_dof,
                    is_hole=False, is_pos=is_pos, is_pos_clock=is_pos_clock, layer=l, sublayer=sublayer,
                    bank=l_bank, notes=f"{note} (causally dead)",
                )

            passed = _check_gate(patch_res, allow_composite_scalar=is_composite)

        if passed:
            note_ok = f"{note} (pre-norm)" if patch_res.get("used_prenorm") else note
            record_accounting(units, False, bank_dof, head_keys, head_dof)
            st = LedgerStream(
                name=nm, kind=k_norm, expr=expr, delta=delta_bank.astype(np.float32), sym=sym_np,
                domain=domain, is_none=is_none_np, units=units,
                bank_dof=bank_dof, expr_dof=e_dof,
                causal_kl=patch_res["causal_kl"], causal_tail_kl=patch_res["causal_tail_kl"],
                control_kl=patch_res["ctrl_kl"], control_tail_kl=patch_res["ctrl_tail_kl"],
                subspace_r2=patch_res["subspace_r2"], subspace_dim=sub_dim,
                is_hole=False, is_pos=is_pos, is_pos_clock=is_pos_clock,
                layer=l, sublayer=sublayer, bank=l_bank, notes=note_ok,
            )
            ledger[nm] = st
            bindings.append((nm, expr))
            for u_nm in units:
                unit_to_ledger[str(u_nm).rstrip("+-")] = nm
            provenance.append({
                "name": nm, "kind": k_norm, "units": units, "bank_dof": bank_dof,
                "expr_dof": e_dof, "dof_ratio": round(e_dof / max(1, bank_dof), 4),
                "causal_kl": round(patch_res["causal_kl"], 5),
                "causal_tail_kl": round(patch_res["causal_tail_kl"], 5),
                "control_kl": round(patch_res["ctrl_kl"], 5),
                "control_tail_kl": round(patch_res["ctrl_tail_kl"], 5),
                "subspace_r2": round(patch_res["subspace_r2"], 4),
                "is_hole": False, "layer": l, "sublayer": sublayer, "notes": note_ok,
            })
            if is_composite and l >= 1:
                verified_composites.append((nm, l, sublayer, list(units)))
            return st

        # Lever 3a: Sub-subspace peeling (`delta_bank = delta_proj + delta_perp`) when a multi-dim
        # bank failed whole-bank patching because of an orthogonal nuisance component!
        if sv is not None and dof_ok and Y_feats is not None and sub_dim >= 2:
            F_dim = Y_feats.shape[-1]
            X_tr_p = Y_feats[:vs].reshape(-1, F_dim).astype(np.float64)
            Y_tr_p = delta_bank[:vs].reshape(-1, d).astype(np.float64)
            Yh_tr_p, _ = _fit_linear_proj(X_tr_p, Y_tr_p, X_tr_p)
            Yh_c = Yh_tr_p - Yh_tr_p.mean(axis=0, keepdims=True)
            _, sv_p, Vt_p = np.linalg.svd(Yh_c, full_matrices=False)
            r_sym = int(np.sum(sv_p > 0.05 * max(float(sv_p[0]), 1e-12))) if sv_p.size else 0
            if 1 <= r_sym < sub_dim:
                U_sym = Vt_p[:r_sym]  # [r_sym, d] orthonormal basis fit strictly on `[:vs]`
                mu_tr_p = delta_bank[:vs].mean(axis=(0, 1), keepdims=True)
                d_centered = delta_bank.astype(np.float64) - mu_tr_p
                delta_proj = ((d_centered @ U_sym.T) @ U_sym) + mu_tr_p
                delta_perp = delta_bank.astype(np.float64) - delta_proj
                v_tot_p = float(np.var(delta_bank[:vs])) + 1e-12
                v_proj_p = float(np.var(delta_proj[:vs])) / v_tot_p
                if 0.30 <= v_proj_p <= 0.97:
                    pr_proj = patcher.verify_bank_patch(l, sublayer, delta_proj, Y_feats, rng)
                    is_dead_proj = (
                        pr_proj["mean_kl"] < 2e-4
                        if lst.out == 1
                        else (pr_proj["mean_kl"] < 2e-4 and pr_proj["mean_tail_kl"] < 2e-3)
                    )
                    if (not is_dead_proj) and _check_gate(pr_proj, allow_composite_scalar=True):
                        # Honest unit split: only credit a unit exclusively to `s_sym` if >= 70% of its write
                        # energy lies in `U_sym`. If `res_units` would be empty while `delta_perp` is non-trivial,
                        # retain units with `pe < 0.95` on `s_res` so active orthogonal holes are NEVER hidden!
                        sym_units: list[str] = []
                        res_units: list[str] = []
                        unit_pe: dict[str, float] = {}
                        for u_nm in units:
                            wv = None if unit_write_vecs is None else unit_write_vecs.get(u_nm)
                            pe = 0.0
                            if wv is not None:
                                wn2 = float(np.dot(wv, wv))
                                if wn2 > 1e-12:
                                    pe = float(np.sum((U_sym @ wv) ** 2)) / wn2
                            unit_pe[u_nm] = pe
                            if pe >= 0.70:
                                sym_units.append(u_nm)
                            else:
                                res_units.append(u_nm)
                        if not res_units:
                            # Keep every unit with < 95% energy in U_sym (or all units if superposed) on the hole!
                            res_units = [u_nm for u_nm in units if unit_pe.get(u_nm, 0.0) < 0.95] or list(units)
                            sym_units = [u_nm for u_nm in units if u_nm not in set(res_units)]
                        # Exact non-duplicating DOF split (`sym_dof + res_dof == own_dof`, head_dof counted once!)
                        own_dof_tot = max(0, bank_dof - head_dof)
                        sym_frac = len(sym_units) / max(1, len(units))
                        sym_own = int(round(own_dof_tot * sym_frac))
                        res_own = own_dof_tot - sym_own
                        if sym_units:
                            record_accounting(sym_units, False, sym_own + head_dof, head_keys, head_dof)
                        if res_units:
                            record_accounting(res_units, True, res_own + (0 if sym_units else head_dof), head_keys, 0 if sym_units else head_dof)
                        sym_prov_dof = sym_own + (head_dof if sym_units else 0)
                        res_prov_dof = res_own + (0 if sym_units else head_dof)
                        note_peel = f"{note} (subspace peel {v_proj_p:.0%})"
                        st_sym = LedgerStream(
                            name=nm, kind=k_norm, expr=expr, delta=delta_proj.astype(np.float32), sym=sym_np,
                            domain=domain, is_none=is_none_np, units=sym_units,
                            bank_dof=sym_prov_dof, expr_dof=e_dof,
                            causal_kl=pr_proj["causal_kl"], causal_tail_kl=pr_proj["causal_tail_kl"],
                            control_kl=pr_proj["ctrl_kl"], control_tail_kl=pr_proj["ctrl_tail_kl"],
                            subspace_r2=pr_proj["subspace_r2"], subspace_dim=r_sym,
                            is_hole=False, is_pos=is_pos, is_pos_clock=is_pos_clock,
                            layer=l, sublayer=sublayer, bank=l_bank, notes=note_peel,
                        )
                        ledger[nm] = st_sym
                        bindings.append((nm, expr))
                        for u_nm in sym_units:
                            unit_to_ledger[str(u_nm).rstrip("+-")] = nm
                        provenance.append({
                            "name": nm, "kind": k_norm, "units": sym_units, "bank_dof": sym_prov_dof,
                            "expr_dof": e_dof, "dof_ratio": round(e_dof / max(1, sym_prov_dof), 4),
                            "causal_kl": round(pr_proj["causal_kl"], 5),
                            "causal_tail_kl": round(pr_proj["causal_tail_kl"], 5),
                            "control_kl": round(pr_proj["ctrl_kl"], 5),
                            "control_tail_kl": round(pr_proj["ctrl_tail_kl"], 5),
                            "subspace_r2": round(pr_proj["subspace_r2"], 4),
                            "is_hole": False, "layer": l, "sublayer": sublayer, "notes": note_peel,
                        })
                        # Companion orthogonal residual hole stream `s_res`
                        nm_res = next_name()
                        refs_r: set[str] = set()
                        _collect_refs(expr, refs_r)
                        in_names_r = sorted(r for r in refs_r if r in ledger and r != "one")
                        rem_dim = max(1, sub_dim - r_sym)
                        hole_res_ex = _hole_expr(in_names_r, "real" if rem_dim <= 1 else ["vec", rem_dim])
                        st_res = LedgerStream(
                            name=nm_res, kind="real", expr=hole_res_ex, delta=delta_perp.astype(np.float32),
                            sym=np.zeros(delta_bank.shape[:2], dtype=np.float64),
                            units=res_units, bank_dof=res_prov_dof, expr_dof=shrdlu.expr_dof(hole_res_ex),
                            subspace_dim=rem_dim, is_hole=True, layer=l, sublayer=sublayer,
                            bank=l_bank, notes=f"orthogonal residual of {nm} ({1.0 - v_proj_p:.0%})",
                        )
                        ledger[nm_res] = st_res
                        bindings.append((nm_res, hole_res_ex))
                        for u_nm in res_units:
                            unit_to_ledger[str(u_nm).rstrip("+-")] = nm_res
                        provenance.append({
                            "name": nm_res, "kind": "hole", "units": res_units, "bank_dof": res_prov_dof,
                            "expr_dof": st_res.expr_dof, "dof_ratio": 1.0,
                            "is_hole": True, "layer": l, "sublayer": sublayer, "notes": st_res.notes,
                        })
                        return st_sym

        record_accounting(units, True, bank_dof, head_keys, head_dof)
        refs: set[str] = set()
        _collect_refs(expr, refs)
        in_names = sorted(r for r in refs if r in ledger and r != "one")
        htype: Any = "real" if sub_dim <= 1 else ["vec", max(1, sub_dim)]
        hole_ex = _hole_expr(in_names, htype)
        reason = "dof" if not dof_ok else f"gate(kl={patch_res['causal_kl']:.3f},tail={patch_res['causal_tail_kl']:.3f},ctrl_kl={patch_res['ctrl_kl']:.3f},r2={patch_res['subspace_r2']:.2f})"
        st = LedgerStream(
            name=nm, kind="real", expr=hole_ex, delta=delta_bank.astype(np.float32),
            sym=np.zeros(delta_bank.shape[:2], dtype=np.float64),
            units=units, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(hole_ex),
            causal_kl=patch_res["causal_kl"], causal_tail_kl=patch_res["causal_tail_kl"],
            control_kl=patch_res["ctrl_kl"], control_tail_kl=patch_res["ctrl_tail_kl"],
            subspace_r2=patch_res["subspace_r2"], subspace_dim=sub_dim,
            is_hole=True, layer=l, sublayer=sublayer, bank=l_bank, notes=f"{note} -> HOLE ({reason})",
        )
        ledger[nm] = st
        bindings.append((nm, hole_ex))
        provenance.append({
            "name": nm, "kind": "hole", "units": units, "bank_dof": bank_dof,
            "expr_dof": st.expr_dof, "dof_ratio": 1.0,
            "causal_kl": round(patch_res["causal_kl"], 5),
            "causal_tail_kl": round(patch_res["causal_tail_kl"], 5),
            "control_kl": round(patch_res["ctrl_kl"], 5),
            "control_tail_kl": round(patch_res["ctrl_tail_kl"], 5),
            "subspace_r2": round(patch_res["subspace_r2"], 4),
            "is_hole": True, "layer": l, "sublayer": sublayer, "notes": st.notes,
        })
        return st

    # --- Walk Layers 0 .. L-1 ---
    for l, ly in enumerate(lst.layers):
        l_cache = base_run.layers[l]
        r_attn = base_run.resid[f"L{l} attn"]

        # Dynamic Block AttnRes attn_router check
        if use_br and ly.attn_router is not None:
            rt_res = _try_lift_ledger_router(
                lst, base_run, f"L{l} attn", l, ly.attn_router, ledger, vs,
                None if router_importance is None else router_importance.get(f"L{l} attn_router"),
            )
            if rt_res is not None:
                rt_ex, rt_k, rt_dom, rt_delta, rt_note = rt_res
                sv_rt = _eval_expr_on_env(lst, rt_ex, x, current_bindings())
                if sv_rt is not None:
                    rt_nm = next_name("rt")
                    ledger[rt_nm] = LedgerStream(
                        name=rt_nm, kind=rt_k, expr=rt_ex, delta=rt_delta.astype(np.float32),
                        sym=sv_rt.data.detach().cpu().numpy().astype(np.float64),
                        domain=rt_dom, units=[f"L{l} attn_router"],
                        bank_dof=_nnz(ly.attn_router[0], cfg.active_eps) + len(ly.attn_router[1]),
                        expr_dof=shrdlu.expr_dof(rt_ex),
                        layer=l, sublayer="attn_router", bank=(1 + l // K_br), notes=rt_note,
                    )
                    bindings.append((rt_nm, rt_ex))

        nr_map_a, nr_tot_a = build_nr_map_tr(r_attn, site_name=f"L{l} attn", router=ly.attn_router)
        ejected_ov: list[tuple[int, int]] = []
        H_l, D = ly.heads, ly.head_dim

        # === Attention / bGDN sublayer ===
        if ly.mixer == "btga":
            head_kernels: dict[int, _KernelInfo] = {}
            for h in range(H_l):
                if ly.ov[h, :, 2].any():
                    head_kernels[h] = _factor_btga_head_kernel(
                        lst, l, h, ly, l_cache, ledger, nr_map_a, nr_tot_a, vs, cfg,
                        in_edges_by_target=in_edges_by_target, unit_to_stream=unit_to_ledger,
                    )
            ov_banks, ejected_ov = _lift_btga_ov_groups(
                lst, l, ly, l_cache, head_kernels, ledger, nr_map_a, nr_tot_a, vs, cfg,
                in_edges_by_target=in_edges_by_target, unit_to_stream=unit_to_ledger, x_tr=x_tr,
            )
            ov_all = l_cache["ov"].detach().cpu().numpy().astype(np.float64)
            Wo_flat = ly.ov[:, :, 2].reshape(H_l * D, d).astype(np.float64)
            for bk in ov_banks:
                ulist = bk["ov_units"]
                u_flat = [h * D + c for h, c in ulist]
                delta_b = ov_all[:, :, u_flat] @ Wo_flat[u_flat]
                ov_u_names = [f"L{l} OV {h}.{c}" for h, c in ulist]
                ov_wvecs = {f"L{l} OV {h}.{c}": ly.ov[h, c, 2].astype(np.float64) for h, c in ulist}
                ov_dof = sum(
                    _nnz(ly.ov[h, c, 0], cfg.active_eps)
                    + _nnz(ly.ov[h, c, 1], cfg.active_eps)
                    + _nnz(ly.ov[h, c, 2], cfg.active_eps)
                    for h, c in ulist
                )
                bank_heads = sorted({h for h, _ in ulist})
                qk_u_names = [u for h in bank_heads for u in head_kernels[h].units]
                qk_dof = sum(head_kernels[h].bank_dof for h in bank_heads)
                promote_or_hole(
                    l=l, sublayer="attn",
                    expr=bk["expr"], kind=bk["kind"], domain=bk.get("domain"),
                    delta_bank=delta_b, units=qk_u_names + ov_u_names,
                    bank_dof=qk_dof + ov_dof, note=bk["note"],
                    is_already_hole=(bk["kind"] == "hole"),
                    is_pos=bool(bk.get("is_pos", False)),
                    is_pos_clock=bool(bk.get("is_pos_clock", False)),
                    head_keys=[(l, h) for h in bank_heads], head_dof=qk_dof,
                    is_composite=bool(bk.get("is_composite", False)),
                    unit_write_vecs=ov_wvecs,
                )

            if ejected_ov:
                nr_q_a = nr_tot_a[:, -1:] if (ov_all.shape[1] == 1 and nr_tot_a.shape[1] > 1) else nr_tot_a
                nr_q_map_a = {
                    k: (v[:, -1:] if (ov_all.shape[1] == 1 and v.shape[1] > 1) else v)
                    for k, v in nr_map_a.items()
                }
                ej_items = []
                for h, c in ejected_ov:
                    g_at = _attribute_unit_read(
                        f"L{l} OV {h}.{c}", ("gate",), ly.ov[h, c, 0], nr_q_map_a, nr_q_a,
                        in_edges_by_target, unit_to_ledger, var_frac=cfg.read_var_frac, max_streams=2,
                    )
                    ej_items.append({
                        "unit": f"L{l} OV {h}.{c}",
                        "reads": tuple(sorted({s for s, _ in g_at})),
                        "wd": ly.ov[h, c, 2].astype(np.float64),
                        "write": ov_all[:, :, h * D + c, None] * ly.ov[h, c, 2].astype(np.float64),
                        "dof": _nnz(ly.ov[h, c, 0], cfg.active_eps) + _nnz(ly.ov[h, c, 2], cfg.active_eps),
                        "check_null_temp": False,
                    })
                ej_banks, _ = _lift_local_banks(
                    lst, l, ly, l_cache, ej_items, ledger, W_U, G_U, wu_rms_col,
                    is_final_layer=(l == L - 1 and lst.mlp_dim == 0), vs=vs, cfg=cfg,
                )
                for bk in ej_banks:
                    promote_or_hole(
                        l=l, sublayer="attn", expr=bk["expr"], kind=bk["kind"], domain=bk.get("domain"),
                        delta_bank=bk["delta"], units=bk["units"], bank_dof=bk["dof"],
                        note=f"ejected-ov: {bk['note']}", is_already_hole=(bk["kind"] == "hole"),
                    )
        else:  # bgdn
            ov_all = l_cache["ov"].detach().cpu().numpy().astype(np.float64)
            Wo_flat = ly.ov[:, :, 2].reshape(H_l * D, d).astype(np.float64)
            out_raw_cache = l_cache.get("out_raw")
            r_attn_np_full = r_attn.detach().cpu().numpy().astype(np.float64)
            Tq_g = ov_all.shape[1]
            r_q_full = r_attn_np_full[:, -1:] if (Tq_g == 1 and r_attn_np_full.shape[1] > 1) else r_attn_np_full
            nr_q_full = r_q_full / np.sqrt(np.mean(r_q_full ** 2, axis=-1, keepdims=True) + EPS)
            for h in range(H_l):
                active_ov = [c for c in range(D) if np.linalg.norm(ly.ov[h, c, 2]) > cfg.active_eps]
                if not active_ov:
                    continue
                cands = _try_lift_bgdn_head(
                    lst, l, h, ly, l_cache, ledger, nr_map_a, nr_tot_a, x_tr, vs, cfg,
                    in_edges_by_target=in_edges_by_target, unit_to_stream=unit_to_ledger,
                    r_in_tr=r_attn[:vs],
                )
                h_ctrl_dof = (
                    _nnz(ly.q[h], cfg.active_eps) + _nnz(ly.k[h], cfg.active_eps)
                    + _nnz(ly.B[h], cfg.active_eps) + _nnz(ly.a_read[h], cfg.active_eps)
                    + _nnz(ly.b_read[h], cfg.active_eps) + 2
                    + _nnz(ly.q_conv[h], cfg.active_eps) + _nnz(ly.k_conv[h], cfg.active_eps)
                )
                h_ctrl_units = (
                    [f"L{l} Q {h}.{c}" for c in range(D) if np.linalg.norm(ly.q[h, c]) > cfg.active_eps]
                    + [f"L{l} K {h}.{c}" for c in range(D) if np.linalg.norm(ly.k[h, c]) > cfg.active_eps]
                    + [f"L{l} ALPHA {h}", f"L{l} BETA {h}"]
                )
                out_raw_full_h = (
                    out_raw_cache[:, :, h].detach().cpu().numpy().astype(np.float64)
                    if out_raw_cache is not None
                    else None
                )
                claimed: set[int] = set()
                for ex, kind, dom, cols, note, is_p in cands:
                    claimed.update(cols)
                    u_flat = [h * D + c for c in cols]
                    delta_b = ov_all[:, :, u_flat] @ Wo_flat[u_flat]
                    ov_dof = sum(
                        _nnz(ly.ov[h, c, 0], cfg.active_eps) + _nnz(ly.ov[h, c, 1], cfg.active_eps)
                        + _nnz(ly.ov[h, c, 2], cfg.active_eps) + _nnz(ly.v_conv[h, c], cfg.active_eps)
                        for c in cols
                    )
                    u_names = h_ctrl_units + [f"L{l} OV {h}.{c}" for c in cols]
                    ov_wvecs_g = {f"L{l} OV {h}.{c}": ly.ov[h, c, 2].astype(np.float64) for c in cols}
                    prenorm_info = None
                    if out_raw_full_h is not None and cols:
                        Wg_c = ly.ov[h, cols, 0].astype(np.float64)
                        g_act_c = 1.0 / (1.0 + np.exp(-np.clip(nr_q_full @ Wg_c.T, -40.0, 40.0)))
                        prenorm_info = {
                            "out_raw_h": out_raw_full_h,
                            "cols": list(cols),
                            "g_act": g_act_c,
                            "Wo_cols": ly.ov[h, cols, 2].astype(np.float64),
                        }
                    # NEVER bind `"pos"` on NoPE models! Use `"step"` for `(step-index)`.
                    fname = "step" if (is_p and "step" not in ledger and not (lst.pos_embed and lst.arch == "btga")) else None
                    promote_or_hole(
                        l=l, sublayer="attn", expr=ex, kind=kind, domain=dom,
                        delta_bank=delta_b, units=u_names, bank_dof=h_ctrl_dof + ov_dof,
                        note=note, force_name=fname, is_pos=is_p, head_keys=[(l, h)], head_dof=h_ctrl_dof,
                        bgdn_prenorm=prenorm_info, unit_write_vecs=ov_wvecs_g,
                    )
                rem = [c for c in active_ov if c not in claimed]
                if rem:
                    u_flat = [h * D + c for c in rem]
                    delta_rem = ov_all[:, :, u_flat] @ Wo_flat[u_flat]
                    in_s: set[str] = set()
                    for c in rem:
                        for sn, _ in _attribute_vector(ly.ov[h, c, 1], nr_map_a, nr_tot_a, var_frac=cfg.read_var_frac, max_streams=1):
                            in_s.add(sn)
                    for sn, _ in _attribute_vector(ly.a_read[h], nr_map_a, nr_tot_a, var_frac=cfg.read_var_frac, max_streams=1):
                        in_s.add(sn)
                    for sn, _ in _attribute_vector(ly.b_read[h], nr_map_a, nr_tot_a, var_frac=cfg.read_var_frac, max_streams=1):
                        in_s.add(sn)
                    rem_dof = h_ctrl_dof + sum(
                        _nnz(ly.ov[h, c, 0], cfg.active_eps) + _nnz(ly.ov[h, c, 1], cfg.active_eps)
                        + _nnz(ly.ov[h, c, 2], cfg.active_eps) + _nnz(ly.v_conv[h, c], cfg.active_eps)
                        for c in rem
                    )
                    promote_or_hole(
                        l=l, sublayer="attn", expr=_hole_expr(sorted(in_s), "real"),
                        kind="hole", domain=None, delta_bank=delta_rem,
                        units=h_ctrl_units + [f"L{l} OV {h}.{c}" for c in rem],
                        bank_dof=rem_dof, note="unfactored bgdn head",
                        is_already_hole=True, head_keys=[(l, h)], head_dof=h_ctrl_dof,
                    )

        # === MLP sublayer ===
        if lst.mlp_dim > 0 and f"L{l} mlp" in base_run.resid and l_cache.get("mlp") is not None:
            r_mlp = base_run.resid[f"L{l} mlp"]
            nr_map_m, nr_tot_m = build_nr_map_tr(r_mlp, site_name=f"L{l} mlp", router=ly.mlp_router)
            r_mlp_all = r_mlp.detach().cpu().numpy().astype(np.float64)
            nr_mlp_all = r_mlp_all / np.sqrt(np.mean(r_mlp_all**2, axis=-1, keepdims=True) + EPS)
            W_g = ly.mlp[:, 0].astype(np.float64)
            W_u = ly.mlp[:, 1].astype(np.float64)
            W_d = ly.mlp[:, 2].astype(np.float64)
            gate_pre = nr_mlp_all @ W_g.T
            up_pre = nr_mlp_all @ W_u.T
            silu_g = gate_pre / (1.0 + np.exp(-np.clip(gate_pre, -40.0, 40.0)))

            mlp_items: list[dict[str, Any]] = []
            for m in range(lst.mlp_dim):
                if float(np.linalg.norm(W_d[m])) <= cfg.active_eps:
                    continue
                g_at = _attribute_unit_read(
                    f"L{l} MLP {m}", ("gate",), W_g[m], nr_map_m, nr_tot_m,
                    in_edges_by_target, unit_to_ledger, var_frac=cfg.read_var_frac, max_streams=2,
                )
                u_at = _attribute_unit_read(
                    f"L{l} MLP {m}", ("up",), W_u[m], nr_map_m, nr_tot_m,
                    in_edges_by_target, unit_to_ledger, var_frac=cfg.read_var_frac, max_streams=2,
                )
                r_streams = tuple(sorted({s for s, _ in g_at + u_at}))
                dof_m = _nnz(W_g[m], cfg.active_eps) + _nnz(W_u[m], cfg.active_eps) + _nnz(W_d[m], cfg.active_eps)

                g_pos = gate_pre[:vs, :, m] > 0.0
                up_tr = up_pre[:vs, :, m]
                bipolar = False
                if g_pos.sum() >= 10:
                    u_on = up_tr[g_pos]
                    u_std = float(np.std(u_on))
                    if u_std > 1e-5 and float(np.quantile(u_on, 0.05)) < -0.15 * u_std and float(np.quantile(u_on, 0.95)) > 0.15 * u_std:
                        bipolar = True

                if bipolar:
                    act_p = silu_g[:, :, m] * np.maximum(up_pre[:, :, m], 0.0)
                    act_n = silu_g[:, :, m] * np.minimum(up_pre[:, :, m], 0.0)
                    mlp_items.append({
                        "unit": f"L{l} MLP {m}+", "reads": r_streams, "wd": W_d[m],
                        "write": act_p[..., None] * W_d[m], "dof": dof_m // 2, "check_null_temp": (l == L - 1),
                    })
                    mlp_items.append({
                        "unit": f"L{l} MLP {m}-", "reads": r_streams, "wd": -W_d[m],
                        "write": act_n[..., None] * W_d[m], "dof": dof_m - dof_m // 2, "check_null_temp": (l == L - 1),
                    })
                else:
                    act_m = silu_g[:, :, m] * up_pre[:, :, m]
                    mlp_items.append({
                        "unit": f"L{l} MLP {m}", "reads": r_streams, "wd": W_d[m],
                        "write": act_m[..., None] * W_d[m], "dof": dof_m, "check_null_temp": (l == L - 1),
                    })

            mlp_banks, nt_items = _lift_local_banks(
                lst, l, ly, l_cache, mlp_items, ledger, W_U, G_U, wu_rms_col,
                is_final_layer=(l == L - 1), vs=vs, cfg=cfg,
            )
            if nt_items:
                scale_temp_items.extend(nt_items)

            for bk in mlp_banks:
                if bk["kind"] == "cleanup":
                    s_orig = ledger.get(bk["expr"])
                    st_cl = promote_or_hole(
                        l=l, sublayer="mlp", expr=bk["expr"], kind=s_orig.kind if s_orig else "int",
                        domain=bk.get("domain"), delta_bank=bk["delta"], units=bk["units"],
                        bank_dof=bk["dof"], note=bk["note"],
                        is_pos=(s_orig.is_pos if s_orig else False),
                        is_pos_clock=(s_orig.is_pos_clock if s_orig else False),
                    )
                    if not st_cl.is_hole and s_orig is not None and ((not use_br) or s_orig.bank == st_cl.bank):
                        if s_orig.delta.shape == bk["delta"].shape:
                            s_orig.delta = s_orig.delta + bk["delta"].astype(np.float32)
                        elif bk["delta"].shape[1] == 1 and s_orig.delta.shape[1] > 1:
                            d_copy = s_orig.delta.copy()
                            d_copy[:, -1:] += bk["delta"].astype(np.float32)
                            s_orig.delta = d_copy
                    continue
                mlp_wvecs = {
                    f"L{l} MLP {int(u.split()[2].rstrip('+-'))}": W_d[int(u.split()[2].rstrip('+-'))]
                    for u in bk["units"]
                    if len(u.split()) >= 3 and u.split()[1] == "MLP"
                }
                promote_or_hole(
                    l=l, sublayer="mlp", expr=bk["expr"], kind=bk["kind"], domain=bk.get("domain"),
                    delta_bank=bk["delta"], units=bk["units"], bank_dof=bk["dof"],
                    note=bk["note"], is_already_hole=(bk["kind"] == "hole"),
                    is_composite=bool(bk.get("is_composite", False)),
                    unit_write_vecs=mlp_wvecs,
                )

        # Lever 3b: Inter-layer consolidation of disjoint bidirectional `(if (= v k) (frac (= v k)) 0.0)`
        # fragments from layer `l` into one canonical `(count-of v)` stream (non-destructive via `superseded_streams`)!
        can_cur_pos_cl = (lst.arch != "btga") or lst.pos_embed
        if (not lst.causal) and lst.arch != "bgdn" and can_cur_pos_cl and l + 1 < L:
            l_bank_cur = (1 + (l // K_br)) if use_br else 0
            frac_frags: dict[str, list[tuple[Any, LedgerStream]]] = {}
            for st_f in ledger.values():
                if st_f.is_hole or st_f.layer != l or st_f.bank != l_bank_cur or st_f.name in superseded_streams:
                    continue
                ex_f = st_f.expr
                if (
                    isinstance(ex_f, list) and len(ex_f) == 4 and ex_f[0] == "if"
                    and ex_f[3] in (0, 0.0)
                    and isinstance(ex_f[2], list) and len(ex_f[2]) == 2 and ex_f[2][0] == "frac"
                    and ex_f[2][1] == ex_f[1]
                    and isinstance(ex_f[1], list) and len(ex_f[1]) == 3 and ex_f[1][0] == "="
                    and isinstance(ex_f[1][1], str) and ex_f[1][1] in ledger
                    and ledger[ex_f[1][1]].kind == "int"
                    and isinstance(ex_f[1][2], int) and not isinstance(ex_f[1][2], bool)
                ):
                    frac_frags.setdefault(ex_f[1][1], []).append((ex_f[1][2], st_f))
            for v_nm_c, kv_list in frac_frags.items():
                by_k = {kv_k: st_f for kv_k, st_f in kv_list}
                f_list = list(by_k.values())
                if len(f_list) >= 2 and all(st_f.delta.shape == f_list[0].delta.shape for st_f in f_list):
                    co_ex = ["count-of", v_nm_c]
                    sv_co = _eval_expr_on_env(lst, co_ex, x, current_bindings())
                    if sv_co is not None:
                        co_sym = sv_co.data.detach().cpu().numpy().astype(np.float64)
                        if f_list[0].delta.shape[1] == 1 and co_sym.shape[1] > 1:
                            co_sym = co_sym[:, -1:]
                        co_delta = sum(st_f.delta for st_f in f_list)
                        nm_co = next_name()
                        ledger[nm_co] = LedgerStream(
                            name=nm_co, kind="int", expr=co_ex, delta=co_delta.astype(np.float32),
                            sym=co_sym, domain=lst.n + 1, units=[], bank_dof=0,
                            expr_dof=shrdlu.expr_dof(co_ex), layer=l, sublayer="consolidated",
                            bank=l_bank_cur, notes=f"consolidated count-of({v_nm_c}) from {len(f_list)} fragments",
                        )
                        bindings.append((nm_co, co_ex))
                        for st_f in f_list:
                            superseded_streams.add(st_f.name)

    # --- Lever 2 Post-Loop Joint Composite Feeder Verification (Strict RelP + Unread-by-Remaining-Holes) ---
    if verified_composites:
        # Map every hole to the set of downstream holes that reference it (via AST or RelP edges)
        remaining_holes = {nm_h: st_h for nm_h, st_h in ledger.items() if st_h.is_hole and st_h.layer >= 0}
        hole_referenced_by_hole: set[str] = set()
        for nm_h, st_h in remaining_holes.items():
            refs_h: set[str] = set()
            _collect_refs(st_h.expr, refs_h)
            for r_h in refs_h:
                if r_h in remaining_holes and remaining_holes[r_h].layer < st_h.layer:
                    hole_referenced_by_hole.add(r_h)
            for u_dst in st_h.units:
                for e in in_edges_by_target.get(str(u_dst).rstrip("+-"), ()):
                    src_nm = unit_to_ledger.get(str(e.get("source", "")).rstrip("+-"), "")
                    if src_nm in remaining_holes and remaining_holes[src_nm].layer < st_h.layer:
                        hole_referenced_by_hole.add(src_nm)

        for comp_nm, comp_l, comp_sub, comp_units in verified_composites:
            # Find upstream holes that ACTUALLY feed `comp_units` via RelP edges (and feed NO remaining hole!)
            relp_srcs: set[str] = set()
            for u_c in comp_units:
                for e in in_edges_by_target.get(str(u_c).rstrip("+-"), ()):
                    src_nm = unit_to_ledger.get(str(e.get("source", "")).rstrip("+-"), "")
                    if src_nm in remaining_holes and remaining_holes[src_nm].layer < comp_l:
                        relp_srcs.add(src_nm)
            # Also skip if there are unlifted holes remaining in `(comp_l, comp_sub)` itself that aren't verified
            same_sub_holes = [
                st_h for st_h in remaining_holes.values()
                if st_h.layer == comp_l and st_h.sublayer == comp_sub
            ]
            if same_sub_holes:
                continue
            cand_feeders = [
                remaining_holes[sn] for sn in sorted(relp_srcs)
                if sn in remaining_holes and sn not in hole_referenced_by_hole
            ]
            if not cand_feeders:
                continue
            # JOINTLY mean-ablate all candidate feeders strictly after `(comp_l, comp_sub)` on held-out `[vs:]`!
            f_kl, f_tail, f_r2 = patcher.verify_feeders_downstream_inactive(
                comp_l, comp_sub, [(st_f.bank, st_f.delta) for st_f in cand_feeders],
            )
            f_inactive = (
                (f_r2 is not None and f_r2 >= cfg.min_causal_agree and f_kl <= cfg.max_causal_kl)
                if lst.out == 1
                else (f_kl <= cfg.max_causal_kl and f_tail <= cfg.max_causal_tail_kl)
            )
            if f_inactive:
                for st_f in cand_feeders:
                    st_f.is_hole = False
                    remaining_holes.pop(st_f.name, None)
                    for pv_h in provenance:
                        if pv_h.get("name") == st_f.name and pv_h.get("is_hole"):
                            pv_h["is_hole"] = False
                            pv_h["kind"] = "feeder"
                            pv_h["composite_feeder_for"] = comp_nm
                            pv_h["notes"] = f"{pv_h.get('notes', '')} [jointly verified feeder for {comp_nm}]"
                            break
        # Recompute `hole_units_set` strictly from still-open holes so shared units are NEVER dropped!
        hole_units_set = {
            u for pv in provenance if pv.get("is_hole") for u in pv.get("units", ())
        }

    # --- Final Readout Derivation ---
    final_expr, final_kind, readout_note, can_be_none = _extract_final_readout(lst, base_run, ledger, G_U, vs, x, cfg)

    # --- Final-layer W_U-null-space temperature scaling (`(/ final_expr T)`) ---
    if scale_temp_items:
        nt_delta = sum(it["write"] for it in scale_temp_items)
        nt_units = list(dict.fromkeys(it["unit"].rstrip("+-") for it in scale_temp_items))
        nt_dof = sum(it["dof"] for it in scale_temp_items)
        r_out_all = base_run.resid["output"].detach().cpu().numpy().astype(np.float64)
        rho_with = np.sqrt(np.mean(r_out_all[:vs] ** 2, axis=-1) + EPS)
        rho_without = np.sqrt(np.mean((r_out_all[:vs] - nt_delta[:vs]) ** 2, axis=-1) + EPS)
        t_ratio = rho_with / np.maximum(rho_without, 1e-8)
        t_med = _round_clean(float(np.median(t_ratio)))
        if final_kind == "vec" and abs(float(t_med) - 1.0) > 0.05 and float(np.std(t_ratio)) < 0.25:
            record_accounting(nt_units, False, nt_dof)
            final_expr = ["/", final_expr, t_med]
            provenance.append({
                "name": "__scale_temp__", "kind": "scale_temp", "units": nt_units,
                "bank_dof": nt_dof, "expr_dof": 2, "dof_ratio": round(2 / max(1, nt_dof), 4),
                "is_hole": False, "layer": L - 1, "sublayer": "mlp",
                "notes": f"W_U-null-space temperature (/ lg {t_med})",
            })
        else:
            record_accounting(nt_units, True, nt_dof)
            provenance.append({
                "name": "__scale_temp__", "kind": "hole", "units": nt_units,
                "bank_dof": nt_dof, "expr_dof": 0, "dof_ratio": 1.0,
                "is_hole": True, "layer": L - 1, "sublayer": "mlp",
                "notes": f"W_U-null-space bank not lifted (final_kind={final_kind}, T_med={t_med})",
            })

    # --- Stage 5: Dead-Stream Pruning & v4 Macro Folding ---
    raw_body = _prune_dead_bindings(bindings, final_expr)
    body = [_fold_macros_expr(f) for f in raw_body] if cfg.fold_macros else raw_body

    # Determine if output expression may evaluate to `'none` (for `(out C-1 none)`)
    final_can_none = can_be_none or (
        final_kind == "int" and lst.out >= 2 and _expr_may_be_none(final_expr)
    )
    prog = _make_program(
        lst,
        lst.n,
        body,
        can_be_none=(final_can_none and final_kind != "hole" and lst.out >= 2),
    )
    text = shrdlu.format_program(prog)

    eval_agree: float | None = None
    issues = shrdlu.check_program(prog)
    if not issues:
        ev_res = shrdlu.eval_program(prog, x[vs:])
        if not ev_res.has_holes:
            if lst.out == 1:
                eval_agree = metrics_kl.scalar_r2(base_run.logits[vs:], ev_res.preds)
            else:
                bl_va = base_run.logits[vs:].detach().cpu().to(torch.float64)
                p_sym = ev_res.preds.detach().cpu()
                b_pred = bl_va.argmax(-1)
                b_max = bl_va.amax(-1)
                b_at_p = bl_va.gather(-1, p_sym.clamp(0, lst.out - 1).unsqueeze(-1)).squeeze(-1)
                eq_m = (p_sym == b_pred) | ((b_max - b_at_p) < 1e-3)
                if ev_res.value.kind == "vec" and ev_res.value.data.shape == bl_va.shape:
                    sv_d = ev_res.value.data.detach().cpu().to(torch.float64)
                    sv_max = sv_d.amax(-1)
                    sv_min = sv_d.amin(-1)
                    sv_at_b = sv_d.gather(-1, b_pred.unsqueeze(-1)).squeeze(-1)
                    eq_m = eq_m | (((sv_max - sv_min) > 1e-6) & ((sv_max - sv_at_b) < 1e-6))
                elif (
                    isinstance(prog.body[-1], list)
                    and len(prog.body[-1]) == 2
                    and prog.body[-1][0] in ("argmax", "argmin")
                    and isinstance(prog.body[-1][1], str)
                    and prog.body[-1][1] in ev_res.env
                ):
                    v_sv = ev_res.env[prog.body[-1][1]]
                    if isinstance(v_sv, shrdlu.StreamVal) and v_sv.data.ndim == 3 and v_sv.data.shape[-1] == lst.out:
                        sv_d = v_sv.data.detach().cpu().to(torch.float64)
                        if lst.readout == "last":
                            sv_d = sv_d[:, -1]
                        if sv_d.shape == bl_va.shape:
                            sv_max = sv_d.amax(-1)
                            sv_min = sv_d.amin(-1)
                            sv_at_b = sv_d.gather(-1, b_pred.unsqueeze(-1)).squeeze(-1)
                            tie_ok = ((sv_max - sv_at_b) < 1e-6) if prog.body[-1][0] == "argmax" else ((sv_at_b - sv_min) < 1e-6)
                            eq_m = eq_m | (((sv_max - sv_min) > 1e-6) & tie_ok)
                eval_agree = float(eq_m.float().mean().item())

    basis_counts: dict[str, int] = {}
    if rs_lenses is not None and lst.vocab is not None and lst.out >= 2:
        W_E_np = lst.embed.astype(np.float64)
        W_U_np_b = lst.reads.astype(np.float64)

        def _peak_ratio(vec: np.ndarray) -> float:
            e2 = vec.astype(np.float64) ** 2
            tot = float(e2.sum())
            return float(e2.max() / tot) if tot > 1e-12 else 0.0

        for pv in provenance:
            pl_i = int(pv.get("layer", -1))
            psub = str(pv.get("sublayer", ""))
            if pl_i < 0 or pl_i >= lst.n_layers or psub not in ("attn", "mlp"):
                continue
            ly_p = lst.layers[pl_i]
            rd_vecs: list[np.ndarray] = []
            wr_vecs: list[np.ndarray] = []
            for uid in pv.get("units", []):
                parts = str(uid).split()
                if len(parts) < 3:
                    continue
                utype = parts[1]
                utok = parts[2].rstrip("+-")
                if utype == "OV" and "." in utok:
                    hh, cc = (int(z) for z in utok.split(".", 1))
                    rd_vecs.append(ly_p.ov[hh, cc, 1].astype(np.float64))
                    wr_vecs.append(ly_p.ov[hh, cc, 2].astype(np.float64))
                elif utype == "MLP":
                    mm = int(utok)
                    rd_vecs.append(ly_p.mlp[mm, 0].astype(np.float64))
                    wr_vecs.append(ly_p.mlp[mm, 2].astype(np.float64))
            if not wr_vecs:
                continue
            sr_sc = max(_peak_ratio(rs_lenses.s_read(pl_i, psub, rv, W_E_np)) for rv in rd_vecs)
            rr_sc = max(_peak_ratio(rs_lenses.r_read(pl_i, psub, rv, W_U_np_b)) for rv in rd_vecs)
            sw_sc = max(_peak_ratio(rs_lenses.s_write(pl_i, psub, wv, W_E_np)) for wv in wr_vecs)
            rw_sc = max(_peak_ratio(rs_lenses.r_write(pl_i, psub, wv, W_U_np_b)) for wv in wr_vecs)
            s_rd_th = max(0.25, 2.0 / max(2, lst.vocab))
            r_rd_th = max(0.25, 2.0 / max(2, lst.out))
            r_src = "R" if (rr_sc >= r_rd_th and rr_sc > 1.2 * sr_sc) else "S"
            has_sw, has_rw = sw_sc >= s_rd_th, rw_sc >= r_rd_th
            if has_sw and has_rw:
                btag = f"{r_src}->S+R"
            elif has_rw:
                btag = f"{r_src}->R"
            elif has_sw:
                btag = f"{r_src}->S"
            else:
                btag = f"{r_src}->latent"
            pv["basis"] = btag
            if not pv.get("is_hole", False):
                basis_counts[btag] = basis_counts.get(btag, 0) + 1

    p_dof = shrdlu.program_dof(prog)
    total_active = len(counted_units)
    hole_active = len(hole_units_set)
    hole_frac = (1.0 if (total_active == 0 and "(?" in text) else float(hole_active / max(1, total_active)))
    elapsed = time.perf_counter() - t_start

    out_stats: dict[str, Any] = {
        "pass": "ledger",
        "active_units": total_active,
        "hole_units": hole_active,
        "edges_traced": len(ug_edges),
        "circuits_by_basis": basis_counts,
        "bank_dof": total_bank_dof,
        "program_dof": p_dof,
        "dof_ratio": round(p_dof / max(1, total_bank_dof), 4),
        "readout_note": readout_note,
        "check_issues": issues,
        "elapsed_s": round(elapsed, 3),
    }
    if simp_stats is not None:
        out_stats["simplified_first"] = True
        out_stats["simplify_stats"] = simp_stats
        out_stats["simplified_removed_units"] = int(simp_stats.get("simplified_removed_units", 0))

    rep_graph = _build_rep_graph(provenance, ug_edges)
    out_stats["rep_graph_summary"] = rep_graph["summary"]
    verified_streams = {
        nm: st for nm, st in ledger.items()
        if nm not in ("in", "x", "pos", "one") and not st.is_hole and st.units
    }

    return DecompileResult(
        program=prog,
        text=text,
        provenance=provenance,
        eval_agree=eval_agree,
        hole_fraction=hole_frac,
        edges=ug_edges,
        stats=out_stats,
        rep_graph=rep_graph,
    ), verified_streams


def _count_live_ov_mlp(lst: asm.Listing, eps: float = 1e-4) -> int:
    return sum(
        int((np.linalg.norm(ly.ov[:, :, 2], axis=-1) > eps).sum())
        + (int((np.linalg.norm(ly.mlp[:, 2], axis=-1) > eps).sum()) if lst.mlp_dim > 0 else 0)
        for ly in lst.layers
    )


def _zero_units_in_listing(lst: asm.Listing, unit_ids: list[str]) -> int:
    """Zero out the write vectors of specific OV / MLP units in `lst` in-place; return count zeroed."""
    n_zeroed = 0
    for uid in unit_ids:
        parts = str(uid).split()
        if len(parts) < 3 or not parts[0].startswith("L"):
            continue
        try:
            l_i = int(parts[0][1:])
        except ValueError:
            continue
        if not (0 <= l_i < lst.n_layers):
            continue
        ly = lst.layers[l_i]
        utype = parts[1]
        utok = parts[2].rstrip("+-")
        if utype == "OV" and "." in utok:
            try:
                hh, cc = (int(z) for z in utok.split(".", 1))
            except ValueError:
                continue
            if 0 <= hh < ly.heads and 0 <= cc < ly.head_dim and ly.ov[hh, cc, 2].any():
                ly.ov[hh, cc, 0] = 0.0
                ly.ov[hh, cc, 1] = 0.0
                ly.ov[hh, cc, 2] = 0.0
                n_zeroed += 1
        elif utype == "MLP" and lst.mlp_dim > 0:
            try:
                mm = int(utok)
            except ValueError:
                continue
            if 0 <= mm < lst.mlp_dim and ly.mlp[mm, 2].any():
                ly.mlp[mm, 0] = 0.0
                ly.mlp[mm, 1] = 0.0
                ly.mlp[mm, 2] = 0.0
                n_zeroed += 1
    return n_zeroed


def _eval_program_vs_logits(
    lst: asm.Listing,
    prog: shrdlu.Program,
    x_val: torch.Tensor,
    base_logits_val: torch.Tensor,
) -> float | None:
    """Evaluate a pure symbolic v4 program strictly against the original model's held-out logits."""
    if shrdlu.check_program(prog):
        return None
    ev_res = shrdlu.eval_program(prog, x_val)
    if ev_res.has_holes:
        return None
    if lst.out == 1:
        return metrics_kl.scalar_r2(base_logits_val, ev_res.preds)
    bl_va = base_logits_val.detach().cpu().to(torch.float64)
    p_sym = ev_res.preds.detach().cpu()
    b_pred = bl_va.argmax(-1)
    b_max = bl_va.amax(-1)
    b_at_p = bl_va.gather(-1, p_sym.clamp(0, lst.out - 1).unsqueeze(-1)).squeeze(-1)
    eq_m = (p_sym == b_pred) | ((b_max - b_at_p) < 1e-3)
    if ev_res.value.kind == "vec" and ev_res.value.data.shape == bl_va.shape:
        sv_d = ev_res.value.data.detach().cpu().to(torch.float64)
        sv_max = sv_d.amax(-1)
        sv_min = sv_d.amin(-1)
        sv_at_b = sv_d.gather(-1, b_pred.unsqueeze(-1)).squeeze(-1)
        eq_m = eq_m | (((sv_max - sv_min) > 1e-6) & ((sv_max - sv_at_b) < 1e-6))
    elif (
        isinstance(prog.body[-1], list)
        and len(prog.body[-1]) == 2
        and prog.body[-1][0] in ("argmax", "argmin")
        and isinstance(prog.body[-1][1], str)
        and prog.body[-1][1] in ev_res.env
    ):
        v_sv = ev_res.env[prog.body[-1][1]]
        if isinstance(v_sv, shrdlu.StreamVal) and v_sv.data.ndim == 3 and v_sv.data.shape[-1] == lst.out:
            sv_d = v_sv.data.detach().cpu().to(torch.float64)
            if lst.readout == "last":
                sv_d = sv_d[:, -1]
            if sv_d.shape == bl_va.shape:
                sv_max = sv_d.amax(-1)
                sv_min = sv_d.amin(-1)
                sv_at_b = sv_d.gather(-1, b_pred.unsqueeze(-1)).squeeze(-1)
                tie_ok = ((sv_max - sv_at_b) < 1e-6) if prog.body[-1][0] == "argmax" else ((sv_at_b - sv_min) < 1e-6)
                eq_m = eq_m | (((sv_max - sv_min) > 1e-6) & tie_ok)
    return float(eq_m.float().mean().item())


def _lift_ledger_peel_loop(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    cfg: DecompileConfig,
    dt: torch.dtype,
    ug_edges: list[dict[str, Any]],
    rs_lenses: lens.RSLenses | None,
    t_start: float,
    simp_stats: dict[str, Any] | None,
    router_importance: dict[str, dict[str, Any]] | None = None,
) -> tuple[DecompileResult, dict[str, LedgerStream]]:
    """Lever 5: Unified Stage 2A iterative peel-simplify loop with strict fidelity & monotonicity guards.

    Round 1 runs `_lift_ledger_pass`. When `0 < hole_fraction` on a tractable model, Round 2
    tests pruning causally redundant hole banks strictly on train `x[:vs]` (plus a fast
    zero-coarse-drop `simplify` pass anchored to `base_logits_tr`), verifies fidelity against
    the ORIGINAL `lst` on held-out `x[vs:]`, re-lifts on the cleaner remainder, re-scores
    against the ORIGINAL `lst` logits, and keeps Round 2 ONLY on strict improvement!
    """
    res1, streams1 = _lift_ledger_pass(
        lst, x, cfg=cfg, dt=dt, ug_edges=ug_edges, rs_lenses=rs_lenses,
        t_start=t_start, simp_stats=simp_stats, router_importance=router_importance,
    )
    n_live_0 = _count_live_ov_mlp(lst, cfg.active_eps)
    if (
        cfg.ledger_peel_rounds < 2
        or res1.hole_fraction <= 0.0
        or n_live_0 > 160
        or res1.stats.get("check_issues")
    ):
        res1.stats["peel_rounds"] = 1
        return res1, streams1

    B = int(x.shape[0])
    vs = B // 2
    x_tr, x_va = x[:vs], x[vs:]
    base_tr = interp.interpret(lst, x_tr, dtype=dt, logits_only=True).logits.detach()
    base_va = interp.interpret(lst, x_va, dtype=dt, logits_only=True).logits.detach()
    base_lse_tr = metrics_kl.precompute_lse(base_tr) if lst.out > 1 else None
    base_lse_va = metrics_kl.precompute_lse(base_va) if lst.out > 1 else None

    verified_units: set[str] = set()
    hole_banks: list[dict[str, Any]] = []
    for pv in res1.provenance:
        if pv.get("is_hole"):
            hole_banks.append(pv)
        elif pv.get("kind") != "dead":
            for u in pv.get("units", ()):
                verified_units.add(str(u).rstrip("+-"))

    # Tighten Round 2 pruning thresholds on small models (`lst.out < 4096`) to stay near Stage 0 fidelity
    is_small = lst.out < 4096
    r2_tr_kl = 0.002 if is_small else 0.008
    r2_tr_tail = 0.015 if is_small else 0.08
    r2_va_kl = 0.005 if is_small else 0.02
    r2_va_tail = 0.04 if is_small else 0.20

    lst_r2 = copy.deepcopy(lst)
    pruned_units = 0
    hole_banks.sort(key=lambda pv: int(pv.get("bank_dof", 0)))
    for pv in hole_banks:
        excl_u = [
            str(u) for u in pv.get("units", ())
            if str(u).rstrip("+-") not in verified_units
            and len(str(u).split()) >= 3
            and str(u).split()[1] in ("OV", "MLP")
        ]
        if not excl_u:
            continue
        cand_lst = copy.deepcopy(lst_r2)
        nz = _zero_units_in_listing(cand_lst, excl_u)
        if nz == 0:
            continue
        cand_tr = interp.interpret(cand_lst, x_tr, dtype=dt, logits_only=True).logits
        if lst.out == 1:
            ok_tr = metrics_kl.scalar_r2(base_tr, cand_tr) >= 0.992
        else:
            mkl, tkl = metrics_kl.kl_stats(base_tr, cand_tr, ref_lse=base_lse_tr)
            ok_tr = (mkl <= r2_tr_kl and tkl <= r2_tr_tail)
        if ok_tr:
            lst_r2 = cand_lst
            pruned_units += nz

    # Also run 1 fast zero-coarse-drop `simplify` pass anchored to `base_tr` on `x_tr`
    s2_applied = False
    if pruned_units > 0 or n_live_0 <= 96:
        from . import simplify as _simp

        s2 = _simp.simplify(
            lst_r2,
            x_tr,
            coarse_frac_r0=0.0,
            ref_logits=base_tr,
            max_kl=r2_tr_kl,
            max_tail_kl=r2_tr_tail,
            min_score=0.992,
            max_rounds=1,
            scalar=(lst.out == 1),
            dtype=dt,
            device=x.device,
        )
        n_before_s2 = _count_live_ov_mlp(lst_r2, cfg.active_eps)
        n_after_s2 = _count_live_ov_mlp(s2.listing, cfg.active_eps)
        if n_after_s2 < n_before_s2:
            lst_r2 = s2.listing
            pruned_units += (n_before_s2 - n_after_s2)
            s2_applied = True

    if pruned_units == 0:
        res1.stats["peel_rounds"] = 1
        return res1, streams1

    # Verify `lst_r2` fidelity against ORIGINAL `lst` strictly on `x_tr` (zero val selection leak!)
    cand_tr_final = interp.interpret(lst_r2, x_tr, dtype=dt, logits_only=True).logits
    if lst.out == 1:
        fid_tr_ok = metrics_kl.scalar_r2(base_tr, cand_tr_final) >= 0.99
    else:
        tr_mkl, tr_tkl = metrics_kl.kl_stats(base_tr, cand_tr_final, ref_lse=base_lse_tr)
        fid_tr_ok = (tr_mkl <= r2_tr_kl * 1.5 and tr_tkl <= r2_tr_tail * 1.5)
    if not fid_tr_ok:
        res1.stats["peel_rounds"] = 1
        return res1, streams1

    ug_edges_r2 = ug_edges
    router_imp_r2 = router_importance
    if cfg.trace_edges and lst_r2.n_layers >= 1:
        from . import unit_graph as _ug

        g2 = _ug.trace_listing(
            lst_r2, x_tr[: min(vs, max(2, int(cfg.chunk_size)))],
            scalar=(lst.out == 1), min_edge=cfg.min_relp_edge,
            dtype=dt, device=x.device, signed=True,
            include_routers=(lst_r2.routing_block_size > 0),
        )
        ug_edges_r2 = g2["edges"]
        router_imp_r2 = g2.get("router_importance")

    # P0 fix: Refit `rs_lenses` whenever `lst_r2` changed width/basis so `s_read`/`r_read` never mismatch!
    rs_lenses_r2 = rs_lenses
    if rs_lenses is not None and (s2_applied or lst_r2.d != lst.d or pruned_units > 0):
        T_r2 = int(x_tr.shape[1])
        rs_lenses_r2 = lens.fit_rs_lenses(
            lst_r2,
            x_tr,
            device=x.device,
            dtype=dt,
            skip_first=min(4, max(0, T_r2 // 8)) if T_r2 >= 16 else 0,
            max_docs=min(vs, 16),
            max_seq=min(T_r2, 128),
        )

    res2, streams2 = _lift_ledger_pass(
        lst_r2, x, cfg=cfg, dt=dt, ug_edges=ug_edges_r2, rs_lenses=rs_lenses_r2,
        t_start=t_start, simp_stats=simp_stats, router_importance=router_imp_r2,
    )
    if res2.stats.get("check_issues"):
        res1.stats["peel_rounds"] = 1
        return res1, streams1

    # Select Round 2 over Round 1 STRICTLY on train split `x_tr` (zero adaptive peek at held-out `x_va`!)
    ag1_tr = _eval_program_vs_logits(lst, res1.program, x_tr, base_tr)
    ag2_tr = _eval_program_vs_logits(lst, res2.program, x_tr, base_tr)
    s1_tr = -1.0 if ag1_tr is None else float(ag1_tr)
    s2_tr = -1.0 if ag2_tr is None else float(ag2_tr)
    strictly_better = (s2_tr > s1_tr + 1e-4) or (
        s2_tr >= s1_tr - 1e-4 and res2.hole_fraction < res1.hole_fraction - 1e-4
    )
    if strictly_better:
        # Report final `eval_agree` strictly against ORIGINAL `lst` held-out `x_va` logits!
        res2.eval_agree = _eval_program_vs_logits(lst, res2.program, x_va, base_va)
        cand_va = interp.interpret(lst_r2, x_va, dtype=dt, logits_only=True).logits
        if lst.out == 1:
            fid_va_ok = metrics_kl.scalar_r2(base_va, cand_va) >= 0.985
        else:
            va_mkl, va_tkl = metrics_kl.kl_stats(base_va, cand_va, ref_lse=base_lse_va)
            fid_va_ok = (va_mkl <= r2_va_kl and va_tkl <= r2_va_tail)
        if fid_va_ok:
            res2.stats["peel_rounds"] = 2
            res2.stats["peel_pruned_units"] = pruned_units
            return res2, streams2

    res1.stats["peel_rounds"] = 1
    return res1, streams1
