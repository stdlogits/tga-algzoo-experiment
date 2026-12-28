"""Core configuration, typed stream ledger dataclasses, AST/math helpers, and read attribution."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from rslens import kl as rslens_kl

from ... import shrdlu
from ...etaoin import asm, interp
from sprout.gdn_ops import causal_mask, fused_qkv_conv_silu_l2norm, gdn_decay, gdn_recurrence
from ...shrdlu import opt as shrdlu_opt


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
    max_causal_tail_kl: float | None = None  # None -> auto ~5.56 * max_causal_kl (1.0 at 0.18)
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
    backbone_only: bool = False        # Pass-1 two-tier speedup flag (lift core backbone circuits only)
    chunk_size: int = 32               # max mini-batch size for GPU RelP/ablation streaming on large B
    simplify_first: bool = True        # run mechanistic simplify.simplify before lifting (Stage 0)
    simplify_max_kl: float | None = None       # None -> auto min(0.025, 0.15 * max_causal_kl) (<=0.001 if out < 4096)
    simplify_max_tail_kl: float | None = None  # None -> auto min(0.20, 0.20 * max_causal_tail_kl) (<=0.005 if out < 4096)
    simplify_min_score: float = 0.985  # scalar (out == 1) 1 - RMSE/sd floor for simplify
    simplify_max_rounds: int = 2
    ledger_peel_rounds: int = 2        # Stage 2A iterative peel-simplify rounds on tractable models
    device: str | torch.device | None = None
    dtype: torch.dtype | None = None
    seed: int = 0                      # deterministic permutation seed for freedom-matched controls

    def __post_init__(self) -> None:
        kl = max(0.0, float(self.max_causal_kl))
        if self.max_causal_tail_kl is None:
            self.max_causal_tail_kl = round(kl * (1.0 / 0.18), 6) if kl > 0.0 else 0.0
        if self.simplify_max_kl is None:
            self.simplify_max_kl = min(0.025, 0.15 * kl)
        if self.simplify_max_tail_kl is None:
            self.simplify_max_tail_kl = min(0.20, 0.20 * max(0.0, float(self.max_causal_tail_kl)))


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
    is_feeder: bool = False
    bridge_extra_dof: int = 0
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


def _expr_is_dict(expr: Any, dict_vars: frozenset[str]) -> bool:
    """Return True if a v4 expression evaluates to a `dict` stream."""
    stack: list[tuple[Any, frozenset[str]]] = [(expr, dict_vars)]
    while stack:
        cur, dv_cur_f = stack.pop()
        if isinstance(cur, str):
            if cur in dv_cur_f:
                return True
            continue
        if not isinstance(cur, list) or not cur:
            continue
        h = cur[0]
        if h in ("scan-dict", "scan-dict~"):
            return True
        if h == "if" and len(cur) == 4:
            stack.append((cur[3], dv_cur_f))
            stack.append((cur[2], dv_cur_f))
        elif h in ("let", "let*") and len(cur) >= 3 and isinstance(cur[1], list):
            dv = set(dv_cur_f)
            if h == "let":
                for b in cur[1]:
                    if isinstance(b, list) and len(b) == 2 and isinstance(b[0], str):
                        if _expr_is_dict(b[1], dv_cur_f):
                            dv.add(b[0])
                        else:
                            dv.discard(b[0])
            else:
                for b in cur[1]:
                    if isinstance(b, list) and len(b) == 2 and isinstance(b[0], str):
                        if _expr_is_dict(b[1], frozenset(dv)):
                            dv.add(b[0])
                        else:
                            dv.discard(b[0])
            stack.append((cur[-1], frozenset(dv)))
    return False


def _score_has_neg_inf(expr: Any) -> bool:
    """Return True if an `attend` score expression can evaluate to `-inf`."""
    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if shrdlu._is_neg_inf(cur):
            return True
        if not isinstance(cur, list) or not cur:
            continue
        if cur[0] in ("attend", "attend~"):
            continue
        for sub in reversed(cur[1:]):
            stack.append(sub)
    return False


def _expr_may_be_none(
    expr: Any,
    nullable_vars: frozenset[str] | set[str] | None = None,
    dict_vars: frozenset[str] | set[str] | None = None,
) -> bool:
    """Return True if a v4 expression can actually evaluate to `'none` as its return value."""
    nv0 = frozenset(nullable_vars) if nullable_vars is not None else frozenset()
    dv0 = frozenset(dict_vars) if dict_vars is not None else frozenset()
    stack: list[tuple[Any, frozenset[str], frozenset[str]]] = [(expr, nv0, dv0)]
    while stack:
        cur, nv, dv = stack.pop()
        if cur == "'none":
            return True
        if isinstance(cur, str):
            if cur in nv:
                return True
            continue
        if not isinstance(cur, list) or not cur:
            continue
        h = cur[0]
        if h in ("let", "let*") and len(cur) >= 3 and isinstance(cur[1], list):
            nv_cur = set(nv)
            dv_cur = set(dv)
            if h == "let":
                for b in cur[1]:
                    if isinstance(b, list) and len(b) == 2 and isinstance(b[0], str):
                        if _expr_may_be_none(b[1], nv, dv):
                            nv_cur.add(b[0])
                        else:
                            nv_cur.discard(b[0])
                        if _expr_is_dict(b[1], dv):
                            dv_cur.add(b[0])
                        else:
                            dv_cur.discard(b[0])
            else:
                for b in cur[1]:
                    if isinstance(b, list) and len(b) == 2 and isinstance(b[0], str):
                        nv_f = frozenset(nv_cur)
                        dv_f = frozenset(dv_cur)
                        if _expr_may_be_none(b[1], nv_f, dv_f):
                            nv_cur.add(b[0])
                        else:
                            nv_cur.discard(b[0])
                        if _expr_is_dict(b[1], dv_f):
                            dv_cur.add(b[0])
                        else:
                            dv_cur.discard(b[0])
            stack.append((cur[-1], frozenset(nv_cur), frozenset(dv_cur)))
            continue
        if h == "if" and len(cur) == 4:
            cond_e, then_e, else_e = cur[1], cur[2], cur[3]
            # `(if (none? s) default s)` / `(if (= s 'none) default s)` eliminates `'none` from `s` in the else-branch
            if (
                isinstance(cond_e, list)
                and len(cond_e) == 2
                and cond_e[0] == "none?"
                and isinstance(cond_e[1], str)
                and else_e == cond_e[1]
            ):
                stack.append((then_e, nv, dv))
                continue
            if (
                isinstance(cond_e, list)
                and len(cond_e) == 3
                and cond_e[0] == "="
                and (
                    (cond_e[2] == "'none" and isinstance(cond_e[1], str) and else_e == cond_e[1])
                    or (cond_e[1] == "'none" and isinstance(cond_e[2], str) and else_e == cond_e[2])
                )
            ):
                stack.append((then_e, nv, dv))
                continue
            stack.append((else_e, nv, dv))
            stack.append((then_e, nv, dv))
            continue
        if h == "cond":
            for cl in reversed(cur[1:]):
                if isinstance(cl, list) and len(cl) == 2:
                    stack.append((cl[1], nv, dv))
            continue
        if h == "case":
            for cl in reversed(cur[2:]):
                if isinstance(cl, list) and len(cl) == 2:
                    stack.append((cl[1], nv, dv))
            continue
        if h == "at" and len(cur) == 3:
            stack.append((cur[2], nv, dv))
            continue
        if h == "attend":
            if len(cur) == 4:
                if _score_has_neg_inf(cur[2]):
                    return True
                stack.append((cur[3], nv, dv))
            elif len(cur) == 5:
                stack.append((cur[3], nv, dv))
                stack.append((cur[4], nv, dv))
            continue
        if h == "gather":
            if len(cur) <= 3:
                return True
            stack.append((cur[1], nv, dv))
            stack.append((cur[3], nv, dv))
            continue
        if h in ("latch", "prev-same"):
            if len(cur) <= 3:
                return True
            stack.append((cur[2], nv, dv))
            stack.append((cur[3], nv, dv))
            continue
        if h in ("dict-lookup", "lookup", "lookup-last"):
            if len(cur) <= 4:
                return True
            stack.append((cur[2], nv, dv))
            stack.append((cur[4], nv, dv))
            continue
        if h == "ref":
            if len(cur) == 4:
                stack.append((cur[2], nv, dv))
                stack.append((cur[3], nv, dv))
            elif len(cur) == 3:
                if _expr_is_dict(cur[1], dv):
                    return True
                stack.append((cur[2], nv, dv))
            continue
        if h == "prev":
            if len(cur) <= 3:
                return True
            stack.append((cur[1], nv, dv))
            stack.append((cur[3], nv, dv))
            continue
        if h == "kth-largest":
            return True
        if h == "ptr-hop" and len(cur) >= 2:
            k_val = cur[1]
            if isinstance(k_val, int) and not isinstance(k_val, bool):
                if k_val >= 1:
                    return True
                if len(cur) >= 3:
                    stack.append((cur[2], nv, dv))
            else:
                return True
            continue
        if h in ("+", "-", "*", "/", "%", "min", "max", "abs"):
            for sub in reversed(cur[1:]):
                stack.append((sub, nv, dv))
            continue
        if h == "argmax-of" and len(cur) == 3:
            stack.append((cur[2], nv, dv))
            continue
        if h == "max-of" and len(cur) == 2:
            stack.append((cur[1], nv, dv))
            continue
    return False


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


def _curved_basis_1d(x_1d: np.ndarray, mu: float, sd: float) -> np.ndarray:
    """Fixed 3-term smooth nonlinear basis `[s_std, silu(s_std), s_std^2]` for rank-1 curved 1D bridge."""
    s = (x_1d[:, 0].astype(np.float64) - mu) / max(sd, 1e-6)
    silu_s = s / (1.0 + np.exp(-np.clip(s, -40.0, 40.0)))
    return np.stack([s, silu_s, s * s], axis=1)


def _fit_rank1_curved_proj(
    B_tr: np.ndarray,
    Y_tr: np.ndarray,
    B_va: np.ndarray,
    ridge: float = 1e-5,
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fit rank-1 curved 1D bridge `outer(B @ c_3, v_d) + b0` (genuinely +2 scalar DOF over linear).

    Uses SVD top singular triple of the unconstrained 3xD fit followed by 1 alternating
    least-squares refinement step in data space. Returns `(Y_hat_va, (c_3, v_d, b0))`.
    """
    d = Y_tr.shape[1]
    b_mean = B_tr.mean(axis=0, keepdims=True)
    y_mean = Y_tr.mean(axis=0, keepdims=True)
    Bc_tr = B_tr - b_mean
    Yc_tr = Y_tr - y_mean
    G = Bc_tr.T @ Bc_tr + ridge * np.eye(B_tr.shape[1], dtype=np.float64)
    M = np.linalg.solve(G, Bc_tr.T @ Yc_tr)  # [3, d]
    _, S, Vt = np.linalg.svd(M, full_matrices=False)
    if S.size == 0 or float(S[0]) < 1e-12:
        b0 = y_mean[0].copy()
        return np.broadcast_to(y_mean, (B_va.shape[0], d)).copy(), (np.zeros(B_tr.shape[1]), np.zeros(d), b0)
    v_d = Vt[0].copy()  # [d]
    # 1 alternating refinement step: solve 3-scalar c_3 along v_d, then refit write dir v_d
    c_3 = np.linalg.solve(G, Bc_tr.T @ (Yc_tr @ v_d))  # [3]
    z_tr = Bc_tr @ c_3
    zz = float(np.dot(z_tr, z_tr))
    if zz > 1e-12:
        v_d = (z_tr @ Yc_tr) / zz
    b0 = y_mean[0] - float(np.dot(b_mean[0], c_3)) * v_d
    Y_hat = np.outer(B_va @ c_3, v_d) + b0[None, :]
    return Y_hat, (c_3, v_d, b0)


def _select_1d_bridge_on_train(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    vs: int,
    Tq: int,
    bank_dof: int,
    d: int,
    allow_curved: bool,
    is_1d_cont: bool,
) -> tuple[bool, float, float]:
    """Strictly train-only internal CV selection between linear `[s, 1]` and rank-1 curved 3-term basis.

    Never touches validation `[vs:]`. Returns `(use_curved, mu_tr, sd_tr)`.
    """
    if not (allow_curved and is_1d_cont and X_tr.shape[1] == 1 and bank_dof >= 3 * d + 10 and vs >= 4):
        return False, 0.0, 1.0
    h = max(1, vs // 2)
    n_h = h * Tq
    if n_h < 2 or (X_tr.shape[0] - n_h) < 2:
        return False, 0.0, 1.0
    X_h0, X_h1 = X_tr[:n_h], X_tr[n_h:]
    Y_h0, Y_h1 = Y_tr[:n_h], Y_tr[n_h:]
    sd_h = float(np.std(X_h0[:, 0]))
    if sd_h < 1e-6:
        return False, 0.0, 1.0
    mu_h = float(np.mean(X_h0[:, 0]))
    yh_lin, _ = _fit_linear_proj(X_h0, Y_h0, X_h1)
    r2_lin = _r2_multi(Y_h1, yh_lin)
    Z_h0 = _curved_basis_1d(X_h0, mu_h, sd_h)
    Z_h1 = _curved_basis_1d(X_h1, mu_h, sd_h)
    yh_curv, _ = _fit_rank1_curved_proj(Z_h0, Y_h0, Z_h1)
    r2_curv = _r2_multi(Y_h1, yh_curv)
    if r2_curv >= r2_lin + 0.05:
        mu_tr = float(np.mean(X_tr[:, 0]))
        sd_tr = max(float(np.std(X_tr[:, 0])), 1e-6)
        return True, mu_tr, sd_tr
    return False, 0.0, 1.0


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
        ev_dt = torch.float32 if x.device.type == "mps" else torch.float64
        eff_vocab = lst.vocab if lst.vocab is not None else lst.out
        res = shrdlu.eval_program(
            prog, x, tokenizer=tok_obj, encode_token=encode_token, vocab_size=eff_vocab,
            dtype=ev_dt, initial_env=initial_env, skip_check=(initial_env is not None),
        )
        return res.value
    except (KeyError, ValueError, TypeError, IndexError, ZeroDivisionError, SyntaxError):
        return None


def _can_use_cached_env(
    expr: Any,
    extra_bindings: list[tuple[str, Any]],
    x: torch.Tensor,
    env: dict[str, shrdlu.StreamVal] | None,
) -> bool:
    """Return True if `env` has the right batch size and covers all bindings referenced by `expr`."""
    if env is None:
        return False
    if env:
        first_sv = next(iter(env.values()))
        if not (isinstance(first_sv, shrdlu.StreamVal) and int(first_sv.data.shape[0]) == int(x.shape[0])):
            return False
    binding_names = {nm for nm, _ in extra_bindings}
    if not binding_names:
        return True
    refs: set[str] = set()
    _collect_refs(expr, refs)
    return (refs & binding_names).issubset(env.keys())


def _eval_expr_with_env(
    lst: asm.Listing,
    expr: Any,
    x: torch.Tensor,
    extra_bindings: list[tuple[str, Any]],
    env: dict[str, shrdlu.StreamVal] | None,
    *,
    tokenizer: Any | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
) -> shrdlu.StreamVal | None:
    """Evaluate `expr` using incremental `initial_env=env` when all referenced bindings are cached."""
    if _can_use_cached_env(expr, extra_bindings, x, env):
        return _eval_expr_on_env(
            lst, expr, x, [],
            tokenizer=tokenizer, encode_token=encode_token, initial_env=env,
        )
    return _eval_expr_on_env(
        lst, expr, x, extra_bindings,
        tokenizer=tokenizer, encode_token=encode_token,
    )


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
        self.dtype = torch.float32 if (x.device.type == "mps" and dtype == torch.float64) else dtype
        self.device = x.device
        self.prep = interp.prepare_listing(lst, self.device, dtype, logits_only=True)
        self.B, self.T = x.shape
        self.causal = causal_mask(self.T, self.device) if lst.causal else None
        self.val_start = self.B // 2
        self.base_logits_val = base_run.logits[self.val_start :].detach()
        self.base_preds_val = self.base_logits_val.argmax(-1) if lst.out > 1 else None
        self.base_lse_val = (
            rslens_kl.precompute_lse(self.base_logits_val) if lst.out > 1 else None
        )
        self.last_feeder_agree_drop: float = 1.0
        self.last_ablate_agree_drop: float = 1.0
        # Softmax-invariant centered readout matrix `W_Uc` for final-layer readout-subspace R²
        if lst.out >= 2 and lst.reads is not None:
            wu = lst.reads.astype(np.float64)
            self._W_Uc: np.ndarray | None = wu - wu.mean(axis=0, keepdims=True)
        else:
            self._W_Uc = None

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
            r2 = rslens_kl.scalar_r2(self.base_logits_val, patched_logits)
            err = max(0.0, 1.0 - r2)
            return err, err, r2
        mean_kl, tail_kl = rslens_kl.kl_stats(
            self.base_logits_val, patched_logits, ref_lse=self.base_lse_val
        )
        return mean_kl, tail_kl, None

    def _next_site_after(self, l: int, sublayer: str) -> tuple[int, str, torch.Tensor]:
        """Return `(next_l, next_sub, r_after_val)` immediately following `(l, sublayer)`."""
        if sublayer == "attn":
            if self.lst.mlp_dim > 0 and f"L{l} mlp" in self.base_run.resid:
                return l, "mlp", self.base_run.resid[f"L{l} mlp"][self.val_start :]
            if l + 1 < self.lst.n_layers:
                return l + 1, "attn", self.base_run.resid[f"L{l + 1} attn"][self.val_start :]
            return self.lst.n_layers, "output", self.base_run.resid["output"][self.val_start :]
        if l + 1 < self.lst.n_layers:
            return l + 1, "attn", self.base_run.resid[f"L{l + 1} attn"][self.val_start :]
        return self.lst.n_layers, "output", self.base_run.resid["output"][self.val_start :]

    def verify_delta_ablation(
        self,
        l: int,
        sublayer: str,
        delta: np.ndarray,
        *,
        zero: bool = False,
    ) -> tuple[float, float, float | None]:
        """Single-pass causal ablation of a residual write `delta` immediately after `(l, sublayer)` on `[vs:]`.

        When `zero=False` (default), mean-ablates `delta` using its train mean on `[:vs]`.
        When `zero=True`, removes `delta` completely (testing both mean/norm scaling and variance).
        """
        next_l, next_sub, r_after = self._next_site_after(l, sublayer)
        vs = self.val_start
        B = self.B
        if zero:
            diff_np = -delta[vs:].astype(np.float64)
        else:
            global_mu = delta[:vs].mean(axis=(0, 1), keepdims=True).astype(np.float64)
            diff_np = global_mu - delta[vs:].astype(np.float64)
        diff_val = torch.as_tensor(diff_np, device=self.device, dtype=self.dtype)

        if self.lst.routing_block_size > 0:
            site = f"L{l} {sublayer}"
            next_site = "output" if next_sub == "output" else f"L{next_l} {next_sub}"
            base_val = _slice_br_run(self.base_run, vs, B, self.device, self.dtype, (site, next_site))
            ns, br_init = interp.br_state_with_delta(self.lst, base_val, site, diff_val)
            lg_ab = interp.interpret(
                self.lst, self.x[vs:], start_site=ns, br_init=br_init,
                logits_only=True, prepared=self.prep,
            ).logits
        else:
            r_after_dev = r_after.to(device=self.device, dtype=self.dtype)
            lg_ab = self.run_from_residual(next_l, next_sub, r_after_dev + diff_val)
        self.last_ablate_agree_drop = (
            float((lg_ab.argmax(-1) != self.base_preds_val).float().mean().item())
            if self.base_preds_val is not None
            else 0.0
        )
        return self.metrics(lg_ab)

    def verify_bank_patch(
        self,
        l: int,
        sublayer: str,
        delta_bank: np.ndarray,
        Y_feats: np.ndarray,
        rng: np.random.Generator,
        *,
        bgdn_prenorm: dict[str, Any] | None = None,
        allow_curved: bool = False,
        is_1d_cont: bool = False,
        bank_dof: int = 0,
    ) -> dict[str, Any]:
        """Stage 4: Subspace-targeted patch of `Y_feats` vs mean-ablate and joint-permuted control.

        When `bgdn_prenorm` is provided (`out_raw_h`, `cols`, `g_act`, `Wo_cols`), also tests
        fitting the linear bridge in pre-`RMSNorm_D` `out_raw` space and passing through the
        exact zero-parameter `RMSNorm_D -> g_act -> Wo_cols` map (strictly selected on internal
        train split `[:half] -> [half:vs]` and applied identically to the permuted control!).

        When `allow_curved` and `is_1d_cont` hold (`X_tr.shape[1] == 1` and `bank_dof >= 3*d + 10`),
        compares linear `[s, 1]` vs fixed smooth 3-term `[s_std, silu(s_std), s_std^2, 1]` strictly
        on internal train split `[:half] -> [half:vs]` and applies the identical basis to the control.
        """
        next_l, next_sub, r_after = self._next_site_after(l, sublayer)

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
            g_pred: np.ndarray,
            Wo_cols: np.ndarray,
        ) -> np.ndarray:
            """Zero-leakage pre-RMSNorm_D map using train-derived constants or Y_feats-fitted gate."""
            buf = np.broadcast_to(or_other_const, (pred_cols.shape[0], pred_cols.shape[1], or_other_const.shape[-1])).copy()
            buf[:, :, cols_idx] = pred_cols
            inv_rms = 1.0 / np.sqrt(np.mean(buf * buf, axis=-1, keepdims=True) + EPS)
            o_hat = buf * inv_rms
            return (o_hat[:, :, cols_idx] * g_pred) @ Wo_cols

        # Lever 1: Select linear vs pre-RMSNorm_D bGDN patching STRICTLY on train `[:vs]`.
        # Supports constant W_g (`const`), position-varying W_g (`pos`), and Y_feats-fitted W_g (`fit`),
        # with zero leakage from live `g_act[vs:]` and the identical gate model applied to the control.
        use_prenorm = False
        prenorm_g_mode = "const"
        prenorm_extra_dof = 0
        g_const_pre: np.ndarray | None = None
        or_other_const: np.ndarray | None = None
        if bgdn_prenorm is not None and vs >= 4:
            or_h = bgdn_prenorm["out_raw_h"]
            p_cols = bgdn_prenorm["cols"]
            g_act = bgdn_prenorm["g_act"]
            Wo_c = bgdn_prenorm["Wo_cols"]
            if or_h is not None and len(p_cols) > 0 and or_h.shape[:2] == (B, Tq):
                or_other_const = or_h[:vs].mean(axis=(0, 1), keepdims=True)
                half = max(1, vs // 2)
                X_h0 = Y_feats[:half].reshape(-1, F_dim).astype(np.float64)
                X_h1 = Y_feats[half:vs].reshape(-1, F_dim).astype(np.float64)
                Y_h0 = delta_bank[:half].reshape(-1, d).astype(np.float64)
                Y_h1 = delta_bank[half:vs].reshape(-1, d).astype(np.float64)
                yh_lin_h1, _ = _fit_linear_proj(X_h0, Y_h0, X_h1)
                r2_tr_lin = _r2_multi(Y_h1, yh_lin_h1)

                n_pc = len(p_cols)
                OR_h0 = or_h[:half, :, p_cols].reshape(-1, n_pc).astype(np.float64)
                or_hat_h1, _ = _fit_linear_proj(X_h0, OR_h0, X_h1)
                or_hat_h1_3d = or_hat_h1.reshape(vs - half, Tq, n_pc)

                std_g_all = float(np.std(g_act[:vs]))
                best_r2_pre = -1e9
                best_mode = "const"
                if std_g_all < 0.05:
                    g_c_h0 = g_act[:half].mean(axis=(0, 1), keepdims=True)
                    d_pre_h1 = _apply_prenorm(or_hat_h1_3d, or_other_const, p_cols, g_c_h0, Wo_c)
                    best_r2_pre = _r2_multi(Y_h1, d_pre_h1.reshape(-1, d))
                    best_mode = "const"
                else:
                    # Mode B: per-position train mean gate — ONLY on models with positional embeddings
                    # so NoPE bGDN bridges never absorb unpermuted per-position constants!
                    if self.lst.pos_embed:
                        g_pos_h0 = g_act[:half].mean(axis=0, keepdims=True)
                        d_pos_h1 = _apply_prenorm(or_hat_h1_3d, or_other_const, p_cols, g_pos_h0, Wo_c)
                        r2_pos = _r2_multi(Y_h1, d_pos_h1.reshape(-1, d))
                        if r2_pos > best_r2_pre:
                            best_r2_pre, best_mode = r2_pos, "pos"

                    # Mode C: Y_feats-fitted gate (handles input-dependent W_g with zero val leak)
                    G_h0 = g_act[:half].reshape(-1, n_pc).astype(np.float64)
                    G_h1 = g_act[half:vs].reshape(-1, n_pc).astype(np.float64)
                    g_fit_h1_flat, _ = _fit_linear_proj(X_h0, G_h0, X_h1)
                    g_fit_h1_flat = np.clip(g_fit_h1_flat, 0.0, 1.0)
                    if _r2_multi(G_h1, g_fit_h1_flat) >= 0.40:
                        d_fit_h1 = _apply_prenorm(
                            or_hat_h1_3d, or_other_const, p_cols,
                            g_fit_h1_flat.reshape(vs - half, Tq, n_pc), Wo_c,
                        )
                        r2_fit = _r2_multi(Y_h1, d_fit_h1.reshape(-1, d))
                        if r2_fit > best_r2_pre:
                            best_r2_pre, best_mode = r2_fit, "fit"

                if best_r2_pre > r2_tr_lin + 0.02:
                    use_prenorm = True
                    prenorm_g_mode = best_mode
                    if best_mode == "const":
                        g_const_pre = g_act[:vs].mean(axis=(0, 1), keepdims=True)
                    elif best_mode == "pos":
                        g_const_pre = g_act[:vs].mean(axis=0, keepdims=True)
                        prenorm_extra_dof = int(Tq * n_pc)
                    elif best_mode == "fit":
                        prenorm_extra_dof = int(F_dim * n_pc)

        # Move 2a: Select fixed 3-term curved bridge STRICTLY on train `[:vs]` when not using prenorm
        use_curved = False
        mu_curv, sd_curv = 0.0, 1.0
        if not use_prenorm:
            use_curved, mu_curv, sd_curv = _select_1d_bridge_on_train(
                X_tr, Y_tr, vs, Tq, bank_dof, d, allow_curved, is_1d_cont,
            )

        delta_true_val = torch.as_tensor(delta_bank[vs:], device=self.device, dtype=self.dtype)
        use_pos_decomp = False
        pos_mu = delta_bank[:vs].mean(axis=0, keepdims=True)
        G_tr_pre: np.ndarray | None = None

        if use_prenorm:
            assert bgdn_prenorm is not None and or_other_const is not None
            or_h = bgdn_prenorm["out_raw_h"]
            p_cols = bgdn_prenorm["cols"]
            g_act = bgdn_prenorm["g_act"]
            Wo_c = bgdn_prenorm["Wo_cols"]
            OR_tr = or_h[:vs, :, p_cols].reshape(-1, len(p_cols)).astype(np.float64)
            or_hat_va, _ = _fit_linear_proj(X_tr, OR_tr, X_va)
            if prenorm_g_mode == "fit":
                G_tr_pre = g_act[:vs].reshape(-1, len(p_cols)).astype(np.float64)
                g_va_flat, _ = _fit_linear_proj(X_tr, G_tr_pre, X_va)
                g_va_use = np.clip(g_va_flat, 0.0, 1.0).reshape(B - vs, Tq, len(p_cols))
            else:
                assert g_const_pre is not None
                g_va_use = g_const_pre
            d_hat_va_np = _apply_prenorm(
                or_hat_va.reshape(B - vs, Tq, len(p_cols)),
                or_other_const, p_cols, g_va_use, Wo_c,
            )
            r2_sub = _r2_multi(Y_va, d_hat_va_np.reshape(-1, d))
            delta_hat_val = torch.as_tensor(d_hat_va_np, device=self.device, dtype=self.dtype)
        else:
            if use_curved:
                X_tr_eff = _curved_basis_1d(X_tr, mu_curv, sd_curv)
                X_va_eff = _curved_basis_1d(X_va, mu_curv, sd_curv)
                Y_hat_va, _ = _fit_rank1_curved_proj(X_tr_eff, Y_tr, X_va_eff)
            else:
                X_tr_eff, X_va_eff = X_tr, X_va
                Y_hat_va, _ = _fit_linear_proj(X_tr_eff, Y_tr, X_va_eff)
            r2_sub = _r2_multi(Y_va, Y_hat_va)
            if next_sub == "output" and self._W_Uc is not None:
                r2_wu = _r2_multi(Y_va @ self._W_Uc.T, Y_hat_va @ self._W_Uc.T)
                r2_sub = max(r2_sub, r2_wu)
            if self.lst.readout == "last" and Tq > 1:
                r2_last = _r2_multi(
                    delta_bank[vs:, -1:].astype(np.float64),
                    Y_hat_va.reshape(B - vs, Tq, d)[:, -1:],
                )
                Xl_tr = Y_feats[:vs, -1].reshape(-1, F_dim).astype(np.float64)
                Xl_va = Y_feats[vs:, -1].reshape(-1, F_dim).astype(np.float64)
                if use_curved:
                    Xl_tr = _curved_basis_1d(Xl_tr, mu_curv, sd_curv)
                    Xl_va = _curved_basis_1d(Xl_va, mu_curv, sd_curv)
                    Yh_last_va, _ = _fit_rank1_curved_proj(
                        Xl_tr, delta_bank[:vs, -1].reshape(-1, d).astype(np.float64), Xl_va,
                    )
                else:
                    Yh_last_va, _ = _fit_linear_proj(
                        Xl_tr,
                        delta_bank[:vs, -1].reshape(-1, d).astype(np.float64),
                        Xl_va,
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
                    if use_curved:
                        Yh_tr_raw, _ = _fit_rank1_curved_proj(X_tr_eff, Y_tr, X_tr_eff)
                        Yh_tr_dyn, _ = _fit_rank1_curved_proj(X_tr_eff, Y_tr_dyn, X_tr_eff)
                    else:
                        Yh_tr_raw, _ = _fit_linear_proj(X_tr_eff, Y_tr, X_tr_eff)
                        Yh_tr_dyn, _ = _fit_linear_proj(X_tr_eff, Y_tr_dyn, X_tr_eff)
                    if _r2_multi(Y_tr_dyn, Yh_tr_dyn) > _r2_multi(Y_tr, Yh_tr_raw) + 0.05:
                        use_pos_decomp = True
                        Y_va_dyn = (delta_bank[vs:] - pos_mu).reshape(-1, d).astype(np.float64)
                        if use_curved:
                            Yh_dyn, _ = _fit_rank1_curved_proj(X_tr_eff, Y_tr_dyn, X_va_eff)
                        else:
                            Yh_dyn, _ = _fit_linear_proj(X_tr_eff, Y_tr_dyn, X_va_eff)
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
            r_after_dev = r_after.to(device=self.device, dtype=self.dtype)

            def _eval_delta(delta_new: torch.Tensor) -> torch.Tensor:
                return self.run_from_residual(next_l, next_sub, r_after_dev - delta_true_val + delta_new)

        lg_sym = _eval_delta(delta_hat_val)
        sym_kl, sym_tail_kl, sym_r2 = self.metrics(lg_sym)
        sym_agree_drop = (
            float((lg_sym.argmax(-1) != self.base_preds_val).float().mean().item())
            if self.base_preds_val is not None
            else 0.0
        )

        global_mu = delta_bank[:vs].mean(axis=(0, 1), keepdims=True)
        delta_mean = torch.as_tensor(global_mu, device=self.device, dtype=self.dtype).expand_as(delta_true_val)
        lg_mean = _eval_delta(delta_mean)
        mean_kl, mean_tail_kl, mean_r2 = self.metrics(lg_mean)

        perm_tr = rng.permutation(X_tr.shape[0])
        perm_va = rng.permutation(X_va.shape[0])
        if use_prenorm:
            assert bgdn_prenorm is not None and or_other_const is not None
            or_perm_va, _ = _fit_linear_proj(X_tr[perm_tr], OR_tr, X_va[perm_va])
            if prenorm_g_mode == "fit":
                assert G_tr_pre is not None
                g_perm_flat, _ = _fit_linear_proj(X_tr[perm_tr], G_tr_pre, X_va[perm_va])
                g_perm_use = np.clip(g_perm_flat, 0.0, 1.0).reshape(B - vs, Tq, len(p_cols))
            else:
                assert g_const_pre is not None
                g_perm_use = g_const_pre
            d_perm_np = _apply_prenorm(
                or_perm_va.reshape(B - vs, Tq, len(p_cols)),
                or_other_const, p_cols, g_perm_use, Wo_c,
            )
            delta_perm_val = torch.as_tensor(d_perm_np, device=self.device, dtype=self.dtype)
        else:
            # Apply the EXACT SAME bridge family (linear or rank-1 curved 3-term) to the freedom-matched control!
            if use_curved:
                Xp_tr = _curved_basis_1d(X_tr[perm_tr], mu_curv, sd_curv)
                Xp_va = _curved_basis_1d(X_va[perm_va], mu_curv, sd_curv)
                if use_pos_decomp:
                    Yp_dyn, _ = _fit_rank1_curved_proj(Xp_tr, Y_tr_dyn, Xp_va)
                    delta_perm_val = torch.as_tensor(
                        Yp_dyn.reshape(B - vs, Tq, d) + pos_mu, device=self.device, dtype=self.dtype
                    )
                else:
                    Yp_va, _ = _fit_rank1_curved_proj(Xp_tr, Y_tr, Xp_va)
                    delta_perm_val = torch.as_tensor(
                        Yp_va.reshape(B - vs, Tq, d), device=self.device, dtype=self.dtype
                    )
            else:
                Xp_tr, Xp_va = X_tr[perm_tr], X_va[perm_va]
                if use_pos_decomp:
                    Yp_dyn, _ = _fit_linear_proj(Xp_tr, Y_tr_dyn, Xp_va)
                    delta_perm_val = torch.as_tensor(
                        Yp_dyn.reshape(B - vs, Tq, d) + pos_mu, device=self.device, dtype=self.dtype
                    )
                else:
                    Yp_va, _ = _fit_linear_proj(Xp_tr, Y_tr, Xp_va)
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
            "agree_drop": sym_agree_drop,
            "mean_kl": mean_kl,
            "mean_tail_kl": mean_tail_kl,
            "mean_r2": mean_r2,
            "ctrl_kl": perm_kl,
            "ctrl_tail_kl": perm_tail_kl,
            "ctrl_r2": perm_r2,
            "used_prenorm": bool(use_prenorm),
            "used_curved": bool(use_curved),
            "bridge_extra_dof": (prenorm_extra_dof if use_prenorm else (2 if use_curved else 0)),
        }

    def verify_multi_site_patch(
        self,
        sites_deltas: list[tuple[int, str, int, np.ndarray]],
        Y_feats: np.ndarray,
        rng: np.random.Generator,
        *,
        allow_curved: bool = False,
        is_1d_cont: bool = False,
        bank_dof: int = 0,
    ) -> dict[str, Any]:
        """Move 1a: Jointly patch a coupled multi-site subgraph `[(layer, sublayer, bank_idx, delta), ...]`.

        Supports BOTH standard residual (`routing_block_size == 0`) and Block AttnRes
        (`routing_block_size > 0`):
        - All sites sharing the final consumer's residual stream / bank sum into one combined
          bank delta (eliminating upstream/downstream residual cancellation) and are jointly
          replaced by the train-fitted symbolic bridge `Y_feats -> delta_bf`.
        - Any upstream sites in earlier finalized Block AttnRes banks keep their full unsliced
          `[B, T, d]` deltas and are mean-ablated identically in sym, mean, and ctrl.
        - Runs the EXACT SAME freedom-matched joint-permuted control (same `(perm_tr, perm_va)`
          and identical rank-1 curved bridge when `use_curved=True`) across all patched sites.
        """
        fail_dict: dict[str, Any] = {
            "subspace_r2": 0.0, "causal_kl": 99.0, "causal_tail_kl": 99.0, "causal_r2": None,
            "agree_drop": 1.0,
            "mean_kl": 0.0, "mean_tail_kl": 0.0, "mean_r2": None,
            "ctrl_kl": 0.0, "ctrl_tail_kl": 0.0, "ctrl_r2": None,
            "used_prenorm": False, "used_curved": False, "bridge_extra_dof": 0,
        }
        if not sites_deltas:
            return fail_dict

        # Identify latest consumer site in execution order
        order_key = lambda item: (int(item[0]), 0 if item[1] == "attn" else 1)
        l_f, sub_f, bank_f_raw, delta_f = max(sites_deltas, key=order_key)
        next_l, next_sub, r_after = self._next_site_after(l_f, sub_f)

        B, Tq, d = delta_f.shape
        vs = self.val_start
        F_dim = Y_feats.shape[-1]
        if Y_feats.shape[0] != B or (Y_feats.shape[1] != Tq and not (Tq == 1 and Y_feats.shape[1] > 1)):
            return fail_dict
        Yf = Y_feats[:, -1:] if (Tq == 1 and Y_feats.shape[1] > 1) else Y_feats
        X_tr = Yf[:vs].reshape(-1, F_dim).astype(np.float64)
        X_va = Yf[vs:].reshape(-1, F_dim).astype(np.float64)

        use_br = self.lst.routing_block_size > 0
        K_br = self.lst.routing_block_size
        bank_f = (bank_f_raw if bank_f_raw >= 0 else (1 + l_f // K_br)) if use_br else 0

        # Align and group deltas by effective bank.
        # For earlier finalized Block AttnRes banks (`b_eff != bank_f`), keep the FULL unsliced
        # `[B, T, d]` delta so `br_banks[b_idx]` (which has shape `[B_val, T, d]` even when `Tq == 1`)
        # matches without shape mismatch!
        by_bank: dict[int, np.ndarray] = {}
        for l_i, _sub_i, b_i, d_i in sites_deltas:
            if d_i.shape[0] != B or d_i.shape[2] != d:
                return fail_dict
            b_eff = (b_i if b_i >= 0 else (1 + l_i // K_br)) if use_br else 0
            if b_eff == bank_f:
                if d_i.shape[1] == Tq:
                    d_al = d_i.astype(np.float64)
                elif Tq == 1 and d_i.shape[1] > 1:
                    d_al = d_i[:, -1:].astype(np.float64)
                else:
                    return fail_dict
            else:
                d_al = d_i.astype(np.float64)
            if b_eff in by_bank:
                prev_arr = by_bank[b_eff]
                if prev_arr.shape != d_al.shape:
                    if prev_arr.shape[1] == 1 and d_al.shape[1] > 1:
                        d_al = d_al[:, -1:]
                    elif d_al.shape[1] == 1 and prev_arr.shape[1] > 1:
                        prev_arr = prev_arr[:, -1:]
                    else:
                        return fail_dict
                by_bank[b_eff] = prev_arr + d_al
            else:
                by_bank[b_eff] = d_al.copy()

        delta_bf = by_bank[bank_f]
        Y_tr_bf = delta_bf[:vs].reshape(-1, d)

        use_curved, mu_curv, sd_curv = _select_1d_bridge_on_train(
            X_tr, Y_tr_bf, vs, Tq, bank_dof, d, allow_curved, is_1d_cont,
        )
        X_tr_eff = _curved_basis_1d(X_tr, mu_curv, sd_curv) if use_curved else X_tr
        X_va_eff = _curved_basis_1d(X_va, mu_curv, sd_curv) if use_curved else X_va

        perm_tr = rng.permutation(X_tr.shape[0])
        perm_va = rng.permutation(X_va.shape[0])
        Xp_tr = _curved_basis_1d(X_tr[perm_tr], mu_curv, sd_curv) if use_curved else X_tr[perm_tr]
        Xp_va = _curved_basis_1d(X_va[perm_va], mu_curv, sd_curv) if use_curved else X_va[perm_va]

        sym_pert_by_bank: dict[int, torch.Tensor] = {}
        mean_pert_by_bank: dict[int, torch.Tensor] = {}
        ctrl_pert_by_bank: dict[int, torch.Tensor] = {}
        r2_true_parts: list[np.ndarray] = []
        r2_pred_parts: list[np.ndarray] = []

        for b_eff, d_arr in by_bank.items():
            d_tr = d_arr[:vs].reshape(-1, d)
            d_va = d_arr[vs:].reshape(-1, d)
            mu_b = d_arr[:vs].mean(axis=(0, 1), keepdims=True)
            d_true_val = d_arr[vs:]
            mean_pert_by_bank[b_eff] = torch.as_tensor(mu_b - d_true_val, device=self.device, dtype=self.dtype)

            if b_eff == bank_f:
                if use_curved:
                    yh_va, _ = _fit_rank1_curved_proj(X_tr_eff, d_tr, X_va_eff)
                    yp_va, _ = _fit_rank1_curved_proj(Xp_tr, d_tr, Xp_va)
                else:
                    yh_va, _ = _fit_linear_proj(X_tr_eff, d_tr, X_va_eff)
                    yp_va, _ = _fit_linear_proj(Xp_tr, d_tr, Xp_va)
                r2_true_parts.append(d_va)
                r2_pred_parts.append(yh_va)
                sym_pert_by_bank[b_eff] = torch.as_tensor(
                    yh_va.reshape(B - vs, Tq, d) - d_true_val, device=self.device, dtype=self.dtype
                )
                ctrl_pert_by_bank[b_eff] = torch.as_tensor(
                    yp_va.reshape(B - vs, Tq, d) - d_true_val, device=self.device, dtype=self.dtype
                )
            else:
                # Earlier Block AttnRes bank: mean-ablate identically in sym, mean, and ctrl!
                sym_pert_by_bank[b_eff] = mean_pert_by_bank[b_eff]
                ctrl_pert_by_bank[b_eff] = mean_pert_by_bank[b_eff]

        r2_true_cat = np.concatenate(r2_true_parts, axis=1)
        r2_pred_cat = np.concatenate(r2_pred_parts, axis=1)
        r2_sub = _r2_multi(r2_true_cat, r2_pred_cat)
        if next_sub == "output" and self._W_Uc is not None and len(r2_true_parts) == 1:
            r2_wu = _r2_multi(r2_true_parts[0] @ self._W_Uc.T, r2_pred_parts[0] @ self._W_Uc.T)
            r2_sub = max(r2_sub, r2_wu)

        if use_br:
            next_site = "output" if next_sub == "output" else f"L{next_l} {next_sub}"
            base_val = _slice_br_run(self.base_run, vs, B, self.device, self.dtype, (next_site,))
            n_fin, cp_next = base_val.br_state[next_site]
            x_val = self.x[vs:]

            def _eval_perts(pert_map: dict[int, torch.Tensor]) -> torch.Tensor | None:
                br_banks = [base_val.br_banks[k].clone() for k in range(n_fin)]
                cp_mod = None if cp_next is None else cp_next.clone()
                for b_idx, pert in pert_map.items():
                    if 0 <= b_idx < n_fin:
                        tb = br_banks[b_idx]
                        pt = pert[:, -1:] if (tb.shape[1] == 1 and pert.shape[1] > 1) else pert
                        if tb.shape != pt.shape:
                            return None
                        br_banks[b_idx] = tb + pt
                    elif b_idx == n_fin and cp_mod is not None:
                        pt = pert[:, -1:] if (cp_mod.shape[1] == 1 and pert.shape[1] > 1) else pert
                        if cp_mod.shape != pt.shape:
                            return None
                        cp_mod = cp_mod + pt
                    else:
                        return None
                return interp.interpret(
                    self.lst, x_val, start_site=next_site, br_init=(br_banks, cp_mod),
                    logits_only=True, prepared=self.prep,
                ).logits

            lg_sym = _eval_perts(sym_pert_by_bank)
            lg_mean = _eval_perts(mean_pert_by_bank)
            lg_perm = _eval_perts(ctrl_pert_by_bank)
            if lg_sym is None or lg_mean is None or lg_perm is None:
                return fail_dict
        else:
            if r_after.shape[1] != Tq:
                return fail_dict
            r_after_dev = r_after.to(device=self.device, dtype=self.dtype)
            lg_sym = self.run_from_residual(next_l, next_sub, r_after_dev + sym_pert_by_bank[0])
            lg_mean = self.run_from_residual(next_l, next_sub, r_after_dev + mean_pert_by_bank[0])
            lg_perm = self.run_from_residual(next_l, next_sub, r_after_dev + ctrl_pert_by_bank[0])

        sym_kl, sym_tail_kl, sym_r2 = self.metrics(lg_sym)
        sym_agree_drop = (
            float((lg_sym.argmax(-1) != self.base_preds_val).float().mean().item())
            if self.base_preds_val is not None
            else 0.0
        )
        mean_kl, mean_tail_kl, mean_r2 = self.metrics(lg_mean)
        perm_kl, perm_tail_kl, perm_r2 = self.metrics(lg_perm)
        return {
            "subspace_r2": r2_sub,
            "causal_kl": sym_kl,
            "causal_tail_kl": sym_tail_kl,
            "causal_r2": sym_r2,
            "agree_drop": sym_agree_drop,
            "mean_kl": mean_kl,
            "mean_tail_kl": mean_tail_kl,
            "mean_r2": mean_r2,
            "ctrl_kl": perm_kl,
            "ctrl_tail_kl": perm_tail_kl,
            "ctrl_r2": perm_r2,
            "used_prenorm": False,
            "used_curved": bool(use_curved),
            "bridge_extra_dof": 2 if use_curved else 0,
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
            self.last_feeder_agree_drop = 1.0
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
        self.last_feeder_agree_drop = (
            float((lg_ab.argmax(-1) != self.base_preds_val).float().mean().item())
            if self.base_preds_val is not None
            else 0.0
        )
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


def _analyze_discrete_indicator(
    s_val: np.ndarray,
    is_none: np.ndarray | None,
    z: np.ndarray,
    s_name: str,
    domain: int,
    *,
    min_r2: float = 0.85,
) -> tuple[Any, float, str] | None:
    """Derive `'none`-aware 1-DOF discrete indicator `(= s c)`, `(none? s)`, `(< s c)`, `(>= s c)`,
    or `(in? s (vec c1 c2))` on train `[:vs]`, verified via internal held-out `[:half] -> [half:]` R²."""
    has_split = (s_val.ndim == 2 and z.ndim == 2 and s_val.shape == z.shape and s_val.shape[0] >= 4)
    if has_split:
        half = max(1, s_val.shape[0] // 2)
        sf_tr = s_val[:half].reshape(-1).astype(np.float64)
        zf_tr = z[:half].reshape(-1).astype(np.float64)
        sf_ho = s_val[half:].reshape(-1).astype(np.float64)
        zf_ho = z[half:].reshape(-1).astype(np.float64)
        nf_tr = is_none[:half].reshape(-1).astype(bool) if (is_none is not None and bool(is_none.any())) else None
        nf_ho = is_none[half:].reshape(-1).astype(bool) if nf_tr is not None else None
    else:
        sf_tr = s_val.reshape(-1).astype(np.float64)
        zf_tr = z.reshape(-1).astype(np.float64)
        sf_ho, zf_ho = sf_tr, zf_tr
        nf_tr = is_none.reshape(-1).astype(bool) if (is_none is not None and bool(is_none.any())) else None
        nf_ho = nf_tr

    if float(np.var(zf_tr)) < 1e-10 or float(np.var(zf_ho)) < 1e-10:
        return None

    none_id = domain
    si_tr = np.clip(np.rint(sf_tr).astype(np.int64), 0, domain - 1)
    si_ho = np.clip(np.rint(sf_ho).astype(np.int64), 0, domain - 1)
    if nf_tr is not None:
        si_tr = np.where(nf_tr, none_id, si_tr)
        assert nf_ho is not None
        si_ho = np.where(nf_ho, none_id, si_ho)
    n_states = domain + (1 if nf_tr is not None else 0)
    counts = np.bincount(si_tr, minlength=n_states)
    sums = np.bincount(si_tr, weights=zf_tr, minlength=n_states)
    seen = np.flatnonzero(counts >= 2).tolist()
    if len(seen) < 2:
        return None
    means = np.where(counts > 0, sums / np.maximum(counts, 1), 0.0)
    mv = means[seen]
    hi, lo = float(mv.max()), float(mv.min())
    if hi - lo <= 1e-6:
        return None

    def _score_mask(m_tr: np.ndarray, m_ho: np.ndarray) -> tuple[float, float] | None:
        if not (m_tr.any() and (~m_tr).any()):
            return None
        hi_m = float(zf_tr[m_tr].mean())
        lo_m = float(zf_tr[~m_tr].mean())
        if abs(hi_m - lo_m) <= 1e-6:
            return None
        r2_t = _r2(zf_tr, np.where(m_tr, hi_m, lo_m))
        r2_h = _r2(zf_ho, np.where(m_ho, hi_m, lo_m))
        return (r2_t, r2_h)

    # Candidate 1-DOF indicators: single-class `(= s c)` / `(none? s)`, monotone cuts `(< s c)` / `(>= s c)`,
    # and bimodal midpoint split (including 2-element `(in? s (vec c1 c2))`).
    cands: list[tuple[int, Any, np.ndarray, np.ndarray]] = []
    # (a) Single-value `(= s c)` / `(none? s)` (priority 2 = simplest 1-DOF)
    for c0 in seen:
        ex0: Any = ["none?", s_name] if c0 == none_id else ["=", s_name, c0]
        cands.append((2, ex0, si_tr == c0, si_ho == c0))
    # (b) Threshold cuts `(< s c)` and `(>= s c)` over non-none values (priority 1 = 1-DOF)
    non_none_seen = [c for c in seen if c != none_id]
    if len(non_none_seen) >= 3:
        for th in non_none_seen[1:]:
            m_ge_tr = (si_tr >= th) & (si_tr != none_id)
            m_ge_ho = (si_ho >= th) & (si_ho != none_id)
            cands.append((1, [">=", s_name, th], m_ge_tr, m_ge_ho))
            m_lt_tr = (si_tr < th) & (si_tr != none_id)
            m_lt_ho = (si_ho < th) & (si_ho != none_id)
            cands.append((1, ["<", s_name, th], m_lt_tr, m_lt_ho))
    # (c) Bimodal midpoint split (catches `(<> s c)`, `(not (none? s))`, `(in? s (vec c1 c2))`)
    mid = 0.5 * (hi + lo)
    above = [c for c in seen if means[c] > mid]
    below = [c for c in seen if means[c] <= mid]
    if above and below:
        m_ab_tr = np.isin(si_tr, above)
        m_ab_ho = np.isin(si_ho, above)
        if len(below) == 1:
            c0 = below[0]
            ex_b: Any = ["not", ["none?", s_name]] if c0 == none_id else ["<>", s_name, c0]
            cands.append((2, ex_b, m_ab_tr, m_ab_ho))
        elif len(above) == 2 and none_id not in above and len(seen) >= 4:
            cands.append((0, ["in?", s_name, ["vec", above[0], above[1]]], m_ab_tr, m_ab_ho))
        elif len(below) == 2 and none_id not in below and len(seen) >= 4:
            cands.append((0, ["not", ["in?", s_name, ["vec", below[0], below[1]]]], m_ab_tr, m_ab_ho))

    # Select strictly on train half `[:half]`, THEN verify held-out `[half:] >= min_r2`!
    best_tr: tuple[tuple[float, int], Any, float] | None = None
    for prio, ex_c, m_tr, m_ho in cands:
        sc = _score_mask(m_tr, m_ho)
        if sc is None:
            continue
        r2_t, r2_h = sc
        if r2_t >= min_r2:
            key = (round(r2_t, 3), prio)
            if best_tr is None or key > best_tr[0]:
                best_tr = (key, ex_c, r2_h)
    if best_tr is not None and best_tr[2] >= min_r2:
        return (best_tr[1], best_tr[2], "bool")
    return None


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
