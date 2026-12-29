"""Core data structures, configuration, AST utilities, and math helpers for the unified decompiler."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import torch

from .. import shrdlu
from ..etaoin import asm
from ..shrdlu import opt as shrdlu_opt

EPS = asm.EPS

_collect_refs = shrdlu_opt._collect_free_refs


@dataclass
class DecompileConfig:
    """Unified, scale-invariant configuration for the circuit-centric iterative decompiler."""

    # --- Fidelity & causal gating ---
    max_causal_kl: float = 0.18               # max held-out KL(orig || patched) in nats (or 1 - R^2 for C=1)
    max_causal_tail_kl: float | None = None   # None -> auto ~5.56 * max_causal_kl (1.0 at 0.18)
    max_intermediate_tail_kl: float = 15.0    # relaxed tail KL for high-R^2 intermediate circuits feeding sharp unpeeled layers
    max_cum_kl: float | None = None           # None -> defaults to max_causal_kl (or kl_frac * H(p_orig))
    kl_frac: float | None = None              # optional dimensionless dial: max_cum_kl = kl_frac * H(p_orig)
    val_frac: float = 0.5                     # held-out validation split fraction for causal gating
    min_local_r2: float = 0.70                # minimum R^2_{M_down} for algebraic/continuous circuits (anti-FM1)
    min_sparse_r2: float = 0.55               # minimum R^2_{M_down} for sparse LM token/n-gram features
    min_ctrl_ratio: float = 2.0               # require ctrl_kl >= min_ctrl_ratio * causal_kl (when ctrl_kl is non-trivial)
    min_causal_agree: float = 0.94            # whole-program discrete agreement (or R^2 for C=1)
    strict_dof: bool = True                   # require expr_dof + bridge_dof < bank_dof (MDL)
    fold_macros: bool = True                  # fold shrdlu v4 macros before emitting final program

    # --- Circuit discovery (anti-FM3) ---
    frontier_known_frac: float = 0.75         # min RelP share from known Ledger streams to enter frontier
    read_var_frac: float = 0.08               # min read variance share to attribute a stream to a unit port
    merge_subspace_cos: float = 0.35          # M_down write-subspace cosine to merge cross-head/sublayer groups
    split_subspace_cos: float = 0.15          # M_down write-subspace cosine below which sub-head channels split
    active_eps: float = 1e-4                  # nonzero weight threshold for active units / DOF counting

    # --- Scale & iteration budgets ---
    max_rounds: int = 12                      # max frontier peeling rounds per decompile() call
    max_discrete_table: int = 64              # never materialize V x V tables or [B, T, V] logits above this
    max_set_tokens: int = 16                  # cap discrete token-set literal size
    max_bridge_features: int = 16             # hard cap on bridge feature width F (bans dense embed(d))
    trace_edges: bool = True                  # trace signed RelP unit edges via unit_graph.trace_listing
    min_relp_edge: float = 0.01               # minimum RelP edge share retained
    top_k_ov_units: int = 128                 # per-band RelP budget on large models
    top_k_mlp_units: int = 192
    top_k_qk_units: int = 64
    top_k_ctrl_units: int = 32
    top_k_qk_heads: int = 8
    top_k_btga_heads: int = 8
    chunk_size: int = 32                      # streaming chunk size for large B / GPU memory safety
    fit_rs_lens: bool = True                  # compute exact RelP-linearized S/R lenses
    simplify_first: bool = False              # optional pre-simplification on train split (Stage 0)
    simplify_max_kl: float | None = None
    simplify_max_tail_kl: float | None = None
    simplify_min_score: float = 0.985
    simplify_max_rounds: int = 2
    device: str | torch.device | None = None
    dtype: torch.dtype | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        kl = max(0.0, float(self.max_causal_kl))
        if self.max_causal_tail_kl is None:
            self.max_causal_tail_kl = round(kl * (1.0 / 0.18), 6) if kl > 0.0 else 0.0
        if self.max_cum_kl is None:
            self.max_cum_kl = kl
        if self.simplify_max_kl is None:
            self.simplify_max_kl = min(0.025, 0.15 * kl)
        if self.simplify_max_tail_kl is None:
            self.simplify_max_tail_kl = min(0.20, 0.20 * max(0.0, float(self.max_causal_tail_kl)))


@dataclass
class Stream:
    """One verified stream tracked in the Unified Typed Stream Ledger (shrdlu v4 types)."""

    name: str
    kind: str                                 # "real" | "bool" | "int" | "vec" | "dict"
    expr: Any                                 # canonical shrdlu v4 AST expression
    delta: np.ndarray                         # [B, T_or_1, d] float32 exact residual write
    sym: np.ndarray                           # [B, T_or_1] or [B, T_or_1, K] float64 symbolic value
    domain: int | None = None
    is_none: np.ndarray | None = None         # [B, T_or_1] bool mask when 'none is possible
    is_pos: bool = False
    is_pos_clock: bool = False
    layer: int = -1
    sublayer: str = "embed"
    bank: int = 0                             # Block AttnRes bank index (0 for embed/pos, 1 + l // K_br for layer l)
    units: list[str] = field(default_factory=list)
    write_dir: np.ndarray | None = None       # [d] float64 primary write direction
    notes: str = ""


@dataclass
class CircuitCandidate:
    """Pre-naming cooperating unit subgraph formed by graph + subspace discovery (anti-FM3)."""

    cid: str
    layer: int
    sublayer: str                             # "attn" | "mlp" | "router" | "coupled"
    mixer: str                                # "bgdn" | "btga" | "mlp" | "router"
    units: list[str]                          # writer unit names (e.g. "L0 OV 0.1", "L0 MLP 3", "L1 attn_router")
    dep_units: list[str] = field(default_factory=list)  # wired Q/K/ALPHA/BETA unit names
    heads: list[int] = field(default_factory=list)
    ov_channels: list[tuple[int, int]] = field(default_factory=list)   # (head, channel)
    mlp_units: list[int] = field(default_factory=list)
    poles: list[tuple[int, int]] = field(default_factory=list)         # (mlp_idx, +1 | -1)
    read_streams: list[str] = field(default_factory=list)
    port_reads: dict[str, list[tuple[str, float]]] = field(default_factory=dict)
    bank_dof: int = 0
    relp_score: float = 0.0
    bank: int = 0
    granularity: str = "circuit"              # "subhead" | "head" | "cross_head" | "mlp_bank" | "router"
    notes: str = ""


@dataclass
class SiteBridge:
    """Minimal linear projection injecting one committed symbolic stream into unpeeled downstream layers."""

    layer: int
    sublayer: str                             # "attn" | "mlp" | "output"
    feat_kind: str                            # "scalar" | "onehot" | "vec" | "tok_scalar"
    domain: int | None
    W: np.ndarray                             # [F, d] float32
    b: np.ndarray                             # [d] float32
    has_none: bool = False

    def dof(self) -> int:
        return int(self.W.shape[0])


@dataclass
class CommittedCircuit:
    """One causally verified, peeled circuit committed to DecompileState."""

    name: str
    kind: str                                 # v4 type: "real" | "bool" | "int" | "vec" | "dict"
    expr: Any
    units: list[str]
    dep_units: list[str] = field(default_factory=list)
    layer: int = -1
    sublayer: str = "attn"
    bank: int = 0
    domain: int | None = None
    is_pos: bool = False
    is_pos_clock: bool = False
    bank_dof: int = 1
    expr_dof: int = 1
    bridge_dof: int = 0
    local_r2: float = 1.0
    causal_kl: float = 0.0
    causal_tail_kl: float = 0.0
    ctrl_kl: float = 0.0
    bridges: list[SiteBridge] = field(default_factory=list)
    round_added: int = 0
    notes: str = ""
    score_expr: Any = None                    # optional direct v4 score-vec term (e.g. `(vote ...)` at LM scale)

    def to_provenance(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "layer": self.layer,
            "sublayer": self.sublayer,
            "units": list(self.units),
            "dep_units": list(self.dep_units),
            "bank_dof": int(self.bank_dof),
            "expr_dof": int(self.expr_dof),
            "bridge_dof": int(self.bridge_dof),
            "dof_ratio": round((self.expr_dof + self.bridge_dof) / max(1, self.bank_dof), 5),
            "subspace_r2": round(float(self.local_r2), 5),
            "causal_kl": round(float(self.causal_kl), 6),
            "causal_tail_kl": round(float(self.causal_tail_kl), 6),
            "control_kl": round(float(self.ctrl_kl), 6),
            "is_hole": False,
            "round_added": int(self.round_added),
            "notes": self.notes,
        }


@dataclass
class LiftProposal:
    """One unverified symbolic expression proposed by a physics lifter for a CircuitCandidate."""

    expr: Any
    kind: str                                 # "real" | "bool" | "int" | "vec" | "dict"
    domain: int | None = None
    is_pos: bool = False
    is_pos_clock: bool = False
    notes: str = ""
    score_expr: Any = None
    # Optional override of subset of candidate units (e.g., when a channel bank cleanly splits)
    units_override: list[str] | None = None
    dep_units_override: list[str] | None = None
    prefer_prenorm: bool = False
    feat_mode: str = "auto"                   # "auto" | "scalar" | "onehot" | "embed" | "clock" | "curve"


@dataclass
class DecompileResult:
    """Standalone shrdlu v4 program plus unit-circuit provenance, RelP edges, and verification metrics."""

    program: shrdlu.Program
    text: str
    provenance: list[dict[str, Any]]
    eval_agree: float | None
    hole_fraction: float
    stats: dict[str, Any]
    edges: list[dict[str, Any]] = field(default_factory=list)
    subcircuit_metrics: dict[str, Any] = field(default_factory=dict)
    rep_graph: dict[str, Any] = field(default_factory=dict)
    state: Any = None


# --- Pure AST, Math, and DOF Helpers -------------------------------------------------------------

def normalize_kind(kind: str) -> str:
    if kind in ("enum", "pos"):
        return "int"
    if kind == "logits":
        return "vec"
    return kind if kind in shrdlu.STREAM_TYPES else "real"


def round_clean(v: float, digits: int = 3) -> float | int:
    if not math.isfinite(v):
        return 0.0
    if abs(v - round(v)) < 1e-3:
        return int(round(v))
    r = round(float(v), digits)
    return 0.0 if abs(r) < 1e-9 else r


def nnz(arr: np.ndarray, eps: float = 1e-4) -> int:
    return int(np.count_nonzero(np.abs(arr) > eps))


def unit_dof(lst: asm.Listing, unit_name: str, eps: float = 1e-4) -> int:
    """Exact active parameter count (DOF) of one named etaoin unit."""
    parts = str(unit_name).rstrip("+-").split()
    if len(parts) < 2 or not parts[0].startswith("L"):
        return 0
    l = int(parts[0][1:])
    if l < 0 or l >= lst.n_layers:
        return 0
    ly = lst.layers[l]
    role = parts[1].upper()
    if role == "MLP" and len(parts) == 3:
        m = int(parts[2])
        if 0 <= m < ly.mlp.shape[0]:
            return nnz(ly.mlp[m], eps)
        return 0
    if role == "OV" and len(parts) == 3 and "." in parts[2]:
        h, c = (int(z) for z in parts[2].split(".", 1))
        dof = nnz(ly.ov[h, c], eps)
        if ly.v_conv is not None:
            dof += nnz(ly.v_conv[h, c], eps)
        return dof
    if role == "Q" and len(parts) == 3 and "." in parts[2]:
        h, c = (int(z) for z in parts[2].split(".", 1))
        dof = nnz(ly.q[h, c], eps) + nnz(ly.B[h, c], eps)
        if ly.q_conv is not None:
            dof += nnz(ly.q_conv[h, c], eps)
        if ly.gamma is not None:
            dof += 1
        return dof
    if role == "K" and len(parts) == 3 and "." in parts[2]:
        h, c = (int(z) for z in parts[2].split(".", 1))
        dof = nnz(ly.k[h, c], eps)
        if ly.k_conv is not None:
            dof += nnz(ly.k_conv[h, c], eps)
        return dof
    if role == "ALPHA" and len(parts) == 3:
        h = int(parts[2])
        return (nnz(ly.a_read[h], eps) if ly.a_read is not None else 0) + 2
    if role == "BETA" and len(parts) == 3:
        h = int(parts[2])
        return nnz(ly.b_read[h], eps) if ly.b_read is not None else 0
    if role in ("ATTN_ROUTER", "MLP_ROUTER", "ROUTER"):
        rt = ly.attn_router if "ATTN" in role else ly.mlp_router
        if rt is None:
            return 0
        return nnz(rt[0], eps) + nnz(rt[1], eps)
    return 0


def units_dof(lst: asm.Listing, units: list[str], dep_units: list[str] | None = None, eps: float = 1e-4) -> int:
    seen: set[str] = set()
    tot = 0
    for u in list(units) + list(dep_units or ()):
        base = str(u).rstrip("+-")
        if base in seen:
            continue
        seen.add(base)
        tot += unit_dof(lst, base, eps)
    return tot


def hole_expr(from_streams: list[str], out_type: Any) -> list[Any]:
    seen: set[str] = set()
    clean_from: list[str] = []
    for s in from_streams:
        if s and s != "one" and s not in seen:
            seen.add(s)
            clean_from.append(s)
    return ["?", ["from", *clean_from], ["type", out_type]]


def make_program(
    lst: asm.Listing,
    seq_len: int,
    body: list[Any],
    *,
    tokenizer: str | None = None,
    has_none_out: bool = False,
) -> shrdlu.Program:
    """Build a valid, arch-legal shrdlu v4 Program matching `lst`."""
    has_blocks = (
        lst.routing_block_size > 0
        and lst.n_layers > 0
        and lst.routing_block_size < lst.n_layers
        and (lst.n_layers % lst.routing_block_size == 0)
    )
    blocks = (lst.n_layers // lst.routing_block_size, lst.routing_block_size) if has_blocks else None
    if tokenizer is not None:
        return shrdlu.Program(
            arch=lst.arch,
            n=int(seq_len),
            vocab=None,
            out=None,
            readout=lst.readout,
            bidirectional=(lst.arch == "btga" and not lst.causal),
            ape=(lst.arch == "btga" and lst.pos_embed),
            blocks=blocks,
            tokenizer=tokenizer,
            out_kind="tokenizer",
            body=body,
        )
    if lst.out == 1:
        return shrdlu.Program(
            arch=lst.arch,
            n=int(seq_len),
            vocab=lst.vocab,
            out=None,
            readout=lst.readout,
            bidirectional=(lst.arch == "btga" and not lst.causal),
            ape=(lst.arch == "btga" and lst.pos_embed),
            blocks=blocks,
            out_kind="real",
            body=body,
        )
    out_none = bool(has_none_out and lst.out >= 2)
    return shrdlu.Program(
        arch=lst.arch,
        n=int(seq_len),
        vocab=lst.vocab,
        out=int(lst.out),
        readout=lst.readout,
        bidirectional=(lst.arch == "btga" and not lst.causal),
        ape=(lst.arch == "btga" and lst.pos_embed),
        blocks=blocks,
        out_kind="int_none" if out_none else "int",
        body=body,
    )


def expr_may_be_none(expr: Any, nullable_vars: set[str] | frozenset[str] | None = None) -> bool:
    nv = frozenset(nullable_vars or ())
    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if cur == "'none":
            return True
        if isinstance(cur, str):
            if cur in nv:
                return True
            continue
        if not isinstance(cur, list) or not cur:
            continue
        h = cur[0]
        if h in ("=", "<", "<=", ">", ">=", "<>", "=~", "<~", "not", "and", "or", "none?", "in?", "between?", "paired?"):
            continue
        if h == "if" and len(cur) == 4:
            stack.append(cur[2])
            stack.append(cur[3])
        elif h == "cond":
            for cl in cur[1:]:
                if isinstance(cl, list) and len(cl) == 2:
                    stack.append(cl[1])
        elif h == "case":
            for cl in cur[2:]:
                if isinstance(cl, list) and len(cl) == 2:
                    stack.append(cl[1])
        elif h in ("prev", "ref", "attend", "latch", "lookup", "lookup-last", "dict-lookup", "prev-same", "gather"):
            if len(cur) >= 2 and cur[-1] == "'none":
                return True
            for sub in cur[1:]:
                stack.append(sub)
        else:
            for sub in cur[1:]:
                stack.append(sub)
    return False


def tok_lit(
    tid: int,
    *,
    use_str: bool = False,
    decode_token: Any | None = None,
    encode_token: Any | None = None,
) -> Any:
    if use_str and decode_token is not None:
        return shrdlu.token_literal(int(tid), decode_token=decode_token, encode_token=encode_token)
    return int(tid)


def in_set_expr(
    var_expr: Any,
    tids: list[int],
    *,
    use_str: bool = False,
    decode_token: Any | None = None,
    encode_token: Any | None = None,
) -> Any:
    uniq = sorted({int(t) for t in tids})
    if not uniq:
        return False
    if len(uniq) == 1:
        return ["=", var_expr, tok_lit(uniq[0], use_str=use_str, decode_token=decode_token, encode_token=encode_token)]
    lits = [tok_lit(t, use_str=use_str, decode_token=decode_token, encode_token=encode_token) for t in uniq]
    return ["in?", var_expr, ["vec", *lits]]


def r2_1d(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.size < 2:
        return 0.0
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    ss_res = float(np.sum((yt - yp) ** 2))
    if ss_tot < 1e-12:
        return 1.0 if ss_res < 1e-12 else 0.0
    return 1.0 - ss_res / ss_tot


def r2_multi(Y_true: np.ndarray, Y_pred: np.ndarray, M_sqrt: np.ndarray | None = None) -> float:
    """R^2 in Euclidean or downstream-reader metric `M = M_sqrt^T @ M_sqrt`."""
    yt = np.asarray(Y_true, dtype=np.float64)
    yp = np.asarray(Y_pred, dtype=np.float64)
    if yt.ndim == 1:
        yt = yt[:, None]
        yp = yp[:, None]
    if yt.shape[0] < 2:
        return 0.0
    if M_sqrt is not None and yt.shape[-1] == M_sqrt.shape[-1]:
        yt = yt @ M_sqrt.T
        yp = yp @ M_sqrt.T
    mu = yt.mean(axis=0, keepdims=True)
    ss_tot = float(np.sum((yt - mu) ** 2))
    ss_res = float(np.sum((yt - yp) ** 2))
    if ss_tot < 1e-12:
        return 1.0 if ss_res < 1e-12 else 0.0
    return 1.0 - ss_res / ss_tot


def corr_1d(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    if af.size < 2:
        return 0.0
    af = af - af.mean()
    bf = bf - bf.mean()
    da = float(np.sqrt(np.sum(af * af)))
    db = float(np.sqrt(np.sum(bf * bf)))
    if da < 1e-12 or db < 1e-12:
        return 0.0
    return float(np.sum(af * bf) / (da * db))


def fit_linear_map(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    *,
    ridge: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit `Y ≈ X @ W + b` cleanly via regularized normal equations / lstsq. Returns `(W [F, d], b [d])`."""
    X = np.asarray(X_tr, dtype=np.float64)
    Y = np.asarray(Y_tr, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]
    N, F_dim = X.shape
    d = Y.shape[1]
    if N == 0 or F_dim == 0:
        return np.zeros((F_dim, d), dtype=np.float64), (Y.mean(axis=0) if N > 0 else np.zeros(d, dtype=np.float64))
    x_mu = X.mean(axis=0, keepdims=True)
    y_mu = Y.mean(axis=0, keepdims=True)
    Xc = X - x_mu
    Yc = Y - y_mu
    G = Xc.T @ Xc
    scale = max(float(np.trace(G)) / max(1, F_dim), 1.0)
    G_reg = G + (ridge * scale) * np.eye(F_dim, dtype=np.float64)
    try:
        W = np.linalg.solve(G_reg, Xc.T @ Yc)
    except np.linalg.LinAlgError:
        W, *_ = np.linalg.lstsq(Xc, Yc, rcond=None)
    b = (y_mu - x_mu @ W)[0]
    return W, b


def features_from_sym(
    sym: np.ndarray,
    kind: str,
    domain: int | None = None,
    is_none: np.ndarray | None = None,
    *,
    max_one_hot: int = 64,
    max_features: int = 64,
    feat_mode: str = "auto",
    embed_table: np.ndarray | None = None,
    is_pos: bool = False,
    force_has_none: bool | None = None,
    fit_slice: int | None = None,
) -> tuple[np.ndarray, str, int | None]:
    """Convert a symbolic value array `[B, T]` or `[B, T, K]` into linear bridge features `[B, T, F]`.

    Returns `(feats [B, T, F], feat_kind, eff_domain)`.
    When `fit_slice` is provided, inferred scale/domain/`has_none` statistics are computed strictly
    on `[:fit_slice]` to avoid train/val leakage.
    """
    arr = np.nan_to_num(np.asarray(sym, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    kind = normalize_kind(kind)
    arr_fit = arr[:fit_slice] if (fit_slice is not None and fit_slice > 0) else arr
    isn_fit = (
        is_none[:fit_slice]
        if (is_none is not None and fit_slice is not None and fit_slice > 0)
        else is_none
    )
    if force_has_none is not None:
        has_n = bool(force_has_none)
    else:
        has_n = isn_fit is not None and bool(np.any(isn_fit))
    isn_arr = is_none if is_none is not None else np.zeros(arr.shape[:2], dtype=bool)

    if feat_mode == "clock":
        scale = float(max(domain - 1, 1)) if (domain is not None and domain > 1) else max(float(arr_fit.max()) if arr_fit.size else 1.0, 1.0)
        u = arr / scale
        feats = np.stack([u, u * u, np.exp(-3.0 * np.clip(u, 0.0, 4.0))], axis=-1)
        return feats, "clock", domain
    if feat_mode == "curve":
        if domain is not None and domain > 1:
            u = arr / float(domain - 1)
            cols = [u, u * u, np.exp(-3.0 * np.clip(u, 0.0, 4.0))]
        else:
            cols = [arr, np.tanh(arr), arr / np.sqrt(1.0 + arr * arr)]
        if has_n:
            cols = [np.where(isn_arr, 0.0, c) for c in cols]
            cols.append(isn_arr.astype(np.float64))
        return np.stack(cols, axis=-1), "curve", domain
    if feat_mode == "scalar":
        if has_n:
            v_clean = np.where(isn_arr, 0.0, arr)
            return np.stack([v_clean, isn_arr.astype(np.float64)], axis=-1), "scalar", domain
        return arr[..., None], "scalar", domain
    if kind == "vec" and arr.ndim == 3:
        K = arr.shape[-1]
        if K > max_features:
            return arr[..., :max_features], "vec", max_features
        return arr, "vec", K
    if kind == "bool" and feat_mode != "onehot":
        f = (arr > 0.5).astype(np.float64)[..., None]
        return f, "scalar", 2
    if kind == "int" or feat_mode in ("onehot", "embed"):
        iv = np.rint(arr).astype(np.int64)
        iv_fit = np.rint(arr_fit).astype(np.int64)
        dom = domain
        if dom is None:
            valid_f = iv_fit[~isn_fit] if isn_fit is not None else iv_fit
            dom = int(valid_f.max()) + 1 if valid_f.size > 0 and valid_f.min() >= 0 else 0
        # Use frozen token embedding table ONLY for genuine non-positional token-domain streams
        # whose width fits within `max_features` (prevents bridge_width rejection on d > 16 and 1.6GB casts!)
        if (
            embed_table is not None
            and not is_pos
            and dom is not None
            and embed_table.ndim == 2
            and int(embed_table.shape[0]) == int(dom)
            and int(embed_table.shape[1]) + (1 if has_n else 0) <= max_features
            and (feat_mode == "embed" or (feat_mode == "auto" and dom > min(max_one_hot, max_features)))
        ):
            valid_m = ~isn_arr
            clipped = np.clip(iv, 0, dom - 1)
            ef = np.asarray(embed_table[clipped], dtype=np.float64)
            ef = np.where(valid_m[..., None], ef, 0.0)
            if has_n:
                ef = np.concatenate([ef, isn_arr.astype(np.float64)[..., None]], axis=-1)
            return ef, "embed", dom
        if dom is not None and 2 <= dom and (dom + (1 if has_n else 0)) <= min(max_one_hot, max_features):
            oh = np.zeros((*iv.shape, dom + (1 if has_n else 0)), dtype=np.float64)
            valid_m = ~isn_arr
            clipped = np.clip(iv, 0, dom - 1)
            idx_b, idx_t = np.nonzero(valid_m)
            oh[idx_b, idx_t, clipped[idx_b, idx_t]] = 1.0
            if has_n:
                nb, nt = np.nonzero(isn_arr)
                oh[nb, nt, dom] = 1.0
            return oh, "onehot", dom
        # Large or signed integer: 1D scalar + optional is_none indicator
        v_clean = np.where(isn_arr, 0.0, arr)
        if has_n:
            return np.stack([v_clean, isn_arr.astype(np.float64)], axis=-1), "scalar", dom
        return v_clean[..., None], "scalar", dom
    # Default: real scalar (+ optional is_none indicator)
    v_clean = np.where(isn_arr, 0.0, arr)
    if has_n:
        return np.stack([v_clean, isn_arr.astype(np.float64)], axis=-1), "scalar", None
    return v_clean[..., None], "scalar", None


def slice_env(
    env: dict[str, shrdlu.StreamVal],
    b_slice: slice,
) -> dict[str, shrdlu.StreamVal]:
    """Zero-copy batch slice of a `ledger_env` mapping so `eval_expr_in_env` keeps `use_env=True`."""
    out: dict[str, shrdlu.StreamVal] = {}
    for k, sv in env.items():
        out[k] = shrdlu.StreamVal(
            sv.data[b_slice],
            sv.kind,
            domain=sv.domain,
            is_none=(sv.is_none[b_slice] if sv.is_none is not None else None),
        )
    return out


def shift_array(arr: np.ndarray, lag: int, pad: float = 0.0) -> np.ndarray:
    if lag <= 0:
        return arr.copy()
    out = np.full_like(arr, pad)
    if lag < arr.shape[1]:
        out[:, lag:] = arr[:, :-lag]
    return out


def eval_expr_in_env(
    lst: asm.Listing,
    expr: Any,
    x: torch.Tensor,
    bindings: list[tuple[str, Any]],
    *,
    initial_env: dict[str, shrdlu.StreamVal] | None = None,
    tokenizer: str | None = None,
    encode_token: Any | None = None,
) -> shrdlu.StreamVal | None:
    """Safely evaluate one v4 expression against `x` and current ledger bindings/env."""
    try:
        seq_len = int(x.shape[1])
        B_x = int(x.shape[0])
        use_env = initial_env is not None
        if use_env:
            if bindings:
                refs: set[str] = set()
                _collect_refs(expr, refs)
                bnames = {nm for nm, _ in bindings}
                if not (refs & bnames).issubset(initial_env.keys()):
                    use_env = False
            if use_env:
                for sv_e in initial_env.values():
                    if int(sv_e.data.shape[0]) != B_x or int(sv_e.data.shape[1]) != seq_len:
                        use_env = False
                        break
        body: list[Any] = [] if use_env else [["define", nm, ex] for nm, ex in bindings]
        body.append(expr)
        prog = make_program(lst, seq_len, body, tokenizer=tokenizer)
        ev = shrdlu.eval_program(
            prog,
            x.detach().cpu(),
            encode_token=encode_token,
            vocab_size=lst.vocab,
            initial_env=(initial_env if use_env else None),
        )
        return ev.value
    except Exception:
        return None


def tensor_to_np(t: torch.Tensor, dtype: Any | None = None) -> np.ndarray:
    tc = t.detach()
    if tc.dtype == torch.bfloat16:
        tc = tc.float()
    arr = tc.cpu().numpy()
    return arr.astype(dtype) if dtype is not None else arr


def prune_dead_bindings(bindings: list[tuple[str, Any]], final_expr: Any) -> list[Any]:
    """Keep only bindings transitively referenced by `final_expr`, in topological order."""
    by_name = {nm: ex for nm, ex in bindings}
    needed: set[str] = set()
    stack: list[Any] = [final_expr]
    while stack:
        cur = stack.pop()
        refs: set[str] = set()
        _collect_refs(cur, refs)
        for r in refs:
            if r in by_name and r not in needed:
                needed.add(r)
                stack.append(by_name[r])
    body: list[Any] = [["define", nm, ex] for nm, ex in bindings if nm in needed]
    body.append(final_expr)
    return body
