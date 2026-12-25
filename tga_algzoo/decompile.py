"""Unified S/R/Ledger mechanistic circuit decompiler (`clean.etaoin -> shrdlu`, `docs/decompiler.md`).

Translates any simplified `etaoin` listing (`btga`, `hybrid`, or `bgdn`, including heterogeneous
`(H_l, D_l)` and `block-routing` models from tiny AlgZoo scale to full LMs) into a standalone
`shrdlu` circuit program + unit provenance + real RelP `unit_graph` circuit edges — with zero
candidate-menu search, zero head-as-primitive assumptions, and zero secret neural network weights:

1. **Stage 0 (Optional Simplification & Strict Split):** Optionally runs `simplify.simplify` on the
   train split `[:vs]` so the decompiler focuses on tracing simplified circuits; strictly separates
   derivation (`[:vs]`) from held-out causal verification (`[vs:]`).
2. **Stage 1 (Real RelP Unit Circuit Graph + Dual S/R Lenses):**
   - Traces real RelP unit importances and causal edges via `unit_graph.trace_listing` (direct
     residual push shares `k/q/a/b/v/gate/up/output`, bilinear `K -> Q` `B_h` wires, and first-order
     intra-head `Q/ALPHA/BETA -> OV` routing `feeds_ov`, respecting `block-routing` and unit budgets).
   - Fits dual RelP-linearized S-lens (`(tok V)`, `polar(S)` for writes) and R-lens (`(out C)`,
     `read_metric(R, Σ, W̄_Uᵀ W̄_U)` for reads) per sublayer (`lens.fit_rs_lenses`).
3. **Stage 2 (Unified S/R/Ledger Unit-Circuit Lifting):**
   - **Typed Stream Ledger** lifts closed-form algebraic & continuous circuits across layers
     (`fetch`, `gated-pool`, `rank~`, `shift`, `toggle`, `scan-group`, `kv-store`/`kv-get`, `latch`,
     `reset-count`, `step-index`, `accum`/`accum~`, bipolar SwiGLU `bin`/`cond`/`%`/`if`, `scale-temp`)
     and gates every circuit via subspace-targeted causal patching on `[vs:]`.
   - **Dual S/R-Lens Unit-Circuit Lifter** (reusing Stage 1's RelP graph + dual lenses) lifts
     sub-head & cross-head `bGDN` OV channels (`bigram`, `accum~`, `latch`), unrolled `bGDN` QK-slot
     `kv-get`, `bTGA` copy/suppress OV banks & `(Q_i, K_j, B_ij)` pair-credit `attend~` circuits,
     dual S/R-lens MLP poles (`S->S`, `S->R`, `R->R` draft refinement) hierarchically composed via
     real RelP `unit_graph` edges, superposition-resolved cooperative banks, and `scale-temp`.
4. **Stage 3 (Strict DOF Compression, Held-Out Causal Gates & Macro Folding):** Every lifted circuit
   must strictly compress DOF (`expr_dof < bank_dof`) and beat a freedom-matched control on `[vs:]`.
   Unexplained capacity stays honestly inside `(? ...)`. Emits standalone `.shrdlu` (zero hardware IDs).
"""

from __future__ import annotations

import copy
import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import asm, interp, lens, shrdlu, simplify as simp_mod, unit_graph
from .gdn_ops import causal_mask, fused_qkv_conv_silu_l2norm, gdn_decay, gdn_recurrence
from .runtime import resolve_eval_device_dtype

EPS = asm.EPS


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
    fold_macros: bool = True           # fold shrdlu macros before emitting final program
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
    max_set_tokens: int = 8            # cap token-class / target-set size (keeps DOF compressed & legible)
    min_wu_energy_frac: float = 0.15   # Parseval-normalized top-k logit energy fraction for S/R rules
    fit_rs_lens: bool = True           # compute exact RelP S-lens & R-lens
    verify_subcircuit: bool = True     # measure unit-level subcircuit faithfulness on held-out [vs:]
    eval_symbolic: bool = True         # execute pure symbolic .shrdlu via shrdlu.eval_program on [vs:]
    chunk_size: int = 32               # max mini-batch size for GPU RelP/ablation streaming on large B
    simplify_first: bool = True        # run mechanistic simplify.simplify before lifting (Stage 0)
    simplify_max_kl: float = 0.025     # auto-tightened to <= 0.005 when lst.out < 4096
    simplify_max_tail_kl: float = 0.20 # auto-tightened to <= 0.02 when lst.out < 4096
    simplify_min_score: float = 0.985  # scalar (out == 1) 1 - RMSE/sd floor for simplify
    simplify_max_rounds: int = 1
    device: str | torch.device | None = None
    dtype: torch.dtype | None = None
    seed: int = 0                      # deterministic permutation seed for freedom-matched controls


@dataclass
class LedgerStream:
    """One verified (or hole) stream tracked by the Stage 1 Stream Ledger."""

    name: str
    kind: str                          # real | bool | enum | pos | vec | logits
    expr: Any                          # canonical shrdlu S-expression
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
    is_pos_clock: bool = False
    layer: int = -1
    sublayer: str = "embed"
    notes: str = ""
    write_dir: np.ndarray | None = None  # optional [d] residual bridge direction for external committed reps
    external: bool = False               # True for already-committed peel circuits (register in stream_info, do not re-emit)


@dataclass
class DecompileResult:
    """Standalone `shrdlu` program plus unit-circuit provenance, real RelP `unit_graph` edges,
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
    """Derived attention kernel for one bTGA head."""

    expr: Any                          # shrdlu kernel expression (e.g. "uniform", ["select", ...])
    score_expr: Any | None
    kind: str                          # uniform | select | select~ | -select | -select~ | ema~ | hole
    anti: bool = False
    soft: bool = False
    temp: float = 1.0
    q_streams: list[str] = field(default_factory=list)
    k_streams: list[str] = field(default_factory=list)
    units: list[str] = field(default_factory=list)
    bank_dof: int = 0
    is_hole: bool = False
    notes: str = ""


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
    if sym.ndim == 3:
        feats = sym.astype(np.float64)
        if is_none is not None:
            feats = np.concatenate([feats, is_none.astype(np.float64)[..., None]], axis=-1)
        return feats
    if kind in ("enum", "pos") and domain is not None and domain >= 2:
        idx = np.clip(np.rint(sym).astype(np.int64), 0, domain - 1)
        if domain <= max_one_hot:
            oh = np.eye(domain, dtype=np.float64)[idx]
        elif embed_table is not None and embed_table.shape[0] >= domain:
            # LM-safe: project large-vocab IDs through their known embedding vectors (no V-wide one-hot!)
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
    """Evaluate a candidate shrdlu expression on batch `x` with current ledger bindings."""
    if initial_env is not None:
        body: list[Any] = [expr]
    else:
        body = [["define", nm, ex] for nm, ex in extra_bindings]
        body.append(expr)
    tok_id = tokenizer if isinstance(tokenizer, str) else getattr(tokenizer, "name_or_path", None)
    tok_obj = None if isinstance(tokenizer, str) else tokenizer
    prog = shrdlu.Program(
        arch=lst.arch,
        n=int(x.shape[1]),
        vocab=lst.vocab,
        out=lst.out,
        readout="all",
        causal=lst.causal,
        nope=(not lst.pos_embed),
        body=body,
        tokenizer=tok_id,
    )
    try:
        res = shrdlu.eval_program(
            prog, x, tokenizer=tok_obj, encode_token=encode_token, vocab_size=lst.out,
            initial_env=initial_env, skip_check=(initial_env is not None),
        )
        return res.value
    except (KeyError, ValueError, TypeError, IndexError, ZeroDivisionError):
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
            for j in range(N):
                if not visited[j] and sim[cur, j] >= cos_thresh:
                    visited[j] = True
                    stack.append(j)
        clusters.append(sorted(comp))
    return clusters


# --- Fast Subspace-Targeted Causal Patch Evaluator -----------------------------------------------

class _SubspacePatcher:
    """Fast resumed forward runner for Stage 4 subspace-targeted causal patching.

    Uses exact `interp.py` RMSNorm (`1/D` divisor when Q/K columns are compacted) and fp32
    `raw_b` promotion so patched forward passes match `asm.interpret` bit-for-bit.
    """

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
        self.base_logits_val = base_run.logits[self.val_start :].detach().to(torch.float64)
        self.base_probs_val = (
            F.softmax(self.base_logits_val, dim=-1) if lst.out > 1 else None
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

            # --- Attention / bGDN sublayer ---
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
                            # Exact `1.0 / D` RMSNorm divisor (matches `interp.py:710-718`!)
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

            # --- MLP sublayer ---
            if lst.mlp_dim and pl.mlp_alive and (l > start_layer or start_sublayer in ("attn", "mlp")):
                Ml = len(pl.live_mlp)
                gate, up = (norm(r) @ pl.W_mlp_gu_sub.T).split(Ml, dim=-1)
                r = r + (F.silu(gate) * up) @ pl.W_mlp_d_sub

        logits = norm(r) @ self.prep.reads.T
        return logits if lst.readout == "all" else logits[:, -1]

    def metrics(self, patched_logits: torch.Tensor) -> tuple[float, float, float | None]:
        """Return `(mean_kl_or_err, tail_kl_or_err, r2_or_none)` vs `base_logits_val`."""
        pl = patched_logits.detach().to(torch.float64)
        bl = self.base_logits_val
        if self.lst.out == 1:
            r2 = _r2(bl.cpu().numpy(), pl.cpu().numpy())
            err = max(0.0, 1.0 - r2)
            return err, err, r2
        log_p = F.log_softmax(bl, dim=-1)
        log_q = F.log_softmax(pl, dim=-1)
        kl_tok = (self.base_probs_val * (log_p - log_q)).sum(-1).clamp_min(0.0).reshape(-1)
        mean_kl = float(kl_tok.mean().item())
        k_top = max(1, int(math.ceil(0.01 * int(kl_tok.numel()))))
        tail_kl = float(kl_tok.topk(k_top).values.mean().item())
        return mean_kl, tail_kl, None

    def verify_bank_patch(
        self,
        l: int,
        sublayer: str,
        delta_bank: np.ndarray,
        Y_feats: np.ndarray,
        rng: np.random.Generator,
    ) -> dict[str, float]:
        """Stage 4: Subspace-targeted patch of `Y_feats` vs mean-ablate and joint-permuted control."""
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
        else:  # mlp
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

        Y_hat_va, _ = _fit_linear_proj(X_tr, Y_tr, X_va)
        r2_sub = _r2_multi(Y_va, Y_hat_va)
        if self.lst.readout == "last" and Tq > 1:
            r2_last = _r2_multi(
                delta_bank[vs:, -1:].astype(np.float64),
                Y_hat_va.reshape(B - vs, Tq, d)[:, -1:],
            )
            r2_sub = max(r2_sub, r2_last)
        delta_hat_val = torch.as_tensor(
            Y_hat_va.reshape(B - vs, Tq, d), device=self.device, dtype=self.dtype
        )
        delta_true_val = torch.as_tensor(delta_bank[vs:], device=self.device, dtype=self.dtype)

        # Superposition disentanglement when `pos` is already in the model (`pos_embed`) and a
        # batch-varying stream shares a tight subspace with a static per-position write `pos_mu`:
        # decide strictly on train split `[:vs]` (zero val peeking!) and subtract `pos_mu` from
        # BOTH symbolic and freedom-matched control targets so the causal gate tests the dynamic
        # stream without wiping out the already-known static `pos` carrier.
        pos_mu = delta_bank[:vs].mean(axis=0, keepdims=True)
        use_pos_decomp = False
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

        # 1. Symbolic patch in U_B
        lg_sym = _eval_delta(delta_hat_val)
        sym_kl, sym_tail_kl, sym_r2 = self.metrics(lg_sym)

        # 2. Mean-ablation control in U_B (mean over BOTH batch and position so pure-position clocks like step-index aren't no-ops!)
        global_mu = delta_bank[:vs].mean(axis=(0, 1), keepdims=True)
        delta_mean = torch.as_tensor(global_mu, device=self.device, dtype=self.dtype).expand_as(delta_true_val)
        lg_mean = _eval_delta(delta_mean)
        mean_kl, mean_tail_kl, mean_r2 = self.metrics(lg_mean)

        # 3. Freedom-matched control: joint `(batch, pos)` permutation of identical feature rank in U_B!
        # Permuting over all `N = B * Tq` flattened positions ensures position-only streams (like
        # `step-index` / `pos`) get a genuine shuffled control instead of a no-op batch permutation!
        perm_tr = rng.permutation(X_tr.shape[0])
        perm_va = rng.permutation(X_va.shape[0])
        if use_pos_decomp:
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
        }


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
    # A zero-variance read (e.g. a constant anchor Q reading a constant slot of `pos`) must stay `"one"`.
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
    # Combine variance share and real RelP share (giving causal RelP edges genuine tie-breaking power
    # when residual streams are superposed or correlated!)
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
    """Build a cumulative representation graph (`carry` vs `steer` edges + `inherent` vs `dependent` roots)
    by aggregating real signed RelP `unit_graph` edges across lifted circuits/representations."""
    steer_sides = {"q", "k", "B", "route", "a", "b"}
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

    # Aggregate real RelP edges between representations, separated by role (`carry` vs `steer`)!
    # Also bridge 2-hop steering paths `rep_A --(q/k/a/b)--> ctrl_unit --(B / route)--> OV(rep_B)`
    # so `rep_graph` captures genuine representation-to-representation `steer` edges!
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
    # Propagate 1 hop backward across `K --(B)--> Q` so `K` also reaches `Q`'s routed OV reps!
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
        elif src_r and side in ("q", "k", "a", "b") and dst_u in ctrl_to_targets:
            # Bridge `rep_A --(q/k/a/b)--> Q/K/ALPHA/BETA --(B/route)--> rep_B` as a `steer` edge!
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


# --- Stage 3 Geometry Analyzers (1D / 2D / Discrete Tables — Zero Search!) -----------------------

def _eval_simple_1d_pred(expr: Any, arr: np.ndarray) -> np.ndarray:
    """Evaluate a simple 1D predicate AST (`=`, `<>`, `<`, `<=`, `>`, `>=`, 3/4-arg) on `arr`."""
    if not isinstance(expr, list) or not expr:
        return arr.astype(np.float64)
    op = expr[0]
    if len(expr) == 4 and op in ("<", "<=", ">", ">="):
        lo, hi = float(expr[1]), float(expr[3])
        if op == "<":
            return ((arr > lo) & (arr < hi)).astype(np.float64)
        if op == "<=":
            return ((arr >= lo) & (arr <= hi)).astype(np.float64)
        if op == ">":
            return ((arr < lo) & (arr > hi)).astype(np.float64)
        return ((arr <= lo) & (arr >= hi)).astype(np.float64)
    if len(expr) == 3 and op in ("=", "<>", "<", "<=", ">", ">="):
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
        c0 = float(expr[1][2]) if (isinstance(expr[1], list) and expr[1][0] == "-") else 0.0
        return (arr - c0) ** 2
    if op == "abs" and len(expr) == 2:
        c0 = float(expr[1][2]) if (isinstance(expr[1], list) and expr[1][0] == "-") else 0.0
        return np.abs(arr - c0)
    return arr.astype(np.float64)


def _analyze_1d_curve(
    s_val: np.ndarray,
    z: np.ndarray,
    s_name: str,
    s_kind: str,
    s_domain: int | None,
) -> tuple[Any, float, str] | None:
    """Derive a clean 1D shrdlu expression `f(s)` directly from response geometry `(s_val, z)`."""
    sf = s_val.reshape(-1).astype(np.float64)
    zf = z.reshape(-1).astype(np.float64)
    if float(np.var(zf)) < 1e-10 or float(np.var(sf)) < 1e-10:
        return None

    # 1. Pure linear / identity (`R^2 > 0.96`)
    c_lin = _corr(sf, zf)
    if c_lin * c_lin > 0.96:
        return (s_name, c_lin * c_lin, s_kind)

    # 2. Discrete stream (`enum` / `pos` / `bool`): exact class table geometry
    if s_kind in ("enum", "pos", "bool") and s_domain is not None and 2 <= s_domain <= 32:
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
                            return (["<=", a_lo, s_name, a_hi], r2_bd, "bool")

    # 3. Continuous 1D curve geometry (sorted along s)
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
                    return (["<", lo, s_name, hi], r2_b, "bool")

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
    """Derive a clean 2-stream shrdlu expression `f(s1, s2)` directly from geometry."""
    a = s1.sym.reshape(-1).astype(np.float64)
    b = s2.sym.reshape(-1).astype(np.float64)
    zf = z.reshape(-1).astype(np.float64)
    if float(np.var(zf)) < 1e-10:
        return None

    # 1. Pure affine `c1*a + c2*b + c0`
    X_lin = np.stack([a, b, np.ones_like(a)], axis=1)
    coef, *_ = np.linalg.lstsq(X_lin, zf, rcond=None)
    r2_lin = _r2(zf, X_lin @ coef)
    if r2_lin > 0.96:
        c1, c2 = float(coef[0]), float(coef[1])
        if abs(c1) > 1e-4 and abs(c2) > 1e-4:
            ratio = c2 / c1
            if abs(ratio - 1.0) < 0.15:
                return (["+", s1.name, s2.name], r2_lin, "real")
            if abs(ratio + 1.0) < 0.15:
                return (["-", s1.name, s2.name], r2_lin, "real")
            return (["+", s1.name, ["*", s2.name, _round_clean(ratio)]], r2_lin, "real")

    # 2. Both boolean: read 2x2 truth table directly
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
            (0, 1, 1, 0): ["xor", s1.name, s2.name],
            (1, 0, 0, 1): ["not", ["xor", s1.name, s2.name]],
            (0, 0, 1, 0): ["and", s1.name, ["not", s2.name]],
            (0, 1, 0, 0): ["and", ["not", s1.name], s2.name],
        }
        if bits in table_map:
            pred_b = np.array([bits[(1 if xa else 0) * 2 + (1 if xb else 0)] for xa, xb in zip(ba, bb)], dtype=np.float64)
            r2_b = _corr(pred_b, zf) ** 2
            if r2_b > 0.90:
                return (table_map[bits], r2_b, "bool")

    # 3. Squared/abs difference and bilinear cross-term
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

    # 4. Piecewise-linear crease `(min s1 s2)` / `(max s1 s2)`
    r2_min = _corr(np.minimum(a, b), zf) ** 2
    r2_max = _corr(np.maximum(a, b), zf) ** 2
    if max(r2_min, r2_max) > 0.94 and max(r2_min, r2_max) > r2_lin + 0.05:
        if r2_min >= r2_max:
            return (["min", s1.name, s2.name], r2_min, "real")
        return (["max", s1.name, s2.name], r2_max, "real")

    # 5. Half-space comparison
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


def _derive_1d_bin_readout(s_val: np.ndarray, logits: np.ndarray, s_name: str, n_classes: int) -> tuple[Any, float] | None:
    """Derive `(bin s (c1 ... ck))` directly from contiguous class intervals along 1D stream `s`."""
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

    # Work on `s_eff = sf` (if increasing) or `-sf` (if decreasing) so class medians are always ascending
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
    # Strictly increasing check before np.digitize!
    if any(float(cuts[i]) >= float(cuts[i + 1]) for i in range(len(cuts) - 1)):
        return None
    b_idx = np.digitize(s_eff, cuts)
    agree = float((b_idx == preds).mean())
    if agree >= 0.95:
        return (["bin", expr_s, cuts], agree)
    return None


# --- Stage 3a: bTGA Bilinear Kernel Algebraic Factoring ------------------------------------------

def _factor_discrete_score_table(
    M: np.ndarray,
    counts: np.ndarray,
    u_name: str,
    v_name: str,
    u_kind: str,
    v_kind: str,
    n_seq: int,
) -> tuple[Any, float] | None:
    """Factor a `U x V` bilinear score table `M[a, b]` algebraically into a shrdlu score factor."""
    U, V = M.shape
    seen_rows = np.where(counts.sum(axis=1) > 0)[0]
    seen_cols = np.where(counts.sum(axis=0) > 0)[0]
    if len(seen_rows) < 1 or len(seen_cols) < 2:
        return None
    Ms = M[np.ix_(seen_rows, seen_cols)]
    span = float(Ms.max() - Ms.min())
    if span < 0.05:
        return None

    row_argmax = [int(seen_cols[int(np.argmax(M[r, seen_cols]))]) for r in seen_rows]
    row_argmin = [int(seen_cols[int(np.argmin(M[r, seen_cols]))]) for r in seen_rows]

    # 1. Constant column peak
    if len(set(row_argmax)) == 1 and len(seen_rows) >= 2:
        c0 = row_argmax[0]
        margins = [float(M[r, c0] - np.max([M[r, c] for c in seen_cols if c != c0])) for r in seen_rows]
        if float(np.median(margins)) > 0.25 * span:
            return (["=", ["key", v_name], c0], float(np.median(margins)))

    # 2. Bijective / permutation peak per row (derived directly from `r - pk` / `r + pk`!)
    if len(seen_rows) >= 2:
        margins = []
        for r, pk in zip(seen_rows, row_argmax):
            others = [M[r, c] for c in seen_cols if c != pk]
            margins.append(float(M[r, pk] - max(others)))
        med_margin = float(np.median(margins))
        if med_margin > 0.20 * span:
            if sum(1 for r, pk in zip(seen_rows, row_argmax) if pk == r) >= 0.9 * len(seen_rows):
                return (["=", u_name, ["key", v_name]], med_margin)
            if u_kind == "pos" and v_kind == "pos":
                if sum(1 for r, pk in zip(seen_rows, row_argmax) if pk == (n_seq - 1 - r)) >= 0.9 * len(seen_rows):
                    return (["=", ["-", ["-", "n", 1], u_name], ["key", v_name]], med_margin)
                # Direct shift derivation: median(r - pk) over valid rows
                diffs = [int(r - pk) for r, pk in zip(seen_rows, row_argmax) if r > pk]
                if diffs:
                    c_sh = int(round(float(np.median(diffs))))
                    if c_sh > 0:
                        elig = [(r, pk) for r, pk in zip(seen_rows, row_argmax) if r >= c_sh]
                        if len(elig) >= 2 and sum(1 for r, pk in elig if pk == r - c_sh) >= 0.9 * len(elig):
                            return (["=", ["-", u_name, c_sh], ["key", v_name]], med_margin)
                # Direct cyclic rotation derivation: `(pk - r) % n`
                rots = [(int(pk) - int(r)) % n_seq for r, pk in zip(seen_rows, row_argmax)]
                c_rot = max(set(rots), key=rots.count)
                if 0 < c_rot < n_seq and rots.count(c_rot) >= 0.9 * len(seen_rows):
                    return (["=", ["%", ["+", u_name, c_rot], "n"], ["key", v_name]], med_margin)

    # 3. Unique diagonal minimum `(<> u (key v))`
    if U == V and len(seen_rows) >= 2:
        if sum(1 for r, mn in zip(seen_rows, row_argmin) if mn == r) >= 0.9 * len(seen_rows):
            margins = [float(min(M[r, c] for c in seen_cols if c != r) - M[r, r]) for r in seen_rows]
            if float(np.median(margins)) > 0.25 * span:
                return (["<>", u_name, ["key", v_name]], float(np.median(margins)))

    # 4. Triangular / positional window mask (band width `w` read directly from high set Ω!)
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
            (["<", ["key", v_name], u_name], lambda r, c: c < r),
            (["<=", ["key", v_name], u_name], lambda r, c: c <= r),
            ([">", ["key", v_name], u_name], lambda r, c: c > r),
            ([">=", ["key", v_name], u_name], lambda r, c: c >= r),
        ):
            r2_p = _match_pred(fn)
            if r2_p > best_r2:
                best_op, best_r2 = expr_c, r2_p
        if u_kind == "pos" and v_kind == "pos":
            mid_v = 0.5 * (float(Ms.max()) + float(Ms.min()))
            hi_diffs = [r - c for r, c in seen_pairs if c <= r and M[r, c] > mid_v]
            if hi_diffs:
                w_est = int(max(hi_diffs))
                if 0 < w_est < n_seq - 1:
                    r2_w = _match_pred(lambda r, c, w=w_est: (r - w) <= c <= r)
                    if r2_w > best_r2:
                        best_op, best_r2 = ["<=", ["-", u_name, w_est], ["key", v_name], u_name], r2_w
        if best_op is not None and best_r2 > 0.85:
            return (best_op, span)

    # 5. Exponential positional decay `(ema~ lam)` on causal pairs c <= r
    if u_kind == "pos" and v_kind == "pos":
        dists = [float(r - c) for r, c in seen_pairs if c <= r]
        vals = [float(M[r, c]) for r, c in seen_pairs if c <= r]
        if len(dists) >= 4:
            da, va = np.array(dists), np.array(vals)
            if da.std() > 1e-6 and va.std() > 1e-6:
                slope, intercept = np.polyfit(da, va, 1)
                r2_e = _r2(va, slope * da + intercept)
                if r2_e > 0.94 and slope < -0.05:
                    return (["ema~", _round_clean(-slope)], span)

    # 6. Rank-1 & Rank-2 split-Q/K bilinear outer product `(steer q_pred k_pred)` (with peeling!)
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
            if u_res is not None and v_res is not None:
                return (["steer", u_res[0], v_res[0]], span)
    elif len(S_svd) >= 2 and float((S_svd[0] ** 2 + S_svd[1] ** 2) / tot_sv2) > 0.92:
        # Peel 2 orthogonal rank-1 split-Q/K steering factors `(+ (steer q1 k1) (steer q2 k2))`
        steers: list[Any] = []
        for rk in range(2):
            ur, vr = U_svd[:, rk], Vt_svd[rk]
            if np.max(np.abs(ur)) <= 1e-6 or np.max(np.abs(vr)) <= 1e-6:
                continue
            if ur[np.argmax(np.abs(ur))] < 0:
                ur, vr = -ur, -vr
            u_r = _analyze_1d_curve(seen_rows.astype(np.float64), ur, u_name, u_kind, U)
            v_r = _analyze_1d_curve(seen_cols.astype(np.float64), vr, v_name, v_kind, V)
            if u_r is not None and v_r is not None:
                steers.append(["steer", u_r[0], v_r[0]])
        if len(steers) == 2:
            return (["+", steers[0], steers[1]], span)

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
    """Stage 3a: Pair-credit-guided algebraic factoring of `bTGA` Q/K/B_h units on train split `[:vs]`."""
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
        return _KernelInfo(expr="uniform", score_expr=None, kind="uniform", units=qk_units, bank_dof=qk_dof)

    # Exact Goodfire-style centered pair credit on `[:vs]` when `Tq == T`: prune negligible-credit `(Q_i, K_j)` pairs!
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
                return _KernelInfo(expr="uniform", score_expr=None, kind="uniform", units=qk_units, bank_dof=qk_dof)

    # Attribute active Q (using query slice `nr_q`!) and K on train split `[:vs]`, fused with Stage 1 RelP edges!
    nr_q_tot = nr_total[:, -1:] if (Tq == 1 and nr_total.shape[1] > 1) else nr_total
    nr_q_map = {
        nm: (arr[:, -1:] if (Tq == 1 and arr.shape[1] > 1) else arr)
        for nm, arr in nr_by_stream.items()
    }
    q_attr = {
        i: (
            at[0][0]
            if (
                at := _attribute_unit_read(
                    f"L{l} Q {h}.{i}", ("q",), ly.q[h, i], nr_q_map, nr_q_tot,
                    in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
                )
            )
            else "one"
        )
        for i in active_q
    }
    k_attr = {
        j: (
            at[0][0]
            if (
                at := _attribute_unit_read(
                    f"L{l} K {h}.{j}", ("k",), ly.k[h, j], nr_by_stream, nr_total,
                    in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
                )
            )
            else "one"
        )
        for j in active_k
    }

    q_act = layer_cache["q"][:vs, :, h].detach().cpu().numpy().astype(np.float64)  # [vs, Tq, D]
    k_act = layer_cache["k"][:vs, :, h].detach().cpu().numpy().astype(np.float64)  # [vs, T, D]
    B_h = ly.B[h].astype(np.float64)
    inv_sqrt_D = 1.0 / math.sqrt(D)

    # Group active (i, j) wires by `(q_stream, k_stream)` and compute each `S_grp` via one vectorized matmul!
    q_by_s: dict[str, list[int]] = {}
    for i in active_q:
        q_by_s.setdefault(q_attr[i], []).append(i)
    k_by_s: dict[str, list[int]] = {}
    for j in active_k:
        k_by_s.setdefault(k_attr[j], []).append(j)

    factors: list[tuple[Any, np.ndarray, float]] = []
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
            # Vectorized bilinear score surface: `(q_sub @ B_sub) @ k_sub.T / sqrt(D)`
            q_sub = q_act[:, :, qi_list]  # [vs, Tq, Qs]
            k_sub = k_act[:, :, kj_list]  # [vs, T, Ks]
            S_grp = np.matmul(np.matmul(q_sub, B_sub), np.swapaxes(k_sub, -1, -2)) * inv_sqrt_D

            valid_vals = S_grp[valid_mask]
            dyn = float(np.quantile(valid_vals, 0.998) - np.quantile(valid_vals, 0.002))
            if dyn < 0.05:
                continue

            ks = ledger[ks_name]
            ks_sym_tr = ks.sym[:vs]
            var_over_q = float(np.var(S_grp, axis=1).mean()) if Tq > 1 else 0.0
            var_over_k = float(np.var(S_grp, axis=2).mean())

            # 1. Key-only score `(key f(v))`
            if qs_name == "one" or (Tq > 1 and var_over_q < 0.04 * max(var_over_k, 1e-12)):
                # Average only over valid query rows per key
                if lst.causal and Tq == T:
                    S_key = (S_grp * valid_mask).sum(axis=1) / np.maximum(valid_mask.sum(axis=1), 1)
                else:
                    S_key = S_grp.mean(axis=1)
                res_1d = _analyze_1d_curve(ks_sym_tr, S_key, ks_name, ks.kind, ks.domain)
                if res_1d is not None:
                    f_expr, _r2v, _fk = res_1d
                    if f_expr == ks_name:
                        sgn = _corr(ks_sym_tr, S_key)
                        fac = ["key", ks_name] if sgn >= 0 else ["-", ["key", ks_name]]
                    else:
                        ind = _eval_simple_1d_pred(f_expr, ks_sym_tr)
                        sgn = _corr(ind, S_key)
                        fac = ["key", f_expr] if sgn >= 0 else ["-", ["key", f_expr]]
                    factors.append((fac, S_grp, dyn))
                    used_k.add(ks_name)
                    continue
                if ks.kind == "real":
                    # RMSNorm-ed SiLU keys without a constant ballast channel have mild monotone
                    # saturation (`R^2 ~ 0.85..0.96`); let held-out causal gating decide fidelity.
                    c_lin = _corr(ks_sym_tr, S_key)
                    if c_lin * c_lin > 0.85:
                        fac = ["key", ks_name] if c_lin >= 0 else ["-", ["key", ks_name]]
                        factors.append((fac, S_grp, dyn))
                        used_k.add(ks_name)
                        continue
                if qs_name == "one":
                    # Never fall through with internal constant stream `"one"` into binary `(qs, ks)` rules.
                    return _KernelInfo(
                        expr=["?", ["in", ks_name]],
                        score_expr=None, kind="hole",
                        q_streams=sorted(set(q_attr.values()) - {"one"}),
                        k_streams=sorted(set(k_attr.values()) - {"one"}),
                        units=qk_units, bank_dof=qk_dof, is_hole=True,
                        notes=f"unfactored key-only score ({ks_name})",
                    )

            qs = ledger[qs_name]
            u_vals = qs.sym[:vs, -1:] if Tq == 1 else qs.sym[:vs]
            v_vals = ks_sym_tr

            # 2. Discrete x Discrete (small table OR LM-safe observed-pair equality!)
            if qs.kind in ("enum", "pos", "bool") and ks.kind in ("enum", "pos", "bool"):
                if (
                    qs.domain is not None and ks.domain is not None
                    and qs.domain <= cfg.max_discrete_table and ks.domain <= cfg.max_discrete_table
                ):
                    U_d, V_d = qs.domain, ks.domain
                    M = np.zeros((U_d, V_d), dtype=np.float64)
                    C_tab = np.zeros((U_d, V_d), dtype=np.int64)
                    ui = np.clip(np.rint(u_vals).astype(np.int64), 0, U_d - 1)
                    vi = np.clip(np.rint(v_vals).astype(np.int64), 0, V_d - 1)
                    ui_b = np.broadcast_to(ui[:, :, None], (B_tr, Tq, T))
                    vi_b = np.broadcast_to(vi[:, None, :], (B_tr, Tq, T))
                    np.add.at(M, (ui_b[valid_mask], vi_b[valid_mask]), S_grp[valid_mask])
                    np.add.at(C_tab, (ui_b[valid_mask], vi_b[valid_mask]), 1)
                    M = np.divide(M, np.maximum(C_tab, 1))
                    fac_res = _factor_discrete_score_table(M, C_tab, qs_name, ks_name, qs.kind, ks.kind, lst.n)
                    if fac_res is not None:
                        factors.append((fac_res[0], S_grp, dyn))
                        used_q.add(qs_name)
                        used_k.add(ks_name)
                        continue
                else:
                    # LM-scale (V > max_discrete_table): O(B * T^2) observed-pair equality test (0 V^2 memory!)
                    eq_mask = (np.rint(u_vals[:, :, None]) == np.rint(v_vals[:, None, :])) & valid_mask
                    neq_mask = (~eq_mask) & valid_mask
                    if eq_mask.sum() >= 5 and neq_mask.sum() >= 10:
                        r2_eq = _corr(eq_mask[valid_mask].astype(np.float64), S_grp[valid_mask]) ** 2
                        diff_m = float(S_grp[eq_mask].mean() - S_grp[neq_mask].mean())
                        if r2_eq > 0.70 or abs(diff_m) > 0.45 * dyn:
                            op = "=" if diff_m >= 0 else "<>"
                            factors.append(([op, qs_name, ["key", ks_name]], S_grp, dyn))
                            used_q.add(qs_name)
                            used_k.add(ks_name)
                            continue

            # 3. Continuous x Continuous bilinear surface: rotate to delta = v - u
            if qs.kind == "real" and ks.kind == "real":
                diff = v_vals[:, None, :] - u_vals[:, :, None]
                df, sf_v = diff[valid_mask], S_grp[valid_mask]
                c_mon = _corr(df, sf_v)
                c_eq = _corr(np.exp(-0.5 * (df**2)), sf_v)
                if c_eq * c_eq > 0.78 and c_eq * c_eq > c_mon * c_mon:
                    op = "=~" if c_eq > 0 else "<>~"
                    factors.append(([op, qs_name, ["key", ks_name]], S_grp, dyn))
                    used_q.add(qs_name)
                    used_k.add(ks_name)
                    continue
                if c_mon * c_mon > 0.78:
                    op = "<~" if c_mon > 0 else ">~"
                    factors.append(([op, qs_name, ["key", ks_name]], S_grp, dyn))
                    used_q.add(qs_name)
                    used_k.add(ks_name)
                    continue

            return _KernelInfo(
                expr=["?", ["in", *sorted({qs_name, ks_name} - {"one"})]],
                score_expr=None, kind="hole",
                q_streams=sorted(set(q_attr.values()) - {"one"}),
                k_streams=sorted(set(k_attr.values()) - {"one"}),
                units=qk_units, bank_dof=qk_dof, is_hole=True,
                notes=f"unfactored bilinear score ({qs_name}, {ks_name})",
            )

    if not factors:
        return _KernelInfo(
            expr=["?", ["in", *sorted((set(q_attr.values()) | set(k_attr.values())) - {"one"})]],
            score_expr=None, kind="hole",
            q_streams=sorted(set(q_attr.values()) - {"one"}),
            k_streams=sorted(set(k_attr.values()) - {"one"}),
            units=qk_units, bank_dof=qk_dof, is_hole=True,
            notes="non-uniform head with no factored score groups",
        )

    factors.sort(key=lambda t: -t[2])
    if len(factors) == 1:
        sc_expr = factors[0][0]
        if isinstance(sc_expr, list) and sc_expr[0] == "ema~":
            return _KernelInfo(
                expr=sc_expr, score_expr=None, kind="ema~", soft=True,
                q_streams=sorted(used_q), k_streams=sorted(used_k), units=qk_units, bank_dof=qk_dof,
            )
    elif len(factors) == 2:
        (f1, _s1, d1), (f2, _s2, d2) = factors
        is_pred1 = isinstance(f1, list) and f1[0] in ("=", "<>", "<", "<=", ">", ">=", "when", "steer")
        if is_pred1 and d1 > 1.5 * d2:
            sc_expr = ["where", f1, f2]
        else:
            sc_expr = ["lex", f1, f2] if d1 > 1.8 * d2 else ["+", f1, f2]
    else:
        sc_expr = ["lex", *[f[0] for f in factors]]

    # Compute hard vs soft & anti-pointer polarity strictly over VALID (unmasked) causal keys!
    S_raw = sum(f[1] for f in factors)
    S_masked_hi = np.where(valid_mask, S_raw, -1e9)
    s_max = S_masked_hi.max(axis=-1, keepdims=True)
    is_top = valid_mask & (S_raw >= (s_max - 0.15))
    top_mass = float((A_h * is_top).sum(axis=-1).mean())

    anti = False
    if isinstance(sc_expr, list) and sc_expr[0] == "-" and len(sc_expr) == 2:
        # Inner score is `-S_raw`; mask invalid future positions to -1e9 BEFORE taking max!
        neg_masked = np.where(valid_mask, -S_raw, -1e9)
        s_inner_max = neg_masked.max(axis=-1, keepdims=True)
        is_inner_max = valid_mask & ((-S_raw) >= (s_inner_max - 0.15))
        inner_max_mass = float((A_h * is_inner_max).sum(axis=-1).mean())
        eff_keys = float(np.exp(-np.sum(np.where(valid_mask, A_h * np.log(np.clip(A_h, 1e-12, 1.0)), 0.0), axis=-1)).mean())
        if inner_max_mass < 0.06 and eff_keys > 1.6:
            anti = True
            sc_expr = sc_expr[1]

    if anti:
        # Estimate temperature strictly over valid causal keys and compare actual TV distance
        # against hard `-select` vs soft `-select~` (avoids arbitrary `top_mass` threshold cliffs).
        temp_est = 1.0
        prefer_hard = top_mass < 0.55
        if isinstance(sc_expr, list) and len(sc_expr) == 2 and sc_expr[0] == "key" and isinstance(sc_expr[1], str) and sc_expr[1] in ledger:
            kv = ledger[sc_expr[1]].sym[:vs]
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
                    # Compare softmax(-kv / temp_est) vs hard non-argmax uniform distribution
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
                expr=["-select", sc_expr], score_expr=sc_expr, kind="-select", anti=True, soft=False,
                q_streams=sorted(used_q), k_streams=sorted(used_k), units=qk_units, bank_dof=qk_dof,
            )
        ex_k = ["-select~", sc_expr] if abs(float(temp_est) - 1.0) < 0.15 else ["-select~", sc_expr, temp_est]
        return _KernelInfo(
            expr=ex_k, score_expr=sc_expr, kind="-select~", anti=True, soft=True, temp=float(temp_est),
            q_streams=sorted(used_q), k_streams=sorted(used_k), units=qk_units, bank_dof=qk_dof,
        )

    if top_mass >= 0.84:
        return _KernelInfo(
            expr=["select", sc_expr], score_expr=sc_expr, kind="select", anti=False, soft=False,
            q_streams=sorted(used_q), k_streams=sorted(used_k), units=qk_units, bank_dof=qk_dof,
        )
    return _KernelInfo(
        expr=["select~", sc_expr], score_expr=sc_expr, kind="select~", anti=False, soft=True,
        q_streams=sorted(used_q), k_streams=sorted(used_k), units=qk_units, bank_dof=qk_dof,
    )


# --- Stage 3b: bGDN Pre-Gate Regime Lifting ------------------------------------------------------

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
) -> list[tuple[Any, str, int | None, list[int], str]]:
    """Stage 3b: Derive candidate `(expr, kind, domain, ov_cols, note)` circuits on train split `[:vs]`.

    Follows Invariant 5: lifts state regimes from pre-gate `o_h` first and factors OV sigmoid
    gates `w_g` separately.
    """
    D = ly.head_dim
    active_ov = [c for c in range(D) if np.linalg.norm(ly.ov[h, c, 2]) > cfg.active_eps]
    if not active_ov:
        return []

    alpha_h = layer_cache["alpha"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
    beta_h = layer_cache["beta"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
    o_h = layer_cache["o"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
    B_tr, Tq, _ = o_h.shape
    T = alpha_h.shape[1]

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
            return ["shift", lags[0], sname]
        if ck == "diff" and len(lags) == 2:
            a_e = sname if lags[0] == 0 else ["shift", lags[0], sname]
            b_e = sname if lags[1] == 0 else ["shift", lags[1], sname]
            return ["-", a_e, b_e]
        return sname

    # --- Regime 1: Stateless causal shift (`alpha ≈ 0` on majority of steps) ---
    if float(np.median(alpha_h)) < 0.08 or float(np.quantile(alpha_h, 0.90)) < 0.15:
        by_shift: dict[tuple[str, str, tuple[int, ...]], list[int]] = {}
        for c in active_ov:
            sn, ck, lags = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c], f"L{l} OV {h}.{c}", "v")
            if sn != "one" and ck in ("shift", "diff"):
                by_shift.setdefault((sn, ck, tuple(lags)), []).append(c)
        out: list[tuple[Any, str, int | None, list[int], str]] = []
        for (sn, ck, lags_t), cols in by_shift.items():
            st = ledger[sn]
            ex = wrap_lag(sn, ck, list(lags_t))
            out.append((ex, st.kind if ck == "shift" else "real", st.domain if ck == "shift" else None, cols, "bgdn stateless conv shift"))
        if out:
            return out

    # --- Regime 2: Negative-eigenvalue `toggle` / `scan-group` (`max(beta) > 1.25`) ---
    if float(np.quantile(beta_h, 0.95)) > 1.25:
        b_attr = _attribute_unit_read(
            f"L{l} BETA {h}", ("b",), ly.b_read[h], nr_by_stream, nr_total,
            in_edges_by_target, unit_to_stream, var_frac=cfg.read_var_frac, max_streams=1,
        )
        if b_attr:
            bs_name = b_attr[0][0]
            bs = ledger[bs_name]
            bs_sym = bs.sym[:vs]
            trig_res = _analyze_1d_curve(bs_sym, (beta_h > 1.2).astype(np.float64), bs_name, bs.kind, bs.domain)
            if trig_res is not None and trig_res[2] == "bool":
                trig_expr = trig_res[0]
                o_act = o_h[:, :, active_ov]
                flat_o = o_act.reshape(-1, len(active_ov))
                _, _, Vt = np.linalg.svd(flat_o - flat_o.mean(0), full_matrices=False)
                pc1 = (flat_o @ Vt[0]).reshape(B_tr, Tq)
                bindings = [(k, v.expr) for k, v in ledger.items() if k not in ("in", "x", "pos", "one") and not v.is_hole]
                sv_tog = _eval_expr_on_env(lst, ["toggle", trig_expr, "#f"], x_tr, bindings)
                if sv_tog is not None:
                    tog_v = sv_tog.data.cpu().numpy()
                    if Tq == 1:
                        tog_v = tog_v[:, -1:]
                    if _corr(pc1, tog_v) ** 2 > 0.85:
                        return [(["toggle", trig_expr, "#f"], "bool", 2, active_ov, "bgdn Householder toggle")]

            # 2b. Finite-group transition algebra check via mean per-token `T_g = α_g (I - β_g k_g k_g^T)`
            if bs.kind == "enum" and bs.domain is not None and 2 <= bs.domain <= 8:
                kh = layer_cache["k"][:vs, :, h].detach().cpu().numpy().astype(np.float64)
                G = bs.domain
                si = np.clip(np.rint(bs_sym).astype(np.int64), 0, G - 1)
                Ts: list[np.ndarray] = []
                for g in range(G):
                    mg = si == g
                    if mg.any():
                        kg = kh[mg]  # [N_g, D]
                        ag = alpha_h[mg]
                        bg = beta_h[mg]
                        # Mean operator E[α (I - β k k^T)]
                        kkT = np.einsum("n,ni,nj->ij", ag * bg, kg, kg) / max(1, kg.shape[0])
                        Ts.append(float(ag.mean()) * np.eye(D) - kkT)
                    else:
                        Ts.append(np.eye(D))
                # Distinguish abelian (`Z_G`) vs non-abelian (`S_3` for G=6, `D_4` for G=8) directly from commutators!
                max_comm = max(
                    float(np.linalg.norm(Ts[i] @ Ts[j] - Ts[j] @ Ts[i]))
                    for i in range(G) for j in range(i + 1, G)
                )
                g_op = ("s3-mul" if (G == 6 and max_comm > 0.15) else ("d4-mul" if (G == 8 and max_comm > 0.15) else f"z{G}-add"))
                bindings = [(k, v.expr) for k, v in ledger.items() if k not in ("in", "x", "pos", "one") and not v.is_hole]
                sv_g = _eval_expr_on_env(lst, ["scan-group", g_op, bs_name], x_tr, bindings)
                if sv_g is not None:
                    gv = sv_g.data.cpu().numpy()
                    if Tq == 1:
                        gv = gv[:, -1:]
                    g_oh = np.eye(G, dtype=np.float64)[np.clip(np.rint(gv).astype(np.int64), 0, G - 1)]
                    half = max(1, B_tr // 2)
                    Y_hat, _ = _fit_linear_proj(
                        g_oh[:half].reshape(-1, G),
                        o_h[:half, :, active_ov].reshape(-1, len(active_ov)),
                        g_oh[half:].reshape(-1, G),
                    )
                    if _r2_multi(o_h[half:, :, active_ov].reshape(-1, len(active_ov)), Y_hat) > 0.78:
                        return [(["scan-group", g_op, bs_name], "enum", G, active_ov, f"bgdn finite group {g_op}")]

    # --- Regime 3: Associative KV store (`kv-store` + `kv-get`) ---
    active_k = [j for j in range(D) if np.linalg.norm(ly.k[h, j]) > cfg.active_eps]
    active_q = [i for i in range(D) if np.linalg.norm(ly.q[h, i]) > cfg.active_eps]
    if len(active_k) >= 2 and len(active_q) >= 2 and float(np.quantile(beta_h, 0.95)) > 0.30:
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
            if ks.kind in ("enum", "pos") and qs.kind in ("enum", "pos") and ks.domain is not None and qs.domain is not None:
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
                else:
                    # LM-scale (V > max_discrete_table): O(B*T^2) observed matching-pair dot product test!
                    dots = np.matmul(qr_h, np.swapaxes(kh, -1, -2))  # [vs, Tq, T]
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
                    kv_results: list[tuple[Any, str, int | None, list[int], str]] = []
                    k_expr_base = wrap_lag(ks_n, k_ck, k_lags)
                    q_expr = wrap_lag(qs_n, q_ck, q_lags)
                    k_expr = k_expr_base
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
                    a_med = float(np.median(alpha_h))
                    for (vs_n, v_ck, v_lags_t), v_cols in by_vlag.items():
                        vs_s = ledger[vs_n]
                        v_expr = wrap_lag(vs_n, v_ck, list(v_lags_t))
                        store_expr = (
                            ["kv-store", k_expr, v_expr]
                            if a_med >= 0.94
                            else ["kv-store", k_expr, v_expr, _round_clean(a_med)]
                        )
                        kv_results.append((["kv-get", store_expr, q_expr, "'none"], vs_s.kind, vs_s.domain, v_cols, "bgdn associative kv-store"))
                    if kv_results:
                        return kv_results

    # --- Regime 4: Latches, Reset-Count, NoPE step-index & Accumulators (pre-gate `o_h`!) ---
    a_low = float(np.quantile(alpha_h, 0.10))
    a_high = float(np.quantile(alpha_h, 0.90))
    a_med = float(np.median(alpha_h))

    # 4a. Binary reset alpha (`latch` vs `reset-count`)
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
                    ex = [
                        "if", ["prefix-or", rst_expr],
                        ["accum", ["if", rst_expr, 0, 1], ["if", rst_expr, v_name, 0]],
                        "'none",
                    ]
                    # Check OV sigmoid gate across active_ov (with .any() guards!)
                    nr_q = nr_total[:, -1:] if (Tq == 1 and nr_total.shape[1] > 1) else nr_total
                    rst_q = is_rst[:, -1:] if (Tq == 1 and is_rst.shape[1] > 1) else is_rst
                    if rst_q.any() and (~rst_q).any():
                        g_all = np.stack([
                            1.0 / (1.0 + np.exp(-np.clip(nr_q @ ly.ov[h, c, 0].astype(np.float64), -40.0, 40.0)))
                            for c in active_ov
                        ], axis=-1)
                        if float(g_all[rst_q].mean()) < 0.15 and float(g_all[~rst_q].mean()) > 0.70:
                            return [(["if", ["not", rst_expr], ex, 0], vs_s.kind, vs_s.domain, active_ov, "bgdn gated hard latch")]
                    return [(ex, vs_s.kind, vs_s.domain, active_ov, "bgdn hard latch")]
                else:
                    bindings = [(k, v.expr) for k, v in ledger.items() if k not in ("in", "x", "pos", "one") and not v.is_hole]
                    rc_expr = ["accum", ["if", rst_expr, 0, 1], ["if", rst_expr, 0, 1]]
                    sv_rc = _eval_expr_on_env(lst, rc_expr, x_tr, bindings)
                    if sv_rc is not None:
                        rc_v = sv_rc.data.cpu().numpy()
                        if Tq == 1:
                            rc_v = rc_v[:, -1:]
                        rc_dom = int(lst.n) + 1
                        rc_oh = np.eye(rc_dom, dtype=np.float64)[np.clip(np.rint(rc_v).astype(np.int64), 0, rc_dom - 1)]
                        half = max(1, B_tr // 2)
                        Y_hat, _ = _fit_linear_proj(
                            rc_oh[:half].reshape(-1, rc_dom),
                            o_h[:half, :, active_ov].reshape(-1, len(active_ov)),
                            rc_oh[half:].reshape(-1, rc_dom),
                        )
                        if _r2_multi(o_h[half:, :, active_ov].reshape(-1, len(active_ov)), Y_hat) > 0.72:
                            return [(rc_expr, "enum", rc_dom, active_ov, "bgdn reset-count")]

    # 4b. NoPE position clock `(step-index)` from pre-gate `o_h`
    if (not lst.pos_embed) and "pos" not in ledger and Tq == T and T >= 2:
        o_sub = o_h[:, :, active_ov]
        pos_means = o_sub.mean(axis=0, keepdims=True)
        var_pos = float(np.var(pos_means))
        var_resid = float(np.mean((o_sub - pos_means) ** 2))
        if var_pos > 1e-8 and var_pos / (var_pos + var_resid) > 0.80:
            half = max(1, B_tr // 2)
            pos_idx = np.broadcast_to(np.arange(T)[None, :], (B_tr, T))
            centroids = o_sub[:half].mean(axis=0)
            dists = np.sum((o_sub[half:, :, None, :] - centroids[None, None, :, :]) ** 2, axis=-1)
            pos_acc = float((dists.argmin(-1) == pos_idx[half:]).mean())
            if pos_acc >= 0.85:
                return [(["-", ["accum", 1, 1], 1], "pos", T, active_ov, f"bgdn NoPE step-index (probe={pos_acc:.2f})")]

    # 4c. Constant-decay / prefix-sum accumulator derived directly from `w_v`!
    if float(np.std(alpha_h)) < 0.12 and a_med > 0.15:
        v_votes: dict[str, float] = {}
        for c in active_ov:
            sn, _, _ = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c])
            if sn != "one":
                v_votes[sn] = v_votes.get(sn, 0.0) + float(np.linalg.norm(ly.ov[h, c, 1]))
        if v_votes:
            v_name = max(v_votes, key=v_votes.get)
            vs_s = ledger[v_name]
            dec = 1 if a_med >= 0.95 else _round_clean(a_med)
            op = "accum" if dec == 1 else "accum~"
            if vs_s.kind in ("real", "bool"):
                return [([op, dec, v_name], "real", None, active_ov, f"bgdn {op}")]
            # Discrete `v_name`: read `w_v` directly on `nr_total` to derive the scalar integrand!
            c0 = max(active_ov, key=lambda c: float(np.linalg.norm(ly.ov[h, c, 1])))
            v_proj = nr_total @ ly.ov[h, c0, 1].astype(np.float64)
            v_1d = _analyze_1d_curve(vs_s.sym[:vs], v_proj, v_name, vs_s.kind, vs_s.domain)
            if v_1d is not None and v_1d[2] == "bool":
                # Check if opposite-signed balance (`+1 / -1`) vs 0/1 count by mean sign of v_proj on classes
                ind = _eval_simple_1d_pred(v_1d[0], vs_s.sym[:vs])
                m1 = float(v_proj[ind > 0.5].mean()) if (ind > 0.5).any() else 0.0
                m0 = float(v_proj[ind <= 0.5].mean()) if (ind <= 0.5).any() else 0.0
                if m1 * m0 < 0 and abs(m1 + m0) < 0.3 * max(abs(m1), abs(m0), 1e-6):
                    return [([op, dec, ["if", v_1d[0], 1, -1]], "real", None, active_ov, f"bgdn signed {op}")]
                return [([op, dec, v_1d[0]], "real", None, active_ov, f"bgdn predicate {op}")]

    return []


# --- Stage 3c: bTGA OV Grouping & Typing ---------------------------------------------------------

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
) -> tuple[list[dict[str, Any]], list[tuple[int, int]]]:
    """Stage 3c: Group active bTGA OV units across & inside heads on train split `[:vs]`."""
    H, D, d = ly.heads, ly.head_dim, lst.d
    o_all = layer_cache["o"][:vs].detach().cpu().numpy().astype(np.float64)
    ov_all = layer_cache["ov"][:vs].detach().cpu().numpy().astype(np.float64)
    B_tr, Tq = o_all.shape[0], o_all.shape[1]

    nr_q = nr_total[:, -1:] if (Tq == 1 and nr_total.shape[1] > 1) else nr_total
    nr_q_map = {k: (v[:, -1:] if Tq == 1 and v.shape[1] > 1 else v) for k, v in nr_by_stream.items()}
    ejected: list[tuple[int, int]] = []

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
            k_sig = shrdlu.format_expr(ki.expr)
            by_kernel.setdefault(k_sig, []).append((h, c, ki))

    banks: list[dict[str, Any]] = []
    for _k_sig, items in by_kernel.items():
        ki = items[0][2]
        if ki.is_hole:
            banks.append({
                "kind": "hole",
                "expr": ["?", ["in", *sorted(set(ki.q_streams + ki.k_streams))]],
                "ov_units": [(h, c) for h, c, _ in items],
                "kernel": ki,
                "note": ki.notes,
            })
            continue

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
            if float(np.std(g_act)) < 0.08 and float(np.mean(g_act)) > 0.50:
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
                "expr": ["?", ["in", *sorted(set(ki.q_streams + ki.k_streams))]],
                "ov_units": unattr_units,
                "kernel": ki,
                "note": "unattributed OV units",
            })

        # --- 1. Open-gated units: group by v_stream (preserve simplex bundles!) ---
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
            Wo_bank = np.stack([ly.ov[h, c, 2].astype(np.float64) for h, c in ulist], axis=0)
            svs = np.linalg.svd(Wo_bank, compute_uv=False)
            eff_rank = int(np.sum(svs > 0.05 * max(float(svs[0]), 1e-12)))

            if ki.kind == "uniform" and vs_s.kind in ("enum", "pos") and vs_s.domain is not None and vs_s.domain <= cfg.max_discrete_table:
                if eff_rank >= 2:
                    banks.append({
                        "kind": "vec", "domain": vs_s.domain,
                        "expr": ["fetch", "uniform", ["one-hot", vn]],
                        "ov_units": ulist, "kernel": ki, "note": "btga uniform vec mean",
                    })
                    continue

            # Rank-1 value function check `f(vn)` (works for both uniform and non-uniform kernels!)
            if eff_rank == 1 and vs_s.kind in ("enum", "pos", "real") and len(ulist) == 1:
                h0, c0 = ulist[0]
                v_proj = nr_total @ ly.ov[h0, c0, 1].astype(np.float64)
                res_v = _analyze_1d_curve(vs_s.sym[:vs], v_proj, vn, vs_s.kind, vs_s.domain)
                if res_v is not None and res_v[0] != vn:
                    banks.append({
                        "kind": "real" if ki.kind == "uniform" else res_v[2],
                        "domain": None if ki.kind == "uniform" else (2 if res_v[2] == "bool" else vs_s.domain),
                        "expr": ["fetch", ki.expr, res_v[0]],
                        "ov_units": ulist, "kernel": ki, "note": "btga scalar predicate fetch",
                    })
                    continue

            # Destructive write check `(- vn (fetch K vn))`
            u_flat = [h * D + c for h, c in ulist]
            delta_b = ov_all[:, :, u_flat] @ Wo_bank
            vn_delta = vs_s.delta[:vs, -1:] if (Tq == 1 and vs_s.delta.shape[1] > 1) else vs_s.delta[:vs]
            if _corr(delta_b, -vn_delta) > 0.65 and ki.kind in ("uniform", "select~", "ema~"):
                banks.append({
                    "kind": vs_s.kind, "domain": vs_s.domain,
                    "expr": ["-", vn, ["fetch", ki.expr, vn]],
                    "ov_units": ulist, "kernel": ki, "note": "btga destructive write",
                })
                continue

            banks.append({
                "kind": vs_s.kind, "domain": vs_s.domain,
                "expr": ["fetch", ki.expr, vn],
                "ov_units": ulist, "kernel": ki, "note": f"btga open fetch ({ki.kind})",
            })

        # --- 2. Gated units: group by `(g_stream, v_stream)` ---
        by_gv: dict[tuple[str, str], list[tuple[int, int, np.ndarray]]] = {}
        for h, c, gn, vn, ga in gated_units:
            by_gv.setdefault((gn, vn), []).append((h, c, ga))

        for (gn, vn), gulist in by_gv.items():
            gs, vs_s = ledger[gn], ledger[vn]
            ulist = [(h, c) for h, c, _ in gulist]

            # 2a. Disjoint discrete partition gate -> `(gated-pool K gn (lambda (_c) (= gn _c)))`
            # Verify that gates actually partition `gn` (each unit peaks on a distinct class, low overlap)!
            if gs.kind in ("enum", "pos") and gs.domain is not None and gn == vn and len(gulist) >= 2 and gs.domain <= 32:
                g_stack = np.stack([ga for _, _, ga in gulist], axis=-1)  # [vs, Tq, U]
                gs_q = gs.sym[:vs, -1:] if (Tq == 1 and gs.sym.shape[1] > 1) else gs.sym[:vs]
                gi = np.clip(np.rint(gs_q).astype(np.int64), 0, gs.domain - 1)
                peaks = [int(np.argmax([float(g_stack[gi == k, u].mean()) if (gi == k).any() else -1.0 for k in range(gs.domain)])) for u in range(len(gulist))]
                g_sum = g_stack.sum(axis=-1)
                is_partition = len(set(peaks)) >= 2 and float(np.std(g_sum)) < 0.35 and float(np.mean(g_sum)) > 0.5
                if is_partition:
                    banks.append({
                        "kind": "real", "domain": None,
                        "expr": ["gated-pool", ki.expr, gn, ["lambda", ["_c"], ["=", gn, "_c"]]],
                        "ov_units": ulist, "kernel": ki, "note": "btga disjoint gated-pool",
                    })
                    continue

            # 2b. Staggered continuous `x`-gate -> `(rank~ x)`
            if gs.kind == "real" and len(gulist) >= 3:
                u_flat = [h * D + c for h, c in ulist]
                Wo_b = np.stack([ly.ov[h, c, 2].astype(np.float64) for h, c in ulist], axis=0)
                delta_b = ov_all[:, :, u_flat] @ Wo_b
                flat_d = delta_b.reshape(-1, d)
                _, _, Vt = np.linalg.svd(flat_d - flat_d.mean(0), full_matrices=False)
                pc1 = (flat_d @ Vt[0]).reshape(B_tr, Tq)
                gv = gs.sym[:vs]
                rk = (gv[:, None, :] > gv[:, :, None]).sum(axis=-1).astype(np.float64)
                if Tq == 1:
                    rk = rk[:, -1:]
                if _corr(pc1, rk) ** 2 > 0.85:
                    banks.append({
                        "kind": "real", "domain": None, "expr": ["rank~", gn],
                        "ov_units": ulist, "kernel": ki, "note": "btga staggered rank~",
                    })
                    continue

            # 2c. Cluster gated units by gate activation correlation (prevents mixing distinct predicates!)
            g_vecs = np.stack([ga.reshape(-1) for _, _, ga in gulist], axis=0)
            g_clusters = _cluster_by_write_dir(g_vecs - g_vecs.mean(axis=-1, keepdims=True), cos_thresh=0.80)
            gs_q = gs.sym[:vs, -1:] if (Tq == 1 and gs.sym.shape[1] > 1) else gs.sym[:vs]
            for cl in g_clusters:
                sub_u = [ulist[idx] for idx in cl]
                g0 = gulist[cl[0]][2]
                g_pred = _analyze_1d_curve(gs_q, g0, gn, gs.kind, gs.domain)
                if g_pred is not None and g_pred[2] == "bool":
                    wrap_op = "at" if gs.kind == "pos" else "if"
                    ex = [wrap_op, g_pred[0], ["fetch", ki.expr, vn]] if wrap_op == "at" else ["if", g_pred[0], ["fetch", ki.expr, vn], 0]
                    banks.append({
                        "kind": vs_s.kind, "domain": vs_s.domain, "expr": ex,
                        "ov_units": sub_u, "kernel": ki, "note": f"btga {wrap_op}-gated fetch",
                    })
                elif gs.kind == "real" and vs_s.kind == "real":
                    banks.append({
                        "kind": "real", "domain": None, "expr": ["*", gn, ["fetch", ki.expr, vn]],
                        "ov_units": sub_u, "kernel": ki, "note": "btga bilinear product",
                    })
                else:
                    banks.append({
                        "kind": "hole", "expr": ["?", ["in", *sorted({gn, vn})]],
                        "ov_units": sub_u, "kernel": ki, "note": f"unfactored gated OV ({gn}, {vn})",
                    })

    return banks, ejected


# --- Stage 3d: MLP Pole-Splitting, Write-Subspace Clustering & Local Derivation ------------------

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
    """Derive local circuit banks from pre-attributed unit poles/writes (used for both MLP and ejected OV).

    Returns `(circuit_banks, null_temp_items)`.
    """
    d = lst.d
    C = lst.out
    null_temp: list[dict[str, Any]] = []
    by_reads: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    unattr: list[dict[str, Any]] = []

    for it in items_raw:
        # Final-layer W_U-null-space temperature check (works at ANY C, including C = 50k >> d!)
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

        # Never silently drop unattributed active units — emit honest hole (or dead if zero variance)!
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
                "expr": ["?", ["in"], ["out", 1]],
                "read_streams": [],
                "units": list(dict.fromkeys(it["unit"].rstrip("+-") for it in unattr)),
                "delta": delta_u,
                "dof": sum(it["dof"] for it in unattr),
                "note": "unattributed local units",
            })

    # Cluster each `(read_streams)` group by write-direction subspace so orthogonal circuits
    # and bipolar `+up`/`-up` poles writing to distinct directions do NOT collapse back together!
    # Exception: keep a single-stream bank together when expanding a compressed discrete stream
    # (e.g. 2D bGDN `step-index` -> 8D one-hot `pos`), verified by invertibility below.
    for r_streams, grp_items in by_reads.items():
        wd_mat = np.stack([it["wd"] for it in grp_items], axis=0)
        is_compressed_expand = (
            len(r_streams) == 1
            and ledger[r_streams[0]].kind in ("enum", "pos")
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
            delta_b = sum(it["write"] for it in sub_items)  # [B, Tq, d] float64
            delta_tr = delta_b[:vs]
            B_tr, Tq, _ = delta_tr.shape
            units = list(dict.fromkeys(it["unit"].rstrip("+-") for it in sub_items))
            bank_dof = sum(it["dof"] for it in sub_items)
            if float(np.var(delta_tr)) < 1e-10:
                banks.append({
                    "kind": "hole", "expr": ["?", ["in", *r_streams], ["out", 1]],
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
            # --- Case 1: Single input stream `s1` ---
            if len(r_streams) == 1:
                s1 = ledger[r_streams[0]]
                sq1 = sym_tr(s1)

                # 1a. `vec` stream -> `argmax-vec` / `argmin-vec` (small-C only)
                if s1.kind == "vec" and C <= cfg.max_discrete_table and sq1.ndim == 3 and sq1.shape[-1] == C:
                    lg_b = delta_tr @ W_U.T
                    if float((lg_b.argmax(-1) == sq1.argmax(-1)).mean()) >= 0.95:
                        banks.append({
                            "kind": "logits", "domain": C, "expr": ["argmax-vec", s1.name],
                            "read_streams": list(r_streams), "units": units, "delta": delta_b,
                            "dof": bank_dof, "note": "mlp argmax-vec",
                        })
                        derived = True
                    elif float((lg_b.argmax(-1) == sq1.argmin(-1)).mean()) >= 0.95:
                        banks.append({
                            "kind": "logits", "domain": C, "expr": ["argmin-vec", s1.name],
                            "read_streams": list(r_streams), "units": units, "delta": delta_b,
                            "dof": bank_dof, "note": "mlp argmin-vec",
                        })
                        derived = True

                # 1b. 1D -> C-class `bin` readout (check BEFORE identity re-encoding!)
                if not derived and is_final_layer and s1.kind in ("real", "enum", "pos") and 3 <= C <= cfg.max_discrete_table:
                    lg_b = delta_tr @ W_U.T
                    bin_res = _derive_1d_bin_readout(sq1, lg_b, s1.name, C)
                    if bin_res is not None:
                        banks.append({
                            "kind": "enum", "domain": C, "expr": bin_res[0],
                            "read_streams": list(r_streams), "units": units, "delta": delta_b,
                            "dof": bank_dof, "note": f"mlp 1D bin readout (agree={bin_res[1]:.3f})",
                        })
                        derived = True

                # 1c. 1D scalar response geometry (step, bump, sq, abs, discrete indicator)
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

                # 1d. Invertible identity re-encoding / readout cleanup of discrete `s1`:
                # Require held-out linear probe `delta_b -> s1` to recover `s1` (NOT `one_hot(s1) -> delta_b`,
                # which would falsely match arbitrary/random lookup functions of `s1`!)
                if not derived and s1.kind in ("enum", "pos") and s1.domain is not None and 2 <= s1.domain <= 32:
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
                        # Invertibility test on compressed-stream expansion (`delta_b -> one_hot(s1)`):
                        # Only applies when `s1` was compressed (`subspace_dim < domain - 1`), so a random
                        # MLP on uncompressed `tok` NEVER matches!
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
                # 2a. `vec` + `pos` -> `cumsum-vec` sort
                for v_cand, p_cand in ((s1, s2), (s2, s1)):
                    if v_cand.kind == "vec" and p_cand.kind == "pos" and v_cand.domain is not None and v_cand.domain == C <= cfg.max_discrete_table:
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
                                [["<", p_cand.name, ["*", ["vec-ref", "_cdf", k], "n"]], k]
                                for k in range(C - 1)
                            ]
                            clauses.append(["else", C - 1])
                            banks.append({
                                "kind": "enum", "domain": C,
                                "expr": ["let", [["_cdf", ["cumsum-vec", v_cand.name]]], ["cond", *clauses]],
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": "mlp cumsum-vec sort",
                            })
                            derived = True
                            break

                # 2b. Fourier modular addition `(% (+ s1 s2) p)` verified by sample-based 2D diagonal harmonics
                # (works cleanly even when `B < p^2`, e.g. `p = 17` with `vs = 128` samples!)
                if (
                    not derived and s1.kind == "enum" and s2.kind == "enum"
                    and s1.domain is not None and s1.domain == s2.domain
                    and s1.domain == C and 3 <= C <= cfg.max_discrete_table
                ):
                    p = C
                    sq1 = np.clip(np.rint(sym_tr(s1)).astype(np.int64), 0, p - 1)
                    sq2 = np.clip(np.rint(sym_tr(s2)).astype(np.int64), 0, p - 1)
                    ang_sum = (2.0 * math.pi / p) * ((sq1 + sq2) % p).reshape(-1)
                    ang_dif = (2.0 * math.pi / p) * ((sq1 - sq2) % p).reshape(-1)
                    # Check if `pc1_tr` lies in the low-order `(a + b) mod p` harmonic basis vs `(a - b) mod p`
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
                                "kind": "enum", "domain": p, "expr": ["%", ["+", s1.name, s2.name], p],
                                "read_streams": list(r_streams), "units": units, "delta": delta_b,
                                "dof": bank_dof, "note": f"mlp Fourier Z_{p} sum (harm_R2={r2_sum:.2f})",
                            })
                            derived = True

                # 2c. 2D scalar response geometry
                if not derived and rank1_frac > 0.72 and s1.kind != "vec" and s2.kind != "vec":
                    s1_q = LedgerStream(s1.name, s1.kind, s1.expr, s1.delta, sym_tr(s1), s1.domain)
                    s2_q = LedgerStream(s2.name, s2.kind, s2.expr, s2.delta, sym_tr(s2), s2.domain)
                    res_2d = _analyze_2d_surface(s1_q, s2_q, pc1_tr)
                    if res_2d is not None:
                        ex2, _r2v, k2 = res_2d
                        banks.append({
                            "kind": k2, "domain": 2 if k2 == "bool" else None, "expr": ex2,
                            "read_streams": list(r_streams), "units": units, "delta": delta_b,
                            "dof": bank_dof, "note": "mlp 2D surface",
                        })
                        derived = True

            if not derived:
                banks.append({
                    "kind": "hole",
                    "expr": ["?", ["in", *r_streams], ["out", max(1, eff_dim)]],
                    "read_streams": list(r_streams), "units": units, "delta": delta_b,
                    "dof": bank_dof, "note": f"unfactored local bank ({', '.join(r_streams)})",
                })

    return banks, null_temp


# --- Stage 5: Dead-Stream Pruning & Macro Folding ------------------------------------------------

def _fold_macros_expr(expr: Any) -> Any:
    """Recursively fold canonical core `shrdlu` forms into readable standard macros (`docs/shrdlu.md`)."""
    if not isinstance(expr, list) or not expr:
        return expr
    e = [_fold_macros_expr(a) for a in expr]
    h = e[0]

    if h == "*" and len(e) == 3 and e[1] == e[2]:
        return ["sq", e[1]]
    if h == "-" and len(e) == 3 and e[1] in (["accum", 1, 1], ["prefix-sum", 1]) and e[2] == 1:
        return ["step-index"]
    if h == "accum" and len(e) == 3 and e[1] == 1:
        return ["prefix-sum", e[2]]
    if (
        h == "accum" and len(e) == 3 and e[1] == e[2]
        and isinstance(e[1], list) and len(e[1]) == 4 and e[1][0] == "if"
        and e[1][2] == 0 and e[1][3] == 1
    ):
        return ["reset-count", e[1][1]]
    if (
        h == "if" and len(e) == 4 and e[3] == "'none"
        and isinstance(e[1], list) and e[1][0] == "prefix-or"
        and isinstance(e[2], list) and len(e[2]) == 3 and e[2][0] == "accum"
        and isinstance(e[2][1], list) and e[2][1][0] == "if" and e[2][1][2] == 0 and e[2][1][3] == 1
        and isinstance(e[2][2], list) and e[2][2][0] == "if" and e[2][2][3] == 0
        and e[2][1][1] == e[1][1] and e[2][2][1] == e[1][1]
    ):
        return ["latch", e[1][1], e[2][2][2], "'none"]
    if h == "fetch" and len(e) == 3 and e[1] == "uniform":
        v = e[2]
        if isinstance(v, list) and v and v[0] in ("=", "<>", "<", "<=", ">", ">=", "and", "or", "not"):
            return ["frac", v]
        return ["mean", v]
    if (
        h == "gated-pool" and len(e) == 4 and e[1] == "uniform"
        and isinstance(e[3], list) and len(e[3]) == 3 and e[3][0] == "lambda"
        and len(e[3][1]) == 1 and e[3][2] == ["=", e[2], e[3][1][0]]
    ):
        return ["hist-of", e[2]]
    # 3-arg `(gather addr val)` only (shrdlu's `gather` macro is 2-argument!)
    if (
        h == "fetch" and len(e) == 3
        and isinstance(e[1], list) and len(e[1]) == 2 and e[1][0] == "select"
        and isinstance(e[1][1], list) and len(e[1][1]) == 3 and e[1][1][0] == "="
    ):
        a1, a2 = e[1][1][1], e[1][1][2]
        if a2 == ["key", "pos"]:
            return ["gather", a1, e[2]]
        if a1 == ["key", "pos"]:
            return ["gather", a2, e[2]]
    if (
        h == "fetch" and len(e) == 3
        and isinstance(e[1], list) and len(e[1]) == 2 and e[1][0] == "select"
        and isinstance(e[1][1], list) and len(e[1][1]) == 2 and e[1][1][0] == "key"
    ):
        return ["argmax-of", e[1][1][1], e[2]]
    if (
        h == "bin" and len(e) == 3 and isinstance(e[2], list) and len(e[2]) >= 2
        and all(isinstance(c, (int, float)) for c in e[2])
    ):
        k = len(e[2])
        if all(abs(float(e[2][i]) - (i + 0.5)) < 0.12 for i in range(k)):
            return ["quantize", e[1], k]
    return e


def _collect_refs(expr: Any, out: set[str]) -> None:
    """Collect all free identifier references in a shrdlu AST (handling `cond`, `case`, `bin`, `?`)."""
    if isinstance(expr, str):
        out.add(expr)
        return
    if not isinstance(expr, list) or not expr:
        return
    h = expr[0]
    if h == "quote":
        return
    if h == "?":
        for cl in expr[1:]:
            if isinstance(cl, list) and cl and cl[0] == "in":
                for ident in cl[1:]:
                    if isinstance(ident, str):
                        out.add(ident)
        return
    if h == "lambda":
        sub: set[str] = set()
        for b in expr[2:]:
            _collect_refs(b, sub)
        out.update(sub - set(expr[1]))
        return
    if h in ("let", "let*"):
        bound: set[str] = set()
        for b in expr[1]:
            _collect_refs(b[1], out)
            bound.add(b[0])
        sub = set()
        for bdy in expr[2:]:
            _collect_refs(bdy, sub)
        out.update(sub - bound)
        return
    if h == "cond":
        for cl in expr[1:]:
            if cl[0] != "else":
                _collect_refs(cl[0], out)
            _collect_refs(cl[1], out)
        return
    if h == "case":
        _collect_refs(expr[1], out)
        for cl in expr[2:]:
            _collect_refs(cl[1], out)
        return
    if h == "bin":
        _collect_refs(expr[1], out)
        for c in expr[2]:
            _collect_refs(c, out)
        return
    for a in expr[1:]:
        _collect_refs(a, out)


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


# --- Final Readout Derivation (O(d^2) Gram Matrix — Zero [B, T, C] Allocation at Large C!) -------

def _extract_final_readout(
    lst: asm.Listing,
    base_run: interp.Run,
    ledger: dict[str, LedgerStream],
    G_U: np.ndarray,
    vs: int,
    x: torch.Tensor,
    cfg: DecompileConfig,
) -> tuple[Any, str, str]:
    """Derive `(final_expr, final_kind, readout_note)` on train split `[:vs]`, verified on `[vs:]`."""
    C = lst.out
    r_out = base_run.resid["output"].detach().cpu().numpy().astype(np.float64)
    rho = np.sqrt(np.mean(r_out**2, axis=-1, keepdims=True) + EPS)
    base_lg = base_run.logits.detach().cpu().numpy().astype(np.float64)
    base_lg_3 = base_lg[:, None, :] if base_lg.ndim == 2 else base_lg
    Tq = base_lg_3.shape[1]
    base_pred = base_lg_3.argmax(-1) if C > 1 else base_lg_3[..., 0]

    # Rank candidate ledger streams by `Tr(Cov(nr_s) G_U)` — O(B*T*d^2), NEVER allocates [B, T, C]!
    stream_energy: list[tuple[str, float]] = []
    for name, st in ledger.items():
        if name == "one":
            continue
        d_s = st.delta[:vs, -1:] if (Tq == 1 and st.delta.shape[1] > 1) else st.delta[:vs]
        if d_s.shape[1] != Tq:
            continue
        nr_s = (d_s.astype(np.float64) / rho[:vs]).reshape(-1, lst.d)
        nr_sc = nr_s - nr_s.mean(axis=0, keepdims=True)
        # Exact `sum_c Var((nr_s @ W_U.T)_c) = mean(sum_i (nr_sc_i @ G_U) * nr_sc_i)`!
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

    for name, _ in stream_energy[:6]:
        st = ledger[name]
        if st.is_hole:
            continue
        sq_tr, sq_va = sym_slice(st, tr_sl), sym_slice(st, va_sl)
        nq_va = none_slice(st, va_sl)

        # C == 1 continuous regression (sign-aware!)
        if C == 1:
            if sq_tr.ndim == 2:
                c_tr = _corr(sq_tr, base_pred[tr_sl])
                if c_tr * c_tr >= 0.94:
                    ex = name if c_tr >= 0 else ["-", name]
                    # Check affine agreement on held-out [vs:]
                    pred_v = sq_va if c_tr >= 0 else -sq_va
                    r2_v = _corr(pred_v, base_pred[va_sl]) ** 2
                    if r2_v >= 0.94:
                        return (ex, "real", f"scalar regression readout ({ex}, R2={r2_v:.3f})")
            continue

        # Multi-class discrete direct match (evaluated on held-out [vs:]!)
        if st.kind in ("enum", "pos", "logits") and sq_va.ndim == 2:
            pred_s = np.rint(sq_va).astype(np.int64)
            if nq_va is not None:
                pred_s = np.where(nq_va, C - 1, pred_s)
            agree = float((pred_s == base_pred[va_sl]).mean())
            if agree >= cfg.min_causal_agree:
                return (name, st.kind, f"direct discrete readout ({name}, agree={agree:.3f})")
            # Derive integer offset `(- s off)` directly from median(s - pred) on train split!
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
                            return (["-", name, off], "enum", f"offset discrete readout (- {name} {off}, agree={agree_off:.3f})")
            # Gated-off residual sum: `(if (not rst?) inner 0)` combined with `tok` at readout
            if isinstance(st.expr, list) and len(st.expr) == 4 and st.expr[0] == "if" and st.expr[3] == 0:
                inner_ex = st.expr[2]
                b_list = [(k, v.expr) for k, v in ledger.items() if k not in ("in", "x", "pos", "one") and not v.is_hole]
                sv_in = _eval_expr_on_env(lst, inner_ex, x[va_sl], b_list)
                if sv_in is not None:
                    in_p = np.rint(sv_in.data.cpu().numpy()).astype(np.int64)
                    if sv_in.is_none is not None:
                        in_p = np.where(sv_in.is_none.cpu().numpy(), C - 1, in_p)
                    if Tq == 1 and in_p.shape[1] > 1:
                        in_p = in_p[:, -1:]
                    ag_in = float((in_p == base_pred[va_sl]).mean())
                    if ag_in >= cfg.min_causal_agree:
                        return (inner_ex, st.kind, f"residual-summed inner readout ({name}, agree={ag_in:.3f})")

        if st.kind == "logits" and sq_va.ndim == 3 and sq_va.shape[-1] == C:
            agree = float((sq_va.argmax(-1) == base_pred[va_sl]).mean())
            if agree >= cfg.min_causal_agree:
                return (name, "logits", f"direct logits readout ({name}, agree={agree:.3f})")

        if st.kind == "bool" and C == 2:
            b_val = (sq_va > 0.5).astype(np.int64)
            ag_p = float((b_val == base_pred[va_sl]).mean())
            ag_n = float(((1 - b_val) == base_pred[va_sl]).mean())
            if ag_p >= cfg.min_causal_agree:
                return (name, "bool", f"bool readout ({name}, agree={ag_p:.3f})")
            if ag_n >= cfg.min_causal_agree:
                return (["not", name], "bool", f"inverted bool readout ((not {name}), agree={ag_n:.3f})")

        if st.kind == "vec" and sq_va.ndim == 3 and sq_va.shape[-1] == C:
            sq_at_b = np.take_along_axis(sq_va, base_pred[va_sl][..., None], axis=-1)[..., 0]
            non_const = (sq_va.max(-1) - sq_va.min(-1)) > 1e-6
            ag_max = float(((sq_va.argmax(-1) == base_pred[va_sl]) | (non_const & ((sq_va.max(-1) - sq_at_b) < 1e-6))).mean())
            ag_min = float(((sq_va.argmin(-1) == base_pred[va_sl]) | (non_const & ((sq_at_b - sq_va.min(-1)) < 1e-6))).mean())
            if ag_max >= cfg.min_causal_agree:
                return (["argmax-vec", name], "logits", f"argmax-vec readout ({name}, agree={ag_max:.3f})")
            if ag_min >= cfg.min_causal_agree:
                return (["argmin-vec", name], "logits", f"argmin-vec readout ({name}, agree={ag_min:.3f})")

        if st.kind in ("real", "enum", "pos") and sq_tr.ndim == 2 and 3 <= C <= cfg.max_discrete_table:
            bin_res = _derive_1d_bin_readout(sq_tr, base_lg_3[tr_sl], name, C)
            if bin_res is not None:
                # Verify cutpoints on held-out [vs:]!
                b_ex = bin_res[0]
                s_va_eff = -sq_va if (isinstance(b_ex[1], list) and b_ex[1][0] == "-") else sq_va
                ag_va = float((np.digitize(s_va_eff, b_ex[2]) == base_pred[va_sl]).mean())
                if ag_va >= cfg.min_causal_agree:
                    return (b_ex, "enum", f"1D bin readout ({name}, agree={ag_va:.3f})")
            bin_sc = _derive_1d_bin_readout(sq_tr * float(lst.n), base_lg_3[tr_sl], ["*", name, "n"], C)
            if bin_sc is not None:
                b_ex = bin_sc[0]
                ag_va = float((np.digitize(sq_va * float(lst.n), b_ex[2]) == base_pred[va_sl]).mean())
                if ag_va >= cfg.min_causal_agree:
                    return (b_ex, "enum", f"scaled 1D bin readout (* {name} n, agree={ag_va:.3f})")

    # 0-MLP `cumsum-vec` sort at readout
    vec_names = [n for n, _ in stream_energy[:6] if not ledger[n].is_hole and ledger[n].kind == "vec"]
    if vec_names and "pos" in ledger and not ledger["pos"].is_hole and C <= cfg.max_discrete_table:
        vn = vec_names[0]
        vs_s = ledger[vn]
        if vs_s.domain == C:
            vq, pq = sym_slice(vs_s, va_sl), sym_slice(ledger["pos"], va_sl)
            cdf = np.cumsum(vq, axis=-1) * float(lst.n)
            sp = np.argmax(pq[..., None] < cdf - 1e-6, axis=-1)
            sp = np.where(~(pq[..., None] < cdf - 1e-6).any(axis=-1), C - 1, sp)
            if float((sp == base_pred[va_sl]).mean()) >= cfg.min_causal_agree:
                clauses = [[["<", "pos", ["*", ["vec-ref", "_cdf", k], "n"]], k] for k in range(C - 1)]
                clauses.append(["else", C - 1])
                return (["let", [["_cdf", ["cumsum-vec", vn]]], ["cond", *clauses]], "enum", "readout cumsum-vec sort")

    top_in = [n for n, _ in stream_energy[:3]]
    return (["?", ["in", *top_in], ["out", C]], "hole", "unfactored readout")



# --- Dual S/R-Lens Unit-Circuit Lifter (Unified Stage 2B) ----------------------------------------

@dataclass
class _CircuitEntry:
    """Internal circuit entry for the dual S/R-lens unit-circuit pass."""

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

    def to_provenance(self) -> dict[str, Any]:
        c_rule = (
            copy.deepcopy(self.expr)
            if (isinstance(self.expr, list) and self.expr and self.expr[0] in ("boost", "suppress", "copy"))
            else None
        )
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
            "combine_rule": c_rule,
        }
        if self.recruited:
            pv["recruited"] = True
        return pv

# --- Memory-safe metrics & helpers ---------------------------------------------------------------

def _kl_stats(
    base_logits: torch.Tensor,
    alt_logits: torch.Tensor,
    pos_mask: torch.Tensor | None = None,
    *,
    chunk_size: int = 256,
    need_tail: bool = False,
    base_lse: torch.Tensor | None = None,
) -> tuple[float, float]:
    """Compute `(mean_KL(base || alt), tail_KL_99)` memory-safely (mask-first, chunked, 1 sync)."""
    b_t = base_logits.detach()
    a_t = alt_logits.detach()
    if a_t.device != b_t.device:
        a_t = a_t.to(device=b_t.device)
    lse_t = base_lse.detach().to(device=b_t.device) if base_lse is not None else None
    if pos_mask is not None and b_t.ndim == 3:
        m = pos_mask.to(device=b_t.device).bool()
        if m.any():
            b_flat = b_t[m]
            a_flat = a_t[m]
            lse_flat = lse_t[m] if lse_t is not None else None
        else:
            b_flat = b_t.reshape(-1, b_t.shape[-1])
            a_flat = a_t.reshape(-1, a_t.shape[-1])
            lse_flat = lse_t.reshape(-1, 1) if lse_t is not None else None
    else:
        b_flat = b_t.reshape(-1, b_t.shape[-1])
        a_flat = a_t.reshape(-1, a_t.shape[-1])
        lse_flat = lse_t.reshape(-1, 1) if lse_t is not None else None
    n_tok = int(b_flat.shape[0])
    if n_tok == 0:
        return 0.0, 0.0
    calc_dt = torch.float64 if (b_flat.device.type == "cpu" and b_flat.shape[-1] < 4096) else torch.float32
    if need_tail:
        kl_all = torch.empty(n_tok, dtype=torch.float32, device=b_flat.device)
        for s in range(0, n_tok, chunk_size):
            e = min(n_tok, s + chunk_size)
            bc = b_flat[s:e].to(calc_dt)
            ac = a_flat[s:e].to(calc_dt)
            lp = (bc - lse_flat[s:e].to(calc_dt)) if lse_flat is not None else F.log_softmax(bc, dim=-1)
            lq = F.log_softmax(ac, dim=-1)
            kl_all[s:e] = (lp.exp() * (lp - lq)).sum(-1).clamp_min(0.0).float()
        k_top = max(1, int(math.ceil(0.01 * n_tok)))
        vals = torch.stack([kl_all.mean(), kl_all.topk(k_top).values.mean()]).cpu().tolist()
        return max(0.0, float(vals[0])), max(0.0, float(vals[1]))
    kl_acc = torch.zeros((), dtype=calc_dt, device=b_flat.device)
    for s in range(0, n_tok, chunk_size):
        e = min(n_tok, s + chunk_size)
        bc = b_flat[s:e].to(calc_dt)
        ac = a_flat[s:e].to(calc_dt)
        lp = (bc - lse_flat[s:e].to(calc_dt)) if lse_flat is not None else F.log_softmax(bc, dim=-1)
        lq = F.log_softmax(ac, dim=-1)
        kl_acc = kl_acc + (lp.exp() * (lp - lq)).sum()
    return max(0.0, float(kl_acc.item()) / n_tok), 0.0


def _kl_on_off_masked(
    base_logits: torch.Tensor,
    alt_logits: torch.Tensor,
    mask_np: np.ndarray,
    *,
    base_lse: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> tuple[float, float]:
    """Compute `(kl_on, kl_off)` on complementary masks `mask_np` and `~mask_np` in ONE pass with 1 GPU sync."""
    b_t = base_logits.detach()
    a_t = alt_logits.detach()
    if a_t.device != b_t.device:
        a_t = a_t.to(device=b_t.device)
    b_flat = b_t.reshape(-1, b_t.shape[-1])
    a_flat = a_t.reshape(-1, a_t.shape[-1])
    lse_flat = base_lse.detach().to(device=b_t.device).reshape(-1, 1) if base_lse is not None else None
    n_tok = int(b_flat.shape[0])
    if n_tok == 0:
        return 0.0, 0.0
    m_flat_np = np.asarray(mask_np, dtype=bool).reshape(-1)
    n_on = int(m_flat_np.sum())
    n_off = n_tok - n_on
    if n_on == 0 or n_off == 0:
        kl_all, _ = _kl_stats(base_logits, alt_logits, need_tail=False, base_lse=base_lse, chunk_size=chunk_size)
        return kl_all, kl_all
    m_dev = torch.as_tensor(m_flat_np, device=b_t.device, dtype=torch.bool)
    calc_dt = torch.float64 if (b_flat.device.type == "cpu" and b_flat.shape[-1] < 4096) else torch.float32
    sums = torch.zeros(2, dtype=calc_dt, device=b_t.device)
    for s in range(0, n_tok, chunk_size):
        e = min(n_tok, s + chunk_size)
        bc = b_flat[s:e].to(calc_dt)
        ac = a_flat[s:e].to(calc_dt)
        lp = (bc - lse_flat[s:e].to(calc_dt)) if lse_flat is not None else F.log_softmax(bc, dim=-1)
        lq = F.log_softmax(ac, dim=-1)
        kl_tok = (lp.exp() * (lp - lq)).sum(-1)
        mc = m_dev[s:e].to(calc_dt)
        sums[0] = sums[0] + (kl_tok * mc).sum()
        sums[1] = sums[1] + (kl_tok * (1.0 - mc)).sum()
    s_cpu = sums.cpu().tolist()
    return max(0.0, float(s_cpu[0]) / n_on), max(0.0, float(s_cpu[1]) / n_off)


def _precompute_hidden_kl_ref(
    logits: torch.Tensor,
    W_U_dev: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute `(ref_ent, ref_expected_w = p @ W_U)` on `W_U_dev.device` ONCE per batch
    for exact algebraic hidden-state KL (`KL(p||q) = H_neg(p) + lse(W_U @ h) - <p @ W_U, h>`)."""
    lg = logits.detach()
    lead_shape = lg.shape[:-1]
    wu_f32 = W_U_dev.detach().float()
    dev = wu_f32.device
    d = int(wu_f32.shape[1])
    rf = lg.reshape(-1, lg.shape[-1])
    n_tok = int(rf.shape[0])
    ref_ent = torch.empty(n_tok, dtype=torch.float32, device=dev)
    ref_expected_w = torch.empty((n_tok, d), dtype=torch.float32, device=dev)
    for s in range(0, n_tok, chunk_size):
        e = min(n_tok, s + chunk_size)
        rc = rf[s:e].to(device=dev, dtype=torch.float32)
        lp = F.log_softmax(rc, dim=-1)
        p = lp.exp()
        ref_ent[s:e] = (p * lp).sum(dim=-1)
        ref_expected_w[s:e] = p @ wu_f32
    return ref_ent.reshape(lead_shape), ref_expected_w.reshape(*lead_shape, d)


def _precompute_hidden_kl_ref_from_hidden(
    hidden: torch.Tensor,
    W_U_dt: torch.Tensor,
    *,
    W_U_f32: torch.Tensor | None = None,
    lead_shape: tuple[int, ...] | None = None,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute `(ref_ent, ref_expected_w)` directly from post-norm `hidden` without
    ever materializing `[B, T, V]` logits."""
    dev = W_U_dt.device
    dt = W_U_dt.dtype
    d = int(W_U_dt.shape[1])
    wu_f32 = W_U_f32 if W_U_f32 is not None else W_U_dt.detach().float()
    W_U_T = W_U_dt.T
    h_t = hidden.detach()
    shape_out = lead_shape if lead_shape is not None else h_t.shape[:-1]
    hf = h_t.to(device=dev, dtype=dt).reshape(-1, d)
    n_tok = int(hf.shape[0])
    ref_ent = torch.empty(n_tok, dtype=torch.float32, device=dev)
    ref_expected_w = torch.empty((n_tok, d), dtype=torch.float32, device=dev)
    for s in range(0, n_tok, chunk_size):
        e = min(n_tok, s + chunk_size)
        lc = (hf[s:e] @ W_U_T).float()
        lp = F.log_softmax(lc, dim=-1)
        p = lp.exp()
        ref_ent[s:e] = (p * lp).sum(dim=-1)
        ref_expected_w[s:e] = p @ wu_f32
    return ref_ent.reshape(shape_out), ref_expected_w.reshape(*shape_out, d)


def _kl_stats_hidden(
    ref_ent: torch.Tensor,
    ref_expected_w: torch.Tensor,
    alt_hidden: torch.Tensor,
    W_U_dt: torch.Tensor,
    *,
    need_tail: bool = False,
    pos_mask: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> tuple[float, float]:
    """Exact `(mean_KL(ref || alt), tail_KL_99)` directly from post-norm `alt_hidden` (zero `[B, T, V]` alloc)."""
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
    if need_tail:
        kl_all = torch.empty(n_tok, dtype=torch.float32, device=dev)
        for s in range(0, n_tok, chunk_size):
            e = min(n_tok, s + chunk_size)
            hc = h_f[s:e]
            lse = simp_mod._logsumexp_f32(hc @ W_U_T)
            dot = (expw_f[s:e] * hc.float()).sum(dim=-1)
            kl_all[s:e] = (ent_f[s:e] + lse - dot).clamp_min(0.0)
        k_top = max(1, int(math.ceil(0.01 * n_tok)))
        vals = torch.stack([kl_all.mean(), kl_all.topk(k_top).values.mean()]).cpu().tolist()
        return max(0.0, float(vals[0])), max(0.0, float(vals[1]))
    kl_acc = torch.zeros((), dtype=torch.float32, device=dev)
    for s in range(0, n_tok, chunk_size):
        e = min(n_tok, s + chunk_size)
        hc = h_f[s:e]
        lse = simp_mod._logsumexp_f32(hc @ W_U_T)
        dot = (expw_f[s:e] * hc.float()).sum(dim=-1)
        kl_acc = kl_acc + (ent_f[s:e] + lse - dot).clamp_min(0.0).sum()
    return max(0.0, float(kl_acc.item()) / n_tok), 0.0


def _kl_on_off_masked_hidden(
    ref_ent: torch.Tensor,
    ref_expected_w: torch.Tensor,
    alt_hidden: torch.Tensor,
    W_U_dt: torch.Tensor,
    mask_np: np.ndarray,
    *,
    chunk_size: int = 256,
) -> tuple[float, float]:
    """Exact `(kl_on, kl_off)` on complementary masks directly from post-norm `alt_hidden` (1 GPU sync)."""
    dev = W_U_dt.device
    dt = W_U_dt.dtype
    d = int(W_U_dt.shape[1])
    ent_f = (ref_ent.detach() if ref_ent.device == dev else ref_ent.detach().to(dev)).reshape(-1)
    expw_f = (ref_expected_w.detach() if ref_expected_w.device == dev else ref_expected_w.detach().to(dev)).reshape(-1, d)
    h_t = alt_hidden.detach()
    if h_t.device != dev or h_t.dtype != dt:
        h_t = h_t.to(device=dev, dtype=dt)
    h_f = h_t.reshape(-1, d)
    n_tok = int(ent_f.shape[0])
    if n_tok == 0:
        return 0.0, 0.0
    m_flat_np = np.asarray(mask_np, dtype=bool).reshape(-1)
    n_on = int(m_flat_np.sum())
    n_off = n_tok - n_on
    if n_on == 0 or n_off == 0:
        kl_all, _ = _kl_stats_hidden(
            ref_ent, ref_expected_w, alt_hidden, W_U_dt, need_tail=False, chunk_size=chunk_size
        )
        return kl_all, kl_all
    m_dev = torch.as_tensor(m_flat_np, device=dev, dtype=torch.float32)
    W_U_T = W_U_dt.T
    sums = torch.zeros(2, dtype=torch.float32, device=dev)
    for s in range(0, n_tok, chunk_size):
        e = min(n_tok, s + chunk_size)
        hc = h_f[s:e]
        lc = hc @ W_U_T
        lse = simp_mod._logsumexp_f32(lc)
        dot = (expw_f[s:e] * hc.float()).sum(dim=-1)
        kl_tok = (ent_f[s:e] + lse - dot).clamp_min(0.0)
        mc = m_dev[s:e]
        sums[0] = sums[0] + (kl_tok * mc).sum()
        sums[1] = sums[1] + (kl_tok * (1.0 - mc)).sum()
    s_cpu = sums.cpu().tolist()
    return max(0.0, float(s_cpu[0]) / n_on), max(0.0, float(s_cpu[1]) / n_off)


def _last_match_or_bos(mask: np.ndarray) -> np.ndarray:
    """Vectorized `[Bv, T, T]` attention weights putting 1.0 on the latest matched key or BOS (0)."""
    T = mask.shape[-1]
    idx_k = np.arange(T, dtype=np.int64)[None, None, :]
    last_m = np.where(mask, idx_k, -1).max(axis=-1)
    tgt_k = np.where(last_m >= 0, last_m, 0)
    A = np.zeros(mask.shape, dtype=np.float32)
    np.put_along_axis(A, tgt_k[:, :, None], 1.0, axis=-1)
    return A


def _tok_label(tid: int, decode_token: Callable[[int], str] | None) -> str:
    if decode_token is None:
        return str(tid)
    try:
        return repr(decode_token(int(tid)))
    except Exception:
        return str(tid)


def _slug_name(prefix: str, tids: list[int], decode_token: Callable[[int], str] | None, used: set[str]) -> str:
    """Create a clean, unique, human-readable Scheme identifier (no layer/head/unit IDs!)."""
    parts: list[str] = []
    if decode_token is not None:
        for t in tids[:2]:
            try:
                raw = decode_token(int(t)).strip().lower()
            except Exception:
                raw = ""
            clean = re.sub(r"[^a-z0-9]+", "", raw)[:10]
            if clean and clean not in parts:
                parts.append(clean)
    base = f"{prefix}-{'-'.join(parts)}" if parts else prefix
    if base not in used:
        used.add(base)
        return base
    i = 2
    while f"{base}-{i}" in used:
        i += 1
    name = f"{base}-{i}"
    used.add(name)
    return name


def _resolve_tokenizer_io(
    tokenizer: Any | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
) -> tuple[str | None, Callable[[int], str] | None, Callable[[str], list[int]] | None]:
    """Normalize `(tokenizer, decode_token, encode_token)` into `(tokenizer_id, decode_fn, encode_fn)`."""
    tok_id: str | None = None
    tok_obj: Any = None
    if isinstance(tokenizer, str):
        tok_id = tokenizer
        tok_obj = shrdlu._load_hf_tokenizer(tokenizer)
    elif tokenizer is not None:
        tok_obj = tokenizer
        tok_id = getattr(tokenizer, "name_or_path", None)
    dec_fn = decode_token
    enc_fn = encode_token
    if dec_fn is None and tok_obj is not None:
        _tobj_d = tok_obj

        @lru_cache(maxsize=65536)
        def _dec_cached(tid: int) -> str:
            return _tobj_d.decode([tid])

        def _dec_wrap(tid: int) -> str:
            return _dec_cached(int(tid))

        _dec_wrap._agy_cached = True  # type: ignore[attr-defined]
        dec_fn = _dec_wrap
    elif dec_fn is not None and not getattr(dec_fn, "_agy_cached", False) and getattr(dec_fn, "__wrapped__", None) is None:
        _raw_d = dec_fn

        @lru_cache(maxsize=65536)
        def _dec_cached_u(tid: int) -> str:
            return _raw_d(tid)

        def _dec_wrap_u(tid: int) -> str:
            return _dec_cached_u(int(tid))

        _dec_wrap_u._agy_cached = True  # type: ignore[attr-defined]
        dec_fn = _dec_wrap_u

    if enc_fn is None and tok_obj is not None:
        _tobj_e = tok_obj

        @lru_cache(maxsize=65536)
        def _enc_cached(s: str) -> tuple[int, ...]:
            return tuple(int(i) for i in _tobj_e.encode(s, add_special_tokens=False))

        def _enc_wrap(s: str) -> list[int]:
            return list(_enc_cached(s))

        _enc_wrap._agy_cached = True  # type: ignore[attr-defined]
        enc_fn = _enc_wrap
    elif enc_fn is not None and not getattr(enc_fn, "_agy_cached", False) and getattr(enc_fn, "__wrapped__", None) is None:
        _raw_e = enc_fn

        @lru_cache(maxsize=65536)
        def _enc_cached_u(s: str) -> tuple[int, ...]:
            return tuple(int(i) for i in _raw_e(s))

        def _enc_wrap_u(s: str) -> list[int]:
            return list(_enc_cached_u(s))

        _enc_wrap_u._agy_cached = True  # type: ignore[attr-defined]
        enc_fn = _enc_wrap_u
    return tok_id, dec_fn, enc_fn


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
    """Build concise `(in? stream (c0 c1 ...))` (or `(= stream c0)` for singleton)."""
    uniq = [_tok_lit(t, use_str=use_str, decode_token=decode_token, encode_token=encode_token) for t in dict.fromkeys(int(t) for t in tok_ids)]
    if len(uniq) == 1:
        return ["=", stream_expr, uniq[0]]
    return ["in?", stream_expr, uniq]


def _out_target_expr(
    tok_ids: list[int],
    *,
    use_str: bool = False,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
) -> list[Any]:
    """Build explicit Option-B output-space target `(out c0)` or `(out (c0 c1 ...))`."""
    uniq = [_tok_lit(t, use_str=use_str, decode_token=decode_token, encode_token=encode_token) for t in dict.fromkeys(int(t) for t in tok_ids)]
    if len(uniq) == 1:
        return ["out", uniq[0]]
    return ["out", uniq]


def _gloss_tokens(tok_ids: list[int], decode_token: Callable[[int], str] | None, limit: int = 5) -> str:
    if decode_token is None:
        return ""
    return ", ".join(_tok_label(t, decode_token) for t in tok_ids[:limit])


def _conv_lag_unit(conv_1d: np.ndarray) -> tuple[int, float]:
    """Return `(dominant_lag, energy_frac)` for one channel's `[K]` causal conv taps."""
    e = conv_1d.astype(np.float64) ** 2
    tot = float(e.sum())
    if tot < 1e-12:
        return 0, 0.0
    K = len(e)
    top = int(np.argmax(e))
    return int(K - 1 - top), float(e[top] / tot)


def _ov_unit_dof(ly: asm.Layer, h: int, c: int, eps: float = 1e-4) -> int:
    cnt = int(np.count_nonzero(np.abs(ly.ov[h, c]) > eps))
    if ly.mixer == "bgdn":
        cnt += int(np.count_nonzero(np.abs(ly.v_conv[h, c]) > eps))
    return max(1, cnt)


def _mlp_unit_dof(ly: asm.Layer, m: int, eps: float = 1e-4) -> int:
    return max(1, int(np.count_nonzero(np.abs(ly.mlp[m]) > eps)))


def _qk_pair_dof(ly: asm.Layer, h: int, qi: int, kj: int, eps: float = 1e-4) -> int:
    cnt = (
        int(np.count_nonzero(np.abs(ly.q[h, qi]) > eps))
        + int(np.count_nonzero(np.abs(ly.k[h, kj]) > eps))
        + 1
    )
    if ly.mixer == "bgdn":
        cnt += int(np.count_nonzero(np.abs(ly.q_conv[h, qi]) > eps)) + int(np.count_nonzero(np.abs(ly.k_conv[h, kj]) > eps))
    return max(1, cnt)


def _head_bank_dof(ly: asm.Layer, h: int, eps: float = 1e-4) -> int:
    c = (
        int(np.count_nonzero(np.abs(ly.q[h]) > eps))
        + int(np.count_nonzero(np.abs(ly.k[h]) > eps))
        + int(np.count_nonzero(np.abs(ly.B[h]) > eps))
        + int(np.count_nonzero(np.abs(ly.ov[h]) > eps))
    )
    if ly.mixer == "bgdn":
        c += (
            int(np.count_nonzero(np.abs(ly.a_read[h]) > eps))
            + int(np.count_nonzero(np.abs(ly.b_read[h]) > eps))
            + int(np.count_nonzero(np.abs(ly.q_conv[h]) > eps))
            + int(np.count_nonzero(np.abs(ly.k_conv[h]) > eps))
            + int(np.count_nonzero(np.abs(ly.v_conv[h]) > eps))
            + 2
        )
    elif ly.gamma is not None:
        c += int(np.count_nonzero(np.abs(ly.gamma[h] - 1.0) > eps))
    return max(1, c)


def _lag_arr(arr: np.ndarray, lag: int) -> np.ndarray:
    if lag <= 0:
        return arr
    if lag >= arr.shape[1]:
        return np.full_like(arr, -1)
    return np.concatenate([np.full((arr.shape[0], lag), -1, dtype=arr.dtype), arr[:, :-lag]], axis=1)


def _top_firing_tokens(
    act_tr: np.ndarray,
    x_tr: np.ndarray,
    *,
    max_tokens: int,
    q_hi: float = 0.96,
    min_count: int = 2,
    min_docs: int | None = None,
) -> list[int]:
    """Extract the dominant triggering token IDs for a positive-pole activation on train split `[:vs]`.

    Vectorized via `np.bincount` (mean activation across all tokens in one C call) and firing-only
    `(doc, tok)` deduplication (zero per-token `x_tr == t` Python loops).
    """
    hi = float(np.quantile(act_tr, q_hi))
    if hi <= 1e-4:
        return []
    fired = act_tr >= hi
    is_2d = x_tr.ndim == 2 and act_tr.ndim == 2
    if is_2d:
        b_idx, t_idx = np.nonzero(fired)
        if b_idx.size < min_count:
            return []
        f_toks = x_tr[b_idx, t_idx]
        valid_f = f_toks >= 0
        if not valid_f.all():
            b_idx = b_idx[valid_f]
            f_toks = f_toks[valid_f]
    else:
        f_idx = np.nonzero(fired)[0]
        if f_idx.size < min_count:
            return []
        f_toks = x_tr[f_idx]
        f_toks = f_toks[f_toks >= 0]
        b_idx = None

    if f_toks.size < min_count:
        return []
    tids, cnts = np.unique(f_toks, return_counts=True)
    keep_c = cnts >= min_count
    tids, cnts = tids[keep_c], cnts[keep_c]
    if tids.size == 0:
        return []

    B_tr = int(x_tr.shape[0]) if is_2d else 1
    if min_docs is None:
        req_docs = 3 if B_tr >= 32 else (2 if B_tr >= 8 else 1)
    else:
        req_docs = max(1, int(min_docs))

    # Compute distinct firing documents strictly on the firing indices via np.unique + np.bincount!
    if is_2d and b_idx is not None:
        max_f_tok = int(f_toks.max()) + 1
        uniq_pairs = np.unique(b_idx.astype(np.int64) * max_f_tok + f_toks.astype(np.int64))
        pair_toks = uniq_pairs % max_f_tok
        doc_counts_all = np.bincount(pair_toks, minlength=max_f_tok)
        n_docs_arr = doc_counts_all[tids]
        if req_docs > 1:
            keep_d = n_docs_arr >= req_docs
            tids = tids[keep_d]
            n_docs_arr = n_docs_arr[keep_d]
            if tids.size == 0:
                return []
    else:
        n_docs_arr = cnts

    # Vectorized mean activation across ALL tokens in one np.bincount C call!
    x_flat = x_tr.reshape(-1)
    a_flat = act_tr.reshape(-1)
    if x_flat.size == 0:
        return []
    x_min = int(x_flat.min())
    if x_min < 0:
        valid_x = x_flat >= 0
        xv = x_flat[valid_x]
        av = a_flat[valid_x]
    else:
        xv = x_flat
        av = a_flat
    max_id = max(int(tids.max()), int(xv.max())) if xv.size else int(tids.max())
    if max_id <= 262_144:
        tot_cnt = np.bincount(xv, minlength=max_id + 1)
        sum_a = np.bincount(xv, weights=av, minlength=max_id + 1)
        ma_arr = sum_a[tids] / np.maximum(tot_cnt[tids], 1)
    else:
        # Fallback for arbitrarily huge synthetic token IDs: map only `tids` via searchsorted
        pos = np.searchsorted(tids, xv)
        in_t = (pos < tids.size) & (tids[np.minimum(pos, tids.size - 1)] == xv)
        pos_hit = pos[in_t]
        tot_cnt = np.bincount(pos_hit, minlength=tids.size)
        sum_a = np.bincount(pos_hit, weights=av[in_t], minlength=tids.size)
        ma_arr = sum_a / np.maximum(tot_cnt, 1)

    bg = float(np.mean(np.abs(act_tr))) + 1e-6
    keep_ma = ma_arr > 2.2 * bg
    if not keep_ma.any():
        return []
    t_keep = tids[keep_ma]
    sc_keep = ma_arr[keep_ma] * np.log1p(np.maximum(1, n_docs_arr[keep_ma]))
    order = np.argsort(-sc_keep, kind="mergesort")[:max_tokens]
    return [int(t) for t in t_keep[order].tolist()]


_ORDERED_FAMILY_CACHE: dict[tuple[Any, Any, int], list[dict[str, Any]]] = {}


def _build_ordered_token_families(
    V: int,
    decode_token: Callable[[int], str] | None,
    encode_token: Callable[[str], list[int]] | None = None,
) -> list[dict[str, Any]]:
    """Discover natural ordered / periodic token families directly from the tokenizer vocabulary.

    Uses direct `encode_token(s)` lookup on the ~57 fixed candidate strings when available
    (avoiding a 50k-token scan) and caches per `(decode_token, encode_token, V)`.
    """
    if decode_token is None or V < 16:
        return []
    cache_key = (decode_token, encode_token, int(V))
    cached = _ORDERED_FAMILY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    specs: list[tuple[str, list[tuple[str, float]], int, int | None]] = [
        ("digit", [(str(k), k) for k in range(10)], 8, 10),
        ("space-digit", [(f" {k}", k) for k in range(10)], 8, 10),
        ("small-int", [(str(k), k) for k in range(20)], 12, None),
        ("indent", [(" " * k, k) for k in range(1, 9)], 4, None),
        ("month", [(f" {m}", k) for k, m in enumerate(months)], 10, 12),
        ("weekday", [(f" {d_s}", k) for k, d_s in enumerate(days)], 7, 7),
    ]

    str_to_id: dict[str, int] = {}
    if encode_token is not None:
        wanted = {s_k for _, items, _, _ in specs for s_k, _ in items}
        for s_k in wanted:
            try:
                ids = encode_token(s_k)
                if len(ids) == 1 and 0 <= int(ids[0]) < V and decode_token(int(ids[0])) == s_k:
                    str_to_id[s_k] = int(ids[0])
            except Exception:
                continue
    else:
        for tid in range(V):
            try:
                s = decode_token(tid)
            except Exception:
                continue
            if s and s not in str_to_id:
                str_to_id[s] = tid

    families: list[dict[str, Any]] = []
    for name, items, min_len, period in specs:
        tids: list[int] = []
        vals: list[float] = []
        for s_k, v_k in items:
            if s_k in str_to_id:
                tids.append(str_to_id[s_k])
                vals.append(float(v_k))
        if len(tids) >= min_len:
            vals_arr = np.asarray(vals, dtype=np.float64)
            X_lin = np.stack([vals_arr, np.ones_like(vals_arr)], axis=1)
            pinv_lin = np.linalg.pinv(X_lin)
            mod_bases: list[tuple[int, np.ndarray, np.ndarray]] = []
            for P in (2, 3, 4, 5, 7, 10, 12):
                if P > len(vals_arr) or P >= len(vals_arr) - 1:
                    continue
                ang = 2.0 * math.pi * vals_arr / float(P)
                X_f = np.stack([np.cos(ang), np.sin(ang), np.ones_like(vals_arr)], axis=1)
                mod_bases.append((P, X_f, np.linalg.pinv(X_f)))
            families.append({
                "name": name,
                "tok_ids": np.asarray(tids, dtype=np.int64),
                "vals": vals_arr,
                "period": period,
                "X_lin": X_lin,
                "pinv_lin": pinv_lin,
                "val_span": float(vals_arr.max() - vals_arr.min()),
                "mod_bases": mod_bases,
            })

    if len(_ORDERED_FAMILY_CACHE) >= 16:
        _ORDERED_FAMILY_CACHE.pop(next(iter(_ORDERED_FAMILY_CACHE)))
    _ORDERED_FAMILY_CACHE[cache_key] = families
    return families


def _prepare_ordered_families(
    families: list[dict[str, Any]],
    x_tr: np.ndarray,
    x_va: np.ndarray,
) -> list[dict[str, Any]]:
    """Precompute `(m_tr, m_va, v_tr, v_va)` once per family for a `(x_tr, x_va)` batch."""
    if not families:
        return []
    max_tid = max((int(f["tok_ids"].max()) + 1 for f in families if f["tok_ids"].size), default=1)
    isin_lut = _make_isin_lut(max_tid, x_tr, x_va)
    prepared: list[dict[str, Any]] = []
    for fam in families:
        tids = fam["tok_ids"]
        vals = fam["vals"]
        m_tr = _fast_isin(x_tr, tids, isin_lut)
        m_va = _fast_isin(x_va, tids, isin_lut)
        if int(m_tr.sum()) < 6 or int(m_va.sum()) < 4:
            continue
        if len(set(x_tr[m_tr].tolist())) < 4 or len(set(x_va[m_va].tolist())) < 3:
            continue
        v_tr = np.zeros(x_tr.shape, dtype=np.float64)
        v_va = np.zeros(x_va.shape, dtype=np.float64)
        for t_i, v_i in zip(tids.tolist(), vals.tolist()):
            v_tr[x_tr == t_i] = v_i
            v_va[x_va == t_i] = v_i
        pf = dict(fam)
        pf["m_tr"] = m_tr
        pf["m_va"] = m_va
        pf["v_tr"] = v_tr
        pf["v_va"] = v_va
        prepared.append(pf)
    return prepared


def _detect_value_manifold(
    s_read_vec: np.ndarray | None,
    act_tr: np.ndarray,
    act_va: np.ndarray,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    families: list[dict[str, Any]],
    *,
    tlit_fn: Callable[[int], Any],
    min_weight_r2: float = 0.85,
    min_val_corr: float = 0.65,
    sr_std_override: float | None = None,
    sr_fam_vals: list[np.ndarray] | None = None,
) -> dict[str, Any] | None:
    """Weight-first ordered linear & Fourier-modular manifold detector in `S`-space (Detector A).

    Checks weight-space `r2_lin` / `r2_mod` BEFORE touching activations, reusing batch-precomputed
    `(m_tr, m_va, v_tr, v_va)` when supplied via `_prepare_ordered_families`.
    """
    if not families:
        return None
    if sr_fam_vals is not None and sr_std_override is not None:
        sr = None
        sr_std = float(sr_std_override)
    else:
        assert s_read_vec is not None
        sr = np.asarray(s_read_vec, dtype=np.float64).reshape(-1)
        sr_std = float(np.std(sr))
    if sr_std < 1e-8:
        return None

    def _corr_on(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
        av, bv = a[m], b[m]
        ac, bc = av - av.mean(), bv - bv.mean()
        den = float(np.linalg.norm(ac) * np.linalg.norm(bc))
        return float(np.dot(ac, bc) / den) if den > 1e-12 else 0.0

    best: dict[str, Any] | None = None
    best_score = 0.0
    for fi, fam in enumerate(families):
        tids = fam["tok_ids"]
        vals = fam["vals"]
        if sr_fam_vals is not None:
            y_w = np.asarray(sr_fam_vals[fi], dtype=np.float64)
        else:
            assert sr is not None
            if int(tids.max()) >= sr.size:
                continue
            y_w = sr[tids]
        y_wc = y_w - y_w.mean()
        sst_w = float(np.sum(y_wc ** 2))
        if sst_w < 1e-10:
            continue

        if "pinv_lin" in fam:
            X_lin = fam["X_lin"]
            coef_l = fam["pinv_lin"] @ y_w
            val_span = fam["val_span"]
        else:
            X_lin = np.stack([vals, np.ones_like(vals)], axis=1)
            coef_l, *_ = np.linalg.lstsq(X_lin, y_w, rcond=None)
            val_span = float(vals.max() - vals.min())
        yhat_l = X_lin @ coef_l
        r2_lin = 1.0 - float(np.sum((y_w - yhat_l) ** 2)) / sst_w
        span_z = abs(float(coef_l[0] * val_span)) / sr_std
        lin_pass = (r2_lin >= min_weight_r2 and span_z >= 2.0)

        mod_hits: list[tuple[int, float, float]] = []  # (P, r2_mod, phi)
        if "mod_bases" in fam:
            for P, X_f, pinv_f in fam["mod_bases"]:
                coef_f = pinv_f @ y_w
                yhat_f = X_f @ coef_f
                r2_mod = 1.0 - float(np.sum((y_w - yhat_f) ** 2)) / sst_w
                amp_z = float(math.hypot(coef_f[0], coef_f[1])) / sr_std
                if r2_mod >= max(min_weight_r2 + 0.03, r2_lin + 0.12) and amp_z >= 1.5:
                    mod_hits.append((P, r2_mod, math.atan2(float(coef_f[1]), float(coef_f[0]))))
        else:
            for P in (2, 3, 4, 5, 7, 10, 12):
                if P > len(vals) or P >= len(vals) - 1:
                    continue
                ang = 2.0 * math.pi * vals / float(P)
                X_f = np.stack([np.cos(ang), np.sin(ang), np.ones_like(vals)], axis=1)
                coef_f, *_ = np.linalg.lstsq(X_f, y_w, rcond=None)
                yhat_f = X_f @ coef_f
                r2_mod = 1.0 - float(np.sum((y_w - yhat_f) ** 2)) / sst_w
                amp_z = float(math.hypot(coef_f[0], coef_f[1])) / sr_std
                if r2_mod >= max(min_weight_r2 + 0.03, r2_lin + 0.12) and amp_z >= 1.5:
                    mod_hits.append((P, r2_mod, math.atan2(float(coef_f[1]), float(coef_f[0]))))

        if not lin_pass and not mod_hits:
            continue

        # 2. Only now inspect batch masks & activations (using precomputed arrays when present!)
        if "m_tr" in fam:
            m_tr, m_va = fam["m_tr"], fam["m_va"]
            v_tr, v_va = fam["v_tr"], fam["v_va"]
        else:
            m_tr = _fast_isin(x_tr, tids)
            m_va = _fast_isin(x_va, tids)
            if int(m_tr.sum()) < 6 or int(m_va.sum()) < 4:
                continue
            if len(set(x_tr[m_tr].tolist())) < 4 or len(set(x_va[m_va].tolist())) < 3:
                continue
            v_tr = np.zeros_like(act_tr, dtype=np.float64)
            v_va = np.zeros_like(act_va, dtype=np.float64)
            for t_i, v_i in zip(tids.tolist(), vals.tolist()):
                v_tr[x_tr == t_i] = v_i
                v_va[x_va == t_i] = v_i

        if lin_pass:
            r_tr = _corr_on(act_tr, v_tr, m_tr)
            r_va = _corr_on(act_va, v_va, m_va)
            if r_tr * r_va > 0 and abs(r_va) >= min_val_corr:
                branches: list[Any] = [[["=", "in", tlit_fn(int(t))], int(v) if float(v).is_integer() else float(v)] for t, v in zip(tids.tolist(), vals.tolist())]
                branches.append(["else", 0])
                ex = ["cond", *branches]
                sc_c = r2_lin * abs(r_va)
                if sc_c > best_score:
                    best_score = sc_c
                    best = {
                        "kind": "value-manifold",
                        "family": fam["name"],
                        "mode": "linear",
                        "period": None,
                        "expr": ex,
                        "weight_r2": round(r2_lin, 4),
                        "val_corr": round(r_va, 4),
                        "sym_tr": v_tr,
                        "sym_va": v_va,
                        "mask_tr": m_tr,
                        "mask_va": m_va,
                        "gloss": f"linear {fam['name']} axis (wR2={r2_lin:.2f}, r_val={r_va:.2f})",
                    }

        for P, r2_mod, phi in mod_hits:
            mv_tr = np.mod(v_tr, P)
            mv_va = np.mod(v_va, P)
            f_tr = np.cos(2.0 * math.pi * mv_tr / float(P) - phi)
            f_va = np.cos(2.0 * math.pi * mv_va / float(P) - phi)
            r_tr = _corr_on(act_tr, f_tr, m_tr)
            r_va = _corr_on(act_va, f_va, m_va)
            if r_tr * r_va > 0 and abs(r_va) >= min_val_corr:
                branches = [[["=", "in", tlit_fn(int(t))], int(v) if float(v).is_integer() else float(v)] for t, v in zip(tids.tolist(), vals.tolist())]
                branches.append(["else", 0])
                ex = ["%", ["cond", *branches], P]
                sc_c = r2_mod * abs(r_va)
                if sc_c > best_score:
                    best_score = sc_c
                    best = {
                        "kind": "modular-manifold",
                        "family": fam["name"],
                        "mode": f"mod-{P}",
                        "period": P,
                        "expr": ex,
                        "weight_r2": round(r2_mod, 4),
                        "val_corr": round(r_va, 4),
                        "sym_tr": mv_tr,
                        "sym_va": mv_va,
                        "mask_tr": m_tr,
                        "mask_va": m_va,
                        "gloss": f"mod-{P} {fam['name']} manifold (wR2={r2_mod:.2f}, r_val={r_va:.2f})",
                    }
    return best


def _spectral_s_read_tokens(
    s_read_vec: np.ndarray,
    *,
    max_tokens: int = 16,
    min_kurtosis: float = 20.0,
    min_z: float = 5.5,
    min_gap_ratio: float = 1.25,
) -> list[int]:
    """Weight-first spectral S-lens class extraction directly from `W_E @ (S_l @ w_read)` `[V]`.

    Recovers sharp, sparse linguistic/syntactic token classes directly from the weights when a
    unit's full-vocabulary S-lens read spectrum exhibits a clean high-kurtosis upper-tail gap;
    returns `[]` for diffuse/polysemantic spectra (preserving honest `(?)` holes).
    """
    v64 = np.asarray(s_read_vec, dtype=np.float64).reshape(-1)
    V = v64.size
    if V < 64:
        return []
    mu = float(v64.mean())
    vc = v64 - mu
    var = float(np.mean(vc * vc))
    if var < 1e-12:
        return []
    std = math.sqrt(var)
    kurt = float(np.mean(vc ** 4) / (var * var) - 3.0)
    if kurt < min_kurtosis:
        return []
    z = vc / std
    hi_idx = np.where(z >= min_z)[0]
    if hi_idx.size < 1 or hi_idx.size > max_tokens * 2:
        return []
    order = hi_idx[np.argsort(-z[hi_idx])][:max_tokens]
    # Require a genuine spectral gap separating the extracted class from the rest of the vocabulary
    mask_out = np.ones(V, dtype=bool)
    mask_out[order] = False
    z_out = float(z[mask_out].max()) if mask_out.any() else 0.0
    if float(z[order[-1]]) < max(min_z, z_out * min_gap_ratio):
        return []
    return [int(i) for i in order.tolist()]


@torch.no_grad()
def _spectral_s_read_tokens_batch(
    V_t: torch.Tensor,
    *,
    max_tokens: int = 16,
    min_kurtosis: float = 20.0,
    min_z: float = 5.5,
    min_gap_ratio: float = 1.25,
    row_chunk: int = 128,
) -> list[tuple[list[int], list[int]]]:
    """Batched on-device `_spectral_s_read_tokens` for BOTH `(+v, -v)` without copying `[K, V]` to CPU."""
    K_rows, V = int(V_t.shape[0]), int(V_t.shape[1])
    out: list[tuple[list[int], list[int]]] = [([], []) for _ in range(K_rows)]
    if K_rows == 0 or V < 64:
        return out
    k_lim = min(V, max_tokens * 2 + 1)

    def _check_sorted_top(vals_np: np.ndarray, idx_np: np.ndarray) -> list[int]:
        hi_cnt = int(np.sum(vals_np >= min_z))
        if hi_cnt < 1 or hi_cnt > max_tokens * 2:
            return []
        m_take = min(hi_cnt, max_tokens)
        z_out = float(vals_np[m_take]) if m_take < len(vals_np) else 0.0
        if float(vals_np[m_take - 1]) < max(min_z, z_out * min_gap_ratio):
            return []
        return [int(i) for i in idx_np[:m_take].tolist()]

    for s in range(0, K_rows, row_chunk):
        e = min(K_rows, s + row_chunk)
        vf = V_t[s:e].float()
        vc = vf - vf.mean(dim=-1, keepdim=True)
        var = vc.square().mean(dim=-1)
        kurt = vc.square().square().mean(dim=-1) / var.square().clamp_min(1e-24) - 3.0
        alive = ((var >= 1e-12) & (kurt >= min_kurtosis)).nonzero(as_tuple=False).flatten()
        if alive.numel() == 0:
            continue
        z_sub = vc.index_select(0, alive) / var.index_select(0, alive).sqrt().unsqueeze(-1)
        p_vals, p_idx = torch.topk(z_sub, k_lim, dim=-1, largest=True, sorted=True)
        n_vals, n_idx = torch.topk(-z_sub, k_lim, dim=-1, largest=True, sorted=True)
        alive_cpu = alive.cpu().tolist()
        pv_np = p_vals.cpu().numpy()
        pi_np = p_idx.cpu().numpy()
        nv_np = n_vals.cpu().numpy()
        ni_np = n_idx.cpu().numpy()
        for r_i, orig_r in enumerate(alive_cpu):
            out[s + int(orig_r)] = (
                _check_sorted_top(pv_np[r_i], pi_np[r_i]),
                _check_sorted_top(nv_np[r_i], ni_np[r_i]),
            )
    return out


@torch.no_grad()
def _select_sharp_targets_batch(
    U_t: torch.Tensor,
    *,
    d_model: int = 0,
    max_targets: int = 6,
    min_energy_frac: float = 0.15,
    min_z: float = 5.0,
    row_chunk: int = 128,
) -> list[tuple[tuple[str, list[int], float, float], tuple[str, list[int], float, float]]]:
    """Batched on-device `_select_sharp_targets` returning `((+u result), (-u result))` per row.

    Transfers only `[K, 2*k + 3]` scalars to CPU instead of `[K, V]`.
    """
    K_rows, C = int(U_t.shape[0]), int(U_t.shape[1])
    if K_rows == 0:
        return []
    k = min(max_targets, C)
    p_scale = float(C / d_model) if (d_model > 0 and C > d_model) else 1.0
    z_req = min(min_z, max(1.5, 0.55 * math.sqrt(max(1, C - 1)))) if C <= 64 else min_z
    out: list[tuple[tuple[str, list[int], float, float], tuple[str, list[int], float, float]]] = []

    for s in range(0, K_rows, row_chunk):
        e = min(K_rows, s + row_chunk)
        uf = U_t[s:e].float()
        tot_e = uf.square().sum(dim=-1)
        mu = uf.mean(dim=-1)
        std = uf.std(dim=-1, correction=0) + 1e-12
        pos_vals, pos_idx = torch.topk(uf, k, dim=-1, largest=True, sorted=True)
        neg_vals, neg_idx = torch.topk(uf, k, dim=-1, largest=False, sorted=True)

        tot_e_np = tot_e.cpu().numpy()
        mu_np = mu.cpu().numpy()
        std_np = std.cpu().numpy()
        pv_np = pos_vals.cpu().numpy()
        pi_np = pos_idx.cpu().numpy()
        nv_np = neg_vals.cpu().numpy()
        ni_np = neg_idx.cpu().numpy()

        for r in range(e - s):
            te = float(tot_e_np[r])
            if te < 1e-12:
                none_r = ("none", [], 0.0, 0.0)
                out.append((none_r, none_r))
                continue
            mu_r = float(mu_np[r])
            std_r = float(std_np[r])
            pvs = pv_np[r].tolist()
            pis = pi_np[r].tolist()
            nvs = nv_np[r].tolist()
            nis = ni_np[r].tolist()

            pos_z = (pvs[0] - mu_r) / std_r if pvs else 0.0
            pos_keep: list[int] = []
            pos_sq = 0.0
            pos_sum = 0.0
            p_th = 0.65 * pvs[0]
            p_zth = mu_r + 3.0 * std_r
            for idx_v, v in zip(pis, pvs):
                if v > p_th and v > p_zth:
                    pos_keep.append(int(idx_v))
                    pos_sq += v * v
                    pos_sum += v
            if not pos_keep and pvs[0] > 0.0:
                pos_keep = [int(pis[0])]
                pos_sq = pvs[0] * pvs[0]
                pos_sum = pvs[0]
            pos_e = p_scale * pos_sq / te if pos_keep else 0.0
            pos_mean = pos_sum / len(pos_keep) if pos_keep else 0.0

            neg_z = (mu_r - nvs[0]) / std_r if nvs else 0.0
            neg_keep: list[int] = []
            neg_sq = 0.0
            neg_sum = 0.0
            n_th = 0.65 * nvs[0]
            n_zth = mu_r - 3.0 * std_r
            for idx_v, v in zip(nis, nvs):
                if v < n_th and v < n_zth:
                    neg_keep.append(int(idx_v))
                    neg_sq += v * v
                    neg_sum += -v
            if not neg_keep and nvs[0] < 0.0:
                neg_keep = [int(nis[0])]
                neg_sq = nvs[0] * nvs[0]
                neg_sum = -nvs[0]
            neg_e = p_scale * neg_sq / te if neg_keep else 0.0
            neg_mean = neg_sum / len(neg_keep) if neg_keep else 0.0

            if pos_e >= neg_e and pos_e >= min_energy_frac and pos_z >= z_req and pos_keep:
                r_pos = ("boost", pos_keep, min(1.0, pos_e), pos_mean)
            elif neg_e > pos_e and neg_e >= min_energy_frac and neg_z >= z_req and neg_keep:
                r_pos = ("suppress", neg_keep, min(1.0, neg_e), neg_mean)
            else:
                r_pos = ("none", [], min(1.0, max(pos_e, neg_e)), 0.0)

            if neg_e >= pos_e and neg_e >= min_energy_frac and neg_z >= z_req and neg_keep:
                r_neg = ("boost", neg_keep, min(1.0, neg_e), neg_mean)
            elif pos_e > neg_e and pos_e >= min_energy_frac and pos_z >= z_req and pos_keep:
                r_neg = ("suppress", pos_keep, min(1.0, pos_e), pos_mean)
            else:
                r_neg = ("none", [], min(1.0, max(pos_e, neg_e)), 0.0)

            out.append((r_pos, r_neg))
    return out


def _select_sharp_targets(
    u_vec: np.ndarray,
    *,
    d_model: int = 0,
    max_targets: int = 6,
    min_energy_frac: float = 0.15,
    min_z: float = 5.0,
) -> tuple[str, list[int], float, float]:
    """From a `[C]` logit projection vector, check Parseval-normalized sharpness on a small target set.

    In `d`-dimensional residual space with `C >> d` output classes (e.g. `d=512, C=50000`), even a
    vector 100% aligned with one `W_U` row has raw energy share `~ d / C` (~1.0%) because of the
    `C / d` Parseval overcompleteness factor. Scaling raw energy by `max(1, C / d)` makes the
    concentration threshold invariant across both tiny (`C <= d`) and LM-scale (`C >> d`) models,
    and pairing with a tail z-score floor (`min_z`) rejects heavy-tailed random noise.

    Returns `(polarity, target_ids, parseval_energy, mean_top_logit)`.
    """
    u64 = u_vec.astype(np.float64)
    tot_e = float(np.sum(u64 ** 2))
    if tot_e < 1e-12:
        return "none", [], 0.0, 0.0
    C = len(u64)
    k = min(max_targets, C)
    mu = float(u64.mean())
    std = float(u64.std()) + 1e-12
    # Parseval overcompleteness factor: 1 when C <= d, C / d when C > d
    p_scale = float(C / d_model) if (d_model > 0 and C > d_model) else 1.0

    pos_idx = np.argpartition(-u64, k - 1)[:k]
    pos_idx = pos_idx[np.argsort(-u64[pos_idx])]
    pos_vals = u64[pos_idx]
    pos_z = float((pos_vals[0] - mu) / std) if len(pos_vals) else 0.0
    pos_keep = [int(i) for i, v in zip(pos_idx.tolist(), pos_vals.tolist()) if v > 0.65 * float(pos_vals[0]) and v > mu + 3.0 * std]
    if not pos_keep and pos_vals[0] > 0:
        pos_keep = [int(pos_idx[0])]
    pos_e = float(p_scale * np.sum(u64[pos_keep] ** 2) / tot_e) if pos_keep else 0.0

    neg_idx = np.argpartition(u64, k - 1)[:k]
    neg_idx = neg_idx[np.argsort(u64[neg_idx])]
    neg_vals = u64[neg_idx]
    neg_z = float((mu - neg_vals[0]) / std) if len(neg_vals) else 0.0
    neg_keep = [int(i) for i, v in zip(neg_idx.tolist(), neg_vals.tolist()) if v < 0.65 * float(neg_vals[0]) and v < mu - 3.0 * std]
    if not neg_keep and neg_vals[0] < 0:
        neg_keep = [int(neg_idx[0])]
    neg_e = float(p_scale * np.sum(u64[neg_keep] ** 2) / tot_e) if neg_keep else 0.0

    # At small C (e.g. C <= 32), z-score is bounded by sqrt(C - 1), so cap z_req cleanly!
    z_req = min(min_z, max(1.5, 0.55 * math.sqrt(max(1, C - 1)))) if C <= 64 else min_z
    if pos_e >= neg_e and pos_e >= min_energy_frac and pos_z >= z_req and pos_keep:
        return "boost", pos_keep, min(1.0, pos_e), float(np.mean(u64[pos_keep]))
    if neg_e > pos_e and neg_e >= min_energy_frac and neg_z >= z_req and neg_keep:
        return "suppress", neg_keep, min(1.0, neg_e), float(np.mean(-u64[neg_keep]))
    return "none", [], min(1.0, max(pos_e, neg_e)), 0.0


def _excess_kurtosis(mat_nt: np.ndarray) -> np.ndarray:
    """Excess kurtosis per column `[N, U]` -> `[U]`."""
    xc = mat_nt - mat_nt.mean(axis=0, keepdims=True)
    v = np.maximum(np.mean(xc ** 2, axis=0), 1e-12)
    return np.mean(xc ** 4, axis=0) / (v ** 2) - 3.0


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


def _filter_downstream_inject(
    lst: asm.Listing,
    inject_resid: dict[tuple[int, str], torch.Tensor] | None,
    min_site_idx: int,
) -> dict[tuple[int, str], torch.Tensor] | None:
    """Keep only `inject_resid` entries at sites `>= min_site_idx` so resumed runs never double-inject."""
    if not inject_resid:
        return None
    order = interp._site_order(lst.n_layers, lst.mlp_dim)
    out: dict[tuple[int, str], torch.Tensor] = {}
    for (li, ki), vt in inject_resid.items():
        s_i = f"L{li} mlp" if (ki == "mlp" and lst.mlp_dim > 0) else f"L{li} attn"
        if order.get(s_i, -1) >= min_site_idx:
            out[(li, ki)] = vt
    return out or None


def _try_single_site_delta_spec(
    lst: asm.Listing,
    ablate: dict[str, Any] | None,
    extra_inject: dict[tuple[int, str], torch.Tensor] | None = None,
    patch_route: dict | None = None,
    patch_B: dict | None = None,
) -> tuple[int, str, list[tuple[int, Any]]] | None:
    """If an intervention only touches OV or MLP units at ONE `(layer, sublayer)`, return `(l, sub, col_vals)`."""
    if patch_route or patch_B:
        return None
    target_l: int | None = None
    target_sub: str | None = None
    col_vals: list[tuple[int, Any]] = []
    if ablate:
        for k_ab, v_ab in ablate.items():
            parts = str(k_ab).split()
            if len(parts) != 3 or not parts[0].startswith("L"):
                return None
            l = int(parts[0][1:])
            if not (0 <= l < lst.n_layers):
                return None
            ly = lst.layers[l]
            if parts[1] == "OV" and "." in parts[2]:
                h, c = (int(z) for z in parts[2].split(".", 1))
                if not (0 <= h < ly.heads and 0 <= c < ly.head_dim):
                    return None
                sub = "attn"
                col = h * ly.head_dim + c
            elif parts[1] == "MLP":
                m = int(parts[2])
                if not (0 <= m < ly.mlp.shape[0]):
                    return None
                sub = "mlp"
                col = m
            else:
                return None
            if target_l is None:
                target_l, target_sub = l, sub
            elif l != target_l or sub != target_sub:
                return None
            col_vals.append((col, v_ab))
    if extra_inject:
        for (l_i, sub_i) in extra_inject:
            if target_l is None:
                target_l, target_sub = int(l_i), str(sub_i)
            elif int(l_i) != target_l or str(sub_i) != target_sub:
                return None
    if target_l is None or target_sub is None:
        return None
    return target_l, target_sub, col_vals


def _run_single_site_delta_chunk(
    lst: asm.Listing,
    prep: interp.PreparedListing,
    x_chunk: torch.Tensor,
    base_run: interp.Run,
    b0: int,
    b1: int,
    spec: tuple[int, str, list[tuple[int, Any]]],
    *,
    extra_inj_chunk: torch.Tensor | None,
    base_inject_chunk: dict[tuple[int, str], torch.Tensor] | None,
    dev: torch.device,
    dt: torch.dtype,
    return_hidden: bool = False,
) -> torch.Tensor | None:
    """Rank-`k` single-site OV/MLP delta skip: compute `+delta` and advance directly to `next_site`."""
    l, sublayer, col_vals = spec
    act_key = "ov" if sublayer == "attn" else "mlp"
    if l >= len(base_run.layers) or act_key not in base_run.layers[l]:
        return None
    order = interp._site_order(lst.n_layers, lst.mlp_dim)
    site_names = list(order)
    site = f"L{l} {sublayer}"
    if site not in order:
        return None
    site_idx = order[site]
    next_idx = site_idx + 1
    next_site = site_names[next_idx]
    use_br = lst.routing_block_size > 0
    if use_br:
        if getattr(base_run, "br_banks", None) is None or getattr(base_run, "br_state", None) is None:
            return None
    else:
        if next_site not in base_run.resid:
            return None

    act_base = base_run.layers[l][act_key][b0:b1]
    B_c, Tq = int(act_base.shape[0]), int(act_base.shape[1])
    delta: torch.Tensor | None = None
    if col_vals:
        cols = [c for c, _ in col_vals]
        base_cols = act_base[:, :, cols].to(device=dev, dtype=dt)  # [B_c, Tq, k]
        vals_list: list[torch.Tensor] = []
        for _, v in col_vals:
            if isinstance(v, torch.Tensor):
                vt = v if (v.device == dev and v.dtype == dt) else v.to(device=dev, dtype=dt)
                if vt.ndim == 0:
                    vt = vt.expand(B_c, Tq)
                elif vt.ndim == 1:
                    if int(vt.shape[0]) == Tq:
                        vt = vt.unsqueeze(0).expand(B_c, Tq)
                    elif int(vt.shape[0]) == 1:
                        vt = vt.expand(B_c, Tq)
                    else:
                        vt = vt[-1:].unsqueeze(0).expand(B_c, Tq)
                else:
                    if int(vt.shape[1]) != Tq and Tq == 1:
                        vt = vt[:, -1:]
                    if int(vt.shape[0]) == 1 and B_c > 1:
                        vt = vt.expand(B_c, Tq)
                vals_list.append(vt)
            else:
                vals_list.append(torch.full((B_c, Tq), float(v), device=dev, dtype=dt))
        val_cols = torch.stack(vals_list, dim=-1)  # [B_c, Tq, k]
        pl = prep.layers[l]
        if sublayer == "attn":
            W_out = pl.Wo if pl.Wo is not None else torch.as_tensor(
                np.ascontiguousarray(lst.layers[l].ov[:, :, 2].reshape(-1, lst.d)), device=dev, dtype=dt
            )
        else:
            W_out = pl.W_mlp_d if pl.W_mlp_d is not None else torch.as_tensor(
                np.ascontiguousarray(lst.layers[l].mlp[:, 2]), device=dev, dtype=dt
            )
        cols_t = torch.as_tensor(cols, device=dev, dtype=torch.long)
        delta = (val_cols - base_cols) @ W_out.index_select(0, cols_t)

    if extra_inj_chunk is not None:
        inj_t = extra_inj_chunk if (extra_inj_chunk.device == dev and extra_inj_chunk.dtype == dt) else extra_inj_chunk.to(device=dev, dtype=dt)
        if int(inj_t.shape[1]) != Tq and Tq == 1:
            inj_t = inj_t[:, -1:]
        delta = inj_t if delta is None else (delta + inj_t)
    if delta is None:
        return None

    down_inj = _filter_downstream_inject(lst, base_inject_chunk, next_idx)
    if use_br:
        base_c = _slice_br_run(base_run, b0, b1, dev, dt, (site, next_site))
        ns, br_init = interp.br_state_with_delta(lst, base_c, site, delta)
        return interp.interpret(
            lst, x_chunk, start_site=ns, br_init=br_init,
            inject_resid=down_inj, logits_only=True, return_hidden=return_hidden, prepared=prep,
        ).logits

    r_next = base_run.resid[next_site][b0:b1].to(device=dev, dtype=dt) + delta
    if next_site == "output":
        nr_out = F.rms_norm(r_next, (lst.d,), None, interp.EPS)
        if return_hidden:
            return nr_out[:, -1:] if lst.readout == "last" else nr_out
        lg_out = nr_out @ prep.reads.T
        return lg_out[:, -1] if lst.readout == "last" else lg_out
    return interp.interpret(
        lst, x_chunk, start_site=next_site, r_init=r_next,
        inject_resid=down_inj, logits_only=True, return_hidden=return_hidden, prepared=prep,
    ).logits


# --- Ensemble Recruitment & Bulk Mechanistic Detectors (Pillars 3A / 3B / 3C) -------------------


@torch.no_grad()
def recruit_units_for_features(
    lst: asm.Listing,
    base_run: interp.Run,
    layer: int,
    feats_tr: np.ndarray,
    feats_va: np.ndarray,
    vs: int,
    seed_units: list[str],
    excluded_units: set[str],
    *,
    min_r2_tr: float = 0.35,
    min_r2_va: float = 0.30,
    max_units: int = 48,
    device: torch.device | None = None,
) -> list[str]:
    """Recruit co-firing OV/MLP units in `layer` via exact train-only QR OLS `R^2` + held-out verify.

    Strictly zero `x_val` peeking:
    1. Computes exact OLS `R^2` of `feats_tr` (`[:vs]`) against ALL live unexcluded OV and MLP
       units in `layer` via reduced QR decomposition (`< 0.5 ms` on GPU for 2,176 units).
    2. Selects top candidates with `r2_tr >= min_r2_tr` (up to `max_units - len(seed_units)`).
    3. Fits OLS weights strictly on `[:vs]`, predicts on `feats_va` (`[vs:]`), and keeps ONLY
       recruits whose held-out `r2_va >= min_r2_va`.
    """
    dedup_seeds: list[str] = []
    seed_base: set[str] = set()
    for u in seed_units:
        bu = str(u).rstrip("+-")
        if bu not in seed_base:
            seed_base.add(bu)
            dedup_seeds.append(str(u))

    budget = max(0, int(max_units) - len(dedup_seeds))
    if budget <= 0 or not (0 <= layer < lst.n_layers):
        return dedup_seeds

    ly = lst.layers[layer]
    ly_run = base_run.layers[layer] if layer < len(base_run.layers) else {}
    excl_base = {str(u).rstrip("+-") for u in excluded_units} | seed_base

    cand_names: list[str] = []
    ov_idx: list[int] = []
    mlp_idx: list[int] = []

    ov_t = ly_run.get("ov")
    if isinstance(ov_t, torch.Tensor):
        H, D = ly.heads, ly.head_dim
        ov_live = ly.ov[:, :, 2].any(axis=-1).reshape(-1)
        for u in np.flatnonzero(ov_live).tolist():
            h_i, c_i = divmod(int(u), D)
            uname = f"L{layer} OV {h_i}.{c_i}"
            if uname not in excl_base:
                cand_names.append(uname)
                ov_idx.append(int(u))

    mlp_t = ly_run.get("mlp")
    if isinstance(mlp_t, torch.Tensor) and ly.mlp.shape[0] > 0:
        mlp_live = ly.mlp[:, 2].any(axis=-1)
        for m in np.flatnonzero(mlp_live).tolist():
            uname = f"L{layer} MLP {int(m)}"
            if uname not in excl_base:
                cand_names.append(uname)
                mlp_idx.append(int(m))

    if not cand_names:
        return dedup_seeds

    # Choose compute device (CUDA for GPU QR; CPU for CPU/MPS since MPS lacks QR/pinv)
    if device is not None and device.type == "cuda":
        calc_dev = device
    elif isinstance(ov_t, torch.Tensor) and ov_t.device.type == "cuda":
        calc_dev = ov_t.device
    else:
        calc_dev = torch.device("cpu")

    ref_t = ov_t if isinstance(ov_t, torch.Tensor) else mlp_t
    assert isinstance(ref_t, torch.Tensor)
    B_tot, Tq = int(ref_t.shape[0]), int(ref_t.shape[1])
    if vs <= 0 or vs >= B_tot:
        return dedup_seeds

    f_tr_arr = np.asarray(feats_tr, dtype=np.float32)
    f_va_arr = np.asarray(feats_va, dtype=np.float32)
    if f_tr_arr.ndim == 3 and Tq == 1 and f_tr_arr.shape[1] > 1:
        f_tr_arr = f_tr_arr[:, -1:, :]
        f_va_arr = f_va_arr[:, -1:, :]
    if f_tr_arr.ndim == 1:
        f_tr_arr = f_tr_arr[:, None]
        f_va_arr = f_va_arr[:, None]
    F_dim = int(f_tr_arr.shape[-1])
    X_tr = torch.as_tensor(np.ascontiguousarray(f_tr_arr.reshape(-1, F_dim)), dtype=torch.float32, device=calc_dev)
    X_va = torch.as_tensor(np.ascontiguousarray(f_va_arr.reshape(-1, F_dim)), dtype=torch.float32, device=calc_dev)

    a_tr_parts: list[torch.Tensor] = []
    a_va_parts: list[torch.Tensor] = []
    if ov_idx and isinstance(ov_t, torch.Tensor):
        oi = torch.as_tensor(ov_idx, dtype=torch.long, device=ov_t.device)
        a_tr_parts.append(ov_t[:vs].index_select(-1, oi).reshape(-1, len(ov_idx)).to(device=calc_dev, dtype=torch.float32))
        a_va_parts.append(ov_t[vs:].index_select(-1, oi).reshape(-1, len(ov_idx)).to(device=calc_dev, dtype=torch.float32))
    if mlp_idx and isinstance(mlp_t, torch.Tensor):
        mi = torch.as_tensor(mlp_idx, dtype=torch.long, device=mlp_t.device)
        a_tr_parts.append(mlp_t[:vs].index_select(-1, mi).reshape(-1, len(mlp_idx)).to(device=calc_dev, dtype=torch.float32))
        a_va_parts.append(mlp_t[vs:].index_select(-1, mi).reshape(-1, len(mlp_idx)).to(device=calc_dev, dtype=torch.float32))

    A_tr = torch.cat(a_tr_parts, dim=1) if len(a_tr_parts) > 1 else a_tr_parts[0]
    A_va = torch.cat(a_va_parts, dim=1) if len(a_va_parts) > 1 else a_va_parts[0]
    if X_tr.shape[0] != A_tr.shape[0] or X_va.shape[0] != A_va.shape[0]:
        return dedup_seeds

    X_tr_mean = X_tr.mean(dim=0, keepdim=True)
    X_tr_c = X_tr - X_tr_mean
    col_norm = X_tr_c.norm(dim=0)
    keep_f = col_norm > 1e-7
    if not bool(keep_f.any().item()):
        return dedup_seeds
    X_tr_c = X_tr_c[:, keep_f]
    X_va_c = (X_va - X_tr_mean)[:, keep_f]

    A_tr_mean = A_tr.mean(dim=0, keepdim=True)
    A_tr_c = A_tr - A_tr_mean
    sst_tr = A_tr_c.square().sum(dim=0)

    # Exact 3-line reduced QR OLS R^2 on train split `[:vs]` (filtering rank-deficient columns)
    Q, R = torch.linalg.qr(X_tr_c, mode="reduced")
    r_diag = R.diagonal().abs()
    r_tol = r_diag.max().clamp_min(1e-12) * 1e-5
    rank_ok = r_diag > r_tol
    if not bool(rank_ok.any().item()):
        return dedup_seeds
    Q_eff = Q[:, rank_ok]
    r2_tr = torch.where(
        sst_tr > 1e-10,
        (Q_eff.T @ A_tr_c).square().sum(dim=0) / sst_tr.clamp_min(1e-12),
        torch.zeros_like(sst_tr),
    )

    cand_mask = r2_tr >= float(min_r2_tr)
    if not bool(cand_mask.any().item()):
        return dedup_seeds
    hit_idx = cand_mask.nonzero(as_tuple=False).flatten()
    hit_scores = r2_tr.index_select(0, hit_idx)
    k_sel = min(budget, int(hit_idx.numel()))
    top_pos = torch.topk(hit_scores, k=k_sel, largest=True, sorted=True).indices
    rec_idx = hit_idx.index_select(0, top_pos)

    # Fit OLS strictly on `[:vs]` for ONLY train-selected recruits, evaluate strictly on `[vs:]`
    A_tr_sel = A_tr_c.index_select(1, rec_idx)
    A_va_sel = A_va.index_select(1, rec_idx)
    W_rec = torch.linalg.pinv(X_tr_c) @ A_tr_sel  # [F_eff, k_sel]
    A_va_hat = X_va_c @ W_rec + A_tr_mean.index_select(1, rec_idx)
    sse_va = (A_va_sel - A_va_hat).square().sum(dim=0)
    sst_va = (A_va_sel - A_va_sel.mean(dim=0, keepdim=True)).square().sum(dim=0)
    r2_va = torch.where(
        sst_va > 1e-10,
        1.0 - sse_va / sst_va.clamp_min(1e-12),
        torch.zeros_like(sst_va),
    )

    rec_idx_cpu = rec_idx.cpu().tolist()
    r2_va_cpu = r2_va.cpu().tolist()
    out = list(dedup_seeds)
    for ci, rv in zip(rec_idx_cpu, r2_va_cpu):
        if rv >= float(min_r2_va):
            out.append(cand_names[int(ci)])
    return out


def _batch_pos_r2(y_c: np.ndarray, y_ss: float, F_mat: np.ndarray) -> np.ndarray:
    """Exact positive-slope OLS `R^2` for each candidate row of `F_mat` `[C, N]` vs centered `y_c` `[N]`."""
    if y_ss < 1e-12 or F_mat.shape[0] == 0:
        return np.zeros(F_mat.shape[0], dtype=np.float64)
    Fc = F_mat - F_mat.mean(axis=1, keepdims=True)
    f_ss = np.einsum("cn,cn->c", Fc, Fc)
    dots = Fc @ y_c
    valid = (f_ss > 1e-12) & (dots > 0.0)
    out = np.zeros(F_mat.shape[0], dtype=np.float64)
    out[valid] = (dots[valid] * dots[valid]) / (f_ss[valid] * y_ss)
    return out


def _heldout_r2_1d(f_tr: np.ndarray, y_tr: np.ndarray, f_va: np.ndarray, y_va: np.ndarray) -> float:
    """Fit 1D OLS `(slope, intercept)` strictly on train `(f_tr, y_tr)` and return held-out `R^2`."""
    xt = f_tr.reshape(-1).astype(np.float64)
    yt = y_tr.reshape(-1).astype(np.float64)
    xv = f_va.reshape(-1).astype(np.float64)
    yv = y_va.reshape(-1).astype(np.float64)
    xm, ym = float(xt.mean()), float(yt.mean())
    xc, yc = xt - xm, yt - ym
    xss = float(np.dot(xc, xc))
    if xss < 1e-12:
        return 0.0
    slope = float(np.dot(xc, yc)) / xss
    y_hat = ym + slope * (xv - xm)
    sst = float(np.sum((yv - yv.mean()) ** 2))
    if sst < 1e-12:
        return 0.0
    sse = float(np.sum((yv - y_hat) ** 2))
    return float(1.0 - sse / sst)


@torch.no_grad()
def _extract_slens_peaks_batch(
    V_t: torch.Tensor,
    *,
    max_tokens: int = 12,
    row_chunk: int = 256,
) -> list[tuple[list[int], list[int]]]:
    """On-device sharp positive/negative token peak extractor (zero `[K, V]` CPU copy)."""
    K_rows, V = int(V_t.shape[0]), int(V_t.shape[1])
    out: list[tuple[list[int], list[int]]] = [([], []) for _ in range(K_rows)]
    if K_rows == 0 or V < 2:
        return out
    k_lim = min(V, max_tokens + 4)
    z_min = 3.0 if V >= 256 else (2.0 if V >= 32 else 1.4)

    def _pick_peak(vals_np: np.ndarray, idx_np: np.ndarray) -> list[int]:
        hi = int(np.sum(vals_np >= z_min))
        if hi < 1:
            return []
        m_cap = min(hi, max_tokens)
        if m_cap == 1:
            return [int(idx_np[0])]
        # Look for a clean spectral drop inside `[1..m_cap]`
        best_k = m_cap
        best_ratio = 1.25
        for kk in range(1, min(m_cap + 1, len(vals_np))):
            if kk < len(vals_np):
                nxt = max(float(vals_np[kk]), 0.1)
                ratio = float(vals_np[kk - 1]) / nxt
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_k = kk
        return [int(i) for i in idx_np[:best_k].tolist()]

    for s in range(0, K_rows, row_chunk):
        e = min(K_rows, s + row_chunk)
        vf = V_t[s:e].float()
        vc = vf - vf.mean(dim=-1, keepdim=True)
        std = vc.square().mean(dim=-1).sqrt()
        alive = (std >= 1e-6).nonzero(as_tuple=False).flatten()
        if alive.numel() == 0:
            continue
        z_sub = vc.index_select(0, alive) / std.index_select(0, alive).unsqueeze(-1)
        p_vals, p_idx = torch.topk(z_sub, k_lim, dim=-1, largest=True, sorted=True)
        n_vals, n_idx = torch.topk(-z_sub, k_lim, dim=-1, largest=True, sorted=True)
        alive_cpu = alive.cpu().tolist()
        pv_np, pi_np = p_vals.cpu().numpy(), p_idx.cpu().numpy()
        nv_np, ni_np = n_vals.cpu().numpy(), n_idx.cpu().numpy()
        for r_i, orig_r in enumerate(alive_cpu):
            out[s + int(orig_r)] = (
                _pick_peak(pv_np[r_i], pi_np[r_i]),
                _pick_peak(nv_np[r_i], ni_np[r_i]),
            )
    return out


def _r_read_batch_tensor_for_layer(
    rs_lenses: lens.RSLenses | None,
    l: int,
    site: str,
    W_read: np.ndarray,
    W_U_dt: torch.Tensor,
    *,
    bank_w: float = 1.0,
) -> torch.Tensor:
    """Batched on-device R-lens read projection `W_read @ G.T @ R.T @ W_U.T` (reusing `rs_lenses` cache)."""
    dev = W_U_dt.device
    dt = W_U_dt.dtype
    if W_read.shape[0] == 0:
        return torch.empty((0, int(W_U_dt.shape[0])), dtype=dt, device=dev)
    if rs_lenses is None:
        vt = torch.as_tensor(np.ascontiguousarray(W_read * bank_w, dtype=np.float32), device=dev, dtype=dt)
        return vt @ W_U_dt.T
    return rs_lenses.r_read_batch_tensor(l, site, W_read, W_U_dt)


def _unit_dof_by_name(lst: asm.Listing, uid: str, eps: float = 1e-4) -> int:
    parts = str(uid).rstrip("+-").split()
    if len(parts) != 3 or not parts[0].startswith("L"):
        return 1
    l = int(parts[0][1:])
    if not (0 <= l < lst.n_layers):
        return 1
    ly = lst.layers[l]
    if parts[1] == "OV" and "." in parts[2]:
        h, c = (int(z) for z in parts[2].split(".", 1))
        return _ov_unit_dof(ly, h, c, eps=eps)
    if parts[1] == "MLP":
        return _mlp_unit_dof(ly, int(parts[2]), eps=eps)
    return 1


def _unit_write_vec_by_name(lst: asm.Listing, uid: str) -> tuple[int, str, np.ndarray] | None:
    s_raw = str(uid)
    sgn = -1.0 if s_raw.endswith("-") else 1.0
    parts = s_raw.rstrip("+-").split()
    if len(parts) != 3 or not parts[0].startswith("L"):
        return None
    l = int(parts[0][1:])
    if not (0 <= l < lst.n_layers):
        return None
    ly = lst.layers[l]
    if parts[1] == "OV" and "." in parts[2]:
        h, c = (int(z) for z in parts[2].split(".", 1))
        return (l, "attn", ly.ov[h, c, 2].astype(np.float64) * sgn)
    if parts[1] == "MLP":
        m = int(parts[2])
        return (l, "mlp", ly.mlp[m, 2].astype(np.float64) * sgn)
    return None


def _stream_lag_toks(
    stream_stats: Any | None,
    l: int,
    kind: str,
    unit_idx: int,
    pole_sgn: int,
    lag: int,
    max_tokens: int,
) -> list[int]:
    if stream_stats is None:
        return []
    lt = getattr(stream_stats, "lag_triggers", None)
    if not lt:
        return []
    entries = lt.get((l, kind, unit_idx, pole_sgn, lag))
    if not entries:
        return []
    return [int(tid) for tid, prec, rec in entries[:max_tokens] if prec >= 0.08 or rec >= 0.08]


def _make_isin_lut(vocab_sz: int, *arrs: np.ndarray) -> np.ndarray:
    """Allocate a reusable boolean LUT with `lut[-1]` permanently False for `-1` lag padding."""
    hi = max(1, int(vocab_sz))
    for a in arrs:
        if a.size:
            m = int(a.max()) + 1
            if m > hi:
                hi = m
    return np.zeros(hi + 1, dtype=bool)


def _fast_isin(
    arr: np.ndarray,
    tids: Sequence[int] | np.ndarray,
    lut: np.ndarray | None = None,
) -> np.ndarray:
    """O(N) membership mask replacing `np.isin` for integer token arrays (handles `-1` lag padding)."""
    if isinstance(tids, np.ndarray):
        n = int(tids.size)
        if n == 0:
            return np.zeros(arr.shape, dtype=bool)
        if n <= 4:
            tl = tids.tolist()
            if n == 1:
                return arr == tl[0]
            if n == 2:
                return (arr == tl[0]) | (arr == tl[1])
            if n == 3:
                return (arr == tl[0]) | (arr == tl[1]) | (arr == tl[2])
            return (arr == tl[0]) | (arr == tl[1]) | (arr == tl[2]) | (arr == tl[3])
    else:
        n = len(tids)
        if n == 0:
            return np.zeros(arr.shape, dtype=bool)
        if n == 1:
            return arr == tids[0]
        if n == 2:
            return (arr == tids[0]) | (arr == tids[1])
        if n == 3:
            return (arr == tids[0]) | (arr == tids[1]) | (arr == tids[2])
        if n == 4:
            return (arr == tids[0]) | (arr == tids[1]) | (arr == tids[2]) | (arr == tids[3])

    if lut is not None:
        lim = int(lut.shape[0]) - 1
        if isinstance(tids, np.ndarray):
            valid_t = tids[(tids >= 0) & (tids < lim)]
            if valid_t.size == 0:
                return np.zeros(arr.shape, dtype=bool)
        else:
            valid_t = [int(t) for t in tids if 0 <= int(t) < lim]
            if not valid_t:
                return np.zeros(arr.shape, dtype=bool)
        lut[valid_t] = True
        try:
            out = lut[arr]
        finally:
            lut[valid_t] = False
        return out
    return np.isin(arr, tids)


def _build_token_index(x_arr: np.ndarray) -> dict[int, np.ndarray]:
    """Map each non-negative token ID in `x_arr` to its flat positions (zero-copy index views)."""
    xf = x_arr.reshape(-1)
    if xf.size == 0:
        return {}
    valid_idx = np.nonzero(xf >= 0)[0]
    if valid_idx.size == 0:
        return {}
    vals = xf[valid_idx]
    order = np.argsort(vals, kind="mergesort")
    s_vals = vals[order]
    s_idx = valid_idx[order]
    u_toks, starts, counts = np.unique(s_vals, return_index=True, return_counts=True)
    return {
        int(t): s_idx[int(st) : int(st + cnt)]
        for t, st, cnt in zip(u_toks.tolist(), starts.tolist(), counts.tolist())
    }


def _bin_pos_r2(n: int, s: float, N: int, y_ss: float) -> float:
    """Exact positive-slope OLS R^2 of a binary indicator with `n` ones and `s = sum(y_c[m])`."""
    if n <= 0 or n >= N or s <= 0.0 or y_ss < 1e-12:
        return 0.0
    return (N * s * s) / (n * (N - n) * y_ss)


def _greedy_prune_tokens(
    toks: Sequence[int],
    pos_map: dict[int, np.ndarray],
    y_c: np.ndarray,
    y_ss: float,
    *,
    max_tokens: int,
    first_min_r2: float = 0.08,
    min_gain: float = 0.02,
    allow_weak_seed: bool = False,
) -> list[int]:
    """Greedily add ranked tokens in order, keeping `t_i` iff `ΔR² >= min_gain`.

    Always keeps the leading token `t0` if its standalone `r2_tr >= first_min_r2`.
    """
    if not toks or y_ss < 1e-12:
        return []
    N = int(y_c.size)
    uniq = list(dict.fromkeys(int(t) for t in toks))[:max_tokens]
    stats: list[tuple[int, int, float, float]] = []
    for t in uniq:
        p_idx = pos_map.get(t)
        if p_idx is None:
            continue
        n_t = int(p_idx.size)
        if n_t <= 0 or n_t >= N:
            continue
        s_t = float(y_c[p_idx].sum())
        if s_t <= 0.0:
            continue
        stats.append((t, n_t, s_t, _bin_pos_r2(n_t, s_t, N, y_ss)))
    if not stats:
        return []

    kept: list[int] = []
    cur_n = 0
    cur_s = 0.0
    cur_r2 = 0.0

    seed_pos = -1
    for i, (_, _, _, r2_t) in enumerate(stats):
        if r2_t >= first_min_r2:
            seed_pos = i
            break

    if seed_pos >= 0:
        t0, n0, s0, r2_0 = stats[seed_pos]
        kept.append(t0)
        cur_n, cur_s, cur_r2 = n0, s0, r2_0
        for i, (t, n_t, s_t, _) in enumerate(stats):
            if i == seed_pos:
                continue
            new_n = cur_n + n_t
            new_s = cur_s + s_t
            new_r2 = _bin_pos_r2(new_n, new_s, N, y_ss)
            if new_r2 - cur_r2 >= min_gain:
                kept.append(t)
                cur_n, cur_s, cur_r2 = new_n, new_s, new_r2
        return kept

    for t, n_t, s_t, _ in stats:
        new_n = cur_n + n_t
        new_s = cur_s + s_t
        new_r2 = _bin_pos_r2(new_n, new_s, N, y_ss)
        if new_r2 - cur_r2 >= min_gain:
            kept.append(t)
            cur_n, cur_s, cur_r2 = new_n, new_s, new_r2
    if kept:
        return kept
    if allow_weak_seed:
        best_t, _, _, best_r2 = max(stats, key=lambda z: z[3])
        if best_r2 > 0.002:
            return [best_t]
    return []


def _desc_dof(desc: tuple[Any, ...]) -> int:
    """Exact `shrdlu.expr_dof` computed directly on a lightweight raw factor descriptor."""
    tag = desc[0]
    if tag == "tok":
        lag = int(desc[1])
        return 1 + (0 if lag == 0 else 2) + len(desc[2])
    if tag == "seed":
        lag, is_bool = int(desc[1]), bool(desc[3])
        base = 0 if lag == 0 else 2
        return base if is_bool else (base + 2)
    if tag == "cont":
        return 0 if int(desc[2]) > 0 else 2
    if tag in ("and", "or"):
        return 1 + _desc_dof(desc[1]) + _desc_dof(desc[2])
    if tag in ("and_not", "if0"):
        return 2 + _desc_dof(desc[1]) + _desc_dof(desc[2])
    return 1


def _materialize_desc(
    desc: tuple[Any, ...],
    in_set_fn: Callable[[Any, list[int]], Any],
) -> Any:
    """Materialize a winning raw factor descriptor into its final `shrdlu` AST."""
    tag = desc[0]
    if tag == "tok":
        lag = int(desc[1])
        stream_ex: Any = "in" if lag == 0 else ["shift", lag, "in"]
        return in_set_fn(stream_ex, list(desc[2]))
    if tag == "seed":
        lag, sn, is_bool = int(desc[1]), str(desc[2]), bool(desc[3])
        base_ex: Any = sn if lag == 0 else ["shift", lag, sn]
        return base_ex if is_bool else [">", base_ex, 0.5]
    if tag == "cont":
        sn, v_sgn = str(desc[1]), int(desc[2])
        return sn if v_sgn > 0 else ["-", 0, sn]
    if tag == "and":
        return ["and", _materialize_desc(desc[1], in_set_fn), _materialize_desc(desc[2], in_set_fn)]
    if tag == "and_not":
        return ["and", _materialize_desc(desc[1], in_set_fn), ["not", _materialize_desc(desc[2], in_set_fn)]]
    if tag == "or":
        return ["or", _materialize_desc(desc[1], in_set_fn), _materialize_desc(desc[2], in_set_fn)]
    if tag == "if0":
        return ["if", _materialize_desc(desc[1], in_set_fn), _materialize_desc(desc[2], in_set_fn), 0]
    raise ValueError(f"unknown factor descriptor tag: {tag!r}")


def _eval_desc_split(
    desc: tuple[Any, ...],
    x_lags: dict[int, np.ndarray],
    stream_info: dict[str, dict[str, Any]],
    split: str,
    lut: np.ndarray,
) -> np.ndarray:
    """Evaluate a winning raw factor descriptor into float64 features on the requested split."""
    tag = desc[0]
    if tag == "tok":
        return _fast_isin(x_lags[int(desc[1])], desc[2], lut).astype(np.float64)
    if tag == "seed":
        lag, sn = int(desc[1]), str(desc[2])
        arr = stream_info[sn][f"bool_{split}"].astype(np.float64)
        return arr if lag == 0 else _shift_array(arr, lag)
    if tag == "cont":
        sn, v_sgn = str(desc[1]), int(desc[2])
        return stream_info[sn][f"act_{split}"] * float(v_sgn)
    if tag == "and":
        a = _eval_desc_split(desc[1], x_lags, stream_info, split, lut) > 0.5
        b = _eval_desc_split(desc[2], x_lags, stream_info, split, lut) > 0.5
        return (a & b).astype(np.float64)
    if tag == "and_not":
        a = _eval_desc_split(desc[1], x_lags, stream_info, split, lut) > 0.5
        b = _eval_desc_split(desc[2], x_lags, stream_info, split, lut) > 0.5
        return (a & (~b)).astype(np.float64)
    if tag == "or":
        a = _eval_desc_split(desc[1], x_lags, stream_info, split, lut) > 0.5
        b = _eval_desc_split(desc[2], x_lags, stream_info, split, lut) > 0.5
        return (a | b).astype(np.float64)
    if tag == "if0":
        g = _eval_desc_split(desc[1], x_lags, stream_info, split, lut) > 0.5
        v = _eval_desc_split(desc[2], x_lags, stream_info, split, lut)
        return np.where(g, v, 0.0)
    raise ValueError(f"unknown factor descriptor tag: {tag!r}")


def _heldout_r2_multi(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    ridge: float = 1e-6,
) -> float:
    """Fit multi-feature OLS strictly on train `(X_tr, y_tr)` (`[N, F]`) and return held-out `R^2`."""
    Xt = np.asarray(X_tr, dtype=np.float64)
    Xv = np.asarray(X_va, dtype=np.float64)
    if Xt.ndim > 2:
        Xt = Xt.reshape(-1, Xt.shape[-1])
        Xv = Xv.reshape(-1, Xv.shape[-1])
    elif Xt.ndim == 1:
        Xt = Xt[:, None]
        Xv = Xv[:, None]
    yt = np.asarray(y_tr, dtype=np.float64).reshape(-1)
    yv = np.asarray(y_va, dtype=np.float64).reshape(-1)
    if Xt.shape[0] != yt.shape[0] or Xv.shape[0] != yv.shape[0] or Xt.shape[1] == 0:
        return 0.0
    sst = float(np.sum((yv - yv.mean()) ** 2))
    if sst < 1e-12:
        return 0.0
    F_dim = Xt.shape[1]
    Xa = np.concatenate([Xt, np.ones((Xt.shape[0], 1), dtype=np.float64)], axis=1)
    Xva = np.concatenate([Xv, np.ones((Xv.shape[0], 1), dtype=np.float64)], axis=1)
    G = Xa.T @ Xa + ridge * np.eye(F_dim + 1, dtype=np.float64)
    G[-1, -1] -= ridge * 0.999
    try:
        w = np.linalg.solve(G, Xa.T @ yt)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(Xa, yt, rcond=None)[0]
    y_hat = Xva @ w
    sse = float(np.sum((yv - y_hat) ** 2))
    return float(1.0 - sse / sst)


def _unsigned_r2_1d(f_tr: np.ndarray, y_c: np.ndarray, y_ss: float) -> float:
    """Exact unsigned 1D OLS `R^2` on train `f_tr` against centered `y_c`."""
    if y_ss < 1e-12:
        return 0.0
    ff = f_tr.reshape(-1).astype(np.float64)
    fc = ff - ff.mean()
    fss = float(np.dot(fc, fc))
    if fss < 1e-12:
        return 0.0
    dot_fy = float(np.dot(fc, y_c))
    return float((dot_fy * dot_fy) / (fss * y_ss))


def _find_best_gated_cont_upgrade(
    pred_desc: tuple[Any, ...],
    f_pred_tr: np.ndarray,
    f_pred_va: np.ndarray,
    a_tr: np.ndarray,
    a_va: np.ndarray,
    r2_pred_tr: float,
    r2_pred_va: float,
    cont_streams: list[tuple[str, dict[str, Any]]],
    *,
    b_dof: int,
    strict_dof: bool,
    min_delta_r2_tr: float = 0.06,
) -> tuple[tuple[Any, ...], np.ndarray, np.ndarray, float, float, str] | None:
    """Mechanism 4: Check if `(if pred cont_stream 0)` beats `pred` by `ΔR²_tr >= 0.06` & improves held-out `r2_va`."""
    if not cont_streams:
        return None
    y_flat = a_tr.reshape(-1).astype(np.float64)
    y_c = y_flat - y_flat.mean()
    y_ss = float(np.dot(y_c, y_c))
    if y_ss < 1e-12:
        return None
    m_tr = f_pred_tr > 0.5
    if int(m_tr.sum()) < 2:
        return None

    best_tr: tuple[float, str, tuple[Any, ...], np.ndarray, dict[str, Any]] | None = None
    for sn, sinfo in cont_streams:
        v_tr = sinfo["act_tr"]
        if v_tr.shape != f_pred_tr.shape:
            continue
        desc_g = ("if0", pred_desc, ("cont", sn, 1))
        if strict_dof and _desc_dof(desc_g) >= b_dof:
            continue
        fg_tr = np.where(m_tr, v_tr, 0.0)
        r2_g_tr = _unsigned_r2_1d(fg_tr, y_c, y_ss)
        if r2_g_tr >= r2_pred_tr + min_delta_r2_tr:
            if best_tr is None or r2_g_tr > best_tr[0]:
                best_tr = (r2_g_tr, sn, desc_g, fg_tr, sinfo)

    if best_tr is None:
        return None
    r2_g_tr, best_sn, desc_g, fg_tr, best_si = best_tr
    fg_va = np.where(f_pred_va > 0.5, best_si["act_va"], 0.0)
    r2_g_va = _heldout_r2_1d(fg_tr, a_tr, fg_va, a_va)
    if r2_g_va > r2_pred_va:
        return (desc_g, fg_tr, fg_va, r2_g_tr, r2_g_va, best_sn)
    return None


def _sim_reset_count(rst_m: np.ndarray) -> np.ndarray:
    """Exact simulation of `shrdlu` `(reset-count rst)` -> `[B, T]` float64."""
    B_s, T_s = rst_m.shape
    out = np.zeros((B_s, T_s), dtype=np.float64)
    cur = np.zeros(B_s, dtype=np.float64)
    for t in range(T_s):
        cur = np.where(rst_m[:, t], 0.0, cur + 1.0)
        out[:, t] = cur
    return out


def _sim_latch_val(w_m: np.ndarray, v_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact simulation of `shrdlu` `(latch w val 'none)` -> `(values [B, T], has_written [B, T])`."""
    B_s, T_s = w_m.shape
    out = np.zeros((B_s, T_s), dtype=np.float64)
    seen = np.zeros((B_s, T_s), dtype=bool)
    cur = np.zeros(B_s, dtype=np.float64)
    has = np.zeros(B_s, dtype=bool)
    for t in range(T_s):
        wt = w_m[:, t]
        cur = np.where(wt, v_arr[:, t], cur)
        has = has | wt
        out[:, t] = cur
        seen[:, t] = has
    return out, seen


def _sim_accum_decay(alpha_c: float, v_arr: np.ndarray) -> np.ndarray:
    """Exact simulation of `shrdlu` `(accum~ alpha_c val)` -> `[B, T]` float64."""
    B_s, T_s = v_arr.shape
    out = np.zeros((B_s, T_s), dtype=np.float64)
    cur = np.zeros(B_s, dtype=np.float64)
    for t in range(T_s):
        cur = alpha_c * cur + v_arr[:, t]
        out[:, t] = cur
    return out


def _sim_kv_get(k_arr: np.ndarray, v_arr: np.ndarray, q_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact simulation of `shrdlu` `(kv-get (kv-store k v) q 'none)` -> `(values [B, T], found [B, T])`."""
    B_s, T_s = k_arr.shape
    tril = np.tril(np.ones((T_s, T_s), dtype=bool))
    valid = (
        tril[None]
        & (q_arr[:, :, None] == k_arr[:, None, :])
        & (q_arr[:, :, None] >= 0)
        & (k_arr[:, None, :] >= 0)
    )
    found = valid.any(axis=-1)
    s_idx = np.arange(T_s, dtype=np.int64)[None, None, :]
    s_star = np.where(valid, s_idx, -1).max(axis=-1)
    s_safe = np.maximum(s_star, 0)
    b_idx = np.arange(B_s, dtype=np.int64)[:, None]
    vals = v_arr[b_idx, s_safe]
    return np.where(found, vals, 0.0), found


def _sim_last_where(pred_k: np.ndarray, val_v: np.ndarray, *, causal: bool) -> tuple[np.ndarray, np.ndarray]:
    """Exact simulation of `shrdlu` `(last-where pred_k val_v 0)` -> `(values [B, T], found [B, T])`."""
    B_s, T_s = pred_k.shape
    if causal:
        return _sim_latch_val(pred_k, val_v)
    s_idx = np.arange(T_s, dtype=np.int64)[None, :]
    last_pos = np.where(pred_k, s_idx, -1).max(axis=1)
    has_any = last_pos >= 0
    b_idx = np.arange(B_s, dtype=np.int64)
    v_last = np.where(has_any, val_v[b_idx, np.maximum(last_pos, 0)], 0.0)
    return (
        np.broadcast_to(v_last[:, None], (B_s, T_s)).copy(),
        np.broadcast_to(has_any[:, None], (B_s, T_s)).copy(),
    )


def _sim_select_soft_eq(feat_q: np.ndarray, feat_k: np.ndarray, val_v: np.ndarray, *, causal: bool) -> np.ndarray:
    """Exact simulation of `shrdlu` `(fetch (select~ (= (key feat_k) feat_q)) val_v)` -> `[B, T]` float64."""
    T_s = feat_q.shape[1]
    sc = (np.abs(feat_q[:, :, None] - feat_k[:, None, :]) < 1e-6).astype(np.float64)
    if causal:
        cm = np.triu(np.ones((T_s, T_s), dtype=bool), 1)[None]
        sc = np.where(cm, -1e9, sc)
    sc_max = sc.max(axis=-1, keepdims=True)
    ex = np.exp(sc - sc_max)
    if causal:
        ex = np.where(cm, 0.0, ex)
    w = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)
    return np.einsum("bts,bs->bt", w, val_v)


def _lift_bgdn_conv_circuits(
    lst: asm.Listing,
    base_run: interp.Run,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    *,
    dev: torch.device,
    dt: torch.dtype,
    cfg: DecompileConfig,
    scores: dict[str, np.ndarray],
    W_E_dt: torch.Tensor,
    W_U_dt: torch.Tensor,
    rs_lenses: lens.RSLenses | None,
    layer_range: tuple[int, int],
    claimed_ov: set[tuple[int, int, int]],
    claimed_mlp: set[tuple[int, int]],
    lifted_unit_dof: dict[str, int],
    unit_to_stream: dict[str, str],
    stream_info: dict[str, dict[str, Any]],
    stream_exprs: list[tuple[str, Any, str, str]],
    combine_rules: list[tuple[Any, str]],
    circuits: list[_CircuitEntry],
    used_names: set[str],
    rho_out_tr: float,
    stream_stats: Any | None = None,
    scan_all_band_units: bool = False,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    use_str_lits: bool = False,
    val_kl_on_off: Callable[..., tuple[float, float]] | None = None,
    layer_act_cpu: Callable[[int, str], np.ndarray] | None = None,
    s_read_batch_tensor: Callable[[int, str, np.ndarray], torch.Tensor] | None = None,
    s_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    r_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    materialize_stream: Callable[[str], None] | None = None,
) -> list[_CircuitEntry]:
    """Mechanism 3A + 3C: bGDN 4-tap conv window / n-gram & shifted-composition detector."""
    l_lo, l_hi = layer_range
    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    if T < 2:
        return []
    d = lst.d
    V = int(lst.vocab) if lst.vocab is not None else int(W_E_dt.shape[0])
    max_set = min(12, max(8, cfg.max_set_tokens))
    _in_set = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _out_tgt = lambda tids: _out_target_expr(
        tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _act_cpu = layer_act_cpu or (lambda li, ka: base_run.layers[li][ka].detach().float().cpu().numpy())

    def _sr_batch(li: int, W_c: np.ndarray) -> torch.Tensor:
        if s_read_batch_tensor is not None:
            return s_read_batch_tensor(li, "attn", W_c)
        if rs_lenses is not None:
            return rs_lenses.s_read_batch_tensor(li, "attn", W_c, W_E_dt)
        return torch.as_tensor(np.ascontiguousarray(W_c, dtype=np.float32), device=dev, dtype=dt) @ W_E_dt.T

    def _sw_d(li: int, site: str, v_d: np.ndarray) -> np.ndarray:
        if s_write_dvec is not None:
            return s_write_dvec(li, site, v_d)
        return v_d.astype(np.float64)

    def _rw_d(li: int, site: str, v_d: np.ndarray) -> np.ndarray:
        if r_write_dvec is not None:
            return r_write_dvec(li, site, v_d)
        if rs_lenses is not None:
            R = rs_lenses.R_attn[li] if site == "attn" else rs_lenses.R_mlp[li]
            return R @ v_d.astype(np.float64)
        return v_d.astype(np.float64)

    def _sharp_d(W_t: torch.Tensor, v_d: np.ndarray) -> tuple[str, list[int], float, float]:
        vt = torch.as_tensor(np.ascontiguousarray(v_d, dtype=np.float32), device=dev, dtype=W_t.dtype)
        u_t = vt.unsqueeze(0) @ W_t.T
        return _select_sharp_targets_batch(
            u_t, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac
        )[0][0]

    def _mat(sn: str) -> None:
        if materialize_stream is not None:
            materialize_stream(sn)

    x_tr_lags = {k: _lag_arr(x_tr, k) for k in range(min(4, T))}
    x_va_lags = {k: _lag_arr(x_va, k) for k in range(min(4, T))}
    pos_maps_lags = {k: _build_token_index(arr) for k, arr in x_tr_lags.items()}
    isin_lut = _make_isin_lut(max(V, int(W_U_dt.shape[0])), x_tr, x_va)
    N_tr = int(x_tr.size)
    added: list[_CircuitEntry] = []

    for l in range(l_lo, l_hi):
        ly = lst.layers[l]
        if ly.mixer != "bgdn" or ly.v_conv is None or ly.v_conv.shape[-1] < 2:
            continue
        H, D = ly.heads, ly.head_dim
        K = int(ly.v_conv.shape[-1])
        ov_all_l = _act_cpu(l, "ov")  # [B, Tq, H*D]
        if ov_all_l.shape[1] != T:
            continue
        alpha_all_l = _act_cpu(l, "alpha") if "alpha" in base_run.layers[l] else None

        # Gather unclaimed live OV units with `lag_frac >= 0.20`
        cand_hcs: list[tuple[float, int, int, int, int, int, np.ndarray]] = []
        ov_sc_l = scores["ov"][l]
        for h in range(H):
            for c in range(D):
                if (l, h, c) in claimed_ov or not ly.ov[h, c, 2].any():
                    continue
                w_lag = ly.v_conv[h, c].astype(np.float64)[::-1]  # index = lag (0..K-1)
                w_abs = np.abs(w_lag)
                w_tot = float(w_abs.sum())
                if w_tot < 1e-8:
                    continue
                lag_frac = float(w_abs[1:].sum() / w_tot)
                if lag_frac < 0.20:
                    continue
                tau_1 = int(np.argmax(w_abs))
                tau_nz = 1 + int(np.argmax(w_abs[1:]))
                if tau_nz >= T:
                    continue
                tap_sgn_nz = 1 if float(w_lag[tau_nz]) >= 0.0 else -1
                cand_hcs.append((float(ov_sc_l[h, c]), h, c, tau_1, tau_nz, tap_sgn_nz, w_lag))

        if not cand_hcs:
            continue
        cand_hcs.sort(key=lambda z: -z[0])
        if not scan_all_band_units:
            cand_hcs = cand_hcs[: max(cfg.top_k_ov_units, 128)]

        n_c = len(cand_hcs)
        W_v_mat = np.stack([ly.ov[h, c, 1] for _, h, c, *_ in cand_hcs], axis=0)
        W_g_mat = np.stack([ly.ov[h, c, 0] for _, h, c, *_ in cand_hcs], axis=0)

        # Chunked on-device batched S-lens on W_v and W_g (zero [N, V] CPU copy)
        v_peaks: list[tuple[list[int], list[int]]] = []
        g_peaks: list[tuple[list[int], list[int]]] = []
        v_specs: list[tuple[list[int], list[int]]] = []
        g_specs: list[tuple[list[int], list[int]]] = []
        for s0 in range(0, n_c, 256):
            e0 = min(n_c, s0 + 256)
            sr_v = _sr_batch(l, W_v_mat[s0:e0])
            v_peaks.extend(_extract_slens_peaks_batch(sr_v, max_tokens=max_set))
            if V >= 64:
                v_specs.extend(_spectral_s_read_tokens_batch(sr_v, max_tokens=max_set))
            else:
                v_specs.extend([([], []) for _ in range(e0 - s0)])
            del sr_v
            sr_g = _sr_batch(l, W_g_mat[s0:e0])
            g_peaks.extend(_extract_slens_peaks_batch(sr_g, max_tokens=max_set))
            if V >= 64:
                g_specs.extend(_spectral_s_read_tokens_batch(sr_g, max_tokens=max_set))
            else:
                g_specs.extend([([], []) for _ in range(e0 - s0)])
            del sr_g

        # Precompute upstream `seed_streams` alignment against `W_v_mat` (`[n_c, n_seeds]`)
        up_streams: list[tuple[str, dict[str, Any]]] = []
        for sn, si in stream_info.items():
            if si.get("write_dir") is not None and int(si.get("layer", -1)) < l:
                up_streams.append((sn, si))
        cos_v_up: np.ndarray | None = None
        if up_streams:
            S_dirs = np.stack([si["write_dir"].astype(np.float64) for _, si in up_streams], axis=0)
            S_dirs /= np.maximum(np.linalg.norm(S_dirs, axis=-1, keepdims=True), 1e-12)
            Wv_n = W_v_mat.astype(np.float64)
            Wv_n /= np.maximum(np.linalg.norm(Wv_n, axis=-1, keepdims=True), 1e-12)
            cos_v_up = Wv_n @ S_dirs.T  # [n_c, n_seeds]

        ov_tr_l = ov_all_l[:vs].astype(np.float64)
        ov_va_l = ov_all_l[vs:].astype(np.float64)
        kurt_l = _excess_kurtosis(ov_tr_l.reshape(-1, H * D))
        raw_winners: list[dict[str, Any]] = []

        for idx_u, (sc_u, h, c, tau_1, tau_nz, tap_sgn_nz, w_lag) in enumerate(cand_hcs):
            u = h * D + c
            a_tr_raw = ov_tr_l[:, :, u]
            a_va_raw = ov_va_l[:, :, u]
            if float(a_tr_raw.std()) < 1e-5:
                continue
            a_med = float(np.median(alpha_all_l[:vs, :, h])) if alpha_all_l is not None else 0.0
            p_max, n_max = float(a_tr_raw.max()), float(abs(a_tr_raw.min()))
            pole_signs = [1] if p_max >= n_max else [-1]
            if min(p_max, n_max) >= max(0.5, 0.35 * max(p_max, n_max)):
                pole_signs.append(-pole_signs[0])

            w_abs = np.abs(w_lag)
            w_tot = float(w_abs.sum()) + 1e-12
            do_emp = (stream_stats is None) or (idx_u < 64) or (float(kurt_l[u]) >= 8.0)
            b_dof_u = _ov_unit_dof(ly, h, c)

            for sgn in pole_signs:
                a_tr_p = a_tr_raw * sgn
                a_va_p = a_va_raw * sgn
                y_flat = a_tr_p.reshape(-1)
                y_c = y_flat - y_flat.mean()
                y_ss = float(np.dot(y_c, y_c))
                if y_ss < 1e-10:
                    continue

                eff_v_pos = (sgn * tap_sgn_nz) > 0
                v_pk = v_peaks[idx_u][0] if eff_v_pos else v_peaks[idx_u][1]
                v_sp = v_specs[idx_u][0] if eff_v_pos else v_specs[idx_u][1]
                g_pk = g_peaks[idx_u][0]
                g_sp = g_specs[idx_u][0]

                def _tok_sets_for_lag(lag_k: int, extra_slens: list[list[int]]) -> list[list[int]]:
                    sets_out: list[list[int]] = []
                    seen_ts: set[tuple[int, ...]] = set()
                    pmap = pos_maps_lags.get(lag_k)
                    if pmap is None:
                        return sets_out

                    def _add(ts: list[int]) -> None:
                        if not ts:
                            return
                        sub = _greedy_prune_tokens(
                            ts, pmap, y_c, y_ss,
                            max_tokens=max_set, first_min_r2=0.08, min_gain=0.02, allow_weak_seed=True,
                        )
                        if not sub:
                            return
                        tk = tuple(sub)
                        if tk not in seen_ts:
                            seen_ts.add(tk)
                            sets_out.append(sub)

                    st_t = _stream_lag_toks(stream_stats, l, "ov", u, sgn, lag_k, max_set)
                    _add(st_t)
                    for es in extra_slens:
                        _add(es)
                    if do_emp and lag_k in x_tr_lags:
                        emp_t = _top_firing_tokens(a_tr_p, x_tr_lags[lag_k], max_tokens=max_set)
                        _add(emp_t)
                    return sets_out

                sets_tau = _tok_sets_for_lag(tau_nz, [v_sp, v_pk])
                sets_0 = _tok_sets_for_lag(0, [g_sp, g_pk])

                cands_desc: list[tuple[tuple[Any, ...], np.ndarray, str, list[int], list[str], float]] = []
                # (desc, f_tr, sub_tag, slug_tids, dep_streams, extra_min_r2)

                # 1. Pure shifted token predicate at dominant nonzero lag `tau_nz`
                tau_masks: list[tuple[list[int], np.ndarray, float]] = []
                for ts in sets_tau[:4]:
                    m_tr = _fast_isin(x_tr_lags[tau_nz], ts, isin_lut)
                    n_m_tr = int(m_tr.sum())
                    if n_m_tr <= 0 or n_m_tr >= N_tr:
                        continue
                    r2_t = _bin_pos_r2(n_m_tr, float(y_c[m_tr.reshape(-1)].sum()), N_tr, y_ss)
                    tau_masks.append((ts, m_tr, r2_t))
                    cands_desc.append((("tok", tau_nz, tuple(ts)), m_tr.astype(np.float64), "shift-pred", ts, [], 0.0))

                # 2. Gated lag-`tau_nz` bigram: `(and (in? (shift tau in) S_tau) (in? in S_0))`
                zero_masks: list[tuple[list[int], np.ndarray, float]] = []
                for ts0 in sets_0[:4]:
                    m0_tr = _fast_isin(x_tr_lags[0], ts0, isin_lut)
                    n_m0 = int(m0_tr.sum())
                    if n_m0 <= 0 or n_m0 >= N_tr:
                        continue
                    r2_0 = _bin_pos_r2(n_m0, float(y_c[m0_tr.reshape(-1)].sum()), N_tr, y_ss)
                    zero_masks.append((ts0, m0_tr, r2_0))

                for ts_t, mt_tr, r2_t in tau_masks[:3]:
                    for ts_0, m0_tr, r2_0 in zero_masks[:3]:
                        mc_tr = mt_tr & m0_tr
                        if int(mc_tr.sum()) < 2:
                            continue
                        desc_c = ("and", ("tok", tau_nz, tuple(ts_t)), ("tok", 0, tuple(ts_0)))
                        cands_desc.append((desc_c, mc_tr.astype(np.float64), "gated-bigram", ts_t[:2] + ts_0[:2], [], max(r2_t, r2_0) + 0.08))

                # 3. Multi-lag bigram / disjunction when multiple taps carry >= 15% weight
                if K >= 3 and T >= 3 and w_abs[1] >= 0.15 * w_tot and w_abs[2] >= 0.15 * w_tot:
                    sets_1 = sets_tau if tau_nz == 1 else _tok_sets_for_lag(1, [v_pk])
                    sets_2 = sets_tau if tau_nz == 2 else _tok_sets_for_lag(2, [v_pk])
                    if sets_1 and sets_2:
                        m1_tr = _fast_isin(x_tr_lags[1], sets_1[0], isin_lut)
                        m2_tr = _fast_isin(x_tr_lags[2], sets_2[0], isin_lut)
                        r2_1 = _bin_pos_r2(int(m1_tr.sum()), float(y_c[m1_tr.reshape(-1)].sum()), N_tr, y_ss)
                        r2_2 = _bin_pos_r2(int(m2_tr.sum()), float(y_c[m2_tr.reshape(-1)].sum()), N_tr, y_ss)
                        if int((m1_tr & m2_tr).sum()) >= 2:
                            desc_a = ("and", ("tok", 2, tuple(sets_2[0])), ("tok", 1, tuple(sets_1[0])))
                            cands_desc.append((desc_a, (m1_tr & m2_tr).astype(np.float64), "multilag-and", sets_2[0][:2] + sets_1[0][:2], [], max(r2_1, r2_2) + 0.08))
                        if (m1_tr | m2_tr).any():
                            desc_o = ("or", ("tok", 1, tuple(sets_1[0])), ("tok", 2, tuple(sets_2[0])))
                            cands_desc.append((desc_o, (m1_tr | m2_tr).astype(np.float64), "multilag-or", sets_1[0][:2] + sets_2[0][:2], [], 0.0))

                if w_abs[0] >= 0.15 * w_tot and w_abs[1] >= 0.15 * w_tot and zero_masks:
                    m1_tr = tau_masks[0][1] if (tau_nz == 1 and tau_masks) else None
                    ts_1 = tau_masks[0][0] if (tau_nz == 1 and tau_masks) else None
                    if m1_tr is not None and ts_1 is not None:
                        ts_0, m0_tr, _ = zero_masks[0]
                        desc_w = ("or", ("tok", 0, tuple(ts_0)), ("tok", 1, tuple(ts_1)))
                        cands_desc.append((desc_w, (m0_tr | m1_tr).astype(np.float64), "window-or", ts_0[:2] + ts_1[:2], [], 0.0))

                # 4. Shifted upstream `seed_stream` composition (`w_v` aligned with committed upstream rep)
                if cos_v_up is not None:
                    row_cos = cos_v_up[idx_u]
                    top_s_idx = np.argsort(-np.abs(row_cos))[:2]
                    for si_k in top_s_idx.tolist():
                        if abs(float(row_cos[si_k])) < 0.12:
                            continue
                        sn, sinfo = up_streams[si_k]
                        sb_tr = _shift_array(sinfo["bool_tr"].astype(np.float64), tau_nz)
                        if sb_tr.sum() < 2:
                            continue
                        sh_desc = ("seed", tau_nz, sn, sinfo["kind"] == "bool")
                        r2_sh = float(_batch_pos_r2(y_c, y_ss, sb_tr.reshape(1, -1))[0])
                        cands_desc.append((sh_desc, sb_tr, "shift-rep", [], [sn], 0.0))
                        if zero_masks:
                            ts_0, m0_tr, r2_0 = zero_masks[0]
                            mc_tr = (sb_tr > 0.5) & m0_tr
                            if int(mc_tr.sum()) >= 2:
                                desc_rg = ("and", sh_desc, ("tok", 0, tuple(ts_0)))
                                cands_desc.append((desc_rg, mc_tr.astype(np.float64), "shift-rep-gated", ts_0[:2], [sn], max(r2_sh, r2_0) + 0.08))

                if not cands_desc:
                    continue

                F_mat = np.stack([c_item[1].reshape(-1) for c_item in cands_desc], axis=0)
                r2_arr = _batch_pos_r2(y_c, y_ss, F_mat)
                # Baseline pure lag-0 R^2: a conv-lag circuit must genuinely beat pure lag-0!
                r2_lag0_best = max((zm[2] for zm in zero_masks), default=0.0)
                # Prefer higher R^2 with a tiny parsimony bonus for lower expr_dof
                min_r2_tr_floor = 0.45 if (V is not None and V <= 32) else 0.25
                best_idx = -1
                best_obj = -1.0
                for ci_k, c_item in enumerate(cands_desc):
                    r2_k = float(r2_arr[ci_k])
                    if r2_k < max(min_r2_tr_floor, r2_lag0_best + 0.04, c_item[5]):
                        continue
                    # Protect stateful high-alpha channels from weak local approximations
                    if a_med >= 0.75 and r2_k < 0.55:
                        continue
                    e_dof_k = _desc_dof(c_item[0])
                    if cfg.strict_dof and not scan_all_band_units and e_dof_k >= b_dof_u:
                        continue
                    obj_k = r2_k - 0.002 * e_dof_k
                    if obj_k > best_obj:
                        best_obj = obj_k
                        best_idx = ci_k

                if best_idx < 0:
                    continue
                desc_b, f_tr_b, sub_tag, slug_tids, dep_streams, _ = cands_desc[best_idx]
                r2_best = float(r2_arr[best_idx])
                raw_winners.append({
                    "r2_tr": r2_best,
                    "l": l, "h": h, "c": c, "u": u, "sgn": sgn, "sc": sc_u,
                    "seed_uid": f"L{l} OV {h}.{c}{'+' if sgn > 0 else '-'}",
                    "desc": desc_b,
                    "f_tr": f_tr_b,
                    "sub_tag": sub_tag,
                    "tau_nz": tau_nz,
                    "slug_tids": slug_tids,
                    "dep_streams": dep_streams,
                    "a_tr": a_tr_p,
                    "a_va": a_va_p,
                    "a_med": a_med,
                })

        if not raw_winners:
            continue

        # Mechanism 3C: Deduplicate by raw descriptor, recruit co-firing siblings, greedily claim disjoint clusters
        raw_winners.sort(key=lambda z: -z["r2_tr"])
        by_desc: dict[tuple[Any, ...], dict[str, Any]] = {}
        for rw in raw_winners:
            dk = rw["desc"]
            if dk not in by_desc:
                rw["seed_uids"] = [rw["seed_uid"]]
                by_desc[dk] = rw
            else:
                if rw["seed_uid"] not in by_desc[dk]["seed_uids"]:
                    by_desc[dk]["seed_uids"].append(rw["seed_uid"])

        excl_layer: set[str] = {f"L{li} OV {hi}.{ci}" for (li, hi, ci) in claimed_ov if li == l}
        excl_layer |= {f"L{li} MLP {mi}" for (li, mi) in claimed_mlp if li == l}
        # Keep downstream L{l} MLP units free for `_lift_split_swiglu_circuits` (which may lift them
        # as strictly higher-R^2 conjunctions over this OV stream!).
        excl_ov_recruit = excl_layer | {f"L{l} MLP {mi}" for mi in range(ly.mlp.shape[0])}

        clusters: list[dict[str, Any]] = []
        seen_seed_bases: set[str] = set()
        for rw in sorted(by_desc.values(), key=lambda z: -z["r2_tr"]):
            s_bases = [su.rstrip("+-") for su in rw["seed_uids"]]
            if all(sb in seen_seed_bases for sb in s_bases):
                continue
            rw["f_va"] = _eval_desc_split(rw["desc"], x_va_lags, stream_info, "va", isin_lut)
            if scan_all_band_units:
                rec = recruit_units_for_features(
                    lst, base_run, l,
                    rw["f_tr"][..., None], rw["f_va"][..., None], vs,
                    rw["seed_uids"], excl_ov_recruit,
                    min_r2_tr=0.35, min_r2_va=0.30, max_units=96, device=dev,
                )
                rw["recruited"] = True
            else:
                rec = list(rw["seed_uids"])
                rw["recruited"] = False
            for ru in rec:
                seen_seed_bases.add(ru.rstrip("+-"))
            rw["rec_units"] = rec
            rw["cluster_score"] = rw["r2_tr"] * math.sqrt(max(1, len(rec)))
            clusters.append(rw)

        clusters.sort(key=lambda z: -z["cluster_score"])
        layer_taken: set[str] = set(excl_layer)
        run_causal = (val_kl_on_off is not None) and (cfg.verify_subcircuit or not scan_all_band_units)
        n_causal_checks = 0
        max_causal_per_layer = 32

        # Gather upstream continuous (`real`) committed streams for Mechanism 4 gated-value lifting
        cont_up_streams: list[tuple[str, dict[str, Any]]] = [
            (sn, si)
            for sn, si in stream_info.items()
            if si.get("kind") == "real"
            and int(si.get("layer", -1)) < l
            and si["act_tr"].shape == x_tr.shape
        ][:8]

        for cl in clusters:
            kept_units = [u_s for u_s in cl["rec_units"] if u_s.rstrip("+-") not in layer_taken]
            if not kept_units:
                continue
            b_dof = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_units)
            e_dof_est = _desc_dof(cl["desc"])
            if cfg.strict_dof and e_dof_est >= b_dof:
                continue

            # Held-out R^2 verification (train-fitted slope/intercept, zero val peeking!)
            min_r2_va_floor = 0.40 if (V is not None and V <= 32) else 0.20
            r2_va = _heldout_r2_1d(cl["f_tr"], cl["a_tr"], cl["f_va"], cl["a_va"])
            if r2_va < min_r2_va_floor:
                continue

            # Mechanism 4: check if `(if pred cont_stream 0)` beats `pred` by `ΔR²_tr >= 0.06` & improves held-out `r2_va`
            is_gated_c = False
            gated_up = _find_best_gated_cont_upgrade(
                cl["desc"], cl["f_tr"], cl["f_va"], cl["a_tr"], cl["a_va"],
                float(cl["r2_tr"]), r2_va, cont_up_streams,
                b_dof=b_dof, strict_dof=cfg.strict_dof, min_delta_r2_tr=0.06,
            )
            if gated_up is not None:
                desc_g, fg_tr, fg_va, r2_g_tr, r2_g_va, cont_sn = gated_up
                cl = dict(cl)
                cl["desc"] = desc_g
                cl["f_tr"] = fg_tr
                cl["f_va"] = fg_va
                cl["r2_tr"] = r2_g_tr
                cl["dep_streams"] = list(dict.fromkeys([*cl["dep_streams"], cont_sn]))
                r2_va = r2_g_va
                is_gated_c = True

            mask_tr = (np.abs(cl["f_tr"]) > 1e-4) if is_gated_c else (cl["f_tr"] > 0.5)
            mask_va = (np.abs(cl["f_va"]) > 1e-4) if is_gated_c else (cl["f_va"] > 0.5)
            kl_on: float | None = None
            kl_off: float | None = None
            if run_causal and n_causal_checks < max_causal_per_layer:
                if not (mask_va.any() and (~mask_va).any()):
                    continue
                ab_grp: dict[str, torch.Tensor] = {}
                for u_s in kept_units:
                    bu = u_s.rstrip("+-")
                    pts = bu.split()
                    if pts[1] == "OV":
                        hi, ci = (int(z) for z in pts[2].split(".", 1))
                        u_flat = hi * D + ci
                        tr_u = ov_tr_l[:, :, u_flat]
                    else:
                        mi = int(pts[2])
                        tr_u = _act_cpu(l, "mlp")[:vs, :, mi]
                    off_v = float(tr_u[~mask_tr].mean()) if (~mask_tr).any() else float(tr_u.mean())
                    ab_grp[bu] = torch.full((1, T), off_v, device=dev, dtype=dt)
                assert val_kl_on_off is not None
                kl_on, kl_off = val_kl_on_off(mask_va, ablate=ab_grp)
                n_causal_checks += 1
                if cfg.verify_subcircuit:
                    if kl_on < max(1e-4, 2.0 * kl_off):
                        continue
                elif kl_on <= max(1e-5, 1.25 * kl_off):
                    continue

            ex_c = _materialize_desc(cl["desc"], _in_set)
            e_dof = shrdlu.expr_dof(ex_c)
            if cfg.strict_dof and e_dof >= b_dof:
                continue

            for dep in cl["dep_streams"]:
                _mat(dep)

            # Aggregate S/R writes across recruited units
            w_s_sum = np.zeros(d, dtype=np.float64)
            w_r_sum = np.zeros(d, dtype=np.float64)
            w_dir_sum = np.zeros(d, dtype=np.float64)
            a_sc_tr = float(cl["a_tr"][mask_tr].mean()) if mask_tr.any() else 1.0
            for u_s in kept_units:
                info_w = _unit_write_vec_by_name(lst, u_s)
                if info_w is not None:
                    li_w, site_w, wv = info_w
                    w_dir_sum += wv
                    w_s_sum += a_sc_tr * _sw_d(li_w, site_w, wv)
                    w_r_sum += a_sc_tr * _rw_d(li_w, site_w, wv)
            pol_s, tgt_s, ef_s, _ = _sharp_d(W_E_dt, w_s_sum)
            pol_r, tgt_r, ef_r, mean_r = _sharp_d(W_U_dt, w_r_sum)
            basis_tag = f"S->{'S+R' if (pol_s != 'none' and pol_r != 'none') else ('R' if pol_r != 'none' else ('S' if pol_s != 'none' else 'latent'))}"

            ckind_c = "bgdn-gated" if is_gated_c else "bgdn-conv"
            pref_c = "gated" if is_gated_c else f"conv{cl['tau_nz']}"
            cname = _slug_name(pref_c, cl["slug_tids"], decode_token, used_names)
            gl = f"{'bgdn-gated' if is_gated_c else cl['sub_tag']} lag-{cl['tau_nz']} ({_gloss_tokens(cl['slug_tids'][:4], decode_token)}, r2_tr={cl['r2_tr']:.2f}, r2_va={r2_va:.2f})"
            if pol_r != "none":
                gl += f" => {pol_r} {_gloss_tokens(tgt_r[:4], decode_token)}"

            entry = _CircuitEntry(
                name=cname, kind=ckind_c, expr=ex_c,
                units=kept_units, layers=[l],
                relp_score=float(cl["sc"]), bank_dof=b_dof, expr_dof=e_dof,
                ablate_kl=None if kl_on is None else round(kl_on, 5),
                control_kl=None if kl_off is None else round(kl_off, 5),
                metrics={
                    "basis": basis_tag, "sub_kind": cl["sub_tag"], "tau_nz": cl["tau_nz"],
                    "r2_tr": round(cl["r2_tr"], 4), "r2_va": round(r2_va, 4),
                    "n_units": len(kept_units), "s_out": tgt_s[:4], "r_out": tgt_r[:4],
                },
                is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=cl["h"] if len(kept_units) == 1 else None,
                recruited=bool(cl.get("recruited", False)),
                notes=f"[{basis_tag}] bGDN {ckind_c} ({len(kept_units)} units): {gl}",
            )
            circuits.append(entry)
            added.append(entry)
            stream_exprs.append((cname, ex_c, ckind_c, gl))

            w_dir_n = float(np.linalg.norm(w_dir_sum))
            stream_info[cname] = {
                "kind": "real" if is_gated_c else "bool",
                "act_tr": cl["f_tr"], "act_va": cl["f_va"],
                "bool_tr": mask_tr, "bool_va": mask_va,
                "gloss": gl, "layer": l, "sublayer": "attn",
                "write_dir": (w_dir_sum / w_dir_n).astype(np.float32) if w_dir_n > 1e-8 else None,
            }
            for u_s in kept_units:
                bu = u_s.rstrip("+-")
                layer_taken.add(bu)
                lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                unit_to_stream[bu] = cname
                pts = bu.split()
                if pts[1] == "OV":
                    hi, ci = (int(z) for z in pts[2].split(".", 1))
                    claimed_ov.add((l, hi, ci))
                elif pts[1] == "MLP":
                    claimed_mlp.add((l, int(pts[2])))

            if pol_r in ("boost", "suppress") and tgt_r:
                w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                if float(w_eff) > 0.05:
                    combine_rules.append(([pol_r, cname, _out_tgt(tgt_r), w_eff], _gloss_tokens(tgt_r[:4], decode_token)))

    return added


def _lift_split_swiglu_circuits(
    lst: asm.Listing,
    base_run: interp.Run,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    *,
    dev: torch.device,
    dt: torch.dtype,
    cfg: DecompileConfig,
    scores: dict[str, np.ndarray],
    W_E_dt: torch.Tensor,
    W_U_dt: torch.Tensor,
    rs_lenses: lens.RSLenses | None,
    layer_range: tuple[int, int],
    claimed_ov: set[tuple[int, int, int]],
    claimed_mlp: set[tuple[int, int]],
    lifted_unit_dof: dict[str, int],
    unit_to_stream: dict[str, str],
    stream_info: dict[str, dict[str, Any]],
    stream_exprs: list[tuple[str, Any, str, str]],
    combine_rules: list[tuple[Any, str]],
    refine_rules: list[tuple[Any, str]],
    circuits: list[_CircuitEntry],
    used_names: set[str],
    rho_out_tr: float,
    stream_stats: Any | None = None,
    scan_all_band_units: bool = False,
    include_single_factor: bool = True,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    use_str_lits: bool = False,
    val_kl_on_off: Callable[..., tuple[float, float]] | None = None,
    layer_act_cpu: Callable[[int, str], np.ndarray] | None = None,
    layer_draft_top1: Callable[[int, str], np.ndarray] | None = None,
    s_read_batch_tensor: Callable[[int, str, np.ndarray], torch.Tensor] | None = None,
    s_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    r_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    materialize_stream: Callable[[str], None] | None = None,
) -> list[_CircuitEntry]:
    """Mechanism 3B + 3C: Split `w_g`/`w_u` SwiGLU conjunction, gated-value & bulk MLP detector."""
    if lst.mlp_dim <= 0:
        return []
    l_lo, l_hi = layer_range
    L, d = lst.n_layers, lst.d
    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    V = int(lst.vocab) if lst.vocab is not None else int(W_E_dt.shape[0])
    max_set = min(12, max(8, cfg.max_set_tokens))
    _in_set = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _out_tgt = lambda tids: _out_target_expr(
        tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _act_cpu = layer_act_cpu or (lambda li, ka: base_run.layers[li][ka].detach().float().cpu().numpy())

    def _sr_batch(li: int, W_c: np.ndarray) -> torch.Tensor:
        if s_read_batch_tensor is not None:
            return s_read_batch_tensor(li, "mlp", W_c)
        if rs_lenses is not None:
            return rs_lenses.s_read_batch_tensor(li, "mlp", W_c, W_E_dt)
        return torch.as_tensor(np.ascontiguousarray(W_c, dtype=np.float32), device=dev, dtype=dt) @ W_E_dt.T

    def _sw_d(li: int, site: str, v_d: np.ndarray) -> np.ndarray:
        if s_write_dvec is not None:
            return s_write_dvec(li, site, v_d)
        return v_d.astype(np.float64)

    def _rw_d(li: int, site: str, v_d: np.ndarray) -> np.ndarray:
        if r_write_dvec is not None:
            return r_write_dvec(li, site, v_d)
        if rs_lenses is not None:
            R = rs_lenses.R_attn[li] if site == "attn" else rs_lenses.R_mlp[li]
            return R @ v_d.astype(np.float64)
        return v_d.astype(np.float64)

    def _sharp_d(W_t: torch.Tensor, v_d: np.ndarray) -> tuple[str, list[int], float, float]:
        vt = torch.as_tensor(np.ascontiguousarray(v_d, dtype=np.float32), device=dev, dtype=W_t.dtype)
        u_t = vt.unsqueeze(0) @ W_t.T
        return _select_sharp_targets_batch(
            u_t, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac
        )[0][0]

    def _mat(sn: str) -> None:
        if materialize_stream is not None:
            materialize_stream(sn)

    x_tr_lag1 = _lag_arr(x_tr, 1) if T >= 2 else None
    x_va_lag1 = _lag_arr(x_va, 1) if T >= 2 else None
    x_tr_lags: dict[int, np.ndarray] = {0: x_tr}
    x_va_lags: dict[int, np.ndarray] = {0: x_va}
    if x_tr_lag1 is not None and x_va_lag1 is not None:
        x_tr_lags[1] = x_tr_lag1
        x_va_lags[1] = x_va_lag1
    pos_maps_lags = {k: _build_token_index(arr) for k, arr in x_tr_lags.items()}
    pos_map_0 = pos_maps_lags[0]
    isin_lut = _make_isin_lut(max(V, int(W_U_dt.shape[0])), x_tr, x_va)
    N_tr = int(x_tr.size)
    added: list[_CircuitEntry] = []

    for l in range(l_lo, l_hi):
        ly = lst.layers[l]
        if ly.mlp.shape[0] <= 0 or "mlp" not in base_run.layers[l]:
            continue
        mlp_all_l = _act_cpu(l, "mlp")  # [B, Tq, M]
        if mlp_all_l.shape[1] != T:
            continue
        M_l = int(ly.mlp.shape[0])
        mlp_sc_l = scores["mlp"][l]

        live_m = [m for m in range(M_l) if (l, m) not in claimed_mlp and ly.mlp[m, 2].any()]
        if not live_m:
            continue
        live_m.sort(key=lambda mi: -float(mlp_sc_l[mi]))
        if not scan_all_band_units:
            live_m = live_m[: max(cfg.top_k_mlp_units, 128)]

        n_m = len(live_m)
        W_g = ly.mlp[live_m, 0]  # [n_m, d]
        W_u = ly.mlp[live_m, 1]  # [n_m, d]

        # Chunked batched on-device S-lens on W_g and W_u (zero [M, V] CPU copy)
        g_peaks: list[tuple[list[int], list[int]]] = []
        u_peaks: list[tuple[list[int], list[int]]] = []
        g_specs: list[tuple[list[int], list[int]]] = []
        u_specs: list[tuple[list[int], list[int]]] = []
        for s0 in range(0, n_m, 512):
            e0 = min(n_m, s0 + 512)
            sr_g = _sr_batch(l, W_g[s0:e0])
            g_peaks.extend(_extract_slens_peaks_batch(sr_g, max_tokens=max_set))
            if V >= 64:
                g_specs.extend(_spectral_s_read_tokens_batch(sr_g, max_tokens=max_set))
            else:
                g_specs.extend([([], []) for _ in range(e0 - s0)])
            del sr_g
            sr_u = _sr_batch(l, W_u[s0:e0])
            u_peaks.extend(_extract_slens_peaks_batch(sr_u, max_tokens=max_set))
            if V >= 64:
                u_specs.extend(_spectral_s_read_tokens_batch(sr_u, max_tokens=max_set))
            else:
                u_specs.extend([([], []) for _ in range(e0 - s0)])
            del sr_u

        # Late-layer batched R-lens reads (`W_read @ G.T @ R.T @ W_U.T`) for draft refinement
        r_g_peaks: list[tuple[list[int], list[int]]] | None = None
        draft_tr_l: np.ndarray | None = None
        draft_va_l: np.ndarray | None = None
        draft_pos_map: dict[int, np.ndarray] | None = None
        if include_single_factor and l >= max(1, L // 2) and layer_draft_top1 is not None and f"L{l} mlp" in base_run.resid:
            r_g_peaks = []
            W_gu_sum = (W_g + W_u).astype(np.float32)
            for s0 in range(0, n_m, 512):
                e0 = min(n_m, s0 + 512)
                rr_t = _r_read_batch_tensor_for_layer(rs_lenses, l, "mlp", W_gu_sum[s0:e0], W_U_dt)
                r_g_peaks.extend(_extract_slens_peaks_batch(rr_t, max_tokens=max_set))
                del rr_t
            d_all = layer_draft_top1(l, "mlp")
            draft_tr_l, draft_va_l = d_all[:vs], d_all[vs:]
            draft_pos_map = _build_token_index(draft_tr_l)

        # Cosine similarity against committed upstream `seed_streams` (`[n_m, n_seeds]`)
        up_streams: list[tuple[str, dict[str, Any]]] = []
        for sn, si in stream_info.items():
            if si.get("write_dir") is None:
                continue
            sl_s = int(si.get("layer", -1))
            ssub_s = str(si.get("sublayer", ""))
            if sl_s < l or (sl_s == l and ssub_s == "attn"):
                up_streams.append((sn, si))

        cos_g_up: np.ndarray | None = None
        cos_u_up: np.ndarray | None = None
        if up_streams:
            S_dirs = np.stack([si["write_dir"].astype(np.float64) for _, si in up_streams], axis=0)
            S_dirs /= np.maximum(np.linalg.norm(S_dirs, axis=-1, keepdims=True), 1e-12)
            Wg_n = W_g.astype(np.float64)
            Wg_n /= np.maximum(np.linalg.norm(Wg_n, axis=-1, keepdims=True), 1e-12)
            Wu_n = W_u.astype(np.float64)
            Wu_n /= np.maximum(np.linalg.norm(Wu_n, axis=-1, keepdims=True), 1e-12)
            cos_g_up = Wg_n @ S_dirs.T
            cos_u_up = Wu_n @ S_dirs.T

        mlp_tr_l = mlp_all_l[:vs].astype(np.float64)
        mlp_va_l = mlp_all_l[vs:].astype(np.float64)
        kurt_l = _excess_kurtosis(mlp_tr_l.reshape(-1, M_l))
        raw_winners: list[dict[str, Any]] = []
        raw_r_refine: list[dict[str, Any]] = []

        for idx_m, m in enumerate(live_m):
            a_tr_raw = mlp_tr_l[:, :, m]
            a_va_raw = mlp_va_l[:, :, m]
            if float(a_tr_raw.std()) < 1e-5:
                continue
            p_max, n_max = float(a_tr_raw.max()), float(abs(a_tr_raw.min()))
            pole_signs = [1] if p_max >= n_max else [-1]
            if min(p_max, n_max) >= max(1.0, 0.35 * max(p_max, n_max)):
                pole_signs.append(-pole_signs[0])

            do_emp = (stream_stats is None) or (n_m <= 128) or (idx_m < 96) or (float(kurt_l[m]) >= 8.0)
            b_dof_m = _mlp_unit_dof(ly, m)

            for sgn in pole_signs:
                a_tr_p = a_tr_raw * sgn
                a_va_p = a_va_raw * sgn
                y_flat = a_tr_p.reshape(-1)
                y_c = y_flat - y_flat.mean()
                y_ss = float(np.dot(y_c, y_c))
                if y_ss < 1e-10:
                    continue

                # Build compact raw factor descriptors for `g` (SiLU gate, active on positive side) and `u` (linear up, sign = sgn)
                g_factors: list[tuple[tuple[Any, ...], np.ndarray, list[int], list[str]]] = []
                u_factors: list[tuple[tuple[Any, ...], np.ndarray, list[int], list[str]]] = []
                u_cont_factors: list[tuple[tuple[Any, ...], np.ndarray, list[str]]] = []

                seen_g: set[tuple[Any, ...]] = set()
                seen_u: set[tuple[Any, ...]] = set()

                def _add_tok_factor(
                    target_list: list[tuple[tuple[Any, ...], np.ndarray, list[int], list[str]]],
                    seen_set: set[tuple[Any, ...]],
                    toks: list[int],
                    lag_k: int,
                ) -> None:
                    if not toks:
                        return
                    x_tr_k = x_tr_lags.get(lag_k)
                    pmap = pos_maps_lags.get(lag_k)
                    if x_tr_k is None or pmap is None:
                        return
                    sub = _greedy_prune_tokens(
                        toks, pmap, y_c, y_ss,
                        max_tokens=max_set, first_min_r2=0.08, min_gain=0.02, allow_weak_seed=True,
                    )
                    if not sub:
                        return
                    desc_f = ("tok", lag_k, tuple(sub))
                    if desc_f in seen_set:
                        return
                    m_tr = _fast_isin(x_tr_k, sub, isin_lut)
                    if m_tr.any() and not m_tr.all():
                        seen_set.add(desc_f)
                        target_list.append((desc_f, m_tr.astype(np.float64), sub, []))

                # Stream stats lag-0 and lag-1 triggers
                st_l0 = _stream_lag_toks(stream_stats, l, "mlp", m, sgn, 0, max_set)
                st_l1 = _stream_lag_toks(stream_stats, l, "mlp", m, sgn, 1, max_set)
                _add_tok_factor(g_factors, seen_g, st_l1, 1)
                _add_tok_factor(g_factors, seen_g, st_l0, 0)
                _add_tok_factor(u_factors, seen_u, st_l0, 0)
                _add_tok_factor(u_factors, seen_u, st_l1, 1)

                # S-lens sharp w_g (positive) and w_u (aligned with sgn; opposite pole for inhibitory `not`)
                _add_tok_factor(g_factors, seen_g, g_specs[idx_m][0], 0)
                _add_tok_factor(g_factors, seen_g, g_peaks[idx_m][0], 0)
                u_pos_pk = u_peaks[idx_m][0] if sgn > 0 else u_peaks[idx_m][1]
                u_neg_pk = u_peaks[idx_m][1] if sgn > 0 else u_peaks[idx_m][0]
                u_pos_sp = u_specs[idx_m][0] if sgn > 0 else u_specs[idx_m][1]
                u_neg_sp = u_specs[idx_m][1] if sgn > 0 else u_specs[idx_m][0]
                _add_tok_factor(u_factors, seen_u, u_pos_sp, 0)
                _add_tok_factor(u_factors, seen_u, u_pos_pk, 0)
                u_neg_tok_lists = [tl for tl in (u_neg_sp, u_neg_pk) if tl]

                # Empirical lag-0 and lag-1 firing tokens (for units without stream_stats or high kurtosis)
                if do_emp:
                    emp0 = _top_firing_tokens(a_tr_p, x_tr, max_tokens=max_set)
                    _add_tok_factor(g_factors, seen_g, emp0, 0)
                    _add_tok_factor(u_factors, seen_u, emp0, 0)
                    if x_tr_lag1 is not None:
                        emp1 = _top_firing_tokens(a_tr_p, x_tr_lag1, max_tokens=max_set)
                        _add_tok_factor(g_factors, seen_g, emp1, 1)
                        _add_tok_factor(u_factors, seen_u, emp1, 1)

                # Upstream committed `seed_streams` aligned with w_g / w_u
                if cos_g_up is not None and cos_u_up is not None:
                    rg = cos_g_up[idx_m]
                    for si_k in np.argsort(-np.abs(rg))[:2].tolist():
                        if abs(float(rg[si_k])) >= 0.12:
                            sn, sinfo = up_streams[si_k]
                            desc_s = ("seed", 0, sn, sinfo["kind"] == "bool")
                            if desc_s not in seen_g and sinfo["bool_tr"].any():
                                seen_g.add(desc_s)
                                g_factors.append((desc_s, sinfo["bool_tr"].astype(np.float64), [], [sn]))
                    ru = cos_u_up[idx_m]
                    for si_k in np.argsort(-np.abs(ru))[:2].tolist():
                        c_val = float(ru[si_k])
                        if abs(c_val) >= 0.12:
                            sn, sinfo = up_streams[si_k]
                            if sinfo["kind"] == "bool":
                                desc_s = ("seed", 0, sn, True)
                                if desc_s not in seen_u and sinfo["bool_tr"].any():
                                    seen_u.add(desc_s)
                                    u_factors.append((desc_s, sinfo["bool_tr"].astype(np.float64), [], [sn]))
                            else:
                                # Continuous / ordered upstream stream -> gated value `(if pred_g val_u 0)`
                                v_sgn = 1 if (c_val * sgn) >= 0 else -1
                                desc_v = ("cont", sn, v_sgn)
                                u_cont_factors.append((desc_v, sinfo["act_tr"] * float(v_sgn), [sn]))
                                desc_sb = ("seed", 0, sn, False)
                                if desc_sb not in seen_u and sinfo["bool_tr"].any():
                                    seen_u.add(desc_sb)
                                    u_factors.append((desc_sb, sinfo["bool_tr"].astype(np.float64), [], [sn]))

                if not g_factors and not u_factors and not u_cont_factors:
                    continue

                # Score single factors first so conjunctions MUST strictly beat both components!
                all_singles = list(g_factors)
                seen_all = {f[0] for f in all_singles}
                for uf in u_factors:
                    if uf[0] not in seen_all:
                        seen_all.add(uf[0])
                        all_singles.append(uf)

                single_r2_map: dict[tuple[Any, ...], float] = {}
                if all_singles:
                    F_s = np.stack([f[1].reshape(-1) for f in all_singles], axis=0)
                    r2_s = _batch_pos_r2(y_c, y_ss, F_s)
                    for fi_k, f_item in enumerate(all_singles):
                        single_r2_map[f_item[0]] = float(r2_s[fi_k])

                # Keep top-4 g_factors and top-4 u_factors to keep conjunction evaluation microseconds-fast
                g_top = sorted(g_factors, key=lambda f: -single_r2_map.get(f[0], 0.0))[:4]
                u_top = sorted(u_factors, key=lambda f: -single_r2_map.get(f[0], 0.0))[:4]

                cands: list[tuple[tuple[Any, ...], np.ndarray, str, list[int], list[str], float]] = []
                # (desc, f_tr, ckind, slug_tids, dep_streams, min_r2_req)

                # 1. Two-factor conjunction: `(and pred_g pred_u)` (strict ΔR² >= 0.08 over both!)
                seen_pairs: set[frozenset[tuple[Any, ...]]] = set()
                for gf in g_top:
                    gk = gf[0]
                    r2_g = single_r2_map.get(gk, 0.0)
                    gm_tr = gf[1] > 0.5
                    for uf in u_top:
                        uk = uf[0]
                        if gk == uk:
                            continue
                        pk_f = frozenset((gk, uk))
                        if pk_f in seen_pairs:
                            continue
                        seen_pairs.add(pk_f)
                        um_tr = uf[1] > 0.5
                        if np.array_equal(gm_tr, um_tr):
                            continue
                        mc_tr = gm_tr & um_tr
                        if int(mc_tr.sum()) < 2:
                            continue
                        r2_u = single_r2_map.get(uk, 0.0)
                        req = max(0.25, max(r2_g, r2_u) + 0.08)
                        desc_c = ("and", gk, uk)
                        cands.append((desc_c, mc_tr.astype(np.float64), "swiglu-conj", gf[2][:2] + uf[2][:2], gf[3] + uf[3], req))

                # 2. Inhibitory conjunction: `(and pred_g (not pred_neg))` (greedy ΔR² >= 0.02 per token, strict +0.10 margin!)
                if u_neg_tok_lists:
                    seen_neg_descs: set[tuple[Any, ...]] = set()
                    for gf in g_top[:3]:
                        r2_g = single_r2_map.get(gf[0], 0.0)
                        gm_tr = gf[1] > 0.5
                        gm_flat = gm_tr.reshape(-1)
                        base_n = int(gm_flat.sum())
                        if base_n < 4:
                            continue
                        base_s = float(y_c[gm_flat].sum())
                        req_neg = max(0.25, r2_g + 0.10)
                        for neg_list in u_neg_tok_lists:
                            cur_n, cur_s, cur_r2 = base_n, base_s, r2_g
                            kept_neg: list[int] = []
                            seen_nt: set[int] = set()
                            for t_raw in neg_list[:max_set]:
                                t = int(t_raw)
                                if t in seen_nt:
                                    continue
                                seen_nt.add(t)
                                p_idx = pos_map_0.get(t)
                                if p_idx is None:
                                    continue
                                hit = p_idx[gm_flat[p_idx]]
                                if hit.size == 0:
                                    continue
                                new_n = cur_n - int(hit.size)
                                if new_n < 2:
                                    continue
                                new_s = cur_s - float(y_c[hit].sum())
                                new_r2 = _bin_pos_r2(new_n, new_s, N_tr, y_ss)
                                if new_r2 - cur_r2 >= 0.02:
                                    kept_neg.append(t)
                                    cur_n, cur_s, cur_r2 = new_n, new_s, new_r2
                            if kept_neg and cur_r2 >= req_neg:
                                desc_i = ("and_not", gf[0], ("tok", 0, tuple(kept_neg)))
                                if desc_i in seen_neg_descs:
                                    continue
                                nm_tr = _fast_isin(x_tr, kept_neg, isin_lut)
                                mc_tr = gm_tr & (~nm_tr)
                                if int(mc_tr.sum()) >= 2 and not np.array_equal(mc_tr, gm_tr):
                                    seen_neg_descs.add(desc_i)
                                    cands.append((desc_i, mc_tr.astype(np.float64), "swiglu-conj", gf[2][:2] + kept_neg[:1], gf[3], req_neg))

                # 3. Gated continuous value: `(if pred_g val_u 0)` (Mechanism 4: require ΔR²_tr >= 0.06 over pred!)
                for gf in g_top[:3]:
                    r2_g = single_r2_map.get(gf[0], 0.0)
                    gm_tr = gf[1] > 0.5
                    for v_desc, v_tr, v_deps in u_cont_factors[:2]:
                        r2_v = float(_batch_pos_r2(y_c, y_ss, v_tr.reshape(1, -1))[0])
                        fg_tr = np.where(gm_tr, v_tr, 0.0)
                        req = max(0.25, r2_g + 0.06, r2_v + 0.05)
                        desc_g = ("if0", gf[0], v_desc)
                        cands.append((desc_g, fg_tr, "swiglu-gated", gf[2][:2], gf[3] + v_deps, req))

                # 4. Sharp single-factor SwiGLU across ALL live units (when `include_single_factor=True`)
                if include_single_factor:
                    for sf in all_singles[:6]:
                        r2_sf = single_r2_map.get(sf[0], 0.0)
                        if r2_sf >= 0.25:
                            cands.append((sf[0], sf[1], "mlp-feature", sf[2][:3], sf[3], 0.25))

                if cands:
                    min_r2_tr_floor = 0.45 if (V is not None and V <= 32) else 0.25
                    F_c = np.stack([c_item[1].reshape(-1) for c_item in cands], axis=0)
                    r2_c = _batch_pos_r2(y_c, y_ss, F_c)
                    best_i = -1
                    best_obj = -1.0
                    for ci_k, c_item in enumerate(cands):
                        rk = float(r2_c[ci_k])
                        if rk < max(min_r2_tr_floor, c_item[5]):
                            continue
                        ed_k = _desc_dof(c_item[0])
                        if cfg.strict_dof and not scan_all_band_units and ed_k >= b_dof_m:
                            continue
                        # Small bonus for genuine two-factor conjunctions/gated-values when tied
                        bonus = 0.02 if c_item[2] in ("swiglu-conj", "swiglu-gated") else 0.0
                        obj_k = rk + bonus - 0.002 * ed_k
                        if obj_k > best_obj:
                            best_obj = obj_k
                            best_i = ci_k
                    if best_i >= 0:
                        desc_b, f_tr_b, ckind_b, slug_tids, dep_streams, _ = cands[best_i]
                        raw_winners.append({
                            "r2_tr": float(r2_c[best_i]),
                            "l": l, "m": m, "sgn": sgn, "sc": float(mlp_sc_l[m]),
                            "seed_uid": f"L{l} MLP {m}{'+' if sgn > 0 else '-'}",
                            "desc": desc_b,
                            "f_tr": f_tr_b,
                            "kind": ckind_b,
                            "slug_tids": slug_tids,
                            "dep_streams": dep_streams,
                            "a_tr": a_tr_p,
                            "a_va": a_va_p,
                        })
                        continue

                # 5. Late-layer R-lens draft-read check (emitted strictly into `refine_rules`, never `define-rep`!)
                if r_g_peaks is not None and draft_tr_l is not None and draft_va_l is not None and draft_pos_map is not None:
                    r_pk = r_g_peaks[idx_m][0] if sgn > 0 else r_g_peaks[idx_m][1]
                    if r_pk:
                        r_sub = _greedy_prune_tokens(
                            r_pk, draft_pos_map, y_c, y_ss,
                            max_tokens=max_set, first_min_r2=0.08, min_gain=0.02, allow_weak_seed=False,
                        )
                        if r_sub:
                            rm_tr = _fast_isin(draft_tr_l, r_sub, isin_lut)
                            if rm_tr.any() and not rm_tr.all():
                                r2_rr = float(_batch_pos_r2(y_c, y_ss, rm_tr.astype(np.float64).reshape(1, -1))[0])
                                if r2_rr >= 0.30:
                                    raw_r_refine.append({
                                        "r2_tr": r2_rr, "l": l, "m": m, "sgn": sgn, "sc": float(mlp_sc_l[m]),
                                        "r_toks": r_sub,
                                        "f_tr": rm_tr.astype(np.float64),
                                        "f_va": _fast_isin(draft_va_l, r_sub, isin_lut).astype(np.float64),
                                        "a_tr": a_tr_p, "a_va": a_va_p,
                                    })

        # --- Mechanism 3C for layer `l` SwiGLU winners ---
        excl_layer = {f"L{li} OV {hi}.{ci}" for (li, hi, ci) in claimed_ov if li == l}
        excl_layer |= {f"L{li} MLP {mi}" for (li, mi) in claimed_mlp if li == l}
        layer_taken: set[str] = set(excl_layer)
        run_causal = (val_kl_on_off is not None) and (cfg.verify_subcircuit or not scan_all_band_units)
        n_causal_checks = 0
        max_causal_per_layer = 32

        if raw_winners:
            raw_winners.sort(key=lambda z: -z["r2_tr"])
            by_desc: dict[tuple[Any, ...], dict[str, Any]] = {}
            for rw in raw_winners:
                dk = rw["desc"]
                if dk not in by_desc:
                    rw["seed_uids"] = [rw["seed_uid"]]
                    by_desc[dk] = rw
                else:
                    if rw["seed_uid"] not in by_desc[dk]["seed_uids"]:
                        by_desc[dk]["seed_uids"].append(rw["seed_uid"])

            clusters: list[dict[str, Any]] = []
            seen_seed_bases: set[str] = set()
            for rw in sorted(by_desc.values(), key=lambda z: -z["r2_tr"]):
                s_bases = [su.rstrip("+-") for su in rw["seed_uids"]]
                if all(sb in seen_seed_bases for sb in s_bases):
                    continue
                rw["f_va"] = _eval_desc_split(rw["desc"], x_va_lags, stream_info, "va", isin_lut)
                if scan_all_band_units:
                    rec = recruit_units_for_features(
                        lst, base_run, l,
                        rw["f_tr"][..., None], rw["f_va"][..., None], vs,
                        rw["seed_uids"], excl_layer,
                        min_r2_tr=0.35, min_r2_va=0.30, max_units=96, device=dev,
                    )
                    rw["recruited"] = True
                else:
                    rec = list(rw["seed_uids"])
                    rw["recruited"] = False
                for ru in rec:
                    seen_seed_bases.add(ru.rstrip("+-"))
                rw["rec_units"] = rec
                rw["cluster_score"] = rw["r2_tr"] * math.sqrt(max(1, len(rec)))
                clusters.append(rw)

            # Upstream continuous (`real`) committed streams for Mechanism 4 gated-value upgrade
            cont_up_mlp: list[tuple[str, dict[str, Any]]] = [
                (sn, si)
                for sn, si in stream_info.items()
                if si.get("kind") == "real"
                and (
                    int(si.get("layer", -1)) < l
                    or (int(si.get("layer", -1)) == l and str(si.get("sublayer", "")) == "attn")
                )
                and si["act_tr"].shape == x_tr.shape
            ][:8]

            clusters.sort(key=lambda z: -z["cluster_score"])
            for cl in clusters:
                kept_units = [u_s for u_s in cl["rec_units"] if u_s.rstrip("+-") not in layer_taken]
                if not kept_units:
                    continue
                b_dof = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_units)
                e_dof_est = _desc_dof(cl["desc"])
                if cfg.strict_dof and e_dof_est >= b_dof:
                    continue

                min_r2_va_floor = 0.40 if (V is not None and V <= 32) else 0.20
                r2_va = _heldout_r2_1d(cl["f_tr"], cl["a_tr"], cl["f_va"], cl["a_va"])
                if r2_va < min_r2_va_floor:
                    continue

                # Mechanism 4: if already `swiglu-gated`, verify held-out `r2_va` beats bare predicate;
                # if boolean (`mlp-feature`/`swiglu-conj`), check upgrade to `(if pred cont_stream 0)`!
                if cl["kind"] == "swiglu-gated" and cl["desc"][0] == "if0":
                    p_tr_only = _eval_desc_split(cl["desc"][1], x_tr_lags, stream_info, "tr", isin_lut)
                    p_va_only = _eval_desc_split(cl["desc"][1], x_va_lags, stream_info, "va", isin_lut)
                    r2_p_va = _heldout_r2_1d(p_tr_only, cl["a_tr"], p_va_only, cl["a_va"])
                    if r2_va <= r2_p_va:
                        continue
                elif cont_up_mlp:
                    gated_up = _find_best_gated_cont_upgrade(
                        cl["desc"], cl["f_tr"], cl["f_va"], cl["a_tr"], cl["a_va"],
                        float(cl["r2_tr"]), r2_va, cont_up_mlp,
                        b_dof=b_dof, strict_dof=cfg.strict_dof, min_delta_r2_tr=0.06,
                    )
                    if gated_up is not None:
                        desc_g, fg_tr, fg_va, r2_g_tr, r2_g_va, cont_sn = gated_up
                        cl = dict(cl)
                        cl["desc"] = desc_g
                        cl["f_tr"] = fg_tr
                        cl["f_va"] = fg_va
                        cl["r2_tr"] = r2_g_tr
                        cl["kind"] = "swiglu-gated"
                        cl["dep_streams"] = list(dict.fromkeys([*cl["dep_streams"], cont_sn]))
                        r2_va = r2_g_va

                is_gated = cl["kind"] == "swiglu-gated"
                mask_tr = (np.abs(cl["f_tr"]) > 1e-4) if is_gated else (cl["f_tr"] > 0.5)
                mask_va = (np.abs(cl["f_va"]) > 1e-4) if is_gated else (cl["f_va"] > 0.5)
                kl_on: float | None = None
                kl_off: float | None = None
                if run_causal and n_causal_checks < max_causal_per_layer:
                    if not (mask_va.any() and (~mask_va).any()):
                        continue
                    ab_grp: dict[str, torch.Tensor] = {}
                    for u_s in kept_units:
                        bu = u_s.rstrip("+-")
                        pts = bu.split()
                        if pts[1] == "MLP":
                            tr_u = mlp_tr_l[:, :, int(pts[2])]
                        else:
                            hi, ci = (int(z) for z in pts[2].split(".", 1))
                            tr_u = _act_cpu(l, "ov")[:vs, :, hi * ly.head_dim + ci]
                        off_v = float(tr_u[~mask_tr].mean()) if (~mask_tr).any() else float(tr_u.mean())
                        ab_grp[bu] = torch.full((1, T), off_v, device=dev, dtype=dt)
                    assert val_kl_on_off is not None
                    kl_on, kl_off = val_kl_on_off(mask_va, ablate=ab_grp)
                    n_causal_checks += 1
                    if cfg.verify_subcircuit:
                        if kl_on < max(1e-4, 2.0 * kl_off):
                            continue
                    elif kl_on <= max(1e-5, 1.25 * kl_off):
                        continue

                ex_c = _materialize_desc(cl["desc"], _in_set)
                e_dof = shrdlu.expr_dof(ex_c)
                if cfg.strict_dof and e_dof >= b_dof:
                    continue

                for dep in cl["dep_streams"]:
                    _mat(dep)

                w_s_sum = np.zeros(d, dtype=np.float64)
                w_r_sum = np.zeros(d, dtype=np.float64)
                w_dir_sum = np.zeros(d, dtype=np.float64)
                a_sc_tr = float(cl["a_tr"][mask_tr].mean()) if mask_tr.any() else 1.0
                for u_s in kept_units:
                    info_w = _unit_write_vec_by_name(lst, u_s)
                    if info_w is not None:
                        li_w, site_w, wv = info_w
                        w_dir_sum += wv
                        w_s_sum += a_sc_tr * _sw_d(li_w, site_w, wv)
                        w_r_sum += a_sc_tr * _rw_d(li_w, site_w, wv)
                pol_s, tgt_s, ef_s, _ = _sharp_d(W_E_dt, w_s_sum)
                pol_r, tgt_r, ef_r, mean_r = _sharp_d(W_U_dt, w_r_sum)
                basis_tag = f"S->{'S+R' if (pol_s != 'none' and pol_r != 'none') else ('R' if pol_r != 'none' else ('S' if pol_s != 'none' else 'latent'))}"

                pref = "conj" if cl["kind"] == "swiglu-conj" else ("gated" if is_gated else "feat")
                cname = _slug_name(pref, cl["slug_tids"], decode_token, used_names)
                gl = f"{cl['kind']} ({_gloss_tokens(cl['slug_tids'][:4], decode_token)}, r2_tr={cl['r2_tr']:.2f}, r2_va={r2_va:.2f})"
                if pol_r != "none":
                    gl += f" => {pol_r} {_gloss_tokens(tgt_r[:4], decode_token)}"

                entry = _CircuitEntry(
                    name=cname, kind=cl["kind"], expr=ex_c,
                    units=kept_units, layers=[l],
                    relp_score=float(cl["sc"]), bank_dof=b_dof, expr_dof=e_dof,
                    ablate_kl=None if kl_on is None else round(kl_on, 5),
                    control_kl=None if kl_off is None else round(kl_off, 5),
                    metrics={
                        "basis": basis_tag, "r2_tr": round(cl["r2_tr"], 4), "r2_va": round(r2_va, 4),
                        "n_units": len(kept_units), "s_out": tgt_s[:4], "r_out": tgt_r[:4],
                        "trig": cl["slug_tids"][:max_set],
                    },
                    is_hole=False, gloss=gl, layer=l, sublayer="mlp", head=None,
                    recruited=bool(cl.get("recruited", False)),
                    notes=f"[{basis_tag}] {cl['kind']} ({len(kept_units)} units): {gl}",
                )
                circuits.append(entry)
                added.append(entry)
                stream_exprs.append((cname, ex_c, cl["kind"], gl))

                w_dir_n = float(np.linalg.norm(w_dir_sum))
                stream_info[cname] = {
                    "kind": "real" if is_gated else "bool",
                    "act_tr": cl["f_tr"], "act_va": cl["f_va"],
                    "bool_tr": mask_tr, "bool_va": mask_va,
                    "gloss": gl, "layer": l, "sublayer": "mlp",
                    "write_dir": (w_dir_sum / w_dir_n).astype(np.float32) if w_dir_n > 1e-8 else None,
                }
                for u_s in kept_units:
                    bu = u_s.rstrip("+-")
                    layer_taken.add(bu)
                    lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                    unit_to_stream[bu] = cname
                    pts = bu.split()
                    if pts[1] == "MLP":
                        claimed_mlp.add((l, int(pts[2])))
                    elif pts[1] == "OV":
                        hi, ci = (int(z) for z in pts[2].split(".", 1))
                        claimed_ov.add((l, hi, ci))

                if pol_r in ("boost", "suppress") and tgt_r:
                    w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                    if float(w_eff) > 0.05:
                        combine_rules.append(([pol_r, cname, _out_tgt(tgt_r), w_eff], _gloss_tokens(tgt_r[:4], decode_token)))

        # Emit late-layer batched R-lens draft refinement rules cleanly into `refine_rules`
        if raw_r_refine:
            raw_r_refine.sort(key=lambda z: -z["r2_tr"])
            for rr in raw_r_refine[:16]:
                bu = f"L{l} MLP {rr['m']}"
                if bu in layer_taken:
                    continue
                r2_va = _heldout_r2_1d(rr["f_tr"], rr["a_tr"], rr["f_va"], rr["a_va"])
                if r2_va < 0.25:
                    continue
                mask_tr = rr["f_tr"] > 0.5
                mask_va = rr["f_va"] > 0.5
                if not (mask_va.any() and (~mask_va).any()):
                    continue
                a_sc_tr = float(rr["a_tr"][mask_tr].mean()) if mask_tr.any() else 1.0
                wv = ly.mlp[rr["m"], 2].astype(np.float64) * rr["sgn"]
                pol_r, tgt_r, ef_r, mean_r = _sharp_d(W_U_dt, a_sc_tr * _rw_d(l, "mlp", wv))
                if pol_r == "none" or not tgt_r:
                    continue
                w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                if float(w_eff) <= 0.05:
                    continue
                rule = [pol_r, _in_set("out", rr["r_toks"]), _out_tgt(tgt_r), w_eff]
                b_dof = _mlp_unit_dof(ly, rr["m"])
                e_dof = shrdlu.expr_dof(rule)
                if cfg.strict_dof and e_dof >= b_dof:
                    continue
                kl_on_r: float | None = None
                kl_off_r: float | None = None
                if run_causal and n_causal_checks < max_causal_per_layer:
                    tr_u = mlp_tr_l[:, :, rr["m"]]
                    off_v = float(tr_u[~mask_tr].mean()) if (~mask_tr).any() else float(tr_u.mean())
                    assert val_kl_on_off is not None
                    kl_on_r, kl_off_r = val_kl_on_off(mask_va, ablate={bu: torch.full((1, T), off_v, device=dev, dtype=dt)})
                    n_causal_checks += 1
                    if cfg.verify_subcircuit:
                        if kl_on_r < max(1e-4, 2.0 * kl_off_r):
                            continue
                    elif kl_on_r <= max(1e-5, 1.3 * kl_off_r):
                        continue
                cname = _slug_name("refine", [rr["r_toks"][0], tgt_r[0]], decode_token, used_names)
                gl = f"draft({_gloss_tokens(rr['r_toks'][:4], decode_token)}) => {pol_r} {_gloss_tokens(tgt_r[:4], decode_token)}"
                entry = _CircuitEntry(
                    name=cname, kind="r-refine", expr=rule,
                    units=[f"{bu}{'+' if rr['sgn'] > 0 else '-'}"], layers=[l],
                    relp_score=float(rr["sc"]), bank_dof=b_dof, expr_dof=e_dof,
                    ablate_kl=None if kl_on_r is None else round(kl_on_r, 5),
                    control_kl=None if kl_off_r is None else round(kl_off_r, 5),
                    metrics={"basis": "R->R", "draft_trig": rr["r_toks"], "targets": tgt_r, "r2_tr": round(rr["r2_tr"], 4), "r2_va": round(r2_va, 4)},
                    is_hole=False, gloss=gl, layer=l, sublayer="mlp", head=None,
                    notes=f"[R->R] batched draft refinement: {gl}",
                )
                circuits.append(entry)
                added.append(entry)
                refine_rules.append((rule, gl))
                layer_taken.add(bu)
                claimed_mlp.add((l, rr["m"]))
                lifted_unit_dof[bu] = b_dof

    return added


def _lift_rlens_draft_refinement(
    lst: asm.Listing,
    base_run: interp.Run,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    *,
    dev: torch.device,
    dt: torch.dtype,
    cfg: DecompileConfig,
    scores: dict[str, np.ndarray],
    W_E_dt: torch.Tensor,
    W_U_dt: torch.Tensor,
    rs_lenses: lens.RSLenses | None,
    layer_range: tuple[int, int],
    claimed_ov: set[tuple[int, int, int]],
    claimed_mlp: set[tuple[int, int]],
    lifted_unit_dof: dict[str, int],
    stream_info: dict[str, dict[str, Any]],
    refine_rules: list[tuple[Any, str]],
    circuits: list[_CircuitEntry],
    used_names: set[str],
    rho_out_tr: float,
    stream_stats: Any | None = None,
    scan_all_band_units: bool = False,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    use_str_lits: bool = False,
    val_kl_on_off: Callable[..., tuple[float, float]] | None = None,
    layer_act_cpu: Callable[[int, str], np.ndarray] | None = None,
    layer_draft_top1: Callable[[int, str], np.ndarray] | None = None,
    s_read_batch_tensor: Callable[[int, str, np.ndarray], torch.Tensor] | None = None,
    r_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    materialize_stream: Callable[[str], None] | None = None,
) -> list[_CircuitEntry]:
    """Mechanism 5: Full late-layer batched R-lens draft refinement across unclaimed live MLP & OV units."""
    L, d, C = lst.n_layers, lst.d, lst.out
    if L < 2 or layer_draft_top1 is None:
        return []
    l_lo, l_hi = layer_range
    l_start = max(l_lo, max(1, L // 2))
    if l_start >= l_hi:
        return []

    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    V = int(lst.vocab) if lst.vocab is not None else int(W_E_dt.shape[0])
    max_set = min(8, max(4, cfg.max_set_tokens))
    r2_tr_floor = 0.45 if C <= 32 else 0.25
    r2_va_floor = 0.20

    _in_set = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _out_tgt = lambda tids: _out_target_expr(
        tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _act_cpu = layer_act_cpu or (lambda li, ka: base_run.layers[li][ka].detach().float().cpu().numpy())

    def _sr_batch(li: int, site: str, W_c: np.ndarray) -> torch.Tensor:
        if s_read_batch_tensor is not None:
            return s_read_batch_tensor(li, site, W_c)
        if rs_lenses is not None:
            return rs_lenses.s_read_batch_tensor(li, site, W_c, W_E_dt)
        return torch.as_tensor(np.ascontiguousarray(W_c, dtype=np.float32), device=dev, dtype=dt) @ W_E_dt.T

    def _rw_d(li: int, site: str, v_d: np.ndarray) -> np.ndarray:
        if r_write_dvec is not None:
            return r_write_dvec(li, site, v_d)
        if rs_lenses is not None:
            R = rs_lenses.R_attn[li] if site == "attn" else rs_lenses.R_mlp[li]
            return R @ v_d.astype(np.float64)
        return v_d.astype(np.float64)

    def _sharp_d(W_t: torch.Tensor, v_d: np.ndarray) -> tuple[str, list[int], float, float]:
        vt = torch.as_tensor(np.ascontiguousarray(v_d, dtype=np.float32), device=dev, dtype=W_t.dtype)
        u_t = vt.unsqueeze(0) @ W_t.T
        return _select_sharp_targets_batch(
            u_t, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac
        )[0][0]

    def _mat(sn: str) -> None:
        if materialize_stream is not None:
            materialize_stream(sn)

    isin_lut = _make_isin_lut(max(V, C), x_tr, x_va)
    pos_map_0 = _build_token_index(x_tr)
    added: list[_CircuitEntry] = []

    for l in range(l_start, l_hi):
        ly = lst.layers[l]
        excl_layer: set[str] = {f"L{li} OV {hi}.{ci}" for (li, hi, ci) in claimed_ov if li == l}
        excl_layer |= {f"L{li} MLP {mi}" for (li, mi) in claimed_mlp if li == l}
        layer_taken: set[str] = set(excl_layer)
        run_causal = (val_kl_on_off is not None) and (cfg.verify_subcircuit or not scan_all_band_units)
        n_causal_checks = 0
        max_causal_per_layer = 32

        for site in ("mlp", "attn"):
            act_key = "mlp" if site == "mlp" else "ov"
            if f"L{l} {site}" not in base_run.resid or act_key not in base_run.layers[l]:
                continue
            if site == "mlp" and ly.mlp.shape[0] <= 0:
                continue

            act_all_l = _act_cpu(l, act_key)
            Tq = int(act_all_l.shape[1])
            last_only_l = (Tq == 1 and T > 1)
            if Tq != T and not last_only_l:
                continue

            d_all = layer_draft_top1(l, site)
            draft_tr_l = d_all[:vs, -1:] if last_only_l else d_all[:vs]
            draft_va_l = d_all[vs:, -1:] if last_only_l else d_all[vs:]
            x_tr_s = x_tr[:, -1:] if last_only_l else x_tr
            x_va_s = x_va[:, -1:] if last_only_l else x_va
            pmap_0_s = _build_token_index(x_tr_s) if last_only_l else pos_map_0
            draft_pos_map = _build_token_index(draft_tr_l)
            N_tr = int(draft_tr_l.size)

            # Collect unclaimed live units for this site
            unit_meta: list[tuple[float, str, int, int, int]] = []  # (score, base_uid, flat_idx, h_or_0, c_or_m)
            if site == "mlp":
                mlp_sc_l = scores["mlp"][l]
                for m in range(int(ly.mlp.shape[0])):
                    if (l, m) in claimed_mlp or f"L{l} MLP {m}" in layer_taken or not ly.mlp[m, 2].any():
                        continue
                    unit_meta.append((float(mlp_sc_l[m]), f"L{l} MLP {m}", m, 0, m))
                unit_meta.sort(key=lambda z: -z[0])
                if not scan_all_band_units:
                    unit_meta = unit_meta[: max(cfg.top_k_mlp_units, 128)]
            else:
                H_l, D_l = ly.heads, ly.head_dim
                ov_sc_l = scores["ov"][l]
                for h in range(H_l):
                    for c in range(D_l):
                        if (l, h, c) in claimed_ov or f"L{l} OV {h}.{c}" in layer_taken or not ly.ov[h, c, 2].any():
                            continue
                        unit_meta.append((float(ov_sc_l[h, c]), f"L{l} OV {h}.{c}", h * D_l + c, h, c))
                unit_meta.sort(key=lambda z: -z[0])
                if not scan_all_band_units:
                    unit_meta = unit_meta[: max(cfg.top_k_ov_units, 128)]

            if not unit_meta:
                continue

            n_u = len(unit_meta)
            if site == "mlp":
                m_ids = [z[4] for z in unit_meta]
                W_g = ly.mlp[m_ids, 0].astype(np.float32)
                W_u = ly.mlp[m_ids, 1].astype(np.float32)
                W_rd_pos = W_g + W_u
                W_rd_neg = W_g - W_u
            else:
                W_v_list = []
                W_g_list = []
                for _, _, _, h_i, c_i in unit_meta:
                    v_sc = 1.0
                    if ly.v_conv is not None:
                        vs_c = float(ly.v_conv[h_i, c_i].sum())
                        if abs(vs_c) > 1e-4:
                            v_sc = vs_c
                    W_v_list.append(ly.ov[h_i, c_i, 1] * v_sc)
                    W_g_list.append(ly.ov[h_i, c_i, 0])
                W_v_arr = np.stack(W_v_list, axis=0).astype(np.float32)
                W_g_arr = np.stack(W_g_list, axis=0).astype(np.float32)
                W_rd_pos = W_v_arr + W_g_arr
                W_rd_neg = -W_v_arr + W_g_arr

            # Batched on-device R-lens & S-lens read projections (zero [K, C] CPU copy)
            rr_sharp_pos: list[list[int]] = []
            rr_sharp_neg: list[list[int]] = []
            rr_peaks_pos: list[list[int]] = []
            rr_peaks_neg: list[list[int]] = []
            rr_z_pos: list[float] = []
            rr_z_neg: list[float] = []
            sr_z_pos: list[float] = []
            sr_z_neg: list[float] = []
            sr_peaks_pos: list[list[int]] = []
            sr_peaks_neg: list[list[int]] = []

            def _max_z(mat_t: torch.Tensor) -> list[float]:
                mf = mat_t.float()
                mu = mf.mean(dim=-1)
                sd = mf.std(dim=-1, correction=0).clamp_min(1e-8)
                return ((mf.amax(dim=-1) - mu) / sd).cpu().tolist()

            for s0 in range(0, n_u, 256):
                e0 = min(n_u, s0 + 256)
                rr_p = _r_read_batch_tensor_for_layer(rs_lenses, l, site, W_rd_pos[s0:e0], W_U_dt)
                sh_p = _select_sharp_targets_batch(rr_p, d_model=d, max_targets=max_set, min_energy_frac=cfg.min_wu_energy_frac)
                pk_p = _extract_slens_peaks_batch(rr_p, max_tokens=max_set)
                rr_z_pos.extend(_max_z(rr_p))
                for (rp_pos, _), (pk_pos, _) in zip(sh_p, pk_p):
                    rr_sharp_pos.append(list(rp_pos[1]) if rp_pos[0] == "boost" else [])
                    rr_peaks_pos.append(pk_pos)
                del rr_p

                rr_n = _r_read_batch_tensor_for_layer(rs_lenses, l, site, W_rd_neg[s0:e0], W_U_dt)
                sh_n = _select_sharp_targets_batch(rr_n, d_model=d, max_targets=max_set, min_energy_frac=cfg.min_wu_energy_frac)
                pk_n = _extract_slens_peaks_batch(rr_n, max_tokens=max_set)
                rr_z_neg.extend(_max_z(rr_n))
                for (rn_pos, _), (pk_pos, _) in zip(sh_n, pk_n):
                    rr_sharp_neg.append(list(rn_pos[1]) if rn_pos[0] == "boost" else [])
                    rr_peaks_neg.append(pk_pos)
                del rr_n

                sr_p = _sr_batch(l, site, W_rd_pos[s0:e0])
                sr_z_pos.extend(_max_z(sr_p))
                sr_peaks_pos.extend([pk[0] for pk in _extract_slens_peaks_batch(sr_p, max_tokens=max_set)])
                del sr_p

                sr_n = _sr_batch(l, site, W_rd_neg[s0:e0])
                sr_z_neg.extend(_max_z(sr_n))
                sr_peaks_neg.extend([pk[0] for pk in _extract_slens_peaks_batch(sr_n, max_tokens=max_set)])
                del sr_n

            # Upstream committed boolean `seed_streams` for `(and (in? out S_draft) pred_in)` check
            up_bool_streams: list[tuple[str, dict[str, Any]]] = []
            for sn, si in stream_info.items():
                sl_s = int(si.get("layer", -1))
                ssub_s = str(si.get("sublayer", ""))
                if sl_s < l or (site == "mlp" and sl_s == l and ssub_s == "attn"):
                    if si["bool_tr"].shape == x_tr.shape:
                        up_bool_streams.append((sn, si))

            act_tr_l = act_all_l[:vs].astype(np.float64)
            act_va_l = act_all_l[vs:].astype(np.float64)
            raw_cands: list[dict[str, Any]] = []

            for idx_u, (sc_u, base_uid, flat_u, h_i, c_i) in enumerate(unit_meta):
                a_tr_raw = act_tr_l[:, :, flat_u]
                a_va_raw = act_va_l[:, :, flat_u]
                if float(a_tr_raw.std()) < 1e-5:
                    continue
                p_max, n_max = float(a_tr_raw.max()), float(abs(a_tr_raw.min()))
                pole_signs = [1] if p_max >= n_max else [-1]
                if min(p_max, n_max) >= max(0.5, 0.35 * max(p_max, n_max)):
                    pole_signs.append(-pole_signs[0])

                for sgn in pole_signs:
                    a_tr_p = a_tr_raw * sgn
                    a_va_p = a_va_raw * sgn
                    y_flat = a_tr_p.reshape(-1)
                    y_c = y_flat - y_flat.mean()
                    y_ss = float(np.dot(y_c, y_c))
                    if y_ss < 1e-10:
                        continue

                    cand_tok_lists: list[list[int]] = []
                    if sgn > 0:
                        if rr_sharp_pos[idx_u]:
                            cand_tok_lists.append(rr_sharp_pos[idx_u])
                        if rr_peaks_pos[idx_u]:
                            cand_tok_lists.append(rr_peaks_pos[idx_u])
                        rz_u, sz_u = rr_z_pos[idx_u], sr_z_pos[idx_u]
                        sr_pk_u = sr_peaks_pos[idx_u]
                    else:
                        if rr_sharp_neg[idx_u]:
                            cand_tok_lists.append(rr_sharp_neg[idx_u])
                        if rr_peaks_neg[idx_u]:
                            cand_tok_lists.append(rr_peaks_neg[idx_u])
                        rz_u, sz_u = rr_z_neg[idx_u], sr_z_neg[idx_u]
                        sr_pk_u = sr_peaks_neg[idx_u]

                    if not cand_tok_lists:
                        continue

                    best_s_draft: list[int] = []
                    best_r2_tr = 0.0
                    best_m_tr: np.ndarray | None = None
                    seen_sd: set[tuple[int, ...]] = set()
                    for raw_tl in cand_tok_lists:
                        pruned = _greedy_prune_tokens(
                            raw_tl, draft_pos_map, y_c, y_ss,
                            max_tokens=max_set, first_min_r2=0.08, min_gain=0.02, allow_weak_seed=False,
                        )
                        if not pruned:
                            continue
                        tk = tuple(pruned)
                        if tk in seen_sd:
                            continue
                        seen_sd.add(tk)
                        m_tr = _fast_isin(draft_tr_l, pruned, isin_lut)
                        n_m = int(m_tr.sum())
                        if n_m <= 0 or n_m >= N_tr:
                            continue
                        r2_t = _bin_pos_r2(n_m, float(y_c[m_tr.reshape(-1)].sum()), N_tr, y_ss)
                        if r2_t > best_r2_tr:
                            best_r2_tr = r2_t
                            best_s_draft = pruned
                            best_m_tr = m_tr

                    if not best_s_draft or best_m_tr is None or best_r2_tr < r2_tr_floor:
                        continue

                    # Guard against stealing a pure S-lens input feature that happens to correlate with draft
                    if sz_u > 1.5 * max(rz_u, 1e-4) and sr_pk_u:
                        s_tok_p = _greedy_prune_tokens(
                            sr_pk_u, pmap_0_s, y_c, y_ss,
                            max_tokens=max_set, first_min_r2=0.08, min_gain=0.02, allow_weak_seed=False,
                        )
                        if s_tok_p:
                            m_tok_tr = _fast_isin(x_tr_s, s_tok_p, isin_lut)
                            r2_tok_tr = _bin_pos_r2(int(m_tok_tr.sum()), float(y_c[m_tok_tr.reshape(-1)].sum()), N_tr, y_ss)
                            if r2_tok_tr > best_r2_tr + 0.05:
                                continue

                    m_va = _fast_isin(draft_va_l, best_s_draft, isin_lut)
                    if not (m_va.any() and (~m_va).any()):
                        continue
                    f_tr = best_m_tr.astype(np.float64)
                    f_va = m_va.astype(np.float64)
                    r2_va = _heldout_r2_1d(f_tr, a_tr_p, f_va, a_va_p)
                    if r2_va < r2_va_floor:
                        continue

                    # Check conjunctive upgrade `(and (in? out S_draft) pred_in)` when ΔR²_tr >= +0.08!
                    pred_in_desc: tuple[Any, ...] | None = None
                    pred_in_deps: list[str] = []
                    pred_in_gl = ""
                    best_conj_tr = best_r2_tr
                    best_conj_spec: tuple[tuple[Any, ...], np.ndarray, np.ndarray, list[str], str] | None = None

                    # Candidate input token predicates
                    in_tok_cands: list[list[int]] = []
                    if sr_pk_u:
                        in_tok_cands.append(sr_pk_u)
                    st_l0 = _stream_lag_toks(stream_stats, l, act_key, flat_u, sgn, 0, max_set)
                    if st_l0:
                        in_tok_cands.append(st_l0)
                    for raw_in in in_tok_cands:
                        pr_in = _greedy_prune_tokens(
                            raw_in, pmap_0_s, y_c, y_ss,
                            max_tokens=max_set, first_min_r2=0.04, min_gain=0.02, allow_weak_seed=True,
                        )
                        if not pr_in:
                            continue
                        mi_tr = _fast_isin(x_tr_s, pr_in, isin_lut)
                        mc_tr = best_m_tr & mi_tr
                        n_mc = int(mc_tr.sum())
                        if n_mc < 2 or n_mc >= N_tr or np.array_equal(mc_tr, best_m_tr):
                            continue
                        r2_c = _bin_pos_r2(n_mc, float(y_c[mc_tr.reshape(-1)].sum()), N_tr, y_ss)
                        if r2_c >= best_r2_tr + 0.08 and r2_c > best_conj_tr:
                            mi_va = _fast_isin(x_va_s, pr_in, isin_lut)
                            best_conj_tr = r2_c
                            best_conj_spec = (
                                ("tok", 0, tuple(pr_in)),
                                mc_tr,
                                m_va & mi_va,
                                [],
                                _gloss_tokens(pr_in[:3], decode_token),
                            )

                    # Candidate upstream committed boolean `seed_streams`
                    for sn, si in up_bool_streams[:8]:
                        sb_tr = si["bool_tr"][:, -1:] if last_only_l else si["bool_tr"]
                        mc_tr = best_m_tr & sb_tr
                        n_mc = int(mc_tr.sum())
                        if n_mc < 2 or n_mc >= N_tr or np.array_equal(mc_tr, best_m_tr):
                            continue
                        r2_c = _bin_pos_r2(n_mc, float(y_c[mc_tr.reshape(-1)].sum()), N_tr, y_ss)
                        if r2_c >= best_r2_tr + 0.08 and r2_c > best_conj_tr:
                            sb_va = si["bool_va"][:, -1:] if last_only_l else si["bool_va"]
                            best_conj_tr = r2_c
                            best_conj_spec = (
                                ("seed", 0, sn, si["kind"] == "bool"),
                                mc_tr,
                                m_va & sb_va,
                                [sn],
                                sn,
                            )

                    if best_conj_spec is not None:
                        p_desc_c, mc_tr, mc_va, deps_c, gl_c = best_conj_spec
                        if mc_va.any() and (~mc_va).any():
                            r2_va_c = _heldout_r2_1d(mc_tr.astype(np.float64), a_tr_p, mc_va.astype(np.float64), a_va_p)
                            if r2_va_c >= max(r2_va_floor, r2_va):
                                best_r2_tr = best_conj_tr
                                r2_va = r2_va_c
                                best_m_tr = mc_tr
                                m_va = mc_va
                                f_tr = mc_tr.astype(np.float64)
                                f_va = mc_va.astype(np.float64)
                                pred_in_desc = p_desc_c
                                pred_in_deps = deps_c
                                pred_in_gl = gl_c

                    raw_cands.append({
                        "r2_tr": best_r2_tr,
                        "r2_va": r2_va,
                        "l": l,
                        "site": site,
                        "sc": sc_u,
                        "seed_uid": f"{base_uid}{'+' if sgn > 0 else '-'}",
                        "draft_toks": best_s_draft,
                        "pred_in_desc": pred_in_desc,
                        "pred_in_deps": pred_in_deps,
                        "pred_in_gl": pred_in_gl,
                        "f_tr": f_tr,
                        "f_va": f_va,
                        "a_tr": a_tr_p,
                        "a_va": a_va_p,
                        "last_only": last_only_l,
                    })

            if not raw_cands:
                continue

            # Deduplicate by `(tuple(draft_toks), pred_in_desc)` and recruit co-firing R-lens units in layer `l`
            raw_cands.sort(key=lambda z: -z["r2_tr"])
            by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
            for rc in raw_cands:
                key_r = (tuple(rc["draft_toks"]), rc["pred_in_desc"])
                if key_r not in by_key:
                    rc["seed_uids"] = [rc["seed_uid"]]
                    by_key[key_r] = rc
                elif rc["seed_uid"] not in by_key[key_r]["seed_uids"]:
                    by_key[key_r]["seed_uids"].append(rc["seed_uid"])

            for cl in sorted(by_key.values(), key=lambda z: -z["r2_tr"]):
                seed_avail = [u_s for u_s in cl["seed_uids"] if u_s.rstrip("+-") not in layer_taken]
                if not seed_avail:
                    continue
                rec = recruit_units_for_features(
                    lst, base_run, l,
                    cl["f_tr"][..., None], cl["f_va"][..., None], vs,
                    seed_avail, layer_taken,
                    min_r2_tr=0.25, min_r2_va=0.20, max_units=96, device=dev,
                )
                kept_units = [u_s for u_s in rec if u_s.rstrip("+-") not in layer_taken]
                if not kept_units:
                    continue

                mask_tr = cl["f_tr"] > 0.5
                mask_va = cl["f_va"] > 0.5
                if not (mask_va.any() and (~mask_va).any()):
                    continue

                # Extract sharp R-lens write targets across recruited units
                w_r_sum = np.zeros(d, dtype=np.float64)
                a_sc_tr = float(cl["a_tr"][mask_tr].mean()) if mask_tr.any() else 1.0
                for u_s in kept_units:
                    info_w = _unit_write_vec_by_name(lst, u_s)
                    if info_w is not None:
                        li_w, site_w, wv = info_w
                        w_r_sum += a_sc_tr * _rw_d(li_w, site_w, wv)
                pol, tgt_r, ef_r, mean_r = _sharp_d(W_U_dt, w_r_sum)
                if pol not in ("boost", "suppress") or not tgt_r:
                    continue
                w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                if float(w_eff) <= 0.05:
                    continue

                cond_draft = _in_set("out", cl["draft_toks"])
                if cl["pred_in_desc"] is not None:
                    cond_r: Any = ["and", cond_draft, _materialize_desc(cl["pred_in_desc"], _in_set)]
                else:
                    cond_r = cond_draft
                rule = [pol, cond_r, _out_tgt(tgt_r), w_eff]

                b_dof = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_units)
                e_dof = shrdlu.expr_dof(rule)
                if cfg.strict_dof and e_dof >= b_dof:
                    continue

                kl_on_r: float | None = None
                kl_off_r: float | None = None
                if run_causal and n_causal_checks < max_causal_per_layer:
                    ab_grp: dict[str, torch.Tensor] = {}
                    for u_s in kept_units:
                        bu = u_s.rstrip("+-")
                        pts = bu.split()
                        if pts[1] == "MLP":
                            tr_u = _act_cpu(l, "mlp")[:vs, :, int(pts[2])]
                        else:
                            hi, ci = (int(z) for z in pts[2].split(".", 1))
                            tr_u = _act_cpu(l, "ov")[:vs, :, hi * ly.head_dim + ci]
                        off_v = float(tr_u[~mask_tr].mean()) if (~mask_tr).any() else float(tr_u.mean())
                        ab_grp[bu] = torch.full((1, int(tr_u.shape[1])), off_v, device=dev, dtype=dt)
                    assert val_kl_on_off is not None
                    mask_kl = mask_va if not cl["last_only"] else mask_va[:, 0]
                    kl_on_r, kl_off_r = val_kl_on_off(mask_kl, ablate=ab_grp)
                    n_causal_checks += 1
                    if cfg.verify_subcircuit:
                        if kl_on_r < max(1e-4, 2.0 * kl_off_r):
                            continue
                    elif kl_on_r <= max(1e-5, 1.3 * kl_off_r):
                        continue

                for dep in cl["pred_in_deps"]:
                    _mat(dep)

                cname = _slug_name("refine", [cl["draft_toks"][0], tgt_r[0]], decode_token, used_names)
                gl = f"draft({_gloss_tokens(cl['draft_toks'][:4], decode_token)})"
                if cl["pred_in_gl"]:
                    gl += f" & {cl['pred_in_gl']}"
                gl += f" => {pol} {_gloss_tokens(tgt_r[:4], decode_token)}"

                meta_rr: dict[str, Any] = {
                    "basis": "R->R",
                    "draft_trig": list(cl["draft_toks"]),
                    "targets": list(tgt_r),
                    "pol": pol,
                    "r2_tr": round(float(cl["r2_tr"]), 4),
                    "r2_va": round(float(cl["r2_va"]), 4),
                    "recruited": True,
                    "n_units": len(kept_units),
                }
                if cl["pred_in_gl"]:
                    meta_rr["pred_in"] = cl["pred_in_gl"]

                entry = _CircuitEntry(
                    name=cname, kind="r-refine", expr=rule,
                    units=kept_units, layers=[l],
                    relp_score=float(cl["sc"]), bank_dof=b_dof, expr_dof=e_dof,
                    ablate_kl=None if kl_on_r is None else round(kl_on_r, 5),
                    control_kl=None if kl_off_r is None else round(kl_off_r, 5),
                    metrics=meta_rr,
                    is_hole=False, gloss=gl, layer=l, sublayer=site, head=None,
                    recruited=True,
                    notes=f"[R->R] batched late-{site} draft refinement ({len(kept_units)} units): {gl}",
                )
                circuits.append(entry)
                added.append(entry)
                refine_rules.append((rule, gl))
                for u_s in kept_units:
                    bu = u_s.rstrip("+-")
                    layer_taken.add(bu)
                    lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                    pts = bu.split()
                    if pts[1] == "MLP":
                        claimed_mlp.add((l, int(pts[2])))
                    elif pts[1] == "OV":
                        hi, ci = (int(z) for z in pts[2].split(".", 1))
                        claimed_ov.add((l, hi, ci))

    return added


def _lift_polysemantic_branches(
    lst: asm.Listing,
    base_run: interp.Run,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    *,
    dev: torch.device,
    dt: torch.dtype,
    cfg: DecompileConfig,
    scores: dict[str, np.ndarray],
    W_E_dt: torch.Tensor,
    rs_lenses: lens.RSLenses | None,
    layer_range: tuple[int, int],
    claimed_ov: set[tuple[int, int, int]],
    claimed_mlp: set[tuple[int, int]],
    lifted_unit_dof: dict[str, int],
    unit_to_stream: dict[str, str],
    stream_info: dict[str, dict[str, Any]],
    stream_exprs: list[tuple[str, Any, str, str]],
    circuits: list[_CircuitEntry],
    used_names: set[str],
    stream_stats: Any | None = None,
    scan_all_band_units: bool = False,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    use_str_lits: bool = False,
    val_kl_on_off: Callable[..., tuple[float, float]] | None = None,
    layer_act_cpu: Callable[[int, str], np.ndarray] | None = None,
    s_read_batch_tensor: Callable[[int, str, np.ndarray], torch.Tensor] | None = None,
    materialize_stream: Callable[[str], None] | None = None,
) -> list[_CircuitEntry]:
    """Mechanism 1: Multi-branch sparse OMP (`k=2..4`) polysemantic splitting on unclaimed high-kurtosis units."""
    l_lo, l_hi = layer_range
    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    d = lst.d
    V = int(lst.vocab) if lst.vocab is not None else int(W_E_dt.shape[0])
    max_set = min(8, max(4, cfg.max_set_tokens))

    _in_set = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _act_cpu = layer_act_cpu or (lambda li, ka: base_run.layers[li][ka].detach().float().cpu().numpy())

    def _sr_batch(li: int, site: str, W_c: np.ndarray) -> torch.Tensor:
        if s_read_batch_tensor is not None:
            return s_read_batch_tensor(li, site, W_c)
        if rs_lenses is not None:
            return rs_lenses.s_read_batch_tensor(li, site, W_c, W_E_dt)
        return torch.as_tensor(np.ascontiguousarray(W_c, dtype=np.float32), device=dev, dtype=dt) @ W_E_dt.T

    def _mat(sn: str) -> None:
        if materialize_stream is not None:
            materialize_stream(sn)

    x_tr_lags = {k: _lag_arr(x_tr, k) for k in range(min(3, T))}
    x_va_lags = {k: _lag_arr(x_va, k) for k in range(min(3, T))}
    isin_lut = _make_isin_lut(V, x_tr, x_va)
    N_tr = int(x_tr.size)
    added: list[_CircuitEntry] = []

    for l in range(l_lo, l_hi):
        ly = lst.layers[l]
        excl_layer: set[str] = {f"L{li} OV {hi}.{ci}" for (li, hi, ci) in claimed_ov if li == l}
        excl_layer |= {f"L{li} MLP {mi}" for (li, mi) in claimed_mlp if li == l}
        layer_taken: set[str] = set(excl_layer)
        run_causal = (val_kl_on_off is not None) and (cfg.verify_subcircuit or not scan_all_band_units)
        n_causal_checks = 0
        max_causal_per_layer = 24

        for site in ("mlp", "attn"):
            act_key = "mlp" if site == "mlp" else "ov"
            if act_key not in base_run.layers[l]:
                continue
            if site == "mlp" and ly.mlp.shape[0] <= 0:
                continue
            act_all_l = _act_cpu(l, act_key)
            if int(act_all_l.shape[1]) != T:
                continue

            act_tr_l = act_all_l[:vs].astype(np.float64)
            act_va_l = act_all_l[vs:].astype(np.float64)
            U_l = int(act_tr_l.shape[-1])
            kurt_l = _excess_kurtosis(act_tr_l.reshape(-1, U_l))

            # Scan ONLY still-unclaimed high-kurtosis (`kurt >= 8.0`) live units!
            cand_units: list[tuple[float, str, int, int, int, float]] = []
            if site == "mlp":
                sc_l = scores["mlp"][l]
                for m in range(int(ly.mlp.shape[0])):
                    if (l, m) in claimed_mlp or f"L{l} MLP {m}" in layer_taken or not ly.mlp[m, 2].any():
                        continue
                    kv = float(kurt_l[m])
                    if kv >= 8.0 and float(act_tr_l[:, :, m].std()) >= 1e-5:
                        cand_units.append((float(sc_l[m]), f"L{l} MLP {m}", m, 0, m, kv))
            else:
                H_l, D_l = ly.heads, ly.head_dim
                sc_l = scores["ov"][l]
                for h in range(H_l):
                    for c in range(D_l):
                        if (l, h, c) in claimed_ov or f"L{l} OV {h}.{c}" in layer_taken or not ly.ov[h, c, 2].any():
                            continue
                        u = h * D_l + c
                        kv = float(kurt_l[u])
                        if kv >= 8.0 and float(act_tr_l[:, :, u].std()) >= 1e-5:
                            cand_units.append((float(sc_l[h, c]), f"L{l} OV {h}.{c}", u, h, c, kv))

            if not cand_units:
                continue
            cand_units.sort(key=lambda z: (-z[0], -z[5]))
            if not scan_all_band_units:
                cap_u = max(cfg.top_k_mlp_units, 128) if site == "mlp" else max(cfg.top_k_ov_units, 128)
                cand_units = cand_units[:cap_u]

            n_u = len(cand_units)
            if site == "mlp":
                m_ids = [z[4] for z in cand_units]
                W_read = (ly.mlp[m_ids, 0] + ly.mlp[m_ids, 1]).astype(np.float32)
                W_alt = (ly.mlp[m_ids, 0] - ly.mlp[m_ids, 1]).astype(np.float32)
            else:
                W_read = np.stack([ly.ov[z[3], z[4], 1] for z in cand_units], axis=0).astype(np.float32)
                W_alt = np.stack([ly.ov[z[3], z[4], 0] for z in cand_units], axis=0).astype(np.float32)

            sl_peaks: list[tuple[list[int], list[int]]] = []
            sl_alt_peaks: list[tuple[list[int], list[int]]] = []
            for s0 in range(0, n_u, 256):
                e0 = min(n_u, s0 + 256)
                sr_t = _sr_batch(l, site, W_read[s0:e0])
                sl_peaks.extend(_extract_slens_peaks_batch(sr_t, max_tokens=max_set))
                del sr_t
                sr_a = _sr_batch(l, site, W_alt[s0:e0])
                sl_alt_peaks.extend(_extract_slens_peaks_batch(sr_a, max_tokens=max_set))
                del sr_a

            up_streams: list[tuple[str, dict[str, Any]]] = []
            for sn, si in stream_info.items():
                sl_s = int(si.get("layer", -1))
                ssub_s = str(si.get("sublayer", ""))
                if sl_s < l or (site == "mlp" and sl_s == l and ssub_s == "attn"):
                    if si["bool_tr"].shape == x_tr.shape and si["bool_tr"].any():
                        up_streams.append((sn, si))

            cos_up: np.ndarray | None = None
            up_with_dir = [(i_s, sn, si) for i_s, (sn, si) in enumerate(up_streams) if si.get("write_dir") is not None]
            if up_with_dir:
                S_dirs = np.stack([si["write_dir"].astype(np.float64) for _, _, si in up_with_dir], axis=0)
                S_dirs /= np.maximum(np.linalg.norm(S_dirs, axis=-1, keepdims=True), 1e-12)
                Wr_n = W_read.astype(np.float64)
                Wr_n /= np.maximum(np.linalg.norm(Wr_n, axis=-1, keepdims=True), 1e-12)
                cos_up = Wr_n @ S_dirs.T

            raw_poly: list[dict[str, Any]] = []

            for idx_u, (sc_u, base_uid, flat_u, h_i, c_i, kv_u) in enumerate(cand_units):
                if base_uid in layer_taken:
                    continue
                a_tr = act_tr_l[:, :, flat_u]
                a_va = act_va_l[:, :, flat_u]
                y_flat = a_tr.reshape(-1)
                y_c = y_flat - y_flat.mean()
                y_ss = float(np.dot(y_c, y_c))
                if y_ss < 1e-10:
                    continue

                # Build compact mechanistic candidate boolean predicates (max 16 distinct low-DOF predicates)
                pred_cands: list[tuple[tuple[Any, ...], np.ndarray, list[int], list[str]]] = []
                seen_desc: set[tuple[Any, ...]] = set()

                def _try_add_pred(desc_p: tuple[Any, ...], m_tr: np.ndarray, tids: list[int], deps: list[str]) -> None:
                    if len(pred_cands) >= 16 or desc_p in seen_desc:
                        return
                    cnt = int(m_tr.sum())
                    if cnt < 2 or cnt >= N_tr - 2:
                        return
                    seen_desc.add(desc_p)
                    pred_cands.append((desc_p, m_tr, tids, deps))

                # 1. Individual top `+` and `-` S-lens tokens (covering both `+` and `-` SwiGLU poles)
                pos_pk, neg_pk = sl_peaks[idx_u]
                alt_pos, _ = sl_alt_peaks[idx_u]
                for t in list(dict.fromkeys(pos_pk[:4] + alt_pos[:4] + neg_pk[:2]))[:6]:
                    _try_add_pred(("tok", 0, (int(t),)), x_tr == int(t), [int(t)], [])

                # 2. `stream_stats.lag_triggers` at lags 0..2 (both poles)
                if stream_stats is not None:
                    for lag_k in range(min(3, T)):
                        for psgn in (1, -1):
                            st_ts = _stream_lag_toks(stream_stats, l, act_key, flat_u, psgn, lag_k, 4)
                            for t in st_ts[:2]:
                                _try_add_pred(("tok", lag_k, (int(t),)), x_tr_lags[lag_k] == int(t), [int(t)], [])

                # 3. Top cosine-aligned committed upstream `seed_streams`
                if cos_up is not None:
                    rc = cos_up[idx_u]
                    for rank_k in np.argsort(-np.abs(rc))[:4].tolist():
                        if abs(float(rc[rank_k])) >= 0.12:
                            _, sn, si = up_with_dir[rank_k]
                            _try_add_pred(("seed", 0, sn, si["kind"] == "bool"), si["bool_tr"], [], [sn])
                elif up_streams:
                    for sn, si in up_streams[:4]:
                        _try_add_pred(("seed", 0, sn, si["kind"] == "bool"), si["bool_tr"], [], [sn])

                # 4. Empirical individual top-firing tokens (lags 0..2, high-quantile for sparse high-kurtosis poles)
                if stream_stats is None or len(pred_cands) < 10:
                    for psgn in (1, -1):
                        a_p = a_tr * psgn
                        for lag_k in range(min(3, T)):
                            emp_k = _top_firing_tokens(a_p, x_tr_lags[lag_k], max_tokens=4, q_hi=0.985)
                            if not emp_k:
                                emp_k = _top_firing_tokens(a_p, x_tr_lags[lag_k], max_tokens=4, q_hi=0.96)
                            for t in emp_k[:2 if lag_k > 0 else 4]:
                                _try_add_pred(("tok", lag_k, (int(t),)), x_tr_lags[lag_k] == int(t), [int(t)], [])

                if len(pred_cands) < 2:
                    continue

                # Exact Gram-Schmidt sparse OMP (`k = 2..4` branches) strictly on train `[:vs]`
                q0 = np.full((N_tr, 1), 1.0 / math.sqrt(N_tr), dtype=np.float64)
                Q_sel = q0
                res = y_c.copy()
                r2_cur = 0.0
                sel_indices: list[int] = []
                sel_masks: list[np.ndarray] = []

                cand_vecs = [pc[1].reshape(-1).astype(np.float64) for pc in pred_cands]

                for step_k in range(4):
                    best_ci = -1
                    best_dr2 = 0.0
                    best_v_unit: np.ndarray | None = None

                    for ci, (_, m_c, _, _) in enumerate(pred_cands):
                        if ci in sel_indices:
                            continue
                        if sel_masks:
                            m_cnt = max(1, int(m_c.sum()))
                            too_close = False
                            for m_prev in sel_masks:
                                if int((m_c & m_prev).sum()) / m_cnt >= 0.20 or np.array_equal(m_c, m_prev):
                                    too_close = True
                                    break
                            if too_close:
                                continue
                        fv = cand_vecs[ci]
                        proj = Q_sel.T @ fv
                        v = fv - Q_sel @ proj
                        v_ss = float(np.dot(v, v))
                        if v_ss < 1e-10:
                            continue
                        dot_vr = float(np.dot(v, res))
                        dr2 = (dot_vr * dot_vr) / (v_ss * y_ss)
                        if dr2 > best_dr2:
                            best_dr2 = dr2
                            best_ci = ci
                            best_v_unit = v / math.sqrt(v_ss)

                    if best_ci < 0 or best_dr2 < 0.12 or best_v_unit is None:
                        break
                    sel_indices.append(best_ci)
                    sel_masks.append(pred_cands[best_ci][1])
                    Q_sel = np.concatenate([Q_sel, best_v_unit[:, None]], axis=1)
                    res = res - float(np.dot(best_v_unit, res)) * best_v_unit
                    r2_cur += best_dr2

                k_br = len(sel_indices)
                if k_br < 2 or r2_cur < 0.45:
                    continue

                # Order branches by ascending mean shift on train so enum codes `1..k` are clean & deterministic
                any_tr = np.zeros_like(sel_masks[0], dtype=bool)
                for mm in sel_masks:
                    any_tr |= mm
                base_mu = float(a_tr[~any_tr].mean()) if (~any_tr).any() else float(a_tr.mean())
                br_order = sorted(
                    range(k_br),
                    key=lambda bi: abs(float(a_tr[sel_masks[bi]].mean()) - base_mu),
                )
                ord_descs = [pred_cands[sel_indices[bi]][0] for bi in br_order]
                ord_m_tr = [sel_masks[bi] for bi in br_order]
                ord_tids = [t for bi in br_order for t in pred_cands[sel_indices[bi]][2]]
                ord_deps = list(dict.fromkeys(dp for bi in br_order for dp in pred_cands[sel_indices[bi]][3]))

                # Materialize exact priority `(cond (p1 1) (p2 2) ... (else 0))` enum stream on train & val
                enum_tr = np.zeros((vs, T), dtype=np.int64)
                enum_va = np.zeros((x_va.shape[0], T), dtype=np.int64)
                ord_m_va = [
                    _eval_desc_split(d_j, x_va_lags, stream_info, "va", isin_lut) > 0.5
                    for d_j in ord_descs
                ]
                for bi in range(k_br - 1, -1, -1):
                    enum_tr = np.where(ord_m_tr[bi], bi + 1, enum_tr)
                    enum_va = np.where(ord_m_va[bi], bi + 1, enum_va)

                oh_tr = np.stack([(enum_tr == (bi + 1)).astype(np.float64) for bi in range(k_br)], axis=-1)
                oh_va = np.stack([(enum_va == (bi + 1)).astype(np.float64) for bi in range(k_br)], axis=-1)
                r2_va = _heldout_r2_multi(oh_tr, a_tr, oh_va, a_va)
                if r2_va < 0.35:
                    continue

                raw_poly.append({
                    "r2_tr": r2_cur,
                    "r2_va": r2_va,
                    "k": k_br,
                    "sc": sc_u,
                    "base_uid": base_uid,
                    "site": site,
                    "descs": ord_descs,
                    "tids": ord_tids,
                    "deps": ord_deps,
                    "enum_tr": enum_tr,
                    "enum_va": enum_va,
                    "oh_tr": oh_tr,
                    "oh_va": oh_va,
                    "a_tr": a_tr,
                    "a_va": a_va,
                })

            if not raw_poly:
                continue

            raw_poly.sort(key=lambda z: -z["r2_tr"])
            for rp in raw_poly:
                if rp["base_uid"] in layer_taken:
                    continue
                rec = recruit_units_for_features(
                    lst, base_run, l,
                    rp["oh_tr"], rp["oh_va"], vs,
                    [rp["base_uid"]], layer_taken,
                    min_r2_tr=0.40, min_r2_va=0.35, max_units=96, device=dev,
                )
                kept_units = [u_s for u_s in rec if u_s.rstrip("+-") not in layer_taken]
                if not kept_units:
                    continue

                ex_poly: list[Any] = ["cond"]
                for bi, d_j in enumerate(rp["descs"]):
                    ex_poly.append([_materialize_desc(d_j, _in_set), bi + 1])
                ex_poly.append(["else", 0])

                b_dof = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_units)
                e_dof = shrdlu.expr_dof(ex_poly)
                if cfg.strict_dof and e_dof >= b_dof:
                    continue

                mask_tr = rp["enum_tr"] > 0
                mask_va = rp["enum_va"] > 0
                kl_on: float | None = None
                kl_off: float | None = None
                if run_causal and n_causal_checks < max_causal_per_layer:
                    if not (mask_va.any() and (~mask_va).any()):
                        continue
                    ab_grp: dict[str, torch.Tensor] = {}
                    for u_s in kept_units:
                        bu = u_s.rstrip("+-")
                        pts = bu.split()
                        if pts[1] == "MLP":
                            tr_u = _act_cpu(l, "mlp")[:vs, :, int(pts[2])]
                        else:
                            hi, ci = (int(z) for z in pts[2].split(".", 1))
                            tr_u = _act_cpu(l, "ov")[:vs, :, hi * ly.head_dim + ci]
                        off_v = float(tr_u[~mask_tr].mean()) if (~mask_tr).any() else float(tr_u.mean())
                        ab_grp[bu] = torch.full((1, T), off_v, device=dev, dtype=dt)
                    assert val_kl_on_off is not None
                    kl_on, kl_off = val_kl_on_off(mask_va, ablate=ab_grp)
                    n_causal_checks += 1
                    if cfg.verify_subcircuit:
                        if kl_on < max(1e-4, 2.0 * kl_off):
                            continue
                    elif kl_on <= max(1e-5, 1.25 * kl_off):
                        continue

                for dep in rp["deps"]:
                    _mat(dep)

                w_dir_sum = np.zeros(d, dtype=np.float64)
                for u_s in kept_units:
                    info_w = _unit_write_vec_by_name(lst, u_s)
                    if info_w is not None:
                        w_dir_sum += info_w[2]
                w_dir_n = float(np.linalg.norm(w_dir_sum))

                cname = _slug_name("poly", rp["tids"][:3], decode_token, used_names)
                gl = f"poly-{rp['k']}br ({_gloss_tokens(rp['tids'][:4], decode_token)}, r2_tr={rp['r2_tr']:.2f}, r2_va={rp['r2_va']:.2f})"
                entry = _CircuitEntry(
                    name=cname, kind="poly-branch", expr=ex_poly,
                    units=kept_units, layers=[l],
                    relp_score=float(rp["sc"]), bank_dof=b_dof, expr_dof=e_dof,
                    ablate_kl=None if kl_on is None else round(kl_on, 5),
                    control_kl=None if kl_off is None else round(kl_off, 5),
                    metrics={
                        "basis": "S->poly",
                        "n_branches": rp["k"],
                        "r2_tr": round(float(rp["r2_tr"]), 4),
                        "r2_va": round(float(rp["r2_va"]), 4),
                        "recruited": True,
                        "n_units": len(kept_units),
                    },
                    is_hole=False, gloss=gl, layer=l, sublayer=site, head=None,
                    recruited=True,
                    notes=f"[S->poly] {rp['k']}-branch polysemantic split ({len(kept_units)} units): {gl}",
                )
                circuits.append(entry)
                added.append(entry)
                stream_exprs.append((cname, ex_poly, "poly-branch", gl))
                stream_info[cname] = {
                    "kind": "enum",
                    "domain": rp["k"] + 1,
                    "act_tr": rp["enum_tr"].astype(np.float64),
                    "act_va": rp["enum_va"].astype(np.float64),
                    "bool_tr": mask_tr,
                    "bool_va": mask_va,
                    "gloss": gl,
                    "layer": l,
                    "sublayer": site,
                    "write_dir": (w_dir_sum / w_dir_n).astype(np.float32) if w_dir_n > 1e-8 else None,
                }
                for u_s in kept_units:
                    bu = u_s.rstrip("+-")
                    layer_taken.add(bu)
                    lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                    unit_to_stream[bu] = cname
                    pts = bu.split()
                    if pts[1] == "MLP":
                        claimed_mlp.add((l, int(pts[2])))
                    elif pts[1] == "OV":
                        hi, ci = (int(z) for z in pts[2].split(".", 1))
                        claimed_ov.add((l, hi, ci))

    return added


def _lift_bgdn_multislot_kv(
    lst: asm.Listing,
    base_run: interp.Run,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    *,
    dev: torch.device,
    dt: torch.dtype,
    cfg: DecompileConfig,
    scores: dict[str, np.ndarray],
    W_E_dt: torch.Tensor,
    W_U_dt: torch.Tensor,
    rs_lenses: lens.RSLenses | None,
    layer_range: tuple[int, int],
    claimed_ov: set[tuple[int, int, int]],
    claimed_mlp: set[tuple[int, int]],
    lifted_unit_dof: dict[str, int],
    unit_to_stream: dict[str, str],
    stream_info: dict[str, dict[str, Any]],
    stream_exprs: list[tuple[str, Any, str, str]],
    combine_rules: list[tuple[Any, str]],
    circuits: list[_CircuitEntry],
    used_names: set[str],
    rho_out_tr: float,
    stream_stats: Any | None = None,
    scan_all_band_units: bool = False,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    use_str_lits: bool = False,
    val_kl_on_off: Callable[..., tuple[float, float]] | None = None,
    layer_act_cpu: Callable[[int, str], np.ndarray] | None = None,
    s_read_batch_tensor: Callable[[int, str, np.ndarray], torch.Tensor] | None = None,
    r_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    materialize_stream: Callable[[str], None] | None = None,
) -> list[_CircuitEntry]:
    """Mechanism 3A: Richer bGDN multi-slot KV, selective latch/hold, reset-count & upstream accum~ lifter."""
    l_lo, l_hi = layer_range
    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    if T < 3:
        return []
    d = lst.d
    V = int(lst.vocab) if lst.vocab is not None else int(W_E_dt.shape[0])
    max_set = min(8, max(4, cfg.max_set_tokens))

    _in_set = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _out_tgt = lambda tids: _out_target_expr(
        tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _act_cpu = layer_act_cpu or (lambda li, ka: base_run.layers[li][ka].detach().float().cpu().numpy())

    def _sr_batch(li: int, W_c: np.ndarray) -> torch.Tensor:
        if s_read_batch_tensor is not None:
            return s_read_batch_tensor(li, "attn", W_c)
        if rs_lenses is not None:
            return rs_lenses.s_read_batch_tensor(li, "attn", W_c, W_E_dt)
        return torch.as_tensor(np.ascontiguousarray(W_c, dtype=np.float32), device=dev, dtype=dt) @ W_E_dt.T

    def _rw_d(li: int, site: str, v_d: np.ndarray) -> np.ndarray:
        if r_write_dvec is not None:
            return r_write_dvec(li, site, v_d)
        if rs_lenses is not None:
            R = rs_lenses.R_attn[li] if site == "attn" else rs_lenses.R_mlp[li]
            return R @ v_d.astype(np.float64)
        return v_d.astype(np.float64)

    def _sharp_d(W_t: torch.Tensor, v_d: np.ndarray) -> tuple[str, list[int], float, float]:
        vt = torch.as_tensor(np.ascontiguousarray(v_d, dtype=np.float32), device=dev, dtype=W_t.dtype)
        u_t = vt.unsqueeze(0) @ W_t.T
        return _select_sharp_targets_batch(
            u_t, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac
        )[0][0]

    def _mat(sn: str) -> None:
        if materialize_stream is not None:
            materialize_stream(sn)

    x_tr_lags = {k: _lag_arr(x_tr, k) for k in range(min(4, T))}
    x_va_lags = {k: _lag_arr(x_va, k) for k in range(min(4, T))}
    isin_lut = _make_isin_lut(max(V, int(W_U_dt.shape[0])), x_tr, x_va)
    added: list[_CircuitEntry] = []

    for l in range(l_lo, l_hi):
        ly = lst.layers[l]
        if ly.mixer != "bgdn" or "ov" not in base_run.layers[l]:
            continue
        H, D = ly.heads, ly.head_dim
        ov_all_l = _act_cpu(l, "ov")
        Tq = int(ov_all_l.shape[1])
        last_only_l = (Tq == 1 and T > 1)
        if Tq != T and not last_only_l:
            continue
        ov_tr_l = ov_all_l[:vs].astype(np.float64)
        ov_va_l = ov_all_l[vs:].astype(np.float64)
        alpha_all_l = _act_cpu(l, "alpha").astype(np.float64) if "alpha" in base_run.layers[l] else None
        beta_all_l = _act_cpu(l, "beta").astype(np.float64) if "beta" in base_run.layers[l] else None

        # Check if any live unclaimed OV channels exist in this layer
        live_heads = [
            h for h in range(H)
            if any((l, h, c) not in claimed_ov and ly.ov[h, c, 2].any() for c in range(D))
        ]
        if not live_heads:
            continue

        # Exact unrolled slot -> OV energy for this bGDN layer (on up to 8 train docs)
        slot_ov_l: np.ndarray | None = None
        if f"L{l} attn" in base_run.resid:
            try:
                r_in_sub = base_run.resid[f"L{l} attn"][: min(vs, 8)].to(dev)
                un_l = lens.unroll_bgdn_layer(ly, r_in_sub)
                slot_ov_l = lens.bgdn_slot_to_ov_energy(un_l).detach().cpu().numpy()  # [H, D, D]
            except Exception:
                slot_ov_l = None

        # Batched S-lens for a_read and b_read across live heads
        a_peaks_h: dict[int, tuple[list[int], list[int]]] = {}
        b_peaks_h: dict[int, tuple[list[int], list[int]]] = {}
        if ly.a_read is not None and ly.b_read is not None:
            sr_a = _sr_batch(l, ly.a_read[live_heads].astype(np.float32))
            ap_list = _extract_slens_peaks_batch(sr_a, max_tokens=max_set)
            del sr_a
            sr_b = _sr_batch(l, ly.b_read[live_heads].astype(np.float32))
            bp_list = _extract_slens_peaks_batch(sr_b, max_tokens=max_set)
            del sr_b
            for idx_h, h in enumerate(live_heads):
                a_peaks_h[h] = ap_list[idx_h]
                b_peaks_h[h] = bp_list[idx_h]

        up_streams: list[tuple[str, dict[str, Any]]] = [
            (sn, si) for sn, si in stream_info.items()
            if int(si.get("layer", -1)) < l and si["act_tr"].shape == x_tr.shape
        ]

        excl_layer: set[str] = {f"L{li} OV {hi}.{ci}" for (li, hi, ci) in claimed_ov if li == l}
        excl_layer |= {f"L{li} MLP {mi}" for (li, mi) in claimed_mlp if li == l}
        excl_ov_only = excl_layer | {f"L{l} MLP {mi}" for mi in range(ly.mlp.shape[0])}
        layer_taken: set[str] = set(excl_layer)
        run_causal = (val_kl_on_off is not None) and (cfg.verify_subcircuit or not scan_all_band_units)
        n_causal_checks = 0
        max_causal_per_layer = 24

        for h in live_heads:
            unclaimed_chs = [
                c for c in range(D)
                if (l, h, c) not in claimed_ov and f"L{l} OV {h}.{c}" not in layer_taken and ly.ov[h, c, 2].any()
            ]
            if not unclaimed_chs:
                continue

            # Dominant conv lags for q, k, v in head h
            def _dom_lag(conv_h: np.ndarray | None) -> int:
                if conv_h is None or conv_h.size == 0:
                    return 0
                e_tap = np.sum(conv_h.astype(np.float64) ** 2, axis=0)
                if float(e_tap.sum()) < 1e-12:
                    return 0
                return min(T - 1, int(len(e_tap) - 1 - int(np.argmax(e_tap))))

            q_lag = _dom_lag(ly.q_conv[h] if ly.q_conv is not None else None)
            k_lag = _dom_lag(ly.k_conv[h] if ly.k_conv is not None else None)
            v_lag = _dom_lag(ly.v_conv[h] if ly.v_conv is not None else None)

            a_mean = float(alpha_all_l[:vs, :, h].mean()) if alpha_all_l is not None else 0.5
            a_med = float(np.median(alpha_all_l[:vs, :, h])) if alpha_all_l is not None else 0.5

            # Gather sharp reset & write predicates from a_read / b_read S-lens + empirical alpha/beta drops!
            reset_cands: list[tuple[Any, np.ndarray, np.ndarray, list[int], list[str], str]] = []
            write_cands: list[tuple[Any, np.ndarray, np.ndarray, list[int], list[str], str]] = []
            seen_rst: set[tuple[int, ...]] = set()
            seen_wr: set[tuple[int, ...]] = set()

            def _add_ctrl_toks(
                dst: list[tuple[Any, np.ndarray, np.ndarray, list[int], list[str], str]],
                seen_s: set[tuple[int, ...]],
                toks: list[int],
            ) -> None:
                if not toks:
                    return
                t_clean = list(dict.fromkeys(int(t) for t in toks))[:max_set]
                tk = tuple(t_clean)
                if tk in seen_s:
                    return
                m_tr = _fast_isin(x_tr, t_clean, isin_lut)
                if int(m_tr.sum()) < 2 or int(m_tr.sum()) >= int(x_tr.size) - 2:
                    return
                seen_s.add(tk)
                m_va = _fast_isin(x_va, t_clean, isin_lut)
                dst.append((_in_set("in", t_clean), m_tr, m_va, t_clean, [], _gloss_tokens(t_clean[:3], decode_token)))

            # From a_read S-lens (positive peak = high softplus(raw_a) -> low alpha = RESET!)
            if h in a_peaks_h:
                a_pos_pk, a_neg_pk = a_peaks_h[h]
                _add_ctrl_toks(reset_cands, seen_rst, a_pos_pk[:4])
                if a_pos_pk:
                    _add_ctrl_toks(reset_cands, seen_rst, [a_pos_pk[0]])
                _add_ctrl_toks(reset_cands, seen_rst, a_neg_pk[:4])
            if h in b_peaks_h:
                b_pos_pk, _ = b_peaks_h[h]
                _add_ctrl_toks(write_cands, seen_wr, b_pos_pk[:4])
                if b_pos_pk:
                    _add_ctrl_toks(write_cands, seen_wr, [b_pos_pk[0]])

            # Empirical low-alpha (reset) & high-beta (write) tokens strictly on x_tr!
            if alpha_all_l is not None:
                a_h_tr = alpha_all_l[:vs, :, h]
                if float(a_h_tr.std()) > 0.05:
                    emp_rst = _top_firing_tokens(-a_h_tr, x_tr, max_tokens=4)
                    _add_ctrl_toks(reset_cands, seen_rst, emp_rst)
                    if emp_rst:
                        _add_ctrl_toks(reset_cands, seen_rst, [emp_rst[0]])
            if beta_all_l is not None:
                b_h_tr = beta_all_l[:vs, :, h]
                if float(b_h_tr.std()) > 0.05:
                    emp_wr = _top_firing_tokens(b_h_tr, x_tr, max_tokens=4)
                    _add_ctrl_toks(write_cands, seen_wr, emp_wr)
                    if emp_wr:
                        _add_ctrl_toks(write_cands, seen_wr, [emp_wr[0]])

            # Upstream boolean `seed_streams` aligned with a_read[h] / b_read[h]
            for sn, si in up_streams[:6]:
                if si["bool_tr"].any() and (~si["bool_tr"]).any():
                    s_ex = sn if si["kind"] == "bool" else [">", sn, 0.5]
                    wd = si.get("write_dir")
                    if wd is not None and ly.a_read is not None:
                        cos_a = abs(float(np.dot(ly.a_read[h], wd) / ((np.linalg.norm(ly.a_read[h]) + 1e-12) * (np.linalg.norm(wd) + 1e-12))))
                        if cos_a >= 0.15:
                            reset_cands.append((s_ex, si["bool_tr"], si["bool_va"], [], [sn], sn))
                    if wd is not None and ly.b_read is not None:
                        cos_b = abs(float(np.dot(ly.b_read[h], wd) / ((np.linalg.norm(ly.b_read[h]) + 1e-12) * (np.linalg.norm(wd) + 1e-12))))
                        if cos_b >= 0.15:
                            write_cands.append((s_ex, si["bool_tr"], si["bool_va"], [], [sn], sn))

            # Combine reset + write triggers for selective latch candidates
            all_ctrl_cands = write_cands + [rc for rc in reset_cands if not any(rc[3] == wc[3] and rc[4] == wc[4] for wc in write_cands)]

            # Batched S-lens for unclaimed OV channels' W_v in head h
            W_v_h = np.stack([ly.ov[h, c, 1] for c in unclaimed_chs], axis=0).astype(np.float32)
            sr_vh = _sr_batch(l, W_v_h)
            v_peaks_h = _extract_slens_peaks_batch(sr_vh, max_tokens=max_set)
            del sr_vh

            # Top coupled OV channels from `slot_to_ov` energy + `B_h` high-RelP `(q_i, k_j)` wires
            coupled_ov_e = slot_ov_l[h].sum(axis=0) if slot_ov_l is not None else np.ones(D, dtype=np.float64)
            B_abs_h = np.abs(ly.B[h].astype(np.float64))
            top_b_flat = np.argsort(-B_abs_h.reshape(-1))[: min(8, D * D)]
            top_qk_wires = [divmod(int(fi), D) for fi in top_b_flat.tolist() if B_abs_h.reshape(-1)[fi] > 1e-4]

            # Build candidate (kind, expr, f_tr, f_va, baseline_r2_tr_fn, slug_tids, deps, gl, val_is_real)
            head_cands: list[dict[str, Any]] = []

            # 1. Resetting counter: `(reset-count reset_pred)`
            for rst_ex, rst_tr, rst_va, rst_tids, rst_deps, rst_gl in reset_cands[:4]:
                rc_tr = _sim_reset_count(rst_tr)
                rc_va = _sim_reset_count(rst_va)
                head_cands.append({
                    "kind": "bgdn-counter",
                    "expr": ["reset-count", rst_ex],
                    "f_tr": rc_tr,
                    "f_va": rc_va,
                    "base_tr": rst_tr.astype(np.float64),
                    "min_gain": 0.08,
                    "tids": rst_tids,
                    "deps": rst_deps,
                    "gl": f"reset-count({rst_gl})",
                    "is_real": True,
                    "target_chs": unclaimed_chs,
                })

            # 2. Upstream-driven decay accumulator: `(accum~ alpha_c seed_stream)`
            if 0.15 <= a_med <= 0.995 and up_streams:
                alpha_c = float(_round_clean(min(0.995, max(0.15, a_med)), tol=0.02))
                for sn, si in up_streams[:6]:
                    s_tr_in = si["act_tr"] if si["kind"] == "real" else si["bool_tr"].astype(np.float64)
                    s_va_in = si["act_va"] if si["kind"] == "real" else si["bool_va"].astype(np.float64)
                    acc_tr = _sim_accum_decay(alpha_c, s_tr_in)
                    acc_va = _sim_accum_decay(alpha_c, s_va_in)
                    head_cands.append({
                        "kind": "topic-state",
                        "expr": ["accum~", alpha_c, sn],
                        "f_tr": acc_tr,
                        "f_va": acc_va,
                        "base_tr": s_tr_in,
                        "min_gain": 0.05,
                        "tids": [],
                        "deps": [sn],
                        "gl": f"accum~({alpha_c}, {sn})",
                        "is_real": True,
                        "target_chs": unclaimed_chs,
                    })

            # 3. Selective latch / hold & 4. Associative KV slot per unclaimed coupled OV channel
            k_arr_tr, k_arr_va = x_tr_lags[k_lag], x_va_lags[k_lag]
            q_arr_tr, q_arr_va = x_tr_lags[q_lag], x_va_lags[q_lag]
            v_arr_tr, v_arr_va = x_tr_lags[v_lag], x_va_lags[v_lag]
            k_ex = ["shift", k_lag, "in"] if k_lag > 0 else "in"
            q_ex = ["shift", q_lag, "in"] if q_lag > 0 else "in"
            v_stream_ex: Any = ["shift", v_lag, "in"] if v_lag > 0 else "in"

            for idx_c, c in enumerate(unclaimed_chs):
                if float(coupled_ov_e[c]) < 1e-6:
                    continue
                val_cands_c: list[tuple[Any, np.ndarray, np.ndarray, list[int], list[str], str, bool]] = []
                # Value candidates from W_v S-lens peaks (at lag v_lag)
                vp_pos, vp_neg = v_peaks_h[idx_c]
                for v_toks in (vp_pos[:4], vp_neg[:4]):
                    if v_toks:
                        vm_tr = _fast_isin(v_arr_tr, v_toks, isin_lut).astype(np.float64)
                        if vm_tr.sum() >= 2 and vm_tr.sum() < vm_tr.size - 2:
                            vm_va = _fast_isin(v_arr_va, v_toks, isin_lut).astype(np.float64)
                            val_cands_c.append((
                                ["if", _in_set(v_stream_ex, v_toks), 1, 0],
                                vm_tr, vm_va, v_toks[:2], [], _gloss_tokens(v_toks[:2], decode_token), False,
                            ))
                # Value candidates from upstream committed `seed_streams` aligned with W_v[h, c]
                wv_c = ly.ov[h, c, 1].astype(np.float64)
                wv_n = float(np.linalg.norm(wv_c)) + 1e-12
                for sn, si in up_streams[:6]:
                    wd = si.get("write_dir")
                    if wd is not None:
                        cos_v = abs(float(np.dot(wv_c, wd) / (wv_n * (float(np.linalg.norm(wd)) + 1e-12))))
                        if cos_v < 0.12:
                            continue
                    sv_tr = si["act_tr"] if si["kind"] == "real" else si["bool_tr"].astype(np.float64)
                    sv_va = si["act_va"] if si["kind"] == "real" else si["bool_va"].astype(np.float64)
                    val_cands_c.append((sn, sv_tr, sv_va, [], [sn], sn, si["kind"] == "real"))

                # 3a. Selective latch: `(latch write_pred val_expr 'none)` / `(latch~ write_pred val_expr)`
                for w_ex, w_tr, w_va, w_tids, w_deps, w_gl in all_ctrl_cands[:3]:
                    for v_ex, vv_tr, vv_va, v_tids, v_deps, v_gl, v_is_real in val_cands_c[:2]:
                        l_tr, _ = _sim_latch_val(w_tr, vv_tr)
                        l_va, _ = _sim_latch_val(w_va, vv_va)
                        use_soft_l = a_med < 0.90
                        ex_l = ["latch~", w_ex, v_ex] if use_soft_l else ["latch", w_ex, v_ex, ["quote", "none"]]
                        head_cands.append({
                            "kind": "bgdn-latch",
                            "expr": ex_l,
                            "f_tr": l_tr,
                            "f_va": l_va,
                            "base_tr": vv_tr,
                            "base2_tr": w_tr.astype(np.float64),
                            "min_gain": 0.06,
                            "tids": w_tids[:2] + v_tids[:2],
                            "deps": list(dict.fromkeys(w_deps + v_deps)),
                            "gl": f"latch({w_gl} -> {v_gl})",
                            "is_real": v_is_real or use_soft_l,
                            "target_chs": [c],
                        })

                # 4a. Associative KV slot: `(kv-get (kv-store key_expr val_expr) query_expr 'none)`
                if top_qk_wires and val_cands_c:
                    for v_ex, vv_tr, vv_va, v_tids, v_deps, v_gl, v_is_real in val_cands_c[:2]:
                        kv_tr, _ = _sim_kv_get(k_arr_tr, vv_tr, q_arr_tr)
                        kv_va, _ = _sim_kv_get(k_arr_va, vv_va, q_arr_va)
                        ex_kv = ["kv-get", ["kv-store", k_ex, v_ex], q_ex, ["quote", "none"]]
                        head_cands.append({
                            "kind": "bgdn-kv",
                            "expr": ex_kv,
                            "f_tr": kv_tr,
                            "f_va": kv_va,
                            "base_tr": vv_tr,
                            "min_gain": 0.06,
                            "tids": v_tids[:2],
                            "deps": v_deps,
                            "gl": f"kv-get(lag{k_lag}->{v_gl})",
                            "is_real": v_is_real,
                            "target_chs": [c],
                        })

            # Screen all candidates in head h against their coupled unclaimed OV channels
            min_r2_tr_bg = 0.72 if (V is not None and V <= 32) else 0.30
            min_r2_va_bg = 0.68 if (V is not None and V <= 32) else 0.25
            winners_h: list[dict[str, Any]] = []
            for hc in head_cands:
                f_tr_e = hc["f_tr"][:, -1:] if last_only_l else hc["f_tr"]
                f_va_e = hc["f_va"][:, -1:] if last_only_l else hc["f_va"]
                b1_tr_e = hc["base_tr"][:, -1:] if last_only_l else hc["base_tr"]
                b2_tr_e = (hc["base2_tr"][:, -1:] if last_only_l else hc["base2_tr"]) if "base2_tr" in hc else None

                best_ch = -1
                best_r2_tr = 0.0
                best_r2_va = 0.0
                for c in hc["target_chs"]:
                    if f"L{l} OV {h}.{c}" in layer_taken:
                        continue
                    a_tr = ov_tr_l[:, :, h * D + c]
                    a_va = ov_va_l[:, :, h * D + c]
                    y_f = a_tr.reshape(-1)
                    y_c = y_f - y_f.mean()
                    y_ss = float(np.dot(y_c, y_c))
                    if y_ss < 1e-10:
                        continue
                    r2_t = _unsigned_r2_1d(f_tr_e, y_c, y_ss)
                    if r2_t < min_r2_tr_bg or r2_t <= best_r2_tr:
                        continue
                    r2_b1 = _unsigned_r2_1d(b1_tr_e, y_c, y_ss)
                    r2_b2 = _unsigned_r2_1d(b2_tr_e, y_c, y_ss) if b2_tr_e is not None else 0.0
                    if r2_t < max(r2_b1, r2_b2) + hc["min_gain"]:
                        continue
                    r2_v = _heldout_r2_1d(f_tr_e, a_tr, f_va_e, a_va)
                    if r2_v >= min_r2_va_bg:
                        best_ch = c
                        best_r2_tr = r2_t
                        best_r2_va = r2_v

                if best_ch >= 0:
                    winners_h.append({
                        **hc,
                        "c": best_ch,
                        "r2_tr": best_r2_tr,
                        "r2_va": best_r2_va,
                        "f_tr_e": f_tr_e,
                        "f_va_e": f_va_e,
                    })

            winners_h.sort(key=lambda z: -z["r2_tr"])
            for w_item in winners_h:
                seed_uid = f"L{l} OV {h}.{w_item['c']}"
                if seed_uid in layer_taken:
                    continue
                rec = recruit_units_for_features(
                    lst, base_run, l,
                    w_item["f_tr_e"][..., None], w_item["f_va_e"][..., None], vs,
                    [seed_uid], excl_ov_only | layer_taken,
                    min_r2_tr=0.30, min_r2_va=0.25, max_units=96, device=dev,
                )
                kept_units = [u_s for u_s in rec if u_s.rstrip("+-") not in layer_taken]
                if not kept_units:
                    continue

                ex_w = w_item["expr"]
                b_dof = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_units)
                e_dof = shrdlu.expr_dof(ex_w)
                if cfg.strict_dof and e_dof >= b_dof:
                    continue

                mask_tr = np.abs(w_item["f_tr_e"]) > 1e-4
                mask_va = np.abs(w_item["f_va_e"]) > 1e-4
                kl_on: float | None = None
                kl_off: float | None = None
                if run_causal and n_causal_checks < max_causal_per_layer:
                    if not (mask_va.any() and (~mask_va).any()):
                        continue
                    ab_grp: dict[str, torch.Tensor] = {}
                    for u_s in kept_units:
                        bu = u_s.rstrip("+-")
                        pts = bu.split()
                        hi, ci = (int(z) for z in pts[2].split(".", 1))
                        tr_u = ov_tr_l[:, :, hi * D + ci]
                        off_v = float(tr_u[~mask_tr].mean()) if (~mask_tr).any() else float(tr_u.mean())
                        ab_grp[bu] = torch.full((1, Tq), off_v, device=dev, dtype=dt)
                    assert val_kl_on_off is not None
                    mask_kl = mask_va if not last_only_l else mask_va[:, 0]
                    kl_on, kl_off = val_kl_on_off(mask_kl, ablate=ab_grp)
                    n_causal_checks += 1
                    if cfg.verify_subcircuit:
                        if kl_on < max(1e-4, 2.0 * kl_off):
                            continue
                    elif kl_on <= max(1e-5, 1.25 * kl_off):
                        continue

                for dep in w_item["deps"]:
                    _mat(dep)

                w_r_sum = np.zeros(d, dtype=np.float64)
                w_dir_sum = np.zeros(d, dtype=np.float64)
                for u_s in kept_units:
                    info_w = _unit_write_vec_by_name(lst, u_s)
                    if info_w is not None:
                        w_dir_sum += info_w[2]
                        w_r_sum += _rw_d(info_w[0], info_w[1], info_w[2])
                pol_r, tgt_r, _, mean_r = _sharp_d(W_U_dt, w_r_sum)
                w_dir_n = float(np.linalg.norm(w_dir_sum))

                pref_map = {"bgdn-counter": "rcnt", "bgdn-latch": "latch", "bgdn-kv": "kv", "topic-state": "acc"}
                cname = _slug_name(pref_map.get(w_item["kind"], "bgdn"), w_item["tids"][:2], decode_token, used_names)
                gl = f"{w_item['gl']} (r2_tr={w_item['r2_tr']:.2f}, r2_va={w_item['r2_va']:.2f})"
                entry = _CircuitEntry(
                    name=cname, kind=w_item["kind"], expr=ex_w,
                    units=kept_units, layers=[l],
                    relp_score=float(scores["ov"][l, h, w_item["c"]]),
                    bank_dof=b_dof, expr_dof=e_dof,
                    ablate_kl=None if kl_on is None else round(kl_on, 5),
                    control_kl=None if kl_off is None else round(kl_off, 5),
                    metrics={
                        "basis": "S->R" if pol_r != "none" else "S->S",
                        "alpha_mean": round(a_mean, 4),
                        "r2_tr": round(float(w_item["r2_tr"]), 4),
                        "r2_va": round(float(w_item["r2_va"]), 4),
                        "recruited": True,
                        "n_units": len(kept_units),
                    },
                    is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=h if len(kept_units) == 1 else None,
                    recruited=True,
                    notes=f"bGDN {w_item['kind']} ({len(kept_units)} units): {gl}",
                )
                circuits.append(entry)
                added.append(entry)
                stream_exprs.append((cname, ex_w, w_item["kind"], gl))
                stream_info[cname] = {
                    "kind": "real" if w_item["is_real"] else "bool",
                    "act_tr": w_item["f_tr"],
                    "act_va": w_item["f_va"],
                    "bool_tr": np.abs(w_item["f_tr"]) > 1e-4,
                    "bool_va": np.abs(w_item["f_va"]) > 1e-4,
                    "gloss": gl,
                    "layer": l,
                    "sublayer": "attn",
                    "write_dir": (w_dir_sum / w_dir_n).astype(np.float32) if w_dir_n > 1e-8 else None,
                }
                for u_s in kept_units:
                    bu = u_s.rstrip("+-")
                    layer_taken.add(bu)
                    lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                    unit_to_stream[bu] = cname
                    pts = bu.split()
                    if pts[1] == "OV":
                        hi, ci = (int(z) for z in pts[2].split(".", 1))
                        claimed_ov.add((l, hi, ci))
                if pol_r in ("boost", "suppress") and tgt_r and not w_item["is_real"]:
                    w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                    if float(w_eff) > 0.05:
                        combine_rules.append(([pol_r, cname, _out_tgt(tgt_r), w_eff], _gloss_tokens(tgt_r[:4], decode_token)))

    return added


def _lift_btga_routing_circuits(
    lst: asm.Listing,
    base_run: interp.Run,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    *,
    dev: torch.device,
    dt: torch.dtype,
    cfg: DecompileConfig,
    scores: dict[str, np.ndarray],
    W_E_dt: torch.Tensor,
    W_U_dt: torch.Tensor,
    rs_lenses: lens.RSLenses | None,
    btga_credits: dict[int, tuple[np.ndarray, np.ndarray]],
    layer_range: tuple[int, int],
    claimed_ov: set[tuple[int, int, int]],
    claimed_mlp: set[tuple[int, int]],
    lifted_unit_dof: dict[str, int],
    unit_to_stream: dict[str, str],
    stream_info: dict[str, dict[str, Any]],
    stream_exprs: list[tuple[str, Any, str, str]],
    combine_rules: list[tuple[Any, str]],
    circuits: list[_CircuitEntry],
    used_names: set[str],
    rho_out_tr: float,
    scan_all_band_units: bool = False,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    use_str_lits: bool = False,
    val_kl_on_off: Callable[..., tuple[float, float]] | None = None,
    layer_act_cpu: Callable[[int, str], np.ndarray] | None = None,
    s_read_batch_tensor: Callable[[int, str, np.ndarray], torch.Tensor] | None = None,
    r_write_dvec: Callable[[int, str, np.ndarray], np.ndarray] | None = None,
    materialize_stream: Callable[[str], None] | None = None,
) -> list[_CircuitEntry]:
    """Mechanism 3B: bTGA `last-where` boundary fetch, category/rep `select~` induction & `exists?`/`frac` pooling."""
    l_lo, l_hi = layer_range
    vs, T = int(x_tr.shape[0]), int(x_tr.shape[1])
    if T < 3:
        return []
    d = lst.d
    V = int(lst.vocab) if lst.vocab is not None else int(W_E_dt.shape[0])
    max_set = min(8, max(4, cfg.max_set_tokens))

    _in_set = lambda s_ex, tids: _in_set_expr(
        s_ex, tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _out_tgt = lambda tids: _out_target_expr(
        tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token
    )
    _act_cpu = layer_act_cpu or (lambda li, ka: base_run.layers[li][ka].detach().float().cpu().numpy())

    def _sr_batch(li: int, W_c: np.ndarray) -> torch.Tensor:
        if s_read_batch_tensor is not None:
            return s_read_batch_tensor(li, "attn", W_c)
        if rs_lenses is not None:
            return rs_lenses.s_read_batch_tensor(li, "attn", W_c, W_E_dt)
        return torch.as_tensor(np.ascontiguousarray(W_c, dtype=np.float32), device=dev, dtype=dt) @ W_E_dt.T

    def _rw_d(li: int, site: str, v_d: np.ndarray) -> np.ndarray:
        if r_write_dvec is not None:
            return r_write_dvec(li, site, v_d)
        if rs_lenses is not None:
            R = rs_lenses.R_attn[li] if site == "attn" else rs_lenses.R_mlp[li]
            return R @ v_d.astype(np.float64)
        return v_d.astype(np.float64)

    def _sharp_d(W_t: torch.Tensor, v_d: np.ndarray) -> tuple[str, list[int], float, float]:
        vt = torch.as_tensor(np.ascontiguousarray(v_d, dtype=np.float32), device=dev, dtype=W_t.dtype)
        u_t = vt.unsqueeze(0) @ W_t.T
        return _select_sharp_targets_batch(
            u_t, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac
        )[0][0]

    def _mat(sn: str) -> None:
        if materialize_stream is not None:
            materialize_stream(sn)

    def _wrap_last_where(pred_k: Any, val_v: Any) -> Any:
        lw_ex = ["last-where", pred_k, val_v, 0]
        if lst.pos_embed:
            return lw_ex
        return ["let", [["pos", ["step-index"]]], lw_ex]

    isin_lut = _make_isin_lut(max(V, int(W_U_dt.shape[0])), x_tr, x_va)
    added: list[_CircuitEntry] = []

    for l in range(l_lo, l_hi):
        ly = lst.layers[l]
        if ly.mixer != "btga" or "ov" not in base_run.layers[l]:
            continue
        H, D = ly.heads, ly.head_dim
        ov_all_l = _act_cpu(l, "ov")
        Tq = int(ov_all_l.shape[1])
        last_only_l = (Tq == 1 and T > 1)
        if Tq != T and not last_only_l:
            continue
        ov_tr_l = ov_all_l[:vs].astype(np.float64)
        ov_va_l = ov_all_l[vs:].astype(np.float64)

        live_heads = [
            h for h in range(H)
            if any((l, h, c) not in claimed_ov and ly.ov[h, c, 2].any() for c in range(D))
        ]
        if not live_heads:
            continue

        up_streams: list[tuple[str, dict[str, Any]]] = [
            (sn, si) for sn, si in stream_info.items()
            if int(si.get("layer", -1)) < l and si["act_tr"].shape == x_tr.shape
        ]

        excl_layer: set[str] = {f"L{li} OV {hi}.{ci}" for (li, hi, ci) in claimed_ov if li == l}
        excl_layer |= {f"L{li} MLP {mi}" for (li, mi) in claimed_mlp if li == l}
        excl_ov_only = excl_layer | {f"L{l} MLP {mi}" for mi in range(ly.mlp.shape[0])}
        layer_taken: set[str] = set(excl_layer)
        run_causal = (val_kl_on_off is not None) and (cfg.verify_subcircuit or not scan_all_band_units)
        n_causal_checks = 0
        max_causal_per_layer = 24

        for h in live_heads:
            unclaimed_chs = [
                c for c in range(D)
                if (l, h, c) not in claimed_ov and f"L{l} OV {h}.{c}" not in layer_taken and ly.ov[h, c, 2].any()
            ]
            if not unclaimed_chs:
                continue

            # Identify top high-RelP K neurons & (q_i, k_j) pairs in head h
            if l in btga_credits:
                pmag_h = btga_credits[l][0][h]  # [D, D]
                k_scores = pmag_h.sum(axis=0)
                q_scores = pmag_h.sum(axis=1)
            else:
                k_scores = scores["k"][l, h, :D]
                q_scores = scores["q"][l, h, :D]
            top_ks = [int(kj) for kj in np.argsort(-k_scores)[: min(6, D)] if float(np.linalg.norm(ly.k[h, kj])) > 1e-6]
            top_qs = [int(qi) for qi in np.argsort(-q_scores)[: min(6, D)] if float(np.linalg.norm(ly.q[h, qi])) > 1e-6]

            # Gather key predicates `pred_k` from top K neurons' S-lens peaks, W_v S-lens peaks, & upstream streams
            k_preds: list[tuple[Any, np.ndarray, np.ndarray, list[int], list[str], str]] = []
            seen_kp: set[tuple[Any, ...]] = set()

            def _add_k_toks(toks: list[int]) -> None:
                if not toks:
                    return
                t_c = list(dict.fromkeys(int(t) for t in toks))[:max_set]
                tk = ("tok", tuple(t_c))
                if tk in seen_kp:
                    return
                m_tr = _fast_isin(x_tr, t_c, isin_lut)
                if int(m_tr.sum()) < 2 or int(m_tr.sum()) >= int(x_tr.size) - 2:
                    return
                seen_kp.add(tk)
                m_va = _fast_isin(x_va, t_c, isin_lut)
                k_preds.append((_in_set("in", t_c), m_tr, m_va, t_c, [], _gloss_tokens(t_c[:3], decode_token)))

            if top_ks:
                W_k_top = np.stack([ly.k[h, kj] for kj in top_ks], axis=0).astype(np.float32)
                sr_k = _sr_batch(l, W_k_top)
                k_pks = _extract_slens_peaks_batch(sr_k, max_tokens=max_set)
                del sr_k
                for kp_pos, _ in k_pks:
                    _add_k_toks(kp_pos[:4])
                    if kp_pos:
                        _add_k_toks([kp_pos[0]])

            W_v_h = np.stack([ly.ov[h, c, 1] for c in unclaimed_chs], axis=0).astype(np.float32)
            sr_v = _sr_batch(l, W_v_h)
            v_pks = _extract_slens_peaks_batch(sr_v, max_tokens=max_set)
            del sr_v
            for vp_pos, vp_neg in v_pks:
                _add_k_toks(vp_pos[:4])
                _add_k_toks(vp_neg[:4])
                if vp_pos:
                    _add_k_toks([vp_pos[0]])

            # Also add upstream boolean `seed_streams` as `pred_k` candidates
            for sn, si in up_streams[:6]:
                if si["bool_tr"].any() and (~si["bool_tr"]).any():
                    s_ex = sn if si["kind"] == "bool" else [">", sn, 0.5]
                    k_preds.append((s_ex, si["bool_tr"], si["bool_va"], [], [sn], sn))

            head_cands: list[dict[str, Any]] = []

            # 1. Causal presence / count pooling: `(exists? pred_k)` and `(frac pred_k)`
            for p_ex, pm_tr, pm_va, p_tids, p_deps, p_gl in k_preds[:8]:
                if lst.causal:
                    ex_tr = (np.cumsum(pm_tr.astype(np.int32), axis=1) > 0).astype(np.float64)
                    ex_va = (np.cumsum(pm_va.astype(np.int32), axis=1) > 0).astype(np.float64)
                    denom = np.arange(1, T + 1, dtype=np.float64)[None, :]
                    fr_tr = np.cumsum(pm_tr.astype(np.float64), axis=1) / denom
                    fr_va = np.cumsum(pm_va.astype(np.float64), axis=1) / denom
                else:
                    ex_tr = np.broadcast_to(pm_tr.any(axis=1, keepdims=True), pm_tr.shape).astype(np.float64)
                    ex_va = np.broadcast_to(pm_va.any(axis=1, keepdims=True), pm_va.shape).astype(np.float64)
                    fr_tr = np.broadcast_to(pm_tr.mean(axis=1, keepdims=True), pm_tr.shape).astype(np.float64)
                    fr_va = np.broadcast_to(pm_va.mean(axis=1, keepdims=True), pm_va.shape).astype(np.float64)
                head_cands.append({
                    "sub_kind": "exists",
                    "expr": ["exists?", p_ex],
                    "f_tr": ex_tr,
                    "f_va": ex_va,
                    "base_tr": pm_tr.astype(np.float64),
                    "min_gain": 0.08,
                    "tids": p_tids[:2],
                    "deps": p_deps,
                    "gl": f"exists?({p_gl})",
                    "is_real": False,
                    "target_chs": unclaimed_chs,
                })
                head_cands.append({
                    "sub_kind": "frac",
                    "expr": ["frac", p_ex],
                    "f_tr": fr_tr,
                    "f_va": fr_va,
                    "base_tr": pm_tr.astype(np.float64),
                    "min_gain": 0.08,
                    "tids": p_tids[:2],
                    "deps": p_deps,
                    "gl": f"frac({p_gl})",
                    "is_real": True,
                    "target_chs": unclaimed_chs,
                })

            # 2. Last-occurrence boundary fetch (`last-where`) & 3. Category/rep induction (`select~`)
            for idx_c, c in enumerate(unclaimed_chs):
                val_cands_c: list[tuple[Any, np.ndarray, np.ndarray, list[int], list[str], str, bool]] = []
                vp_pos, vp_neg = v_pks[idx_c]
                for vt in (vp_pos[:4], vp_neg[:4]):
                    if vt:
                        vm_tr = _fast_isin(x_tr, vt, isin_lut).astype(np.float64)
                        if 2 <= int(vm_tr.sum()) < int(x_tr.size) - 2:
                            vm_va = _fast_isin(x_va, vt, isin_lut).astype(np.float64)
                            val_cands_c.append((
                                ["if", _in_set("in", vt), 1, 0],
                                vm_tr, vm_va, vt[:2], [], _gloss_tokens(vt[:2], decode_token), False,
                            ))
                wv_c = ly.ov[h, c, 1].astype(np.float64)
                wv_n = float(np.linalg.norm(wv_c)) + 1e-12
                for sn, si in up_streams[:6]:
                    wd = si.get("write_dir")
                    if wd is not None:
                        cos_v = abs(float(np.dot(wv_c, wd) / (wv_n * (float(np.linalg.norm(wd)) + 1e-12))))
                        if cos_v < 0.12:
                            continue
                    sv_tr = si["act_tr"] if si["kind"] == "real" else si["bool_tr"].astype(np.float64)
                    sv_va = si["act_va"] if si["kind"] == "real" else si["bool_va"].astype(np.float64)
                    val_cands_c.append((sn, sv_tr, sv_va, [], [sn], sn, si["kind"] == "real"))

                # 2a. `last-where` boundary fetch
                for p_ex, pm_tr, pm_va, p_tids, p_deps, p_gl in k_preds[:4]:
                    for v_ex, vv_tr, vv_va, v_tids, v_deps, v_gl, v_is_real in val_cands_c[:2]:
                        lw_tr, _ = _sim_last_where(pm_tr, vv_tr, causal=lst.causal)
                        lw_va, _ = _sim_last_where(pm_va, vv_va, causal=lst.causal)
                        head_cands.append({
                            "sub_kind": "last-where",
                            "expr": _wrap_last_where(p_ex, v_ex),
                            "f_tr": lw_tr,
                            "f_va": lw_va,
                            "base_tr": vv_tr,
                            "base2_tr": pm_tr.astype(np.float64),
                            "min_gain": 0.06,
                            "tids": p_tids[:1] + v_tids[:1],
                            "deps": list(dict.fromkeys(p_deps + v_deps)),
                            "gl": f"last-where({p_gl} -> {v_gl})",
                            "is_real": v_is_real,
                            "target_chs": [c],
                        })

                # 3a. Category / representation induction: `(fetch (select~ (= (key feat_k) feat_q)) val_v)`
                if up_streams and val_cands_c and top_qs and top_ks:
                    # Pair discrete/boolean upstream streams aligned with Q/K
                    q_up = [
                        (sn, si) for sn, si in up_streams[:4]
                        if si["kind"] in ("bool", "enum")
                    ]
                    for sn_q, si_q in q_up[:3]:
                        fq_tr = si_q["act_tr"] if si_q["kind"] == "enum" else si_q["bool_tr"].astype(np.float64)
                        fq_va = si_q["act_va"] if si_q["kind"] == "enum" else si_q["bool_va"].astype(np.float64)
                        for v_ex, vv_tr, vv_va, v_tids, v_deps, v_gl, _ in val_cands_c[:2]:
                            ind_tr = _sim_select_soft_eq(fq_tr, fq_tr, vv_tr, causal=lst.causal)
                            ind_va = _sim_select_soft_eq(fq_va, fq_va, vv_va, causal=lst.causal)
                            ex_ci = ["fetch", ["select~", ["=", ["key", sn_q], sn_q]], v_ex]
                            head_cands.append({
                                "sub_kind": "rep-ind",
                                "expr": ex_ci,
                                "f_tr": ind_tr,
                                "f_va": ind_va,
                                "base_tr": vv_tr,
                                "min_gain": 0.06,
                                "tids": v_tids[:2],
                                "deps": list(dict.fromkeys([sn_q, *v_deps])),
                                "gl": f"rep-ind({sn_q} -> {v_gl})",
                                "is_real": True,
                                "target_chs": [c],
                            })

            # Screen all routing candidates against unclaimed OV channels in head h
            min_r2_tr_bt = 0.72 if (V is not None and V <= 32) else 0.30
            min_r2_va_bt = 0.68 if (V is not None and V <= 32) else 0.25
            winners_h: list[dict[str, Any]] = []
            for hc in head_cands:
                f_tr_e = hc["f_tr"][:, -1:] if last_only_l else hc["f_tr"]
                f_va_e = hc["f_va"][:, -1:] if last_only_l else hc["f_va"]
                b1_tr_e = hc["base_tr"][:, -1:] if last_only_l else hc["base_tr"]
                b2_tr_e = (hc["base2_tr"][:, -1:] if last_only_l else hc["base2_tr"]) if "base2_tr" in hc else None

                best_ch = -1
                best_r2_tr = 0.0
                best_r2_va = 0.0
                for c in hc["target_chs"]:
                    if f"L{l} OV {h}.{c}" in layer_taken:
                        continue
                    a_tr = ov_tr_l[:, :, h * D + c]
                    a_va = ov_va_l[:, :, h * D + c]
                    y_f = a_tr.reshape(-1)
                    y_c = y_f - y_f.mean()
                    y_ss = float(np.dot(y_c, y_c))
                    if y_ss < 1e-10:
                        continue
                    r2_t = _unsigned_r2_1d(f_tr_e, y_c, y_ss)
                    if r2_t < min_r2_tr_bt or r2_t <= best_r2_tr:
                        continue
                    r2_b1 = _unsigned_r2_1d(b1_tr_e, y_c, y_ss)
                    r2_b2 = _unsigned_r2_1d(b2_tr_e, y_c, y_ss) if b2_tr_e is not None else 0.0
                    if r2_t < max(r2_b1, r2_b2) + hc["min_gain"]:
                        continue
                    r2_v = _heldout_r2_1d(f_tr_e, a_tr, f_va_e, a_va)
                    if r2_v >= min_r2_va_bt:
                        best_ch = c
                        best_r2_tr = r2_t
                        best_r2_va = r2_v

                if best_ch >= 0:
                    winners_h.append({
                        **hc,
                        "c": best_ch,
                        "r2_tr": best_r2_tr,
                        "r2_va": best_r2_va,
                        "f_tr_e": f_tr_e,
                        "f_va_e": f_va_e,
                    })

            winners_h.sort(key=lambda z: -z["r2_tr"])
            for w_item in winners_h:
                seed_uid = f"L{l} OV {h}.{w_item['c']}"
                if seed_uid in layer_taken:
                    continue
                rec = recruit_units_for_features(
                    lst, base_run, l,
                    w_item["f_tr_e"][..., None], w_item["f_va_e"][..., None], vs,
                    [seed_uid], excl_ov_only | layer_taken,
                    min_r2_tr=0.30, min_r2_va=0.25, max_units=96, device=dev,
                )
                kept_units = [u_s for u_s in rec if u_s.rstrip("+-") not in layer_taken]
                if not kept_units:
                    continue

                ex_w = w_item["expr"]
                b_dof = sum(_unit_dof_by_name(lst, u_s) for u_s in kept_units)
                e_dof = shrdlu.expr_dof(ex_w)
                if cfg.strict_dof and e_dof >= b_dof:
                    continue

                mask_tr = np.abs(w_item["f_tr_e"]) > 1e-4
                mask_va = np.abs(w_item["f_va_e"]) > 1e-4
                kl_on: float | None = None
                kl_off: float | None = None
                if run_causal and n_causal_checks < max_causal_per_layer:
                    if not (mask_va.any() and (~mask_va).any()):
                        continue
                    ab_grp: dict[str, torch.Tensor] = {}
                    for u_s in kept_units:
                        bu = u_s.rstrip("+-")
                        pts = bu.split()
                        hi, ci = (int(z) for z in pts[2].split(".", 1))
                        tr_u = ov_tr_l[:, :, hi * D + ci]
                        off_v = float(tr_u[~mask_tr].mean()) if (~mask_tr).any() else float(tr_u.mean())
                        ab_grp[bu] = torch.full((1, Tq), off_v, device=dev, dtype=dt)
                    assert val_kl_on_off is not None
                    mask_kl = mask_va if not last_only_l else mask_va[:, 0]
                    kl_on, kl_off = val_kl_on_off(mask_kl, ablate=ab_grp)
                    n_causal_checks += 1
                    if cfg.verify_subcircuit:
                        if kl_on < max(1e-4, 2.0 * kl_off):
                            continue
                    elif kl_on <= max(1e-5, 1.25 * kl_off):
                        continue

                for dep in w_item["deps"]:
                    _mat(dep)

                w_r_sum = np.zeros(d, dtype=np.float64)
                w_dir_sum = np.zeros(d, dtype=np.float64)
                for u_s in kept_units:
                    info_w = _unit_write_vec_by_name(lst, u_s)
                    if info_w is not None:
                        w_dir_sum += info_w[2]
                        w_r_sum += _rw_d(info_w[0], info_w[1], info_w[2])
                pol_r, tgt_r, _, mean_r = _sharp_d(W_U_dt, w_r_sum)
                w_dir_n = float(np.linalg.norm(w_dir_sum))

                cname = _slug_name(w_item["sub_kind"], w_item["tids"][:2], decode_token, used_names)
                gl = f"{w_item['gl']} (r2_tr={w_item['r2_tr']:.2f}, r2_va={w_item['r2_va']:.2f})"
                entry = _CircuitEntry(
                    name=cname, kind="btga-route", expr=ex_w,
                    units=kept_units, layers=[l],
                    relp_score=float(scores["ov"][l, h, w_item["c"]]),
                    bank_dof=b_dof, expr_dof=e_dof,
                    ablate_kl=None if kl_on is None else round(kl_on, 5),
                    control_kl=None if kl_off is None else round(kl_off, 5),
                    metrics={
                        "basis": "S->R" if pol_r != "none" else "S->S",
                        "sub_kind": w_item["sub_kind"],
                        "r2_tr": round(float(w_item["r2_tr"]), 4),
                        "r2_va": round(float(w_item["r2_va"]), 4),
                        "recruited": True,
                        "n_units": len(kept_units),
                    },
                    is_hole=False, gloss=gl, layer=l, sublayer="btga", head=h if len(kept_units) == 1 else None,
                    recruited=True,
                    notes=f"bTGA {w_item['sub_kind']} routing ({len(kept_units)} units): {gl}",
                )
                circuits.append(entry)
                added.append(entry)
                stream_exprs.append((cname, ex_w, "btga-route", gl))
                stream_info[cname] = {
                    "kind": "real" if w_item["is_real"] else "bool",
                    "act_tr": w_item["f_tr"],
                    "act_va": w_item["f_va"],
                    "bool_tr": np.abs(w_item["f_tr"]) > 1e-4,
                    "bool_va": np.abs(w_item["f_va"]) > 1e-4,
                    "gloss": gl,
                    "layer": l,
                    "sublayer": "attn",
                    "write_dir": (w_dir_sum / w_dir_n).astype(np.float32) if w_dir_n > 1e-8 else None,
                }
                for u_s in kept_units:
                    bu = u_s.rstrip("+-")
                    layer_taken.add(bu)
                    lifted_unit_dof[bu] = _unit_dof_by_name(lst, bu)
                    unit_to_stream[bu] = cname
                    pts = bu.split()
                    if pts[1] == "OV":
                        hi, ci = (int(z) for z in pts[2].split(".", 1))
                        claimed_ov.add((l, hi, ci))
                if pol_r in ("boost", "suppress") and tgt_r and not w_item["is_real"]:
                    w_eff = _round_clean(abs(mean_r / max(rho_out_tr, 1e-6)))
                    if float(w_eff) > 0.05:
                        combine_rules.append(([pol_r, cname, _out_tgt(tgt_r), w_eff], _gloss_tokens(tgt_r[:4], decode_token)))

    return added


# --- Core Unit-Circuit Decompiler ----------------------------------------------------------------


def _lift_dual_lens_pass(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    dev: torch.device,
    dt: torch.dtype,
    cfg: DecompileConfig,
    scores: dict[str, np.ndarray],
    ug_edges: list[dict[str, Any]],
    rs_lenses: lens.RSLenses | None,
    relp_s: float,
    lens_s: float,
    pos_mask: torch.Tensor | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    layer_range: tuple[int, int] | None = None,
    t_start: float = 0.0,
    simp_stats: dict[str, Any] | None = None,
    seed_streams: dict[str, LedgerStream] | None = None,
    inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
    prepared: interp.PreparedListing | None = None,
    base_run: interp.Run | None = None,
    base_logits_tr: torch.Tensor | None = None,
    base_logits_val: torch.Tensor | None = None,
    shared_io: dict[str, Any] | None = None,
    stream_stats: Any | None = None,
    scan_all_band_units: bool = False,
) -> DecompileResult:
    """Fused RelP-driven Dual S/R-Lens & Representation unit-circuit lifter (Unified Stage 2B)."""
    tok_id, decode_token, encode_token = _resolve_tokenizer_io(tokenizer, decode_token, encode_token)
    use_str_lits = bool(tok_id and decode_token is not None)
    _in_set = lambda s_ex, tids: _in_set_expr(s_ex, tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token)
    _out_tgt = lambda tids: _out_target_expr(tids, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token)
    _tlit = lambda tid: _tok_lit(tid, use_str=use_str_lits, decode_token=decode_token, encode_token=encode_token)
    top_k_qk_heads = cfg.top_k_qk_heads
    top_k_btga_heads = cfg.top_k_btga_heads
    top_k_mlp_units = cfg.top_k_mlp_units

    rng = np.random.default_rng(cfg.seed)
    x_dev = x.to(dev)
    B, T = x_dev.shape
    vs = B // 2
    x_tr_dev = x_dev[:vs]
    x_val = x_dev[vs:]
    pm_tr = None if pos_mask is None else pos_mask[:vs].to(dev)
    pm_val = None if pos_mask is None else pos_mask[vs:].to(dev)
    x_np = x.detach().cpu().numpy()
    x_tr, x_va = x_np[:vs], x_np[vs:]
    L, d, V, C = lst.n_layers, lst.d, lst.vocab, lst.out
    assert V is not None
    isin_lut = _make_isin_lut(max(V, C), x_tr, x_va)

    # Index real incoming AND outgoing signed RelP edges from `unit_graph.trace_listing`!
    in_edges_by_target: dict[str, list[dict[str, Any]]] = {}
    out_edges_by_source: dict[str, list[dict[str, Any]]] = {}
    for e in ug_edges:
        in_edges_by_target.setdefault(str(e["target"]), []).append(e)
        out_edges_by_source.setdefault(str(e["source"]), []).append(e)

    prep = prepared if prepared is not None else interp.prepare_listing(lst, dev, dt, logits_only=False)
    cs_eval = max(1, int(cfg.chunk_size))

    def _slice_override(ov_d: dict | None, s: int, e: int, n_tot: int) -> dict | None:
        if not ov_d:
            return ov_d
        out_d = {}
        for k, v in ov_d.items():
            if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == n_tot:
                out_d[k] = v[s:e].to(device=dev, dtype=dt if v.is_floating_point() else v.dtype)
            elif isinstance(v, torch.Tensor):
                out_d[k] = v.to(device=dev, dtype=dt if v.is_floating_point() else v.dtype)
            else:
                out_d[k] = v
        return out_d

    inj_tr = _slice_override(inject_resid, 0, vs, B) if inject_resid else None
    inj_va = _slice_override(inject_resid, vs, B, B) if inject_resid else None

    # Reuse caller-supplied `base_run` when available; otherwise run once with `defer_units=False`!
    if base_run is not None:
        if base_logits_tr is None:
            assert base_run.logits is not None
            base_logits_tr = base_run.logits[:vs]
        if base_logits_val is None:
            assert base_run.logits is not None
            base_logits_val = base_run.logits[vs:]
    elif B <= cs_eval:
        base_run = interp.interpret(
            lst, x_dev, dtype=dt, device=dev, prepared=prep, defer_units=False,
            inject_resid=_slice_override(inject_resid, 0, B, B) if inject_resid else None,
        )
        base_logits_tr = base_run.logits[:vs]
        base_logits_val = base_run.logits[vs:]
    else:
        sub_runs: list[tuple[int, int, interp.Run]] = [
            (
                s,
                min(B, s + cs_eval),
                interp.interpret(
                    lst, x_dev[s : min(B, s + cs_eval)], dtype=dt, device=dev, prepared=prep, defer_units=False,
                    inject_resid=_slice_override(inject_resid, s, min(B, s + cs_eval), B) if inject_resid else None,
                ),
            )
            for s in range(0, B, cs_eval)
        ]
        # Keep `base_logits_val` in `dt` on `dev` (budgeted strictly by val size `(B-vs)*T*C`,
        # so B=128..256 stays on GPU and never hits a CPU KL cliff!). Heavy layer activation caches
        # live on CPU so peak VRAM stays O(chunk_size).
        elem_bytes = sub_runs[0][2].logits.element_size()
        n_c_lg = int(sub_runs[0][2].logits.shape[-1])
        val_lg_bytes = (B - vs) * T * n_c_lg * elem_bytes
        tr_lg_bytes = vs * T * n_c_lg * elem_bytes
        lg_val_dev = dev if (dev.type != "cpu" and val_lg_bytes <= 2_500_000_000) else torch.device("cpu")
        lg_tr_dev = dev if (dev.type != "cpu" and tr_lg_bytes <= 1_500_000_000) else torch.device("cpu")
        tr_parts: list[torch.Tensor] = []
        va_parts: list[torch.Tensor] = []
        for s, e, r_sub in sub_runs:
            lg_s = r_sub.logits.detach()
            if s < vs:
                hi_t = min(e, vs) - s
                tr_parts.append(lg_s[:hi_t].to(lg_tr_dev))
            if e > vs:
                lo_v = max(s, vs) - s
                va_parts.append(lg_s[lo_v:].to(lg_val_dev))
        base_logits_tr = torch.cat(tr_parts, dim=0)
        base_logits_val = torch.cat(va_parts, dim=0)
        keep_on_dev = (dev.type == "cuda") and (B * T <= 8192)
        br_dev = dev if dev.type == "cuda" else torch.device("cpu")
        if keep_on_dev:
            res_all = {k: torch.cat([r.resid[k].detach() for _, _, r in sub_runs], dim=0) for k in sub_runs[0][2].resid}
            ly_all = [
                {
                    k: (
                        torch.cat([r.layers[li][k].detach() for _, _, r in sub_runs], dim=0)
                        if isinstance(v, torch.Tensor)
                        else v
                    )
                    for k, v in sub_runs[0][2].layers[li].items()
                }
                for li in range(L)
            ]
        else:
            res_all = {k: torch.cat([r.resid[k].detach().cpu() for _, _, r in sub_runs], dim=0) for k in sub_runs[0][2].resid}
            ly_all = [
                {
                    k: (
                        torch.cat([r.layers[li][k].detach().cpu() for _, _, r in sub_runs], dim=0)
                        if isinstance(v, torch.Tensor)
                        else v
                    )
                    for k, v in sub_runs[0][2].layers[li].items()
                }
                for li in range(L)
            ]
        base_run = interp.Run(logits=base_logits_val, resid=res_all, layers=ly_all, writes={}, units={})
        if lst.routing_block_size > 0:
            if getattr(sub_runs[0][2], "br_banks", None) is not None:
                base_run.br_banks = _concat_br_objs([r.br_banks for _, _, r in sub_runs], target_dev=br_dev)
            if getattr(sub_runs[0][2], "br_state", None) is not None:
                base_run.br_state = _concat_br_objs([r.br_state for _, _, r in sub_runs], target_dev=br_dev)

    _use_hidden_kl = C >= 4096
    base_lse_val: torch.Tensor | None = None
    if not _use_hidden_kl:
        # Precompute `base_lse_val` chunk-by-chunk ONCE on `base_logits_val.device` (32 KB!) to eliminate
        # redundant `F.log_softmax(base_logits_val)` reductions across all subsequent KL calls!
        _lse_dt = torch.float64 if (base_logits_val.device.type == "cpu" and C < 4096) else torch.float32
        _bl_flat = base_logits_val.reshape(-1, C)
        _lse_flat = torch.empty((_bl_flat.shape[0], 1), dtype=_lse_dt, device=base_logits_val.device)
        for _s in range(0, int(_bl_flat.shape[0]), 256):
            _e = min(int(_bl_flat.shape[0]), _s + 256)
            _lse_flat[_s:_e] = torch.logsumexp(_bl_flat[_s:_e].to(_lse_dt), dim=-1, keepdim=True)
        base_lse_val = _lse_flat.reshape(*base_logits_val.shape[:-1], 1)

    _site_ord = interp._site_order(L, lst.mlp_dim)
    _site_names = list(_site_ord)
    _use_br = lst.routing_block_size > 0

    def _earliest_start_site(
        ablate: dict | None,
        patch_route: dict | None,
        patch_B: dict | None,
    ) -> str | None:
        min_idx: int | None = None
        if ablate:
            for k_ab in ablate:
                idx_s = _site_ord.get(interp._site(str(k_ab)))
                if idx_s is not None and (min_idx is None or idx_s < min_idx):
                    min_idx = idx_s
        if patch_route:
            for k_pr in patch_route:
                idx_s = _site_ord.get(f"L{int(k_pr[0])} attn")
                if idx_s is not None and (min_idx is None or idx_s < min_idx):
                    min_idx = idx_s
        if patch_B:
            for k_pb in patch_B:
                idx_s = _site_ord.get(f"L{int(k_pb[0])} attn")
                if idx_s is not None and (min_idx is None or idx_s < min_idx):
                    min_idx = idx_s
        if min_idx is not None and min_idx > 0:
            s_nm = _site_names[min_idx]
            if _use_br:
                br_st = getattr(base_run, "br_state", None)
                if getattr(base_run, "br_banks", None) is not None and br_st is not None and s_nm in br_st:
                    return s_nm
            elif s_nm in base_run.resid:
                return s_nm
        return None

    def _run_split_logits(
        x_sp: torch.Tensor,
        b_offset: int,
        target_dev: torch.device,
        inj_sp: dict | None,
        *,
        ablate: dict | None = None,
        patch_route: dict | None = None,
        patch_B: dict | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor:
        """Chunked GPU logits (or post-norm hidden states) with rank-`k` single-site delta skip & exact BR resume."""
        n_sp = int(x_sp.shape[0])
        spec_d = _try_single_site_delta_spec(lst, ablate, None, patch_route, patch_B)
        st_site = None if spec_d is not None else _earliest_start_site(ablate, patch_route, patch_B)
        st_idx = _site_ord[st_site] if st_site is not None else 0
        r_src = (base_run.resid[st_site] if (st_site is not None and not _use_br) else None)
        out_dev = dev if return_hidden else target_dev

        def _exec_chunk(s: int, e: int) -> torch.Tensor:
            ab_c = _slice_override(ablate, s, e, n_sp)
            inj_c = _slice_override(inj_sp, s, e, n_sp) if inj_sp else None
            if spec_d is not None:
                l_d, sub_d, _ = spec_d
                # Rebuild col_vals with chunk-sliced ablation tensors
                spec_c = _try_single_site_delta_spec(lst, ab_c)
                if spec_c is not None:
                    lg_fast = _run_single_site_delta_chunk(
                        lst, prep, x_sp[s:e], base_run, b_offset + s, b_offset + e, spec_c,
                        extra_inj_chunk=None, base_inject_chunk=inj_c, dev=dev, dt=dt,
                        return_hidden=return_hidden,
                    )
                    if lg_fast is not None:
                        return lg_fast
            pr_c = _slice_override(patch_route, s, e, n_sp)
            if st_site is not None:
                down_inj = _filter_downstream_inject(lst, inj_c, st_idx)
                if _use_br:
                    base_c = _slice_br_run(base_run, b_offset + s, b_offset + e, dev, dt, (st_site,))
                    return interp.interpret(
                        lst, x_sp[s:e],
                        ablate=ab_c, patch_route=pr_c, patch_B=patch_B,
                        inject_resid=down_inj, base=base_c, start_site=st_site,
                        logits_only=True, return_hidden=return_hidden, prepared=prep,
                    ).logits
                assert r_src is not None
                return interp.interpret(
                    lst, x_sp[s:e],
                    ablate=ab_c, patch_route=pr_c, patch_B=patch_B,
                    inject_resid=down_inj, start_site=st_site,
                    r_init=r_src[b_offset + s : b_offset + e],
                    logits_only=True, return_hidden=return_hidden, prepared=prep,
                ).logits
            return interp.interpret(
                lst, x_sp[s:e],
                ablate=ab_c, patch_route=pr_c, patch_B=patch_B,
                inject_resid=inj_c, logits_only=True, return_hidden=return_hidden, prepared=prep,
            ).logits

        if n_sp <= cs_eval and out_dev == dev:
            return _exec_chunk(0, n_sp)
        chunks = []
        for s in range(0, n_sp, cs_eval):
            e = min(n_sp, s + cs_eval)
            c_out = _exec_chunk(s, e).detach()
            chunks.append(c_out if c_out.device == out_dev else c_out.to(out_dev))
        return torch.cat(chunks, dim=0)

    def _tr_logits(
        *,
        ablate: dict | None = None,
        patch_route: dict | None = None,
        patch_B: dict | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor:
        """Chunked GPU train logits (or post-norm hidden states), resuming at earliest intervened site."""
        return _run_split_logits(
            x_tr_dev, 0, base_logits_tr.device, inj_tr,
            ablate=ablate, patch_route=patch_route, patch_B=patch_B,
            return_hidden=return_hidden,
        )

    def _val_logits(
        *,
        ablate: dict | None = None,
        patch_route: dict | None = None,
        patch_B: dict | None = None,
        return_hidden: bool = False,
    ) -> torch.Tensor:
        """Chunked GPU validation logits (or post-norm hidden states), resuming at earliest intervened site."""
        return _run_split_logits(
            x_val, vs, base_logits_val.device, inj_va,
            ablate=ablate, patch_route=patch_route, patch_B=patch_B,
            return_hidden=return_hidden,
        )

    # Precompute (or reuse via `shared_io`) W_U Gram `[d, d]` and persistent device-resident W_U/W_E!
    _io_key = (int(prep.reads.data_ptr()), int(prep.embed.data_ptr()), str(dev), str(dt))
    if shared_io is not None and shared_io.get("_key") == _io_key:
        W_U_dt = shared_io["W_U_dt"]
        W_E_dt = shared_io["W_E_dt"]
        W_U_dev = shared_io["W_U_dev"]
        W_E_dev = shared_io["W_E_dev"]
        G_U = shared_io["G_U"]
        W_U_np = shared_io["W_U_np"]
        wu_rms_col = shared_io["wu_rms_col"]
    else:
        W_U_dt = prep.reads                   # [V, d] in `dt`
        W_E_dt = prep.embed                   # [V, d] in `dt`
        W_U_dev = prep.reads.float()          # [V, d]
        W_E_dev = prep.embed.float()          # [V, d]
        G_U = (W_U_dev.T @ W_U_dev).detach().cpu().numpy().astype(np.float64)
        W_U_np = lst.reads.astype(np.float32)
        wu_rms_col = math.sqrt(max(0.0, float(np.trace(G_U)) / max(1, d)))
        if shared_io is not None:
            shared_io.clear()
            shared_io.update({
                "_key": _io_key,
                "W_U_dt": W_U_dt, "W_E_dt": W_E_dt,
                "W_U_dev": W_U_dev, "W_E_dev": W_E_dev,
                "G_U": G_U, "W_U_np": W_U_np, "wu_rms_col": wu_rms_col,
            })
    r_out_all = base_run.resid["output"].detach().float().cpu().numpy().astype(np.float64)
    rho_out_tr = float(np.median(np.sqrt(np.mean(r_out_all[:vs] ** 2, axis=-1) + EPS)))

    base_ent_val: torch.Tensor | None = None
    base_expw_val: torch.Tensor | None = None
    if _use_hidden_kl:
        base_ent_val, base_expw_val = _precompute_hidden_kl_ref(base_logits_val, W_U_dev)

    def _val_kl_stats(
        *,
        ablate: dict | None = None,
        patch_route: dict | None = None,
        patch_B: dict | None = None,
        mask: torch.Tensor | None = None,
        need_tail: bool = False,
    ) -> tuple[float, float]:
        if _use_hidden_kl:
            assert base_ent_val is not None and base_expw_val is not None
            hid_v = _val_logits(ablate=ablate, patch_route=patch_route, patch_B=patch_B, return_hidden=True)
            return _kl_stats_hidden(
                base_ent_val, base_expw_val, hid_v, W_U_dt,
                need_tail=need_tail, pos_mask=mask,
            )
        lg_v = _val_logits(ablate=ablate, patch_route=patch_route, patch_B=patch_B)
        return _kl_stats(
            base_logits_val, lg_v, mask, need_tail=need_tail, base_lse=base_lse_val,
        )

    def _val_kl_on_off(
        mask_np: np.ndarray,
        *,
        ablate: dict | None = None,
        patch_route: dict | None = None,
        patch_B: dict | None = None,
    ) -> tuple[float, float]:
        if _use_hidden_kl:
            assert base_ent_val is not None and base_expw_val is not None
            hid_v = _val_logits(ablate=ablate, patch_route=patch_route, patch_B=patch_B, return_hidden=True)
            return _kl_on_off_masked_hidden(base_ent_val, base_expw_val, hid_v, W_U_dt, mask_np)
        lg_v = _val_logits(ablate=ablate, patch_route=patch_route, patch_B=patch_B)
        return _kl_on_off_masked(base_logits_val, lg_v, mask_np, base_lse=base_lse_val)

    # Lazy per-layer float32 CPU activation cache (1 bulk copy per layer instead of 1 GPU sync per unit!)
    _layer_cpu_cache: dict[tuple[int, str], np.ndarray] = {}

    def _layer_act_cpu(l_i: int, key_a: str) -> np.ndarray:
        k_c = (l_i, key_a)
        arr = _layer_cpu_cache.get(k_c)
        if arr is None:
            arr = base_run.layers[l_i][key_a].detach().float().cpu().numpy()
            _layer_cpu_cache[k_c] = arr
        return arr

    def _bank_readout_w(l: int) -> float:
        if lst.routing_block_size <= 0 or rs_lenses is None or rs_lenses.mean_readout_rw is None:
            return 1.0
        bi = 1 + (l // lst.routing_block_size)
        return float(rs_lenses.mean_readout_rw[bi]) if bi < len(rs_lenses.mean_readout_rw) else 1.0

    def _s_read_proj(l: int, site: str, cov_d: np.ndarray) -> np.ndarray:
        """Project read covector `cov_d` `[d]` to input token space `(tok V)` via S-lens."""
        if rs_lenses is not None:
            return rs_lenses.s_read(l, site, cov_d, W_E_dev)
        c_t = torch.as_tensor(cov_d.astype(np.float32), device=dev)
        return (W_E_dev @ c_t).detach().cpu().numpy()

    def _s_read_batch_proj(l: int, site: str, W_cov: np.ndarray) -> np.ndarray:
        if rs_lenses is not None:
            return rs_lenses.s_read_batch(l, site, W_cov, W_E_dev)
        vt = torch.as_tensor(np.ascontiguousarray(W_cov, dtype=np.float32), device=dev)
        return (vt @ W_E_dev.T).detach().cpu().numpy()

    def _s_write_proj(l: int, site: str, vec_d: np.ndarray) -> np.ndarray:
        """Project write vector `vec_d` `[d]` to input token space `(tok V)` via `polar(S_l)` + S-lens."""
        if rs_lenses is not None:
            return rs_lenses.s_write(l, site, vec_d, W_E_dev)
        v_t = torch.as_tensor(vec_d.astype(np.float32), device=dev)
        return (W_E_dev @ v_t).detach().cpu().numpy()

    def _s_write_batch_proj(l: int, site: str, W_vec: np.ndarray) -> np.ndarray:
        if rs_lenses is not None:
            return rs_lenses.s_write_batch(l, site, W_vec, W_E_dev)
        vt = torch.as_tensor(np.ascontiguousarray(W_vec, dtype=np.float32), device=dev)
        return (vt @ W_E_dev.T).detach().cpu().numpy()

    def _s_write_dvec(l: int, site: str, vec_d: np.ndarray) -> np.ndarray:
        """Return `d`-dim S-space write vector before `W_E` projection (for linear sum in `R^d`)."""
        v64 = vec_d.astype(np.float64)
        if rs_lenses is None:
            return v64
        S = rs_lenses.S_attn[l] if site == "attn" else rs_lenses.S_mlp[l]
        key = (l, site)
        P = rs_lenses._polar_cache.get(key)
        if P is None:
            P = lens.polar_matrix(S)
            rs_lenses._polar_cache[key] = P
        return S.T @ (P @ v64)

    def _r_write_dvec(l: int, site: str, vec_d: np.ndarray) -> np.ndarray:
        """Return `d`-dim R-space write vector before `W_U` projection (for linear sum in `R^d`)."""
        v64 = vec_d.astype(np.float64)
        if rs_lenses is None:
            return v64 * _bank_readout_w(l)
        R = rs_lenses.R_attn[l] if site == "attn" else rs_lenses.R_mlp[l]
        return R @ v64

    def _proj_d_to_E(v_d: np.ndarray) -> np.ndarray:
        vt = torch.as_tensor(v_d.astype(np.float32), device=dev)
        return (W_E_dev @ vt).detach().cpu().numpy().astype(np.float64)

    def _proj_d_to_U(v_d: np.ndarray) -> np.ndarray:
        vt = torch.as_tensor(v_d.astype(np.float32), device=dev)
        return (W_U_dev @ vt).detach().cpu().numpy().astype(np.float64)

    def _s_read_batch_tensor(l: int, site: str, W_cov: np.ndarray) -> torch.Tensor:
        if rs_lenses is not None:
            return rs_lenses.s_read_batch_tensor(l, site, W_cov, W_E_dt)
        vt = torch.as_tensor(np.ascontiguousarray(W_cov, dtype=np.float32), device=dev, dtype=dt)
        return vt @ W_E_dt.T

    def _s_write_batch_tensor(l: int, site: str, W_vec: np.ndarray) -> torch.Tensor:
        if rs_lenses is not None:
            return rs_lenses.s_write_batch_tensor(l, site, W_vec, W_E_dt)
        vt = torch.as_tensor(np.ascontiguousarray(W_vec, dtype=np.float32), device=dev, dtype=dt)
        return vt @ W_E_dt.T

    def _r_write_batch_tensor(l: int, site: str, W_vec: np.ndarray) -> torch.Tensor:
        if rs_lenses is not None:
            return rs_lenses.r_write_batch_tensor(l, site, W_vec, W_U_dt)
        vt = torch.as_tensor(np.ascontiguousarray(W_vec * _bank_readout_w(l), dtype=np.float32), device=dev, dtype=dt)
        return vt @ W_U_dt.T

    def _sharp_from_dvec(
        W_t: torch.Tensor, v_d: np.ndarray, *, max_targets: int = 6, min_energy_frac: float | None = None
    ) -> tuple[str, list[int], float, float]:
        vt = torch.as_tensor(np.ascontiguousarray(v_d, dtype=np.float32), device=dev, dtype=W_t.dtype)
        u_t = (vt.unsqueeze(0) @ W_t.T)
        ef = cfg.min_wu_energy_frac if min_energy_frac is None else min_energy_frac
        return _select_sharp_targets_batch(u_t, d_model=d, max_targets=max_targets, min_energy_frac=ef)[0][0]

    def _r_read_proj(l: int, site: str, cov_d: np.ndarray) -> np.ndarray:
        """Project read covector `cov_d` `[d]` to draft output space `(out C)` via `Σ_l` + R-lens."""
        if rs_lenses is not None:
            return rs_lenses.r_read(l, site, cov_d, W_U_dev)
        c_t = torch.as_tensor(cov_d.astype(np.float32), device=dev)
        return (W_U_dev @ (c_t * _bank_readout_w(l))).detach().cpu().numpy()

    def _r_write_proj(l: int, site: str, vec_d: np.ndarray) -> np.ndarray:
        """Project residual write `vec_d` `[d]` to output logit space `(out C)` via R-lens."""
        if rs_lenses is not None:
            return rs_lenses.r_write(l, site, vec_d, W_U_dev)
        v_t = torch.as_tensor(vec_d.astype(np.float32), device=dev)
        return (W_U_dev @ (v_t * _bank_readout_w(l))).detach().cpu().numpy()

    def _r_write_batch_proj(l: int, site: str, W_vec: np.ndarray) -> np.ndarray:
        if rs_lenses is not None:
            return rs_lenses.r_write_batch(l, site, W_vec, W_U_dev)
        vt = torch.as_tensor(np.ascontiguousarray(W_vec * _bank_readout_w(l), dtype=np.float32), device=dev)
        return (vt @ W_U_dev.T).detach().cpu().numpy()

    def _s_lens_top_from_vec(sc: np.ndarray, k: int = 8) -> list[int]:
        kk = min(k, len(sc))
        idx = np.argpartition(-sc, kk - 1)[:kk]
        idx = idx[np.argsort(-sc[idx])]
        return [int(i) for i in idx.tolist()]

    def _s_lens_top(l: int, site: str, cov_d: np.ndarray, k: int = 8) -> list[int]:
        """Top-k input token IDs driving covector `cov_d` `[d]` via S-lens."""
        return _s_lens_top_from_vec(_s_read_proj(l, site, cov_d), k=k)

    def _mlp_read_dir(l: int, m: int, sgn: int) -> np.ndarray:
        """Covariance-normalized SwiGLU pole read covector `ĝ + sgn * û` in `R^d`."""
        ly_m = lst.layers[l]
        g = ly_m.mlp[m, 0].astype(np.float64)
        up = ly_m.mlp[m, 1].astype(np.float64)
        cov = None if (rs_lenses is None or rs_lenses.cov_mlp is None) else rs_lenses.cov_mlp[l]
        if cov is not None:
            ng = math.sqrt(max(0.0, float(g @ (cov @ g)))) + 1e-12
            nu = math.sqrt(max(0.0, float(up @ (cov @ up)))) + 1e-12
        else:
            ng = float(np.linalg.norm(g)) + 1e-12
            nu = float(np.linalg.norm(up)) + 1e-12
        return (g / ng) + (1.0 if sgn > 0 else -1.0) * (up / nu)

    draft_top1_cache: dict[tuple[int, str], np.ndarray] = {}

    def _layer_draft_top1(l: int, site: str, chunk: int = 1024) -> np.ndarray:
        """Batched R-lens draft top-1 output prediction `[B, T]` in `dt` with 1 `.cpu().numpy()` sync."""
        key = (l, site)
        if key in draft_top1_cache:
            return draft_top1_cache[key]
        r_site = base_run.resid[f"L{l} {site}"].detach().to(device=dev, dtype=dt)  # [B, T, d]
        if rs_lenses is not None:
            R_m = torch.as_tensor(
                np.ascontiguousarray(rs_lenses.R_attn[l] if site == "attn" else rs_lenses.R_mlp[l]),
                device=dev,
                dtype=dt,
            )
            r_eff = r_site @ R_m.T
        else:
            r_eff = r_site * _bank_readout_w(l)
        r_flat = r_eff.reshape(-1, d)
        n_tok = int(r_flat.shape[0])
        out_ids_t = torch.empty(n_tok, dtype=torch.int64, device=dev)
        for s in range(0, n_tok, chunk):
            e = min(n_tok, s + chunk)
            out_ids_t[s:e] = (r_flat[s:e] @ W_U_dt.T).argmax(dim=-1)
        res = out_ids_t.cpu().numpy().reshape(B, T)
        draft_top1_cache[key] = res
        return res

    def _classify_basis(reads_r: bool, pol_s: str, pol_r: str) -> str:
        r_src = "R" if reads_r else "S"
        has_s = pol_s != "none"
        has_r = pol_r != "none"
        if has_s and has_r:
            return f"{r_src}->S+R"
        if has_r:
            return f"{r_src}->R"
        if has_s:
            return f"{r_src}->S"
        return f"{r_src}->latent"

    # --- Rank INDIVIDUAL units (OV poles, MLP poles, bTGA Q/K/B pairs, bGDN QK heads) ---
    l_lo, l_hi = (0, L) if layer_range is None else (max(0, int(layer_range[0])), min(L, int(layer_range[1])))
    scan_all_eff = bool(scan_all_band_units) or (layer_range is not None and (l_hi - l_lo) <= 2)
    _in_layer_range = lambda l_i: l_lo <= l_i < l_hi
    ov_rank: list[tuple[float, int, int, int, str]] = []  # (relp, l, h, c, mixer)
    for l in range(l_lo, l_hi):
        ly = lst.layers[l]
        for h in range(ly.heads):
            for c in range(ly.head_dim):
                sc = float(scores["ov"][l, h, c])
                if sc > 0:
                    ov_rank.append((sc, l, h, c, ly.mixer))
    ov_rank.sort(key=lambda z: -z[0])
    max_ov_sc = ov_rank[0][0] if ov_rank else 1.0
    sel_ov_units = (
        ov_rank
        if scan_all_eff
        else [z for z in ov_rank[: cfg.top_k_ov_units] if z[0] >= cfg.min_relp_frac * max_ov_sc]
    )

    mlp_rank: list[tuple[float, int, int]] = []  # (relp, l, m)
    if lst.mlp_dim > 0 and l_lo < l_hi:
        ms = scores["mlp"][l_lo:l_hi]
        max_m_sc = float(ms.max()) if ms.size else 1.0
        n_pick = ms.size if scan_all_eff else min(top_k_mlp_units, ms.size)
        flat_idx = np.argsort(-ms.reshape(-1))[:n_pick]
        for fi in flat_idx.tolist():
            li_rel, mi = divmod(fi, lst.mlp_dim)
            li = l_lo + li_rel
            sc = float(ms[li_rel, mi])
            if sc > 0 and (scan_all_eff or sc >= cfg.min_relp_frac * max(max_m_sc, 1e-12)):
                mlp_rank.append((sc, li, mi))

    # Measure unit-level subcircuit faithfulness on `[vs:]` (mean-ablating non-selected OV + MLP units!)
    total_ov_cnt = sum(ly.heads * ly.head_dim for ly in lst.layers)
    total_mlp_cnt = L * lst.mlp_dim
    subcircuit_metrics: dict[str, Any] = {
        "n_total_ov_units": total_ov_cnt,
        "n_selected_ov_units": len(sel_ov_units),
        "n_total_mlp_units": total_mlp_cnt,
        "n_selected_mlp_units": len(mlp_rank),
        "relp_time_s": round(relp_s, 3),
        "rs_lens_time_s": round(lens_s, 3),
    }
    if cfg.verify_subcircuit and sel_ov_units:
        # Mean-ablate non-selected OV units on held-out [vs:] to measure unit-level OV faithfulness
        sel_ov_set = {(l, h, c) for _, l, h, c, _ in sel_ov_units}
        ab_ov_only: dict[str, torch.Tensor] = {}
        for l, ly in enumerate(lst.layers):
            ov_tr = base_run.layers[l]["ov"][:vs]
            ov_mu = ov_tr.mean(dim=0, keepdim=True)
            for h in range(ly.heads):
                for c in range(ly.head_dim):
                    if (l, h, c) not in sel_ov_set:
                        ab_ov_only[f"L{l} OV {h}.{c}"] = ov_mu[:, :, h * ly.head_dim + c]
        ov_kl, ov_tail_kl = _val_kl_stats(ablate=ab_ov_only, mask=pm_val, need_tail=True)
        subcircuit_metrics["kept_ov_units_kl"] = round(ov_kl, 5)
        subcircuit_metrics["kept_ov_units_tail_kl"] = round(ov_tail_kl, 5)

    used_names: set[str] = {"in", "out", "pos", "x", "n", "lg", "draft", "uniform"}
    circuits: list[_CircuitEntry] = []
    claimed_ov: set[tuple[int, int, int]] = set()
    claimed_mlp: set[tuple[int, int]] = set()
    lifted_unit_dof: dict[str, int] = {}
    stream_exprs: list[tuple[str, Any, str, str]] = []  # (name, expr, kind, gloss)
    combine_rules: list[tuple[Any, str]] = []           # Stage 1 input-driven rules
    refine_rules: list[tuple[Any, str]] = []            # Stage 2 R->R output-space draft refinement rules
    lazy_streams: dict[str, tuple[Any, str, str]] = {}  # materialized into stream_exprs iff composed downstream

    def _materialize_stream(s_nm: str) -> None:
        if s_nm in lazy_streams:
            ex_l, kd_l, gl_l = lazy_streams.pop(s_nm)
            stream_exprs.append((s_nm, ex_l, kd_l, gl_l))
        elif s_nm in stream_info and stream_info[s_nm].get("external") and not any(x[0] == s_nm for x in stream_exprs):
            st_ext = seed_streams.get(s_nm) if seed_streams else None
            if st_ext is not None:
                stream_exprs.insert(0, (s_nm, st_ext.expr, "external-rep", st_ext.notes))

    # Map lifted upstream unit names (`"L{l} OV {h}.{c}"`, `"L{l} MLP {m}"`) -> stream names for real RelP edge composition!
    unit_to_stream: dict[str, str] = {}
    stream_info: dict[str, dict[str, Any]] = {}
    bos_ratios: dict[str, float] = {}

    def _record_bos_ratio(cname: str, act_tr: np.ndarray) -> None:
        if act_tr.ndim == 2 and act_tr.shape[1] >= 2:
            m_bos = float(np.mean(np.abs(act_tr[:, 0])))
            m_rest = float(np.mean(np.abs(act_tr[:, 1:]))) + 1e-6
            bos_ratios[cname] = m_bos / m_rest

    # Ingest any verified algebraic Ledger streams OR committed external `peel` circuits!
    if seed_streams:
        for nm_s, st_s in seed_streams.items():
            if st_s.is_hole or st_s.sym.ndim != 2 or st_s.sym.shape[1] != T:
                continue
            used_names.add(nm_s)
            sym_tr_s = st_s.sym[:vs].astype(np.float64)
            sym_va_s = st_s.sym[vs:].astype(np.float64)
            stream_info[nm_s] = {
                "kind": st_s.kind,
                "act_tr": sym_tr_s,
                "act_va": sym_va_s,
                "bool_tr": sym_tr_s > 0.5,
                "bool_va": sym_va_s > 0.5,
                "gloss": st_s.notes,
                "layer": st_s.layer,
                "sublayer": st_s.sublayer,
                "write_dir": st_s.write_dir,
                "external": st_s.external,
            }
            _record_bos_ratio(nm_s, sym_tr_s)
            if not st_s.external:
                stream_exprs.append((nm_s, st_s.expr, "ledger-stream", st_s.notes))
                circuits.append(_CircuitEntry(
                    name=nm_s, kind="ledger-stream", expr=st_s.expr, units=list(st_s.units),
                    layers=[st_s.layer] if st_s.layer >= 0 else [],
                    relp_score=1.0, bank_dof=st_s.bank_dof, expr_dof=st_s.expr_dof,
                    causal_kl=round(st_s.causal_kl, 5), control_kl=round(st_s.control_kl, 5),
                    metrics={"basis": "Ledger", "subspace_r2": round(st_s.subspace_r2, 4)},
                    is_hole=False, gloss=st_s.notes, layer=st_s.layer, sublayer=st_s.sublayer,
                    notes=f"[Ledger->DualLens] {st_s.notes}",
                ))
            for uid in st_s.units:
                base_u = str(uid).rstrip("+-")
                unit_to_stream[base_u] = nm_s
                parts_u = base_u.split()
                if len(parts_u) == 3 and parts_u[0].startswith("L"):
                    li_u = int(parts_u[0][1:])
                    if parts_u[1] == "OV" and "." in parts_u[2]:
                        hh_u, cc_u = (int(z) for z in parts_u[2].split(".", 1))
                        claimed_ov.add((li_u, hh_u, cc_u))
                        if not st_s.external:
                            lifted_unit_dof[base_u] = _ov_unit_dof(lst.layers[li_u], hh_u, cc_u)
                    elif parts_u[1] == "MLP":
                        mm_u = int(parts_u[2])
                        claimed_mlp.add((li_u, mm_u))
                        if not st_s.external:
                            lifted_unit_dof[base_u] = _mlp_unit_dof(lst.layers[li_u], mm_u)

    # Precompute tokenizer-derived ordered / periodic value families once for Detector A!
    ordered_families = _prepare_ordered_families(
        _build_ordered_token_families(V, decode_token, encode_token), x_tr, x_va
    )
    _fam_tids_t: list[torch.Tensor] = [
        torch.as_tensor(fam["tok_ids"], dtype=torch.long, device=dev)
        for fam in ordered_families
    ]

    def _extract_fam_slice_from_sr(sr_t: torch.Tensor) -> tuple[np.ndarray, list[np.ndarray]]:
        srf = sr_t.float()
        stds = srf.std(dim=-1, correction=0).cpu().numpy()
        f_mats = [srf.index_select(1, tids_t).cpu().numpy() for tids_t in _fam_tids_t]
        return stds, f_mats

    def _find_bridge_aligned_rep(
        layer_idx: int,
        sublayer_cur: str,
        w_read: np.ndarray,
        a_tr: np.ndarray,
        a_va: np.ndarray,
        *,
        min_cos: float = 0.12,
        min_corr: float = 0.45,
    ) -> tuple[str, float] | None:
        """Match a unit's read vector against upstream committed bridge directions (`write_dir`)."""
        wn = float(np.linalg.norm(w_read))
        if wn < 1e-8 or not stream_info:
            return None
        a_f = a_tr.reshape(-1)
        an = float(np.linalg.norm(a_f)) + 1e-12
        best_m: tuple[str, float] | None = None
        best_sc = 0.0
        for sn, si in stream_info.items():
            wd_s = si.get("write_dir")
            if wd_s is None:
                continue
            sl_s = int(si.get("layer", -1))
            ssub_s = str(si.get("sublayer", ""))
            is_upstream = (sl_s < layer_idx) or (sl_s == layer_idx and ssub_s == "attn" and sublayer_cur == "mlp")
            if not is_upstream:
                continue
            wd_n = float(np.linalg.norm(wd_s))
            if wd_n < 1e-8:
                continue
            cos_w = abs(float(np.dot(w_read, wd_s) / (wn * wd_n)))
            if cos_w < min_cos:
                continue
            sf = si["act_tr"].reshape(-1)
            corr_s = float(np.dot(a_f, sf) / (an * (float(np.linalg.norm(sf)) + 1e-12)))
            if corr_s < min_corr:
                continue
            mv = si["bool_va"]
            if mv.any() and (~mv).any() and float(a_va[mv].mean()) > 2.0 * (float(np.mean(np.abs(a_va[~mv]))) + 1e-4):
                sc_b = cos_w * corr_s
                if sc_b > best_sc:
                    best_sc = sc_b
                    best_m = (sn, cos_w)
        return best_m

    # =============================================================================================
    # FAMILY 1 & 2: Individual bGDN OV-Channel Circuits (Sub-Head Split + Cross-Head Unification!)
    #   - Stateless lag-k conv shifts & conjunctive bigrams `(and (in? (shift k tok) V) (in? tok G))`
    #   - Monosemantic decaying topic/context/syntactic state channels `(accum~ dec (if trig? 1 0))`
    # =============================================================================================
    bgdn_state_candidates: list[dict[str, Any]] = []
    # Also scan top kurtosis bGDN OV channels across layers (monosemantic topic/syntax units often sit
    # in mid layers with very high kurtosis!)
    bgdn_ov_pool: dict[tuple[int, int, int], float] = {
        (l, h, c): sc for sc, l, h, c, mx in sel_ov_units if mx == "bgdn"
    }
    for l, ly in enumerate(lst.layers):
        if ly.mixer != "bgdn" or not _in_layer_range(l):
            continue
        ov_tr_np = _layer_act_cpu(l, "ov")[:vs].reshape(-1, ly.heads * ly.head_dim)
        kurt = _excess_kurtosis(ov_tr_np)
        rms = np.sqrt(np.mean(ov_tr_np ** 2, axis=0))
        k_score = rms * np.clip(kurt, 0.0, 250.0)
        for u in np.argsort(-k_score)[: max(2, min(6, ly.heads * ly.head_dim))].tolist():
            h, c = divmod(int(u), ly.head_dim)
            if (l, h, c) not in bgdn_ov_pool and rms[u] > 0.05 and kurt[u] >= 12.0:
                bgdn_ov_pool[(l, h, c)] = float(scores["ov"][l, h, c])

    # Batch S-read / S-write / R-write lens projections strictly ON-DEVICE across `bgdn_ov_pool`!
    bgdn_ov_s_top: dict[tuple[int, int, int], tuple[list[int], list[int]]] = {}
    bgdn_ov_s_spec: dict[tuple[int, int, int], tuple[list[int], list[int]]] = {}
    bgdn_ov_s_vm: dict[tuple[int, int, int], tuple[float, list[np.ndarray]]] = {}
    bgdn_ov_s_sharp: dict[tuple[int, int, int], tuple[tuple[str, list[int], float, float], tuple[str, list[int], float, float]]] = {}
    bgdn_ov_r_sharp: dict[tuple[int, int, int], tuple[tuple[str, list[int], float, float], tuple[str, list[int], float, float]]] = {}
    bgdn_by_layer: dict[int, list[tuple[int, int]]] = {}
    for (l_i, h_i, c_i) in bgdn_ov_pool:
        bgdn_by_layer.setdefault(l_i, []).append((h_i, c_i))
    _ov_spec_max_toks = min(12, cfg.max_set_tokens + 4)
    _ov_top_k = min(6, V)
    for l_i, hcs in bgdn_by_layer.items():
        ly_i = lst.layers[l_i]
        W_v_l = np.stack([
            ly_i.ov[h_i, c_i, 1] * (float(ly_i.v_conv[h_i, c_i].sum()) if abs(float(ly_i.v_conv[h_i, c_i].sum())) > 1e-4 else 1.0)
            for h_i, c_i in hcs
        ], axis=0)
        W_o_l = np.stack([ly_i.ov[h_i, c_i, 2] for h_i, c_i in hcs], axis=0)
        sr_t = _s_read_batch_tensor(l_i, "attn", W_v_l)
        top_pos_np = torch.topk(sr_t, _ov_top_k, dim=-1, largest=True, sorted=True).indices.cpu().numpy()
        top_neg_np = torch.topk(sr_t, _ov_top_k, dim=-1, largest=False, sorted=True).indices.cpu().numpy()
        spec_list = _spectral_s_read_tokens_batch(sr_t, max_tokens=_ov_spec_max_toks) if V >= 64 else [([], []) for _ in hcs]
        fam_stds, fam_mats = _extract_fam_slice_from_sr(sr_t) if ordered_families else (None, None)
        del sr_t
        sw_t = _s_write_batch_tensor(l_i, "attn", W_o_l)
        sw_sharp_l = _select_sharp_targets_batch(sw_t, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
        del sw_t
        rw_t = _r_write_batch_tensor(l_i, "attn", W_o_l)
        rw_sharp_l = _select_sharp_targets_batch(rw_t, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
        del rw_t
        for idx_k, (h_i, c_i) in enumerate(hcs):
            key_u = (l_i, h_i, c_i)
            bgdn_ov_s_top[key_u] = (
                [int(z) for z in top_pos_np[idx_k].tolist()],
                [int(z) for z in top_neg_np[idx_k].tolist()],
            )
            bgdn_ov_s_spec[key_u] = spec_list[idx_k]
            if fam_stds is not None and fam_mats is not None:
                bgdn_ov_s_vm[key_u] = (float(fam_stds[idx_k]), [fm[idx_k] for fm in fam_mats])
            bgdn_ov_s_sharp[key_u] = sw_sharp_l[idx_k]
            bgdn_ov_r_sharp[key_u] = rw_sharp_l[idx_k]

    for (l, h, c), sc_u in sorted(bgdn_ov_pool.items(), key=lambda kv: -kv[1]):
        ly = lst.layers[l]
        u = h * ly.head_dim + c
        act_all = _layer_act_cpu(l, "ov")[:, :, u].astype(np.float64)
        act_tr, act_va = act_all[:vs], act_all[vs:]
        # Bipolar pole-splitting: test BOTH + and - poles whenever secondary pole is substantial!
        p_max, n_max = float(act_tr.max()), float(abs(act_tr.min()))
        pole_signs = [1] if p_max >= n_max else [-1]
        if min(p_max, n_max) >= max(1.0, 0.35 * max(p_max, n_max)):
            pole_signs.append(-pole_signs[0])
        alpha_h = _layer_act_cpu(l, "alpha")[:, :, h].astype(np.float64)
        a_med = float(np.median(alpha_h[:vs]))
        v_lag, v_lf = _conv_lag_unit(ly.v_conv[h, c])
        v_conv_sum = float(ly.v_conv[h, c].sum())
        v_conv_sc = v_conv_sum if abs(v_conv_sum) > 1e-4 else 1.0

        # --- Detector B: Bipolar Two-Class State Machines on high-alpha bGDN OV Channels ---
        # Surfaces signed `(+1 on open, -1 on close)` depth counters AND `(set/reset)` latches!
        if a_med >= 0.80 and min(p_max, n_max) >= max(0.5, 0.30 * max(p_max, n_max)) and T >= 4:
            act_tr_prev = np.zeros_like(act_tr)
            act_tr_prev[:, 1:] = act_tr[:, :-1]
            innov_tr = act_tr - a_med * act_tr_prev
            pos_toks = _top_firing_tokens(innov_tr, x_tr, max_tokens=6)
            neg_toks = _top_firing_tokens(-innov_tr, x_tr, max_tokens=6)
            neg_toks = [t for t in neg_toks if t not in set(pos_toks)]
            if pos_toks and neg_toks:
                pos_tr = _fast_isin(x_tr, pos_toks, isin_lut)
                neg_tr = _fast_isin(x_tr, neg_toks, isin_lut)
                pos_va = _fast_isin(x_va, pos_toks, isin_lut)
                neg_va = _fast_isin(x_va, neg_toks, isin_lut)
                if pos_tr.any() and neg_tr.any() and pos_va.any() and neg_va.any():
                    a_eff = 1.0 if a_med >= 0.96 else float(_round_clean(a_med, tol=0.02))
                    # Simulate B1 (signed inc/dec counter) and B2 (set/reset latch)
                    def _sim_counter(p_m: np.ndarray, n_m: np.ndarray, dec_v: float) -> np.ndarray:
                        out_s = np.zeros_like(p_m, dtype=np.float64)
                        inp_s = p_m.astype(np.float64) - n_m.astype(np.float64)
                        out_s[:, 0] = inp_s[:, 0]
                        for ti in range(1, p_m.shape[1]):
                            out_s[:, ti] = dec_v * out_s[:, ti - 1] + inp_s[:, ti]
                        return out_s

                    def _sim_latch(p_m: np.ndarray, n_m: np.ndarray) -> np.ndarray:
                        out_s = np.zeros_like(p_m, dtype=np.float64)
                        w_m = p_m | n_m
                        cur = np.zeros(p_m.shape[0], dtype=np.float64)
                        for ti in range(p_m.shape[1]):
                            cur = np.where(w_m[:, ti], p_m[:, ti].astype(np.float64), cur)
                            out_s[:, ti] = cur
                        return out_s

                    def _pcorr(a: np.ndarray, b: np.ndarray) -> float:
                        ac, bc = a.reshape(-1) - a.mean(), b.reshape(-1) - b.mean()
                        den = float(np.linalg.norm(ac) * np.linalg.norm(bc))
                        return float(np.dot(ac, bc) / den) if den > 1e-12 else 0.0

                    s_cnt_tr = _sim_counter(pos_tr, neg_tr, a_eff)
                    s_lch_tr = _sim_latch(pos_tr, neg_tr)
                    r_cnt_tr = _pcorr(act_tr, s_cnt_tr)
                    r_lch_tr = _pcorr(act_tr, s_lch_tr)
                    if r_cnt_tr >= r_lch_tr:
                        sm_kind = "bipolar-counter"
                        s_tr_best = s_cnt_tr
                        s_va_best = _sim_counter(pos_va, neg_va, a_eff)
                        r_tr_b = r_cnt_tr
                        p_ex, n_ex = _in_set("in", pos_toks), _in_set("in", neg_toks)
                        step_ex = ["-", ["if", p_ex, 1, 0], ["if", n_ex, 1, 0]]
                        sm_ex: Any = ["accum", 1, step_ex] if a_eff >= 0.999 else ["accum~", a_eff, step_ex]
                        sm_prefix = "depth"
                    else:
                        sm_kind = "bipolar-latch"
                        s_tr_best = s_lch_tr
                        s_va_best = _sim_latch(pos_va, neg_va)
                        r_tr_b = r_lch_tr
                        all_t = pos_toks + neg_toks
                        sm_ex = ["latch", _in_set("in", all_t), _in_set("in", pos_toks), False]
                        sm_prefix = "mode"
                    r_va_b = _pcorr(act_va, s_va_best)
                    if r_tr_b >= 0.50 and r_va_b >= 0.50:
                        act_m_va = np.abs(s_va_best) > 0.25
                        if act_m_va.any() and (~act_m_va).any():
                            mu_u = torch.full((1, T), float(act_tr.mean()), device=dev, dtype=dt)
                            kl_on, kl_off = _val_kl_on_off(act_m_va, ablate={f"L{l} OV {h}.{c}": mu_u})
                            b_dof_sm = _ov_unit_dof(ly, h, c)
                            e_dof_sm = shrdlu.expr_dof(sm_ex)
                            if kl_on > max(1e-5, 1.3 * kl_off) and e_dof_sm < b_dof_sm:
                                cname = _slug_name(sm_prefix, [pos_toks[0], neg_toks[0]], decode_token, used_names)
                                gl = f"+{_gloss_tokens(pos_toks[:3], decode_token)} / -{_gloss_tokens(neg_toks[:3], decode_token)} (r_val={r_va_b:.2f})"
                                circuits.append(_CircuitEntry(
                                    name=cname, kind=sm_kind, expr=sm_ex,
                                    units=[f"L{l} OV {h}.{c}"], layers=[l],
                                    relp_score=sc_u, bank_dof=b_dof_sm, expr_dof=e_dof_sm,
                                    ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                                    metrics={"basis": "S->S", "alpha_med": round(a_med, 3), "r_val": round(r_va_b, 3), "pos": pos_toks[:4], "neg": neg_toks[:4]},
                                    is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=h,
                                    notes=f"[S->S] {sm_kind} ({gl})",
                                ))
                                stream_exprs.append((cname, sm_ex, sm_kind, gl))
                                claimed_ov.add((l, h, c))
                                lifted_unit_dof[f"L{l} OV {h}.{c}"] = b_dof_sm
                                unit_to_stream[f"L{l} OV {h}.{c}"] = cname
                                stream_info[cname] = {
                                    "kind": "bool" if sm_kind == "bipolar-latch" else "real",
                                    "act_tr": s_tr_best, "act_va": s_va_best,
                                    "bool_tr": np.abs(s_tr_best) > 0.25, "bool_va": act_m_va,
                                    "gloss": gl, "layer": l, "sublayer": "attn",
                                }
                                continue

        # --- Detector A (OV): Ordered / Circular Value Manifold in S-space ---
        if ordered_families and (l, h, c) not in claimed_ov:
            sr_std_ov, sr_fams_ov = bgdn_ov_s_vm[(l, h, c)]
            vm_ov = _detect_value_manifold(
                None,
                act_tr, act_va, x_tr, x_va, ordered_families, tlit_fn=_tlit,
                sr_std_override=sr_std_ov, sr_fam_vals=sr_fams_ov,
            )
            if vm_ov is not None:
                m_va_vm = vm_ov["mask_va"]
                if m_va_vm.any() and (~m_va_vm).any():
                    mu_u = torch.full((1, T), float(act_tr.mean()), device=dev, dtype=dt)
                    kl_on, kl_off = _val_kl_on_off(m_va_vm, ablate={f"L{l} OV {h}.{c}": mu_u})
                    b_dof_vm = _ov_unit_dof(ly, h, c)
                    e_dof_vm = shrdlu.expr_dof(vm_ov["expr"])
                    if kl_on > max(1e-5, 1.3 * kl_off) and e_dof_vm < b_dof_vm:
                        cname = _slug_name(f"num-{vm_ov['family']}", [], decode_token, used_names)
                        circuits.append(_CircuitEntry(
                            name=cname, kind=vm_ov["kind"], expr=vm_ov["expr"],
                            units=[f"L{l} OV {h}.{c}"], layers=[l],
                            relp_score=sc_u, bank_dof=b_dof_vm, expr_dof=e_dof_vm,
                            ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                            metrics={"basis": "S->S", "family": vm_ov["family"], "mode": vm_ov["mode"], "weight_r2": vm_ov["weight_r2"], "val_corr": vm_ov["val_corr"]},
                            is_hole=False, gloss=vm_ov["gloss"], layer=l, sublayer="bgdn", head=h,
                            notes=f"[S->S] {vm_ov['gloss']}",
                        ))
                        stream_exprs.append((cname, vm_ov["expr"], vm_ov["kind"], vm_ov["gloss"]))
                        claimed_ov.add((l, h, c))
                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = b_dof_vm
                        unit_to_stream[f"L{l} OV {h}.{c}"] = cname
                        stream_info[cname] = {
                            "kind": "real", "act_tr": vm_ov["sym_tr"], "act_va": vm_ov["sym_va"],
                            "bool_tr": vm_ov["mask_tr"], "bool_va": m_va_vm,
                            "gloss": vm_ov["gloss"], "layer": l, "sublayer": "attn",
                        }
                        continue

        s_top_pos, s_top_neg = bgdn_ov_s_top[(l, h, c)]
        s_spec_pos, s_spec_neg = bgdn_ov_s_spec[(l, h, c)]
        sw_pos_r, sw_neg_r = bgdn_ov_s_sharp[(l, h, c)]
        rw_pos_r, rw_neg_r = bgdn_ov_r_sharp[(l, h, c)]
        for sgn in pole_signs:
            a_tr_p = act_tr * sgn
            a_va_p = act_va * sgn
            wo_eff = ly.ov[h, c, 2] * sgn
            s_v_toks = s_top_pos if sgn > 0 else s_top_neg
            pol_s, tgt_s, ef_s, _ = sw_pos_r if sgn > 0 else sw_neg_r
            pol_r, tgt_r, ef_r, mean_r = rw_pos_r if sgn > 0 else rw_neg_r
            ov_basis = _classify_basis(False, pol_s, pol_r)

            trig0 = _top_firing_tokens(a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)
            x_tr_lag = _lag_arr(x_tr, v_lag) if (1 <= v_lag < T) else x_tr
            trig_lag = _top_firing_tokens(a_tr_p, x_tr_lag, max_tokens=cfg.max_set_tokens) if (1 <= v_lag < T) else []

            # --- Sub-family 1a: Conjunctive Conv Bigram (`(and (in? (shift k tok) V_set) (in? tok G_set))`) ---
            if 1 <= v_lag < T and v_lf >= 0.65 and trig_lag and trig0:
                x_va_lag = _lag_arr(x_va, v_lag)
                conj_tr = _fast_isin(x_tr_lag, trig_lag[:4], isin_lut) & _fast_isin(x_tr, trig0[:4], isin_lut)
                conj_va = _fast_isin(x_va_lag, trig_lag[:4], isin_lut) & _fast_isin(x_va, trig0[:4], isin_lut)
                if conj_tr.sum() >= 2 and conj_va.sum() >= 2 and (~conj_va).any():
                    m_in_va = float(a_va_p[conj_va].mean())
                    m_out_va = float(np.mean(np.abs(a_va_p[~conj_va])))
                    if m_in_va > 4.0 * (m_out_va + 1e-4):
                        off_val = float(act_tr[~conj_tr].mean()) if (~conj_tr).any() else float(act_tr.mean())
                        mu_u = torch.full((1, T), off_val, device=dev, dtype=dt)
                        kl_on, kl_off = _val_kl_on_off(conj_va, ablate={f"L{l} OV {h}.{c}": mu_u})
                        if kl_on > max(1e-5, 1.4 * kl_off):
                            ex = ["and", _in_set(["shift", v_lag, "in"], trig_lag[:4]), _in_set("in", trig0[:4])]
                            b_dof = _ov_unit_dof(ly, h, c)
                            e_dof = shrdlu.expr_dof(ex)
                            if e_dof < b_dof:
                                cname = _slug_name("bigram", [trig_lag[0], trig0[0]], decode_token, used_names)
                                gl = f"{_gloss_tokens(trig_lag[:3], decode_token)} -> {_gloss_tokens(trig0[:3], decode_token)}"
                                if pol_r != "none":
                                    gl += f" => {pol_r} {_gloss_tokens(tgt_r[:4], decode_token)}"
                                circuits.append(_CircuitEntry(
                                    name=cname, kind="bigram", expr=ex,
                                    units=[f"L{l} OV {h}.{c}{'+' if sgn > 0 else '-'}"], layers=[l],
                                    relp_score=sc_u, bank_dof=b_dof, expr_dof=e_dof,
                                    ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                                    metrics={
                                        "basis": ov_basis, "v_lag": v_lag, "v_lag_frac": round(v_lf, 3),
                                        "s_v": s_v_toks[:4], "s_out": tgt_s[:4], "s_energy": round(ef_s, 3),
                                        "r_out": tgt_r[:4], "r_energy": round(ef_r, 3),
                                    },
                                    is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=h,
                                    notes=f"[{ov_basis}] conjunctive lag-{v_lag} OV bigram ({gl})",
                                ))
                                stream_exprs.append((cname, ex, "bigram", gl))
                                claimed_ov.add((l, h, c))
                                lifted_unit_dof[f"L{l} OV {h}.{c}"] = b_dof
                                unit_to_stream[f"L{l} OV {h}.{c}"] = cname
                                stream_info[cname] = {
                                    "kind": "bool", "act_tr": a_tr_p, "act_va": a_va_p,
                                    "bool_tr": conj_tr, "bool_va": conj_va, "gloss": gl,
                                    "layer": l, "sublayer": "attn",
                                }

                                if pol_r in ("boost", "suppress") and tgt_r:
                                    w_eff = _round_clean(abs(float(a_tr_p[conj_tr].mean()) * mean_r / max(rho_out_tr, 1e-6)))
                                    if float(w_eff) > 0.05:
                                        combine_rules.append(([pol_r, cname, _out_tgt(tgt_r), w_eff], _gloss_tokens(tgt_r[:4], decode_token)))
                                continue

            # --- Sub-family 1b: Monosemantic Decaying State / Topic / Syntactic OV Channel ---
            # Weight-first spectral S-lens fallback when activation triggers are sparse/empty!
            if not trig0 and V >= 64:
                # `bgdn_ov_s_spec` was computed from `ly.ov[h, c, 1] * v_conv_sc`; match sign of `sgn`!
                eff_pos = (sgn > 0) == (v_conv_sc > 0)
                spec_ov = s_spec_pos if eff_pos else s_spec_neg
                if spec_ov:
                    trig0 = spec_ov
            if trig0:
                va_in = _fast_isin(x_va, trig0, isin_lut)
                if va_in.any() and (~va_in).any():
                    m_in_va = float(a_va_p[va_in].mean())
                    m_out_va = float(np.mean(np.abs(a_va_p[~va_in])))
                    if m_in_va > 2.8 * (m_out_va + 1e-4):
                        bgdn_state_candidates.append({
                            "l": l, "h": h, "c": c, "u": u, "sgn": sgn, "sc": sc_u,
                            "a_med": a_med, "v_lag": v_lag, "v_lf": v_lf,
                            "trig": trig0, "pol_r": pol_r, "tgt_r": tgt_r, "ef_r": ef_r, "mean_r": mean_r,
                            "s_v": s_v_toks, "act_tr": a_tr_p, "act_va": a_va_p,
                            "wo": wo_eff, "dof": _ov_unit_dof(ly, h, c),
                        })

    # --- Mechanism 3A: Bulk bGDN 4-Tap Conv Window / N-gram & Shifted-Composition Detector ---
    # Run BEFORE lag-0 `bgdn_state_candidates` so multi-tap / lag-1 conv units aren't mis-lifted as lag-0 features!
    _lift_bgdn_conv_circuits(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, circuits=circuits, used_names=used_names,
        rho_out_tr=rho_out_tr,
        stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        s_read_batch_tensor=_s_read_batch_tensor,
        s_write_dvec=_s_write_dvec, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
    )
    bgdn_state_candidates = [
        c for c in bgdn_state_candidates if (c["l"], c["h"], c["c"]) not in claimed_ov
    ]

    # Unify co-firing / aligned monosemantic bGDN OV channels across heads & layers into single circuits!
    used_cand: set[int] = set()
    for i, c0 in enumerate(bgdn_state_candidates):
        if i in used_cand:
            continue
        grp = [c0]
        used_cand.add(i)
        v0 = c0["act_tr"].reshape(-1)
        v0_n = np.linalg.norm(v0) + 1e-12
        for j in range(i + 1, len(bgdn_state_candidates)):
            if j in used_cand:
                continue
            cj = bgdn_state_candidates[j]
            vj = cj["act_tr"].reshape(-1)
            corr = float(np.dot(v0, vj) / (v0_n * (np.linalg.norm(vj) + 1e-12)))
            trig_ov = len(set(c0["trig"]) & set(cj["trig"])) / max(1, min(len(c0["trig"]), len(cj["trig"])))
            if corr >= 0.55 or (trig_ov >= 0.50 and abs(c0["a_med"] - cj["a_med"]) < 0.15):
                grp.append(cj)
                used_cand.add(j)

        # Merged triggers, constructive write sum, and causal bank-only ablation on `[vs:]`!
        trig_merged: list[int] = []
        for g in grp:
            for t in g["trig"]:
                if t not in trig_merged:
                    trig_merged.append(t)
        trig_merged = trig_merged[: cfg.max_set_tokens]
        va_in = _fast_isin(x_va, trig_merged, isin_lut)
        if not (va_in.any() and (~va_in).any()):
            continue
        # Causal bank ablation to inactive train baseline on held-out [vs:]
        tr_in_ov = _fast_isin(x_tr, trig_merged, isin_lut)
        ab_grp = {}
        for g in grp:
            ov_tr_u = _layer_act_cpu(g["l"], "ov")[:vs, :, g["u"]]
            off_val = float(ov_tr_u[~tr_in_ov].mean()) if (~tr_in_ov).any() else float(ov_tr_u.mean())
            ab_grp[f"L{g['l']} OV {g['h']}.{g['c']}"] = torch.full((1, T), off_val, device=dev, dtype=dt)
        kl_on, kl_off = _val_kl_on_off(va_in, ablate=ab_grp)
        if kl_on <= max(1e-5, 1.25 * kl_off):
            continue

        # Constructive dual S-lens & R-lens write sums across the unified OV bank (sum in R^d first!)
        w_s_sum = np.zeros(d, dtype=np.float64)
        w_r_sum = np.zeros(d, dtype=np.float64)
        for g in grp:
            a_sc = float(g["act_tr"][tr_in_ov].mean())
            w_s_sum += a_sc * _s_write_dvec(g["l"], "attn", g["wo"])
            w_r_sum += a_sc * _r_write_dvec(g["l"], "attn", g["wo"])
        pol_sg, tgt_sg, ef_sg, _ = _sharp_from_dvec(W_E_dt, w_s_sum, max_targets=6)
        pol_g, tgt_g, ef_g, mean_g = _sharp_from_dvec(W_U_dt, w_r_sum, max_targets=6)
        grp_basis = _classify_basis(False, pol_sg, pol_g)

        a_med_g = float(np.median([g["a_med"] for g in grp]))
        if a_med_g >= 0.35:
            dec_c = _round_clean(min(0.995, a_med_g), tol=0.01)
            ex = ["accum~", dec_c, _in_set("in", trig_merged)]
            ckind = "topic-state"
            pref = "ctx"
        else:
            ex = _in_set("in", trig_merged)
            ckind = "feature"
            pref = "feat"
        b_dof = sum(g["dof"] for g in grp)
        e_dof = shrdlu.expr_dof(ex)
        if e_dof >= b_dof:
            continue
        cname = _slug_name(pref, trig_merged, decode_token, used_names)
        gl = _gloss_tokens(trig_merged[:4], decode_token)
        if pol_g != "none":
            gl += f" => {pol_g} {_gloss_tokens(tgt_g[:4], decode_token)}"
        u_ids = [f"L{g['l']} OV {g['h']}.{g['c']}{'+' if g['sgn'] > 0 else '-'}" for g in grp]
        lyrs = sorted({g["l"] for g in grp})
        circuits.append(_CircuitEntry(
            name=cname, kind=ckind, expr=ex, units=u_ids, layers=lyrs,
            relp_score=sum(g["sc"] for g in grp), bank_dof=b_dof, expr_dof=e_dof,
            ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
            metrics={
                "basis": grp_basis, "alpha_med": round(a_med_g, 4), "n_units": len(grp),
                "s_out": tgt_sg[:5], "s_energy": round(ef_sg, 3),
                "r_out": tgt_g[:5], "r_energy": round(ef_g, 3),
            },
            is_hole=False, gloss=gl, layer=lyrs[0], sublayer="bgdn", head=grp[0]["h"] if len(grp) == 1 else None,
            notes=f"[{grp_basis}] monosemantic {ckind} ({len(grp)} OV units, α={a_med_g:.3f}): {gl}",
        ))
        stream_exprs.append((cname, ex, ckind, gl))
        grp_act_tr = np.mean([g["act_tr"] for g in grp], axis=0)
        grp_act_va = np.mean([g["act_va"] for g in grp], axis=0)
        tr_in_g = tr_in_ov
        stream_info[cname] = {
            "kind": "real" if ckind == "topic-state" else "bool",
            "act_tr": grp_act_tr, "act_va": grp_act_va,
            "bool_tr": tr_in_g, "bool_va": va_in, "gloss": gl,
            "decay": float(min(0.995, a_med_g)) if ckind == "topic-state" else 0.0,
            "layer": lyrs[0], "sublayer": "attn",
        }
        for g in grp:
            claimed_ov.add((g["l"], g["h"], g["c"]))
            lifted_unit_dof[f"L{g['l']} OV {g['h']}.{g['c']}"] = g["dof"]
            unit_to_stream[f"L{g['l']} OV {g['h']}.{g['c']}"] = cname
        if pol_g in ("boost", "suppress") and tgt_g:
            # Calibrate logit weight to match `accum~`'s symbolic scale (so high-decay `accum~` doesn't blow up!)
            acc_scale = 1.0
            if ckind == "topic-state":
                p_trig = float(tr_in_g.mean())
                eff_len = min(float(T), 1.0 / max(1e-3, 1.0 - min(0.995, a_med_g)))
                acc_scale = max(1.0, p_trig * eff_len)
            w_eff = _round_clean(abs(mean_g / (max(rho_out_tr, 1e-6) * acc_scale)))
            if float(w_eff) > 0.05:
                combine_rules.append(([pol_g, cname, _out_tgt(tgt_g), w_eff], _gloss_tokens(tgt_g[:4], decode_token)))

    # =============================================================================================
    # FAMILY 3: bGDN QK-Slot Associative Memory, Stateless Shift & Sharp-Reset Latch Circuits
    # =============================================================================================
    bgdn_head_rank: list[tuple[float, int, int]] = []
    for l, ly in enumerate(lst.layers):
        if ly.mixer != "bgdn" or not _in_layer_range(l):
            continue
        for h in range(ly.heads):
            sc = float(scores["ov"][l, h, : ly.head_dim].sum() + scores["alpha"][l, h] + scores["beta"][l, h])
            if sc > 0:
                bgdn_head_rank.append((sc, l, h))
    bgdn_head_rank.sort(key=lambda z: -z[0])
    tril_past = np.tril(np.ones((T, T), dtype=bool), k=-1)[None]

    for sc_h, l, h in bgdn_head_rank[:top_k_qk_heads]:
        ly = lst.layers[l]
        D = ly.head_dim
        alpha = _layer_act_cpu(l, "alpha")[:, :, h].astype(np.float64)
        beta = _layer_act_cpu(l, "beta")[:, :, h].astype(np.float64)
        a_med = float(np.median(alpha[:vs]))
        a_q05 = float(np.quantile(alpha[:vs], 0.05))
        b_q95 = float(np.quantile(beta[:vs], 0.95))

        # Check head-level stateless shift (for OV channels not yet claimed!)
        v_lags = [_conv_lag_unit(ly.v_conv[h, c]) for c in range(D)]
        v_active_e = np.sum(ly.v_conv[h].astype(np.float64) ** 2, axis=0)
        dom_v_lag = int(len(v_active_e) - 1 - int(np.argmax(v_active_e))) if float(v_active_e.sum()) > 1e-12 else 0
        dom_v_ch = [c for c, (vl, vf) in enumerate(v_lags) if vl == dom_v_lag and vf >= 0.70 and (l, h, c) not in claimed_ov]
        if a_med < 0.12 and 1 <= dom_v_lag < T and len(dom_v_ch) >= max(1, D // 4):
            ov_tr = base_run.layers[l]["ov"][:vs]
            ab_ch = {f"L{l} OV {h}.{c}": ov_tr[:, :, h * D + c].mean(dim=0, keepdim=True) for c in dom_v_ch}
            ab_kl, _ = _val_kl_stats(ablate=ab_ch, mask=pm_val, need_tail=False)
            if ab_kl > 1e-4:
                ex = ["shift", dom_v_lag, "in"]
                b_dof_s = sum(_ov_unit_dof(ly, h, c) for c in dom_v_ch)
                e_dof_s = shrdlu.expr_dof(ex)
                if e_dof_s < b_dof_s:
                    cname = _slug_name(f"shift{dom_v_lag}", [], decode_token, used_names)
                    u_ids = [f"L{l} OV {h}.{c}" for c in dom_v_ch]
                    circuits.append(_CircuitEntry(
                        name=cname, kind="shift", expr=ex, units=u_ids, layers=[l],
                        relp_score=sc_h, bank_dof=b_dof_s, expr_dof=e_dof_s,
                        ablate_kl=round(ab_kl, 5), metrics={"v_lag": dom_v_lag, "n_channels": len(dom_v_ch), "alpha_med": round(a_med, 4)},
                        is_hole=False, gloss=f"lag-{dom_v_lag} token shift", layer=l, sublayer="bgdn", head=h,
                        notes=f"stateless lag-{dom_v_lag} conv shift ({len(dom_v_ch)}/{D} OV channels, α={a_med:.3f})",
                    ))
                    stream_exprs.append((cname, ex, "shift", f"lag-{dom_v_lag} token shift"))
                    for c in dom_v_ch:
                        claimed_ov.add((l, h, c))
                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = _ov_unit_dof(ly, h, c)
                    continue

        # Sharp-reset write-gated latch (`alpha -> 0` with `beta` active on trigger tokens, causal ALPHA patch vs permutation!)
        if a_q05 < 0.12 and a_med > 0.65:
            uniq_t, inv, cnts = np.unique(x_tr, return_inverse=True, return_counts=True)
            means = np.bincount(inv.reshape(-1), weights=alpha[:vs].reshape(-1)) / np.maximum(cnts, 1)
            rst = sorted([(int(t), int(c), float(m)) for t, c, m in zip(uniq_t.tolist(), cnts.tolist(), means.tolist()) if c >= 2 and m < 0.18], key=lambda z: (-z[1], z[2]))
            trig_ids = [z[0] for z in rst[: cfg.max_set_tokens]]
            if trig_ids:
                tm_va = _fast_isin(x_va, trig_ids, isin_lut)
                if tm_va.any() and (~tm_va).any():
                    a_on, a_off = float(alpha[vs:][tm_va].mean()), float(alpha[vs:][~tm_va].mean())
                    b_on, b_off = float(beta[vs:][tm_va].mean()), float(beta[vs:][~tm_va].mean())
                    if a_on < 0.25 and a_off > 0.55 and b_on >= 0.30 and b_on >= 0.50 * b_off:
                        a_hi = float(np.median(alpha[:vs][~_fast_isin(x_tr, trig_ids, isin_lut)]))
                        a_sym = np.where(tm_va, 0.0, a_hi).astype(np.float32)
                        ctrl_m = rng.permutation(tm_va.reshape(-1)).reshape(tm_va.shape)
                        a_ctrl = np.where(ctrl_m, 0.0, a_hi).astype(np.float32)
                        sym_kl, _ = _val_kl_stats(ablate={f"L{l} ALPHA {h}": torch.as_tensor(a_sym, device=dev)}, mask=pm_val, need_tail=False)
                        ctrl_kl, _ = _val_kl_stats(ablate={f"L{l} ALPHA {h}": torch.as_tensor(a_ctrl, device=dev)}, mask=pm_val, need_tail=False)
                        if sym_kl < 0.85 * ctrl_kl and sym_kl <= 0.50:
                            v_src = ["shift", dom_v_lag, "in"] if (1 <= dom_v_lag < T and len(dom_v_ch) >= D // 2) else "in"
                            ex = ["latch", _in_set("in", trig_ids), v_src]
                            b_dof_l = _head_bank_dof(ly, h)
                            e_dof_l = shrdlu.expr_dof(ex)
                            if e_dof_l < b_dof_l:
                                cname = _slug_name("latch", trig_ids, decode_token, used_names)
                                gl = _gloss_tokens(trig_ids[:4], decode_token)
                                u_ids = [f"L{l} ALPHA {h}", f"L{l} BETA {h}"] + [f"L{l} OV {h}.{c}" for c in range(D) if ly.ov[h, c, 2].any()]
                                circuits.append(_CircuitEntry(
                                    name=cname, kind="latch", expr=ex, units=u_ids, layers=[l],
                                    relp_score=sc_h, bank_dof=b_dof_l, expr_dof=e_dof_l,
                                    causal_kl=round(sym_kl, 5), control_kl=round(ctrl_kl, 5),
                                    metrics={"val_alpha_on": round(a_on, 4), "val_beta_on": round(b_on, 4)},
                                    is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=h,
                                    notes=f"write-gated sharp-reset latch ({gl}, c_kl={sym_kl:.4f} vs ctrl={ctrl_kl:.4f})",
                                ))
                                stream_exprs.append((cname, ex, "latch", gl))
                                lifted_unit_dof[f"L{l} HEAD {h}"] = b_dof_l
                                for c in range(D):
                                    claimed_ov.add((l, h, c))
                                continue

        # Associative QK-slot circuit: check slot-level `q_routed · k` match separation + exact unrolled slot->OV energy!
        q_e_tap = np.sum(ly.q_conv[h].astype(np.float64) ** 2, axis=0)
        k_e_tap = np.sum(ly.k_conv[h].astype(np.float64) ** 2, axis=0)
        q_lag = int(len(q_e_tap) - 1 - int(np.argmax(q_e_tap))) if float(q_e_tap.sum()) > 1e-12 else 0
        k_lag = int(len(k_e_tap) - 1 - int(np.argmax(k_e_tap))) if float(k_e_tap.sum()) > 1e-12 else 0
        if q_lag < T and k_lag < T and dom_v_lag < T:
            qr = _layer_act_cpu(l, "q_routed")[:, :, h].astype(np.float64)
            kh = _layer_act_cpu(l, "k")[:, :, h].astype(np.float64)
            qt_tr, kt_tr = _lag_arr(x_tr, q_lag), _lag_arr(x_tr, k_lag)
            eq_tr = (qt_tr[:, :, None] == kt_tr[:, None, :]) & (qt_tr[:, :, None] >= 0) & tril_past
            neq_tr = (~eq_tr) & tril_past
            qt_va, kt_va = _lag_arr(x_va, q_lag), _lag_arr(x_va, k_lag)
            eq_va = (qt_va[:, :, None] == kt_va[:, None, :]) & (qt_va[:, :, None] >= 0) & tril_past
            neq_va = (~eq_va) & tril_past
            if eq_tr.sum() >= 8 and eq_va.sum() >= 8 and neq_va.sum() >= 20:
                dots_tr = np.matmul(qr[:vs], np.swapaxes(kh[:vs], -1, -2))
                dots_va = np.matmul(qr[vs:], np.swapaxes(kh[vs:], -1, -2))
                diff_tr = float(dots_tr[eq_tr].mean() - dots_tr[neq_tr].mean())
                diff_va = float(dots_va[eq_va].mean() - dots_va[neq_va].mean())
                z_kv = abs(diff_va) / (float(dots_va[neq_va].std()) + 1e-6)
                if diff_tr * diff_va > 0 and z_kv >= 2.2 and abs(diff_va) >= 0.12:
                    # Causal memory-write ablation (`beta -> 0`) on `[vs:]`
                    nw_kl, _ = _val_kl_stats(
                        ablate={f"L{l} BETA {h}": torch.zeros((x_val.shape[0], T), device=dev, dtype=torch.float32)},
                        mask=pm_val, need_tail=False,
                    )
                    if nw_kl > 1e-4:
                        # Identify the specific QK slots & fed OV channels via exact `unroll_bgdn_layer`!
                        r_in_sub = base_run.resid[f"L{l} attn"][: min(vs, 8)].to(dev)
                        un_l = lens.unroll_bgdn_layer(ly, r_in_sub)
                        slot_ov = lens.bgdn_slot_to_ov_energy(un_l)[h].cpu().numpy()  # [D_k, D_v]
                        slot_e = slot_ov.sum(axis=1)
                        ov_e = slot_ov.sum(axis=0)
                        top_slots = [int(c) for c in np.argsort(-slot_e)[: max(4, D // 4)] if slot_e[c] > 0.05 * slot_e.max()]
                        top_ovs = [int(c) for c in np.argsort(-ov_e)[: max(4, D // 2)] if ov_e[c] > 0.05 * ov_e.max()]

                        # Fit per-OV-channel W_U polarity and mechanistic logit weight STRICTLY on train [:vs]!
                        vt_tr = _lag_arr(x_tr, dom_v_lag)
                        idx_k = np.arange(T, dtype=np.int64)[None, None, :]
                        last_m_tr = np.where(eq_tr, idx_k, -1).max(axis=-1)
                        has_kv_tr = last_m_tr >= 0
                        polarity = "neutral"
                        w_kv_eff = 1.0
                        if has_kv_tr.any() and top_ovs:
                            ov_tr_kv = _layer_act_cpu(l, "ov")[:vs, :, h * D : (h + 1) * D].astype(np.float64)
                            Wo_sel = ly.ov[h, top_ovs, 2].astype(np.float64)
                            Wo_kv = (Wo_sel @ rs_lenses.R_attn[l].T) if rs_lenses is not None else (Wo_sel * _bank_readout_w(l))
                            b_i, t_i = np.where(has_kv_tr)
                            ret_tok = vt_tr[b_i, last_m_tr[b_i, t_i]]
                            val_m = (ret_tok >= 0) & (ret_tok < C)
                            if val_m.any():
                                w_kv = (ov_tr_kv[:, :, top_ovs] @ Wo_kv)[b_i[val_m], t_i[val_m]]
                                kv_dots = np.sum(w_kv * W_U_np[ret_tok[val_m]], axis=-1)
                                pr_kv = float((kv_dots > 0).mean())
                                dm_kv = float(kv_dots.mean())
                                if pr_kv >= max(0.55, cfg.min_copy_boost) and dm_kv > 0:
                                    polarity = "copy"
                                    w_kv_eff = float(_round_clean(max(0.1, dm_kv / max(rho_out_tr, 1e-6))))
                                elif pr_kv <= 0.35 and dm_kv < 0:
                                    polarity = "suppress"
                                    w_kv_eff = float(_round_clean(max(0.1, -dm_kv / max(rho_out_tr, 1e-6))))
                        k_ex = ["shift", k_lag, "in"] if k_lag > 0 else "in"
                        v_ex = ["shift", dom_v_lag, "in"] if dom_v_lag > 0 else "in"
                        q_ex = ["shift", q_lag, "in"] if q_lag > 0 else "in"
                        dec = _round_clean(a_med, tol=0.02)
                        st_ex = ["kv-store", k_ex, v_ex] if float(dec) >= 0.98 else ["kv-store", k_ex, v_ex, dec]
                        ex = ["kv-get", st_ex, q_ex, "'none"]
                        b_dof_kv = _head_bank_dof(ly, h)
                        e_dof_kv = shrdlu.expr_dof(ex)
                        if e_dof_kv < b_dof_kv:
                            cname = _slug_name("kv-mem", [], decode_token, used_names)
                            u_ids = [f"L{l} QK {h}.{c}" for c in top_slots] + [f"L{l} OV {h}.{c}" for c in top_ovs]
                            circuits.append(_CircuitEntry(
                                name=cname, kind="kv-get", expr=ex, units=u_ids, layers=[l],
                                relp_score=sc_h, bank_dof=b_dof_kv, expr_dof=e_dof_kv,
                                ablate_kl=round(nw_kl, 5),
                                metrics={"kv_z": round(z_kv, 2), "n_slots": len(top_slots), "n_ov": len(top_ovs), "readout_polarity": polarity, "beta_q95": round(b_q95, 2)},
                                is_hole=False, gloss=f"associative memory ({len(top_slots)} QK slots -> {len(top_ovs)} OV, {polarity})",
                                layer=l, sublayer="bgdn", head=h,
                                notes=f"QK-slot kv-store/kv-get ({polarity}, z={z_kv:.2f}, {len(top_slots)} slots -> {len(top_ovs)} OVs)",
                            ))
                            stream_exprs.append((cname, ex, "kv-get", f"associative memory ({polarity})"))
                            lifted_unit_dof[f"L{l} HEAD {h}"] = b_dof_kv
                            for c in top_ovs:
                                claimed_ov.add((l, h, c))
                            if C >= V and polarity == "copy":
                                combine_rules.append((["copy", cname, w_kv_eff], "associative copy"))
                            elif C >= V and polarity == "suppress":
                                combine_rules.append((["suppress", ["<>", cname, "'none"], ["out", cname], w_kv_eff], "associative suppress"))

    # --- Mechanism 3A: Richer bGDN Multi-Slot KV / Latch / Reset-Count / Upstream Accum~ Lifter ---
    _lift_bgdn_multislot_kv(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, circuits=circuits, used_names=used_names,
        rho_out_tr=rho_out_tr,
        stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        s_read_batch_tensor=_s_read_batch_tensor, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
    )

    # =============================================================================================
    # FAMILY 4: bTGA Attention-Neuron Circuits
    #   - 4a. Sub-head Induction & Duplicate-Copy OV Banks (split by per-channel W_U polarity!)
    #   - 4b. Cammarata Feature-to-Feature Attention-Neuron Pairs `(Q_i --B_ij--> K_j)` with `patch_B`!
    # =============================================================================================
    btga_head_rank: list[tuple[float, int, int]] = []
    for l, ly in enumerate(lst.layers):
        if ly.mixer != "btga" or not _in_layer_range(l):
            continue
        for h in range(ly.heads):
            sc = float(scores["ov"][l, h, : ly.head_dim].sum())
            if sc > 0:
                btga_head_rank.append((sc, l, h))
    btga_head_rank.sort(key=lambda z: -z[0])

    prev_tok_tr = _lag_arr(x_tr, 1)
    prev2_tr = _lag_arr(x_tr, 2) if T > 2 else prev_tok_tr
    ind_mask_tr = (x_tr[:, :, None] == prev_tok_tr[:, None, :]) & (prev_tok_tr[:, None, :] >= 0) & tril_past
    has_ind_tr = ind_mask_tr.any(axis=-1)
    dup_mask_tr = (x_tr[:, :, None] == x_tr[:, None, :]) & tril_past
    dup_mask_tr[:, :, 0] = False
    has_dup_tr = dup_mask_tr.any(axis=-1)

    prev_tok_va = _lag_arr(x_va, 1)
    prev2_va = _lag_arr(x_va, 2) if T > 2 else prev_tok_va
    ind_mask_va = (x_va[:, :, None] == prev_tok_va[:, None, :]) & (prev_tok_va[:, None, :] >= 0) & tril_past
    has_ind_va = ind_mask_va.any(axis=-1)
    dup_mask_va = (x_va[:, :, None] == x_va[:, None, :]) & tril_past
    dup_mask_va[:, :, 0] = False
    has_dup_va = dup_mask_va.any(axis=-1)

    # Precompute Goodfire-style exact centered `(Q_i, K_j)` pair credits on train split `[:vs]` for ALL bTGA layers!
    btga_credits: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for l, ly in enumerate(lst.layers):
        if ly.mixer != "btga" or not _in_layer_range(l):
            continue
        rms_c, sgn_c = lens.btga_pair_credits(
            ly, base_run.layers[l]["q"][:vs].to(dev), base_run.layers[l]["k"][:vs].to(dev), base_run.layers[l]["A"][:vs].to(dev), causal=lst.causal,
        )
        btga_credits[l] = (rms_c.cpu().numpy(), sgn_c.cpu().numpy())

    for sc_h, l, h in btga_head_rank[:top_k_btga_heads]:
        ly = lst.layers[l]
        D = ly.head_dim
        A_tr = _layer_act_cpu(l, "A")[:vs, h].astype(np.float64)
        r_in_tr = base_run.resid[f"L{l} attn"][:vs].to(dev)
        r_in_va = base_run.resid[f"L{l} attn"][vs:].to(dev)
        Wv_h = torch.as_tensor(ly.ov[h, :, 1], device=dev, dtype=r_in_va.dtype)
        v_h_tr = F.rms_norm(r_in_tr, (d,), None, EPS) @ Wv_h.T  # [Bs, T, D]
        v_h_va = F.rms_norm(r_in_va, (d,), None, EPS) @ Wv_h.T  # [Bv, T, D]
        ov_tr_h = _layer_act_cpu(l, "ov")[:vs, :, h * D : (h + 1) * D].astype(np.float64)

        def _patch_ch_route_val(A_sym_np: np.ndarray, A_ctrl_np: np.ndarray, chs: list[int], mask_np: np.ndarray) -> tuple[float, float]:
            o_s = torch.matmul(torch.as_tensor(A_sym_np, device=dev, dtype=r_in_va.dtype), v_h_va)
            o_c = torch.matmul(torch.as_tensor(A_ctrl_np, device=dev, dtype=r_in_va.dtype), v_h_va)
            pr_s = {(l, h, c): o_s[:, :, c] for c in chs}
            pr_c = {(l, h, c): o_c[:, :, c] for c in chs}
            m_dev = dev if _use_hidden_kl else base_logits_val.device
            mt = torch.as_tensor(mask_np, device=m_dev, dtype=torch.bool)
            if pm_val is not None:
                both = mt & pm_val.to(m_dev).bool()
                mt = both if both.any() else mt
            s_kl, _ = _val_kl_stats(patch_route=pr_s, mask=mt, need_tail=False)
            c_kl, _ = _val_kl_stats(patch_route=pr_c, mask=mt, need_tail=False)
            return s_kl, c_kl

        def _ctrl_logit_diff_tr(A_ctrl_np: np.ndarray, chs: list[int], bi_arr: np.ndarray, ti_arr: np.ndarray, tok_arr: np.ndarray) -> float:
            if bi_arr.size == 0:
                return 0.0
            o_c = torch.matmul(torch.as_tensor(A_ctrl_np, device=dev, dtype=r_in_tr.dtype), v_h_tr)
            pr_c = {(l, h, c): o_c[:, :, c] for c in chs}
            bt_b = torch.as_tensor(bi_arr, device=base_logits_tr.device, dtype=torch.long)
            tt_b = torch.as_tensor(ti_arr, device=base_logits_tr.device, dtype=torch.long)
            tk_b = torch.as_tensor(tok_arr, device=base_logits_tr.device, dtype=torch.long)
            base_sel = base_logits_tr[bt_b, tt_b, tk_b].float()
            if _use_hidden_kl:
                hid_c_tr = _tr_logits(patch_route=pr_c, return_hidden=True)
                bt_d = torch.as_tensor(bi_arr, device=dev, dtype=torch.long)
                tt_d = torch.as_tensor(ti_arr, device=dev, dtype=torch.long)
                tk_d = torch.as_tensor(tok_arr, device=dev, dtype=torch.long)
                ctrl_sel = (hid_c_tr[bt_d, tt_d].float() * W_U_dev[tk_d]).sum(dim=-1)
                return float((base_sel.to(dev) - ctrl_sel).mean().item())
            lg_c_tr = _tr_logits(patch_route=pr_c)
            return float((base_sel - lg_c_tr[bt_b, tt_b, tk_b].float()).mean().item())

        # --- 4a(i). Sub-head Conditional Induction (fit strictly on train [:vs], verify on val [vs:]!) ---
        ind_mass_tr = float((A_tr * ind_mask_tr).sum(axis=-1)[has_ind_tr].mean()) if (T >= 3 and has_ind_tr.any()) else 0.0
        if T >= 3 and ind_mass_tr >= cfg.min_induction_mass and has_ind_tr.any() and has_ind_va.any() and (lst.arch in ("hybrid", "bgdn") or lst.pos_embed):
            # Score EACH OV channel individually on induction copy logit STRICTLY on train split `[:vs]`!
            a_ind_tr = np.where(ind_mask_tr, A_tr, -1.0)
            s_star_tr = a_ind_tr.argmax(axis=-1)
            b_i, t_i = np.where(has_ind_tr)
            copied_tok_tr = x_tr[b_i, s_star_tr[b_i, t_i]]
            valid_c = (copied_tok_tr >= 0) & (copied_tok_tr < C)
            copy_chs: list[int] = []
            supp_chs: list[int] = []
            per_ch_dot = np.zeros((0, D), dtype=np.float64)
            if valid_c.any():
                b_v, t_v, tok_v = b_i[valid_c], t_i[valid_c], copied_tok_tr[valid_c]
                u_cop = W_U_np[tok_v]  # [N_valid, d]
                Wo_h = ly.ov[h, :, 2].astype(np.float64)  # [D, d]
                # Transport Wo_h through R-lens J_attn[l] so mid-layer bTGA heads align accurately with W_U!
                Wo_eff = (Wo_h @ rs_lenses.R_attn[l].T) if rs_lenses is not None else Wo_h
                per_ch_dot = ov_tr_h[b_v, t_v, :] * (u_cop @ Wo_eff.T)  # [N_valid, D]
                ch_mean = per_ch_dot.mean(axis=0)
                for c in range(D):
                    act_c = np.abs(per_ch_dot[:, c]) > 1e-5
                    if not act_c.any():
                        continue
                    pr_c = float((per_ch_dot[act_c, c] > 0).mean())
                    if ch_mean[c] > 1e-5 and pr_c >= 0.55:
                        copy_chs.append(c)
                    elif ch_mean[c] < -1e-5 and pr_c <= 0.45:
                        supp_chs.append(c)
            # Identify the top centered-credit `(Q_i, K_j, B_ij)` neuron pairs driving this head's routing!
            pair_cred_h = btga_credits[l][0][h]  # [D, D]
            k_bp = min(16, pair_cred_h.size)
            top_b = np.argpartition(-pair_cred_h.reshape(-1), k_bp - 1)[:k_bp]
            top_b = top_b[np.argsort(-pair_cred_h.reshape(-1)[top_b])]
            b_units = [
                f"L{l} B {h}.{wi // D}->{wi % D}"
                for wi in top_b.tolist()
                if pair_cred_h.reshape(-1)[wi] > 0.02 * max(1e-6, float(pair_cred_h.max()))
            ]

            A_sym_va = _last_match_or_bos(ind_mask_va)
            ctrl_m_va = (x_va[:, :, None] == prev2_va[:, None, :]) & (prev2_va[:, None, :] >= 0) & tril_past
            A_ctrl_va = _last_match_or_bos(ctrl_m_va)
            ctrl_m_tr = (x_tr[:, :, None] == prev2_tr[:, None, :]) & (prev2_tr[:, None, :] >= 0) & tril_past
            A_ctrl_tr = _last_match_or_bos(ctrl_m_tr)
            ker_op = "select" if ind_mass_tr >= 0.60 else "select~"
            key_prev = ["key", ["shift", 1, "in"]] if lst.arch in ("hybrid", "bgdn") else ["key", ["fetch", ["select", ["where", ["=", ["-", "pos", 1], ["key", "pos"]], 1]], "in", "'none"]]
            ex_ind = ["fetch", [ker_op, ["where", ["=", "in", key_prev], ["key", "pos"] if lst.pos_embed else 1]], "in", "'none"]
            e_dof_ind = shrdlu.expr_dof(ex_ind)

            for pol_tag, chs in (("copy", copy_chs), ("suppress", supp_chs)):
                if not chs:
                    continue
                b_dof_ind = sum(_ov_unit_dof(ly, h, c) for c in chs) + len(b_units)
                if e_dof_ind >= b_dof_ind:
                    continue
                s_kl, c_kl = _patch_ch_route_val(A_sym_va, A_ctrl_va, chs, has_ind_va)
                if s_kl < 0.85 * c_kl and s_kl <= 0.50:
                    # Fit end-to-end causal logit lift `(base_tr - ctrl_tr)` STRICTLY on train split `[:vs]`!
                    mt_ind_tr = has_ind_tr & (pm_tr.detach().cpu().numpy().astype(bool) if pm_tr is not None else True)
                    if not mt_ind_tr.any():
                        mt_ind_tr = has_ind_tr
                    bi_m, ti_m = np.where(mt_ind_tr)
                    cop_m = x_tr[bi_m, s_star_tr[bi_m, ti_m]]
                    vm_m = (cop_m >= 0) & (cop_m < C)
                    causal_dl = _ctrl_logit_diff_tr(A_ctrl_tr, chs, bi_m[vm_m], ti_m[vm_m], cop_m[vm_m]) if vm_m.any() else 0.0
                    raw_w = abs(causal_dl) if (causal_dl > 0 if pol_tag == "copy" else causal_dl < 0) else (
                        abs(float(per_ch_dot[:, chs].sum(axis=1).mean())) / max(rho_out_tr, 1e-6)
                    )
                    w_ind_eff = float(_round_clean(raw_w))
                    if w_ind_eff < 0.05:
                        continue
                    cname = _slug_name(f"ind-{pol_tag}", [], decode_token, used_names)
                    u_ids = b_units[:8] + [f"L{l} OV {h}.{c}" for c in chs]
                    circuits.append(_CircuitEntry(
                        name=cname, kind="induction", expr=ex_ind, units=u_ids, layers=[l],
                        relp_score=float(scores["ov"][l, h, chs].sum()),
                        bank_dof=b_dof_ind,
                        expr_dof=e_dof_ind,
                        causal_kl=round(s_kl, 5), control_kl=round(c_kl, 5),
                        metrics={"ind_mass": round(ind_mass_tr, 3), "n_ov_channels": len(chs), "readout_polarity": pol_tag, "logit_weight": w_ind_eff},
                        is_hole=False, gloss=f"conditional induction {pol_tag} ({len(chs)}/{D} OV channels, w={w_ind_eff})",
                        layer=l, sublayer="btga", head=h,
                        notes=f"sub-head induction {pol_tag} ({len(chs)}/{D} OV chs, w={w_ind_eff}, c_kl={s_kl:.5f} vs ctrl={c_kl:.5f})",
                    ))
                    stream_exprs.append((cname, ex_ind, "induction", f"conditional induction ({pol_tag})"))
                    for bu in b_units:
                        lifted_unit_dof[bu] = 1
                    for c in chs:
                        claimed_ov.add((l, h, c))
                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = _ov_unit_dof(ly, h, c)
                    if C >= V:
                        if pol_tag == "copy":
                            combine_rules.append((["copy", cname, w_ind_eff], "induction copy"))
                        else:
                            combine_rules.append((["suppress", ["<>", cname, "'none"], ["out", cname], w_ind_eff], "induction suppress"))

        # --- 4a(ii). Sub-head Duplicate-Token Copy/Suppress OV Banks (fit strictly on [:vs], verify on [vs:]) ---
        dup_mass_tr = float((A_tr * dup_mask_tr).sum(axis=-1)[has_dup_tr].mean()) if (T >= 3 and has_dup_tr.any()) else 0.0
        if T >= 3 and dup_mass_tr >= 0.30 and has_dup_tr.any() and has_dup_va.any():
            b_i, t_i = np.where(has_dup_tr)
            dup_tok_tr = x_tr[b_i, t_i]
            valid_d = (dup_tok_tr >= 0) & (dup_tok_tr < C)
            copy_chs = []
            supp_chs = []
            per_ch_dot = np.zeros((0, D), dtype=np.float64)
            if valid_d.any():
                b_v, t_v, tok_v = b_i[valid_d], t_i[valid_d], dup_tok_tr[valid_d]
                u_dup = W_U_np[tok_v]
                Wo_h = ly.ov[h, :, 2].astype(np.float64)
                Wo_eff = (Wo_h @ rs_lenses.R_attn[l].T) if rs_lenses is not None else Wo_h
                per_ch_dot = ov_tr_h[b_v, t_v, :] * (u_dup @ Wo_eff.T)
                ch_mean = per_ch_dot.mean(axis=0)
                for c in range(D):
                    if (l, h, c) in claimed_ov:
                        continue
                    act_c = np.abs(per_ch_dot[:, c]) > 1e-5
                    if not act_c.any():
                        continue
                    pr_c = float((per_ch_dot[act_c, c] > 0).mean())
                    if ch_mean[c] > 1e-5 and pr_c >= 0.55:
                        copy_chs.append(c)
                    elif ch_mean[c] < -1e-5 and pr_c <= 0.45:
                        supp_chs.append(c)

            A_sym_va = _last_match_or_bos(dup_mask_va)
            ctrl_m_va = (prev2_va[:, :, None] == x_va[:, None, :]) & (prev2_va[:, :, None] >= 0) & tril_past
            ctrl_m_va[:, :, 0] = False
            A_ctrl_va = _last_match_or_bos(ctrl_m_va)
            ctrl_m_tr = (prev2_tr[:, :, None] == x_tr[:, None, :]) & (prev2_tr[:, :, None] >= 0) & tril_past
            ctrl_m_tr[:, :, 0] = False
            A_ctrl_tr = _last_match_or_bos(ctrl_m_tr)
            ker_op = "select" if dup_mass_tr >= 0.65 else "select~"
            if lst.pos_embed:
                ex_dup = ["fetch", [ker_op, ["where", ["and", ["=", "in", ["key", "in"]], ["<", ["key", "pos"], "pos"]], ["key", "pos"]]], "in", "'none"]
            elif lst.arch in ("hybrid", "bgdn"):
                ex_dup = ["fetch", [ker_op, ["where", ["=", "in", ["key", ["shift", 1, "in"]]], 1]], ["shift", 1, "in"], "'none"]
            else:
                ex_dup = ["fetch", [ker_op, ["where", ["=", "in", ["key", "in"]], 1]], "in", "'none"]
            e_dof_dup = shrdlu.expr_dof(ex_dup)

            for pol_tag, chs in (("copy", copy_chs), ("suppress", supp_chs)):
                if not chs:
                    continue
                b_dof_dup = sum(_ov_unit_dof(ly, h, c) for c in chs)
                if e_dof_dup >= b_dof_dup:
                    continue
                s_kl, c_kl = _patch_ch_route_val(A_sym_va, A_ctrl_va, chs, has_dup_va)
                if s_kl < 0.85 * c_kl and s_kl <= 0.50:
                    mt_dup_tr = has_dup_tr & (pm_tr.detach().cpu().numpy().astype(bool) if pm_tr is not None else True)
                    if not mt_dup_tr.any():
                        mt_dup_tr = has_dup_tr
                    bi_m, ti_m = np.where(mt_dup_tr)
                    dt_m = x_tr[bi_m, ti_m]
                    vm_m = (dt_m >= 0) & (dt_m < C)
                    causal_dl = _ctrl_logit_diff_tr(A_ctrl_tr, chs, bi_m[vm_m], ti_m[vm_m], dt_m[vm_m]) if vm_m.any() else 0.0
                    raw_w = abs(causal_dl) if (causal_dl > 0 if pol_tag == "copy" else causal_dl < 0) else (
                        abs(float(per_ch_dot[:, chs].sum(axis=1).mean())) / max(rho_out_tr, 1e-6)
                    )
                    w_dup_eff = float(_round_clean(raw_w))
                    if w_dup_eff < 0.05:
                        continue
                    cname = _slug_name(f"dup-{pol_tag}", [], decode_token, used_names)
                    u_ids = [f"L{l} OV {h}.{c}" for c in chs]
                    circuits.append(_CircuitEntry(
                        name=cname, kind="dup-copy", expr=ex_dup, units=u_ids, layers=[l],
                        relp_score=float(scores["ov"][l, h, chs].sum()),
                        bank_dof=b_dof_dup,
                        expr_dof=e_dof_dup,
                        causal_kl=round(s_kl, 5), control_kl=round(c_kl, 5),
                        metrics={"dup_mass": round(dup_mass_tr, 3), "n_ov_channels": len(chs), "readout_polarity": pol_tag, "logit_weight": w_dup_eff},
                        is_hole=False, gloss=f"duplicate-token {pol_tag} ({len(chs)}/{D} OV channels, w={w_dup_eff})",
                        layer=l, sublayer="btga", head=h,
                        notes=f"sub-head duplicate-token {pol_tag} ({len(chs)}/{D} OV chs, w={w_dup_eff}, c_kl={s_kl:.5f} vs ctrl={c_kl:.5f})",
                    ))
                    stream_exprs.append((cname, ex_dup, "dup-copy", f"duplicate-token ({pol_tag})"))
                    for c in chs:
                        claimed_ov.add((l, h, c))
                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = _ov_unit_dof(ly, h, c)
                    if C >= V:
                        if pol_tag == "copy":
                            combine_rules.append((["copy", cname, w_dup_eff], "duplicate copy"))
                        else:
                            combine_rules.append((["suppress", ["<>", cname, "'none"], ["out", cname], w_dup_eff], "duplicate suppress"))

    # --- 4b. Split-Q/K Steering Circuits `(Q_i --B_{h,ij}--> K_j -> OV)` via Centered Pair Credit + RelP Edges ---
    # Rank individual (l, h, qi, kj) wires across ALL bTGA layers by `lens.btga_pair_credits`,
    # linking Q_i and K_j to upstream representations in `stream_info` via Stage 1 RelP edges OR `tok`
    # and tracing downstream `route` edges to routed OV channels!
    attn_pair_cands: list[tuple[float, int, int, int, int, float, float]] = []
    for l, (rms_c, sgn_c) in btga_credits.items():
        ly = lst.layers[l]
        for h in range(ly.heads):
            pmag = rms_c[h]  # [D, D]
            c_max = float(pmag.max()) if pmag.size else 0.0
            if c_max <= 1e-4:
                continue
            k_pick = min(10, pmag.size)
            top_fi = np.argpartition(-pmag.reshape(-1), k_pick - 1)[:k_pick]
            for fi in top_fi.tolist():
                qi, kj = divmod(fi, ly.head_dim)
                cred = float(pmag[qi, kj])
                if cred >= max(0.05, 0.15 * c_max):
                    attn_pair_cands.append((cred, l, h, qi, kj, float(ly.B[h, qi, kj]), float(sgn_c[h, qi, kj])))
    attn_pair_cands.sort(key=lambda z: -z[0])

    def _resolve_qk_driver(
        unit_name: str,
        side: str,
        a_tr: np.ndarray,
        a_va: np.ndarray,
        *,
        layer_idx: int,
        w_vec: np.ndarray,
    ) -> dict[str, Any] | None:
        """Resolve a Q or K neuron's symbolic driver from Stage 1 RelP upstream reps, committed
        bridge-aligned reps (Detector C), OR selective `in` token sets."""
        # 1. Check real incoming RelP edges from lifted upstream representations in `stream_info`
        if in_edges_by_target and stream_info:
            src_sc: dict[str, float] = {}
            for e in in_edges_by_target.get(unit_name, ()):
                if str(e.get("side", "")) != side:
                    continue
                sn = unit_to_stream.get(str(e["source"]).rstrip("+-"))
                if sn and sn in stream_info:
                    src_sc[sn] = src_sc.get(sn, 0.0) + float(e["share"])
            a_f = a_tr.reshape(-1)
            an = float(np.linalg.norm(a_f)) + 1e-12
            for sn, esc in sorted(src_sc.items(), key=lambda kv: -kv[1]):
                si = stream_info[sn]
                sf = si["act_tr"].reshape(-1)
                corr_s = float(np.dot(a_f, sf) / (an * (float(np.linalg.norm(sf)) + 1e-12)))
                if corr_s >= 0.45:
                    mv = si["bool_va"]
                    if mv.any() and (~mv).any() and float(a_va[mv].mean()) > 2.0 * (float(np.mean(np.abs(a_va[~mv]))) + 1e-4):
                        _materialize_stream(sn)
                        return {"rep": sn, "expr": sn if si["kind"] == "bool" else [">", sn, 0.5], "toks": [], "mask_va": mv, "gloss": sn, "edge_share": esc}
        # 2. Check direct weight-space bridge alignment against committed upstream `seed_streams`!
        bm = _find_bridge_aligned_rep(layer_idx, "attn", w_vec.astype(np.float64), a_tr, a_va)
        if bm is not None:
            sn, cos_w = bm
            si = stream_info[sn]
            _materialize_stream(sn)
            return {"rep": sn, "expr": sn if si["kind"] == "bool" else [">", sn, 0.5], "toks": [], "mask_va": si["bool_va"], "gloss": sn, "edge_share": cos_w}
        # 3. Fall back to selective `in` concept set
        toks = _top_firing_tokens(a_tr, x_tr, max_tokens=5)
        if not toks:
            return None
        mv = _fast_isin(x_va, toks, isin_lut)
        if not (mv.any() and (~mv).any()):
            return None
        if float(a_va[mv].mean()) <= 2.2 * (float(np.mean(np.abs(a_va[~mv]))) + 1e-4):
            return None
        return {"rep": None, "expr": _in_set("in", toks), "toks": toks, "mask_va": mv, "gloss": _gloss_tokens(toks[:3], decode_token), "edge_share": 0.0}

    raw_pairs: list[dict[str, Any]] = []
    for cred, l, h, qi, kj, bval, sgn_cred in attn_pair_cands[: cfg.top_k_attn_pairs]:
        ly = lst.layers[l]
        q_l = _layer_act_cpu(l, "q")
        k_l = _layer_act_cpu(l, "k")
        qa_tr = q_l[:vs, :, h, qi].astype(np.float64)
        qa_va = q_l[vs:, :, h, qi].astype(np.float64)
        ka_tr = k_l[:vs, :, h, kj].astype(np.float64)
        ka_va = k_l[vs:, :, h, kj].astype(np.float64)
        q_drv = _resolve_qk_driver(f"L{l} Q {h}.{qi}", "q", qa_tr, qa_va, layer_idx=l, w_vec=ly.q[h, qi])
        k_drv = _resolve_qk_driver(f"L{l} K {h}.{kj}", "k", ka_tr, ka_va, layer_idx=l, w_vec=ly.k[h, kj])
        if q_drv is None or k_drv is None:
            continue
        ker_op = "select~" if (sgn_cred >= 0 if abs(sgn_cred) > 1e-6 else bval > 0) else "-select~"
        # Trace downstream `route` edges from `L{l} Q {h}.{qi}` to OV channels!
        routed_ovs = [
            str(e["target"]) for e in out_edges_by_source.get(f"L{l} Q {h}.{qi}", ())
            if str(e.get("side", "")) == "route" and float(e.get("share", 0.0)) >= 0.05
        ]
        raw_pairs.append({
            "cred": cred, "l": l, "h": h, "qi": qi, "kj": kj, "bval": bval, "sgn_cred": sgn_cred,
            "q_drv": q_drv, "k_drv": k_drv, "ker_op": ker_op, "routed_ovs": routed_ovs,
            "dof": _qk_pair_dof(ly, h, qi, kj),
        })

    used_rp: set[int] = set()
    for i, p0 in enumerate(raw_pairs):
        if i in used_rp:
            continue
        pgrp = [p0]
        used_rp.add(i)
        for j in range(i + 1, len(raw_pairs)):
            if j in used_rp:
                continue
            pj = raw_pairs[j]
            if pj["ker_op"] != p0["ker_op"]:
                continue
            q_same = (
                (p0["q_drv"]["rep"] is not None and p0["q_drv"]["rep"] == pj["q_drv"]["rep"])
                or (bool(p0["q_drv"]["toks"]) and bool(pj["q_drv"]["toks"]) and len(set(p0["q_drv"]["toks"]) & set(pj["q_drv"]["toks"])) / max(1, min(len(p0["q_drv"]["toks"]), len(pj["q_drv"]["toks"]))) >= 0.60)
            )
            k_same = (
                (p0["k_drv"]["rep"] is not None and p0["k_drv"]["rep"] == pj["k_drv"]["rep"])
                or (bool(p0["k_drv"]["toks"]) and bool(pj["k_drv"]["toks"]) and len(set(p0["k_drv"]["toks"]) & set(pj["k_drv"]["toks"])) / max(1, min(len(p0["k_drv"]["toks"]), len(pj["k_drv"]["toks"]))) >= 0.60)
            )
            if q_same and k_same:
                pgrp.append(pj)
                used_rp.add(j)

        if p0["q_drv"]["rep"] is not None:
            _materialize_stream(p0["q_drv"]["rep"])
            q_ex = p0["q_drv"]["expr"]
            q_merged: list[int] = []
            qm_va = p0["q_drv"]["mask_va"]
            q_gl = p0["q_drv"]["gloss"]
        else:
            q_merged = list(dict.fromkeys(t for p in pgrp for t in p["q_drv"]["toks"]))[:5]
            q_ex = _in_set("in", q_merged)
            qm_va = _fast_isin(x_va, q_merged, isin_lut)
            q_gl = _gloss_tokens(q_merged[:3], decode_token)

        if p0["k_drv"]["rep"] is not None:
            _materialize_stream(p0["k_drv"]["rep"])
            k_ex = p0["k_drv"]["expr"]
            k_merged: list[int] = []
            km_va = p0["k_drv"]["mask_va"]
            k_gl = p0["k_drv"]["gloss"]
        else:
            k_merged = list(dict.fromkeys(t for p in pgrp for t in p["k_drv"]["toks"]))[:5]
            k_ex = _in_set("in", k_merged)
            km_va = _fast_isin(x_va, k_merged, isin_lut)
            k_gl = _gloss_tokens(k_merged[:3], decode_token)

        has_k = (np.cumsum(km_va.astype(np.int32), axis=1) > 0) if lst.causal else np.broadcast_to(km_va.any(axis=1, keepdims=True), km_va.shape)
        pair_active = qm_va & has_k
        if not (pair_active.any() and (~pair_active).any()):
            continue
        pb_dict = {(p["l"], p["h"], p["qi"], p["kj"]): 0.0 for p in pgrp}
        kl_on, kl_off = _val_kl_on_off(pair_active, patch_B=pb_dict)
        if kl_on <= max(1e-6, 1.3 * kl_off):
            continue
        # Native split-Q/K `select~` with `(steer q-expr k-expr)`!
        ex = ["fetch", [p0["ker_op"], ["where", ["steer", q_ex, k_ex], 1]], "in", "'none"]
        b_dof = sum(p["dof"] for p in pgrp)
        e_dof = shrdlu.expr_dof(ex)
        if e_dof >= b_dof:
            continue
        slug_ids = (q_merged[:1] or []) + (k_merged[:1] or [])
        cname = _slug_name("steer", slug_ids, decode_token, used_names)
        gl = f"steer Q({q_gl}) -> K({k_gl})"
        u_ids: list[str] = []
        routed_ov_all = list(dict.fromkeys(u for p in pgrp for u in p["routed_ovs"]))
        for p in pgrp:
            for uid in (f"L{p['l']} Q {p['h']}.{p['qi']}", f"L{p['l']} K {p['h']}.{p['kj']}", f"L{p['l']} B {p['h']}.{p['qi']}->{p['kj']}"):
                if uid not in u_ids:
                    u_ids.append(uid)
            lifted_unit_dof[f"L{p['l']} QKPAIR {p['h']}.{p['qi']}->{p['kj']}"] = p["dof"]

        lyrs_p = sorted({p["l"] for p in pgrp})
        circuits.append(_CircuitEntry(
            name=cname, kind="attn-neuron", expr=ex,
            units=u_ids, layers=lyrs_p,
            relp_score=sum(float(scores["q"][p["l"], p["h"], p["qi"]] + scores["k"][p["l"], p["h"], p["kj"]]) for p in pgrp),
            bank_dof=b_dof, expr_dof=e_dof,
            ablate_kl=round(kl_on, 6), control_kl=round(kl_off, 6),
            metrics={
                "n_pairs": len(pgrp), "pair_credit": round(sum(p["cred"] for p in pgrp), 4),
                "signed_credit": round(sum(p["sgn_cred"] for p in pgrp), 4),
                "q_toks": q_merged, "k_toks": k_merged,
                "q_rep": p0["q_drv"]["rep"], "k_rep": p0["k_drv"]["rep"],
                "routed_ov_count": len(routed_ov_all),
            },
            is_hole=False, gloss=gl, layer=lyrs_p[0], sublayer="btga", head=p0["h"] if len({(p["l"], p["h"]) for p in pgrp}) == 1 else None,
            notes=f"split-Q/K steer circuit ({len(pgrp)} Q/K pairs, {len(routed_ov_all)} routed OVs, credit={sum(p['cred'] for p in pgrp):.3f}, kl_on={kl_on:.5f} vs off={kl_off:.5f}): {gl}",
        ))
        stream_exprs.append((cname, ex, "attn-neuron", gl))

    # --- Mechanism 3B: Richer bTGA Routing Lifter (`last-where`, category `select~`, `exists?`/`frac`) ---
    _lift_btga_routing_circuits(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        btga_credits=btga_credits,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, circuits=circuits, used_names=used_names,
        rho_out_tr=rho_out_tr, scan_all_band_units=scan_all_eff,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        s_read_batch_tensor=_s_read_batch_tensor, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
    )

    # =============================================================================================
    # FAMILY 5: Dual S/R-Lens MLP-Pole Circuits Across ALL Layers
    #   - Mechanism 3B (Pass 1): Genuine two-factor split `w_g`/`w_u` SwiGLU conjunctions & gated values
    #   - Early/mid `S->S` input-space MLP features (feed downstream layers via RelP edges!)
    #   - Topological `S->R` / `S->S+R` rules with hierarchical RelP edges (OV->MLP & MLP->MLP!)
    #   - Late `R->R` output-space draft refinement rules `(combine draft (suppress/boost ...))`!
    # =============================================================================================
    swiglu_p1 = _lift_split_swiglu_circuits(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, refine_rules=refine_rules,
        circuits=circuits, used_names=used_names, rho_out_tr=rho_out_tr,
        stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
        include_single_factor=False,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        layer_draft_top1=_layer_draft_top1,
        s_read_batch_tensor=_s_read_batch_tensor,
        s_write_dvec=_s_write_dvec, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
    )
    swiglu_p1_mlp: set[tuple[int, int]] = set()
    for ce_p1 in swiglu_p1:
        for u_p1 in ce_p1.units:
            pts_p1 = str(u_p1).rstrip("+-").split()
            if len(pts_p1) == 3 and pts_p1[0].startswith("L") and pts_p1[1] == "MLP":
                swiglu_p1_mlp.add((int(pts_p1[0][1:]), int(pts_p1[2])))

    null_temp_units: list[tuple[int, int, float]] = []
    mlp_s_feat_cands: list[dict[str, Any]] = []
    mlp_mono_cands: list[dict[str, Any]] = []
    mlp_r_refine_cands: list[dict[str, Any]] = []
    # Keep track of unlifted high-RelP MLP poles for Family 6 superposition resolution!
    superposed_mlp_pool: list[tuple[float, int, int, int]] = []  # (relp, l, m, sgn)

    # Pre-filter null-temp units and batch S-write / R-write (and optional S-read for ordered_families) per layer!
    mlp_live_items: list[tuple[float, int, int, np.ndarray]] = []
    mlp_by_layer: dict[int, list[int]] = {}
    mlp_rank_family5 = mlp_rank if not scan_all_eff else mlp_rank[: max(top_k_mlp_units, 192)]
    for sc, l, m in mlp_rank_family5:
        if (l, m) in swiglu_p1_mlp:
            continue
        ly = lst.layers[l]
        wd = ly.mlp[m, 2].astype(np.float64)
        wd_norm = float(np.linalg.norm(wd))
        if wd_norm <= 1e-6:
            continue
        # Check final-layer W_U-null-space / low-logit-variance norm-modulation (entropy/temperature) neurons!
        if l == L - 1 and wu_rms_col > 1e-10:
            proj_norm = math.sqrt(max(0.0, float(wd @ (G_U @ wd))))
            null_th = 0.42 if C > d else 0.14
            if proj_norm / (wu_rms_col * wd_norm) < null_th:
                null_temp_units.append((l, m, sc))
                continue
        mlp_live_items.append((sc, l, m, wd))
        mlp_by_layer.setdefault(l, []).append(m)

    mlp_s_sharp: dict[tuple[int, int], tuple[tuple[str, list[int], float, float], tuple[str, list[int], float, float]]] = {}
    mlp_r_sharp: dict[tuple[int, int], tuple[tuple[str, list[int], float, float], tuple[str, list[int], float, float]]] = {}
    mlp_s_vm: dict[tuple[int, int], tuple[float, list[np.ndarray]]] = {}
    for l_i, ms_l in mlp_by_layer.items():
        ly_i = lst.layers[l_i]
        W_d_l = ly_i.mlp[ms_l, 2].astype(np.float64)
        sw_t = _s_write_batch_tensor(l_i, "mlp", W_d_l)
        sw_sharp_l = _select_sharp_targets_batch(sw_t, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
        del sw_t
        rw_t = _r_write_batch_tensor(l_i, "mlp", W_d_l)
        rw_sharp_l = _select_sharp_targets_batch(rw_t, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
        del rw_t
        if ordered_families:
            sr_t = _s_read_batch_tensor(l_i, "mlp", (ly_i.mlp[ms_l, 0] + ly_i.mlp[ms_l, 1]).astype(np.float64))
            fam_stds, fam_mats = _extract_fam_slice_from_sr(sr_t)
            del sr_t
        else:
            fam_stds, fam_mats = None, None
        for idx_k, m_i in enumerate(ms_l):
            mlp_s_sharp[(l_i, m_i)] = sw_sharp_l[idx_k]
            mlp_r_sharp[(l_i, m_i)] = rw_sharp_l[idx_k]
            if fam_stds is not None and fam_mats is not None:
                mlp_s_vm[(l_i, m_i)] = (float(fam_stds[idx_k]), [fm[idx_k] for fm in fam_mats])

    for sc, l, m, wd in mlp_live_items:
        ly = lst.layers[l]
        act_all = _layer_act_cpu(l, "mlp")[:, :, m].astype(np.float64)
        act_tr, act_va = act_all[:vs], act_all[vs:]
        # --- Detector A (MLP): Ordered / Circular Value Manifold in S-space ---
        if ordered_families:
            sr_std_m, sr_fams_m = mlp_s_vm[(l, m)]
            vm_m = _detect_value_manifold(
                None,
                act_tr, act_va, x_tr, x_va, ordered_families, tlit_fn=_tlit,
                sr_std_override=sr_std_m, sr_fam_vals=sr_fams_m,
            )
            if vm_m is not None:
                m_va_vm = vm_m["mask_va"]
                if m_va_vm.any() and (~m_va_vm).any():
                    mu_m = torch.full((1, T), float(act_tr.mean()), device=dev, dtype=dt)
                    kl_on, kl_off = _val_kl_on_off(m_va_vm, ablate={f"L{l} MLP {m}": mu_m})
                    b_dof_vm = _mlp_unit_dof(ly, m)
                    e_dof_vm = shrdlu.expr_dof(vm_m["expr"])
                    if kl_on > max(1e-5, 1.3 * kl_off) and e_dof_vm < b_dof_vm:
                        cname = _slug_name(f"num-{vm_m['family']}", [], decode_token, used_names)
                        circuits.append(_CircuitEntry(
                            name=cname, kind=vm_m["kind"], expr=vm_m["expr"],
                            units=[f"L{l} MLP {m}"], layers=[l],
                            relp_score=sc, bank_dof=b_dof_vm, expr_dof=e_dof_vm,
                            ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                            metrics={"basis": "S->S", "family": vm_m["family"], "mode": vm_m["mode"], "weight_r2": vm_m["weight_r2"], "val_corr": vm_m["val_corr"]},
                            is_hole=False, gloss=vm_m["gloss"], layer=l, sublayer="mlp", head=None,
                            notes=f"[S->S] {vm_m['gloss']}",
                        ))
                        stream_exprs.append((cname, vm_m["expr"], vm_m["kind"], vm_m["gloss"]))
                        claimed_mlp.add((l, m))
                        lifted_unit_dof[f"L{l} MLP {m}"] = b_dof_vm
                        unit_to_stream[f"L{l} MLP {m}"] = cname
                        stream_info[cname] = {
                            "kind": "real", "act_tr": vm_m["sym_tr"], "act_va": vm_m["sym_va"],
                            "bool_tr": vm_m["mask_tr"], "bool_va": m_va_vm,
                            "gloss": vm_m["gloss"], "layer": l, "sublayer": "mlp",
                        }
                        continue
        # Bipolar SwiGLU pole-splitting: test BOTH + and - poles when secondary pole is substantial!
        p_max, n_max = float(act_tr.max()), float(abs(act_tr.min()))
        pole_signs = [1] if p_max >= n_max else [-1]
        if min(p_max, n_max) >= max(1.5, 0.35 * max(p_max, n_max)):
            pole_signs.append(-pole_signs[0])

        sw_m_pos, sw_m_neg = mlp_s_sharp[(l, m)]
        rw_m_pos, rw_m_neg = mlp_r_sharp[(l, m)]
        any_mono = False
        for sgn in pole_signs:
            a_tr_p, a_va_p = act_tr * sgn, act_va * sgn
            pol_s, tgt_s, ef_s, _ = sw_m_pos if sgn > 0 else sw_m_neg
            pol_r, tgt_r, ef_r, mean_r = rw_m_pos if sgn > 0 else rw_m_neg
            trig0 = _top_firing_tokens(a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)

            sel_tok_tr = 0.0
            if trig0:
                tm_tr = _fast_isin(x_tr, trig0, isin_lut)
                if tm_tr.any() and (~tm_tr).any():
                    sel_tok_tr = float(a_tr_p[tm_tr].mean()) / (float(np.mean(np.abs(a_tr_p[~tm_tr]))) + 1e-4)

            # --- 5a. Late `R->R` output-space draft refinement check (`l >= L // 2`) ---
            # Tests whether a late MLP pole reads the residual's draft output class `(argmax-vec draft)`
            # rather than the raw input token `tok` (strictly decided on `[:vs]`, verified on `[vs:]`!)
            is_r_refine = False
            if l >= max(1, L // 2) and pol_r != "none" and f"L{l} mlp" in base_run.resid:
                draft_all = _layer_draft_top1(l, "mlp")
                draft_tr, draft_va = draft_all[:vs], draft_all[vs:]
                r_trig = _top_firing_tokens(a_tr_p, draft_tr, max_tokens=cfg.max_set_tokens)
                if r_trig:
                    dm_tr = _fast_isin(draft_tr, r_trig, isin_lut)
                    if dm_tr.any() and (~dm_tr).any():
                        sel_draft_tr = float(a_tr_p[dm_tr].mean()) / (float(np.mean(np.abs(a_tr_p[~dm_tr]))) + 1e-4)
                        w_rd = _mlp_read_dir(l, m, sgn)
                        rr_vec = _r_read_proj(l, "mlp", w_rd)
                        sr_vec = _s_read_proj(l, "mlp", w_rd)
                        kk_r = min(max(4, len(r_trig) + 2), len(rr_vec))
                        rr_top = [int(i) for i in np.argpartition(-rr_vec, kk_r - 1)[:kk_r].tolist()]
                        r_read_hit = bool(set(r_trig) & set(rr_top))
                        rr_z = float((rr_vec.max() - rr_vec.mean()) / (rr_vec.std() + 1e-8))
                        sr_z = float((sr_vec.max() - sr_vec.mean()) / (sr_vec.std() + 1e-8))
                        # Classify as R->R if draft is strictly more selective than raw tok on `[:vs]`,
                        # OR if draft explains the pole with strictly fewer classes AND the pole's weight
                        # covector reads R-space (`r_read`) more sharply than S-space (`s_read`)!
                        prefers_draft = (
                            sel_draft_tr > max(2.5, 1.25 * sel_tok_tr)
                            or (
                                sel_draft_tr >= max(2.5, 0.90 * sel_tok_tr)
                                and len(r_trig) < len(trig0)
                                and r_read_hit
                                and rr_z > 1.2 * sr_z
                            )
                        )
                        if prefers_draft:
                            dm_va = _fast_isin(draft_va, r_trig, isin_lut)
                            if dm_va.any() and (~dm_va).any():
                                m_in_dva = float(a_va_p[dm_va].mean())
                                m_out_dva = float(np.mean(np.abs(a_va_p[~dm_va])))
                                if m_in_dva > 2.5 * (m_out_dva + 1e-4):
                                    mlp_r_refine_cands.append({
                                        "l": l, "m": m, "sgn": sgn, "sc": sc,
                                        "r_trig": r_trig, "pol_r": pol_r, "tgt_r": tgt_r, "ef_r": ef_r, "mean_r": mean_r,
                                        "pol_s": pol_s, "tgt_s": tgt_s, "ef_s": ef_s,
                                        "r_read_hit": r_read_hit,
                                        "sel_draft_tr": sel_draft_tr, "sel_tok_tr": sel_tok_tr,
                                        "act_tr": a_tr_p, "act_va": a_va_p, "wd": wd * sgn, "dof": _mlp_unit_dof(ly, m),
                                    })
                                    any_mono = True
                                    is_r_refine = True

            # --- 5b. Input-space / Feature MLP poles (`S->R`, `S->S+R`, and early `S->S`) ---
            # Weight-first spectral S-lens class fallback for sparse/monosemantic units (computed on-device)!
            if not is_r_refine and not trig0 and V >= 64:
                sr_m_t = _s_read_batch_tensor(l, "mlp", _mlp_read_dir(l, m, sgn)[None, :])
                spec_m = _spectral_s_read_tokens_batch(sr_m_t, max_tokens=min(12, cfg.max_set_tokens + 4))[0][0]
                if spec_m:
                    trig0 = spec_m
            if not is_r_refine and trig0:
                va_in = _fast_isin(x_va, trig0, isin_lut)
                if va_in.any() and (~va_in).any():
                    m_in_va = float(a_va_p[va_in].mean())
                    m_out_va = float(np.mean(np.abs(a_va_p[~va_in])))
                    if m_in_va > 2.8 * (m_out_va + 1e-4):
                        if pol_r != "none":
                            mlp_mono_cands.append({
                                "l": l, "m": m, "sgn": sgn, "sc": sc,
                                "trig": trig0, "pol_r": pol_r, "tgt_r": tgt_r, "ef_r": ef_r, "mean_r": mean_r,
                                "pol_s": pol_s, "tgt_s": tgt_s, "ef_s": ef_s,
                                "act_tr": a_tr_p, "act_va": a_va_p, "wd": wd * sgn, "dof": _mlp_unit_dof(ly, m),
                            })
                            any_mono = True
                        elif pol_s != "none" and l < L - 1:
                            mlp_s_feat_cands.append({
                                "l": l, "m": m, "sgn": sgn, "sc": sc,
                                "trig": trig0, "pol_s": pol_s, "tgt_s": tgt_s, "ef_s": ef_s,
                                "act_tr": a_tr_p, "act_va": a_va_p, "wd": wd * sgn, "dof": _mlp_unit_dof(ly, m),
                            })
                            any_mono = True
        if not any_mono:
            superposed_mlp_pool.append((sc, l, m, pole_signs[0]))

    # --- 5c. Lift early/mid `S->S` input-space MLP features first (so later layers can compose on them!) ---
    mlp_s_feat_cands.sort(key=lambda z: (z["l"], -z["sc"]))
    used_sf: set[int] = set()
    for i, s0 in enumerate(mlp_s_feat_cands):
        if i in used_sf:
            continue
        grp = [s0]
        used_sf.add(i)
        v0 = s0["act_tr"].reshape(-1)
        v0_n = np.linalg.norm(v0) + 1e-12
        for j in range(i + 1, len(mlp_s_feat_cands)):
            if j in used_sf:
                continue
            sj = mlp_s_feat_cands[j]
            if abs(sj["l"] - s0["l"]) > 2:
                continue
            vj = sj["act_tr"].reshape(-1)
            corr = float(np.dot(v0, vj) / (v0_n * (np.linalg.norm(vj) + 1e-12)))
            if corr >= 0.55:
                grp.append(sj)
                used_sf.add(j)

        trig_s: list[int] = []
        for g in grp:
            for t in g["trig"]:
                if t not in trig_s:
                    trig_s.append(t)
        trig_s = trig_s[: cfg.max_set_tokens]
        va_in = _fast_isin(x_va, trig_s, isin_lut)
        if not (va_in.any() and (~va_in).any()):
            continue
        tr_in_s = _fast_isin(x_tr, trig_s, isin_lut)
        ab_grp = {}
        for g in grp:
            mt = _layer_act_cpu(g["l"], "mlp")[:vs, :, g["m"]]
            ov_f = float(mt[~tr_in_s].mean()) if (~tr_in_s).any() else float(mt.mean())
            ab_grp[f"L{g['l']} MLP {g['m']}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
        kl_on, kl_off = _val_kl_on_off(va_in, ablate=ab_grp)
        if kl_on <= max(1e-5, 1.3 * kl_off):
            continue
        ex = _in_set("in", trig_s)
        b_dof = sum(g["dof"] for g in grp)
        e_dof = shrdlu.expr_dof(ex)
        if e_dof >= b_dof:
            continue
        cname = _slug_name("feat", trig_s, decode_token, used_names)
        gl = f"{_gloss_tokens(trig_s[:4], decode_token)} -> S({_gloss_tokens(s0['tgt_s'][:3], decode_token)})"
        u_ids = [f"L{g['l']} MLP {g['m']}{'+' if g['sgn'] > 0 else '-'}" for g in grp]
        lyrs = sorted({g["l"] for g in grp})
        circuits.append(_CircuitEntry(
            name=cname, kind="mlp-feature", expr=ex, units=u_ids, layers=lyrs,
            relp_score=sum(g["sc"] for g in grp), bank_dof=b_dof, expr_dof=e_dof,
            ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
            metrics={"basis": "S->S", "n_units": len(grp), "s_out": s0["tgt_s"][:5], "s_energy": round(s0["ef_s"], 3), "trig": trig_s},
            is_hole=False, gloss=gl, layer=lyrs[0], sublayer="mlp", head=None,
            notes=f"[S->S] input-space MLP feature ({len(grp)} poles): {gl}",
        ))
        stream_exprs.append((cname, ex, "mlp-feature", gl))
        grp_a_tr = np.mean([g["act_tr"] for g in grp], axis=0)
        grp_a_va = np.mean([g["act_va"] for g in grp], axis=0)
        stream_info[cname] = {
            "kind": "bool", "act_tr": grp_a_tr, "act_va": grp_a_va,
            "bool_tr": tr_in_s, "bool_va": va_in, "gloss": gl,
        }
        for g in grp:
            claimed_mlp.add((g["l"], g["m"]))
            lifted_unit_dof[f"L{g['l']} MLP {g['m']}"] = g["dof"]
            unit_to_stream[f"L{g['l']} MLP {g['m']}"] = cname

    # --- 5d. Group & lift `S->R` / `S->S+R` MLP rules in TOPOLOGICAL layer order (enabling MLP->MLP composition!) ---
    mlp_mono_cands.sort(key=lambda z: (z["l"], -z["sc"]))
    used_mc: set[int] = set()
    for i, m0 in enumerate(mlp_mono_cands):
        if i in used_mc:
            continue
        grp = [m0]
        used_mc.add(i)
        v0 = m0["act_tr"].reshape(-1)
        v0_n = np.linalg.norm(v0) + 1e-12
        for j in range(i + 1, len(mlp_mono_cands)):
            if j in used_mc:
                continue
            mj = mlp_mono_cands[j]
            vj = mj["act_tr"].reshape(-1)
            corr = float(np.dot(v0, vj) / (v0_n * (np.linalg.norm(vj) + 1e-12)))
            tgt_ov = len(set(m0["tgt_r"]) & set(mj["tgt_r"])) / max(1, min(len(m0["tgt_r"]), len(mj["tgt_r"])))
            if corr >= 0.55 or (abs(m0["l"] - mj["l"]) <= 2 and tgt_ov >= 0.50 and len(set(m0["trig"]) & set(mj["trig"])) >= 1):
                grp.append(mj)
                used_mc.add(j)

        trig_m: list[int] = []
        for g in grp:
            for t in g["trig"]:
                if t not in trig_m:
                    trig_m.append(t)
        trig_m = trig_m[: cfg.max_set_tokens]
        va_in = _fast_isin(x_va, trig_m, isin_lut)
        if not (va_in.any() and (~va_in).any()):
            continue
        tr_in_m = _fast_isin(x_tr, trig_m, isin_lut)
        ab_grp = {}
        for g in grp:
            mt = _layer_act_cpu(g["l"], "mlp")[:vs, :, g["m"]]
            ov_f = float(mt[~tr_in_m].mean()) if (~tr_in_m).any() else float(mt.mean())
            ab_grp[f"L{g['l']} MLP {g['m']}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
        lg_ab = _val_logits(ablate=ab_grp, return_hidden=_use_hidden_kl)
        if _use_hidden_kl:
            assert base_ent_val is not None and base_expw_val is not None
            kl_on, kl_off = _kl_on_off_masked_hidden(base_ent_val, base_expw_val, lg_ab, W_U_dt, va_in)
        else:
            kl_on, kl_off = _kl_on_off_masked(base_logits_val, lg_ab, va_in, base_lse=base_lse_val)
        if kl_on <= max(1e-5, 1.3 * kl_off):
            continue

        w_s_sum = np.zeros(d, dtype=np.float64)
        w_r_sum = np.zeros(d, dtype=np.float64)
        for g in grp:
            a_sc = float(g["act_tr"][tr_in_m].mean())
            w_s_sum += a_sc * _s_write_dvec(g["l"], "mlp", g["wd"])
            w_r_sum += a_sc * _r_write_dvec(g["l"], "mlp", g["wd"])
        pol_sg, tgt_sg, ef_sg, _ = _sharp_from_dvec(W_E_dt, w_s_sum, max_targets=6)
        pol_g, tgt_g, ef_g, mean_g = _sharp_from_dvec(W_U_dt, w_r_sum, max_targets=6)
        if pol_g == "none" or not tgt_g:
            continue
        w_eff = _round_clean(abs(mean_g / max(rho_out_tr, 1e-6)))
        if float(w_eff) <= 0.05:
            continue
        m_basis = _classify_basis(False, pol_sg, pol_g)

        # Hierarchical real RelP-edge circuit composition (`unit_graph.trace_listing`: OV->MLP & early-MLP->late-MLP)!
        composed_src: str | None = None
        composed_edge_sc: float = 0.0
        cond_ex: Any = _in_set("in", trig_m)
        if in_edges_by_target and stream_info:
            best_src_sc: dict[str, float] = {}
            for g in grp:
                dst_nm = f"L{g['l']} MLP {g['m']}"
                for e in in_edges_by_target.get(dst_nm, ()):
                    s_nm = unit_to_stream.get(str(e["source"]))
                    if s_nm is not None and s_nm in stream_info:
                        best_src_sc[s_nm] = best_src_sc.get(s_nm, 0.0) + float(e["share"])
            if best_src_sc:
                grp_a_tr = np.mean([g["act_tr"] for g in grp], axis=0).reshape(-1)
                gn_tr = float(np.linalg.norm(grp_a_tr)) + 1e-12
                for s_nm, esc in sorted(best_src_sc.items(), key=lambda kv: -kv[1]):
                    si = stream_info[s_nm]
                    sa_tr = si["act_tr"].reshape(-1)
                    corr_s = float(np.dot(grp_a_tr, sa_tr) / (gn_tr * (float(np.linalg.norm(sa_tr)) + 1e-12)))
                    if corr_s >= 0.45:
                        sv_va = si["bool_va"]
                        if sv_va.any() and (~sv_va).any():
                            if _use_hidden_kl:
                                assert base_ent_val is not None and base_expw_val is not None
                                kl_s_on, kl_s_off = _kl_on_off_masked_hidden(base_ent_val, base_expw_val, lg_ab, W_U_dt, sv_va)
                            else:
                                kl_s_on, kl_s_off = _kl_on_off_masked(base_logits_val, lg_ab, sv_va, base_lse=base_lse_val)
                            if kl_s_on > max(1e-5, 1.3 * kl_s_off):
                                _materialize_stream(s_nm)
                                composed_src = s_nm
                                composed_edge_sc = esc
                                cond_ex = s_nm if si["kind"] == "bool" else [">", s_nm, 0.5]
                                break
        # Also check direct weight-space bridge alignment against committed upstream `seed_streams`!
        if composed_src is None and stream_info:
            g0 = grp[0]
            w_rd_g = _mlp_read_dir(g0["l"], g0["m"], g0["sgn"])
            grp_a_tr = np.mean([g["act_tr"] for g in grp], axis=0)
            grp_a_va = np.mean([g["act_va"] for g in grp], axis=0)
            bm_m = _find_bridge_aligned_rep(g0["l"], "mlp", w_rd_g, grp_a_tr, grp_a_va)
            if bm_m is not None:
                s_nm, cos_w = bm_m
                si = stream_info[s_nm]
                sv_va = si["bool_va"]
                if sv_va.any() and (~sv_va).any():
                    if _use_hidden_kl:
                        assert base_ent_val is not None and base_expw_val is not None
                        kl_s_on, kl_s_off = _kl_on_off_masked_hidden(base_ent_val, base_expw_val, lg_ab, W_U_dt, sv_va)
                    else:
                        kl_s_on, kl_s_off = _kl_on_off_masked(base_logits_val, lg_ab, sv_va, base_lse=base_lse_val)
                    if kl_s_on > max(1e-5, 1.3 * kl_s_off):
                        _materialize_stream(s_nm)
                        composed_src = s_nm
                        composed_edge_sc = cos_w
                        cond_ex = s_nm if si["kind"] == "bool" else [">", s_nm, 0.5]

        rule = [pol_g, cond_ex, _out_tgt(tgt_g), w_eff]
        b_dof = sum(g["dof"] for g in grp)
        e_dof = shrdlu.expr_dof(rule)
        if e_dof >= b_dof:
            continue
        cname = _slug_name("rule", [trig_m[0], tgt_g[0]], decode_token, used_names)
        if composed_src is not None:
            gl = f"{composed_src} => {pol_g} {_gloss_tokens(tgt_g[:4], decode_token)} (via RelP edge {composed_edge_sc:.2f})"
        else:
            gl = f"{_gloss_tokens(trig_m[:4], decode_token)} => {pol_g} {_gloss_tokens(tgt_g[:4], decode_token)}"
        u_ids = [f"L{g['l']} MLP {g['m']}{'+' if g['sgn'] > 0 else '-'}" for g in grp]
        lyrs = sorted({g["l"] for g in grp})
        meta_m: dict[str, Any] = {
            "basis": m_basis, "n_units": len(grp),
            "s_out": tgt_sg[:4], "s_energy": round(ef_sg, 3),
            "r_energy": round(ef_g, 3), "trig": trig_m, "targets": tgt_g,
        }
        if composed_src is not None:
            meta_m["composed_from"] = composed_src
            meta_m["edge_score"] = round(composed_edge_sc, 3)
        circuits.append(_CircuitEntry(
            name=cname, kind="mlp-rule", expr=rule, units=u_ids, layers=lyrs,
            relp_score=sum(g["sc"] for g in grp), bank_dof=b_dof, expr_dof=e_dof,
            ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
            metrics=meta_m,
            is_hole=False, gloss=gl, layer=lyrs[0], sublayer="mlp", head=None,
            notes=f"[{m_basis}] {'composed ' if composed_src else 'monosemantic '}MLP {pol_g} circuit ({len(grp)} poles): {gl}",
        ))
        combine_rules.append((rule, gl))
        # Register earlier-layer MLP rules lazily so later-layer MLPs can compose on them via RelP edges!
        lazy_nm: str | None = None
        if max(lyrs) < L - 1 and composed_src is None:
            lazy_nm = _slug_name("feat", trig_m, decode_token, used_names)
            lazy_streams[lazy_nm] = (_in_set("in", trig_m), "mlp-feature", _gloss_tokens(trig_m[:4], decode_token))
            stream_info[lazy_nm] = {
                "kind": "bool",
                "act_tr": np.mean([g["act_tr"] for g in grp], axis=0),
                "act_va": np.mean([g["act_va"] for g in grp], axis=0),
                "bool_tr": tr_in_m, "bool_va": va_in,
                "gloss": _gloss_tokens(trig_m[:4], decode_token),
            }
        for g in grp:
            claimed_mlp.add((g["l"], g["m"]))
            lifted_unit_dof[f"L{g['l']} MLP {g['m']}"] = g["dof"]
            if lazy_nm is not None:
                unit_to_stream[f"L{g['l']} MLP {g['m']}"] = lazy_nm

    # --- 5e. Group & causally verify late `R->R` output-space draft refinement circuits! ---
    mlp_r_refine_cands.sort(key=lambda z: (z["l"], -z["sc"]))
    used_rr: set[int] = set()
    for i, r0 in enumerate(mlp_r_refine_cands):
        if i in used_rr:
            continue
        grp = [r0]
        used_rr.add(i)
        v0 = r0["act_tr"].reshape(-1)
        v0_n = np.linalg.norm(v0) + 1e-12
        for j in range(i + 1, len(mlp_r_refine_cands)):
            if j in used_rr:
                continue
            rj = mlp_r_refine_cands[j]
            vj = rj["act_tr"].reshape(-1)
            corr = float(np.dot(v0, vj) / (v0_n * (np.linalg.norm(vj) + 1e-12)))
            tgt_ov = len(set(r0["tgt_r"]) & set(rj["tgt_r"])) / max(1, min(len(r0["tgt_r"]), len(rj["tgt_r"])))
            if corr >= 0.55 or (tgt_ov >= 0.50 and len(set(r0["r_trig"]) & set(rj["r_trig"])) >= 1):
                grp.append(rj)
                used_rr.add(j)

        r_trig_m: list[int] = []
        for g in grp:
            for t in g["r_trig"]:
                if t not in r_trig_m:
                    r_trig_m.append(t)
        r_trig_m = r_trig_m[: cfg.max_set_tokens]
        # Verify on held-out draft prediction entering the group's earliest layer!
        l_ref = min(g["l"] for g in grp)
        draft_ref = _layer_draft_top1(l_ref, "mlp")
        draft_ref_tr, draft_ref_va = draft_ref[:vs], draft_ref[vs:]
        va_in = _fast_isin(draft_ref_va, r_trig_m, isin_lut)
        if not (va_in.any() and (~va_in).any()):
            continue
        tr_in = _fast_isin(draft_ref_tr, r_trig_m, isin_lut)
        if not tr_in.any():
            continue
        ab_grp = {}
        for g in grp:
            mt = _layer_act_cpu(g["l"], "mlp")[:vs, :, g["m"]]
            ov_f = float(mt[~tr_in].mean()) if (~tr_in).any() else float(mt.mean())
            ab_grp[f"L{g['l']} MLP {g['m']}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
        kl_on, kl_off = _val_kl_on_off(va_in, ablate=ab_grp)
        if kl_on <= max(1e-5, 1.3 * kl_off):
            continue
        w_s_sum = np.zeros(d, dtype=np.float64)
        w_r_sum = np.zeros(d, dtype=np.float64)
        for g in grp:
            a_sc = float(g["act_tr"][tr_in].mean())
            w_s_sum += a_sc * _s_write_dvec(g["l"], "mlp", g["wd"])
            w_r_sum += a_sc * _r_write_dvec(g["l"], "mlp", g["wd"])
        pol_sg, tgt_sg, ef_sg, _ = _sharp_from_dvec(W_E_dt, w_s_sum, max_targets=6)
        pol_g, tgt_g, ef_g, mean_g = _sharp_from_dvec(W_U_dt, w_r_sum, max_targets=6)
        if pol_g == "none" or not tgt_g:
            continue
        w_eff = _round_clean(abs(mean_g / max(rho_out_tr, 1e-6)))
        if float(w_eff) <= 0.05:
            continue
        r_basis = _classify_basis(True, pol_sg, pol_g)
        cond_r = _in_set("out", r_trig_m)
        rule = [pol_g, cond_r, _out_tgt(tgt_g), w_eff]
        b_dof = sum(g["dof"] for g in grp)
        e_dof = shrdlu.expr_dof(rule)
        if e_dof >= b_dof:
            continue
        cname = _slug_name("refine", [r_trig_m[0], tgt_g[0]], decode_token, used_names)
        gl = f"draft({_gloss_tokens(r_trig_m[:4], decode_token)}) => {pol_g} {_gloss_tokens(tgt_g[:4], decode_token)}"
        u_ids = [f"L{g['l']} MLP {g['m']}{'+' if g['sgn'] > 0 else '-'}" for g in grp]
        lyrs = sorted({g["l"] for g in grp})
        circuits.append(_CircuitEntry(
            name=cname, kind="r-refine", expr=rule, units=u_ids, layers=lyrs,
            relp_score=sum(g["sc"] for g in grp), bank_dof=b_dof, expr_dof=e_dof,
            ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
            metrics={
                "basis": r_basis, "n_units": len(grp),
                "draft_trig": r_trig_m, "targets": tgt_g, "r_energy": round(ef_g, 3),
                "r_read_hit": any(g["r_read_hit"] for g in grp),
                "sel_draft_tr": round(float(np.mean([g["sel_draft_tr"] for g in grp])), 2),
                "sel_tok_tr": round(float(np.mean([g["sel_tok_tr"] for g in grp])), 2),
            },
            is_hole=False, gloss=gl, layer=lyrs[0], sublayer="mlp", head=None,
            notes=f"[{r_basis}] output-space draft refinement ({len(grp)} poles): {gl}",
        ))
        refine_rules.append((rule, gl))
        for g in grp:
            claimed_mlp.add((g["l"], g["m"]))
            lifted_unit_dof[f"L{g['l']} MLP {g['m']}"] = g["dof"]

    # --- Mechanism 5: Full Late-Layer Batched R-Lens Draft Refinement (MLP + OV, recruited) ---
    _lift_rlens_draft_refinement(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof,
        stream_info=stream_info, refine_rules=refine_rules,
        circuits=circuits, used_names=used_names, rho_out_tr=rho_out_tr,
        stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        layer_draft_top1=_layer_draft_top1,
        s_read_batch_tensor=_s_read_batch_tensor, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
    )

    # --- Mechanism 3B (Pass 2): Bulk Single-Factor & R-Lens SwiGLU Sweep Across ALL Live MLPs ---
    _lift_split_swiglu_circuits(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, W_U_dt=W_U_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        combine_rules=combine_rules, refine_rules=refine_rules,
        circuits=circuits, used_names=used_names, rho_out_tr=rho_out_tr,
        stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
        include_single_factor=True,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        layer_draft_top1=_layer_draft_top1,
        s_read_batch_tensor=_s_read_batch_tensor,
        s_write_dvec=_s_write_dvec, r_write_dvec=_r_write_dvec,
        materialize_stream=_materialize_stream,
    )

    # --- Mechanism 1: Multi-Branch Polysemantic Unit Splitting (unclaimed high-kurtosis MLP & OV) ---
    _lift_polysemantic_branches(
        lst, base_run, x_tr, x_va,
        dev=dev, dt=dt, cfg=cfg, scores=scores,
        W_E_dt=W_E_dt, rs_lenses=rs_lenses,
        layer_range=(l_lo, l_hi),
        claimed_ov=claimed_ov, claimed_mlp=claimed_mlp,
        lifted_unit_dof=lifted_unit_dof, unit_to_stream=unit_to_stream,
        stream_info=stream_info, stream_exprs=stream_exprs,
        circuits=circuits, used_names=used_names,
        stream_stats=stream_stats, scan_all_band_units=scan_all_eff,
        decode_token=decode_token, encode_token=encode_token, use_str_lits=use_str_lits,
        val_kl_on_off=_val_kl_on_off, layer_act_cpu=_layer_act_cpu,
        s_read_batch_tensor=_s_read_batch_tensor,
        materialize_stream=_materialize_stream,
    )


    # =============================================================================================
    # FAMILY 5f: Blind / Readout-Null Steering Representations (task-circuits-experiment blind_subspace)
    #   Lifts unclaimed high-RelP MLP/OV units whose R-lens and S-lens writes are weak, but whose
    #   real outgoing RelP edges steer downstream Q/K/ALPHA/BETA routing!
    # =============================================================================================
    if out_edges_by_source:
        steer_sides = {"q", "k", "a", "b"}
        blind_cands: list[dict[str, Any]] = []
        for sc, l, m, sgn in superposed_mlp_pool[:96]:
            if (l, m) in claimed_mlp or l >= L - 1:
                continue
            unm = f"L{l} MLP {m}"
            out_st = [e for e in out_edges_by_source.get(unm, ()) if str(e.get("side", "")) in steer_sides]
            steer_sh = sum(float(e.get("share", 0.0)) for e in out_st)
            if steer_sh < 0.08:
                continue
            ly = lst.layers[l]
            a_all = _layer_act_cpu(l, "mlp")[:, :, m].astype(np.float64)
            a_tr_p, a_va_p = a_all[:vs] * sgn, a_all[vs:] * sgn
            trig_b = _top_firing_tokens(a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)
            if not trig_b:
                continue
            va_b = _fast_isin(x_va, trig_b, isin_lut)
            if not (va_b.any() and (~va_b).any()):
                continue
            if float(a_va_p[va_b].mean()) <= 2.4 * (float(np.mean(np.abs(a_va_p[~va_b]))) + 1e-4):
                continue
            blind_cands.append({
                "kind": "mlp", "l": l, "h": 0, "idx": m, "sgn": sgn, "sc": sc,
                "steer_share": steer_sh, "n_steer": len(out_st), "trig": trig_b,
                "act_tr": a_tr_p, "act_va": a_va_p, "dof": _mlp_unit_dof(ly, m),
            })
        for sc, l, h, c, mx in sel_ov_units[:64]:
            if (l, h, c) in claimed_ov or l >= L - 1:
                continue
            unm = f"L{l} OV {h}.{c}"
            out_st = [e for e in out_edges_by_source.get(unm, ()) if str(e.get("side", "")) in steer_sides]
            steer_sh = sum(float(e.get("share", 0.0)) for e in out_st)
            if steer_sh < 0.08:
                continue
            ly = lst.layers[l]
            u = h * ly.head_dim + c
            a_all = _layer_act_cpu(l, "ov")[:, :, u].astype(np.float64)
            sgn = 1 if float(a_all[:vs].max()) >= float(abs(a_all[:vs].min())) else -1
            a_tr_p, a_va_p = a_all[:vs] * sgn, a_all[vs:] * sgn
            trig_b = _top_firing_tokens(a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)
            if not trig_b:
                continue
            va_b = _fast_isin(x_va, trig_b, isin_lut)
            if not (va_b.any() and (~va_b).any()):
                continue
            if float(a_va_p[va_b].mean()) <= 2.4 * (float(np.mean(np.abs(a_va_p[~va_b]))) + 1e-4):
                continue
            blind_cands.append({
                "kind": "ov", "l": l, "h": h, "idx": c, "sgn": sgn, "sc": sc,
                "steer_share": steer_sh, "n_steer": len(out_st), "trig": trig_b,
                "act_tr": a_tr_p, "act_va": a_va_p, "dof": _ov_unit_dof(ly, h, c),
            })

        blind_cands.sort(key=lambda z: -z["steer_share"])
        used_bl: set[int] = set()
        for i, b0 in enumerate(blind_cands):
            if i in used_bl:
                continue
            grp = [b0]
            used_bl.add(i)
            v0 = b0["act_tr"].reshape(-1)
            v0_n = float(np.linalg.norm(v0)) + 1e-12
            for j in range(i + 1, len(blind_cands)):
                if j in used_bl:
                    continue
                bj = blind_cands[j]
                if abs(bj["l"] - b0["l"]) > 2:
                    continue
                vj = bj["act_tr"].reshape(-1)
                if float(np.dot(v0, vj) / (v0_n * (float(np.linalg.norm(vj)) + 1e-12))) >= 0.55:
                    grp.append(bj)
                    used_bl.add(j)

            trig_m = list(dict.fromkeys(t for g in grp for t in g["trig"]))[: cfg.max_set_tokens]
            tr_in_b = _fast_isin(x_tr, trig_m, isin_lut)
            va_in_b = _fast_isin(x_va, trig_m, isin_lut)
            if not (tr_in_b.any() and va_in_b.any() and (~va_in_b).any()):
                continue
            ab_bl: dict[str, torch.Tensor] = {}
            u_ids_bl: list[str] = []
            for g in grp:
                if g["kind"] == "mlp":
                    mt = _layer_act_cpu(g["l"], "mlp")[:vs, :, g["idx"]]
                    ov_f = float(mt[~tr_in_b].mean()) if (~tr_in_b).any() else float(mt.mean())
                    ab_bl[f"L{g['l']} MLP {g['idx']}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
                    u_ids_bl.append(f"L{g['l']} MLP {g['idx']}{'+' if g['sgn'] > 0 else '-'}")
                else:
                    u_fl = g["h"] * lst.layers[g["l"]].head_dim + g["idx"]
                    ot = _layer_act_cpu(g["l"], "ov")[:vs, :, u_fl]
                    ov_f = float(ot[~tr_in_b].mean()) if (~tr_in_b).any() else float(ot.mean())
                    ab_bl[f"L{g['l']} OV {g['h']}.{g['idx']}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
                    u_ids_bl.append(f"L{g['l']} OV {g['h']}.{g['idx']}{'+' if g['sgn'] > 0 else '-'}")
            kl_on, kl_off = _val_kl_on_off(va_in_b, ablate=ab_bl)
            if kl_on <= max(1e-5, 1.3 * kl_off):
                continue
            ex_bl = _in_set("in", trig_m)
            b_dof_bl = sum(g["dof"] for g in grp)
            e_dof_bl = shrdlu.expr_dof(ex_bl)
            if e_dof_bl >= b_dof_bl:
                continue
            cname = _slug_name("rep", trig_m, decode_token, used_names)
            gl = f"blind-steer({_gloss_tokens(trig_m[:4], decode_token)}, out_steer={sum(g['steer_share'] for g in grp):.2f})"
            lyrs_b = sorted({g["l"] for g in grp})
            circuits.append(_CircuitEntry(
                name=cname, kind="blind-rep", expr=ex_bl, units=u_ids_bl, layers=lyrs_b,
                relp_score=sum(g["sc"] for g in grp), bank_dof=b_dof_bl, expr_dof=e_dof_bl,
                ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                metrics={
                    "basis": "S->blind(steer)", "n_units": len(grp),
                    "steer_share": round(sum(g["steer_share"] for g in grp), 3),
                    "trig": trig_m,
                },
                is_hole=False, gloss=gl, layer=lyrs_b[0], sublayer="blind", head=None,
                notes=f"[S->blind(steer)] readout-null steering representation ({len(grp)} units): {gl}",
            ))
            stream_exprs.append((cname, ex_bl, "blind-rep", gl))
            grp_a_tr = np.mean([g["act_tr"] for g in grp], axis=0)
            grp_a_va = np.mean([g["act_va"] for g in grp], axis=0)
            _record_bos_ratio(cname, grp_a_tr)
            stream_info[cname] = {
                "kind": "bool", "act_tr": grp_a_tr, "act_va": grp_a_va,
                "bool_tr": tr_in_b, "bool_va": va_in_b, "gloss": gl,
            }
            for g in grp:
                if g["kind"] == "mlp":
                    claimed_mlp.add((g["l"], g["idx"]))
                    lifted_unit_dof[f"L{g['l']} MLP {g['idx']}"] = g["dof"]
                    unit_to_stream[f"L{g['l']} MLP {g['idx']}"] = cname
                else:
                    claimed_ov.add((g["l"], g["h"], g["idx"]))
                    lifted_unit_dof[f"L{g['l']} OV {g['h']}.{g['idx']}"] = g["dof"]
                    unit_to_stream[f"L{g['l']} OV {g['h']}.{g['idx']}"] = cname

    # =============================================================================================
    # FAMILY 6: Iterative-Peeling Superposition-Resolved Cooperative Circuits!
    #   Runs up to 2 peeling rounds over unclaimed superposed MLP + OV poles, testing BOTH
    #   token-conditioned AND upstream-representation-conditioned cooperative banks!
    # =============================================================================================
    if cfg.top_k_coop_contexts > 0 and superposed_mlp_pool:
        p_scale_c = float(C / d) if (d > 0 and C > d) else 1.0
        coop_found = 0
        used_coop_conds: set[str] = set()
        for peel_round in range(2):
            if coop_found >= cfg.top_k_coop_contexts:
                break
            pool_units: list[tuple[str, int, int, int, int, np.ndarray, np.ndarray, np.ndarray, int]] = []
            for _, l, m, sgn in superposed_mlp_pool[:96]:
                if (l, m) in claimed_mlp:
                    continue
                ly = lst.layers[l]
                a_all = _layer_act_cpu(l, "mlp")[:, :, m].astype(np.float64)
                pool_units.append(("mlp", l, 0, m, sgn, a_all[:vs] * sgn, a_all[vs:] * sgn, (ly.mlp[m, 2] * sgn).astype(np.float64), _mlp_unit_dof(ly, m)))
            for _, l, h, c, mx in sel_ov_units[:64]:
                if (l, h, c) in claimed_ov:
                    continue
                ly = lst.layers[l]
                u = h * ly.head_dim + c
                a_all = _layer_act_cpu(l, "ov")[:, :, u].astype(np.float64)
                sgn = 1 if float(a_all[:vs].max()) >= float(abs(a_all[:vs].min())) else -1
                pool_units.append(("ov", l, h, c, sgn, a_all[:vs] * sgn, a_all[vs:] * sgn, (ly.ov[h, c, 2] * sgn).astype(np.float64), _ov_unit_dof(ly, h, c)))

            if len(pool_units) < 3:
                break

            # Build candidate conditions STRICTLY on train split `[:vs]`:
            #   Round 0: frequent input tokens `tok = tid`
            #   Round 1: lifted upstream representations in `stream_info` (enabling representation -> superposed bank!)
            coop_conds: list[tuple[str, Any, np.ndarray, np.ndarray, list[int], str]] = []
            if peel_round == 0:
                if pm_tr is not None:
                    pm_tr_np = pm_tr.detach().cpu().numpy().astype(bool)
                    cand_x = x_tr[pm_tr_np] if pm_tr_np.any() else x_tr.reshape(-1)
                else:
                    cand_x = x_tr.reshape(-1)
                u_toks, u_cnts = np.unique(cand_x, return_counts=True)
                cand_toks = [
                    int(t) for t, c in sorted(zip(u_toks.tolist(), u_cnts.tolist()), key=lambda z: -z[1])
                    if c >= 2
                ][: max(32, cfg.top_k_coop_contexts * 4)]
                for tid in cand_toks:
                    coop_conds.append((f"tok:{tid}", ["=", "in", _tlit(tid)], x_tr == tid, x_va == tid, [tid], _tok_label(tid, decode_token)))
            else:
                for sn, si in stream_info.items():
                    bm_tr, bm_va = si["bool_tr"], si["bool_va"]
                    if int(bm_tr.sum()) >= 2 and int(bm_va.sum()) >= 2 and (~bm_va).any():
                        cex = sn if si["kind"] == "bool" else [">", sn, 0.5]
                        coop_conds.append((f"rep:{sn}", cex, bm_tr, bm_va, [], sn))

            if len(pool_units) < 3 or not coop_conds:
                continue

            # Stack `A_pool` `[P, N_tr]` once and compute ALL condition means in 1 GEMM (`A_pool @ M_tok`)!
            P_pool = len(pool_units)
            N_tr_flat = vs * T
            A_pool = np.stack([p[5].reshape(-1) for p in pool_units], axis=0)  # [P, N_tr]
            unit_z_mean_bg = np.mean(np.abs(A_pool), axis=1) + 1e-6            # [P]
            M_tok = np.zeros((N_tr_flat, len(coop_conds)), dtype=np.float64)
            for ci_c, (_, _, tr_m_c, _, _, _) in enumerate(coop_conds):
                m_f = tr_m_c.reshape(-1)
                cnt_c = int(m_f.sum())
                if cnt_c > 0:
                    M_tok[m_f, ci_c] = 1.0 / cnt_c
            mean_on_mat = A_pool @ M_tok                                       # [P, C_cond]
            ratio_mat = mean_on_mat / unit_z_mean_bg[:, None]                  # [P, C_cond]

            # Precompute R-lens residual write vectors `W_r_pool` `[P, d]` and exact `||W_U w_r||^2 = w_r @ G_U @ w_r` (`O(d^2)`)!
            W_r_pool = np.stack(
                [_r_write_dvec(p[1], "mlp" if p[0] == "mlp" else "attn", p[7]) for p in pool_units],
                axis=0,
            )  # [P, d]
            te_pool = np.einsum("pd,de,pe->p", W_r_pool, G_U, W_r_pool)        # [P]

            round_claimed_any = False
            for ci_c, (ckey, cond_ex, tr_m, va_m, slug_tids, cond_gl) in enumerate(coop_conds):
                if coop_found >= cfg.top_k_coop_contexts or ckey in used_coop_conds:
                    continue
                m_on_col = mean_on_mat[:, ci_c]
                rat_col = ratio_mat[:, ci_c]
                hit_pi = np.flatnonzero((rat_col >= 2.0) & (m_on_col > 0.1))
                if hit_pi.size < 3:
                    continue
                hit_sc = rat_col[hit_pi] * m_on_col[hit_pi]
                top_ord = hit_pi[np.argsort(-hit_sc)[:16]]
                sel_idx = [(float(rat_col[pi] * m_on_col[pi]), int(pi), float(m_on_col[pi])) for pi in top_ord.tolist()]

                # Sum `w_sum` in `R^d` FIRST, then project ONE vector `W_U @ w_sum` on-device!
                pis_arr = top_ord
                m_ons_arr = m_on_col[pis_arr]
                w_sum = m_ons_arr @ W_r_pool[pis_arr]  # [d]
                pol_c, tgt_c, ef_c, mean_c = _sharp_from_dvec(
                    W_U_dt, w_sum, max_targets=4, min_energy_frac=max(0.18, cfg.min_wu_energy_frac)
                )
                if pol_c == "none" or not tgt_c:
                    continue
                k_tgt = len(tgt_c)
                te_sel = te_pool[pis_arr]
                W_r_sel = W_r_pool[pis_arr]  # [K_sel, d]
                same_num = np.sum((W_r_sel @ W_U_np[tgt_c].astype(np.float64).T) ** 2, axis=1)
                U_sel_t = (torch.as_tensor(np.ascontiguousarray(W_r_sel, dtype=np.float32), device=dev, dtype=dt) @ W_U_dt.T).float()
                topk_num = U_sel_t.square().topk(k_tgt, dim=-1).values.sum(dim=-1).detach().cpu().numpy().astype(np.float64)
                valid_te = te_sel >= 1e-12
                indiv_same_efs = np.where(valid_te, np.minimum(1.0, p_scale_c * same_num / np.maximum(te_sel, 1e-12)), 0.0)
                indiv_topk_efs = np.where(valid_te, np.minimum(1.0, p_scale_c * topk_num / np.maximum(te_sel, 1e-12)), 0.0)
                mean_indiv = max(float(np.mean(indiv_same_efs)), float(np.mean(indiv_topk_efs)))
                if ef_c <= 1.25 * mean_indiv:
                    continue

                if int(va_m.sum()) < 2 or not (~va_m).any():
                    continue
                ab_bank: dict[str, torch.Tensor] = {}
                u_ids_c: list[str] = []
                lyrs_c: set[int] = set()
                b_dof_c = 0
                for _, pi, _ in sel_idx:
                    kind_p, lp, hp, idxp, sgnp, _, _, _, dof_p = pool_units[pi]
                    lyrs_c.add(lp)
                    b_dof_c += dof_p
                    if kind_p == "mlp":
                        mt = _layer_act_cpu(lp, "mlp")[:vs, :, idxp]
                        ov_f = float(mt[~tr_m].mean()) if (~tr_m).any() else float(mt.mean())
                        ab_bank[f"L{lp} MLP {idxp}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
                        u_ids_c.append(f"L{lp} MLP {idxp}{'+' if sgnp > 0 else '-'}")
                    else:
                        u_flat = hp * lst.layers[lp].head_dim + idxp
                        ot = _layer_act_cpu(lp, "ov")[:vs, :, u_flat]
                        ov_f = float(ot[~tr_m].mean()) if (~tr_m).any() else float(ot.mean())
                        ab_bank[f"L{lp} OV {hp}.{idxp}"] = torch.full((1, T), ov_f, device=dev, dtype=dt)
                        u_ids_c.append(f"L{lp} OV {hp}.{idxp}{'+' if sgnp > 0 else '-'}")
                kl_on, kl_off = _val_kl_on_off(va_m, ablate=ab_bank)
                if kl_on <= max(1e-4, 1.5 * kl_off):
                    continue

                w_eff = _round_clean(abs(mean_c / max(rho_out_tr, 1e-6)))
                if float(w_eff) <= 0.05:
                    continue
                if ckey.startswith("rep:"):
                    _materialize_stream(ckey[4:])
                rule = [pol_c, cond_ex, _out_tgt(tgt_c), w_eff]
                e_dof = shrdlu.expr_dof(rule)
                if e_dof >= b_dof_c:
                    continue
                cname = _slug_name("coop", slug_tids + [tgt_c[0]], decode_token, used_names)
                gl = f"{cond_gl} => {pol_c} {_gloss_tokens(tgt_c[:4], decode_token)} ({len(sel_idx)} superposed units, peel={peel_round}, sharpen {ef_c / max(mean_indiv, 1e-4):.1f}x)"
                circuits.append(_CircuitEntry(
                    name=cname, kind="coop-rule", expr=rule, units=u_ids_c, layers=sorted(lyrs_c),
                    relp_score=float(kl_on), bank_dof=b_dof_c, expr_dof=e_dof,
                    ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                    metrics={
                        "basis": "S->R", "n_units": len(sel_idx), "peel_round": peel_round,
                        "sum_energy_frac": round(ef_c, 3), "mean_indiv_energy_frac": round(mean_indiv, 3),
                        "sharpen_ratio": round(ef_c / max(mean_indiv, 1e-4), 2),
                        "cond": cond_gl, "targets": tgt_c,
                    },
                    is_hole=False, gloss=gl, layer=min(lyrs_c), sublayer="coop", head=None,
                    notes=f"peeled cooperative {pol_c} ({gl})",
                ))
                combine_rules.append((rule, gl))
                used_coop_conds.add(ckey)
                round_claimed_any = True
                for _, pi, _ in sel_idx:
                    kind_p, lp, hp, idxp, _, _, _, _, dof_p = pool_units[pi]
                    if kind_p == "mlp":
                        claimed_mlp.add((lp, idxp))
                        lifted_unit_dof[f"L{lp} MLP {idxp}"] = dof_p
                    else:
                        claimed_ov.add((lp, hp, idxp))
                        lifted_unit_dof[f"L{lp} OV {hp}.{idxp}"] = dof_p
                coop_found += 1
            if not round_claimed_any and peel_round == 0:
                continue

    # =============================================================================================
    # FAMILY 7: Final-Layer W_U-Null-Space Temperature / Entropy Control (`scale-temp`)
    #   Properly accounts for banked `readout_router` weight when `routing_block_size > 0`!
    # =============================================================================================
    scale_temp_entry: _CircuitEntry | None = None
    if null_temp_units:
        l_last = L - 1
        ly_last = lst.layers[l_last]
        m_idxs = [m for _, m, _ in null_temp_units]
        m_act_all = _layer_act_cpu(l_last, "mlp")[:, :, m_idxs].astype(np.float64)
        rw_last = _bank_readout_w(l_last)
        nt_delta = (m_act_all @ ly_last.mlp[m_idxs, 2].astype(np.float64)) * rw_last
        rho_w_tr = np.sqrt(np.mean(r_out_all[:vs] ** 2, axis=-1) + EPS)
        rho_wo_tr = np.sqrt(np.mean((r_out_all[:vs] - nt_delta[:vs]) ** 2, axis=-1) + EPS)
        t_tr = float(np.median(rho_w_tr / np.maximum(rho_wo_tr, 1e-8)))
        rho_w_va = np.sqrt(np.mean(r_out_all[vs:] ** 2, axis=-1) + EPS)
        rho_wo_va = np.sqrt(np.mean((r_out_all[vs:] - nt_delta[vs:]) ** 2, axis=-1) + EPS)
        t_ratio_va = rho_w_va / np.maximum(rho_wo_va, 1e-8)
        t_va = float(np.median(t_ratio_va))
        t_med = _round_clean(t_tr)
        st_ex = ["scale-temp", "lg", t_med]
        b_dof_st = sum(_mlp_unit_dof(ly_last, m) for m in m_idxs)
        e_dof_st = shrdlu.expr_dof(st_ex)
        if abs(float(t_med) - 1.0) > 0.03 and abs(t_va - t_tr) < 0.15 and float(np.std(t_ratio_va)) < 0.25 and e_dof_st < b_dof_st:
            scale_temp_entry = _CircuitEntry(
                name="temp-ctrl", kind="scale-temp", expr=st_ex,
                units=[f"L{l_last} MLP {m}" for m in m_idxs], layers=[l_last],
                relp_score=sum(s for _, _, s in null_temp_units),
                bank_dof=b_dof_st,
                expr_dof=e_dof_st,
                metrics={"n_units": len(m_idxs), "T_med": t_med, "T_val": round(t_va, 4), "rw_last": round(rw_last, 4)},
                is_hole=False, gloss=f"W_U-null-space output temperature T={t_med}",
                layer=l_last, sublayer="mlp", head=None,
                notes=f"{len(m_idxs)} W_U-null-space entropy/temperature units (T={t_med}, val={t_va:.3f})",
            )
            circuits.append(scale_temp_entry)
            for m in m_idxs:
                claimed_mlp.add((l_last, m))
                lifted_unit_dof[f"L{l_last} MLP {m}"] = _mlp_unit_dof(ly_last, m)

    unit_edges = ug_edges

    # =============================================================================================
    # Assemble Clean, Human-Readable, Executable `.shrdlu` Program!
    #   - Zero hardware IDs (no layers/heads/units) in `.shrdlu` syntax!
    #   - Honest residual hole `(? (in ...) (out V))` for remaining unexplained dense LM capacity.
    # =============================================================================================
    body: list[Any] = []
    stream_names: list[str] = []
    gloss_map: dict[str, str] = {}
    rep_kinds = {
        "mlp-feature", "topic-state", "blind-rep", "feature",
        "bgdn-conv", "bgdn-gated", "bgdn-kv", "bgdn-latch", "bgdn-counter",
        "btga-route", "swiglu-conj", "swiglu-gated", "poly-branch",
    }
    for sname, sexpr, skind, sgloss in stream_exprs:
        def_head = "define-rep" if skind in rep_kinds else "define"
        body.append([def_head, sname, sexpr])
        stream_names.append(sname)
        if sgloss:
            gloss_map[sname] = sgloss
        if sname in stream_info and sname not in bos_ratios:
            _record_bos_ratio(sname, stream_info[sname]["act_tr"])

    # Count remaining unlifted selected units for honest hole reporting
    unclaimed_ov = [z for z in sel_ov_units if (z[1], z[2], z[3]) not in claimed_ov]
    unclaimed_mlp = [z for z in mlp_rank if (z[1], z[2]) not in claimed_mlp]
    has_residual = bool(unclaimed_ov or unclaimed_mlp or not combine_rules)

    all_rules: list[Any] = [r for r, _ in combine_rules]
    if has_residual:
        hole_ins = stream_names if stream_names else ["in"]
        all_rules.append(["?", ["in", *hole_ins], ["out", lst.out]])

    if refine_rules:
        body.append(["define", "draft", ["combine", *all_rules]])
        final_comb = ["combine", "draft", *[r for r, _ in refine_rules]]
        if scale_temp_entry is not None:
            body.append(["define", "lg", final_comb])
            body.append(["scale-temp", "lg", scale_temp_entry.metrics["T_med"]])
        else:
            body.append(final_comb)
    elif scale_temp_entry is not None:
        body.append(["define", "lg", ["combine", *all_rules]])
        body.append(["scale-temp", "lg", scale_temp_entry.metrics["T_med"]])
    else:
        body.append(["combine", *all_rules])

    prog = shrdlu.Program(
        arch=lst.arch,
        n=int(T),
        vocab=lst.vocab,
        out=lst.out,
        readout=lst.readout,
        causal=lst.causal,
        nope=(not lst.pos_embed),
        body=body,
        tokenizer=tok_id,
    )
    raw_text = shrdlu.format_program(prog)
    # Attach clean human-readable `; ...` glosses to `(define name ...)` lines when decoded tokens exist
    if gloss_map:
        out_lines: list[str] = []
        for line in raw_text.splitlines():
            m_def = re.match(r"^\s*\(define(?:-rep)?\s+([^\s()]+)\b", line)
            if m_def and m_def.group(1) in gloss_map:
                line = f"{line}  ; {gloss_map[m_def.group(1)]}"
            out_lines.append(line)
        text = "\n".join(out_lines) + "\n"
    else:
        text = raw_text

    issues = shrdlu.check_program(prog)

    # Optionally execute the pure symbolic program on held-out `x_val` to check standalone symbolic lift!
    sym_eval_stats: dict[str, Any] = {}
    if cfg.eval_symbolic and not issues and (combine_rules or refine_rules):
        try:
            n_ev = min(x_val.shape[0], 4)
            xv_small = x_val[:n_ev].detach().cpu()
            ev = shrdlu.eval_program(prog, xv_small, encode_token=encode_token, vocab_size=C)
            lg_sym = ev.value.data.float()
            # Restrict to `pm_val` when caller passed `pos_mask`!
            scope_m = (
                pm_val[:n_ev].detach().cpu().bool()
                if pm_val is not None
                else torch.ones(lg_sym.shape[:2], dtype=torch.bool)
            )
            # Measure positions where symbolic rules produce a POSITIVE prediction (max logit > 0.5)!
            pos_max = lg_sym.amax(dim=-1)
            active_m = scope_m & (pos_max > 0.5)
            frac_active = float(active_m.float().sum().item() / max(1, int(scope_m.sum().item())))
            sym_eval_stats["symbolic_active_pos_frac"] = round(frac_active, 4)
            if active_m.any():
                bl_small = base_logits_val[:n_ev].detach().float().cpu()
                sym_top1 = lg_sym.argmax(dim=-1)
                mod_top1 = bl_small.argmax(dim=-1)
                mod_top5 = bl_small.topk(min(5, C), dim=-1).indices
                ag1 = float((sym_top1[active_m] == mod_top1[active_m]).float().mean().item())
                ag5 = float((mod_top5[active_m] == sym_top1[active_m].unsqueeze(-1)).any(dim=-1).float().mean().item())
                sym_eval_stats["symbolic_active_top1_agree"] = round(ag1, 4)
                sym_eval_stats["symbolic_active_top5_agree"] = round(ag5, 4)
                # Also measure pure positive-prediction agreement on confident symbolic firings (max logit >= 2.0)!
                conf_m = scope_m & (pos_max >= 2.0)
                if conf_m.any():
                    sym_eval_stats["symbolic_confident_pos_frac"] = round(float(conf_m.float().sum().item() / max(1, int(scope_m.sum().item()))), 4)
                    sym_eval_stats["symbolic_confident_top1_agree"] = round(float((sym_top1[conf_m] == mod_top1[conf_m]).float().mean().item()), 4)
                    sym_eval_stats["symbolic_confident_top5_agree"] = round(float((mod_top5[conf_m] == sym_top1[conf_m].unsqueeze(-1)).any(dim=-1).float().mean().item()), 4)
        except Exception as exc:
            sym_eval_stats["eval_error"] = str(exc)

    lifted_circuits = [c for c in circuits if not c.is_hole]
    total_bank_dof = sum(lifted_unit_dof.values()) if lifted_unit_dof else sum(c.bank_dof for c in lifted_circuits)
    lifted_dof = sum(c.expr_dof for c in lifted_circuits)
    total_lifted_units = len({u for c in lifted_circuits for u in c.units})

    kind_counts: dict[str, int] = {}
    basis_counts: dict[str, int] = {}
    for c in lifted_circuits:
        kind_counts[c.kind] = kind_counts.get(c.kind, 0) + 1
        b_tag = c.metrics.get("basis")
        if b_tag:
            basis_counts[b_tag] = basis_counts.get(b_tag, 0) + 1

    prov = [c.to_provenance() for c in circuits]
    rep_graph = _build_rep_graph(prov, unit_edges, bos_ratios=bos_ratios)
    ev_ag = sym_eval_stats.get("symbolic_active_top1_agree")
    n_sel = max(1, len(sel_ov_units) + len(mlp_rank))
    n_cl = len(claimed_ov) + len(claimed_mlp)
    hole_frac = max(0.0, min(1.0, 1.0 - n_cl / n_sel))
    p_dof = shrdlu.program_dof(prog)
    out_stats: dict[str, Any] = {
        "pass": "dual_lens",
        "circuits_lifted": len(lifted_circuits),
        "circuits_by_kind": kind_counts,
        "circuits_by_basis": basis_counts,
        "units_lifted": total_lifted_units,
        "edges_traced": len(unit_edges),
        "rep_graph_summary": rep_graph["summary"],
        "seed_ledger_streams": len(seed_streams) if seed_streams else 0,
        "ov_units_claimed": len(claimed_ov),
        "ov_units_selected": len(sel_ov_units),
        "mlp_units_claimed": len(claimed_mlp),
        "mlp_units_selected": len(mlp_rank),
        "combine_rules": len(combine_rules),
        "refine_rules": len(refine_rules),
        "has_scale_temp": scale_temp_entry is not None,
        "bank_dof": total_bank_dof,
        "lifted_expr_dof": lifted_dof,
        "program_dof": p_dof,
        "dof_ratio": round(lifted_dof / max(1, total_bank_dof), 5) if total_bank_dof else 0.0,
        "symbolic_eval": sym_eval_stats,
        "check_issues": issues,
        "elapsed_s": round(time.perf_counter() - t_start, 3),
    }
    if simp_stats is not None:
        out_stats["simplified_first"] = True
        out_stats["simplify_stats"] = simp_stats
        out_stats["simplified_removed_units"] = int(simp_stats.get("simplified_removed_units", 0))
        subcircuit_metrics["simplified_removed_units"] = int(simp_stats.get("simplified_removed_units", 0))

    return DecompileResult(
        program=prog,
        text=text,
        provenance=prov,
        eval_agree=ev_ag,
        hole_fraction=round(hole_frac, 4),
        stats=out_stats,
        edges=unit_edges,
        subcircuit_metrics=subcircuit_metrics,
        rep_graph=rep_graph,
    )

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
) -> tuple[DecompileResult, dict[str, LedgerStream]]:
    """RelP-guided Typed Stream Ledger + subspace-targeted causal patching pass (Unified Stage 2A)."""
    rng = np.random.default_rng(cfg.seed)

    base_run = asm.interpret(lst, x, dtype=dt)
    patcher = _SubspacePatcher(lst, x, base_run, dtype=dt)
    B, T = x.shape
    vs = patcher.val_start
    x_tr = x[:vs]
    d = lst.d
    L = lst.n_layers

    # Index Stage 1's real incoming RelP edges by target unit name so Ledger read attribution is causally grounded!
    in_edges_by_target: dict[str, list[dict[str, Any]]] = {}
    for e in ug_edges:
        in_edges_by_target.setdefault(str(e["target"]), []).append(e)
    unit_to_ledger: dict[str, str] = {"token": "in", "x": "x", "pos": "pos"}

    # Precompute W_U Gram matrix `G_U = W_U.T @ W_U` ([d, d]) ONCE (LM-safe: O(C * d^2), 0 [B,T,C]!)
    W_U = lst.reads.astype(np.float64)
    G_U = W_U.T @ W_U
    wu_rms_col = math.sqrt(max(0.0, float(np.trace(G_U)) / max(1, d)))

    # --- Stage 1: Initialize Typed Stream Ledger ---
    ledger: dict[str, LedgerStream] = {}
    bindings: list[tuple[str, Any]] = []
    provenance: list[dict[str, Any]] = []

    if lst.vocab is not None:
        w_tok = base_run.writes["token"].detach().cpu().numpy().astype(np.float32)
        ledger["in"] = LedgerStream(
            name="in", kind="enum", expr="in", delta=w_tok,
            sym=x.detach().cpu().numpy().astype(np.float64), domain=lst.vocab,
        )
    else:
        w_x = base_run.writes["x"].detach().cpu().numpy().astype(np.float32)
        ledger["x"] = LedgerStream(
            name="x", kind="real", expr="x", delta=w_x,
            sym=x.detach().cpu().numpy().astype(np.float64),
        )

    if lst.pos_embed and "pos" in base_run.writes:
        w_pos = base_run.writes["pos"].detach().cpu().numpy().astype(np.float32)
        pos_sym = np.broadcast_to(np.arange(T, dtype=np.float64)[None, :], (B, T)).copy()
        ledger["pos"] = LedgerStream(
            name="pos", kind="pos", expr="pos", delta=w_pos, sym=pos_sym, domain=T,
        )

    w_one = (
        base_run.writes["bias"].detach().cpu().numpy().astype(np.float32)
        if "bias" in base_run.writes
        else np.zeros((B, T, d), dtype=np.float32)
    )
    ledger["one"] = LedgerStream(
        name="one", kind="real", expr=1, delta=w_one, sym=np.ones((B, T), dtype=np.float64),
    )

    stream_counter = 0
    # Deduplicated accounting sets so shared head Q/K/control units/DOF are NEVER double-counted!
    counted_units: set[str] = set()
    hole_units_set: set[str] = set()
    counted_head_dof: set[tuple[int, int]] = set()
    total_bank_dof = 0
    scale_temp_items: list[dict[str, Any]] = []

    def next_name(prefix: str = "s") -> str:
        nonlocal stream_counter
        nm = f"{prefix}{stream_counter}"
        stream_counter += 1
        return nm

    def current_bindings() -> list[tuple[str, Any]]:
        return [(nm, ex) for nm, ex in bindings if not ledger[nm].is_hole]

    def build_nr_map_tr(r_tensor: torch.Tensor) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Build centered `Δ_s / ρ` strictly on the train split `[:vs]`."""
        r_np = r_tensor[:vs].detach().cpu().numpy().astype(np.float64)
        rho = np.sqrt(np.mean(r_np**2, axis=-1, keepdims=True) + EPS)
        nr_tot = r_np / rho
        Tq = r_np.shape[1]
        nr_map: dict[str, np.ndarray] = {}
        for nm, st in ledger.items():
            ds = st.delta[:vs, -1:] if (Tq == 1 and st.delta.shape[1] > 1) else st.delta[:vs]
            if ds.shape[1] == Tq:
                ds64 = ds.astype(np.float64)
                ds_c = ds64 - ds64.mean(axis=(0, 1), keepdims=True)
                nr_map[nm] = ds_c / rho
        return nr_map, nr_tot

    def record_accounting(units: list[str], is_hole: bool, bank_dof: int, head_keys: list[tuple[int, int]] | None = None, head_dof: int = 0) -> None:
        nonlocal total_bank_dof
        for u in units:
            counted_units.add(u)
            if is_hole:
                hole_units_set.add(u)
            else:
                hole_units_set.discard(u)
        # Add own (non-shared) bank DOF + any not-yet-counted shared head DOF
        own_dof = bank_dof - head_dof
        total_bank_dof += max(0, own_dof)
        if head_keys:
            unseen = [hk for hk in head_keys if hk not in counted_head_dof]
            if unseen:
                # Apportion head_dof across newly counted heads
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
        head_keys: list[tuple[int, int]] | None = None,
        head_dof: int = 0,
    ) -> LedgerStream:
        flat_tr = delta_bank[:vs].reshape(-1, d).astype(np.float64)
        svs = np.linalg.svd(flat_tr - flat_tr.mean(0), compute_uv=False)
        sub_dim = int(np.sum(svs > 0.05 * max(float(svs[0]), 1e-12)))
        nm = force_name or next_name()

        if kind == "dead":
            provenance.append({
                "name": nm, "kind": "dead", "units": units, "bank_dof": bank_dof,
                "expr_dof": 0, "dof_ratio": 0.0, "is_hole": False,
                "layer": l, "sublayer": sublayer, "notes": note,
            })
            return LedgerStream(
                name=nm, kind="real", expr=0, delta=delta_bank.astype(np.float32),
                sym=np.zeros(delta_bank.shape[:2], dtype=np.float64),
                units=units, bank_dof=bank_dof, is_hole=False, layer=l, sublayer=sublayer, notes=note,
            )

        if is_already_hole or kind == "hole":
            record_accounting(units, True, bank_dof, head_keys, head_dof)
            st = LedgerStream(
                name=nm, kind="real", expr=expr, delta=delta_bank.astype(np.float32),
                sym=np.zeros(delta_bank.shape[:2], dtype=np.float64),
                units=units, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(expr),
                subspace_dim=sub_dim, is_hole=True, layer=l, sublayer=sublayer, notes=note,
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

        passed = False
        patch_res: dict[str, Any] = {
            "subspace_r2": 0.0, "causal_kl": 99.0, "causal_tail_kl": 99.0, "causal_r2": None,
            "mean_kl": 0.0, "mean_tail_kl": 0.0, "mean_r2": None,
            "ctrl_kl": 0.0, "ctrl_tail_kl": 0.0, "ctrl_r2": None,
        }
        sym_np = np.zeros(delta_bank.shape[:2], dtype=np.float64)
        is_none_np: np.ndarray | None = None

        if sv is not None and dof_ok:
            sym_np = sv.data.detach().cpu().numpy().astype(np.float64)
            is_none_np = sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None
            Tq = delta_bank.shape[1]
            if Tq == 1 and sym_np.shape[1] > 1:
                sym_np = sym_np[:, -1:]
                if is_none_np is not None:
                    is_none_np = is_none_np[:, -1:]
            emb_tab = lst.embed if (kind == "enum" and lst.vocab is not None and domain == lst.vocab) else None
            Y_feats = _features_from_sym(
                sym_np, kind, domain, is_none_np,
                max_one_hot=cfg.max_discrete_table, embed_table=emb_tab,
            )
            # Soft anti-pointer `(fetch (-select~ (key s) [temp]) pos)` writes `-softmax(-s / temp)`
            # across positions (whose argmax is the outlier); use that exact soft vector in Stage 4!
            if (
                isinstance(expr, list) and len(expr) == 3 and expr[0] == "fetch"
                and isinstance(expr[1], list) and len(expr[1]) >= 2 and expr[1][0] == "-select~"
                and isinstance(expr[1][1], list) and len(expr[1][1]) == 2 and expr[1][1][0] == "key"
                and isinstance(expr[1][1][1], str) and expr[1][1][1] in ledger
                and expr[2] == "pos"
            ):
                sc_s = ledger[expr[1][1][1]].sym  # [B, T]
                t_val = float(expr[1][2]) if len(expr[1]) >= 3 else 1.0
                z_s = -sc_s / max(1e-4, t_val)
                z_s = z_s - z_s.max(axis=-1, keepdims=True)
                w_soft = np.exp(z_s)
                w_soft = -w_soft / np.maximum(w_soft.sum(axis=-1, keepdims=True), 1e-12)
                Y_feats = w_soft[:, None, :] if Tq == 1 else np.broadcast_to(w_soft[:, None, :], (B, Tq, T)).copy()
            if (
                isinstance(expr, list) and len(expr) == 4 and expr[0] == "if"
                and expr[3] == 0 and kind in ("enum", "pos")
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
                    Y_feats = pm[..., None] * _features_from_sym(
                        in_s, kind, domain, in_n, max_one_hot=cfg.max_discrete_table, embed_table=emb_tab
                    )

            patch_res = patcher.verify_bank_patch(l, sublayer, delta_bank, Y_feats, rng)

            # Causally dead bank (mean ablation leaves logits identical): mark dead, not a hole!
            is_dead = (
                patch_res["mean_kl"] < 1e-4
                if lst.out == 1
                else (patch_res["mean_kl"] < 1e-4 and patch_res["mean_tail_kl"] < 1e-3)
            )
            if is_dead:
                provenance.append({
                    "name": nm, "kind": "dead", "units": units, "bank_dof": bank_dof,
                    "expr_dof": 0, "dof_ratio": 0.0, "is_hole": False,
                    "layer": l, "sublayer": sublayer, "notes": f"{note} (causally dead)",
                })
                return LedgerStream(
                    name=nm, kind=kind, expr=expr, delta=delta_bank.astype(np.float32), sym=sym_np,
                    domain=domain, is_none=is_none_np, units=units, bank_dof=bank_dof,
                    is_hole=False, layer=l, sublayer=sublayer, notes=f"{note} (causally dead)",
                )

            # Strict Stage 4 gate: pure KL + tail-KL for C > 1, R^2 for C == 1 (zero argmax loopholes!)
            if lst.out == 1:
                causal_ok = (
                    patch_res["causal_r2"] is not None
                    and patch_res["causal_r2"] >= cfg.min_causal_agree
                    and patch_res["causal_kl"] <= cfg.max_causal_kl
                )
            else:
                is_cont_hard_select = (
                    lst.vocab is None
                    and isinstance(expr, list)
                    and len(expr) >= 2
                    and expr[0] == "fetch"
                    and isinstance(expr[1], list)
                    and len(expr[1]) >= 1
                    and expr[1][0] == "select"
                )
                # On sharp low-temperature models (continuous hard `select` or discrete circuits
                # with high logit scale), ~1% rare/near-tie states can have O(1) tail KL even when
                # mean KL is tiny, R^2 >= 0.92, and causal KL crushes the freedom-matched control.
                high_r2_sharp = (
                    patch_res["subspace_r2"] >= 0.92
                    and patch_res["causal_kl"] <= min(cfg.max_causal_kl, 0.08)
                    and patch_res["ctrl_kl"] >= 5.0 * patch_res["causal_kl"] + 0.1
                )
                if is_cont_hard_select and patch_res["causal_kl"] <= min(cfg.max_causal_kl, 0.06) and patch_res["subspace_r2"] >= 0.92:
                    tail_lim = max(cfg.max_causal_tail_kl, 0.6 * patch_res["ctrl_tail_kl"])
                elif high_r2_sharp:
                    tail_lim = max(cfg.max_causal_tail_kl, 0.5 * patch_res["ctrl_tail_kl"])
                else:
                    tail_lim = cfg.max_causal_tail_kl
                causal_ok = (
                    patch_res["causal_kl"] <= cfg.max_causal_kl
                    and patch_res["causal_tail_kl"] <= tail_lim
                )
            beats_ctrl = patch_res["ctrl_kl"] > patch_res["causal_kl"] * 1.5 + 0.005
            r2_ok = patch_res["subspace_r2"] >= cfg.min_subspace_r2
            passed = causal_ok and beats_ctrl and r2_ok

        if passed:
            record_accounting(units, False, bank_dof, head_keys, head_dof)
            st = LedgerStream(
                name=nm, kind=kind, expr=expr, delta=delta_bank.astype(np.float32), sym=sym_np,
                domain=domain, is_none=is_none_np, units=units,
                bank_dof=bank_dof, expr_dof=e_dof,
                causal_kl=patch_res["causal_kl"], causal_tail_kl=patch_res["causal_tail_kl"],
                control_kl=patch_res["ctrl_kl"], control_tail_kl=patch_res["ctrl_tail_kl"],
                subspace_r2=patch_res["subspace_r2"], subspace_dim=sub_dim,
                is_hole=False, is_pos_clock=(nm == "pos"), layer=l, sublayer=sublayer, notes=note,
            )
            ledger[nm] = st
            bindings.append((nm, expr))
            for u_nm in units:
                unit_to_ledger[str(u_nm).rstrip("+-")] = nm
            provenance.append({
                "name": nm, "kind": kind, "units": units, "bank_dof": bank_dof,
                "expr_dof": e_dof, "dof_ratio": round(e_dof / max(1, bank_dof), 4),
                "causal_kl": round(patch_res["causal_kl"], 5),
                "causal_tail_kl": round(patch_res["causal_tail_kl"], 5),
                "control_kl": round(patch_res["ctrl_kl"], 5),
                "control_tail_kl": round(patch_res["ctrl_tail_kl"], 5),
                "subspace_r2": round(patch_res["subspace_r2"], 4),
                "is_hole": False, "layer": l, "sublayer": sublayer, "notes": note,
            })
            return st

        record_accounting(units, True, bank_dof, head_keys, head_dof)
        refs: set[str] = set()
        _collect_refs(expr, refs)
        in_names = sorted(r for r in refs if r in ledger and r != "one")
        hole_ex = ["?", ["in", *in_names], ["out", max(1, sub_dim)]]
        reason = "dof" if not dof_ok else f"gate(kl={patch_res['causal_kl']:.3f},tail={patch_res['causal_tail_kl']:.3f},ctrl_kl={patch_res['ctrl_kl']:.3f},r2={patch_res['subspace_r2']:.2f})"
        st = LedgerStream(
            name=nm, kind="real", expr=hole_ex, delta=delta_bank.astype(np.float32),
            sym=np.zeros(delta_bank.shape[:2], dtype=np.float64),
            units=units, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(hole_ex),
            causal_kl=patch_res["causal_kl"], causal_tail_kl=patch_res["causal_tail_kl"],
            control_kl=patch_res["ctrl_kl"], control_tail_kl=patch_res["ctrl_tail_kl"],
            subspace_r2=patch_res["subspace_r2"], subspace_dim=sub_dim,
            is_hole=True, layer=l, sublayer=sublayer, notes=f"{note} -> HOLE ({reason})",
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
        nr_map_a, nr_tot_a = build_nr_map_tr(r_attn)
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
                in_edges_by_target=in_edges_by_target, unit_to_stream=unit_to_ledger,
            )
            ov_all = l_cache["ov"].detach().cpu().numpy().astype(np.float64)
            Wo_flat = ly.ov[:, :, 2].reshape(H_l * D, d).astype(np.float64)
            for bk in ov_banks:
                ulist = bk["ov_units"]
                u_flat = [h * D + c for h, c in ulist]
                delta_b = ov_all[:, :, u_flat] @ Wo_flat[u_flat]
                ov_u_names = [f"L{l} OV {h}.{c}" for h, c in ulist]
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
                    head_keys=[(l, h) for h in bank_heads], head_dof=qk_dof,
                )

            # Lift ejected constant-v OV units at `sublayer="attn"` using pre-attn `nr_map_a` (even when mlp_dim == 0!)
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
            for h in range(H_l):
                active_ov = [c for c in range(D) if np.linalg.norm(ly.ov[h, c, 2]) > cfg.active_eps]
                if not active_ov:
                    continue
                cands = _try_lift_bgdn_head(
                    lst, l, h, ly, l_cache, ledger, nr_map_a, nr_tot_a, x_tr, vs, cfg,
                    in_edges_by_target=in_edges_by_target, unit_to_stream=unit_to_ledger,
                )
                h_ctrl_dof = (
                    _nnz(ly.q[h], cfg.active_eps) + _nnz(ly.k[h], cfg.active_eps)
                    + _nnz(ly.B[h], cfg.active_eps) + _nnz(ly.a_read[h], cfg.active_eps)
                    + _nnz(ly.b_read[h], cfg.active_eps) + 2  # A_log, dt_bias
                    + _nnz(ly.q_conv[h], cfg.active_eps) + _nnz(ly.k_conv[h], cfg.active_eps)
                )
                h_ctrl_units = (
                    [f"L{l} Q {h}.{c}" for c in range(D) if np.linalg.norm(ly.q[h, c]) > cfg.active_eps]
                    + [f"L{l} K {h}.{c}" for c in range(D) if np.linalg.norm(ly.k[h, c]) > cfg.active_eps]
                    + [f"L{l} ALPHA {h}", f"L{l} BETA {h}"]
                )
                claimed: set[int] = set()
                for ex, kind, dom, cols, note in cands:
                    claimed.update(cols)
                    u_flat = [h * D + c for c in cols]
                    delta_b = ov_all[:, :, u_flat] @ Wo_flat[u_flat]
                    ov_dof = sum(
                        _nnz(ly.ov[h, c, 0], cfg.active_eps) + _nnz(ly.ov[h, c, 1], cfg.active_eps)
                        + _nnz(ly.ov[h, c, 2], cfg.active_eps) + _nnz(ly.v_conv[h, c], cfg.active_eps)
                        for c in cols
                    )
                    u_names = h_ctrl_units + [f"L{l} OV {h}.{c}" for c in cols]
                    fname = "pos" if (kind == "pos" and "pos" not in ledger) else None
                    promote_or_hole(
                        l=l, sublayer="attn", expr=ex, kind=kind, domain=dom,
                        delta_bank=delta_b, units=u_names, bank_dof=h_ctrl_dof + ov_dof,
                        note=note, force_name=fname, head_keys=[(l, h)], head_dof=h_ctrl_dof,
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
                        l=l, sublayer="attn", expr=["?", ["in", *sorted(in_s)]],
                        kind="hole", domain=None, delta_bank=delta_rem,
                        units=h_ctrl_units + [f"L{l} OV {h}.{c}" for c in rem],
                        bank_dof=rem_dof, note="unfactored bgdn head",
                        is_already_hole=True, head_keys=[(l, h)], head_dof=h_ctrl_dof,
                    )

        # === MLP sublayer ===
        if lst.mlp_dim > 0 and f"L{l} mlp" in base_run.resid and l_cache.get("mlp") is not None:
            r_mlp = base_run.resid[f"L{l} mlp"]
            nr_map_m, nr_tot_m = build_nr_map_tr(r_mlp)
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

                # Bipolar pole-splitting on train split `[:vs]`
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
                    # Gate re-encoding cleanup through Stage 4 too!
                    s_orig = ledger.get(bk["expr"])
                    st_cl = promote_or_hole(
                        l=l, sublayer="mlp", expr=bk["expr"], kind=s_orig.kind if s_orig else "enum",
                        domain=bk.get("domain"), delta_bank=bk["delta"], units=bk["units"],
                        bank_dof=bk["dof"], note=bk["note"],
                    )
                    if not st_cl.is_hole and s_orig is not None:
                        # Update `s_orig.delta` cleanly (supporting both `Tq == T` and `Tq == 1`!)
                        if s_orig.delta.shape == bk["delta"].shape:
                            s_orig.delta = s_orig.delta + bk["delta"].astype(np.float32)
                        elif bk["delta"].shape[1] == 1 and s_orig.delta.shape[1] > 1:
                            d_copy = s_orig.delta.copy()
                            d_copy[:, -1:] += bk["delta"].astype(np.float32)
                            s_orig.delta = d_copy
                    continue
                promote_or_hole(
                    l=l, sublayer="mlp", expr=bk["expr"], kind=bk["kind"], domain=bk.get("domain"),
                    delta_bank=bk["delta"], units=bk["units"], bank_dof=bk["dof"],
                    note=bk["note"], is_already_hole=(bk["kind"] == "hole"),
                )

    # --- Final Readout Derivation ---
    final_expr, final_kind, readout_note = _extract_final_readout(lst, base_run, ledger, G_U, vs, x, cfg)

    # --- Final-layer W_U-null-space `scale-temp` derivation & Stage 4 gate ---
    if scale_temp_items:
        nt_delta = sum(it["write"] for it in scale_temp_items)
        nt_units = list(dict.fromkeys(it["unit"].rstrip("+-") for it in scale_temp_items))
        nt_dof = sum(it["dof"] for it in scale_temp_items)
        r_out_all = base_run.resid["output"].detach().cpu().numpy().astype(np.float64)
        rho_with = np.sqrt(np.mean(r_out_all[:vs] ** 2, axis=-1) + EPS)
        rho_without = np.sqrt(np.mean((r_out_all[:vs] - nt_delta[:vs]) ** 2, axis=-1) + EPS)
        t_ratio = rho_with / np.maximum(rho_without, 1e-8)
        t_med = _round_clean(float(np.median(t_ratio)))
        # Only wrap `logits` outputs (never discrete enum/pos!) and only if temperature actually moves logits
        if final_kind == "logits" and abs(float(t_med) - 1.0) > 0.05 and float(np.std(t_ratio)) < 0.25:
            record_accounting(nt_units, False, nt_dof)
            final_expr = ["scale-temp", final_expr, t_med]
            provenance.append({
                "name": "__scale_temp__", "kind": "scale_temp", "units": nt_units,
                "bank_dof": nt_dof, "expr_dof": 2, "dof_ratio": round(2 / max(1, nt_dof), 4),
                "is_hole": False, "layer": L - 1, "sublayer": "mlp",
                "notes": f"W_U-null-space scale-temp (T={t_med})",
            })
        else:
            record_accounting(nt_units, True, nt_dof)
            provenance.append({
                "name": "__scale_temp__", "kind": "hole", "units": nt_units,
                "bank_dof": nt_dof, "expr_dof": 0, "dof_ratio": 1.0,
                "is_hole": True, "layer": L - 1, "sublayer": "mlp",
                "notes": f"W_U-null-space bank not lifted (final_kind={final_kind}, T_med={t_med})",
            })

    # --- Stage 5: Dead-Stream Pruning & Macro Folding ---
    raw_body = _prune_dead_bindings(bindings, final_expr)
    body = [_fold_macros_expr(f) for f in raw_body] if cfg.fold_macros else raw_body

    prog = shrdlu.Program(
        arch=lst.arch,
        n=lst.n,
        vocab=lst.vocab,
        out=lst.out,
        readout=lst.readout,
        causal=lst.causal,
        nope=(not lst.pos_embed),
        body=body,
    )
    text = shrdlu.format_program(prog)

    # End-to-end symbolic verification on held-out slice `x[vs:]` (when program has no holes!)
    eval_agree: float | None = None
    issues = shrdlu.check_program(prog)
    if not issues:
        ev_res = shrdlu.eval_program(prog, x[vs:])
        if not ev_res.has_holes:
            if lst.out == 1:
                eval_agree = _r2(
                    base_run.logits[vs:].detach().cpu().numpy(),
                    ev_res.preds.detach().cpu().numpy(),
                )
            else:
                bl_va = base_run.logits[vs:].detach().cpu().to(torch.float64)
                p_sym = ev_res.preds.detach().cpu()
                b_pred = bl_va.argmax(-1)
                b_max = bl_va.amax(-1)
                b_at_p = bl_va.gather(-1, p_sym.clamp(0, lst.out - 1).unsqueeze(-1)).squeeze(-1)
                eq_m = (p_sym == b_pred) | ((b_max - b_at_p) < 1e-3)
                if ev_res.value.kind == "logits" and ev_res.value.data.shape == bl_va.shape:
                    sv_d = ev_res.value.data.detach().cpu().to(torch.float64)
                    sv_max = sv_d.amax(-1)
                    sv_min = sv_d.amin(-1)
                    sv_at_b = sv_d.gather(-1, b_pred.unsqueeze(-1)).squeeze(-1)
                    eq_m = eq_m | (((sv_max - sv_min) > 1e-6) & ((sv_max - sv_at_b) < 1e-6))
                elif (
                    isinstance(prog.body[-1], list)
                    and len(prog.body[-1]) == 2
                    and prog.body[-1][0] in ("argmax-vec", "argmin-vec")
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
                            tie_ok = ((sv_max - sv_at_b) < 1e-6) if prog.body[-1][0] == "argmax-vec" else ((sv_at_b - sv_min) < 1e-6)
                            eq_m = eq_m | (((sv_max - sv_min) > 1e-6) & tie_ok)
                eval_agree = float(eq_m.float().mean().item())

    # Annotate discrete-model provenance with dual S/R basis tags using Stage 1's `rs_lenses`!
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


# --- Unified S/R/Ledger Decompiler Driver --------------------------------------------------------

def decompile(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    pos_mask: torch.Tensor | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    layer_range: tuple[int, int] | None = None,
    seed_streams: dict[str, LedgerStream] | None = None,
    inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
    relp_scores: dict[str, np.ndarray] | None = None,
    ug_edges: list[dict[str, Any]] | None = None,
    rs_lenses: lens.RSLenses | None = None,
    prepared: interp.PreparedListing | None = None,
    base_run: interp.Run | None = None,
    base_logits_tr: torch.Tensor | None = None,
    base_logits_val: torch.Tensor | None = None,
    shared_io: dict[str, Any] | None = None,
    stream_stats: Any | None = None,
    scan_all_band_units: bool = False,
    config: DecompileConfig | None = None,
    simplify_first: bool | None = None,
    simplify_kwargs: dict[str, Any] | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> DecompileResult:
    """Unified S/R/Ledger mechanistic circuit decompiler (`etaoin -> shrdlu`) across all scales.

    Runs ONE pipeline from tiny AlgZoo models to full heterogeneous block-routed LMs:
    1. Optionally simplifies `lst` first on `[:vs]` (`simplify_first=True`).
    2. Traces the real RelP unit circuit graph (`unit_graph.trace_listing`: direct residual push
       shares `k/q/a/b/v/gate/up/output`, bilinear `K -> Q` `B_h` wires, and intra-head `feeds_ov`
       routing) and fits dual S/R lenses (`lens.fit_rs_lenses`: `polar(S)` & `read_metric(R)`).
    3. Lifts unit circuits via the Typed Stream Ledger (for tractable dense algebraic banks) and
       the Dual S/R-Lens Unit-Circuit Lifter (for discrete S->S, S->R, R->R draft refinement,
       attention-neuron pairs, cooperative superposed banks, and RelP-edge hierarchical composition),
       gating every circuit strictly on held-out `[vs:]` with `expr_dof < bank_dof` and honest `(?)`.
    """
    t_start = time.perf_counter()
    tok_id_p, decode_token, encode_token = _resolve_tokenizer_io(tokenizer, decode_token, encode_token)
    use_str_p = bool(tok_id_p and decode_token is not None)
    _in_set_p = lambda s_ex, tids: _in_set_expr(s_ex, tids, use_str=use_str_p, decode_token=decode_token, encode_token=encode_token)
    _out_tgt_p = lambda tids: _out_target_expr(tids, use_str=use_str_p, decode_token=decode_token, encode_token=encode_token)
    _tlit_p = lambda tid: _tok_lit(tid, use_str=use_str_p, decode_token=decode_token, encode_token=encode_token)
    if x.ndim != 2:
        raise ValueError(f"decompile requires a 2D input batch [B, T], got shape {tuple(x.shape)}")
    if x.shape[0] < 2:
        raise ValueError(f"decompile requires B >= 2 for held-out train/val split, got B={x.shape[0]}")
    if lst.pos_embed and x.shape[1] > lst.n:
        raise ValueError(f"sequence length {x.shape[1]} exceeds listing pos_embed length {lst.n}")

    cfg = config or DecompileConfig()
    req_dev = device if device is not None else cfg.device
    req_dt = dtype if dtype is not None else cfg.dtype
    if req_dt is None:
        req_dt = torch.float32
    dev, dt = resolve_eval_device_dtype(req_dev, req_dt, fallback_device=x.device, work_size=x.numel() * lst.d)

    simp_stats: dict[str, Any] | None = None
    do_simplify = (
        bool(simplify_first)
        if simplify_first is not None
        else (
            bool(cfg.simplify_first)
            and layer_range is None
            and prepared is None
            and base_run is None
            and lst.n_layers >= 1
        )
    )
    if do_simplify:
        n_live_before = sum(
            int(ly.ov[:, :, 2].any(axis=-1).sum())
            + (int(ly.mlp[:, 2].any(axis=-1).sum()) if lst.mlp_dim > 0 else 0)
            for ly in lst.layers
        )
        if n_live_before > 0:
            from . import simplify as _simp

            x_cal = x[: max(1, x.shape[0] // 2)]
            skw = dict(simplify_kwargs or {})
            is_large_lm = lst.out >= 4096
            auto_max_kl = cfg.simplify_max_kl if is_large_lm else min(cfg.simplify_max_kl, 0.001)
            auto_max_tail_kl = cfg.simplify_max_tail_kl if is_large_lm else min(cfg.simplify_max_tail_kl, 0.005)
            skw.setdefault("max_kl", auto_max_kl)
            skw.setdefault("max_tail_kl", auto_max_tail_kl)
            skw.setdefault("min_score", cfg.simplify_min_score)
            skw.setdefault("max_rounds", cfg.simplify_max_rounds)
            skw.setdefault("scalar", lst.out == 1)
            skw.setdefault("dtype", dt)
            skw.setdefault("device", dev)
            s_res = _simp.simplify(lst, x_cal, **skw)
            n_live_after = sum(
                int(ly.ov[:, :, 2].any(axis=-1).sum())
                + (int(ly.mlp[:, 2].any(axis=-1).sum()) if lst.mlp_dim > 0 else 0)
                for ly in s_res.listing.layers
            )
            removed_ov_mlp = max(0, n_live_before - n_live_after)
            if lst.out == 1:
                st_sc = s_res.report.get("score")
                fid_ok = st_sc is None or float(st_sc) >= float(skw["min_score"]) - 1e-6
            else:
                st_kl = float(s_res.report.get("kl") or 0.0)
                st_tail = float(s_res.report.get("tail_kl") or 0.0)
                fid_ok = (
                    (skw["max_kl"] is None or st_kl <= float(skw["max_kl"]) + 1e-6)
                    and (skw["max_tail_kl"] is None or st_tail <= float(skw["max_tail_kl"]) + 1e-6)
                )
            # Always apply when explicitly requested (`simplify_first=True`); for auto-simplify,
            # apply only when it actually removed OV/MLP units while respecting fidelity bounds
            # (avoids needless basis rotation / rounding drift on already-minimal compiled models).
            apply_simp = (simplify_first is True) or (fid_ok and removed_ov_mlp > 0)
            simp_stats = dict(s_res.report)
            simp_stats["simplified_removed_units"] = removed_ov_mlp if apply_simp else 0
            simp_stats["applied"] = bool(apply_simp)
            if apply_simp:
                lst = s_res.listing
                prepared = None
                base_run = None
                base_logits_tr = None
                base_logits_val = None
                shared_io = None

    B, T = x.shape
    vs = B // 2
    x_tr_dev = x[:vs].to(dev)
    pm_tr = None if pos_mask is None else pos_mask[:vs].to(dev)
    n_relp_b = min(vs, max(2, int(cfg.chunk_size)))
    x_relp_dev = x_tr_dev[:n_relp_b]
    pm_relp = None if pm_tr is None else pm_tr[:n_relp_b]

    # --- Stage 1: Real RelP Unit Circuit Graph (`unit_graph.trace_listing`) + Dual S/R Lenses ---
    t_relp = time.perf_counter()
    unit_budget = {
        "ov": cfg.top_k_ov_units,
        "mlp": cfg.top_k_mlp_units,
        "q": cfg.top_k_qk_units,
        "k": cfg.top_k_qk_units,
        "alpha": cfg.top_k_ctrl_units,
        "beta": cfg.top_k_ctrl_units,
    }
    if relp_scores is None or (cfg.trace_edges and ug_edges is None):
        ug_edges_eff: list[dict[str, Any]] = []
        if cfg.trace_edges and lst.n_layers >= 1:
            ug_graph, relp_scores = unit_graph.trace_listing(
                lst,
                x_relp_dev,
                scalar=(lst.out == 1),
                min_edge=cfg.min_relp_edge,
                unit_budget=unit_budget,
                pos_mask=pm_relp,
                dtype=dt,
                device=dev,
                return_scores=True,
                signed=True,
                prepared=prepared,
            )
            ug_edges_eff = ug_graph["edges"]
        ug_edges = ug_edges_eff
    relp_s = time.perf_counter() - t_relp

    t_lens = time.perf_counter()
    if rs_lenses is None and cfg.fit_rs_lens and lst.n_layers >= 1:
        rs_lenses = lens.fit_rs_lenses(
            lst,
            x_tr_dev,
            device=dev,
            dtype=dt,
            skip_first=min(4, max(0, T // 8)) if T >= 16 else 0,
            max_docs=min(vs, 16),
            max_seq=min(T, 128),
        )
    lens_s = time.perf_counter() - t_lens

    # --- Stage 2: Unified S/R/Ledger Unit-Circuit Lifting ---
    n_active_ov_mlp = sum(
        int(ly.ov[:, :, 2].any(axis=-1).sum())
        + (int(ly.mlp[:, 2].any(axis=-1).sum()) if lst.mlp_dim > 0 else 0)
        for ly in lst.layers
    )
    can_run_ledger = (
        lst.out <= cfg.max_discrete_table
        and n_active_ov_mlp <= (cfg.top_k_ov_units + cfg.top_k_mlp_units)
    )

    ledger_res: DecompileResult | None = None
    verified_ledger_streams: dict[str, LedgerStream] = {}
    if can_run_ledger:
        ledger_res, verified_ledger_streams = _lift_ledger_pass(
            lst,
            x,
            cfg=cfg,
            dt=dt,
            ug_edges=ug_edges,
            rs_lenses=rs_lenses,
            t_start=t_start,
            simp_stats=simp_stats,
        )
        ledger_solved = (
            ledger_res.eval_agree is not None
            and ledger_res.eval_agree >= cfg.min_causal_agree
        )
        if ledger_solved or lst.vocab is None or lst.readout != "all":
            return ledger_res

    # Discrete `readout="all"` model not fully solved by the closed-form Ledger: hand verified Ledger
    # streams straight into the fused Dual S/R-Lens & Representation Lifter!
    if lst.vocab is not None and lst.readout == "all":
        if relp_scores is None:
            from . import relp as _relp

            relp_scores = _relp.relp_attribution(lst, x_tr_dev, dtype=dt, device=dev, pos_mask=pm_tr)
        merged_seeds = dict(verified_ledger_streams)
        if seed_streams:
            merged_seeds.update(seed_streams)
        dual_res = _lift_dual_lens_pass(
            lst,
            x,
            dev=dev,
            dt=dt,
            cfg=cfg,
            scores=relp_scores,
            ug_edges=ug_edges,
            rs_lenses=rs_lenses,
            relp_s=relp_s,
            lens_s=lens_s,
            pos_mask=pos_mask,
            decode_token=decode_token,
            encode_token=encode_token,
            tokenizer=tokenizer,
            layer_range=layer_range,
            t_start=t_start,
            simp_stats=simp_stats,
            seed_streams=merged_seeds or None,
            inject_resid=inject_resid,
            prepared=prepared,
            base_run=base_run,
            base_logits_tr=base_logits_tr,
            base_logits_val=base_logits_val,
            shared_io=shared_io,
            stream_stats=stream_stats,
            scan_all_band_units=scan_all_band_units,
        )
        if ledger_res is None:
            return dual_res
        # If both ran on a compact discrete model and Ledger left it unsolved, keep Dual-Lens only
        # when it lifts verified circuits that actually produce active symbolic predictions (not
        # sub-noise nudges on random models).
        dl_lifted = int(dual_res.stats.get("circuits_lifted", 0))
        dl_sym_eval = dual_res.stats.get("symbolic_eval") or {}
        dl_active = float(dl_sym_eval.get("symbolic_active_pos_frac", 0.0))
        dl_has_signal = dl_lifted > 0 and (
            int(dual_res.stats.get("refine_rules", 0)) > 0
            or dl_active > 0.0
            or (dual_res.eval_agree is not None and dual_res.eval_agree > 0.0)
        )
        if dl_has_signal:
            return dual_res
        return ledger_res

    assert ledger_res is not None
    return ledger_res


# --- Prompt-Level Siphonophore Zooid & Representation Circuit Decompiler -------------------------

def decompile_prompt(
    lst: asm.Listing,
    x_prompt: torch.Tensor,
    *,
    target_pos: int = -1,
    target_tokens: tuple[int, int] | int | None = None,
    x_bg: torch.Tensor | None = None,
    decode_token: Callable[[int], str] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    tokenizer: Any | None = None,
    config: DecompileConfig | None = None,
    max_zooids: int = 4,
    max_reps: int = 12,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> DecompileResult:
    """Decompile the mechanistic representation circuit of a single prompt (`B == 1`).

    Combines:
    1. Single-prompt signed RelP tracing (`unit_graph.trace_listing` on `B == 1`, `signed=True`)
       for the target margin (`ans - distractor`) or top-2 prediction at `target_pos`.
    2. Siphonophore zooid peeling (`max_zooids`): detects intermediate residual-stream R-lens
       flips across layers and traces each zooid back via `relp.relp_trace(..., target_site=...)`
       to uncover upstream writers & Q/K steering chains.
    3. Joint `(R, S, downstream-read)` representation clustering (after Vogel's ARM and
       `task-circuits-experiment/rep_graph.py`), separating `carry` (OV/MLP) vs `steer` (split Q/K)
       edges, `inherent` (BOS) vs `dependent` roots, and writers vs late suppressors.
    4. Causal prompt-level verification: ablates the lifted circuit's units vs an equal-sized
       random subset of non-circuit active units and compares margin drop & KL.
    """
    t_start = time.perf_counter()
    tok_id_p, decode_token, encode_token = _resolve_tokenizer_io(tokenizer, decode_token, encode_token)
    use_str_p = bool(tok_id_p and decode_token is not None)
    _in_set_p = lambda s_ex, tids: _in_set_expr(s_ex, tids, use_str=use_str_p, decode_token=decode_token, encode_token=encode_token)
    _out_tgt_p = lambda tids: _out_target_expr(tids, use_str=use_str_p, decode_token=decode_token, encode_token=encode_token)
    _tlit_p = lambda tid: _tok_lit(tid, use_str=use_str_p, decode_token=decode_token, encode_token=encode_token)
    if x_prompt.ndim == 1:
        x_1 = x_prompt.unsqueeze(0)
    elif x_prompt.ndim == 2 and x_prompt.shape[0] == 1:
        x_1 = x_prompt
    else:
        raise ValueError(f"decompile_prompt expects [T] or [1, T], got shape {tuple(x_prompt.shape)}")
    if lst.vocab is None:
        raise ValueError("decompile_prompt currently requires a discrete-token listing (vocab is not None)")

    cfg = config or DecompileConfig()
    req_dev = device if device is not None else cfg.device
    req_dt = dtype if dtype is not None else cfg.dtype
    if req_dt is None:
        req_dt = torch.float32
    dev, dt = resolve_eval_device_dtype(req_dev, req_dt, fallback_device=x_1.device, work_size=x_1.numel() * lst.d)
    x_dev = x_1.to(dev)
    T = int(x_dev.shape[1])
    t_pos = target_pos if target_pos >= 0 else (T + target_pos)
    if not (0 <= t_pos < T):
        raise ValueError(f"target_pos={target_pos} out of range for prompt length {T}")

    L, d, V, C = lst.n_layers, lst.d, lst.vocab, lst.out
    x_np = x_1[0].detach().cpu().numpy()  # [T]
    prep = interp.prepare_listing(lst, dev, dt, logits_only=False)
    base_run = interp.interpret(lst, x_dev, dtype=dt, device=dev, prepared=prep)

    # Resolve target logit vector & margin tokens at `t_pos`
    base_lg_all = base_run.logits  # [1, T, C] or [1, C]
    if base_lg_all.ndim == 3:
        lg_tgt = base_lg_all[0, t_pos].detach().float()
    else:
        lg_tgt = base_lg_all[0].detach().float()
    top2_ids = lg_tgt.topk(min(2, C)).indices.cpu().tolist()
    if target_tokens is None:
        ans_id = int(top2_ids[0])
        dist_id = int(top2_ids[1]) if len(top2_ids) > 1 else ans_id
        t_spec: tuple[int, int] | int | None = (ans_id, dist_id) if ans_id != dist_id else ans_id
    elif isinstance(target_tokens, tuple):
        ans_id, dist_id = int(target_tokens[0]), int(target_tokens[1])
        t_spec = (ans_id, dist_id)
    else:
        ans_id = int(target_tokens)
        dist_id = int(top2_ids[1]) if (len(top2_ids) > 1 and int(top2_ids[0]) == ans_id) else int(top2_ids[0])
        t_spec = ans_id

    base_margin = float((lg_tgt[ans_id] - lg_tgt[dist_id]).item()) if ans_id != dist_id else float(lg_tgt[ans_id].item())

    # Build position mask focusing RelP strictly on `t_pos`
    pm_1 = torch.zeros((1, T), dtype=torch.float32, device=dev)
    pm_1[0, t_pos] = 1.0

    unit_budget = {
        "ov": min(cfg.top_k_ov_units, 64),
        "mlp": min(cfg.top_k_mlp_units, 96),
        "q": min(cfg.top_k_qk_units, 48),
        "k": min(cfg.top_k_qk_units, 48),
        "alpha": min(cfg.top_k_ctrl_units, 16),
        "beta": min(cfg.top_k_ctrl_units, 16),
    }

    # --- Step 1: Primary signed single-prompt RelP trace ---
    ug_main, scores_main = unit_graph.trace_listing(
        lst,
        x_dev,
        scalar=(C == 1),
        min_edge=max(0.015, cfg.min_relp_edge),
        unit_budget=unit_budget,
        pos_mask=pm_1 if lst.readout == "all" else None,
        dtype=dt,
        device=dev,
        return_scores=True,
        signed=True,
        target_tokens=t_spec,
    )
    all_edges: list[dict[str, Any]] = list(ug_main["edges"])

    # --- Step 2: Fit dual R/S lenses (on `x_bg` if supplied, else directly on prompt positions) ---
    rs_lenses: lens.RSLenses | None = None
    if cfg.fit_rs_lens and L >= 1:
        x_lens = x_bg.to(dev) if x_bg is not None else x_dev
        rs_lenses = lens.fit_rs_lenses(
            lst,
            x_lens,
            device=dev,
            dtype=dt,
            skip_first=0 if x_bg is None else min(4, max(0, int(x_lens.shape[1]) // 8)),
            max_docs=min(int(x_lens.shape[0]), 16),
            max_seq=min(int(x_lens.shape[1]), 128),
        )

    W_U_dev = prep.reads.float()
    W_E_dev = prep.embed.float()
    W_U_np = lst.reads.astype(np.float64)
    W_E_np = lst.embed.astype(np.float64)
    r_out_1 = base_run.resid["output"][0].detach().float().cpu().numpy().astype(np.float64)
    rho_out = float(np.sqrt(np.mean(r_out_1[min(t_pos, len(r_out_1) - 1)] ** 2) + EPS))

    def _bank_rw(l: int) -> float:
        if lst.routing_block_size <= 0 or rs_lenses is None or rs_lenses.mean_readout_rw is None:
            return 1.0
        bi = 1 + (l // lst.routing_block_size)
        return float(rs_lenses.mean_readout_rw[bi]) if bi < len(rs_lenses.mean_readout_rw) else 1.0

    def _r_proj(l: int, site: str, vec_d: np.ndarray) -> np.ndarray:
        if rs_lenses is not None:
            return rs_lenses.r_write(l, site, vec_d, W_U_dev)
        return (W_U_dev @ torch.as_tensor((vec_d * _bank_rw(l)).astype(np.float32), device=dev)).detach().cpu().numpy()

    def _s_proj(l: int, site: str, vec_d: np.ndarray) -> np.ndarray:
        if rs_lenses is not None:
            return rs_lenses.s_write(l, site, vec_d, W_E_dev)
        return (W_E_dev @ torch.as_tensor(vec_d.astype(np.float32), device=dev)).detach().cpu().numpy()

    # --- Step 3: Siphonophore Zooid Discovery & Tracing ---
    # Scan the residual spine at `t_pos` through R-lens across layers to detect intermediate
    # representation flips (`zooids`), and trace each flip backward through RelP!
    spine_reads: list[dict[str, Any]] = []
    zooids: list[dict[str, Any]] = []
    zooid_units: set[str] = set()
    if max_zooids > 0 and L >= 2:
        prev_top = -1
        flip_cands: list[tuple[float, int, int, torch.Tensor]] = []  # (gap, l, tok_id, r_dir)
        for l in range(L - 1):
            r_key = f"L{l + 1} attn"
            if r_key not in base_run.resid:
                continue
            r_l = base_run.resid[r_key][0].detach().float()  # [T, d]
            p_idx = min(t_pos, int(r_l.shape[0]) - 1)
            r_vec = r_l[p_idx]
            if rs_lenses is not None:
                R_m = torch.as_tensor(rs_lenses.R_attn[l + 1].astype(np.float32), device=dev)
                lg_l = (r_vec @ R_m.T) @ W_U_dev.T
            else:
                lg_l = (r_vec * _bank_rw(l)) @ W_U_dev.T
            top2_l = lg_l.topk(min(2, C))
            t1_l = int(top2_l.indices[0].item())
            gap_l = float((top2_l.values[0] - top2_l.values[1]).item()) if C > 1 else float(top2_l.values[0].item())
            spine_reads.append({
                "layer": l, "pos": p_idx, "top1": t1_l,
                "label": _tok_label(t1_l, decode_token), "margin": round(gap_l, 3),
            })
            if t1_l != prev_top and gap_l > 0.5:
                # Transport target token unembedding direction back into layer `l`'s residual space
                if rs_lenses is not None:
                    r_dir = W_U_dev[t1_l] @ torch.as_tensor(rs_lenses.R_attn[l + 1].astype(np.float32), device=dev)
                else:
                    r_dir = W_U_dev[t1_l]
                flip_cands.append((gap_l, l, t1_l, r_dir.detach()))
                prev_top = t1_l

        # Trace top `max_zooids` distinct layer flips!
        flip_cands.sort(key=lambda z: -z[0])
        for gap_l, l_z, tok_z, r_dir_z in flip_cands[:max_zooids]:
            z_graph, _ = unit_graph.trace_listing(
                lst,
                x_dev,
                scalar=(C == 1),
                min_edge=max(0.03, cfg.min_relp_edge),
                unit_budget={"ov": 24, "mlp": 32, "q": 16, "k": 16, "alpha": 8, "beta": 8},
                dtype=dt,
                device=dev,
                return_scores=True,
                signed=True,
                target_site=(l_z, t_pos, r_dir_z),
            )
            top_z_nodes = sorted(z_graph["nodes"], key=lambda n: -float(n["relp"]))[:8]
            z_unames = [str(n["name"]) for n in top_z_nodes if float(n["relp"]) > 0]
            zooid_units.update(z_unames)
            for e in z_graph["edges"]:
                e_copy = dict(e)
                e_copy["zooid"] = f"L{l_z}:{_tok_label(tok_z, decode_token)}"
                all_edges.append(e_copy)
            zooids.append({
                "layer": l_z,
                "pos": t_pos,
                "tok": tok_z,
                "label": _tok_label(tok_z, decode_token),
                "margin": round(gap_l, 3),
                "top_units": z_unames[:6],
                "n_edges": len(z_graph["edges"]),
            })

    # --- Step 4: Collect top prompt-active OV & MLP units and cluster into Representations ---
    in_by_tgt: dict[str, list[dict[str, Any]]] = {}
    out_by_src: dict[str, list[dict[str, Any]]] = {}
    for e in all_edges:
        in_by_tgt.setdefault(str(e["target"]), []).append(e)
        out_by_src.setdefault(str(e["source"]), []).append(e)

    unit_records: list[dict[str, Any]] = []
    seen_u: set[str] = set()
    # Rank OV & MLP units from primary trace + zooids
    cand_u_list: list[tuple[float, str, int, str, int, int]] = []
    for l, ly in enumerate(lst.layers):
        for h in range(ly.heads):
            for c in range(ly.head_dim):
                sc = float(scores_main["ov"][l, h, c])
                unm = f"L{l} OV {h}.{c}"
                if sc > 0 or unm in zooid_units:
                    cand_u_list.append((sc + (1e-3 if unm in zooid_units else 0.0), unm, l, "ov", h, c))
        for m in range(lst.mlp_dim):
            sc = float(scores_main["mlp"][l, m])
            unm = f"L{l} MLP {m}"
            if sc > 0 or unm in zooid_units:
                cand_u_list.append((sc + (1e-3 if unm in zooid_units else 0.0), unm, l, "mlp", 0, m))
    cand_u_list.sort(key=lambda z: -z[0])
    max_sc_p = cand_u_list[0][0] if cand_u_list else 1.0

    for sc, unm, l, kind_u, h, idx in cand_u_list[:48]:
        if unm in seen_u or sc < 0.02 * max(max_sc_p, 1e-12):
            continue
        seen_u.add(unm)
        ly = lst.layers[l]
        if kind_u == "ov":
            u_flat = h * ly.head_dim + idx
            act_1 = base_run.layers[l]["ov"][0, :, u_flat].detach().float().cpu().numpy().astype(np.float64)
            w_out = ly.ov[h, idx, 2].astype(np.float64)
            site_u = "attn"
            dof_u = _ov_unit_dof(ly, h, idx)
        else:
            act_1 = base_run.layers[l]["mlp"][0, :, idx].detach().float().cpu().numpy().astype(np.float64)
            w_out = ly.mlp[idx, 2].astype(np.float64)
            site_u = "mlp"
            dof_u = _mlp_unit_dof(ly, idx)

        p_len = len(act_1)
        a_tgt = float(act_1[min(t_pos, p_len - 1)])
        peak_p = int(np.argmax(np.abs(act_1)))
        a_peak = float(act_1[peak_p])
        eff_a = a_tgt if abs(a_tgt) >= 0.25 * max(abs(a_peak), 1e-8) else a_peak
        if abs(eff_a) < 1e-5:
            continue
        w_eff = w_out * eff_a
        u_r = _r_proj(l, site_u, w_eff)
        u_s = _s_proj(l, site_u, w_eff)
        pol_r, tgt_r, ef_r, mean_r = _select_sharp_targets(u_r, d_model=d, max_targets=4, min_energy_frac=max(0.10, cfg.min_wu_energy_frac * 0.7))
        pol_s, tgt_s, ef_s, _ = _select_sharp_targets(u_s, d_model=d, max_targets=4, min_energy_frac=max(0.10, cfg.min_wu_energy_frac * 0.7))

        # Margin contribution on `(ans_id, dist_id)` at `t_pos`!
        m_push = float(u_r[ans_id] - u_r[dist_id]) if ans_id != dist_id else float(u_r[ans_id])
        # Inherent (BOS / pos 0) vs dependent (content pos > 0) root check
        bos_dom = (abs(float(act_1[0])) > 2.5 * (float(np.mean(np.abs(act_1[1:]))) + 1e-6)) if p_len >= 2 else False
        out_st = [e for e in out_by_src.get(unm, ()) if str(e.get("side", "")) in ("q", "k", "a", "b")]
        steer_out_sh = sum(float(e.get("share", 0.0)) for e in out_st)
        steer_targets = sorted({str(e["target"]) for e in out_st})

        # Compact normalized R and S signatures for joint clustering (after `rep_graph.py`)
        r_norm = float(np.linalg.norm(u_r)) + 1e-12
        s_norm = float(np.linalg.norm(u_s)) + 1e-12
        # Keep top-64 sparse R/S coordinates or full when small for O(N^2 * k) cosine!
        unit_records.append({
            "unit": unm, "kind": kind_u, "l": l, "h": h, "idx": idx, "site": site_u,
            "relp": sc, "dof": dof_u, "act": act_1, "eff_a": eff_a, "peak_pos": peak_p,
            "peak_tok": int(x_np[min(peak_p, T - 1)]), "w_eff": w_eff,
            "u_r": u_r, "u_s": u_s, "r_unit": u_r / r_norm, "s_unit": u_s / s_norm,
            "pol_r": pol_r, "tgt_r": tgt_r, "ef_r": ef_r, "mean_r": mean_r,
            "pol_s": pol_s, "tgt_s": tgt_s, "ef_s": ef_s,
            "margin_push": m_push, "bos_dom": bos_dom,
            "steer_out_sh": steer_out_sh, "steer_targets": set(steer_targets),
            "in_zooid": unm in zooid_units,
        })

    # Cluster units into Representations where BOTH R & S agree (`min(cos_R, cos_S) >= 0.40`)
    # OR where blind-subspace units share downstream Q/K steer targets!
    clusters: list[list[dict[str, Any]]] = []
    used_ur: set[int] = set()
    for i, u0 in enumerate(unit_records):
        if i in used_ur:
            continue
        grp = [u0]
        used_ur.add(i)
        for j in range(i + 1, len(unit_records)):
            if j in used_ur:
                continue
            uj = unit_records[j]
            cos_r = float(np.dot(u0["r_unit"], uj["r_unit"]))
            cos_s = float(np.dot(u0["s_unit"], uj["s_unit"]))
            same_rs = min(cos_r, cos_s) >= 0.40
            same_blind = (
                u0["pol_r"] == "none" and uj["pol_r"] == "none"
                and bool(u0["steer_targets"] & uj["steer_targets"])
                and float(np.dot(u0["w_eff"], uj["w_eff"]) / ((np.linalg.norm(u0["w_eff"]) * np.linalg.norm(uj["w_eff"])) + 1e-12)) >= 0.35
            )
            if same_rs or same_blind:
                grp.append(uj)
                used_ur.add(j)
        clusters.append(grp)

    # Emit top `max_reps` representations + split-Q/K steering streams + combine rules!
    used_names: set[str] = {"in", "out", "pos", "x", "n", "lg", "uniform"}
    circuits: list[_CircuitEntry] = []
    body: list[Any] = []
    gloss_map: dict[str, str] = {}
    combine_rules: list[Any] = []
    bos_ratios: dict[str, float] = {}
    rep_unit_set: set[str] = set()

    clusters.sort(key=lambda g: -sum(u["relp"] for u in g))
    for grp in clusters[:max_reps]:
        u_r_sum = sum(u["u_r"] for u in grp)
        u_s_sum = sum(u["u_s"] for u in grp)
        pol_r, tgt_r, ef_r, mean_r = _select_sharp_targets(u_r_sum, d_model=d, max_targets=4, min_energy_frac=max(0.08, cfg.min_wu_energy_frac * 0.5))
        pol_s, tgt_s, ef_s, _ = _select_sharp_targets(u_s_sum, d_model=d, max_targets=4, min_energy_frac=max(0.08, cfg.min_wu_energy_frac * 0.5))
        tot_mpush = sum(u["margin_push"] for u in grp)
        peak_toks = list(dict.fromkeys(u["peak_tok"] for u in grp))[:4]
        is_inh = all(u["bos_dom"] for u in grp)
        is_blind = (pol_r == "none" and sum(u["steer_out_sh"] for u in grp) >= 0.08)
        is_zooid = any(u["in_zooid"] for u in grp)

        if is_inh:
            rep_ex: Any = ["=", "in", _tlit_p(int(x_np[0]))]
            pref = "inh"
        elif peak_toks:
            rep_ex = _in_set_p("in", peak_toks)
            pref = "blind" if is_blind else ("zooid" if is_zooid else "rep")
        else:
            rep_ex = ["?", ["in", "in"], ["out", 1]]
            pref = "rep"

        slug_t = tgt_r[:1] if tgt_r else peak_toks[:1]
        cname = _slug_name(pref, slug_t, decode_token, used_names)
        u_ids = [u["unit"] for u in grp]
        lyrs = sorted({u["l"] for u in grp})
        b_dof = sum(u["dof"] for u in grp)
        e_dof = shrdlu.expr_dof(rep_ex)
        basis_tag = "S->blind(steer)" if is_blind else ("S->S+R" if (pol_s != "none" and pol_r != "none") else ("S->R" if pol_r != "none" else ("S->S" if pol_s != "none" else "S->latent")))

        gl_parts = [f"in({_gloss_tokens(peak_toks[:3], decode_token) or peak_toks[:3]})"]
        if pol_r != "none" and tgt_r:
            gl_parts.append(f"{pol_r}({_gloss_tokens(tgt_r[:3], decode_token) or tgt_r[:3]})")
        elif is_blind:
            gl_parts.append(f"steer({len(set().union(*(u['steer_targets'] for u in grp)))} Q/K)")
        if is_inh:
            gl_parts.append("inherent/BOS")
        if is_zooid:
            gl_parts.append("zooid")
        gl = " -> ".join(gl_parts)

        bos_ratios[cname] = 5.0 if is_inh else 0.5
        body.append(["define-rep", cname, rep_ex])
        gloss_map[cname] = gl
        rep_unit_set.update(u_ids)

        circuits.append(_CircuitEntry(
            name=cname,
            kind="blind-rep" if is_blind else ("zooid-rep" if is_zooid else "prompt-rep"),
            expr=rep_ex, units=u_ids, layers=lyrs,
            relp_score=sum(u["relp"] for u in grp),
            bank_dof=b_dof, expr_dof=e_dof,
            metrics={
                "basis": basis_tag, "n_units": len(grp),
                "margin_push": round(tot_mpush, 4),
                "root_type": "inherent" if is_inh else "dependent",
                "in_zooid": is_zooid, "r_targets": tgt_r, "s_targets": tgt_s,
            },
            is_hole=False, gloss=gl, layer=lyrs[0], sublayer="prompt-rep",
            notes=f"[{basis_tag}] prompt representation ({len(grp)} units, Δmargin={tot_mpush:+.3f}): {gl}",
        ))

        # Emit boost/suppress rule for writers & late suppressors targeting the prompt's readout!
        if pol_r in ("boost", "suppress") and tgt_r:
            w_p = _round_clean(max(0.1, abs(mean_r / max(rho_out, 1e-6))))
            combine_rules.append([pol_r, cname, _out_tgt_p(tgt_r), w_p])
        elif abs(tot_mpush) > 0.15 * max(abs(base_margin), 0.5):
            rk_m = "boost" if tot_mpush > 0 else "suppress"
            w_p = _round_clean(max(0.1, abs(tot_mpush / max(rho_out, 1e-6))))
            combine_rules.append([rk_m, cname, _out_tgt_p([ans_id]), w_p])

    # --- Step 5: Lift Prompt Split-Q/K `bTGA` Steering Pathways (`(fetch (select~ (steer q k)) tok 'none)`) ---
    # Filter to `bTGA` layers BEFORE taking top-K so bGDN `B` edges don't crowd out bTGA attention steering!
    btga_b_edges = []
    for e in all_edges:
        if str(e.get("side", "")) != "B":
            continue
        t_parts = str(e["target"]).split()
        if len(t_parts) == 3 and t_parts[0].startswith("L"):
            l_b = int(t_parts[0][1:])
            if 0 <= l_b < L and lst.layers[l_b].mixer == "btga":
                btga_b_edges.append(e)
    btga_b_edges.sort(key=lambda e: -float(e.get("score", 0.0)))
    seen_steer_pairs: set[tuple[int, int]] = set()
    for be in btga_b_edges[:16]:
        # source: "L{l} K {h}.{j}", target: "L{l} Q {h}.{i}"
        s_parts = str(be["source"]).split()
        t_parts = str(be["target"]).split()
        if len(s_parts) != 3 or len(t_parts) != 3:
            continue
        l_b = int(t_parts[0][1:])
        h_b, qi_b = (int(z) for z in t_parts[2].split("."))
        _, kj_b = (int(z) for z in s_parts[2].split("."))
        q_act_1 = base_run.layers[l_b]["q"][0, :, h_b, qi_b].detach().float().cpu().numpy()
        k_act_1 = base_run.layers[l_b]["k"][0, :, h_b, kj_b].detach().float().cpu().numpy()
        q_pk = min(t_pos, len(q_act_1) - 1)
        k_pk = int(np.argmax(np.abs(k_act_1[: t_pos + 1]))) if lst.causal else int(np.argmax(np.abs(k_act_1)))
        q_tok, k_tok = int(x_np[q_pk]), int(x_np[k_pk])
        if (q_tok, k_tok) in seen_steer_pairs:
            continue
        seen_steer_pairs.add((q_tok, k_tok))
        ker_p = "select~" if float(be.get("weight", 1.0)) >= 0 else "-select~"
        ex_st = ["fetch", [ker_p, ["where", ["steer", ["=", "in", _tlit_p(q_tok)], ["=", "in", _tlit_p(k_tok)]], 1]], "in", "'none"]
        sname = _slug_name("steer", [q_tok, k_tok], decode_token, used_names)
        gl_st = f"Q({_tok_label(q_tok, decode_token)}) --B--> K({_tok_label(k_tok, decode_token)}@{k_pk})"
        body.append(["define", sname, ex_st])
        gloss_map[sname] = gl_st
        u_st = [str(be["target"]), str(be["source"])]
        routed_st = [str(e["target"]) for e in out_by_src.get(str(be["target"]), ()) if str(e.get("side", "")) == "route"]
        u_st.extend(routed_st[:4])
        circuits.append(_CircuitEntry(
            name=sname, kind="prompt-steer", expr=ex_st, units=u_st, layers=[l_b],
            relp_score=float(be.get("score", 0.0)),
            bank_dof=_qk_pair_dof(lst.layers[l_b], h_b, qi_b, kj_b),
            expr_dof=shrdlu.expr_dof(ex_st),
            metrics={"basis": "steer", "q_pos": q_pk, "k_pos": k_pk, "q_tok": q_tok, "k_tok": k_tok, "routed_ov": len(routed_st)},
            is_hole=False, gloss=gl_st, layer=l_b, sublayer="btga", head=h_b,
            notes=f"prompt split-Q/K steer ({gl_st})",
        ))
        if len(seen_steer_pairs) >= 4:
            break

    # --- Step 6: Prompt-Level Causal Ablation Verification (Circuit vs. Random Non-Circuit Units!) ---
    rng = np.random.default_rng(cfg.seed)
    ab_circ: dict[str, torch.Tensor] = {}
    for unm in rep_unit_set:
        parts = unm.split()
        if len(parts) == 3 and parts[1] in ("OV", "MLP"):
            l_u = int(parts[0][1:])
            t_len = base_run.layers[l_u]["ov"].shape[1] if parts[1] == "OV" else base_run.layers[l_u]["mlp"].shape[1]
            ab_circ[unm] = torch.zeros((1, t_len), device=dev, dtype=dt)

    prompt_causal: dict[str, Any] = {
        "target_pos": t_pos,
        "ans_tok": ans_id,
        "ans_label": _tok_label(ans_id, decode_token),
        "dist_tok": dist_id,
        "dist_label": _tok_label(dist_id, decode_token),
        "base_margin": round(base_margin, 4),
        "n_circuit_units": len(ab_circ),
    }
    if ab_circ:
        lg_ab_c = interp.interpret(lst, x_dev, ablate=ab_circ, logits_only=True, prepared=prep).logits
        lg_c_t = lg_ab_c[0, t_pos].detach().float() if lg_ab_c.ndim == 3 else lg_ab_c[0].detach().float()
        c_margin = float((lg_c_t[ans_id] - lg_c_t[dist_id]).item()) if ans_id != dist_id else float(lg_c_t[ans_id].item())
        c_kl, _ = _kl_stats(lg_tgt.unsqueeze(0), lg_c_t.unsqueeze(0))
        prompt_causal["circuit_ablate_margin"] = round(c_margin, 4)
        prompt_causal["circuit_margin_drop"] = round(base_margin - c_margin, 4)
        prompt_causal["circuit_ablate_kl"] = round(c_kl, 5)

        # Matched-size random non-circuit control ablation
        all_ov_mlp = [u for u in unit_graph.active_units(lst) if u.split()[1] in ("OV", "MLP") and u not in ab_circ]
        if all_ov_mlp:
            k_r = min(len(ab_circ), len(all_ov_mlp))
            pick_r = rng.choice(len(all_ov_mlp), size=k_r, replace=False)
            ab_rand: dict[str, torch.Tensor] = {}
            for ri in pick_r.tolist():
                unm_r = all_ov_mlp[ri]
                parts_r = unm_r.split()
                l_r = int(parts_r[0][1:])
                t_len_r = base_run.layers[l_r]["ov"].shape[1] if parts_r[1] == "OV" else base_run.layers[l_r]["mlp"].shape[1]
                ab_rand[unm_r] = torch.zeros((1, t_len_r), device=dev, dtype=dt)
            lg_ab_r = interp.interpret(lst, x_dev, ablate=ab_rand, logits_only=True, prepared=prep).logits
            lg_r_t = lg_ab_r[0, t_pos].detach().float() if lg_ab_r.ndim == 3 else lg_ab_r[0].detach().float()
            r_margin = float((lg_r_t[ans_id] - lg_r_t[dist_id]).item()) if ans_id != dist_id else float(lg_r_t[ans_id].item())
            r_kl, _ = _kl_stats(lg_tgt.unsqueeze(0), lg_r_t.unsqueeze(0))
            prompt_causal["random_margin_drop"] = round(base_margin - r_margin, 4)
            prompt_causal["random_ablate_kl"] = round(r_kl, 5)

    # Assemble standalone `.shrdlu` prompt circuit program
    hole_ins = [c.name for c in circuits[:8]] or ["in"]
    combine_rules.append(["?", ["in", *hole_ins], ["out", C]])
    body.append(["combine", *combine_rules])

    prog = shrdlu.Program(
        arch=lst.arch,
        n=T,
        vocab=V,
        out=C,
        readout=lst.readout,
        causal=lst.causal,
        nope=(not lst.pos_embed),
        body=body,
        tokenizer=tok_id_p,
    )
    raw_text = shrdlu.format_program(prog)
    if gloss_map:
        out_lines = []
        for line in raw_text.splitlines():
            m_def = re.match(r"^\s*\(define(?:-rep)?\s+([^\s()]+)\b", line)
            if m_def and m_def.group(1) in gloss_map:
                line = f"{line}  ; {gloss_map[m_def.group(1)]}"
            out_lines.append(line)
        text = "\n".join(out_lines) + "\n"
    else:
        text = raw_text

    issues = shrdlu.check_program(prog)
    prov = [c.to_provenance() for c in circuits]
    rep_graph = _build_rep_graph(prov, all_edges, bos_ratios=bos_ratios)
    rep_graph["zooids"] = zooids
    rep_graph["spine"] = spine_reads

    n_all_active = max(1, len([u for u in unit_graph.active_units(lst) if u.split()[1] in ("OV", "MLP")]))
    hole_frac = max(0.0, min(1.0, 1.0 - len(rep_unit_set) / n_all_active))

    return DecompileResult(
        program=prog,
        text=text,
        provenance=prov,
        eval_agree=None,
        hole_fraction=round(hole_frac, 4),
        edges=all_edges,
        subcircuit_metrics=prompt_causal,
        rep_graph=rep_graph,
        stats={
            "pass": "prompt",
            "circuits_lifted": len(circuits),
            "zooids_traced": len(zooids),
            "edges_traced": len(all_edges),
            "rep_graph_summary": rep_graph["summary"],
            "prompt_causal": prompt_causal,
            "check_issues": issues,
            "elapsed_s": round(time.perf_counter() - t_start, 3),
        },
    )
