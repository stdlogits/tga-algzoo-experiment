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
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import asm, interp, lens, shrdlu, unit_graph
from .gdn_ops import causal_mask, fused_qkv_conv_silu_l2norm, gdn_decay, gdn_recurrence
from .runtime import resolve_eval_device_dtype

EPS = asm.EPS


# --- Configuration & Result Types ----------------------------------------------------------------

@dataclass
class DecompileConfig:
    """Unified thresholds, RelP unit budgets, and causal-gating knobs across all model scales."""

    # Causal gating & DOF compression
    min_causal_agree: float = 0.94     # minimum logit agreement (or R^2 for C=1) on held-out patch
    max_causal_kl: float = 0.18        # maximum KL(base || patched) (or 1-R^2 for C=1)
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
    causal_agree: float = 1.0
    causal_kl: float = 0.0
    control_agree: float = 0.0
    control_kl: float = 0.0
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
) -> shrdlu.StreamVal | None:
    """Evaluate a candidate shrdlu expression on batch `x` with current ledger bindings."""
    body: list[Any] = [["define", nm, ex] for nm, ex in extra_bindings]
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
        res = shrdlu.eval_program(prog, x, tokenizer=tok_obj, encode_token=encode_token, vocab_size=lst.out)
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
        D = lst.head_dim
        last = lst.readout == "last"
        every = slice(None)
        r = r_val.to(device=self.device, dtype=self.dtype)
        B_v = r.shape[0]
        T = self.T
        norm = lambda t: F.rms_norm(t, (lst.d,), None, EPS)

        for l in range(start_layer, L):
            pl = self.prep.layers[l]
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

    def metrics(self, patched_logits: torch.Tensor) -> tuple[float, float]:
        """Return `(tie_aware_agreement_or_r2, kl_or_nmse)` vs `base_logits_val`."""
        pl = patched_logits.detach().to(torch.float64)
        bl = self.base_logits_val
        if self.lst.out == 1:
            r2 = _r2(bl.cpu().numpy(), pl.cpu().numpy())
            return r2, max(0.0, 1.0 - r2)
        p_pred = pl.argmax(-1)
        b_pred = bl.argmax(-1)
        b_max = bl.amax(-1)
        b_at_p = bl.gather(-1, p_pred.unsqueeze(-1)).squeeze(-1)
        agree = float(((p_pred == b_pred) | ((b_max - b_at_p) < 1e-3)).float().mean().item())
        log_p = F.log_softmax(bl, dim=-1)
        log_q = F.log_softmax(pl, dim=-1)
        kl = float((self.base_probs_val * (log_p - log_q)).sum(-1).mean().item())
        return agree, max(0.0, kl)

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

        # 1. Symbolic patch in U_B
        r_sym = r_after - delta_true_val + delta_hat_val
        lg_sym = self.run_from_residual(next_l, next_sub, r_sym)
        sym_agree, sym_kl = self.metrics(lg_sym)

        # 2. Mean-ablation control in U_B (mean over BOTH batch and position so pure-position clocks like step-index aren't no-ops!)
        global_mu = delta_bank[:vs].mean(axis=(0, 1), keepdims=True)
        delta_mean = torch.as_tensor(global_mu, device=self.device, dtype=self.dtype).expand_as(delta_true_val)
        r_mean = r_after - delta_true_val + delta_mean
        lg_mean = self.run_from_residual(next_l, next_sub, r_mean)
        mean_agree, mean_kl = self.metrics(lg_mean)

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
        r_perm = r_after - delta_true_val + delta_perm_val
        lg_perm = self.run_from_residual(next_l, next_sub, r_perm)
        perm_agree, perm_kl = self.metrics(lg_perm)

        return {
            "subspace_r2": r2_sub,
            "causal_agree": sym_agree,
            "causal_kl": sym_kl,
            "mean_agree": mean_agree,
            "mean_kl": mean_kl,
            "ctrl_agree": perm_agree,
            "ctrl_kl": perm_kl,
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
        if top_mass < 0.55:
            return _KernelInfo(
                expr=["-select", sc_expr], score_expr=sc_expr, kind="-select", anti=True, soft=False,
                q_streams=sorted(used_q), k_streams=sorted(used_k), units=qk_units, bank_dof=qk_dof,
            )
        # Estimate temperature strictly over valid causal keys
        temp_est = 1.0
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
    D = lst.head_dim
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
    H, D, d = lst.heads, lst.head_dim, lst.d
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
            ag_max = float((sq_va.argmax(-1) == base_pred[va_sl]).mean())
            ag_min = float((sq_va.argmin(-1) == base_pred[va_sl]).mean())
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

    def to_provenance(self) -> dict[str, Any]:
        c_rule = (
            copy.deepcopy(self.expr)
            if (isinstance(self.expr, list) and self.expr and self.expr[0] in ("boost", "suppress", "copy"))
            else None
        )
        return {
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

# --- Memory-safe metrics & helpers ---------------------------------------------------------------

def _kl_and_agree(
    base_logits: torch.Tensor,
    alt_logits: torch.Tensor,
    pos_mask: torch.Tensor | None = None,
    *,
    chunk_size: int = 256,
) -> tuple[float, float]:
    """Compute `(mean_KL(base || alt), top1_agreement)` memory-safely (mask-first, chunked, MPS-safe)."""
    b_t = base_logits.detach()
    a_t = alt_logits.detach()
    if a_t.device != b_t.device:
        a_t = a_t.to(device=b_t.device)
    if pos_mask is not None and b_t.ndim == 3:
        m = pos_mask.to(device=b_t.device).bool()
        if m.any():
            b_flat = b_t[m]
            a_flat = a_t[m]
        else:
            b_flat = b_t.reshape(-1, b_t.shape[-1])
            a_flat = a_t.reshape(-1, a_t.shape[-1])
    else:
        b_flat = b_t.reshape(-1, b_t.shape[-1])
        a_flat = a_t.reshape(-1, a_t.shape[-1])
    n_tok = int(b_flat.shape[0])
    if n_tok == 0:
        return 0.0, 1.0
    calc_dt = torch.float64 if (b_flat.device.type == "cpu" and b_flat.shape[-1] < 4096) else torch.float32
    kl_sum = 0.0
    ag_sum = 0.0
    for s in range(0, n_tok, chunk_size):
        bc = b_flat[s : s + chunk_size].to(calc_dt)
        ac = a_flat[s : s + chunk_size].to(calc_dt)
        lp = F.log_softmax(bc, dim=-1)
        lq = F.log_softmax(ac, dim=-1)
        kl_sum += float((lp.exp() * (lp - lq)).sum(-1).sum().item())
        ag_sum += float((bc.argmax(-1) == ac.argmax(-1)).sum().item())
    return max(0.0, kl_sum / n_tok), ag_sum / n_tok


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
        dec_fn = lambda tid: tok_obj.decode([int(tid)])
    if enc_fn is None and tok_obj is not None:
        enc_fn = lambda s: list(tok_obj.encode(s, add_special_tokens=False))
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

    Enforces multi-document diversity (`min_docs`) on larger calibration corpora so single-document
    incidental stopwords cannot hijack `(in? in (...))` triggers.
    """
    hi = float(np.quantile(act_tr, q_hi))
    if hi <= 1e-4:
        return []
    fired = act_tr >= hi
    if int(fired.sum()) < min_count:
        return []
    tids, cnts = np.unique(x_tr[fired], return_counts=True)
    valid_t = tids >= 0
    tids, cnts = tids[valid_t], cnts[valid_t]
    if len(tids) == 0:
        return []

    is_2d = x_tr.ndim == 2 and act_tr.ndim == 2
    B_tr = int(x_tr.shape[0]) if is_2d else 1
    if min_docs is None:
        req_docs = 3 if B_tr >= 32 else (2 if B_tr >= 8 else 1)
    else:
        req_docs = max(1, int(min_docs))

    # Rank by enrichment * log1p(distinct_docs) so multi-document triggers outrank 1-doc repeats!
    scored: list[tuple[float, int, int]] = []
    bg = float(np.mean(np.abs(act_tr))) + 1e-6
    for t, c in zip(tids.tolist(), cnts.tolist()):
        if c < min_count:
            continue
        m_t = x_tr == t
        if is_2d and req_docs > 1:
            n_docs = int((fired & m_t).any(axis=1).sum())
            if n_docs < req_docs:
                continue
        else:
            n_docs = int((fired & m_t).any(axis=1).sum()) if is_2d else c
        ma = float(act_tr[m_t].mean())
        if ma > 2.2 * bg:
            scored.append((ma * math.log1p(max(1, n_docs)), int(t), int(c)))
    scored.sort(key=lambda z: -z[0])
    return [t for _, t, _ in scored[:max_tokens]]


def _build_ordered_token_families(
    V: int,
    decode_token: Callable[[int], str] | None,
) -> list[dict[str, Any]]:
    """Discover natural ordered / periodic token families directly from the tokenizer vocabulary.

    Returns families like `digit` (`"0".."9"`), `space_digit` (`" 0".." 9"`), `small_int`,
    `indent` (leading spaces), `month`, and `weekday` with `(name, tok_ids, vals, period)`.
    """
    if decode_token is None or V < 16:
        return []
    str_to_id: dict[str, int] = {}
    for tid in range(V):
        try:
            s = decode_token(tid)
        except Exception:
            continue
        if s and s not in str_to_id:
            str_to_id[s] = tid

    families: list[dict[str, Any]] = []

    def _add_fam(name: str, items: list[tuple[str, float]], *, min_len: int = 5, period: int | None = None) -> None:
        tids: list[int] = []
        vals: list[float] = []
        for s_k, v_k in items:
            if s_k in str_to_id:
                tids.append(str_to_id[s_k])
                vals.append(float(v_k))
        if len(tids) >= min_len:
            families.append({
                "name": name,
                "tok_ids": np.asarray(tids, dtype=np.int64),
                "vals": np.asarray(vals, dtype=np.float64),
                "period": period,
            })

    _add_fam("digit", [(str(k), k) for k in range(10)], min_len=8, period=10)
    _add_fam("space-digit", [(f" {k}", k) for k in range(10)], min_len=8, period=10)
    _add_fam("small-int", [(str(k), k) for k in range(20)], min_len=12, period=None)
    _add_fam("indent", [(" " * k, k) for k in range(1, 9)], min_len=4, period=None)
    months = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
    _add_fam("month", [(f" {m}", k) for k, m in enumerate(months)], min_len=10, period=12)
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    _add_fam("weekday", [(f" {d_s}", k) for k, d_s in enumerate(days)], min_len=7, period=7)
    return families


def _detect_value_manifold(
    s_read_vec: np.ndarray,
    act_tr: np.ndarray,
    act_va: np.ndarray,
    x_tr: np.ndarray,
    x_va: np.ndarray,
    families: list[dict[str, Any]],
    *,
    tlit_fn: Callable[[int], Any],
    min_weight_r2: float = 0.85,
    min_val_corr: float = 0.65,
) -> dict[str, Any] | None:
    """Weight-first ordered linear & Fourier-modular manifold detector in `S`-space (Detector A).

    Checks whether a unit's full-vocab `S`-lens read spectrum varies linearly (`a*v + b`) or
    periodically (`cos/sin(2πv/P)`) over a natural ordered token family, then verifies that
    held-out activations on `[vs:]` track that exact numeric/modular value!
    """
    if not families:
        return None
    sr = np.asarray(s_read_vec, dtype=np.float64).reshape(-1)
    sr_std = float(np.std(sr))
    if sr_std < 1e-8:
        return None

    best: dict[str, Any] | None = None
    best_score = 0.0
    for fam in families:
        tids = fam["tok_ids"]
        vals = fam["vals"]
        if int(tids.max()) >= sr.size:
            continue
        m_tr = np.isin(x_tr, tids)
        m_va = np.isin(x_va, tids)
        # Need >= 4 distinct values seen on train and >= 3 on val to avoid degenerate 2-point fits!
        if int(m_tr.sum()) < 6 or int(m_va.sum()) < 4:
            continue
        if len(set(x_tr[m_tr].tolist())) < 4 or len(set(x_va[m_va].tolist())) < 3:
            continue

        y_w = sr[tids]
        y_wc = y_w - y_w.mean()
        sst_w = float(np.sum(y_wc ** 2))
        if sst_w < 1e-10:
            continue

        # 1. Linear axis test in weight space
        X_lin = np.stack([vals, np.ones_like(vals)], axis=1)
        coef_l, *_ = np.linalg.lstsq(X_lin, y_w, rcond=None)
        yhat_l = X_lin @ coef_l
        r2_lin = 1.0 - float(np.sum((y_w - yhat_l) ** 2)) / sst_w
        span_z = abs(float(coef_l[0] * (vals.max() - vals.min()))) / sr_std

        # Map tokens -> numeric values on train/val
        lut = {int(t): float(v) for t, v in zip(tids.tolist(), vals.tolist())}
        v_tr = np.zeros_like(act_tr, dtype=np.float64)
        v_va = np.zeros_like(act_va, dtype=np.float64)
        for t_i, v_i in lut.items():
            v_tr[x_tr == t_i] = v_i
            v_va[x_va == t_i] = v_i

        def _corr_on(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
            av, bv = a[m], b[m]
            ac, bc = av - av.mean(), bv - bv.mean()
            den = float(np.linalg.norm(ac) * np.linalg.norm(bc))
            return float(np.dot(ac, bc) / den) if den > 1e-12 else 0.0

        if r2_lin >= min_weight_r2 and span_z >= 2.0:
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

        # 2. Circular / modular Fourier axis test in weight space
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
                mv_tr = np.mod(v_tr, P)
                mv_va = np.mod(v_va, P)
                # Correlate against the exact modular Fourier coordinate predicted from weight phase
                phi = math.atan2(float(coef_f[1]), float(coef_f[0]))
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

    # Index real incoming AND outgoing signed RelP edges from `unit_graph.trace_listing`!
    in_edges_by_target: dict[str, list[dict[str, Any]]] = {}
    out_edges_by_source: dict[str, list[dict[str, Any]]] = {}
    for e in ug_edges:
        in_edges_by_target.setdefault(str(e["target"]), []).append(e)
        out_edges_by_source.setdefault(str(e["source"]), []).append(e)

    prep = interp.prepare_listing(lst, dev, dt, logits_only=False)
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

    # Chunked GPU streaming when B > chunk_size so 128–512 docs run without OOM on 4090!
    if B <= cs_eval:
        base_run = interp.interpret(
            lst, x_dev, dtype=dt, device=dev, prepared=prep,
            inject_resid=_slice_override(inject_resid, 0, B, B) if inject_resid else None,
        )
    else:
        sub_runs = [
            interp.interpret(
                lst, x_dev[s : s + cs_eval], dtype=dt, device=dev, prepared=prep,
                inject_resid=_slice_override(inject_resid, s, min(B, s + cs_eval), B) if inject_resid else None,
            )
            for s in range(0, B, cs_eval)
        ]
        # Concatenate compactly: keep logits on `dev` in `dt` when <= 1.5 GiB (avoids slow CPU KL!),
        # while storing heavy layer activation caches on CPU to cap peak VRAM at O(chunk_size).
        est_lg_bytes = B * T * int(sub_runs[0].logits.shape[-1]) * sub_runs[0].logits.element_size()
        lg_dev = dev if (dev.type != "cpu" and est_lg_bytes <= 1_500_000_000) else torch.device("cpu")
        lg_all = torch.cat([r.logits.detach().to(lg_dev) for r in sub_runs], dim=0)
        res_all = {k: torch.cat([r.resid[k].detach().cpu() for r in sub_runs], dim=0) for k in sub_runs[0].resid}
        ly_all = [
            {
                k: (
                    torch.cat([r.layers[li][k].detach().cpu() for r in sub_runs], dim=0)
                    if isinstance(v, torch.Tensor)
                    else v
                )
                for k, v in sub_runs[0].layers[li].items()
            }
            for li in range(L)
        ]
        base_run = interp.Run(logits=lg_all, resid=res_all, layers=ly_all, writes={}, units={})

    base_logits_tr = base_run.logits[:vs]
    base_logits_val = base_run.logits[vs:]

    def _tr_logits(
        *,
        ablate: dict | None = None,
        patch_route: dict | None = None,
        patch_B: dict | None = None,
    ) -> torch.Tensor:
        """Chunked GPU train logits matching `base_logits_tr.device`."""
        n_t = int(x_tr_dev.shape[0])
        if n_t <= cs_eval and base_logits_tr.device == dev:
            return interp.interpret(
                lst, x_tr_dev,
                ablate=_slice_override(ablate, 0, n_t, n_t),
                patch_route=_slice_override(patch_route, 0, n_t, n_t),
                patch_B=patch_B,
                inject_resid=_slice_override(inj_tr, 0, n_t, n_t) if inj_tr else None,
                logits_only=True, prepared=prep,
            ).logits
        chunks = []
        for s in range(0, n_t, cs_eval):
            e = min(n_t, s + cs_eval)
            lg_c = interp.interpret(
                lst, x_tr_dev[s:e],
                ablate=_slice_override(ablate, s, e, n_t),
                patch_route=_slice_override(patch_route, s, e, n_t),
                patch_B=patch_B,
                inject_resid=_slice_override(inj_tr, s, e, n_t) if inj_tr else None,
                logits_only=True, prepared=prep,
            ).logits
            chunks.append(lg_c.detach().to(base_logits_tr.device))
        return torch.cat(chunks, dim=0)

    def _val_logits(
        *,
        ablate: dict | None = None,
        patch_route: dict | None = None,
        patch_B: dict | None = None,
    ) -> torch.Tensor:
        """Chunked GPU validation logits matching `base_logits_val.device` (O(chunk_size) VRAM!)."""
        n_v = int(x_val.shape[0])
        if n_v <= cs_eval and base_logits_val.device == dev:
            return interp.interpret(
                lst, x_val,
                ablate=_slice_override(ablate, 0, n_v, n_v),
                patch_route=_slice_override(patch_route, 0, n_v, n_v),
                patch_B=patch_B,
                inject_resid=_slice_override(inj_va, 0, n_v, n_v) if inj_va else None,
                logits_only=True, prepared=prep,
            ).logits
        chunks = []
        for s in range(0, n_v, cs_eval):
            e = min(n_v, s + cs_eval)
            lg_c = interp.interpret(
                lst, x_val[s:e],
                ablate=_slice_override(ablate, s, e, n_v),
                patch_route=_slice_override(patch_route, s, e, n_v),
                patch_B=patch_B,
                inject_resid=_slice_override(inj_va, s, e, n_v) if inj_va else None,
                logits_only=True, prepared=prep,
            ).logits
            chunks.append(lg_c.detach().to(base_logits_val.device))
        return torch.cat(chunks, dim=0)

    # Precompute W_U Gram `[d, d]` and device-resident W_U/W_E for fast batched lens reads!
    W_U_dev = prep.reads.float()          # [V, d]
    W_E_dev = prep.embed.float()          # [V, d]
    G_U = (W_U_dev.T @ W_U_dev).detach().cpu().numpy().astype(np.float64)
    W_U_np = lst.reads.astype(np.float32)
    wu_rms_col = math.sqrt(max(0.0, float(np.trace(G_U)) / max(1, d)))
    r_out_all = base_run.resid["output"].detach().float().cpu().numpy().astype(np.float64)
    rho_out_tr = float(np.median(np.sqrt(np.mean(r_out_all[:vs] ** 2, axis=-1) + EPS)))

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

    def _s_write_proj(l: int, site: str, vec_d: np.ndarray) -> np.ndarray:
        """Project write vector `vec_d` `[d]` to input token space `(tok V)` via `Σ_l^{-1}` + S-lens."""
        if rs_lenses is not None:
            return rs_lenses.s_write(l, site, vec_d, W_E_dev)
        v_t = torch.as_tensor(vec_d.astype(np.float32), device=dev)
        return (W_E_dev @ v_t).detach().cpu().numpy()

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

    def _s_lens_top(l: int, site: str, cov_d: np.ndarray, k: int = 8) -> list[int]:
        """Top-k input token IDs driving covector `cov_d` `[d]` via S-lens."""
        sc = _s_read_proj(l, site, cov_d)
        kk = min(k, len(sc))
        idx = np.argpartition(-sc, kk - 1)[:kk]
        idx = idx[np.argsort(-sc[idx])]
        return [int(i) for i in idx.tolist()]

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

    def _layer_draft_top1(l: int, site: str, chunk: int = 512) -> np.ndarray:
        """Chunked R-lens draft top-1 output prediction `[B, T]` entering `(l, site)`."""
        key = (l, site)
        if key in draft_top1_cache:
            return draft_top1_cache[key]
        r_site = base_run.resid[f"L{l} {site}"].detach().float().to(dev)  # [B, T, d]
        if rs_lenses is not None:
            R_m = torch.as_tensor(
                (rs_lenses.R_attn[l] if site == "attn" else rs_lenses.R_mlp[l]).astype(np.float32),
                device=dev,
            )
            r_eff = r_site @ R_m.T
        else:
            r_eff = r_site * _bank_readout_w(l)
        r_flat = r_eff.reshape(-1, d)
        n_tok = int(r_flat.shape[0])
        out_ids = np.empty(n_tok, dtype=np.int64)
        for s in range(0, n_tok, chunk):
            lg_c = r_flat[s : s + chunk] @ W_U_dev.T
            out_ids[s : s + chunk] = lg_c.argmax(dim=-1).detach().cpu().numpy()
        res = out_ids.reshape(B, T)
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
    sel_ov_units = [z for z in ov_rank[: cfg.top_k_ov_units] if z[0] >= cfg.min_relp_frac * max_ov_sc]

    mlp_rank: list[tuple[float, int, int]] = []  # (relp, l, m)
    if lst.mlp_dim > 0 and l_lo < l_hi:
        ms = scores["mlp"][l_lo:l_hi]
        max_m_sc = float(ms.max()) if ms.size else 1.0
        n_pick = min(top_k_mlp_units, ms.size)
        flat_idx = np.argsort(-ms.reshape(-1))[:n_pick]
        for fi in flat_idx.tolist():
            li_rel, mi = divmod(fi, lst.mlp_dim)
            li = l_lo + li_rel
            sc = float(ms[li_rel, mi])
            if sc > 0 and sc >= cfg.min_relp_frac * max(max_m_sc, 1e-12):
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
        ov_lg_sub = _val_logits(ablate=ab_ov_only)
        ov_kl, ov_ag = _kl_and_agree(base_logits_val, ov_lg_sub, pm_val)
        subcircuit_metrics["kept_ov_units_kl"] = round(ov_kl, 5)
        subcircuit_metrics["kept_ov_units_agree"] = round(ov_ag, 4)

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
    ordered_families = _build_ordered_token_families(V, decode_token)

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
        if ly.mixer != "bgdn":
            continue
        ov_tr_np = base_run.layers[l]["ov"][:vs].detach().float().cpu().numpy().reshape(-1, ly.heads * ly.head_dim)
        kurt = _excess_kurtosis(ov_tr_np)
        rms = np.sqrt(np.mean(ov_tr_np ** 2, axis=0))
        k_score = rms * np.clip(kurt, 0.0, 250.0)
        for u in np.argsort(-k_score)[: max(2, min(6, ly.heads * ly.head_dim))].tolist():
            h, c = divmod(int(u), ly.head_dim)
            if (l, h, c) not in bgdn_ov_pool and rms[u] > 0.05 and kurt[u] >= 12.0:
                bgdn_ov_pool[(l, h, c)] = float(scores["ov"][l, h, c])

    for (l, h, c), sc_u in sorted(bgdn_ov_pool.items(), key=lambda kv: -kv[1]):
        ly = lst.layers[l]
        u = h * ly.head_dim + c
        act_all = base_run.layers[l]["ov"][:, :, u].detach().float().cpu().numpy().astype(np.float64)
        act_tr, act_va = act_all[:vs], act_all[vs:]
        # Bipolar pole-splitting: test BOTH + and - poles whenever secondary pole is substantial!
        p_max, n_max = float(act_tr.max()), float(abs(act_tr.min()))
        pole_signs = [1] if p_max >= n_max else [-1]
        if min(p_max, n_max) >= max(1.0, 0.35 * max(p_max, n_max)):
            pole_signs.append(-pole_signs[0])
        alpha_h = base_run.layers[l]["alpha"][:, :, h].detach().float().cpu().numpy().astype(np.float64)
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
                pos_tr = np.isin(x_tr, pos_toks)
                neg_tr = np.isin(x_tr, neg_toks)
                pos_va = np.isin(x_va, pos_toks)
                neg_va = np.isin(x_va, neg_toks)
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
                            ov_tr_u = base_run.layers[l]["ov"][:vs, :, u]
                            mu_u = torch.full((1, T), float(ov_tr_u.mean().item()), device=dev, dtype=ov_tr_u.dtype)
                            lg_ab = _val_logits(ablate={f"L{l} OV {h}.{c}": mu_u})
                            kl_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(act_m_va, device=dev))
                            kl_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~act_m_va, device=dev))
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
            vm_ov = _detect_value_manifold(
                _s_read_proj(l, "attn", ly.ov[h, c, 1] * v_conv_sc),
                act_tr, act_va, x_tr, x_va, ordered_families, tlit_fn=_tlit,
            )
            if vm_ov is not None:
                m_va_vm = vm_ov["mask_va"]
                if m_va_vm.any() and (~m_va_vm).any():
                    ov_tr_u = base_run.layers[l]["ov"][:vs, :, u]
                    mu_u = torch.full((1, T), float(ov_tr_u.mean().item()), device=dev, dtype=ov_tr_u.dtype)
                    lg_ab = _val_logits(ablate={f"L{l} OV {h}.{c}": mu_u})
                    kl_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(m_va_vm, device=dev))
                    kl_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~m_va_vm, device=dev))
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

        for sgn in pole_signs:
            a_tr_p = act_tr * sgn
            a_va_p = act_va * sgn
            wv_eff = ly.ov[h, c, 1] * sgn * v_conv_sc
            wo_eff = ly.ov[h, c, 2] * sgn
            s_v_toks = _s_lens_top(l, "attn", wv_eff, k=6)
            u_s = _s_write_proj(l, "attn", wo_eff)
            pol_s, tgt_s, ef_s, _ = _select_sharp_targets(u_s, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
            u_r = _r_write_proj(l, "attn", wo_eff)
            pol_r, tgt_r, ef_r, mean_r = _select_sharp_targets(u_r, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
            ov_basis = _classify_basis(False, pol_s, pol_r)

            trig0 = _top_firing_tokens(a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)
            x_tr_lag = _lag_arr(x_tr, v_lag) if (1 <= v_lag < T) else x_tr
            trig_lag = _top_firing_tokens(a_tr_p, x_tr_lag, max_tokens=cfg.max_set_tokens) if (1 <= v_lag < T) else []

            # --- Sub-family 1a: Conjunctive Conv Bigram (`(and (in? (shift k tok) V_set) (in? tok G_set))`) ---
            if 1 <= v_lag < T and v_lf >= 0.65 and trig_lag and trig0:
                x_va_lag = _lag_arr(x_va, v_lag)
                conj_tr = np.isin(x_tr_lag, trig_lag[:4]) & np.isin(x_tr, trig0[:4])
                conj_va = np.isin(x_va_lag, trig_lag[:4]) & np.isin(x_va, trig0[:4])
                if conj_tr.sum() >= 2 and conj_va.sum() >= 2 and (~conj_va).any():
                    m_in_va = float(a_va_p[conj_va].mean())
                    m_out_va = float(np.mean(np.abs(a_va_p[~conj_va])))
                    if m_in_va > 4.0 * (m_out_va + 1e-4):
                        ov_tr_u = base_run.layers[l]["ov"][:vs, :, u]
                        off_val = ov_tr_u[torch.as_tensor(~conj_tr, device=ov_tr_u.device)].mean() if (~conj_tr).any() else ov_tr_u.mean()
                        mu_u = torch.full((1, T), float(off_val.item()), device=dev, dtype=ov_tr_u.dtype)
                        lg_ab = _val_logits(ablate={f"L{l} OV {h}.{c}": mu_u})
                        kl_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(conj_va, device=dev))
                        kl_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~conj_va, device=dev))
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
                                }

                                if pol_r in ("boost", "suppress") and tgt_r:
                                    w_eff = _round_clean(abs(float(a_tr_p[conj_tr].mean()) * mean_r / max(rho_out_tr, 1e-6)))
                                    if float(w_eff) > 0.05:
                                        combine_rules.append(([pol_r, cname, _out_tgt(tgt_r), w_eff], _gloss_tokens(tgt_r[:4], decode_token)))
                                continue

            # --- Sub-family 1b: Monosemantic Decaying State / Topic / Syntactic OV Channel ---
            # Weight-first spectral S-lens fallback when activation triggers are sparse/empty!
            if not trig0 and V >= 64:
                spec_ov = _spectral_s_read_tokens(_s_read_proj(l, "attn", ly.ov[h, c, 1] * sgn), max_tokens=min(12, cfg.max_set_tokens + 4))
                if spec_ov:
                    trig0 = spec_ov
            if trig0:
                va_in = np.isin(x_va, trig0)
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
        va_in = np.isin(x_va, trig_merged)
        if not (va_in.any() and (~va_in).any()):
            continue
        # Causal bank ablation to inactive train baseline on held-out [vs:]
        tr_in_ov = np.isin(x_tr, trig_merged)
        ab_grp = {}
        for g in grp:
            ov_tr_u = base_run.layers[g["l"]]["ov"][:vs, :, g["u"]]
            off_val = ov_tr_u[torch.as_tensor(~tr_in_ov, device=ov_tr_u.device)].mean() if (~tr_in_ov).any() else ov_tr_u.mean()
            ab_grp[f"L{g['l']} OV {g['h']}.{g['c']}"] = torch.full((1, T), float(off_val.item()), device=dev, dtype=ov_tr_u.dtype)
        lg_ab = _val_logits(ablate=ab_grp)
        kl_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(va_in, device=dev))
        kl_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~va_in, device=dev))
        if kl_on <= max(1e-5, 1.25 * kl_off):
            continue

        # Constructive dual S-lens & R-lens write sums across the unified OV bank!
        u_s_sum = np.zeros(V, dtype=np.float64)
        u_sum = np.zeros(C, dtype=np.float64)
        for g in grp:
            a_sc = float(g["act_tr"][np.isin(x_tr, trig_merged)].mean())
            u_s_sum += a_sc * _s_write_proj(g["l"], "attn", g["wo"])
            u_sum += a_sc * _r_write_proj(g["l"], "attn", g["wo"])
        pol_sg, tgt_sg, ef_sg, _ = _select_sharp_targets(u_s_sum, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
        pol_g, tgt_g, ef_g, mean_g = _select_sharp_targets(u_sum, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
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
        tr_in_g = np.isin(x_tr, trig_merged)
        stream_info[cname] = {
            "kind": "real" if ckind == "topic-state" else "bool",
            "act_tr": grp_act_tr, "act_va": grp_act_va,
            "bool_tr": tr_in_g, "bool_va": va_in, "gloss": gl,
            "decay": float(min(0.995, a_med_g)) if ckind == "topic-state" else 0.0,
        }
        for g in grp:
            claimed_ov.add((g["l"], g["h"], g["c"]))
            lifted_unit_dof[f"L{g['l']} OV {g['h']}.{g['c']}"] = g["dof"]
            unit_to_stream[f"L{g['l']} OV {g['h']}.{g['c']}"] = cname
        if pol_g in ("boost", "suppress") and tgt_g:
            # Calibrate logit weight to match `accum~`'s symbolic scale (so high-decay `accum~` doesn't blow up!)
            acc_scale = 1.0
            if ckind == "topic-state":
                p_trig = float(np.isin(x_tr, trig_merged).mean())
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
        if ly.mixer != "bgdn":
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
        alpha = base_run.layers[l]["alpha"][:, :, h].detach().float().cpu().numpy().astype(np.float64)
        beta = base_run.layers[l]["beta"][:, :, h].detach().float().cpu().numpy().astype(np.float64)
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
            lg_ab = _val_logits(ablate=ab_ch)
            ab_kl, _ = _kl_and_agree(base_logits_val, lg_ab, pm_val)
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
                tm_va = np.isin(x_va, trig_ids)
                if tm_va.any() and (~tm_va).any():
                    a_on, a_off = float(alpha[vs:][tm_va].mean()), float(alpha[vs:][~tm_va].mean())
                    b_on, b_off = float(beta[vs:][tm_va].mean()), float(beta[vs:][~tm_va].mean())
                    if a_on < 0.25 and a_off > 0.55 and b_on >= 0.30 and b_on >= 0.50 * b_off:
                        a_hi = float(np.median(alpha[:vs][~np.isin(x_tr, trig_ids)]))
                        a_sym = np.where(tm_va, 0.0, a_hi).astype(np.float32)
                        ctrl_m = rng.permutation(tm_va.reshape(-1)).reshape(tm_va.shape)
                        a_ctrl = np.where(ctrl_m, 0.0, a_hi).astype(np.float32)
                        lg_sym = _val_logits(ablate={f"L{l} ALPHA {h}": torch.as_tensor(a_sym, device=dev)})
                        lg_ctrl = _val_logits(ablate={f"L{l} ALPHA {h}": torch.as_tensor(a_ctrl, device=dev)})
                        sym_kl, _ = _kl_and_agree(base_logits_val, lg_sym, pm_val)
                        ctrl_kl, _ = _kl_and_agree(base_logits_val, lg_ctrl, pm_val)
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
            qr = base_run.layers[l]["q_routed"][:, :, h].detach().float().cpu().numpy().astype(np.float64)
            kh = base_run.layers[l]["k"][:, :, h].detach().float().cpu().numpy().astype(np.float64)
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
                    lg_nw = _val_logits(
                        ablate={f"L{l} BETA {h}": torch.zeros((x_val.shape[0], T), device=dev, dtype=torch.float32)},
                    )
                    nw_kl, _ = _kl_and_agree(base_logits_val, lg_nw, pm_val)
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
                            ov_tr_kv = base_run.layers[l]["ov"][:vs, :, h * D : (h + 1) * D].detach().float().cpu().numpy().astype(np.float64)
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
        A_tr = base_run.layers[l]["A"][:vs, h].detach().float().cpu().numpy().astype(np.float64)
        r_in_tr = base_run.resid[f"L{l} attn"][:vs].to(dev)
        r_in_va = base_run.resid[f"L{l} attn"][vs:].to(dev)
        Wv_h = torch.as_tensor(ly.ov[h, :, 1], device=dev, dtype=r_in_va.dtype)
        v_h_tr = F.rms_norm(r_in_tr, (d,), None, EPS) @ Wv_h.T  # [Bs, T, D]
        v_h_va = F.rms_norm(r_in_va, (d,), None, EPS) @ Wv_h.T  # [Bv, T, D]
        ov_tr_h = base_run.layers[l]["ov"][:vs, :, h * D : (h + 1) * D].detach().float().cpu().numpy().astype(np.float64)

        def _patch_ch_route_val(A_sym_np: np.ndarray, A_ctrl_np: np.ndarray, chs: list[int], mask_np: np.ndarray) -> tuple[float, float]:
            o_s = torch.matmul(torch.as_tensor(A_sym_np, device=dev, dtype=r_in_va.dtype), v_h_va)
            o_c = torch.matmul(torch.as_tensor(A_ctrl_np, device=dev, dtype=r_in_va.dtype), v_h_va)
            pr_s = {(l, h, c): o_s[:, :, c] for c in chs}
            pr_c = {(l, h, c): o_c[:, :, c] for c in chs}
            lg_s = _val_logits(patch_route=pr_s)
            lg_c = _val_logits(patch_route=pr_c)
            mt = torch.as_tensor(mask_np, device=base_logits_val.device, dtype=torch.bool)
            if pm_val is not None:
                both = mt & pm_val.to(base_logits_val.device).bool()
                mt = both if both.any() else mt
            s_kl, _ = _kl_and_agree(base_logits_val, lg_s, mt)
            c_kl, _ = _kl_and_agree(base_logits_val, lg_c, mt)
            return s_kl, c_kl

        def _ctrl_logits_tr(A_ctrl_np: np.ndarray, chs: list[int]) -> torch.Tensor:
            o_c = torch.matmul(torch.as_tensor(A_ctrl_np, device=dev, dtype=r_in_tr.dtype), v_h_tr)
            pr_c = {(l, h, c): o_c[:, :, c] for c in chs}
            return _tr_logits(patch_route=pr_c)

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
                    lg_c_tr = _ctrl_logits_tr(A_ctrl_tr, chs)
                    mt_ind_tr = has_ind_tr & (pm_tr.detach().cpu().numpy().astype(bool) if pm_tr is not None else True)
                    if not mt_ind_tr.any():
                        mt_ind_tr = has_ind_tr
                    bi_m, ti_m = np.where(mt_ind_tr)
                    cop_m = x_tr[bi_m, s_star_tr[bi_m, ti_m]]
                    vm_m = (cop_m >= 0) & (cop_m < C)
                    if vm_m.any():
                        bt_t = torch.as_tensor(bi_m[vm_m], device=dev, dtype=torch.long)
                        tt_t = torch.as_tensor(ti_m[vm_m], device=dev, dtype=torch.long)
                        ct_t = torch.as_tensor(cop_m[vm_m], device=dev, dtype=torch.long)
                        causal_dl = float((base_logits_tr[bt_t, tt_t, ct_t].float() - lg_c_tr[bt_t, tt_t, ct_t].float()).mean().item())
                    else:
                        causal_dl = 0.0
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
                    lg_c_tr = _ctrl_logits_tr(A_ctrl_tr, chs)
                    mt_dup_tr = has_dup_tr & (pm_tr.detach().cpu().numpy().astype(bool) if pm_tr is not None else True)
                    if not mt_dup_tr.any():
                        mt_dup_tr = has_dup_tr
                    bi_m, ti_m = np.where(mt_dup_tr)
                    dt_m = x_tr[bi_m, ti_m]
                    vm_m = (dt_m >= 0) & (dt_m < C)
                    if vm_m.any():
                        bt_t = torch.as_tensor(bi_m[vm_m], device=dev, dtype=torch.long)
                        tt_t = torch.as_tensor(ti_m[vm_m], device=dev, dtype=torch.long)
                        dt_t = torch.as_tensor(dt_m[vm_m], device=dev, dtype=torch.long)
                        causal_dl = float((base_logits_tr[bt_t, tt_t, dt_t].float() - lg_c_tr[bt_t, tt_t, dt_t].float()).mean().item())
                    else:
                        causal_dl = 0.0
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
        mv = np.isin(x_va, toks)
        if not (mv.any() and (~mv).any()):
            return None
        if float(a_va[mv].mean()) <= 2.2 * (float(np.mean(np.abs(a_va[~mv]))) + 1e-4):
            return None
        return {"rep": None, "expr": _in_set("in", toks), "toks": toks, "mask_va": mv, "gloss": _gloss_tokens(toks[:3], decode_token), "edge_share": 0.0}

    raw_pairs: list[dict[str, Any]] = []
    for cred, l, h, qi, kj, bval, sgn_cred in attn_pair_cands[: cfg.top_k_attn_pairs]:
        ly = lst.layers[l]
        qa_tr = base_run.layers[l]["q"][:vs, :, h, qi].detach().float().cpu().numpy().astype(np.float64)
        qa_va = base_run.layers[l]["q"][vs:, :, h, qi].detach().float().cpu().numpy().astype(np.float64)
        ka_tr = base_run.layers[l]["k"][:vs, :, h, kj].detach().float().cpu().numpy().astype(np.float64)
        ka_va = base_run.layers[l]["k"][vs:, :, h, kj].detach().float().cpu().numpy().astype(np.float64)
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
            qm_va = np.isin(x_va, q_merged)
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
            km_va = np.isin(x_va, k_merged)
            k_gl = _gloss_tokens(k_merged[:3], decode_token)

        has_k = (np.cumsum(km_va.astype(np.int32), axis=1) > 0) if lst.causal else np.broadcast_to(km_va.any(axis=1, keepdims=True), km_va.shape)
        pair_active = qm_va & has_k
        if not (pair_active.any() and (~pair_active).any()):
            continue
        pb_dict = {(p["l"], p["h"], p["qi"], p["kj"]): 0.0 for p in pgrp}
        lg_z = _val_logits(patch_B=pb_dict)
        kl_on, _ = _kl_and_agree(base_logits_val, lg_z, torch.as_tensor(pair_active, device=dev))
        kl_off, _ = _kl_and_agree(base_logits_val, lg_z, torch.as_tensor(~pair_active, device=dev))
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

    # =============================================================================================
    # FAMILY 5: Dual S/R-Lens MLP-Pole Circuits Across ALL Layers
    #   - Early/mid `S->S` input-space MLP features (feed downstream layers via RelP edges!)
    #   - Topological `S->R` / `S->S+R` rules with hierarchical RelP edges (OV->MLP & MLP->MLP!)
    #   - Late `R->R` output-space draft refinement rules `(combine draft (suppress/boost ...))`!
    # =============================================================================================
    null_temp_units: list[tuple[int, int, float]] = []
    mlp_s_feat_cands: list[dict[str, Any]] = []
    mlp_mono_cands: list[dict[str, Any]] = []
    mlp_r_refine_cands: list[dict[str, Any]] = []
    # Keep track of unlifted high-RelP MLP poles for Family 6 superposition resolution!
    superposed_mlp_pool: list[tuple[float, int, int, int]] = []  # (relp, l, m, sgn)

    for sc, l, m in mlp_rank:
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

        act_all = base_run.layers[l]["mlp"][:, :, m].detach().float().cpu().numpy().astype(np.float64)
        act_tr, act_va = act_all[:vs], act_all[vs:]
        # --- Detector A (MLP): Ordered / Circular Value Manifold in S-space ---
        if ordered_families:
            w_rd_m = ly.mlp[m, 0].astype(np.float64) + ly.mlp[m, 1].astype(np.float64)
            vm_m = _detect_value_manifold(
                _s_read_proj(l, "mlp", w_rd_m),
                act_tr, act_va, x_tr, x_va, ordered_families, tlit_fn=_tlit,
            )
            if vm_m is not None:
                m_va_vm = vm_m["mask_va"]
                if m_va_vm.any() and (~m_va_vm).any():
                    mt_vm = base_run.layers[l]["mlp"][:vs, :, m]
                    mu_m = torch.full((1, T), float(mt_vm.mean().item()), device=dev, dtype=mt_vm.dtype)
                    lg_ab = _val_logits(ablate={f"L{l} MLP {m}": mu_m})
                    kl_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(m_va_vm, device=dev))
                    kl_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~m_va_vm, device=dev))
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

        any_mono = False
        for sgn in pole_signs:
            a_tr_p, a_va_p = act_tr * sgn, act_va * sgn
            u_s = _s_write_proj(l, "mlp", wd * sgn)
            pol_s, tgt_s, ef_s, _ = _select_sharp_targets(u_s, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
            u_r = _r_write_proj(l, "mlp", wd * sgn)
            pol_r, tgt_r, ef_r, mean_r = _select_sharp_targets(u_r, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
            trig0 = _top_firing_tokens(a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)

            sel_tok_tr = 0.0
            if trig0:
                tm_tr = np.isin(x_tr, trig0)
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
                    dm_tr = np.isin(draft_tr, r_trig)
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
                            dm_va = np.isin(draft_va, r_trig)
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
            # Weight-first spectral S-lens class fallback for sparse/monosemantic units!
            if not is_r_refine and not trig0 and V >= 64:
                spec_m = _spectral_s_read_tokens(_s_read_proj(l, "mlp", _mlp_read_dir(l, m, sgn)), max_tokens=min(12, cfg.max_set_tokens + 4))
                if spec_m:
                    trig0 = spec_m
            if not is_r_refine and trig0:
                va_in = np.isin(x_va, trig0)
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
        va_in = np.isin(x_va, trig_s)
        if not (va_in.any() and (~va_in).any()):
            continue
        tr_in_s = np.isin(x_tr, trig_s)
        ab_grp = {}
        for g in grp:
            mt = base_run.layers[g["l"]]["mlp"][:vs, :, g["m"]]
            ov_f = mt[torch.as_tensor(~tr_in_s, device=mt.device)].mean() if (~tr_in_s).any() else mt.mean()
            ab_grp[f"L{g['l']} MLP {g['m']}"] = torch.full((1, T), float(ov_f.item()), device=dev, dtype=mt.dtype)
        lg_ab = _val_logits(ablate=ab_grp)
        kl_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(va_in, device=dev))
        kl_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~va_in, device=dev))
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
            "bool_tr": np.isin(x_tr, trig_s), "bool_va": va_in, "gloss": gl,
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
        va_in = np.isin(x_va, trig_m)
        if not (va_in.any() and (~va_in).any()):
            continue
        tr_in_m = np.isin(x_tr, trig_m)
        ab_grp = {}
        for g in grp:
            mt = base_run.layers[g["l"]]["mlp"][:vs, :, g["m"]]
            ov_f = mt[torch.as_tensor(~tr_in_m, device=mt.device)].mean() if (~tr_in_m).any() else mt.mean()
            ab_grp[f"L{g['l']} MLP {g['m']}"] = torch.full((1, T), float(ov_f.item()), device=dev, dtype=mt.dtype)
        lg_ab = _val_logits(ablate=ab_grp)
        kl_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(va_in, device=dev))
        kl_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~va_in, device=dev))
        if kl_on <= max(1e-5, 1.3 * kl_off):
            continue

        u_s_sum = np.zeros(V, dtype=np.float64)
        u_sum = np.zeros(C, dtype=np.float64)
        for g in grp:
            a_sc = float(g["act_tr"][np.isin(x_tr, trig_m)].mean())
            u_s_sum += a_sc * _s_write_proj(g["l"], "mlp", g["wd"])
            u_sum += a_sc * _r_write_proj(g["l"], "mlp", g["wd"])
        pol_sg, tgt_sg, ef_sg, _ = _select_sharp_targets(u_s_sum, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
        pol_g, tgt_g, ef_g, mean_g = _select_sharp_targets(u_sum, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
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
                            kl_s_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(sv_va, device=dev))
                            kl_s_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~sv_va, device=dev))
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
                    kl_s_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(sv_va, device=dev))
                    kl_s_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~sv_va, device=dev))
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
                "bool_tr": np.isin(x_tr, trig_m), "bool_va": va_in,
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
        va_in = np.isin(draft_ref_va, r_trig_m)
        if not (va_in.any() and (~va_in).any()):
            continue
        tr_in = np.isin(draft_ref_tr, r_trig_m)
        if not tr_in.any():
            continue
        ab_grp = {}
        for g in grp:
            mt = base_run.layers[g["l"]]["mlp"][:vs, :, g["m"]]
            ov_f = mt[torch.as_tensor(~tr_in, device=mt.device)].mean() if (~tr_in).any() else mt.mean()
            ab_grp[f"L{g['l']} MLP {g['m']}"] = torch.full((1, T), float(ov_f.item()), device=dev, dtype=mt.dtype)
        lg_ab = _val_logits(ablate=ab_grp)
        kl_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(va_in, device=dev))
        kl_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~va_in, device=dev))
        if kl_on <= max(1e-5, 1.3 * kl_off):
            continue
        u_s_sum = np.zeros(V, dtype=np.float64)
        u_sum = np.zeros(C, dtype=np.float64)
        for g in grp:
            a_sc = float(g["act_tr"][tr_in].mean())
            u_s_sum += a_sc * _s_write_proj(g["l"], "mlp", g["wd"])
            u_sum += a_sc * _r_write_proj(g["l"], "mlp", g["wd"])
        pol_sg, tgt_sg, ef_sg, _ = _select_sharp_targets(u_s_sum, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
        pol_g, tgt_g, ef_g, mean_g = _select_sharp_targets(u_sum, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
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
            a_all = base_run.layers[l]["mlp"][:, :, m].detach().float().cpu().numpy().astype(np.float64)
            a_tr_p, a_va_p = a_all[:vs] * sgn, a_all[vs:] * sgn
            trig_b = _top_firing_tokens(a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)
            if not trig_b:
                continue
            va_b = np.isin(x_va, trig_b)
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
            a_all = base_run.layers[l]["ov"][:, :, u].detach().float().cpu().numpy().astype(np.float64)
            sgn = 1 if float(a_all[:vs].max()) >= float(abs(a_all[:vs].min())) else -1
            a_tr_p, a_va_p = a_all[:vs] * sgn, a_all[vs:] * sgn
            trig_b = _top_firing_tokens(a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)
            if not trig_b:
                continue
            va_b = np.isin(x_va, trig_b)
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
            tr_in_b = np.isin(x_tr, trig_m)
            va_in_b = np.isin(x_va, trig_m)
            if not (tr_in_b.any() and va_in_b.any() and (~va_in_b).any()):
                continue
            ab_bl: dict[str, torch.Tensor] = {}
            u_ids_bl: list[str] = []
            for g in grp:
                if g["kind"] == "mlp":
                    mt = base_run.layers[g["l"]]["mlp"][:vs, :, g["idx"]]
                    ov_f = mt[torch.as_tensor(~tr_in_b, device=mt.device)].mean() if (~tr_in_b).any() else mt.mean()
                    ab_bl[f"L{g['l']} MLP {g['idx']}"] = torch.full((1, T), float(ov_f.item()), device=dev, dtype=mt.dtype)
                    u_ids_bl.append(f"L{g['l']} MLP {g['idx']}{'+' if g['sgn'] > 0 else '-'}")
                else:
                    u_fl = g["h"] * lst.layers[g["l"]].head_dim + g["idx"]
                    ot = base_run.layers[g["l"]]["ov"][:vs, :, u_fl]
                    ov_f = ot[torch.as_tensor(~tr_in_b, device=ot.device)].mean() if (~tr_in_b).any() else ot.mean()
                    ab_bl[f"L{g['l']} OV {g['h']}.{g['idx']}"] = torch.full((1, T), float(ov_f.item()), device=dev, dtype=ot.dtype)
                    u_ids_bl.append(f"L{g['l']} OV {g['h']}.{g['idx']}{'+' if g['sgn'] > 0 else '-'}")
            lg_ab = _val_logits(ablate=ab_bl)
            kl_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(va_in_b, device=dev))
            kl_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~va_in_b, device=dev))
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
                a_all = base_run.layers[l]["mlp"][:, :, m].detach().float().cpu().numpy().astype(np.float64)
                pool_units.append(("mlp", l, 0, m, sgn, a_all[:vs] * sgn, a_all[vs:] * sgn, (ly.mlp[m, 2] * sgn).astype(np.float64), _mlp_unit_dof(ly, m)))
            for _, l, h, c, mx in sel_ov_units[:64]:
                if (l, h, c) in claimed_ov:
                    continue
                ly = lst.layers[l]
                u = h * ly.head_dim + c
                a_all = base_run.layers[l]["ov"][:, :, u].detach().float().cpu().numpy().astype(np.float64)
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

            unit_z_mean_bg = [float(np.mean(np.abs(p[5]))) + 1e-6 for p in pool_units]
            round_claimed_any = False
            for ckey, cond_ex, tr_m, va_m, slug_tids, cond_gl in coop_conds:
                if coop_found >= cfg.top_k_coop_contexts or ckey in used_coop_conds:
                    continue
                sel_idx: list[tuple[float, int, float]] = []
                for pi, p in enumerate(pool_units):
                    m_on = float(p[5][tr_m].mean())
                    ratio = m_on / unit_z_mean_bg[pi]
                    if ratio >= 2.0 and m_on > 0.1:
                        sel_idx.append((ratio * m_on, pi, m_on))
                if len(sel_idx) < 3:
                    continue
                sel_idx.sort(key=lambda z: -z[0])
                sel_idx = sel_idx[:16]

                u_sum = np.zeros(C, dtype=np.float64)
                u_indiv_list: list[np.ndarray] = []
                for _, pi, m_on in sel_idx:
                    kind_p, lp, hp, idxp, sgnp, _, _, wv_p, _ = pool_units[pi]
                    u_i = _r_write_proj(lp, "mlp" if kind_p == "mlp" else "attn", wv_p).astype(np.float64)
                    u_indiv_list.append(u_i)
                    u_sum += m_on * u_i
                pol_c, tgt_c, ef_c, mean_c = _select_sharp_targets(u_sum, d_model=d, max_targets=4, min_energy_frac=max(0.18, cfg.min_wu_energy_frac))
                if pol_c == "none" or not tgt_c:
                    continue
                k_tgt = len(tgt_c)
                indiv_same_efs: list[float] = []
                indiv_topk_efs: list[float] = []
                for u_i in u_indiv_list:
                    te_i = float(np.sum(u_i ** 2))
                    if te_i < 1e-12:
                        indiv_same_efs.append(0.0)
                        indiv_topk_efs.append(0.0)
                    else:
                        indiv_same_efs.append(min(1.0, float(p_scale_c * np.sum(u_i[tgt_c] ** 2) / te_i)))
                        top_k_i = np.partition(u_i ** 2, max(0, C - k_tgt))[-k_tgt:]
                        indiv_topk_efs.append(min(1.0, float(p_scale_c * np.sum(top_k_i) / te_i)))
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
                        mt = base_run.layers[lp]["mlp"][:vs, :, idxp]
                        ov_f = mt[torch.as_tensor(~tr_m, device=mt.device)].mean() if (~tr_m).any() else mt.mean()
                        ab_bank[f"L{lp} MLP {idxp}"] = torch.full((1, T), float(ov_f.item()), device=dev, dtype=mt.dtype)
                        u_ids_c.append(f"L{lp} MLP {idxp}{'+' if sgnp > 0 else '-'}")
                    else:
                        u_flat = hp * lst.layers[lp].head_dim + idxp
                        ot = base_run.layers[lp]["ov"][:vs, :, u_flat]
                        ov_f = ot[torch.as_tensor(~tr_m, device=ot.device)].mean() if (~tr_m).any() else ot.mean()
                        ab_bank[f"L{lp} OV {hp}.{idxp}"] = torch.full((1, T), float(ov_f.item()), device=dev, dtype=ot.dtype)
                        u_ids_c.append(f"L{lp} OV {hp}.{idxp}{'+' if sgnp > 0 else '-'}")
                lg_ab = _val_logits(ablate=ab_bank)
                kl_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(va_m, device=dev))
                kl_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~va_m, device=dev))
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
        m_act_all = base_run.layers[l_last]["mlp"][:, :, m_idxs].detach().float().cpu().numpy().astype(np.float64)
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
    rep_kinds = {"mlp-feature", "topic-state", "blind-rep", "feature"}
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
        patch_res: dict[str, float] = {
            "subspace_r2": 0.0, "causal_agree": 0.0, "causal_kl": 99.0,
            "mean_agree": 0.0, "mean_kl": 0.0, "ctrl_agree": 0.0, "ctrl_kl": 0.0,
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
            if patch_res["mean_kl"] < 1e-4 and patch_res["mean_agree"] >= 0.9999:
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

            # Strict Stage 4 gate (zero loopholes: must pass causal fit, beat joint-permuted control, AND meet R^2 floor!)
            kl_lim = max(cfg.max_causal_kl, 0.45) if (patch_res["causal_agree"] >= 0.995 and patch_res["subspace_r2"] >= 0.95) else cfg.max_causal_kl
            causal_ok = (
                patch_res["causal_agree"] >= cfg.min_causal_agree
                and patch_res["causal_kl"] <= kl_lim
            )
            beats_ctrl = (
                patch_res["ctrl_kl"] > patch_res["causal_kl"] * 1.5 + 0.005
                or patch_res["causal_agree"] > patch_res["ctrl_agree"] + 0.02
            )
            r2_ok = patch_res["subspace_r2"] >= cfg.min_subspace_r2
            passed = causal_ok and beats_ctrl and r2_ok

        if passed:
            record_accounting(units, False, bank_dof, head_keys, head_dof)
            st = LedgerStream(
                name=nm, kind=kind, expr=expr, delta=delta_bank.astype(np.float32), sym=sym_np,
                domain=domain, is_none=is_none_np, units=units,
                bank_dof=bank_dof, expr_dof=e_dof,
                causal_agree=patch_res["causal_agree"], causal_kl=patch_res["causal_kl"],
                control_agree=patch_res["ctrl_agree"], control_kl=patch_res["ctrl_kl"],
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
                "causal_agree": round(patch_res["causal_agree"], 4),
                "causal_kl": round(patch_res["causal_kl"], 5),
                "control_agree": round(patch_res["ctrl_agree"], 4),
                "control_kl": round(patch_res["ctrl_kl"], 5),
                "subspace_r2": round(patch_res["subspace_r2"], 4),
                "is_hole": False, "layer": l, "sublayer": sublayer, "notes": note,
            })
            return st

        record_accounting(units, True, bank_dof, head_keys, head_dof)
        refs: set[str] = set()
        _collect_refs(expr, refs)
        in_names = sorted(r for r in refs if r in ledger and r != "one")
        hole_ex = ["?", ["in", *in_names], ["out", max(1, sub_dim)]]
        reason = "dof" if not dof_ok else f"gate(ag={patch_res['causal_agree']:.2f},kl={patch_res['causal_kl']:.3f},ctrl_ag={patch_res['ctrl_agree']:.2f},r2={patch_res['subspace_r2']:.2f})"
        st = LedgerStream(
            name=nm, kind="real", expr=hole_ex, delta=delta_bank.astype(np.float32),
            sym=np.zeros(delta_bank.shape[:2], dtype=np.float64),
            units=units, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(hole_ex),
            causal_agree=patch_res["causal_agree"], causal_kl=patch_res["causal_kl"],
            control_agree=patch_res["ctrl_agree"], control_kl=patch_res["ctrl_kl"],
            subspace_r2=patch_res["subspace_r2"], subspace_dim=sub_dim,
            is_hole=True, layer=l, sublayer=sublayer, notes=f"{note} -> HOLE ({reason})",
        )
        ledger[nm] = st
        bindings.append((nm, hole_ex))
        provenance.append({
            "name": nm, "kind": "hole", "units": units, "bank_dof": bank_dof,
            "expr_dof": st.expr_dof, "dof_ratio": 1.0,
            "causal_agree": round(patch_res["causal_agree"], 4),
            "causal_kl": round(patch_res["causal_kl"], 5),
            "control_agree": round(patch_res["ctrl_agree"], 4),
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
        D = lst.head_dim

        # === Attention / bGDN sublayer ===
        if ly.mixer == "btga":
            head_kernels: dict[int, _KernelInfo] = {}
            for h in range(lst.heads):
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
            Wo_flat = ly.ov[:, :, 2].reshape(lst.heads * D, d).astype(np.float64)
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
            Wo_flat = ly.ov[:, :, 2].reshape(lst.heads * D, d).astype(np.float64)
            for h in range(lst.heads):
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
                eval_agree = float(((p_sym == b_pred) | ((b_max - b_at_p) < 1e-3)).float().mean().item())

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
    hole_frac = float(hole_active / max(1, total_active))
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
    config: DecompileConfig | None = None,
    simplify_first: bool = False,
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
    if simplify_first:
        from . import simplify as _simp

        x_cal = x[: max(1, x.shape[0] // 2)]
        skw = dict(simplify_kwargs or {})
        skw.setdefault("dtype", dt)
        skw.setdefault("device", dev)
        s_res = _simp.simplify(lst, x_cal, **skw)
        lst = s_res.listing
        simp_stats = dict(s_res.report)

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
    ug_edges: list[dict[str, Any]] = []
    relp_scores: dict[str, np.ndarray] | None = None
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
        )
        ug_edges = ug_graph["edges"]
    relp_s = time.perf_counter() - t_relp

    t_lens = time.perf_counter()
    rs_lenses: lens.RSLenses | None = None
    if cfg.fit_rs_lens and lst.n_layers >= 1:
        rs_lenses = lens.fit_rs_lenses(
            lst,
            x_tr_dev,
            device=dev,
            dtype=torch.float32,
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
        lst.routing_block_size == 0
        and lst.out <= cfg.max_discrete_table
        and len({(ly.heads, ly.head_dim) for ly in lst.layers}) <= 1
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
        )
        if ledger_res is None:
            return dual_res
        # If both ran on a compact discrete model and Ledger left it unsolved, keep Dual-Lens when it lifts verified circuits
        dl_lifted = int(dual_res.stats.get("circuits_lifted", 0))
        if dl_lifted > 0:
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
            dtype=torch.float32,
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
        c_kl, _ = _kl_and_agree(lg_tgt.unsqueeze(0), lg_c_t.unsqueeze(0))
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
            r_kl, _ = _kl_and_agree(lg_tgt.unsqueeze(0), lg_r_t.unsqueeze(0))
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
