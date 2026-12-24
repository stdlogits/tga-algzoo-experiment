"""Derivation-first mechanistic decompiler (`clean.etaoin -> shrdlu`, `docs/decompiler.md`).

Translates a simplified `etaoin` listing (`btga`, `hybrid`, or `bgdn`) into a standalone
`shrdlu` circuit program + provenance sidecar without candidate-menu search or label peeking:

1. **Stage 1 (Typed Stream Ledger):** Tracks each verified circuit's exact residual write
   `Δ_s(x)` and symbolic value `Y_s(x)` across layers. Under `(nope)`, `pos` is absent until
   a `bGDN` layer synthesizes a verified `(step-index)` clock.
2. **Stage 2 (Weight-Driven Read Attribution):** Attributes each unit's read weights via
   centered `Var(w · (Δ_s / ρ))` on the train split `[:vs]` and `bGDN` causal conv tap
   geometry (`shift k`, finite differences).
3. **Stage 3 (Unit Typing, Pole-Splitting & Circuit Grouping — strictly on train split `[:vs]`):**
   - 3a: Algebraic factoring of head-summed `bTGA` bilinear score surfaces `F(u, v)` (including
     observed-pair equality matching for large vocabularies `V > max_discrete_table`).
   - 3b: `bGDN` pre-gate regime lifting (`shift`, `toggle`, `scan-group`, `kv-store`/`kv-get`,
     `latch`, `reset-count`, `step-index`, `accum`/`accum~`) with separate `w_g` factoring.
   - 3c: `bTGA` pre-gate vs. post-gate OV factoring, constant-`v` ejection, sub-head
     splitting and cross-head unification (`fetch`, `gated-pool`, `rank~`, destructive writes).
   - 3d: `W_U`-null-space `scale-temp`, bipolar SwiGLU pole-splitting with write-subspace
     clustering, and 1D/2D/`vec` response-geometry derivation.
4. **Stage 4 (Subspace-Targeted Causal Gate & Strict DOF Compression — strictly on held-out `[vs:]`):**
   Every derived circuit must compress parameter DOF (`expr_dof < bank_dof`), preserve model
   logits when patched into its output subspace `U_B` on held-out inputs `[vs:]`, and beat a
   freedom-matched control (joint batch+position permutation of identical rank in `U_B`).
   Failures emit honest `(?)`.
5. **Stage 5 (Dead-Stream Pruning & Macro Folding):** Emits a standalone `.shrdlu` program
   (zero layer/head/unit/slot references) plus a structured provenance sidecar.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import asm, interp, lens, shrdlu
from .gdn_ops import causal_mask, fused_qkv_conv_silu_l2norm, gdn_decay, gdn_recurrence

EPS = asm.EPS


# --- Configuration & Result Types ----------------------------------------------------------------

@dataclass
class DecompileConfig:
    """Thresholds and knobs for Stage 2–5 derivation and causal gating."""

    min_causal_agree: float = 0.94     # minimum logit agreement (or R^2 for C=1) on held-out patch
    max_causal_kl: float = 0.18        # maximum KL(base || patched) (or 1-R^2 for C=1)
    min_subspace_r2: float = 0.50      # minimum R^2 explaining bank write inside U_B
    read_var_frac: float = 0.08        # Stage 2 attribution cutoff relative to total read variance
    active_eps: float = 1e-4           # nonzero weight threshold for active units / bank DOF
    strict_dof: bool = True            # enforce expr_dof < bank_dof
    fold_macros: bool = True           # Stage 5 macro folding
    max_discrete_table: int = 64       # never materialize U x V tables or [B,T,C] logits above this
    trace_edges: bool = True           # compute metric-weighted `lens.trace_unit_edges` provenance graph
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


@dataclass
class DecompileResult:
    """Standalone `shrdlu` program plus unit-circuit provenance, `UnitEdge` graph, and metrics."""

    program: shrdlu.Program
    text: str
    provenance: list[dict[str, Any]]
    eval_agree: float | None           # end-to-end (or active-position symbolic) agreement vs model
    hole_fraction: float               # fraction of active units still inside (?) holes
    stats: dict[str, Any]
    edges: list[lens.UnitEdge] = field(default_factory=list)
    subcircuit_metrics: dict[str, Any] = field(default_factory=dict)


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
) -> shrdlu.StreamVal | None:
    """Evaluate a candidate shrdlu expression on batch `x` with current ledger bindings."""
    body: list[Any] = [["define", nm, ex] for nm, ex in extra_bindings]
    body.append(expr)
    prog = shrdlu.Program(
        arch=lst.arch,
        n=int(x.shape[1]),
        vocab=lst.vocab,
        out=lst.out,
        readout="all",
        causal=lst.causal,
        nope=(not lst.pos_embed),
        body=body,
    )
    try:
        res = shrdlu.eval_program(prog, x)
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

    # 6. Rank-1 binary outer product `(when p(u) (key q(v)))`
    Mc = Ms - Ms.mean()
    U_svd, S_svd, Vt_svd = np.linalg.svd(Mc, full_matrices=False)
    if len(S_svd) >= 1 and float(S_svd[0] ** 2 / max(1e-12, np.sum(S_svd**2))) > 0.90:
        u1, v1 = U_svd[:, 0], Vt_svd[0]
        if np.max(np.abs(u1)) > 1e-6 and np.max(np.abs(v1)) > 1e-6:
            if u1[np.argmax(np.abs(u1))] < 0:
                u1, v1 = -u1, -v1
            u_res = _analyze_1d_curve(seen_rows.astype(np.float64), u1, u_name, u_kind, U)
            v_res = _analyze_1d_curve(seen_cols.astype(np.float64), v1, v_name, v_kind, V)
            if u_res is not None and v_res is not None and u_res[2] == "bool" and v_res[2] == "bool":
                return (["when", u_res[0], ["key", v_res[0]]], span)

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

    # Attribute active Q (using query slice `nr_q`!) and K on train split `[:vs]`
    nr_q_tot = nr_total[:, -1:] if (Tq == 1 and nr_total.shape[1] > 1) else nr_total
    nr_q_map = {
        nm: (arr[:, -1:] if (Tq == 1 and arr.shape[1] > 1) else arr)
        for nm, arr in nr_by_stream.items()
    }
    q_attr = {
        i: (at[0][0] if (at := _attribute_vector(ly.q[h, i], nr_q_map, nr_q_tot, var_frac=cfg.read_var_frac, max_streams=1)) else "one")
        for i in active_q
    }
    k_attr = {
        j: (at[0][0] if (at := _attribute_vector(ly.k[h, j], nr_by_stream, nr_total, var_frac=cfg.read_var_frac, max_streams=1)) else "one")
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
        is_pred1 = isinstance(f1, list) and f1[0] in ("=", "<>", "<", "<=", ">", ">=", "when")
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

    def attr_conv_read(w: np.ndarray, c_tap: np.ndarray) -> tuple[str, str, list[int]]:
        ck, lags = _classify_conv_taps(c_tap)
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
            sn, ck, lags = attr_conv_read(ly.ov[h, c, 1], ly.v_conv[h, c])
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
        b_attr = _attribute_vector(ly.b_read[h], nr_by_stream, nr_total, var_frac=cfg.read_var_frac, max_streams=1)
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
                bindings = [(k, v.expr) for k, v in ledger.items() if k not in ("tok", "x", "pos", "one") and not v.is_hole]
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
                bindings = [(k, v.expr) for k, v in ledger.items() if k not in ("tok", "x", "pos", "one") and not v.is_hole]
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
        def majority_stream(reads_mat: np.ndarray, convs_mat: np.ndarray, idxs: list[int]) -> tuple[str, str, list[int]] | None:
            votes: dict[tuple[str, str, tuple[int, ...]], float] = {}
            for idx in idxs:
                sn, ck, lags = attr_conv_read(reads_mat[idx], convs_mat[idx])
                if sn != "one" and ck == "shift":
                    votes[(sn, ck, tuple(lags))] = votes.get((sn, ck, tuple(lags)), 0.0) + float(np.linalg.norm(reads_mat[idx]))
            if not votes:
                return None
            best = max(votes.items(), key=lambda kv: kv[1])[0]
            return best[0], best[1], list(best[2])

        k_maj = majority_stream(ly.k[h], ly.k_conv[h], active_k)
        q_maj = majority_stream(ly.q[h], ly.q_conv[h], active_q)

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
        a_at = _attribute_vector(ly.a_read[h], nr_by_stream, nr_total, var_frac=cfg.read_var_frac, max_streams=1)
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
                    bindings = [(k, v.expr) for k, v in ledger.items() if k not in ("tok", "x", "pos", "one") and not v.is_hole]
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
            v_at = _attribute_vector(ly.ov[h, c, 1], nr_by_stream, nr_total, var_frac=cfg.read_var_frac, max_streams=2)
            v_names = [s for s, _ in v_at]
            v_name = v_names[0] if v_names else "one"
            if float(np.std(g_act)) < 0.08 and float(np.mean(g_act)) > 0.50:
                if v_name == "one":
                    unattr_units.append((h, c))
                else:
                    open_units.append((h, c, v_name, v_names))
            else:
                g_at = _attribute_vector(ly.ov[h, c, 0], nr_q_map, nr_q, var_frac=cfg.read_var_frac, max_streams=1)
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
                b_list = [(k, v.expr) for k, v in ledger.items() if k not in ("tok", "x", "pos", "one") and not v.is_hole]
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


# --- Main Decompiler Driver ----------------------------------------------------------------------

def decompile(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    pos_mask: torch.Tensor | None = None,
    decode_token: Callable[[int], str] | None = None,
    config: DecompileConfig | None = None,
    lm_config: Any | None = None,
    mode: str = "auto",
    simplify_first: bool = False,
    simplify_kwargs: dict[str, Any] | None = None,
    dtype: torch.dtype = torch.float32,
) -> DecompileResult:
    """Unified dual-lens unit-circuit mechanistic decompiler (`etaoin -> shrdlu`) across all scales.

    Optionally simplifies `lst` first on the train split `[:B//2]` (`simplify_first=True`) so the
    decompiler traces simplified circuits directly, and separates input basis `(tok V)` (S-lens)
    from output basis `(out C)` (R-lens) at every sublayer:
    - **`mode="exhaustive"`** (default for compact models: `d <= 64`, `L <= 6`, `V <= 256`, no
      block-routing): exhaustive layer-by-layer typed stream ledger + pair-credit `bTGA` factoring
      + dual S/R-lens basis tagging & `UnitEdge` graph + subspace-targeted causal patching on `[vs:]`.
    - **`mode="unit"`** (default for LM-scale, heterogeneous, or block-routed models): RelP unit
      localization + dual S/R-lens (`S->S`, `S->R`, `R->R` draft refinement) + Goodfire centered
      pair-credit attention neurons + `UnitEdge`-guided hierarchical composition + constructive-sum
      superposition unmixing + unit-level causal verification on `[vs:]`.
    - **`mode="auto"`**: selects the matching path automatically, returning the same unified
      `DecompileResult` (executable `.shrdlu`, unit provenance, `UnitEdge` graph, and metrics).
    """
    if mode not in ("auto", "exhaustive", "unit"):
        raise ValueError(f"mode must be 'auto', 'exhaustive', or 'unit', got {mode!r}")

    simp_stats: dict[str, Any] | None = None
    if simplify_first:
        from . import simplify as _simp

        x_cal = x[: max(1, x.shape[0] // 2)]
        skw = dict(simplify_kwargs or {})
        skw.setdefault("dtype", dtype)
        skw.setdefault("device", x.device)
        s_res = _simp.simplify(lst, x_cal, **skw)
        lst = s_res.listing
        simp_stats = dict(s_res.report)

    is_lm_scale = (
        lst.d > 64
        or lst.n_layers > 6
        or (lst.vocab is not None and lst.vocab > 256)
        or lst.routing_block_size > 0
        or len({(ly.heads, ly.head_dim) for ly in lst.layers}) > 1
    )
    if mode == "unit" or (mode == "auto" and is_lm_scale):
        from . import lm_decompile as _lmd

        lcfg = lm_config if lm_config is not None else _lmd.LMDecompileConfig(dtype=dtype)
        lres = _lmd.decompile_lm(lst, x, pos_mask=pos_mask, config=lcfg, decode_token=decode_token)
        prov = [
            {
                "name": c.name,
                "kind": c.kind,
                "basis": c.metrics.get("basis"),
                "units": c.units,
                "layers": c.layers,
                "bank_dof": c.bank_dof,
                "expr_dof": c.expr_dof,
                "dof_ratio": round(c.expr_dof / max(1, c.bank_dof), 5),
                "causal_kl": c.causal_kl,
                "control_kl": c.control_kl,
                "ablate_kl": c.ablate_kl,
                "metrics": c.metrics,
                "is_hole": c.is_hole,
                "layer": c.layer,
                "sublayer": c.sublayer,
                "notes": c.notes,
                "gloss": c.gloss,
            }
            for c in lres.circuits
        ]
        sym_ev = lres.stats.get("symbolic_eval", {})
        ev_ag = sym_ev.get("symbolic_active_top1_agree")
        n_sel = max(1, lres.stats.get("ov_units_selected", 0) + lres.stats.get("mlp_units_selected", 0))
        n_cl = lres.stats.get("ov_units_claimed", 0) + lres.stats.get("mlp_units_claimed", 0)
        hole_frac = max(0.0, min(1.0, 1.0 - n_cl / n_sel))
        out_stats = {**lres.stats, "mode": "unit", "program_dof": shrdlu.program_dof(lres.program)}
        if simp_stats is not None:
            out_stats["simplified_first"] = True
            out_stats["simplify_stats"] = simp_stats
        return DecompileResult(
            program=lres.program,
            text=lres.text,
            provenance=prov,
            eval_agree=ev_ag,
            hole_fraction=round(hole_frac, 4),
            stats=out_stats,
            edges=lres.edges,
            subcircuit_metrics=lres.subcircuit_metrics,
        )

    t_start = time.perf_counter()
    cfg = config or DecompileConfig()
    rng = np.random.default_rng(cfg.seed)

    base_run = asm.interpret(lst, x, dtype=dtype)
    patcher = _SubspacePatcher(lst, x, base_run, dtype=dtype)
    B, T = x.shape
    vs = patcher.val_start
    x_tr = x[:vs]
    d = lst.d
    L = lst.n_layers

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
        ledger["tok"] = LedgerStream(
            name="tok", kind="enum", expr="tok", delta=w_tok,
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
                        lst, l, h, ly, l_cache, ledger, nr_map_a, nr_tot_a, vs, cfg
                    )
            ov_banks, ejected_ov = _lift_btga_ov_groups(
                lst, l, ly, l_cache, head_kernels, ledger, nr_map_a, nr_tot_a, vs, cfg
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
                    g_at = _attribute_vector(ly.ov[h, c, 0], nr_q_map_a, nr_q_a, var_frac=cfg.read_var_frac, max_streams=2)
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
                cands = _try_lift_bgdn_head(lst, l, h, ly, l_cache, ledger, nr_map_a, nr_tot_a, x_tr, vs, cfg)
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
                g_at = _attribute_vector(W_g[m], nr_map_m, nr_tot_m, var_frac=cfg.read_var_frac, max_streams=2)
                u_at = _attribute_vector(W_u[m], nr_map_m, nr_tot_m, var_frac=cfg.read_var_frac, max_streams=2)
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

    # Trace metric-weighted unit-to-unit `UnitEdge`s + dual S/R-lens basis tags via `lens.fit_rs_lenses`!
    unit_edges: list[lens.UnitEdge] = []
    basis_counts: dict[str, int] = {}
    if cfg.trace_edges and lst.n_layers >= 1:
        try:
            rs_lenses = lens.fit_rs_lenses(
                lst, x[:vs], device=x.device, dtype=torch.float32,
                skip_first=0, max_docs=min(vs, 16), max_seq=T,
            )
            e_srcs: list[tuple[int, str, int, int]] = []
            e_dsts: list[tuple[int, str, int] | tuple[int, str, int, int]] = []
            for l_i, ly_i in enumerate(lst.layers):
                for h_i in range(ly_i.heads):
                    for c_i in range(ly_i.head_dim):
                        u_i = h_i * ly_i.head_dim + c_i
                        if np.linalg.norm(ly_i.ov[h_i, c_i, 2]) > cfg.active_eps:
                            e_srcs.append((l_i, "ov", u_i, 1))
                        if np.linalg.norm(ly_i.ov[h_i, c_i, 1]) > cfg.active_eps:
                            e_dsts.append((l_i, "ov_v", u_i))
                        if np.linalg.norm(ly_i.q[h_i, c_i]) > cfg.active_eps:
                            e_dsts.append((l_i, "q", u_i))
                        if np.linalg.norm(ly_i.k[h_i, c_i]) > cfg.active_eps:
                            e_dsts.append((l_i, "k", u_i))
                for m_i in range(lst.mlp_dim):
                    if np.linalg.norm(ly_i.mlp[m_i, 2]) > cfg.active_eps:
                        e_srcs.append((l_i, "mlp", m_i, 1))
                        e_dsts.append((l_i, "mlp", m_i))
            if e_srcs and e_dsts:
                unit_edges = lens.trace_unit_edges(lst, rs_lenses, e_srcs, e_dsts, min_abs_cos=0.25, top_k_per_dst=3)

            # Annotate each discrete-model provenance entry with dual S/R basis (`S->S`, `S->R`, `R->R`, etc.)
            if lst.vocab is not None and lst.out >= 2:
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
        except Exception:
            unit_edges = []

    p_dof = shrdlu.program_dof(prog)
    total_active = len(counted_units)
    hole_active = len(hole_units_set)
    hole_frac = float(hole_active / max(1, total_active))
    elapsed = time.perf_counter() - t_start

    out_stats: dict[str, Any] = {
        "mode": "exhaustive",
        "active_units": total_active,
        "hole_units": hole_active,
        "edges_traced": len(unit_edges),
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

    return DecompileResult(
        program=prog,
        text=text,
        provenance=provenance,
        eval_agree=eval_agree,
        hole_fraction=hole_frac,
        edges=unit_edges,
        stats=out_stats,
    )
