"""Mechanistic etaoin -> etaoin simplifier (docs/shrdlu.md, "The simplifier bridge").

Converts a raw TGA listing into a sparse, legible canonical listing using deterministic weight and
activation passes — no random search or gradient fine-tuning — while reporting the exact fidelity
cost of every pass via `asm.interpret`:

- Stage 0 (`canonicalize`): exact gauge normalization (unit-scale balancing, sign alignment,
  classification readout centering).
- Repeat until converged (bounded by `max_rounds`, always checking against the original logits):
  - Stage 1 (`relp`): single forward + RelP backward pass using `neuron-lens` rules (LN rule,
    SiLU identity `sigma(g)`, half rule `beta=0.5` on gated products), plus exact final RMSNorm
    gradient for `W_U`-null-space temperature/entropy neurons, adaptive-temperature softmax for
    saturated pointer heads, key-centered QK scoring for static positional heads, and CVaR_99
    tail aggregation (`RMS + 0.5 * top-1% mean`) for rare-branch circuits.
  - Stage 2a (`coarse_drop`): RelP-ordered removal of unused `pos`, dead sublayers (plus adjacent
    cancelling sublayer pairs), uniform QKs, and dead heads.
  - Stage 2b (`unit_drop`): per-sublayer RelP bisection (MLP, QK with RMS energy-ratio gamma
    compensation, OV).
  - Stage 3a (`snap_units`): snap always-closed OV/MLP/QK units to 0, key-constant QK channels to
    0 (exact softmax invariance), and constant-open OV/MLP gates & constant-Q queries to 1-term
    reads on the constant anchor slot (`one_slot`).
  - Stage 3b (`realign_subsets`): kurtosis-guarded SVD realignment of structurally constant-open
    (`one_slot`-snapped) OV subsets inside any head and constant-open MLP subsets inside any
    layer — zero extra open-gate thresholds, leaving gated units untouched.
  - Stage 3c (`merge_heads`): generalized TV-distance twin-head merging for `h1 = A U B`,
    `h2 = A U C`: (1) fold cross-head overlap `A` via activation-space matching, (2) collapse
    behaviorally equivalent unmatched remainders (`Y_C ~= alpha * Y_B`, keeping the sparser
    implementation scaled by `1 + alpha`), (3) SVD-merge constant-open unprivileged sub-bundles
    `B_open + C_open`, and (4) migrate remaining `C` into free slots of `h1` if room allows.
  - Stage 3d (`merge_units`): activation-space functional merging of within-head OV & QK pairs
    (norm-preserving QK merge) and within-layer MLP pairs ranked by exact output/score residual.
  - Stage 4a (`reframe_slots`): active-subspace canonical re-framing and dead-slot elimination.
  - Stage 4b (`sparsify_compact`): relative weight sparsification and contiguous unit compaction.
- Stage 5 (`round`): clean decimal rounding (`sigfigs`).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import asm, frame
from .asm import EPS, Listing, Run, interpret
from .inspect import excess_kurtosis, random_orthogonal

HALF_RULE_BETA = 0.5


@dataclass
class Simplified:
    """Result of simplifying an etaoin listing, with per-stage fidelity accounting."""

    listing: Listing
    report: dict

    def text(self, x: torch.Tensor) -> str:
        """Commented etaoin source for the simplified listing."""
        return frame.slot_comments(self.listing, x) + asm.format_listing(self.listing)


def listing_stats(lst: Listing) -> dict[str, int]:
    """Structural size of a listing: active units, heads, layers, residual slots, and nonzeros."""
    L, H, D, M = lst.n_layers, lst.heads, lst.head_dim, lst.mlp_dim
    n_qk = sum(1 for l in range(L) for h in range(H) for c in range(D)
               if lst.qk[l, h, c].any() or lst.gamma[l, h, c] != 1.0)
    n_ov = sum(1 for l in range(L) for h in range(H) for c in range(D) if lst.ov[l, h, c].any())
    n_mlp = sum(1 for l in range(L) for c in range(M) if lst.mlp[l, c].any())
    n_heads = sum(1 for l in range(L) for h in range(H) if lst.ov[l, h].any())
    n_layers = sum(1 for l in range(L) if lst.ov[l].any() or (M > 0 and lst.mlp[l].any()))
    nnz = sum(int(np.count_nonzero(getattr(lst, a))) for a in ("embed", "pos", "qk", "ov", "mlp", "reads"))
    used = np.zeros(lst.d, dtype=bool)
    for a in ("embed", "pos", "qk", "ov", "mlp", "reads"):
        arr = getattr(lst, a)
        used |= (arr != 0).any(axis=tuple(range(arr.ndim - 1)))
    return {
        "units": n_qk + n_ov + n_mlp,
        "qk": n_qk,
        "ov": n_ov,
        "mlp": n_mlp,
        "heads": n_heads,
        "layers": n_layers,
        "slots": int(used.sum()),
        "nnz": nnz,
    }


def agreement(ref_logits: torch.Tensor, new_logits: torch.Tensor, *, scalar: bool = False) -> float:
    """Fidelity against reference logits: argmax agreement, or 1 - RMSE/sd for scalar tasks."""
    if scalar:
        sd = float(ref_logits[..., 0].std().item())
        if sd <= 0:
            return 1.0
        rmse = float((new_logits[..., 0] - ref_logits[..., 0]).pow(2).mean().sqrt().item())
        return 1.0 - rmse / sd
    return float((new_logits.argmax(-1) == ref_logits.argmax(-1)).float().mean().item())


def kl_divergence(ref_logits: torch.Tensor, new_logits: torch.Tensor) -> tuple[float, float]:
    """Mean and worst-1% mean (CVaR_99) per-prediction KL(p_ref || p_new) in nats.

    Using the worst-1% tail mean rather than a 99th-percentile quantile catches rare (~0.2-1%)
    branches that fall inside the top 1% and would otherwise be invisible to p99.
    """
    log_p = F.log_softmax(ref_logits, dim=-1)
    log_q = F.log_softmax(new_logits, dim=-1)
    p = log_p.exp()
    per_pred = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0).reshape(-1)
    mean_kl = float(per_pred.mean().item())
    k = max(1, math.ceil(0.01 * len(per_pred)))
    tail_kl = float(per_pred.topk(k).values.mean().item())
    return mean_kl, tail_kl


def canonicalize_gauge(lst: Listing, *, center_reads: bool = True) -> Listing:
    """Exact 0-loss gauge normalization: ||v||=1 (OV), ||up||=1 (MLP), positive dominant write sign,
    dead-by-zero cleanup, and (for classification) mean-centered readout rows."""
    out = copy.deepcopy(lst)
    L, H, D, M = out.n_layers, out.heads, out.head_dim, out.mlp_dim
    for l in range(L):
        for h in range(H):
            for c in range(D):
                q, k = out.qk[l, h, c]
                if not q.any() or not k.any() or out.gamma[l, h, c] == 0:
                    out.qk[l, h, c] = 0.0
                    out.gamma[l, h, c] = 1.0
                _, v, w = out.ov[l, h, c]
                nv, nw = float(np.linalg.norm(v)), float(np.linalg.norm(w))
                if nv == 0 or nw == 0:
                    out.ov[l, h, c] = 0.0
                else:
                    sgn = 1.0 if w[int(np.argmax(np.abs(w)))] >= 0 else -1.0
                    out.ov[l, h, c, 1] = ((v.astype(np.float64) / nv) * sgn).astype(np.float32)
                    out.ov[l, h, c, 2] = ((w.astype(np.float64) * nv) * sgn).astype(np.float32)
        for c in range(M):
            g, u, w = out.mlp[l, c]
            ng, nu, nw = float(np.linalg.norm(g)), float(np.linalg.norm(u)), float(np.linalg.norm(w))
            if ng == 0 or nu == 0 or nw == 0:
                out.mlp[l, c] = 0.0
            else:
                sgn = 1.0 if w[int(np.argmax(np.abs(w)))] >= 0 else -1.0
                out.mlp[l, c, 1] = ((u.astype(np.float64) / nu) * sgn).astype(np.float32)
                out.mlp[l, c, 2] = ((w.astype(np.float64) * nu) * sgn).astype(np.float32)
    if center_reads and out.out > 1:
        r64 = out.reads.astype(np.float64)
        out.reads = (r64 - r64.mean(axis=0, keepdims=True)).astype(np.float32)
    return out


# --- Stage 1: RelP attribution (neuron-lens rules + exact final norm + adaptive softmax) ---------

def _relp_norm(r: torch.Tensor) -> torch.Tensor:
    return r / torch.sqrt(r.pow(2).mean(-1, keepdim=True) + EPS).detach()


def _exact_norm(r: torch.Tensor) -> torch.Tensor:
    return r / torch.sqrt(r.pow(2).mean(-1, keepdim=True) + EPS)


def _relp_silu(z: torch.Tensor) -> torch.Tensor:
    """SiLU under neuron-lens's RelP identity rule: exact forward, derivative sigma(z)."""
    lin = z * torch.sigmoid(z).detach()
    return F.silu(z).detach() + (lin - lin.detach())


def _relp_half(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise product under neuron-lens's RelP half rule (beta = 0.5)."""
    da, db = a - a.detach(), b - b.detach()
    return (a * b).detach() + HALF_RULE_BETA * (da * b.detach() + a.detach() * db)


def _relp_sigmoid(z: torch.Tensor) -> torch.Tensor:
    y = torch.sigmoid(z)
    ys = torch.sigmoid(z / 3.0)
    return y.detach() + (ys - ys.detach())


def _relp_softmax(scores: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Exact softmax forward; adaptive-temperature softmax backward (equals true derivative when
    std(scores) <= 1.5, softens saturated pointer heads so relevance flows to QK and early layers)."""
    s_fwd = scores.masked_fill(mask, float("-inf")) if mask is not None else scores
    A = s_fwd.softmax(-1)
    with torch.no_grad():
        if mask is not None:
            valid = ~mask
            s_v = scores.masked_fill(mask, 0.0)
            cnt = valid.sum(-1, keepdim=True).clamp(min=1)
            mu = s_v.sum(-1, keepdim=True) / cnt
            sd = (((s_v - mu).pow(2) * valid).sum(-1, keepdim=True) / cnt).sqrt().mean(dim=(0, 2), keepdim=True)
        else:
            sd = scores.std(dim=-1, keepdim=True).mean(dim=(0, 2), keepdim=True)
        temp = (sd / 1.5).clamp(min=1.0)
    s_soft = (scores / temp).masked_fill(mask, float("-inf")) if mask is not None else (scores / temp)
    A_soft = s_soft.softmax(-1)
    return A.detach() + (A_soft - A_soft.detach())


def _tail_agg(per_batch: torch.Tensor) -> np.ndarray:
    """Aggregate per-example attribution [B, ...] combining RMS and top-1% mean (CVaR_99) so
    units that fire strongly on rare (<=1%) branches are not drowned out by common-case noise."""
    rms = per_batch.pow(2).mean(dim=0).sqrt()
    B = per_batch.shape[0]
    if B > 4:
        k = max(1, math.ceil(0.01 * B))
        top1 = per_batch.topk(k, dim=0).values.mean(dim=0)
        return (rms + 0.5 * top1).numpy()
    return rms.numpy()


def relp_attribution(lst: Listing, x: torch.Tensor, *, scalar: bool = False) -> dict[str, np.ndarray]:
    """Single forward + RelP backward pass ranking every QK, OV, and MLP unit mechanistically.

    Uses `neuron-lens` RelP rules (LN rule, SiLU identity `sigma(g)`, half rule `beta=0.5`),
    exact final RMSNorm gradient + logit-spread term for `W_U`-null-space temperature neurons,
    key-centered QK score terms for static positional heads, and CVaR_99 tail aggregation.
    """
    T_ = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64)
    B, T = x.shape
    L, H, D, d, M = lst.n_layers, lst.heads, lst.head_dim, lst.d, lst.mlp_dim
    HD, last = H * D, lst.readout == "last"
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    every = slice(None)

    r = ((T_(lst.embed)[x] if lst.vocab is not None else x.double()[..., None] * T_(lst.embed[0])) + T_(lst.pos)[:T]).requires_grad_(True)
    ov_acts: list[torch.Tensor] = []
    mlp_acts: list[torch.Tensor | None] = []
    qk_terms: list[torch.Tensor] = []

    for l in range(L):
        at = slice(-1, None) if last and l == L - 1 else every
        Tq = 1 if at != every else T
        nr = _relp_norm(r)
        q_pre = (nr[:, at] @ T_(lst.qk[l, :, :, 0].reshape(HD, d)).T).reshape(B, Tq, H, D)
        k_pre = (nr @ T_(lst.qk[l, :, :, 1].reshape(HD, d)).T).reshape(B, T, H, D)
        qs, ks = _relp_silu(q_pre), _relp_silu(k_pre)
        q = (qs / torch.sqrt(qs.pow(2).mean(-1, keepdim=True) + EPS).detach()) * (T_(lst.gamma[l]) / math.sqrt(D))
        k = ks / torch.sqrt(ks.pow(2).mean(-1, keepdim=True) + EPS).detach()
        terms = (q[:, :, None, :, :] * k[:, None, :, :, :]).permute(0, 3, 1, 2, 4)
        terms.retain_grad()
        qk_terms.append(terms)
        A = _relp_softmax(terms.sum(-1), causal[at] if lst.causal else None)

        v = (nr @ T_(lst.ov[l, :, :, 1].reshape(HD, d)).T).reshape(B, T, H, D)
        g = _relp_sigmoid(nr[:, at] @ T_(lst.ov[l, :, :, 0].reshape(HD, d)).T)
        o = torch.einsum("bhij,bjhc->bihc", A, v).reshape(B, Tq, HD)
        act_ov = _relp_half(o, g)
        act_ov.retain_grad()
        ov_acts.append(act_ov)
        r = r[:, at] + act_ov @ T_(lst.ov[l, :, :, 2].reshape(HD, d))

        if M > 0:
            nrm = _relp_norm(r)
            act_m = _relp_half(_relp_silu(nrm @ T_(lst.mlp[l, :, 0]).T), nrm @ T_(lst.mlp[l, :, 1]).T)
            act_m.retain_grad()
            mlp_acts.append(act_m)
            r = r + act_m @ T_(lst.mlp[l, :, 2])
        else:
            mlp_acts.append(None)

    logits = _exact_norm(r) @ T_(lst.reads).T
    if last:
        logits = logits[:, -1]
    if scalar:
        obj = logits[..., 0].sum()
    else:
        flat = logits.reshape(-1, logits.shape[-1])
        top2 = flat.detach().topk(min(2, flat.shape[-1]), dim=-1).indices
        if top2.shape[-1] == 2:
            margin = flat[torch.arange(len(flat)), top2[:, 0]] - flat[torch.arange(len(flat)), top2[:, 1]]
            centered = flat - flat.mean(dim=-1, keepdim=True)
            spread = torch.sqrt(centered.pow(2).mean(dim=-1) + 1e-12)
            obj = (margin + 0.15 * spread).sum()
        else:
            obj = flat[:, 0].sum()
    obj.backward()

    ov_s = np.zeros((L, H, D))
    mlp_s = np.zeros((L, M))
    qk_s = np.zeros((L, H, D))
    for l in range(L):
        ov_b = (ov_acts[l].detach() * ov_acts[l].grad.detach()).abs().sum(dim=1)
        ov_s[l] = _tail_agg(ov_b).reshape(H, D)
        if M > 0 and mlp_acts[l] is not None:
            m_b = (mlp_acts[l].detach() * mlp_acts[l].grad.detach()).abs().sum(dim=1)
            mlp_s[l] = _tail_agg(m_b)
        t_qk = qk_terms[l].detach()
        g_qk = qk_terms[l].grad.detach()
        at = slice(-1, None) if last and l == L - 1 else every
        if lst.causal:
            m = torch.tril(torch.ones(T, T, dtype=torch.float64))[at][None, None, :, :, None]
            t_cent = (t_qk - (t_qk * m).sum(dim=3, keepdim=True) / m.sum(dim=3, keepdim=True)) * m
        else:
            t_cent = t_qk - t_qk.mean(dim=3, keepdim=True)
        qk_b = (t_cent * g_qk).abs().sum(dim=(2, 3))
        qk_s[l] = _tail_agg(qk_b)
    return {"ov": ov_s, "mlp": mlp_s, "qk": qk_s}


# --- Helpers: anchor slot, QK pruning, kurtosis privilege check, snapped-gate test ---------------

def _constant_anchor_slot(run: Run, d: int) -> int | None:
    """Slot with the largest mean embedding magnitude (`one_slot`), if nonzero."""
    emb = sum(run.writes[s] for s in ("token", "x", "pos") if s in run.writes).reshape(-1, d)
    one_dir = emb.mean(0).numpy()
    if float(np.linalg.norm(one_dir)) <= 1e-6:
        return None
    return int(np.argmax(np.abs(one_dir)))


def _norm_resid(run: Run, site: str) -> torch.Tensor:
    r = run.resid[site]
    return r / torch.sqrt(r.pow(2).mean(-1, keepdim=True) + EPS)


def _is_snapped_open_gate(gate_vec: np.ndarray, one_slot: int | None, nr_one: float) -> bool:
    """Purely structural check (no extra threshold): True iff `snap_units` snapped this unit's
    gate vector to a single positive-pre-activation entry along `one_slot`."""
    if one_slot is None or abs(nr_one) < 0.05:
        return False
    return int(np.count_nonzero(gate_vec)) == 1 and float(gate_vec[one_slot]) * nr_one > 1.5


def _qk_prune_head(lst: Listing, run: Run, l: int, h: int, keep_idx: list[int], *, compensate: bool = True) -> Listing:
    """Keep only `keep_idx` QK channels in head (l, h), optionally compensating gamma via the RMS
    energy ratio of kept vs. all channels so sparse single-channel heads do not shrink."""
    out = copy.deepcopy(lst)
    D = out.head_dim
    if not keep_idx:
        out.qk[l, h] = 0.0
        out.gamma[l, h] = 1.0
        return out
    if len(keep_idx) == D:
        return out
    comp = 1.0
    if compensate:
        nr = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (out.readout == "last" and l == out.n_layers - 1) else slice(None)
        Wq = torch.as_tensor(out.qk[l, h, :, 0], dtype=torch.float64)
        Wk = torch.as_tensor(out.qk[l, h, :, 1], dtype=torch.float64)
        qs, ks = F.silu(nr[:, at] @ Wq.T), F.silu(nr @ Wk.T)
        mc = torch.zeros(D, dtype=torch.float64)
        mc[keep_idx] = 1.0
        rq_ratio = torch.sqrt(((qs * mc).pow(2).mean() + EPS) / (qs.pow(2).mean() + EPS))
        rk_ratio = torch.sqrt(((ks * mc).pow(2).mean() + EPS) / (ks.pow(2).mean() + EPS))
        comp = float((rq_ratio * rk_ratio).item())
    keep_set = set(keep_idx)
    for c in range(D):
        if c not in keep_set:
            out.qk[l, h, c] = 0.0
            out.gamma[l, h, c] = 1.0
        else:
            out.gamma[l, h, c] = np.float32(out.gamma[l, h, c] * comp)
    return out


def _basis_is_unprivileged(acts: torch.Tensor, *, n_rot: int = 4) -> bool:
    """Return True iff activations `[N, k]` show no excess-kurtosis basis privilege over
    deterministic Haar orthogonal rotations (same metric as `inspect.py`)."""
    k = acts.shape[-1]
    if k <= 1:
        return True
    raw_k = excess_kurtosis(acts)
    raw_v = raw_k[~torch.isnan(raw_k)]
    if raw_v.numel() == 0:
        return True
    raw_med = float(torch.quantile(raw_v, 0.5).item())
    raw_p90 = float(torch.quantile(raw_v, 0.9).item())
    raw_max = float(raw_v.max().item())

    gen = torch.Generator().manual_seed(0)
    rot_meds, rot_p90s, rot_maxs = [], [], []
    for _ in range(n_rot):
        R = random_orthogonal(k, gen)
        rk = excess_kurtosis(acts @ R)
        rv = rk[~torch.isnan(rk)]
        if rv.numel() == 0:
            continue
        rot_meds.append(float(torch.quantile(rv, 0.5).item()))
        rot_p90s.append(float(torch.quantile(rv, 0.9).item()))
        rot_maxs.append(float(rv.max().item()))
    if not rot_meds:
        return True
    r_med = float(np.mean(rot_meds))
    r_p90 = float(np.mean(rot_p90s))
    r_max = float(np.mean(rot_maxs))
    return (raw_med <= r_med + 0.25) and (raw_p90 <= r_p90 + 0.50) and (raw_max <= max(3.0, r_max + 1.5))


_ov_basis_is_unprivileged = _basis_is_unprivileged  # backwards-compatible alias


def _rank1_merge_err(
    a_new: np.ndarray, w_new: np.ndarray,
    a1: np.ndarray, w1: np.ndarray,
    a2: np.ndarray, w2: np.ndarray,
) -> float:
    """Exact Frobenius relative error ||a_new w_new^T - (a1 w1^T + a2 w2^T)||_F / ||a1 w1^T + a2 w2^T||_F
    in O(N + d) without materializing [N, d] matrices."""
    s11, s22, s12 = float(np.dot(a1, a1)), float(np.dot(a2, a2)), float(np.dot(a1, a2))
    t11, t22, t12 = float(np.dot(w1, w1)), float(np.dot(w2, w2)), float(np.dot(w1, w2))
    snn, tnn = float(np.dot(a_new, a_new)), float(np.dot(w_new, w_new))
    sn1, sn2 = float(np.dot(a_new, a1)), float(np.dot(a_new, a2))
    tn1, tn2 = float(np.dot(w_new, w1)), float(np.dot(w_new, w2))
    target_sq = max(0.0, s11 * t11 + s22 * t22 + 2.0 * s12 * t12)
    if target_sq <= 1e-24:
        return 0.0
    diff_sq = max(0.0, snn * tnn + target_sq - 2.0 * (sn1 * tn1 + sn2 * tn2))
    return math.sqrt(diff_sq / target_sq)


def _best_bilinear_merge_vectors(
    g1: np.ndarray, o1: np.ndarray, v1: np.ndarray, w1: np.ndarray,
    g2: np.ndarray, o2: np.ndarray, v2: np.ndarray, w2: np.ndarray,
) -> tuple[float, str, np.ndarray, np.ndarray] | None:
    """Evaluate both exact rank-1 factorizations (shared read vs. shared write) for two bilinear
    units in activation space; return `(rel_err, mode, new_v, new_w)` for the tighter fit."""
    gg = float(np.dot(g1, g1))
    g2_sq = float(np.dot(g2, g2))
    if gg <= 1e-20 or g2_sq <= 1e-20:
        return None
    alpha = float(np.dot(g2, g1) / gg)
    if alpha <= 0.0:
        return None
    g_res = math.sqrt(max(0.0, g2_sq - alpha * alpha * gg) / g2_sq)
    if g_res > 0.30:
        return None

    a1, a2 = g1 * o1, g2 * o2
    best: tuple[float, str, np.ndarray, np.ndarray] | None = None

    o1_sq = float(np.dot(o1, o1))
    if o1_sq > 1e-20:
        beta_v = float(np.dot(o2, o1) / o1_sq)
        w_new = w1 + (alpha * beta_v) * w2
        err_a = _rank1_merge_err(g1 * o1, w_new, a1, w1, a2, w2)
        best = (err_a, "w", v1, w_new)

    w1_sq = float(np.dot(w1, w1))
    if w1_sq > 1e-20:
        beta_w = float(np.dot(w2, w1) / w1_sq)
        v_new = v1 + (alpha * beta_w) * v2
        o_new = o1 + (alpha * beta_w) * o2
        err_b = _rank1_merge_err(g1 * o_new, w1, a1, w1, a2, w2)
        if best is None or err_b < best[0]:
            best = (err_b, "v", v_new, w1)

    return best


def _best_bilinear_pair_merge(
    g_acts: np.ndarray, v_acts: np.ndarray, vs: np.ndarray, ws: np.ndarray, i: int, j: int,
) -> tuple[float, str, np.ndarray, np.ndarray] | None:
    return _best_bilinear_merge_vectors(
        g_acts[:, i], v_acts[:, i], vs[i], ws[i],
        g_acts[:, j], v_acts[:, j], vs[j], ws[j],
    )


# --- Stage 2a / 2b: coarse drop & RelP unit drop -------------------------------------------------

def _stage_coarse_drop(lst: Listing, scores: dict[str, np.ndarray], ok_fn) -> Listing:
    """Stage 2a: RelP-ordered drop of unused `pos`, dead sublayers (including cancelling pairs),
    uniform QKs, and dead heads."""
    out = copy.deepcopy(lst)
    L, H, M = out.n_layers, out.heads, out.mlp_dim

    if out.pos.any():
        c = copy.deepcopy(out)
        c.pos[:] = 0.0
        if ok_fn(c):
            out = c

    sublayers: list[tuple[float, int, str]] = []
    for l in range(L):
        if out.ov[l].any():
            sublayers.append((float(scores["ov"][l].sum()), l, "attn"))
        if M > 0 and out.mlp[l].any():
            sublayers.append((float(scores["mlp"][l].sum()), l, "mlp"))
    sublayers.sort(key=lambda t: (t[0], -t[1]))

    def _zero_sub(c: Listing, l: int, kind: str) -> None:
        if kind == "mlp":
            c.mlp[l] = 0.0
        else:
            c.ov[l] = 0.0
            c.qk[l] = 0.0
            c.gamma[l] = 1.0

    for _, l, kind in sublayers:
        if (kind == "mlp" and not out.mlp[l].any()) or (kind == "attn" and not out.ov[l].any()):
            continue
        c = copy.deepcopy(out)
        _zero_sub(c, l, kind)
        if ok_fn(c):
            out = c

    # Multi-layer cancelling-pair check on surviving adjacent sublayers (O(L) forwards)
    surv = []
    for l in range(L):
        if out.ov[l].any():
            surv.append((l, "attn", float(scores["ov"][l].sum())))
        if M > 0 and out.mlp[l].any():
            surv.append((l, "mlp", float(scores["mlp"][l].sum())))
    if len(surv) >= 2:
        med_s = float(np.median([s[2] for s in surv]))
        for i in range(len(surv) - 1):
            l1, k1, s1 = surv[i]
            l2, k2, s2 = surv[i + 1]
            if s1 > med_s and s2 > med_s:
                continue
            if ((k1 == "mlp" and not out.mlp[l1].any()) or (k1 == "attn" and not out.ov[l1].any()) or
                    (k2 == "mlp" and not out.mlp[l2].any()) or (k2 == "attn" and not out.ov[l2].any())):
                continue
            c = copy.deepcopy(out)
            _zero_sub(c, l1, k1)
            _zero_sub(c, l2, k2)
            if ok_fn(c):
                out = c

    qk_heads = [
        (float(scores["qk"][l, h].sum()), l, h)
        for l in range(L) for h in range(H)
        if out.ov[l, h].any() and out.qk[l, h].any()
    ]
    qk_heads.sort(key=lambda t: (t[0], -t[1]))
    for _, l, h in qk_heads:
        c = copy.deepcopy(out)
        c.qk[l, h] = 0.0
        c.gamma[l, h] = 1.0
        if ok_fn(c):
            out = c

    live_heads = [
        (float(scores["ov"][l, h].sum()), l, h)
        for l in range(L) for h in range(H)
        if out.ov[l, h].any()
    ]
    live_heads.sort(key=lambda t: (t[0], -t[1]))
    for _, l, h in live_heads:
        if not out.ov[l, h].any():
            continue
        c = copy.deepcopy(out)
        c.ov[l, h] = 0.0
        c.qk[l, h] = 0.0
        c.gamma[l, h] = 1.0
        if ok_fn(c):
            out = c

    return out


def _stage_unit_drop(lst: Listing, x: torch.Tensor, scores: dict[str, np.ndarray], ok_fn) -> Listing:
    """Stage 2b: Per-sublayer RelP bisection (top-down: MLP, QK with RMS gamma compensation, OV)."""
    out = copy.deepcopy(lst)
    L, H, D, M = out.n_layers, out.heads, out.head_dim, out.mlp_dim
    for l in range(L - 1, -1, -1):
        if M > 0 and out.mlp[l].any():
            alive = [u for u in range(M) if out.mlp[l, u].any()]
            order = sorted(alive, key=lambda u: scores["mlp"][l, u], reverse=True)
            lo, hi, best_k = 0, len(order), len(order)
            while lo <= hi:
                mid = (lo + hi) // 2
                c = copy.deepcopy(out)
                for u in order[mid:]:
                    c.mlp[l, u] = 0.0
                if ok_fn(c):
                    best_k = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            for u in order[best_k:]:
                out.mlp[l, u] = 0.0

        run_cur = interpret(out, x)
        for h in range(H):
            if not out.qk[l, h].any():
                continue
            alive = [u for u in range(D) if out.qk[l, h, u].any()]
            order = sorted(alive, key=lambda u: scores["qk"][l, h, u], reverse=True)
            lo, hi, best_k = 0, len(order), len(order)
            best_cand = out
            while lo <= hi:
                mid = (lo + hi) // 2
                c_comp = _qk_prune_head(out, run_cur, l, h, order[:mid], compensate=True)
                if ok_fn(c_comp):
                    best_k, best_cand = mid, c_comp
                    hi = mid - 1
                else:
                    c_raw = _qk_prune_head(out, run_cur, l, h, order[:mid], compensate=False)
                    if ok_fn(c_raw):
                        best_k, best_cand = mid, c_raw
                        hi = mid - 1
                    else:
                        lo = mid + 1
            out = best_cand

        if out.ov[l].any():
            alive = [(h, u) for h in range(H) for u in range(D) if out.ov[l, h, u].any()]
            order = sorted(alive, key=lambda hu: scores["ov"][l, hu[0], hu[1]], reverse=True)
            lo, hi, best_k = 0, len(order), len(order)
            while lo <= hi:
                mid = (lo + hi) // 2
                c = copy.deepcopy(out)
                for h, u in order[mid:]:
                    c.ov[l, h, u] = 0.0
                for h in range(H):
                    if not c.ov[l, h].any():
                        c.qk[l, h] = 0.0
                        c.gamma[l, h] = 1.0
                if ok_fn(c):
                    best_k = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            for h, u in order[best_k:]:
                out.ov[l, h, u] = 0.0
            for h in range(H):
                if not out.ov[l, h].any():
                    out.qk[l, h] = 0.0
                    out.gamma[l, h] = 1.0
    return out


# --- Stage 3a: snap units (single owner of constant-open / constant-Q / always-closed criteria) --

def _stage_snap_units(lst: Listing, x: torch.Tensor, ok_fn) -> Listing:
    """Stage 3a: Snap always-closed OV/MLP/QK units to 0, key-constant QK channels to 0 (exact
    softmax invariance), and constant-open OV/MLP gates & constant-Q queries to 1-term `one_slot`.

    Running snapping BEFORE realignment and head merging eliminates duplicate open-gate thresholds:
    downstream stages detect constant-open units purely structurally (`_is_snapped_open_gate`).
    """
    out = copy.deepcopy(lst)
    run = interpret(out, x)
    L, H, D, M, d = out.n_layers, out.heads, out.head_dim, out.mlp_dim, out.d
    one_slot = _constant_anchor_slot(run, d)

    # 1. Always-closed OV & MLP units -> 0
    c = copy.deepcopy(out)
    n_closed = 0
    for l in range(L):
        nr_a = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        for h in range(H):
            for u in range(D):
                if not c.ov[l, h, u].any():
                    continue
                gp = nr_a[:, at] @ torch.as_tensor(c.ov[l, h, u, 0], dtype=torch.float64)
                if float(torch.sigmoid(gp).max().item()) < 0.02:
                    c.ov[l, h, u] = 0.0
                    n_closed += 1
            if not c.ov[l, h].any():
                c.qk[l, h] = 0.0
                c.gamma[l, h] = 1.0
        if M > 0 and c.mlp[l].any():
            nr_m = _norm_resid(run, f"L{l} mlp")
            for u in range(M):
                if not c.mlp[l, u].any():
                    continue
                gp = nr_m @ torch.as_tensor(c.mlp[l, u, 0], dtype=torch.float64)
                if float(gp.max().item()) < -6.0:
                    c.mlp[l, u] = 0.0
                    n_closed += 1
    if n_closed > 0 and ok_fn(c):
        out = c
        run = interpret(out, x)

    # 2. Always-closed or key-constant QK channels -> 0 (exact softmax invariance for constant k_j)
    for l in range(L):
        nr_a = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        for h in range(H):
            alive = [u for u in range(D) if out.qk[l, h, u].any()]
            if not alive:
                continue
            drop_q: set[int] = set()
            for u in alive:
                q_pre = nr_a[:, at] @ torch.as_tensor(out.qk[l, h, u, 0], dtype=torch.float64)
                k_pre = nr_a @ torch.as_tensor(out.qk[l, h, u, 1], dtype=torch.float64)
                if float(q_pre.max().item()) < -6.0 or float(k_pre.max().item()) < -6.0:
                    drop_q.add(u)
                    continue
                ks = F.silu(k_pre)
                k_rms = float(ks.pow(2).mean().sqrt().item())
                k_seq_std = float(ks.std(dim=1).pow(2).mean().sqrt().item()) if ks.shape[1] > 1 else 0.0
                if k_rms > 1e-8 and k_seq_std < 0.02 * k_rms:
                    drop_q.add(u)
            if drop_q:
                keep_idx = [u for u in alive if u not in drop_q]
                for comp in (True, False):
                    cand = _qk_prune_head(out, run, l, h, keep_idx, compensate=comp)
                    if ok_fn(cand):
                        out = cand
                        run = interpret(out, x)
                        break

    if one_slot is None:
        return canonicalize_gauge(out, center_reads=False)

    # 3. Constant-open OV gates -> 1-term one_slot (batch fast path, per-head fallback)
    ov_snaps: dict[tuple[int, int], list[tuple[int, float]]] = {}
    for l in range(L):
        nr_a = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        nr_one = float(nr_a[:, at, one_slot].mean().item())
        if abs(nr_one) < 0.05:
            continue
        for h in range(H):
            for u in range(D):
                if not out.ov[l, h, u].any() or _is_snapped_open_gate(out.ov[l, h, u, 0], one_slot, nr_one):
                    continue
                gp = nr_a[:, at] @ torch.as_tensor(out.ov[l, h, u, 0], dtype=torch.float64)
                g = torch.sigmoid(gp)
                if float(g.mean().item()) > 0.90 and float(g.std().item()) < 0.03:
                    ov_snaps.setdefault((l, h), []).append((u, float(gp.mean().item()) / nr_one))
    if ov_snaps:
        c = copy.deepcopy(out)
        for (l, h), items in ov_snaps.items():
            for u, val in items:
                c.ov[l, h, u, 0] = 0.0
                c.ov[l, h, u, 0, one_slot] = np.float32(val)
        if ok_fn(c):
            out = c
        else:
            for (l, h), items in ov_snaps.items():
                c = copy.deepcopy(out)
                for u, val in items:
                    c.ov[l, h, u, 0] = 0.0
                    c.ov[l, h, u, 0, one_slot] = np.float32(val)
                if ok_fn(c):
                    out = c

    # 4. Constant-gate MLP units -> 1-term one_slot (batch fast path, per-layer fallback)
    mlp_snaps: dict[int, list[tuple[int, float]]] = {}
    for l in range(L):
        if M == 0 or not out.mlp[l].any():
            continue
        nr_m = _norm_resid(run, f"L{l} mlp")
        nr_one = float(nr_m[..., one_slot].mean().item())
        if abs(nr_one) < 0.05:
            continue
        for u in range(M):
            if not out.mlp[l, u].any() or _is_snapped_open_gate(out.mlp[l, u, 0], one_slot, nr_one):
                continue
            gp = nr_m @ torch.as_tensor(out.mlp[l, u, 0], dtype=torch.float64)
            mu, sd = float(gp.mean().item()), float(gp.std().item())
            if mu > 1.5 and sd < 0.03 * mu:
                mlp_snaps.setdefault(l, []).append((u, mu / nr_one))
    if mlp_snaps:
        c = copy.deepcopy(out)
        for l, items in mlp_snaps.items():
            for u, val in items:
                c.mlp[l, u, 0] = 0.0
                c.mlp[l, u, 0, one_slot] = np.float32(val)
        if ok_fn(c):
            out = c
        else:
            for l, items in mlp_snaps.items():
                c = copy.deepcopy(out)
                for u, val in items:
                    c.mlp[l, u, 0] = 0.0
                    c.mlp[l, u, 0, one_slot] = np.float32(val)
                if ok_fn(c):
                    out = c

    # 5. Constant-Q QK channels (`key`-only score factors) -> 1-term one_slot
    c = copy.deepcopy(out)
    n_qsnap = 0
    for l in range(L):
        nr_a = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        nr_one = float(nr_a[:, at, one_slot].mean().item())
        if abs(nr_one) < 0.05:
            continue
        for h in range(H):
            for u in range(D):
                if not c.qk[l, h, u].any() or _is_snapped_open_gate(c.qk[l, h, u, 0], one_slot, nr_one):
                    continue
                qp = nr_a[:, at] @ torch.as_tensor(c.qk[l, h, u, 0], dtype=torch.float64)
                mu, sd = float(qp.mean().item()), float(qp.std().item())
                if mu > 0.5 and sd < 0.03 * mu:
                    c.qk[l, h, u, 0] = 0.0
                    c.qk[l, h, u, 0, one_slot] = np.float32(mu / nr_one)
                    n_qsnap += 1
    if n_qsnap > 0 and ok_fn(c):
        out = c

    return canonicalize_gauge(out, center_reads=False)


# --- Stage 3b: kurtosis-guarded SVD realignment of constant-open OV & MLP subsets ----------------

def _stage_realign_subsets(lst: Listing, x: torch.Tensor, ok_fn, *, allow_same_rank: bool = True) -> Listing:
    """Stage 3b: SVD-realign structurally constant-open (`one_slot`-snapped) OV subsets inside any
    head and constant-open MLP subsets inside any layer whenever kurtosis vs. Haar rotations
    confirms the subset's basis is unprivileged. Gated units in the same head/layer stay untouched."""
    out = copy.deepcopy(lst)
    run = interpret(out, x)
    L, H, D, M, d = out.n_layers, out.heads, out.head_dim, out.mlp_dim, out.d
    one_slot = _constant_anchor_slot(run, d)
    if one_slot is None:
        return out

    # 1. Constant-open OV subsets within each head
    for l in range(L):
        nr_a = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        nr_one = float(nr_a[:, at, one_slot].mean().item())
        if abs(nr_one) < 0.05:
            continue
        A_l = run.layers[l]["A"]
        for h in range(H):
            open_ov = [u for u in range(D) if out.ov[l, h, u].any() and _is_snapped_open_gate(out.ov[l, h, u, 0], one_slot, nr_one)]
            if len(open_ov) <= 1:
                continue
            Wg = torch.as_tensor(out.ov[l, h, open_ov, 0], dtype=torch.float64)
            Wv = torch.as_tensor(out.ov[l, h, open_ov, 1], dtype=torch.float64)
            g_mean = torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(open_ov)).mean(0).numpy()
            o_open = torch.einsum("bij,bjk->bik", A_l[:, h], nr_a @ Wv.T).reshape(-1, len(open_ov))
            if not _basis_is_unprivileged(o_open):
                continue
            M_ov = (out.ov[l, h, open_ov, 2].astype(np.float64) * g_mean[:, None]).T @ out.ov[l, h, open_ov, 1].astype(np.float64)
            U, S, Vt = np.linalg.svd(M_ov, full_matrices=False)
            nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
            max_r = min(len(open_ov) if allow_same_rank else len(open_ov) - 1, nz_r)
            if max_r <= 0:
                continue
            gv = np.zeros(d, dtype=np.float32)
            gv[one_slot] = np.float32(6.0 / nr_one)
            g_eff = float(1.0 / (1.0 + math.exp(-6.0)))
            lo, hi, best_r = 1, max_r, None
            while lo <= hi:
                mid = (lo + hi) // 2
                c = copy.deepcopy(out)
                for u in open_ov:
                    c.ov[l, h, u] = 0.0
                for r_i in range(mid):
                    dst = open_ov[r_i]
                    c.ov[l, h, dst, 0] = gv
                    c.ov[l, h, dst, 1] = Vt[r_i].astype(np.float32)
                    c.ov[l, h, dst, 2] = (U[:, r_i] * (S[r_i] / g_eff)).astype(np.float32)
                if ok_fn(c):
                    best_r = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            if best_r is not None:
                for u in open_ov:
                    out.ov[l, h, u] = 0.0
                for r_i in range(best_r):
                    dst = open_ov[r_i]
                    out.ov[l, h, dst, 0] = gv
                    out.ov[l, h, dst, 1] = Vt[r_i].astype(np.float32)
                    out.ov[l, h, dst, 2] = (U[:, r_i] * (S[r_i] / g_eff)).astype(np.float32)

    # 2. Constant-open MLP subsets within each layer
    if M > 1:
        for l in range(L):
            if not out.mlp[l].any():
                continue
            nr_m = _norm_resid(run, f"L{l} mlp")
            nr_one = float(nr_m[..., one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            open_mlp = [u for u in range(M) if out.mlp[l, u].any() and _is_snapped_open_gate(out.mlp[l, u, 0], one_slot, nr_one)]
            if len(open_mlp) <= 1:
                continue
            Wg = torch.as_tensor(out.mlp[l, open_mlp, 0], dtype=torch.float64)
            Wu = torch.as_tensor(out.mlp[l, open_mlp, 1], dtype=torch.float64)
            a_mean = F.silu(nr_m @ Wg.T).reshape(-1, len(open_mlp)).mean(0).numpy()
            u_open = (nr_m @ Wu.T).reshape(-1, len(open_mlp))
            if not _basis_is_unprivileged(u_open):
                continue
            M_mlp = (out.mlp[l, open_mlp, 2].astype(np.float64) * a_mean[:, None]).T @ out.mlp[l, open_mlp, 1].astype(np.float64)
            U, S, Vt = np.linalg.svd(M_mlp, full_matrices=False)
            nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
            max_r = min(len(open_mlp) if allow_same_rank else len(open_mlp) - 1, nz_r)
            if max_r <= 0:
                continue
            gv = np.zeros(d, dtype=np.float32)
            gv[one_slot] = np.float32(6.0 / nr_one)
            a_eff = float(6.0 / (1.0 + math.exp(-6.0)))
            lo, hi, best_r = 1, max_r, None
            while lo <= hi:
                mid = (lo + hi) // 2
                c = copy.deepcopy(out)
                for u in open_mlp:
                    c.mlp[l, u] = 0.0
                for r_i in range(mid):
                    dst = open_mlp[r_i]
                    c.mlp[l, dst, 0] = gv
                    c.mlp[l, dst, 1] = Vt[r_i].astype(np.float32)
                    c.mlp[l, dst, 2] = (U[:, r_i] * (S[r_i] / a_eff)).astype(np.float32)
                if ok_fn(c):
                    best_r = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            if best_r is not None:
                for u in open_mlp:
                    out.mlp[l, u] = 0.0
                for r_i in range(best_r):
                    dst = open_mlp[r_i]
                    out.mlp[l, dst, 0] = gv
                    out.mlp[l, dst, 1] = Vt[r_i].astype(np.float32)
                    out.mlp[l, dst, 2] = (U[:, r_i] * (S[r_i] / a_eff)).astype(np.float32)

    return canonicalize_gauge(out, center_reads=False)


# --- Stage 3c: generalized twin-head merging (A U B with A U C, behavioral B~=C, open subsets) ---

def _stage_merge_heads(lst: Listing, x: torch.Tensor, ok_fn, *, tv_tol: float = 0.06) -> Listing:
    """Stage 3c: Generalized merging of TV-matched twin heads `h1 = A U B`, `h2 = A U C`:
    1. Cross-head activation-space folding of overlapping units `A` (shrinking `h2` even if `h2`
       cannot yet collapse completely).
    2. Behavioral-equivalence collapse of unmatched remainders `Y_C ~= alpha * Y_B` (different
       implementations of the same function -> keep the sparser side scaled by `1 + alpha`).
    3. SVD merging of snapped constant-open unprivileged sub-bundles `B_open + C_open` (leaving
       gated units untouched).
    4. Migration of remaining `C` units into free slots of `h1`, dropping `h2` when empty.
    """
    out = copy.deepcopy(lst)
    run = interpret(out, x)
    L, H, D, d = out.n_layers, out.heads, out.head_dim, out.d
    one_slot = _constant_anchor_slot(run, d)

    def _head_ov_acts(cur: Listing, cur_run: Run, l: int, h: int, units: list[int]):
        nr_a = _norm_resid(cur_run, f"L{l} attn")
        at = slice(-1, None) if (cur.readout == "last" and l == L - 1) else slice(None)
        A_h = cur_run.layers[l]["A"][:, h]
        Wg = torch.as_tensor(cur.ov[l, h, units, 0], dtype=torch.float64)
        Wv = torch.as_tensor(cur.ov[l, h, units, 1], dtype=torch.float64)
        g_acts = torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(units)).numpy()
        o_acts = torch.einsum("bij,bjk->bik", A_h, nr_a @ Wv.T).reshape(-1, len(units)).numpy()
        vs = cur.ov[l, h, units, 1].astype(np.float64)
        ws = cur.ov[l, h, units, 2].astype(np.float64)
        return g_acts, o_acts, vs, ws

    for l in range(L):
        A_l = run.layers[l]["A"]
        nr_a = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        nr_one = float(nr_a[:, at, one_slot].mean().item()) if one_slot is not None else 0.0

        alive = [h for h in range(H) if out.ov[l, h].any()]
        pairs = []
        for idx, h1 in enumerate(alive):
            for h2 in alive[idx + 1:]:
                tv = float(0.5 * (A_l[:, h1] - A_l[:, h2]).abs().sum(-1).mean().item())
                if tv < tv_tol:
                    pairs.append((tv, h1, h2))
        pairs.sort(key=lambda t: t[0])

        dead_h: set[int] = set()
        for _, h1, h2 in pairs:
            if h1 in dead_h or h2 in dead_h:
                continue
            a1 = [u for u in range(D) if out.ov[l, h1, u].any()]
            a2 = [u for u in range(D) if out.ov[l, h2, u].any()]
            if not a1 or not a2:
                continue

            # 1. Cross-head overlap folding (A): merge matching OV pairs from h2 into h1
            g1, o1, v1, w1 = _head_ov_acts(out, run, l, h1, a1)
            g2, o2, v2, w2 = _head_ov_acts(out, run, l, h2, a2)
            ov_pairs = []
            for i, u1 in enumerate(a1):
                for j, u2 in enumerate(a2):
                    res = _best_bilinear_merge_vectors(g1[:, i], o1[:, i], v1[i], w1[i],
                                                       g2[:, j], o2[:, j], v2[j], w2[j])
                    if res is not None and res[0] < 0.35:
                        ov_pairs.append((res[0], u1, u2, res[2], res[3]))
            ov_pairs.sort(key=lambda t: t[0])
            matched1: set[int] = set()
            matched2: set[int] = set()
            for _, u1, u2, v_new, w_new in ov_pairs:
                if u1 in matched1 or u2 in matched2:
                    continue
                c = copy.deepcopy(out)
                c.ov[l, h1, u1, 1] = v_new.astype(np.float32)
                c.ov[l, h1, u1, 2] = w_new.astype(np.float32)
                c.ov[l, h2, u2] = 0.0
                if not c.ov[l, h2].any():
                    c.qk[l, h2] = 0.0
                    c.gamma[l, h2] = 1.0
                if ok_fn(c):
                    out = c
                    matched1.add(u1)
                    matched2.add(u2)

            if not out.ov[l, h2].any():
                dead_h.add(h2)
                run = interpret(out, x)
                continue

            # 2. Behavioral equivalence of unmatched remainders B (in h1) vs C (in h2)
            B_u = [u for u in range(D) if out.ov[l, h1, u].any() and u not in matched1]
            C_u = [u for u in range(D) if out.ov[l, h2, u].any()]
            if B_u and C_u:
                gb, ob, _, wb = _head_ov_acts(out, run, l, h1, B_u)
                gc, oc, _, wc = _head_ov_acts(out, run, l, h2, C_u)
                YB = (gb * ob) @ wb  # [N, d]
                YC = (gc * oc) @ wc  # [N, d]
                yb_sq = float(np.sum(YB * YB))
                yc_sq = float(np.sum(YC * YC))
                if yb_sq > 1e-20 and yc_sq > 1e-20:
                    alpha = float(np.sum(YC * YB) / yb_sq)
                    rel_err = math.sqrt(max(0.0, yc_sq - alpha * alpha * yb_sq) / yc_sq)
                    if rel_err < 0.30 and abs(alpha) > 1e-3:
                        if len(B_u) <= len(C_u):
                            # Keep sparser B in h1 scaled by (1 + alpha), drop C in h2
                            c = copy.deepcopy(out)
                            for u in B_u:
                                c.ov[l, h1, u, 2] = (c.ov[l, h1, u, 2].astype(np.float64) * (1.0 + alpha)).astype(np.float32)
                            for u in C_u:
                                c.ov[l, h2, u] = 0.0
                            if not c.ov[l, h2].any():
                                c.qk[l, h2] = 0.0
                                c.gamma[l, h2] = 1.0
                            if ok_fn(c):
                                out = c
                                if not out.ov[l, h2].any():
                                    dead_h.add(h2)
                                    run = interpret(out, x)
                                    continue
                        else:
                            # C is sparser than B: replace B in h1 with C scaled by (1 + 1/alpha)
                            free_plus_b = [u for u in range(D) if not out.ov[l, h1, u].any()] + B_u
                            if len(C_u) <= len(free_plus_b):
                                c = copy.deepcopy(out)
                                for u in B_u:
                                    c.ov[l, h1, u] = 0.0
                                for dst, src in zip(free_plus_b, C_u):
                                    c.ov[l, h1, dst] = c.ov[l, h2, src]
                                    c.ov[l, h1, dst, 2] = (c.ov[l, h1, dst, 2].astype(np.float64) * (1.0 + 1.0 / alpha)).astype(np.float32)
                                    c.ov[l, h2, src] = 0.0
                                if not c.ov[l, h2].any():
                                    c.qk[l, h2] = 0.0
                                    c.gamma[l, h2] = 1.0
                                if ok_fn(c):
                                    out = c
                                    if not out.ov[l, h2].any():
                                        dead_h.add(h2)
                                        run = interpret(out, x)
                                        continue

            # 3. SVD-merge structurally constant-open unprivileged sub-bundles B_open + C_open
            if one_slot is not None and abs(nr_one) >= 0.05:
                b_open = [u for u in range(D) if out.ov[l, h1, u].any() and _is_snapped_open_gate(out.ov[l, h1, u, 0], one_slot, nr_one)]
                c_open = [u for u in range(D) if out.ov[l, h2, u].any() and _is_snapped_open_gate(out.ov[l, h2, u, 0], one_slot, nr_one)]
                if c_open and len(b_open) + len(c_open) >= 2:
                    gbo, obo, vbo, wbo = _head_ov_acts(out, run, l, h1, b_open) if b_open else (np.zeros((1, 0)), np.zeros((1, 0)), np.zeros((0, d)), np.zeros((0, d)))
                    gco, oco, vco, wco = _head_ov_acts(out, run, l, h2, c_open)
                    o_comb = torch.as_tensor(np.concatenate([obo, oco], axis=1) if b_open else oco, dtype=torch.float64)
                    if _basis_is_unprivileged(o_comb):
                        M_comb = (wco * gco.mean(0)[:, None]).T @ vco
                        if b_open:
                            M_comb = M_comb + (wbo * gbo.mean(0)[:, None]).T @ vbo
                        U, S, Vt = np.linalg.svd(M_comb, full_matrices=False)
                        free1 = [u for u in range(D) if not out.ov[l, h1, u].any()]
                        avail = b_open + free1
                        nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
                        max_r = min(len(avail), nz_r)
                        if max_r > 0:
                            gv = np.zeros(d, dtype=np.float32)
                            gv[one_slot] = np.float32(6.0 / nr_one)
                            g_eff = float(1.0 / (1.0 + math.exp(-6.0)))
                            lo, hi, best_r = 1, max_r, None
                            while lo <= hi:
                                mid = (lo + hi) // 2
                                c = copy.deepcopy(out)
                                for u in b_open:
                                    c.ov[l, h1, u] = 0.0
                                for u in c_open:
                                    c.ov[l, h2, u] = 0.0
                                for r_i in range(mid):
                                    dst = avail[r_i]
                                    c.ov[l, h1, dst, 0] = gv
                                    c.ov[l, h1, dst, 1] = Vt[r_i].astype(np.float32)
                                    c.ov[l, h1, dst, 2] = (U[:, r_i] * (S[r_i] / g_eff)).astype(np.float32)
                                if not c.ov[l, h2].any():
                                    c.qk[l, h2] = 0.0
                                    c.gamma[l, h2] = 1.0
                                if ok_fn(c):
                                    best_r = mid
                                    hi = mid - 1
                                else:
                                    lo = mid + 1
                            if best_r is not None:
                                for u in b_open:
                                    out.ov[l, h1, u] = 0.0
                                for u in c_open:
                                    out.ov[l, h2, u] = 0.0
                                for r_i in range(best_r):
                                    dst = avail[r_i]
                                    out.ov[l, h1, dst, 0] = gv
                                    out.ov[l, h1, dst, 1] = Vt[r_i].astype(np.float32)
                                    out.ov[l, h1, dst, 2] = (U[:, r_i] * (S[r_i] / g_eff)).astype(np.float32)
                                if not out.ov[l, h2].any():
                                    out.qk[l, h2] = 0.0
                                    out.gamma[l, h2] = 1.0
                                    dead_h.add(h2)
                                    run = interpret(out, x)
                                    continue

            # 4. Migrate any remaining units in h2 into free slots of h1
            free1 = [u for u in range(D) if not out.ov[l, h1, u].any()]
            rem2 = [u for u in range(D) if out.ov[l, h2, u].any()]
            if rem2 and len(rem2) <= len(free1):
                c = copy.deepcopy(out)
                for dc, sc in zip(free1, rem2):
                    c.ov[l, h1, dc] = c.ov[l, h2, sc]
                c.ov[l, h2] = 0.0
                c.qk[l, h2] = 0.0
                c.gamma[l, h2] = 1.0
                if ok_fn(c):
                    out = c
                    dead_h.add(h2)
                    run = interpret(out, x)

    return canonicalize_gauge(out, center_reads=False)


# --- Stage 3d: activation-space functional unit merging (OV, QK, MLP) ----------------------------

def _stage_merge_units(lst: Listing, x: torch.Tensor, ok_fn) -> Listing:
    """Stage 3d: Activation-space functional merging of within-head OV & QK pairs (exact
    head-RMSNorm-preserving QK merge) and within-layer MLP pairs ranked by output/score residual."""
    out = copy.deepcopy(lst)
    run = interpret(out, x)
    L, H, D, M = out.n_layers, out.heads, out.head_dim, out.mlp_dim

    for l in range(L):
        nr_a = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        A_l = run.layers[l]["A"]

        # 1. OV unit merging within each head
        for h in range(H):
            act = [u for u in range(D) if out.ov[l, h, u].any()]
            if len(act) <= 1:
                continue
            Wg = torch.as_tensor(out.ov[l, h, act, 0], dtype=torch.float64)
            Wv = torch.as_tensor(out.ov[l, h, act, 1], dtype=torch.float64)
            g_acts = torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(act)).numpy()
            v_acts = torch.einsum("bij,bjk->bik", A_l[:, h], nr_a @ Wv.T).reshape(-1, len(act)).numpy()
            vs = out.ov[l, h, act, 1].astype(np.float64)
            ws = out.ov[l, h, act, 2].astype(np.float64)

            cands = []
            for i in range(len(act)):
                for j in range(i + 1, len(act)):
                    res = _best_bilinear_pair_merge(g_acts, v_acts, vs, ws, i, j)
                    if res is not None and res[0] < 0.35:
                        cands.append((res[0], act[i], act[j], res[2], res[3]))
            cands.sort(key=lambda t: t[0])
            touched: set[int] = set()
            for _, c1, c2, v_new, w_new in cands:
                if c1 in touched or c2 in touched:
                    continue
                cand = copy.deepcopy(out)
                cand.ov[l, h, c1, 1] = v_new.astype(np.float32)
                cand.ov[l, h, c1, 2] = w_new.astype(np.float32)
                cand.ov[l, h, c2] = 0.0
                if ok_fn(cand):
                    out = cand
                    touched.add(c1)
                    touched.add(c2)

        # 2. QK channel merging within each head
        for h in range(H):
            act_q = [u for u in range(D) if out.qk[l, h, u].any()]
            if len(act_q) <= 1:
                continue
            Wq = torch.as_tensor(out.qk[l, h, act_q, 0], dtype=torch.float64)
            Wk = torch.as_tensor(out.qk[l, h, act_q, 1], dtype=torch.float64)
            qs = F.silu(nr_a[:, at] @ Wq.T).reshape(-1, len(act_q)).numpy()
            ks = F.silu(nr_a @ Wk.T).reshape(-1, len(act_q)).numpy()

            qk_cands = []
            for i in range(len(act_q)):
                q1, k1 = qs[:, i], ks[:, i]
                q1s, k1s = float(np.dot(q1, q1)), float(np.dot(k1, k1))
                if q1s <= 1e-20 or k1s <= 1e-20:
                    continue
                for j in range(i + 1, len(act_q)):
                    q2, k2 = qs[:, j], ks[:, j]
                    q2s, k2s = float(np.dot(q2, q2)), float(np.dot(k2, k2))
                    if q2s <= 1e-20 or k2s <= 1e-20:
                        continue
                    aq = float(np.dot(q2, q1) / q1s)
                    bk = float(np.dot(k2, k1) / k1s)
                    q_err = math.sqrt(max(0.0, q2s - aq * aq * q1s) / q2s)
                    k_err = math.sqrt(max(0.0, k2s - bk * bk * k1s) / k2s)
                    err = max(q_err, k_err)
                    if err < 0.25:
                        qk_cands.append((err, act_q[i], act_q[j], aq, bk, aq * bk))
            qk_cands.sort(key=lambda t: t[0])
            touched_q: set[int] = set()
            for _, c1, c2, aq, bk, scale in qk_cands:
                if c1 in touched_q or c2 in touched_q:
                    continue
                accepted = False
                c_norm = copy.deepcopy(out)
                sq = math.sqrt(1.0 + aq * aq)
                sk = math.sqrt(1.0 + bk * bk)
                c_norm.qk[l, h, c1, 0] = (c_norm.qk[l, h, c1, 0].astype(np.float64) * sq).astype(np.float32)
                c_norm.qk[l, h, c1, 1] = (c_norm.qk[l, h, c1, 1].astype(np.float64) * sk).astype(np.float32)
                c_norm.gamma[l, h, c1] = np.float32((c_norm.gamma[l, h, c1] + scale * c_norm.gamma[l, h, c2]) / (sq * sk))
                c_norm.qk[l, h, c2] = 0.0
                c_norm.gamma[l, h, c2] = 1.0
                if ok_fn(c_norm):
                    out = c_norm
                    touched_q.add(c1)
                    touched_q.add(c2)
                    accepted = True
                if not accepted:
                    cur_alive = [u for u in range(D) if out.qk[l, h, u].any() and u != c2]
                    base = copy.deepcopy(out)
                    base.gamma[l, h, c1] = np.float32(base.gamma[l, h, c1] + scale * base.gamma[l, h, c2])
                    for comp in (True, False):
                        cand = _qk_prune_head(base, run, l, h, cur_alive, compensate=comp)
                        if ok_fn(cand):
                            out = cand
                            touched_q.add(c1)
                            touched_q.add(c2)
                            accepted = True
                            break
                if accepted:
                    run = interpret(out, x)

        # 3. MLP unit merging within layer l
        if M > 1 and out.mlp[l].any():
            act_m = [u for u in range(M) if out.mlp[l, u].any()]
            if len(act_m) > 1:
                nr_m = _norm_resid(run, f"L{l} mlp")
                Wg_m = torch.as_tensor(out.mlp[l, act_m, 0], dtype=torch.float64)
                Wu_m = torch.as_tensor(out.mlp[l, act_m, 1], dtype=torch.float64)
                g_acts = F.silu(nr_m @ Wg_m.T).reshape(-1, len(act_m)).numpy()
                u_acts = (nr_m @ Wu_m.T).reshape(-1, len(act_m)).numpy()
                us = out.mlp[l, act_m, 1].astype(np.float64)
                ws = out.mlp[l, act_m, 2].astype(np.float64)

                m_cands = []
                for i in range(len(act_m)):
                    for j in range(i + 1, len(act_m)):
                        res = _best_bilinear_pair_merge(g_acts, u_acts, us, ws, i, j)
                        if res is not None and res[0] < 0.35:
                            m_cands.append((res[0], act_m[i], act_m[j], res[2], res[3]))
                m_cands.sort(key=lambda t: t[0])
                touched_m: set[int] = set()
                for _, c1, c2, u_new, w_new in m_cands:
                    if c1 in touched_m or c2 in touched_m:
                        continue
                    cand = copy.deepcopy(out)
                    cand.mlp[l, c1, 1] = u_new.astype(np.float32)
                    cand.mlp[l, c1, 2] = w_new.astype(np.float32)
                    cand.mlp[l, c2] = 0.0
                    if ok_fn(cand):
                        out = cand
                        touched_m.add(c1)
                        touched_m.add(c2)

    return canonicalize_gauge(out, center_reads=False)


# --- Stage 4a / 4b / 5: reframe & drop slots, sparsify & compact, round --------------------------

def _stage_reframe_slots(lst: Listing, x: torch.Tensor, ok_fn, *, force_reframe: bool = True) -> Listing:
    """Stage 4a: Canonical re-framing of the active circuit + dead-slot elimination."""
    out = copy.deepcopy(lst)
    d = out.d
    cur_slots = listing_stats(out)["slots"]
    run = interpret(out, x)
    W_m, R_m = frame.channel_matrices(out, run)
    if not W_m and not R_m:
        return out
    Q = frame.canonical_frame(out, x)
    cand = canonicalize_gauge(asm.reframe(out, Q))
    run = interpret(cand, x)
    W_m, R_m = frame.channel_matrices(cand, run)
    slot_imp = np.zeros(d)
    for mat in (*W_m.values(), *R_m.values()):
        slot_imp += np.diag(mat)
    s_order = np.argsort(-slot_imp)
    lo, hi, best_s = 1, d, d
    while lo <= hi:
        mid = (lo + hi) // 2
        dead = s_order[mid:]
        c = copy.deepcopy(cand)
        for a in ("embed", "pos", "qk", "ov", "mlp", "reads"):
            getattr(c, a)[..., dead] = 0.0
        if ok_fn(c):
            best_s = mid
            hi = mid - 1
        else:
            lo = mid + 1
    if best_s < d:
        dead = s_order[best_s:]
        for a in ("embed", "pos", "qk", "ov", "mlp", "reads"):
            getattr(cand, a)[..., dead] = 0.0
    if not force_reframe and best_s >= cur_slots:
        return out
    return cand


def _compact_units(lst: Listing) -> Listing:
    """Permute active heads, QK channels, OV units, and MLP units to contiguous indices 0, 1, ...
    (an exact gauge symmetry)."""
    out = copy.deepcopy(lst)
    L, H, D, M = out.n_layers, out.heads, out.head_dim, out.mlp_dim
    for l in range(L):
        live_h = [h for h in range(H) if out.ov[l, h].any()]
        if live_h and live_h != list(range(len(live_h))):
            qk_n = np.zeros_like(out.qk[l])
            gm_n = np.ones_like(out.gamma[l])
            ov_n = np.zeros_like(out.ov[l])
            for nh, oh in enumerate(live_h):
                qk_n[nh], gm_n[nh], ov_n[nh] = out.qk[l, oh], out.gamma[l, oh], out.ov[l, oh]
            out.qk[l], out.gamma[l], out.ov[l] = qk_n, gm_n, ov_n
        for h in range(H):
            keep_q = [c for c in range(D) if out.qk[l, h, c].any() or out.gamma[l, h, c] != 1.0]
            q_n = np.zeros_like(out.qk[l, h])
            g_n = np.ones_like(out.gamma[l, h])
            for i, c in enumerate(keep_q):
                q_n[i], g_n[i] = out.qk[l, h, c], out.gamma[l, h, c]
            out.qk[l, h], out.gamma[l, h] = q_n, g_n
            keep_o = [c for c in range(D) if out.ov[l, h, c].any()]
            o_n = np.zeros_like(out.ov[l, h])
            for i, c in enumerate(keep_o):
                o_n[i] = out.ov[l, h, c]
            out.ov[l, h] = o_n
        if M > 0:
            keep_m = [c for c in range(M) if out.mlp[l, c].any()]
            m_n = np.zeros_like(out.mlp[l])
            for i, c in enumerate(keep_m):
                m_n[i] = out.mlp[l, c]
            out.mlp[l] = m_n
    return out


def _stage_sparsify_compact(lst: Listing, ok_fn) -> Listing:
    """Stage 4b: Relative weight sparsification + contiguous unit/head compaction."""
    def _thresh(base: Listing, w_tol: float) -> Listing:
        c = copy.deepcopy(base)
        for a in ("embed", "pos", "qk", "ov", "mlp", "reads"):
            arr = getattr(c, a)
            nrm = np.linalg.norm(arr, axis=-1, keepdims=True)
            arr[np.abs(arr) < w_tol * nrm] = 0.0
        return canonicalize_gauge(c, center_reads=False)

    lo_w, hi_w, best_w = 0.0, 0.35, lst
    for _ in range(7):
        mid_w = 0.5 * (lo_w + hi_w)
        cand = _thresh(lst, mid_w)
        if ok_fn(cand):
            best_w = cand
            lo_w = mid_w
        else:
            hi_w = mid_w
    return _compact_units(best_w)


def _round_sig(arr: np.ndarray, sig: int) -> np.ndarray:
    out = arr.astype(np.float64).copy()
    nz = out != 0
    if not nz.any():
        return arr.copy()
    vals = out[nz]
    mag = np.floor(np.log10(np.abs(vals)))
    scale = 10.0 ** (sig - 1 - mag)
    out[nz] = np.round(vals * scale) / scale
    return out.astype(np.float32)


# --- Public entry points -------------------------------------------------------------------------

def simplify(
    lst: Listing,
    x: torch.Tensor,
    *,
    keep: float | None = 0.985,
    max_kl: float | None = 0.05,
    max_tail_kl: float | None = 0.25,
    scalar: bool = False,
    sigfigs: int | None = 2,
    tv_tol: float = 0.06,
    max_rounds: int = 3,
) -> Simplified:
    """Mechanistically simplify an etaoin listing to a sparse, canonical circuit listing.

    Fidelity guards (all active constraints must hold against the ORIGINAL listing on `x`):
    - `keep`: minimum argmax agreement (or `1 - RMSE/sd` when `scalar=True`). Pass `keep=None`
      for probabilistic/LM models where KL divergence alone should govern fidelity.
    - `max_kl`: maximum mean KL(p_ref || p_new) in nats (ignored when `scalar=True` or `None`).
    - `max_tail_kl`: maximum worst-1% mean KL (CVaR_99) in nats (ignored when `scalar=True` or
      `None`). Protects rare (<=1%) conditional branches and low-frequency edge cases.
    """
    ref_logits = interpret(lst, x).logits
    raw_stats = listing_stats(lst)
    stages: list[dict] = []

    def _metrics(logits: torch.Tensor) -> tuple[float, float | None, float | None]:
        ag = agreement(ref_logits, logits, scalar=scalar)
        if scalar:
            return ag, None, None
        mkl, tkl = kl_divergence(ref_logits, logits)
        return ag, mkl, tkl

    def record(name: str, cur: Listing) -> None:
        ag, mkl, tkl = _metrics(interpret(cur, x).logits)
        row = {"stage": name, "agree": ag, **listing_stats(cur)}
        if mkl is not None:
            row["kl"] = mkl
            row["tail_kl"] = tkl
        stages.append(row)

    def ok(cand: Listing, *, frac: float = 1.0) -> bool:
        lg = interpret(cand, x).logits
        ag, mkl, tkl = _metrics(lg)
        if keep is not None:
            floor = 1.0 - (1.0 - keep) * frac
            if ag < floor:
                return False
        if not scalar and max_kl is not None and mkl is not None:
            if mkl > max_kl * frac:
                return False
        if not scalar and max_tail_kl is not None and tkl is not None:
            if tkl > max_tail_kl * frac:
                return False
        return True

    # Stage 0: Exact gauge canonicalization
    out = canonicalize_gauge(lst)
    record("0_canonicalize", out)

    # Iterative simplification loop until (units, slots, nnz) converges
    rounds_run = 0
    for rnd in range(max(1, max_rounds)):
        rounds_run = rnd + 1
        before = listing_stats(out)
        key_before = (before["units"], before["slots"], before["nnz"])

        f_coarse = 0.6 if rnd == 0 else 0.95
        f_mid = 0.8 if rnd == 0 else 0.95
        f_late = 0.95
        tag = f"r{rnd + 1}"

        # Stage 1: RelP attribution
        scores = relp_attribution(out, x, scalar=scalar)

        # Stage 2a: Coarse drop (pos -> sublayers -> uniform QK -> heads)
        out = _stage_coarse_drop(out, scores, lambda c, f=f_coarse: ok(c, frac=f))
        record(f"{tag}_2a_coarse_drop", out)

        # Stage 2b: Per-sublayer RelP unit drop (refresh RelP if Stage 2a changed topology)
        if listing_stats(out)["units"] != before["units"]:
            scores = relp_attribution(out, x, scalar=scalar)
        out = _stage_unit_drop(out, x, scores, lambda c, f=f_mid: ok(c, frac=f))
        record(f"{tag}_2b_unit_drop", out)

        # Stage 3a: Snap units (always-closed, key-constant QK, constant-open OV/MLP, constant-Q)
        out = _stage_snap_units(out, x, lambda c, f=f_mid: ok(c, frac=f))
        record(f"{tag}_3a_snap_units", out)

        # Stage 3b: Kurtosis-guarded SVD realignment of structurally constant-open OV & MLP subsets
        out = _stage_realign_subsets(out, x, lambda c, f=f_mid: ok(c, frac=f), allow_same_rank=(rnd == 0))
        record(f"{tag}_3b_realign_subsets", out)

        # Stage 3c: Generalized twin-head merge (overlap A, equivalent B~=C, open subsets, migrate C)
        out = _stage_merge_heads(out, x, lambda c, f=f_mid: ok(c, frac=f), tv_tol=tv_tol)
        record(f"{tag}_3c_merge_heads", out)

        # Stage 3d: Within-head OV/QK and within-layer MLP functional merges
        out = _stage_merge_units(out, x, lambda c, f=f_mid: ok(c, frac=f))
        record(f"{tag}_3d_merge_units", out)

        # Stage 4a: Reframe active subspace & drop dead slots (always canonicalize on round 1;
        # on later rounds only re-rotate if it actually eliminates at least one residual slot)
        out = _stage_reframe_slots(out, x, lambda c, f=f_late: ok(c, frac=f), force_reframe=(rnd == 0))
        record(f"{tag}_4a_reframe_slots", out)

        # Stage 4b: Weight sparsification & index compaction
        out = _stage_sparsify_compact(out, lambda c, f=f_late: ok(c, frac=f))
        record(f"{tag}_4b_sparsify_compact", out)

        after = listing_stats(out)
        key_after = (after["units"], after["slots"], after["nnz"])
        if key_after >= key_before:
            break

    # Stage 5: Final decimal rounding (outside the loop)
    used_sigfigs: int | None = None
    if sigfigs is not None:
        for sf in (sigfigs, sigfigs + 1, sigfigs + 2):
            c = copy.deepcopy(out)
            for a in ("embed", "pos", "qk", "gamma", "ov", "mlp", "reads"):
                setattr(c, a, _round_sig(getattr(c, a), sf))
            if ok(c, frac=1.0):
                out = c
                used_sigfigs = sf
                break
        record("5_round", out)

    final_logits = interpret(out, x).logits
    final_ag, final_kl, final_tail = _metrics(final_logits)
    final_stats = listing_stats(out)
    diff = (final_logits - ref_logits).abs()
    report = {
        "keep": keep,
        "max_kl": None if scalar else max_kl,
        "max_tail_kl": None if scalar else max_tail_kl,
        "metric": "1 - RMSE/sd" if scalar else "agreement",
        "agree": final_ag,
        "kl": final_kl,
        "tail_kl": final_tail,
        "logit_mae": float(diff.mean().item()),
        "logit_max": float(diff.max().item()),
        "sigfigs": used_sigfigs,
        "rounds": rounds_run,
        "raw": raw_stats,
        "simplified": final_stats,
        "stages": stages,
    }
    return Simplified(listing=out, report=report)


def simplify_model(
    model,
    *,
    n_samples: int = 2048,
    keep: float | None = 0.985,
    max_kl: float | None = 0.05,
    max_tail_kl: float | None = 0.25,
    sigfigs: int | None = 2,
    x: torch.Tensor | None = None,
) -> tuple[Simplified, torch.Tensor]:
    """Disassemble and simplify a TGATransformer checkpoint on task inputs."""
    cfg = model.cfg
    x = frame.inputs(cfg, n_samples) if x is None else x
    lst = asm.disassemble(model, np.eye(cfg.d_model))
    res = simplify(
        lst, x, keep=keep, max_kl=max_kl, max_tail_kl=max_tail_kl,
        scalar=(cfg.task_type == "scalar"), sigfigs=sigfigs,
    )
    return res, x
