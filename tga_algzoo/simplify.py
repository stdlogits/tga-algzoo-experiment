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
  - Stage 2b (`realign_heads`): SVD rank compression of genuinely constant-open heads ONLY when
    excess kurtosis vs. Haar random rotations confirms the OV basis is unprivileged.
  - Stage 2c (`merge_heads`): TV-distance twin-head merging (OV slot migration, or bilinear SVD
    only when both heads are genuinely constant-open and unprivileged).
  - Stage 3a (`unit_drop`): per-sublayer RelP bisection (MLP, QK with RMS energy-ratio gamma
    compensation, OV).
  - Stage 3b (`merge_units`): activation-space functional merging of OV, MLP, and QK unit pairs
    ranked by exact output/score approximation residual.
  - Stage 4a (`snap_units`): snap always-closed OV/MLP/QK units to 0, key-constant QK channels to
    0 (exact softmax invariance), and constant-open OV/MLP gates & constant-Q queries to 1-term
    reads on the constant anchor slot.
  - Stage 4b (`reframe_slots`): active-subspace canonical re-framing and dead-slot elimination.
  - Stage 4c (`sparsify_compact`): relative weight sparsification and contiguous unit compaction.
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


# --- Helpers: anchor slot, QK pruning, kurtosis privilege check ----------------------------------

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


def _constant_open_ov_info(
    lst: Listing, run: Run, l: int, h: int, act: list[int],
) -> tuple[bool, np.ndarray, torch.Tensor]:
    """Check whether all active OV units in head (l, h) have genuinely constant-open gates
    (mean > 0.90, std < 0.03) and return `(is_const_open, g_means, o_act[N, k])`."""
    nr = _norm_resid(run, f"L{l} attn")
    at = slice(-1, None) if (lst.readout == "last" and l == lst.n_layers - 1) else slice(None)
    A = run.layers[l]["A"][:, h]  # [B, Tq, T]
    Wg = torch.as_tensor(lst.ov[l, h, act, 0], dtype=torch.float64)
    Wv = torch.as_tensor(lst.ov[l, h, act, 1], dtype=torch.float64)
    g = torch.sigmoid(nr[:, at] @ Wg.T).reshape(-1, len(act))
    v = nr @ Wv.T  # [B, T, k]
    o = torch.einsum("bij,bjk->bik", A, v).reshape(-1, len(act))
    g_mean = g.mean(dim=0)
    g_std = g.std(dim=0)
    is_const = bool((g_mean.min().item() > 0.90) and (g_std.max().item() < 0.03))
    return is_const, g_mean.numpy(), o


def _ov_basis_is_unprivileged(o_act: torch.Tensor, *, n_rot: int = 4) -> bool:
    """Return True iff the active OV activations show no excess-kurtosis basis privilege over
    deterministic Haar orthogonal rotations (same metric as `inspect.py`)."""
    k = o_act.shape[-1]
    if k <= 1:
        return True
    raw_k = excess_kurtosis(o_act)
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
        rk = excess_kurtosis(o_act @ R)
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


def _const_open_gate_vec(lst: Listing, run: Run, l: int, h: int, fallback_u: int) -> tuple[np.ndarray, float]:
    """Return `(gate_vec, effective_sigmoid)` for a constant-open OV slot."""
    d = lst.d
    one_slot = _constant_anchor_slot(run, d)
    if one_slot is not None:
        nr = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (lst.readout == "last" and l == lst.n_layers - 1) else slice(None)
        nr_one = float(nr[:, at, one_slot].mean().item())
        if abs(nr_one) >= 0.05:
            gv = np.zeros(d, dtype=np.float32)
            gv[one_slot] = np.float32(6.0 / nr_one)
            return gv, float(1.0 / (1.0 + math.exp(-6.0)))
    gv = lst.ov[l, h, fallback_u, 0].copy()
    nr = _norm_resid(run, f"L{l} attn")
    at = slice(-1, None) if (lst.readout == "last" and l == lst.n_layers - 1) else slice(None)
    g_eff = float(torch.sigmoid(nr[:, at] @ torch.as_tensor(gv, dtype=torch.float64)).mean().item())
    return gv, max(g_eff, 1e-4)


# --- Stage 2a / 2b / 2c: coarse drop, open-head realignment, twin-head merge ---------------------

def _stage_coarse_drop(lst: Listing, scores: dict[str, np.ndarray], ok_fn) -> Listing:
    """Stage 2a: RelP-ordered drop of unused `pos`, dead sublayers (including cancelling pairs),
    uniform QKs, and dead heads."""
    out = copy.deepcopy(lst)
    L, H, M = out.n_layers, out.heads, out.mlp_dim

    # 1. Unused pos
    if out.pos.any():
        c = copy.deepcopy(out)
        c.pos[:] = 0.0
        if ok_fn(c):
            out = c

    # 2. Dead sublayers, RelP-ordered weakest first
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

    # 3. Uniform heads (drop QK on heads whose attention does not need selectivity), weakest QK RelP first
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

    # 4. Dead heads, RelP-ordered weakest first (before head merging!)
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


def _stage_realign_heads(lst: Listing, x: torch.Tensor, ok_fn, *, allow_same_rank: bool = True) -> Listing:
    """Stage 2b: SVD-realign genuinely constant-open heads whenever kurtosis vs. Haar rotations
    confirms the OV basis is unprivileged (canonicalizing into singular-value order and optionally
    truncating rank via bisection)."""
    out = copy.deepcopy(lst)
    run = interpret(out, x)
    L, H, D = out.n_layers, out.heads, out.head_dim
    for l in range(L):
        for h in range(H):
            act = [u for u in range(D) if out.ov[l, h, u].any()]
            if len(act) <= 1:
                continue
            is_const, g_mean, o_act = _constant_open_ov_info(out, run, l, h, act)
            if not is_const or not _ov_basis_is_unprivileged(o_act):
                continue
            W_eff = out.ov[l, h, act, 2].astype(np.float64) * g_mean[:, None]
            V_act = out.ov[l, h, act, 1].astype(np.float64)
            M_ov = W_eff.T @ V_act  # [d, d]
            U, S, Vt = np.linalg.svd(M_ov, full_matrices=False)
            nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
            max_r = min(len(act) if allow_same_rank else len(act) - 1, nz_r)
            if max_r <= 0:
                continue
            gv, g_eff = _const_open_gate_vec(out, run, l, h, act[0])
            lo, hi, best_r = 1, max_r, None
            while lo <= hi:
                mid = (lo + hi) // 2
                c = copy.deepcopy(out)
                c.ov[l, h] = 0.0
                for r_i in range(mid):
                    c.ov[l, h, r_i, 0] = gv
                    c.ov[l, h, r_i, 1] = Vt[r_i].astype(np.float32)
                    c.ov[l, h, r_i, 2] = (U[:, r_i] * (S[r_i] / g_eff)).astype(np.float32)
                if ok_fn(c):
                    best_r = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            if best_r is not None:
                out.ov[l, h] = 0.0
                for r_i in range(best_r):
                    out.ov[l, h, r_i, 0] = gv
                    out.ov[l, h, r_i, 1] = Vt[r_i].astype(np.float32)
                    out.ov[l, h, r_i, 2] = (U[:, r_i] * (S[r_i] / g_eff)).astype(np.float32)
    return canonicalize_gauge(out, center_reads=False)


def _stage_merge_heads(lst: Listing, x: torch.Tensor, ok_fn, *, tv_tol: float = 0.06) -> Listing:
    """Stage 2c: Collapse TV-matched twin heads by OV slot migration, or by exact constant-open
    bilinear SVD when both heads are genuinely constant-open and unprivileged."""
    out = copy.deepcopy(lst)
    run = interpret(out, x)
    L, H, D = out.n_layers, out.heads, out.head_dim
    for l in range(L):
        A = run.layers[l]["A"]
        alive = [h for h in range(H) if out.ov[l, h].any()]
        pairs = []
        for idx, h1 in enumerate(alive):
            for h2 in alive[idx + 1:]:
                tv = float(0.5 * (A[:, h1] - A[:, h2]).abs().sum(-1).mean().item())
                if tv < tv_tol:
                    pairs.append((tv, h1, h2))
        pairs.sort(key=lambda t: t[0])
        merged: set[int] = set()
        for _, h1, h2 in pairs:
            if h1 in merged or h2 in merged:
                continue
            # 1. Try migrating h2's OV units into free slots of h1 (preserves every unit's gate & basis)
            free = [u for u in range(D) if not out.ov[l, h1, u].any()]
            src = [u for u in range(D) if out.ov[l, h2, u].any()]
            if len(src) <= len(free):
                c = copy.deepcopy(out)
                for dc, sc in zip(free, src):
                    c.ov[l, h1, dc] = c.ov[l, h2, sc]
                c.ov[l, h2] = 0.0
                c.qk[l, h2] = 0.0
                c.gamma[l, h2] = 1.0
                if ok_fn(c):
                    out = c
                    merged.add(h2)
                    continue
            # 2. If both heads are genuinely constant-open & unprivileged, sum their bilinear maps
            a1 = [u for u in range(D) if out.ov[l, h1, u].any()]
            is_c1, gm1, o1 = _constant_open_ov_info(out, run, l, h1, a1)
            is_c2, gm2, o2 = _constant_open_ov_info(out, run, l, h2, src)
            if is_c1 and is_c2 and _ov_basis_is_unprivileged(o1) and _ov_basis_is_unprivileged(o2):
                M1 = (out.ov[l, h1, a1, 2].astype(np.float64) * gm1[:, None]).T @ out.ov[l, h1, a1, 1].astype(np.float64)
                M2 = (out.ov[l, h2, src, 2].astype(np.float64) * gm2[:, None]).T @ out.ov[l, h2, src, 1].astype(np.float64)
                U, S, Vt = np.linalg.svd(M1 + M2, full_matrices=False)
                kr = min(D, int((S > S[0] * 0.01).sum())) if S[0] > 0 else 0
                if kr > 0:
                    gv, g_eff = _const_open_gate_vec(out, run, l, h1, a1[0])
                    c = copy.deepcopy(out)
                    c.ov[l, h1] = 0.0
                    for r_i in range(kr):
                        c.ov[l, h1, r_i, 0] = gv
                        c.ov[l, h1, r_i, 1] = Vt[r_i].astype(np.float32)
                        c.ov[l, h1, r_i, 2] = (U[:, r_i] * (S[r_i] / g_eff)).astype(np.float32)
                    c.ov[l, h2] = 0.0
                    c.qk[l, h2] = 0.0
                    c.gamma[l, h2] = 1.0
                    if ok_fn(c):
                        out = c
                        merged.add(h2)
    return canonicalize_gauge(out, center_reads=False)


# --- Stage 3a / 3b: RelP unit drop & activation-space functional unit merge ----------------------

def _stage_unit_drop(lst: Listing, x: torch.Tensor, scores: dict[str, np.ndarray], ok_fn) -> Listing:
    """Stage 3a: Per-sublayer RelP bisection (top-down: MLP, QK with RMS gamma compensation, OV)."""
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


def _best_bilinear_pair_merge(
    g_acts: np.ndarray, v_acts: np.ndarray, vs: np.ndarray, ws: np.ndarray,
    i: int, j: int,
) -> tuple[float, str, np.ndarray, np.ndarray] | None:
    """Evaluate both exact rank-1 factorizations (shared read vs. shared write) for unit pair (i, j)
    in activation space; return `(rel_err, mode, new_v, new_w)` for the tighter fit."""
    g1, g2 = g_acts[:, i], g_acts[:, j]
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

    o1, o2 = v_acts[:, i], v_acts[:, j]
    v1, v2 = vs[i], vs[j]
    w1, w2 = ws[i], ws[j]
    a1, a2 = g1 * o1, g2 * o2

    # Mode A: keep read v1, fold w2 into w1 using least-squares activation ratio o2 ≈ beta_v * o1
    o1_sq = float(np.dot(o1, o1))
    best: tuple[float, str, np.ndarray, np.ndarray] | None = None
    if o1_sq > 1e-20:
        beta_v = float(np.dot(o2, o1) / o1_sq)
        w_new = w1 + (alpha * beta_v) * w2
        err_a = _rank1_merge_err(g1 * o1, w_new, a1, w1, a2, w2)
        best = (err_a, "w", v1, w_new)

    # Mode B: keep write w1, fold v2 into v1 using least-squares write ratio w2 ≈ beta_w * w1
    w1_sq = float(np.dot(w1, w1))
    if w1_sq > 1e-20:
        beta_w = float(np.dot(w2, w1) / w1_sq)
        v_new = v1 + (alpha * beta_w) * v2
        o_new = o1 + (alpha * beta_w) * o2
        err_b = _rank1_merge_err(g1 * o_new, w1, a1, w1, a2, w2)
        if best is None or err_b < best[0]:
            best = (err_b, "v", v_new, w1)

    return best


def _stage_merge_units(lst: Listing, x: torch.Tensor, ok_fn) -> Listing:
    """Stage 3b: Activation-space functional merging of OV, MLP, and QK unit pairs ranked by
    exact output/score residual (no fixed cosine or gate-norm thresholds)."""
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

        # 2. QK channel merging within each head (proportional post-SiLU q and k -> fold into gamma)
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
                # Try exact head-RMSNorm-preserving QK merge first: scale q_c1 by sqrt(1+a^2),
                # k_c1 by sqrt(1+b^2), and gamma_c1 by (g1 + a*b*g2) / sqrt((1+a^2)(1+b^2)),
                # preserving rms_q and rms_k token-by-token for all other channels.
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


# --- Stage 4a / 4b / 4c: snap units, reframe & drop slots, sparsify & compact --------------------

def _stage_snap_units(lst: Listing, x: torch.Tensor, ok_fn) -> Listing:
    """Stage 4a: Snap always-closed OV/MLP/QK units to 0, key-constant QK channels to 0 (exact
    softmax invariance), and constant-open OV/MLP gates & constant-Q queries to 1-term `one_slot`."""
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
                ks = F.silu(k_pre)  # [B, T]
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

    # 3. Constant-open OV gates -> 1-term one_slot
    if one_slot is not None:
        c = copy.deepcopy(out)
        n_snap = 0
        for l in range(L):
            nr_a = _norm_resid(run, f"L{l} attn")
            at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
            nr_one = float(nr_a[:, at, one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            for h in range(H):
                for u in range(D):
                    if not c.ov[l, h, u].any():
                        continue
                    gp = nr_a[:, at] @ torch.as_tensor(c.ov[l, h, u, 0], dtype=torch.float64)
                    g = torch.sigmoid(gp)
                    if float(g.mean().item()) > 0.95 and float(g.std().item()) < 0.03:
                        c.ov[l, h, u, 0] = 0.0
                        c.ov[l, h, u, 0, one_slot] = np.float32(float(gp.mean().item()) / nr_one)
                        n_snap += 1
        if n_snap > 0 and ok_fn(c):
            out = c

        # 4. Constant-gate MLP units -> 1-term one_slot
        c = copy.deepcopy(out)
        n_msnap = 0
        for l in range(L):
            if M == 0 or not c.mlp[l].any():
                continue
            nr_m = _norm_resid(run, f"L{l} mlp")
            nr_one = float(nr_m[..., one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            for u in range(M):
                if not c.mlp[l, u].any():
                    continue
                gp = nr_m @ torch.as_tensor(c.mlp[l, u, 0], dtype=torch.float64)
                mu, sd = float(gp.mean().item()), float(gp.std().item())
                if mu > 1.5 and sd < 0.03 * mu:
                    c.mlp[l, u, 0] = 0.0
                    c.mlp[l, u, 0, one_slot] = np.float32(mu / nr_one)
                    n_msnap += 1
        if n_msnap > 0 and ok_fn(c):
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
                    if not c.qk[l, h, u].any():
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


def _stage_reframe_slots(lst: Listing, x: torch.Tensor, ok_fn, *, force_reframe: bool = True) -> Listing:
    """Stage 4b: Canonical re-framing of the active circuit + dead-slot elimination."""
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
    """Stage 4c: Relative weight sparsification + contiguous unit/head compaction."""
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

        # Stage 2b: Realign unprivileged constant-open heads (kurtosis-guarded SVD; always
        # canonicalize into singular-value order on round 1, only truncate rank on later rounds)
        u_pre2b = listing_stats(out)["units"]
        out = _stage_realign_heads(out, x, lambda c, f=f_mid: ok(c, frac=f), allow_same_rank=(rnd == 0))
        record(f"{tag}_2b_realign_heads", out)

        # Stage 2c: Merge TV-matched twin heads
        out = _stage_merge_heads(out, x, lambda c, f=f_mid: ok(c, frac=f), tv_tol=tv_tol)
        record(f"{tag}_2c_merge_heads", out)

        # Stage 3a: Per-sublayer RelP unit drop (refresh RelP if Stage 2 changed topology)
        if listing_stats(out)["units"] != before["units"] or listing_stats(out)["units"] != u_pre2b:
            scores = relp_attribution(out, x, scalar=scalar)
        out = _stage_unit_drop(out, x, scores, lambda c, f=f_mid: ok(c, frac=f))
        record(f"{tag}_3a_unit_drop", out)

        # Stage 3b: Activation-space functional unit merge (OV, QK, MLP)
        out = _stage_merge_units(out, x, lambda c, f=f_mid: ok(c, frac=f))
        record(f"{tag}_3b_merge_units", out)

        # Stage 4a: Snap units (always-closed, key-constant QK, constant-open OV/MLP, constant-Q)
        out = _stage_snap_units(out, x, lambda c, f=f_late: ok(c, frac=f))
        record(f"{tag}_4a_snap_units", out)

        # Stage 4b: Reframe active subspace & drop dead slots (always canonicalize on round 1;
        # on later rounds only re-rotate if it actually eliminates at least one residual slot)
        out = _stage_reframe_slots(out, x, lambda c, f=f_late: ok(c, frac=f), force_reframe=(rnd == 0))
        record(f"{tag}_4b_reframe_slots", out)

        # Stage 4c: Weight sparsification & index compaction
        out = _stage_sparsify_compact(out, lambda c, f=f_late: ok(c, frac=f))
        record(f"{tag}_4c_sparsify_compact", out)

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
