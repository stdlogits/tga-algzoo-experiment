"""Mechanistic etaoin -> etaoin simplifier for bTGA, Hybrid, and bGDN (docs/shrdlu.md).

Converts a raw etaoin listing into a sparse, legible canonical listing using deterministic weight
and activation passes — no random search or gradient fine-tuning — while reporting the exact
fidelity cost of every pass via `asm.interpret`:

- Stage 0 (`canonicalize`): exact 0-loss gauge normalization (unit-scale balancing, sign alignment,
  bTGA `B_h`/gamma row normalization, bGDN read/conv balancing, dead-by-zero cleanup, and
  classification readout centering).
- Repeat until converged (bounded by `max_rounds`, always checking against the original logits):
  - Stage 1 (`relp`): single forward + RelP backward pass (`relp.py`) scoring every K, Q, B_h
    wire, bGDN alpha/beta control, OV unit, and MLP unit mechanistically.
  - Stage 2a (`coarse_drop`): RelP-ordered removal of unused `pos`, dead sublayers (plus adjacent
    cancelling sublayer pairs), uniform bTGA heads, and dead heads.
  - Stage 2b (`unit_drop`): per-sublayer RelP bisection (MLP, K, Q, individual `B_h` wires, OV).
  - Stage 3a (`snap_units`): snap always-closed OV/MLP/K/Q units to 0, key-constant bTGA K
    channels to 0 (exact softmax invariance), constant-open OV/MLP gates & constant bTGA Q
    queries to 1-term `one_slot`, and constant bGDN `alpha`/`beta` controls & near-lag-0 convs.
  - Stage 3b (`realign_subsets`): kurtosis-guarded SVD realignment of structurally constant-open
    (`one_slot`-snapped) bTGA OV subsets and constant-open MLP subsets.
  - Stage 3c (`merge_heads`): generalized TV-distance twin-head merging on bTGA layers (`A U B`
    with `A U C`: overlap folding, behavioral equivalence `Y_C ~= alpha * Y_B`, constant-open SVD
    merge, and free-slot migration).
  - Stage 3d (`merge_units`): activation-space functional merging of within-head bTGA OV pairs,
    separate K pairs and Q pairs (folding linear combinations into `B_h`), and within-layer MLP
    pairs.
  - Stage 4a (`reframe_slots`): RelP-weighted canonical re-framing and dead-slot elimination.
  - Stage 4b (`sparsify_compact`): relative weight sparsification (including `B_h` and bGDN convs)
    and exact contiguous unit/head compaction (permuting `B_h` rows/columns alongside Q/K).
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
from .asm import EPS, Layer, Listing, Run, _causal_depthwise_conv, interpret
from .inspect import excess_kurtosis, random_orthogonal
from .relp import HALF_RULE_BETA, relp_attribution


@dataclass
class Simplified:
    """Result of simplifying an etaoin listing, with per-stage fidelity accounting."""

    listing: Listing
    report: dict

    def text(self, x: torch.Tensor) -> str:
        """Commented etaoin source for the simplified listing."""
        return frame.slot_comments(self.listing, x) + asm.format_listing(self.listing)


# --- Low-level unit / layer helpers --------------------------------------------------------------

def _eye_row(D: int, c: int) -> np.ndarray:
    e = np.zeros(D, dtype=np.float32)
    e[c] = 1.0
    return e


def _is_eye_row(row: np.ndarray, c: int) -> bool:
    e = np.zeros_like(row)
    e[c] = 1.0
    return bool(np.array_equal(row, e))


def _zero_q_unit(ly: Layer, h: int, c: int) -> None:
    D = ly.q.shape[1]
    ly.q[h, c] = 0.0
    ly.B[h, c] = _eye_row(D, c)
    if ly.mixer == "btga":
        ly.gamma[h, c] = 1.0
    else:
        ly.q_conv[h, c] = 0.0


def _zero_k_unit(ly: Layer, h: int, c: int) -> None:
    D = ly.k.shape[1]
    ly.k[h, c] = 0.0
    if ly.mixer == "bgdn":
        ly.k_conv[h, c] = 0.0
    for i in range(D):
        if ly.q[h, i].any():
            ly.B[h, i, c] = 0.0


def _zero_ov_unit(ly: Layer, h: int, c: int) -> None:
    ly.ov[h, c] = 0.0
    if ly.mixer == "bgdn":
        ly.v_conv[h, c] = 0.0


def _zero_head(ly: Layer, h: int) -> None:
    D = ly.q.shape[1]
    ly.q[h] = 0.0
    ly.k[h] = 0.0
    ly.B[h] = np.eye(D, dtype=np.float32)
    ly.ov[h] = 0.0
    if ly.mixer == "btga":
        ly.gamma[h] = 1.0
    else:
        ly.q_conv[h] = 0.0
        ly.k_conv[h] = 0.0
        ly.v_conv[h] = 0.0
        ly.a_read[h] = 0.0
        ly.b_read[h] = 0.0
        ly.A_log[h] = 0.0
        ly.dt_bias[h] = 0.0


def _zero_mixer(ly: Layer) -> None:
    for h in range(ly.q.shape[0]):
        _zero_head(ly, h)


def _zero_btga_qk(ly: Layer, h: int) -> None:
    D = ly.q.shape[1]
    ly.q[h] = 0.0
    ly.k[h] = 0.0
    ly.gamma[h] = 1.0
    ly.B[h] = np.eye(D, dtype=np.float32)


def _head_alive(ly: Layer, h: int) -> bool:
    return bool(ly.ov[h, :, 2].any())


def _mixer_alive(ly: Layer) -> bool:
    return bool(ly.ov[:, :, 2].any())


def _cleanup_dead_kq(ly: Layer, h: int) -> None:
    """Clean up dead Q/K units and dead B_h wires inside head `h` (0-loss)."""
    D = ly.q.shape[1]
    # Dead Q -> reset row to identity
    for i in range(D):
        dead_q = (not ly.q[h, i].any()) or (not ly.B[h, i].any())
        if ly.mixer == "btga":
            dead_q = dead_q or (float(ly.gamma[h, i]) == 0.0)
        else:
            dead_q = dead_q or (not ly.q_conv[h, i].any())
        if dead_q:
            _zero_q_unit(ly, h, i)

    # Dead K -> zero column in live Q rows
    for j in range(D):
        dead_k = not ly.k[h, j].any()
        if ly.mixer == "bgdn":
            dead_k = dead_k or (not ly.k_conv[h, j].any())
        if dead_k:
            _zero_k_unit(ly, h, j)

    # Second pass: Q rows that lost all live K targets become dead
    for i in range(D):
        if ly.q[h, i].any() and not ly.B[h, i].any():
            _zero_q_unit(ly, h, i)

    # On bTGA, K channels with zero column across all live Q rows never enter scores
    if ly.mixer == "btga":
        live_q = [i for i in range(D) if ly.q[h, i].any()]
        for j in range(D):
            if ly.k[h, j].any():
                if not live_q or not ly.B[h, live_q, j].any():
                    ly.k[h, j] = 0.0


def listing_stats(lst: Listing) -> dict[str, int]:
    """Structural size of a listing: active K/Q/OV/MLP units, active B_h wires, heads, layers,
    residual slots, and nonzero parameters."""
    H, D, M = lst.heads, lst.head_dim, lst.mlp_dim
    n_k = n_q = n_ov = n_mlp = n_b = n_heads = n_layers = nnz = 0
    used = np.zeros(lst.d, dtype=bool)

    def _track(arr: np.ndarray | None) -> None:
        nonlocal nnz
        if arr is None:
            return
        nnz += int(np.count_nonzero(arr))
        used[:] |= (arr != 0).any(axis=tuple(range(arr.ndim - 1)))

    _track(lst.embed)
    if lst.pos_embed:
        _track(lst.pos)
    if lst.val_bias is not None:
        _track(lst.val_bias)
    _track(lst.reads)

    for ly in lst.layers:
        _track(ly.q)
        _track(ly.k)
        _track(ly.ov)
        if M > 0:
            _track(ly.mlp)
        if ly.mixer == "bgdn":
            _track(ly.a_read)
            _track(ly.b_read)
            nnz += int(np.count_nonzero(ly.q_conv))
            nnz += int(np.count_nonzero(ly.k_conv))
            nnz += int(np.count_nonzero(ly.v_conv))

        layer_has_live = False
        for h in range(H):
            if ly.ov[h].any() or (ly.mixer == "bgdn" and ly.v_conv[h].any()):
                n_heads += 1
                layer_has_live = True
            for c in range(D):
                if ly.k[h, c].any() or (ly.mixer == "bgdn" and ly.k_conv[h, c].any()):
                    n_k += 1
                row_eye = _is_eye_row(ly.B[h, c], c)
                if not row_eye:
                    nnz += int(np.count_nonzero(ly.B[h, c]))
                q_live = ly.q[h, c].any() or (not row_eye)
                if ly.mixer == "btga":
                    q_live = q_live or (float(ly.gamma[h, c]) != 1.0)
                else:
                    q_live = q_live or ly.q_conv[h, c].any()
                if q_live:
                    n_q += 1
                if ly.ov[h, c].any() or (ly.mixer == "bgdn" and ly.v_conv[h, c].any()):
                    n_ov += 1
            for i in range(D):
                if ly.q[h, i].any():
                    for j in range(D):
                        if ly.k[h, j].any() and ly.B[h, i, j] != 0.0:
                            n_b += 1
        for c in range(M):
            if ly.mlp[c].any():
                n_mlp += 1
                layer_has_live = True
        if layer_has_live:
            n_layers += 1

    return {
        "units": n_k + n_q + n_ov + n_mlp,
        "k": n_k,
        "q": n_q,
        "ov": n_ov,
        "mlp": n_mlp,
        "b_nnz": n_b,
        "heads": n_heads,
        "layers": n_layers,
        "slots": int(used.sum()),
        "nnz": nnz,
    }


def agreement(ref_logits: torch.Tensor, new_logits: torch.Tensor, *, scalar: bool = False) -> float:
    """Fidelity against reference logits: argmax agreement, or `1 - RMSE/sd` for scalar tasks."""
    if scalar:
        sd = float(ref_logits[..., 0].std().item())
        if sd <= 0:
            return 1.0
        rmse = float((new_logits[..., 0] - ref_logits[..., 0]).pow(2).mean().sqrt().item())
        return 1.0 - rmse / sd
    return float((new_logits.argmax(-1) == ref_logits.argmax(-1)).float().mean().item())


def kl_divergence(ref_logits: torch.Tensor, new_logits: torch.Tensor) -> tuple[float, float]:
    """Mean and worst-1% mean (`CVaR_99`) per-prediction `KL(p_ref || p_new)` in nats."""
    log_p = F.log_softmax(ref_logits, dim=-1)
    log_q = F.log_softmax(new_logits, dim=-1)
    p = log_p.exp()
    per_pred = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0).reshape(-1)
    mean_kl = float(per_pred.mean().item())
    k = max(1, math.ceil(0.01 * len(per_pred)))
    tail_kl = float(per_pred.topk(k).values.mean().item())
    return mean_kl, tail_kl


def canonicalize_gauge(lst: Listing, *, center_reads: bool = True) -> Listing:
    """Exact 0-loss gauge normalization:
    - bTGA: `||v||=1` (OV), positive dominant write sign, unit-norm active `B_h` rows absorbed
      into `gamma` (with positive dominant `B` entry), dead-by-zero cleanup.
    - bGDN: positive-scale balancing `||q_read||=1`, `||k_read||=1`, `||v_read||=1` folded into
      `q_conv`/`k_conv`/`v_conv` (never flipping signs across SiLU), dead-by-zero cleanup without
      disturbing `RMSNorm_D(out_raw)` on live heads.
    - MLP: `||up||=1`, positive dominant write sign.
    - Readout: mean-centered rows for classification (`out > 1`).
    """
    out = copy.deepcopy(lst)
    H, D, M = out.heads, out.head_dim, out.mlp_dim

    for ly in out.layers:
        for h in range(H):
            if not _head_alive(ly, h):
                _zero_head(ly, h)
                continue

            _cleanup_dead_kq(ly, h)

            if ly.mixer == "btga":
                for i in range(D):
                    if ly.q[h, i].any():
                        row = ly.B[h, i].astype(np.float64)
                        nb = float(np.linalg.norm(row))
                        if nb > 0.0:
                            sgn = 1.0 if row[int(np.argmax(np.abs(row)))] >= 0 else -1.0
                            b_new = ((row / nb) * sgn).astype(np.float32)
                            e_i = _eye_row(D, i)
                            if int(np.count_nonzero(b_new)) == 1 and np.allclose(b_new, e_i, atol=1e-6):
                                b_new = e_i
                            ly.B[h, i] = b_new
                            ly.gamma[h, i] = np.float32(float(ly.gamma[h, i]) * nb * sgn)
                for c in range(D):
                    _, v, w = ly.ov[h, c]
                    nv, nw = float(np.linalg.norm(v)), float(np.linalg.norm(w))
                    if nv == 0.0 or nw == 0.0:
                        ly.ov[h, c] = 0.0
                    else:
                        sgn = 1.0 if w[int(np.argmax(np.abs(w)))] >= 0 else -1.0
                        ly.ov[h, c, 1] = ((v.astype(np.float64) / nv) * sgn).astype(np.float32)
                        ly.ov[h, c, 2] = ((w.astype(np.float64) * nv) * sgn).astype(np.float32)
                if not _head_alive(ly, h):
                    _zero_head(ly, h)
            else:  # bgdn
                for i in range(D):
                    if ly.q[h, i].any():
                        nq = float(np.linalg.norm(ly.q[h, i]))
                        ly.q[h, i] = (ly.q[h, i].astype(np.float64) / nq).astype(np.float32)
                        ly.q_conv[h, i] = (ly.q_conv[h, i].astype(np.float64) * nq).astype(np.float32)
                for j in range(D):
                    if ly.k[h, j].any():
                        nk = float(np.linalg.norm(ly.k[h, j]))
                        ly.k[h, j] = (ly.k[h, j].astype(np.float64) / nk).astype(np.float32)
                        ly.k_conv[h, j] = (ly.k_conv[h, j].astype(np.float64) * nk).astype(np.float32)
                for c in range(D):
                    nv = float(np.linalg.norm(ly.ov[h, c, 1]))
                    if nv == 0.0 or not ly.v_conv[h, c].any():
                        _zero_ov_unit(ly, h, c)
                    else:
                        ly.ov[h, c, 1] = (ly.ov[h, c, 1].astype(np.float64) / nv).astype(np.float32)
                        ly.v_conv[h, c] = (ly.v_conv[h, c].astype(np.float64) * nv).astype(np.float32)
                        if not ly.ov[h, c, 2].any():
                            # Zero write: safe to zero gate; keep v/v_conv untouched so RMSNorm_D stays exact.
                            ly.ov[h, c, 0] = 0.0

        for c in range(M):
            g, u, w = ly.mlp[c]
            ng, nu, nw = float(np.linalg.norm(g)), float(np.linalg.norm(u)), float(np.linalg.norm(w))
            if ng == 0.0 or nu == 0.0 or nw == 0.0:
                ly.mlp[c] = 0.0
            else:
                sgn = 1.0 if w[int(np.argmax(np.abs(w)))] >= 0 else -1.0
                ly.mlp[c, 1] = ((u.astype(np.float64) / nu) * sgn).astype(np.float32)
                ly.mlp[c, 2] = ((w.astype(np.float64) * nu) * sgn).astype(np.float32)

    if center_reads and out.out > 1:
        r64 = out.reads.astype(np.float64)
        out.reads = (r64 - r64.mean(axis=0, keepdims=True)).astype(np.float32)
    return out


# --- Helpers: anchor slot, K/Q pruning, kurtosis privilege check, rank-1 merging -----------------

def _constant_anchor_slot(run: Run, d: int) -> int | None:
    """Slot with the largest mean embedding magnitude (`one_slot`), if nonzero."""
    emb = sum(run.writes[s] for s in ("token", "x", "bias", "pos") if s in run.writes).reshape(-1, d)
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


def _prune_k_head(
    lst: Listing, run: Run, l: int, h: int, keep_idx: list[int], *, compensate: bool = True,
) -> Listing:
    """Keep only `keep_idx` K channels in head `(l, h)`, optionally compensating bTGA `gamma` via
    the RMS energy ratio of kept vs. all K channels."""
    out = copy.deepcopy(lst)
    ly = out.layers[l]
    D = out.head_dim
    if not keep_idx:
        if ly.mixer == "btga":
            _zero_btga_qk(ly, h)
        else:
            for j in range(D):
                _zero_k_unit(ly, h, j)
            _cleanup_dead_kq(ly, h)
        return out
    if len(keep_idx) == D:
        return out

    comp = 1.0
    if compensate and ly.mixer == "btga":
        nr = _norm_resid(run, f"L{l} attn")
        Wk = torch.as_tensor(ly.k[h], dtype=torch.float64)
        ks = F.silu(nr @ Wk.T)
        mc = torch.zeros(D, dtype=torch.float64)
        mc[keep_idx] = 1.0
        comp = float(torch.sqrt(((ks * mc).pow(2).mean() + EPS) / (ks.pow(2).mean() + EPS)).item())

    keep_set = set(keep_idx)
    for j in range(D):
        if j not in keep_set:
            _zero_k_unit(ly, h, j)
    _cleanup_dead_kq(ly, h)
    if ly.mixer == "btga" and comp != 1.0:
        for i in range(D):
            if ly.q[h, i].any():
                ly.gamma[h, i] = np.float32(float(ly.gamma[h, i]) * comp)
    return out


def _prune_q_head(
    lst: Listing, run: Run, l: int, h: int, keep_idx: list[int], *, compensate: bool = True,
) -> Listing:
    """Keep only `keep_idx` Q channels in head `(l, h)`, optionally compensating bTGA `gamma` via
    the RMS energy ratio of kept vs. all Q channels."""
    out = copy.deepcopy(lst)
    ly = out.layers[l]
    D = out.head_dim
    if not keep_idx:
        if ly.mixer == "btga":
            _zero_btga_qk(ly, h)
        else:
            for i in range(D):
                _zero_q_unit(ly, h, i)
            _cleanup_dead_kq(ly, h)
        return out
    if len(keep_idx) == D:
        return out

    comp = 1.0
    if compensate and ly.mixer == "btga":
        nr = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (out.readout == "last" and l == out.n_layers - 1) else slice(None)
        Wq = torch.as_tensor(ly.q[h], dtype=torch.float64)
        qs = F.silu(nr[:, at] @ Wq.T)
        mc = torch.zeros(D, dtype=torch.float64)
        mc[keep_idx] = 1.0
        comp = float(torch.sqrt(((qs * mc).pow(2).mean() + EPS) / (qs.pow(2).mean() + EPS)).item())

    keep_set = set(keep_idx)
    for i in range(D):
        if i not in keep_set:
            _zero_q_unit(ly, h, i)
    _cleanup_dead_kq(ly, h)
    if ly.mixer == "btga" and comp != 1.0:
        for i in keep_idx:
            if ly.q[h, i].any():
                ly.gamma[h, i] = np.float32(float(ly.gamma[h, i]) * comp)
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
    """Exact Frobenius relative error `||a_new w_new^T - (a1 w1^T + a2 w2^T)||_F / ||a1 w1^T + a2 w2^T||_F`
    in `O(N + d)` without materializing `[N, d]` matrices."""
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
    uniform bTGA heads, and dead heads."""
    out = copy.deepcopy(lst)
    L, H, M = out.n_layers, out.heads, out.mlp_dim

    if out.pos_embed and out.pos.any():
        c = copy.deepcopy(out)
        c.pos[:] = 0.0
        if ok_fn(c):
            out = c

    sublayers: list[tuple[float, int, str]] = []
    for l, ly in enumerate(out.layers):
        if _mixer_alive(ly):
            sublayers.append((float(scores["ov"][l].sum()), l, "attn"))
        if M > 0 and ly.mlp.any():
            sublayers.append((float(scores["mlp"][l].sum()), l, "mlp"))
    sublayers.sort(key=lambda t: (t[0], -t[1]))

    def _zero_sub(c: Listing, l: int, kind: str) -> None:
        if kind == "mlp":
            c.layers[l].mlp[:] = 0.0
        else:
            _zero_mixer(c.layers[l])

    for _, l, kind in sublayers:
        ly = out.layers[l]
        if (kind == "mlp" and not ly.mlp.any()) or (kind == "attn" and not _mixer_alive(ly)):
            continue
        c = copy.deepcopy(out)
        _zero_sub(c, l, kind)
        if ok_fn(c):
            out = c

    # Multi-layer cancelling-pair check on surviving adjacent sublayers (O(L) forwards)
    surv = []
    for l, ly in enumerate(out.layers):
        if _mixer_alive(ly):
            surv.append((l, "attn", float(scores["ov"][l].sum())))
        if M > 0 and ly.mlp.any():
            surv.append((l, "mlp", float(scores["mlp"][l].sum())))
    if len(surv) >= 2:
        med_s = float(np.median([s[2] for s in surv]))
        for i in range(len(surv) - 1):
            l1, k1, s1 = surv[i]
            l2, k2, s2 = surv[i + 1]
            if s1 > med_s and s2 > med_s:
                continue
            ly1, ly2 = out.layers[l1], out.layers[l2]
            if ((k1 == "mlp" and not ly1.mlp.any()) or (k1 == "attn" and not _mixer_alive(ly1)) or
                    (k2 == "mlp" and not ly2.mlp.any()) or (k2 == "attn" and not _mixer_alive(ly2))):
                continue
            c = copy.deepcopy(out)
            _zero_sub(c, l1, k1)
            _zero_sub(c, l2, k2)
            if ok_fn(c):
                out = c

    # Try uniform heads on bTGA layers (all Q/K dropped, B = I, gamma = 1)
    qk_heads = [
        (float(scores["q"][l, h].sum() + scores["k"][l, h].sum()), l, h)
        for l, ly in enumerate(out.layers) if ly.mixer == "btga"
        for h in range(H)
        if _head_alive(ly, h) and (ly.q[h].any() or ly.k[h].any())
    ]
    qk_heads.sort(key=lambda t: (t[0], -t[1]))
    for _, l, h in qk_heads:
        c = copy.deepcopy(out)
        _zero_btga_qk(c.layers[l], h)
        if ok_fn(c):
            out = c

    # Drop dead heads (both bTGA and bGDN)
    live_heads = [
        (float(scores["ov"][l, h].sum()), l, h)
        for l, ly in enumerate(out.layers) for h in range(H)
        if _head_alive(ly, h)
    ]
    live_heads.sort(key=lambda t: (t[0], -t[1]))
    for _, l, h in live_heads:
        if not _head_alive(out.layers[l], h):
            continue
        c = copy.deepcopy(out)
        _zero_head(c.layers[l], h)
        if ok_fn(c):
            out = c

    return out


def _stage_unit_drop(lst: Listing, x: torch.Tensor, scores: dict[str, np.ndarray], ok_fn) -> Listing:
    """Stage 2b: Per-sublayer RelP bisection (top-down: MLP, K, Q, individual `B_h` wires, OV)."""
    out = copy.deepcopy(lst)
    L, H, D, M = out.n_layers, out.heads, out.head_dim, out.mlp_dim

    for l in range(L - 1, -1, -1):
        ly = out.layers[l]

        # 1. MLP units
        if M > 0 and ly.mlp.any():
            alive = [u for u in range(M) if ly.mlp[u].any()]
            order = sorted(alive, key=lambda u: scores["mlp"][l, u], reverse=True)
            lo, hi, best_k = 0, len(order), len(order)
            while lo <= hi:
                mid = (lo + hi) // 2
                c = copy.deepcopy(out)
                for u in order[mid:]:
                    c.layers[l].mlp[u] = 0.0
                if ok_fn(c):
                    best_k = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            for u in order[best_k:]:
                out.layers[l].mlp[u] = 0.0

        # 2. Per-head K, Q, and bilinear B_h entries
        run_cur = interpret(out, x)
        for h in range(H):
            ly = out.layers[l]
            if not _head_alive(ly, h):
                continue

            # 2a. K units
            alive_k = [u for u in range(D) if ly.k[h, u].any()]
            if alive_k:
                order_k = sorted(alive_k, key=lambda u: scores["k"][l, h, u], reverse=True)
                lo, hi, best_cand = (0 if ly.mixer == "btga" else 1), len(order_k), out
                while lo <= hi:
                    mid = (lo + hi) // 2
                    accepted = None
                    comps = (True, False) if ly.mixer == "btga" else (False,)
                    for comp in comps:
                        cand = _prune_k_head(out, run_cur, l, h, order_k[:mid], compensate=comp)
                        if ok_fn(cand):
                            accepted = cand
                            break
                    if accepted is not None:
                        best_cand = accepted
                        hi = mid - 1
                    else:
                        lo = mid + 1
                if best_cand is not out:
                    out = best_cand
                    run_cur = interpret(out, x)

            # 2b. Q units
            ly = out.layers[l]
            alive_q = [u for u in range(D) if ly.q[h, u].any()]
            if alive_q:
                order_q = sorted(alive_q, key=lambda u: scores["q"][l, h, u], reverse=True)
                lo, hi, best_cand = (0 if ly.mixer == "btga" else 1), len(order_q), out
                while lo <= hi:
                    mid = (lo + hi) // 2
                    accepted = None
                    comps = (True, False) if ly.mixer == "btga" else (False,)
                    for comp in comps:
                        cand = _prune_q_head(out, run_cur, l, h, order_q[:mid], compensate=comp)
                        if ok_fn(cand):
                            accepted = cand
                            break
                    if accepted is not None:
                        best_cand = accepted
                        hi = mid - 1
                    else:
                        lo = mid + 1
                if best_cand is not out:
                    out = best_cand
                    run_cur = interpret(out, x)

            # 2c. Individual B_h[i, j] wires
            ly = out.layers[l]
            live_wires = [
                (i, j)
                for i in range(D) if ly.q[h, i].any()
                for j in range(D) if ly.k[h, j].any() and ly.B[h, i, j] != 0.0
            ]
            if len(live_wires) > 1:
                order_b = sorted(live_wires, key=lambda ij: scores["B"][l, h, ij[0], ij[1]], reverse=True)
                lo, hi, best_cand = (0 if ly.mixer == "btga" else 1), len(order_b), out
                while lo <= hi:
                    mid = (lo + hi) // 2
                    c = copy.deepcopy(out)
                    c_ly = c.layers[l]
                    for i, j in order_b[mid:]:
                        c_ly.B[h, i, j] = 0.0
                    _cleanup_dead_kq(c_ly, h)
                    if ok_fn(c):
                        best_cand = c
                        hi = mid - 1
                    else:
                        lo = mid + 1
                if best_cand is not out:
                    out = best_cand
                    run_cur = interpret(out, x)

        # 3. OV units across layer l
        ly = out.layers[l]
        if ly.ov.any():
            alive_ov = [
                (h, u) for h in range(H) for u in range(D)
                if ly.ov[h, u].any() or (ly.mixer == "bgdn" and ly.v_conv[h, u].any())
            ]
            order_ov = sorted(alive_ov, key=lambda hu: scores["ov"][l, hu[0], hu[1]], reverse=True)
            lo, hi, best_k = 0, len(order_ov), len(order_ov)
            while lo <= hi:
                mid = (lo + hi) // 2
                c = copy.deepcopy(out)
                c_ly = c.layers[l]
                for h, u in order_ov[mid:]:
                    _zero_ov_unit(c_ly, h, u)
                for h in range(H):
                    if not _head_alive(c_ly, h):
                        _zero_head(c_ly, h)
                if ok_fn(c):
                    best_k = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            for h, u in order_ov[best_k:]:
                _zero_ov_unit(out.layers[l], h, u)
            for h in range(H):
                if not _head_alive(out.layers[l], h):
                    _zero_head(out.layers[l], h)

    return out


# --- Stage 3a: snap units (single owner of constant-open / constant-Q / always-closed criteria) --

def _stage_snap_units(lst: Listing, x: torch.Tensor, ok_fn) -> Listing:
    """Stage 3a:
    1. Always-closed OV (`sigmoid(g) < 0.02`) & MLP (`g < -6.0`) units -> 0.
    2. Always-closed K/Q (`pre < -6.0`) and (for bTGA) key-constant K channels -> 0.
    3. Constant-open OV gates -> 1-term `one_slot`.
    4. Constant-gate MLP units -> 1-term `one_slot`.
    5. Constant-Q bTGA queries -> 1-term `one_slot`.
    6. bGDN constant `alpha` (fold mean into `dt_bias`, zero `a_read`), constant `beta`
       (zero `b_read` if `~1`, else 1-term `one_slot`), and near-lag-0 depthwise conv snapping.
    """
    out = copy.deepcopy(lst)
    run = interpret(out, x)
    L, H, D, M, d = out.n_layers, out.heads, out.head_dim, out.mlp_dim, out.d
    one_slot = _constant_anchor_slot(run, d)

    # 1. Always-closed OV & MLP units -> 0
    c = copy.deepcopy(out)
    n_closed = 0
    for l, ly in enumerate(c.layers):
        nr_a = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        for h in range(H):
            for u in range(D):
                if not ly.ov[h, u].any():
                    continue
                gp = nr_a[:, at] @ torch.as_tensor(ly.ov[h, u, 0], dtype=torch.float64)
                if float(torch.sigmoid(gp).max().item()) < 0.02:
                    _zero_ov_unit(ly, h, u)
                    n_closed += 1
            if not _head_alive(ly, h):
                _zero_head(ly, h)
        if M > 0 and ly.mlp.any():
            nr_m = _norm_resid(run, f"L{l} mlp")
            for u in range(M):
                if not ly.mlp[u].any():
                    continue
                gp = nr_m @ torch.as_tensor(ly.mlp[u, 0], dtype=torch.float64)
                if float(gp.max().item()) < -6.0:
                    ly.mlp[u] = 0.0
                    n_closed += 1
    if n_closed > 0 and ok_fn(c):
        out = c
        run = interpret(out, x)

    # 2. Always-closed K/Q units (both mixers) and key-constant K channels (bTGA only)
    for l in range(L):
        ly = out.layers[l]
        nr_a = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        for h in range(H):
            if not _head_alive(ly, h):
                continue
            alive_k = [u for u in range(D) if ly.k[h, u].any()]
            if alive_k:
                drop_k: set[int] = set()
                if ly.mixer == "btga":
                    for u in alive_k:
                        k_pre = nr_a @ torch.as_tensor(ly.k[h, u], dtype=torch.float64)
                        if float(k_pre.max().item()) < -6.0:
                            drop_k.add(u)
                            continue
                        ks = F.silu(k_pre)
                        k_rms = float(ks.pow(2).mean().sqrt().item())
                        k_seq_std = float(ks.std(dim=1).pow(2).mean().sqrt().item()) if ks.shape[1] > 1 else 0.0
                        if k_rms > 1e-8 and k_seq_std < 0.02 * k_rms:
                            drop_k.add(u)
                else:
                    k_lin = nr_a @ torch.as_tensor(ly.k[h], dtype=torch.float64).T
                    k_pre_all = _causal_depthwise_conv(k_lin, torch.as_tensor(ly.k_conv[h], dtype=torch.float64))
                    for u in alive_k:
                        if float(k_pre_all[..., u].max().item()) < -6.0:
                            drop_k.add(u)
                if drop_k:
                    keep_k = [u for u in alive_k if u not in drop_k]
                    comps = (True, False) if ly.mixer == "btga" else (False,)
                    for comp in comps:
                        cand = _prune_k_head(out, run, l, h, keep_k, compensate=comp)
                        if ok_fn(cand):
                            out = cand
                            run = interpret(out, x)
                            ly = out.layers[l]
                            break

            alive_q = [u for u in range(D) if ly.q[h, u].any()]
            if alive_q:
                drop_q: set[int] = set()
                if ly.mixer == "btga":
                    for u in alive_q:
                        q_pre = nr_a[:, at] @ torch.as_tensor(ly.q[h, u], dtype=torch.float64)
                        if float(q_pre.max().item()) < -6.0:
                            drop_q.add(u)
                else:
                    q_lin = nr_a @ torch.as_tensor(ly.q[h], dtype=torch.float64).T
                    q_pre_all = _causal_depthwise_conv(q_lin, torch.as_tensor(ly.q_conv[h], dtype=torch.float64))[:, at]
                    for u in alive_q:
                        if float(q_pre_all[..., u].max().item()) < -6.0:
                            drop_q.add(u)
                if drop_q:
                    keep_q = [u for u in alive_q if u not in drop_q]
                    comps = (True, False) if ly.mixer == "btga" else (False,)
                    for comp in comps:
                        cand = _prune_q_head(out, run, l, h, keep_q, compensate=comp)
                        if ok_fn(cand):
                            out = cand
                            run = interpret(out, x)
                            ly = out.layers[l]
                            break

    # 3. Constant-open OV gates -> 1-term one_slot
    if one_slot is not None:
        ov_snaps: dict[tuple[int, int], list[tuple[int, float]]] = {}
        for l, ly in enumerate(out.layers):
            nr_a = _norm_resid(run, f"L{l} attn")
            at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
            nr_one = float(nr_a[:, at, one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            for h in range(H):
                for u in range(D):
                    if not ly.ov[h, u, 2].any() or _is_snapped_open_gate(ly.ov[h, u, 0], one_slot, nr_one):
                        continue
                    gp = nr_a[:, at] @ torch.as_tensor(ly.ov[h, u, 0], dtype=torch.float64)
                    g = torch.sigmoid(gp)
                    if float(g.mean().item()) > 0.90 and float(g.std().item()) < 0.03:
                        ov_snaps.setdefault((l, h), []).append((u, float(gp.mean().item()) / nr_one))
        if ov_snaps:
            c = copy.deepcopy(out)
            for (l, h), items in ov_snaps.items():
                for u, val in items:
                    c.layers[l].ov[h, u, 0] = 0.0
                    c.layers[l].ov[h, u, 0, one_slot] = np.float32(val)
            if ok_fn(c):
                out = c
            else:
                for (l, h), items in ov_snaps.items():
                    c = copy.deepcopy(out)
                    for u, val in items:
                        c.layers[l].ov[h, u, 0] = 0.0
                        c.layers[l].ov[h, u, 0, one_slot] = np.float32(val)
                    if ok_fn(c):
                        out = c

        # 4. Constant-gate MLP units -> 1-term one_slot
        mlp_snaps: dict[int, list[tuple[int, float]]] = {}
        for l, ly in enumerate(out.layers):
            if M == 0 or not ly.mlp.any():
                continue
            nr_m = _norm_resid(run, f"L{l} mlp")
            nr_one = float(nr_m[..., one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            for u in range(M):
                if not ly.mlp[u].any() or _is_snapped_open_gate(ly.mlp[u, 0], one_slot, nr_one):
                    continue
                gp = nr_m @ torch.as_tensor(ly.mlp[u, 0], dtype=torch.float64)
                mu, sd = float(gp.mean().item()), float(gp.std().item())
                if mu > 1.5 and sd < 0.03 * mu:
                    mlp_snaps.setdefault(l, []).append((u, mu / nr_one))
        if mlp_snaps:
            c = copy.deepcopy(out)
            for l, items in mlp_snaps.items():
                for u, val in items:
                    c.layers[l].mlp[u, 0] = 0.0
                    c.layers[l].mlp[u, 0, one_slot] = np.float32(val)
            if ok_fn(c):
                out = c
            else:
                for l, items in mlp_snaps.items():
                    c = copy.deepcopy(out)
                    for u, val in items:
                        c.layers[l].mlp[u, 0] = 0.0
                        c.layers[l].mlp[u, 0, one_slot] = np.float32(val)
                    if ok_fn(c):
                        out = c

        # 5. Constant-Q channels on bTGA layers (`key`-only score factors) -> 1-term one_slot
        c = copy.deepcopy(out)
        n_qsnap = 0
        for l, ly in enumerate(c.layers):
            if ly.mixer != "btga":
                continue
            nr_a = _norm_resid(run, f"L{l} attn")
            at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
            nr_one = float(nr_a[:, at, one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            for h in range(H):
                for u in range(D):
                    if not ly.q[h, u].any() or _is_snapped_open_gate(ly.q[h, u], one_slot, nr_one):
                        continue
                    qp = nr_a[:, at] @ torch.as_tensor(ly.q[h, u], dtype=torch.float64)
                    mu, sd = float(qp.mean().item()), float(qp.std().item())
                    if mu > 0.5 and sd < 0.03 * mu:
                        ly.q[h, u] = 0.0
                        ly.q[h, u, one_slot] = np.float32(mu / nr_one)
                        n_qsnap += 1
        if n_qsnap > 0 and ok_fn(c):
            out = c

    # 6. bGDN control & depthwise conv snapping
    run = interpret(out, x)
    for l, ly in enumerate(out.layers):
        if ly.mixer != "bgdn":
            continue
        nr_a = _norm_resid(run, f"L{l} attn")
        nr_one = float(nr_a[..., one_slot].mean().item()) if one_slot is not None else 0.0
        alpha_l = run.layers[l]["alpha"]
        beta_l = run.layers[l]["beta"]

        for h in range(H):
            if not _head_alive(ly, h):
                continue
            # 6a. Constant alpha -> fold mean(raw_a) into dt_bias and zero a_read
            if ly.a_read[h].any() and float(alpha_l[:, :, h].std().item()) < 0.01:
                raw_a_mu = float((nr_a @ torch.as_tensor(ly.a_read[h], dtype=torch.float64)).mean().item())
                c = copy.deepcopy(out)
                c.layers[l].a_read[h] = 0.0
                c.layers[l].dt_bias[h] = np.float32(float(c.layers[l].dt_bias[h]) + raw_a_mu)
                if ok_fn(c):
                    out = c
                    ly = out.layers[l]

            # 6b. Constant beta -> 0 (exact beta = 1) or 1-term one_slot
            if ly.b_read[h].any() and float(beta_l[:, :, h].std().item()) < 0.01:
                b_mu = float(beta_l[:, :, h].mean().item())
                snapped_b = False
                if abs(b_mu - 1.0) < 0.05:
                    c = copy.deepcopy(out)
                    c.layers[l].b_read[h] = 0.0
                    if ok_fn(c):
                        out = c
                        ly = out.layers[l]
                        snapped_b = True
                if not snapped_b and one_slot is not None and abs(nr_one) >= 0.05:
                    if int(np.count_nonzero(ly.b_read[h])) > 1:
                        raw_b_mu = float((nr_a @ torch.as_tensor(ly.b_read[h], dtype=torch.float64)).mean().item())
                        c = copy.deepcopy(out)
                        c.layers[l].b_read[h] = 0.0
                        c.layers[l].b_read[h, one_slot] = np.float32(raw_b_mu / nr_one)
                        if ok_fn(c):
                            out = c
                            ly = out.layers[l]

        # 6c. Near-lag-0 depthwise conv snapping
        if out.conv_size > 1:
            c = copy.deepcopy(out)
            c_ly = c.layers[l]
            n_csnap = 0
            for conv_arr in (c_ly.q_conv, c_ly.k_conv, c_ly.v_conv):
                for h in range(H):
                    for u in range(D):
                        w = conv_arr[h, u]
                        if w[:-1].any() and abs(float(w[-1])) > 0.0:
                            if float(np.linalg.norm(w[:-1])) < 0.1 * abs(float(w[-1])):
                                conv_arr[h, u, :-1] = 0.0
                                n_csnap += 1
            if n_csnap > 0 and ok_fn(c):
                out = c

    return canonicalize_gauge(out, center_reads=False)


# --- Stage 3b: kurtosis-guarded SVD realignment of constant-open OV & MLP subsets ----------------

def _stage_realign_subsets(lst: Listing, x: torch.Tensor, ok_fn, *, allow_same_rank: bool = True) -> Listing:
    """Stage 3b: SVD-realign structurally constant-open (`one_slot`-snapped) bTGA OV subsets
    inside any head and constant-open MLP subsets inside any layer whenever kurtosis vs. Haar
    rotations confirms the subset's basis is unprivileged. Gated units (and bGDN OV units, whose
    value conv/SiLU and RMSNorm make their basis privileged) stay untouched."""
    out = copy.deepcopy(lst)
    run = interpret(out, x)
    L, H, D, M, d = out.n_layers, out.heads, out.head_dim, out.mlp_dim, out.d
    one_slot = _constant_anchor_slot(run, d)
    if one_slot is None:
        return out

    # 1. Constant-open OV subsets within each bTGA head
    for l, ly in enumerate(out.layers):
        if ly.mixer != "btga":
            continue
        nr_a = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        nr_one = float(nr_a[:, at, one_slot].mean().item())
        if abs(nr_one) < 0.05:
            continue
        A_l = run.layers[l]["A"]
        for h in range(H):
            open_ov = [
                u for u in range(D)
                if ly.ov[h, u].any() and _is_snapped_open_gate(ly.ov[h, u, 0], one_slot, nr_one)
            ]
            if len(open_ov) <= 1:
                continue
            Wg = torch.as_tensor(ly.ov[h, open_ov, 0], dtype=torch.float64)
            Wv = torch.as_tensor(ly.ov[h, open_ov, 1], dtype=torch.float64)
            g_mean = torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(open_ov)).mean(0).numpy()
            o_open = torch.einsum("bij,bjk->bik", A_l[:, h], nr_a @ Wv.T).reshape(-1, len(open_ov))
            if not _basis_is_unprivileged(o_open):
                continue
            M_ov = (ly.ov[h, open_ov, 2].astype(np.float64) * g_mean[:, None]).T @ ly.ov[h, open_ov, 1].astype(np.float64)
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
                c_ly = c.layers[l]
                for u in open_ov:
                    c_ly.ov[h, u] = 0.0
                for r_i in range(mid):
                    dst = open_ov[r_i]
                    c_ly.ov[h, dst, 0] = gv
                    c_ly.ov[h, dst, 1] = Vt[r_i].astype(np.float32)
                    c_ly.ov[h, dst, 2] = (U[:, r_i] * (S[r_i] / g_eff)).astype(np.float32)
                if ok_fn(c):
                    best_r = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            if best_r is not None:
                for u in open_ov:
                    out.layers[l].ov[h, u] = 0.0
                for r_i in range(best_r):
                    dst = open_ov[r_i]
                    out.layers[l].ov[h, dst, 0] = gv
                    out.layers[l].ov[h, dst, 1] = Vt[r_i].astype(np.float32)
                    out.layers[l].ov[h, dst, 2] = (U[:, r_i] * (S[r_i] / g_eff)).astype(np.float32)
                ly = out.layers[l]

    # 2. Constant-open MLP subsets within every layer
    if M > 1:
        for l, ly in enumerate(out.layers):
            if not ly.mlp.any():
                continue
            nr_m = _norm_resid(run, f"L{l} mlp")
            nr_one = float(nr_m[..., one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            open_mlp = [
                u for u in range(M)
                if ly.mlp[u].any() and _is_snapped_open_gate(ly.mlp[u, 0], one_slot, nr_one)
            ]
            if len(open_mlp) <= 1:
                continue
            Wg = torch.as_tensor(ly.mlp[open_mlp, 0], dtype=torch.float64)
            Wu = torch.as_tensor(ly.mlp[open_mlp, 1], dtype=torch.float64)
            a_mean = F.silu(nr_m @ Wg.T).reshape(-1, len(open_mlp)).mean(0).numpy()
            u_open = (nr_m @ Wu.T).reshape(-1, len(open_mlp))
            if not _basis_is_unprivileged(u_open):
                continue
            M_mlp = (ly.mlp[open_mlp, 2].astype(np.float64) * a_mean[:, None]).T @ ly.mlp[open_mlp, 1].astype(np.float64)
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
                c_ly = c.layers[l]
                for u in open_mlp:
                    c_ly.mlp[u] = 0.0
                for r_i in range(mid):
                    dst = open_mlp[r_i]
                    c_ly.mlp[dst, 0] = gv
                    c_ly.mlp[dst, 1] = Vt[r_i].astype(np.float32)
                    c_ly.mlp[dst, 2] = (U[:, r_i] * (S[r_i] / a_eff)).astype(np.float32)
                if ok_fn(c):
                    best_r = mid
                    hi = mid - 1
                else:
                    lo = mid + 1
            if best_r is not None:
                for u in open_mlp:
                    out.layers[l].mlp[u] = 0.0
                for r_i in range(best_r):
                    dst = open_mlp[r_i]
                    out.layers[l].mlp[dst, 0] = gv
                    out.layers[l].mlp[dst, 1] = Vt[r_i].astype(np.float32)
                    out.layers[l].mlp[dst, 2] = (U[:, r_i] * (S[r_i] / a_eff)).astype(np.float32)

    return canonicalize_gauge(out, center_reads=False)


# --- Stage 3c: generalized twin-head merging on bTGA layers --------------------------------------

def _stage_merge_heads(lst: Listing, x: torch.Tensor, ok_fn, *, tv_tol: float = 0.06) -> Listing:
    """Stage 3c: Generalized merging of TV-matched bTGA twin heads `h1 = A U B`, `h2 = A U C`:
    1. Cross-head activation-space folding of overlapping units `A`.
    2. Behavioral-equivalence collapse of unmatched remainders `Y_C ~= alpha * Y_B`.
    3. SVD merging of snapped constant-open unprivileged sub-bundles `B_open + C_open`.
    4. Migration of remaining `C` units into free slots of `h1`, dropping `h2` when empty.
    """
    out = copy.deepcopy(lst)
    run = interpret(out, x)
    L, H, D, d = out.n_layers, out.heads, out.head_dim, out.d
    one_slot = _constant_anchor_slot(run, d)

    def _head_ov_acts(cur: Listing, cur_run: Run, l: int, h: int, units: list[int]):
        ly_c = cur.layers[l]
        nr_a = _norm_resid(cur_run, f"L{l} attn")
        at = slice(-1, None) if (cur.readout == "last" and l == L - 1) else slice(None)
        A_h = cur_run.layers[l]["A"][:, h]
        Wg = torch.as_tensor(ly_c.ov[h, units, 0], dtype=torch.float64)
        Wv = torch.as_tensor(ly_c.ov[h, units, 1], dtype=torch.float64)
        g_acts = torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(units)).numpy()
        o_acts = torch.einsum("bij,bjk->bik", A_h, nr_a @ Wv.T).reshape(-1, len(units)).numpy()
        vs = ly_c.ov[h, units, 1].astype(np.float64)
        ws = ly_c.ov[h, units, 2].astype(np.float64)
        return g_acts, o_acts, vs, ws

    for l in range(L):
        if out.layers[l].mixer != "btga":
            continue
        A_l = run.layers[l]["A"]
        nr_a = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        nr_one = float(nr_a[:, at, one_slot].mean().item()) if one_slot is not None else 0.0

        alive = [h for h in range(H) if _head_alive(out.layers[l], h)]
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
            ly = out.layers[l]
            a1 = [u for u in range(D) if ly.ov[h1, u].any()]
            a2 = [u for u in range(D) if ly.ov[h2, u].any()]
            if not a1 or not a2:
                continue

            # 1. Cross-head overlap folding (A)
            g1, o1, v1, w1 = _head_ov_acts(out, run, l, h1, a1)
            g2, o2, v2, w2 = _head_ov_acts(out, run, l, h2, a2)
            ov_pairs = []
            for i, u1 in enumerate(a1):
                for j, u2 in enumerate(a2):
                    res = _best_bilinear_merge_vectors(
                        g1[:, i], o1[:, i], v1[i], w1[i],
                        g2[:, j], o2[:, j], v2[j], w2[j],
                    )
                    if res is not None and res[0] < 0.35:
                        ov_pairs.append((res[0], u1, u2, res[2], res[3]))
            ov_pairs.sort(key=lambda t: t[0])
            matched1: set[int] = set()
            matched2: set[int] = set()
            for _, u1, u2, v_new, w_new in ov_pairs:
                if u1 in matched1 or u2 in matched2:
                    continue
                c = copy.deepcopy(out)
                c_ly = c.layers[l]
                c_ly.ov[h1, u1, 1] = v_new.astype(np.float32)
                c_ly.ov[h1, u1, 2] = w_new.astype(np.float32)
                c_ly.ov[h2, u2] = 0.0
                if not _head_alive(c_ly, h2):
                    _zero_head(c_ly, h2)
                if ok_fn(c):
                    out = c
                    matched1.add(u1)
                    matched2.add(u2)

            if not _head_alive(out.layers[l], h2):
                dead_h.add(h2)
                run = interpret(out, x)
                continue

            # 2. Behavioral equivalence of unmatched remainders B (in h1) vs C (in h2)
            ly = out.layers[l]
            B_u = [u for u in range(D) if ly.ov[h1, u].any() and u not in matched1]
            C_u = [u for u in range(D) if ly.ov[h2, u].any()]
            if B_u and C_u:
                gb, ob, _, wb = _head_ov_acts(out, run, l, h1, B_u)
                gc, oc, _, wc = _head_ov_acts(out, run, l, h2, C_u)
                YB = (gb * ob) @ wb
                YC = (gc * oc) @ wc
                yb_sq = float(np.sum(YB * YB))
                yc_sq = float(np.sum(YC * YC))
                if yb_sq > 1e-20 and yc_sq > 1e-20:
                    alpha = float(np.sum(YC * YB) / yb_sq)
                    rel_err = math.sqrt(max(0.0, yc_sq - alpha * alpha * yb_sq) / yc_sq)
                    if rel_err < 0.30 and abs(alpha) > 1e-3:
                        if len(B_u) <= len(C_u):
                            c = copy.deepcopy(out)
                            c_ly = c.layers[l]
                            for u in B_u:
                                c_ly.ov[h1, u, 2] = (c_ly.ov[h1, u, 2].astype(np.float64) * (1.0 + alpha)).astype(np.float32)
                            for u in C_u:
                                c_ly.ov[h2, u] = 0.0
                            if not _head_alive(c_ly, h2):
                                _zero_head(c_ly, h2)
                            if ok_fn(c):
                                out = c
                                if not _head_alive(out.layers[l], h2):
                                    dead_h.add(h2)
                                    run = interpret(out, x)
                                    continue
                        else:
                            free_plus_b = [u for u in range(D) if not ly.ov[h1, u].any()] + B_u
                            if len(C_u) <= len(free_plus_b):
                                c = copy.deepcopy(out)
                                c_ly = c.layers[l]
                                for u in B_u:
                                    c_ly.ov[h1, u] = 0.0
                                for dst, src in zip(free_plus_b, C_u):
                                    c_ly.ov[h1, dst] = c_ly.ov[h2, src]
                                    c_ly.ov[h1, dst, 2] = (
                                        c_ly.ov[h1, dst, 2].astype(np.float64) * (1.0 + 1.0 / alpha)
                                    ).astype(np.float32)
                                    c_ly.ov[h2, src] = 0.0
                                if not _head_alive(c_ly, h2):
                                    _zero_head(c_ly, h2)
                                if ok_fn(c):
                                    out = c
                                    if not _head_alive(out.layers[l], h2):
                                        dead_h.add(h2)
                                        run = interpret(out, x)
                                        continue

            # 3. SVD-merge structurally constant-open unprivileged sub-bundles B_open + C_open
            ly = out.layers[l]
            if one_slot is not None and abs(nr_one) >= 0.05:
                b_open = [u for u in range(D) if ly.ov[h1, u].any() and _is_snapped_open_gate(ly.ov[h1, u, 0], one_slot, nr_one)]
                c_open = [u for u in range(D) if ly.ov[h2, u].any() and _is_snapped_open_gate(ly.ov[h2, u, 0], one_slot, nr_one)]
                if c_open and len(b_open) + len(c_open) >= 2:
                    gbo, obo, vbo, wbo = (
                        _head_ov_acts(out, run, l, h1, b_open)
                        if b_open
                        else (np.zeros((1, 0)), np.zeros((1, 0)), np.zeros((0, d)), np.zeros((0, d)))
                    )
                    gco, oco, vco, wco = _head_ov_acts(out, run, l, h2, c_open)
                    o_comb = torch.as_tensor(np.concatenate([obo, oco], axis=1) if b_open else oco, dtype=torch.float64)
                    if _basis_is_unprivileged(o_comb):
                        M_comb = (wco * gco.mean(0)[:, None]).T @ vco
                        if b_open:
                            M_comb = M_comb + (wbo * gbo.mean(0)[:, None]).T @ vbo
                        U, S, Vt = np.linalg.svd(M_comb, full_matrices=False)
                        free1 = [u for u in range(D) if not ly.ov[h1, u].any()]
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
                                c_ly = c.layers[l]
                                for u in b_open:
                                    c_ly.ov[h1, u] = 0.0
                                for u in c_open:
                                    c_ly.ov[h2, u] = 0.0
                                for r_i in range(mid):
                                    dst = avail[r_i]
                                    c_ly.ov[h1, dst, 0] = gv
                                    c_ly.ov[h1, dst, 1] = Vt[r_i].astype(np.float32)
                                    c_ly.ov[h1, dst, 2] = (U[:, r_i] * (S[r_i] / g_eff)).astype(np.float32)
                                if not _head_alive(c_ly, h2):
                                    _zero_head(c_ly, h2)
                                if ok_fn(c):
                                    best_r = mid
                                    hi = mid - 1
                                else:
                                    lo = mid + 1
                            if best_r is not None:
                                out_ly = out.layers[l]
                                for u in b_open:
                                    out_ly.ov[h1, u] = 0.0
                                for u in c_open:
                                    out_ly.ov[h2, u] = 0.0
                                for r_i in range(best_r):
                                    dst = avail[r_i]
                                    out_ly.ov[h1, dst, 0] = gv
                                    out_ly.ov[h1, dst, 1] = Vt[r_i].astype(np.float32)
                                    out_ly.ov[h1, dst, 2] = (U[:, r_i] * (S[r_i] / g_eff)).astype(np.float32)
                                if not _head_alive(out_ly, h2):
                                    _zero_head(out_ly, h2)
                                    dead_h.add(h2)
                                    run = interpret(out, x)
                                    continue

            # 4. Migrate any remaining units in h2 into free slots of h1
            ly = out.layers[l]
            free1 = [u for u in range(D) if not ly.ov[h1, u].any()]
            rem2 = [u for u in range(D) if ly.ov[h2, u].any()]
            if rem2 and len(rem2) <= len(free1):
                c = copy.deepcopy(out)
                c_ly = c.layers[l]
                for dc, sc in zip(free1, rem2):
                    c_ly.ov[h1, dc] = c_ly.ov[h2, sc]
                _zero_head(c_ly, h2)
                if ok_fn(c):
                    out = c
                    dead_h.add(h2)
                    run = interpret(out, x)

    return canonicalize_gauge(out, center_reads=False)


# --- Stage 3d: activation-space functional unit merging (OV, separate K & Q via B_h, MLP) --------

def _stage_merge_units(lst: Listing, x: torch.Tensor, ok_fn) -> Listing:
    """Stage 3d: Activation-space functional merging of:
    - within-head bTGA OV pairs,
    - within-head bTGA K pairs (folding column `B_h[:, j2]` into `B_h[:, j1]`),
    - within-head bTGA Q pairs (folding row `gamma[i2] * B_h[i2, :]` into `gamma[i1] * B_h[i1, :]`),
    - within-layer MLP pairs (all architectures).
    """
    out = copy.deepcopy(lst)
    run = interpret(out, x)
    L, H, D, M = out.n_layers, out.heads, out.head_dim, out.mlp_dim

    for l in range(L):
        ly = out.layers[l]

        if ly.mixer == "btga":
            nr_a = _norm_resid(run, f"L{l} attn")
            at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
            A_l = run.layers[l]["A"]

            # 1. OV unit merging within each bTGA head
            for h in range(H):
                act = [u for u in range(D) if ly.ov[h, u].any()]
                if len(act) <= 1:
                    continue
                Wg = torch.as_tensor(ly.ov[h, act, 0], dtype=torch.float64)
                Wv = torch.as_tensor(ly.ov[h, act, 1], dtype=torch.float64)
                g_acts = torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(act)).numpy()
                v_acts = torch.einsum("bij,bjk->bik", A_l[:, h], nr_a @ Wv.T).reshape(-1, len(act)).numpy()
                vs = ly.ov[h, act, 1].astype(np.float64)
                ws = ly.ov[h, act, 2].astype(np.float64)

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
                    cand.layers[l].ov[h, c1, 1] = v_new.astype(np.float32)
                    cand.layers[l].ov[h, c1, 2] = w_new.astype(np.float32)
                    cand.layers[l].ov[h, c2] = 0.0
                    if ok_fn(cand):
                        out = cand
                        ly = out.layers[l]
                        touched.add(c1)
                        touched.add(c2)

            # 2a. Separate K neuron merging within each bTGA head (folding into B_h columns)
            for h in range(H):
                act_k = [u for u in range(D) if ly.k[h, u].any()]
                if len(act_k) <= 1:
                    continue
                Wk = torch.as_tensor(ly.k[h, act_k], dtype=torch.float64)
                ks = F.silu(nr_a @ Wk.T).reshape(-1, len(act_k)).numpy()

                k_cands = []
                for i in range(len(act_k)):
                    k1 = ks[:, i]
                    k1s = float(np.dot(k1, k1))
                    if k1s <= 1e-20:
                        continue
                    for j in range(i + 1, len(act_k)):
                        k2 = ks[:, j]
                        k2s = float(np.dot(k2, k2))
                        if k2s <= 1e-20:
                            continue
                        bk = float(np.dot(k2, k1) / k1s)
                        k_err = math.sqrt(max(0.0, k2s - bk * bk * k1s) / k2s)
                        if k_err < 0.25:
                            k_cands.append((k_err, act_k[i], act_k[j], bk))
                k_cands.sort(key=lambda t: t[0])
                touched_k: set[int] = set()
                for _, j1, j2, bk in k_cands:
                    if j1 in touched_k or j2 in touched_k:
                        continue
                    accepted = False
                    # Norm-preserving K merge (scales k_j1 by sqrt(1 + bk^2) and folds B[:, j2])
                    c_norm = copy.deepcopy(out)
                    c_ly = c_norm.layers[l]
                    sk = math.sqrt(1.0 + bk * bk)
                    c_ly.k[h, j1] = (c_ly.k[h, j1].astype(np.float64) * sk).astype(np.float32)
                    for qi in range(D):
                        if c_ly.q[h, qi].any():
                            c_ly.B[h, qi, j1] = np.float32((float(c_ly.B[h, qi, j1]) + bk * float(c_ly.B[h, qi, j2])) / sk)
                            c_ly.B[h, qi, j2] = 0.0
                    c_ly.k[h, j2] = 0.0
                    _cleanup_dead_kq(c_ly, h)
                    if ok_fn(c_norm):
                        out = c_norm
                        ly = out.layers[l]
                        touched_k.add(j1)
                        touched_k.add(j2)
                        accepted = True
                    if not accepted:
                        base = copy.deepcopy(out)
                        b_ly = base.layers[l]
                        for qi in range(D):
                            if b_ly.q[h, qi].any():
                                b_ly.B[h, qi, j1] = np.float32(float(b_ly.B[h, qi, j1]) + bk * float(b_ly.B[h, qi, j2]))
                        keep_k = [u for u in range(D) if b_ly.k[h, u].any() and u != j2]
                        for comp in (True, False):
                            cand = _prune_k_head(base, run, l, h, keep_k, compensate=comp)
                            if ok_fn(cand):
                                out = cand
                                ly = out.layers[l]
                                touched_k.add(j1)
                                touched_k.add(j2)
                                accepted = True
                                break
                    if accepted:
                        run = interpret(out, x)

            # 2b. Separate Q neuron merging within each bTGA head (folding into B_h rows)
            for h in range(H):
                act_q = [u for u in range(D) if ly.q[h, u].any()]
                if len(act_q) <= 1:
                    continue
                Wq = torch.as_tensor(ly.q[h, act_q], dtype=torch.float64)
                qs = F.silu(nr_a[:, at] @ Wq.T).reshape(-1, len(act_q)).numpy()

                q_cands = []
                for i in range(len(act_q)):
                    q1 = qs[:, i]
                    q1s = float(np.dot(q1, q1))
                    if q1s <= 1e-20:
                        continue
                    for j in range(i + 1, len(act_q)):
                        q2 = qs[:, j]
                        q2s = float(np.dot(q2, q2))
                        if q2s <= 1e-20:
                            continue
                        aq = float(np.dot(q2, q1) / q1s)
                        q_err = math.sqrt(max(0.0, q2s - aq * aq * q1s) / q2s)
                        if q_err < 0.25:
                            q_cands.append((q_err, act_q[i], act_q[j], aq))
                q_cands.sort(key=lambda t: t[0])
                touched_q: set[int] = set()
                for _, i1, i2, aq in q_cands:
                    if i1 in touched_q or i2 in touched_q:
                        continue
                    accepted = False
                    # Norm-preserving Q merge: combine gamma[i1]*B[i1] + aq*gamma[i2]*B[i2]
                    c_norm = copy.deepcopy(out)
                    c_ly = c_norm.layers[l]
                    sq = math.sqrt(1.0 + aq * aq)
                    row_comb = (
                        float(c_ly.gamma[h, i1]) * c_ly.B[h, i1].astype(np.float64)
                        + aq * float(c_ly.gamma[h, i2]) * c_ly.B[h, i2].astype(np.float64)
                    )
                    c_ly.q[h, i1] = (c_ly.q[h, i1].astype(np.float64) * sq).astype(np.float32)
                    c_ly.B[h, i1] = row_comb.astype(np.float32)
                    c_ly.gamma[h, i1] = np.float32(1.0 / sq)
                    _zero_q_unit(c_ly, h, i2)
                    _cleanup_dead_kq(c_ly, h)
                    if ok_fn(c_norm):
                        out = c_norm
                        ly = out.layers[l]
                        touched_q.add(i1)
                        touched_q.add(i2)
                        accepted = True
                    if not accepted:
                        base = copy.deepcopy(out)
                        b_ly = base.layers[l]
                        row_comb = (
                            float(b_ly.gamma[h, i1]) * b_ly.B[h, i1].astype(np.float64)
                            + aq * float(b_ly.gamma[h, i2]) * b_ly.B[h, i2].astype(np.float64)
                        )
                        b_ly.B[h, i1] = row_comb.astype(np.float32)
                        b_ly.gamma[h, i1] = np.float32(1.0)
                        keep_q = [u for u in range(D) if b_ly.q[h, u].any() and u != i2]
                        for comp in (True, False):
                            cand = _prune_q_head(base, run, l, h, keep_q, compensate=comp)
                            if ok_fn(cand):
                                out = cand
                                ly = out.layers[l]
                                touched_q.add(i1)
                                touched_q.add(i2)
                                accepted = True
                                break
                    if accepted:
                        run = interpret(out, x)

        # 3. MLP unit merging within layer l (all architectures)
        ly = out.layers[l]
        if M > 1 and ly.mlp.any():
            act_m = [u for u in range(M) if ly.mlp[u].any()]
            if len(act_m) > 1:
                nr_m = _norm_resid(run, f"L{l} mlp")
                Wg_m = torch.as_tensor(ly.mlp[act_m, 0], dtype=torch.float64)
                Wu_m = torch.as_tensor(ly.mlp[act_m, 1], dtype=torch.float64)
                g_acts = F.silu(nr_m @ Wg_m.T).reshape(-1, len(act_m)).numpy()
                u_acts = (nr_m @ Wu_m.T).reshape(-1, len(act_m)).numpy()
                us = ly.mlp[act_m, 1].astype(np.float64)
                ws = ly.mlp[act_m, 2].astype(np.float64)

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
                    cand.layers[l].mlp[c1, 1] = u_new.astype(np.float32)
                    cand.layers[l].mlp[c1, 2] = w_new.astype(np.float32)
                    cand.layers[l].mlp[c2] = 0.0
                    if ok_fn(cand):
                        out = cand
                        touched_m.add(c1)
                        touched_m.add(c2)

    return canonicalize_gauge(out, center_reads=False)


# --- Stage 4a / 4b / 5: reframe & drop slots, sparsify & compact, round --------------------------

def _zero_slots(lst: Listing, dead: np.ndarray) -> None:
    """Zero residual coordinates `dead` across every embedding, read, and write vector."""
    lst.embed[..., dead] = 0.0
    if lst.pos_embed:
        lst.pos[..., dead] = 0.0
    if lst.val_bias is not None:
        lst.val_bias[..., dead] = 0.0
    lst.reads[..., dead] = 0.0
    for ly in lst.layers:
        ly.q[..., dead] = 0.0
        ly.k[..., dead] = 0.0
        ly.ov[..., dead] = 0.0
        ly.mlp[..., dead] = 0.0
        if ly.mixer == "bgdn":
            ly.a_read[..., dead] = 0.0
            ly.b_read[..., dead] = 0.0


def _stage_reframe_slots(lst: Listing, x: torch.Tensor, ok_fn, *, force_reframe: bool = True) -> Listing:
    """Stage 4a: RelP-weighted canonical re-framing of the active circuit + dead-slot elimination."""
    out = copy.deepcopy(lst)
    d = out.d
    cur_slots = listing_stats(out)["slots"]
    run = interpret(out, x)
    W_m, R_m = frame.channel_matrices(out, run, x=x)
    if not W_m and not R_m:
        return out
    Q = frame.canonical_frame(out, x)
    cand = canonicalize_gauge(asm.reframe(out, Q))
    run = interpret(cand, x)
    W_m, R_m = frame.channel_matrices(cand, run, x=x)
    slot_imp = np.zeros(d)
    for mat in (*W_m.values(), *R_m.values()):
        slot_imp += np.diag(mat)
    s_order = np.argsort(-slot_imp)
    lo, hi, best_s = 1, d, d
    while lo <= hi:
        mid = (lo + hi) // 2
        dead = s_order[mid:]
        c = copy.deepcopy(cand)
        _zero_slots(c, dead)
        if ok_fn(c):
            best_s = mid
            hi = mid - 1
        else:
            lo = mid + 1
    if best_s < d:
        _zero_slots(cand, s_order[best_s:])
    if not force_reframe and best_s >= cur_slots:
        return out
    return cand


def _compact_units(lst: Listing) -> Listing:
    """Exact gauge symmetry: permute live heads, K neurons (and `B_h` columns), Q neurons (and
    `B_h` rows & `gamma`), OV units (and `v_conv`), and MLP units to contiguous indices 0, 1, ..."""
    out = copy.deepcopy(lst)
    H, D, M = out.heads, out.head_dim, out.mlp_dim

    for ly in out.layers:
        # 1. Compact live heads
        live_h = [h for h in range(H) if _head_alive(ly, h)]
        if live_h and live_h != list(range(len(live_h))):
            q_n = np.zeros_like(ly.q)
            k_n = np.zeros_like(ly.k)
            B_n = np.broadcast_to(np.eye(D, dtype=np.float32), ly.B.shape).copy()
            ov_n = np.zeros_like(ly.ov)
            for nh, oh in enumerate(live_h):
                q_n[nh], k_n[nh], B_n[nh], ov_n[nh] = ly.q[oh], ly.k[oh], ly.B[oh], ly.ov[oh]
            ly.q, ly.k, ly.B, ly.ov = q_n, k_n, B_n, ov_n
            if ly.mixer == "btga":
                gm_n = np.ones_like(ly.gamma)
                for nh, oh in enumerate(live_h):
                    gm_n[nh] = ly.gamma[oh]
                ly.gamma = gm_n
            else:
                qc_n = np.zeros_like(ly.q_conv)
                kc_n = np.zeros_like(ly.k_conv)
                vc_n = np.zeros_like(ly.v_conv)
                ar_n = np.zeros_like(ly.a_read)
                br_n = np.zeros_like(ly.b_read)
                al_n = np.zeros_like(ly.A_log)
                dt_n = np.zeros_like(ly.dt_bias)
                for nh, oh in enumerate(live_h):
                    qc_n[nh], kc_n[nh], vc_n[nh] = ly.q_conv[oh], ly.k_conv[oh], ly.v_conv[oh]
                    ar_n[nh], br_n[nh] = ly.a_read[oh], ly.b_read[oh]
                    al_n[nh], dt_n[nh] = ly.A_log[oh], ly.dt_bias[oh]
                ly.q_conv, ly.k_conv, ly.v_conv = qc_n, kc_n, vc_n
                ly.a_read, ly.b_read, ly.A_log, ly.dt_bias = ar_n, br_n, al_n, dt_n

        # 2. Compact K, Q (jointly permuting B_h columns and rows), and OV within each head
        for h in range(H):
            keep_k = [j for j in range(D) if ly.k[h, j].any()]
            keep_q = [i for i in range(D) if ly.q[h, i].any()]

            k_n = np.zeros_like(ly.k[h])
            for nj, oj in enumerate(keep_k):
                k_n[nj] = ly.k[h, oj]
            ly.k[h] = k_n

            q_n = np.zeros_like(ly.q[h])
            for ni, oi in enumerate(keep_q):
                q_n[ni] = ly.q[h, oi]
            ly.q[h] = q_n

            B_n = np.eye(D, dtype=np.float32)
            for ni, oi in enumerate(keep_q):
                B_n[ni] = 0.0
                for nj, oj in enumerate(keep_k):
                    B_n[ni, nj] = ly.B[h, oi, oj]
            ly.B[h] = B_n

            if ly.mixer == "btga":
                g_n = np.ones_like(ly.gamma[h])
                for ni, oi in enumerate(keep_q):
                    g_n[ni] = ly.gamma[h, oi]
                ly.gamma[h] = g_n
            else:
                kc_n = np.zeros_like(ly.k_conv[h])
                for nj, oj in enumerate(keep_k):
                    kc_n[nj] = ly.k_conv[h, oj]
                ly.k_conv[h] = kc_n
                qc_n = np.zeros_like(ly.q_conv[h])
                for ni, oi in enumerate(keep_q):
                    qc_n[ni] = ly.q_conv[h, oi]
                ly.q_conv[h] = qc_n

            keep_o = [c for c in range(D) if ly.ov[h, c].any() or (ly.mixer == "bgdn" and ly.v_conv[h, c].any())]
            o_n = np.zeros_like(ly.ov[h])
            for nc, oc in enumerate(keep_o):
                o_n[nc] = ly.ov[h, oc]
            ly.ov[h] = o_n
            if ly.mixer == "bgdn":
                vc_n = np.zeros_like(ly.v_conv[h])
                for nc, oc in enumerate(keep_o):
                    vc_n[nc] = ly.v_conv[h, oc]
                ly.v_conv[h] = vc_n

        # 3. Compact live MLP units
        if M > 0:
            keep_m = [c for c in range(M) if ly.mlp[c].any()]
            m_n = np.zeros_like(ly.mlp)
            for i, c in enumerate(keep_m):
                m_n[i] = ly.mlp[c]
            ly.mlp = m_n

    return out


def _stage_sparsify_compact(lst: Listing, ok_fn) -> Listing:
    """Stage 4b: Relative weight sparsification (vectors, live `B_h` rows, bGDN convs) + exact
    contiguous unit/head compaction."""
    def _thresh_arr(arr: np.ndarray, w_tol: float) -> None:
        nrm = np.linalg.norm(arr, axis=-1, keepdims=True)
        arr[np.abs(arr) < w_tol * nrm] = 0.0

    def _thresh(base: Listing, w_tol: float) -> Listing:
        c = copy.deepcopy(base)
        _thresh_arr(c.embed, w_tol)
        if c.pos_embed:
            _thresh_arr(c.pos, w_tol)
        if c.val_bias is not None:
            _thresh_arr(c.val_bias, w_tol)
        _thresh_arr(c.reads, w_tol)
        for ly in c.layers:
            _thresh_arr(ly.q, w_tol)
            _thresh_arr(ly.k, w_tol)
            _thresh_arr(ly.ov, w_tol)
            if c.mlp_dim > 0:
                _thresh_arr(ly.mlp, w_tol)
            # Sparsify live rows of B_h relative to row norm (keep dead rows as e_i)
            for h in range(c.heads):
                for i in range(c.head_dim):
                    if ly.q[h, i].any():
                        _thresh_arr(ly.B[h, i], w_tol)
            if ly.mixer == "bgdn":
                _thresh_arr(ly.a_read, w_tol)
                _thresh_arr(ly.b_read, w_tol)
                _thresh_arr(ly.q_conv, w_tol)
                _thresh_arr(ly.k_conv, w_tol)
                _thresh_arr(ly.v_conv, w_tol)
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


def _round_listing(lst: Listing, sf: int) -> Listing:
    c = copy.deepcopy(lst)
    c.embed = _round_sig(c.embed, sf)
    if c.pos_embed:
        c.pos = _round_sig(c.pos, sf)
    if c.val_bias is not None:
        c.val_bias = _round_sig(c.val_bias, sf)
    c.reads = _round_sig(c.reads, sf)
    for ly in c.layers:
        ly.q = _round_sig(ly.q, sf)
        ly.k = _round_sig(ly.k, sf)
        ly.B = _round_sig(ly.B, sf)
        ly.ov = _round_sig(ly.ov, sf)
        ly.mlp = _round_sig(ly.mlp, sf)
        if ly.mixer == "btga":
            ly.gamma = _round_sig(ly.gamma, sf)
        else:
            ly.q_conv = _round_sig(ly.q_conv, sf)
            ly.k_conv = _round_sig(ly.k_conv, sf)
            ly.v_conv = _round_sig(ly.v_conv, sf)
            ly.a_read = _round_sig(ly.a_read, sf)
            ly.b_read = _round_sig(ly.b_read, sf)
            ly.A_log = _round_sig(ly.A_log, sf)
            ly.dt_bias = _round_sig(ly.dt_bias, sf)
    return c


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
    """Mechanistically simplify a bTGA, Hybrid, or bGDN etaoin listing to a sparse canonical form.

    Fidelity guards (all active constraints must hold against the ORIGINAL listing on `x`):
    - `keep`: minimum argmax agreement (or `1 - RMSE/sd` when `scalar=True`). Pass `keep=None`
      for probabilistic/LM models where KL divergence alone should govern fidelity.
    - `max_kl`: maximum mean `KL(p_ref || p_new)` in nats (ignored when `scalar=True` or `None`).
    - `max_tail_kl`: maximum worst-1% mean KL (`CVaR_99`) in nats (ignored when `scalar=True` or
      `None`). Protects rare (`<= 1%`) conditional branches and low-frequency edge cases.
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

    # Iterative simplification loop until (units, b_nnz, slots, nnz) converges
    rounds_run = 0
    for rnd in range(max(1, max_rounds)):
        rounds_run = rnd + 1
        before = listing_stats(out)
        key_before = (before["units"], before["b_nnz"], before["slots"], before["nnz"])

        f_coarse = 0.6 if rnd == 0 else 0.95
        f_mid = 0.8 if rnd == 0 else 0.95
        f_late = 0.95
        tag = f"r{rnd + 1}"

        # Stage 1: RelP attribution
        scores = relp_attribution(out, x, scalar=scalar)

        # Stage 2a: Coarse drop (pos -> sublayers -> uniform bTGA heads -> dead heads)
        out = _stage_coarse_drop(out, scores, lambda c, f=f_coarse: ok(c, frac=f))
        record(f"{tag}_2a_coarse_drop", out)

        # Stage 2b: Per-sublayer RelP unit drop (MLP, K, Q, B_h wires, OV)
        if listing_stats(out)["units"] != before["units"]:
            scores = relp_attribution(out, x, scalar=scalar)
        out = _stage_unit_drop(out, x, scores, lambda c, f=f_mid: ok(c, frac=f))
        record(f"{tag}_2b_unit_drop", out)

        # Stage 3a: Snap units (always-closed, key-constant K, constant-open OV/MLP, constant Q,
        # bGDN constant alpha/beta & near-lag-0 convs)
        out = _stage_snap_units(out, x, lambda c, f=f_mid: ok(c, frac=f))
        record(f"{tag}_3a_snap_units", out)

        # Stage 3b: Kurtosis-guarded SVD realignment of structurally constant-open OV & MLP subsets
        out = _stage_realign_subsets(out, x, lambda c, f=f_mid: ok(c, frac=f), allow_same_rank=(rnd == 0))
        record(f"{tag}_3b_realign_subsets", out)

        # Stage 3c: Generalized twin-head merge on bTGA layers
        out = _stage_merge_heads(out, x, lambda c, f=f_mid: ok(c, frac=f), tv_tol=tv_tol)
        record(f"{tag}_3c_merge_heads", out)

        # Stage 3d: Within-head OV / K / Q merges and within-layer MLP merges
        out = _stage_merge_units(out, x, lambda c, f=f_mid: ok(c, frac=f))
        record(f"{tag}_3d_merge_units", out)

        # Stage 4a: RelP-weighted reframe & drop dead slots
        out = _stage_reframe_slots(out, x, lambda c, f=f_late: ok(c, frac=f), force_reframe=(rnd == 0))
        record(f"{tag}_4a_reframe_slots", out)

        # Stage 4b: Weight sparsification & exact index compaction
        out = _stage_sparsify_compact(out, lambda c, f=f_late: ok(c, frac=f))
        record(f"{tag}_4b_sparsify_compact", out)

        after = listing_stats(out)
        key_after = (after["units"], after["b_nnz"], after["slots"], after["nnz"])
        if key_after >= key_before:
            break

    # Stage 5: Final decimal rounding (outside the loop)
    used_sigfigs: int | None = None
    if sigfigs is not None:
        for sf in (sigfigs, sigfigs + 1, sigfigs + 2):
            c = _round_listing(out, sf)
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
    """Disassemble and simplify a bTGA, Hybrid, or bGDN checkpoint on task inputs."""
    cfg = model.cfg
    x = frame.inputs(cfg, n_samples) if x is None else x
    lst = asm.disassemble(model, np.eye(cfg.d_model))
    res = simplify(
        lst, x, keep=keep, max_kl=max_kl, max_tail_kl=max_tail_kl,
        scalar=(cfg.task_type == "scalar"), sigfigs=sigfigs,
    )
    return res, x
