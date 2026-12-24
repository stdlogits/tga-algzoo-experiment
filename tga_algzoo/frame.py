"""The canonical frame for etaoin listings, and what each slot is for (docs/etaoin.md, "Gauges and
the canonical frame").

The residual can be written in any orthonormal frame (every read and write rotated alike), so the
disassembler picks one by structure. Every writer group (the constant, the token or value,
position, each layer's mixer and MLP) has a write matrix, and every reader group (each layer's q,
k, bGDN alpha/beta controls, OV gate and v, MLP gate and up reads, and the readout) a read matrix.
By default, unit weights come from the shared RelP attribution engine (`relp.py`), so dead or
readout-orthogonal units do not twist the canonical frame (falling back to forward activation RMS
when the readout is zero or scores are unavailable).

The canonical frame is the rotation that makes all channel matrices as diagonal as possible at once
(Jacobi joint diagonalization, after Cardoso and Souloumiac), so each slot is, as far as one
rotation allows, a line between a few writers and readers. `slot_comments` says, for each slot,
which writers and readers hold the most of their energy or read there.

A frame Q is in the listing's own slot coordinates: pass it to `asm.reframe`, or to
`asm.disassemble` of the model the listing was disassembled from in the model's own coordinates.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

try:
    import numba as _numba

    _HAS_NUMBA = True
    _njit = _numba.njit(cache=True)
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

    def _njit(fn):
        return fn

from .asm import EPS, Listing, Run, disassemble, format_listing, interpret
from .models import ModelConfig
from .relp import relp_attribution
from .tasks import sample_batch, step_generator


def inputs(cfg: ModelConfig, n: int = 4096) -> torch.Tensor:
    """The fixed inputs the canonical frame is measured on, for a model's task."""
    x, _ = sample_batch(cfg.task, cfg.seq_len, n, generator=step_generator(11, 0), input_range=cfg.input_range)
    return x


def _np64(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float64).numpy()


def channel_matrices(
    lst: Listing,
    run: Run,
    *,
    x: torch.Tensor | None = None,
    scores: dict[str, np.ndarray] | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Writers' and readers' d × d matrices, each normalized to trace 1.

    Writers: the constant (the embedding's mean, rank 1), the token or value and position
    (centered), and each layer's mixer (`btga`/`bgdn`) and MLP.
    Readers: each layer's q, k, (bGDN alpha/beta), OV gate and v, MLP gate and up reads, and the
    readout, as Σ imp² v̂ v̂ᵀ over unit-length vectors weighted by unit importance.

    When `scores` (or `x`, with a nonzero readout) is given, unit importances come from
    `relp.relp_attribution` (strictly rotation-invariant and scale-invariant), so dead or
    null-space junk units do not distort the canonical frame. Otherwise falls back to forward
    activation RMS weighting.
    """
    d = lst.d
    if scores is None and x is not None and lst.reads.any():
        scores = relp_attribution(lst, x, scalar=(lst.out == 1), dtype=dtype, device=device)
    use_relp = scores is not None and any(
        float(scores[k].sum()) > 0.0 for k in ("q", "k", "ov", "mlp", "alpha", "beta")
    )

    W: dict[str, np.ndarray] = {}
    R: dict[str, np.ndarray] = {}
    emb = sum(run.writes[s] for s in ("token", "x", "bias", "pos") if s in run.writes).reshape(-1, d)
    m = _np64(emb.mean(0))
    W["one"] = np.outer(m, m)
    for s in ("token", "x", "pos"):
        if s in run.writes:
            w = run.writes[s][0] if s == "pos" else run.writes[s].reshape(-1, d)
            w = w - w.mean(0)
            W[s] = _np64(w.T @ w) / len(w)

    def add_mat(dst: dict[str, np.ndarray], name: str, vecs: np.ndarray, imps: np.ndarray) -> None:
        V = np.asarray(vecs, dtype=np.float64).reshape(-1, d)
        imp = np.asarray(imps, dtype=np.float64).reshape(-1)
        n = np.linalg.norm(V, axis=1)
        ok = (n > 0) & (imp > 0) & np.isfinite(imp) & np.isfinite(n)
        if not ok.any():
            return
        imp_ok = imp[ok]
        imp_max = float(imp_ok.max())
        if imp_max <= 0.0:
            return
        V = V[ok] / n[ok, None] * (imp_ok / imp_max)[:, None]
        dst[name] = V.T @ V

    if use_relp:
        assert scores is not None
        for layer, ly_cfg in enumerate(lst.layers):
            add_mat(W, f"L{layer} {ly_cfg.mixer}", ly_cfg.ov[:, :, 2], scores["ov"][layer])
            if lst.mlp_dim:
                add_mat(W, f"L{layer} mlp", ly_cfg.mlp[:, 2], scores["mlp"][layer])

            add_mat(R, f"L{layer} q", ly_cfg.q, scores["q"][layer])
            add_mat(R, f"L{layer} k", ly_cfg.k, scores["k"][layer])
            if ly_cfg.mixer == "bgdn":
                add_mat(R, f"L{layer} alpha", ly_cfg.a_read, scores["alpha"][layer])
                add_mat(R, f"L{layer} beta", ly_cfg.b_read, scores["beta"][layer])
            add_mat(R, f"L{layer} gate", ly_cfg.ov[:, :, 0], scores["ov"][layer])
            add_mat(R, f"L{layer} v", ly_cfg.ov[:, :, 1], scores["ov"][layer])
            if lst.mlp_dim:
                add_mat(R, f"L{layer} mlp gate", ly_cfg.mlp[:, 0], scores["mlp"][layer])
                add_mat(R, f"L{layer} up", ly_cfg.mlp[:, 1], scores["mlp"][layer])
    else:
        def rms(act: torch.Tensor) -> np.ndarray:   # [B, T, ...] -> flat RMS per channel
            return _np64(act.pow(2).reshape(-1, act.shape[-1]).mean(0).sqrt())

        def rms_hd(act: torch.Tensor) -> np.ndarray:  # [B, T, H, D] -> [H * D]
            return _np64(act.pow(2).reshape(-1, act.shape[-2] * act.shape[-1]).mean(0).sqrt())

        for layer, (ly_cfg, ly) in enumerate(zip(lst.layers, run.layers)):
            if "attn write" in ly:
                w = ly["attn write"].reshape(-1, d)
                W[f"L{layer} {ly_cfg.mixer}"] = _np64(w.T @ w) / len(w)
            if "mlp write" in ly:
                w = ly["mlp write"].reshape(-1, d)
                W[f"L{layer} mlp"] = _np64(w.T @ w) / len(w)

            q, k = ly["q"], ly["k"]
            B_row_norm = np.linalg.norm(ly_cfg.B.astype(np.float64), axis=2).reshape(-1)
            B_col_norm = np.linalg.norm(ly_cfg.B.astype(np.float64), axis=1).reshape(-1)
            qi = rms_hd(q) * B_row_norm
            ki = rms_hd(k) * (np.maximum(B_col_norm, 1.0) if ly_cfg.mixer == "bgdn" else B_col_norm)
            oi = rms(ly["ov"]) * np.linalg.norm(ly_cfg.ov[:, :, 2].reshape(-1, d), axis=1)
            add_mat(R, f"L{layer} q", ly_cfg.q, qi)
            add_mat(R, f"L{layer} k", ly_cfg.k, ki)
            if ly_cfg.mixer == "bgdn":
                ai = _np64(ly["alpha"].reshape(-1, lst.heads).std(0))
                bi = _np64(ly["beta"].reshape(-1, lst.heads).std(0))
                add_mat(R, f"L{layer} alpha", ly_cfg.a_read, ai)
                add_mat(R, f"L{layer} beta", ly_cfg.b_read, bi)
            add_mat(R, f"L{layer} gate", ly_cfg.ov[:, :, 0], oi)
            add_mat(R, f"L{layer} v", ly_cfg.ov[:, :, 1], oi)
            if lst.mlp_dim:
                mi = rms(ly["mlp"]) * np.linalg.norm(ly_cfg.mlp[:, 2], axis=1)
                add_mat(R, f"L{layer} mlp gate", ly_cfg.mlp[:, 0], mi)
                add_mat(R, f"L{layer} up", ly_cfg.mlp[:, 1], mi)

    add_mat(R, "out", lst.reads, np.ones(len(lst.reads)))

    def norm(ms: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for k, v in ms.items():
            tr = float(np.trace(v))
            if np.isfinite(tr) and tr > 0.0 and np.isfinite(v).all():
                out[k] = v / tr
        return out

    return norm(W), norm(R)


def _jacobi_numpy(A: np.ndarray, Q: np.ndarray, sweeps: int, gain: float) -> None:
    """Vectorized NumPy fallback for joint diagonalization when numba is not installed."""
    d = A.shape[0]
    for _ in range(sweeps):
        rotated = False
        for p in range(d - 1):
            for q in range(p + 1, d):
                h0 = A[p, p] - A[q, q]
                h1 = 2.0 * A[p, q]
                g00 = float(np.dot(h0, h0))
                g01 = float(np.dot(h0, h1))
                g11 = float(np.dot(h1, h1))
                t = (g00 - g11) * 0.5
                rho = math.hypot(t, g01)
                if (rho - t) * 0.5 <= gain:
                    continue
                if t >= 0.0:
                    x, y = rho + t, g01
                elif g01 >= 0.0:
                    x, y = g01, rho - t
                else:
                    x, y = -g01, t - rho
                r = math.hypot(x, y)
                c = math.sqrt((x + r) / (2.0 * r))
                s = y / math.sqrt(2.0 * r * (x + r))
                ap, aq = A[:, p].copy(), A[:, q].copy()
                A[:, p] = c * ap + s * aq
                A[:, q] = -s * ap + c * aq
                ap, aq = A[p, :].copy(), A[q, :].copy()
                A[p, :] = c * ap + s * aq
                A[q, :] = -s * ap + c * aq
                qp, qq = Q[:, p].copy(), Q[:, q].copy()
                Q[:, p] = c * qp + s * qq
                Q[:, q] = -s * qp + c * qq
                rotated = True
        if not rotated:
            break


def joint_diagonalize(As: list[np.ndarray], *, sweeps: int = 200, gain: float = 1e-7) -> np.ndarray:
    """The orthogonal Q that makes every symmetric A_k as diagonal as possible at once (maximizing
    Σ_k Σ_i (Qᵀ A_k Q)_ii²), by cyclic Jacobi sweeps with each pair's angle in closed form. A pair
    is rotated only when that raises the objective by more than `gain`, so slots that are already
    jointly diagonal, or interchangeable, stay where they are."""
    A = np.ascontiguousarray(np.moveaxis(np.array(As, dtype=np.float64), 0, -1))   # [d, d, K]
    Q = np.eye(A.shape[0])
    (_jacobi if _HAS_NUMBA else _jacobi_numpy)(A, Q, sweeps, gain)
    return Q


@_njit
def _jacobi(A: np.ndarray, Q: np.ndarray, sweeps: int, gain: float) -> None:   # pragma: no cover (compiled)
    """Joint diagonalization sweeps on A [d, d, K] in place, accumulating the rotation into Q."""
    d, K = A.shape[0], A.shape[2]
    for _ in range(sweeps):
        rotated = False
        for p in range(d - 1):
            for q in range(p + 1, d):
                g00, g01, g11 = 0.0, 0.0, 0.0
                for k in range(K):
                    h0, h1 = A[p, p, k] - A[q, q, k], 2.0 * A[p, q, k]
                    g00 += h0 * h0
                    g01 += h0 * h1
                    g11 += h1 * h1
                t = (g00 - g11) / 2.0
                rho = math.hypot(t, g01)
                if (rho - t) / 2.0 <= gain:
                    continue
                if t >= 0.0:
                    x, y = rho + t, g01
                elif g01 >= 0.0:
                    x, y = g01, rho - t
                else:
                    x, y = -g01, t - rho
                r = math.hypot(x, y)
                c, s = math.sqrt((x + r) / (2.0 * r)), y / math.sqrt(2.0 * r * (x + r))
                for i in range(d):
                    for k in range(K):
                        mp, mq = A[i, p, k], A[i, q, k]
                        A[i, p, k], A[i, q, k] = c * mp + s * mq, -s * mp + c * mq
                for j in range(d):
                    for k in range(K):
                        mp, mq = A[p, j, k], A[q, j, k]
                        A[p, j, k], A[q, j, k] = c * mp + s * mq, -s * mp + c * mq
                for i in range(d):
                    qp, qq = Q[i, p], Q[i, q]
                    Q[i, p], Q[i, q] = c * qp + s * qq, -s * qp + c * qq
                rotated = True
        if not rotated:
            break


def _shares(Q: np.ndarray, mats: dict[str, np.ndarray]) -> np.ndarray:
    """[d, K]: each (trace-1) matrix's share on each slot of Q, q_iᵀ A q_i."""
    if not mats:
        return np.zeros((Q.shape[1], 0), dtype=np.float64)
    return (Q * (np.array(list(mats.values())) @ Q)).sum(1).T


def _order(Q: np.ndarray, run: Run, W: dict[str, np.ndarray], d: int) -> np.ndarray:
    """Slots ordered by their first writer (the earliest writer group holding at least a tenth of
    the slot's writer shares), then by the residual's energy along them, and each signed so the
    residual's mean (or, if that is ~0, its skew) along it is positive."""
    if W:
        S = _shares(Q, W)
        S = S / np.maximum(S.sum(1, keepdims=True), 1e-300)
        first = np.array([np.flatnonzero(row >= 0.1)[0] if (row >= 0.1).any() else row.argmax() for row in S])
    else:
        first = np.zeros(Q.shape[1], dtype=int)

    # Stream column moments (mean, second moment, centered third moment) per site in PyTorch
    # without materializing a pooled [N_total, d] float64 NumPy copy.
    first_r = next(iter(run.resid.values()))
    dev = first_r.device
    dt = torch.float32 if dev.type == "mps" else torch.float64
    Q_t = torch.as_tensor(np.ascontiguousarray(Q), dtype=dt, device=dev)
    s1 = torch.zeros(d, dtype=dt, device=dev)
    s2 = torch.zeros(d, dtype=dt, device=dev)
    s3 = torch.zeros(d, dtype=dt, device=dev)
    n_tot = 0
    for r in run.resid.values():
        nr = F.rms_norm(r, (d,), None, EPS).reshape(-1, d).to(dt)
        y = nr @ Q_t
        y2 = y * y
        s1 += y.sum(0)
        s2 += y2.sum(0)
        s3 += (y2 * y).sum(0)
        n_tot += y.shape[0]
    inv_n = 1.0 / max(1, n_tot)
    m_t = s1 * inv_n
    e_t = s2 * inv_n
    sk_t = s3 * inv_n - 3.0 * m_t * e_t + 2.0 * m_t * m_t * m_t
    m = m_t.detach().cpu().to(torch.float64).numpy()
    energy = e_t.detach().cpu().to(torch.float64).numpy()
    sk = sk_t.detach().cpu().to(torch.float64).numpy()

    perm = np.lexsort((-energy, first))
    m, sk = m[perm], sk[perm]
    sign = np.where(np.abs(m) > 1e-3, np.sign(m), np.sign(sk))
    return Q[:, perm] * np.where(sign == 0, 1.0, sign)


def canonical_frame_with_mats(
    lst: Listing,
    x: torch.Tensor,
    *,
    scores: dict[str, np.ndarray] | None = None,
    run: Run | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute canonical frame `Q` together with rotated `(W_rot, R_rot)` in one pass."""
    if run is None:
        run = interpret(lst, x, dtype=dtype, device=device)
    W, R = channel_matrices(lst, run, x=x, scores=scores, dtype=dtype, device=device)
    As = [*W.values(), *R.values()]
    Q = joint_diagonalize(As) if As else np.eye(lst.d)
    Q = _order(Q, run, W, lst.d)
    W_rot = {k: Q.T @ v @ Q for k, v in W.items()}
    R_rot = {k: Q.T @ v @ Q for k, v in R.items()}
    return Q, W_rot, R_rot


def canonical_frame(
    lst: Listing,
    x: torch.Tensor,
    *,
    scores: dict[str, np.ndarray] | None = None,
    run: Run | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """The rotation whose slots make every writer's write matrix and every reader's read matrix as
    diagonal as possible at once, ordered by first writer, then by the residual's energy, and
    signed so the residual's mean (or skew) along each is positive."""
    if run is None:
        run = interpret(lst, x, dtype=dtype, device=device)
    W, R = channel_matrices(lst, run, x=x, scores=scores, dtype=dtype, device=device)
    As = [*W.values(), *R.values()]
    Q = joint_diagonalize(As) if As else np.eye(lst.d)
    return _order(Q, run, W, lst.d)


def slot_map(
    lst: Listing,
    x: torch.Tensor,
    *,
    scores: dict[str, np.ndarray] | None = None,
    run: Run | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> tuple[list[str], int, np.ndarray]:
    """For each of the listing's own slots, each writer's and reader's share there: (names,
    number of writers, shares [d, K]); each column sums to 1 over the slots."""
    if run is None:
        run = interpret(lst, x, dtype=dtype, device=device)
    W, R = channel_matrices(lst, run, x=x, scores=scores, dtype=dtype, device=device)
    return [*W, *R], len(W), _shares(np.eye(lst.d), {**W, **R})


def _slot_comments_from_mats(
    W: dict[str, np.ndarray],
    R: dict[str, np.ndarray],
    d: int,
    *,
    floor: float | None = None,
    top: int = 4,
) -> str:
    names = [*W, *R]
    n_w = len(W)
    M = _shares(np.eye(d), {**W, **R})
    floor = min(0.1, 4 / d) if floor is None else floor
    lines = []
    for i, row in enumerate(M):
        best = [k for k in np.argsort(-row, kind="stable") if row[k] >= floor]
        say = [" ".join(f"{names[k]} {row[k]:.2f}" for k in ks[:top]) or "-"
               for ks in ([k for k in best if k < n_w], [k for k in best if k >= n_w])]
        lines.append(f"; (d {i})  w: {say[0]}  r: {say[1]}")
    return "\n".join(lines) + "\n"


def slot_comments(
    lst: Listing,
    x: torch.Tensor,
    *,
    floor: float | None = None,
    top: int = 4,
    scores: dict[str, np.ndarray] | None = None,
    run: Run | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> str:
    """A comment line per slot naming the writers (w) and readers (r) with the most of their energy
    or read there, each at least `floor` (default min(0.1, 4/d)) of its whole."""
    names, n_w, M = slot_map(lst, x, scores=scores, run=run, dtype=dtype, device=device)
    floor = min(0.1, 4 / lst.d) if floor is None else floor
    lines = []
    for i, row in enumerate(M):
        best = [k for k in np.argsort(-row, kind="stable") if row[k] >= floor]
        say = [" ".join(f"{names[k]} {row[k]:.2f}" for k in ks[:top]) or "-"
               for ks in ([k for k in best if k < n_w], [k for k in best if k >= n_w])]
        lines.append(f"; (d {i})  w: {say[0]}  r: {say[1]}")
    return "\n".join(lines) + "\n"


def disassembly(
    model,
    *,
    n_samples: int = 4096,
    x: torch.Tensor | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> str:
    """A model's etaoin source, in the canonical frame with each slot commented (what
    `tga-algzoo disasm` writes)."""
    x = inputs(model.cfg, n_samples) if x is None else x
    own = disassemble(model, np.eye(model.cfg.d_model))
    Q, W_rot, R_rot = canonical_frame_with_mats(own, x, dtype=dtype, device=device)
    lst = disassemble(model, Q)
    return _slot_comments_from_mats(W_rot, R_rot, lst.d) + format_listing(lst)
