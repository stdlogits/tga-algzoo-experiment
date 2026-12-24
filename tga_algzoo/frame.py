"""The canonical frame for etaoin listings, and what each slot is for (docs/etaoin.md, "Gauges and
the canonical frame").

The residual can be written in any orthonormal frame (every read and write rotated alike), so the
disassembler picks one by structure. Every writer group (the constant, the token or value,
position, each layer's mixer and MLP) has a write energy matrix, and every reader group (each
layer's q, k, bGDN alpha/beta controls, OV gate and v, MLP gate and up reads, and the readout) a
read matrix. The canonical frame is the rotation that makes all of them as diagonal as possible at
once (Jacobi joint diagonalization, after Cardoso and Souloumiac), so each slot is, as far as one
rotation allows, a line between a few writers and readers. `slot_comments` says, for each slot,
which writers and readers hold the most of their energy or read there.

Energies and read weights come from running the listing on inputs x, which makes them invariant
to unit scale. A frame Q is in the listing's own slot coordinates: pass it to `asm.reframe`, or to
`asm.disassemble` of the model the listing was disassembled from in the model's own coordinates.
"""

from __future__ import annotations

import math

import numba
import numpy as np
import torch

from .asm import EPS, Listing, Run, disassemble, format_listing, interpret
from .models import ModelConfig
from .tasks import sample_batch, step_generator


def inputs(cfg: ModelConfig, n: int = 4096) -> torch.Tensor:
    """The fixed inputs the canonical frame is measured on, for a model's task."""
    x, _ = sample_batch(cfg.task, cfg.seq_len, n, generator=step_generator(11, 0), input_range=cfg.input_range)
    return x


def _sites(lst: Listing, run: Run) -> np.ndarray:
    """What the reads see, r/ρ at every read site and position, pooled: [N, d]."""
    d = lst.d
    return torch.cat([(r / torch.sqrt(r.pow(2).mean(-1, keepdim=True) + EPS)).reshape(-1, d)
                      for r in run.resid.values()]).numpy()


def channel_matrices(lst: Listing, run: Run) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Writers' and readers' d × d matrices, each normalized to trace 1.

    Writers: the constant (the embedding's mean, rank 1), the token or value and position
    (centered), each layer's mixer (`btga`/`bgdn`) and MLP (second moment of its total write).
    Readers: each layer's q, k, (bGDN a/b), OV gate and v, MLP gate and up reads, and the readout,
    as Σ imp² v̂ v̂ᵀ over unit-length read vectors weighted by unit importance.
    """
    d = lst.d
    W: dict[str, np.ndarray] = {}
    R: dict[str, np.ndarray] = {}
    emb = sum(run.writes[s] for s in ("token", "x", "bias", "pos") if s in run.writes).reshape(-1, d)
    m = emb.mean(0).numpy()
    W["one"] = np.outer(m, m)
    for s in ("token", "x", "pos"):
        if s in run.writes:
            w = run.writes[s][0] if s == "pos" else run.writes[s].reshape(-1, d)
            w = (w - w.mean(0)).numpy()
            W[s] = w.T @ w / len(w)
    for layer, (ly_cfg, ly) in enumerate(zip(lst.layers, run.layers)):
        if "attn write" in ly:
            w = ly["attn write"].reshape(-1, d).numpy()
            W[f"L{layer} {ly_cfg.mixer}"] = w.T @ w / len(w)
        if "mlp write" in ly:
            w = ly["mlp write"].reshape(-1, d).numpy()
            W[f"L{layer} mlp"] = w.T @ w / len(w)

    def rms(act: torch.Tensor) -> np.ndarray:   # [B, T, ...] -> flat RMS per channel
        return act.pow(2).reshape(-1, act.shape[-1]).mean(0).sqrt().numpy()

    def rms_hd(act: torch.Tensor) -> np.ndarray:  # [B, T, H, D] -> [H * D]
        return act.pow(2).reshape(-1, act.shape[-2] * act.shape[-1]).mean(0).sqrt().numpy()

    def add(name: str, vecs: np.ndarray, imps: np.ndarray) -> None:
        V = np.asarray(vecs, dtype=np.float64).reshape(-1, d)
        n = np.linalg.norm(V, axis=1)
        ok = (n > 0) & (np.asarray(imps, dtype=np.float64).reshape(-1) > 0)
        V = V[ok] / n[ok, None] * np.asarray(imps, dtype=np.float64).reshape(-1)[ok, None]
        if len(V):
            R[name] = V.T @ V

    for layer, (ly_cfg, ly) in enumerate(zip(lst.layers, run.layers)):
        q, k = ly["q"], ly["k"]
        B_row_norm = np.linalg.norm(ly_cfg.B.astype(np.float64), axis=2).reshape(-1)   # [H * D]
        B_col_norm = np.linalg.norm(ly_cfg.B.astype(np.float64), axis=1).reshape(-1)   # [H * D]
        qi = rms_hd(q) * B_row_norm
        if ly_cfg.mixer == "bgdn":
            ki = rms_hd(k) * np.maximum(B_col_norm, 1.0)
        else:
            ki = rms_hd(k) * B_col_norm
        oi = rms(ly["ov"]) * np.linalg.norm(ly_cfg.ov[:, :, 2].reshape(-1, d), axis=1)
        add(f"L{layer} q", ly_cfg.q, qi)
        add(f"L{layer} k", ly_cfg.k, ki)
        if ly_cfg.mixer == "bgdn":
            ai = ly["alpha"].reshape(-1, lst.heads).std(0).numpy()
            bi = ly["beta"].reshape(-1, lst.heads).std(0).numpy()
            add(f"L{layer} alpha", ly_cfg.a_read, ai)
            add(f"L{layer} beta", ly_cfg.b_read, bi)
        add(f"L{layer} gate", ly_cfg.ov[:, :, 0], oi)
        add(f"L{layer} v", ly_cfg.ov[:, :, 1], oi)
        if lst.mlp_dim:
            mi = rms(ly["mlp"]) * np.linalg.norm(ly_cfg.mlp[:, 2], axis=1)
            add(f"L{layer} mlp gate", ly_cfg.mlp[:, 0], mi)
            add(f"L{layer} up", ly_cfg.mlp[:, 1], mi)
    add("out", lst.reads, np.ones(len(lst.reads)))

    def norm(ms: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {k: v / np.trace(v) for k, v in ms.items() if np.trace(v) > 0}

    return norm(W), norm(R)


def joint_diagonalize(As: list[np.ndarray], *, sweeps: int = 200, gain: float = 1e-7) -> np.ndarray:
    """The orthogonal Q that makes every symmetric A_k as diagonal as possible at once (maximizing
    Σ_k Σ_i (Qᵀ A_k Q)_ii²), by cyclic Jacobi sweeps with each pair's angle in closed form. A pair
    is rotated only when that raises the objective by more than `gain`, so slots that are already
    jointly diagonal, or interchangeable, stay where they are."""
    A = np.ascontiguousarray(np.moveaxis(np.array(As, dtype=np.float64), 0, -1))   # [d, d, K]
    Q = np.eye(A.shape[0])
    _jacobi(A, Q, sweeps, gain)
    return Q


@numba.njit(cache=True)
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
    return (Q * (np.array(list(mats.values())) @ Q)).sum(1).T


def _order(Q: np.ndarray, Z: np.ndarray, W: dict[str, np.ndarray]) -> np.ndarray:
    """Slots ordered by their first writer (the earliest writer group holding at least a tenth of
    the slot's writer shares), then by the residual's energy along them, and each signed so the
    residual's mean (or, if that is ~0, its skew) along it is positive."""
    S = _shares(Q, W)
    S = S / np.maximum(S.sum(1, keepdims=True), 1e-300)
    first = np.array([np.flatnonzero(row >= 0.1)[0] if (row >= 0.1).any() else row.argmax() for row in S])
    Y = Z @ Q
    perm = np.lexsort((-(Y ** 2).mean(0), first))
    Y = Y[:, perm]
    m, sk = Y.mean(0), ((Y - Y.mean(0)) ** 3).mean(0)
    sign = np.where(np.abs(m) > 1e-3, np.sign(m), np.sign(sk))
    return Q[:, perm] * np.where(sign == 0, 1.0, sign)


def canonical_frame(lst: Listing, x: torch.Tensor) -> np.ndarray:
    """The rotation whose slots make every writer's write energy and every reader's read matrix as
    diagonal as possible at once, ordered by first writer, then by the residual's energy, and
    signed so the residual's mean (or skew) along each is positive."""
    run = interpret(lst, x)
    W, R = channel_matrices(lst, run)
    return _order(joint_diagonalize([*W.values(), *R.values()]), _sites(lst, run), W)


def slot_map(lst: Listing, x: torch.Tensor) -> tuple[list[str], int, np.ndarray]:
    """For each of the listing's own slots, each writer's and reader's share there: (names,
    number of writers, shares [d, K]); each column sums to 1 over the slots."""
    W, R = channel_matrices(lst, interpret(lst, x))
    return [*W, *R], len(W), _shares(np.eye(lst.d), {**W, **R})


def slot_comments(lst: Listing, x: torch.Tensor, *, floor: float | None = None, top: int = 4) -> str:
    """A comment line per slot naming the writers (w) and readers (r) with the most of their energy
    or read there, each at least `floor` (default min(0.1, 4/d)) of its whole."""
    names, n_w, M = slot_map(lst, x)
    floor = min(0.1, 4 / lst.d) if floor is None else floor
    lines = []
    for i, row in enumerate(M):
        best = [k for k in np.argsort(-row, kind="stable") if row[k] >= floor]
        say = [" ".join(f"{names[k]} {row[k]:.2f}" for k in ks[:top]) or "-"
               for ks in ([k for k in best if k < n_w], [k for k in best if k >= n_w])]
        lines.append(f"; (d {i})  w: {say[0]}  r: {say[1]}")
    return "\n".join(lines) + "\n"


def disassembly(model, *, n_samples: int = 4096) -> str:
    """A model's etaoin source, in the canonical frame with each slot commented (what
    `tga-algzoo disasm` writes)."""
    x = inputs(model.cfg, n_samples)
    lst = disassemble(model, x=x)
    return slot_comments(lst, x) + format_listing(lst)
