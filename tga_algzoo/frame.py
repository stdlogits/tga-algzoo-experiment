"""The canonical frame for L listings, and what each slot is for (docs/L.md, "The frame").

The residual can be written in any orthonormal frame (every read and write rotated alike), so the
disassembler picks one by structure. Every writer group (the constant, the token or value,
position, each layer's attention and MLP) has a write energy matrix, and every reader group (each
layer's q, k, OV gate, v, MLP gate and up reads, and the readout) a read matrix. The canonical
frame is the rotation that makes all of them as diagonal as possible at once (Jacobi joint
diagonalization, after Cardoso and Souloumiac), so each slot is, as far as one rotation allows, a
line between a few writers and readers. `slot_comments` says, for each slot, which writers and
readers hold the most of their energy or read there.

Energies and read weights come from running the listing on inputs x, which makes them invariant
to unit scale. A frame Q is in the listing's own slot coordinates: pass it to `asm.reframe`, or to
`asm.disassemble` of the model the listing was disassembled from in the model's own coordinates.
"""

from __future__ import annotations

import numpy as np
import torch

from .asm import EPS, Listing, Run, interpret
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


def _sign(Q: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Each slot signed so the residual's mean (or, if that is ~0, its skew) along it is positive."""
    Y = Z @ Q
    m, sk = Y.mean(0), ((Y - Y.mean(0)) ** 3).mean(0)
    sign = np.where(np.abs(m) > 1e-3, np.sign(m), np.sign(sk))
    return Q * np.where(sign == 0, 1.0, sign)


def channel_matrices(lst: Listing, run: Run) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Writers' and readers' d × d matrices, each normalized to trace 1.

    Writers: the constant (the embedding's mean, rank 1), the token or value and position
    (centered), each layer's attention and MLP (second moment of its total write). Readers: each
    layer's q, k, OV gate, v, MLP gate and up reads, and the readout, as Σ imp² v̂ v̂ᵀ over unit-length
    read vectors, weighted by the unit's importance: the RMS of a QK channel's score term, or of an
    OV or MLP unit's activation times its write's norm (unit-scale invariant); readout rows weigh 1."""
    d, D = lst.d, lst.head_dim
    W: dict[str, np.ndarray] = {}
    R: dict[str, np.ndarray] = {}
    emb = sum(run.writes[s] for s in ("token", "x", "pos") if s in run.writes).reshape(-1, d)
    m = emb.mean(0).numpy()
    W["one"] = np.outer(m, m)
    for s in ("token", "x", "pos"):
        if s in run.writes:
            w = run.writes[s][0] if s == "pos" else run.writes[s].reshape(-1, d)
            w = (w - w.mean(0)).numpy()
            W[s] = w.T @ w / len(w)
    for layer in range(lst.n_layers):
        for kind, name in (("OV", "attn"), ("MLP", "mlp")):
            ws = [w for n, w in run.writes.items() if n.startswith(f"L{layer} {kind} ")]
            if ws:
                w = sum(ws).reshape(-1, d).numpy()
                W[f"L{layer} {name}"] = w.T @ w / len(w)

    def rms(t: torch.Tensor) -> float:
        return t.pow(2).mean().sqrt().item()

    def add(name: str, vecs: np.ndarray, imps: np.ndarray) -> None:
        V = np.asarray(vecs, dtype=np.float64).reshape(-1, d)
        n = np.linalg.norm(V, axis=1)
        ok = n > 0
        V = V[ok] / n[ok, None] * np.asarray(imps, dtype=np.float64)[ok, None]
        if len(V):
            R[name] = V.T @ V

    for layer in range(lst.n_layers):
        qi = np.array([rms(run.units[f"L{layer} QK {h}.{c}"]) for h in range(lst.heads) for c in range(D)])
        oi = np.array([rms(run.units[f"L{layer} OV {h}.{c}"]) * np.linalg.norm(lst.ov[layer, h, c, 2])
                       for h in range(lst.heads) for c in range(D)])
        add(f"L{layer} q", lst.qk[layer, :, :, 0], qi)
        add(f"L{layer} k", lst.qk[layer, :, :, 1], qi)
        add(f"L{layer} gate", lst.ov[layer, :, :, 0], oi)
        add(f"L{layer} v", lst.ov[layer, :, :, 1], oi)
        if lst.mlp_dim:
            mi = np.array([rms(run.units[f"L{layer} MLP {u}"]) * np.linalg.norm(lst.mlp[layer, u, 2])
                           for u in range(lst.mlp_dim)])
            add(f"L{layer} mlp gate", lst.mlp[layer, :, 0], mi)
            add(f"L{layer} up", lst.mlp[layer, :, 1], mi)
    add("out", lst.reads, np.ones(len(lst.reads)))

    def norm(ms: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {k: v / np.trace(v) for k, v in ms.items() if np.trace(v) > 0}

    return norm(W), norm(R)


def joint_diagonalize(As: list[np.ndarray], *, sweeps: int = 200, gain: float = 1e-7) -> np.ndarray:
    """The orthogonal Q that makes every symmetric A_k as diagonal as possible at once (maximizing
    Σ_k Σ_i (Qᵀ A_k Q)_ii²), by Jacobi sweeps with each pair's angle in closed form. A pair is
    rotated only when that raises the objective by more than `gain`, so slots that are already
    jointly diagonal, or interchangeable, stay where they are."""
    A = np.array(As, dtype=np.float64)                    # [K, d, d]
    d = A.shape[1]
    Q = np.eye(d)
    for _ in range(sweeps):
        rotated = False
        for p in range(d - 1):
            for q in range(p + 1, d):
                h = np.stack([A[:, p, p] - A[:, q, q], 2 * A[:, p, q]])   # [2, K]
                G = h @ h.T
                lam, U = np.linalg.eigh(G)
                if (lam[-1] - G[0, 0]) / 2 <= gain:       # the pair's best rotation gains this much
                    continue
                x, y = U[:, -1]
                if x < 0:
                    x, y = -x, -y
                r = np.hypot(x, y)
                c, s = np.sqrt((x + r) / (2 * r)), y / np.sqrt(2 * r * (x + r))
                rotated = True
                for M in (A.transpose(0, 2, 1), A):        # columns, then rows, of every A_k
                    mp, mq = M[:, p].copy(), M[:, q].copy()
                    M[:, p], M[:, q] = c * mp + s * mq, -s * mp + c * mq
                qp, qq = Q[:, p].copy(), Q[:, q].copy()
                Q[:, p], Q[:, q] = c * qp + s * qq, -s * qp + c * qq
        if not rotated:
            break
    return Q


def _shares(Q: np.ndarray, mats: dict[str, np.ndarray]) -> np.ndarray:
    """[d, K]: each (trace-1) matrix's share on each slot of Q."""
    return np.stack([np.einsum("ji,jk,ki->i", Q, A, Q) for A in mats.values()], 1)


def _order(Q: np.ndarray, Z: np.ndarray, W: dict[str, np.ndarray]) -> np.ndarray:
    """Slots ordered by their first writer (the earliest writer group holding at least a tenth of
    the slot's writer shares), then by the residual's energy along them; then signed."""
    S = _shares(Q, W)
    S = S / np.maximum(S.sum(1, keepdims=True), 1e-300)
    first = np.array([np.flatnonzero(row >= 0.1)[0] if (row >= 0.1).any() else row.argmax() for row in S])
    Q = Q[:, np.lexsort((-((Z @ Q) ** 2).mean(0), first))]
    return _sign(Q, Z)


def canonical_frame(lst: Listing, x: torch.Tensor) -> np.ndarray:
    """The rotation whose slots make every writer's write energy and every reader's read matrix as
    diagonal as possible at once, ordered by first writer, then by the residual's energy, and
    signed so the residual's mean (or skew) along each is positive. Its columns are the slots, in
    lst's slot coordinates."""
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
