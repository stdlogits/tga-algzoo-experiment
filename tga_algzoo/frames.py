"""Frames for L listings: the orthonormal basis of the residual a listing is written in, and what
each slot is for (docs/L.md, "Gauges and the frame").

- `writer_frame`: a block per writer (the constant, the token or value, position, then each
  layer's attention and MLP), each holding what the earlier blocks don't; quartimax axes inside.
- `quartimax_frame`: one block; every read and write vector concentrated in as few slots as
  possible.
- `joint_frame`: one block; the rotation that makes every writer's write energy and every reader's
  read matrix as diagonal as possible at once (Jacobi joint diagonalization, after Cardoso and
  Souloumiac), so each slot is, as far as one rotation allows, a line between few writers and
  readers.
- `slot_map` and `slot_comments`: for each slot, the share of each writer's write energy and of
  each reader's read matrix that sits on it, as comment lines for the top of a listing.

A frame's Q is in the listing's own slot coordinates: pass it to `asm.reframe`, or to
`asm.disassemble` of the model the listing was disassembled from in the model's own coordinates.
Energies and read weights come from running the listing on inputs x, which makes them invariant to
unit scale.
"""

from __future__ import annotations

import numpy as np
import torch

from .asm import EPS, Frame, Listing, Run, interpret


def _vectors(lst: Listing) -> np.ndarray:
    """Every read and write vector of a listing, as rows of length d (zero rows left out)."""
    d = lst.d
    V = np.concatenate([a.reshape(-1, d) for a in (lst.embed, lst.pos, lst.qk, lst.ov, lst.mlp, lst.reads)])
    V = V.astype(np.float64)
    return V[np.linalg.norm(V, axis=1) > 0]


def _quartimax(V: np.ndarray, w: np.ndarray, iters: int = 1000) -> np.ndarray:
    """The rotation R that concentrates the unit rows of V in few columns: R maximizes
    Σ_i w_i Σ_j (V R)_ij⁴, by the orthomax SVD iteration from the identity."""
    R, last = np.eye(V.shape[1]), 0.0
    for _ in range(iters):
        U, s, Wt = np.linalg.svd(V.T @ (w[:, None] * (V @ R) ** 3))
        R = U @ Wt
        if s.sum() - last <= 1e-9 * s.sum():
            break
        last = s.sum()
    return R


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


def _writer_groups(lst: Listing, run: Run) -> list[tuple[str, np.ndarray]]:
    """What each writer adds to the residual, in the order the residual meets it, as samples
    [N, d]: the constant (the embedding's mean), the token or value, position, then each layer's
    attention and MLP writes, each centered."""
    d = lst.d
    emb = sum(run.writes[s] for s in ("token", "x", "pos") if s in run.writes).reshape(-1, d).numpy()
    groups = [("one", emb.mean(0, keepdims=True))]
    for s in ("token", "x", "pos"):
        if s in run.writes:
            w = run.writes[s][0] if s == "pos" else run.writes[s].reshape(-1, d)   # position: the same in every input
            groups.append((s, (w - w.mean(0)).numpy()))
    for layer in range(lst.n_layers):
        for kind, name in (("OV", "attn"), ("MLP", "mlp")):
            ws = [w for n, w in run.writes.items() if n.startswith(f"L{layer} {kind} ")]
            if ws:
                w = sum(ws).reshape(-1, d).numpy()
                groups.append((f"L{layer} {name}", w - w.mean(0)))
    return groups


def writer_frame(lst: Listing, x: torch.Tensor, *, rel: float = 1e-3) -> tuple[Frame, list[str]]:
    """A frame with a block per writer, in the order the residual meets them: the constant, the
    token or value, position, then each layer's attention and MLP. A writer's block is the part of
    its write the earlier blocks don't hold (directions carrying more than `rel` of its energy);
    what no writer claims is a last block. Inside each block the axes concentrate every read and
    write vector in few slots (quartimax, each vector weighted by its share in the block), ordered
    by the writer's energy and signed so the residual's mean (or skew) along each is positive.
    The names say which writer opened each block."""
    d = lst.d
    run = interpret(lst, x)
    Z = _sites(lst, run)
    V = _vectors(lst)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    P = np.eye(d)                                   # projector onto what no block holds yet
    cols, blocks, names = [], [], []

    def add(B: np.ndarray, samples: np.ndarray, name: str) -> None:
        nonlocal P
        Vb = V @ B
        share = (Vb**2).sum(1)
        keep = share > 1e-6
        if B.shape[1] > 1 and keep.any():
            B = B @ _quartimax(Vb[keep] / np.sqrt(share[keep, None]), share[keep])
        B = B[:, np.argsort(-((samples @ B) ** 2).mean(0), kind="stable")]
        cols.append(_sign(B, Z))
        blocks.append(B.shape[1])
        names.append(name)
        P = P - B @ B.T

    for name, g in _writer_groups(lst, run):
        energy = float((g**2).sum(1).mean())
        if sum(blocks) == d or energy == 0:
            continue
        lam, U = np.linalg.eigh((g @ P).T @ (g @ P) / len(g))
        k = min(int((lam > rel * energy).sum()), d - sum(blocks))
        if k:
            add(U[:, np.argsort(-lam)[:k]], g, name)
    if sum(blocks) < d:
        lam, U = np.linalg.eigh(P)
        add(U[:, lam > 0.5], Z, "rest")
    return Frame(np.concatenate(cols, 1), blocks), names


def block_comment(names: list[str]) -> str:
    """A comment line naming the writer that opened each block, for the top of a listing."""
    say = {"one": "the constant", "token": "token", "x": "value", "pos": "position", "rest": "no writer"}
    return "; blocks by first writer: " + ", ".join(f"(d {b}) {say.get(n, n)}" for b, n in enumerate(names)) + "\n"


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


def joint_diagonalize(As: list[np.ndarray], *, sweeps: int = 100, tol: float = 1e-8) -> np.ndarray:
    """The orthogonal Q that makes every symmetric A_k as diagonal as possible at once (maximizing
    Σ_k Σ_i (Qᵀ A_k Q)_ii²), by Jacobi sweeps with each pair's angle in closed form."""
    A = np.array(As, dtype=np.float64)                    # [K, d, d]
    d = A.shape[1]
    Q = np.eye(d)
    for _ in range(sweeps):
        moved = 0.0
        for p in range(d - 1):
            for q in range(p + 1, d):
                h = np.stack([A[:, p, p] - A[:, q, q], 2 * A[:, p, q]])   # [2, K]
                x, y = np.linalg.eigh(h @ h.T)[1][:, -1]
                if x < 0:
                    x, y = -x, -y
                r = np.hypot(x, y)
                if r == 0:
                    continue
                c, s = np.sqrt((x + r) / (2 * r)), y / np.sqrt(2 * r * (x + r))
                if abs(s) < 1e-12:
                    continue
                moved = max(moved, abs(s))
                for M in (A.transpose(0, 2, 1), A):        # columns, then rows, of every A_k
                    mp, mq = M[:, p].copy(), M[:, q].copy()
                    M[:, p], M[:, q] = c * mp + s * mq, -s * mp + c * mq
                qp, qq = Q[:, p].copy(), Q[:, q].copy()
                Q[:, p], Q[:, q] = c * qp + s * qq, -s * qp + c * qq
        if moved < tol:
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


def quartimax_frame(lst: Listing, x: torch.Tensor) -> Frame:
    """One block whose slots concentrate every read and write vector (at unit length) in as few
    slots as possible, ordered by first writer and signed by the residual's mean."""
    run = interpret(lst, x)
    V = _vectors(lst)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    W, _ = channel_matrices(lst, run)
    return Frame(_order(_quartimax(V, np.ones(len(V)), iters=3000), _sites(lst, run), W), [lst.d])


def joint_frame(lst: Listing, x: torch.Tensor) -> Frame:
    """One block whose slots make every writer's write energy and every reader's read matrix as
    diagonal as possible at once, ordered by first writer and signed by the residual's mean."""
    run = interpret(lst, x)
    W, R = channel_matrices(lst, run)
    return Frame(_order(joint_diagonalize([*W.values(), *R.values()]), _sites(lst, run), W), [lst.d])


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
    lines, i = [], 0
    for b, size in enumerate(lst.blocks):
        for j in range(size):
            row = M[i]
            best = [k for k in np.argsort(-row, kind="stable") if row[k] >= floor]
            say = [" ".join(f"{names[k]} {row[k]:.2f}" for k in ks[:top]) or "-"
                   for ks in ([k for k in best if k < n_w], [k for k in best if k >= n_w])]
            lines.append(f"; (d {b} {j})  w: {say[0]}  r: {say[1]}")
            i += 1
    return "\n".join(lines) + "\n"
