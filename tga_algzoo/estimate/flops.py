"""Honest FLOP accounting for Monte Carlo forward passes and deductive mechanistic estimators."""

from __future__ import annotations

from dataclasses import dataclass

from ..etaoin import asm


@dataclass
class FlopCounter:
    """Explicit FLOP accumulator (1 MAC = 2 FLOPs, plus nonlinear/elemwise ops)."""

    total: int = 0

    def add(self, n: int) -> None:
        self.total += int(n)

    def matmul(self, m: int, k: int, n: int, batch: int = 1) -> None:
        """Count FLOPs for `[batch, m, k] @ [k, n]` (2*m*k*n*batch)."""
        self.total += int(2 * batch * m * k * n)

    def elem(self, n: int, cost_per_elem: int = 1) -> None:
        """Count elementwise ops (e.g., 1 for add/mul, 4 for SiLU/exp/sigmoid)."""
        self.total += int(n * cost_per_elem)


def listing_forward_flops(lst: asm.Listing, *, active_only: bool = False) -> int:
    """Exact FLOP count for one forward pass (B=1) of an `etaoin.Listing`.

    Uses standard 2 FLOPs/MAC plus elementwise nonlinearities (`SiLU`, `sigmoid`, `RMSNorm`,
    `softmax`), matching ARC's white-box estimation FLOP conventions. When `active_only=False`
    (default), counts dense forward-pass FLOPs of the architecture (what standard MC executes).
    """
    T, d = lst.n, lst.d
    fc = FlopCounter()

    # Input embedding: val * x + bias (+ pos)
    if lst.vocab is None:
        fc.elem(T * d, 2)
    if lst.pos_embed:
        fc.elem(T * d, 1)

    for l, ly in enumerate(lst.layers):
        H, D = ly.heads, ly.head_dim
        HD = H * D
        is_last = lst.readout == "last" and l == lst.n_layers - 1
        Tq = 1 if is_last else T

        # Block AttnRes router for attn
        if ly.attn_router is not None:
            n_src = int(ly.attn_router[1].shape[0])
            fc.matmul(Tq, d, n_src)
            fc.elem(Tq * n_src * d, 2)

        # Pre-attn RMSNorm
        fc.elem(T * d, 3)

        if ly.mixer == "bgdn":
            K = int(ly.q_conv.shape[-1]) if ly.q_conv is not None else 1
            if active_only:
                q_n = int((abs(ly.q).max(axis=-1) > 1e-6).sum())
                k_n = int((abs(ly.k).max(axis=-1) > 1e-6).sum())
                ov_n = int((abs(ly.ov[:, :, 2]).max(axis=-1) > 1e-6).sum())
                h_n = int((abs(ly.ov[:, :, 2]).max(axis=(-1, -2)) > 1e-6).sum())
            else:
                q_n = k_n = ov_n = HD
                h_n = H
            # W_q, W_k, W_v, W_g
            fc.matmul(T, d, q_n + k_n + 2 * ov_n)
            # depthwise causal conv on q, k, v
            fc.elem(T * (q_n + k_n + ov_n) * K, 2)
            # SiLU + L2 norm on q, k, v
            fc.elem(T * (q_n + k_n + ov_n), 5)
            # alpha, beta projections + softplus/sigmoid
            fc.matmul(T, d, 2 * h_n)
            fc.elem(T * 2 * h_n, 5)
            # B_h routing on q
            fc.matmul(T, D, D, batch=h_n)
            # Delta-rule recurrence: S@k (2D^2), outer (2D^2), scale (D^2), S@q (2D^2)
            fc.elem(T * h_n * D * D, 7)
            # output_norm + sigmoid gate + mul
            fc.elem(T * ov_n, 6)
            # W_o
            fc.matmul(T, ov_n, d)
        else:  # btga
            if active_only:
                q_n = int((abs(ly.q).max(axis=-1) > 1e-6).sum())
                k_n = int((abs(ly.k).max(axis=-1) > 1e-6).sum())
                ov_n = int((abs(ly.ov[:, :, 2]).max(axis=-1) > 1e-6).sum())
                h_n = int((abs(ly.ov[:, :, 2]).max(axis=(-1, -2)) > 1e-6).sum())
            else:
                q_n = k_n = ov_n = HD
                h_n = H
            # W_q (Tq), W_k (T), W_v (T), W_g (Tq)
            fc.matmul(Tq, d, q_n + ov_n)
            fc.matmul(T, d, k_n + ov_n)
            # SiLU + RMSNorm on q, k
            fc.elem((Tq * q_n + T * k_n), 5)
            # B_h routing on q
            fc.matmul(Tq, D, D, batch=h_n)
            # QK^T + softmax + AV
            fc.matmul(Tq, D, T, batch=h_n)
            fc.elem(h_n * Tq * T, 4)
            fc.matmul(Tq, T, D, batch=h_n)
            # sigmoid gate + mul + W_o
            fc.elem(Tq * ov_n, 5)
            fc.matmul(Tq, ov_n, d)

        # Residual add
        fc.elem(Tq * d, 1)

        # MLP
        M = int(ly.mlp.shape[0])
        if M > 0:
            Tm = Tq if is_last else T
            if ly.mlp_router is not None:
                n_src = int(ly.mlp_router[1].shape[0])
                fc.matmul(Tm, d, n_src)
                fc.elem(Tm * n_src * d, 2)
            M_eff = int((abs(ly.mlp[:, 2]).max(axis=-1) > 1e-6).sum()) if active_only else M
            if M_eff > 0:
                # Pre-MLP RMSNorm + gate/up + SiLU*up + down + resid add
                fc.elem(Tm * d, 3)
                fc.matmul(Tm, d, 2 * M_eff)
                fc.elem(Tm * M_eff, 5)
                fc.matmul(Tm, M_eff, d)
                fc.elem(Tm * d, 1)

    # Readout router + final RMSNorm + W_U
    Tr = 1 if lst.readout == "last" else T
    if lst.readout_router is not None:
        n_src = int(lst.readout_router[1].shape[0])
        fc.matmul(Tr, d, n_src)
        fc.elem(Tr * n_src * d, 2)
    fc.elem(Tr * d, 3)
    fc.matmul(Tr, d, lst.out)
    return fc.total
