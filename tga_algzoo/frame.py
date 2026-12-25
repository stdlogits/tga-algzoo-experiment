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

try:
    import triton as _triton
    import triton.language as _tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _triton = None
    _tl = None
    _HAS_TRITON = False

from .asm import EPS, Listing, PreparedListing, Run, disassemble, format_listing, interpret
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
    prepared: PreparedListing | None = None,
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
        scores = relp_attribution(lst, x, scalar=(lst.out == 1), dtype=dtype, device=device, prepared=prepared)
    use_relp = scores is not None and any(
        float(scores[k].sum()) > 0.0 for k in ("q", "k", "ov", "mlp", "alpha", "beta")
    )

    eff_dev = (
        torch.device(device)
        if device is not None
        else (
            prepared.device
            if prepared is not None
            else (next(iter(run.resid.values())).device if run.resid else torch.device("cpu"))
        )
    )
    use_gpu_cm = eff_dev.type == "cuda"

    if use_gpu_cm:
        vt_dt = torch.float32 if d >= 128 else torch.float64
        W_g: dict[str, torch.Tensor] = {}
        R_g: dict[str, torch.Tensor] = {}
        emb = sum(run.writes[s] for s in ("token", "x", "bias", "pos") if s in run.writes).reshape(-1, d).to(device=eff_dev, dtype=vt_dt)
        m_t = emb.mean(0)
        W_g["one"] = torch.outer(m_t, m_t)
        for s in ("token", "x", "pos"):
            if s in run.writes:
                w = (run.writes[s][0] if s == "pos" else run.writes[s].reshape(-1, d)).to(device=eff_dev, dtype=vt_dt)
                w = w - w.mean(0)
                W_g[s] = (w.T @ w) / float(len(w))

        def add_mat_gpu(dst: dict[str, torch.Tensor], name: str, vecs: np.ndarray | torch.Tensor, imps: np.ndarray) -> None:
            V_t = (
                vecs.to(device=eff_dev, dtype=vt_dt).reshape(-1, d)
                if isinstance(vecs, torch.Tensor)
                else torch.as_tensor(np.ascontiguousarray(vecs), dtype=vt_dt, device=eff_dev).reshape(-1, d)
            )
            imp_t = torch.as_tensor(np.ascontiguousarray(imps), dtype=vt_dt, device=eff_dev).reshape(-1)
            n_t = torch.linalg.vector_norm(V_t, dim=1)
            ok = (n_t > 0) & (imp_t > 0) & torch.isfinite(imp_t) & torch.isfinite(n_t)
            imp_clean = torch.where(ok, imp_t, torch.zeros_like(imp_t))
            imp_max = imp_clean.amax()
            scale = torch.where(
                ok & (imp_max > 0),
                (imp_clean / imp_max.clamp_min(1e-30)) / n_t.clamp_min(1e-30),
                torch.zeros_like(imp_t),
            )
            V_w = V_t * scale.unsqueeze(1)
            dst[name] = V_w.T @ V_w

        if use_relp:
            assert scores is not None
            for layer, ly_cfg in enumerate(lst.layers):
                lH, lD = ly_cfg.heads, ly_cfg.head_dim
                add_mat_gpu(W_g, f"L{layer} {ly_cfg.mixer}", ly_cfg.ov[:, :, 2], scores["ov"][layer, :lH, :lD])
                if lst.mlp_dim:
                    add_mat_gpu(W_g, f"L{layer} mlp", ly_cfg.mlp[:, 2], scores["mlp"][layer])

                add_mat_gpu(R_g, f"L{layer} q", ly_cfg.q, scores["q"][layer, :lH, :lD])
                add_mat_gpu(R_g, f"L{layer} k", ly_cfg.k, scores["k"][layer, :lH, :lD])
                if ly_cfg.mixer == "bgdn":
                    add_mat_gpu(R_g, f"L{layer} alpha", ly_cfg.a_read, scores["alpha"][layer, :lH])
                    add_mat_gpu(R_g, f"L{layer} beta", ly_cfg.b_read, scores["beta"][layer, :lH])
                add_mat_gpu(R_g, f"L{layer} gate", ly_cfg.ov[:, :, 0], scores["ov"][layer, :lH, :lD])
                add_mat_gpu(R_g, f"L{layer} v", ly_cfg.ov[:, :, 1], scores["ov"][layer, :lH, :lD])
                if lst.mlp_dim:
                    add_mat_gpu(R_g, f"L{layer} mlp gate", ly_cfg.mlp[:, 0], scores["mlp"][layer])
                    add_mat_gpu(R_g, f"L{layer} up", ly_cfg.mlp[:, 1], scores["mlp"][layer])
        else:
            def rms_g(act: torch.Tensor) -> np.ndarray:
                return _np64(act.pow(2).reshape(-1, act.shape[-1]).mean(0).sqrt())

            def rms_hd_g(act: torch.Tensor) -> np.ndarray:
                return _np64(act.pow(2).reshape(-1, act.shape[-2] * act.shape[-1]).mean(0).sqrt())

            for layer, (ly_cfg, ly) in enumerate(zip(lst.layers, run.layers)):
                if "attn write" in ly:
                    w = ly["attn write"].reshape(-1, d).to(device=eff_dev, dtype=vt_dt)
                    W_g[f"L{layer} {ly_cfg.mixer}"] = (w.T @ w) / float(len(w))
                if "mlp write" in ly:
                    w = ly["mlp write"].reshape(-1, d).to(device=eff_dev, dtype=vt_dt)
                    W_g[f"L{layer} mlp"] = (w.T @ w) / float(len(w))

                q, k = ly["q"], ly["k"]
                B_row_norm = np.linalg.norm(ly_cfg.B.astype(np.float64), axis=2).reshape(-1)
                B_col_norm = np.linalg.norm(ly_cfg.B.astype(np.float64), axis=1).reshape(-1)
                qi = rms_hd_g(q) * B_row_norm
                ki = rms_hd_g(k) * (np.maximum(B_col_norm, 1.0) if ly_cfg.mixer == "bgdn" else B_col_norm)
                oi = rms_g(ly["ov"]) * np.linalg.norm(ly_cfg.ov[:, :, 2].reshape(-1, d), axis=1)
                add_mat_gpu(R_g, f"L{layer} q", ly_cfg.q, qi)
                add_mat_gpu(R_g, f"L{layer} k", ly_cfg.k, ki)
                if ly_cfg.mixer == "bgdn":
                    ai = _np64(ly["alpha"].reshape(-1, ly_cfg.heads).std(0))
                    bi = _np64(ly["beta"].reshape(-1, ly_cfg.heads).std(0))
                    add_mat_gpu(R_g, f"L{layer} alpha", ly_cfg.a_read, ai)
                    add_mat_gpu(R_g, f"L{layer} beta", ly_cfg.b_read, bi)
                add_mat_gpu(R_g, f"L{layer} gate", ly_cfg.ov[:, :, 0], oi)
                add_mat_gpu(R_g, f"L{layer} v", ly_cfg.ov[:, :, 1], oi)
                if lst.mlp_dim:
                    mi = rms_g(ly["mlp"]) * np.linalg.norm(ly_cfg.mlp[:, 2], axis=1)
                    add_mat_gpu(R_g, f"L{layer} mlp gate", ly_cfg.mlp[:, 0], mi)
                    add_mat_gpu(R_g, f"L{layer} up", ly_cfg.mlp[:, 1], mi)

        reads_src = prepared.reads if (prepared is not None and prepared.reads.device == eff_dev) else lst.reads
        add_mat_gpu(R_g, "out", reads_src, np.ones(len(lst.reads), dtype=np.float32))

        w_keys = list(W_g.keys())
        r_keys = list(R_g.keys())
        all_t = [*W_g.values(), *R_g.values()]
        if not all_t:
            return {}, {}
        stacked = torch.stack(all_t, dim=0)  # [K_tot, d, d]
        traces = stacked.diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # [K_tot]
        finite_m = torch.isfinite(traces) & (traces > 0.0) & torch.isfinite(stacked).all(dim=(-2, -1))
        normed = stacked / traces.clamp_min(1e-30).view(-1, 1, 1)
        normed_np = normed.to(torch.float64).cpu().numpy()
        valid_np = finite_m.cpu().numpy()
        W_out = {k: normed_np[i] for i, k in enumerate(w_keys) if valid_np[i]}
        n_w = len(w_keys)
        R_out = {k: normed_np[n_w + i] for i, k in enumerate(r_keys) if valid_np[n_w + i]}
        return W_out, R_out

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
            lH, lD = ly_cfg.heads, ly_cfg.head_dim
            add_mat(W, f"L{layer} {ly_cfg.mixer}", ly_cfg.ov[:, :, 2], scores["ov"][layer, :lH, :lD])
            if lst.mlp_dim:
                add_mat(W, f"L{layer} mlp", ly_cfg.mlp[:, 2], scores["mlp"][layer])

            add_mat(R, f"L{layer} q", ly_cfg.q, scores["q"][layer, :lH, :lD])
            add_mat(R, f"L{layer} k", ly_cfg.k, scores["k"][layer, :lH, :lD])
            if ly_cfg.mixer == "bgdn":
                add_mat(R, f"L{layer} alpha", ly_cfg.a_read, scores["alpha"][layer, :lH])
                add_mat(R, f"L{layer} beta", ly_cfg.b_read, scores["beta"][layer, :lH])
            add_mat(R, f"L{layer} gate", ly_cfg.ov[:, :, 0], scores["ov"][layer, :lH, :lD])
            add_mat(R, f"L{layer} v", ly_cfg.ov[:, :, 1], scores["ov"][layer, :lH, :lD])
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
                ai = _np64(ly["alpha"].reshape(-1, ly_cfg.heads).std(0))
                bi = _np64(ly["beta"].reshape(-1, ly_cfg.heads).std(0))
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


def _jacobi_numpy_rr(A: np.ndarray, Q: np.ndarray, sweeps: int, gain: float) -> None:
    """Vectorized round-robin tournament Jacobi fallback for large d when numba is unavailable."""
    d = A.shape[0]
    n_even = d if (d & 1) == 0 else d + 1
    half = n_even // 2
    ring = np.arange(n_even, dtype=np.int64)
    for _ in range(sweeps):
        any_rot = False
        for _rnd in range(n_even - 1):
            p = ring[:half]
            q = ring[n_even - 1 : half - 1 : -1]
            valid = (p < d) & (q < d)
            p, q = p[valid], q[valid]
            h0 = A[p, p] - A[q, q]
            h1 = 2.0 * A[p, q]
            g00 = np.einsum("pk,pk->p", h0, h0)
            g01 = np.einsum("pk,pk->p", h0, h1)
            g11 = np.einsum("pk,pk->p", h1, h1)
            t = (g00 - g11) * 0.5
            rho = np.hypot(t, g01)
            rot = (rho - t) * 0.5 > gain
            if rot.any():
                any_rot = True
                pa, qa = p[rot], q[rot]
                ta, ga, ra = t[rot], g01[rot], rho[rot]
                x = np.where(ta >= 0.0, ra + ta, np.where(ga >= 0.0, ga, -ga))
                y = np.where(ta >= 0.0, ga, np.where(ga >= 0.0, ra - ta, ta - ra))
                r = np.hypot(x, y)
                c = np.sqrt((x + r) / (2.0 * r))
                s = y / np.sqrt(2.0 * r * (x + r))
                c3, s3 = c[:, None, None], s[:, None, None]
                ap, aq = A[pa].copy(), A[qa].copy()
                A[pa] = c3 * ap + s3 * aq
                A[qa] = -s3 * ap + c3 * aq
                c3c, s3c = c[None, :, None], s[None, :, None]
                ap, aq = A[:, pa].copy(), A[:, qa].copy()
                A[:, pa] = c3c * ap + s3c * aq
                A[:, qa] = -s3c * ap + c3c * aq
                qp, qq = Q[:, pa].copy(), Q[:, qa].copy()
                Q[:, pa] = c[None, :] * qp + s[None, :] * qq
                Q[:, qa] = -s[None, :] * qp + c[None, :] * qq
            last_v = ring[-1]
            ring[2:] = ring[1:-1]
            ring[1] = last_v
        if not any_rot:
            break


@torch.no_grad()
def _compress_k_cuda(As: list[np.ndarray], max_k: int = 32, *, dt: torch.dtype = torch.float32) -> torch.Tensor:
    """Upload `As` (`[K, d, d]`) to CUDA and compress `K > max_k` via top-`max_k` Gram eigenmodes.
    Returns `[d, d, K_eff]` symmetric tensor on CUDA."""
    dev = torch.device("cuda")
    M = torch.as_tensor(np.ascontiguousarray(np.array(As, dtype=np.float32 if dt == torch.float32 else np.float64)), dtype=dt, device=dev)
    K, d, _ = M.shape
    if K > max_k:
        M_flat = M.reshape(K, d * d)
        G = (M_flat @ M_flat.T).to(torch.float64)
        evals, evecs = torch.linalg.eigh(G)
        k_eff = min(max_k, int((evals > 0.0).sum().item()))
        if k_eff > 0:
            U_top = evecs[:, -k_eff:].to(dt)
            M = (U_top.T @ M_flat).reshape(k_eff, d, d)
            M = 0.5 * (M + M.transpose(-1, -2))
    return M.permute(1, 2, 0).contiguous()


def _compress_k_cpu(As: list[np.ndarray], max_k: int = 32) -> np.ndarray:
    """Compress `As` (`K > max_k`) via top-`max_k` Gram eigenmodes on CPU, returning `[d, d, K_eff]`."""
    M = np.array(As, dtype=np.float64)
    K, d, _ = M.shape
    if K > max_k:
        M_flat = M.reshape(K, d * d)
        G = M_flat @ M_flat.T
        evals, evecs = np.linalg.eigh(G)
        k_eff = min(max_k, int((evals > 0.0).sum()))
        if k_eff > 0:
            U_top = evecs[:, -k_eff:]
            M = (U_top.T @ M_flat).reshape(k_eff, d, d)
            M = 0.5 * (M + np.swapaxes(M, -1, -2))
    return np.ascontiguousarray(np.moveaxis(M, 0, -1))


if _HAS_TRITON:  # pragma: no cover (CUDA-only Triton kernels)

    @_triton.jit
    def _jacobi_angles_kernel(
        A_ptr,
        p_ptr,
        q_ptr,
        c_ptr,
        s_ptr,
        rot_flag_ptr,
        stride_row,
        K,
        gain,
        eps_r,
        BLOCK_K: _tl.constexpr,
    ):
        pid = _tl.program_id(0)
        p = _tl.load(p_ptr + pid).to(_tl.int64)
        q = _tl.load(q_ptr + pid).to(_tl.int64)
        ks = _tl.arange(0, BLOCK_K)
        kmask = ks < K
        app = _tl.load(A_ptr + p * stride_row + p * K + ks, mask=kmask, other=0.0)
        aqq = _tl.load(A_ptr + q * stride_row + q * K + ks, mask=kmask, other=0.0)
        apq = _tl.load(A_ptr + p * stride_row + q * K + ks, mask=kmask, other=0.0)
        h0 = app - aqq
        h1 = 2.0 * apq
        g00 = _tl.sum(h0 * h0, axis=0)
        g01 = _tl.sum(h0 * h1, axis=0)
        g11 = _tl.sum(h1 * h1, axis=0)
        t = (g00 - g11) * 0.5
        at = _tl.abs(t)
        ag = _tl.abs(g01)
        m = _tl.maximum(at, ag)
        m_safe = _tl.where(m > 0.0, m, 1.0)
        rt = t / m_safe
        rg = g01 / m_safe
        rho = _tl.where(m > 0.0, m * _tl.sqrt(rt * rt + rg * rg), 0.0)
        do_rot = (rho - t) * 0.5 > gain
        x = _tl.where(t >= 0.0, rho + t, _tl.where(g01 >= 0.0, g01, -g01))
        y = _tl.where(t >= 0.0, g01, _tl.where(g01 >= 0.0, rho - t, t - rho))
        ax = _tl.abs(x)
        ay = _tl.abs(y)
        mxy = _tl.maximum(ax, ay)
        mxy_safe = _tl.where(mxy > 0.0, mxy, 1.0)
        rx = x / mxy_safe
        ry = y / mxy_safe
        r = _tl.maximum(_tl.where(mxy > 0.0, mxy * _tl.sqrt(rx * rx + ry * ry), 0.0), eps_r)
        xp = _tl.maximum(x + r, eps_r)
        c_rot = _tl.sqrt(xp / (2.0 * r))
        s_rot = y / _tl.sqrt(2.0 * r * xp)
        c = _tl.where(do_rot, c_rot, 1.0)
        s = _tl.where(do_rot, s_rot, 0.0)
        _tl.store(c_ptr + pid, c)
        _tl.store(s_ptr + pid, s)
        _tl.store(rot_flag_ptr, _tl.full((), 1, _tl.int32), mask=do_rot)

    @_triton.jit
    def _jacobi_rotate_rows_kernel(
        A_ptr,
        p_ptr,
        q_ptr,
        c_ptr,
        s_ptr,
        N,
        BLOCK_N: _tl.constexpr,
    ):
        pid_p = _tl.program_id(0)
        s = _tl.load(s_ptr + pid_p)
        if s != 0.0:
            c = _tl.load(c_ptr + pid_p)
            p = _tl.load(p_ptr + pid_p).to(_tl.int64)
            q = _tl.load(q_ptr + pid_p).to(_tl.int64)
            pid_n = _tl.program_id(1)
            offs = pid_n * BLOCK_N + _tl.arange(0, BLOCK_N)
            mask = offs < N
            ap = _tl.load(A_ptr + p * N + offs, mask=mask)
            aq = _tl.load(A_ptr + q * N + offs, mask=mask)
            _tl.store(A_ptr + p * N + offs, c * ap + s * aq, mask=mask)
            _tl.store(A_ptr + q * N + offs, -s * ap + c * aq, mask=mask)

    @_triton.jit
    def _jacobi_rotate_cols_Q_kernel(
        A_ptr,
        QT_ptr,
        p_ptr,
        q_ptr,
        c_ptr,
        s_ptr,
        d,
        K,
        stride_row,
        BLOCK_I: _tl.constexpr,
        BLOCK_K: _tl.constexpr,
    ):
        pid_p = _tl.program_id(0)
        s = _tl.load(s_ptr + pid_p)
        if s != 0.0:
            c = _tl.load(c_ptr + pid_p)
            p = _tl.load(p_ptr + pid_p).to(_tl.int64)
            q = _tl.load(q_ptr + pid_p).to(_tl.int64)
            pid_i = _tl.program_id(1)
            is_ = pid_i * BLOCK_I + _tl.arange(0, BLOCK_I)
            imask = is_ < d
            ks = _tl.arange(0, BLOCK_K)
            kmask = ks < K
            mask2d = imask[:, None] & kmask[None, :]
            is64 = is_.to(_tl.int64)
            base_p = is64[:, None] * stride_row + p * K + ks[None, :]
            base_q = is64[:, None] * stride_row + q * K + ks[None, :]
            ap = _tl.load(A_ptr + base_p, mask=mask2d)
            aq = _tl.load(A_ptr + base_q, mask=mask2d)
            _tl.store(A_ptr + base_p, c * ap + s * aq, mask=mask2d)
            _tl.store(A_ptr + base_q, -s * ap + c * aq, mask=mask2d)
            qp = _tl.load(QT_ptr + p * d + is64, mask=imask)
            qq = _tl.load(QT_ptr + q * d + is64, mask=imask)
            _tl.store(QT_ptr + p * d + is64, c * qp + s * qq, mask=imask)
            _tl.store(QT_ptr + q * d + is64, -s * qp + c * qq, mask=imask)


@torch.no_grad()
def _jacobi_cuda(
    As: list[np.ndarray],
    sweeps: int,
    gain: float,
    *,
    fp32: bool = False,
    rel_tol: float = 0.0,
    max_k: int | None = None,
) -> np.ndarray:
    """Vectorized round-robin tournament Jacobi on CUDA (Triton fused kernels + optional CUDA
    graph capture for FP32 large `d`, with exact PyTorch fallback)."""
    dev = torch.device("cuda")
    dt = torch.float32 if fp32 else torch.float64
    eps_r = 1e-30 if fp32 else 1e-300
    if max_k is not None and len(As) > max_k:
        A = _compress_k_cuda(As, max_k=max_k, dt=dt)
    else:
        A = torch.as_tensor(
            np.ascontiguousarray(np.moveaxis(np.array(As, dtype=np.float32 if fp32 else np.float64), 0, -1)),
            dtype=dt,
            device=dev,
        )  # [d, d, K]
    d, _, K = A.shape
    n_even = d if (d & 1) == 0 else d + 1
    half = n_even // 2
    ring = list(range(n_even))
    # Precompute all round-robin pair schedules on GPU once
    round_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    idx_dt = torch.int32 if (fp32 and _HAS_TRITON) else torch.long
    for _ in range(n_even - 1):
        ps, qs = [], []
        for idx in range(half):
            a, b = ring[idx], ring[n_even - 1 - idx]
            if a < d and b < d:
                ps.append(a)
                qs.append(b)
        round_pairs.append((
            torch.tensor(ps, dtype=idx_dt, device=dev),
            torch.tensor(qs, dtype=idx_dt, device=dev),
        ))
        ring = [ring[0], ring[-1], *ring[1:-1]]

    prev_obj = A.diagonal(dim1=0, dim2=1).pow(2).sum() if rel_tol > 0.0 else None

    if dev.type == "cuda" and fp32 and _HAS_TRITON and K > 0:
        QT = torch.eye(d, dtype=dt, device=dev)
        max_p = max(int(p.numel()) for p, _ in round_pairs)
        c_buf = torch.empty(max_p, dtype=dt, device=dev)
        s_buf = torch.empty(max_p, dtype=dt, device=dev)
        rot_flag = torch.zeros(1, dtype=torch.int32, device=dev)
        BLOCK_K = max(16, int(_triton.next_power_of_2(K)))
        BLOCK_N = 256
        BLOCK_I = 16
        N_row = d * K
        grid_n = _triton.cdiv(N_row, BLOCK_N)
        grid_i = _triton.cdiv(d, BLOCK_I)

        def _run_triton_sweep() -> None:
            for p_t, q_t in round_pairs:
                P = int(p_t.numel())
                _jacobi_angles_kernel[(P,)](
                    A, p_t, q_t, c_buf, s_buf, rot_flag, N_row, K, float(gain), float(eps_r), BLOCK_K=BLOCK_K
                )
                _jacobi_rotate_rows_kernel[(P, grid_n)](
                    A, p_t, q_t, c_buf, s_buf, N_row, BLOCK_N=BLOCK_N
                )
                _jacobi_rotate_cols_Q_kernel[(P, grid_i)](
                    A, QT, p_t, q_t, c_buf, s_buf, d, K, N_row, BLOCK_I=BLOCK_I, BLOCK_K=BLOCK_K
                )

        graph = None
        for sw in range(sweeps):
            rot_flag.zero_()
            if graph is not None:
                graph.replay()
            else:
                _run_triton_sweep()
            if int(rot_flag.item()) == 0:
                break
            if rel_tol > 0.0 and prev_obj is not None:
                cur_obj = A.diagonal(dim1=0, dim2=1).pow(2).sum()
                rel_gain = float(((cur_obj - prev_obj) / prev_obj.clamp_min(eps_r)).item())
                prev_obj = cur_obj
                if rel_gain < rel_tol:
                    break
            if sw == 0 and sweeps > 2:
                try:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        _run_triton_sweep()
                    graph = g
                except Exception:
                    graph = None

        Q64, R64 = torch.linalg.qr(QT.T.to(torch.float64))
        signs = torch.sign(torch.diagonal(R64))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        return (Q64 * signs.unsqueeze(0)).cpu().numpy()

    Q = torch.eye(d, dtype=dt, device=dev)
    for _ in range(sweeps):
        sweep_rot = torch.zeros((), dtype=torch.bool, device=dev)
        for p, q in round_pairs:
            h0 = A[p, p] - A[q, q]       # [P, K]
            h1 = 2.0 * A[p, q]           # [P, K]
            g00 = (h0 * h0).sum(dim=-1)
            g01 = (h0 * h1).sum(dim=-1)
            g11 = (h1 * h1).sum(dim=-1)
            t = (g00 - g11) * 0.5
            rho = torch.hypot(t, g01)
            rot = (rho - t) * 0.5 > gain
            sweep_rot |= rot.any()
            x = torch.where(t >= 0.0, rho + t, torch.where(g01 >= 0.0, g01, -g01))
            y = torch.where(t >= 0.0, g01, torch.where(g01 >= 0.0, rho - t, t - rho))
            r = torch.hypot(x, y).clamp_min(eps_r)
            denom = (2.0 * r * (x + r).clamp_min(eps_r)).sqrt()
            c_rot = ((x + r).clamp_min(0.0) / (2.0 * r)).sqrt()
            s_rot = y / denom
            c = torch.where(rot, c_rot, torch.ones_like(c_rot))
            s = torch.where(rot, s_rot, torch.zeros_like(s_rot))
            c3, s3 = c[:, None, None], s[:, None, None]
            ap, aq = A[p], A[q]
            A[p] = c3 * ap + s3 * aq
            A[q] = -s3 * ap + c3 * aq
            c3c, s3c = c[None, :, None], s[None, :, None]
            ap, aq = A[:, p], A[:, q]
            A[:, p] = c3c * ap + s3c * aq
            A[:, q] = -s3c * ap + c3c * aq
            qp, qq = Q[:, p], Q[:, q]
            Q[:, p] = c[None, :] * qp + s[None, :] * qq
            Q[:, q] = -s[None, :] * qp + c[None, :] * qq
        if not bool(sweep_rot.item()):
            break
        if rel_tol > 0.0 and prev_obj is not None:
            cur_obj = A.diagonal(dim1=0, dim2=1).pow(2).sum()
            rel_gain = float(((cur_obj - prev_obj) / prev_obj.clamp_min(eps_r)).item())
            prev_obj = cur_obj
            if rel_gain < rel_tol:
                break

    if fp32:
        # QR re-orthogonalization in FP64 eliminates accumulated FP32 drift while preserving Q == I.
        Q64, R64 = torch.linalg.qr(Q.to(torch.float64))
        signs = torch.sign(torch.diagonal(R64))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        return (Q64 * signs.unsqueeze(0)).cpu().numpy()
    return Q.cpu().numpy()


def joint_diagonalize(As: list[np.ndarray], *, sweeps: int = 200, gain: float = 1e-7) -> np.ndarray:
    """The orthogonal Q that makes every symmetric A_k as diagonal as possible at once (maximizing
    Σ_k Σ_i (Qᵀ A_k Q)_ii²), by cyclic Jacobi sweeps with each pair's angle in closed form. A pair
    is rotated only when that raises the objective by more than `gain`, so slots that are already
    jointly diagonal, or interchangeable, stay where they are."""
    d = As[0].shape[0]
    if d >= 128:
        if torch.cuda.is_available():
            return _jacobi_cuda(As, sweeps, gain, fp32=True, rel_tol=1e-4, max_k=32)
        A = _compress_k_cpu(As, max_k=32) if len(As) > 32 else np.ascontiguousarray(np.moveaxis(np.array(As, dtype=np.float64), 0, -1))
        if _HAS_NUMBA:
            QT = np.eye(d, dtype=np.float64)
            _jacobi(A, QT, sweeps, gain)
            return np.ascontiguousarray(QT.T)
        Q = np.eye(d, dtype=np.float64)
        _jacobi_numpy_rr(A, Q, sweeps, gain)
        return Q
    if (not _HAS_NUMBA) and d >= 64 and torch.cuda.is_available():
        return _jacobi_cuda(As, sweeps, gain)
    A = np.ascontiguousarray(np.moveaxis(np.array(As, dtype=np.float64), 0, -1))   # [d, d, K]
    if _HAS_NUMBA:
        QT = np.eye(d, dtype=np.float64)
        _jacobi(A, QT, sweeps, gain)
        return np.ascontiguousarray(QT.T)
    Q = np.eye(d, dtype=np.float64)
    (_jacobi_numpy_rr if d >= 64 else _jacobi_numpy)(A, Q, sweeps, gain)
    return Q


@_njit
def _jacobi(A: np.ndarray, QT: np.ndarray, sweeps: int, gain: float) -> None:   # pragma: no cover (compiled)
    """Symmetric [d, d, K] cyclic Jacobi sweeps in place, accumulating Q^T with contiguous row updates."""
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
                c, s = math.sqrt((x + r) / (2.0 * r)), y / math.sqrt(2.0 * r * (x + r))
                for j in range(d):
                    for k in range(K):
                        mp, mq = A[p, j, k], A[q, j, k]
                        A[p, j, k] = c * mp + s * mq
                        A[q, j, k] = -s * mp + c * mq
                for k in range(K):
                    app, apq = A[p, p, k], A[p, q, k]
                    aqp, aqq = A[q, p, k], A[q, q, k]
                    A[p, p, k] = c * app + s * apq
                    v_pq = -s * app + c * apq
                    A[p, q, k] = v_pq
                    A[q, p, k] = v_pq
                    A[q, q, k] = -s * aqp + c * aqq
                for i in range(d):
                    if i != p and i != q:
                        for k in range(K):
                            A[i, p, k] = A[p, i, k]
                            A[i, q, k] = A[q, i, k]
                for i in range(d):
                    qp, qq = QT[p, i], QT[q, i]
                    QT[p, i] = c * qp + s * qq
                    QT[q, i] = -s * qp + c * qq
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
    prepared: PreparedListing | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute canonical frame `Q` together with rotated `(W_rot, R_rot)` in one pass."""
    if run is None:
        run = interpret(lst, x, dtype=dtype, device=device, prepared=prepared)
    W, R = channel_matrices(lst, run, x=x, scores=scores, dtype=dtype, device=device, prepared=prepared)
    As = [*W.values(), *R.values()]
    Q = joint_diagonalize(As) if As else np.eye(lst.d)
    Q = _order(Q, run, W, lst.d)
    eff_dev = (
        torch.device(device)
        if device is not None
        else (
            prepared.device
            if prepared is not None
            else (next(iter(run.resid.values())).device if run.resid else torch.device("cpu"))
        )
    )
    all_items = [*W.items(), *R.items()]
    if all_items and eff_dev.type == "cuda":
        Q_t = torch.as_tensor(np.ascontiguousarray(Q), dtype=torch.float64, device=eff_dev)
        M_st = torch.as_tensor(
            np.ascontiguousarray(np.stack([v for _, v in all_items], axis=0)),
            dtype=torch.float64,
            device=eff_dev,
        )
        M_rot = (Q_t.T @ M_st @ Q_t).cpu().numpy()
        n_w = len(W)
        W_rot = {k: M_rot[i] for i, (k, _) in enumerate(all_items[:n_w])}
        R_rot = {k: M_rot[n_w + i] for i, (k, _) in enumerate(all_items[n_w:])}
    else:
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
    prepared: PreparedListing | None = None,
) -> np.ndarray:
    """The rotation whose slots make every writer's write matrix and every reader's read matrix as
    diagonal as possible at once, ordered by first writer, then by the residual's energy, and
    signed so the residual's mean (or skew) along each is positive."""
    if run is None:
        run = interpret(lst, x, dtype=dtype, device=device, prepared=prepared)
    W, R = channel_matrices(lst, run, x=x, scores=scores, dtype=dtype, device=device, prepared=prepared)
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
    prepared: PreparedListing | None = None,
) -> tuple[list[str], int, np.ndarray]:
    """For each of the listing's own slots, each writer's and reader's share there: (names,
    number of writers, shares [d, K]); each column sums to 1 over the slots."""
    if run is None:
        run = interpret(lst, x, dtype=dtype, device=device, prepared=prepared)
    W, R = channel_matrices(lst, run, x=x, scores=scores, dtype=dtype, device=device, prepared=prepared)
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
