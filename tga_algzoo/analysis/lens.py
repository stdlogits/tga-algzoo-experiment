"""Exact RelP R-lens, S-lens, bGDN delta-rule unrolling, and bTGA pair credits (`tga_algzoo/lens.py`).

Brings `neuron-lens`-style unit-level mechanistic reading natively onto `etaoin` `Listing`s across
`btga`, `hybrid`, and `bgdn` (including heterogeneous `(H_l, D_l)` and banked depth routing):

- **`unroll_bgdn_layer`**: Exact closed-form triangular solve (`A_gdn = W L^{-1} diag(β)`) matching
  `gdn_recurrence` to machine precision, yielding exact per-position transport weights `A_gdn` and
  pseudo-values `u = L^{-1} diag(β) v` for per-QK-slot -> OV neuron attribution.
- **`fit_rs_lenses`**: Vectorized RelP-linearized forward (**S-lens** `K_l`: `embed -> site`) and
  reverse (**R-lens** `J_l`: `site -> final pre-norm residual`) Jacobian transport matrices (`[d, d]`
  per site), using `polar(S)` for S-space writes and `read_metric(R, Σ, W̄_Uᵀ W̄_U)` for R-space reads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:
    import triton as _triton
    import triton.language as _tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _triton = None
    _tl = None
    _HAS_TRITON = False

from tga_algzoo.etaoin import asm, interp
from tga_algzoo.models.gdn_ops import causal_depthwise_conv, gdn_decay

EPS = asm.EPS


@dataclass
class UnrolledBGDN:
    """Exact unrolled `bGDN` layer state (`out_raw = A @ v_act` to machine precision)."""

    A: torch.Tensor          # [B, H, T, T] effective causal mixing matrix
    u: torch.Tensor          # [B, H, T, D] pseudo-values `L^{-1} diag(beta) v_act`
    q_routed: torch.Tensor   # [B, H, T, D] L2-normalized routed queries `q @ B_h`
    k: torch.Tensor          # [B, H, T, D] L2-normalized keys
    v_act: torch.Tensor      # [B, H, T, D] SiLU(v_conv)
    alpha: torch.Tensor      # [B, H, T] decay in (0, 1]
    beta: torch.Tensor       # [B, H, T] step size in (0, 2)
    gc: torch.Tensor         # [B, H, T] cumulative log decay
    gam: torch.Tensor        # [B, H, T, T] exp(gc_t - gc_s) for s <= t, 0 for s > t
    o_raw: torch.Tensor      # [B, T, H, D] pre-RMSNorm recurrence output
    inv_rms_o: torch.Tensor  # [B, T, H, 1] output RMSNorm scale
    g_pre: torch.Tensor      # [B, T, H*D] pre-sigmoid gate logits
    v_pre: torch.Tensor      # [B, T, H*D] pre-SiLU v_conv outputs


def _solve_triangular_lower_unit(L_mat: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """Solve `L_mat @ X = rhs` for unit lower-triangular `L_mat`, falling back to CPU on MPS if unsupported."""
    try:
        return torch.linalg.solve_triangular(L_mat, rhs, upper=False, unitriangular=True)
    except (NotImplementedError, RuntimeError):
        if L_mat.device.type != "mps":
            raise
        return torch.linalg.solve_triangular(
            L_mat.cpu(), rhs.cpu(), upper=False, unitriangular=True
        ).to(device=L_mat.device, dtype=L_mat.dtype)


@torch.no_grad()
def unroll_bgdn_layer(
    ly: asm.Layer,
    r_in: torch.Tensor,
    *,
    eps: float = EPS,
) -> UnrolledBGDN:
    """Unroll one `bGDN` layer via exact triangular solve (`A = W L^{-1} diag(beta)`)."""
    assert ly.mixer == "bgdn"
    dev = r_in.device
    calc_dt = torch.float64 if r_in.dtype == torch.float64 else torch.float32
    B, T, d = r_in.shape
    H, D = ly.heads, ly.head_dim
    HD = H * D

    T_ = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=calc_dt, device=dev)
    nr = F.rms_norm(r_in.to(calc_dt), (d,), None, eps)

    W_qkv = torch.cat([
        T_(ly.q.reshape(HD, d)),
        T_(ly.k.reshape(HD, d)),
        T_(ly.ov[:, :, 1].reshape(HD, d)),
    ], dim=0)
    qkv_lin = nr @ W_qkv.T
    qkv_conv = torch.cat([
        T_(ly.q_conv.reshape(HD, -1)),
        T_(ly.k_conv.reshape(HD, -1)),
        T_(ly.v_conv.reshape(HD, -1)),
    ], dim=0)
    qkv_pre = causal_depthwise_conv(qkv_lin, qkv_conv)
    q_pre, k_pre, v_pre = qkv_pre.split(HD, dim=-1)
    q_act = F.silu(q_pre).reshape(B, T, H, D)
    k_act = F.silu(k_pre).reshape(B, T, H, D)
    v_act = F.silu(v_pre).reshape(B, T, H, D)

    q_u = q_act * torch.rsqrt(q_act.square().sum(dim=-1, keepdim=True) + eps)
    k_u = k_act * torch.rsqrt(k_act.square().sum(dim=-1, keepdim=True) + eps)
    B_mat = T_(ly.B)  # [H, D, D]
    q_routed = torch.matmul(q_u.transpose(1, 2), B_mat)  # [B, H, T, D]
    k_h = k_u.transpose(1, 2)                             # [B, H, T, D]
    v_h = v_act.transpose(1, 2)                           # [B, H, T, D]

    raw_a = nr @ T_(ly.a_read).T  # [B, T, H]
    raw_b = nr @ T_(ly.b_read).T  # [B, T, H]
    decay = gdn_decay(raw_a, T_(ly.A_log), T_(ly.dt_bias)).transpose(1, 2)  # [B, H, T]
    alpha = decay.exp()
    beta = 2.0 * torch.sigmoid(raw_b).transpose(1, 2)  # [B, H, T]
    gc = decay.cumsum(dim=-1)

    idx = torch.arange(T, device=dev)
    causal = idx[:, None] >= idx[None, :]
    strict = idx[:, None] > idx[None, :]
    gam = (gc[..., :, None] - gc[..., None, :]).masked_fill(~causal, float("-inf")).exp()

    kk = torch.matmul(k_h, k_h.transpose(-1, -2))
    qk = torch.matmul(q_routed * (D ** -0.5), k_h.transpose(-1, -2))
    eye = torch.eye(T, dtype=calc_dt, device=dev)
    L_mat = eye + beta[..., None] * (kk * gam * strict.to(calc_dt))
    # Solve L @ X = I -> X = L^{-1}, then M = L^{-1} diag(beta)
    eye_b = eye.expand_as(L_mat)
    L_inv = _solve_triangular_lower_unit(L_mat, eye_b)
    M_mat = L_inv * beta[..., None, :]
    W_mat = qk * gam
    A_gdn = torch.matmul(W_mat, M_mat)  # [B, H, T, T]
    u_pseudo = torch.matmul(M_mat, v_h)  # [B, H, T, D]

    o_raw = torch.matmul(A_gdn, v_h).transpose(1, 2)  # [B, T, H, D]
    inv_rms_o = torch.rsqrt(o_raw.square().mean(dim=-1, keepdim=True) + eps)
    g_pre = nr @ T_(ly.ov[:, :, 0].reshape(HD, d)).T

    return UnrolledBGDN(
        A=A_gdn, u=u_pseudo, q_routed=q_routed, k=k_h, v_act=v_h,
        alpha=alpha, beta=beta, gc=gc, gam=gam,
        o_raw=o_raw, inv_rms_o=inv_rms_o, g_pre=g_pre, v_pre=v_pre,
    )


@torch.no_grad()
def bgdn_slot_to_ov_energy(un: UnrolledBGDN) -> torch.Tensor:
    """Exact per-QK-slot -> OV-channel transport RMS matrix `[H, D_k, D_v]`.

    For each head `h`, QK slot `c` adds `coef_c @ u_pseudo[:, h, :, j]` to OV channel `j`,
    where `coef_c[t, r] = q_routed[t, c] * D^{-1/2} * gam[t, r] * k[r, c]`. Summing over `c`
    reproduces `o_raw` identically.
    """
    # Compute mean-square energy of each (h, c, j) contribution across (B, T)
    B, H, T, D = un.u.shape
    scale = D ** -0.5
    # S_c[b, h, t, c, j] is too large if materialized whole; compute per-head cleanly!
    # Notice: (q_routed[t, c] * scale) * sum_{r <= t} gam[t, r] * k[r, c] * u[r, j]
    # Let M_ku[b, h, t, c, j] = sum_{r <= t} gam[t, r] * k[r, c] * u[r, j]
    # Even cleaner & O(B * H * T^2 * D) with tiny memory: chunk over c!
    out = torch.zeros((H, D, D), dtype=torch.float32, device=un.u.device)
    gam = un.gam.float()           # [B, H, T, T]
    qr = (un.q_routed.float() * scale)  # [B, H, T, D]
    kh = un.k.float()              # [B, H, T, D]
    uh = un.u.float()              # [B, H, T, D]
    g_sc = (torch.sigmoid(un.g_pre.float()).reshape(B, T, H, D) * un.inv_rms_o.float()).permute(0, 2, 1, 3)  # [B, H, T, D]
    chunk = 16
    for c0 in range(0, D, chunk):
        c1 = min(D, c0 + chunk)
        # ku: [B, H, T, C, D] = kh[:, :, :, c0:c1, None] * uh[:, :, :, None, :]
        # Contract over r via gam: [B, H, T_t, T_r] @ [B, H, T_r, C*D] -> [B, H, T_t, C, D]
        ku = (kh[:, :, :, c0:c1, None] * uh[:, :, :, None, :]).reshape(B, H, T, (c1 - c0) * D)
        acc = torch.matmul(gam, ku).reshape(B, H, T, c1 - c0, D)
        contrib = qr[:, :, :, c0:c1, None] * acc * g_sc[:, :, :, None, :]
        out[:, c0:c1, :] = contrib.square().mean(dim=(0, 2)).sqrt()
    return out


@torch.no_grad()
def btga_pair_credits(
    ly: asm.Layer,
    q: torch.Tensor,
    k: torch.Tensor,
    A: torch.Tensor,
    *,
    causal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact per-`(Q_i, K_j)` attention-neuron pair credits `[H, D, D]` for a `bTGA` layer.

    Computes both:
    - `rms_credit[h, i, j]`: exact attention-weighted RMS of the uniform-centered score contribution
      `(B_h[i,j] / sqrt(D)) * q_{t,i} * (k_{s,j} - E_unif[k_j])`, computed in `O(B*H*T*D^2)` via the
      exact bias-variance identity `E_A[(k - k_unif)^2] = Var_A(k) + (E_A[k] - k_unif)^2`.
      This is identically zero for constant dense neurons AND stays maximal on 1-hot hard `select`!
    - `signed_credit[h, i, j]`: exact mean attention lift `(B_h[i,j] / sqrt(D)) * E[q_{t,i} * (E_A[k_j] - E_unif[k_j])]`
      measuring whether pair `(i, j)` concentrates attention (`> 0`) or pushes it away (`< 0`).
    """
    assert ly.mixer == "btga"
    dev = A.device
    B, T, H, D = q.shape
    qf = q.float().permute(0, 2, 1, 3)  # [B, H, T, D]
    kf = k.float().permute(0, 2, 1, 3)  # [B, H, T, D]
    Af = A.float()                      # [B, H, T, T]
    B_h = torch.as_tensor(np.ascontiguousarray(ly.B), dtype=torch.float32, device=dev)  # [H, D, D]

    if causal:
        denom = torch.arange(1, T + 1, dtype=torch.float32, device=dev).view(1, 1, T, 1)
        k_unif = kf.cumsum(dim=2) / denom
    else:
        k_unif = kf.mean(dim=2, keepdim=True).expand_as(kf)

    k_mean = torch.matmul(Af, kf)                                       # [B, H, T, D]
    k2_mean = torch.matmul(Af, kf.square())                             # [B, H, T, D]
    # Exact bias-variance: E_A[(k - k_unif)^2] = (E_A[k^2] - E_A[k]^2) + (E_A[k] - k_unif)^2
    k_dev2 = (k2_mean - k_mean.square()).clamp_min(0.0) + (k_mean - k_unif).square()

    scale = D ** -0.5
    pair_ms = torch.einsum("bhti,bhtj->hij", qf.square(), k_dev2) / max(1, B * T)
    rms_credit = (B_h.abs() * scale) * pair_ms.clamp_min(0.0).sqrt()

    lift = torch.einsum("bhti,bhtj->hij", qf, k_mean - k_unif) / max(1, B * T)
    signed_credit = (B_h * scale) * lift
    return rms_credit, signed_credit



LENS_FLOOR = 0.1  # eigenvalue floor share for polar(S) and read_metric(R) (matches neuron-lens)


def _resolve_eigh_cuda(d: int, device: torch.device | str | None) -> torch.device | None:
    """Resolve CUDA device for FP64 `torch.linalg.eigh` (default CUDA when available and `d >= 128`)."""
    if device is None:
        return torch.device("cuda") if (d >= 128 and torch.cuda.is_available()) else None
    dev = torch.device(device)
    return dev if (dev.type == "cuda" and torch.cuda.is_available()) else None


def polar_matrix(
    K: np.ndarray,
    *,
    floor_frac: float = LENS_FLOOR,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """`[d, d]` float64 polar whitener `(K Kᵀ + floor·I)^(-1/2)` at unit mean diagonal.

    Removes S-lens stretch (p = 1/2 midpoint between transpose and inverse) while keeping the
    null space bounded and preserving strict orthogonal-frame invariance (`K -> Q K Qᵀ`).
    """
    Kd = np.ascontiguousarray(K, dtype=np.float64)
    dev = _resolve_eigh_cuda(int(Kd.shape[0]), device)
    if dev is not None:
        with torch.no_grad():
            Kt = torch.as_tensor(Kd, dtype=torch.float64, device=dev)
            A = Kt @ Kt.T
            kap, U = torch.linalg.eigh(0.5 * (A + A.T))
            kap = kap.clamp_min(0.0)
            fl = torch.clamp(kap.mean() * floor_frac, min=1e-12)
            M = (U * (kap + fl).rsqrt().unsqueeze(0)) @ U.T
            md = M.diagonal().mean()
            md_safe = torch.where(md > 1e-12, md, torch.ones_like(md))
            return (M / md_safe).cpu().numpy()
    A = Kd @ Kd.T
    kap, U = np.linalg.eigh(0.5 * (A + A.T))
    kap = np.maximum(kap, 0.0)
    fl = max(1e-12, floor_frac * float(kap.mean()))
    M = (U * ((kap + fl) ** -0.5)[None, :]) @ U.T
    md = float(np.mean(np.diag(M)))
    return M / md if md > 1e-12 else M


def readout_gram(W_U: np.ndarray | torch.Tensor, *, chunk: int = 16384) -> np.ndarray:
    """`[d, d]` float64 centered unembedding Gram `W̄_Uᵀ W̄_U` (chunked for large vocabularies)."""
    if isinstance(W_U, torch.Tensor):
        C, d = W_U.shape
        acc_dev = W_U.device if W_U.device.type != "mps" else torch.device("cpu")
        gram = torch.zeros((d, d), dtype=torch.float64, device=acc_dev)
        total = torch.zeros(d, dtype=torch.float64, device=acc_dev)
        for s in range(0, C, chunk):
            u = W_U[s : s + chunk].detach().float()
            g_c = u.T @ u
            t_c = u.sum(dim=0)
            if acc_dev.type == "cpu" and g_c.device.type != "cpu":
                gram += g_c.cpu().double()
                total += t_c.cpu().double()
            else:
                gram += g_c.double()
                total += t_c.double()
        mean = total / max(1, C)
        out = gram - C * torch.outer(mean, mean)
        return out.cpu().numpy() if out.device.type != "cpu" else out.numpy()
    U = W_U.astype(np.float64)
    C = U.shape[0]
    Uc = U - U.mean(axis=0, keepdims=True)
    return Uc.T @ Uc


def read_metric_matrix(
    J: np.ndarray,
    S_cov: np.ndarray,
    gram: np.ndarray,
    *,
    floor_frac: float = LENS_FLOOR,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """`[d, d]` float64 R-lens read metric `G = S # Q⁻¹ = S^(1/2) (S^(1/2) Q S^(1/2) + floor·I)^(-1/2) S^(1/2)`.

    Here `Q = Jᵀ (W̄_Uᵀ W̄_U) J` is the centered readout Gram pulled back through R-lens `J`, and
    `S_cov` is the site's residual covariance `Σ` (which reduces identically to `diag(s²)` in a
    canonical diagonal basis while staying strictly invariant to any orthogonal rotation `Q`).
    Floors eigenvalues at `floor_frac` of the mean excluding the loudest (offset) mode.
    """
    Jd = np.ascontiguousarray(J, dtype=np.float64)
    Sd_raw = np.ascontiguousarray(S_cov, dtype=np.float64)
    dev = _resolve_eigh_cuda(int(Jd.shape[0]), device)
    if dev is not None:
        with torch.no_grad():
            Jt = torch.as_tensor(Jd, dtype=torch.float64, device=dev)
            St = torch.as_tensor(Sd_raw, dtype=torch.float64, device=dev)
            Gt = torch.as_tensor(np.ascontiguousarray(gram, dtype=np.float64), dtype=torch.float64, device=dev)
            St = 0.5 * (St + St.T)
            s_eig, Us = torch.linalg.eigh(St)
            s_eig = s_eig.clamp_min(0.0)
            s_floor = torch.clamp(s_eig.mean() * 1e-4, min=1e-12)
            S_half = (Us * torch.sqrt(s_eig + s_floor).unsqueeze(0)) @ Us.T

            Q_g = Jt.T @ Gt @ Jt
            Qs = S_half @ Q_g @ S_half
            kap, U = torch.linalg.eigh(0.5 * (Qs + Qs.T))
            kap = kap.clamp_min(0.0)
            if kap.numel() > 1:
                km = kap[:-1].mean()
                base_mean = torch.where(km > 1e-12, km, kap.mean())
            else:
                base_mean = kap.mean()
            fl = torch.clamp(base_mean * floor_frac, min=1e-12)
            G = S_half @ ((U * (kap + fl).rsqrt().unsqueeze(0)) @ U.T) @ S_half
            md = G.diagonal().mean()
            md_safe = torch.where(md > 1e-12, md, torch.ones_like(md))
            return (G / md_safe).cpu().numpy()

    Sd = 0.5 * (Sd_raw + Sd_raw.T)
    s_eig, Us = np.linalg.eigh(Sd)
    s_eig = np.maximum(s_eig, 0.0)
    s_floor = max(1e-12, 1e-4 * float(s_eig.mean()))
    S_half = (Us * np.sqrt(s_eig + s_floor)[None, :]) @ Us.T

    Q_g = Jd.T @ gram.astype(np.float64) @ Jd
    Qs = S_half @ Q_g @ S_half
    kap, U = np.linalg.eigh(0.5 * (Qs + Qs.T))
    kap = np.maximum(kap, 0.0)
    base_mean = float(kap[:-1].mean()) if len(kap) > 1 and float(kap[:-1].mean()) > 1e-12 else float(kap.mean())
    fl = max(1e-12, floor_frac * base_mean)
    G = S_half @ ((U * ((kap + fl) ** -0.5)[None, :]) @ U.T) @ S_half
    md = float(np.mean(np.diag(G)))
    return G / md if md > 1e-12 else G


@dataclass
class RSLenses:
    """RelP-linearized dual S-lens (input space) and R-lens (output space) per sublayer.

    Separates input basis `(in V)` from output basis `(out C)` using `neuron-lens`'s polar and
    readout-Gram metrics, generalized to full residual covariance `Σ_l` for strict orthogonal-frame
    invariance:
    - `s_read(l, site, w_read, W_E)`:   `(W_E @ S_l^T) @ w_read`                    (input tokens driving a read)
    - `s_write(l, site, w_write, W_E)`: `(W_E @ S_l^T) @ (polar(S_l) @ w_write)`    (input tokens written in S-space)
    - `r_read(l, site, w_read, W_U)`:   `(W_U @ R_l) @ (G_l @ w_read)`              (draft outputs driving a read, `G_l = Σ_l # Q_l^{-1}`)
    - `r_write(l, site, w_write, W_U)`: `(W_U @ R_l) @ w_write`                     (output logits written in R-space)
    """

    S_attn: np.ndarray     # [L, d, d] forward Jacobian `embed -> L attn input`
    S_mlp: np.ndarray      # [L, d, d] forward Jacobian `embed -> L mlp input`
    R_attn: np.ndarray     # [L, d, d] reverse Jacobian `L attn output -> final pre-norm`
    R_mlp: np.ndarray      # [L, d, d] reverse Jacobian `L mlp output -> final pre-norm`
    s2_attn: np.ndarray    # [L, d] RMS coordinate scale at `L attn input`
    s2_mlp: np.ndarray     # [L, d] RMS coordinate scale at `L mlp input`
    s2_out: np.ndarray     # [d] RMS coordinate scale at final pre-norm `output`
    cov_attn: np.ndarray | None = None      # [L, d, d] exact residual covariance Σ at `L attn input`
    cov_mlp: np.ndarray | None = None       # [L, d, d] exact residual covariance Σ at `L mlp input`
    cov_out: np.ndarray | None = None       # [d, d] exact residual covariance Σ at final pre-norm `output`
    S_out: np.ndarray | None = None         # [d, d] forward Jacobian `embed -> final pre-norm`
    mean_readout_rw: np.ndarray | None = None  # [n_banks] mean readout router weights (if block-routing)
    mean_attn_rw: list[np.ndarray | None] = field(default_factory=list)
    mean_mlp_rw: list[np.ndarray | None] = field(default_factory=list)
    _polar_cache: dict[tuple[int, str], np.ndarray] = field(default_factory=dict, repr=False)
    _gram_cache: dict[Any, np.ndarray] = field(default_factory=dict, repr=False)
    _read_metric_cache: dict[tuple[int, str, Any], np.ndarray] = field(default_factory=dict, repr=False)

    @staticmethod
    def _w_cache_key(W: np.ndarray | torch.Tensor) -> tuple[Any, ...]:
        """Dtype- and device-normalized cache key so fp32 vs bf16 copies of `W_U` share `gram` and `eigh` caches."""
        shape = tuple(int(s) for s in W.shape)
        if W.ndim == 2 and shape[0] > 0 and shape[1] > 0:
            V, d = shape
            r_idx = [0, V // 3, (2 * V) // 3, V - 1]
            c_idx = [0, d // 3, (2 * d) // 3, d - 1]
            if isinstance(W, torch.Tensor):
                ri = torch.tensor(r_idx, dtype=torch.long, device=W.device)
                ci = torch.tensor(c_idx, dtype=torch.long, device=W.device)
                samp = W.detach()[ri[:, None], ci[None, :]].cpu().to(torch.float32).to(torch.bfloat16)
            else:
                arr = np.asarray(W)[np.ix_(r_idx, c_idx)].astype(np.float32, copy=False)
                samp = torch.from_numpy(np.ascontiguousarray(arr)).to(torch.bfloat16)
            sig = tuple(samp.reshape(-1).view(torch.int16).tolist())
            return (shape, sig)
        if isinstance(W, torch.Tensor):
            return (int(W.data_ptr()), shape)
        if isinstance(W, np.ndarray):
            return (int(W.__array_interface__["data"][0]), shape)
        return (id(W),)

    def _mat_pair(self, l: int, site: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if site == "attn":
            return (
                self.S_attn[l],
                self.R_attn[l],
                None if self.cov_attn is None else self.cov_attn[l],
            )
        return (
            self.S_mlp[l],
            self.R_mlp[l],
            None if self.cov_mlp is None else self.cov_mlp[l],
        )

    @staticmethod
    def _proj(W: np.ndarray | torch.Tensor, v: np.ndarray) -> np.ndarray:
        if isinstance(W, torch.Tensor):
            vt = torch.as_tensor(v.astype(np.float32), device=W.device, dtype=W.dtype)
            return (W @ vt).detach().float().cpu().numpy()
        return (W.astype(np.float64) @ v.astype(np.float64)).astype(np.float32)

    @staticmethod
    def _proj_batch(W: np.ndarray | torch.Tensor, V: np.ndarray) -> np.ndarray:
        if V.shape[0] == 0:
            return np.empty((0, int(W.shape[0])), dtype=np.float32)
        if isinstance(W, torch.Tensor):
            vt = torch.as_tensor(np.ascontiguousarray(V, dtype=np.float32), device=W.device, dtype=W.dtype)
            return (vt @ W.T).detach().float().cpu().numpy()
        return (V.astype(np.float64) @ W.astype(np.float64).T).astype(np.float32)

    @staticmethod
    def _proj_batch_tensor(W: np.ndarray | torch.Tensor, V: np.ndarray) -> torch.Tensor:
        if isinstance(W, torch.Tensor):
            if V.shape[0] == 0:
                return torch.empty((0, int(W.shape[0])), dtype=W.dtype, device=W.device)
            vt = torch.as_tensor(np.ascontiguousarray(V, dtype=np.float32), device=W.device, dtype=W.dtype)
            return vt @ W.T
        if V.shape[0] == 0:
            return torch.empty((0, int(W.shape[0])), dtype=torch.float32)
        return torch.from_numpy((V.astype(np.float64) @ W.astype(np.float64).T).astype(np.float32))

    def s_read(self, l: int, site: str, w_read: np.ndarray, W_E: np.ndarray | torch.Tensor) -> np.ndarray:
        """Project unit read covector `w_read` `[d]` into input token space `(in V)` via S-lens."""
        S, _, _ = self._mat_pair(l, site)
        return self._proj(W_E, S.T @ w_read.astype(np.float64))

    def s_read_batch(self, l: int, site: str, W_read: np.ndarray, W_E: np.ndarray | torch.Tensor) -> np.ndarray:
        """Batched S-lens read projection: `W_read` `[K, d]` -> `[K, V]` via `W_read @ S @ W_E.T`."""
        S, _, _ = self._mat_pair(l, site)
        return self._proj_batch(W_E, np.asarray(W_read, dtype=np.float64) @ S)

    def s_read_batch_tensor(self, l: int, site: str, W_read: np.ndarray, W_E: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Device-resident batched S-lens read projection: `W_read` `[K, d]` -> Tensor `[K, V]`."""
        S, _, _ = self._mat_pair(l, site)
        return self._proj_batch_tensor(W_E, np.asarray(W_read, dtype=np.float64) @ S)

    def s_write(self, l: int, site: str, w_write: np.ndarray, W_E: np.ndarray | torch.Tensor) -> np.ndarray:
        """Project unit write vector `w_write` `[d]` into input token space `(in V)` via `polar(S_l)`."""
        S, _, _ = self._mat_pair(l, site)
        key = (l, site)
        P = self._polar_cache.get(key)
        if P is None:
            eigh_dev = W_E.device if (isinstance(W_E, torch.Tensor) and W_E.device.type == "cuda") else None
            P = polar_matrix(S, device=eigh_dev)
            self._polar_cache[key] = P
        return self._proj(W_E, S.T @ (P @ w_write.astype(np.float64)))

    def s_write_batch(self, l: int, site: str, W_write: np.ndarray, W_E: np.ndarray | torch.Tensor) -> np.ndarray:
        """Batched S-lens write projection: `W_write` `[K, d]` -> `[K, V]` via `polar(S_l)`."""
        S, _, _ = self._mat_pair(l, site)
        key = (l, site)
        P = self._polar_cache.get(key)
        if P is None:
            eigh_dev = W_E.device if (isinstance(W_E, torch.Tensor) and W_E.device.type == "cuda") else None
            P = polar_matrix(S, device=eigh_dev)
            self._polar_cache[key] = P
        return self._proj_batch(W_E, (np.asarray(W_write, dtype=np.float64) @ P.T) @ S)

    def s_write_batch_tensor(self, l: int, site: str, W_write: np.ndarray, W_E: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Device-resident batched S-lens write projection: `W_write` `[K, d]` -> Tensor `[K, V]`."""
        S, _, _ = self._mat_pair(l, site)
        key = (l, site)
        P = self._polar_cache.get(key)
        if P is None:
            eigh_dev = W_E.device if (isinstance(W_E, torch.Tensor) and W_E.device.type == "cuda") else None
            P = polar_matrix(S, device=eigh_dev)
            self._polar_cache[key] = P
        return self._proj_batch_tensor(W_E, (np.asarray(W_write, dtype=np.float64) @ P.T) @ S)

    def r_read(self, l: int, site: str, w_read: np.ndarray, W_U: np.ndarray | torch.Tensor) -> np.ndarray:
        """Project unit read covector `w_read` `[d]` into draft output space `(out C)` via `read_metric` (`Σ # Q⁻¹`)."""
        _, R, cov = self._mat_pair(l, site)
        w_key = self._w_cache_key(W_U)
        gram = self._gram_cache.get(w_key)
        if gram is None:
            gram = readout_gram(W_U)
            self._gram_cache[w_key] = gram
        m_key = (l, site, w_key)
        G = self._read_metric_cache.get(m_key)
        if G is None:
            S_cov = cov if cov is not None else np.diag((self.s2_attn[l] if site == "attn" else self.s2_mlp[l]) ** 2)
            eigh_dev = W_U.device if (isinstance(W_U, torch.Tensor) and W_U.device.type == "cuda") else None
            G = read_metric_matrix(R, S_cov, gram, device=eigh_dev)
            self._read_metric_cache[m_key] = G
        return self._proj(W_U, R @ (G @ w_read.astype(np.float64)))

    def r_read_batch_tensor(
        self,
        l: int,
        site: str,
        W_read: np.ndarray,
        W_U: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        """Device-resident batched R-lens read projection: `W_read` `[K, d]` -> Tensor `[K, C]` via `W_read @ G.T @ R.T @ W_U.T`."""
        _, R, cov = self._mat_pair(l, site)
        w_key = self._w_cache_key(W_U)
        gram = self._gram_cache.get(w_key)
        if gram is None:
            gram = readout_gram(W_U)
            self._gram_cache[w_key] = gram
        m_key = (l, site, w_key)
        G = self._read_metric_cache.get(m_key)
        if G is None:
            S_cov = cov if cov is not None else np.diag((self.s2_attn[l] if site == "attn" else self.s2_mlp[l]) ** 2)
            eigh_dev = W_U.device if (isinstance(W_U, torch.Tensor) and W_U.device.type == "cuda") else None
            G = read_metric_matrix(R, S_cov, gram, device=eigh_dev)
            self._read_metric_cache[m_key] = G
        return self._proj_batch_tensor(W_U, (np.asarray(W_read, dtype=np.float64) @ G.T) @ R.T)

    def r_write(self, l: int, site: str, w_write: np.ndarray, W_U: np.ndarray | torch.Tensor) -> np.ndarray:
        """Project unit write vector `w_write` `[d]` into output logit space `(out C)` via R-lens."""
        _, R, _ = self._mat_pair(l, site)
        return self._proj(W_U, R @ w_write.astype(np.float64))

    def r_write_batch(self, l: int, site: str, W_write: np.ndarray, W_U: np.ndarray | torch.Tensor) -> np.ndarray:
        """Batched R-lens write projection: `W_write` `[K, d]` -> `[K, C]` via `W_write @ R.T @ W_U.T`."""
        _, R, _ = self._mat_pair(l, site)
        return self._proj_batch(W_U, np.asarray(W_write, dtype=np.float64) @ R.T)

    def r_write_batch_tensor(self, l: int, site: str, W_write: np.ndarray, W_U: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Device-resident batched R-lens write projection: `W_write` `[K, d]` -> Tensor `[K, C]`."""
        _, R, _ = self._mat_pair(l, site)
        return self._proj_batch_tensor(W_U, np.asarray(W_write, dtype=np.float64) @ R.T)

    def s_read_router(
        self,
        l: int | None,
        sub: str,
        router_q: np.ndarray,
        W_E: np.ndarray | torch.Tensor,
    ) -> np.ndarray:
        """Project Block AttnRes router query `router_q` `[d]` into input token space `(in V)` via S-lens.

        `sub` is `"attn"`, `"mlp"`, or `"readout"` (for `readout_router`, `l` may be `None` or `-1`).
        """
        if sub == "readout" or l is None or l < 0:
            S = self.S_out if self.S_out is not None else self.S_mlp[-1]
            return self._proj(W_E, S.T @ router_q.astype(np.float64))
        return self.s_read(l, "attn" if sub == "attn" else "mlp", router_q, W_E)

    def r_read_router(
        self,
        l: int | None,
        sub: str,
        router_q: np.ndarray,
        W_U: np.ndarray | torch.Tensor,
    ) -> np.ndarray:
        """Project Block AttnRes router query `router_q` `[d]` into output logit space `(out C)` via R-lens.

        `sub` is `"attn"`, `"mlp"`, or `"readout"` (for `readout_router`, `l` may be `None` or `-1`).
        """
        if sub == "readout" or l is None or l < 0:
            d = int(self.s2_out.shape[0])
            w_key = self._w_cache_key(W_U)
            gram = self._gram_cache.get(w_key)
            if gram is None:
                gram = readout_gram(W_U)
                self._gram_cache[w_key] = gram
            m_key = (-1, "readout", w_key)
            G = self._read_metric_cache.get(m_key)
            if G is None:
                S_cov = self.cov_out if self.cov_out is not None else np.diag(self.s2_out ** 2)
                eigh_dev = W_U.device if (isinstance(W_U, torch.Tensor) and W_U.device.type == "cuda") else None
                G = read_metric_matrix(np.eye(d, dtype=np.float64), S_cov, gram, device=eigh_dev)
                self._read_metric_cache[m_key] = G
            return self._proj(W_U, G @ router_q.astype(np.float64))
        return self.r_read(l, "attn" if sub == "attn" else "mlp", router_q, W_U)


def _silu_id_deriv(x: torch.Tensor) -> torch.Tensor:
    """RelP identity-rule SiLU derivative: `d/dx [x * sigma(x).detach()] = sigma(x)`."""
    return torch.sigmoid(x)


if _HAS_TRITON:  # pragma: no cover (CUDA-only Triton kernel)

    @_triton.jit
    def _conv1d_dw_causal_kernel(
        X_ptr,
        W_ptr,
        O_ptr,
        T,
        C,
        K_dir,
        stride_xb,
        stride_xt,
        stride_xk,
        stride_xc,
        stride_wc,
        stride_wk,
        stride_ob,
        stride_ot,
        stride_ok,
        stride_oc,
        K_SIZE: _tl.constexpr,
        IS_TRANSPOSE: _tl.constexpr,
        IS_FP64: _tl.constexpr,
        BLOCK_T: _tl.constexpr,
        BLOCK_C: _tl.constexpr,
    ):
        pid_bk = _tl.program_id(0).to(_tl.int64)
        pid_t = _tl.program_id(1).to(_tl.int64)
        pid_c = _tl.program_id(2).to(_tl.int64)

        b = pid_bk // K_dir
        k_idx = pid_bk % K_dir

        t_offs = (pid_t * BLOCK_T + _tl.arange(0, BLOCK_T)).to(_tl.int64)
        c_offs = (pid_c * BLOCK_C + _tl.arange(0, BLOCK_C)).to(_tl.int64)
        t_in = t_offs < T
        c_in = c_offs < C

        x_base = X_ptr + b * stride_xb + k_idx * stride_xk
        acc_dt = _tl.float64 if IS_FP64 else _tl.float32
        acc = _tl.zeros((BLOCK_T, BLOCK_C), dtype=acc_dt)

        for lag in _tl.static_range(K_SIZE):
            w_lag = _tl.load(
                W_ptr + c_offs * stride_wc + (K_SIZE - 1 - lag) * stride_wk,
                mask=c_in,
                other=0.0,
            ).to(acc_dt)
            if IS_TRANSPOSE:
                t_src = t_offs + lag
                valid = t_in & (t_src < T)
            else:
                t_src = t_offs - lag
                valid = t_in & (t_src >= 0)
            x_val = _tl.load(
                x_base + t_src[:, None] * stride_xt + c_offs[None, :] * stride_xc,
                mask=valid[:, None] & c_in[None, :],
                other=0.0,
            ).to(acc_dt)
            acc += x_val * w_lag[None, :]

        o_base = O_ptr + b * stride_ob + k_idx * stride_ok
        _tl.store(
            o_base + t_offs[:, None] * stride_ot + c_offs[None, :] * stride_oc,
            acc.to(O_ptr.dtype.element_ty),
            mask=t_in[:, None] & c_in[None, :],
        )


def _apply_conv_triton(x: torch.Tensor, conv_w: torch.Tensor, *, is_transpose: bool) -> torch.Tensor:
    """Fused CUDA+Triton depthwise causal / transpose 1D conv on `[B, T, C]` or `[B, T, K_dir, C]`."""
    K = int(conv_w.shape[-1])
    if x.ndim == 4:
        B_x, T_x, K_d, C_x = x.shape
        out = torch.empty((B_x, T_x, K_d, C_x), dtype=x.dtype, device=x.device)
        sxb, sxt, sxk, sxc = x.stride(0), x.stride(1), x.stride(2), x.stride(3)
        sob, sot, sok, soc = out.stride(0), out.stride(1), out.stride(2), out.stride(3)
    else:
        B_x, T_x, C_x = x.shape
        K_d = 1
        out = torch.empty((B_x, T_x, C_x), dtype=x.dtype, device=x.device)
        sxb, sxt, sxk, sxc = x.stride(0), x.stride(1), 0, x.stride(2)
        sob, sot, sok, soc = out.stride(0), out.stride(1), 0, out.stride(2)
    BLOCK_T = 32 if T_x >= 32 else max(8, int(_triton.next_power_of_2(max(1, T_x))))
    BLOCK_C = 64 if C_x >= 64 else max(16, int(_triton.next_power_of_2(max(1, C_x))))
    grid = (B_x * K_d, _triton.cdiv(T_x, BLOCK_T), _triton.cdiv(C_x, BLOCK_C))
    _conv1d_dw_causal_kernel[grid](
        x,
        conv_w,
        out,
        T_x,
        C_x,
        K_d,
        sxb,
        sxt,
        sxk,
        sxc,
        conv_w.stride(0),
        conv_w.stride(1),
        sob,
        sot,
        sok,
        soc,
        K_SIZE=K,
        IS_TRANSPOSE=is_transpose,
        IS_FP64=(x.dtype == torch.float64),
        BLOCK_T=BLOCK_T,
        BLOCK_C=BLOCK_C,
    )
    return out


def _apply_conv_linear(x: torch.Tensor, conv_w: torch.Tensor) -> torch.Tensor:
    """Linear depthwise causal conv on `[N, T, C]` or `[B, T, K_dir, C]` with `conv_w` `[C, K]`."""
    K = int(conv_w.shape[-1])
    T = int(x.shape[1])
    if _HAS_TRITON and x.device.type == "cuda" and 1 <= K <= 8 and x.ndim in (3, 4) and x.numel() > 0:
        return _apply_conv_triton(x, conv_w, is_transpose=False)
    if K <= 8:
        out = x * conv_w[:, K - 1]
        for lag in range(1, min(K, T)):
            out[:, lag:].addcmul_(x[:, :-lag], conv_w[:, K - 1 - lag])
        return out
    if x.ndim == 4:
        B_x, _, K_d, C = x.shape
        x3 = x.permute(0, 2, 1, 3).reshape(B_x * K_d, T, C)
        xt = F.pad(x3.transpose(1, 2), (K - 1, 0))
        y3 = F.conv1d(xt, conv_w[:, None, :], groups=C).transpose(1, 2)
        return y3.reshape(B_x, K_d, T, C).permute(0, 2, 1, 3)
    C = int(x.shape[-1])
    xt = F.pad(x.transpose(1, 2), (K - 1, 0))
    return F.conv1d(xt, conv_w[:, None, :], groups=C).transpose(1, 2)


def _apply_conv_transpose(y: torch.Tensor, conv_w: torch.Tensor) -> torch.Tensor:
    """Exact transpose (anti-causal) of depthwise causal conv on `[N, T, C]` or `[B, T, K_dir, C]`."""
    K = int(conv_w.shape[-1])
    T = int(y.shape[1])
    if _HAS_TRITON and y.device.type == "cuda" and 1 <= K <= 8 and y.ndim in (3, 4) and y.numel() > 0:
        return _apply_conv_triton(y, conv_w, is_transpose=True)
    if K <= 8:
        out = y * conv_w[:, K - 1]
        for lag in range(1, min(K, T)):
            out[:, :-lag].addcmul_(y[:, lag:], conv_w[:, K - 1 - lag])
        return out
    w_rev = torch.flip(conv_w, dims=[-1])[:, None, :]
    if y.ndim == 4:
        B_y, _, K_d, C = y.shape
        y3 = y.permute(0, 2, 1, 3).reshape(B_y * K_d, T, C)
        yt = F.pad(y3.transpose(1, 2), (0, K - 1))
        x3 = F.conv1d(yt, w_rev, groups=C).transpose(1, 2)
        return x3.reshape(B_y, K_d, T, C).permute(0, 2, 1, 3)
    C = int(y.shape[-1])
    yt = F.pad(y.transpose(1, 2), (0, K - 1))
    return F.conv1d(yt, w_rev, groups=C).transpose(1, 2)


@torch.no_grad()
def fit_rs_lenses(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    skip_first: int = 0,
    max_docs: int = 16,
    max_seq: int = 128,
    penultimate_r: bool = True,
    inject_resid: dict[tuple[int | None, str], torch.Tensor] | None = None,
    n_probes: int | None = None,
) -> RSLenses:
    """Compute exact RelP-linearized S-lens (`K_l`) and R-lens (`J_l`) matrices `[L, d, d]`.

    - **S-lens (`K_l`)**: pushes `d` identity basis tangents (or `n_probes` orthogonalized
      Hutchinson probe directions when `n_probes < d`) forward from `embed` to each layer's
      `attn` and `mlp` inputs, averaged over valid positions `[skip_first, T - 1)` (or all if `T == 1`).
    - **R-lens (`J_l`)**: pulls `d` identity basis cotangents (or `n_probes` probes) backward from
      final pre-norm residual (or penultimate layer output when `penultimate_r=True` and `L >= 2`,
      avoiding final-block readout distortion) to each layer's `mlp` and `attn` outputs.
    - Supports `btga`, `hybrid`, `bgdn`, heterogeneous `(H_l, D_l)`, banked depth routing, and
      bridged residual injections (`inject_resid`).
    """
    dev = x.device if device is None else torch.device(device)
    acc_dt = torch.float64 if (dtype == torch.float64 and dev.type != "mps") else torch.float32
    mm_dt = torch.bfloat16 if (dtype == torch.bfloat16 and dev.type in ("cuda", "mps")) else acc_dt
    x_sub = x[:max_docs, :max_seq].to(dev)
    B, T = x_sub.shape
    L, d, M = lst.n_layers, lst.d, lst.mlp_dim
    use_br = lst.routing_block_size > 0
    K_br = lst.routing_block_size
    T_ = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=acc_dt, device=dev)

    if n_probes is not None and int(n_probes) <= 0:
        raise ValueError(f"n_probes must be >= 1, got {n_probes}")

    def _align_inj(t: torch.Tensor) -> torch.Tensor:
        out = t.detach()
        if out.ndim == 3:
            if out.shape[0] > B:
                out = out[:B]
            if out.shape[1] > T:
                out = out[:, :T]
            if out.device != dev or out.dtype != acc_dt:
                out = out.to(device=dev, dtype=acc_dt)
            if use_br and (out.shape[0] != B or out.shape[1] != T):
                out = out.expand(B, T, d)
            return out
        return out.to(device=dev, dtype=acc_dt)

    # --- Step 1: Primal forward pass caching exact per-layer RelP linearization constants ---
    if lst.vocab is not None:
        r = T_(lst.embed)[x_sub]
    else:
        r = x_sub.to(acc_dt).unsqueeze(-1) * T_(lst.embed[0])
        if lst.val_bias is not None:
            r = r + T_(lst.val_bias)
    if lst.pos_embed:
        r = r + T_(lst.pos)[:T].unsqueeze(0)

    bank_sources: list[torch.Tensor] = [r] if use_br else []
    cell_partial: torch.Tensor | None = None
    layer_lin: list[dict[str, Any]] = []
    s2_attn_t = torch.zeros((L, d), dtype=acc_dt, device=dev)
    s2_mlp_t = torch.zeros((L, d), dtype=acc_dt, device=dev)
    cov_attn_t = torch.zeros((L, d, d), dtype=acc_dt, device=dev)
    cov_mlp_t = torch.zeros((L, d, d), dtype=acc_dt, device=dev)
    mean_attn_rw_t: list[torch.Tensor | None] = []
    mean_mlp_rw_t: list[torch.Tensor | None] = []

    def _cov_only(r_t: torch.Tensor) -> torch.Tensor:
        rf = r_t.reshape(-1, d)
        C_m = (rf.T @ rf) / max(1, rf.shape[0])
        return 0.5 * (C_m + C_m.T)

    def _route_with_map(
        srcs: list[torch.Tensor], rt: tuple[np.ndarray, np.ndarray] | None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
        """Primal Block AttnRes router + exact linearization map `(w, vals, u)` with true softmax & key-norm derivative."""
        if rt is None:
            return sum(srcs[1:], srcs[0]), None
        vals = torch.stack(srcs, dim=0)  # [N, B, T, d]
        rq = T_(rt[0])                   # [d]
        rb = T_(rt[1])                   # [N]
        dots = (vals * rq).sum(dim=-1)   # [N, B, T]
        inv_r = torch.rsqrt(vals.square().mean(dim=-1) + EPS)  # [N, B, T]
        w = (dots * inv_r + rb[:, None, None]).softmax(dim=0)  # [N, B, T]
        x_out = (w.unsqueeze(-1) * vals).sum(dim=0)
        # Exact key-side logit derivative ∂ℓ_i / ∂v_i = ρ_i q - (ρ_i^3 (q · v_i) / d) v_i
        u = inv_r.unsqueeze(-1) * rq - ((inv_r ** 3) * dots / d).unsqueeze(-1) * vals
        return x_out, (w, vals, u)

    def _rmap_to_mm(
        rmap: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if rmap is None:
            return None
        w, vals, u = rmap
        if mm_dt != acc_dt:
            w = w.to(mm_dt)
            vals = vals.to(mm_dt)
            u = u.to(mm_dt)
        # Keep `vals` and `u` ONCE in `[B, T, N, d]` (and `w` in `[B, T, N]`); router JVP/VJP use zero-copy views
        vals_btnd = vals.permute(1, 2, 0, 3).contiguous()
        u_btnd = u.permute(1, 2, 0, 3).contiguous()
        w_btn = w.permute(1, 2, 0).contiguous()
        return (w_btn, vals_btnd, u_btnd)

    def _router_jvp(
        rmap: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        dv_st: torch.Tensor,
    ) -> torch.Tensor:
        """Exact forward derivative through Block AttnRes router on stacked `[B, T, N, K_dir, d]`."""
        if rmap is None:
            return dv_st.sum(dim=2)
        w_btn, vals_btnd, u_btnd = rmap
        N_r = w_btn.shape[-1]
        if N_r == 1:
            return dv_st[:, :, 0].contiguous()
        K_dir = dv_st.shape[3]
        out_t = torch.matmul(w_btn.unsqueeze(2), dv_st.flatten(-2)).squeeze(2).view(B, T, K_dir, d)
        dls = torch.matmul(dv_st, u_btnd.unsqueeze(-1)).squeeze(-1)  # [B, T, N, K_dir]
        w_btn1 = w_btn.unsqueeze(-1)
        dl_mean = (w_btn1 * dls).sum(dim=2, keepdim=True)
        dw_btkn = (w_btn1 * (dls - dl_mean)).transpose(-1, -2)  # [B, T, K_dir, N]
        out_t.add_(torch.matmul(dw_btkn, vals_btnd))
        return out_t

    def _router_vjp_new(
        rmap: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        g: torch.Tensor,
    ) -> torch.Tensor:
        """Exact reverse derivative through Block AttnRes router allocating stacked `[N, B, T, K_dir, d]`."""
        w_btn, vals_btnd, u_btnd = rmap
        gw = torch.matmul(g, vals_btnd.transpose(-1, -2))  # [B, T, K_dir, N]
        w_bt1n = w_btn.unsqueeze(2)
        gw_mean = (gw * w_bt1n).sum(dim=-1, keepdim=True)
        coeff = (w_bt1n * (gw - gw_mean)).permute(3, 0, 1, 2).unsqueeze(-1)  # [N, B, T, K_dir, 1]
        w_nbt = w_btn.permute(2, 0, 1)
        u_nbtd = u_btnd.permute(2, 0, 1, 3)
        out_st = w_nbt[:, :, :, None, None] * g.unsqueeze(0)
        out_st.addcmul_(coeff, u_nbtd[:, :, :, None, :])
        return out_st

    def _router_vjp_accum(
        rmap: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        g: torch.Tensor,
        d_banks_st: torch.Tensor,
        n_active: int,
    ) -> None:
        """In-place reverse derivative through Block AttnRes router into contiguous `d_banks_st[:n_active]`."""
        w_btn, vals_btnd, u_btnd = rmap
        gw = torch.matmul(g, vals_btnd.transpose(-1, -2))  # [B, T, K_dir, N]
        w_bt1n = w_btn.unsqueeze(2)
        gw_mean = (gw * w_bt1n).sum(dim=-1, keepdim=True)
        coeff = (w_bt1n * (gw - gw_mean)).permute(3, 0, 1, 2).unsqueeze(-1)  # [N, B, T, K_dir, 1]
        w_nbt = w_btn.permute(2, 0, 1)
        u_nbtd = u_btnd.permute(2, 0, 1, 3)
        dst = d_banks_st[:n_active]
        dst.addcmul_(w_nbt[:, :, :, None, None], g.unsqueeze(0))
        dst.addcmul_(coeff, u_nbtd[:, :, :, None, :])

    for l, ly in enumerate(lst.layers):
        H, D = ly.heads, ly.head_dim
        HD = H * D
        opens = use_br and (l % K_br == 0)
        rmap_a: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if use_br:
            attn_srcs = bank_sources if opens else [*bank_sources, cell_partial]
            r, rmap_a = _route_with_map(attn_srcs, ly.attn_router)
            mean_attn_rw_t.append(None if rmap_a is None else rmap_a[0].mean(dim=(1, 2)))
        else:
            mean_attn_rw_t.append(None)

        s2_attn_t[l] = r.square().mean(dim=(0, 1)).sqrt()
        cov_attn_t[l] = _cov_only(r)
        inv_rms_a = torch.rsqrt(r.square().mean(dim=-1, keepdim=True) + EPS)  # [B, T, 1]
        nr_a = r * inv_rms_a
        info: dict[str, Any] = {
            "mixer": ly.mixer, "opens": opens,
            "inv_rms_a": inv_rms_a.to(mm_dt), "rmap_a": _rmap_to_mm(rmap_a),
        }

        # Skip dead heads (heads with all-zero W_o); keep full head_dim `D` inside live heads for
        # Q/K (RMSNorm_D / L2Norm + B_h) and for bGDN OV (true output_norm derivative).
        live_ov_mask = ly.ov[:, :, 2].any(axis=-1)  # [H, D]
        live_heads = np.flatnonzero(live_ov_mask.any(axis=-1))
        if len(live_heads) == 0:
            attn_write = torch.zeros_like(r)
            info["has_attn"] = False
        else:
            Hl = len(live_heads)
            HlD = Hl * D

            if ly.mixer == "btga":
                # On bTGA there is no output_norm, so compacting dead OV channels inside live heads
                # is strictly exact while keeping all D channels for Q/K RMSNorm & B_h.
                per_h_cols = [np.flatnonzero(live_ov_mask[h]) for h in live_heads]
                Ol = max(len(c) for c in per_h_cols)
                N_ov = Hl * Ol
                is_full_ov = (Hl == H and Ol == D)
                if is_full_ov:
                    W_g_sub = T_(ly.ov[:, :, 0].reshape(HD, d))
                    W_v_sub = T_(ly.ov[:, :, 1].reshape(HD, d))
                    W_o_sub = T_(ly.ov[:, :, 2].reshape(HD, d))
                else:
                    Wg_np = np.zeros((Hl, Ol, d), dtype=ly.ov.dtype)
                    Wv_np = np.zeros((Hl, Ol, d), dtype=ly.ov.dtype)
                    Wo_np = np.zeros((Hl, Ol, d), dtype=ly.ov.dtype)
                    for hi, (h_orig, cols) in enumerate(zip(live_heads.tolist(), per_h_cols)):
                        nc = len(cols)
                        Wg_np[hi, :nc] = ly.ov[h_orig, cols, 0]
                        Wv_np[hi, :nc] = ly.ov[h_orig, cols, 1]
                        Wo_np[hi, :nc] = ly.ov[h_orig, cols, 2]
                    W_g_sub = T_(Wg_np.reshape(N_ov, d))
                    W_v_sub = T_(Wv_np.reshape(N_ov, d))
                    W_o_sub = T_(Wo_np.reshape(N_ov, d))

                W_q_sub = T_(ly.q[live_heads].reshape(HlD, d))
                W_k_sub = T_(ly.k[live_heads].reshape(HlD, d))
                W_vqk = torch.cat([W_v_sub, W_q_sub, W_k_sub], dim=0)  # [N_ov + 2*HlD, d]
                gamma_sub = T_(ly.gamma[live_heads])  # [Hl, D]
                B_sub = T_(ly.B[live_heads])          # [Hl, D, D]

                g_pre = nr_a @ W_g_sub.T
                v_lin, q_pre, k_pre = (nr_a @ W_vqk.T).split((N_ov, HlD, HlD), dim=-1)
                qs = F.silu(q_pre).reshape(B, T, Hl, D)
                ks = F.silu(k_pre).reshape(B, T, Hl, D)
                inv_rq = torch.rsqrt(qs.square().mean(dim=-1, keepdim=True) + EPS)  # [B, T, Hl, 1]
                inv_rk = torch.rsqrt(ks.square().mean(dim=-1, keepdim=True) + EPS)  # [B, T, Hl, 1]
                q_hat = qs * inv_rq
                q_n = q_hat * gamma_sub
                k_n = ks * inv_rk
                inv_sqrt_D = D ** -0.5
                qr_s = torch.matmul(q_n.transpose(1, 2), B_sub) * inv_sqrt_D  # [B, Hl, T, D]
                k_h = k_n.transpose(1, 2)                                     # [B, Hl, T, D]
                sc = torch.matmul(qr_s, k_h.transpose(-1, -2))
                if lst.causal:
                    cm = torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), diagonal=1)
                    sc = sc.masked_fill(cm, float("-inf"))
                A_sub = F.softmax(sc, dim=-1)                                 # [B, Hl, T, T]
                v_h = v_lin.reshape(B, T, Hl, Ol).transpose(1, 2)             # [B, Hl, T, Ol]
                o_h = torch.matmul(A_sub, v_h)                                # [B, Hl, T, Ol]
                o_flat = o_h.transpose(1, 2).reshape(B, T, N_ov)
                g_sig = torch.sigmoid(g_pre)
                act_ov = g_sig * o_flat
                attn_write = act_ov @ W_o_sub
                # True product rule on attention output gate `o * sigma(g)` (matching relp.py)
                o_gd = o_flat * g_sig * (1.0 - g_sig)
                info.update({
                    "has_attn": True, "Hl": Hl, "D": D, "Ol": Ol, "N_ov": N_ov, "HlD": HlD,
                    "nr_a": nr_a.to(mm_dt),
                    "A": A_sub.to(mm_dt), "W_g": W_g_sub.to(mm_dt), "W_vqk": W_vqk.to(mm_dt),
                    "W_o": W_o_sub.to(mm_dt),
                    "B_sub": B_sub.to(mm_dt), "gamma": gamma_sub.to(mm_dt),
                    "q_silu_d": _silu_id_deriv(q_pre).to(mm_dt),
                    "k_silu_d": _silu_id_deriv(k_pre).to(mm_dt),
                    "q_hat": q_hat.to(mm_dt), "inv_rq": inv_rq.to(mm_dt),
                    "k_n": k_n.to(mm_dt), "inv_rk": inv_rk.to(mm_dt),
                    "qr_s": qr_s.to(mm_dt), "k_h": k_h.to(mm_dt),
                    "v_h": v_h.to(mm_dt), "o_h": o_h.to(mm_dt),
                    "g_sig": g_sig.to(mm_dt), "o_gd": o_gd.to(mm_dt),
                })
            else:
                # bGDN: exact triangular unroll in `acc_dt` (fp32/fp64) on live heads `Hl` with
                # full `D` channels so `L2Norm`, `B_h`, and `output_norm` derivatives are exact.
                W_qkv = torch.cat([
                    T_(ly.q[live_heads].reshape(HlD, d)),
                    T_(ly.k[live_heads].reshape(HlD, d)),
                    T_(ly.ov[live_heads, :, 1].reshape(HlD, d)),
                ], dim=0)  # [3*HlD, d]
                W_g_sub = T_(ly.ov[live_heads, :, 0].reshape(HlD, d))
                W_o_sub = T_(ly.ov[live_heads, :, 2].reshape(HlD, d))
                W_ab = torch.cat([
                    T_(ly.a_read[live_heads]),
                    T_(ly.b_read[live_heads]),
                ], dim=0)  # [2*Hl, d]
                qkv_conv = torch.cat([
                    T_(ly.q_conv[live_heads].reshape(HlD, -1)),
                    T_(ly.k_conv[live_heads].reshape(HlD, -1)),
                    T_(ly.v_conv[live_heads].reshape(HlD, -1)),
                ], dim=0)  # [3*HlD, K]
                B_sub = T_(ly.B[live_heads])            # [Hl, D, D]
                A_log_sub = T_(ly.A_log[live_heads])    # [Hl]
                dt_bias_sub = T_(ly.dt_bias[live_heads])  # [Hl]

                qkv_lin = nr_a @ W_qkv.T
                qkv_pre = causal_depthwise_conv(qkv_lin, qkv_conv)
                q_pre, k_pre, v_pre = qkv_pre.split(HlD, dim=-1)
                q_act = F.silu(q_pre).reshape(B, T, Hl, D)
                k_act = F.silu(k_pre).reshape(B, T, Hl, D)
                v_act = F.silu(v_pre).reshape(B, T, Hl, D)

                inv_l2_q = torch.rsqrt(q_act.square().sum(dim=-1, keepdim=True) + EPS)  # [B, T, Hl, 1]
                inv_l2_k = torch.rsqrt(k_act.square().sum(dim=-1, keepdim=True) + EPS)  # [B, T, Hl, 1]
                q_u = q_act * inv_l2_q
                k_u = k_act * inv_l2_k
                inv_sqrt_D = D ** -0.5
                qr_s = torch.matmul(q_u.transpose(1, 2), B_sub) * inv_sqrt_D  # [B, Hl, T, D]
                k_h = k_u.transpose(1, 2)                                     # [B, Hl, T, D]
                v_h = v_act.transpose(1, 2)                                   # [B, Hl, T, D]

                raw_a, raw_b = (nr_a @ W_ab.T).split((Hl, Hl), dim=-1)
                decay = gdn_decay(raw_a, A_log_sub, dt_bias_sub).transpose(1, 2)  # [B, Hl, T]
                d_decay_dra = -torch.exp(A_log_sub)[None, :, None] * torch.sigmoid(
                    raw_a.transpose(1, 2) + dt_bias_sub[None, :, None]
                )
                beta = (2.0 * torch.sigmoid(raw_b)).transpose(1, 2)  # [B, Hl, T]
                dbeta_drb = beta * (1.0 - 0.5 * beta)
                gc = decay.cumsum(dim=-1)

                idx_t = torch.arange(T, device=dev)
                causal_t = idx_t[:, None] >= idx_t[None, :]
                strict_t = idx_t[:, None] > idx_t[None, :]
                gam = (gc[..., :, None] - gc[..., None, :]).masked_fill(~causal_t, float("-inf")).exp()
                gam_strict = gam * strict_t.to(acc_dt)

                kk = torch.matmul(k_h, k_h.transpose(-1, -2))
                qk_s = torch.matmul(qr_s, k_h.transpose(-1, -2))
                E_mat = kk * gam_strict  # strictly lower triangular
                W_mat = qk_s * gam       # lower triangular
                eye_t = torch.eye(T, dtype=acc_dt, device=dev)
                L_mat = eye_t + beta[..., None] * E_mat
                L_inv = _solve_triangular_lower_unit(L_mat, eye_t.expand_as(L_mat))
                P_mat = torch.matmul(W_mat, L_inv)        # [B, Hl, T, T]
                A_sub = P_mat * beta[..., None, :]        # [B, Hl, T, T]
                M_mat = L_inv * beta[..., None, :]
                u_pseudo = torch.matmul(M_mat, v_h)       # [B, Hl, T, D]
                Eu = torch.matmul(E_mat, u_pseudo)        # [B, Hl, T, D]
                r_beta = v_h - Eu                         # [B, Hl, T, D]
                o_raw_h = torch.matmul(W_mat, u_pseudo)   # [B, Hl, T, D]
                o_raw = o_raw_h.transpose(1, 2)           # [B, T, Hl, D]
                inv_rms_o = torch.rsqrt(o_raw.square().mean(dim=-1, keepdim=True) + EPS)  # [B, T, Hl, 1]
                o_norm = o_raw * inv_rms_o                # [B, T, Hl, D]

                g_pre = nr_a @ W_g_sub.T
                g_sig = torch.sigmoid(g_pre)
                o_flat = o_norm.reshape(B, T, HlD)
                act_ov = g_sig * o_flat
                attn_write = act_ov @ W_o_sub
                o_gd = o_flat * g_sig * (1.0 - g_sig)
                info.update({
                    "has_attn": True, "Hl": Hl, "D": D, "HlD": HlD,
                    "nr_a": nr_a.to(mm_dt),
                    "W_qkv": W_qkv.to(mm_dt), "W_g": W_g_sub.to(mm_dt),
                    "W_ab": W_ab.to(mm_dt), "W_o": W_o_sub.to(mm_dt),
                    "qkv_conv": qkv_conv.to(mm_dt),
                    "qkv_silu_d": _silu_id_deriv(qkv_pre).to(mm_dt),
                    "B_sub": B_sub.to(mm_dt),
                    "q_u": q_u.to(mm_dt), "inv_l2_q": inv_l2_q.to(mm_dt),
                    "k_u": k_u.to(mm_dt), "inv_l2_k": inv_l2_k.to(mm_dt),
                    "qr_s": qr_s.to(mm_dt), "k_h": k_h.to(mm_dt),
                    "beta": beta.to(mm_dt), "d_decay_dra": d_decay_dra.to(mm_dt),
                    "dbeta_drb": dbeta_drb.to(mm_dt),
                    "gam": gam.to(mm_dt), "gam_strict": gam_strict.to(mm_dt),
                    "W_mat": W_mat.to(mm_dt), "E_mat": E_mat.to(mm_dt),
                    "P_mat": P_mat.to(mm_dt), "A": A_sub.to(mm_dt),
                    "u": u_pseudo.to(mm_dt), "Eu": Eu.to(mm_dt), "r_beta": r_beta.to(mm_dt),
                    "o_raw_h": o_raw_h.to(mm_dt), "o_norm": o_norm.to(mm_dt),
                    "inv_rms_o": inv_rms_o.to(mm_dt),
                    "g_sig": g_sig.to(mm_dt), "o_gd": o_gd.to(mm_dt),
                })

        if inject_resid and (l, "attn") in inject_resid:
            attn_write = attn_write + _align_inj(inject_resid[(l, "attn")])
        r = r + attn_write
        rmap_m: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if use_br:
            cell_partial = attn_write if opens else (cell_partial + attn_write)
            mlp_srcs = [*bank_sources, cell_partial]
            r, rmap_m = _route_with_map(mlp_srcs, ly.mlp_router)
            mean_mlp_rw_t.append(None if rmap_m is None else rmap_m[0].mean(dim=(1, 2)))
        else:
            mean_mlp_rw_t.append(None)

        s2_mlp_t[l] = r.square().mean(dim=(0, 1)).sqrt()
        cov_mlp_t[l] = _cov_only(r)
        inv_rms_m = torch.rsqrt(r.square().mean(dim=-1, keepdim=True) + EPS)
        nr_m = r * inv_rms_m
        info["inv_rms_m"] = inv_rms_m.to(mm_dt)
        info["rmap_m"] = _rmap_to_mm(rmap_m)

        # Compact MLP to live non-zero rows and fuse W_mgu = cat([W_mg, W_mu])!
        live_m = (
            np.flatnonzero(ly.mlp[:, 2].any(axis=-1) & ly.mlp[:, 0].any(axis=-1) & ly.mlp[:, 1].any(axis=-1))
            if M > 0
            else np.empty(0, dtype=np.int64)
        )
        if len(live_m) > 0:
            Ml = len(live_m)
            if Ml == M:
                W_mg = T_(ly.mlp[:, 0])
                W_mu = T_(ly.mlp[:, 1])
                W_md = T_(ly.mlp[:, 2])
            else:
                W_mg = T_(ly.mlp[live_m, 0])
                W_mu = T_(ly.mlp[live_m, 1])
                W_md = T_(ly.mlp[live_m, 2])
            W_mgu = torch.cat([W_mg, W_mu], dim=0)  # [2*Ml, d]
            gm, um = (nr_m @ W_mgu.T).split(Ml, dim=-1)
            sg = F.silu(gm)
            sd_g = _silu_id_deriv(gm)
            act_m = sg * um
            mlp_write = act_m @ W_md
            r = r + mlp_write
            info.update({
                "has_mlp": True, "Ml": Ml,
                "W_mgu": W_mgu.to(mm_dt), "W_md": W_md.to(mm_dt),
                "half_sg": (0.5 * sg).to(mm_dt),
                "half_sd_g_u": (0.5 * sd_g * um).to(mm_dt),
            })
        else:
            mlp_write = None
            info["has_mlp"] = False

        if inject_resid and (l, "mlp") in inject_resid:
            inj_m = _align_inj(inject_resid[(l, "mlp")])
            mlp_write = inj_m if mlp_write is None else (mlp_write + inj_m)
            r = r + inj_m

        if use_br:
            if mlp_write is not None:
                cell_partial = cell_partial + mlp_write
            if (l + 1) % K_br == 0 or l == L - 1:
                bank_sources.append(cell_partial)
                cell_partial = None

        layer_lin.append(info)

    rmap_ro: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    if use_br:
        r_out, rmap_ro = _route_with_map(bank_sources, lst.readout_router)
        mean_ro_rw_t = None if rmap_ro is None else rmap_ro[0].mean(dim=(1, 2))
        rmap_ro = _rmap_to_mm(rmap_ro)
    else:
        r_out = r
        mean_ro_rw_t = None
    if inject_resid:
        for out_key in ((None, "output"), (-1, "output")):
            if out_key in inject_resid:
                r_out = r_out + _align_inj(inject_resid[out_key])
    s2_out_t = r_out.square().mean(dim=(0, 1)).sqrt()
    cov_out_t = _cov_only(r_out)

    # Valid position mask `[skip_first, T - 1)` (or all positions if T <= skip_first + 1)
    t_lo = min(skip_first, max(0, T - 1))
    t_hi = max(t_lo + 1, T - 1) if T > 1 else T
    pos_sl = slice(t_lo, t_hi)
    n_pos_f = float(t_hi - t_lo)

    def _mean_pos(t: torch.Tensor) -> torch.Tensor:
        return t[:, pos_sl].sum(dim=1).mean(dim=0, dtype=acc_dt) / n_pos_f

    # --- Helpers for RelP JVP (forward) & VJP (reverse) on `[B, T, K_dir, d]` ---
    # Exact 1:1 analytical match to `tga_algzoo/relp.py` rules (including A1 RMSNorm sync):
    # - LN rule on pre-sublayer residual RMSNorms (`v`, `mlp`, `q`/`k` pre-SiLU);
    # - `_scores_norm` (true-derivative RMSNorm) on un-normed bGDN `a_read`/`b_read` and BOTH
    #   bTGA and bGDN output gates `g` (A1);
    # - Identity rule on all SiLUs (`sigma(z)`);
    # - Half rule (`beta=0.5`) on SwiGLU `SiLU(g)*u`, true product rule on attention `o*sigma(g)`;
    # - True derivatives on Q/K RMSNorms, L2 norms, B_h, softmax `A`, bGDN delta recurrence,
    #   bGDN per-head `output_norm`, and Block AttnRes router key RMSNorms + softmax.
    _TT_ELEM_BUDGET = 33_554_432 if dev.type == "cuda" else 8_388_608

    def _jvp_attn(info: dict[str, Any], dx: torch.Tensor) -> torch.Tensor:
        if not info["has_attn"]:
            return torch.zeros_like(dx)
        K_dir = dx.shape[2]
        Hl, D_h = info["Hl"], info["D"]
        inv_sqrt_D = D_h ** -0.5
        inv_rms_a = info["inv_rms_a"].unsqueeze(2)
        dnr = dx * inv_rms_a  # [B, T, K_dir, d]
        nr_a = info["nr_a"].unsqueeze(2)  # [B, T, 1, d]
        dnr_exact = (dx - (nr_a * dx).sum(dim=-1, keepdim=True) * (1.0 / d) * nr_a) * inv_rms_a
        k_chunk = max(1, min(K_dir, int(_TT_ELEM_BUDGET // max(1, B * Hl * T * T))))

        if info["mixer"] == "btga":
            Ol, N_ov, HlD = info["Ol"], info["N_ov"], info["HlD"]
            dg_pre = dnr_exact @ info["W_g"].T
            dv, dq_pre, dk_pre = (dnr @ info["W_vqk"].T).split((N_ov, HlD, HlD), dim=-1)
            dqs = (dq_pre * info["q_silu_d"].unsqueeze(2)).reshape(B, T, K_dir, Hl, D_h)
            q_hat = info["q_hat"].unsqueeze(2)
            dq_hat = (dqs - (q_hat * dqs).sum(dim=-1, keepdim=True) * (1.0 / D_h) * q_hat) * info["inv_rq"].unsqueeze(2)
            dq = dq_hat * info["gamma"][None, None, None, :, :]

            dks = (dk_pre * info["k_silu_d"].unsqueeze(2)).reshape(B, T, K_dir, Hl, D_h)
            k_n = info["k_n"].unsqueeze(2)
            dk = (dks - (k_n * dks).sum(dim=-1, keepdim=True) * (1.0 / D_h) * k_n) * info["inv_rk"].unsqueeze(2)

            # [B, Hl, K_dir, T, D_h] and [B, Hl, K_dir, T, Ol]
            dq_b = dq.permute(0, 3, 2, 1, 4)
            dk_b = dk.permute(0, 3, 2, 1, 4)
            dv_b = dv.reshape(B, T, K_dir, Hl, Ol).permute(0, 3, 2, 1, 4)
            dq_s = torch.matmul(dq_b, info["B_sub"][None, :, None, :, :]) * inv_sqrt_D

            A_m = info["A"].unsqueeze(2)      # [B, Hl, 1, T, T]
            qr_s = info["qr_s"].unsqueeze(2)  # [B, Hl, 1, T, D_h]
            k_h = info["k_h"].unsqueeze(2)    # [B, Hl, 1, T, D_h]
            v_h = info["v_h"].unsqueeze(2)    # [B, Hl, 1, T, Ol]
            o_h = info["o_h"].unsqueeze(2)    # [B, Hl, 1, T, Ol]

            do_b = torch.empty_like(dv_b)
            for k0 in range(0, K_dir, k_chunk):
                k1 = min(K_dir, k0 + k_chunk)
                dS = torch.matmul(dq_s[:, :, k0:k1], k_h.transpose(-1, -2)) + torch.matmul(
                    qr_s, dk_b[:, :, k0:k1].transpose(-1, -2)
                )
                AdS = A_m * dS
                do_b[:, :, k0:k1] = (
                    torch.matmul(A_m, dv_b[:, :, k0:k1])
                    + torch.matmul(AdS, v_h)
                    - AdS.sum(dim=-1, keepdim=True) * o_h
                )

            do_flat = do_b.permute(0, 3, 2, 1, 4).reshape(B, T, K_dir, N_ov)
            d_act = dg_pre * info["o_gd"].unsqueeze(2)
            d_act.addcmul_(do_flat, info["g_sig"].unsqueeze(2))
            return d_act @ info["W_o"]

        # bGDN: exact implicit JVP of `O_raw = W u`, `L u = diag(beta) V` + true L2Norm, _scores_norm, output_norm
        HlD = info["HlD"]
        dg_pre = dnr_exact @ info["W_g"].T
        dqkv_lin = dnr @ info["W_qkv"].T
        draw_a, draw_b = (dnr_exact @ info["W_ab"].T).split((Hl, Hl), dim=-1)

        dqkv_pre = _apply_conv_linear(dqkv_lin, info["qkv_conv"])
        dqkv_pre.mul_(info["qkv_silu_d"].unsqueeze(2))
        dq_act, dk_act, dv_act = dqkv_pre.split(HlD, dim=-1)
        dq_act = dq_act.reshape(B, T, K_dir, Hl, D_h)
        dk_act = dk_act.reshape(B, T, K_dir, Hl, D_h)
        dv_act = dv_act.reshape(B, T, K_dir, Hl, D_h)

        q_u = info["q_u"].unsqueeze(2)
        k_u = info["k_u"].unsqueeze(2)
        dq_u = (dq_act - (q_u * dq_act).sum(dim=-1, keepdim=True) * q_u) * info["inv_l2_q"].unsqueeze(2)
        dk_u = (dk_act - (k_u * dk_act).sum(dim=-1, keepdim=True) * k_u) * info["inv_l2_k"].unsqueeze(2)

        dq_b = dq_u.permute(0, 3, 2, 1, 4)
        dk_b = dk_u.permute(0, 3, 2, 1, 4)
        dv_b = dv_act.permute(0, 3, 2, 1, 4)
        dq_s = torch.matmul(dq_b, info["B_sub"][None, :, None, :, :]) * inv_sqrt_D

        d_decay = draw_a.permute(0, 3, 2, 1) * info["d_decay_dra"].unsqueeze(2)  # [B, Hl, K_dir, T]
        dgc = d_decay.cumsum(dim=-1)
        dbeta = draw_b.permute(0, 3, 2, 1) * info["dbeta_drb"].unsqueeze(2)      # [B, Hl, K_dir, T]

        qr_s = info["qr_s"].unsqueeze(2)
        k_h = info["k_h"].unsqueeze(2)
        gam = info["gam"].unsqueeze(2)
        gam_s = info["gam_strict"].unsqueeze(2)
        W_m = info["W_mat"].unsqueeze(2)
        E_m = info["E_mat"].unsqueeze(2)
        P_m = info["P_mat"].unsqueeze(2)
        A_m = info["A"].unsqueeze(2)
        u_m = info["u"].unsqueeze(2)
        Eu_m = info["Eu"].unsqueeze(2)
        r_beta = info["r_beta"].unsqueeze(2)
        o_raw_h = info["o_raw_h"].unsqueeze(2)
        beta_m = info["beta"][:, :, None, :, None]  # [B, Hl, 1, T, 1]

        do_raw_b = torch.empty_like(dv_b)
        for k0 in range(0, K_dir, k_chunk):
            k1 = min(K_dir, k0 + k_chunk)
            dk_c = dk_b[:, :, k0:k1]
            dgc_c = dgc[:, :, k0:k1].unsqueeze(-1)  # [B, Hl, kc, T, 1]
            dgc_u = dgc_c * u_m
            dW_qk = (
                torch.matmul(dq_s[:, :, k0:k1], k_h.transpose(-1, -2))
                + torch.matmul(qr_s, dk_c.transpose(-1, -2))
            ) * gam
            dW_u = torch.matmul(dW_qk, u_m) + dgc_c * o_raw_h - torch.matmul(W_m, dgc_u)

            dk_k = torch.matmul(dk_c, k_h.transpose(-1, -2))
            dE_kk = (dk_k + dk_k.transpose(-1, -2)) * gam_s
            dE_u = torch.matmul(dE_kk, u_m) + dgc_c * Eu_m - torch.matmul(E_m, dgc_u)

            rhs = dbeta[:, :, k0:k1].unsqueeze(-1) * r_beta - beta_m * dE_u
            do_raw_b[:, :, k0:k1] = dW_u + torch.matmul(A_m, dv_b[:, :, k0:k1]) + torch.matmul(P_m, rhs)

        do_raw = do_raw_b.permute(0, 3, 2, 1, 4)  # [B, T, K_dir, Hl, D_h]
        o_norm = info["o_norm"].unsqueeze(2)
        do_norm = (
            do_raw - (o_norm * do_raw).sum(dim=-1, keepdim=True) * (1.0 / D_h) * o_norm
        ) * info["inv_rms_o"].unsqueeze(2)

        d_act = dg_pre * info["o_gd"].unsqueeze(2)
        d_act.addcmul_(do_norm.reshape(B, T, K_dir, HlD), info["g_sig"].unsqueeze(2))
        return d_act @ info["W_o"]

    def _vjp_attn(info: dict[str, Any], dy: torch.Tensor) -> torch.Tensor:
        if not info["has_attn"]:
            return torch.zeros_like(dy)
        K_dir = dy.shape[2]
        Hl, D_h = info["Hl"], info["D"]
        inv_sqrt_D = D_h ** -0.5
        d_act = dy @ info["W_o"].T  # [B, T, K_dir, N_ov / HlD]
        dg_pre = d_act * info["o_gd"].unsqueeze(2)
        do_flat = d_act * info["g_sig"].unsqueeze(2)
        k_chunk = max(1, min(K_dir, int(_TT_ELEM_BUDGET // max(1, B * Hl * T * T))))

        if info["mixer"] == "btga":
            Ol, N_ov, HlD = info["Ol"], info["N_ov"], info["HlD"]
            do_b = do_flat.reshape(B, T, K_dir, Hl, Ol).permute(0, 3, 2, 1, 4)

            A_m = info["A"].unsqueeze(2)
            A_T = A_m.transpose(-1, -2)
            qr_s = info["qr_s"].unsqueeze(2)
            k_h = info["k_h"].unsqueeze(2)
            v_h = info["v_h"].unsqueeze(2)
            o_h = info["o_h"].unsqueeze(2)

            dv_b = torch.empty_like(do_b)
            dq_s = torch.empty((B, Hl, K_dir, T, D_h), dtype=dy.dtype, device=dev)
            dk_b = torch.empty((B, Hl, K_dir, T, D_h), dtype=dy.dtype, device=dev)
            for k0 in range(0, K_dir, k_chunk):
                k1 = min(K_dir, k0 + k_chunk)
                do_c = do_b[:, :, k0:k1]
                dv_b[:, :, k0:k1] = torch.matmul(A_T, do_c)
                dA_c = torch.matmul(do_c, v_h.transpose(-1, -2))
                dot_do_o = (do_c * o_h).sum(dim=-1, keepdim=True)
                dS_c = A_m * (dA_c - dot_do_o)
                dq_s[:, :, k0:k1] = torch.matmul(dS_c, k_h)
                dk_b[:, :, k0:k1] = torch.matmul(dS_c.transpose(-1, -2), qr_s)

            dq = (torch.matmul(dq_s, info["B_sub"].transpose(-1, -2)[None, :, None, :, :]) * inv_sqrt_D).permute(
                0, 3, 2, 1, 4
            )
            dk = dk_b.permute(0, 3, 2, 1, 4)
            dv = dv_b.permute(0, 3, 2, 1, 4).reshape(B, T, K_dir, N_ov)

            dq_hat = dq * info["gamma"][None, None, None, :, :]
            q_hat = info["q_hat"].unsqueeze(2)
            dqs = (dq_hat - (q_hat * dq_hat).sum(dim=-1, keepdim=True) * (1.0 / D_h) * q_hat) * info["inv_rq"].unsqueeze(2)
            k_n = info["k_n"].unsqueeze(2)
            dks = (dk - (k_n * dk).sum(dim=-1, keepdim=True) * (1.0 / D_h) * k_n) * info["inv_rk"].unsqueeze(2)

            dq_pre = dqs.reshape(B, T, K_dir, HlD) * info["q_silu_d"].unsqueeze(2)
            dk_pre = dks.reshape(B, T, K_dir, HlD) * info["k_silu_d"].unsqueeze(2)
            inv_rms_a = info["inv_rms_a"].unsqueeze(2)
            dx = (torch.cat([dv, dq_pre, dk_pre], dim=-1) @ info["W_vqk"]) * inv_rms_a
            g_g_nr = dg_pre @ info["W_g"]
            nr_a = info["nr_a"].unsqueeze(2)
            dx.add_((g_g_nr - (nr_a * g_g_nr).sum(dim=-1, keepdim=True) * (1.0 / d) * nr_a) * inv_rms_a)
            return dx

        # bGDN VJP: exact transpose of `_jvp_attn`
        HlD = info["HlD"]
        gO_norm = do_flat.reshape(B, T, K_dir, Hl, D_h)
        o_norm = info["o_norm"].unsqueeze(2)
        gO_b = (
            (gO_norm - (o_norm * gO_norm).sum(dim=-1, keepdim=True) * (1.0 / D_h) * o_norm)
            * info["inv_rms_o"].unsqueeze(2)
        ).permute(0, 3, 2, 1, 4)  # [B, Hl, K_dir, T, D_h]

        qr_s = info["qr_s"].unsqueeze(2)
        k_h = info["k_h"].unsqueeze(2)
        gam = info["gam"].unsqueeze(2)
        gam_s = info["gam_strict"].unsqueeze(2)
        W_m = info["W_mat"].unsqueeze(2)
        E_m = info["E_mat"].unsqueeze(2)
        P_T = info["P_mat"].unsqueeze(2).transpose(-1, -2)
        u_T = info["u"].unsqueeze(2).transpose(-1, -2)
        r_beta = info["r_beta"].unsqueeze(2)
        beta_m = info["beta"][:, :, None, :, None]

        gV_b = torch.empty_like(gO_b)
        gQ_s = torch.empty_like(gO_b)
        gK_b = torch.empty_like(gO_b)
        g_decay = torch.empty((B, Hl, K_dir, T), dtype=dy.dtype, device=dev)
        g_beta = torch.empty((B, Hl, K_dir, T), dtype=dy.dtype, device=dev)

        for k0 in range(0, K_dir, k_chunk):
            k1 = min(K_dir, k0 + k_chunk)
            gO_c = gO_b[:, :, k0:k1]
            gP_c = torch.matmul(P_T, gO_c)
            gV_c = beta_m * gP_c
            gV_b[:, :, k0:k1] = gV_c
            g_beta[:, :, k0:k1] = (gP_c * r_beta).sum(dim=-1)

            gW_c = torch.matmul(gO_c, u_T)
            gE_c = -torch.matmul(gV_c, u_T)
            # `gam` already zeroes upper triangle; `gam_s` already zeroes upper + diagonal!
            gW_gam = gW_c * gam
            gE_gam = gE_c * gam_s
            gQ_s[:, :, k0:k1] = torch.matmul(gW_gam, k_h)
            gK_b[:, :, k0:k1] = torch.matmul(gW_gam.transpose(-1, -2), qr_s) + torch.matmul(
                gE_gam + gE_gam.transpose(-1, -2), k_h
            )
            gM_c = gW_c * W_m + gE_c * E_m
            g_gc_c = gM_c.sum(dim=-1) - gM_c.sum(dim=-2)
            g_decay[:, :, k0:k1] = g_gc_c.flip(-1).cumsum(dim=-1).flip(-1)

        g_raw_a = (g_decay * info["d_decay_dra"].unsqueeze(2)).permute(0, 3, 2, 1)  # [B, T, K_dir, Hl]
        g_raw_b = (g_beta * info["dbeta_drb"].unsqueeze(2)).permute(0, 3, 2, 1)    # [B, T, K_dir, Hl]
        gQ_u = (
            torch.matmul(gQ_s, info["B_sub"].transpose(-1, -2)[None, :, None, :, :]) * inv_sqrt_D
        ).permute(0, 3, 2, 1, 4)
        gK_u = gK_b.permute(0, 3, 2, 1, 4)
        gV_act = gV_b.permute(0, 3, 2, 1, 4)

        q_u = info["q_u"].unsqueeze(2)
        k_u = info["k_u"].unsqueeze(2)
        gQ_act = (gQ_u - (q_u * gQ_u).sum(dim=-1, keepdim=True) * q_u) * info["inv_l2_q"].unsqueeze(2)
        gK_act = (gK_u - (k_u * gK_u).sum(dim=-1, keepdim=True) * k_u) * info["inv_l2_k"].unsqueeze(2)

        gqkv_pre = torch.cat(
            [gQ_act.reshape(B, T, K_dir, HlD), gK_act.reshape(B, T, K_dir, HlD), gV_act.reshape(B, T, K_dir, HlD)],
            dim=-1,
        )
        gqkv_pre.mul_(info["qkv_silu_d"].unsqueeze(2))
        gqkv_lin = _apply_conv_transpose(gqkv_pre, info["qkv_conv"])

        inv_rms_a = info["inv_rms_a"].unsqueeze(2)
        dx = (gqkv_lin @ info["W_qkv"]) * inv_rms_a
        g_gab_nr = dg_pre @ info["W_g"] + torch.cat([g_raw_a, g_raw_b], dim=-1) @ info["W_ab"]
        nr_a = info["nr_a"].unsqueeze(2)
        dx.add_((g_gab_nr - (nr_a * g_gab_nr).sum(dim=-1, keepdim=True) * (1.0 / d) * nr_a) * inv_rms_a)
        return dx

    def _jvp_mlp(info: dict[str, Any], dx: torch.Tensor) -> torch.Tensor:
        if not info["has_mlp"]:
            return torch.zeros_like(dx)
        Ml = info["Ml"]
        dnr = dx * info["inv_rms_m"].unsqueeze(2)
        dg_m, du_m = (dnr @ info["W_mgu"].T).split(Ml, dim=-1)
        dg_m.mul_(info["half_sd_g_u"].unsqueeze(2)).addcmul_(du_m, info["half_sg"].unsqueeze(2))
        return dg_m @ info["W_md"]

    def _vjp_mlp(info: dict[str, Any], dy: torch.Tensor) -> torch.Tensor:
        if not info["has_mlp"]:
            return torch.zeros_like(dy)
        Ml = info["Ml"]
        d_act = dy @ info["W_md"].T
        W_mg, W_mu = info["W_mgu"].split(Ml, dim=0)
        dx = (d_act * info["half_sd_g_u"].unsqueeze(2)) @ W_mg
        d_act.mul_(info["half_sg"].unsqueeze(2))
        dx.add_(d_act @ W_mu)
        return dx.mul_(info["inv_rms_m"].unsqueeze(2))

    # Chunk basis/probe directions `K_dir` so peak memory stays modest even at large `d` & `n_banks_br`!
    # Accumulate all S/R matrices strictly ON-DEVICE in `acc_dt` (fp32/fp64) with ONE final `.cpu().numpy()`!
    n_banks_br = len(bank_sources) if use_br else 0
    use_probes = (n_probes is not None) and (int(n_probes) < d)
    n_dirs = int(n_probes) if use_probes else d
    mm_elem_bytes = torch.empty((), dtype=mm_dt).element_size()
    dim_budget = 131072 if dev.type == "cuda" else 65536
    dim_batch = min(n_dirs, max(16, int(dim_budget // max(1, B * T))))
    if use_br and n_banks_br > 0:
        br_max_bytes = 256 * 1024 * 1024  # keep b_srcs_st / d_banks_st well under 512 MB
        per_dir_bytes = max(1, n_banks_br * B * T * d * mm_elem_bytes)
        dim_batch = min(dim_batch, max(1, int(br_max_bytes // per_dir_bytes)))

    Z_probes: torch.Tensor | None = None
    probe_scale: float = 1.0
    if use_probes:
        # Deterministic Haar-orthonormal probe basis Z [P, d] with E[(d/P) Z^T Z] = I_d
        gen_p = torch.Generator(device="cpu").manual_seed(0)
        G_p = torch.randn((d, n_dirs), generator=gen_p, dtype=torch.float64)
        Q_p, R_p = torch.linalg.qr(G_p, mode="reduced")
        Q_p = Q_p * torch.where(R_p.diagonal() >= 0, 1.0, -1.0)
        Z_probes = Q_p.T.to(device=dev, dtype=acc_dt)  # [n_dirs, d]
        probe_scale = float(d) / float(n_dirs)

    S_attn_t = torch.zeros((L, d, d), dtype=acc_dt, device=dev)
    S_mlp_t = torch.zeros((L, d, d), dtype=acc_dt, device=dev)
    S_out_t = torch.zeros((d, d), dtype=acc_dt, device=dev)
    R_attn_t = torch.zeros((L, d, d), dtype=acc_dt, device=dev)
    R_mlp_t = torch.zeros((L, d, d), dtype=acc_dt, device=dev)

    # --- Step 2: Forward S-lens sweep (`embed` basis/probes -> each layer's attn & mlp inputs) ---
    for c0 in range(0, n_dirs, dim_batch):
        c1 = min(n_dirs, c0 + dim_batch)
        K_dir = c1 - c0
        dx = torch.zeros((B, T, K_dir, d), dtype=mm_dt, device=dev)
        if use_probes:
            assert Z_probes is not None
            Z_c = Z_probes[c0:c1]  # [K_dir, d] in acc_dt
            dx[:, pos_sl] = Z_c.to(mm_dt)
        else:
            Z_c = None
            ar = torch.arange(K_dir, device=dev)
            dx[:, pos_sl, ar, c0 + ar] = 1.0
        if use_br:
            b_srcs_st = torch.empty((B, T, n_banks_br, K_dir, d), dtype=mm_dt, device=dev)
            b_srcs_st[:, :, 0].copy_(dx)
            n_fin = 1
            for l, info in enumerate(layer_lin):
                n_a = n_fin if info["opens"] else (n_fin + 1)
                dx = _router_jvp(info["rmap_a"], b_srcs_st[:, :, :n_a])
                if use_probes:
                    assert Z_c is not None
                    S_attn_t[l].addmm_(_mean_pos(dx).T, Z_c, alpha=probe_scale)
                else:
                    S_attn_t[l, :, c0:c1] = _mean_pos(dx).T
                dw_a = _jvp_attn(info, dx)
                if info["opens"]:
                    b_srcs_st[:, :, n_fin].copy_(dw_a)
                else:
                    b_srcs_st[:, :, n_fin].add_(dw_a)
                dx = _router_jvp(info["rmap_m"], b_srcs_st[:, :, : n_fin + 1])
                if use_probes:
                    assert Z_c is not None
                    S_mlp_t[l].addmm_(_mean_pos(dx).T, Z_c, alpha=probe_scale)
                else:
                    S_mlp_t[l, :, c0:c1] = _mean_pos(dx).T
                dw_m = _jvp_mlp(info, dx)
                b_srcs_st[:, :, n_fin].add_(dw_m)
                if (l + 1) % K_br == 0 or l == L - 1:
                    n_fin += 1
            dx_ro = _router_jvp(rmap_ro, b_srcs_st)
            if use_probes:
                assert Z_c is not None
                S_out_t.addmm_(_mean_pos(dx_ro).T, Z_c, alpha=probe_scale)
            else:
                S_out_t[:, c0:c1] = _mean_pos(dx_ro).T
            del b_srcs_st
        else:
            for l, info in enumerate(layer_lin):
                if use_probes:
                    assert Z_c is not None
                    S_attn_t[l].addmm_(_mean_pos(dx).T, Z_c, alpha=probe_scale)
                else:
                    S_attn_t[l, :, c0:c1] = _mean_pos(dx).T
                dx = dx + _jvp_attn(info, dx)
                if use_probes:
                    assert Z_c is not None
                    S_mlp_t[l].addmm_(_mean_pos(dx).T, Z_c, alpha=probe_scale)
                else:
                    S_mlp_t[l, :, c0:c1] = _mean_pos(dx).T
                dx = dx + _jvp_mlp(info, dx)
            if use_probes:
                assert Z_c is not None
                S_out_t.addmm_(_mean_pos(dx).T, Z_c, alpha=probe_scale)
            else:
                S_out_t[:, c0:c1] = _mean_pos(dx).T

    # --- Step 3: Reverse R-lens sweep (final/penultimate pre-norm basis/probes -> each layer's mlp & attn outputs) ---
    r_stop_layer = (L - 1) if (penultimate_r and L >= 2 and not use_br) else L
    if not use_br and r_stop_layer < L:
        eye_d = torch.eye(d, dtype=acc_dt, device=dev)
        R_mlp_t[r_stop_layer:] = eye_d
        R_attn_t[r_stop_layer:] = eye_d

    for c0 in range(0, n_dirs, dim_batch):
        c1 = min(n_dirs, c0 + dim_batch)
        K_dir = c1 - c0
        dy = torch.zeros((B, T, K_dir, d), dtype=mm_dt, device=dev)
        if use_probes:
            assert Z_probes is not None
            Z_c = Z_probes[c0:c1]
            dy[:, pos_sl] = Z_c.to(mm_dt)
        else:
            Z_c = None
            ar = torch.arange(K_dir, device=dev)
            dy[:, pos_sl, ar, c0 + ar] = 1.0

        if use_br:
            if rmap_ro is not None:
                d_banks_st = _router_vjp_new(rmap_ro, dy)
            else:
                d_banks_st = dy.unsqueeze(0).expand(n_banks_br, B, T, K_dir, d).contiguous()
            d_cell: torch.Tensor | None = None
            bank_ptr = n_banks_br - 1
            for l in range(L - 1, -1, -1):
                info = layer_lin[l]
                if (l + 1) % K_br == 0 or l == L - 1:
                    d_cell = d_banks_st[bank_ptr]
                    bank_ptr -= 1
                assert d_cell is not None
                if use_probes:
                    assert Z_c is not None
                    R_mlp_t[l].addmm_(Z_c.T, _mean_pos(d_cell), alpha=probe_scale)
                else:
                    R_mlp_t[l, c0:c1, :] = _mean_pos(d_cell)
                dy_m_in = _vjp_mlp(info, d_cell)
                n_s = bank_ptr + 1
                if info["rmap_m"] is not None:
                    _router_vjp_accum(info["rmap_m"], dy_m_in, d_banks_st, n_s + 1)
                else:
                    d_banks_st[: n_s + 1].add_(dy_m_in.unsqueeze(0))
                if use_probes:
                    assert Z_c is not None
                    R_attn_t[l].addmm_(Z_c.T, _mean_pos(d_cell), alpha=probe_scale)
                else:
                    R_attn_t[l, c0:c1, :] = _mean_pos(d_cell)
                dy_a_in = _vjp_attn(info, d_cell)
                n_a_act = n_s if info["opens"] else (n_s + 1)
                if info["rmap_a"] is not None:
                    _router_vjp_accum(info["rmap_a"], dy_a_in, d_banks_st, n_a_act)
                else:
                    d_banks_st[:n_a_act].add_(dy_a_in.unsqueeze(0))
            del d_banks_st
        else:
            for l in range(r_stop_layer - 1, -1, -1):
                info = layer_lin[l]
                if use_probes:
                    assert Z_c is not None
                    R_mlp_t[l].addmm_(Z_c.T, _mean_pos(dy), alpha=probe_scale)
                else:
                    R_mlp_t[l, c0:c1, :] = _mean_pos(dy)
                dy.add_(_vjp_mlp(info, dy))
                if use_probes:
                    assert Z_c is not None
                    R_attn_t[l].addmm_(Z_c.T, _mean_pos(dy), alpha=probe_scale)
                else:
                    R_attn_t[l, c0:c1, :] = _mean_pos(dy)
                dy.add_(_vjp_attn(info, dy))

    # Batched device -> host transfers (2 syncs total for all matrices, coordinate scales, and router weights)!
    mats_all = torch.stack(
        [S_attn_t, S_mlp_t, R_attn_t, R_mlp_t, cov_attn_t, cov_mlp_t], dim=0
    ).cpu().numpy().astype(np.float64)
    S_attn, S_mlp, R_attn, R_mlp, cov_attn, cov_mlp = (mats_all[i] for i in range(6))

    vec_parts: list[torch.Tensor] = [
        s2_attn_t.reshape(-1), s2_mlp_t.reshape(-1), s2_out_t,
        S_out_t.reshape(-1), cov_out_t.reshape(-1),
    ]
    attn_rw_lens: list[int | None] = []
    for t in mean_attn_rw_t:
        if t is None:
            attn_rw_lens.append(None)
        else:
            attn_rw_lens.append(int(t.numel()))
            vec_parts.append(t)
    mlp_rw_lens: list[int | None] = []
    for t in mean_mlp_rw_t:
        if t is None:
            mlp_rw_lens.append(None)
        else:
            mlp_rw_lens.append(int(t.numel()))
            vec_parts.append(t)
    ro_rw_len: int | None = None
    if mean_ro_rw_t is not None:
        ro_rw_len = int(mean_ro_rw_t.numel())
        vec_parts.append(mean_ro_rw_t)

    vecs_np = torch.cat(vec_parts, dim=0).cpu().numpy()
    off = 0
    s2_attn = vecs_np[off : off + L * d].reshape(L, d).astype(np.float64)
    off += L * d
    s2_mlp = vecs_np[off : off + L * d].reshape(L, d).astype(np.float64)
    off += L * d
    s2_out = vecs_np[off : off + d].astype(np.float64)
    off += d
    S_out = vecs_np[off : off + d * d].reshape(d, d).astype(np.float64)
    off += d * d
    cov_out = vecs_np[off : off + d * d].reshape(d, d).astype(np.float64)
    off += d * d
    mean_attn_rw: list[np.ndarray | None] = []
    for n_el in attn_rw_lens:
        if n_el is None:
            mean_attn_rw.append(None)
        else:
            mean_attn_rw.append(vecs_np[off : off + n_el].copy())
            off += n_el
    mean_mlp_rw: list[np.ndarray | None] = []
    for n_el in mlp_rw_lens:
        if n_el is None:
            mean_mlp_rw.append(None)
        else:
            mean_mlp_rw.append(vecs_np[off : off + n_el].copy())
            off += n_el
    if ro_rw_len is None:
        mean_ro_rw = None
    else:
        mean_ro_rw = vecs_np[off : off + ro_rw_len].copy()

    return RSLenses(
        S_attn=S_attn, S_mlp=S_mlp, R_attn=R_attn, R_mlp=R_mlp,
        s2_attn=s2_attn, s2_mlp=s2_mlp, s2_out=s2_out,
        cov_attn=cov_attn, cov_mlp=cov_mlp,
        cov_out=cov_out, S_out=S_out,
        mean_readout_rw=mean_ro_rw, mean_attn_rw=mean_attn_rw, mean_mlp_rw=mean_mlp_rw,
    )

