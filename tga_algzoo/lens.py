"""Exact RelP R-lens, S-lens, bGDN delta-rule unrolling, and unit-to-unit circuit edges (`tga_algzoo/lens.py`).

Brings `neuron-lens`-style unit-level mechanistic reading natively onto `etaoin` `Listing`s across
`btga`, `hybrid`, and `bgdn` (including heterogeneous `(H_l, D_l)` and banked depth routing):

- **`unroll_bgdn_layer`**: Exact closed-form triangular solve (`A_gdn = W L^{-1} diag(β)`) matching
  `gdn_recurrence` to machine precision, yielding exact per-position transport weights `A_gdn` and
  pseudo-values `u = L^{-1} diag(β) v` for per-QK-slot -> OV neuron attribution.
- **`fit_rs_lenses`**: Vectorized RelP-linearized forward (**S-lens** `K_l`: `embed -> site`) and
  reverse (**R-lens** `J_l`: `site -> final pre-norm residual`) Jacobian transport matrices (`[d, d]`
  per site), plus per-site RMS residual metrics `s2` and mean banked-routing weights.
- **`trace_unit_edges`**: Metric-weighted direct composition edges between upstream writer poles
  (MLP `±`, OV `±`) and downstream reader poles (MLP `±`, OV `v`/`g`, Q/K attention neurons),
  accounting for banked depth routing when `routing_block_size > 0`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import asm, interp
from .gdn_ops import causal_depthwise_conv, gdn_decay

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
    L_inv = torch.linalg.solve_triangular(L_mat, eye_b, upper=False, unitriangular=True)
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


def polar_matrix(K: np.ndarray, *, floor_frac: float = LENS_FLOOR) -> np.ndarray:
    """`[d, d]` float64 polar whitener `(K Kᵀ + floor·I)^(-1/2)` at unit mean diagonal.

    Removes S-lens stretch (p = 1/2 midpoint between transpose and inverse) while keeping the
    null space bounded and preserving strict orthogonal-frame invariance (`K -> Q K Qᵀ`).
    """
    Kd = K.astype(np.float64)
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
        gram = torch.zeros((d, d), dtype=torch.float64, device="cpu")
        total = torch.zeros(d, dtype=torch.float64, device="cpu")
        for s in range(0, C, chunk):
            u = W_U[s : s + chunk].detach().float()
            gram += (u.T @ u).cpu().double()
            total += u.sum(dim=0).cpu().double()
        mean = total / max(1, C)
        return (gram - C * torch.outer(mean, mean)).numpy()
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
) -> np.ndarray:
    """`[d, d]` float64 R-lens read metric `G = S # Q⁻¹ = S^(1/2) (S^(1/2) Q S^(1/2) + floor·I)^(-1/2) S^(1/2)`.

    Here `Q = Jᵀ (W̄_Uᵀ W̄_U) J` is the centered readout Gram pulled back through R-lens `J`, and
    `S_cov` is the site's residual covariance `Σ` (which reduces identically to `diag(s²)` in a
    canonical diagonal basis while staying strictly invariant to any orthogonal rotation `Q`).
    Floors eigenvalues at `floor_frac` of the mean excluding the loudest (offset) mode.
    """
    Jd = J.astype(np.float64)
    Sd = 0.5 * (S_cov.astype(np.float64) + S_cov.astype(np.float64).T)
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

    Separates input basis `(tok V)` from output basis `(out C)` using `neuron-lens`'s polar and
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
    inv_cov_attn: np.ndarray | None = None  # [L, d, d] eigenvalue-floored Σ^{-1} at `L attn input`
    inv_cov_mlp: np.ndarray | None = None   # [L, d, d] eigenvalue-floored Σ^{-1} at `L mlp input`
    mean_readout_rw: np.ndarray | None = None  # [n_banks] mean readout router weights (if block-routing)
    mean_attn_rw: list[np.ndarray | None] = field(default_factory=list)
    mean_mlp_rw: list[np.ndarray | None] = field(default_factory=list)
    _polar_cache: dict[tuple[int, str], np.ndarray] = field(default_factory=dict, repr=False)
    _gram_cache: dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    _read_metric_cache: dict[tuple[int, str, int], np.ndarray] = field(default_factory=dict, repr=False)

    def _mat_pair(self, l: int, site: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        if site == "attn":
            return (
                self.S_attn[l],
                self.R_attn[l],
                None if self.cov_attn is None else self.cov_attn[l],
                None if self.inv_cov_attn is None else self.inv_cov_attn[l],
            )
        return (
            self.S_mlp[l],
            self.R_mlp[l],
            None if self.cov_mlp is None else self.cov_mlp[l],
            None if self.inv_cov_mlp is None else self.inv_cov_mlp[l],
        )

    @staticmethod
    def _proj(W: np.ndarray | torch.Tensor, v: np.ndarray) -> np.ndarray:
        if isinstance(W, torch.Tensor):
            vt = torch.as_tensor(v.astype(np.float32), device=W.device, dtype=W.dtype)
            return (W @ vt).detach().float().cpu().numpy()
        return (W.astype(np.float64) @ v.astype(np.float64)).astype(np.float32)

    def s_read(self, l: int, site: str, w_read: np.ndarray, W_E: np.ndarray | torch.Tensor) -> np.ndarray:
        """Project unit read covector `w_read` `[d]` into input token space `(tok V)` via S-lens."""
        S, _, _, _ = self._mat_pair(l, site)
        return self._proj(W_E, S.T @ w_read.astype(np.float64))

    def s_write(self, l: int, site: str, w_write: np.ndarray, W_E: np.ndarray | torch.Tensor) -> np.ndarray:
        """Project unit write vector `w_write` `[d]` into input token space `(tok V)` via `polar(S_l)`."""
        S, _, _, _ = self._mat_pair(l, site)
        key = (l, site)
        P = self._polar_cache.get(key)
        if P is None:
            P = polar_matrix(S)
            self._polar_cache[key] = P
        return self._proj(W_E, S.T @ (P @ w_write.astype(np.float64)))

    def r_read(self, l: int, site: str, w_read: np.ndarray, W_U: np.ndarray | torch.Tensor) -> np.ndarray:
        """Project unit read covector `w_read` `[d]` into draft output space `(out C)` via `read_metric` (`Σ # Q⁻¹`)."""
        _, R, cov, _ = self._mat_pair(l, site)
        w_key = id(W_U)
        gram = self._gram_cache.get(w_key)
        if gram is None:
            gram = readout_gram(W_U)
            self._gram_cache[w_key] = gram
        m_key = (l, site, w_key)
        G = self._read_metric_cache.get(m_key)
        if G is None:
            S_cov = cov if cov is not None else np.diag((self.s2_attn[l] if site == "attn" else self.s2_mlp[l]) ** 2)
            G = read_metric_matrix(R, S_cov, gram)
            self._read_metric_cache[m_key] = G
        return self._proj(W_U, R @ (G @ w_read.astype(np.float64)))

    def r_write(self, l: int, site: str, w_write: np.ndarray, W_U: np.ndarray | torch.Tensor) -> np.ndarray:
        """Project unit write vector `w_write` `[d]` into output logit space `(out C)` via R-lens."""
        _, R, _, _ = self._mat_pair(l, site)
        return self._proj(W_U, R @ w_write.astype(np.float64))


def _silu_deriv(x: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(x)
    return s * (1.0 + x * (1.0 - s))


def _apply_conv_linear(x: torch.Tensor, conv_w: torch.Tensor) -> torch.Tensor:
    """Linear depthwise causal conv on `[N, T, C]` with `conv_w` `[C, K]` (identical to `causal_depthwise_conv`)."""
    N, T, C = x.shape
    K = conv_w.shape[-1]
    xt = x.transpose(1, 2)  # [N, C, T]
    if K > 1:
        xt = F.pad(xt, (K - 1, 0))
    return F.conv1d(xt, conv_w[:, None, :], groups=C).transpose(1, 2)


def _apply_conv_transpose(y: torch.Tensor, conv_w: torch.Tensor) -> torch.Tensor:
    """Exact transpose (anti-causal) of depthwise causal conv on `[N, T, C]` with `conv_w` `[C, K]`."""
    N, T, C = y.shape
    K = conv_w.shape[-1]
    yt = y.transpose(1, 2)  # [N, C, T]
    if K > 1:
        yt = F.pad(yt, (0, K - 1))
    # Reverse kernel along tap axis for transpose of causal conv
    w_rev = torch.flip(conv_w, dims=[-1])[:, None, :]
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
) -> RSLenses:
    """Compute exact RelP-linearized S-lens (`K_l`) and R-lens (`J_l`) matrices `[L, d, d]`.

    - **S-lens (`K_l`)**: pushes `d` identity basis tangents forward from `embed` to each layer's
      `attn` and `mlp` inputs, averaged over valid positions `[skip_first, T - 1)` (or all if `T == 1`).
    - **R-lens (`J_l`)**: pulls `d` identity basis cotangents backward from final pre-norm residual
      (or penultimate layer output when `penultimate_r=True` and `L >= 2`, avoiding final-block
      readout distortion) to each layer's `mlp` and `attn` outputs.
    - Supports `btga`, `hybrid`, `bgdn`, heterogeneous `(H_l, D_l)`, and banked depth routing!
    """
    dev = x.device if device is None else torch.device(device)
    calc_dt = torch.float64 if (dtype == torch.float64 and dev.type != "mps") else torch.float32
    x_sub = x[:max_docs, :max_seq].to(dev)
    B, T = x_sub.shape
    L, d, M = lst.n_layers, lst.d, lst.mlp_dim
    use_br = lst.routing_block_size > 0
    K_br = lst.routing_block_size
    T_ = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=calc_dt, device=dev)

    # --- Step 1: Primal forward pass caching exact per-layer RelP linearization constants ---
    if lst.vocab is not None:
        r = T_(lst.embed)[x_sub]
    else:
        r = x_sub.to(calc_dt).unsqueeze(-1) * T_(lst.embed[0])
        if lst.val_bias is not None:
            r = r + T_(lst.val_bias)
    if lst.pos_embed:
        r = r + T_(lst.pos)[:T].unsqueeze(0)

    bank_sources: list[torch.Tensor] = [r] if use_br else []
    cell_partial: torch.Tensor | None = None
    layer_lin: list[dict[str, Any]] = []
    s2_attn = np.zeros((L, d), dtype=np.float64)
    s2_mlp = np.zeros((L, d), dtype=np.float64)
    cov_attn = np.zeros((L, d, d), dtype=np.float64)
    cov_mlp = np.zeros((L, d, d), dtype=np.float64)
    inv_cov_attn = np.zeros((L, d, d), dtype=np.float64)
    inv_cov_mlp = np.zeros((L, d, d), dtype=np.float64)
    mean_attn_rw: list[np.ndarray | None] = []
    mean_mlp_rw: list[np.ndarray | None] = []

    def _cov_and_inv(r_t: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        rf = r_t.reshape(-1, d).to(torch.float64 if dev.type != "mps" else torch.float32)
        C_m = ((rf.T @ rf) / max(1, rf.shape[0])).cpu().numpy().astype(np.float64)
        C_s = 0.5 * (C_m + C_m.T)
        eig, U = np.linalg.eigh(C_s)
        eig = np.maximum(eig, 0.0)
        fl = max(1e-6, LENS_FLOOR * float(eig.mean()))
        inv_C = (U * (1.0 / (eig + fl))[None, :]) @ U.T
        return C_s, inv_C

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

    def _router_jvp(
        rmap: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        dv_list: list[torch.Tensor],
    ) -> torch.Tensor:
        """Exact forward derivative through Block AttnRes router: dx = Σ_i (w_i dv_i + w_i (dℓ_i - Σ_k w_k dℓ_k) v_i)."""
        if rmap is None:
            return sum(dv_list[1:], dv_list[0])
        w, vals, u = rmap  # w: [N, B, T], vals/u: [N, B, T, d]
        out_t = torch.zeros_like(dv_list[0])
        dls: list[torch.Tensor] = []
        dl_mean = torch.zeros(dv_list[0].shape[:-1], dtype=dv_list[0].dtype, device=dv_list[0].device)
        for i, dvi in enumerate(dv_list):
            wi = w[i].unsqueeze(-1)  # [B, T, 1]
            out_t = out_t + wi.unsqueeze(-1) * dvi
            dli = (dvi * u[i].unsqueeze(2)).sum(dim=-1)  # [B, T, K]
            dls.append(dli)
            dl_mean = dl_mean + wi * dli
        for i, dli in enumerate(dls):
            dw_i = w[i].unsqueeze(-1) * (dli - dl_mean)  # [B, T, K]
            out_t = out_t + dw_i.unsqueeze(-1) * vals[i].unsqueeze(2)
        return out_t

    def _router_vjp(
        rmap: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        g: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Exact reverse derivative through Block AttnRes router: dv_i = w_i g + w_i (gw_i - Σ_k w_k gw_k) u_i."""
        if rmap is None:
            return [g.clone()]
        w, vals, u = rmap
        N = w.shape[0]
        gws = [(g * vals[i].unsqueeze(2)).sum(dim=-1) for i in range(N)]  # each [B, T, K]
        gw_mean = sum(w[i].unsqueeze(-1) * gws[i] for i in range(N))
        return [
            w[i].unsqueeze(-1).unsqueeze(-1) * g
            + (w[i].unsqueeze(-1) * (gws[i] - gw_mean)).unsqueeze(-1) * u[i].unsqueeze(2)
            for i in range(N)
        ]

    for l, ly in enumerate(lst.layers):
        H, D = ly.heads, ly.head_dim
        HD = H * D
        opens = use_br and (l % K_br == 0)
        rmap_a: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if use_br:
            attn_srcs = bank_sources if opens else [*bank_sources, cell_partial]
            r, rmap_a = _route_with_map(attn_srcs, ly.attn_router)
            mean_attn_rw.append(None if rmap_a is None else rmap_a[0].mean(dim=(1, 2)).cpu().numpy())
        else:
            mean_attn_rw.append(None)

        s2_attn[l] = r.square().mean(dim=(0, 1)).sqrt().cpu().numpy()
        cov_attn[l], inv_cov_attn[l] = _cov_and_inv(r)
        inv_rms_a = torch.rsqrt(r.square().mean(dim=-1, keepdim=True) + EPS)  # [B, T, 1]
        nr_a = r * inv_rms_a
        info: dict[str, Any] = {
            "mixer": ly.mixer, "H": H, "D": D, "opens": opens,
            "inv_rms_a": inv_rms_a, "rmap_a": rmap_a,
        }

        W_g = T_(ly.ov[:, :, 0].reshape(HD, d))
        W_v = T_(ly.ov[:, :, 1].reshape(HD, d))
        W_o = T_(ly.ov[:, :, 2].reshape(HD, d))
        if ly.mixer == "btga":
            q_pre = nr_a @ T_(ly.q.reshape(HD, d)).T
            k_pre = nr_a @ T_(ly.k.reshape(HD, d)).T
            q_a = F.silu(q_pre).reshape(B, T, H, D)
            k_a = F.silu(k_pre).reshape(B, T, H, D)
            q_n = F.rms_norm(q_a, (D,), None, EPS) * T_(ly.gamma)
            k_n = F.rms_norm(k_a, (D,), None, EPS)
            qr = torch.matmul(q_n.transpose(1, 2), T_(ly.B))
            sc = torch.matmul(qr, k_n.transpose(1, 2).transpose(-1, -2)) * (D ** -0.5)
            if lst.causal:
                cm = torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), diagonal=1)
                sc = sc.masked_fill(cm, float("-inf"))
            A_m = F.softmax(sc, dim=-1)  # [B, H, T, T]
            v_h = (nr_a @ W_v.T).reshape(B, T, H, D)
            o_h = torch.matmul(A_m, v_h.transpose(1, 2)).transpose(1, 2).reshape(B, T, HD)
            g_pre = nr_a @ W_g.T
            g_sig = torch.sigmoid(g_pre)
            act_ov = g_sig * o_h
            attn_write = act_ov @ W_o
            info.update({
                "A": A_m, "W_g": W_g, "W_v": W_v, "W_o": W_o,
                "g_sig": g_sig, "g_deriv": g_sig * (1.0 - g_sig), "o_h": o_h,
            })
        else:
            un = unroll_bgdn_layer(ly, r, eps=EPS)
            o_n = (un.o_raw * un.inv_rms_o).reshape(B, T, HD)
            g_sig = torch.sigmoid(un.g_pre)
            act_ov = g_sig * o_n
            attn_write = act_ov @ W_o
            info.update({
                "A": un.A, "W_g": W_g, "W_v": W_v, "W_o": W_o,
                "v_conv": T_(ly.v_conv.reshape(HD, -1)),
                "v_silu_d": _silu_deriv(un.v_pre),
                "inv_rms_o": un.inv_rms_o,  # [B, T, H, 1]
                "g_sig": g_sig, "g_deriv": g_sig * (1.0 - g_sig), "o_h": o_n,
            })

        r = r + attn_write
        rmap_m: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if use_br:
            cell_partial = attn_write if opens else (cell_partial + attn_write)
            mlp_srcs = [*bank_sources, cell_partial]
            r, rmap_m = _route_with_map(mlp_srcs, ly.mlp_router)
            mean_mlp_rw.append(None if rmap_m is None else rmap_m[0].mean(dim=(1, 2)).cpu().numpy())
        else:
            mean_mlp_rw.append(None)

        s2_mlp[l] = r.square().mean(dim=(0, 1)).sqrt().cpu().numpy()
        cov_mlp[l], inv_cov_mlp[l] = _cov_and_inv(r)
        inv_rms_m = torch.rsqrt(r.square().mean(dim=-1, keepdim=True) + EPS)
        nr_m = r * inv_rms_m
        info["inv_rms_m"] = inv_rms_m
        info["rmap_m"] = rmap_m

        if M > 0 and ly.mlp[:, 2].any():
            W_mg = T_(ly.mlp[:, 0])
            W_mu = T_(ly.mlp[:, 1])
            W_md = T_(ly.mlp[:, 2])
            gm = nr_m @ W_mg.T
            um = nr_m @ W_mu.T
            sg = F.silu(gm)
            sd_g = _silu_deriv(gm)
            act_m = sg * um
            mlp_write = act_m @ W_md
            r = r + mlp_write
            info.update({
                "has_mlp": True, "W_mg": W_mg, "W_mu": W_mu, "W_md": W_md,
                "sg": sg, "sd_g_u": sd_g * um,
            })
        else:
            mlp_write = None
            info["has_mlp"] = False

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
        mean_ro_rw = None if rmap_ro is None else rmap_ro[0].mean(dim=(1, 2)).cpu().numpy()
    else:
        r_out = r
        mean_ro_rw = None
    s2_out = r_out.square().mean(dim=(0, 1)).sqrt().cpu().numpy()

    # Valid position mask `[skip_first, T - 1)` (or all positions if T <= skip_first + 1)
    t_lo = min(skip_first, max(0, T - 1))
    t_hi = max(t_lo + 1, T - 1) if T > 1 else T
    pos_sl = slice(t_lo, t_hi)

    # --- Helpers for RelP JVP (forward) & VJP (reverse) on `[B, T, d, K_dir]` ---
    # Represent batched tangent/cotangent tensor as `[B, T, K_dir, d]` -> linear maps apply on last dim `d`!
    def _jvp_attn(info: dict[str, Any], dx: torch.Tensor) -> torch.Tensor:
        # dx: [B, T, K, d] -> returns d_write [B, T, K, d]
        K_dir = dx.shape[2]
        H, D = info["H"], info["D"]
        HD = H * D
        dnr = dx * info["inv_rms_a"].unsqueeze(2)  # [B, T, K, d]
        # Gate path: 0.5 * (o_h * g' * (dnr @ W_g.T)) @ W_o
        dg = (dnr @ info["W_g"].T) * (0.5 * info["o_h"] * info["g_deriv"]).unsqueeze(2)
        # Value path:
        dv = dnr @ info["W_v"].T  # [B, T, K, HD]
        if info["mixer"] == "bgdn":
            # Causal depthwise conv on [B*K, T, HD]
            dv_c = _apply_conv_linear(dv.permute(0, 2, 1, 3).reshape(B * K_dir, T, HD), info["v_conv"])
            dv_c = dv_c.reshape(B, K_dir, T, HD).permute(0, 2, 1, 3)
            dv = dv_c * info["v_silu_d"].unsqueeze(2)
        # Apply A [B, H, T, T] to dv [B, T, K, H, D] -> [B, H, T, K*D]
        dv_h = dv.reshape(B, T, K_dir, H, D).permute(0, 3, 1, 2, 4).reshape(B, H, T, K_dir * D)
        do_h = torch.matmul(info["A"], dv_h).reshape(B, H, T, K_dir, D).permute(0, 2, 3, 1, 4)
        if info["mixer"] == "bgdn":
            do_h = do_h * info["inv_rms_o"].unsqueeze(2)  # [B, T, 1, H, 1]
        do_flat = do_h.reshape(B, T, K_dir, HD) * (0.5 * info["g_sig"]).unsqueeze(2)
        return (dg + do_flat) @ info["W_o"]

    def _vjp_attn(info: dict[str, Any], dy: torch.Tensor) -> torch.Tensor:
        # dy: [B, T, K, d] -> returns dx [B, T, K, d]
        K_dir = dy.shape[2]
        H, D = info["H"], info["D"]
        HD = H * D
        d_act = dy @ info["W_o"].T  # [B, T, K, HD]
        # Gate path transpose
        dg_pre = d_act * (0.5 * info["o_h"] * info["g_deriv"]).unsqueeze(2)
        dx_g = dg_pre @ info["W_g"]
        # Value path transpose
        do_flat = d_act * (0.5 * info["g_sig"]).unsqueeze(2)
        do_h = do_flat.reshape(B, T, K_dir, H, D)
        if info["mixer"] == "bgdn":
            do_h = do_h * info["inv_rms_o"].unsqueeze(2)
        do_bht = do_h.permute(0, 3, 1, 2, 4).reshape(B, H, T, K_dir * D)
        dv_h = torch.matmul(info["A"].transpose(-1, -2), do_bht).reshape(B, H, T, K_dir, D).permute(0, 2, 3, 1, 4).reshape(B, T, K_dir, HD)
        if info["mixer"] == "bgdn":
            dv_h = dv_h * info["v_silu_d"].unsqueeze(2)
            dv_c = _apply_conv_transpose(dv_h.permute(0, 2, 1, 3).reshape(B * K_dir, T, HD), info["v_conv"])
            dv_h = dv_c.reshape(B, K_dir, T, HD).permute(0, 2, 1, 3)
        dx_v = dv_h @ info["W_v"]
        return (dx_g + dx_v) * info["inv_rms_a"].unsqueeze(2)

    def _jvp_mlp(info: dict[str, Any], dx: torch.Tensor) -> torch.Tensor:
        if not info["has_mlp"]:
            return torch.zeros_like(dx)
        dnr = dx * info["inv_rms_m"].unsqueeze(2)
        # 0.5 * (sd_g * u * (dnr @ W_mg.T) + sg * (dnr @ W_mu.T)) @ W_md
        d_act = 0.5 * ((dnr @ info["W_mg"].T) * info["sd_g_u"].unsqueeze(2) + (dnr @ info["W_mu"].T) * info["sg"].unsqueeze(2))
        return d_act @ info["W_md"]

    def _vjp_mlp(info: dict[str, Any], dy: torch.Tensor) -> torch.Tensor:
        if not info["has_mlp"]:
            return torch.zeros_like(dy)
        d_act = dy @ info["W_md"].T
        dx = (d_act * (0.5 * info["sd_g_u"]).unsqueeze(2)) @ info["W_mg"] + (d_act * (0.5 * info["sg"]).unsqueeze(2)) @ info["W_mu"]
        return dx * info["inv_rms_m"].unsqueeze(2)

    # Chunk basis directions `K_dir` so peak memory stays modest even at large `d`!
    dim_batch = min(d, max(16, int(65536 // max(1, B * T))))
    S_attn = np.zeros((L, d, d), dtype=np.float64)
    S_mlp = np.zeros((L, d, d), dtype=np.float64)
    R_attn = np.zeros((L, d, d), dtype=np.float64)
    R_mlp = np.zeros((L, d, d), dtype=np.float64)

    # --- Step 2: Forward S-lens sweep (`embed` basis -> each layer's attn & mlp inputs) ---
    for c0 in range(0, d, dim_batch):
        c1 = min(d, c0 + dim_batch)
        K_dir = c1 - c0
        dx = torch.zeros((B, T, K_dir, d), dtype=calc_dt, device=dev)
        # Seed unit basis vectors `e_{c0..c1-1}` at every valid position `[t_lo, t_hi)`!
        ar = torch.arange(K_dir, device=dev)
        dx[:, pos_sl, ar, c0 + ar] = 1.0
        b_srcs: list[torch.Tensor] = [dx] if use_br else []
        c_part: torch.Tensor | None = None
        for l, info in enumerate(layer_lin):
            if use_br:
                srcs = b_srcs if info["opens"] else [*b_srcs, c_part]
                dx = _router_jvp(info["rmap_a"], srcs)
            # S_attn[l, :, c0:c1] = mean_{b, t in pos_sl} dx[b, t, :, :].T
            S_attn[l, :, c0:c1] = dx[:, pos_sl].mean(dim=(0, 1)).T.cpu().numpy()
            dw_a = _jvp_attn(info, dx)
            dx = dx + dw_a
            if use_br:
                c_part = dw_a if info["opens"] else (c_part + dw_a)
                srcs_m = [*b_srcs, c_part]
                dx = _router_jvp(info["rmap_m"], srcs_m)
            S_mlp[l, :, c0:c1] = dx[:, pos_sl].mean(dim=(0, 1)).T.cpu().numpy()
            dw_m = _jvp_mlp(info, dx)
            dx = dx + dw_m
            if use_br:
                c_part = c_part + dw_m
                if (l + 1) % K_br == 0 or l == L - 1:
                    b_srcs.append(c_part)
                    c_part = None

    # --- Step 3: Reverse R-lens sweep (final/penultimate pre-norm basis -> each layer's mlp & attn outputs) ---
    # When `penultimate_r=True` and `L >= 2` (and standard residual), seed before the last block;
    # for `block-routing`, seed through `readout_router` across all banks so every block's readout weight is exact!
    r_stop_layer = (L - 1) if (penultimate_r and L >= 2 and not use_br) else L
    for c0 in range(0, d, dim_batch):
        c1 = min(d, c0 + dim_batch)
        K_dir = c1 - c0
        dy = torch.zeros((B, T, K_dir, d), dtype=calc_dt, device=dev)
        ar = torch.arange(K_dir, device=dev)
        dy[:, pos_sl, ar, c0 + ar] = 1.0

        if use_br:
            n_banks = len(bank_sources)
            if rmap_ro is not None:
                d_banks = _router_vjp(rmap_ro, dy)
            else:
                d_banks = [dy.clone() for _ in range(n_banks)]
            d_cell: torch.Tensor | None = None
            bank_ptr = n_banks - 1
            for l in range(L - 1, -1, -1):
                info = layer_lin[l]
                if (l + 1) % K_br == 0 or l == L - 1:
                    d_cell = d_banks[bank_ptr]
                    bank_ptr -= 1
                assert d_cell is not None
                # Cotangent entering `mlp_write` is `d_cell`!
                R_mlp[l, c0:c1, :] = d_cell[:, pos_sl].mean(dim=(0, 1)).cpu().numpy()
                dy_m_in = _vjp_mlp(info, d_cell)
                # Backprop through mlp_router (true derivative!) to bank_sources[0..bank_ptr] and cell_partial
                n_s = bank_ptr + 1
                if info["rmap_m"] is not None:
                    parts_m = _router_vjp(info["rmap_m"], dy_m_in)
                    for i in range(n_s):
                        d_banks[i] = d_banks[i] + parts_m[i]
                    d_cell = d_cell + parts_m[n_s]
                else:
                    for i in range(n_s):
                        d_banks[i] = d_banks[i] + dy_m_in
                    d_cell = d_cell + dy_m_in
                # Cotangent entering `attn_write` is `d_cell`!
                R_attn[l, c0:c1, :] = d_cell[:, pos_sl].mean(dim=(0, 1)).cpu().numpy()
                dy_a_in = _vjp_attn(info, d_cell)
                if info["rmap_a"] is not None:
                    parts_a = _router_vjp(info["rmap_a"], dy_a_in)
                    for i in range(n_s):
                        d_banks[i] = d_banks[i] + parts_a[i]
                    if not info["opens"]:
                        d_cell = d_cell + parts_a[n_s]
                else:
                    for i in range(n_s):
                        d_banks[i] = d_banks[i] + dy_a_in
                    if not info["opens"]:
                        d_cell = d_cell + dy_a_in
        else:
            # Identity R-lens for layers >= r_stop_layer (logit lens on last block)
            eye_blk = np.eye(d, dtype=np.float64)[c0:c1, :]
            for l in range(r_stop_layer, L):
                R_mlp[l, c0:c1, :] = eye_blk
                R_attn[l, c0:c1, :] = eye_blk
            for l in range(r_stop_layer - 1, -1, -1):
                info = layer_lin[l]
                R_mlp[l, c0:c1, :] = dy[:, pos_sl].mean(dim=(0, 1)).cpu().numpy()
                dy = dy + _vjp_mlp(info, dy)
                R_attn[l, c0:c1, :] = dy[:, pos_sl].mean(dim=(0, 1)).cpu().numpy()
                dy = dy + _vjp_attn(info, dy)

    return RSLenses(
        S_attn=S_attn, S_mlp=S_mlp, R_attn=R_attn, R_mlp=R_mlp,
        s2_attn=s2_attn, s2_mlp=s2_mlp, s2_out=s2_out,
        cov_attn=cov_attn, cov_mlp=cov_mlp,
        inv_cov_attn=inv_cov_attn, inv_cov_mlp=inv_cov_mlp,
        mean_readout_rw=mean_ro_rw, mean_attn_rw=mean_attn_rw, mean_mlp_rw=mean_mlp_rw,
    )


@dataclass
class UnitEdge:
    """Directed metric-weighted residual edge from an upstream writer pole to a downstream reader."""

    src_layer: int
    src_kind: str        # "mlp" | "ov"
    src_unit: int        # flat unit index (h*D + c for ov, m for mlp)
    src_sign: int        # +1 or -1
    dst_layer: int
    dst_kind: str        # "mlp" | "ov_v" | "ov_g" | "q" | "k" | "alpha" | "beta"
    dst_unit: int
    score: float         # signed metric-weighted cosine * bank_weight
    raw_dot: float       # raw inner product w_read · w_write


def trace_unit_edges(
    lst: asm.Listing,
    lenses: RSLenses,
    src_units: list[tuple[int, str, int, int]],
    dst_units: list[tuple[int, str, int] | tuple[int, str, int, int]],
    *,
    min_abs_cos: float = 0.20,
    top_k_per_dst: int = 6,
) -> list[UnitEdge]:
    """Compute metric-weighted direct weight composition edges between selected writer & reader units.

    Respects `block-routing` bank routing weights when `lst.routing_block_size > 0`, and uses the
    receiving site's residual RMS metric `s2` so coordinates are scale-invariant. For `mlp` targets,
    an optional 4th tuple element `dst_sign` (`+1`/`-1`) selects the pole read direction `ĝ ± û`
    (avoiding cancellation on negative-pole SwiGLU neurons where `u ≈ -g`).
    """
    if not src_units or not dst_units:
        return []
    use_br = lst.routing_block_size > 0
    K_br = lst.routing_block_size

    def _write_vec(l: int, kind: str, u: int, sgn: int) -> np.ndarray:
        ly = lst.layers[l]
        if kind == "mlp":
            return (ly.mlp[u, 2] * sgn).astype(np.float64)
        h, c = divmod(u, ly.head_dim)
        return (ly.ov[h, c, 2] * sgn).astype(np.float64)

    def _conv_scale(taps: np.ndarray) -> float:
        # Use L2 norm signed by the dominant tap so zero-sum differencing convs `[-1, +1]` never vanish!
        nrm = float(np.linalg.norm(taps.astype(np.float64)))
        if nrm < 1e-8:
            return 0.0
        dom = float(taps[int(np.argmax(np.abs(taps)))])
        return nrm if dom >= 0.0 else -nrm

    def _read_vec(l: int, kind: str, u: int, dst_sign: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        ly = lst.layers[l]
        if kind == "mlp":
            g = ly.mlp[u, 0].astype(np.float64)
            up = ly.mlp[u, 1].astype(np.float64)
            s2 = lenses.s2_mlp[l]
            cov = None if lenses.cov_mlp is None else lenses.cov_mlp[l]
            icov = None if lenses.inv_cov_mlp is None else lenses.inv_cov_mlp[l]
            n_g = math.sqrt(max(0.0, float(g @ (cov @ g)))) if cov is not None else float(np.linalg.norm(g * s2))
            n_u = math.sqrt(max(0.0, float(up @ (cov @ up)))) if cov is not None else float(np.linalg.norm(up * s2))
            gn = g / (n_g + 1e-12)
            un = up / (n_u + 1e-12)
            if dst_sign != 0:
                return gn + (1.0 if dst_sign > 0 else -1.0) * un, s2, cov, icov
            v_pos, v_neg = gn + un, gn - un
            np_ = float(v_pos @ (cov @ v_pos)) if cov is not None else float(np.sum((v_pos * s2) ** 2))
            nn_ = float(v_neg @ (cov @ v_neg)) if cov is not None else float(np.sum((v_neg * s2) ** 2))
            return (v_pos if np_ >= nn_ else v_neg), s2, cov, icov
        s2 = lenses.s2_attn[l]
        cov = None if lenses.cov_attn is None else lenses.cov_attn[l]
        icov = None if lenses.inv_cov_attn is None else lenses.inv_cov_attn[l]
        if kind == "ov_v":
            h, c = divmod(u, ly.head_dim)
            w = ly.ov[h, c, 1].astype(np.float64)
            if ly.mixer == "bgdn":
                w = w * _conv_scale(ly.v_conv[h, c])
            return w, s2, cov, icov
        if kind == "ov_g":
            h, c = divmod(u, ly.head_dim)
            return ly.ov[h, c, 0].astype(np.float64), s2, cov, icov
        if kind == "q":
            h, c = divmod(u, ly.head_dim)
            w = ly.q[h, c].astype(np.float64)
            if ly.mixer == "bgdn":
                w = w * _conv_scale(ly.q_conv[h, c])
            return w, s2, cov, icov
        if kind == "k":
            h, c = divmod(u, ly.head_dim)
            w = ly.k[h, c].astype(np.float64)
            if ly.mixer == "bgdn":
                w = w * _conv_scale(ly.k_conv[h, c])
            return w, s2, cov, icov
        if kind == "alpha":
            return ly.a_read[u].astype(np.float64), s2, cov, icov
        if kind == "beta":
            return ly.b_read[u].astype(np.float64), s2, cov, icov
        raise ValueError(f"unknown dst_kind {kind!r}")

    def _bank_weight(sl: int, sk: str, dl: int, dk: str) -> float:
        if not use_br:
            return 1.0
        src_bank = 1 + (sl // K_br)
        rw = lenses.mean_mlp_rw[dl] if dk == "mlp" else lenses.mean_attn_rw[dl]
        if rw is None:
            return 1.0
        dst_bank = 1 + (dl // K_br)
        idx = (len(rw) - 1) if (src_bank == dst_bank) else src_bank
        return float(rw[idx]) if 0 <= idx < len(rw) else 0.0

    src_vecs = [_write_vec(l, k, u, s) for l, k, u, s in src_units]
    W_src = np.stack(src_vecs, axis=0)  # [Ns, d]
    edges: list[UnitEdge] = []

    for dst_item in dst_units:
        dl, dk, du = dst_item[0], dst_item[1], dst_item[2]
        dsgn = int(dst_item[3]) if len(dst_item) >= 4 else 0
        rv, s2, cov, icov = _read_vec(dl, dk, du, dsgn)
        rv_norm = math.sqrt(max(0.0, float(rv @ (cov @ rv)))) if cov is not None else float(np.linalg.norm(rv * s2))
        if rv_norm < 1e-10:
            continue
        # Only strictly upstream writers can feed `(dl, dk)`!
        valid_idx = [
            i for i, (sl, sk, _, _) in enumerate(src_units)
            if (sl < dl) or (sl == dl and sk == "ov" and dk == "mlp")
        ]
        if not valid_idx:
            continue
        Ws = W_src[valid_idx]  # [Nv, d]
        dots = Ws @ rv  # [Nv]
        # Exact Q-invariant covariance-metric cosine: (w_s · r) / (sqrt(w_s^T Σ^{-1} w_s) * sqrt(r^T Σ r))!
        if icov is not None:
            ws_norm = np.sqrt(np.maximum(0.0, np.sum((Ws @ icov) * Ws, axis=-1))) + 1e-12
        else:
            inv_s2 = 1.0 / np.maximum(s2, 1e-6)
            ws_norm = np.linalg.norm(Ws * inv_s2[None, :], axis=-1) + 1e-12
        cos = dots / (ws_norm * rv_norm)
        cand: list[UnitEdge] = []
        d_floor = max(min_abs_cos, 3.0 / math.sqrt(lst.d)) if lst.d >= 64 else min_abs_cos
        for k_i, si in enumerate(valid_idx):
            sl, sk, su, ss = src_units[si]
            bw = _bank_weight(sl, sk, dl, dk)
            c_val = float(cos[k_i])
            if abs(c_val) >= d_floor and bw > 1e-3:
                sc = c_val * bw
                cand.append(UnitEdge(
                    src_layer=sl, src_kind=sk, src_unit=su, src_sign=ss,
                    dst_layer=dl, dst_kind=dk, dst_unit=du,
                    score=round(sc, 4), raw_dot=round(float(dots[k_i]), 4),
                ))
        cand.sort(key=lambda e: -abs(e.score))
        edges.extend(cand[:top_k_per_dst])
    return edges
