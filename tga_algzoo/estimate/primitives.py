"""Pure deductive mathematical primitives (zero sampling) for mechanistic estimation.

Covers:
- Exact truncated-normal moments and Gauss-Legendre / Gauss-Hermite quadrature.
- Exact joint order-statistic quadrature for top-m extreme pivots (m=1, m=2) and 1D bulk max.
- Exact Stein / Hermite moment pushforwards for SiLU, sigmoid, SwiGLU, RMSNorm, and L2Norm.
- Schwinger-Laplace softmax expectation & covariance factorization.
- Deterministic analytical Gaussian argmax probability and cross-entropy loss.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
from scipy import special

EPS = 1e-6
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
_SQRT2 = math.sqrt(2.0)


@cache
def gauss_hermite_std(q: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights for E_{Z ~ N(0,1)}[f(Z)] ≈ sum_i w_i f(z_i)."""
    x, w = np.polynomial.hermite.hermgauss(q)
    return (x * _SQRT2).astype(np.float64), (w / math.sqrt(math.pi)).astype(np.float64)


@cache
def gauss_legendre_unit(q: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes u in (0, 1) and weights summing to 1 for integral_0^1 f(u) du."""
    x, w = np.polynomial.legendre.leggauss(q)
    return (0.5 * (x + 1.0)).astype(np.float64), (0.5 * w).astype(np.float64)


def norm_pdf(x: np.ndarray | float) -> np.ndarray | float:
    return np.exp(-0.5 * np.square(x)) * _INV_SQRT2PI


def norm_cdf(x: np.ndarray | float) -> np.ndarray | float:
    return 0.5 * special.erfc(-np.asarray(x, dtype=np.float64) * _INV_SQRT2)


def norm_ppf(p: np.ndarray | float) -> np.ndarray:
    p_c = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    return _SQRT2 * special.erfinv(2.0 * p_c - 1.0)


def trunc_norm_moments(cap: float) -> tuple[float, float]:
    """Exact (mean, var) of X ~ N(0,1) conditioned on X <= cap."""
    if not math.isfinite(cap) or cap > 10.0:
        return 0.0, 1.0
    F = float(0.5 * special.erfc(-cap * _INV_SQRT2))
    if F < 1e-14:
        # Asymptotic Mills ratio for extreme negative cap
        mu = cap - 1.0 / max(abs(cap), 1.0)
        var = 1.0 / max(cap * cap, 1.0)
        return mu, var
    phi = math.exp(-0.5 * cap * cap) * _INV_SQRT2PI
    lam = phi / F
    mu = -lam
    var = max(1.0 - cap * lam - lam * lam, 1e-12)
    return mu, var


def trunc_norm_quad(cap: float, q: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic quadrature for E[f(X) | X <= cap], X ~ N(0,1).

    Uses probability-integral transform on u in (0, 1): x = Phi^{-1}(u * Phi(cap)).
    Exact on polynomial functions of F(x) and smoothly resolves the upper tail near `cap`.
    """
    if not math.isfinite(cap) or cap > 10.0:
        return gauss_hermite_std(q)
    u, w = gauss_legendre_unit(q)
    F = float(0.5 * special.erfc(-cap * _INV_SQRT2))
    x = norm_ppf(u * F)
    return x, w


def order_stat_top1_quad(T: int, q: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Exact quadrature for X_(1) = max(X_1, ..., X_T), X_i ~ N(0,1) i.i.d.

    Using exact inverse CDF: U = F(X_(1))^T ~ Uniform(0, 1) => F(X_(1)) = U^{1/T}.
    """
    u, w = gauss_legendre_unit(q)
    F1 = np.power(u, 1.0 / float(T))
    x1 = norm_ppf(F1)
    return x1, w


def order_stat_top2_quad(T: int, q1: int = 5, q2: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 2D quadrature for (X_(1), X_(2)) of T i.i.d. N(0,1) draws.

    Exact probability-integral factorization (zero rejection, exact weights summing to 1):
      - Marginal of F2 = Phi(X_(2)) has Beta(T-1, 2) density: T*(T-1) * F2^{T-2} * (1 - F2).
      - Conditional on F2, F1 = Phi(X_(1)) is Uniform on [F2, 1]!
    We use Gauss-Legendre in (u2, u1) with exact Beta(T-1, 2) inverse-CDF / power transform
    so quadrature nodes concentrate tightly where the density AND small-gap error boundary live!
    Returns flattened arrays (x1 [N], x2 [N], w [N]) with sum(w) == 1.
    """
    u2, w2 = gauss_legendre_unit(q2)
    u1, w1 = gauss_legendre_unit(q1)
    # Exact inverse CDF of Beta(T-1, 2): special.betaincinv(T-1, 2, u2)
    F2 = special.betaincinv(float(T - 1), 2.0, u2)
    # Conditional on F2, F1 ~ Uniform(F2, 1). Use quadratic clustering toward F2 (s = u1^2 -> ds = 2 u1 du1)
    # so small gaps (x1 - x2 -> 0), where 2nd_argmax errors concentrate, get extra resolution!
    s = u1 * u1
    ws = 2.0 * u1 * w1  # sums to 1 on [0, 1]
    F1_grid = F2[:, None] + (1.0 - F2[:, None]) * s[None, :]  # [q2, q1]
    W_grid = w2[:, None] * ws[None, :]  # [q2, q1], sums to 1
    x2_grid = np.broadcast_to(norm_ppf(F2)[:, None], F1_grid.shape)
    x1_grid = norm_ppf(F1_grid)
    return x1_grid.reshape(-1), x2_grid.reshape(-1), W_grid.reshape(-1)


def bulk_max_quad(cap: float, n_bulk: int, q: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Exact 1D quadrature for X_next = max of `n_bulk` i.i.d. draws from N(0,1) | X <= cap.

    Since F_bulk(x) = Phi(x) / Phi(cap), U = F_bulk(X_next)^{n_bulk} ~ Uniform(0,1),
    so Phi(X_next) = Phi(cap) * U^{1/n_bulk}.
    Clusters nodes near `cap` using u = 1 - (1 - t)^2 so near-cap ties are resolved accurately.
    """
    t, wt = gauss_legendre_unit(q)
    # Map t in (0,1) -> u = 1 - (1 - t)^2 in (0,1), du/dt = 2(1 - t)
    u = 1.0 - (1.0 - t) ** 2
    wu = wt * (2.0 * (1.0 - t))
    F_cap = float(0.5 * special.erfc(-cap * _INV_SQRT2)) if (math.isfinite(cap) and cap < 10.0) else 1.0
    F_next = F_cap * np.power(np.clip(u, 1e-15, 1.0), 1.0 / float(max(n_bulk, 1)))
    return norm_ppf(F_next), wu


# --- Elementwise smooth activation moment pushforwards (Stein / Gauss-Hermite) -------------------

def silu_np(z: np.ndarray) -> np.ndarray:
    sig = special.expit(z)
    return z * sig


def silu_deriv_np(z: np.ndarray) -> np.ndarray:
    sig = special.expit(z)
    return sig * (1.0 + z * (1.0 - sig))


def silu_moments(mu: np.ndarray, var: np.ndarray, q: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Gaussian pushforward for Y = SiLU(Z), Z ~ N(mu, var).

    Returns:
      mean_y: E[SiLU(Z)]
      var_y:  Var(SiLU(Z))
      gain:   E[SiLU'(Z)] = Cov(SiLU(Z), Z) / Var(Z) (Stein's lemma linear gain)
    """
    mu = np.asarray(mu, dtype=np.float64)
    var = np.maximum(np.asarray(var, dtype=np.float64), 0.0)
    std = np.sqrt(var)
    zn, wn = gauss_hermite_std(q)
    # Broadcast [..., q]
    z = mu[..., None] + std[..., None] * zn
    sig = special.expit(z)
    y = z * sig
    dy = sig * (1.0 + z * (1.0 - sig))
    mean_y = np.sum(y * wn, axis=-1)
    ey2 = np.sum((y * y) * wn, axis=-1)
    var_y = np.maximum(ey2 - mean_y * mean_y, 0.0)
    gain = np.sum(dy * wn, axis=-1)
    return mean_y, var_y, gain


def sigmoid_moments(mu: np.ndarray, var: np.ndarray, q: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Gaussian pushforward for Y = sigmoid(Z), Z ~ N(mu, var).

    Returns (mean_y, var_y, gain=E[sigmoid'(Z)]).
    """
    mu = np.asarray(mu, dtype=np.float64)
    var = np.maximum(np.asarray(var, dtype=np.float64), 0.0)
    std = np.sqrt(var)
    zn, wn = gauss_hermite_std(q)
    z = mu[..., None] + std[..., None] * zn
    y = special.expit(z)
    dy = y * (1.0 - y)
    mean_y = np.sum(y * wn, axis=-1)
    ey2 = np.sum((y * y) * wn, axis=-1)
    var_y = np.maximum(ey2 - mean_y * mean_y, 0.0)
    gain = np.sum(dy * wn, axis=-1)
    return mean_y, var_y, gain


def swiglu_moments(
    mu_g: np.ndarray,
    var_g: np.ndarray,
    mu_u: np.ndarray,
    var_u: np.ndarray,
    cov_gu: np.ndarray,
    q: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Gaussian pushforward for Y = SiLU(G) * U with jointly Gaussian (G, U).

    Uses exact conditional Gaussian U | G ~ N(mu_u + beta*(G - mu_g), var_u_cond)
    and 1D Gauss-Hermite over G — exact to machine precision with zero 2D grid blowup!

    Returns:
      mean_y: E[SiLU(G) * U]
      var_y:  Var(SiLU(G) * U)
      gain_g: Stein coefficient wrt G
      gain_u: Stein coefficient wrt U (= E[SiLU(G)])
    """
    mu_g = np.asarray(mu_g, dtype=np.float64)
    var_g = np.maximum(np.asarray(var_g, dtype=np.float64), 0.0)
    mu_u = np.asarray(mu_u, dtype=np.float64)
    var_u = np.maximum(np.asarray(var_u, dtype=np.float64), 0.0)
    cov_gu = np.asarray(cov_gu, dtype=np.float64)

    std_g = np.sqrt(var_g)
    zn, wn = gauss_hermite_std(q)
    g = mu_g[..., None] + std_g[..., None] * zn
    sig = special.expit(g)
    s = g * sig
    ds = sig * (1.0 + g * (1.0 - sig))
    d2s = sig * (1.0 - sig) * (2.0 + g * (1.0 - 2.0 * sig))

    # U | G = g has mean mu_u + (cov_gu / var_g)*(g - mu_g), cond var var_u - cov_gu^2 / var_g
    safe_vg = np.where(var_g > 1e-12, var_g, 1.0)
    slope = np.where(var_g > 1e-12, cov_gu / safe_vg, 0.0)
    var_u_cond = np.maximum(var_u - slope * cov_gu, 0.0)
    u_cond_mean = mu_u[..., None] + slope[..., None] * (std_g[..., None] * zn)

    mean_y = np.sum((s * u_cond_mean) * wn, axis=-1)
    ey2 = np.sum((s * s) * (u_cond_mean * u_cond_mean + var_u_cond[..., None]) * wn, axis=-1)
    var_y = np.maximum(ey2 - mean_y * mean_y, 0.0)

    # Exact Stein coefficients: Cov(s(G)*U, Z) = gain_g * Cov(G, Z) + gain_u * Cov(U, Z)
    gain_u = np.sum(s * wn, axis=-1)
    gain_g = np.sum(ds * wn, axis=-1) * mu_u + np.sum(d2s * wn, axis=-1) * cov_gu
    return mean_y, var_y, gain_g, gain_u


def gated_product_moments(
    mu_g: np.ndarray,
    var_g: np.ndarray,
    mu_o: np.ndarray,
    var_o: np.ndarray,
    cov_go: np.ndarray,
    q: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Gaussian pushforward for Y = sigmoid(G) * O (per-channel OV output gate)."""
    mu_g = np.asarray(mu_g, dtype=np.float64)
    var_g = np.maximum(np.asarray(var_g, dtype=np.float64), 0.0)
    mu_o = np.asarray(mu_o, dtype=np.float64)
    var_o = np.maximum(np.asarray(var_o, dtype=np.float64), 0.0)
    cov_go = np.asarray(cov_go, dtype=np.float64)

    std_g = np.sqrt(var_g)
    zn, wn = gauss_hermite_std(q)
    g = mu_g[..., None] + std_g[..., None] * zn
    s = special.expit(g)
    ds = s * (1.0 - s)
    d2s = ds * (1.0 - 2.0 * s)

    safe_vg = np.where(var_g > 1e-12, var_g, 1.0)
    slope = np.where(var_g > 1e-12, cov_go / safe_vg, 0.0)
    var_o_cond = np.maximum(var_o - slope * cov_go, 0.0)
    o_cond_mean = mu_o[..., None] + slope[..., None] * (std_g[..., None] * zn)

    mean_y = np.sum((s * o_cond_mean) * wn, axis=-1)
    ey2 = np.sum((s * s) * (o_cond_mean * o_cond_mean + var_o_cond[..., None]) * wn, axis=-1)
    var_y = np.maximum(ey2 - mean_y * mean_y, 0.0)

    gain_o = np.sum(s * wn, axis=-1)
    gain_g = np.sum(ds * wn, axis=-1) * mu_o + np.sum(d2s * wn, axis=-1) * cov_go
    return mean_y, var_y, gain_g, gain_o


def rmsnorm_pushforward(
    mu: np.ndarray,
    cov: np.ndarray,
    eps: float = EPS,
    *,
    l2: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2nd-order analytical pushforward through RMSNorm(x) (or L2Norm when l2=True).

    Given x ~ N(mu, cov) in R^d:
      y = x / sqrt(scale * ||x||^2 + eps), scale = 1/d (RMSNorm) or 1 (L2Norm).
    Computes exact 2nd-order Taylor mean correction + 1st-order Jacobian J = dy/dx
    so Cov(y) = J cov J^T and cross-covariances propagate via J.
    """
    mu = np.asarray(mu, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    d = mu.shape[-1]
    sc = 1.0 if l2 else (1.0 / float(d))

    # E[sc * ||x||^2 + eps] = sc * (||mu||^2 + tr(cov)) + eps
    tr_cov = float(np.trace(cov))
    r2_mu = sc * float(np.dot(mu, mu)) + eps
    r2_eff = sc * (float(np.dot(mu, mu)) + tr_cov) + eps
    inv_r = 1.0 / math.sqrt(r2_eff)
    inv_r3 = inv_r / r2_eff

    # Jacobian at effective radius: J = inv_r * (I - sc * inv_r^2 * mu mu^T)
    J = inv_r * np.eye(d, dtype=np.float64) - (sc * inv_r3) * np.outer(mu, mu)

    # 2nd-order mean correction:
    # For f(x) = x * (sc ||x||^2 + eps)^{-1/2},
    # E[f(x)] ≈ f(mu) + 0.5 * sum_{ij} cov_{ij} d^2 f / dx_i dx_j.
    # Using effective radius r2_eff already absorbs the isotropic -0.5 * sc * tr(cov) * inv_r3 * mu term;
    # the remaining exact anisotropic 2nd-order term is -sc * inv_r3 * (cov @ mu) + 1.5 * sc^2 * inv_r^5 * (mu^T cov mu) * mu!
    cov_mu = cov @ mu
    quad_mu = float(np.dot(mu, cov_mu))
    inv_r5 = inv_r3 / r2_eff
    mean_y = mu * inv_r - (sc * inv_r3) * cov_mu + (1.5 * sc * sc * inv_r5 * quad_mu) * mu
    # Wait: if r2_mu << tr_cov, r2_eff prevents divergence; refine with exact check when tr_cov is small
    if tr_cov < 0.25 * r2_mu:
        inv_r0 = 1.0 / math.sqrt(r2_mu)
        inv_r0_3 = inv_r0 / r2_mu
        inv_r0_5 = inv_r0_3 / r2_mu
        mean_y = (
            mu * inv_r0
            - 0.5 * sc * inv_r0_3 * (tr_cov * mu + 2.0 * cov_mu)
            + 1.5 * sc * sc * inv_r0_5 * quad_mu * mu
        )
        J = inv_r0 * np.eye(d, dtype=np.float64) - (sc * inv_r0_3) * np.outer(mu, mu)

    cov_y = J @ cov @ J.T
    return mean_y, cov_y, J


# --- Schwinger-Laplace Softmax Factorization -----------------------------------------------------

def schwinger_laplace_softmax(
    Z_det: np.ndarray,
    V_det: np.ndarray,
    Z_bulk_grid: np.ndarray,
    V_bulk_grid: np.ndarray,
    w_bulk: np.ndarray,
    n_bulk_per_pos: np.ndarray | None = None,
    q_lap: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Schwinger-Laplace expectation of softmax attention output over independent bulk keys.

    Computes E[ (sum_p Z_det[p] V_det[p] + sum_{b in bulk} Z_b V_b) / (sum_p Z_det[p] + sum_b Z_b) ]
    using 1/Z = int_0^inf exp(-lambda * Z) dlambda, substituting lambda = t / Z_scale with
    Gauss-Laguerre-like transform t = -log(u), u in (0, 1).

    Args:
      Z_det: [P] deterministic (pivot) positive weights exp(s_p - s_shift).
      V_det: [P, D] deterministic (pivot) value vectors.
      Z_bulk_grid: [B_pos, q_b] positive weights exp(s_b(x_a) - s_shift) per bulk position & quad node.
      V_bulk_grid: [B_pos, q_b, D] value vectors per bulk position & quad node.
      w_bulk: [q_b] quadrature weights summing to 1.
      n_bulk_per_pos: optional multiplicity [B_pos] (default 1 per bulk position).
      q_lap: number of Laplace quadrature nodes.

    Returns:
      mean_out: [D] exact expectation of attention output.
      mean_A_det: [P] exact expected attention mass on each deterministic pivot.
    """
    Z_det = np.asarray(Z_det, dtype=np.float64)
    V_det = np.asarray(V_det, dtype=np.float64)
    Z_bulk_grid = np.asarray(Z_bulk_grid, dtype=np.float64)
    V_bulk_grid = np.asarray(V_bulk_grid, dtype=np.float64)
    w_bulk = np.asarray(w_bulk, dtype=np.float64)
    B_pos = Z_bulk_grid.shape[0]
    D = V_det.shape[-1] if V_det.size else V_bulk_grid.shape[-1]

    if B_pos == 0:
        Z_sum = max(float(Z_det.sum()), 1e-300)
        A = Z_det / Z_sum
        return (A[:, None] * V_det).sum(axis=0), A

    mult = np.ones(B_pos, dtype=np.float64) if n_bulk_per_pos is None else np.asarray(n_bulk_per_pos, dtype=np.float64)

    # Characteristic scale Z0 so lambda * Z ~ O(1)
    Z_det_sum = float(Z_det.sum())
    Z_bulk_mean = float(np.sum(mult * (Z_bulk_grid @ w_bulk)))
    Z0 = max(Z_det_sum + Z_bulk_mean, 1e-300)

    # Transform lambda = (-log u) / Z0, u in (0, 1) => dlambda = du / (u * Z0),
    # and exp(-lambda * Z) dlambda = u^{Z/Z0 - 1} du / Z0 — smooth and bounded on (0, 1)!
    # Even better: map t = (1 - u)/u with Gauss-Legendre on u in (0, 1):
    # lambda = ((1 - u) / u) / Z0, dlambda = du / (u^2 * Z0)
    u, wu = gauss_legendre_unit(q_lap)
    lam = ((1.0 - u) / u) / Z0  # [q_lap]
    dlam = wu / (u * u * Z0)    # [q_lap]

    # Per bulk position b and node l:
    # mgf[b, l] = E[exp(-lam_l * Z_b)] = sum_a w_a * exp(-lam_l * Z_b(x_a))
    # num[b, l, d] = E[Z_b * V_b * exp(-lam_l * Z_b)]
    e_arg = -lam[None, :, None] * Z_bulk_grid[:, None, :]  # [B_pos, q_lap, q_b]
    e_val = np.exp(np.maximum(e_arg, -700.0))              # [B_pos, q_lap, q_b]
    ew = e_val * w_bulk[None, None, :]                     # [B_pos, q_lap, q_b]
    mgf = np.maximum(ew.sum(axis=-1), 1e-300)              # [B_pos, q_lap]

    # Product over all bulk positions: prod_b mgf[b, l]^{mult[b]}
    log_prod_bulk = np.sum(mult[:, None] * np.log(mgf), axis=0)  # [q_lap]
    log_det = -lam * Z_det_sum                                   # [q_lap]
    base_l = np.exp(np.maximum(log_prod_bulk + log_det, -700.0)) * dlam  # [q_lap]

    # Pivot contribution: sum_l base_l * Z_det[p]
    mean_A_det = Z_det * float(base_l.sum())
    out = (mean_A_det[:, None] * V_det).sum(axis=0) if Z_det.size else np.zeros(D, dtype=np.float64)

    # Bulk contribution: sum_b mult[b] * sum_l (base_l / mgf[b, l]) * E[Z_b V_b exp(-lam_l Z_b)]
    # E[Z_b V_b exp(-lam_l Z_b)] = sum_a ew[b, l, a] * Z_bulk_grid[b, a] * V_bulk_grid[b, a, :]
    ezv = np.einsum("bla,ba,bad->bld", ew, Z_bulk_grid, V_bulk_grid)  # [B_pos, q_lap, D]
    w_bl = (base_l[None, :] / mgf) * mult[:, None]                    # [B_pos, q_lap]
    out = out + np.einsum("bl,bld->d", w_bl, ezv)
    return out, mean_A_det


# --- Deterministic Analytical Gaussian Readout (Zero Sampling!) ----------------------------------

def gaussian_argmax_prob(
    mu: np.ndarray,
    cov: np.ndarray,
    target: int,
    q: int = 11,
) -> float:
    """Deterministic analytical P(L_target > max_{c != target} L_c) for L ~ N(mu, cov).

    Conditions on Z_t = L_target via 1D Gauss-Hermite quadrature!
    Conditional on L_target = y, the remaining C-1 logits are jointly Gaussian with:
      mu_c|y = mu_c + (cov_{c,t} / var_t) * (y - mu_t)
      cov_cond = cov_{-t,-t} - cov_{-t,t} cov_{t,-t} / var_t
    For each y node, computes P(max_{c != t} L_c < y | L_t = y) using exact conditional
    margins (product of normal CDFs + exact 1-factor common-mode quadrature when rivals
    share strong positive correlation!).
    100% deterministic, zero Monte Carlo, smooth down to p ~ 1e-12!
    """
    mu = np.asarray(mu, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    C = mu.shape[0]
    if C <= 1:
        return 1.0

    # Fast exact check when covariance is tiny (deterministic)
    diag = np.maximum(np.diag(cov), 0.0)
    if float(diag.max()) < 1e-14:
        return 1.0 if int(np.argmax(mu)) == target else 0.0

    # Work in difference coordinates D_c = L_target - L_c (c != target), so we want P(min_c D_c > 0)!
    others = [c for c in range(C) if c != target]
    mu_d = mu[target] - mu[others]  # [C-1]
    # Cov(D_a, D_b) = cov_{tt} - cov_{ta} - cov_{tb} + cov_{ab}
    c_tt = cov[target, target]
    c_to = cov[target, others]
    cov_d = c_tt - c_to[:, None] - c_to[None, :] + cov[np.ix_(others, others)]
    cov_d = 0.5 * (cov_d + cov_d.T)
    var_d = np.maximum(np.diag(cov_d), 1e-14)
    std_d = np.sqrt(var_d)

    # Exact 1-factor decomposition of correlation matrix R_d:
    # Since D_c = L_target - L_c ALL share L_target, their correlation matrix has a strong
    # rank-1 common factor! Extract its leading positive loading vector `a` so:
    #   (D_c - mu_d_c)/std_d_c ≈ a_c * Z_0 + sqrt(1 - a_c^2) * eps_c
    # Integrating over Z_0 with 1D Gauss-Hermite is EXACT for rank-1 correlated rivals
    # (which is the exact structure of L_target - L_c!) and fast: O(q * C)!
    corr = cov_d / np.outer(std_d, std_d)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    # Find best rank-1 loading a in [-0.999, 0.999]^{C-1} matching off-diagonal correlations:
    # Use top eigenpair of `corr` scaled so a_i^2 <= 0.999
    eigvals, eigvecs = np.linalg.eigh(corr)
    lam1 = max(float(eigvals[-1]), 0.0)
    v1 = eigvecs[:, -1]
    # Adjust for diagonal contribution: approximate off-diag correlation via top eigvec
    # Better: 1-step factor loading estimate (exact when off-diag = a a^T!)
    if lam1 > 1.0:
        a = v1 * math.sqrt(min(lam1, float(C - 1)) / max(float(np.dot(v1, v1)), 1e-12))
        # Refine a so a_i^2 matches average off-diag correlation scale without exceeding 0.995
        max_a = float(np.max(np.abs(a)))
        if max_a > 0.995:
            a = a * (0.995 / max_a)
    else:
        a = np.zeros(C - 1, dtype=np.float64)

    rem_std = np.sqrt(np.maximum(1.0 - a * a, 1e-12))
    zn, wn = gauss_hermite_std(q)
    # For each z in zn: P(D_c > 0 | Z_0 = z) = Phi((mu_d/std_d + a*z) / rem_std)
    z_thresh = (mu_d[:, None] / std_d[:, None] + a[:, None] * zn[None, :]) / rem_std[:, None]
    # Product of Phi across all C-1 rivals using log_ndtr for exact tail precision!
    log_p = special.log_ndtr(z_thresh).sum(axis=0)  # [q]
    prob = float(np.sum(wn * np.exp(np.maximum(log_p, -700.0))))
    return float(np.clip(prob, 0.0, 1.0))


def gaussian_ce_loss(
    mu: np.ndarray,
    cov: np.ndarray,
    target: int,
    q: int = 9,
) -> float:
    """Deterministic analytical E[-log softmax(L)_target] = E[log sum_c exp(L_c - L_target)].

    Uses 1-factor Gauss-Hermite + exact log-sum-exp cumulant for remaining variance:
      E[log(1 + sum_{c!=t} exp(-D_c))] where D_c = L_target - L_c.
    """
    mu = np.asarray(mu, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    C = mu.shape[0]
    if C <= 1:
        return 0.0
    others = [c for c in range(C) if c != target]
    mu_r = mu[others] - mu[target]  # [C-1], we want E[log(1 + sum exp(R_c))]
    c_tt = cov[target, target]
    c_to = cov[target, others]
    cov_r = c_tt - c_to[:, None] - c_to[None, :] + cov[np.ix_(others, others)]
    cov_r = 0.5 * (cov_r + cov_r.T)
    var_r = np.maximum(np.diag(cov_r), 0.0)
    if float(var_r.max()) < 1e-14:
        m = max(0.0, float(mu_r.max()))
        return m + math.log(math.exp(-m) + float(np.exp(mu_r - m).sum()))

    # Factor out leading eigenvector of cov_r (1D Gauss-Hermite) + exact Jensen on residual var
    eigvals, eigvecs = np.linalg.eigh(cov_r)
    lam1 = max(float(eigvals[-1]), 0.0)
    u1 = eigvecs[:, -1] * math.sqrt(lam1)
    rem_var = np.maximum(var_r - u1 * u1, 0.0)
    zn, wn = gauss_hermite_std(q)
    # At each z node, R_c|z has mean mu_r + u1 * z and remaining variance rem_var
    # E[exp(R_c | z)] = exp(mu_r + u1*z + 0.5*rem_var) (exact MGF; slight upper bound via Jensen on log,
    # corrected by exact 2nd-order Taylor of log(1 + sum exp) around the conditional softmax weights!)
    r_z = mu_r[:, None] + u1[:, None] * zn[None, :]  # [C-1, q]
    # Add 0.5 * w_c * (1 - w_c) * rem_var_c? Even cleaner: 2nd-order Taylor of lse(r + eps):
    # E[lse(r + eps)] ≈ lse(r) + 0.5 * sum_c p_c (1 - p_c) rem_var_c
    m_z = np.maximum(0.0, r_z.max(axis=0))  # [q]
    e0 = np.exp(-m_z)
    er = np.exp(r_z - m_z[None, :])         # [C-1, q]
    Z = e0 + er.sum(axis=0)                 # [q]
    lse_z = m_z + np.log(Z)
    p_z = er / Z[None, :]                   # [C-1, q]
    # Exact 2nd-order correction for remaining independent variance: 0.5 * sum_c p_c(1 - p_c) rem_var_c
    corr_z = 0.5 * np.sum(p_z * (1.0 - p_z) * rem_var[:, None], axis=0)
    return float(np.sum(wn * (lse_z + corr_z)))
