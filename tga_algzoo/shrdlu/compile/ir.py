"""Compiler constants, exceptions, geometric primitives, AST usage analysis, and internal IR."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable

import numpy as np

from ... import shrdlu
from ...etaoin import asm

try:
    from scipy.linalg import cho_factor as _scipy_cho_factor
    from scipy.linalg import cho_solve as _scipy_cho_solve
    from scipy.linalg import eigh as _scipy_eigh
except ImportError:  # pragma: no cover
    _scipy_cho_factor = None
    _scipy_cho_solve = None
    _scipy_eigh = None

BIAS_AMP = 2.0
VAL_EMBED_AMP = 0.05
WRITE_SCALE = 0.12
GATE_OPEN = 10.0
STEP_GAIN = 20.0
ATTN_SHARP = 40.0

_STREAM_UID_COUNTER = itertools.count(1)


def _next_stream_uid() -> int:
    return next(_STREAM_UID_COUNTER)


class CompileError(ValueError):
    """Raised when a shrdlu v4 construct cannot be lowered to the requested architecture."""


# --- Geometric & numerical primitives ------------------------------------------------------------

def _simplex_frame(K: int) -> np.ndarray:
    """Deterministic unit-norm zero-mean regular simplex `[K, K-1]` (exact `1` vs `-1/(K-1)` dots)."""
    if K <= 1:
        return np.zeros((K, 0), dtype=np.float64)
    if K == 4:
        return np.array(
            [[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]],
            dtype=np.float64,
        ) / math.sqrt(3.0)
    H = np.zeros((K, K - 1), dtype=np.float64)
    for j in range(K - 1):
        H[: j + 1, j] = 1.0
        H[j + 1, j] = -(j + 1)
        H[:, j] /= math.sqrt((j + 1) * (j + 2))
    return H * math.sqrt(K / (K - 1))


@lru_cache(maxsize=64)
def _etf_frame_cached(M: int, m: int, n_iter: int = 60) -> np.ndarray:
    """Cached Welch-bound Grassmannian / Equiangular Tight Frame `[M, m]` (`m < M`)."""
    if m <= 0:
        return np.zeros((M, 0), dtype=np.float64)
    if m >= M:
        return np.eye(M, m, dtype=np.float64)
    i_idx = np.arange(M, dtype=np.float64)[:, None]
    j_idx = np.arange(1, m + 1, dtype=np.float64)[None, :]
    E = np.cos(math.pi * (i_idx + 0.5) * j_idx / M)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    mu = math.sqrt(max(1e-6, (M - m) / max(1, m * (M - 1))))
    tol_mu = mu * 1.005
    for _ in range(n_iter):
        G = E @ E.T
        np.fill_diagonal(G, 0.0)
        if float(np.abs(G).max()) <= tol_mu:
            break
        np.clip(G, -mu, mu, out=G)
        np.fill_diagonal(G, 1.0)
        if _scipy_eigh is not None:
            vals, vecs = _scipy_eigh(G, subset_by_index=[M - m, M - 1])
            top_vals = np.maximum(vals, 1e-8)
            E_new = vecs * np.sqrt(top_vals)[None, :]
        else:
            vals, vecs = np.linalg.eigh(G)
            top_vals = np.maximum(vals[-m:], 1e-8)
            E_new = vecs[:, -m:] * np.sqrt(top_vals)[None, :]
        E_new /= np.maximum(np.linalg.norm(E_new, axis=1, keepdims=True), 1e-12)
        if float(np.abs(E_new - E).max()) < 1e-6:
            E = E_new
            break
        E = E_new
    return E


def _etf_frame(M: int, m: int, n_iter: int = 60) -> np.ndarray:
    """Deterministic Welch-bound Grassmannian / Equiangular Tight Frame `[M, m]` (`m < M`)."""
    return _etf_frame_cached(M, m, n_iter).copy()


@lru_cache(maxsize=64)
def _thomson_frame_cached(M: int, m: int, n_iter: int = 300) -> np.ndarray:
    """Deterministic Thomson / Tammes spherical code `[M, m]` on `S^{m-1}` minimizing upper-only coherence."""
    if m <= 0:
        return np.zeros((M, 0), dtype=np.float64)
    if m >= M:
        return np.eye(M, m, dtype=np.float64)
    rng = np.random.default_rng(1000 * M + m)
    E = rng.normal(size=(M, m))
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    for it in range(n_iter):
        beta = 4.0 + 16.0 * (it / n_iter)
        G = E @ E.T
        np.fill_diagonal(G, -1e9)
        mx = G.max(axis=1, keepdims=True)
        W = np.exp(beta * (G - mx))
        W /= W.sum(axis=1, keepdims=True)
        grad = W @ E
        grad -= (grad * E).sum(axis=1, keepdims=True) * E
        lr = 0.25 * (0.2 ** (it / n_iter))
        E = E - lr * grad
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    return E


def _thomson_frame(M: int, m: int, n_iter: int = 300) -> np.ndarray:
    """Deterministic Thomson / Tammes spherical code `[M, m]` on `S^{m-1}`."""
    return _thomson_frame_cached(M, m, n_iter).copy()


def _hypercube_frame(K: int) -> np.ndarray:
    """Deterministic binary hypercube code `[K, b]` in `{-1, +1}^b` with `b = ceil(log2(K))`."""
    if K <= 1:
        return np.zeros((K, 0), dtype=np.float64)
    b = max(1, (K - 1).bit_length())
    C = np.empty((K, b), dtype=np.float64)
    for v in range(K):
        for bit in range(b):
            C[v, bit] = 1.0 if ((v >> bit) & 1) else -1.0
    return C


def _silu_inv(y: float) -> float:
    """Exact inverse of `SiLU(z) = z * sigmoid(z)` on `y > 0` (12 Newton steps, exact to 1e-13)."""
    z = max(float(y) + 0.5, 1.0)
    for _ in range(12):
        s = 1.0 / (1.0 + math.exp(-z))
        f = z * s - y
        df = s * (1.0 + z * (1.0 - s))
        z -= f / max(df, 1e-12)
    return z


def _silu_inv_neg(y: float) -> float:
    """Exact inverse of `SiLU(z) = z * sigmoid(z)` on `-0.278 < y < 0` in `[-1.278, 0]`."""
    z = max(-1.25, min(-0.05, 2.5 * float(y)))
    for _ in range(16):
        s = 1.0 / (1.0 + math.exp(-z))
        f = z * s - y
        df = s * (1.0 + z * (1.0 - s))
        z -= f / max(df, 1e-12)
        z = max(-1.27, min(-1e-6, z))
    return z


def _normal_quantile(p: float) -> float:
    """Rational approximation to standard normal quantile Φ^{-1}(p) (Acklam, accurate to ~1e-9)."""
    p = min(max(p, 1e-7), 1.0 - 1e-7)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
        * q
        / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    )


def _pad_vec(v: np.ndarray, d: int) -> np.ndarray:
    if v.shape[-1] == d:
        return v
    out = np.zeros((*v.shape[:-1], d), dtype=np.float64)
    out[..., : v.shape[-1]] = v
    return out


def _as_num(x: Any) -> float | None:
    if isinstance(x, bool):
        return 1.0 if x else 0.0
    if isinstance(x, (int, float)):
        return float(x)
    return None


def _is_neg_inf(x: Any) -> bool:
    return (isinstance(x, float) and math.isinf(x) and x < 0) or x == "-inf"


def _mentions_var(expr: Any, var: str) -> bool:
    if expr == var:
        return True
    if isinstance(expr, list):
        return any(_mentions_var(e, var) for e in expr)
    return False


# --- Internal compiler IR ------------------------------------------------------------------------

@dataclass
class LinearStream:
    """A stream represented as a linear readout of the residual stream (0 units to transform)."""

    kind: str                               # "real" | "bool" | "int" | "vec" | "logits"
    W: np.ndarray                           # [K, d_cur] linear map in residual coordinates
    domain: int | None = None
    elem: str | None = None                 # for kind == "vec": "real" | "bool" | "int"
    scalar_w: np.ndarray | None = None      # [1, d_cur] optional scalar view for discrete int
    is_none_w: np.ndarray | None = None     # [1, d_cur] optional 0/1 'none mask in residual coords
    layer_ready: int = 0
    sublayer_ready: str = "attn"            # "attn" or "mlp" at `layer_ready`
    lag: int = 0                            # lazy causal shift lag (folded into bGDN convs)
    pad_val: Any = None                     # custom pad if lag > 0 and non-default
    _lag_materialized: LinearStream | None = None
    active_indices: tuple[int, ...] | None = None
    # Coding metadata
    superposed: bool = False                # Welch ETF / spherical code
    code_mat: np.ndarray | None = None      # [K, m] constant-norm code (binary hypercube or Thomson sphere)
    code_slots: tuple[int, ...] | None = None
    code_is_binary: bool = True             # True for {-1,+1}^b hypercube, False for Thomson S^{m-1}
    is_circle: bool = False                 # 2D circle (cos θ_t, sin θ_t) for bijective pos permutations
    circle_slots: tuple[int, int] | None = None
    fourier_p: int | None = None            # direct Fourier circle mod p
    fourier_slots: tuple[int, ...] | None = None
    group_2d_kind: str | None = None        # "s3-mul" | "d4-mul"
    group_f_w: np.ndarray | None = None
    group_su_w: np.ndarray | None = None
    quotient_classes: list[list[int]] | None = None
    # Special tags
    is_step_index_accum: bool = False
    mono_clock_w: np.ndarray | None = None  # 0-MLP monotonic bGDN clock scalar view for attention tie-breaking
    mono_clock_ready: tuple[int, str] | None = None
    argmax_src: LinearStream | None = None  # original vec if produced by `(argmax v)`
    # Lazy scalar materializer (0-MLP concave piecewise-linear readouts)
    lazy_scalar_fn: Any = None
    _lazy_scalar_cached: LinearStream | None = None
    _pinv_T: np.ndarray | None = None
    # Origin bank / router hints
    from_bank0: bool = False
    # Exact score vector returned by user (do not multiply by 8.0 at readout)
    exact_logits: bool = False
    # Tie-break already folded into OV values (no anchor needed in readout)
    tie_break_folded: bool = False
    # Constituent streams for `(vec e0 e1 ...)` (enables composite `scan-dict` keys bound via `define`/`let`)
    vec_items: tuple[LinearStream, ...] | None = None
    # Non-negativity / monotonicity metadata for 0-MLP dynamic `(bin x cs)` readouts
    is_nonneg: bool = False
    is_nondecreasing: bool = False
    # True when `is_none_w` came solely from subset narrowing on a hypercube (`k_c ≈ 0` on `'none`)
    subset_exact_none: bool = False
    # Optional scale-matched constant-1 vector for distribution-free integer quadratic readouts
    unit_w: np.ndarray | None = None
    # Monotonic identity for scope-safe CSE (immune to CPython memory-address reuse)
    uid: int = field(default_factory=_next_stream_uid)


@dataclass
class CompiledDict:
    """Deferred `scan-dict` / `scan-dict~` specification lowered on `(ref d q [default])`."""

    decay_expr: Any
    key_expr: Any
    val_expr: Any
    mode: str                               # "overwrite" | "add" | "flip"
    soft: bool
    env_snapshot: dict[str, Any]
    sints_snapshot: dict[str, int]
    uid: int = field(default_factory=_next_stream_uid)


@dataclass
class _HeadSpec:
    mixer: str                              # "btga" | "bgdn"
    q_reads: list[np.ndarray] = field(default_factory=list)
    k_reads: list[np.ndarray] = field(default_factory=list)
    B_entries: list[tuple[int, int, float]] = field(default_factory=list)
    gammas: list[float] = field(default_factory=list)
    gamma_inv_sqrt_D: list[bool] = field(default_factory=list)
    q_convs: list[np.ndarray] = field(default_factory=list)
    k_convs: list[np.ndarray] = field(default_factory=list)
    v_convs: list[np.ndarray] = field(default_factory=list)
    ov_units: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=list)
    ov_rho_pow: list[int] = field(default_factory=list)
    a_read: np.ndarray | None = None
    b_read: np.ndarray | None = None
    A_log: float = 0.0
    dt_bias: float = -15.0
    q_ref_channels: set[int] = field(default_factory=set)
    k_ref_channels: set[int] = field(default_factory=set)
    q_amps: list[float] = field(default_factory=list)
    k_amps: list[float] = field(default_factory=list)
    # Z-transform inverse-filter merge metadata for stateless spherical-code lag-`k` bGDN shift heads
    z_shift_meta: tuple[int, float] | None = None  # (lag_k, alpha_s)
    z_decay_beta: float | None = None              # constant beta of a constant-decay bGDN head
    # Explicit bGDN output_norm multiplexing metadata (enables true multi-channel bGDN head packing!)
    bgdn_ref_ch: int | None = None                 # index of zero-write norm-ref OV channel in `ov_units`
    bgdn_ref_amp: float | None = None              # amplitude of that norm-ref channel (approx ||out_raw||_2)


@dataclass
class _LayerBuilder:
    mixer: str
    heads: list[_HeadSpec] = field(default_factory=list)
    mlps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=list)
    mlp_rho_pow: list[int] = field(default_factory=list)
    # Optional custom Block AttnRes routers (overriding default zero routers)
    attn_router_bias: list[float] | None = None
    mlp_router_bias: list[float] | None = None

