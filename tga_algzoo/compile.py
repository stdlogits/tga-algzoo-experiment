"""Mechanistic, zero-search compiler from `shrdlu` to `etaoin` (`docs/shrdlu.md`).

Deterministic translation:
1. Macro expansion & NoPE validation (`shrdlu.expand_macros`, `shrdlu.check_program`).
2. Compact slot allocation and linear-read folding (affine ops, `not`, `one-hot`, `cumsum-vec`,
   `vec-ref` at constant index, and pure functions of `pos`/`tok` cost 0 units).
3. Naturalistic unit-bank lowering across `btga`, `hybrid`, and `bgdn`:
   - `bTGA` attention: `uniform` (0 Q/K), `key`, `when`, `=`, `<>`, `<`/`<=`/`>`/`>=`, `=~`,
     `where` (with default gating), `lex`, `-select` anti-pointers, `gated-pool`, `rank~`.
   - `bGDN` shifts & state: `shift` (pure causal conv tap with `α -> 0`), `latch` (`α ∈ {0,1}`,
     `β ∈ {0,1}`), `accum` / `reset-count` / `step-index`, `kv-store` + `kv-get` (`β = 1`
     delta-rule overwrite with conv lag alignment and `B_h` wiring), and `toggle` (`α = 1`,
     `β = 2` Householder sign-flip with `RMSNorm_D` readout).
   - Local SwiGLU MLPs: exact 2-unit bilinear multiply (`SiLU(a) b + SiLU(-a)(-b) = a b`),
     1-unit `ReLU`/`max`/`min`, 2-unit `abs`/steps/bands/`xor`/`and`/`or`/`if`, threshold
     banks for `bin`/`cond`, Fourier clock quadrature for `(% (+ a b) p)`, sparse `combine`,
     and `W_U`-null-space `scale-temp`.
4. Exact assembly into an `asm.Listing` (runnable in `asm.interpret` and convertible to a real
   PyTorch model via `asm.assemble`).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

try:
    from scipy.linalg import cho_factor as _scipy_cho_factor
    from scipy.linalg import cho_solve as _scipy_cho_solve
    from scipy.linalg import eigh as _scipy_eigh
except ImportError:  # pragma: no cover
    _scipy_cho_factor = None
    _scipy_cho_solve = None
    _scipy_eigh = None

from . import asm, shrdlu

BIAS_AMP = 2.0         # natural O(1) constant bias direction (matches real trained |μ_E|/rms_c ≈ 1–2)
VAL_EMBED_AMP = 0.15   # natural continuous val embed scale (matches real trained |bias|/|e| ≈ 3–8 without 12x spike)
WRITE_SCALE = 0.12     # natural per-layer residual write scale (keeps ||Δr|| << ||r|| without giant anchor)
GATE_OPEN = 10.0       # saturated open sigmoid gate on bias (sigmoid(10) ≈ 1)
STEP_GAIN = 24.0       # sharp step / threshold gain
ATTN_SHARP = 40.0      # sharp bTGA query norm gain γ


def _simplex_frame(K: int) -> np.ndarray:
    """Deterministic unit-norm zero-mean regular simplex `[K, K-1]` (exact `1` vs `-1/(K-1)` dots)."""
    if K <= 1:
        return np.zeros((K, 0), dtype=np.float64)
    if K == 4:
        # Exact symmetric tetrahedron (identical float32 entry magnitudes -> zero asymmetric tie noise!)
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
    """Deterministic Welch-bound Grassmannian / Equiangular Tight Frame `[M, m]` (`m < M`).

    Uses Tropp–Dhillon–Heath–Strohmer alternating spectral projection starting from a deterministic
    DCT-II seed: zero search, zero randomness, near-optimal mutual coherence `μ ≈ sqrt((M-m)/(m(M-1)))`.
    """
    return _etf_frame_cached(M, m, n_iter).copy()


def _silu_inv(y: float) -> float:
    """Exact inverse of `SiLU(z) = z * sigmoid(z)` on `y > 0` (12 Newton steps, exact to 1e-13)."""
    z = max(float(y) + 0.5, 1.0)
    for _ in range(12):
        s = 1.0 / (1.0 + math.exp(-z))
        f = z * s - y
        df = s * (1.0 + z * (1.0 - s))
        z -= f / max(df, 1e-12)
    return z


def _scan_input_usage(body: list[Any]) -> dict[str, bool]:
    """Scan expanded shrdlu AST to determine which input views (`pos`/`tok` categorical, scalar, linear) are needed."""
    u = {
        "pos_cat": False,
        "pos_scalar": False,
        "tok_exact_linear": False,
        "tok_scalar": False,
        "uses_mod": False,
    }
    SCALAR_OPS = {"+", "-", "*", "/", "%", "abs", "min", "max", "bin", "<", "<=", ">", ">="}
    LINEAR_TOK_OPS = {"one-hot", "gated-pool", "kv-store", "kv-get", "%", "modulo"}
    KERNEL_OPS = {"select", "select~", "-select", "-select~"}

    def walk(e: Any, in_kernel: bool = False) -> None:
        if isinstance(e, str):
            if e == "pos":
                u["pos_cat"] = True
            return
        if not isinstance(e, list) or not e:
            return
        h = e[0]
        if not isinstance(h, str):
            for sub in e:
                walk(sub, in_kernel)
            return
        if h in ("%", "modulo"):
            u["uses_mod"] = True
        if h in ("define", "define-rep") and len(e) >= 3:
            walk(e[2], in_kernel)
            return
        if h in ("let", "let*") and len(e) >= 3:
            for b in e[1]:
                if isinstance(b, list) and len(b) >= 2:
                    walk(b[1], in_kernel)
            for sub in e[2:]:
                walk(sub, in_kernel)
            return
        if h == "ema~":
            u["pos_cat"] = True
            return
        if h in KERNEL_OPS:
            for sub in e[1:]:
                walk(sub, in_kernel=True)
            return
        if in_kernel:
            # Bare `(key pos)` as a scalar score factor needs `pos_scalar`!
            if h == "key" and len(e) == 2 and e[1] == "pos":
                u["pos_scalar"] = True
                return
            if h in ("=", "<>", "<", "<=", ">", ">="):
                for sub in e[1:]:
                    if sub == "pos" or (isinstance(sub, list) and len(sub) == 2 and sub[0] == "key" and sub[1] == "pos"):
                        u["pos_cat"] = True
                    else:
                        walk(sub, in_kernel=True)
                return
            for sub in e[1:]:
                walk(sub, in_kernel=True)
            return
        if h in LINEAR_TOK_OPS:
            def _mark_tok(sub: Any) -> None:
                if sub == "in":
                    u["tok_exact_linear"] = True
                elif isinstance(sub, list):
                    for z in sub:
                        _mark_tok(z)
            for sub in e[1:]:
                _mark_tok(sub)
                walk(sub, in_kernel=False)
            return
        if h in SCALAR_OPS:
            for sub in e[1:]:
                if sub == "pos":
                    u["pos_scalar"] = True
                elif sub == "in":
                    u["tok_scalar"] = True
                else:
                    walk(sub, in_kernel=False)
            return
        if h in ("=", "<>"):
            for sub in e[1:]:
                if sub == "in":
                    u["tok_exact_linear"] = True
                else:
                    walk(sub, in_kernel=False)
            return
        for sub in e[1:]:
            walk(sub, in_kernel=in_kernel)

    for form in body:
        walk(form, in_kernel=False)
    return u


class CompileError(ValueError):
    """Raised when a shrdlu construct cannot be lowered to the requested architecture."""


@dataclass
class LinearStream:
    """A stream represented as a linear readout of the residual stream (0 units to transform).

    - Scalar (`real`/`bool`): `W` has shape `[1, d]` so `val = (r @ W[0])` (or `r_hat @ W[0] * rho`).
    - Discrete `enum`/`pos` or `vec`/`logits`: `W` has shape `[K, d]` (one-hot / class basis).
      When `scalar_w` is also present (`[1, d]`), the stream can be read either as an integer scalar
      (e.g. in `< pos ...`) or as a one-hot vector (e.g. in `(= tok ...)` or readout).
    """

    kind: str                       # real | bool | enum | pos | vec | logits
    W: np.ndarray                   # [K, d_cur] linear map in residual coordinates (anchor = slot 0)
    domain: int | None = None
    scalar_w: np.ndarray | None = None   # [1, d_cur] optional scalar view for enum/pos
    is_none_w: np.ndarray | None = None  # [1, d_cur] optional 0/1 'none mask in residual coords
    layer_ready: int = 0            # earliest layer index that can read this stream
    sublayer_ready: str = "attn"    # "attn" or "mlp" at `layer_ready`
    # Optional lazy causal shift lag (folded into bGDN conv taps; materialized on demand for non-conv sites)
    lag: int = 0
    _lag_materialized: LinearStream | None = None
    # Original class indices when narrowed to a linear subset of a discrete domain
    active_indices: tuple[int, ...] | None = None
    # True only for `(accum 1 1)` synthesized `pos` stream (1..n) awaiting `(- ... 1)` in `step-index`
    is_step_index_accum: bool = False
    # True when discrete basis rows live in a superposed ETF frame (use SiLU-thresholded Q/K reads)
    superposed: bool = False
    # Optional lazy scalar materializer for 0-MLP concave/linear readout streams (`bin`, `reset-count`, `cond`)
    lazy_scalar_fn: Any = None
    _lazy_scalar_cached: LinearStream | None = None
    # Cached reduced pseudoinverse `pinv(W.T)` of shape `[K, d_0]`
    _pinv_T: np.ndarray | None = None


@dataclass
class CompiledKernel:
    """Parsed attention kernel spec ready to be lowered into a bTGA head."""

    kind: str                       # uniform | select | select~ | -select | -select~ | ema~
    score_expr: Any | None = None
    temp: float = 1.0
    anti: bool = False
    soft: bool = False
    lam: float = 0.0


@dataclass
class CompiledStore:
    """Deferred `kv-store` specification lowered when queried by `kv-get`."""

    key_expr: Any
    val_expr: Any
    decay: float
    env_snapshot: dict[str, Any]


@dataclass
class _HeadSpec:
    mixer: str                      # "btga" | "bgdn"
    q_reads: list[np.ndarray] = field(default_factory=list)
    k_reads: list[np.ndarray] = field(default_factory=list)
    B_entries: list[tuple[int, int, float]] = field(default_factory=list)
    gammas: list[float] = field(default_factory=list)
    q_convs: list[np.ndarray] = field(default_factory=list)
    k_convs: list[np.ndarray] = field(default_factory=list)
    v_convs: list[np.ndarray] = field(default_factory=list)
    ov_units: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=list)  # (gate, v, write)
    a_read: np.ndarray | None = None
    b_read: np.ndarray | None = None
    A_log: float = 0.0
    dt_bias: float = -15.0


@dataclass
class _LayerBuilder:
    mixer: str
    heads: list[_HeadSpec] = field(default_factory=list)
    mlps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=list)  # (gate, up, down)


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


class _Compiler:
    def __init__(self, prog: shrdlu.Program, *, conv_size: int = 4) -> None:
        self.prog = shrdlu.expand_macros(prog)
        issues = shrdlu.check_program(self.prog, _already_expanded=True)
        if issues:
            raise CompileError("invalid shrdlu program: " + "; ".join(issues))
        self.conv_size = conv_size
        self._tok_lit_cache: dict[str, int] = {}
        self._usage = _scan_input_usage(self.prog.body)
        self._bias_amp = BIAS_AMP
        self.d = 1  # slot 0 = natural O(1) shared bias direction
        self.layers: list[_LayerBuilder] = []
        self.embed_vecs: np.ndarray | None = None
        self.pos_vecs: np.ndarray | None = None
        self.val_bias_slots: dict[int, float] = {}
        self.val_embed_slots: dict[int, float] = {}
        self.sym_table = dict(shrdlu._DEFAULT_SYMBOLS)
        self.sym_table["'none"] = self.prog.out - 1

        # Allocate natural O(1) input embeddings with always-on superposition & dead-input omission!
        self.env: dict[str, Any] = {}
        self.env["n"] = self._const_stream(float(self.prog.n))
        self.env["uniform"] = CompiledKernel(kind="uniform")

        has_tok = self.prog.vocab is not None
        V = self.prog.vocab if has_tok else 0
        has_pos = not self.prog.nope
        n = self.prog.n if has_pos else 0
        pos_cat = has_pos and self._usage["pos_cat"]
        pos_scalar = has_pos and self._usage["pos_scalar"]
        tok_exact = has_tok and self._usage["tok_exact_linear"]
        tok_scalar = has_tok and self._usage["tok_scalar"]

        # Exact geometric slot accounting: regular simplex uses `K - 1` slots with exact linear indicators,
        # scalar view, and subset comparisons (0 extra MLPs). Switch to Welch-bound ETF only when it strictly
        # reduces total slot count over the exact simplex (`m_etf + scalar_slot < K - 1`)!
        m_tok_etf = max(4, min(V - 2, math.ceil(0.67 * V))) if V >= 7 else V
        m_pos_etf = max(4, min(n - 2, math.ceil(0.67 * n))) if n >= 7 else n
        use_tok_etf = has_tok and (not tok_exact) and (V >= 7) and (m_tok_etf + (1 if tok_scalar else 0) < V - 1)
        use_pos_etf = pos_cat and (n >= 7) and (m_pos_etf + (1 if pos_scalar else 0) < n - 1)

        sig_sq = 0.0
        if has_tok:
            if use_tok_etf:
                m_tok = max(4, min(V - 2, math.ceil(0.67 * V)))
                tok_slots = self._alloc(m_tok)
                E_tok = _etf_frame(V, m_tok)
                self.embed_vecs = np.zeros((V, self.d), dtype=np.float64)
                self.embed_vecs[:, 0] = self._bias_amp
                self.embed_vecs[:, tok_slots] = E_tok * 0.45
                W_tok = np.zeros((V, self.d), dtype=np.float64)
                W_tok[:, tok_slots] = E_tok / 0.45
                sw_tok = None
                if tok_scalar:
                    ts_slot = self._alloc(1)[0]
                    self.embed_vecs = _pad_vec(self.embed_vecs, self.d)
                    scale_t = 0.45 / max(1, V - 1)
                    self.embed_vecs[:, ts_slot] = np.arange(V, dtype=np.float64) * scale_t
                    sw_tok = np.zeros((1, self.d), dtype=np.float64)
                    sw_tok[0, ts_slot] = 1.0 / scale_t
                    W_tok = _pad_vec(W_tok, self.d)
                    sig_sq += 0.45 ** 2
                self.env["in"] = LinearStream(kind="enum", W=W_tok, domain=V, scalar_w=sw_tok, superposed=True)
                sig_sq += 0.45 ** 2
            elif V >= 2:
                S_tok = _simplex_frame(V)
                tok_slots = self._alloc(V - 1)
                self.embed_vecs = np.zeros((V, self.d), dtype=np.float64)
                self.embed_vecs[:, 0] = self._bias_amp
                self.embed_vecs[:, tok_slots] = S_tok * 0.45
                W_tok = np.zeros((V, self.d), dtype=np.float64)
                W_tok[:, tok_slots] = ((V - 1.0) / V) * (S_tok / 0.45)
                W_tok[:, 0] = (1.0 / V) / self._bias_amp
                sw_tok = np.sum(W_tok * np.arange(V, dtype=np.float64)[:, None], axis=0, keepdims=True)
                self.env["in"] = LinearStream(kind="enum", W=W_tok, domain=V, scalar_w=sw_tok)
                sig_sq += 0.45 ** 2
            else:
                self.embed_vecs = np.zeros((1, self.d), dtype=np.float64)
                self.embed_vecs[0, 0] = self._bias_amp
                W_tok = np.zeros((1, self.d), dtype=np.float64)
                W_tok[0, 0] = 1.0 / self._bias_amp
                sw_tok = np.zeros((1, self.d), dtype=np.float64)
                self.env["in"] = LinearStream(kind="enum", W=W_tok, domain=V, scalar_w=sw_tok)
                sig_sq += 0.45 ** 2
        else:
            if self.prog.arch == "btga" and self.prog.nope:
                raise CompileError("btga with continuous (val) requires learned pos (remove (nope))")
            x_slot = self._alloc(1)[0]
            self.val_embed_slots[x_slot] = VAL_EMBED_AMP
            if self.prog.nope:
                self.val_bias_slots[0] = self._bias_amp
            W_x = np.zeros((1, self.d), dtype=np.float64)
            W_x[0, x_slot] = 1.0 / VAL_EMBED_AMP
            self.env["x"] = LinearStream(kind="real", W=W_x)
            sig_sq += VAL_EMBED_AMP ** 2

        if has_pos:
            if use_pos_etf:
                m_pos = max(4, min(n - 2, math.ceil(0.67 * n)))
                pos_slots = self._alloc(m_pos)
                E_pos = _etf_frame(n, m_pos)
                self.pos_vecs = np.zeros((n, self.d), dtype=np.float64)
                if not has_tok:
                    self.pos_vecs[:, 0] = self._bias_amp
                self.pos_vecs[:, pos_slots] = E_pos * 0.45
                W_pos = np.zeros((n, self.d), dtype=np.float64)
                W_pos[:, pos_slots] = E_pos / 0.45
                sw_pos = None
                if pos_scalar:
                    ps_slot = self._alloc(1)[0]
                    self.pos_vecs = _pad_vec(self.pos_vecs, self.d)
                    mid_p = 0.5 * (n - 1)
                    scale_p = 0.45 / max(1.0, mid_p)
                    self.pos_vecs[:, ps_slot] = (np.arange(n, dtype=np.float64) - mid_p) * scale_p
                    sw_pos = np.zeros((1, self.d), dtype=np.float64)
                    sw_pos[0, ps_slot] = 1.0 / scale_p
                    sw_pos[0, 0] = mid_p / self._bias_amp
                    W_pos = _pad_vec(W_pos, self.d)
                    sig_sq += 0.25 * (0.45 ** 2)
                self.env["pos"] = LinearStream(kind="pos", W=W_pos, domain=n, scalar_w=sw_pos, superposed=True)
                sig_sq += 0.45 ** 2
            elif pos_cat:
                if n >= 2:
                    S_pos = _simplex_frame(n)
                    pos_slots = self._alloc(n - 1)
                    self.pos_vecs = np.zeros((n, self.d), dtype=np.float64)
                    if not has_tok:
                        self.pos_vecs[:, 0] = self._bias_amp
                    self.pos_vecs[:, pos_slots] = S_pos * 0.45
                    W_pos = np.zeros((n, self.d), dtype=np.float64)
                    W_pos[:, pos_slots] = ((n - 1.0) / n) * (S_pos / 0.45)
                    W_pos[:, 0] = (1.0 / n) / self._bias_amp
                    sw_pos = np.sum(W_pos * np.arange(n, dtype=np.float64)[:, None], axis=0, keepdims=True)
                else:
                    self.pos_vecs = np.zeros((1, self.d), dtype=np.float64)
                    if not has_tok:
                        self.pos_vecs[0, 0] = self._bias_amp
                    W_pos = np.zeros((1, self.d), dtype=np.float64)
                    W_pos[0, 0] = 1.0 / self._bias_amp
                    sw_pos = np.zeros((1, self.d), dtype=np.float64)
                self.env["pos"] = LinearStream(kind="pos", W=W_pos, domain=n, scalar_w=sw_pos)
                sig_sq += 0.45 ** 2
            elif pos_scalar:
                ps_slot = self._alloc(1)[0]
                self.pos_vecs = np.zeros((n, self.d), dtype=np.float64)
                if not has_tok:
                    self.pos_vecs[:, 0] = self._bias_amp
                mid_p = 0.5 * (n - 1)
                scale_p = 0.45 / max(1.0, mid_p)
                self.pos_vecs[:, ps_slot] = (np.arange(n, dtype=np.float64) - mid_p) * scale_p
                W_pos = np.zeros((1, self.d), dtype=np.float64)
                W_pos[0, ps_slot] = 1.0 / scale_p
                W_pos[0, 0] = mid_p / self._bias_amp
                self.env["pos"] = LinearStream(kind="pos", W=W_pos, domain=n, scalar_w=W_pos.copy())
                sig_sq += 0.25 * (0.45 ** 2)
            else:
                # `pos` is unused in the program -> 0 slots (just bias if continuous `val`)!
                self.pos_vecs = np.zeros((n, self.d), dtype=np.float64)
                if not has_tok:
                    self.pos_vecs[:, 0] = self._bias_amp
                self.env["pos"] = self._const_stream(0.0, kind="pos")

        self._r_sq_embed = self._bias_amp ** 2 + sig_sq
        self._n_embed_slots = self.d
        self._null_temp_slots: set[int] = set()
        self._slot_groups: list[list[int]] = []
        self._soft_margin_slots: set[int] = set()

    # --- Slot & layer management ---
    def _alloc(self, k: int) -> list[int]:
        slots = list(range(self.d, self.d + k))
        self.d += k
        if hasattr(self, "_slot_groups") and slots:
            self._slot_groups.append(slots)
        return slots

    def _anchor(self, scale: float = 1.0) -> np.ndarray:
        v = np.zeros(self.d, dtype=np.float64)
        v[0] = scale / self._bias_amp
        return v

    def _const_stream(self, val: float, kind: str = "real", is_none: bool = False) -> LinearStream:
        W = np.zeros((1, self.d), dtype=np.float64)
        W[0, 0] = val / self._bias_amp
        in_w = None
        if is_none:
            in_w = np.zeros((1, self.d), dtype=np.float64)
            in_w[0, 0] = 1.0 / self._bias_amp
        return LinearStream(kind=kind, W=W, is_none_w=in_w)

    def _vec_of(self, s: LinearStream) -> np.ndarray:
        """Return scalar read vector `[d]` in current `self.d` (materializing lazy scalar streams if needed)."""
        if s.scalar_w is not None:
            return _pad_vec(s.scalar_w[0], self.d)
        if s.W.shape[0] == 1:
            return _pad_vec(s.W[0], self.d)
        if s.lazy_scalar_fn is not None:
            if s._lazy_scalar_cached is None:
                s._lazy_scalar_cached = s.lazy_scalar_fn()
            return self._vec_of(s._lazy_scalar_cached)
        raise CompileError(f"expected scalar stream, got {s.kind} of width {s.W.shape[0]}")

    def _mat_of(self, s: LinearStream) -> np.ndarray:
        """Return `[K, d]` read matrix in current `self.d`."""
        return _pad_vec(s.W, self.d)

    def _materialize_lag(self, s: LinearStream) -> LinearStream:
        """Materialize a lazy `lag > 0` stream into a lag-0 residual stream on demand (at most once)."""
        if s.lag <= 0:
            return s
        if s._lag_materialized is None:
            s._lag_materialized = self._emit_bgdn_shift(s.lag, s)
        return s._lag_materialized

    def _align_lags(self, args: list[LinearStream]) -> tuple[list[LinearStream], int]:
        """If all non-constant operands share a single `lag`, preserve it; otherwise materialize to lag 0."""
        lags = {a.lag for a in args if self._is_const_scalar(a) is None}
        if len(lags) == 1:
            return args, next(iter(lags))
        if not lags:
            return args, 0
        return [self._materialize_lag(a) for a in args], 0

    def _encode_tok_lit(self, expr: str) -> int:
        cached = self._tok_lit_cache.get(expr)
        if cached is not None:
            return cached
        if not self.prog.tokenizer:
            raise CompileError(f"string token literal {expr} requires a loadable (tokenizer ...) in header")
        ids = shrdlu._encode_hf_token_cached(self.prog.tokenizer, asm.unquote_str(expr))
        if not ids:
            if shrdlu._load_hf_tokenizer(self.prog.tokenizer) is None:
                raise CompileError(f"string token literal {expr} requires a loadable (tokenizer ...) in header")
            raise CompileError(f"string token literal {expr} encoded to [] (expected 1 token ID)")
        if len(ids) != 1:
            raise CompileError(f"string token literal {expr} encoded to {list(ids)} (expected 1 token ID)")
        tid = int(ids[0])
        self._tok_lit_cache[expr] = tid
        return tid

    def _pinv_T_of(self, s: LinearStream) -> np.ndarray:
        """Return cached reduced pseudoinverse `pinv(s.W.T)` of shape `[K, d_0]`."""
        if s._pinv_T is None:
            s._pinv_T = np.linalg.pinv(s.W.T)
        return s._pinv_T

    def _linear_subset_support(self, cond: LinearStream, val: LinearStream) -> list[int] | None:
        """Pure linear algebra: if boolean `cond` equals `Σ_{c ∈ S} val.W[c]` for a strict subset `S`, return `S`."""
        if val.superposed or val.W.shape[0] < 2 or cond.lag != val.lag:
            return None
        w_c = self._vec_of(cond)
        W_orig = val.W
        d_0 = W_orig.shape[1]
        if w_c.shape[0] > d_0 and float(np.abs(w_c[d_0:]).max()) > 1e-4 / (1.0 - 1e-5):
            return None
        w_head = w_c[:d_0]
        alpha = self._pinv_T_of(val) @ w_head
        if not np.allclose(alpha @ W_orig, w_head, atol=1e-4):
            return None
        if not np.all((np.abs(alpha) < 1e-4) | (np.abs(alpha - 1.0) < 1e-4)):
            return None
        subset = [c for c in range(W_orig.shape[0]) if alpha[c] > 0.5]
        return subset if 0 < len(subset) < W_orig.shape[0] else None

    def _try_linear_bool_combine(self, op: str, args: list[LinearStream]) -> LinearStream | None:
        """Pure linear algebra: if all boolean `args` are exact `0/1` subset indicators of the same
        non-superposed discrete input basis (`tok` or `pos`) at a shared `lag`, combine them with 0 MLPs!
        (`or` -> union indicator `max_i α_i`, `and` -> intersection indicator `min_i α_i`, preserving `lag`)."""
        if len(args) < 2:
            return None
        lags = {a.lag for a in args if self._is_const_scalar(a) is None}
        if len(lags) > 1:
            return None
        common_lag = next(iter(lags)) if lags else 0
        vecs = [self._vec_of(a) for a in args]
        tail_tol = 1e-4 / (1.0 - 1e-5)
        for bname in ("in", "pos"):
            bs = self.env.get(bname)
            if bs is None or bs.superposed or bs.W.shape[0] < 2:
                continue
            W_orig = bs.W
            d_0 = W_orig.shape[1]
            # Early-reject if any vector has nonzeros past `d_0`!
            if any(v.shape[0] > d_0 and float(np.abs(v[d_0:]).max()) > tail_tol for v in vecs):
                continue
            P = self._pinv_T_of(bs)
            alphas: list[np.ndarray] = []
            ok = True
            for v in vecs:
                v_head = v[:d_0]
                al = P @ v_head
                if not np.allclose(al @ W_orig, v_head, atol=1e-4) or not np.all((np.abs(al) < 1e-4) | (np.abs(al - 1.0) < 1e-4)):
                    ok = False
                    break
                alphas.append((al > 0.5).astype(np.float64))
            if not ok:
                continue
            comb = np.clip(np.sum(alphas, axis=0), 0.0, 1.0) if op == "or" else np.prod(alphas, axis=0)
            w_out = _pad_vec(comb @ W_orig, self.d)
            lr, sr = self._join_ready(args)
            return LinearStream(kind="bool", W=w_out[None, :], domain=2, layer_ready=lr, sublayer_ready=sr, lag=common_lag)
        return None

    def _ready_attn_layer(self, deps: list[LinearStream], want_mixer: str) -> int:
        """Earliest layer `l` whose mixer can read all `deps` and matches `want_mixer`."""
        if self.prog.arch == "btga" and want_mixer != "btga":
            raise CompileError(f"cannot lower {want_mixer!r} operation on pure 'btga' architecture")
        if self.prog.arch == "bgdn" and want_mixer != "bgdn":
            raise CompileError(f"cannot lower {want_mixer!r} operation on pure 'bgdn' architecture")
        min_l = 0
        for s in deps:
            req = s.layer_ready + (1 if s.sublayer_ready == "mlp" else 0)
            if req > min_l:
                min_l = req
        if self.prog.arch == "hybrid" and want_mixer == "bgdn":
            for i in range(min(min_l, len(self.layers))):
                if self.layers[i].mixer == "btga":
                    raise CompileError("hybrid architecture cannot place bGDN after the final bTGA layer")
        # Ensure we have a layer at >= min_l with the requested mixer
        l = min_l
        while True:
            while len(self.layers) <= l:
                if self.prog.arch == "btga":
                    mx = "btga"
                elif self.prog.arch == "bgdn":
                    mx = "bgdn"
                else:  # hybrid: bgdn on earlier layers, btga on last layer
                    if self.layers and self.layers[-1].mixer == "btga":
                        raise CompileError("hybrid architecture cannot add layers after the final bTGA layer")
                    mx = want_mixer
                self.layers.append(_LayerBuilder(mixer=mx))
            if self.layers[l].mixer == want_mixer:
                return l
            if self.prog.arch == "hybrid" and not self.layers[l].heads and not self.layers[l].mlps:
                self.layers[l].mixer = want_mixer
                return l
            l += 1

    def _ready_mlp_layer(self, deps: list[LinearStream]) -> int:
        """Earliest layer `l` whose MLP sublayer can read all `deps`."""
        min_l = 0
        for s in deps:
            req = s.layer_ready + (1 if s.sublayer_ready == "mlp" else 0)
            # If ready at (l, "attn"), MLP of layer l can ALREADY read it!
            if s.sublayer_ready == "attn":
                req = s.layer_ready
            if req > min_l:
                min_l = req
        while len(self.layers) <= min_l:
            if self.prog.arch == "hybrid" and self.layers and self.layers[-1].mixer == "btga":
                raise CompileError("hybrid architecture cannot add an MLP layer after the final bTGA layer")
            mx = "btga" if self.prog.arch == "btga" else "bgdn"
            self.layers.append(_LayerBuilder(mixer=mx))
        return min_l

    def _emit_mul_mlp(self, l: int, a_vec: np.ndarray, b_vec: np.ndarray, out_slot: int, scale: float = 1.0) -> None:
        """Exact 2-unit SwiGLU bilinear multiply: SiLU(a)*b + SiLU(-a)*(-b) == a*b identically!"""
        # Note: in rms-normed residual r_hat = r / rho, (a·r_hat)*(b·r_hat) = (a·r)(b·r)/rho^2.
        # Because rho ≈ ANCHOR_AMP / sqrt(d), we defer exact rho scaling at finalization via
        # a tagged scale factor? Even better: since r_0 / rho ≈ sqrt(d) (exact for anchor-dominated r),
        # actually wait: rho = sqrt(mean(r^2)) ≈ ANCHOR_AMP / sqrt(d) ONLY when d is fixed!
        # Wait: self.d grows during compilation! So keep a symbolic `_rho_pow` factor OR normalize
        # using `ANCHOR_AMP` at finalize time!
        # Wait: check! In `SiLU(a·r_hat) * (b·r_hat) + SiLU(-a·r_hat) * (-b·r_hat) = (a·r_hat) * (b·r_hat)`,
        # if we scale `a` and `b` by `1` during compilation, `r_hat = r / rho`, so `a·r_hat = (a·r)/rho`,
        # which has TWO factors of `1/rho` (while `anchor` read `u = (1/A0) e_0` has `u·r_hat = 1/rho`!).
        # When final `d` is known, `rho_0 = ANCHOR_AMP / sqrt(d)`: every 1-factor read `w·r_hat` multiplies
        # by `1/rho_0`! So if we multiply every MLP `down` (and OV `write`) by `rho_0` (for linear-in-r_hat
        # units) or `rho_0^2` (for quadratic-in-r_hat units like `a*b` and `step`!), we get EXACT calibration!
        # Let's track the `rho_pow` of every MLP/OV unit cleanly so finalization scales them to exact float values!
        w_out = np.zeros(self.d, dtype=np.float64)
        w_out[out_slot] = scale
        self._emit_mlp_tagged(l, a_vec, b_vec, w_out, rho_pow=2)
        self._emit_mlp_tagged(l, -a_vec, -b_vec, w_out, rho_pow=2)

    def _emit_mlp_tagged(
        self, l: int, gate: np.ndarray, up: np.ndarray, down: np.ndarray, rho_pow: int
    ) -> None:
        # Store rho_pow cleanly in a parallel list on _LayerBuilder
        if not hasattr(self.layers[l], "mlp_rho_pow"):
            self.layers[l].mlp_rho_pow = []
        self.layers[l].mlps.append((gate.copy(), up.copy(), down.copy()))
        self.layers[l].mlp_rho_pow.append(rho_pow)

    def _emit_step_mlp_vec(self, l: int, z_vec: np.ndarray, w_write: np.ndarray, delta: float = 0.2) -> None:
        """Emit a calibrated 2-unit SiLU step writing vector `w_write` when `z_vec · r > 0`."""
        G = 8.0 / max(delta, 0.02)
        g1 = G * (_pad_vec(z_vec, self.d) + self._anchor(delta))
        g2 = G * (_pad_vec(z_vec, self.d) - self._anchor(delta))
        u = self._anchor(1.0)
        sc = 1.0 / (2.0 * G * delta)
        self._emit_mlp_tagged(l, g1, u, sc * _pad_vec(w_write, self.d), rho_pow=2)
        self._emit_mlp_tagged(l, g2, u, -sc * _pad_vec(w_write, self.d), rho_pow=2)

    def _emit_step_mlp_cal(
        self, l: int, diff_vec: np.ndarray, out_slot: int, scale: float = 1.0, delta: float = 0.2
    ) -> None:
        """Exact calibrated 2-unit SwiGLU 0/1 step compensating for rho^2."""
        # Scale G inversely with delta so G * delta >= 12 (sharp step even for tight thresholds!)
        G = max(STEP_GAIN, 12.0 / max(1e-4, delta))
        g1 = G * (diff_vec + (0.5 * delta) * self._anchor(1.0))
        g2 = G * (diff_vec - (0.5 * delta) * self._anchor(1.0))
        u = self._anchor(1.0)
        d_pos = np.zeros(self.d, dtype=np.float64)
        d_pos[out_slot] = scale / (G * delta)
        d_neg = np.zeros(self.d, dtype=np.float64)
        d_neg[out_slot] = -scale / (G * delta)
        self._emit_mlp_tagged(l, g1, u, d_pos, rho_pow=2)
        self._emit_mlp_tagged(l, g2, u, d_neg, rho_pow=2)

    def _emit_relu_mlp_cal(self, l: int, z_vec: np.ndarray, out_slot: int, scale: float = 1.0) -> None:
        """Exact calibrated 1-unit SwiGLU ReLU(z): SiLU(G*z) * anchor / G."""
        G = STEP_GAIN
        g = G * z_vec
        u = self._anchor(1.0)
        w = np.zeros(self.d, dtype=np.float64)
        w[out_slot] = scale / G
        self._emit_mlp_tagged(l, g, u, w, rho_pow=2)

    def _emit_ov_tagged(
        self, head: _HeadSpec, gate: np.ndarray, v: np.ndarray, write: np.ndarray, rho_pow: int
    ) -> None:
        if not hasattr(head, "ov_rho_pow"):
            head.ov_rho_pow = []
        head.ov_units.append((gate.copy(), v.copy(), write.copy()))
        head.ov_rho_pow.append(rho_pow)

    # --- Expression compilation ---
    def compile_program(self) -> asm.Listing:
        last_val = None
        for form in self.prog.body:
            last_val = self._compile_expr(form, self.env)
        if not isinstance(last_val, LinearStream):
            raise CompileError(f"program body must evaluate to a stream, got {type(last_val).__name__}")
        last_val = self._materialize_lag(last_val)

        # Build readout `reads` [C, d]
        C = self.prog.out
        reads = np.zeros((C, self.d), dtype=np.float64)
        if C == 1 and last_val.W.shape[0] == 1:
            # Scalar regression readout: compensate for final RMSNorm rho_0 at finalize time!
            reads[0, : last_val.W.shape[1]] = last_val.W[0]
            self._scalar_readout = True
        elif last_val.W.shape[0] == C:
            reads[:, : last_val.W.shape[1]] = last_val.W * 8.0
        elif last_val.kind == "bool" and C == 2:
            # 0 -> class 0, 1 -> class 1
            w = self._vec_of(last_val)
            a = self._anchor(0.5)
            reads[0] = -8.0 * (w - a)
            reads[1] = 8.0 * (w - a)
        elif last_val.W.shape[0] == 1 and C >= 2:
            # Integer scalar in 0..C-1 -> exact quadratic distance readout -(s - c)^2 = 2 c s - c^2
            # Wait: `2 c s - c^2` is LINEAR in `s` and `anchor` (0 extra units!!)!
            # Check: argmax_c (2 c s - c^2) = round(s) for ALL integer s in 0..C-1!!
            w = self._vec_of(last_val)
            for c in range(C):
                reads[c] = 6.0 * (2.0 * c * w - (c * c) * self._anchor(1.0))
        elif last_val.W.shape[0] < C:
            reads[: last_val.W.shape[0], : last_val.W.shape[1]] = last_val.W * 8.0
        else:
            raise CompileError(f"cannot map output stream of width {last_val.W.shape[0]} to (out {C})")

        return self._finalize(reads)

    def _compile_expr(self, expr: Any, env: dict[str, Any]) -> Any:
        if expr == "#t":
            return self._const_stream(1.0, kind="bool")
        if expr == "#f":
            return self._const_stream(0.0, kind="bool")
        num = _as_num(expr)
        if num is not None:
            return self._const_stream(num, kind="real")
        if shrdlu._is_char(expr):
            return self._const_stream(float(shrdlu._char_code(expr)), kind="enum")
        if asm.is_str_lit(expr):
            return self._const_stream(float(self._encode_tok_lit(expr)), kind="enum")
        if shrdlu._is_sym(expr):
            code = float(self.sym_table.get(expr, self.prog.out - 1))
            return self._const_stream(code, kind="enum", is_none=(expr == "'none"))
        if isinstance(expr, str):
            if expr not in env:
                raise CompileError(f"unbound identifier {expr!r}")
            return env[expr]
        if not isinstance(expr, list) or not expr:
            raise CompileError(f"cannot compile {expr!r}")

        h = expr[0]
        if h == "quote":
            return self._compile_expr(f"'{expr[1]}", env)
        if h in ("define", "define-rep"):
            val = self._compile_expr(expr[2], env)
            env[expr[1]] = val
            return val
        if h == "let":
            sub = dict(env)
            vals = {b[0]: self._compile_expr(b[1], env) for b in expr[1]}
            sub.update(vals)
            out = None
            for bdy in expr[2:]:
                out = self._compile_expr(bdy, sub)
            return out
        if h == "let*":
            sub = dict(env)
            for b in expr[1]:
                sub[b[0]] = self._compile_expr(b[1], sub)
            out = None
            for bdy in expr[2:]:
                out = self._compile_expr(bdy, sub)
            return out

        # --- Attention kernels ---
        if h in shrdlu._KERNEL_HEADS:
            if h == "ema~":
                return CompiledKernel(kind="ema~", lam=float(expr[1]), soft=True)
            anti = h.startswith("-")
            soft = h.endswith("~")
            temp = float(expr[2]) if (soft and len(expr) >= 3) else 1.0
            return CompiledKernel(kind=h, score_expr=expr[1], temp=temp, anti=anti, soft=soft)

        if h == "fetch":
            ker = self._compile_expr(expr[1], env)
            if not isinstance(ker, CompiledKernel):
                raise CompileError(f"fetch expects a kernel, got {type(ker).__name__}")
            val = self._compile_expr(expr[2], env)
            default = self._compile_expr(expr[3], env) if len(expr) >= 4 else None
            return self._compile_fetch(ker, val, default, env)

        if h == "gated-pool":
            ker = self._compile_expr(expr[1], env)
            by = self._compile_expr(expr[2], env)
            return self._compile_gated_pool(ker, by, expr[3], env)

        if h == "rank~":
            v = self._compile_expr(expr[1], env)
            return self._compile_rank_soft(v)

        # --- bGDN shifts & recurrent state ---
        if h == "shift":
            k = int(_as_num(expr[1]))
            src = self._compile_expr(expr[2], env)
            return self._compile_shift(k, src)

        if h in ("accum", "accum~"):
            return self._compile_accum(expr[1], expr[2], env, soft=(h == "accum~"))

        if h == "kv-store":
            dec = float(_as_num(expr[3])) if len(expr) >= 4 and _as_num(expr[3]) is not None else 1.0
            return CompiledStore(key_expr=expr[1], val_expr=expr[2], decay=dec, env_snapshot=dict(env))

        if h == "kv-get":
            st = self._compile_expr(expr[1], env)
            if not isinstance(st, CompiledStore):
                raise CompileError("kv-get expects a kv-store")
            q_expr = expr[2]
            default = self._compile_expr(expr[3], env) if len(expr) >= 4 else None
            return self._compile_kv_get(st, q_expr, default, env)

        if h == "toggle":
            flip_s = self._compile_expr(expr[1], env)
            init = bool(_as_num(expr[2])) if len(expr) >= 3 and _as_num(expr[2]) is not None else (expr[2] == "#t" if len(expr) >= 3 else False)
            return self._compile_toggle(flip_s, init)

        if h == "scan-group":
            op = expr[1]
            elem = self._compile_expr(expr[2], env)
            return self._compile_scan_group(op, elem)

        # --- Vector (vec) ops (0 units!) ---
        if h == "one-hot":
            s = self._compile_expr(expr[1], env)
            if s.W.shape[0] >= 2:
                return LinearStream(
                    kind="vec", W=s.W.copy(), domain=s.W.shape[0],
                    layer_ready=s.layer_ready, sublayer_ready=s.sublayer_ready,
                    lag=s.lag, active_indices=s.active_indices,
                )
            raise CompileError("one-hot requires a discrete enum/pos stream")

        if h == "cumsum-vec":
            v = self._compile_expr(expr[1], env)
            W_c = np.cumsum(v.W, axis=0)
            return LinearStream(
                kind="vec", W=W_c, domain=W_c.shape[0],
                layer_ready=v.layer_ready, sublayer_ready=v.sublayer_ready, lag=v.lag,
            )

        if h == "vec-ref":
            v = self._compile_expr(expr[1], env)
            idx = _as_num(expr[2])
            if idx is not None and float(idx).is_integer():
                i = int(idx)
                return LinearStream(
                    kind="real", W=v.W[i : i + 1].copy(),
                    layer_ready=v.layer_ready, sublayer_ready=v.sublayer_ready, lag=v.lag,
                )
            raise CompileError("dynamic vec-ref not yet lowered")

        if h in ("argmax-vec", "argmin-vec"):
            v = self._compile_expr(expr[1], env)
            sign = 1.0 if h == "argmax-vec" else -1.0
            return LinearStream(
                kind="logits", W=sign * v.W.copy(), domain=v.W.shape[0],
                layer_ready=v.layer_ready, sublayer_ready=v.sublayer_ready, lag=v.lag,
            )

        # --- Local arithmetic (0 units for affine, 2 SwiGLU units for dynamic `*`) ---
        if h in ("+", "-"):
            if self.prog.arch in ("hybrid", "bgdn") and len(expr) >= 3:
                conv_folded = self._try_compile_bgdn_conv_linear(expr, env)
                if conv_folded is not None:
                    return conv_folded
            args = [self._compile_expr(a, env) for a in expr[1:]]
            if h == "-" and len(args) == 1:
                a0 = args[0]
                return LinearStream(
                    kind=a0.kind, W=-a0.W.copy(), domain=a0.domain,
                    scalar_w=None if a0.scalar_w is None else -a0.scalar_w.copy(),
                    layer_ready=a0.layer_ready, sublayer_ready=a0.sublayer_ready, lag=a0.lag,
                )
            args, common_lag = self._align_lags(args)
            # Discrete enum offset `(- enum_stream const)` -> exact 0-unit basis slice (e.g. `kv_overflow`),
            # and NoPE `step-index = (- (accum 1 1) 1)` re-indexes its 1..n scalar view to 0..n-1.
            if h == "-" and len(args) == 2 and args[0].W.shape[0] >= 2:
                c_off = self._is_const_scalar(args[1])
                if args[0].is_step_index_accum and c_off is not None and abs(c_off - 1.0) < 1e-6:
                    sw_sub = np.zeros((1, self.d), dtype=np.float64)
                    Wp = self._mat_of(args[0])
                    for ci in range(Wp.shape[0]):
                        sw_sub[0] += float(ci) * Wp[ci]
                    return LinearStream(
                        kind="pos", W=Wp.copy(), domain=Wp.shape[0],
                        scalar_w=None if args[0].superposed else sw_sub,
                        layer_ready=args[0].layer_ready, sublayer_ready=args[0].sublayer_ready,
                        superposed=args[0].superposed, lag=common_lag,
                    )
                if (
                    self.prog.out >= 2 and args[0].kind == "enum"
                    and c_off is not None and float(c_off).is_integer()
                    and 0 < int(c_off) < args[0].W.shape[0]
                    and args[0].W.shape[0] - int(c_off) == self.prog.out
                ):
                    off = int(c_off)
                    W_sub = self._mat_of(args[0])[off:].copy()
                    sw_sub = np.zeros((1, self.d), dtype=np.float64)
                    for ci in range(W_sub.shape[0]):
                        sw_sub[0] += float(ci) * W_sub[ci]
                    return LinearStream(
                        kind=args[0].kind, W=W_sub, domain=W_sub.shape[0], scalar_w=sw_sub,
                        layer_ready=args[0].layer_ready, sublayer_ready=args[0].sublayer_ready,
                        lag=common_lag,
                    )
            # Check vector + vector vs scalar + scalar
            max_k = max(a.W.shape[0] for a in args)
            if max_k > 1 and all(a.W.shape[0] == max_k for a in args):
                W = self._mat_of(args[0]).copy()
                for a in args[1:]:
                    W = W + self._mat_of(a) if h == "+" else W - self._mat_of(a)
                lr, sr = self._join_ready(args)
                return LinearStream(kind="vec", W=W, domain=max_k, layer_ready=lr, sublayer_ready=sr, lag=common_lag)
            w = self._vec_of(args[0]).copy()
            for a in args[1:]:
                w = w + self._vec_of(a) if h == "+" else w - self._vec_of(a)
            lr, sr = self._join_ready(args)
            return LinearStream(kind="real", W=w[None, :], layer_ready=lr, sublayer_ready=sr, lag=common_lag)

        if h == "*":
            args = [self._compile_expr(a, env) for a in expr[1:]]
            cur = args[0]
            for nxt in args[1:]:
                c_cur = self._is_const_scalar(cur)
                c_nxt = self._is_const_scalar(nxt)
                if c_cur is not None:
                    cur = self._scale_stream(nxt, c_cur)
                elif c_nxt is not None:
                    cur = self._scale_stream(cur, c_nxt)
                else:
                    cur = self._materialize_lag(cur)
                    nxt = self._materialize_lag(nxt)
                    l = self._ready_mlp_layer([cur, nxt])
                    slot = self._alloc(1)[0]
                    self._emit_mul_mlp(l, self._vec_of(cur), self._vec_of(nxt), slot, scale=1.0)
                    W = np.zeros((1, self.d), dtype=np.float64)
                    W[0, slot] = 1.0
                    cur = LinearStream(kind="real", W=W, layer_ready=l + 1, sublayer_ready="attn")
            return cur

        if h == "/":
            a = self._compile_expr(expr[1], env)
            b = self._compile_expr(expr[2], env)
            cb = self._is_const_scalar(b)
            if cb is None or cb == 0.0:
                raise CompileError("division requires a nonzero constant denominator")
            return self._scale_stream(a, 1.0 / cb)

        if h in ("%", "modulo"):
            a_expr = expr[1]
            p = int(_as_num(expr[2]))
            return self._compile_mod(a_expr, p, env)

        if h == "abs":
            a = self._materialize_lag(self._compile_expr(expr[1], env))
            l = self._ready_mlp_layer([a])
            slot = self._alloc(1)[0]
            v = self._vec_of(a)
            self._emit_relu_mlp_cal(l, v, slot, scale=1.0)
            self._emit_relu_mlp_cal(l, -v, slot, scale=1.0)
            W = np.zeros((1, self.d), dtype=np.float64)
            W[0, slot] = 1.0
            return LinearStream(kind="real", W=W, layer_ready=l + 1, sublayer_ready="attn")

        if h in ("min", "max"):
            a = self._materialize_lag(self._compile_expr(expr[1], env))
            b = self._materialize_lag(self._compile_expr(expr[2], env))
            l = self._ready_mlp_layer([a, b])
            slot = self._alloc(1)[0]
            va, vb = self._vec_of(a), self._vec_of(b)
            if h == "max":
                self._emit_relu_mlp_cal(l, vb - va, slot, scale=1.0)
                w = _pad_vec(va, self.d).copy()
                w[slot] += 1.0
            else:
                self._emit_relu_mlp_cal(l, va - vb, slot, scale=1.0)
                w = _pad_vec(va, self.d).copy()
                w[slot] -= 1.0
            return LinearStream(kind="real", W=w[None, :], layer_ready=l + 1, sublayer_ready="attn")

        # --- Comparisons & booleans ---
        if h in shrdlu._CMP_OPS:
            return self._compile_cmp(h, expr[1:], env)

        if h == "not":
            a = self._compile_expr(expr[1], env)
            w = self._anchor(1.0) - self._vec_of(a)
            return LinearStream(
                kind="bool", W=w[None, :], domain=2,
                layer_ready=a.layer_ready, sublayer_ready=a.sublayer_ready, lag=a.lag,
            )

        if h in ("and", "or"):
            raw_args = [self._compile_expr(a, env) for a in expr[1:]]
            lin_b = self._try_linear_bool_combine(h, raw_args)
            if lin_b is not None:
                return lin_b
            args = [self._materialize_lag(a) for a in raw_args]
            l = self._ready_mlp_layer(args)
            slot = self._alloc(1)[0]
            s_vec = sum(self._vec_of(a) for a in args)
            thresh = (len(args) - 0.5) if h == "and" else 0.5
            self._emit_step_mlp_cal(l, s_vec - self._anchor(thresh), slot, scale=1.0)
            W = np.zeros((1, self.d), dtype=np.float64)
            W[0, slot] = 1.0
            return LinearStream(kind="bool", W=W, domain=2, layer_ready=l + 1, sublayer_ready="attn")

        if h == "xor":
            a = self._materialize_lag(self._compile_expr(expr[1], env))
            b = self._materialize_lag(self._compile_expr(expr[2], env))
            l = self._ready_mlp_layer([a, b])
            slot = self._alloc(1)[0]
            va, vb = self._vec_of(a), self._vec_of(b)
            # xor(a, b) = a + b - 2*a*b (exact in 2 SwiGLU units!)
            self._emit_mul_mlp(l, va, vb, slot, scale=-2.0)
            w = _pad_vec(va + vb, self.d)
            w[slot] += 1.0
            return LinearStream(kind="bool", W=w[None, :], domain=2, layer_ready=l + 1, sublayer_ready="attn")

        if h == "bin":
            s = self._materialize_lag(self._compile_expr(expr[1], env))
            cuts = [self._materialize_lag(self._compile_expr(c, env)) for c in expr[2]]
            c_vals = [self._is_const_scalar(c) for c in cuts]
            vs = self._vec_of(s)

            def _materialize_bin() -> LinearStream:
                l_b = self._ready_mlp_layer([s, *cuts])
                slot_b = self._alloc(1)[0]
                vs_b = self._vec_of(s)
                for c_s in cuts:
                    vc = self._vec_of(c_s)
                    self._emit_step_mlp_cal(l_b, vs_b - vc, slot_b, scale=1.0, delta=0.15)
                W_b = np.zeros((1, self.d), dtype=np.float64)
                W_b[0, slot_b] = 1.0
                return LinearStream(kind="enum", W=W_b, domain=len(cuts) + 1, layer_ready=l_b + 1, sublayer_ready="attn")

            # Exact 0-MLP concave piecewise-linear readout for strictly increasing constant cutpoints:
            # L_k(s) = k*s - sum_{m=1..k} c_m has L_k - L_{k-1} = s - c_k, so argmax_k L_k(s) == bin(s, cuts)!
            if cuts and all(cv is not None for cv in c_vals):
                cf = [float(cv) for cv in c_vals]
                if all(cf[i] < cf[i + 1] for i in range(len(cf) - 1)):
                    K_b = len(cf) + 1
                    W_lg = np.zeros((K_b, self.d), dtype=np.float64)
                    pref = 0.0
                    for k_i in range(K_b):
                        if k_i > 0:
                            pref += cf[k_i - 1]
                        W_lg[k_i] = float(k_i) * vs - pref * self._anchor(1.0)
                    return LinearStream(
                        kind="logits", W=W_lg, domain=K_b,
                        layer_ready=s.layer_ready, sublayer_ready=s.sublayer_ready,
                        lazy_scalar_fn=_materialize_bin,
                    )
            return _materialize_bin()

        if h == "if":
            # Detect 3-arg latch `(if (prefix-or w) (accum (if w 0 1) (if w val 0)) 'none)` in hybrid/bgdn:
            # S_t is identically 0 before the first write, so a 1-layer bGDN latch handles `'none` natively!
            if (
                self.prog.arch in ("hybrid", "bgdn")
                and expr[3] == "'none"
                and isinstance(expr[2], list) and len(expr[2]) == 3 and expr[2][0] == "accum"
                and isinstance(expr[2][1], list) and len(expr[2][1]) == 4 and expr[2][1][0] == "if"
                and _as_num(expr[2][1][2]) == 0.0 and _as_num(expr[2][1][3]) == 1.0
                and isinstance(expr[2][2], list) and len(expr[2][2]) == 4 and expr[2][2][0] == "if"
                and expr[2][2][1] == expr[2][1][1] and _as_num(expr[2][2][3]) == 0.0
            ):
                w_s = self._compile_expr(expr[2][1][1], env)
                v_s = self._compile_expr(expr[2][2][2], env)
                latched = self._compile_hard_latch(w_s, v_s)
                if latched.W.shape[0] >= 2 and (
                    latched.active_indices is None
                    or max(latched.active_indices) < self.prog.out - 1
                ):
                    W_lg = np.zeros((self.prog.out, self.d), dtype=np.float64)
                    Wl = self._mat_of(latched)
                    if latched.active_indices is not None:
                        for idx_a, cls_a in enumerate(latched.active_indices):
                            if cls_a < self.prog.out - 1:
                                W_lg[cls_a] = Wl[idx_a]
                    else:
                        K = min(latched.W.shape[0], self.prog.out - 1)
                        W_lg[:K] = Wl[:K]
                    W_lg[self.prog.out - 1] = self._anchor(0.5)
                    return LinearStream(kind="logits", W=W_lg, domain=self.prog.out, layer_ready=latched.layer_ready, sublayer_ready=latched.sublayer_ready)
            c = self._compile_expr(expr[1], env)
            t_s = self._compile_expr(expr[2], env)
            f_s = self._compile_expr(expr[3], env)
            return self._compile_if(c, t_s, f_s)

        if h == "cond":
            clauses = expr[1:]
            # Fast lowering for `(cond (p0 c0) (p1 c1) ... (else ck))` with constant class labels:
            if (
                len(clauses) >= 2
                and clauses[-1][0] == "else"
                and all(_as_num(cl[1]) is not None or shrdlu._is_sym(cl[1]) for cl in clauses)
            ):
                preds = [self._materialize_lag(self._compile_expr(cl[0], env)) for cl in clauses[:-1]]
                vals = [
                    float(_as_num(cl[1])) if _as_num(cl[1]) is not None
                    else float(self.sym_table.get(cl[1], self.prog.out - 1))
                    for cl in clauses
                ]
                # Check if all values are integer class indices in 0..out-1 -> emit exact class logits!
                if all(v.is_integer() and 0 <= int(v) < self.prog.out for v in vals):
                    int_vals = [int(v) for v in vals]

                    def _materialize_cond_mlp() -> LinearStream:
                        l_w = self._ready_mlp_layer(preds)
                        M_cl = len(clauses)
                        W_lg = np.zeros((self.prog.out, self.d), dtype=np.float64)
                        p_vecs = [self._vec_of(p) for p in preds]
                        # True M > d Welch/ETF superposition for >= 4 mutually exclusive cond branches!
                        if M_cl >= 4 and len(set(int_vals)) == M_cl:
                            m_etf = max(3, min(M_cl - 1, math.ceil(0.67 * M_cl)))
                            slots = self._alloc(m_etf)
                            E_cl = _etf_frame(M_cl, m_etf)  # [M_cl, m_etf]
                            W_lg = _pad_vec(W_lg, self.d)
                            for i, pv in enumerate(p_vecs):
                                prev_sum = sum(p_vecs[:i]) if i > 0 else np.zeros(self.d, dtype=np.float64)
                                z_i = pv - 2.0 * prev_sum - self._anchor(0.5)
                                w_i = np.zeros(self.d, dtype=np.float64)
                                w_i[slots] = E_cl[i]
                                self._emit_step_mlp_vec(l_w, z_i, w_i, delta=0.2)
                                W_lg[int_vals[i], slots] += E_cl[i]
                            all_sum = sum(p_vecs)
                            z_e = self._anchor(0.5) - all_sum
                            w_e = np.zeros(self.d, dtype=np.float64)
                            w_e[slots] = E_cl[-1]
                            self._emit_step_mlp_vec(l_w, z_e, w_e, delta=0.2)
                            W_lg[int_vals[-1], slots] += E_cl[-1]
                            return LinearStream(kind="logits", W=W_lg, domain=self.prog.out, layer_ready=l_w + 1, sublayer_ready="attn", superposed=True)
                        slots = self._alloc(M_cl)
                        W_lg = _pad_vec(W_lg, self.d)
                        for i, pv in enumerate(p_vecs):
                            prev_sum = sum(p_vecs[:i]) if i > 0 else np.zeros(self.d, dtype=np.float64)
                            self._emit_step_mlp_cal(l_w, pv - 2.0 * prev_sum - self._anchor(0.5), slots[i], scale=1.0, delta=0.2)
                            W_lg[int_vals[i], slots[i]] += 1.0
                        all_sum = sum(p_vecs)
                        self._emit_step_mlp_cal(l_w, self._anchor(0.5) - all_sum, slots[-1], scale=1.0, delta=0.2)
                        W_lg[int_vals[-1], slots[-1]] += 1.0
                        sw_lg = np.zeros((1, self.d), dtype=np.float64)
                        for ci in range(self.prog.out):
                            sw_lg[0] += float(ci) * W_lg[ci]
                        return LinearStream(kind="logits", W=W_lg, domain=self.prog.out, scalar_w=sw_lg, layer_ready=l_w + 1, sublayer_ready="attn")

                    # Exact 0-MLP linear precedence readout for ANY distinct-class boolean `cond`:
                    # L_{c_i} = p_i - 2 * Σ_{j < i} p_j,  L_{c_else} = 0.5 - 2 * Σ_j p_j.
                    # For ANY boolean tuple (p_0..p_{K-1}) ∈ {0,1}^K: the first true clause i* has L = +1,
                    # all i < i* have L = 0, all i > i* have L <= -1, else has L <= -1.5 (margin >= 0.5)!
                    if len(set(int_vals)) == len(int_vals):
                        W_lg = np.zeros((self.prog.out, self.d), dtype=np.float64)
                        p_vecs = [self._vec_of(p) for p in preds]
                        pref = np.zeros(self.d, dtype=np.float64)
                        for i, pv in enumerate(p_vecs):
                            W_lg[int_vals[i]] = pv - 2.0 * pref
                            pref = pref + pv
                        W_lg[int_vals[-1]] = self._anchor(0.5) - 2.0 * pref
                        lr, sr = self._join_ready(preds)
                        return LinearStream(
                            kind="logits", W=W_lg, domain=self.prog.out,
                            layer_ready=lr, sublayer_ready=sr,
                            lazy_scalar_fn=_materialize_cond_mlp,
                        )
                    return _materialize_cond_mlp()

            # General nested `if` fallback
            cur = None
            for cl in reversed(clauses):
                val = self._compile_expr(cl[1], env)
                if cl[0] == "else":
                    cur = val
                else:
                    cond = self._compile_expr(cl[0], env)
                    if cur is None:
                        cur = self._const_stream(0.0)
                    cur = self._compile_if(cond, val, cur)
            assert cur is not None
            return cur

        if h == "at":
            pos_p = self._compile_expr(expr[1], env)
            val = self._compile_expr(expr[2], env)
            return self._compile_if(pos_p, val, self._const_stream(0.0))

        if h == "combine":
            C = self.prog.out
            dense_terms: list[tuple[float, np.ndarray]] = []
            sparse_rows: dict[int, list[tuple[float, np.ndarray]]] = {}
            deps: list[LinearStream] = []
            for rule in expr[1:]:
                if isinstance(rule, list) and rule and rule[0] == "?":
                    continue
                if not isinstance(rule, list) or not rule or rule[0] not in ("boost", "suppress", "copy"):
                    src_b = self._compile_expr(rule, env)
                    dense_terms.append((1.0, src_b.W))
                    deps.append(src_b)
                    continue
                rk = rule[0]
                if rk in ("boost", "suppress"):
                    sign = 1.0 if rk == "boost" else -1.0
                    cond = self._compile_expr(rule[1], env)
                    tgt_expr = rule[2][1] if (isinstance(rule[2], list) and len(rule[2]) == 2 and rule[2][0] == "out") else rule[2]
                    if _as_num(tgt_expr) is not None:
                        tgt_c = int(_as_num(tgt_expr))
                    elif asm.is_str_lit(tgt_expr):
                        tgt_c = self._encode_tok_lit(tgt_expr)
                    else:
                        tgt_c = shrdlu._char_code(tgt_expr)
                    wt = float(_as_num(rule[3])) if len(rule) >= 4 else 1.0
                    vec_c = self._vec_of(cond)
                    lst = sparse_rows.get(tgt_c)
                    if lst is None:
                        sparse_rows[tgt_c] = [(sign * wt, vec_c)]
                    else:
                        lst.append((sign * wt, vec_c))
                    deps.append(cond)
                elif rk == "copy":
                    src = self._compile_expr(rule[1], env)
                    wt = float(_as_num(rule[2])) if len(rule) >= 3 else 1.0
                    dense_terms.append((wt, src.W))
                    deps.append(src)
            W = np.zeros((C, self.d), dtype=np.float64)
            for wt, sm in dense_terms:
                K = min(C, sm.shape[0])
                W[:K, : sm.shape[1]] += wt * sm[:K]
            for tgt_c, items in sparse_rows.items():
                row = W[tgt_c]
                for scale_w, v_c in items:
                    row[: v_c.shape[0]] += scale_w * v_c
            lr, sr = self._join_ready(deps) if deps else (0, "attn")
            return LinearStream(kind="logits", W=W, domain=C, layer_ready=lr, sublayer_ready=sr)

        if h == "scale-temp":
            lg = self._compile_expr(expr[1], env)
            temp = self._compile_expr(expr[2], env)
            # Null-space temperature neuron: write sqrt(max(0, T^2 - 1)) * ||r_out|| into an unused slot orthogonal to W_U
            l = self._ready_mlp_layer([lg, temp])
            ns_slot = self._alloc(1)[0]
            self._null_temp_slots.add(ns_slot)
            ct = self._is_const_scalar(temp)
            r_norm_est = math.sqrt(self._r_sq_embed)
            if ct is not None:
                amp = math.sqrt(max(0.0, ct * ct - 1.0)) * r_norm_est
                if amp > 0.0:
                    self._emit_relu_mlp_cal(l, self._anchor(1.0), ns_slot, scale=amp)
            else:
                self._emit_relu_mlp_cal(l, self._vec_of(temp) - self._anchor(1.0), ns_slot, scale=r_norm_est)
            return LinearStream(kind="logits", W=self._mat_of(lg), domain=lg.domain, layer_ready=l + 1, sublayer_ready="attn")

        raise CompileError(f"unsupported shrdlu form in compiler: {h!r}")

    def _join_ready(self, deps: list[LinearStream]) -> tuple[int, str]:
        best_l, best_s = 0, "attn"
        for s in deps:
            if (s.layer_ready, 1 if s.sublayer_ready == "mlp" else 0) > (best_l, 1 if best_s == "mlp" else 0):
                best_l, best_s = s.layer_ready, s.sublayer_ready
        return best_l, best_s

    def _is_const_scalar(self, s: LinearStream) -> float | None:
        if s.W.shape[0] != 1:
            return None
        if np.abs(s.W[0, 1:]).max() < 1e-12 if s.W.shape[1] > 1 else True:
            return float(s.W[0, 0] * self._bias_amp)
        return None

    def _scale_stream(self, s: LinearStream, c: float) -> LinearStream:
        return LinearStream(
            kind=s.kind, W=s.W * c, domain=s.domain,
            scalar_w=None if s.scalar_w is None else s.scalar_w * c,
            layer_ready=s.layer_ready, sublayer_ready=s.sublayer_ready, lag=s.lag,
        )

    def _compile_if(self, cond: LinearStream, t_s: LinearStream, f_s: LinearStream) -> LinearStream:
        # Check if condition is a pure constant!
        cc = self._is_const_scalar(cond)
        if cc is not None:
            return t_s if cc > 0.5 else f_s
        # Zero-unit fast paths for `(if cond 1 0)` -> `cond` and `(if cond 0 1)` -> `1 - cond`!
        ct = self._is_const_scalar(t_s)
        cf = self._is_const_scalar(f_s)
        if ct is not None and cf is not None:
            w = (ct - cf) * self._vec_of(cond) + self._anchor(cf)
            return LinearStream(
                kind="real", W=w[None, :],
                layer_ready=cond.layer_ready, sublayer_ready=cond.sublayer_ready, lag=cond.lag,
            )
        # Zero-unit algebraic subset narrowing for `(if cond discrete_stream 'none)`:
        # when `cond` is a linear indicator of a strict subset `S` of `t_s`, restrict `t_s` to `S` directly!
        if f_s.is_none_w is not None and t_s.W.shape[0] >= 2:
            subset = self._linear_subset_support(cond, t_s)
            if subset is not None:
                W_sub = self._mat_of(t_s)[subset].copy()
                orig_idx = t_s.active_indices if t_s.active_indices is not None else tuple(range(t_s.W.shape[0]))
                act_idx = tuple(orig_idx[i] for i in subset)
                in_w = (self._anchor(1.0) - self._vec_of(cond))[None, :]
                lr, sr = self._join_ready([cond, t_s])
                return LinearStream(
                    kind=t_s.kind, W=W_sub, domain=len(subset),
                    is_none_w=in_w, layer_ready=lr, sublayer_ready=sr,
                    lag=t_s.lag, active_indices=act_idx,
                )
        cond = self._materialize_lag(cond)
        t_s = self._materialize_lag(t_s)
        f_s = self._materialize_lag(f_s)
        l = self._ready_mlp_layer([cond, t_s, f_s])
        # Special case: `(if cond enum_stream 'none)` -> exact class logits!
        if (
            f_s.is_none_w is not None and t_s.W.shape[0] >= 2
            and self.prog.out == t_s.W.shape[0] + 1
        ):
            K = t_s.W.shape[0]
            slots = self._alloc(K)
            vc = self._vec_of(cond)
            Wt = self._mat_of(t_s)
            W_lg = np.zeros((K + 1, self.d), dtype=np.float64)
            for k in range(K):
                self._emit_mul_mlp(l, vc, Wt[k], slots[k], scale=1.0)
                W_lg[k, slots[k]] = 1.0
            W_lg[K] = self._anchor(1.0) - vc
            return LinearStream(kind="logits", W=W_lg, domain=K + 1, layer_ready=l + 1, sublayer_ready="attn")
        if (
            f_s.is_none_w is not None and t_s.W.shape[0] >= 2
            and self.prog.out <= t_s.W.shape[0]
        ):
            # e.g. `flip_flop`: `tok` has width 8, `out = 3` (0, 1, or 'none=2)!
            K = self.prog.out - 1
            slots = self._alloc(K)
            vc = self._vec_of(cond)
            Wt = self._mat_of(t_s)
            W_lg = np.zeros((self.prog.out, self.d), dtype=np.float64)
            for k in range(K):
                self._emit_mul_mlp(l, vc, Wt[k], slots[k], scale=1.0)
                W_lg[k, slots[k]] = 1.0
            W_lg[K] = self._anchor(1.0) - vc
            return LinearStream(kind="logits", W=W_lg, domain=self.prog.out, layer_ready=l + 1, sublayer_ready="attn")

        # If both branches have matching vector width > 1, blend per coordinate; else blend scalar
        if t_s.W.shape[0] > 1 and t_s.W.shape[0] == f_s.W.shape[0]:
            K = t_s.W.shape[0]
            slots = self._alloc(K)
            vc = self._vec_of(cond)
            Wt, Wf = self._mat_of(t_s), self._mat_of(f_s)
            W_out = np.zeros((K, self.d), dtype=np.float64)
            for k in range(K):
                self._emit_mul_mlp(l, vc, Wt[k] - Wf[k], slots[k], scale=1.0)
                W_out[k] = _pad_vec(Wf[k], self.d)
                W_out[k, slots[k]] += 1.0
            return LinearStream(kind=t_s.kind, W=W_out, domain=K, layer_ready=l + 1, sublayer_ready="attn")
        # Scalar branch: f + cond * (t - f)
        slot = self._alloc(1)[0]
        vc = self._vec_of(cond)
        vt, vf = self._vec_of(t_s), self._vec_of(f_s)
        self._emit_mul_mlp(l, vc, vt - vf, slot, scale=1.0)
        w = _pad_vec(vf, self.d)
        w[slot] += 1.0
        # Propagate is_none_w if one branch is `'none`
        in_w = None
        if t_s.is_none_w is not None or f_s.is_none_w is not None:
            tn = np.zeros(self.d, dtype=np.float64) if t_s.is_none_w is None else _pad_vec(t_s.is_none_w[0], self.d)
            fn = np.zeros(self.d, dtype=np.float64) if f_s.is_none_w is None else _pad_vec(f_s.is_none_w[0], self.d)
            if np.allclose(tn, self._anchor(1.0)) and np.allclose(fn, 0.0):
                in_w = vc[None, :].copy()
            elif np.allclose(fn, self._anchor(1.0)) and np.allclose(tn, 0.0):
                in_w = (self._anchor(1.0) - vc)[None, :].copy()
        return LinearStream(kind=t_s.kind, W=w[None, :], domain=t_s.domain or f_s.domain, is_none_w=in_w, layer_ready=l + 1, sublayer_ready="attn")

    def _compile_cmp(self, op: str, raw_args: list[Any], env: dict[str, Any]) -> LinearStream:
        args = [self._compile_expr(a, env) for a in raw_args]
        # Zero-unit exact discrete equality `(= enum_stream const)`!
        if op in ("=", "<>") and len(args) == 2:
            for s, other in ((args[0], args[1]), (args[1], args[0])):
                c = self._is_const_scalar(other)
                if c is not None and s.W.shape[0] >= 2 and float(c).is_integer():
                    ci = int(c)
                    if 0 <= ci < s.W.shape[0]:
                        if s.superposed:
                            s = self._materialize_lag(s)
                            l_c = self._ready_mlp_layer([s])
                            slot_c = self._alloc(1)[0]
                            w = _pad_vec(s.W[ci], self.d)
                            self._emit_step_mlp_cal(l_c, w - self._anchor(0.60), slot_c, scale=1.0, delta=0.15)
                            W_c = np.zeros((1, self.d), dtype=np.float64)
                            if op == "<>":
                                W_c[0] = self._anchor(1.0)
                                W_c[0, slot_c] = -1.0
                            else:
                                W_c[0, slot_c] = 1.0
                            return LinearStream(kind="bool", W=W_c, domain=2, layer_ready=l_c + 1, sublayer_ready="attn")
                        w = _pad_vec(s.W[ci], self.d)
                        if op == "<>":
                            w = self._anchor(1.0) - w
                        return LinearStream(
                            kind="bool", W=w[None, :], domain=2,
                            layer_ready=s.layer_ready, sublayer_ready=s.sublayer_ready, lag=s.lag,
                        )
            # Zero-unit exact discrete inequality `(< enum_stream const)` / `(<= ...)`!
        if op in ("<", "<=", ">", ">=") and len(args) == 2:
            a, b = args
            cb = self._is_const_scalar(b)
            if cb is not None and a.W.shape[0] >= 2 and not a.superposed:
                w = np.zeros(self.d, dtype=np.float64)
                Am = self._mat_of(a)
                for c in range(a.W.shape[0]):
                    hit = (c < cb) if op == "<" else ((c <= cb) if op == "<=" else ((c > cb) if op == ">" else (c >= cb)))
                    if hit:
                        w += Am[c]
                return LinearStream(
                    kind="bool", W=w[None, :], domain=2,
                    layer_ready=a.layer_ready, sublayer_ready=a.sublayer_ready, lag=a.lag,
                )

        args = [self._materialize_lag(a) for a in args]

        # Chained 3-arg band `(< lo x hi)` in 1 MLP sublayer!
        if op in ("<", "<=", ">", ">=") and len(args) == 3:
            a, x, b = args
            l = self._ready_mlp_layer([a, x, b])
            slot = self._alloc(1)[0]
            va, vx, vb = self._vec_of(a), self._vec_of(x), self._vec_of(b)
            disc = any(s.kind in ("enum", "pos", "bool") for s in (a, x, b))
            pad = 0.5 if disc else 0.0
            delta = 0.2 if disc else 0.08
            if op == "<":
                self._emit_step_mlp_cal(l, vx - va - self._anchor(pad), slot, scale=1.0, delta=delta)
                self._emit_step_mlp_cal(l, vx - vb + self._anchor(pad), slot, scale=-1.0, delta=delta)
            elif op == "<=":
                self._emit_step_mlp_cal(l, vx - va + self._anchor(pad), slot, scale=1.0, delta=delta)
                self._emit_step_mlp_cal(l, vx - vb - self._anchor(pad), slot, scale=-1.0, delta=delta)
            elif op == ">":
                self._emit_step_mlp_cal(l, va - vx - self._anchor(pad), slot, scale=1.0, delta=delta)
                self._emit_step_mlp_cal(l, vb - vx + self._anchor(pad), slot, scale=-1.0, delta=delta)
            else:  # ">="
                self._emit_step_mlp_cal(l, va - vx + self._anchor(pad), slot, scale=1.0, delta=delta)
                self._emit_step_mlp_cal(l, vb - vx - self._anchor(pad), slot, scale=-1.0, delta=delta)
            W = np.zeros((1, self.d), dtype=np.float64)
            W[0, slot] = 1.0
            return LinearStream(kind="bool", W=W, domain=2, layer_ready=l + 1, sublayer_ready="attn")

        # 2-arg general scalar comparison
        a, b = args[0], args[1]
        is_disc = a.kind in ("enum", "pos", "bool") or b.kind in ("enum", "pos", "bool")
        eps = 0.25 if is_disc else 0.05
        # On `btga`, when inputs are already ready before the attention sublayer, lower a 2-arg
        # discrete/bounded threshold into ONE constant-v OV unit (0 MLP units, half a layer shallower!)
        if op in ("<", "<=", ">", ">=") and is_disc and self.prog.arch == "btga":
            l_a, s_a = self._join_ready([a, b])
            if s_a == "attn":
                slot = self._alloc(1)[0]
                va, vb = self._vec_of(a), self._vec_of(b)
                if op == "<":
                    z_v = vb - va - self._anchor(0.5)
                elif op == "<=":
                    z_v = vb - va + self._anchor(0.5)
                elif op == ">":
                    z_v = va - vb - self._anchor(0.5)
                else:
                    z_v = va - vb + self._anchor(0.5)
                self._emit_const_v_ov_step(l_a, z_v, slot, sharp=20.0)
                W = np.zeros((1, self.d), dtype=np.float64)
                W[0, slot] = 1.0
                return LinearStream(kind="bool", W=W, domain=2, layer_ready=l_a, sublayer_ready="mlp")

        l = self._ready_mlp_layer([a, b])
        slot = self._alloc(1)[0]
        va, vb = self._vec_of(a), self._vec_of(b)
        if op == "<":
            self._emit_step_mlp_cal(l, vb - va - self._anchor(0.5 * eps), slot, scale=1.0, delta=eps)
        elif op == "<=":
            self._emit_step_mlp_cal(l, vb - va + self._anchor(0.5 * eps), slot, scale=1.0, delta=eps)
        elif op == ">":
            self._emit_step_mlp_cal(l, va - vb - self._anchor(0.5 * eps), slot, scale=1.0, delta=eps)
        elif op == ">=":
            self._emit_step_mlp_cal(l, va - vb + self._anchor(0.5 * eps), slot, scale=1.0, delta=eps)
        elif op == "=":
            # Band |a - b| < 0.5 -> step(a - b + 0.5) - step(a - b - 0.5)
            self._emit_step_mlp_cal(l, va - vb + self._anchor(0.5), slot, scale=1.0, delta=0.2)
            self._emit_step_mlp_cal(l, va - vb - self._anchor(0.5), slot, scale=-1.0, delta=0.2)
        elif op == "<>":
            self._emit_step_mlp_cal(l, va - vb + self._anchor(0.5), slot, scale=-1.0, delta=0.2)
            self._emit_step_mlp_cal(l, va - vb - self._anchor(0.5), slot, scale=1.0, delta=0.2)
            W = np.zeros((1, self.d), dtype=np.float64)
            W[0] = self._anchor(1.0)
            W[0, slot] += 1.0
            return LinearStream(kind="bool", W=W, domain=2, layer_ready=l + 1, sublayer_ready="attn")
        W = np.zeros((1, self.d), dtype=np.float64)
        W[0, slot] = 1.0
        return LinearStream(kind="bool", W=W, domain=2, layer_ready=l + 1, sublayer_ready="attn")

    def _compile_mod(self, a_expr: Any, p: int, env: dict[str, Any]) -> LinearStream:
        # Fourier clock quadrature for `(% (+ a b) p)` (as in `modadd`!)
        if isinstance(a_expr, list) and len(a_expr) == 3 and a_expr[0] == "+":
            sa = self._compile_expr(a_expr[1], env)
            sb = self._compile_expr(a_expr[2], env)
            if sa.W.shape[0] == p and sb.W.shape[0] == p:
                l = self._ready_mlp_layer([sa, sb])
                Wa, Wb = self._mat_of(sa), self._mat_of(sb)
                angles = 2.0 * math.pi * np.arange(p) / p
                # Use 2 harmonics (k=1, 2) for sharp margin on cyclic group Z_p
                ks = [1, 2] if p >= 5 else [1]
                W_logits = np.zeros((p, self.d), dtype=np.float64)
                for k in ks:
                    ca, sa_v = np.cos(k * angles) @ Wa, np.sin(k * angles) @ Wa
                    cb, sb_v = np.cos(k * angles) @ Wb, np.sin(k * angles) @ Wb
                    sc_slot, ss_slot = self._alloc(2)
                    # cos(k(a+b)) = ca*cb - sa*sb; sin(k(a+b)) = sa*cb + ca*sb
                    self._emit_mul_mlp(l, ca, cb, sc_slot, scale=1.0)
                    self._emit_mul_mlp(l, sa_v, sb_v, sc_slot, scale=-1.0)
                    self._emit_mul_mlp(l, sa_v, cb, ss_slot, scale=1.0)
                    self._emit_mul_mlp(l, ca, sb_v, ss_slot, scale=1.0)
                    W_logits = _pad_vec(W_logits, self.d)
                    W_logits[:, sc_slot] += np.cos(k * angles)
                    W_logits[:, ss_slot] += np.sin(k * angles)
                return LinearStream(kind="logits", W=W_logits, domain=p, layer_ready=l + 1, sublayer_ready="attn")
        raise CompileError(f"mod % {p} currently lowers discrete Fourier sum (% (+ a b) p)")

    # --- bGDN lowerings ---
    def _emit_const_v_ov_step(self, l: int, z_vec: np.ndarray, out_slot: int, *, sharp: float = 20.0) -> None:
        """Emit 1 constant-v OV sigmoid unit inside a uniform bTGA head at layer `l` (0 MLPs, 0 Q/K!)."""
        while len(self.layers) <= l:
            self.layers.append(_LayerBuilder(mixer="btga"))
        hd = _HeadSpec(mixer="btga")
        w_wr = np.zeros(self.d, dtype=np.float64)
        w_wr[out_slot] = 1.0
        self._emit_ov_tagged(hd, sharp * _pad_vec(z_vec, self.d), self._anchor(1.0), w_wr, rho_pow=1)
        self.layers[l].heads.append(hd)

    def _try_compile_bgdn_conv_linear(self, expr: list[Any], env: dict[str, Any]) -> LinearStream | None:
        """Fold linear combinations of causal lags `0..K-1` of one scalar stream (e.g. `(- x (shift 1 x))`)
        directly into a single K-tap `bGDN` `v_conv` filter (0 MLPs, 1 head)!"""
        taps: dict[int, float] = {}
        base_key: str | None = None
        base_expr: Any = None

        def _extract(e: Any, mult: float) -> bool:
            nonlocal base_key, base_expr
            if isinstance(e, list) and e:
                eh = e[0]
                if eh == "+" and len(e) >= 2:
                    return all(_extract(a, mult) for a in e[1:])
                if eh == "-" and len(e) == 2:
                    return _extract(e[1], -mult)
                if eh == "-" and len(e) >= 3:
                    return _extract(e[1], mult) and all(_extract(a, -mult) for a in e[2:])
                if eh == "*" and len(e) == 3:
                    c1, c2 = _as_num(e[1]), _as_num(e[2])
                    if c1 is not None:
                        return _extract(e[2], mult * float(c1))
                    if c2 is not None:
                        return _extract(e[1], mult * float(c2))
                    return False
                if eh == "shift" and len(e) == 3:
                    k_v = _as_num(e[1])
                    if k_v is None or not float(k_v).is_integer():
                        return False
                    ki = int(k_v)
                    if not (0 <= ki < self.conv_size):
                        return False
                    inner = e[2]
                    ik = shrdlu.format_expr(inner, width=10_000)
                    if base_key is None:
                        base_key, base_expr = ik, inner
                    elif ik != base_key:
                        return False
                    taps[ki] = taps.get(ki, 0.0) + mult
                    return True
                return False
            if isinstance(e, str) and e in env and isinstance(env[e], LinearStream):
                ik = shrdlu.format_expr(e, width=10_000)
                if base_key is None:
                    base_key, base_expr = ik, e
                elif ik != base_key:
                    return False
                taps[0] = taps.get(0, 0.0) + mult
                return True
            return False

        if not _extract(expr, 1.0):
            return None
        # Only fold when at least one lag >= 1 and at least 2 distinct non-zero taps exist!
        nz_taps = {k: v for k, v in taps.items() if abs(v) > 1e-12}
        if len(nz_taps) < 2 or not any(k >= 1 for k in nz_taps):
            return None
        src = self._compile_expr(base_expr, env)
        if not isinstance(src, LinearStream) or src.W.shape[0] != 1 or src.lag != 0:
            return None

        l = self._ready_attn_layer([src], "bgdn")
        hd = _HeadSpec(mixer="bgdn", A_log=3.0, dt_bias=5.0)  # α ≈ 0 (stateless K-tap conv filter)
        hd.a_read = np.zeros(self.d, dtype=np.float64)
        hd.b_read = np.zeros(self.d, dtype=np.float64)        # β = 1.0
        c0 = np.zeros(self.conv_size, dtype=np.float64)
        c0[-1] = 1.0
        cv = np.zeros(self.conv_size, dtype=np.float64)
        for k_tap, coef in nz_taps.items():
            cv[self.conv_size - 1 - k_tap] = coef
        hd.k_reads.append(self._anchor(1.0)); hd.k_convs.append(c0.copy())
        hd.q_reads.append(self._anchor(1.0)); hd.q_convs.append(c0.copy())
        hd.B_entries.append((0, 0, 1.0))

        # Differential pair + reference channel preserves exact signed filter output through RMSNorm_D!
        slot = self._alloc(1)[0]
        v_src = self._vec_of(src)
        ref_amp = 100.0
        w_p = np.zeros(self.d, dtype=np.float64); w_p[slot] = ref_amp
        w_n = np.zeros(self.d, dtype=np.float64); w_n[slot] = -ref_amp
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), v_src, w_p, rho_pow=100)
        hd.v_convs.append(cv.copy())
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), -v_src, w_n, rho_pow=100)
        hd.v_convs.append(cv.copy())
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), self._anchor(ref_amp), np.zeros(self.d, dtype=np.float64), rho_pow=100)
        hd.v_convs.append(c0.copy())
        self.layers[l].heads.append(hd)
        W_out = np.zeros((1, self.d), dtype=np.float64)
        W_out[0, slot] = 1.0
        return LinearStream(kind="real", W=W_out, layer_ready=l, sublayer_ready="mlp")

    def _compile_shift(self, k: int, src: LinearStream) -> LinearStream:
        if k <= 0:
            return src
        if k >= self.conv_size:
            raise CompileError(f"shift {k} exceeds conv_size={self.conv_size}")
        if self.prog.arch == "btga":
            # On bTGA (with pos), lower shift via exact gather `(= (- pos k) (key pos))`
            ker = CompiledKernel(kind="select", score_expr=["where", ["=", ["-", "pos", k], ["key", "pos"]], 1])
            return self._compile_fetch(ker, src, self._const_stream(0.0), self.env)
        # On bGDN/hybrid, keep causal shift lazy (`lag += k`) so bGDN heads fold it directly into
        # `q_conv`/`k_conv`/`v_conv` with 0 extra heads; non-conv consumers call `_materialize_lag`.
        if src.lag + k < self.conv_size:
            return LinearStream(
                kind=src.kind, W=src.W.copy(), domain=src.domain,
                scalar_w=None if src.scalar_w is None else src.scalar_w.copy(),
                is_none_w=None if src.is_none_w is None else src.is_none_w.copy(),
                layer_ready=src.layer_ready, sublayer_ready=src.sublayer_ready,
                lag=src.lag + k, active_indices=src.active_indices, superposed=src.superposed,
            )
        base = self._materialize_lag(src)
        return LinearStream(
            kind=base.kind, W=base.W.copy(), domain=base.domain,
            scalar_w=None if base.scalar_w is None else base.scalar_w.copy(),
            is_none_w=None if base.is_none_w is None else base.is_none_w.copy(),
            layer_ready=base.layer_ready, sublayer_ready=base.sublayer_ready,
            lag=k, active_indices=base.active_indices, superposed=base.superposed,
        )

    def _emit_bgdn_shift(self, k: int, src: LinearStream) -> LinearStream:
        """Materialize a lag-`k` causal shift into a stateless bGDN conv head on demand."""
        l = self._ready_attn_layer([src], "bgdn")
        hd = _HeadSpec(mixer="bgdn", A_log=3.0, dt_bias=5.0)  # α ≈ 0 (stateless shift)
        hd.a_read = np.zeros(self.d, dtype=np.float64)
        hd.b_read = np.zeros(self.d, dtype=np.float64)        # β = 2*sigmoid(0) = 1.0
        c0 = np.zeros(self.conv_size, dtype=np.float64)
        c0[-1] = 1.0
        ck = np.zeros(self.conv_size, dtype=np.float64)
        ck[self.conv_size - 1 - k] = 1.0
        hd.k_reads.append(self._anchor(1.0))
        hd.k_convs.append(c0.copy())
        hd.q_reads.append(self._anchor(1.0))
        hd.q_convs.append(c0.copy())
        hd.B_entries.append((0, 0, 1.0))

        # Discrete stream: exact lag-k shift on every active channel!
        if src.W.shape[0] >= 2:
            K = src.W.shape[0]
            slots = self._alloc(K)
            W_src = self._mat_of(src)
            W_out = np.zeros((K, self.d), dtype=np.float64)
            sw_out = np.zeros((1, self.d), dtype=np.float64) if src.scalar_w is not None else None
            for c in range(K):
                w_write = np.zeros(self.d, dtype=np.float64)
                w_write[slots[c]] = 1.0
                self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), 4.0 * W_src[c], w_write, rho_pow=100)
                hd.v_convs.append(ck.copy())
                W_out[c, slots[c]] = 1.0
                if sw_out is not None:
                    sw_out[0, slots[c]] = float(c)
            self.layers[l].heads.append(hd)
            return LinearStream(
                kind=src.kind, W=W_out, domain=K, scalar_w=sw_out,
                layer_ready=l, sublayer_ready="mlp",
                active_indices=src.active_indices,
            )

        # Signed scalar shift via differential pair + large reference channel for RMSNorm_D linearity
        slot = self._alloc(1)[0]
        v_src = self._vec_of(src)
        ref_amp = 100.0
        w_p = np.zeros(self.d, dtype=np.float64); w_p[slot] = ref_amp
        w_n = np.zeros(self.d, dtype=np.float64); w_n[slot] = -ref_amp
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), v_src, w_p, rho_pow=100)
        hd.v_convs.append(ck.copy())
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), -v_src, w_n, rho_pow=100)
        hd.v_convs.append(ck.copy())
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), self._anchor(ref_amp), np.zeros(self.d, dtype=np.float64), rho_pow=100)
        hd.v_convs.append(ck.copy())
        self.layers[l].heads.append(hd)
        W_out = np.zeros((1, self.d), dtype=np.float64)
        W_out[0, slot] = 1.0
        return LinearStream(kind="real", W=W_out, layer_ready=l, sublayer_ready="mlp")

    def _compile_toggle(self, flip_s: LinearStream, init: bool) -> LinearStream:
        """Exact 1-layer bGDN Householder sign-flip: α=1, β=2*flip?, k=[1], v=[-1].
        P_{-1}=0 -> 1 flip => P=-2*c (o=-sqrt(D)), 2 flips => P=0 (o=0)!"""
        flip_s = self._materialize_lag(flip_s)
        l = self._ready_attn_layer([flip_s], "bgdn")
        hd = _HeadSpec(mixer="bgdn", A_log=0.0, dt_bias=-15.0)  # α = 1.0 exactly
        hd.a_read = np.zeros(self.d, dtype=np.float64)
        # β = 2 * sigmoid(20 * (flip? - 0.5)) -> 2.0 on flip?=1, 0.0 on flip?=0
        hd.b_read = 20.0 * (self._vec_of(flip_s) - self._anchor(0.5))
        c0 = np.zeros(self.conv_size, dtype=np.float64)
        c0[-1] = 1.0
        hd.k_reads.append(self._anchor(1.0))
        hd.k_convs.append(c0.copy())
        hd.q_reads.append(self._anchor(1.0))
        hd.q_convs.append(c0.copy())
        hd.B_entries.append((0, 0, 1.0))

        slot = self._alloc(1)[0]
        w_write = np.zeros(self.d, dtype=np.float64)
        w_write[slot] = -1.0  # o_0 is 0 (even) or -sqrt(D) (odd) -> writing -o_0/sqrt(D) gives 0 or +1!
        # v_pre = -1.28 -> SiLU(-1.28) = -0.278 < 0
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), self._anchor(-1.28), w_write, rho_pow=100)
        hd.v_convs.append(c0.copy())
        self.layers[l].heads.append(hd)

        W = np.zeros((1, self.d), dtype=np.float64)
        W[0, slot] = 1.0
        if init:
            W[0] = self._anchor(1.0) - W[0]
        return LinearStream(kind="bool", W=W, domain=2, layer_ready=l, sublayer_ready="mlp")

    def _compile_accum(self, dec_expr: Any, val_expr: Any, env: dict[str, Any], *, soft: bool) -> LinearStream:
        # Detect hard latch pattern: `(accum (if w 0 1) (if w val 0))`!
        if (
            isinstance(dec_expr, list) and len(dec_expr) == 4 and dec_expr[0] == "if"
            and _as_num(dec_expr[2]) == 0.0 and _as_num(dec_expr[3]) == 1.0
            and isinstance(val_expr, list) and len(val_expr) == 4 and val_expr[0] == "if"
            and dec_expr[1] == val_expr[1] and _as_num(val_expr[3]) == 0.0
        ):
            w_s = self._compile_expr(dec_expr[1], env)
            v_s = self._compile_expr(val_expr[2], env)
            return self._compile_hard_latch(w_s, v_s)

        # Detect reset-count pattern: `(accum (if r 0 1) (if r 0 1))`
        if (
            isinstance(dec_expr, list) and len(dec_expr) == 4 and dec_expr[0] == "if"
            and _as_num(dec_expr[2]) == 0.0 and _as_num(dec_expr[3]) == 1.0
            and val_expr == dec_expr
        ):
            r_s = self._compile_expr(dec_expr[1], env)
            return self._compile_reset_count(r_s)

        # General constant-decay / prefix-sum / step-index accumulation
        dec_c = _as_num(dec_expr)
        val_s = self._compile_expr(val_expr, env)
        if self.prog.arch == "btga":
            raise CompileError("accum/accum~ requires a bGDN mixer (use hybrid or bgdn, or ema~ on btga)")
        return self._compile_bgdn_accum(dec_c if dec_c is not None else 1.0, val_s)

    def _compile_hard_latch(self, write_s: LinearStream, val_s: LinearStream) -> LinearStream:
        """Exact 1-layer bGDN latch: α=0, β=1 on write?; α=1, β=0 otherwise."""
        # Narrow discrete `val_s` algebraically to the exact subset of values where `write_s == 1`!
        subset = self._linear_subset_support(write_s, val_s)
        write_s = self._materialize_lag(write_s)
        v_lag = val_s.lag
        if v_lag >= self.conv_size:
            val_s = self._materialize_lag(val_s)
            v_lag = 0
        l = self._ready_attn_layer([write_s, val_s], "bgdn")
        vw = self._vec_of(write_s)
        hd = _HeadSpec(mixer="bgdn", A_log=2.0, dt_bias=-10.0)
        # When write?=1: a_read·r + dt_bias = +10 -> softplus(10)=10 -> alpha = exp(-e^2 * 10) ≈ 0!
        # When write?=0: a_read·r + dt_bias = -10 -> softplus(-10)≈4e-5 -> alpha ≈ 1.0!
        hd.a_read = 20.0 * vw
        # When write?=1: b_read·r = 0 -> beta = 2*sigmoid(0) = 1.0!
        # When write?=0: b_read·r = -16 -> beta = 2*sigmoid(-16) ≈ 0.0!
        hd.b_read = 16.0 * (vw - self._anchor(1.0))
        c0 = np.zeros(self.conv_size, dtype=np.float64); c0[-1] = 1.0
        cv = np.zeros(self.conv_size, dtype=np.float64); cv[self.conv_size - 1 - v_lag] = 1.0
        hd.k_reads.append(self._anchor(1.0)); hd.k_convs.append(c0.copy())
        hd.q_reads.append(self._anchor(1.0)); hd.q_convs.append(c0.copy())
        hd.B_entries.append((0, 0, 1.0))

        # Write val_s (discrete one-hot or scalar, restricted to active subset `S` when narrower!)
        if val_s.W.shape[0] >= 2:
            W_v = self._mat_of(val_s)
            orig_idx = val_s.active_indices if val_s.active_indices is not None else tuple(range(val_s.W.shape[0]))
            use_idx = subset if subset is not None else list(range(val_s.W.shape[0]))
            act_idx = tuple(orig_idx[i] for i in use_idx) if subset is not None else val_s.active_indices
            K = len(use_idx)
            slots = self._alloc(K)
            W_out = np.zeros((K, self.d), dtype=np.float64)
            sw_out = np.zeros((1, self.d), dtype=np.float64) if val_s.scalar_w is not None else None
            for out_i, src_c in enumerate(use_idx):
                w_wr = np.zeros(self.d, dtype=np.float64)
                w_wr[slots[out_i]] = 1.0
                self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), 4.0 * W_v[src_c], w_wr, rho_pow=100)
                hd.v_convs.append(cv.copy())
                W_out[out_i, slots[out_i]] = 1.0
                if sw_out is not None:
                    sw_out[0, slots[out_i]] = float(orig_idx[src_c])
            self.layers[l].heads.append(hd)
            return LinearStream(
                kind=val_s.kind, W=W_out, domain=K, scalar_w=sw_out,
                layer_ready=l, sublayer_ready="mlp", active_indices=act_idx,
            )

        # Boolean latch: exploit bGDN's per-head RMSNorm_D directly (1 channel instead of 3!)
        if val_s.kind == "bool":
            slot = self._alloc(1)[0]
            vv = self._vec_of(val_s)
            w_wr = np.zeros(self.d, dtype=np.float64)
            w_wr[slot] = 1.0
            self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), 4.0 * vv, w_wr, rho_pow=100)
            hd.v_convs.append(cv.copy())
            self.layers[l].heads.append(hd)
            W_out = np.zeros((1, self.d), dtype=np.float64)
            W_out[0, slot] = 1.0
            return LinearStream(kind="bool", W=W_out, domain=2, layer_ready=l, sublayer_ready="mlp")

        # Signed scalar latch via differential pair + reference channel so RMSNorm_D preserves magnitude
        slot = self._alloc(1)[0]
        vv = self._vec_of(val_s)
        ref_amp = 20.0
        w_p = np.zeros(self.d, dtype=np.float64); w_p[slot] = ref_amp
        w_n = np.zeros(self.d, dtype=np.float64); w_n[slot] = -ref_amp
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), vv, w_p, rho_pow=100)
        hd.v_convs.append(cv.copy())
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), -vv, w_n, rho_pow=100)
        hd.v_convs.append(cv.copy())
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), self._anchor(ref_amp), np.zeros(self.d, dtype=np.float64), rho_pow=100)
        hd.v_convs.append(cv.copy())
        self.layers[l].heads.append(hd)
        W_out = np.zeros((1, self.d), dtype=np.float64)
        W_out[0, slot] = 1.0
        return LinearStream(kind=val_s.kind, W=W_out, layer_ready=l, sublayer_ready="mlp")

    def _compile_reset_count(self, reset_s: LinearStream) -> LinearStream:
        """Exact 1-layer bGDN resetting counter with ZERO t=0 edge cases:
        - α = 0 on reset?, α = 1 otherwise; constant β = β_nr ≈ 0.242.
        - ch 0: v_0 = 4*(1-reset) with conv [0,0,0,1] -> S_0(k) = (1 - (1-β)^k) * c.
        - ch 1: v_1 = 4*(1-reset) with conv [0,0,-1,1] -> fires ONLY at k=1 (both t=0 non-reset
          AND right after any reset!), then decays as S_1(k) = β*(1-β)^(k-1) * c!
        So o_0 = 0 at k=0 and o_1 / o_0 = β*(1-β)^(k-1) / (1 - (1-β)^k) is identical whether
        counting from t=0 or from a mid-sequence reset!"""
        reset_s = self._materialize_lag(reset_s)
        l = self._ready_attn_layer([reset_s], "bgdn")
        vr = self._vec_of(reset_s)
        hd = _HeadSpec(mixer="bgdn", A_log=2.0, dt_bias=-10.0)
        hd.a_read = 20.0 * vr                                 # α = 0 on reset, α = 1 otherwise
        hd.b_read = self._anchor(-2.0)                        # constant β ≈ 0.242
        c0 = np.zeros(self.conv_size, dtype=np.float64); c0[-1] = 1.0
        c_imp = np.zeros(self.conv_size, dtype=np.float64); c_imp[-1] = 1.0; c_imp[-2] = -1.0
        hd.k_reads.append(self._anchor(1.0)); hd.k_convs.append(c0.copy())
        hd.q_reads.append(self._anchor(1.0)); hd.q_convs.append(c0.copy())
        hd.B_entries.append((0, 0, 1.0))

        s0_slot, s1_slot = self._alloc(2)
        vr = self._vec_of(reset_s)
        w0 = np.zeros(self.d, dtype=np.float64); w0[s0_slot] = 1.0
        w1 = np.zeros(self.d, dtype=np.float64); w1[s1_slot] = 1.0
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), 20.0 * (self._anchor(1.0) - vr), w0, rho_pow=100)
        hd.v_convs.append(c0.copy())
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), 20.0 * (self._anchor(1.0) - vr), w1, rho_pow=100)
        hd.v_convs.append(c_imp.copy())
        self.layers[l].heads.append(hd)

        # Exact layer-0 beta at natural O(1) embedding RMS (r_sq_0 calibrated in _finalize -> exact beta_nr!)
        beta_nr = 2.0 / (1.0 + math.exp(2.0))
        # For k = 1..n: ratio r(k) = o_1(k)/o_0(k) = β(1-β)^(k-1) / (1 - (1-β)^k) is strictly decreasing!
        ratios = [
            (beta_nr * ((1.0 - beta_nr) ** (k - 1))) / (1.0 - (1.0 - beta_nr) ** k)
            for k in range(1, self.prog.n + 1)
        ]

        def _materialize_rc_scalar() -> LinearStream:
            cnt_slot = self._alloc(1)[0]
            v0_m = np.zeros(self.d, dtype=np.float64); v0_m[s0_slot] = 1.0
            v1_m = np.zeros(self.d, dtype=np.float64); v1_m[s1_slot] = 1.0
            self._emit_step_mlp_cal(l, v0_m - self._anchor(0.3), cnt_slot, scale=1.0, delta=0.1)
            for idx in range(len(ratios) - 1):
                mid = 0.5 * (ratios[idx] + ratios[idx + 1])
                gap = max(0.005, 0.25 * (ratios[idx] - ratios[idx + 1]))
                self._emit_step_mlp_cal(l, mid * v0_m - v1_m - self._anchor(0.005), cnt_slot, scale=1.0, delta=min(gap, 0.005))
            W_s = np.zeros((1, self.d), dtype=np.float64)
            W_s[0, cnt_slot] = 1.0
            return LinearStream(kind="enum", W=W_s, domain=self.prog.n + 1, layer_ready=l + 1, sublayer_ready="attn")

        # Exact 0-MLP concave piecewise-linear readout on `(s0, s1)`:
        # L_0 = 0.2, L_k = -k*v1 + ((r_1 + 1) + sum_{m=1..k-1} mid_m)*v0  (L_{k+1} - L_k = mid_k*v0 - v1)!
        v0 = np.zeros(self.d, dtype=np.float64); v0[s0_slot] = 1.0
        v1 = np.zeros(self.d, dtype=np.float64); v1[s1_slot] = 1.0
        K_rc = self.prog.n + 1
        W_lg = np.zeros((K_rc, self.d), dtype=np.float64)
        W_lg[0] = 4.0 * self._anchor(0.2)
        pref = ratios[0] + 1.0
        for k_i in range(1, K_rc):
            if k_i >= 2:
                pref += 0.5 * (ratios[k_i - 2] + ratios[k_i - 1])
            W_lg[k_i] = 4.0 * (-float(k_i) * v1 + pref * v0)
        return LinearStream(
            kind="logits", W=W_lg, domain=K_rc,
            layer_ready=l, sublayer_ready="mlp",
            lazy_scalar_fn=_materialize_rc_scalar,
        )

    def _compile_bgdn_accum(self, decay: float, val_s: LinearStream) -> LinearStream:
        """1-layer bGDN accumulator (used for NoPE `step-index` and `prefix-sum`)."""
        val_s = self._materialize_lag(val_s)
        c_val = self._is_const_scalar(val_s)
        l = self._ready_attn_layer([val_s], "bgdn")
        hd = _HeadSpec(mixer="bgdn", A_log=0.0, dt_bias=-15.0)
        hd.a_read = np.zeros(self.d, dtype=np.float64)
        beta_nr = 2.0 / (1.0 + math.exp(2.0))  # ~0.2384
        hd.b_read = self._anchor(-2.0)         # constant β ≈ 0.2384
        c0 = np.zeros(self.conv_size, dtype=np.float64); c0[-1] = 1.0
        hd.k_reads.append(self._anchor(1.0)); hd.k_convs.append(c0.copy())
        hd.q_reads.append(self._anchor(1.0)); hd.q_convs.append(c0.copy())
        hd.B_entries.append((0, 0, 1.0))

        # Special clean case: `(accum 1 1)` = `step-index + 1` (synthesizes exact one-hot `pos` under NoPE!)
        if abs(decay - 1.0) < 1e-6 and c_val is not None and abs(c_val - 1.0) < 1e-6:
            # ch 0: v = 4 (accumulates 1 - (1-β)^{t+1}); ch 1: v = δ(t==0) via conv [0,0,-1,1] (decays as β*(1-β)^t!)
            # Comparing o_1 directly against r_t * o_0 cancels RMSNorm_D & rho and has huge separation across t=0..n-1!
            c_imp = np.zeros(self.conv_size, dtype=np.float64)
            c_imp[-1] = 1.0
            c_imp[-2] = -1.0
            s0_slot, s1_slot = self._alloc(2)
            w0 = np.zeros(self.d, dtype=np.float64); w0[s0_slot] = 1.0
            w1 = np.zeros(self.d, dtype=np.float64); w1[s1_slot] = 1.0
            self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), self._anchor(4.0), w0, rho_pow=100)
            hd.v_convs.append(c0.copy())
            self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), self._anchor(4.0), w1, rho_pow=100)
            hd.v_convs.append(c_imp.copy())
            self.layers[l].heads.append(hd)

            # Exact theoretical ratio o_1(t) / o_0(t) = (β * (1-β)^t) / (1 - (1-β)^{t+1}), strictly decreasing in t!
            # Telescoping ETF/simplex encoding: E[t] = E[0] + Σ_{k=0}^{n-2} 1[t > k] * (E[k+1] - E[k])!
            # Uses ONLY `n - 1` boundary steps (HALF the MLPs!) AND packs into `m_pos` ETF slots
            # while remaining 100% soft-attention tie-safe!
            n = self.prog.n
            ratios = []
            for t in range(n):
                s0 = 1.0 - (1.0 - beta_nr) ** (t + 1)
                s1 = beta_nr * ((1.0 - beta_nr) ** t)
                ratios.append(s1 / s0)

            use_etf_p = n >= 6
            if use_etf_p:
                m_pos = max(4, min(n - 1, math.ceil(0.67 * n)))
                E_pos = _etf_frame(n, m_pos)  # [n, m_pos]
            else:
                m_pos = max(1, n - 1)
                E_pos = _simplex_frame(n) if n >= 2 else np.ones((1, 1), dtype=np.float64)

            pos_slots = self._alloc(m_pos)
            v0 = np.zeros(self.d, dtype=np.float64); v0[s0_slot] = 1.0
            v1 = np.zeros(self.d, dtype=np.float64); v1[s1_slot] = 1.0
            for t in range(n - 1):
                mid = 0.5 * (ratios[t] + ratios[t + 1])
                gap = max(0.005, 0.25 * (ratios[t] - ratios[t + 1]))
                diff_v = E_pos[t + 1] - E_pos[t]  # [m_pos]
                # Emit ONE step pair writing vector `diff_v` directly into `pos_slots`!
                G = max(STEP_GAIN, 12.0 / max(1e-4, gap))
                g1 = G * (mid * v0 - v1 + (0.5 * gap) * self._anchor(1.0))
                g2 = G * (mid * v0 - v1 - (0.5 * gap) * self._anchor(1.0))
                u_a = self._anchor(1.0)
                d_pos = np.zeros(self.d, dtype=np.float64)
                d_pos[pos_slots] = diff_v / (G * gap)
                self._emit_mlp_tagged(l, g1, u_a, d_pos, rho_pow=2)
                self._emit_mlp_tagged(l, g2, u_a, -d_pos, rho_pow=2)

            # Readout: shifted by `E_pos[0]` via bias slot 0, so `r[pos_slots] + E_pos[0] == E_pos[t]`!
            W_pos = np.zeros((n, self.d), dtype=np.float64)
            if use_etf_p:
                for t in range(n):
                    W_pos[t, pos_slots] = E_pos[t]
                    W_pos[t, 0] = float(np.dot(E_pos[t], E_pos[0])) / self._bias_amp
                sw_pos = None
            else:
                for t in range(n):
                    W_pos[t, pos_slots] = ((n - 1.0) / n) * E_pos[t]
                    W_pos[t, 0] = (((n - 1.0) / n) * float(np.dot(E_pos[t], E_pos[0])) + (1.0 / n)) / self._bias_amp
                sw_pos = np.sum(W_pos * np.arange(1, n + 1, dtype=np.float64)[:, None], axis=0, keepdims=True)
            return LinearStream(
                kind="pos", W=W_pos, domain=n, scalar_w=sw_pos,
                layer_ready=l + 1, sublayer_ready="attn", is_step_index_accum=True, superposed=use_etf_p,
            )

        # General signed scalar accumulator / EMA (e.g. `dyck` balance or `accum~` decay < 1)
        if decay < 0.9999:
            neg_log_a = -math.log(max(1e-4, decay))
            hd.dt_bias = math.log(math.expm1(neg_log_a))
        hd.b_read = self._anchor(-4.6)  # β ≈ 0.02 so (1-β)^t ≈ 1 for small t
        slot = self._alloc(1)[0]
        vv = self._vec_of(val_s)
        ref_amp = 20.0
        w_p = np.zeros(self.d, dtype=np.float64); w_p[slot] = ref_amp
        w_n = np.zeros(self.d, dtype=np.float64); w_n[slot] = -ref_amp
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), vv, w_p, rho_pow=100)
        hd.v_convs.append(c0.copy())
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), -vv, w_n, rho_pow=100)
        hd.v_convs.append(c0.copy())
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), self._anchor(ref_amp), np.zeros(self.d, dtype=np.float64), rho_pow=100)
        hd.v_convs.append(c0.copy())
        self.layers[l].heads.append(hd)
        W_out = np.zeros((1, self.d), dtype=np.float64)
        W_out[0, slot] = 1.0
        return LinearStream(kind="real", W=W_out, layer_ready=l, sublayer_ready="mlp")

    def _compile_kv_get(
        self, st: CompiledStore, q_expr: Any, default: LinearStream | None, env: dict[str, Any]
    ) -> LinearStream:
        """Exact 1-layer bGDN associative KV memory with delta-rule overwrite (`β = 1`) and lazy conv alignment!"""
        k_s = self._compile_expr(st.key_expr, st.env_snapshot)
        v_s = self._compile_expr(st.val_expr, st.env_snapshot)
        q_s = self._compile_expr(q_expr, env)

        if k_s.W.shape[0] < 2 or q_s.W.shape[0] < 2:
            raise CompileError("kv-store/kv-get requires discrete key and query streams")

        # Check algebraically if `k_s`'s `'none` mask is already zeroed in `k_s.W` (`Σ_c k_s.W[c] + is_none == 1`):
        # if so, `k_t = 0` automatically on `'none` tokens and the bGDN update skips writes without needing `b_read`!
        needs_b_guard = False
        if k_s.is_none_w is not None:
            Wk_chk = self._mat_of(k_s)
            in_chk = _pad_vec(k_s.is_none_w[0], self.d)
            if not np.allclose(Wk_chk.sum(axis=0) + in_chk, self._anchor(1.0), atol=1e-4):
                needs_b_guard = True
                k_s = self._materialize_lag(k_s)

        k_lag, v_lag, q_lag = k_s.lag, v_s.lag, q_s.lag
        deps = [k_s, v_s, q_s]
        l = self._ready_attn_layer(deps, "bgdn")

        # Decay parameter α: α = exp(-exp(A_log)*softplus(dt_bias))
        if st.decay >= 0.9999:
            A_log, dt_bias = 0.0, -15.0
        else:
            A_log = 0.0
            neg_log_a = -math.log(max(1e-4, st.decay))
            dt_bias = math.log(math.expm1(neg_log_a))

        hd = _HeadSpec(mixer="bgdn", A_log=A_log, dt_bias=dt_bias)
        hd.a_read = np.zeros(self.d, dtype=np.float64)
        if needs_b_guard and k_s.is_none_w is not None:
            hd.b_read = -16.0 * _pad_vec(k_s.is_none_w[0], self.d)
        else:
            hd.b_read = np.zeros(self.d, dtype=np.float64)

        ck = np.zeros(self.conv_size, dtype=np.float64); ck[self.conv_size - 1 - k_lag] = 1.0
        cq = np.zeros(self.conv_size, dtype=np.float64); cq[self.conv_size - 1 - q_lag] = 1.0
        cv = np.zeros(self.conv_size, dtype=np.float64); cv[self.conv_size - 1 - v_lag] = 1.0

        Wk = self._mat_of(k_s)
        Wq = self._mat_of(q_s)
        k_indices = k_s.active_indices if k_s.active_indices is not None else tuple(range(k_s.W.shape[0]))
        q_indices = q_s.active_indices if q_s.active_indices is not None else tuple(range(q_s.W.shape[0]))
        q_map = {cls_id: row_i for row_i, cls_id in enumerate(q_indices)}
        pair_idx = [(ki, q_map[cls_id]) for ki, cls_id in enumerate(k_indices) if cls_id in q_map]
        for out_c, (ki, qi) in enumerate(pair_idx):
            hd.k_reads.append(4.0 * Wk[ki])
            hd.k_convs.append(ck.copy())
            hd.q_reads.append(4.0 * Wq[qi])
            hd.q_convs.append(cq.copy())
            hd.B_entries.append((out_c, out_c, 1.0))

        # Values: simplex-packed `V_out - 1` OV channels & slots (matching real trained `kv_overwrite`!),
        # using exact `SiLU^{-1}(S_c + 1.5)` so post-SiLU vertices live on a shifted regular simplex and
        # invert `RMSNorm_D` cleanly to exact 0/1 indicators (or cosine-margin logits with `'none`).
        Wv = self._mat_of(v_s)
        V_out = Wv.shape[0]
        has_none_out = default is not None and default.is_none_w is not None and self.prog.out == V_out + 1
        if V_out >= 3:
            S_v = _simplex_frame(V_out)  # [V_out, V_out - 1]
            Y_v = S_v + 1.5              # strictly positive in [0.5, 2.5]
            Z_v = np.vectorize(_silu_inv)(Y_v)
            Y_hat = Y_v / np.maximum(np.linalg.norm(Y_v, axis=1, keepdims=True), 1e-12)
            m_v = V_out - 1
            slots = self._alloc(m_v)
            Wv_pad = _pad_vec(Wv, self.d)
            for j in range(m_v):
                v_read = np.zeros(self.d, dtype=np.float64)
                for c in range(V_out):
                    v_read += Z_v[c, j] * Wv_pad[c]
                w_wr = np.zeros(self.d, dtype=np.float64)
                w_wr[slots[j]] = 1.0
                self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), v_read, w_wr, rho_pow=100)
                hd.v_convs.append(cv.copy())
            self.layers[l].heads.append(hd)
            if has_none_out:
                W_full = np.zeros((V_out + 1, self.d), dtype=np.float64)
                for c in range(V_out):
                    W_full[c, slots] = Y_hat[c]
                W_full[V_out] = self._anchor(0.5)
                return LinearStream(kind="logits", W=W_full, domain=V_out + 1, layer_ready=l, sublayer_ready="mlp")
            # Invert `[Y_hat, 1]` -> exact 0/1 one-hot indicators over the `V_out - 1` simplex slots + bias!
            M_sys = np.concatenate([Y_hat, np.ones((V_out, 1), dtype=np.float64)], axis=1)
            A_inv = np.linalg.inv(M_sys).T  # [V_out, V_out]: row c dots [Y_hat[c'], 1] -> δ_{c, c'}
            W_out = np.zeros((V_out, self.d), dtype=np.float64)
            W_out[:, slots] = A_inv[:, :m_v]
            W_out[:, 0] = A_inv[:, m_v] / self._bias_amp
            return LinearStream(kind="enum", W=W_out, domain=V_out, layer_ready=l, sublayer_ready="mlp")

        slots = self._alloc(V_out)
        W_out = np.zeros((V_out, self.d), dtype=np.float64)
        for c in range(V_out):
            w_wr = np.zeros(self.d, dtype=np.float64)
            w_wr[slots[c]] = 1.0
            self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), 4.0 * Wv[c], w_wr, rho_pow=100)
            hd.v_convs.append(cv.copy())
            W_out[c, slots[c]] = 1.0
        self.layers[l].heads.append(hd)

        if has_none_out:
            W_full = np.zeros((V_out + 1, self.d), dtype=np.float64)
            W_full[:V_out] = W_out
            W_full[V_out] = self._anchor(0.5)
            return LinearStream(kind="logits", W=W_full, domain=V_out + 1, layer_ready=l, sublayer_ready="mlp")

        return LinearStream(kind="enum", W=W_out, domain=V_out, layer_ready=l, sublayer_ready="mlp")

    def _compile_scan_group(self, op: str, elem: LinearStream) -> LinearStream:
        if op == "z2-add":
            # Identical to toggle on elem == 1
            flip_w = self._mat_of(elem)[1] if elem.W.shape[0] == 2 else self._vec_of(elem)
            return self._compile_toggle(
                LinearStream(
                    kind="bool", W=flip_w[None, :], domain=2,
                    layer_ready=elem.layer_ready, sublayer_ready=elem.sublayer_ready,
                ),
                False,
            )
        raise CompileError(f"scan-group {op!r} is not yet lowered automatically in compile.py")

    # --- bTGA attention lowerings ---
    def _compile_fetch(
        self, ker: CompiledKernel, val: LinearStream, default: LinearStream | None, env: dict[str, Any]
    ) -> LinearStream:
        val = self._materialize_lag(val)
        if default is not None:
            default = self._materialize_lag(default)
        hd = _HeadSpec(mixer="btga")
        score_deps: list[LinearStream] = []

        # Lower kernel Q/K/B_h FIRST so we know the layer readiness of every stream read inside `score_expr`!
        has_where = False
        if ker.kind == "uniform":
            pass  # 0 Q/K channels!
        elif ker.kind == "ema~":
            if self.prog.nope:
                raise CompileError("ema~ in bTGA requires pos (use accum~ in bgdn/hybrid)")
            pos_s = env["pos"]
            score_deps.append(pos_s)
            Wp = self._mat_of(pos_s)
            n = self.prog.n
            for t in range(n):
                rv = 24.0 * (Wp[t] - self._anchor(0.65)) if pos_s.superposed else 4.0 * Wp[t]
                hd.q_reads.append(rv)
                hd.k_reads.append(rv.copy())
                hd.gammas.append(1.0)
            for i in range(n):
                for j in range(i + 1):
                    hd.B_entries.append((i, j, -ker.lam * (i - j)))
        else:
            has_where = self._lower_score_into_head(hd, ker.score_expr, env, anti=ker.anti, soft=ker.soft, temp=ker.temp, deps_out=score_deps)

        deps = [val, *score_deps] + ([default] if default is not None else [])
        l = self._ready_attn_layer(deps, "btga")

        # Lower OV bundle with always-on ETF superposition (factored into `m_out` OV channels instead of `K`!)
        # Note: anti-pointers (`-select`) require exact zero-sum simplex, and already-superposed ETF streams
        # transport their existing `m_in` coordinates directly (avoiding coherence squaring!).
        sign = -1.0 if ker.anti else 1.0
        K = val.W.shape[0]
        W_val = self._mat_of(val)
        use_etf_out = (
            K >= 4
            and (not ker.anti)
            and (not self._usage["uses_mod"])
            and (not has_where or default is None)
            and val.kind in ("enum", "pos")
        )
        if use_etf_out and val.superposed:
            # Already lives in an ETF subspace! Transport its active basis slots directly (0 coherence squaring!)
            nz_cols = [j for j in range(1, self.d) if np.abs(W_val[:, j]).max() > 1e-10]
            m_out = len(nz_cols)
            out_slots = self._alloc(m_out)
            W_out = np.zeros((K, self.d), dtype=np.float64)
            for idx_j, src_j in enumerate(nz_cols):
                v_j = np.zeros(self.d, dtype=np.float64)
                v_j[src_j] = 1.0
                w_wr = np.zeros(self.d, dtype=np.float64)
                w_wr[out_slots[idx_j]] = sign
                self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), v_j, w_wr, rho_pow=1)
                W_out[:, out_slots[idx_j]] = W_val[:, src_j]
            # Preserve any bias offset (e.g. telescoping `E_pos[0]` from `step-index`!)
            W_out[:, 0] = W_val[:, 0]
        elif use_etf_out:
            m_out = max(3, min(K - 1, math.ceil(0.67 * K)))
            out_slots = self._alloc(m_out)
            E_out = _etf_frame(K, m_out)  # [K, m_out]
            W_out = np.zeros((K, self.d), dtype=np.float64)
            W_out[:, out_slots] = E_out
            W_val_pad = _pad_vec(W_val, self.d)
            for j in range(m_out):
                v_j = np.zeros(self.d, dtype=np.float64)
                for c in range(K):
                    v_j += E_out[c, j] * W_val_pad[c]
                w_wr = np.zeros(self.d, dtype=np.float64)
                w_wr[out_slots[j]] = sign
                self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), v_j, w_wr, rho_pow=1)
        else:
            slots = self._alloc(K)
            W_out = np.zeros((K, self.d), dtype=np.float64)
            for c in range(K):
                w_wr = np.zeros(self.d, dtype=np.float64)
                w_wr[slots[c]] = sign
                self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), W_val[c], w_wr, rho_pow=1)
                W_out[c, slots[c]] = 1.0

        # If `where` + `default`, add an indicator channel `has_match` via the same head!
        # Wait: if `where` masks invalid keys with a large negative penalty (-40) and we don't have
        # an empty-match detector, softmax over all -40 puts uniform weight. When `default` is given,
        # add 1 extra OV channel reading `pred(key)` so `o_match ≈ 1` iff a matching key exists!
        if has_where and default is not None:
            match_slot = self._alloc(1)[0]
            pred_w = self._extract_where_key_pred(ker.score_expr, env)
            if pred_w is not None:
                w_m = np.zeros(self.d, dtype=np.float64); w_m[match_slot] = 1.0
                self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), pred_w, w_m, rho_pow=1)
                self.layers[l].heads.append(hd)
                W_out = _pad_vec(W_out, self.d)
                fetched = LinearStream(kind=val.kind, W=W_out, domain=val.domain, layer_ready=l, sublayer_ready="mlp")
                m_s = LinearStream(kind="bool", W=np.eye(self.d)[match_slot : match_slot + 1], domain=2, layer_ready=l, sublayer_ready="mlp")
                return self._compile_if(m_s, fetched, default)

        self.layers[l].heads.append(hd)
        if ker.kind == "uniform" or ker.soft or ker.anti:
            out_s_list = out_slots if use_etf_out else slots
            self._soft_margin_slots.update(out_s_list)
        sw = None
        if not use_etf_out and val.scalar_w is not None and K == val.W.shape[0]:
            # Reconstruct scalar view if val was enum/pos
            sw = np.zeros((1, self.d), dtype=np.float64)
            for c in range(K):
                sw[0, slots[c]] = float(c)
        return LinearStream(
            kind=val.kind if not ker.anti else ("logits" if K >= 2 else val.kind),
            W=W_out, domain=val.domain, scalar_w=sw,
            layer_ready=l, sublayer_ready="mlp", superposed=use_etf_out,
        )

    def _extract_where_key_pred(self, sc_expr: Any, env: dict[str, Any]) -> np.ndarray | None:
        if isinstance(sc_expr, list) and len(sc_expr) == 3 and sc_expr[0] == "where":
            pred = sc_expr[1]
            if isinstance(pred, list) and len(pred) == 2 and pred[0] == "key":
                s = self._compile_expr(pred[1], env)
                return self._vec_of(s)
        return None

    def _lower_score_into_head(
        self, hd: _HeadSpec, sc_expr: Any, env: dict[str, Any], *, anti: bool, soft: bool, temp: float,
        deps_out: list[LinearStream] | None = None, score_sgn: float = 1.0,
    ) -> bool:
        """Lower a shrdlu attention score expression into Q/K/B_h on `hd`. Returns True if `where` was used."""
        # For `-select` (anti-pointer), keep moderate gain so `softmax(-gain*s)` preserves margin between top-2;
        # for normal `(select (- (key x)))` (argmin), keep sharp `ATTN_SHARP`!
        gain = (1.0 / max(1e-4, temp)) if soft else (6.0 if anti else ATTN_SHARP)
        sgn = (-1.0 if anti else 1.0) * score_sgn

        # Unwrap unary negation `-` (flips score sign WITHOUT turning sharp `select` into soft anti-pointer!)
        if isinstance(sc_expr, list) and len(sc_expr) == 2 and sc_expr[0] == "-":
            return self._lower_score_into_head(
                hd, sc_expr[1], env, anti=anti, soft=soft, temp=temp, deps_out=deps_out, score_sgn=-score_sgn,
            )

        # Unwrap `(where pred score)`
        if isinstance(sc_expr, list) and len(sc_expr) == 3 and sc_expr[0] == "where":
            self._add_score_factor(hd, sc_expr[1], env, scale=5.0 * ATTN_SHARP, deps_out=deps_out)
            self._add_score_factor(
                hd, sc_expr[2], env, scale=sgn * (2.5 * gain if not soft else gain), deps_out=deps_out,
            )
            return True

        # Unwrap `(lex f1 f2 ...)` with geometrically decaying gains
        if isinstance(sc_expr, list) and len(sc_expr) >= 2 and sc_expr[0] == "lex":
            cur_g = sgn * gain
            for f in sc_expr[1:]:
                self._add_score_factor(hd, f, env, scale=cur_g, deps_out=deps_out)
                cur_g *= 0.2
            return False

        self._add_score_factor(hd, sc_expr, env, scale=sgn * gain, deps_out=deps_out)
        return False

    def _try_pos_perm(self, expr: Any, env: dict[str, Any]) -> list[int] | None:
        """If `expr` is a pure integer function of `pos` (like `(- (- n 1) pos)`), return `[f(0)..f(n-1)]`."""
        if self.prog.nope or "pos" not in env:
            return None
        n = self.prog.n
        def ev(e: Any, p: int) -> float | None:
            if e == "pos":
                return float(p)
            if e == "n":
                return float(n)
            c = _as_num(e)
            if c is not None:
                return c
            if isinstance(e, list) and e and e[0] in ("+", "-", "*", "%", "modulo"):
                vals = [ev(a, p) for a in e[1:]]
                if any(v is None for v in vals):
                    return None
                if e[0] == "+":
                    return sum(vals)
                if e[0] == "-":
                    return -vals[0] if len(vals) == 1 else vals[0] - sum(vals[1:])
                if e[0] == "*":
                    r = 1.0
                    for v in vals:
                        r *= v
                    return r
                return vals[0] % vals[1]
            return None
        out = []
        for p in range(n):
            v = ev(expr, p)
            if v is None or not float(v).is_integer():
                return None
            out.append(int(v))
        return out

    def _add_score_factor(
        self, hd: _HeadSpec, expr: Any, env: dict[str, Any], *, scale: float,
        deps_out: list[LinearStream] | None = None,
    ) -> None:
        if isinstance(expr, list) and len(expr) >= 2 and expr[0] == "and":
            for sub in expr[1:]:
                self._add_score_factor(hd, sub, env, scale=scale, deps_out=deps_out)
            return

        if isinstance(expr, list) and len(expr) == 2 and expr[0] == "key":
            s = self._materialize_lag(self._compile_expr(expr[1], env))
            if deps_out is not None:
                deps_out.append(s)
            v = self._vec_of(s)
            # Unsaturated differential 2-key + large reference anchor channel:
            # k = [SiLU(0.4*v + 3), SiLU(-0.4*v + 3), SiLU(10)] keeps (k0 - k1)/RMS(k) strictly
            # monotone and steep across v ∈ [-10, +10] without RMSNorm saturation!
            qi = len(hd.q_reads)
            ki = len(hd.k_reads)
            hd.q_reads.append(self._anchor(8.0))
            hd.gammas.append(abs(scale))
            hd.k_reads.append(0.4 * v + self._anchor(3.0))
            hd.k_reads.append(-0.4 * v + self._anchor(3.0))
            hd.k_reads.append(self._anchor(10.0))
            s_sign = 1.0 if scale >= 0 else -1.0
            hd.B_entries.append((qi, ki, s_sign))
            hd.B_entries.append((qi, ki + 1, -s_sign))
            return

        if isinstance(expr, list) and len(expr) == 3 and expr[0] in ("=", "<>"):
            a_e, b_e = expr[1], expr[2]
            # Expect one side to be `(key ...)` and the other side query!
            if isinstance(b_e, list) and len(b_e) == 2 and b_e[0] == "key":
                q_e, k_e = a_e, b_e[1]
            elif isinstance(a_e, list) and len(a_e) == 2 and a_e[0] == "key":
                q_e, k_e = b_e, a_e[1]
            else:
                raise CompileError(f"attention equality {expr!r} needs a (key ...) operand")
            # Zero-unit discrete position permutation `(= (f pos) (key pos))` via B_h!
            if k_e == "pos":
                perm = self._try_pos_perm(q_e, env)
                if perm is not None:
                    if deps_out is not None:
                        deps_out.append(env["pos"])
                    Wp = self._mat_of(env["pos"])
                    n = self.prog.n
                    q0, k0 = len(hd.q_reads), len(hd.k_reads)
                    s_sign = (-1.0 if expr[0] == "<>" else 1.0) * (1.0 if scale >= 0 else -1.0)
                    sup_p = env["pos"].superposed
                    for t in range(n):
                        rv = 24.0 * (Wp[t] - self._anchor(0.65)) if sup_p else 4.0 * Wp[t]
                        hd.q_reads.append(rv)
                        hd.gammas.append(abs(scale))
                        hd.k_reads.append(rv.copy())
                    for i, j in enumerate(perm):
                        if 0 <= j < n:
                            hd.B_entries.append((q0 + i, k0 + j, s_sign))
                    return
            q_s = self._materialize_lag(self._compile_expr(q_e, env))
            k_s = self._materialize_lag(self._compile_expr(k_e, env))
            if deps_out is not None:
                deps_out.extend([q_s, k_s])
            if q_s.W.shape[0] >= 2 and k_s.W.shape[0] >= 2:
                C = min(q_s.W.shape[0], k_s.W.shape[0])
                Wq, Wk = self._mat_of(q_s), self._mat_of(k_s)
                q0, k0 = len(hd.q_reads), len(hd.k_reads)
                s_sign = (-1.0 if expr[0] == "<>" else 1.0) * (1.0 if scale >= 0 else -1.0)
                for c in range(C):
                    qv = 24.0 * (Wq[c] - self._anchor(0.65)) if q_s.superposed else 4.0 * Wq[c]
                    kv = 24.0 * (Wk[c] - self._anchor(0.65)) if k_s.superposed else 4.0 * Wk[c]
                    hd.q_reads.append(qv)
                    hd.gammas.append(abs(scale))
                    hd.k_reads.append(kv)
                    hd.B_entries.append((q0 + c, k0 + c, s_sign))
                return
            # Scalar constant equality `(= const (key pos))`
            ca = _as_num(q_e)
            if ca is not None and k_s.W.shape[0] >= 2 and 0 <= int(ca) < k_s.W.shape[0]:
                qi, ki = len(hd.q_reads), len(hd.k_reads)
                Wk = self._mat_of(k_s)
                hd.q_reads.append(self._anchor(8.0))
                hd.gammas.append(abs(scale))
                hd.k_reads.append(4.0 * Wk[int(ca)])
                hd.k_reads.append(self._anchor(0.5))
                s_sign = (-1.0 if expr[0] == "<>" else 1.0) * (1.0 if scale >= 0 else -1.0)
                hd.B_entries.append((qi, ki, s_sign))
                return
            raise CompileError(f"cannot lower attention equality {expr!r}")

        # Binary positional comparison `(< (key pos) pos)`, `(<= (key pos) pos)`, `(> pos (key pos))`, etc.!
        if isinstance(expr, list) and len(expr) == 3 and expr[0] in ("<", "<=", ">", ">="):
            a_e, b_e = expr[1], expr[2]
            if not self.prog.nope and ((a_e == ["key", "pos"] and b_e == "pos") or (a_e == "pos" and b_e == ["key", "pos"])):
                if deps_out is not None:
                    deps_out.append(env["pos"])
                op = expr[0]
                key_left = (a_e == ["key", "pos"])
                Wp = self._mat_of(env["pos"])
                n = self.prog.n
                q0, k0 = len(hd.q_reads), len(hd.k_reads)
                sup_p = env["pos"].superposed
                for t in range(n):
                    rv = 24.0 * (Wp[t] - self._anchor(0.65)) if sup_p else 4.0 * Wp[t]
                    hd.q_reads.append(rv)
                    hd.gammas.append(abs(scale))
                    hd.k_reads.append(rv.copy())
                s_sign = 1.0 if scale >= 0 else -1.0
                for i in range(n):
                    for j in range(n):
                        lhs, rhs = (j, i) if key_left else (i, j)
                        ok = (lhs < rhs) if op == "<" else (lhs <= rhs) if op == "<=" else (lhs > rhs) if op == ">" else (lhs >= rhs)
                        if ok:
                            hd.B_entries.append((q0 + i, k0 + j, s_sign))
                return

        # Chained positional window `(<= (- pos w) (key pos) pos)` or `(<= c (key pos) pos)`!
        if isinstance(expr, list) and len(expr) == 4 and expr[0] in ("<", "<="):
            lo_e, mid_e, hi_e = expr[1], expr[2], expr[3]
            if mid_e == ["key", "pos"] and hi_e == "pos" and not self.prog.nope:
                if deps_out is not None:
                    deps_out.append(env["pos"])
                is_rel = isinstance(lo_e, list) and len(lo_e) == 3 and lo_e[0] == "-" and lo_e[1] == "pos" and _as_num(lo_e[2]) is not None
                lo_c = _as_num(lo_e)
                if not is_rel and lo_c is None:
                    raise CompileError(f"unsupported lower bound in positional window: {expr!r}")
                w_off = int(_as_num(lo_e[2])) if is_rel else 0
                Wp = self._mat_of(env["pos"])
                n = self.prog.n
                q0, k0 = len(hd.q_reads), len(hd.k_reads)
                sup_p = env["pos"].superposed
                for t in range(n):
                    rv = 24.0 * (Wp[t] - self._anchor(0.65)) if sup_p else 4.0 * Wp[t]
                    hd.q_reads.append(rv)
                    hd.gammas.append(abs(scale))
                    hd.k_reads.append(rv.copy())
                s_sign = 1.0 if scale >= 0 else -1.0
                for i in range(n):
                    lo_i = (i - w_off) if is_rel else int(lo_c)
                    for j in range(n):
                        ok = (lo_i <= j <= i) if expr[0] == "<=" else (lo_i < j < i)
                        if ok:
                            hd.B_entries.append((q0 + i, k0 + j, s_sign))
                return

        if isinstance(expr, list) and len(expr) in (3, 4) and expr[0] == "steer":
            q_s = self._materialize_lag(self._compile_expr(expr[1], env))
            k_e = expr[2]
            k_s = self._materialize_lag(
                self._compile_expr(k_e[1], env)
                if (isinstance(k_e, list) and len(k_e) == 2 and k_e[0] == "key")
                else self._compile_expr(k_e, env)
            )
            w_s = float(_as_num(expr[3])) if len(expr) == 4 and _as_num(expr[3]) is not None else 1.0
            eff_sc = scale * w_s
            if deps_out is not None:
                deps_out.extend([q_s, k_s])
            qi, ki = len(hd.q_reads), len(hd.k_reads)
            hd.q_reads.append(4.0 * self._vec_of(q_s))
            hd.gammas.append(abs(eff_sc))
            hd.k_reads.append(4.0 * self._vec_of(k_s))
            hd.k_reads.append(self._anchor(0.5))
            hd.B_entries.append((qi, ki, 1.0 if eff_sc >= 0 else -1.0))
            return

        if isinstance(expr, list) and len(expr) == 3 and expr[0] == "when":
            q_s = self._materialize_lag(self._compile_expr(expr[1], env))
            k_e = expr[2]
            if not (isinstance(k_e, list) and len(k_e) == 2 and k_e[0] == "key"):
                raise CompileError("when expects (when q? (key k?))")
            k_s = self._materialize_lag(self._compile_expr(k_e[1], env))
            if deps_out is not None:
                deps_out.extend([q_s, k_s])
            qi, ki = len(hd.q_reads), len(hd.k_reads)
            hd.q_reads.append(4.0 * self._vec_of(q_s))
            hd.gammas.append(abs(scale))
            hd.k_reads.append(4.0 * self._vec_of(k_s))
            hd.k_reads.append(self._anchor(0.5))
            hd.B_entries.append((qi, ki, 1.0 if scale >= 0 else -1.0))
            return

        raise CompileError(f"unsupported attention score factor: {expr!r}")

    def _compile_gated_pool(
        self, ker: CompiledKernel, by: LinearStream, fn: Any, env: dict[str, Any]
    ) -> LinearStream:
        """Compile TGA-native `(gated-pool kernel by (lambda (c) body))` into `|V|` gated OV units!"""
        if by.W.shape[0] < 2:
            raise CompileError("gated-pool requires a discrete `by` stream")
        param, body = fn[1][0], fn[2]
        C = by.W.shape[0]
        hd = _HeadSpec(mixer="btga")
        score_deps: list[LinearStream] = []
        if ker.kind != "uniform":
            self._lower_score_into_head(hd, ker.score_expr, env, anti=ker.anti, soft=ker.soft, temp=ker.temp, deps_out=score_deps)
        body_streams: list[LinearStream] = []
        for c in range(C):
            sub = dict(env)
            sub[param] = self._const_stream(float(c), kind="enum")
            body_streams.append(self._compile_expr(body, sub))
        l = self._ready_attn_layer([by, *score_deps, *body_streams], "btga")
        W_by = self._mat_of(by)
        out_slot = self._alloc(1)[0]
        w_wr = np.zeros(self.d, dtype=np.float64)
        w_wr[out_slot] = -1.0 if ker.anti else 1.0
        for c, vc in enumerate(body_streams):
            # Gate fires ONLY when by == c: 20 * (e_c(by) - 0.5 * anchor)
            g_c = 20.0 * (_pad_vec(W_by[c], self.d) - self._anchor(0.5))
            self._emit_ov_tagged(hd, g_c, self._vec_of(vc), _pad_vec(w_wr, self.d), rho_pow=1)
        self.layers[l].heads.append(hd)
        W_out = np.zeros((1, self.d), dtype=np.float64)
        W_out[0, out_slot] = 1.0
        return LinearStream(kind="real", W=W_out, layer_ready=l, sublayer_ready="mlp")

    def _compile_rank_soft(self, x_s: LinearStream) -> LinearStream:
        """Compile `(rank~ x)` using a single `bTGA` attention sublayer with staggered x-threshold K/OV."""
        # Staggered thresholds θ_m spanning [-2.5, +2.5]: key k_m = σ(G*(x_j - θ_m)),
        # query gate g_m = σ(G*(θ_m - x_i)) -> Σ_m g_m(x_i) * mean_j(1[x_j > θ_m]) ≈ rank(x_i) / n!
        # Wait: Σ_m 1[x_i < θ_m < x_j] * Δθ approximates (x_j > x_i) cleanly in 1 uniform attention sublayer!
        # Better yet: exact indicator `1[x_i < θ_m] * mean_j(1[x_j > θ_m])` over uniform attention!
        # Wait: for uniform attention `mean_j(1[x_j > θ_m])` = fraction of keys > θ_m; if we gate on
        # `x_i ∈ [θ_m - Δ/2, θ_m + Δ/2]` (disjoint bins!), then the OV output is literally
        # `mean_j(1[x_j > θ_m]) ≈ rank(x_i) / n` — EXACTLY like `hist-of`!!
        M_bins = 28
        thetas = np.linspace(-2.5, 2.5, M_bins)
        step = float(thetas[1] - thetas[0])
        l_k = self._ready_mlp_layer([x_s])
        # Compute M_bins threshold indicators 1[x > θ_m] in L0 MLP, then 1 uniform bTGA head computes
        # telescoping `Σ_m 1[x_i < θ_m] * mean_j(1[x_j in bin m]) * n` = continuous rank~ in 0 Q/K channels!
        vx = self._vec_of(x_s)
        gt_slots = self._alloc(M_bins)
        vx = _pad_vec(vx, self.d)
        for m, th in enumerate(thetas):
            self._emit_step_mlp_cal(l_k, vx - self._anchor(float(th)), gt_slots[m], scale=1.0, delta=0.04)
        l_a = self._ready_attn_layer([LinearStream("real", np.zeros((1, self.d)), layer_ready=l_k + 1)], "btga")
        hd = _HeadSpec(mixer="btga")  # 0 Q/K uniform!
        rk_slot = self._alloc(1)[0]
        w_wr = np.zeros(self.d, dtype=np.float64); w_wr[rk_slot] = float(self.prog.n)
        for m in range(M_bins):
            v_m = np.zeros(self.d, dtype=np.float64)
            v_m[gt_slots[m]] = 1.0
            if m + 1 < M_bins:
                v_m[gt_slots[m + 1]] = -1.0
            g_m = 40.0 * (self._anchor(float(thetas[m])) - _pad_vec(vx, self.d))
            self._emit_ov_tagged(hd, g_m, v_m, w_wr, rho_pow=1)
        self.layers[l_a].heads.append(hd)
        W_out = np.zeros((1, self.d), dtype=np.float64)
        W_out[0, rk_slot] = 1.0
        return LinearStream(kind="real", W=W_out, layer_ready=l_a, sublayer_ready="mlp")

    def _merge_compatible_heads(self) -> None:
        """Pack multiple circuits into one head whenever they share the exact same attention/recurrence kernel
        (e.g. uniform 0-QK bTGA heads, constant-v OV local heads, or stateless bGDN conv shift heads)."""
        for lb in self.layers:
            if len(lb.heads) <= 1:
                continue
            is_bgdn = lb.mixer == "bgdn"
            merged: list[_HeadSpec] = []
            # Pre-padded caches + hash buckets keyed by `(n_q, n_k, n_b, sorted_b_entries)`
            buckets: dict[tuple[Any, ...], list[tuple[_HeadSpec, list[np.ndarray], list[np.ndarray], np.ndarray | None, np.ndarray | None]]] = {}
            zero_d = np.zeros(self.d, dtype=np.float64)
            for hd in lb.heads:
                if is_bgdn:
                    h_rp = getattr(hd, "ov_rho_pow", [1] * len(hd.ov_units))
                    if any(r == 100 for r in h_rp):
                        merged.append(hd)
                        continue
                q_pad = [_pad_vec(a, self.d) for a in hd.q_reads]
                k_pad = [_pad_vec(a, self.d) for a in hd.k_reads]
                ar_h = (zero_d if hd.a_read is None else _pad_vec(hd.a_read, self.d)) if is_bgdn else None
                br_h = (zero_d if hd.b_read is None else _pad_vec(hd.b_read, self.d)) if is_bgdn else None
                b_key = tuple(sorted((qi, ki, round(bv, 6)) for qi, ki, bv in hd.B_entries))
                sig = (len(q_pad), len(k_pad), len(b_key), b_key)
                cands = buckets.get(sig)
                placed = False
                if cands is not None:
                    for tgt, t_qpad, t_kpad, ar_t, br_t in cands:
                        if is_bgdn:
                            if abs(tgt.A_log - hd.A_log) > 1e-6 or abs(tgt.dt_bias - hd.dt_bias) > 1e-6:
                                continue
                            if not (np.allclose(ar_t, ar_h, atol=1e-6) and np.allclose(br_t, br_h, atol=1e-6)):
                                continue
                        else:
                            if len(tgt.gammas) != len(hd.gammas) or not np.allclose(tgt.gammas, hd.gammas, atol=1e-6):
                                continue
                        if not (
                            all(np.allclose(a, b, atol=1e-6) for a, b in zip(t_qpad, q_pad))
                            and all(np.allclose(a, b, atol=1e-6) for a, b in zip(t_kpad, k_pad))
                        ):
                            continue
                        if is_bgdn and not (
                            all(np.allclose(a, b, atol=1e-6) for a, b in zip(tgt.q_convs, hd.q_convs))
                            and all(np.allclose(a, b, atol=1e-6) for a, b in zip(tgt.k_convs, hd.k_convs))
                        ):
                            continue
                        # Exact kernel match: pack OV channels together into `tgt`!
                        tgt_rhos = getattr(tgt, "ov_rho_pow", [1] * len(tgt.ov_units))
                        hd_rhos = getattr(hd, "ov_rho_pow", [1] * len(hd.ov_units))
                        tgt.ov_units.extend(hd.ov_units)
                        tgt.ov_rho_pow = list(tgt_rhos) + list(hd_rhos)
                        if is_bgdn:
                            tgt.v_convs.extend(hd.v_convs)
                        placed = True
                        break
                if not placed:
                    merged.append(hd)
                    entry = (hd, q_pad, k_pad, ar_h, br_h)
                    if cands is None:
                        buckets[sig] = [entry]
                    else:
                        cands.append(entry)
            lb.heads = merged

    def _fuse_head_qk(self) -> None:
        """Exact within-head Q/K channel fusion: deduplicate identical `k_reads` and `q_reads`
        (matching conv taps on bGDN, and absorbing `gamma` ratios into `B_entries` on bTGA)."""
        for lb in self.layers:
            is_bgdn = lb.mixer == "bgdn"
            for hd in lb.heads:
                if not hd.q_reads and not hd.k_reads:
                    continue
                # 1. Fuse identical K channels (pre-padded + quantized hash-bucketed)
                new_k: list[np.ndarray] = []
                new_kc: list[np.ndarray] = []
                k_buckets: dict[Any, list[int]] = {}
                k_map: dict[int, int] = {}
                for ki, kr in enumerate(hd.k_reads):
                    kr_p = _pad_vec(kr, self.d)
                    kc = hd.k_convs[ki] if is_bgdn else None
                    bk = (np.round(kr_p, 4).tobytes(), np.round(kc, 4).tobytes() if (is_bgdn and kc is not None) else None)
                    found = -1
                    b_list = k_buckets.get(bk)
                    if b_list is not None:
                        for nk_i in b_list:
                            if np.allclose(kr_p, new_k[nk_i], atol=1e-6) and (
                                (not is_bgdn) or np.allclose(kc, new_kc[nk_i], atol=1e-6)
                            ):
                                found = nk_i
                                break
                    if found >= 0:
                        k_map[ki] = found
                    else:
                        nk_idx = len(new_k)
                        k_map[ki] = nk_idx
                        new_k.append(kr_p)
                        if is_bgdn and kc is not None:
                            new_kc.append(kc)
                        if b_list is None:
                            k_buckets[bk] = [nk_idx]
                        else:
                            b_list.append(nk_idx)

                # 2. Fuse identical Q channels (on bTGA, absorb `gamma_old / gamma_new` into `B_entries`!)
                new_q: list[np.ndarray] = []
                new_qc: list[np.ndarray] = []
                new_gm: list[float] = []
                q_buckets: dict[Any, list[int]] = {}
                q_map: dict[int, tuple[int, float]] = {}
                for qi, qr in enumerate(hd.q_reads):
                    qr_p = _pad_vec(qr, self.d)
                    qc = hd.q_convs[qi] if is_bgdn else None
                    gm = hd.gammas[qi] if (not is_bgdn and qi < len(hd.gammas)) else 1.0
                    bq = (np.round(qr_p, 4).tobytes(), np.round(qc, 4).tobytes() if (is_bgdn and qc is not None) else None)
                    found = -1
                    q_sc = 1.0
                    b_list = q_buckets.get(bq)
                    if b_list is not None:
                        for nq_i in b_list:
                            if np.allclose(qr_p, new_q[nq_i], atol=1e-6):
                                if is_bgdn:
                                    if np.allclose(qc, new_qc[nq_i], atol=1e-6):
                                        found = nq_i
                                        break
                                else:
                                    ngm = new_gm[nq_i]
                                    if abs(ngm) > 1e-8:
                                        found = nq_i
                                        q_sc = gm / ngm
                                        break
                                    if abs(gm) <= 1e-8:
                                        found = nq_i
                                        break
                    if found >= 0:
                        q_map[qi] = (found, q_sc)
                    else:
                        nq_idx = len(new_q)
                        q_map[qi] = (nq_idx, 1.0)
                        new_q.append(qr_p)
                        if is_bgdn and qc is not None:
                            new_qc.append(qc)
                        elif not is_bgdn:
                            new_gm.append(gm)
                        if b_list is None:
                            q_buckets[bq] = [nq_idx]
                        else:
                            b_list.append(nq_idx)

                # 3. Remap and sum B_entries
                b_acc: dict[tuple[int, int], float] = {}
                for qi, ki, bv in hd.B_entries:
                    if qi not in q_map or ki not in k_map:
                        continue
                    nqi, qsc = q_map[qi]
                    nki = k_map[ki]
                    b_acc[(nqi, nki)] = b_acc.get((nqi, nki), 0.0) + bv * qsc
                hd.k_reads = new_k
                hd.q_reads = new_q
                if is_bgdn:
                    hd.k_convs = new_kc
                    hd.q_convs = new_qc
                else:
                    hd.gammas = new_gm
                hd.B_entries = [(qi, ki, bv) for (qi, ki), bv in b_acc.items() if abs(bv) > 1e-12]

    def _pack_residual_slots(self, reads: np.ndarray) -> tuple[np.ndarray, int]:
        """Exact post-lowering liveness analysis, dead-slot elimination, and interference-bounded
        superposed slot coalescing (register allocation in residual space).

        Applies every virtual slot's `(w_scale, 1 / w_scale)` directly to its writer and readers,
        returning `(packed_reads, packed_d)` so `_finalize` needs no separate `ws_w`/`ws_r` table.
        """
        d_v = self.d
        L = len(self.layers)
        t_ro = 2 * L + 1
        reads_v = _pad_vec(reads, d_v).copy()

        # 1. Exact def_t & use_sites for every virtual slot s in 0..d_v-1
        def_t: list[int | None] = [0 if s < self._n_embed_slots else None for s in range(d_v)]
        use_sites: list[set[int]] = [set() for _ in range(d_v)]

        def _mark_read(vec: np.ndarray | None, ts: int) -> None:
            if vec is None:
                return
            nz = np.flatnonzero(np.abs(vec) > 1e-12)
            for s in nz.tolist():
                use_sites[s].add(ts)

        def _mark_write(vec: np.ndarray | None, ts: int) -> None:
            if vec is None:
                return
            nz = np.flatnonzero(np.abs(vec) > 1e-12)
            for s in nz.tolist():
                if def_t[s] is None or ts < def_t[s]:
                    def_t[s] = ts

        for l, lb in enumerate(self.layers):
            ta, tm = 2 * l + 1, 2 * l + 2
            for hd in lb.heads:
                for qr in hd.q_reads:
                    _mark_read(qr, ta)
                for kr in hd.k_reads:
                    _mark_read(kr, ta)
                _mark_read(hd.a_read, ta)
                _mark_read(hd.b_read, ta)
                for g_v, v_v, w_v in hd.ov_units:
                    _mark_read(g_v, ta)
                    _mark_read(v_v, ta)
                    _mark_write(w_v, ta)
            for g_v, u_v, d_v_w in lb.mlps:
                _mark_read(g_v, tm)
                _mark_read(u_v, tm)
                _mark_write(d_v_w, tm)
        if reads_v.shape[0] > 0:
            for s in np.flatnonzero(np.abs(reads_v).max(axis=0) > 1e-12).tolist():
                use_sites[s].add(t_ro)

        # 2. Drop dead intermediate slots (never read anywhere)
        live: list[bool] = [True] * d_v
        for s in range(self._n_embed_slots, d_v):
            if not use_sites[s] and s not in self._null_temp_slots:
                live[s] = False

        # Base physical slots: all embedding slots (0.._n_embed_slots-1) start on their own physical slots
        phys_of: dict[int, int] = {}
        w_scale_of: dict[int, float] = {}
        phys_last_use: list[int] = []
        phys_bg_amp: list[float] = []
        phys_locked: list[bool] = []

        for s in range(self._n_embed_slots):
            p = len(phys_last_use)
            phys_of[s] = p
            w_scale_of[s] = 1.0
            phys_last_use.append(max(use_sites[s]) if use_sites[s] else 0)
            phys_bg_amp.append(0.50 if s in self.val_embed_slots else 0.45)
            phys_locked.append(s == 0 or (s in self._null_temp_slots))

        # 3. Coalesce WHOLE logical slot groups over dead physical slots under exact worst-case margin check!
        # Keeping each co-allocated group at a single uniform write scale preserves clean SVD geometry
        # and avoids intra-bank scale distortion.
        is_cls_readout = (not getattr(self, "_scalar_readout", False)) and (self.prog.out >= 2)
        ro_coalesced: list[tuple[int, float, float]] = []  # (virt_slot, amp_bg, w_b)

        def _ro_worst_pert_le(cand_list: list[tuple[int, float, float]], limit: float) -> bool:
            """Check exact worst-case class-pair logit perturbation `<= limit` without 3D `[C, C, K]` allocation."""
            if not cand_list:
                return True
            cols = [b for b, _, _ in cand_list]
            eps_v = np.array([bg / wb for _, bg, wb in cand_list], dtype=np.float64)
            R_sub = reads_v[:, cols]
            # Fast O(C * K) exact upper bound: Σ_k (max_c R[c,k] - min_c R[c,k]) * eps_v[k]
            if float(np.dot(R_sub.max(axis=0) - R_sub.min(axis=0), eps_v)) <= limit:
                return True
            # Deduplicate unique rows of R_sub and check exact pairwise max in O(U * K) memory
            U = np.unique(R_sub, axis=0)
            if U.shape[0] <= 1:
                return True
            for i in range(U.shape[0] - 1):
                if float((np.abs(U[i + 1 :] - U[i]) @ eps_v).max()) > limit:
                    return False
            return True

        # Group live intermediate slots by their allocation group (fallback: singleton)
        in_grp: set[int] = set()
        groups: list[list[int]] = []
        for g in self._slot_groups:
            gl = [s for s in g if s >= self._n_embed_slots and live[s]]
            if gl:
                groups.append(gl)
                in_grp.update(gl)
        for s in range(self._n_embed_slots, d_v):
            if live[s] and s not in in_grp:
                groups.append([s])
        groups.sort(key=lambda gl: (min(def_t[s] if def_t[s] is not None else 0 for s in gl), gl[0]))

        for gl in groups:
            if any(s in self._null_temp_slots for s in gl):
                for s in gl:
                    p = len(phys_last_use)
                    phys_of[s] = p
                    w_scale_of[s] = 1.0 if s in self._null_temp_slots else WRITE_SCALE
                    phys_last_use.append(max(use_sites[s]) if use_sites[s] else t_ro)
                    phys_bg_amp.append(w_scale_of[s])
                    phys_locked.append(s in self._null_temp_slots)
                continue

            dt_g = min(def_t[s] if def_t[s] is not None else 1 for s in gl)
            is_ro_grp = (
                is_cls_readout
                and all(use_sites[s] == {t_ro} for s in gl)
                and not any(s in self._soft_margin_slots for s in gl)
            )

            placed_grp = False
            if is_ro_grp:
                cands_p = [
                    p for p in range(1, len(phys_last_use))
                    if (not phys_locked[p]) and phys_last_use[p] <= dt_g
                ]
                cands_p.sort(key=lambda p: (phys_bg_amp[p], p))
                if len(cands_p) >= len(gl):
                    chosen_p = cands_p[: len(gl)]
                    max_bg = max(phys_bg_amp[p] for p in chosen_p)
                    max_sens = max(float(reads_v[:, s].max() - reads_v[:, s].min()) for s in gl)
                    w_g = min(5.0, max(1.5, max_bg * max_sens / 0.25))
                    trial = [(s, phys_bg_amp[p], w_g) for s, p in zip(gl, chosen_p)]
                    # Exact Cauchy-Schwarz / L1 worst-case class-pair logit perturbation!
                    if (max_bg * max_sens / w_g) <= 1.4 and _ro_worst_pert_le(ro_coalesced + trial, 2.4):
                        for s, p in zip(gl, chosen_p):
                            phys_of[s] = p
                            w_scale_of[s] = w_g
                            phys_last_use[p] = t_ro
                            phys_bg_amp[p] += w_g
                            phys_locked[p] = True
                        ro_coalesced.extend(trial)
                        placed_grp = True

            if not placed_grp:
                for s in gl:
                    lu_s = max(use_sites[s]) if use_sites[s] else t_ro
                    p = len(phys_last_use)
                    phys_of[s] = p
                    w_scale_of[s] = WRITE_SCALE
                    phys_last_use.append(lu_s)
                    phys_bg_amp.append(WRITE_SCALE)
                    phys_locked.append(False)

        d_new = len(phys_last_use)

        # 4. Remap EVERY read & write vector from virtual slots -> physical slots with exact per-slot scaling!
        def _remap_read(vec: np.ndarray | None) -> np.ndarray | None:
            if vec is None:
                return None
            out = np.zeros(d_new, dtype=np.float64)
            vp = _pad_vec(vec, d_v)
            for s in np.flatnonzero(np.abs(vp) > 1e-12).tolist():
                if s not in phys_of:
                    continue
                out[phys_of[s]] += vp[s] / w_scale_of[s]
            return out

        def _remap_write(vec: np.ndarray | None) -> np.ndarray | None:
            if vec is None:
                return None
            out = np.zeros(d_new, dtype=np.float64)
            vp = _pad_vec(vec, d_v)
            for s in np.flatnonzero(np.abs(vp) > 1e-12).tolist():
                if s not in phys_of:
                    continue
                out[phys_of[s]] += vp[s] * w_scale_of[s]
            return out

        if self.embed_vecs is not None:
            e_new = np.zeros((self.embed_vecs.shape[0], d_new), dtype=np.float64)
            for s in range(min(self.embed_vecs.shape[1], self._n_embed_slots)):
                e_new[:, phys_of[s]] = self.embed_vecs[:, s]
            self.embed_vecs = e_new
        if self.pos_vecs is not None:
            p_new = np.zeros((self.pos_vecs.shape[0], d_new), dtype=np.float64)
            for s in range(min(self.pos_vecs.shape[1], self._n_embed_slots)):
                p_new[:, phys_of[s]] = self.pos_vecs[:, s]
            self.pos_vecs = p_new
        self.val_embed_slots = {phys_of[s]: v for s, v in self.val_embed_slots.items() if s in phys_of}
        self.val_bias_slots = {phys_of[s]: v for s, v in self.val_bias_slots.items() if s in phys_of}
        self._null_temp_slots = {phys_of[s] for s in self._null_temp_slots if s in phys_of}

        for lb in self.layers:
            for hd in lb.heads:
                hd.q_reads = [_remap_read(qr) for qr in hd.q_reads]
                hd.k_reads = [_remap_read(kr) for kr in hd.k_reads]
                hd.a_read = _remap_read(hd.a_read)
                hd.b_read = _remap_read(hd.b_read)
                hd.ov_units = [(_remap_read(g_v), _remap_read(v_v), _remap_write(w_v)) for g_v, v_v, w_v in hd.ov_units]
            lb.mlps = [(_remap_read(g_v), _remap_read(u_v), _remap_write(d_v_w)) for g_v, u_v, d_v_w in lb.mlps]

        reads_new = np.zeros((reads_v.shape[0], d_new), dtype=np.float64)
        if reads_v.shape[0] > 0:
            for s, p in phys_of.items():
                if s < reads_v.shape[1]:
                    col = reads_v[:, s]
                    nz_m = np.abs(col) > 1e-12
                    if nz_m.any():
                        reads_new[nz_m, p] += col[nz_m] / w_scale_of[s]

        self.d = d_new
        return reads_new, d_new

    # --- Finalization into exact asm.Listing ---
    def _finalize(self, reads: np.ndarray) -> asm.Listing:
        # Ensure at least 1 layer exists
        if not self.layers:
            mx = "btga" if self.prog.arch == "btga" else "bgdn"
            self.layers.append(_LayerBuilder(mixer=mx))
        # For `hybrid`, last layer MUST be `btga` and earlier layers MUST be `bgdn` (minimum 2 layers)
        if self.prog.arch == "hybrid":
            if self.layers[0].mixer == "btga":
                self.layers.insert(0, _LayerBuilder(mixer="bgdn"))
            if self.layers[-1].mixer != "btga":
                self.layers.append(_LayerBuilder(mixer="btga"))
            for i in range(len(self.layers) - 1):
                if self.layers[i].mixer != "bgdn":
                    raise CompileError("hybrid requires all bGDN layers before the final bTGA layer")

        # 1. Exact head packing + within-head Q/K channel fusion + liveness-guided superposed slot packing!
        self._merge_compatible_heads()
        self._fuse_head_qk()
        reads, packed_d = self._pack_residual_slots(reads)

        # Determine head count H, head dim D, MLP dim M, and padded d = H * D >= packed_d
        H = max(1, max((len(lb.heads) for lb in self.layers), default=1))
        need_D = 1
        for lb in self.layers:
            for hd in lb.heads:
                need_D = max(need_D, len(hd.q_reads), len(hd.k_reads), len(hd.ov_units))
        # Round d = H * D >= packed_d
        D = max(need_D, math.ceil(packed_d / H))
        d = H * D
        M = max((len(lb.mlps) for lb in self.layers), default=0)

        # Per-slot scales were already applied by `_pack_residual_slots`; track per-layer residual RMS `r_sq`.
        r_sq = float(self._r_sq_embed)
        sqrt_D = math.sqrt(D)

        # Build embeddings & pos padded to d
        if self.prog.vocab is not None:
            embed = _pad_vec(self.embed_vecs, d).astype(np.float32)
            val_bias = None
        else:
            embed = np.zeros((1, d), dtype=np.float32)
            for s, v in self.val_embed_slots.items():
                embed[0, s] = np.float32(v)
            val_bias = None
            if self.prog.nope:
                val_bias = np.zeros(d, dtype=np.float32)
                for s, v in self.val_bias_slots.items():
                    val_bias[s] = np.float32(v)

        pos = np.zeros((self.prog.n, d), dtype=np.float32)
        if self.pos_vecs is not None:
            pos[:, : self.pos_vecs.shape[1]] = self.pos_vecs.astype(np.float32)

        out_layers: list[asm.Layer] = []
        for lb in self.layers:
            rho_attn = math.sqrt(max(1e-6, r_sq) / d)
            q = np.zeros((H, D, d), dtype=np.float32)
            k = np.zeros((H, D, d), dtype=np.float32)
            B_arr = np.broadcast_to(np.eye(D, dtype=np.float32), (H, D, D)).copy()
            ov = np.zeros((H, D, 3, d), dtype=np.float32)
            mlp = np.zeros((M, 3, d), dtype=np.float32)

            attn_write_sq = 0.0
            if lb.mixer == "btga":
                gamma = np.ones((H, D), dtype=np.float32)
                for h_i, hd in enumerate(lb.heads):
                    if hd.q_reads or hd.k_reads:
                        B_arr[h_i, : len(hd.q_reads)] = 0.0
                    for qi, qr in enumerate(hd.q_reads):
                        q[h_i, qi] = _pad_vec(qr, d) * rho_attn
                        gamma[h_i, qi] = hd.gammas[qi] if qi < len(hd.gammas) else 1.0
                    for ki, kr in enumerate(hd.k_reads):
                        k[h_i, ki] = _pad_vec(kr, d) * rho_attn
                    for qi, ki, bv in hd.B_entries:
                        B_arr[h_i, qi, ki] = bv
                    rhos = getattr(hd, "ov_rho_pow", [1] * len(hd.ov_units))
                    for ci, ((g_v, v_v, w_v), rp) in enumerate(zip(hd.ov_units, rhos)):
                        ov[h_i, ci, 0] = _pad_vec(g_v, d) * rho_attn
                        ov[h_i, ci, 1] = _pad_vec(v_v, d)
                        ov[h_i, ci, 2] = _pad_vec(w_v, d) * (rho_attn ** rp)
                    if hd.ov_units:
                        attn_write_sq += (WRITE_SCALE ** 2) * max(1, len(hd.ov_units) // 4)
                ly = asm.Layer(mixer="btga", q=q, k=k, B=B_arr, ov=ov, mlp=mlp, gamma=gamma)
            else:
                K = self.conv_size
                q_conv = np.zeros((H, D, K), dtype=np.float32)
                k_conv = np.zeros((H, D, K), dtype=np.float32)
                v_conv = np.zeros((H, D, K), dtype=np.float32)
                a_read = np.zeros((H, d), dtype=np.float32)
                b_read = np.zeros((H, d), dtype=np.float32)
                A_log = np.zeros(H, dtype=np.float32)
                dt_bias = np.full(H, -15.0, dtype=np.float32)
                for h_i, hd in enumerate(lb.heads):
                    if hd.q_reads or hd.k_reads:
                        B_arr[h_i, : len(hd.q_reads)] = 0.0
                    if hd.a_read is not None:
                        a_read[h_i] = _pad_vec(hd.a_read, d) * rho_attn
                    if hd.b_read is not None:
                        b_read[h_i] = _pad_vec(hd.b_read, d) * rho_attn
                    A_log[h_i] = hd.A_log
                    dt_bias[h_i] = hd.dt_bias
                    for qi, (qr, qc) in enumerate(zip(hd.q_reads, hd.q_convs)):
                        q[h_i, qi] = _pad_vec(qr, d) * rho_attn
                        q_conv[h_i, qi] = qc
                    for ki, (kr, kc) in enumerate(zip(hd.k_reads, hd.k_convs)):
                        k[h_i, ki] = _pad_vec(kr, d) * rho_attn
                        k_conv[h_i, ki] = kc
                    for qi, ki, bv in hd.B_entries:
                        B_arr[h_i, qi, ki] = bv
                    rhos = getattr(hd, "ov_rho_pow", [1] * len(hd.ov_units))
                    for ci, ((g_v, v_v, w_v), vc, rp) in enumerate(zip(hd.ov_units, hd.v_convs, rhos)):
                        ov[h_i, ci, 0] = _pad_vec(g_v, d) * rho_attn
                        ov[h_i, ci, 1] = _pad_vec(v_v, d) * rho_attn
                        if rp == 100:
                            # bGDN 1-hot / RMSNorm_D output has amplitude sqrt(D) -> divide by sqrt(D)
                            ov[h_i, ci, 2] = _pad_vec(w_v, d) / sqrt_D
                        else:
                            ov[h_i, ci, 2] = _pad_vec(w_v, d) * (rho_attn ** rp)
                        v_conv[h_i, ci] = vc
                    if hd.ov_units:
                        attn_write_sq += (WRITE_SCALE ** 2) * max(1, len(hd.ov_units) // 4)
                ly = asm.Layer(
                    mixer="bgdn", q=q, k=k, B=B_arr, ov=ov, mlp=mlp,
                    q_conv=q_conv, k_conv=k_conv, v_conv=v_conv,
                    a_read=a_read, b_read=b_read, A_log=A_log, dt_bias=dt_bias,
                )

            r_sq_mlp = r_sq + attn_write_sq
            rho_mlp = math.sqrt(max(1e-6, r_sq_mlp) / d)
            mlp_rhos = getattr(lb, "mlp_rho_pow", [2] * len(lb.mlps))
            for mi, ((g_v, u_v, d_v), rp) in enumerate(zip(lb.mlps, mlp_rhos)):
                ly.mlp[mi, 0] = _pad_vec(g_v, d)
                ly.mlp[mi, 1] = _pad_vec(u_v, d)
                ly.mlp[mi, 2] = _pad_vec(d_v, d) * (rho_mlp ** rp)
            r_sq = r_sq_mlp + ((WRITE_SCALE ** 2) * max(1, len(lb.mlps) // 4) if lb.mlps else 0.0)
            out_layers.append(ly)

        rho_out = math.sqrt(max(1e-6, r_sq) / d)
        reads_pad = _pad_vec(reads, d) * rho_out
        n_layers = len(out_layers)
        z_q = np.zeros(d, dtype=np.float32)
        z_b2 = np.zeros(2, dtype=np.float32)
        for li, ly in enumerate(out_layers):
            if li > 0:
                ly.attn_router = (z_q.copy(), z_b2.copy())
            if M > 0:
                ly.mlp_router = (z_q.copy(), z_b2.copy())

        return asm.Listing(
            arch=self.prog.arch,
            n=self.prog.n,
            readout=self.prog.readout,
            causal=self.prog.causal,
            pos_embed=(not self.prog.nope),
            heads=H,
            head_dim=D,
            mlp_dim=M,
            d=d,
            vocab=self.prog.vocab,
            out=self.prog.out,
            embed=embed,
            pos=pos,
            layers=out_layers,
            reads=reads_pad.astype(np.float32),
            conv_size=self.conv_size if self.prog.arch in ("hybrid", "bgdn") else 0,
            val_bias=val_bias,
            routing_block_size=n_layers,
            readout_router=(z_q.copy(), z_b2.copy()),
        )


_PROJ_CHOL_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, tuple[float, ...]]] = OrderedDict()
_PROJ_CHOL_CACHE_MAX = 8


def _array_fp(arr: np.ndarray) -> tuple[float, ...]:
    """O(1) 8-point fingerprint to guard cached Cholesky factors against in-place mutation or address reuse."""
    n = arr.size
    if n == 0:
        return ()
    flat = arr.ravel()
    if n <= 8:
        return tuple(float(flat[i]) for i in range(n))
    step = (n - 1) / 7.0
    return tuple(float(flat[int(round(i * step))]) for i in range(8))


def project_combine_targets(
    W_U: np.ndarray,
    targets: list[int],
    weight: float = 1.0,
    *,
    ridge: float = 1e-3,
) -> np.ndarray:
    """Project a sparse `(boost/suppress cond (out targets) weight)` rule onto a fixed unembedding
    matrix `W_U [C, d]`, returning the minimum-norm residual write direction `u [d]` such that
    `W_U @ u` concentrates `weight` on `targets` (mirroring how trained LMs share fixed `W_U`)."""
    d = W_U.shape[1]
    if not targets:
        return np.zeros(d, dtype=np.float64)
    rhs = W_U[targets].astype(np.float64, copy=False).sum(axis=0) * float(weight)
    key = (id(W_U), W_U.ctypes.data, W_U.shape, str(W_U.dtype), float(ridge))
    fp = _array_fp(W_U)
    cached = _PROJ_CHOL_CACHE.get(key)
    if cached is not None and cached[1] == fp:
        _PROJ_CHOL_CACHE.move_to_end(key)
        fac = cached[0]
    else:
        W64 = W_U.astype(np.float64, copy=False)
        G = W64.T @ W64 + ridge * np.eye(d, dtype=np.float64)
        try:
            if _scipy_cho_factor is not None:
                fac = ("scipy", _scipy_cho_factor(G, lower=True, check_finite=False))
            else:
                fac = ("numpy", np.linalg.cholesky(G))
        except np.linalg.LinAlgError:
            return np.linalg.solve(G, rhs)
        _PROJ_CHOL_CACHE[key] = (fac, fp)
        if len(_PROJ_CHOL_CACHE) > _PROJ_CHOL_CACHE_MAX:
            _PROJ_CHOL_CACHE.popitem(last=False)
    if fac[0] == "scipy":
        return _scipy_cho_solve(fac[1], rhs, check_finite=False)
    L = fac[1]
    return np.linalg.solve(L.T, np.linalg.solve(L, rhs))


def compile_program(
    prog: shrdlu.Program | str,
    *,
    conv_size: int = 4,
) -> asm.Listing:
    """Deterministically compile a `shrdlu` program (or source string) into an exact `etaoin` `Listing`.

    Automatically uses Welch-bound ETF residual superposition, zero-mean simplex `kv-store` packing,
    0-MLP concave piecewise-linear readouts (`bin`/`reset-count`), and minimal input/clock views.
    """
    p = shrdlu.parse_program(prog) if isinstance(prog, str) else prog
    return _Compiler(p, conv_size=conv_size).compile_program()
