"""Mechanistic, zero-search compiler from `shrdlu` v4 to `etaoin` (`docs/shrdlu.md`, `docs/compiler.md`).

Deterministic translation targeting the full DBC architecture (`btga`, `hybrid`, `bgdn`,
multi-block `(blocks B K)` scheduling, and Block AttnRes static/dynamic routers):
1. Macro expansion, typechecking, and architecture legality (`shrdlu.expand_macros`, `shrdlu.check_program`).
2. Usage-driven input representations:
   - Automatic equivalence-class quotient on discrete `in` (`flip_flop`, `since_zero`, `majority`).
   - Direct Fourier circle embeddings for modular arithmetic (`modadd`).
   - Binary hypercube `{-1, +1}^b` and Welch-bound ETF superposed codes for wide discrete domains
     (`kv_overflow`, `hop4`, `hop8`, `reverse`).
3. Naturalistic unit-bank lowering across `btga`, `hybrid`, and `bgdn`:
   - Local history (`prev`): lazy `bGDN` `q_conv`/`k_conv`/`v_conv` folding, multi-tap conv linear combos,
     1-channel `bGDN` K*V/gate `ngram?` detectors (0 MLPs), and `ape` `gather` on `btga`.
   - Causal scans (`scan`, `scan~`, `scan-dict`, `scan-dict~`, `scan-group`):
     Householder `β = 2` (`prefix-parity`, `'flip`), 0-MLP `bGDN` `output_norm` (`prefix-any?`),
     exact-constant-reference linear/EMA scans (`prefix-sum`, `dyck`, `ema`, `latch~`),
     0-MLP continuous monotonic `bGDN` clocks (`step-index` in attention), `since`,
     conv-aligned associative `dict` (`'overwrite`, `'add`, `'flip`, dynamic `decay`/reset, `case` in `B_h`),
     and finite group scans (`(mod+ p)`, `s3-mul`, `d4-mul`).
   - Global attention (`attend`, `attend~`, `at`): uniform 0-QK pooling, masked `-inf` + default guards,
     direct `Q --B_h--> K` bilinear/dot wires, binary-code `O(log V)` equality, signed `B_h` for `paired?`
     and positional relations, anti-pointers, 0-QK gated OV (`hist`/`count-of`), and 0-QK quantile-staggered
     gated OV (`rank`/`2nd_argmax`).
   - Local ops & Block AttnRes: 0-unit affine/cast/vec-of/one-hot/vote/cumsum/bin, 1-unit collinear `(* x x)`,
     1-unit `W_U`-null-space `ρ`-modulation for `(* scores conf)`, static overwrite routers for full-width
     slot reuse (`reverse`, `hop4`, `hop8`), and dynamic Block AttnRes routers (`flip_flop`, `(if cond a b)`).
4. Multi-block `(blocks B K)` finalization, head packing, Q/K fusion, liveness-based slot packing,
   and exact `RMSNorm` / `rho` calibration producing an `asm.Listing` directly runnable via
   `asm.interpret` and `asm.assemble`.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

try:
    from scipy.linalg import cho_factor as _scipy_cho_factor
    from scipy.linalg import cho_solve as _scipy_cho_solve
    from scipy.linalg import eigh as _scipy_eigh
except ImportError:  # pragma: no cover
    _scipy_cho_factor = None
    _scipy_cho_solve = None
    _scipy_eigh = None

from . import asm, shrdlu

BIAS_AMP = 2.0
VAL_EMBED_AMP = 0.04
WRITE_SCALE = 0.12
GATE_OPEN = 10.0
STEP_GAIN = 24.0
ATTN_SHARP = 80.0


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


# --- AST Usage & Equivalence-Class Analysis (v4) -------------------------------------------------

def _analyze_input_usage(prog: shrdlu.Program, vocab: int | None) -> dict[str, Any]:
    """Analyze expanded v4 AST to choose optimal input representations:
    - equivalence-class quotient for `in` (e.g. `flip_flop` -> {0},{1},{2..7}; `since_zero` -> {0},{1..3})
    - direct Fourier circle embedding for `modadd` (`(% (+ (gather in 0) in) p)`)
    - binary hypercube `{-1,+1}^b` vs regular simplex vs Welch ETF for `in` and `pos`
    - dead-input elimination for unused `pos`
    """
    info: dict[str, Any] = {
        "pos_cat": False,
        "pos_scalar": False,
        "pos_needs_nonid_B": False,
        "pos_used_as_val": False,
        "pos_in_score": False,
        "pos_has_lt": False,
        "uses_prev_btga": False,
        "pos_causal_logit_only": False,
        "tok_exact_linear": False,
        "tok_scalar": False,
        "tok_fourier_p": None,
        "tok_group_2d": None,       # "s3-mul" | "d4-mul" when `in` is ONLY used in scan-group
        "tok_quotient": None,       # list[list[int]] if quotient < V
        "tok_flip_flop_3": False,   # special 3-class {0},{1},{2..V-1} layout for dynamic router
        "uses_mod": False,
        "uses_paired": False,
        "only_gather_and_mod": True,
    }
    body = prog.body

    # 1. Check `tok_fourier_p`: is `in` ONLY used in `(% (+ (attend ... in) in) p)`?
    mod_ps: set[int] = set()
    non_fourier_in = False

    def _walk_fourier(e: Any, in_mod_add: bool = False) -> None:
        nonlocal non_fourier_in
        if e == "in":
            if not in_mod_add:
                non_fourier_in = True
            return
        if not isinstance(e, list) or not e:
            return
        h = e[0]
        if h == "%" and len(e) == 3 and _as_num(e[2]) is not None:
            p = int(_as_num(e[2]))
            info["uses_mod"] = True
            mod_ps.add(p)
            if isinstance(e[1], list) and len(e[1]) == 3 and e[1][0] == "+":
                _walk_fourier(e[1][1], in_mod_add=True)
                _walk_fourier(e[1][2], in_mod_add=True)
                return
        if h == "attend" and in_mod_add and len(e) >= 4:
            # Allow `(gather in 0)` inside mod-add
            _walk_fourier(e[2], in_mod_add=False)
            _walk_fourier(e[3], in_mod_add=True)
            return
        if h == "at" and len(e) == 3:
            _walk_fourier(e[2], in_mod_add=in_mod_add)
            return
        if h == "define" and len(e) == 3:
            _walk_fourier(e[2], in_mod_add=in_mod_add)
            return
        for sub in e[1:]:
            _walk_fourier(sub, in_mod_add=False)

    for stmt in body:
        _walk_fourier(stmt)
    if (
        vocab is not None
        and not non_fourier_in
        and len(mod_ps) == 1
        and next(iter(mod_ps)) == vocab
        and vocab >= 5
    ):
        info["tok_fourier_p"] = vocab

    # 1b. Check `tok_group_2d`: is `in` ONLY used as the element of `(scan-group s3-mul/d4-mul in)`?
    grp_kinds: set[str] = set()
    non_grp_in = False

    def _walk_grp(e: Any) -> None:
        nonlocal non_grp_in
        if e == "in":
            non_grp_in = True
            return
        if not isinstance(e, list) or not e:
            return
        h = e[0]
        if h == "scan-group" and len(e) >= 3 and e[1] in ("s3-mul", "d4-mul") and e[2] == "in":
            grp_kinds.add(e[1])
            for sub in e[3:]:
                _walk_grp(sub)
            return
        if h == "define" and len(e) == 3:
            _walk_grp(e[2])
            return
        for sub in e[1:]:
            _walk_grp(sub)

    for stmt in body:
        _walk_grp(stmt)
    if (
        vocab is not None
        and not non_grp_in
        and len(grp_kinds) == 1
        and ((next(iter(grp_kinds)) == "s3-mul" and vocab == 6) or (next(iter(grp_kinds)) == "d4-mul" and vocab == 8))
    ):
        info["tok_group_2d"] = next(iter(grp_kinds))

    # 1c. Check `pos_causal_logit_only`: on causal `btga ape`, is `pos` ONLY used in `(* (attend (j) 0 ...) (+ pos 1))`?
    if prog.arch == "btga" and prog.causal and prog.ape:
        saw_pos_len_mul = False
        non_len_pos = False

        def _is_pos_plus_1(x: Any) -> bool:
            return isinstance(x, list) and len(x) == 3 and x[0] == "+" and (
                (x[1] == "pos" and _as_num(x[2]) == 1.0) or (x[2] == "pos" and _as_num(x[1]) == 1.0)
            )

        def _is_uniform_attend(x: Any) -> bool:
            return isinstance(x, list) and len(x) == 4 and x[0] == "attend" and _as_num(x[2]) == 0.0

        def _walk_pos_logit(e: Any) -> None:
            nonlocal saw_pos_len_mul, non_len_pos
            if e == "pos":
                non_len_pos = True
                return
            if not isinstance(e, list) or not e:
                return
            h = e[0]
            if h == "*" and len(e) == 3:
                if _is_pos_plus_1(e[2]) and _is_uniform_attend(e[1]):
                    saw_pos_len_mul = True
                    _walk_pos_logit(e[1])
                    return
                if _is_pos_plus_1(e[1]) and _is_uniform_attend(e[2]):
                    saw_pos_len_mul = True
                    _walk_pos_logit(e[2])
                    return
            if h == "define" and len(e) == 3:
                _walk_pos_logit(e[2])
                return
            for sub in e[1:]:
                _walk_pos_logit(sub)

        for stmt in body:
            _walk_pos_logit(stmt)
        if saw_pos_len_mul and not non_len_pos:
            info["pos_causal_logit_only"] = True

    # 2. Scan `pos` and `in` usage patterns
    def _walk_usage(e: Any, in_score: bool = False) -> None:
        if e == "pos":
            info["pos_cat"] = True
            if in_score:
                info["pos_in_score"] = True
            else:
                info["pos_used_as_val"] = True
            return
        if not isinstance(e, list) or not e:
            return
        h = e[0]
        if not isinstance(h, str):
            for sub in e:
                _walk_usage(sub, in_score)
            return
        if h == "prev" and prog.arch == "btga":
            info["pos_cat"] = True
            info["pos_in_score"] = True
            info["pos_needs_nonid_B"] = True
            info["uses_prev_btga"] = True
        if h == "paired?":
            info["uses_paired"] = True
            info["tok_exact_linear"] = True
        if h == "scan-group":
            info["tok_exact_linear"] = True
        if h == "vec-of":
            if _mentions_var(e[2], "in"):
                info["tok_exact_linear"] = True
            _walk_usage(e[2], in_score)
            return
        if h in ("attend", "attend~"):
            _walk_usage(e[2], in_score=True)
            _walk_usage(e[3], in_score=False)
            if len(e) == 5:
                _walk_usage(e[4], in_score=False)
            return
        if h == "at" and len(e) == 3:
            if in_score and e[2] == "pos":
                info["pos_cat"] = True
                info["pos_in_score"] = True
            else:
                _walk_usage(e[2], in_score=in_score)
            return
        if h == "=" and len(e) == 3 and (e[1] == "'none" or e[2] == "'none"):
            other = e[2] if e[1] == "'none" else e[1]
            if other == "pos" or (isinstance(other, list) and len(other) == 3 and other[0] == "at" and other[2] == "pos"):
                return
        if h in ("=", "<") and in_score:
            if h == "<" and (_mentions_var(e[1], "pos") or _mentions_var(e[2], "pos")):
                info["pos_cat"] = True
                info["pos_needs_nonid_B"] = True
                info["pos_has_lt"] = True
            if h == "=":
                # Non-trivial arithmetic on pos (e.g. reverse `(- (- n 1) pos)`) needs non-diagonal B_h
                for side in (e[1], e[2]):
                    if isinstance(side, list) and side and side[0] in ("+", "-", "%", "div") and _mentions_var(side, "pos"):
                        info["pos_cat"] = True
                        info["pos_needs_nonid_B"] = True
            for sub in e[1:]:
                _walk_usage(sub, in_score=in_score)
            return
        if h in ("+", "-", "*", "/", "div", "%", "max", "<", "=~", "<~"):
            for sub in e[1:]:
                if sub == "pos":
                    if not in_score:
                        info["pos_scalar"] = True
                elif sub == "in":
                    info["tok_scalar"] = True
                    if h in ("div", "%"):
                        info["tok_exact_linear"] = True
                else:
                    _walk_usage(sub, in_score=in_score)
            return
        if h == "=" and not in_score:
            # Check `(= in (at j in))` in `count-of` -> gated OV needs exact linear basis!
            if _mentions_var(e[1], "in") or _mentions_var(e[2], "in"):
                info["tok_exact_linear"] = True
        for sub in e[1:]:
            _walk_usage(sub, in_score=in_score)

    for stmt in body:
        _walk_usage(stmt)

    # 3. Automatic equivalence-class quotient for `in` when `vocab >= 3` and not Fourier
    if vocab is not None and vocab >= 3 and info["tok_fourier_p"] is None:
        quot = _compute_tok_quotient(body, vocab)
        if quot is not None and len(quot) < vocab:
            info["tok_quotient"] = quot
            if len(quot) == 3 and quot[0] == [0] and quot[1] == [1] and quot[2] == list(range(2, vocab)):
                info["tok_flip_flop_3"] = True

    return info


def _compute_tok_quotient(body: list[Any], V: int) -> list[list[int]] | None:
    """Compute sound equivalence-class partition of `0..V-1` for `in`.

    Merges tokens `u, v` only when every occurrence of `in` in `body` produces the exact same
    output on `u` and `v`. Returns `None` if all `V` tokens may be distinguished.
    """
    # Map each token v in 0..V-1 to a signature tuple; tokens with equal signature form one class.
    sigs: list[list[Any]] = [[] for _ in range(V)]
    full_split = False

    def _split_pred(pred_fn: Callable[[int], bool]) -> None:
        for v in range(V):
            sigs[v].append(pred_fn(v))

    def _split_subset(allowed: Callable[[int], bool]) -> None:
        for v in range(V):
            sigs[v].append(v if allowed(v) else -1)

    def _eval_tok_pred(e: Any) -> Callable[[int], bool] | None:
        """If `e` is a pure predicate of `in`, return `v -> bool`."""
        if not isinstance(e, list) or not e:
            return None
        h = e[0]
        if h == "=" and len(e) == 3:
            if e[1] == "in" and _as_num(e[2]) is not None:
                c = int(_as_num(e[2]))
                return lambda v, c=c: v == c
            if e[2] == "in" and _as_num(e[1]) is not None:
                c = int(_as_num(e[1]))
                return lambda v, c=c: v == c
        if h == "<" and len(e) == 3:
            if e[1] == "in" and _as_num(e[2]) is not None:
                c = float(_as_num(e[2]))
                return lambda v, c=c: v < c
            if e[2] == "in" and _as_num(e[1]) is not None:
                c = float(_as_num(e[1]))
                return lambda v, c=c: c < v
        if h == "not" and len(e) == 2:
            sub = _eval_tok_pred(e[1])
            return None if sub is None else (lambda v, sub=sub: not sub(v))
        if h == "and" and len(e) == 3:
            p1, p2 = _eval_tok_pred(e[1]), _eval_tok_pred(e[2])
            if p1 is not None and p2 is not None:
                return lambda v, p1=p1, p2=p2: p1(v) and p2(v)
        return None

    def _walk(e: Any) -> None:
        nonlocal full_split
        if full_split:
            return
        if e == "in":
            full_split = True
            return
        if not isinstance(e, list) or not e:
            return
        h = e[0]
        if h == "define" and len(e) == 3:
            _walk(e[2])
            return
        if h in ("let", "let*") and len(e) >= 3:
            for b in e[1]:
                _walk(b[1])
            for sub in e[2:]:
                _walk(sub)
            return
        # Pure predicate on `in` (e.g. `(= in 0)`, `(< in 2)`)
        p = _eval_tok_pred(e)
        if p is not None:
            _split_pred(p)
            return
        # Guarded `scan-dict`: `(scan-dict dec (if pred key 'none) in)` -> only tokens satisfying `pred` matter!
        if h in ("scan-dict", "scan-dict~") and len(e) >= 4:
            _walk(e[1])
            k_e, v_e = e[2], e[3]
            if (
                v_e == "in"
                and isinstance(k_e, list)
                and len(k_e) == 4
                and k_e[0] == "if"
                and k_e[3] == "'none"
            ):
                kp = _eval_tok_pred(k_e[1])
                if kp is not None and not _mentions_var(k_e[2], "in"):
                    _split_pred(kp)
                    _split_subset(kp)
                    return
            _walk(k_e)
            _walk(v_e)
            return
        # Guarded `if`: `(if pred in other)`
        if h == "if" and len(e) == 4 and e[2] == "in":
            kp = _eval_tok_pred(e[1])
            if kp is not None:
                _split_pred(kp)
                _split_subset(kp)
                _walk(e[3])
                return
        for sub in e[1:]:
            _walk(sub)

    for stmt in body:
        _walk(stmt)
    if full_split:
        return None
    buckets: dict[tuple[Any, ...], list[int]] = {}
    for v in range(V):
        k = tuple(sigs[v])
        buckets.setdefault(k, []).append(v)
    groups = list(buckets.values())
    return groups if len(groups) < V else None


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


@dataclass
class _LayerBuilder:
    mixer: str
    heads: list[_HeadSpec] = field(default_factory=list)
    mlps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=list)
    mlp_rho_pow: list[int] = field(default_factory=list)
    # Optional custom Block AttnRes routers (overriding default zero routers)
    attn_router_bias: list[float] | None = None
    mlp_router_bias: list[float] | None = None


# --- Core Compiler -------------------------------------------------------------------------------

class _Compiler:
    def __init__(
        self,
        prog: shrdlu.Program,
        *,
        conv_size: int = 4,
        tokenizer: Any | None = None,
        encode_token: Callable[[str], list[int] | tuple[int, ...] | int | None] | None = None,
        vocab_size: int | None = None,
    ) -> None:
        self.raw_prog = prog
        self.conv_size = conv_size
        self._tok_obj = tokenizer
        self._encode_token = encode_token
        self._tok_lit_cache: dict[str, int] = {}

        if self._tok_obj is None and prog.tokenizer is not None and self._encode_token is None:
            self._tok_obj = shrdlu._load_hf_tokenizer(prog.tokenizer)

        eff_vocab = vocab_size
        if eff_vocab is None:
            if prog.vocab is not None:
                eff_vocab = prog.vocab
            elif self._tok_obj is not None and hasattr(self._tok_obj, "vocab_size"):
                eff_vocab = int(self._tok_obj.vocab_size)
        self.eff_vocab = eff_vocab

        if prog.out_kind == "real":
            self.out_dim = 1
        elif prog.out is not None:
            self.out_dim = prog.out
        elif eff_vocab is not None:
            self.out_dim = eff_vocab
        else:
            raise CompileError("cannot determine output dimension (pass vocab_size or (out ...))")

        try:
            self.prog = shrdlu.expand_macros(prog)
        except SyntaxError as exc:
            raise CompileError(f"invalid shrdlu program: {exc}") from exc

        issues = shrdlu.check_program(prog, vocab_size=self.eff_vocab)
        if issues:
            raise CompileError("invalid shrdlu program: " + "; ".join(issues))

        self._usage = _analyze_input_usage(self.prog, self.eff_vocab)
        self._bias_amp = BIAS_AMP
        self.d = 1  # slot 0 = anchor
        self.layers: list[_LayerBuilder] = []
        self.embed_vecs: np.ndarray | None = None
        self.pos_vecs: np.ndarray | None = None
        self.val_bias_slots: dict[int, float] = {}
        self.val_embed_slots: dict[int, float] = {}
        self._scalar_readout = self.prog.out_kind == "real"
        self._null_temp_slots: set[int] = set()
        self._small_write_slots: set[int] = set()
        self._rho_scale_mlps: list[tuple[int, int, float]] = []  # (layer_idx, mlp_idx, factor)
        self._slot_groups: list[list[int]] = []
        self._soft_margin_slots: set[int] = set()
        self._int_margin_slots: set[int] = set()
        self._dropped_ro_banks: set[int] = set()
        self._high_gain_write_slots: set[int] = set()
        self._custom_readout_router: tuple[np.ndarray, np.ndarray] | None = None
        self._skip_pack_for_custom_router: bool = False
        self._overwrite_readout_bank_only: bool = False
        self._use_per_layer_blocks: bool = False
        self._pos_logit_w: np.ndarray | None = None
        self._pos_logit_slot_k: tuple[int, float] | None = None
        self._hybrid_period: int | None = self.prog.blocks[1] if (self.prog.arch == "hybrid" and self.prog.blocks) else None

        # Pre-seed explicit `(blocks B K)` layers if given
        if self.prog.blocks is not None:
            B_req, K_req = self.prog.blocks
            for l_i in range(B_req * K_req):
                if self.prog.arch == "hybrid":
                    mx = "btga" if (l_i + 1) % K_req == 0 else "bgdn"
                else:
                    mx = self.prog.arch
                self.layers.append(_LayerBuilder(mixer=mx))

        self.label_map = self.prog.label_map
        self.env: dict[str, Any] = {}
        self.sints: dict[str, int] = {"n": self.prog.n, "out": self.out_dim}
        self.env["n"] = self._const_stream(float(self.prog.n), kind="int")
        self.env["out"] = self._const_stream(float(self.out_dim), kind="int")

        self._init_embeddings()
        self._n_embed_slots = self.d

    def _init_embeddings(self) -> None:
        has_tok = self.eff_vocab is not None
        V = self.eff_vocab if has_tok else 0
        has_pos = self.prog.ape
        n = self.prog.n if has_pos else 0
        pos_cat = has_pos and self._usage["pos_cat"]
        pos_scalar = has_pos and self._usage["pos_scalar"]
        pos_nonid = has_pos and self._usage["pos_needs_nonid_B"]
        tok_exact = has_tok and self._usage["tok_exact_linear"]
        tok_scalar = has_tok and self._usage["tok_scalar"]
        fourier_p = self._usage["tok_fourier_p"]
        group_2d = self._usage["tok_group_2d"]
        quot = self._usage["tok_quotient"]
        ff3 = self._usage["tok_flip_flop_3"]

        sig_sq = 0.0
        if has_tok:
            if fourier_p is not None:
                # Direct single-harmonic (`k = 1`) Fourier circle embedding for `modadd`: ONLY 2 slots for ANY p!
                p = fourier_p
                f_slots = self._alloc(2)
                angles = 2.0 * math.pi * np.arange(p, dtype=np.float64) / p
                self.embed_vecs = np.zeros((V, self.d), dtype=np.float64)
                self.embed_vecs[:, 0] = self._bias_amp
                amp = 0.45
                self.embed_vecs[:, f_slots[0]] = amp * np.cos(angles)
                self.embed_vecs[:, f_slots[1]] = amp * np.sin(angles)
                W_tok = np.zeros((V, self.d), dtype=np.float64)
                W_tok[:, f_slots[0]] = np.cos(angles) / amp
                W_tok[:, f_slots[1]] = np.sin(angles) / amp
                self.env["in"] = LinearStream(
                    kind="int", W=W_tok, domain=V, from_bank0=True,
                    fourier_p=p, fourier_slots=tuple(f_slots),
                )
                sig_sq += amp ** 2
            elif group_2d is not None:
                # Direct 2D `(f_t, signed_u_t)` embedding for `s3-mul` / `d4-mul` (ONLY 2 slots instead of 5..7!)
                f_slot, su_slot = self._alloc(2)
                if group_2d == "s3-mul":
                    u_of = [0, 1, -1, 1, -1, 0]
                    f_of = [0, 0, 0, 1, 1, 1]
                else:
                    u_of = [0, 1, 2, -1, 0, -1, 2, 1]
                    f_of = [0, 0, 0, 0, 1, 1, 1, 1]
                su_of = [(1 - 2 * f_of[g]) * u_of[g] for g in range(V)]
                amp_f = 0.15
                amp_su = 0.15 / max(1, max(abs(x) for x in su_of))
                self.embed_vecs = np.zeros((V, self.d), dtype=np.float64)
                self.embed_vecs[:, 0] = self._bias_amp
                for g in range(V):
                    self.embed_vecs[g, f_slot] = amp_f * (2.0 * f_of[g] - 1.0)
                    self.embed_vecs[g, su_slot] = amp_su * float(su_of[g])
                f_w = np.zeros(self.d, dtype=np.float64)
                f_w[f_slot] = 0.5 / amp_f
                f_w[0] = 0.5 / self._bias_amp
                su_w = np.zeros(self.d, dtype=np.float64)
                su_w[su_slot] = 1.0 / amp_su
                W_tok = np.zeros((V, self.d), dtype=np.float64)
                self.env["in"] = LinearStream(
                    kind="int", W=W_tok, domain=V, from_bank0=True,
                    group_2d_kind=group_2d, group_f_w=f_w, group_su_w=su_w,
                )
                sig_sq += amp_f ** 2 + 0.5 * (0.15 ** 2)
            elif ff3:
                # Special 3-class quotient `{0}, {1}, {2..V-1}` with aligned `(val, is_write)` slots!
                # Enables 1-channel bGDN latch + dynamic Block AttnRes readout router in d = 3!
                v_slot, w_slot = self._alloc(2)
                amp = 0.45
                self.embed_vecs = np.zeros((V, self.d), dtype=np.float64)
                self.embed_vecs[:, 0] = self._bias_amp
                self.embed_vecs[0, v_slot] = -amp
                self.embed_vecs[0, w_slot] = +amp
                self.embed_vecs[1, v_slot] = +amp
                self.embed_vecs[1, w_slot] = +amp
                for t in range(2, V):
                    self.embed_vecs[t, v_slot] = 0.0
                    self.embed_vecs[t, w_slot] = -amp
                # Exact 0/1 indicator rows for classes 0, 1, and {2..V-1}
                W_tok = np.zeros((V, self.d), dtype=np.float64)
                # is_write_01 = 0.5 * (r[w_slot]/amp + 1)
                w01 = np.zeros(self.d, dtype=np.float64)
                w01[w_slot] = 0.5 / amp
                w01[0] = 0.5 / self._bias_amp
                v_unit = np.zeros(self.d, dtype=np.float64)
                v_unit[v_slot] = 1.0 / amp
                W_tok[0] = 0.5 * (w01 - v_unit)
                W_tok[1] = 0.5 * (w01 + v_unit)
                w_ign = self._anchor(1.0) - w01
                for t in range(2, V):
                    W_tok[t] = w_ign / max(1, V - 2)
                self._ff_val_slot = v_slot
                self._ff_write_slot = w_slot
                self._ff_amp = amp
                self.env["in"] = LinearStream(
                    kind="int", W=W_tok, domain=V, from_bank0=True,
                    quotient_classes=quot,
                )
                sig_sq += 2.0 * (amp ** 2)
            elif quot is not None and len(quot) < V:
                # General equivalence-class quotient onto `Q - 1` simplex slots!
                Q = len(quot)
                S_q = _simplex_frame(Q)
                q_slots = self._alloc(max(0, Q - 1))
                amp = 0.45
                self.embed_vecs = np.zeros((V, self.d), dtype=np.float64)
                self.embed_vecs[:, 0] = self._bias_amp
                W_q = np.zeros((Q, self.d), dtype=np.float64)
                if Q >= 2:
                    W_q[:, q_slots] = ((Q - 1.0) / Q) * (S_q / amp)
                    W_q[:, 0] = (1.0 / Q) / self._bias_amp
                else:
                    W_q[0, 0] = 1.0 / self._bias_amp
                W_tok = np.zeros((V, self.d), dtype=np.float64)
                for qi, members in enumerate(quot):
                    for tok_id in members:
                        if Q >= 2:
                            self.embed_vecs[tok_id, q_slots] = S_q[qi] * amp
                        W_tok[tok_id] = W_q[qi] / len(members)
                self.env["in"] = LinearStream(
                    kind="int", W=W_tok, domain=V, from_bank0=True,
                    quotient_classes=quot,
                )
                sig_sq += amp ** 2
            elif (not tok_exact) and (not tok_scalar) and V >= 12:
                # 2D unit circle `S^1` for `V <= 24` lookup domains (`m = 2`, 18° separation at `V = 20`!),
                # and Thomson spherical codes on `S^{m-1}` for larger `V`!
                if V <= 24:
                    thetas_v = 2.0 * math.pi * np.arange(V, dtype=np.float64) / V
                    E_th = np.stack([np.cos(thetas_v), np.sin(thetas_v)], axis=1)
                    m_th = 2
                else:
                    m_th = 4 if V <= 64 else (5 if V <= 150 else max(6, (V - 1).bit_length()))
                    E_th = _thomson_frame(V, m_th)
                code_slots = self._alloc(m_th)
                amp = 0.45
                self.embed_vecs = np.zeros((V, self.d), dtype=np.float64)
                self.embed_vecs[:, 0] = self._bias_amp
                self.embed_vecs[:, code_slots] = E_th * amp
                W_tok = np.zeros((V, self.d), dtype=np.float64)
                W_tok[:, code_slots] = E_th / amp
                self.env["in"] = LinearStream(
                    kind="int", W=W_tok, domain=V, from_bank0=True,
                    superposed=True, code_mat=E_th, code_slots=tuple(code_slots), code_is_binary=False,
                )
                sig_sq += amp ** 2
            elif (not tok_exact) and (not tok_scalar) and V >= 4:
                # Binary hypercube `{-1, +1}^b` code: `b = ceil(log2(V))` slots, `b` Q/K channels (small-α signed SiLU)!
                C_bin = _hypercube_frame(V)
                b = C_bin.shape[1]
                code_slots = self._alloc(b)
                amp = 0.45 / math.sqrt(b)
                self.embed_vecs = np.zeros((V, self.d), dtype=np.float64)
                self.embed_vecs[:, 0] = self._bias_amp
                self.embed_vecs[:, code_slots] = C_bin * amp
                W_tok = np.zeros((V, self.d), dtype=np.float64)
                # Dot with W_tok[v] gives `+1` iff token==v and `<= (b-2)/b` otherwise
                W_tok[:, code_slots] = C_bin / (amp * b)
                sw_tok = np.zeros((1, self.d), dtype=np.float64)
                for r in range(b):
                    sw_tok[0, code_slots[r]] = float(1 << r) / (2.0 * amp)
                sw_tok[0, 0] = (0.5 * ((1 << b) - 1)) / self._bias_amp
                self.env["in"] = LinearStream(
                    kind="int", W=W_tok, domain=V, scalar_w=sw_tok, from_bank0=True,
                    superposed=True, code_mat=C_bin, code_slots=tuple(code_slots), code_is_binary=True,
                )
                sig_sq += 0.45 ** 2
            elif V >= 2:
                # Check if Welch ETF beats simplex when `not tok_exact` and `tok_scalar`
                m_etf = max(4, min(V - 2, math.ceil(0.67 * V))) if V >= 7 else V
                use_etf = (not tok_exact) and (V >= 7) and (m_etf + (1 if tok_scalar else 0) < V - 1)
                if use_etf:
                    tok_slots = self._alloc(m_etf)
                    E_tok = _etf_frame(V, m_etf)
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
                    self.env["in"] = LinearStream(
                        kind="int", W=W_tok, domain=V, scalar_w=sw_tok, superposed=True, from_bank0=True,
                    )
                    sig_sq += 0.45 ** 2
                else:
                    S_tok = _simplex_frame(V)
                    tok_slots = self._alloc(V - 1)
                    self.embed_vecs = np.zeros((V, self.d), dtype=np.float64)
                    self.embed_vecs[:, 0] = self._bias_amp
                    self.embed_vecs[:, tok_slots] = S_tok * 0.45
                    W_tok = np.zeros((V, self.d), dtype=np.float64)
                    W_tok[:, tok_slots] = ((V - 1.0) / V) * (S_tok / 0.45)
                    W_tok[:, 0] = (1.0 / V) / self._bias_amp
                    sw_tok = np.sum(W_tok * np.arange(V, dtype=np.float64)[:, None], axis=0, keepdims=True)
                    self.env["in"] = LinearStream(
                        kind="int", W=W_tok, domain=V, scalar_w=sw_tok, from_bank0=True,
                    )
                    sig_sq += 0.45 ** 2
            else:
                self.embed_vecs = np.zeros((1, self.d), dtype=np.float64)
                self.embed_vecs[0, 0] = self._bias_amp
                W_tok = np.zeros((1, self.d), dtype=np.float64)
                W_tok[0, 0] = 1.0 / self._bias_amp
                sw_tok = np.zeros((1, self.d), dtype=np.float64)
                self.env["in"] = LinearStream(kind="int", W=W_tok, domain=1, scalar_w=sw_tok, from_bank0=True)
        else:
            x_slot = self._alloc(1)[0]
            self.val_embed_slots[x_slot] = VAL_EMBED_AMP
            if not self.prog.ape:
                self.val_bias_slots[0] = self._bias_amp
            W_x = np.zeros((1, self.d), dtype=np.float64)
            W_x[0, x_slot] = 1.0 / VAL_EMBED_AMP
            self.env["x"] = LinearStream(kind="real", W=W_x, from_bank0=True)
            sig_sq += VAL_EMBED_AMP ** 2

        if has_pos:
            # 1. 2D circle `pos` `(cos θ_t, sin θ_t)` (`θ_t = 2π(t+0.5)/n`):
            #    (a) bijective positional permutations/shifts (`reverse`, `rotate`), OR
            #    (b) value-only `pos` (`argoutlier`, `2nd_argmax`, `n <= 16`) -> 2 slots & 2 OVs!
            use_pos_circle = (
                pos_cat
                and pos_nonid
                and (not pos_scalar)
                and (not self._usage["pos_used_as_val"])
                and (not self._usage["pos_has_lt"])
                and (not self._usage["uses_prev_btga"])
                and (n >= 3)
            )
            use_pos_val_circle = (
                (not use_pos_circle)
                and pos_cat
                and self._usage["pos_used_as_val"]
                and (not self._usage["pos_in_score"])
                and (not pos_scalar)
                and (not self._usage["uses_prev_btga"])
                and (3 <= n <= 16)
            )
            # 2. Binary hypercube `pos` `{-1, +1}^b` (`b = ceil(log2 n)`) for both discrete AND `val` tasks!
            use_pos_bin = (
                (not use_pos_circle)
                and (not use_pos_val_circle)
                and pos_cat
                and (not self._usage["uses_prev_btga"])
                and (n >= 5)
            )
            m_pos_etf = max(4, min(n - 2, math.ceil(0.67 * n))) if n >= 7 else n
            use_pos_etf = (
                (not use_pos_circle)
                and (not use_pos_val_circle)
                and (not use_pos_bin)
                and pos_cat
                and (n >= 7)
                and (m_pos_etf + (1 if pos_scalar else 0) < n - 1)
            )
            if use_pos_circle or use_pos_val_circle:
                c_slots = self._alloc(2)
                thetas = 2.0 * math.pi * (np.arange(n, dtype=np.float64) + 0.5) / n
                P_circ = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)
                amp = 0.45
                self.pos_vecs = np.zeros((n, self.d), dtype=np.float64)
                if not has_tok:
                    self.pos_vecs[:, 0] = self._bias_amp
                self.pos_vecs[:, c_slots] = amp * P_circ
                W_pos = np.zeros((n, self.d), dtype=np.float64)
                W_pos[:, c_slots] = P_circ / amp
                self.env["pos"] = LinearStream(
                    kind="int", W=W_pos, domain=n, superposed=True,
                    code_mat=(P_circ if use_pos_val_circle else None),
                    code_slots=(tuple(c_slots) if use_pos_val_circle else None),
                    code_is_binary=False,
                    is_circle=True, circle_slots=(c_slots[0], c_slots[1]), from_bank0=True,
                )
                sig_sq += amp ** 2
            elif use_pos_bin:
                C_pos = _hypercube_frame(n)
                b = C_pos.shape[1]
                pos_slots = self._alloc(b)
                amp = 0.45 / math.sqrt(b)
                self.pos_vecs = np.zeros((n, self.d), dtype=np.float64)
                if not has_tok:
                    self.pos_vecs[:, 0] = self._bias_amp
                self.pos_vecs[:, pos_slots] = C_pos * amp
                W_pos = np.zeros((n, self.d), dtype=np.float64)
                W_pos[:, pos_slots] = C_pos / (amp * b)
                # Exact linear scalar view `t = sum_{r=0}^{b-1} 2^{r-1} * (bit_r + 1)` (0 extra slots!)
                sw_pos = np.zeros((1, self.d), dtype=np.float64)
                for r in range(b):
                    sw_pos[0, pos_slots[r]] = float(1 << r) / (2.0 * amp)
                sw_pos[0, 0] = (0.5 * ((1 << b) - 1)) / self._bias_amp
                self.env["pos"] = LinearStream(
                    kind="int", W=W_pos, domain=n, scalar_w=sw_pos, superposed=True,
                    code_mat=C_pos, code_slots=tuple(pos_slots), code_is_binary=True, from_bank0=True,
                )
                sig_sq += 0.45 ** 2
            elif use_pos_etf:
                pos_slots = self._alloc(m_pos_etf)
                E_pos = _etf_frame(n, m_pos_etf)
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
                self.env["pos"] = LinearStream(
                    kind="int", W=W_pos, domain=n, scalar_w=sw_pos, superposed=True, from_bank0=True,
                )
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
                self.env["pos"] = LinearStream(
                    kind="int", W=W_pos, domain=n, scalar_w=sw_pos, from_bank0=True,
                )
                sig_sq += 0.45 ** 2
            elif pos_scalar and self._usage["pos_causal_logit_only"]:
                # Exact RMSNorm-precompensated `logit((t+1)/(n+1))` in 1 slot for 0-MLP causal bTGA counts (`count_prev`)!
                ps_slot = self._alloc(1)[0]
                self.pos_vecs = np.zeros((n, self.d), dtype=np.float64)
                if not has_tok:
                    self.pos_vecs[:, 0] = self._bias_amp
                logits_p = np.array([math.log((t + 1.0) / float(n - t)) for t in range(n)], dtype=np.float64)
                max_l = max(1e-6, float(np.abs(logits_p).max()))
                k_sc = 0.15 / max_l
                base_sq = self._bias_amp ** 2 + sig_sq
                y_t = k_sc * logits_p
                x_t = y_t * np.sqrt(base_sq / np.maximum(1e-6, 1.0 - y_t ** 2))
                self.pos_vecs[:, ps_slot] = x_t
                self._pos_logit_slot_k = (ps_slot, k_sc)
                W_pos = np.zeros((1, self.d), dtype=np.float64)
                W_pos[0, ps_slot] = 1.0
                self.env["pos"] = LinearStream(
                    kind="int", W=W_pos, domain=n, scalar_w=W_pos.copy(), from_bank0=True,
                )
                sig_sq += float((x_t ** 2).mean())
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
                self.env["pos"] = LinearStream(
                    kind="int", W=W_pos, domain=n, scalar_w=W_pos.copy(), from_bank0=True,
                )
                sig_sq += 0.25 * (0.45 ** 2)
            else:
                self.pos_vecs = np.zeros((n, self.d), dtype=np.float64)
                if not has_tok:
                    self.pos_vecs[:, 0] = self._bias_amp
                self.env["pos"] = self._const_stream(0.0, kind="int")

        self._r_sq_embed = self._bias_amp ** 2 + sig_sq
        if self._pos_logit_slot_k is not None:
            ps_slot, k_sc = self._pos_logit_slot_k
            w_pl = np.zeros(self.d, dtype=np.float64)
            w_pl[ps_slot] = 1.0 / (k_sc * math.sqrt(self._r_sq_embed))
            self._pos_logit_w = w_pl
        elif has_pos and "pos" in self.env and self.env["pos"].W.shape[0] == n and not self.env["pos"].superposed:
            Wp_l = self._mat_of(self.env["pos"])
            w_pl = np.zeros(self.d, dtype=np.float64)
            for t in range(n):
                w_pl += math.log((t + 1.0) / float(n - t)) * Wp_l[t]
            self._pos_logit_w = w_pl

    # --- Slot & layer scheduling ---
    def _alloc(self, k: int) -> list[int]:
        slots = list(range(self.d, self.d + k))
        self.d += k
        if slots:
            self._slot_groups.append(slots)
        return slots

    def _anchor(self, scale: float = 1.0) -> np.ndarray:
        v = np.zeros(self.d, dtype=np.float64)
        v[0] = scale / self._bias_amp
        return v

    def _const_stream(
        self, val: float, kind: str = "real", *, is_none: bool = False, domain: int | None = None
    ) -> LinearStream:
        W = np.zeros((1, self.d), dtype=np.float64)
        W[0, 0] = val / self._bias_amp
        in_w = None
        if is_none:
            in_w = np.zeros((1, self.d), dtype=np.float64)
            in_w[0, 0] = 1.0 / self._bias_amp
        return LinearStream(kind=kind, W=W, domain=domain, is_none_w=in_w, from_bank0=True)

    def _vec_of(self, s: LinearStream) -> np.ndarray:
        if s.scalar_w is not None:
            return _pad_vec(s.scalar_w[0], self.d)
        if s.W.shape[0] == 1:
            return _pad_vec(s.W[0], self.d)
        if s.lazy_scalar_fn is not None:
            if s._lazy_scalar_cached is None:
                s._lazy_scalar_cached = s.lazy_scalar_fn()
            return self._vec_of(s._lazy_scalar_cached)
        if s.W.shape[0] >= 2 and not s.superposed and s.kind == "int":
            W = self._mat_of(s)
            idx = np.array(
                s.active_indices if s.active_indices is not None else range(W.shape[0]),
                dtype=np.float64,
            )
            return np.sum(W * idx[:, None], axis=0)
        raise CompileError(f"expected scalar stream, got {s.kind} of width {s.W.shape[0]}")

    def _mat_of(self, s: LinearStream) -> np.ndarray:
        return _pad_vec(s.W, self.d)

    def _is_const_scalar(self, s: LinearStream) -> float | None:
        if s.W.shape[0] != 1:
            return None
        if s.W.shape[1] <= 1 or float(np.abs(s.W[0, 1:]).max()) < 1e-12:
            return float(s.W[0, 0] * self._bias_amp)
        return None

    def _is_const_none(self, s: LinearStream) -> bool:
        if s.is_none_w is None:
            return False
        w = s.is_none_w[0]
        if w.shape[0] <= 1 or float(np.abs(w[1:]).max()) < 1e-12:
            return abs(float(w[0] * self._bias_amp) - 1.0) < 1e-6
        return False

    def _join_ready(self, deps: list[LinearStream]) -> tuple[int, str]:
        best_l, best_s = 0, "attn"
        for s in deps:
            if (s.layer_ready, 1 if s.sublayer_ready == "mlp" else 0) > (
                best_l,
                1 if best_s == "mlp" else 0,
            ):
                best_l, best_s = s.layer_ready, s.sublayer_ready
        return best_l, best_s

    def _scale_stream(self, s: LinearStream, c: float) -> LinearStream:
        return LinearStream(
            kind="real" if (s.kind != "vec" and not float(c).is_integer()) else s.kind,
            W=s.W * c,
            domain=s.domain,
            elem="real" if (s.kind == "vec" and not float(c).is_integer()) else s.elem,
            scalar_w=None if s.scalar_w is None else s.scalar_w * c,
            layer_ready=s.layer_ready,
            sublayer_ready=s.sublayer_ready,
            lag=s.lag,
            from_bank0=s.from_bank0,
            exact_logits=s.exact_logits,
            is_nonneg=(s.is_nonneg and c >= 0.0),
            is_nondecreasing=(s.is_nondecreasing and c >= 0.0),
        )

    def _materialize_lag(self, s: LinearStream) -> LinearStream:
        if s.lag <= 0:
            return s
        if s._lag_materialized is None:
            s._lag_materialized = self._emit_bgdn_shift(s.lag, s)
        return s._lag_materialized

    def _align_lags(self, args: list[LinearStream]) -> tuple[list[LinearStream], int]:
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
        s = asm.unquote_str(expr)
        if self._encode_token is not None:
            enc = self._encode_token(s)
            if isinstance(enc, int):
                self._tok_lit_cache[expr] = enc
                return enc
            if isinstance(enc, (list, tuple)) and len(enc) == 1:
                tid = int(enc[0])
                self._tok_lit_cache[expr] = tid
                return tid
            raise CompileError(f"string token literal {expr} encoded to {enc!r} (expected 1 token ID)")
        if self._tok_obj is not None:
            ids = shrdlu._encode_with_tok_obj(self._tok_obj, s)
            if len(ids) == 1:
                self._tok_lit_cache[expr] = ids[0]
                return ids[0]
            raise CompileError(f"string token literal {expr} encoded to {list(ids)} (expected 1 token ID)")
        if self.prog.tokenizer:
            ids = shrdlu._encode_hf_token_cached(self.prog.tokenizer, s)
            if len(ids) == 1:
                self._tok_lit_cache[expr] = ids[0]
                return ids[0]
        raise CompileError(f"string token literal {expr} requires a loadable tokenizer or encode_token")

    def _pinv_T_of(self, s: LinearStream) -> np.ndarray:
        if s._pinv_T is None:
            s._pinv_T = np.linalg.pinv(s.W.T)
        return s._pinv_T

    def _linear_subset_support(self, cond: LinearStream, val: LinearStream) -> list[int] | None:
        if val.W.shape[0] < 2 or cond.lag != val.lag:
            return None
        w_c = self._vec_of(cond)
        if val.superposed:
            if val.code_mat is None or not val.code_is_binary or val.code_slots is None:
                return None
            b = len(val.code_slots)
            amp = (0.45 / math.sqrt(float(b))) if val.from_bank0 else 1.0
            allowed = {0, *val.code_slots}
            if any(abs(float(w_c[j])) > 1e-4 for j in range(w_c.shape[0]) if j not in allowed):
                return None
            V_c = val.code_mat.shape[0]
            vals = np.full(V_c, float(w_c[0]) * self._bias_amp, dtype=np.float64)
            for r, sl in enumerate(val.code_slots):
                if sl < w_c.shape[0]:
                    vals += float(w_c[sl]) * amp * val.code_mat[:, r]
            if not np.all((np.abs(vals) < 1e-4) | (np.abs(vals - 1.0) < 1e-4)):
                return None
            subset = [c for c in range(V_c) if vals[c] > 0.5]
            return subset if 0 < len(subset) < V_c else None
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
            if any(v.shape[0] > d_0 and float(np.abs(v[d_0:]).max()) > tail_tol for v in vecs):
                continue
            P = self._pinv_T_of(bs)
            alphas: list[np.ndarray] = []
            ok = True
            for v in vecs:
                v_head = v[:d_0]
                al = P @ v_head
                if not np.allclose(al @ W_orig, v_head, atol=1e-4) or not np.all(
                    (np.abs(al) < 1e-4) | (np.abs(al - 1.0) < 1e-4)
                ):
                    ok = False
                    break
                alphas.append((al > 0.5).astype(np.float64))
            if not ok:
                continue
            comb = np.clip(np.sum(alphas, axis=0), 0.0, 1.0) if op == "or" else np.prod(alphas, axis=0)
            w_out = _pad_vec(comb @ W_orig, self.d)
            lr, sr = self._join_ready(args)
            return LinearStream(
                kind="bool", W=w_out[None, :], domain=2,
                layer_ready=lr, sublayer_ready=sr, lag=common_lag,
                from_bank0=all(a.from_bank0 for a in args),
            )
        return None

    # --- Multi-block layer allocator (supports arbitrary `(blocks B K)` on `hybrid`!) ---
    def _ensure_layer_exists(self, l: int) -> None:
        while len(self.layers) <= l:
            idx = len(self.layers)
            if self.prog.arch == "btga":
                mx = "btga"
            elif self.prog.arch == "bgdn":
                mx = "bgdn"
            else:
                if self._hybrid_period is not None:
                    mx = "btga" if (idx + 1) % self._hybrid_period == 0 else "bgdn"
                else:
                    mx = "bgdn"
            self.layers.append(_LayerBuilder(mixer=mx))

    def _ready_attn_layer(self, deps: list[LinearStream], want_mixer: str) -> int:
        if self.prog.arch == "btga" and want_mixer != "btga":
            raise CompileError(f"cannot lower {want_mixer!r} operation on pure 'btga' architecture")
        if self.prog.arch == "bgdn" and want_mixer != "bgdn":
            raise CompileError(f"cannot lower {want_mixer!r} operation on pure 'bgdn' architecture")
        min_l = 0
        for s in deps:
            req = s.layer_ready + (1 if s.sublayer_ready == "mlp" else 0)
            if req > min_l:
                min_l = req

        if self.prog.arch != "hybrid":
            self._ensure_layer_exists(min_l)
            return min_l

        # Multi-block hybrid scheduling: period K >= 2 has `btga` at `(l + 1) % K == 0`, else `bgdn`!
        if self._hybrid_period is None:
            if want_mixer == "btga":
                # First bTGA layer sets period K = max(min_l, 1) + 1 >= 2!
                l_t = max(min_l, 1)
                self._hybrid_period = l_t + 1
                self._ensure_layer_exists(l_t)
                self.layers[l_t].mixer = "btga"
                return l_t
            self._ensure_layer_exists(min_l)
            return min_l

        # Period K is locked: find earliest l >= min_l whose periodic mixer matches `want_mixer`
        K = self._hybrid_period
        l = min_l
        while True:
            expected_mx = "btga" if (l + 1) % K == 0 else "bgdn"
            if expected_mx == want_mixer:
                if self.prog.blocks is not None and l >= self.prog.blocks[0] * self.prog.blocks[1]:
                    raise CompileError(
                        f"program requires layer {l} ({want_mixer}), exceeding explicit (blocks {self.prog.blocks[0]} {self.prog.blocks[1]})"
                    )
                self._ensure_layer_exists(l)
                return l
            l += 1

    def _ready_mlp_layer(self, deps: list[LinearStream]) -> int:
        min_l = 0
        for s in deps:
            # Both `(l, "attn")` and `(l, "mlp")` streams are readable by layer `l`'s MLP!
            req = s.layer_ready
            if req > min_l:
                min_l = req
        if self.prog.blocks is not None and min_l >= self.prog.blocks[0] * self.prog.blocks[1]:
            raise CompileError(
                f"program requires MLP at layer {min_l}, exceeding explicit (blocks {self.prog.blocks[0]} {self.prog.blocks[1]})"
            )
        self._ensure_layer_exists(min_l)
        return min_l

    # --- Low-level MLP / OV emission primitives ---
    def _emit_mlp_tagged(
        self, l: int, gate: np.ndarray, up: np.ndarray, down: np.ndarray, rho_pow: int
    ) -> int:
        idx = len(self.layers[l].mlps)
        self.layers[l].mlps.append((gate.copy(), up.copy(), down.copy()))
        self.layers[l].mlp_rho_pow.append(rho_pow)
        return idx

    def _emit_mul_mlp(
        self, l: int, a_vec: np.ndarray, b_vec: np.ndarray, out_slot: int, scale: float = 1.0
    ) -> None:
        """Exact 2-unit SwiGLU bilinear multiply: SiLU(a)*b + SiLU(-a)*(-b) == a*b."""
        w_out = np.zeros(self.d, dtype=np.float64)
        w_out[out_slot] = scale
        self._emit_mlp_tagged(l, a_vec, b_vec, w_out, rho_pow=2)
        self._emit_mlp_tagged(l, -a_vec, -b_vec, w_out, rho_pow=2)

    def _emit_mul_mlp_high_bias(
        self, l: int, a_vec: np.ndarray, b_vec: np.ndarray, out_slot: int, scale: float = 1.0, c: float = 14.0
    ) -> np.ndarray:
        """1-MLP high-bias bilinear multiply for bounded `a` (`|a| <= 5`):
        writes `(scale / c) * SiLU(c + a) * b ≈ scale * b + (scale / c) * a * b` into `out_slot`,
        and returns exact read vector `c * e[out_slot] - (scale * c) * b_vec == scale * a * b`!"""
        self._small_write_slots.add(out_slot)
        w_out = np.zeros(self.d, dtype=np.float64)
        w_out[out_slot] = scale / c
        g_vec = _pad_vec(a_vec, self.d) + self._anchor(c)
        u_vec = _pad_vec(b_vec, self.d)
        self._emit_mlp_tagged(l, g_vec, u_vec, w_out, rho_pow=2)
        res = np.zeros(self.d, dtype=np.float64)
        res[out_slot] = c
        res -= (scale * c) * u_vec
        return res

    def _emit_sq_mlp_collinear(self, l: int, a_vec: np.ndarray, out_slot: int, scale: float = 1.0) -> tuple[float, np.ndarray]:
        """1-unit collinear SwiGLU square: writes `((a + c) / c)^2` (~O(1) amplitude, zero RMSNorm blowup!)
        into `out_slot` and returns `(read_scale, linear_corr)` so `read_scale * slot + linear_corr == scale * a^2`."""
        c = max(12.0, float(self.prog.n) + 10.0)
        z = _pad_vec(a_vec, self.d) + self._anchor(c)
        w_out = np.zeros(self.d, dtype=np.float64)
        w_out[out_slot] = 1.0 / (c * c)
        self._emit_mlp_tagged(l, z, z, w_out, rho_pow=2)
        corr = -scale * (2.0 * c * _pad_vec(a_vec, self.d) + self._anchor(c * c))
        return scale * (c * c), corr

    def _emit_step_mlp_vec(self, l: int, z_vec: np.ndarray, w_write: np.ndarray, delta: float = 0.2) -> None:
        G = max(STEP_GAIN, 12.0 / max(delta, 1e-4))
        g1 = G * (_pad_vec(z_vec, self.d) + 0.5 * delta * self._anchor(1.0))
        g2 = G * (_pad_vec(z_vec, self.d) - 0.5 * delta * self._anchor(1.0))
        u = self._anchor(1.0)
        sc = 1.0 / (G * delta)
        self._emit_mlp_tagged(l, g1, u, sc * _pad_vec(w_write, self.d), rho_pow=2)
        self._emit_mlp_tagged(l, g2, u, -sc * _pad_vec(w_write, self.d), rho_pow=2)

    def _emit_step_mlp_cal(
        self, l: int, diff_vec: np.ndarray, out_slot: int, scale: float = 1.0, delta: float = 0.2
    ) -> None:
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

    def _emit_relu_mlp_cal(self, l: int, z_vec: np.ndarray, out_slot: int, scale: float = 1.0) -> int:
        G = STEP_GAIN
        g = G * z_vec
        u = self._anchor(1.0)
        w = np.zeros(self.d, dtype=np.float64)
        w[out_slot] = scale / G
        return self._emit_mlp_tagged(l, g, u, w, rho_pow=2)

    def _emit_ov_tagged(
        self, head: _HeadSpec, gate: np.ndarray, v: np.ndarray, write: np.ndarray, rho_pow: int
    ) -> None:
        head.ov_units.append((gate.copy(), v.copy(), write.copy()))
        head.ov_rho_pow.append(rho_pow)

    def _emit_ov_open(
        self, head: _HeadSpec, v: np.ndarray, write: np.ndarray, rho_pow: int
    ) -> None:
        """Emit an unconditional OV unit with `gate = 0` (`sigmoid(0) = 0.5`, `write *= 2.0`),
        eliminating any dependency on `slot 0` anchor so constant-norm tasks can drop `slot 0`!"""
        head.ov_units.append((np.zeros(self.d, dtype=np.float64), v.copy(), 2.0 * write))
        head.ov_rho_pow.append(rho_pow)

    def _emit_const_v_ov_sigmoid(
        self, l: int, z_vec: np.ndarray, out_slot: int, *, sharp: float = 1.0
    ) -> None:
        """Emit 1 constant-v OV sigmoid unit (`sigmoid(sharp * z_vec · r)`): 0 MLPs, 0 Q/K!"""
        self._ensure_layer_exists(l)
        mx = self.layers[l].mixer
        w_wr = np.zeros(self.d, dtype=np.float64)
        w_wr[out_slot] = 1.0
        if mx == "btga":
            hd = _HeadSpec(mixer="btga")
            self._emit_ov_tagged(hd, sharp * _pad_vec(z_vec, self.d), self._anchor(1.0), w_wr, rho_pow=1)
            self.layers[l].heads.append(hd)
        else:
            hd = _HeadSpec(mixer="bgdn", A_log=3.0, dt_bias=5.0)
            hd.a_read = np.zeros(self.d, dtype=np.float64)
            hd.b_read = np.zeros(self.d, dtype=np.float64)
            c0 = np.zeros(self.conv_size, dtype=np.float64)
            c0[-1] = 1.0
            hd.k_reads.append(self._anchor(1.0)); hd.k_convs.append(c0.copy())
            hd.q_reads.append(self._anchor(1.0)); hd.q_convs.append(c0.copy())
            hd.B_entries.append((0, 0, 1.0))
            self._emit_ov_tagged(hd, sharp * _pad_vec(z_vec, self.d), self._anchor(4.0), w_wr, rho_pow=100)
            hd.v_convs.append(c0.copy())
            self.layers[l].heads.append(hd)

    # --- Top-level program compilation ---
    def compile_program(self) -> asm.Listing:
        last_val = None
        for i, form in enumerate(self.prog.body):
            is_final = i == len(self.prog.body) - 1
            last_val = self._compile_expr(form, self.env, self.sints, is_final=is_final)
        if not isinstance(last_val, LinearStream):
            raise CompileError(f"program body must evaluate to a stream, got {type(last_val).__name__}")
        last_val = self._materialize_lag(last_val)

        C = self.out_dim
        reads = np.zeros((C, self.d), dtype=np.float64)
        if self._scalar_readout:
            w = self._vec_of(last_val)
            reads[0, : w.shape[0]] = w
        elif last_val.exact_logits and last_val.W.shape[0] == C:
            reads[:, : last_val.W.shape[1]] = last_val.W
        elif last_val.W.shape[0] == C:
            reads[:, : last_val.W.shape[1]] = last_val.W * 8.0
            if last_val.argmax_src is not None:
                # Deterministic smallest-index tie-break matching `torch.argmax` / `shrdlu.eval_program` (`mode`)!
                for c in range(C):
                    reads[c] -= (1e-3 * c) * self._anchor(1.0)
        elif last_val.kind == "bool" and C == 2:
            w = self._vec_of(last_val)
            a = self._anchor(0.5)
            reads[0] = -8.0 * (w - a)
            reads[1] = 8.0 * (w - a)
        elif last_val.W.shape[0] == 1 and C >= 2:
            # 0-unit exact concave quadratic distance readout `2*c*s - c^2` for integer scalar `s ∈ 0..C-1`!
            w = self._vec_of(last_val)
            for c in range(C):
                reads[c] = 6.0 * (2.0 * c * w - (c * c) * self._anchor(1.0))
        elif last_val.W.shape[0] < C:
            if self.prog.none_class_index is not None and last_val.W.shape[0] == C - 1:
                reads[: C - 1, : last_val.W.shape[1]] = last_val.W * 8.0
                if last_val.is_none_w is not None:
                    reads[C - 1] = _pad_vec(last_val.is_none_w[0], self.d) * 8.0
                else:
                    reads[C - 1] = self._anchor(4.0)
            else:
                reads[: last_val.W.shape[0], : last_val.W.shape[1]] = last_val.W * 8.0
        else:
            raise CompileError(f"cannot map output stream of width {last_val.W.shape[0]} to (out {C})")

        self._exact_logits_readout: bool = False
        if not last_val.exact_logits:
            self._maybe_enable_overwrite_routers(reads)
        else:
            self._exact_logits_readout = True
        return self._finalize(reads)

    # --- Pure side-effect-free AST static shape inference & static integer evaluator ---
    def _static_shape_of(
        self,
        expr: Any,
        env: dict[str, Any],
        sints: dict[str, int],
        local_shapes: dict[str, tuple[int | None, int | None]] | None = None,
    ) -> tuple[int | None, int | None]:
        """Pure side-effect-free `(vec_len, int_domain)` inference (NEVER emits units or allocates slots)."""
        if expr is True or expr == "#t" or expr is False or expr == "#f":
            return None, 2
        if _as_num(expr) is not None or _is_neg_inf(expr):
            return None, None
        if asm.is_str_lit(expr):
            return None, self.eff_vocab
        if shrdlu._is_sym(expr):
            return None, (None if expr == "'none" else self.out_dim)
        if isinstance(expr, str):
            if local_shapes is not None and expr in local_shapes:
                return local_shapes[expr]
            if expr in env:
                v = env[expr]
                if isinstance(v, LinearStream):
                    vlen = int(v.W.shape[0]) if v.kind == "vec" else None
                    return vlen, v.domain
            return None, None
        if not isinstance(expr, list) or not expr:
            return None, None

        h = expr[0]
        if h == "vec":
            k = len(expr) - 1
            return k, k
        if h == "vec-of" and len(expr) == 3 and isinstance(expr[1], list) and len(expr[1]) == 2:
            c = self._try_static_int(expr[1][1], sints, env, local_shapes)
            return c, c
        if h == "at" and len(expr) == 3:
            return self._static_shape_of(expr[2], env, sints, local_shapes)
        if h in ("attend", "attend~") and len(expr) >= 4:
            return self._static_shape_of(expr[3], env, sints, local_shapes)
        if h in ("real", "int", "prev") and len(expr) >= 2:
            return self._static_shape_of(expr[1], env, sints, local_shapes)
        if h in ("scan", "scan~") and len(expr) >= 3:
            return self._static_shape_of(expr[2], env, sints, local_shapes)
        if h == "scan-group" and len(expr) >= 3:
            grp = expr[1]
            if grp == "s3-mul":
                return None, 6
            if grp == "d4-mul":
                return None, 8
            if isinstance(grp, list) and len(grp) == 2 and grp[0] == "mod+":
                p = self._try_static_int(grp[1], sints, env, local_shapes)
                return None, p
            return self._static_shape_of(expr[2], env, sints, local_shapes)
        if h == "argmax" and len(expr) == 2:
            vl, dm = self._static_shape_of(expr[1], env, sints, local_shapes)
            return None, (vl if vl is not None else dm)
        if h in ("=", "<", "not", "and", "paired?"):
            return None, 2
        if h == "?" and len(expr) >= 3 and isinstance(expr[2], list) and len(expr[2]) >= 2:
            tp = expr[2][1]
            if tp == "bool":
                return None, 2
            if isinstance(tp, list) and len(tp) == 2 and tp[0] == "int":
                c = self._try_static_int(tp[1], sints, env, local_shapes)
                return None, c
            if isinstance(tp, list) and len(tp) == 2 and tp[0] == "vec":
                c = self._try_static_int(tp[1], sints, env, local_shapes)
                return c, c
            return None, None
        if h == "div" and len(expr) == 3:
            _, dm = self._static_shape_of(expr[1], env, sints, local_shapes)
            p = self._try_static_int(expr[2], sints, env, local_shapes)
            if dm is not None and p is not None and p >= 1:
                return None, (dm - 1) // p + 1
            return None, None
        if h == "%" and len(expr) == 3:
            p = self._try_static_int(expr[2], sints, env, local_shapes)
            return None, p
        if h in ("+", "-", "*", "/"):
            if len(expr) == 2:
                if h == "-":
                    return self._static_shape_of(expr[1], env, sints, local_shapes)
                return None, None
            if len(expr) == 3:
                vl1, dm1 = self._static_shape_of(expr[1], env, sints, local_shapes)
                vl2, _ = self._static_shape_of(expr[2], env, sints, local_shapes)
                if vl1 is not None or vl2 is not None:
                    vl = vl1 if vl1 is not None else vl2
                    return vl, vl
                if h == "-" and dm1 is not None:
                    c2 = self._try_static_int(expr[2], sints, env, local_shapes)
                    if c2 is not None and 0 < c2 < dm1 and dm1 - c2 == self.out_dim:
                        return None, dm1 - c2
                return None, None
        if h in ("if", "if~") and len(expr) == 4:
            vl1, dm1 = self._static_shape_of(expr[2], env, sints, local_shapes)
            vl2, dm2 = self._static_shape_of(expr[3], env, sints, local_shapes)
            return (vl1 if vl1 is not None else vl2), (dm1 if dm1 is not None else dm2)
        if h == "ref" and len(expr) >= 3:
            if isinstance(expr[1], str) and expr[1] in env and isinstance(env[expr[1]], CompiledDict):
                dct = env[expr[1]]
                return self._static_shape_of(dct.val_expr, dct.env_snapshot, dct.sints_snapshot)
            if isinstance(expr[1], list) and expr[1][:1] in (["scan-dict"], ["scan-dict~"]) and len(expr[1]) >= 4:
                return self._static_shape_of(expr[1][3], env, sints, local_shapes)
            return None, None
        if h in ("let", "let*") and len(expr) >= 3:
            ls = dict(local_shapes) if local_shapes is not None else {}
            ss = dict(sints)
            if h == "let":
                new_ls: dict[str, tuple[int | None, int | None]] = {}
                new_ss: dict[str, int] = {}
                for b in expr[1]:
                    new_ls[b[0]] = self._static_shape_of(b[1], env, sints, local_shapes)
                    si = self._try_static_int(b[1], sints, env, local_shapes)
                    if si is not None:
                        new_ss[b[0]] = si
                ls.update(new_ls)
                ss.update(new_ss)
            else:
                for b in expr[1]:
                    ls[b[0]] = self._static_shape_of(b[1], env, ss, ls)
                    si = self._try_static_int(b[1], ss, env, ls)
                    if si is not None:
                        ss[b[0]] = si
            return self._static_shape_of(expr[-1], env, ss, ls)
        return None, None

    def _try_static_int(
        self,
        expr: Any,
        sints: dict[str, int],
        env: dict[str, Any],
        local_shapes: dict[str, tuple[int | None, int | None]] | None = None,
    ) -> int | None:
        if isinstance(expr, int) and not isinstance(expr, bool):
            return expr
        if isinstance(expr, float) and math.isfinite(expr) and expr.is_integer():
            return int(expr)
        if isinstance(expr, str) and expr in sints:
            return sints[expr]
        if isinstance(expr, list) and expr:
            h = expr[0]
            if h == "+" and len(expr) == 3:
                a = self._try_static_int(expr[1], sints, env, local_shapes)
                b = self._try_static_int(expr[2], sints, env, local_shapes)
                return None if a is None or b is None else a + b
            if h == "-" and len(expr) == 3:
                a = self._try_static_int(expr[1], sints, env, local_shapes)
                b = self._try_static_int(expr[2], sints, env, local_shapes)
                return None if a is None or b is None else a - b
            if h == "-" and len(expr) == 2:
                a = self._try_static_int(expr[1], sints, env, local_shapes)
                return None if a is None else -a
            if h == "*" and len(expr) == 3:
                a = self._try_static_int(expr[1], sints, env, local_shapes)
                b = self._try_static_int(expr[2], sints, env, local_shapes)
                return None if a is None or b is None else a * b
            if h == "div" and len(expr) == 3:
                a = self._try_static_int(expr[1], sints, env, local_shapes)
                b = self._try_static_int(expr[2], sints, env, local_shapes)
                return None if a is None or b is None or b == 0 else a // b
            if h == "%" and len(expr) == 3:
                a = self._try_static_int(expr[1], sints, env, local_shapes)
                b = self._try_static_int(expr[2], sints, env, local_shapes)
                return None if a is None or b is None or b == 0 else a % b
            if h == "len" and len(expr) == 2:
                vlen, _ = self._static_shape_of(expr[1], env, sints, local_shapes)
                if vlen is not None:
                    return int(vlen)
            if h == "domain" and len(expr) == 2:
                _, dom = self._static_shape_of(expr[1], env, sints, local_shapes)
                if dom is not None:
                    return int(dom)
        return None

    # --- Expression compilation (pure shrdlu v4 core forms) ---
    def _compile_expr(
        self, expr: Any, env: dict[str, Any], sints: dict[str, int], *, is_final: bool = False
    ) -> Any:
        if expr is True or expr == "#t":
            return self._const_stream(1.0, kind="bool", domain=2)
        if expr is False or expr == "#f":
            return self._const_stream(0.0, kind="bool", domain=2)
        if _is_neg_inf(expr):
            return self._const_stream(float("-inf"), kind="real")
        num = _as_num(expr)
        if num is not None:
            k = "int" if isinstance(expr, int) else "real"
            return self._const_stream(num, kind=k)
        if asm.is_str_lit(expr):
            return self._const_stream(float(self._encode_tok_lit(expr)), kind="int", domain=self.eff_vocab)
        if shrdlu._is_sym(expr):
            if expr == "'none":
                none_i = self.prog.none_class_index if self.prog.none_class_index is not None else (self.out_dim - 1)
                return self._const_stream(float(none_i), kind="int", is_none=True)
            if expr in self.label_map:
                return self._const_stream(float(self.label_map[expr]), kind="int", domain=self.out_dim)
            raise CompileError(f"unexpected symbol literal {expr!r}")
        if isinstance(expr, str):
            if expr not in env:
                raise CompileError(f"unbound identifier {expr!r}")
            return env[expr]
        if not isinstance(expr, list) or not expr:
            raise CompileError(f"cannot compile {expr!r}")

        h = expr[0]

        # --- Bindings ---
        if h == "define":
            val = self._compile_expr(expr[2], env, sints)
            env[expr[1]] = val
            si = self._try_static_int(expr[2], sints, env)
            if si is not None:
                sints[expr[1]] = si
            return val

        if h in ("let", "let*"):
            sub_env = dict(env)
            sub_sints = dict(sints)
            if h == "let":
                vals = {b[0]: self._compile_expr(b[1], env, sints) for b in expr[1]}
                for b in expr[1]:
                    si = self._try_static_int(b[1], sints, env)
                    if si is not None:
                        sub_sints[b[0]] = si
                sub_env.update(vals)
            else:
                for b in expr[1]:
                    sub_env[b[0]] = self._compile_expr(b[1], sub_env, sub_sints)
                    si = self._try_static_int(b[1], sub_sints, sub_env)
                    if si is not None:
                        sub_sints[b[0]] = si
            out = None
            for i_b, bdy in enumerate(expr[2:]):
                out = self._compile_expr(bdy, sub_env, sub_sints, is_final=(is_final and i_b == len(expr) - 3))
            return out

        # --- Honest hole `(? (from ...) (type T))` ---
        if h == "?":
            tp = expr[2][1]
            if tp == "real":
                return self._const_stream(0.0, kind="real")
            if tp == "bool":
                return self._const_stream(0.0, kind="bool", domain=2)
            if tp == "int":
                return self._const_stream(0.0, kind="int")
            if isinstance(tp, list) and len(tp) == 2 and tp[0] == "int":
                c = self._try_static_int(tp[1], sints, env) or 1
                return LinearStream(kind="int", W=np.zeros((c, self.d), dtype=np.float64), domain=c)
            if isinstance(tp, list) and len(tp) == 2 and tp[0] == "vec":
                ln = self._try_static_int(tp[1], sints, env)
                if ln is None:
                    raise CompileError(f"hole vec length must be static, got {tp[1]!r}")
                return LinearStream(
                    kind="vec", W=np.zeros((ln, self.d), dtype=np.float64),
                    domain=ln, elem="real", exact_logits=(ln == self.out_dim),
                )
            raise CompileError(f"cannot compile honest hole of type {tp!r}")

        # --- Static intrinsics & casts (0 units) ---
        if h == "len":
            vlen, _ = self._static_shape_of(expr[1], env, sints)
            if vlen is not None:
                return self._const_stream(float(vlen), kind="int")
            v = self._compile_expr(expr[1], env, sints)
            if not isinstance(v, LinearStream):
                raise CompileError("len expects a vec stream")
            return self._const_stream(float(v.W.shape[0]), kind="int")

        if h == "domain":
            _, dom = self._static_shape_of(expr[1], env, sints)
            if dom is not None:
                return self._const_stream(float(dom), kind="int")
            v = self._compile_expr(expr[1], env, sints)
            if not isinstance(v, LinearStream) or v.domain is None:
                raise CompileError("domain expects a discrete int stream with static domain")
            return self._const_stream(float(v.domain), kind="int")

        if h == "real":
            s = self._compile_expr(expr[1], env, sints)
            if not isinstance(s, LinearStream):
                raise CompileError("real expects a stream")
            if s.kind == "vec":
                return LinearStream(
                    kind="vec", W=s.W.copy(), domain=s.domain, elem="real",
                    scalar_w=None if s.scalar_w is None else s.scalar_w.copy(),
                    is_none_w=s.is_none_w, layer_ready=s.layer_ready, sublayer_ready=s.sublayer_ready,
                    lag=s.lag, from_bank0=s.from_bank0, exact_logits=s.exact_logits,
                    is_nonneg=s.is_nonneg, is_nondecreasing=s.is_nondecreasing,
                )
            return LinearStream(
                kind="real", W=s.W.copy(), domain=s.domain,
                scalar_w=None if s.scalar_w is None else s.scalar_w.copy(),
                is_none_w=s.is_none_w, layer_ready=s.layer_ready, sublayer_ready=s.sublayer_ready,
                lag=s.lag, from_bank0=s.from_bank0, lazy_scalar_fn=s.lazy_scalar_fn,
            )

        if h == "int":
            s = self._compile_expr(expr[1], env, sints)
            if not isinstance(s, LinearStream):
                raise CompileError("int expects a stream")
            return LinearStream(
                kind="int", W=s.W.copy(), domain=s.domain,
                scalar_w=None if s.scalar_w is None else s.scalar_w.copy(),
                is_none_w=s.is_none_w, layer_ready=s.layer_ready, sublayer_ready=s.sublayer_ready,
                lag=s.lag, from_bank0=s.from_bank0, lazy_scalar_fn=s.lazy_scalar_fn,
                superposed=s.superposed, code_mat=s.code_mat, code_slots=s.code_slots,
                code_is_binary=s.code_is_binary,
            )

        # --- Local history: `(prev expr [k] [pad])` ---
        if h == "prev":
            k = self._try_static_int(expr[2], sints, env) if len(expr) >= 3 else 1
            if k is None or k < 0:
                raise CompileError(f"prev lag must be non-negative integer, got {expr[2]!r}")
            src = self._compile_expr(expr[1], env, sints)
            pad = self._compile_expr(expr[3], env, sints) if len(expr) == 4 else None
            return self._compile_prev(src, k, pad, env, sints)

        # --- Causal scans ---
        if h in ("scan", "scan~"):
            init_e = expr[3] if len(expr) == 4 else None
            return self._compile_scan(expr[1], expr[2], init_e, env, sints, soft=(h == "scan~"))

        if h in ("scan-dict", "scan-dict~"):
            mode = expr[4].lstrip("'") if len(expr) == 5 else "overwrite"
            return CompiledDict(
                decay_expr=expr[1],
                key_expr=expr[2],
                val_expr=expr[3],
                mode=mode,
                soft=(h == "scan-dict~"),
                env_snapshot=dict(env),
                sints_snapshot=dict(sints),
            )

        if h == "scan-group":
            grp = expr[1]
            elem = self._compile_expr(expr[2], env, sints)
            init_s = self._compile_expr(expr[3], env, sints) if len(expr) == 4 else None
            return self._compile_scan_group(grp, elem, init_s, sints, env)

        # --- Global attention ---
        if h in ("attend", "attend~"):
            jvar = expr[1][0]
            def_e = expr[4] if len(expr) == 5 else None
            return self._compile_attend(
                jvar, expr[2], expr[3], def_e, env, sints, soft=(h == "attend~"), anti=False
            )

        # --- Vectors & indexing ---
        if h == "vec":
            if len(expr) == 1:
                return LinearStream(kind="vec", W=np.zeros((0, self.d), dtype=np.float64), domain=0, elem="real")
            items = [self._compile_expr(e, env, sints) for e in expr[1:]]
            items, common_lag = self._align_lags(items)
            vecs = [self._vec_of(it) for it in items]
            W = np.stack(vecs, axis=0)
            lr, sr = self._join_ready(items)
            kinds = {it.kind for it in items}
            el = "real" if "real" in kinds else ("int" if "int" in kinds else "bool")
            return LinearStream(
                kind="vec", W=W, domain=len(items), elem=el,
                layer_ready=lr, sublayer_ready=sr, lag=common_lag,
                from_bank0=all(it.from_bank0 for it in items),
                exact_logits=(len(items) == self.out_dim and el == "real"),
                vec_items=tuple(items),
            )

        if h == "vec-of":
            return self._compile_vec_of(expr[1][0], expr[1][1], expr[2], env, sints)

        if h == "ref":
            cont_e, key_e = expr[1], expr[2]
            def_e = expr[3] if len(expr) == 4 else None
            # Check `(ref (attend (j) score (at j v_vec)) by)` gated OV fusion!
            if isinstance(cont_e, list) and cont_e[:1] in (["attend"], ["attend~"]) and def_e is None:
                fused = self._try_compile_ref_attend_fused(cont_e, key_e, env, sints)
                if fused is not None:
                    return fused
            cont = self._compile_expr(cont_e, env, sints)
            if isinstance(cont, CompiledDict):
                return self._compile_dict_ref(cont, key_e, def_e, env, sints, is_final=is_final)
            if not isinstance(cont, LinearStream) or cont.kind != "vec":
                raise CompileError(f"ref expects vec or dict, got {type(cont).__name__}")
            ci = self._try_static_int(key_e, sints, env)
            if ci is not None:
                if not (0 <= ci < cont.W.shape[0]):
                    raise CompileError(f"vec index {ci} out of bounds for length {cont.W.shape[0]}")
                return LinearStream(
                    kind=cont.elem or "real",
                    W=cont.W[ci : ci + 1].copy(),
                    layer_ready=cont.layer_ready,
                    sublayer_ready=cont.sublayer_ready,
                    lag=cont.lag,
                    from_bank0=cont.from_bank0,
                )
            key_s = self._materialize_lag(self._compile_expr(key_e, env, sints))
            cont = self._materialize_lag(cont)
            if key_s.W.shape[0] < 2:
                raise CompileError("dynamic vec ref requires discrete key stream")
            l = self._ready_mlp_layer([cont, key_s])
            slot = self._alloc(1)[0]
            Wk = self._mat_of(key_s)
            Wc = self._mat_of(cont)
            K = min(Wk.shape[0], Wc.shape[0])
            for c in range(K):
                self._emit_mul_mlp(l, Wk[c], Wc[c], slot, scale=1.0)
            W_out = np.zeros((1, self.d), dtype=np.float64)
            W_out[0, slot] = 1.0
            return LinearStream(kind=cont.elem or "real", W=W_out, layer_ready=l + 1, sublayer_ready="attn")

        if h == "argmax":
            prev_ah = getattr(self, "_in_argmax_hist", False)
            self._in_argmax_hist = True
            try:
                v = self._compile_expr(expr[1], env, sints)
            finally:
                self._in_argmax_hist = prev_ah
            if not isinstance(v, LinearStream) or v.W.shape[0] < 2:
                raise CompileError("argmax requires a vec stream")
            return LinearStream(
                kind="logits",
                W=v.W.copy(),
                domain=v.W.shape[0],
                layer_ready=v.layer_ready,
                sublayer_ready=v.sublayer_ready,
                lag=v.lag,
                from_bank0=v.from_bank0,
                argmax_src=None if v.tie_break_folded else v,
                tie_break_folded=v.tie_break_folded,
            )

        # --- Arithmetic & folds ---
        if h in ("+", "-"):
            # Anti-pointer detection: `(- (attend (j) (- sc) val [def]))`!
            if (
                h == "-"
                and len(expr) == 2
                and isinstance(expr[1], list)
                and expr[1][:1] in (["attend"], ["attend~"])
                and isinstance(expr[1][2], list)
                and len(expr[1][2]) == 2
                and expr[1][2][0] == "-"
            ):
                att = expr[1]
                def_e = att[4] if len(att) == 5 else None
                return self._compile_attend(
                    att[1][0], att[2][1], att[3], def_e, env, sints,
                    soft=(att[0] == "attend~"), anti=True,
                )

            # 1-arg `(+ v)` vec sum fold (0 units!)
            if h == "+" and len(expr) == 2:
                # Check `(bin x cutpoints)` = `(+ (vec-of (m C) (if (>= x (ref cs m)) 1 0)))`!
                bin_res = self._try_compile_bin_sum(expr[1], env, sints)
                if bin_res is not None:
                    return bin_res
                v = self._compile_expr(expr[1], env, sints)
                if v.W.shape[0] == 0:
                    return self._const_stream(0.0, kind="real")
                w = self._mat_of(v).sum(axis=0)
                return LinearStream(
                    kind="real" if v.elem == "real" else "int",
                    W=w[None, :], layer_ready=v.layer_ready, sublayer_ready=v.sublayer_ready,
                    lag=v.lag, from_bank0=v.from_bank0,
                )

            # Unary negation `(- x)`
            if h == "-" and len(expr) == 2:
                a0 = self._compile_expr(expr[1], env, sints)
                return LinearStream(
                    kind=a0.kind, W=-a0.W.copy(), domain=a0.domain, elem=a0.elem,
                    scalar_w=None if a0.scalar_w is None else -a0.scalar_w.copy(),
                    layer_ready=a0.layer_ready, sublayer_ready=a0.sublayer_ready,
                    lag=a0.lag, from_bank0=a0.from_bank0, exact_logits=a0.exact_logits,
                )

            # Multi-tap bGDN conv folding for linear combos of `(prev x i)`
            if self.prog.arch in ("hybrid", "bgdn") and len(expr) == 3:
                conv_folded = self._try_compile_bgdn_conv_linear(expr, env, sints)
                if conv_folded is not None:
                    return conv_folded

            a = self._compile_expr(expr[1], env, sints)
            b = self._compile_expr(expr[2], env, sints)
            (a, b), common_lag = self._align_lags([a, b])

            # Step-index: `(- (scan 1 1) 1)` re-indexes 1..n -> 0..n-1 AND preserves 0-MLP monotonic clock!
            if h == "-" and a.is_step_index_accum:
                c_off = self._is_const_scalar(b)
                if c_off is not None and abs(c_off - 1.0) < 1e-6:
                    Wp = self._mat_of(a)
                    sw_sub = None
                    if not a.superposed:
                        sw_sub = np.zeros((1, self.d), dtype=np.float64)
                        for ci in range(Wp.shape[0]):
                            sw_sub[0] += float(ci) * Wp[ci]
                    return LinearStream(
                        kind="int", W=Wp.copy(), domain=Wp.shape[0], scalar_w=sw_sub,
                        layer_ready=a.layer_ready, sublayer_ready=a.sublayer_ready,
                        superposed=a.superposed, lag=common_lag,
                        code_mat=a.code_mat, code_slots=a.code_slots, code_is_binary=a.code_is_binary,
                        mono_clock_w=a.mono_clock_w, mono_clock_ready=a.mono_clock_ready,
                        lazy_scalar_fn=a.lazy_scalar_fn,
                    )

            # Discrete offset `(- int_stream c)` -> 0-unit basis slice (e.g. `kv_overwrite`, `kv_overflow`)!
            if h == "-" and a.W.shape[0] >= 2 and a.kind == "int":
                c_off = self._is_const_scalar(b)
                if (
                    c_off is not None
                    and float(c_off).is_integer()
                    and 0 < int(c_off) < a.W.shape[0]
                    and a.W.shape[0] - int(c_off) == self.out_dim
                ):
                    off = int(c_off)
                    W_sub = self._mat_of(a)[off:].copy()
                    sw_sub = None
                    if not a.superposed:
                        sw_sub = np.zeros((1, self.d), dtype=np.float64)
                        for ci in range(W_sub.shape[0]):
                            sw_sub[0] += float(ci) * W_sub[ci]
                    return LinearStream(
                        kind="int", W=W_sub, domain=W_sub.shape[0], scalar_w=sw_sub,
                        layer_ready=a.layer_ready, sublayer_ready=a.sublayer_ready,
                        lag=common_lag, superposed=a.superposed,
                        code_mat=None if a.code_mat is None else a.code_mat[off:].copy(),
                        code_slots=a.code_slots,
                        code_is_binary=a.code_is_binary,
                        from_bank0=a.from_bank0,
                    )

            # Vector / broadcast arithmetic (0 units!)
            lr, sr = self._join_ready([a, b])
            fb0 = a.from_bank0 and b.from_bank0
            if a.kind == "vec" and b.kind == "vec":
                Wa, Wb = self._mat_of(a), self._mat_of(b)
                W = (Wa + Wb) if h == "+" else (Wa - Wb)
                el = "real" if "real" in (a.elem, b.elem) else "int"
                return LinearStream(
                    kind="vec", W=W, domain=W.shape[0], elem=el,
                    layer_ready=lr, sublayer_ready=sr, lag=common_lag, from_bank0=fb0,
                    exact_logits=(a.exact_logits or b.exact_logits),
                )
            if a.kind == "vec" and b.kind != "vec":
                Wa, vb = self._mat_of(a), self._vec_of(b)
                W = (Wa + vb[None, :]) if h == "+" else (Wa - vb[None, :])
                el = "real" if (a.elem == "real" or b.kind == "real") else "int"
                return LinearStream(
                    kind="vec", W=W, domain=W.shape[0], elem=el,
                    layer_ready=lr, sublayer_ready=sr, lag=common_lag, from_bank0=fb0,
                    exact_logits=a.exact_logits,
                )
            if b.kind == "vec" and a.kind != "vec":
                va, Wb = self._vec_of(a), self._mat_of(b)
                W = (va[None, :] + Wb) if h == "+" else (va[None, :] - Wb)
                el = "real" if (b.elem == "real" or a.kind == "real") else "int"
                return LinearStream(
                    kind="vec", W=W, domain=W.shape[0], elem=el,
                    layer_ready=lr, sublayer_ready=sr, lag=common_lag, from_bank0=fb0,
                    exact_logits=b.exact_logits,
                )
            va, vb = self._vec_of(a), self._vec_of(b)
            w = (va + vb) if h == "+" else (va - vb)
            rk = "real" if ("real" in (a.kind, b.kind)) else "int"
            return LinearStream(
                kind=rk, W=w[None, :], layer_ready=lr, sublayer_ready=sr, lag=common_lag, from_bank0=fb0,
            )

        if h == "*":
            # 1-arg `(* v)` vec product fold
            if len(expr) == 2:
                v = self._compile_expr(expr[1], env, sints)
                if v.W.shape[0] == 0:
                    return self._const_stream(1.0, kind="real")
                cur = LinearStream(
                    kind=v.elem or "real", W=v.W[0:1].copy(),
                    layer_ready=v.layer_ready, sublayer_ready=v.sublayer_ready, lag=v.lag,
                )
                for idx_i in range(1, v.W.shape[0]):
                    nxt = LinearStream(
                        kind=v.elem or "real", W=v.W[idx_i : idx_i + 1].copy(),
                        layer_ready=v.layer_ready, sublayer_ready=v.sublayer_ready, lag=v.lag,
                    )
                    cur = self._compile_mul_pair(cur, nxt, None, None, env, sints, is_final=False)
                return cur

            # Fast path for `(vote cond targets w)` = `(* (vec-of (c out) (real (if (in? c targets) 1 0))) (real (if cond w 0)))`!
            vote_res = self._try_compile_vote_mul(expr[1], expr[2], env, sints)
            if vote_res is not None:
                return vote_res

            # Fast path for causal `bTGA` count `(* (attend (j) 0 ...) (+ pos 1))`: fold `(pos+1)/(n+1)` into OV sigmoid gate (0 MLPs!)
            if self.prog.arch == "btga" and self.prog.causal and self.prog.ape and self._pos_logit_w is not None:
                fused_cnt = self._try_compile_causal_len_attend(expr[1], expr[2], env, sints)
                if fused_cnt is not None:
                    return fused_cnt

            a = self._compile_expr(expr[1], env, sints)
            b = self._compile_expr(expr[2], env, sints)
            return self._compile_mul_pair(a, b, expr[1], expr[2], env, sints, is_final=is_final)

        if h == "/":
            a = self._compile_expr(expr[1], env, sints)
            b = self._compile_expr(expr[2], env, sints)
            cb = self._is_const_scalar(b)
            if cb is not None:
                if cb == 0.0:
                    raise CompileError("division by zero")
                return self._scale_stream(a, 1.0 / cb)
            # Dynamic division by discrete positive stream (e.g. `pos + 1`): 1/b is linear in one-hot basis!
            if b.W.shape[0] >= 2 and not b.superposed:
                Wb = self._mat_of(b)
                inv_w = np.zeros(self.d, dtype=np.float64)
                for ci in range(1, Wb.shape[0]):
                    inv_w += (1.0 / float(ci)) * Wb[ci]
                inv_b = LinearStream(
                    kind="real", W=inv_w[None, :],
                    layer_ready=b.layer_ready, sublayer_ready=b.sublayer_ready, lag=b.lag,
                )
                return self._compile_mul_pair(a, inv_b, None, None, env, sints, is_final=is_final)
            raise CompileError("dynamic division requires a constant or discrete positive denominator")

        if h == "div":
            p = self._try_static_int(expr[2], sints, env)
            if p is None or p < 1:
                raise CompileError(f"div requires positive constant integer divisor, got {expr[2]!r}")
            return self._compile_div(expr[1], p, env, sints)

        if h == "%":
            p = self._try_static_int(expr[2], sints, env)
            if p is None or p < 1:
                raise CompileError(f"% requires positive constant integer divisor, got {expr[2]!r}")
            return self._compile_mod(expr[1], p, env, sints)

        if h == "max":
            if len(expr) == 2:
                v = self._materialize_lag(self._compile_expr(expr[1], env, sints))
                L = v.W.shape[0]
                if L == 0:
                    raise CompileError("max of empty vec")
                items = [
                    LinearStream(
                        kind=v.elem or "real", W=v.W[i : i + 1].copy(),
                        layer_ready=v.layer_ready, sublayer_ready=v.sublayer_ready,
                    )
                    for i in range(L)
                ]
                while len(items) > 1:
                    nxt_lvl: list[LinearStream] = []
                    for i in range(0, len(items), 2):
                        if i + 1 < len(items):
                            nxt_lvl.append(self._compile_binary_max(items[i], items[i + 1]))
                        else:
                            nxt_lvl.append(items[i])
                    items = nxt_lvl
                return items[0]
            # Detect `(abs x)` = `(max x (- x))`!
            if (
                isinstance(expr[2], list)
                and len(expr[2]) == 2
                and expr[2][0] == "-"
                and expr[2][1] == expr[1]
            ):
                a = self._materialize_lag(self._compile_expr(expr[1], env, sints))
                l = self._ready_mlp_layer([a])
                slot = self._alloc(1)[0]
                va = self._vec_of(a)
                self._emit_relu_mlp_cal(l, va, slot, scale=1.0)
                self._emit_relu_mlp_cal(l, -va, slot, scale=1.0)
                W = np.zeros((1, self.d), dtype=np.float64)
                W[0, slot] = 1.0
                return LinearStream(kind="real", W=W, layer_ready=l + 1, sublayer_ready="attn")
            a = self._materialize_lag(self._compile_expr(expr[1], env, sints))
            b = self._materialize_lag(self._compile_expr(expr[2], env, sints))
            return self._compile_binary_max(a, b)

        # --- Comparisons & booleans ---
        if h in ("=", "<"):
            # Detect 0-MLP bGDN patterns BEFORE compiling subexpressions!
            # 1. `(prefix-parity pred)` = `(< 0 (scan (if pred -1 1) 0 -1))`
            if h == "<" and _as_num(expr[1]) == 0.0 and isinstance(expr[2], list) and expr[2][:1] == ["scan"]:
                sc = expr[2]
                if (
                    len(sc) == 4
                    and _as_num(sc[2]) == 0.0
                    and _as_num(sc[3]) == -1.0
                    and isinstance(sc[1], list)
                    and len(sc[1]) == 4
                    and sc[1][0] == "if"
                    and _as_num(sc[1][2]) == -1.0
                    and _as_num(sc[1][3]) == 1.0
                ):
                    pred_s = self._compile_expr(sc[1][1], env, sints)
                    return self._compile_prefix_parity(pred_s)
                # 2. `(prefix-any? pred)` = `(< 0 (scan 1 (if pred 1 0)))` -> 0-MLP bGDN output_norm or causal bTGA!
                if (
                    len(sc) == 3
                    and _as_num(sc[1]) == 1.0
                    and isinstance(sc[2], list)
                    and len(sc[2]) == 4
                    and sc[2][0] == "if"
                    and _as_num(sc[2][2]) == 1.0
                    and _as_num(sc[2][3]) == 0.0
                ):
                    pred_e = sc[2][1]
                    if is_final or getattr(self, "_in_cond_early_pred", False):
                        direct = self._try_compile_prefix_any_lt_btga(pred_e, env, sints)
                        if direct is not None:
                            return direct
                    pred_s = self._compile_expr(pred_e, env, sints)
                    return self._compile_prefix_any(pred_s)
            return self._compile_cmp(h, expr[1], expr[2], env, sints, is_final=is_final)

        if h in ("=~", "<~"):
            a = self._materialize_lag(self._compile_expr(expr[1], env, sints))
            b = self._materialize_lag(self._compile_expr(expr[2], env, sints))
            w_s = self._compile_expr(expr[3], env, sints) if len(expr) == 4 else self._const_stream(1.0)
            cw = self._is_const_scalar(w_s)
            if cw is None or cw <= 0:
                raise CompileError(f"{h} requires positive constant width w")
            va, vb = self._vec_of(a), self._vec_of(b)
            if h == "<~":
                # 1 constant-v OV sigmoid unit: sigmoid((b - a) / w) — 0 MLPs on ALL architectures!
                l_a = self._ready_attn_layer([a, b], "btga" if self.prog.arch == "btga" else "bgdn")
                slot = self._alloc(1)[0]
                self._emit_const_v_ov_sigmoid(l_a, (vb - va) / cw, slot, sharp=1.0)
                W = np.zeros((1, self.d), dtype=np.float64)
                W[0, slot] = 1.0
                return LinearStream(kind="real", W=W, layer_ready=l_a, sublayer_ready="mlp")
            # `=~`: exp(-((a - b)/w)^2) ≈ 4 * σ(k*z) * (1 - σ(k*z)) with k = 1.72 (max error < 0.035!)
            l_a = self._ready_attn_layer([a, b], "btga" if self.prog.arch == "btga" else "bgdn")
            s_slot = self._alloc(1)[0]
            self._emit_const_v_ov_sigmoid(l_a, (va - vb) / cw, s_slot, sharp=1.72)
            sv = np.zeros(self.d, dtype=np.float64)
            sv[s_slot] = 1.0
            out_slot = self._alloc(1)[0]
            self._emit_mul_mlp(l_a, 4.0 * sv, self._anchor(1.0) - sv, out_slot, scale=1.0)
            W = np.zeros((1, self.d), dtype=np.float64)
            W[0, out_slot] = 1.0
            return LinearStream(kind="real", W=W, layer_ready=l_a + 1, sublayer_ready="attn")

        if h == "paired?":
            ks_v = self._eval_const_int_vec(expr[1], env, sints)
            vs_v = self._eval_const_int_vec(expr[2], env, sints)
            a = self._materialize_lag(self._compile_expr(expr[3], env, sints))
            b = self._materialize_lag(self._compile_expr(expr[4], env, sints))
            if a.W.shape[0] < 2 or b.W.shape[0] < 2:
                raise CompileError("local paired? requires discrete int streams")
            l = self._ready_mlp_layer([a, b])
            slot = self._alloc(1)[0]
            Wa, Wb = self._mat_of(a), self._mat_of(b)
            for km, vm in zip(ks_v, vs_v):
                if 0 <= km < Wa.shape[0] and 0 <= vm < Wb.shape[0]:
                    self._emit_mul_mlp(l, Wa[km], Wb[vm], slot, scale=1.0)
            W = np.zeros((1, self.d), dtype=np.float64)
            W[0, slot] = 1.0
            return LinearStream(kind="bool", W=W, domain=2, layer_ready=l + 1, sublayer_ready="attn")

        if h == "not":
            # Detect `(or ...)` expanded from `(not (and (not a) (not b)))` or `(in? x vals)`!
            or_res = self._try_compile_not_and_or(expr[1], env, sints)
            if or_res is not None:
                return or_res
            a = self._compile_expr(expr[1], env, sints)
            ca = self._is_const_scalar(a)
            if ca is not None:
                return self._const_stream(0.0 if ca > 0.5 else 1.0, kind="bool", domain=2)
            w = self._anchor(1.0) - self._vec_of(a)
            return LinearStream(
                kind="bool", W=w[None, :], domain=2,
                layer_ready=a.layer_ready, sublayer_ready=a.sublayer_ready,
                lag=a.lag, from_bank0=a.from_bank0,
            )

        if h == "and":
            return self._compile_and(expr[1:], env, sints)

        # --- Control: `if` / `if~` ---
        if h == "if":
            # Detect multi-branch nested `if` (from expanded `cond` / `case`!) returning constant classes
            cond_res = self._try_compile_nested_if_classes(expr, env, sints)
            if cond_res is not None:
                return cond_res
            c = self._compile_expr(expr[1], env, sints)
            cc = self._is_const_scalar(c)
            if cc is not None:
                return self._compile_expr(expr[2] if cc > 0.5 else expr[3], env, sints, is_final=is_final)
            t_s = self._compile_expr(expr[2], env, sints)
            f_s = self._compile_expr(expr[3], env, sints)
            return self._compile_if(c, t_s, f_s, is_final=is_final)

        if h == "if~":
            g = self._compile_expr(expr[1], env, sints)
            a = self._compile_expr(expr[2], env, sints)
            b = self._compile_expr(expr[3], env, sints)
            cg = self._is_const_scalar(g)
            if cg is not None:
                g_c = max(0.0, min(1.0, cg))
                (a, b), common_lag = self._align_lags([a, b])
                lr, sr = self._join_ready([a, b])
                if a.kind == "vec" and b.kind == "vec":
                    W = g_c * self._mat_of(a) + (1.0 - g_c) * self._mat_of(b)
                    return LinearStream(
                        kind="vec", W=W, domain=W.shape[0], elem="real",
                        layer_ready=lr, sublayer_ready=sr, lag=common_lag,
                    )
                w = g_c * self._vec_of(a) + (1.0 - g_c) * self._vec_of(b)
                return LinearStream(kind="real", W=w[None, :], layer_ready=lr, sublayer_ready=sr, lag=common_lag)
            return self._compile_if(g, a, b, is_final=is_final, soft=True)

        raise CompileError(f"unsupported shrdlu v4 form in compiler: {h!r}")

    # --- Helpers for pattern-matched v4 macros ---
    def _eval_const_int_vec(self, expr: Any, env: dict[str, Any], sints: dict[str, int]) -> list[int]:
        if isinstance(expr, list) and expr[:1] == ["vec"]:
            out = []
            for e in expr[1:]:
                if asm.is_str_lit(e):
                    out.append(self._encode_tok_lit(e))
                else:
                    v = self._try_static_int(e, sints, env)
                    if v is None:
                        raise CompileError(f"expected constant integer in vec, got {e!r}")
                    out.append(v)
            return out
        raise CompileError(f"expected constant (vec ...) literal, got {expr!r}")

    def _compile_vec_of(
        self, ivar: str, bound_e: Any, body: Any, env: dict[str, Any], sints: dict[str, int]
    ) -> LinearStream:
        C = self._try_static_int(bound_e, sints, env)
        if C is None or C < 0:
            raise CompileError(f"vec-of bound must be non-negative compile-time integer, got {bound_e!r}")
        if C == 0:
            return LinearStream(kind="vec", W=np.zeros((0, self.d), dtype=np.float64), domain=0, elem="real")

        # Fast path 1: `(one-hot tok C)` = `(vec-of (c C) (real (if (= c tok) 1 0)))` (0 units!)
        inner = body[1] if (isinstance(body, list) and len(body) == 2 and body[0] == "real") else body
        if (
            isinstance(inner, list)
            and len(inner) == 4
            and inner[0] == "if"
            and _as_num(inner[2]) == 1.0
            and _as_num(inner[3]) == 0.0
            and isinstance(inner[1], list)
            and len(inner[1]) == 3
            and inner[1][0] == "="
        ):
            eq_a, eq_b = inner[1][1], inner[1][2]
            other = eq_b if (eq_a == ivar and not _mentions_var(eq_b, ivar)) else (
                eq_a if (eq_b == ivar and not _mentions_var(eq_a, ivar)) else None
            )
            if other is not None:
                tok_s = self._compile_expr(other, env, sints)
                if tok_s.W.shape[0] >= 2 and not tok_s.superposed:
                    Wt = self._mat_of(tok_s)
                    W_oh = np.zeros((C, self.d), dtype=np.float64)
                    if tok_s.active_indices is not None:
                        for row_i, cls_id in enumerate(tok_s.active_indices):
                            if 0 <= cls_id < C:
                                W_oh[cls_id] = Wt[row_i]
                    else:
                        K = min(C, Wt.shape[0])
                        W_oh[:K] = Wt[:K]
                    return LinearStream(
                        kind="vec", W=W_oh, domain=C, elem="real",
                        layer_ready=tok_s.layer_ready, sublayer_ready=tok_s.sublayer_ready,
                        lag=tok_s.lag, from_bank0=tok_s.from_bank0,
                        exact_logits=(C == self.out_dim), is_nonneg=True,
                    )
                if self._is_const_none(tok_s):
                    return LinearStream(
                        kind="vec", W=np.zeros((C, self.d), dtype=np.float64), domain=C, elem="real",
                        exact_logits=(C == self.out_dim),
                    )
                # Constant token ID
                ct = self._is_const_scalar(tok_s)
                if ct is not None and float(ct).is_integer():
                    W_oh = np.zeros((C, self.d), dtype=np.float64)
                    if 0 <= int(ct) < C:
                        W_oh[int(ct)] = self._anchor(1.0)
                    return LinearStream(
                        kind="vec", W=W_oh, domain=C, elem="real",
                        from_bank0=True, exact_logits=(C == self.out_dim),
                    )

        # Fast path 2: `(cumsum v)` = `(vec-of (i (len v)) (+ (vec-of (k (+ i 1)) (ref v k))))` (0 units!)
        if (
            isinstance(body, list)
            and len(body) == 2
            and body[0] == "+"
            and isinstance(body[1], list)
            and len(body[1]) == 3
            and body[1][0] == "vec-of"
        ):
            kvar, kbound = body[1][1]
            kbody = body[1][2]
            if (
                kbound == ["+", ivar, 1]
                and isinstance(kbody, list)
                and len(kbody) == 3
                and kbody[0] == "ref"
                and kbody[2] == kvar
                and isinstance(bound_e, list)
                and bound_e == ["len", kbody[1]]
            ):
                v = self._compile_expr(kbody[1], env, sints)
                W_c = np.cumsum(self._mat_of(v), axis=0)
                return LinearStream(
                    kind="vec", W=W_c, domain=W_c.shape[0], elem=v.elem or "real",
                    layer_ready=v.layer_ready, sublayer_ready=v.sublayer_ready,
                    lag=v.lag, from_bank0=v.from_bank0,
                    is_nonneg=v.is_nonneg, is_nondecreasing=v.is_nonneg,
                )

        # General static unroll `i = 0..C-1`
        items: list[LinearStream] = []
        for ci in range(C):
            loc_env = dict(env)
            loc_env[ivar] = self._const_stream(float(ci), kind="int", domain=C)
            loc_sints = dict(sints)
            loc_sints[ivar] = ci
            items.append(self._compile_expr(body, loc_env, loc_sints))
        items, common_lag = self._align_lags(items)
        W = np.stack([self._vec_of(it) for it in items], axis=0)
        lr, sr = self._join_ready(items)
        kinds = {it.kind for it in items}
        el = "real" if "real" in kinds else ("int" if "int" in kinds else "bool")
        return LinearStream(
            kind="vec", W=W, domain=C, elem=el,
            layer_ready=lr, sublayer_ready=sr, lag=common_lag,
            from_bank0=all(it.from_bank0 for it in items),
            exact_logits=(C == self.out_dim and el == "real"),
        )

    def _try_compile_vote_mul(
        self, a_e: Any, b_e: Any, env: dict[str, Any], sints: dict[str, int]
    ) -> LinearStream | None:
        """0-unit sparse lowering for expanded `(vote cond targets [w])`!"""
        # Pattern: (* (vec-of (c out) (real (if <in? c targets> 1 0))) (real (if cond w 0)))
        if not (isinstance(a_e, list) and len(a_e) == 3 and a_e[0] == "vec-of"):
            return None
        cvar, bound = a_e[1]
        C = self._try_static_int(bound, sints, env)
        if C is None:
            return None
        body = a_e[2]
        if isinstance(body, list) and len(body) == 2 and body[0] == "real":
            body = body[1]
        if not (
            isinstance(body, list)
            and len(body) == 4
            and body[0] == "if"
            and _as_num(body[2]) == 1.0
            and _as_num(body[3]) == 0.0
        ):
            return None
        tgt_expr = self._match_expanded_in_set(body[1], cvar)
        if tgt_expr is None:
            return None
        targets = self._eval_const_int_vec(tgt_expr, env, sints)
        w_s = self._compile_expr(b_e, env, sints)
        vw = self._vec_of(w_s)
        W = np.zeros((C, self.d), dtype=np.float64)
        for t_id in set(targets):
            if 0 <= t_id < C:
                W[t_id] = vw
        return LinearStream(
            kind="vec", W=W, domain=C, elem="real",
            layer_ready=w_s.layer_ready, sublayer_ready=w_s.sublayer_ready,
            lag=w_s.lag, from_bank0=w_s.from_bank0, exact_logits=(C == self.out_dim),
        )

    def _match_expanded_in_set(self, cond: Any, ivar: str) -> Any | None:
        """Recognize expanded `(in? ivar targets)`."""
        if not (isinstance(cond, list) and len(cond) == 2 and cond[0] == "not"):
            return None
        inner = cond[1]
        if not (isinstance(inner, list) and len(inner) == 2 and inner[0] == "and"):
            return None
        vo = inner[1]
        if not (isinstance(vo, list) and len(vo) == 3 and vo[0] == "vec-of"):
            return None
        bound = vo[1][1]
        if isinstance(bound, list) and len(bound) == 2 and bound[0] == "len":
            arr = bound[1]
            if isinstance(arr, list) and len(arr) == 3 and arr[0] == "vec-of":
                iv2, b2 = arr[1]
                body2 = arr[2]
                if (
                    isinstance(b2, list)
                    and len(b2) == 2
                    and b2[0] == "len"
                    and isinstance(body2, list)
                    and len(body2) == 3
                    and body2[0] == "="
                    and body2[1] == ivar
                    and body2[2] == ["ref", b2[1], iv2]
                ):
                    return b2[1]
        return None

    def _try_compile_bin_sum(
        self, vo_expr: Any, env: dict[str, Any], sints: dict[str, int]
    ) -> LinearStream | None:
        """Recognize `(bin x cutpoints)` = `(+ (vec-of (m (len cs)) (if (>= x (ref cs m)) 1 0)))`."""
        if not (isinstance(vo_expr, list) and len(vo_expr) == 3 and vo_expr[0] == "vec-of"):
            return None
        mvar, bound = vo_expr[1]
        body = vo_expr[2]
        if not (isinstance(bound, list) and len(bound) == 2 and bound[0] == "len"):
            return None
        if not (
            isinstance(body, list)
            and len(body) == 4
            and body[0] == "if"
            and _as_num(body[2]) == 1.0
            and _as_num(body[3]) == 0.0
        ):
            return None
        # Check `(>= x (ref cs m))` = `(and (vec (not (= x 'none)) (not (= (ref cs m) 'none)) (not (< x (ref cs m)))))`
        ge = body[1]
        x_e = None
        if (
            isinstance(ge, list)
            and len(ge) == 2
            and ge[0] == "and"
            and isinstance(ge[1], list)
            and len(ge[1]) == 4
            and ge[1][0] == "vec"
            and isinstance(ge[1][3], list)
            and len(ge[1][3]) == 2
            and ge[1][3][0] == "not"
            and isinstance(ge[1][3][1], list)
            and len(ge[1][3][1]) == 3
            and ge[1][3][1][0] == "<"
            and ge[1][3][1][2] == ["ref", bound[1], mvar]
        ):
            x_e = ge[1][3][1][1]
        if x_e is None:
            return None
        x_s = self._materialize_lag(self._compile_expr(x_e, env, sints))
        cs_s = self._materialize_lag(self._compile_expr(bound[1], env, sints))
        M = cs_s.W.shape[0]
        cuts = [
            LinearStream(
                kind="real", W=cs_s.W[m : m + 1].copy(),
                layer_ready=cs_s.layer_ready, sublayer_ready=cs_s.sublayer_ready,
            )
            for m in range(M)
        ]
        c_vals = [self._is_const_scalar(c) for c in cuts]
        vx = self._vec_of(x_s)

        def _materialize_bin() -> LinearStream:
            # For `sort`: `(bin pos (* (cdf in) n))` where `pos` is discrete `0..n-1` and `cs[m]` are integers `0..n`:
            # `pos >= cs[m]` is equivalent to `pos - cs[m] + 0.5 > 0` (exact midpoint margin = 0.5!)!
            # Skip trivial constant cutpoints `cs[m] >= x_domain` (e.g. `cdf[V-1] * n == n` is always > `pos`!)
            l_b = self._ready_mlp_layer([x_s, cs_s])
            slot_b = self._alloc(1)[0]
            vx_b = self._vec_of(x_s)
            W_cs = self._mat_of(cs_s)
            const_hits = 0.0
            for m in range(M):
                if x_s.kind == "int" and x_s.domain is not None and c_vals[m] is not None:
                    if float(c_vals[m]) >= float(x_s.domain) - 1e-6:
                        continue
                    if float(c_vals[m]) <= 1e-6:
                        const_hits += 1.0
                        continue
                bias_m = 0.5 if x_s.kind == "int" else 0.0
                self._emit_step_mlp_cal(l_b, vx_b - W_cs[m] + self._anchor(bias_m), slot_b, scale=1.0, delta=0.15)
            W_b = np.zeros((1, self.d), dtype=np.float64)
            W_b[0, slot_b] = 1.0
            if const_hits > 0.0:
                W_b[0] += self._anchor(const_hits)
            return LinearStream(kind="int", W=W_b, domain=M + 1, layer_ready=l_b + 1, sublayer_ready="attn")

        # 0-MLP concave piecewise-linear readout for constant OR dynamic non-decreasing cutpoints!
        # For `c_0 <= c_1 <= ... <= c_{M-1}`:
        #   `logit_k = k * x - sum_{m < k} (c_m - 0.5 * is_int(x))`
        # has first difference `x - c_k + 0.5 * is_int(x)`, strictly concave in `k` with exact margin >= 0.5!
        is_const_inc = bool(
            cuts
            and all(cv is not None for cv in c_vals)
            and all(
                float(c_vals[i]) <= float(c_vals[i + 1]) + (0.0 if x_s.kind == "int" else -1e-12)
                for i in range(len(c_vals) - 1)
            )
        )
        if cuts and (is_const_inc or cs_s.is_nondecreasing):
            # Drop unreachable trailing constant cutpoints `cs[m] >= x_s.domain` (e.g. `cdf[V-1] * n == n` in `sort`)
            eff_M = M
            if x_s.kind == "int" and x_s.domain is not None:
                while eff_M > 0 and c_vals[eff_M - 1] is not None and float(c_vals[eff_M - 1]) >= float(x_s.domain) - 1e-6:
                    eff_M -= 1
            W_cs = self._mat_of(cs_s)
            shift = 0.5 if x_s.kind == "int" else 0.0
            K_b = eff_M + 1
            W_lg = np.zeros((K_b, self.d), dtype=np.float64)
            pref = np.zeros(self.d, dtype=np.float64)
            for k_i in range(K_b):
                if k_i > 0:
                    pref = pref + (W_cs[k_i - 1] - self._anchor(shift))
                W_lg[k_i] = float(k_i) * vx - pref
            lr_b, sr_b = self._join_ready([x_s, cs_s])
            return LinearStream(
                kind="logits", W=W_lg, domain=K_b,
                layer_ready=lr_b, sublayer_ready=sr_b,
                lazy_scalar_fn=_materialize_bin,
            )
        return _materialize_bin()

    # --- Multiplication (`*`), including 1-unit collinear `(* x x)` & 1-unit `W_U`-null-space `ρ`-modulation ---
    def _compile_mul_pair(
        self,
        a: LinearStream,
        b: LinearStream,
        a_expr: Any | None,
        b_expr: Any | None,
        env: dict[str, Any],
        sints: dict[str, int],
        *,
        is_final: bool,
    ) -> LinearStream:
        ca = self._is_const_scalar(a)
        cb = self._is_const_scalar(b)
        if ca is not None:
            return self._scale_stream(b, ca)
        if cb is not None:
            return self._scale_stream(a, cb)

        # 1-unit `W_U`-null-space `ρ`-modulation for `(* scores conf)` at final readout!
        # Recognizes `scores` (`vec` of length `out`) * `conf` (2-valued `(if cond c1 c2)` with `0 < c_lo < c_hi`)!
        if is_final:
            for vec_s, sc_s, sc_e in ((a, b, b_expr), (b, a, a_expr)):
                if vec_s.kind == "vec" and vec_s.W.shape[0] == self.out_dim and sc_s.kind != "vec":
                    rho_res = self._try_compile_rho_scale(vec_s, sc_s, sc_e, env, sints)
                    if rho_res is not None:
                        return rho_res

        a = self._materialize_lag(a)
        b = self._materialize_lag(b)

        # Elementwise `vec * vec` or `vec * scalar`
        if a.kind == "vec" and b.kind == "vec":
            l = self._ready_mlp_layer([a, b])
            L = a.W.shape[0]
            slots = self._alloc(L)
            Wa, Wb = self._mat_of(a), self._mat_of(b)
            W_out = np.zeros((L, self.d), dtype=np.float64)
            for i in range(L):
                self._emit_mul_mlp(l, Wa[i], Wb[i], slots[i], scale=1.0)
                W_out[i, slots[i]] = 1.0
            el = "real" if "real" in (a.elem, b.elem) else "int"
            return LinearStream(
                kind="vec", W=W_out, domain=L, elem=el, layer_ready=l + 1, sublayer_ready="attn",
                exact_logits=(a.exact_logits or b.exact_logits),
            )
        if a.kind == "vec" or b.kind == "vec":
            vec_s, sc_s = (a, b) if a.kind == "vec" else (b, a)
            l = self._ready_mlp_layer([vec_s, sc_s])
            L = vec_s.W.shape[0]
            slots = self._alloc(L)
            Wv, vs = self._mat_of(vec_s), self._vec_of(sc_s)
            W_out = np.zeros((L, self.d), dtype=np.float64)
            for i in range(L):
                self._emit_mul_mlp(l, Wv[i], vs, slots[i], scale=1.0)
                W_out[i, slots[i]] = 1.0
            el = "real" if (vec_s.elem == "real" or sc_s.kind == "real") else "int"
            return LinearStream(
                kind="vec", W=W_out, domain=L, elem=el, layer_ready=l + 1, sublayer_ready="attn",
                exact_logits=vec_s.exact_logits,
            )

        # Scalar * Scalar: exact 2-unit SwiGLU (`SiLU(a)*b + SiLU(-a)*(-b) == a*b`, zero `c^2` cancellation!)
        l = self._ready_mlp_layer([a, b])
        va, vb = self._vec_of(a), self._vec_of(b)
        slot = self._alloc(1)[0]
        self._emit_mul_mlp(l, va, vb, slot, scale=1.0)
        W = np.zeros((1, self.d), dtype=np.float64)
        W[0, slot] = 1.0
        rk = "real" if "real" in (a.kind, b.kind) else "int"
        return LinearStream(kind=rk, W=W, layer_ready=l + 1, sublayer_ready="attn")

    def _try_compile_rho_scale(
        self,
        scores: LinearStream,
        conf: LinearStream,
        conf_expr: Any | None,
        env: dict[str, Any],
        sints: dict[str, int],
    ) -> LinearStream | None:
        """1-unit `W_U`-null-space `ρ`-modulation for `(* scores (if cond c_lo c_hi))` (0 < c_lo < c_hi)!"""
        # Unwrap `(real ...)` if present
        ce = conf_expr
        if isinstance(ce, list) and len(ce) == 2 and ce[0] == "real":
            ce = ce[1]
        if not (isinstance(ce, list) and len(ce) == 4 and ce[0] == "if"):
            return None
        c1, c2 = _as_num(ce[2]), _as_num(ce[3])
        if c1 is None or c2 is None or min(c1, c2) <= 0.0 or abs(c1 - c2) < 1e-9:
            return None
        cond_s = self._materialize_lag(self._compile_expr(ce[1], env, sints))
        scores = self._materialize_lag(scores)
        if c1 < c2:
            c_lo, c_hi = c1, c2
            trig_vec = self._vec_of(cond_s)
        else:
            c_lo, c_hi = c2, c1
            trig_vec = self._anchor(1.0) - self._vec_of(cond_s)
        # Writing `factor * ||r_out||` into a W_U-null-space slot scales final logits by `c_lo / c_hi`!
        factor = math.sqrt(max(0.0, (c_hi / c_lo) ** 2 - 1.0))
        l = self._ready_mlp_layer([scores, cond_s])
        ns_slot = self._alloc(1)[0]
        self._null_temp_slots.add(ns_slot)
        # 1 SwiGLU unit: SiLU(G * trig) * anchor / G -> 1.0 when trig=1, 0.0 when trig=0;
        # `_finalize` scales down-projection by exact `factor * sqrt(r_sq_out)`!
        m_idx = self._emit_relu_mlp_cal(l, _pad_vec(trig_vec, self.d), ns_slot, scale=1.0)
        self._rho_scale_mlps.append((l, m_idx, factor))
        return LinearStream(
            kind="vec",
            W=self._mat_of(scores) * c_hi,
            domain=scores.domain,
            elem="real",
            layer_ready=l + 1,
            sublayer_ready="attn",
            exact_logits=True,
        )

    def _compile_binary_max(self, a: LinearStream, b: LinearStream) -> LinearStream:
        l = self._ready_mlp_layer([a, b])
        slot = self._alloc(1)[0]
        va, vb = self._vec_of(a), self._vec_of(b)
        self._emit_relu_mlp_cal(l, vb - va, slot, scale=1.0)
        w = _pad_vec(va, self.d).copy()
        w[slot] += 1.0
        rk = "real" if "real" in (a.kind, b.kind) else "int"
        return LinearStream(kind=rk, W=w[None, :], layer_ready=l + 1, sublayer_ready="attn")

    # --- Integer division & modulo ---
    def _compile_div(self, a_expr: Any, p: int, env: dict[str, Any], sints: dict[str, int]) -> LinearStream:
        sa = self._compile_expr(a_expr, env, sints)
        ca = self._is_const_scalar(sa)
        if ca is not None:
            return self._const_stream(float(int(round(ca)) // p), kind="int")
        if sa.W.shape[0] >= 2 and not sa.superposed:
            # 0-unit quotient grouping on discrete basis!
            Wa = self._mat_of(sa)
            K = Wa.shape[0]
            Q = (K - 1) // p + 1
            W_out = np.zeros((Q, self.d), dtype=np.float64)
            for c in range(K):
                W_out[c // p] += Wa[c]
            sw = np.sum(W_out * np.arange(Q, dtype=np.float64)[:, None], axis=0, keepdims=True)
            return LinearStream(
                kind="int", W=W_out, domain=Q, scalar_w=sw,
                layer_ready=sa.layer_ready, sublayer_ready=sa.sublayer_ready,
                lag=sa.lag, from_bank0=sa.from_bank0,
            )
        # General bounded non-negative integer scalar `a ∈ [0, n]`
        sa = self._materialize_lag(sa)
        l = self._ready_mlp_layer([sa])
        slot = self._alloc(1)[0]
        va = self._vec_of(sa)
        hi = max(self.prog.n, self.out_dim, p * 4)
        for k in range(p, hi + 1, p):
            self._emit_step_mlp_cal(l, va - self._anchor(k - 0.5), slot, scale=1.0, delta=0.2)
        W = np.zeros((1, self.d), dtype=np.float64)
        W[0, slot] = 1.0
        return LinearStream(kind="int", W=W, layer_ready=l + 1, sublayer_ready="attn")

    def _try_compile_causal_len_attend(
        self, a_e: Any, b_e: Any, env: dict[str, Any], sints: dict[str, int]
    ) -> LinearStream | None:
        """Fold `(pos + 1) / (n + 1)` directly into causal `bTGA` OV sigmoid gate via `logit((pos+1)/(n+1))`
        so `(count-of in)` / `(count pred)` on causal `bTGA` uses 0 MLPs (`count_prev: 2 -> 0 MLPs`)!"""
        def _is_p1(x: Any) -> bool:
            return isinstance(x, list) and len(x) == 3 and x[0] == "+" and (
                (x[1] == "pos" and _as_num(x[2]) == 1.0) or (x[2] == "pos" and _as_num(x[1]) == 1.0)
            )
        att_e = None
        if _is_p1(b_e) and isinstance(a_e, list) and len(a_e) == 4 and a_e[0] == "attend" and _as_num(a_e[2]) == 0.0:
            att_e = a_e
        elif _is_p1(a_e) and isinstance(b_e, list) and len(b_e) == 4 and b_e[0] == "attend" and _as_num(b_e[2]) == 0.0:
            att_e = b_e
        if att_e is None or self._pos_logit_w is None:
            return None
        jvar = att_e[1][0]
        val_e = att_e[3]
        if isinstance(val_e, list) and len(val_e) == 2 and val_e[0] == "real":
            val_e = val_e[1]
        pos_lw = _pad_vec(self._pos_logit_w, self.d)
        scale_n1 = float(self.prog.n + 1)

        # Case 1: `(if (= q (at j k)) 1 0)` (`count-of`)
        if (
            isinstance(val_e, list)
            and len(val_e) == 4
            and val_e[0] == "if"
            and _as_num(val_e[2]) == 1.0
            and _as_num(val_e[3]) == 0.0
            and isinstance(val_e[1], list)
            and len(val_e[1]) == 3
            and val_e[1][0] == "="
        ):
            eq_a, eq_b = val_e[1][1], val_e[1][2]
            qa_has, qb_has = self._has_at_j(eq_a, jvar), self._has_at_j(eq_b, jvar)
            if qa_has != qb_has:
                q_e, k_raw = (eq_b, eq_a) if qa_has else (eq_a, eq_b)
                k_e = self._strip_at_j(k_raw, jvar)
                if k_e is not None:
                    q_s = self._materialize_lag(self._compile_expr(q_e, env, sints))
                    k_s = self._materialize_lag(self._compile_expr(k_e, env, sints))
                    if q_s.W.shape[0] >= 2 and k_s.W.shape[0] >= 2 and not q_s.superposed and not k_s.superposed:
                        l = self._ready_attn_layer([q_s, k_s], "btga")
                        hd = _HeadSpec(mixer="btga")
                        C = min(q_s.W.shape[0], k_s.W.shape[0])
                        Wq, Wk = self._mat_of(q_s), self._mat_of(k_s)
                        out_slot = self._alloc(1)[0]
                        pos_lw_p = _pad_vec(pos_lw, self.d)
                        w_wr = np.zeros(self.d, dtype=np.float64); w_wr[out_slot] = scale_n1
                        for c in range(C):
                            # When q==c: g_c = pos_logit(t) -> sigmoid = (t+1)/(n+1); else g_c <= -18 -> sigmoid ≈ 0!
                            g_c = 24.0 * (_pad_vec(Wq[c], self.d) - self._anchor(1.0)) + pos_lw_p
                            self._emit_ov_tagged(hd, g_c, _pad_vec(Wk[c], self.d), w_wr, rho_pow=1)
                        self.layers[l].heads.append(hd)
                        self._int_margin_slots.add(out_slot)
                        W_out = np.zeros((1, self.d), dtype=np.float64); W_out[0, out_slot] = 1.0
                        return LinearStream(kind="real", W=W_out, layer_ready=l, sublayer_ready="mlp")

        # Case 2: pure key-side scalar `(at j v)` (`count` / `sum`)
        k_val_e = self._strip_at_j(val_e, jvar)
        if k_val_e is not None:
            v_s = self._materialize_lag(self._compile_expr(k_val_e, env, sints))
            if v_s.W.shape[0] == 1:
                l = self._ready_attn_layer([v_s], "btga")
                hd = _HeadSpec(mixer="btga")
                out_slot = self._alloc(1)[0]
                pos_lw_p = _pad_vec(pos_lw, self.d)
                w_wr = np.zeros(self.d, dtype=np.float64); w_wr[out_slot] = scale_n1
                self._emit_ov_tagged(hd, pos_lw_p, _pad_vec(self._vec_of(v_s), self.d), w_wr, rho_pow=1)
                self.layers[l].heads.append(hd)
                self._int_margin_slots.add(out_slot)
                W_out = np.zeros((1, self.d), dtype=np.float64); W_out[0, out_slot] = 1.0
                return LinearStream(kind="real", W=W_out, layer_ready=l, sublayer_ready="mlp")
        return None

    def _compile_mod(self, a_expr: Any, p: int, env: dict[str, Any], sints: dict[str, int]) -> LinearStream:
        # 1. Single-harmonic `k = 1` Fourier circle + 6-MLP exact Karatsuba for `(% (+ a b) p)`!
        if isinstance(a_expr, list) and len(a_expr) == 3 and a_expr[0] == "+":
            sa = self._compile_expr(a_expr[1], env, sints)
            sb = self._compile_expr(a_expr[2], env, sints)
            sa = self._materialize_lag(sa)
            sb = self._materialize_lag(sb)
            can_fourier_a = (sa.fourier_p == p and sa.fourier_slots is not None) or (sa.W.shape[0] == p and not sa.superposed)
            can_fourier_b = (sb.fourier_p == p and sb.fourier_slots is not None) or (sb.W.shape[0] == p and not sb.superposed)
            if can_fourier_a and can_fourier_b:
                l = self._ready_mlp_layer([sa, sb])
                angles = 2.0 * math.pi * np.arange(p, dtype=np.float64) / p
                if sa.fourier_p == p and sa.fourier_slots is not None:
                    amp_a = 0.45 if sa.from_bank0 else 1.0
                    ca = np.zeros(self.d, dtype=np.float64); ca[sa.fourier_slots[0]] = 1.0 / amp_a
                    sa_v = np.zeros(self.d, dtype=np.float64); sa_v[sa.fourier_slots[1]] = 1.0 / amp_a
                else:
                    Wa = self._mat_of(sa)
                    ca, sa_v = np.cos(angles) @ Wa, np.sin(angles) @ Wa
                if sb.fourier_p == p and sb.fourier_slots is not None:
                    amp_b = 0.45 if sb.from_bank0 else 1.0
                    cb = np.zeros(self.d, dtype=np.float64); cb[sb.fourier_slots[0]] = 1.0 / amp_b
                    sb_v = np.zeros(self.d, dtype=np.float64); sb_v[sb.fourier_slots[1]] = 1.0 / amp_b
                else:
                    Wb = self._mat_of(sb)
                    cb, sb_v = np.cos(angles) @ Wb, np.sin(angles) @ Wb
                sc_slot, ss_slot = self._alloc(2)
                ca, sa_v, cb, sb_v = _pad_vec(ca, self.d), _pad_vec(sa_v, self.d), _pad_vec(cb, self.d), _pad_vec(sb_v, self.d)
                # 4-MLP high-bias Karatsuba complex multiplication (`c = 14.0`):
                # p1 = SiLU(c + ca)*cb -> (+sc, -ss); p2 = SiLU(c + sa)*sb -> (-sc, -ss);
                # p3 = SiLU(c + ca + sa)*(cb + sb) -> (+ss) (bias cancels identically in `ss`!);
                # p4 = SiLU(c)*(sb - cb) -> (+sc) (cancels `c*(cb - sb)` in `sc` under overwrite router!).
                c_k = 14.0
                silu_ck = c_k / (1.0 + math.exp(-c_k))
                w_p1 = np.zeros(self.d, dtype=np.float64); w_p1[sc_slot] = +1.0; w_p1[ss_slot] = -1.0
                self._emit_mlp_tagged(l, ca + self._anchor(c_k), cb, w_p1, rho_pow=2)
                w_p2 = np.zeros(self.d, dtype=np.float64); w_p2[sc_slot] = -1.0; w_p2[ss_slot] = -1.0
                self._emit_mlp_tagged(l, sa_v + self._anchor(c_k), sb_v, w_p2, rho_pow=2)
                w_p3 = np.zeros(self.d, dtype=np.float64); w_p3[ss_slot] = +1.0
                self._emit_mlp_tagged(l, ca + sa_v + self._anchor(c_k), cb + sb_v, w_p3, rho_pow=2)
                w_p4 = np.zeros(self.d, dtype=np.float64); w_p4[sc_slot] = c_k / silu_ck
                self._emit_mlp_tagged(l, self._anchor(c_k), sb_v - cb, w_p4, rho_pow=2)
                W_logits = np.zeros((p, self.d), dtype=np.float64)
                W_logits[:, sc_slot] = np.cos(angles)
                W_logits[:, ss_slot] = np.sin(angles)
                return LinearStream(kind="logits", W=W_logits, domain=p, layer_ready=l + 1, sublayer_ready="attn")

        # 2. Direct discrete residue grouping (0 units!)
        sa = self._compile_expr(a_expr, env, sints)
        ca = self._is_const_scalar(sa)
        if ca is not None:
            return self._const_stream(float(int(round(ca)) % p), kind="int", domain=p)
        if sa.W.shape[0] >= 2 and not sa.superposed:
            Wa = self._mat_of(sa)
            W_out = np.zeros((p, self.d), dtype=np.float64)
            for c in range(Wa.shape[0]):
                W_out[c % p] += Wa[c]
            sw = np.sum(W_out * np.arange(p, dtype=np.float64)[:, None], axis=0, keepdims=True)
            return LinearStream(
                kind="int", W=W_out, domain=p, scalar_w=sw,
                layer_ready=sa.layer_ready, sublayer_ready=sa.sublayer_ready,
                lag=sa.lag, from_bank0=sa.from_bank0,
            )

        # 3. General bounded integer scalar `a ∈ [-M, M]` -> exact `a - p * floor(a / p)`
        sa = self._materialize_lag(sa)
        return self._emit_bounded_mod_mlp(sa, p, lo=-self.prog.n, hi=self.prog.n * 2)

    def _emit_bounded_mod_mlp(self, sa: LinearStream, p: int, lo: int, hi: int) -> LinearStream:
        """Exact `a % p = a - p * floor(a / p)` over bounded integers `a ∈ [lo, hi]`:
        - On `hybrid` when the next layer is an otherwise-idle `bTGA` layer: offloads each step to a
          **1-OV const-v sigmoid** (`1` unit/step, 0 MLPs -> `s3_compose: L=3, u=14, mlp=1`!).
        - Otherwise: `2 * floor((hi - lo) / p)` step MLPs in 1 slot."""
        m_lo = lo // p
        m_hi = hi // p
        # Idle final `bTGA` step-OV offloading on `hybrid`:
        if self.prog.arch == "hybrid":
            min_l = sa.layer_ready + (1 if sa.sublayer_ready == "mlp" else 0)
            can_btga = (
                min_l >= 1
                and (self._hybrid_period is None or (min_l + 1) % self._hybrid_period == 0)
                and (self.prog.blocks is None or min_l < self.prog.blocks[0] * self.prog.blocks[1])
            )
            if can_btga:
                l_t = self._ready_attn_layer([sa], "btga")
                q_slot = self._alloc(1)[0]
                self._small_write_slots.add(q_slot)
                va = _pad_vec(self._vec_of(sa), self.d)
                hd = _HeadSpec(mixer="btga")
                for m in range(m_lo + 1, m_hi + 1):
                    g_m = 40.0 * (va - self._anchor(m * p - 0.5))
                    w_wr = np.zeros(self.d, dtype=np.float64); w_wr[q_slot] = 1.0
                    self._emit_ov_tagged(hd, g_m, self._anchor(1.0), w_wr, rho_pow=1)
                self.layers[l_t].heads.append(hd)
                u_vec = va.copy()
                u_vec[q_slot] -= float(p)
                u_vec -= self._anchor(float(p * m_lo))
                return LinearStream(kind="int", W=u_vec[None, :], domain=p, scalar_w=u_vec[None, :].copy(), layer_ready=l_t, sublayer_ready="mlp")

        l = self._ready_mlp_layer([sa])
        va = self._vec_of(sa)
        q_slot = self._alloc(1)[0]
        self._small_write_slots.add(q_slot)
        va = _pad_vec(va, self.d)
        for m in range(m_lo + 1, m_hi + 1):
            self._emit_step_mlp_cal(l, va - self._anchor(m * p - 0.5), q_slot, scale=1.0, delta=0.2)
        u_vec = va.copy()
        u_vec[q_slot] -= float(p)
        u_vec -= self._anchor(float(p * m_lo))
        return LinearStream(kind="int", W=u_vec[None, :], domain=p, scalar_w=u_vec[None, :].copy(), layer_ready=l + 1, sublayer_ready="attn")

    # --- Comparisons & logic ---
    def _compile_cmp(
        self, op: str, a_e: Any, b_e: Any, env: dict[str, Any], sints: dict[str, int], *, is_final: bool = False
    ) -> LinearStream:
        # Static `'none` check `(= x 'none)` / `(= 'none x)`
        if op == "=" and (b_e == "'none" or a_e == "'none"):
            other_e = a_e if b_e == "'none" else b_e
            s = self._compile_expr(other_e, env, sints)
            if s.kind != "int" or s.is_none_w is None:
                return self._const_stream(0.0, kind="bool", domain=2)
            return LinearStream(
                kind="bool", W=s.is_none_w.copy(), domain=2,
                layer_ready=s.layer_ready, sublayer_ready=s.sublayer_ready,
                lag=s.lag, from_bank0=s.from_bank0,
            )

        a = self._compile_expr(a_e, env, sints)
        b = self._compile_expr(b_e, env, sints)

        # Constant fold
        ca, cb = self._is_const_scalar(a), self._is_const_scalar(b)
        if ca is not None and cb is not None:
            hit = (abs(ca - cb) < 1e-9) if op == "=" else (ca < cb)
            return self._const_stream(1.0 if hit else 0.0, kind="bool", domain=2)

        # `(= (argmax v) c)` targeting a single class `c`!
        if op == "=":
            for arg_s, const_s in ((a, b), (b, a)):
                cc = self._is_const_scalar(const_s)
                if arg_s.argmax_src is not None and cc is not None and float(cc).is_integer():
                    ci = int(cc)
                    src_v = self._materialize_lag(arg_s.argmax_src)
                    L = src_v.W.shape[0]
                    if 0 <= ci < L:
                        others = [
                            LinearStream(
                                kind="real", W=src_v.W[k : k + 1].copy(),
                                layer_ready=src_v.layer_ready, sublayer_ready=src_v.sublayer_ready,
                            )
                            for k in range(L)
                            if k != ci
                        ]
                        cur_max = others[0]
                        for nxt in others[1:]:
                            cur_max = self._compile_binary_max(cur_max, nxt)
                        target_s = LinearStream(
                            kind="real", W=src_v.W[ci : ci + 1].copy(),
                            layer_ready=src_v.layer_ready, sublayer_ready=src_v.sublayer_ready,
                        )
                        l_m = self._ready_mlp_layer([target_s, cur_max])
                        slot_m = self._alloc(1)[0]
                        self._emit_step_mlp_cal(
                            l_m, self._vec_of(target_s) - self._vec_of(cur_max), slot_m, scale=1.0, delta=0.05
                        )
                        W_m = np.zeros((1, self.d), dtype=np.float64)
                        W_m[0, slot_m] = 1.0
                        return LinearStream(kind="bool", W=W_m, domain=2, layer_ready=l_m + 1, sublayer_ready="attn")

        # Zero-unit exact discrete equality `(= int_stream const)`!
        if op == "=":
            for s, other in ((a, b), (b, a)):
                c = self._is_const_scalar(other)
                if c is not None and s.W.shape[0] >= 2 and float(c).is_integer():
                    ci = int(c)
                    if 0 <= ci < s.W.shape[0]:
                        if s.quotient_classes is not None:
                            # Exact indicator for singleton equivalence class
                            for cls in s.quotient_classes:
                                if cls == [ci]:
                                    w = _pad_vec(s.W[ci], self.d)
                                    return LinearStream(
                                        kind="bool", W=w[None, :], domain=2,
                                        layer_ready=s.layer_ready, sublayer_ready=s.sublayer_ready,
                                        lag=s.lag, from_bank0=s.from_bank0,
                                    )
                        if s.superposed:
                            s = self._materialize_lag(s)
                            l_c = self._ready_mlp_layer([s])
                            slot_c = self._alloc(1)[0]
                            w = _pad_vec(s.W[ci], self.d)
                            thresh = (1.0 - 1.0 / s.code_mat.shape[1]) if s.code_mat is not None else 0.60
                            self._emit_step_mlp_cal(l_c, w - self._anchor(thresh), slot_c, scale=1.0, delta=0.15)
                            W_c = np.zeros((1, self.d), dtype=np.float64)
                            W_c[0, slot_c] = 1.0
                            return LinearStream(kind="bool", W=W_c, domain=2, layer_ready=l_c + 1, sublayer_ready="attn")
                        w = _pad_vec(s.W[ci], self.d)
                        return LinearStream(
                            kind="bool", W=w[None, :], domain=2,
                            layer_ready=s.layer_ready, sublayer_ready=s.sublayer_ready,
                            lag=s.lag, from_bank0=s.from_bank0,
                        )

        # Zero-unit exact discrete inequality `(< int_stream const)` / `(< const int_stream)`!
        if op == "<":
            # Binary hypercube power-of-2 MSB split: `v < 2^m` iff `bit_m == -1` (0 units, preserves lag!)
            if (
                cb is not None
                and float(cb).is_integer()
                and int(cb) >= 1
                and (int(cb) & (int(cb) - 1)) == 0
                and a.code_mat is not None
                and a.code_is_binary
                and a.code_slots is not None
            ):
                m_bit = int(cb).bit_length() - 1
                if m_bit < len(a.code_slots) and a.W.shape[0] <= (1 << (m_bit + 1)):
                    amp_b = (0.45 / math.sqrt(float(len(a.code_slots)))) if a.from_bank0 else 1.0
                    w = self._anchor(0.5)
                    w[a.code_slots[m_bit]] -= 0.5 / amp_b
                    return LinearStream(
                        kind="bool", W=w[None, :], domain=2,
                        layer_ready=a.layer_ready, sublayer_ready=a.sublayer_ready,
                        lag=a.lag, from_bank0=a.from_bank0,
                    )
            if (
                ca is not None
                and float(ca).is_integer()
                and int(ca) >= 0
                and ((int(ca) + 1) & int(ca)) == 0
                and b.code_mat is not None
                and b.code_is_binary
                and b.code_slots is not None
            ):
                m_bit = (int(ca) + 1).bit_length() - 1
                if m_bit < len(b.code_slots) and b.W.shape[0] <= (1 << (m_bit + 1)):
                    amp_b = (0.45 / math.sqrt(float(len(b.code_slots)))) if b.from_bank0 else 1.0
                    w = self._anchor(0.5)
                    w[b.code_slots[m_bit]] += 0.5 / amp_b
                    return LinearStream(
                        kind="bool", W=w[None, :], domain=2,
                        layer_ready=b.layer_ready, sublayer_ready=b.sublayer_ready,
                        lag=b.lag, from_bank0=b.from_bank0,
                    )
            if cb is not None and a.W.shape[0] >= 2 and not a.superposed:
                w = np.zeros(self.d, dtype=np.float64)
                Am = self._mat_of(a)
                for c in range(a.W.shape[0]):
                    if c < cb:
                        w += Am[c]
                return LinearStream(
                    kind="bool", W=w[None, :], domain=2,
                    layer_ready=a.layer_ready, sublayer_ready=a.sublayer_ready,
                    lag=a.lag, from_bank0=a.from_bank0,
                )
            if ca is not None and b.W.shape[0] >= 2 and not b.superposed:
                w = np.zeros(self.d, dtype=np.float64)
                Bm = self._mat_of(b)
                for c in range(b.W.shape[0]):
                    if ca < c:
                        w += Bm[c]
                return LinearStream(
                    kind="bool", W=w[None, :], domain=2,
                    layer_ready=b.layer_ready, sublayer_ready=b.sublayer_ready,
                    lag=b.lag, from_bank0=b.from_bank0,
                )

        # Zero-MLP final boolean comparison readout for `(< a b)` when `(out 2)` (e.g. `majority`)!
        if is_final and op == "<" and self.out_dim == 2 and a.kind != "vec" and b.kind != "vec":
            a = self._materialize_lag(a)
            b = self._materialize_lag(b)
            va, vb = self._vec_of(a), self._vec_of(b)
            diff = vb - va
            W_lg = np.stack([-diff, diff], axis=0)
            lr, sr = self._join_ready([a, b])
            return LinearStream(kind="logits", W=W_lg, domain=2, layer_ready=lr, sublayer_ready=sr)

        a = self._materialize_lag(a)
        b = self._materialize_lag(b)

        # Vector equality `(= u v)` -> `(and (vec-of (i L) (= (ref u i) (ref v i))))`
        if op == "=" and a.kind == "vec" and b.kind == "vec":
            L = a.W.shape[0]
            l = self._ready_mlp_layer([a, b])
            Wa, Wb = self._mat_of(a), self._mat_of(b)
            sum_slot = self._alloc(1)[0]
            for i in range(L):
                self._emit_step_mlp_cal(l, Wa[i] - Wb[i] + self._anchor(0.5), sum_slot, scale=1.0, delta=0.15)
                self._emit_step_mlp_cal(l, Wa[i] - Wb[i] - self._anchor(0.5), sum_slot, scale=-1.0, delta=0.15)
            l2 = self._ready_mlp_layer([LinearStream("real", np.zeros((1, self.d)), layer_ready=l + 1)])
            out_slot = self._alloc(1)[0]
            sv = np.zeros(self.d, dtype=np.float64); sv[sum_slot] = 1.0
            self._emit_step_mlp_cal(l2, sv - self._anchor(L - 0.5), out_slot, scale=1.0, delta=0.2)
            W = np.zeros((1, self.d), dtype=np.float64); W[0, out_slot] = 1.0
            return LinearStream(kind="bool", W=W, domain=2, layer_ready=l2 + 1, sublayer_ready="attn")

        # 1 constant-v OV sigmoid step on `btga` when inputs ready at `attn`!
        is_disc = a.kind in ("int", "bool") or b.kind in ("int", "bool")
        if op == "<" and is_disc and self.prog.arch == "btga" and a.is_none_w is None and b.is_none_w is None:
            l_a, s_a = self._join_ready([a, b])
            if s_a == "attn":
                slot = self._alloc(1)[0]
                va, vb = self._vec_of(a), self._vec_of(b)
                self._emit_const_v_ov_sigmoid(l_a, vb - va - self._anchor(0.5), slot, sharp=20.0)
                W = np.zeros((1, self.d), dtype=np.float64)
                W[0, slot] = 1.0
                return LinearStream(kind="bool", W=W, domain=2, layer_ready=l_a, sublayer_ready="mlp")

        l = self._ready_mlp_layer([a, b])
        slot = self._alloc(1)[0]
        va, vb = self._vec_of(a), self._vec_of(b)
        eps = 0.25 if is_disc else 0.05
        if op == "<":
            pad = 0.5 if is_disc else 0.0
            self._emit_step_mlp_cal(l, vb - va - self._anchor(pad), slot, scale=1.0, delta=eps)
            if a.is_none_w is not None or b.is_none_w is not None:
                # Mask out `'none` (`<` involving `'none` is `#f`)
                na = np.zeros(self.d) if a.is_none_w is None else _pad_vec(a.is_none_w[0], self.d)
                nb = np.zeros(self.d) if b.is_none_w is None else _pad_vec(b.is_none_w[0], self.d)
                l2 = self._ready_mlp_layer([LinearStream("bool", np.zeros((1, self.d)), layer_ready=l + 1)])
                s2 = self._alloc(1)[0]
                sv = np.zeros(self.d, dtype=np.float64); sv[slot] = 1.0
                self._emit_step_mlp_cal(l2, sv - 2.0 * (_pad_vec(na, self.d) + _pad_vec(nb, self.d)) - self._anchor(0.5), s2, scale=1.0, delta=0.2)
                W = np.zeros((1, self.d), dtype=np.float64); W[0, s2] = 1.0
                return LinearStream(kind="bool", W=W, domain=2, layer_ready=l2 + 1, sublayer_ready="attn")
        else:  # "="
            self._emit_step_mlp_cal(l, va - vb + self._anchor(0.5), slot, scale=1.0, delta=0.2)
            self._emit_step_mlp_cal(l, va - vb - self._anchor(0.5), slot, scale=-1.0, delta=0.2)
        W = np.zeros((1, self.d), dtype=np.float64)
        W[0, slot] = 1.0
        return LinearStream(kind="bool", W=W, domain=2, layer_ready=l + 1, sublayer_ready="attn")

    def _try_compile_not_and_or(
        self, inner: Any, env: dict[str, Any], sints: dict[str, int]
    ) -> LinearStream | None:
        """Recognize expanded `(or a b)` / `(or v)` / `(in? x vals)` for 0-unit linear subset union!"""
        if not (isinstance(inner, list) and inner[:1] == ["and"]):
            return None
        # Binary `(not (and (not a) (not b)))`
        if (
            len(inner) == 3
            and isinstance(inner[1], list) and len(inner[1]) == 2 and inner[1][0] == "not"
            and isinstance(inner[2], list) and len(inner[2]) == 2 and inner[2][0] == "not"
        ):
            ra = self._compile_expr(inner[1][1], env, sints)
            rb = self._compile_expr(inner[2][1], env, sints)
            lin = self._try_linear_bool_combine("or", [ra, rb])
            if lin is not None:
                return lin
            args = [self._materialize_lag(ra), self._materialize_lag(rb)]
            l = self._ready_mlp_layer(args)
            slot = self._alloc(1)[0]
            self._emit_step_mlp_cal(l, self._vec_of(args[0]) + self._vec_of(args[1]) - self._anchor(0.5), slot, scale=1.0)
            W = np.zeros((1, self.d), dtype=np.float64); W[0, slot] = 1.0
            return LinearStream(kind="bool", W=W, domain=2, layer_ready=l + 1, sublayer_ready="attn")

        # 1-arg `(not (and (vec-of (i (len v)) (not (ref v i)))))` (including `(in? x vals)`)
        if (
            len(inner) == 2
            and isinstance(inner[1], list)
            and len(inner[1]) == 3
            and inner[1][0] == "vec-of"
        ):
            vo = inner[1]
            ivar, bound = vo[1]
            if (
                isinstance(bound, list)
                and len(bound) == 2
                and bound[0] == "len"
                and isinstance(vo[2], list)
                and len(vo[2]) == 2
                and vo[2][0] == "not"
                and vo[2][1] == ["ref", bound[1], ivar]
            ):
                # Check `(in? x vals)`: bound[1] is `(vec-of (j (len vals)) (= x (ref vals j)))`
                arr_e = bound[1]
                if (
                    isinstance(arr_e, list)
                    and len(arr_e) == 3
                    and arr_e[0] == "vec-of"
                    and isinstance(arr_e[1][1], list)
                    and len(arr_e[1][1]) == 2
                    and arr_e[1][1][0] == "len"
                    and isinstance(arr_e[2], list)
                    and len(arr_e[2]) == 3
                    and arr_e[2][0] == "="
                    and arr_e[2][2] == ["ref", arr_e[1][1][1], arr_e[1][0]]
                ):
                    x_s = self._compile_expr(arr_e[2][1], env, sints)
                    vals = self._eval_const_int_vec(arr_e[1][1][1], env, sints)
                    if x_s.W.shape[0] >= 2 and not x_s.superposed:
                        Wx = self._mat_of(x_s)
                        w = np.zeros(self.d, dtype=np.float64)
                        for v_id in set(vals):
                            if 0 <= v_id < Wx.shape[0]:
                                w += Wx[v_id]
                        return LinearStream(
                            kind="bool", W=w[None, :], domain=2,
                            layer_ready=x_s.layer_ready, sublayer_ready=x_s.sublayer_ready,
                            lag=x_s.lag, from_bank0=x_s.from_bank0,
                        )
                v = self._compile_expr(arr_e, env, sints)
                if v.W.shape[0] == 0:
                    return self._const_stream(0.0, kind="bool", domain=2)
                raw_args = [
                    LinearStream(
                        kind="bool", W=v.W[i : i + 1].copy(), domain=2,
                        layer_ready=v.layer_ready, sublayer_ready=v.sublayer_ready, lag=v.lag,
                    )
                    for i in range(v.W.shape[0])
                ]
                lin = self._try_linear_bool_combine("or", raw_args)
                if lin is not None:
                    return lin
                v = self._materialize_lag(v)
                l = self._ready_mlp_layer([v])
                slot = self._alloc(1)[0]
                self._emit_step_mlp_cal(l, self._mat_of(v).sum(axis=0) - self._anchor(0.5), slot, scale=1.0)
                W = np.zeros((1, self.d), dtype=np.float64); W[0, slot] = 1.0
                return LinearStream(kind="bool", W=W, domain=2, layer_ready=l + 1, sublayer_ready="attn")
        return None

    def _compile_and(self, raw_exprs: list[Any], env: dict[str, Any], sints: dict[str, int]) -> LinearStream:
        # 1. Intercept `(ngram? pat x)` on `bgdn`/`hybrid` -> 1 bGDN conv + K*V/gate channel (0 MLPs!)
        if len(raw_exprs) == 1 and self.prog.arch in ("hybrid", "bgdn"):
            ng_res = self._try_compile_bgdn_ngram(raw_exprs[0], env, sints)
            if ng_res is not None:
                return ng_res

        # 2. Extract operand list (either 1 vec arg or 2 scalar args)
        if len(raw_exprs) == 1:
            e0 = raw_exprs[0]
            if isinstance(e0, list) and e0[:1] == ["vec"]:
                raw_args = [self._compile_expr(a, env, sints) for a in e0[1:]]
            else:
                v = self._compile_expr(e0, env, sints)
                raw_args = [
                    LinearStream(
                        kind="bool", W=v.W[i : i + 1].copy(), domain=2,
                        layer_ready=v.layer_ready, sublayer_ready=v.sublayer_ready, lag=v.lag,
                    )
                    for i in range(v.W.shape[0])
                ]
        else:
            raw_args = [self._compile_expr(a, env, sints) for a in raw_exprs]

        # Drop constant `#t` operands; short-circuit `#f`!
        kept: list[LinearStream] = []
        for a in raw_args:
            ca = self._is_const_scalar(a)
            if ca is not None:
                if ca <= 0.5:
                    return self._const_stream(0.0, kind="bool", domain=2)
            else:
                kept.append(a)
        if not kept:
            return self._const_stream(1.0, kind="bool", domain=2)
        if len(kept) == 1:
            return kept[0]

        lin = self._try_linear_bool_combine("and", kept)
        if lin is not None:
            return lin
        args = [self._materialize_lag(a) for a in kept]
        l = self._ready_mlp_layer(args)
        slot = self._alloc(1)[0]
        s_vec = sum(self._vec_of(a) for a in args)
        self._emit_step_mlp_cal(l, s_vec - self._anchor(len(args) - 0.5), slot, scale=1.0)
        W = np.zeros((1, self.d), dtype=np.float64)
        W[0, slot] = 1.0
        return LinearStream(kind="bool", W=W, domain=2, layer_ready=l + 1, sublayer_ready="attn")

    def _try_compile_bgdn_ngram(
        self, vo_expr: Any, env: dict[str, Any], sints: dict[str, int]
    ) -> LinearStream | None:
        """Compile `(ngram? (vec p0 p1 [p2]) x)` into 1 stateless `bGDN` conv + K*V/gate channel (0 MLPs!)."""
        if not (isinstance(vo_expr, list) and len(vo_expr) == 3 and vo_expr[0] == "vec-of"):
            return None
        ivar, bound = vo_expr[1]
        body = vo_expr[2]
        if not (isinstance(bound, list) and len(bound) == 2 and bound[0] == "len"):
            return None
        pat_e = bound[1]
        if not (isinstance(body, list) and len(body) == 3 and body[0] == "="):
            return None
        lhs, rhs = body[1], body[2]
        if rhs != ["ref", pat_e, ivar]:
            return None
        if not (isinstance(lhs, list) and len(lhs) == 3 and lhs[0] == "prev"):
            return None
        x_e = lhs[1]
        pat = self._eval_const_int_vec(pat_e, env, sints)
        L_ng = len(pat)
        if not (2 <= L_ng <= min(3, self.conv_size)):
            return None
        x_s = self._compile_expr(x_e, env, sints)
        if x_s.lag != 0 or x_s.W.shape[0] < 2 or x_s.superposed:
            return None
        Wx = self._mat_of(x_s)
        l = self._ready_attn_layer([x_s], "bgdn")
        hd = _HeadSpec(mixer="bgdn", A_log=3.0, dt_bias=5.0)  # α ≈ 0 (stateless!)
        hd.a_read = np.zeros(self.d, dtype=np.float64)
        hd.b_read = np.zeros(self.d, dtype=np.float64)        # β = 1.0
        c0 = np.zeros(self.conv_size, dtype=np.float64); c0[-1] = 1.0
        c1 = np.zeros(self.conv_size, dtype=np.float64); c1[-2] = 1.0
        slot = self._alloc(1)[0]
        w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slot] = 1.0
        Wx = _pad_vec(Wx, self.d)
        if L_ng == 2:
            # k checks pat[0] at lag 1 (0 at t=0!) with norm-ref k 1 = 1.0 (prevents L2-norm sign flip on SiLU(-24)!),
            # v checks pat[1] at lag 0 -> o = k*v -> RMSNorm_1 snaps to exact 0/1!
            p0, p1 = pat[0], pat[1]
            hd.k_reads.append(48.0 * (Wx[p0] - self._anchor(0.5)))
            hd.k_convs.append(c1.copy())
            hd.k_ref_channels.add(len(hd.k_reads))
            hd.k_reads.append(self._anchor(1.0))
            hd.k_convs.append(c0.copy())
            hd.q_reads.append(self._anchor(4.0))
            hd.q_convs.append(c0.copy())
            hd.B_entries.append((0, 0, 1.0))
            self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), 48.0 * (Wx[p1] - self._anchor(0.5)), w_wr, rho_pow=100)
            hd.v_convs.append(c0.copy())
        else:
            # 3-gram: k checks pat[0] at lag 2 (with norm-ref k 1 = 1.0), v checks pat[1] at lag 1, gate checks pat[2] at lag 0!
            c2 = np.zeros(self.conv_size, dtype=np.float64); c2[-3] = 1.0
            p0, p1, p2 = pat[0], pat[1], pat[2]
            hd.k_reads.append(48.0 * (Wx[p0] - self._anchor(0.5)))
            hd.k_convs.append(c2.copy())
            hd.k_ref_channels.add(len(hd.k_reads))
            hd.k_reads.append(self._anchor(1.0))
            hd.k_convs.append(c0.copy())
            hd.q_reads.append(self._anchor(4.0))
            hd.q_convs.append(c0.copy())
            hd.B_entries.append((0, 0, 1.0))
            g_read = 20.0 * (Wx[p2] - self._anchor(0.5))
            self._emit_ov_tagged(hd, g_read, 48.0 * (Wx[p1] - self._anchor(0.5)), w_wr, rho_pow=100)
            hd.v_convs.append(c1.copy())
        self.layers[l].heads.append(hd)
        W_out = np.zeros((1, self.d), dtype=np.float64)
        W_out[0, slot] = 1.0
        return LinearStream(kind="bool", W=W_out, domain=2, layer_ready=l, sublayer_ready="mlp")

    # --- Control: `if` / nested `if` (`cond`/`case`) / dynamic Block AttnRes router ---
    def _try_compile_nested_if_classes(
        self, expr: list[Any], env: dict[str, Any], sints: dict[str, int]
    ) -> LinearStream | None:
        """Detect a chain `(if p0 c0 (if p1 c1 ... ck))` returning >= 2 distinct constant output classes ->
        0-MLP linear precedence readout (identical to trained models' `cond` readout)!"""
        cond_es: list[Any] = []
        val_ints: list[int] = []
        cur: Any = expr
        while isinstance(cur, list) and len(cur) == 4 and cur[0] == "if":
            c_v = self._as_const_class(cur[2])
            if c_v is None:
                return None
            cond_es.append(cur[1])
            val_ints.append(c_v)
            cur = cur[3]
        else_v = self._as_const_class(cur)
        if else_v is None or len(cond_es) < 2:
            return None
        val_ints.append(else_v)
        if len(set(val_ints)) != len(val_ints):
            return None
        if not all(0 <= c < self.out_dim for c in val_ints):
            return None

        # Check if the final conditional clause is integer `(= scalar_int const)` -> 1 collinear `(a - c)^2` MLP!
        last_pe = cond_es[-1]
        sq_last_info: tuple[LinearStream, float] | None = None
        if isinstance(last_pe, list) and len(last_pe) == 3 and last_pe[0] == "=":
            c1 = self._try_static_int(last_pe[1], sints, env)
            c2 = self._try_static_int(last_pe[2], sints, env)
            if (c1 is None) != (c2 is None):
                c_val = float(c1 if c1 is not None else c2)
                a_expr = last_pe[2] if c1 is not None else last_pe[1]
                a_s = self._materialize_lag(self._compile_expr(a_expr, env, sints))
                if a_s.W.shape[0] == 1 and a_s.kind == "int":
                    sq_last_info = (a_s, c_val)

        if sq_last_info is not None:
            prev_cond_flag = getattr(self, "_in_cond_early_pred", False)
            self._in_cond_early_pred = True
            try:
                early_preds = [self._materialize_lag(self._compile_expr(pe, env, sints)) for pe in cond_es[:-1]]
            finally:
                self._in_cond_early_pred = prev_cond_flag
            a_s, c_val = sq_last_info
            l_sq = self._ready_mlp_layer([a_s])
            sq_slot = self._alloc(1)[0]
            self._small_write_slots.add(sq_slot)
            va = self._vec_of(a_s) - self._anchor(c_val)
            # 1-unit zero-cancellation SwiGLU `SiLU(a*u)*(a*u) >= 0`: == 0 iff u == 0, >= min_nz for all nonzero integers u ∈ [-n, n]!
            a_sq = 2.0 / max(float(self.prog.n), 8.0)
            min_nz = (-a_sq) * ((-a_sq) / (1.0 + math.exp(a_sq)))  # SiLU(-a_sq) * (-a_sq) > 0
            w_sq = np.zeros(self.d, dtype=np.float64)
            w_sq[sq_slot] = 1.2 / max(min_nz, 1e-6)
            self._emit_mlp_tagged(l_sq, a_sq * va, a_sq * va, w_sq, rho_pow=2)
            sq_vec = np.zeros(self.d, dtype=np.float64)
            sq_vec[sq_slot] = 1.0
            W_lg = np.zeros((self.out_dim, self.d), dtype=np.float64)
            p_vecs = [self._vec_of(p) for p in early_preds]
            pref = np.zeros(self.d, dtype=np.float64)
            for i, pv in enumerate(p_vecs):
                W_lg[val_ints[i]] = 2.0 * pv - 4.0 * pref
                pref = pref + pv
            W_lg[val_ints[-2]] = self._anchor(0.75) - sq_vec - 4.0 * pref
            W_lg[val_ints[-1]] = self._anchor(0.25) - 4.0 * pref
            sq_stream = LinearStream(kind="real", W=sq_vec[None, :], layer_ready=l_sq + 1, sublayer_ready="attn")
            lr, sr = self._join_ready([*early_preds, sq_stream])
            return LinearStream(kind="logits", W=W_lg, domain=self.out_dim, layer_ready=lr, sublayer_ready=sr)

        preds = [self._materialize_lag(self._compile_expr(pe, env, sints)) for pe in cond_es]

        def _materialize_cond_mlp() -> LinearStream:
            l_w = self._ready_mlp_layer(preds)
            M_cl = len(val_ints)
            W_lg = np.zeros((self.out_dim, self.d), dtype=np.float64)
            p_vecs = [self._vec_of(p) for p in preds]
            slots = self._alloc(M_cl)
            W_lg = _pad_vec(W_lg, self.d)
            for i, pv in enumerate(p_vecs):
                prev_sum = sum(p_vecs[:i]) if i > 0 else np.zeros(self.d, dtype=np.float64)
                self._emit_step_mlp_cal(l_w, pv - 2.0 * prev_sum - self._anchor(0.5), slots[i], scale=1.0, delta=0.2)
                W_lg[val_ints[i], slots[i]] += 1.0
            all_sum = sum(p_vecs)
            self._emit_step_mlp_cal(l_w, self._anchor(0.5) - all_sum, slots[-1], scale=1.0, delta=0.2)
            W_lg[val_ints[-1], slots[-1]] += 1.0
            sw_lg = np.zeros((1, self.d), dtype=np.float64)
            for ci in range(self.out_dim):
                sw_lg[0] += float(ci) * W_lg[ci]
            return LinearStream(
                kind="logits", W=W_lg, domain=self.out_dim, scalar_w=sw_lg,
                layer_ready=l_w + 1, sublayer_ready="attn",
            )

        W_lg = np.zeros((self.out_dim, self.d), dtype=np.float64)
        p_vecs = [self._vec_of(p) for p in preds]
        pref = np.zeros(self.d, dtype=np.float64)
        for i, pv in enumerate(p_vecs):
            W_lg[val_ints[i]] = pv - 2.0 * pref
            pref = pref + pv
        W_lg[val_ints[-1]] = self._anchor(0.5) - 2.0 * pref
        lr, sr = self._join_ready(preds)
        return LinearStream(
            kind="logits", W=W_lg, domain=self.out_dim,
            layer_ready=lr, sublayer_ready=sr, lazy_scalar_fn=_materialize_cond_mlp,
        )

    def _as_const_class(self, e: Any) -> int | None:
        if isinstance(e, int) and not isinstance(e, bool):
            return e
        if shrdlu._is_sym(e):
            if e == "'none" and self.prog.none_class_index is not None:
                return self.prog.none_class_index
            if e in self.label_map:
                return self.label_map[e]
        return None

    def _compile_if(
        self, cond: LinearStream, t_s: LinearStream, f_s: LinearStream, *, is_final: bool = False, soft: bool = False
    ) -> LinearStream:
        cc = self._is_const_scalar(cond)
        if cc is not None and not soft:
            return t_s if cc > 0.5 else f_s
        ct, cf = self._is_const_scalar(t_s), self._is_const_scalar(f_s)
        if ct is not None and cf is not None and (not self._is_const_none(t_s)) and (not self._is_const_none(f_s)):
            w = (ct - cf) * self._vec_of(cond) + self._anchor(cf)
            return LinearStream(
                kind="real" if (not float(ct).is_integer() or not float(cf).is_integer() or soft) else "int",
                W=w[None, :], layer_ready=cond.layer_ready, sublayer_ready=cond.sublayer_ready,
                lag=cond.lag, from_bank0=cond.from_bank0,
            )

        # Zero-unit algebraic subset narrowing for `(if cond discrete_stream 'none)`!
        if (not soft) and f_s.is_none_w is not None and t_s.W.shape[0] >= 2:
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
                    lag=t_s.lag, active_indices=act_idx, from_bank0=(cond.from_bank0 and t_s.from_bank0),
                    superposed=t_s.superposed,
                    code_mat=None if t_s.code_mat is None else t_s.code_mat[subset].copy(),
                    code_slots=t_s.code_slots,
                    code_is_binary=t_s.code_is_binary,
                    subset_exact_none=True,
                )

        cond = self._materialize_lag(cond)
        t_s = self._materialize_lag(t_s)
        f_s = self._materialize_lag(f_s)

        # Special case: `(if cond int_stream 'none)` -> 0-MLP linear `'none` logits (`logit['none] = 2*(1 - match)`)!
        if (not soft) and f_s.is_none_w is not None and t_s.W.shape[0] >= 2 and self.prog.none_class_index is not None:
            K = min(t_s.W.shape[0], self.out_dim - 1)
            vc = self._vec_of(cond)
            Wt = self._mat_of(t_s)
            W_lg = np.zeros((self.out_dim, self.d), dtype=np.float64)
            W_lg[:K] = Wt[:K]
            W_lg[self.prog.none_class_index] = 2.0 * (self._anchor(1.0) - vc)
            lr, sr = self._join_ready([cond, t_s])
            return LinearStream(kind="logits", W=W_lg, domain=self.out_dim, layer_ready=lr, sublayer_ready=sr)

        l = self._ready_mlp_layer([cond, t_s, f_s])
        # Vector branches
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
            return LinearStream(
                kind=t_s.kind, W=W_out, domain=K, elem=t_s.elem,
                layer_ready=l + 1, sublayer_ready="attn",
                exact_logits=(t_s.exact_logits or f_s.exact_logits),
            )

        # Scalar branch: f + cond * (t - f)
        slot = self._alloc(1)[0]
        vc = self._vec_of(cond)
        vt, vf = self._vec_of(t_s), self._vec_of(f_s)
        self._emit_mul_mlp(l, vc, vt - vf, slot, scale=1.0)
        w = _pad_vec(vf, self.d)
        w[slot] += 1.0
        in_w = None
        if t_s.is_none_w is not None or f_s.is_none_w is not None:
            tn = np.zeros(self.d, dtype=np.float64) if t_s.is_none_w is None else _pad_vec(t_s.is_none_w[0], self.d)
            fn = np.zeros(self.d, dtype=np.float64) if f_s.is_none_w is None else _pad_vec(f_s.is_none_w[0], self.d)
            if np.allclose(tn, self._anchor(1.0)) and np.allclose(fn, 0.0):
                in_w = vc[None, :].copy()
            elif np.allclose(fn, self._anchor(1.0)) and np.allclose(tn, 0.0):
                in_w = (self._anchor(1.0) - vc)[None, :].copy()
        rk = "real" if (soft or "real" in (t_s.kind, f_s.kind)) else t_s.kind
        return LinearStream(
            kind=rk, W=w[None, :], domain=t_s.domain or f_s.domain,
            is_none_w=in_w, layer_ready=l + 1, sublayer_ready="attn",
        )

    # --- Local history: `(prev expr [k] [pad])` ---
    def _compile_prev(
        self, src: LinearStream, k: int, pad: LinearStream | None, env: dict[str, Any], sints: dict[str, int]
    ) -> LinearStream:
        if k == 0:
            return src
        if self.prog.arch == "btga":
            if not self.prog.ape:
                raise CompileError("prev requires `ape` on btga")
            # Lower `(prev expr k [pad])` to exact `bTGA` gather `(= (- pos k) (at j pos))`!
            jvar = "_jp"
            pos_e = ["=", ["-", "pos", k], ["at", jvar, "pos"]]
            def_s = pad
            if def_s is None:
                if src.kind == "int":
                    def_s = self._const_stream(0.0, kind="int", is_none=True)
                elif src.kind == "bool":
                    def_s = self._const_stream(0.0, kind="bool", domain=2)
                else:
                    def_s = self._const_stream(0.0, kind="real")
            # Compile directly via attention head with positional permutation `j = i - k`
            hd = _HeadSpec(mixer="btga")
            pos_s = env["pos"]
            Wp = self._mat_of(pos_s)
            n = self.prog.n
            for t in range(n):
                rv = 24.0 * (Wp[t] - self._anchor(0.65)) if pos_s.superposed else 4.0 * Wp[t]
                hd.q_reads.append(rv)
                hd.gammas.append(5.0 * ATTN_SHARP)
                hd.k_reads.append(rv.copy())
            for i in range(k, n):
                hd.B_entries.append((i, i - k, 1.0))
            l = self._ready_attn_layer([src, pos_s], "btga")
            W_val = self._mat_of(src)
            K_w = W_val.shape[0]
            slots = self._alloc(K_w)
            Wp = _pad_vec(Wp, self.d)
            W_val = _pad_vec(W_val, self.d)
            W_out = np.zeros((K_w, self.d), dtype=np.float64)
            # Gate off positions `i < k` cleanly using `pos >= k`!
            g_valid = np.zeros(self.d, dtype=np.float64)
            if not pos_s.superposed:
                for t in range(k, n):
                    g_valid += Wp[t]
                g_vec = 20.0 * (g_valid - self._anchor(0.5))
            else:
                g_vec = self._anchor(GATE_OPEN)
            for c in range(K_w):
                w_wr = np.zeros(self.d, dtype=np.float64)
                w_wr[slots[c]] = 1.0
                self._emit_ov_tagged(hd, g_vec, W_val[c], w_wr, rho_pow=1)
                W_out[c, slots[c]] = 1.0
            self.layers[l].heads.append(hd)
            fetched = LinearStream(kind=src.kind, W=W_out, domain=src.domain, layer_ready=l, sublayer_ready="mlp")
            if pad is not None and not self._is_const_none(pad):
                c_pad = self._is_const_scalar(pad)
                if K_w >= 2 and c_pad is not None and float(c_pad).is_integer() and 0 <= int(c_pad) < K_w:
                    # 0-unit pad for discrete `prev` on `btga ape`: at `pos < k`, `fetched` is gated to 0,
                    # so adding `(1 - valid) * e_{c_pad}` sets `pos < k` to exact one-hot `c_pad` in 0 MLPs!
                    W_out_p = W_out.copy()
                    W_out_p[int(c_pad)] += self._anchor(1.0) - _pad_vec(g_valid, self.d)
                    return LinearStream(kind=src.kind, W=W_out_p, domain=src.domain, layer_ready=l, sublayer_ready="mlp")
                if c_pad is None or abs(c_pad) > 1e-12:
                    cond_valid = LinearStream(kind="bool", W=_pad_vec(g_valid, self.d)[None, :], domain=2)
                    return self._compile_if(cond_valid, fetched, pad)
            return fetched

        # `hybrid` / `bgdn`: keep causal shift lazy (`lag += k`) whenever `< conv_size`!
        if k >= self.conv_size:
            raise CompileError(f"prev lag {k} exceeds conv_size={self.conv_size}")
        if src.lag + k < self.conv_size and pad is None:
            return LinearStream(
                kind=src.kind, W=src.W.copy(), domain=src.domain, elem=src.elem,
                scalar_w=None if src.scalar_w is None else src.scalar_w.copy(),
                is_none_w=None if src.is_none_w is None else src.is_none_w.copy(),
                layer_ready=src.layer_ready, sublayer_ready=src.sublayer_ready,
                lag=src.lag + k, active_indices=src.active_indices,
                superposed=src.superposed, code_mat=src.code_mat, code_slots=src.code_slots,
                code_is_binary=src.code_is_binary,
                fourier_p=src.fourier_p, fourier_slots=src.fourier_slots,
                quotient_classes=src.quotient_classes, from_bank0=src.from_bank0,
                exact_logits=src.exact_logits,
            )
        base = self._materialize_lag(src)
        return LinearStream(
            kind=base.kind, W=base.W.copy(), domain=base.domain, elem=base.elem,
            scalar_w=None if base.scalar_w is None else base.scalar_w.copy(),
            is_none_w=None if base.is_none_w is None else base.is_none_w.copy(),
            layer_ready=base.layer_ready, sublayer_ready=base.sublayer_ready,
            lag=k, pad_val=pad, active_indices=base.active_indices,
            superposed=base.superposed, code_mat=base.code_mat, code_slots=base.code_slots,
            code_is_binary=base.code_is_binary,
        )

    def _emit_bgdn_shift(self, k: int, src: LinearStream) -> LinearStream:
        """Materialize a lag-`k` causal shift into a stateless `bGDN` conv head on demand."""
        l = self._ready_attn_layer([src], "bgdn")
        hd = _HeadSpec(mixer="bgdn", A_log=3.0, dt_bias=5.0)  # α ≈ 0 (stateless)
        hd.a_read = np.zeros(self.d, dtype=np.float64)
        hd.b_read = np.zeros(self.d, dtype=np.float64)        # β = 1.0
        c0 = np.zeros(self.conv_size, dtype=np.float64); c0[-1] = 1.0
        ck = np.zeros(self.conv_size, dtype=np.float64); ck[self.conv_size - 1 - k] = 1.0
        hd.k_reads.append(self._anchor(1.0)); hd.k_convs.append(c0.copy())
        hd.q_reads.append(self._anchor(1.0)); hd.q_convs.append(c0.copy())
        hd.B_entries.append((0, 0, 1.0))

        # Small-α signed SiLU shift for spherical codes (binary hypercube `{-1,+1}^b` OR Thomson `S^{m-1}`):
        # ONLY `m` OV channels (instead of `2m`), exact constant L2 norm!
        if src.code_mat is not None and src.code_slots is not None:
            C_code = src.code_mat
            K_c, m = C_code.shape
            out_slots = self._alloc(m)
            row_norm = math.sqrt(float(m)) if src.code_is_binary else 1.0
            amp_in = (0.45 / row_norm) if src.from_bank0 else 1.0
            alpha_s = 0.06
            for r in range(m):
                v_r = np.zeros(self.d, dtype=np.float64)
                v_r[src.code_slots[r]] = alpha_s / amp_in
                w_wr = np.zeros(self.d, dtype=np.float64)
                w_wr[out_slots[r]] = row_norm
                self._emit_ov_open(hd, v_r, w_wr, rho_pow=100)
                hd.v_convs.append(ck.copy())
            if k + 1 < self.conv_size:
                hd.z_shift_meta = (k, alpha_s)
            self.layers[l].heads.append(hd)
            W_out = np.zeros((K_c, self.d), dtype=np.float64)
            W_out[:, out_slots] = C_code / (row_norm ** 2)
            sw_out = None
            if src.code_is_binary:
                sw_out = np.zeros((1, self.d), dtype=np.float64)
                for r in range(m):
                    sw_out[0, out_slots[r]] = float(1 << r) / 2.0
                sw_out[0, 0] = (0.5 * ((1 << m) - 1)) / self._bias_amp
            return LinearStream(
                kind=src.kind, W=W_out, domain=K_c, scalar_w=sw_out, layer_ready=l, sublayer_ready="mlp",
                superposed=True, code_mat=C_code, code_slots=tuple(out_slots), code_is_binary=src.code_is_binary,
            )

        # Compact `O(d)` residual-basis shift for discrete / `vec` streams (NEVER allocates `O(V)` OVs!):
        if src.W.shape[0] >= 2 and not src.superposed:
            K = src.W.shape[0]
            W_src = self._mat_of(src)
            nz_cols = [j for j in range(1, self.d) if float(np.abs(W_src[:, j]).max()) > 1e-10]
            has_const = float(np.abs(W_src[:, 0]).max()) > 1e-10
            need_valid = has_const or (src.kind == "int")
            # Check if `src` is a constant-norm `bank_0` embedding (e.g. simplex `in`): 0 ref channels needed!
            const_norm_amp: float | None = None
            if (
                src.from_bank0
                and nz_cols
                and self.embed_vecs is not None
                and max(nz_cols) < self.embed_vecs.shape[1]
                and (self.pos_vecs is None or float(np.abs(self.pos_vecs[:, nz_cols]).max()) <= 1e-12)
            ):
                sq_rows = (self.embed_vecs[:, nz_cols] ** 2).sum(axis=1)
                mn_sq, mx_sq = float(sq_rows.min()), float(sq_rows.max())
                if mn_sq > 1e-4 and (mx_sq / mn_sq) < 1.01:
                    const_norm_amp = math.sqrt(0.5 * (mn_sq + mx_sq))

            if const_norm_amp is not None:
                alpha_s = 0.01
                v_valid_in = 1.0
                s_valid = v_valid_in / (1.0 + math.exp(-v_valid_in))
                n_s = len(nz_cols)
                out_slots = self._alloc(n_s + (1 if need_valid else 0))
                W_src = _pad_vec(W_src, self.d)
                o_norm = math.hypot(0.5 * alpha_s, s_valid) if need_valid else (0.5 * alpha_s)
                for idx_c, col_j in enumerate(nz_cols):
                    v_j = np.zeros(self.d, dtype=np.float64)
                    v_j[col_j] = alpha_s / const_norm_amp
                    w_wr = np.zeros(self.d, dtype=np.float64)
                    w_wr[out_slots[idx_c]] = (o_norm / (0.5 * alpha_s)) * const_norm_amp
                    self._emit_ov_open(hd, v_j, w_wr, rho_pow=100)
                    hd.v_convs.append(ck.copy())
                valid_slot = out_slots[-1] if need_valid else -1
                if need_valid:
                    w_v = np.zeros(self.d, dtype=np.float64)
                    w_v[valid_slot] = o_norm / s_valid
                    self._emit_ov_open(hd, self._anchor(v_valid_in), w_v, rho_pow=100)
                    hd.v_convs.append(ck.copy())
                self.layers[l].heads.append(hd)
                W_out = np.zeros((K, self.d), dtype=np.float64)
                for idx_c, col_j in enumerate(nz_cols):
                    W_out[:, out_slots[idx_c]] = W_src[:, col_j]
                if need_valid and has_const:
                    W_out[:, valid_slot] = W_src[:, 0] * self._bias_amp
                sw_out = None
                if src.scalar_w is not None:
                    sw_src = _pad_vec(src.scalar_w, self.d)
                    sw_out = np.zeros((1, self.d), dtype=np.float64)
                    for idx_c, col_j in enumerate(nz_cols):
                        sw_out[0, out_slots[idx_c]] = sw_src[0, col_j]
                    if need_valid:
                        sw_out[0, valid_slot] = sw_src[0, 0] * self._bias_amp
                in_w = None
                if src.kind == "int" and need_valid:
                    v_val = np.zeros(self.d, dtype=np.float64); v_val[valid_slot] = 1.0
                    in_w = (self._anchor(1.0) - v_val)[None, :]
                return LinearStream(
                    kind=src.kind, W=W_out, domain=K, elem=src.elem, scalar_w=sw_out,
                    is_none_w=in_w, layer_ready=l, sublayer_ready="mlp",
                    active_indices=src.active_indices, exact_logits=src.exact_logits,
                )

            if len(nz_cols) + (2 if need_valid else 1) < K:
                # General low-rank / `O(d)` residual-basis shift with constant norm-ref channel!
                alpha_s = 0.004
                ref_amp = 40.0
                n_s = len(nz_cols)
                out_slots = self._alloc(n_s + (1 if need_valid else 0))
                W_src = _pad_vec(W_src, self.d)
                silu_ref = ref_amp / (1.0 + math.exp(-ref_amp))
                w_gain = silu_ref / (0.5 * alpha_s)
                for idx_c, col_j in enumerate(nz_cols):
                    v_j = np.zeros(self.d, dtype=np.float64)
                    v_j[col_j] = alpha_s
                    w_wr = np.zeros(self.d, dtype=np.float64)
                    w_wr[out_slots[idx_c]] = w_gain
                    self._emit_ov_open(hd, v_j, w_wr, rho_pow=100)
                    hd.v_convs.append(ck.copy())
                valid_slot = out_slots[-1] if need_valid else -1
                if need_valid:
                    w_v = np.zeros(self.d, dtype=np.float64)
                    w_v[valid_slot] = w_gain
                    self._emit_ov_open(hd, self._anchor(alpha_s), w_v, rho_pow=100)
                    hd.v_convs.append(ck.copy())
                self._emit_ov_open(hd, self._anchor(ref_amp), np.zeros(self.d, dtype=np.float64), rho_pow=100)
                hd.v_convs.append(c0.copy())
                self.layers[l].heads.append(hd)
                W_out = np.zeros((K, self.d), dtype=np.float64)
                for idx_c, col_j in enumerate(nz_cols):
                    W_out[:, out_slots[idx_c]] = W_src[:, col_j]
                if need_valid and has_const:
                    W_out[:, valid_slot] = W_src[:, 0] * self._bias_amp
                sw_out = None
                if src.scalar_w is not None:
                    sw_src = _pad_vec(src.scalar_w, self.d)
                    sw_out = np.zeros((1, self.d), dtype=np.float64)
                    for idx_c, col_j in enumerate(nz_cols):
                        sw_out[0, out_slots[idx_c]] = sw_src[0, col_j]
                    if need_valid:
                        sw_out[0, valid_slot] = sw_src[0, 0] * self._bias_amp
                in_w = None
                if src.kind == "int" and need_valid:
                    v_val = np.zeros(self.d, dtype=np.float64); v_val[valid_slot] = 1.0
                    in_w = (self._anchor(1.0) - v_val)[None, :]
                return LinearStream(
                    kind=src.kind, W=W_out, domain=K, elem=src.elem, scalar_w=sw_out,
                    is_none_w=in_w, layer_ready=l, sublayer_ready="mlp",
                    active_indices=src.active_indices, exact_logits=src.exact_logits,
                )

            # Tiny `K` fallback (`K <= d`)
            slots = self._alloc(K)
            W_src = self._mat_of(src)
            W_out = np.zeros((K, self.d), dtype=np.float64)
            sw_out = np.zeros((1, self.d), dtype=np.float64) if src.scalar_w is not None else None
            for c in range(K):
                w_wr = np.zeros(self.d, dtype=np.float64)
                w_wr[slots[c]] = 1.0
                self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), 4.0 * W_src[c], w_wr, rho_pow=100)
                hd.v_convs.append(ck.copy())
                W_out[c, slots[c]] = 1.0
                if sw_out is not None:
                    sw_out[0, slots[c]] = float(c)
            in_w = (self._anchor(1.0) - W_out.sum(axis=0))[None, :]
            self.layers[l].heads.append(hd)
            return LinearStream(
                kind=src.kind, W=W_out, domain=K, elem=src.elem, scalar_w=sw_out,
                is_none_w=in_w if src.kind == "int" else None,
                layer_ready=l, sublayer_ready="mlp", active_indices=src.active_indices,
                exact_logits=src.exact_logits,
            )

        # Signed scalar shift via exact differential pair `SiLU(v) - SiLU(-v) = v` + constant ref channel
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
        hd.v_convs.append(c0.copy())
        self.layers[l].heads.append(hd)
        W_out = np.zeros((1, self.d), dtype=np.float64)
        W_out[0, slot] = 1.0
        return LinearStream(kind="real", W=W_out, layer_ready=l, sublayer_ready="mlp")

    def _try_compile_bgdn_conv_linear(
        self, expr: list[Any], env: dict[str, Any], sints: dict[str, int]
    ) -> LinearStream | None:
        """Fold linear combinations of `(prev x i)` (`i < conv_size`) into 1 stateless `bGDN` `v_conv` head!"""
        taps: dict[int, float] = {}
        base_key: str | None = None
        base_expr: Any = None

        def _extract(e: Any, mult: float) -> bool:
            nonlocal base_key, base_expr
            if isinstance(e, list) and e:
                eh = e[0]
                if eh == "+" and len(e) == 3:
                    return _extract(e[1], mult) and _extract(e[2], mult)
                if eh == "-" and len(e) == 2:
                    return _extract(e[1], -mult)
                if eh == "-" and len(e) == 3:
                    return _extract(e[1], mult) and _extract(e[2], -mult)
                if eh == "*" and len(e) == 3:
                    c1, c2 = _as_num(e[1]), _as_num(e[2])
                    if c1 is not None:
                        return _extract(e[2], mult * float(c1))
                    if c2 is not None:
                        return _extract(e[1], mult * float(c2))
                    return False
                if eh == "prev" and len(e) in (2, 3):
                    ki = self._try_static_int(e[2], sints, env) if len(e) == 3 else 1
                    if ki is None or not (0 <= ki < self.conv_size):
                        return False
                    inner = e[1]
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
        nz_taps = {k: v for k, v in taps.items() if abs(v) > 1e-12}
        if len(nz_taps) < 2 or not any(k >= 1 for k in nz_taps):
            return None
        src = self._compile_expr(base_expr, env, sints)
        if not isinstance(src, LinearStream) or src.W.shape[0] != 1 or src.lag != 0:
            return None

        l = self._ready_attn_layer([src], "bgdn")
        hd = _HeadSpec(mixer="bgdn", A_log=3.0, dt_bias=5.0)
        hd.a_read = np.zeros(self.d, dtype=np.float64)
        hd.b_read = np.zeros(self.d, dtype=np.float64)
        c0 = np.zeros(self.conv_size, dtype=np.float64); c0[-1] = 1.0
        cv = np.zeros(self.conv_size, dtype=np.float64)
        for k_tap, coef in nz_taps.items():
            cv[self.conv_size - 1 - k_tap] = coef
        hd.k_reads.append(self._anchor(1.0)); hd.k_convs.append(c0.copy())
        hd.q_reads.append(self._anchor(1.0)); hd.q_convs.append(c0.copy())
        hd.B_entries.append((0, 0, 1.0))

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

    # --- Causal scans (`scan`, `scan~`, `scan-dict`, `scan-dict~`, `scan-group`) ---
    def _compile_prefix_parity(self, flip_s: LinearStream) -> LinearStream:
        """Exact 1-layer bGDN Householder reflection (`α = 1`, `β = 2 * flip?`): 1 OV channel, 0 MLPs!"""
        flip_s = self._materialize_lag(flip_s)
        l = self._ready_attn_layer([flip_s], "bgdn")
        hd = _HeadSpec(mixer="bgdn", A_log=0.0, dt_bias=-15.0)
        hd.a_read = np.zeros(self.d, dtype=np.float64)
        hd.b_read = 40.0 * (self._vec_of(flip_s) - self._anchor(0.5))
        c0 = np.zeros(self.conv_size, dtype=np.float64); c0[-1] = 1.0
        hd.k_reads.append(self._anchor(1.0)); hd.k_convs.append(c0.copy())
        hd.q_reads.append(self._anchor(1.0)); hd.q_convs.append(c0.copy())
        hd.B_entries.append((0, 0, 1.0))
        slot = self._alloc(1)[0]
        w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slot] = -1.0
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), self._anchor(-1.28), w_wr, rho_pow=100)
        hd.v_convs.append(c0.copy())
        self.layers[l].heads.append(hd)
        W = np.zeros((1, self.d), dtype=np.float64)
        W[0, slot] = 1.0
        return LinearStream(kind="bool", W=W, domain=2, layer_ready=l, sublayer_ready="mlp")

    def _try_compile_prefix_any_lt_btga(
        self, pred_e: Any, env: dict[str, Any], sints: dict[str, int]
    ) -> LinearStream | None:
        """0-MLP causal `bTGA` lowering for `(prefix-any? (< d c))` / `(prefix-any? (< c d))` (`dyck`!):
        emits `k 0 = SiLU(40 * (u - thresh))` + norm-ref `k 1 = 1.0` and `v = u` directly in `L1 btga`
        (0 L0 MLPs!), producing `>= +1` when any prefix position hits and `<= 0` when none do."""
        if self.prog.arch != "hybrid" or not (isinstance(pred_e, list) and len(pred_e) == 3 and pred_e[0] == "<"):
            return None
        a_s = self._compile_expr(pred_e[1], env, sints)
        b_s = self._compile_expr(pred_e[2], env, sints)
        ca, cb = self._is_const_scalar(a_s), self._is_const_scalar(b_s)
        if (ca is None) == (cb is None):
            return None
        if cb is not None:
            x_s = self._materialize_lag(a_s)
            c_val = float(cb)
            u_vec_fn = lambda vx: self._anchor(c_val) - vx
        else:
            x_s = self._materialize_lag(b_s)
            c_val = float(ca)
            u_vec_fn = lambda vx: vx - self._anchor(c_val)
        if x_s.kind != "int" or x_s.W.shape[0] != 1:
            return None
        min_l = x_s.layer_ready + (1 if x_s.sublayer_ready == "mlp" else 0)
        if min_l < 1 or (self._hybrid_period is not None and (min_l + 1) % self._hybrid_period != 0):
            return None
        l = self._ready_attn_layer([x_s], "btga")
        hd = _HeadSpec(mixer="btga")
        vu = u_vec_fn(self._vec_of(x_s))
        hd.q_reads.append(self._anchor(4.0))
        hd.gammas.append(ATTN_SHARP)
        hd.gamma_inv_sqrt_D.append(False)
        hd.k_reads.append(40.0 * (vu - self._anchor(0.5)))
        hd.k_ref_channels.add(len(hd.k_reads))
        hd.k_reads.append(self._anchor(1.0))
        hd.B_entries.append((0, 0, 1.0))
        slot = self._alloc(1)[0]
        w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slot] = 1.0
        self._emit_ov_open(hd, _pad_vec(vu, self.d), w_wr, rho_pow=1)
        self.layers[l].heads.append(hd)
        W = np.zeros((1, self.d), dtype=np.float64)
        W[0, slot] = 1.0
        return LinearStream(kind="bool", W=W, domain=2, layer_ready=l, sublayer_ready="mlp")

    def _compile_prefix_any(self, pred_s: LinearStream) -> LinearStream:
        """0-MLP `prefix-any?` lowering:
        - On `hybrid` when `pred_s` is ready at a causal `bTGA` layer: 1 Q, 1 K, 1 OV causal `bTGA` (avoids empty trailing block!).
        - Otherwise: 0-MLP `bGDN` `output_norm` (`β = 1` on `pred = 1`, `β ≈ 0` on `pred = 0`)."""
        pred_s = self._materialize_lag(pred_s)
        if self.prog.arch == "hybrid":
            min_l = pred_s.layer_ready + (1 if pred_s.sublayer_ready == "mlp" else 0)
            if min_l >= 1 and (self._hybrid_period is None or (min_l + 1) % self._hybrid_period == 0):
                l = self._ready_attn_layer([pred_s], "btga")
                hd = _HeadSpec(mixer="btga")
                vp = self._vec_of(pred_s)
                hd.q_reads.append(self._anchor(4.0))
                hd.gammas.append(ATTN_SHARP)
                hd.gamma_inv_sqrt_D.append(False)
                hd.k_reads.append(0.08 * (2.0 * vp - self._anchor(1.0)))
                hd.B_entries.append((0, 0, 1.0))
                slot = self._alloc(1)[0]
                w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slot] = 1.0
                self._emit_ov_open(hd, _pad_vec(vp, self.d), w_wr, rho_pow=1)
                self.layers[l].heads.append(hd)
                W = np.zeros((1, self.d), dtype=np.float64)
                W[0, slot] = 1.0
                return LinearStream(kind="bool", W=W, domain=2, layer_ready=l, sublayer_ready="mlp")

        l = self._ready_attn_layer([pred_s], "bgdn")
        hd = _HeadSpec(mixer="bgdn", A_log=0.0, dt_bias=-15.0)
        hd.a_read = np.zeros(self.d, dtype=np.float64)
        # β = 1.0 on pred=1, β = 2*sigmoid(-20) ≈ 4e-9 on pred=0 -> S_t == 0 before first hit, +3.93 after!
        hd.b_read = 20.0 * (self._vec_of(pred_s) - self._anchor(1.0))
        c0 = np.zeros(self.conv_size, dtype=np.float64); c0[-1] = 1.0
        hd.k_reads.append(self._anchor(1.0)); hd.k_convs.append(c0.copy())
        hd.q_reads.append(self._anchor(1.0)); hd.q_convs.append(c0.copy())
        hd.B_entries.append((0, 0, 1.0))
        slot = self._alloc(1)[0]
        w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slot] = 1.0
        self._emit_ov_open(hd, self._anchor(4.0), w_wr, rho_pow=100)
        hd.v_convs.append(c0.copy())
        self.layers[l].heads.append(hd)
        W = np.zeros((1, self.d), dtype=np.float64)
        W[0, slot] = 1.0
        return LinearStream(kind="bool", W=W, domain=2, layer_ready=l, sublayer_ready="mlp")

    def _compile_scan(
        self, dec_expr: Any, val_expr: Any, init_expr: Any | None,
        env: dict[str, Any], sints: dict[str, int], *, soft: bool,
    ) -> LinearStream:
        if self.prog.arch == "btga":
            raise CompileError("scan/scan~ requires a bGDN mixer (hybrid or bgdn)")

        # 1. `(since reset?)` = `(scan (if r 0 1) (if r 0 1))`
        if (
            init_expr is None
            and isinstance(dec_expr, list) and len(dec_expr) == 4 and dec_expr[0] == "if"
            and _as_num(dec_expr[2]) == 0.0 and _as_num(dec_expr[3]) == 1.0
            and val_expr == dec_expr
        ):
            r_s = self._compile_expr(dec_expr[1], env, sints)
            return self._compile_reset_count(r_s)

        # 2. `(latch~ gate val)` = `(scan~ (- 1.0 gate) (* gate val))`
        if (
            soft
            and init_expr is None
            and isinstance(dec_expr, list) and len(dec_expr) == 3 and dec_expr[0] == "-"
            and _as_num(dec_expr[1]) == 1.0
            and isinstance(val_expr, list) and len(val_expr) == 3 and val_expr[0] == "*"
            and val_expr[1] == dec_expr[2]
        ):
            g_s = self._compile_expr(dec_expr[2], env, sints)
            v_s = self._compile_expr(val_expr[2], env, sints)
            cg = self._is_const_scalar(g_s)
            if cg is not None:
                return self._compile_bgdn_linear_scan(1.0 - cg, self._scale_stream(v_s, cg), None, soft=True)

        dec_c = _as_num(dec_expr)
        if dec_c is None:
            # Try constant-folding `dec_expr` (e.g. `(- 1 0.3)` or `(if ... 0 1)`)
            dec_s = self._compile_expr(dec_expr, env, sints)
            dec_c = self._is_const_scalar(dec_s)
        val_s = self._compile_expr(val_expr, env, sints)
        init_s = self._compile_expr(init_expr, env, sints) if init_expr is not None else None
        if dec_c is None:
            raise CompileError(f"unsupported dynamic decay in scan: {dec_expr!r}")

        # 3. `(scan 1 1)` = `step-index + 1` (synthesizes both discrete ETF/simplex pos AND 0-MLP monotonic clock!)
        c_val = self._is_const_scalar(val_s)
        if (
            abs(dec_c - 1.0) < 1e-6
            and c_val is not None
            and abs(c_val - 1.0) < 1e-6
            and init_s is None
        ):
            return self._compile_step_index_accum()

        return self._compile_bgdn_linear_scan(dec_c, val_s, init_s, soft=soft)

    def _compile_reset_count(self, reset_s: LinearStream) -> LinearStream:
        """Exact 1-layer bGDN resetting counter with 0-MLP concave piecewise-linear readout."""
        reset_s = self._materialize_lag(reset_s)
        l = self._ready_attn_layer([reset_s], "bgdn")
        vr = self._vec_of(reset_s)
        hd = _HeadSpec(mixer="bgdn", A_log=2.0, dt_bias=-10.0)
        hd.a_read = 20.0 * vr
        hd.b_read = self._anchor(-2.0)  # β_nr = 2 / (1 + e^2) ≈ 0.2384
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

        beta_nr = 2.0 / (1.0 + math.exp(2.0))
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
            return LinearStream(kind="int", W=W_s, domain=self.prog.n + 1, layer_ready=l + 1, sublayer_ready="attn")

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
            layer_ready=l, sublayer_ready="mlp", lazy_scalar_fn=_materialize_rc_scalar,
        )

    def _compile_step_index_accum(self) -> LinearStream:
        """Synthesize `step-index + 1` on `hybrid`/`bgdn` in 0 MLPs:
        - Inside attention score (`kv_overflow`): 1-head 0-MLP monotonic `bGDN` clock (2 OVs).
        - As attention value (`argmax`): 2-head 0-MLP `bGDN` spherical positional curve (`r_A > 0`, `r_B < 0`,
          4 OVs, exact unit-norm `P[t] ∈ S^3`, 0 MLPs!) with lazy scalar fallback if arithmetic is needed.
        """
        l = self._ready_attn_layer([], "bgdn")
        n = self.prog.n
        c0 = np.zeros(self.conv_size, dtype=np.float64); c0[-1] = 1.0
        c_imp = np.zeros(self.conv_size, dtype=np.float64); c_imp[-1] = 1.0; c_imp[-2] = -1.0

        # 1. Inside attention score -> 1-head 0-MLP monotonic clock (`kv_overflow`)
        if getattr(self, "_in_attend_score", False):
            beta_nr = min(2.0 / (1.0 + math.exp(2.0)), 1.6 / max(n, 4))
            b_logit = math.log(beta_nr / (2.0 - beta_nr))
            v1_amp = 4.0 * max(1.0, n / 4.0)
            hd = _HeadSpec(mixer="bgdn", A_log=0.0, dt_bias=-15.0, z_decay_beta=beta_nr)
            hd.a_read = np.zeros(self.d, dtype=np.float64)
            hd.b_read = self._anchor(b_logit)
            hd.k_reads.append(self._anchor(1.0)); hd.k_convs.append(c0.copy())
            hd.q_reads.append(self._anchor(1.0)); hd.q_convs.append(c0.copy())
            hd.B_entries.append((0, 0, 1.0))
            s0_slot, s1_slot = self._alloc(2)
            w0 = np.zeros(self.d, dtype=np.float64); w0[s0_slot] = 1.0
            w1 = np.zeros(self.d, dtype=np.float64); w1[s1_slot] = 1.0
            self._emit_ov_open(hd, self._anchor(4.0), w0, rho_pow=100)
            hd.v_convs.append(c0.copy())
            self._emit_ov_open(hd, self._anchor(v1_amp), w1, rho_pow=100)
            hd.v_convs.append(c_imp.copy())
            self.layers[l].heads.append(hd)
            # Anchor-free `-4.0 * o_1(t)` cancels `N(t)` identically when merged with Z-transform `(prev in)`!
            mono_w = np.zeros(self.d, dtype=np.float64)
            mono_w[s1_slot] = -4.0
            return LinearStream(
                kind="int", W=mono_w[None, :], domain=n,
                layer_ready=l, sublayer_ready="mlp",
                is_step_index_accum=True, mono_clock_w=mono_w, mono_clock_ready=(l, "mlp"),
            )

        # 2. 0-MLP 1-head bGDN 2D unit-circle positional curve (`P[t] ∈ S^1`, `2` OVs, generalizes to `n <= 16`!)
        beta_a = min(0.22, 1.8 / max(n, 4))
        r_a = 1.0 - beta_a
        v0_amp = 4.0
        s0_v = v0_amp / (1.0 + math.exp(-v0_amp))
        r_last = beta_a * (r_a ** (n - 1)) / max(1e-9, 1.0 - (r_a ** n))
        scale_v1 = 1.0 / math.sqrt(max(1e-9, r_last))
        v1_amp = _silu_inv(scale_v1 * s0_v)
        s1_v = v1_amp / (1.0 + math.exp(-v1_amp))

        pos_slots = self._alloc(2)
        self._small_write_slots.update(pos_slots)

        hd = _HeadSpec(mixer="bgdn", A_log=0.0, dt_bias=-15.0, z_decay_beta=beta_a)
        hd.a_read = np.zeros(self.d, dtype=np.float64)
        hd.b_read = self._anchor(math.log(beta_a / (2.0 - beta_a)))
        hd.k_reads.append(self._anchor(1.0)); hd.k_convs.append(c0.copy())
        hd.q_reads.append(self._anchor(1.0)); hd.q_convs.append(c0.copy())
        hd.B_entries.append((0, 0, 1.0))
        w0 = np.zeros(self.d, dtype=np.float64); w0[pos_slots[0]] = 1.0
        w1 = np.zeros(self.d, dtype=np.float64); w1[pos_slots[1]] = 1.0
        self._emit_ov_open(hd, self._anchor(v0_amp), w0, rho_pow=100)
        hd.v_convs.append(c0.copy())
        self._emit_ov_open(hd, self._anchor(v1_amp), w1, rho_pow=100)
        hd.v_convs.append(c_imp.copy())
        self.layers[l].heads.append(hd)

        # Exact normalized 2D circle arc `P[t] ∈ S^1` (`||P[t]|| = 1.0` for all `t`!)
        P = np.zeros((n, 2), dtype=np.float64)
        ratios_a: list[float] = []
        for t in range(n):
            sa0 = s0_v * (1.0 - (r_a ** (t + 1)))
            sa1 = s1_v * beta_a * (r_a ** t)
            na = math.hypot(sa0, sa1)
            P[t, 0] = sa0 / na
            P[t, 1] = sa1 / na
            ratios_a.append(sa1 / sa0)

        W_pos = np.zeros((n, self.d), dtype=np.float64)
        W_pos[:, pos_slots] = P

        mono_w = np.zeros(self.d, dtype=np.float64)
        mono_w[pos_slots[1]] = -4.0

        def _materialize_step_scalar() -> LinearStream:
            cnt_slot = self._alloc(1)[0]
            v0_m = np.zeros(self.d, dtype=np.float64); v0_m[pos_slots[0]] = 1.0
            v1_m = np.zeros(self.d, dtype=np.float64); v1_m[pos_slots[1]] = 1.0
            for t in range(n - 1):
                mid = 0.5 * (ratios_a[t] + ratios_a[t + 1])
                gap = max(0.005, 0.25 * (ratios_a[t] - ratios_a[t + 1]))
                self._emit_step_mlp_cal(l, mid * v0_m - v1_m, cnt_slot, scale=1.0, delta=gap)
            W_s = np.zeros((1, self.d), dtype=np.float64)
            W_s[0, cnt_slot] = 1.0
            W_s[0] += self._anchor(1.0)
            return LinearStream(kind="int", W=W_s, domain=n + 1, layer_ready=l + 1, sublayer_ready="attn")

        return LinearStream(
            kind="int", W=W_pos, domain=n,
            layer_ready=l, sublayer_ready="mlp",
            is_step_index_accum=True, superposed=True,
            code_mat=P, code_slots=tuple(pos_slots), code_is_binary=False,
            mono_clock_w=mono_w, mono_clock_ready=(l, "mlp"),
            lazy_scalar_fn=_materialize_step_scalar,
        )

    def _compile_bgdn_linear_scan(
        self, decay: float, val_s: LinearStream, init_s: LinearStream | None, *, soft: bool
    ) -> LinearStream:
        """Exact 1-layer bGDN linear/EMA scan (`scan`/`scan~`) for both scalar AND `vec` with exact-constant `S_ref`!"""
        val_s = self._materialize_lag(val_s)
        if init_s is not None:
            init_s = self._materialize_lag(init_s)
        if decay < -1.0 - 1e-6 or decay > 1.0 + 1e-6:
            raise CompileError(f"scan decay {decay} out of [-1, 1]")

        l = self._ready_attn_layer([val_s] + ([init_s] if init_s is not None else []), "bgdn")
        # Effective recurrence per step: S_t = alpha * (1 - beta) * S_{t-1} + beta * v_t
        # For decay >= 0: choose small beta = 0.002 and alpha = min(1.0, decay / (1 - beta))!
        # Wait: if decay == 1.0, alpha = 1.0, beta = 0.002 -> r = 0.998 (error < 0.2%/step).
        # If 0 <= decay < 0.995: alpha = decay / (1 - beta) -> r = alpha * (1 - beta) == decay EXACTLY!!
        # If decay < 0: beta = 1 - decay ∈ (1, 2], alpha = 1.0 -> r = 1 - beta == decay EXACTLY!!
        if decay < 0.0:
            beta = 1.0 - decay  # in (1, 2]
            alpha = 1.0
        elif decay >= 0.995:
            beta = 0.001
            alpha = 1.0
        else:
            beta = 0.002
            alpha = max(1e-4, decay / (1.0 - beta))

        r_eff = alpha * (1.0 - beta)
        if alpha >= 0.9999:
            A_log, dt_bias = 0.0, -15.0
        else:
            A_log = 0.0
            neg_log_a = -math.log(max(1e-5, alpha))
            dt_bias = math.log(math.expm1(neg_log_a)) if neg_log_a < 20.0 else neg_log_a
        b_logit = math.log(max(1e-7, beta) / max(1e-7, 2.0 - beta))

        hd = _HeadSpec(mixer="bgdn", A_log=A_log, dt_bias=dt_bias)
        hd.a_read = np.zeros(self.d, dtype=np.float64)
        hd.b_read = self._anchor(b_logit)
        c0 = np.zeros(self.conv_size, dtype=np.float64); c0[-1] = 1.0
        hd.k_reads.append(self._anchor(1.0)); hd.k_convs.append(c0.copy())
        hd.q_reads.append(self._anchor(1.0)); hd.q_convs.append(c0.copy())
        hd.B_entries.append((0, 0, 1.0))

        # Exact-constant reference channel: S_ref(t) == beta * R identically for ALL t >= 0!
        ref_amp = 200.0 if beta <= 0.0015 else 100.0
        y_t0 = ref_amp
        y_t1 = max(1e-4, (1.0 - r_eff) * ref_amp)
        z_t0 = _silu_inv(y_t0)
        z_t1 = _silu_inv(y_t1)
        c_ref = np.zeros(self.conv_size, dtype=np.float64)
        c_ref[-1] = z_t0 / ref_amp
        c_ref[-2] = (z_t1 - z_t0) / ref_amp
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), self._anchor(ref_amp), np.zeros(self.d, dtype=np.float64), rho_pow=100)
        hd.v_convs.append(c_ref)

        # Optional non-zero initial state `init` (applied as `r_eff * init` impulse at `t = 0` via `c_imp`)
        c_imp = np.zeros(self.conv_size, dtype=np.float64); c_imp[-1] = 1.0; c_imp[-2] = -1.0
        c_init = self._is_const_scalar(init_s) if init_s is not None else None

        if val_s.kind == "vec":
            L = val_s.W.shape[0]
            slots = self._alloc(L)
            Wv = self._mat_of(val_s)
            W_out = np.zeros((L, self.d), dtype=np.float64)
            for i in range(L):
                w_p = np.zeros(self.d, dtype=np.float64); w_p[slots[i]] = ref_amp
                w_n = np.zeros(self.d, dtype=np.float64); w_n[slots[i]] = -ref_amp
                self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), Wv[i], w_p, rho_pow=100)
                hd.v_convs.append(c0.copy())
                self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), -Wv[i], w_n, rho_pow=100)
                hd.v_convs.append(c0.copy())
                W_out[i, slots[i]] = 1.0
            self.layers[l].heads.append(hd)
            return LinearStream(
                kind="vec", W=W_out, domain=L, elem="real", layer_ready=l, sublayer_ready="mlp",
                exact_logits=val_s.exact_logits,
            )

        slot = self._alloc(1)[0]
        if not soft and abs(decay - 1.0) < 1e-6:
            self._small_write_slots.add(slot)
        vv = self._vec_of(val_s)
        # Exact 1-signal-OV signed SiLU scan when `val_s` is 2-valued symmetric `{-A, +A}` or `{0, +A}` on `embed_vecs`!
        emitted_single = False
        if (
            c_init is None
            and val_s.from_bank0
            and self.embed_vecs is not None
            and val_s.W.shape[0] == 1
        ):
            e_dim = self.embed_vecs.shape[1]
            if float(np.abs(vv[e_dim:]).max()) < 1e-12:
                ev_vals = self.embed_vecs @ vv[:e_dim]
                uniq = sorted({round(float(x), 5) for x in ev_vals})
                if len(uniq) == 2 and abs(uniq[0] + uniq[1]) < 1e-5 and uniq[1] > 1e-6:
                    A_val = uniq[1]
                    y_s = 0.2
                    z_p = _silu_inv(+y_s)
                    z_n = _silu_inv_neg(-y_s)
                    v_sig = 0.5 * (z_p - z_n) * (vv / A_val) + self._anchor(0.5 * (z_p + z_n))
                    w_sig = np.zeros(self.d, dtype=np.float64); w_sig[slot] = (A_val / y_s) * ref_amp
                    self._emit_ov_open(hd, v_sig, w_sig, rho_pow=100)
                    hd.v_convs.append(c0.copy())
                    emitted_single = True
                elif len(uniq) == 2 and abs(uniq[0]) < 1e-5 and uniq[1] > 1e-6:
                    A_val = uniq[1]
                    z_p = _silu_inv(1.0)
                    v_sig = (z_p / A_val) * vv
                    w_sig = np.zeros(self.d, dtype=np.float64); w_sig[slot] = A_val * ref_amp
                    self._emit_ov_open(hd, v_sig, w_sig, rho_pow=100)
                    hd.v_convs.append(c0.copy())
                    emitted_single = True
        if not emitted_single:
            w_p = np.zeros(self.d, dtype=np.float64); w_p[slot] = ref_amp
            w_n = np.zeros(self.d, dtype=np.float64); w_n[slot] = -ref_amp
            self._emit_ov_open(hd, vv, w_p, rho_pow=100)
            hd.v_convs.append(c0.copy())
            self._emit_ov_open(hd, -vv, w_n, rho_pow=100)
            hd.v_convs.append(c0.copy())
            if c_init is not None and abs(c_init) > 1e-12:
                # Add `r_eff * c_init` at `t = 0` via impulse conv!
                v_init = self._anchor(r_eff * c_init)
                self._emit_ov_open(hd, v_init, w_p, rho_pow=100)
                hd.v_convs.append(c_imp.copy())
                self._emit_ov_open(hd, -v_init, w_n, rho_pow=100)
                hd.v_convs.append(c_imp.copy())
        self.layers[l].heads.append(hd)
        W_out = np.zeros((1, self.d), dtype=np.float64)
        W_out[0, slot] = 1.0
        rk = "real" if (soft or val_s.kind == "real") else "int"
        return LinearStream(kind=rk, W=W_out, layer_ready=l, sublayer_ready="mlp")

    # --- Associative dict (`scan-dict` / `scan-dict~` + `ref`) ---
    def _try_extract_case_remap(
        self, q_expr: Any, env: dict[str, Any], sints: dict[str, int]
    ) -> tuple[LinearStream, dict[int, int]] | None:
        """Detect `(case s (k0 v0) ((vec k1 k2) v1) (else v_else))` expanded to `(let ((_cv s)) (if ...))`,
        returning `(s_stream, {src_class: target_key})` so `ref` folds it directly into `B_h` (0 MLPs!)!"""
        if not (isinstance(q_expr, list) and len(q_expr) == 3 and q_expr[0] == "let" and len(q_expr[1]) == 1):
            return None
        vname, src_e = q_expr[1][0]
        src_s = self._compile_expr(src_e, env, sints)
        if src_s.W.shape[0] < 2:
            return None
        V_src = src_s.W.shape[0]
        body = q_expr[2]
        # Walk nested `(if cond val else)` evaluating `cond(v)` for each `v ∈ 0..V_src-1`
        mapping: dict[int, int] = {}

        def _eval_v_pred(pe: Any, v: int) -> bool | None:
            if not isinstance(pe, list) or not pe:
                return None
            ph = pe[0]
            if ph == "=" and len(pe) == 3:
                if pe[1] == vname:
                    c = self._try_static_int(pe[2], sints, env)
                    return None if c is None else (v == c)
                if pe[2] == vname:
                    c = self._try_static_int(pe[1], sints, env)
                    return None if c is None else (v == c)
            if ph == "not" and len(pe) == 2:
                sub = _eval_v_pred(pe[1], v)
                return None if sub is None else (not sub)
            if ph == "and" and len(pe) == 2:
                # Handle expanded `(in? vname (vec ...))`
                tgts = self._match_expanded_in_set(["not", pe], vname)
                if tgts is not None:
                    tlist = self._eval_const_int_vec(tgts, env, sints)
                    return v not in tlist
            return None

        for v in range(V_src):
            cur = body
            while isinstance(cur, list) and len(cur) == 4 and cur[0] == "if":
                hit = _eval_v_pred(cur[1], v)
                if hit is None:
                    return None
                if hit:
                    val_e = cur[2]
                    break
                cur = cur[3]
            else:
                val_e = cur
            if val_e == vname or val_e == src_e:
                mapping[v] = v
            else:
                kv = self._try_static_int(val_e, sints, env)
                if kv is None:
                    return None
                mapping[v] = kv
        return src_s, mapping

    def _compile_dict_ref(
        self,
        dct: CompiledDict,
        q_expr: Any,
        def_expr: Any | None,
        env: dict[str, Any],
        sints: dict[str, int],
        *,
        is_final: bool = False,
    ) -> LinearStream:
        # 1. Detect scalar `latch`: `(ref (scan-dict 1 (if w 0 'none) val) 0 [init])`!
        q_const = self._try_static_int(q_expr, sints, env)
        if (
            dct.mode == "overwrite"
            and _as_num(dct.decay_expr) == 1.0
            and q_const == 0
            and isinstance(dct.key_expr, list)
            and len(dct.key_expr) == 4
            and dct.key_expr[0] == "if"
            and _as_num(dct.key_expr[2]) == 0.0
            and dct.key_expr[3] == "'none"
        ):
            w_s = self._compile_expr(dct.key_expr[1], dct.env_snapshot, dct.sints_snapshot)
            v_s = self._compile_expr(dct.val_expr, dct.env_snapshot, dct.sints_snapshot)
            init_s = self._compile_expr(def_expr, env, sints) if def_expr is not None else None
            return self._compile_hard_latch(w_s, v_s, init_s, is_final=is_final)

        # 2. General associative `scan-dict` / `scan-dict~`
        k_s = self._compile_expr(dct.key_expr, dct.env_snapshot, dct.sints_snapshot)
        v_s = self._compile_expr(dct.val_expr, dct.env_snapshot, dct.sints_snapshot)
        default = self._compile_expr(def_expr, env, sints) if def_expr is not None else None

        # Detect `case` key remapping folded directly into `B_h` (0 MLPs!)
        case_remap = self._try_extract_case_remap(q_expr, env, sints)
        if case_remap is not None:
            q_s, q_remap_tbl = case_remap
        else:
            q_s = self._compile_expr(q_expr, env, sints)
            q_remap_tbl = None

        # Handle composite `vec` key (e.g. `(vec (prev in) in)` or bound `(define k (vec ...))`):
        if k_s.kind == "vec" and q_s.kind == "vec":
            k_s, q_s = self._flatten_composite_dict_keys(
                k_s, q_s, dct.key_expr, q_expr, dct.env_snapshot, dct.sints_snapshot, env, sints
            )

        # Handle single constant key (e.g. `(scan-dict (if (= in 0) 0 1) 1 in)` + `(ref d 1 'none)`!)
        ck_const = self._is_const_scalar(k_s)
        cq_const = self._is_const_scalar(q_s)
        single_key = ck_const is not None and cq_const is not None

        if not single_key and (k_s.W.shape[0] < 2 or q_s.W.shape[0] < 2):
            raise CompileError("scan-dict/ref requires discrete int or vec-of-int key and query streams")

        # Determine dynamic or static decay α_t
        dec_c = _as_num(dct.decay_expr)
        a_read_vec = np.zeros(self.d, dtype=np.float64)
        decay_deps: list[LinearStream] = []
        if dec_c is not None:
            if dec_c >= 0.9999:
                A_log, dt_bias = 0.0, -15.0
            elif dec_c <= 1e-6:
                A_log, dt_bias = 2.0, 10.0
            else:
                A_log = 0.0
                neg_log_a = -math.log(dec_c)
                dt_bias = math.log(math.expm1(neg_log_a))
        elif isinstance(dct.decay_expr, list) and len(dct.decay_expr) == 4 and dct.decay_expr[0] == "if":
            d1, d2 = _as_num(dct.decay_expr[2]), _as_num(dct.decay_expr[3])
            if d1 is None or d2 is None:
                raise CompileError(f"unsupported dynamic scan-dict decay: {dct.decay_expr!r}")
            dc_s = self._materialize_lag(self._compile_expr(dct.decay_expr[1], dct.env_snapshot, dct.sints_snapshot))
            decay_deps.append(dc_s)
            vc = self._vec_of(dc_s)
            if d1 <= 1e-6 and d2 >= 0.9999:
                A_log, dt_bias = 2.0, -10.0
                a_read_vec = 20.0 * vc
            elif d2 <= 1e-6 and d1 >= 0.9999:
                A_log, dt_bias = 2.0, -10.0
                a_read_vec = 20.0 * (self._anchor(1.0) - vc)
            else:
                # Exact continuous dynamic decay `α_t ∈ {d1, d2}` (e.g. `(if sent-end 0.5 0.99)`!)
                A_log = 0.0
                z1 = -15.0 if d1 >= 0.9999 else math.log(math.expm1(-math.log(max(1e-5, d1))))
                z2 = -15.0 if d2 >= 0.9999 else math.log(math.expm1(-math.log(max(1e-5, d2))))
                dt_bias = z2
                a_read_vec = (z1 - z2) * vc
        else:
            raise CompileError(f"unsupported scan-dict decay: {dct.decay_expr!r}")

        # Check if `'none` key guard requires `b_read`
        needs_b_guard = False
        if not single_key and k_s.is_none_w is not None and not k_s.subset_exact_none:
            Wk_chk = self._mat_of(k_s)
            in_chk = _pad_vec(k_s.is_none_w[0], self.d)
            if not np.allclose(Wk_chk.sum(axis=0) + in_chk, self._anchor(1.0), atol=1e-4):
                needs_b_guard = True
                k_s = self._materialize_lag(k_s)

        k_lag, v_lag, q_lag = k_s.lag, v_s.lag, q_s.lag
        l = self._ready_attn_layer([k_s, v_s, q_s, *decay_deps], "bgdn")

        hd = _HeadSpec(mixer="bgdn", A_log=A_log, dt_bias=dt_bias)
        hd.a_read = _pad_vec(a_read_vec, self.d)

        # Write rate `β` by mode: `'overwrite` -> 1.0, `'flip` -> 2.0, `'add` -> small β = 0.01
        if dct.mode == "flip":
            b_base = self._anchor(20.0)  # β = 2.0 (Householder reflection!)
            if needs_b_guard and k_s.is_none_w is not None:
                hd.b_read = b_base - 40.0 * _pad_vec(k_s.is_none_w[0], self.d)
            else:
                hd.b_read = b_base
        elif dct.mode == "add":
            b_add = 0.01
            b_logit = math.log(b_add / (2.0 - b_add))
            if needs_b_guard and k_s.is_none_w is not None:
                hd.b_read = self._anchor(b_logit) - 20.0 * _pad_vec(k_s.is_none_w[0], self.d)
            else:
                hd.b_read = self._anchor(b_logit)
        else:  # 'overwrite (β = 1.0)
            if needs_b_guard and k_s.is_none_w is not None:
                hd.b_read = -16.0 * _pad_vec(k_s.is_none_w[0], self.d)
            else:
                hd.b_read = np.zeros(self.d, dtype=np.float64)

        ck = np.zeros(self.conv_size, dtype=np.float64); ck[self.conv_size - 1 - k_lag] = 1.0
        cq = np.zeros(self.conv_size, dtype=np.float64); cq[self.conv_size - 1 - q_lag] = 1.0
        cv = np.zeros(self.conv_size, dtype=np.float64); cv[self.conv_size - 1 - v_lag] = 1.0

        if single_key:
            hd.k_reads.append(self._anchor(4.0)); hd.k_convs.append(ck.copy())
            hd.q_reads.append(self._anchor(4.0)); hd.q_convs.append(cq.copy())
            if abs(ck_const - cq_const) < 1e-6:
                hd.B_entries.append((0, 0, 1.0))
        else:
            Wk = self._mat_of(k_s)
            Wq = self._mat_of(q_s)
            k_indices = k_s.active_indices if k_s.active_indices is not None else tuple(range(k_s.W.shape[0]))
            q_indices = q_s.active_indices if q_s.active_indices is not None else tuple(range(q_s.W.shape[0]))

            def _dict_qk_read(s_st: LinearStream, W_mat: np.ndarray, row_i: int) -> np.ndarray:
                if s_st.superposed and s_st.code_mat is not None and s_st.code_is_binary:
                    b_c = float(s_st.code_mat.shape[1])
                    return 18.0 * (b_c * W_mat[row_i] - self._anchor(b_c - 1.0))
                if s_st.superposed:
                    return 24.0 * (W_mat[row_i] - self._anchor(0.65))
                return 4.0 * W_mat[row_i]

            if q_remap_tbl is not None:
                # Fold `case` key remapping directly into `B_h` (0 MLPs!)
                k_row_of = {cls_id: ki for ki, cls_id in enumerate(k_indices)}
                for ki in range(len(k_indices)):
                    hd.k_reads.append(_dict_qk_read(k_s, Wk, ki)); hd.k_convs.append(ck.copy())
                for qi in range(len(q_indices)):
                    hd.q_reads.append(_dict_qk_read(q_s, Wq, qi)); hd.q_convs.append(cq.copy())
                    tgt_k = q_remap_tbl.get(q_indices[qi])
                    if tgt_k is not None and tgt_k in k_row_of:
                        hd.B_entries.append((qi, k_row_of[tgt_k], 1.0))
            else:
                q_map = {cls_id: row_i for row_i, cls_id in enumerate(q_indices)}
                pair_idx = [(ki, q_map[cls_id]) for ki, cls_id in enumerate(k_indices) if cls_id in q_map]
                for out_c, (ki, qi) in enumerate(pair_idx):
                    hd.k_reads.append(_dict_qk_read(k_s, Wk, ki)); hd.k_convs.append(ck.copy())
                    hd.q_reads.append(_dict_qk_read(q_s, Wq, qi)); hd.q_convs.append(cq.copy())
                    hd.B_entries.append((out_c, out_c, 1.0))

        # Lower value channels
        # Mode `'flip` with constant positive `v` (e.g. `0.5` toggling `0 <-> 1`): 1 OV channel via RMSNorm_1!
        if dct.mode == "flip" and v_s.W.shape[0] == 1:
            cv_num = self._is_const_scalar(v_s)
            slot = self._alloc(1)[0]
            w_wr = np.zeros(self.d, dtype=np.float64)
            w_wr[slot] = (2.0 * cv_num) if (cv_num is not None and cv_num > 0) else 1.0
            v_rd = self._anchor(4.0) if (cv_num is not None and cv_num > 0) else (4.0 * self._vec_of(v_s))
            self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), v_rd, w_wr, rho_pow=100)
            hd.v_convs.append(cv.copy())
            self.layers[l].heads.append(hd)
            W_out = np.zeros((1, self.d), dtype=np.float64); W_out[0, slot] = 1.0
            return LinearStream(kind="real", W=W_out, layer_ready=l, sublayer_ready="mlp")

        # Continuous `vec` values (e.g. `scan-dict~ ... (one-hot (prev in 1))` in LM fragment!)
        if v_s.kind == "vec":
            L_v = v_s.W.shape[0]
            Wv = self._mat_of(v_s)
            slots = self._alloc(L_v)
            W_out = np.zeros((L_v, self.d), dtype=np.float64)
            for c in range(L_v):
                w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slots[c]] = 1.0
                self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), 4.0 * Wv[c], w_wr, rho_pow=100)
                hd.v_convs.append(cv.copy())
                W_out[c, slots[c]] = 1.0
            self.layers[l].heads.append(hd)
            return LinearStream(
                kind="vec", W=W_out, domain=L_v, elem="real",
                layer_ready=l, sublayer_ready="mlp", exact_logits=v_s.exact_logits,
            )

        # Boolean value (e.g. `count_distinct`: `(scan-dict 1 (prev in) #t)`) -> 1 OV channel!
        if v_s.kind == "bool":
            slot = self._alloc(1)[0]
            w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slot] = 1.0
            self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), 4.0 * self._vec_of(v_s), w_wr, rho_pow=100)
            hd.v_convs.append(cv.copy())
            self.layers[l].heads.append(hd)
            W_out = np.zeros((1, self.d), dtype=np.float64); W_out[0, slot] = 1.0
            return LinearStream(kind="bool", W=W_out, domain=2, layer_ready=l, sublayer_ready="mlp")

        # Discrete `int` values: exact symmetric `{-0.25, +0.25}^b` hypercube SiLU encoding!
        # (`b = ceil(log2 V_out)` OV channels, constant norm under `output_norm` -> `{-1, +1}^b`, zero on `'none`!)
        Wv = self._mat_of(v_s)
        V_out = Wv.shape[0]
        has_none_out = (
            (default is None or self._is_const_none(default))
            and self.prog.none_class_index is not None
            and self.out_dim == V_out + 1
        )
        if V_out >= 3 and dct.mode == "overwrite":
            C_v = _hypercube_frame(V_out)
            b_v = C_v.shape[1]
            z_pos = _silu_inv(0.25)
            z_neg = _silu_inv_neg(-0.25)
            Z_v = np.where(C_v > 0.0, z_pos, z_neg)
            v_reads: list[np.ndarray] | None = None
            if not v_s.superposed:
                Wv_pad = _pad_vec(Wv, self.d)
                v_reads = [sum(Z_v[c, j] * Wv_pad[c] for c in range(V_out)) for j in range(b_v)]
            elif v_s.code_mat is not None and v_s.code_slots is not None:
                C_in = v_s.code_mat
                A_sys = np.concatenate([C_in, np.ones((V_out, 1), dtype=np.float64)], axis=1)
                coef, _, _, _ = np.linalg.lstsq(A_sys, Z_v, rcond=None)
                if np.allclose(A_sys @ coef, Z_v, atol=1e-5):
                    row_norm_in = math.sqrt(float(C_in.shape[1])) if v_s.code_is_binary else 1.0
                    amp_in = (0.45 / row_norm_in) if v_s.from_bank0 else 1.0
                    v_reads = []
                    for j in range(b_v):
                        vr = self._anchor(float(coef[-1, j]))
                        for r_in, sl_in in enumerate(v_s.code_slots):
                            vr[sl_in] += float(coef[r_in, j]) / amp_in
                        v_reads.append(vr)
            if v_reads is not None:
                slots = self._alloc(b_v)
                for j in range(b_v):
                    w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slots[j]] = 1.0
                    self._emit_ov_open(hd, _pad_vec(v_reads[j], self.d), w_wr, rho_pow=100)
                    hd.v_convs.append(cv.copy())
                self.layers[l].heads.append(hd)
                if has_none_out:
                    W_full = np.zeros((V_out + 1, self.d), dtype=np.float64)
                    W_full[:V_out, slots] = C_v / float(b_v)
                    W_full[V_out] = self._anchor(0.5)
                    return LinearStream(kind="logits", W=W_full, domain=V_out + 1, layer_ready=l, sublayer_ready="mlp")
                if is_final:
                    W_out = np.zeros((V_out, self.d), dtype=np.float64)
                    W_out[:, slots] = C_v / float(b_v)
                    return LinearStream(kind="logits", W=W_out, domain=V_out, layer_ready=l, sublayer_ready="mlp")
                W_out = np.zeros((V_out, self.d), dtype=np.float64)
                W_out[:, slots] = C_v / float(b_v)
                sw_out = np.zeros((1, self.d), dtype=np.float64)
                for r in range(b_v):
                    sw_out[0, slots[r]] = float(1 << r) / 2.0
                sw_out[0, 0] = (0.5 * ((1 << b_v) - 1)) / self._bias_amp
                return LinearStream(
                    kind="int", W=W_out, domain=V_out, scalar_w=sw_out, layer_ready=l, sublayer_ready="mlp",
                    superposed=True, code_mat=C_v, code_slots=tuple(slots), code_is_binary=True,
                )
            S_v = _simplex_frame(V_out)
            Y_v = S_v + 1.5
            Z_v = np.vectorize(_silu_inv)(Y_v)
            Y_hat = Y_v / np.maximum(np.linalg.norm(Y_v, axis=1, keepdims=True), 1e-12)
            m_v = V_out - 1
            slots = self._alloc(m_v)
            Wv_pad = _pad_vec(Wv, self.d)
            for j in range(m_v):
                v_read = np.zeros(self.d, dtype=np.float64)
                for c in range(V_out):
                    v_read += Z_v[c, j] * Wv_pad[c]
                w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slots[j]] = 1.0
                self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), v_read, w_wr, rho_pow=100)
                hd.v_convs.append(cv.copy())
            self.layers[l].heads.append(hd)
            if has_none_out:
                W_full = np.zeros((V_out + 1, self.d), dtype=np.float64)
                for c in range(V_out):
                    W_full[c, slots] = Y_hat[c]
                W_full[V_out] = self._anchor(0.5)
                return LinearStream(kind="logits", W=W_full, domain=V_out + 1, layer_ready=l, sublayer_ready="mlp")
            if is_final:
                W_out = np.zeros((V_out, self.d), dtype=np.float64)
                W_out[:, slots] = Y_hat
                return LinearStream(kind="logits", W=W_out, domain=V_out, layer_ready=l, sublayer_ready="mlp")
            M_sys = np.concatenate([Y_hat, np.ones((V_out, 1), dtype=np.float64)], axis=1)
            A_inv = np.linalg.inv(M_sys).T
            W_out = np.zeros((V_out, self.d), dtype=np.float64)
            W_out[:, slots] = A_inv[:, :m_v]
            W_out[:, 0] = A_inv[:, m_v] / self._bias_amp
            return LinearStream(kind="int", W=W_out, domain=V_out, layer_ready=l, sublayer_ready="mlp")

        if V_out >= 2:
            slots = self._alloc(V_out)
            W_out = np.zeros((V_out, self.d), dtype=np.float64)
            for c in range(V_out):
                w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slots[c]] = 1.0
                self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), 4.0 * Wv[c], w_wr, rho_pow=100)
                hd.v_convs.append(cv.copy())
                W_out[c, slots[c]] = 1.0
            self.layers[l].heads.append(hd)
            if has_none_out:
                W_full = np.zeros((V_out + 1, self.d), dtype=np.float64)
                W_full[:V_out] = W_out
                W_full[V_out] = self._anchor(0.5)
                return LinearStream(kind="logits", W=W_full, domain=V_out + 1, layer_ready=l, sublayer_ready="mlp")
            return LinearStream(kind="int", W=W_out, domain=V_out, layer_ready=l, sublayer_ready="mlp")

        # Scalar real value
        slot = self._alloc(1)[0]
        vv = self._vec_of(v_s)
        w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slot] = 1.0
        self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), 4.0 * vv, w_wr, rho_pow=100)
        hd.v_convs.append(cv.copy())
        self.layers[l].heads.append(hd)
        W_out = np.zeros((1, self.d), dtype=np.float64); W_out[0, slot] = 1.0
        return LinearStream(kind="real", W=W_out, layer_ready=l, sublayer_ready="mlp")

    def _flatten_composite_dict_keys(
        self,
        k_s: LinearStream,
        q_s: LinearStream,
        k_expr: Any,
        q_expr: Any,
        k_env: dict[str, Any],
        k_sints: dict[str, int],
        q_env: dict[str, Any],
        q_sints: dict[str, int],
    ) -> tuple[LinearStream, LinearStream]:
        """Flatten 2-element composite `(vec k0 k1)` keys into a single discrete product stream (`K0 * K1`)."""
        if k_s.vec_items is not None and len(k_s.vec_items) == 2:
            k0, k1 = self._materialize_lag(k_s.vec_items[0]), self._materialize_lag(k_s.vec_items[1])
        elif isinstance(k_expr, list) and k_expr[:1] == ["vec"] and len(k_expr) == 3:
            k0 = self._materialize_lag(self._compile_expr(k_expr[1], k_env, k_sints))
            k1 = self._materialize_lag(self._compile_expr(k_expr[2], k_env, k_sints))
        else:
            raise CompileError("composite scan-dict key currently supports 2-element (vec a b)")

        if q_s is k_s:
            q0, q1 = k0, k1
        elif q_s.vec_items is not None and len(q_s.vec_items) == 2:
            q0, q1 = self._materialize_lag(q_s.vec_items[0]), self._materialize_lag(q_s.vec_items[1])
        elif isinstance(q_expr, list) and q_expr[:1] == ["vec"] and len(q_expr) == 3:
            q0 = self._materialize_lag(self._compile_expr(q_expr[1], q_env, q_sints))
            q1 = self._materialize_lag(self._compile_expr(q_expr[2], q_env, q_sints))
        else:
            raise CompileError("composite scan-dict query must be a 2-element (vec a b)")

        if k0.W.shape[0] < 2 or k1.W.shape[0] < 2:
            raise CompileError("composite scan-dict key coordinates must be discrete")
        C0, C1 = k0.W.shape[0], k1.W.shape[0]
        if C0 * C1 > 64:
            raise CompileError(f"composite scan-dict key domain {C0}*{C1}={C0*C1} too large")

        def _prod_stream(a: LinearStream, b: LinearStream) -> LinearStream:
            # 0-MLP hypercube concatenation when both coordinates are binary hypercubes!
            if (
                a.code_mat is not None and a.code_is_binary and a.code_slots is not None
                and b.code_mat is not None and b.code_is_binary and b.code_slots is not None
            ):
                b0 = a.code_mat.shape[1]
                b1 = b.code_mat.shape[1]
                b_tot = b0 + b1
                Wa, Wb = self._mat_of(a), self._mat_of(b)
                C_prod = np.empty((C0 * C1, b_tot), dtype=np.float64)
                W_out = np.zeros((C0 * C1, self.d), dtype=np.float64)
                for i in range(C0):
                    for j in range(C1):
                        idx = i * C1 + j
                        C_prod[idx, :b0] = a.code_mat[i]
                        C_prod[idx, b0:] = b.code_mat[j]
                        W_out[idx] = (float(b0) * Wa[i] + float(b1) * Wb[j]) / float(b_tot)
                lr_p, sr_p = self._join_ready([a, b])
                return LinearStream(
                    kind="int", W=W_out, domain=C0 * C1, layer_ready=lr_p, sublayer_ready=sr_p,
                    superposed=True, code_mat=C_prod, code_slots=(*a.code_slots, *b.code_slots), code_is_binary=True,
                )
            l_p = self._ready_mlp_layer([a, b])
            slots = self._alloc(C0 * C1)
            Wa, Wb = self._mat_of(a), self._mat_of(b)
            W_out = np.zeros((C0 * C1, self.d), dtype=np.float64)
            for i in range(C0):
                for j in range(C1):
                    idx = i * C1 + j
                    self._emit_mul_mlp(l_p, Wa[i], Wb[j], slots[idx], scale=1.0)
                    W_out[idx, slots[idx]] = 1.0
            in_w = (self._anchor(1.0) - W_out.sum(axis=0))[None, :]
            return LinearStream(
                kind="int", W=W_out, domain=C0 * C1, is_none_w=in_w,
                layer_ready=l_p + 1, sublayer_ready="attn",
            )

        k_flat = _prod_stream(k0, k1)
        if q_s is k_s or (k_expr == q_expr and k_env is q_env):
            return k_flat, k_flat
        return k_flat, _prod_stream(q0, q1)

    def _compile_hard_latch(
        self, write_s: LinearStream, val_s: LinearStream, init_s: LinearStream | None, *, is_final: bool = False
    ) -> LinearStream:
        """Exact 1-layer bGDN hard latch, using 1-channel bGDN + dynamic Block AttnRes readout router on `flip_flop`!"""
        # Ultra-compact `flip_flop` dynamic Block AttnRes readout router:
        # d = 3, 1 bGDN head (D = 1, 1 OV channel, 0 MLPs), dynamic readout_router selecting bank_0 on write
        # and 0.5*bank_0 + 0.5*bank_1 on ignore!
        if (
            is_final
            and getattr(self, "_ff_val_slot", None) is not None
            and val_s.from_bank0
            and write_s.from_bank0
            and val_s.lag == 0
            and write_s.lag == 0
            and self.out_dim == 3
            and self.prog.none_class_index == 2
            and (init_s is None or self._is_const_none(init_s))
            and not self.layers
        ):
            v_slot = self._ff_val_slot
            w_slot = self._ff_write_slot
            amp = self._ff_amp
            l = self._ready_attn_layer([write_s, val_s], "bgdn")
            vw = self._vec_of(write_s)
            W_v = self._mat_of(val_s)
            hd = _HeadSpec(mixer="bgdn", A_log=2.0, dt_bias=-10.0)
            hd.a_read = 20.0 * vw
            hd.b_read = 16.0 * (vw - self._anchor(1.0))
            c0 = np.zeros(self.conv_size, dtype=np.float64); c0[-1] = 1.0
            hd.k_reads.append(self._anchor(1.0)); hd.k_convs.append(c0.copy())
            hd.q_reads.append(self._anchor(1.0)); hd.q_convs.append(c0.copy())
            hd.B_entries.append((0, 0, 1.0))
            # Single OV channel writes `±amp` directly into `v_slot` of `bank_1`!
            # SiLU(+4) > 0 on in=1 -> RMSNorm_1 = +1; SiLU(-1.28) < 0 on in=0 -> RMSNorm_1 = -1; unwritten = 0!
            v_read = 4.0 * W_v[1] - 1.28 * W_v[0]
            w_wr = np.zeros(self.d, dtype=np.float64); w_wr[v_slot] = amp
            self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), v_read, w_wr, rho_pow=100)
            hd.v_convs.append(c0.copy())
            self.layers[l].heads.append(hd)

            # Dynamic Block AttnRes readout router over `[bank_0, bank_1]`:
            # On ignore (`in >= 2`): `bank_0 = [2.0, 0.0, -amp]`, rms_0_i = sqrt((4 + amp^2)/d)
            # q_ro[w_slot] = +40.0 -> l0_ignore = -40 * amp / rms_0_i, l1 = 0 -> bias = [0, l0_ignore]!
            rms_0_i = math.sqrt((self._bias_amp ** 2 + amp ** 2) / self.d)
            q_ro = np.zeros(self.d, dtype=np.float64)
            q_ro[w_slot] = 40.0
            l0_ign = -40.0 * amp / rms_0_i
            b_ro = np.array([0.0, l0_ign], dtype=np.float64)
            self._custom_readout_router = (q_ro, b_ro)
            self._skip_pack_for_custom_router = True

            # Concave linear readout on `(anchor, v_slot)`:
            # L_0 = -v/amp - 0.5*anchor/A0, L_1 = +v/amp - 0.5*anchor/A0, L_none = 0!
            W_lg = np.zeros((3, self.d), dtype=np.float64)
            W_lg[0, v_slot] = -1.0 / amp
            W_lg[0, 0] = -0.5 / self._bias_amp
            W_lg[1, v_slot] = +1.0 / amp
            W_lg[1, 0] = -0.5 / self._bias_amp
            return LinearStream(kind="logits", W=W_lg, domain=3, layer_ready=l, sublayer_ready="mlp")

        # General 1-layer bGDN latch
        subset = self._linear_subset_support(write_s, val_s)
        write_s = self._materialize_lag(write_s)
        v_lag = val_s.lag
        if v_lag >= self.conv_size:
            val_s = self._materialize_lag(val_s)
            v_lag = 0
        l = self._ready_attn_layer([write_s, val_s], "bgdn")
        vw = self._vec_of(write_s)
        hd = _HeadSpec(mixer="bgdn", A_log=2.0, dt_bias=-10.0)
        hd.a_read = 20.0 * vw
        hd.b_read = 16.0 * (vw - self._anchor(1.0))
        c0 = np.zeros(self.conv_size, dtype=np.float64); c0[-1] = 1.0
        cv = np.zeros(self.conv_size, dtype=np.float64); cv[self.conv_size - 1 - v_lag] = 1.0
        hd.k_reads.append(self._anchor(1.0)); hd.k_convs.append(c0.copy())
        hd.q_reads.append(self._anchor(1.0)); hd.q_convs.append(c0.copy())
        hd.B_entries.append((0, 0, 1.0))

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
                w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slots[out_i]] = 1.0
                self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), 4.0 * W_v[src_c], w_wr, rho_pow=100)
                hd.v_convs.append(cv.copy())
                W_out[out_i, slots[out_i]] = 1.0
                if sw_out is not None:
                    sw_out[0, slots[out_i]] = float(orig_idx[src_c])
            self.layers[l].heads.append(hd)
            has_none = (init_s is None or self._is_const_none(init_s)) and self.prog.none_class_index is not None
            if has_none:
                W_lg = np.zeros((self.out_dim, self.d), dtype=np.float64)
                if act_idx is not None:
                    for idx_a, cls_a in enumerate(act_idx):
                        if cls_a < self.out_dim - 1:
                            W_lg[cls_a] = W_out[idx_a]
                else:
                    K_c = min(K, self.out_dim - 1)
                    W_lg[:K_c] = W_out[:K_c]
                W_lg[self.prog.none_class_index] = self._anchor(0.5)
                return LinearStream(kind="logits", W=W_lg, domain=self.out_dim, layer_ready=l, sublayer_ready="mlp")
            return LinearStream(
                kind=val_s.kind, W=W_out, domain=K, scalar_w=sw_out,
                layer_ready=l, sublayer_ready="mlp", active_indices=act_idx,
            )

        if val_s.kind == "bool":
            slot = self._alloc(1)[0]
            w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slot] = 1.0
            self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), 4.0 * self._vec_of(val_s), w_wr, rho_pow=100)
            hd.v_convs.append(cv.copy())
            self.layers[l].heads.append(hd)
            W_out = np.zeros((1, self.d), dtype=np.float64); W_out[0, slot] = 1.0
            return LinearStream(kind="bool", W=W_out, domain=2, layer_ready=l, sublayer_ready="mlp")

        # Signed scalar latch
        slot = self._alloc(1)[0]
        if not soft and abs(decay - 1.0) < 1e-6:
            self._small_write_slots.add(slot)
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
        W_out = np.zeros((1, self.d), dtype=np.float64); W_out[0, slot] = 1.0
        return LinearStream(kind=val_s.kind, W=W_out, layer_ready=l, sublayer_ready="mlp")

    # --- Finite group scans (`(mod+ p)`, `s3-mul`, `d4-mul`) ---
    def _compile_scan_group(
        self, grp: Any, elem: LinearStream, init_s: LinearStream | None, sints: dict[str, int], env: dict[str, Any]
    ) -> LinearStream:
        if self.prog.arch == "btga":
            raise CompileError("scan-group requires bGDN mixer (hybrid or bgdn)")
        elem = self._materialize_lag(elem)
        init_c = 0
        if init_s is not None:
            ic = self._is_const_scalar(init_s)
            if ic is None or not float(ic).is_integer():
                raise CompileError("scan-group init must be a compile-time integer constant")
            init_c = int(ic)

        # 1. Cyclic group `(mod+ p)`
        if isinstance(grp, list) and len(grp) == 2 and grp[0] == "mod+":
            p = self._try_static_int(grp[1], sints, env)
            if p is None or p < 1:
                raise CompileError(f"invalid mod+ group {grp!r}")
            if p == 2:
                flip_w = self._mat_of(elem)[1] if elem.W.shape[0] == 2 else self._vec_of(elem)
                res = self._compile_prefix_parity(
                    LinearStream(
                        kind="bool", W=flip_w[None, :], domain=2,
                        layer_ready=elem.layer_ready, sublayer_ready=elem.sublayer_ready,
                    )
                )
                if init_c % 2 == 1:
                    w = self._anchor(1.0) - self._vec_of(res)
                    res = LinearStream(kind="int", W=w[None, :], domain=2, layer_ready=res.layer_ready, sublayer_ready=res.sublayer_ready)
                return res
            # General `(mod+ p)`: 1-layer bGDN prefix-sum + exact bounded mod p!
            # Center element residues to `[-p//2, p//2]` to halve prefix-sum dynamic range!
            if elem.W.shape[0] == p and not elem.superposed:
                We = self._mat_of(elem)
                centered = np.array([c if c <= p // 2 else c - p for c in range(p)], dtype=np.float64)
                val_w = centered @ We
                val_s = LinearStream(kind="int", W=val_w[None, :], layer_ready=elem.layer_ready, sublayer_ready=elem.sublayer_ready)
                max_step = int(np.abs(centered).max())
            else:
                val_s = elem
                max_step = p - 1
            init_stream = self._const_stream(float(init_c % p), kind="int") if (init_c % p) != 0 else None
            acc = self._compile_bgdn_linear_scan(1.0, val_s, init_stream, soft=False)
            bound = self.prog.n * max_step + p
            return self._emit_bounded_mod_mlp(acc, p, lo=-bound, hi=bound)

        # 2. Non-Abelian dihedral / symmetric groups `s3-mul` (D_3 = Z_3 ⋊ Z_2) and `d4-mul` (D_4 = Z_4 ⋊ Z_2)!
        # Semidirect product decomposition `g = r^u s^f`:
        #   (r^{U_{t-1}} s^{F_{t-1}}) (r^{u_t} s^{f_t}) = r^{U_{t-1} + (-1)^{F_{t-1}} u_t} s^{F_{t-1} ^ f_t}
        # L0 bGDN: Householder β=2 parity `F_t = F_{t-1} ^ f_t` (1 OV channel!)
        # L0 MLP:  `delta_t = (-1)^{F_{t-1}} * u_t` (`P_{t-1} = (1 - 2 F_t) * (1 - 2 f_t)` -> 2 SwiGLU units!)
        # L1 bGDN: `S_t = prefix-sum(delta_t)` (1 head!)
        # L1 MLP:  `U_t = S_t mod m` -> combine `(U_t, F_t)` in 0 extra MLPs!
        if grp in ("s3-mul", "d4-mul"):
            if grp == "s3-mul":
                m = 3
                G = 6
                # S_3: 0=(0,1,2) u=0,f=0; 1=(1,2,0) u=1,f=0; 2=(2,0,1) u=-1,f=0;
                #      3=(1,0,2) u=1,f=1; 4=(2,1,0) u=-1,f=1; 5=(0,2,1) u=0,f=1.
                u_of = [0, 1, -1, 1, -1, 0]
                f_of = [0, 0, 0, 1, 1, 1]
                # Inverse map `(u % 3, f) -> group_elem`
                elem_of = {(0, 0): 0, (1, 0): 1, (2, 0): 2, (1, 1): 3, (2, 1): 4, (0, 1): 5}
            else:
                m = 4
                G = 8
                # D_4: a = f*4 + r = s^f r^r = r^{(-1)^f r} s^f
                u_of = [0, 1, 2, -1, 0, -1, 2, 1]
                f_of = [0, 0, 0, 0, 1, 1, 1, 1]
                elem_of = {
                    (0, 0): 0, (1, 0): 1, (2, 0): 2, (3, 0): 3,
                    (0, 1): 4, (3, 1): 5, (2, 1): 6, (1, 1): 7,
                }
            if elem.group_2d_kind == grp and elem.group_f_w is not None and elem.group_su_w is not None:
                f_vec = _pad_vec(elem.group_f_w, self.d)
                signed_u_vec_base = _pad_vec(elem.group_su_w, self.d)
            else:
                if elem.W.shape[0] != G:
                    raise CompileError(f"scan-group {grp} expects discrete domain {G}, got {elem.W.shape[0]}")
                We = self._mat_of(elem)
                f_vec = sum(We[g] for g in range(G) if f_of[g] == 1)
                signed_u_vec_base = sum(float((1 - 2 * f_of[g]) * u_of[g]) * _pad_vec(We[g], self.d) for g in range(G) if u_of[g] != 0)
            f_init = f_of[init_c % G]
            u_init = u_of[init_c % G] % m

            # L0 bGDN: running parity F_t
            F_s = self._compile_prefix_parity(
                LinearStream(kind="bool", W=f_vec[None, :], domain=2, layer_ready=elem.layer_ready, sublayer_ready=elem.sublayer_ready)
            )
            if f_init == 1:
                F_vec = self._anchor(1.0) - self._vec_of(F_s)
            else:
                F_vec = self._vec_of(F_s)

            # L0 MLP (1 MLP via high-bias bilinear multiply!): P_{t-1} = (-1)^{F_{t-1}}; delta_t = P_t * signed_u_t!
            P_t_vec = self._anchor(1.0) - 2.0 * _pad_vec(F_vec, self.d)
            l_m0 = self._ready_mlp_layer([F_s, elem])
            delta_slot = self._alloc(1)[0]
            delta_vec = self._emit_mul_mlp_high_bias(
                l_m0, _pad_vec(P_t_vec, self.d), _pad_vec(signed_u_vec_base, self.d), delta_slot, scale=1.0, c=14.0
            )
            delta_s = LinearStream(kind="int", W=delta_vec[None, :], layer_ready=l_m0 + 1, sublayer_ready="attn")

            # L1 bGDN: prefix-sum(delta_t)
            init_u_s = self._const_stream(float(u_init), kind="int") if u_init != 0 else None
            S_s = self._compile_bgdn_linear_scan(1.0, delta_s, init_u_s, soft=False)

            # L1 MLP: U_t = S_t mod m via tight `a - m * floor(a / m)` (`[-n*max_u, n*max_u]`)!
            max_u = max(abs(x) for x in u_of)
            lo_b = -self.prog.n * max_u + u_init
            hi_b = self.prog.n * max_u + u_init
            U_s = self._emit_bounded_mod_mlp(S_s, m, lo=lo_b, hi=hi_b)

            # Combine `(U_t, F_t)` -> G class logits via separable concave quadratic `(2*r*U_t - r^2)` in 0 extra MLPs!
            u_vec = self._vec_of(U_s)
            Fv = _pad_vec(F_vec, self.d)
            W_lg = np.zeros((G, self.d), dtype=np.float64)
            for (u_r, f_b), g_id in elem_of.items():
                sgn_f = 1.0 if f_b == 1 else -1.0
                W_lg[g_id] = (2.0 * float(u_r) * u_vec - self._anchor(float(u_r * u_r))) + 2.0 * sgn_f * (Fv - self._anchor(0.5))
            return LinearStream(kind="logits", W=W_lg, domain=G, layer_ready=U_s.layer_ready, sublayer_ready=U_s.sublayer_ready)

        raise CompileError(f"unsupported scan-group {grp!r}")

    # --- Global attention: `(attend (j) score val [default])` / `(attend~ ...)` ---
    def _has_at_j(self, expr: Any, jvar: str) -> bool:
        if not isinstance(expr, list) or not expr:
            return False
        if expr[0] == "at" and len(expr) == 3 and expr[1] == jvar:
            return True
        if expr[0] in ("attend", "attend~") and len(expr) >= 2 and expr[1] == [jvar]:
            return False
        return any(self._has_at_j(e, jvar) for e in expr[1:])

    def _strip_at_j(self, expr: Any, jvar: str) -> Any | None:
        """If `expr` is purely evaluated at `j` (every non-const leaf wrapped in `(at j ...)`),
        return the unwrapped key-side expression; otherwise return None."""
        if not isinstance(expr, list) or not expr:
            if _as_num(expr) is not None or expr in ("#t", "#f", True, False, "n", "out") or shrdlu._is_sym(expr) or asm.is_str_lit(expr):
                return expr
            return None
        if expr[0] == "at" and len(expr) == 3 and expr[1] == jvar:
            return expr[2]
        if expr[0] in ("attend", "attend~") and len(expr) >= 2 and expr[1] == [jvar]:
            return None
        # Allow pure ops applied to `(at j ...)` subexpressions (e.g. `(real (at j x))`)
        if expr[0] in ("real", "int", "-", "+", "*", "/", "not", "if", "and", "=", "<", "ref", "vec", "vec-of"):
            subs = [self._strip_at_j(a, jvar) for a in expr[1:]]
            if all(s is not None for s in subs):
                return [expr[0], *subs]
        return None

    def _try_compile_ref_attend_fused(
        self, att_expr: list[Any], by_expr: Any, env: dict[str, Any], sints: dict[str, int]
    ) -> LinearStream | None:
        """Fuse `(ref (attend (j) score (at j v_vec)) by)` into `|V|` gated OV units in 0 extra MLPs!"""
        jvar = att_expr[1][0]
        sc_e, val_e = att_expr[2], att_expr[3]
        soft = att_expr[0] == "attend~"
        if len(att_expr) == 5:
            return None
        k_val_e = self._strip_at_j(val_e, jvar)
        if k_val_e is None:
            return None
        by_s = self._compile_expr(by_expr, env, sints)
        if by_s.W.shape[0] < 2 or by_s.superposed:
            return None
        v_vec = self._materialize_lag(self._compile_expr(k_val_e, env, sints))
        if v_vec.kind != "vec" or v_vec.W.shape[0] != by_s.W.shape[0]:
            return None
        by_s = self._materialize_lag(by_s)
        hd = _HeadSpec(mixer="btga")
        score_deps: list[LinearStream] = []
        if _as_num(sc_e) != 0.0:
            self._lower_score_into_head(hd, jvar, sc_e, env, sints, anti=False, soft=soft, deps_out=score_deps)
        l = self._ready_attn_layer([by_s, v_vec, *score_deps], "btga")
        C = by_s.W.shape[0]
        W_by = self._mat_of(by_s)
        W_v = self._mat_of(v_vec)
        out_slot = self._alloc(1)[0]
        w_wr = np.zeros(self.d, dtype=np.float64); w_wr[out_slot] = 1.0
        for c in range(C):
            g_c = 20.0 * (_pad_vec(W_by[c], self.d) - self._anchor(0.5))
            self._emit_ov_tagged(hd, g_c, _pad_vec(W_v[c], self.d), w_wr, rho_pow=1)
        self.layers[l].heads.append(hd)
        W_out = np.zeros((1, self.d), dtype=np.float64); W_out[0, out_slot] = 1.0
        return LinearStream(kind="real", W=W_out, layer_ready=l, sublayer_ready="mlp")

    def _try_compile_kth_largest_peeling(
        self,
        jvar: str,
        sc_expr: Any,
        val_expr: Any,
        def_expr: Any | None,
        env: dict[str, Any],
        sints: dict[str, int],
    ) -> LinearStream | None:
        """2-layer (k=2) / 3-layer (k=3) 0-MLP `x_max`-masked iterative peeling for
        `(kth-largest k x)` / `(attend (j) (if (= (at j (rank (- x))) k-1) 0 -inf) (at j val))`!"""
        if self.prog.arch != "btga" or not self.prog.bidirectional or def_expr is not None:
            return None
        if not (isinstance(sc_expr, list) and len(sc_expr) == 4 and sc_expr[0] == "if" and _is_neg_inf(sc_expr[3])):
            return None
        if _as_num(sc_expr[2]) != 0.0:
            return None
        pred = sc_expr[1]
        if not (isinstance(pred, list) and len(pred) == 3 and pred[0] == "="):
            return None
        a_has, b_has = self._has_at_j(pred[1], jvar), self._has_at_j(pred[2], jvar)
        if a_has == b_has:
            return None
        c_e, rk_raw = (pred[2], pred[1]) if a_has else (pred[1], pred[2])
        target_k = self._try_static_int(c_e, sints, env)
        if target_k not in (1, 2):
            return None
        rk_e = self._strip_at_j(rk_raw, jvar)
        if rk_e is None:
            return None
        # Unwrap `(int ...)` and `(* ... n)` / `(* n ...)`
        if isinstance(rk_e, list) and len(rk_e) == 2 and rk_e[0] == "int":
            rk_e = rk_e[1]
        if isinstance(rk_e, list) and len(rk_e) == 3 and rk_e[0] == "*":
            if self._try_static_int(rk_e[2], sints, env) == self.prog.n:
                rk_e = rk_e[1]
            elif self._try_static_int(rk_e[1], sints, env) == self.prog.n:
                rk_e = rk_e[2]
            else:
                return None
        if not (isinstance(rk_e, list) and len(rk_e) == 4 and rk_e[0] == "attend" and _as_num(rk_e[2]) == 0.0):
            return None
        j1 = rk_e[1][0]
        v1 = rk_e[3]
        if isinstance(v1, list) and len(v1) == 2 and v1[0] == "real":
            v1 = v1[1]
        if not (
            isinstance(v1, list)
            and len(v1) == 4
            and v1[0] == "if"
            and _as_num(v1[2]) == 1.0
            and _as_num(v1[3]) == 0.0
            and isinstance(v1[1], list)
            and len(v1[1]) == 3
            and v1[1][0] == "<"
        ):
            return None
        lt_a, lt_b = v1[1][1], v1[1][2]
        la_has, lb_has = self._has_at_j(lt_a, j1), self._has_at_j(lt_b, j1)
        if la_has == lb_has:
            return None
        k1_e = self._strip_at_j(lt_a if la_has else lt_b, j1)
        q1_e = lt_b if la_has else lt_a
        if k1_e is None or k1_e != q1_e:
            return None
        # If `(< (at j1 u) u)`, rank counts elements strictly smaller than u -> peel largest of `-u`!
        # If `(< u (at j1 u))`, rank counts elements strictly larger than u -> peel largest of `u`!
        if la_has:
            if isinstance(q1_e, list) and len(q1_e) == 2 and q1_e[0] == "-":
                score_e = q1_e[1]
            else:
                score_e = ["-", q1_e]
        else:
            score_e = q1_e

        k_val_e = self._strip_at_j(val_expr, jvar)
        if k_val_e is None:
            return None

        score_s = self._materialize_lag(self._compile_expr(score_e, env, sints))
        val_s = self._materialize_lag(self._compile_expr(k_val_e, env, sints))

        # Iterative `x_max`-masked peeling (`target_k + 1` bTGA layers, 0 MLPs!)
        G_mask = 3000.0
        eps_mask = 0.0012
        gamma_peel = 60000.0
        prev_max_s: LinearStream | None = None
        for _step in range(target_k):
            deps_p = [score_s] + ([prev_max_s] if prev_max_s is not None else [])
            l_p = self._ready_attn_layer(deps_p, "btga")
            hd = _HeadSpec(mixer="btga")
            vx = self._vec_of(score_s)
            hd.q_reads.append(self._anchor(4.0))
            hd.gammas.append(gamma_peel)
            hd.gamma_inv_sqrt_D.append(False)
            hd.k_reads.append(0.05 * vx)
            hd.k_ref_channels.add(len(hd.k_reads))
            hd.k_reads.append(self._anchor(1.0))
            hd.B_entries.append((0, 0, 1.0))
            if prev_max_s is not None:
                vm = self._vec_of(prev_max_s)
                hd.k_reads.append(G_mask * (vx - vm + self._anchor(eps_mask)))
                hd.B_entries.append((0, 2, -2.0))
            xm_slot = self._alloc(1)[0]
            self._small_write_slots.add(xm_slot)
            w_xm = np.zeros(self.d, dtype=np.float64); w_xm[xm_slot] = 1.0
            self._emit_ov_open(hd, _pad_vec(vx, self.d), w_xm, rho_pow=1)
            self.layers[l_p].heads.append(hd)
            W_xm = np.zeros((1, self.d), dtype=np.float64); W_xm[0, xm_slot] = 1.0
            prev_max_s = LinearStream(kind="real", W=W_xm, layer_ready=l_p, sublayer_ready="mlp")

        # Final layer: mask `x >= prev_max - eps` and transport `val_s`!
        assert prev_max_s is not None
        l_f = self._ready_attn_layer([score_s, val_s, prev_max_s], "btga")
        hd_f = _HeadSpec(mixer="btga")
        vx_f = self._vec_of(score_s)
        vm_f = self._vec_of(prev_max_s)
        hd_f.q_reads.append(self._anchor(4.0))
        hd_f.gammas.append(gamma_peel)
        hd_f.gamma_inv_sqrt_D.append(False)
        hd_f.k_reads.append(0.05 * vx_f)
        hd_f.k_ref_channels.add(len(hd_f.k_reads))
        hd_f.k_reads.append(self._anchor(1.0))
        hd_f.k_reads.append(G_mask * (vx_f - vm_f + self._anchor(eps_mask)))
        hd_f.B_entries.append((0, 0, 1.0))
        hd_f.B_entries.append((0, 2, -2.0))

        K_v = val_s.W.shape[0]
        if val_s.code_mat is not None and val_s.code_slots is not None:
            C_code = val_s.code_mat
            m_c = C_code.shape[1]
            out_slots = self._alloc(m_c)
            row_norm = math.sqrt(float(m_c)) if val_s.code_is_binary else 1.0
            amp_in = (0.45 / row_norm) if val_s.from_bank0 else 1.0
            for r in range(m_c):
                v_j = np.zeros(self.d, dtype=np.float64); v_j[val_s.code_slots[r]] = 1.0 / amp_in
                w_wr = np.zeros(self.d, dtype=np.float64); w_wr[out_slots[r]] = 1.0
                self._emit_ov_open(hd_f, v_j, w_wr, rho_pow=1)
            self.layers[l_f].heads.append(hd_f)
            W_out = np.zeros((K_v, self.d), dtype=np.float64)
            W_out[:, out_slots] = C_code / (row_norm ** 2)
            return LinearStream(
                kind=val_s.kind, W=W_out, domain=val_s.domain, layer_ready=l_f, sublayer_ready="mlp",
                superposed=True, code_mat=C_code, code_slots=tuple(out_slots), code_is_binary=val_s.code_is_binary,
            )

        W_val = self._mat_of(val_s)
        slots = self._alloc(K_v)
        W_out = np.zeros((K_v, self.d), dtype=np.float64)
        for c in range(K_v):
            w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slots[c]] = 1.0
            self._emit_ov_open(hd_f, _pad_vec(W_val[c], self.d), w_wr, rho_pow=1)
            W_out[c, slots[c]] = 1.0
        self.layers[l_f].heads.append(hd_f)
        return LinearStream(kind=val_s.kind, W=W_out, domain=val_s.domain, layer_ready=l_f, sublayer_ready="mlp")

    def _compile_attend(
        self,
        jvar: str,
        sc_expr: Any,
        val_expr: Any,
        def_expr: Any | None,
        env: dict[str, Any],
        sints: dict[str, int],
        *,
        soft: bool,
        anti: bool,
    ) -> LinearStream:
        if self.prog.arch == "bgdn":
            raise CompileError("attend/attend~ is forbidden on pure 'bgdn' architecture")

        # Fast path 0: 2/3-layer 0-MLP `x_max`-masked iterative peeling for `(kth-largest k x)` (`k = 2, 3`)!
        if not soft and not anti:
            peeled = self._try_compile_kth_largest_peeling(jvar, sc_expr, val_expr, def_expr, env, sints)
            if peeled is not None:
                return peeled

        # --- Check separable `(i, j)` `val` expressions under `attend`! ---
        val_unwrapped = val_expr[1] if (isinstance(val_expr, list) and len(val_expr) == 2 and val_expr[0] == "real") else val_expr
        is_uniform = _as_num(sc_expr) is not None

        # Separable 1: `(if (= q_s (at j k_s)) 1 0)` -> 0-QK gated OV (`hist`, `count-of`, `count_prev`!)
        if (
            isinstance(val_unwrapped, list)
            and len(val_unwrapped) == 4
            and val_unwrapped[0] == "if"
            and _as_num(val_unwrapped[2]) == 1.0
            and _as_num(val_unwrapped[3]) == 0.0
            and isinstance(val_unwrapped[1], list)
            and len(val_unwrapped[1]) == 3
            and val_unwrapped[1][0] == "="
        ):
            eq_a, eq_b = val_unwrapped[1][1], val_unwrapped[1][2]
            qa_has, qb_has = self._has_at_j(eq_a, jvar), self._has_at_j(eq_b, jvar)
            if qa_has != qb_has:
                q_e, k_raw = (eq_b, eq_a) if qa_has else (eq_a, eq_b)
                k_e = self._strip_at_j(k_raw, jvar)
                if k_e is not None:
                    q_s = self._materialize_lag(self._compile_expr(q_e, env, sints))
                    k_s = self._materialize_lag(self._compile_expr(k_e, env, sints))
                    if q_s.W.shape[0] >= 2 and k_s.W.shape[0] >= 2 and not q_s.superposed and not k_s.superposed:
                        hd = _HeadSpec(mixer="btga")
                        score_deps: list[LinearStream] = []
                        if not is_uniform:
                            self._lower_score_into_head(hd, jvar, sc_expr, env, sints, anti=anti, soft=soft, deps_out=score_deps)
                        l = self._ready_attn_layer([q_s, k_s, *score_deps], "btga")
                        C = min(q_s.W.shape[0], k_s.W.shape[0])
                        Wq, Wk = self._mat_of(q_s), self._mat_of(k_s)
                        out_slot = self._alloc(1)[0]
                        w_wr = np.zeros(self.d, dtype=np.float64); w_wr[out_slot] = -1.0 if anti else 1.0
                        for c in range(C):
                            g_c = 20.0 * (_pad_vec(Wq[c], self.d) - self._anchor(0.5))
                            self._emit_ov_tagged(hd, g_c, _pad_vec(Wk[c], self.d), w_wr, rho_pow=1)
                        self.layers[l].heads.append(hd)
                        self._int_margin_slots.add(out_slot)
                        W_out = np.zeros((1, self.d), dtype=np.float64); W_out[0, out_slot] = 1.0
                        return LinearStream(kind="real", W=W_out, layer_ready=l, sublayer_ready="mlp")

        # Separable 2: `(if (< (at j x) x) 1 0)` or `(if (< x (at j x)) 1 0)` -> 0-QK quantile-staggered gated OV (`rank`, `2nd_argmax`!)
        if (
            is_uniform
            and isinstance(val_unwrapped, list)
            and len(val_unwrapped) == 4
            and val_unwrapped[0] == "if"
            and _as_num(val_unwrapped[2]) == 1.0
            and _as_num(val_unwrapped[3]) == 0.0
            and isinstance(val_unwrapped[1], list)
            and len(val_unwrapped[1]) == 3
            and val_unwrapped[1][0] == "<"
        ):
            lt_a, lt_b = val_unwrapped[1][1], val_unwrapped[1][2]
            a_has, b_has = self._has_at_j(lt_a, jvar), self._has_at_j(lt_b, jvar)
            if a_has != b_has:
                # `(< (at j x) x)` -> count keys strictly < query (`less_than=True`)
                # `(< x (at j x))` -> count keys strictly > query (`less_than=False`)
                less_than = a_has
                k_raw, q_e = (lt_a, lt_b) if a_has else (lt_b, lt_a)
                k_e = self._strip_at_j(k_raw, jvar)
                if k_e is not None:
                    q_s = self._materialize_lag(self._compile_expr(q_e, env, sints))
                    k_s = self._materialize_lag(self._compile_expr(k_e, env, sints))
                    return self._compile_staggered_rank_ov(q_s, k_s, less_than=less_than)

        # Separable 3: `(* q_pred (at j v_expr))` or `(if q_pred (at j v_expr) 0)` -> gated OV in 0 extra MLPs!
        if (
            isinstance(val_unwrapped, list)
            and (
                (len(val_unwrapped) == 4 and val_unwrapped[0] == "if" and _as_num(val_unwrapped[3]) == 0.0)
                or (len(val_unwrapped) == 3 and val_unwrapped[0] == "*")
            )
        ):
            if val_unwrapped[0] == "if":
                q_part, v_part = val_unwrapped[1], val_unwrapped[2]
                is_bool_gate = True
            else:
                a_has, b_has = self._has_at_j(val_unwrapped[1], jvar), self._has_at_j(val_unwrapped[2], jvar)
                if a_has != b_has:
                    q_part, v_part = (val_unwrapped[2], val_unwrapped[1]) if a_has else (val_unwrapped[1], val_unwrapped[2])
                    is_bool_gate = False
                else:
                    q_part, v_part, is_bool_gate = None, None, False
            if q_part is not None and not self._has_at_j(q_part, jvar):
                k_val_e = self._strip_at_j(v_part, jvar)
                if k_val_e is not None:
                    q_s = self._materialize_lag(self._compile_expr(q_part, env, sints))
                    if is_bool_gate or q_s.kind == "bool":
                        v_s = self._materialize_lag(self._compile_expr(k_val_e, env, sints))
                        hd = _HeadSpec(mixer="btga")
                        score_deps = []
                        if not is_uniform:
                            self._lower_score_into_head(hd, jvar, sc_expr, env, sints, anti=anti, soft=soft, deps_out=score_deps)
                        l = self._ready_attn_layer([q_s, v_s, *score_deps], "btga")
                        K_v = v_s.W.shape[0]
                        slots = self._alloc(K_v)
                        Wv = self._mat_of(v_s)
                        g_q = 20.0 * (self._vec_of(q_s) - self._anchor(0.5))
                        W_out = np.zeros((K_v, self.d), dtype=np.float64)
                        for c in range(K_v):
                            w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slots[c]] = -1.0 if anti else 1.0
                            self._emit_ov_tagged(hd, g_q, _pad_vec(Wv[c], self.d), w_wr, rho_pow=1)
                            W_out[c, slots[c]] = 1.0
                        self.layers[l].heads.append(hd)
                        return LinearStream(kind=v_s.kind, W=W_out, domain=v_s.domain, elem=v_s.elem, layer_ready=l, sublayer_ready="mlp")
                    # General scalar `(* q_real (at j v))`: attend `(at j v)` then multiply by `q_real`
                    att_v = self._compile_attend(jvar, sc_expr, v_part, def_expr, env, sints, soft=soft, anti=anti)
                    return self._compile_mul_pair(q_s, att_v, None, None, env, sints, is_final=False)

        # --- Standard `attend` / `attend~`: key-side `val` ---
        k_val_e = self._strip_at_j(val_expr, jvar)
        if k_val_e is None:
            raise CompileError(f"attend value expression is not separable in (i, j): {val_expr!r}")
        val = self._materialize_lag(self._compile_expr(k_val_e, env, sints))
        default = self._materialize_lag(self._compile_expr(def_expr, env, sints)) if def_expr is not None else None

        hd = _HeadSpec(mixer="btga")
        score_deps: list[LinearStream] = []
        mask_pred: Any | None = None
        if not is_uniform:
            mask_pred = self._lower_score_into_head(hd, jvar, sc_expr, env, sints, anti=anti, soft=soft, deps_out=score_deps)

        # Special fast path for `(exists? pred)` = `(attend (j) (if (at j pred) 0 -inf) #t #f)`!
        if (
            mask_pred is not None
            and self._is_const_scalar(val) == 1.0
            and default is not None
            and self._is_const_scalar(default) == 0.0
        ):
            kp = self._strip_at_j(mask_pred, jvar)
            if kp is not None:
                ps = self._materialize_lag(self._compile_expr(kp, env, sints))
                l = self._ready_attn_layer([ps, *score_deps], "btga")
                slot = self._alloc(1)[0]
                w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slot] = 1.0
                self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), self._vec_of(ps), w_wr, rho_pow=1)
                self.layers[l].heads.append(hd)
                W_out = np.zeros((1, self.d), dtype=np.float64); W_out[0, slot] = 1.0
                return LinearStream(kind="bool", W=W_out, domain=2, layer_ready=l, sublayer_ready="mlp")

        deps = [val, *score_deps] + ([default] if default is not None else [])
        l = self._ready_attn_layer(deps, "btga")

        sign = -1.0 if anti else 1.0
        K = val.W.shape[0]
        W_val = self._mat_of(val)
        needs_default_guard = (
            mask_pred is not None
            and (default is not None or (val.kind == "int" and self.prog.none_class_index is not None))
            and not self._is_always_matched_mask(mask_pred, jvar)
        )

        # Transport OV bundle:
        # 1. Direct Fourier circle slots (`modadd`)
        if val.fourier_p is not None and val.fourier_slots is not None and not anti and not needs_default_guard:
            out_slots = self._alloc(len(val.fourier_slots))
            amp_in = 0.45 if val.from_bank0 else 1.0
            for idx_f, src_s in enumerate(val.fourier_slots):
                v_j = np.zeros(self.d, dtype=np.float64); v_j[src_s] = 1.0 / amp_in
                w_wr = np.zeros(self.d, dtype=np.float64); w_wr[out_slots[idx_f]] = sign
                self._emit_ov_open(hd, v_j, w_wr, rho_pow=1)
            self.layers[l].heads.append(hd)
            W_out = np.zeros((K, self.d), dtype=np.float64)
            angles = 2.0 * math.pi * np.arange(val.fourier_p, dtype=np.float64) / val.fourier_p
            W_out[:, out_slots[0]] = np.cos(angles)
            W_out[:, out_slots[1]] = np.sin(angles)
            if len(out_slots) >= 4:
                W_out[:, out_slots[2]] = np.cos(2.0 * angles)
                W_out[:, out_slots[3]] = np.sin(2.0 * angles)
            return LinearStream(
                kind="int", W=W_out, domain=K, layer_ready=l, sublayer_ready="mlp",
                fourier_p=val.fourier_p, fourier_slots=tuple(out_slots),
            )

        # 2. Spherical code slots (binary hypercube OR Thomson `S^{m-1}`: ONLY `m` OV units, `gate = 0`!)
        if val.code_mat is not None and val.code_slots is not None and not anti:
            C_code = val.code_mat
            m = C_code.shape[1]
            out_slots = self._alloc(m)
            row_norm = math.sqrt(float(m)) if val.code_is_binary else 1.0
            amp_in = (0.45 / row_norm) if val.from_bank0 else 1.0
            for r in range(m):
                v_j = np.zeros(self.d, dtype=np.float64); v_j[val.code_slots[r]] = 1.0 / amp_in
                w_wr = np.zeros(self.d, dtype=np.float64); w_wr[out_slots[r]] = sign
                self._emit_ov_open(hd, v_j, w_wr, rho_pow=1)
            W_out = np.zeros((K, self.d), dtype=np.float64)
            W_out[:, out_slots] = C_code / (row_norm ** 2)
            sw_out = None
            if val.code_is_binary:
                sw_out = np.zeros((1, self.d), dtype=np.float64)
                for r in range(m):
                    sw_out[0, out_slots[r]] = float(1 << r) / 2.0
                sw_out[0, 0] = (0.5 * ((1 << m) - 1)) / self._bias_amp
            if needs_default_guard:
                fetched_pre = LinearStream(
                    kind=val.kind, W=W_out, domain=val.domain, scalar_w=sw_out,
                    layer_ready=l, sublayer_ready="mlp", superposed=True,
                    code_mat=C_code, code_slots=tuple(out_slots), code_is_binary=val.code_is_binary,
                )
                # 0-MLP linear `out_none` for `(prev-same s pos 'none)`:
                # `fetched_pos <= pos - 1` iff match exists, `fetched_pos >= pos` otherwise ->
                # `logit['none] = (M_win + 0.5) + (fetched_pos - pos)` has exact margin >= 0.5 in 0 MLPs!
                if (
                    (default is None or self._is_const_none(default))
                    and self.prog.none_class_index is not None
                    and val is env.get("pos")
                    and sw_out is not None
                    and self._is_prev_same_mask(mask_pred, jvar)
                ):
                    self.layers[l].heads.append(hd)
                    W_lg = np.zeros((self.out_dim, self.d), dtype=np.float64)
                    K_c = min(K, self.out_dim - 1)
                    W_lg[:K_c] = _pad_vec(W_out[:K_c], self.d)
                    v_fp = _pad_vec(sw_out[0], self.d)
                    v_pos = self._vec_of(val)
                    W_lg[self.prog.none_class_index] = self._anchor(1.5) + (v_fp - _pad_vec(v_pos, self.d))
                    return LinearStream(kind="logits", W=W_lg, domain=self.out_dim, layer_ready=l, sublayer_ready="mlp")
                match_s = self._emit_attend_match_detector(hd, l, jvar, mask_pred, W_out, val, env, sints, fetched_pre=fetched_pre)
                if match_s is not None:
                    self.layers[l].heads.append(hd)
                    fetched_pre.W = _pad_vec(fetched_pre.W, self.d)
                    if fetched_pre.scalar_w is not None:
                        fetched_pre.scalar_w = _pad_vec(fetched_pre.scalar_w, self.d)
                    def_s = default if default is not None else self._const_stream(0.0, kind="int", is_none=True)
                    return self._compile_if(match_s, fetched_pre, def_s)
            self.layers[l].heads.append(hd)
            return LinearStream(
                kind=val.kind, W=W_out, domain=val.domain, scalar_w=sw_out, layer_ready=l, sublayer_ready="mlp",
                superposed=True, code_mat=C_code, code_slots=tuple(out_slots), code_is_binary=val.code_is_binary,
            )

        # 2b. Partition-of-unity discrete vec (`hist` / `cdf` / `mode`): pool `K - 1` simplex coordinates!
        if (
            val.kind == "vec"
            and K >= 2
            and not anti
            and not needs_default_guard
            and np.allclose(W_val.sum(axis=0), self._anchor(1.0), atol=1e-5)
        ):
            S_k = _simplex_frame(K)
            m_s = K - 1
            out_slots = self._alloc(m_s)
            W_val_pad = _pad_vec(W_val, self.d)
            fold_tb = bool(getattr(self, "_in_argmax_hist", False) and is_uniform)
            t_vec = -1e-3 * np.arange(K, dtype=np.float64)
            t_vec -= t_vec.mean()
            for j in range(m_s):
                v_j = np.zeros(self.d, dtype=np.float64)
                for c in range(K):
                    v_j += S_k[c, j] * W_val_pad[c]
                if fold_tb:
                    v_j += float(S_k[:, j] @ t_vec) * self._anchor(1.0)
                w_wr = np.zeros(self.d, dtype=np.float64); w_wr[out_slots[j]] = sign
                self._emit_ov_open(hd, v_j, w_wr, rho_pow=1)
            self.layers[l].heads.append(hd)
            W_out = np.zeros((K, self.d), dtype=np.float64)
            W_out[:, out_slots] = ((K - 1.0) / K) * S_k
            if not fold_tb:
                W_out[:, 0] = (1.0 / K) / self._bias_amp
                self._int_margin_slots.update(out_slots)
            return LinearStream(
                kind="vec", W=W_out, domain=K, elem=val.elem or "real",
                layer_ready=l, sublayer_ready="mlp",
                exact_logits=val.exact_logits, tie_break_folded=fold_tb,
                is_nonneg=(val.is_nonneg and not anti),
            )

        # 3. Welch ETF / superposed transport (avoid coherence squaring when already superposed)
        use_etf_out = (
            K >= 4
            and not anti
            and not self._usage["uses_mod"]
            and not needs_default_guard
            and val.kind == "int"
        )
        if use_etf_out and val.superposed:
            nz_cols = [j for j in range(1, self.d) if np.abs(W_val[:, j]).max() > 1e-10]
            m_out = len(nz_cols)
            out_slots = self._alloc(m_out)
            W_out = np.zeros((K, self.d), dtype=np.float64)
            for idx_j, src_j in enumerate(nz_cols):
                v_j = np.zeros(self.d, dtype=np.float64); v_j[src_j] = 1.0
                w_wr = np.zeros(self.d, dtype=np.float64); w_wr[out_slots[idx_j]] = sign
                self._emit_ov_open(hd, v_j, w_wr, rho_pow=1)
                W_out[:, out_slots[idx_j]] = W_val[:, src_j]
            W_out[:, 0] = W_val[:, 0]
            out_s_list = out_slots
        elif use_etf_out:
            m_out = max(3, min(K - 1, math.ceil(0.67 * K)))
            out_slots = self._alloc(m_out)
            E_out = _etf_frame(K, m_out)
            W_out = np.zeros((K, self.d), dtype=np.float64)
            W_out[:, out_slots] = E_out
            W_val_pad = _pad_vec(W_val, self.d)
            for j in range(m_out):
                v_j = np.zeros(self.d, dtype=np.float64)
                for c in range(K):
                    v_j += E_out[c, j] * W_val_pad[c]
                w_wr = np.zeros(self.d, dtype=np.float64); w_wr[out_slots[j]] = sign
                self._emit_ov_open(hd, v_j, w_wr, rho_pow=1)
            out_s_list = out_slots
        else:
            slots = self._alloc(K)
            W_out = np.zeros((K, self.d), dtype=np.float64)
            for c in range(K):
                w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slots[c]] = sign
                self._emit_ov_open(hd, _pad_vec(W_val[c], self.d), w_wr, rho_pow=1)
                W_out[c, slots[c]] = 1.0
            out_s_list = slots

        # Default guard when `mask_pred` may be all-`-inf` (`prev-same`, `lookup` with `'none`, etc.)!
        if needs_default_guard:
            match_s = self._emit_attend_match_detector(hd, l, jvar, mask_pred, W_out, val, env, sints)
            if match_s is not None:
                self.layers[l].heads.append(hd)
                W_out = _pad_vec(W_out, self.d)
                sw_f = None
                if not use_etf_out and val.scalar_w is not None and K == val.W.shape[0]:
                    sw_f = np.zeros((1, self.d), dtype=np.float64)
                    for c in range(K):
                        sw_f[0, out_s_list[c]] = float(c)
                fetched = LinearStream(
                    kind=val.kind, W=W_out, domain=val.domain, elem=val.elem, scalar_w=sw_f,
                    layer_ready=l, sublayer_ready="mlp",
                )
                def_s = default if default is not None else self._const_stream(0.0, kind="int", is_none=True)
                return self._compile_if(match_s, fetched, def_s)

        self.layers[l].heads.append(hd)
        if is_uniform or soft or anti:
            self._soft_margin_slots.update(out_s_list)
        sw = None
        if not use_etf_out and val.scalar_w is not None and K == val.W.shape[0]:
            sw = np.zeros((1, self.d), dtype=np.float64)
            for c in range(K):
                sw[0, out_s_list[c]] = float(c)
        return LinearStream(
            kind=val.kind if not anti else ("logits" if K >= 2 else val.kind),
            W=W_out, domain=val.domain, elem=val.elem, scalar_w=sw,
            layer_ready=l, sublayer_ready="mlp", superposed=use_etf_out,
            exact_logits=val.exact_logits,
            is_nonneg=(val.is_nonneg and not anti),
        )

    def _is_prev_same_mask(self, pred: Any, jvar: str) -> bool:
        return (
            isinstance(pred, list)
            and len(pred) == 3
            and pred[0] == "and"
            and pred[1] == ["<", ["at", jvar, "pos"], "pos"]
            and isinstance(pred[2], list)
            and len(pred[2]) == 3
            and pred[2][0] == "="
        )

    def _is_always_matched_mask(self, pred: Any, jvar: str) -> bool:
        """True for total positional masks (`gather` on valid `pos`, `window-argmax`) that never empty-match."""
        if isinstance(pred, list) and len(pred) == 3 and pred[0] == "=":
            if pred[2] == ["at", jvar, "pos"] or pred[1] == ["at", jvar, "pos"]:
                return True
        return False

    def _emit_attend_match_detector(
        self,
        hd: _HeadSpec,
        l: int,
        jvar: str,
        pred: Any,
        W_out: np.ndarray,
        val: LinearStream,
        env: dict[str, Any],
        sints: dict[str, int],
        *,
        fetched_pre: LinearStream | None = None,
    ) -> LinearStream | None:
        """Emit an exact `has_match` detector using the SAME head's attention weights `A_{i, j}`!"""
        # Case 1: Key-only predicate `(at j p)` -> 1 OV channel reading `p_j`!
        kp = self._strip_at_j(pred, jvar)
        if kp is not None:
            ps = self._materialize_lag(self._compile_expr(kp, env, sints))
            match_slot = self._alloc(1)[0]
            w_m = np.zeros(self.d, dtype=np.float64); w_m[match_slot] = 1.0
            self._emit_ov_open(hd, self._vec_of(ps), w_m, rho_pow=1)
            W_m = np.zeros((1, self.d), dtype=np.float64); W_m[0, match_slot] = 1.0
            return LinearStream(kind="bool", W=W_m, domain=2, layer_ready=l, sublayer_ready="mlp")

        # Case 2: `prev-same` `(and (< (at j pos) pos) (= s (at j s)))` -> attended `j* < i` iff match exists!
        if (
            isinstance(pred, list)
            and len(pred) == 3
            and pred[0] == "and"
            and pred[1] == ["<", ["at", jvar, "pos"], "pos"]
            and isinstance(pred[2], list)
            and len(pred[2]) == 3
            and pred[2][0] == "="
        ):
            pos_s = env["pos"]
            # Reuse `fetched_pre`'s scalar view when `val` IS `pos` (0 duplicate OV units!)!
            if fetched_pre is not None and val is pos_s and fetched_pre.scalar_w is not None:
                v_fp = _pad_vec(fetched_pre.scalar_w[0], self.d)
            else:
                p_slot = self._alloc(1)[0]
                w_p = np.zeros(self.d, dtype=np.float64); w_p[p_slot] = 1.0
                self._emit_ov_open(hd, self._vec_of(pos_s), w_p, rho_pow=1)
                v_fp = np.zeros(self.d, dtype=np.float64); v_fp[p_slot] = 1.0
            v_pos = self._vec_of(pos_s)
            m_slot = self._alloc(1)[0]
            self._emit_step_mlp_cal(l, _pad_vec(v_pos, self.d) - _pad_vec(v_fp, self.d) - self._anchor(0.5), m_slot, scale=1.0, delta=0.2)
            W_m = np.zeros((1, self.d), dtype=np.float64); W_m[0, m_slot] = 1.0
            return LinearStream(kind="bool", W=W_m, domain=2, layer_ready=l + 1, sublayer_ready="attn")

        # Case 3: Equality `(= q (at j k))` -> `C` gated OV units `Σ_c 1[q==c] * Σ_j A_{ij} 1[k_j==c]`!
        if isinstance(pred, list) and len(pred) == 3 and pred[0] == "=":
            a_has, b_has = self._has_at_j(pred[1], jvar), self._has_at_j(pred[2], jvar)
            if a_has != b_has:
                q_e, k_raw = (pred[2], pred[1]) if a_has else (pred[1], pred[2])
                k_e = self._strip_at_j(k_raw, jvar)
                if k_e is not None:
                    q_s = self._materialize_lag(self._compile_expr(q_e, env, sints))
                    k_s = self._materialize_lag(self._compile_expr(k_e, env, sints))
                    if q_s.W.shape[0] >= 2 and k_s.W.shape[0] >= 2 and not q_s.superposed and not k_s.superposed:
                        C = min(q_s.W.shape[0], k_s.W.shape[0])
                        Wq, Wk = self._mat_of(q_s), self._mat_of(k_s)
                        m_slot = self._alloc(1)[0]
                        w_m = np.zeros(self.d, dtype=np.float64); w_m[m_slot] = 1.0
                        for c in range(C):
                            g_c = 20.0 * (_pad_vec(Wq[c], self.d) - self._anchor(0.5))
                            self._emit_ov_tagged(hd, g_c, _pad_vec(Wk[c], self.d), w_m, rho_pow=1)
                        W_m = np.zeros((1, self.d), dtype=np.float64); W_m[0, m_slot] = 1.0
                        return LinearStream(kind="bool", W=W_m, domain=2, layer_ready=l, sublayer_ready="mlp")

        # Case 4: `paired?` `(paired? ks vs q (at j k))` -> gated OV units `Σ_m 1[q==ks[m]] * Σ_j A_{ij} 1[k_j==vs[m]]`!
        if isinstance(pred, list) and len(pred) == 5 and pred[0] == "paired?":
            ks_v = self._eval_const_int_vec(pred[1], env, sints)
            vs_v = self._eval_const_int_vec(pred[2], env, sints)
            a_e, b_e = pred[3], pred[4]
            a_has, b_has = self._has_at_j(a_e, jvar), self._has_at_j(b_e, jvar)
            if a_has != b_has:
                if b_has:
                    q_e, k_e = a_e, self._strip_at_j(b_e, jvar)
                    pairs = list(zip(ks_v, vs_v))
                else:
                    q_e, k_e = b_e, self._strip_at_j(a_e, jvar)
                    pairs = list(zip(vs_v, ks_v))
                if k_e is not None:
                    q_s = self._materialize_lag(self._compile_expr(q_e, env, sints))
                    k_s = self._materialize_lag(self._compile_expr(k_e, env, sints))
                    if q_s.W.shape[0] >= 2 and k_s.W.shape[0] >= 2 and not q_s.superposed and not k_s.superposed:
                        Wq, Wk = self._mat_of(q_s), self._mat_of(k_s)
                        m_slot = self._alloc(1)[0]
                        w_m = np.zeros(self.d, dtype=np.float64); w_m[m_slot] = 1.0
                        for qc, kc in pairs:
                            if 0 <= qc < Wq.shape[0] and 0 <= kc < Wk.shape[0]:
                                g_c = 20.0 * (_pad_vec(Wq[qc], self.d) - self._anchor(0.5))
                                self._emit_ov_tagged(hd, g_c, _pad_vec(Wk[kc], self.d), w_m, rho_pow=1)
                        W_m = np.zeros((1, self.d), dtype=np.float64); W_m[0, m_slot] = 1.0
                        return LinearStream(kind="bool", W=W_m, domain=2, layer_ready=l, sublayer_ready="mlp")
        return None

    def _compile_staggered_rank_ov(
        self, q_s: LinearStream, k_s: LinearStream, *, less_than: bool
    ) -> LinearStream:
        """Coarse-to-fine quantile-binned rank lowering for `(attend (j) 0 (if (< (at j x) x) 1.0 0.0))`:
        - L0 `bTGA` (`0 Q/K, B-1 OV, 0 MLP`): Gaussian quantile indicators `I_m = sigmoid(S * (x - θ_m))`.
        - L1 `bTGA`: uniform coarse strictly-lower/upper bin sum + same-bin count `c_same` + hypercube-coded
          same-bin `x_max_bin` / `x_min_bin` heads (`b = ceil(log2 B)` bits).
        - L1 MLP (`4 MLPs`, 0 extra slots): exact within-bin tie-break
          `0.5 * (c_same - 1) * (1 + 1[x > x_min + eps] - 1[x < x_max - eps])` (exact for up to 3 items/bin!).
        """
        vq = self._vec_of(q_s)
        vk = self._vec_of(k_s)
        same_stream = bool(np.allclose(vq, vk, atol=1e-9))

        B_bins = 8
        M_cuts = B_bins - 1
        thetas = np.array([_normal_quantile((m + 1.0) / B_bins) for m in range(M_cuts)], dtype=np.float64)

        # L0 bTGA: emit `M_cuts` Gaussian quantile indicators via const-v OV sigmoids (0 L0 MLPs!)
        l0 = self._ready_attn_layer([k_s], "btga")
        gt_slots = self._alloc(M_cuts)
        self._small_write_slots.update(gt_slots)
        vk = _pad_vec(vk, self.d)
        hd0 = _HeadSpec(mixer="btga")
        for m, th in enumerate(thetas):
            g_m = 20000.0 * (vk - self._anchor(float(th)))
            w_m = np.zeros(self.d, dtype=np.float64); w_m[gt_slots[m]] = 1.0
            self._emit_ov_tagged(hd0, g_m, self._anchor(1.0), w_m, rho_pow=1)
        self.layers[l0].heads.append(hd0)

        l1 = self._ready_attn_layer(
            [q_s, LinearStream("real", np.zeros((1, self.d)), layer_ready=l0, sublayer_ready="mlp")], "btga"
        )
        # Build exact linear bin indicators `bin_w[0..B-1]` from `gt_slots` (0 units!)
        bin_w: list[np.ndarray] = []
        for m in range(B_bins):
            bw = np.zeros(self.d, dtype=np.float64)
            if m == 0:
                bw += self._anchor(1.0)
                bw[gt_slots[0]] -= 1.0
            elif m == B_bins - 1:
                bw[gt_slots[M_cuts - 1]] += 1.0
            else:
                bw[gt_slots[m - 1]] += 1.0
                bw[gt_slots[m]] -= 1.0
            bin_w.append(bw)

        if not same_stream:
            # General cross-stream `(attend (j) 0 (if (< (at j k) q) 1 0))`: 0 MLPs!
            hd_c = _HeadSpec(mixer="btga")
            rk_slot = self._alloc(1)[0]
            w_wr = np.zeros(self.d, dtype=np.float64); w_wr[rk_slot] = 1.0
            vq_p = _pad_vec(vq, self.d)
            for m in range(M_cuts):
                if less_than:
                    g_m = 20000.0 * (vq_p - self._anchor(float(thetas[m])))
                    v_m = _pad_vec(bin_w[m], self.d)
                else:
                    g_m = 20000.0 * (self._anchor(float(thetas[m])) - vq_p)
                    v_m = _pad_vec(bin_w[m + 1], self.d)
                self._emit_ov_tagged(hd_c, g_m, v_m, w_wr, rho_pow=1)
            self.layers[l1].heads.append(hd_c)
            self._soft_margin_slots.add(rk_slot)
            W_out = np.zeros((1, self.d), dtype=np.float64); W_out[0, rk_slot] = 1.0
            return LinearStream(kind="real", W=W_out, layer_ready=l1, sublayer_ready="mlp")

        # L1 Head 0 (uniform, 0 Q/K): coarse strictly-lower/upper bin fraction + same-bin count fraction `c_same / n`
        coarse_slot, csame_slot = self._alloc(2)
        hd_u = _HeadSpec(mixer="btga")
        w_coarse = np.zeros(self.d, dtype=np.float64); w_coarse[coarse_slot] = 1.0
        w_csame = np.zeros(self.d, dtype=np.float64); w_csame[csame_slot] = 1.0
        for m in range(M_cuts):
            e_gt = np.zeros(self.d, dtype=np.float64); e_gt[gt_slots[m]] = 1.0
            if less_than:
                g_c = 20.0 * (e_gt - self._anchor(0.5))
                v_c = _pad_vec(bin_w[m], self.d)
            else:
                g_c = 20.0 * (self._anchor(0.5) - e_gt)
                v_c = _pad_vec(bin_w[m + 1], self.d)
            self._emit_ov_tagged(hd_u, g_c, v_c, w_coarse, rho_pow=1)
        for m in range(B_bins):
            bw_p = _pad_vec(bin_w[m], self.d)
            g_s = 20.0 * (bw_p - self._anchor(0.5))
            self._emit_ov_tagged(hd_u, g_s, bw_p, w_csame, rho_pow=1)
        self.layers[l1].heads.append(hd_u)

        # L1 Heads 1 & 2: hypercube-coded same-bin `x_max_bin` and `x_min_bin` (`b = 3` bits + 1 scalar x channel!)
        C_bin = _hypercube_frame(B_bins)
        b_bits = C_bin.shape[1]
        bit_w: list[np.ndarray] = []
        for r in range(b_bits):
            br = np.zeros(self.d, dtype=np.float64)
            for m in range(B_bins):
                br += C_bin[m, r] * _pad_vec(bin_w[m], self.d)
            bit_w.append(br)

        xmax_slot, xmin_slot = self._alloc(2)
        self._small_write_slots.add(xmax_slot)
        self._small_write_slots.add(xmin_slot)
        vx_p = _pad_vec(vk, self.d)
        for out_sl, sgn_x in ((xmax_slot, +1.0), (xmin_slot, -1.0)):
            hd_ext = _HeadSpec(mixer="btga")
            for r in range(b_bits):
                br_p = 0.08 * _pad_vec(bit_w[r], self.d)
                hd_ext.q_reads.append(br_p)
                hd_ext.gammas.append(12000.0)
                hd_ext.gamma_inv_sqrt_D.append(False)
                hd_ext.q_amps.append(0.08)
                hd_ext.k_reads.append(br_p.copy())
                hd_ext.k_amps.append(0.08)
                hd_ext.B_entries.append((r, r, 1.0))
            hd_ext.q_reads.append(self._anchor(0.08))
            hd_ext.gammas.append(12000.0)
            hd_ext.gamma_inv_sqrt_D.append(False)
            hd_ext.q_amps.append(0.08)
            hd_ext.k_reads.append(0.005 * vx_p)
            hd_ext.k_amps.append(0.08)
            hd_ext.B_entries.append((b_bits, b_bits, sgn_x * 12.0))
            w_ext = np.zeros(self.d, dtype=np.float64); w_ext[out_sl] = 1.0
            self._emit_ov_open(hd_ext, vx_p, w_ext, rho_pow=1)
            self.layers[l1].heads.append(hd_ext)

        # L1 MLP (4 MLPs, 0 extra slots): exact within-bin tie-break reading `x` directly (zero `bank_1` reads!)
        u_vec = np.zeros(self.d, dtype=np.float64)
        u_vec[csame_slot] = 0.5
        u_vec -= self._anchor((0.5 - 0.002) / float(self.prog.n))
        v_xmin = np.zeros(self.d, dtype=np.float64); v_xmin[xmin_slot] = 1.0
        v_xmax = np.zeros(self.d, dtype=np.float64); v_xmax[xmax_slot] = 1.0

        eps_tb = 0.002
        delta_tb = 0.0015
        G_tb = 12.0 / delta_tb
        sgn_tb = 1.0 if less_than else -1.0
        w_add = np.zeros(self.d, dtype=np.float64); w_add[coarse_slot] = sgn_tb / (G_tb * delta_tb)
        z1 = vx_p - v_xmin - self._anchor(eps_tb)
        self._emit_mlp_tagged(l1, G_tb * (z1 + 0.5 * delta_tb * self._anchor(1.0)), u_vec, w_add, rho_pow=2)
        self._emit_mlp_tagged(l1, G_tb * (z1 - 0.5 * delta_tb * self._anchor(1.0)), u_vec, -w_add, rho_pow=2)
        z2 = v_xmax - vx_p - self._anchor(eps_tb)
        self._emit_mlp_tagged(l1, G_tb * (z2 + 0.5 * delta_tb * self._anchor(1.0)), u_vec, -w_add, rho_pow=2)
        self._emit_mlp_tagged(l1, G_tb * (z2 - 0.5 * delta_tb * self._anchor(1.0)), u_vec, w_add, rho_pow=2)

        self._soft_margin_slots.add(coarse_slot)
        self._soft_margin_slots.add(csame_slot)
        W_out = np.zeros((1, self.d), dtype=np.float64)
        W_out[0, coarse_slot] = 1.0
        W_out[0] += u_vec
        return LinearStream(kind="real", W=W_out, layer_ready=l1 + 1, sublayer_ready="attn")

    # --- Attention score lowering (`_lower_score_into_head`, `_add_score_factor`) ---
    def _lower_score_into_head(
        self,
        hd: _HeadSpec,
        jvar: str,
        sc_expr: Any,
        env: dict[str, Any],
        sints: dict[str, int],
        *,
        anti: bool,
        soft: bool,
        deps_out: list[LinearStream],
        score_sgn: float = 1.0,
    ) -> Any | None:
        """Lower a v4 attention score into Q/K/B_h on `hd`. Returns mask predicate `pred` if `(if pred sc -inf)` was peeled."""
        gain = 1.0 if soft else (6.0 if anti else ATTN_SHARP)
        sgn = (-1.0 if anti else 1.0) * score_sgn

        prev_flag = getattr(self, "_in_attend_score", False)
        self._in_attend_score = True
        try:
            # Unwrap unary negation `(- e)`
            if isinstance(sc_expr, list) and len(sc_expr) == 2 and sc_expr[0] == "-":
                return self._lower_score_into_head(
                    hd, jvar, sc_expr[1], env, sints, anti=anti, soft=soft, deps_out=deps_out, score_sgn=-score_sgn
                )

            # Unwrap mask `(if pred inner_score -inf)`
            if isinstance(sc_expr, list) and len(sc_expr) == 4 and sc_expr[0] == "if" and _is_neg_inf(sc_expr[3]):
                pred, inner_sc = sc_expr[1], sc_expr[2]
                # Masked `pos_M` pruning: when `inner_sc` is a pure positional score and `pred` contains
                # pure positional mask clause(s), zero `inner_sc` where `pos_pred == 0` (shifted strictly
                # negative on active support so non-matching `pos_pred == 0` ties still beat invalid `pos_pred == 1`)!
                inner_M = None if (soft or _as_num(inner_sc) is not None) else self._try_eval_pos_rel(inner_sc, jvar, sints)
                if inner_M is not None:
                    clauses = (
                        pred[1][1:] if (isinstance(pred, list) and len(pred) == 2 and pred[0] == "and" and isinstance(pred[1], list) and pred[1][:1] == ["vec"])
                        else (pred[1:] if (isinstance(pred, list) and pred[:1] == ["and"]) else [pred])
                    )
                    pos_Ms: list[np.ndarray] = []
                    other_clauses: list[Any] = []
                    for cl in clauses:
                        cl_M = self._try_eval_pos_rel(cl, jvar, sints)
                        if cl_M is not None:
                            pos_Ms.append(cl_M)
                        else:
                            other_clauses.append(cl)
                    if pos_Ms:
                        pos_pred_M = np.ones_like(pos_Ms[0])
                        for pm in pos_Ms:
                            pos_pred_M *= pm
                        active = pos_pred_M > 0.5
                        if active.any():
                            m_hi = float(inner_M[active].max())
                            m_lo = float(inner_M[active].min())
                            span = (m_hi - m_lo) + 1.0
                            eps_tie = min(0.1, 0.4 / max(1.0, span))
                            if sgn >= 0:
                                shifted = np.where(active, inner_M - (m_hi + 1.0), 0.0)
                            else:
                                shifted = np.where(active, (m_lo - 1.0) - inner_M, 0.0)
                            comb_M = pos_pred_M + eps_tie * shifted
                        else:
                            comb_M = pos_pred_M
                        comb_scale = 0.625 * ATTN_SHARP if other_clauses else 10.0 * ATTN_SHARP
                        self._emit_pos_rel_matrix(
                            hd, comb_M, scale=comb_scale, env=env, deps_out=deps_out,
                            gain_p_override=(24.0 if other_clauses else None),
                        )
                        for cl in other_clauses:
                            self._add_score_factor(hd, jvar, cl, env, sints, scale=comb_scale, soft=False, deps_out=deps_out)
                        return pred
                self._add_score_factor(hd, jvar, pred, env, sints, scale=10.0 * ATTN_SHARP, soft=False, deps_out=deps_out)
                if _as_num(inner_sc) is None:
                    self._add_score_factor(
                        hd, jvar, inner_sc, env, sints,
                        scale=sgn * (gain if soft else (1.0 * gain)),
                        soft=soft, deps_out=deps_out,
                    )
                return pred

            self._add_score_factor(hd, jvar, sc_expr, env, sints, scale=sgn * gain, soft=soft, deps_out=deps_out)
            return None
        finally:
            self._in_attend_score = prev_flag

    def _try_eval_pos_rel(self, expr: Any, jvar: str, sints: dict[str, int]) -> np.ndarray | None:
        """If `expr` is a pure function of `(pos, (at j pos))` (and constants), evaluate it statically
        on the entire `[n, n]` grid `M[i, j]` -> lowers directly to ONE `n × n` `B_h` matrix (0 MLPs!)!"""
        if not self.prog.ape:
            return None
        if not (self._mentions_pos_or_at_pos(expr, jvar)):
            return None
        n = self.prog.n

        def ev(e: Any, i: int, j: int) -> Any:
            if e == "pos":
                return i
            if e == "n":
                return n
            if e == "out":
                return self.out_dim
            if e == "'none":
                return None
            if e is True or e == "#t":
                return True
            if e is False or e == "#f":
                return False
            c = _as_num(e)
            if c is not None:
                return int(c) if float(c).is_integer() else float(c)
            if isinstance(e, str) and e in sints:
                return sints[e]
            if not isinstance(e, list) or not e:
                raise KeyError
            h = e[0]
            if h == "at" and len(e) == 3 and e[1] == jvar:
                return ev(e[2], j, j)
            if h == "not" and len(e) == 2:
                return not bool(ev(e[1], i, j))
            if h == "and":
                if len(e) == 2 and isinstance(e[1], list) and e[1][:1] == ["vec"]:
                    return all(bool(ev(a, i, j)) for a in e[1][1:])
                if len(e) == 3:
                    return bool(ev(e[1], i, j)) and bool(ev(e[2], i, j))
                raise KeyError
            if h == "=" and len(e) == 3:
                a, b = ev(e[1], i, j), ev(e[2], i, j)
                return a == b
            if h == "<" and len(e) == 3:
                a, b = ev(e[1], i, j), ev(e[2], i, j)
                if a is None or b is None:
                    return False
                return a < b
            if h == "+" and len(e) == 3:
                a, b = ev(e[1], i, j), ev(e[2], i, j)
                return None if (a is None or b is None) else a + b
            if h == "-" and len(e) == 2:
                a = ev(e[1], i, j)
                return None if a is None else -a
            if h == "-" and len(e) == 3:
                a, b = ev(e[1], i, j), ev(e[2], i, j)
                return None if (a is None or b is None) else a - b
            if h == "*" and len(e) == 3:
                a, b = ev(e[1], i, j), ev(e[2], i, j)
                return None if (a is None or b is None) else a * b
            if h == "div" and len(e) == 3:
                a, b = ev(e[1], i, j), ev(e[2], i, j)
                return None if (a is None or b is None or b == 0) else a // b
            if h == "%" and len(e) == 3:
                a, b = ev(e[1], i, j), ev(e[2], i, j)
                return None if (a is None or b is None or b == 0) else a % b
            if h == "if" and len(e) == 4:
                return ev(e[2], i, j) if bool(ev(e[1], i, j)) else ev(e[3], i, j)
            raise KeyError

        M = np.zeros((n, n), dtype=np.float64)
        try:
            for i in range(n):
                for j in range(n):
                    v = ev(expr, i, j)
                    if v is None:
                        return None
                    M[i, j] = 1.0 if (v is True) else (0.0 if (v is False) else float(v))
        except (KeyError, TypeError, ZeroDivisionError):
            return None
        return M

    def _mentions_pos_or_at_pos(self, expr: Any, jvar: str) -> bool:
        if expr == "pos":
            return True
        if isinstance(expr, list):
            return any(self._mentions_pos_or_at_pos(e, jvar) for e in expr)
        return False

    def _emit_pos_rel_matrix(
        self,
        hd: _HeadSpec,
        pos_M: np.ndarray,
        *,
        scale: float,
        env: dict[str, Any],
        deps_out: list[LinearStream],
        gain_p_override: float | None = None,
    ) -> None:
        """Lower a static `[n, n]` positional relation matrix `pos_M[i, j]` into `hd` Q/K/`B_h`."""
        pos_s = env["pos"]
        deps_out.append(pos_s)
        Wp = self._mat_of(pos_s)
        n = self.prog.n
        sgn = 1.0 if scale >= 0 else -1.0

        # 3a. Rank-1 2-valued const-gather (`pos_M` independent of `i` and 2-valued, e.g. `(= c (at j pos))`): ONLY `1 Q + 1 K`!
        if n >= 2 and np.allclose(pos_M, pos_M[0:1, :], atol=1e-9):
            row = pos_M[0]
            uniq_vals = sorted({round(float(x), 6) for x in row})
            hi, lo = float(row.max()), float(row.min())
            if len(uniq_vals) == 2 and hi - lo > 1e-9:
                mid = 0.5 * (hi + lo)
                k_dir: np.ndarray | None = None
                if not pos_s.superposed:
                    k_dir = np.zeros(self.d, dtype=np.float64)
                    for j_p in range(n):
                        k_dir += ((row[j_p] - mid) / (0.5 * (hi - lo))) * Wp[j_p]
                elif pos_s.is_circle and pos_s.circle_slots is not None:
                    hi_idx = [j_p for j_p in range(n) if abs(row[j_p] - hi) < 1e-9]
                    if len(hi_idx) == 1:
                        c_idx = hi_idx[0]
                        th_c = 2.0 * math.pi * (c_idx + 0.5) / n
                        thresh_c = 0.5 * (1.0 + math.cos(2.0 * math.pi / n))
                        cs0, cs1 = pos_s.circle_slots
                        k_dir = np.zeros(self.d, dtype=np.float64)
                        k_dir[cs0] = math.cos(th_c) / 0.45
                        k_dir[cs1] = math.sin(th_c) / 0.45
                        k_dir -= self._anchor(thresh_c)
                elif pos_s.code_mat is not None:
                    hi_idx = [j_p for j_p in range(n) if abs(row[j_p] - hi) < 1e-9]
                    if len(hi_idx) == 1:
                        c_idx = hi_idx[0]
                        th_p = (1.0 - 1.0 / pos_s.code_mat.shape[1]) if pos_s.code_is_binary else 0.75
                        k_dir = Wp[c_idx] - self._anchor(th_p)
                if k_dir is not None:
                    while len(hd.q_amps) < len(hd.q_reads):
                        hd.q_amps.append(4.0)
                    while len(hd.k_amps) < len(hd.k_reads):
                        hd.k_amps.append(4.0)
                    qi, ki = len(hd.q_reads), len(hd.k_reads)
                    hd.q_reads.append(self._anchor(4.0))
                    hd.gammas.append(abs(scale))
                    hd.gamma_inv_sqrt_D.append(False)
                    hd.q_amps.append(4.0)
                    hd.k_reads.append(0.08 * k_dir)
                    hd.k_amps.append(0.04)
                    hd.B_entries.append((qi, ki, sgn))
                    return

        # 3b. 2D circle `pos` bijective permutation / shift (`reverse`, `rotate`): ONLY `2 Q + 2 K`, 0 anchor!
        if pos_s.is_circle and pos_s.circle_slots is not None:
            thetas = 2.0 * math.pi * (np.arange(n, dtype=np.float64) + 0.5) / n
            P_circ = np.stack([np.cos(thetas), np.sin(thetas)], axis=1)
            src_rows, dst_rows = [], []
            ok_perm = True
            for i_p in range(n):
                nz = np.flatnonzero(np.abs(pos_M[i_p]) > 1e-9)
                if len(nz) == 1 and abs(pos_M[i_p, nz[0]] - 1.0) < 1e-6:
                    src_rows.append(P_circ[i_p])
                    dst_rows.append(P_circ[nz[0]])
                elif len(nz) > 1:
                    ok_perm = False
                    break
            if ok_perm and len(src_rows) >= 2:
                P_src = np.stack(src_rows, axis=0)
                P_dst = np.stack(dst_rows, axis=0)
                B_2, _, _, _ = np.linalg.lstsq(P_src, P_dst, rcond=None)
                if np.allclose(P_src @ B_2, P_dst, atol=1e-5) and np.allclose(B_2.T @ B_2, np.eye(2), atol=1e-5):
                    while len(hd.q_amps) < len(hd.q_reads):
                        hd.q_amps.append(4.0)
                    while len(hd.k_amps) < len(hd.k_reads):
                        hd.k_amps.append(4.0)
                    q0, k0 = len(hd.q_reads), len(hd.k_reads)
                    alpha_c = min(0.05, 0.25 / max(n, 4))
                    cs0, cs1 = pos_s.circle_slots
                    for r_c, slot_c in enumerate((cs0, cs1)):
                        vc = np.zeros(self.d, dtype=np.float64)
                        vc[slot_c] = alpha_c / 0.45
                        hd.q_reads.append(vc)
                        hd.gammas.append(abs(scale))
                        hd.gamma_inv_sqrt_D.append(False)
                        hd.q_amps.append(0.5 * alpha_c)
                        hd.k_reads.append(vc.copy())
                        hd.k_amps.append(0.5 * alpha_c)
                    for rq in range(2):
                        for rk in range(2):
                            if abs(B_2[rq, rk]) > 1e-6:
                                hd.B_entries.append((q0 + rq, k0 + rk, sgn * float(B_2[rq, rk])))
                    return

        # 3c. Pure identity on hypercube `pos` (`(= pos (at j pos))`): `b Q + b K`!
        if pos_s.code_mat is not None and pos_s.code_slots is not None and np.allclose(pos_M, np.eye(n)):
            self._emit_hypercube_eq_qk(hd, pos_s, pos_s, scale=scale)
            return

        while len(hd.q_amps) < len(hd.q_reads):
            hd.q_amps.append(4.0)
        while len(hd.k_amps) < len(hd.k_reads):
            hd.k_amps.append(4.0)
        q0, k0 = len(hd.q_reads), len(hd.k_reads)
        sup_p = pos_s.superposed
        is_bin_p = sup_p and pos_s.code_mat is not None and pos_s.code_is_binary
        thresh_p = (1.0 - 1.0 / pos_s.code_mat.shape[1]) if is_bin_p else 0.65
        gain_p = gain_p_override if (gain_p_override is not None and is_bin_p) else (48.0 if is_bin_p else 24.0)
        amp_p = (gain_p / pos_s.code_mat.shape[1]) if is_bin_p else 4.0
        for t in range(n):
            rv = gain_p * (Wp[t] - self._anchor(thresh_p)) if sup_p else 4.0 * Wp[t]
            hd.q_reads.append(rv)
            hd.gammas.append(abs(scale))
            hd.gamma_inv_sqrt_D.append(False)
            hd.q_amps.append(amp_p)
            hd.k_reads.append(rv.copy())
            hd.k_amps.append(amp_p)
        for i in range(n):
            for j in range(n):
                if abs(pos_M[i, j]) > 1e-12:
                    hd.B_entries.append((q0 + i, k0 + j, sgn * pos_M[i, j]))
        # Keep any zero-column key position `j` as a norm-ref channel so RMSNorm(k) stays uniform across all `j`!
        for j in range(n):
            if float(np.abs(pos_M[:, j]).max()) <= 1e-12:
                hd.k_ref_channels.add(k0 + j)

    def _add_score_factor(
        self,
        hd: _HeadSpec,
        jvar: str,
        expr: Any,
        env: dict[str, Any],
        sints: dict[str, int],
        *,
        scale: float,
        soft: bool,
        deps_out: list[LinearStream],
    ) -> None:
        # 0. Constant (0 units)
        if _as_num(expr) is not None or expr in ("#t", "#f", True, False):
            return

        # 1. Unary negation `(- e)`
        if isinstance(expr, list) and len(expr) == 2 and expr[0] == "-":
            self._add_score_factor(hd, jvar, expr[1], env, sints, scale=-scale, soft=soft, deps_out=deps_out)
            return

        # 2. Constant scaling `(* c e)` / `(* e c)` / `(/ e c)`
        if isinstance(expr, list) and len(expr) == 3 and expr[0] in ("*", "/"):
            c1, c2 = _as_num(expr[1]), _as_num(expr[2])
            if expr[0] == "*" and c1 is not None:
                self._add_score_factor(hd, jvar, expr[2], env, sints, scale=scale * c1, soft=soft, deps_out=deps_out)
                return
            if expr[0] == "*" and c2 is not None:
                self._add_score_factor(hd, jvar, expr[1], env, sints, scale=scale * c2, soft=soft, deps_out=deps_out)
                return
            if expr[0] == "/" and c2 is not None and c2 != 0.0:
                self._add_score_factor(hd, jvar, expr[1], env, sints, scale=scale / c2, soft=soft, deps_out=deps_out)
                return

        # 3. Pure positional relation `M[i, j]` -> rank-1 / 2D-circle / hypercube / full `B_h` (0 MLPs!)
        pos_M = self._try_eval_pos_rel(expr, jvar, sints)
        if pos_M is not None:
            self._emit_pos_rel_matrix(hd, pos_M, scale=scale, env=env, deps_out=deps_out)
            return

        # 4. Conjunction `(and a b)` or `(and (vec ...))`
        if isinstance(expr, list) and expr[:1] == ["and"]:
            subs = expr[1][1:] if (len(expr) == 2 and isinstance(expr[1], list) and expr[1][:1] == ["vec"]) else expr[1:]
            for sub in subs:
                # Skip trivial `(not (= non_none_expr 'none))` from `<=` / `>=` expansion!
                if (
                    isinstance(sub, list)
                    and len(sub) == 2
                    and sub[0] == "not"
                    and isinstance(sub[1], list)
                    and len(sub[1]) == 3
                    and sub[1][0] == "="
                    and (sub[1][1] == "'none" or sub[1][2] == "'none")
                ):
                    continue
                self._add_score_factor(hd, jvar, sub, env, sints, scale=scale, soft=soft, deps_out=deps_out)
            return

        # 5. Negation `(not p)`
        if isinstance(expr, list) and len(expr) == 2 and expr[0] == "not":
            self._add_score_factor(hd, jvar, expr[1], env, sints, scale=-scale, soft=soft, deps_out=deps_out)
            return

        # 6. Sum / difference `(+ a b)` / `(- a b)` AND `(dot u (at j v))` = `(+ (* u (at j v)))`!
        if isinstance(expr, list) and expr[0] == "+" and len(expr) == 2:
            # `(dot u (at j v))` = `(+ (* u (at j v)))`!
            inner = expr[1]
            if isinstance(inner, list) and len(inner) == 3 and inner[0] == "*":
                a_has, b_has = self._has_at_j(inner[1], jvar), self._has_at_j(inner[2], jvar)
                if a_has != b_has:
                    q_e, k_raw = (inner[2], inner[1]) if a_has else (inner[1], inner[2])
                    k_e = self._strip_at_j(k_raw, jvar)
                    if k_e is not None:
                        q_s = self._materialize_lag(self._compile_expr(q_e, env, sints))
                        k_s = self._materialize_lag(self._compile_expr(k_e, env, sints))
                        deps_out.extend([q_s, k_s])
                        self._emit_bilinear_qk(hd, q_s, k_s, scale=scale, soft=soft)
                        return
        if isinstance(expr, list) and len(expr) == 3 and expr[0] in ("+", "-"):
            self._add_score_factor(hd, jvar, expr[1], env, sints, scale=scale, soft=soft, deps_out=deps_out)
            s2 = scale if expr[0] == "+" else -scale
            self._add_score_factor(hd, jvar, expr[2], env, sints, scale=s2, soft=soft, deps_out=deps_out)
            return

        # 7. Scalar bilinear product `(* q_e (at j k_e))` -> direct `Q --B_h--> K` wires (0 MLPs!)
        if isinstance(expr, list) and len(expr) == 3 and expr[0] == "*":
            a_has, b_has = self._has_at_j(expr[1], jvar), self._has_at_j(expr[2], jvar)
            if a_has != b_has:
                q_e, k_raw = (expr[2], expr[1]) if a_has else (expr[1], expr[2])
                k_e = self._strip_at_j(k_raw, jvar)
                if k_e is not None:
                    q_s = self._materialize_lag(self._compile_expr(q_e, env, sints))
                    k_s = self._materialize_lag(self._compile_expr(k_e, env, sints))
                    deps_out.extend([q_s, k_s])
                    self._emit_bilinear_qk(hd, q_s, k_s, scale=scale, soft=soft)
                    return

        # 8. `(paired? ks vs q (at j k))` -> 1 signed `B_h` matrix (0 MLPs!)
        if isinstance(expr, list) and len(expr) == 5 and expr[0] == "paired?":
            ks_v = self._eval_const_int_vec(expr[1], env, sints)
            vs_v = self._eval_const_int_vec(expr[2], env, sints)
            a_e, b_e = expr[3], expr[4]
            a_has, b_has = self._has_at_j(a_e, jvar), self._has_at_j(b_e, jvar)
            if a_has != b_has:
                if b_has:
                    q_e, k_e = a_e, self._strip_at_j(b_e, jvar)
                    pairs = list(zip(ks_v, vs_v))
                else:
                    q_e, k_e = b_e, self._strip_at_j(a_e, jvar)
                    pairs = list(zip(vs_v, ks_v))
                if k_e is not None:
                    q_s = self._materialize_lag(self._compile_expr(q_e, env, sints))
                    k_s = self._materialize_lag(self._compile_expr(k_e, env, sints))
                    deps_out.extend([q_s, k_s])
                    Wq, Wk = self._mat_of(q_s), self._mat_of(k_s)
                    Cq, Ck = Wq.shape[0], Wk.shape[0]
                    q0, k0 = len(hd.q_reads), len(hd.k_reads)
                    for c in range(Cq):
                        qv = 24.0 * (Wq[c] - self._anchor(0.65)) if q_s.superposed else 4.0 * Wq[c]
                        hd.q_reads.append(qv); hd.gammas.append(abs(scale)); hd.gamma_inv_sqrt_D.append(False)
                    for c in range(Ck):
                        kv = 24.0 * (Wk[c] - self._anchor(0.65)) if k_s.superposed else 4.0 * Wk[c]
                        hd.k_reads.append(kv)
                    sgn = 1.0 if scale >= 0 else -1.0
                    for qc, kc in pairs:
                        if 0 <= qc < Cq and 0 <= kc < Ck:
                            hd.B_entries.append((q0 + qc, k0 + kc, sgn))
                    return

        # 9. Equality `(= q_e (at j k_e))` (or constant equality `(= c (at j k_e))`!)
        if isinstance(expr, list) and len(expr) == 3 and expr[0] == "=":
            a_has, b_has = self._has_at_j(expr[1], jvar), self._has_at_j(expr[2], jvar)
            if a_has != b_has:
                q_e, k_raw = (expr[2], expr[1]) if a_has else (expr[1], expr[2])
                k_e = self._strip_at_j(k_raw, jvar)
                if k_e is None:
                    raise CompileError(f"unsupported key expression in attend equality: {expr!r}")
                cq = self._try_static_int(q_e, sints, env)
                k_s = self._materialize_lag(self._compile_expr(k_e, env, sints))
                if cq is not None:
                    if k_s.W.shape[0] >= 2 and 0 <= cq < k_s.W.shape[0]:
                        deps_out.append(k_s)
                        qi, ki = len(hd.q_reads), len(hd.k_reads)
                        Wk = self._mat_of(k_s)
                        hd.q_reads.append(self._anchor(8.0)); hd.gammas.append(abs(scale)); hd.gamma_inv_sqrt_D.append(False)
                        kv = 24.0 * (Wk[cq] - self._anchor(0.65)) if k_s.superposed else 4.0 * Wk[cq]
                        hd.k_reads.append(kv)
                        hd.k_ref_channels.add(len(hd.k_reads))
                        hd.k_reads.append(self._anchor(0.5))
                        hd.B_entries.append((qi, ki, 1.0 if scale >= 0 else -1.0))
                        return
                    # Scalar equality `(= c (at j scalar_k))` (e.g. `(= (at j rk) 1)` in `kth-largest` / `argmedian`!)
                    l_b = self._ready_mlp_layer([k_s])
                    slot_b = self._alloc(1)[0]
                    vk = self._vec_of(k_s)
                    self._emit_step_mlp_cal(l_b, vk - self._anchor(cq - 0.5), slot_b, scale=1.0, delta=0.15)
                    self._emit_step_mlp_cal(l_b, vk - self._anchor(cq + 0.5), slot_b, scale=-1.0, delta=0.15)
                    ind_s = LinearStream(kind="bool", W=np.eye(self.d)[slot_b : slot_b + 1], domain=2, layer_ready=l_b + 1, sublayer_ready="attn")
                    deps_out.append(ind_s)
                    qi, ki = len(hd.q_reads), len(hd.k_reads)
                    hd.q_reads.append(self._anchor(8.0)); hd.gammas.append(abs(scale)); hd.gamma_inv_sqrt_D.append(False)
                    hd.k_reads.append(4.0 * self._vec_of(ind_s))
                    hd.k_ref_channels.add(len(hd.k_reads))
                    hd.k_reads.append(self._anchor(0.5))
                    hd.B_entries.append((qi, ki, 1.0 if scale >= 0 else -1.0))
                    return
                q_s = self._materialize_lag(self._compile_expr(q_e, env, sints))
                deps_out.extend([q_s, k_s])
                # O(log V) binary hypercube Q/K equality (`2b` channels, `B_h = I`!)
                if (
                    q_s.code_mat is not None
                    and k_s.code_mat is not None
                    and q_s.code_slots is not None
                    and k_s.code_slots is not None
                    and q_s.code_mat.shape == k_s.code_mat.shape
                    and np.allclose(q_s.code_mat, k_s.code_mat)
                ):
                    self._emit_hypercube_eq_qk(hd, q_s, k_s, scale=scale)
                    return
                if q_s.W.shape[0] >= 2 and k_s.W.shape[0] >= 2:
                    C = min(q_s.W.shape[0], k_s.W.shape[0])
                    Wq, Wk = self._mat_of(q_s), self._mat_of(k_s)
                    q0, k0 = len(hd.q_reads), len(hd.k_reads)
                    sgn = 1.0 if scale >= 0 else -1.0
                    tq = (1.0 - 1.0 / q_s.code_mat.shape[1]) if q_s.code_mat is not None else 0.65
                    tk = (1.0 - 1.0 / k_s.code_mat.shape[1]) if k_s.code_mat is not None else 0.65
                    for c in range(C):
                        qv = 24.0 * (Wq[c] - self._anchor(tq)) if q_s.superposed else 4.0 * Wq[c]
                        kv = 24.0 * (Wk[c] - self._anchor(tk)) if k_s.superposed else 4.0 * Wk[c]
                        hd.q_reads.append(qv); hd.gammas.append(abs(scale)); hd.gamma_inv_sqrt_D.append(False)
                        hd.k_reads.append(kv)
                        hd.B_entries.append((q0 + c, k0 + c, sgn))
                    return
                raise CompileError(f"cannot lower attend equality {expr!r}")

        # 10. Key-only expression `(at j s)` (or pure key-side expression)
        k_only = self._strip_at_j(expr, jvar)
        if k_only is not None:
            # Fold `(abs u)` = `(max u (- u))` directly into K via `SiLU(+au) + SiLU(-au)` (0 MLPs!)
            if (
                not soft
                and isinstance(k_only, list)
                and len(k_only) == 3
                and k_only[0] == "max"
                and (
                    (isinstance(k_only[2], list) and len(k_only[2]) == 2 and k_only[2][0] == "-" and k_only[2][1] == k_only[1])
                    or (isinstance(k_only[1], list) and len(k_only[1]) == 2 and k_only[1][0] == "-" and k_only[1][1] == k_only[2])
                )
            ):
                u_e = k_only[1] if (isinstance(k_only[2], list) and k_only[2][:1] == ["-"] and k_only[2][1] == k_only[1]) else k_only[2]
                u_s = self._materialize_lag(self._compile_expr(u_e, env, sints))
                deps_out.append(u_s)
                vu = self._vec_of(u_s)
                while len(hd.q_amps) < len(hd.q_reads):
                    hd.q_amps.append(4.0)
                while len(hd.k_amps) < len(hd.k_reads):
                    hd.k_amps.append(4.0)
                qi, ki = len(hd.q_reads), len(hd.k_reads)
                s_sign = 1.0 if scale >= 0 else -1.0
                a_abs = 0.35
                hd.q_reads.append(self._anchor(4.0))
                hd.gammas.append(150.0 * abs(scale))
                hd.gamma_inv_sqrt_D.append(False)
                hd.q_amps.append(4.0)
                hd.k_reads.append(a_abs * vu)
                hd.k_reads.append(-a_abs * vu)
                hd.k_ref_channels.add(len(hd.k_reads))
                hd.k_reads.append(self._anchor(1.0))
                hd.k_amps.extend([0.731, 0.731, 0.731])
                hd.B_entries.append((qi, ki, s_sign))
                hd.B_entries.append((qi, ki + 1, s_sign))
                return
            s = self._materialize_lag(self._compile_expr(k_only, env, sints))
            # Use 0-MLP monotonic `bGDN` clock when `step-index` appears in score (e.g. `lookup-last`!)
            if s.mono_clock_w is not None and s.mono_clock_ready is not None:
                clk_s = LinearStream(
                    kind="real", W=s.mono_clock_w[None, :],
                    layer_ready=s.mono_clock_ready[0], sublayer_ready=s.mono_clock_ready[1],
                )
                deps_out.append(clk_s)
                v = self._vec_of(clk_s)
            else:
                deps_out.append(s)
                v = self._vec_of(s)
            self._emit_key_scalar_score(hd, v, scale=scale, soft=soft)
            return

        # 11. Soft proximity `(=~ q (at j k) [w])` and soft order `(<~ a b [w])` in score
        if isinstance(expr, list) and len(expr) in (3, 4) and expr[0] in ("=~", "<~"):
            op_s = expr[0]
            w_val = float(_as_num(expr[3])) if len(expr) == 4 and _as_num(expr[3]) is not None else 1.0
            a_has, b_has = self._has_at_j(expr[1], jvar), self._has_at_j(expr[2], jvar)
            if a_has != b_has:
                q_e, k_raw = (expr[2], expr[1]) if a_has else (expr[1], expr[2])
                k_e = self._strip_at_j(k_raw, jvar)
                if k_e is not None:
                    q_s = self._materialize_lag(self._compile_expr(q_e, env, sints))
                    k_s = self._materialize_lag(self._compile_expr(k_e, env, sints))
                    deps_out.extend([q_s, k_s])
                    # Staggered Q/K bands across [-3, 3]
                    M_b = 12
                    grid = np.linspace(-2.5, 2.5, M_b)
                    q0, k0 = len(hd.q_reads), len(hd.k_reads)
                    vq, vk = self._vec_of(q_s), self._vec_of(k_s)
                    for m in range(M_b):
                        hd.q_reads.append(8.0 * (vq - self._anchor(float(grid[m]))))
                        hd.gammas.append(abs(scale))
                        hd.gamma_inv_sqrt_D.append(soft)
                        hd.k_reads.append(8.0 * (vk - self._anchor(float(grid[m]))))
                    sgn = 1.0 if scale >= 0 else -1.0
                    for i_g in range(M_b):
                        for j_g in range(M_b):
                            if op_s == "=~":
                                val_g = math.exp(-((grid[i_g] - grid[j_g]) / w_val) ** 2)
                            else:
                                diff_g = (grid[j_g] - grid[i_g]) if b_has else (grid[i_g] - grid[j_g])
                                val_g = 1.0 / (1.0 + math.exp(-diff_g / w_val))
                            if abs(val_g) > 1e-4:
                                hd.B_entries.append((q0 + i_g, k0 + j_g, sgn * val_g / M_b))
                    return

        raise CompileError(f"unsupported attention score factor: {expr!r}")

    def _emit_hypercube_eq_qk(
        self, hd: _HeadSpec, q_s: LinearStream, k_s: LinearStream, *, scale: float
    ) -> None:
        """Small-α signed SiLU spherical-code Q/K equality (binary hypercube OR Thomson `S^{m-1}`):
        ONLY `m` Q and `m` K channels with `B_h = I_m` (0 anchor)!"""
        assert q_s.code_mat is not None and q_s.code_slots is not None and k_s.code_slots is not None
        m = q_s.code_mat.shape[1]
        row_norm = math.sqrt(float(m)) if q_s.code_is_binary else 1.0
        amp_q = (0.45 / row_norm) if q_s.from_bank0 else 1.0
        amp_k = (0.45 / row_norm) if k_s.from_bank0 else 1.0
        alpha = 0.08
        eff_norm = 0.5 * alpha * row_norm
        while len(hd.q_amps) < len(hd.q_reads):
            hd.q_amps.append(4.0)
        while len(hd.k_amps) < len(hd.k_reads):
            hd.k_amps.append(4.0)
        q0, k0 = len(hd.q_reads), len(hd.k_reads)
        sgn = 1.0 if scale >= 0 else -1.0
        for r in range(m):
            vq = np.zeros(self.d, dtype=np.float64); vq[q_s.code_slots[r]] = alpha / amp_q
            vk = np.zeros(self.d, dtype=np.float64); vk[k_s.code_slots[r]] = alpha / amp_k
            hd.q_reads.append(vq); hd.gammas.append(abs(scale)); hd.gamma_inv_sqrt_D.append(False)
            hd.q_amps.append(eff_norm)
            hd.k_reads.append(vk)
            hd.k_amps.append(eff_norm)
            hd.B_entries.append((q0 + r, k0 + r, sgn))

    def _emit_key_scalar_score(
        self, hd: _HeadSpec, v: np.ndarray, *, scale: float, soft: bool
    ) -> None:
        """Emit 2-K scalar score `[SiLU(0.05*v), SiLU(1.0)]` for hard `argmax-of` (1-K when existing
        constant-norm keys stabilize `RMS(k)`), or exact calibrated 3-K score for `attend~`!"""
        while len(hd.q_amps) < len(hd.q_reads):
            hd.q_amps.append(4.0)
        while len(hd.k_amps) < len(hd.k_reads):
            hd.k_amps.append(4.0)
        qi, ki = len(hd.q_reads), len(hd.k_reads)
        s_sign = 1.0 if scale >= 0 else -1.0
        if soft:
            alpha_k, c_k, ref_k = 0.2, 6.0, 20.0
            k_norm = math.sqrt(2.0 * c_k * c_k + ref_k * ref_k)
            cal_gamma = (k_norm / (2.0 * alpha_k)) * abs(scale)
            hd.q_reads.append(self._anchor(8.0))
            hd.gammas.append(cal_gamma)
            hd.gamma_inv_sqrt_D.append(True)
            hd.q_amps.append(8.0)
            hd.k_reads.append(alpha_k * v + self._anchor(c_k))
            hd.k_reads.append(-alpha_k * v + self._anchor(c_k))
            hd.k_ref_channels.add(len(hd.k_reads))
            hd.k_reads.append(self._anchor(ref_k))
            hd.k_amps.extend([c_k, c_k, ref_k])
            hd.B_entries.append((qi, ki, s_sign))
            hd.B_entries.append((qi, ki + 1, -s_sign))
            return

        # Hard `argmax-of` / tie-breaker: 2-K `[SiLU(0.05*v), SiLU(1.0)]` (or 1-K if constant-norm keys exist!)
        has_other_k = len(hd.k_reads) > 0
        if not has_other_k:
            a_v = 0.05
            hd.q_reads.append(self._anchor(4.0))
            hd.gammas.append(1500.0 * abs(scale))
            hd.gamma_inv_sqrt_D.append(False)
            hd.q_amps.append(4.0)
            hd.k_reads.append(a_v * v)
            hd.k_amps.append(0.731)
            hd.k_ref_channels.add(len(hd.k_reads))
            hd.k_reads.append(self._anchor(1.0))
            hd.k_amps.append(0.731)
            hd.B_entries.append((qi, ki, s_sign))
        else:
            # Keep scalar tie-break amplitude well below existing key norm so it never distorts masks!
            # Calibrate `k_amp` so equalization yields a gentle tie-break (never swamping the mask).
            min_k_amp = min((a for a in hd.k_amps if a > 0), default=4.0)
            a_v = 0.003 if min_k_amp < 0.5 else 0.15
            q_a = 0.08 if (hd.q_amps and min(hd.q_amps) < 0.5) else 4.0
            hd.q_reads.append(self._anchor(q_a))
            hd.gammas.append(abs(scale))
            hd.gamma_inv_sqrt_D.append(False)
            hd.q_amps.append(0.5 * q_a if q_a < 0.5 else q_a)
            hd.k_reads.append(a_v * v)
            hd.k_amps.append(min_k_amp if min_k_amp < 0.5 else 4.0)
            hd.B_entries.append((qi, ki, s_sign * (4.0 if min_k_amp < 0.5 else 60.0)))

    def _emit_bilinear_qk(
        self, hd: _HeadSpec, q_s: LinearStream, k_s: LinearStream, *, scale: float, soft: bool
    ) -> None:
        """Emit direct `Q --B_h--> K` bilinear wires using small-α signed SiLU (`L + 1` Q/K channels, diagonal `B_h = I`, 0 MLPs!)!"""
        Wq = self._mat_of(q_s)
        Wk = self._mat_of(k_s)
        L = min(Wq.shape[0], Wk.shape[0])
        alpha_b = 0.05
        ref_b = 1.0
        s_ref = ref_b / (1.0 + math.exp(-ref_b))
        cal_gamma = (s_ref * s_ref / (0.25 * alpha_b * alpha_b)) * abs(scale) if soft else abs(scale)
        q0, k0 = len(hd.q_reads), len(hd.k_reads)
        sgn = 1.0 if scale >= 0 else -1.0
        for i in range(L):
            hd.q_reads.append(alpha_b * Wq[i])
            hd.gammas.append(cal_gamma)
            hd.gamma_inv_sqrt_D.append(soft)
            hd.k_reads.append(alpha_b * Wk[i])
            hd.B_entries.append((q0 + i, k0 + i, sgn))
        hd.q_ref_channels.add(len(hd.q_reads))
        hd.q_reads.append(self._anchor(ref_b)); hd.gammas.append(1.0); hd.gamma_inv_sqrt_D.append(False)
        hd.k_ref_channels.add(len(hd.k_reads))
        hd.k_reads.append(self._anchor(ref_b))

    # --- Block AttnRes static overwrite router analysis ---
    def _maybe_enable_overwrite_routers(self, reads: np.ndarray) -> None:
        """Detect when readout depends ONLY on slots written in the final routing block (no `bank_0` / anchor read!)
        so a static overwrite router `(router 0 (bias -15 ... 15))` lets final-block outputs reuse `bank_0` slots
        at 0 unit cost and 0 interference across `btga`, `hybrid`, AND `bgdn`!"""
        if self._custom_readout_router is not None or self._scalar_readout or self.out_dim < 2:
            return
        if not self.layers or self.prog.blocks is not None:
            return
        ro_cols = set(np.flatnonzero(np.abs(reads).max(axis=0) > 1e-12).tolist())
        if not ro_cols or any(s < self._n_embed_slots for s in ro_cols):
            return
        # Determine the final routing block boundaries!
        n_l = len(self.layers)
        if self.prog.arch == "hybrid":
            if self._hybrid_period is None:
                K_est = n_l + 1
                last_blk_start = 0
            else:
                K_est = self._hybrid_period
                last_blk_start = ((n_l - 1) // K_est) * K_est
        elif self.prog.arch == "btga":
            last_blk_start = n_l - 1
        else:  # bgdn
            last_blk_start = 0

        final_written: set[int] = set()
        earlier_written: set[int] = set()
        for li, lb in enumerate(self.layers):
            wset = final_written if li >= last_blk_start else earlier_written
            for hd in lb.heads:
                for _, _, w_v in hd.ov_units:
                    wset.update(np.flatnonzero(np.abs(w_v) > 1e-12).tolist())
            for _, _, d_v in lb.mlps:
                wset.update(np.flatnonzero(np.abs(d_v) > 1e-12).tolist())
        if ro_cols.issubset(final_written) and not (ro_cols & earlier_written):
            self._overwrite_readout_bank_only = True
            if self.prog.arch == "btga" and n_l >= 2:
                self._use_per_layer_blocks = True

    # --- Head packing, Q/K fusion & liveness-based slot packing ---
    def _merge_compatible_heads(self) -> None:
        for lb in self.layers:
            if len(lb.heads) <= 1:
                continue
            is_bgdn = lb.mixer == "bgdn"
            merged: list[_HeadSpec] = []
            buckets: dict[tuple[Any, ...], list[Any]] = {}
            zero_d = np.zeros(self.d, dtype=np.float64)
            for hd in lb.heads:
                if is_bgdn and any(r == 100 for r in hd.ov_rho_pow):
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
                            if tgt.gamma_inv_sqrt_D != hd.gamma_inv_sqrt_D:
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
                        tgt.ov_units.extend(hd.ov_units)
                        tgt.ov_rho_pow.extend(hd.ov_rho_pow)
                        if is_bgdn:
                            tgt.v_convs.extend(hd.v_convs)
                        placed = True
                        break
                if not placed:
                    merged.append(hd)
                    entry = (hd, q_pad, k_pad, ar_h, br_h)
                    buckets.setdefault(sig, []).append(entry)
            lb.heads = merged
            # Z-transform inverse-filter merge: fold stateless spherical-code lag-`k` bGDN shift head(s)
            # into an existing constant-decay (`r = 1 - beta`) bGDN head in the same layer via
            # `v_conv = [..., -r, +1, ...]` (eliminates a whole bGDN head -> `kv_overflow: H=2, u=14`!)!
            if is_bgdn and len(lb.heads) >= 2:
                decay_targets = [h for h in lb.heads if h.z_decay_beta is not None]
                if decay_targets:
                    tgt = decay_targets[0]
                    beta_d = float(tgt.z_decay_beta)
                    r_d = 1.0 - beta_d
                    alpha_z = 0.002
                    kept: list[_HeadSpec] = []
                    for hd in lb.heads:
                        if hd is not tgt and hd.z_shift_meta is not None:
                            k_sh, alpha_old = hd.z_shift_meta
                            if k_sh + 1 < self.conv_size:
                                c_z = np.zeros(self.conv_size, dtype=np.float64)
                                c_z[self.conv_size - 1 - k_sh] = 1.0
                                c_z[self.conv_size - 1 - (k_sh + 1)] = -r_d
                                v_scale = alpha_z / max(alpha_old, 1e-9)
                                w_scale = 2.0 / max(0.5 * beta_d * alpha_z, 1e-12)
                                for (g_v, v_v, w_v), rp in zip(hd.ov_units, hd.ov_rho_pow):
                                    tgt.ov_units.append((g_v.copy(), v_v * v_scale, w_v * w_scale))
                                    tgt.ov_rho_pow.append(rp)
                                    tgt.v_convs.append(c_z.copy())
                                continue
                        kept.append(hd)
                    lb.heads = kept

    def _fuse_head_qk(self) -> None:
        for lb in self.layers:
            is_bgdn = lb.mixer == "bgdn"
            for hd in lb.heads:
                if not hd.q_reads and not hd.k_reads:
                    continue
                new_k: list[np.ndarray] = []
                new_kc: list[np.ndarray] = []
                new_k_refs: set[int] = set()
                new_k_amps: list[float] = []
                k_buckets: dict[Any, list[int]] = {}
                k_map: dict[int, int] = {}
                for ki, kr in enumerate(hd.k_reads):
                    kr_p = _pad_vec(kr, self.d)
                    kc = hd.k_convs[ki] if is_bgdn else None
                    bk = (np.round(kr_p, 4).tobytes(), np.round(kc, 4).tobytes() if (is_bgdn and kc is not None) else None)
                    found = -1
                    for nk_i in k_buckets.get(bk, ()):
                        if np.allclose(kr_p, new_k[nk_i], atol=1e-6) and ((not is_bgdn) or np.allclose(kc, new_kc[nk_i], atol=1e-6)):
                            found = nk_i
                            break
                    if found >= 0:
                        k_map[ki] = found
                        if ki in hd.k_ref_channels:
                            new_k_refs.add(found)
                    else:
                        nk_idx = len(new_k)
                        k_map[ki] = nk_idx
                        new_k.append(kr_p)
                        if ki in hd.k_ref_channels:
                            new_k_refs.add(nk_idx)
                        if ki < len(hd.k_amps):
                            new_k_amps.append(hd.k_amps[ki])
                        elif new_k_amps:
                            new_k_amps.append(0.0)
                        if is_bgdn and kc is not None:
                            new_kc.append(kc)
                        k_buckets.setdefault(bk, []).append(nk_idx)

                new_q: list[np.ndarray] = []
                new_qc: list[np.ndarray] = []
                new_gm: list[float] = []
                new_gflag: list[bool] = []
                new_q_refs: set[int] = set()
                new_q_amps: list[float] = []
                q_buckets: dict[Any, list[int]] = {}
                q_map: dict[int, tuple[int, float]] = {}
                for qi, qr in enumerate(hd.q_reads):
                    qr_p = _pad_vec(qr, self.d)
                    qc = hd.q_convs[qi] if is_bgdn else None
                    gm = hd.gammas[qi] if (not is_bgdn and qi < len(hd.gammas)) else 1.0
                    gf = hd.gamma_inv_sqrt_D[qi] if (not is_bgdn and qi < len(hd.gamma_inv_sqrt_D)) else False
                    bq = (np.round(qr_p, 4).tobytes(), np.round(qc, 4).tobytes() if (is_bgdn and qc is not None) else None, gf)
                    found = -1
                    q_sc = 1.0
                    for nq_i in q_buckets.get(bq, ()):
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
                        if qi in hd.q_ref_channels:
                            new_q_refs.add(found)
                    else:
                        nq_idx = len(new_q)
                        q_map[qi] = (nq_idx, 1.0)
                        new_q.append(qr_p)
                        if qi in hd.q_ref_channels:
                            new_q_refs.add(nq_idx)
                        if qi < len(hd.q_amps):
                            new_q_amps.append(hd.q_amps[qi])
                        elif new_q_amps:
                            new_q_amps.append(0.0)
                        if is_bgdn and qc is not None:
                            new_qc.append(qc)
                        elif not is_bgdn:
                            new_gm.append(gm)
                            new_gflag.append(gf)
                        q_buckets.setdefault(bq, []).append(nq_idx)

                b_acc: dict[tuple[int, int], float] = {}
                for qi, ki, bv in hd.B_entries:
                    if qi not in q_map or ki not in k_map:
                        continue
                    nqi, qsc = q_map[qi]
                    nki = k_map[ki]
                    b_acc[(nqi, nki)] = b_acc.get((nqi, nki), 0.0) + bv * qsc
                hd.k_reads = new_k
                hd.q_reads = new_q
                hd.k_ref_channels = new_k_refs
                hd.q_ref_channels = new_q_refs
                if hd.k_amps:
                    hd.k_amps = new_k_amps
                if hd.q_amps:
                    hd.q_amps = new_q_amps
                if is_bgdn:
                    hd.k_convs = new_kc
                    hd.q_convs = new_qc
                else:
                    hd.gammas = new_gm
                    hd.gamma_inv_sqrt_D = new_gflag
                hd.B_entries = [(qi, ki, bv) for (qi, ki), bv in b_acc.items() if abs(bv) > 1e-12]

    def _prune_dead_units(self) -> None:
        """Principled dead-unit pruning: strip zero-write OVs/MLPs (preserving bGDN output_norm
        reference channels) and non-reference Q/K channels whose `B_h` row/col is identically zero."""
        for l_idx, lb in enumerate(self.layers):
            is_bgdn = lb.mixer == "bgdn"
            # 1. Strip dead MLPs (`||down|| == 0`), updating `_rho_scale_mlps` indices
            if lb.mlps:
                new_mlps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                new_rp: list[int] = []
                m_remap: dict[int, int] = {}
                for mi, (u_tup, rp) in enumerate(zip(lb.mlps, lb.mlp_rho_pow)):
                    if float(np.abs(u_tup[2]).max()) <= 1e-12:
                        continue
                    m_remap[mi] = len(new_mlps)
                    new_mlps.append(u_tup)
                    new_rp.append(rp)
                lb.mlps = new_mlps
                lb.mlp_rho_pow = new_rp
                self._rho_scale_mlps = [
                    (li, m_remap[mi], fac)
                    for (li, mi, fac) in self._rho_scale_mlps
                    if li != l_idx or mi in m_remap
                ]

            # 2. Strip dead OVs, dead heads, and zero-row/col non-reference Q/K channels
            live_heads: list[_HeadSpec] = []
            for hd in lb.heads:
                has_any_live_ov = any(float(np.abs(w_v).max()) > 1e-12 for _, _, w_v in hd.ov_units)
                if not has_any_live_ov:
                    continue
                new_ov: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                new_orp: list[int] = []
                new_vc: list[np.ndarray] = []
                for ci, (ov_t, rp) in enumerate(zip(hd.ov_units, hd.ov_rho_pow)):
                    is_ref_ov = is_bgdn and rp == 100
                    if float(np.abs(ov_t[2]).max()) <= 1e-12 and not is_ref_ov:
                        continue
                    new_ov.append(ov_t)
                    new_orp.append(rp)
                    if is_bgdn and ci < len(hd.v_convs):
                        new_vc.append(hd.v_convs[ci])
                hd.ov_units = new_ov
                hd.ov_rho_pow = new_orp
                if is_bgdn:
                    hd.v_convs = new_vc

                # Prune Q/K channels with zero B_h row/col (except explicit norm-reference channels)
                if hd.q_reads or hd.k_reads:
                    live_b = [(qi, ki, bv) for (qi, ki, bv) in hd.B_entries if abs(bv) > 1e-12]
                    if not live_b and not is_bgdn:
                        hd.q_reads = []
                        hd.k_reads = []
                        hd.gammas = []
                        hd.gamma_inv_sqrt_D = []
                        hd.B_entries = []
                        hd.q_ref_channels.clear()
                        hd.k_ref_channels.clear()
                        hd.q_amps = []
                        hd.k_amps = []
                    else:
                        used_q = {qi for qi, _, _ in live_b} | (hd.q_ref_channels if live_b else set())
                        used_k = {ki for _, ki, _ in live_b} | (hd.k_ref_channels if live_b else set())
                        keep_q = [qi for qi in range(len(hd.q_reads)) if qi in used_q and float(np.abs(hd.q_reads[qi]).max()) > 1e-12]
                        keep_k = [ki for ki in range(len(hd.k_reads)) if ki in used_k and float(np.abs(hd.k_reads[ki]).max()) > 1e-12]
                        q_re = {old: new for new, old in enumerate(keep_q)}
                        k_re = {old: new for new, old in enumerate(keep_k)}
                        hd.q_reads = [hd.q_reads[i] for i in keep_q]
                        hd.k_reads = [hd.k_reads[i] for i in keep_k]
                        hd.q_ref_channels = {q_re[i] for i in hd.q_ref_channels if i in q_re}
                        hd.k_ref_channels = {k_re[i] for i in hd.k_ref_channels if i in k_re}
                        if hd.q_amps:
                            hd.q_amps = [hd.q_amps[i] for i in keep_q if i < len(hd.q_amps)]
                        if hd.k_amps:
                            hd.k_amps = [hd.k_amps[i] for i in keep_k if i < len(hd.k_amps)]
                        if is_bgdn:
                            hd.q_convs = [hd.q_convs[i] for i in keep_q if i < len(hd.q_convs)]
                            hd.k_convs = [hd.k_convs[i] for i in keep_k if i < len(hd.k_convs)]
                        else:
                            hd.gammas = [hd.gammas[i] for i in keep_q if i < len(hd.gammas)]
                            hd.gamma_inv_sqrt_D = [hd.gamma_inv_sqrt_D[i] for i in keep_q if i < len(hd.gamma_inv_sqrt_D)]
                        hd.B_entries = [
                            (q_re[qi], k_re[ki], bv)
                            for (qi, ki, bv) in live_b
                            if qi in q_re and ki in k_re
                        ]
                live_heads.append(hd)
            lb.heads = live_heads

    def _pack_residual_slots(self, reads: np.ndarray, routing_block_size: int = 0) -> tuple[np.ndarray, int]:
        """Exact post-lowering liveness analysis, dead-slot elimination, and Block-AttnRes-aware slot reuse."""
        if self._skip_pack_for_custom_router:
            return _pad_vec(reads, self.d).copy(), self.d

        d_v = self.d
        L = len(self.layers)
        t_ro = 2 * L + 1
        reads_v = _pad_vec(reads, d_v).copy()

        def_t: list[int | None] = [0 if s < self._n_embed_slots else None for s in range(d_v)]
        use_sites: list[set[int]] = [set() for _ in range(d_v)]

        def _mark_read(vec: np.ndarray | None, ts: int) -> None:
            if vec is None:
                return
            for s in np.flatnonzero(np.abs(vec) > 1e-12).tolist():
                use_sites[s].add(ts)

        def _mark_write(vec: np.ndarray | None, ts: int) -> None:
            if vec is None:
                return
            for s in np.flatnonzero(np.abs(vec) > 1e-12).tolist():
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

        live: list[bool] = [True] * d_v
        for s in range(self._n_embed_slots, d_v):
            if not use_sites[s] and s not in self._null_temp_slots:
                live[s] = False

        phys_of: dict[int, int] = {}
        w_scale_of: dict[int, float] = {}
        phys_last_use: list[int] = []
        phys_bg_amp: list[float] = []
        phys_locked: list[bool] = []
        phys_bank: list[int] = []

        # Drop dead `slot 0` anchor when unused and non-anchor embeddings have positive constant norm!
        drop_anchor = False
        if (
            not use_sites[0]
            and self.eff_vocab is not None
            and self.embed_vecs is not None
            and not self.val_bias_slots
            and self._n_embed_slots >= 2
        ):
            e_sq = (self.embed_vecs[:, 1 : self._n_embed_slots] ** 2).sum(axis=1)
            if self.pos_vecs is not None:
                p_sq = (self.pos_vecs[:, 1 : self._n_embed_slots] ** 2).sum(axis=1)
                tot_sq = e_sq[:, None] + p_sq[None, :]
            else:
                tot_sq = e_sq
            min_sq = float(tot_sq.min())
            max_sq = float(tot_sq.max())
            if min_sq > 1e-3 and (max_sq / min_sq) < 1.05:
                drop_anchor = True
                self._r_sq_embed = max(1e-4, self._r_sq_embed - (self._bias_amp ** 2))

        for s in range(self._n_embed_slots):
            if s == 0 and drop_anchor:
                continue
            p = len(phys_last_use)
            phys_of[s] = p
            w_scale_of[s] = 1.0
            phys_last_use.append(max(use_sites[s]) if use_sites[s] else 0)
            bg_s = 0.0
            if self.embed_vecs is not None and s < self.embed_vecs.shape[1]:
                bg_s += float(np.abs(self.embed_vecs[:, s]).max())
            if self.pos_vecs is not None and s < self.pos_vecs.shape[1]:
                bg_s += float(np.abs(self.pos_vecs[:, s]).max())
            if s in self.val_embed_slots:
                bg_s += 3.0 * abs(self.val_embed_slots[s])
            phys_bg_amp.append(max(bg_s, 0.05))
            phys_locked.append((s == 0) or (s in self._null_temp_slots))
            phys_bank.append(0)
        n_live_embed = len(phys_last_use)

        is_cls_readout = (not self._scalar_readout) and (not getattr(self, "_exact_logits_readout", False)) and (self.out_dim >= 2)
        ro_coalesced: list[tuple[int, float, float]] = []

        def _ro_worst_pert_le(cand_list: list[tuple[int, float, float]], limit: float) -> bool:
            if not cand_list:
                return True
            cols = [b for b, _, _ in cand_list]
            eps_v = np.array([bg / wb for _, bg, wb in cand_list], dtype=np.float64)
            R_sub = reads_v[:, cols]
            if float(np.dot(R_sub.max(axis=0) - R_sub.min(axis=0), eps_v)) <= limit:
                return True
            U = np.unique(R_sub, axis=0)
            if U.shape[0] <= 1:
                return True
            for i in range(U.shape[0] - 1):
                if float((np.abs(U[i + 1 :] - U[i]) @ eps_v).max()) > limit:
                    return False
            return True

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

        # With static overwrite readout router (`_overwrite_readout_bank_only`), final-layer readout slots
        # live in their own clean bank (`bank_B`) and can reuse ANY `bank_0` slots (even slot 0!) with ZERO interference!
        ro_overwrite_next_p = 0

        for gl in groups:
            if any(s in self._null_temp_slots for s in gl):
                for s in gl:
                    p = len(phys_last_use)
                    phys_of[s] = p
                    w_scale_of[s] = 1.0 if s in self._null_temp_slots else WRITE_SCALE
                    phys_last_use.append(max(use_sites[s]) if use_sites[s] else t_ro)
                    phys_bg_amp.append(w_scale_of[s])
                    phys_locked.append(s in self._null_temp_slots)
                    phys_bank.append(-1)
                continue

            dt_g = min(def_t[s] if def_t[s] is not None else 1 for s in gl)
            is_ro_grp = (
                is_cls_readout
                and all(use_sites[s] == {t_ro} for s in gl)
                and not any(s in self._soft_margin_slots for s in gl)
            )
            # Only apply high-gain coalescing / overwrite if written in the FINAL sublayer (or final block with no later writes)
            is_final_sublayer = dt_g >= max(1, 2 * L - 1) or (self._overwrite_readout_bank_only and is_ro_grp and all(
                not (use_sites[s] - {t_ro}) for s in gl
            ))

            placed_grp = False
            if self._overwrite_readout_bank_only and is_ro_grp and is_final_sublayer:
                if ro_overwrite_next_p + len(gl) <= n_live_embed:
                    # Exact 0-interference full-width overwrite into `bank_B`!
                    for s in gl:
                        phys_of[s] = ro_overwrite_next_p
                        w_scale_of[s] = 1.0
                        ro_overwrite_next_p += 1
                    placed_grp = True
                else:
                    # Spill remaining slots into dead small-write slots of the final block (e.g. `argmax`!)
                    free_b0 = list(range(ro_overwrite_next_p, n_live_embed))
                    dead_mid = [
                        p for p in range(n_live_embed, len(phys_last_use))
                        if (not phys_locked[p]) and phys_last_use[p] <= dt_g and phys_bg_amp[p] <= 0.02
                    ]
                    dead_mid.sort(key=lambda p: (phys_bg_amp[p], p))
                    if len(free_b0) + len(dead_mid) >= len(gl):
                        chosen_p = (free_b0 + dead_mid)[: len(gl)]
                        w_g = 2.0
                        for s, p in zip(gl, chosen_p):
                            phys_of[s] = p
                            w_scale_of[s] = w_g
                            if p < n_live_embed:
                                ro_overwrite_next_p = max(ro_overwrite_next_p, p + 1)
                            else:
                                phys_last_use[p] = t_ro
                                phys_locked[p] = True
                        placed_grp = True
            elif is_ro_grp and is_final_sublayer and not self._overwrite_readout_bank_only:
                cands_p = [
                    p for p in range(0 if drop_anchor else 1, len(phys_last_use))
                    if (not phys_locked[p]) and phys_last_use[p] <= dt_g
                ]
                cands_p.sort(key=lambda p: (phys_bg_amp[p], p))
                k_fit = min(len(gl), len(cands_p))
                if k_fit > 0:
                    gl_sorted = sorted(gl, key=lambda s: float(reads_v[:, s].max() - reads_v[:, s].min()))
                    gl_fit = gl_sorted[:k_fit]
                    gl_rest = gl_sorted[k_fit:]
                    chosen_p = cands_p[:k_fit]
                    max_bg = max(phys_bg_amp[p] for p in chosen_p)
                    is_int_grp = any(s in self._int_margin_slots for s in gl_fit)
                    max_sens = max(float(reads_v[:, s].max() - reads_v[:, s].min()) for s in gl_fit)
                    # For 1-slot integer-margin quadratic readouts (`hist`, `count_prev`), adjacent classes
                    # differ by `step = max_c |R[c+1] - R[c]|` against margin `6.0`, so `step * bg / w_g <= 1.8`
                    # guarantees count error <= 0.15 << 0.5!
                    quad_ok = False
                    if is_int_grp and len(gl_fit) == 1 and reads_v.shape[0] >= 3:
                        col_s = reads_v[:, gl_fit[0]]
                        diffs_c = np.diff(col_s)
                        if np.allclose(diffs_c, diffs_c[0], atol=1e-4) and abs(float(diffs_c[0])) > 1e-6:
                            step_adj = abs(float(diffs_c[0]))
                            w_g = min(20.0, max(1.5, step_adj * max_bg / 1.5))
                            quad_ok = (step_adj * max_bg / w_g) <= 2.0
                    if quad_ok:
                        for s, p in zip(gl_fit, chosen_p):
                            phys_of[s] = p
                            w_scale_of[s] = w_g
                            phys_last_use[p] = t_ro
                            phys_bg_amp[p] += w_g
                            phys_locked[p] = True
                        ro_coalesced.append((gl_fit[0], max_bg, w_g))
                        placed_grp = True
                    else:
                        w_cap = 20.0 if is_int_grp else 15.0
                        w_g = min(w_cap, max(1.5, max_bg * max_sens / 0.25))
                        trial = [(s, phys_bg_amp[p], w_g) for s, p in zip(gl_fit, chosen_p)]
                        if (max_bg * max_sens / w_g) <= 1.6 and _ro_worst_pert_le(ro_coalesced + trial, 2.4):
                            for s, p in zip(gl_fit, chosen_p):
                                phys_of[s] = p
                                w_scale_of[s] = w_g
                                phys_last_use[p] = t_ro
                                phys_bg_amp[p] += w_g
                                phys_locked[p] = True
                            ro_coalesced.extend(trial)
                            if gl_rest:
                                w_layer_r = (dt_g - 1) // 2
                                K_br_r = routing_block_size if routing_block_size > 0 else L
                                w_bank_r = 1 + (w_layer_r // K_br_r) if K_br_r > 0 else 1
                                for s in gl_rest:
                                    p_new = len(phys_last_use)
                                    phys_of[s] = p_new
                                    ws_r = 0.008 if s in self._small_write_slots else WRITE_SCALE
                                    w_scale_of[s] = ws_r
                                    phys_last_use.append(t_ro)
                                    phys_bg_amp.append(ws_r)
                                    phys_locked.append(False)
                                    phys_bank.append(w_bank_r)
                            placed_grp = True

            # Multi-block dead-slot reuse (supports `K = 1` per-layer blocks AND multi-block models with MLPs!):
            # 1. Partial-bank dropping: reuse physical slots from any earlier bank `1 <= b_old < w_bank` whose
            #    slots are ALL dead at or before `dt_g`, dropping `b_old` via `-15.0` router bias on `w_layer` MLP,
            #    all future layers, and `readout_router` (keeps `bank_0` live -> `rank: d = 9`!).
            # 2. High-gain dead `bank_0` reuse: under overwrite readout routers, intermediate discrete/hypercube
            #    outputs reuse dead `bank_0` slots at `w = 15.0`, then subsequent hops drop intermediate banks
            #    `1..li-1` via `attn_router` (`hop4`/`hop8`/`hopK` stay at constant `d = 6`!).
            K_br_eff = routing_block_size if routing_block_size > 0 else L
            n_blks_eff = L // K_br_eff if K_br_eff > 0 else 1
            if (not placed_grp) and n_blks_eff >= 2 and (not is_ro_grp):
                w_layer = (dt_g - 1) // 2
                w_blk = w_layer // K_br_eff
                w_bank = 1 + w_blk
                # Find banks `1 <= b_old < w_bank` whose slots are ALL dead by `dt_g`
                dead_banks: set[int] = set()
                for b_cand in range(1, w_bank):
                    b_slots = [p for p in range(0, len(phys_last_use)) if phys_bank[p] == b_cand]
                    if b_slots and all((not phys_locked[p]) and phys_last_use[p] <= dt_g for p in b_slots):
                        dead_banks.add(b_cand)
                dead_p = [
                    p for p in range(0, len(phys_last_use))
                    if phys_bank[p] in dead_banks and (not phys_locked[p]) and phys_last_use[p] <= dt_g
                ]
                if len(dead_p) >= len(gl):
                    chosen_p = dead_p[: len(gl)]
                    dropped_banks = {phys_bank[p] for p in chosen_p}
                    lu_g = max((max(use_sites[s]) for s in gl if use_sites[s]), default=t_ro)
                    reuses_b0 = any(p < n_live_embed for p in chosen_p)
                    ws_g = 15.0 if reuses_b0 else (0.008 if any(s in self._small_write_slots for s in gl) else WRITE_SCALE)
                    for s, p in zip(gl, chosen_p):
                        phys_of[s] = p
                        w_scale_of[s] = ws_g
                        phys_last_use[p] = lu_g
                        phys_bg_amp[p] = ws_g
                        phys_bank[p] = w_bank
                        if ws_g > 1.0:
                            self._high_gain_write_slots.add(p)
                    # If written by `w_layer` attn (`dt_g == 2*w_layer + 1`), drop `dropped_banks` at `w_layer` MLP too!
                    if dt_g == 2 * w_layer + 1:
                        n_b_w = 1 + (w_layer // K_br_eff)
                        if self.layers[w_layer].mlp_router_bias is None:
                            self.layers[w_layer].mlp_router_bias = [0.0] * (n_b_w + 1)
                        for b_old in dropped_banks:
                            if b_old < len(self.layers[w_layer].mlp_router_bias):
                                self.layers[w_layer].mlp_router_bias[b_old] = -15.0
                    first_future_l = (w_blk + 1) * K_br_eff
                    for li_future in range(first_future_l, L):
                        n_b_f = 1 + (li_future // K_br_eff)
                        n_src_a_f = n_b_f if (li_future % K_br_eff == 0) else (n_b_f + 1)
                        if self.layers[li_future].attn_router_bias is None:
                            self.layers[li_future].attn_router_bias = [0.0] * n_src_a_f
                        for b_old in dropped_banks:
                            if b_old < len(self.layers[li_future].attn_router_bias):
                                self.layers[li_future].attn_router_bias[b_old] = -15.0
                        if self.layers[li_future].mlp_router_bias is None:
                            self.layers[li_future].mlp_router_bias = [0.0] * (n_b_f + 1)
                        for b_old in dropped_banks:
                            if b_old < len(self.layers[li_future].mlp_router_bias):
                                self.layers[li_future].mlp_router_bias[b_old] = -15.0
                    self._dropped_ro_banks.update(dropped_banks)
                    placed_grp = True
                elif (
                    self._overwrite_readout_bank_only
                    and K_br_eff == 1
                    and w_layer == 0
                    and not any(
                        s in self._small_write_slots or s in self._soft_margin_slots or s in self._int_margin_slots
                        for s in gl
                    )
                ):
                    dead_b0 = [
                        p for p in range(0 if drop_anchor else 1, n_live_embed)
                        if (not phys_locked[p]) and phys_last_use[p] <= dt_g and phys_bank[p] == 0
                    ]
                    if len(dead_b0) >= len(gl):
                        chosen_p = dead_b0[: len(gl)]
                        lu_g = max((max(use_sites[s]) for s in gl if use_sites[s]), default=t_ro)
                        ws_g = 15.0
                        for s, p in zip(gl, chosen_p):
                            phys_of[s] = p
                            w_scale_of[s] = ws_g
                            phys_last_use[p] = lu_g
                            phys_bg_amp[p] = ws_g
                            phys_bank[p] = w_bank
                            self._high_gain_write_slots.add(p)
                        placed_grp = True

            if not placed_grp:
                w_layer_n = (dt_g - 1) // 2
                w_bank_n = 1 + (w_layer_n // K_br_eff) if K_br_eff > 0 else 1
                for s in gl:
                    lu_s = max(use_sites[s]) if use_sites[s] else t_ro
                    p = len(phys_last_use)
                    phys_of[s] = p
                    if s in self._small_write_slots:
                        ws = 0.008
                    elif self._scalar_readout and use_sites[s] == {t_ro}:
                        ws = 0.03
                    else:
                        ws = WRITE_SCALE
                    w_scale_of[s] = ws
                    phys_last_use.append(lu_s)
                    phys_bg_amp.append(ws)
                    phys_locked.append(False)
                    phys_bank.append(w_bank_n)

        d_new = len(phys_last_use)

        def _remap_read(vec: np.ndarray | None) -> np.ndarray | None:
            if vec is None:
                return None
            out = np.zeros(d_new, dtype=np.float64)
            vp = _pad_vec(vec, d_v)
            for s in np.flatnonzero(np.abs(vp) > 1e-12).tolist():
                if s in phys_of:
                    out[phys_of[s]] += vp[s] / w_scale_of[s]
            return out

        def _remap_write(vec: np.ndarray | None) -> np.ndarray | None:
            if vec is None:
                return None
            out = np.zeros(d_new, dtype=np.float64)
            vp = _pad_vec(vec, d_v)
            for s in np.flatnonzero(np.abs(vp) > 1e-12).tolist():
                if s in phys_of:
                    out[phys_of[s]] += vp[s] * w_scale_of[s]
            return out

        if self.embed_vecs is not None:
            e_new = np.zeros((self.embed_vecs.shape[0], d_new), dtype=np.float64)
            for s in range(min(self.embed_vecs.shape[1], self._n_embed_slots)):
                if s in phys_of:
                    e_new[:, phys_of[s]] = self.embed_vecs[:, s]
            self.embed_vecs = e_new
        if self.pos_vecs is not None:
            p_new = np.zeros((self.pos_vecs.shape[0], d_new), dtype=np.float64)
            for s in range(min(self.pos_vecs.shape[1], self._n_embed_slots)):
                if s in phys_of:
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

    # --- Finalization into multi-block `asm.Listing` ---
    def _finalize(self, reads: np.ndarray) -> asm.Listing:
        # 1. Pad layers to a valid `(B, K)` periodic schedule for `hybrid` / `btga` / `bgdn`!
        if not self.layers:
            mx = "btga" if self.prog.arch == "btga" else "bgdn"
            self.layers.append(_LayerBuilder(mixer=mx))

        if self.prog.arch == "hybrid":
            if self._hybrid_period is None:
                # Only `bgdn` layers emitted so far -> append 1 `btga` to close a single block of period `K = len + 1`!
                self.layers.append(_LayerBuilder(mixer="btga"))
                routing_block_size = len(self.layers)
            else:
                K_hyb = self._hybrid_period
                # Pad to complete the last block of length `K_hyb`
                rem = len(self.layers) % K_hyb
                if rem != 0:
                    for _ in range(K_hyb - rem):
                        idx = len(self.layers)
                        mx = "btga" if (idx + 1) % K_hyb == 0 else "bgdn"
                        self.layers.append(_LayerBuilder(mixer=mx))
                routing_block_size = K_hyb
        elif self.prog.blocks is not None:
            B_req, K_req = self.prog.blocks
            while len(self.layers) < B_req * K_req:
                self.layers.append(_LayerBuilder(mixer=self.prog.arch))
            routing_block_size = K_req
        elif self._use_per_layer_blocks or (self.prog.arch == "btga" and len(self.layers) >= 2):
            routing_block_size = 1
        else:
            routing_block_size = len(self.layers)

        # 2. Head packing + Q/K fusion + dead-unit pruning + liveness-based slot packing + post-pack pruning
        self._merge_compatible_heads()
        self._fuse_head_qk()
        self._prune_dead_units()
        reads, packed_d = self._pack_residual_slots(reads, routing_block_size=routing_block_size)
        self._prune_dead_units()

        # 3. Independent minimal `(H, D)` per mixer kind (`bgdn` vs `btga`) and minimal `d = packed_d`!
        d = max(1, packed_d)
        M = max((len(lb.mlps) for lb in self.layers), default=0)

        def _mixer_geom(mx: str) -> tuple[int, int]:
            m_layers = [lb for lb in self.layers if lb.mixer == mx]
            if not m_layers:
                return 1, 1
            H_m = max(1, max((len(lb.heads) for lb in m_layers), default=1))
            D_m = 1
            for lb in m_layers:
                for hd in lb.heads:
                    D_m = max(D_m, len(hd.q_reads), len(hd.k_reads), len(hd.ov_units))
            return H_m, D_m

        H_btga, D_btga = _mixer_geom("btga")
        H_bgdn, D_bgdn = _mixer_geom("bgdn")
        H_hdr, D_hdr = (H_btga, D_btga) if any(lb.mixer == "btga" for lb in self.layers) else (H_bgdn, D_bgdn)

        # 4. Build embeddings & pos padded to `d`
        if self.eff_vocab is not None:
            embed = _pad_vec(self.embed_vecs, d).astype(np.float32)
            val_bias = None
        else:
            embed = np.zeros((1, d), dtype=np.float32)
            for s, v in self.val_embed_slots.items():
                embed[0, s] = np.float32(v)
            val_bias = None
            if not self.prog.ape:
                val_bias = np.zeros(d, dtype=np.float32)
                for s, v in self.val_bias_slots.items():
                    val_bias[s] = np.float32(v)

        pos = np.zeros((self.prog.n, d), dtype=np.float32)
        if self.pos_vecs is not None:
            pos[:, : self.pos_vecs.shape[1]] = self.pos_vecs.astype(np.float32)

        # 5. Calibrate each layer's reads/writes for exact `RMSNorm` `rho` and `bGDN` `sqrt(D_bgdn)`
        r_sq = float(self._r_sq_embed)
        bank_sq: list[float] = [float(self._r_sq_embed)]
        use_bank_sq = bool(self._high_gain_write_slots) and routing_block_size == 1
        sqrt_D_bgdn = math.sqrt(D_bgdn)
        sqrt_D_btga = math.sqrt(D_btga)

        out_layers: list[asm.Layer] = []
        rho_scale_map = {(li, mi): fac for li, mi, fac in self._rho_scale_mlps}
        rho_scale_deferred: list[tuple[int, int, float, float]] = []  # (l, mi, factor, rho_mlp)

        for l_idx, lb in enumerate(self.layers):
            lH, lD = (H_btga, D_btga) if lb.mixer == "btga" else (H_bgdn, D_bgdn)
            if use_bank_sq:
                arb = lb.attn_router_bias
                r_sq_eff = sum(
                    bank_sq[bi] for bi in range(len(bank_sq))
                    if arb is None or bi >= len(arb) or arb[bi] > -5.0
                )
            else:
                r_sq_eff = r_sq
            rho_attn = math.sqrt(max(1e-6, r_sq_eff) / d)
            q = np.zeros((lH, lD, d), dtype=np.float32)
            k = np.zeros((lH, lD, d), dtype=np.float32)
            B_arr = np.broadcast_to(np.eye(lD, dtype=np.float32), (lH, lD, lD)).copy()
            ov = np.zeros((lH, lD, 3, d), dtype=np.float32)
            mlp = np.zeros((M, 3, d), dtype=np.float32)

            attn_write_sq = 0.0
            if lb.mixer == "btga":
                gamma = np.ones((lH, lD), dtype=np.float32)
                for h_i, hd in enumerate(lb.heads):
                    if hd.q_reads or hd.k_reads:
                        B_arr[h_i, : len(hd.q_reads)] = 0.0
                    # Equalize mixed small-α vs O(1) channel amplitudes inside non-soft bTGA heads!
                    is_soft_hd = any(hd.gamma_inv_sqrt_D)
                    q_amps = [hd.q_amps[i] if i < len(hd.q_amps) and hd.q_amps[i] > 0 else 4.0 for i in range(len(hd.q_reads))]
                    k_amps = [hd.k_amps[i] if i < len(hd.k_amps) and hd.k_amps[i] > 0 else 4.0 for i in range(len(hd.k_reads))]
                    max_qa = max(q_amps) if q_amps else 1.0
                    max_ka = max(k_amps) if k_amps else 1.0
                    for qi, qr in enumerate(hd.q_reads):
                        q[h_i, qi] = _pad_vec(qr, d) * rho_attn
                        gm = hd.gammas[qi] if qi < len(hd.gammas) else 1.0
                        if qi < len(hd.gamma_inv_sqrt_D) and hd.gamma_inv_sqrt_D[qi]:
                            gm = gm / sqrt_D_btga
                        gamma[h_i, qi] = gm
                    for ki, kr in enumerate(hd.k_reads):
                        k[h_i, ki] = _pad_vec(kr, d) * rho_attn
                    for qi, ki, bv in hd.B_entries:
                        eq_sc = 1.0
                        if not is_soft_hd and q_amps and k_amps:
                            qa = q_amps[qi]
                            ka = k_amps[ki]
                            if max_qa > 2.5 * qa or max_ka > 2.5 * ka:
                                eq_sc = (max_qa / qa) * (max_ka / ka)
                        B_arr[h_i, qi, ki] = bv * eq_sc
                    for ci, ((g_v, v_v, w_v), rp) in enumerate(zip(hd.ov_units, hd.ov_rho_pow)):
                        ov[h_i, ci, 0] = _pad_vec(g_v, d) * rho_attn
                        ov[h_i, ci, 1] = _pad_vec(v_v, d)
                        ov[h_i, ci, 2] = _pad_vec(w_v, d) * (rho_attn ** rp)
                    non_small_ovs = sum(1 for _, _, w_v in hd.ov_units if float(np.abs(w_v).max()) > 0.025)
                    if non_small_ovs:
                        attn_write_sq += (WRITE_SCALE ** 2) * max(1, non_small_ovs // 4)
                ly = asm.Layer(mixer="btga", q=q, k=k, B=B_arr, ov=ov, mlp=mlp, gamma=gamma)
            else:
                K_c = self.conv_size
                q_conv = np.zeros((lH, lD, K_c), dtype=np.float32)
                k_conv = np.zeros((lH, lD, K_c), dtype=np.float32)
                v_conv = np.zeros((lH, lD, K_c), dtype=np.float32)
                a_read = np.zeros((lH, d), dtype=np.float32)
                b_read = np.zeros((lH, d), dtype=np.float32)
                A_log = np.zeros(lH, dtype=np.float32)
                dt_bias = np.full(lH, -15.0, dtype=np.float32)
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
                    for ci, ((g_v, v_v, w_v), vc, rp) in enumerate(zip(hd.ov_units, hd.v_convs, hd.ov_rho_pow)):
                        ov[h_i, ci, 0] = _pad_vec(g_v, d) * rho_attn
                        ov[h_i, ci, 1] = _pad_vec(v_v, d) * rho_attn
                        if rp == 100:
                            ov[h_i, ci, 2] = _pad_vec(w_v, d) / sqrt_D_bgdn
                        else:
                            ov[h_i, ci, 2] = _pad_vec(w_v, d) * (rho_attn ** rp)
                        v_conv[h_i, ci] = vc
                    non_small_ovs = sum(1 for _, _, w_v in hd.ov_units if float(np.abs(w_v).max()) > 0.025)
                    if non_small_ovs:
                        attn_write_sq += (WRITE_SCALE ** 2) * max(1, non_small_ovs // 4)
                ly = asm.Layer(
                    mixer="bgdn", q=q, k=k, B=B_arr, ov=ov, mlp=mlp,
                    q_conv=q_conv, k_conv=k_conv, v_conv=v_conv,
                    a_read=a_read, b_read=b_read, A_log=A_log, dt_bias=dt_bias,
                )

            r_sq_mlp = r_sq_eff + attn_write_sq
            rho_mlp = math.sqrt(max(1e-6, r_sq_mlp) / d)
            for mi, ((g_v, u_v, d_v_w), rp) in enumerate(zip(lb.mlps, lb.mlp_rho_pow)):
                ly.mlp[mi, 0] = _pad_vec(g_v, d)
                ly.mlp[mi, 1] = _pad_vec(u_v, d)
                ly.mlp[mi, 2] = _pad_vec(d_v_w, d) * (rho_mlp ** rp)
                if (l_idx, mi) in rho_scale_map:
                    rho_scale_deferred.append((l_idx, mi, rho_scale_map[(l_idx, mi)], rho_mlp))
            # Exclude null-space `ρ`-modulation and small-write threshold bank units from `r_sq` baseline!
            non_null_mlps = sum(
                1 for mi in range(len(lb.mlps))
                if (l_idx, mi) not in rho_scale_map and float(np.abs(lb.mlps[mi][2]).max()) > 0.025
            )
            r_sq = r_sq_mlp + ((WRITE_SCALE ** 2) * max(1, non_null_mlps // 4) if non_null_mlps else 0.0)
            if use_bank_sq:
                cur_bsq = 0.0
                for hd in lb.heads:
                    for g_v, _, w_v in hd.ov_units:
                        eff_w = (0.5 if float(np.abs(g_v).max()) <= 1e-12 else 1.0) * float(np.linalg.norm(w_v))
                        cur_bsq += eff_w * eff_w
                bank_sq.append(cur_bsq)
            out_layers.append(ly)

        # Calibrate deferred `W_U`-null-space `ρ`-modulation MLPs using exact final `sqrt(r_sq)`!
        r_norm_out = math.sqrt(max(1e-6, r_sq))
        for l_idx, mi, factor, _ in rho_scale_deferred:
            out_layers[l_idx].mlp[mi, 2] *= np.float32(factor * r_norm_out)

        rho_out = math.sqrt(max(1e-6, r_sq) / d)
        reads_pad = _pad_vec(reads, d) * rho_out

        # 6. Build Block AttnRes routers (`attn_router`, `mlp_router`, `readout_router`)
        L_tot = len(out_layers)
        K_br = routing_block_size
        n_blocks = L_tot // K_br
        z_q = np.zeros(d, dtype=np.float32)

        for li, ly in enumerate(out_layers):
            n_banks = 1 + (li // K_br)
            n_src_a = n_banks if (li % K_br == 0) else (n_banks + 1)
            if n_src_a >= 2:
                b_a = np.zeros(n_src_a, dtype=np.float32)
                if self.layers[li].attn_router_bias is not None:
                    b_a = np.array(self.layers[li].attn_router_bias, dtype=np.float32)
                ly.attn_router = (z_q.copy(), b_a)
            if M > 0:
                n_src_m = n_banks + 1
                b_m = np.zeros(n_src_m, dtype=np.float32)
                if self.layers[li].mlp_router_bias is not None:
                    b_m = np.array(self.layers[li].mlp_router_bias, dtype=np.float32)
                ly.mlp_router = (z_q.copy(), b_m)

        n_ro_banks = 1 + n_blocks
        if self._custom_readout_router is not None:
            rq, rb = self._custom_readout_router
            if len(rb) == n_ro_banks:
                ro_router = (_pad_vec(rq, d).astype(np.float32), rb.astype(np.float32))
            else:
                rb_pad = np.full(n_ro_banks, -15.0, dtype=np.float32)
                rb_pad[: len(rb)] = rb
                ro_router = (_pad_vec(rq, d).astype(np.float32), rb_pad)
        elif self._overwrite_readout_bank_only:
            # Static overwrite router `(router 0 (bias -15 ... 15))`: selects ONLY the final block!
            rb_ow = np.full(n_ro_banks, -15.0, dtype=np.float32)
            rb_ow[-1] = 15.0
            ro_router = (z_q.copy(), rb_ow)
        elif self._dropped_ro_banks:
            rb_dr = np.zeros(n_ro_banks, dtype=np.float32)
            for b_old in self._dropped_ro_banks:
                if 0 <= b_old < n_ro_banks:
                    rb_dr[b_old] = -15.0
            ro_router = (z_q.copy(), rb_dr)
        else:
            ro_router = (z_q.copy(), np.zeros(n_ro_banks, dtype=np.float32))

        return asm.Listing(
            arch=self.prog.arch,
            n=self.prog.n,
            readout=self.prog.readout,
            causal=self.prog.causal,
            pos_embed=self.prog.ape,
            heads=H_hdr,
            head_dim=D_hdr,
            mlp_dim=M,
            d=d,
            vocab=self.eff_vocab,
            out=self.out_dim,
            embed=embed,
            pos=pos,
            layers=out_layers,
            reads=reads_pad.astype(np.float32),
            conv_size=self.conv_size if self.prog.arch in ("hybrid", "bgdn") else 0,
            val_bias=val_bias,
            routing_block_size=K_br,
            readout_router=ro_router,
        )


# --- Fixed-W_U sparse target projection (LM score algebra) ---------------------------------------

_PROJ_CHOL_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, tuple[float, ...]]] = OrderedDict()
_PROJ_CHOL_CACHE_MAX = 8


def _array_fp(arr: np.ndarray) -> tuple[float, ...]:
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
    """Project sparse `(vote cond targets weight)` target boosts onto a fixed unembedding
    matrix `W_U [C, d]`, returning the minimum-norm residual write direction `u [d]` such that
    `W_U @ u` concentrates `weight` on `targets`."""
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


# --- Public API ----------------------------------------------------------------------------------

def compile_program(
    prog: shrdlu.Program | str,
    *,
    conv_size: int = 4,
    tokenizer: Any | None = None,
    encode_token: Callable[[str], list[int] | tuple[int, ...] | int | None] | None = None,
    vocab_size: int | None = None,
) -> asm.Listing:
    """Deterministically compile a `shrdlu` v4 program (or source string) into an exact `etaoin` `Listing`."""
    p = shrdlu.parse_program(prog) if isinstance(prog, str) else prog
    return _Compiler(
        p,
        conv_size=conv_size,
        tokenizer=tokenizer,
        encode_token=encode_token,
        vocab_size=vocab_size,
    ).compile_program()


def compile_file(
    path: str | Path,
    *,
    conv_size: int = 4,
    tokenizer: Any | None = None,
    encode_token: Callable[[str], list[int] | tuple[int, ...] | int | None] | None = None,
    vocab_size: int | None = None,
) -> asm.Listing:
    """Read a `.shrdlu` v4 file from disk and compile it into an `asm.Listing`."""
    src = Path(path).read_text()
    return compile_program(
        src,
        conv_size=conv_size,
        tokenizer=tokenizer,
        encode_token=encode_token,
        vocab_size=vocab_size,
    )


def verify_compiled(
    prog: shrdlu.Program | str,
    lst: asm.Listing,
    x: torch.Tensor | None = None,
    *,
    n_samples: int = 128,
    seed: int = 0,
    tokenizer: Any | None = None,
    encode_token: Callable[[str], list[int] | tuple[int, ...] | int | None] | None = None,
    vocab_size: int | None = None,
) -> dict[str, float]:
    """Verify a compiled `asm.Listing` against `shrdlu.eval_program` on `x` (or random inputs)."""
    p = shrdlu.parse_program(prog) if isinstance(prog, str) else prog
    eff_v = vocab_size if vocab_size is not None else (p.vocab if p.vocab is not None else lst.vocab)
    if x is None:
        g = torch.Generator().manual_seed(seed)
        if eff_v is not None:
            x = torch.randint(0, eff_v, (n_samples, p.n), generator=g)
        else:
            x = torch.randn(n_samples, p.n, generator=g)
    ev = shrdlu.eval_program(p, x, tokenizer=tokenizer, encode_token=encode_token, vocab_size=eff_v)
    run = asm.interpret(lst, x, dtype=torch.float32)
    assert run.logits is not None
    if p.out_kind == "real":
        yv = ev.preds.float().reshape(-1)
        mv = run.logits.float().reshape(-1)
        diff = (yv - mv).abs()
        rmse = float(((yv - mv) ** 2).mean().sqrt().item())
        r2 = float(1.0 - ((yv - mv) ** 2).sum().item() / (((yv - yv.mean()) ** 2).sum().item() + 1e-12))
        return {"r2": r2, "rmse": rmse, "max_diff": float(diff.max().item())}
    agree = float((ev.preds == run.logits.argmax(-1)).float().mean().item())
    out = {"agree": agree}
    if ev.logits is not None:
        diff = (ev.logits.float() - run.logits.float()).abs()
        out["max_logit_diff"] = float(diff.max().item())
    return out
