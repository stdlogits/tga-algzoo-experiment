"""Vectorized exact PyTorch symbolic reference evaluator for shrdlu v4."""

from __future__ import annotations

from collections import ChainMap
from collections.abc import MutableMapping
from dataclasses import dataclass
from typing import Any, Callable

import torch

from ..etaoin import asm
from ..models.tasks import _S3_TABLE
from .ast import (
    EvalResult,
    Program,
    StreamVal,
    Type,
    _D4_TABLE,
    _encode_hf_token_cached,
    _encode_with_tok_obj,
    _is_bool_lit,
    _is_int_val,
    _is_neg_inf,
    _is_num,
    _is_sym,
    _load_hf_tokenizer,
)
from .check import _TypeChecker, _classify_scan_dict_decay, _eval_pure_const_int, expand_macros

_MISSING = object()

_TOEPLITZ_CACHE: dict[tuple[int, float, torch.dtype, str], torch.Tensor] = {}
_TOEPLITZ_CACHE_MAX = 256


def _get_toeplitz_kernel(T: int, c: float, dtype: torch.dtype, dev: torch.device) -> torch.Tensor:
    """Cached `[T, T]` lower-triangular Toeplitz matrix `K[t, s] = c**(t - s)` for `t >= s`."""
    key = (T, float(c), dtype, str(dev))
    K = _TOEPLITZ_CACHE.get(key)
    if K is not None:
        return K
    if c == 0.0:
        K = torch.eye(T, dtype=dtype, device=dev)
    else:
        idx = torch.arange(T, device=dev)
        diff = idx[:, None] - idx[None, :]
        K = torch.where(
            diff >= 0,
            torch.pow(torch.tensor(c, dtype=dtype, device=dev), diff.clamp(min=0).to(dtype)),
            torch.zeros((), dtype=dtype, device=dev),
        )
    if len(_TOEPLITZ_CACHE) >= _TOEPLITZ_CACHE_MAX:
        _TOEPLITZ_CACHE.clear()
    _TOEPLITZ_CACHE[key] = K
    return K


def _vectorized_affine_scan(
    dec: torch.Tensor,
    v_f: torch.Tensor,
    s0: torch.Tensor | None,
    *,
    const_dec: float | None = None,
) -> torch.Tensor:
    """Exact vectorized affine recurrence `s_t = dec_t * s_{t-1} + v_t` for `[B, T]` or `[B, T, L]`."""
    B, T = dec.shape
    is_vec = v_f.ndim == 3
    dtype = v_f.dtype
    dev = v_f.device
    if T == 0:
        return torch.empty_like(v_f)
    if T == 1:
        if s0 is None:
            return v_f.clone()
        d0 = dec[:, 0:1].unsqueeze(-1) if is_vec else dec[:, 0:1]
        return d0 * s0.unsqueeze(1) + v_f

    # Determine if decay is constant across all (b, t)
    c_val = const_dec
    if c_val is None and B > 0:
        c0 = float(dec[0, 0].item())
        if bool((dec == c0).all().item()):
            c_val = c0

    # Fast path 1: dec == 1.0 everywhere -> torch.cumsum
    if c_val == 1.0:
        out = torch.cumsum(v_f, dim=1)
        if s0 is not None:
            out = out + s0.unsqueeze(1)
        return out

    # Fast path 2: constant scalar dec == c (|c| <= 1.0, T <= 512) -> lower-triangular Toeplitz GEMM
    if c_val is not None:
        if c_val == 0.0:
            return v_f.clone()
        if abs(c_val) <= 1.0 and T <= 512:
            K = _get_toeplitz_kernel(T, c_val, dtype, dev)
            out = torch.matmul(K, v_f) if is_vec else (v_f @ K.T)
            if s0 is not None:
                pows = torch.pow(
                    torch.tensor(c_val, dtype=dtype, device=dev),
                    torch.arange(1, T + 1, dtype=dtype, device=dev),
                )
                if is_vec:
                    out = out + s0.unsqueeze(1) * pows.view(1, T, 1)
                else:
                    out = out + s0.unsqueeze(1) * pows.unsqueeze(0)
            return out

    # Fast path 3: binary dec in {0, 1} (`since` / resetting counter) -> 3-op segmented cumsum
    is_zero = dec == 0.0
    if bool((is_zero | (dec == 1.0)).all().item()):
        cs = torch.cumsum(v_f, dim=1)
        t_idx = torch.arange(T, device=dev, dtype=torch.long).unsqueeze(0).expand(B, T)
        last_r = torch.where(is_zero, t_idx, torch.full_like(t_idx, -1)).cummax(dim=1).values
        has_prev = last_r >= 1
        safe_idx = (last_r - 1).clamp(min=0)
        if is_vec:
            L = v_f.shape[-1]
            prev_cs = torch.gather(cs, 1, safe_idx.unsqueeze(-1).expand(B, T, L))
            prev_cs = torch.where(has_prev.unsqueeze(-1), prev_cs, torch.zeros_like(prev_cs))
            out = cs - prev_cs
            if s0 is not None:
                out = out + torch.where((last_r < 0).unsqueeze(-1), s0.unsqueeze(1), torch.zeros_like(out))
            return out
        prev_cs = torch.gather(cs, 1, safe_idx)
        prev_cs = torch.where(has_prev, prev_cs, torch.zeros_like(prev_cs))
        out = cs - prev_cs
        if s0 is not None:
            out = out + torch.where(last_r < 0, s0.unsqueeze(1), torch.zeros_like(out))
        return out

    # Fast path 4: general time-varying dec -> ceil(log2 T) Hillis-Steele parallel affine prefix scan
    a = dec.unsqueeze(-1).clone() if is_vec else dec.clone()
    b = v_f.clone()
    if s0 is not None:
        b[:, 0] = b[:, 0] + (dec[:, 0:1] * s0 if is_vec else dec[:, 0] * s0)
    stride = 1
    while stride < T:
        a_prev = a[:, :-stride]
        b_prev = b[:, :-stride]
        a_cur = a[:, stride:]
        b_cur = b[:, stride:]
        new_b = a_cur * b_prev + b_cur
        new_a = a_cur * a_prev
        b = torch.cat([b[:, :stride], new_b], dim=1)
        a = torch.cat([a[:, :stride], new_a], dim=1)
        stride <<= 1
    return b


def _assoc_group_scan(tab: torch.Tensor, elem: torch.Tensor, init_v: torch.Tensor, order: int) -> torch.Tensor:
    """Exact ceil(log2 T) Hillis-Steele parallel associative prefix scan for finite group tables."""
    T = elem.shape[1]
    if T == 0:
        return torch.empty_like(elem)
    g = torch.remainder(elem, order)
    g0 = tab[torch.remainder(init_v, order), g[:, 0]]
    if T == 1:
        return g0.unsqueeze(1)
    g = g.clone()
    g[:, 0] = g0
    stride = 1
    while stride < T:
        g = torch.cat([g[:, :stride], tab[g[:, :-stride], g[:, stride:]]], dim=1)
        stride <<= 1
    return g


def _stream_val_to(sv: StreamVal, dev: torch.device) -> StreamVal:
    return StreamVal(
        data=sv.data.to(dev),
        kind=sv.kind,
        is_none=None if sv.is_none is None else sv.is_none.to(dev),
        domain=sv.domain,
        elem=sv.elem,
        dict_state=(sv.dict_state.to(dev) if isinstance(sv.dict_state, _ScalarDictState) else sv.dict_state),
        dict_val_kind=sv.dict_val_kind,
        dict_val_elem=sv.dict_val_elem,
        dict_val_len=sv.dict_val_len,
        dict_val_domain=sv.dict_val_domain,
        dict_mode=sv.dict_mode,
    )

# --- Vectorized exact PyTorch symbolic evaluator -------------------------------------------------

@dataclass
class _ScalarDictState:
    """Compact tensor state for scalar-key `scan-dict` / `scan-dict~` streams."""

    dec: torch.Tensor               # [B, T] float64 (or eval dtype)
    key: torch.Tensor               # [B, T] int64
    key_none: torch.Tensor | None   # [B, T] bool or None
    val: torch.Tensor               # [B, T] or [B, T, L]
    val_none: torch.Tensor | None   # [B, T] bool or None (only when not val_is_vec)
    mode: str                       # "overwrite" | "add" | "flip"
    val_is_vec: bool
    use_real: bool
    _seg_cache: torch.Tensor | None = None
    _all_01_cache: bool | None = None
    _wmat_cache: torch.Tensor | None = None

    def __getitem__(self, sl: Any) -> _ScalarDictState:
        return _ScalarDictState(
            dec=self.dec[sl],
            key=self.key[sl],
            key_none=None if self.key_none is None else self.key_none[sl],
            val=self.val[sl],
            val_none=None if self.val_none is None else self.val_none[sl],
            mode=self.mode,
            val_is_vec=self.val_is_vec,
            use_real=self.use_real,
        )

    def to(self, dev: torch.device) -> _ScalarDictState:
        return _ScalarDictState(
            dec=self.dec.to(dev),
            key=self.key.to(dev),
            key_none=None if self.key_none is None else self.key_none.to(dev),
            val=self.val.to(dev),
            val_none=None if self.val_none is None else self.val_none.to(dev),
            mode=self.mode,
            val_is_vec=self.val_is_vec,
            use_real=self.use_real,
        )

    def _get_seg_and_flags(self) -> tuple[torch.Tensor, bool]:
        if self._seg_cache is None or self._all_01_cache is None:
            is_zero = self.dec == 0.0
            self._seg_cache = is_zero.to(torch.int64).cumsum(dim=1)
            self._all_01_cache = bool((is_zero | (self.dec == 1.0)).all().item())
        return self._seg_cache, self._all_01_cache

    def _get_wmat(self, b_start: int, b_end: int) -> torch.Tensor:
        B_full, T = self.dec.shape
        if b_start == 0 and b_end == B_full and self._wmat_cache is not None:
            return self._wmat_cache
        dec_c = self.dec[b_start:b_end]
        Bc = int(dec_c.shape[0])
        if T == 0:
            W = torch.zeros((Bc, 0, 0), dtype=dec_c.dtype, device=dec_c.device)
        elif T == 1:
            W = torch.ones((Bc, 1, 1), dtype=dec_c.dtype, device=dec_c.device)
        else:
            # Fast path 1: constant scalar decay across k >= 1 -> cached Toeplitz kernel
            d_tail = dec_c[:, 1:]
            W = None
            if Bc > 0:
                c0 = float(d_tail[0, 0].item())
                if abs(c0) <= 1.0 and T <= 512 and bool((d_tail == c0).all().item()):
                    W = _get_toeplitz_kernel(T, c0, dec_c.dtype, dec_c.device).unsqueeze(0).expand(Bc, T, T)
            if W is None:
                # General vectorized path: cumsum(log |dec|) with zero-reset segments & sign parity
                d_eff = dec_c.clone()
                d_eff[:, 0] = 1.0
                seg = (d_eff == 0.0).to(torch.int64).cumsum(dim=1)
                t_idx = torch.arange(T, device=dec_c.device)
                causal = (t_idx[:, None] >= t_idx[None, :]).unsqueeze(0)
                valid = causal & (seg[:, :, None] == seg[:, None, :])
                abs_d = d_eff.abs()
                log_d = torch.where(abs_d > 0.0, torch.log(abs_d.clamp(min=1e-300)), torch.zeros_like(abs_d))
                log_cs = torch.cumsum(log_d, dim=1)
                diff = torch.where(
                    valid,
                    log_cs[:, :, None] - log_cs[:, None, :],
                    torch.zeros((), dtype=dec_c.dtype, device=dec_c.device),
                )
                W = torch.where(valid, torch.exp(diff), torch.zeros((), dtype=dec_c.dtype, device=dec_c.device))
                if bool((d_eff < 0.0).any().item()):
                    neg_cnt = (d_eff < 0.0).to(torch.int64).cumsum(dim=1)
                    W = torch.where(((neg_cnt[:, :, None] - neg_cnt[:, None, :]) & 1) == 1, -W, W)
        if b_start == 0 and b_end == B_full:
            self._wmat_cache = W
        return W


def _broadcast_pair(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Broadcast two tensors of shape `[B, T]` / `[B, T, T]` / `[B, T, L]` / `[B, T, T, L]`."""
    return torch.broadcast_tensors(a, b)


def _combine_none(
    na: torch.Tensor | None, nb: torch.Tensor | None, shape: tuple[int, ...], dev: torch.device
) -> torch.Tensor | None:
    if na is None and nb is None:
        return None
    if na is None:
        return nb.expand(shape)
    if nb is None:
        return na.expand(shape)
    return na.expand(shape) | nb.expand(shape)


def slice_env(
    env: dict[str, StreamVal],
    sl: slice | int,
    stop: int | None = None,
) -> dict[str, StreamVal]:
    """Slice batch dimension 0 of every `StreamVal` in `env` without mutating the original.

    Accepts either `slice_env(env, sl)` where `sl` is a `slice`, or `slice_env(env, start, stop)`.
    """
    eff_sl = sl if isinstance(sl, slice) else slice(sl, stop)
    out: dict[str, StreamVal] = {}
    for k, sv in env.items():
        if isinstance(sv, StreamVal):
            out[k] = StreamVal(
                data=sv.data[eff_sl],
                kind=sv.kind,
                is_none=None if sv.is_none is None else sv.is_none[eff_sl],
                domain=sv.domain,
                elem=sv.elem,
                dict_state=None if sv.dict_state is None else sv.dict_state[eff_sl],
                dict_val_kind=sv.dict_val_kind,
                dict_val_elem=sv.dict_val_elem,
                dict_val_len=sv.dict_val_len,
                dict_val_domain=sv.dict_val_domain,
                dict_mode=sv.dict_mode,
            )
        else:
            out[k] = sv
    return out


def eval_program(
    prog: Program,
    x: torch.Tensor,
    *,
    tokenizer: Any | None = None,
    encode_token: Callable[[str], list[int] | tuple[int, ...] | int | None] | None = None,
    vocab_size: int | None = None,
    hole_fn: Callable[[list[StreamVal], Type], StreamVal] | None = None,
    dtype: torch.dtype = torch.float64,
    initial_env: MutableMapping[str, StreamVal] | None = None,
    skip_check: bool = False,
    already_expanded: bool = False,
) -> EvalResult:
    """Evaluate a shrdlu v4 `Program` exactly on input batch `x` of shape `[B, T]`."""
    _ = skip_check
    expanded = prog if already_expanded else expand_macros(prog)
    dev = x.device
    B, T = x.shape
    if T > prog.n:
        raise ValueError(f"input length {T} exceeds program n={prog.n}")

    tok_obj = tokenizer
    if tok_obj is None and prog.tokenizer is not None and encode_token is None:
        tok_obj = _load_hf_tokenizer(prog.tokenizer)

    eff_vocab = vocab_size
    if eff_vocab is None:
        if prog.vocab is not None:
            eff_vocab = prog.vocab
        elif tok_obj is not None and hasattr(tok_obj, "vocab_size"):
            eff_vocab = int(tok_obj.vocab_size)
    eff_out = prog.out if prog.out is not None else eff_vocab

    label_map = prog.label_map
    s3_tab = _S3_TABLE.to(dev)
    d4_tab = _D4_TABLE.to(dev)
    saw_hole = False

    def resolve_str_lit(lit: str) -> int:
        s = asm.unquote_str(lit)
        if encode_token is not None:
            enc = encode_token(s)
            if isinstance(enc, int):
                return enc
            if isinstance(enc, (list, tuple)) and len(enc) == 1:
                return int(enc[0])
            raise ValueError(f"token literal {lit} did not encode to a single token id: {enc!r}")
        if tok_obj is not None:
            ids = _encode_with_tok_obj(tok_obj, s)
            if len(ids) == 1:
                return ids[0]
            raise ValueError(f"token literal {lit} encoded to {ids}, expected 1 token")
        if prog.tokenizer is not None:
            ids = _encode_hf_token_cached(prog.tokenizer, s)
            if len(ids) == 1:
                return ids[0]
        raise ValueError(f"cannot resolve string token literal {lit} without tokenizer/encode_token")

    def make_const_scalar(val: float | int | bool, kind: str, domain: int | None = None, is_none_flag: bool = False) -> StreamVal:
        if kind == "bool":
            t = torch.full((B, T), bool(val), dtype=torch.bool, device=dev)
            return StreamVal(t, "bool")
        if kind == "int":
            t = torch.full((B, T), int(val), dtype=torch.long, device=dev)
            nm = torch.ones((B, T), dtype=torch.bool, device=dev) if is_none_flag else None
            return StreamVal(t, "int", is_none=nm, domain=domain)
        t = torch.full((B, T), float(val), dtype=dtype, device=dev)
        return StreamVal(t, "real")

    def default_for(kind: str, elem: str | None = None, length: int | None = None, domain: int | None = None) -> StreamVal:
        if kind == "int":
            return make_const_scalar(0, "int", domain=domain, is_none_flag=True)
        if kind == "bool":
            return make_const_scalar(False, "bool")
        if kind == "vec":
            L = length or 0
            if elem == "bool":
                return StreamVal(torch.zeros((B, T, L), dtype=torch.bool, device=dev), "vec", elem="bool")
            if elem == "int":
                return StreamVal(
                    torch.zeros((B, T, L), dtype=torch.long, device=dev),
                    "vec",
                    is_none=torch.ones((B, T, L), dtype=torch.bool, device=dev),
                    elem="int",
                )
            return StreamVal(torch.zeros((B, T, L), dtype=dtype, device=dev), "vec", elem="real")
        return make_const_scalar(0.0, "real")

    base_env: dict[str, StreamVal] = {
        "n": make_const_scalar(T, "int", domain=T + 1),
    }
    if eff_out is not None:
        base_env["out"] = make_const_scalar(eff_out, "int", domain=eff_out + 1)
    if prog.vocab is not None or prog.tokenizer is not None:
        base_env["in"] = StreamVal(x.to(torch.long), "int", domain=eff_vocab)
    else:
        base_env["x"] = StreamVal(x.to(dtype), "real")
    if prog.ape:
        pos_t = torch.arange(T, device=dev, dtype=torch.long).unsqueeze(0).expand(B, T).clone()
        base_env["pos"] = StreamVal(pos_t, "int", domain=prog.n)

    static_ints: dict[str, int] = {"n": T}
    if eff_out is not None:
        static_ints["out"] = eff_out
    dec_classes: dict[str, str] = {"n": "real", "out": "real", "in": "real", "x": "real", "pos": "real"}
    const_sints: dict[str, int] = {}

    def _try_eval_static_int(
        expr: Any, env: MutableMapping[str, StreamVal], sints: dict[str, int], *, allow_eval: bool = True
    ) -> int | None:
        if _is_int_val(expr):
            return int(expr)
        if isinstance(expr, str):
            return sints.get(expr)
        if isinstance(expr, list) and expr:
            h = expr[0]
            if h == "+" and len(expr) == 3:
                a = _try_eval_static_int(expr[1], env, sints, allow_eval=allow_eval)
                if a is None:
                    return None
                b = _try_eval_static_int(expr[2], env, sints, allow_eval=allow_eval)
                return None if b is None else a + b
            if h == "-" and len(expr) == 3:
                a = _try_eval_static_int(expr[1], env, sints, allow_eval=allow_eval)
                if a is None:
                    return None
                b = _try_eval_static_int(expr[2], env, sints, allow_eval=allow_eval)
                return None if b is None else a - b
            if h == "-" and len(expr) == 2:
                a = _try_eval_static_int(expr[1], env, sints, allow_eval=allow_eval)
                return None if a is None else -a
            if h == "div" and len(expr) == 3:
                a = _try_eval_static_int(expr[1], env, sints, allow_eval=allow_eval)
                if a is None:
                    return None
                b = _try_eval_static_int(expr[2], env, sints, allow_eval=allow_eval)
                return None if (b is None or b == 0) else a // b
            if h == "len" and len(expr) == 2:
                inner = expr[1]
                if isinstance(inner, list) and inner:
                    if inner[0] == "vec":
                        return len(inner) - 1
                    if inner[0] == "vec-of" and len(inner) == 3 and isinstance(inner[1], list) and len(inner[1]) == 2:
                        return _try_eval_static_int(inner[1][1], env, sints, allow_eval=allow_eval)
                if isinstance(inner, str):
                    sv_c = env.get(inner)
                    if sv_c is not None and sv_c.kind == "vec":
                        return int(sv_c.data.shape[-1])
                if not allow_eval:
                    return None
                sv = eval_expr(inner, env, sints, None)
                return int(sv.data.shape[-1])
            if h == "domain" and len(expr) == 2:
                inner = expr[1]
                if isinstance(inner, str):
                    sv_c = env.get(inner)
                    if sv_c is not None:
                        return None if sv_c.domain is None else int(sv_c.domain)
                if not allow_eval:
                    return None
                sv = eval_expr(inner, env, sints, None)
                return None if sv.domain is None else int(sv.domain)
        return None

    def _eval_static_int(expr: Any, env: MutableMapping[str, StreamVal], sints: dict[str, int]) -> int:
        res = _try_eval_static_int(expr, env, sints, allow_eval=True)
        if res is None:
            raise ValueError(f"expected compile-time integer, got {expr!r}")
        return res

    def _try_eval_const_lit_vec(expr: Any) -> tuple[torch.Tensor, str, torch.Tensor | None] | None:
        """If `expr` is `(vec lit_0 ... lit_{K-1})` of scalar literals, return `(vals_1d, elem_kind, none_1d)`."""
        if not (isinstance(expr, list) and expr and expr[0] == "vec"):
            return None
        elems = expr[1:]
        K = len(elems)
        if K == 0:
            return torch.zeros((0,), dtype=dtype, device=dev), "real", None
        vals: list[Any] = []
        nones: list[bool] | None = None
        has_real = False
        has_int = False
        for i, e in enumerate(elems):
            if isinstance(e, list):
                return None
            if e is True or e == "#t":
                vals.append(True)
            elif e is False or e == "#f":
                vals.append(False)
            elif _is_neg_inf(e):
                has_real = True
                vals.append(float("-inf"))
            elif isinstance(e, int) and not isinstance(e, bool):
                has_int = True
                vals.append(e)
            elif isinstance(e, float):
                has_real = True
                vals.append(e)
            elif asm.is_str_lit(e):
                has_int = True
                vals.append(resolve_str_lit(e))
            elif _is_sym(e):
                if e == "'none":
                    has_int = True
                    vals.append(0)
                    if nones is None:
                        nones = [False] * K
                    nones[i] = True
                elif e in label_map:
                    has_int = True
                    vals.append(label_map[e])
                else:
                    return None
            else:
                return None
        if has_real:
            t1d = torch.tensor([float(v) for v in vals], dtype=dtype, device=dev)
            return t1d, "real", None
        if has_int:
            t1d = torch.tensor([int(v) for v in vals], dtype=torch.long, device=dev)
            n1d = torch.tensor(nones, dtype=torch.bool, device=dev) if nones is not None else None
            return t1d, "int", n1d
        t1d = torch.tensor([bool(v) for v in vals], dtype=torch.bool, device=dev)
        return t1d, "bool", None

    def _has_at(expr: Any, jvar: str) -> bool:
        if not isinstance(expr, list) or not expr:
            return False
        if expr[0] == "at" and len(expr) == 3 and expr[1] == jvar:
            return True
        if expr[0] in ("attend", "attend~") and len(expr) >= 2 and expr[1] == [jvar]:
            return False
        return any(_has_at(e, jvar) for e in expr[1:])

    def _expand_to_grid(sv: StreamVal, side: str) -> StreamVal:
        """Lift `[B, T, ...]` to `[B, T, T, ...]` on query (`side='q'`) or key (`side='k'`)."""
        d = sv.data
        nm = sv.is_none
        if sv.kind == "vec":
            if d.ndim == 3:  # [B, T, L]
                d = d.unsqueeze(2).expand(B, T, T, -1) if side == "q" else d.unsqueeze(1).expand(B, T, T, -1)
                if nm is not None:
                    nm = nm.unsqueeze(2).expand(B, T, T, -1) if side == "q" else nm.unsqueeze(1).expand(B, T, T, -1)
        else:
            if d.ndim == 2:  # [B, T]
                d = d.unsqueeze(2).expand(B, T, T) if side == "q" else d.unsqueeze(1).expand(B, T, T)
                if nm is not None:
                    nm = nm.unsqueeze(2).expand(B, T, T) if side == "q" else nm.unsqueeze(1).expand(B, T, T)
        return StreamVal(
            d,
            sv.kind,
            is_none=nm,
            domain=sv.domain,
            elem=sv.elem,
            dict_state=sv.dict_state,
            dict_val_kind=sv.dict_val_kind,
            dict_val_elem=sv.dict_val_elem,
            dict_val_len=sv.dict_val_len,
            dict_val_domain=sv.dict_val_domain,
            dict_mode=sv.dict_mode,
        )

    def _align_grid(a: StreamVal, b: StreamVal, in_grid: bool) -> tuple[StreamVal, StreamVal]:
        if not in_grid:
            return a, b
        a_is_grid = (a.data.ndim == 4) if a.kind == "vec" else (a.data.ndim == 3)
        b_is_grid = (b.data.ndim == 4) if b.kind == "vec" else (b.data.ndim == 3)
        if a_is_grid and not b_is_grid:
            b = _expand_to_grid(b, "q")
        elif b_is_grid and not a_is_grid:
            a = _expand_to_grid(a, "q")
        return a, b

    def _vec_scalar_align(a: StreamVal, b: StreamVal) -> tuple[torch.Tensor, torch.Tensor, str, str | None, torch.Tensor | None]:
        """Align operands for arithmetic `+`, `-`, `*`, `/`, `max` (supports scalar/vec + grid)."""
        if a.kind == "vec" and b.kind == "vec":
            ad = a.as_float() if "real" in (a.elem, b.elem) else a.data.to(torch.long)
            bd = b.as_float() if "real" in (a.elem, b.elem) else b.data.to(torch.long)
            el = "real" if "real" in (a.elem, b.elem) else "int"
            nm = _combine_none(a.is_none, b.is_none, ad.shape, dev)
            return ad, bd, "vec", el, nm
        if a.kind == "vec" and b.kind != "vec":
            use_real = a.elem == "real" or b.kind == "real"
            ad = a.as_float() if use_real else a.data.to(torch.long)
            bd = (b.as_float() if use_real else b.data.to(torch.long)).unsqueeze(-1)
            bn = b.is_none.unsqueeze(-1) if b.is_none is not None else None
            nm = _combine_none(a.is_none, bn, ad.shape, dev)
            return ad, bd, "vec", ("real" if use_real else "int"), nm
        if b.kind == "vec" and a.kind != "vec":
            use_real = b.elem == "real" or a.kind == "real"
            bd = b.as_float() if use_real else b.data.to(torch.long)
            ad = (a.as_float() if use_real else a.data.to(torch.long)).unsqueeze(-1)
            an = a.is_none.unsqueeze(-1) if a.is_none is not None else None
            nm = _combine_none(an, b.is_none, bd.shape, dev)
            return ad, bd, "vec", ("real" if use_real else "int"), nm
        use_real = a.kind == "real" or b.kind == "real"
        ad = a.as_float() if use_real else a.data.to(torch.long)
        bd = b.as_float() if use_real else b.data.to(torch.long)
        nm = _combine_none(a.is_none, b.is_none, ad.shape, dev)
        return ad, bd, ("real" if use_real else "int"), None, nm

    def _eval_vec_of_fast(
        ivar: str, C: int, body: Any, env: MutableMapping[str, StreamVal], sints: dict[str, int], jvar: str | None
    ) -> StreamVal | None:
        """O(B*T) vectorized fast-paths for large-C `vec-of` (one-hot, sparse vote, and cumsum patterns)."""
        # Pattern 0: `(cumsum v)` = `(vec-of (i (len v)) (+ (vec-of (k (+ i 1)) (ref v k))))`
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
                and not _mentions(kbody[1], ivar)
                and not _mentions(kbody[1], kvar)
            ):
                v_sv = eval_expr(kbody[1], env, sints, jvar)
                if v_sv.kind == "vec" and v_sv.data.shape[-1] == C:
                    if v_sv.elem == "real":
                        return StreamVal(torch.cumsum(v_sv.as_float(), dim=-1), "vec", elem="real")
                    nm = v_sv.is_none.to(torch.long).cumsum(dim=-1) > 0 if v_sv.is_none is not None else None
                    return StreamVal(torch.cumsum(v_sv.data.to(torch.long), dim=-1), "vec", is_none=nm, elem="int")

        force_real = False
        inner = body
        if isinstance(inner, list) and len(inner) == 2 and inner[0] == "real":
            force_real = True
            inner = inner[1]
        # Pattern 1: (if (= ivar expr) hi lo) or (if (= expr ivar) hi lo)
        if isinstance(inner, list) and inner[:1] == ["if"] and len(inner) == 4:
            cond, hi_e, lo_e = inner[1], inner[2], inner[3]
            if _is_num(hi_e) and _is_num(lo_e) and isinstance(cond, list) and cond[:1] == ["="] and len(cond) == 3:
                other = None
                if cond[1] == ivar and not _mentions(cond[2], ivar):
                    other = cond[2]
                elif cond[2] == ivar and not _mentions(cond[1], ivar):
                    other = cond[1]
                if other is not None:
                    tok = eval_expr(other, env, sints, jvar)
                    use_real = force_real or isinstance(hi_e, float) or isinstance(lo_e, float)
                    out_dt = dtype if use_real else torch.long
                    out_el = "real" if use_real else "int"
                    shape = (*tok.data.shape, C)
                    res = torch.full(shape, float(lo_e) if use_real else int(lo_e), dtype=out_dt, device=dev)
                    if tok.kind == "real":
                        tok_f = tok.as_float()
                        tok_round = torch.round(tok_f)
                        is_int = torch.isfinite(tok_f) & torch.isclose(
                            tok_f, tok_round, atol=1e-7, rtol=1e-6
                        )
                        tok_i = torch.where(is_int, tok_round, torch.zeros_like(tok_round)).to(torch.long)
                        valid = is_int & (tok_i >= 0) & (tok_i < C)
                    else:
                        tok_i = tok.data.to(torch.long)
                        valid = (tok_i >= 0) & (tok_i < C)
                    if tok.is_none is not None:
                        valid = valid & (~tok.is_none)
                    idx = tok_i.clamp(0, max(C - 1, 0)).unsqueeze(-1)
                    src = torch.where(
                        valid.unsqueeze(-1),
                        torch.full_like(idx, float(hi_e) if use_real else int(hi_e), dtype=out_dt),
                        torch.full_like(idx, float(lo_e) if use_real else int(lo_e), dtype=out_dt),
                    )
                    res.scatter_(-1, idx, src)
                    return StreamVal(res, "vec", elem=out_el)

            # Pattern 2: sparse `(vote ...)` expanded `(in? ivar targets)`
            if _is_num(hi_e) and _is_num(lo_e):
                targets_expr = _match_expanded_in_set(cond, ivar)
                if targets_expr is not None:
                    use_real = force_real or isinstance(hi_e, float) or isinstance(lo_e, float)
                    out_dt = dtype if use_real else torch.long
                    out_el = "real" if use_real else "int"
                    lit_v = _try_eval_const_lit_vec(targets_expr)
                    if lit_v is not None:
                        tids_raw, v_elem, tnone_1d = lit_v
                        if v_elem == "real" or tids_raw.is_floating_point():
                            tids_f = tids_raw.to(torch.float64)
                            tids_round = torch.round(tids_f)
                            is_int = torch.isfinite(tids_f) & torch.isclose(
                                tids_f, tids_round, atol=1e-7, rtol=1e-6
                            )
                            tids_1d = torch.where(is_int, tids_round, torch.zeros_like(tids_round)).to(torch.long)
                            valid_1d = is_int & (tids_1d >= 0) & (tids_1d < C)
                        else:
                            tids_1d = tids_raw.to(torch.long)
                            valid_1d = (tids_1d >= 0) & (tids_1d < C)
                        if tnone_1d is not None:
                            valid_1d = valid_1d & (~tnone_1d)
                        row = torch.full((C,), float(lo_e) if use_real else int(lo_e), dtype=out_dt, device=dev)
                        if bool(valid_1d.any().item()):
                            row[tids_1d[valid_1d]] = float(hi_e) if use_real else int(hi_e)
                        return StreamVal(row.view(1, 1, C).expand(B, T, C), "vec", elem=out_el)
                    tvec = eval_expr(targets_expr, env, sints, jvar)
                    base_shape = tvec.data.shape[:-1]
                    if tvec.elem == "real":
                        tids_f = tvec.as_float()
                        tids_round = torch.round(tids_f)
                        is_int = torch.isfinite(tids_f) & torch.isclose(
                            tids_f, tids_round, atol=1e-7, rtol=1e-6
                        )
                        tids = torch.where(is_int, tids_round, torch.zeros_like(tids_round)).to(torch.long)
                        valid = is_int & (tids >= 0) & (tids < C)
                    else:
                        tids = tvec.data.to(torch.long)
                        valid = (tids >= 0) & (tids < C)
                    if tvec.is_none is not None:
                        valid = valid & (~tvec.is_none)
                    clamped = tids.clamp(0, max(C - 1, 0))
                    hits = torch.zeros((*base_shape, C), dtype=torch.long, device=dev)
                    hits.scatter_add_(-1, clamped, valid.to(torch.long))
                    hi_s = float(hi_e) if use_real else int(hi_e)
                    lo_s = float(lo_e) if use_real else int(lo_e)
                    res = torch.where(
                        hits > 0,
                        torch.full((*base_shape, C), hi_s, dtype=out_dt, device=dev),
                        torch.full((*base_shape, C), lo_s, dtype=out_dt, device=dev),
                    )
                    return StreamVal(res, "vec", elem=out_el)
        return None

    def _mentions(expr: Any, var: str) -> bool:
        if expr == var:
            return True
        if isinstance(expr, list):
            return any(_mentions(e, var) for e in expr)
        return False

    def _match_eq_ref_vec_of(arr: Any) -> tuple[Any, Any] | None:
        """Match `(vec-of (j (len vals)) (= x (ref vals j)))` (or reversed `=`), returning `(x, vals)`."""
        if not (isinstance(arr, list) and len(arr) == 3 and arr[0] == "vec-of"):
            return None
        iv2, b2 = arr[1]
        body2 = arr[2]
        if not (
            isinstance(b2, list)
            and len(b2) == 2
            and b2[0] == "len"
            and isinstance(body2, list)
            and len(body2) == 3
            and body2[0] == "="
        ):
            return None
        vals_e = b2[1]
        ref_pat = ["ref", vals_e, iv2]
        if body2[2] == ref_pat and not _mentions(body2[1], iv2):
            return body2[1], vals_e
        if body2[1] == ref_pat and not _mentions(body2[2], iv2):
            return body2[2], vals_e
        return None

    def _match_expanded_in_set_any(expr: Any) -> tuple[Any, Any] | None:
        """Recognize `(in? x vals)` in unexpanded, 2-`vec-of`, 1-`vec-of`, or `let`-bound form; return `(x, vals)`."""
        if not isinstance(expr, list) or not expr:
            return None
        h = expr[0]
        if h == "in?" and len(expr) == 3:
            return expr[1], expr[2]
        # `let`-bound intermediate: `(let ((_m (vec-of (_i1 (len vs)) (= x (ref vs _i1))))) (not (and (vec-of (_i2 (len _m)) (not (ref _m _i2))))))`
        if h == "let" and len(expr) == 3 and isinstance(expr[1], list) and len(expr[1]) == 1:
            mv, arr = expr[1][0]
            body = expr[2]
            if (
                isinstance(body, list)
                and len(body) == 2
                and body[0] == "not"
                and isinstance(body[1], list)
                and len(body[1]) == 2
                and body[1][0] == "and"
                and isinstance(body[1][1], list)
                and len(body[1][1]) == 3
                and body[1][1][0] == "vec-of"
            ):
                vo = body[1][1]
                iv2, b2 = vo[1]
                if b2 == ["len", mv] and vo[2] == ["not", ["ref", mv, iv2]]:
                    return _match_eq_ref_vec_of(arr)
            return None
        if h == "not" and len(expr) == 2:
            inner = expr[1]
            if not (isinstance(inner, list) and len(inner) == 2 and inner[0] == "and"):
                return None
            vo = inner[1]
            if not (isinstance(vo, list) and len(vo) == 3 and vo[0] == "vec-of"):
                return None
            iv1, bound = vo[1]
            vbody = vo[2]
            if not (isinstance(bound, list) and len(bound) == 2 and bound[0] == "len"):
                return None
            if not (isinstance(vbody, list) and len(vbody) == 2 and vbody[0] == "not"):
                return None
            # Single-`vec-of` De Morgan form: `(not (and (vec-of (i (len vals)) (not (= x (ref vals i))))))`
            inner_eq = vbody[1]
            if isinstance(inner_eq, list) and len(inner_eq) == 3 and inner_eq[0] == "=":
                vals_e = bound[1]
                ref_pat = ["ref", vals_e, iv1]
                if inner_eq[2] == ref_pat and not _mentions(inner_eq[1], iv1):
                    return inner_eq[1], vals_e
                if inner_eq[1] == ref_pat and not _mentions(inner_eq[2], iv1):
                    return inner_eq[2], vals_e
            # Two-`vec-of` form: `(not (and (vec-of (i1 (len arr)) (not (ref arr i1)))))`
            arr = bound[1]
            if inner_eq == ["ref", arr, iv1]:
                return _match_eq_ref_vec_of(arr)
        return None

    def _match_expanded_in_set(cond: Any, ivar: str) -> Any | None:
        """Recognize expanded `(in? ivar targets)` so 50k-vocab `vote` runs in O(B*T*K)."""
        m = _match_expanded_in_set_any(cond)
        if m is not None and m[0] == ivar and not _mentions(m[1], ivar):
            return m[1]
        return None

    def _eval_in_set(
        x_expr: Any, vals_expr: Any, env: MutableMapping[str, StreamVal], sints: dict[str, int], jvar: str | None
    ) -> StreamVal:
        """Direct O(B*T*K) vectorized membership test for `(in? x vals)`."""
        x_sv = eval_expr(x_expr, env, sints, jvar)
        lit = _try_eval_const_lit_vec(vals_expr)
        if lit is not None:
            vals_1d, v_elem, none_1d = lit
            K = int(vals_1d.shape[0])
            if K == 0:
                return StreamVal(torch.zeros(x_sv.data.shape, dtype=torch.bool, device=dev), "bool")
            if x_sv.kind == "real" or v_elem == "real":
                xd = x_sv.as_float().unsqueeze(-1)
                vd = vals_1d.to(torch.float64)
                eq = torch.isclose(xd, vd, atol=1e-7, rtol=1e-6)
                if x_sv.is_none is not None or none_1d is not None:
                    na = x_sv.is_none.unsqueeze(-1).expand_as(eq) if x_sv.is_none is not None else torch.zeros_like(eq)
                    nb = none_1d.expand_as(eq) if none_1d is not None else torch.zeros_like(eq)
                    eq = torch.where(na | nb, na & nb, eq)
                return StreamVal(eq.any(dim=-1), "bool")
            xd = x_sv.data.to(torch.long)
            vd = vals_1d.to(torch.long)
            if none_1d is None:
                if K <= 16:
                    hit = (xd.unsqueeze(-1) == vd).any(dim=-1)
                else:
                    hit = torch.isin(xd, vd)
                if x_sv.is_none is not None:
                    hit = hit & (~x_sv.is_none)
                return StreamVal(hit, "bool")
            non_none_vd = vd[~none_1d]
            if non_none_vd.numel() > 0:
                hit = (xd.unsqueeze(-1) == non_none_vd).any(dim=-1) if non_none_vd.numel() <= 16 else torch.isin(xd, non_none_vd)
            else:
                hit = torch.zeros_like(xd, dtype=torch.bool)
            if x_sv.is_none is not None:
                hit = torch.where(x_sv.is_none, torch.ones_like(hit), hit)
            return StreamVal(hit, "bool")

        v_sv = eval_expr(vals_expr, env, sints, jvar)
        if jvar is not None:
            x_is_g = x_sv.data.ndim == 3
            v_is_g = v_sv.data.ndim == 4
            if x_is_g and not v_is_g:
                v_sv = _expand_to_grid(v_sv, "q")
            elif v_is_g and not x_is_g:
                x_sv = _expand_to_grid(x_sv, "q")
        K = int(v_sv.data.shape[-1])
        if K == 0:
            return StreamVal(torch.zeros(x_sv.data.shape, dtype=torch.bool, device=dev), "bool")
        if x_sv.kind == "real" or v_sv.elem == "real":
            eq = torch.isclose(x_sv.as_float().unsqueeze(-1), v_sv.as_float(), atol=1e-7, rtol=1e-6)
        else:
            eq = x_sv.data.to(torch.long).unsqueeze(-1) == v_sv.data.to(torch.long)
        if x_sv.is_none is not None or v_sv.is_none is not None:
            na = x_sv.is_none.unsqueeze(-1).expand_as(eq) if x_sv.is_none is not None else torch.zeros_like(eq)
            nb = v_sv.is_none.expand_as(eq) if v_sv.is_none is not None else torch.zeros_like(eq)
            eq = torch.where(na | nb, na & nb, eq)
        return StreamVal(eq.any(dim=-1), "bool")

    dev_cache: dict[str, StreamVal] = {}

    def eval_expr(expr: Any, env: MutableMapping[str, StreamVal], sints: dict[str, int], jvar: str | None) -> StreamVal:
        # Literals & variables
        if expr is True or expr == "#t":
            return make_const_scalar(True, "bool")
        if expr is False or expr == "#f":
            return make_const_scalar(False, "bool")
        if _is_neg_inf(expr):
            return make_const_scalar(float("-inf"), "real")
        if isinstance(expr, int) and not isinstance(expr, bool):
            return make_const_scalar(expr, "int")
        if isinstance(expr, float):
            return make_const_scalar(expr, "real")
        if asm.is_str_lit(expr):
            return make_const_scalar(resolve_str_lit(expr), "int", domain=eff_vocab)
        if _is_sym(expr):
            if expr == "'none":
                return make_const_scalar(0, "int", is_none_flag=True)
            if expr in label_map:
                return make_const_scalar(label_map[expr], "int", domain=eff_out)
            raise ValueError(f"unexpected symbol literal {expr!r}")
        if isinstance(expr, str):
            sv = env.get(expr)
            if sv is not None:
                if isinstance(sv, StreamVal) and (
                    sv.data.device != dev or (sv.is_none is not None and sv.is_none.device != dev)
                ):
                    cached = dev_cache.get(expr)
                    if cached is None:
                        cached = _stream_val_to(sv, dev)
                        dev_cache[expr] = cached
                    return cached
                return sv
            raise ValueError(f"unbound variable {expr!r}")

        if not isinstance(expr, list) or not expr:
            raise ValueError(f"malformed expression {expr!r}")
        h = expr[0]

        # Direct unexpanded `(in? x vals)` support
        if h == "in?" and len(expr) == 3:
            return _eval_in_set(expr[1], expr[2], env, sints, jvar)

        # Bindings (zero-copy in-place mutation + restore on top map)
        if h in ("let", "let*"):
            if h == "let":
                in_m = _match_expanded_in_set_any(expr)
                if in_m is not None:
                    return _eval_in_set(in_m[0], in_m[1], env, sints, jvar)
            top_map: dict[str, StreamVal] = env.maps[0] if isinstance(env, ChainMap) else env  # type: ignore[assignment]
            saved_e: dict[str, Any] = {}
            saved_s: dict[str, Any] = {}
            saved_d: dict[str, Any] = {}
            saved_c: dict[str, Any] = {}
            try:
                if h == "let":
                    vals = [eval_expr(b[1], env, sints, jvar) for b in expr[1]]
                    sis = [_try_eval_static_int(b[1], env, sints, allow_eval=False) for b in expr[1]]
                    cis = [
                        _eval_pure_const_int(b[1], const_sints) if v.kind == "int" else None
                        for b, v in zip(expr[1], vals)
                    ]
                    dcs = [
                        _classify_scan_dict_decay(
                            b[1],
                            v.kind,
                            lambda e: _eval_pure_const_int(e, const_sints),
                            var_classes=dec_classes,
                        )
                        for b, v in zip(expr[1], vals)
                    ]
                    for b, v, si, ci, dc in zip(expr[1], vals, sis, cis, dcs):
                        nm = b[0]
                        if nm not in saved_e:
                            saved_e[nm] = top_map.get(nm, _MISSING)
                            saved_s[nm] = sints.get(nm, _MISSING)
                            saved_d[nm] = dec_classes.get(nm, _MISSING)
                            saved_c[nm] = const_sints.get(nm, _MISSING)
                        top_map[nm] = v
                        dec_classes[nm] = dc
                        if ci is not None:
                            const_sints[nm] = ci
                        else:
                            const_sints.pop(nm, None)
                        if si is not None:
                            sints[nm] = si
                        elif isinstance(b[1], list) and b[1][:1] in (["len"], ["domain"]) and v.kind == "int":
                            sints[nm] = int(v.data[0, 0].item())
                        elif nm in sints:
                            del sints[nm]
                else:
                    for b in expr[1]:
                        nm = b[0]
                        v = eval_expr(b[1], env, sints, jvar)
                        si = _try_eval_static_int(b[1], env, sints, allow_eval=False)
                        ci = _eval_pure_const_int(b[1], const_sints) if v.kind == "int" else None
                        dc = _classify_scan_dict_decay(
                            b[1],
                            v.kind,
                            lambda e: _eval_pure_const_int(e, const_sints),
                            var_classes=dec_classes,
                        )
                        if nm not in saved_e:
                            saved_e[nm] = top_map.get(nm, _MISSING)
                            saved_s[nm] = sints.get(nm, _MISSING)
                            saved_d[nm] = dec_classes.get(nm, _MISSING)
                            saved_c[nm] = const_sints.get(nm, _MISSING)
                        top_map[nm] = v
                        dec_classes[nm] = dc
                        if ci is not None:
                            const_sints[nm] = ci
                        else:
                            const_sints.pop(nm, None)
                        if si is not None:
                            sints[nm] = si
                        elif isinstance(b[1], list) and b[1][:1] in (["len"], ["domain"]) and v.kind == "int":
                            sints[nm] = int(v.data[0, 0].item())
                        elif nm in sints:
                            del sints[nm]
                res = None
                for b in expr[2:]:
                    res = eval_expr(b, env, sints, jvar)
                assert res is not None
                return res
            finally:
                for nm, old in saved_e.items():
                    if old is _MISSING:
                        top_map.pop(nm, None)
                    else:
                        top_map[nm] = old
                for nm, old in saved_s.items():
                    if old is _MISSING:
                        sints.pop(nm, None)
                    else:
                        sints[nm] = old
                for nm, old in saved_d.items():
                    if old is _MISSING:
                        dec_classes.pop(nm, None)
                    else:
                        dec_classes[nm] = old
                for nm, old in saved_c.items():
                    if old is _MISSING:
                        const_sints.pop(nm, None)
                    else:
                        const_sints[nm] = old

        # Honest hole
        if h == "?":
            nonlocal saw_hole
            saw_hole = True
            args = [eval_expr(a, env, sints, jvar) for a in expr[1][1:]]
            tp = expr[2][1]
            if hole_fn is not None:
                tc = _TypeChecker(expanded, vocab_size=eff_vocab)
                t_obj = tc._parse_type_expr(tp, sints)
                return hole_fn(args, t_obj)
            if tp == "real":
                return default_for("real")
            if tp == "bool":
                return default_for("bool")
            if isinstance(tp, list) and tp[0] == "vec":
                ln = _eval_static_int(tp[1], env, sints)
                return default_for("vec", elem="real", length=ln)
            if isinstance(tp, list) and tp[0] == "int":
                dom = _eval_static_int(tp[1], env, sints)
                return default_for("int", domain=dom)
            return default_for("real")

        # Intrinsics & numeric casts
        if h == "len":
            inner = expr[1]
            if isinstance(inner, list) and inner and inner[0] == "vec":
                return make_const_scalar(len(inner) - 1, "int")
            sv = eval_expr(inner, env, sints, jvar)
            return make_const_scalar(int(sv.data.shape[-1]), "int")

        if h == "domain":
            sv = eval_expr(expr[1], env, sints, jvar)
            if sv.domain is None:
                raise ValueError(f"(domain ...) called on stream without static domain: {expr[1]!r}")
            return make_const_scalar(int(sv.domain), "int")

        if h == "real":
            sv = eval_expr(expr[1], env, sints, jvar)
            if sv.kind == "vec":
                return StreamVal(sv.data.to(dtype), "vec", is_none=sv.is_none, elem="real")
            return StreamVal(sv.data.to(dtype), "real", is_none=sv.is_none)

        if h == "int":
            sv = eval_expr(expr[1], env, sints, jvar)
            if sv.kind == "int":
                return sv
            if sv.kind == "bool":
                return StreamVal(sv.data.to(torch.long), "int", domain=2)
            return StreamVal(torch.round(sv.data).to(torch.long), "int", is_none=sv.is_none, domain=sv.domain)

        # Scope form `(at j expr)`
        if h == "at":
            target_j = expr[1]
            inner = eval_expr(expr[2], env, sints, None if target_j == jvar else jvar)
            return _expand_to_grid(inner, "k")

        # Local history `(prev expr [k] [pad])`
        if h == "prev":
            src = eval_expr(expr[1], env, sints, jvar)
            k = _eval_static_int(expr[2], env, sints) if len(expr) >= 3 else 1
            if k == 0:
                return src
            pad_sv = (
                eval_expr(expr[3], env, sints, jvar)
                if len(expr) == 4
                else default_for(src.kind, elem=src.elem, length=(src.data.shape[-1] if src.kind == "vec" else None), domain=src.domain)
            )
            if src.kind == "vec":
                L = src.data.shape[-1]
                out_d = pad_sv.data.to(src.data.dtype).clone()
                if k < T:
                    out_d[:, k:, :] = src.data[:, : T - k, :]
                out_n = None
                if src.is_none is not None or pad_sv.is_none is not None:
                    out_n = (
                        pad_sv.is_none.clone()
                        if pad_sv.is_none is not None
                        else torch.zeros((B, T, L), dtype=torch.bool, device=dev)
                    )
                    if k < T:
                        out_n[:, k:, :] = (
                            src.is_none[:, : T - k, :]
                            if src.is_none is not None
                            else False
                        )
                return StreamVal(out_d, "vec", is_none=out_n, elem=src.elem)
            out_d = pad_sv.data.to(src.data.dtype).clone()
            if k < T:
                out_d[:, k:] = src.data[:, : T - k]
            out_n = None
            if src.is_none is not None or pad_sv.is_none is not None:
                out_n = (
                    pad_sv.is_none.clone()
                    if pad_sv.is_none is not None
                    else torch.zeros((B, T), dtype=torch.bool, device=dev)
                )
                if k < T:
                    out_n[:, k:] = src.is_none[:, : T - k] if src.is_none is not None else False
            return StreamVal(out_d, src.kind, is_none=out_n, domain=src.domain)

        # Causal scans (vectorized: cumsum / Toeplitz GEMM / segmented cumsum / Hillis-Steele)
        if h in ("scan", "scan~"):
            const_dec = float(expr[1]) if _is_num(expr[1]) else None
            dec = eval_expr(expr[1], env, sints, jvar).as_float().to(dtype)
            val = eval_expr(expr[2], env, sints, jvar)
            init_sv = eval_expr(expr[3], env, sints, jvar) if len(expr) == 4 else None
            is_vec = val.kind == "vec"
            v_f = val.as_float().to(dtype)
            if is_vec:
                L = v_f.shape[-1]
                s0 = (
                    init_sv.as_float().to(dtype)[:, 0, :]
                    if (init_sv is not None and init_sv.kind == "vec")
                    else (
                        init_sv.as_float().to(dtype)[:, 0:1].expand(B, L)
                        if init_sv is not None
                        else None
                    )
                )
                out = _vectorized_affine_scan(dec, v_f, s0, const_dec=const_dec)
                return StreamVal(out, "vec", elem="real")
            s0 = init_sv.as_float().to(dtype)[:, 0] if init_sv is not None else None
            out = _vectorized_affine_scan(dec, v_f, s0, const_dec=const_dec)
            if (
                h == "scan"
                and val.kind in ("int", "bool")
                and (init_sv is None or init_sv.kind in ("int", "bool"))
                and (
                    (const_dec is not None and const_dec in (-1.0, 0.0, 1.0))
                    or bool(((dec == -1) | (dec == 0) | (dec == 1)).all().item())
                )
            ):
                return StreamVal(torch.round(out).to(torch.long), "int")
            return StreamVal(out, "real")

        if h in ("scan-dict", "scan-dict~"):
            dec_sv = eval_expr(expr[1], env, sints, jvar)
            dec = dec_sv.as_float().to(dtype)
            key_sv = eval_expr(expr[2], env, sints, jvar)
            val_sv = eval_expr(expr[3], env, sints, jvar)
            mode = expr[4].lstrip("'") if len(expr) == 5 else "overwrite"
            val_is_vec = val_sv.kind == "vec"
            key_is_vec = key_sv.kind == "vec"
            val_len = int(val_sv.data.shape[-1]) if val_is_vec else None
            dec_cls = _classify_scan_dict_decay(
                expr[1],
                dec_sv.kind,
                lambda e: _eval_pure_const_int(e, const_sints),
                var_classes=dec_classes,
            )
            use_real = (
                (h == "scan-dict~")
                or (mode == "flip")
                or val_sv.is_real_like()
                or (dec_cls == "real")
            )
            promote_bool_to_int = (not use_real) and (
                mode == "add" or dec_cls == "unit_signed"
            )
            if val_is_vec:
                out_v_kind = "vec"
                out_v_elem = (
                    "real"
                    if use_real
                    else ("int" if (promote_bool_to_int and val_sv.elem == "bool") else val_sv.elem)
                )
            else:
                out_v_kind = (
                    "real"
                    if use_real
                    else ("int" if (promote_bool_to_int and val_sv.kind == "bool") else val_sv.kind)
                )
                out_v_elem = None
            if use_real:
                v_t = val_sv.as_float().to(dtype)
            elif promote_bool_to_int and (val_sv.kind == "bool" or (val_is_vec and val_sv.elem == "bool")):
                v_t = val_sv.data.to(torch.long)
            else:
                v_t = val_sv.data
            out_v_dom = (
                None
                if (use_real or mode == "add" or (promote_bool_to_int and val_sv.kind == "bool"))
                else val_sv.domain
            )

            # Fast vectorized tensor path for scalar keys & scalar/1D-vec values
            if not key_is_vec and val_sv.kind != "dict":
                k_long = key_sv.data.to(device=dev, dtype=torch.long)
                kn_t = None if key_sv.is_none is None else key_sv.is_none.to(device=dev, dtype=torch.bool)
                vn_t = (
                    None
                    if (val_sv.is_none is None or val_is_vec)
                    else val_sv.is_none.to(device=dev, dtype=torch.bool)
                )
                dict_state_obj: Any = _ScalarDictState(
                    dec=dec.to(device=dev),
                    key=k_long,
                    key_none=kn_t,
                    val=v_t.to(device=dev),
                    val_none=vn_t,
                    mode=mode,
                    val_is_vec=val_is_vec,
                    use_real=use_real,
                )
                return StreamVal(
                    torch.zeros((B, T), dtype=torch.long, device=dev),
                    "dict",
                    dict_state=dict_state_obj,
                    dict_val_kind=out_v_kind,
                    dict_val_elem=out_v_elem,
                    dict_val_len=val_len,
                    dict_val_domain=out_v_dom,
                    dict_mode=mode,
                )

            # Composite-key fallback: store per-(b, t) snapshots in Python dicts
            k_cpu = key_sv.data.detach().cpu().tolist()
            kn_cpu = key_sv.is_none.detach().cpu().tolist() if key_sv.is_none is not None else None
            d_cpu = dec.detach().cpu().tolist()
            v_cpu = v_t.detach().cpu()
            vn_cpu = val_sv.is_none.detach().cpu().tolist() if val_sv.is_none is not None else None

            history: list[list[dict[Any, Any]]] = []
            for b in range(B):
                state: dict[Any, Any] = {}
                row_hist: list[dict[Any, Any]] = []
                for t in range(T):
                    dt = float(d_cpu[b][t])
                    if dt == 0.0:
                        state = {}
                    elif dt != 1.0:
                        scale: float | int = int(dt) if (not use_real and dt == -1.0) else dt
                        state = {kk: vv * scale for kk, vv in state.items()}
                    # Extract key and check `'none` (or vec containing `'none`)
                    skip = False
                    if key_is_vec:
                        if kn_cpu is not None and any(kn_cpu[b][t]):
                            skip = True
                        ktup = tuple(int(z) for z in k_cpu[b][t])
                    else:
                        if kn_cpu is not None and kn_cpu[b][t]:
                            skip = True
                        ktup = int(k_cpu[b][t])
                    if not skip:
                        vt = v_cpu[b, t]
                        v_is_none = (vn_cpu[b][t] if (vn_cpu is not None and not val_is_vec) else False)
                        if mode == "overwrite":
                            if v_is_none:
                                state.pop(ktup, None)
                            else:
                                state[ktup] = vt.clone()
                        elif mode == "add":
                            if ktup in state:
                                state[ktup] = state[ktup] + vt
                            else:
                                state[ktup] = vt.clone()
                        elif mode == "flip":
                            prev_v = state.get(ktup)
                            if prev_v is None:
                                state[ktup] = 2.0 * vt
                            else:
                                state[ktup] = 2.0 * vt - prev_v
                    row_hist.append(dict(state))
                history.append(row_hist)

            return StreamVal(
                torch.zeros((B, T), dtype=torch.long, device=dev),
                "dict",
                dict_state=history,
                dict_val_kind=out_v_kind,
                dict_val_elem=out_v_elem,
                dict_val_len=val_len,
                dict_val_domain=out_v_dom,
                dict_mode=mode,
            )

        if h == "scan-group":
            grp = expr[1]
            elem = eval_expr(expr[2], env, sints, jvar).data.to(torch.long)
            init_v = eval_expr(expr[3], env, sints, jvar).data[:, 0].to(torch.long) if len(expr) == 4 else torch.zeros((B,), dtype=torch.long, device=dev)
            if grp == "s3-mul":
                return StreamVal(_assoc_group_scan(s3_tab, elem, init_v, 6), "int", domain=6)
            if grp == "d4-mul":
                return StreamVal(_assoc_group_scan(d4_tab, elem, init_v, 8), "int", domain=8)
            if isinstance(grp, list) and len(grp) == 2 and grp[0] == "mod+":
                p = _eval_static_int(grp[1], env, sints)
                if T == 0:
                    return StreamVal(torch.empty((B, 0), dtype=torch.long, device=dev), "int", domain=p)
                out = torch.remainder(
                    torch.cumsum(torch.remainder(elem, p), dim=1) + torch.remainder(init_v, p).unsqueeze(1),
                    p,
                )
                return StreamVal(out, "int", domain=p)
            raise ValueError(f"unknown scan-group {grp!r}")

        # Global attention `(attend (j) score val [default])` / `(attend~ ...)`
        if h in ("attend", "attend~"):
            jname = expr[1][0]
            sc_sv = eval_expr(expr[2], env, sints, jname)
            val_sv = eval_expr(expr[3], env, sints, jname)
            def_sv = eval_expr(expr[4], env, sints, jvar) if len(expr) == 5 else None

            sc = sc_sv.as_float()
            if sc.ndim == 2:
                sc = sc.unsqueeze(2).expand(B, T, T).clone()
            else:
                sc = sc.clone()

            if not prog.bidirectional:
                fut = torch.triu(torch.ones((T, T), dtype=torch.bool, device=dev), diagonal=1)
                sc = sc.masked_fill(fut.unsqueeze(0), float("-inf"))

            valid = torch.isfinite(sc)
            has_any = valid.any(dim=-1)  # [B, T]

            # Lift val to grid [B, T, T] or [B, T, T, L]
            v_is_vec = val_sv.kind == "vec"
            v_grid = _expand_to_grid(val_sv, "q") if ((val_sv.data.ndim == 3) if v_is_vec else (val_sv.data.ndim == 2)) else val_sv

            if def_sv is None:
                def_sv = default_for(
                    val_sv.kind,
                    elem=val_sv.elem,
                    length=(val_sv.data.shape[-1] if v_is_vec else None),
                    domain=val_sv.domain,
                )

            if h == "attend~":
                safe_sc = torch.where(has_any.unsqueeze(-1), sc, torch.zeros_like(sc))
                w = torch.softmax(safe_sc, dim=-1) * valid.to(dtype)
                if v_is_vec:
                    out_d = (w.unsqueeze(-1) * v_grid.as_float()).sum(dim=2)
                    out_d = torch.where(has_any.unsqueeze(-1), out_d, def_sv.as_float())
                    return StreamVal(out_d, "vec", elem="real")
                out_d = (w * v_grid.as_float()).sum(dim=2)
                out_d = torch.where(has_any, out_d, def_sv.as_float())
                return StreamVal(out_d, "real")

            # Hard attend: winner-take-all
            max_sc = torch.where(has_any, sc.max(dim=-1).values, torch.zeros((B, T), dtype=dtype, device=dev))
            is_win = valid & (sc >= max_sc.unsqueeze(-1) - 1e-9)

            is_discrete = val_sv.kind in ("int", "bool") or (v_is_vec and val_sv.elem in ("int", "bool"))
            if is_discrete:
                # Break ties by smallest j
                j_star = is_win.to(torch.long).argmax(dim=-1)  # [B, T]
                if v_is_vec:
                    L = v_grid.data.shape[-1]
                    idx = j_star.unsqueeze(-1).unsqueeze(-1).expand(B, T, 1, L)
                    picked = v_grid.data.gather(2, idx).squeeze(2)
                    out_d = torch.where(has_any.unsqueeze(-1), picked, def_sv.data.to(picked.dtype))
                    out_n = None
                    if v_grid.is_none is not None or def_sv.is_none is not None:
                        pn = v_grid.is_none.gather(2, idx).squeeze(2) if v_grid.is_none is not None else torch.zeros_like(out_d, dtype=torch.bool)
                        dn = def_sv.is_none if def_sv.is_none is not None else torch.zeros_like(out_d, dtype=torch.bool)
                        out_n = torch.where(has_any.unsqueeze(-1), pn, dn)
                    return StreamVal(out_d, "vec", is_none=out_n, elem=val_sv.elem)
                idx = j_star.unsqueeze(-1)
                picked = v_grid.data.gather(2, idx).squeeze(2)
                out_d = torch.where(has_any, picked, def_sv.data.to(picked.dtype))
                out_n = None
                if v_grid.is_none is not None or def_sv.is_none is not None:
                    pn = v_grid.is_none.gather(2, idx).squeeze(2) if v_grid.is_none is not None else torch.zeros((B, T), dtype=torch.bool, device=dev)
                    dn = def_sv.is_none if def_sv.is_none is not None else torch.zeros((B, T), dtype=torch.bool, device=dev)
                    out_n = torch.where(has_any, pn, dn)
                return StreamVal(out_d, val_sv.kind, is_none=out_n, domain=val_sv.domain)

            # Continuous real / vec of real: average tied winners uniformly
            cnt = is_win.to(dtype).sum(dim=-1, keepdim=True).clamp(min=1.0)
            w = is_win.to(dtype) / cnt
            if v_is_vec:
                out_d = (w.unsqueeze(-1) * v_grid.as_float()).sum(dim=2)
                out_d = torch.where(has_any.unsqueeze(-1), out_d, def_sv.as_float())
                return StreamVal(out_d, "vec", elem="real")
            out_d = (w * v_grid.as_float()).sum(dim=2)
            out_d = torch.where(has_any, out_d, def_sv.as_float())
            return StreamVal(out_d, "real")

        # Vectors & indexing
        if h == "vec":
            if len(expr) == 1:
                return StreamVal(torch.zeros((B, T, 0), dtype=dtype, device=dev), "vec", elem="real")
            lit_v = _try_eval_const_lit_vec(expr)
            if lit_v is not None:
                t1d, el, n1d = lit_v
                K = int(t1d.shape[0])
                return StreamVal(
                    t1d.view(1, 1, K).expand(B, T, K),
                    "vec",
                    is_none=(n1d.view(1, 1, K).expand(B, T, K) if n1d is not None else None),
                    elem=el,
                )
            items = [eval_expr(e, env, sints, jvar) for e in expr[1:]]
            in_g = any(it.data.ndim == 3 for it in items)
            if in_g:
                items = [_expand_to_grid(it, "q") if it.data.ndim == 2 else it for it in items]
            kinds = {it.kind for it in items}
            if "real" in kinds:
                el = "real"
                stacked = torch.stack([it.as_float() for it in items], dim=-1)
                return StreamVal(stacked, "vec", elem=el)
            if "int" in kinds:
                el = "int"
                stacked = torch.stack([it.data.to(torch.long) for it in items], dim=-1)
                if any(it.is_none is not None for it in items):
                    nm = torch.stack(
                        [it.is_none if it.is_none is not None else torch.zeros_like(it.data, dtype=torch.bool) for it in items],
                        dim=-1,
                    )
                else:
                    nm = None
                return StreamVal(stacked, "vec", is_none=nm, elem=el)
            stacked = torch.stack([it.data.to(torch.bool) for it in items], dim=-1)
            return StreamVal(stacked, "vec", elem="bool")

        if h == "vec-of":
            ivar, bound = expr[1]
            C = _eval_static_int(bound, env, sints)
            body = expr[2]
            if C == 0:
                return StreamVal(torch.zeros((B, T, 0), dtype=dtype, device=dev), "vec", elem="real")
            fast = _eval_vec_of_fast(ivar, C, body, env, sints, jvar)
            if fast is not None:
                return fast
            # Zero-copy in-place mutation of `top_map[ivar]` and `sints[ivar]`
            top_map = env.maps[0] if isinstance(env, ChainMap) else env  # type: ignore[assignment]
            prev_e = top_map.get(ivar, _MISSING)
            prev_s = sints.get(ivar, _MISSING)
            prev_d = dec_classes.get(ivar, _MISSING)
            prev_c = const_sints.get(ivar, _MISSING)
            dec_classes[ivar] = "real"
            const_sints.pop(ivar, None)
            items = []
            try:
                for ci in range(C):
                    top_map[ivar] = make_const_scalar(ci, "int", domain=C)
                    sints[ivar] = ci
                    items.append(eval_expr(body, env, sints, jvar))
            finally:
                if prev_e is _MISSING:
                    top_map.pop(ivar, None)
                else:
                    top_map[ivar] = prev_e
                if prev_s is _MISSING:
                    sints.pop(ivar, None)
                else:
                    sints[ivar] = prev_s
                if prev_d is _MISSING:
                    dec_classes.pop(ivar, None)
                else:
                    dec_classes[ivar] = prev_d
                if prev_c is _MISSING:
                    const_sints.pop(ivar, None)
                else:
                    const_sints[ivar] = prev_c
            in_g = any(it.data.ndim == 3 for it in items)
            if in_g:
                items = [_expand_to_grid(it, "q") if it.data.ndim == 2 else it for it in items]
            kinds = {it.kind for it in items}
            if "real" in kinds:
                return StreamVal(torch.stack([it.as_float() for it in items], dim=-1), "vec", elem="real")
            if "int" in kinds:
                nm = (
                    torch.stack(
                        [it.is_none if it.is_none is not None else torch.zeros_like(it.data, dtype=torch.bool) for it in items],
                        dim=-1,
                    )
                    if any(it.is_none is not None for it in items)
                    else None
                )
                return StreamVal(torch.stack([it.data.to(torch.long) for it in items], dim=-1), "vec", is_none=nm, elem="int")
            return StreamVal(torch.stack([it.data.to(torch.bool) for it in items], dim=-1), "vec", elem="bool")

        if h == "ref":
            cont = eval_expr(expr[1], env, sints, jvar)
            key = eval_expr(expr[2], env, sints, jvar)
            if cont.kind == "vec":
                if jvar is not None:
                    cont, key = _align_grid(cont, key, True)
                L = cont.data.shape[-1]
                k_idx = key.data.to(torch.long).clamp(0, max(L - 1, 0)).unsqueeze(-1)
                picked = cont.data.gather(-1, k_idx).squeeze(-1)
                nm = cont.is_none.gather(-1, k_idx).squeeze(-1) if cont.is_none is not None else None
                if key.is_none is not None:
                    nm = key.is_none if nm is None else (nm | key.is_none)
                return StreamVal(picked, cont.elem or "real", is_none=nm)

            if cont.kind == "dict":
                vkind = cont.dict_val_kind or "real"
                velem = cont.dict_val_elem
                vlen = cont.dict_val_len
                vdom = cont.dict_val_domain
                mode = cont.dict_mode or "overwrite"
                def_sv = (
                    eval_expr(expr[3], env, sints, jvar)
                    if (len(expr) == 4 and mode == "overwrite")
                    else default_for(vkind, elem=velem, length=vlen, domain=vdom)
                )
                if mode in ("add", "flip"):
                    if mode == "add" and vkind == "int":
                        def_sv = make_const_scalar(0, "int", domain=vdom, is_none_flag=False)
                    elif mode == "add" and vkind == "vec" and velem == "int":
                        def_sv = StreamVal(
                            torch.zeros((B, T, vlen or 0), dtype=torch.long, device=dev),
                            "vec",
                            elem="int",
                        )
                    else:
                        def_sv = default_for("vec" if vkind == "vec" else "real", elem="real", length=vlen)

                if vkind == "vec":
                    if def_sv.kind != "vec":
                        raise ValueError(
                            f"`ref` default for vec dict must be a vec of length {vlen}, got {def_sv.kind}"
                        )
                    if vlen is not None and int(def_sv.data.shape[-1]) != vlen:
                        raise ValueError(
                            f"`ref` default vec length {int(def_sv.data.shape[-1])} does not match dict value length {vlen}"
                        )
                elif def_sv.kind in ("vec", "dict"):
                    raise ValueError(f"`ref` default for {vkind} dict must be scalar, got {def_sv.kind}")

                k_is_vec = key.kind == "vec"
                key_is_grid = (key.data.ndim == 4) if k_is_vec else (key.data.ndim == 3)
                dict_on_j = cont.data.ndim == 3
                def_is_grid = (def_sv.data.ndim == 4) if (vkind == "vec") else (def_sv.data.ndim == 3)
                out_is_grid = key_is_grid or dict_on_j or def_is_grid
                if out_is_grid:
                    if not key_is_grid:
                        key = _expand_to_grid(key, "q")
                    if not def_is_grid:
                        def_sv = _expand_to_grid(def_sv, "q")

                want_real = (vkind == "real") or (vkind == "vec" and velem == "real")
                want_int = (vkind == "int") or (vkind == "vec" and velem == "int")
                out_dtype = dtype if want_real else (torch.long if want_int else torch.bool)
                def_data = def_sv.data.to(device=dev, dtype=out_dtype)
                if (not want_int) and def_sv.is_none is not None:
                    def_data = torch.where(
                        def_sv.is_none.to(dev),
                        torch.full_like(def_data, 0.0 if want_real else False),
                        def_data,
                    )
                def_none = def_sv.is_none.to(dev) if (want_int and def_sv.is_none is not None) else None

                if isinstance(cont.dict_state, _ScalarDictState) and not k_is_vec:
                    st = cont.dict_state
                    out_d = def_data.clone()
                    out_n = (
                        def_none.clone()
                        if def_none is not None
                        else (torch.zeros_like(out_d, dtype=torch.bool) if vkind == "int" else None)
                    )
                    if B == 0 or T == 0:
                        return StreamVal(out_d, vkind, is_none=out_n, domain=vdom, elem=velem)

                    q_long = key.data.to(device=dev, dtype=torch.long)
                    q_valid = None if key.is_none is None else (~key.is_none.to(device=dev, dtype=torch.bool))
                    k_long = st.key if st.key.device == dev else st.key.to(dev)
                    k_valid = None if st.key_none is None else (~st.key_none.to(device=dev, dtype=torch.bool))
                    v_t = st.val if st.val.device == dev else st.val.to(dev)
                    v_none = None if st.val_none is None else st.val_none.to(device=dev, dtype=torch.bool)

                    seg, all_01 = st._get_seg_and_flags()
                    if seg.device != dev:
                        seg = seg.to(dev)
                    t_idx = torch.arange(T, device=dev)
                    causal = (t_idx[:, None] >= t_idx[None, :]).unsqueeze(0)
                    s_rank = (t_idx + 1).view(1, 1, T)
                    calc_dt = st.dec.dtype

                    if out_is_grid:
                        q_work = q_long.transpose(1, 2) if dict_on_j else q_long
                        qv_work = None if q_valid is None else (q_valid.transpose(1, 2) if dict_on_j else q_valid)
                        od_work = out_d.transpose(1, 2).contiguous() if dict_on_j else out_d
                        on_work = None if out_n is None else (out_n.transpose(1, 2).contiguous() if dict_on_j else out_n)
                        b_step = max(1, 4_000_000 // max(1, T * T))
                        for bs in range(0, B, b_step):
                            be = min(B, bs + b_step)
                            Bc = be - bs
                            kc = k_long[bs:be]
                            seg_c = seg[bs:be]
                            vc = v_t[bs:be]
                            base_valid = causal & (seg_c[:, :, None] == seg_c[:, None, :])
                            if k_valid is not None:
                                base_valid = base_valid & k_valid[bs:be, None, :]
                            W_c = None if all_01 else st._get_wmat(bs, be)
                            if W_c is not None and W_c.device != dev:
                                W_c = W_c.to(dev)
                            j_step = max(1, 4_000_000 // max(1, Bc * T * T))
                            for js in range(0, T, j_step):
                                je = min(T, js + j_step)
                                Jc = je - js
                                qc_j = q_work[bs:be, :, js:je]
                                match = (kc[:, None, None, :] == qc_j[:, :, :, None]) & base_valid[:, :, None, :]
                                if qv_work is not None:
                                    match = match & qv_work[bs:be, :, js:je, None]
                                has_match = match.any(dim=-1)
                                if not bool(has_match.any().item()):
                                    continue

                                if st.mode == "overwrite":
                                    last_s = (match.to(torch.int64) * s_rank.unsqueeze(2)).argmax(dim=-1)
                                    b_idx = torch.arange(Bc, device=dev)[:, None, None].expand(Bc, T, Jc)
                                    if v_none is not None:
                                        hit = has_match & (~v_none[bs:be][b_idx, last_s])
                                    else:
                                        hit = has_match
                                    gathered = vc[b_idx, last_s]
                                    if W_c is not None:
                                        fac = W_c[b_idx, t_idx[None, :, None].expand(Bc, T, Jc), last_s]
                                        if st.val_is_vec:
                                            gathered = gathered.to(calc_dt) * fac.unsqueeze(-1)
                                        else:
                                            gathered = gathered.to(calc_dt) * fac
                                    if (not st.use_real) and gathered.is_floating_point() and od_work.dtype == torch.long:
                                        gathered = torch.round(gathered)
                                    hit_m = hit.unsqueeze(-1) if st.val_is_vec else hit
                                    od_work[bs:be, :, js:je] = torch.where(
                                        hit_m, gathered.to(od_work.dtype), od_work[bs:be, :, js:je]
                                    )
                                    if on_work is not None:
                                        on_work[bs:be, :, js:je] = torch.where(hit_m, False, on_work[bs:be, :, js:je])
                                elif st.mode == "add":
                                    if all_01:
                                        if (not st.use_real) and vc.dtype == torch.long and (not st.val_is_vec):
                                            summed = (match.to(torch.long) * vc[:, None, None, :]).sum(dim=-1)
                                        elif st.val_is_vec:
                                            summed = torch.bmm(
                                                match.to(calc_dt).reshape(Bc, T * Jc, T), vc.to(calc_dt)
                                            ).reshape(Bc, T, Jc, vc.shape[-1])
                                        else:
                                            summed = (match.to(calc_dt) * vc.to(calc_dt)[:, None, None, :]).sum(dim=-1)
                                    else:
                                        assert W_c is not None
                                        w = torch.where(match, W_c[:, :, None, :], torch.zeros((), dtype=calc_dt, device=dev))
                                        if st.val_is_vec:
                                            summed = torch.bmm(
                                                w.reshape(Bc, T * Jc, T), vc.to(calc_dt)
                                            ).reshape(Bc, T, Jc, vc.shape[-1])
                                        else:
                                            summed = (w * vc.to(calc_dt)[:, None, None, :]).sum(dim=-1)
                                    if (not st.use_real) and summed.is_floating_point() and od_work.dtype == torch.long:
                                        summed = torch.round(summed)
                                    hit_m = has_match.unsqueeze(-1) if st.val_is_vec else has_match
                                    od_work[bs:be, :, js:je] = torch.where(
                                        hit_m, summed.to(od_work.dtype), od_work[bs:be, :, js:je]
                                    )
                                    if on_work is not None:
                                        on_work[bs:be, :, js:je] = torch.where(hit_m, False, on_work[bs:be, :, js:je])
                                elif st.mode == "flip":
                                    after_cnt = match.to(torch.int64).flip(-1).cumsum(-1).flip(-1) - 1
                                    sign = torch.where((after_cnt & 1) == 0, 2.0, -2.0).to(calc_dt)
                                    if all_01:
                                        w = torch.where(match, sign, torch.zeros((), dtype=calc_dt, device=dev))
                                    else:
                                        assert W_c is not None
                                        w = torch.where(
                                            match, W_c[:, :, None, :] * sign, torch.zeros((), dtype=calc_dt, device=dev)
                                        )
                                    if st.val_is_vec:
                                        summed = torch.bmm(
                                            w.reshape(Bc, T * Jc, T), vc.to(calc_dt)
                                        ).reshape(Bc, T, Jc, vc.shape[-1])
                                    else:
                                        summed = (w * vc.to(calc_dt)[:, None, None, :]).sum(dim=-1)
                                    hit_m = has_match.unsqueeze(-1) if st.val_is_vec else has_match
                                    od_work[bs:be, :, js:je] = torch.where(
                                        hit_m, summed.to(od_work.dtype), od_work[bs:be, :, js:je]
                                    )
                                    if on_work is not None:
                                        on_work[bs:be, :, js:je] = torch.where(hit_m, False, on_work[bs:be, :, js:je])
                        if dict_on_j:
                            out_d = od_work.transpose(1, 2).contiguous()
                            out_n = None if on_work is None else on_work.transpose(1, 2).contiguous()
                        return StreamVal(
                            out_d,
                            vkind,
                            is_none=out_n,
                            domain=vdom,
                            elem=velem,
                        )

                    b_step = max(1, 4_000_000 // max(1, T * T))
                    for bs in range(0, B, b_step):
                        be = min(B, bs + b_step)
                        Bc = be - bs
                        kc = k_long[bs:be]
                        qc = q_long[bs:be]
                        seg_c = seg[bs:be]
                        match = (kc[:, None, :] == qc[:, :, None]) & causal & (seg_c[:, :, None] == seg_c[:, None, :])
                        if k_valid is not None:
                            match = match & k_valid[bs:be, None, :]
                        if q_valid is not None:
                            match = match & q_valid[bs:be, :, None]

                        has_match = match.any(dim=-1)
                        if not bool(has_match.any().item()):
                            continue

                        vc = v_t[bs:be]
                        if st.mode == "overwrite":
                            last_s = (match.to(torch.int64) * s_rank).argmax(dim=-1)
                            b_idx = torch.arange(Bc, device=dev)[:, None].expand(Bc, T)
                            if v_none is not None:
                                hit = has_match & (~v_none[bs:be][b_idx, last_s])
                            else:
                                hit = has_match
                            gathered = vc[b_idx, last_s]
                            if not all_01:
                                W_c = st._get_wmat(bs, be)
                                if W_c.device != dev:
                                    W_c = W_c.to(dev)
                                fac = W_c[b_idx, t_idx[None, :].expand(Bc, T), last_s]
                                if st.val_is_vec:
                                    gathered = gathered.to(calc_dt) * fac.unsqueeze(-1)
                                else:
                                    gathered = gathered.to(calc_dt) * fac
                            if (not st.use_real) and gathered.is_floating_point() and out_d.dtype == torch.long:
                                gathered = torch.round(gathered)
                            hit_m = hit.unsqueeze(-1) if st.val_is_vec else hit
                            out_d[bs:be] = torch.where(hit_m, gathered.to(out_d.dtype), out_d[bs:be])
                            if out_n is not None:
                                out_n[bs:be] = torch.where(hit_m, False, out_n[bs:be])
                        elif st.mode == "add":
                            if all_01:
                                if (not st.use_real) and vc.dtype == torch.long and (not st.val_is_vec):
                                    summed = (match.to(torch.long) * vc[:, None, :]).sum(dim=-1)
                                elif st.val_is_vec:
                                    summed = torch.bmm(match.to(calc_dt), vc.to(calc_dt))
                                else:
                                    summed = (match.to(calc_dt) * vc.to(calc_dt)[:, None, :]).sum(dim=-1)
                            else:
                                W_c = st._get_wmat(bs, be)
                                if W_c.device != dev:
                                    W_c = W_c.to(dev)
                                w = torch.where(match, W_c, torch.zeros((), dtype=calc_dt, device=dev))
                                if st.val_is_vec:
                                    summed = torch.bmm(w, vc.to(calc_dt))
                                else:
                                    summed = (w * vc.to(calc_dt)[:, None, :]).sum(dim=-1)
                            if (not st.use_real) and summed.is_floating_point() and out_d.dtype == torch.long:
                                summed = torch.round(summed)
                            hit_m = has_match.unsqueeze(-1) if st.val_is_vec else has_match
                            out_d[bs:be] = torch.where(hit_m, summed.to(out_d.dtype), out_d[bs:be])
                            if out_n is not None:
                                out_n[bs:be] = torch.where(hit_m, False, out_n[bs:be])
                        elif st.mode == "flip":
                            after_cnt = match.to(torch.int64).flip(-1).cumsum(-1).flip(-1) - 1
                            sign = torch.where((after_cnt & 1) == 0, 2.0, -2.0).to(calc_dt)
                            if all_01:
                                w = torch.where(match, sign, torch.zeros((), dtype=calc_dt, device=dev))
                            else:
                                W_c = st._get_wmat(bs, be)
                                if W_c.device != dev:
                                    W_c = W_c.to(dev)
                                w = torch.where(match, W_c * sign, torch.zeros((), dtype=calc_dt, device=dev))
                            if st.val_is_vec:
                                summed = torch.bmm(w, vc.to(calc_dt))
                            else:
                                summed = (w * vc.to(calc_dt)[:, None, :]).sum(dim=-1)
                            hit_m = has_match.unsqueeze(-1) if st.val_is_vec else has_match
                            out_d[bs:be] = torch.where(hit_m, summed.to(out_d.dtype), out_d[bs:be])
                            if out_n is not None:
                                out_n[bs:be] = torch.where(hit_m, False, out_n[bs:be])
                    return StreamVal(
                        out_d,
                        vkind,
                        is_none=out_n,
                        domain=vdom,
                        elem=velem,
                    )

                q_cpu = key.data.detach().cpu().tolist()
                qn_cpu = key.is_none.detach().cpu().tolist() if key.is_none is not None else None
                def_cpu = def_data.detach().cpu()
                defn_cpu = def_none.detach().cpu() if def_none is not None else None

                out_d = def_cpu.clone()
                out_n = (
                    defn_cpu.clone()
                    if defn_cpu is not None
                    else (torch.zeros_like(out_d, dtype=torch.bool) if vkind == "int" else None)
                )
                hist = cont.dict_state
                if out_is_grid:
                    for b in range(B):
                        for t in range(T):
                            for j in range(T):
                                miss = False
                                if k_is_vec:
                                    if qn_cpu is not None and any(qn_cpu[b][t][j]):
                                        miss = True
                                    qtup = tuple(int(z) for z in q_cpu[b][t][j])
                                else:
                                    if qn_cpu is not None and qn_cpu[b][t][j]:
                                        miss = True
                                    qtup = int(q_cpu[b][t][j])
                                state_bt = hist[b][j] if dict_on_j else hist[b][t]
                                if not miss and qtup in state_bt:
                                    val_t = state_bt[qtup]
                                    if (not out_d.is_floating_point()) and val_t.is_floating_point():
                                        val_t = torch.round(val_t)
                                    out_d[b, t, j] = val_t.to(out_d.dtype)
                                    if out_n is not None:
                                        out_n[b, t, j] = False
                else:
                    for b in range(B):
                        for t in range(T):
                            miss = False
                            if k_is_vec:
                                if qn_cpu is not None and any(qn_cpu[b][t]):
                                    miss = True
                                qtup = tuple(int(z) for z in q_cpu[b][t])
                            else:
                                if qn_cpu is not None and qn_cpu[b][t]:
                                    miss = True
                                qtup = int(q_cpu[b][t])
                            if not miss and qtup in hist[b][t]:
                                val_t = hist[b][t][qtup]
                                if (not out_d.is_floating_point()) and val_t.is_floating_point():
                                    val_t = torch.round(val_t)
                                out_d[b, t] = val_t.to(out_d.dtype)
                                if out_n is not None:
                                    out_n[b, t] = False
                return StreamVal(
                    out_d.to(dev),
                    vkind,
                    is_none=None if out_n is None else out_n.to(dev),
                    domain=vdom,
                    elem=velem,
                )
            raise ValueError(f"`ref` requires vec or dict, got {cont.kind}")

        if h == "argmax":
            v = eval_expr(expr[1], env, sints, jvar)
            L = int(v.data.shape[-1])
            return StreamVal(v.as_float().argmax(dim=-1).to(torch.long), "int", domain=L)

        # Boolean ops
        if h == "not":
            # Fast-path 1: expanded `(in? x vals)` -> direct O(B*T*K) vectorized membership check
            in_m = _match_expanded_in_set_any(expr)
            if in_m is not None:
                return _eval_in_set(in_m[0], in_m[1], env, sints, jvar)
            # Fast-path 2: 1-arg `(or v)` = `(not (and (vec-of (i (len v)) (not (ref v i)))))`
            inner = expr[1]
            if (
                isinstance(inner, list)
                and len(inner) == 2
                and inner[0] == "and"
                and isinstance(inner[1], list)
                and len(inner[1]) == 3
                and inner[1][0] == "vec-of"
            ):
                vo = inner[1]
                iv, bnd = vo[1]
                if isinstance(bnd, list) and len(bnd) == 2 and bnd[0] == "len" and vo[2] == ["not", ["ref", bnd[1], iv]]:
                    v = eval_expr(bnd[1], env, sints, jvar)
                    if v.data.shape[-1] == 0:
                        return make_const_scalar(False, "bool")
                    return StreamVal(v.data.to(torch.bool).any(dim=-1), "bool")
            a = eval_expr(expr[1], env, sints, jvar)
            return StreamVal(~a.data.to(torch.bool), "bool")

        if h == "and":
            if len(expr) == 2:
                v = eval_expr(expr[1], env, sints, jvar)
                if v.data.shape[-1] == 0:
                    return make_const_scalar(True, "bool")
                return StreamVal(v.data.to(torch.bool).all(dim=-1), "bool")
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            return StreamVal(a.data.to(torch.bool) & b.data.to(torch.bool), "bool")

        # Comparisons
        if h == "=":
            # Handle `(none? non-int)` static `#f` rule cleanly!
            if expr[2] == "'none":
                a = eval_expr(expr[1], env, sints, jvar)
                if a.kind != "int":
                    out_shape = a.data.shape[:-1] if a.kind == "vec" else a.data.shape
                    return StreamVal(torch.zeros(out_shape, dtype=torch.bool, device=dev), "bool")
                if a.is_none is None:
                    return StreamVal(torch.zeros_like(a.data, dtype=torch.bool), "bool")
                return StreamVal(a.is_none.clone(), "bool")
            if expr[1] == "'none":
                return eval_expr(["=", expr[2], "'none"], env, sints, jvar)

            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            if a.kind == "vec" and b.kind == "vec":
                if a.elem == "real" or b.elem == "real":
                    eq = torch.isclose(a.as_float(), b.as_float(), atol=1e-7, rtol=1e-6)
                else:
                    eq = a.data.to(torch.long) == b.data.to(torch.long)
                if a.is_none is not None or b.is_none is not None:
                    na = a.is_none if a.is_none is not None else torch.zeros_like(eq)
                    nb = b.is_none if b.is_none is not None else torch.zeros_like(eq)
                    eq = torch.where(na | nb, na & nb, eq)
                return StreamVal(eq.all(dim=-1), "bool")
            if a.kind == "real" or b.kind == "real":
                eq = torch.isclose(a.as_float(), b.as_float(), atol=1e-7, rtol=1e-6)
            else:
                eq = a.data.to(torch.long) == b.data.to(torch.long)
            if a.is_none is not None or b.is_none is not None:
                na = a.is_none if a.is_none is not None else torch.zeros_like(eq)
                nb = b.is_none if b.is_none is not None else torch.zeros_like(eq)
                eq = torch.where(na | nb, na & nb, eq)
            return StreamVal(eq, "bool")

        if h == "<":
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            lt = a.as_float() < b.as_float()
            nm = _combine_none(a.is_none, b.is_none, lt.shape, dev)
            if nm is not None:
                lt = lt & (~nm)
            return StreamVal(lt, "bool")

        if h == "=~":
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            if len(expr) == 4:
                w_sv = eval_expr(expr[3], env, sints, jvar)
                a, w_sv = _align_grid(a, w_sv, jvar is not None)
                b, w_sv = _align_grid(b, w_sv, jvar is not None)
                w = w_sv.as_float()
            else:
                w = 1.0
            diff = (a.as_float() - b.as_float()) / w
            return StreamVal(torch.exp(-(diff * diff)), "real")

        if h == "<~":
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            if len(expr) == 4:
                w_sv = eval_expr(expr[3], env, sints, jvar)
                a, w_sv = _align_grid(a, w_sv, jvar is not None)
                b, w_sv = _align_grid(b, w_sv, jvar is not None)
                w = w_sv.as_float()
            else:
                w = 1.0
            return StreamVal(torch.sigmoid((b.as_float() - a.as_float()) / w), "real")

        if h == "paired?":
            ks = eval_expr(expr[1], env, sints, None).data[0, 0].to(torch.long)  # [M]
            vs = eval_expr(expr[2], env, sints, None).data[0, 0].to(torch.long)  # [M]
            a, b = _align_grid(eval_expr(expr[3], env, sints, jvar), eval_expr(expr[4], env, sints, jvar), jvar is not None)
            ad = a.data.to(torch.long).unsqueeze(-1)
            bd = b.data.to(torch.long).unsqueeze(-1)
            hit = ((ad == ks) & (bd == vs)).any(dim=-1)
            nm = _combine_none(a.is_none, b.is_none, hit.shape, dev)
            if nm is not None:
                hit = hit & (~nm)
            return StreamVal(hit, "bool")

        # Arithmetic & folds
        if h == "+":
            if len(expr) == 2:
                v = eval_expr(expr[1], env, sints, jvar)
                if v.data.shape[-1] == 0:
                    return make_const_scalar(0.0, "real")
                if v.elem == "real":
                    return StreamVal(v.as_float().sum(dim=-1), "real")
                nm = v.is_none.any(dim=-1) if v.is_none is not None else None
                return StreamVal(v.data.to(torch.long).sum(dim=-1), "int", is_none=nm)
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            ad, bd, rk, rel, nm = _vec_scalar_align(a, b)
            return StreamVal(ad + bd, rk, is_none=nm, elem=rel)

        if h == "-":
            if len(expr) == 2:
                a = eval_expr(expr[1], env, sints, jvar)
                if a.kind == "vec":
                    el = "real" if a.elem == "real" else "int"
                    d = -a.as_float() if el == "real" else -a.data.to(torch.long)
                    return StreamVal(d, "vec", is_none=a.is_none, elem=el)
                if a.kind == "real":
                    return StreamVal(-a.as_float(), "real", is_none=a.is_none)
                return StreamVal(-a.data.to(torch.long), "int", is_none=a.is_none)
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            ad, bd, rk, rel, nm = _vec_scalar_align(a, b)
            return StreamVal(ad - bd, rk, is_none=nm, elem=rel)

        if h == "*":
            if len(expr) == 2:
                v = eval_expr(expr[1], env, sints, jvar)
                if v.data.shape[-1] == 0:
                    return make_const_scalar(1.0, "real")
                if v.elem == "real":
                    return StreamVal(v.as_float().prod(dim=-1), "real")
                nm = v.is_none.any(dim=-1) if v.is_none is not None else None
                return StreamVal(v.data.to(torch.long).prod(dim=-1), "int", is_none=nm)
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            ad, bd, rk, rel, nm = _vec_scalar_align(a, b)
            return StreamVal(ad * bd, rk, is_none=nm, elem=rel)

        if h == "/":
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            if a.kind == "vec" and b.kind != "vec":
                return StreamVal(a.as_float() / b.as_float().unsqueeze(-1), "vec", elem="real")
            if b.kind == "vec" and a.kind != "vec":
                return StreamVal(a.as_float().unsqueeze(-1) / b.as_float(), "vec", elem="real")
            if a.kind == "vec" and b.kind == "vec":
                return StreamVal(a.as_float() / b.as_float(), "vec", elem="real")
            nm = _combine_none(a.is_none, b.is_none, a.data.shape, dev)
            return StreamVal(a.as_float() / b.as_float(), "real", is_none=nm)

        if h in ("div", "%"):
            a = eval_expr(expr[1], env, sints, jvar)
            p = _eval_static_int(expr[2], env, sints)
            ad = a.data.to(torch.long)
            if h == "div":
                res = torch.div(ad, p, rounding_mode="floor")
                return StreamVal(res, "int", is_none=a.is_none)
            res = torch.remainder(ad, p)
            return StreamVal(res, "int", is_none=a.is_none, domain=p)

        if h == "max":
            if len(expr) == 2:
                v = eval_expr(expr[1], env, sints, jvar)
                if v.elem == "real":
                    return StreamVal(v.as_float().max(dim=-1).values, "real")
                nm = v.is_none.any(dim=-1) if v.is_none is not None else None
                return StreamVal(v.data.to(torch.long).max(dim=-1).values, "int", is_none=nm)
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            ad, bd, rk, rel, nm = _vec_scalar_align(a, b)
            return StreamVal(torch.maximum(ad, bd), rk, is_none=nm, elem=rel)

        # Control
        if h == "if":
            c = eval_expr(expr[1], env, sints, jvar)
            a = eval_expr(expr[2], env, sints, jvar)
            b = eval_expr(expr[3], env, sints, jvar)
            # Align grid dims across c, a, b
            if jvar is not None:
                is_g = (
                    (c.data.ndim == 3)
                    or ((a.data.ndim == 4) if a.kind == "vec" else (a.data.ndim == 3))
                    or ((b.data.ndim == 4) if b.kind == "vec" else (b.data.ndim == 3))
                )
                if is_g:
                    if c.data.ndim == 2:
                        c = _expand_to_grid(c, "q")
                    if (a.data.ndim == 3 if a.kind == "vec" else a.data.ndim == 2):
                        a = _expand_to_grid(a, "q")
                    if (b.data.ndim == 3 if b.kind == "vec" else b.data.ndim == 2):
                        b = _expand_to_grid(b, "q")
            cm = c.data.to(torch.bool)
            if a.kind == "vec" and b.kind == "vec":
                use_real = "real" in (a.elem, b.elem)
                ad = a.as_float() if use_real else a.data.to(torch.long if a.elem == "int" else torch.bool)
                bd = b.as_float() if use_real else b.data.to(ad.dtype)
                out_d = torch.where(cm.unsqueeze(-1), ad, bd)
                out_n = None
                if a.is_none is not None or b.is_none is not None:
                    an = a.is_none if a.is_none is not None else torch.zeros_like(out_d, dtype=torch.bool)
                    bn = b.is_none if b.is_none is not None else torch.zeros_like(out_d, dtype=torch.bool)
                    out_n = torch.where(cm.unsqueeze(-1), an, bn)
                return StreamVal(out_d, "vec", is_none=out_n, elem=("real" if use_real else (a.elem or b.elem)))

            # Preserve float when one branch is explicitly real (e.g. `1.0` / `0.0` or `-inf`)
            use_real = (a.kind == "real") or (b.kind == "real") or (
                isinstance(expr[2], float) and not expr[2].is_integer()
            ) or (isinstance(expr[3], float) and not expr[3].is_integer()) or (
                (expr[2] == 1.0 and expr[3] == 0.0 and isinstance(expr[2], float) and type(expr[2]) is float)
            )
            if a.kind == "bool" and b.kind == "bool":
                return StreamVal(torch.where(cm, a.data.to(torch.bool), b.data.to(torch.bool)), "bool")
            if a.kind == "real" or b.kind == "real":
                out_d = torch.where(cm, a.as_float(), b.as_float())
                out_n = None
                if a.is_none is not None or b.is_none is not None:
                    an = a.is_none if a.is_none is not None else torch.zeros_like(cm)
                    bn = b.is_none if b.is_none is not None else torch.zeros_like(cm)
                    out_n = torch.where(cm, an, bn)
                return StreamVal(out_d, "real", is_none=out_n)
            out_d = torch.where(cm, a.data.to(torch.long), b.data.to(torch.long))
            out_n = None
            if a.is_none is not None or b.is_none is not None:
                an = a.is_none if a.is_none is not None else torch.zeros_like(cm)
                bn = b.is_none if b.is_none is not None else torch.zeros_like(cm)
                out_n = torch.where(cm, an, bn)
            dom = max(a.domain, b.domain) if (a.domain is not None and b.domain is not None) else (a.domain or b.domain)
            return StreamVal(out_d, "int", is_none=out_n, domain=dom)

        if h == "if~":
            g_sv = eval_expr(expr[1], env, sints, jvar)
            a = eval_expr(expr[2], env, sints, jvar)
            b = eval_expr(expr[3], env, sints, jvar)
            if jvar is not None:
                is_g = (
                    (g_sv.data.ndim == 3)
                    or ((a.data.ndim == 4) if a.kind == "vec" else (a.data.ndim == 3))
                    or ((b.data.ndim == 4) if b.kind == "vec" else (b.data.ndim == 3))
                )
                if is_g:
                    if g_sv.data.ndim == 2:
                        g_sv = _expand_to_grid(g_sv, "q")
                    if (a.data.ndim == 3 if a.kind == "vec" else a.data.ndim == 2):
                        a = _expand_to_grid(a, "q")
                    if (b.data.ndim == 3 if b.kind == "vec" else b.data.ndim == 2):
                        b = _expand_to_grid(b, "q")
            g = g_sv.as_float().clamp(0.0, 1.0)
            if a.kind == "vec" and b.kind == "vec":
                return StreamVal(g.unsqueeze(-1) * a.as_float() + (1.0 - g.unsqueeze(-1)) * b.as_float(), "vec", elem="real")
            return StreamVal(g * a.as_float() + (1.0 - g) * b.as_float(), "real")

        raise ValueError(f"unsupported shrdlu core form {h!r}")

    if initial_env:
        if isinstance(initial_env, ChainMap):
            if len(initial_env.maps) >= 8:
                env: MutableMapping[str, StreamVal] = ChainMap(dict(base_env), dict(initial_env))
            else:
                env = ChainMap(dict(base_env), *initial_env.maps)
        else:
            env = ChainMap(dict(base_env), initial_env)
    else:
        env = dict(base_env)
    sints = dict(static_ints)
    last_sv: StreamVal | None = None
    for stmt in expanded.body:
        if isinstance(stmt, list) and stmt[:1] == ["define"]:
            v = eval_expr(stmt[2], env, sints, None)
            env[stmt[1]] = v
            dec_classes[stmt[1]] = _classify_scan_dict_decay(
                stmt[2],
                v.kind,
                lambda e: _eval_pure_const_int(e, const_sints),
                var_classes=dec_classes,
            )
            ci = _eval_pure_const_int(stmt[2], const_sints) if v.kind == "int" else None
            if ci is not None:
                const_sints[stmt[1]] = ci
            else:
                const_sints.pop(stmt[1], None)
            si = _try_eval_static_int(stmt[2], env, sints, allow_eval=False)
            if si is not None:
                sints[stmt[1]] = si
            elif isinstance(stmt[2], list) and stmt[2][:1] in (["len"], ["domain"]) and v.kind == "int":
                sints[stmt[1]] = int(v.data[0, 0].item())
            else:
                sints.pop(stmt[1], None)
        else:
            last_sv = eval_expr(stmt, env, sints, None)
    assert last_sv is not None
    if dev_cache and isinstance(env, ChainMap):
        for k, sv in dev_cache.items():
            if k not in env.maps[0]:
                env.maps[0][k] = sv

    logits: torch.Tensor | None = None
    if last_sv.kind == "vec":
        logits = last_sv.as_float()
        preds_full = logits.argmax(dim=-1).to(torch.long)
    elif prog.out_kind == "real" or last_sv.kind == "real":
        preds_full = last_sv.as_float()
    elif last_sv.kind == "bool":
        preds_full = last_sv.data.to(torch.long)
    else:
        preds_full = last_sv.data.to(torch.long)
        if last_sv.is_none is not None and prog.none_class_index is not None:
            preds_full = torch.where(last_sv.is_none, torch.full_like(preds_full, prog.none_class_index), preds_full)

    if prog.readout == "last":
        preds = preds_full[:, -1]
        if logits is not None:
            logits = logits[:, -1, :]
    else:
        preds = preds_full

    return EvalResult(value=last_sv, preds=preds, logits=logits, env=env, has_holes=saw_hole)

