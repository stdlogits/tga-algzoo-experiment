"""Vectorized exact PyTorch symbolic reference evaluator for shrdlu v4."""

from __future__ import annotations

import math
from collections import ChainMap
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from typing import Any, Callable

import torch

from ..etaoin import asm
from ..models.tasks import _S3_TABLE
from .ast import (
    EvalResult,
    Program,
    StreamVal,
    T_BOOL,
    T_REAL,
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
    t_dict,
    t_int,
    t_vec,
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
    is_vec: bool | None = None,
) -> torch.Tensor:
    """Exact vectorized affine recurrence `s_t = dec_t * s_{t-1} + v_t` for `[B, T]`, `[B, T, L]`, or grid `[B, T, T[, L]]`."""
    is_vec_eff = (v_f.ndim > dec.ndim) if is_vec is None else is_vec
    if is_vec_eff and v_f.ndim == 4 and dec.ndim == 2:
        dec = dec.unsqueeze(2).expand(v_f.shape[0], v_f.shape[1], v_f.shape[2])
    elif (not is_vec_eff) and v_f.ndim == 3 and dec.ndim == 2:
        dec = dec.unsqueeze(2).expand(v_f.shape[0], v_f.shape[1], v_f.shape[2])
    if dec.ndim == 3:
        B_g, T_q, T_k = dec.shape
        if T_q == 0:
            return torch.empty_like(v_f)
        dec_2d = dec.permute(0, 2, 1).reshape(B_g * T_k, T_q)
        if is_vec_eff:
            L = v_f.shape[-1]
            v_2d = v_f.permute(0, 2, 1, 3).reshape(B_g * T_k, T_q, L)
            s0_2d = s0.reshape(B_g * T_k, L) if s0 is not None else None
            out_2d = _vectorized_affine_scan(dec_2d, v_2d, s0_2d, const_dec=const_dec, is_vec=True)
            return out_2d.reshape(B_g, T_k, T_q, L).permute(0, 2, 1, 3)
        v_2d = v_f.permute(0, 2, 1).reshape(B_g * T_k, T_q)
        s0_2d = s0.reshape(B_g * T_k) if s0 is not None else None
        out_2d = _vectorized_affine_scan(dec_2d, v_2d, s0_2d, const_dec=const_dec, is_vec=False)
        return out_2d.reshape(B_g, T_k, T_q).permute(0, 2, 1)
    B, T = dec.shape
    is_vec_b = is_vec_eff
    dtype = v_f.dtype
    dev = v_f.device
    if T == 0:
        return torch.empty_like(v_f)
    if T == 1:
        if s0 is None:
            return v_f.clone()
        d0 = dec[:, 0:1].unsqueeze(-1) if is_vec_b else dec[:, 0:1]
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
            out = torch.matmul(K, v_f) if is_vec_b else (v_f @ K.T)
            if s0 is not None:
                pows = torch.pow(
                    torch.tensor(c_val, dtype=dtype, device=dev),
                    torch.arange(1, T + 1, dtype=dtype, device=dev),
                )
                if is_vec_b:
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
        if is_vec_b:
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
    a = dec.unsqueeze(-1).clone() if is_vec_b else dec.clone()
    b = v_f.clone()
    if s0 is not None:
        b[:, 0] = b[:, 0] + (dec[:, 0:1] * s0 if is_vec_b else dec[:, 0] * s0)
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


def _get_pinned_dict_j(sv: StreamVal) -> int | None:
    return getattr(sv, "pinned_dict_j", None)


def _with_pinned_dict_j(sv: StreamVal, pinned_dict_j: int | None) -> StreamVal:
    if pinned_dict_j is not None:
        sv.pinned_dict_j = pinned_dict_j  # type: ignore[attr-defined]
    return sv


def _slice_stream_val(sv: StreamVal, eff_sl: Any) -> StreamVal:
    return _with_pinned_dict_j(
        StreamVal(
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
        ),
        _get_pinned_dict_j(sv),
    )


def _stream_val_to(sv: StreamVal, dev: torch.device) -> StreamVal:
    data = sv.data
    if dev.type == "mps" and data.dtype == torch.float64:
        data = data.to(torch.float32)
    return _with_pinned_dict_j(
        StreamVal(
            data=data.to(dev),
            kind=sv.kind,
            is_none=None if sv.is_none is None else sv.is_none.to(dev),
            domain=sv.domain,
            elem=sv.elem,
            dict_state=(
                sv.dict_state.to(dev)
                if isinstance(sv.dict_state, (_ScalarDictState, _ConditionalDictState))
                else sv.dict_state
            ),
            dict_val_kind=sv.dict_val_kind,
            dict_val_elem=sv.dict_val_elem,
            dict_val_len=sv.dict_val_len,
            dict_val_domain=sv.dict_val_domain,
            dict_mode=sv.dict_mode,
        ),
        _get_pinned_dict_j(sv),
    )

# --- Vectorized exact PyTorch symbolic evaluator -------------------------------------------------

@dataclass
class _GridDictHistory:
    """Grid `[B][T][T]` Python dict history for `scan-dict` fallback constructed inside `attend`."""

    history: list[list[list[dict[Any, tuple[torch.Tensor, torch.Tensor | None]]]]]

    def __getitem__(self, sl: Any) -> _GridDictHistory:
        return _GridDictHistory(self.history[sl])


@dataclass
class _ConditionalDictState:
    """Lazy conditional dict state for `(if cond dict1 dict2)`."""

    cond_mask: torch.Tensor   # [B, T] or [B, T, T] bool
    true_sv: StreamVal        # dict StreamVal
    false_sv: StreamVal       # dict StreamVal

    def __getitem__(self, sl: Any) -> _ConditionalDictState:
        return _ConditionalDictState(
            cond_mask=self.cond_mask[sl],
            true_sv=_slice_stream_val(self.true_sv, sl),
            false_sv=_slice_stream_val(self.false_sv, sl),
        )

    def to(self, dev: torch.device) -> _ConditionalDictState:
        return _ConditionalDictState(
            cond_mask=self.cond_mask.to(dev),
            true_sv=_stream_val_to(self.true_sv, dev),
            false_sv=_stream_val_to(self.false_sv, dev),
        )


@dataclass
class _ScalarDictState:
    """Compact tensor state for scalar-key `scan-dict` / `scan-dict~` streams."""

    dec: torch.Tensor               # [B, T] float64 (or eval dtype)
    key: torch.Tensor               # [B, T] int64
    key_none: torch.Tensor | None   # [B, T] bool or None
    val: torch.Tensor               # [B, T] or [B, T, L]
    val_none: torch.Tensor | None   # [B, T] or [B, T, L] bool or None
    mode: str                       # "overwrite" | "add" | "flip"
    val_is_vec: bool
    use_real: bool
    key_is_vec: bool = False
    _seg_cache: torch.Tensor | None = None
    _all_01_cache: bool | None = None
    _wmat_cache: torch.Tensor | None = None
    _log_cs_cache: torch.Tensor | None = None
    _neg_cnt_cache: torch.Tensor | None = None
    _has_neg_cache: bool | None = None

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
            key_is_vec=self.key_is_vec,
        )

    def to(self, dev: torch.device) -> _ScalarDictState:
        dec = self.dec.to(torch.float32) if (dev.type == "mps" and self.dec.dtype == torch.float64) else self.dec
        val = self.val.to(torch.float32) if (dev.type == "mps" and self.val.dtype == torch.float64) else self.val
        return _ScalarDictState(
            dec=dec.to(dev),
            key=self.key.to(dev),
            key_none=None if self.key_none is None else self.key_none.to(dev),
            val=val.to(dev),
            val_none=None if self.val_none is None else self.val_none.to(dev),
            mode=self.mode,
            val_is_vec=self.val_is_vec,
            use_real=self.use_real,
            key_is_vec=self.key_is_vec,
        )

    def _get_seg_and_flags(self) -> tuple[torch.Tensor, bool]:
        if self._seg_cache is None or self._all_01_cache is None:
            is_zero = self.dec == 0.0
            self._seg_cache = is_zero.to(torch.int64).cumsum(dim=1)
            self._all_01_cache = bool((is_zero | (self.dec == 1.0)).all().item())
        return self._seg_cache, self._all_01_cache

    def _get_log_decay(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self._log_cs_cache is None or self._has_neg_cache is None:
            d_eff = self.dec.clone()
            if d_eff.shape[1] > 0:
                d_eff[:, 0] = 1.0
            abs_d = d_eff.abs()
            min_eps = torch.finfo(d_eff.dtype).tiny
            log_d = torch.where(abs_d > 0.0, torch.log(abs_d.clamp(min=min_eps)), torch.zeros_like(abs_d))
            self._log_cs_cache = torch.cumsum(log_d, dim=1)
            has_neg = bool((d_eff < 0.0).any().item())
            self._has_neg_cache = has_neg
            self._neg_cnt_cache = (d_eff < 0.0).to(torch.int64).cumsum(dim=1) if has_neg else None
        return self._log_cs_cache, self._neg_cnt_cache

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
                min_eps = torch.finfo(dec_c.dtype).tiny
                log_d = torch.where(abs_d > 0.0, torch.log(abs_d.clamp(min=min_eps)), torch.zeros_like(abs_d))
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


def _encode_vec_keys_1d(w_k: torch.Tensor, q_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map `[Nw, L_k]` and `[Nq, L_k]` int64 keys to collision-free 1D int64 IDs."""
    Nw_ = int(w_k.shape[0])
    all_k = torch.cat([w_k, q_k], dim=0)
    N_tot, L_k = all_k.shape
    if N_tot == 0:
        empty = torch.empty((0,), dtype=torch.int64, device=all_k.device)
        return empty, empty
    if L_k == 1:
        return w_k[:, 0], q_k[:, 0]
    k_min = int(all_k.min().item())
    k_max = int(all_k.max().item())
    span = k_max - k_min + 1
    fits = span > 0
    prod = 1
    for _ in range(L_k):
        prod *= span
        if prod > (1 << 62):
            fits = False
            break
    if fits:
        ids = all_k[:, 0] - k_min
        for d in range(1, L_k):
            ids = ids * span + (all_k[:, d] - k_min)
        return ids[:Nw_], ids[Nw_:]
    perm = torch.arange(N_tot, dtype=torch.int64, device=all_k.device)
    for d in range(L_k - 1, -1, -1):
        perm = perm[torch.argsort(all_k[perm, d], stable=True)]
    sorted_k = all_k[perm]
    is_new = torch.zeros(N_tot, dtype=torch.bool, device=all_k.device)
    if N_tot > 1:
        is_new[1:] = (sorted_k[1:] != sorted_k[:-1]).any(dim=-1)
    ranks = is_new.to(torch.int64).cumsum(dim=0)
    ids = torch.empty(N_tot, dtype=torch.int64, device=all_k.device)
    ids[perm] = ranks
    return ids[:Nw_], ids[Nw_:]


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
    env: Mapping[str, StreamVal],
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
            out[k] = _slice_stream_val(sv, eff_sl)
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
    if dev.type == "mps" and dtype == torch.float64:
        dtype = torch.float32
    B, T = x.shape
    if T > prog.n:
        raise ValueError(f"input length {T} exceeds program n={prog.n}")

    def _mask_none(t: torch.Tensor, nm: torch.Tensor | None) -> torch.Tensor:
        if nm is None:
            return t
        return torch.where(nm, torch.zeros((), dtype=t.dtype, device=t.device), t)

    def _as_float(sv: StreamVal) -> torch.Tensor:
        t = sv.data.to(dtype)
        if sv.is_none is not None:
            t = torch.where(sv.is_none, torch.zeros((), dtype=dtype, device=t.device), t)
        return t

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
    base_pos_sv: StreamVal | None = base_env.get("pos")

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
                total_si = 0
                stack_si: list[Any] = [expr[2], expr[1]]
                while stack_si:
                    cur_si = stack_si.pop()
                    if isinstance(cur_si, list) and len(cur_si) == 3 and cur_si[0] == "+":
                        stack_si.append(cur_si[2])
                        stack_si.append(cur_si[1])
                    else:
                        v_si = _try_eval_static_int(cur_si, env, sints, allow_eval=allow_eval)
                        if v_si is None:
                            return None
                        total_si += v_si
                return total_si
            if h == "-" and len(expr) == 3:
                a = _try_eval_static_int(expr[1], env, sints, allow_eval=allow_eval)
                if a is None:
                    return None
                b = _try_eval_static_int(expr[2], env, sints, allow_eval=allow_eval)
                return None if b is None else a - b
            if h == "-" and len(expr) == 2:
                a = _try_eval_static_int(expr[1], env, sints, allow_eval=allow_eval)
                return None if a is None else -a
            if h == "*" and len(expr) == 3:
                a = _try_eval_static_int(expr[1], env, sints, allow_eval=allow_eval)
                if a is None:
                    return None
                b = _try_eval_static_int(expr[2], env, sints, allow_eval=allow_eval)
                return None if b is None else a * b
            if h == "div" and len(expr) == 3:
                a = _try_eval_static_int(expr[1], env, sints, allow_eval=allow_eval)
                if a is None:
                    return None
                b = _try_eval_static_int(expr[2], env, sints, allow_eval=allow_eval)
                return None if (b is None or b == 0) else a // b
            if h == "%" and len(expr) == 3:
                a = _try_eval_static_int(expr[1], env, sints, allow_eval=allow_eval)
                if a is None:
                    return None
                b = _try_eval_static_int(expr[2], env, sints, allow_eval=allow_eval)
                return None if (b is None or b == 0) else a % b
            if h == "max" and len(expr) == 3:
                a = _try_eval_static_int(expr[1], env, sints, allow_eval=allow_eval)
                if a is None:
                    return None
                b = _try_eval_static_int(expr[2], env, sints, allow_eval=allow_eval)
                return None if b is None else max(a, b)
            if h == "min" and len(expr) == 3:
                a = _try_eval_static_int(expr[1], env, sints, allow_eval=allow_eval)
                if a is None:
                    return None
                b = _try_eval_static_int(expr[2], env, sints, allow_eval=allow_eval)
                return None if b is None else min(a, b)
            if h == "len" and len(expr) == 2:
                inner = expr[1]
                if isinstance(inner, list) and inner:
                    if inner[0] == "vec":
                        return len(inner) - 1
                    if inner[0] == "vec-of" and len(inner) == 3 and isinstance(inner[1], list) and len(inner[1]) == 2:
                        return _try_eval_static_int(inner[1][1], env, sints, allow_eval=allow_eval)
                if isinstance(inner, str):
                    sv_c = env.get(inner)
                    if sv_c is not None:
                        if sv_c.kind == "vec":
                            return int(sv_c.data.shape[-1])
                        if allow_eval:
                            raise ValueError(f"(len ...) requires vec, got {sv_c.kind}")
                        return None
                if not allow_eval:
                    return None
                sv = eval_expr(inner, env, sints, None)
                if sv.kind != "vec":
                    raise ValueError(f"(len ...) requires vec, got {sv.kind}")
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

    def _try_eval_const_lit_ids(expr: Any, upper: int) -> list[int] | None:
        """Extract unique valid in-range integer IDs from literal `(vec ...)` in pure Python (zero GPU sync)."""
        if not (isinstance(expr, list) and expr and expr[0] == "vec"):
            return None
        uniq: list[int] = []
        seen: set[int] = set()
        for e in expr[1:]:
            if isinstance(e, list):
                return None
            if e is True or e == "#t":
                tid = 1
            elif e is False or e == "#f":
                tid = 0
            elif _is_neg_inf(e):
                continue
            elif isinstance(e, int) and not isinstance(e, bool):
                tid = e
            elif isinstance(e, float):
                if not math.isfinite(e):
                    continue
                r = round(e)
                if not math.isclose(e, r, rel_tol=1e-6, abs_tol=1e-7):
                    continue
                tid = int(r)
            elif asm.is_str_lit(e):
                tid = resolve_str_lit(e)
            elif _is_sym(e):
                if e == "'none":
                    continue
                if e in label_map:
                    tid = label_map[e]
                else:
                    return None
            else:
                return None
            if 0 <= tid < upper and tid not in seen:
                seen.add(tid)
                uniq.append(tid)
        return uniq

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
        stack: list[Any] = [expr]
        while stack:
            cur = stack.pop()
            if not isinstance(cur, list) or not cur:
                continue
            if cur[0] == "at" and len(cur) == 3 and cur[1] == jvar:
                return True
            if cur[0] in ("attend", "attend~") and len(cur) >= 2 and cur[1] == [jvar]:
                if len(cur) == 5:
                    stack.append(cur[4])
                continue
            stack.extend(cur[1:])
        return False

    def _collect_grid_vars(expr: Any, env: MutableMapping[str, StreamVal]) -> dict[str, StreamVal]:
        found: dict[str, StreamVal] = {}
        stack: list[Any] = [expr]
        while stack:
            e = stack.pop()
            if isinstance(e, str):
                sv_g = env.get(e)
                if sv_g is not None and isinstance(sv_g, StreamVal):
                    is_g = (sv_g.data.ndim == 4) if sv_g.kind == "vec" else (sv_g.data.ndim == 3)
                    if is_g:
                        found[e] = sv_g
                continue
            if isinstance(e, list) and e:
                stack.extend(e[1:])
        return found

    def _expand_to_grid(sv: StreamVal, side: str) -> StreamVal:
        """Lift `[B, T, ...]` to `[B, T, T, ...]` on query (`side='q'`) or key (`side='k'`)."""
        d = sv.data
        nm = sv.is_none
        dstate = sv.dict_state
        if sv.kind == "dict" and isinstance(dstate, _ConditionalDictState):
            cm = dstate.cond_mask
            if cm.ndim == 2:
                cm = cm.unsqueeze(2).expand(B, T, T) if side == "q" else cm.unsqueeze(1).expand(B, T, T)
            if side == "k":
                t_sv = _expand_to_grid(dstate.true_sv, "k")
                f_sv = _expand_to_grid(dstate.false_sv, "k")
            else:
                t_sv = dstate.true_sv
                f_sv = dstate.false_sv
            dstate = _ConditionalDictState(cond_mask=cm, true_sv=t_sv, false_sv=f_sv)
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
        return _with_pinned_dict_j(
            StreamVal(
                d,
                sv.kind,
                is_none=nm,
                domain=sv.domain,
                elem=sv.elem,
                dict_state=dstate,
                dict_val_kind=sv.dict_val_kind,
                dict_val_elem=sv.dict_val_elem,
                dict_val_len=sv.dict_val_len,
                dict_val_domain=sv.dict_val_domain,
                dict_mode=sv.dict_mode,
            ),
            _get_pinned_dict_j(sv),
        )

    def _pin_dict_at_j(sv: StreamVal, j_idx: int) -> StreamVal:
        """Pin a `[B, T]` dict StreamVal at position `j_idx` for nested `attend`."""
        d_j = sv.data[:, j_idx : j_idx + 1].expand(B, T, *sv.data.shape[2:])
        n_j = (
            None
            if sv.is_none is None
            else sv.is_none[:, j_idx : j_idx + 1].expand(B, T, *sv.is_none.shape[2:])
        )
        if isinstance(sv.dict_state, _ConditionalDictState):
            cd = sv.dict_state
            cm_j = cd.cond_mask[:, j_idx : j_idx + 1].expand(B, T)
            dstate: Any = _ConditionalDictState(
                cond_mask=cm_j,
                true_sv=_pin_dict_at_j(cd.true_sv, j_idx),
                false_sv=_pin_dict_at_j(cd.false_sv, j_idx),
            )
            eff_pin = None
        else:
            dstate = sv.dict_state
            eff_pin = _get_pinned_dict_j(sv) if _get_pinned_dict_j(sv) is not None else j_idx
        return _with_pinned_dict_j(
            StreamVal(
                d_j,
                sv.kind,
                is_none=n_j,
                domain=sv.domain,
                elem=sv.elem,
                dict_state=dstate,
                dict_val_kind=sv.dict_val_kind,
                dict_val_elem=sv.dict_val_elem,
                dict_val_len=sv.dict_val_len,
                dict_val_domain=sv.dict_val_domain,
                dict_mode=sv.dict_mode,
            ),
            eff_pin,
        )

    def _slice_grid_var_at_j(gsv: StreamVal, j_idx: int) -> StreamVal:
        """Slice a grid-lifted `[B, T, T, ...]` StreamVal at key index `j_idx` for inner `attend`."""
        if gsv.kind == "dict" and isinstance(gsv.dict_state, _ConditionalDictState):
            cd = gsv.dict_state
            cm_j = cd.cond_mask[:, :, j_idx] if cd.cond_mask.ndim == 3 else cd.cond_mask
            t_j = _slice_grid_var_at_j(cd.true_sv, j_idx)
            f_j = _slice_grid_var_at_j(cd.false_sv, j_idx)
            return StreamVal(
                torch.zeros((B, T), dtype=torch.long, device=dev),
                "dict",
                dict_state=_ConditionalDictState(cond_mask=cm_j, true_sv=t_j, false_sv=f_j),
                dict_val_kind=gsv.dict_val_kind,
                dict_val_elem=gsv.dict_val_elem,
                dict_val_len=gsv.dict_val_len,
                dict_val_domain=gsv.dict_val_domain,
                dict_mode=gsv.dict_mode,
            )
        if gsv.kind == "dict" and isinstance(gsv.dict_state, _ScalarDictState) and gsv.dict_state.dec.ndim == 3:
            st_g = gsv.dict_state
            st_j = _ScalarDictState(
                dec=st_g.dec[:, :, j_idx],
                key=(st_g.key[:, :, j_idx, :] if st_g.key_is_vec else st_g.key[:, :, j_idx]),
                key_none=None if st_g.key_none is None else st_g.key_none[:, :, j_idx],
                val=(st_g.val[:, :, j_idx, :] if st_g.val_is_vec else st_g.val[:, :, j_idx]),
                val_none=(
                    None
                    if st_g.val_none is None
                    else (st_g.val_none[:, :, j_idx, :] if st_g.val_is_vec else st_g.val_none[:, :, j_idx])
                ),
                mode=st_g.mode,
                val_is_vec=st_g.val_is_vec,
                use_real=st_g.use_real,
                key_is_vec=st_g.key_is_vec,
            )
            return StreamVal(
                torch.zeros((B, T), dtype=torch.long, device=dev),
                "dict",
                dict_state=st_j,
                dict_val_kind=gsv.dict_val_kind,
                dict_val_elem=gsv.dict_val_elem,
                dict_val_len=gsv.dict_val_len,
                dict_val_domain=gsv.dict_val_domain,
                dict_mode=gsv.dict_mode,
            )
        if gsv.kind == "dict" and isinstance(gsv.dict_state, _GridDictHistory):
            h_j = [[row[j_idx] for row in b_rows] for b_rows in gsv.dict_state.history]
            return StreamVal(
                torch.zeros((B, T), dtype=torch.long, device=dev),
                "dict",
                dict_state=h_j,
                dict_val_kind=gsv.dict_val_kind,
                dict_val_elem=gsv.dict_val_elem,
                dict_val_len=gsv.dict_val_len,
                dict_val_domain=gsv.dict_val_domain,
                dict_mode=gsv.dict_mode,
            )
        if gsv.kind == "dict" and gsv.data.ndim == 2:
            return gsv
        gd = gsv.data[:, :, j_idx, :] if gsv.kind == "vec" else gsv.data[:, :, j_idx]
        gn_m = (
            None
            if gsv.is_none is None
            else (
                gsv.is_none[:, :, j_idx, :]
                if gsv.kind == "vec"
                else gsv.is_none[:, :, j_idx]
            )
        )
        return _with_pinned_dict_j(
            StreamVal(
                gd,
                gsv.kind,
                is_none=gn_m,
                domain=gsv.domain,
                elem=gsv.elem,
                dict_state=gsv.dict_state,
                dict_val_kind=gsv.dict_val_kind,
                dict_val_elem=gsv.dict_val_elem,
                dict_val_len=gsv.dict_val_len,
                dict_val_domain=gsv.dict_val_domain,
                dict_mode=gsv.dict_mode,
            ),
            j_idx if (gsv.kind == "dict" and _get_pinned_dict_j(gsv) is None) else _get_pinned_dict_j(gsv),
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
            ad = _as_float(a) if "real" in (a.elem, b.elem) else a.data.to(torch.long)
            bd = _as_float(b) if "real" in (a.elem, b.elem) else b.data.to(torch.long)
            el = "real" if "real" in (a.elem, b.elem) else "int"
            nm = _combine_none(a.is_none, b.is_none, ad.shape, dev)
            return ad, bd, "vec", el, nm
        if a.kind == "vec" and b.kind != "vec":
            use_real = a.elem == "real" or b.kind == "real"
            ad = _as_float(a) if use_real else a.data.to(torch.long)
            bd = (_as_float(b) if use_real else b.data.to(torch.long)).unsqueeze(-1)
            bn = b.is_none.unsqueeze(-1) if b.is_none is not None else None
            nm = _combine_none(a.is_none, bn, ad.shape, dev)
            return ad, bd, "vec", ("real" if use_real else "int"), nm
        if b.kind == "vec" and a.kind != "vec":
            use_real = b.elem == "real" or a.kind == "real"
            bd = _as_float(b) if use_real else b.data.to(torch.long)
            ad = (_as_float(a) if use_real else a.data.to(torch.long)).unsqueeze(-1)
            an = a.is_none.unsqueeze(-1) if a.is_none is not None else None
            nm = _combine_none(an, b.is_none, bd.shape, dev)
            return ad, bd, "vec", ("real" if use_real else "int"), nm
        use_real = a.kind == "real" or b.kind == "real"
        ad = _as_float(a) if use_real else a.data.to(torch.long)
        bd = _as_float(b) if use_real else b.data.to(torch.long)
        nm = _combine_none(a.is_none, b.is_none, ad.shape, dev)
        return ad, bd, ("real" if use_real else "int"), None, nm

    def _eval_vec_of_fast(
        ivar: str, C: int, body: Any, env: MutableMapping[str, StreamVal], sints: dict[str, int], jvar: str | None
    ) -> StreamVal | None:
        """O(B*T) vectorized fast-paths for large-C `vec-of` (const-body, one-hot, sparse vote, and cumsum)."""
        # Fast path: `ivar` does not occur free in `body` -> evaluate once and return zero-copy `.expand` view!
        if not _mentions_any_var(body, {ivar}) and (hole_fn is None or not _mentions_any_var(body, {"?"})):
            v = eval_expr(body, env, sints, jvar)
            if v.kind in ("real", "int", "bool"):
                if v.kind == "real":
                    d = _as_float(v)
                    el = "real"
                elif v.kind == "int":
                    d = v.data.to(torch.long)
                    el = "int"
                else:
                    d = v.data.to(torch.bool)
                    el = "bool"
                nm = None if (el != "int" or v.is_none is None) else v.is_none.unsqueeze(-1).expand(*v.is_none.shape, C)
                return StreamVal(d.unsqueeze(-1).expand(*d.shape, C), "vec", is_none=nm, elem=el)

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
                        return StreamVal(torch.cumsum(_as_float(v_sv), dim=-1), "vec", elem="real")
                    nm = v_sv.is_none.to(torch.long).cumsum(dim=-1) > 0 if v_sv.is_none is not None else None
                    v_clean = _mask_none(v_sv.data.to(torch.long), v_sv.is_none)
                    return StreamVal(_mask_none(torch.cumsum(v_clean, dim=-1), nm), "vec", is_none=nm, elem="int")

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
                        tok_f = _as_float(tok)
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
                            tids_f = tids_raw.to(dtype)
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
                        tids_f = _as_float(tvec)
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
                    hi_s = float(hi_e) if use_real else int(hi_e)
                    lo_s = float(lo_e) if use_real else int(lo_e)
                    res = torch.full((*base_shape, C), lo_s, dtype=out_dt, device=dev)
                    if tids.numel() > 0 and C > 0:
                        res_2d = res.reshape(-1, C)
                        valid_2d = valid.reshape(-1, tids.shape[-1])
                        tids_2d = tids.reshape(-1, tids.shape[-1])
                        nz = torch.nonzero(valid_2d, as_tuple=False)
                        if nz.numel() > 0:
                            rows = nz[:, 0]
                            cols = tids_2d[rows, nz[:, 1]]
                            res_2d[rows, cols] = hi_s
                    return StreamVal(res, "vec", elem=out_el)
        return None

    def _mentions(expr: Any, var: str) -> bool:
        stack: list[Any] = [expr]
        while stack:
            cur = stack.pop()
            if cur == var:
                return True
            if isinstance(cur, list):
                stack.extend(cur)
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
                xd = _as_float(x_sv).unsqueeze(-1)
                vd = vals_1d.to(dtype)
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
        if v_sv.kind != "vec":
            raise ValueError(f"(in? ...) requires vec, got {v_sv.kind}")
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
            eq = torch.isclose(_as_float(x_sv).unsqueeze(-1), _as_float(v_sv), atol=1e-7, rtol=1e-6)
        else:
            eq = x_sv.data.to(torch.long).unsqueeze(-1) == v_sv.data.to(torch.long)
        if x_sv.is_none is not None or v_sv.is_none is not None:
            na = x_sv.is_none.unsqueeze(-1).expand_as(eq) if x_sv.is_none is not None else torch.zeros_like(eq)
            nb = v_sv.is_none.expand_as(eq) if v_sv.is_none is not None else torch.zeros_like(eq)
            eq = torch.where(na | nb, na & nb, eq)
        return StreamVal(eq.any(dim=-1), "bool")

    dev_cache: dict[str, StreamVal] = {}
    pinned_j: dict[str, int] = {}
    pinned_at_cache: dict[str, dict[int, StreamVal]] = {}

    def _mentions_any_var(e: Any, names: set[str] | frozenset[str], shadowed: frozenset[str] = frozenset()) -> bool:
        stack: list[tuple[Any, frozenset[str]]] = [(e, shadowed)]
        while stack:
            cur, sh = stack.pop()
            if isinstance(cur, str):
                if cur in names and cur not in sh:
                    return True
                continue
            if not isinstance(cur, list) or not cur:
                continue
            eh = cur[0]
            if eh == "at" and len(cur) == 3:
                if cur[1] in names and cur[1] not in sh:
                    return True
                stack.append((cur[2], sh))
                continue
            if eh in ("attend", "attend~") and len(cur) in (4, 5):
                sub_sh = sh | {cur[1][0]}
                stack.append((cur[2], sub_sh))
                stack.append((cur[3], sub_sh))
                if len(cur) == 5:
                    stack.append((cur[4], sh))
                continue
            if eh == "vec-of" and len(cur) == 3:
                stack.append((cur[1][1], sh))
                stack.append((cur[2], sh | {cur[1][0]}))
                continue
            if eh in ("let", "let*") and len(cur) >= 3:
                cur_sh = sh
                for b in cur[1]:
                    stack.append((b[1], cur_sh if eh == "let*" else sh))
                    cur_sh = cur_sh | {b[0]}
                for sub in cur[2:]:
                    stack.append((sub, cur_sh))
                continue
            if eh == "?":
                if "?" in names and "?" not in sh:
                    return True
                for sub in cur[1:]:
                    stack.append((sub, sh))
                continue
            for sub in cur[1:]:
                stack.append((sub, sh))
        return False

    def _collect_cacheable_at_subexprs(
        e: Any,
        target_j: str,
        grid_names: set[str],
        local_bound: frozenset[str] = frozenset(),
        inner_js: frozenset[str] = frozenset(),
        out: list[Any] | None = None,
    ) -> list[Any]:
        if out is None:
            out = []
        stack: list[tuple[Any, frozenset[str], frozenset[str]]] = [(e, local_bound, inner_js)]
        while stack:
            cur, lb, ijs = stack.pop()
            if not isinstance(cur, list) or not cur:
                continue
            eh = cur[0]
            if eh == "at" and len(cur) == 3:
                if cur[1] == target_j:
                    sub = cur[2]
                    blocked = lb | grid_names | ijs | {target_j}
                    if not _mentions_any_var(sub, blocked):
                        out.append(sub)
                else:
                    stack.append((cur[2], lb, ijs))
                continue
            if eh in ("attend", "attend~") and len(cur) in (4, 5):
                jn = cur[1][0]
                if len(cur) == 5:
                    stack.append((cur[4], lb, ijs))
                if jn != target_j:
                    sub_ijs = ijs | {jn}
                    stack.append((cur[3], lb, sub_ijs))
                    stack.append((cur[2], lb, sub_ijs))
                continue
            if eh == "vec-of" and len(cur) == 3:
                stack.append((cur[2], lb | {cur[1][0]}, ijs))
                stack.append((cur[1][1], lb, ijs))
                continue
            if eh in ("let", "let*") and len(cur) >= 3:
                cur_b = lb
                bind_items: list[tuple[Any, frozenset[str]]] = []
                for b in cur[1]:
                    bind_items.append((b[1], cur_b if eh == "let*" else lb))
                    cur_b = cur_b | {b[0]}
                for sub in reversed(cur[2:]):
                    stack.append((sub, cur_b, ijs))
                for b_rhs, b_lb in reversed(bind_items):
                    stack.append((b_rhs, b_lb, ijs))
                continue
            if eh == "?":
                for a in reversed(cur[1][1:]):
                    stack.append((a, lb, ijs))
                continue
            for sub in reversed(cur[1:]):
                stack.append((sub, lb, ijs))
        return out

    def _strip_at_jvar_if_i_independent(expr_in: Any, outer_jvar: str) -> Any | None:
        """If bidirectional inner `attend` has no `i`-dependent free refs, rewrite `(at outer_jvar s) -> s`.

        Returns the rewritten AST to evaluate once on `[B, T]` (O(B * T^2)), or `None` if `i`-dependent.
        """
        if not prog.bidirectional:
            return None
        if not (isinstance(expr_in, list) and len(expr_in) in (4, 5) and expr_in[0] in ("attend", "attend~")):
            return None
        if expr_in[1][0] == outer_jvar:
            return None

        _STATEFUL = frozenset({"scan", "scan~", "scan-dict", "scan-dict~", "scan-group", "prev", "?"})

        def _rewrite(
            e: Any,
            inner_js: frozenset[str],
            loop_vars: frozenset[str],
            let_vars: frozenset[str],
        ) -> tuple[bool, Any]:
            if (
                e is True
                or e is False
                or e in ("#t", "#f")
                or _is_neg_inf(e)
                or _is_num(e)
                or asm.is_str_lit(e)
                or _is_sym(e)
            ):
                return True, e
            if isinstance(e, str):
                if e in ("n", "out") or e in loop_vars or e in let_vars:
                    return True, e
                return False, None
            if not isinstance(e, list) or not e:
                return False, None
            eh = e[0]
            if eh == "at" and len(e) == 3:
                tj, sub = e[1], e[2]
                if tj == outer_jvar:
                    # `sub` is evaluated at `outer_jvar` (the new query axis); it must not reference
                    # inner attend handles, local let_vars bound inside `expr_in`, or nested `(at outer_jvar ...)`.
                    blocked = inner_js | let_vars
                    if _has_at(sub, outer_jvar) or (blocked and _mentions_any_var(sub, blocked)):
                        return False, None
                    return True, sub
                if tj in inner_js or tj in pinned_j:
                    # `sub` is evaluated at `tj`, NOT `outer_jvar`: cannot contain `(at outer_jvar ...)`
                    # or `let_vars` (whose axis changed from constant-in-i to varying-along-outer_jvar).
                    if _has_at(sub, outer_jvar) or (let_vars and _mentions_any_var(sub, let_vars)):
                        return False, None
                    return True, e
                return False, None
            if eh in _STATEFUL:
                return False, None
            if eh in ("attend", "attend~") and len(e) in (4, 5):
                jn = e[1][0]
                if jn == outer_jvar:
                    return False, None
                ok_s, ns = _rewrite(e[2], inner_js | {jn}, loop_vars, let_vars)
                if not ok_s:
                    return False, None
                ok_v, nv = _rewrite(e[3], inner_js | {jn}, loop_vars, let_vars)
                if not ok_v:
                    return False, None
                if len(e) == 5:
                    ok_d, nd = _rewrite(e[4], inner_js, loop_vars, let_vars)
                    if not ok_d:
                        return False, None
                    return True, [eh, e[1], ns, nv, nd]
                return True, [eh, e[1], ns, nv]
            if eh == "vec-of" and len(e) == 3:
                iv, bnd = e[1]
                ok_b, nbnd = _rewrite(bnd, inner_js, loop_vars, let_vars)
                if not ok_b:
                    return False, None
                ok_body, nbody = _rewrite(e[2], inner_js, loop_vars | {iv}, let_vars)
                if not ok_body:
                    return False, None
                return True, ["vec-of", [iv, nbnd], nbody]
            if eh in ("let", "let*") and len(e) >= 3:
                new_binds = []
                cur_let = let_vars
                for b in e[1]:
                    ok_r, nr = _rewrite(b[1], inner_js, loop_vars, cur_let if eh == "let*" else let_vars)
                    if not ok_r:
                        return False, None
                    new_binds.append([b[0], nr])
                    cur_let = cur_let | {b[0]}
                new_body = []
                for sub in e[2:]:
                    ok_sb, nsb = _rewrite(sub, inner_js, loop_vars, cur_let)
                    if not ok_sb:
                        return False, None
                    new_body.append(nsb)
                return True, [eh, new_binds, *new_body]
            if eh == "paired?" and len(e) == 5:
                ok3, n3 = _rewrite(e[3], inner_js, loop_vars, let_vars)
                if not ok3:
                    return False, None
                ok4, n4 = _rewrite(e[4], inner_js, loop_vars, let_vars)
                if not ok4:
                    return False, None
                return True, [eh, e[1], e[2], n3, n4]
            new_args = []
            for sub in e[1:]:
                ok_a, na = _rewrite(sub, inner_js, loop_vars, let_vars)
                if not ok_a:
                    return False, None
                new_args.append(na)
            return True, [eh, *new_args]

        ok, rewritten = _rewrite(expr_in, frozenset(), frozenset(), frozenset())
        return rewritten if ok else None

    def _is_cur_pos_ast(e: Any, env_cur: MutableMapping[str, StreamVal]) -> bool:
        if prog.ape and e == "pos":
            pos_sv = env_cur.get("pos")
            if pos_sv is None:
                return False
            if pos_sv is base_pos_sv:
                return True
            return (
                pos_sv.kind == "int"
                and pos_sv.is_none is None
                and pos_sv.data.ndim == 2
                and pos_sv.data.shape[1] == T
                and bool((pos_sv.data == torch.arange(T, device=dev, dtype=torch.long).unsqueeze(0)).all().item())
            )
        if isinstance(e, list) and e == ["cur-pos"]:
            return True
        if (not prog.ape) and e == ["-", ["scan", 1, 1], 1]:
            return True
        return False

    def _match_lookup_last_or_prev_same(
        expr_in: Any, jname: str, env_cur: MutableMapping[str, StreamVal]
    ) -> tuple[Any, Any, Any, bool] | None:
        """Match causal `lookup-last` or `prev-same` `attend` AST; return `(q_expr, k_expr, v_expr, strict_lt)`."""
        if not (isinstance(expr_in, list) and len(expr_in) in (4, 5) and expr_in[0] == "attend"):
            return None
        score_e, val_e = expr_in[2], expr_in[3]
        if not (isinstance(val_e, list) and len(val_e) == 3 and val_e[0] == "at" and val_e[1] == jname):
            return None
        v_in = val_e[2]
        if _has_at(v_in, jname) or _mentions_any_var(v_in, {jname}):
            return None
        if not (isinstance(score_e, list) and len(score_e) == 4 and score_e[0] == "if" and _is_neg_inf(score_e[3])):
            return None
        then_e = score_e[2]
        if isinstance(then_e, list) and len(then_e) == 2 and then_e[0] == "real":
            then_e = then_e[1]
        if not (
            isinstance(then_e, list)
            and len(then_e) == 3
            and then_e[0] == "at"
            and then_e[1] == jname
            and _is_cur_pos_ast(then_e[2], env_cur)
        ):
            return None

        def _extract_eq_qk(eq_e: Any) -> tuple[Any, Any] | None:
            if not (isinstance(eq_e, list) and len(eq_e) == 3 and eq_e[0] == "="):
                return None
            lhs, rhs = eq_e[1], eq_e[2]
            if isinstance(rhs, list) and len(rhs) == 3 and rhs[0] == "at" and rhs[1] == jname:
                q_e, k_e = lhs, rhs[2]
            elif isinstance(lhs, list) and len(lhs) == 3 and lhs[0] == "at" and lhs[1] == jname:
                q_e, k_e = rhs, lhs[2]
            else:
                return None
            if (
                _has_at(q_e, jname)
                or _mentions_any_var(q_e, {jname})
                or _has_at(k_e, jname)
                or _mentions_any_var(k_e, {jname})
            ):
                return None
            return q_e, k_e

        def _is_lt_j_pos(lt_e: Any) -> bool:
            return (
                isinstance(lt_e, list)
                and len(lt_e) == 3
                and lt_e[0] == "<"
                and isinstance(lt_e[1], list)
                and len(lt_e[1]) == 3
                and lt_e[1][0] == "at"
                and lt_e[1][1] == jname
                and _is_cur_pos_ast(lt_e[1][2], env_cur)
                and _is_cur_pos_ast(lt_e[2], env_cur)
            )

        cond_e = score_e[1]
        if not prog.bidirectional:
            qk = _extract_eq_qk(cond_e)
            if qk is not None:
                return qk[0], qk[1], v_in, False
        if isinstance(cond_e, list) and len(cond_e) == 3 and cond_e[0] == "and":
            if _is_lt_j_pos(cond_e[1]):
                qk = _extract_eq_qk(cond_e[2])
                if qk is not None:
                    return qk[0], qk[1], v_in, True
            if _is_lt_j_pos(cond_e[2]):
                qk = _extract_eq_qk(cond_e[1])
                if qk is not None:
                    return qk[0], qk[1], v_in, True
        return None

    def _eval_lookup_last_fast(
        q_sv: StreamVal,
        k_sv: StreamVal,
        v_sv: StreamVal,
        def_sv_ll: StreamVal,
        *,
        strict: bool,
    ) -> StreamVal:
        """Exact O(B * T log T) evaluator for causal `lookup-last` (`strict=False`) and `prev-same` (`strict=True`)."""
        v_is_vec = v_sv.kind == "vec"
        is_discrete = v_sv.kind in ("int", "bool") or (v_is_vec and v_sv.elem in ("int", "bool"))
        out_kind = "vec" if v_is_vec else (v_sv.kind if is_discrete else "real")
        out_elem = (v_sv.elem if is_discrete else "real") if v_is_vec else None
        out_dom = v_sv.domain if (is_discrete and not v_is_vec) else None
        out_dt = v_sv.data.dtype if is_discrete else dtype
        need_out_n = is_discrete and (v_sv.is_none is not None or def_sv_ll.is_none is not None)

        N = B * T
        b_grid = torch.arange(B, device=dev, dtype=torch.int64)[:, None].expand(B, T).reshape(-1)
        t_grid = torch.arange(T, device=dev, dtype=torch.int64)[None, :].expand(B, T).reshape(-1)
        k_none = (
            k_sv.is_none.to(device=dev, dtype=torch.bool).reshape(-1)
            if k_sv.is_none is not None
            else torch.zeros(N, dtype=torch.bool, device=dev)
        )
        q_none = (
            q_sv.is_none.to(device=dev, dtype=torch.bool).reshape(-1)
            if q_sv.is_none is not None
            else torch.zeros(N, dtype=torch.bool, device=dev)
        )
        w_grp = b_grid * 2 + k_none.to(torch.int64)
        q_grp = b_grid * 2 + q_none.to(torch.int64)
        zeros_n = torch.zeros(N, dtype=torch.int64, device=dev)
        wk = torch.where(k_none, zeros_n, k_sv.data.to(device=dev, dtype=torch.int64).reshape(-1))
        qk = torch.where(q_none, zeros_n, q_sv.data.to(device=dev, dtype=torch.int64).reshape(-1))

        all_t = torch.cat([t_grid, t_grid], dim=0)
        if strict:
            # Queries BEFORE writes at equal time `t` so only strictly earlier `j < t` match
            all_grp = torch.cat([q_grp, w_grp], dim=0)
            all_k = torch.cat([qk, wk], dim=0)
            o1 = torch.argsort(all_t, stable=True)
            o2 = torch.argsort(all_k[o1], stable=True)
            o12 = o1[o2]
            o3 = torch.argsort(all_grp[o12], stable=True)
            order = o12[o3]
            is_w = order >= N
            w_rank_all = is_w.to(torch.int64).cumsum(dim=0) - 1
            w_ord = order[is_w] - N
            q_ord = order[~is_w]
            q_last_w = w_rank_all[~is_w]
        else:
            # Writes BEFORE queries at equal time `t` so `j <= t` match
            all_grp = torch.cat([w_grp, q_grp], dim=0)
            all_k = torch.cat([wk, qk], dim=0)
            o1 = torch.argsort(all_t, stable=True)
            o2 = torch.argsort(all_k[o1], stable=True)
            o12 = o1[o2]
            o3 = torch.argsort(all_grp[o12], stable=True)
            order = o12[o3]
            is_w = order < N
            w_rank_all = is_w.to(torch.int64).cumsum(dim=0) - 1
            w_ord = order[is_w]
            q_ord = order[~is_w] - N
            q_last_w = w_rank_all[~is_w]

        safe_w = q_last_w.clamp(min=0)
        has_match = (
            (q_last_w >= 0)
            & (w_grp[w_ord[safe_w]] == q_grp[q_ord])
            & (wk[w_ord[safe_w]] == qk[q_ord])
        )

        out_d = def_sv_ll.data.to(device=dev, dtype=out_dt).clone()
        out_n = (
            (
                def_sv_ll.is_none.to(device=dev, dtype=torch.bool).clone()
                if def_sv_ll.is_none is not None
                else torch.zeros(out_d.shape, dtype=torch.bool, device=dev)
            )
            if need_out_n
            else None
        )
        h_idx = torch.nonzero(has_match, as_tuple=False).squeeze(-1)
        if h_idx.numel() > 0:
            hq = q_ord[h_idx]
            hw = w_ord[safe_w[h_idx]]
            qb = b_grid[hq]
            qt = t_grid[hq]
            ws = t_grid[hw]
            out_d[qb, qt] = v_sv.data[qb, ws].to(device=dev, dtype=out_dt)
            if out_n is not None:
                if v_sv.is_none is not None:
                    out_n[qb, qt] = v_sv.is_none[qb, ws].to(device=dev, dtype=torch.bool)
                else:
                    out_n[qb, qt] = False
        return StreamVal(out_d, out_kind, is_none=out_n, domain=out_dom, elem=out_elem)

    def eval_expr(expr: Any, env: MutableMapping[str, StreamVal], sints: dict[str, int], jvar: str | None) -> StreamVal:
        nonlocal B, dev_cache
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
                            if v.data.numel() > 0:
                                sints[nm] = int(v.data[0, 0].item())
                            elif getattr(v, "_static_int", None) is not None:
                                sints[nm] = int(v._static_int)  # type: ignore[attr-defined]
                            elif v.domain is not None:
                                sints[nm] = int(v.domain)
                            else:
                                sints.pop(nm, None)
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
                            if v.data.numel() > 0:
                                sints[nm] = int(v.data[0, 0].item())
                            elif getattr(v, "_static_int", None) is not None:
                                sints[nm] = int(v._static_int)  # type: ignore[attr-defined]
                            elif v.domain is not None:
                                sints[nm] = int(v.domain)
                            else:
                                sints.pop(nm, None)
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
            if tp == "int":
                return default_for("int")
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
                n_len = len(inner) - 1
            else:
                sv = eval_expr(inner, env, sints, jvar)
                if sv.kind != "vec":
                    raise ValueError(f"(len ...) requires vec, got {sv.kind}")
                n_len = int(sv.data.shape[-1])
            out_sv = make_const_scalar(n_len, "int")
            out_sv._static_int = n_len  # type: ignore[attr-defined]
            return out_sv

        if h == "domain":
            sv = eval_expr(expr[1], env, sints, jvar)
            if sv.domain is None:
                raise ValueError(f"(domain ...) called on stream without static domain: {expr[1]!r}")
            dom_val = int(sv.domain)
            out_sv = make_const_scalar(dom_val, "int")
            out_sv._static_int = dom_val  # type: ignore[attr-defined]
            return out_sv

        if h == "real":
            sv = eval_expr(expr[1], env, sints, jvar)
            if sv.kind == "vec":
                return StreamVal(_as_float(sv), "vec", is_none=sv.is_none, elem="real")
            return StreamVal(_as_float(sv), "real", is_none=sv.is_none)

        if h == "int":
            sv = eval_expr(expr[1], env, sints, jvar)
            if sv.kind == "int":
                return sv
            if sv.kind == "bool":
                return StreamVal(sv.data.to(torch.long), "int", domain=2)
            return StreamVal(_mask_none(torch.round(_as_float(sv)).to(torch.long), sv.is_none), "int", is_none=sv.is_none, domain=sv.domain)

        # Scope form `(at j expr)`
        if h == "at":
            target_j = expr[1]
            if target_j in pinned_j:
                j_idx = pinned_j[target_j]
                ac = pinned_at_cache.get(target_j)
                inner = ac.get(id(expr[2])) if ac is not None else None
                if inner is None:
                    inner = eval_expr(expr[2], env, sints, None)
                if inner.kind == "dict":
                    return _pin_dict_at_j(inner, j_idx)
                d_j = inner.data[:, j_idx : j_idx + 1].expand(B, T, *inner.data.shape[2:])
                n_j = (
                    None
                    if inner.is_none is None
                    else inner.is_none[:, j_idx : j_idx + 1].expand(B, T, *inner.is_none.shape[2:])
                )
                return _with_pinned_dict_j(
                    StreamVal(
                        d_j,
                        inner.kind,
                        is_none=n_j,
                        domain=inner.domain,
                        elem=inner.elem,
                        dict_state=inner.dict_state,
                        dict_val_kind=inner.dict_val_kind,
                        dict_val_elem=inner.dict_val_elem,
                        dict_val_len=inner.dict_val_len,
                        dict_val_domain=inner.dict_val_domain,
                        dict_mode=inner.dict_mode,
                    ),
                    _get_pinned_dict_j(inner),
                )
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
            if jvar is not None:
                src, pad_sv = _align_grid(src, pad_sv, True)
            out_d = pad_sv.data.to(src.data.dtype).clone()
            if k < T:
                out_d[:, k:] = src.data[:, : T - k]
            out_n = None
            if src.is_none is not None or pad_sv.is_none is not None:
                out_n = (
                    pad_sv.is_none.clone()
                    if pad_sv.is_none is not None
                    else torch.zeros(out_d.shape, dtype=torch.bool, device=dev)
                )
                if k < T:
                    out_n[:, k:] = src.is_none[:, : T - k] if src.is_none is not None else False
            if src.kind == "vec":
                return StreamVal(out_d, "vec", is_none=out_n, elem=src.elem)
            return StreamVal(out_d, src.kind, is_none=out_n, domain=src.domain)

        # Causal scans (vectorized: cumsum / Toeplitz GEMM / segmented cumsum / Hillis-Steele)
        if h in ("scan", "scan~"):
            const_dec = float(expr[1]) if _is_num(expr[1]) else None
            dec_sv = eval_expr(expr[1], env, sints, jvar)
            val = eval_expr(expr[2], env, sints, jvar)
            init_sv = eval_expr(expr[3], env, sints, jvar) if len(expr) == 4 else None
            if jvar is not None:
                dec_sv, val = _align_grid(dec_sv, val, True)
                if init_sv is not None:
                    dec_sv, init_sv = _align_grid(dec_sv, init_sv, True)
                    val, init_sv = _align_grid(val, init_sv, True)
            dec = _as_float(dec_sv)
            is_vec = val.kind == "vec"
            v_f = _as_float(val)
            dec_cls = _classify_scan_dict_decay(
                expr[1],
                dec_sv.kind,
                lambda e: _eval_pure_const_int(e, const_sints),
                var_classes=dec_classes,
            )
            dec_is_unit_int = (h == "scan") and (dec_sv.kind in ("int", "bool")) and (dec_cls != "real")
            if is_vec:
                s0 = None
                if init_sv is not None and T > 0:
                    init_f = _as_float(init_sv)
                    if init_sv.kind == "vec":
                        s0 = init_f[:, 0]
                    else:
                        s0 = init_f[:, 0].unsqueeze(-1).expand(*v_f[:, 0].shape)
                out = _vectorized_affine_scan(dec, v_f, s0, const_dec=const_dec, is_vec=True)
                init_is_int = init_sv is None or (
                    init_sv.kind in ("int", "bool") or (init_sv.kind == "vec" and init_sv.elem in ("int", "bool"))
                )
                if dec_is_unit_int and val.elem in ("int", "bool") and init_is_int:
                    return StreamVal(torch.round(out).to(torch.long), "vec", elem="int")
                return StreamVal(out, "vec", elem="real")
            s0 = _as_float(init_sv)[:, 0] if (init_sv is not None and T > 0) else None
            out = _vectorized_affine_scan(dec, v_f, s0, const_dec=const_dec, is_vec=False)
            if (
                dec_is_unit_int
                and val.kind in ("int", "bool")
                and (init_sv is None or init_sv.kind in ("int", "bool"))
            ):
                return StreamVal(torch.round(out).to(torch.long), "int")
            return StreamVal(out, "real")

        if h in ("scan-dict", "scan-dict~"):
            dec_sv = eval_expr(expr[1], env, sints, jvar)
            dec = _as_float(dec_sv)
            key_sv = eval_expr(expr[2], env, sints, jvar)
            val_sv = eval_expr(expr[3], env, sints, jvar)
            mode = expr[4].lstrip("'") if len(expr) == 5 else "overwrite"
            val_is_vec = val_sv.kind == "vec"
            key_is_vec = key_sv.kind == "vec"
            sd_is_grid = (
                (dec_sv.data.ndim == 3)
                or (key_sv.data.ndim == (4 if key_is_vec else 3))
                or (val_sv.data.ndim == (4 if val_is_vec else 3))
            )
            if sd_is_grid:
                if dec_sv.data.ndim != 3:
                    dec_sv = _expand_to_grid(dec_sv, "q")
                if key_sv.data.ndim != (4 if key_is_vec else 3):
                    key_sv = _expand_to_grid(key_sv, "q")
                if val_sv.data.ndim != (4 if val_is_vec else 3):
                    val_sv = _expand_to_grid(val_sv, "q")
                dec = _as_float(dec_sv)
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
                v_t = _as_float(val_sv)
            elif promote_bool_to_int and (val_sv.kind == "bool" or (val_is_vec and val_sv.elem == "bool")):
                v_t = val_sv.data.to(torch.long)
            else:
                v_t = val_sv.data
            out_v_dom = (
                None
                if (use_real or mode == "add" or (promote_bool_to_int and val_sv.kind == "bool"))
                else val_sv.domain
            )

            # Fast vectorized O(B * T log T) tensor path for scalar keys & fixed-length int/bool vector keys (L_k <= 8)
            can_tensor_dict = (val_sv.kind != "dict") and (
                (not key_is_vec) or (key_sv.elem in ("int", "bool") and int(key_sv.data.shape[-1]) <= 8)
            )
            if can_tensor_dict:
                if key_is_vec:
                    k_long = key_sv.data.to(device=dev, dtype=torch.long)
                    kn_t = (
                        None
                        if key_sv.is_none is None
                        else key_sv.is_none.to(device=dev, dtype=torch.bool).any(dim=-1)
                    )
                    if kn_t is not None and k_long.shape[-1] > 0:
                        k_long = torch.where(kn_t.unsqueeze(-1), torch.zeros((), dtype=torch.long, device=dev), k_long)
                else:
                    k_long = key_sv.data.to(device=dev, dtype=torch.long)
                    kn_t = None if key_sv.is_none is None else key_sv.is_none.to(device=dev, dtype=torch.bool)
                vn_t = (
                    None
                    if (val_sv.is_none is None or use_real)
                    else val_sv.is_none.to(device=dev, dtype=torch.bool)
                )
                v_store = _mask_none(v_t.to(device=dev), vn_t)
                dict_state_obj: Any = _ScalarDictState(
                    dec=dec.to(device=dev),
                    key=k_long,
                    key_none=kn_t,
                    val=v_store,
                    val_none=vn_t,
                    mode=mode,
                    val_is_vec=val_is_vec,
                    use_real=use_real,
                    key_is_vec=key_is_vec,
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

            # Composite-key fallback: store per-(b, t) (or per-(b, t, j) when grid) snapshots in Python dicts
            k_cpu = key_sv.data.detach().cpu().tolist()
            kn_cpu = key_sv.is_none.detach().cpu().tolist() if key_sv.is_none is not None else None
            d_cpu = dec.detach().cpu().tolist()
            v_cpu = v_t.detach().cpu()
            vn_t_cpu = (
                val_sv.is_none.detach().cpu().to(torch.bool)
                if (val_sv.is_none is not None and not use_real)
                else None
            )

            def _step_py_dict_state(
                state: dict[Any, tuple[torch.Tensor, torch.Tensor | None]],
                dt_v: float,
                k_item: Any,
                kn_item: Any,
                vt: torch.Tensor,
                vn: torch.Tensor | None,
            ) -> dict[Any, tuple[torch.Tensor, torch.Tensor | None]]:
                if dt_v == 0.0:
                    state = {}
                elif dt_v != 1.0:
                    scale: float | int = int(dt_v) if (not use_real and dt_v == -1.0) else dt_v
                    state = {kk: (vv * scale, vnm) for kk, (vv, vnm) in state.items()}
                skip = False
                if key_is_vec:
                    if kn_item is not None and any(kn_item):
                        skip = True
                    ktup: Any = tuple(int(z) for z in k_item)
                else:
                    if kn_item is not None and kn_item:
                        skip = True
                    ktup = int(k_item)
                if not skip:
                    if mode == "overwrite":
                        if (not val_is_vec) and vn is not None and bool(vn.item()):
                            state.pop(ktup, None)
                        else:
                            state[ktup] = (vt.clone(), vn.clone() if (val_is_vec and vn is not None) else None)
                    elif mode == "add":
                        if ktup in state:
                            prev_v, prev_n = state[ktup]
                            if prev_n is not None and vn is not None:
                                new_n = (prev_n | vn).clone()
                            elif prev_n is not None:
                                new_n = prev_n.clone()
                            elif vn is not None:
                                new_n = vn.clone()
                            else:
                                new_n = None
                            state[ktup] = (prev_v + vt, new_n)
                        else:
                            state[ktup] = (vt.clone(), vn.clone() if vn is not None else None)
                    elif mode == "flip":
                        prev_pair = state.get(ktup)
                        if prev_pair is None:
                            state[ktup] = (2.0 * vt, None)
                        else:
                            state[ktup] = (2.0 * vt - prev_pair[0], None)
                return state

            if sd_is_grid:
                history_grid: list[list[list[dict[Any, tuple[torch.Tensor, torch.Tensor | None]]]]] = []
                for b in range(B):
                    row_grid: list[list[dict[Any, tuple[torch.Tensor, torch.Tensor | None]]]] = [
                        [{} for _ in range(T)] for _ in range(T)
                    ]
                    for j_idx in range(T):
                        state_j: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] = {}
                        for t in range(T):
                            state_j = _step_py_dict_state(
                                state_j,
                                float(d_cpu[b][t][j_idx]),
                                k_cpu[b][t][j_idx],
                                kn_cpu[b][t][j_idx] if kn_cpu is not None else None,
                                v_cpu[b, t, j_idx],
                                vn_t_cpu[b, t, j_idx] if vn_t_cpu is not None else None,
                            )
                            row_grid[t][j_idx] = dict(state_j)
                    history_grid.append(row_grid)
                return StreamVal(
                    torch.zeros((B, T), dtype=torch.long, device=dev),
                    "dict",
                    dict_state=_GridDictHistory(history_grid),
                    dict_val_kind=out_v_kind,
                    dict_val_elem=out_v_elem,
                    dict_val_len=val_len,
                    dict_val_domain=out_v_dom,
                    dict_mode=mode,
                )

            history: list[list[dict[Any, tuple[torch.Tensor, torch.Tensor | None]]]] = []
            for b in range(B):
                state: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] = {}
                row_hist: list[dict[Any, tuple[torch.Tensor, torch.Tensor | None]]] = []
                for t in range(T):
                    state = _step_py_dict_state(
                        state,
                        float(d_cpu[b][t]),
                        k_cpu[b][t],
                        kn_cpu[b][t] if kn_cpu is not None else None,
                        v_cpu[b, t],
                        vn_t_cpu[b, t] if vn_t_cpu is not None else None,
                    )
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
            elem_sv = eval_expr(expr[2], env, sints, jvar)
            init_sv = eval_expr(expr[3], env, sints, jvar) if len(expr) == 4 else None
            if jvar is not None and init_sv is not None:
                elem_sv, init_sv = _align_grid(elem_sv, init_sv, True)
            elem = _mask_none(elem_sv.data.to(torch.long), elem_sv.is_none)
            if elem.ndim == 3:
                B_g, T_q, T_k = elem.shape
                if init_sv is not None and T_q > 0:
                    init_v = _mask_none(
                        init_sv.data[:, 0].to(torch.long),
                        None if init_sv.is_none is None else init_sv.is_none[:, 0],
                    )
                else:
                    init_v = torch.zeros((B_g, T_k), dtype=torch.long, device=dev)
                if grp == "s3-mul":
                    out = _assoc_group_scan(
                        s3_tab, elem.permute(0, 2, 1).reshape(B_g * T_k, T_q), init_v.reshape(B_g * T_k), 6
                    ).reshape(B_g, T_k, T_q).permute(0, 2, 1)
                    return StreamVal(out, "int", domain=6)
                if grp == "d4-mul":
                    out = _assoc_group_scan(
                        d4_tab, elem.permute(0, 2, 1).reshape(B_g * T_k, T_q), init_v.reshape(B_g * T_k), 8
                    ).reshape(B_g, T_k, T_q).permute(0, 2, 1)
                    return StreamVal(out, "int", domain=8)
                if isinstance(grp, list) and len(grp) == 2 and grp[0] == "mod+":
                    p = _eval_static_int(grp[1], env, sints)
                    if T_q == 0:
                        return StreamVal(torch.empty((B_g, 0, T_k), dtype=torch.long, device=dev), "int", domain=p)
                    out = torch.remainder(
                        torch.cumsum(torch.remainder(elem, p), dim=1) + torch.remainder(init_v, p).unsqueeze(1),
                        p,
                    )
                    return StreamVal(out, "int", domain=p)
                raise ValueError(f"unknown scan-group {grp!r}")
            if init_sv is not None and T > 0:
                init_v = _mask_none(
                    init_sv.data[:, 0].to(torch.long),
                    None if init_sv.is_none is None else init_sv.is_none[:, 0],
                )
            else:
                init_v = torch.zeros((B,), dtype=torch.long, device=dev)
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
            if jvar is not None:
                grid_vars = _collect_grid_vars(expr, env)
                if _has_at(expr, jvar) or grid_vars:
                    if T == 0:
                        sv0 = eval_expr(expr, env, sints, None)
                        empty_shape = (B, 0, 0, sv0.data.shape[-1]) if sv0.kind == "vec" else (B, 0, 0)
                        return StreamVal(
                            torch.empty(empty_shape, dtype=sv0.data.dtype, device=dev),
                            sv0.kind,
                            is_none=(
                                torch.empty(empty_shape, dtype=torch.bool, device=dev)
                                if sv0.is_none is not None
                                else None
                            ),
                            domain=sv0.domain,
                            elem=sv0.elem,
                        )
                    # O(B * T^2) fast-path: bidirectional inner `attend` with no `i`-dependent free refs
                    if not grid_vars:
                        rewritten = _strip_at_jvar_if_i_independent(expr, jvar)
                        if rewritten is not None:
                            inner_res = eval_expr(rewritten, env, sints, None)
                            return _expand_to_grid(inner_res, "k")

                    top_map_a: dict[str, StreamVal] = env.maps[0] if isinstance(env, ChainMap) else env  # type: ignore[assignment]
                    saved_gv = {gn: top_map_a.get(gn, _MISSING) for gn in grid_vars}
                    prev_pj = pinned_j.get(jvar, _MISSING)
                    prev_ac = pinned_at_cache.get(jvar, _MISSING)
                    # Pre-evaluate invariant `(at jvar subexpr)` subexpressions once before the `T` loop
                    pre_at: dict[int, StreamVal] = {}
                    for sub_at in _collect_cacheable_at_subexprs(expr, jvar, set(grid_vars.keys())):
                        sid = id(sub_at)
                        if sid not in pre_at:
                            pre_at[sid] = eval_expr(sub_at, env, sints, None)
                    pinned_at_cache[jvar] = pre_at
                    slices: list[StreamVal] = []
                    try:
                        for j_idx in range(T):
                            pinned_j[jvar] = j_idx
                            for gn, gsv in grid_vars.items():
                                top_map_a[gn] = _slice_grid_var_at_j(gsv, j_idx)
                            slices.append(eval_expr(expr, env, sints, None))
                    finally:
                        if prev_pj is _MISSING:
                            pinned_j.pop(jvar, None)
                        else:
                            pinned_j[jvar] = prev_pj
                        if prev_ac is _MISSING:
                            pinned_at_cache.pop(jvar, None)
                        else:
                            pinned_at_cache[jvar] = prev_ac
                        for gn, old_v in saved_gv.items():
                            if old_v is _MISSING:
                                top_map_a.pop(gn, None)
                            else:
                                top_map_a[gn] = old_v
                    stacked_d = torch.stack([s.data for s in slices], dim=2)
                    if any(s.is_none is not None for s in slices):
                        stacked_n = torch.stack(
                            [
                                s.is_none if s.is_none is not None else torch.zeros_like(s.data, dtype=torch.bool)
                                for s in slices
                            ],
                            dim=2,
                        )
                    else:
                        stacked_n = None
                    s0_r = slices[0]
                    return StreamVal(stacked_d, s0_r.kind, is_none=stacked_n, domain=s0_r.domain, elem=s0_r.elem)

            jname = expr[1][0]

            # O(B * T log T) fast path for standard causal `lookup-last` / `prev-same` patterns
            if h == "attend" and jvar is None and not pinned_j and B > 0 and T > 0 and B * T * T > 500_000:
                ll_match = _match_lookup_last_or_prev_same(expr, jname, env)
                if ll_match is not None:
                    q_in, k_in, v_in, strict_lt = ll_match
                    q_sv = eval_expr(q_in, env, sints, None)
                    k_sv = eval_expr(k_in, env, sints, None)
                    if q_sv.kind in ("int", "bool") and k_sv.kind in ("int", "bool"):
                        v_sv = eval_expr(v_in, env, sints, None)
                        if v_sv.kind != "dict":
                            def_sv_ll = (
                                eval_expr(expr[4], env, sints, None)
                                if len(expr) == 5
                                else default_for(
                                    v_sv.kind,
                                    elem=v_sv.elem,
                                    length=(int(v_sv.data.shape[-1]) if v_sv.kind == "vec" else None),
                                    domain=v_sv.domain,
                                )
                            )
                            return _eval_lookup_last_fast(q_sv, k_sv, v_sv, def_sv_ll, strict=strict_lt)

            # Pre-chunk along batch `B` BEFORE evaluating `[B, T, T]` score/val grids or `[B, T, V]` value tensors
            if jvar is None and not pinned_j and B > 1 and T > 0:
                eff_out_est = max(1, int(prog.out or eff_vocab or 1))
                v_est = 1
                w_stack: list[Any] = [expr[3]]
                while w_stack:
                    cur_w = w_stack.pop()
                    if isinstance(cur_w, str):
                        sv_w = env.get(cur_w)
                        if sv_w is not None and sv_w.kind == "vec":
                            v_est = max(v_est, int(sv_w.data.shape[-1]))
                    elif isinstance(cur_w, list) and cur_w:
                        wh = cur_w[0]
                        if wh == "vec-of" and len(cur_w) == 3 and isinstance(cur_w[1], list) and len(cur_w[1]) == 2:
                            c_try = _try_eval_static_int(cur_w[1][1], env, sints, allow_eval=False)
                            v_est = max(v_est, c_try if (c_try is not None and c_try > 0) else eff_out_est)
                            w_stack.append(cur_w[2])
                        elif wh == "vec":
                            v_est = max(v_est, len(cur_w) - 1)
                        elif wh in ("one-hot", "vote", "hist"):
                            v_est = max(v_est, eff_out_est)
                        else:
                            for sub_w in cur_w[1:]:
                                if isinstance(sub_w, (list, str)):
                                    w_stack.append(sub_w)
                cost_per_b = T * max(T, v_est)
                if B * cost_per_b > 8_000_000:
                    b_step_pre = max(1, 8_000_000 // max(1, cost_per_b))
                    if b_step_pre < B:
                        full_B = B
                        saved_dc = dev_cache
                        chunk_res: list[StreamVal] = []
                        try:
                            for bs in range(0, full_B, b_step_pre):
                                be = min(full_B, bs + b_step_pre)
                                B = be - bs
                                dev_cache = {}
                                sub_env = slice_env(env, bs, be)
                                chunk_res.append(eval_expr(expr, sub_env, sints, None))
                        finally:
                            B = full_B
                            dev_cache = saved_dc
                        r0 = chunk_res[0]
                        out_d_pre = torch.cat([r.data for r in chunk_res], dim=0)
                        out_n_pre = (
                            torch.cat(
                                [
                                    r.is_none if r.is_none is not None else torch.zeros_like(r.data, dtype=torch.bool)
                                    for r in chunk_res
                                ],
                                dim=0,
                            )
                            if any(r.is_none is not None for r in chunk_res)
                            else None
                        )
                        return StreamVal(out_d_pre, r0.kind, is_none=out_n_pre, domain=r0.domain, elem=r0.elem)

            # Pop `jname` from `pinned_j` (and cache) so an inner `(attend (j) ...)` is never hijacked by an outer `pinned_j["j"]`
            prev_pj_inner = pinned_j.pop(jname, _MISSING)
            prev_ac_inner = pinned_at_cache.pop(jname, _MISSING)
            try:
                sc_sv = eval_expr(expr[2], env, sints, jname)
                val_sv = eval_expr(expr[3], env, sints, jname)
            finally:
                if prev_pj_inner is not _MISSING:
                    pinned_j[jname] = prev_pj_inner
                if prev_ac_inner is not _MISSING:
                    pinned_at_cache[jname] = prev_ac_inner
            def_sv = eval_expr(expr[4], env, sints, jvar) if len(expr) == 5 else None

            sc_raw = _as_float(sc_sv)
            v_is_vec = val_sv.kind == "vec"
            L_val = int(val_sv.data.shape[-1]) if v_is_vec else 0
            v_raw = val_sv.data
            vn_raw = val_sv.is_none
            v_is_grid = (v_raw.ndim == 4) if v_is_vec else (v_raw.ndim == 3)

            if def_sv is None:
                def_sv = default_for(
                    val_sv.kind,
                    elem=val_sv.elem,
                    length=(L_val if v_is_vec else None),
                    domain=val_sv.domain,
                )

            is_discrete = (h == "attend") and (
                val_sv.kind in ("int", "bool") or (v_is_vec and val_sv.elem in ("int", "bool"))
            )
            need_out_n = is_discrete and (vn_raw is not None or def_sv.is_none is not None)
            out_kind = "vec" if v_is_vec else (val_sv.kind if is_discrete else "real")
            out_elem = (val_sv.elem if is_discrete else "real") if v_is_vec else None
            out_dom = val_sv.domain if (is_discrete and not v_is_vec) else None
            out_dt = v_raw.dtype if is_discrete else dtype
            v_key_only = (
                v_is_vec
                and v_is_grid
                and (T > 0)
                and (v_raw.stride(1) == 0)
                and (vn_raw is None or vn_raw.stride(1) == 0)
                and (is_discrete or (not v_raw.is_floating_point()) or bool(torch.isfinite(v_raw[:, 0, :, :]).all()))
            )

            def _eval_attend_chunk(
                bs: int, be: int, ts: int, te: int
            ) -> tuple[torch.Tensor, torch.Tensor | None]:
                Bc = be - bs
                Tc = te - ts
                if sc_raw.ndim == 2:
                    sc_c = sc_raw[bs:be, ts:te].unsqueeze(2).expand(Bc, Tc, T)
                else:
                    sc_c = sc_raw[bs:be, ts:te, :]
                if not prog.bidirectional:
                    q_i = torch.arange(ts, te, device=dev)[:, None]
                    k_i = torch.arange(T, device=dev)[None, :]
                    sc_c = sc_c.masked_fill((k_i > q_i).unsqueeze(0), float("-inf"))
                valid_c = torch.isfinite(sc_c)
                has_any_c = valid_c.any(dim=-1)  # [Bc, Tc]

                def_d_c = def_sv.data[bs:be, ts:te]
                def_n_c = None if def_sv.is_none is None else def_sv.is_none[bs:be, ts:te]

                if v_key_only:
                    v_k = v_raw[bs:be, 0, :, :]  # [Bc, T, L_val]
                    vn_k = None if vn_raw is None else vn_raw[bs:be, 0, :, :]
                    if h == "attend~":
                        safe_sc = torch.where(has_any_c.unsqueeze(-1), sc_c, torch.zeros((), dtype=dtype, device=dev))
                        w = torch.softmax(safe_sc, dim=-1) * valid_c.to(dtype)
                        vf_k = _mask_none(v_k.to(dtype), vn_k)
                        df_c = _mask_none(def_d_c.to(dtype), def_n_c)
                        od = torch.bmm(w, vf_k)
                        return torch.where(has_any_c.unsqueeze(-1), od, df_c), None

                    max_sc = torch.where(has_any_c, sc_c.max(dim=-1).values, torch.zeros((Bc, Tc), dtype=dtype, device=dev))
                    is_win = valid_c & (sc_c >= max_sc.unsqueeze(-1) - 1e-9)

                    if is_discrete:
                        j_star = is_win.to(torch.long).argmax(dim=-1)  # [Bc, Tc]
                        idx_k = j_star.unsqueeze(-1).expand(Bc, Tc, L_val)
                        picked = v_k.gather(1, idx_k)
                        od = torch.where(has_any_c.unsqueeze(-1), picked, def_d_c.to(picked.dtype))
                        on = None
                        if need_out_n:
                            pn = vn_k.gather(1, idx_k) if vn_k is not None else torch.zeros_like(od, dtype=torch.bool)
                            dn = def_n_c if def_n_c is not None else torch.zeros_like(od, dtype=torch.bool)
                            on = torch.where(has_any_c.unsqueeze(-1), pn, dn)
                            od = _mask_none(od, on)
                        return od, on

                    cnt = is_win.to(dtype).sum(dim=-1, keepdim=True).clamp(min=1.0)
                    w = is_win.to(dtype) / cnt
                    vf_k = _mask_none(v_k.to(dtype), vn_k)
                    df_c = _mask_none(def_d_c.to(dtype), def_n_c)
                    od = torch.bmm(w, vf_k)
                    return torch.where(has_any_c.unsqueeze(-1), od, df_c), None

                if v_is_vec:
                    if v_is_grid:
                        v_c = v_raw[bs:be, ts:te, :, :]
                        vn_c = None if vn_raw is None else vn_raw[bs:be, ts:te, :, :]
                    else:
                        v_c = v_raw[bs:be, ts:te, :].unsqueeze(2).expand(Bc, Tc, T, L_val)
                        vn_c = None if vn_raw is None else vn_raw[bs:be, ts:te, :].unsqueeze(2).expand(Bc, Tc, T, L_val)
                else:
                    if v_is_grid:
                        v_c = v_raw[bs:be, ts:te, :]
                        vn_c = None if vn_raw is None else vn_raw[bs:be, ts:te, :]
                    else:
                        v_c = v_raw[bs:be, ts:te].unsqueeze(2).expand(Bc, Tc, T)
                        vn_c = None if vn_raw is None else vn_raw[bs:be, ts:te].unsqueeze(2).expand(Bc, Tc, T)

                if h == "attend~":
                    safe_sc = torch.where(has_any_c.unsqueeze(-1), sc_c, torch.zeros((), dtype=dtype, device=dev))
                    w = torch.softmax(safe_sc, dim=-1) * valid_c.to(dtype)
                    vf_c = _mask_none(v_c.to(dtype), vn_c)
                    df_c = _mask_none(def_d_c.to(dtype), def_n_c)
                    if v_is_vec:
                        od = torch.where(valid_c.unsqueeze(-1), w.unsqueeze(-1) * vf_c, torch.zeros((), dtype=dtype, device=dev)).sum(dim=2)
                        return torch.where(has_any_c.unsqueeze(-1), od, df_c), None
                    od = torch.where(valid_c, w * vf_c, torch.zeros((), dtype=dtype, device=dev)).sum(dim=2)
                    return torch.where(has_any_c, od, df_c), None

                max_sc = torch.where(has_any_c, sc_c.max(dim=-1).values, torch.zeros((Bc, Tc), dtype=dtype, device=dev))
                is_win = valid_c & (sc_c >= max_sc.unsqueeze(-1) - 1e-9)

                if is_discrete:
                    j_star = is_win.to(torch.long).argmax(dim=-1)  # [Bc, Tc]
                    if v_is_vec:
                        idx = j_star.unsqueeze(-1).unsqueeze(-1).expand(Bc, Tc, 1, L_val)
                        picked = v_c.gather(2, idx).squeeze(2)
                        od = torch.where(has_any_c.unsqueeze(-1), picked, def_d_c.to(picked.dtype))
                        on = None
                        if need_out_n:
                            pn = vn_c.gather(2, idx).squeeze(2) if vn_c is not None else torch.zeros_like(od, dtype=torch.bool)
                            dn = def_n_c if def_n_c is not None else torch.zeros_like(od, dtype=torch.bool)
                            on = torch.where(has_any_c.unsqueeze(-1), pn, dn)
                            od = _mask_none(od, on)
                        return od, on
                    idx = j_star.unsqueeze(-1)
                    picked = v_c.gather(2, idx).squeeze(2)
                    od = torch.where(has_any_c, picked, def_d_c.to(picked.dtype))
                    on = None
                    if need_out_n:
                        pn = vn_c.gather(2, idx).squeeze(2) if vn_c is not None else torch.zeros((Bc, Tc), dtype=torch.bool, device=dev)
                        dn = def_n_c if def_n_c is not None else torch.zeros((Bc, Tc), dtype=torch.bool, device=dev)
                        on = torch.where(has_any_c, pn, dn)
                        od = _mask_none(od, on)
                    return od, on

                cnt = is_win.to(dtype).sum(dim=-1, keepdim=True).clamp(min=1.0)
                w = is_win.to(dtype) / cnt
                vf_c = _mask_none(v_c.to(dtype), vn_c)
                df_c = _mask_none(def_d_c.to(dtype), def_n_c)
                if v_is_vec:
                    od = torch.where(is_win.unsqueeze(-1), w.unsqueeze(-1) * vf_c, torch.zeros((), dtype=dtype, device=dev)).sum(dim=2)
                    return torch.where(has_any_c.unsqueeze(-1), od, df_c), None
                od = torch.where(is_win, w * vf_c, torch.zeros((), dtype=dtype, device=dev)).sum(dim=2)
                return torch.where(has_any_c, od, df_c), None

            # Chunk along `B` (and `T_q` when `T >= 1024`) dividing `b_step` by `L_eff` so large `V` never explodes memory
            L_eff = max(1, L_val) if v_is_vec else 1
            need_chunk = (
                B > 0
                and T > 0
                and (
                    (B * T * T > 8_000_000 or B * T * L_eff > 32_000_000)
                    if v_key_only
                    else (B * T * T * L_eff > 8_000_000)
                )
            )
            if need_chunk:
                out_shape = (B, T, L_val) if v_is_vec else (B, T)
                out_d = torch.empty(out_shape, dtype=out_dt, device=dev)
                out_n = torch.empty(out_shape, dtype=torch.bool, device=dev) if need_out_n else None
                if v_key_only:
                    b_step = max(1, min(8_000_000 // max(1, T * T), 32_000_000 // max(1, T * L_eff)))
                    t_step = T
                    if T >= 1024 or b_step * T * T > 8_000_000:
                        t_step = max(1, 8_000_000 // max(1, b_step * T))
                        if T >= 1024:
                            t_step = min(t_step, 512)
                else:
                    b_step = max(1, 8_000_000 // max(1, T * T * L_eff))
                    t_step = T
                    if T >= 1024 or b_step * T * T * L_eff > 8_000_000:
                        t_step = max(1, 8_000_000 // max(1, b_step * T * L_eff))
                        if T >= 1024:
                            t_step = min(t_step, 512)
                for bs in range(0, B, b_step):
                    be = min(B, bs + b_step)
                    for ts in range(0, T, t_step):
                        te = min(T, ts + t_step)
                        od_c, on_c = _eval_attend_chunk(bs, be, ts, te)
                        out_d[bs:be, ts:te] = od_c
                        if out_n is not None and on_c is not None:
                            out_n[bs:be, ts:te] = on_c
                return StreamVal(out_d, out_kind, is_none=out_n, domain=out_dom, elem=out_elem)

            out_d, out_n = _eval_attend_chunk(0, B, 0, T)
            return StreamVal(out_d, out_kind, is_none=out_n, domain=out_dom, elem=out_elem)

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
                stacked = torch.stack([_as_float(it) for it in items], dim=-1)
                return StreamVal(stacked, "vec", elem=el)
            if "int" in kinds:
                el = "int"
                stacked = torch.stack([_mask_none(it.data.to(torch.long), it.is_none) for it in items], dim=-1)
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
                tc_z = _TypeChecker(expanded, vocab_size=eff_vocab)
                tc_env: dict[str, Any] = {}
                for k_e, sv_e in env.items():
                    if sv_e.kind == "vec":
                        tc_env[k_e] = t_vec(int(sv_e.data.shape[-1]), sv_e.elem or "real")
                    elif sv_e.kind == "dict":
                        dv_t = (
                            t_vec(sv_e.dict_val_len, sv_e.dict_val_elem or "real")
                            if sv_e.dict_val_kind == "vec"
                            else (
                                t_int(sv_e.dict_val_domain)
                                if sv_e.dict_val_kind == "int"
                                else (T_BOOL if sv_e.dict_val_kind == "bool" else T_REAL)
                            )
                        )
                        tc_env[k_e] = t_dict(val_type=dv_t, mode=sv_e.dict_mode or "overwrite")
                    elif sv_e.kind == "int":
                        tc_env[k_e] = t_int(sv_e.domain)
                    elif sv_e.kind == "bool":
                        tc_env[k_e] = T_BOOL
                    else:
                        tc_env[k_e] = T_REAL
                tc_env[ivar] = t_int(0)
                tc_sints = dict(sints)
                tc_sints[ivar] = 0
                bt_z = tc_z.infer(body, tc_env, tc_sints, ({jvar} if jvar is not None else set()), False)
                if bt_z.kind == "int":
                    return StreamVal(torch.zeros((B, T, 0), dtype=torch.long, device=dev), "vec", elem="int")
                if bt_z.kind == "bool":
                    return StreamVal(torch.zeros((B, T, 0), dtype=torch.bool, device=dev), "vec", elem="bool")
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
                return StreamVal(torch.stack([_as_float(it) for it in items], dim=-1), "vec", elem="real")
            if "int" in kinds:
                nm = (
                    torch.stack(
                        [it.is_none if it.is_none is not None else torch.zeros_like(it.data, dtype=torch.bool) for it in items],
                        dim=-1,
                    )
                    if any(it.is_none is not None for it in items)
                    else None
                )
                return StreamVal(
                    torch.stack([_mask_none(it.data.to(torch.long), it.is_none) for it in items], dim=-1),
                    "vec",
                    is_none=nm,
                    elem="int",
                )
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
                picked = _mask_none(picked, nm)
                return StreamVal(picked, cont.elem or "real", is_none=nm)

            if cont.kind == "dict":
                raw_def_sv = eval_expr(expr[3], env, sints, jvar) if len(expr) == 4 else None

                def _eval_dict_ref(cont_d: StreamVal, key_d: StreamVal) -> StreamVal:
                    if isinstance(cont_d.dict_state, _ConditionalDictState):
                        cd = cont_d.dict_state
                        rt = _eval_dict_ref(cd.true_sv, key_d)
                        rf = _eval_dict_ref(cd.false_sv, key_d)
                        cm = cd.cond_mask
                        rt_g = (rt.data.ndim == 4) if rt.kind == "vec" else (rt.data.ndim == 3)
                        rf_g = (rf.data.ndim == 4) if rf.kind == "vec" else (rf.data.ndim == 3)
                        cm_g = cm.ndim == 3
                        if rt_g or rf_g or cm_g:
                            if not cm_g:
                                cm = cm.unsqueeze(2).expand(B, T, T)
                            if not rt_g:
                                rt = _expand_to_grid(rt, "q")
                            if not rf_g:
                                rf = _expand_to_grid(rf, "q")
                        if rt.kind == "vec" and rf.kind == "vec":
                            u_real = "real" in (rt.elem, rf.elem)
                            u_int = (not u_real) and ("int" in (rt.elem, rf.elem))
                            o_elem = "real" if u_real else ("int" if u_int else (rt.elem or rf.elem or "bool"))
                            ad = _as_float(rt) if u_real else (rt.data.to(torch.long) if u_int else rt.data.to(torch.bool))
                            bd = _as_float(rf) if u_real else (rf.data.to(torch.long) if u_int else rf.data.to(torch.bool))
                            od = torch.where(cm.unsqueeze(-1), ad, bd)
                            on = None
                            if rt.is_none is not None or rf.is_none is not None:
                                an = rt.is_none if rt.is_none is not None else torch.zeros_like(od, dtype=torch.bool)
                                bn = rf.is_none if rf.is_none is not None else torch.zeros_like(od, dtype=torch.bool)
                                on = torch.where(cm.unsqueeze(-1), an, bn)
                            return StreamVal(od, "vec", is_none=on, elem=o_elem)
                        if rt.kind == "bool" and rf.kind == "bool":
                            return StreamVal(torch.where(cm, rt.data.to(torch.bool), rf.data.to(torch.bool)), "bool")
                        if rt.kind == "real" or rf.kind == "real":
                            od = torch.where(cm, _as_float(rt), _as_float(rf))
                            on = None
                            if rt.is_none is not None or rf.is_none is not None:
                                an = rt.is_none if rt.is_none is not None else torch.zeros_like(cm)
                                bn = rf.is_none if rf.is_none is not None else torch.zeros_like(cm)
                                on = torch.where(cm, an, bn)
                            return StreamVal(od, "real", is_none=on)
                        od = torch.where(cm, rt.data.to(torch.long), rf.data.to(torch.long))
                        on = None
                        if rt.is_none is not None or rf.is_none is not None:
                            an = rt.is_none if rt.is_none is not None else torch.zeros_like(cm)
                            bn = rf.is_none if rf.is_none is not None else torch.zeros_like(cm)
                            on = torch.where(cm, an, bn)
                        dom = (
                            max(rt.domain, rf.domain)
                            if (rt.domain is not None and rf.domain is not None)
                            else (rt.domain or rf.domain)
                        )
                        return StreamVal(od, "int", is_none=on, domain=dom)

                    vkind = cont_d.dict_val_kind or "real"
                    velem = cont_d.dict_val_elem
                    vlen = cont_d.dict_val_len
                    vdom = cont_d.dict_val_domain
                    mode = cont_d.dict_mode or "overwrite"
                    def_sv = (
                        raw_def_sv
                        if (raw_def_sv is not None and mode == "overwrite")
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

                    k_is_vec = key_d.kind == "vec"
                    key_is_grid = (key_d.data.ndim == 4) if k_is_vec else (key_d.data.ndim == 3)
                    pinned_j_d = _get_pinned_dict_j(cont_d)
                    st_is_grid = (
                        (isinstance(cont_d.dict_state, _ScalarDictState) and cont_d.dict_state.dec.ndim == 3)
                        or isinstance(cont_d.dict_state, _GridDictHistory)
                    )
                    dict_on_j = (cont_d.data.ndim == 3) and (pinned_j_d is None) and (not st_is_grid)
                    def_is_grid = (def_sv.data.ndim == 4) if (vkind == "vec") else (def_sv.data.ndim == 3)
                    out_is_grid = key_is_grid or dict_on_j or def_is_grid or st_is_grid
                    if out_is_grid:
                        if not key_is_grid:
                            key_d = _expand_to_grid(key_d, "q")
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

                    if isinstance(cont_d.dict_state, _ScalarDictState):
                        st = cont_d.dict_state
                        st_is_vec_key = st.key_is_vec
                        v_none = None if st.val_none is None else st.val_none.to(device=dev, dtype=torch.bool)
                        out_d = def_data.clone()
                        out_n = (
                            def_none.clone()
                            if def_none is not None
                            else (
                                torch.zeros_like(out_d, dtype=torch.bool)
                                if (vkind == "int" or (want_int and v_none is not None))
                                else None
                            )
                        )
                        if B == 0 or T == 0 or st_is_vec_key != k_is_vec:
                            return StreamVal(out_d, vkind, is_none=out_n, domain=vdom, elem=velem)

                        B_eff = B
                        eff_grid = out_is_grid
                        q_data_use = key_d.data
                        q_none_use = key_d.is_none
                        if st_is_grid:
                            # Flatten `(B, T_q, T_k, ...)` -> `(B * T_k, T_q, ...)` to run the exact O(B*T^2 log T) path
                            B_eff = B * T
                            eff_grid = False
                            st = _ScalarDictState(
                                dec=st.dec.permute(0, 2, 1).reshape(B_eff, T),
                                key=(
                                    st.key.permute(0, 2, 1, 3).reshape(B_eff, T, st.key.shape[-1])
                                    if st_is_vec_key
                                    else st.key.permute(0, 2, 1).reshape(B_eff, T)
                                ),
                                key_none=(
                                    None if st.key_none is None else st.key_none.permute(0, 2, 1).reshape(B_eff, T)
                                ),
                                val=(
                                    st.val.permute(0, 2, 1, 3).reshape(B_eff, T, st.val.shape[-1])
                                    if st.val_is_vec
                                    else st.val.permute(0, 2, 1).reshape(B_eff, T)
                                ),
                                val_none=(
                                    None
                                    if v_none is None
                                    else (
                                        v_none.permute(0, 2, 1, 3).reshape(B_eff, T, v_none.shape[-1])
                                        if st.val_is_vec
                                        else v_none.permute(0, 2, 1).reshape(B_eff, T)
                                    )
                                ),
                                mode=st.mode,
                                val_is_vec=st.val_is_vec,
                                use_real=st.use_real,
                                key_is_vec=st_is_vec_key,
                            )
                            v_none = st.val_none
                            q_data_use = (
                                key_d.data.permute(0, 2, 1, 3).reshape(B_eff, T, key_d.data.shape[-1])
                                if k_is_vec
                                else key_d.data.permute(0, 2, 1).reshape(B_eff, T)
                            )
                            q_none_use = (
                                None
                                if key_d.is_none is None
                                else (
                                    key_d.is_none.permute(0, 2, 1, 3).reshape(B_eff, T, key_d.is_none.shape[-1])
                                    if k_is_vec
                                    else key_d.is_none.permute(0, 2, 1).reshape(B_eff, T)
                                )
                            )
                            out_d = (
                                out_d.permute(0, 2, 1, 3).reshape(B_eff, T, out_d.shape[-1]).contiguous()
                                if vkind == "vec"
                                else out_d.permute(0, 2, 1).reshape(B_eff, T).contiguous()
                            )
                            if out_n is not None:
                                out_n = (
                                    out_n.permute(0, 2, 1, 3).reshape(B_eff, T, out_n.shape[-1]).contiguous()
                                    if vkind == "vec"
                                    else out_n.permute(0, 2, 1).reshape(B_eff, T).contiguous()
                                )

                        def _finish_sd(od_r: torch.Tensor, on_r: torch.Tensor | None) -> StreamVal:
                            if st_is_grid:
                                if vkind == "vec":
                                    od_r = od_r.reshape(B, T, T, od_r.shape[-1]).permute(0, 2, 1, 3).contiguous()
                                    if on_r is not None:
                                        on_r = on_r.reshape(B, T, T, on_r.shape[-1]).permute(0, 2, 1, 3).contiguous()
                                else:
                                    od_r = od_r.reshape(B, T, T).permute(0, 2, 1).contiguous()
                                    if on_r is not None:
                                        on_r = on_r.reshape(B, T, T).permute(0, 2, 1).contiguous()
                            return StreamVal(od_r, vkind, is_none=on_r, domain=vdom, elem=velem)

                        if st_is_vec_key:
                            L_k = int(st.key.shape[-1])
                            if int(q_data_use.shape[-1]) != L_k:
                                return _finish_sd(out_d, out_n)
                            q_valid = (
                                None
                                if q_none_use is None
                                else (~q_none_use.to(device=dev, dtype=torch.bool).any(dim=-1))
                            )
                            k_valid = None if st.key_none is None else (~st.key_none.to(device=dev, dtype=torch.bool))
                            if L_k == 0:
                                k_long = torch.zeros((B_eff, T), dtype=torch.long, device=dev)
                                q_long = torch.zeros(q_data_use.shape[:-1], dtype=torch.long, device=dev)
                            else:
                                k_raw = st.key if st.key.device == dev else st.key.to(dev)
                                q_raw = q_data_use.to(device=dev, dtype=torch.long)
                                if q_valid is not None:
                                    q_raw = torch.where(q_valid.unsqueeze(-1), q_raw, torch.zeros((), dtype=torch.long, device=dev))
                                k_ids, q_ids = _encode_vec_keys_1d(k_raw.reshape(-1, L_k), q_raw.reshape(-1, L_k))
                                k_long = k_ids.reshape(B_eff, T)
                                q_long = q_ids.reshape(q_data_use.shape[:-1])
                        else:
                            q_long = q_data_use.to(device=dev, dtype=torch.long)
                            q_valid = None if q_none_use is None else (~q_none_use.to(device=dev, dtype=torch.bool))
                            k_long = st.key if st.key.device == dev else st.key.to(dev)
                            k_valid = None if st.key_none is None else (~st.key_none.to(device=dev, dtype=torch.bool))
                        v_t = st.val if st.val.device == dev else st.val.to(dev)

                        seg, all_01 = st._get_seg_and_flags()
                        if seg.device != dev:
                            seg = seg.to(dev)
                        t_idx = torch.arange(T, device=dev)
                        calc_dt = st.dec.dtype

                        if eff_grid:
                            causal = (t_idx[:, None] >= t_idx[None, :]).unsqueeze(0)
                            s_rank = (t_idx + 1).view(1, 1, T)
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
                                if pinned_j_d is not None:
                                    bv_1d = (t_idx <= pinned_j_d).unsqueeze(0) & (
                                        seg_c[:, pinned_j_d : pinned_j_d + 1] == seg_c
                                    )
                                    if k_valid is not None:
                                        bv_1d = bv_1d & k_valid[bs:be]
                                    base_valid = bv_1d[:, None, :]
                                else:
                                    base_valid = causal & (seg_c[:, :, None] == seg_c[:, None, :])
                                    if k_valid is not None:
                                        base_valid = base_valid & k_valid[bs:be, None, :]
                                W_c = None if all_01 else st._get_wmat(bs, be)
                                if W_c is not None and W_c.device != dev:
                                    W_c = W_c.to(dev)
                                W_snap = None if (W_c is None or pinned_j_d is None) else W_c[:, pinned_j_d, :]
                                j_step = max(1, 4_000_000 // max(1, Bc * T * T))
                                for js in range(0, T, j_step):
                                    je = min(T, js + j_step)
                                    Jc = je - js
                                    qc_j = q_work[bs:be, :, js:je]
                                    match = (kc[:, None, None, :] == qc_j[:, :, :, None]) & base_valid[:, :, None, :]
                                    if qv_work is not None:
                                        match = match & qv_work[bs:be, :, js:je, None]
                                    has_match = match.any(dim=-1)
                                    if dev.type == "cpu" and not bool(has_match.any().item()):
                                        continue

                                    if st.mode == "overwrite":
                                        last_s = (match.to(torch.int64) * s_rank.unsqueeze(2)).argmax(dim=-1)
                                        b_idx = torch.arange(Bc, device=dev)[:, None, None].expand(Bc, T, Jc)
                                        if v_none is not None and not st.val_is_vec:
                                            hit = has_match & (~v_none[bs:be][b_idx, last_s])
                                        else:
                                            hit = has_match
                                        gathered = vc[b_idx, last_s]
                                        if W_c is not None:
                                            if W_snap is not None:
                                                fac = W_snap[b_idx, last_s]
                                            else:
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
                                            if st.val_is_vec and v_none is not None:
                                                gn_v = v_none[bs:be][b_idx, last_s]
                                                on_work[bs:be, :, js:je] = torch.where(hit_m, gn_v, on_work[bs:be, :, js:je])
                                            else:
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
                                            w_src = W_snap[:, None, None, :] if W_snap is not None else W_c[:, :, None, :]
                                            w = torch.where(match, w_src, torch.zeros((), dtype=calc_dt, device=dev))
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
                                            if v_none is not None:
                                                if st.val_is_vec:
                                                    any_n = (
                                                        torch.bmm(
                                                            match.to(torch.float32).reshape(Bc, T * Jc, T),
                                                            v_none[bs:be].to(torch.float32),
                                                        ).reshape(Bc, T, Jc, vc.shape[-1])
                                                        > 0
                                                    )
                                                else:
                                                    any_n = (match & v_none[bs:be, None, None, :]).any(dim=-1)
                                                on_work[bs:be, :, js:je] = torch.where(hit_m, any_n, on_work[bs:be, :, js:je])
                                            else:
                                                on_work[bs:be, :, js:je] = torch.where(hit_m, False, on_work[bs:be, :, js:je])
                                    elif st.mode == "flip":
                                        after_cnt = match.to(torch.int64).flip(-1).cumsum(-1).flip(-1) - 1
                                        sign = torch.where((after_cnt & 1) == 0, 2.0, -2.0).to(calc_dt)
                                        if all_01:
                                            w = torch.where(match, sign, torch.zeros((), dtype=calc_dt, device=dev))
                                        else:
                                            assert W_c is not None
                                            w_src = W_snap[:, None, None, :] if W_snap is not None else W_c[:, :, None, :]
                                            w = torch.where(
                                                match, w_src * sign, torch.zeros((), dtype=calc_dt, device=dev)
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

                        # Exact O(B_eff * T log T) key-sorted + segmented Hillis-Steele affine scan for [B_eff, T] queries
                        b_grid = torch.arange(B_eff, device=dev, dtype=torch.int64)[:, None].expand(B_eff, T)
                        t_grid = t_idx.to(torch.int64)[None, :].expand(B_eff, T)

                        if k_valid is not None:
                            w_flat = torch.nonzero(k_valid.reshape(-1), as_tuple=False).squeeze(-1)
                            Nw = int(w_flat.shape[0])
                            if Nw == 0:
                                return _finish_sd(out_d, out_n)
                            wb = b_grid.reshape(-1)[w_flat]
                            ws = t_grid.reshape(-1)[w_flat]
                            wseg = seg.reshape(-1)[w_flat]
                            wk = k_long.reshape(-1)[w_flat]
                        else:
                            Nw = B_eff * T
                            wb = b_grid.reshape(-1)
                            ws = t_grid.reshape(-1)
                            wseg = seg.reshape(-1)
                            wk = k_long.reshape(-1)

                        q_tq_grid = (
                            torch.full((B_eff, T), pinned_j_d, dtype=torch.int64, device=dev)
                            if pinned_j_d is not None
                            else t_grid
                        )
                        q_seg_grid = seg[:, pinned_j_d : pinned_j_d + 1].expand(B_eff, T) if pinned_j_d is not None else seg
                        if q_valid is not None:
                            q_flat = torch.nonzero(q_valid.reshape(-1), as_tuple=False).squeeze(-1)
                            Nq = int(q_flat.shape[0])
                            if Nq == 0:
                                return _finish_sd(out_d, out_n)
                            qb = b_grid.reshape(-1)[q_flat]
                            qt = t_grid.reshape(-1)[q_flat]
                            qt_q = q_tq_grid.reshape(-1)[q_flat]
                            qseg = q_seg_grid.reshape(-1)[q_flat]
                            qk = q_long.reshape(-1)[q_flat]
                        else:
                            Nq = B_eff * T
                            qb = b_grid.reshape(-1)
                            qt = t_grid.reshape(-1)
                            qt_q = q_tq_grid.reshape(-1)
                            qseg = q_seg_grid.reshape(-1)
                            qk = q_long.reshape(-1)

                        w_bs = wb * (T + 1) + wseg
                        q_bs = qb * (T + 1) + qseg
                        all_bs = torch.cat([w_bs, q_bs], dim=0)
                        all_k = torch.cat([wk, qk], dim=0)
                        all_t = torch.cat([ws, qt_q], dim=0)
                        o1 = torch.argsort(all_t, stable=True)
                        o2 = torch.argsort(all_k[o1], stable=True)
                        o12 = o1[o2]
                        o3 = torch.argsort(all_bs[o12], stable=True)
                        order = o12[o3]

                        is_w = order < Nw
                        w_rank_all = is_w.to(torch.int64).cumsum(dim=0) - 1
                        w_ord = order[is_w]
                        q_mask_ord = ~is_w
                        q_ord = order[q_mask_ord] - Nw
                        q_last_w = w_rank_all[q_mask_ord]

                        wb_s = wb[w_ord]
                        ws_s = ws[w_ord]
                        w_bs_s = w_bs[w_ord]
                        wk_s = wk[w_ord]
                        safe_w = q_last_w.clamp(min=0)
                        has_match = (
                            (q_last_w >= 0)
                            & (w_bs_s[safe_w] == q_bs[q_ord])
                            & (wk_s[safe_w] == qk[q_ord])
                        )
                        if dev.type == "cpu" and not bool(has_match.any().item()):
                            return _finish_sd(out_d, out_n)

                        v_w = v_t[wb_s, ws_s]
                        vn_w = None if v_none is None else v_none[wb_s, ws_s]

                        log_cs: torch.Tensor | None = None
                        neg_cnt: torch.Tensor | None = None
                        if not all_01:
                            log_cs, neg_cnt = st._get_log_decay()
                            if log_cs.device != dev:
                                log_cs = log_cs.to(dev)
                            if neg_cnt is not None and neg_cnt.device != dev:
                                neg_cnt = neg_cnt.to(dev)

                        def _decay_factor(
                            b_i: torch.Tensor,
                            t2: torch.Tensor,
                            t1: torch.Tensor,
                            mask: torch.Tensor | None = None,
                        ) -> torch.Tensor:
                            assert log_cs is not None
                            diff = log_cs[b_i, t2] - log_cs[b_i, t1]
                            if mask is not None:
                                diff = torch.where(mask, diff, torch.zeros_like(diff))
                            fac = torch.exp(diff)
                            if neg_cnt is not None:
                                neg_d = (neg_cnt[b_i, t2] - neg_cnt[b_i, t1]) & 1
                                fac = torch.where(neg_d == 1, -fac, fac)
                            if mask is not None:
                                fac = torch.where(mask, fac, torch.zeros_like(fac))
                            return fac

                        if st.mode == "overwrite":
                            if vn_w is not None and not st.val_is_vec:
                                hit = has_match & (~vn_w[safe_w])
                            else:
                                hit = has_match
                            h_idx = torch.nonzero(hit, as_tuple=False).squeeze(-1)
                            if h_idx.numel() > 0:
                                hq = q_ord[h_idx]
                                hw = safe_w[h_idx]
                                gathered = v_w[hw]
                                if not all_01:
                                    fac = _decay_factor(qb[hq], qt_q[hq], ws_s[hw])
                                    gathered = gathered.to(calc_dt) * (fac.unsqueeze(-1) if st.val_is_vec else fac)
                                if (not st.use_real) and gathered.is_floating_point() and out_d.dtype == torch.long:
                                    gathered = torch.round(gathered)
                                out_d[qb[hq], qt[hq]] = gathered.to(out_d.dtype)
                                if out_n is not None:
                                    if st.val_is_vec and vn_w is not None:
                                        out_n[qb[hq], qt[hq]] = vn_w[hw]
                                    else:
                                        out_n[qb[hq], qt[hq]] = False
                        elif st.mode == "add":
                            same_grp = torch.zeros(Nw, dtype=torch.bool, device=dev)
                            if Nw > 1:
                                same_grp[1:] = (w_bs_s[1:] == w_bs_s[:-1]) & (wk_s[1:] == wk_s[:-1])
                            r_idx = torch.arange(Nw, dtype=torch.int64, device=dev)
                            grp_start = torch.where(~same_grp, r_idx, torch.zeros_like(r_idx)).cummax(dim=0).values
                            prev_idx = (grp_start - 1).clamp(min=0)
                            has_prev = grp_start > 0

                            if all_01:
                                v_acc = v_w if ((not st.use_real) and v_w.dtype == torch.long) else v_w.to(calc_dt)
                                cs = torch.cumsum(v_acc, dim=0)
                                prev_cs = cs[prev_idx]
                                prev_cs = torch.where(
                                    has_prev.unsqueeze(-1) if st.val_is_vec else has_prev,
                                    prev_cs,
                                    torch.zeros_like(prev_cs),
                                )
                                S_w = cs - prev_cs
                            else:
                                a = torch.zeros(Nw, dtype=calc_dt, device=dev)
                                if Nw > 1:
                                    a[1:] = _decay_factor(wb_s[1:], ws_s[1:], ws_s[:-1], mask=same_grp[1:])
                                a_scan = a.unsqueeze(-1) if st.val_is_vec else a
                                b_scan = v_w.to(calc_dt).clone()
                                stride = 1
                                while stride < T and stride < Nw:
                                    a_prev = a_scan[:-stride]
                                    b_prev = b_scan[:-stride]
                                    a_cur = a_scan[stride:]
                                    b_cur = b_scan[stride:]
                                    new_b = torch.where(a_cur != 0.0, a_cur * b_prev + b_cur, b_cur)
                                    new_a = a_cur * a_prev
                                    b_scan = torch.cat([b_scan[:stride], new_b], dim=0)
                                    a_scan = torch.cat([a_scan[:stride], new_a], dim=0)
                                    stride <<= 1
                                S_w = b_scan

                            S_n: torch.Tensor | None = None
                            if out_n is not None and vn_w is not None:
                                vn_cs = vn_w.to(torch.int64).cumsum(dim=0)
                                vn_prev = vn_cs[prev_idx]
                                vn_prev = torch.where(
                                    has_prev.unsqueeze(-1) if st.val_is_vec else has_prev,
                                    vn_prev,
                                    torch.zeros_like(vn_prev),
                                )
                                S_n = (vn_cs - vn_prev) > 0

                            h_idx = torch.nonzero(has_match, as_tuple=False).squeeze(-1)
                            if h_idx.numel() > 0:
                                hq = q_ord[h_idx]
                                hw = safe_w[h_idx]
                                val_q = S_w[hw]
                                if not all_01:
                                    fac = _decay_factor(qb[hq], qt_q[hq], ws_s[hw])
                                    val_q = val_q.to(calc_dt) * (fac.unsqueeze(-1) if st.val_is_vec else fac)
                                if (not st.use_real) and val_q.is_floating_point() and out_d.dtype == torch.long:
                                    val_q = torch.round(val_q)
                                out_d[qb[hq], qt[hq]] = val_q.to(out_d.dtype)
                                if out_n is not None:
                                    if S_n is not None:
                                        out_n[qb[hq], qt[hq]] = S_n[hw]
                                    else:
                                        out_n[qb[hq], qt[hq]] = False
                        elif st.mode == "flip":
                            same_grp = torch.zeros(Nw, dtype=torch.bool, device=dev)
                            if Nw > 1:
                                same_grp[1:] = (w_bs_s[1:] == w_bs_s[:-1]) & (wk_s[1:] == wk_s[:-1])
                            a = torch.zeros(Nw, dtype=calc_dt, device=dev)
                            if Nw > 1:
                                if all_01:
                                    a[1:] = torch.where(
                                        same_grp[1:],
                                        torch.full((Nw - 1,), -1.0, dtype=calc_dt, device=dev),
                                        torch.zeros(Nw - 1, dtype=calc_dt, device=dev),
                                    )
                                else:
                                    a[1:] = -_decay_factor(wb_s[1:], ws_s[1:], ws_s[:-1], mask=same_grp[1:])
                            a_scan = a.unsqueeze(-1) if st.val_is_vec else a
                            b_scan = 2.0 * v_w.to(calc_dt)
                            stride = 1
                            while stride < T and stride < Nw:
                                a_prev = a_scan[:-stride]
                                b_prev = b_scan[:-stride]
                                a_cur = a_scan[stride:]
                                b_cur = b_scan[stride:]
                                new_b = torch.where(a_cur != 0.0, a_cur * b_prev + b_cur, b_cur)
                                new_a = a_cur * a_prev
                                b_scan = torch.cat([b_scan[:stride], new_b], dim=0)
                                a_scan = torch.cat([a_scan[:stride], new_a], dim=0)
                                stride <<= 1
                            S_w = b_scan

                            h_idx = torch.nonzero(has_match, as_tuple=False).squeeze(-1)
                            if h_idx.numel() > 0:
                                hq = q_ord[h_idx]
                                hw = safe_w[h_idx]
                                val_q = S_w[hw]
                                if not all_01:
                                    fac = _decay_factor(qb[hq], qt_q[hq], ws_s[hw])
                                    val_q = val_q.to(calc_dt) * (fac.unsqueeze(-1) if st.val_is_vec else fac)
                                out_d[qb[hq], qt[hq]] = val_q.to(out_d.dtype)
                                if out_n is not None:
                                    out_n[qb[hq], qt[hq]] = False
                        return _finish_sd(out_d, out_n)

                    q_cpu = key_d.data.detach().cpu().tolist()
                    qn_cpu = key_d.is_none.detach().cpu().tolist() if key_d.is_none is not None else None
                    def_cpu = def_data.detach().cpu()
                    defn_cpu = def_none.detach().cpu() if def_none is not None else None

                    out_d = def_cpu.clone()
                    out_n = (
                        defn_cpu.clone()
                        if defn_cpu is not None
                        else (torch.zeros_like(out_d, dtype=torch.bool) if want_int else None)
                    )
                    hist_is_grid = isinstance(cont_d.dict_state, _GridDictHistory)
                    hist = cont_d.dict_state.history if hist_is_grid else cont_d.dict_state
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
                                    if hist_is_grid:
                                        state_bt = hist[b][pinned_j_d if pinned_j_d is not None else t][j]
                                    else:
                                        state_bt = (
                                            hist[b][pinned_j_d]
                                            if pinned_j_d is not None
                                            else (hist[b][j] if dict_on_j else hist[b][t])
                                        )
                                    if not miss and qtup in state_bt:
                                        entry = state_bt[qtup]
                                        val_t, val_n = entry if isinstance(entry, tuple) else (entry, None)
                                        if (not out_d.is_floating_point()) and val_t.is_floating_point():
                                            val_t = torch.round(val_t)
                                        out_d[b, t, j] = val_t.to(out_d.dtype)
                                        if out_n is not None:
                                            out_n[b, t, j] = False if val_n is None else val_n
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
                                state_bt = hist[b][pinned_j_d] if pinned_j_d is not None else hist[b][t]
                                if not miss and qtup in state_bt:
                                    entry = state_bt[qtup]
                                    val_t, val_n = entry if isinstance(entry, tuple) else (entry, None)
                                    if (not out_d.is_floating_point()) and val_t.is_floating_point():
                                        val_t = torch.round(val_t)
                                    out_d[b, t] = val_t.to(out_d.dtype)
                                    if out_n is not None:
                                        out_n[b, t] = False if val_n is None else val_n
                    if out_n is not None and vkind == "vec" and def_none is None and not bool(out_n.any().item()):
                        out_n = None
                    return StreamVal(
                        out_d.to(dev),
                        vkind,
                        is_none=None if out_n is None else out_n.to(dev),
                        domain=vdom,
                        elem=velem,
                    )

                return _eval_dict_ref(cont, key)
            raise ValueError(f"`ref` requires vec or dict, got {cont.kind}")

        if h == "argmax":
            v = eval_expr(expr[1], env, sints, jvar)
            L = int(v.data.shape[-1])
            return StreamVal(_as_float(v).argmax(dim=-1).to(torch.long), "int", domain=L)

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
                    vb = v.data.to(torch.bool)
                    if v.is_none is not None:
                        vb = vb & (~v.is_none)
                    return StreamVal(vb.any(dim=-1), "bool")
            a = eval_expr(expr[1], env, sints, jvar)
            if a.kind in ("vec", "dict"):
                raise ValueError(f"`not` requires scalar operand, got {a.kind}")
            ab = a.data.to(torch.bool)
            if a.is_none is not None:
                ab = ab & (~a.is_none)
            return StreamVal(~ab, "bool")

        if h == "and":
            if len(expr) == 2:
                v = eval_expr(expr[1], env, sints, jvar)
                if v.data.shape[-1] == 0:
                    return make_const_scalar(True, "bool")
                vb = v.data.to(torch.bool)
                if v.is_none is not None:
                    vb = vb & (~v.is_none)
                return StreamVal(vb.all(dim=-1), "bool")
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            if a.kind in ("vec", "dict") or b.kind in ("vec", "dict"):
                raise ValueError(f"2-arg `and` requires scalar operands, got {a.kind} and {b.kind}")
            ab = a.data.to(torch.bool)
            if a.is_none is not None:
                ab = ab & (~a.is_none)
            bb = b.data.to(torch.bool)
            if b.is_none is not None:
                bb = bb & (~b.is_none)
            return StreamVal(ab & bb, "bool")

        # Comparisons
        if h == "=":
            # Handle `(none? x)` across nullable scalars (`int` and `real`) while keeping `#f` for `vec`/`dict`!
            if expr[2] == "'none":
                a = eval_expr(expr[1], env, sints, jvar)
                if a.kind in ("vec", "dict"):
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
                    eq = torch.isclose(_as_float(a), _as_float(b), atol=1e-7, rtol=1e-6)
                else:
                    eq = a.data.to(torch.long) == b.data.to(torch.long)
                if a.is_none is not None or b.is_none is not None:
                    na = a.is_none if a.is_none is not None else torch.zeros_like(eq)
                    nb = b.is_none if b.is_none is not None else torch.zeros_like(eq)
                    eq = torch.where(na | nb, na & nb, eq)
                return StreamVal(eq.all(dim=-1), "bool")
            if a.kind == "real" or b.kind == "real":
                eq = torch.isclose(_as_float(a), _as_float(b), atol=1e-7, rtol=1e-6)
            else:
                eq = a.data.to(torch.long) == b.data.to(torch.long)
            if a.is_none is not None or b.is_none is not None:
                na = a.is_none if a.is_none is not None else torch.zeros_like(eq)
                nb = b.is_none if b.is_none is not None else torch.zeros_like(eq)
                eq = torch.where(na | nb, na & nb, eq)
            return StreamVal(eq, "bool")

        if h == "<":
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            lt = _as_float(a) < _as_float(b)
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
                w = _as_float(w_sv)
            else:
                w = 1.0
            diff = (_as_float(a) - _as_float(b)) / w
            return StreamVal(torch.exp(-(diff * diff)), "real")

        if h == "<~":
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            if len(expr) == 4:
                w_sv = eval_expr(expr[3], env, sints, jvar)
                a, w_sv = _align_grid(a, w_sv, jvar is not None)
                b, w_sv = _align_grid(b, w_sv, jvar is not None)
                w = _as_float(w_sv)
            else:
                w = 1.0
            return StreamVal(torch.sigmoid((_as_float(b) - _as_float(a)) / w), "real")

        if h == "paired?":
            lit_k = _try_eval_const_lit_vec(expr[1])
            lit_v = _try_eval_const_lit_vec(expr[2])
            if lit_k is not None and lit_v is not None:
                kn_1d = lit_k[2]
                vn_1d = lit_v[2]
                a, b = _align_grid(
                    eval_expr(expr[3], env, sints, jvar),
                    eval_expr(expr[4], env, sints, jvar),
                    jvar is not None,
                )
                k_is_real = lit_k[1] == "real" or a.kind == "real"
                v_is_real = lit_v[1] == "real" or b.kind == "real"
                if k_is_real:
                    km = torch.isclose(_as_float(a).unsqueeze(-1), lit_k[0].to(dtype), atol=1e-7, rtol=1e-6)
                else:
                    km = a.data.to(torch.long).unsqueeze(-1) == lit_k[0].to(torch.long)
                if v_is_real:
                    vm = torch.isclose(_as_float(b).unsqueeze(-1), lit_v[0].to(dtype), atol=1e-7, rtol=1e-6)
                else:
                    vm = b.data.to(torch.long).unsqueeze(-1) == lit_v[0].to(torch.long)
                match = km & vm
                if kn_1d is not None:
                    match = match & (~kn_1d)
                if vn_1d is not None:
                    match = match & (~vn_1d)
                hit = match.any(dim=-1)
                nm = _combine_none(a.is_none, b.is_none, hit.shape, dev)
                if nm is not None:
                    hit = hit & (~nm)
                return StreamVal(hit, "bool")

            ks_sv = eval_expr(expr[1], env, sints, jvar)
            vs_sv = eval_expr(expr[2], env, sints, jvar)
            a = eval_expr(expr[3], env, sints, jvar)
            b = eval_expr(expr[4], env, sints, jvar)
            if jvar is not None:
                is_g = (
                    (ks_sv.data.ndim == 4)
                    or (vs_sv.data.ndim == 4)
                    or (a.data.ndim == 3)
                    or (b.data.ndim == 3)
                )
                if is_g:
                    if ks_sv.data.ndim == 3:
                        ks_sv = _expand_to_grid(ks_sv, "q")
                    if vs_sv.data.ndim == 3:
                        vs_sv = _expand_to_grid(vs_sv, "q")
                    if a.data.ndim == 2:
                        a = _expand_to_grid(a, "q")
                    if b.data.ndim == 2:
                        b = _expand_to_grid(b, "q")
            k_is_real = ks_sv.elem == "real" or a.kind == "real"
            v_is_real = vs_sv.elem == "real" or b.kind == "real"
            if k_is_real:
                km = torch.isclose(_as_float(a).unsqueeze(-1), _as_float(ks_sv), atol=1e-7, rtol=1e-6)
            else:
                km = a.data.to(torch.long).unsqueeze(-1) == ks_sv.data.to(torch.long)
            if v_is_real:
                vm = torch.isclose(_as_float(b).unsqueeze(-1), _as_float(vs_sv), atol=1e-7, rtol=1e-6)
            else:
                vm = b.data.to(torch.long).unsqueeze(-1) == vs_sv.data.to(torch.long)
            match = km & vm
            if ks_sv.is_none is not None:
                match = match & (~ks_sv.is_none)
            if vs_sv.is_none is not None:
                match = match & (~vs_sv.is_none)
            hit = match.any(dim=-1)
            nm = _combine_none(a.is_none, b.is_none, hit.shape, dev)
            if nm is not None:
                hit = hit & (~nm)
            return StreamVal(hit, "bool")

        # Arithmetic & folds
        if h == "+":
            if len(expr) == 2:
                v = eval_expr(expr[1], env, sints, jvar)
                if v.data.shape[-1] == 0:
                    return make_const_scalar(0.0, "real") if v.elem == "real" else make_const_scalar(0, "int")
                if v.elem == "real":
                    return StreamVal(_as_float(v).sum(dim=-1), "real")
                nm = v.is_none.any(dim=-1) if v.is_none is not None else None
                res_s = _mask_none(_mask_none(v.data.to(torch.long), v.is_none).sum(dim=-1), nm)
                return StreamVal(res_s, "int", is_none=nm)

            def _match_sparse_add_term(tm: Any) -> tuple[str, Any, bool, Any, Any] | None:
                if not isinstance(tm, list) or not tm:
                    return None
                vo: Any = None
                w_e: Any = None
                if tm[0] == "vec-of" and len(tm) == 3 and isinstance(tm[1], list) and len(tm[1]) == 2:
                    vo = tm
                elif tm[0] == "*" and len(tm) == 3:
                    if isinstance(tm[1], list) and len(tm[1]) == 3 and tm[1][0] == "vec-of":
                        vo, w_e = tm[1], tm[2]
                    elif isinstance(tm[2], list) and len(tm[2]) == 3 and tm[2][0] == "vec-of":
                        vo, w_e = tm[2], tm[1]
                if vo is None:
                    return None
                cv, bound_e = vo[1]
                body_v = vo[2]
                if w_e is None and (
                    (_is_num(body_v) and float(body_v) == 0.0) or body_v in (["real", 0], ["real", 0.0])
                ):
                    z_real = isinstance(body_v, float) or isinstance(body_v, list)
                    return ("zero", bound_e, z_real, None, None)
                force_real = False
                inner_v = body_v
                if isinstance(inner_v, list) and len(inner_v) == 2 and inner_v[0] == "real":
                    force_real = True
                    inner_v = inner_v[1]
                if (
                    isinstance(inner_v, list)
                    and len(inner_v) == 4
                    and inner_v[0] == "if"
                    and _is_num(inner_v[2])
                    and _is_num(inner_v[3])
                    and float(inner_v[3]) == 0.0
                ):
                    cond_v, hi_e, lo_e = inner_v[1], inner_v[2], inner_v[3]
                    u_real = force_real or isinstance(hi_e, float) or isinstance(lo_e, float)
                    if isinstance(cond_v, list) and len(cond_v) == 3 and cond_v[0] == "=":
                        if cond_v[1] == cv and not _mentions(cond_v[2], cv):
                            return ("one_hot", bound_e, u_real, (cond_v[2], hi_e), w_e)
                        if cond_v[2] == cv and not _mentions(cond_v[1], cv):
                            return ("one_hot", bound_e, u_real, (cond_v[1], hi_e), w_e)
                    targets_e = _match_expanded_in_set(cond_v, cv)
                    if targets_e is not None:
                        return ("vote", bound_e, u_real, (targets_e, hi_e), w_e)
                return None

            is_deep_add = (
                (isinstance(expr[1], list) and len(expr[1]) == 3 and expr[1][0] == "+")
                or (isinstance(expr[2], list) and len(expr[2]) == 3 and expr[2][0] == "+")
            )
            add_terms: list[Any]
            if is_deep_add:
                add_terms = []
                stack_a: list[Any] = [expr[2], expr[1]]
                while stack_a:
                    cur_a = stack_a.pop()
                    if isinstance(cur_a, list) and len(cur_a) == 3 and cur_a[0] == "+":
                        stack_a.append(cur_a[2])
                        stack_a.append(cur_a[1])
                    else:
                        add_terms.append(cur_a)
            else:
                add_terms = [expr[1], expr[2]]

            # Sparse in-place accumulator for `vote` / `one-hot` / zero `vec-of` additive chains (avoids O(K*B*T*V) allocs!)
            if jvar is None and any(
                isinstance(tm, list) and tm and tm[0] in ("*", "vec-of") for tm in add_terms
            ):
                parsed_terms = [_match_sparse_add_term(tm) for tm in add_terms]
                C_sp: int | None = None
                for info in parsed_terms:
                    if info is not None and info[0] in ("one_hot", "vote"):
                        c_try = _try_eval_static_int(info[1], env, sints, allow_eval=False)
                        if c_try is not None and c_try > 0:
                            C_sp = c_try
                            break
                if C_sp is not None:
                    any_r = any(info is not None and info[2] for info in parsed_terms)
                    acc_d: torch.Tensor | None = None
                    acc_n: torch.Tensor | None = None

                    def _ensure_sp_acc(want_r: bool) -> torch.Tensor:
                        nonlocal acc_d
                        if acc_d is None:
                            acc_d = torch.zeros((B, T, C_sp), dtype=(dtype if want_r else torch.long), device=dev)
                        elif want_r and not acc_d.is_floating_point():
                            acc_d = acc_d.to(dtype)
                        return acc_d

                    for tm, info in zip(add_terms, parsed_terms):
                        if info is not None and (hole_fn is None or not _mentions_any_var(tm, {"?"})):
                            tag, bnd_e, u_real, payload, w_e = info
                            c_tm = _try_eval_static_int(bnd_e, env, sints, allow_eval=False)
                            if c_tm == C_sp:
                                if tag == "zero":
                                    _ensure_sp_acc(any_r or u_real)
                                    continue
                                if tag == "one_hot":
                                    tok_e, hi_e = payload
                                    tok = eval_expr(tok_e, env, sints, None)
                                    w_sv = eval_expr(w_e, env, sints, None) if w_e is not None else None
                                    if tok.kind != "vec" and (
                                        w_sv is None or (w_sv.kind != "vec" and w_sv.is_none is None)
                                    ):
                                        use_r = any_r or u_real or (w_sv is not None and w_sv.kind == "real")
                                        buf_d = _ensure_sp_acc(use_r)
                                        if tok.kind == "real":
                                            tok_f = _as_float(tok)
                                            tok_r = torch.round(tok_f)
                                            is_i = torch.isfinite(tok_f) & torch.isclose(tok_f, tok_r, atol=1e-7, rtol=1e-6)
                                            tok_i = torch.where(is_i, tok_r, torch.zeros_like(tok_r)).to(torch.long)
                                            valid = is_i & (tok_i >= 0) & (tok_i < C_sp)
                                        else:
                                            tok_i = tok.data.to(torch.long)
                                            valid = (tok_i >= 0) & (tok_i < C_sp)
                                        if tok.is_none is not None:
                                            valid = valid & (~tok.is_none)
                                        if buf_d.is_floating_point():
                                            delta = (
                                                float(hi_e) * _as_float(w_sv)
                                                if w_sv is not None
                                                else torch.full((B, T), float(hi_e), dtype=dtype, device=dev)
                                            )
                                        else:
                                            delta = (
                                                int(hi_e) * w_sv.data.to(torch.long)
                                                if w_sv is not None
                                                else torch.full((B, T), int(hi_e), dtype=torch.long, device=dev)
                                            )
                                        src_v = torch.where(valid, delta, torch.zeros((), dtype=buf_d.dtype, device=dev)).unsqueeze(-1)
                                        buf_d.scatter_add_(-1, tok_i.clamp(0, C_sp - 1).unsqueeze(-1), src_v)
                                        continue
                                if tag == "vote":
                                    targets_e, hi_e = payload
                                    w_sv = eval_expr(w_e, env, sints, None) if w_e is not None else None
                                    if w_sv is None or (w_sv.kind != "vec" and w_sv.is_none is None):
                                        use_r = any_r or u_real or (w_sv is not None and w_sv.kind == "real")
                                        buf_d = _ensure_sp_acc(use_r)
                                        if buf_d.is_floating_point():
                                            delta = (
                                                float(hi_e) * _as_float(w_sv)
                                                if w_sv is not None
                                                else torch.full((B, T), float(hi_e), dtype=dtype, device=dev)
                                            )
                                        else:
                                            delta = (
                                                int(hi_e) * w_sv.data.to(torch.long)
                                                if w_sv is not None
                                                else torch.full((B, T), int(hi_e), dtype=torch.long, device=dev)
                                            )
                                        uniq_ids = _try_eval_const_lit_ids(targets_e, C_sp)
                                        if uniq_ids is not None:
                                            if len(uniq_ids) == 1:
                                                buf_d[:, :, uniq_ids[0]] += delta
                                            elif uniq_ids:
                                                u_tids = torch.tensor(uniq_ids, dtype=torch.long, device=dev)
                                                buf_d[:, :, u_tids] += delta.unsqueeze(-1)
                                            continue
                                        tvec = eval_expr(targets_e, env, sints, None)
                                        if tvec.elem == "real":
                                            tf = _as_float(tvec)
                                            tr = torch.round(tf)
                                            is_i = torch.isfinite(tf) & torch.isclose(tf, tr, atol=1e-7, rtol=1e-6)
                                            tids = torch.where(is_i, tr, torch.zeros_like(tr)).to(torch.long)
                                            valid = is_i & (tids >= 0) & (tids < C_sp)
                                        else:
                                            tids = tvec.data.to(torch.long)
                                            valid = (tids >= 0) & (tids < C_sp)
                                        if tvec.is_none is not None:
                                            valid = valid & (~tvec.is_none)
                                        K_t = int(tids.shape[-1])
                                        if K_t == 1:
                                            src_v = torch.where(valid, delta.unsqueeze(-1), torch.zeros((), dtype=buf_d.dtype, device=dev))
                                            buf_d.scatter_add_(-1, tids.clamp(0, C_sp - 1), src_v)
                                        elif K_t > 1:
                                            safe_k = torch.where(valid, tids, torch.full_like(tids, -1))
                                            sk_s, _ = torch.sort(safe_k, dim=-1)
                                            uniq_v = sk_s >= 0
                                            uniq_v[:, :, 1:] = uniq_v[:, :, 1:] & (sk_s[:, :, 1:] != sk_s[:, :, :-1])
                                            src_v = torch.where(
                                                uniq_v,
                                                delta.unsqueeze(-1).expand_as(sk_s),
                                                torch.zeros((), dtype=buf_d.dtype, device=dev),
                                            )
                                            buf_d.scatter_add_(-1, sk_s.clamp(0, C_sp - 1), src_v)
                                        continue
                        nxt_sv = eval_expr(tm, env, sints, None)
                        want_r = any_r or nxt_sv.is_real_like() or (acc_d is not None and acc_d.is_floating_point())
                        buf_d = _ensure_sp_acc(want_r)
                        if nxt_sv.kind == "vec":
                            nd = _as_float(nxt_sv) if buf_d.is_floating_point() else _mask_none(nxt_sv.data.to(torch.long), nxt_sv.is_none)
                            buf_d.add_(nd)
                            acc_n = _combine_none(acc_n, nxt_sv.is_none, buf_d.shape, dev)
                        else:
                            nd = (_as_float(nxt_sv) if buf_d.is_floating_point() else _mask_none(nxt_sv.data.to(torch.long), nxt_sv.is_none)).unsqueeze(-1)
                            buf_d.add_(nd)
                            nn_ = nxt_sv.is_none.unsqueeze(-1) if nxt_sv.is_none is not None else None
                            acc_n = _combine_none(acc_n, nn_, buf_d.shape, dev)

                    assert acc_d is not None
                    acc_d = _mask_none(acc_d, acc_n)
                    return StreamVal(acc_d, "vec", is_none=acc_n, elem=("real" if acc_d.is_floating_point() else "int"))

            if is_deep_add:
                acc_sv = eval_expr(add_terms[0], env, sints, jvar)
                for tm in add_terms[1:]:
                    nxt_sv = eval_expr(tm, env, sints, jvar)
                    acc_sv, nxt_sv = _align_grid(acc_sv, nxt_sv, jvar is not None)
                    ad, bd, rk, rel, nm = _vec_scalar_align(acc_sv, nxt_sv)
                    acc_sv = StreamVal(_mask_none(ad + bd, nm), rk, is_none=nm, elem=rel)
                return acc_sv
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            ad, bd, rk, rel, nm = _vec_scalar_align(a, b)
            return StreamVal(_mask_none(ad + bd, nm), rk, is_none=nm, elem=rel)

        if h == "-":
            if len(expr) == 2:
                a = eval_expr(expr[1], env, sints, jvar)
                if a.kind == "vec":
                    el = "real" if a.elem == "real" else "int"
                    d = _mask_none(-_as_float(a) if el == "real" else -a.data.to(torch.long), a.is_none)
                    return StreamVal(d, "vec", is_none=a.is_none, elem=el)
                if a.kind == "real":
                    return StreamVal(_mask_none(-_as_float(a), a.is_none), "real", is_none=a.is_none)
                return StreamVal(_mask_none(-a.data.to(torch.long), a.is_none), "int", is_none=a.is_none)
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            ad, bd, rk, rel, nm = _vec_scalar_align(a, b)
            return StreamVal(_mask_none(ad - bd, nm), rk, is_none=nm, elem=rel)

        if h == "*":
            if len(expr) == 2:
                v = eval_expr(expr[1], env, sints, jvar)
                if v.data.shape[-1] == 0:
                    return make_const_scalar(1.0, "real") if v.elem == "real" else make_const_scalar(1, "int")
                if v.elem == "real":
                    return StreamVal(_as_float(v).prod(dim=-1), "real")
                nm = v.is_none.any(dim=-1) if v.is_none is not None else None
                res_p = _mask_none(_mask_none(v.data.to(torch.long), v.is_none).prod(dim=-1), nm)
                return StreamVal(res_p, "int", is_none=nm)
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            ad, bd, rk, rel, nm = _vec_scalar_align(a, b)
            return StreamVal(_mask_none(ad * bd, nm), rk, is_none=nm, elem=rel)

        if h == "/":
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            if a.kind == "vec" and b.kind != "vec":
                res = _as_float(a) / _as_float(b).unsqueeze(-1)
                bn = b.is_none.unsqueeze(-1) if b.is_none is not None else None
                nm = _combine_none(a.is_none, bn, res.shape, dev)
                return StreamVal(_mask_none(res, nm), "vec", is_none=nm, elem="real")
            if b.kind == "vec" and a.kind != "vec":
                res = _as_float(a).unsqueeze(-1) / _as_float(b)
                an = a.is_none.unsqueeze(-1) if a.is_none is not None else None
                nm = _combine_none(an, b.is_none, res.shape, dev)
                return StreamVal(_mask_none(res, nm), "vec", is_none=nm, elem="real")
            if a.kind == "vec" and b.kind == "vec":
                res = _as_float(a) / _as_float(b)
                nm = _combine_none(a.is_none, b.is_none, res.shape, dev)
                return StreamVal(_mask_none(res, nm), "vec", is_none=nm, elem="real")
            nm = _combine_none(a.is_none, b.is_none, a.data.shape, dev)
            return StreamVal(_mask_none(_as_float(a) / _as_float(b), nm), "real", is_none=nm)

        if h in ("div", "%"):
            a = eval_expr(expr[1], env, sints, jvar)
            p = _eval_static_int(expr[2], env, sints)
            ad = _mask_none(a.data.to(torch.long), a.is_none)
            if h == "div":
                res = _mask_none(torch.div(ad, p, rounding_mode="floor"), a.is_none)
                return StreamVal(res, "int", is_none=a.is_none)
            res = _mask_none(torch.remainder(ad, p), a.is_none)
            return StreamVal(res, "int", is_none=a.is_none, domain=p)

        if h == "max":
            if len(expr) == 2:
                v = eval_expr(expr[1], env, sints, jvar)
                if v.elem == "real":
                    return StreamVal(_as_float(v).max(dim=-1).values, "real")
                nm = v.is_none.any(dim=-1) if v.is_none is not None else None
                res_m = _mask_none(_mask_none(v.data.to(torch.long), v.is_none).max(dim=-1).values, nm)
                return StreamVal(res_m, "int", is_none=nm)
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            ad, bd, rk, rel, nm = _vec_scalar_align(a, b)
            return StreamVal(_mask_none(torch.maximum(ad, bd), nm), rk, is_none=nm, elem=rel)

        # Control
        if h == "if":
            def _merge_if_pair(c: StreamVal, a: StreamVal, b: StreamVal) -> StreamVal:
                if a.kind == "dict" and b.kind == "dict":
                    cm = c.data.to(torch.bool)
                    if c.is_none is not None:
                        cm = cm & (~c.is_none)
                    is_g_d = (cm.ndim == 3) or (a.data.ndim == 3) or (b.data.ndim == 3)
                    if is_g_d and cm.ndim == 2:
                        cm = cm.unsqueeze(2).expand(B, T, T)
                    avk = a.dict_val_kind or "real"
                    bvk = b.dict_val_kind or "real"
                    if avk == "vec" or bvk == "vec":
                        o_vk = "vec"
                        elems = (a.dict_val_elem, b.dict_val_elem)
                        o_ve = (
                            "real"
                            if "real" in elems
                            else ("int" if "int" in elems else (a.dict_val_elem or b.dict_val_elem or "real"))
                        )
                    elif avk == "real" or bvk == "real":
                        o_vk = "real"
                        o_ve = None
                    elif avk == "bool" and bvk == "bool":
                        o_vk = "bool"
                        o_ve = None
                    else:
                        o_vk = "int"
                        o_ve = None
                    o_vdom = (
                        max(a.dict_val_domain, b.dict_val_domain)
                        if (a.dict_val_domain is not None and b.dict_val_domain is not None)
                        else (a.dict_val_domain or b.dict_val_domain)
                    )
                    return StreamVal(
                        torch.zeros(cm.shape, dtype=torch.long, device=dev),
                        "dict",
                        dict_state=_ConditionalDictState(cond_mask=cm, true_sv=a, false_sv=b),
                        dict_val_kind=o_vk,
                        dict_val_elem=o_ve,
                        dict_val_len=a.dict_val_len if a.dict_val_len is not None else b.dict_val_len,
                        dict_val_domain=o_vdom,
                        dict_mode=a.dict_mode or b.dict_mode or "overwrite",
                    )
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
                if c.is_none is not None:
                    cm = cm & (~c.is_none)
                if a.kind == "vec" and b.kind == "vec":
                    use_real = "real" in (a.elem, b.elem)
                    use_int = (not use_real) and ("int" in (a.elem, b.elem))
                    out_elem = "real" if use_real else ("int" if use_int else (a.elem or b.elem or "bool"))
                    if use_real:
                        ad = _as_float(a)
                        bd = _as_float(b)
                    elif use_int:
                        ad = a.data.to(torch.long)
                        bd = b.data.to(torch.long)
                    else:
                        ad = a.data.to(torch.bool)
                        bd = b.data.to(torch.bool)
                    out_d = torch.where(cm.unsqueeze(-1), ad, bd)
                    out_n = None
                    if a.is_none is not None or b.is_none is not None:
                        an = a.is_none if a.is_none is not None else torch.zeros_like(out_d, dtype=torch.bool)
                        bn = b.is_none if b.is_none is not None else torch.zeros_like(out_d, dtype=torch.bool)
                        out_n = torch.where(cm.unsqueeze(-1), an, bn)
                        out_d = _mask_none(out_d, out_n)
                    return StreamVal(out_d, "vec", is_none=out_n, elem=out_elem)

                if a.kind == "bool" and b.kind == "bool":
                    return StreamVal(torch.where(cm, a.data.to(torch.bool), b.data.to(torch.bool)), "bool")
                if a.kind == "real" or b.kind == "real":
                    out_d = torch.where(cm, _as_float(a), _as_float(b))
                    out_n = None
                    if a.is_none is not None or b.is_none is not None:
                        an = a.is_none if a.is_none is not None else torch.zeros_like(cm)
                        bn = b.is_none if b.is_none is not None else torch.zeros_like(cm)
                        out_n = torch.where(cm, an, bn)
                        out_d = _mask_none(out_d, out_n)
                    return StreamVal(out_d, "real", is_none=out_n)
                out_d = torch.where(cm, a.data.to(torch.long), b.data.to(torch.long))
                out_n = None
                if a.is_none is not None or b.is_none is not None:
                    an = a.is_none if a.is_none is not None else torch.zeros_like(cm)
                    bn = b.is_none if b.is_none is not None else torch.zeros_like(cm)
                    out_n = torch.where(cm, an, bn)
                    out_d = _mask_none(out_d, out_n)
                dom = max(a.domain, b.domain) if (a.domain is not None and b.domain is not None) else (a.domain or b.domain)
                return StreamVal(out_d, "int", is_none=out_n, domain=dom)

            # Iteratively peel right-nested `if` chains (e.g. 1200-clause expanded `cond`/`case`)
            if isinstance(expr[3], list) and len(expr[3]) == 4 and expr[3][0] == "if":
                if_clauses: list[tuple[StreamVal, StreamVal]] = []
                cur_if: Any = expr
                while isinstance(cur_if, list) and len(cur_if) == 4 and cur_if[0] == "if":
                    if_clauses.append((eval_expr(cur_if[1], env, sints, jvar), eval_expr(cur_if[2], env, sints, jvar)))
                    cur_if = cur_if[3]
                acc_sv = eval_expr(cur_if, env, sints, jvar)
                for c_sv, a_sv in reversed(if_clauses):
                    acc_sv = _merge_if_pair(c_sv, a_sv, acc_sv)
                return acc_sv
            c = eval_expr(expr[1], env, sints, jvar)
            a = eval_expr(expr[2], env, sints, jvar)
            b = eval_expr(expr[3], env, sints, jvar)
            return _merge_if_pair(c, a, b)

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
            g = _as_float(g_sv).clamp(0.0, 1.0)
            if a.kind == "vec" and b.kind == "vec":
                return StreamVal(g.unsqueeze(-1) * _as_float(a) + (1.0 - g.unsqueeze(-1)) * _as_float(b), "vec", elem="real")
            return StreamVal(g * _as_float(a) + (1.0 - g) * _as_float(b), "real")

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
                if v.data.numel() > 0:
                    sints[stmt[1]] = int(v.data[0, 0].item())
                elif getattr(v, "_static_int", None) is not None:
                    sints[stmt[1]] = int(v._static_int)  # type: ignore[attr-defined]
                elif v.domain is not None:
                    sints[stmt[1]] = int(v.domain)
                else:
                    sints.pop(stmt[1], None)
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
        logits = _as_float(last_sv)
        preds_full = logits.argmax(dim=-1).to(torch.long)
    elif prog.out_kind == "real" or last_sv.kind == "real":
        preds_full = _as_float(last_sv)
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

