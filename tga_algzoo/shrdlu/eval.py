"""Vectorized exact PyTorch symbolic reference evaluator for shrdlu v4."""

from __future__ import annotations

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
    _is_int_val,
    _is_neg_inf,
    _is_num,
    _is_sym,
    _load_hf_tokenizer,
)
from .check import _TypeChecker, expand_macros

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
        W = torch.zeros((Bc, T, T), dtype=dec_c.dtype, device=dec_c.device)
        if T > 0:
            W[:, 0, 0] = 1.0
            for t in range(1, T):
                W[:, t, :t] = W[:, t - 1, :t] * dec_c[:, t : t + 1]
                W[:, t, t] = 1.0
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
    initial_env: dict[str, StreamVal] | None = None,
    skip_check: bool = False,
) -> EvalResult:
    """Evaluate a shrdlu v4 `Program` exactly on input batch `x` of shape `[B, T]`."""
    _ = skip_check
    expanded = expand_macros(prog)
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

    def _eval_static_int(expr: Any, env: dict[str, StreamVal], sints: dict[str, int]) -> int:
        if _is_int_val(expr):
            return int(expr)
        if isinstance(expr, str) and expr in sints:
            return sints[expr]
        if isinstance(expr, list) and expr:
            h = expr[0]
            if h == "+" and len(expr) == 3:
                return _eval_static_int(expr[1], env, sints) + _eval_static_int(expr[2], env, sints)
            if h == "-" and len(expr) == 3:
                return _eval_static_int(expr[1], env, sints) - _eval_static_int(expr[2], env, sints)
            if h == "-" and len(expr) == 2:
                return -_eval_static_int(expr[1], env, sints)
            if h == "div" and len(expr) == 3:
                return _eval_static_int(expr[1], env, sints) // _eval_static_int(expr[2], env, sints)
            if h == "len" and len(expr) == 2:
                sv = eval_expr(expr[1], env, sints, None)
                return int(sv.data.shape[-1])
            if h == "domain" and len(expr) == 2:
                sv = eval_expr(expr[1], env, sints, None)
                if sv.domain is None:
                    raise ValueError(f"(domain ...) called on int without static domain: {expr[1]!r}")
                return int(sv.domain)
        raise ValueError(f"expected compile-time integer, got {expr!r}")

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
        return StreamVal(d, sv.kind, is_none=nm, domain=sv.domain, elem=sv.elem)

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
        ivar: str, C: int, body: Any, env: dict[str, StreamVal], sints: dict[str, int], jvar: str | None
    ) -> StreamVal | None:
        """O(B*T) vectorized fast-paths for large-C `vec-of` (one-hot and sparse vote patterns)."""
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
                    use_real = force_real or (isinstance(hi_e, float) and not hi_e.is_integer()) or (
                        isinstance(lo_e, float) and not lo_e.is_integer()
                    )
                    out_dt = dtype if use_real else torch.long
                    out_el = "real" if use_real else "int"
                    shape = (*tok.data.shape, C)
                    res = torch.full(shape, float(lo_e) if use_real else int(lo_e), dtype=out_dt, device=dev)
                    valid = (tok.data >= 0) & (tok.data < C)
                    if tok.is_none is not None:
                        valid = valid & (~tok.is_none)
                    idx = tok.data.clamp(0, max(C - 1, 0)).unsqueeze(-1)
                    src = torch.where(
                        valid.unsqueeze(-1),
                        torch.full_like(idx, float(hi_e) if use_real else int(hi_e), dtype=out_dt),
                        torch.full_like(idx, float(lo_e) if use_real else int(lo_e), dtype=out_dt),
                    )
                    res.scatter_(-1, idx, src)
                    return StreamVal(res, "vec", elem=out_el)

            # Pattern 2: sparse `(vote ...)` expanded to `(if (not (and (vec-of (_i (len targets)) (not (= ivar (ref targets _i)))))) hi lo)`
            if _is_num(hi_e) and _is_num(lo_e):
                targets_expr = _match_expanded_in_set(cond, ivar)
                if targets_expr is not None:
                    tvec = eval_expr(targets_expr, env, sints, jvar)
                    use_real = force_real or (isinstance(hi_e, float) and not hi_e.is_integer()) or (
                        isinstance(lo_e, float) and not lo_e.is_integer()
                    )
                    out_dt = dtype if use_real else torch.long
                    out_el = "real" if use_real else "int"
                    base_shape = tvec.data.shape[:-1]
                    res = torch.full((*base_shape, C), float(lo_e) if use_real else int(lo_e), dtype=out_dt, device=dev)
                    tids = tvec.data.to(torch.long)
                    valid = (tids >= 0) & (tids < C)
                    if tvec.is_none is not None:
                        valid = valid & (~tvec.is_none)
                    clamped = tids.clamp(0, max(C - 1, 0))
                    hi_val = torch.full_like(clamped, float(hi_e) if use_real else int(hi_e), dtype=out_dt)
                    lo_val = torch.full_like(clamped, float(lo_e) if use_real else int(lo_e), dtype=out_dt)
                    res.scatter_(-1, clamped, torch.where(valid, hi_val, lo_val))
                    return StreamVal(res, "vec", elem=out_el)
        return None

    def _mentions(expr: Any, var: str) -> bool:
        if expr == var:
            return True
        if isinstance(expr, list):
            return any(_mentions(e, var) for e in expr)
        return False

    def _match_expanded_in_set(cond: Any, ivar: str) -> Any | None:
        """Recognize expanded `(in? ivar targets)` so 50k-vocab `vote` runs in O(B*T*K)."""
        # (not (and (vec-of (_i (len targets)) (not (= ivar (ref targets _i))))))
        # or (not (and (vec-of (_i1 (len (vec-of (_i2 (len targets)) (= ivar (ref targets _i2))))) (not (ref ... _i1)))))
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
            # Unwrap inner (vec-of (_j (len targets)) (= ivar (ref targets _j)))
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
                    and isinstance(body2[2], list)
                    and body2[2] == ["ref", b2[1], iv2]
                ):
                    return b2[1]
        return None

    def eval_expr(expr: Any, env: dict[str, StreamVal], sints: dict[str, int], jvar: str | None) -> StreamVal:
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
            if expr in env:
                return env[expr]
            raise ValueError(f"unbound variable {expr!r}")

        if not isinstance(expr, list) or not expr:
            raise ValueError(f"malformed expression {expr!r}")
        h = expr[0]

        # Bindings
        if h in ("let", "let*"):
            loc = dict(env)
            ls = dict(sints)
            if h == "let":
                vals = [eval_expr(b[1], env, sints, jvar) for b in expr[1]]
                for b, v in zip(expr[1], vals):
                    loc[b[0]] = v
                    try:
                        ls[b[0]] = _eval_static_int(b[1], env, sints)
                    except Exception:
                        pass
            else:
                for b in expr[1]:
                    v = eval_expr(b[1], loc, ls, jvar)
                    loc[b[0]] = v
                    try:
                        ls[b[0]] = _eval_static_int(b[1], loc, ls)
                    except Exception:
                        pass
            res = None
            for b in expr[2:]:
                res = eval_expr(b, loc, ls, jvar)
            assert res is not None
            return res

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
            sv = eval_expr(expr[1], env, sints, jvar)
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

        # Causal scans
        if h in ("scan", "scan~"):
            dec = eval_expr(expr[1], env, sints, jvar).as_float()
            val = eval_expr(expr[2], env, sints, jvar)
            init_sv = eval_expr(expr[3], env, sints, jvar) if len(expr) == 4 else None
            is_vec = val.kind == "vec"
            v_f = val.as_float()
            if is_vec:
                L = v_f.shape[-1]
                s = (
                    init_sv.as_float()[:, 0, :].clone()
                    if (init_sv is not None and init_sv.kind == "vec")
                    else (
                        init_sv.as_float()[:, 0:1].expand(B, L).clone()
                        if init_sv is not None
                        else torch.zeros((B, L), dtype=dtype, device=dev)
                    )
                )
                out = torch.empty((B, T, L), dtype=dtype, device=dev)
                for t in range(T):
                    s = dec[:, t : t + 1] * s + v_f[:, t, :]
                    out[:, t, :] = s
                return StreamVal(out, "vec", elem="real")
            s = init_sv.as_float()[:, 0].clone() if init_sv is not None else torch.zeros((B,), dtype=dtype, device=dev)
            out = torch.empty((B, T), dtype=dtype, device=dev)
            for t in range(T):
                s = dec[:, t] * s + v_f[:, t]
                out[:, t] = s
            is_int_scan = (
                h == "scan"
                and val.kind in ("int", "bool")
                and (init_sv is None or init_sv.kind in ("int", "bool"))
                and bool(((dec == -1) | (dec == 0) | (dec == 1)).all())
            )
            if is_int_scan:
                return StreamVal(torch.round(out).to(torch.long), "int")
            return StreamVal(out, "real")

        if h in ("scan-dict", "scan-dict~"):
            dec = eval_expr(expr[1], env, sints, jvar).as_float()
            key_sv = eval_expr(expr[2], env, sints, jvar)
            val_sv = eval_expr(expr[3], env, sints, jvar)
            mode = expr[4].lstrip("'") if len(expr) == 5 else "overwrite"
            val_is_vec = val_sv.kind == "vec"
            key_is_vec = key_sv.kind == "vec"
            val_len = int(val_sv.data.shape[-1]) if val_is_vec else None
            use_real = (h == "scan-dict~") or (mode == "flip") or val_sv.is_real_like()
            out_v_kind = "vec" if val_is_vec else ("real" if use_real else val_sv.kind)
            out_v_elem = ("real" if use_real else val_sv.elem) if val_is_vec else None
            v_t = val_sv.as_float() if use_real else val_sv.data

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
                    dict_val_domain=val_sv.domain,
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
                        state = {kk: vv * dt for kk, vv in state.items()}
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
                dict_val_domain=val_sv.domain,
                dict_mode=mode,
            )

        if h == "scan-group":
            grp = expr[1]
            elem = eval_expr(expr[2], env, sints, jvar).data.to(torch.long)
            init_v = eval_expr(expr[3], env, sints, jvar).data[:, 0].to(torch.long) if len(expr) == 4 else torch.zeros((B,), dtype=torch.long, device=dev)
            out = torch.empty((B, T), dtype=torch.long, device=dev)
            if grp == "s3-mul":
                s = init_v.clone()
                for t in range(T):
                    s = s3_tab[s, elem[:, t] % 6]
                    out[:, t] = s
                return StreamVal(out, "int", domain=6)
            if grp == "d4-mul":
                s = init_v.clone()
                for t in range(T):
                    s = d4_tab[s, elem[:, t] % 8]
                    out[:, t] = s
                return StreamVal(out, "int", domain=8)
            if isinstance(grp, list) and len(grp) == 2 and grp[0] == "mod+":
                p = _eval_static_int(grp[1], env, sints)
                s = init_v.clone() % p
                for t in range(T):
                    s = (s + elem[:, t]) % p
                    out[:, t] = s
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
            items = []
            for ci in range(C):
                loc = dict(env)
                loc[ivar] = make_const_scalar(ci, "int", domain=C)
                ls = dict(sints)
                ls[ivar] = ci
                items.append(eval_expr(body, loc, ls, jvar))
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
                L = cont.data.shape[-1]
                k_idx = key.data.to(torch.long).clamp(0, max(L - 1, 0)).unsqueeze(-1)
                if cont.data.ndim == 4 and k_idx.ndim == 3:
                    k_idx = k_idx.unsqueeze(2).expand(B, T, T, 1)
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
                    def_sv = default_for("vec" if vkind == "vec" else "real", elem="real", length=vlen)

                k_is_vec = key.kind == "vec"
                if isinstance(cont.dict_state, _ScalarDictState) and not k_is_vec:
                    st = cont.dict_state
                    out_d = def_sv.data.to(dev).clone()
                    out_n = (
                        def_sv.is_none.to(dev).clone()
                        if def_sv.is_none is not None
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
                def_cpu = def_sv.data.detach().cpu()
                defn_cpu = def_sv.is_none.detach().cpu() if def_sv.is_none is not None else None

                out_d = def_cpu.clone()
                out_n = (
                    defn_cpu.clone()
                    if defn_cpu is not None
                    else (torch.zeros_like(out_d, dtype=torch.bool) if vkind == "int" else None)
                )
                hist = cont.dict_state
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
                    return StreamVal(torch.zeros(a.data.shape[: (3 if a.data.ndim >= 3 and a.kind != "vec" else 2)], dtype=torch.bool, device=dev), "bool")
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
            w = eval_expr(expr[3], env, sints, jvar).as_float() if len(expr) == 4 else 1.0
            diff = (a.as_float() - b.as_float()) / w
            return StreamVal(torch.exp(-(diff * diff)), "real")

        if h == "<~":
            a, b = _align_grid(eval_expr(expr[1], env, sints, jvar), eval_expr(expr[2], env, sints, jvar), jvar is not None)
            w = eval_expr(expr[3], env, sints, jvar).as_float() if len(expr) == 4 else 1.0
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
            g = eval_expr(expr[1], env, sints, jvar).as_float().clamp(0.0, 1.0)
            a = eval_expr(expr[2], env, sints, jvar)
            b = eval_expr(expr[3], env, sints, jvar)
            if a.kind == "vec" and b.kind == "vec":
                return StreamVal(g.unsqueeze(-1) * a.as_float() + (1.0 - g.unsqueeze(-1)) * b.as_float(), "vec", elem="real")
            return StreamVal(g * a.as_float() + (1.0 - g) * b.as_float(), "real")

        raise ValueError(f"unsupported shrdlu core form {h!r}")

    env = dict(base_env)
    if initial_env:
        for k, sv in initial_env.items():
            if k in base_env:
                continue
            if isinstance(sv, StreamVal) and (
                sv.data.device != dev or (sv.is_none is not None and sv.is_none.device != dev)
            ):
                env[k] = StreamVal(
                    data=sv.data.to(dev),
                    kind=sv.kind,
                    is_none=None if sv.is_none is None else sv.is_none.to(dev),
                    domain=sv.domain,
                    elem=sv.elem,
                    dict_state=(
                        sv.dict_state.to(dev)
                        if isinstance(sv.dict_state, _ScalarDictState)
                        else sv.dict_state
                    ),
                    dict_val_kind=sv.dict_val_kind,
                    dict_val_elem=sv.dict_val_elem,
                    dict_val_len=sv.dict_val_len,
                    dict_val_domain=sv.dict_val_domain,
                    dict_mode=sv.dict_mode,
                )
            else:
                env[k] = sv
    sints = dict(static_ints)
    last_sv: StreamVal | None = None
    for stmt in expanded.body:
        if isinstance(stmt, list) and stmt[:1] == ["define"]:
            v = eval_expr(stmt[2], env, sints, None)
            env[stmt[1]] = v
            try:
                sints[stmt[1]] = _eval_static_int(stmt[2], env, sints)
            except Exception:
                pass
        else:
            last_sv = eval_expr(stmt, env, sints, None)
    assert last_sv is not None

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

