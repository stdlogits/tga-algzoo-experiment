"""Top-level program lowering, expression compilation, arithmetic, comparisons, and control."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ... import shrdlu
from ...etaoin import asm
from .analysis import expr_cse_key, extract_mod_additive_terms
from .ir import (
    GATE_OPEN,
    CompileError,
    CompiledDict,
    LinearStream,
    _HeadSpec,
    _as_num,
    _is_neg_inf,
    _mentions_var,
    _pad_vec,
)


class _LowerMixin:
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
            # 0-unit exact concave quadratic distance readout `2*c*s - c^2 * unit` for integer scalar `s ∈ 0..C-1`!
            w = self._vec_of(last_val)
            u_ref = self._anchor(1.0) if last_val.unit_w is None else _pad_vec(last_val.unit_w, self.d)
            for c in range(C):
                reads[c] = 6.0 * (2.0 * c * w - (c * c) * u_ref)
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
        self._has_small_tiebreak_readout: bool = last_val.argmax_src is not None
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
                drop_ss: set[str] = set()
                for b in expr[1]:
                    new_ls[b[0]] = self._static_shape_of(b[1], env, sints, local_shapes)
                    si = self._try_static_int(b[1], sints, env, local_shapes)
                    if si is not None:
                        new_ss[b[0]] = si
                    else:
                        drop_ss.add(b[0])
                ls.update(new_ls)
                for k_d in drop_ss:
                    ss.pop(k_d, None)
                ss.update(new_ss)
            else:
                for b in expr[1]:
                    ls[b[0]] = self._static_shape_of(b[1], env, ss, ls)
                    si = self._try_static_int(b[1], ss, env, ls)
                    if si is not None:
                        ss[b[0]] = si
                    else:
                        ss.pop(b[0], None)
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

        # Hash-consed scope-safe CSE: reuse already-compiled identical pure subexpressions
        cse_k = expr_cse_key(expr, env, sints)
        full_cse_k = None
        if cse_k is not None:
            full_cse_k = (
                cse_k,
                bool(is_final),
                bool(getattr(self, "_in_attend_score", False)),
                bool(getattr(self, "_in_argmax_hist", False)),
            )
            cached_s = self._cse_cache.get(full_cse_k)
            if cached_s is not None:
                return cached_s

        res = self._compile_expr_uncached(expr, env, sints, is_final=is_final)
        if full_cse_k is not None and isinstance(res, LinearStream):
            self._cse_cache[full_cse_k] = res
        return res

    def _compile_expr_uncached(
        self, expr: list[Any], env: dict[str, Any], sints: dict[str, int], *, is_final: bool = False
    ) -> Any:
        h = expr[0]

        # --- Bindings ---
        if h == "define":
            val = self._compile_expr(expr[2], env, sints)
            env[expr[1]] = val
            si = self._try_static_int(expr[2], sints, env)
            if si is not None:
                sints[expr[1]] = si
            else:
                sints.pop(expr[1], None)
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
                    else:
                        sub_sints.pop(b[0], None)
                sub_env.update(vals)
            else:
                for b in expr[1]:
                    sub_env[b[0]] = self._compile_expr(b[1], sub_env, sub_sints)
                    si = self._try_static_int(b[1], sub_sints, sub_env)
                    if si is not None:
                        sub_sints[b[0]] = si
                    else:
                        sub_sints.pop(b[0], None)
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
                code_is_binary=s.code_is_binary, unit_w=s.unit_w,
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
            # 0-MLP linear lookup when `cont` is a constant vector and `key_s` is discrete non-superposed!
            if not key_s.superposed:
                c_elems = [
                    self._is_const_scalar(
                        LinearStream(kind=cont.elem or "real", W=cont.W[ci : ci + 1])
                    )
                    for ci in range(cont.W.shape[0])
                ]
                if all(ce is not None for ce in c_elems):
                    Wk = self._mat_of(key_s)
                    K = min(Wk.shape[0], len(c_elems))
                    w_out = sum(float(c_elems[c]) * Wk[c] for c in range(K))
                    return LinearStream(
                        kind=cont.elem or "real", W=w_out[None, :],
                        layer_ready=key_s.layer_ready, sublayer_ready=key_s.sublayer_ready,
                        from_bank0=key_s.from_bank0,
                    )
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
            # Propagate distribution-free `unit_w` when adding/subtracting a constant scalar!
            ca_s, cb_s = self._is_const_scalar(a), self._is_const_scalar(b)
            unit_out = None
            if a.unit_w is not None and cb_s is not None:
                u_a = _pad_vec(a.unit_w, self.d)
                w = va + (cb_s * u_a if h == "+" else -cb_s * u_a)
                unit_out = u_a
            elif b.unit_w is not None and ca_s is not None:
                u_b = _pad_vec(b.unit_w, self.d)
                w = (ca_s * u_b + vb) if h == "+" else (ca_s * u_b - vb)
                unit_out = u_b
            else:
                w = (va + vb) if h == "+" else (va - vb)
            rk = "real" if ("real" in (a.kind, b.kind)) else "int"
            return LinearStream(
                kind=rk, W=w[None, :], layer_ready=lr, sublayer_ready=sr, lag=common_lag, from_bank0=fb0,
                unit_w=unit_out,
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
            s_slot, out_slot = self._alloc(2)
            self._emit_const_v_ov_sigmoid(l_a, (va - vb) / cw, s_slot, sharp=1.72)
            sv = np.zeros(self.d, dtype=np.float64)
            sv[s_slot] = 1.0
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

        # Scalar * Scalar: 1-MLP collinear square when `a` and `b` are collinear (`b == c * a`)!
        l = self._ready_mlp_layer([a, b])
        va, vb = self._vec_of(a), self._vec_of(b)
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na > 1e-12 and nb > 1e-12:
            cos_ab = float(np.dot(va, vb)) / (na * nb)
            if abs(abs(cos_ab) - 1.0) < 1e-7:
                ratio = (nb / na) * (1.0 if cos_ab > 0.0 else -1.0)
                slot = self._alloc(1)[0]
                rd_sc, corr = self._emit_sq_mlp_collinear(l, va, slot, scale=ratio)
                W = np.zeros((1, self.d), dtype=np.float64)
                W[0, slot] = rd_sc
                W[0] += _pad_vec(corr, self.d)
                rk = "real" if "real" in (a.kind, b.kind) else "int"
                return LinearStream(kind=rk, W=W, layer_ready=l + 1, sublayer_ready="attn")

        # General Scalar * Scalar: exact 2-unit SwiGLU (`SiLU(a)*b + SiLU(-a)*(-b) == a*b`)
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
        # 1. General arbitrary-arity + constant-offset cyclic Fourier circle for `(% (+ e1 ... ek c) p)` / `(% (- a b) p)`!
        terms, const_off = extract_mod_additive_terms(a_expr, p)
        if len(terms) >= 2 or (len(terms) == 1 and (const_off != 0 or terms[0][0] < 0)):
            compiled_terms = [
                (sgn, self._materialize_lag(self._compile_expr(t_e, env, sints)))
                for sgn, t_e in terms
            ]
            # Any non-superposed discrete stream of arbitrary domain `V >= 2` projects linearly mod `p` in 0 units!
            all_fourier_ok = all(
                (s.fourier_p == p and s.fourier_slots is not None) or (s.W.shape[0] >= 2 and not s.superposed)
                for _, s in compiled_terms
            )
            if all_fourier_ok and len(compiled_terms) >= 1:
                angles = 2.0 * math.pi * np.arange(p, dtype=np.float64) / p

                def _term_cos_sin(sgn: int, s: LinearStream) -> tuple[np.ndarray, np.ndarray]:
                    if s.fourier_p == p and s.fourier_slots is not None:
                        amp_s = 0.45 if s.from_bank0 else 1.0
                        vc = np.zeros(self.d, dtype=np.float64)
                        vs = np.zeros(self.d, dtype=np.float64)
                        vc[s.fourier_slots[0]] = 1.0 / amp_s
                        vs[s.fourier_slots[1]] = float(sgn) / amp_s
                        return vc, vs
                    Ws = self._mat_of(s)
                    # Project arbitrary discrete domain `K` onto residues `0..p-1` in 0 units!
                    W_mod = np.zeros((p, self.d), dtype=np.float64)
                    for c_i in range(Ws.shape[0]):
                        W_mod[c_i % p] += Ws[c_i]
                    return np.cos(angles) @ W_mod, float(sgn) * (np.sin(angles) @ W_mod)

                # For 1 discrete non-Fourier term (`(% (+ in 1) 5)` or `(% (- in) 5)`): 0-unit exact residue permutation!
                if len(compiled_terms) == 1:
                    sgn0, s0 = compiled_terms[0]
                    if s0.W.shape[0] >= 2 and not s0.superposed and s0.fourier_p is None:
                        W0 = self._mat_of(s0)
                        W_out = np.zeros((p, self.d), dtype=np.float64)
                        for c_i in range(W0.shape[0]):
                            W_out[(sgn0 * c_i + const_off) % p] += W0[c_i]
                        sw = np.sum(W_out * np.arange(p, dtype=np.float64)[:, None], axis=0, keepdims=True)
                        return LinearStream(
                            kind="int", W=W_out, domain=p, scalar_w=sw,
                            layer_ready=s0.layer_ready, sublayer_ready=s0.sublayer_ready,
                            from_bank0=s0.from_bank0,
                        )

                # Chain 4-MLP high-bias Karatsuba complex rotation across all `k` terms!
                cur_c, cur_s = _term_cos_sin(compiled_terms[0][0], compiled_terms[0][1])
                cur_deps = [compiled_terms[0][1]]
                cur_l, cur_sub = cur_deps[0].layer_ready, cur_deps[0].sublayer_ready
                for sgn_next, s_next in compiled_terms[1:]:
                    l = self._ready_mlp_layer([*cur_deps, s_next])
                    cb, sb_v = _term_cos_sin(sgn_next, s_next)
                    sc_slot, ss_slot = self._alloc(2)
                    ca = _pad_vec(cur_c, self.d)
                    sa_v = _pad_vec(cur_s, self.d)
                    cb = _pad_vec(cb, self.d)
                    sb_v = _pad_vec(sb_v, self.d)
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
                    cur_c = np.zeros(self.d, dtype=np.float64); cur_c[sc_slot] = 1.0
                    cur_s = np.zeros(self.d, dtype=np.float64); cur_s[ss_slot] = 1.0
                    cur_l, cur_sub = l + 1, "attn"
                    cur_deps = [LinearStream(kind="real", W=cur_c[None, :], layer_ready=cur_l, sublayer_ready=cur_sub)]

                # Apply arbitrary constant offset `+ const_off (mod p)` in 0 units via exact angle shift!
                cur_c = _pad_vec(cur_c, self.d)
                cur_s = _pad_vec(cur_s, self.d)
                shifted_angles = angles - (2.0 * math.pi * const_off / p)
                W_logits = np.cos(shifted_angles)[:, None] * cur_c[None, :] + np.sin(shifted_angles)[:, None] * cur_s[None, :]
                return LinearStream(kind="logits", W=W_logits, domain=p, layer_ready=cur_l, sublayer_ready=cur_sub)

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

        # 3. General bounded integer scalar -> exact `a - p * floor(a / p)` with domain-aware bounds!
        sa = self._materialize_lag(sa)
        dom_span = max(self.prog.n, self.eff_vocab or 0, self.out_dim, p)
        n_terms = max(1, len(terms))
        bound_hi = n_terms * dom_span + abs(const_off) + p
        bound_lo = -bound_hi
        return self._emit_bounded_mod_mlp(sa, p, lo=bound_lo, hi=bound_hi)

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
            # Only apply 0.5 discrete midpoint pad when BOTH sides are exact integers/booleans
            # (never when comparing a real fraction/scaled count against an int like `majority`!)
            both_disc = (a.kind in ("int", "bool")) and (b.kind in ("int", "bool"))
            diff = vb - va - (self._anchor(0.5) if both_disc else 0.0)
            W_lg = np.stack([-diff, diff], axis=0)
            lr, sr = self._join_ready([a, b])
            return LinearStream(kind="logits", W=W_lg, domain=2, layer_ready=lr, sublayer_ready=sr)

        # Zero-MLP `bGDN` conv-difference comparison for `(< (prev x l_a) (prev x l_b))` on `bgdn`/`hybrid`!
        # Computes `1[x_{t-l_a} < x_{t-l_b}]` directly in `v_conv` + `output_norm` without materializing `(prev x)`!
        if (
            op == "<"
            and self.prog.arch in ("hybrid", "bgdn")
            and a.kind == "real"
            and b.kind == "real"
            and a.W.shape[0] == 1
            and b.W.shape[0] == 1
            and a.lag != b.lag
            and max(a.lag, b.lag) < self.conv_size
            and a.is_none_w is None
            and b.is_none_w is None
            and np.allclose(_pad_vec(a.W, self.d), _pad_vec(b.W, self.d), atol=1e-9)
        ):
            l_cmp = self._ready_attn_layer([a, b], "bgdn")
            hd = _HeadSpec(mixer="bgdn", A_log=3.0, dt_bias=5.0)
            hd.a_read = np.zeros(self.d, dtype=np.float64)
            hd.b_read = np.zeros(self.d, dtype=np.float64)
            c0 = np.zeros(self.conv_size, dtype=np.float64); c0[-1] = 1.0
            c_diff = np.zeros(self.conv_size, dtype=np.float64)
            c_diff[self.conv_size - 1 - b.lag] += 1.0
            c_diff[self.conv_size - 1 - a.lag] -= 1.0
            hd.k_reads.append(self._anchor(1.0)); hd.k_convs.append(c0.copy())
            hd.q_reads.append(self._anchor(1.0)); hd.q_convs.append(c0.copy())
            hd.B_entries.append((0, 0, 1.0))
            slot = self._alloc(1)[0]
            vx = _pad_vec(self._vec_of(a), self.d)
            G_cmp = 60.0
            # `v_0` active (+sqrt(D)) iff `diff > 0`, `v_1` active (+sqrt(D)) iff `diff < 0`, both 0 on tie `diff == 0`!
            # Writing ONLY `v_0` into `slot` gives exact `1.0` for `diff > 0` and `0.0` for `diff <= 0` (incl. t=0 & ties)!
            w_p = np.zeros(self.d, dtype=np.float64); w_p[slot] = 1.0
            w_z = np.zeros(self.d, dtype=np.float64)
            self._emit_ov_open(hd, G_cmp * vx, w_p, rho_pow=100)
            hd.v_convs.append(c_diff.copy())
            self._emit_ov_open(hd, -G_cmp * vx, w_z, rho_pow=100)
            hd.v_convs.append(c_diff.copy())
            self.layers[l_cmp].heads.append(hd)
            W_out = np.zeros((1, self.d), dtype=np.float64)
            W_out[0, slot] = 1.0
            return LinearStream(kind="bool", W=W_out, domain=2, layer_ready=l_cmp, sublayer_ready="mlp")

        # Zero-MLP `bGDN` bilinear boolean equality `(= bool_a bool_b)` via `q_hat @ B_h @ k_hat^T`!
        # Require `lag == 0` on both operands (conv zero-padding at `t < lag` would zero `q_hat`/`k_hat`).
        if (
            op == "="
            and self.prog.arch in ("hybrid", "bgdn")
            and a.kind == "bool"
            and b.kind == "bool"
            and a.W.shape[0] == 1
            and b.W.shape[0] == 1
            and a.lag == 0
            and b.lag == 0
            and a.is_none_w is None
            and b.is_none_w is None
        ):
            l_eq = self._ready_attn_layer([a, b], "bgdn")
            hd = _HeadSpec(mixer="bgdn", A_log=3.0, dt_bias=5.0)
            hd.a_read = np.zeros(self.d, dtype=np.float64)
            hd.b_read = np.zeros(self.d, dtype=np.float64)
            c0 = np.zeros(self.conv_size, dtype=np.float64); c0[-1] = 1.0
            ca_c = np.zeros(self.conv_size, dtype=np.float64); ca_c[self.conv_size - 1 - a.lag] = 1.0
            cb_c = np.zeros(self.conv_size, dtype=np.float64); cb_c[self.conv_size - 1 - b.lag] = 1.0
            va_b = _pad_vec(self._vec_of(a), self.d)
            vb_b = _pad_vec(self._vec_of(b), self.d)
            # 2-channel orthogonal indicator for bool `a` (q) and `b` (k) with signed XNOR `B_h = [[+1,-1],[-1,+1]]`:
            # `q_hat @ B_h @ k_hat^T = +1` iff `a == b` else `-1` -> exact ±0.5 write under `output_norm`!
            hd.q_reads.append(12.0 * (va_b - self._anchor(0.5))); hd.q_convs.append(ca_c.copy())
            hd.q_reads.append(12.0 * (self._anchor(0.5) - va_b)); hd.q_convs.append(ca_c.copy())
            hd.k_reads.append(12.0 * (vb_b - self._anchor(0.5))); hd.k_convs.append(cb_c.copy())
            hd.k_reads.append(12.0 * (self._anchor(0.5) - vb_b)); hd.k_convs.append(cb_c.copy())
            hd.B_entries.extend([(0, 0, 1.0), (0, 1, -1.0), (1, 0, -1.0), (1, 1, 1.0)])
            slot = self._alloc(1)[0]
            w_wr = np.zeros(self.d, dtype=np.float64); w_wr[slot] = 0.5
            self._emit_ov_open(hd, self._anchor(4.0), w_wr, rho_pow=100)
            hd.v_convs.append(c0.copy())
            self.layers[l_eq].heads.append(hd)
            W_out = np.zeros((1, self.d), dtype=np.float64)
            W_out[0, slot] = 1.0
            W_out[0] += self._anchor(0.5)
            return LinearStream(kind="bool", W=W_out, domain=2, layer_ready=l_eq, sublayer_ready="mlp")

        a = self._materialize_lag(a)
        b = self._materialize_lag(b)

        # Vector equality `(= u v)` -> `(and (vec-of (i L) (= (ref u i) (ref v i))))`
        if op == "=" and a.kind == "vec" and b.kind == "vec":
            L = a.W.shape[0]
            l = self._ready_mlp_layer([a, b])
            sum_slot = self._alloc(1)[0]
            Wa, Wb = self._mat_of(a), self._mat_of(b)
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
            slots = self._alloc(M_cl)
            W_lg = np.zeros((self.out_dim, self.d), dtype=np.float64)
            p_vecs = [self._vec_of(p) for p in preds]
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
        # Promote discrete-vs-const-int `(if cond discrete_stream c)` cleanly (including superposed codes!)
        if t_s.W.shape[0] > 1 and f_s.W.shape[0] == 1 and cf is not None and float(cf).is_integer():
            ci_f = int(round(cf))
            if 0 <= ci_f < t_s.W.shape[0]:
                if t_s.code_mat is not None and t_s.code_slots is not None:
                    C_code = t_s.code_mat
                    m_c = C_code.shape[1]
                    row_norm = math.sqrt(float(m_c)) if t_s.code_is_binary else 1.0
                    amp_in = (0.45 / row_norm) if t_s.from_bank0 else 1.0
                    out_slots = self._alloc(m_c)
                    vc = self._vec_of(cond)
                    for r in range(m_c):
                        vt_r = np.zeros(self.d, dtype=np.float64); vt_r[t_s.code_slots[r]] = 1.0 / amp_in
                        vf_r = self._anchor(float(C_code[ci_f, r]))
                        self._emit_mul_mlp(l, vc, vt_r - vf_r, out_slots[r], scale=1.0)
                    W_out = np.zeros((t_s.W.shape[0], self.d), dtype=np.float64)
                    for c_i in range(t_s.W.shape[0]):
                        for r in range(m_c):
                            w_r = np.zeros(self.d, dtype=np.float64)
                            w_r[out_slots[r]] = 1.0
                            w_r += self._anchor(float(C_code[ci_f, r]))
                            W_out[c_i] += (float(C_code[c_i, r]) / (row_norm ** 2)) * w_r
                    return LinearStream(
                        kind=t_s.kind, W=W_out, domain=t_s.domain, layer_ready=l + 1, sublayer_ready="attn",
                        superposed=True,
                    )
                W_f_oh = np.zeros((t_s.W.shape[0], self.d), dtype=np.float64)
                W_f_oh[ci_f] = self._anchor(1.0)
                f_s = LinearStream(kind=t_s.kind, W=W_f_oh, domain=t_s.domain, layer_ready=f_s.layer_ready, sublayer_ready=f_s.sublayer_ready)
        elif f_s.W.shape[0] > 1 and t_s.W.shape[0] == 1 and ct is not None and float(ct).is_integer():
            ci_t = int(round(ct))
            if 0 <= ci_t < f_s.W.shape[0]:
                W_t_oh = np.zeros((f_s.W.shape[0], self.d), dtype=np.float64)
                W_t_oh[ci_t] = self._anchor(1.0)
                t_s = LinearStream(kind=f_s.kind, W=W_t_oh, domain=f_s.domain, layer_ready=t_s.layer_ready, sublayer_ready=t_s.sublayer_ready)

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

