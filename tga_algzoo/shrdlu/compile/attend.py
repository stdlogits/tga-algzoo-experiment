"""Global attention (`attend`/`attend~`) and Q/K score lowering."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ... import shrdlu
from ...etaoin import asm
from .ir import (
    ATTN_SHARP,
    GATE_OPEN,
    CompileError,
    LinearStream,
    _HeadSpec,
    _as_num,
    _etf_frame,
    _hypercube_frame,
    _is_neg_inf,
    _normal_quantile,
    _pad_vec,
    _simplex_frame,
)


class _AttendMixin:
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
        if target_k is None or target_k < 1 or target_k >= self.prog.n:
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

        # General iterative `x_max`-masked peeling (`target_k + 1` bTGA layers, 0 MLPs, ANY `k >= 2`!)
        # Uses moderate key scaling (`0.25 * vx`) and realistic margins instead of 10^5-10^6 gains!
        G_mask = 2000.0
        eps_mask = 0.0010
        gamma_peel = 15000.0
        prev_max_s: LinearStream | None = None
        for _step in range(target_k):
            deps_p = [score_s] + ([prev_max_s] if prev_max_s is not None else [])
            l_p = self._ready_attn_layer(deps_p, "btga")
            hd = _HeadSpec(mixer="btga")
            vx = self._vec_of(score_s)
            hd.q_reads.append(self._anchor(4.0))
            hd.gammas.append(gamma_peel)
            hd.gamma_inv_sqrt_D.append(False)
            hd.k_reads.append(0.25 * vx + self._anchor(1.0))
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
        hd_f.k_reads.append(0.25 * vx_f + self._anchor(1.0))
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
        """Distribution-free exact pairwise comparison lowering for `(attend (j) 0 (if (< (at j k) q) 1.0 0.0))`:
        - When `n <= 20` and `pos` is available (`btga ape`):
          L0 broadcasts `k_0..k_{n-1}` (via `n` 1-channel `D=1` gather heads) plus 1 self-copy head
          (so both `q_i` and `k_c` share the exact same L0 RMSNorm monotonicity!).
          L1 computes `sum_{c=0}^{n-1} sigmoid(S * (q_i - k_c)) / n` in 1 uniform head (0 Q/K, `n` OVs, 0 MLPs!).
          100% distribution-free (works on N(0,1), shifted N(mu, sigma), Uniform, skewed, clustered) with 0 MLPs!
        - When `n > 20` or `NoPE`: runtime-centered empirical-mean quantile comparison (never assumes mean=0!).
        """
        vq = self._vec_of(q_s)
        vk = self._vec_of(k_s)
        same_stream = bool(np.allclose(vq, vk, atol=1e-9))
        n = self.prog.n

        # Path 1: Distribution-free exact pairwise broadcast + OV sigmoids (0 MLPs!)
        pos_s = self.env.get("pos")
        if (
            self.prog.arch == "btga"
            and self.prog.ape
            and self.prog.bidirectional
            and n <= 20
            and pos_s is not None
            and pos_s.W.shape[0] == n
        ):
            l0 = self._ready_attn_layer([q_s, k_s, pos_s], "btga")
            k_slots = self._alloc(n)
            self_slot = self._alloc(1)[0]
            # Continuous broadcast slots must stay exact (`self_slot == k_slots[i]` with zero bank_0 overlap!)
            self._soft_margin_slots.update(k_slots)
            self._soft_margin_slots.add(self_slot)
            vk_p = _pad_vec(vk, self.d)
            vq_p = _pad_vec(vq, self.d)

            # L0 broadcast heads `c = 0..n-1`: D=1 exact positional gather of `k_c` into `k_slots[c]`
            if pos_s.is_circle and pos_s.circle_slots is not None:
                c0_sl, c1_sl = pos_s.circle_slots
                amp_p = 0.45
                thetas = 2.0 * math.pi * (np.arange(n, dtype=np.float64) + 0.5) / n
                cos_sep = math.cos(2.0 * math.pi / n)
                thresh = 0.5 * (1.0 + cos_sep)
                g_pos = 18.0 / max(1e-3, 1.0 - thresh)
                for c in range(n):
                    hd_c = _HeadSpec(mixer="btga")
                    dot_c = np.zeros(self.d, dtype=np.float64)
                    dot_c[c0_sl] = math.cos(float(thetas[c])) / amp_p
                    dot_c[c1_sl] = math.sin(float(thetas[c])) / amp_p
                    hd_c.q_reads.append(self._anchor(4.0))
                    hd_c.gammas.append(24.0)
                    hd_c.gamma_inv_sqrt_D.append(False)
                    hd_c.k_reads.append(g_pos * (dot_c - self._anchor(thresh)))
                    hd_c.B_entries.append((0, 0, 1.0))
                    w_c = np.zeros(self.d, dtype=np.float64); w_c[k_slots[c]] = 1.0
                    self._emit_ov_open(hd_c, vk_p, w_c, rho_pow=1)
                    self.layers[l0].heads.append(hd_c)
                # Self-copy head (`j == i` via 2D circle `B = I_2`): puts `q_i` through exact same L0 RMSNorm!
                hd_self = _HeadSpec(mixer="btga")
                alpha_c = 0.08
                gm_self = 28.0 / max(1e-3, 1.0 - cos_sep)
                for idx_r, sl_p in enumerate((c0_sl, c1_sl)):
                    v_p = np.zeros(self.d, dtype=np.float64); v_p[sl_p] = alpha_c / amp_p
                    hd_self.q_reads.append(v_p)
                    hd_self.gammas.append(gm_self)
                    hd_self.gamma_inv_sqrt_D.append(False)
                    hd_self.k_reads.append(v_p.copy())
                    hd_self.B_entries.append((idx_r, idx_r, 1.0))
                w_self = np.zeros(self.d, dtype=np.float64); w_self[self_slot] = 1.0
                self._emit_ov_open(hd_self, vq_p, w_self, rho_pow=1)
                self.layers[l0].heads.append(hd_self)
            else:
                Wp = self._mat_of(pos_s)
                thresh = (1.0 - 1.0 / pos_s.code_mat.shape[1]) if (pos_s.code_mat is not None) else 0.5
                g_pos = 18.0 / max(1e-3, 1.0 - thresh)
                for c in range(n):
                    hd_c = _HeadSpec(mixer="btga")
                    hd_c.q_reads.append(self._anchor(4.0))
                    hd_c.gammas.append(24.0)
                    hd_c.gamma_inv_sqrt_D.append(False)
                    hd_c.k_reads.append(g_pos * (_pad_vec(Wp[c], self.d) - self._anchor(thresh)))
                    hd_c.B_entries.append((0, 0, 1.0))
                    w_c = np.zeros(self.d, dtype=np.float64); w_c[k_slots[c]] = 1.0
                    self._emit_ov_open(hd_c, vk_p, w_c, rho_pow=1)
                    self.layers[l0].heads.append(hd_c)
                hd_self = _HeadSpec(mixer="btga")
                if pos_s.code_mat is not None and pos_s.code_slots is not None:
                    self._emit_hypercube_eq_qk(hd_self, pos_s, pos_s, scale=28.0)
                else:
                    for c in range(n):
                        rv = 4.0 * _pad_vec(Wp[c], self.d)
                        hd_self.q_reads.append(rv)
                        hd_self.gammas.append(24.0)
                        hd_self.gamma_inv_sqrt_D.append(False)
                        hd_self.k_reads.append(rv.copy())
                        hd_self.B_entries.append((c, c, 1.0))
                w_self = np.zeros(self.d, dtype=np.float64); w_self[self_slot] = 1.0
                self._emit_ov_open(hd_self, vq_p, w_self, rho_pow=1)
                self.layers[l0].heads.append(hd_self)

            # L1 uniform heads (0 Q/K, `n` pairwise const-v OV sigmoids + 1 scale-matched unit OV, 0 MLPs!):
            # Split across `ceil((n+1)/2)` heads of width `D = 2` (matching L0's `D = 2` self-copy head!)
            # Both `rk_slot` and `unit_slot` share the exact same `mean_j(rho_1 / rms_1(x_j))` factor, so
            # the factor cancels identically across ALL input distributions (N(0,1), shifted N(mu,sigma), Uniform)!
            l1 = self._ready_attn_layer(
                [LinearStream("real", np.zeros((1, self.d)), layer_ready=l0, sublayer_ready="mlp")], "btga"
            )
            rk_slot, unit_slot = self._alloc(2)
            is_disc_rank = q_s.kind in ("int", "bool") or k_s.kind in ("int", "bool")
            S_cmp = 40.0 if is_disc_rank else 520.0
            w_rk = np.zeros(self.d, dtype=np.float64); w_rk[rk_slot] = 1.0 / float(n)
            v_self = np.zeros(self.d, dtype=np.float64); v_self[self_slot] = 1.0
            ov_items: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for c in range(n):
                v_kc = np.zeros(self.d, dtype=np.float64); v_kc[k_slots[c]] = 1.0
                diff_c = (v_self - v_kc) if less_than else (v_kc - v_self)
                if is_disc_rank:
                    # Exact discrete strict inequality `k < q  <==>  q - k - 0.5 > 0` (handles ALL ties cleanly!)
                    diff_c = diff_c - self._anchor(0.5)
                ov_items.append((S_cmp * diff_c, self._anchor(1.0), w_rk))
            w_u = np.zeros(self.d, dtype=np.float64); w_u[unit_slot] = 1.0
            ov_items.append((np.zeros(self.d, dtype=np.float64), self._anchor(1.0), 2.0 * w_u))
            chunk_d = 2 if (pos_s.is_circle and pos_s.circle_slots is not None) else max(2, len(ov_items))
            for i_st in range(0, len(ov_items), chunk_d):
                hd1 = _HeadSpec(mixer="btga")
                for g_v, v_v, w_v in ov_items[i_st : i_st + chunk_d]:
                    self._emit_ov_tagged(hd1, g_v, v_v, w_v, rho_pow=1)
                self.layers[l1].heads.append(hd1)
            self._int_margin_slots.add(rk_slot)
            self._int_margin_slots.add(unit_slot)
            W_out = np.zeros((1, self.d), dtype=np.float64)
            W_out[0, rk_slot] = 1.0
            u_vec = np.zeros(self.d, dtype=np.float64)
            u_vec[unit_slot] = 1.0
            if same_stream and not is_disc_rank:
                W_out[0, unit_slot] = -0.5 / float(n)
            return LinearStream(kind="real", W=W_out, layer_ready=l1, sublayer_ready="mlp", unit_w=u_vec)

        # Path 2 (`n > 20` or NoPE): runtime-centered quantile comparison (subtracts empirical `mean(k)` in L0!)
        l0_m = self._ready_attn_layer([k_s], "btga")
        mu_slot = self._alloc(1)[0]
        hd_mu = _HeadSpec(mixer="btga")
        w_mu = np.zeros(self.d, dtype=np.float64); w_mu[mu_slot] = 1.0
        self._emit_ov_open(hd_mu, _pad_vec(vk, self.d), w_mu, rho_pow=1)
        self.layers[l0_m].heads.append(hd_mu)
        v_mu = np.zeros(self.d, dtype=np.float64); v_mu[mu_slot] = 1.0
        vk_c = _pad_vec(vk, self.d) - v_mu
        vq_c = _pad_vec(vq, self.d) - v_mu

        B_bins = 12
        M_cuts = B_bins - 1
        thetas = np.array([_normal_quantile((m + 1.0) / B_bins) for m in range(M_cuts)], dtype=np.float64)
        l_q = self._ready_attn_layer(
            [LinearStream("real", np.zeros((1, self.d)), layer_ready=l0_m, sublayer_ready="mlp")], "btga"
        )
        gt_slots = self._alloc(M_cuts)
        self._small_write_slots.update(gt_slots)
        hd_q = _HeadSpec(mixer="btga")
        for m, th in enumerate(thetas):
            g_m = 400.0 * (_pad_vec(vk_c, self.d) - self._anchor(float(th)))
            w_m = np.zeros(self.d, dtype=np.float64); w_m[gt_slots[m]] = 1.0
            self._emit_ov_tagged(hd_q, g_m, self._anchor(1.0), w_m, rho_pow=1)
        self.layers[l_q].heads.append(hd_q)

        l_agg = self._ready_attn_layer(
            [q_s, LinearStream("real", np.zeros((1, self.d)), layer_ready=l_q, sublayer_ready="mlp")], "btga"
        )
        bin_w: list[np.ndarray] = []
        for m in range(B_bins):
            bw = np.zeros(self.d, dtype=np.float64)
            if m == 0:
                bw += self._anchor(1.0); bw[gt_slots[0]] -= 1.0
            elif m == B_bins - 1:
                bw[gt_slots[M_cuts - 1]] += 1.0
            else:
                bw[gt_slots[m - 1]] += 1.0; bw[gt_slots[m]] -= 1.0
            bin_w.append(bw)
        hd_agg = _HeadSpec(mixer="btga")
        rk_slot = self._alloc(1)[0]
        w_wr = np.zeros(self.d, dtype=np.float64); w_wr[rk_slot] = 1.0
        vq_cp = _pad_vec(vq_c, self.d)
        for m in range(M_cuts):
            if less_than:
                g_m = 400.0 * (vq_cp - self._anchor(float(thetas[m])))
                v_m = _pad_vec(bin_w[m], self.d)
            else:
                g_m = 400.0 * (self._anchor(float(thetas[m])) - vq_cp)
                v_m = _pad_vec(bin_w[m + 1], self.d)
            self._emit_ov_tagged(hd_agg, g_m, v_m, w_wr, rho_pow=1)
        self.layers[l_agg].heads.append(hd_agg)
        self._soft_margin_slots.add(rk_slot)
        W_out = np.zeros((1, self.d), dtype=np.float64); W_out[0, rk_slot] = 1.0
        return LinearStream(kind="real", W=W_out, layer_ready=l_agg, sublayer_ready="mlp")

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

        # 11. Soft proximity `(=~ q (at j k) [w])` and soft order `(<~ a b [w])` in score:
        #     Runtime-centered by empirical `mean(k)` in a preceding uniform OV (never hardcoded to mean 0!)
        #     and spanning `[-5*w, +5*w]` around the empirical center!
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
                    # Subtract runtime empirical `mean(k)` so `=~`/`<~` is shift-invariant across distributions!
                    l_c = self._ready_attn_layer([k_s], "btga")
                    mu_slot = self._alloc(1)[0]
                    hd_mu = _HeadSpec(mixer="btga")
                    w_mu = np.zeros(self.d, dtype=np.float64); w_mu[mu_slot] = 1.0
                    self._emit_ov_open(hd_mu, _pad_vec(self._vec_of(k_s), self.d), w_mu, rho_pow=1)
                    self.layers[l_c].heads.append(hd_mu)
                    mu_s = LinearStream("real", np.zeros((1, self.d)), layer_ready=l_c, sublayer_ready="mlp")
                    deps_out.extend([q_s, k_s, mu_s])
                    v_mu = np.zeros(self.d, dtype=np.float64); v_mu[mu_slot] = 1.0
                    vq = _pad_vec(self._vec_of(q_s), self.d) - v_mu
                    vk = _pad_vec(self._vec_of(k_s), self.d) - v_mu
                    M_b = 12
                    span = max(3.0, 3.0 * w_val)
                    grid = np.linspace(-span, span, M_b)
                    q0, k0 = len(hd.q_reads), len(hd.k_reads)
                    for m in range(M_b):
                        hd.q_reads.append(6.0 * (vq - self._anchor(float(grid[m]))))
                        hd.gammas.append(abs(scale))
                        hd.gamma_inv_sqrt_D.append(soft)
                        hd.k_reads.append(6.0 * (vk - self._anchor(float(grid[m]))))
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

        # Hard `argmax-of` / tie-breaker: shifted `SiLU(0.15 * v + 2.0)` + norm-ref `SiLU(4.0)`!
        # Stays strictly monotone increasing down to `v > -21.8` (eliminates SiLU fold-back on N(-6, 1)!)
        has_other_k = len(hd.k_reads) > 0
        if not has_other_k:
            a_v = 0.15
            c_v = 2.0
            hd.q_reads.append(self._anchor(4.0))
            hd.gammas.append(2500.0 * abs(scale))
            hd.gamma_inv_sqrt_D.append(False)
            hd.q_amps.append(4.0)
            hd.k_reads.append(a_v * v + self._anchor(c_v))
            hd.k_amps.append(2.0)
            hd.k_ref_channels.add(len(hd.k_reads))
            hd.k_reads.append(self._anchor(4.0))
            hd.k_amps.append(4.0)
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

