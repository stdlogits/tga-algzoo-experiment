"""Local history (`prev`/bGDN convs), causal scans, associative dicts, and finite group scans."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ... import shrdlu
from .ir import (
    ATTN_SHARP,
    GATE_OPEN,
    CompileError,
    CompiledDict,
    LinearStream,
    _HeadSpec,
    _as_num,
    _hypercube_frame,
    _pad_vec,
    _silu_inv,
    _silu_inv_neg,
    _simplex_frame,
)


class _ScanMixin:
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
            # Gate off positions `i < k` cleanly using `pos >= k` (works on both exact AND superposed `pos`!)
            g_valid = np.zeros(self.d, dtype=np.float64)
            have_linear_valid = False
            if not pos_s.superposed:
                for t in range(k, n):
                    g_valid += Wp[t]
                g_vec = 20.0 * (g_valid - self._anchor(0.5))
                have_linear_valid = True
            elif pos_s.scalar_w is not None:
                # Superposed `pos` with linear scalar view (e.g. hypercube `pos`): `pos >= k` iff `pos - (k - 0.5) > 0`!
                v_pos_sc = _pad_vec(pos_s.scalar_w[0], self.d)
                g_vec = 20.0 * (v_pos_sc - self._anchor(k - 0.5))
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
                if have_linear_valid and K_w >= 2 and c_pad is not None and float(c_pad).is_integer() and 0 <= int(c_pad) < K_w:
                    # 0-unit pad for discrete `prev` on `btga ape`: at `pos < k`, `fetched` is gated to 0,
                    # so adding `(1 - valid) * e_{c_pad}` sets `pos < k` to exact one-hot `c_pad` in 0 MLPs!
                    W_out_p = W_out.copy()
                    W_out_p[int(c_pad)] += self._anchor(1.0) - _pad_vec(g_valid, self.d)
                    return LinearStream(kind=src.kind, W=W_out_p, domain=src.domain, layer_ready=l, sublayer_ready="mlp")
                if c_pad is None or abs(c_pad) > 1e-12 or (not have_linear_valid):
                    if have_linear_valid:
                        cond_valid = LinearStream(kind="bool", W=_pad_vec(g_valid, self.d)[None, :], domain=2)
                    else:
                        # Compute exact `valid = (not (< pos k))` via scalar pos comparison when `pos` is superposed
                        cond_lt = self._compile_cmp("<", "pos", k, env, sints)
                        cond_valid = LinearStream(
                            kind="bool", W=(self._anchor(1.0) - self._vec_of(cond_lt))[None, :], domain=2,
                            layer_ready=cond_lt.layer_ready, sublayer_ready=cond_lt.sublayer_ready,
                        )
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
        ref_amp = 60.0
        w_p = np.zeros(self.d, dtype=np.float64); w_p[slot] = ref_amp
        w_n = np.zeros(self.d, dtype=np.float64); w_n[slot] = -ref_amp
        self._emit_ov_open(hd, v_src, w_p, rho_pow=100)
        hd.v_convs.append(ck.copy())
        self._emit_ov_open(hd, -v_src, w_n, rho_pow=100)
        hd.v_convs.append(ck.copy())
        hd.bgdn_ref_ch = len(hd.ov_units)
        hd.bgdn_ref_amp = ref_amp
        c_ref_s = np.zeros(self.conv_size, dtype=np.float64); c_ref_s[-1] = _silu_inv(ref_amp) / 4.0
        self._emit_ov_open(hd, self._anchor(4.0), np.zeros(self.d, dtype=np.float64), rho_pow=100)
        hd.v_convs.append(c_ref_s)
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
        ref_amp = 60.0
        w_p = np.zeros(self.d, dtype=np.float64); w_p[slot] = ref_amp
        w_n = np.zeros(self.d, dtype=np.float64); w_n[slot] = -ref_amp
        self._emit_ov_open(hd, v_src, w_p, rho_pow=100)
        hd.v_convs.append(cv.copy())
        self._emit_ov_open(hd, -v_src, w_n, rho_pow=100)
        hd.v_convs.append(cv.copy())
        hd.bgdn_ref_ch = len(hd.ov_units)
        hd.bgdn_ref_amp = ref_amp
        c_ref_l = np.zeros(self.conv_size, dtype=np.float64); c_ref_l[-1] = _silu_inv(ref_amp) / 4.0
        self._emit_ov_open(hd, self._anchor(4.0), np.zeros(self.d, dtype=np.float64), rho_pow=100)
        hd.v_convs.append(c_ref_l)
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

        # Scale `ref_amp` to dominate large-amplitude scalar streams (avoids RMSNorm compression on `(* 15 x)`!)
        val_amp_est = 1.0
        if val_s.W.shape[0] == 1:
            # Estimate typical magnitude of `val_s` in residual coords
            vv_est = self._vec_of(val_s)
            if self.val_embed_slots:
                val_amp_est = max(
                    1.0,
                    sum(abs(float(vv_est[s])) * v_e for s, v_e in self.val_embed_slots.items() if s < vv_est.shape[0])
                    + abs(float(vv_est[0])) * self._bias_amp,
                )
        base_ref = 200.0 if beta <= 0.0015 else 60.0
        ref_amp = max(base_ref, min(600.0, 25.0 * val_amp_est))
        y_t0 = ref_amp
        y_t1 = max(1e-4, (1.0 - r_eff) * ref_amp)
        z_t0 = _silu_inv(y_t0)
        z_t1 = _silu_inv(y_t1)
        ref_in_amp = 4.0
        c_ref = np.zeros(self.conv_size, dtype=np.float64)
        c_ref[-1] = z_t0 / ref_in_amp
        c_ref[-2] = (z_t1 - z_t0) / ref_in_amp
        hd.bgdn_ref_ch = len(hd.ov_units)
        hd.bgdn_ref_amp = ref_amp
        self._emit_ov_open(hd, self._anchor(ref_in_amp), np.zeros(self.d, dtype=np.float64), rho_pow=100)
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
        """Exact 1-layer bGDN hard latch, using general K-class simplex + dynamic Block AttnRes readout router
        for ANY `K >= 2` write classes (`(< in 2)` -> d=3, ov=1; `(< in 3)` -> d=4, ov=2; `(< in 4)` -> d=5, ov=3)!"""
        K_l = getattr(self, "_latch_k", None)
        can_dynamic_latch = False
        if (
            is_final
            and K_l is not None
            and val_s.from_bank0
            and write_s.from_bank0
            and val_s.lag == 0
            and write_s.lag == 0
            and self.out_dim == K_l + 1
            and self.prog.none_class_index == K_l
            and (init_s is None or self._is_const_none(init_s))
            and not self.layers
            and "in" in self.env
        ):
            # Soundness check: verify `write_s` matches exact `w_slot` write indicator AND `val_s` matches `in` on 0..K_l-1!
            w_exp = np.zeros(self.d, dtype=np.float64)
            w_exp[self._latch_w_slot] = 0.5 / self._latch_amp
            w_exp[0] = 0.5 / self._bias_amp
            in_s = self.env["in"]
            can_dynamic_latch = bool(
                np.allclose(_pad_vec(self._vec_of(write_s), self.d), w_exp, atol=1e-5)
                and val_s.W.shape[0] >= K_l
                and np.allclose(self._mat_of(val_s)[:K_l], self._mat_of(in_s)[:K_l], atol=1e-5)
            )
        if can_dynamic_latch:
            v_slots = self._latch_v_slots
            w_slot = self._latch_w_slot
            amp = self._latch_amp
            S_l = self._latch_simplex  # [K_l, K_l - 1], exact unit L2 norm on every vertex!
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

            if K_l == 2:
                # 1 OV channel: `_simplex_frame(2)` has `S_l[0] = [+1], S_l[1] = [-1]`, so
                # `SiLU(+4) > 0` on class 0, `SiLU(-1.28) < 0` on class 1, `0` before first write!
                v_read = 4.0 * W_v[0] - 1.28 * W_v[1]
                w_wr = np.zeros(self.d, dtype=np.float64); w_wr[v_slots[0]] = amp
                self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), v_read, w_wr, rho_pow=100)
                hd.v_convs.append(c0.copy())
            else:
                # General K >= 3: `K - 1` small-α signed-SiLU OV channels write `amp * S_l[c]` into `v_slots`!
                # Since `||S_l[c]||_2 == 1.0` for all `c`, `output_norm` preserves exact simplex directions with 0 ref channels!
                alpha_l = 0.06
                for r in range(K_l - 1):
                    v_r = np.zeros(self.d, dtype=np.float64)
                    v_r[v_slots[r]] = alpha_l / amp
                    w_wr = np.zeros(self.d, dtype=np.float64)
                    w_wr[v_slots[r]] = amp
                    self._emit_ov_tagged(hd, self._anchor(GATE_OPEN), v_r, w_wr, rho_pow=100)
                    hd.v_convs.append(c0.copy())
            self.layers[l].heads.append(hd)

            # Dynamic Block AttnRes readout router over `[bank_0, bank_1]`:
            # On write (`in < K_l`): `w_slot = +amp` -> selects `bank_0` (exact current `S_l[c]`, `anchor = A0`).
            # On ignore (`in >= K_l`): `w_slot = -amp` -> selects `0.5 * bank_0 + 0.5 * bank_1` (`0.5 * S_l[c_last]` or `0`!).
            rms_0_i = math.sqrt((self._bias_amp ** 2 + amp ** 2) / self.d)
            q_ro = np.zeros(self.d, dtype=np.float64)
            q_ro[w_slot] = 40.0
            l0_ign = -40.0 * amp / rms_0_i
            b_ro = np.array([0.0, l0_ign], dtype=np.float64)
            self._custom_readout_router = (q_ro, b_ro)
            self._skip_pack_for_custom_router = True

            # Concave simplex readout on `(anchor, v_slots)`:
            # On active class `c`: `S_l[c] · v / amp = +1.0` (on write) or `+0.5` (on ignore after write) vs `<= 0.5*(-1/(K-1))`!
            # Subtracting `0.25 * anchor / A0` puts all active classes at `>= +0.25` (when written) and `<= -0.25` (when `'none`),
            # while `'none` class logit stays identically `0`!
            W_lg = np.zeros((K_l + 1, self.d), dtype=np.float64)
            for c in range(K_l):
                W_lg[c, list(v_slots)] = S_l[c] / amp
                W_lg[c, 0] = -0.5 / self._bias_amp
            return LinearStream(kind="logits", W=W_lg, domain=K_l + 1, layer_ready=l, sublayer_ready="mlp")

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

