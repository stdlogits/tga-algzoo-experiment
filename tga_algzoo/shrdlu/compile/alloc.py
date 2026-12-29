"""Embedding initialization, residual slot/layer allocation, and low-level MLP/OV emitters."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from dataclasses import replace

from ... import shrdlu
from ...etaoin import asm
from .analysis import analyze_program, simplify_program_body
from .ir import (
    BIAS_AMP,
    STEP_GAIN,
    VAL_EMBED_AMP,
    CompileError,
    LinearStream,
    _HeadSpec,
    _LayerBuilder,
    _etf_frame,
    _hypercube_frame,
    _pad_vec,
    _simplex_frame,
    _thomson_frame,
)


class _AllocMixin:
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
            expanded = shrdlu.expand_macros(prog)
        except SyntaxError as exc:
            raise CompileError(f"invalid shrdlu program: {exc}") from exc

        issues = shrdlu.check_program(prog, vocab_size=self.eff_vocab)
        if issues:
            raise CompileError("invalid shrdlu program: " + "; ".join(issues))

        # Stage 1: Pure algebraic AST simplification before usage analysis & lowering
        self.prog = replace(expanded, body=simplify_program_body(expanded.body))
        self._usage = analyze_program(self.prog, self.eff_vocab)
        self._cse_cache: dict[Any, LinearStream] = {}
        self._val_embed_amp = VAL_EMBED_AMP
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
        latch_k = self._usage["tok_latch_k"]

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
            elif latch_k is not None and latch_k >= 2:
                # General K-class latch quotient `{0}, ..., {K-1}, {K..V-1}` with aligned
                # `(K-1 simplex value slots, is_write slot)`!
                # Enables (K-1)-channel bGDN latch + dynamic Block AttnRes readout router in d = K + 1
                # for ANY K >= 2 (`(< in 2)` -> d=3, ov=1; `(< in 3)` -> d=4, ov=2; `(< in 4)` -> d=5, ov=3)!
                K_l = latch_k
                S_l = _simplex_frame(K_l)  # [K_l, K_l - 1], exact unit L2 norm on every vertex!
                v_slots = self._alloc(K_l - 1)
                w_slot = self._alloc(1)[0]
                amp = 0.45
                self.embed_vecs = np.zeros((V, self.d), dtype=np.float64)
                self.embed_vecs[:, 0] = self._bias_amp
                for c in range(K_l):
                    self.embed_vecs[c, v_slots] = amp * S_l[c]
                    self.embed_vecs[c, w_slot] = +amp
                for t in range(K_l, V):
                    self.embed_vecs[t, v_slots] = 0.0
                    self.embed_vecs[t, w_slot] = -amp
                # Exact 0/1 indicator rows for classes 0..K_l-1 and ignore {K_l..V-1}
                W_tok = np.zeros((V, self.d), dtype=np.float64)
                w01 = np.zeros(self.d, dtype=np.float64)
                w01[w_slot] = 0.5 / amp
                w01[0] = 0.5 / self._bias_amp
                for c in range(K_l):
                    row = np.zeros(self.d, dtype=np.float64)
                    row[v_slots] = ((K_l - 1.0) / K_l) * (S_l[c] / amp)
                    row += (1.0 / K_l) * w01
                    W_tok[c] = row
                w_ign = self._anchor(1.0) - w01
                for t in range(K_l, V):
                    W_tok[t] = w_ign / max(1, V - K_l)
                self._latch_k = K_l
                self._latch_v_slots = tuple(v_slots)
                self._latch_w_slot = w_slot
                self._latch_amp = amp
                self._latch_simplex = S_l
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
            v_amp = self._val_embed_amp
            self.val_embed_slots[x_slot] = v_amp
            if not self.prog.ape:
                self.val_bias_slots[0] = self._bias_amp
            W_x = np.zeros((1, self.d), dtype=np.float64)
            W_x[0, x_slot] = 1.0 / v_amp
            self.env["x"] = LinearStream(kind="real", W=W_x, from_bank0=True)
            sig_sq += v_amp ** 2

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
                and (not self._usage["uses_prev_btga"])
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
            unit_w=s.unit_w,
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
        c = 8.0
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

