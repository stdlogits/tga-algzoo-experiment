"""LM-scale prompt/behavior-scoped mechanistic decompiler (`tga_algzoo/lm_decompile.py`).

Scales derivation-first decompilation (`docs/decompiler.md`) to large `btga` / `hybrid` / `bgdn`
language models (`d >= 256`, `V >= 10k`, `L >= 8`, heterogeneous per-layer `(H_l, D_l)` and
optional banked depth routing):

1. **RelP Subcircuit Localization:** Runs a single GPU/CPU `relp.relp_attribution` pass (optionally
   scoped to target positions `pos_mask`) to isolate the sparse active heads and MLP units, and
   verifies subcircuit faithfulness via causal ablation of all excluded units.
2. **Derivation-First Circuit Lifting (zero search, zero O(V^2) tables):**
   - `bGDN` heads: conv lag structure (`shift`), sharp-reset `latch` (`alpha -> 0` trigger classes
     with held-out causal `alpha` patching vs random-token control), negative-eigenvalue `beta > 1.2`
     over-erase/reflection triggers (with held-out causal `beta` patching), associative `kv-store`/
     `kv-get` (`O(B*T^2)` observed-pair `q_routed · k` matching + decay), and long-memory `accum~`.
   - `bTGA` heads: conditional induction (`(= tok (key (shift 1 tok)))` + BOS `'none` sink, verified
     by held-out attention-kernel patching vs wrong-lag control), duplicate-token matching, local
     positional windows / `ema~`, and honest `(?)` for dense semantic heads.
   - Late MLPs & readout: `W_U`-null-space `scale-temp` via `G_U = W_U^T W_U` (`[d, d]`), sparse
     `W_U` `(combine (boost/suppress ...))` rules, and honest `(?)` for dense residual clouds.
3. **Standalone `.shrdlu` + Provenance Sidecar:** Emits a parseable `shrdlu` program (with zero
   layer/head/unit IDs) alongside structured provenance, DOF compression, causal KL, and control scores.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import asm, interp, relp, shrdlu
from .decompile import _round_clean

EPS = asm.EPS


@dataclass
class LMDecompileConfig:
    """Knobs for LM-scale RelP subcircuit localization and circuit lifting."""

    top_k_heads: int = 12              # top RelP mixer heads to inspect and lift
    top_k_mlps: int = 24               # top RelP MLP units to inspect for sparse combine / scale-temp
    min_relp_frac: float = 0.01        # skip heads with < 1% of max head RelP
    min_induction_mass: float = 0.12   # minimum mean attention on induction keys (when matches exist)
    min_copy_boost: float = 0.25       # minimum logit-copy hit rate on matched induction positions
    max_reset_tokens: int = 12         # cap explicit trigger-token set size (DOF compression!)
    verify_subcircuit: bool = True     # measure causal KL/agreement of keeping only the top subcircuit
    device: str | torch.device | None = None
    dtype: torch.dtype = torch.float32
    seed: int = 0


@dataclass
class LMCircuitEntry:
    """One inspected head or MLP bank in the LM subcircuit."""

    name: str
    layer: int
    sublayer: str                      # "bgdn" | "btga" | "mlp"
    head: int | None
    kind: str                          # latch | kv-get | shift | induction | dup-copy | local-win | ema~ | over-erase | scale-temp | combine-rule | hole
    expr: Any
    relp_score: float
    bank_dof: int
    expr_dof: int
    causal_kl: float | None = None
    control_kl: float | None = None
    ablate_kl: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    is_hole: bool = False
    notes: str = ""


@dataclass
class LMDecompileResult:
    """LM-scale decompilation output: standalone `.shrdlu` program + rich provenance & metrics."""

    program: shrdlu.Program
    text: str
    circuits: list[LMCircuitEntry]
    subcircuit_metrics: dict[str, Any]
    stats: dict[str, Any]


def _kl_and_agree(
    base_logits: torch.Tensor,
    alt_logits: torch.Tensor,
    pos_mask: torch.Tensor | None = None,
    *,
    chunk_size: int = 256,
) -> tuple[float, float]:
    """Compute `(mean_KL(base || alt), top1_agreement)` memory-safely (mask-first, chunked, MPS-safe)."""
    b_t = base_logits.detach()
    a_t = alt_logits.detach()
    if pos_mask is not None and b_t.ndim == 3:
        m = pos_mask.to(device=b_t.device).bool()
        if m.any():
            b_flat = b_t[m]
            a_flat = a_t[m]
        else:
            b_flat = b_t.reshape(-1, b_t.shape[-1])
            a_flat = a_t.reshape(-1, a_t.shape[-1])
    else:
        b_flat = b_t.reshape(-1, b_t.shape[-1])
        a_flat = a_t.reshape(-1, a_t.shape[-1])
    n_tok = int(b_flat.shape[0])
    if n_tok == 0:
        return 0.0, 1.0
    # Use fp64 on CPU, fp32 on GPU/MPS (MPS lacks fp64); chunk over positions to stay O(chunk * V).
    calc_dt = torch.float64 if b_flat.device.type == "cpu" else torch.float32
    kl_sum = 0.0
    ag_sum = 0.0
    for s in range(0, n_tok, chunk_size):
        bc = b_flat[s : s + chunk_size].to(calc_dt)
        ac = a_flat[s : s + chunk_size].to(calc_dt)
        lp = F.log_softmax(bc, dim=-1)
        lq = F.log_softmax(ac, dim=-1)
        kl_sum += float((lp.exp() * (lp - lq)).sum(-1).sum().item())
        ag_sum += float((bc.argmax(-1) == ac.argmax(-1)).sum().item())
    return max(0.0, kl_sum / n_tok), ag_sum / n_tok


def _last_match_or_bos(mask: np.ndarray) -> np.ndarray:
    """Vectorized `[Bv, T, T]` attention weights putting 1.0 on the latest matched key or BOS (0)."""
    T = mask.shape[-1]
    idx_k = np.arange(T, dtype=np.int64)[None, None, :]
    last_m = np.where(mask, idx_k, -1).max(axis=-1)
    tgt_k = np.where(last_m >= 0, last_m, 0)
    A = np.zeros(mask.shape, dtype=np.float32)
    np.put_along_axis(A, tgt_k[:, :, None], 1.0, axis=-1)
    return A


def _tok_label(tid: int, decode_token: Callable[[int], str] | None) -> str:
    if decode_token is None:
        return str(tid)
    try:
        s = decode_token(int(tid))
        return repr(s)
    except Exception:
        return str(tid)


def _in_tok_expr(tok_ids: list[int]) -> Any:
    """Build concise `(or (= tok c0) (= tok c1) ...)` (or single `(= tok c0)`)."""
    if len(tok_ids) == 1:
        return ["=", "tok", int(tok_ids[0])]
    return ["or", *[["=", "tok", int(t)] for t in tok_ids]]


def _conv_lag_summary(conv_w: np.ndarray) -> tuple[int, float]:
    """Return `(dominant_lag, dominant_energy_frac)` across `[D, K]` conv weights of a head."""
    # Sum squared energy per tap across channels D
    e = np.sum(conv_w.astype(np.float64) ** 2, axis=0)  # [K], index K-1 is lag 0
    tot = float(e.sum())
    if tot < 1e-12:
        return 0, 0.0
    K = len(e)
    top = int(np.argmax(e))
    return int(K - 1 - top), float(e[top] / tot)


def _head_bank_dof(ly: asm.Layer, h: int, eps: float = 1e-4) -> int:
    c = (
        int(np.count_nonzero(np.abs(ly.q[h]) > eps))
        + int(np.count_nonzero(np.abs(ly.k[h]) > eps))
        + int(np.count_nonzero(np.abs(ly.B[h]) > eps))
        + int(np.count_nonzero(np.abs(ly.ov[h]) > eps))
    )
    if ly.mixer == "bgdn":
        c += (
            int(np.count_nonzero(np.abs(ly.a_read[h]) > eps))
            + int(np.count_nonzero(np.abs(ly.b_read[h]) > eps))
            + int(np.count_nonzero(np.abs(ly.q_conv[h]) > eps))
            + int(np.count_nonzero(np.abs(ly.k_conv[h]) > eps))
            + int(np.count_nonzero(np.abs(ly.v_conv[h]) > eps))
            + 2
        )
    elif ly.gamma is not None:
        c += int(np.count_nonzero(np.abs(ly.gamma[h] - 1.0) > eps))
    return c


def _lift_lm_bgdn_head(
    lst: asm.Listing,
    l: int,
    h: int,
    ly: asm.Layer,
    l_cache: dict[str, Any],
    x_np: np.ndarray,
    vs: int,
    relp_score: float,
    base_logits_val: torch.Tensor,
    x_val: torch.Tensor,
    pos_mask_val: torch.Tensor | None,
    prep: interp.PreparedListing,
    W_U: np.ndarray,
    rng: np.random.Generator,
    decode_token: Callable[[int], str] | None,
    cfg: LMDecompileConfig,
    name: str,
) -> LMCircuitEntry:
    """Derive a `bGDN` head's mechanism on train split `[:vs]` and verify causally on `[vs:]`."""
    alpha = l_cache["alpha"].detach().float().cpu().numpy().astype(np.float64)[:, :, h]  # [B, T]
    beta = l_cache["beta"].detach().float().cpu().numpy().astype(np.float64)[:, :, h]    # [B, T]
    qr = l_cache["q_routed"].detach().float().cpu().numpy().astype(np.float64)[:, :, h]  # [B, T, D]
    kh = l_cache["k"].detach().float().cpu().numpy().astype(np.float64)[:, :, h]         # [B, T, D]
    B_tot, T = alpha.shape
    bank_dof = _head_bank_dof(ly, h)

    q_lag, q_lf = _conv_lag_summary(ly.q_conv[h])
    k_lag, k_lf = _conv_lag_summary(ly.k_conv[h])
    v_lag, v_lf = _conv_lag_summary(ly.v_conv[h])
    a_med = float(np.median(alpha[:vs]))
    a_q05 = float(np.quantile(alpha[:vs], 0.05))
    b_med = float(np.median(beta[:vs]))
    b_q95 = float(np.quantile(beta[:vs], 0.95))

    meta: dict[str, Any] = {
        "q_lag": q_lag, "q_lag_frac": round(q_lf, 3),
        "k_lag": k_lag, "k_lag_frac": round(k_lf, 3),
        "v_lag": v_lag, "v_lag_frac": round(v_lf, 3),
        "alpha_q05": round(a_q05, 4), "alpha_med": round(a_med, 4),
        "beta_med": round(b_med, 4), "beta_q95": round(b_q95, 4),
    }

    # Measure head mean-ablation causal impact on `[vs:]` (using fast `logits_only` + `prepared`)
    ov_names_h = [f"L{l} OV {h}.{c}" for c in range(ly.head_dim)]
    ov_act_tr = l_cache["ov"][:vs, :, h * ly.head_dim : (h + 1) * ly.head_dim]
    ov_mu = ov_act_tr.mean(dim=0, keepdim=True)  # [1, T, D]
    ab_head = {ov_names_h[c]: ov_mu[:, :, c] for c in range(ly.head_dim)}
    run_ab = interp.interpret(lst, x_val, ablate=ab_head, logits_only=True, prepared=prep)
    ab_kl, ab_ag = _kl_and_agree(base_logits_val, run_ab.logits, pos_mask_val)
    meta["ablate_agree"] = round(ab_ag, 4)

    # --- 1. Stateless Conv Shift (`median(alpha) < 0.10` and `1 <= v_lag < T`) ---
    # Verify that `v` genuinely reads `tok` (always true at l=0; for l>0 check embed projection R^2 on val!)
    if a_med < 0.10 and 1 <= v_lag < T and v_lf >= 0.70 and ab_kl > 1e-4:
        tok_v_r2 = 1.0
        r_in_va = l_cache.get("_r_in_val")
        if l > 0 and r_in_va is not None:
            nr_va = F.rms_norm(r_in_va.float(), (lst.d,), None, EPS).cpu().numpy()
            Wv_h = ly.ov[h, :, 1].astype(np.float64)  # [D, d]
            v_actual = nr_va @ Wv_h.T                 # [Bv, T, D]
            emb_va = lst.embed[x_np[vs:]].astype(np.float64)
            emb_rms = np.sqrt(np.mean(r_in_va.float().cpu().numpy().astype(np.float64) ** 2, axis=-1, keepdims=True) + EPS)
            v_from_tok = (emb_va / emb_rms) @ Wv_h.T
            # Cosine/R^2 of v_actual explained by raw token embedding direction
            num = float(np.sum((v_actual - v_from_tok) ** 2))
            den = float(np.sum((v_actual - v_actual.mean(axis=(0, 1), keepdims=True)) ** 2)) + 1e-12
            tok_v_r2 = float(1.0 - num / den)
        meta["v_tok_r2"] = round(tok_v_r2, 3)
        if tok_v_r2 >= 0.50:
            expr = ["shift", v_lag, "tok"]
            return LMCircuitEntry(
                name=name, layer=l, sublayer="bgdn", head=h, kind="shift", expr=expr,
                relp_score=relp_score, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(expr),
                ablate_kl=round(ab_kl, 5), metrics=meta, is_hole=False,
                notes=f"stateless lag-{v_lag} conv shift (v_lag_frac={v_lf:.2f}, alpha_med={a_med:.3f}, v_tok_r2={tok_v_r2:.2f})",
            )

    # --- 2. Sharp-Reset `latch` (`alpha_q05 < 0.12` and `alpha_med > 0.65`) ---
    if a_q05 < 0.12 and a_med > 0.65 and ab_kl > 1e-4:
        x_tr, a_tr, b_tr = x_np[:vs], alpha[:vs], beta[:vs]
        x_va, a_va, b_va = x_np[vs:], alpha[vs:], beta[vs:]
        # Find tokens on train split `[:vs]` that consistently trigger `alpha < 0.18`!
        rst_toks: list[tuple[int, int, float]] = []
        uniq_t, inv, cnts = np.unique(x_tr, return_inverse=True, return_counts=True)
        sums = np.bincount(inv.reshape(-1), weights=a_tr.reshape(-1))
        means = sums / np.maximum(cnts, 1)
        for tid, cnt, ma in zip(uniq_t.tolist(), cnts.tolist(), means.tolist()):
            if cnt >= 2 and ma < 0.18:
                rst_toks.append((int(tid), int(cnt), float(ma)))
        rst_toks.sort(key=lambda t: (-t[1], t[2]))
        trig_ids = [t[0] for t in rst_toks[: cfg.max_reset_tokens]]
        if trig_ids:
            trig_mask_va = np.isin(x_va, trig_ids)
            if trig_mask_va.any() and (~trig_mask_va).any():
                a_on_trig = float(a_va[trig_mask_va].mean())
                a_off_trig = float(a_va[~trig_mask_va].mean())
                b_on_trig = float(b_va[trig_mask_va].mean())
                b_off_trig = float(b_va[~trig_mask_va].mean())
                meta["reset_tokens"] = [(t, _tok_label(t, decode_token)) for t in trig_ids[:8]]
                meta["val_alpha_on_reset"] = round(a_on_trig, 4)
                meta["val_alpha_off_reset"] = round(a_off_trig, 4)
                meta["val_beta_on_reset"] = round(b_on_trig, 4)
                meta["val_beta_off_reset"] = round(b_off_trig, 4)
                # Causal alpha patching on `[vs:]`: replace alpha with symbolic binary reset vs random-token reset!
                a_hi = float(np.median(a_tr[~np.isin(x_tr, trig_ids)]))
                a_sym = np.where(trig_mask_va, 0.0, a_hi).astype(np.float32)
                ctrl_mask = rng.permutation(trig_mask_va.reshape(-1)).reshape(trig_mask_va.shape)
                a_ctrl = np.where(ctrl_mask, 0.0, a_hi).astype(np.float32)
                run_sym = interp.interpret(
                    lst, x_val, ablate={f"L{l} ALPHA {h}": torch.as_tensor(a_sym, device=x_val.device)},
                    logits_only=True, prepared=prep,
                )
                run_ctrl = interp.interpret(
                    lst, x_val, ablate={f"L{l} ALPHA {h}": torch.as_tensor(a_ctrl, device=x_val.device)},
                    logits_only=True, prepared=prep,
                )
                sym_kl, sym_ag = _kl_and_agree(base_logits_val, run_sym.logits, pos_mask_val)
                ctrl_kl, ctrl_ag = _kl_and_agree(base_logits_val, run_ctrl.logits, pos_mask_val)
                meta["causal_agree"] = round(sym_ag, 4)
                meta["control_agree"] = round(ctrl_ag, 4)
                # Require: writes ACTUALLY happen on triggers (beta gated on trig, not a pure reset-only boundary!),
                # AND symbolic alpha patch beats freedom-matched control with a real faithfulness floor!
                writes_on_trig = (b_on_trig >= 0.30) and (b_on_trig >= 0.50 * b_off_trig)
                if (
                    a_on_trig < 0.25 and a_off_trig > 0.55
                    and writes_on_trig
                    and sym_kl < 0.85 * ctrl_kl and sym_kl <= 0.50
                ):
                    trig_expr = _in_tok_expr(trig_ids)
                    v_src = ["shift", v_lag, "tok"] if (1 <= v_lag < T) else "tok"
                    ex = ["latch", trig_expr, v_src]
                    return LMCircuitEntry(
                        name=name, layer=l, sublayer="bgdn", head=h, kind="latch", expr=ex,
                        relp_score=relp_score, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(ex),
                        causal_kl=round(sym_kl, 5), control_kl=round(ctrl_kl, 5), ablate_kl=round(ab_kl, 5),
                        metrics=meta, is_hole=False,
                        notes=f"sharp-reset latch on {len(trig_ids)} tokens (val α={a_on_trig:.3f} vs {a_off_trig:.3f}, β_on={b_on_trig:.2f})",
                    )

    # --- 3. Associative `kv-store` / `kv-get` (O(B * T^2) observed-pair `q_routed · k` test!) ---
    if q_lag < T and k_lag < T and v_lag < T and ab_kl > 1e-4:
        tril_b = np.tril(np.ones((T, T), dtype=bool), k=-1)[None]  # strictly past s < t

        def _lag_tok(arr: np.ndarray, lag: int) -> np.ndarray:
            if lag <= 0:
                return arr
            return np.concatenate([np.full((arr.shape[0], lag), -1), arr[:, :-lag]], axis=1)

        # Check train split `[:vs]` first for sign consistency (zero train/val leakage)
        qr_tr, kh_tr, x_tr = qr[:vs], kh[:vs], x_np[:vs]
        dots_tr = np.matmul(qr_tr, np.swapaxes(kh_tr, -1, -2))
        qt_tr, kt_tr = _lag_tok(x_tr, q_lag), _lag_tok(x_tr, k_lag)
        eq_tr = (qt_tr[:, :, None] == kt_tr[:, None, :]) & (qt_tr[:, :, None] >= 0) & tril_b
        neq_tr = (~eq_tr) & tril_b

        qr_va, kh_va, x_va = qr[vs:], kh[vs:], x_np[vs:]
        dots_va = np.matmul(qr_va, np.swapaxes(kh_va, -1, -2))
        qt_va, kt_va = _lag_tok(x_va, q_lag), _lag_tok(x_va, k_lag)
        eq_va = (qt_va[:, :, None] == kt_va[:, None, :]) & (qt_va[:, :, None] >= 0) & tril_b
        neq_va = (~eq_va) & tril_b

        if eq_tr.sum() >= 8 and eq_va.sum() >= 8 and neq_va.sum() >= 20:
            diff_tr = float(dots_tr[eq_tr].mean() - dots_tr[neq_tr].mean())
            d_eq = float(dots_va[eq_va].mean())
            d_neq = float(dots_va[neq_va].mean())
            diff_va = d_eq - d_neq
            d_std = float(dots_va[neq_va].std()) + 1e-6
            z_kv = abs(diff_va) / d_std
            meta["kv_dot_eq"] = round(d_eq, 3)
            meta["kv_dot_neq"] = round(d_neq, 3)
            meta["kv_z"] = round(z_kv, 2)
            # Require same sign on train & held-out val AND causal memory dependence (zeroing beta hurts!)
            if diff_tr * diff_va > 0 and z_kv >= 2.2 and abs(diff_va) >= 0.12:
                run_no_write = interp.interpret(
                    lst, x_val,
                    ablate={f"L{l} BETA {h}": torch.zeros((x_val.shape[0], T), device=x_val.device, dtype=torch.float32)},
                    logits_only=True, prepared=prep,
                )
                nw_kl, _ = _kl_and_agree(base_logits_val, run_no_write.logits, pos_mask_val)
                meta["beta_zero_kl"] = round(nw_kl, 5)
                if nw_kl > 1e-4:
                    # Check W_U polarity against the retrieved value token `v_lag` at the latest matching key!
                    vt_va = _lag_tok(x_va, v_lag)
                    idx_k = np.arange(T, dtype=np.int64)[None, None, :]
                    last_m = np.where(eq_va, idx_k, -1).max(axis=-1)  # [Bv, T]
                    has_kv = last_m >= 0
                    polarity = "neutral"
                    if has_kv.any():
                        ov_val = l_cache["ov"][vs:, :, h * ly.head_dim : (h + 1) * ly.head_dim].detach().float().cpu().numpy().astype(np.float64)
                        Wo_h = ly.ov[h, :, 2].astype(np.float64)
                        b_i, t_i = np.where(has_kv)
                        ret_tok = vt_va[b_i, last_m[b_i, t_i]]
                        valid = (ret_tok >= 0) & (ret_tok < W_U.shape[0])
                        if valid.any():
                            w_kv = (ov_val @ Wo_h)[b_i[valid], t_i[valid]]
                            kv_dots = np.sum(w_kv * W_U[ret_tok[valid]], axis=-1)
                            kv_pos_rate = float((kv_dots > 0).mean())
                            kv_dot_mean = float(kv_dots.mean())
                            meta["kv_logit_positive_rate"] = round(kv_pos_rate, 3)
                            meta["kv_logit_mean"] = round(kv_dot_mean, 3)
                            if kv_pos_rate >= max(0.55, cfg.min_copy_boost) and kv_dot_mean > 0:
                                polarity = "copy"
                            elif kv_pos_rate <= 0.35 and kv_dot_mean < 0:
                                polarity = "suppress"
                    meta["readout_polarity"] = polarity
                    k_ex = ["shift", k_lag, "tok"] if k_lag > 0 else "tok"
                    v_ex = ["shift", v_lag, "tok"] if v_lag > 0 else "tok"
                    q_ex = ["shift", q_lag, "tok"] if q_lag > 0 else "tok"
                    dec = _round_clean(a_med, tol=0.02)
                    st_ex = ["kv-store", k_ex, v_ex] if float(dec) >= 0.98 else ["kv-store", k_ex, v_ex, dec]
                    ex = ["kv-get", st_ex, q_ex, "'none"]
                    tag = "strictly-past associative kv-store" if (k_lag >= 1 and v_lag >= 1) else "associative kv-store"
                    if b_q95 > 1.25:
                        tag += f" + over-erase (β95={b_q95:.2f})"
                    return LMCircuitEntry(
                        name=name, layer=l, sublayer="bgdn", head=h, kind="kv-get", expr=ex,
                        relp_score=relp_score, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(ex),
                        ablate_kl=round(ab_kl, 5), metrics=meta, is_hole=False,
                        notes=f"{tag} ({polarity}, z={z_kv:.2f}, q/k/v lags={q_lag}/{k_lag}/{v_lag}, α={a_med:.3f})",
                    )

    # --- 4. Negative-eigenvalue `beta > 1.25` over-erase / reflection control ---
    if b_q95 > 1.25:
        x_tr, b_tr = x_np[:vs], beta[:vs]
        x_va, b_va = x_np[vs:], beta[vs:]
        hi_toks: list[tuple[int, int, float]] = []
        uniq_t, inv, cnts = np.unique(x_tr, return_inverse=True, return_counts=True)
        sums = np.bincount(inv.reshape(-1), weights=b_tr.reshape(-1))
        means = sums / np.maximum(cnts, 1)
        for tid, cnt, mb in zip(uniq_t.tolist(), cnts.tolist(), means.tolist()):
            if cnt >= 2 and mb > 1.25:
                hi_toks.append((int(tid), int(cnt), float(mb)))
        hi_toks.sort(key=lambda t: (-t[2], -t[1]))
        meta["high_beta_tokens"] = [(t, _tok_label(t, decode_token), round(mb, 2)) for t, _, mb in hi_toks[:8]]
        # Causal beta patching: clamp beta <= 1.0 (disable negative eigenvalues!) to measure causal effect!
        b_clamped = np.minimum(b_va, 1.0).astype(np.float32)
        run_cl = interp.interpret(
            lst, x_val, ablate={f"L{l} BETA {h}": torch.as_tensor(b_clamped, device=x_val.device)},
            logits_only=True, prepared=prep,
        )
        clamp_kl, clamp_ag = _kl_and_agree(base_logits_val, run_cl.logits, pos_mask_val)
        meta["clamp_beta1_kl"] = round(clamp_kl, 5)
        meta["clamp_beta1_agree"] = round(clamp_ag, 4)

    # Honest hole for unfactored dense bGDN head (with full mechanistic telemetry in sidecar!)
    in_s = ["tok"]
    ex_h = ["?", ["in", *in_s], ["out", ly.head_dim]]
    regime = (
        f"over-erase β95={b_q95:.2f}" if b_q95 > 1.25
        else (f"long-memory α={a_med:.3f}" if a_med > 0.96 else f"decay α={a_med:.3f}")
    )
    return LMCircuitEntry(
        name=name, layer=l, sublayer="bgdn", head=h, kind="hole", expr=ex_h,
        relp_score=relp_score, bank_dof=bank_dof, expr_dof=0,
        ablate_kl=round(ab_kl, 5), metrics=meta, is_hole=True,
        notes=f"unfactored bgdn head ({regime}, q/k/v lags={q_lag}/{k_lag}/{v_lag})",
    )


def _lift_lm_btga_head(
    lst: asm.Listing,
    l: int,
    h: int,
    ly: asm.Layer,
    l_cache: dict[str, Any],
    x_np: np.ndarray,
    vs: int,
    relp_score: float,
    base_logits_val: torch.Tensor,
    x_val: torch.Tensor,
    pos_mask_val: torch.Tensor | None,
    prep: interp.PreparedListing,
    W_U: np.ndarray,
    cfg: LMDecompileConfig,
    name: str,
) -> LMCircuitEntry:
    """Derive a `bTGA` head's mechanism on train split `[:vs]` and verify causally on `[vs:]`."""
    A_h = l_cache["A"].detach().float().cpu().numpy().astype(np.float64)[:, h]  # [B, T, T]
    B_tot, T, _ = A_h.shape
    bank_dof = _head_bank_dof(ly, h)

    # Head mean-ablation causal impact on `[vs:]`
    ov_names_h = [f"L{l} OV {h}.{c}" for c in range(ly.head_dim)]
    ov_act_tr = l_cache["ov"][:vs, :, h * ly.head_dim : (h + 1) * ly.head_dim]
    ov_mu = ov_act_tr.mean(dim=0, keepdim=True)
    ab_head = {ov_names_h[c]: ov_mu[:, :, c] for c in range(ly.head_dim)}
    run_ab = interp.interpret(lst, x_val, ablate=ab_head, logits_only=True, prepared=prep)
    ab_kl, ab_ag = _kl_and_agree(base_logits_val, run_ab.logits, pos_mask_val)

    A_va = A_h[vs:]
    x_va = x_np[vs:]
    bos_mass = float(A_va[:, 1:, 0].mean()) if T > 1 else 0.0
    diag_mass = float(A_va[:, np.arange(T), np.arange(T)].mean())
    ent = float(-np.sum(A_va * np.log(np.clip(A_va, 1e-12, 1.0)), axis=-1).mean())

    # 1. Conditional Induction test: `tok[s - 1] == tok[t]` (`1 <= s < t`)!
    prev_tok = np.concatenate([np.full((x_va.shape[0], 1), -1), x_va[:, :-1]], axis=1)
    tril_past = np.tril(np.ones((T, T), dtype=bool), k=-1)[None]
    ind_mask = (x_va[:, :, None] == prev_tok[:, None, :]) & (prev_tok[:, None, :] >= 0) & tril_past
    has_ind = ind_mask.any(axis=-1)  # [Bv, T]
    ind_mass = float((A_va * ind_mask).sum(axis=-1)[has_ind].mean()) if has_ind.any() else 0.0
    bos_no_ind = float(A_va[:, :, 0][~has_ind].mean()) if (~has_ind).any() else 0.0

    # 2. Duplicate-token copy test: `tok[s] == tok[t]` (`0 < s < t`)!
    dup_mask = (x_va[:, :, None] == x_va[:, None, :]) & tril_past
    dup_mask[:, :, 0] = False
    has_dup = dup_mask.any(axis=-1)
    dup_mass = float((A_va * dup_mask).sum(axis=-1)[has_dup].mean()) if has_dup.any() else 0.0

    # 3. Local-window / previous-token test: mass on `t - w <= s <= t`
    d_mat = np.arange(T)[:, None] - np.arange(T)[None, :]
    prev1_mass = float(A_va[:, np.arange(1, T), np.arange(0, T - 1)].mean()) if T > 1 else 0.0
    local4_mask = (d_mat >= 0) & (d_mat <= 4)
    local4_mass = float((A_va * local4_mask[None]).sum(axis=-1)[:, 4:].mean()) if T > 4 else 0.0

    meta: dict[str, Any] = {
        "bos_mass": round(bos_mass, 4),
        "bos_when_unmatched": round(bos_no_ind, 4),
        "diag_mass": round(diag_mass, 4),
        "entropy": round(ent, 3),
        "induction_mass": round(ind_mass, 4),
        "dup_mass": round(dup_mass, 4),
        "prev1_mass": round(prev1_mass, 4),
        "local4_mass": round(local4_mass, 4),
        "ablate_agree": round(ab_ag, 4),
    }

    r_in = l_cache.get("_r_in_val")
    v_h: torch.Tensor | None = None
    if r_in is not None:
        nr_v = F.rms_norm(r_in, (lst.d,), None, EPS)
        Wv_h = torch.as_tensor(ly.ov[h, :, 1], device=r_in.device, dtype=r_in.dtype)
        v_h = nr_v @ Wv_h.T  # [Bv, T, D]

    def _eval_route_patch(A_sym_np: np.ndarray, A_ctrl_np: np.ndarray, mask_np: np.ndarray | None) -> tuple[float, float, float, float]:
        assert r_in is not None and v_h is not None
        o_sym = torch.matmul(torch.as_tensor(A_sym_np, device=r_in.device, dtype=r_in.dtype), v_h)
        o_ctrl = torch.matmul(torch.as_tensor(A_ctrl_np, device=r_in.device, dtype=r_in.dtype), v_h)
        pr_sym = {(l, h, c): o_sym[:, :, c] for c in range(ly.head_dim)}
        pr_ctrl = {(l, h, c): o_ctrl[:, :, c] for c in range(ly.head_dim)}
        lg_sym = interp.interpret(lst, x_val, patch_route=pr_sym, logits_only=True, prepared=prep).logits
        lg_ctrl = interp.interpret(lst, x_val, patch_route=pr_ctrl, logits_only=True, prepared=prep).logits
        pm_eff: torch.Tensor | None = pos_mask_val
        if mask_np is not None:
            mt = torch.as_tensor(mask_np, device=x_val.device, dtype=torch.bool)
            if pos_mask_val is not None:
                both = mt & pos_mask_val.bool()
                pm_eff = both if both.any() else mt
            else:
                pm_eff = mt
        s_kl, s_ag = _kl_and_agree(base_logits_val, lg_sym, pm_eff)
        c_kl, c_ag = _kl_and_agree(base_logits_val, lg_ctrl, pm_eff)
        return s_kl, s_ag, c_kl, c_ag

    # 1. Conditional Induction (`where`-guarded so `'none` actually triggers when unmatched!)
    if ind_mass >= cfg.min_induction_mass and has_ind.any() and v_h is not None and (lst.arch in ("hybrid", "bgdn") or lst.pos_embed):
        ov_val = l_cache["ov"][vs:, :, h * ly.head_dim : (h + 1) * ly.head_dim].detach().float().cpu().numpy().astype(np.float64)
        Wo_h = ly.ov[h, :, 2].astype(np.float64)
        w_ind = (ov_val @ Wo_h)[has_ind]
        a_ind = np.where(ind_mask, A_va, -1.0)
        s_star = a_ind.argmax(axis=-1)
        b_idx, t_idx = np.where(has_ind)
        copied_tok = x_va[b_idx, s_star[b_idx, t_idx]]
        copy_dots = np.sum(w_ind * W_U[copied_tok], axis=-1)
        pos_copy_rate = float((copy_dots > 0).mean())
        copy_dot_mean = float(copy_dots.mean())
        if pos_copy_rate >= max(0.50, cfg.min_copy_boost) and copy_dot_mean > 0.0:
            polarity = "copy"
        elif pos_copy_rate <= 0.35 and copy_dot_mean < 0.0:
            polarity = "suppress"
        else:
            polarity = "neutral"
        meta["copy_logit_positive_rate"] = round(pos_copy_rate, 3)
        meta["copy_logit_mean"] = round(copy_dot_mean, 3)
        meta["readout_polarity"] = polarity

        ker_op = "select" if ind_mass >= 0.60 else "select~"
        if lst.arch in ("hybrid", "bgdn"):
            key_prev = ["key", ["shift", 1, "tok"]]
        else:
            key_prev = ["key", ["fetch", ["select", ["where", ["=", ["-", "pos", 1], ["key", "pos"]], 1]], "tok", "'none"]]
        sc_ind = ["where", ["=", "tok", key_prev], ["key", "pos"] if lst.pos_embed else 1]
        ex = ["fetch", [ker_op, sc_ind], "tok", "'none"]

        A_sym = _last_match_or_bos(ind_mask)
        prev2 = np.concatenate([np.full((x_va.shape[0], 2), -1), x_va[:, :-2]], axis=1) if T > 2 else prev_tok
        ctrl_mask = (x_va[:, :, None] == prev2[:, None, :]) & (prev2[:, None, :] >= 0) & tril_past
        A_ctrl = _last_match_or_bos(ctrl_mask)
        sym_kl, sym_ag, ctrl_kl, ctrl_ag = _eval_route_patch(A_sym, A_ctrl, has_ind)
        meta["ind_patch_agree"] = round(sym_ag, 4)
        meta["ind_ctrl_agree"] = round(ctrl_ag, 4)
        if sym_kl < 0.85 * ctrl_kl and sym_kl <= 0.50:
            return LMCircuitEntry(
                name=name, layer=l, sublayer="btga", head=h, kind="induction", expr=ex,
                relp_score=relp_score, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(ex),
                causal_kl=round(sym_kl, 5), control_kl=round(ctrl_kl, 5), ablate_kl=round(ab_kl, 5),
                metrics=meta, is_hole=False,
                notes=f"conditional induction + BOS sink ({polarity}, ind_mass={ind_mass:.3f}, copy+={pos_copy_rate:.2f})",
            )
        meta["ind_gate_failed"] = f"c_kl={sym_kl:.5f}, ctrl_kl={ctrl_kl:.5f}"

    # 2. Previous-token shift head (`prev1_mass >= 0.65`, verified causally vs lag-2 control!)
    if prev1_mass >= 0.65 and T > 2 and v_h is not None and (lst.pos_embed or lst.arch in ("hybrid", "bgdn")):
        A_sym = np.zeros_like(A_va, dtype=np.float32)
        A_ctrl = np.zeros_like(A_va, dtype=np.float32)
        A_sym[:, 0, 0] = 1.0
        A_ctrl[:, 0, 0] = 1.0
        A_ctrl[:, 1, 0] = 1.0
        for ti in range(1, T):
            A_sym[:, ti, ti - 1] = 1.0
        for ti in range(2, T):
            A_ctrl[:, ti, ti - 2] = 1.0
        sym_kl, sym_ag, ctrl_kl, ctrl_ag = _eval_route_patch(A_sym, A_ctrl, None)
        if sym_kl < 0.85 * ctrl_kl and sym_kl <= 0.50:
            ex = (
                ["fetch", ["select", ["where", ["=", ["-", "pos", 1], ["key", "pos"]], 1]], "tok"]
                if lst.pos_embed
                else ["shift", 1, "tok"]
            )
            return LMCircuitEntry(
                name=name, layer=l, sublayer="btga", head=h, kind="shift", expr=ex,
                relp_score=relp_score, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(ex),
                causal_kl=round(sym_kl, 5), control_kl=round(ctrl_kl, 5), ablate_kl=round(ab_kl, 5),
                metrics=meta, is_hole=False,
                notes=f"previous-token shift head (prev1_mass={prev1_mass:.3f})",
            )

    # 3. Duplicate-token matching head (`dup_mass >= 0.30`, vectorized causal gate + strictly-past semantics!)
    if dup_mass >= 0.30 and has_dup.any() and v_h is not None:
        ov_val = l_cache["ov"][vs:, :, h * ly.head_dim : (h + 1) * ly.head_dim].detach().float().cpu().numpy().astype(np.float64)
        Wo_h = ly.ov[h, :, 2].astype(np.float64)
        w_dup = (ov_val @ Wo_h)[has_dup]
        dup_tok = x_va[has_dup]
        dup_dots = np.sum(w_dup * W_U[dup_tok], axis=-1)
        pos_dup_rate = float((dup_dots > 0).mean())
        dup_dot_mean = float(dup_dots.mean())
        if pos_dup_rate >= max(0.65, cfg.min_copy_boost) and dup_dot_mean > 0.0:
            polarity = "copy"
        elif pos_dup_rate <= 0.35 and dup_dot_mean < 0.0:
            polarity = "suppress"
        else:
            polarity = "neutral"
        meta["dup_logit_positive_rate"] = round(pos_dup_rate, 3)
        meta["dup_logit_mean"] = round(dup_dot_mean, 3)
        meta["readout_polarity"] = polarity

        ker_op = "select" if dup_mass >= 0.65 else "select~"
        if lst.pos_embed:
            ex = ["fetch", [ker_op, ["where", ["and", ["=", "tok", ["key", "tok"]], ["<", ["key", "pos"], "pos"]], ["key", "pos"]]], "tok", "'none"]
        elif lst.arch in ("hybrid", "bgdn"):
            # Under NoPE hybrid/bgdn, matching `(key (shift 1 tok))` for causal s<=t spans strictly-past s'=s-1<t!
            ex = ["fetch", [ker_op, ["where", ["=", "tok", ["key", ["shift", 1, "tok"]]], 1]], ["shift", 1, "tok"], "'none"]
        else:
            # Pure NoPE btga has neither `pos` nor `shift`, so `(= tok (key tok))` includes self when unmatched.
            ex = ["fetch", [ker_op, ["where", ["=", "tok", ["key", "tok"]], 1]], "tok", "'none"]

        A_sym = _last_match_or_bos(dup_mask)
        prev2 = np.concatenate([np.full((x_va.shape[0], 2), -1), x_va[:, :-2]], axis=1) if T > 2 else prev_tok
        ctrl_mask = (prev2[:, :, None] == x_va[:, None, :]) & (prev2[:, :, None] >= 0) & tril_past
        ctrl_mask[:, :, 0] = False
        A_ctrl = _last_match_or_bos(ctrl_mask)
        sym_kl, sym_ag, ctrl_kl, ctrl_ag = _eval_route_patch(A_sym, A_ctrl, has_dup)
        meta["dup_patch_agree"] = round(sym_ag, 4)
        meta["dup_ctrl_agree"] = round(ctrl_ag, 4)
        if sym_kl < 0.85 * ctrl_kl and sym_kl <= 0.50:
            return LMCircuitEntry(
                name=name, layer=l, sublayer="btga", head=h, kind="dup-copy", expr=ex,
                relp_score=relp_score, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(ex),
                causal_kl=round(sym_kl, 5), control_kl=round(ctrl_kl, 5), ablate_kl=round(ab_kl, 5),
                metrics=meta, is_hole=False,
                notes=f"duplicate-token attention ({polarity}, dup_mass={dup_mass:.3f}, dot+={pos_dup_rate:.2f})",
            )
        meta["dup_gate_failed"] = f"c_kl={sym_kl:.5f}, ctrl_kl={ctrl_kl:.5f}"

    # 4. Local-window recency head (`local4_mass >= 0.80`, not pure self-attn, verified vs uniform-past!)
    if local4_mass >= 0.80 and bos_mass < 0.25 and diag_mass < 0.70 and T > 4 and v_h is not None:
        w_loc = local4_mask.astype(np.float32)
        w_loc = w_loc / np.maximum(w_loc.sum(axis=-1, keepdims=True), 1.0)
        w_uni = np.tril(np.ones((T, T), dtype=np.float32))
        w_uni = w_uni / np.maximum(w_uni.sum(axis=-1, keepdims=True), 1.0)
        A_sym = np.broadcast_to(w_loc[None], A_va.shape).copy()
        A_ctrl = np.broadcast_to(w_uni[None], A_va.shape).copy()
        sym_kl, sym_ag, ctrl_kl, ctrl_ag = _eval_route_patch(A_sym, A_ctrl, None)
        if sym_kl < 0.85 * ctrl_kl and sym_kl <= 0.50:
            ex = (
                ["fetch", ["select~", ["where", ["<=", ["-", "pos", 4], ["key", "pos"], "pos"], 1]], "tok"]
                if lst.pos_embed
                else ["fetch", ["ema~", 0.5], "tok"]
            )
            return LMCircuitEntry(
                name=name, layer=l, sublayer="btga", head=h, kind="local-win", expr=ex,
                relp_score=relp_score, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(ex),
                causal_kl=round(sym_kl, 5), control_kl=round(ctrl_kl, 5), ablate_kl=round(ab_kl, 5),
                metrics=meta, is_hole=False,
                notes=f"local positional window (local4_mass={local4_mass:.3f})",
            )

    # Honest hole for dense semantic/syntactic bTGA head!
    ex_h = ["?", ["in", "tok"], ["out", ly.head_dim]]
    return LMCircuitEntry(
        name=name, layer=l, sublayer="btga", head=h, kind="hole", expr=ex_h,
        relp_score=relp_score, bank_dof=bank_dof, expr_dof=0,
        ablate_kl=round(ab_kl, 5), metrics=meta, is_hole=True,
        notes=f"unfactored btga head (bos={bos_mass:.2f}, ent={ent:.2f}, ind={ind_mass:.2f})",
    )


def decompile_lm(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    pos_mask: torch.Tensor | None = None,
    config: LMDecompileConfig | None = None,
    decode_token: Callable[[int], str] | None = None,
) -> LMDecompileResult:
    """Decompile the prompt/behavior-scoped sparse RelP subcircuit of an LM-scale listing."""
    t0 = time.perf_counter()
    if lst.vocab is None:
        raise ValueError("decompile_lm requires a discrete-token listing (vocab != None)")
    if lst.readout != "all":
        raise ValueError(f"decompile_lm requires readout='all', got {lst.readout!r}")
    if x.ndim != 2:
        raise ValueError(f"decompile_lm requires 2D token batch [B, T], got shape {tuple(x.shape)}")
    if x.shape[0] < 2:
        raise ValueError(f"decompile_lm requires B >= 2 for held-out train/val split, got B={x.shape[0]}")
    if lst.pos_embed and x.shape[1] > lst.n:
        raise ValueError(f"sequence length {x.shape[1]} exceeds listing pos_embed length {lst.n}")
    cfg = config or LMDecompileConfig()
    rng = np.random.default_rng(cfg.seed)
    dev = torch.device(cfg.device) if cfg.device is not None else x.device
    x_dev = x.to(dev)
    B, T = x_dev.shape
    vs = B // 2
    x_val = x_dev[vs:]
    pm_val = None if pos_mask is None else pos_mask[vs:].to(dev)

    # --- Step 1: Single-Pass RelP Subcircuit Localization ---
    t_relp = time.perf_counter()
    scores = relp.relp_attribution(lst, x_dev, dtype=cfg.dtype, device=dev, pos_mask=pos_mask)
    relp_s = time.perf_counter() - t_relp

    # Rank mixer heads and MLP units by RelP score
    head_rank: list[tuple[float, int, int, str]] = []
    for l, ly in enumerate(lst.layers):
        lH, lD = ly.heads, ly.head_dim
        for h in range(lH):
            sc = float(scores["ov"][l, h, :lD].sum())
            if ly.mixer == "bgdn":
                sc += float(scores["alpha"][l, h] + scores["beta"][l, h])
            if sc > 0:
                head_rank.append((sc, l, h, ly.mixer))
    head_rank.sort(key=lambda t: -t[0])
    max_h_sc = head_rank[0][0] if head_rank else 1.0
    sel_heads = [
        (sc, l, h, mx) for sc, l, h, mx in head_rank[: cfg.top_k_heads]
        if sc >= cfg.min_relp_frac * max_h_sc
    ]

    mlp_rank: list[tuple[float, int, int]] = []
    if lst.mlp_dim > 0:
        ms = scores["mlp"]
        flat_idx = np.argsort(-ms.reshape(-1))[: cfg.top_k_mlps]
        for fi in flat_idx.tolist():
            l_i, m_i = divmod(fi, lst.mlp_dim)
            sc = float(ms[l_i, m_i])
            if sc > 0:
                mlp_rank.append((sc, l_i, m_i))

    # --- Base forward pass & prepared weights for fast causal interventions ---
    prep = interp.prepare_listing(lst, dev, cfg.dtype, logits_only=False)
    base_run = interp.interpret(lst, x_dev, dtype=cfg.dtype, device=dev, prepared=prep)
    base_logits_val = base_run.logits[vs:]
    x_np = x.detach().cpu().numpy()

    # Subcircuit faithfulness check (mean-ablate every head outside `sel_heads`!)
    subcircuit_metrics: dict[str, Any] = {
        "n_total_heads": sum(ly.heads for ly in lst.layers),
        "n_selected_heads": len(sel_heads),
        "n_total_mlps": lst.n_layers * lst.mlp_dim,
        "n_selected_mlps": len(mlp_rank),
        "relp_time_s": round(relp_s, 3),
    }
    if cfg.verify_subcircuit and head_rank:
        sel_h_set = {(l, h) for _, l, h, _ in sel_heads}
        ab_non_sel: dict[str, torch.Tensor] = {}
        for l, ly in enumerate(lst.layers):
            ov_tr = base_run.layers[l]["ov"][:vs]
            for h in range(ly.heads):
                if (l, h) not in sel_h_set:
                    mu_h = ov_tr[:, :, h * ly.head_dim : (h + 1) * ly.head_dim].mean(dim=0, keepdim=True)
                    for c in range(ly.head_dim):
                        ab_non_sel[f"L{l} OV {h}.{c}"] = mu_h[:, :, c]
        run_sub = interp.interpret(lst, x_val, ablate=ab_non_sel, logits_only=True, prepared=prep)
        sub_kl, sub_ag = _kl_and_agree(base_logits_val, run_sub.logits, pm_val)
        subcircuit_metrics["kept_heads_kl"] = round(sub_kl, 5)
        subcircuit_metrics["kept_heads_agree"] = round(sub_ag, 4)

    # Precompute W_U Gram matrix `[d, d]` ONCE on-device (0.5ms on GPU!)
    G_U = (prep.reads.float().T @ prep.reads.float()).detach().cpu().numpy().astype(np.float64)
    W_U = lst.reads.astype(np.float32)
    wu_rms_col = math.sqrt(max(0.0, float(np.trace(G_U)) / max(1, lst.d)))

    # --- Step 2: Lift Selected Heads in Layer Order ---
    circuits: list[LMCircuitEntry] = []
    sel_heads_sorted = sorted(sel_heads, key=lambda t: (t[1], t[2]))
    for idx, (sc, l, h, mx) in enumerate(sel_heads_sorted):
        ly = lst.layers[l]
        lc_ext = dict(base_run.layers[l])
        lc_ext["_r_in_val"] = base_run.resid[f"L{l} attn"][vs:]
        if mx == "bgdn":
            entry = _lift_lm_bgdn_head(
                lst, l, h, ly, lc_ext, x_np, vs, sc, base_logits_val, x_val, pm_val,
                prep, W_U, rng, decode_token, cfg, name=f"c{idx}",
            )
        else:
            entry = _lift_lm_btga_head(
                lst, l, h, ly, lc_ext, x_np, vs, sc, base_logits_val, x_val, pm_val,
                prep, W_U, cfg, name=f"c{idx}",
            )
        circuits.append(entry)

    # --- Step 3: Inspect Top-RelP Late-Layer MLPs for `scale-temp` and Sparse `W_U` `combine` Rules ---
    combine_rules: list[Any] = []
    scale_temp_entry: LMCircuitEntry | None = None
    null_temp_units: list[tuple[int, int, float]] = []

    r_out_all = base_run.resid["output"].detach().float().cpu().numpy().astype(np.float64)
    rho_out_tr = float(np.median(np.sqrt(np.mean(r_out_all[:vs] ** 2, axis=-1) + EPS)))

    for sc, l, m in mlp_rank:
        ly = lst.layers[l]
        wd = ly.mlp[m, 2].astype(np.float64)
        wd_norm = float(np.linalg.norm(wd))
        if wd_norm <= 1e-6:
            continue
        # Final-layer W_U-null-space temperature check (skip under banked depth routing)
        if l == lst.n_layers - 1 and lst.routing_block_size == 0 and wu_rms_col > 1e-10:
            proj_norm = math.sqrt(max(0.0, float(wd @ (G_U @ wd))))
            if proj_norm / (wu_rms_col * wd_norm) < 0.12:
                null_temp_units.append((l, m, sc))
                continue
        # Sparse W_U readout rule check on late layers (`l >= L - 3`), V-invariant energy fraction >= 0.25!
        if l >= max(0, lst.n_layers - 3):
            u_m = W_U @ wd.astype(np.float32)  # [V] float32 matvec (zero fp64 W_U copy!)
            abs_u = np.abs(u_m)
            top_i = int(np.argmax(abs_u))
            energy_frac = float((float(abs_u[top_i]) ** 2) / max(1e-12, float(np.sum(u_m.astype(np.float64) ** 2))))
            if energy_frac >= 0.25:
                m_act = base_run.layers[l]["mlp"][:, :, m].detach().float().cpu().numpy().astype(np.float64)
                act_tr, act_va = m_act[:vs], m_act[vs:]
                # Fit triggers & weight strictly on train split `[:vs]`!
                hi_th = float(np.quantile(np.abs(act_tr), 0.95))
                if hi_th > 1e-4:
                    fired_tr = np.abs(act_tr) >= hi_th
                    tids, cnts = np.unique(x_np[:vs][fired_tr], return_counts=True)
                    top_tr = [int(t) for t, c in sorted(zip(tids.tolist(), cnts.tolist()), key=lambda p: -p[1])[:3] if c >= 2]
                    if top_tr:
                        tr_in = np.isin(x_np[:vs], top_tr)
                        va_in = np.isin(x_np[vs:], top_tr)
                        if tr_in.any() and va_in.any() and (~va_in).any():
                            m_in_tr = float(act_tr[tr_in].mean())
                            m_in_va = float(act_va[va_in].mean())
                            m_out_abs_va = float(np.mean(np.abs(act_va[~va_in])))
                            if m_in_tr * m_in_va > 0 and abs(m_in_va) > 3.0 * (m_out_abs_va + 1e-4):
                                # Causal ablation check on held-out `[vs:]`: ablating this MLP must move trigger tokens more!
                                mu_m = base_run.layers[l]["mlp"][:vs, :, m].mean(dim=0, keepdim=True)
                                lg_ab = interp.interpret(
                                    lst, x_val, ablate={f"L{l} MLP {m}": mu_m}, logits_only=True, prepared=prep,
                                ).logits
                                kl_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(va_in, device=x_val.device))
                                kl_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~va_in, device=x_val.device))
                                if kl_on > max(1e-4, 1.5 * kl_off):
                                    sgn_eff = (m_in_tr / max(rho_out_tr, 1e-8)) * float(u_m[top_i])
                                    op = "boost" if sgn_eff > 0 else "suppress"
                                    w_eff = _round_clean(abs(sgn_eff))
                                    rule = [op, _in_tok_expr(top_tr), top_i, w_eff]
                                    combine_rules.append(rule)
                                    circuits.append(LMCircuitEntry(
                                        name=f"m_{l}_{m}", layer=l, sublayer="mlp", head=None,
                                        kind="combine-rule", expr=rule, relp_score=sc,
                                        bank_dof=int(np.count_nonzero(np.abs(ly.mlp[m]) > 1e-4)),
                                        expr_dof=shrdlu.expr_dof(rule),
                                        ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                                        is_hole=False,
                                        metrics={
                                            "target_tok": (top_i, _tok_label(top_i, decode_token)),
                                            "trigger_toks": [(t, _tok_label(t, decode_token)) for t in top_tr],
                                            "wu_energy_frac": round(energy_frac, 3),
                                        },
                                        notes=f"sparse W_U {op} ({_tok_label(top_i, decode_token)}, frac={energy_frac:.2f})",
                                    ))

    if null_temp_units and lst.routing_block_size == 0:
        l_last = lst.n_layers - 1
        ly_last = lst.layers[l_last]
        m_idxs = [m for _, m, _ in null_temp_units]
        m_act_all = base_run.layers[l_last]["mlp"][:, :, m_idxs].detach().float().cpu().numpy().astype(np.float64)
        nt_delta = m_act_all @ ly_last.mlp[m_idxs, 2].astype(np.float64)
        rho_w_tr = np.sqrt(np.mean(r_out_all[:vs] ** 2, axis=-1) + EPS)
        rho_wo_tr = np.sqrt(np.mean((r_out_all[:vs] - nt_delta[:vs]) ** 2, axis=-1) + EPS)
        t_tr = float(np.median(rho_w_tr / np.maximum(rho_wo_tr, 1e-8)))
        rho_w_va = np.sqrt(np.mean(r_out_all[vs:] ** 2, axis=-1) + EPS)
        rho_wo_va = np.sqrt(np.mean((r_out_all[vs:] - nt_delta[vs:]) ** 2, axis=-1) + EPS)
        t_ratio_va = rho_w_va / np.maximum(rho_wo_va, 1e-8)
        t_va = float(np.median(t_ratio_va))
        t_med = _round_clean(t_tr)
        if abs(float(t_med) - 1.0) > 0.03 and abs(t_va - t_tr) < 0.15 and float(np.std(t_ratio_va)) < 0.25:
            scale_temp_entry = LMCircuitEntry(
                name="temp_ctrl", layer=l_last, sublayer="mlp", head=None, kind="scale-temp",
                expr=["scale-temp", "lg", t_med], relp_score=sum(s for _, _, s in null_temp_units),
                bank_dof=sum(int(np.count_nonzero(np.abs(ly_last.mlp[m]) > 1e-4)) for m in m_idxs),
                expr_dof=2, is_hole=False,
                metrics={"n_units": len(m_idxs), "T_med": t_med, "T_val": round(t_va, 4)},
                notes=f"{len(m_idxs)} W_U-null-space temperature units (T={t_med}, val={t_va:.3f})",
            )
            circuits.append(scale_temp_entry)

    # --- Step 4: Assemble Standalone `.shrdlu` Program ---
    body: list[Any] = []
    copy_rules: list[Any] = []
    for c in circuits:
        if c.sublayer in ("bgdn", "btga"):
            body.append(["define", c.name, c.expr])
            if not c.is_hole and c.kind in ("dup-copy", "induction", "kv-get"):
                pol = c.metrics.get("readout_polarity", "neutral")
                if pol == "copy":
                    copy_rules.append(["copy", c.name, 1.0])
                elif pol == "suppress":
                    copy_rules.append(["suppress", ["<>", c.name, "'none"], c.name, 1.0])
    # Combine lifted sparse readout rules + honest residual hole referencing all bound head streams!
    head_in_names = [c.name for c in circuits if c.sublayer in ("bgdn", "btga")]
    all_rules: list[Any] = [*copy_rules, *combine_rules, ["?", ["in", *(head_in_names or ["tok"])], ["out", lst.out]]]
    if scale_temp_entry is not None:
        body.append(["define", "lg", ["combine", *all_rules]])
        body.append(["scale-temp", "lg", scale_temp_entry.metrics["T_med"]])
    else:
        body.append(["combine", *all_rules])

    prog = shrdlu.Program(
        arch=lst.arch,
        n=int(T),
        vocab=lst.vocab,
        out=lst.out,
        readout=lst.readout,
        causal=lst.causal,
        nope=(not lst.pos_embed),
        body=body,
    )
    text = shrdlu.format_program(prog)
    issues = shrdlu.check_program(prog)

    lifted_heads = [c for c in circuits if c.sublayer in ("bgdn", "btga") and not c.is_hole]
    total_heads_insp = [c for c in circuits if c.sublayer in ("bgdn", "btga")]
    total_bank_dof = sum(c.bank_dof for c in circuits)
    lifted_dof = sum(c.expr_dof for c in circuits if not c.is_hole)

    return LMDecompileResult(
        program=prog,
        text=text,
        circuits=circuits,
        subcircuit_metrics=subcircuit_metrics,
        stats={
            "heads_inspected": len(total_heads_insp),
            "heads_lifted": len(lifted_heads),
            "combine_rules": len(combine_rules),
            "has_scale_temp": scale_temp_entry is not None,
            "bank_dof": total_bank_dof,
            "lifted_expr_dof": lifted_dof,
            "check_issues": issues,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        },
    )
