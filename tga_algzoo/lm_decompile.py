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
from .decompile import _classify_conv_taps, _round_clean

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
) -> tuple[float, float]:
    """Compute `(mean_KL(base || alt), top1_agreement)` in float64 on masked (or all) positions."""
    bl = base_logits.detach().to(torch.float64)
    al = alt_logits.detach().to(torch.float64)
    if pos_mask is not None and bl.ndim == 3:
        m = pos_mask.to(device=bl.device).bool()
        if m.any():
            bl = bl[m]
            al = al[m]
        else:
            bl = bl.reshape(-1, bl.shape[-1])
            al = al.reshape(-1, al.shape[-1])
    else:
        bl = bl.reshape(-1, bl.shape[-1])
        al = al.reshape(-1, al.shape[-1])
    lp = F.log_softmax(bl, dim=-1)
    lq = F.log_softmax(al, dim=-1)
    kl = float((lp.exp() * (lp - lq)).sum(-1).mean().item())
    agree = float((bl.argmax(-1) == al.argmax(-1)).float().mean().item())
    return max(0.0, kl), agree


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

    # --- 1. Stateless Conv Shift (`median(alpha) < 0.10` and `v_lag >= 1`) ---
    if a_med < 0.10 and v_lag >= 1 and v_lf >= 0.70:
        expr = ["shift", v_lag, "tok"]
        return LMCircuitEntry(
            name=name, layer=l, sublayer="bgdn", head=h, kind="shift", expr=expr,
            relp_score=relp_score, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(expr),
            ablate_kl=round(ab_kl, 5), metrics=meta, is_hole=False,
            notes=f"stateless lag-{v_lag} conv shift (v_lag_frac={v_lf:.2f}, alpha_med={a_med:.3f})",
        )

    # --- 2. Sharp-Reset `latch` (`alpha_q05 < 0.12` and `alpha_med > 0.65`) ---
    if a_q05 < 0.12 and a_med > 0.65:
        x_tr, a_tr = x_np[:vs], alpha[:vs]
        x_va, a_va = x_np[vs:], alpha[vs:]
        # Find tokens on train split `[:vs]` that consistently trigger `alpha < 0.15`!
        rst_toks: list[tuple[int, int, float]] = []  # (tid, count, mean_alpha)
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
                meta["reset_tokens"] = [(t, _tok_label(t, decode_token)) for t in trig_ids[:8]]
                meta["val_alpha_on_reset"] = round(a_on_trig, 4)
                meta["val_alpha_off_reset"] = round(a_off_trig, 4)
                # Causal alpha patching on `[vs:]`: replace alpha with symbolic binary reset vs random-token reset!
                a_hi = float(np.median(a_tr[~np.isin(x_tr, trig_ids)]))
                a_sym = np.where(trig_mask_va, 0.0, a_hi).astype(np.float32)
                # Freedom-matched control: permute the reset mask across positions!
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
                if a_on_trig < 0.25 and a_off_trig > 0.55 and sym_kl < ctrl_kl:
                    trig_expr = _in_tok_expr(trig_ids)
                    v_src = ["shift", v_lag, "tok"] if v_lag > 0 else "tok"
                    ex = ["latch", trig_expr, v_src]
                    return LMCircuitEntry(
                        name=name, layer=l, sublayer="bgdn", head=h, kind="latch", expr=ex,
                        relp_score=relp_score, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(ex),
                        causal_kl=round(sym_kl, 5), control_kl=round(ctrl_kl, 5), ablate_kl=round(ab_kl, 5),
                        metrics=meta, is_hole=False,
                        notes=f"sharp-reset latch on {len(trig_ids)} tokens (val α={a_on_trig:.3f} vs {a_off_trig:.3f})",
                    )

    # --- 3. Associative `kv-store` / `kv-get` (O(B * T^2) observed-pair `q_routed · k` test!) ---
    # Check both exact-match `(q_lag, k_lag)` AND induction-match `(q_lag=0, k_lag=1)`!
    tril_b = np.tril(np.ones((T, T), dtype=bool), k=-1)[None]  # strictly past s < t
    qr_va, kh_va, x_va = qr[vs:], kh[vs:], x_np[vs:]
    dots_va = np.matmul(qr_va, np.swapaxes(kh_va, -1, -2))  # [Bv, T, T]

    q_s = x_va if q_lag == 0 else np.concatenate([np.full((x_va.shape[0], q_lag), -1), x_va[:, :-q_lag]], axis=1)
    k_s = x_va if k_lag == 0 else np.concatenate([np.full((x_va.shape[0], k_lag), -1), x_va[:, :-k_lag]], axis=1)
    eq_va = (q_s[:, :, None] == k_s[:, None, :]) & (q_s[:, :, None] >= 0) & tril_b
    neq_va = (~eq_va) & tril_b
    if eq_va.sum() >= 8 and neq_va.sum() >= 20:
        d_eq = float(dots_va[eq_va].mean())
        d_neq = float(dots_va[neq_va].mean())
        d_std = float(dots_va[neq_va].std()) + 1e-6
        z_kv = abs(d_eq - d_neq) / d_std
        meta["kv_dot_eq"] = round(d_eq, 3)
        meta["kv_dot_neq"] = round(d_neq, 3)
        meta["kv_z"] = round(z_kv, 2)
        if z_kv >= 2.2 and abs(d_eq - d_neq) >= 0.12:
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
                notes=f"{tag} (z={z_kv:.2f}, q/k/v lags={q_lag}/{k_lag}/{v_lag}, α={a_med:.3f})",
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
    rng: np.random.Generator,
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
    ent = float(-np.sum(A_va * np.log(np.clip(A_va, 1e-12, 1.0)), axis=-1).mean())

    # 1. Conditional Induction test: `tok[s - 1] == tok[t]` (`1 <= s < t`)!
    prev_tok = np.concatenate([np.full((x_va.shape[0], 1), -1), x_va[:, :-1]], axis=1)  # prev_tok[b, s] = tok[b, s-1]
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
    d_mat = np.arange(T)[:, None] - np.arange(T)[None, :]  # d_mat[t, s] = t - s
    prev1_mass = float(A_va[:, np.arange(1, T), np.arange(0, T - 1)].mean()) if T > 1 else 0.0
    local4_mask = (d_mat >= 0) & (d_mat <= 4)
    local4_mass = float((A_va * local4_mask[None]).sum(axis=-1)[:, 4:].mean()) if T > 4 else 0.0

    meta: dict[str, Any] = {
        "bos_mass": round(bos_mass, 4),
        "bos_when_unmatched": round(bos_no_ind, 4),
        "entropy": round(ent, 3),
        "induction_mass": round(ind_mass, 4),
        "dup_mass": round(dup_mass, 4),
        "prev1_mass": round(prev1_mass, 4),
        "local4_mass": round(local4_mass, 4),
        "ablate_agree": round(ab_ag, 4),
    }

    # Check if induction head actually boosts the copied next token `tok[s]` via `W_U`!
    if ind_mass >= cfg.min_induction_mass and has_ind.any():
        # Compute OV write for this head at matched induction positions
        ov_val = l_cache["ov"][vs:, :, h * ly.head_dim : (h + 1) * ly.head_dim].detach().float().cpu().numpy().astype(np.float64)
        Wo_h = ly.ov[h, :, 2].astype(np.float64)  # [D, d]
        w_ind = (ov_val @ Wo_h)[has_ind]  # [N_ind, d]
        # Target copied token: token at the highest-attention induction key `s*`
        a_ind = np.where(ind_mask, A_va, -1.0)
        s_star = a_ind.argmax(axis=-1)  # [Bv, T]
        b_idx, t_idx = np.where(has_ind)
        copied_tok = x_va[b_idx, s_star[b_idx, t_idx]]  # [N_ind]
        # Dot product of head write with W_U[copied_tok] vs mean W_U norm!
        u_copied = W_U[copied_tok]  # [N_ind, d]
        copy_dots = np.sum(w_ind * u_copied, axis=-1)
        pos_copy_rate = float((copy_dots > 0).mean())
        meta["copy_logit_positive_rate"] = round(pos_copy_rate, 3)
        meta["copy_logit_mean"] = round(float(copy_dots.mean()), 3)

        # Causal verification: mask out non-induction keys (keeping BOS sink!) vs wrong-lag control!
        ker_op = "select" if ind_mass >= 0.60 else "select~"
        sc_ind = (
            ["where", ["=", "tok", ["key", ["shift", 1, "tok"]]], ["key", "pos"]]
            if lst.pos_embed
            else ["=", "tok", ["key", ["shift", 1, "tok"]]]
        )
        ex = ["fetch", [ker_op, sc_ind], "tok", "'none"]
        # Block all keys EXCEPT induction keys & BOS sink (`block = True` masks key out!)
        if B_tot <= 64 and T <= 512:
            # Per-head route patch on `[vs:]`: evaluate symbolic attention weights A_sym vs wrong-lag A_ctrl!
            A_sym = np.zeros_like(A_va)
            for bi in range(A_va.shape[0]):
                for ti in range(T):
                    if has_ind[bi, ti]:
                        # Put weight on most recent matching induction key (or uniform over matches)
                        ms = np.where(ind_mask[bi, ti])[0]
                        A_sym[bi, ti, ms[-1]] = 1.0
                    else:
                        A_sym[bi, ti, 0] = 1.0  # BOS 'none sink!
            # Wrong-lag control: shift 2 instead of shift 1
            prev2 = np.concatenate([np.full((x_va.shape[0], 2), -1), x_va[:, :-2]], axis=1) if T > 2 else prev_tok
            ctrl_mask = (x_va[:, :, None] == prev2[:, None, :]) & (prev2[:, None, :] >= 0) & tril_past
            A_ctrl = np.zeros_like(A_va)
            for bi in range(A_va.shape[0]):
                for ti in range(T):
                    ms = np.where(ctrl_mask[bi, ti])[0]
                    if len(ms):
                        A_ctrl[bi, ti, ms[-1]] = 1.0
                    else:
                        A_ctrl[bi, ti, 0] = 1.0
            # Recompute pre-gate `o = A @ v` for head h!
            r_in = l_cache.get("_r_in_val")
            if r_in is not None:
                nr_v = F.rms_norm(r_in, (lst.d,), None, EPS)
                Wv_h = torch.as_tensor(ly.ov[h, :, 1], device=r_in.device, dtype=r_in.dtype)
                v_h = nr_v @ Wv_h.T  # [Bv, T, D]
                o_sym = torch.matmul(torch.as_tensor(A_sym, device=r_in.device, dtype=r_in.dtype), v_h)
                o_ctrl = torch.matmul(torch.as_tensor(A_ctrl, device=r_in.device, dtype=r_in.dtype), v_h)
                pr_sym = {(l, h, c): o_sym[:, :, c] for c in range(ly.head_dim)}
                pr_ctrl = {(l, h, c): o_ctrl[:, :, c] for c in range(ly.head_dim)}
                lg_sym = interp.interpret(lst, x_val, patch_route=pr_sym, logits_only=True, prepared=prep).logits
                lg_ctrl = interp.interpret(lst, x_val, patch_route=pr_ctrl, logits_only=True, prepared=prep).logits
                # Score specifically on induction positions!
                ind_pm = torch.as_tensor(has_ind, device=x_val.device)
                sym_kl, sym_ag = _kl_and_agree(base_logits_val, lg_sym, ind_pm)
                ctrl_kl, ctrl_ag = _kl_and_agree(base_logits_val, lg_ctrl, ind_pm)
                meta["ind_patch_agree"] = round(sym_ag, 4)
                meta["ind_ctrl_agree"] = round(ctrl_ag, 4)
                # Strict freedom-matched control gate: symbolic induction MUST beat wrong-lag control!
                if sym_kl < ctrl_kl:
                    return LMCircuitEntry(
                        name=name, layer=l, sublayer="btga", head=h, kind="induction", expr=ex,
                        relp_score=relp_score, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(ex),
                        causal_kl=round(sym_kl, 5), control_kl=round(ctrl_kl, 5), ablate_kl=round(ab_kl, 5),
                        metrics=meta, is_hole=False,
                        notes=f"conditional induction + BOS sink (ind_mass={ind_mass:.3f}, bos_unmatched={bos_no_ind:.2f}, copy+={pos_copy_rate:.2f})",
                    )
                # Failed control gate -> fall through to honest hole with telemetry!
                meta["ind_gate_failed"] = f"c_kl={sym_kl:.5f} >= ctrl_kl={ctrl_kl:.5f}"
            else:
                return LMCircuitEntry(
                    name=name, layer=l, sublayer="btga", head=h, kind="induction", expr=ex,
                    relp_score=relp_score, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(ex),
                    ablate_kl=round(ab_kl, 5), metrics=meta, is_hole=False,
                    notes=f"conditional induction + BOS sink (ind_mass={ind_mass:.3f}, bos_unmatched={bos_no_ind:.2f})",
                )

    # 2. Previous-token shift head (`prev1_mass >= 0.65`)
    if prev1_mass >= 0.65:
        ex = ["fetch", ["select", ["=", ["-", "pos", 1], ["key", "pos"]]], "tok"] if lst.pos_embed else ["shift", 1, "tok"]
        return LMCircuitEntry(
            name=name, layer=l, sublayer="btga", head=h, kind="shift", expr=ex,
            relp_score=relp_score, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(ex),
            ablate_kl=round(ab_kl, 5), metrics=meta, is_hole=False,
            notes=f"previous-token shift head (prev1_mass={prev1_mass:.3f})",
        )

    # 3. Duplicate-token matching head (`dup_mass >= 0.30`)
    if dup_mass >= 0.30 and has_dup.any():
        # Verify W_U dot polarity on matched duplicate positions (`copy` vs `suppress` vs `neutral`)!
        ov_val = l_cache["ov"][vs:, :, h * ly.head_dim : (h + 1) * ly.head_dim].detach().float().cpu().numpy().astype(np.float64)
        Wo_h = ly.ov[h, :, 2].astype(np.float64)  # [D, d]
        w_dup = (ov_val @ Wo_h)[has_dup]
        dup_tok = x_va[has_dup]
        dup_dots = np.sum(w_dup * W_U[dup_tok], axis=-1)
        pos_dup_rate = float((dup_dots > 0).mean())
        dup_dot_mean = float(dup_dots.mean())
        if pos_dup_rate >= 0.65 and dup_dot_mean > 0.0:
            polarity = "copy"
        elif pos_dup_rate <= 0.35 and dup_dot_mean < 0.0:
            polarity = "suppress"
        else:
            polarity = "neutral"
        meta["dup_logit_positive_rate"] = round(pos_dup_rate, 3)
        meta["dup_logit_mean"] = round(dup_dot_mean, 3)
        meta["readout_polarity"] = polarity

        ker_op = "select" if dup_mass >= 0.65 else "select~"
        ex = ["fetch", [ker_op, ["=", "tok", ["key", "tok"]]], "tok", "'none"]
        # Causal route patch on `[vs:]`: symbolic duplicate-key attention vs wrong-lag (`shift 2`) control!
        r_in = l_cache.get("_r_in_val")
        if B_tot <= 64 and T <= 512 and r_in is not None:
            A_sym = np.zeros_like(A_va)
            for bi in range(A_va.shape[0]):
                for ti in range(T):
                    if has_dup[bi, ti]:
                        ms = np.where(dup_mask[bi, ti])[0]
                        A_sym[bi, ti, ms[-1]] = 1.0
                    else:
                        A_sym[bi, ti, 0] = 1.0
            prev2 = np.concatenate([np.full((x_va.shape[0], 2), -1), x_va[:, :-2]], axis=1) if T > 2 else prev_tok
            ctrl_mask = (prev2[:, :, None] == x_va[:, None, :]) & (prev2[:, :, None] >= 0) & tril_past
            ctrl_mask[:, :, 0] = False
            A_ctrl = np.zeros_like(A_va)
            for bi in range(A_va.shape[0]):
                for ti in range(T):
                    ms = np.where(ctrl_mask[bi, ti])[0]
                    if len(ms):
                        A_ctrl[bi, ti, ms[-1]] = 1.0
                    else:
                        A_ctrl[bi, ti, 0] = 1.0
            nr_v = F.rms_norm(r_in, (lst.d,), None, EPS)
            Wv_h = torch.as_tensor(ly.ov[h, :, 1], device=r_in.device, dtype=r_in.dtype)
            v_h = nr_v @ Wv_h.T
            o_sym = torch.matmul(torch.as_tensor(A_sym, device=r_in.device, dtype=r_in.dtype), v_h)
            o_ctrl = torch.matmul(torch.as_tensor(A_ctrl, device=r_in.device, dtype=r_in.dtype), v_h)
            pr_sym = {(l, h, c): o_sym[:, :, c] for c in range(ly.head_dim)}
            pr_ctrl = {(l, h, c): o_ctrl[:, :, c] for c in range(ly.head_dim)}
            lg_sym = interp.interpret(lst, x_val, patch_route=pr_sym, logits_only=True, prepared=prep).logits
            lg_ctrl = interp.interpret(lst, x_val, patch_route=pr_ctrl, logits_only=True, prepared=prep).logits
            dup_pm = torch.as_tensor(has_dup, device=x_val.device)
            sym_kl, sym_ag = _kl_and_agree(base_logits_val, lg_sym, dup_pm)
            ctrl_kl, ctrl_ag = _kl_and_agree(base_logits_val, lg_ctrl, dup_pm)
            meta["dup_patch_agree"] = round(sym_ag, 4)
            meta["dup_ctrl_agree"] = round(ctrl_ag, 4)
            if sym_kl < ctrl_kl:
                return LMCircuitEntry(
                    name=name, layer=l, sublayer="btga", head=h, kind="dup-copy", expr=ex,
                    relp_score=relp_score, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(ex),
                    causal_kl=round(sym_kl, 5), control_kl=round(ctrl_kl, 5), ablate_kl=round(ab_kl, 5),
                    metrics=meta, is_hole=False,
                    notes=f"duplicate-token attention ({polarity}, dup_mass={dup_mass:.3f}, dot+={pos_dup_rate:.2f})",
                )
            meta["dup_gate_failed"] = f"c_kl={sym_kl:.5f} >= ctrl_kl={ctrl_kl:.5f}"
        else:
            return LMCircuitEntry(
                name=name, layer=l, sublayer="btga", head=h, kind="dup-copy", expr=ex,
                relp_score=relp_score, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(ex),
                ablate_kl=round(ab_kl, 5), metrics=meta, is_hole=False,
                notes=f"duplicate-token attention ({polarity}, dup_mass={dup_mass:.3f}, dot+={pos_dup_rate:.2f})",
            )

    # 4. Local-window recency head (`local4_mass >= 0.80` with low BOS mass)
    if local4_mass >= 0.80 and bos_mass < 0.25:
        ex = (
            ["fetch", ["select~", ["<=", ["-", "pos", 4], ["key", "pos"], "pos"]], "tok"]
            if lst.pos_embed
            else ["fetch", ["ema~", 0.5], "tok"]
        )
        return LMCircuitEntry(
            name=name, layer=l, sublayer="btga", head=h, kind="local-win", expr=ex,
            relp_score=relp_score, bank_dof=bank_dof, expr_dof=shrdlu.expr_dof(ex),
            ablate_kl=round(ab_kl, 5), metrics=meta, is_hole=False,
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
    cfg = config or LMDecompileConfig()
    rng = np.random.default_rng(cfg.seed)
    dev = torch.device(cfg.device) if cfg.device is not None else x.device
    x_dev = x.to(dev)
    B, T = x_dev.shape
    vs = max(1, B // 2)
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
        lc = base_run.layers[l]
        if mx == "bgdn":
            entry = _lift_lm_bgdn_head(
                lst, l, h, ly, lc, x_np, vs, sc, base_logits_val, x_val, pm_val,
                prep, rng, decode_token, cfg, name=f"c{idx}",
            )
        else:
            # Pass pre-attn validation residual for causal route patching!
            lc_ext = dict(lc)
            lc_ext["_r_in_val"] = base_run.resid[f"L{l} attn"][vs:]
            entry = _lift_lm_btga_head(
                lst, l, h, ly, lc_ext, x_np, vs, sc, base_logits_val, x_val, pm_val,
                prep, W_U, rng, cfg, name=f"c{idx}",
            )
        circuits.append(entry)

    # --- Step 3: Inspect Top-RelP Late-Layer MLPs for `scale-temp` and Sparse `W_U` `combine` Rules ---
    combine_rules: list[Any] = []
    scale_temp_entry: LMCircuitEntry | None = None
    null_temp_units: list[tuple[int, int, float]] = []

    for sc, l, m in mlp_rank:
        ly = lst.layers[l]
        wd = ly.mlp[m, 2].astype(np.float64)
        wd_norm = float(np.linalg.norm(wd))
        if wd_norm <= 1e-6:
            continue
        # Final-layer W_U-null-space temperature check!
        if l == lst.n_layers - 1 and wu_rms_col > 1e-10:
            proj_norm = math.sqrt(max(0.0, float(wd @ (G_U @ wd))))
            if proj_norm / (wu_rms_col * wd_norm) < 0.12:
                null_temp_units.append((l, m, sc))
                continue
        # Sparse W_U readout rule check on late layers (`l >= L - 3`)!
        if l >= max(0, lst.n_layers - 3):
            u_m = W_U @ wd  # [V] — 1 fast matvec!
            abs_u = np.abs(u_m)
            top_i = int(np.argmax(abs_u))
            kurt_ratio = float((abs_u[top_i] ** 2) / max(1e-12, float(np.mean(u_m**2))))
            # Sharply sparse W_U output (top token > 40x mean-square energy!)
            if kurt_ratio >= 40.0:
                m_act = base_run.layers[l]["mlp"][:, :, m].detach().float().cpu().numpy().astype(np.float64)
                act_tr, act_va = m_act[:vs], m_act[vs:]
                # Check if unit fires predominantly on a small set of tokens (precision > 0.70 on val!)
                hi_th = float(np.quantile(np.abs(act_tr), 0.95))
                if hi_th > 1e-4:
                    fired_tr = np.abs(act_tr) >= hi_th
                    tids, cnts = np.unique(x_np[:vs][fired_tr], return_counts=True)
                    top_tr = [int(t) for t, c in sorted(zip(tids.tolist(), cnts.tolist()), key=lambda p: -p[1])[:3] if c >= 2]
                    if top_tr:
                        va_in = np.isin(x_np[vs:], top_tr)
                        if va_in.any() and (~va_in).any():
                            m_in = float(act_va[va_in].mean())
                            m_out = float(act_va[~va_in].mean())
                            if abs(m_in) > 3.0 * (abs(m_out) + 1e-4):
                                sgn_eff = m_in * float(u_m[top_i])
                                op = "boost" if sgn_eff > 0 else "suppress"
                                w_eff = _round_clean(abs(sgn_eff))
                                rule = [op, _in_tok_expr(top_tr), top_i, w_eff]
                                combine_rules.append(rule)
                                circuits.append(LMCircuitEntry(
                                    name=f"m_{l}_{m}", layer=l, sublayer="mlp", head=None,
                                    kind="combine-rule", expr=rule, relp_score=sc,
                                    bank_dof=int(np.count_nonzero(np.abs(ly.mlp[m]) > 1e-4)),
                                    expr_dof=shrdlu.expr_dof(rule), is_hole=False,
                                    metrics={
                                        "target_tok": (top_i, _tok_label(top_i, decode_token)),
                                        "trigger_toks": [(t, _tok_label(t, decode_token)) for t in top_tr],
                                        "wu_peak_ratio": round(kurt_ratio, 1),
                                    },
                                    notes=f"sparse W_U {op} ({_tok_label(top_i, decode_token)}, peak={kurt_ratio:.1f}x)",
                                ))

    if null_temp_units:
        l_last = lst.n_layers - 1
        ly_last = lst.layers[l_last]
        m_idxs = [m for _, m, _ in null_temp_units]
        m_act = base_run.layers[l_last]["mlp"][:vs, :, m_idxs].detach().float().cpu().numpy().astype(np.float64)
        nt_delta = m_act @ ly_last.mlp[m_idxs, 2].astype(np.float64)
        r_out = base_run.resid["output"][:vs].detach().float().cpu().numpy().astype(np.float64)
        rho_w = np.sqrt(np.mean(r_out**2, axis=-1) + EPS)
        rho_wo = np.sqrt(np.mean((r_out - nt_delta) ** 2, axis=-1) + EPS)
        t_med = _round_clean(float(np.median(rho_w / np.maximum(rho_wo, 1e-8))))
        if abs(float(t_med) - 1.0) > 0.03:
            scale_temp_entry = LMCircuitEntry(
                name="temp_ctrl", layer=l_last, sublayer="mlp", head=None, kind="scale-temp",
                expr=["scale-temp", "lg", t_med], relp_score=sum(s for _, _, s in null_temp_units),
                bank_dof=sum(int(np.count_nonzero(np.abs(ly_last.mlp[m]) > 1e-4)) for m in m_idxs),
                expr_dof=2, is_hole=False,
                metrics={"n_units": len(m_idxs), "T_med": t_med},
                notes=f"{len(m_idxs)} W_U-null-space temperature units (T={t_med})",
            )
            circuits.append(scale_temp_entry)

    # --- Step 4: Assemble Standalone `.shrdlu` Program ---
    body: list[Any] = []
    copy_rules: list[Any] = []
    for c in circuits:
        if c.sublayer in ("bgdn", "btga"):
            body.append(["define", c.name, c.expr])
            if not c.is_hole:
                if c.kind == "dup-copy":
                    pol = c.metrics.get("readout_polarity", "neutral")
                    if pol == "copy":
                        copy_rules.append(["copy", c.name, 1.0])
                    elif pol == "suppress":
                        copy_rules.append(["suppress", ["<>", c.name, "'none"], c.name, 1.0])
                elif c.kind == "induction":
                    pos_r = c.metrics.get("copy_logit_positive_rate", 1.0)
                    if pos_r >= 0.50:
                        copy_rules.append(["copy", c.name, 1.0])
                    elif pos_r <= 0.35:
                        copy_rules.append(["suppress", ["<>", c.name, "'none"], c.name, 1.0])
                elif c.kind == "kv-get":
                    copy_rules.append(["copy", c.name, 1.0])
    # Combine lifted sparse readout rules + honest residual hole for remaining dense LM computation!
    all_rules: list[Any] = [*copy_rules, *combine_rules, ["?", ["in", *[c.name for c in circuits if c.sublayer in ("bgdn", "btga")][:6]], ["out", lst.out]]]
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
