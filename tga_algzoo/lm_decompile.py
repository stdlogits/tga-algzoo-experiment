"""Unit-circuit LM-scale mechanistic decompiler (`tga_algzoo/lm_decompile.py`).

Decompiles `btga`, `hybrid`, and `bgdn` language models (`d >= 256`, `V >= 10k`, `L >= 8`,
heterogeneous `(H_l, D_l)`, and optional banked depth routing) at the **unit-circuit level**
(individual MLP poles, OV neuron poles, bGDN QK memory slots, bTGA `(Q_i, K_j, B_{h,ij})`
attention-neuron pairs, and `alpha`/`beta` controls — never treating heads as black boxes):

1. **Exact RelP R-Lens, S-Lens & Unit Localization (`tga_algzoo/lens.py` + `relp.py`):**
   - Fits exact RelP-linearized S-lenses (`K_l`: `embed -> site`) and R-lenses (`J_l`: `site ->
     output`) plus residual RMS metrics `s2` on the train split `[:vs]`.
   - Ranks individual MLP poles, OV poles, bGDN QK slots, and bTGA attention-neuron pairs by
     RelP attribution (optionally scoped to `pos_mask`) and verifies unit-level subcircuit
     faithfulness on held-out `[vs:]`.
2. **Seven Unit-Derived Circuit Families (Zero Search, Zero Secret Weights):**
   - **Monosemantic `bGDN` OV-channel circuits**: splits heads into per-channel circuits (and
     unifies co-firing/aligned channels across heads and layers!) for conv shifts (`shift`),
     conjunctive bigrams (`(and (in? (shift k tok) V) (in? tok G))`), decaying context/topic
     states (`accum~`), and write-gated sharp-reset latches (`latch`).
   - **`bGDN` associative QK-slot circuits**: unrolls `A_gdn = W L^{-1} diag(β)` and exact
     per-slot -> OV transport energy (`bgdn_slot_to_ov_energy`) to lift `(kv-get (kv-store ...) ...)`.
   - **`bTGA` content-matching & induction sub-head circuits**: splits positive-copy vs.
     negative-suppress OV channels via `W_U` dot polarity and verifies causally via vectorized
     per-channel `patch_route` vs. wrong-lag control.
   - **`bTGA` feature-to-feature attention-neuron circuits**: extracts individual `(Q_i, K_j, B_{h,ij})`
     attention-neuron pairs ranked by exact centered pair credit (`lens.btga_pair_credits`) and emits
     concise `(attend~ Q_set K_set tok)` / `(-attend~ ...)`, verified causally by `patch_B` on that
     exact wire comparing KL on active vs. inactive positions.
   - **Monosemantic & hierarchically composed MLP-pole circuits**: reads MLP poles across ALL layers
     through S-lens, R-lens, and incoming metric-weighted `UnitEdge`s (`lens.trace_unit_edges`) —
     composing downstream MLP rules directly on top of upstream lifted circuits when causally aligned!
   - **Superposition-resolved cooperative circuits**: groups co-firing superposed MLP + OV poles
     whose router-weighted constructive R-lens/`W_U` sum cancels individual interference noise
     to isolate a sharp low-DOF target set, verified by bank-only causal ablation on `[vs:]`.
   - **Null-space temperature/entropy circuits (`scale-temp`)**: late MLP poles lying in `W_U`'s
     near-null space (accounting for banked `readout_router` weights when present).
3. **Strict DOF Compression, Held-Out Causal Controls & Executable `.shrdlu` Output:**
   - Every lifted circuit must strictly compress DOF (`expr_dof < bank_dof`) and pass a held-out
     causal intervention vs. freedom-matched control on `[vs:]`.
   - Emits a standalone, human-readable, parseable, check-clean `.shrdlu` program (zero hardware
     IDs in `.shrdlu` syntax; optional decoded token gloss comments) plus full unit-level
     provenance and `UnitEdge` circuit graph in the result sidecar.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import asm, interp, lens, relp, shrdlu
from .decompile import _round_clean

EPS = asm.EPS


@dataclass
class LMDecompileConfig:
    """Knobs for unit-circuit LM decompilation."""

    # Unit selection budgets (individual units, NOT whole heads!)
    top_k_ov_units: int = 128          # top RelP/kurtosis OV neuron poles to inspect
    top_k_mlp_units: int = 192         # top RelP MLP poles to inspect across all layers
    top_k_attn_pairs: int = 24         # top bTGA (Q_i, K_j, B_ij) attention-neuron pairs to inspect
    top_k_qk_heads: int = 8            # top bGDN heads to unroll for QK-slot associative/latch analysis
    top_k_btga_heads: int = 8          # top bTGA heads to inspect for sub-head induction/dup OV banks
    top_k_coop_contexts: int = 16      # max superposition-resolved cooperative circuits to derive
    # Backwards-compatible aliases (mapped if explicitly lowered by callers)
    top_k_heads: int | None = None
    top_k_mlps: int | None = None
    # Selectivity, DOF & causal thresholds
    min_relp_frac: float = 0.005
    min_induction_mass: float = 0.12
    min_copy_boost: float = 0.25
    max_set_tokens: int = 8            # cap token-class / target-set size (keeps DOF compressed & legible)
    min_wu_energy_frac: float = 0.15   # V-invariant top-k logit energy fraction for R-lens/W_U rules
    fit_rs_lens: bool = True           # compute exact RelP R-lens & S-lens (disable only for ultra-tiny mocks)
    verify_subcircuit: bool = True     # measure unit-level subcircuit faithfulness on held-out [vs:]
    eval_symbolic: bool = True         # execute pure symbolic .shrdlu via shrdlu.eval_program on [vs:]
    device: str | torch.device | None = None
    dtype: torch.dtype = torch.float32
    seed: int = 0


@dataclass
class LMCircuitEntry:
    """One lifted (or honestly holed) unit-circuit in the decompiled LM."""

    name: str
    kind: str                          # shift | bigram | topic-state | latch | kv-get | induction | dup-copy | attn-neuron | local-win | mlp-rule | coop-rule | scale-temp | hole
    expr: Any
    units: list[str]                   # exact etaoin unit IDs implementing this circuit
    layers: list[int]
    relp_score: float
    bank_dof: int
    expr_dof: int
    causal_kl: float | None = None
    control_kl: float | None = None
    ablate_kl: float | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    is_hole: bool = False
    notes: str = ""
    gloss: str = ""                    # human-readable token gloss (emitted as `; ...` comment)
    # Backwards-compatible single-layer/head accessors for CLI JSON / callers
    layer: int = -1
    sublayer: str = "circuit"
    head: int | None = None


@dataclass
class LMDecompileResult:
    """Unit-circuit LM decompilation output: executable `.shrdlu` + full unit-graph sidecar."""

    program: shrdlu.Program
    text: str
    circuits: list[LMCircuitEntry]
    edges: list[lens.UnitEdge]
    subcircuit_metrics: dict[str, Any]
    stats: dict[str, Any]


# --- Memory-safe metrics & helpers ---------------------------------------------------------------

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
        return repr(decode_token(int(tid)))
    except Exception:
        return str(tid)


def _slug_name(prefix: str, tids: list[int], decode_token: Callable[[int], str] | None, used: set[str]) -> str:
    """Create a clean, unique, human-readable Scheme identifier (no layer/head/unit IDs!)."""
    parts: list[str] = []
    if decode_token is not None:
        for t in tids[:2]:
            try:
                raw = decode_token(int(t)).strip().lower()
            except Exception:
                raw = ""
            clean = re.sub(r"[^a-z0-9]+", "", raw)[:10]
            if clean and clean not in parts:
                parts.append(clean)
    base = f"{prefix}-{'-'.join(parts)}" if parts else prefix
    if base not in used:
        used.add(base)
        return base
    i = 2
    while f"{base}-{i}" in used:
        i += 1
    name = f"{base}-{i}"
    used.add(name)
    return name


def _in_set_expr(stream_expr: Any, tok_ids: list[int]) -> Any:
    """Build concise `(in? stream (c0 c1 ...))` (or `(= stream c0)` for singleton)."""
    uniq = list(dict.fromkeys(int(t) for t in tok_ids))
    if len(uniq) == 1:
        return ["=", stream_expr, uniq[0]]
    return ["in?", stream_expr, uniq]


def _gloss_tokens(tok_ids: list[int], decode_token: Callable[[int], str] | None, limit: int = 5) -> str:
    if decode_token is None:
        return ""
    return ", ".join(_tok_label(t, decode_token) for t in tok_ids[:limit])


def _conv_lag_unit(conv_1d: np.ndarray) -> tuple[int, float]:
    """Return `(dominant_lag, energy_frac)` for one channel's `[K]` causal conv taps."""
    e = conv_1d.astype(np.float64) ** 2
    tot = float(e.sum())
    if tot < 1e-12:
        return 0, 0.0
    K = len(e)
    top = int(np.argmax(e))
    return int(K - 1 - top), float(e[top] / tot)


def _ov_unit_dof(ly: asm.Layer, h: int, c: int, eps: float = 1e-4) -> int:
    cnt = int(np.count_nonzero(np.abs(ly.ov[h, c]) > eps))
    if ly.mixer == "bgdn":
        cnt += int(np.count_nonzero(np.abs(ly.v_conv[h, c]) > eps))
    return max(1, cnt)


def _mlp_unit_dof(ly: asm.Layer, m: int, eps: float = 1e-4) -> int:
    return max(1, int(np.count_nonzero(np.abs(ly.mlp[m]) > eps)))


def _qk_pair_dof(ly: asm.Layer, h: int, qi: int, kj: int, eps: float = 1e-4) -> int:
    cnt = (
        int(np.count_nonzero(np.abs(ly.q[h, qi]) > eps))
        + int(np.count_nonzero(np.abs(ly.k[h, kj]) > eps))
        + 1
    )
    if ly.mixer == "bgdn":
        cnt += int(np.count_nonzero(np.abs(ly.q_conv[h, qi]) > eps)) + int(np.count_nonzero(np.abs(ly.k_conv[h, kj]) > eps))
    return max(1, cnt)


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
    return max(1, c)


def _lag_arr(arr: np.ndarray, lag: int) -> np.ndarray:
    if lag <= 0:
        return arr
    if lag >= arr.shape[1]:
        return np.full_like(arr, -1)
    return np.concatenate([np.full((arr.shape[0], lag), -1, dtype=arr.dtype), arr[:, :-lag]], axis=1)


def _top_firing_tokens(
    act_tr: np.ndarray,
    x_tr: np.ndarray,
    *,
    max_tokens: int,
    q_hi: float = 0.96,
    min_count: int = 2,
) -> list[int]:
    """Extract the dominant triggering token IDs for a positive-pole activation on train split `[:vs]`."""
    hi = float(np.quantile(act_tr, q_hi))
    if hi <= 1e-4:
        return []
    fired = act_tr >= hi
    if int(fired.sum()) < min_count:
        return []
    tids, cnts = np.unique(x_tr[fired], return_counts=True)
    # Rank by enrichment * count so stop-words don't swamp genuine triggers
    valid_t = tids >= 0
    tids, cnts = tids[valid_t], cnts[valid_t]
    if len(tids) == 0:
        return []
    # Compute per-token mean activation on train split for those candidate tokens
    scored: list[tuple[float, int, int]] = []
    bg = float(np.mean(np.abs(act_tr))) + 1e-6
    for t, c in zip(tids.tolist(), cnts.tolist()):
        if c < min_count:
            continue
        m_t = x_tr == t
        ma = float(act_tr[m_t].mean())
        if ma > 2.2 * bg:
            scored.append((ma * math.log1p(c), int(t), int(c)))
    scored.sort(key=lambda z: -z[0])
    return [t for _, t, _ in scored[:max_tokens]]


def _select_sharp_targets(
    u_vec: np.ndarray,
    *,
    d_model: int = 0,
    max_targets: int = 6,
    min_energy_frac: float = 0.15,
    min_z: float = 5.0,
) -> tuple[str, list[int], float, float]:
    """From a `[C]` logit projection vector, check Parseval-normalized sharpness on a small target set.

    In `d`-dimensional residual space with `C >> d` output classes (e.g. `d=512, C=50000`), even a
    vector 100% aligned with one `W_U` row has raw energy share `~ d / C` (~1.0%) because of the
    `C / d` Parseval overcompleteness factor. Scaling raw energy by `max(1, C / d)` makes the
    concentration threshold invariant across both tiny (`C <= d`) and LM-scale (`C >> d`) models,
    and pairing with a tail z-score floor (`min_z`) rejects heavy-tailed random noise.

    Returns `(polarity, target_ids, parseval_energy, mean_top_logit)`.
    """
    u64 = u_vec.astype(np.float64)
    tot_e = float(np.sum(u64 ** 2))
    if tot_e < 1e-12:
        return "none", [], 0.0, 0.0
    C = len(u64)
    k = min(max_targets, C)
    mu = float(u64.mean())
    std = float(u64.std()) + 1e-12
    # Parseval overcompleteness factor: 1 when C <= d, C / d when C > d
    p_scale = float(C / d_model) if (d_model > 0 and C > d_model) else 1.0

    pos_idx = np.argpartition(-u64, k - 1)[:k]
    pos_idx = pos_idx[np.argsort(-u64[pos_idx])]
    pos_vals = u64[pos_idx]
    pos_z = float((pos_vals[0] - mu) / std) if len(pos_vals) else 0.0
    pos_keep = [int(i) for i, v in zip(pos_idx.tolist(), pos_vals.tolist()) if v > 0.65 * float(pos_vals[0]) and v > mu + 3.0 * std]
    if not pos_keep and pos_vals[0] > 0:
        pos_keep = [int(pos_idx[0])]
    pos_e = float(p_scale * np.sum(u64[pos_keep] ** 2) / tot_e) if pos_keep else 0.0

    neg_idx = np.argpartition(u64, k - 1)[:k]
    neg_idx = neg_idx[np.argsort(u64[neg_idx])]
    neg_vals = u64[neg_idx]
    neg_z = float((mu - neg_vals[0]) / std) if len(neg_vals) else 0.0
    neg_keep = [int(i) for i, v in zip(neg_idx.tolist(), neg_vals.tolist()) if v < 0.65 * float(neg_vals[0]) and v < mu - 3.0 * std]
    if not neg_keep and neg_vals[0] < 0:
        neg_keep = [int(neg_idx[0])]
    neg_e = float(p_scale * np.sum(u64[neg_keep] ** 2) / tot_e) if neg_keep else 0.0

    # At small C (e.g. C <= 32), z-score is bounded by sqrt(C - 1), so cap z_req cleanly!
    z_req = min(min_z, max(1.5, 0.55 * math.sqrt(max(1, C - 1)))) if C <= 64 else min_z
    if pos_e >= neg_e and pos_e >= min_energy_frac and pos_z >= z_req and pos_keep:
        return "boost", pos_keep, min(1.0, pos_e), float(np.mean(u64[pos_keep]))
    if neg_e > pos_e and neg_e >= min_energy_frac and neg_z >= z_req and neg_keep:
        return "suppress", neg_keep, min(1.0, neg_e), float(np.mean(-u64[neg_keep]))
    return "none", [], min(1.0, max(pos_e, neg_e)), 0.0


def _excess_kurtosis(mat_nt: np.ndarray) -> np.ndarray:
    """Excess kurtosis per column `[N, U]` -> `[U]`."""
    xc = mat_nt - mat_nt.mean(axis=0, keepdims=True)
    v = np.maximum(np.mean(xc ** 2, axis=0), 1e-12)
    return np.mean(xc ** 4, axis=0) / (v ** 2) - 3.0


# --- Core Unit-Circuit Decompiler ----------------------------------------------------------------

def decompile_lm(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    pos_mask: torch.Tensor | None = None,
    config: LMDecompileConfig | None = None,
    decode_token: Callable[[int], str] | None = None,
) -> LMDecompileResult:
    """Decompile an LM-scale `etaoin` listing into unit-derived `shrdlu` circuits + provenance graph."""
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
    # Honor legacy caller overrides if set
    top_k_qk_heads = cfg.top_k_heads if cfg.top_k_heads is not None else cfg.top_k_qk_heads
    top_k_btga_heads = cfg.top_k_heads if cfg.top_k_heads is not None else cfg.top_k_btga_heads
    top_k_mlp_units = cfg.top_k_mlps if cfg.top_k_mlps is not None else cfg.top_k_mlp_units

    rng = np.random.default_rng(cfg.seed)
    dev = torch.device(cfg.device) if cfg.device is not None else x.device
    x_dev = x.to(dev)
    B, T = x_dev.shape
    vs = B // 2
    x_tr_dev = x_dev[:vs]
    x_val = x_dev[vs:]
    pm_tr = None if pos_mask is None else pos_mask[:vs].to(dev)
    pm_val = None if pos_mask is None else pos_mask[vs:].to(dev)
    x_np = x.detach().cpu().numpy()
    x_tr, x_va = x_np[:vs], x_np[vs:]
    L, d, V, C = lst.n_layers, lst.d, lst.vocab, lst.out

    # --- Stage 1: Exact RelP Attribution + RelP R-Lens & S-Lens + Primal Cache ---
    t_relp = time.perf_counter()
    scores = relp.relp_attribution(lst, x_tr_dev, dtype=cfg.dtype, device=dev, pos_mask=pm_tr)
    relp_s = time.perf_counter() - t_relp

    t_lens = time.perf_counter()
    rs_lenses: lens.RSLenses | None = None
    if cfg.fit_rs_lens:
        rs_lenses = lens.fit_rs_lenses(
            lst, x_tr_dev, device=dev, dtype=torch.float32,
            skip_first=min(4, max(0, T // 8)), max_docs=min(vs, 16), max_seq=min(T, 128),
        )
    lens_s = time.perf_counter() - t_lens

    prep = interp.prepare_listing(lst, dev, cfg.dtype, logits_only=False)
    base_run = interp.interpret(lst, x_dev, dtype=cfg.dtype, device=dev, prepared=prep)
    base_logits_tr = base_run.logits[:vs]
    base_logits_val = base_run.logits[vs:]

    # Precompute W_U Gram `[d, d]` and device-resident W_U/W_E for fast batched lens reads!
    W_U_dev = prep.reads.float()          # [V, d]
    W_E_dev = prep.embed.float()          # [V, d]
    G_U = (W_U_dev.T @ W_U_dev).detach().cpu().numpy().astype(np.float64)
    W_U_np = lst.reads.astype(np.float32)
    wu_rms_col = math.sqrt(max(0.0, float(np.trace(G_U)) / max(1, d)))
    r_out_all = base_run.resid["output"].detach().float().cpu().numpy().astype(np.float64)
    rho_out_tr = float(np.median(np.sqrt(np.mean(r_out_all[:vs] ** 2, axis=-1) + EPS)))

    def _bank_readout_w(l: int) -> float:
        if lst.routing_block_size <= 0 or rs_lenses is None or rs_lenses.mean_readout_rw is None:
            return 1.0
        bi = 1 + (l // lst.routing_block_size)
        return float(rs_lenses.mean_readout_rw[bi]) if bi < len(rs_lenses.mean_readout_rw) else 1.0

    def _s_read_proj(l: int, site: str, cov_d: np.ndarray) -> np.ndarray:
        """Project read covector `cov_d` `[d]` to input token space `(tok V)` via S-lens."""
        if rs_lenses is not None:
            return rs_lenses.s_read(l, site, cov_d, W_E_dev)
        c_t = torch.as_tensor(cov_d.astype(np.float32), device=dev)
        return (W_E_dev @ c_t).detach().cpu().numpy()

    def _s_write_proj(l: int, site: str, vec_d: np.ndarray) -> np.ndarray:
        """Project write vector `vec_d` `[d]` to input token space `(tok V)` via `Σ_l^{-1}` + S-lens."""
        if rs_lenses is not None:
            return rs_lenses.s_write(l, site, vec_d, W_E_dev)
        v_t = torch.as_tensor(vec_d.astype(np.float32), device=dev)
        return (W_E_dev @ v_t).detach().cpu().numpy()

    def _r_read_proj(l: int, site: str, cov_d: np.ndarray) -> np.ndarray:
        """Project read covector `cov_d` `[d]` to draft output space `(out C)` via `Σ_l` + R-lens."""
        if rs_lenses is not None:
            return rs_lenses.r_read(l, site, cov_d, W_U_dev)
        c_t = torch.as_tensor(cov_d.astype(np.float32), device=dev)
        return (W_U_dev @ (c_t * _bank_readout_w(l))).detach().cpu().numpy()

    def _r_write_proj(l: int, site: str, vec_d: np.ndarray) -> np.ndarray:
        """Project residual write `vec_d` `[d]` to output logit space `(out C)` via R-lens."""
        if rs_lenses is not None:
            return rs_lenses.r_write(l, site, vec_d, W_U_dev)
        v_t = torch.as_tensor(vec_d.astype(np.float32), device=dev)
        return (W_U_dev @ (v_t * _bank_readout_w(l))).detach().cpu().numpy()

    def _s_lens_top(l: int, site: str, cov_d: np.ndarray, k: int = 8) -> list[int]:
        """Top-k input token IDs driving covector `cov_d` `[d]` via S-lens."""
        sc = _s_read_proj(l, site, cov_d)
        kk = min(k, len(sc))
        idx = np.argpartition(-sc, kk - 1)[:kk]
        idx = idx[np.argsort(-sc[idx])]
        return [int(i) for i in idx.tolist()]

    def _mlp_read_dir(l: int, m: int, sgn: int) -> np.ndarray:
        """Covariance-normalized SwiGLU pole read covector `ĝ + sgn * û` in `R^d`."""
        ly_m = lst.layers[l]
        g = ly_m.mlp[m, 0].astype(np.float64)
        up = ly_m.mlp[m, 1].astype(np.float64)
        cov = None if (rs_lenses is None or rs_lenses.cov_mlp is None) else rs_lenses.cov_mlp[l]
        if cov is not None:
            ng = math.sqrt(max(0.0, float(g @ (cov @ g)))) + 1e-12
            nu = math.sqrt(max(0.0, float(up @ (cov @ up)))) + 1e-12
        else:
            ng = float(np.linalg.norm(g)) + 1e-12
            nu = float(np.linalg.norm(up)) + 1e-12
        return (g / ng) + (1.0 if sgn > 0 else -1.0) * (up / nu)

    draft_top1_cache: dict[tuple[int, str], np.ndarray] = {}

    def _layer_draft_top1(l: int, site: str, chunk: int = 512) -> np.ndarray:
        """Chunked R-lens draft top-1 output prediction `[B, T]` entering `(l, site)`."""
        key = (l, site)
        if key in draft_top1_cache:
            return draft_top1_cache[key]
        r_site = base_run.resid[f"L{l} {site}"].detach().float()  # [B, T, d]
        if rs_lenses is not None:
            R_m = torch.as_tensor(
                (rs_lenses.R_attn[l] if site == "attn" else rs_lenses.R_mlp[l]).astype(np.float32),
                device=dev,
            )
            r_eff = r_site @ R_m.T
        else:
            r_eff = r_site * _bank_readout_w(l)
        r_flat = r_eff.reshape(-1, d)
        n_tok = int(r_flat.shape[0])
        out_ids = np.empty(n_tok, dtype=np.int64)
        for s in range(0, n_tok, chunk):
            lg_c = r_flat[s : s + chunk] @ W_U_dev.T
            out_ids[s : s + chunk] = lg_c.argmax(dim=-1).detach().cpu().numpy()
        res = out_ids.reshape(B, T)
        draft_top1_cache[key] = res
        return res

    def _classify_basis(reads_r: bool, pol_s: str, pol_r: str) -> str:
        r_src = "R" if reads_r else "S"
        has_s = pol_s != "none"
        has_r = pol_r != "none"
        if has_s and has_r:
            return f"{r_src}->S+R"
        if has_r:
            return f"{r_src}->R"
        if has_s:
            return f"{r_src}->S"
        return f"{r_src}->latent"

    # --- Rank INDIVIDUAL units (OV poles, MLP poles, bTGA Q/K/B pairs, bGDN QK heads) ---
    ov_rank: list[tuple[float, int, int, int, str]] = []  # (relp, l, h, c, mixer)
    for l, ly in enumerate(lst.layers):
        for h in range(ly.heads):
            for c in range(ly.head_dim):
                sc = float(scores["ov"][l, h, c])
                if sc > 0:
                    ov_rank.append((sc, l, h, c, ly.mixer))
    ov_rank.sort(key=lambda z: -z[0])
    max_ov_sc = ov_rank[0][0] if ov_rank else 1.0
    sel_ov_units = [z for z in ov_rank[: cfg.top_k_ov_units] if z[0] >= cfg.min_relp_frac * max_ov_sc]

    mlp_rank: list[tuple[float, int, int]] = []  # (relp, l, m)
    if lst.mlp_dim > 0:
        ms = scores["mlp"]
        max_m_sc = float(ms.max()) if ms.size else 1.0
        n_pick = min(top_k_mlp_units, ms.size)
        flat_idx = np.argsort(-ms.reshape(-1))[:n_pick]
        for fi in flat_idx.tolist():
            li, mi = divmod(fi, lst.mlp_dim)
            sc = float(ms[li, mi])
            if sc > 0 and sc >= cfg.min_relp_frac * max(max_m_sc, 1e-12):
                mlp_rank.append((sc, li, mi))

    # Measure unit-level subcircuit faithfulness on `[vs:]` (mean-ablating non-selected OV + MLP units!)
    total_ov_cnt = sum(ly.heads * ly.head_dim for ly in lst.layers)
    total_mlp_cnt = L * lst.mlp_dim
    subcircuit_metrics: dict[str, Any] = {
        "n_total_ov_units": total_ov_cnt,
        "n_selected_ov_units": len(sel_ov_units),
        "n_total_mlp_units": total_mlp_cnt,
        "n_selected_mlp_units": len(mlp_rank),
        "relp_time_s": round(relp_s, 3),
        "rs_lens_time_s": round(lens_s, 3),
    }
    if cfg.verify_subcircuit and sel_ov_units:
        # Mean-ablate non-selected OV units on held-out [vs:] to measure unit-level OV faithfulness
        sel_ov_set = {(l, h, c) for _, l, h, c, _ in sel_ov_units}
        ab_ov_only: dict[str, torch.Tensor] = {}
        for l, ly in enumerate(lst.layers):
            ov_tr = base_run.layers[l]["ov"][:vs]
            ov_mu = ov_tr.mean(dim=0, keepdim=True)
            for h in range(ly.heads):
                for c in range(ly.head_dim):
                    if (l, h, c) not in sel_ov_set:
                        ab_ov_only[f"L{l} OV {h}.{c}"] = ov_mu[:, :, h * ly.head_dim + c]
        run_ov_sub = interp.interpret(lst, x_val, ablate=ab_ov_only, logits_only=True, prepared=prep)
        ov_kl, ov_ag = _kl_and_agree(base_logits_val, run_ov_sub.logits, pm_val)
        subcircuit_metrics["kept_ov_units_kl"] = round(ov_kl, 5)
        subcircuit_metrics["kept_ov_units_agree"] = round(ov_ag, 4)

    used_names: set[str] = {"tok", "pos", "x", "n", "lg", "draft", "uniform"}
    circuits: list[LMCircuitEntry] = []
    claimed_ov: set[tuple[int, int, int]] = set()
    claimed_mlp: set[tuple[int, int]] = set()
    lifted_unit_dof: dict[str, int] = {}
    stream_exprs: list[tuple[str, Any, str, str]] = []  # (name, expr, kind, gloss)
    combine_rules: list[tuple[Any, str]] = []           # Stage 1 input-driven rules
    refine_rules: list[tuple[Any, str]] = []            # Stage 2 R->R output-space draft refinement rules
    lazy_streams: dict[str, tuple[Any, str, str]] = {}  # materialized into stream_exprs iff composed downstream

    def _materialize_stream(s_nm: str) -> None:
        if s_nm in lazy_streams:
            ex_l, kd_l, gl_l = lazy_streams.pop(s_nm)
            stream_exprs.append((s_nm, ex_l, kd_l, gl_l))

    # Track active writer poles for `trace_unit_edges` + hierarchical upstream circuit composition!
    edge_srcs: list[tuple[int, str, int, int]] = []
    edge_dsts: list[tuple[int, str, int] | tuple[int, str, int, int]] = []
    unit_to_stream: dict[tuple[int, str, int, int], str] = {}
    stream_info: dict[str, dict[str, Any]] = {}

    # =============================================================================================
    # FAMILY 1 & 2: Individual bGDN OV-Channel Circuits (Sub-Head Split + Cross-Head Unification!)
    #   - Stateless lag-k conv shifts & conjunctive bigrams `(and (in? (shift k tok) V) (in? tok G))`
    #   - Monosemantic decaying topic/context/syntactic state channels `(accum~ dec (if trig? 1 0))`
    # =============================================================================================
    bgdn_state_candidates: list[dict[str, Any]] = []
    # Also scan top kurtosis bGDN OV channels across layers (monosemantic topic/syntax units often sit
    # in mid layers with very high kurtosis!)
    bgdn_ov_pool: dict[tuple[int, int, int], float] = {
        (l, h, c): sc for sc, l, h, c, mx in sel_ov_units if mx == "bgdn"
    }
    for l, ly in enumerate(lst.layers):
        if ly.mixer != "bgdn":
            continue
        ov_tr_np = base_run.layers[l]["ov"][:vs].detach().float().cpu().numpy().reshape(-1, ly.heads * ly.head_dim)
        kurt = _excess_kurtosis(ov_tr_np)
        rms = np.sqrt(np.mean(ov_tr_np ** 2, axis=0))
        k_score = rms * np.clip(kurt, 0.0, 250.0)
        for u in np.argsort(-k_score)[: max(2, min(6, ly.heads * ly.head_dim))].tolist():
            h, c = divmod(int(u), ly.head_dim)
            if (l, h, c) not in bgdn_ov_pool and rms[u] > 0.05 and kurt[u] >= 12.0:
                bgdn_ov_pool[(l, h, c)] = float(scores["ov"][l, h, c])

    for (l, h, c), sc_u in sorted(bgdn_ov_pool.items(), key=lambda kv: -kv[1]):
        ly = lst.layers[l]
        u = h * ly.head_dim + c
        act_all = base_run.layers[l]["ov"][:, :, u].detach().float().cpu().numpy().astype(np.float64)
        act_tr, act_va = act_all[:vs], act_all[vs:]
        # Bipolar pole-splitting: test BOTH + and - poles whenever secondary pole is substantial!
        p_max, n_max = float(act_tr.max()), float(abs(act_tr.min()))
        pole_signs = [1] if p_max >= n_max else [-1]
        if min(p_max, n_max) >= max(1.0, 0.35 * max(p_max, n_max)):
            pole_signs.append(-pole_signs[0])
        alpha_h = base_run.layers[l]["alpha"][:, :, h].detach().float().cpu().numpy().astype(np.float64)
        a_med = float(np.median(alpha_h[:vs]))
        v_lag, v_lf = _conv_lag_unit(ly.v_conv[h, c])
        v_conv_sum = float(ly.v_conv[h, c].sum())
        v_conv_sc = v_conv_sum if abs(v_conv_sum) > 1e-4 else 1.0

        for sgn in pole_signs:
            a_tr_p = act_tr * sgn
            a_va_p = act_va * sgn
            wv_eff = ly.ov[h, c, 1] * sgn * v_conv_sc
            wo_eff = ly.ov[h, c, 2] * sgn
            s_v_toks = _s_lens_top(l, "attn", wv_eff, k=6)
            u_s = _s_write_proj(l, "attn", wo_eff)
            pol_s, tgt_s, ef_s, _ = _select_sharp_targets(u_s, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
            u_r = _r_write_proj(l, "attn", wo_eff)
            pol_r, tgt_r, ef_r, mean_r = _select_sharp_targets(u_r, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
            ov_basis = _classify_basis(False, pol_s, pol_r)

            trig0 = _top_firing_tokens(a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)
            x_tr_lag = _lag_arr(x_tr, v_lag) if (1 <= v_lag < T) else x_tr
            trig_lag = _top_firing_tokens(a_tr_p, x_tr_lag, max_tokens=cfg.max_set_tokens) if (1 <= v_lag < T) else []

            # --- Sub-family 1a: Conjunctive Conv Bigram (`(and (in? (shift k tok) V_set) (in? tok G_set))`) ---
            if 1 <= v_lag < T and v_lf >= 0.65 and trig_lag and trig0:
                x_va_lag = _lag_arr(x_va, v_lag)
                conj_tr = np.isin(x_tr_lag, trig_lag[:4]) & np.isin(x_tr, trig0[:4])
                conj_va = np.isin(x_va_lag, trig_lag[:4]) & np.isin(x_va, trig0[:4])
                if conj_tr.sum() >= 2 and conj_va.sum() >= 2 and (~conj_va).any():
                    m_in_va = float(a_va_p[conj_va].mean())
                    m_out_va = float(np.mean(np.abs(a_va_p[~conj_va])))
                    if m_in_va > 4.0 * (m_out_va + 1e-4):
                        ov_tr_u = base_run.layers[l]["ov"][:vs, :, u]
                        off_val = ov_tr_u[torch.as_tensor(~conj_tr, device=dev)].mean() if (~conj_tr).any() else ov_tr_u.mean()
                        mu_u = torch.full((1, T), float(off_val.item()), device=dev, dtype=ov_tr_u.dtype)
                        lg_ab = interp.interpret(lst, x_val, ablate={f"L{l} OV {h}.{c}": mu_u}, logits_only=True, prepared=prep).logits
                        kl_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(conj_va, device=dev))
                        kl_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~conj_va, device=dev))
                        if kl_on > max(1e-5, 1.4 * kl_off):
                            ex = ["and", _in_set_expr(["shift", v_lag, "tok"], trig_lag[:4]), _in_set_expr("tok", trig0[:4])]
                            b_dof = _ov_unit_dof(ly, h, c)
                            e_dof = shrdlu.expr_dof(ex)
                            if e_dof < b_dof:
                                cname = _slug_name("bigram", [trig_lag[0], trig0[0]], decode_token, used_names)
                                gl = f"{_gloss_tokens(trig_lag[:3], decode_token)} -> {_gloss_tokens(trig0[:3], decode_token)}"
                                if pol_r != "none":
                                    gl += f" => {pol_r} {_gloss_tokens(tgt_r[:4], decode_token)}"
                                circuits.append(LMCircuitEntry(
                                    name=cname, kind="bigram", expr=ex,
                                    units=[f"L{l} OV {h}.{c}{'+' if sgn > 0 else '-'}"], layers=[l],
                                    relp_score=sc_u, bank_dof=b_dof, expr_dof=e_dof,
                                    ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                                    metrics={
                                        "basis": ov_basis, "v_lag": v_lag, "v_lag_frac": round(v_lf, 3),
                                        "s_v": s_v_toks[:4], "s_out": tgt_s[:4], "s_energy": round(ef_s, 3),
                                        "r_out": tgt_r[:4], "r_energy": round(ef_r, 3),
                                    },
                                    is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=h,
                                    notes=f"[{ov_basis}] conjunctive lag-{v_lag} OV bigram ({gl})",
                                ))
                                stream_exprs.append((cname, ex, "bigram", gl))
                                claimed_ov.add((l, h, c))
                                lifted_unit_dof[f"L{l} OV {h}.{c}"] = b_dof
                                edge_srcs.append((l, "ov", u, sgn))
                                unit_to_stream[(l, "ov", u, sgn)] = cname
                                stream_info[cname] = {
                                    "kind": "bool", "act_tr": a_tr_p, "act_va": a_va_p,
                                    "bool_tr": conj_tr, "bool_va": conj_va, "gloss": gl,
                                }
                                edge_dsts.append((l, "ov_v", u))
                                edge_dsts.append((l, "ov_g", u))
                                if pol_r in ("boost", "suppress") and tgt_r:
                                    w_eff = _round_clean(abs(float(a_tr_p[conj_tr].mean()) * mean_r / max(rho_out_tr, 1e-6)))
                                    if float(w_eff) > 0.05:
                                        combine_rules.append(([pol_r, cname, tgt_r if len(tgt_r) > 1 else tgt_r[0], w_eff], _gloss_tokens(tgt_r[:4], decode_token)))
                                continue

            # --- Sub-family 1b: Monosemantic Decaying State / Topic / Syntactic OV Channel ---
            if trig0:
                va_in = np.isin(x_va, trig0)
                if va_in.any() and (~va_in).any():
                    m_in_va = float(a_va_p[va_in].mean())
                    m_out_va = float(np.mean(np.abs(a_va_p[~va_in])))
                    if m_in_va > 2.8 * (m_out_va + 1e-4):
                        bgdn_state_candidates.append({
                            "l": l, "h": h, "c": c, "u": u, "sgn": sgn, "sc": sc_u,
                            "a_med": a_med, "v_lag": v_lag, "v_lf": v_lf,
                            "trig": trig0, "pol_r": pol_r, "tgt_r": tgt_r, "ef_r": ef_r, "mean_r": mean_r,
                            "s_v": s_v_toks, "act_tr": a_tr_p, "act_va": a_va_p,
                            "wo": wo_eff, "dof": _ov_unit_dof(ly, h, c),
                        })

    # Unify co-firing / aligned monosemantic bGDN OV channels across heads & layers into single circuits!
    used_cand: set[int] = set()
    for i, c0 in enumerate(bgdn_state_candidates):
        if i in used_cand:
            continue
        grp = [c0]
        used_cand.add(i)
        v0 = c0["act_tr"].reshape(-1)
        v0_n = np.linalg.norm(v0) + 1e-12
        for j in range(i + 1, len(bgdn_state_candidates)):
            if j in used_cand:
                continue
            cj = bgdn_state_candidates[j]
            vj = cj["act_tr"].reshape(-1)
            corr = float(np.dot(v0, vj) / (v0_n * (np.linalg.norm(vj) + 1e-12)))
            trig_ov = len(set(c0["trig"]) & set(cj["trig"])) / max(1, min(len(c0["trig"]), len(cj["trig"])))
            if corr >= 0.55 or (trig_ov >= 0.50 and abs(c0["a_med"] - cj["a_med"]) < 0.15):
                grp.append(cj)
                used_cand.add(j)

        # Merged triggers, constructive write sum, and causal bank-only ablation on `[vs:]`!
        trig_merged: list[int] = []
        for g in grp:
            for t in g["trig"]:
                if t not in trig_merged:
                    trig_merged.append(t)
        trig_merged = trig_merged[: cfg.max_set_tokens]
        va_in = np.isin(x_va, trig_merged)
        if not (va_in.any() and (~va_in).any()):
            continue
        # Causal bank ablation to inactive train baseline on held-out [vs:]
        tr_in_ov = np.isin(x_tr, trig_merged)
        ab_grp = {}
        for g in grp:
            ov_tr_u = base_run.layers[g["l"]]["ov"][:vs, :, g["u"]]
            off_val = ov_tr_u[torch.as_tensor(~tr_in_ov, device=dev)].mean() if (~tr_in_ov).any() else ov_tr_u.mean()
            ab_grp[f"L{g['l']} OV {g['h']}.{g['c']}"] = torch.full((1, T), float(off_val.item()), device=dev, dtype=ov_tr_u.dtype)
        lg_ab = interp.interpret(lst, x_val, ablate=ab_grp, logits_only=True, prepared=prep).logits
        kl_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(va_in, device=dev))
        kl_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~va_in, device=dev))
        if kl_on <= max(1e-5, 1.25 * kl_off):
            continue

        # Constructive dual S-lens & R-lens write sums across the unified OV bank!
        u_s_sum = np.zeros(V, dtype=np.float64)
        u_sum = np.zeros(C, dtype=np.float64)
        for g in grp:
            a_sc = float(g["act_tr"][np.isin(x_tr, trig_merged)].mean())
            u_s_sum += a_sc * _s_write_proj(g["l"], "attn", g["wo"])
            u_sum += a_sc * _r_write_proj(g["l"], "attn", g["wo"])
        pol_sg, tgt_sg, ef_sg, _ = _select_sharp_targets(u_s_sum, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
        pol_g, tgt_g, ef_g, mean_g = _select_sharp_targets(u_sum, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
        grp_basis = _classify_basis(False, pol_sg, pol_g)

        a_med_g = float(np.median([g["a_med"] for g in grp]))
        if a_med_g >= 0.35:
            dec_c = _round_clean(min(0.995, a_med_g), tol=0.01)
            ex = ["accum~", dec_c, ["if", _in_set_expr("tok", trig_merged), 1, 0]]
            ckind = "topic-state"
            pref = "ctx"
        else:
            ex = _in_set_expr("tok", trig_merged)
            ckind = "feature"
            pref = "feat"
        b_dof = sum(g["dof"] for g in grp)
        e_dof = shrdlu.expr_dof(ex)
        if e_dof >= b_dof:
            continue
        cname = _slug_name(pref, trig_merged, decode_token, used_names)
        gl = _gloss_tokens(trig_merged[:4], decode_token)
        if pol_g != "none":
            gl += f" => {pol_g} {_gloss_tokens(tgt_g[:4], decode_token)}"
        u_ids = [f"L{g['l']} OV {g['h']}.{g['c']}{'+' if g['sgn'] > 0 else '-'}" for g in grp]
        lyrs = sorted({g["l"] for g in grp})
        circuits.append(LMCircuitEntry(
            name=cname, kind=ckind, expr=ex, units=u_ids, layers=lyrs,
            relp_score=sum(g["sc"] for g in grp), bank_dof=b_dof, expr_dof=e_dof,
            ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
            metrics={
                "basis": grp_basis, "alpha_med": round(a_med_g, 4), "n_units": len(grp),
                "s_out": tgt_sg[:5], "s_energy": round(ef_sg, 3),
                "r_out": tgt_g[:5], "r_energy": round(ef_g, 3),
            },
            is_hole=False, gloss=gl, layer=lyrs[0], sublayer="bgdn", head=grp[0]["h"] if len(grp) == 1 else None,
            notes=f"[{grp_basis}] monosemantic {ckind} ({len(grp)} OV units, α={a_med_g:.3f}): {gl}",
        ))
        stream_exprs.append((cname, ex, ckind, gl))
        grp_act_tr = np.mean([g["act_tr"] for g in grp], axis=0)
        grp_act_va = np.mean([g["act_va"] for g in grp], axis=0)
        tr_in_g = np.isin(x_tr, trig_merged)
        stream_info[cname] = {
            "kind": "real" if ckind == "topic-state" else "bool",
            "act_tr": grp_act_tr, "act_va": grp_act_va,
            "bool_tr": tr_in_g, "bool_va": va_in, "gloss": gl,
            "decay": float(min(0.995, a_med_g)) if ckind == "topic-state" else 0.0,
        }
        for g in grp:
            claimed_ov.add((g["l"], g["h"], g["c"]))
            lifted_unit_dof[f"L{g['l']} OV {g['h']}.{g['c']}"] = g["dof"]
            edge_srcs.append((g["l"], "ov", g["u"], g["sgn"]))
            unit_to_stream[(g["l"], "ov", g["u"], g["sgn"])] = cname
            edge_dsts.append((g["l"], "ov_v", g["u"]))
            edge_dsts.append((g["l"], "ov_g", g["u"]))
        if pol_g in ("boost", "suppress") and tgt_g:
            # Calibrate logit weight to match `accum~`'s symbolic scale (so high-decay `accum~` doesn't blow up!)
            acc_scale = 1.0
            if ckind == "topic-state":
                p_trig = float(np.isin(x_tr, trig_merged).mean())
                eff_len = min(float(T), 1.0 / max(1e-3, 1.0 - min(0.995, a_med_g)))
                acc_scale = max(1.0, p_trig * eff_len)
            w_eff = _round_clean(abs(mean_g / (max(rho_out_tr, 1e-6) * acc_scale)))
            if float(w_eff) > 0.05:
                combine_rules.append(([pol_g, cname, tgt_g if len(tgt_g) > 1 else tgt_g[0], w_eff], _gloss_tokens(tgt_g[:4], decode_token)))

    # =============================================================================================
    # FAMILY 3: bGDN QK-Slot Associative Memory, Stateless Shift & Sharp-Reset Latch Circuits
    # =============================================================================================
    bgdn_head_rank: list[tuple[float, int, int]] = []
    for l, ly in enumerate(lst.layers):
        if ly.mixer != "bgdn":
            continue
        for h in range(ly.heads):
            sc = float(scores["ov"][l, h, : ly.head_dim].sum() + scores["alpha"][l, h] + scores["beta"][l, h])
            if sc > 0:
                bgdn_head_rank.append((sc, l, h))
    bgdn_head_rank.sort(key=lambda z: -z[0])
    tril_past = np.tril(np.ones((T, T), dtype=bool), k=-1)[None]

    for sc_h, l, h in bgdn_head_rank[:top_k_qk_heads]:
        ly = lst.layers[l]
        D = ly.head_dim
        alpha = base_run.layers[l]["alpha"][:, :, h].detach().float().cpu().numpy().astype(np.float64)
        beta = base_run.layers[l]["beta"][:, :, h].detach().float().cpu().numpy().astype(np.float64)
        a_med = float(np.median(alpha[:vs]))
        a_q05 = float(np.quantile(alpha[:vs], 0.05))
        b_q95 = float(np.quantile(beta[:vs], 0.95))

        # Check head-level stateless shift (for OV channels not yet claimed!)
        v_lags = [_conv_lag_unit(ly.v_conv[h, c]) for c in range(D)]
        v_active_e = np.sum(ly.v_conv[h].astype(np.float64) ** 2, axis=0)
        dom_v_lag = int(len(v_active_e) - 1 - int(np.argmax(v_active_e))) if float(v_active_e.sum()) > 1e-12 else 0
        dom_v_ch = [c for c, (vl, vf) in enumerate(v_lags) if vl == dom_v_lag and vf >= 0.70 and (l, h, c) not in claimed_ov]
        if a_med < 0.12 and 1 <= dom_v_lag < T and len(dom_v_ch) >= max(1, D // 4):
            ov_tr = base_run.layers[l]["ov"][:vs]
            ab_ch = {f"L{l} OV {h}.{c}": ov_tr[:, :, h * D + c].mean(dim=0, keepdim=True) for c in dom_v_ch}
            lg_ab = interp.interpret(lst, x_val, ablate=ab_ch, logits_only=True, prepared=prep).logits
            ab_kl, _ = _kl_and_agree(base_logits_val, lg_ab, pm_val)
            if ab_kl > 1e-4:
                ex = ["shift", dom_v_lag, "tok"]
                b_dof_s = sum(_ov_unit_dof(ly, h, c) for c in dom_v_ch)
                e_dof_s = shrdlu.expr_dof(ex)
                if e_dof_s < b_dof_s:
                    cname = _slug_name(f"shift{dom_v_lag}", [], decode_token, used_names)
                    u_ids = [f"L{l} OV {h}.{c}" for c in dom_v_ch]
                    circuits.append(LMCircuitEntry(
                        name=cname, kind="shift", expr=ex, units=u_ids, layers=[l],
                        relp_score=sc_h, bank_dof=b_dof_s, expr_dof=e_dof_s,
                        ablate_kl=round(ab_kl, 5), metrics={"v_lag": dom_v_lag, "n_channels": len(dom_v_ch), "alpha_med": round(a_med, 4)},
                        is_hole=False, gloss=f"lag-{dom_v_lag} token shift", layer=l, sublayer="bgdn", head=h,
                        notes=f"stateless lag-{dom_v_lag} conv shift ({len(dom_v_ch)}/{D} OV channels, α={a_med:.3f})",
                    ))
                    stream_exprs.append((cname, ex, "shift", f"lag-{dom_v_lag} token shift"))
                    for c in dom_v_ch:
                        claimed_ov.add((l, h, c))
                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = _ov_unit_dof(ly, h, c)
                    continue

        # Sharp-reset write-gated latch (`alpha -> 0` with `beta` active on trigger tokens, causal ALPHA patch vs permutation!)
        if a_q05 < 0.12 and a_med > 0.65:
            uniq_t, inv, cnts = np.unique(x_tr, return_inverse=True, return_counts=True)
            means = np.bincount(inv.reshape(-1), weights=alpha[:vs].reshape(-1)) / np.maximum(cnts, 1)
            rst = sorted([(int(t), int(c), float(m)) for t, c, m in zip(uniq_t.tolist(), cnts.tolist(), means.tolist()) if c >= 2 and m < 0.18], key=lambda z: (-z[1], z[2]))
            trig_ids = [z[0] for z in rst[: cfg.max_set_tokens]]
            if trig_ids:
                tm_va = np.isin(x_va, trig_ids)
                if tm_va.any() and (~tm_va).any():
                    a_on, a_off = float(alpha[vs:][tm_va].mean()), float(alpha[vs:][~tm_va].mean())
                    b_on, b_off = float(beta[vs:][tm_va].mean()), float(beta[vs:][~tm_va].mean())
                    if a_on < 0.25 and a_off > 0.55 and b_on >= 0.30 and b_on >= 0.50 * b_off:
                        a_hi = float(np.median(alpha[:vs][~np.isin(x_tr, trig_ids)]))
                        a_sym = np.where(tm_va, 0.0, a_hi).astype(np.float32)
                        ctrl_m = rng.permutation(tm_va.reshape(-1)).reshape(tm_va.shape)
                        a_ctrl = np.where(ctrl_m, 0.0, a_hi).astype(np.float32)
                        lg_sym = interp.interpret(lst, x_val, ablate={f"L{l} ALPHA {h}": torch.as_tensor(a_sym, device=dev)}, logits_only=True, prepared=prep).logits
                        lg_ctrl = interp.interpret(lst, x_val, ablate={f"L{l} ALPHA {h}": torch.as_tensor(a_ctrl, device=dev)}, logits_only=True, prepared=prep).logits
                        sym_kl, _ = _kl_and_agree(base_logits_val, lg_sym, pm_val)
                        ctrl_kl, _ = _kl_and_agree(base_logits_val, lg_ctrl, pm_val)
                        if sym_kl < 0.85 * ctrl_kl and sym_kl <= 0.50:
                            v_src = ["shift", dom_v_lag, "tok"] if (1 <= dom_v_lag < T and len(dom_v_ch) >= D // 2) else "tok"
                            ex = ["latch", _in_set_expr("tok", trig_ids), v_src]
                            b_dof_l = _head_bank_dof(ly, h)
                            e_dof_l = shrdlu.expr_dof(ex)
                            if e_dof_l < b_dof_l:
                                cname = _slug_name("latch", trig_ids, decode_token, used_names)
                                gl = _gloss_tokens(trig_ids[:4], decode_token)
                                u_ids = [f"L{l} ALPHA {h}", f"L{l} BETA {h}"] + [f"L{l} OV {h}.{c}" for c in range(D) if ly.ov[h, c, 2].any()]
                                circuits.append(LMCircuitEntry(
                                    name=cname, kind="latch", expr=ex, units=u_ids, layers=[l],
                                    relp_score=sc_h, bank_dof=b_dof_l, expr_dof=e_dof_l,
                                    causal_kl=round(sym_kl, 5), control_kl=round(ctrl_kl, 5),
                                    metrics={"val_alpha_on": round(a_on, 4), "val_beta_on": round(b_on, 4)},
                                    is_hole=False, gloss=gl, layer=l, sublayer="bgdn", head=h,
                                    notes=f"write-gated sharp-reset latch ({gl}, c_kl={sym_kl:.4f} vs ctrl={ctrl_kl:.4f})",
                                ))
                                stream_exprs.append((cname, ex, "latch", gl))
                                lifted_unit_dof[f"L{l} HEAD {h}"] = b_dof_l
                                for c in range(D):
                                    claimed_ov.add((l, h, c))
                                continue

        # Associative QK-slot circuit: check slot-level `q_routed · k` match separation + exact unrolled slot->OV energy!
        q_e_tap = np.sum(ly.q_conv[h].astype(np.float64) ** 2, axis=0)
        k_e_tap = np.sum(ly.k_conv[h].astype(np.float64) ** 2, axis=0)
        q_lag = int(len(q_e_tap) - 1 - int(np.argmax(q_e_tap))) if float(q_e_tap.sum()) > 1e-12 else 0
        k_lag = int(len(k_e_tap) - 1 - int(np.argmax(k_e_tap))) if float(k_e_tap.sum()) > 1e-12 else 0
        if q_lag < T and k_lag < T and dom_v_lag < T:
            qr = base_run.layers[l]["q_routed"][:, :, h].detach().float().cpu().numpy().astype(np.float64)
            kh = base_run.layers[l]["k"][:, :, h].detach().float().cpu().numpy().astype(np.float64)
            qt_tr, kt_tr = _lag_arr(x_tr, q_lag), _lag_arr(x_tr, k_lag)
            eq_tr = (qt_tr[:, :, None] == kt_tr[:, None, :]) & (qt_tr[:, :, None] >= 0) & tril_past
            neq_tr = (~eq_tr) & tril_past
            qt_va, kt_va = _lag_arr(x_va, q_lag), _lag_arr(x_va, k_lag)
            eq_va = (qt_va[:, :, None] == kt_va[:, None, :]) & (qt_va[:, :, None] >= 0) & tril_past
            neq_va = (~eq_va) & tril_past
            if eq_tr.sum() >= 8 and eq_va.sum() >= 8 and neq_va.sum() >= 20:
                dots_tr = np.matmul(qr[:vs], np.swapaxes(kh[:vs], -1, -2))
                dots_va = np.matmul(qr[vs:], np.swapaxes(kh[vs:], -1, -2))
                diff_tr = float(dots_tr[eq_tr].mean() - dots_tr[neq_tr].mean())
                diff_va = float(dots_va[eq_va].mean() - dots_va[neq_va].mean())
                z_kv = abs(diff_va) / (float(dots_va[neq_va].std()) + 1e-6)
                if diff_tr * diff_va > 0 and z_kv >= 2.2 and abs(diff_va) >= 0.12:
                    # Causal memory-write ablation (`beta -> 0`) on `[vs:]`
                    lg_nw = interp.interpret(
                        lst, x_val,
                        ablate={f"L{l} BETA {h}": torch.zeros((x_val.shape[0], T), device=dev, dtype=torch.float32)},
                        logits_only=True, prepared=prep,
                    ).logits
                    nw_kl, _ = _kl_and_agree(base_logits_val, lg_nw, pm_val)
                    if nw_kl > 1e-4:
                        # Identify the specific QK slots & fed OV channels via exact `unroll_bgdn_layer`!
                        r_in_sub = base_run.resid[f"L{l} attn"][: min(vs, 8)]
                        un_l = lens.unroll_bgdn_layer(ly, r_in_sub)
                        slot_ov = lens.bgdn_slot_to_ov_energy(un_l)[h].cpu().numpy()  # [D_k, D_v]
                        slot_e = slot_ov.sum(axis=1)
                        ov_e = slot_ov.sum(axis=0)
                        top_slots = [int(c) for c in np.argsort(-slot_e)[: max(4, D // 4)] if slot_e[c] > 0.05 * slot_e.max()]
                        top_ovs = [int(c) for c in np.argsort(-ov_e)[: max(4, D // 2)] if ov_e[c] > 0.05 * ov_e.max()]

                        # Fit per-OV-channel W_U polarity and mechanistic logit weight STRICTLY on train [:vs]!
                        vt_tr = _lag_arr(x_tr, dom_v_lag)
                        idx_k = np.arange(T, dtype=np.int64)[None, None, :]
                        last_m_tr = np.where(eq_tr, idx_k, -1).max(axis=-1)
                        has_kv_tr = last_m_tr >= 0
                        polarity = "neutral"
                        w_kv_eff = 1.0
                        if has_kv_tr.any() and top_ovs:
                            ov_tr_kv = base_run.layers[l]["ov"][:vs, :, h * D : (h + 1) * D].detach().float().cpu().numpy().astype(np.float64)
                            Wo_sel = ly.ov[h, top_ovs, 2].astype(np.float64)
                            Wo_kv = (Wo_sel @ rs_lenses.R_attn[l].T) if rs_lenses is not None else (Wo_sel * _bank_readout_w(l))
                            b_i, t_i = np.where(has_kv_tr)
                            ret_tok = vt_tr[b_i, last_m_tr[b_i, t_i]]
                            val_m = (ret_tok >= 0) & (ret_tok < C)
                            if val_m.any():
                                w_kv = (ov_tr_kv[:, :, top_ovs] @ Wo_kv)[b_i[val_m], t_i[val_m]]
                                kv_dots = np.sum(w_kv * W_U_np[ret_tok[val_m]], axis=-1)
                                pr_kv = float((kv_dots > 0).mean())
                                dm_kv = float(kv_dots.mean())
                                if pr_kv >= max(0.55, cfg.min_copy_boost) and dm_kv > 0:
                                    polarity = "copy"
                                    w_kv_eff = float(_round_clean(max(0.1, dm_kv / max(rho_out_tr, 1e-6))))
                                elif pr_kv <= 0.35 and dm_kv < 0:
                                    polarity = "suppress"
                                    w_kv_eff = float(_round_clean(max(0.1, -dm_kv / max(rho_out_tr, 1e-6))))
                        k_ex = ["shift", k_lag, "tok"] if k_lag > 0 else "tok"
                        v_ex = ["shift", dom_v_lag, "tok"] if dom_v_lag > 0 else "tok"
                        q_ex = ["shift", q_lag, "tok"] if q_lag > 0 else "tok"
                        dec = _round_clean(a_med, tol=0.02)
                        st_ex = ["kv-store", k_ex, v_ex] if float(dec) >= 0.98 else ["kv-store", k_ex, v_ex, dec]
                        ex = ["kv-get", st_ex, q_ex, "'none"]
                        b_dof_kv = _head_bank_dof(ly, h)
                        e_dof_kv = shrdlu.expr_dof(ex)
                        if e_dof_kv < b_dof_kv:
                            cname = _slug_name("kv-mem", [], decode_token, used_names)
                            u_ids = [f"L{l} QK {h}.{c}" for c in top_slots] + [f"L{l} OV {h}.{c}" for c in top_ovs]
                            circuits.append(LMCircuitEntry(
                                name=cname, kind="kv-get", expr=ex, units=u_ids, layers=[l],
                                relp_score=sc_h, bank_dof=b_dof_kv, expr_dof=e_dof_kv,
                                ablate_kl=round(nw_kl, 5),
                                metrics={"kv_z": round(z_kv, 2), "n_slots": len(top_slots), "n_ov": len(top_ovs), "readout_polarity": polarity, "beta_q95": round(b_q95, 2)},
                                is_hole=False, gloss=f"associative memory ({len(top_slots)} QK slots -> {len(top_ovs)} OV, {polarity})",
                                layer=l, sublayer="bgdn", head=h,
                                notes=f"QK-slot kv-store/kv-get ({polarity}, z={z_kv:.2f}, {len(top_slots)} slots -> {len(top_ovs)} OVs)",
                            ))
                            stream_exprs.append((cname, ex, "kv-get", f"associative memory ({polarity})"))
                            lifted_unit_dof[f"L{l} HEAD {h}"] = b_dof_kv
                            for c in top_ovs:
                                claimed_ov.add((l, h, c))
                            if C >= V and polarity == "copy":
                                combine_rules.append((["copy", cname, w_kv_eff], "associative copy"))
                            elif C >= V and polarity == "suppress":
                                combine_rules.append((["suppress", ["<>", cname, "'none"], cname, w_kv_eff], "associative suppress"))

    # =============================================================================================
    # FAMILY 4: bTGA Attention-Neuron Circuits
    #   - 4a. Sub-head Induction & Duplicate-Copy OV Banks (split by per-channel W_U polarity!)
    #   - 4b. Cammarata Feature-to-Feature Attention-Neuron Pairs `(Q_i --B_ij--> K_j)` with `patch_B`!
    # =============================================================================================
    btga_head_rank: list[tuple[float, int, int]] = []
    for l, ly in enumerate(lst.layers):
        if ly.mixer != "btga":
            continue
        for h in range(ly.heads):
            sc = float(scores["ov"][l, h, : ly.head_dim].sum())
            if sc > 0:
                btga_head_rank.append((sc, l, h))
    btga_head_rank.sort(key=lambda z: -z[0])

    prev_tok_tr = _lag_arr(x_tr, 1)
    prev2_tr = _lag_arr(x_tr, 2) if T > 2 else prev_tok_tr
    ind_mask_tr = (x_tr[:, :, None] == prev_tok_tr[:, None, :]) & (prev_tok_tr[:, None, :] >= 0) & tril_past
    has_ind_tr = ind_mask_tr.any(axis=-1)
    dup_mask_tr = (x_tr[:, :, None] == x_tr[:, None, :]) & tril_past
    dup_mask_tr[:, :, 0] = False
    has_dup_tr = dup_mask_tr.any(axis=-1)

    prev_tok_va = _lag_arr(x_va, 1)
    prev2_va = _lag_arr(x_va, 2) if T > 2 else prev_tok_va
    ind_mask_va = (x_va[:, :, None] == prev_tok_va[:, None, :]) & (prev_tok_va[:, None, :] >= 0) & tril_past
    has_ind_va = ind_mask_va.any(axis=-1)
    dup_mask_va = (x_va[:, :, None] == x_va[:, None, :]) & tril_past
    dup_mask_va[:, :, 0] = False
    has_dup_va = dup_mask_va.any(axis=-1)

    # Precompute Goodfire-style exact centered `(Q_i, K_j)` pair credits on train split `[:vs]` for ALL bTGA layers!
    btga_credits: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for l, ly in enumerate(lst.layers):
        if ly.mixer != "btga":
            continue
        rms_c, sgn_c = lens.btga_pair_credits(
            ly, base_run.layers[l]["q"][:vs], base_run.layers[l]["k"][:vs], base_run.layers[l]["A"][:vs], causal=lst.causal,
        )
        btga_credits[l] = (rms_c.cpu().numpy(), sgn_c.cpu().numpy())

    for sc_h, l, h in btga_head_rank[:top_k_btga_heads]:
        ly = lst.layers[l]
        D = ly.head_dim
        A_tr = base_run.layers[l]["A"][:vs, h].detach().float().cpu().numpy().astype(np.float64)
        r_in_tr = base_run.resid[f"L{l} attn"][:vs]
        r_in_va = base_run.resid[f"L{l} attn"][vs:]
        Wv_h = torch.as_tensor(ly.ov[h, :, 1], device=dev, dtype=r_in_va.dtype)
        v_h_tr = F.rms_norm(r_in_tr, (d,), None, EPS) @ Wv_h.T  # [Bs, T, D]
        v_h_va = F.rms_norm(r_in_va, (d,), None, EPS) @ Wv_h.T  # [Bv, T, D]
        ov_tr_h = base_run.layers[l]["ov"][:vs, :, h * D : (h + 1) * D].detach().float().cpu().numpy().astype(np.float64)

        def _patch_ch_route_val(A_sym_np: np.ndarray, A_ctrl_np: np.ndarray, chs: list[int], mask_np: np.ndarray) -> tuple[float, float]:
            o_s = torch.matmul(torch.as_tensor(A_sym_np, device=dev, dtype=r_in_va.dtype), v_h_va)
            o_c = torch.matmul(torch.as_tensor(A_ctrl_np, device=dev, dtype=r_in_va.dtype), v_h_va)
            pr_s = {(l, h, c): o_s[:, :, c] for c in chs}
            pr_c = {(l, h, c): o_c[:, :, c] for c in chs}
            lg_s = interp.interpret(lst, x_val, patch_route=pr_s, logits_only=True, prepared=prep).logits
            lg_c = interp.interpret(lst, x_val, patch_route=pr_c, logits_only=True, prepared=prep).logits
            mt = torch.as_tensor(mask_np, device=dev, dtype=torch.bool)
            if pm_val is not None:
                both = mt & pm_val.bool()
                mt = both if both.any() else mt
            s_kl, _ = _kl_and_agree(base_logits_val, lg_s, mt)
            c_kl, _ = _kl_and_agree(base_logits_val, lg_c, mt)
            return s_kl, c_kl

        def _ctrl_logits_tr(A_ctrl_np: np.ndarray, chs: list[int]) -> torch.Tensor:
            o_c = torch.matmul(torch.as_tensor(A_ctrl_np, device=dev, dtype=r_in_tr.dtype), v_h_tr)
            pr_c = {(l, h, c): o_c[:, :, c] for c in chs}
            return interp.interpret(lst, x_tr_dev, patch_route=pr_c, logits_only=True, prepared=prep).logits

        # --- 4a(i). Sub-head Conditional Induction (fit strictly on train [:vs], verify on val [vs:]!) ---
        ind_mass_tr = float((A_tr * ind_mask_tr).sum(axis=-1)[has_ind_tr].mean()) if (T >= 3 and has_ind_tr.any()) else 0.0
        if T >= 3 and ind_mass_tr >= cfg.min_induction_mass and has_ind_tr.any() and has_ind_va.any() and (lst.arch in ("hybrid", "bgdn") or lst.pos_embed):
            # Score EACH OV channel individually on induction copy logit STRICTLY on train split `[:vs]`!
            a_ind_tr = np.where(ind_mask_tr, A_tr, -1.0)
            s_star_tr = a_ind_tr.argmax(axis=-1)
            b_i, t_i = np.where(has_ind_tr)
            copied_tok_tr = x_tr[b_i, s_star_tr[b_i, t_i]]
            valid_c = (copied_tok_tr >= 0) & (copied_tok_tr < C)
            copy_chs: list[int] = []
            supp_chs: list[int] = []
            per_ch_dot = np.zeros((0, D), dtype=np.float64)
            if valid_c.any():
                b_v, t_v, tok_v = b_i[valid_c], t_i[valid_c], copied_tok_tr[valid_c]
                u_cop = W_U_np[tok_v]  # [N_valid, d]
                Wo_h = ly.ov[h, :, 2].astype(np.float64)  # [D, d]
                # Transport Wo_h through R-lens J_attn[l] so mid-layer bTGA heads align accurately with W_U!
                Wo_eff = (Wo_h @ rs_lenses.R_attn[l].T) if rs_lenses is not None else Wo_h
                per_ch_dot = ov_tr_h[b_v, t_v, :] * (u_cop @ Wo_eff.T)  # [N_valid, D]
                ch_mean = per_ch_dot.mean(axis=0)
                for c in range(D):
                    act_c = np.abs(per_ch_dot[:, c]) > 1e-5
                    if not act_c.any():
                        continue
                    pr_c = float((per_ch_dot[act_c, c] > 0).mean())
                    if ch_mean[c] > 1e-5 and pr_c >= 0.55:
                        copy_chs.append(c)
                    elif ch_mean[c] < -1e-5 and pr_c <= 0.45:
                        supp_chs.append(c)
            # Identify the top centered-credit `(Q_i, K_j, B_ij)` neuron pairs driving this head's routing!
            pair_cred_h = btga_credits[l][0][h]  # [D, D]
            k_bp = min(16, pair_cred_h.size)
            top_b = np.argpartition(-pair_cred_h.reshape(-1), k_bp - 1)[:k_bp]
            top_b = top_b[np.argsort(-pair_cred_h.reshape(-1)[top_b])]
            b_units = [
                f"L{l} B {h}.{wi // D}->{wi % D}"
                for wi in top_b.tolist()
                if pair_cred_h.reshape(-1)[wi] > 0.02 * max(1e-6, float(pair_cred_h.max()))
            ]

            A_sym_va = _last_match_or_bos(ind_mask_va)
            ctrl_m_va = (x_va[:, :, None] == prev2_va[:, None, :]) & (prev2_va[:, None, :] >= 0) & tril_past
            A_ctrl_va = _last_match_or_bos(ctrl_m_va)
            ctrl_m_tr = (x_tr[:, :, None] == prev2_tr[:, None, :]) & (prev2_tr[:, None, :] >= 0) & tril_past
            A_ctrl_tr = _last_match_or_bos(ctrl_m_tr)
            ker_op = "select" if ind_mass_tr >= 0.60 else "select~"
            key_prev = ["key", ["shift", 1, "tok"]] if lst.arch in ("hybrid", "bgdn") else ["key", ["fetch", ["select", ["where", ["=", ["-", "pos", 1], ["key", "pos"]], 1]], "tok", "'none"]]
            ex_ind = ["fetch", [ker_op, ["where", ["=", "tok", key_prev], ["key", "pos"] if lst.pos_embed else 1]], "tok", "'none"]
            e_dof_ind = shrdlu.expr_dof(ex_ind)

            for pol_tag, chs in (("copy", copy_chs), ("suppress", supp_chs)):
                if not chs:
                    continue
                b_dof_ind = sum(_ov_unit_dof(ly, h, c) for c in chs) + len(b_units)
                if e_dof_ind >= b_dof_ind:
                    continue
                s_kl, c_kl = _patch_ch_route_val(A_sym_va, A_ctrl_va, chs, has_ind_va)
                if s_kl < 0.85 * c_kl and s_kl <= 0.50:
                    # Fit end-to-end causal logit lift `(base_tr - ctrl_tr)` STRICTLY on train split `[:vs]`!
                    lg_c_tr = _ctrl_logits_tr(A_ctrl_tr, chs)
                    mt_ind_tr = has_ind_tr & (pm_tr.detach().cpu().numpy().astype(bool) if pm_tr is not None else True)
                    if not mt_ind_tr.any():
                        mt_ind_tr = has_ind_tr
                    bi_m, ti_m = np.where(mt_ind_tr)
                    cop_m = x_tr[bi_m, s_star_tr[bi_m, ti_m]]
                    vm_m = (cop_m >= 0) & (cop_m < C)
                    if vm_m.any():
                        bt_t = torch.as_tensor(bi_m[vm_m], device=dev, dtype=torch.long)
                        tt_t = torch.as_tensor(ti_m[vm_m], device=dev, dtype=torch.long)
                        ct_t = torch.as_tensor(cop_m[vm_m], device=dev, dtype=torch.long)
                        causal_dl = float((base_logits_tr[bt_t, tt_t, ct_t].float() - lg_c_tr[bt_t, tt_t, ct_t].float()).mean().item())
                    else:
                        causal_dl = 0.0
                    raw_w = abs(causal_dl) if (causal_dl > 0 if pol_tag == "copy" else causal_dl < 0) else (
                        abs(float(per_ch_dot[:, chs].sum(axis=1).mean())) / max(rho_out_tr, 1e-6)
                    )
                    w_ind_eff = float(_round_clean(raw_w))
                    if w_ind_eff < 0.05:
                        continue
                    cname = _slug_name(f"ind-{pol_tag}", [], decode_token, used_names)
                    u_ids = b_units[:8] + [f"L{l} OV {h}.{c}" for c in chs]
                    circuits.append(LMCircuitEntry(
                        name=cname, kind="induction", expr=ex_ind, units=u_ids, layers=[l],
                        relp_score=float(scores["ov"][l, h, chs].sum()),
                        bank_dof=b_dof_ind,
                        expr_dof=e_dof_ind,
                        causal_kl=round(s_kl, 5), control_kl=round(c_kl, 5),
                        metrics={"ind_mass": round(ind_mass_tr, 3), "n_ov_channels": len(chs), "readout_polarity": pol_tag, "logit_weight": w_ind_eff},
                        is_hole=False, gloss=f"conditional induction {pol_tag} ({len(chs)}/{D} OV channels, w={w_ind_eff})",
                        layer=l, sublayer="btga", head=h,
                        notes=f"sub-head induction {pol_tag} ({len(chs)}/{D} OV chs, w={w_ind_eff}, c_kl={s_kl:.5f} vs ctrl={c_kl:.5f})",
                    ))
                    stream_exprs.append((cname, ex_ind, "induction", f"conditional induction ({pol_tag})"))
                    for bu in b_units:
                        lifted_unit_dof[bu] = 1
                    for c in chs:
                        claimed_ov.add((l, h, c))
                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = _ov_unit_dof(ly, h, c)
                    if C >= V:
                        if pol_tag == "copy":
                            combine_rules.append((["copy", cname, w_ind_eff], "induction copy"))
                        else:
                            combine_rules.append((["suppress", ["<>", cname, "'none"], cname, w_ind_eff], "induction suppress"))

        # --- 4a(ii). Sub-head Duplicate-Token Copy/Suppress OV Banks (fit strictly on [:vs], verify on [vs:]) ---
        dup_mass_tr = float((A_tr * dup_mask_tr).sum(axis=-1)[has_dup_tr].mean()) if (T >= 3 and has_dup_tr.any()) else 0.0
        if T >= 3 and dup_mass_tr >= 0.30 and has_dup_tr.any() and has_dup_va.any():
            b_i, t_i = np.where(has_dup_tr)
            dup_tok_tr = x_tr[b_i, t_i]
            valid_d = (dup_tok_tr >= 0) & (dup_tok_tr < C)
            copy_chs = []
            supp_chs = []
            per_ch_dot = np.zeros((0, D), dtype=np.float64)
            if valid_d.any():
                b_v, t_v, tok_v = b_i[valid_d], t_i[valid_d], dup_tok_tr[valid_d]
                u_dup = W_U_np[tok_v]
                Wo_h = ly.ov[h, :, 2].astype(np.float64)
                Wo_eff = (Wo_h @ rs_lenses.R_attn[l].T) if rs_lenses is not None else Wo_h
                per_ch_dot = ov_tr_h[b_v, t_v, :] * (u_dup @ Wo_eff.T)
                ch_mean = per_ch_dot.mean(axis=0)
                for c in range(D):
                    if (l, h, c) in claimed_ov:
                        continue
                    act_c = np.abs(per_ch_dot[:, c]) > 1e-5
                    if not act_c.any():
                        continue
                    pr_c = float((per_ch_dot[act_c, c] > 0).mean())
                    if ch_mean[c] > 1e-5 and pr_c >= 0.55:
                        copy_chs.append(c)
                    elif ch_mean[c] < -1e-5 and pr_c <= 0.45:
                        supp_chs.append(c)

            A_sym_va = _last_match_or_bos(dup_mask_va)
            ctrl_m_va = (prev2_va[:, :, None] == x_va[:, None, :]) & (prev2_va[:, :, None] >= 0) & tril_past
            ctrl_m_va[:, :, 0] = False
            A_ctrl_va = _last_match_or_bos(ctrl_m_va)
            ctrl_m_tr = (prev2_tr[:, :, None] == x_tr[:, None, :]) & (prev2_tr[:, :, None] >= 0) & tril_past
            ctrl_m_tr[:, :, 0] = False
            A_ctrl_tr = _last_match_or_bos(ctrl_m_tr)
            ker_op = "select" if dup_mass_tr >= 0.65 else "select~"
            if lst.pos_embed:
                ex_dup = ["fetch", [ker_op, ["where", ["and", ["=", "tok", ["key", "tok"]], ["<", ["key", "pos"], "pos"]], ["key", "pos"]]], "tok", "'none"]
            elif lst.arch in ("hybrid", "bgdn"):
                ex_dup = ["fetch", [ker_op, ["where", ["=", "tok", ["key", ["shift", 1, "tok"]]], 1]], ["shift", 1, "tok"], "'none"]
            else:
                ex_dup = ["fetch", [ker_op, ["where", ["=", "tok", ["key", "tok"]], 1]], "tok", "'none"]
            e_dof_dup = shrdlu.expr_dof(ex_dup)

            for pol_tag, chs in (("copy", copy_chs), ("suppress", supp_chs)):
                if not chs:
                    continue
                b_dof_dup = sum(_ov_unit_dof(ly, h, c) for c in chs)
                if e_dof_dup >= b_dof_dup:
                    continue
                s_kl, c_kl = _patch_ch_route_val(A_sym_va, A_ctrl_va, chs, has_dup_va)
                if s_kl < 0.85 * c_kl and s_kl <= 0.50:
                    lg_c_tr = _ctrl_logits_tr(A_ctrl_tr, chs)
                    mt_dup_tr = has_dup_tr & (pm_tr.detach().cpu().numpy().astype(bool) if pm_tr is not None else True)
                    if not mt_dup_tr.any():
                        mt_dup_tr = has_dup_tr
                    bi_m, ti_m = np.where(mt_dup_tr)
                    dt_m = x_tr[bi_m, ti_m]
                    vm_m = (dt_m >= 0) & (dt_m < C)
                    if vm_m.any():
                        bt_t = torch.as_tensor(bi_m[vm_m], device=dev, dtype=torch.long)
                        tt_t = torch.as_tensor(ti_m[vm_m], device=dev, dtype=torch.long)
                        dt_t = torch.as_tensor(dt_m[vm_m], device=dev, dtype=torch.long)
                        causal_dl = float((base_logits_tr[bt_t, tt_t, dt_t].float() - lg_c_tr[bt_t, tt_t, dt_t].float()).mean().item())
                    else:
                        causal_dl = 0.0
                    raw_w = abs(causal_dl) if (causal_dl > 0 if pol_tag == "copy" else causal_dl < 0) else (
                        abs(float(per_ch_dot[:, chs].sum(axis=1).mean())) / max(rho_out_tr, 1e-6)
                    )
                    w_dup_eff = float(_round_clean(raw_w))
                    if w_dup_eff < 0.05:
                        continue
                    cname = _slug_name(f"dup-{pol_tag}", [], decode_token, used_names)
                    u_ids = [f"L{l} OV {h}.{c}" for c in chs]
                    circuits.append(LMCircuitEntry(
                        name=cname, kind="dup-copy", expr=ex_dup, units=u_ids, layers=[l],
                        relp_score=float(scores["ov"][l, h, chs].sum()),
                        bank_dof=b_dof_dup,
                        expr_dof=e_dof_dup,
                        causal_kl=round(s_kl, 5), control_kl=round(c_kl, 5),
                        metrics={"dup_mass": round(dup_mass_tr, 3), "n_ov_channels": len(chs), "readout_polarity": pol_tag, "logit_weight": w_dup_eff},
                        is_hole=False, gloss=f"duplicate-token {pol_tag} ({len(chs)}/{D} OV channels, w={w_dup_eff})",
                        layer=l, sublayer="btga", head=h,
                        notes=f"sub-head duplicate-token {pol_tag} ({len(chs)}/{D} OV chs, w={w_dup_eff}, c_kl={s_kl:.5f} vs ctrl={c_kl:.5f})",
                    ))
                    stream_exprs.append((cname, ex_dup, "dup-copy", f"duplicate-token ({pol_tag})"))
                    for c in chs:
                        claimed_ov.add((l, h, c))
                        lifted_unit_dof[f"L{l} OV {h}.{c}"] = _ov_unit_dof(ly, h, c)
                    if C >= V:
                        if pol_tag == "copy":
                            combine_rules.append((["copy", cname, w_dup_eff], "duplicate copy"))
                        else:
                            combine_rules.append((["suppress", ["<>", cname, "'none"], cname, w_dup_eff], "duplicate suppress"))

    # --- 4b. Feature-to-Feature Attention-Neuron Pairs `(Q_i --B_{h,ij}--> K_j)` via Exact Centered Pair Credit ---
    # Rank individual (l, h, qi, kj) wires across ALL bTGA layers by `lens.btga_pair_credits` (avoiding dense-neuron cancellation)!
    attn_pair_cands: list[tuple[float, int, int, int, int, float, float]] = []
    for l, (rms_c, sgn_c) in btga_credits.items():
        ly = lst.layers[l]
        for h in range(ly.heads):
            pmag = rms_c[h]  # [D, D]
            c_max = float(pmag.max()) if pmag.size else 0.0
            if c_max <= 1e-4:
                continue
            k_pick = min(10, pmag.size)
            top_fi = np.argpartition(-pmag.reshape(-1), k_pick - 1)[:k_pick]
            for fi in top_fi.tolist():
                qi, kj = divmod(fi, ly.head_dim)
                cred = float(pmag[qi, kj])
                if cred >= max(0.05, 0.15 * c_max):
                    attn_pair_cands.append((cred, l, h, qi, kj, float(ly.B[h, qi, kj]), float(sgn_c[h, qi, kj])))
    attn_pair_cands.sort(key=lambda z: -z[0])

    # Group co-aligned `(Q_i, K_j)` attention-neuron pairs (e.g. twin wires carrying the same Q/K feature match)
    # into a single circuit before causal `patch_B` verification!
    raw_pairs: list[dict[str, Any]] = []
    for cred, l, h, qi, kj, bval, sgn_cred in attn_pair_cands[: cfg.top_k_attn_pairs]:
        ly = lst.layers[l]
        qa_tr = base_run.layers[l]["q"][:vs, :, h, qi].detach().float().cpu().numpy().astype(np.float64)
        qa_va = base_run.layers[l]["q"][vs:, :, h, qi].detach().float().cpu().numpy().astype(np.float64)
        ka_tr = base_run.layers[l]["k"][:vs, :, h, kj].detach().float().cpu().numpy().astype(np.float64)
        ka_va = base_run.layers[l]["k"][vs:, :, h, kj].detach().float().cpu().numpy().astype(np.float64)
        q_toks = _top_firing_tokens(qa_tr, x_tr, max_tokens=5)
        k_toks = _top_firing_tokens(ka_tr, x_tr, max_tokens=5)
        if not q_toks or not k_toks:
            continue
        qm_va = np.isin(x_va, q_toks)
        km_va = np.isin(x_va, k_toks)
        if not (qm_va.any() and (~qm_va).any() and km_va.any() and (~km_va).any()):
            continue
        # Out-of-sample selectivity check on BOTH Q_i and K_j!
        if float(qa_va[qm_va].mean()) <= 2.2 * (float(np.mean(np.abs(qa_va[~qm_va]))) + 1e-4):
            continue
        if float(ka_va[km_va].mean()) <= 2.2 * (float(np.mean(np.abs(ka_va[~km_va]))) + 1e-4):
            continue
        att_op = "attend~" if (sgn_cred >= 0 if abs(sgn_cred) > 1e-6 else bval > 0) else "-attend~"
        raw_pairs.append({
            "cred": cred, "l": l, "h": h, "qi": qi, "kj": kj, "bval": bval, "sgn_cred": sgn_cred,
            "q_toks": q_toks, "k_toks": k_toks, "att_op": att_op, "dof": _qk_pair_dof(ly, h, qi, kj),
        })

    used_rp: set[int] = set()
    for i, p0 in enumerate(raw_pairs):
        if i in used_rp:
            continue
        pgrp = [p0]
        used_rp.add(i)
        for j in range(i + 1, len(raw_pairs)):
            if j in used_rp:
                continue
            pj = raw_pairs[j]
            if pj["att_op"] != p0["att_op"]:
                continue
            q_ov = len(set(p0["q_toks"]) & set(pj["q_toks"])) / max(1, min(len(p0["q_toks"]), len(pj["q_toks"])))
            k_ov = len(set(p0["k_toks"]) & set(pj["k_toks"])) / max(1, min(len(p0["k_toks"]), len(pj["k_toks"])))
            if q_ov >= 0.60 and k_ov >= 0.60:
                pgrp.append(pj)
                used_rp.add(j)

        q_merged = list(dict.fromkeys(t for p in pgrp for t in p["q_toks"]))[:5]
        k_merged = list(dict.fromkeys(t for p in pgrp for t in p["k_toks"]))[:5]
        qm_va = np.isin(x_va, q_merged)
        km_va = np.isin(x_va, k_merged)
        has_k = (np.cumsum(km_va.astype(np.int32), axis=1) > 0) if lst.causal else np.broadcast_to(km_va.any(axis=1, keepdims=True), km_va.shape)
        pair_active = qm_va & has_k
        if not (pair_active.any() and (~pair_active).any()):
            continue
        pb_dict = {(p["l"], p["h"], p["qi"], p["kj"]): 0.0 for p in pgrp}
        lg_z = interp.interpret(lst, x_val, patch_B=pb_dict, logits_only=True, prepared=prep).logits
        kl_on, _ = _kl_and_agree(base_logits_val, lg_z, torch.as_tensor(pair_active, device=dev))
        kl_off, _ = _kl_and_agree(base_logits_val, lg_z, torch.as_tensor(~pair_active, device=dev))
        if kl_on <= max(1e-6, 1.3 * kl_off):
            continue
        ex = [p0["att_op"], _in_set_expr("tok", q_merged), _in_set_expr("tok", k_merged), "tok"]
        b_dof = sum(p["dof"] for p in pgrp)
        e_dof = shrdlu.expr_dof(ex)
        if e_dof >= b_dof:
            continue
        cname = _slug_name("attn", [q_merged[0], k_merged[0]], decode_token, used_names)
        gl = f"Q({_gloss_tokens(q_merged[:3], decode_token)}) -> K({_gloss_tokens(k_merged[:3], decode_token)})"
        u_ids: list[str] = []
        for p in pgrp:
            for uid in (f"L{p['l']} Q {p['h']}.{p['qi']}", f"L{p['l']} K {p['h']}.{p['kj']}", f"L{p['l']} B {p['h']}.{p['qi']}->{p['kj']}"):
                if uid not in u_ids:
                    u_ids.append(uid)
            lifted_unit_dof[f"L{p['l']} QKPAIR {p['h']}.{p['qi']}->{p['kj']}"] = p["dof"]
            ly_p = lst.layers[p["l"]]
            edge_dsts.append((p["l"], "q", p["h"] * ly_p.head_dim + p["qi"]))
            edge_dsts.append((p["l"], "k", p["h"] * ly_p.head_dim + p["kj"]))
        lyrs_p = sorted({p["l"] for p in pgrp})
        circuits.append(LMCircuitEntry(
            name=cname, kind="attn-neuron", expr=ex,
            units=u_ids, layers=lyrs_p,
            relp_score=sum(float(scores["q"][p["l"], p["h"], p["qi"]] + scores["k"][p["l"], p["h"], p["kj"]]) for p in pgrp),
            bank_dof=b_dof, expr_dof=e_dof,
            ablate_kl=round(kl_on, 6), control_kl=round(kl_off, 6),
            metrics={
                "n_pairs": len(pgrp), "pair_credit": round(sum(p["cred"] for p in pgrp), 4),
                "signed_credit": round(sum(p["sgn_cred"] for p in pgrp), 4),
                "q_toks": q_merged, "k_toks": k_merged,
            },
            is_hole=False, gloss=gl, layer=lyrs_p[0], sublayer="btga", head=p0["h"] if len({(p["l"], p["h"]) for p in pgrp}) == 1 else None,
            notes=f"attention-neuron circuit ({len(pgrp)} Q/K pairs, credit={sum(p['cred'] for p in pgrp):.3f}, kl_on={kl_on:.5f} vs off={kl_off:.5f}): {gl}",
        ))
        stream_exprs.append((cname, ex, "attn-neuron", gl))

    # =============================================================================================
    # FAMILY 5: Dual S/R-Lens MLP-Pole Circuits Across ALL Layers
    #   - Early/mid `S->S` input-space MLP features (feed downstream layers via `UnitEdge`!)
    #   - Topological `S->R` / `S->S+R` rules with hierarchical `UnitEdge` (OV->MLP & MLP->MLP!)
    #   - Late `R->R` output-space draft refinement rules `(combine draft (suppress/boost ...))`!
    # =============================================================================================
    null_temp_units: list[tuple[int, int, float]] = []
    mlp_s_feat_cands: list[dict[str, Any]] = []
    mlp_mono_cands: list[dict[str, Any]] = []
    mlp_r_refine_cands: list[dict[str, Any]] = []
    # Keep track of unlifted high-RelP MLP poles for Family 6 superposition resolution!
    superposed_mlp_pool: list[tuple[float, int, int, int]] = []  # (relp, l, m, sgn)

    for sc, l, m in mlp_rank:
        ly = lst.layers[l]
        wd = ly.mlp[m, 2].astype(np.float64)
        wd_norm = float(np.linalg.norm(wd))
        if wd_norm <= 1e-6:
            continue
        # Check final-layer W_U-null-space / low-logit-variance norm-modulation (entropy/temperature) neurons!
        if l == L - 1 and wu_rms_col > 1e-10:
            proj_norm = math.sqrt(max(0.0, float(wd @ (G_U @ wd))))
            null_th = 0.42 if C > d else 0.14
            if proj_norm / (wu_rms_col * wd_norm) < null_th:
                null_temp_units.append((l, m, sc))
                continue

        act_all = base_run.layers[l]["mlp"][:, :, m].detach().float().cpu().numpy().astype(np.float64)
        act_tr, act_va = act_all[:vs], act_all[vs:]
        # Bipolar SwiGLU pole-splitting: test BOTH + and - poles when secondary pole is substantial!
        p_max, n_max = float(act_tr.max()), float(abs(act_tr.min()))
        pole_signs = [1] if p_max >= n_max else [-1]
        if min(p_max, n_max) >= max(1.5, 0.35 * max(p_max, n_max)):
            pole_signs.append(-pole_signs[0])

        any_mono = False
        for sgn in pole_signs:
            a_tr_p, a_va_p = act_tr * sgn, act_va * sgn
            u_s = _s_write_proj(l, "mlp", wd * sgn)
            pol_s, tgt_s, ef_s, _ = _select_sharp_targets(u_s, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
            u_r = _r_write_proj(l, "mlp", wd * sgn)
            pol_r, tgt_r, ef_r, mean_r = _select_sharp_targets(u_r, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
            trig0 = _top_firing_tokens(a_tr_p, x_tr, max_tokens=cfg.max_set_tokens)

            sel_tok_tr = 0.0
            if trig0:
                tm_tr = np.isin(x_tr, trig0)
                if tm_tr.any() and (~tm_tr).any():
                    sel_tok_tr = float(a_tr_p[tm_tr].mean()) / (float(np.mean(np.abs(a_tr_p[~tm_tr]))) + 1e-4)

            # --- 5a. Late `R->R` output-space draft refinement check (`l >= L // 2`) ---
            # Tests whether a late MLP pole reads the residual's draft output class `(argmax-vec draft)`
            # rather than the raw input token `tok` (strictly decided on `[:vs]`, verified on `[vs:]`!)
            is_r_refine = False
            if l >= max(1, L // 2) and pol_r != "none" and f"L{l} mlp" in base_run.resid:
                draft_all = _layer_draft_top1(l, "mlp")
                draft_tr, draft_va = draft_all[:vs], draft_all[vs:]
                r_trig = _top_firing_tokens(a_tr_p, draft_tr, max_tokens=cfg.max_set_tokens)
                if r_trig:
                    dm_tr = np.isin(draft_tr, r_trig)
                    if dm_tr.any() and (~dm_tr).any():
                        sel_draft_tr = float(a_tr_p[dm_tr].mean()) / (float(np.mean(np.abs(a_tr_p[~dm_tr]))) + 1e-4)
                        w_rd = _mlp_read_dir(l, m, sgn)
                        rr_vec = _r_read_proj(l, "mlp", w_rd)
                        sr_vec = _s_read_proj(l, "mlp", w_rd)
                        kk_r = min(max(4, len(r_trig) + 2), len(rr_vec))
                        rr_top = [int(i) for i in np.argpartition(-rr_vec, kk_r - 1)[:kk_r].tolist()]
                        r_read_hit = bool(set(r_trig) & set(rr_top))
                        rr_z = float((rr_vec.max() - rr_vec.mean()) / (rr_vec.std() + 1e-8))
                        sr_z = float((sr_vec.max() - sr_vec.mean()) / (sr_vec.std() + 1e-8))
                        # Classify as R->R if draft is strictly more selective than raw tok on `[:vs]`,
                        # OR if draft explains the pole with strictly fewer classes AND the pole's weight
                        # covector reads R-space (`r_read`) more sharply than S-space (`s_read`)!
                        prefers_draft = (
                            sel_draft_tr > max(2.5, 1.25 * sel_tok_tr)
                            or (
                                sel_draft_tr >= max(2.5, 0.90 * sel_tok_tr)
                                and len(r_trig) < len(trig0)
                                and r_read_hit
                                and rr_z > 1.2 * sr_z
                            )
                        )
                        if prefers_draft:
                            dm_va = np.isin(draft_va, r_trig)
                            if dm_va.any() and (~dm_va).any():
                                m_in_dva = float(a_va_p[dm_va].mean())
                                m_out_dva = float(np.mean(np.abs(a_va_p[~dm_va])))
                                if m_in_dva > 2.5 * (m_out_dva + 1e-4):
                                    mlp_r_refine_cands.append({
                                        "l": l, "m": m, "sgn": sgn, "sc": sc,
                                        "r_trig": r_trig, "pol_r": pol_r, "tgt_r": tgt_r, "ef_r": ef_r, "mean_r": mean_r,
                                        "pol_s": pol_s, "tgt_s": tgt_s, "ef_s": ef_s,
                                        "r_read_hit": r_read_hit,
                                        "sel_draft_tr": sel_draft_tr, "sel_tok_tr": sel_tok_tr,
                                        "act_tr": a_tr_p, "act_va": a_va_p, "wd": wd * sgn, "dof": _mlp_unit_dof(ly, m),
                                    })
                                    any_mono = True
                                    is_r_refine = True

            # --- 5b. Input-space / Feature MLP poles (`S->R`, `S->S+R`, and early `S->S`) ---
            if not is_r_refine and trig0:
                va_in = np.isin(x_va, trig0)
                if va_in.any() and (~va_in).any():
                    m_in_va = float(a_va_p[va_in].mean())
                    m_out_va = float(np.mean(np.abs(a_va_p[~va_in])))
                    if m_in_va > 2.8 * (m_out_va + 1e-4):
                        if pol_r != "none":
                            mlp_mono_cands.append({
                                "l": l, "m": m, "sgn": sgn, "sc": sc,
                                "trig": trig0, "pol_r": pol_r, "tgt_r": tgt_r, "ef_r": ef_r, "mean_r": mean_r,
                                "pol_s": pol_s, "tgt_s": tgt_s, "ef_s": ef_s,
                                "act_tr": a_tr_p, "act_va": a_va_p, "wd": wd * sgn, "dof": _mlp_unit_dof(ly, m),
                            })
                            any_mono = True
                        elif pol_s != "none" and l < L - 1:
                            mlp_s_feat_cands.append({
                                "l": l, "m": m, "sgn": sgn, "sc": sc,
                                "trig": trig0, "pol_s": pol_s, "tgt_s": tgt_s, "ef_s": ef_s,
                                "act_tr": a_tr_p, "act_va": a_va_p, "wd": wd * sgn, "dof": _mlp_unit_dof(ly, m),
                            })
                            any_mono = True
        if not any_mono:
            superposed_mlp_pool.append((sc, l, m, pole_signs[0]))

    # --- 5c. Lift early/mid `S->S` input-space MLP features first (so later layers can compose on them!) ---
    mlp_s_feat_cands.sort(key=lambda z: (z["l"], -z["sc"]))
    used_sf: set[int] = set()
    for i, s0 in enumerate(mlp_s_feat_cands):
        if i in used_sf:
            continue
        grp = [s0]
        used_sf.add(i)
        v0 = s0["act_tr"].reshape(-1)
        v0_n = np.linalg.norm(v0) + 1e-12
        for j in range(i + 1, len(mlp_s_feat_cands)):
            if j in used_sf:
                continue
            sj = mlp_s_feat_cands[j]
            if abs(sj["l"] - s0["l"]) > 2:
                continue
            vj = sj["act_tr"].reshape(-1)
            corr = float(np.dot(v0, vj) / (v0_n * (np.linalg.norm(vj) + 1e-12)))
            if corr >= 0.55:
                grp.append(sj)
                used_sf.add(j)

        trig_s: list[int] = []
        for g in grp:
            for t in g["trig"]:
                if t not in trig_s:
                    trig_s.append(t)
        trig_s = trig_s[: cfg.max_set_tokens]
        va_in = np.isin(x_va, trig_s)
        if not (va_in.any() and (~va_in).any()):
            continue
        tr_in_s = np.isin(x_tr, trig_s)
        ab_grp = {}
        for g in grp:
            mt = base_run.layers[g["l"]]["mlp"][:vs, :, g["m"]]
            ov_f = mt[torch.as_tensor(~tr_in_s, device=dev)].mean() if (~tr_in_s).any() else mt.mean()
            ab_grp[f"L{g['l']} MLP {g['m']}"] = torch.full((1, T), float(ov_f.item()), device=dev, dtype=mt.dtype)
        lg_ab = interp.interpret(lst, x_val, ablate=ab_grp, logits_only=True, prepared=prep).logits
        kl_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(va_in, device=dev))
        kl_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~va_in, device=dev))
        if kl_on <= max(1e-5, 1.3 * kl_off):
            continue
        ex = _in_set_expr("tok", trig_s)
        b_dof = sum(g["dof"] for g in grp)
        e_dof = shrdlu.expr_dof(ex)
        if e_dof >= b_dof:
            continue
        cname = _slug_name("feat", trig_s, decode_token, used_names)
        gl = f"{_gloss_tokens(trig_s[:4], decode_token)} -> S({_gloss_tokens(s0['tgt_s'][:3], decode_token)})"
        u_ids = [f"L{g['l']} MLP {g['m']}{'+' if g['sgn'] > 0 else '-'}" for g in grp]
        lyrs = sorted({g["l"] for g in grp})
        circuits.append(LMCircuitEntry(
            name=cname, kind="mlp-feature", expr=ex, units=u_ids, layers=lyrs,
            relp_score=sum(g["sc"] for g in grp), bank_dof=b_dof, expr_dof=e_dof,
            ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
            metrics={"basis": "S->S", "n_units": len(grp), "s_out": s0["tgt_s"][:5], "s_energy": round(s0["ef_s"], 3), "trig": trig_s},
            is_hole=False, gloss=gl, layer=lyrs[0], sublayer="mlp", head=None,
            notes=f"[S->S] input-space MLP feature ({len(grp)} poles): {gl}",
        ))
        stream_exprs.append((cname, ex, "mlp-feature", gl))
        grp_a_tr = np.mean([g["act_tr"] for g in grp], axis=0)
        grp_a_va = np.mean([g["act_va"] for g in grp], axis=0)
        stream_info[cname] = {
            "kind": "bool", "act_tr": grp_a_tr, "act_va": grp_a_va,
            "bool_tr": np.isin(x_tr, trig_s), "bool_va": va_in, "gloss": gl,
        }
        for g in grp:
            claimed_mlp.add((g["l"], g["m"]))
            lifted_unit_dof[f"L{g['l']} MLP {g['m']}"] = g["dof"]
            edge_srcs.append((g["l"], "mlp", g["m"], g["sgn"]))
            unit_to_stream[(g["l"], "mlp", g["m"], g["sgn"])] = cname
            edge_dsts.append((g["l"], "mlp", g["m"], g["sgn"]))

    # --- 5d. Group & lift `S->R` / `S->S+R` MLP rules in TOPOLOGICAL layer order (enabling MLP->MLP composition!) ---
    mlp_mono_cands.sort(key=lambda z: (z["l"], -z["sc"]))
    used_mc: set[int] = set()
    for i, m0 in enumerate(mlp_mono_cands):
        if i in used_mc:
            continue
        grp = [m0]
        used_mc.add(i)
        v0 = m0["act_tr"].reshape(-1)
        v0_n = np.linalg.norm(v0) + 1e-12
        for j in range(i + 1, len(mlp_mono_cands)):
            if j in used_mc:
                continue
            mj = mlp_mono_cands[j]
            vj = mj["act_tr"].reshape(-1)
            corr = float(np.dot(v0, vj) / (v0_n * (np.linalg.norm(vj) + 1e-12)))
            tgt_ov = len(set(m0["tgt_r"]) & set(mj["tgt_r"])) / max(1, min(len(m0["tgt_r"]), len(mj["tgt_r"])))
            if corr >= 0.55 or (abs(m0["l"] - mj["l"]) <= 2 and tgt_ov >= 0.50 and len(set(m0["trig"]) & set(mj["trig"])) >= 1):
                grp.append(mj)
                used_mc.add(j)

        trig_m: list[int] = []
        for g in grp:
            for t in g["trig"]:
                if t not in trig_m:
                    trig_m.append(t)
        trig_m = trig_m[: cfg.max_set_tokens]
        va_in = np.isin(x_va, trig_m)
        if not (va_in.any() and (~va_in).any()):
            continue
        tr_in_m = np.isin(x_tr, trig_m)
        ab_grp = {}
        for g in grp:
            mt = base_run.layers[g["l"]]["mlp"][:vs, :, g["m"]]
            ov_f = mt[torch.as_tensor(~tr_in_m, device=dev)].mean() if (~tr_in_m).any() else mt.mean()
            ab_grp[f"L{g['l']} MLP {g['m']}"] = torch.full((1, T), float(ov_f.item()), device=dev, dtype=mt.dtype)
        lg_ab = interp.interpret(lst, x_val, ablate=ab_grp, logits_only=True, prepared=prep).logits
        kl_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(va_in, device=dev))
        kl_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~va_in, device=dev))
        if kl_on <= max(1e-5, 1.3 * kl_off):
            continue

        u_s_sum = np.zeros(V, dtype=np.float64)
        u_sum = np.zeros(C, dtype=np.float64)
        for g in grp:
            a_sc = float(g["act_tr"][np.isin(x_tr, trig_m)].mean())
            u_s_sum += a_sc * _s_write_proj(g["l"], "mlp", g["wd"])
            u_sum += a_sc * _r_write_proj(g["l"], "mlp", g["wd"])
        pol_sg, tgt_sg, ef_sg, _ = _select_sharp_targets(u_s_sum, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
        pol_g, tgt_g, ef_g, mean_g = _select_sharp_targets(u_sum, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
        if pol_g == "none" or not tgt_g:
            continue
        w_eff = _round_clean(abs(mean_g / max(rho_out_tr, 1e-6)))
        if float(w_eff) <= 0.05:
            continue
        m_basis = _classify_basis(False, pol_sg, pol_g)

        # Hierarchical `UnitEdge`-guided circuit composition (OV->MLP AND early-MLP->late-MLP!):
        composed_src: str | None = None
        composed_edge_sc: float = 0.0
        cond_ex: Any = _in_set_expr("tok", trig_m)
        if rs_lenses is not None and edge_srcs and stream_info:
            grp_dsts = [(g["l"], "mlp", g["m"], g["sgn"]) for g in grp]
            in_edges = lens.trace_unit_edges(lst, rs_lenses, list(dict.fromkeys(edge_srcs)), grp_dsts, min_abs_cos=0.22, top_k_per_dst=3)
            best_src_sc: dict[str, float] = {}
            for e in in_edges:
                s_nm = unit_to_stream.get((e.src_layer, e.src_kind, e.src_unit, e.src_sign))
                if s_nm is not None and s_nm in stream_info:
                    best_src_sc[s_nm] = max(best_src_sc.get(s_nm, 0.0), abs(e.score))
            if best_src_sc:
                grp_a_tr = np.mean([g["act_tr"] for g in grp], axis=0).reshape(-1)
                gn_tr = float(np.linalg.norm(grp_a_tr)) + 1e-12
                for s_nm, esc in sorted(best_src_sc.items(), key=lambda kv: -kv[1]):
                    si = stream_info[s_nm]
                    sa_tr = si["act_tr"].reshape(-1)
                    corr_s = float(np.dot(grp_a_tr, sa_tr) / (gn_tr * (float(np.linalg.norm(sa_tr)) + 1e-12)))
                    if corr_s >= 0.45:
                        sv_va = si["bool_va"]
                        if sv_va.any() and (~sv_va).any():
                            kl_s_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(sv_va, device=dev))
                            kl_s_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~sv_va, device=dev))
                            if kl_s_on > max(1e-5, 1.3 * kl_s_off):
                                _materialize_stream(s_nm)
                                composed_src = s_nm
                                composed_edge_sc = esc
                                cond_ex = s_nm if si["kind"] == "bool" else [">", s_nm, 0.5]
                                break

        rule = [pol_g, cond_ex, tgt_g if len(tgt_g) > 1 else tgt_g[0], w_eff]
        b_dof = sum(g["dof"] for g in grp)
        e_dof = shrdlu.expr_dof(rule)
        if e_dof >= b_dof:
            continue
        cname = _slug_name("rule", [trig_m[0], tgt_g[0]], decode_token, used_names)
        if composed_src is not None:
            gl = f"{composed_src} => {pol_g} {_gloss_tokens(tgt_g[:4], decode_token)} (via UnitEdge {composed_edge_sc:.2f})"
        else:
            gl = f"{_gloss_tokens(trig_m[:4], decode_token)} => {pol_g} {_gloss_tokens(tgt_g[:4], decode_token)}"
        u_ids = [f"L{g['l']} MLP {g['m']}{'+' if g['sgn'] > 0 else '-'}" for g in grp]
        lyrs = sorted({g["l"] for g in grp})
        meta_m: dict[str, Any] = {
            "basis": m_basis, "n_units": len(grp),
            "s_out": tgt_sg[:4], "s_energy": round(ef_sg, 3),
            "r_energy": round(ef_g, 3), "trig": trig_m, "targets": tgt_g,
        }
        if composed_src is not None:
            meta_m["composed_from"] = composed_src
            meta_m["edge_score"] = round(composed_edge_sc, 3)
        circuits.append(LMCircuitEntry(
            name=cname, kind="mlp-rule", expr=rule, units=u_ids, layers=lyrs,
            relp_score=sum(g["sc"] for g in grp), bank_dof=b_dof, expr_dof=e_dof,
            ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
            metrics=meta_m,
            is_hole=False, gloss=gl, layer=lyrs[0], sublayer="mlp", head=None,
            notes=f"[{m_basis}] {'composed ' if composed_src else 'monosemantic '}MLP {pol_g} circuit ({len(grp)} poles): {gl}",
        ))
        combine_rules.append((rule, gl))
        # Register earlier-layer MLP rules lazily so later-layer MLPs can compose on them via `UnitEdge`!
        lazy_nm: str | None = None
        if max(lyrs) < L - 1 and composed_src is None:
            lazy_nm = _slug_name("feat", trig_m, decode_token, used_names)
            lazy_streams[lazy_nm] = (_in_set_expr("tok", trig_m), "mlp-feature", _gloss_tokens(trig_m[:4], decode_token))
            stream_info[lazy_nm] = {
                "kind": "bool",
                "act_tr": np.mean([g["act_tr"] for g in grp], axis=0),
                "act_va": np.mean([g["act_va"] for g in grp], axis=0),
                "bool_tr": np.isin(x_tr, trig_m), "bool_va": va_in,
                "gloss": _gloss_tokens(trig_m[:4], decode_token),
            }
        for g in grp:
            claimed_mlp.add((g["l"], g["m"]))
            lifted_unit_dof[f"L{g['l']} MLP {g['m']}"] = g["dof"]
            edge_srcs.append((g["l"], "mlp", g["m"], g["sgn"]))
            if lazy_nm is not None:
                unit_to_stream[(g["l"], "mlp", g["m"], g["sgn"])] = lazy_nm
            edge_dsts.append((g["l"], "mlp", g["m"], g["sgn"]))

    # --- 5e. Group & causally verify late `R->R` output-space draft refinement circuits! ---
    mlp_r_refine_cands.sort(key=lambda z: (z["l"], -z["sc"]))
    used_rr: set[int] = set()
    for i, r0 in enumerate(mlp_r_refine_cands):
        if i in used_rr:
            continue
        grp = [r0]
        used_rr.add(i)
        v0 = r0["act_tr"].reshape(-1)
        v0_n = np.linalg.norm(v0) + 1e-12
        for j in range(i + 1, len(mlp_r_refine_cands)):
            if j in used_rr:
                continue
            rj = mlp_r_refine_cands[j]
            vj = rj["act_tr"].reshape(-1)
            corr = float(np.dot(v0, vj) / (v0_n * (np.linalg.norm(vj) + 1e-12)))
            tgt_ov = len(set(r0["tgt_r"]) & set(rj["tgt_r"])) / max(1, min(len(r0["tgt_r"]), len(rj["tgt_r"])))
            if corr >= 0.55 or (tgt_ov >= 0.50 and len(set(r0["r_trig"]) & set(rj["r_trig"])) >= 1):
                grp.append(rj)
                used_rr.add(j)

        r_trig_m: list[int] = []
        for g in grp:
            for t in g["r_trig"]:
                if t not in r_trig_m:
                    r_trig_m.append(t)
        r_trig_m = r_trig_m[: cfg.max_set_tokens]
        # Verify on held-out draft prediction entering the group's earliest layer!
        l_ref = min(g["l"] for g in grp)
        draft_ref = _layer_draft_top1(l_ref, "mlp")
        draft_ref_tr, draft_ref_va = draft_ref[:vs], draft_ref[vs:]
        va_in = np.isin(draft_ref_va, r_trig_m)
        if not (va_in.any() and (~va_in).any()):
            continue
        tr_in = np.isin(draft_ref_tr, r_trig_m)
        if not tr_in.any():
            continue
        ab_grp = {}
        for g in grp:
            mt = base_run.layers[g["l"]]["mlp"][:vs, :, g["m"]]
            ov_f = mt[torch.as_tensor(~tr_in, device=dev)].mean() if (~tr_in).any() else mt.mean()
            ab_grp[f"L{g['l']} MLP {g['m']}"] = torch.full((1, T), float(ov_f.item()), device=dev, dtype=mt.dtype)
        lg_ab = interp.interpret(lst, x_val, ablate=ab_grp, logits_only=True, prepared=prep).logits
        kl_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(va_in, device=dev))
        kl_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~va_in, device=dev))
        if kl_on <= max(1e-5, 1.3 * kl_off):
            continue
        u_s_sum = np.zeros(V, dtype=np.float64)
        u_sum = np.zeros(C, dtype=np.float64)
        for g in grp:
            a_sc = float(g["act_tr"][tr_in].mean())
            u_s_sum += a_sc * _s_write_proj(g["l"], "mlp", g["wd"])
            u_sum += a_sc * _r_write_proj(g["l"], "mlp", g["wd"])
        pol_sg, tgt_sg, ef_sg, _ = _select_sharp_targets(u_s_sum, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
        pol_g, tgt_g, ef_g, mean_g = _select_sharp_targets(u_sum, d_model=d, max_targets=6, min_energy_frac=cfg.min_wu_energy_frac)
        if pol_g == "none" or not tgt_g:
            continue
        w_eff = _round_clean(abs(mean_g / max(rho_out_tr, 1e-6)))
        if float(w_eff) <= 0.05:
            continue
        r_basis = _classify_basis(True, pol_sg, pol_g)
        cond_r = _in_set_expr(["argmax-vec", "draft"], r_trig_m)
        rule = [pol_g, cond_r, tgt_g if len(tgt_g) > 1 else tgt_g[0], w_eff]
        b_dof = sum(g["dof"] for g in grp)
        e_dof = shrdlu.expr_dof(rule)
        if e_dof >= b_dof:
            continue
        cname = _slug_name("refine", [r_trig_m[0], tgt_g[0]], decode_token, used_names)
        gl = f"draft({_gloss_tokens(r_trig_m[:4], decode_token)}) => {pol_g} {_gloss_tokens(tgt_g[:4], decode_token)}"
        u_ids = [f"L{g['l']} MLP {g['m']}{'+' if g['sgn'] > 0 else '-'}" for g in grp]
        lyrs = sorted({g["l"] for g in grp})
        circuits.append(LMCircuitEntry(
            name=cname, kind="r-refine", expr=rule, units=u_ids, layers=lyrs,
            relp_score=sum(g["sc"] for g in grp), bank_dof=b_dof, expr_dof=e_dof,
            ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
            metrics={
                "basis": r_basis, "n_units": len(grp),
                "draft_trig": r_trig_m, "targets": tgt_g, "r_energy": round(ef_g, 3),
                "r_read_hit": any(g["r_read_hit"] for g in grp),
                "sel_draft_tr": round(float(np.mean([g["sel_draft_tr"] for g in grp])), 2),
                "sel_tok_tr": round(float(np.mean([g["sel_tok_tr"] for g in grp])), 2),
            },
            is_hole=False, gloss=gl, layer=lyrs[0], sublayer="mlp", head=None,
            notes=f"[{r_basis}] output-space draft refinement ({len(grp)} poles): {gl}",
        ))
        refine_rules.append((rule, gl))
        for g in grp:
            claimed_mlp.add((g["l"], g["m"]))
            lifted_unit_dof[f"L{g['l']} MLP {g['m']}"] = g["dof"]
            edge_srcs.append((g["l"], "mlp", g["m"], g["sgn"]))
            edge_dsts.append((g["l"], "mlp", g["m"], g["sgn"]))

    # =============================================================================================
    # FAMILY 6: Superposition-Resolved Cooperative Circuits (Constructive-Sum Unmixing!)
    #   Groups co-firing superposed MLP + OV poles across layers whose INDIVIDUAL R-lens/W_U
    #   writes are noisy/polysemantic, but whose router-weighted SUM cancels interference noise
    #   and concentrates sharply onto a clean low-DOF symbolic target set!
    # =============================================================================================
    if cfg.top_k_coop_contexts > 0 and superposed_mlp_pool:
        # Build pool of unlifted active units (MLP + OV) on train split `[:vs]`
        pool_units: list[tuple[str, int, int, int, int, np.ndarray, np.ndarray, np.ndarray, int]] = []
        # tuple: (kind, l, h_or_0, idx, sgn, act_tr, act_va, write_vec, dof)
        for _, l, m, sgn in superposed_mlp_pool[:96]:
            if (l, m) in claimed_mlp:
                continue
            ly = lst.layers[l]
            a_all = base_run.layers[l]["mlp"][:, :, m].detach().float().cpu().numpy().astype(np.float64)
            pool_units.append(("mlp", l, 0, m, sgn, a_all[:vs] * sgn, a_all[vs:] * sgn, (ly.mlp[m, 2] * sgn).astype(np.float64), _mlp_unit_dof(ly, m)))
        for _, l, h, c, mx in sel_ov_units[:64]:
            if (l, h, c) in claimed_ov:
                continue
            ly = lst.layers[l]
            u = h * ly.head_dim + c
            a_all = base_run.layers[l]["ov"][:, :, u].detach().float().cpu().numpy().astype(np.float64)
            sgn = 1 if float(a_all[:vs].max()) >= float(abs(a_all[:vs].min())) else -1
            pool_units.append(("ov", l, h, c, sgn, a_all[:vs] * sgn, a_all[vs:] * sgn, (ly.ov[h, c, 2] * sgn).astype(np.float64), _ov_unit_dof(ly, h, c)))

        if len(pool_units) >= 3:
            # Candidate recurring tokens selected STRICTLY from train split `x_tr` (zero val peeking!)
            if pm_tr is not None:
                pm_tr_np = pm_tr.detach().cpu().numpy().astype(bool)
                cand_x = x_tr[pm_tr_np] if pm_tr_np.any() else x_tr.reshape(-1)
            else:
                cand_x = x_tr.reshape(-1)
            u_toks, u_cnts = np.unique(cand_x, return_counts=True)
            cand_toks = [
                int(t) for t, c in sorted(zip(u_toks.tolist(), u_cnts.tolist()), key=lambda z: -z[1])
                if c >= 2
            ][: max(32, cfg.top_k_coop_contexts * 4)]

            # Precompute train background scales
            unit_z_mean_bg = [float(np.mean(np.abs(p[5]))) + 1e-6 for p in pool_units]
            p_scale_c = float(C / d) if (d > 0 and C > d) else 1.0
            coop_found = 0
            for tid in cand_toks:
                if coop_found >= cfg.top_k_coop_contexts:
                    break
                tr_m = x_tr == tid
                # Select cooperating units that fire selectively (> 2.0x bg) on `tid` strictly in `x_tr`!
                sel_idx: list[tuple[float, int, float]] = []
                for pi, p in enumerate(pool_units):
                    m_on = float(p[5][tr_m].mean())
                    ratio = m_on / unit_z_mean_bg[pi]
                    if ratio >= 2.0 and m_on > 0.1:
                        sel_idx.append((ratio * m_on, pi, m_on))
                if len(sel_idx) < 3:
                    continue
                sel_idx.sort(key=lambda z: -z[0])
                sel_idx = sel_idx[:16]

                # Constructive R-lens write sum across the cooperating bank vs. individual energy on the SAME target set!
                u_sum = np.zeros(C, dtype=np.float64)
                u_indiv_list: list[np.ndarray] = []
                for _, pi, m_on in sel_idx:
                    kind_p, lp, hp, idxp, sgnp, _, _, wv_p, _ = pool_units[pi]
                    u_i = _r_write_proj(lp, "mlp" if kind_p == "mlp" else "attn", wv_p).astype(np.float64)
                    u_indiv_list.append(u_i)
                    u_sum += m_on * u_i
                pol_c, tgt_c, ef_c, mean_c = _select_sharp_targets(u_sum, d_model=d, max_targets=4, min_energy_frac=max(0.18, cfg.min_wu_energy_frac))
                if pol_c == "none" or not tgt_c:
                    continue
                # Compare `u_sum` on `tgt_c` against BOTH:
                #   (a) mean individual unit Parseval energy on the SAME `tgt_c`, and
                #   (b) mean individual unit Parseval energy on its own top-`len(tgt_c)` targets (matched cardinality!).
                k_tgt = len(tgt_c)
                indiv_same_efs: list[float] = []
                indiv_topk_efs: list[float] = []
                for u_i in u_indiv_list:
                    te_i = float(np.sum(u_i ** 2))
                    if te_i < 1e-12:
                        indiv_same_efs.append(0.0)
                        indiv_topk_efs.append(0.0)
                    else:
                        indiv_same_efs.append(min(1.0, float(p_scale_c * np.sum(u_i[tgt_c] ** 2) / te_i)))
                        top_k_i = np.partition(u_i ** 2, max(0, C - k_tgt))[-k_tgt:]
                        indiv_topk_efs.append(min(1.0, float(p_scale_c * np.sum(top_k_i) / te_i)))
                mean_indiv = max(float(np.mean(indiv_same_efs)), float(np.mean(indiv_topk_efs)))
                if ef_c <= 1.25 * mean_indiv:
                    continue

                # Held-out causal bank ablation on `[vs:]` (only now inspect `x_va`!)
                va_m = x_va == tid
                if int(va_m.sum()) < 2 or not (~va_m).any():
                    continue
                ab_bank: dict[str, torch.Tensor] = {}
                u_ids_c: list[str] = []
                lyrs_c: set[int] = set()
                b_dof_c = 0
                for _, pi, _ in sel_idx:
                    kind_p, lp, hp, idxp, sgnp, _, _, _, dof_p = pool_units[pi]
                    lyrs_c.add(lp)
                    b_dof_c += dof_p
                    if kind_p == "mlp":
                        mt = base_run.layers[lp]["mlp"][:vs, :, idxp]
                        ov_f = mt[torch.as_tensor(~tr_m, device=dev)].mean() if (~tr_m).any() else mt.mean()
                        ab_bank[f"L{lp} MLP {idxp}"] = torch.full((1, T), float(ov_f.item()), device=dev, dtype=mt.dtype)
                        u_ids_c.append(f"L{lp} MLP {idxp}{'+' if sgnp > 0 else '-'}")
                    else:
                        u_flat = hp * lst.layers[lp].head_dim + idxp
                        ot = base_run.layers[lp]["ov"][:vs, :, u_flat]
                        ov_f = ot[torch.as_tensor(~tr_m, device=dev)].mean() if (~tr_m).any() else ot.mean()
                        ab_bank[f"L{lp} OV {hp}.{idxp}"] = torch.full((1, T), float(ov_f.item()), device=dev, dtype=ot.dtype)
                        u_ids_c.append(f"L{lp} OV {hp}.{idxp}{'+' if sgnp > 0 else '-'}")
                lg_ab = interp.interpret(lst, x_val, ablate=ab_bank, logits_only=True, prepared=prep).logits
                kl_on, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(va_m, device=dev))
                kl_off, _ = _kl_and_agree(base_logits_val, lg_ab, torch.as_tensor(~va_m, device=dev))
                if kl_on <= max(1e-4, 1.5 * kl_off):
                    continue

                w_eff = _round_clean(abs(mean_c / max(rho_out_tr, 1e-6)))
                if float(w_eff) <= 0.05:
                    continue
                rule = [pol_c, ["=", "tok", tid], tgt_c if len(tgt_c) > 1 else tgt_c[0], w_eff]
                e_dof = shrdlu.expr_dof(rule)
                if e_dof >= b_dof_c:
                    continue
                cname = _slug_name("coop", [tid, tgt_c[0]], decode_token, used_names)
                gl = f"{_tok_label(tid, decode_token)} => {pol_c} {_gloss_tokens(tgt_c[:4], decode_token)} ({len(sel_idx)} superposed units, sharpen {ef_c / max(mean_indiv, 1e-4):.1f}x)"
                circuits.append(LMCircuitEntry(
                    name=cname, kind="coop-rule", expr=rule, units=u_ids_c, layers=sorted(lyrs_c),
                    relp_score=float(kl_on), bank_dof=b_dof_c, expr_dof=e_dof,
                    ablate_kl=round(kl_on, 5), control_kl=round(kl_off, 5),
                    metrics={
                        "basis": "S->R", "n_units": len(sel_idx), "sum_energy_frac": round(ef_c, 3),
                        "mean_indiv_energy_frac": round(mean_indiv, 3),
                        "sharpen_ratio": round(ef_c / max(mean_indiv, 1e-4), 2),
                        "trigger_tok": tid, "targets": tgt_c,
                    },
                    is_hole=False, gloss=gl, layer=min(lyrs_c), sublayer="coop", head=None,
                    notes=f"superposition-resolved cooperative {pol_c} ({gl})",
                ))
                combine_rules.append((rule, gl))
                for _, pi, _ in sel_idx:
                    kind_p, lp, hp, idxp, _, _, _, _, dof_p = pool_units[pi]
                    if kind_p == "mlp":
                        lifted_unit_dof[f"L{lp} MLP {idxp}"] = dof_p
                    else:
                        lifted_unit_dof[f"L{lp} OV {hp}.{idxp}"] = dof_p
                coop_found += 1

    # =============================================================================================
    # FAMILY 7: Final-Layer W_U-Null-Space Temperature / Entropy Control (`scale-temp`)
    #   Properly accounts for banked `readout_router` weight when `routing_block_size > 0`!
    # =============================================================================================
    scale_temp_entry: LMCircuitEntry | None = None
    if null_temp_units:
        l_last = L - 1
        ly_last = lst.layers[l_last]
        m_idxs = [m for _, m, _ in null_temp_units]
        m_act_all = base_run.layers[l_last]["mlp"][:, :, m_idxs].detach().float().cpu().numpy().astype(np.float64)
        rw_last = _bank_readout_w(l_last)
        nt_delta = (m_act_all @ ly_last.mlp[m_idxs, 2].astype(np.float64)) * rw_last
        rho_w_tr = np.sqrt(np.mean(r_out_all[:vs] ** 2, axis=-1) + EPS)
        rho_wo_tr = np.sqrt(np.mean((r_out_all[:vs] - nt_delta[:vs]) ** 2, axis=-1) + EPS)
        t_tr = float(np.median(rho_w_tr / np.maximum(rho_wo_tr, 1e-8)))
        rho_w_va = np.sqrt(np.mean(r_out_all[vs:] ** 2, axis=-1) + EPS)
        rho_wo_va = np.sqrt(np.mean((r_out_all[vs:] - nt_delta[vs:]) ** 2, axis=-1) + EPS)
        t_ratio_va = rho_w_va / np.maximum(rho_wo_va, 1e-8)
        t_va = float(np.median(t_ratio_va))
        t_med = _round_clean(t_tr)
        st_ex = ["scale-temp", "lg", t_med]
        b_dof_st = sum(_mlp_unit_dof(ly_last, m) for m in m_idxs)
        e_dof_st = shrdlu.expr_dof(st_ex)
        if abs(float(t_med) - 1.0) > 0.03 and abs(t_va - t_tr) < 0.15 and float(np.std(t_ratio_va)) < 0.25 and e_dof_st < b_dof_st:
            scale_temp_entry = LMCircuitEntry(
                name="temp-ctrl", kind="scale-temp", expr=st_ex,
                units=[f"L{l_last} MLP {m}" for m in m_idxs], layers=[l_last],
                relp_score=sum(s for _, _, s in null_temp_units),
                bank_dof=b_dof_st,
                expr_dof=e_dof_st,
                metrics={"n_units": len(m_idxs), "T_med": t_med, "T_val": round(t_va, 4), "rw_last": round(rw_last, 4)},
                is_hole=False, gloss=f"W_U-null-space output temperature T={t_med}",
                layer=l_last, sublayer="mlp", head=None,
                notes=f"{len(m_idxs)} W_U-null-space entropy/temperature units (T={t_med}, val={t_va:.3f})",
            )
            circuits.append(scale_temp_entry)
            for m in m_idxs:
                claimed_mlp.add((l_last, m))
                lifted_unit_dof[f"L{l_last} MLP {m}"] = _mlp_unit_dof(ly_last, m)

    # =============================================================================================
    # Trace Unit-to-Unit Circuit Edges (`lens.trace_unit_edges`) for Sidecar Provenance Graph!
    # =============================================================================================
    unit_edges: list[lens.UnitEdge] = []
    if rs_lenses is not None and edge_srcs and edge_dsts:
        unit_edges = lens.trace_unit_edges(
            lst, rs_lenses,
            list(dict.fromkeys(edge_srcs)),
            list(dict.fromkeys(edge_dsts)),
            min_abs_cos=0.20,
            top_k_per_dst=4,
        )

    # =============================================================================================
    # Assemble Clean, Human-Readable, Executable `.shrdlu` Program!
    #   - Zero hardware IDs (no layers/heads/units) in `.shrdlu` syntax!
    #   - Honest residual hole `(? (in ...) (out V))` for remaining unexplained dense LM capacity.
    # =============================================================================================
    body: list[Any] = []
    stream_names: list[str] = []
    gloss_map: dict[str, str] = {}
    for sname, sexpr, _, sgloss in stream_exprs:
        body.append(["define", sname, sexpr])
        stream_names.append(sname)
        if sgloss:
            gloss_map[sname] = sgloss

    # Count remaining unlifted selected units for honest hole reporting
    unclaimed_ov = [z for z in sel_ov_units if (z[1], z[2], z[3]) not in claimed_ov]
    unclaimed_mlp = [z for z in mlp_rank if (z[1], z[2]) not in claimed_mlp]
    has_residual = bool(unclaimed_ov or unclaimed_mlp or not combine_rules)

    all_rules: list[Any] = [r for r, _ in combine_rules]
    if has_residual:
        hole_ins = stream_names if stream_names else ["tok"]
        all_rules.append(["?", ["in", *hole_ins], ["out", lst.out]])

    if refine_rules:
        body.append(["define", "draft", ["combine", *all_rules]])
        final_comb = ["combine", "draft", *[r for r, _ in refine_rules]]
        if scale_temp_entry is not None:
            body.append(["define", "lg", final_comb])
            body.append(["scale-temp", "lg", scale_temp_entry.metrics["T_med"]])
        else:
            body.append(final_comb)
    elif scale_temp_entry is not None:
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
    raw_text = shrdlu.format_program(prog)
    # Attach clean human-readable `; ...` glosses to `(define name ...)` lines when decoded tokens exist
    if gloss_map:
        out_lines: list[str] = []
        for line in raw_text.splitlines():
            m_def = re.match(r"^\s*\(define\s+([^\s()]+)\b", line)
            if m_def and m_def.group(1) in gloss_map:
                line = f"{line}  ; {gloss_map[m_def.group(1)]}"
            out_lines.append(line)
        text = "\n".join(out_lines) + "\n"
    else:
        text = raw_text

    issues = shrdlu.check_program(prog)

    # Optionally execute the pure symbolic program on held-out `x_val` to check standalone symbolic lift!
    sym_eval_stats: dict[str, Any] = {}
    if cfg.eval_symbolic and not issues and (combine_rules or refine_rules):
        try:
            n_ev = min(x_val.shape[0], 4)
            xv_small = x_val[:n_ev].detach().cpu()
            ev = shrdlu.eval_program(prog, xv_small)
            lg_sym = ev.value.data.float()
            # Restrict to `pm_val` when caller passed `pos_mask`!
            scope_m = (
                pm_val[:n_ev].detach().cpu().bool()
                if pm_val is not None
                else torch.ones(lg_sym.shape[:2], dtype=torch.bool)
            )
            # Measure positions where symbolic rules produce a POSITIVE prediction (max logit > 0.5)!
            pos_max = lg_sym.amax(dim=-1)
            active_m = scope_m & (pos_max > 0.5)
            frac_active = float(active_m.float().sum().item() / max(1, int(scope_m.sum().item())))
            sym_eval_stats["symbolic_active_pos_frac"] = round(frac_active, 4)
            if active_m.any():
                bl_small = base_logits_val[:n_ev].detach().float().cpu()
                sym_top1 = lg_sym.argmax(dim=-1)
                mod_top1 = bl_small.argmax(dim=-1)
                mod_top5 = bl_small.topk(min(5, C), dim=-1).indices
                ag1 = float((sym_top1[active_m] == mod_top1[active_m]).float().mean().item())
                ag5 = float((mod_top5[active_m] == sym_top1[active_m].unsqueeze(-1)).any(dim=-1).float().mean().item())
                sym_eval_stats["symbolic_active_top1_agree"] = round(ag1, 4)
                sym_eval_stats["symbolic_active_top5_agree"] = round(ag5, 4)
                # Also measure pure positive-prediction agreement on confident symbolic firings (max logit >= 2.0)!
                conf_m = scope_m & (pos_max >= 2.0)
                if conf_m.any():
                    sym_eval_stats["symbolic_confident_pos_frac"] = round(float(conf_m.float().sum().item() / max(1, int(scope_m.sum().item()))), 4)
                    sym_eval_stats["symbolic_confident_top1_agree"] = round(float((sym_top1[conf_m] == mod_top1[conf_m]).float().mean().item()), 4)
                    sym_eval_stats["symbolic_confident_top5_agree"] = round(float((mod_top5[conf_m] == sym_top1[conf_m].unsqueeze(-1)).any(dim=-1).float().mean().item()), 4)
        except Exception as exc:
            sym_eval_stats["eval_error"] = str(exc)

    lifted_circuits = [c for c in circuits if not c.is_hole]
    total_bank_dof = sum(lifted_unit_dof.values()) if lifted_unit_dof else sum(c.bank_dof for c in lifted_circuits)
    lifted_dof = sum(c.expr_dof for c in lifted_circuits)
    total_lifted_units = len({u for c in lifted_circuits for u in c.units})

    kind_counts: dict[str, int] = {}
    basis_counts: dict[str, int] = {}
    for c in lifted_circuits:
        kind_counts[c.kind] = kind_counts.get(c.kind, 0) + 1
        b_tag = c.metrics.get("basis")
        if b_tag:
            basis_counts[b_tag] = basis_counts.get(b_tag, 0) + 1

    return LMDecompileResult(
        program=prog,
        text=text,
        circuits=circuits,
        edges=unit_edges,
        subcircuit_metrics=subcircuit_metrics,
        stats={
            "circuits_lifted": len(lifted_circuits),
            "circuits_by_kind": kind_counts,
            "circuits_by_basis": basis_counts,
            "units_lifted": total_lifted_units,
            "edges_traced": len(unit_edges),
            "ov_units_claimed": len(claimed_ov),
            "ov_units_selected": len(sel_ov_units),
            "mlp_units_claimed": len(claimed_mlp),
            "mlp_units_selected": len(mlp_rank),
            # Backwards-compatible summary counters for CLI
            "heads_inspected": len(sel_ov_units),
            "heads_lifted": len(lifted_circuits),
            "combine_rules": len(combine_rules),
            "refine_rules": len(refine_rules),
            "has_scale_temp": scale_temp_entry is not None,
            "bank_dof": total_bank_dof,
            "lifted_expr_dof": lifted_dof,
            "dof_ratio": round(lifted_dof / max(1, total_bank_dof), 5) if total_bank_dof else 0.0,
            "symbolic_eval": sym_eval_stats,
            "check_issues": issues,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        },
    )
