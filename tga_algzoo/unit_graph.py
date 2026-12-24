"""Unit-level circuit graphs for bTGA, Hybrid (bGDN + bTGA), and bGDN, traced on simplified listings.

Uses `neuron-lens`-style single-pass RelP + direct residual push and first-order intra-head
routing attribution (no per-edge path patching), so every active unit and pathway scales cleanly
from tiny AlgZoo organisms to wide models without argmax-margin blindness:

1. **Node importance (`inside`, `relp`):** exact `neuron-lens` RelP attribution (`relp.py`) for
   every active K, Q, bGDN ALPHA/BETA control, OV unit, and SwiGLU MLP unit (`inside` normalized
   to `[0, 1]` relative to the strongest unit in the circuit).
2. **Residual read edges (`k`, `q`, `a`, `b`, `v`, `gate`, `up`, `output`):** exact linear
   decomposition of each target read's RelP attribution across upstream residual writers
   (`|push_u * dL/d(pre_read)|`, including causal depthwise convs via `qkv_lin.grad`), normalized
   as each writer's share of the target's incoming residual attribution (`share` in `[0, 1]`).
3. **Bilinear `K -> Q` edges (`side="B"`):** exact RelP attribution through `B_h[i, j]`,
   normalized as each active key's share of `Q h.i`'s bilinear routing score.
4. **Intra-head routing edges (`side="route"`):** first-order `neuron-lens` `feeds_ov` weighted by
   each OV unit's RelP sensitivity `dL/d(ov)` — exact softmax `q_feeds` on bTGA heads, and exact
   state / forward-tangent `Q`, `ALPHA`, and `BETA` routing into each OV channel on bGDN heads.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from . import frame
from .asm import Listing, PreparedListing, Run, interpret, prepare_listing
from .models import ModelConfig
from .relp import _tail_agg, relp_trace
from .runtime import resolve_eval_device_dtype
from .simplify import Simplified, default_cal_samples, simplify
from .tasks import sample_batch, step_generator


def unit_kind(name: str) -> tuple[str, int]:
    """("k" | "q" | "alpha" | "beta" | "ov" | "mlp", layer) for a unit name; ("out", -1) for "output"."""
    if name == "output":
        return "out", -1
    layer, kind = name.split()[:2]
    return kind.lower(), int(layer[1:])


def unit_head(name: str) -> int | None:
    """Head index for K/Q/OV/ALPHA/BETA units, or None for MLP/embeddings/output."""
    kind, _ = unit_kind(name)
    if kind in ("k", "q", "ov"):
        return int(name.split()[2].split(".")[0])
    if kind in ("alpha", "beta"):
        return int(name.split()[2])
    return None


def unit_key(name: str, dh: int) -> list:
    """The JSON key of a unit: ["k"|"q", l, h, c], ["alpha"|"beta", l, h], ["ov", l, h*dh+c], ["mlp", l, u]."""
    kind, layer = unit_kind(name)
    idx = name.split()[2]
    if kind == "mlp":
        return ["mlp", layer, int(idx)]
    if kind in ("alpha", "beta"):
        return [kind, layer, int(idx)]
    h, c = map(int, idx.split("."))
    if kind in ("k", "q"):
        return [kind, layer, h, c]
    return ["ov", layer, h * dh + c]


POSITION_TASKS = ("2nd_argmax", "argmax", "argmedian", "argoutlier")
SIDES = {
    "k": ("k",),
    "q": ("q",),
    "alpha": ("a",),
    "beta": ("b",),
    "ov": ("v", "gate"),
    "mlp": ("gate", "up"),
    "out": ("output",),
}


def active_units(lst: Listing) -> list[str]:
    """Surviving active units in a (simplified) listing, matching `simplify.listing_stats`."""
    H, D, M = lst.heads, lst.head_dim, lst.mlp_dim
    out: list[str] = []
    for li, ly in enumerate(lst.layers):
        for h in range(H):
            head_alive = bool(ly.ov[h, :, 2].any())
            if ly.mixer == "bgdn" and head_alive:
                if ly.a_read[h].any():
                    out.append(f"L{li} ALPHA {h}")
                if ly.b_read[h].any():
                    out.append(f"L{li} BETA {h}")
            for c in range(D):
                k_live = bool(ly.k[h, c].any()) and (ly.mixer == "btga" or bool(ly.k_conv[h, c].any()))
                if k_live:
                    out.append(f"L{li} K {h}.{c}")
                q_live = bool(ly.q[h, c].any()) and bool(ly.B[h, c].any()) and (
                    (ly.mixer == "btga" and float(ly.gamma[h, c]) != 0.0)
                    or (ly.mixer == "bgdn" and bool(ly.q_conv[h, c].any()))
                )
                if q_live:
                    out.append(f"L{li} Q {h}.{c}")
                ov_live = bool(ly.ov[h, c, 2].any()) and (
                    ly.mixer == "btga" or (bool(ly.ov[h, c, 1].any()) and bool(ly.v_conv[h, c].any()))
                )
                if ov_live:
                    out.append(f"L{li} OV {h}.{c}")
        for u in range(M):
            if ly.mlp[u, 2].any():
                out.append(f"L{li} MLP {u}")
    return out


def _unit_relp_score(scores: dict[str, np.ndarray], name: str) -> float:
    kind, l = unit_kind(name)
    idx = name.split()[2]
    if kind == "mlp":
        return float(scores["mlp"][l, int(idx)])
    if kind in ("alpha", "beta"):
        return float(scores[kind][l, int(idx)])
    h, c = map(int, idx.split("."))
    return float(scores[kind][l, h, c])


def _slice_t(t: torch.Tensor, target_T: int) -> torch.Tensor:
    if t.shape[1] == target_T:
        return t
    if target_T == 1:
        return t[:, -1:]
    raise ValueError(f"Cannot align time axis {t.shape[1]} to {target_T}")


def _residual_block_scores(
    *,
    emb_names: list[str],
    emb_cent: list[torch.Tensor],
    emb_raw: list[torch.Tensor],
    unit_names: list[str],
    unit_cent: torch.Tensor | None,
    unit_raw: torch.Tensor | None,
    unit_W: torch.Tensor | None,
    inv_rms: torch.Tensor,
    W_read: torch.Tensor,
    g_pre: torch.Tensor,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact RelP residual push scores from upstream embeddings (`[E, U_tgt]`) and
    rank-1 unit writers (`[U_up, U_tgt]`) into a target read block `[B, T_r, U_tgt]`.

    Uses centered writer activations by default (matching mean-baseline attribution) and falls back
    to uncentered writes on constant-read targets whose centered push vanishes while `g_pre != 0`.
    """
    B, T_r, U_tgt = g_pre.shape
    E = len(emb_names)
    U_up = len(unit_names)
    if U_tgt == 0:
        return np.zeros((E, 0), dtype=np.float64), np.zeros((U_up, 0), dtype=np.float64)

    inv_r = _slice_t(inv_rms, T_r)  # [B, T_r, 1]
    inv_r_sq = inv_r.squeeze(-1)    # [B, T_r]

    def _compute(e_list: list[torch.Tensor], u_acts: torch.Tensor | None) -> tuple[np.ndarray, np.ndarray]:
        e_scores = np.zeros((E, U_tgt), dtype=np.float64)
        for ei, ew in enumerate(e_list):
            ew_t = _slice_t(ew, T_r)  # [B, T_r, d]
            pb_chunks = []
            for s0 in range(0, B, chunk_size):
                s1 = min(B, s0 + chunk_size)
                push = (ew_t[s0:s1] @ W_read.T) * inv_r[s0:s1]
                pb_chunks.append((push * g_pre[s0:s1]).abs().sum(dim=1))
            e_scores[ei] = _tail_agg(torch.cat(pb_chunks, dim=0))

        u_scores = np.zeros((U_up, U_tgt), dtype=np.float64)
        if U_up > 0 and u_acts is not None and unit_W is not None:
            W_dot = (unit_W @ W_read.T).abs()  # [U_up, U_tgt]
            ua_t = _slice_t(u_acts, T_r)       # [B, T_r, U_up]
            pb_chunks = []
            for s0 in range(0, B, chunk_size):
                s1 = min(B, s0 + chunk_size)
                A_abs = (ua_t[s0:s1] * inv_r[s0:s1]).abs()        # [bs, T_r, U_up]
                G_abs = g_pre[s0:s1].abs()                        # [bs, T_r, U_tgt]
                pb = torch.bmm(A_abs.transpose(1, 2), G_abs) * W_dot.unsqueeze(0)
                pb_chunks.append(pb)
            u_scores = _tail_agg(torch.cat(pb_chunks, dim=0))
        return e_scores, u_scores

    e_sc, u_sc = _compute(emb_cent, unit_cent)

    # Constant-read fallback (e.g. key-only bTGA query reading a constant anchor slot of pos)
    tot_j = e_sc.sum(axis=0) + u_sc.sum(axis=0)
    g_max = g_pre.abs().amax(dim=(0, 1)).detach().float().cpu().numpy()
    zero_cols = [j for j in range(U_tgt) if tot_j[j] <= 1e-12 and g_max[j] > 1e-9]
    if zero_cols:
        e_raw_sc, u_raw_sc = _compute(emb_raw, unit_raw)
        for j in zero_cols:
            e_sc[:, j] = e_raw_sc[:, j]
            if U_up > 0:
                u_sc[:, j] = u_raw_sc[:, j]

    return e_sc, u_sc


def _btga_route_scores(
    lt: dict,
    q_idx: list[int],
    ov_idx: list[int],
    hl_pos: int,
    *,
    chunk_size: int = 512,
) -> np.ndarray:
    """Exact `neuron-lens` `q_feeds` weighted by RelP `ov_grad` on one bTGA head: `[len(q_idx), len(ov_idx)]`."""
    if not q_idx or not ov_idx:
        return np.zeros((len(q_idx), len(ov_idx)), dtype=np.float64)

    A_h = lt["A"][:, hl_pos]                # [B, Tq, T]
    q_h = lt["q"][:, :, hl_pos][:, :, q_idx]   # [B, Tq, Q]
    k_h = lt["k"][:, :, hl_pos]             # [B, T, D]
    v_h = lt["v"][:, :, hl_pos][:, :, ov_idx]  # [B, T, O]
    o_h = lt["o"][:, :, hl_pos][:, :, ov_idx]  # [B, Tq, O]
    sg_h = lt["sig_g"][:, :, hl_pos][:, :, ov_idx]   # [B, Tq, O]
    go_h = lt["ov_grad"][:, :, hl_pos][:, :, ov_idx] # [B, Tq, O]
    B_h = lt["B_mat"][hl_pos][q_idx]        # [Q, D]
    D = k_h.shape[-1]
    inv_sqrt_d = 1.0 / math.sqrt(D)
    B = A_h.shape[0]

    pb_chunks = []
    for s0 in range(0, B, chunk_size):
        s1 = min(B, s0 + chunk_size)
        kap = torch.matmul(k_h[s0:s1], B_h.T) * inv_sqrt_d        # [bs, T, Q]
        # sum_s A_{t,s} kap_{s,i} (v_{s,c} - o_{t,c})
        kap_v = kap.unsqueeze(-1) * v_h[s0:s1].unsqueeze(-2)      # [bs, T, Q, O]
        av = torch.einsum("bts,bsqo->btqo", A_h[s0:s1], kap_v)    # [bs, Tq, Q, O]
        ak = torch.bmm(A_h[s0:s1], kap)                           # [bs, Tq, Q]
        df = av - ak.unsqueeze(-1) * o_h[s0:s1].unsqueeze(-2)     # [bs, Tq, Q, O]
        # First-order OV contribution * RelP ov_grad
        weight = (sg_h[s0:s1] * go_h[s0:s1]).unsqueeze(-2)        # [bs, Tq, 1, O]
        term = q_h[s0:s1].unsqueeze(-1) * df * weight             # [bs, Tq, Q, O]
        pb_chunks.append(term.abs().sum(dim=1))                   # [bs, Q, O]
    return _tail_agg(torch.cat(pb_chunks, dim=0))


def _bgdn_route_scores(
    lt: dict,
    q_idx: list[int],
    ov_idx: list[int],
    hl_pos: int,
    *,
    need_alpha: bool,
    need_beta: bool,
    unrouted_k: list[int],
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact first-order bGDN intra-head routing attribution into active OV channels:
    - `Q -> OV`: `[len(q_idx), len(ov_idx)]` via exact `q_i * (B_h[i] @ S_t)`
    - `ALPHA -> OV`: `[len(ov_idx)]` via exact forward tangent `dS / d(alpha)` on `alpha - mean(alpha)`
    - `BETA -> OV`: `[len(ov_idx)]` via exact forward tangent `dS / d(beta)` on `beta - mean(beta)`
    - `unrouted K -> OV`: `[len(unrouted_k), len(ov_idx)]` (only when a live K has no active K->Q edge)
    """
    nQ, nO, nKu = len(q_idx), len(ov_idx), len(unrouted_k)
    if nO == 0:
        return (
            np.zeros((nQ, 0), dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros((nKu, 0), dtype=np.float64),
        )

    q_h = lt["q"][:, :, hl_pos]                # [B, Tq, D]
    k_h = lt["k"][:, :, hl_pos]                # [B, T, D]
    v_h = lt["v_act"][:, :, hl_pos]            # [B, T, D]
    a_h = lt["alpha"][:, :, hl_pos]            # [B, T]
    b_h = lt["beta"][:, :, hl_pos]             # [B, T]
    inv_rms_o = lt["inv_rms_o"][:, :, hl_pos]  # [B, Tq, 1]
    sg_h = lt["sig_g"][:, :, hl_pos][:, :, ov_idx]   # [B, Tq, nO]
    go_h = lt["ov_grad"][:, :, hl_pos][:, :, ov_idx] # [B, Tq, nO]
    B_h = lt["B_mat"][hl_pos]                  # [D, D]
    is_last_only = bool(lt["is_last_only"])

    B, T, D = k_h.shape
    work_dt = torch.float32 if k_h.dtype in (torch.float16, torch.bfloat16) else k_h.dtype
    inv_sqrt_d = 1.0 / math.sqrt(D)

    da_all = (a_h - a_h.mean(dim=(0, 1), keepdim=True)).to(work_dt) if need_alpha else None
    db_all = (b_h - b_h.mean(dim=(0, 1), keepdim=True)).to(work_dt) if need_beta else None
    B_q = B_h[q_idx].to(work_dt) if nQ else None
    B_full = B_h.to(work_dt)

    pb_q_chunks: list[torch.Tensor] = []
    pb_a_chunks: list[torch.Tensor] = []
    pb_b_chunks: list[torch.Tensor] = []
    pb_k_chunks: list[torch.Tensor] = []

    for s0 in range(0, B, chunk_size):
        s1 = min(B, s0 + chunk_size)
        bs = s1 - s0
        kw = k_h[s0:s1].to(work_dt)
        vw = v_h[s0:s1].to(work_dt)
        aw = a_h[s0:s1].to(work_dt)
        bw = b_h[s0:s1].to(work_dt)
        qw = q_h[s0:s1].to(work_dt)
        scale_ov = (inv_rms_o[s0:s1].to(work_dt) * sg_h[s0:s1].to(work_dt) * go_h[s0:s1].to(work_dt)) * inv_sqrt_d

        S = kw.new_zeros(bs, D, D)
        dS_a = kw.new_zeros(bs, D, D) if need_alpha else None
        dS_b = kw.new_zeros(bs, D, D) if need_beta else None
        dS_k = kw.new_zeros(bs, nKu, D, D) if nKu else None

        acc_q = kw.new_zeros(bs, nQ, nO)
        acc_a = kw.new_zeros(bs, nO)
        acc_b = kw.new_zeros(bs, nO)
        acc_k = kw.new_zeros(bs, nKu, nO)

        if nKu:
            dk_all = kw[:, :, unrouted_k] - kw[:, :, unrouted_k].mean(dim=0, keepdim=True)

        for t in range(T):
            kt = kw[:, t]            # [bs, D]
            vt = vw[:, t]            # [bs, D]
            at = aw[:, t].view(bs, 1, 1)
            bt = bw[:, t].view(bs, 1, 1)
            bkt = bt * kt.unsqueeze(2)  # [bs, D, 1]
            kt_row = kt.unsqueeze(1)    # [bs, 1, D]

            S_prev = S
            S_dec = S_prev * at
            res = vt.unsqueeze(1) - torch.bmm(kt_row, S_dec)  # [bs, 1, D]
            S = S_dec + torch.bmm(bkt, res)

            if need_alpha and dS_a is not None and da_all is not None:
                dat = da_all[s0:s1, t].view(bs, 1, 1)
                dS_a = dS_a * at + S_prev * dat
                dS_a = dS_a - torch.bmm(bkt, torch.bmm(kt_row, dS_a))

            if need_beta and dS_b is not None and db_all is not None:
                dbt = db_all[s0:s1, t].view(bs, 1, 1)
                dS_b = dS_b * at
                dS_b = dS_b - torch.bmm(bkt, torch.bmm(kt_row, dS_b)) + torch.bmm(dbt * kt.unsqueeze(2), res)

            if nKu and dS_k is not None:
                # Exact first-order tangent for perturbing single key channel j = unrouted_k[idx]
                for idx_k, j in enumerate(unrouted_k):
                    dsk = dS_k[:, idx_k] * at
                    dsk = dsk - torch.bmm(bkt, torch.bmm(kt_row, dsk))
                    dkj = dk_all[:, t, idx_k]  # [bs]
                    # d(beta * k * (v - k^T S_dec)) / d(k_j) * dk_j:
                    # term1: beta * dk_j * e_j * res  (row j gets bt * dkj * res)
                    # term2: -beta * k * (dk_j * S_dec[j, :])
                    dsk[:, j, :] = dsk[:, j, :] + (bw[:, t] * dkj).unsqueeze(-1) * res.squeeze(1)
                    dsk = dsk - torch.bmm(bkt, (dkj.unsqueeze(-1) * S_dec[:, j, :]).unsqueeze(1))
                    dS_k[:, idx_k] = dsk

            if is_last_only and t < T - 1:
                continue
            tq = 0 if is_last_only else t
            w_ov = scale_ov[:, tq]  # [bs, nO]

            if nQ and B_q is not None:
                # (B_q @ S)[:, :, ov_idx]: [bs, nQ, nO]
                BS_ov = torch.matmul(B_q, S[:, :, ov_idx])
                acc_q = acc_q + (qw[:, tq, q_idx].unsqueeze(-1) * BS_ov * w_ov.unsqueeze(1)).abs()

            if need_alpha or need_beta or nKu:
                qr_t = torch.matmul(qw[:, tq], B_full).unsqueeze(1)  # [bs, 1, D]
                if need_alpha and dS_a is not None:
                    oa = torch.bmm(qr_t, dS_a[:, :, ov_idx]).squeeze(1)
                    acc_a = acc_a + (oa * w_ov).abs()
                if need_beta and dS_b is not None:
                    ob = torch.bmm(qr_t, dS_b[:, :, ov_idx]).squeeze(1)
                    acc_b = acc_b + (ob * w_ov).abs()
                if nKu and dS_k is not None:
                    for idx_k in range(nKu):
                        ok = torch.bmm(qr_t, dS_k[:, idx_k][:, :, ov_idx]).squeeze(1)
                        acc_k[:, idx_k] = acc_k[:, idx_k] + (ok * w_ov).abs()

        pb_q_chunks.append(acc_q)
        pb_a_chunks.append(acc_a)
        pb_b_chunks.append(acc_b)
        pb_k_chunks.append(acc_k)

    q_sc = _tail_agg(torch.cat(pb_q_chunks, dim=0)) if nQ else np.zeros((0, nO), dtype=np.float64)
    a_sc = _tail_agg(torch.cat(pb_a_chunks, dim=0)) if need_alpha else np.zeros(nO, dtype=np.float64)
    b_sc = _tail_agg(torch.cat(pb_b_chunks, dim=0)) if need_beta else np.zeros(nO, dtype=np.float64)
    k_sc = _tail_agg(torch.cat(pb_k_chunks, dim=0)) if nKu else np.zeros((0, nO), dtype=np.float64)
    return q_sc, a_sc, b_sc, k_sc


def unit_graph(
    lst: Listing,
    cfg: ModelConfig,
    *,
    n_samples: int = 8192,
    seed: int = 0,
    min_edge: float = 0.01,
    x: torch.Tensor | None = None,
    ref_logits: torch.Tensor | None = None,
    n_units_raw: int | None = None,
    simplify_report: dict | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    _return_run: bool = False,
) -> dict | tuple[dict, Run, PreparedListing]:
    """Trace every active unit and `neuron-lens`-style causal edge (share >= min_edge) of a
    simplified listing: direct RelP residual pushes, bilinear `K -> Q` (`B_h`) wires, and
    first-order intra-head `Q / ALPHA / BETA -> OV` routing edges."""
    if x is None:
        x, _ = sample_batch(
            cfg.task,
            cfg.seq_len,
            n_samples,
            generator=step_generator(seed + 515_151, 0),
            input_range=cfg.input_range,
        )
    dev, dt = resolve_eval_device_dtype(device, dtype, fallback_device=x.device, work_size=x.numel() * lst.d)
    x_dev = x.to(dev) if x.device != dev else x

    with torch.no_grad():
        prep = prepare_listing(lst, device=dev, dtype=dt)
        run = interpret(lst, x_dev, prepared=prep)

    scalar = cfg.task_type == "scalar"
    ref_src = run.logits if ref_logits is None else ref_logits.to(device=dev, dtype=dt)
    ref = ref_src[..., 0] if scalar else ref_src.argmax(-1)
    ref_sd = ref.std().clamp_min(1e-8) if scalar else None
    if scalar:
        circuit = float(1.0 - ((run.logits[..., 0] - ref).pow(2).mean().sqrt() / ref_sd).item())
    else:
        circuit = float((run.logits.argmax(-1) == ref).float().mean().item())

    # Single forward + RelP backward pass for all nodes, pre-activation gradients, and routing tensors
    with torch.enable_grad():
        scores, trace = relp_trace(lst, x_dev, scalar=scalar, dtype=dt, device=dev)

    dh = lst.head_dim
    d = lst.d
    L, H, M = lst.n_layers, lst.heads, lst.mlp_dim
    T_ = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)

    kept = active_units(lst)
    kept_set = set(kept)

    raw_relp = {u: _unit_relp_score(scores, u) for u in kept}
    # Normalize `inside` per unit role (k, q, ctrl, ov, mlp) so sharp saturated pointer heads
    # (small softmax derivative p(1-p)) don't squash all K/Q badges to ~1% relative to OV/MLP.
    def _role(u: str) -> str:
        k = unit_kind(u)[0]
        return "ctrl" if k in ("alpha", "beta") else k

    role_max: dict[str, float] = {}
    for u, val in raw_relp.items():
        rk = _role(u)
        if val > role_max.get(rk, 0.0):
            role_max[rk] = val
    inside = {
        u: (raw_relp[u] / role_max[_role(u)] if role_max.get(_role(u), 0.0) > 0.0 else 0.0)
        for u in kept
    }

    # Build upstream embedding sources
    emb_names: list[str] = []
    emb_cent: list[torch.Tensor] = []
    emb_raw: list[torch.Tensor] = []
    for s in ("x", "token", "pos"):
        if s in trace["emb_writes"]:
            w = trace["emb_writes"][s]
            emb_names.append(s)
            emb_raw.append(w)
            if s == "pos":
                emb_cent.append(w - w.mean(dim=1, keepdim=True))
            else:
                emb_cent.append(w - w.mean(dim=0, keepdim=True))

    # Accumulated upstream rank-1 unit writers (grows layer by layer)
    up_names: list[str] = []
    up_raw_list: list[torch.Tensor] = []   # each [B, T_u, 1]
    up_cent_list: list[torch.Tensor] = []  # each [B, T_u, 1]
    up_W_list: list[torch.Tensor] = []     # each [1, d]

    def _up_tensors(target_T: int) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if not up_names:
            return None, None, None
        return (
            torch.cat([_slice_t(a, target_T) for a in up_cent_list], dim=-1),
            torch.cat([_slice_t(a, target_T) for a in up_raw_list], dim=-1),
            torch.cat(up_W_list, dim=0),
        )

    def _emit_normalized_residual(
        targets: list[tuple[str, str]],
        e_sc: np.ndarray,
        u_sc: np.ndarray,
        u_names_snap: list[str],
    ) -> None:
        # Group all residual sides entering each target unit so shares sum to 1.0 per target.
        by_tgt: dict[str, list[tuple[str, str, float]]] = {}
        for j, (tname, side) in enumerate(targets):
            lst_t = by_tgt.setdefault(tname, [])
            for ei, sname in enumerate(emb_names):
                val = float(e_sc[ei, j])
                if val > 0.0:
                    lst_t.append((sname, side, val))
            for ui, uname in enumerate(u_names_snap):
                val = float(u_sc[ui, j])
                if val > 0.0:
                    lst_t.append((uname, side, val))
        for tname, items in by_tgt.items():
            tot = sum(v for _, _, v in items)
            if tot <= 0.0:
                continue
            for src, side, val in items:
                sh = val / tot
                if sh >= min_edge:
                    edges.append({
                        "source": src,
                        "target": tname,
                        "side": side,
                        "share": sh,
                        "score": val,
                        "drop": sh,
                    })

    edges: list[dict] = []

    with torch.no_grad():
        for l, ly in enumerate(lst.layers):
            lt = trace["layers"][l]
            lh: list[int] = lt["lh"]
            # 1a. Mixer residual read edges (k, q, v, gate, plus a/b on bGDN)
            if lh:
                inv_rms_a = lt["inv_rms_attn"]
                T_full = inv_rms_a.shape[1]
                T_q = lt["g_g_pre"].shape[1]
                u_names_snap = list(up_names)

                # Group reads by their time axis (full T vs query T_q)
                full_meta: list[tuple[str, str]] = []
                full_W: list[np.ndarray] = []
                full_g: list[torch.Tensor] = []

                q_meta: list[tuple[str, str]] = []
                q_W: list[np.ndarray] = []
                q_g: list[torch.Tensor] = []

                def _add_read(tname: str, side: str, w_vec: np.ndarray, g_vec: torch.Tensor) -> None:
                    if not w_vec.any():
                        return
                    if g_vec.shape[1] == T_full and T_full != T_q:
                        full_meta.append((tname, side))
                        full_W.append(w_vec)
                        full_g.append(g_vec.unsqueeze(-1))
                    else:
                        q_meta.append((tname, side))
                        q_W.append(w_vec)
                        q_g.append(g_vec.unsqueeze(-1))

                for hl_pos, h in enumerate(lh):
                    if ly.mixer == "bgdn":
                        a_name = f"L{l} ALPHA {h}"
                        if a_name in kept_set:
                            _add_read(a_name, "a", ly.a_read[h], lt["g_a_pre"][:, :, hl_pos])
                        b_name = f"L{l} BETA {h}"
                        if b_name in kept_set:
                            _add_read(b_name, "b", ly.b_read[h], lt["g_b_pre"][:, :, hl_pos])
                    for c in range(dh):
                        col = hl_pos * dh + c
                        k_name = f"L{l} K {h}.{c}"
                        if k_name in kept_set:
                            _add_read(k_name, "k", ly.k[h, c], lt["g_k_pre"][:, :, col])
                        q_name = f"L{l} Q {h}.{c}"
                        if q_name in kept_set:
                            _add_read(q_name, "q", ly.q[h, c], lt["g_q_pre"][:, :, col])
                        ov_name = f"L{l} OV {h}.{c}"
                        if ov_name in kept_set:
                            _add_read(ov_name, "v", ly.ov[h, c, 1], lt["g_v_pre"][:, :, col])
                            _add_read(ov_name, "gate", ly.ov[h, c, 0], lt["g_g_pre"][:, :, col])

                # Run batched residual push per time-length bucket, then combine per target
                combined_meta: list[tuple[str, str]] = []
                e_parts: list[np.ndarray] = []
                u_parts: list[np.ndarray] = []
                for meta, w_list, g_list in ((full_meta, full_W, full_g), (q_meta, q_W, q_g)):
                    if not meta:
                        continue
                    g_cat = torch.cat(g_list, dim=-1)
                    u_cent, u_raw, u_W = _up_tensors(g_cat.shape[1])
                    e_sc, u_sc = _residual_block_scores(
                        emb_names=emb_names,
                        emb_cent=emb_cent,
                        emb_raw=emb_raw,
                        unit_names=u_names_snap,
                        unit_cent=u_cent,
                        unit_raw=u_raw,
                        unit_W=u_W,
                        inv_rms=inv_rms_a,
                        W_read=T_(np.stack(w_list, axis=0)),
                        g_pre=g_cat,
                    )
                    combined_meta.extend(meta)
                    e_parts.append(e_sc)
                    u_parts.append(u_sc)
                if combined_meta:
                    _emit_normalized_residual(
                        combined_meta,
                        np.concatenate(e_parts, axis=1),
                        np.concatenate(u_parts, axis=1),
                        u_names_snap,
                    )

                # 2. Bilinear K -> Q edges (B_h) and 3. Intra-head routing Q/ALPHA/BETA -> OV edges
                for hl_pos, h in enumerate(lh):
                    k_kept = [c for c in range(dh) if f"L{l} K {h}.{c}" in kept_set]
                    q_kept = [c for c in range(dh) if f"L{l} Q {h}.{c}" in kept_set]
                    ov_kept = [c for c in range(dh) if f"L{l} OV {h}.{c}" in kept_set]

                    # K h.j -> Q h.i via B_h[i, j]
                    k_has_q_edge: set[int] = set()
                    for i in q_kept:
                        b_items: list[tuple[int, float, float]] = []
                        for j in k_kept:
                            b_val = float(ly.B[h, i, j])
                            if b_val == 0.0:
                                continue
                            sc = float(scores["B"][l, h, i, j])
                            if sc > 0.0:
                                b_items.append((j, sc, b_val))
                        tot_b = sum(sc for _, sc, _ in b_items)
                        if tot_b > 0.0:
                            for j, sc, b_val in b_items:
                                sh = sc / tot_b
                                if sh >= min_edge:
                                    edges.append({
                                        "source": f"L{l} K {h}.{j}",
                                        "target": f"L{l} Q {h}.{i}",
                                        "side": "B",
                                        "share": sh,
                                        "score": sc,
                                        "drop": sh,
                                        "weight": b_val,
                                    })
                                    k_has_q_edge.add(j)

                    if not ov_kept:
                        continue

                    if ly.mixer == "btga":
                        q_route = _btga_route_scores(lt, q_kept, ov_kept, hl_pos)
                        for pos_c, c in enumerate(ov_kept):
                            tot_r = float(q_route[:, pos_c].sum())
                            if tot_r <= 0.0:
                                continue
                            for pos_i, i in enumerate(q_kept):
                                sc = float(q_route[pos_i, pos_c])
                                sh = sc / tot_r
                                if sh >= min_edge:
                                    edges.append({
                                        "source": f"L{l} Q {h}.{i}",
                                        "target": f"L{l} OV {h}.{c}",
                                        "side": "route",
                                        "share": sh,
                                        "score": sc,
                                        "drop": sh,
                                    })
                    else:  # bgdn
                        need_a = f"L{l} ALPHA {h}" in kept_set
                        need_b = f"L{l} BETA {h}" in kept_set
                        unrouted_k = [j for j in k_kept if j not in k_has_q_edge]
                        q_sc, a_sc, b_sc, k_sc = _bgdn_route_scores(
                            lt,
                            q_kept,
                            ov_kept,
                            hl_pos,
                            need_alpha=need_a,
                            need_beta=need_b,
                            unrouted_k=unrouted_k,
                        )
                        for pos_c, c in enumerate(ov_kept):
                            r_items: list[tuple[str, float]] = []
                            for pos_i, i in enumerate(q_kept):
                                val = float(q_sc[pos_i, pos_c])
                                if val > 0.0:
                                    r_items.append((f"L{l} Q {h}.{i}", val))
                            if need_a and float(a_sc[pos_c]) > 0.0:
                                r_items.append((f"L{l} ALPHA {h}", float(a_sc[pos_c])))
                            if need_b and float(b_sc[pos_c]) > 0.0:
                                r_items.append((f"L{l} BETA {h}", float(b_sc[pos_c])))
                            for pos_k, j in enumerate(unrouted_k):
                                val = float(k_sc[pos_k, pos_c])
                                if val > 0.0:
                                    r_items.append((f"L{l} K {h}.{j}", val))
                            tot_r = sum(v for _, v in r_items)
                            if tot_r <= 0.0:
                                continue
                            for src, val in r_items:
                                sh = val / tot_r
                                if sh >= min_edge:
                                    edges.append({
                                        "source": src,
                                        "target": f"L{l} OV {h}.{c}",
                                        "side": "route",
                                        "share": sh,
                                        "score": val,
                                        "drop": sh,
                                    })

                # Append this layer's active OV writers to upstream pool
                ov_act_l = lt["ov_act"]  # [B, Tq, Hl*D]
                for hl_pos, h in enumerate(lh):
                    for c in range(dh):
                        ov_name = f"L{l} OV {h}.{c}"
                        if ov_name in kept_set:
                            col = hl_pos * dh + c
                            a_col = ov_act_l[:, :, col : col + 1]
                            up_names.append(ov_name)
                            up_raw_list.append(a_col)
                            up_cent_list.append(a_col - a_col.mean(dim=0, keepdim=True))
                            up_W_list.append(T_(ly.ov[h, c, 2]).unsqueeze(0))

            # 1b. MLP residual read edges (gate, up)
            if M > 0 and "mlp_act" in lt:
                u_cent_m, u_raw_m, u_W_m = _up_tensors(lt["inv_rms_mlp"].shape[1])
                u_names_m = list(up_names)
                m_meta: list[tuple[str, str]] = []
                m_W: list[np.ndarray] = []
                m_g: list[torch.Tensor] = []
                g_mg = lt["g_mlp_g_pre"]
                g_mu = lt["g_mlp_u_pre"]
                for u in range(M):
                    m_name = f"L{l} MLP {u}"
                    if m_name not in kept_set:
                        continue
                    if ly.mlp[u, 0].any():
                        m_meta.append((m_name, "gate"))
                        m_W.append(ly.mlp[u, 0])
                        m_g.append(g_mg[:, :, u : u + 1])
                    if ly.mlp[u, 1].any():
                        m_meta.append((m_name, "up"))
                        m_W.append(ly.mlp[u, 1])
                        m_g.append(g_mu[:, :, u : u + 1])
                if m_meta:
                    e_sc, u_sc = _residual_block_scores(
                        emb_names=emb_names,
                        emb_cent=emb_cent,
                        emb_raw=emb_raw,
                        unit_names=u_names_m,
                        unit_cent=u_cent_m,
                        unit_raw=u_raw_m,
                        unit_W=u_W_m,
                        inv_rms=lt["inv_rms_mlp"],
                        W_read=T_(np.stack(m_W, axis=0)),
                        g_pre=torch.cat(m_g, dim=-1),
                    )
                    _emit_normalized_residual(m_meta, e_sc, u_sc, u_names_m)

                mlp_act_l = lt["mlp_act"]
                for u in range(M):
                    m_name = f"L{l} MLP {u}"
                    if m_name in kept_set:
                        a_col = mlp_act_l[:, :, u : u + 1]
                        up_names.append(m_name)
                        up_raw_list.append(a_col)
                        up_cent_list.append(a_col - a_col.mean(dim=0, keepdim=True))
                        up_W_list.append(T_(ly.mlp[u, 2]).unsqueeze(0))

        # 1c. Readout ("output") residual edges
        if lst.reads.any():
            g_nr_out = trace["g_nr_out"]       # [B, T_out, d]
            inv_rms_out = trace["inv_rms_out"] # [B, T_out, 1]
            T_out = g_nr_out.shape[1]
            B_n = g_nr_out.shape[0]
            u_cent_o, u_raw_o, u_W_o = _up_tensors(T_out)
            out_items: list[tuple[str, float]] = []

            for ei, sname in enumerate(emb_names):
                ew_t = _slice_t(emb_cent[ei], T_out)
                pb = ((ew_t * g_nr_out).sum(dim=-1) * inv_rms_out.squeeze(-1)).abs().sum(dim=1)
                val = float(_tail_agg(pb))
                if val > 0.0:
                    out_items.append((sname, val))

            if up_names and u_cent_o is not None and u_W_o is not None:
                ua_t = _slice_t(u_cent_o, T_out)  # [B, T_out, U_up]
                pb_chunks = []
                for s0 in range(0, B_n, 512):
                    s1 = min(B_n, s0 + 512)
                    proj = g_nr_out[s0:s1] @ u_W_o.T  # [bs, T_out, U_up]
                    pb_chunks.append((ua_t[s0:s1] * inv_rms_out[s0:s1] * proj).abs().sum(dim=1))
                u_out_sc = _tail_agg(torch.cat(pb_chunks, dim=0))
                for ui, uname in enumerate(up_names):
                    val = float(u_out_sc[ui])
                    if val > 0.0:
                        out_items.append((uname, val))

            tot_o = sum(v for _, v in out_items)
            if tot_o <= 1e-12 and g_nr_out.abs().max().item() > 1e-9:
                # Constant-output fallback using uncentered writes
                out_items = []
                for ei, sname in enumerate(emb_names):
                    ew_t = _slice_t(emb_raw[ei], T_out)
                    pb = ((ew_t * g_nr_out).sum(dim=-1) * inv_rms_out.squeeze(-1)).abs().sum(dim=1)
                    val = float(_tail_agg(pb))
                    if val > 0.0:
                        out_items.append((sname, val))
                if up_names and u_raw_o is not None and u_W_o is not None:
                    ua_t = _slice_t(u_raw_o, T_out)
                    proj = g_nr_out @ u_W_o.T
                    u_out_sc = _tail_agg((ua_t * inv_rms_out * proj).abs().sum(dim=1))
                    for ui, uname in enumerate(up_names):
                        val = float(u_out_sc[ui])
                        if val > 0.0:
                            out_items.append((uname, val))
                tot_o = sum(v for _, v in out_items)

            if tot_o > 0.0:
                ranked_o = sorted(out_items, key=lambda kv: -kv[1])
                for idx_o, (src, val) in enumerate(ranked_o):
                    sh = val / tot_o
                    if sh >= min_edge or (idx_o < 8 and sh > 1e-4):
                        edges.append({
                            "source": src,
                            "target": "output",
                            "side": "output",
                            "share": sh,
                            "score": val,
                            "drop": sh,
                        })

    total_units = n_units_raw if n_units_raw is not None else len(run.units)
    out = {
        "task": cfg.task,
        "arch": cfg.arch,
        "mixers": [ly.mixer for ly in lst.layers],
        "seq_len": cfg.seq_len,
        "n_samples": len(x),
        "metric": "1 - RMSE/sd" if scalar else "agreement",
        "edge_metric": "relp_share",
        "n_units": total_units,
        "circuit_agree": circuit,
        "nodes": [
            {"key": unit_key(u, dh), "name": u, "inside": inside[u], "relp": raw_relp[u]}
            for u in kept
        ],
        "edges": edges,
    }
    if simplify_report is not None:
        out["kl"] = simplify_report.get("kl")
        out["tail_kl"] = simplify_report.get("tail_kl")
        out["simplify"] = {
            "raw": simplify_report["raw"],
            "simplified": simplify_report["simplified"],
            "agree": simplify_report["agree"],
            "kl": simplify_report.get("kl"),
            "tail_kl": simplify_report.get("tail_kl"),
            "rounds": simplify_report.get("rounds"),
            "stages": simplify_report.get("stages"),
        }
    if _return_run:
        return out, run, prep
    return out


def _last(t: torch.Tensor, lst: Listing) -> torch.Tensor:
    return t[:, -1] if lst.readout == "all" else t


def _group_means(vals: torch.Tensor, groups: torch.Tensor, n_groups: int) -> list[float]:
    """Single-pass vectorized group mean via `bincount` (avoids `n_groups` full-tensor scans)."""
    g = groups.reshape(-1).long()
    v = vals.reshape(-1).double()
    counts = torch.bincount(g, minlength=n_groups)
    sums = torch.bincount(g, weights=v, minlength=n_groups)
    out = torch.where(counts > 0, sums / counts.clamp_min(1), torch.full_like(sums, float("nan")))
    return out.tolist()


@torch.no_grad()
def unit_profiles(
    lst: Listing,
    cfg: ModelConfig,
    x: torch.Tensor,
    tok_groups: torch.Tensor,
    n_tok: int,
    ans_groups: torch.Tensor,
    n_ans: int,
    *,
    run: Run | None = None,
) -> dict:
    """Mean activation of every unit by group, for drawing inside nodes."""
    if run is None:
        run = interpret(lst, x)
    n, last = cfg.seq_len, lst.n_layers - 1
    tg = tok_groups.cpu()
    ag = ans_groups.cpu()

    prof: dict[str, tuple[str, list[float]]] = {}
    for li, ly in enumerate(lst.layers):
        for h in range(lst.heads):
            if ly.mixer == "bgdn":
                for ctrl in (f"L{li} ALPHA {h}", f"L{li} BETA {h}"):
                    prof[ctrl] = ("tok", _group_means(run.units[ctrl][:, :n].cpu(), tg, n_tok))
            for c in range(lst.head_dim):
                k_name = f"L{li} K {h}.{c}"
                q_name = f"L{li} Q {h}.{c}"
                ov_name = f"L{li} OV {h}.{c}"
                prof[k_name] = ("tok", _group_means(run.units[k_name][:, :n].cpu(), tg, n_tok))
                if li == last and lst.readout == "last":
                    prof[q_name] = ("ans", _group_means(run.units[q_name][:, -1].cpu(), ag, n_ans))
                else:
                    prof[q_name] = ("tok", _group_means(run.units[q_name][:, :n].cpu(), tg, n_tok))
                if li == last:
                    prof[ov_name] = ("ans", _group_means(run.units[ov_name][:, -1].cpu(), ag, n_ans))
                else:
                    prof[ov_name] = ("tok", _group_means(run.units[ov_name][:, :n].cpu(), tg, n_tok))
        for u in range(lst.mlp_dim):
            m = run.units[f"L{li} MLP {u}"].cpu()
            prof[f"L{li} MLP {u}"] = (
                ("ans", _group_means(m[:, -1], ag, n_ans))
                if li == last
                else ("tok", _group_means(m[:, :n], tg, n_tok))
            )
    return prof


def cycle_reached(x: torch.Tensor) -> torch.Tensor:
    """[N, n] length of the cycle that node i's walk i -> x_i -> ... ends on, minus 1 (0 .. n-1)."""
    N, n = x.shape
    p = torch.arange(n).expand(N, n)
    for _ in range(n):
        p = x.gather(1, p)
    length, q = torch.zeros_like(p), x.gather(1, p)
    for _ in range(n - 1):
        moving = q != p
        length, q = length + moving.long(), torch.where(moving, x.gather(1, q), q)
    return length


@torch.no_grad()
def node_groups(lst: Listing, cfg: ModelConfig, x: torch.Tensor, *, run: Run | None = None):
    """Token groups and answer groups for the node plots."""
    lg = (interpret(lst, x) if run is None else run).logits.cpu()
    y = _last(lg, lst)
    x_cpu = x.cpu()
    if cfg.task == "longest_cycle":
        tok, n_tok, tok_label = cycle_reached(x_cpu), cfg.seq_len, "cycle reached (length − 1)"
    elif cfg.input_type == "discrete":
        v = cfg.input_range or cfg.seq_len
        tok, n_tok, tok_label = x_cpu, v, "input token"
    else:
        tok, n_tok, tok_label = x_cpu.argsort(-1, descending=True).argsort(-1), cfg.seq_len, "rank (largest first)"
    if cfg.task_type == "scalar":
        y0 = y[:, 0].float().contiguous()
        q = torch.quantile(y0, torch.linspace(0, 1, 11, dtype=torch.float32)[1:-1])
        ans, n_ans, ans_label = torch.bucketize(y0, q), 10, "output decile"
    else:
        ans, n_ans, ans_label = y.argmax(-1), cfg.output_size, "network answer"
    return tok, n_tok, tok_label, ans, n_ans, ans_label


def circuit_report(
    source: Listing | Simplified,
    cfg: ModelConfig,
    *,
    n_samples: int = 8192,
    simplify_samples: int | None = None,
    keep: float | None = 0.985,
    max_kl: float | None = 0.05,
    max_tail_kl: float | None = 0.25,
    sigfigs: int | None = 2,
    min_edge: float = 0.01,
    seed: int = 0,
    raw_listing: Listing | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> dict:
    """Simplify `source` (if not already a `Simplified` result), then trace its unit graph,
    node activation profiles, and readout diagnostics."""
    if isinstance(source, Simplified):
        simp = source
        simp_lst = simp.listing
        raw_lst = raw_listing
    else:
        raw_lst = source
        n_cal = default_cal_samples(cfg) if simplify_samples is None else simplify_samples
        x_cal = frame.inputs(cfg, n_cal)
        with torch.enable_grad():
            simp = simplify(
                raw_lst,
                x_cal,
                keep=keep,
                max_kl=max_kl,
                max_tail_kl=max_tail_kl,
                scalar=(cfg.task_type == "scalar"),
                sigfigs=sigfigs,
                dtype=dtype,
                device=device,
            )
        simp_lst = simp.listing

    with torch.no_grad():
        x, _ = sample_batch(
            cfg.task,
            cfg.seq_len,
            n_samples,
            generator=step_generator(seed + 515_151, 0),
            input_range=cfg.input_range,
        )
        dev, dt = resolve_eval_device_dtype(device, dtype, fallback_device=x.device, work_size=x.numel() * simp_lst.d)
        x_dev = x.to(dev) if x.device != dev else x
        ref_logits = (
            interpret(raw_lst, x_dev, dtype=dt, device=dev, logits_only=True).logits
            if raw_lst is not None
            else None
        )
        n_units_raw = simp.report["raw"]["units"] if simp is not None else None
        g, run, prep = unit_graph(
            simp_lst,
            cfg,
            x=x_dev,
            min_edge=min_edge,
            ref_logits=ref_logits,
            n_units_raw=n_units_raw,
            simplify_report=simp.report if simp is not None else None,
            dtype=dt,
            device=dev,
            _return_run=True,
        )
        tok, nt, tl, ans, na, al = node_groups(simp_lst, cfg, x, run=run)
        g["profiles"] = unit_profiles(simp_lst, cfg, x, tok, nt, ans, na, run=run)
        if cfg.input_type != "discrete":
            g["profiles"]["x"] = ("tok", _group_means(x, tok, nt))
        g["tok_label"], g["ans_label"] = tl, al
        g["readout"] = readout_report(simp_lst, cfg, x_dev, tok, nt, run=run, prepared=prep)
        return g


@torch.no_grad()
def readout_report(
    lst: Listing,
    cfg: ModelConfig,
    x: torch.Tensor,
    tok: torch.Tensor,
    n_tok: int,
    *,
    run: Run | None = None,
    prepared: PreparedListing | None = None,
) -> dict:
    """How the readout selects (when last layer is bTGA), and what L0 self-attention does (when L0 is bTGA)."""
    if run is None:
        run = interpret(lst, x, prepared=prepared)
    n, T = cfg.seq_len, cfg.seq_len
    scalar = cfg.task_type == "scalar"
    ref = run.logits[..., 0] if scalar else run.logits.argmax(-1)
    dev = run.logits.device

    def changed(block):
        lg = interpret(lst, x, block=block, prepared=prepared, logits_only=True).logits
        if scalar:
            return ((lg[..., 0] - ref).pow(2).mean().sqrt() / ref.std()).item()
        return (lg.argmax(-1) != ref).float().mean().item()

    out: dict = {"change_metric": "RMSE / sd" if scalar else "answers changed"}
    if cfg.task in POSITION_TASKS and run.layers[-1]["A"] is not None:
        lh = [h for h in range(lst.heads) if lst.layers[-1].ov[h, :, 2].any()]
        A_raw = run.layers[-1]["A"]
        A = (A_raw[:, lh, -1, :n] if lh else A_raw[:, :, -1, :n]).mean(1)
        last = _last(ref, lst)
        out["pointer"] = {
            "attention_on_answer": A.gather(1, last[:, None]).mean().item(),
            "answer_is_most_attended": (A.argmax(-1) == last).float().mean().item(),
        }
    if lst.layers[0].mixer == "btga":
        eye = torch.zeros(T, T, dtype=torch.bool, device=dev)
        eye[torch.arange(n, device=dev), torch.arange(n, device=dev)] = True
        out["self"] = {"block_l0_changed": changed({0: eye})}
    return out
