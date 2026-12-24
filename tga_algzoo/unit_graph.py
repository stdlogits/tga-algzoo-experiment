"""Unit-level circuit graphs for bTGA, Hybrid (bGDN + bTGA), and bGDN, traced on simplified listings.

Uses `neuron-lens`-style single-pass RelP + direct residual push and first-order intra-head
routing attribution (no per-edge path patching), so every active unit and pathway scales cleanly
from tiny AlgZoo organisms to wide models without argmax-margin blindness:

1. **Node importance (`inside`, `relp`):** exact `neuron-lens` RelP attribution (`relp.py`) for
   every active K, Q, bGDN ALPHA/BETA control, OV unit, and SwiGLU MLP unit (`inside` normalized
   per unit role to `[0, 1]`).
2. **Residual read edges (`k`, `q`, `a`, `b`, `v`, `gate`, `up`, `output`):** exact linear
   decomposition of each target read's RelP attribution across upstream residual writers
   (`|push_u * dL/d(pre_read)|`, including causal depthwise convs via `qkv_lin.grad`), normalized
   as each writer's share of the target's incoming residual attribution (`share` in `[0, 1]`).
3. **Bilinear `K -> Q` edges (`side="B"`):** exact RelP attribution through `B_h[i, j]`,
   normalized as each active key's share of `Q h.i`'s bilinear routing score.
4. **Intra-head routing edges (`side="route"`):** first-order `neuron-lens` `feeds_ov` weighted by
   each OV unit's RelP sensitivity `dL/d(ov)` — head-batched exact softmax `q_feeds` on bTGA, and
   head-batched exact state / forward-tangent `Q`, `ALPHA`, and `BETA` routing on bGDN.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from . import frame
from .asm import Listing, PreparedListing, Run, interpret, prepare_listing
from .models import ModelConfig
from .relp import _StreamingTailAgg, _tail_agg, _tail_agg_tensor, relp_trace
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
    M = lst.mlp_dim
    out: list[str] = []
    for li, ly in enumerate(lst.layers):
        H, D = ly.heads, ly.head_dim
        ov_w = ly.ov[:, :, 2].any(axis=-1)       # [H, D]
        head_alive = ov_w.any(axis=-1)           # [H]
        k_any = ly.k.any(axis=-1)                # [H, D]
        q_any = ly.q.any(axis=-1)                # [H, D]
        b_any = ly.B.any(axis=-1)                # [H, D]
        if ly.mixer == "btga":
            k_live_m = k_any
            q_live_m = q_any & b_any & (ly.gamma != 0.0)
            ov_live_m = ov_w
            a_live = b_live = None
        else:
            k_live_m = k_any & ly.k_conv.any(axis=-1)
            q_live_m = q_any & b_any & ly.q_conv.any(axis=-1)
            ov_live_m = ov_w & ly.ov[:, :, 1].any(axis=-1) & ly.v_conv.any(axis=-1)
            a_live = head_alive & ly.a_read.any(axis=-1)
            b_live = head_alive & ly.b_read.any(axis=-1)

        for h in range(H):
            if a_live is not None and a_live[h]:
                out.append(f"L{li} ALPHA {h}")
            if b_live is not None and b_live[h]:
                out.append(f"L{li} BETA {h}")
            kl_h, ql_h, ol_h = k_live_m[h], q_live_m[h], ov_live_m[h]
            for c in range(D):
                if kl_h[c]:
                    out.append(f"L{li} K {h}.{c}")
                if ql_h[c]:
                    out.append(f"L{li} Q {h}.{c}")
                if ol_h[c]:
                    out.append(f"L{li} OV {h}.{c}")
        if M > 0:
            for u in np.flatnonzero(ly.mlp[:, 2].any(axis=-1)).tolist():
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


def _agg_budget_bytes(dev: torch.device) -> int:
    """Per-tile scratch budget in bytes: larger on GPU/MPS, cache-friendly on CPU."""
    return 192 * 1024 * 1024 if dev.type != "cpu" else 48 * 1024 * 1024


def _residual_block_scores_t(
    *,
    emb_cent: list[torch.Tensor],
    emb_raw: list[torch.Tensor],
    unit_cent: torch.Tensor | None,
    unit_raw: torch.Tensor | None,
    unit_W: torch.Tensor | None,
    inv_rms: torch.Tensor,
    W_read: torch.Tensor,
    g_pre: torch.Tensor,
    emb_rw: torch.Tensor | None = None,
    unit_rw: torch.Tensor | None = None,
    signed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact RelP residual push scores on-device from upstream embeddings (`[E, U_tgt]`)
    and rank-1 unit writers (`[U_up, U_tgt]`) into a target read block `[B, T_r, U_tgt]`.

    When `emb_rw` (`[B, T_r, 1]`) or `unit_rw` (`[B, T_r, U_up]`) are supplied (for `block-routing`
    models), multiplies each upstream bank's push by its exact per-position router weight.
    When `signed=True`, also returns `(e_pos, e_neg, u_pos, u_neg)` separating excitatory vs.
    inhibitory traffic across examples without sign cancellation.
    """
    B, T_r, U_tgt = g_pre.shape
    E = len(emb_cent)
    U_up = 0 if unit_W is None else unit_W.shape[0]
    dev = g_pre.device
    acc_dt = torch.float32 if g_pre.dtype in (torch.float16, torch.bfloat16) else g_pre.dtype
    if U_tgt == 0:
        z_e = torch.zeros((E, 0), dtype=acc_dt, device=dev)
        z_u = torch.zeros((U_up, 0), dtype=acc_dt, device=dev)
        return (z_e, z_u, z_e, z_e, z_u, z_u) if signed else (z_e, z_u)

    inv_r = _slice_t(inv_rms, T_r)  # [B, T_r, 1]
    e_inv_r = inv_r if emb_rw is None else (inv_r * _slice_t(emb_rw, T_r))
    u_rw_t = None if unit_rw is None else _slice_t(unit_rw, T_r)
    budget = _agg_budget_bytes(dev)
    elem_bytes = 8 if acc_dt == torch.float64 else 4

    def _compute_subset(
        e_list: list[torch.Tensor],
        u_acts: torch.Tensor | None,
        W_r: torch.Tensor,
        g_p: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        n_t = g_p.shape[2]
        e_scores = torch.zeros((E, n_t), dtype=acc_dt, device=dev)
        e_pos = torch.zeros((E, n_t), dtype=acc_dt, device=dev) if signed else None
        e_neg = torch.zeros((E, n_t), dtype=acc_dt, device=dev) if signed else None
        e_chunk = max(1, min(B, budget // max(1, T_r * n_t * elem_bytes)))
        for ei, ew in enumerate(e_list):
            ew_t = _slice_t(ew, T_r)
            if e_chunk >= B:
                flow = (ew_t @ W_r.T) * e_inv_r * g_p
                e_scores[ei] = _tail_agg_tensor(flow.abs().sum(dim=1))
                if signed and e_pos is not None and e_neg is not None:
                    e_pos[ei] = _tail_agg_tensor(flow.clamp_min(0).sum(dim=1))
                    e_neg[ei] = _tail_agg_tensor((-flow).clamp_min(0).sum(dim=1))
            else:
                agg_e = _StreamingTailAgg(B)
                agg_ep = _StreamingTailAgg(B) if signed else None
                agg_en = _StreamingTailAgg(B) if signed else None
                for s0 in range(0, B, e_chunk):
                    s1 = min(B, s0 + e_chunk)
                    flow = (ew_t[s0:s1] @ W_r.T) * e_inv_r[s0:s1] * g_p[s0:s1]
                    agg_e.update(flow.abs().sum(dim=1))
                    if agg_ep is not None and agg_en is not None:
                        agg_ep.update(flow.clamp_min(0).sum(dim=1))
                        agg_en.update((-flow).clamp_min(0).sum(dim=1))
                e_scores[ei] = agg_e.finalize_tensor()
                if e_pos is not None and e_neg is not None and agg_ep is not None and agg_en is not None:
                    e_pos[ei] = agg_ep.finalize_tensor()
                    e_neg[ei] = agg_en.finalize_tensor()

        u_scores = torch.zeros((U_up, n_t), dtype=acc_dt, device=dev)
        u_pos = torch.zeros((U_up, n_t), dtype=acc_dt, device=dev) if signed else None
        u_neg = torch.zeros((U_up, n_t), dtype=acc_dt, device=dev) if signed else None
        if U_up > 0 and u_acts is not None and unit_W is not None:
            W_dot_s = unit_W @ W_r.T
            W_dot = W_dot_s.abs()
            ua_t = _slice_t(u_acts, T_r)
            if u_rw_t is not None:
                ua_t = ua_t * u_rw_t
            A_sgn = ua_t * inv_r          # [B, T_r, U_up]
            A_abs = A_sgn.abs()
            G_abs = g_p.abs()             # [B, T_r, n_t]
            is_cpu = dev.type == "cpu"

            # Tile over (U_up, n_t) keeping all B examples together so topk runs once per pair.
            max_pairs = max(1, budget // max(1, B * elem_bytes))
            up_tile = min(U_up, max(1, max_pairs))
            for u0 in range(0, U_up, up_tile):
                u1 = min(U_up, u0 + up_tile)
                u_sz = u1 - u0
                A_sub = A_abs[:, :, u0:u1]
                col_tile = max(1, min(n_t, max_pairs // u_sz))
                A_sub_t = A_sub.transpose(1, 2) if T_r > 1 else None
                A_sub_0 = A_sub[:, 0, :, None] if T_r == 1 else None
                A_sgn_sub = A_sgn[:, :, u0:u1] if signed else None
                A_sgn_t = A_sgn_sub.transpose(1, 2) if (signed and A_sgn_sub is not None and T_r > 1) else None
                A_sgn_0 = A_sgn_sub[:, 0, :, None] if (signed and A_sgn_sub is not None and T_r == 1) else None

                for j0 in range(0, n_t, col_tile):
                    j1 = min(n_t, j0 + col_tile)
                    j_sz = j1 - j0
                    W_sub = W_dot[u0:u1, j0:j1]
                    if T_r == 1:
                        assert A_sub_0 is not None
                        pb = A_sub_0 * G_abs[:, 0, None, j0:j1]
                    else:
                        assert A_sub_t is not None
                        pb = torch.bmm(A_sub_t, G_abs[:, :, j0:j1])

                    if is_cpu:
                        nz_mask = W_sub > 0
                        nz_count = int(nz_mask.sum().item())
                        if nz_count == 0:
                            continue
                        if nz_count * 2 < u_sz * j_sz:
                            nz_flat = nz_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
                            nz_vals = _tail_agg_tensor(pb.reshape(B, u_sz * j_sz).index_select(1, nz_flat))
                            tile_out = torch.zeros(u_sz * j_sz, dtype=acc_dt, device=dev)
                            tile_out[nz_flat] = nz_vals
                            u_scores[u0:u1, j0:j1] = tile_out.view(u_sz, j_sz) * W_sub.to(acc_dt)
                        else:
                            u_scores[u0:u1, j0:j1] = _tail_agg_tensor(pb) * W_sub.to(acc_dt)
                    else:
                        u_scores[u0:u1, j0:j1] = _tail_agg_tensor(pb) * W_sub.to(acc_dt)

                    if signed and u_pos is not None and u_neg is not None:
                        if T_r == 1:
                            assert A_sgn_0 is not None
                            pb_s = A_sgn_0 * g_p[:, 0, None, j0:j1]
                        else:
                            assert A_sgn_t is not None
                            pb_s = torch.bmm(A_sgn_t, g_p[:, :, j0:j1])
                        flow_s = pb_s.to(acc_dt) * W_dot_s[u0:u1, j0:j1].to(acc_dt).unsqueeze(0)
                        u_pos[u0:u1, j0:j1] = _tail_agg_tensor(flow_s.clamp_min(0))
                        u_neg[u0:u1, j0:j1] = _tail_agg_tensor((-flow_s).clamp_min(0))
        return e_scores, u_scores, e_pos, e_neg, u_pos, u_neg

    e_sc, u_sc, e_pos, e_neg, u_pos, u_neg = _compute_subset(emb_cent, unit_cent, W_read, g_pre)

    # Constant-read fallback (e.g. key-only bTGA query reading a constant anchor slot of pos)
    tot_j = e_sc.sum(dim=0) + (u_sc.sum(dim=0) if U_up > 0 else 0)
    g_max = g_pre.abs().amax(dim=(0, 1))
    zmask = (tot_j <= 1e-12) & (g_max > 1e-9)
    if bool(zmask.any().item()):
        z_idx = zmask.nonzero(as_tuple=False).squeeze(-1)
        e_raw_sc, u_raw_sc, er_p, er_n, ur_p, ur_n = _compute_subset(
            emb_raw, unit_raw, W_read.index_select(0, z_idx), g_pre.index_select(2, z_idx)
        )
        e_sc[:, z_idx] = e_raw_sc
        if U_up > 0:
            u_sc[:, z_idx] = u_raw_sc
        if signed and e_pos is not None and e_neg is not None and er_p is not None and er_n is not None:
            e_pos[:, z_idx] = er_p
            e_neg[:, z_idx] = er_n
            if U_up > 0 and u_pos is not None and u_neg is not None and ur_p is not None and ur_n is not None:
                u_pos[:, z_idx] = ur_p
                u_neg[:, z_idx] = ur_n

    if signed:
        assert e_pos is not None and e_neg is not None and u_pos is not None and u_neg is not None
        return e_sc, u_sc, e_pos, e_neg, u_pos, u_neg
    return e_sc, u_sc


def _btga_route_scores_layer(
    lt: dict,
    q_union: list[int],
    ov_union: list[int],
) -> np.ndarray:
    """Head-batched exact `neuron-lens` `q_feeds` weighted by RelP `ov_grad` across all live heads
    of a bTGA layer: returns `[Hl, len(q_union), len(ov_union)]` via BLAS `bmm`."""
    nQ, nO = len(q_union), len(ov_union)
    Hl = len(lt["lh"])
    if Hl == 0 or nQ == 0 or nO == 0:
        return np.zeros((Hl, nQ, nO), dtype=np.float64)

    A = lt["A"]                             # [B, Hl, Tq, T]
    q = lt["q"][:, :, :, q_union]           # [B, Tq, Hl, nQ]
    k = lt["k"]                             # [B, T, Hl, D]
    v = lt["v"][:, :, :, ov_union]          # [B, T, Hl, nO]
    o = lt["o"][:, :, :, ov_union]          # [B, Tq, Hl, nO]
    sg = lt["sig_g"][:, :, :, ov_union]     # [B, Tq, Hl, nO]
    go = lt["ov_grad"][:, :, :, ov_union]   # [B, Tq, Hl, nO]
    B_qT = lt["B_mat"][:, q_union, :].transpose(1, 2).contiguous()  # [Hl, D, nQ]

    B, _, Tq, T = A.shape
    D = k.shape[-1]
    inv_sqrt_d = 1.0 / math.sqrt(D)
    dev = A.device
    elem_bytes = 8 if A.dtype == torch.float64 else 4
    per_ex = max(1, Hl * max(T, Tq) * nQ * nO * elem_bytes)
    chunk_size = max(1, min(B, _agg_budget_bytes(dev) // per_ex))

    def _chunk_pb(s0: int, s1: int) -> torch.Tensor:
        bs = s1 - s0
        bsH = bs * Hl
        k_bh = k[s0:s1].transpose(1, 2)
        kap = torch.matmul(k_bh, B_qT.unsqueeze(0)) * inv_sqrt_d
        v_bh = v[s0:s1].transpose(1, 2)
        A_flat = A[s0:s1].reshape(bsH, Tq, T)

        kap_v = (kap.unsqueeze(-1) * v_bh.unsqueeze(-2)).reshape(bsH, T, nQ * nO)
        av = torch.bmm(A_flat, kap_v).view(bs, Hl, Tq, nQ, nO)
        ak = torch.bmm(A_flat, kap.reshape(bsH, T, nQ)).view(bs, Hl, Tq, nQ)

        o_bh = o[s0:s1].transpose(1, 2).unsqueeze(-2)
        df = av - ak.unsqueeze(-1) * o_bh
        w_ov = (sg[s0:s1] * go[s0:s1]).transpose(1, 2).unsqueeze(-2)
        q_bh = q[s0:s1].transpose(1, 2).unsqueeze(-1)
        return (q_bh * df * w_ov).abs().sum(dim=2)

    if chunk_size >= B:
        return _tail_agg(_chunk_pb(0, B))

    agg = _StreamingTailAgg(B)
    for s0 in range(0, B, chunk_size):
        agg.update(_chunk_pb(s0, min(B, s0 + chunk_size)))
    return agg.finalize()


def _bgdn_route_scores_layer(
    lt: dict,
    q_union: list[int],
    ov_union: list[int],
    *,
    need_alpha: bool,
    need_beta: bool,
    unrouted_k_per_hl: list[list[int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Head-batched exact first-order bGDN intra-head routing across all live heads `Hl`:
    - `q_sc`: `[Hl, len(q_union), len(ov_union)]` via exact `q_i * (B_h[i] @ S_t)`
    - `a_sc`: `[Hl, len(ov_union)]` via exact forward tangent `dS / d(alpha)`
    - `b_sc`: `[Hl, len(ov_union)]` via exact forward tangent `dS / d(beta)`
    - `k_scs`: per-head `[len(unrouted_k), len(ov_union)]` (only when a live K has no K->Q edge)
    """
    Hl = len(lt["lh"])
    nQ, nO = len(q_union), len(ov_union)
    if Hl == 0 or nO == 0:
        return (
            np.zeros((Hl, nQ, 0), dtype=np.float64),
            np.zeros((Hl, 0), dtype=np.float64),
            np.zeros((Hl, 0), dtype=np.float64),
            [np.zeros((len(uk), 0), dtype=np.float64) for uk in unrouted_k_per_hl],
        )

    q_all = lt["q"]                              # [B, Tq, Hl, D]
    k_all = lt["k"]                              # [B, T, Hl, D]
    v_ov = lt["v_act"][:, :, :, ov_union]        # [B, T, Hl, nO] — columns of S are independent!
    a_all = lt["alpha"]                          # [B, T, Hl]
    b_all = lt["beta"]                           # [B, T, Hl]
    inv_rms_o = lt["inv_rms_o"]                  # [B, Tq, Hl, 1]
    sg_ov = lt["sig_g"][:, :, :, ov_union]       # [B, Tq, Hl, nO]
    go_ov = lt["ov_grad"][:, :, :, ov_union]     # [B, Tq, Hl, nO]
    B_mat = lt["B_mat"]                          # [Hl, D, D]
    is_last_only = bool(lt["is_last_only"])

    B, T, _, D = k_all.shape
    dev = k_all.device
    work_dt = torch.float32 if k_all.dtype in (torch.float16, torch.bfloat16) else k_all.dtype
    inv_sqrt_d = 1.0 / math.sqrt(D)

    da_all = (a_all - a_all.mean(dim=(0, 1), keepdim=True)).to(work_dt) if need_alpha else None
    db_all = (b_all - b_all.mean(dim=(0, 1), keepdim=True)).to(work_dt) if need_beta else None
    B_q = B_mat[:, q_union, :].to(work_dt).contiguous() if nQ else None  # [Hl, nQ, D]
    B_full = B_mat.to(work_dt).contiguous()                               # [Hl, D, D]
    has_unrouted = any(unrouted_k_per_hl)
    # Full-batch centered unrouted K deltas (computed across all B before chunking for exact parity)
    dk_full: dict[int, torch.Tensor] = {}
    uk_idx_t: dict[int, torch.Tensor] = {}
    uk_range_t: dict[int, torch.Tensor] = {}
    if has_unrouted:
        for hi, uk in enumerate(unrouted_k_per_hl):
            if uk:
                kh_u = k_all[:, :, hi, uk].to(work_dt)
                dk_full[hi] = kh_u - kh_u.mean(dim=0, keepdim=True)
                uk_idx_t[hi] = torch.tensor(uk, dtype=torch.long, device=dev)
                uk_range_t[hi] = torch.arange(len(uk), dtype=torch.long, device=dev)

    b_is_eye = (
        B_q is not None
        and torch.equal(
            B_q,
            torch.eye(D, dtype=work_dt, device=dev)[q_union].unsqueeze(0).expand(Hl, nQ, D),
        )
    )

    # Stack [S, (dS_a), (dS_b)] along the independent column axis so one bmm updates all of them.
    n_blocks = 1 + int(need_alpha) + int(need_beta)
    a_off = nO
    b_off = nO * (1 + int(need_alpha))
    tot_cols = n_blocks * nO
    elem_bytes = 8 if work_dt == torch.float64 else 4
    unr_cols = sum(len(uk) for uk in unrouted_k_per_hl) * nO
    per_ex = max(1, (Hl * D * tot_cols + D * unr_cols + Hl * nQ * nO) * elem_bytes)
    chunk_size = max(1, min(B, _agg_budget_bytes(dev) // per_ex))
    single_chunk = chunk_size >= B

    agg_q = None if (single_chunk or not nQ) else _StreamingTailAgg(B)
    agg_a = None if (single_chunk or not need_alpha) else _StreamingTailAgg(B)
    agg_b = None if (single_chunk or not need_beta) else _StreamingTailAgg(B)
    agg_k_per_hl = [
        None if (single_chunk or not uk) else _StreamingTailAgg(B) for uk in unrouted_k_per_hl
    ]

    q_t_res: torch.Tensor | None = None
    a_t_res: torch.Tensor | None = None
    b_t_res: torch.Tensor | None = None
    k_t_res: dict[int, torch.Tensor] = {}

    for s0 in range(0, B, chunk_size):
        s1 = min(B, s0 + chunk_size)
        bs = s1 - s0
        bsH = bs * Hl

        kw = k_all[s0:s1].transpose(1, 2).to(work_dt).reshape(bsH, T, D)
        vw = v_ov[s0:s1].transpose(1, 2).to(work_dt).reshape(bsH, T, nO)
        aw = a_all[s0:s1].transpose(1, 2).to(work_dt).reshape(bsH, T)
        bw = b_all[s0:s1].transpose(1, 2).to(work_dt).reshape(bsH, T)
        qw = q_all[s0:s1].transpose(1, 2).to(work_dt)   # [bs, Hl, Tq, D]
        scale_ov = (
            (inv_rms_o[s0:s1].to(work_dt) * sg_ov[s0:s1].to(work_dt) * go_ov[s0:s1].to(work_dt))
            .transpose(1, 2)
            * inv_sqrt_d
        )  # [bs, Hl, Tq, nO]

        ks_t = kw.unbind(1)
        vs_t = vw.unbind(1)
        as_t = aw.unbind(1)
        bs_t = bw.unbind(1)
        das_t = da_all[s0:s1].transpose(1, 2).reshape(bsH, T).unbind(1) if (need_alpha and da_all is not None) else None
        dbs_t = db_all[s0:s1].transpose(1, 2).reshape(bsH, T).unbind(1) if (need_beta and db_all is not None) else None
        qr_all = (
            torch.matmul(qw, B_full.unsqueeze(0)) if (need_alpha or need_beta or has_unrouted) else None
        )
        q_sel = qw[:, :, :, q_union] if nQ else None  # [bs, Hl, Tq, nQ]

        M = kw.new_zeros(bsH, D, tot_cols)
        acc_q = kw.new_zeros(bs, Hl, nQ, nO) if nQ else None
        acc_a = kw.new_zeros(bs, Hl, nO) if need_alpha else None
        acc_b = kw.new_zeros(bs, Hl, nO) if need_beta else None

        # Pack all unrouted K state tangents per head into one [bs, D, nK * nO] matrix
        dS_k_mat: dict[int, torch.Tensor] = {}
        dk_t_steps: dict[int, tuple[torch.Tensor, ...]] = {}
        acc_k_map: dict[int, torch.Tensor] = {}
        if has_unrouted:
            for hi, dk_hi in dk_full.items():
                nK = len(unrouted_k_per_hl[hi])
                dk_t_steps[hi] = dk_hi[s0:s1].unbind(1)  # T tuples of [bs, nK]
                dS_k_mat[hi] = kw.new_zeros(bs, D, nK * nO)
                acc_k_map[hi] = kw.new_zeros(bs, nK, nO)

        for t in range(T):
            kt = ks_t[t]
            vt = vs_t[t]
            at = as_t[t].view(bsH, 1, 1)
            bt = bs_t[t].view(bsH, 1, 1)
            kt_col = kt.unsqueeze(2)
            kt_row = kt.unsqueeze(1)

            # In-place decay + alpha tangent injection (no S_prev clone, no M_dec allocation)
            if need_alpha and das_t is not None:
                da_t = das_t[t].view(bsH, 1, 1)
                M[:, :, a_off : a_off + nO].mul_(at).addcmul_(M[:, :, :nO], da_t)
                M[:, :, :nO].mul_(at)
                if need_beta:
                    M[:, :, b_off : b_off + nO].mul_(at)
            else:
                M.mul_(at)

            # Single k^T @ M and single fused in-place outer-product update M += kt @ delta_row
            kM = torch.bmm(kt_row, M)  # [bsH, 1, tot_cols]
            res = vt.unsqueeze(1) - kM[:, :, :nO]
            if has_unrouted:
                # Snapshot S_dec before in-place M update for unrouted K correction
                S_dec_v = M[:, :, :nO].view(bs, Hl, D, nO)
                res_v = res.view(bs, Hl, nO)
                kt_v = kt.view(bs, Hl, D)
                at_v = as_t[t].view(bs, Hl)
                bt_v = bs_t[t].view(bs, Hl)
                for hi, dsk_mat in dS_k_mat.items():
                    nK = len(unrouted_k_per_hl[hi])
                    kt_h = kt_v[:, hi]
                    at_h = at_v[:, hi].view(bs, 1, 1)
                    bt_h = bt_v[:, hi]
                    bkt_h = bt_h.view(bs, 1, 1) * kt_h.unsqueeze(2)
                    dsk_mat.mul_(at_h)
                    kdsk = torch.bmm(kt_h.unsqueeze(1), dsk_mat)  # [bs, 1, nK * nO]
                    dk_t = dk_t_steps[hi][t]                      # [bs, nK]
                    # Combine Householder -(bkt @ (kt^T dS_k)) and -(bkt @ (dk_j * S_dec[j]))
                    s_uk = S_dec_v[:, hi, uk_idx_t[hi], :]        # [bs, nK, nO]
                    kdsk.add_((dk_t.unsqueeze(-1) * s_uk).reshape(bs, 1, nK * nO))
                    dsk_mat.baddbmm_(bkt_h, kdsk, beta=1.0, alpha=-1.0)
                    # Direct row injection: dS_k[idx, j, :] += (bt_h * dk_j) * res_h
                    inj = (bt_h.unsqueeze(-1) * dk_t).unsqueeze(-1) * res_v[:, hi].unsqueeze(1)
                    dsk_mat.view(bs, D, nK, nO)[:, uk_idx_t[hi], uk_range_t[hi], :] += inj

            delta_row = -bt * kM
            delta_row[:, :, :nO] = bt * res
            if need_beta and dbs_t is not None:
                delta_row[:, :, b_off : b_off + nO].add_(dbs_t[t].view(bsH, 1, 1) * res)
            M.baddbmm_(kt_col, delta_row)

            if is_last_only and t < T - 1:
                continue
            tq = 0 if is_last_only else t
            w_ov = scale_ov[:, :, tq, :]  # [bs, Hl, nO]

            if nQ and q_sel is not None and acc_q is not None:
                S_view = M[:, :, :nO].view(bs, Hl, D, nO)
                if b_is_eye:
                    BS_ov = S_view[:, :, q_union, :]
                else:
                    assert B_q is not None
                    S_hl = S_view.permute(1, 2, 0, 3).reshape(Hl, D, bs * nO)
                    BS_ov = torch.bmm(B_q, S_hl).view(Hl, nQ, bs, nO).permute(2, 0, 1, 3)
                acc_q.add_((q_sel[:, :, tq, :].unsqueeze(-1) * BS_ov * w_ov.unsqueeze(2)).abs())

            if (need_alpha or need_beta) and qr_all is not None:
                qr_flat = qr_all[:, :, tq, :].reshape(bsH, 1, D)
                if need_alpha and need_beta and acc_a is not None and acc_b is not None:
                    o_ab = torch.bmm(qr_flat, M[:, :, a_off:]).view(bs, Hl, 2, nO)
                    acc_a.add_((o_ab[:, :, 0] * w_ov).abs())
                    acc_b.add_((o_ab[:, :, 1] * w_ov).abs())
                elif need_alpha and acc_a is not None:
                    oa = torch.bmm(qr_flat, M[:, :, a_off : a_off + nO]).view(bs, Hl, nO)
                    acc_a.add_((oa * w_ov).abs())
                elif acc_b is not None:
                    ob = torch.bmm(qr_flat, M[:, :, b_off : b_off + nO]).view(bs, Hl, nO)
                    acc_b.add_((ob * w_ov).abs())

            if has_unrouted and qr_all is not None:
                for hi, dsk_mat in dS_k_mat.items():
                    nK = len(unrouted_k_per_hl[hi])
                    qr_h = qr_all[:, hi, tq, :].unsqueeze(1)  # [bs, 1, D]
                    ok = torch.bmm(qr_h, dsk_mat).view(bs, nK, nO)
                    acc_k_map[hi].add_((ok * w_ov[:, hi].unsqueeze(1)).abs())

        if single_chunk:
            if acc_q is not None:
                q_t_res = _tail_agg_tensor(acc_q)
            if acc_a is not None:
                a_t_res = _tail_agg_tensor(acc_a)
            if acc_b is not None:
                b_t_res = _tail_agg_tensor(acc_b)
            for hi, ak_t in acc_k_map.items():
                k_t_res[hi] = _tail_agg_tensor(ak_t)
        else:
            if agg_q is not None and acc_q is not None:
                agg_q.update(acc_q)
            if agg_a is not None and acc_a is not None:
                agg_a.update(acc_a)
            if agg_b is not None and acc_b is not None:
                agg_b.update(acc_b)
            for hi in acc_k_map:
                ak = agg_k_per_hl[hi]
                if ak is not None:
                    ak.update(acc_k_map[hi])

    if not single_chunk:
        if agg_q is not None:
            q_t_res = agg_q.finalize_tensor()
        if agg_a is not None:
            a_t_res = agg_a.finalize_tensor()
        if agg_b is not None:
            b_t_res = agg_b.finalize_tensor()
        for hi, ak in enumerate(agg_k_per_hl):
            if ak is not None:
                k_t_res[hi] = ak.finalize_tensor()

    # Pack all on-device route score tensors into ONE GPU->CPU transfer
    parts: list[tuple[str, int, torch.Tensor, tuple[int, ...]]] = []
    if q_t_res is not None:
        parts.append(("q", -1, q_t_res.reshape(-1), (Hl, nQ, nO)))
    if a_t_res is not None:
        parts.append(("a", -1, a_t_res.reshape(-1), (Hl, nO)))
    if b_t_res is not None:
        parts.append(("b", -1, b_t_res.reshape(-1), (Hl, nO)))
    for hi, kt_r in k_t_res.items():
        parts.append(("k", hi, kt_r.reshape(-1), (len(unrouted_k_per_hl[hi]), nO)))

    q_sc = np.zeros((Hl, nQ, nO), dtype=np.float64)
    a_sc = np.zeros((Hl, nO), dtype=np.float64)
    b_sc = np.zeros((Hl, nO), dtype=np.float64)
    k_scs = [np.zeros((len(uk), nO), dtype=np.float64) for uk in unrouted_k_per_hl]

    if parts:
        flat_cpu = torch.cat([p[2] for p in parts], dim=0).cpu().to(torch.float64).numpy()
        off = 0
        for kind, hi, t_part, shape in parts:
            sz = t_part.numel()
            arr = flat_cpu[off : off + sz].reshape(shape)
            off += sz
            if kind == "q":
                q_sc = arr
            elif kind == "a":
                a_sc = arr
            elif kind == "b":
                b_sc = arr
            else:
                k_scs[hi] = arr
    return q_sc, a_sc, b_sc, k_scs


def trace_listing(
    lst: Listing,
    x: torch.Tensor,
    *,
    scalar: bool = False,
    min_edge: float = 0.01,
    unit_budget: dict[str, int] | None = None,
    include_units: set[str] | None = None,
    pos_mask: torch.Tensor | None = None,
    ref_logits: torch.Tensor | None = None,
    n_units_raw: int | None = None,
    simplify_report: dict | None = None,
    task: str = "",
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    return_trace: bool = False,
    return_scores: bool = False,
    signed: bool = False,
    target_tokens: tuple[int, int] | int | None = None,
    target_site: tuple[int, int, torch.Tensor] | None = None,
):
    """Trace RelP nodes and real causal edges (`k/q/a/b/v/gate/up/output`, bilinear `K -> Q`,
    and intra-head `Q/ALPHA/BETA -> OV` routing) directly on any `Listing` — including
    heterogeneous `(H_l, D_l)`, `block-routing` banked depth residuals, signed traffic splits,
    and single-prompt (`B == 1`) / siphonophore zooid tracing."""
    dev, dt = resolve_eval_device_dtype(device, dtype, fallback_device=x.device, work_size=x.numel() * lst.d)
    x_dev = x.to(dev) if x.device != dev else x
    pm_dev = None if pos_mask is None else pos_mask.to(dev)
    single_prompt = int(x_dev.shape[0]) == 1

    with torch.enable_grad():
        scores, trace = relp_trace(
            lst, x_dev, scalar=scalar, dtype=dt, device=dev, pos_mask=pm_dev,
            target_tokens=target_tokens, target_site=target_site,
        )

    logits = trace["logits"]
    ref_src = logits if ref_logits is None else ref_logits.to(device=dev, dtype=dt)
    ref = ref_src[..., 0] if scalar else ref_src.argmax(-1)
    ref_sd = ref.std().clamp_min(1e-8) if scalar else None
    if scalar:
        circuit = float(1.0 - ((logits[..., 0] - ref).pow(2).mean().sqrt() / ref_sd).item())
    else:
        circuit = float((logits.argmax(-1) == ref).float().mean().item())

    d = lst.d
    L, M = lst.n_layers, lst.mlp_dim
    use_br = lst.routing_block_size > 0
    K_br = lst.routing_block_size
    T_ = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)

    all_active = active_units(lst)
    raw_relp_all = {u: _unit_relp_score(scores, u) for u in all_active}
    if unit_budget is not None:
        inc = include_units or set()
        by_kind: dict[str, list[str]] = {}
        for u in all_active:
            by_kind.setdefault(unit_kind(u)[0], []).append(u)
        sel: set[str] = set(inc) & set(all_active)
        for kind, units in by_kind.items():
            cap = unit_budget.get(kind)
            if cap is None or len(units) <= cap:
                sel.update(units)
            else:
                units_sorted = sorted(units, key=lambda u: -raw_relp_all[u])
                sel.update(units_sorted[:cap])
        kept = [u for u in all_active if u in sel]
    else:
        kept = all_active
    kept_set = set(kept)
    raw_relp = {u: raw_relp_all[u] for u in kept}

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

    # Build upstream embedding sources (bank 0 under block-routing)
    emb_names: list[str] = []
    emb_cent: list[torch.Tensor] = []
    emb_raw: list[torch.Tensor] = []
    for s in ("x", "token", "pos"):
        if s in trace["emb_writes"]:
            w = trace["emb_writes"][s]
            emb_names.append(s)
            emb_raw.append(w)
            if single_prompt:
                emb_cent.append(w)
            elif s == "pos":
                emb_cent.append(w - w.mean(dim=1, keepdim=True))
            else:
                emb_cent.append(w - w.mean(dim=0, keepdim=True))

    # Accumulated upstream rank-1 unit writers (grows layer by layer)
    up_names: list[str] = []
    up_banks: list[int] = []
    up_raw_list: list[torch.Tensor] = []
    up_cent_list: list[torch.Tensor] = []
    up_W_list: list[torch.Tensor] = []

    def _up_tensors(target_T: int) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if not up_names:
            return None, None, None
        return (
            torch.cat([_slice_t(a, target_T) for a in up_cent_list], dim=-1),
            torch.cat([_slice_t(a, target_T) for a in up_raw_list], dim=-1),
            torch.cat(up_W_list, dim=0),
        )

    def _bank_rw_for(
        rw: torch.Tensor | None,
        dst_bank: int | None,
        n_up: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Map per-source router weights `[N_src, B, T]` to `(emb_rw [B, T, 1], unit_rw [B, T, n_up])`."""
        if not use_br or rw is None:
            return None, None
        emb_rw = rw[0].unsqueeze(-1)
        if n_up == 0:
            return emb_rw, None
        n_src = rw.shape[0]
        slots = [
            (n_src - 1) if (dst_bank is not None and b == dst_bank) else min(b, n_src - 1)
            for b in up_banks[:n_up]
        ]
        idx_t = torch.tensor(slots, dtype=torch.long, device=rw.device)
        unit_rw = rw.index_select(0, idx_t).permute(1, 2, 0).contiguous()
        return emb_rw, unit_rw

    def _emit_normalized_residual(
        targets: list[tuple[str, str]],
        e_sc: torch.Tensor,
        u_sc: torch.Tensor,
        u_names_snap: list[str],
        e_pos: torch.Tensor | None = None,
        e_neg: torch.Tensor | None = None,
        u_pos: torch.Tensor | None = None,
        u_neg: torch.Tensor | None = None,
    ) -> None:
        if not targets:
            return
        tgt_id_map: dict[str, int] = {}
        col_to_tgt: list[int] = []
        for tname, _ in targets:
            tid = tgt_id_map.get(tname)
            if tid is None:
                tid = len(tgt_id_map)
                tgt_id_map[tname] = tid
            col_to_tgt.append(tid)
        n_tgts = len(tgt_id_map)
        c2t = torch.tensor(col_to_tgt, dtype=torch.long, device=dev)
        acc_dt = e_sc.dtype

        col_tot = e_sc.sum(dim=0)
        if u_sc.shape[0] > 0:
            col_tot = col_tot + u_sc.sum(dim=0)
        tgt_tot = torch.zeros(n_tgts, dtype=acc_dt, device=dev).index_add_(0, c2t, col_tot)
        denom = tgt_tot.index_select(0, c2t)  # [U_tgt]
        valid_col = denom > 0
        inv_denom = torch.where(valid_col, 1.0 / denom.clamp_min(1e-30), torch.zeros_like(denom))

        # Sparse threshold filtering on-device so only surviving edges cross device->host.
        e_sh = e_sc * inv_denom.unsqueeze(0)
        e_mask = (e_sc > 0) & (e_sh >= min_edge)
        ei_t, ej_t = e_mask.nonzero(as_tuple=True)
        e_vals_t = e_sc[ei_t, ej_t]
        e_shs_t = e_sh[ei_t, ej_t]

        if u_sc.shape[0] > 0:
            u_sh = u_sc * inv_denom.unsqueeze(0)
            u_mask = (u_sc > 0) & (u_sh >= min_edge)
            ui_t, uj_t = u_mask.nonzero(as_tuple=True)
            u_vals_t = u_sc[ui_t, uj_t]
            u_shs_t = u_sh[ui_t, uj_t]
        else:
            ui_t = uj_t = torch.empty(0, dtype=torch.long, device=dev)
            u_vals_t = u_shs_t = torch.empty(0, dtype=acc_dt, device=dev)

        # Single batched GPU->CPU transfer for all surviving sparse edges of this block
        n_e = int(ei_t.shape[0])
        n_u = int(ui_t.shape[0])
        if n_e + n_u == 0:
            return
        idx_cpu = torch.cat((ei_t, ej_t, ui_t, uj_t), dim=0).cpu().tolist()
        val_parts = [e_vals_t, e_shs_t, u_vals_t, u_shs_t]
        has_sgn = signed and (e_pos is not None) and (e_neg is not None) and (u_pos is not None) and (u_neg is not None)
        if has_sgn:
            assert e_pos is not None and e_neg is not None and u_pos is not None and u_neg is not None
            val_parts.extend([
                e_pos[ei_t, ej_t], e_neg[ei_t, ej_t],
                u_pos[ui_t, uj_t] if n_u > 0 else torch.empty(0, dtype=acc_dt, device=dev),
                u_neg[ui_t, uj_t] if n_u > 0 else torch.empty(0, dtype=acc_dt, device=dev),
            ])
        val_cpu = torch.cat(val_parts, dim=0).cpu().to(torch.float64).tolist()

        ei_l = idx_cpu[:n_e]
        ej_l = idx_cpu[n_e : 2 * n_e]
        ui_l = idx_cpu[2 * n_e : 2 * n_e + n_u]
        uj_l = idx_cpu[2 * n_e + n_u :]

        off = 0
        ev_l = val_cpu[off : off + n_e]; off += n_e
        es_l = val_cpu[off : off + n_e]; off += n_e
        uv_l = val_cpu[off : off + n_u]; off += n_u
        us_l = val_cpu[off : off + n_u]; off += n_u
        if has_sgn:
            ep_l = val_cpu[off : off + n_e]; off += n_e
            en_l = val_cpu[off : off + n_e]; off += n_e
            up_l = val_cpu[off : off + n_u]; off += n_u
            un_l = val_cpu[off : off + n_u]; off += n_u
        else:
            ep_l = en_l = [0.0] * n_e
            up_l = un_l = [0.0] * n_u

        for ei_i, ej_i, val, sh, pv, nv in zip(ei_l, ej_l, ev_l, es_l, ep_l, en_l):
            tname, side = targets[ej_i]
            rec = {
                "source": emb_names[ei_i],
                "target": tname,
                "side": side,
                "share": sh,
                "score": val,
                "drop": sh,
            }
            if has_sgn:
                tot_s = pv + nv
                rec["pos_frac"] = round(pv / tot_s, 4) if tot_s > 1e-12 else 0.5
                rec["sign"] = round((pv - nv) / tot_s, 4) if tot_s > 1e-12 else 0.0
            edges.append(rec)
        for ui_i, uj_i, val, sh, pv, nv in zip(ui_l, uj_l, uv_l, us_l, up_l, un_l):
            tname, side = targets[uj_i]
            rec = {
                "source": u_names_snap[ui_i],
                "target": tname,
                "side": side,
                "share": sh,
                "score": val,
                "drop": sh,
            }
            if has_sgn:
                tot_s = pv + nv
                rec["pos_frac"] = round(pv / tot_s, 4) if tot_s > 1e-12 else 0.5
                rec["sign"] = round((pv - nv) / tot_s, 4) if tot_s > 1e-12 else 0.0
            edges.append(rec)

    edges: list[dict] = []

    with torch.no_grad():
        for l, ly in enumerate(lst.layers):
            dh_l = ly.head_dim
            lt = trace["layers"][l]
            lh: list[int] = lt["lh"]
            l_bank = (1 + (l // K_br)) if use_br else 0

            # 1a. Mixer residual read edges (k, q, v, gate, plus a/b on bGDN)
            if lh:
                inv_rms_a = lt["inv_rms_attn"]
                T_full = inv_rms_a.shape[1]
                T_q = lt["g_g_pre"].shape[1]
                u_names_snap = list(up_names)
                emb_rw_a, unit_rw_a = _bank_rw_for(lt.get("attn_rw"), l_bank, len(u_names_snap))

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
                    for c in range(dh_l):
                        col = hl_pos * dh_l + c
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

                combined_meta: list[tuple[str, str]] = []
                e_parts: list[torch.Tensor] = []
                u_parts: list[torch.Tensor] = []
                ep_parts: list[torch.Tensor] = []
                en_parts: list[torch.Tensor] = []
                up_parts: list[torch.Tensor] = []
                un_parts: list[torch.Tensor] = []
                for meta, w_list, g_list in ((full_meta, full_W, full_g), (q_meta, q_W, q_g)):
                    if not meta:
                        continue
                    g_cat = torch.cat(g_list, dim=-1)
                    u_cent, u_raw, u_W = _up_tensors(g_cat.shape[1])
                    res_b = _residual_block_scores_t(
                        emb_cent=emb_cent,
                        emb_raw=emb_raw,
                        unit_cent=u_cent,
                        unit_raw=u_raw,
                        unit_W=u_W,
                        inv_rms=inv_rms_a,
                        W_read=T_(np.stack(w_list, axis=0)),
                        g_pre=g_cat,
                        emb_rw=emb_rw_a,
                        unit_rw=unit_rw_a,
                        signed=signed,
                    )
                    combined_meta.extend(meta)
                    e_parts.append(res_b[0])
                    u_parts.append(res_b[1])
                    if signed:
                        ep_parts.append(res_b[2])
                        en_parts.append(res_b[3])
                        up_parts.append(res_b[4])
                        un_parts.append(res_b[5])
                if combined_meta:
                    _emit_normalized_residual(
                        combined_meta,
                        e_parts[0] if len(e_parts) == 1 else torch.cat(e_parts, dim=1),
                        u_parts[0] if len(u_parts) == 1 else torch.cat(u_parts, dim=1),
                        u_names_snap,
                        e_pos=(ep_parts[0] if len(ep_parts) == 1 else torch.cat(ep_parts, dim=1)) if signed else None,
                        e_neg=(en_parts[0] if len(en_parts) == 1 else torch.cat(en_parts, dim=1)) if signed else None,
                        u_pos=(up_parts[0] if len(up_parts) == 1 else torch.cat(up_parts, dim=1)) if signed else None,
                        u_neg=(un_parts[0] if len(un_parts) == 1 else torch.cat(un_parts, dim=1)) if signed else None,
                    )

                # 2. Bilinear K -> Q edges (B_h) across all live heads
                k_kept_h: list[list[int]] = []
                q_kept_h: list[list[int]] = []
                ov_kept_h: list[list[int]] = []
                k_has_q_h: list[set[int]] = []

                for hl_pos, h in enumerate(lh):
                    k_kept = [c for c in range(dh_l) if f"L{l} K {h}.{c}" in kept_set]
                    q_kept = [c for c in range(dh_l) if f"L{l} Q {h}.{c}" in kept_set]
                    ov_kept = [c for c in range(dh_l) if f"L{l} OV {h}.{c}" in kept_set]
                    k_kept_h.append(k_kept)
                    q_kept_h.append(q_kept)
                    ov_kept_h.append(ov_kept)

                    k_has_q: set[int] = set()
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
                                    k_has_q.add(j)
                    k_has_q_h.append(k_has_q)

                # 3. Head-batched intra-head routing (Q / ALPHA / BETA -> OV)
                q_union = sorted({c for qs in q_kept_h for c in qs})
                ov_union = sorted({c for ovs in ov_kept_h for c in ovs})
                q_pos_map = {c: idx for idx, c in enumerate(q_union)}
                ov_pos_map = {c: idx for idx, c in enumerate(ov_union)}

                if ov_union:
                    if ly.mixer == "btga":
                        q_route_all = _btga_route_scores_layer(lt, q_union, ov_union)
                        for hl_pos, h in enumerate(lh):
                            q_kept, ov_kept = q_kept_h[hl_pos], ov_kept_h[hl_pos]
                            if not q_kept or not ov_kept:
                                continue
                            q_idxs = [q_pos_map[i] for i in q_kept]
                            for c in ov_kept:
                                oc = ov_pos_map[c]
                                vals = q_route_all[hl_pos, q_idxs, oc]
                                tot_r = float(vals.sum())
                                if tot_r <= 0.0:
                                    continue
                                for pos_i, i in enumerate(q_kept):
                                    sc = float(vals[pos_i])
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
                        need_a_h = [
                            (f"L{l} ALPHA {h}" in kept_set) and (float(scores["alpha"][l, h]) > 0.0)
                            for h in lh
                        ]
                        need_b_h = [
                            (f"L{l} BETA {h}" in kept_set) and (float(scores["beta"][l, h]) > 0.0)
                            for h in lh
                        ]
                        unrouted_k_h = [
                            [j for j in k_kept_h[hl_pos] if j not in k_has_q_h[hl_pos]]
                            for hl_pos in range(len(lh))
                        ]
                        q_sc_all, a_sc_all, b_sc_all, k_scs = _bgdn_route_scores_layer(
                            lt,
                            q_union,
                            ov_union,
                            need_alpha=any(need_a_h),
                            need_beta=any(need_b_h),
                            unrouted_k_per_hl=unrouted_k_h,
                        )
                        for hl_pos, h in enumerate(lh):
                            q_kept, ov_kept = q_kept_h[hl_pos], ov_kept_h[hl_pos]
                            if not ov_kept:
                                continue
                            uk = unrouted_k_h[hl_pos]
                            for c in ov_kept:
                                oc = ov_pos_map[c]
                                r_items: list[tuple[str, float]] = []
                                for i in q_kept:
                                    val = float(q_sc_all[hl_pos, q_pos_map[i], oc])
                                    if val > 0.0:
                                        r_items.append((f"L{l} Q {h}.{i}", val))
                                if need_a_h[hl_pos] and float(a_sc_all[hl_pos, oc]) > 0.0:
                                    r_items.append((f"L{l} ALPHA {h}", float(a_sc_all[hl_pos, oc])))
                                if need_b_h[hl_pos] and float(b_sc_all[hl_pos, oc]) > 0.0:
                                    r_items.append((f"L{l} BETA {h}", float(b_sc_all[hl_pos, oc])))
                                for pos_k, j in enumerate(uk):
                                    val = float(k_scs[hl_pos][pos_k, oc])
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

                # Append this layer's active OV writers as one compact block tensor
                ov_act_l = lt["ov_act"]
                ov_cols: list[int] = []
                ov_W_rows: list[np.ndarray] = []
                for hl_pos, h in enumerate(lh):
                    for c in range(dh_l):
                        ov_name = f"L{l} OV {h}.{c}"
                        if ov_name in kept_set:
                            up_names.append(ov_name)
                            up_banks.append(l_bank)
                            ov_cols.append(hl_pos * dh_l + c)
                            ov_W_rows.append(ly.ov[h, c, 2])
                if ov_cols:
                    ov_blk = ov_act_l[:, :, ov_cols]
                    up_raw_list.append(ov_blk)
                    up_cent_list.append(ov_blk if single_prompt else (ov_blk - ov_blk.mean(dim=0, keepdim=True)))
                    up_W_list.append(T_(np.stack(ov_W_rows, axis=0)))

            # 1b. MLP residual read edges (gate, up)
            if M > 0 and "mlp_act" in lt:
                u_cent_m, u_raw_m, u_W_m = _up_tensors(lt["inv_rms_mlp"].shape[1])
                u_names_m = list(up_names)
                emb_rw_m, unit_rw_m = _bank_rw_for(lt.get("mlp_rw"), l_bank, len(u_names_m))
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
                    res_m = _residual_block_scores_t(
                        emb_cent=emb_cent,
                        emb_raw=emb_raw,
                        unit_cent=u_cent_m,
                        unit_raw=u_raw_m,
                        unit_W=u_W_m,
                        inv_rms=lt["inv_rms_mlp"],
                        W_read=T_(np.stack(m_W, axis=0)),
                        g_pre=torch.cat(m_g, dim=-1),
                        emb_rw=emb_rw_m,
                        unit_rw=unit_rw_m,
                        signed=signed,
                    )
                    _emit_normalized_residual(
                        m_meta, res_m[0], res_m[1], u_names_m,
                        e_pos=res_m[2] if signed else None,
                        e_neg=res_m[3] if signed else None,
                        u_pos=res_m[4] if signed else None,
                        u_neg=res_m[5] if signed else None,
                    )

                mlp_act_l = lt["mlp_act"]
                m_cols = [u for u in range(M) if f"L{l} MLP {u}" in kept_set]
                if m_cols:
                    for u in m_cols:
                        up_names.append(f"L{l} MLP {u}")
                        up_banks.append(l_bank)
                    m_blk = mlp_act_l[:, :, m_cols]
                    up_raw_list.append(m_blk)
                    up_cent_list.append(m_blk if single_prompt else (m_blk - m_blk.mean(dim=0, keepdim=True)))
                    up_W_list.append(T_(ly.mlp[m_cols, 2]))

        # 1c. Readout ("output") residual edges
        if lst.reads.any():
            g_nr_out = trace["g_nr_out"]
            inv_rms_out = trace["inv_rms_out"]
            T_out = g_nr_out.shape[1]
            B_n = g_nr_out.shape[0]
            u_cent_o, u_raw_o, u_W_o = _up_tensors(T_out)
            emb_rw_o, unit_rw_o = _bank_rw_for(trace.get("readout_rw"), None, len(up_names))
            budget_o = _agg_budget_bytes(dev)

            def _readout_scores(e_src: list[torch.Tensor], u_src: torch.Tensor | None) -> list[tuple[str, float, float, float]]:
                parts_o: list[torch.Tensor] = []
                pos_o: list[torch.Tensor] = []
                neg_o: list[torch.Tensor] = []
                names_o: list[str] = []
                inv_s = inv_rms_out.squeeze(-1)
                e_inv_s = inv_s if emb_rw_o is None else (inv_s * _slice_t(emb_rw_o, T_out).squeeze(-1))
                u_rw_ot = None if unit_rw_o is None else _slice_t(unit_rw_o, T_out)
                for ei, sname in enumerate(emb_names):
                    ew_t = _slice_t(e_src[ei], T_out)
                    flow_e = (ew_t * g_nr_out).sum(dim=-1) * e_inv_s
                    parts_o.append(_tail_agg_tensor(flow_e.abs().sum(dim=1)).reshape(1))
                    if signed:
                        pos_o.append(_tail_agg_tensor(flow_e.clamp_min(0).sum(dim=1)).reshape(1))
                        neg_o.append(_tail_agg_tensor((-flow_e).clamp_min(0).sum(dim=1)).reshape(1))
                    names_o.append(sname)
                if up_names and u_src is not None and u_W_o is not None:
                    ua_t = _slice_t(u_src, T_out)
                    if u_rw_ot is not None:
                        ua_t = ua_t * u_rw_ot
                    U_o = len(up_names)
                    u_tile = max(1, min(U_o, budget_o // max(1, B_n * T_out * 4)))
                    for u0 in range(0, U_o, u_tile):
                        u1 = min(U_o, u0 + u_tile)
                        proj = g_nr_out @ u_W_o[u0:u1].T
                        flow_u = ua_t[:, :, u0:u1] * inv_rms_out * proj
                        parts_o.append(_tail_agg_tensor(flow_u.abs().sum(dim=1)))
                        if signed:
                            pos_o.append(_tail_agg_tensor(flow_u.clamp_min(0).sum(dim=1)))
                            neg_o.append(_tail_agg_tensor((-flow_u).clamp_min(0).sum(dim=1)))
                    names_o.extend(up_names)
                if not parts_o:
                    return []
                vals_o = torch.cat(parts_o, dim=0).cpu().to(torch.float64).tolist()
                if signed:
                    pv_o = torch.cat(pos_o, dim=0).cpu().to(torch.float64).tolist()
                    nv_o = torch.cat(neg_o, dim=0).cpu().to(torch.float64).tolist()
                else:
                    pv_o = nv_o = [0.0] * len(vals_o)
                return [(nm, val, pv, nv) for nm, val, pv, nv in zip(names_o, vals_o, pv_o, nv_o) if val > 0.0]

            out_items = _readout_scores(emb_cent, u_cent_o)
            tot_o = sum(v for _, v, _, _ in out_items)
            if tot_o <= 1e-12 and float(g_nr_out.abs().max().item()) > 1e-9:
                out_items = _readout_scores(emb_raw, u_raw_o)
                tot_o = sum(v for _, v, _, _ in out_items)

            if tot_o > 0.0:
                ranked_o = sorted(out_items, key=lambda kv: -kv[1])
                for idx_o, (src, val, pv, nv) in enumerate(ranked_o):
                    sh = val / tot_o
                    if sh >= min_edge or (idx_o < 8 and sh > 1e-4):
                        rec_o = {
                            "source": src,
                            "target": "output",
                            "side": "output",
                            "share": sh,
                            "score": val,
                            "drop": sh,
                        }
                        if signed:
                            ts_o = pv + nv
                            rec_o["pos_frac"] = round(pv / ts_o, 4) if ts_o > 1e-12 else 0.5
                            rec_o["sign"] = round((pv - nv) / ts_o, 4) if ts_o > 1e-12 else 0.0
                        edges.append(rec_o)

    total_units = n_units_raw if n_units_raw is not None else sum(
        (3 * ly.heads * ly.head_dim + (2 * ly.heads if ly.mixer == "bgdn" else 0) + M)
        for ly in lst.layers
    )
    out = {
        "task": task,
        "arch": lst.arch,
        "mixers": [ly.mixer for ly in lst.layers],
        "seq_len": int(x.shape[1]),
        "n_samples": len(x),
        "metric": "1 - RMSE/sd" if scalar else "agreement",
        "edge_metric": "relp_share",
        "n_units": total_units,
        "circuit_agree": circuit,
        "nodes": [
            {
                "key": unit_key(u, lst.layers[unit_kind(u)[1]].head_dim),
                "name": u,
                "inside": inside[u],
                "relp": raw_relp[u],
            }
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
    if return_trace and return_scores:
        return out, trace, scores
    if return_trace:
        return out, trace
    if return_scores:
        return out, scores
    return out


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
    _return_trace: bool = False,
) -> dict | tuple[dict, dict]:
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
    return trace_listing(
        lst,
        x,
        scalar=(cfg.task_type == "scalar"),
        min_edge=min_edge,
        ref_logits=ref_logits,
        n_units_raw=n_units_raw,
        simplify_report=simplify_report,
        task=cfg.task,
        dtype=dtype,
        device=device,
        return_trace=_return_trace,
    )


def _last(t: torch.Tensor, lst: Listing) -> torch.Tensor:
    return t[:, -1] if lst.readout == "all" else t


def _group_means(vals: torch.Tensor, groups: torch.Tensor, n_groups: int) -> list[float]:
    """Single-pass vectorized group mean via `bincount`."""
    g = groups.reshape(-1).long()
    v = vals.reshape(-1).double()
    counts = torch.bincount(g, minlength=n_groups)
    sums = torch.bincount(g, weights=v, minlength=n_groups)
    out = torch.where(counts > 0, sums / counts.clamp_min(1), torch.full_like(sums, float("nan")))
    return out.tolist()


def _group_means_batch(vals: torch.Tensor, groups: torch.Tensor, n_groups: int) -> list[list[float]]:
    """Batched group mean for `[N, U]` (or `[..., U]` matching `groups` on leading dims) -> `[U][n_groups]`."""
    U = vals.shape[-1]
    g = groups.reshape(-1).long()
    v = vals.reshape(-1, U).double()
    counts = torch.bincount(g, minlength=n_groups).to(torch.float64)  # [G]
    sums = torch.zeros(n_groups, U, dtype=torch.float64)
    sums.index_add_(0, g, v)
    out = torch.where(
        counts[:, None] > 0,
        sums / counts[:, None].clamp_min(1.0),
        torch.full_like(sums, float("nan")),
    )
    return out.T.tolist()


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
    trace: dict | None = None,
) -> dict:
    """Mean activation of every unit by group, for drawing inside nodes (batched per layer)."""
    n, last = cfg.seq_len, lst.n_layers - 1
    tg = tok_groups.cpu()
    ag = ans_groups.cpu()
    H, D, M = lst.heads, lst.head_dim, lst.mlp_dim

    prof: dict[str, tuple[str, list[float]]] = {}
    if trace is not None:
        zeros_tok = [0.0] * n_tok
        zeros_ans = [0.0] * n_ans
        for li, ly in enumerate(lst.layers):
            lt = trace["layers"][li]
            lh: list[int] = lt["lh"]
            lh_map = {h: idx for idx, h in enumerate(lh)}
            if lh:
                k_m = _group_means_batch(lt["k"][:, :n].cpu().reshape(-1, len(lh) * D), tg, n_tok)
                if li == last and lst.readout == "last":
                    q_m = _group_means_batch(lt["q"][:, -1].cpu().reshape(-1, len(lh) * D), ag, n_ans)
                    q_kind = "ans"
                else:
                    q_m = _group_means_batch(lt["q"][:, :n].cpu().reshape(-1, len(lh) * D), tg, n_tok)
                    q_kind = "tok"
                if li == last:
                    ov_m = _group_means_batch(lt["ov_act"][:, -1].cpu(), ag, n_ans)
                    ov_kind = "ans"
                else:
                    ov_m = _group_means_batch(lt["ov_act"][:, :n].cpu().reshape(-1, len(lh) * D), tg, n_tok)
                    ov_kind = "tok"
                if ly.mixer == "bgdn":
                    a_m = _group_means_batch(lt["alpha"][:, :n].cpu().reshape(-1, len(lh)), tg, n_tok)
                    b_m = _group_means_batch(lt["beta"][:, :n].cpu().reshape(-1, len(lh)), tg, n_tok)

            for h in range(H):
                hl_pos = lh_map.get(h)
                if ly.mixer == "bgdn":
                    prof[f"L{li} ALPHA {h}"] = ("tok", a_m[hl_pos] if hl_pos is not None else zeros_tok)
                    prof[f"L{li} BETA {h}"] = ("tok", b_m[hl_pos] if hl_pos is not None else zeros_tok)
                for c in range(D):
                    if hl_pos is not None:
                        col = hl_pos * D + c
                        prof[f"L{li} K {h}.{c}"] = ("tok", k_m[col])
                        prof[f"L{li} Q {h}.{c}"] = (q_kind, q_m[col])
                        prof[f"L{li} OV {h}.{c}"] = (ov_kind, ov_m[col])
                    else:
                        prof[f"L{li} K {h}.{c}"] = ("tok", zeros_tok)
                        prof[f"L{li} Q {h}.{c}"] = ("ans" if (li == last and lst.readout == "last") else "tok",
                                                    zeros_ans if (li == last and lst.readout == "last") else zeros_tok)
                        prof[f"L{li} OV {h}.{c}"] = ("ans" if li == last else "tok",
                                                     zeros_ans if li == last else zeros_tok)
            if M > 0:
                if "mlp_act" in lt:
                    if li == last:
                        mlp_m = _group_means_batch(lt["mlp_act"][:, -1].cpu(), ag, n_ans)
                        m_kind = "ans"
                    else:
                        mlp_m = _group_means_batch(lt["mlp_act"][:, :n].cpu().reshape(-1, M), tg, n_tok)
                        m_kind = "tok"
                    for u in range(M):
                        prof[f"L{li} MLP {u}"] = (m_kind, mlp_m[u])
                else:
                    m_kind = "ans" if li == last else "tok"
                    z = zeros_ans if li == last else zeros_tok
                    for u in range(M):
                        prof[f"L{li} MLP {u}"] = (m_kind, z)
        return prof

    if run is None:
        run = interpret(lst, x)
    for li, ly in enumerate(lst.layers):
        for h in range(H):
            if ly.mixer == "bgdn":
                for ctrl in (f"L{li} ALPHA {h}", f"L{li} BETA {h}"):
                    prof[ctrl] = ("tok", _group_means(run.units[ctrl][:, :n].cpu(), tg, n_tok))
            for c in range(D):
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
        for u in range(M):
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
def node_groups(
    lst: Listing,
    cfg: ModelConfig,
    x: torch.Tensor,
    *,
    run: Run | None = None,
    logits: torch.Tensor | None = None,
):
    """Token groups and answer groups for the node plots."""
    if logits is not None:
        lg = logits.cpu()
    else:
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
        g, trace = unit_graph(
            simp_lst,
            cfg,
            x=x_dev,
            min_edge=min_edge,
            ref_logits=ref_logits,
            n_units_raw=n_units_raw,
            simplify_report=simp.report if simp is not None else None,
            dtype=dt,
            device=dev,
            _return_trace=True,
        )
        tok, nt, tl, ans, na, al = node_groups(simp_lst, cfg, x, logits=trace["logits"])
        g["profiles"] = unit_profiles(simp_lst, cfg, x, tok, nt, ans, na, trace=trace)
        if cfg.input_type != "discrete":
            g["profiles"]["x"] = ("tok", _group_means(x, tok, nt))
        g["tok_label"], g["ans_label"] = tl, al
        g["readout"] = readout_report(simp_lst, cfg, x_dev, tok, nt, trace=trace)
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
    trace: dict | None = None,
) -> dict:
    """How the readout selects (when last layer is bTGA), and what L0 self-attention does (when L0 is bTGA)."""
    n, T = cfg.seq_len, cfg.seq_len
    scalar = cfg.task_type == "scalar"
    if trace is not None:
        logits = trace["logits"]
        dev = trace["device"]
        dt = trace["dtype"]
        last_A = trace["layers"][-1].get("A")
    else:
        if run is None:
            run = interpret(lst, x, prepared=prepared)
        logits = run.logits
        dev = logits.device
        dt = logits.dtype
        A_raw = run.layers[-1]["A"]
        if A_raw is not None:
            lh = [h for h in range(lst.heads) if lst.layers[-1].ov[h, :, 2].any()]
            last_A = A_raw[:, lh] if lh else A_raw
        else:
            last_A = None

    ref = logits[..., 0] if scalar else logits.argmax(-1)
    out: dict = {"change_metric": "RMSE / sd" if scalar else "answers changed"}
    if cfg.task in POSITION_TASKS and last_A is not None:
        A = last_A[:, :, -1, :n].mean(1)
        last = _last(ref, lst)
        out["pointer"] = {
            "attention_on_answer": A.gather(1, last[:, None]).mean().item(),
            "answer_is_most_attended": (A.argmax(-1) == last).float().mean().item(),
        }
    if lst.layers[0].mixer == "btga":
        prep = prepared if prepared is not None else prepare_listing(lst, device=dev, dtype=dt)
        eye = torch.zeros(T, T, dtype=torch.bool, device=dev)
        eye[torch.arange(n, device=dev), torch.arange(n, device=dev)] = True
        lg = interpret(lst, x, block={0: eye}, prepared=prep, logits_only=True).logits
        if scalar:
            chg = ((lg[..., 0] - ref).pow(2).mean().sqrt() / ref.std()).item()
        else:
            chg = (lg.argmax(-1) != ref).float().mean().item()
        out["self"] = {"block_l0_changed": chg}
    return out
