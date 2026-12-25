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
from collections.abc import Callable

import numpy as np
import torch

from . import frame
from .asm import Listing, PreparedListing, Run, interpret, prepare_listing
from .gdn_ops import GDN_WY_CHUNK_SIZE, gdn_tril_mask
from .models import ModelConfig
from .relp import _StreamingTailAgg, _tail_agg, _tail_agg_tensor, relp_trace
from .runtime import resolve_eval_device_dtype
from .simplify import Simplified, default_cal_samples, kl_divergence, scalar_score, simplify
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


def _layer_live_masks(lst: Listing) -> list[dict]:
    """Compute vectorized NumPy liveness masks once per layer."""
    M = lst.mlp_dim
    masks: list[dict] = []
    for ly in lst.layers:
        ov_w = ly.ov[:, :, 2].any(axis=-1)       # [H, D]
        ov_v = ly.ov[:, :, 1].any(axis=-1)       # [H, D]
        ov_g = ly.ov[:, :, 0].any(axis=-1)       # [H, D]
        head_alive = ov_w.any(axis=-1)           # [H]
        k_any = ly.k.any(axis=-1)                # [H, D]
        q_any = ly.q.any(axis=-1)                # [H, D]
        b_any = ly.B.any(axis=-1)                # [H, D]
        if ly.mixer == "btga":
            k_live = k_any
            q_live = q_any & b_any & (ly.gamma != 0.0)
            ov_live = ov_w
            a_live = b_live = None
            a_any = b_any_r = None
        else:
            k_live = k_any & ly.k_conv.any(axis=-1)
            q_live = q_any & b_any & ly.q_conv.any(axis=-1)
            ov_live = ov_w & ov_v & ly.v_conv.any(axis=-1)
            a_any = ly.a_read.any(axis=-1)
            b_any_r = ly.b_read.any(axis=-1)
            a_live = head_alive & a_any
            b_live = head_alive & b_any_r
        mlp_w = ly.mlp[:, 2].any(axis=-1) if M > 0 else None
        mlp_g = ly.mlp[:, 0].any(axis=-1) if M > 0 else None
        mlp_u = ly.mlp[:, 1].any(axis=-1) if M > 0 else None
        masks.append({
            "ov_w": ov_w,
            "ov_v": ov_v,
            "ov_g": ov_g,
            "k_any": k_any,
            "q_any": q_any,
            "k_live": k_live,
            "q_live": q_live,
            "ov_live": ov_live,
            "a_live": a_live,
            "b_live": b_live,
            "a_any": a_any,
            "b_any": b_any_r,
            "mlp_w": mlp_w,
            "mlp_g": mlp_g,
            "mlp_u": mlp_u,
        })
    return masks


def _select_top_k_stable(sc: np.ndarray, cap: int) -> np.ndarray:
    """O(N) selection of top-`cap` indices in `sc` with deterministic tie-breaking matching stable sort."""
    n = len(sc)
    if cap <= 0:
        return np.empty(0, dtype=np.int64)
    if cap >= n:
        return np.arange(n, dtype=np.int64)
    thresh = np.partition(sc, n - cap)[n - cap]
    strict = np.flatnonzero(sc > thresh)
    need = cap - len(strict)
    if need <= 0:
        return strict
    eq = np.flatnonzero(sc == thresh)[:need]
    out = np.concatenate((strict, eq))
    out.sort()
    return out


def _select_kept_units(
    lst: Listing,
    layer_masks: list[dict],
    scores: dict[str, np.ndarray],
    unit_budget: dict[str, int] | None,
    include_units: set[str] | None,
) -> tuple[
    list[dict],
    list[set[int]],
    list[set[int]],
    list[dict[int, list[int]]],
    list[dict[int, list[int]]],
    list[dict[int, list[int]]],
    list[list[int]],
    int,
]:
    """Vectorized unit selection & budgeting on integer indices; only formats strings for surviving units."""
    L, M = lst.n_layers, lst.mlp_dim

    # Parse optional include_units (small set) into integer coordinates per kind
    inc_a: set[tuple[int, int]] = set()
    inc_b: set[tuple[int, int]] = set()
    inc_k: set[tuple[int, int, int]] = set()
    inc_q: set[tuple[int, int, int]] = set()
    inc_ov: set[tuple[int, int, int]] = set()
    inc_mlp: set[tuple[int, int]] = set()
    if include_units:
        for u in include_units:
            if u == "output":
                continue
            parts = u.split()
            if len(parts) < 3:
                continue
            l_i = int(parts[0][1:])
            knd = parts[1].lower()
            if knd == "alpha":
                inc_a.add((l_i, int(parts[2])))
            elif knd == "beta":
                inc_b.add((l_i, int(parts[2])))
            elif knd == "mlp":
                inc_mlp.add((l_i, int(parts[2])))
            elif knd in ("k", "q", "ov"):
                h_s, c_s = parts[2].split(".")
                tup = (l_i, int(h_s), int(c_s))
                if knd == "k":
                    inc_k.add(tup)
                elif knd == "q":
                    inc_q.add(tup)
                else:
                    inc_ov.add(tup)

    def _collect_3d(key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ls, hs, cs = [], [], []
        for li, lm in enumerate(layer_masks):
            hi, ci = np.nonzero(lm[f"{key}_live"])
            if len(hi):
                ls.append(np.full(len(hi), li, dtype=np.int64))
                hs.append(hi.astype(np.int64))
                cs.append(ci.astype(np.int64))
        if not ls:
            e = np.empty(0, dtype=np.int64)
            return e, e, e, np.empty(0, dtype=np.float64)
        l_a = np.concatenate(ls)
        h_a = np.concatenate(hs)
        c_a = np.concatenate(cs)
        return l_a, h_a, c_a, scores[key][l_a, h_a, c_a]

    def _collect_ctrl(key: str, mask_key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ls, hs = [], []
        for li, lm in enumerate(layer_masks):
            m = lm[mask_key]
            if m is not None:
                hi = np.flatnonzero(m)
                if len(hi):
                    ls.append(np.full(len(hi), li, dtype=np.int64))
                    hs.append(hi.astype(np.int64))
        if not ls:
            e = np.empty(0, dtype=np.int64)
            return e, e, np.empty(0, dtype=np.float64)
        l_a = np.concatenate(ls)
        h_a = np.concatenate(hs)
        return l_a, h_a, scores[key][l_a, h_a]

    def _collect_mlp() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if M <= 0:
            e = np.empty(0, dtype=np.int64)
            return e, e, np.empty(0, dtype=np.float64)
        ls, us = [], []
        for li, lm in enumerate(layer_masks):
            mw = lm["mlp_w"]
            if mw is not None:
                ui = np.flatnonzero(mw)
                if len(ui):
                    ls.append(np.full(len(ui), li, dtype=np.int64))
                    us.append(ui.astype(np.int64))
        if not ls:
            e = np.empty(0, dtype=np.int64)
            return e, e, np.empty(0, dtype=np.float64)
        l_a = np.concatenate(ls)
        u_a = np.concatenate(us)
        return l_a, u_a, scores["mlp"][l_a, u_a]

    def _budget_filter_3d(
        kind: str,
        l_a: np.ndarray,
        h_a: np.ndarray,
        c_a: np.ndarray,
        sc_a: np.ndarray,
        inc_set: set[tuple[int, int, int]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if unit_budget is None:
            return l_a, h_a, c_a, sc_a
        cap = unit_budget.get(kind)
        if cap is None or len(sc_a) <= cap:
            return l_a, h_a, c_a, sc_a
        keep_mask = np.zeros(len(sc_a), dtype=bool)
        keep_mask[_select_top_k_stable(sc_a, cap)] = True
        if inc_set:
            for idx_i, (li_i, hi_i, ci_i) in enumerate(zip(l_a.tolist(), h_a.tolist(), c_a.tolist())):
                if (li_i, hi_i, ci_i) in inc_set:
                    keep_mask[idx_i] = True
        return l_a[keep_mask], h_a[keep_mask], c_a[keep_mask], sc_a[keep_mask]

    def _budget_filter_2d(
        kind: str,
        l_a: np.ndarray,
        i_a: np.ndarray,
        sc_a: np.ndarray,
        inc_set: set[tuple[int, int]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if unit_budget is None:
            return l_a, i_a, sc_a
        cap = unit_budget.get(kind)
        if cap is None or len(sc_a) <= cap:
            return l_a, i_a, sc_a
        keep_mask = np.zeros(len(sc_a), dtype=bool)
        keep_mask[_select_top_k_stable(sc_a, cap)] = True
        if inc_set:
            for idx_i, (li_i, ii_i) in enumerate(zip(l_a.tolist(), i_a.tolist())):
                if (li_i, ii_i) in inc_set:
                    keep_mask[idx_i] = True
        return l_a[keep_mask], i_a[keep_mask], sc_a[keep_mask]

    ka_l, ka_h, ka_sc = _budget_filter_2d("alpha", *_collect_ctrl("alpha", "a_live"), inc_a)
    kb_l, kb_h, kb_sc = _budget_filter_2d("beta", *_collect_ctrl("beta", "b_live"), inc_b)
    kk_l, kk_h, kk_c, kk_sc = _budget_filter_3d("k", *_collect_3d("k"), inc_k)
    kq_l, kq_h, kq_c, kq_sc = _budget_filter_3d("q", *_collect_3d("q"), inc_q)
    ko_l, ko_h, ko_c, ko_sc = _budget_filter_3d("ov", *_collect_3d("ov"), inc_ov)
    km_l, km_u, km_sc = _budget_filter_2d("mlp", *_collect_mlp(), inc_mlp)

    # Per-role max for `inside` normalization
    max_ctrl = max(
        float(ka_sc.max()) if len(ka_sc) else 0.0,
        float(kb_sc.max()) if len(kb_sc) else 0.0,
    )
    max_k = float(kk_sc.max()) if len(kk_sc) else 0.0
    max_q = float(kq_sc.max()) if len(kq_sc) else 0.0
    max_ov = float(ko_sc.max()) if len(ko_sc) else 0.0
    max_mlp = float(km_sc.max()) if len(km_sc) else 0.0
    inv_ctrl = (1.0 / max_ctrl) if max_ctrl > 0.0 else 0.0
    inv_k = (1.0 / max_k) if max_k > 0.0 else 0.0
    inv_q = (1.0 / max_q) if max_q > 0.0 else 0.0
    inv_ov = (1.0 / max_ov) if max_ov > 0.0 else 0.0
    inv_mlp = (1.0 / max_mlp) if max_mlp > 0.0 else 0.0

    kept_a: list[set[int]] = [set() for _ in range(L)]
    kept_b: list[set[int]] = [set() for _ in range(L)]
    kept_k: list[dict[int, list[int]]] = [{} for _ in range(L)]
    kept_q: list[dict[int, list[int]]] = [{} for _ in range(L)]
    kept_ov: list[dict[int, list[int]]] = [{} for _ in range(L)]
    kept_mlp: list[list[int]] = [[] for _ in range(L)]

    for li_i, hi_i in zip(ka_l.tolist(), ka_h.tolist()):
        kept_a[li_i].add(hi_i)
    for li_i, hi_i in zip(kb_l.tolist(), kb_h.tolist()):
        kept_b[li_i].add(hi_i)
    for li_i, hi_i, ci_i in zip(kk_l.tolist(), kk_h.tolist(), kk_c.tolist()):
        kept_k[li_i].setdefault(hi_i, []).append(ci_i)
    for li_i, hi_i, ci_i in zip(kq_l.tolist(), kq_h.tolist(), kq_c.tolist()):
        kept_q[li_i].setdefault(hi_i, []).append(ci_i)
    for li_i, hi_i, ci_i in zip(ko_l.tolist(), ko_h.tolist(), ko_c.tolist()):
        kept_ov[li_i].setdefault(hi_i, []).append(ci_i)
    for li_i, ui_i in zip(km_l.tolist(), km_u.tolist()):
        kept_mlp[li_i].append(ui_i)

    # Emit nodes in exact canonical order (formatting strings only for surviving units)
    nodes_out: list[dict] = []
    sc_a_arr, sc_b_arr = scores["alpha"], scores["beta"]
    sc_k_arr, sc_q_arr, sc_ov_arr = scores["k"], scores["q"], scores["ov"]
    sc_m_arr = scores["mlp"]
    for li, ly in enumerate(lst.layers):
        H, D = ly.heads, ly.head_dim
        a_s_l, b_s_l = kept_a[li], kept_b[li]
        k_d_l, q_d_l, o_d_l = kept_k[li], kept_q[li], kept_ov[li]
        if a_s_l or b_s_l or k_d_l or q_d_l or o_d_l:
            for h in range(H):
                if h in a_s_l:
                    rv = float(sc_a_arr[li, h])
                    nodes_out.append({"key": ["alpha", li, h], "name": f"L{li} ALPHA {h}", "inside": rv * inv_ctrl, "relp": rv})
                if h in b_s_l:
                    rv = float(sc_b_arr[li, h])
                    nodes_out.append({"key": ["beta", li, h], "name": f"L{li} BETA {h}", "inside": rv * inv_ctrl, "relp": rv})
                ks_h = k_d_l.get(h)
                qs_h = q_d_l.get(h)
                os_h = o_d_l.get(h)
                if not (ks_h or qs_h or os_h):
                    continue
                ks_set = set(ks_h) if ks_h else ()
                qs_set = set(qs_h) if qs_h else ()
                os_set = set(os_h) if os_h else ()
                c_all = sorted(set(ks_set) | set(qs_set) | set(os_set))
                hD = h * D
                for c in c_all:
                    if c in ks_set:
                        rv = float(sc_k_arr[li, h, c])
                        nodes_out.append({"key": ["k", li, h, c], "name": f"L{li} K {h}.{c}", "inside": rv * inv_k, "relp": rv})
                    if c in qs_set:
                        rv = float(sc_q_arr[li, h, c])
                        nodes_out.append({"key": ["q", li, h, c], "name": f"L{li} Q {h}.{c}", "inside": rv * inv_q, "relp": rv})
                    if c in os_set:
                        rv = float(sc_ov_arr[li, h, c])
                        nodes_out.append({"key": ["ov", li, hD + c], "name": f"L{li} OV {h}.{c}", "inside": rv * inv_ov, "relp": rv})
        for u in kept_mlp[li]:
            rv = float(sc_m_arr[li, u])
            nodes_out.append({"key": ["mlp", li, u], "name": f"L{li} MLP {u}", "inside": rv * inv_mlp, "relp": rv})

    n_up_total = len(ko_l) + len(km_l)
    return nodes_out, kept_a, kept_b, kept_k, kept_q, kept_ov, kept_mlp, n_up_total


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
    unit_raw: torch.Tensor | Callable[[], torch.Tensor | None] | None,
    unit_W: torch.Tensor | None,
    inv_rms: torch.Tensor,
    W_read: torch.Tensor,
    g_pre: torch.Tensor,
    emb_rw: torch.Tensor | None = None,
    bank_rw_slices: list[tuple[int, int, torch.Tensor]] | None = None,
    signed: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    dict | None,
]:
    """Compute exact RelP residual push scores on-device from upstream embeddings (`[E, U_tgt]`)
    and rank-1 unit writers (`[U_up, U_tgt]`) into a target read block `[B, T_r, U_tgt]`.

    Only performs the unsigned `u_abs` pass across all `(U_up, U_tgt)` pairs; when `signed=True`,
    returns a lightweight context so `_sparse_unit_signed_scores` computes `(u_pos, u_neg)` ONLY
    for surviving edges above `min_edge`.
    """
    B, T_r, U_tgt = g_pre.shape
    E = len(emb_cent)
    U_up = 0 if unit_W is None else unit_W.shape[0]
    dev = g_pre.device
    acc_dt = torch.float32 if g_pre.dtype in (torch.float16, torch.bfloat16) else g_pre.dtype
    if U_tgt == 0:
        z_e = torch.zeros((E, 0), dtype=acc_dt, device=dev)
        z_u = torch.zeros((U_up, 0), dtype=acc_dt, device=dev)
        return (z_e, z_u, z_e if signed else None, z_e if signed else None, None)

    inv_r = _slice_t(inv_rms, T_r)  # [B, T_r, 1]
    e_inv_r = inv_r if emb_rw is None else (inv_r * _slice_t(emb_rw, T_r))
    rw_sliced = (
        [(s0, s1, _slice_t(rws, T_r)) for s0, s1, rws in bank_rw_slices]
        if bank_rw_slices
        else None
    )
    budget = _agg_budget_bytes(dev)
    elem_bytes = 8 if acc_dt == torch.float64 else 4

    def _apply_bank_rw_(mat: torch.Tensor) -> None:
        if rw_sliced:
            for s0, s1, rws in rw_sliced:
                mat[:, :, s0:s1].mul_(rws)

    def _compute_subset(
        e_list: list[torch.Tensor],
        u_acts: torch.Tensor | None,
        W_r: torch.Tensor,
        g_p: torch.Tensor,
        *,
        keep_A_sgn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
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
        A_sgn_out: torch.Tensor | None = None
        if U_up > 0 and u_acts is not None and unit_W is not None:
            W_dot = (unit_W @ W_r.T).abs()
            ua_t = _slice_t(u_acts, T_r)
            if keep_A_sgn:
                A_sgn_out = ua_t * inv_r  # [B, T_r, U_up] (fresh tensor; never mutates buffer)
                _apply_bank_rw_(A_sgn_out)
                A_abs = A_sgn_out.abs()
            else:
                A_abs = ua_t.abs()
                A_abs.mul_(inv_r)
                _apply_bank_rw_(A_abs)
            G_abs = g_p.abs()             # [B, T_r, n_t]
            is_cpu = dev.type == "cpu"

            # L2-friendly tiling on CUDA (~32MB per pb tile = 524_288 pairs at B=32, bf16)
            pb_elem_bytes = A_abs.element_size()
            if dev.type == "cuda":
                max_pairs = min(524_288, max(1, (32 * 1024 * 1024) // max(1, B * pb_elem_bytes)))
            else:
                max_pairs = max(1, budget // max(1, B * elem_bytes))
            if U_up * n_t <= max_pairs:
                up_tile = U_up
            else:
                up_tile = min(U_up, max(1, int(math.isqrt(max_pairs * U_up // max(1, n_t)))))
            for u0 in range(0, U_up, up_tile):
                u1 = min(U_up, u0 + up_tile)
                u_sz = u1 - u0
                A_sub = A_abs[:, :, u0:u1]
                col_tile = max(1, min(n_t, max_pairs // u_sz))
                A_sub_t = A_sub.transpose(1, 2) if T_r > 1 else None
                A_sub_0 = A_sub[:, 0, :, None] if T_r == 1 else None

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
        return e_scores, u_scores, e_pos, e_neg, A_sgn_out

    e_sc, u_sc, e_pos, e_neg, A_sgn_cent = _compute_subset(
        emb_cent, unit_cent, W_read, g_pre, keep_A_sgn=(signed and U_up > 0)
    )

    # Constant-read fallback (e.g. key-only bTGA query reading a constant anchor slot of pos)
    tot_j = e_sc.sum(dim=0) + (u_sc.sum(dim=0) if U_up > 0 else 0)
    g_max = g_pre.abs().amax(dim=(0, 1))
    zmask = (tot_j <= 1e-12) & (g_max > 1e-9)
    used_raw_col: torch.Tensor | None = None
    if bool(zmask.any().item()):
        used_raw_col = zmask
        z_idx = zmask.nonzero(as_tuple=False).squeeze(-1)
        u_raw_mat = unit_raw() if callable(unit_raw) else unit_raw
        e_raw_sc, u_raw_sc, er_p, er_n, _ = _compute_subset(
            emb_raw, u_raw_mat, W_read.index_select(0, z_idx), g_pre.index_select(2, z_idx)
        )
        e_sc[:, z_idx] = e_raw_sc
        if U_up > 0:
            u_sc[:, z_idx] = u_raw_sc
        if signed and e_pos is not None and e_neg is not None and er_p is not None and er_n is not None:
            e_pos[:, z_idx] = er_p
            e_neg[:, z_idx] = er_n

    sgn_ctx: dict | None = None
    if signed and U_up > 0 and A_sgn_cent is not None and unit_W is not None:
        sgn_ctx = {
            "A_sgn": A_sgn_cent,
            "unit_raw": unit_raw,
            "unit_W": unit_W,
            "W_read": W_read,
            "g_pre": g_pre,
            "inv_r": inv_r,
            "rw_sliced": rw_sliced,
            "used_raw_col": used_raw_col,
            "T_r": T_r,
            "n_cols": U_tgt,
        }
    return e_sc, u_sc, e_pos, e_neg, sgn_ctx


def _sparse_unit_signed_scores(
    ui_t: torch.Tensor,
    uj_t: torch.Tensor,
    sgn_blocks: list[dict],
    acc_dt: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact `(u_pos, u_neg)` ONLY for sparse surviving `(ui_t, uj_t)` residual edges."""
    n_u = int(ui_t.shape[0])
    dev = ui_t.device
    u_pos_out = torch.zeros(n_u, dtype=acc_dt, device=dev)
    u_neg_out = torch.zeros(n_u, dtype=acc_dt, device=dev)
    if n_u == 0 or not sgn_blocks:
        return u_pos_out, u_neg_out

    acc_elem = 8 if acc_dt == torch.float64 else 4

    def _run_pairs(
        ui_p: torch.Tensor,
        uj_p: torch.Tensor,
        A_src: torch.Tensor,
        unit_W: torch.Tensor,
        W_read: torch.Tensor,
        g_pre: torch.Tensor,
        T_r: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = int(ui_p.shape[0])
        if m == 0:
            z = torch.empty(0, dtype=acc_dt, device=dev)
            return z, z
        B = A_src.shape[0]
        up_r = torch.empty(m, dtype=acc_dt, device=dev)
        un_r = torch.empty(m, dtype=acc_dt, device=dev)
        chunk_e = max(1, min(16_384, (16 * 1024 * 1024) // max(1, B * T_r * acc_elem)))
        for k0 in range(0, m, chunk_e):
            k1 = min(m, k0 + chunk_e)
            ui_c = ui_p[k0:k1]
            uj_c = uj_p[k0:k1]
            w_dot_c = (
                unit_W.index_select(0, ui_c).to(acc_dt) * W_read.index_select(0, uj_c).to(acc_dt)
            ).sum(dim=-1)
            a_c = A_src.index_select(2, ui_c)
            g_c = g_pre.index_select(2, uj_c)
            if T_r == 1:
                pb_s_c = a_c[:, 0].to(acc_dt) * g_c[:, 0].to(acc_dt)
            else:
                pb_s_c = (a_c.to(acc_dt) * g_c.to(acc_dt)).sum(dim=1)
            flow_s_c = pb_s_c * w_dot_c.unsqueeze(0)
            up_r[k0:k1] = _tail_agg_tensor(flow_s_c.clamp_min(0))
            un_r[k0:k1] = _tail_agg_tensor((-flow_s_c).clamp_min(0))
        return up_r, un_r

    col_off = 0
    for blk in sgn_blocks:
        n_c = int(blk["n_cols"])
        c0, c1 = col_off, col_off + n_c
        col_off = c1
        if len(sgn_blocks) == 1:
            pos_idx = None
            ui_b = ui_t
            uj_b = uj_t
        else:
            in_b = (uj_t >= c0) & (uj_t < c1)
            pos_idx = in_b.nonzero(as_tuple=False).squeeze(-1)
            if int(pos_idx.shape[0]) == 0:
                continue
            ui_b = ui_t.index_select(0, pos_idx)
            uj_b = uj_t.index_select(0, pos_idx) - c0

        A_sgn = blk["A_sgn"]
        unit_W = blk["unit_W"]
        W_read = blk["W_read"]
        g_pre = blk["g_pre"]
        T_r = int(blk["T_r"])
        used_raw_col = blk["used_raw_col"]

        if used_raw_col is not None and bool(used_raw_col.index_select(0, uj_b).any().item()):
            is_raw = used_raw_col.index_select(0, uj_b)
            cent_i = (~is_raw).nonzero(as_tuple=False).squeeze(-1)
            raw_i = is_raw.nonzero(as_tuple=False).squeeze(-1)
            up_b = torch.empty(ui_b.shape[0], dtype=acc_dt, device=dev)
            un_b = torch.empty(ui_b.shape[0], dtype=acc_dt, device=dev)
            if int(cent_i.shape[0]) > 0:
                up_c, un_c = _run_pairs(
                    ui_b.index_select(0, cent_i), uj_b.index_select(0, cent_i),
                    A_sgn, unit_W, W_read, g_pre, T_r,
                )
                up_b[cent_i] = up_c
                un_b[cent_i] = un_c
            if int(raw_i.shape[0]) > 0:
                u_raw_src = blk["unit_raw"]() if callable(blk["unit_raw"]) else blk["unit_raw"]
                assert u_raw_src is not None
                A_sgn_raw = _slice_t(u_raw_src, T_r) * blk["inv_r"]
                if blk["rw_sliced"]:
                    for s0, s1, rws in blk["rw_sliced"]:
                        A_sgn_raw[:, :, s0:s1].mul_(rws)
                up_r, un_r = _run_pairs(
                    ui_b.index_select(0, raw_i), uj_b.index_select(0, raw_i),
                    A_sgn_raw, unit_W, W_read, g_pre, T_r,
                )
                up_b[raw_i] = up_r
                un_b[raw_i] = un_r
        else:
            up_b, un_b = _run_pairs(ui_b, uj_b, A_sgn, unit_W, W_read, g_pre, T_r)

        if pos_idx is None:
            u_pos_out = up_b
            u_neg_out = un_b
        else:
            u_pos_out[pos_idx] = up_b
            u_neg_out[pos_idx] = un_b

    return u_pos_out, u_neg_out


def _btga_route_scores_layer(
    lt: dict,
    q_union: list[int],
    ov_union: list[int],
) -> np.ndarray:
    """Head-batched exact `neuron-lens` `q_feeds` weighted by RelP `ov_grad` across all live heads
    of a bTGA layer: returns `[Hl, len(q_union), len(ov_union)]` via `(nQ, nO)`-tiled BLAS `bmm`."""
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
    elem_bytes = A.element_size()
    acc_dt = torch.float32 if A.dtype in (torch.float16, torch.bfloat16) else A.dtype
    tile_budget = (32 * 1024 * 1024) if dev.type == "cuda" else _agg_budget_bytes(dev)

    # Check if full batch fits for at least a 1x1 (q, o) tile; otherwise chunk over batch B
    per_qo = max(1, B * Hl * max(T, Tq) * elem_bytes * 2)
    if per_qo <= tile_budget:
        BH = B * Hl
        k_bh = k.transpose(1, 2)
        kap = torch.matmul(k_bh, B_qT.unsqueeze(0)) * inv_sqrt_d          # [B, Hl, T, nQ]
        A_flat = A.reshape(BH, Tq, T)
        ak = torch.bmm(A_flat, kap.reshape(BH, T, nQ)).view(B, Hl, Tq, nQ)
        v_bh = v.transpose(1, 2)                                          # [B, Hl, T, nO]
        o_bh = o.transpose(1, 2)                                          # [B, Hl, Tq, nO]
        w_ov = (sg * go).transpose(1, 2)                                  # [B, Hl, Tq, nO]
        q_bh = q.transpose(1, 2)                                          # [B, Hl, Tq, nQ]

        max_qo = max(1, tile_budget // per_qo)
        if nQ * nO <= max_qo:
            q_tile, o_tile = nQ, nO
        else:
            q_tile = min(nQ, max(1, int(math.isqrt(max_qo * nQ // max(1, nO)))))
            o_tile = max(1, min(nO, max_qo // q_tile))

        out_t = torch.empty((Hl, nQ, nO), dtype=acc_dt, device=dev)
        for q0 in range(0, nQ, q_tile):
            q1 = min(nQ, q0 + q_tile)
            qt = q1 - q0
            kap_q = kap[:, :, :, q0:q1].unsqueeze(-1)
            ak_q = ak[:, :, :, q0:q1].unsqueeze(-1)
            q_q = q_bh[:, :, :, q0:q1].unsqueeze(-1)
            for o0 in range(0, nO, o_tile):
                o1 = min(nO, o0 + o_tile)
                ot = o1 - o0
                kap_v = (kap_q * v_bh[:, :, :, o0:o1].unsqueeze(-2)).reshape(BH, T, qt * ot)
                av = torch.bmm(A_flat, kap_v).view(B, Hl, Tq, qt, ot)
                av.addcmul_(ak_q, o_bh[:, :, :, None, o0:o1], value=-1.0)
                av.mul_(q_q)
                av.mul_(w_ov[:, :, :, None, o0:o1])
                out_t[:, q0:q1, o0:o1] = _tail_agg_tensor(av.abs_().sum(dim=2))
        return out_t.cpu().to(torch.float64).numpy()

    # Very large B*T fallback: stream over batch B
    per_ex = max(1, Hl * max(T, Tq) * nQ * nO * elem_bytes * 2)
    chunk_size = max(1, min(B, _agg_budget_bytes(dev) // per_ex))
    agg = _StreamingTailAgg(B)
    for s0 in range(0, B, chunk_size):
        s1 = min(B, s0 + chunk_size)
        bs = s1 - s0
        bsH = bs * Hl
        k_bh = k[s0:s1].transpose(1, 2)
        kap = torch.matmul(k_bh, B_qT.unsqueeze(0)) * inv_sqrt_d
        v_bh = v[s0:s1].transpose(1, 2)
        A_flat = A[s0:s1].reshape(bsH, Tq, T)
        kap_v = (kap.unsqueeze(-1) * v_bh.unsqueeze(-2)).reshape(bsH, T, nQ * nO)
        av = torch.bmm(A_flat, kap_v).view(bs, Hl, Tq, nQ, nO)
        ak = torch.bmm(A_flat, kap.reshape(bsH, T, nQ)).view(bs, Hl, Tq, nQ)
        av.addcmul_(ak.unsqueeze(-1), o[s0:s1].transpose(1, 2).unsqueeze(-2), value=-1.0)
        av.mul_(q[s0:s1].transpose(1, 2).unsqueeze(-1))
        av.mul_((sg[s0:s1] * go[s0:s1]).transpose(1, 2).unsqueeze(-2))
        agg.update(av.abs_().sum(dim=2))
    return agg.finalize()


def _bgdn_route_scores_layer(
    lt: dict,
    q_union: list[int],
    ov_union: list[int],
    *,
    need_alpha: bool,
    need_beta: bool,
    unrouted_k_per_hl: list[list[int]],
    b_is_eye: bool | None = None,
    b_is_eye_full: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Head-batched exact first-order bGDN intra-head routing across all live heads `Hl`
    in chunked WY form (`C = GDN_WY_CHUNK_SIZE = 64`), eliminating the `T`-step Python loop:
    - `q_sc`: `[Hl, len(q_union), len(ov_union)]` via exact `q_i * (B_h[i] @ S_t)`
    - `a_sc`: `[Hl, len(ov_union)]` via exact division-free WY forward tangent `dS / d(alpha)`
    - `b_sc`: `[Hl, len(ov_union)]` via exact WY forward tangent `dS / d(beta)`
    - `k_scs`: per-head `[len(unrouted_k), len(ov_union)]` via exact WY forward tangent `dS / d(k_j)`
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
    v_ov = lt["v_act"][:, :, :, ov_union]        # [B, T, Hl, nO]
    a_all = lt["alpha"]                          # [B, T, Hl]
    decay_all = lt.get("decay")                  # [B, T, Hl] (saved by relp_trace)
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
    if decay_all is None:
        decay_all = a_all.to(work_dt).clamp_min(1e-30).log()

    da_all = (a_all - a_all.mean(dim=(0, 1), keepdim=True)).to(work_dt) if need_alpha else None
    db_all = (b_all - b_all.mean(dim=(0, 1), keepdim=True)).to(work_dt) if need_beta else None
    has_unrouted = any(unrouted_k_per_hl)
    need_qr = need_alpha or need_beta or has_unrouted

    if b_is_eye_full is None:
        if need_qr:
            eye_d = torch.eye(D, dtype=B_mat.dtype, device=dev).unsqueeze(0).expand(Hl, D, D)
            b_is_eye_full_eff = bool(torch.equal(B_mat, eye_d))
        else:
            b_is_eye_full_eff = False
    else:
        b_is_eye_full_eff = bool(b_is_eye_full)

    B_full = (
        None
        if (not need_qr or b_is_eye_full_eff)
        else B_mat.to(work_dt).contiguous()
    )

    if b_is_eye is None:
        if b_is_eye_full_eff:
            b_is_eye_eff = nQ > 0
            B_q = None
        elif nQ:
            B_q_tmp = B_mat[:, q_union, :].to(work_dt).contiguous()
            b_is_eye_eff = bool(
                torch.equal(
                    B_q_tmp,
                    torch.eye(D, dtype=work_dt, device=dev)[q_union].unsqueeze(0).expand(Hl, nQ, D),
                )
            )
            B_q = None if b_is_eye_eff else B_q_tmp
        else:
            b_is_eye_eff = False
            B_q = None
    else:
        b_is_eye_eff = bool(b_is_eye) and (nQ > 0)
        B_q = None if (b_is_eye_eff or not nQ) else B_mat[:, q_union, :].to(work_dt).contiguous()
    B_q_T = None if B_q is None else B_q.transpose(1, 2).contiguous()  # [Hl, D, nQ]
    B_q_4d = None if B_q is None else B_q.unsqueeze(0)                 # [1, Hl, nQ, D]

    # Full-batch centered unrouted K deltas (computed across all B before chunking for exact parity)
    dk_full: dict[int, torch.Tensor] = {}
    uk_idx_t: dict[int, torch.Tensor] = {}
    if has_unrouted:
        for hi, uk in enumerate(unrouted_k_per_hl):
            if uk:
                kh_u = k_all[:, :, hi, uk].to(work_dt)  # [B, T, nK]
                dk_full[hi] = kh_u - kh_u.mean(dim=0, keepdim=True)
                uk_idx_t[hi] = torch.tensor(uk, dtype=torch.long, device=dev)

    # Size batch chunking to stay comfortably within memory budget
    C_max = min(T, GDN_WY_CHUNK_SIZE)
    elem_bytes = 8 if work_dt == torch.float64 else 4
    n_states = (1 if (T > C_max or is_last_only) else 0) + (int(need_alpha) + int(need_beta) if T > C_max else 0)
    unr_state_elems = (sum(len(uk) for uk in unrouted_k_per_hl) * D * nO) if T > C_max else 0
    per_ex = max(
        1,
        (
            Hl * (4 * C_max * C_max + n_states * D * nO + nQ * nO + 4 * C_max * nO)
            + unr_state_elems
        ) * elem_bytes,
    )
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
    q_tile_budget = (32 * 1024 * 1024) if dev.type == "cuda" else _agg_budget_bytes(dev)

    for s0 in range(0, B, chunk_size):
        s1 = min(B, s0 + chunk_size)
        bs = s1 - s0
        bsH = bs * Hl

        kw = k_all[s0:s1].transpose(1, 2).to(work_dt)       # [bs, Hl, T, D]
        vw = v_ov[s0:s1].transpose(1, 2).to(work_dt)        # [bs, Hl, T, nO]
        gw = decay_all[s0:s1].transpose(1, 2).to(work_dt)   # [bs, Hl, T]
        bw = b_all[s0:s1].transpose(1, 2).to(work_dt)       # [bs, Hl, T]
        qw = q_all[s0:s1].transpose(1, 2).to(work_dt)       # [bs, Hl, Tq, D]
        scale_ov = (
            (inv_rms_o[s0:s1].to(work_dt) * sg_ov[s0:s1].to(work_dt) * go_ov[s0:s1].to(work_dt))
            .transpose(1, 2)
            * inv_sqrt_d
        )  # [bs, Hl, Tq, nO]

        da_w = da_all[s0:s1].transpose(1, 2) if (need_alpha and da_all is not None) else None
        db_w = db_all[s0:s1].transpose(1, 2) if (need_beta and db_all is not None) else None
        if need_qr:
            qr_all = qw if b_is_eye_full_eff else torch.matmul(qw, B_full.unsqueeze(0))  # [bs, Hl, Tq, D]
        else:
            qr_all = None
        q_sel = qw[:, :, :, q_union] if nQ else None        # [bs, Hl, Tq, nQ]

        acc_q = kw.new_zeros(bs, Hl, nQ, nO) if nQ else None
        acc_a = kw.new_zeros(bs, Hl, nO) if need_alpha else None
        acc_b = kw.new_zeros(bs, Hl, nO) if need_beta else None
        acc_k_map: dict[int, torch.Tensor] = {
            hi: kw.new_zeros(bs, len(unrouted_k_per_hl[hi]), nO) for hi in dk_full
        }

        S_in: torch.Tensor | None = None
        dS_a_in: torch.Tensor | None = None
        dS_b_in: torch.Tensor | None = None
        dS_k_in: dict[int, torch.Tensor | None] = {hi: None for hi in dk_full}

        for start in range(0, T, GDN_WY_CHUNK_SIZE):
            end = min(start + GDN_WY_CHUNK_SIZE, T)
            C = end - start
            is_last = end == T
            tril = gdn_tril_mask(C, dev, work_dt)
            strict_tril = tril.tril(-1)

            kc = kw[:, :, start:end]     # [bs, Hl, C, D]
            vc = vw[:, :, start:end]     # [bs, Hl, C, nO]
            gc = gw[:, :, start:end]     # [bs, Hl, C]
            bc = bw[:, :, start:end]     # [bs, Hl, C]

            G = gc.cumsum(dim=-1)        # [bs, Hl, C]
            diff = G.unsqueeze(-1) - G.unsqueeze(-2)
            decay_causal = (diff * tril).exp() * tril       # [bs, Hl, C, C]
            decay_strict = decay_causal * strict_tril       # [bs, Hl, C, C]

            kk = torch.matmul(kc, kc.transpose(-2, -1))     # [bs, Hl, C, C]
            d_kk = decay_strict * kk                        # [bs, Hl, C, C]
            M_wy = bc.unsqueeze(-1) * d_kk                  # strictly lower-tri; diag ignored by unitriangular=True

            need_eG = (S_in is not None) or (not is_last) or (need_alpha and not is_last)
            e_G_1d = G.exp() if need_eG else None
            e_G = e_G_1d.unsqueeze(-1) if (e_G_1d is not None) else None  # [bs, Hl, C, 1]

            if S_in is None:
                k_Sin = None
                rhs_u = bc.unsqueeze(-1) * vc
            else:
                assert e_G is not None
                k_Sin = torch.matmul(kc, S_in)              # [bs, Hl, C, nO]
                rhs_u = bc.unsqueeze(-1) * (vc - e_G * k_Sin)

            U = torch.linalg.solve_triangular(M_wy, rhs_u, upper=False, unitriangular=True)  # [bs, Hl, C, nO]

            # Solve alpha & beta tangents together in one `solve_triangular` when both are active
            d_decay: torch.Tensor | None = None
            d_eG: torch.Tensor | None = None
            dU_a: torch.Tensor | None = None
            dU_b: torch.Tensor | None = None

            rhs_a: torch.Tensor | None = None
            rhs_b: torch.Tensor | None = None
            if need_alpha and da_w is not None:
                da_c = da_w[:, :, start:end]                # [bs, Hl, C]
                # Exact division-free tangent of `decay_causal`: dD = P @ Q, where Q[t, s] = da[t] * P[t-1, s]
                Q_a = torch.zeros_like(decay_causal)
                if C > 1:
                    Q_a[:, :, 1:, :] = da_c[:, :, 1:, None] * decay_causal[:, :, :-1, :]
                d_decay = torch.matmul(decay_causal, Q_a)   # [bs, Hl, C, C], strictly lower-tri
                dM_a = (bc.unsqueeze(-1) * d_decay) * kk
                rhs_a = -torch.matmul(dM_a, U)
                if S_in is not None or not is_last:
                    assert e_G_1d is not None
                    eG_prev = torch.ones_like(da_c)
                    if C > 1:
                        eG_prev[:, :, 1:] = e_G_1d[:, :, :-1]
                    d_eG = torch.matmul(decay_causal, (da_c * eG_prev).unsqueeze(-1))  # [bs, Hl, C, 1]
                if S_in is not None:
                    assert d_eG is not None and e_G is not None and k_Sin is not None and dS_a_in is not None
                    rhs_a = rhs_a - bc.unsqueeze(-1) * (d_eG * k_Sin + e_G * torch.matmul(kc, dS_a_in))

            if need_beta and db_w is not None:
                db_c = db_w[:, :, start:end]                # [bs, Hl, C]
                # Exact residual R = V - e_G * (K @ S_in) - (decay_strict * K K^T) @ U (zero singularity at beta=0)
                R = vc - torch.matmul(d_kk, U)
                if k_Sin is not None and e_G is not None:
                    R = R - e_G * k_Sin
                rhs_b = db_c.unsqueeze(-1) * R
                if dS_b_in is not None:
                    assert e_G is not None
                    rhs_b = rhs_b - bc.unsqueeze(-1) * (e_G * torch.matmul(kc, dS_b_in))

            if rhs_a is not None and rhs_b is not None:
                dU_ab = torch.linalg.solve_triangular(
                    M_wy, torch.cat((rhs_a, rhs_b), dim=-1), upper=False, unitriangular=True
                )
                dU_a, dU_b = dU_ab.split(nO, dim=-1)
            elif rhs_a is not None:
                dU_a = torch.linalg.solve_triangular(M_wy, rhs_a, upper=False, unitriangular=True)
            elif rhs_b is not None:
                dU_b = torch.linalg.solve_triangular(M_wy, rhs_b, upper=False, unitriangular=True)

            # Accumulate outputs if this chunk contains queried positions
            do_emit = (not is_last_only) or is_last
            if do_emit:
                if is_last_only:
                    w_ov_last = scale_ov[:, :, 0, :]        # [bs, Hl, nO]
                    end_dec_last = decay_causal[:, :, -1, :].unsqueeze(-1)  # [bs, Hl, C, 1]
                    if nQ and q_sel is not None and acc_q is not None:
                        S_last = torch.matmul(kc.transpose(-2, -1), end_dec_last * U)
                        if S_in is not None:
                            assert e_G_1d is not None
                            S_last = e_G_1d[:, :, -1:, None] * S_in + S_last
                        if b_is_eye_eff:
                            BS_last = S_last[:, :, q_union, :]
                        else:
                            assert B_q_4d is not None
                            BS_last = torch.matmul(B_q_4d, S_last)
                        acc_q.add_((q_sel[:, :, 0, :].unsqueeze(-1) * BS_last * w_ov_last.unsqueeze(2)).abs())

                    if need_qr and qr_all is not None:
                        qr_last = qr_all[:, :, 0:1, :]      # [bs, Hl, 1, D]
                        qK_last = torch.matmul(qr_last, kc.transpose(-2, -1))  # [bs, Hl, 1, C]
                        a_last = decay_causal[:, :, -1:, :] * qK_last          # [bs, Hl, 1, C]
                        if need_alpha and acc_a is not None and dU_a is not None and d_decay is not None:
                            oa = (
                                torch.matmul(d_decay[:, :, -1:, :] * qK_last, U)
                                + torch.matmul(a_last, dU_a)
                            ).squeeze(2)
                            if S_in is not None and dS_a_in is not None and d_eG is not None and e_G_1d is not None:
                                oa = oa + (
                                    d_eG[:, :, -1:, :] * torch.matmul(qr_last, S_in)
                                    + e_G_1d[:, :, -1:, None] * torch.matmul(qr_last, dS_a_in)
                                ).squeeze(2)
                            acc_a.add_((oa * w_ov_last).abs())
                        if need_beta and acc_b is not None and dU_b is not None:
                            ob = torch.matmul(a_last, dU_b).squeeze(2)
                            if dS_b_in is not None and e_G_1d is not None:
                                ob = ob + (e_G_1d[:, :, -1:, None] * torch.matmul(qr_last, dS_b_in)).squeeze(2)
                            acc_b.add_((ob * w_ov_last).abs())
                else:
                    w_ov_c = scale_ov[:, :, start:end, :]   # [bs, Hl, C, nO]
                    if nQ and q_sel is not None and acc_q is not None:
                        # Pre-project K_tilde = K @ B_q^T ONCE per chunk instead of T matmuls of B_q @ S_t
                        if b_is_eye_eff:
                            K_tilde = kc[:, :, :, q_union]  # [bs, Hl, C, nQ]
                        else:
                            assert B_q_T is not None
                            K_tilde = torch.matmul(kc, B_q_T.unsqueeze(0))  # [bs, Hl, C, nQ]
                        BS_in = None
                        if S_in is not None:
                            if b_is_eye_eff:
                                BS_in = S_in[:, :, q_union, :]
                            else:
                                assert B_q_4d is not None
                                BS_in = torch.matmul(B_q_4d, S_in)          # [bs, Hl, nQ, nO]

                        dc_flat = decay_causal.reshape(bsH, C, C)
                        kt_flat = K_tilde.reshape(bsH, C, nQ)
                        u_flat = U.reshape(bsH, C, nO)
                        q_sel_c = q_sel[:, :, start:end, :]                 # [bs, Hl, C, nQ]
                        per_qo = max(1, bsH * C * elem_bytes * 2)
                        max_qo = max(1, q_tile_budget // per_qo)
                        if nQ * nO <= max_qo:
                            qt_sz, ot_sz = nQ, nO
                        else:
                            qt_sz = min(nQ, max(1, int(math.isqrt(max_qo * nQ // max(1, nO)))))
                            ot_sz = max(1, min(nO, max_qo // qt_sz))
                        for q0 in range(0, nQ, qt_sz):
                            q1 = min(nQ, q0 + qt_sz)
                            qt = q1 - q0
                            kt_q = kt_flat[:, :, q0:q1].unsqueeze(-1)
                            q_q = q_sel_c[:, :, :, q0:q1].unsqueeze(-1)
                            for o0 in range(0, nO, ot_sz):
                                o1 = min(nO, o0 + ot_sz)
                                ot = o1 - o0
                                ku = (kt_q * u_flat[:, :, o0:o1].unsqueeze(-2)).reshape(bsH, C, qt * ot)
                                bs_tile = torch.bmm(dc_flat, ku).view(bs, Hl, C, qt, ot)
                                if BS_in is not None and e_G is not None:
                                    bs_tile.addcmul_(e_G.unsqueeze(-1), BS_in[:, :, None, q0:q1, o0:o1])
                                bs_tile.mul_(q_q)
                                bs_tile.mul_(w_ov_c[:, :, :, None, o0:o1])
                                acc_q[:, :, q0:q1, o0:o1].add_(bs_tile.abs_().sum(dim=2))

                    if need_qr and qr_all is not None:
                        qr_c = qr_all[:, :, start:end, :]                   # [bs, Hl, C, D]
                        qK_c = torch.matmul(qr_c, kc.transpose(-2, -1))     # [bs, Hl, C, C]
                        a_c = decay_causal * qK_c                           # [bs, Hl, C, C]
                        if need_alpha and acc_a is not None and dU_a is not None and d_decay is not None:
                            oa = torch.matmul(d_decay * qK_c, U) + torch.matmul(a_c, dU_a)
                            if S_in is not None and dS_a_in is not None and d_eG is not None and e_G is not None:
                                oa = oa + d_eG * torch.matmul(qr_c, S_in) + e_G * torch.matmul(qr_c, dS_a_in)
                            acc_a.add_((oa * w_ov_c).abs().sum(dim=2))
                        if need_beta and acc_b is not None and dU_b is not None:
                            ob = torch.matmul(a_c, dU_b)
                            if dS_b_in is not None and e_G is not None:
                                ob = ob + e_G * torch.matmul(qr_c, dS_b_in)
                            acc_b.add_((ob * w_ov_c).abs().sum(dim=2))

            # Unrouted K exact WY tangent (tiled over nK to bound `[bs, kt, C, C]` scratch)
            if has_unrouted and qr_all is not None:
                end_dec_all = decay_causal[:, :, -1, :].unsqueeze(-1) if not is_last else None
                for hi, dk_hi in dk_full.items():
                    uk = unrouted_k_per_hl[hi]
                    nK = len(uk)
                    kc_h = kc[:, hi]                         # [bs, C, D]
                    bc_h = bc[:, hi]                         # [bs, C]
                    dc_h = decay_causal[:, hi]               # [bs, C, C]
                    ds_h = decay_strict[:, hi]               # [bs, C, C]
                    M_h = M_wy[:, hi]                        # [bs, C, C]
                    U_h = U[:, hi]                           # [bs, C, nO]
                    eG_h = e_G[:, hi] if e_G is not None else None
                    S_in_h = S_in[:, hi] if S_in is not None else None
                    dSk_in_h = dS_k_in[hi]                   # [bs, nK, D, nO] or None
                    dSk_next_parts: list[torch.Tensor] | None = [] if not is_last else None

                    if do_emit:
                        if is_last_only:
                            qr_h = qr_all[:, hi, 0:1, :]     # [bs, 1, D]
                            qK_h = torch.matmul(qr_h, kc_h.transpose(-2, -1))
                            a_h = dc_h[:, -1:, :] * qK_h     # [bs, 1, C]
                            end_dec_U_h = dc_h[:, -1, :].unsqueeze(-1) * U_h  # [bs, C, nO]
                            w_ov_h = scale_ov[:, hi, 0, :].unsqueeze(1)       # [bs, 1, nO]
                        else:
                            qr_h = qr_all[:, hi, start:end, :]                # [bs, C, D]
                            qK_h = torch.matmul(qr_h, kc_h.transpose(-2, -1))
                            a_h = dc_h * qK_h                                 # [bs, C, C]
                            w_ov_h = scale_ov[:, hi, start:end, :].unsqueeze(1)  # [bs, 1, C, nO]

                    k_tile = max(1, min(nK, 16))
                    dk_c_all = dk_hi[s0:s1, start:end, :]    # [bs, C, nK]
                    uk_t_all = uk_idx_t[hi]
                    for k0 in range(0, nK, k_tile):
                        k1 = min(nK, k0 + k_tile)
                        kt = k1 - k0
                        uk_sub = uk_t_all[k0:k1]
                        dk_t = dk_c_all[:, :, k0:k1].transpose(1, 2)          # [bs, kt, C]
                        k_uk_t = kc_h.index_select(2, uk_sub).transpose(1, 2) # [bs, kt, C]
                        dKK = dk_t.unsqueeze(-1) * k_uk_t.unsqueeze(-2) + k_uk_t.unsqueeze(-1) * dk_t.unsqueeze(-2)
                        dM_k = (bc_h[:, None, :, None] * ds_h[:, None, :, :]) * dKK  # [bs, kt, C, C]
                        rhs_k = -torch.matmul(dM_k, U_h.unsqueeze(1))                # [bs, kt, C, nO]
                        if S_in_h is not None and eG_h is not None:
                            s_row = S_in_h.index_select(1, uk_sub)                   # [bs, kt, nO]
                            term_in = dk_t.unsqueeze(-1) * s_row.unsqueeze(2)        # [bs, kt, C, nO]
                            if dSk_in_h is not None:
                                term_in = term_in + torch.matmul(kc_h.unsqueeze(1), dSk_in_h[:, k0:k1])
                            rhs_k = rhs_k - (bc_h[:, None, :, None] * eG_h.unsqueeze(1)) * term_in
                        dU_k = torch.linalg.solve_triangular(
                            M_h.unsqueeze(1), rhs_k, upper=False, unitriangular=True
                        )  # [bs, kt, C, nO]

                        if do_emit:
                            if is_last_only:
                                qr_uk = qr_h[:, 0, :].index_select(1, uk_sub)        # [bs, kt]
                                ok = (
                                    qr_uk.unsqueeze(-1) * torch.matmul(dk_t, end_dec_U_h)
                                    + torch.matmul(a_h.unsqueeze(1), dU_k).squeeze(2)
                                )
                                if dSk_in_h is not None and e_G_1d is not None:
                                    ok = ok + (
                                        e_G_1d[:, hi, -1:, None]
                                        * torch.matmul(qr_h.unsqueeze(1), dSk_in_h[:, k0:k1]).squeeze(2)
                                    )
                                acc_k_map[hi][:, k0:k1, :].add_((ok * w_ov_h).abs())
                            else:
                                qr_uk = qr_h.index_select(2, uk_sub).transpose(1, 2) # [bs, kt, C]
                                dk_U = dk_t.unsqueeze(-1) * U_h.unsqueeze(1)         # [bs, kt, C, nO]
                                ok = (
                                    qr_uk.unsqueeze(-1) * torch.matmul(dc_h.unsqueeze(1), dk_U)
                                    + torch.matmul(a_h.unsqueeze(1), dU_k)
                                )
                                if dSk_in_h is not None and eG_h is not None:
                                    ok = ok + eG_h.unsqueeze(1) * torch.matmul(qr_h.unsqueeze(1), dSk_in_h[:, k0:k1])
                                acc_k_map[hi][:, k0:k1, :].add_((ok * w_ov_h).abs().sum(dim=2))

                        if dSk_next_parts is not None and end_dec_all is not None and e_G_1d is not None:
                            ed_h = end_dec_all[:, hi]                                # [bs, C, 1]
                            dSk_tile = torch.matmul(kc_h.transpose(-2, -1).unsqueeze(1), ed_h.unsqueeze(1) * dU_k)
                            if dSk_in_h is not None:
                                dSk_tile = e_G_1d[:, hi, -1:, None, None] * dSk_in_h[:, k0:k1] + dSk_tile
                            inj_row = torch.matmul(dk_t, ed_h * U_h)                 # [bs, kt, nO]
                            dSk_tile[:, torch.arange(kt, device=dev), uk_sub, :] += inj_row
                            dSk_next_parts.append(dSk_tile)

                    if dSk_next_parts is not None:
                        dS_k_in[hi] = dSk_next_parts[0] if len(dSk_next_parts) == 1 else torch.cat(dSk_next_parts, dim=1)

            # Propagate end-of-chunk states only when more chunks follow
            if not is_last:
                assert e_G_1d is not None
                e_end = e_G_1d[:, :, -1:, None]             # [bs, Hl, 1, 1]
                end_dec = decay_causal[:, :, -1, :].unsqueeze(-1)  # [bs, Hl, C, 1]
                kc_T = kc.transpose(-2, -1)                 # [bs, Hl, D, C]
                S_write = torch.matmul(kc_T, end_dec * U)
                S_next = S_write if S_in is None else (e_end * S_in + S_write)

                if need_alpha and dU_a is not None and d_decay is not None and d_eG is not None:
                    d_end_dec = d_decay[:, :, -1, :].unsqueeze(-1)
                    dS_a_write = torch.matmul(kc_T, d_end_dec * U + end_dec * dU_a)
                    if S_in is None or dS_a_in is None:
                        dS_a_in = dS_a_write
                    else:
                        dS_a_in = d_eG[:, :, -1:, :] * S_in + e_end * dS_a_in + dS_a_write
                if need_beta and dU_b is not None:
                    dS_b_write = torch.matmul(kc_T, end_dec * dU_b)
                    dS_b_in = dS_b_write if dS_b_in is None else (e_end * dS_b_in + dS_b_write)
                S_in = S_next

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
    prepared: PreparedListing | None = None,
    trace_bgdn_route: bool = True,
):
    """Trace RelP nodes and real causal edges (`k/q/a/b/v/gate/up/output`, bilinear `K -> Q`,
    and intra-head `Q/ALPHA/BETA -> OV` routing) directly on any `Listing` — including
    heterogeneous `(H_l, D_l)`, `block-routing` banked depth residuals, signed traffic splits,
    and single-prompt (`B == 1`) / siphonophore zooid tracing."""
    if prepared is not None:
        dev = prepared.device if device is None else torch.device(device)
        dt = prepared.dtype if dtype is None else dtype
        if dev.type == "mps" and dt == torch.float64:
            dt = torch.float32
        use_prep = (prepared.device == dev) and (prepared.dtype == dt)
        prep_eff = prepared if use_prep else None
    else:
        dev, dt = resolve_eval_device_dtype(device, dtype, fallback_device=x.device, work_size=x.numel() * lst.d)
        use_prep = False
        prep_eff = None

    x_dev = x.to(dev) if x.device != dev else x
    pm_dev = None if pos_mask is None else pos_mask.to(dev)
    B_in, T_in = int(x_dev.shape[0]), int(x_dev.shape[1])
    single_prompt = B_in == 1

    need_logits = bool(return_trace or (ref_logits is not None))
    need_preds = False

    with torch.enable_grad():
        scores, trace = relp_trace(
            lst,
            x_dev,
            scalar=scalar,
            dtype=dt,
            device=dev,
            need_logits=need_logits,
            need_preds=need_preds,
            pos_mask=pm_dev,
            target_tokens=target_tokens,
            target_site=target_site,
            prepared=prep_eff,
        )

    circuit_kl: float | None = None
    circuit_tail_kl: float | None = None
    circuit_score: float | None = None
    if ref_logits is None:
        if scalar:
            circuit_score = 1.0
        else:
            circuit_kl = 0.0
            circuit_tail_kl = 0.0
    elif scalar:
        logits = trace["logits"]
        assert logits is not None
        circuit_score = scalar_score(ref_logits.to(device=dev, dtype=logits.dtype), logits)
    else:
        logits = trace["logits"]
        assert logits is not None
        circuit_kl, circuit_tail_kl = kl_divergence(ref_logits.to(device=dev), logits)

    d = lst.d
    L, M = lst.n_layers, lst.mlp_dim
    use_br = lst.routing_block_size > 0
    K_br = lst.routing_block_size
    T_ = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)

    # Vectorized per-layer liveness masks & O(N) integer-indexed unit budgeting (zero wasted string formatting)
    layer_masks = _layer_live_masks(lst)
    nodes_out, kept_a, kept_b, kept_k, kept_q, kept_ov, kept_mlp, n_up_total = _select_kept_units(
        lst, layer_masks, scores, unit_budget, include_units
    )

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

    # Pre-allocated contiguous upstream buffers (eliminates repeated torch.cat + unit_rw expansion)
    up_names: list[str] = []
    up_cent_buf: torch.Tensor | None = (
        torch.empty((B_in, T_in, n_up_total), dtype=dt, device=dev) if n_up_total > 0 else None
    )
    up_W_buf: torch.Tensor | None = (
        torch.empty((n_up_total, d), dtype=dt, device=dev) if n_up_total > 0 else None
    )
    up_raw_parts: list[torch.Tensor] = []
    bank_ranges: list[tuple[int, int, int]] = []  # contiguous (start, end, bank_id) ranges (<= 5 entries)
    n_up = 0

    def _append_up_block(names: list[str], act_blk: torch.Tensor, W_blk: torch.Tensor, bank_id: int) -> None:
        nonlocal n_up
        k = len(names)
        if k == 0:
            return
        assert up_cent_buf is not None and up_W_buf is not None
        up_names.extend(names)
        cent_blk = act_blk if single_prompt else (act_blk - act_blk.mean(dim=0, keepdim=True))
        if act_blk.shape[1] == T_in:
            up_cent_buf[:, :, n_up : n_up + k] = cent_blk
        else:
            up_cent_buf[:, -1:, n_up : n_up + k] = cent_blk
        up_W_buf[n_up : n_up + k] = W_blk
        up_raw_parts.append(act_blk)
        if bank_ranges and bank_ranges[-1][2] == bank_id:
            bank_ranges[-1] = (bank_ranges[-1][0], n_up + k, bank_id)
        else:
            bank_ranges.append((n_up, n_up + k, bank_id))
        n_up += k

    def _up_tensors(
        target_T: int,
    ) -> tuple[torch.Tensor | None, Callable[[], torch.Tensor | None] | None, torch.Tensor | None]:
        if n_up == 0:
            return None, None, None
        assert up_cent_buf is not None and up_W_buf is not None
        n_snap = n_up
        raw_snap = list(up_raw_parts)
        u_cent = up_cent_buf[:, :, :n_snap] if target_T == T_in else up_cent_buf[:, -1:, :n_snap]
        return (
            u_cent,
            lambda rs=raw_snap, tT=target_T: (
                _slice_t(rs[0], tT)
                if len(rs) == 1
                else torch.cat([_slice_t(a, tT) for a in rs], dim=-1)
            ),
            up_W_buf[:n_snap],
        )

    def _bank_rw_for(
        rw: torch.Tensor | None,
        dst_bank: int | None,
        n_up_cur: int,
    ) -> tuple[torch.Tensor | None, list[tuple[int, int, torch.Tensor]] | None]:
        """Map per-source router weights `[N_src, B, T]` to `(emb_rw, contiguous bank_rw_slices)`."""
        if not use_br or rw is None:
            return None, None
        emb_rw = rw[0].unsqueeze(-1)
        if n_up_cur == 0:
            return emb_rw, None
        n_src = rw.shape[0]
        slices: list[tuple[int, int, torch.Tensor]] = []
        for s0, s1, b in bank_ranges:
            if s0 >= n_up_cur:
                break
            s1_eff = min(s1, n_up_cur)
            slot = (n_src - 1) if (dst_bank is not None and b == dst_bank) else min(b, n_src - 1)
            slices.append((s0, s1_eff, rw[slot].unsqueeze(-1)))
        return emb_rw, slices

    def _emit_normalized_residual(
        tgt_names: list[str],
        tgt_sides: list[str],
        e_sc: torch.Tensor,
        u_sc: torch.Tensor,
        u_names_snap: list[str],
        e_pos: torch.Tensor | None = None,
        e_neg: torch.Tensor | None = None,
        sgn_blocks: list[dict] | None = None,
    ) -> None:
        if not tgt_names:
            return
        tgt_id_map: dict[str, int] = {}
        col_to_tgt: list[int] = []
        for tname in tgt_names:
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

        n_e = int(ei_t.shape[0])
        n_u = int(ui_t.shape[0])
        if n_e + n_u == 0:
            return

        # Deferred sparse signed pass ONLY on surviving edges + on-device rounding before single transfer
        has_sgn = bool(signed and (e_pos is not None) and (e_neg is not None))
        val_parts = [e_vals_t, e_shs_t, u_vals_t, u_shs_t]
        if has_sgn:
            assert e_pos is not None and e_neg is not None
            ep_s = e_pos[ei_t, ej_t] if n_e > 0 else torch.empty(0, dtype=acc_dt, device=dev)
            en_s = e_neg[ei_t, ej_t] if n_e > 0 else torch.empty(0, dtype=acc_dt, device=dev)
            if n_u > 0 and sgn_blocks:
                up_s, un_s = _sparse_unit_signed_scores(ui_t, uj_t, sgn_blocks, acc_dt)
            else:
                up_s = un_s = torch.zeros(n_u, dtype=acc_dt, device=dev)
            all_p = torch.cat((ep_s, up_s), dim=0)
            all_n = torch.cat((en_s, un_s), dim=0)
            tot_s = all_p + all_n
            valid_s = tot_s > 1e-12
            safe_s = tot_s.clamp_min(1e-12)
            # Round to 1e4 integers on-device so fp32->fp64 transfer avoids division artifacts
            pf_i4 = torch.where(valid_s, torch.round((all_p / safe_s) * 10000.0), torch.full_like(tot_s, 5000.0))
            sg_i4 = torch.where(valid_s, torch.round(((all_p - all_n) / safe_s) * 10000.0), torch.zeros_like(tot_s))
            val_parts.extend((pf_i4, sg_i4))

        idx_cpu = torch.cat((ei_t, ej_t, ui_t, uj_t), dim=0).cpu().tolist()
        val_t_cpu = torch.cat(val_parts, dim=0).cpu().to(torch.float64)
        n_tot_e = n_e + n_u
        if has_sgn:
            off_s = 2 * n_tot_e
            val_t_cpu[off_s:] /= 10000.0
        val_cpu = val_t_cpu.tolist()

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
            epf_l = val_cpu[off : off + n_e]; off += n_e
            upf_l = val_cpu[off : off + n_u]; off += n_u
            esg_l = val_cpu[off : off + n_e]; off += n_e
            usg_l = val_cpu[off : off + n_u]
            if n_e:
                edges.extend([
                    {
                        "source": emb_names[ei_i],
                        "target": tgt_names[ej_i],
                        "side": tgt_sides[ej_i],
                        "share": sh,
                        "score": val,
                        "drop": sh,
                        "pos_frac": pf,
                        "sign": sg,
                    }
                    for ei_i, ej_i, val, sh, pf, sg in zip(ei_l, ej_l, ev_l, es_l, epf_l, esg_l)
                ])
            if n_u:
                edges.extend([
                    {
                        "source": u_names_snap[ui_i],
                        "target": tgt_names[uj_i],
                        "side": tgt_sides[uj_i],
                        "share": sh,
                        "score": val,
                        "drop": sh,
                        "pos_frac": pf,
                        "sign": sg,
                    }
                    for ui_i, uj_i, val, sh, pf, sg in zip(ui_l, uj_l, uv_l, us_l, upf_l, usg_l)
                ])
        else:
            if n_e:
                edges.extend([
                    {
                        "source": emb_names[ei_i],
                        "target": tgt_names[ej_i],
                        "side": tgt_sides[ej_i],
                        "share": sh,
                        "score": val,
                        "drop": sh,
                    }
                    for ei_i, ej_i, val, sh in zip(ei_l, ej_l, ev_l, es_l)
                ])
            if n_u:
                edges.extend([
                    {
                        "source": u_names_snap[ui_i],
                        "target": tgt_names[uj_i],
                        "side": tgt_sides[uj_i],
                        "share": sh,
                        "score": val,
                        "drop": sh,
                    }
                    for ui_i, uj_i, val, sh in zip(ui_l, uj_l, uv_l, us_l)
                ])

    edges: list[dict] = []

    with torch.no_grad():
        for l, ly in enumerate(lst.layers):
            dh_l = ly.head_dim
            lt = trace["layers"][l]
            lh: list[int] = lt["lh"]
            lm_l = layer_masks[l]
            pl = prep_eff.layers[l] if use_prep and prep_eff is not None else None
            l_bank = (1 + (l // K_br)) if use_br else 0

            # 1a. Mixer residual read edges (k, q, v, gate, plus a/b on bGDN)
            if lh:
                inv_rms_a = lt["inv_rms_attn"]
                T_full = inv_rms_a.shape[1]
                T_q = lt["g_g_pre"].shape[1]
                n_up_snap = n_up
                u_names_snap = up_names[:n_up_snap]
                emb_rw_a, bank_rw_a = _bank_rw_for(lt.get("attn_rw"), l_bank, n_up_snap)

                a_kept_l = kept_a[l]
                b_kept_l = kept_b[l]
                k_kept_l = kept_k[l]
                q_kept_l = kept_q[l]
                ov_kept_l = kept_ov[l]
                k_any_m = lm_l["k_any"]
                q_any_m = lm_l["q_any"]
                ov_v_m = lm_l["ov_v"]
                ov_g_m = lm_l["ov_g"]
                a_any_m = lm_l["a_any"]
                b_any_m = lm_l["b_any"]

                # Device-resident weight tables from `prepared` when available (zero H2D re-upload!)
                Hl = len(lh)
                HlD = Hl * dh_l
                use_pl_btga = (
                    ly.mixer == "btga"
                    and pl is not None
                    and Hl == ly.heads
                    and pl.W_qg is not None
                    and pl.W_kv is not None
                    and pl.Wo is not None
                )
                use_pl_bgdn = (
                    ly.mixer == "bgdn"
                    and pl is not None
                    and Hl == len(pl.live_heads)
                    and pl.W_all_sub is not None
                    and pl.W_g_sub is not None
                    and pl.Wo_sub is not None
                )

                full_t_names: list[str] = []
                full_t_sides: list[str] = []
                full_W_parts: list[torch.Tensor] = []
                full_g_parts: list[torch.Tensor] = []

                q_t_names: list[str] = []
                q_t_sides: list[str] = []
                q_W_parts: list[torch.Tensor] = []
                q_g_parts: list[torch.Tensor] = []

                def _add_side_group(
                    g_src: torch.Tensor,
                    s_names: list[str],
                    s_side: str,
                    s_cols: list[int],
                    w_dev_src: torch.Tensor | None,
                    w_np_rows: list[np.ndarray] | None,
                ) -> None:
                    if not s_cols:
                        return
                    col_idx_t = torch.tensor(s_cols, dtype=torch.long, device=dev)
                    g_sel = g_src.index_select(2, col_idx_t)
                    w_sel = (
                        w_dev_src.index_select(0, col_idx_t)
                        if w_dev_src is not None
                        else T_(np.stack(w_np_rows, axis=0))
                    )
                    if g_src.shape[1] == T_full and T_full != T_q:
                        full_t_names.extend(s_names)
                        full_t_sides.extend([s_side] * len(s_names))
                        full_W_parts.append(w_sel)
                        full_g_parts.append(g_sel)
                    else:
                        q_t_names.extend(s_names)
                        q_t_sides.extend([s_side] * len(s_names))
                        q_W_parts.append(w_sel)
                        q_g_parts.append(g_sel)

                a_names: list[str] = []
                a_cols: list[int] = []
                a_W_np: list[np.ndarray] = []
                b_names: list[str] = []
                b_cols: list[int] = []
                b_W_np: list[np.ndarray] = []
                k_names: list[str] = []
                k_cols: list[int] = []
                k_W_np: list[np.ndarray] = []
                q_s_names: list[str] = []
                q_s_cols: list[int] = []
                q_s_W_np: list[np.ndarray] = []
                v_names: list[str] = []
                v_cols: list[int] = []
                v_W_np: list[np.ndarray] = []
                g_names: list[str] = []
                g_cols: list[int] = []
                g_W_np: list[np.ndarray] = []

                k_kept_h: list[list[int]] = []
                q_kept_h: list[list[int]] = []
                ov_kept_h: list[list[int]] = []

                for hl_pos, h in enumerate(lh):
                    if ly.mixer == "bgdn":
                        if (h in a_kept_l) and a_any_m is not None and a_any_m[h]:
                            a_names.append(f"L{l} ALPHA {h}")
                            a_cols.append(hl_pos)
                            if not use_pl_bgdn:
                                a_W_np.append(ly.a_read[h])
                        if (h in b_kept_l) and b_any_m is not None and b_any_m[h]:
                            b_names.append(f"L{l} BETA {h}")
                            b_cols.append(hl_pos)
                            if not use_pl_bgdn:
                                b_W_np.append(ly.b_read[h])
                    base_col = hl_pos * dh_l
                    ks_h = k_kept_l.get(h, [])
                    qs_h = q_kept_l.get(h, [])
                    os_h = ov_kept_l.get(h, [])
                    k_kept_h.append(ks_h)
                    q_kept_h.append(qs_h)
                    ov_kept_h.append(os_h)

                    need_np = not (use_pl_btga or use_pl_bgdn)
                    if ks_h:
                        ka_h = k_any_m[h]
                        for c in ks_h:
                            if ka_h[c]:
                                k_names.append(f"L{l} K {h}.{c}")
                                k_cols.append(base_col + c)
                                if need_np:
                                    k_W_np.append(ly.k[h, c])
                    if qs_h:
                        qa_h = q_any_m[h]
                        for c in qs_h:
                            if qa_h[c]:
                                q_s_names.append(f"L{l} Q {h}.{c}")
                                q_s_cols.append(base_col + c)
                                if need_np:
                                    q_s_W_np.append(ly.q[h, c])
                    if os_h:
                        ovv_h = ov_v_m[h]
                        ovg_h = ov_g_m[h]
                        for c in os_h:
                            ov_nm = f"L{l} OV {h}.{c}"
                            col = base_col + c
                            if ovv_h[c]:
                                v_names.append(ov_nm)
                                v_cols.append(col)
                                if need_np:
                                    v_W_np.append(ly.ov[h, c, 1])
                            if ovg_h[c]:
                                g_names.append(ov_nm)
                                g_cols.append(col)
                                if need_np:
                                    g_W_np.append(ly.ov[h, c, 0])

                if ly.mixer == "bgdn":
                    w_q_src = pl.W_all_sub[:HlD] if (use_pl_bgdn and pl is not None and pl.W_all_sub is not None) else None
                    w_k_src = pl.W_all_sub[HlD : 2 * HlD] if (use_pl_bgdn and pl is not None and pl.W_all_sub is not None) else None
                    w_v_src = pl.W_all_sub[2 * HlD : 3 * HlD] if (use_pl_bgdn and pl is not None and pl.W_all_sub is not None) else None
                    w_a_src = pl.W_all_sub[3 * HlD : 3 * HlD + Hl] if (use_pl_bgdn and pl is not None and pl.W_all_sub is not None) else None
                    w_b_src = pl.W_all_sub[3 * HlD + Hl :] if (use_pl_bgdn and pl is not None and pl.W_all_sub is not None) else None
                    w_g_src = pl.W_g_sub if (use_pl_bgdn and pl is not None) else None
                    _add_side_group(lt["g_a_pre"], a_names, "a", a_cols, w_a_src, a_W_np)
                    _add_side_group(lt["g_b_pre"], b_names, "b", b_cols, w_b_src, b_W_np)
                else:
                    w_q_src = pl.W_qg[:HlD] if (use_pl_btga and pl is not None and pl.W_qg is not None) else None
                    w_g_src = pl.W_qg[HlD:] if (use_pl_btga and pl is not None and pl.W_qg is not None) else None
                    w_k_src = pl.W_kv[:HlD] if (use_pl_btga and pl is not None and pl.W_kv is not None) else None
                    w_v_src = pl.W_kv[HlD:] if (use_pl_btga and pl is not None and pl.W_kv is not None) else None

                _add_side_group(lt["g_k_pre"], k_names, "k", k_cols, w_k_src, k_W_np)
                _add_side_group(lt["g_q_pre"], q_s_names, "q", q_s_cols, w_q_src, q_s_W_np)
                _add_side_group(lt["g_v_pre"], v_names, "v", v_cols, w_v_src, v_W_np)
                _add_side_group(lt["g_g_pre"], g_names, "gate", g_cols, w_g_src, g_W_np)

                comb_names: list[str] = []
                comb_sides: list[str] = []
                e_parts: list[torch.Tensor] = []
                u_parts: list[torch.Tensor] = []
                ep_parts: list[torch.Tensor] = []
                en_parts: list[torch.Tensor] = []
                sgn_blocks: list[dict] = []
                for t_nms, t_sds, w_parts, g_parts in (
                    (full_t_names, full_t_sides, full_W_parts, full_g_parts),
                    (q_t_names, q_t_sides, q_W_parts, q_g_parts),
                ):
                    if not t_nms:
                        continue
                    g_cat = g_parts[0] if len(g_parts) == 1 else torch.cat(g_parts, dim=-1)
                    W_cat = w_parts[0] if len(w_parts) == 1 else torch.cat(w_parts, dim=0)
                    u_cent, u_raw_fn, u_W = _up_tensors(g_cat.shape[1])
                    e_b, u_b, ep_b, en_b, sgn_ctx = _residual_block_scores_t(
                        emb_cent=emb_cent,
                        emb_raw=emb_raw,
                        unit_cent=u_cent,
                        unit_raw=u_raw_fn,
                        unit_W=u_W,
                        inv_rms=inv_rms_a,
                        W_read=W_cat,
                        g_pre=g_cat,
                        emb_rw=emb_rw_a,
                        bank_rw_slices=bank_rw_a,
                        signed=signed,
                    )
                    comb_names.extend(t_nms)
                    comb_sides.extend(t_sds)
                    e_parts.append(e_b)
                    u_parts.append(u_b)
                    if signed:
                        assert ep_b is not None and en_b is not None
                        ep_parts.append(ep_b)
                        en_parts.append(en_b)
                        if sgn_ctx is not None:
                            sgn_blocks.append(sgn_ctx)
                if comb_names:
                    _emit_normalized_residual(
                        comb_names,
                        comb_sides,
                        e_parts[0] if len(e_parts) == 1 else torch.cat(e_parts, dim=1),
                        u_parts[0] if len(u_parts) == 1 else torch.cat(u_parts, dim=1),
                        u_names_snap,
                        e_pos=(ep_parts[0] if len(ep_parts) == 1 else torch.cat(ep_parts, dim=1)) if signed else None,
                        e_neg=(en_parts[0] if len(en_parts) == 1 else torch.cat(en_parts, dim=1)) if signed else None,
                        sgn_blocks=sgn_blocks if signed else None,
                    )
                sgn_blocks.clear()

                # 2. Bilinear K -> Q edges (B_h) across all live heads (NumPy vectorized)
                k_has_q_h: list[set[int]] = []
                for hl_pos, h in enumerate(lh):
                    k_kept = k_kept_h[hl_pos]
                    q_kept = q_kept_h[hl_pos]
                    k_has_q: set[int] = set()
                    if q_kept and k_kept:
                        b_sub = ly.B[h][np.ix_(q_kept, k_kept)].astype(np.float64)
                        sc_sub = scores["B"][l, h][np.ix_(q_kept, k_kept)]
                        valid_m = (b_sub != 0.0) & (sc_sub > 0.0)
                        sc_eff = np.where(valid_m, sc_sub, 0.0)
                        tot_b = sc_eff.sum(axis=1, keepdims=True)
                        sh = np.where(tot_b > 0.0, sc_eff / np.where(tot_b > 0.0, tot_b, 1.0), 0.0)
                        qi_nz, kj_nz = np.nonzero(valid_m & (tot_b > 0.0) & (sh >= min_edge))
                        if len(qi_nz):
                            for qi_i, kj_i in zip(qi_nz.tolist(), kj_nz.tolist()):
                                i_ch = q_kept[qi_i]
                                j_ch = k_kept[kj_i]
                                sh_v = float(sh[qi_i, kj_i])
                                edges.append({
                                    "source": f"L{l} K {h}.{j_ch}",
                                    "target": f"L{l} Q {h}.{i_ch}",
                                    "side": "B",
                                    "share": sh_v,
                                    "score": float(sc_sub[qi_i, kj_i]),
                                    "drop": sh_v,
                                    "weight": float(b_sub[qi_i, kj_i]),
                                })
                                k_has_q.add(j_ch)
                    k_has_q_h.append(k_has_q)

                # 3. Head-batched intra-head routing (Q / ALPHA / BETA -> OV) (NumPy vectorized emission)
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
                            o_idxs = [ov_pos_map[c] for c in ov_kept]
                            vals = q_route_all[hl_pos][np.ix_(q_idxs, o_idxs)]  # [nQ_h, nO_h]
                            tot_r = vals.sum(axis=0, keepdims=True)
                            sh = np.where(tot_r > 0.0, vals / np.where(tot_r > 0.0, tot_r, 1.0), 0.0)
                            oj_nz, qi_nz = np.nonzero(((vals > 0.0) & (tot_r > 0.0) & (sh >= min_edge)).T)
                            if len(oj_nz):
                                edges.extend([
                                    {
                                        "source": f"L{l} Q {h}.{q_kept[qi_i]}",
                                        "target": f"L{l} OV {h}.{ov_kept[oj_i]}",
                                        "side": "route",
                                        "share": float(sh[qi_i, oj_i]),
                                        "score": float(vals[qi_i, oj_i]),
                                        "drop": float(sh[qi_i, oj_i]),
                                    }
                                    for oj_i, qi_i in zip(oj_nz.tolist(), qi_nz.tolist())
                                ])
                    elif trace_bgdn_route:  # bgdn
                        need_a_h = [
                            (h in a_kept_l) and (float(scores["alpha"][l, h]) > 0.0)
                            for h in lh
                        ]
                        need_b_h = [
                            (h in b_kept_l) and (float(scores["beta"][l, h]) > 0.0)
                            for h in lh
                        ]
                        unrouted_k_h = [
                            [j for j in k_kept_h[hl_pos] if j not in k_has_q_h[hl_pos]]
                            for hl_pos in range(len(lh))
                        ]
                        if pl is not None and Hl == len(pl.live_heads):
                            b_is_eye_full_cpu = bool(pl.B_is_eye)
                        else:
                            eye_d = np.eye(dh_l, dtype=ly.B.dtype)
                            b_is_eye_full_cpu = bool(
                                np.array_equal(ly.B[lh], np.broadcast_to(eye_d, (Hl, dh_l, dh_l)))
                            )
                        if b_is_eye_full_cpu:
                            b_is_eye_cpu = bool(q_union)
                        elif q_union:
                            eye_q = np.eye(dh_l, dtype=ly.B.dtype)[q_union]
                            b_is_eye_cpu = bool(
                                np.array_equal(
                                    ly.B[lh][:, q_union, :],
                                    np.broadcast_to(eye_q, (Hl, len(q_union), dh_l)),
                                )
                            )
                        else:
                            b_is_eye_cpu = False
                        q_sc_all, a_sc_all, b_sc_all, k_scs = _bgdn_route_scores_layer(
                            lt,
                            q_union,
                            ov_union,
                            need_alpha=any(need_a_h),
                            need_beta=any(need_b_h),
                            unrouted_k_per_hl=unrouted_k_h,
                            b_is_eye=b_is_eye_cpu,
                            b_is_eye_full=b_is_eye_full_cpu,
                        )
                        for hl_pos, h in enumerate(lh):
                            q_kept, ov_kept = q_kept_h[hl_pos], ov_kept_h[hl_pos]
                            if not ov_kept:
                                continue
                            o_idxs = [ov_pos_map[c] for c in ov_kept]
                            uk = unrouted_k_h[hl_pos]
                            row_blocks: list[np.ndarray] = []
                            src_names: list[str] = []
                            if q_kept:
                                q_idxs = [q_pos_map[i] for i in q_kept]
                                row_blocks.append(q_sc_all[hl_pos][np.ix_(q_idxs, o_idxs)])
                                src_names.extend(f"L{l} Q {h}.{i}" for i in q_kept)
                            if need_a_h[hl_pos]:
                                row_blocks.append(a_sc_all[hl_pos, o_idxs][None, :])
                                src_names.append(f"L{l} ALPHA {h}")
                            if need_b_h[hl_pos]:
                                row_blocks.append(b_sc_all[hl_pos, o_idxs][None, :])
                                src_names.append(f"L{l} BETA {h}")
                            if uk:
                                row_blocks.append(k_scs[hl_pos][:, o_idxs])
                                src_names.extend(f"L{l} K {h}.{j}" for j in uk)
                            if not row_blocks:
                                continue
                            mat = row_blocks[0] if len(row_blocks) == 1 else np.concatenate(row_blocks, axis=0)
                            pos_m = mat > 0.0
                            mat_pos = np.where(pos_m, mat, 0.0)
                            tot_r = mat_pos.sum(axis=0, keepdims=True)
                            sh = np.where(tot_r > 0.0, mat_pos / np.where(tot_r > 0.0, tot_r, 1.0), 0.0)
                            oj_nz, si_nz = np.nonzero((pos_m & (tot_r > 0.0) & (sh >= min_edge)).T)
                            if len(oj_nz):
                                edges.extend([
                                    {
                                        "source": src_names[si_i],
                                        "target": f"L{l} OV {h}.{ov_kept[oj_i]}",
                                        "side": "route",
                                        "share": float(sh[si_i, oj_i]),
                                        "score": float(mat[si_i, oj_i]),
                                        "drop": float(sh[si_i, oj_i]),
                                    }
                                    for oj_i, si_i in zip(oj_nz.tolist(), si_nz.tolist())
                                ])

                # Append this layer's active OV writers into pre-allocated upstream buffers
                ov_act_l = lt["ov_act"]
                ov_add_names: list[str] = []
                ov_cols: list[int] = []
                ov_W_rows: list[np.ndarray] = []
                wo_dev_src = (
                    pl.Wo
                    if (use_pl_btga and pl is not None)
                    else (pl.Wo_sub if (use_pl_bgdn and pl is not None) else None)
                )
                for hl_pos, h in enumerate(lh):
                    os_h = ov_kept_h[hl_pos]
                    if not os_h:
                        continue
                    base_col = hl_pos * dh_l
                    for c in os_h:
                        ov_add_names.append(f"L{l} OV {h}.{c}")
                        ov_cols.append(base_col + c)
                        if wo_dev_src is None:
                            ov_W_rows.append(ly.ov[h, c, 2])
                if ov_cols:
                    if len(ov_cols) == HlD and ov_cols[0] == 0 and ov_cols[-1] == HlD - 1:
                        ov_blk = ov_act_l
                        ov_W_t = wo_dev_src if wo_dev_src is not None else T_(np.stack(ov_W_rows, axis=0))
                    else:
                        ov_idx_t = torch.tensor(ov_cols, dtype=torch.long, device=dev)
                        ov_blk = ov_act_l.index_select(2, ov_idx_t)
                        ov_W_t = (
                            wo_dev_src.index_select(0, ov_idx_t)
                            if wo_dev_src is not None
                            else T_(np.stack(ov_W_rows, axis=0))
                        )
                    _append_up_block(ov_add_names, ov_blk, ov_W_t, l_bank)

            # 1b. MLP residual read edges (gate, up)
            if M > 0 and "mlp_act" in lt:
                u_cent_m, u_raw_fn_m, u_W_m = _up_tensors(lt["inv_rms_mlp"].shape[1])
                n_up_m = n_up
                u_names_m = up_names[:n_up_m]
                emb_rw_m, bank_rw_m = _bank_rw_for(lt.get("mlp_rw"), l_bank, n_up_m)
                live_mlp_l: list[int] = lt.get("live_mlp", list(range(M)))
                g_mg = lt["g_mlp_g_pre"]
                g_mu = lt["g_mlp_u_pre"]
                kept_m_l = kept_mlp[l]
                mlp_g_m = lm_l["mlp_g"]
                mlp_u_m = lm_l["mlp_u"]
                use_pl_mlp = (
                    pl is not None
                    and len(live_mlp_l) == len(pl.live_mlp)
                    and pl.W_mlp_gu_sub is not None
                    and pl.W_mlp_d_sub is not None
                )
                Ml = len(live_mlp_l)

                gate_names: list[str] = []
                gate_u: list[int] = []
                gate_pos: list[int] = []
                up_t_names: list[str] = []
                up_u: list[int] = []
                up_pos: list[int] = []
                m_u_ids: list[int] = []
                m_pos_ids: list[int] = []

                if kept_m_l:
                    if Ml == M:
                        u_to_pos = None
                    else:
                        u_to_pos = {u: pm for pm, u in enumerate(live_mlp_l)}
                    assert mlp_g_m is not None and mlp_u_m is not None
                    for u in kept_m_l:
                        pos_m = u if u_to_pos is None else u_to_pos.get(u)
                        if pos_m is None:
                            continue
                        m_name = f"L{l} MLP {u}"
                        m_u_ids.append(u)
                        m_pos_ids.append(pos_m)
                        if mlp_g_m[u]:
                            gate_names.append(m_name)
                            gate_u.append(u)
                            gate_pos.append(pos_m)
                        if mlp_u_m[u]:
                            up_t_names.append(m_name)
                            up_u.append(u)
                            up_pos.append(pos_m)

                m_t_names = gate_names + up_t_names
                if m_t_names:
                    m_t_sides = (["gate"] * len(gate_names)) + (["up"] * len(up_t_names))
                    m_W_parts: list[torch.Tensor] = []
                    m_g_parts: list[torch.Tensor] = []
                    if gate_u:
                        gp_idx_t = torch.tensor(gate_pos, dtype=torch.long, device=dev)
                        m_g_parts.append(g_mg.index_select(2, gp_idx_t))
                        if use_pl_mlp and pl is not None and pl.W_mlp_gu_sub is not None:
                            m_W_parts.append(pl.W_mlp_gu_sub[:Ml].index_select(0, gp_idx_t))
                        else:
                            m_W_parts.append(T_(ly.mlp[gate_u, 0]))
                    if up_u:
                        up_idx_t = torch.tensor(up_pos, dtype=torch.long, device=dev)
                        m_g_parts.append(g_mu.index_select(2, up_idx_t))
                        if use_pl_mlp and pl is not None and pl.W_mlp_gu_sub is not None:
                            m_W_parts.append(pl.W_mlp_gu_sub[Ml:].index_select(0, up_idx_t))
                        else:
                            m_W_parts.append(T_(ly.mlp[up_u, 1]))
                    W_m_t = m_W_parts[0] if len(m_W_parts) == 1 else torch.cat(m_W_parts, dim=0)
                    g_m_cat = m_g_parts[0] if len(m_g_parts) == 1 else torch.cat(m_g_parts, dim=-1)
                    e_m, u_m, ep_m, en_m, sgn_ctx_m = _residual_block_scores_t(
                        emb_cent=emb_cent,
                        emb_raw=emb_raw,
                        unit_cent=u_cent_m,
                        unit_raw=u_raw_fn_m,
                        unit_W=u_W_m,
                        inv_rms=lt["inv_rms_mlp"],
                        W_read=W_m_t,
                        g_pre=g_m_cat,
                        emb_rw=emb_rw_m,
                        bank_rw_slices=bank_rw_m,
                        signed=signed,
                    )
                    _emit_normalized_residual(
                        m_t_names,
                        m_t_sides,
                        e_m,
                        u_m,
                        u_names_m,
                        e_pos=ep_m if signed else None,
                        e_neg=en_m if signed else None,
                        sgn_blocks=([sgn_ctx_m] if sgn_ctx_m is not None else []) if signed else None,
                    )

                mlp_act_l = lt["mlp_act"]
                if m_u_ids:
                    m_add_names = [f"L{l} MLP {u}" for u in m_u_ids]
                    if len(m_pos_ids) == Ml and m_pos_ids[0] == 0 and m_pos_ids[-1] == Ml - 1:
                        m_blk = mlp_act_l
                        m_W_t = (
                            pl.W_mlp_d_sub
                            if (use_pl_mlp and pl is not None and pl.W_mlp_d_sub is not None)
                            else T_(ly.mlp[m_u_ids, 2])
                        )
                    else:
                        mp_idx_t = torch.tensor(m_pos_ids, dtype=torch.long, device=dev)
                        m_blk = mlp_act_l.index_select(2, mp_idx_t)
                        m_W_t = (
                            pl.W_mlp_d_sub.index_select(0, mp_idx_t)
                            if (use_pl_mlp and pl is not None and pl.W_mlp_d_sub is not None)
                            else T_(ly.mlp[m_u_ids, 2])
                        )
                    _append_up_block(m_add_names, m_blk, m_W_t, l_bank)

        # 1c. Readout ("output") residual edges
        if lst.reads.any():
            g_nr_out = trace["g_nr_out"]
            inv_rms_out = trace["inv_rms_out"]
            T_out = g_nr_out.shape[1]
            B_n = g_nr_out.shape[0]
            u_cent_o, u_raw_fn_o, u_W_o = _up_tensors(T_out)
            emb_rw_o, bank_rw_o = _bank_rw_for(trace.get("readout_rw"), None, n_up)
            budget_o = _agg_budget_bytes(dev)

            def _readout_scores(e_src: list[torch.Tensor], u_src: torch.Tensor | None) -> list[tuple[str, float, float, float]]:
                parts_o: list[torch.Tensor] = []
                pos_o: list[torch.Tensor] = []
                neg_o: list[torch.Tensor] = []
                names_o: list[str] = []
                inv_s = inv_rms_out.squeeze(-1)
                e_inv_s = inv_s if emb_rw_o is None else (inv_s * _slice_t(emb_rw_o, T_out).squeeze(-1))
                rw_o_sl = (
                    [(s0, s1, _slice_t(rws, T_out)) for s0, s1, rws in bank_rw_o]
                    if bank_rw_o
                    else None
                )
                for ei, sname in enumerate(emb_names):
                    ew_t = _slice_t(e_src[ei], T_out)
                    flow_e = (ew_t * g_nr_out).sum(dim=-1) * e_inv_s
                    parts_o.append(_tail_agg_tensor(flow_e.abs().sum(dim=1)).reshape(1))
                    if signed:
                        pos_o.append(_tail_agg_tensor(flow_e.clamp_min(0).sum(dim=1)).reshape(1))
                        neg_o.append(_tail_agg_tensor((-flow_e).clamp_min(0).sum(dim=1)).reshape(1))
                    names_o.append(sname)
                if n_up > 0 and u_src is not None and u_W_o is not None:
                    ua_t = _slice_t(u_src, T_out)
                    U_o = n_up
                    u_tile = max(1, min(U_o, budget_o // max(1, B_n * T_out * 4)))
                    for u0 in range(0, U_o, u_tile):
                        u1 = min(U_o, u0 + u_tile)
                        proj = g_nr_out @ u_W_o[u0:u1].T
                        flow_u = ua_t[:, :, u0:u1] * inv_rms_out * proj
                        if rw_o_sl:
                            for s0, s1, rws in rw_o_sl:
                                ov0 = max(u0, s0)
                                ov1 = min(u1, s1)
                                if ov0 < ov1:
                                    flow_u[:, :, ov0 - u0 : ov1 - u0].mul_(rws)
                        parts_o.append(_tail_agg_tensor(flow_u.abs().sum(dim=1)))
                        if signed:
                            pos_o.append(_tail_agg_tensor(flow_u.clamp_min(0).sum(dim=1)))
                            neg_o.append(_tail_agg_tensor((-flow_u).clamp_min(0).sum(dim=1)))
                    names_o.extend(up_names[:n_up])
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
                u_raw_o = u_raw_fn_o() if callable(u_raw_fn_o) else u_raw_fn_o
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
        "metric": "1 - RMSE/sd" if scalar else "kl",
        "edge_metric": "relp_share",
        "n_units": total_units,
        "circuit_kl": circuit_kl,
        "circuit_tail_kl": circuit_tail_kl,
        "circuit_score": circuit_score,
        "nodes": nodes_out,
        "edges": edges,
    }
    if simplify_report is not None:
        out["kl"] = simplify_report.get("kl")
        out["tail_kl"] = simplify_report.get("tail_kl")
        out["score"] = simplify_report.get("score")
        out["simplify"] = {
            "raw": simplify_report["raw"],
            "simplified": simplify_report["simplified"],
            "kl": simplify_report.get("kl"),
            "tail_kl": simplify_report.get("tail_kl"),
            "score": simplify_report.get("score"),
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
    M = lst.mlp_dim

    prof: dict[str, tuple[str, list[float]]] = {}
    if trace is not None:
        zeros_tok = [0.0] * n_tok
        zeros_ans = [0.0] * n_ans
        for li, ly in enumerate(lst.layers):
            H, D = ly.heads, ly.head_dim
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
                m_kind = "ans" if li == last else "tok"
                z = zeros_ans if li == last else zeros_tok
                if "mlp_act" in lt:
                    lm = lt.get("live_mlp", list(range(M)))
                    Ml = len(lm)
                    if li == last:
                        mlp_m = _group_means_batch(lt["mlp_act"][:, -1].cpu(), ag, n_ans)
                    else:
                        mlp_m = _group_means_batch(lt["mlp_act"][:, :n].cpu().reshape(-1, Ml), tg, n_tok)
                    lm_map = {u: idx for idx, u in enumerate(lm)}
                    for u in range(M):
                        idx_m = lm_map.get(u)
                        prof[f"L{li} MLP {u}"] = (m_kind, mlp_m[idx_m] if idx_m is not None else z)
                else:
                    for u in range(M):
                        prof[f"L{li} MLP {u}"] = (m_kind, z)
        return prof

    if run is None:
        run = interpret(lst, x)
    for li, ly in enumerate(lst.layers):
        H, D = ly.heads, ly.head_dim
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
    max_kl: float | None = 0.05,
    max_tail_kl: float | str | None = "auto",
    min_score: float | None = 0.985,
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
                max_kl=max_kl,
                max_tail_kl=max_tail_kl,
                min_score=min_score,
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
            lh = [h for h in range(lst.layers[-1].heads) if lst.layers[-1].ov[h, :, 2].any()]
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
