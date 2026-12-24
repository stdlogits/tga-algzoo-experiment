"""Unit-level circuit graphs for bTGA, Hybrid (bGDN + bTGA), and bGDN, traced on simplified etaoin listings.

Nodes are the surviving privileged units of a simplified listing (`simplify.py`): separate K and Q
neurons (linked per head by the bilinear routing matrix B_h), dynamic per-head bGDN recurrence
controls (ALPHA decay and BETA update rate), gated OV units, and SwiGLU MLP units, with the input
embeddings as sources and the answer as the sink. Every unit reads a linear function of an
RMS-normed residual (through a causal depthwise conv on bGDN q/k/v), and the residual is a sum of
upstream writes, so each read can be patched one writer at a time via `asm.interpret`.

Causal edges inside the simplified circuit come in three kinds matching the `k -> q -> ov -> mlp`
dataflow:

1. Residual read edges (`k`, `q`, `a`, `b`, `v`, `gate`, `up`, `output`): path-patching one
   upstream writer's write into one read side of a target unit.
2. Bilinear `K -> Q` edges (`side="B"`): zeroing the single entry `B_h[i, j]` connecting active
   `L{l} K {h}.{j}` to active `L{l} Q {h}.{i}` inside head `h`.
3. Intra-head routing edges (`side="route"`): patching a single OV unit `L{l} OV {h}.{c}` to see
   head `h`'s routed output with one active `Q`, `ALPHA`, or `BETA` unit (or an unrouted bGDN `K`
   unit) mean-ablated.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from . import frame
from .asm import EPS, Listing, PreparedListing, Run, interpret, prepare_listing, unit_means, write_means
from .gdn_ops import GDN_WY_CHUNK_SIZE, causal_depthwise_conv, fused_qkv_conv_silu_l2norm, gdn_decay, gdn_recurrence, gdn_tril_mask
from .models import ModelConfig
from .runtime import resolve_eval_device_dtype
from .simplify import Simplified, default_cal_samples, listing_stats, simplify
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


def _read_is_nonzero(lst: Listing, target: str, side: str) -> bool:
    if target == "output":
        return bool(lst.reads.any())
    kind, li = unit_kind(target)
    ly = lst.layers[li]
    idx = target.split()[2]
    if kind == "mlp":
        u = int(idx)
        return bool(ly.mlp[u, 0 if side == "gate" else 1].any())
    if kind == "alpha":
        return bool(ly.a_read[int(idx)].any())
    if kind == "beta":
        return bool(ly.b_read[int(idx)].any())
    h, c = map(int, idx.split("."))
    if kind == "k":
        return bool(ly.k[h, c].any())
    if kind == "q":
        return bool(ly.q[h, c].any())
    # ov: side is "v" (index 1) or "gate" (index 0)
    return bool(ly.ov[h, c, 0 if side == "gate" else 1].any())


@torch.no_grad()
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
    """Trace every active unit and causal edge (drops >= min_edge) of a simplified listing:
    residual read patches, K -> Q bilinear B_h wires, and Q/ALPHA/BETA -> OV routing edges."""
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
    prep = prepare_listing(lst, device=dev, dtype=dt)
    run = interpret(lst, x_dev, prepared=prep)

    scalar = cfg.task_type == "scalar"
    ref_src = run.logits if ref_logits is None else ref_logits.to(device=dev, dtype=dt)
    ref = ref_src[..., 0] if scalar else ref_src.argmax(-1)
    ref_sd = ref.std().clamp_min(1e-8) if scalar else None
    dh = lst.head_dim
    d = lst.d
    L, H, M = lst.n_layers, lst.heads, lst.mlp_dim
    last = lst.readout == "last"
    B, T = x_dev.shape
    every = slice(None)

    def judge(logits: torch.Tensor) -> float:
        if scalar:
            return 1.0 - ((logits[..., 0] - ref).pow(2).mean().sqrt() / ref_sd).item()
        return (logits.argmax(-1) == ref).float().mean().item()

    kept = active_units(lst)
    kept_set = set(kept)

    def _ablation_baseline(act: torch.Tensor, kind: str) -> torch.Tensor:
        """Per-position batch mean normally; falls back when a unit has negligible batch variance
        (constant Q/K key-only/accumulator channels -> 0; purely static positional units -> scalar
        mean over batch & time, matching `wmeans["pos"]`)."""
        m = act.mean(0)
        rms = act.pow(2).mean().sqrt()
        if float(rms.item()) > 1e-12:
            b_res = (act - m.unsqueeze(0)).pow(2).mean().sqrt()
            if float(b_res.item()) < 0.05 * float(rms.item()):
                if kind in ("k", "q"):
                    return torch.zeros_like(m)
                if m.numel() > 1 and float(m.std().item()) > 0.05 * float(rms.item()):
                    return act.mean().expand_as(m)
        return m

    means = {u: _ablation_baseline(run.units[u], unit_kind(u)[0]) for u in kept}
    circuit = judge(run.logits)

    # Lightweight write means (no [B, T, d] per-unit write caching in run.writes)
    wmeans = write_means(lst, run, units=kept_set)
    if "pos" in wmeans:
        n = cfg.seq_len
        wmeans["pos"] = wmeans["pos"].clone()
        wmeans["pos"][:n] = wmeans["pos"][:n].mean(0)

    def _next_site_attn(l: int) -> str:
        if M > 0:
            return f"L{l} mlp"
        return f"L{l + 1} attn" if l + 1 < L else "output"

    def _next_site_mlp(l: int) -> str:
        return f"L{l + 1} attn" if l + 1 < L else "output"

    causal_mask = torch.triu(torch.ones(T, T, device=dev, dtype=torch.bool), 1) if lst.causal else None
    inv_sqrt_d = 1.0 / math.sqrt(dh)
    reads_T = prep.reads.T
    last_mlp_site = f"L{L - 1} mlp" if M > 0 else None
    last_pl = prep.layers[L - 1]
    last_mlp_alive = M > 0 and last_pl.mlp_alive
    last_W_gu_T = last_pl.W_mlp_gu_sub.T.contiguous() if last_mlp_alive else None
    last_W_d = last_pl.W_mlp_d_sub if last_mlp_alive else None
    last_Ml = len(last_pl.live_mlp) if last_mlp_alive else 0
    causal_denom = torch.arange(1, T + 1, device=dev, dtype=dt).view(1, T, 1, 1) if lst.causal else None

    # Pre-fuse and pre-transpose live sublayer weight matrices for zero-overhead suffix evaluation
    fast_layers: list[dict] = []
    for pl in prep.layers:
        fl: dict = {
            "mlp_gu_T": pl.W_mlp_gu_sub.T.contiguous() if pl.mlp_alive else None,
            "Ml": len(pl.live_mlp) if pl.mlp_alive else 0,
        }
        if pl.mixer_alive and pl.mixer == "btga":
            if pl.all_uniform:
                fl["W_g_T"] = pl.W_g_sub.T.contiguous()
                fl["W_v_T"] = pl.W_v_sub.T.contiguous()
            else:
                fl["W_qg_T"] = torch.cat((pl.W_q_sub, pl.W_g_sub), dim=0).T.contiguous()
                fl["W_kv_T"] = torch.cat((pl.W_k_sub, pl.W_v_sub), dim=0).T.contiguous()
        elif pl.mixer_alive:
            fl["W_all_T"] = pl.W_all_sub.T.contiguous()
            fl["W_g_T"] = pl.W_g_sub.T.contiguous()
        fast_layers.append(fl)

    def _run_layer_mixer_fast(l: int, r: torch.Tensor) -> torch.Tensor:
        pl = prep.layers[l]
        fl = fast_layers[l]
        at_l = slice(-1, None) if (last and l == L - 1) else every
        if not pl.mixer_alive:
            return r[:, at_l]
        nr = F.rms_norm(r, (d,), None, EPS)
        Hl = len(pl.live_heads)
        Tq_l = 1 if at_l != every else T
        if pl.mixer == "btga":
            Ol = len(pl.live_ov_cols)
            if pl.all_uniform:
                g_pre = nr[:, at_l] @ fl["W_g_T"]
                v = (nr @ fl["W_v_T"]).reshape(B, T, Hl, Ol)
                if not lst.causal or (last and l == L - 1):
                    o = v.mean(dim=1, keepdim=True).expand(B, Tq_l, Hl, Ol)
                else:
                    o = v.cumsum(dim=1) / causal_denom
            else:
                Ql, Kl = len(pl.live_q_cols), len(pl.live_k_cols)
                q_pre_f, g_pre = (nr[:, at_l] @ fl["W_qg_T"]).split((Hl * Ql, Hl * Ol), dim=-1)
                k_pre_f, v_f = (nr @ fl["W_kv_T"]).split((Hl * Kl, Hl * Ol), dim=-1)
                q_act = F.silu(q_pre_f.reshape(B, Tq_l, Hl, Ql))
                if Ql == dh:
                    q = F.rms_norm(q_act, (dh,), None, EPS) * pl.gamma_sub
                else:
                    q = q_act * torch.rsqrt(q_act.pow(2).sum(-1, keepdim=True) * (1.0 / dh) + EPS) * pl.gamma_sub
                k_act = F.silu(k_pre_f.reshape(B, T, Hl, Kl))
                if Kl == dh:
                    k = F.rms_norm(k_act, (dh,), None, EPS)
                else:
                    k = k_act * torch.rsqrt(k_act.pow(2).sum(-1, keepdim=True) * (1.0 / dh) + EPS)
                q_h = torch.matmul(q.transpose(1, 2), pl.B_sub)
                scores = torch.matmul(q_h, k.permute(0, 2, 3, 1)) * inv_sqrt_d
                if lst.causal:
                    scores = scores.masked_fill(causal_mask[at_l], float("-inf"))
                A = scores.softmax(-1)
                o = torch.matmul(A, v_f.reshape(B, T, Hl, Ol).transpose(1, 2)).transpose(1, 2)
            act = torch.sigmoid(g_pre) * o.reshape(B, Tq_l, Hl * Ol)
            return r[:, at_l] + act @ pl.Wo_sub

        HlD = Hl * dh
        qkv_lin, raw_a, raw_b = (nr @ fl["W_all_T"]).split((3 * HlD, Hl, Hl), dim=-1)
        g_pre = nr[:, at_l] @ fl["W_g_T"]
        q_full, k, v_act = fused_qkv_conv_silu_l2norm(
            qkv_lin, pl.qkv_conv_sub, n_heads=Hl, head_dim=dh, eps=EPS
        )
        q = q_full[:, at_l]
        decay = gdn_decay(raw_a, pl.A_log_sub, pl.dt_bias_sub)
        beta = 2.0 * torch.sigmoid(raw_b.float() if raw_b.dtype in (torch.float16, torch.bfloat16) else raw_b)
        q_h = torch.matmul(q.transpose(1, 2), pl.B_sub.to(q.dtype)) * inv_sqrt_d
        out_raw, _ = gdn_recurrence(
            q_h,
            k.transpose(1, 2),
            v_act.transpose(1, 2),
            None,
            beta.transpose(1, 2),
            decay_h=decay.transpose(1, 2),
            b_logits=raw_b,
            raw_decay=raw_a,
            A_log=pl.A_log_sub,
            dt_bias=pl.dt_bias_sub,
            last_only=(last and l == L - 1),
        )
        o = F.rms_norm(out_raw, (dh,), None, EPS).to(dt)
        act = torch.sigmoid(g_pre) * o.reshape(B, Tq_l, HlD)
        return r[:, at_l] + act @ pl.Wo_sub

    def _suffix_logits(r_next: torch.Tensor, site: str) -> torch.Tensor:
        if site == "output":
            lg = F.rms_norm(r_next, (d,), None, EPS) @ reads_T
            return lg if lst.readout == "all" else lg[:, -1]
        if site == last_mlp_site:
            r = r_next
            if last_mlp_alive:
                g_m, u_m = (F.rms_norm(r, (d,), None, EPS) @ last_W_gu_T).split(last_Ml, -1)
                r = r + (F.silu(g_m) * u_m) @ last_W_d
            lg = F.rms_norm(r, (d,), None, EPS) @ reads_T
            return lg if lst.readout == "all" else lg[:, -1]
        parts = site.split()
        l0 = int(parts[0][1:])
        r = r_next
        if parts[1] == "mlp":
            pl = prep.layers[l0]
            if pl.mlp_alive:
                fl = fast_layers[l0]
                g_m, u_m = (F.rms_norm(r, (d,), None, EPS) @ fl["mlp_gu_T"]).split(fl["Ml"], -1)
                r = r + (F.silu(g_m) * u_m) @ pl.W_mlp_d_sub
            l0 += 1
        for l_i in range(l0, L):
            r = _run_layer_mixer_fast(l_i, r)
            pl = prep.layers[l_i]
            if M > 0 and pl.mlp_alive:
                fl = fast_layers[l_i]
                g_m, u_m = (F.rms_norm(r, (d,), None, EPS) @ fl["mlp_gu_T"]).split(fl["Ml"], -1)
                r = r + (F.silu(g_m) * u_m) @ pl.W_mlp_d_sub
        lg = F.rms_norm(r, (d,), None, EPS) @ reads_T
        return lg if lst.readout == "all" else lg[:, -1]

    # Precompute rank-1 unit writer info (da, W_write, ||W_write||^2) and source write deltas
    unit_writer_info: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for u in kept:
        uk, ul = unit_kind(u)
        if uk == "ov":
            h_u, c_u = map(int, u.split()[2].split("."))
            idx_u = h_u * dh + c_u
            act_u = run.layers[ul]["ov"][..., idx_u]
            da_u = act_u - means[u].unsqueeze(0)
            W_u = prep.layers[ul].Wo[idx_u]
            wmeans[u] = means[u][..., None] * W_u
            unit_writer_info[u] = (da_u, W_u, (W_u * W_u).sum())
        elif uk == "mlp":
            c_u = int(u.split()[2])
            act_u = run.layers[ul]["mlp"][..., c_u]
            da_u = act_u - means[u].unsqueeze(0)
            W_u = prep.layers[ul].W_mlp_d[c_u]
            wmeans[u] = means[u][..., None] * W_u
            unit_writer_info[u] = (da_u, W_u, (W_u * W_u).sum())

    src_deltas: dict[str, torch.Tensor] = {}
    for s in ("x", "token", "pos"):
        if s in run.writes:
            src_deltas[s] = run.writes[s] - wmeans[s]

    # Per-layer cached base tensors for fast exact single-unit / single-head delta patching
    layer_cache: list[dict] = []
    for l, ly in enumerate(lst.layers):
        pl = prep.layers[l]
        at_l = slice(-1, None) if (last and l == L - 1) else every
        r_a = run.resid[f"L{l} attn"]
        nr_a = F.rms_norm(r_a, (d,), None, EPS)
        d_l: dict = {
            "at": at_l,
            "r_a_sq": r_a.pow(2).sum(-1),
            "r_a_at_sq": r_a[:, at_l].pow(2).sum(-1),
            "sig_g": torch.sigmoid(nr_a[:, at_l] @ torch.as_tensor(np.ascontiguousarray(ly.ov[:, :, 0].reshape(H * dh, d)), dtype=dt, device=dev).T).reshape(B, -1, H, dh),
        }
        if ly.mixer == "btga":
            Wq = torch.as_tensor(np.ascontiguousarray(ly.q.reshape(H * dh, d)), dtype=dt, device=dev)
            Wk = torch.as_tensor(np.ascontiguousarray(ly.k.reshape(H * dh, d)), dtype=dt, device=dev)
            Wv = torch.as_tensor(np.ascontiguousarray(ly.ov[:, :, 1].reshape(H * dh, d)), dtype=dt, device=dev)
            q_act = F.silu((nr_a[:, at_l] @ Wq.T).reshape(B, -1, H, dh))
            k_act = F.silu((nr_a @ Wk.T).reshape(B, T, H, dh))
            v_all = (nr_a @ Wv.T).reshape(B, T, H, dh)
            q_routed = run.layers[l]["q_routed"]
            k_norm = run.layers[l]["k"]
            scores_all = torch.matmul(q_routed.transpose(1, 2), k_norm.permute(0, 2, 3, 1)) * inv_sqrt_d
            if lst.causal:
                scores_all = scores_all.masked_fill(causal_mask[at_l], float("-inf"))
            d_l.update({
                "q_act": q_act,
                "q_sq_sum": q_act.pow(2).sum(-1),
                "k_act": k_act,
                "k_sq_sum": k_act.pow(2).sum(-1),
                "v": v_all,
                "scores": scores_all,
                "live_ov_h": [
                    [c for c in range(dh) if ly.ov[h, c, 2].any()]
                    for h in range(H)
                ],
                "live_k_h": [
                    [c for c in range(dh) if ly.k[h, c].any()]
                    for h in range(H)
                ],
                "live_q_h": [
                    [c for c in range(dh) if ly.q[h, c].any()]
                    for h in range(H)
                ],
            })
        elif pl.mixer_alive:  # bgdn: cache per-head pre/post-conv tensors for exact 1-head recurrence
            HD = H * dh
            all_lin = nr_a @ pl.W_all.T
            q_lin, k_lin, v_lin, raw_a, raw_b = all_lin.split((HD, HD, HD, H, H), dim=-1)
            q_pre = causal_depthwise_conv(q_lin, pl.q_conv)
            k_pre = causal_depthwise_conv(k_lin, pl.k_conv)
            v_pre = causal_depthwise_conv(v_lin, pl.v_conv)
            q_act_f = (F.silu(q_pre.float()) if q_pre.dtype in (torch.float16, torch.bfloat16) else F.silu(q_pre)).reshape(B, T, H, dh)
            k_act_f = (F.silu(k_pre.float()) if k_pre.dtype in (torch.float16, torch.bfloat16) else F.silu(k_pre)).reshape(B, T, H, dh)
            v_act = (F.silu(v_pre.float()) if v_pre.dtype in (torch.float16, torch.bfloat16) else F.silu(v_pre)).to(dt).reshape(B, T, H, dh)
            decay = gdn_decay(raw_a, pl.A_log, pl.dt_bias_1d)
            wy_cache = None
            if T <= GDN_WY_CHUNK_SIZE:
                # Precompute WY factor (U, decay_causal, k_T) once so q-only edits (patch_B,
                # ablate Q, patch Q) skip solve_triangular completely.
                w_dt = torch.float32 if dt in (torch.float16, torch.bfloat16) else dt
                tril = gdn_tril_mask(T, dev, w_dt)
                kc = run.layers[l]["k"].transpose(1, 2).to(w_dt)
                vc = v_act.transpose(1, 2).to(w_dt)
                gc = decay.transpose(1, 2).to(w_dt)
                bc = run.layers[l]["beta"].transpose(1, 2).to(w_dt)
                G_cs = gc.cumsum(dim=-1)
                dc_mat = ((G_cs.unsqueeze(-1) - G_cs.unsqueeze(-2)) * tril).exp() * tril
                M_wy = (bc.unsqueeze(-1) * dc_mat) * torch.matmul(kc, kc.transpose(-2, -1))
                U_wy = torch.linalg.solve_triangular(M_wy, bc.unsqueeze(-1) * vc, upper=False, unitriangular=True)
                wy_cache = (dc_mat, kc.transpose(-2, -1).contiguous(), U_wy, w_dt)
            d_l.update({
                "q_act_f": q_act_f,
                "q_sq_sum": q_act_f.square().sum(-1),
                "k_act_f": k_act_f,
                "k_sq_sum": k_act_f.square().sum(-1),
                "v_act": v_act,
                "raw_a": raw_a,
                "raw_b": raw_b,
                "decay": decay,
                "alpha": run.layers[l]["alpha"],
                "beta": run.layers[l]["beta"],
                "wy_cache": wy_cache,
                "live_ov_h": [
                    [c for c in range(dh) if ly.ov[h, c, 2].any()]
                    for h in range(H)
                ],
            })
        if M > 0 and pl.mlp_alive:
            r_m = run.resid[f"L{l} mlp"]
            nr_m = F.rms_norm(r_m, (d,), None, EPS)
            g_m, u_m = (nr_m @ pl.W_mlp_gu.T).split(M, dim=-1)
            d_l.update({
                "r_m_sq": r_m.pow(2).sum(-1),
                "mlp_silu_g": F.silu(g_m),
                "mlp_u": u_m,
            })
        layer_cache.append(d_l)

    def _bgdn_head_o(
        l: int,
        h: int,
        *,
        q_routed_h: torch.Tensor | None = None,
        k_h: torch.Tensor | None = None,
        v_h: torch.Tensor | None = None,
        alpha_h: torch.Tensor | None = None,
        beta_h: torch.Tensor | None = None,
        decay_h: torch.Tensor | None = None,
        b_logits_h: torch.Tensor | None = None,
        raw_decay_h: torch.Tensor | None = None,
        alpha_ablated: bool = False,
        beta_ablated: bool = False,
    ) -> torch.Tensor:
        """Exact single-head bGDN routed output `o_h` `[B, Tq, dh]`."""
        dc = layer_cache[l]
        pl = prep.layers[l]
        q_only = (
            q_routed_h is not None
            and k_h is None
            and v_h is None
            and alpha_h is None
            and beta_h is None
            and decay_h is None
            and not alpha_ablated
            and not beta_ablated
            and dc.get("wy_cache") is not None
        )
        if q_only:
            dc_mat, kc_T, U_wy, w_dt = dc["wy_cache"]
            q_w = q_routed_h.transpose(1, 2).to(w_dt) * inv_sqrt_d  # [B, 1, Tq, dh]
            dc_h = dc_mat[:, h : h + 1, -1:, :] if (last and l == L - 1) else dc_mat[:, h : h + 1]
            a_q = dc_h * torch.matmul(q_w, kc_T[:, h : h + 1])
            out_raw = torch.matmul(a_q, U_wy[:, h : h + 1]).transpose(1, 2)  # [B, Tq, 1, dh]
            return F.rms_norm(out_raw, (dh,), None, EPS).to(dt)[:, :, 0, :]
        qr = run.layers[l]["q_routed"][:, :, h : h + 1, :] if q_routed_h is None else q_routed_h
        kh = run.layers[l]["k"][:, :, h : h + 1, :] if k_h is None else k_h
        vh = dc["v_act"][:, :, h : h + 1, :] if v_h is None else v_h
        ah = dc["alpha"][:, :, h : h + 1] if alpha_h is None else alpha_h
        bh = dc["beta"][:, :, h : h + 1] if beta_h is None else beta_h
        dh_t = (None if alpha_ablated else (dc["decay"][:, :, h : h + 1] if decay_h is None else decay_h))
        bl_t = (None if beta_ablated else (dc["raw_b"][:, :, h : h + 1] if b_logits_h is None else b_logits_h))
        rd_t = (None if alpha_ablated else (dc["raw_a"][:, :, h : h + 1] if raw_decay_h is None else raw_decay_h))
        out_raw, _ = gdn_recurrence(
            qr.transpose(1, 2) * inv_sqrt_d,
            kh.transpose(1, 2),
            vh.transpose(1, 2),
            ah.transpose(1, 2),
            bh.transpose(1, 2),
            decay_h=None if dh_t is None else dh_t.transpose(1, 2),
            b_logits=bl_t,
            raw_decay=rd_t,
            A_log=None if alpha_ablated else pl.A_log[h : h + 1],
            dt_bias=None if alpha_ablated else pl.dt_bias_1d[h : h + 1],
            last_only=(last and l == L - 1),
        )
        return F.rms_norm(out_raw, (dh,), None, EPS).to(dt)[:, :, 0, :]

    def _bgdn_head_delta_logits(l: int, h: int, o_h_new: torch.Tensor) -> torch.Tensor:
        dc = layer_cache[l]
        lo = dc["live_ov_h"][h]
        if not lo:
            return run.logits
        o_old = run.layers[l]["o"][:, :, h, lo]
        sig_g_h = dc["sig_g"][:, :, h, lo]
        Wo_h = prep.layers[l].Wo[h * dh : (h + 1) * dh][lo]
        delta = (sig_g_h * (o_h_new[:, :, lo] - o_old)) @ Wo_h
        ns = _next_site_attn(l)
        return _suffix_logits(run.resid[ns] + delta, ns)

    def _bgdn_ablate_o(l: int, h: int, kind: str, c: int | None, mean_val: torch.Tensor) -> torch.Tensor:
        """Exact single-head `o_h` `[B, Tq, dh]` when one bGDN K/Q/ALPHA/BETA unit is ablated."""
        if kind == "k":
            assert c is not None
            k_h = run.layers[l]["k"][:, :, h : h + 1, :].clone()
            k_h[:, :, 0, c] = mean_val.unsqueeze(0)
            return _bgdn_head_o(l, h, k_h=k_h)
        if kind == "q":
            assert c is not None
            q_h = run.layers[l]["q"][:, :, h, :].clone()
            q_h[:, :, c] = mean_val.unsqueeze(0)
            qr = (q_h @ prep.layers[l].B[h].to(q_h.dtype)).unsqueeze(2)
            return _bgdn_head_o(l, h, q_routed_h=qr)
        if kind == "alpha":
            a_h = mean_val.unsqueeze(0).expand(B, T).unsqueeze(2)
            return _bgdn_head_o(l, h, alpha_h=a_h, alpha_ablated=True)
        # beta
        b_h = mean_val.unsqueeze(0).expand(B, T).unsqueeze(2)
        return _bgdn_head_o(l, h, beta_h=b_h, beta_ablated=True)

    def _btga_head_delta_logits(l: int, h: int, A_h_new: torch.Tensor) -> torch.Tensor:
        dc = layer_cache[l]
        lo = dc["live_ov_h"][h]
        if not lo:
            return run.logits
        v_h = dc["v"][:, :, h, lo]
        o_new = torch.bmm(A_h_new, v_h)
        o_old = run.layers[l]["o"][:, :, h, lo]
        sig_g_h = dc["sig_g"][:, :, h, lo]
        Wo_h = prep.layers[l].Wo[h * dh : (h + 1) * dh][lo]
        delta = (sig_g_h * (o_new - o_old)) @ Wo_h
        ns = _next_site_attn(l)
        return _suffix_logits(run.resid[ns] + delta, ns)

    def _btga_ablate_qk_A(l: int, h: int, kind: str, c: int, mean_val: torch.Tensor) -> torch.Tensor:
        """Exact attention matrix `A_h` for head `(l, h)` when a single K or Q channel is ablated."""
        dc = layer_cache[l]
        at_l = dc["at"]
        if kind == "k":
            k_old = run.layers[l]["k"][:, :, h, c]
            dk = mean_val.unsqueeze(0) - k_old  # [B, T]
            q_rc = run.layers[l]["q_routed"][:, :, h, c : c + 1]  # [B, Tq, 1]
            sc = dc["scores"][:, h] + (q_rc @ dk.unsqueeze(1)) * inv_sqrt_d
        else:  # kind == "q"
            q_old = run.layers[l]["q"][:, :, h, c]
            dq = mean_val.unsqueeze(0) - q_old  # [B, Tq]
            k_B = run.layers[l]["k"][:, :, h, :] @ prep.layers[l].B[h, c]  # [B, T]
            sc = dc["scores"][:, h] + (dq.unsqueeze(2) @ k_B.unsqueeze(1)) * inv_sqrt_d
        return sc.softmax(-1)

    # 0. Inside ablations
    inside: dict[str, float] = {}
    for u in kept:
        uk, ul = unit_kind(u)
        if uk == "mlp":
            c_u = int(u.split()[2])
            ns = _next_site_mlp(ul)
            delta = (means[u] - run.layers[ul]["mlp"][..., c_u])[..., None] * prep.layers[ul].W_mlp_d[c_u]
            lg = _suffix_logits(run.resid[ns] + delta, ns)
        elif uk == "ov":
            h_u, c_u = map(int, u.split()[2].split("."))
            idx_u = h_u * dh + c_u
            ns = _next_site_attn(ul)
            delta = (means[u] - run.layers[ul]["ov"][..., idx_u])[..., None] * prep.layers[ul].Wo[idx_u]
            lg = _suffix_logits(run.resid[ns] + delta, ns)
        elif uk in ("k", "q") and lst.layers[ul].mixer == "btga":
            h_u, c_u = map(int, u.split()[2].split("."))
            lg = _btga_head_delta_logits(ul, h_u, _btga_ablate_qk_A(ul, h_u, uk, c_u, means[u]))
        elif lst.layers[ul].mixer == "bgdn" and prep.layers[ul].mixer_alive:
            if uk in ("k", "q"):
                h_u, c_u = map(int, u.split()[2].split("."))
                o_abl = _bgdn_ablate_o(ul, h_u, uk, c_u, means[u])
            else:
                h_u = int(u.split()[2])
                o_abl = _bgdn_ablate_o(ul, h_u, uk, None, means[u])
            lg = _bgdn_head_delta_logits(ul, h_u, o_abl)
        else:
            lg = interpret(lst, x_dev, ablate={u: means[u]}, base=run, prepared=prep, logits_only=True).logits
        inside[u] = circuit - judge(lg)

    def upstream(target: str) -> list[str]:
        """Residual writers that can feed a read of `target`."""
        kind, layer = unit_kind(target)
        out_u = [s for s in ("x", "token", "pos") if s in run.writes]
        for u in kept:
            k, lu = unit_kind(u)
            if k in ("ov", "mlp") and (kind == "out" or lu < layer or (kind == "mlp" and lu == layer and k == "ov")):
                out_u.append(u)
        return out_u

    # Cache `r_slice @ W_s` per `(site, at_is_last, s)` to avoid recomputing across targets at the same site
    r_dot_W_cache: dict[tuple[str, bool, str], torch.Tensor] = {}

    def _patched_pre(
        site: str,
        at: slice,
        s: str,
        w_read: torch.Tensor,
        r_dot_w: torch.Tensor,
        r_sq: torch.Tensor,
    ) -> torch.Tensor:
        at_is_last = at != every
        if s in unit_writer_info:
            da_s, W_s, Ws_sq = unit_writer_info[s]
            da_at = da_s[:, at]
            ck = (site, at_is_last, s)
            r_dot_Ws = r_dot_W_cache.get(ck)
            if r_dot_Ws is None:
                r_dot_Ws = run.resid[site][:, at] @ W_s
                r_dot_W_cache[ck] = r_dot_Ws
            Ws_dot_w = (W_s * w_read).sum()
            rp_sq = (r_sq - 2.0 * da_at * r_dot_Ws + (da_at * da_at) * Ws_sq).clamp_min(0.0)
            return (r_dot_w - da_at * Ws_dot_w) * torch.rsqrt(rp_sq * (1.0 / d) + EPS)
        rp = run.resid[site][:, at] - src_deltas[s][:, at]
        return F.rms_norm(rp, (d,), None, EPS) @ w_read

    edges: list[dict] = []

    # 1. Residual read path-patching edges (sources & earlier OV/MLP -> target read side).
    for target in [*kept, "output"]:
        tk, tl = unit_kind(target)
        ups = upstream(target)
        for side in SIDES[tk]:
            if not _read_is_nonzero(lst, target, side):
                continue

            if target == "output":
                at_out = slice(-1, None) if last else every
                r_out = run.resid["output"]
                for s in ups:
                    if s in unit_writer_info:
                        da_s, W_s, _ = unit_writer_info[s]
                        r_p = r_out - da_s[:, at_out, None] * W_s
                    else:
                        r_p = r_out - src_deltas[s][:, at_out]
                    drop = circuit - judge(_suffix_logits(r_p, "output"))
                    if drop >= min_edge:
                        edges.append({"source": s, "target": target, "side": side, "drop": drop})
                continue

            ly = lst.layers[tl]
            dc = layer_cache[tl]
            at_l = dc["at"]

            if tk == "mlp":
                u = int(target.split()[2])
                site = f"L{tl} mlp"
                ns = _next_site_mlp(tl)
                w_read = torch.as_tensor(np.ascontiguousarray(ly.mlp[u, 0 if side == "gate" else 1]), dtype=dt, device=dev)
                r_dot_w = run.resid[site][:, at_l] @ w_read
                r_sq = dc["r_m_sq"]
                act_old = run.layers[tl]["mlp"][..., u]
                Wd_u = prep.layers[tl].W_mlp_d[u]
                other = dc["mlp_u"][..., u] if side == "gate" else dc["mlp_silu_g"][..., u]
                for s in ups:
                    pre = _patched_pre(site, at_l, s, w_read, r_dot_w, r_sq)
                    new_act = (F.silu(pre) * other) if side == "gate" else (other * pre)
                    lg = _suffix_logits(run.resid[ns] + (new_act - act_old)[..., None] * Wd_u, ns)
                    drop = circuit - judge(lg)
                    if drop >= min_edge:
                        edges.append({"source": s, "target": target, "side": side, "drop": drop})
                continue

            if tk == "ov" and side == "gate":
                h, c = map(int, target.split()[2].split("."))
                idx = h * dh + c
                site = f"L{tl} attn"
                ns = _next_site_attn(tl)
                w_read = torch.as_tensor(np.ascontiguousarray(ly.ov[h, c, 0]), dtype=dt, device=dev)
                r_dot_w = run.resid[site][:, at_l] @ w_read
                r_sq = dc["r_a_at_sq"]
                o_hc = run.layers[tl]["o"][:, :, h, c]
                act_old = run.layers[tl]["ov"][..., idx]
                Wo_hc = prep.layers[tl].Wo[idx]
                for s in ups:
                    pre = _patched_pre(site, at_l, s, w_read, r_dot_w, r_sq)
                    new_act = torch.sigmoid(pre) * o_hc
                    lg = _suffix_logits(run.resid[ns] + (new_act - act_old)[..., None] * Wo_hc, ns)
                    drop = circuit - judge(lg)
                    if drop >= min_edge:
                        edges.append({"source": s, "target": target, "side": side, "drop": drop})
                continue

            if tk == "ov" and side == "v" and ly.mixer == "btga":
                h, c = map(int, target.split()[2].split("."))
                idx = h * dh + c
                site = f"L{tl} attn"
                ns = _next_site_attn(tl)
                w_read = torch.as_tensor(np.ascontiguousarray(ly.ov[h, c, 1]), dtype=dt, device=dev)
                r_dot_w = run.resid[site] @ w_read
                r_sq = dc["r_a_sq"]
                A_h = run.layers[tl]["A"][:, h]
                sig_g_hc = dc["sig_g"][:, :, h, c]
                act_old = run.layers[tl]["ov"][..., idx]
                Wo_hc = prep.layers[tl].Wo[idx]
                for s in ups:
                    new_v = _patched_pre(site, every, s, w_read, r_dot_w, r_sq)
                    new_o = torch.bmm(A_h, new_v.unsqueeze(-1)).squeeze(-1)
                    new_act = sig_g_hc * new_o
                    lg = _suffix_logits(run.resid[ns] + (new_act - act_old)[..., None] * Wo_hc, ns)
                    drop = circuit - judge(lg)
                    if drop >= min_edge:
                        edges.append({"source": s, "target": target, "side": side, "drop": drop})
                continue

            if tk == "k" and ly.mixer == "btga":
                h, c = map(int, target.split()[2].split("."))
                site = f"L{tl} attn"
                lk = dc["live_k_h"][h]
                c_pos = lk.index(c)
                w_read = torch.as_tensor(np.ascontiguousarray(ly.k[h, c]), dtype=dt, device=dev)
                r_dot_w = run.resid[site] @ w_read
                r_sq = dc["r_a_sq"]
                k_act_h = dc["k_act"][:, :, h, lk]
                k_act_c = k_act_h[..., c_pos]
                k_sq_other = dc["k_sq_sum"][:, :, h] - k_act_c.pow(2)
                q_routed_h = run.layers[tl]["q_routed"][:, :, h, lk]
                for s in ups:
                    new_kc = F.silu(_patched_pre(site, every, s, w_read, r_dot_w, r_sq))
                    k_act_new = k_act_h.clone()
                    k_act_new[..., c_pos] = new_kc
                    inv_rms = torch.rsqrt((k_sq_other + new_kc.pow(2)).unsqueeze(-1) * (1.0 / dh) + EPS)
                    k_new = k_act_new * inv_rms
                    sc = torch.bmm(q_routed_h, k_new.transpose(1, 2)) * inv_sqrt_d
                    if lst.causal:
                        sc = sc.masked_fill(causal_mask[at_l], float("-inf"))
                    lg = _btga_head_delta_logits(tl, h, sc.softmax(-1))
                    drop = circuit - judge(lg)
                    if drop >= min_edge:
                        edges.append({"source": s, "target": target, "side": side, "drop": drop})
                continue

            if tk == "q" and ly.mixer == "btga":
                h, c = map(int, target.split()[2].split("."))
                site = f"L{tl} attn"
                lq = dc["live_q_h"][h]
                lk = dc["live_k_h"][h]
                if not lk:
                    continue
                c_pos = lq.index(c)
                w_read = torch.as_tensor(np.ascontiguousarray(ly.q[h, c]), dtype=dt, device=dev)
                r_dot_w = run.resid[site][:, at_l] @ w_read
                r_sq = dc["r_a_at_sq"]
                q_act_h = dc["q_act"][:, :, h, lq]
                q_act_c = q_act_h[..., c_pos]
                q_sq_other = dc["q_sq_sum"][:, :, h] - q_act_c.pow(2)
                gamma_h = prep.layers[tl].gamma[h, lq]
                B_h = prep.layers[tl].B[h][lq][:, lk]
                k_h = run.layers[tl]["k"][:, :, h, lk]
                for s in ups:
                    new_qc = F.silu(_patched_pre(site, at_l, s, w_read, r_dot_w, r_sq))
                    q_act_new = q_act_h.clone()
                    q_act_new[..., c_pos] = new_qc
                    inv_rms = torch.rsqrt((q_sq_other + new_qc.pow(2)).unsqueeze(-1) * (1.0 / dh) + EPS)
                    q_routed_new = (q_act_new * inv_rms * gamma_h) @ B_h
                    sc = torch.bmm(q_routed_new, k_h.transpose(1, 2)) * inv_sqrt_d
                    if lst.causal:
                        sc = sc.masked_fill(causal_mask[at_l], float("-inf"))
                    lg = _btga_head_delta_logits(tl, h, sc.softmax(-1))
                    drop = circuit - judge(lg)
                    if drop >= min_edge:
                        edges.append({"source": s, "target": target, "side": side, "drop": drop})
                continue

            # bGDN k / q / v / a / b: exact single-head recurrence (1 channel conv + 1 head GDN)
            if ly.mixer == "bgdn" and prep.layers[tl].mixer_alive:
                site = f"L{tl} attn"
                pl = prep.layers[tl]
                r_sq = dc["r_a_sq"]
                if tk in ("alpha", "beta"):
                    h = int(target.split()[2])
                    w_read = torch.as_tensor(np.ascontiguousarray(ly.a_read[h] if tk == "alpha" else ly.b_read[h]), dtype=dt, device=dev)
                    r_dot_w = run.resid[site] @ w_read
                    for s in ups:
                        pre = _patched_pre(site, every, s, w_read, r_dot_w, r_sq).unsqueeze(2)
                        if tk == "alpha":
                            dec_new = gdn_decay(pre, pl.A_log[h : h + 1], pl.dt_bias_1d[h : h + 1])
                            o_new = _bgdn_head_o(tl, h, alpha_h=dec_new.exp(), decay_h=dec_new, raw_decay_h=pre)
                        else:
                            b_f = pre.float() if pre.dtype in (torch.float16, torch.bfloat16) else pre
                            o_new = _bgdn_head_o(tl, h, beta_h=2.0 * torch.sigmoid(b_f), b_logits_h=pre)
                        drop = circuit - judge(_bgdn_head_delta_logits(tl, h, o_new))
                        if drop >= min_edge:
                            edges.append({"source": s, "target": target, "side": side, "drop": drop})
                    continue

                h, c = map(int, target.split()[2].split("."))
                u_idx = h * dh + c
                if tk == "ov":  # side == "v"
                    w_read = torch.as_tensor(np.ascontiguousarray(ly.ov[h, c, 1]), dtype=dt, device=dev)
                    w_conv = pl.v_conv[u_idx : u_idx + 1]
                    v_h_base = dc["v_act"][:, :, h : h + 1, :]
                elif tk == "k":
                    w_read = torch.as_tensor(np.ascontiguousarray(ly.k[h, c]), dtype=dt, device=dev)
                    w_conv = pl.k_conv[u_idx : u_idx + 1]
                    k_act_h = dc["k_act_f"][:, :, h, :]
                    k_sq_other = dc["k_sq_sum"][:, :, h] - k_act_h[..., c].square()
                else:  # tk == "q"
                    w_read = torch.as_tensor(np.ascontiguousarray(ly.q[h, c]), dtype=dt, device=dev)
                    w_conv = pl.q_conv[u_idx : u_idx + 1]
                    q_act_h = dc["q_act_f"][:, :, h, :]
                    q_sq_other = dc["q_sq_sum"][:, :, h] - q_act_h[..., c].square()
                    B_h_dt = pl.B[h].to(dt)
                r_dot_w = run.resid[site] @ w_read
                for s in ups:
                    lin_c = _patched_pre(site, every, s, w_read, r_dot_w, r_sq).unsqueeze(-1)
                    pre_c = causal_depthwise_conv(lin_c, w_conv).squeeze(-1)
                    act_c = F.silu(pre_c.float()) if pre_c.dtype in (torch.float16, torch.bfloat16) else F.silu(pre_c)
                    if tk == "ov":
                        v_new = v_h_base.clone()
                        v_new[:, :, 0, c] = act_c.to(dt)
                        o_new = _bgdn_head_o(tl, h, v_h=v_new)
                    elif tk == "k":
                        k_act_new = k_act_h.clone()
                        k_act_new[..., c] = act_c
                        k_new = (k_act_new * torch.rsqrt((k_sq_other + act_c.square()).unsqueeze(-1) + EPS)).to(dt).unsqueeze(2)
                        o_new = _bgdn_head_o(tl, h, k_h=k_new)
                    else:  # q
                        q_act_new = q_act_h.clone()
                        q_act_new[..., c] = act_c
                        q_new = (q_act_new * torch.rsqrt((q_sq_other + act_c.square()).unsqueeze(-1) + EPS)).to(dt)[:, at_l]
                        qr_new = (q_new @ B_h_dt).unsqueeze(2)
                        o_new = _bgdn_head_o(tl, h, q_routed_h=qr_new)
                    drop = circuit - judge(_bgdn_head_delta_logits(tl, h, o_new))
                    if drop >= min_edge:
                        edges.append({"source": s, "target": target, "side": side, "drop": drop})
                continue

            read = (target, side)
            for s in ups:
                lg = interpret(lst, x_dev, base=run, prepared=prep, logits_only=True, patch={read: {s: wmeans[s]}}).logits
                drop = circuit - judge(lg)
                if drop >= min_edge:
                    edges.append({"source": s, "target": target, "side": side, "drop": drop})

    # 2. Intra-head bilinear K -> Q edges (cutting B_h[i, j]) and routing Q/ALPHA/BETA -> OV edges.
    for l, ly in enumerate(lst.layers):
        dc = layer_cache[l]
        ns = _next_site_attn(l)
        for h in range(lst.heads):
            k_kept = [c for c in range(dh) if f"L{l} K {h}.{c}" in kept_set]
            q_kept = [c for c in range(dh) if f"L{l} Q {h}.{c}" in kept_set]
            ov_kept = [c for c in range(dh) if f"L{l} OV {h}.{c}" in kept_set]

            # K h.j -> Q h.i through B_h[i, j]
            k_has_q_edge: set[int] = set()
            if ly.mixer == "btga":
                scores_h = dc["scores"][:, h]
                q_h = run.layers[l]["q"][:, :, h, :]
                k_h = run.layers[l]["k"][:, :, h, :]
            for j in k_kept:
                k_name = f"L{l} K {h}.{j}"
                for i in q_kept:
                    b_val = float(ly.B[h, i, j])
                    if b_val == 0.0:
                        continue
                    if ly.mixer == "btga":
                        delta_sc = (q_h[..., i:i+1] * (b_val * inv_sqrt_d)) @ k_h[..., j:j+1].transpose(1, 2)
                        lg = _btga_head_delta_logits(l, h, (scores_h - delta_sc).softmax(-1))
                    elif prep.layers[l].mixer_alive:
                        qr_new = run.layers[l]["q_routed"][:, :, h : h + 1, :].clone()
                        qr_new[:, :, 0, j] = qr_new[:, :, 0, j] - run.layers[l]["q"][:, :, h, i] * b_val
                        lg = _bgdn_head_delta_logits(l, h, _bgdn_head_o(l, h, q_routed_h=qr_new))
                    else:
                        lg = interpret(lst, x_dev, base=run, prepared=prep, logits_only=True, patch_B={(l, h, i, j): 0.0}).logits
                    drop = circuit - judge(lg)
                    if drop >= min_edge:
                        edges.append({
                            "source": k_name,
                            "target": f"L{l} Q {h}.{i}",
                            "side": "B",
                            "drop": drop,
                            "weight": b_val,
                        })
                        k_has_q_edge.add(j)

            if not ov_kept:
                continue

            # Q h.i -> OV h.c, bGDN ALPHA/BETA -> OV h.c, and any active K h.j with no K->Q edge
            route_sources = [f"L{l} Q {h}.{i}" for i in q_kept]
            if ly.mixer == "bgdn":
                for ctrl in (f"L{l} ALPHA {h}", f"L{l} BETA {h}"):
                    if ctrl in kept_set:
                        route_sources.append(ctrl)
            for j in k_kept:
                if j not in k_has_q_edge:
                    route_sources.append(f"L{l} K {h}.{j}")

            o_base_h = run.layers[l]["o"][:, :, h, :]
            sig_g_h = dc["sig_g"][:, :, h, :]
            Wo_h = prep.layers[l].Wo[h * dh : (h + 1) * dh]
            for src in route_sources:
                sk, _ = unit_kind(src)
                if ly.mixer == "btga" and sk in ("q", "k"):
                    sc_idx = int(src.split()[2].split(".")[1])
                    A_abl = _btga_ablate_qk_A(l, h, sk, sc_idx, means[src])
                    o_abl_ov = torch.bmm(A_abl, dc["v"][:, :, h, ov_kept])
                    for pos_c, c in enumerate(ov_kept):
                        delta = (sig_g_h[..., c] * (o_abl_ov[:, :, pos_c] - o_base_h[:, :, c]))[..., None] * Wo_h[c]
                        lg = _suffix_logits(run.resid[ns] + delta, ns)
                        drop = circuit - judge(lg)
                        if drop >= min_edge:
                            edges.append({
                                "source": src,
                                "target": f"L{l} OV {h}.{c}",
                                "side": "route",
                                "drop": drop,
                            })
                else:
                    if ly.mixer == "bgdn" and prep.layers[l].mixer_alive:
                        sc_idx = int(src.split()[2].split(".")[1]) if sk in ("q", "k") else None
                        o_abl = _bgdn_ablate_o(l, h, sk, sc_idx, means[src])
                    else:
                        src_run = interpret(lst, x_dev, ablate={src: means[src]}, base=run, prepared=prep)
                        o_abl = src_run.layers[l]["o"][:, :, h, :]
                    for c in ov_kept:
                        delta = (sig_g_h[..., c] * (o_abl[:, :, c] - o_base_h[:, :, c]))[..., None] * Wo_h[c]
                        lg = _suffix_logits(run.resid[ns] + delta, ns)
                        drop = circuit - judge(lg)
                        if drop >= min_edge:
                            edges.append({
                                "source": src,
                                "target": f"L{l} OV {h}.{c}",
                                "side": "route",
                                "drop": drop,
                            })

    total_units = n_units_raw if n_units_raw is not None else len(run.units)
    out = {
        "task": cfg.task,
        "arch": cfg.arch,
        "mixers": [ly.mixer for ly in lst.layers],
        "seq_len": cfg.seq_len,
        "n_samples": len(x),
        "metric": "1 - RMSE/sd" if scalar else "agreement",
        "n_units": total_units,
        "circuit_agree": circuit,
        "nodes": [{"key": unit_key(u, dh), "name": u, "inside": inside[u]} for u in kept],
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
