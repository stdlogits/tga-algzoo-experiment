"""Shared RelP attribution engine for bTGA, Hybrid, and bGDN etaoin listings.

Used by both `frame.py` (RelP-weighted canonical frame discovery) and `simplify.py` (RelP-ordered
coarse and unit pruning).

Follows `neuron-lens`'s exact RelP derivative rules (`neuron_lens/rules.py`, arXiv:2508.21258) in
float64:
- **LN rule:** pre-sublayer residual RMSNorms and bGDN's per-head output RMSNorm hold their
  `rsqrt` constant (detached denominator).
- **Identity rule:** every SiLU (MLP gate, bTGA Q/K, and bGDN post-conv Q/K/V) linearizes as
  `z * sigmoid(z).detach()`.
- **Half rule (`beta = 0.5`):** elementwise vector gates (`o * sigmoid(g)` and `SiLU(gate) * up`)
  pass half of each factor's change, with true `sigmoid(g)`.
- **True derivative** on scalar/mixing weights and Q/K norms: bTGA Q/K RMSNorms, bilinear scores
  `q @ B_h @ k^T / sqrt(D)`, softmax attention weights, bGDN L2 norms, and the entire bGDN
  delta-rule recurrence (`q`, `k`, `v`, `alpha`, `beta`). Keeping the true derivative on Q/K norms
  and L2 norms cancels the spurious radial component introduced by the pre-sublayer LN rule.

Two pruning-specific choices sit on top of `neuron-lens`'s rules:
- The final RMSNorm before `W_U` keeps its exact derivative (+ `0.15 * logit_spread` for
  classification) so `W_U`-null-space temperature/entropy neurons receive nonzero attribution.
- Per-example attributions are aggregated with `RMS + 0.5 * CVaR_99` (top-1% mean) so rare-branch
  circuits are not drowned out by common-case noise.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .asm import EPS, Listing
from .gdn_ops import causal_depthwise_conv, causal_mask, gdn_decay, gdn_recurrence
from .runtime import configure_cuda_backend

HALF_RULE_BETA = 0.5


def _relp_norm(r: torch.Tensor) -> torch.Tensor:
    """RMSNorm under the LN rule: exact forward, detached rsqrt denominator."""
    return r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + EPS).detach()


def _exact_norm(r: torch.Tensor) -> torch.Tensor:
    """Exact RMSNorm (used at the final readout so W_U-null-space temperature units get grad)."""
    return F.rms_norm(r, (r.shape[-1],), None, EPS)


def _relp_silu(z: torch.Tensor) -> torch.Tensor:
    """SiLU under the identity rule: exact forward, derivative `sigmoid(z)`."""
    lin = z * torch.sigmoid(z).detach()
    return F.silu(z).detach() + (lin - lin.detach())


def _relp_half(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise gate product under the half rule (`beta = 0.5`)."""
    da, db = a - a.detach(), b - b.detach()
    return (a * b).detach() + HALF_RULE_BETA * (da * b.detach() + a.detach() * db)


def _tail_agg_tensor(per_batch: torch.Tensor) -> torch.Tensor:
    """On-device `RMS + 0.5 * CVaR_99` reduction over batch dimension 0 (returns a detached tensor)."""
    pb = per_batch.detach()
    if pb.dtype in (torch.float16, torch.bfloat16):
        pb = pb.float()
    scale = pb.amax(dim=0)
    pb_s = pb / scale.clamp_min(1e-30)
    rms = pb_s.pow(2).mean(dim=0).sqrt() * scale
    B = pb.shape[0]
    if B > 4:
        k = max(1, math.ceil(0.01 * B))
        top1 = pb.topk(k, dim=0, sorted=False).values.mean(dim=0)
        return rms + 0.5 * top1
    return rms


def _tail_agg(per_batch: torch.Tensor) -> np.ndarray:
    """Aggregate per-example attribution `[B, ...]` combining RMS and top-1% mean (`CVaR_99`) so
    units firing strongly on rare (`<= 1%`) branches are not drowned out by common-case noise.

    Runs on-device with max-scaling so `pow(2)` never overflows float32 on CUDA/MPS and only the
    reduced tensor crosses device->host.
    """
    return _tail_agg_tensor(per_batch).cpu().to(torch.float64).numpy()


class _StreamingTailAgg:
    """Chunk-streaming equivalent of `_tail_agg` over batch dimension 0.

    Avoids materializing `[B, ...]` concatenations across chunks and reduces `topk` work by
    keeping only each chunk's top-`k` values (`k = ceil(0.01 * B)`).
    """

    def __init__(self, total_B: int) -> None:
        self.total_B = total_B
        self.k = max(1, math.ceil(0.01 * total_B)) if total_B > 4 else 0
        self._scale: torch.Tensor | None = None
        self._sum_sq_scaled: torch.Tensor | None = None
        self._top_chunks: list[torch.Tensor] = []

    def update(self, chunk: torch.Tensor) -> None:
        pb = chunk.detach()
        if pb.dtype in (torch.float16, torch.bfloat16):
            pb = pb.float()
        c_max = pb.amax(dim=0)
        if self._scale is None:
            self._scale = c_max
            s_safe = c_max.clamp_min(1e-30)
            self._sum_sq_scaled = (pb / s_safe).pow(2).sum(dim=0)
        else:
            new_scale = torch.maximum(self._scale, c_max)
            ratio = self._scale / new_scale.clamp_min(1e-30)
            s_safe = new_scale.clamp_min(1e-30)
            self._sum_sq_scaled = self._sum_sq_scaled * (ratio * ratio) + (pb / s_safe).pow(2).sum(dim=0)
            self._scale = new_scale
        if self.k > 0:
            ck = min(self.k, pb.shape[0])
            self._top_chunks.append(pb.topk(ck, dim=0, sorted=False).values)

    def finalize_tensor(self) -> torch.Tensor:
        assert self._scale is not None and self._sum_sq_scaled is not None
        rms = (self._sum_sq_scaled / float(self.total_B)).sqrt() * self._scale
        if self.k > 0:
            merged = self._top_chunks[0] if len(self._top_chunks) == 1 else torch.cat(self._top_chunks, dim=0)
            top1 = (
                merged.mean(dim=0)
                if merged.shape[0] <= self.k
                else merged.topk(self.k, dim=0, sorted=False).values.mean(dim=0)
            )
            return rms + 0.5 * top1
        return rms

    def finalize(self) -> np.ndarray:
        return self.finalize_tensor().cpu().to(torch.float64).numpy()


def _relp_route_bank(
    sources: list[torch.Tensor],
    query: torch.Tensor,
    bias: torch.Tensor,
    *,
    return_weights: bool = False,
):
    """Banked depth routing under RelP: detached key RMSNorm (LN rule), true softmax derivative."""
    values = torch.stack(sources, dim=0)
    acc_dt = torch.float32 if values.dtype in (torch.float16, torch.bfloat16) else values.dtype
    v_acc = values.to(acc_dt)
    dots = (v_acc * query.to(acc_dt)).sum(dim=-1)
    inv_rms = torch.rsqrt(v_acc.detach().square().mean(dim=-1) + EPS)
    weights = (dots * inv_rms + bias.to(acc_dt)[:, None, None]).softmax(dim=0)
    routed = (weights.to(values.dtype).unsqueeze(-1) * values).sum(dim=0)
    if return_weights:
        return routed, weights.detach().to(values.dtype)
    return routed


def _relp_pass(
    lst: Listing,
    x: torch.Tensor,
    *,
    scalar: bool = False,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    collect_trace: bool = False,
    pos_mask: torch.Tensor | None = None,
    target_tokens: tuple[int, int] | int | None = None,
    target_site: tuple[int, int, torch.Tensor] | None = None,
) -> tuple[dict[str, np.ndarray], dict | None]:
    dev = x.device if device is None else torch.device(device)
    if dev.type == "cuda":
        configure_cuda_backend(dev)
    if dtype is None:
        dtype = torch.float32 if dev.type == "mps" else torch.float64
    elif dev.type == "mps" and dtype == torch.float64:
        dtype = torch.float32
    if x.device != dev:
        x = x.to(dev)

    T_ = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=dev)
    B, T = x.shape
    L, d, M = lst.n_layers, lst.d, lst.mlp_dim
    max_H = max((ly.heads for ly in lst.layers), default=lst.heads)
    max_D = max((ly.head_dim for ly in lst.layers), default=lst.head_dim)
    last = lst.readout == "last"
    use_br = lst.routing_block_size > 0
    K_br = lst.routing_block_size
    causal = causal_mask(T, dev) if lst.causal else None
    every = slice(None)

    emb_writes: dict[str, torch.Tensor] = {}
    if lst.vocab is not None:
        w_tok = T_(lst.embed)[x]
        r = w_tok
        if collect_trace:
            emb_writes["token"] = w_tok.detach()
    else:
        w_x = x.to(dtype)[..., None] * T_(lst.embed[0])
        r = w_x
        if collect_trace:
            emb_writes["x"] = w_x.detach()
    if lst.val_bias is not None:
        r = r + T_(lst.val_bias)
    if lst.pos_embed:
        w_pos = T_(lst.pos)[:T].unsqueeze(0).expand(B, T, d)
        r = r + w_pos
        if collect_trace:
            emb_writes["pos"] = w_pos.detach()
    r = r.requires_grad_(True)

    q_list: list[torch.Tensor | None] = []
    qr_list: list[torch.Tensor | None] = []
    k_list: list[torch.Tensor | None] = []
    a_list: list[tuple[torch.Tensor, torch.Tensor] | None] = []
    b_list: list[tuple[torch.Tensor, torch.Tensor] | None] = []
    ov_acts: list[torch.Tensor | None] = []
    mlp_acts: list[torch.Tensor | None] = []
    live_heads_per_layer: list[list[int]] = []
    layer_traces: list[dict] = []

    bank_sources: list[torch.Tensor] = [r] if use_br else []
    cell_partial: torch.Tensor | None = None

    for l, ly in enumerate(lst.layers):
        H, D = ly.heads, ly.head_dim
        at = slice(-1, None) if last and l == L - 1 else every
        Tq = 1 if at != every else T
        is_last_only = last and l == L - 1

        opens = use_br and (l % K_br == 0)
        rt_b_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
        attn_rw_t: torch.Tensor | None = None
        if use_br:
            attn_srcs = bank_sources if opens else [*bank_sources, cell_partial]
            if ly.attn_router is not None:
                if collect_trace:
                    r, attn_rw_t = _relp_route_bank(
                        attn_srcs,
                        T_(ly.attn_router[0]),
                        torch.as_tensor(ly.attn_router[1], dtype=rt_b_dt, device=dev),
                        return_weights=True,
                    )
                else:
                    r = _relp_route_bank(attn_srcs, T_(ly.attn_router[0]), torch.as_tensor(ly.attn_router[1], dtype=rt_b_dt, device=dev))
            else:
                r = sum(attn_srcs[1:], attn_srcs[0])

        lh = [h for h in range(H) if ly.ov[h, :, 2].any()]
        live_heads_per_layer.append(lh)
        lt: dict = {"mixer": ly.mixer, "lh": lh, "at": at} if collect_trace else {}
        if collect_trace and attn_rw_t is not None:
            lt["attn_rw"] = attn_rw_t
        attn_write_br: torch.Tensor | None = None
        if not lh:
            q_list.append(None)
            qr_list.append(None)
            k_list.append(None)
            a_list.append(None)
            b_list.append(None)
            ov_acts.append(None)
            r = r[:, at]
        else:
            Hl = len(lh)
            HlD = Hl * D
            inv_rms_a = torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + EPS).detach()
            nr = r * inv_rms_a
            B_mat = T_(ly.B[lh])
            if collect_trace:
                lt["inv_rms_attn"] = inv_rms_a

            if ly.mixer == "btga":
                W_qg = T_(np.concatenate([ly.q[lh].reshape(HlD, d), ly.ov[lh, :, 0].reshape(HlD, d)], axis=0))
                W_kv = T_(np.concatenate([ly.k[lh].reshape(HlD, d), ly.ov[lh, :, 1].reshape(HlD, d)], axis=0))
                q_pre_f, g_pre = (nr[:, at] @ W_qg.T).split(HlD, dim=-1)
                k_pre_f, v_f = (nr @ W_kv.T).split(HlD, dim=-1)
                if collect_trace:
                    q_pre_f.retain_grad()
                    k_pre_f.retain_grad()
                    v_f.retain_grad()
                    g_pre.retain_grad()
                q_pre = q_pre_f.reshape(B, Tq, Hl, D)
                k_pre = k_pre_f.reshape(B, T, Hl, D)
                qs, ks = _relp_silu(q_pre), _relp_silu(k_pre)
                # Q/K norms keep their true derivative (neuron-lens: include_qk_norms=False)
                q = qs * torch.rsqrt(qs.pow(2).mean(-1, keepdim=True) + EPS) * T_(ly.gamma[lh])
                k = ks * torch.rsqrt(ks.pow(2).mean(-1, keepdim=True) + EPS)
                q.retain_grad()
                k.retain_grad()

                # Bilinear scores and softmax keep their true derivative
                q_routed_h = torch.matmul(q.transpose(1, 2), B_mat)
                q_routed_h.retain_grad()
                scores = torch.matmul(q_routed_h, k.permute(0, 2, 3, 1)) * (1.0 / math.sqrt(D))
                if lst.causal:
                    scores = scores.masked_fill(causal[at], float("-inf"))
                A = scores.softmax(-1)

                v = v_f.reshape(B, T, Hl, D)
                g = torch.sigmoid(g_pre)
                o_h = torch.matmul(A, v.transpose(1, 2)).transpose(1, 2)
                o = o_h.reshape(B, Tq, HlD)
                act_ov = _relp_half(o, g)
                act_ov.retain_grad()

                q_list.append(q)
                qr_list.append(q_routed_h)
                k_list.append(k)
                a_list.append(None)
                b_list.append(None)
                ov_acts.append(act_ov)
                if collect_trace:
                    lt.update({
                        "q_pre": q_pre_f,
                        "k_pre": k_pre_f,
                        "v_pre": v_f,
                        "g_pre": g_pre,
                        "A": A.detach(),
                        "v": v.detach(),
                        "o": o_h.detach(),
                        "sig_g": g.detach().reshape(B, Tq, Hl, D),
                        "B_mat": B_mat.detach(),
                    })
                attn_write_br = act_ov @ T_(ly.ov[lh, :, 2].reshape(HlD, d))
                r = r[:, at] + attn_write_br
            else:  # bgdn
                W_all = T_(
                    np.concatenate(
                        [
                            ly.q[lh].reshape(HlD, d),
                            ly.k[lh].reshape(HlD, d),
                            ly.ov[lh, :, 1].reshape(HlD, d),
                            ly.a_read[lh],
                            ly.b_read[lh],
                        ],
                        axis=0,
                    )
                )
                qkv_lin, raw_a, raw_b = (nr @ W_all.T).split((3 * HlD, Hl, Hl), dim=-1)
                g_pre = nr[:, at] @ T_(ly.ov[lh, :, 0].reshape(HlD, d)).T
                if collect_trace:
                    qkv_lin.retain_grad()
                    raw_a.retain_grad()
                    raw_b.retain_grad()
                    g_pre.retain_grad()

                qkv_conv = T_(
                    np.concatenate(
                        [
                            ly.q_conv[lh].reshape(HlD, lst.conv_size),
                            ly.k_conv[lh].reshape(HlD, lst.conv_size),
                            ly.v_conv[lh].reshape(HlD, lst.conv_size),
                        ],
                        axis=0,
                    )
                )
                qkv_pre = causal_depthwise_conv(qkv_lin, qkv_conv)
                q_act, k_act, v_act = _relp_silu(qkv_pre).split(HlD, dim=-1)
                q_act = q_act.reshape(B, T, Hl, D)
                k_act = k_act.reshape(B, T, Hl, D)
                v_act = v_act.reshape(B, T, Hl, D)

                # L2 norms, alpha/beta, and the delta-rule recurrence keep their true derivative
                q_full = q_act * torch.rsqrt(q_act.square().sum(dim=-1, keepdim=True) + EPS)
                k = k_act * torch.rsqrt(k_act.square().sum(dim=-1, keepdim=True) + EPS)
                q = q_full[:, at]
                q.retain_grad()
                k.retain_grad()

                decay_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
                decay = gdn_decay(
                    raw_a,
                    torch.as_tensor(np.ascontiguousarray(ly.A_log[lh]), dtype=decay_dt, device=dev),
                    torch.as_tensor(np.ascontiguousarray(ly.dt_bias[lh]), dtype=decay_dt, device=dev),
                )
                decay.retain_grad()
                alpha = decay.exp()
                raw_b_f = raw_b.float() if raw_b.dtype in (torch.float16, torch.bfloat16) else raw_b
                raw_b_f.retain_grad()
                beta = 2.0 * torch.sigmoid(raw_b_f)
                alpha.retain_grad()
                beta.retain_grad()

                q_routed_h = torch.matmul(q.transpose(1, 2), B_mat)
                q_routed_h.retain_grad()
                q_h = q_routed_h * (D ** -0.5)
                out_raw, _ = gdn_recurrence(
                    q_h, k.transpose(1, 2), v_act.transpose(1, 2),
                    alpha.transpose(1, 2), beta.transpose(1, 2),
                    decay_h=decay.transpose(1, 2),
                    b_logits=raw_b_f,
                    last_only=is_last_only,
                )
                # Output RMSNorm takes the LN rule; output gate takes the half rule with true sigmoid
                inv_rms_o = torch.rsqrt(out_raw.pow(2).mean(-1, keepdim=True) + EPS).detach()
                o = out_raw * inv_rms_o
                g = torch.sigmoid(g_pre)
                act_ov = _relp_half(o.reshape(B, Tq, HlD), g)
                act_ov.retain_grad()

                q_list.append(q)
                qr_list.append(q_routed_h)
                k_list.append(k)
                a_list.append((alpha, decay))
                b_list.append((beta, raw_b_f))
                ov_acts.append(act_ov)
                if collect_trace:
                    lt.update({
                        "qkv_lin": qkv_lin,
                        "raw_a": raw_a,
                        "raw_b": raw_b,
                        "g_pre": g_pre,
                        "v_act": v_act.detach(),
                        "alpha": alpha.detach(),
                        "beta": beta.detach(),
                        "inv_rms_o": inv_rms_o,
                        "sig_g": g.detach().reshape(B, Tq, Hl, D),
                        "B_mat": B_mat.detach(),
                        "is_last_only": is_last_only,
                    })
                attn_write_br = act_ov @ T_(ly.ov[lh, :, 2].reshape(HlD, d))
                r = r[:, at] + attn_write_br

        if use_br:
            aw = attn_write_br if attn_write_br is not None else torch.zeros_like(r)
            cell_partial = aw if opens else cell_partial[:, at] + aw
            mlp_srcs = [*[s[:, at] for s in bank_sources], cell_partial]
            if ly.mlp_router is not None:
                if collect_trace:
                    r, mlp_rw_t = _relp_route_bank(
                        mlp_srcs,
                        T_(ly.mlp_router[0]),
                        torch.as_tensor(ly.mlp_router[1], dtype=rt_b_dt, device=dev),
                        return_weights=True,
                    )
                    lt["mlp_rw"] = mlp_rw_t
                else:
                    r = _relp_route_bank(mlp_srcs, T_(ly.mlp_router[0]), torch.as_tensor(ly.mlp_router[1], dtype=rt_b_dt, device=dev))
            else:
                r = sum(mlp_srcs[1:], mlp_srcs[0])

        mlp_write_br: torch.Tensor | None = None
        if M > 0 and ly.mlp[:, 2].any():
            inv_rms_m = torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + EPS).detach()
            nrm = r * inv_rms_m
            W_gu = T_(ly.mlp[:, :2].transpose(1, 0, 2).reshape(2 * M, d))
            g_m, u_m = (nrm @ W_gu.T).split(M, dim=-1)
            if collect_trace:
                g_m.retain_grad()
                u_m.retain_grad()
                lt["inv_rms_mlp"] = inv_rms_m
                lt["mlp_g_pre"] = g_m
                lt["mlp_u_pre"] = u_m
            act_m = _relp_half(_relp_silu(g_m), u_m)
            act_m.retain_grad()
            mlp_acts.append(act_m)
            mlp_write_br = act_m @ T_(ly.mlp[:, 2])
            r = r + mlp_write_br
        else:
            mlp_acts.append(None)
        if use_br:
            if mlp_write_br is not None:
                cell_partial = cell_partial + mlp_write_br
            if (l + 1) % K_br == 0 or l == L - 1:
                bank_sources.append(cell_partial)
                cell_partial = None
        if collect_trace:
            layer_traces.append(lt)
            if target_site is not None and l == target_site[0]:
                lt["_zooid_r"] = r

    readout_rw_t: torch.Tensor | None = None
    if use_br:
        at_f = slice(-1, None) if last else every
        final_srcs = [s[:, at_f] if s.shape[1] > 1 and at_f != every else s for s in bank_sources]
        if lst.readout_router is not None:
            rt_b_dt = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
            if collect_trace:
                r, readout_rw_t = _relp_route_bank(
                    final_srcs,
                    T_(lst.readout_router[0]),
                    torch.as_tensor(lst.readout_router[1], dtype=rt_b_dt, device=dev),
                    return_weights=True,
                )
            else:
                r = _relp_route_bank(final_srcs, T_(lst.readout_router[0]), torch.as_tensor(lst.readout_router[1], dtype=rt_b_dt, device=dev))
        else:
            r = sum(final_srcs[1:], final_srcs[0])

    nr_out = _exact_norm(r)
    if collect_trace:
        nr_out.retain_grad()
        inv_rms_out = torch.rsqrt(r.detach().pow(2).mean(-1, keepdim=True) + EPS)

    W_U_t = T_(lst.reads)

    def _tok_objective(flat_lg: torch.Tensor, pm_w: torch.Tensor | None) -> torch.Tensor:
        if target_tokens is not None:
            if isinstance(target_tokens, tuple):
                t_pos, t_neg = target_tokens
                per_tok = flat_lg[:, t_pos] - flat_lg[:, t_neg]
            else:
                per_tok = flat_lg[:, int(target_tokens)]
            return (per_tok * pm_w).sum() if pm_w is not None else per_tok.sum()
        if scalar:
            return (flat_lg[:, 0] * pm_w).sum() if pm_w is not None else flat_lg[:, 0].sum()
        top2 = flat_lg.detach().topk(min(2, flat_lg.shape[-1]), dim=-1).indices
        if top2.shape[-1] == 2:
            idx = torch.arange(len(flat_lg), device=dev)
            margin = flat_lg[idx, top2[:, 0]] - flat_lg[idx, top2[:, 1]]
            centered = flat_lg - flat_lg.mean(dim=-1, keepdim=True)
            spread = torch.sqrt(centered.pow(2).mean(dim=-1) + 1e-12)
            per_tok = margin + 0.15 * spread
            return (per_tok * pm_w).sum() if pm_w is not None else per_tok.sum()
        return (flat_lg[:, 0] * pm_w).sum() if pm_w is not None else flat_lg[:, 0].sum()

    # Siphonophore zooid target: trace an intermediate residual direction at `(layer_l, pos_t)`!
    if target_site is not None:
        z_l, z_pos, z_dir = target_site
        z_dir_t = z_dir.to(device=dev, dtype=dtype)
        z_r = layer_traces[z_l].pop("_zooid_r") if (collect_trace and z_l < len(layer_traces) and "_zooid_r" in layer_traces[z_l]) else r
        obj = (z_r[:, z_pos] @ z_dir_t).sum()
        logits = (nr_out.detach() @ W_U_t.T)
        if last:
            logits = logits[:, -1]
    # When pos_mask is active and no full trace is needed, gather masked positions BEFORE `@ W_U.T`
    # so large-vocabulary LMs (V >= 50k) never materialize full `[B, T, V]` logits/grad buffers!
    elif pos_mask is not None and not last and not collect_trace:
        pm = pos_mask.to(device=dev, dtype=dtype).reshape(-1)
        nz = pm > 0
        nr_sel = nr_out.reshape(-1, d)[nz]
        pm_w = pm[nz]
        flat = nr_sel @ W_U_t.T
        obj = _tok_objective(flat, pm_w)
    else:
        logits = nr_out @ W_U_t.T
        if last:
            logits = logits[:, -1]
        if pos_mask is not None and logits.ndim == 3:
            pm = pos_mask.to(device=dev, dtype=logits.dtype).reshape(-1)
            flat = logits.reshape(-1, logits.shape[-1])
            nz = pm > 0
            flat = flat[nz]
            pm_w = pm[nz]
        else:
            flat = logits.reshape(-1, logits.shape[-1])
            pm_w = None
        obj = _tok_objective(flat, pm_w)
    obj.backward()

    q_s = np.zeros((L, max_H, max_D))
    k_s = np.zeros((L, max_H, max_D))
    B_s = np.zeros((L, max_H, max_D, max_D))
    ov_s = np.zeros((L, max_H, max_D))
    mlp_s = np.zeros((L, M))
    a_s = np.zeros((L, max_H))
    b_s = np.zeros((L, max_H))

    # Accumulate all reduced score tensors on-device and transfer in ONE GPU->CPU sync.
    packed_parts: list[torch.Tensor] = []
    packed_meta: list[tuple[str, int, list[int] | None, tuple[int, ...]]] = []

    def _enqueue(name: str, layer_i: int, lh_i: list[int] | None, t: torch.Tensor, shape: tuple[int, ...]) -> None:
        packed_parts.append(t.reshape(-1))
        packed_meta.append((name, layer_i, lh_i, shape))

    def _g(t: torch.Tensor) -> torch.Tensor:
        return t.grad.detach() if t.grad is not None else torch.zeros_like(t)

    for l, ly in enumerate(lst.layers):
        D = ly.head_dim
        lh = live_heads_per_layer[l]
        if lh and ov_acts[l] is not None:
            Hl = len(lh)
            ov_g = _g(ov_acts[l])
            ov_b = (ov_acts[l].detach() * ov_g).abs().sum(dim=1)
            _enqueue("ov", l, lh, _tail_agg_tensor(ov_b), (Hl, D))

            q_d, g_q = q_list[l].detach(), _g(q_list[l])
            _enqueue("q", l, lh, _tail_agg_tensor((q_d * g_q).abs().sum(dim=1)), (Hl, D))

            k_d, g_k = k_list[l].detach(), _g(k_list[l])
            if ly.mixer == "btga":
                # Softmax is shift-invariant across keys: centering k scores key-constant channels at 0
                # while keeping static positional keys nonzero.
                k_eff = k_d - k_d.mean(dim=1, keepdim=True)
            else:
                # In bGDN, a constant key is a valid accumulator key.
                k_eff = k_d
            _enqueue("k", l, lh, _tail_agg_tensor((k_eff * g_k).abs().sum(dim=1)), (Hl, D))

            g_qr = _g(qr_list[l])  # [B, Hl, Tq, D]
            Tq_l = q_d.shape[1]
            qa_flat = q_d.abs().transpose(1, 2).reshape(B * Hl, Tq_l, D)
            ga_flat = g_qr.abs().reshape(B * Hl, Tq_l, D)
            B_raw = torch.bmm(qa_flat.transpose(1, 2), ga_flat).view(B, Hl, D, D)
            _enqueue("B", l, lh, _tail_agg_tensor(B_raw), (Hl, D, D))

            if a_list[l] is not None:
                a_t, d_t = a_list[l]
                a_d = a_t.detach()
                if a_t.grad is not None:
                    g_a = a_t.grad.detach()
                elif d_t.grad is not None:
                    # WY/FLA differentiates through decay = log(alpha); mask alpha <= 1e-4 where
                    # dL/d(decay) = alpha * dL/d(alpha) is dominated by cumsum cancellation noise.
                    dg = d_t.grad.detach()
                    g_a = torch.where(a_d > 1e-4, dg / a_d.clamp_min(1e-4), torch.zeros_like(dg))
                else:
                    g_a = torch.zeros_like(a_d)
                a_cent = a_d - a_d.mean(dim=(0, 1), keepdim=True)
                _enqueue("alpha", l, lh, _tail_agg_tensor((a_cent * g_a).abs().sum(dim=1)), (Hl,))
            if b_list[l] is not None:
                b_t, rb_t = b_list[l]
                b_d = b_t.detach()
                if b_t.grad is not None:
                    g_b = b_t.grad.detach()
                elif rb_t.grad is not None:
                    # FLA differentiates through pre-sigmoid beta logits; mask saturated sigmoid tails.
                    rbg = rb_t.grad.detach()
                    dbeta_drb = b_d * (1.0 - 0.5 * b_d)
                    g_b = torch.where(dbeta_drb > 1e-4, rbg / dbeta_drb.clamp_min(1e-4), torch.zeros_like(rbg))
                else:
                    g_b = torch.zeros_like(b_d)
                b_cent = b_d - b_d.mean(dim=(0, 1), keepdim=True)
                _enqueue("beta", l, lh, _tail_agg_tensor((b_cent * g_b).abs().sum(dim=1)), (Hl,))

            if collect_trace:
                lt = layer_traces[l]
                lt["ov_act"] = ov_acts[l].detach()
                lt["ov_grad"] = ov_g.reshape(B, -1, Hl, D)
                lt["q"] = q_d
                lt["k"] = k_d
                if ly.mixer == "btga":
                    lt["g_q_pre"] = _g(lt.pop("q_pre"))
                    lt["g_k_pre"] = _g(lt.pop("k_pre"))
                    lt["g_v_pre"] = _g(lt.pop("v_pre"))
                    lt["g_g_pre"] = _g(lt.pop("g_pre"))
                else:
                    g_qkv = _g(lt.pop("qkv_lin"))
                    lt["g_q_pre"], lt["g_k_pre"], lt["g_v_pre"] = g_qkv.split(Hl * D, dim=-1)
                    lt["g_a_pre"] = _g(lt.pop("raw_a"))
                    lt["g_b_pre"] = _g(lt.pop("raw_b"))
                    lt["g_g_pre"] = _g(lt.pop("g_pre"))

        if M > 0 and mlp_acts[l] is not None:
            m_g = _g(mlp_acts[l])
            m_b = (mlp_acts[l].detach() * m_g).abs().sum(dim=1)
            _enqueue("mlp", l, None, _tail_agg_tensor(m_b), (M,))
            if collect_trace:
                lt = layer_traces[l]
                lt["mlp_act"] = mlp_acts[l].detach()
                lt["g_mlp_g_pre"] = _g(lt.pop("mlp_g_pre"))
                lt["g_mlp_u_pre"] = _g(lt.pop("mlp_u_pre"))

    if packed_parts:
        flat_cpu = torch.cat(packed_parts, dim=0).cpu().to(torch.float64).numpy()
        off = 0
        target_map = {"q": q_s, "k": k_s, "B": B_s, "ov": ov_s, "mlp": mlp_s, "alpha": a_s, "beta": b_s}
        for name, layer_i, lh_i, shape in packed_meta:
            sz = math.prod(shape)
            arr = flat_cpu[off : off + sz].reshape(shape)
            off += sz
            lD = lst.layers[layer_i].head_dim
            if name == "B":
                assert lh_i is not None
                B_s[layer_i, lh_i, :lD, :lD] = arr * np.abs(lst.layers[layer_i].B[lh_i]).astype(np.float64)
            elif name in ("q", "k", "ov"):
                assert lh_i is not None
                target_map[name][layer_i, lh_i, :lD] = arr
            elif lh_i is not None:
                target_map[name][layer_i, lh_i] = arr
            else:
                target_map[name][layer_i] = arr

    scores_out = {"q": q_s, "k": k_s, "B": B_s, "ov": ov_s, "mlp": mlp_s, "alpha": a_s, "beta": b_s}
    if not collect_trace:
        return scores_out, None
    trace = {
        "device": dev,
        "dtype": dtype,
        "logits": logits.detach(),
        "emb_writes": emb_writes,
        "layers": layer_traces,
        "inv_rms_out": inv_rms_out,
        "g_nr_out": nr_out.grad.detach() if nr_out.grad is not None else torch.zeros_like(nr_out),
        "readout_rw": readout_rw_t,
    }
    return scores_out, trace


def relp_attribution(
    lst: Listing,
    x: torch.Tensor,
    *,
    scalar: bool = False,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    pos_mask: torch.Tensor | None = None,
    target_tokens: tuple[int, int] | int | None = None,
    target_site: tuple[int, int, torch.Tensor] | None = None,
) -> dict[str, np.ndarray]:
    """Single forward + RelP backward pass ranking every K, Q, B_h, alpha, beta, OV, and MLP unit."""
    scores, _ = _relp_pass(
        lst, x, scalar=scalar, dtype=dtype, device=device, collect_trace=False,
        pos_mask=pos_mask, target_tokens=target_tokens, target_site=target_site,
    )
    return scores


def relp_trace(
    lst: Listing,
    x: torch.Tensor,
    *,
    scalar: bool = False,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    pos_mask: torch.Tensor | None = None,
    target_tokens: tuple[int, int] | int | None = None,
    target_site: tuple[int, int, torch.Tensor] | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    """Run `relp_attribution` and also return the detached pre-activation gradients and forward
    activations needed for `neuron-lens`-style residual push and intra-head routing edges."""
    scores, trace = _relp_pass(
        lst, x, scalar=scalar, dtype=dtype, device=device, collect_trace=True,
        pos_mask=pos_mask, target_tokens=target_tokens, target_site=target_site,
    )
    assert trace is not None
    return scores, trace
