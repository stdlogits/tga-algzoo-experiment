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


def _tail_agg(per_batch: torch.Tensor) -> np.ndarray:
    """Aggregate per-example attribution `[B, ...]` combining RMS and top-1% mean (`CVaR_99`) so
    units firing strongly on rare (`<= 1%`) branches are not drowned out by common-case noise."""
    pb = per_batch.detach().cpu().double()
    rms = pb.pow(2).mean(dim=0).sqrt()
    B = pb.shape[0]
    if B > 4:
        k = max(1, math.ceil(0.01 * B))
        top1 = pb.topk(k, dim=0).values.mean(dim=0)
        return (rms + 0.5 * top1).numpy()
    return rms.numpy()


def relp_attribution(
    lst: Listing,
    x: torch.Tensor,
    *,
    scalar: bool = False,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> dict[str, np.ndarray]:
    """Single forward + RelP backward pass ranking every K, Q, B_h, alpha, beta, OV, and MLP unit.

    Returns a dict of float64 numpy arrays:
      - `q`:     [L, H, D]
      - `k`:     [L, H, D]
      - `B`:     [L, H, D, D]
      - `ov`:    [L, H, D]
      - `mlp`:   [L, M]
      - `alpha`: [L, H]  (nonzero on bGDN layers, 0 on bTGA layers)
      - `beta`:  [L, H]  (nonzero on bGDN layers, 0 on bTGA layers)

    Strictly invariant to orthogonal residual rotations (`asm.reframe(lst, Q)`).
    """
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
    L, H, D, d, M = lst.n_layers, lst.heads, lst.head_dim, lst.d, lst.mlp_dim
    HD, last = H * D, lst.readout == "last"
    causal = causal_mask(T, dev) if lst.causal else None
    every = slice(None)

    r = T_(lst.embed)[x] if lst.vocab is not None else x.to(dtype)[..., None] * T_(lst.embed[0])
    if lst.val_bias is not None:
        r = r + T_(lst.val_bias)
    if lst.pos_embed:
        r = r + T_(lst.pos)[:T]
    r = r.requires_grad_(True)

    q_list: list[torch.Tensor | None] = []
    qr_list: list[torch.Tensor | None] = []
    k_list: list[torch.Tensor | None] = []
    a_list: list[tuple[torch.Tensor, torch.Tensor] | None] = []
    b_list: list[torch.Tensor | None] = []
    ov_acts: list[torch.Tensor | None] = []
    mlp_acts: list[torch.Tensor | None] = []
    live_heads_per_layer: list[list[int]] = []

    for l, ly in enumerate(lst.layers):
        at = slice(-1, None) if last and l == L - 1 else every
        Tq = 1 if at != every else T
        is_last_only = last and l == L - 1

        lh = [h for h in range(H) if ly.ov[h, :, 2].any()]
        live_heads_per_layer.append(lh)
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
            nr = _relp_norm(r)
            B_mat = T_(ly.B[lh])

            if ly.mixer == "btga":
                W_qg = T_(np.concatenate([ly.q[lh].reshape(HlD, d), ly.ov[lh, :, 0].reshape(HlD, d)], axis=0))
                W_kv = T_(np.concatenate([ly.k[lh].reshape(HlD, d), ly.ov[lh, :, 1].reshape(HlD, d)], axis=0))
                q_pre_f, g_pre = (nr[:, at] @ W_qg.T).split(HlD, dim=-1)
                k_pre_f, v_f = (nr @ W_kv.T).split(HlD, dim=-1)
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
                o = torch.matmul(A, v.transpose(1, 2)).transpose(1, 2).reshape(B, Tq, HlD)
                act_ov = _relp_half(o, g)
                act_ov.retain_grad()

                q_list.append(q)
                qr_list.append(q_routed_h)
                k_list.append(k)
                a_list.append(None)
                b_list.append(None)
                ov_acts.append(act_ov)
                r = r[:, at] + act_ov @ T_(ly.ov[lh, :, 2].reshape(HlD, d))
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

                decay = gdn_decay(raw_a, T_(ly.A_log[lh]), T_(ly.dt_bias[lh]))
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
                o = _relp_norm(out_raw)
                g = torch.sigmoid(g_pre)
                act_ov = _relp_half(o.reshape(B, Tq, HlD), g)
                act_ov.retain_grad()

                q_list.append(q)
                qr_list.append(q_routed_h)
                k_list.append(k)
                a_list.append((alpha, decay))
                b_list.append((beta, raw_b_f))
                ov_acts.append(act_ov)
                r = r[:, at] + act_ov @ T_(ly.ov[lh, :, 2].reshape(HlD, d))

        if M > 0 and ly.mlp[:, 2].any():
            nrm = _relp_norm(r)
            W_gu = T_(ly.mlp[:, :2].transpose(1, 0, 2).reshape(2 * M, d))
            g_m, u_m = (nrm @ W_gu.T).split(M, dim=-1)
            act_m = _relp_half(_relp_silu(g_m), u_m)
            act_m.retain_grad()
            mlp_acts.append(act_m)
            r = r + act_m @ T_(ly.mlp[:, 2])
        else:
            mlp_acts.append(None)

    logits = _exact_norm(r) @ T_(lst.reads).T
    if last:
        logits = logits[:, -1]
    if scalar:
        obj = logits[..., 0].sum()
    else:
        flat = logits.reshape(-1, logits.shape[-1])
        top2 = flat.detach().topk(min(2, flat.shape[-1]), dim=-1).indices
        if top2.shape[-1] == 2:
            idx = torch.arange(len(flat), device=dev)
            margin = flat[idx, top2[:, 0]] - flat[idx, top2[:, 1]]
            centered = flat - flat.mean(dim=-1, keepdim=True)
            spread = torch.sqrt(centered.pow(2).mean(dim=-1) + 1e-12)
            obj = (margin + 0.15 * spread).sum()
        else:
            obj = flat[:, 0].sum()
    obj.backward()

    q_s = np.zeros((L, H, D))
    k_s = np.zeros((L, H, D))
    B_s = np.zeros((L, H, D, D))
    ov_s = np.zeros((L, H, D))
    mlp_s = np.zeros((L, M))
    a_s = np.zeros((L, H))
    b_s = np.zeros((L, H))

    for l, ly in enumerate(lst.layers):
        lh = live_heads_per_layer[l]
        if lh and ov_acts[l] is not None:
            Hl = len(lh)
            ov_b = (ov_acts[l].detach() * ov_acts[l].grad.detach()).abs().sum(dim=1)
            ov_s[l, lh] = _tail_agg(ov_b).reshape(Hl, D)

            q_d, g_q = q_list[l].detach(), q_list[l].grad.detach()
            q_s[l, lh] = _tail_agg((q_d * g_q).abs().sum(dim=1))

            k_d, g_k = k_list[l].detach(), k_list[l].grad.detach()
            if ly.mixer == "btga":
                # Softmax is shift-invariant across keys: centering k scores key-constant channels at 0
                # while keeping static positional keys nonzero.
                k_eff = k_d - k_d.mean(dim=1, keepdim=True)
            else:
                # In bGDN, a constant key is a valid accumulator key.
                k_eff = k_d
            k_s[l, lh] = _tail_agg((k_eff * g_k).abs().sum(dim=1))

            g_qr = qr_list[l].grad.detach().transpose(1, 2)
            B_abs = torch.as_tensor(np.abs(ly.B[lh]), dtype=dtype, device=dev)
            B_b = torch.einsum("bthi,bthj->bhij", q_d.abs(), g_qr.abs()) * B_abs[None]
            B_s[l, lh] = _tail_agg(B_b)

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
                a_s[l, lh] = _tail_agg((a_cent * g_a).abs().sum(dim=1))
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
                b_s[l, lh] = _tail_agg((b_cent * g_b).abs().sum(dim=1))

        if M > 0 and mlp_acts[l] is not None:
            m_b = (mlp_acts[l].detach() * mlp_acts[l].grad.detach()).abs().sum(dim=1)
            mlp_s[l] = _tail_agg(m_b)

    return {"q": q_s, "k": k_s, "B": B_s, "ov": ov_s, "mlp": mlp_s, "alpha": a_s, "beta": b_s}
