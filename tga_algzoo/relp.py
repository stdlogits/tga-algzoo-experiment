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

from .asm import EPS, Listing, _causal_depthwise_conv, _gdn_recurrence_exact

HALF_RULE_BETA = 0.5


def _relp_norm(r: torch.Tensor) -> torch.Tensor:
    """RMSNorm under the LN rule: exact forward, detached rsqrt denominator."""
    return r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + EPS).detach()


def _exact_norm(r: torch.Tensor) -> torch.Tensor:
    """Exact RMSNorm (used at the final readout so W_U-null-space temperature units get grad)."""
    return r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + EPS)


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
    rms = per_batch.pow(2).mean(dim=0).sqrt()
    B = per_batch.shape[0]
    if B > 4:
        k = max(1, math.ceil(0.01 * B))
        top1 = per_batch.topk(k, dim=0).values.mean(dim=0)
        return (rms + 0.5 * top1).numpy()
    return rms.numpy()


def relp_attribution(lst: Listing, x: torch.Tensor, *, scalar: bool = False) -> dict[str, np.ndarray]:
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
    T_ = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64)
    B, T = x.shape
    L, H, D, d, M = lst.n_layers, lst.heads, lst.head_dim, lst.d, lst.mlp_dim
    HD, last = H * D, lst.readout == "last"
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)
    every = slice(None)

    r = T_(lst.embed)[x] if lst.vocab is not None else x.double()[..., None] * T_(lst.embed[0])
    if lst.val_bias is not None:
        r = r + T_(lst.val_bias)
    if lst.pos_embed:
        r = r + T_(lst.pos)[:T]
    r = r.requires_grad_(True)

    q_list: list[torch.Tensor] = []
    qr_list: list[torch.Tensor] = []
    k_list: list[torch.Tensor] = []
    a_list: list[torch.Tensor | None] = []
    b_list: list[torch.Tensor | None] = []
    ov_acts: list[torch.Tensor] = []
    mlp_acts: list[torch.Tensor | None] = []

    for l, ly in enumerate(lst.layers):
        at = slice(-1, None) if last and l == L - 1 else every
        Tq = 1 if at != every else T
        is_last_only = last and l == L - 1
        nr = _relp_norm(r)
        B_mat = T_(ly.B)

        if ly.mixer == "btga":
            q_pre = (nr[:, at] @ T_(ly.q.reshape(HD, d)).T).reshape(B, Tq, H, D)
            k_pre = (nr @ T_(ly.k.reshape(HD, d)).T).reshape(B, T, H, D)
            qs, ks = _relp_silu(q_pre), _relp_silu(k_pre)
            # Q/K norms keep their true derivative (neuron-lens: include_qk_norms=False)
            q = qs * torch.rsqrt(qs.pow(2).mean(-1, keepdim=True) + EPS) * T_(ly.gamma)
            k = ks * torch.rsqrt(ks.pow(2).mean(-1, keepdim=True) + EPS)
            q.retain_grad()
            k.retain_grad()

            # Bilinear scores and softmax keep their true derivative
            q_routed = torch.einsum("bihc,hcd->bihd", q, B_mat)
            q_routed.retain_grad()
            scores = torch.einsum("bihd,bjhd->bhij", q_routed, k) * (1.0 / math.sqrt(D))
            if lst.causal:
                scores = scores.masked_fill(causal[at], float("-inf"))
            A = scores.softmax(-1)

            v = (nr @ T_(ly.ov[:, :, 1].reshape(HD, d)).T).reshape(B, T, H, D)
            g = torch.sigmoid(nr[:, at] @ T_(ly.ov[:, :, 0].reshape(HD, d)).T)
            o = torch.einsum("bhij,bjhc->bihc", A, v).reshape(B, Tq, HD)
            act_ov = _relp_half(o, g)
            act_ov.retain_grad()

            q_list.append(q)
            qr_list.append(q_routed)
            k_list.append(k)
            a_list.append(None)
            b_list.append(None)
            ov_acts.append(act_ov)
            r = r[:, at] + act_ov @ T_(ly.ov[:, :, 2].reshape(HD, d))
        else:  # bgdn
            q_lin = nr @ T_(ly.q.reshape(HD, d)).T
            k_lin = nr @ T_(ly.k.reshape(HD, d)).T
            v_lin = nr @ T_(ly.ov[:, :, 1].reshape(HD, d)).T
            raw_a = nr @ T_(ly.a_read).T
            raw_b = nr @ T_(ly.b_read).T
            g_pre = nr[:, at] @ T_(ly.ov[:, :, 0].reshape(HD, d)).T

            q_pre = _causal_depthwise_conv(q_lin, T_(ly.q_conv.reshape(HD, lst.conv_size)))
            k_pre = _causal_depthwise_conv(k_lin, T_(ly.k_conv.reshape(HD, lst.conv_size)))
            v_pre = _causal_depthwise_conv(v_lin, T_(ly.v_conv.reshape(HD, lst.conv_size)))

            q_act = _relp_silu(q_pre).reshape(B, T, H, D)
            k_act = _relp_silu(k_pre).reshape(B, T, H, D)
            v_act = _relp_silu(v_pre).reshape(B, T, H, D)

            # L2 norms, alpha/beta, and the delta-rule recurrence keep their true derivative
            q_full = q_act * torch.rsqrt(q_act.square().sum(dim=-1, keepdim=True) + EPS)
            k = k_act * torch.rsqrt(k_act.square().sum(dim=-1, keepdim=True) + EPS)
            q = q_full[:, at]
            q.retain_grad()
            k.retain_grad()

            decay = -torch.exp(T_(ly.A_log))[None, None, :] * F.softplus(raw_a + T_(ly.dt_bias)[None, None, :])
            alpha = decay.exp()
            beta = 2.0 * torch.sigmoid(raw_b)
            alpha.retain_grad()
            beta.retain_grad()

            q_routed = torch.einsum("bihc,hcd->bihd", q, B_mat)
            q_routed.retain_grad()
            q_h = q_routed.transpose(1, 2) * (D ** -0.5)
            out_raw = _gdn_recurrence_exact(
                q_h, k.transpose(1, 2), v_act.transpose(1, 2),
                alpha.transpose(1, 2), beta.transpose(1, 2),
                last_only=is_last_only,
            )
            # Output RMSNorm takes the LN rule; output gate takes the half rule with true sigmoid
            o = _relp_norm(out_raw)
            g = torch.sigmoid(g_pre)
            act_ov = _relp_half(o.reshape(B, Tq, HD), g)
            act_ov.retain_grad()

            q_list.append(q)
            qr_list.append(q_routed)
            k_list.append(k)
            a_list.append(alpha)
            b_list.append(beta)
            ov_acts.append(act_ov)
            r = r[:, at] + act_ov @ T_(ly.ov[:, :, 2].reshape(HD, d))

        if M > 0:
            nrm = _relp_norm(r)
            act_m = _relp_half(_relp_silu(nrm @ T_(ly.mlp[:, 0]).T), nrm @ T_(ly.mlp[:, 1]).T)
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
            margin = flat[torch.arange(len(flat)), top2[:, 0]] - flat[torch.arange(len(flat)), top2[:, 1]]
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
        ov_b = (ov_acts[l].detach() * ov_acts[l].grad.detach()).abs().sum(dim=1)
        ov_s[l] = _tail_agg(ov_b).reshape(H, D)

        if M > 0 and mlp_acts[l] is not None:
            m_b = (mlp_acts[l].detach() * mlp_acts[l].grad.detach()).abs().sum(dim=1)
            mlp_s[l] = _tail_agg(m_b)

        q_d, g_q = q_list[l].detach(), q_list[l].grad.detach()
        q_s[l] = _tail_agg((q_d * g_q).abs().sum(dim=1))

        k_d, g_k = k_list[l].detach(), k_list[l].grad.detach()
        if ly.mixer == "btga":
            # Softmax is shift-invariant across keys: centering k scores key-constant channels at 0
            # while keeping static positional keys nonzero.
            k_eff = k_d - k_d.mean(dim=1, keepdim=True)
        else:
            # In bGDN, a constant key is a valid accumulator key.
            k_eff = k_d
        k_s[l] = _tail_agg((k_eff * g_k).abs().sum(dim=1))

        g_qr = qr_list[l].grad.detach()
        B_abs = torch.as_tensor(np.abs(ly.B), dtype=torch.float64)
        B_b = torch.einsum("bthi,bthj->bhij", q_d.abs(), g_qr.abs()) * B_abs[None]
        B_s[l] = _tail_agg(B_b)

        if a_list[l] is not None:
            a_d, g_a = a_list[l].detach(), a_list[l].grad.detach()
            a_cent = a_d - a_d.mean(dim=(0, 1), keepdim=True)
            a_s[l] = _tail_agg((a_cent * g_a).abs().sum(dim=1))
        if b_list[l] is not None:
            b_d, g_b = b_list[l].detach(), b_list[l].grad.detach()
            b_cent = b_d - b_d.mean(dim=(0, 1), keepdim=True)
            b_s[l] = _tail_agg((b_cent * g_b).abs().sum(dim=1))

    return {"q": q_s, "k": k_s, "B": B_s, "ov": ov_s, "mlp": mlp_s, "alpha": a_s, "beta": b_s}
