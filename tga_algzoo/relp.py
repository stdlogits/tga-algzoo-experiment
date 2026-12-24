"""Shared RelP attribution engine for bTGA, Hybrid, and bGDN etaoin listings.

Used by both `frame.py` (RelP-weighted canonical frame discovery) and `simplify.py` (RelP-ordered
coarse and unit pruning).

Implements `neuron-lens` RelP rules in float64:
- Pre-sublayer RMSNorm / per-head RMSNorm & L2Norm: LN rule (detached denominator).
- SiLU: identity rule `z * sigmoid(z).detach()` (exact forward, derivative `sigma(z)`).
- Gated / bilinear products: half rule (`beta = 0.5`).
- bTGA softmax: adaptive-temperature softmax backward (true derivative when `std(scores) <= 1.5`,
  softened on saturated pointer heads so relevance still flows to Q, K, B_h, and earlier layers).
- bGDN delta-rule recurrence: linear state-transition transport `alpha_t (I - beta_t k_t k_t^T)`
  with `<= 1` spectral norm (preventing `0.5^T` temporal vanishing) and half-rule attribution to
  `alpha`, `beta`, `k`, and `q`, with full value transport on `v`.
- Final RMSNorm: exact gradient + `0.15 * logit_spread` objective for classification so
  `W_U`-null-space temperature/entropy units receive accurate attribution.
- Aggregation: `RMS + 0.5 * CVaR_99` (top-1% mean) so rare-branch circuits are not drowned out.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .asm import EPS, Listing, _causal_depthwise_conv

HALF_RULE_BETA = 0.5


def _relp_norm(r: torch.Tensor) -> torch.Tensor:
    return r / torch.sqrt(r.pow(2).mean(-1, keepdim=True) + EPS).detach()


def _exact_norm(r: torch.Tensor) -> torch.Tensor:
    return r / torch.sqrt(r.pow(2).mean(-1, keepdim=True) + EPS)


def _relp_silu(z: torch.Tensor) -> torch.Tensor:
    """SiLU under neuron-lens's RelP identity rule: exact forward, derivative sigma(z)."""
    lin = z * torch.sigmoid(z).detach()
    return F.silu(z).detach() + (lin - lin.detach())


def _relp_half(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise product under neuron-lens's RelP half rule (beta = 0.5)."""
    da, db = a - a.detach(), b - b.detach()
    return (a * b).detach() + HALF_RULE_BETA * (da * b.detach() + a.detach() * db)


def _relp_sigmoid(z: torch.Tensor) -> torch.Tensor:
    y = torch.sigmoid(z)
    ys = torch.sigmoid(z / 3.0)
    return y.detach() + (ys - ys.detach())


def _relp_softmax(scores: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Exact softmax forward; adaptive-temperature softmax backward (equals true derivative when
    `std(scores) <= 1.5`, softens saturated pointer heads so relevance flows to Q/K/B and early
    layers)."""
    s_fwd = scores.masked_fill(mask, float("-inf")) if mask is not None else scores
    A = s_fwd.softmax(-1)
    with torch.no_grad():
        if mask is not None:
            valid = ~mask
            s_v = scores.masked_fill(mask, 0.0)
            cnt = valid.sum(-1, keepdim=True).clamp(min=1)
            mu = s_v.sum(-1, keepdim=True) / cnt
            sd = (((s_v - mu).pow(2) * valid).sum(-1, keepdim=True) / cnt).sqrt().mean(dim=(0, 2), keepdim=True)
        else:
            sd = scores.std(dim=-1, keepdim=True).mean(dim=(0, 2), keepdim=True)
        temp = (sd / 1.5).clamp(min=1.0)
    s_soft = (scores / temp).masked_fill(mask, float("-inf")) if mask is not None else (scores / temp)
    A_soft = s_soft.softmax(-1)
    return A.detach() + (A_soft - A_soft.detach())


def _relp_gdn_recurrence(
    q_h: torch.Tensor,
    k_h: torch.Tensor,
    v_h: torch.Tensor,
    alpha_h: torch.Tensor,
    beta_h: torch.Tensor,
    *,
    last_only: bool = False,
) -> torch.Tensor:
    """Exact-forward delta-rule recurrence with RelP backward rules.

    State persistence uses the exact linear transition `alpha_t (I - beta_t k_t k_t^T)` (spectral
    norm <= 1, avoiding `0.5^T` exponential decay across time), values flow with weight 1.0
    (matching `A @ v` in bTGA), and `alpha`, `beta`, `k`, `q` receive half-rule (`0.5`) attribution.
    """
    B, H, T, D = k_h.shape
    BH = B * H
    ks = k_h.reshape(BH, T, D).unbind(1)
    vs = v_h.reshape(BH, T, D).unbind(1)
    alphas = alpha_h.reshape(BH, T, 1, 1).unbind(1)
    betas = beta_h.reshape(BH, T, 1).unbind(1)

    state = k_h.new_zeros(BH, D, D)
    outputs = []
    qs = None if last_only else q_h.reshape(BH, T, D).unbind(1)

    for t in range(T):
        a_t = alphas[t]          # [BH, 1, 1]
        b_t = betas[t]           # [BH, 1]
        k_t = ks[t]              # [BH, D]
        v_t = vs[t]              # [BH, D]

        a_d, b_d, k_d, s_d = a_t.detach(), b_t.detach(), k_t.detach(), state.detach()

        # 1. Decay step: linear transport on state, half-rule on alpha_t
        s_dec = state * a_d + HALF_RULE_BETA * (a_t - a_d) * s_d
        s_dec_d = s_dec.detach()

        # 2. Erase prediction: pred = k_t^T @ s_dec (linear transport on s_dec, half-rule on k_t)
        pred_s = torch.bmm(k_d.unsqueeze(1), s_dec).squeeze(1)
        pred_k = torch.bmm(k_t.unsqueeze(1), s_dec_d).squeeze(1)
        pred = pred_s + HALF_RULE_BETA * (pred_k - pred_k.detach())

        # 3. Delta write: (b_t * k_t) (v_t - pred)^T
        diff = v_t - pred
        diff_d = diff.detach()
        w_fwd = torch.bmm((b_t * k_t).unsqueeze(2), diff.unsqueeze(1))
        w_diff = torch.bmm((b_d * k_d).unsqueeze(2), diff.unsqueeze(1))
        w_k = torch.bmm((b_d * k_t).unsqueeze(2), diff_d.unsqueeze(1))
        w_b = torch.bmm((b_t * k_d).unsqueeze(2), diff_d.unsqueeze(1))
        state = (
            s_dec
            + w_fwd.detach()
            + (w_diff - w_diff.detach())
            + HALF_RULE_BETA * ((w_k - w_k.detach()) + (w_b - w_b.detach()))
        )

        if not last_only:
            q_t = qs[t]
            o_fwd = torch.bmm(q_t.unsqueeze(1), state).squeeze(1)
            o_s = torch.bmm(q_t.detach().unsqueeze(1), state).squeeze(1)
            o_q = torch.bmm(q_t.unsqueeze(1), state.detach()).squeeze(1)
            outputs.append(o_fwd.detach() + (o_s - o_s.detach()) + HALF_RULE_BETA * (o_q - o_q.detach()))

    if last_only:
        q_last = q_h[:, :, -1:].reshape(BH, 1, D)
        o_fwd = torch.bmm(q_last, state)
        o_s = torch.bmm(q_last.detach(), state)
        o_q = torch.bmm(q_last, state.detach())
        out = o_fwd.detach() + (o_s - o_s.detach()) + HALF_RULE_BETA * (o_q - o_q.detach())
        return out.view(B, H, 1, D).transpose(1, 2)

    return torch.stack(outputs, dim=1).view(B, H, T, D).transpose(1, 2)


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
            q = (qs / torch.sqrt(qs.pow(2).mean(-1, keepdim=True) + EPS).detach()) * T_(ly.gamma)
            k = ks / torch.sqrt(ks.pow(2).mean(-1, keepdim=True) + EPS).detach()
            q.retain_grad()
            k.retain_grad()

            q_routed = torch.einsum("bihc,hcd->bihd", q, B_mat)
            q_routed.retain_grad()
            q_scaled = q_routed * (1.0 / math.sqrt(D))
            s_fwd = torch.einsum("bihd,bjhd->bhij", q_scaled, k)
            s_q = torch.einsum("bihd,bjhd->bhij", q_scaled, k.detach())
            s_k = torch.einsum("bihd,bjhd->bhij", q_scaled.detach(), k)
            scores = s_fwd.detach() + HALF_RULE_BETA * ((s_q - s_q.detach()) + (s_k - s_k.detach()))
            A = _relp_softmax(scores, causal[at] if lst.causal else None)

            v = (nr @ T_(ly.ov[:, :, 1].reshape(HD, d)).T).reshape(B, T, H, D)
            g = _relp_sigmoid(nr[:, at] @ T_(ly.ov[:, :, 0].reshape(HD, d)).T)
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

            q_full = q_act * torch.rsqrt(q_act.square().sum(dim=-1, keepdim=True) + EPS).detach()
            k = k_act * torch.rsqrt(k_act.square().sum(dim=-1, keepdim=True) + EPS).detach()
            q = q_full[:, at]
            q.retain_grad()
            k.retain_grad()

            decay = -torch.exp(T_(ly.A_log))[None, None, :] * F.softplus(raw_a + T_(ly.dt_bias)[None, None, :])
            alpha = decay.exp()
            beta = 2.0 * _relp_sigmoid(raw_b)
            alpha.retain_grad()
            beta.retain_grad()

            q_routed = torch.einsum("bihc,hcd->bihd", q, B_mat)
            q_routed.retain_grad()
            q_h = q_routed.transpose(1, 2) * (D ** -0.5)
            out_raw = _relp_gdn_recurrence(
                q_h, k.transpose(1, 2), v_act.transpose(1, 2),
                alpha.transpose(1, 2), beta.transpose(1, 2),
                last_only=is_last_only,
            )
            o = out_raw / torch.sqrt(out_raw.pow(2).mean(-1, keepdim=True) + EPS).detach()
            g = _relp_sigmoid(g_pre)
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
