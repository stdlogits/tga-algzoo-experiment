"""Neuron-lens-style circuit tracing (QK, OV, MLP) and deductive mechanistic estimation.

Because TGA applies elementwise SiLU + RMSNorm to queries and keys and an
elementwise sigmoid output gate before W_o, every layer exposes three privileged
unit types analogous to neuron-lens:
- QK neurons: additive per-channel attention-score terms q_{t,h,c} * k_{s,h,c} / sqrt(d_h)
- OV neurons: gated value channels sigma(w_g . h_t) * sum_s p_{t,s} (w_V . h_s) writing w_O
- SwiGLU MLP neurons: SiLU(w_gate . h) * (w_up . h) writing w_down

For continuous permutation-symmetric rank tasks (argmax, 2nd_argmax, argmedian,
median), this module also provides a deductive mechanistic accuracy/loss
estimator that exploits the learned (val_embed + p_mean) vs. orthogonal dP
subspace split via deterministic order-statistic quadrature + L cyclic position
probes (zero random input sampling). Its compute budget is measured in matmul
FLOPs and expressed in single-sample forward-pass equivalents, so it can be
compared with Monte Carlo at the same cost.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

from .models import ModelConfig, TGATransformer, count_parameters
from .tasks import sample_batch, step_generator
from .train import evaluate

RANK_TASKS = frozenset({"argmax", "2nd_argmax", "argmedian", "median"})


def target_rank_for_task(task: str, seq_len: int) -> int | None:
    """Descending rank index (0 = max .. seq_len - 1 = min) for rank tasks, or None."""
    if task == "argmax":
        return 0
    if task == "2nd_argmax":
        return 1
    if task in ("argmedian", "median"):
        # ARC's task_argmedian uses argsort[..., seq_len // 2] (ascending),
        # which is descending index (seq_len - 1 - seq_len // 2).
        return seq_len - 1 - (seq_len // 2)
    return None


def _normal_icdf(p: torch.Tensor) -> torch.Tensor:
    return math.sqrt(2.0) * torch.erfinv(2.0 * p.clamp(1e-7, 1.0 - 1e-7) - 1.0)


def _gl01(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    nodes, weights = np.polynomial.legendre.leggauss(n)
    return (
        torch.tensor(0.5 * (nodes + 1.0), dtype=torch.float64),
        torch.tensor(0.5 * weights, dtype=torch.float64),
    )


def build_rank_quadrature(
    seq_len: int,
    target_rank: int,
    *,
    n_mid: int = 3,
    n_hi: int = 5,
    n_lo: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic Gauss-Legendre quadrature over the boundary order statistics.

    Returns:
      X_sorted: [Q, seq_len] descending standard-normal sequences
      W:        [Q] quadrature weights summing to 1.0

    - target_rank == 0 (argmax): 2D quadrature over (U_(0), U_(1))
    - 0 < target_rank < seq_len - 1 (2nd_argmax, argmedian, median): 3D quadrature
      over (U_(r*-1), U_(r*), U_(r*+1)) using the exact Beta(b+1, a+1) marginal of
      U_(r*) and warped boundary gaps near t -> 1, with exact conditional beta
      expectations for the remaining order statistics.
    """
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    if not 0 <= target_rank < seq_len:
        raise ValueError(f"target_rank {target_rank} out of range for seq_len={seq_len}")

    a = target_rank
    b = seq_len - 1 - target_rank

    if a == 0:
        t1_n, t1_w = _gl01(n_mid)
        s_lo, w_lo = _gl01(n_lo)
        t_lo_n, t_lo_w = 1.0 - s_lo**2, 2.0 * s_lo * w_lo
        t1, t_lo = torch.meshgrid(t1_n, t_lo_n, indexing="ij")
        w = (t1_w[:, None] * t_lo_w[None, :]).reshape(-1)
        u0 = t1.reshape(-1) ** (1.0 / seq_len)
        u1 = u0 * (t_lo.reshape(-1) ** (1.0 / (seq_len - 1)))
        cols = [u0[:, None], u1[:, None]]
        k_rest = seq_len - 2
        if k_rest > 0:
            fracs = torch.arange(k_rest, 0, -1, dtype=torch.float64) / (k_rest + 1.0)
            cols.append(u1[:, None] * fracs[None, :])
        u_all = torch.cat(cols, dim=1)
        return _normal_icdf(u_all).float(), (w / w.sum()).float()

    if b == 0:
        # Mirror of a == 0 if ever requested for argmin.
        x_s, w = build_rank_quadrature(
            seq_len, 0, n_mid=n_mid, n_hi=n_lo, n_lo=n_hi
        )
        return (-x_s.flip(dims=[1])), w

    u_n, u_w = _gl01(n_mid)
    log_beta = math.lgamma(b + 1) + math.lgamma(a + 1) - math.lgamma(seq_len + 1)
    pdf_u = torch.exp(b * torch.log(u_n) + a * torch.log(1.0 - u_n) - log_beta)
    wu = u_w * pdf_u
    wu = wu / wu.sum()

    s_hi, w_hi = _gl01(n_hi)
    t_hi_n, t_hi_w = 1.0 - s_hi**2, 2.0 * s_hi * w_hi
    s_lo, w_lo = _gl01(n_lo)
    t_lo_n, t_lo_w = 1.0 - s_lo**2, 2.0 * s_lo * w_lo

    um, t_hi, t_lo = torch.meshgrid(u_n, t_hi_n, t_lo_n, indexing="ij")
    w = (wu[:, None, None] * t_hi_w[None, :, None] * t_lo_w[None, None, :]).reshape(-1)
    um, t_hi, t_lo = um.reshape(-1), t_hi.reshape(-1), t_lo.reshape(-1)

    u_hi = 1.0 - (1.0 - um) * (t_hi ** (1.0 / a))
    u_lo = um * (t_lo ** (1.0 / b))

    cols = []
    if a > 1:
        f_hi = torch.arange(a - 1, 0, -1, dtype=torch.float64) / float(a)
        cols.append(u_hi[:, None] + (1.0 - u_hi)[:, None] * f_hi[None, :])
    cols.extend([u_hi[:, None], um[:, None], u_lo[:, None]])
    if b > 1:
        f_lo = torch.arange(b - 1, 0, -1, dtype=torch.float64) / float(b)
        cols.append(u_lo[:, None] * f_lo[None, :])
    u_all = torch.cat(cols, dim=1)
    return _normal_icdf(u_all).float(), (w / w.sum()).float()


def _build_pair_permutations(seq_len: int, target_rank: int) -> torch.Tensor:
    """Deterministic L*(L-1) permutations covering every ordered pair for (target, neighbor)."""
    comp_rank = 1 if target_rank == 0 else target_rank - 1
    rows = []
    for p_tgt in range(seq_len):
        for p_comp in range(seq_len):
            if p_comp == p_tgt:
                continue
            rest = [p for p in range(seq_len) if p != p_tgt and p != p_comp]
            k = (p_tgt + p_comp) % len(rest) if rest else 0
            rest_rot = rest[k:] + rest[:k]
            perm = [0] * seq_len
            perm[target_rank] = p_tgt
            perm[comp_rank] = p_comp
            it = iter(rest_rot)
            for r in range(seq_len):
                if r != target_rank and r != comp_rank:
                    perm[r] = next(it)
            rows.append(perm)
    return torch.tensor(rows, dtype=torch.long)


def _rms_norm_with_extra(x: torch.Tensor, norm_mod: nn.Module, extra_ms: torch.Tensor) -> torch.Tensor:
    """Exact RMSNorm when x omits an orthogonal subspace of mean-square extra_ms."""
    ms = x.float().pow(2).mean(dim=-1, keepdim=True) + extra_ms
    return (x.float() * torch.rsqrt(ms + norm_mod.eps) * norm_mod.weight.float()).to(x.dtype)


def measure_subspace_split(model: TGATransformer) -> dict:
    """Measure separation between (val_embed, p_mean) and zero-mean position-ID dP."""
    cfg = model.cfg
    seq_len = cfg.seq_len
    if model.pos_embed is None or model.val_embed is None:
        return {"available": False}

    pos = model.pos_embed.weight.detach().cpu()[:seq_len]
    p_mean = pos.mean(dim=0, keepdim=True)
    dp = pos - p_mean
    v = model.val_embed.weight.detach().cpu().squeeze(-1)
    v_unit = v / v.norm().clamp_min(1e-8)

    p_norms = pos.norm(dim=-1)
    cos_vp = (pos @ v_unit) / p_norms.clamp_min(1e-8)
    sv_dp = torch.linalg.svdvals(dp)
    rank_dp = int((sv_dp > 0.05).sum().item())

    def leak_ratio(w: torch.Tensor, gamma: torch.Tensor | None = None) -> float:
        w_cpu = w.detach().cpu()
        we = w_cpu if gamma is None else w_cpu * gamma.detach().cpu()[None, :]
        dp_std = (dp @ we.T).std(dim=0).norm().item()
        v_eff = (we @ v).norm().item()
        return dp_std / max(v_eff, 1e-8)

    leaks: dict[str, float] = {}
    for li, blk in enumerate(model.blocks):
        ga = blk.pre_attn_norm.weight
        leaks[f"L{li}_q"] = round(leak_ratio(blk.attn.q_proj.weight, ga), 4)
        leaks[f"L{li}_k"] = round(leak_ratio(blk.attn.k_proj.weight, ga), 4)
        leaks[f"L{li}_v"] = round(leak_ratio(blk.attn.v_proj.weight, ga), 4)
        leaks[f"L{li}_gate"] = round(leak_ratio(blk.attn.gate_proj.weight, ga), 4)
        if blk.mlp is not None:
            gm = blk.pre_mlp_norm.weight
            leaks[f"L{li}_mlp_gate"] = round(leak_ratio(blk.mlp.gate_proj.weight, gm), 4)
            leaks[f"L{li}_mlp_up"] = round(leak_ratio(blk.mlp.up_proj.weight, gm), 4)
    leaks["unembed"] = round(leak_ratio(model.unembed.weight, model.final_norm.weight), 4)

    out = {
        "available": True,
        "val_norm": round(v.norm().item(), 3),
        "pos_norm_min": round(p_norms.min().item(), 3),
        "pos_norm_mean": round(p_norms.mean().item(), 3),
        "pos_norm_max": round(p_norms.max().item(), 3),
        "cos_pos_val_mean": round(cos_vp.mean().item(), 3),
        "cos_pos_val_std": round(cos_vp.std(unbiased=False).item(), 4),
        "dp_rank": rank_dp,
        "dp_singular_values": [round(s, 3) for s in sv_dp.tolist()],
        "dp_leak_ratio": leaks,
    }
    if model.eot_embed is not None:
        eot_v = model.eot_embed.detach().cpu().squeeze() + model.pos_embed.weight.detach().cpu()[seq_len]
        out["eot_norm"] = round(eot_v.norm().item(), 3)
        out["cos_eot_val"] = round(((eot_v @ v_unit) / eot_v.norm().clamp_min(1e-8)).item(), 3)
    return out


@torch.no_grad()
def trace_circuit(
    model: nn.Module,
    cfg: ModelConfig,
    *,
    n_samples: int = 4096,
    seed: int = 0,
) -> dict:
    """Trace a TGATransformer circuit in QK, OV, and SwiGLU MLP neurons."""
    if not isinstance(model, TGATransformer):
        raise ValueError("trace_circuit requires a TGATransformer model")
    model.eval()
    dev = next(model.parameters()).device
    seq_len = cfg.seq_len
    tgt_rank = target_rank_for_task(cfg.task, seq_len)

    gen = step_generator(seed + 424_242, 0)
    x, y = sample_batch(
        cfg.task,
        seq_len,
        n_samples,
        generator=gen,
        device=dev,
        input_range=cfg.input_range,
    )
    out, cache = model.forward_with_cache(x)
    x_cpu = x.detach().cpu()
    y_cpu = y.detach().cpu()
    out_cpu = out.detach().cpu()

    if cfg.task_type == "dist":
        eval_metric = {"accuracy": (out_cpu.argmax(dim=-1) == y_cpu).float().mean().item()}
    else:
        mse = ((out_cpu.squeeze(-1) - y_cpu.float()) ** 2).mean().item()
        eval_metric = {"rmse": math.sqrt(max(mse, 0.0))}

    has_ranks = cfg.input_type == "continuous"
    if has_ranks:
        order = x_cpu.argsort(dim=-1, descending=True)
        b_idx = torch.arange(x_cpu.shape[0])
        if tgt_rank is not None:
            ranks_show = sorted(
                set([0, max(0, tgt_rank - 1), tgt_rank, min(seq_len - 1, tgt_rank + 1), seq_len - 1])
            )
        else:
            ranks_show = sorted(set([0, 1, seq_len // 2, seq_len - 1]))
    else:
        order = None
        b_idx = None
        ranks_show = []

    v_unit: torch.Tensor | None = None
    if model.val_embed is not None:
        v = model.val_embed.weight.detach().cpu().squeeze(-1)
        v_unit = v / v.norm().clamp_min(1e-8)

    def cos_v(w: torch.Tensor) -> list[float | None]:
        if v_unit is None:
            return [None] * w.shape[0]
        wn = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return [round(val, 2) for val in (wn @ v_unit).tolist()]

    w_un = (
        model.unembed.weight.detach().cpu()
        * model.final_norm.weight.detach().cpu()[None, :]
    )

    layers_out = []
    for li, (blk, lc) in enumerate(zip(model.blocks, cache.layers)):
        n_heads = blk.attn.n_heads
        n_kv = blk.attn.n_kv_heads
        kv_rep = blk.attn.kv_repeat
        dh = blk.attn.head_dim

        ga = blk.pre_attn_norm.weight.detach().cpu()
        wq = blk.attn.q_proj.weight.detach().cpu() * ga[None, :]
        wk = blk.attn.k_proj.weight.detach().cpu() * ga[None, :]
        wv = blk.attn.v_proj.weight.detach().cpu() * ga[None, :]
        wg = blk.attn.gate_proj.weight.detach().cpu() * ga[None, :]
        wo = blk.attn.o_proj.weight.detach().cpu()
        qn = blk.attn.q_norm.detach().cpu().reshape(-1)

        q_cos = cos_v(wq)
        k_cos = cos_v(wk)
        v_cos = cos_v(wv)
        g_cos = cos_v(wg)
        o_cos = cos_v(wo.T)

        q_act = lc.q.detach().cpu()
        k_act = lc.k.detach().cpu()
        ov_act = lc.ov_units.detach().cpu()
        gate_act = lc.attn_gate.detach().cpu()
        attn_w = lc.attn_weights.detach().cpu()

        # QK neurons
        qk_list = []
        for hi in range(n_heads):
            kvh = hi // kv_rep
            for c in range(dh):
                n = hi * dh + c
                k_idx = kvh * dh + c
                entry: dict = {
                    "unit": f"h{hi}:c{c}",
                    "q_norm": round(qn[n].item(), 2),
                    "cos_v_q": q_cos[n],
                    "cos_v_k": k_cos[k_idx],
                    "q_ro": round(q_act[:, -1, hi, c].mean().item(), 2),
                }
                if has_ranks and order is not None and b_idx is not None:
                    entry["q_by_rank"] = [
                        round(q_act[b_idx, order[:, r], hi, c].mean().item(), 2)
                        for r in ranks_show
                    ]
                    entry["k_by_rank"] = [
                        round(k_act[b_idx, order[:, r], kvh, c].mean().item(), 2)
                        for r in ranks_show
                    ]
                    if li == cfg.n_layers - 1:
                        entry["ro_score_by_rank"] = [
                            round(
                                (q_act[:, -1, hi, c] * k_act[b_idx, order[:, r], kvh, c])
                                .mean()
                                .item()
                                / math.sqrt(dh),
                                2,
                            )
                            for r in ranks_show
                        ]
                qk_list.append(entry)

        # OV neurons
        ov_list = []
        for hi in range(n_heads):
            kvh = hi // kv_rep
            for c in range(dh):
                n = hi * dh + c
                v_idx = kvh * dh + c
                ro_std = ov_act[:, -1, n].std().item()
                in_std = ov_act[:, :seq_len, n].std().item()
                entry = {
                    "unit": f"h{hi}:c{c}",
                    "w_o_norm": round(wo[:, n].norm().item(), 2),
                    "cos_v_v": v_cos[v_idx],
                    "cos_v_g": g_cos[n],
                    "cos_v_o": o_cos[n],
                    "gate_in": round(gate_act[:, :seq_len, n].mean().item(), 2),
                    "gate_ro": round(gate_act[:, -1, n].mean().item(), 2),
                    "in_std": round(in_std, 3),
                    "ro_std": round(ro_std, 3),
                }
                if has_ranks and order is not None and b_idx is not None:
                    entry["act_by_rank"] = [
                        round(ov_act[b_idx, order[:, r], n].mean().item(), 2)
                        for r in ranks_show
                    ]
                if li == cfg.n_layers - 1:
                    logit_vec = w_un @ wo[:, n]
                    eff = (
                        ro_std * logit_vec.std().item()
                        if cfg.output_size > 1
                        else ro_std * logit_vec.abs().item()
                    )
                    entry["logit_eff"] = round(eff, 2)
                ov_list.append(entry)

        # MLP neurons
        mlp_list = []
        if blk.mlp is not None and lc.mlp_units is not None and lc.mlp_gate is not None:
            gm = blk.pre_mlp_norm.weight.detach().cpu()
            wmg = blk.mlp.gate_proj.weight.detach().cpu() * gm[None, :]
            wmu = blk.mlp.up_proj.weight.detach().cpu() * gm[None, :]
            wmd = blk.mlp.down_proj.weight.detach().cpu()
            mg_cos = cos_v(wmg)
            mu_cos = cos_v(wmu)
            md_cos = cos_v(wmd.T)
            m_act = lc.mlp_units.detach().cpu()
            m_gate = lc.mlp_gate.detach().cpu()

            next_wk = None
            next_dh = dh
            if li + 1 < cfg.n_layers:
                nb = model.blocks[li + 1]
                next_wk = (
                    nb.attn.k_proj.weight.detach().cpu()
                    * nb.pre_attn_norm.weight.detach().cpu()[None, :]
                )
                next_dh = nb.attn.head_dim

            for u in range(cfg.mlp_dim):
                in_std = m_act[:, :seq_len, u].std().item()
                ro_std = m_act[:, -1, u].std().item()
                pos_frac = (m_gate[:, :seq_len, u] > 0).float().mean().item()
                dead = in_std < 0.01 and ro_std < 0.01
                entry = {
                    "unit": u,
                    "dead": dead,
                    "w_d_norm": round(wmd[:, u].norm().item(), 2),
                    "gate_pos_pct": round(100.0 * pos_frac, 1),
                    "cos_v_g": mg_cos[u],
                    "cos_v_u": mu_cos[u],
                    "cos_v_d": md_cos[u],
                    "in_std": round(in_std, 3),
                    "ro_std": round(ro_std, 3),
                }
                if has_ranks and order is not None and b_idx is not None:
                    entry["act_by_rank"] = [
                        round(m_act[b_idx, order[:, r], u].mean().item(), 2)
                        for r in ranks_show
                    ]
                if next_wk is not None:
                    k_proj = next_wk @ wmd[:, u]
                    top_k = int(k_proj.abs().argmax().item())
                    entry["top_next_k"] = f"h{top_k // next_dh}:c{top_k % next_dh}"
                    entry["top_next_k_val"] = round(k_proj[top_k].item(), 2)
                else:
                    logit_vec = w_un @ wmd[:, u]
                    eff = (
                        ro_std * logit_vec.std().item()
                        if cfg.output_size > 1
                        else ro_std * logit_vec.abs().item()
                    )
                    entry["logit_eff"] = round(eff, 2)
                mlp_list.append(entry)

        # Readout attention routing summary (for rank tasks)
        ro_routing = []
        if has_ranks and order is not None and b_idx is not None:
            probs = out_cpu.softmax(dim=-1) if cfg.task_type == "dist" else None
            for hi in range(n_heads):
                w_ro = attn_w[:, hi, -1, :seq_len]
                by_rank = [
                    round(w_ro[b_idx, order[:, r]].mean().item(), 3) for r in ranks_show
                ]
                item: dict = {"head": hi, "mass_by_rank": by_rank}
                if tgt_rank is not None:
                    item["top1_hit_target"] = round(
                        (w_ro.argmax(dim=-1) == order[:, tgt_rank]).float().mean().item(),
                        4,
                    )
                if probs is not None and li == cfg.n_layers - 1:
                    wc = w_ro - w_ro.mean()
                    pc = probs - probs.mean()
                    denom = wc.std() * pc.std() * w_ro.numel()
                    corr = (wc * pc).sum().item() / max(denom.item(), 1e-8)
                    item["prob_pearson_r"] = round(corr, 4)
                ro_routing.append(item)

        layers_out.append(
            {
                "layer": li,
                "qk_neurons": qk_list,
                "ov_neurons": ov_list,
                "mlp_neurons": mlp_list,
                "readout_routing": ro_routing,
            }
        )

    return {
        "model_config": cfg.to_dict(),
        "n_params": count_parameters(model),
        "n_samples": n_samples,
        "eval": eval_metric,
        "target_rank": tgt_rank,
        "ranks_shown": ranks_show,
        "subspace_split": measure_subspace_split(model),
        "layers": layers_out,
    }


def format_trace(report: dict) -> str:
    cfg = report["model_config"]
    ev_str = ", ".join(f"{k}={v:.4f}" for k, v in report["eval"].items())
    ranks = report["ranks_shown"]
    lines = [
        f"Circuit trace: tga (d={cfg['d_model']}, L={cfg['n_layers']}, H={cfg['n_heads']}, "
        f"mlp={cfg['mlp_dim']}, eot={cfg['eot_token']}) | params={report['n_params']}",
        f"Task: {cfg['task']} (seq={cfg['seq_len']}, target_rank={report['target_rank']}) | {ev_str}",
    ]

    sub = report["subspace_split"]
    if sub.get("available"):
        lines.append("")
        lines.append(
            f"Subspace split: ||val||={sub['val_norm']} | pos norms={sub['pos_norm_min']}..{sub['pos_norm_max']} "
            f"(cos_val={sub['cos_pos_val_mean']}±{sub['cos_pos_val_std']}) | dP rank={sub['dp_rank']}/{cfg['d_model']}"
        )
        leak_str = ", ".join(f"{k}={v}" for k, v in sub["dp_leak_ratio"].items())
        lines.append(f"  dP leak std_i(W dP_i)/||W v||: {leak_str}")

    for ly in report["layers"]:
        li = ly["layer"]
        lines.append("")
        lines.append(f"=== Layer {li} ===")
        if ly["readout_routing"]:
            for rr in ly["readout_routing"]:
                extra = f" | top1==target: {rr['top1_hit_target']:.4f}" if "top1_hit_target" in rr else ""
                if "prob_pearson_r" in rr:
                    extra += f" | prob_r={rr['prob_pearson_r']:.4f}"
                lines.append(
                    f"  H{rr['head']} readout attn at ranks {ranks}: {rr['mass_by_rank']}{extra}"
                )

        lines.append("  QK neurons:")
        for u in ly["qk_neurons"]:
            extra = f" | ro_score={u['ro_score_by_rank']}" if "ro_score_by_rank" in u else ""
            if "k_by_rank" in u:
                extra = f" | k={u['k_by_rank']}" + extra
            lines.append(
                f"    {u['unit']} (q_norm={u['q_norm']:+5.2f}, cos_v: q={u['cos_v_q']} k={u['cos_v_k']}, ro={u['q_ro']:+.2f}){extra}"
            )

        lines.append("  OV neurons:")
        for u in ly["ov_neurons"]:
            extra = f" | logit_eff={u['logit_eff']}" if "logit_eff" in u else f" | in_std={u['in_std']}"
            if "act_by_rank" in u:
                extra = f" | act={u['act_by_rank']}" + extra
            lines.append(
                f"    {u['unit']} (||wO||={u['w_o_norm']}, cos_v: V={u['cos_v_v']} G={u['cos_v_g']} O={u['cos_v_o']}, "
                f"gate in/ro={u['gate_in']:.2f}/{u['gate_ro']:.2f}){extra}"
            )

        if ly["mlp_neurons"]:
            lines.append("  MLP neurons:")
            for u in ly["mlp_neurons"]:
                if u["dead"]:
                    lines.append(f"    u{u['unit']}: DEAD (in_std={u['in_std']}, gate>0={u['gate_pos_pct']}%)")
                else:
                    dest = (
                        f" -> L{li+1}_K {u['top_next_k']} ({u['top_next_k_val']:+.2f})"
                        if "top_next_k" in u
                        else f" | logit_eff={u['logit_eff']}"
                    )
                    rk = f" | act={u['act_by_rank']}" if "act_by_rank" in u else ""
                    lines.append(
                        f"    u{u['unit']} (||wD||={u['w_d_norm']}, gate>0={u['gate_pos_pct']}%, "
                        f"cos_v: G={u['cos_v_g']} U={u['cos_v_u']} D={u['cos_v_d']}){rk}{dest}"
                    )

    return "\n".join(lines)


def _matmul_flops(fn) -> int:
    with FlopCounterMode(display=False) as counter:
        fn()
    return counter.get_total_flops()


@torch.no_grad()
def estimator_cost(
    model: nn.Module,
    cfg: ModelConfig,
    *,
    n_mid: int = 3,
    n_hi: int = 5,
    n_lo: int = 5,
    use_pairs: bool = True,
) -> dict:
    """Matmul FLOPs of `mechanistic_estimate` in single-sample forward-pass equivalents.

    The count covers everything the estimator runs: the Q quadrature passes, the L
    position probes, and the Q x S last-layer readout evaluations over S position
    permutations (S = L(L-1) with pairs), which dominate for long sequences. It is
    taken on a CPU copy, where every attention matmul reaches FlopCounterMode, and
    depends only on shapes, not on weight values.
    """
    cpu_model = copy.deepcopy(model).to("cpu")
    x_one = torch.zeros((1, cfg.seq_len))
    forward_flops = _matmul_flops(lambda: cpu_model(x_one))
    est_flops = _matmul_flops(
        lambda: _estimate(cpu_model, cfg, n_mid=n_mid, n_hi=n_hi, n_lo=n_lo, use_pairs=use_pairs)
    )
    return {
        "flops": est_flops,
        "forward_flops": forward_flops,
        "forward_equiv": est_flops / forward_flops,
    }


@torch.no_grad()
def mechanistic_estimate(
    model: nn.Module,
    cfg: ModelConfig,
    *,
    n_mid: int = 3,
    n_hi: int = 5,
    n_lo: int = 5,
    use_pairs: bool = True,
) -> dict:
    """Deductive mechanistic accuracy/RMSE & loss estimator (zero random input sampling).

    Supports continuous permutation-symmetric rank tasks (`argmax`, `2nd_argmax`,
    `argmedian`, `median`) on `TGATransformer` models with arbitrary depth/width.
    `forward_equiv` is the compute budget (see `estimator_cost`): the Monte Carlo
    sample count with the same matmul FLOPs.
    """
    est = _estimate(model, cfg, n_mid=n_mid, n_hi=n_hi, n_lo=n_lo, use_pairs=use_pairs)
    est.update(estimator_cost(model, cfg, n_mid=n_mid, n_hi=n_hi, n_lo=n_lo, use_pairs=use_pairs))
    return est


@torch.no_grad()
def _estimate(
    model: nn.Module,
    cfg: ModelConfig,
    *,
    n_mid: int,
    n_hi: int,
    n_lo: int,
    use_pairs: bool,
) -> dict:
    """Estimator core; returns the estimate without its compute budget."""
    if not isinstance(model, TGATransformer):
        raise ValueError("mechanistic_estimate requires a TGATransformer model")
    if cfg.task not in RANK_TASKS:
        raise ValueError(
            f"mechanistic_estimate supports continuous rank tasks {sorted(RANK_TASKS)}, got {cfg.task!r}"
        )
    if cfg.task == "median" and cfg.seq_len % 2 == 0:
        raise ValueError("mechanistic_estimate currently supports odd seq_len for scalar median")
    if model.val_embed is None:
        raise ValueError("mechanistic_estimate requires continuous val_embed")

    model.eval()
    dev = next(model.parameters()).device
    seq_len = cfg.seq_len
    tgt_rank = target_rank_for_task(cfg.task, seq_len)
    assert tgt_rank is not None

    x_q, w_q = build_rank_quadrature(
        seq_len, tgt_rank, n_mid=n_mid, n_hi=n_hi, n_lo=n_lo
    )
    x_q = x_q.to(dev)
    w_q = w_q.to(dev)
    q_count = x_q.shape[0]

    if model.pos_embed is not None:
        p_orig = model.pos_embed.weight.detach()
        p_mean = p_orig[:seq_len].mean(dim=0)
        dp = p_orig[:seq_len] - p_mean[None, :]
        dp_ms = (dp.pow(2).sum(dim=-1).mean() / cfg.d_model).item()
    else:
        p_orig = None
        p_mean = torch.zeros(cfg.d_model, device=dev)
        dp = torch.zeros((seq_len, cfg.d_model), device=dev)
        dp_ms = 0.0

    # 1. Symmetric value-rank forward pass on deterministic quadrature grid X_q (Q passes)
    h = model.val_embed(x_q[..., None]) + p_mean[None, None, :]
    extra = torch.full((1, seq_len, 1), dp_ms, device=dev, dtype=h.dtype)
    if model.eot_embed is not None:
        eot_base = model.eot_embed
        if p_orig is not None:
            eot_base = eot_base + p_orig[seq_len : seq_len + 1].unsqueeze(0)
        h = torch.cat([h, eot_base.expand(q_count, 1, -1)], dim=1)
        extra = torch.cat([extra, torch.zeros((1, 1, 1), device=dev, dtype=h.dtype)], dim=1)

    for blk in model.blocks[:-1]:
        h_n = _rms_norm_with_extra(h, blk.pre_attn_norm, extra)
        h = h + blk.attn(h_n)
        if blk.mlp is not None:
            h = h + blk.mlp(_rms_norm_with_extra(h, blk.pre_mlp_norm, extra))

    b_last = model.blocks[-1]
    h_last_n = _rms_norm_with_extra(h, b_last.pre_attn_norm, extra)
    attn_last_out, ac_last = b_last.attn(h_last_n, return_cache=True)

    # Scalar task (e.g., median): permutation-invariant readout directly from symmetric pass!
    if cfg.task_type == "scalar":
        if cfg.eot_token:
            out_mid = h[:, -1] + attn_last_out[:, -1]
            out_fin = (
                out_mid + b_last.mlp(b_last.pre_mlp_norm(out_mid))
                if b_last.mlp is not None
                else out_mid
            )
            preds = model.unembed(model.final_norm(out_fin)).squeeze(-1)
        else:
            # Readout sits at position seq_len - 1, which holds a uniformly random rank r_ro in 0..L-1
            # and carries the exact known position offset dp[seq_len - 1].
            dp_ro = dp[seq_len - 1]
            h_ro_all = h[:, :seq_len, :] + dp_ro[None, None, :]  # [Q, L, d]
            h_ro_n = b_last.pre_attn_norm(h_ro_all)
            # Recompute readout queries & gates with exact pos_embed[L-1]
            n_heads, dh = b_last.attn.n_heads, b_last.attn.head_dim
            q_pre = b_last.attn.q_proj(h_ro_n).view(q_count, seq_len, n_heads, dh)
            q_act = torch.nn.functional.silu(q_pre.float())
            q_ro = (
                torch.nn.functional.rms_norm(q_act, (dh,), None, b_last.attn.eps)
                * b_last.attn.q_norm.float()
            ).to(h.dtype)
            k_sym = ac_last["k"][:, :seq_len, :, :]
            v_sym = ac_last["v"][:, :seq_len, :, :]
            if b_last.attn.kv_repeat > 1:
                k_sym = k_sym.repeat_interleave(b_last.attn.kv_repeat, dim=2)
                v_sym = v_sym.repeat_interleave(b_last.attn.kv_repeat, dim=2)
            scores = torch.einsum("qshd,qrhd->qshr", q_ro.float(), k_sym.float()) / math.sqrt(dh)
            w_attn = scores.softmax(dim=-1)
            attn_v = torch.einsum("qshr,qrhd->qshd", w_attn, v_sym.float()).to(h.dtype)
            ro_gate = torch.sigmoid(b_last.attn.gate_proj(h_ro_n).float()).to(h.dtype)
            ov = ro_gate * attn_v.reshape(q_count, seq_len, cfg.d_model)
            out_mid = h_ro_all + b_last.attn.o_proj(ov)
            out_fin = (
                out_mid + b_last.mlp(b_last.pre_mlp_norm(out_mid))
                if b_last.mlp is not None
                else out_mid
            )
            preds_all = model.unembed(model.final_norm(out_fin)).squeeze(-1)  # [Q, L]
            y_q = x_q[:, tgt_rank][:, None]
            mse = (w_q[:, None] * (preds_all - y_q).pow(2)).sum().item() / seq_len
            return {
                "task": cfg.task,
                "seq_len": seq_len,
                "target_rank": tgt_rank,
                "rmse": math.sqrt(max(mse, 0.0)),
                "loss": mse,
                "q_points": q_count,
                "shift_passes": 0,
            }

        y_q = x_q[:, tgt_rank]
        mse = (w_q * (preds - y_q).pow(2)).sum().item()
        return {
            "task": cfg.task,
            "seq_len": seq_len,
            "target_rank": tgt_rank,
            "rmse": math.sqrt(max(mse, 0.0)),
            "loss": mse,
            "q_points": q_count,
            "shift_passes": 0,
        }

    # 2. Distribution task: L deterministic cyclic shifts of single expected order-stat vector x_med
    x_med = (w_q[:, None] * x_q).sum(dim=0)
    shifts = torch.stack([torch.roll(x_med, shifts=p) for p in range(seq_len)], dim=0)
    _, cache_sh = model.forward_with_cache(shifts)
    lc_sh = cache_sh.layers[-1]
    q_sh = lc_sh.q[:, -1, :, :]
    k_sh = lc_sh.k[:, :seq_len, :, :]
    if b_last.attn.kv_repeat > 1:
        k_sh = k_sh.repeat_interleave(b_last.attn.kv_repeat, dim=2)
    sc_sh = (q_sh.unsqueeze(1) * k_sh).sum(dim=-1).transpose(1, 2) / math.sqrt(cfg.head_dim)

    # Per-position key-score bias beta[r, h, p] for all ranks r = 0..L-1
    beta = torch.zeros((seq_len, cfg.n_heads, seq_len), device=dev, dtype=sc_sh.dtype)
    for r in range(seq_len):
        for s in range(seq_len):
            beta[r, :, (r + s) % seq_len] = sc_sh[s, :, (r + s) % seq_len]
        beta[r] -= beta[r].mean(dim=-1, keepdim=True)

    # Position-indexed final-layer values v_by_p[p] from the L shifts (at target rank)
    if len(cache_sh.layers) >= 2:
        prev_resid = cache_sh.layers[-2].resid_out
    else:
        prev_resid = model._embed_inputs(shifts)
    h_by_p = torch.empty((seq_len, cfg.d_model), device=dev, dtype=prev_resid.dtype)
    for s in range(seq_len):
        h_by_p[(tgt_rank + s) % seq_len] = prev_resid[s, (tgt_rank + s) % seq_len]
    v_by_p = b_last.attn.v_proj(b_last.pre_attn_norm(h_by_p)).view(
        seq_len, b_last.attn.n_kv_heads, cfg.head_dim
    )
    if b_last.attn.kv_repeat > 1:
        v_by_p = v_by_p.repeat_interleave(b_last.attn.kv_repeat, dim=1)

    # Choose permutation ensemble: all L*(L-1) ordered pairs (when L <= 20 and use_pairs) else L shifts
    if use_pairs and seq_len <= 20:
        perms = _build_pair_permutations(seq_len, tgt_rank).to(dev)
    else:
        perms = torch.tensor(
            [[(r + s) % seq_len for r in range(seq_len)] for s in range(seq_len)],
            dtype=torch.long,
            device=dev,
        )
    n_perm = perms.shape[0]
    r_idx = torch.arange(seq_len, device=dev)[None, :].expand(n_perm, seq_len)
    beta_perm = beta[r_idx, :, perms].permute(0, 2, 1)  # [S, H, L]
    v_perm = v_by_p[perms]  # [S, L, H, dh]
    targets_s = perms[:, tgt_rank]  # [S]

    k_sym = ac_last["k"][:, :seq_len, :, :]
    if b_last.attn.kv_repeat > 1:
        k_sym = k_sym.repeat_interleave(b_last.attn.kv_repeat, dim=2)

    if cfg.eot_token:
        q_ro = ac_last["q"][:, -1, :, :]
        scores_sym = (q_ro.unsqueeze(1) * k_sym).sum(dim=-1).transpose(1, 2) / math.sqrt(
            cfg.head_dim
        )
        scores_qs = scores_sym[:, None, :, :] + beta_perm[None, :, :, :]
        w_qs = scores_qs.softmax(dim=-1)
        attn_out_qs = torch.einsum("qshr,srhd->qshd", w_qs, v_perm)
        ro_gate = ac_last["attn_gate"][:, -1, :].view(q_count, 1, cfg.n_heads, cfg.head_dim)
        ov_qs = (attn_out_qs * ro_gate).reshape(q_count, n_perm, cfg.d_model)
        resid_mid_qs = h[:, -1:, :] + b_last.attn.o_proj(ov_qs)
    else:
        # In permutation s, find which rank sits at readout position (seq_len - 1)
        r_ro_s = (perms == (seq_len - 1)).long().argmax(dim=-1)  # [S]
        dp_ro = dp[seq_len - 1]
        h_ro_all = h[:, :seq_len, :] + dp_ro[None, None, :]  # [Q, L, d]
        h_ro_n = b_last.pre_attn_norm(h_ro_all)
        n_heads, dh = b_last.attn.n_heads, b_last.attn.head_dim
        q_pre = b_last.attn.q_proj(h_ro_n).view(q_count, seq_len, n_heads, dh)
        q_act = torch.nn.functional.silu(q_pre.float())
        q_ro_all = (
            torch.nn.functional.rms_norm(q_act, (dh,), None, b_last.attn.eps)
            * b_last.attn.q_norm.float()
        ).to(h.dtype)
        gate_ro_all = torch.sigmoid(b_last.attn.gate_proj(h_ro_n).float()).to(h.dtype)

        q_ro_s = q_ro_all[:, r_ro_s, :, :]  # [Q, S, H, dh]
        scores_sym_qs = torch.einsum("qshd,qrhd->qshr", q_ro_s.float(), k_sym.float()) / math.sqrt(dh)
        scores_qs = scores_sym_qs + beta_perm[None, :, :, :]
        w_qs = scores_qs.softmax(dim=-1)
        attn_out_qs = torch.einsum("qshr,srhd->qshd", w_qs, v_perm.float()).to(h.dtype)
        ro_gate_s = gate_ro_all[:, r_ro_s, :].view(q_count, n_perm, n_heads, dh)
        ov_qs = (attn_out_qs * ro_gate_s).reshape(q_count, n_perm, cfg.d_model)
        resid_mid_qs = h_ro_all[:, r_ro_s, :] + b_last.attn.o_proj(ov_qs)

    resid_out_qs = (
        resid_mid_qs + b_last.mlp(b_last.pre_mlp_norm(resid_mid_qs))
        if b_last.mlp is not None
        else resid_mid_qs
    )
    logits_qs = model.unembed(model.final_norm(resid_out_qs))  # [Q, S, L]
    correct_qs = (logits_qs.argmax(dim=-1) == targets_s[None, :]).float()
    est_acc = (w_q[:, None] * correct_qs).sum().item() / n_perm
    logp_qs = logits_qs.log_softmax(dim=-1)
    nll_qs = -logp_qs[:, torch.arange(n_perm, device=dev), targets_s]
    est_loss = (w_q[:, None] * nll_qs).sum().item() / n_perm

    return {
        "task": cfg.task,
        "seq_len": seq_len,
        "target_rank": tgt_rank,
        "accuracy": est_acc,
        "loss": est_loss,
        "q_points": q_count,
        "shift_passes": seq_len,
        "readout_perms": n_perm,
    }


@torch.no_grad()
def benchmark_estimator(
    model: TGATransformer,
    cfg: ModelConfig,
    *,
    noise_stds: list[float],
    n_trials: int = 8,
    n_mid: int = 3,
    n_hi: int = 5,
    n_lo: int = 5,
    use_pairs: bool = True,
    ground_truth_samples: int = 16_384,
    seed: int = 0,
) -> list[dict]:
    """Benchmark mechanistic_estimate on clean and isotropically perturbed checkpoints.

    Each row reports the estimator's RMSE against ground truth beside two baselines:
    a null estimator that predicts the clean checkpoint's metric for every perturbed
    one, and (for accuracy) the standard error of Monte Carlo at the estimator's
    FLOP-matched sample budget `forward_equiv`.
    """
    dev = next(model.parameters()).device
    base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    metric_key = "accuracy" if cfg.task_type == "dist" else "rmse"
    budget = estimator_cost(
        model, cfg, n_mid=n_mid, n_hi=n_hi, n_lo=n_lo, use_pairs=use_pairs
    )["forward_equiv"]
    clean = evaluate(model, cfg, n_samples=ground_truth_samples, device=dev)[metric_key]

    def rms(errors: list[float]) -> float:
        return math.sqrt(sum(e * e for e in errors) / len(errors))

    rows = []
    for idx, std in enumerate(noise_stds):
        trials = 1 if std == 0.0 else n_trials
        gen = step_generator(seed + 17_293, idx)
        trues: list[float] = []
        ests: list[float] = []
        for _ in range(trials):
            if std > 0.0:
                for p in model.parameters():
                    noise = torch.randn(p.shape, dtype=p.dtype, generator=gen).to(dev) * std
                    p.add_(noise)
            gt = evaluate(model, cfg, n_samples=ground_truth_samples, device=dev)
            est = _estimate(model, cfg, n_mid=n_mid, n_hi=n_hi, n_lo=n_lo, use_pairs=use_pairs)
            trues.append(gt[metric_key])
            ests.append(est[metric_key])
            model.load_state_dict(base_state)

        true_t = torch.tensor(trues, dtype=torch.float64)
        mech_rmse = rms([e - t for e, t in zip(ests, trues)])
        row: dict = {
            "noise_std": std,
            "n_trials": trials,
            "forward_equiv": budget,
            f"true_{metric_key}_mean": true_t.mean().item(),
            f"true_{metric_key}_std": true_t.std(unbiased=False).item(),
            f"est_{metric_key}_mean": sum(ests) / len(ests),
            "mech_rmse": mech_rmse,
        }
        if std > 0.0:
            row["null_rmse"] = rms([clean - t for t in trues])
        if cfg.task_type == "dist":
            mc_se = math.sqrt(sum(p * (1.0 - p) for p in trues) / len(trues) / budget)
            row["mc_se_same_budget"] = mc_se
            row["rmse_ratio_mc_over_mech"] = mc_se / max(mech_rmse, 1e-12)
        rows.append(row)
    return rows
