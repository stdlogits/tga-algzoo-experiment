"""Unit cleanliness diagnostics and by-eye inspection for TGA/SwiGLU organisms.

Follows the basis-alignment methodology from pretrain-experiment:
- Per-unit excess kurtosis vs. random orthogonal rotation control (per head/slice)
- Positive-half activation fraction (watching for SiLU linear-regime drift)
- QK dot-product channel concentration vs. orthogonal rotation control
- Output-gate sparsity and dead-unit fraction
- Top-activating input sequences for direct by-eye reading
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .models import (
    AlgZooRNN,
    GDNTransformer,
    HybridTransformer,
    ModelConfig,
    TGATransformer,
    count_parameters,
)
from .tasks import can_enumerate_discrete, enumerate_discrete, sample_batch, step_generator


def random_orthogonal(dim: int, generator: torch.Generator) -> torch.Tensor:
    """Sample a Haar-distributed orthogonal matrix in FP64 on CPU."""
    a = torch.randn((dim, dim), dtype=torch.float64, generator=generator)
    q, r = torch.linalg.qr(a)
    signs = torch.sign(torch.diag(r))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return q * signs.unsqueeze(0)


def excess_kurtosis(x: torch.Tensor, *, dead_tol: float = 1e-6) -> torch.Tensor:
    """Per-channel excess kurtosis along axis 0 in FP64; dead channels return NaN."""
    xf = x.detach().cpu().double()
    mean = xf.mean(dim=0, keepdim=True)
    centered = xf - mean
    var = centered.pow(2).mean(dim=0)
    m4 = centered.pow(4).mean(dim=0)
    dead = var <= (dead_tol**2)
    kurt = torch.where(dead, torch.full_like(var, float("nan")), m4 / var.pow(2) - 3.0)
    return kurt


def _quantiles_from_valid(values: torch.Tensor) -> tuple[float, float, float, float]:
    valid = values[~torch.isnan(values)]
    dead_frac = 1.0 - (valid.numel() / max(1, values.numel()))
    if valid.numel() == 0:
        return float("nan"), float("nan"), float("nan"), dead_frac
    med = torch.quantile(valid, 0.5).item()
    p90 = torch.quantile(valid, 0.9).item()
    mx = valid.max().item()
    return med, p90, mx, dead_frac


def unit_cleanliness(
    acts: torch.Tensor,
    *,
    generator: torch.Generator,
    per_head: bool = False,
    dead_tol: float = 1e-6,
) -> dict:
    """Measure per-unit excess kurtosis and compare against a random orthogonal rotation.

    acts shape:
    - [N, C] when per_head=False
    - [N, H, D_h] when per_head=True (rotates independently within each head)
    """
    xf = acts.detach().cpu().double()
    if per_head:
        n, h, d_h = xf.shape
        raw_kurt = excess_kurtosis(xf.reshape(n, h * d_h), dead_tol=dead_tol)
        rot_chunks = []
        for hi in range(h):
            r = random_orthogonal(d_h, generator)
            rot_chunks.append(xf[:, hi, :] @ r)
        rot_flat = torch.cat(rot_chunks, dim=-1)
        rot_kurt = excess_kurtosis(rot_flat, dead_tol=dead_tol)
    else:
        raw_kurt = excess_kurtosis(xf, dead_tol=dead_tol)
        r = random_orthogonal(xf.shape[-1], generator)
        rot_kurt = excess_kurtosis(xf @ r, dead_tol=dead_tol)

    k_med, k_p90, k_max, dead_frac = _quantiles_from_valid(raw_kurt)
    r_med, r_p90, _, _ = _quantiles_from_valid(rot_kurt)
    return {
        "kurt_med": k_med,
        "kurt_p90": k_p90,
        "kurt_max": k_max,
        "rot_kurt_med": r_med,
        "rot_kurt_p90": r_p90,
        "dead_frac": dead_frac,
        "per_unit_kurt": raw_kurt.tolist(),
    }


def qk_dot_concentration(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    generator: torch.Generator,
    max_pairs: int = 1024,
) -> dict:
    """Fraction of sum_c |q_c * k_c| carried by top-1 and top-k channels, vs. rotated control.

    q: [B, T, H, D_h], k: [B, T, H_kv, D_h]
    """
    qf = q.detach().cpu().double()
    kf = k.detach().cpu().double()
    b, t, h, d_h = qf.shape
    h_kv = kf.shape[2]
    if h_kv != h:
        kf = kf.repeat_interleave(h // h_kv, dim=2)

    if b > max_pairs:
        qf = qf[:max_pairs]
        kf = kf[:max_pairs]

    # Compare query at last position (or all positions) against all keys in the same sequence.
    # Product shape: [B, H, T_q, T_k, D_h] -> flatten to [M, H, D_h]
    prod = (qf.permute(0, 2, 1, 3).unsqueeze(3) * kf.permute(0, 2, 1, 3).unsqueeze(2)).abs()
    denom = prod.sum(dim=-1).clamp_min(1e-12)
    top_k = min(3, d_h)
    top1 = (prod.max(dim=-1).values / denom).mean().item()
    topk = (prod.topk(top_k, dim=-1).values.sum(dim=-1) / denom).mean().item()

    # Rotated control: apply the same per-head orthogonal matrix R to both Q and K
    # (exact inner product q·k is preserved, while coordinate sparsity is destroyed).
    rot_top1_list = []
    rot_topk_list = []
    for hi in range(h):
        r = random_orthogonal(d_h, generator)
        qr = qf[:, :, hi, :] @ r
        kr = kf[:, :, hi, :] @ r
        pr = (qr.unsqueeze(2) * kr.unsqueeze(1)).abs()
        dr = pr.sum(dim=-1).clamp_min(1e-12)
        rot_top1_list.append((pr.max(dim=-1).values / dr).mean().item())
        rot_topk_list.append((pr.topk(top_k, dim=-1).values.sum(dim=-1) / dr).mean().item())

    return {
        "top_k": top_k,
        "top1_dot": top1,
        "topk_dot": topk,
        "rot_top1_dot": sum(rot_top1_list) / h,
        "rot_topk_dot": sum(rot_topk_list) / h,
    }


def _format_input_example(
    x_row: torch.Tensor,
    target: torch.Tensor,
    pos: int,
    input_type: str,
    seq_len: int,
) -> str:
    if input_type == "discrete":
        vals = x_row.tolist()
        parts = [f"«{v}»" if i == pos else str(v) for i, v in enumerate(vals)]
        if pos >= seq_len:
            parts.append("«EOT»")
        return f"[{', '.join(parts)}] -> y={int(target.item())}"
    vals = [f"{v:+.2f}" for v in x_row.tolist()]
    parts = [f"«{v}»" if i == pos else v for i, v in enumerate(vals)]
    if pos >= seq_len:
        parts.append("«EOT»")
    t_str = f"{int(target.item())}" if target.dtype == torch.long else f"{target.item():+.2f}"
    return f"[{', '.join(parts)}] -> y={t_str}"


def _top_examples_for_unit(
    acts_bt: torch.Tensor,
    x: torch.Tensor,
    targets: torch.Tensor,
    input_type: str,
    seq_len: int,
    k: int,
) -> list[dict]:
    """Find top-k (sequence, position) activations for a single unit ([B, T])."""
    flat = acts_bt.reshape(-1)
    top_vals, top_idx = torch.topk(flat, min(k, flat.numel()))
    t_len = acts_bt.shape[1]
    out = []
    for val, idx in zip(top_vals.tolist(), top_idx.tolist()):
        b_i = idx // t_len
        t_i = idx % t_len
        out.append(
            {
                "act": round(val, 4),
                "pos": t_i,
                "example": _format_input_example(x[b_i], targets[b_i], t_i, input_type, seq_len),
            }
        )
    return out


@torch.no_grad()
def inspect_model(
    model: nn.Module,
    cfg: ModelConfig,
    *,
    n_samples: int = 4096,
    top_examples: int = 3,
    top_units: int = 3,
    seed: int = 0,
    exact_max: int = 20_000,
) -> dict:
    """Run unit cleanliness diagnostics and extract top-activating examples."""
    model.eval()
    dev = next(model.parameters()).device

    if can_enumerate_discrete(
        cfg.task, cfg.seq_len, input_range=cfg.input_range, max_total=exact_max
    ):
        x, targets = enumerate_discrete(
            cfg.task, cfg.seq_len, input_range=cfg.input_range, max_total=exact_max, device=dev
        )
        source = f"exact ({x.shape[0]} seqs)"
    else:
        gen = step_generator(seed + 424_242, 0)
        x, targets = sample_batch(
            cfg.task,
            cfg.seq_len,
            n_samples,
            generator=gen,
            device=dev,
            input_range=cfg.input_range,
        )
        source = f"sample ({x.shape[0]} seqs)"

    out, cache = model.forward_with_cache(x)
    x_cpu = x.detach().cpu()
    y_cpu = targets.detach().cpu()

    if cfg.task_type == "dist":
        eval_metric = {"accuracy": (out.argmax(dim=-1) == targets).float().mean().item()}
    else:
        mse = ((out.squeeze(-1) - targets.float()) ** 2).mean().item()
        eval_metric = {"rmse": math.sqrt(max(mse, 0.0))}

    rot_gen = torch.Generator(device="cpu")
    rot_gen.manual_seed(seed + 777)

    report: dict = {
        "model_config": cfg.to_dict(),
        "n_params": count_parameters(model),
        "data_source": source,
        "eval": eval_metric,
        "layers": [],
    }

    if isinstance(model, AlgZooRNN):
        assert cache.rnn_states is not None
        b, t, d = cache.rnn_states.shape
        stats = unit_cleanliness(cache.rnn_states.reshape(b * t, d), generator=rot_gen)
        pos_frac = (cache.rnn_states > 0).float().mean().item()
        report["rnn"] = {
            **stats,
            "active_frac": pos_frac,
        }
        return report

    assert isinstance(model, (TGATransformer, HybridTransformer, GDNTransformer))
    for layer_idx, lc in enumerate(cache.layers):
        b, t, h, d_h = lc.q.shape
        h_kv = lc.k.shape[2]

        q_stats = unit_cleanliness(
            lc.q.reshape(b * t, h, d_h), generator=rot_gen, per_head=True
        )
        k_stats = unit_cleanliness(
            lc.k.reshape(b * t, h_kv, d_h), generator=rot_gen, per_head=True
        )
        ov_stats = unit_cleanliness(
            lc.ov_units.reshape(b * t, h, d_h), generator=rot_gen, per_head=True
        )
        dot_stats = qk_dot_concentration(lc.q, lc.k, generator=rot_gen)

        q_pos_frac = (lc.q_pre > 0).float().mean().item()
        k_pos_frac = (lc.k_pre > 0).float().mean().item()

        layer_entry: dict = {
            "layer": layer_idx,
            "mixer": lc.mixer,
            "q": {k: v for k, v in q_stats.items() if k != "per_unit_kurt"},
            "k": {k: v for k, v in k_stats.items() if k != "per_unit_kurt"},
            "ov": {k: v for k, v in ov_stats.items() if k != "per_unit_kurt"},
            "q_pos_frac": q_pos_frac,
            "k_pos_frac": k_pos_frac,
            "qk_dot": dot_stats,
            "attn_gate": {
                "mean": lc.attn_gate.float().mean().item(),
                "gt_half": (lc.attn_gate > 0.5).float().mean().item(),
            },
        }
        if lc.gdn_alpha is not None and lc.gdn_beta is not None:
            layer_entry["gdn"] = {
                "alpha_mean": lc.gdn_alpha.float().mean().item(),
                "beta_mean": lc.gdn_beta.float().mean().item(),
                "neg_eig_frac": (lc.gdn_beta > 1.0).float().mean().item(),
            }

        if lc.mlp_units is not None:
            mlp_stats = unit_cleanliness(
                lc.mlp_units.reshape(b * t, -1), generator=rot_gen, per_head=False
            )
            layer_entry["mlp"] = {
                k: v for k, v in mlp_stats.items() if k != "per_unit_kurt"
            }
            if lc.mlp_gate is not None:
                layer_entry["mlp"]["gate_pos_frac"] = (lc.mlp_gate > 0).float().mean().item()
        else:
            mlp_stats = None

        if top_examples > 0 and top_units > 0:
            q_flat = lc.q.detach().cpu().reshape(b, t, h * d_h)
            k_flat = lc.k.detach().cpu().reshape(b, t, h_kv * d_h)
            q_kurts = torch.tensor(q_stats["per_unit_kurt"])
            valid_q = torch.where(torch.isnan(q_kurts), torch.full_like(q_kurts, -1e9), q_kurts)
            top_q_idx = torch.topk(valid_q, min(top_units, valid_q.numel())).indices.tolist()

            qk_pairs = []
            for ch in top_q_idx:
                head_i = ch // d_h
                dim_i = ch % d_h
                kv_head_i = head_i // (h // h_kv)
                k_ch = kv_head_i * d_h + dim_i
                qk_pairs.append(
                    {
                        "channel": f"h{head_i}:d{dim_i}",
                        "q_kurt": round(q_kurts[ch].item(), 2),
                        "k_kurt": round(k_stats["per_unit_kurt"][k_ch], 2),
                        "q_top": _top_examples_for_unit(
                            q_flat[:, :, ch], x_cpu, y_cpu, cfg.input_type, cfg.seq_len, top_examples
                        ),
                        "k_top": _top_examples_for_unit(
                            k_flat[:, :, k_ch],
                            x_cpu,
                            y_cpu,
                            cfg.input_type,
                            cfg.seq_len,
                            top_examples,
                        ),
                    }
                )
            layer_entry["top_qk_pairs"] = qk_pairs

            if mlp_stats is not None and lc.mlp_units is not None:
                m_kurts = torch.tensor(mlp_stats["per_unit_kurt"])
                valid_m = torch.where(
                    torch.isnan(m_kurts), torch.full_like(m_kurts, -1e9), m_kurts
                )
                top_m_idx = torch.topk(valid_m, min(top_units, valid_m.numel())).indices.tolist()
                m_cpu = lc.mlp_units.detach().cpu()
                layer_entry["top_mlp_units"] = [
                    {
                        "unit": u,
                        "kurt": round(m_kurts[u].item(), 2),
                        "top": _top_examples_for_unit(
                            m_cpu[:, :, u], x_cpu, y_cpu, cfg.input_type, cfg.seq_len, top_examples
                        ),
                    }
                    for u in top_m_idx
                ]

        report["layers"].append(layer_entry)

    return report


def format_report(report: dict) -> str:
    cfg = report["model_config"]
    ev = report["eval"]
    ev_str = ", ".join(f"{k}={v:.4f}" for k, v in ev.items())
    if cfg["arch"] == "tga":
        arch_desc = f"tga (d={cfg['d_model']}, L={cfg['n_layers']}, H={cfg['n_heads']}, mlp={cfg['mlp_dim']})"
    elif cfg["arch"] == "hybrid":
        arch_desc = (
            f"hybrid (d={cfg['d_model']}, L={cfg['n_layers']} [{cfg['n_layers'] - 1} GDN + 1 TGA NoPE], "
            f"H={cfg['n_heads']}, mlp={cfg['mlp_dim']}, conv={cfg.get('gdn_conv_size', 4)})"
        )
    elif cfg["arch"] == "gdn":
        arch_desc = (
            f"gdn (d={cfg['d_model']}, L={cfg['n_layers']}, "
            f"H={cfg['n_heads']}, mlp={cfg['mlp_dim']}, conv={cfg.get('gdn_conv_size', 4)})"
        )
    else:
        arch_desc = f"rnn (h={cfg['d_model']})"
    lines = [
        f"Model: {arch_desc} | params={report['n_params']} | "
        f"task={cfg['task']} (seq={cfg['seq_len']})",
        f"Data: {report['data_source']} | {ev_str}",
        "",
    ]

    if "rnn" in report:
        r = report["rnn"]
        lines.append(
            f"RNN hidden: kurt_med={r['kurt_med']:.2f} (p90={r['kurt_p90']:.2f}) "
            f"vs rot={r['rot_kurt_med']:.2f} | active={100*r['active_frac']:.1f}% | "
            f"dead={100*r['dead_frac']:.1f}%"
        )
        return "\n".join(lines)

    header = (
        "| Layer | Q kurt (rot) | K kurt (rot) | Q/K pos% | "
        "top1/topK dot (rot) | OV kurt (rot) | gate mean | MLP kurt (rot) |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|"
    lines.extend([header, sep])
    for ly in report["layers"]:
        q, k, ov, dot = ly["q"], ly["k"], ly["ov"], ly["qk_dot"]
        gate_str = f"{ly['attn_gate']['mean']:.2f}" if "attn_gate" in ly else "-"
        mlp_str = (
            f"{ly['mlp']['kurt_med']:.2f} ({ly['mlp']['rot_kurt_med']:.2f})"
            if "mlp" in ly
            else "-"
        )
        layer_lbl = f"L{ly['layer']}({ly['mixer']})" if cfg["arch"] == "hybrid" else f"L{ly['layer']}"
        lines.append(
            f"| {layer_lbl} "
            f"| {q['kurt_med']:.2f} ({q['rot_kurt_med']:.2f}) "
            f"| {k['kurt_med']:.2f} ({k['rot_kurt_med']:.2f}) "
            f"| {100*ly['q_pos_frac']:.0f}%/{100*ly['k_pos_frac']:.0f}% "
            f"| {100*dot['top1_dot']:.1f}%/{100*dot['topk_dot']:.1f}% "
            f"({100*dot['rot_top1_dot']:.1f}%/{100*dot['rot_topk_dot']:.1f}%) "
            f"| {ov['kurt_med']:.2f} ({ov['rot_kurt_med']:.2f}) "
            f"| {gate_str} "
            f"| {mlp_str} |"
        )

    for ly in report["layers"]:
        if "gdn" in ly:
            g = ly["gdn"]
            lines.append(
                f"L{ly['layer']} GDN: alpha_mean={g['alpha_mean']:.3f}, "
                f"beta_mean={g['beta_mean']:.3f}, neg_eig(beta>1)={100*g['neg_eig_frac']:.1f}%"
            )

    for ly in report["layers"]:
        if "top_qk_pairs" in ly:
            lines.append("")
            lines.append(f"L{ly['layer']} top Q↔K channels:")
            for pair in ly["top_qk_pairs"]:
                q_ex = "; ".join(f"{e['example']} ({e['act']:+.2f})" for e in pair["q_top"])
                k_ex = "; ".join(f"{e['example']} ({e['act']:+.2f})" for e in pair["k_top"])
                lines.append(
                    f"  {pair['channel']} (Q kurt={pair['q_kurt']}, K kurt={pair['k_kurt']})"
                )
                lines.append(f"    Q: {q_ex}")
                lines.append(f"    K: {k_ex}")
        if "top_mlp_units" in ly:
            lines.append(f"L{ly['layer']} top MLP units:")
            for u in ly["top_mlp_units"]:
                ex = "; ".join(f"{e['example']} ({e['act']:+.2f})" for e in u["top"])
                lines.append(f"  u{u['unit']} (kurt={u['kurt']}): {ex}")

    return "\n".join(lines)
