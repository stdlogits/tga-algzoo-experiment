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
from sprout.diagnostics import (
    bilinear_matrix_stats,
    qk_dot_concentration,
    unit_cleanliness,
)
from torch import nn

from tga_algzoo.models.arch import (
    AlgZooRNN,
    BGDNTransformer,
    BKDATransformer,
    BTGATransformer,
    HybridTransformer,
    ModelConfig,
    count_parameters,
)
from tga_algzoo.models.tasks import (
    can_enumerate_discrete,
    enumerate_discrete,
    sample_batch,
    step_generator,
)


def _format_input_example(
    x_row: torch.Tensor,
    target: torch.Tensor,
    pos: int,
    input_type: str,
    seq_len: int,
) -> str:
    t_val = target[pos] if target.ndim > 0 else target
    if input_type == "discrete":
        vals = x_row.tolist()
        parts = [f"«{v}»" if i == pos else str(v) for i, v in enumerate(vals)]
        return f"[{', '.join(parts)}] -> y={int(t_val.item())}"
    vals = [f"{v:+.2f}" for v in x_row.tolist()]
    parts = [f"«{v}»" if i == pos else v for i, v in enumerate(vals)]
    t_str = f"{int(t_val.item())}" if t_val.dtype == torch.long else f"{t_val.item():+.2f}"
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

    assert isinstance(model, (BTGATransformer, HybridTransformer, BGDNTransformer, BKDATransformer))
    for layer_idx, lc in enumerate(cache.layers):
        b, t, h, d_h = lc.q.shape
        h_kv = lc.k.shape[2]
        attn_mod = model.blocks[layer_idx].attn
        h_v = int(getattr(attn_mod, "n_v_heads", h))
        d_v = int(getattr(attn_mod, "v_head_dim", d_h))
        raw_b = getattr(attn_mod, "qk_bilinear", None)
        b_mat = (
            raw_b
            if isinstance(raw_b, torch.Tensor)
            else (torch.stack(tuple(raw_b), dim=0) if raw_b is not None else None)
        )

        q_stats = unit_cleanliness(
            lc.q.reshape(b * t, h, d_h), generator=rot_gen, per_head=True
        )
        k_stats = unit_cleanliness(
            lc.k.reshape(b * t, h_kv, d_h), generator=rot_gen, per_head=True
        )
        ov_stats = unit_cleanliness(
            lc.ov_units.reshape(b * t, h_v, d_v), generator=rot_gen, per_head=True
        )
        dot_stats = qk_dot_concentration(
            lc.q, lc.k, generator=rot_gen, qk_bilinear=b_mat
        )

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
        if b_mat is not None:
            b_info = bilinear_matrix_stats(b_mat)
            if lc.q_routed is not None:
                qr_stats = unit_cleanliness(
                    lc.q_routed.reshape(b * t, h, d_h), generator=rot_gen, per_head=True
                )
                b_info["q_routed_kurt_med"] = qr_stats["kurt_med"]
                b_info["q_routed_rot_kurt_med"] = qr_stats["rot_kurt_med"]
            layer_entry["qk_bilinear"] = b_info
        if lc.gdn_alpha is not None and lc.gdn_beta is not None:
            layer_entry["gdn"] = {
                "alpha_mean": lc.gdn_alpha.float().mean().item(),
                "beta_mean": lc.gdn_beta.float().mean().item(),
                "neg_eig_frac": (lc.gdn_beta > 1.0).float().mean().item(),
            }
        if lc.kda_alpha is not None and lc.kda_beta is not None:
            ka = lc.kda_alpha.float()  # [B, T, H_v, D_k]
            # Per-channel mean across (B, T) -> std across D_k inside each head measures slot differentiation
            ch_means = ka.mean(dim=(0, 1))  # [H_v, D_k]
            within_head_ch_std = (
                ch_means.std(dim=-1, unbiased=False).mean().item() if ch_means.shape[-1] > 1 else 0.0
            )
            # Instantaneous within-head channel std across D_k at each (b, t, h)
            inst_ch_std = (
                ka.std(dim=-1, unbiased=False).mean().item() if ka.shape[-1] > 1 else 0.0
            )
            layer_entry["kda"] = {
                "alpha_mean": ka.mean().item(),
                "alpha_std": ka.std(unbiased=False).item(),
                "alpha_ch_mean_std": within_head_ch_std,
                "alpha_inst_ch_std": inst_ch_std,
                "alpha_gt_09": (ka > 0.9).float().mean().item(),
                "alpha_lt_01": (ka < 0.1).float().mean().item(),
                "beta_mean": lc.kda_beta.float().mean().item(),
                "neg_eig_frac": (lc.kda_beta > 1.0).float().mean().item(),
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
            if b_mat is not None:
                # Rank bilinear (h, a, b) interactions by |B_{h,a,b}| * rms(q_a) * rms(k_b).
                q_rms = lc.q.detach().cpu().float().pow(2).mean(dim=(0, 1)).sqrt()  # [H, D_h]
                k_rms = lc.k.detach().cpu().float().pow(2).mean(dim=(0, 1)).sqrt()  # [H_kv, D_h]
                if h_kv != h:
                    k_rms = k_rms.repeat_interleave(h // h_kv, dim=0)
                b_cpu = b_mat.detach().cpu().float()
                strength = (b_cpu.abs() * q_rms[:, :, None] * k_rms[:, None, :]).reshape(-1)
                top_pair_idx = torch.topk(
                    strength, min(top_units, strength.numel())
                ).indices.tolist()
                for flat_idx in top_pair_idx:
                    head_i, rem = divmod(flat_idx, d_h * d_h)
                    q_i, k_i = divmod(rem, d_h)
                    kv_head_i = head_i // (h // h_kv)
                    q_ch = head_i * d_h + q_i
                    k_ch = kv_head_i * d_h + k_i
                    qk_pairs.append(
                        {
                            "channel": f"h{head_i}:q{q_i}->k{k_i} (B={b_cpu[head_i, q_i, k_i].item():+.2f})",
                            "q_kurt": round(q_kurts[q_ch].item(), 2),
                            "k_kurt": round(k_stats["per_unit_kurt"][k_ch], 2),
                            "q_top": _top_examples_for_unit(
                                q_flat[:, :, q_ch], x_cpu, y_cpu, cfg.input_type, cfg.seq_len, top_examples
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
            else:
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
    if cfg["arch"] == "btga":
        arch_desc = f"btga (d={cfg['d_model']}, L={cfg['n_layers']}, H={cfg['n_heads']}, mlp={cfg['mlp_dim']})"
    elif cfg["arch"] in ("hybrid", "khybrid"):
        lin_lbl = "bKDA" if cfg["arch"] == "khybrid" else "bGDN"
        n_lin = sum(1 for ly in report["layers"] if ly.get("mixer") in ("bgdn", "bkda"))
        n_attn = sum(1 for ly in report["layers"] if ly.get("mixer") == "btga")
        extra = ""
        if cfg["arch"] == "khybrid" and cfg.get("kda_decay_lower_bound") is not None:
            extra = f", decay_lb={cfg['kda_decay_lower_bound']}"
            if cfg.get("kda_safe_gate"):
                extra += " (safe_gate)"
        arch_desc = (
            f"{cfg['arch']} (d={cfg['d_model']}, L={cfg['n_layers']} [{n_lin} {lin_lbl} + {n_attn} bTGA NoPE], "
            f"H={cfg['n_heads']}, mlp={cfg['mlp_dim']}, conv={cfg.get('gdn_conv_size', 4)}{extra})"
        )
    elif cfg["arch"] in ("bgdn", "bkda"):
        extra = ""
        if cfg["arch"] == "bkda" and cfg.get("kda_decay_lower_bound") is not None:
            extra = f", decay_lb={cfg['kda_decay_lower_bound']}"
            if cfg.get("kda_safe_gate"):
                extra += " (safe_gate)"
        arch_desc = (
            f"{cfg['arch']} (d={cfg['d_model']}, L={cfg['n_layers']}, "
            f"H={cfg['n_heads']}, mlp={cfg['mlp_dim']}, conv={cfg.get('gdn_conv_size', 4)}{extra})"
        )
    else:
        arch_desc = f"rnn (h={cfg['d_model']})"
    lines = [
        (f"Model: {arch_desc} | params={report['n_params']} | "
         f"task={cfg['task']} (seq={cfg['seq_len']})"),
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
        layer_lbl = f"L{ly['layer']}({ly['mixer']})" if cfg["arch"] in ("hybrid", "khybrid") else f"L{ly['layer']}"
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
        if "qk_bilinear" in ly:
            bm = ly["qk_bilinear"]
            qr_s = (
                f", qB_kurt={bm['q_routed_kurt_med']:.2f} ({bm['q_routed_rot_kurt_med']:.2f})"
                if "q_routed_kurt_med" in bm
                else ""
            )
            lines.append(
                f"L{ly['layer']} B_h: off_diag={100*bm['off_diag_frac']:.1f}%, "
                f"cos_I={bm['cos_to_eye']:.2f}, row/col_top1={100*bm['row_top1_energy']:.0f}%/"
                f"{100*bm['col_top1_energy']:.0f}%, eff_rank={100*bm['eff_rank_frac']:.0f}%{qr_s}"
            )
        if "gdn" in ly:
            g = ly["gdn"]
            lines.append(
                f"L{ly['layer']} GDN: alpha_mean={g['alpha_mean']:.3f}, "
                f"beta_mean={g['beta_mean']:.3f}, neg_eig(beta>1)={100*g['neg_eig_frac']:.1f}%"
            )
        if "kda" in ly:
            kd = ly["kda"]
            lines.append(
                f"L{ly['layer']} KDA: alpha_mean={kd['alpha_mean']:.3f} "
                f"(ch_std={kd['alpha_ch_mean_std']:.3f}, inst_ch_std={kd['alpha_inst_ch_std']:.3f}, "
                f">0.9:{100*kd['alpha_gt_09']:.0f}%, <0.1:{100*kd['alpha_lt_01']:.0f}%), "
                f"beta_mean={kd['beta_mean']:.3f}, neg_eig(beta>1)={100*kd['neg_eig_frac']:.1f}%"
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
