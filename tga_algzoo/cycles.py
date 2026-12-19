"""Graph-structured reads for `longest_cycle` organisms.

An input x is a function f(i) = x[i] on n nodes; the target is the length of its
longest cycle minus one. These reads ask how a TGA organism follows that graph:

- exact accuracy per target class (long cycles are rare, so overall accuracy
  hides them);
- attention mass by graph relation (self, successor f(i), f(f(i)), predecessors,
  cycle nodes, EOT) per layer and head, and the readout query's mass on cycle and
  longest-cycle nodes;
- layer-0 lookup coverage: for each head, how often the QK score ranks the key at
  position v first for a query of value v (forward lookup, i -> f(i)), and the
  key whose value is i first for a query at position i (inverse lookup,
  predecessors), with each channel's query code by value and key code by
  position;
- held-out linear probes of node features at input positions and graph features
  at the readout, per layer;
- error structure: error rates by the number of "long" cycles (length >=
  `long_min`) and the nodes on them, by maximum tail depth, and for permutations
  by cycle type. A model that sees a window of graph distance w around each node
  can detect short cycles locally but must infer long ones from a count, which is
  ambiguous once the long-cycle nodes could split into two long cycles.
"""

from __future__ import annotations

import itertools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import ModelConfig, TGATransformer, count_parameters
from .tasks import enumerate_discrete, sample_batch, step_generator

MAX_EXACT = 1_000_000


def node_cycle_len(x: torch.Tensor) -> torch.Tensor:
    """[B, n] cycle length of each node, or 0 if the node is not on a cycle."""
    B, n = x.shape
    start = torch.arange(n, device=x.device)[None].expand(B, n)
    pos = start
    hit = torch.zeros(B, n, dtype=torch.long, device=x.device)
    for k in range(1, n + 1):
        pos = x.gather(1, pos)
        hit[(pos == start) & (hit == 0)] = k
    return hit


def tail_depth(x: torch.Tensor, cl: torch.Tensor | None = None) -> torch.Tensor:
    """[B, n] number of steps from each node to the first cycle node."""
    B, n = x.shape
    on = (node_cycle_len(x) if cl is None else cl) > 0
    dist = torch.zeros(B, n, dtype=torch.long, device=x.device)
    pos = torch.arange(n, device=x.device)[None].expand(B, n).clone()
    for _ in range(n):
        not_yet = ~on.gather(1, pos)
        dist += not_yet.long()
        pos = torch.where(not_yet, x.gather(1, pos), pos)
    return dist


def node_features(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-node graph features, each a [B, n] class label."""
    n = x.shape[1]
    ar = torch.arange(n, device=x.device)
    cl = node_cycle_len(x)
    on = cl > 0
    dist = tail_depth(x, cl)
    return {
        "in-degree": (x[:, None, :] == ar[None, :, None]).sum(-1).clamp(max=3),
        "fixed pt": (x == ar).long(),
        "f(f(i))=i": (x.gather(1, x) == ar).long(),
        "on cycle": on.long(),
        "cycle len": cl,
        "dist to cycle": dist.clamp(max=3),
    }


def graph_features(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """Whole-graph features, each a [B] class label."""
    n = x.shape[1]
    cl = node_cycle_len(x)
    image = F.one_hot(x, n).amax(1).sum(-1)
    return {
        "image size": image - 1,
        "#cycle nodes": (cl > 0).sum(-1) - 1,
        "#fixed pts": (cl == 1).sum(-1),
        "longest cycle": cl.amax(-1) - 1,
    }


def cycle_inputs(
    cfg: ModelConfig, *, n_samples: int = 400_000, seed: int = 7
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Every input when n^n <= MAX_EXACT, else a deterministic sample."""
    n = cfg.seq_len
    if n**n <= MAX_EXACT:
        x, y = enumerate_discrete("longest_cycle", n, max_total=MAX_EXACT)
        return x, y, True
    x, y = sample_batch("longest_cycle", n, n_samples, generator=step_generator(seed, 0))
    return x, y, False


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, chunk: int = 65_536) -> torch.Tensor:
    dev = next(model.parameters()).device
    return torch.cat([model(x[i : i + chunk].to(dev)).argmax(-1).cpu() for i in range(0, len(x), chunk)])


@torch.no_grad()
def accuracy_by_class(model: nn.Module, cfg: ModelConfig, x: torch.Tensor, y: torch.Tensor) -> dict:
    ok = predict(model, x) == y
    per_class = {}
    for c in range(cfg.seq_len):
        m = y == c
        per_class[c + 1] = {"accuracy": ok[m].float().mean().item() if m.any() else None, "count": int(m.sum())}
    return {"accuracy": ok.float().mean().item(), "per_longest_cycle": per_class}


def relation_masks(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """[B, n_query, n_key] masks over input positions for graph relations."""
    B, n = x.shape
    ar = torch.arange(n, device=x.device)
    cl = node_cycle_len(x)
    return {
        "self": (ar[None, :, None] == ar[None, None, :]).expand(B, n, n),
        "succ f(i)": x[:, :, None] == ar[None, None, :],
        "f(f(i))": x.gather(1, x)[:, :, None] == ar[None, None, :],
        "pred (x_j=i)": x[:, None, :] == ar[None, :, None],
        "cycle node": (cl > 0)[:, None, :].expand(B, n, n),
    }


@torch.no_grad()
def attention_by_relation(model: TGATransformer, cfg: ModelConfig, x: torch.Tensor) -> dict:
    """Mean attention mass by relation for input-position queries, and the readout's targets."""
    dev = next(model.parameters()).device
    n, T = cfg.seq_len, cfg.total_seq_len
    _, cache = model.forward_with_cache(x.to(dev))
    rel = {k: v.to(dev) for k, v in relation_masks(x).items()}
    cl = node_cycle_len(x).to(dev)
    on_cycle = (cl > 0).float()
    on_longest = (cl == cl.amax(-1, keepdim=True)).float()
    uniform = {k: m.float().sum(-1).mean().item() / T for k, m in rel.items()}
    uniform["EOT"] = 1.0 / T if T > n else None
    heads = []
    for li, lc in enumerate(cache.layers):
        A = lc.attn_weights.float()
        for h in range(A.shape[1]):
            a = A[:, h, :n, :]
            row = {"layer": li, "head": h}
            row["mass"] = {k: (a[:, :, :n] * m).sum(-1).mean().item() for k, m in rel.items()}
            row["mass"]["EOT"] = a[:, :, n].mean().item() if T > n else None
            ro = A[:, h, T - 1, :n]
            row["readout_cycle"] = (ro * on_cycle).sum(-1).mean().item()
            row["readout_longest"] = (ro * on_longest).sum(-1).mean().item()
            heads.append(row)
    return {
        "uniform": uniform,
        "readout_uniform_cycle": (on_cycle.sum(-1) / T).mean().item(),
        "readout_uniform_longest": (on_longest.sum(-1) / T).mean().item(),
        "heads": heads,
    }


@torch.no_grad()
def lookup_coverage(model: TGATransformer, cfg: ModelConfig, *, top: int = 3) -> list[dict]:
    """Layer-0 forward/inverse lookup win rates per head over every (value, position) token type."""
    n = cfg.seq_len
    blk = model.blocks[0]
    att = blk.attn
    E = model.embed.weight[:n]
    P = model.pos_embed.weight[:n]
    h = blk.pre_attn_norm(E[:, None, :] + P[None, :, :])  # token type (value v, position i)
    H, dh = att.n_heads, att.head_dim
    q = F.rms_norm(F.silu(att.q_proj(h).view(n, n, H, dh).float()), (dh,), None, att.eps) * att.q_norm
    k = F.rms_norm(F.silu(att.k_proj(h).view(n, n, att.n_kv_heads, dh).float()), (dh,), None, att.eps)
    k = k.repeat_interleave(att.kv_repeat, dim=2)
    idx = torch.arange(n)
    eye = torch.eye(n, dtype=torch.bool)
    out = []
    for hh in range(H):
        qh, kh = q[:, :, hh].cpu(), k[:, :, hh].cpu()
        S = qh[:, :, None, None, :] * kh[None, None, :, :, :] / math.sqrt(dh)  # [v, i, u, j, c]
        tot = S.sum(-1)
        fwd = (tot[idx, :, :, idx] > tot.masked_fill(eye[:, None, None, :], -1e9).amax(-1)).float().mean((1, 2))
        inv_other = tot.permute(0, 1, 3, 2).masked_fill(eye[None, :, None, :], -1e9).amax(-1)
        inv = (tot[:, idx, idx, :] > inv_other).float().mean((0, 2))
        strength = (S[idx, :, :, idx, :] - S.mean(3)).mean((0, 1, 2))
        channels = []
        for c in strength.abs().argsort(descending=True)[:top].tolist():
            channels.append(
                {
                    "channel": c,
                    "q_norm": round(att.q_norm[hh, c].item(), 2),
                    "forward_strength": round(strength[c].item(), 2),
                    "q_by_value": [round(t, 2) for t in qh[:, :, c].mean(1).tolist()],
                    "k_by_position": [round(t, 2) for t in kh[:, :, c].mean(0).tolist()],
                }
            )
        out.append(
            {
                "head": hh,
                "forward_win_by_value": [round(t, 2) for t in fwd.tolist()],
                "inverse_win_by_position": [round(t, 2) for t in inv.tolist()],
                "top_forward_channels": channels,
            }
        )
    return out


def _rate(ok: torch.Tensor, m: torch.Tensor, min_count: int) -> dict | None:
    c = int(m.sum())
    return {"count": c, "error": 1.0 - ok[m].float().mean().item()} if c >= min_count else None


@torch.no_grad()
def error_structure(
    model: nn.Module,
    cfg: ModelConfig,
    *,
    long_min: int = 4,
    n_samples: int = 400_000,
    max_perms: int = 400_000,
    min_count: int = 20,
    seed: int = 11,
) -> dict:
    """Error rates by long-cycle structure, by max tail depth, and by permutation cycle type."""
    n = cfg.seq_len
    x, y = sample_batch("longest_cycle", n, n_samples, generator=step_generator(seed, 0))
    ok = predict(model, x) == y
    cl = node_cycle_len(x)
    is_long = cl >= long_min
    r = is_long.sum(-1)
    k = (is_long.float() / cl.clamp(min=1).float()).sum(-1).round().long()
    depth = tail_depth(x, cl).amax(-1)
    by_long = []
    for kk in range(int(k.max()) + 1):
        for rr in range(int(r.max()) + 1):
            cell = _rate(ok, (k == kk) & (r == rr), min_count)
            if cell is not None:
                by_long.append({"long_cycles": kk, "long_nodes": rr, **cell})
    by_depth = {}
    for name, sel in (("no_long", k == 0), ("one_long", k == 1)):
        by_depth[name] = [
            {"depth": d, **cell}
            for d in range(int(depth.max()) + 1)
            if (cell := _rate(ok, sel & (depth == d), min_count)) is not None
        ]
    perms = torch.tensor(list(itertools.permutations(range(n)))) if math.factorial(n) <= 4_000_000 else None
    if perms is None:
        g = torch.Generator().manual_seed(seed)
        perms = torch.stack([torch.randperm(n, generator=g) for _ in range(max_perms)])
    elif len(perms) > max_perms:
        perms = perms[torch.randperm(len(perms), generator=torch.Generator().manual_seed(seed))[:max_perms]]
    cl_p = node_cycle_len(perms)
    yp = cl_p.amax(-1) - 1
    pred_p = predict(model, perms)
    okp = pred_p == yp
    types: dict[tuple, list] = {}
    for row, good, ans in zip(cl_p.tolist(), okp.tolist(), (pred_p + 1).tolist()):
        t = tuple(sorted(row, reverse=True))
        t = tuple(c for i, c in enumerate(t) if i % c == 0)  # one entry per cycle
        acc = types.setdefault(t, [0, 0, {}])
        acc[0] += 1
        acc[1] += int(good)
        acc[2][ans] = acc[2].get(ans, 0) + 1
    by_type = sorted(
        (
            {
                "cycle_type": list(t),
                "count": c,
                "error": 1.0 - g / c,
                "answers": {a: round(m / c, 3) for a, m in sorted(ans.items(), key=lambda kv: -kv[1])[:3]},
            }
            for t, (c, g, ans) in types.items()
        ),
        key=lambda d: -d["error"],
    )
    return {
        "long_min": long_min,
        "n_samples": n_samples,
        "error": 1.0 - ok.float().mean().item(),
        "by_long_structure": by_long,
        "by_tail_depth": by_depth,
        "permutations": {"count": len(perms), "error": 1.0 - okp.float().mean().item(), "by_cycle_type": by_type},
    }


def linear_probe(feats: torch.Tensor, labels: torch.Tensor, n_classes: int, steps: int = 400) -> float:
    """Held-out (30%) accuracy of a standardized linear softmax probe."""
    N = feats.shape[0]
    tr, te = slice(0, int(0.7 * N)), slice(int(0.7 * N), N)
    mu, sd = feats[tr].mean(0), feats[tr].std(0) + 1e-6
    z = (feats - mu) / sd
    W = torch.zeros(z.shape[1], n_classes, requires_grad=True)
    b = torch.zeros(n_classes, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    with torch.enable_grad():
        for _ in range(steps):
            opt.zero_grad()
            F.cross_entropy(z[tr] @ W + b, labels[tr]).backward()
            opt.step()
    with torch.no_grad():
        return ((z[te] @ W + b).argmax(-1) == labels[te]).float().mean().item()


@torch.no_grad()
def probe_features(model: TGATransformer, cfg: ModelConfig, x: torch.Tensor) -> dict:
    """Probe node features (input positions) and graph features (readout) at each layer."""
    dev = next(model.parameters()).device
    n = cfg.seq_len
    _, cache = model.forward_with_cache(x.to(dev))
    streams = [("embed", model._embed_inputs(x.to(dev)))] + [
        (f"L{i}", lc.resid_out) for i, lc in enumerate(cache.layers)
    ]
    nf, gf = node_features(x), graph_features(x)

    def majority(t: torch.Tensor) -> float:
        return torch.bincount(t.reshape(-1)).max().item() / t.numel()

    rows = []
    for name, h in streams:
        h = h.float().cpu()
        hn = h[:, :n].reshape(-1, h.shape[-1])
        rows.append(
            {
                "stream": name,
                "node": {k: linear_probe(hn, v.reshape(-1), int(v.max()) + 1) for k, v in nf.items()},
                "graph": {k: linear_probe(h[:, -1], v, int(v.max()) + 1) for k, v in gf.items()},
            }
        )
    return {
        "majority_node": {k: majority(v) for k, v in nf.items()},
        "majority_graph": {k: majority(v) for k, v in gf.items()},
        "layers": rows,
    }


def cycle_report(
    model: nn.Module,
    cfg: ModelConfig,
    *,
    n_read: int = 32_768,
    n_probe: int = 24_000,
    long_min: int = 4,
    n_error: int = 400_000,
    seed: int = 0,
) -> dict:
    if not isinstance(model, TGATransformer) or cfg.task != "longest_cycle":
        raise ValueError("cycle_report requires a TGATransformer trained on longest_cycle")
    model.eval()
    x, y, exact = cycle_inputs(cfg)
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))
    xs = x[perm]
    return {
        "model_config": cfg.to_dict(),
        "n_params": count_parameters(model),
        "exact": exact,
        "n_eval": len(x),
        "eval": accuracy_by_class(model, cfg, x, y),
        "attention": attention_by_relation(model, cfg, xs[:n_read]),
        "lookups": lookup_coverage(model, cfg),
        "probes": probe_features(model, cfg, xs[:n_probe]),
        "errors": error_structure(model, cfg, long_min=long_min, n_samples=n_error),
    }


def format_cycle_report(report: dict) -> str:
    cfg = report["model_config"]
    ev = report["eval"]
    tag = "exact" if report["exact"] else f"mc{report['n_eval']}"
    per = "  ".join(
        f"{k}:{v['accuracy']:.3f}" for k, v in ev["per_longest_cycle"].items() if v["accuracy"] is not None
    )
    lines = [
        f"longest_cycle n={cfg['seq_len']} | tga (d={cfg['d_model']}, L={cfg['n_layers']}, "
        f"H={cfg['n_heads']}, mlp={cfg['mlp_dim']}, eot={cfg['eot_token']}) | params={report['n_params']}",
        f"acc({tag}) = {ev['accuracy']:.4f} | by longest cycle: {per}",
        "",
        "Attention mass by relation (input-position queries):",
    ]
    att = report["attention"]
    keys = list(att["uniform"])
    lines.append("  " + f"{'':9s}" + "".join(f"{k:>14s}" for k in keys))
    fmt = lambda v: f"{v:14.3f}" if v is not None else f"{'—':>14s}"
    lines.append("  " + f"{'uniform':9s}" + "".join(fmt(att["uniform"][k]) for k in keys))
    for row in att["heads"]:
        lines.append("  " + f"L{row['layer']}H{row['head']:<6d}" + "".join(fmt(row["mass"][k]) for k in keys))
    lines.append(
        f"Readout mass on cycle / longest-cycle nodes (uniform {att['readout_uniform_cycle']:.3f} / "
        f"{att['readout_uniform_longest']:.3f}):"
    )
    for row in att["heads"]:
        lines.append(f"  L{row['layer']}H{row['head']}: {row['readout_cycle']:.3f} / {row['readout_longest']:.3f}")
    lines.append("")
    lines.append("Layer-0 lookups (win rate: forward by value | inverse by position):")
    for hd in report["lookups"]:
        fwd = " ".join(f"{t:.2f}" for t in hd["forward_win_by_value"])
        inv = " ".join(f"{t:.2f}" for t in hd["inverse_win_by_position"])
        lines.append(f"  H{hd['head']}: {fwd} | {inv}")
        for ch in hd["top_forward_channels"]:
            lines.append(
                f"    c{ch['channel']} (q_norm={ch['q_norm']:+.2f}, strength={ch['forward_strength']:+.2f}): "
                f"q by value {ch['q_by_value']} | k by position {ch['k_by_position']}"
            )
    pr = report["probes"]
    nk, gk = list(pr["majority_node"]), list(pr["majority_graph"])
    lines.append("")
    lines.append("Linear probes (held-out acc): node features at inputs | graph features at readout")
    lines.append("  " + f"{'':9s}" + "".join(f"{k:>14s}" for k in nk) + " |" + "".join(f"{k:>14s}" for k in gk))
    lines.append(
        "  " + f"{'majority':9s}" + "".join(f"{pr['majority_node'][k]:14.3f}" for k in nk) + " |"
        + "".join(f"{pr['majority_graph'][k]:14.3f}" for k in gk)
    )
    for row in pr["layers"]:
        lines.append(
            "  " + f"{row['stream']:9s}" + "".join(f"{row['node'][k]:14.3f}" for k in nk) + " |"
            + "".join(f"{row['graph'][k]:14.3f}" for k in gk)
        )
    er = report["errors"]
    lines.append("")
    lines.append(
        f"Error structure ({er['n_samples']} random inputs, error {er['error']:.4f}; long = cycle length >= "
        f"{er['long_min']}):"
    )
    lines.append("  by (long cycles k, nodes on them r): " + "  ".join(
        f"k{c['long_cycles']} r{c['long_nodes']}: {c['error']:.4f} (n={c['count']})" for c in er["by_long_structure"]
    ))
    for name, rows in er["by_tail_depth"].items():
        lines.append(f"  by max tail depth, {name}: " + "  ".join(
            f"d{c['depth']}: {c['error']:.4f} (n={c['count']})" for c in rows
        ))
    pm = er["permutations"]
    worst = [t for t in pm["by_cycle_type"] if t["error"] > 0][:8]
    lines.append(f"  permutations ({pm['count']}): error {pm['error']:.4f}; worst cycle types: " + (
        "  ".join(f"{tuple(t['cycle_type'])}: {t['error']:.3f} (n={t['count']})" for t in worst) or "none wrong"
    ))
    for t in worst[:4]:
        lines.append(f"    {tuple(t['cycle_type'])} answered as: " + "  ".join(
            f"{a}: {f:.2f}" for a, f in t["answers"].items()
        ))
    return "\n".join(lines)
