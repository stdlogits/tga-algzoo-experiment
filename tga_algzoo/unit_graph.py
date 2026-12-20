"""Unit-level circuit graphs for TGA models.

Nodes are TGA's privileged units: per-channel QK score terms, gated OV units and SwiGLU MLP
units, with the embeddings (token value or identity, position, EOT) as sources and the answer as
the sink. Every unit reads a linear function of an RMS-normed residual, and the residual is a sum
of upstream writes, so each read can be patched one writer at a time.

The circuit is found by mean ablation: a unit's activation (for a QK channel, its score term
q_c k_c / sqrt(d_head)) is replaced by its mean over inputs at each position. Starting from the
least important unit, units are dropped while the network's answers survive (agreement, or for
`median` 1 - RMSE / sd of the output, at least `keep`). An edge s -> t on one side of t (q or k
for a QK channel, v or gate for an OV unit, gate or up for an MLP unit) is scored by path
patching inside the circuit: t's read on that side sees s's write replaced by its mean over
inputs at each position (for the position embedding, which is the same in every input, its mean
over the value positions), every other read is left alone, and the score is how much agreement
falls. Edges are causal and need
not sum to anything; writes that cancel each other show up as strong edges.

Only the readout token feeds the answer, so in the last layer only the readout's query, gate and
MLP reads matter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .models import ModelConfig, TGATransformer
from .tasks import sample_batch, step_generator


@dataclass
class UnitRun:
    logits: torch.Tensor | None = None
    layers: list[dict] = field(default_factory=list)
    writes: dict = field(default_factory=dict)  # every writer's residual write [B, T, d]


def _norm(r: torch.Tensor, norm) -> torch.Tensor:
    return F.rms_norm(r, (r.shape[-1],), norm.weight, norm.eps)


def unit_forward(model: TGATransformer, x: torch.Tensor, ablate: set | None = None, means: dict | None = None,
                 patch: dict | None = None, write_means: dict | None = None, block: dict | None = None) -> UnitRun:
    """The network recomputed unit by unit.

    ablate: unit keys ("qk", l, h, c), ("ov", l, i), ("mlp", l, u) replaced by means[key].
    patch: {(unit key or ("out",), side): [writer names]}; that read sees those writers' writes
    replaced by write_means[name] (per-position means [T, d]).
    block: {layer: bool [T, T]}; those (query, key) pairs get no attention (softmax over the rest)."""
    cfg = model.cfg
    ablate, patch = ablate or set(), patch or {}
    B, n, T, d = x.shape[0], cfg.seq_len, cfg.total_seq_len, cfg.d_model
    tok = model.embed(x) if model.embed is not None else model.val_embed(x[..., None])
    src: dict[str, torch.Tensor] = {}
    src["token" if model.embed is not None else "x"] = torch.cat([tok, torch.zeros(B, T - n, d)], 1) if T > n else tok
    if model.eot_embed is not None:
        e = torch.zeros(B, T, d)
        e[:, -1] = model.eot_embed.reshape(-1)
        src["eot"] = e
    if model.pos_embed is not None:
        src["pos"] = model.pos_embed.weight[:T].expand(B, T, d)
    r = sum(src.values())

    def patched(r_, key, side, norm, w):
        """w . norm(r_) with the listed writers replaced by their means; None if not patched."""
        names = patch.get((key, side))
        if not names:
            return None
        rp = r_ - sum(src[s] - write_means[s] for s in names)
        return _norm(rp, norm) @ w

    run = UnitRun()
    for li, blk in enumerate(model.blocks):
        a = blk.attn
        H, Hk, dh, rep = a.n_heads, a.n_kv_heads, a.head_dim, a.kv_repeat
        z = _norm(r, blk.pre_attn_norm)
        q_pre = a.q_proj(z).view(B, T, H, dh)
        k_pre = a.k_proj(z).view(B, T, Hk, dh)
        v = a.v_proj(z).view(B, T, Hk, dh)
        g_pre = a.gate_proj(z).view(B, T, H, dh)
        if patch:
            for h in range(H):
                for c in range(dh):
                    i, ik = h * dh + c, (h // rep) * dh + c
                    for side, t, idx, w in (("q", q_pre, (h, c), a.q_proj.weight[i]), ("k", k_pre, (h // rep, c), a.k_proj.weight[ik])):
                        p = patched(r, ("qk", li, h, c), side, blk.pre_attn_norm, w)
                        if p is not None:
                            t[:, :, idx[0], idx[1]] = p
                    for side, t, idx, w in (("v", v, (h // rep, c), a.v_proj.weight[ik]), ("gate", g_pre, (h, c), a.gate_proj.weight[i])):
                        p = patched(r, ("ov", li, i), side, blk.pre_attn_norm, w)
                        if p is not None:
                            t[:, :, idx[0], idx[1]] = p
        q = F.rms_norm(F.silu(q_pre), (dh,), None, a.eps) * a.q_norm
        k = F.rms_norm(F.silu(k_pre), (dh,), None, a.eps).repeat_interleave(rep, 2)
        term = torch.einsum("bihc,bjhc->bhijc", q, k) / math.sqrt(dh)  # [B, H, T, T, dh]
        for h in range(H):
            for c in range(dh):
                if ("qk", li, h, c) in ablate:
                    term[:, h, :, :, c] = means[("qk", li, h, c)]
        scores = term.sum(-1)
        if a.block is not None:
            scores = scores.masked_fill(a.block, float("-inf"))
        if block and li in block:
            scores = scores.masked_fill(block[li], float("-inf"))
        A = scores.softmax(-1)
        o = torch.einsum("bhij,bjhc->bihc", A, v.repeat_interleave(rep, 2))
        ov = (torch.sigmoid(g_pre) * o).reshape(B, T, d)
        for i in range(d):
            if ("ov", li, i) in ablate:
                ov[:, :, i] = means[("ov", li, i)]
        Wo = a.o_proj.weight
        for i in range(d):
            src[f"L{li} OV {i // dh}.{i % dh}"] = ov[:, :, i : i + 1] * Wo[:, i]
        r = r + ov @ Wo.T
        lay = {"k_pre": k_pre, "term": term, "A": A, "ov": ov}
        if blk.mlp is not None:
            zm = _norm(r, blk.pre_mlp_norm)
            mg, mu = blk.mlp.gate_proj(zm), blk.mlp.up_proj(zm)
            for u in range(mg.shape[-1]):
                for side, t, w in (("gate", mg, blk.mlp.gate_proj.weight[u]), ("up", mu, blk.mlp.up_proj.weight[u])):
                    p = patched(r, ("mlp", li, u), side, blk.pre_mlp_norm, w)
                    if p is not None:
                        t[:, :, u] = p
            m = F.silu(mg) * mu
            for u in range(m.shape[-1]):
                if ("mlp", li, u) in ablate:
                    m[:, :, u] = means[("mlp", li, u)]
            Wd = blk.mlp.down_proj.weight
            for u in range(m.shape[-1]):
                src[f"L{li} MLP {u}"] = m[:, :, u : u + 1] * Wd[:, u]
            r = r + m @ Wd.T
            lay["m"] = m
        run.layers.append(lay)
    names = patch.get((("out",), "output"))
    rf = r if not names else r - sum(src[s] - write_means[s] for s in names)
    run.logits = model.unembed(model.final_norm(rf[:, -1]))
    run.writes = src
    return run


def unit_means(run: UnitRun, model: TGATransformer) -> dict:
    """Per-position means over inputs of every ablatable unit."""
    means = {}
    for li, (lay, blk) in enumerate(zip(run.layers, model.blocks)):
        H, dh = blk.attn.n_heads, blk.attn.head_dim
        for h in range(H):
            for c in range(dh):
                means[("qk", li, h, c)] = lay["term"][:, h, :, :, c].mean(0)
        for i in range(lay["ov"].shape[-1]):
            means[("ov", li, i)] = lay["ov"][:, :, i].mean(0)
        if "m" in lay:
            for u in range(lay["m"].shape[-1]):
                means[("mlp", li, u)] = lay["m"][:, :, u].mean(0)
    return means


def unit_name(key: tuple, dh: int) -> str:
    if key[0] == "out":
        return "output"
    if key[0] == "qk":
        return f"L{key[1]} QK {key[2]}.{key[3]}"
    if key[0] == "ov":
        return f"L{key[1]} OV {key[2] // dh}.{key[2] % dh}"
    return f"L{key[1]} MLP {key[2]}"


POSITION_TASKS = ("2nd_argmax", "argmax", "argmedian", "argoutlier")  # answers that name a value token
SIDES = {"qk": ("q", "k"), "ov": ("v", "gate"), "mlp": ("gate", "up"), "out": ("output",)}


@torch.no_grad()
def unit_graph(model: TGATransformer, cfg: ModelConfig, *, n_samples: int = 8192, seed: int = 0, keep: float = 0.97,
               min_edge: float = 0.01, x: torch.Tensor | None = None) -> dict:
    """The circuit (units kept by greedy mean ablation), each kept unit's importance inside it, and
    its edges (path-patching drops >= min_edge)."""
    model.eval()
    if x is None:
        x, _ = sample_batch(cfg.task, cfg.seq_len, n_samples, generator=step_generator(seed + 515_151, 0),
                            input_range=cfg.input_range)
    run = unit_forward(model, x)
    y = model(x)
    # exact in float64; in float32 a near-zero query or key before its RMSNorm can magnify rounding on a
    # few inputs (seen in d = 2 twins), so a few rows may miss by more
    off = (run.logits - y).abs().amax(-1) > 1e-4 * (1 + y.abs().max())
    assert off.float().mean() <= 0.005 and (run.logits - y).abs().max() <= 1e-2 * (1 + y.abs().max()), \
        "unit forward does not match the model"
    scalar = cfg.task_type == "scalar"
    ref = run.logits[:, 0] if scalar else run.logits.argmax(-1)
    means = unit_means(run, model)
    dhs = {li: blk.attn.head_dim for li, blk in enumerate(model.blocks)}

    def judge(logits):
        if scalar:
            return 1.0 - ((logits[:, 0] - ref).pow(2).mean().sqrt() / ref.std()).item()
        return (logits.argmax(-1) == ref).float().mean().item()

    solo = {k: 1.0 - judge(unit_forward(model, x, {k}, means).logits) for k in means}
    dropped: set = set()
    for _ in range(3):  # passes until nothing more can go
        before = len(dropped)
        for k in sorted(set(means) - dropped, key=lambda k: solo[k]):
            if judge(unit_forward(model, x, dropped | {k}, means).logits) >= keep:
                dropped.add(k)
        if len(dropped) == before:
            break
    kept = [k for k in means if k not in dropped]
    crun = unit_forward(model, x, dropped, means)
    circuit = judge(crun.logits)
    wmeans = {s: w.mean(0) for s, w in crun.writes.items()}
    if "pos" in wmeans:  # position is the same in every input: patch it to its mean over the value positions
        n = cfg.seq_len
        wmeans["pos"] = wmeans["pos"].clone()
        wmeans["pos"][:n] = wmeans["pos"][:n].mean(0)
    inside = {k: circuit - judge(unit_forward(model, x, dropped | {k}, means).logits) for k in kept}

    # writers that can feed each read: embeddings and kept OV/MLP units upstream of it
    def upstream(key) -> list[str]:
        out = [s for s in ("x", "token", "pos") if s in crun.writes]
        layer = len(model.blocks) if key[0] == "out" else key[1]
        for k in kept:
            if k[0] == "qk":
                continue
            if k[1] < layer or (key[0] == "mlp" and k[1] == layer and k[0] == "ov") or key[0] == "out":
                out.append(unit_name(k, dhs[k[1]]))
        return out

    edges = []
    for key in kept + [("out",)]:
        for side in SIDES[key[0]]:
            for s in upstream(key):
                drop = circuit - judge(unit_forward(model, x, dropped, means, {(key, side): [s]}, wmeans).logits)
                if drop >= min_edge:
                    edges.append({"source": s, "target": unit_name(key, dhs.get(key[1], 1) if len(key) > 1 else 1), "side": side, "drop": drop})
    return {
        "task": cfg.task, "seq_len": cfg.seq_len, "n_samples": len(x), "metric": "1 - RMSE/sd" if scalar else "agreement",
        "keep": keep, "n_units": len(means), "circuit_agree": circuit,
        "nodes": [{"key": list(k), "name": unit_name(k, dhs[k[1]]), "solo": solo[k], "inside": inside[k]} for k in kept],
        "dropped_solo_max": max((solo[k] for k in dropped), default=0.0),
        "edges": edges,
    }


@torch.no_grad()
def unit_profiles(model: TGATransformer, cfg: ModelConfig, x: torch.Tensor, tok_groups: torch.Tensor, n_tok: int,
                  ans_groups: torch.Tensor, n_ans: int) -> dict:
    """Mean activation of every unit by group, for drawing inside nodes. Units at the value tokens
    (QK channels' key side, OV and MLP units before the last layer) are grouped by a token label
    tok_groups [B, n] (e.g. rank); the last layer's QK channels give the readout's score term by
    the key's label; units at the readout (last-layer OV and MLP) are grouped by the network's
    answer ans_groups [B]."""
    run = unit_forward(model, x)
    n, last = cfg.seq_len, len(model.blocks) - 1

    def by_tok(t):  # [B, n]
        return [t[tok_groups == g].mean().item() if (tok_groups == g).any() else float("nan") for g in range(n_tok)]

    def by_ans(t):  # [B]
        return [t[ans_groups == g].mean().item() if (ans_groups == g).any() else float("nan") for g in range(n_ans)]

    prof = {}
    for li, (lay, blk) in enumerate(zip(run.layers, model.blocks)):
        a = blk.attn
        H, dh, rep = a.n_heads, a.head_dim, a.kv_repeat
        k = F.rms_norm(F.silu(lay["k_pre"]), (dh,), None, a.eps).repeat_interleave(rep, 2)
        for h in range(H):
            for c in range(dh):
                i = h * dh + c
                if li == last:
                    prof[f"L{li} QK {h}.{c}"] = ("tok", by_tok(lay["term"][:, h, -1, :n, c]))
                    prof[f"L{li} OV {h}.{c}"] = ("ans", by_ans(lay["ov"][:, -1, i]))
                else:
                    prof[f"L{li} QK {h}.{c}"] = ("tok", by_tok(k[:, :n, h, c]))
                    prof[f"L{li} OV {h}.{c}"] = ("tok", by_tok(lay["ov"][:, :n, i]))
        if "m" in lay:
            for u in range(lay["m"].shape[-1]):
                prof[f"L{li} MLP {u}"] = ("ans", by_ans(lay["m"][:, -1, u])) if li == last else ("tok", by_tok(lay["m"][:, :n, u]))
    return prof


@torch.no_grad()
def node_groups(model: TGATransformer, cfg: ModelConfig, x: torch.Tensor):
    """Token groups and answer groups for the node plots: rank (rank tasks) or local cycle class
    (longest_cycle) at the value tokens; the network's answer (or its decile, for median)."""
    from .decompile_graph import cycle_class, graph_features

    y = model(x)
    if cfg.task == "longest_cycle":
        tok, n_tok, tok_label = cycle_class(graph_features(x)), 4, "local cycle class 0–3"
    else:
        tok, n_tok, tok_label = x.argsort(-1, descending=True).argsort(-1), cfg.seq_len, "rank (largest first)"
    if cfg.task_type == "scalar":
        q = torch.quantile(y[:, 0], torch.linspace(0, 1, 11)[1:-1])
        ans, n_ans, ans_label = torch.bucketize(y[:, 0], q), 10, "output decile"
    else:
        ans, n_ans, ans_label = y.argmax(-1), cfg.output_size, "network answer"
    return tok, n_tok, tok_label, ans, n_ans, ans_label


@torch.no_grad()
def circuit_report(model: TGATransformer, cfg: ModelConfig, *, n_samples: int = 8192, keep: float = 0.97, seed: int = 0) -> dict:
    """`unit_graph` plus what the diagram draws inside each node."""
    x, _ = sample_batch(cfg.task, cfg.seq_len, n_samples, generator=step_generator(seed + 515_151, 0), input_range=cfg.input_range)
    g = unit_graph(model, cfg, x=x, keep=keep)
    tok, nt, tl, ans, na, al = node_groups(model, cfg, x)
    g["profiles"] = unit_profiles(model, cfg, x, tok, nt, ans, na)
    if cfg.input_type != "discrete":
        g["profiles"]["x"] = ("tok", [x[tok == r].mean().item() for r in range(nt)])
    g["tok_label"], g["ans_label"] = tl, al
    g["readout"] = readout_report(model, cfg, x, tok, nt)
    return g


@torch.no_grad()
def readout_report(model: TGATransformer, cfg: ModelConfig, x: torch.Tensor, tok: torch.Tensor, n_tok: int) -> dict:
    """How the readout selects, and what layer 0's attention to the readout token does.

    pointer: the readout's attention on the answer's token and how often its most-attended value
    token is the answer (discrete answers that name a position). eot: layer 0's attention from
    value tokens to the readout (EOT) token by token group, and the share of answers that change
    when that attention is blocked; self: the same for a token's attention to itself."""
    run = unit_forward(model, x)
    n, T = cfg.seq_len, cfg.total_seq_len
    scalar = cfg.task_type == "scalar"
    ref = run.logits[:, 0] if scalar else run.logits.argmax(-1)

    def changed(block):
        lg = unit_forward(model, x, block=block).logits
        if scalar:
            return ((lg[:, 0] - ref).pow(2).mean().sqrt() / ref.std()).item()
        return (lg.argmax(-1) != ref).float().mean().item()

    out: dict = {"change_metric": "RMSE / sd" if scalar else "answers changed"}
    if cfg.task in POSITION_TASKS:
        A = run.layers[-1]["A"][:, :, -1, :n].mean(1)  # readout's attention over value tokens, heads averaged
        out["pointer"] = {"attention_on_answer": A.gather(1, ref[:, None]).mean().item(),
                          "answer_is_most_attended": (A.argmax(-1) == ref).float().mean().item()}
    eye = torch.zeros(T, T, dtype=torch.bool)
    eye[torch.arange(n), torch.arange(n)] = True
    out["self"] = {"block_l0_changed": changed({0: eye})}
    if T > n:
        A0 = run.layers[0]["A"][:, :, :n, n:].sum(-1).mean(1)  # [B, n] value tokens' attention to the readout token
        m = torch.zeros(T, T, dtype=torch.bool)
        m[:n, n:] = True
        out["eot"] = {"l0_attention_by_group": [A0[tok == g].mean().item() if (tok == g).any() else float("nan") for g in range(n_tok)],
                      "block_l0_changed": changed({0: m})}
    return out
