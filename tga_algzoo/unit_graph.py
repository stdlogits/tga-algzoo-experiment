"""Unit-level circuit graphs for TGA, traced on etaoin listings.

Nodes are TGA's privileged units: per-channel QK score terms, gated OV units and SwiGLU MLP
units, with the embeddings (token value or identity, and position) as sources and the answer as
the sink. Every unit reads a linear function of an RMS-normed residual, and the residual is a sum
of upstream writes, so each read can be patched one writer at a time. The search runs on a
listing through `asm.interpret`, so it traces a disassembled model or any other listing alike.

The circuit is found by mean ablation: a unit's activation (for a QK channel, its score term
q_c k_c / sqrt(d_head)) is replaced by its mean over inputs at each position. Starting from the
least important unit, units are dropped while the network's answers survive (agreement, or for
`median` 1 - RMSE / sd of the output, at least `keep`). An edge s -> t on one side of t (q or k
for a QK channel, v or gate for an OV unit, gate or up for an MLP unit) is scored by path
patching inside the circuit: t's read on that side sees s's write replaced by its mean over
inputs at each position (for the position embedding, which is the same in every input, its mean
over the value positions), every other read is left alone, and the score is how much agreement
falls. Edges are causal and need not sum to anything; writes that cancel each other show up as
strong edges.

Only the answer tokens feed the answer: the last with readout last (so in the last layer only the
readout's query, gate and MLP reads matter), every token with readout all. Node profiles and the
readout report read the last token either way.
"""

from __future__ import annotations

import torch

from .asm import Listing, interpret, unit_means
from .models import ModelConfig
from .tasks import sample_batch, step_generator


def unit_kind(name: str) -> tuple[str, int]:
    """("qk" | "ov" | "mlp", layer) for a unit name such as "L0 QK 0.3"; ("out", -1) for "output"."""
    if name == "output":
        return "out", -1
    layer, kind = name.split()[:2]
    return kind.lower(), int(layer[1:])


def unit_key(name: str, dh: int) -> list:
    """The JSON key of a unit: ["qk", l, h, c], ["ov", l, h * dh + c] or ["mlp", l, u]."""
    kind, layer = unit_kind(name)
    idx = name.split()[2]
    if kind == "mlp":
        return ["mlp", layer, int(idx)]
    h, c = map(int, idx.split("."))
    return ["qk", layer, h, c] if kind == "qk" else ["ov", layer, h * dh + c]


POSITION_TASKS = ("2nd_argmax", "argmax", "argmedian", "argoutlier")  # answers that name a value token
SIDES = {"qk": ("q", "k"), "ov": ("v", "gate"), "mlp": ("gate", "up"), "out": ("output",)}


@torch.no_grad()
def unit_graph(lst: Listing, cfg: ModelConfig, *, n_samples: int = 8192, seed: int = 0, keep: float = 0.97,
               min_edge: float = 0.01, x: torch.Tensor | None = None, flat: bool = False) -> dict:
    """The circuit (units kept by greedy mean ablation), each kept unit's importance inside it, and
    its edges (path-patching drops >= min_edge). A unit's mean is taken at each position, so one that
    depends on position alone is never kept; with `flat` it is one number, and such units count."""
    if x is None:
        x, _ = sample_batch(cfg.task, cfg.seq_len, n_samples, generator=step_generator(seed + 515_151, 0),
                            input_range=cfg.input_range)
    run = interpret(lst, x)
    scalar = cfg.task_type == "scalar"
    ref = run.logits[..., 0] if scalar else run.logits.argmax(-1)
    means = {u: a.mean() for u, a in run.units.items()} if flat else unit_means(run)
    dh = lst.head_dim

    def judge(logits):
        if scalar:
            return 1.0 - ((logits[..., 0] - ref).pow(2).mean().sqrt() / ref.std()).item()
        return (logits.argmax(-1) == ref).float().mean().item()

    def ablated(units, base, **kw):  # each run reuses base's sites before the first one it changes
        return interpret(lst, x, ablate={u: means[u] for u in units}, base=base, **kw)

    solo = {u: 1.0 - judge(ablated([u], run).logits) for u in means}
    dropped: list[str] = []
    crun = run                          # the run with `dropped` ablated
    for _ in range(3):  # passes until nothing more can go
        before = len(dropped)
        for u in sorted((u for u in means if u not in dropped), key=lambda u: solo[u]):
            trial = ablated([*dropped, u], crun)
            if judge(trial.logits) >= keep:
                dropped.append(u)
                crun = trial
        if len(dropped) == before:
            break
    kept = [u for u in means if u not in dropped]
    circuit = judge(crun.logits)
    wmeans = {s: w.mean(0) for s, w in crun.writes.items()}
    if "pos" in wmeans:  # position is the same in every input: patch it to its mean over the value positions
        n = cfg.seq_len
        wmeans["pos"] = wmeans["pos"].clone()
        wmeans["pos"][:n] = wmeans["pos"][:n].mean(0)
    inside = {u: circuit - judge(ablated([*dropped, u], crun).logits) for u in kept}

    def upstream(target: str) -> list[str]:
        """Writers that can feed a read of `target`: embeddings and kept OV/MLP units before it."""
        kind, layer = unit_kind(target)
        out = [s for s in ("x", "token", "pos") if s in crun.writes]
        for u in kept:
            k, lu = unit_kind(u)
            if k != "qk" and (kind == "out" or lu < layer or (kind == "mlp" and lu == layer and k == "ov")):
                out.append(u)
        return out

    edges = []
    for target in [*kept, "output"]:
        for side in SIDES[unit_kind(target)[0]]:
            read = ("output", "read") if target == "output" else (target, side)
            for s in upstream(target):
                lg = ablated(dropped, crun, patch={read: {s: wmeans[s]}}).logits
                drop = circuit - judge(lg)
                if drop >= min_edge:
                    edges.append({"source": s, "target": target, "side": side, "drop": drop})
    return {
        "task": cfg.task, "seq_len": cfg.seq_len, "n_samples": len(x), "metric": "1 - RMSE/sd" if scalar else "agreement",
        "keep": keep, "n_units": len(means), "circuit_agree": circuit,
        "nodes": [{"key": unit_key(u, dh), "name": u, "solo": solo[u], "inside": inside[u]} for u in kept],
        "dropped_solo_max": max((solo[u] for u in dropped), default=0.0),
        "edges": edges,
    }


def _last(t: torch.Tensor, lst: Listing) -> torch.Tensor:
    """The last token's logits (the readout) from either readout."""
    return t[:, -1] if lst.readout == "all" else t


@torch.no_grad()
def unit_profiles(lst: Listing, cfg: ModelConfig, x: torch.Tensor, tok_groups: torch.Tensor, n_tok: int,
                  ans_groups: torch.Tensor, n_ans: int) -> dict:
    """Mean activation of every unit by group, for drawing inside nodes. Units at the value tokens
    (QK channels' key side, OV and MLP units before the last layer) are grouped by a token label
    tok_groups [B, n] (e.g. rank); the last layer's QK channels give the readout's score term by
    the key's label; units at the readout (last-layer OV and MLP) are grouped by the network's
    answer ans_groups [B]."""
    run = interpret(lst, x)
    n, last = cfg.seq_len, lst.n_layers - 1

    def by_tok(t):  # [B, n]
        return [t[tok_groups == g].mean().item() if (tok_groups == g).any() else float("nan") for g in range(n_tok)]

    def by_ans(t):  # [B]
        return [t[ans_groups == g].mean().item() if (ans_groups == g).any() else float("nan") for g in range(n_ans)]

    prof = {}
    for li in range(lst.n_layers):
        k = run.layers[li]["k"]
        for h in range(lst.heads):
            for c in range(lst.head_dim):
                qk, ov = f"L{li} QK {h}.{c}", f"L{li} OV {h}.{c}"
                if li == last:
                    prof[qk] = ("tok", by_tok(run.units[qk][:, -1, :n]))
                    prof[ov] = ("ans", by_ans(run.units[ov][:, -1]))
                else:
                    prof[qk] = ("tok", by_tok(k[:, :n, h, c]))
                    prof[ov] = ("tok", by_tok(run.units[ov][:, :n]))
        for u in range(lst.mlp_dim):
            m = run.units[f"L{li} MLP {u}"]
            prof[f"L{li} MLP {u}"] = ("ans", by_ans(m[:, -1])) if li == last else ("tok", by_tok(m[:, :n]))
    return prof


def cycle_reached(x: torch.Tensor) -> torch.Tensor:
    """[N, n] length of the cycle that node i's walk i -> x_i -> ... ends on, minus 1 (0 .. n-1)."""
    N, n = x.shape
    p = torch.arange(n).expand(N, n)
    for _ in range(n):  # after n steps every walk is on its cycle
        p = x.gather(1, p)
    length, q = torch.zeros_like(p), x.gather(1, p)
    for _ in range(n - 1):
        moving = q != p
        length, q = length + moving.long(), torch.where(moving, x.gather(1, q), q)
    return length


@torch.no_grad()
def node_groups(lst: Listing, cfg: ModelConfig, x: torch.Tensor):
    """Token groups and answer groups for the node plots: rank (rank tasks) or the length of the
    cycle a node's walk reaches (longest_cycle) at the value tokens; the network's answer at the
    readout (or its decile, for median)."""
    y = _last(interpret(lst, x).logits, lst)
    if cfg.task == "longest_cycle":
        tok, n_tok, tok_label = cycle_reached(x), cfg.seq_len, "cycle reached (length − 1)"
    else:
        tok, n_tok, tok_label = x.argsort(-1, descending=True).argsort(-1), cfg.seq_len, "rank (largest first)"
    if cfg.task_type == "scalar":
        q = torch.quantile(y[:, 0], torch.linspace(0, 1, 11, dtype=y.dtype)[1:-1])
        ans, n_ans, ans_label = torch.bucketize(y[:, 0], q), 10, "output decile"
    else:
        ans, n_ans, ans_label = y.argmax(-1), cfg.output_size, "network answer"
    return tok, n_tok, tok_label, ans, n_ans, ans_label


@torch.no_grad()
def circuit_report(lst: Listing, cfg: ModelConfig, *, n_samples: int = 8192, keep: float = 0.97, seed: int = 0) -> dict:
    """`unit_graph` plus what the diagram draws inside each node."""
    x, _ = sample_batch(cfg.task, cfg.seq_len, n_samples, generator=step_generator(seed + 515_151, 0), input_range=cfg.input_range)
    g = unit_graph(lst, cfg, x=x, keep=keep)
    tok, nt, tl, ans, na, al = node_groups(lst, cfg, x)
    g["profiles"] = unit_profiles(lst, cfg, x, tok, nt, ans, na)
    if cfg.input_type != "discrete":
        g["profiles"]["x"] = ("tok", [x[tok == r].mean().item() for r in range(nt)])
    g["tok_label"], g["ans_label"] = tl, al
    g["readout"] = readout_report(lst, cfg, x, tok, nt)
    return g


@torch.no_grad()
def readout_report(lst: Listing, cfg: ModelConfig, x: torch.Tensor, tok: torch.Tensor, n_tok: int) -> dict:
    """How the readout selects, and what a token's layer-0 attention to itself does.

    pointer: the readout's attention on the answer's token and how often its most-attended token is
    the answer (discrete answers that name a position). self: the share of answers that change when
    layer 0 may not attend from a token to itself."""
    run = interpret(lst, x)
    n, T = cfg.seq_len, cfg.seq_len
    scalar = cfg.task_type == "scalar"
    ref = run.logits[..., 0] if scalar else run.logits.argmax(-1)

    def changed(block):
        lg = interpret(lst, x, block=block).logits
        if scalar:
            return ((lg[..., 0] - ref).pow(2).mean().sqrt() / ref.std()).item()
        return (lg.argmax(-1) != ref).float().mean().item()

    out: dict = {"change_metric": "RMSE / sd" if scalar else "answers changed"}
    if cfg.task in POSITION_TASKS:
        A = run.layers[-1]["A"][:, :, -1, :n].mean(1)  # readout's attention over value tokens, heads averaged
        last = _last(ref, lst)
        out["pointer"] = {"attention_on_answer": A.gather(1, last[:, None]).mean().item(),
                          "answer_is_most_attended": (A.argmax(-1) == last).float().mean().item()}
    eye = torch.zeros(T, T, dtype=torch.bool)
    eye[torch.arange(n), torch.arange(n)] = True
    out["self"] = {"block_l0_changed": changed({0: eye})}
    return out
