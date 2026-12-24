"""Unit-level circuit graphs for bTGA, Hybrid (bGDN + bTGA), and bGDN, traced on etaoin listings.

Nodes are the model's privileged units: separate K and Q neurons (linked per head by the bilinear
routing matrix B_h), per-head bGDN recurrence controls (ALPHA decay and BETA update rate), gated
OV units, and SwiGLU MLP units, with the input embeddings as sources and the answer as the sink.
Every unit reads a linear function of an RMS-normed residual (through a causal depthwise conv on
bGDN q/k/v), and the residual is a sum of upstream writes, so each read can be patched one writer
at a time via `asm.interpret`.

The circuit is found by greedy mean ablation: a unit's activation is replaced by its batch mean at
each position. Starting from the least important unit, units are dropped while the network's
answers survive (agreement, or for scalar tasks 1 - RMSE/sd, at least `keep`). Causal edges inside
the circuit come in three kinds matching the `k -> q -> ov -> mlp` dataflow:

1. Residual read edges (`k`, `q`, `a`, `b`, `v`, `gate`, `up`, `output`): path-patching one
   upstream writer's write into one read side of a target unit.
2. Bilinear `K -> Q` edges (`side="B"`): zeroing the single entry `B_h[i, j]` connecting kept
   `L{l} K {h}.{j}` to kept `L{l} Q {h}.{i}` inside head `h`.
3. Intra-head routing edges (`side="route"`): patching a single OV unit `L{l} OV {h}.{c}` to see
   head `h`'s routed output with one kept `Q`, `ALPHA`, or `BETA` unit (or an unrouted bGDN `K`
   unit) mean-ablated.
"""

from __future__ import annotations

import torch

from .asm import Listing, interpret, unit_means
from .models import ModelConfig
from .tasks import sample_batch, step_generator


def unit_kind(name: str) -> tuple[str, int]:
    """("k" | "q" | "alpha" | "beta" | "ov" | "mlp", layer) for a unit name; ("out", -1) for "output"."""
    if name == "output":
        return "out", -1
    layer, kind = name.split()[:2]
    return kind.lower(), int(layer[1:])


def unit_head(name: str) -> int | None:
    """Head index for K/Q/OV/ALPHA/BETA units, or None for MLP/embeddings/output."""
    kind, _ = unit_kind(name)
    if kind in ("k", "q", "ov"):
        return int(name.split()[2].split(".")[0])
    if kind in ("alpha", "beta"):
        return int(name.split()[2])
    return None


def unit_key(name: str, dh: int) -> list:
    """The JSON key of a unit: ["k"|"q", l, h, c], ["alpha"|"beta", l, h], ["ov", l, h*dh+c], ["mlp", l, u]."""
    kind, layer = unit_kind(name)
    idx = name.split()[2]
    if kind == "mlp":
        return ["mlp", layer, int(idx)]
    if kind in ("alpha", "beta"):
        return [kind, layer, int(idx)]
    h, c = map(int, idx.split("."))
    if kind in ("k", "q"):
        return [kind, layer, h, c]
    return ["ov", layer, h * dh + c]


POSITION_TASKS = ("2nd_argmax", "argmax", "argmedian", "argoutlier")
SIDES = {
    "k": ("k",),
    "q": ("q",),
    "alpha": ("a",),
    "beta": ("b",),
    "ov": ("v", "gate"),
    "mlp": ("gate", "up"),
    "out": ("output",),
}


@torch.no_grad()
def unit_graph(
    lst: Listing,
    cfg: ModelConfig,
    *,
    n_samples: int = 8192,
    seed: int = 0,
    keep: float = 0.97,
    min_edge: float = 0.01,
    x: torch.Tensor | None = None,
) -> dict:
    """The circuit (units kept by greedy mean ablation), each kept unit's importance inside it, and
    its causal edges (drops >= min_edge): residual read patches, K -> Q bilinear wires, and
    Q/ALPHA/BETA -> OV routing edges."""
    if x is None:
        x, _ = sample_batch(
            cfg.task,
            cfg.seq_len,
            n_samples,
            generator=step_generator(seed + 515_151, 0),
            input_range=cfg.input_range,
        )
    run = interpret(lst, x)
    scalar = cfg.task_type == "scalar"
    ref = run.logits[..., 0] if scalar else run.logits.argmax(-1)
    means = unit_means(run)
    dh = lst.head_dim

    def judge(logits):
        if scalar:
            return 1.0 - ((logits[..., 0] - ref).pow(2).mean().sqrt() / ref.std()).item()
        return (logits.argmax(-1) == ref).float().mean().item()

    def ablated(units, base, **kw):
        return interpret(lst, x, ablate={u: means[u] for u in units}, base=base, **kw)

    solo = {u: 1.0 - judge(ablated([u], run).logits) for u in means}
    dropped: list[str] = []
    crun = run
    for _ in range(3):
        before = len(dropped)
        for u in sorted((u for u in means if u not in dropped), key=lambda u: solo[u]):
            trial = ablated([*dropped, u], crun)
            if judge(trial.logits) >= keep:
                dropped.append(u)
                crun = trial
        if len(dropped) == before:
            break
    kept = [u for u in means if u not in dropped]
    kept_set = set(kept)
    circuit = judge(crun.logits)
    wmeans = {s: w.mean(0) for s, w in crun.writes.items()}
    if "pos" in wmeans:
        n = cfg.seq_len
        wmeans["pos"] = wmeans["pos"].clone()
        wmeans["pos"][:n] = wmeans["pos"][:n].mean(0)
    inside = {u: circuit - judge(ablated([*dropped, u], crun).logits) for u in kept}

    def upstream(target: str) -> list[str]:
        """Residual writers that can feed a read of `target`."""
        kind, layer = unit_kind(target)
        out = [s for s in ("x", "token", "pos") if s in crun.writes]
        for u in kept:
            k, lu = unit_kind(u)
            if k in ("ov", "mlp") and (kind == "out" or lu < layer or (kind == "mlp" and lu == layer and k == "ov")):
                out.append(u)
        return out

    edges: list[dict] = []

    # 1. Residual read path-patching edges (sources & earlier OV/MLP -> target read side).
    for target in [*kept, "output"]:
        for side in SIDES[unit_kind(target)[0]]:
            read = ("output", "read") if target == "output" else (target, side)
            for s in upstream(target):
                lg = ablated(dropped, crun, patch={read: {s: wmeans[s]}}).logits
                drop = circuit - judge(lg)
                if drop >= min_edge:
                    edges.append({"source": s, "target": target, "side": side, "drop": drop})

    # 2. Intra-head bilinear K -> Q edges (cutting B_h[i, j]) and routing Q/ALPHA/BETA -> OV edges.
    for l, ly in enumerate(lst.layers):
        for h in range(lst.heads):
            k_kept = [c for c in range(dh) if f"L{l} K {h}.{c}" in kept_set]
            q_kept = [c for c in range(dh) if f"L{l} Q {h}.{c}" in kept_set]
            ov_kept = [c for c in range(dh) if f"L{l} OV {h}.{c}" in kept_set]

            # K h.j -> Q h.i through B_h[i, j]
            k_has_q_edge: set[int] = set()
            for j in k_kept:
                k_name = f"L{l} K {h}.{j}"
                for i in q_kept:
                    b_val = float(ly.B[h, i, j])
                    if b_val == 0.0:
                        continue
                    lg = ablated(dropped, crun, patch_B={(l, h, i, j): 0.0}).logits
                    drop = circuit - judge(lg)
                    if drop >= min_edge:
                        edges.append({
                            "source": k_name,
                            "target": f"L{l} Q {h}.{i}",
                            "side": "B",
                            "drop": drop,
                            "weight": b_val,
                        })
                        k_has_q_edge.add(j)

            if not ov_kept:
                continue

            # Q h.i -> OV h.c, bGDN ALPHA/BETA -> OV h.c, and any kept K h.j with no K->Q edge
            # (e.g. key-only bTGA heads where constant Q was dropped, or bGDN state-erasure keys).
            route_sources = [f"L{l} Q {h}.{i}" for i in q_kept]
            if ly.mixer == "bgdn":
                for ctrl in (f"L{l} ALPHA {h}", f"L{l} BETA {h}"):
                    if ctrl in kept_set:
                        route_sources.append(ctrl)
            for j in k_kept:
                if j not in k_has_q_edge:
                    route_sources.append(f"L{l} K {h}.{j}")

            for src in route_sources:
                src_run = ablated([*dropped, src], crun)
                o_abl = src_run.layers[l]["o"][:, :, h, :]
                for c in ov_kept:
                    lg = ablated(dropped, crun, patch_route={(l, h, c): o_abl[:, :, c]}).logits
                    drop = circuit - judge(lg)
                    if drop >= min_edge:
                        edges.append({
                            "source": src,
                            "target": f"L{l} OV {h}.{c}",
                            "side": "route",
                            "drop": drop,
                        })

    return {
        "task": cfg.task,
        "arch": cfg.arch,
        "mixers": [ly.mixer for ly in lst.layers],
        "seq_len": cfg.seq_len,
        "n_samples": len(x),
        "metric": "1 - RMSE/sd" if scalar else "agreement",
        "keep": keep,
        "n_units": len(means),
        "circuit_agree": circuit,
        "nodes": [{"key": unit_key(u, dh), "name": u, "solo": solo[u], "inside": inside[u]} for u in kept],
        "dropped_solo_max": max((solo[u] for u in dropped), default=0.0),
        "edges": edges,
    }


def _last(t: torch.Tensor, lst: Listing) -> torch.Tensor:
    return t[:, -1] if lst.readout == "all" else t


@torch.no_grad()
def unit_profiles(
    lst: Listing,
    cfg: ModelConfig,
    x: torch.Tensor,
    tok_groups: torch.Tensor,
    n_tok: int,
    ans_groups: torch.Tensor,
    n_ans: int,
) -> dict:
    """Mean activation of every unit by group, for drawing inside nodes."""
    run = interpret(lst, x)
    n, last = cfg.seq_len, lst.n_layers - 1

    def by_tok(t):  # [B, n]
        return [t[tok_groups == g].mean().item() if (tok_groups == g).any() else float("nan") for g in range(n_tok)]

    def by_ans(t):  # [B]
        return [t[ans_groups == g].mean().item() if (ans_groups == g).any() else float("nan") for g in range(n_ans)]

    prof: dict[str, tuple[str, list[float]]] = {}
    for li, ly in enumerate(lst.layers):
        for h in range(lst.heads):
            if ly.mixer == "bgdn":
                for ctrl in (f"L{li} ALPHA {h}", f"L{li} BETA {h}"):
                    prof[ctrl] = ("tok", by_tok(run.units[ctrl][:, :n]))
            for c in range(lst.head_dim):
                k_name = f"L{li} K {h}.{c}"
                q_name = f"L{li} Q {h}.{c}"
                ov_name = f"L{li} OV {h}.{c}"
                prof[k_name] = ("tok", by_tok(run.units[k_name][:, :n]))
                if li == last and lst.readout == "last":
                    prof[q_name] = ("ans", by_ans(run.units[q_name][:, -1]))
                else:
                    prof[q_name] = ("tok", by_tok(run.units[q_name][:, :n]))
                if li == last:
                    prof[ov_name] = ("ans", by_ans(run.units[ov_name][:, -1]))
                else:
                    prof[ov_name] = ("tok", by_tok(run.units[ov_name][:, :n]))
        for u in range(lst.mlp_dim):
            m = run.units[f"L{li} MLP {u}"]
            prof[f"L{li} MLP {u}"] = ("ans", by_ans(m[:, -1])) if li == last else ("tok", by_tok(m[:, :n]))
    return prof


def cycle_reached(x: torch.Tensor) -> torch.Tensor:
    """[N, n] length of the cycle that node i's walk i -> x_i -> ... ends on, minus 1 (0 .. n-1)."""
    N, n = x.shape
    p = torch.arange(n).expand(N, n)
    for _ in range(n):
        p = x.gather(1, p)
    length, q = torch.zeros_like(p), x.gather(1, p)
    for _ in range(n - 1):
        moving = q != p
        length, q = length + moving.long(), torch.where(moving, x.gather(1, q), q)
    return length


@torch.no_grad()
def node_groups(lst: Listing, cfg: ModelConfig, x: torch.Tensor):
    """Token groups and answer groups for the node plots."""
    y = _last(interpret(lst, x).logits, lst)
    if cfg.task == "longest_cycle":
        tok, n_tok, tok_label = cycle_reached(x), cfg.seq_len, "cycle reached (length − 1)"
    elif cfg.input_type == "discrete":
        v = cfg.input_range or cfg.seq_len
        tok, n_tok, tok_label = x, v, "input token"
    else:
        tok, n_tok, tok_label = x.argsort(-1, descending=True).argsort(-1), cfg.seq_len, "rank (largest first)"
    if cfg.task_type == "scalar":
        q = torch.quantile(y[:, 0], torch.linspace(0, 1, 11, dtype=y.dtype)[1:-1])
        ans, n_ans, ans_label = torch.bucketize(y[:, 0], q), 10, "output decile"
    else:
        ans, n_ans, ans_label = y.argmax(-1), cfg.output_size, "network answer"
    return tok, n_tok, tok_label, ans, n_ans, ans_label


@torch.no_grad()
def circuit_report(
    lst: Listing,
    cfg: ModelConfig,
    *,
    n_samples: int = 8192,
    keep: float = 0.97,
    seed: int = 0,
) -> dict:
    """`unit_graph` plus what the diagram draws inside each node."""
    x, _ = sample_batch(
        cfg.task,
        cfg.seq_len,
        n_samples,
        generator=step_generator(seed + 515_151, 0),
        input_range=cfg.input_range,
    )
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
    """How the readout selects (when last layer is bTGA), and what L0 self-attention does (when L0 is bTGA)."""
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
    if cfg.task in POSITION_TASKS and run.layers[-1]["A"] is not None:
        A = run.layers[-1]["A"][:, :, -1, :n].mean(1)
        last = _last(ref, lst)
        out["pointer"] = {
            "attention_on_answer": A.gather(1, last[:, None]).mean().item(),
            "answer_is_most_attended": (A.argmax(-1) == last).float().mean().item(),
        }
    if lst.layers[0].mixer == "btga":
        eye = torch.zeros(T, T, dtype=torch.bool)
        eye[torch.arange(n), torch.arange(n)] = True
        out["self"] = {"block_l0_changed": changed({0: eye})}
    return out
