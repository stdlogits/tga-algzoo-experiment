"""Figures for docs/findings.md (needs matplotlib: `uv pip install -e .[figures]`).

`tga-algzoo figures` redraws them into docs/figures from the summaries in data/summary and the
local checkpoints in runs/. Colors follow one fixed categorical order, a single-hue ramp for
ordered steps, and a blue-gray-red diverging map for signed scores.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

INK, INK2, GRID, FILL = "#191919", "#666666", "#e6e6e6", "#f2f2f2"
CAT = ["#257de0", "#f47230", "#00b894"]
RAMP = ["#cce3fd", "#7fb4f2", "#338ced", "#1a5fb4", "#0e3d7e"]


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "axes.titlesize": 10, "axes.titlecolor": INK, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 150, "savefig.facecolor": "white",
    })
    return plt


def _summary(run: str) -> dict:
    """A run's decompile summary: data/summary/zoo/ for twin seeds, data/summary/decompile_<run>.json otherwise."""
    p = Path(f"data/summary/zoo/{run}.json")
    return json.loads((p if p.exists() else Path(f"data/summary/decompile_{run}.json")).read_text())


def _load(run: str):
    from .train import load_checkpoint

    model, cfg, _ = load_checkpoint(f"runs/{run}/checkpoint.pt", device="cpu")
    return model.eval(), cfg


# ---------------------------------------------------------------- the decompile ladder (section 4)
def fig_ladder(out: Path) -> None:
    plt = _plt()
    from matplotlib.patches import FancyBboxPatch

    r = _summary("2nd10_tga_d4_m8")
    steps = [
        ("network", "2-layer TGA, 464 parameters", f"accuracy {r['network_acc']:.2%}"),
        ("1. layer 0 is position-free", "value tokens' q, k, v and gate averaged over positions; the readout keeps its own",
         f"agrees {r['position_free_l0']['agree']:.2%}"),
        ("2. one context number per token", "layer 0 writes along one direction per value: state (x, pos, c)",
         f"agrees {r['state_readout']['agree']:.2%}"),
        ("3. a pointer", "answer = argmax of one readout head's score over the states",
         f"agrees {r['pointer']['agree']:.2%}"),
        ("4. a ridge", f"z = c − ({r['ridge']['alpha']:.2f} x {'−' if r['ridge']['beta'] < 0 else '+'} {abs(r['ridge']['beta']):.2f});  answer = argmin |z|",
         f"agrees {r['ridge']['agree']:.2%}  (accuracy {r['ridge']['acc']:.2%})"),
        ("5. a closed form in nine numbers", "z_i = Σ_j w(x_j − x_i) ψ(x_j − x_i) / Σ_j w(x_j − x_i)",
         f"agrees {r['closed_form']['agree']:.2%}  (accuracy {r['closed_form']['acc']:.2%})"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(steps) * 1.1)
    ax.axis("off")
    for k, (title, body, num) in enumerate(steps):
        y = (len(steps) - 1 - k) * 1.1 + 0.1
        ax.add_patch(FancyBboxPatch((0.2, y), 9.6, 0.82, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=FILL if k else "#e8f1fc", ec="none"))
        ax.text(0.45, y + 0.56, title, fontsize=10.5, color=INK, weight="bold", va="center")
        ax.text(0.45, y + 0.25, body, fontsize=8.5, color=INK2, va="center")
        ax.text(9.55, y + 0.56, num, fontsize=9, color=CAT[0], va="center", ha="right")
        if k:
            ax.annotate("", (5, y + 0.82), (5, y + 0.82 + 0.28 - 0.02),
                        arrowprops=dict(arrowstyle="-|>", color="#9a9a9a", lw=1.2, shrinkA=0, shrinkB=0))
    ax.set_title("Decompiling 2nd10_tga_d4_m8: each step replaces the network with something simpler,\n"
                 "checked against the network's own answers on 200,000 random inputs", fontsize=9.5, color=INK, loc="left")
    fig.savefig(out / "decompile_ladder.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- the d4 program on one page (section 4)
@torch.no_grad()
def fig_d4(out: Path) -> None:
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    from .decompile import Decompiler, _ranks, closed_form_z

    div = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#338ced", "#cce3fd", "#efefef", "#f9c4c4", "#ec4647", "#8f1d1e"])
    seeds = ["2nd10_tga_d4_m8", "2nd10_tga_d4_m8_s1", "2nd10_tga_d4_m8_s2"]
    reps = {s: _summary(s) for s in seeds}
    model, cfg = _load(seeds[0])
    D = Decompiler(model, cfg, n_fit=100_000)
    n = cfg.seq_len
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.6), constrained_layout=True)

    x = torch.randn(40_000, n, generator=torch.Generator().manual_seed(80))
    c = D.contexts(x)[0][..., 0]
    gx, gc = torch.linspace(-2.5, 3.5, 161), torch.linspace(float(c.min()), float(c.max()), 161)
    X, C = torch.meshgrid(gx, gc, indexing="ij")
    xs, cs = X.reshape(-1), C.reshape(-1, 1)
    b = torch.bucketize(xs, D.edges)
    S = torch.stack([D.scores(D.resid(xs, cs, b, pos=torch.full_like(b, p)))[:, 0] for p in range(n - 1)]).mean(0).view(161, 161)
    rank = _ranks(x)
    im = ax[0].contourf(gx, gc, S.T, levels=30, cmap=div, norm=TwoSlopeNorm(0, -12, 20), alpha=0.55)
    sel = rank >= 3
    ax[0].scatter(x[sel][:2500], c[sel][:2500], s=2, color="#8a8a8a", alpha=0.35, lw=0, label="r3 … r9")
    for r_, col in zip(range(3), CAT):
        m = rank == r_
        ax[0].scatter(x[m][:1200], c[m][:1200], s=3, color=col, alpha=0.8, lw=0, label=f"r{r_}")
    rd = reps[seeds[0]]["ridge"]
    ax[0].plot(gx, rd["alpha"] * gx + rd["beta"], color=INK, lw=1.2, ls="--")
    ax[0].text(-0.45, rd["alpha"] * -0.75 + rd["beta"], "ridge z = 0  ", color=INK, fontsize=8, ha="right")
    ax[0].set_xlim(-2.5, 3.5)
    ax[0].set_ylim(float(gc[0]), float(gc[-1]))
    ax[0].set_xlabel("token value x")
    ax[0].set_ylabel("context c (layer-0 write)")
    ax[0].set_title("(a) readout score over a token's state (seed 0)")
    ax[0].legend(markerscale=4, loc="upper left", fontsize=8)
    fig.colorbar(im, ax=ax[0], shrink=0.75, label="pointer score, mean over positions")

    d = np.linspace(-2.5, 2.5, 401)
    for s, col in zip(seeds, CAT):
        p = reps[s]["closed_form"]["params"]
        lab = f"seed {s[-1] if s.endswith(('_s1', '_s2')) else 0}"
        ax[1].plot(d, p["A"] * np.tanh(d / p["tau"]) + p["B"] * d + p["C"], color=col, lw=2, label=f"{lab}: vote ψ(d)")
        ax[1].plot(d, p["kappa"] * np.exp(-(d - p["mu"]) ** 2 / (2 * p["sig"] ** 2)), color=col, lw=1.2, ls=":", label=f"{lab}: log weight")
    ax[1].axvline(0, color=GRID, lw=1, zorder=0)
    ax[1].axhline(0, color=GRID, lw=1, zorder=0)
    ax[1].set_xlabel("gap d = x_j − x_i  (other token minus this token)")
    ax[1].set_title("(b) the closed form: weight and vote by gap")
    ax[1].legend(fontsize=7, loc="upper left")

    for k, (s, col) in enumerate(zip(seeds, CAT)):
        m_, s_ = np.array(reps[s]["ridge"]["z_by_rank_mean"]), np.array(reps[s]["ridge"]["z_by_rank_sd"])
        ax[2].errorbar(np.arange(n) + (k - 1) * 0.15, m_, yerr=s_, fmt="o", ms=4, color=col, lw=1, capsize=0,
                       label=f"seed {s[-1] if s.endswith(('_s1', '_s2')) else 0}")
    ax[2].axhline(0, color=INK, lw=1, ls="--")
    ax[2].text(6.3, 0.08, "ridge: the answer is the token nearest", fontsize=8, color=INK)
    ax[2].set_xticks(range(n), [f"r{i}" for i in range(n)])
    ax[2].set_xlabel("token's rank (r0 = largest)")
    ax[2].set_ylabel("z  (mean ± sd)")
    ax[2].set_title("(c) z is a soft count of larger values; r1 sits on the ridge")
    ax[2].legend(fontsize=8, loc="upper left")

    x2 = torch.randn(150_000, n, generator=torch.Generator().manual_seed(81))
    o2 = x2.argsort(-1, descending=True)
    tgt = o2[:, 1]
    ref = model(x2).argmax(-1)
    c2, b2 = D.contexts(x2)
    s_avg = torch.stack([D.scores(D.resid(x2, c2, b2, pos=torch.full_like(b2, p)))[..., 0] for p in range(n - 1)]).mean(0)
    pc = {k: torch.tensor(v) for k, v in reps[seeds[0]]["closed_form"]["params"].items()}
    zc = torch.cat([closed_form_z(xb, pc) for xb in x2.split(50_000)])
    xs2 = x2.gather(1, o2)
    gmin = torch.minimum(xs2[:, 0] - xs2[:, 1], xs2[:, 1] - xs2[:, 2])
    edges = np.array([0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64])
    mid = np.sqrt(np.maximum(edges[:-1], 0.005) * edges[1:])
    for name, pred, col, ls in [("network", ref, INK, "-"), ("program, position averaged out", s_avg.argmax(1), CAT[0], "-"),
                                ("closed form", zc.abs().argmin(1), CAT[1], "--")]:
        er = [(pred[(gmin >= a) & (gmin < b_)] != tgt[(gmin >= a) & (gmin < b_)]).float().mean().item() for a, b_ in zip(edges[:-1], edges[1:])]
        ax[3].plot(mid, er, marker="o", ms=4, color=col, lw=2 if ls == "-" else 1.5, ls=ls, label=name)
    ax[3].set_xscale("log")
    ax[3].set_yscale("log")
    ax[3].set_xlabel("smaller gap around r1: min(x_r0 − x_r1, x_r1 − x_r2)")
    ax[3].set_ylabel("error rate")
    ax[3].set_title("(d) errors near ties (seed 0)")
    ax[3].legend(fontsize=8)
    ax[3].grid(True, which="major", color=GRID, lw=0.6)
    fig.savefig(out / "decompile_d4.png")
    plt.close(fig)


# ---------------------------------------------------------------- median: a soft pointer (section 5)
@torch.no_grad()
def fig_median(out: Path) -> None:
    plt = _plt()
    from .decompile import Decompiler, soft_pointer

    odd, even = "zoo_med5_d4_m4_eot", "zoo_med10_d4_m4_eot"
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    for run, col in ((even, CAT[1]), (odd, CAT[0])):  # odd drawn last, on top
        model, cfg = _load(run)
        n, T = cfg.seq_len, cfg.seq_len
        x = torch.randn(20_000, n, generator=torch.Generator().manual_seed(7))
        y, cache = model.forward_with_cache(x)
        head = _summary(run)["pointer"]["head"]
        a = cache.layers[-1].attn_weights[:, head, T - 1, :n].float()
        by_rank = a.gather(1, x.argsort(-1)).mean(0).numpy()
        ax[0].plot(np.arange(n) - (n - 1) / 2, by_rank, marker="o", ms=5, lw=2, color=col, label=f"n = {n}")
        D = Decompiler(model, cfg, n_fit=60_000)
        c, b = D.contexts(x[:5000])
        sp = soft_pointer(x[:5000], D.scores(D.stack(x[:5000], c, b), D.query(x[:5000], c, b))[..., head])
        ax[1].scatter(y[:5000, 0], sp, s=3, lw=0, alpha=0.5 if n % 2 == 0 else 0.9, color=col, label=f"n = {n}")
    ax[0].set_xlabel("rank of the token, centred on the median")
    ax[0].set_ylabel("readout attention (pointer head)")
    ax[0].set_title("(a) odd n points at the median; even n spreads out")
    h_, l_ = ax[0].get_legend_handles_labels()
    ax[0].legend(h_[::-1], l_[::-1])
    lim = (-1.6, 1.6)
    ax[1].plot(lim, lim, color=INK2, lw=1, ls="--")
    ax[1].text(0.9, 1.25, "y = x", color=INK2, fontsize=8)
    ax[1].set_xlim(lim)
    ax[1].set_ylim(lim)
    ax[1].set_xlabel("network output")
    ax[1].set_ylabel("soft pointer: mean value under the pointer's softmax")
    ax[1].set_title("(b) the soft pointer reproduces odd n, not even n")
    h_, l_ = ax[1].get_legend_handles_labels()
    ax[1].legend(h_[::-1], l_[::-1], markerscale=4, loc="upper left")

    runs = [("zoo_med5_d4_m4_eot", "n=5, 320 params"), ("med5_tga_d8_m8_eot", "n=5, 1,152 params"),
            ("zoo_med10_d4_m4_eot", "n=10, 340 params"), ("zoo_med10_d8_m8_eot", "n=10, 1,192 params")]
    steps = [("layer 0 averaged over positions", lambda r: r["position_free_l0"]["rmse_vs_network"]),
             ("readout rebuilt from token states", lambda r: r["pointer"]["state_readout"]["rmse_vs_network"]),
             ("soft pointer", lambda r: r["pointer"]["soft_pointer_readout_query"]["rmse_vs_network"])]
    for i, (run, lab) in enumerate(runs):
        r = _summary(run)
        for j, (name, f) in enumerate(steps):
            ax[2].barh(i + (j - 1) * 0.26, f(r), height=0.24, color=RAMP[1 + j], label=name if i == 0 else None)
        ax[2].plot([r["network_rmse"]] * 2, [i - 0.42, i + 0.42], color=INK, lw=2, label="network's own error" if i == 0 else None)
    ax[2].set_xscale("log")
    ax[2].set_yticks(range(len(runs)), [l for _, l in runs])
    ax[2].invert_yaxis()
    ax[2].set_xlabel("RMSE against the network (log)")
    ax[2].set_title("(c) how far each stand-in drifts (EOT twins)")
    ax[2].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=2)
    fig.savefig(out / "median_soft_pointer.png")
    plt.close(fig)


# ---------------------------------------------------------------- longest_cycle: layer 0's state (section 5)
def fig_cycles(out: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.35]}, constrained_layout=True)
    # (a) a functional graph and what node i knows after layer 0
    f = [1, 2, 3, 0, 0, 4]  # 0 -> 1 -> 2 -> 3 -> 0, node 4 feeds 0, node 5 feeds 4
    pos = {0: (0.0, 1.0), 1: (1.0, 0.0), 2: (0.0, -1.0), 3: (-1.0, 0.0), 4: (0.0, 2.3), 5: (-1.6, 2.3)}
    role = {0: ("i", INK), 1: ("f(i)", CAT[0]), 2: ("f(f(i))", CAT[0]), 3: ("predecessor", CAT[1]), 4: ("predecessor", CAT[1]),
            5: ("", "#b5b5b5")}
    for j, t in enumerate(f):
        (x0, y0), (x1, y1) = pos[j], pos[t]
        ax[0].annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#9a9a9a", lw=1.4, shrinkA=15, shrinkB=15,
                                                              connectionstyle="arc3,rad=-0.25" if j < 4 else "arc3,rad=0"))
    offs = {0: (0.42, 0.0, "left"), 1: (0.0, -0.42, "center"), 2: (0.0, -0.42, "center"), 3: (-0.42, 0.0, "right"),
            4: (0.42, 0.0, "left")}
    for k, (x0, y0) in pos.items():
        lab, col = role[k]
        ax[0].scatter([x0], [y0], s=900, color=col, zorder=3, edgecolors="white", linewidths=2)
        ax[0].text(x0, y0, str(k), color="white", ha="center", va="center", fontsize=11, weight="bold", zorder=4)
        if lab:
            dx, dy, ha = offs[k]
            ax[0].text(x0 + dx, y0 + dy, lab, color=col, ha=ha, va="center" if dy == 0 else "top", fontsize=9)
    ax[0].text(-2.3, -1.75, "forward-lookup head: reads f(f(i)) through f(i)\ninverse-lookup head: reads which nodes point at i",
               fontsize=9, color=INK, va="top")
    ax[0].set_xlim(-2.4, 2.2)
    ax[0].set_ylim(-2.5, 2.8)
    ax[0].set_aspect("equal")
    ax[0].axis("off")
    ax[0].set_title("(a) after layer 0, node i knows two steps forward and one step back", loc="left")
    # (b) agreement of symbolic states
    runs = ["zoo_lc4_d4_m0", "zoo_lc5_d4_m0", "zoo_lc6_d6_m0", "zoo_lc6_d6_m0_eot",
            "lc5_d16_l2_h2_m32", "lc6_d8_l2_h2_m16", "lc6_d16_l2_h2_m32", "lc6_d32_l2_h4_m64"]
    sets = [("i+f", "(i, f(i))"), ("i+f+f2", "+ f(f(i))"), ("i+f+f2+indeg", "+ f(f(i)), in-degree"), ("i+f+f2+preds", "+ f(f(i)), predecessor set")]
    ys = [i + (0.8 if i >= 4 else 0.0) for i in range(len(runs))]
    for i, (run, y) in enumerate(zip(runs, ys)):
        r = _summary(run)
        ag = {"+".join(s["features"]): s["agree"] for s in r["feature_states"]}
        for j, (key, lab) in enumerate(sets):
            ax[1].barh(y + (j - 1.5) * 0.2, ag[key], height=0.18, color=RAMP[1 + j], label=lab if i == 0 else None)
        params = json.loads(Path(f"runs/{run}/config.json").read_text())["n_params"] if Path(f"runs/{run}/config.json").exists() else None
        ax[1].text(1.005, y, f"acc {r['network_acc']:.3f}", va="center", fontsize=8, color=INK2)
        runs[i] = f"n={r['seq_len']}, {params:,} params" if params else run
    ax[1].text(0.205, -0.5, "AlgZoo-sized twins", fontsize=8.5, color=INK2, va="bottom")
    ax[1].text(0.205, 4.3, "models exact on every input", fontsize=8.5, color=INK2, va="bottom")
    ax[1].set_yticks(ys, runs)
    ax[1].set_ylim(-0.75, ys[-1] + 0.5)
    ax[1].invert_yaxis()
    ax[1].set_xlim(0.2, 1.0)
    ax[1].set_xlabel("agreement with the network on every input, after replacing each node's layer-0 state by its feature-class mean")
    ax[1].set_title("(b) which one-hop features carry the network's answer", loc="left")
    ax[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, title="node state kept", title_fontsize=8)
    fig.savefig(out / "cycles_layer0_state.png")
    plt.close(fig)


def fig_cycles_readout(out: Path) -> None:
    plt = _plt()
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.15, 1]}, constrained_layout=True)
    a = ax[0]
    a.set_xlim(0, 11)
    a.set_ylim(0.6, 6)
    a.axis("off")

    def box(x, y, w, h, title, body, fc=FILL):
        a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec="none"))
        a.text(x + 0.18, y + h - 0.3, title, fontsize=9.5, weight="bold", color=INK, va="center")
        a.text(x + 0.18, y + h - 0.68, body, fontsize=8, color=INK2, va="top", linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        a.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#9a9a9a", lw=1.2, shrinkA=2, shrinkB=2))

    box(0.05, 3.6, 3.5, 2.2, "each node, after layer 0", "(i, f(i), f(f(i)), predecessors)\n\nlocal cycle class:\n1 if f(i) = i, 2 if f(f(i)) = i,\n3 if f(f(i)) is a predecessor", fc="#e8f1fc")
    box(4.05, 3.6, 3.5, 2.2, "layer 1, readout token", "constant query, broad attention:\na bag of node states\n\nshort cycles: counts of each class", fc=FILL)
    box(8.05, 3.6, 2.9, 2.2, "answer", "largest class seen\n(the local rule; exact\nwhen the longest cycle\nis ≤ 3)", fc=FILL)
    box(4.05, 0.7, 3.5, 2.3, "readout MLP", "long cycles (≥ 4) from which\nnodes point where; linearly\nreadable only after the MLP\n(not decompiled)", fc="#fbeee6")
    box(8.05, 0.7, 2.9, 2.3, "answer", "the long cycle's length\nwhen there is one", fc="#fbeee6")
    arrow(3.55, 4.7, 4.05, 4.7)
    arrow(7.55, 4.7, 8.05, 4.7)
    arrow(5.8, 3.6, 5.8, 3.0)
    arrow(7.55, 1.85, 8.05, 1.85)
    a.set_title("(a) the exact models' program for longest_cycle (n = 6)", loc="left")

    runs = ["zoo_lc4_d4_m0", "zoo_lc5_d4_m0", "zoo_lc6_d6_m0", "zoo_lc6_d6_m0_eot",
            "lc5_d16_l2_h2_m32", "lc6_d8_l2_h2_m16", "lc6_d16_l2_h2_m32", "lc6_d32_l2_h4_m64"]
    b = ax[1]
    ys = [i + (0.8 if i >= 4 else 0.0) for i in range(len(runs))]
    labels = []
    marks = [("network accuracy", lambda r: r["network_acc"], INK, "o"),
             ("local rule accuracy", lambda r: r["readout"]["local_rule"]["acc"], "#9a9a9a", "|"),
             ("class bag agreement, longest cycle ≤ 3", lambda r: r["readout"]["cycle_class_bag"]["agree_short"], CAT[0], "o"),
             ("class bag agreement, longest cycle ≥ 4", lambda r: r["readout"]["cycle_class_bag"]["agree_long"], CAT[1], "o")]
    for i, (run, y) in enumerate(zip(runs, ys)):
        r = _summary(run)
        params = json.loads(Path(f"runs/{run}/config.json").read_text())["n_params"] if Path(f"runs/{run}/config.json").exists() else None
        labels.append(f"n={r['seq_len']}, {params:,} params" if params else run)
        b.plot([0, 1], [y, y], color=GRID, lw=0.8, zorder=0)
        for k, (name, fn, col, mk) in enumerate(marks):
            v = fn(r)
            if v is None:
                continue
            b.scatter([v], [y + (k - 1.5) * 0.12], s=110 if mk == "|" else 38, marker=mk, color=col, lw=2 if mk == "|" else 0,
                      zorder=3, label=name if i == 0 else None)
    b.text(0.005, -0.5, "AlgZoo-sized twins", fontsize=8.5, color=INK2, va="bottom")
    b.text(0.005, 4.3, "models exact on every input", fontsize=8.5, color=INK2, va="bottom")
    b.set_yticks(ys, labels)
    b.set_ylim(-0.75, ys[-1] + 0.5)
    b.invert_yaxis()
    b.set_xlim(0, 1.02)
    b.set_xlabel("share of inputs (every input enumerated)")
    b.set_title("(b) how much of each model the class bag and the local rule explain", loc="left")
    b.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    fig.savefig(out / "cycles_layer1_readout.png")
    plt.close(fig)


CIRCUIT_RUNS = ["2nd10_tga_d8_m8_eot", "2nd10_tga_d4_m8", "argmed7_tga_d8_m8_eot", "zoo_med5_d4_m4_eot",
                "zoo_lc6_d6_m0_eot", "lc6_d16_l2_h2_m32"]


def fig_circuits(out: Path) -> None:
    """Circuit diagrams; each graph is traced once into data/summary/circuit_<run>.json."""
    from .unit_graph import circuit_report

    for run in CIRCUIT_RUNS:
        jp = Path(f"data/summary/circuit_{run}.json")
        if jp.exists():
            g = json.loads(jp.read_text())
        else:
            model, cfg = _load(run)
            g = circuit_report(model, cfg)
            jp.write_text(json.dumps(g, indent=1) + "\n")
        draw_circuit(g, out / f"circuit_{run}.png", circuit_title(run, g))


ZOO_CIRCUIT_RUNS = ["zoo_2nd_argmax_n4_d8_h1_m8_s1", "zoo_2nd_argmax_n8_d10_h1_m0_s1", "zoo_median_n3_d2_h1_m2_s0",
                    "zoo_2nd_argmax_n4_d5_h1_m0_s3"]


def fig_zoo_circuits(out: Path) -> None:
    """Circuit diagrams of a few twins, from the graphs `tga-algzoo zoo circuits` traced."""
    for run in ZOO_CIRCUIT_RUNS:
        g = json.loads(Path(f"data/summary/zoo_circuits/{run}.json").read_text())
        draw_circuit(g, out / f"circuit_{run}.png", circuit_title(run, g))


def _readout_rows() -> list[tuple[str, list[tuple[str, str | None]]]]:
    """Rows of the readout gallery: (label, [(panel title, run or None)]) per config, seeds 0-4 across."""
    import re

    levels = {p.stem: json.loads(p.read_text()).get("level", 0) for p in Path("data/summary/zoo").glob("*.json")}
    traced = {p.stem for p in Path("data/summary/zoo_circuits").glob("*.json")}
    cfgs: dict[tuple, dict[int, str]] = {}
    for run in traced:
        m = re.match(r"zoo_(\w+?)_n(\d+)_d(\d+)_h1_m(\d+)_s(\d)", run)
        task, n, d, mm, sd = m.group(1), *map(int, m.group(2, 3, 4, 5))
        if (task == "median" and n == 3) or n >= (4 if task == "2nd_argmax" else 5) and task != "median":
            cfgs.setdefault((task, n, d, mm), {})[sd] = run
    order = {"2nd_argmax": 0, "argmedian": 1, "median": 2}
    rows, med = [], []
    for (task, n, d, mm), seeds in sorted(cfgs.items(), key=lambda kv: (order[kv[0][0]], kv[0][1], kv[0][2], kv[0][3])):
        if task == "median":
            med += [(f"d{d} m{mm} s{sd}", run) for sd, run in sorted(seeds.items())]
            continue
        panels = []
        for sd in range(5):
            run = f"zoo_{task}_n{n}_d{d}_h1_m{mm}_s{sd}"
            panels.append((f"s{sd}", seeds.get(sd)) if sd in seeds else (f"s{sd}: depth {levels.get(run, 0)}", None))
        rows.append((f"{task} n{n}\nd{d} m{mm}", panels))
    if med:
        rows.append(("median n3", med))
    return rows


def fig_zoo_readouts(out: Path) -> None:
    """zoo_readouts.png: the readout's QK channels in every twin traced at depth 4-5, by the key's rank."""
    plt = _plt()
    rows = _readout_rows()
    fig, axes = plt.subplots(len(rows), 5, figsize=(11.5, 1.32 * len(rows) + 0.9), squeeze=False)
    for (label, panels), axr in zip(rows, axes):
        axr[0].annotate(label, (-0.08, 0.5), xycoords="axes fraction", ha="right", va="center", fontsize=8.5, color=INK)
        for ax, (title, run) in zip(axr, panels + [(None, None)] * (5 - len(panels))):
            ax.set_xticks([]), ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if run is None:
                if title:
                    ax.text(0.5, 0.5, title, transform=ax.transAxes, ha="center", va="center", fontsize=7.5, color=INK2)
                continue
            g = json.loads(Path(f"data/summary/zoo_circuits/{run}.json").read_text())
            n, task = g["seq_len"], g["task"]
            target = 1 if task == "2nd_argmax" else (n - 1) // 2
            nodes = sorted((nd for nd in g["nodes"] if nd["name"].startswith("L1 QK") and nd["inside"] >= 0.05),
                           key=lambda nd: -nd["inside"])
            r = np.arange(1, n + 1)
            ax.axvspan(target + 0.5, target + 1.5, color=FILL, lw=0)
            ax.axhline(0, color="#cccccc", lw=0.6)
            for i, nd in enumerate(reversed(nodes)):
                k = len(nodes) - 1 - i
                ax.plot(r, g["profiles"][nd["name"]][1], color=CAT[k] if k < 3 else "#b3b3b3", lw=1.5 if k < 3 else 1.0,
                        marker="o", ms=2.2, zorder=3 + (3 - min(k, 3)))
            ax.set_xlim(0.5, n + 0.5)
            ax.spines["bottom"].set_visible(True)
            ax.set_xticks([1, n], ["1", str(n)], fontsize=6.5)
            ax.tick_params(length=0, pad=1)
            peak = max(abs(v) for nd in nodes for v in g["profiles"][nd["name"]][1])
            ax.text(1.0, 1.0, f"{peak:.0f}" if peak >= 10 else f"{peak:.1f}", transform=ax.transAxes, ha="right", va="top",
                    fontsize=6.5, color=INK2)
            rd = g.get("readout", {})
            bits = [title, f"depth {json.loads(Path(f'data/summary/zoo/{run}.json').read_text())['level']}"]
            if "pointer" in rd:
                bits.append(f"ptr {rd['pointer']['answer_is_most_attended']:.2f}")
            if "eot" in rd:
                e = rd["eot"]["block_l0_changed"]
                bits.append(f"EOT {e:.0%}" if task != "median" else f"EOT {e:.2f}")
            ax.set_title(" · ".join(bits), fontsize=7.2, loc="left", color=INK, pad=2)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    hand = [Line2D([], [], color=CAT[0], lw=1.5, label="most important readout QK channel"),
            Line2D([], [], color=CAT[1], lw=1.5, label="second"), Line2D([], [], color=CAT[2], lw=1.5, label="third"),
            Line2D([], [], color="#b3b3b3", lw=1.0, label="others (≥ 5% each)"), Patch(color=FILL, label="the answer's rank")]
    fig.legend(handles=hand, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Readout score term by the key's rank (1 = largest), every twin traced at depth 4–5; the corner number is the "
                 "largest |term| drawn.\nptr: share of inputs whose most-attended token is the answer.  EOT: answers changed when "
                 "layer 0 may not attend to the readout token (median: RMSE / sd)", x=0.01, ha="left", fontsize=8.5, color=INK)
    fig.subplots_adjust(left=0.115, right=0.99, top=1 - 0.75 / fig.get_figheight(), bottom=0.5 / fig.get_figheight(), hspace=0.55, wspace=0.12)
    fig.savefig(out / "zoo_readouts.png")
    plt.close(fig)


def fig_long(out: Path) -> None:
    """zoo_long.png: the smallest trailing twins trained to the grid's 20.5M sequences and to ARC's 2^30, beside ARC."""
    plt = _plt()
    path = sorted(Path("data/summary").glob("zoo_compare_t*.json"))[-1]
    rows = json.loads(path.read_text())
    cols = 4
    fig, axes = plt.subplots(2, cols, figsize=(13, 6.2), constrained_layout=True)
    axes = axes.ravel()
    for ax, r in zip(axes, rows):
        acc = r["metric"] == "accuracy"
        f = (lambda v: 100 * v) if acc else (lambda v: v)
        (short_L, short), (long_L, long) = sorted(r["by_length"].items(), key=lambda kv: int(kv[0]))
        for color, run in ((CAT[1], short), (CAT[0], long)):
            for sd in run["seeds"].values():
                c = np.array(sd["curve"])[1:]  # drop the step-1 eval: chance level, and the long runs' next eval is 34M sequences on
                ax.plot(c[:, 0], f(c[:, 1]), color=color, lw=0.9, alpha=0.55)
                ax.plot(c[-1, 0], f(sd["metric_value"]), "o", ms=4.5, color=color, mec="white", mew=1)
        if r["arc_metric"] is not None:
            ax.axhline(f(r["arc_metric"]), color=INK2, lw=1.2, ls=(0, (4, 3)))
            ax.annotate(f"ARC {f(r['arc_metric']):.1f}" if acc else f"ARC {r['arc_metric']:.3f}", (0.0, f(r["arc_metric"])),
                        xycoords=("axes fraction", "data"), xytext=(3, 3), textcoords="offset points", ha="left", fontsize=8, color=INK2)
        ax.set_xscale("log")
        if not acc:
            ax.set_yscale("log")
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_title(f"{r['task']}  h{r['hidden']} n{r['seq_len']}\n{r['params']} params; ARC's model {r['arc_params']}", fontsize=9, loc="left")
        ax.set_xlabel("sequences seen")
        ax.set_ylabel("accuracy, %" if acc else "RMSE")
    for ax in axes[len(rows):]:
        ax.axis("off")
    from matplotlib.lines import Line2D

    hand = [Line2D([], [], color=CAT[1], lw=1.2, marker="o", ms=4.5, label="grid: 10,000 steps, 20.5M sequences"),
            Line2D([], [], color=CAT[0], lw=1.2, marker="o", ms=4.5, label="long: 524,288 steps, 2^30 sequences (ARC's count)"),
            Line2D([], [], color=INK2, lw=1.2, ls=(0, (4, 3)), label="ARC's model")]
    axes[-1].legend(handles=hand, loc="center left", fontsize=9,
                    title="one line per seed, evals every 1M (grid) or 34M (long) sequences;\ndot: final score on 200,000 inputs",
                    title_fontsize=8.5)
    fig.suptitle("The smallest trailing AlgZoo twins, trained 52x longer (curves: evals on 16,384 inputs during training; "
                 "the learning rate is constant until the last quarter, then cools to zero)", x=0.01, ha="left", fontsize=10, color=INK)
    fig.savefig(out / "zoo_long.png")
    plt.close(fig)


FIGURES = {"ladder": fig_ladder, "d4": fig_d4, "median": fig_median, "cycles": fig_cycles, "cycles_readout": fig_cycles_readout,
           "circuits": fig_circuits, "long": fig_long, "zoo_circuits": fig_zoo_circuits, "zoo_readouts": fig_zoo_readouts}


def draw(names=None, out: str = "docs/figures") -> list[str]:
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    done = []
    for k, fn in FIGURES.items():
        if names is None or k in names:
            fn(o)
            done.append(k)
    return done


# ---------------------------------------------------------------- the AlgZoo twins (model card)
LEVEL_COLORS = ["#efefef"] + RAMP  # depth 0 (network only) .. 5 (closed form)


def _grid(ax, rows: list[dict], task: str, value, text, cmap=None, norm=None, colors=None, strip=None):
    from .zoo import FAMILIES

    hid, seq = FAMILIES[task]["hidden"][::-1], FAMILIES[task]["seq"]
    by = {(r["arc_hidden_size"], r["seq_len"]): r for r in rows if r["task"] == task}
    for i, h in enumerate(hid):
        for j, n in enumerate(seq):
            r = by.get((h, n))
            if r is None:
                ax.add_patch(__import__("matplotlib").patches.Rectangle((j - 0.5, i - 0.5), 1, 1, fc="white", ec=GRID, lw=0.6))
                continue
            v = value(r)
            fc = colors[v] if colors is not None else cmap(norm(v))
            ax.add_patch(__import__("matplotlib").patches.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fc=fc, ec="none"))
            lum = np.dot(__import__("matplotlib").colors.to_rgb(fc), [0.299, 0.587, 0.114])
            sq = strip(r) if strip is not None else []
            ax.text(j, i - (0.1 if sq else 0), text(r), ha="center", va="center", fontsize=6.5,
                    color="white" if lum < 0.5 else INK, linespacing=1.15)
            if sq:  # one square per seed along the bottom, deepest first
                w = 0.88 / len(sq)
                ax.add_patch(__import__("matplotlib").patches.Rectangle((j - 0.46, i + 0.2), 0.92, 0.26, fc="white", ec="none"))
                for q, c in enumerate(sq):
                    ax.add_patch(__import__("matplotlib").patches.Rectangle((j - 0.44 + q * w + 0.01, i + 0.23), w - 0.02, 0.2,
                                                                          fc=c, ec="none"))
            if r["params"] > 1.25 * r["arc_params"]:
                ax.plot([j + 0.2, j + 0.46], [i - 0.46, i - 0.46], color=CAT[1], lw=2.2, solid_capstyle="butt")
    ax.set_xlim(-0.5, len(seq) - 0.5)
    ax.set_ylim(len(hid) - 0.5, -0.5)
    ax.set_xticks(range(len(seq)), seq)
    ax.set_yticks(range(len(hid)), hid)
    ax.set_xlabel("sequence length n")
    ax.set_ylabel("ARC hidden size")
    ax.set_title(task, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def zoo_figures(rows: list[dict], out: Path) -> None:
    """zoo_depth.png (decompile depth per cell) and zoo_vs_arc.png (twin metric beside ARC's)."""
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.patches import Patch

    from .zoo import DEPTHS, FAMILIES

    out.mkdir(parents=True, exist_ok=True)
    widths = [len(FAMILIES[t]["seq"]) + 1.2 for t in FAMILIES]

    def fid(r):
        f = r["fidelity"]
        if f is None:
            return "–"
        return f"{f:.3f}" if r["task"] == "median" else f"{100 * f:.1f}"

    fig, ax = plt.subplots(1, 4, figsize=(17, 5.4), gridspec_kw={"width_ratios": widths}, constrained_layout=True)
    for a, t in zip(ax, FAMILIES):
        _grid(a, rows, t, lambda r: r["level"], fid, colors=LEVEL_COLORS,
              strip=lambda r: [LEVEL_COLORS[lv] for lv in sorted((e["level"] for e in r.get("seeds", [])), reverse=True)])
    hand = [Patch(fc=c, label=f"{i}. {d}") for i, (c, d) in enumerate(zip(LEVEL_COLORS, DEPTHS))]
    hand.append(__import__("matplotlib").lines.Line2D([], [], color=CAT[1], lw=2.2, label="twin has > 1.25× ARC's parameters"))
    fig.legend(handles=hand, loc="outside lower center", ncol=7, fontsize=8, title="deepest decompile step that stays faithful "
               "(cell: the best seed; text: its agreement with the network, %, or for median its RMSE against the network; "
               "squares: every seed's depth, deepest first)", title_fontsize=8.5)
    fig.suptitle("How far each AlgZoo twin decompiles", x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(out / "zoo_depth.png")
    plt.close(fig)

    div = LinearSegmentedColormap.from_list("div", ["#8f1d1e", "#ec4647", "#f9c4c4", "#efefef", "#cce3fd", "#338ced", "#0e3d7e"])

    def gain(r):  # positive: the twin does better than ARC's model
        if r["arc_metric"] is None:
            return 0.0
        if r["metric"] == "rmse":
            return float(np.log10(max(r["arc_metric"], 1e-3) / max(r["metric_value"], 1e-3)) * 20)
        return 100 * (r["metric_value"] - r["arc_metric"])

    def txt(r):
        if r["metric"] == "rmse":
            return f"{r['metric_value']:.3f}\n{r['arc_metric']:.3f}"
        return f"{100 * r['metric_value']:.1f}\n{100 * r['arc_metric']:.1f}"

    fig, ax = plt.subplots(1, 4, figsize=(17, 5.4), gridspec_kw={"width_ratios": widths}, constrained_layout=True)
    norm = TwoSlopeNorm(0, -40, 40)
    for a, t in zip(ax, FAMILIES):
        _grid(a, rows, t, gain, txt, cmap=div, norm=norm)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=div)
    cb = fig.colorbar(sm, ax=ax, location="bottom", shrink=0.4, pad=0.02)
    cb.set_label("twin minus ARC, accuracy points (median: 20 · log10 of ARC's RMSE over the twin's)")
    fig.suptitle("AlgZoo twins beside ARC's models (cell text: twin above, ARC below; accuracy % or RMSE; "
                 "orange tick: twin has > 1.25× ARC's parameters)", x=0.01, ha="left", fontsize=10, color=INK)
    fig.savefig(out / "zoo_vs_arc.png")
    plt.close(fig)


# ---------------------------------------------------------------- unit circuit diagrams
TINT = {"qk": "#e8f1fc", "ov": "#fbeee6", "mlp": "#e3f6f1", "emb": "#f2f2f2", "out": "#e6e6e6"}
SIDE_COLOR = {"k": CAT[0], "v": CAT[0], "q": CAT[1], "gate_attn": CAT[1], "mlp": "#8a8a8a", "output": "#8a8a8a"}


def _side_class(edge: dict) -> str:
    if edge["target"] == "output":
        return "output"
    if " MLP " in edge["target"]:
        return "mlp"
    return "gate_attn" if edge["side"] == "gate" else edge["side"]


EMB_LABEL = {"x": "x (value)", "pos": "pos", "token": "token"}


def draw_circuit(graph: dict, path: Path, title: str, min_edge: float = 0.05, max_edges: int = 50) -> None:
    """Draw a `circuit_report`: units in columns by layer and kind, heads boxed, causal edges."""
    plt = _plt()
    prof, tok_label, ans_label = graph["profiles"], graph["tok_label"], graph["ans_label"]
    from matplotlib.patches import FancyBboxPatch, PathPatch
    from matplotlib.path import Path as MPath

    nodes = {nd["name"]: nd for nd in graph["nodes"]}
    layers = sorted({nd["key"][1] for nd in graph["nodes"]})
    n_layers = max(layers) + 1 if layers else 0
    W, Hn, gap = 1.9, 0.78, 0.22
    cols: list[tuple[str, list]] = []  # (title, [(name, kind, group)])
    emb = [s for s in ("x", "token", "pos") if any(e["source"] == s for e in graph["edges"])]
    cols.append(("embeddings", [(s, "emb", None) for s in emb]))
    for li in range(n_layers):
        att = []
        heads = sorted({nd["key"][2] if nd["key"][0] == "qk" else None for nd in graph["nodes"] if nd["key"][1] == li and nd["key"][0] == "qk"} |
                       {int(nd["name"].split()[-1].split(".")[0]) for nd in graph["nodes"] if nd["key"][1] == li and nd["key"][0] == "ov"})
        for h in heads:
            for kind in ("qk", "ov"):
                for nd in sorted(graph["nodes"], key=lambda d: d["name"]):
                    if nd["key"][1] == li and nd["key"][0] == kind and nd["name"].split()[-1].startswith(f"{h}."):
                        att.append((nd["name"], kind, h))
        cols.append((f"layer {li} attention", att))
        mlp = [(nd["name"], "mlp", None) for nd in sorted(graph["nodes"], key=lambda d: int(d["name"].split()[-1]) if d["key"][0] == "mlp" else 0)
               if nd["key"][1] == li and nd["key"][0] == "mlp"]
        if mlp:
            cols.append((f"layer {li} MLP", mlp))
    cols.append(("answer", [("output", "out", None)]))

    pos: dict[str, tuple[float, float]] = {}
    height = max(len(c[1]) for c in cols) * (Hn + gap) + 0.6 * max(1, n_layers)
    for ci, (_, items) in enumerate(cols):
        x0 = ci * (W + 1.5)
        extra = sum(1 for a, b in zip(items, items[1:]) if a[2] != b[2] or a[1] != b[1]) * 0.25
        total = len(items) * (Hn + gap) + extra
        y = (height + total) / 2
        prev = None
        for name, kind, grp in items:
            if prev is not None and (prev[2] != grp or prev[1] != kind):
                y -= 0.25
            y -= Hn + gap
            pos[name] = (x0, y)
            prev = (name, kind, grp)

    fig_w = len(cols) * 2.55 + 1.0
    fig, ax = plt.subplots(figsize=(fig_w, max(4.5, height * 0.62 + 1.6)))
    ax.set_xlim(-0.4, (len(cols) - 1) * (W + 1.5) + W + 0.4)
    ax.set_ylim(-0.3, height + 0.9)
    ax.axis("off")

    # head boxes and routing arrows
    for ci, (ctitle, items) in enumerate(cols):
        x0 = ci * (W + 1.5)
        ax.text(x0 + W / 2, height + 0.55, ctitle, ha="center", va="bottom", fontsize=9.5, color=INK, weight="bold")
        if "attention" not in ctitle:
            continue
        for h in sorted({g for _, _, g in items}):
            names = [nm for nm, _, g in items if g == h]
            ys = [pos[nm][1] for nm in names]
            top, bot = max(ys) + Hn + 0.12, min(ys) - 0.12
            ax.add_patch(FancyBboxPatch((x0 - 0.12, bot), W + 0.24, top - bot, boxstyle="round,pad=0,rounding_size=0.1",
                                        fc="none", ec="#cfcfcf", lw=0.8, ls=(0, (3, 2)), zorder=0))
            ax.text(x0 - 0.06, top + 0.02, f"head {h}", fontsize=7.5, color=INK2, va="bottom")
            qk = [pos[nm][1] for nm, k, g in items if g == h and k == "qk"]
            ov = [pos[nm][1] for nm, k, g in items if g == h and k == "ov"]
            if qk and ov:
                ax.annotate("", (x0 + W + 0.05, max(ov) + Hn * 0.5), (x0 + W + 0.05, min(qk) + Hn * 0.5),
                            arrowprops=dict(arrowstyle="-|>", color="#b0b0b0", lw=1.0, connectionstyle="arc3,rad=-0.4"))
                ax.text(x0 + W + 0.28, (min(qk) + max(ov) + Hn) / 2, "routes", fontsize=6.5, color="#9a9a9a", rotation=90, va="center")

    # edges, merged by (source, target, side class)
    merged: dict = {}
    for e in graph["edges"]:
        if e["source"] not in pos or e["target"] not in pos:
            continue
        k = (e["source"], e["target"], _side_class(e))
        merged[k] = max(merged.get(k, 0.0), e["drop"])
    shown = sorted(merged.items(), key=lambda kv: -kv[1])[:max_edges]
    for (s, t, sc), dval in sorted(shown, key=lambda kv: kv[1]):
        if dval < min_edge:
            continue
        (xs, ys), (xt, yt) = pos[s], pos[t]
        p0, p3 = (xs + W, ys + Hn / 2), (xt, yt + Hn / 2)
        dx = max(0.8, (p3[0] - p0[0]) * 0.45)
        verts = [p0, (p0[0] + dx, p0[1]), (p3[0] - dx, p3[1]), p3]
        ax.add_patch(PathPatch(MPath(verts, [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4]), fc="none",
                               ec=SIDE_COLOR[sc], lw=0.5 + 6.0 * dval, alpha=0.55, zorder=1, capstyle="round"))

    # nodes with their profiles
    for name, (x0, y0) in pos.items():
        kind = "emb" if name in ("x", "token", "pos") else "out" if name == "output" else name.split()[1].lower()
        ax.add_patch(FancyBboxPatch((x0, y0), W, Hn, boxstyle="round,pad=0,rounding_size=0.08", fc=TINT[kind], ec="none", zorder=2))
        lc = graph["task"] == "longest_cycle"
        label = name.split(" ", 1)[-1] if name.startswith("L") else \
            {"token": "token = f(i)", "pos": "pos = i"}.get(name, name) if lc else EMB_LABEL.get(name, name)
        ax.text(x0 + 0.08, y0 + Hn - 0.1, label, fontsize=7.5, color=INK, va="top", zorder=4, weight="bold")
        nd = nodes.get(name)
        if nd is not None:
            ax.text(x0 + W - 0.08, y0 + Hn - 0.1, f"{100 * nd['inside']:.0f}%", fontsize=6.5, color=INK2, va="top", ha="right", zorder=4)
        pr = prof.get(name)
        if pr is not None and pr[1] is not None:
            vals = np.array(pr[1], dtype=float)
            ok = np.isfinite(vals)
            if ok.sum() >= 2:
                lo, hi = np.nanmin(vals), np.nanmax(vals)
                span = hi - lo if hi - lo > 1e-9 else 1.0
                xs_ = x0 + 0.1 + (W - 0.2) * np.arange(len(vals)) / max(1, len(vals) - 1)
                ys_ = y0 + 0.08 + (Hn * 0.5) * (vals - lo) / span
                col = CAT[0] if pr[0] == "tok" else CAT[2]
                ax.plot(xs_[ok], ys_[ok], color=col, lw=1.2, zorder=3)
                ax.scatter(xs_[ok], ys_[ok], s=4, color=col, zorder=3, lw=0)
                if lo < 0 < hi:
                    yz = y0 + 0.08 + (Hn * 0.5) * (0 - lo) / span
                    ax.plot([x0 + 0.1, x0 + W - 0.1], [yz, yz], color="#c8c8c8", lw=0.5, zorder=2.5)

    from matplotlib.lines import Line2D

    what = "RMSE added, as a share of the output's sd," if graph["metric"] != "agreement" else "answers changed"
    hand = [Line2D([], [], color=CAT[0], lw=3, alpha=0.6, label="read at the key / value side (k, v)"),
            Line2D([], [], color=CAT[1], lw=3, alpha=0.6, label="read at the query side (q, OV gate)"),
            Line2D([], [], color="#8a8a8a", lw=3, alpha=0.6, label="read by an MLP unit or the answer"),
            Line2D([], [], color=CAT[0], lw=1.2, marker="o", ms=2, label=f"node plot: mean activation by {tok_label}"),
            Line2D([], [], color=CAT[2], lw=1.2, marker="o", ms=2, label=f"node plot (readout units): by {ans_label}"),
            Line2D([], [], color="none", label=f"edge width: {what} when that one read is patched"),
            Line2D([], [], color="none", label=f"node %: {what} when the unit is ablated in the circuit")]
    ax.legend(handles=hand, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=7.5, frameon=False)
    ax.set_title(title, loc="left", fontsize=9.5, color=INK)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def circuit_title(name: str, g: dict) -> str:
    metric = "agreement" if g["metric"] == "agreement" else "1 − RMSE/sd"
    return f"{name}: {len(g['nodes'])} of {g['n_units']} units, {metric} {g['circuit_agree']:.3f} with every other unit mean-ablated"
