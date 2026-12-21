"""Figures (needs matplotlib: `uv pip install -e .[figures]`): unit circuit diagrams and the AlgZoo
twins beside ARC's models. Colors follow one fixed categorical order and a blue-gray-red diverging
map for signed scores.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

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


# ---------------------------------------------------------------- the AlgZoo twins (model card)
def _grid(ax, rows: list[dict], task: str, value, text, cmap, norm):
    from .zoo import FAMILIES

    hid, seq = FAMILIES[task]["hidden"][::-1], FAMILIES[task]["seq"]
    by = {(r["arc_hidden_size"], r["seq_len"]): r for r in rows if r["task"] == task}
    for i, h in enumerate(hid):
        for j, n in enumerate(seq):
            r = by.get((h, n))
            if r is None:
                ax.add_patch(__import__("matplotlib").patches.Rectangle((j - 0.5, i - 0.5), 1, 1, fc="white", ec=GRID, lw=0.6))
                continue
            fc = cmap(norm(value(r)))
            ax.add_patch(__import__("matplotlib").patches.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fc=fc, ec="none"))
            lum = np.dot(__import__("matplotlib").colors.to_rgb(fc), [0.299, 0.587, 0.114])
            ax.text(j, i, text(r), ha="center", va="center", fontsize=6.5, color="white" if lum < 0.5 else INK, linespacing=1.15)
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
    """zoo_vs_arc.png: each twin's best seed beside ARC's model, cell by cell."""
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    from .zoo import FAMILIES

    out.mkdir(parents=True, exist_ok=True)
    widths = [len(FAMILIES[t]["seq"]) + 1.2 for t in FAMILIES]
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
        extra = sum(1 for a, b in itertools.pairwise(items) if a[2] != b[2] or a[1] != b[1]) * 0.25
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
                            arrowprops={"arrowstyle": "-|>", "color": "#b0b0b0", "lw": 1.0, "connectionstyle": "arc3,rad=-0.4"})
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
