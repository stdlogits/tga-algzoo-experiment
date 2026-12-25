"""Figures (needs matplotlib: `uv pip install -e .[figures]`): unit circuit diagrams in a
`k -> q -> ov -> mlp` layout (for bTGA, Hybrid, and bGDN) and the AlgZoo twins beside ARC's models.
Colors follow one fixed categorical order and a blue-gray-red diverging map for signed scores.
"""

from __future__ import annotations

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
    ax.set_xlim(-0.5, len(seq) - 0.5)
    ax.set_ylim(len(hid) - 0.5, -0.5)
    ax.set_xticks(range(len(seq)), seq)
    ax.set_yticks(range(len(hid)), hid)
    ax.set_xlabel("sequence length n")
    ax.set_ylabel("ARC hidden size (d_model = h)")
    ax.set_title(f"{task} ({FAMILIES[task]['arch']})", loc="left")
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

    def gain(r):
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
    fig.suptitle(
        "Width-matched bTGA/Hybrid AlgZoo twins beside ARC's models (cell text: twin above, ARC below; accuracy % or RMSE)",
        x=0.01,
        ha="left",
        fontsize=10,
        color=INK,
    )
    fig.savefig(out / "zoo_vs_arc.png")
    plt.close(fig)


# ---------------------------------------------------------------- unit circuit diagrams
TINT = {
    "k": "#e8f1fc",
    "alpha": "#efeafd",
    "beta": "#efeafd",
    "q": "#fdf0e2",
    "ov": "#fbe7e5",
    "mlp": "#e3f6f1",
    "emb": "#f2f2f2",
    "out": "#e6e6e6",
}
SIDE_COLOR = {
    "kv": CAT[0],        # residual -> k, v, alpha, beta
    "qg": CAT[1],        # residual -> q, OV gate
    "B": "#7c4dff",      # intra-head bilinear K -> Q (B_h)
    "route": CAT[2],     # intra-head routing Q/α/β -> OV
    "mlp": "#8a8a8a",    # residual -> MLP or answer
}


def _side_class(edge: dict) -> str:
    side = edge["side"]
    if side == "B":
        return "B"
    if side == "route":
        return "route"
    if edge["target"] == "output" or " MLP " in edge["target"]:
        return "mlp"
    if side in ("q", "gate"):
        return "qg"
    return "kv"


EMB_LABEL = {"x": "x (value)", "pos": "pos", "token": "token"}


def _node_head(nd: dict) -> int | None:
    k = nd["key"][0]
    if k in ("k", "q", "alpha", "beta"):
        return int(nd["key"][2])
    if k == "ov":
        return int(nd["name"].split()[-1].split(".")[0])
    return None


def _node_channel(nd: dict) -> int:
    k = nd["key"][0]
    if k in ("k", "q"):
        return int(nd["key"][3])
    if k == "alpha":
        return 10_000
    if k == "beta":
        return 10_001
    if k == "ov":
        return int(nd["name"].split()[-1].split(".")[1])
    if k == "mlp":
        return int(nd["key"][2])
    return 0


def _short_label(name: str, task: str) -> str:
    if not name.startswith("L"):
        if task == "longest_cycle":
            return {"token": "token = f(i)", "pos": "pos = i"}.get(name, name)
        return EMB_LABEL.get(name, name)
    parts = name.split()
    kind, idx = parts[1], parts[2]
    if kind == "ALPHA":
        return f"α {idx}"
    if kind == "BETA":
        return f"β {idx}"
    return f"{kind} {idx}"


def draw_circuit(
    graph: dict,
    path: Path,
    title: str,
    min_edge: float = 0.05,
    max_edges: int | None = None,
    top_k_in: int = 3,
) -> None:
    """Draw a `circuit_report` in a left-to-right `k -> q -> ov -> mlp` layout per layer.

    Inside each layer's mixer (`btga` or `bgdn`), active heads are horizontally aligned in dashed
    swimlanes spanning the layer's `K`, `Q`, and `OV` columns so bilinear `K -> Q` (`B_h`) wires
    and `Q -> OV` routing edges stay short and legible.
    """
    plt = _plt()
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch, PathPatch
    from matplotlib.path import Path as MPath

    prof, tok_label, ans_label = graph["profiles"], graph["tok_label"], graph["ans_label"]
    nodes = {nd["name"]: nd for nd in graph["nodes"]}
    layers = sorted({nd["key"][1] for nd in graph["nodes"]})
    n_layers = max(layers) + 1 if layers else 0
    mixers = graph.get("mixers") or ["btga"] * n_layers
    show_mixer_tag = any(m == "bgdn" for m in mixers)

    W, Hn, gap = 1.85, 0.76, 0.22
    head_gap = 0.56
    intra_gap = 0.95    # spacing between K -> Q -> OV inside one layer
    inter_gap = 1.55    # spacing between embeddings, layers, MLP, answer

    # Build ordered column specs: (col_id, header, layer_idx, role, items_by_head_or_list)
    # role in ("emb", "k", "q", "ov", "mlp", "out")
    cols: list[dict] = []
    emb = [s for s in ("x", "token", "pos") if any(e["source"] == s for e in graph["edges"])]
    cols.append({"title": "embeddings", "layer": -1, "role": "emb", "items": [(s, "emb", None) for s in emb]})

    layer_heads: dict[int, list[int]] = {}
    layer_head_rows: dict[tuple[int, int], int] = {}

    for li in range(n_layers):
        mx = mixers[li] if li < len(mixers) else "btga"
        mx_lbl = "bGDN" if mx == "bgdn" else "bTGA"
        prefix = f"L{li} {mx_lbl}" if show_mixer_tag else f"L{li}"

        l_nodes = [nd for nd in graph["nodes"] if nd["key"][1] == li]
        k_nodes = [nd for nd in l_nodes if nd["key"][0] in ("k", "alpha", "beta")]
        q_nodes = [nd for nd in l_nodes if nd["key"][0] == "q"]
        ov_nodes = [nd for nd in l_nodes if nd["key"][0] == "ov"]
        mlp_nodes = sorted((nd for nd in l_nodes if nd["key"][0] == "mlp"), key=_node_channel)

        active_heads = sorted({_node_head(nd) for nd in (k_nodes + q_nodes + ov_nodes) if _node_head(nd) is not None})
        layer_heads[li] = active_heads

        by_h_k = {h: sorted((nd for nd in k_nodes if _node_head(nd) == h), key=_node_channel) for h in active_heads}
        by_h_q = {h: sorted((nd for nd in q_nodes if _node_head(nd) == h), key=_node_channel) for h in active_heads}
        by_h_ov = {h: sorted((nd for nd in ov_nodes if _node_head(nd) == h), key=_node_channel) for h in active_heads}
        for h in active_heads:
            layer_head_rows[(li, h)] = max(len(by_h_k[h]), len(by_h_q[h]), len(by_h_ov[h]), 1)

        if k_nodes:
            has_ctrl = any(nd["key"][0] in ("alpha", "beta") for nd in k_nodes)
            cols.append({
                "title": f"{prefix} K / αβ" if has_ctrl else f"{prefix} K",
                "layer": li,
                "role": "k",
                "by_head": {h: [(nd["name"], nd["key"][0], h) for nd in by_h_k[h]] for h in active_heads},
            })
        if q_nodes:
            cols.append({
                "title": f"{prefix} Q",
                "layer": li,
                "role": "q",
                "by_head": {h: [(nd["name"], "q", h) for nd in by_h_q[h]] for h in active_heads},
            })
        if ov_nodes:
            cols.append({
                "title": f"{prefix} OV",
                "layer": li,
                "role": "ov",
                "by_head": {h: [(nd["name"], "ov", h) for nd in by_h_ov[h]] for h in active_heads},
            })
        if mlp_nodes:
            cols.append({
                "title": f"L{li} MLP",
                "layer": li,
                "role": "mlp",
                "items": [(nd["name"], "mlp", None) for nd in mlp_nodes],
            })

    cols.append({"title": "answer", "layer": n_layers, "role": "out", "items": [("output", "out", None)]})

    # Compute x coordinate of each column (tight spacing inside a layer's K->Q->OV group).
    col_x: list[float] = [0.0]
    for ci in range(1, len(cols)):
        prev, cur = cols[ci - 1], cols[ci]
        same_mixer = prev["layer"] == cur["layer"] and prev["role"] in ("k", "q") and cur["role"] in ("q", "ov")
        col_x.append(col_x[-1] + W + (intra_gap if same_mixer else inter_gap))

    # Compute total canvas height from tallest layer swimlane stack or tallest standalone column.
    def _col_height(col: dict) -> float:
        if "by_head" in col:
            hs = layer_heads[col["layer"]]
            if not hs:
                return Hn
            return sum(layer_head_rows[(col["layer"], h)] * (Hn + gap) - gap for h in hs) + head_gap * max(0, len(hs) - 1)
        items = col["items"]
        return max(1, len(items)) * (Hn + gap) - gap

    height = max((_col_height(c) for c in cols), default=Hn) + 0.55

    # Position every node; track horizontal head swimlane boxes per (layer, head).
    pos: dict[str, tuple[float, float]] = {}
    node_col: dict[str, int] = {}
    head_bands: dict[tuple[int, int], tuple[float, float]] = {}  # (li, h) -> (bot_y, top_y)

    for li, hs in layer_heads.items():
        if not hs:
            continue
        band_heights = [layer_head_rows[(li, h)] * (Hn + gap) - gap for h in hs]
        total_h = sum(band_heights) + head_gap * max(0, len(hs) - 1)
        y_top = (height + total_h) / 2
        for h, bh in zip(hs, band_heights):
            head_bands[(li, h)] = (y_top - bh, y_top)
            y_top -= bh + head_gap

    for ci, col in enumerate(cols):
        x0 = col_x[ci]
        if "by_head" in col:
            li = col["layer"]
            for h, items in col["by_head"].items():
                if not items:
                    continue
                bot_y, top_y = head_bands[(li, h)]
                sub_h = len(items) * (Hn + gap) - gap
                y = (bot_y + top_y + sub_h) / 2
                for name, _kind, _grp in items:
                    y -= Hn
                    pos[name] = (x0, y)
                    node_col[name] = ci
                    y -= gap
        else:
            items = col["items"]
            total_h = len(items) * (Hn + gap) - gap if items else 0.0
            y = (height + total_h) / 2
            for name, _kind, _grp in items:
                y -= Hn
                pos[name] = (x0, y)
                node_col[name] = ci
                y -= gap

    x_max = col_x[-1] + W
    fig_w = max(7.0, x_max * 0.72 + 1.2)
    fig_h = max(4.6, height * 0.64 + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_xlim(-0.45, x_max + 0.45)
    ax.set_ylim(-0.35, height + 0.95)
    ax.axis("off")

    # Column headers
    for ci, col in enumerate(cols):
        ax.text(col_x[ci] + W / 2, height + 0.52, col["title"], ha="center", va="bottom",
                fontsize=9.2, color=INK, weight="bold")

    # Horizontal dashed swimlane boxes grouping each head across the columns where that head has nodes
    for li, hs in layer_heads.items():
        if not hs:
            continue
        mx = mixers[li] if li < len(mixers) else "btga"
        mx_tag = "bGDN " if mx == "bgdn" else "bTGA "
        for h in hs:
            h_cols = [
                ci
                for ci, c in enumerate(cols)
                if c["layer"] == li and c["role"] in ("k", "q", "ov") and c["by_head"].get(h)
            ]
            if not h_cols:
                continue
            x_left = col_x[min(h_cols)] - 0.14
            x_right = col_x[max(h_cols)] + W + 0.14
            bot_y, top_y = head_bands[(li, h)]
            pad_y = 0.12
            ax.add_patch(
                FancyBboxPatch(
                    (x_left, bot_y - pad_y),
                    x_right - x_left,
                    (top_y - bot_y) + 2 * pad_y,
                    boxstyle="round,pad=0,rounding_size=0.11",
                    fc="#fafafa" if mx == "bgdn" else "none",
                    ec="#cfcfcf",
                    lw=0.85,
                    ls=(0, (3, 2)),
                    zorder=0,
                )
            )
            hlbl = f"{mx_tag if show_mixer_tag else ''}head {h}"
            ax.text(x_left + 0.08, top_y + pad_y + 0.03, hlbl, fontsize=7.3, color=INK2, va="bottom")

    # Edges, merged by (source, target, side class), keeping top incoming drivers per (target, group)
    merged: dict[tuple[str, str, str], float] = {}
    for e in graph["edges"]:
        if e["source"] not in pos or e["target"] not in pos:
            continue
        k = (e["source"], e["target"], _side_class(e))
        val = e.get("share", e["drop"])
        merged[k] = max(merged.get(k, 0.0), val)

    def _edge_group(sc: str) -> str:
        if sc == "B":
            return "B"
        if sc == "route":
            return "route"
        return "resid"

    by_tgt_grp: dict[tuple[str, str], list[tuple[tuple[str, str, str], float]]] = {}
    for k, val in merged.items():
        by_tgt_grp.setdefault((k[1], _edge_group(k[2])), []).append((k, val))

    selected: list[tuple[tuple[str, str, str], float]] = []
    for (tgt, _grp), items in by_tgt_grp.items():
        items.sort(key=lambda kv: -kv[1])
        k_lim = max(top_k_in, 8) if tgt == "output" else top_k_in
        kept_items = [it for it in items if it[1] >= min_edge][:k_lim]
        if not kept_items and items and items[0][1] > 1e-4:
            # Wide targets (e.g. readout across 50+ units) can split share below min_edge; keep top drivers.
            floor = 0.5 * items[0][1]
            kept_items = [it for it in items if it[1] >= floor][:k_lim]
        selected.extend(kept_items)

    if max_edges is not None and len(selected) > max_edges:
        def _prio(item: tuple[tuple[str, str, str], float]) -> float:
            (_, tgt, _), val = item
            imp = 1.0 if tgt == "output" else float(nodes.get(tgt, {}).get("inside", 0.5))
            return val * (0.25 + 0.75 * imp)

        selected.sort(key=_prio, reverse=True)
        selected = selected[:max_edges]

    is_relp = graph.get("edge_metric") == "relp_share"

    for (s, t, sc), dval in sorted(selected, key=lambda kv: kv[1]):
        (xs, ys), (xt, yt) = pos[s], pos[t]
        p0, p3 = (xs + W, ys + Hn / 2), (xt, yt + Hn / 2)
        span_cols = node_col[t] - node_col[s]
        dx = max(0.45, (p3[0] - p0[0]) * (0.45 if span_cols == 1 else 0.38))
        # Give long same-row skip edges a subtle arc so they remain visible around intervening nodes.
        dy_arc = 0.0
        if span_cols >= 2 and abs(p3[1] - p0[1]) < Hn * 0.45:
            dy_arc = 0.42 if p0[1] >= height / 2 else -0.42
        verts = [p0, (p0[0] + dx, p0[1] + dy_arc), (p3[0] - dx, p3[1] + dy_arc), p3]
        ls = (0, (3, 1.5)) if sc == "route" else "-"
        base_alpha = 0.72 if sc in ("B", "route") else (0.42 if span_cols >= 2 else 0.56)
        if is_relp:
            t_imp = 1.0 if t == "output" else float(nodes.get(t, {}).get("inside", 0.5))
            alpha = base_alpha * (0.35 + 0.65 * min(1.0, t_imp ** 0.5))
        else:
            alpha = base_alpha
        ax.add_patch(
            PathPatch(
                MPath(verts, [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4]),
                fc="none",
                ec=SIDE_COLOR[sc],
                lw=0.55 + 3.8 * min(1.0, dval),
                ls=ls,
                alpha=alpha,
                zorder=1.2 if sc in ("B", "route") else 1.0,
                capstyle="round",
            )
        )

    # Nodes with embedded activation profiles
    for name, (x0, y0) in pos.items():
        if name in ("x", "token", "pos"):
            kind = "emb"
        elif name == "output":
            kind = "out"
        else:
            kind = name.split()[1].lower()
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0), W, Hn,
                boxstyle="round,pad=0,rounding_size=0.08",
                fc=TINT.get(kind, FILL),
                ec="#d8d8d8" if kind in ("emb", "out") else "none",
                lw=0.6,
                zorder=2,
            )
        )
        label = _short_label(name, graph["task"])
        ax.text(x0 + 0.08, y0 + Hn - 0.09, label, fontsize=7.5, color=INK, va="top", zorder=4, weight="bold")
        nd = nodes.get(name)
        if nd is not None:
            ax.text(x0 + W - 0.08, y0 + Hn - 0.09, f"{100 * nd['inside']:.0f}%",
                    fontsize=6.5, color=INK2, va="top", ha="right", zorder=4)
        pr = prof.get(name)
        if pr is not None and pr[1] is not None:
            vals = np.array(pr[1], dtype=float)
            ok = np.isfinite(vals)
            if ok.sum() >= 2:
                lo, hi = np.nanmin(vals), np.nanmax(vals)
                span = hi - lo if hi - lo > 1e-9 else 1.0
                xs_ = x0 + 0.1 + (W - 0.2) * np.arange(len(vals)) / max(1, len(vals) - 1)
                ys_ = y0 + 0.08 + (Hn * 0.48) * (vals - lo) / span
                col = CAT[0] if pr[0] == "tok" else CAT[2]
                ax.plot(xs_[ok], ys_[ok], color=col, lw=1.2, zorder=3)
                ax.scatter(xs_[ok], ys_[ok], s=4, color=col, zorder=3, lw=0)
                if lo < 0 < hi:
                    yz = y0 + 0.08 + (Hn * 0.48) * (0 - lo) / span
                    ax.plot([x0 + 0.1, x0 + W - 0.1], [yz, yz], color="#c8c8c8", lw=0.5, zorder=2.5)

    if graph.get("edge_metric") == "relp_share":
        edge_lbl = "edge width: target RelP input share; node %: relative RelP importance"
    else:
        what = "RMSE added, as a share of the output's sd," if graph.get("metric") == "1 - RMSE/sd" else "answers changed"
        edge_lbl = f"edge width / node %: {what}"
    hand = [
        Line2D([], [], color=SIDE_COLOR["kv"], lw=2.8, alpha=0.65, label="residual → key / value / α / β"),
        Line2D([], [], color=SIDE_COLOR["qg"], lw=2.8, alpha=0.65, label="residual → query / OV gate"),
        Line2D([], [], color=SIDE_COLOR["B"], lw=2.8, alpha=0.75, label="bilinear B_h wire (K → Q)"),
        Line2D([], [], color=SIDE_COLOR["route"], lw=2.8, ls=(0, (3, 1.5)), alpha=0.75, label="intra-head routing (Q / α / β → OV)"),
        Line2D([], [], color=SIDE_COLOR["mlp"], lw=2.8, alpha=0.65, label="residual → MLP or answer"),
        Line2D([], [], color=CAT[0], lw=1.2, marker="o", ms=2, label=f"node plot: mean by {tok_label}"),
        Line2D([], [], color=CAT[2], lw=1.2, marker="o", ms=2, label=f"node plot (readout): mean by {ans_label}"),
        Line2D([], [], color="none", label=edge_lbl),
    ]
    ax.legend(handles=hand, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=7.4, frameon=False)
    ax.set_title(title, loc="left", fontsize=9.5, color=INK)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def circuit_title(name: str, g: dict) -> str:
    arch = g.get("arch", "")
    tag = f" [{arch}]" if arch else ""
    if g.get("metric") == "1 - RMSE/sd":
        score = g.get("circuit_score", g.get("score"))
        fid_s = f", 1 − RMSE/sd {score:.3f}" if score is not None else ""
    else:
        kl = g.get("circuit_kl", g.get("kl"))
        tkl = g.get("circuit_tail_kl", g.get("tail_kl"))
        fid_s = ""
        if kl is not None:
            fid_s += f", KL {kl:.2g}"
        if tkl is not None:
            fid_s += f" (tail {tkl:.2g})"
    return f"{name}{tag}: {len(g['nodes'])} of {g['n_units']} units{fid_s}"
