"""Residual-stream reads for TGA models.

Prompted by Caleb Briggs' "the residual stream is already clean" (LessWrong, 2026), which finds in
Gemma a privileged coordinate basis, RMSNorm gains that undo per-coordinate storage scale, and a
write-protected block of coordinates that holds the processed token for many layers. Each read here
asks the same of a TGA organism, against a control:

- `basis_privilege`: are the residual's covariance eigenvectors aligned with coordinates? Their
  eigenvalue-weighted inverse participation ratio, and the spread of per-coordinate log variance,
  each against random orthogonal rotations.
- `gain_reads`: does each RMSNorm gain undo how large its coordinate is stored (gain ∝ 1/stored)?
- `held_directions`: inside the embedding's span, the generalized eigenvectors of block 0's write
  energy against the embedding's, from held (block 0 barely writes there) to written; directions
  outside the span are block 0's free workspace. For each: what it carries before and after block 0,
  and how strongly block 0 and the next reader read it. The same summary of the untrained model at
  its initialization seed is the control.
- `address_patch`: for tasks answered with a position, copy another slot's held block into the
  answer slot at block 1's input and count how often the answer follows the copied address, beside a
  random subspace of the same size, the rest of the stream, and the whole position embedding.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .models import BTGATransformer, ModelConfig, build_model
from .tasks import (
    can_enumerate_discrete,
    enumerate_discrete,
    sample_batch,
    step_generator,
)

HELD_BELOW = -1.5         # log10(block-0 write / embedding) under which a direction counts as held
SPAN_ENERGY = 0.999       # the embedding's span: top eigenvectors holding this share of its energy
POSITION_TASKS = ("2nd_argmax", "argmax", "argmedian", "argoutlier")


def _inputs(cfg: ModelConfig, n_samples: int, seed: int, exact_max: int = 100_000):
    if can_enumerate_discrete(cfg.task, cfg.seq_len, input_range=cfg.input_range, max_total=exact_max):
        x, y = enumerate_discrete(cfg.task, cfg.seq_len, input_range=cfg.input_range, max_total=exact_max)
        return x, y, f"exact ({x.shape[0]} seqs)"
    x, y = sample_batch(cfg.task, cfg.seq_len, n_samples, generator=step_generator(seed + 515_151, 0),
                        input_range=cfg.input_range)
    return x, y, f"sample ({x.shape[0]} seqs)"


def _attn_reads(blk) -> dict[str, torch.Tensor]:
    g = blk.pre_attn_norm.weight
    return {n: getattr(blk.attn, f"{n}_proj").weight * g for n in ("q", "k", "v", "gate")}


@torch.no_grad()
def residual_stream(model: BTGATransformer, x: torch.Tensor) -> tuple[list[dict], dict[str, torch.Tensor]]:
    """Every residual site with the norm and matrices that read it, and every writer's write [B, T, d].

    A site's `where` is the positions its reader uses: "all", or "last" for the last block's sites when
    the model answers at the last token only."""
    cfg = model.cfg
    tok = model.embed(x) if model.embed is not None else model.val_embed(x[..., None])
    pos = model.pos_embed.weight[: cfg.seq_len].expand_as(tok) if model.pos_embed is not None else torch.zeros_like(tok)
    _, cache = model.forward_with_cache(x)
    blocks, L = model.blocks, len(model.blocks)
    r = tok + pos
    writes = {"token": tok, "pos": pos}
    sites = [{"name": "embed", "resid": r, "where": "all", "reader": "L0 attn", "norm": blocks[0].pre_attn_norm,
                  "reads": _attn_reads(blocks[0])}]
    for li, (blk, lc) in enumerate(zip(blocks, cache.layers)):
        where = cfg.readout if li == L - 1 else "all"
        writes[f"L{li} attn"] = lc.resid_mid - r
        writes[f"L{li} mlp"] = lc.resid_out - lc.resid_mid
        r = lc.resid_out
        if blk.mlp is not None:
            sites.append({"name": f"L{li} mid", "resid": lc.resid_mid, "where": where, "reader": f"L{li} mlp",
                              "norm": blk.pre_mlp_norm, "reads": {"gate": blk.mlp.gate_proj.weight * blk.pre_mlp_norm.weight,
                                                            "up": blk.mlp.up_proj.weight * blk.pre_mlp_norm.weight}})
        if li < L - 1:
            sites.append({"name": f"L{li} out", "resid": r, "where": "all", "reader": f"L{li + 1} attn",
                              "norm": blocks[li + 1].pre_attn_norm, "reads": _attn_reads(blocks[li + 1])})
        else:
            sites.append({"name": f"L{li} out", "resid": r, "where": where, "reader": "final", "norm": model.final_norm,
                              "reads": {"unembed": model.unembed.weight * model.final_norm.weight}})
    return sites, writes


def _flat(t: torch.Tensor, where: str = "all") -> np.ndarray:
    t = t[:, -1] if where == "last" else t.reshape(-1, t.shape[-1])
    return t.detach().double().cpu().numpy()


def labels(cfg: ModelConfig, x: torch.Tensor) -> dict[str, np.ndarray]:
    """Per-(input, position) categorical labels, flattened: position, value (20 quantile bins when
    continuous, else the token) and, for continuous inputs, rank within the sequence (0 = smallest)."""
    B, T = x.shape
    lab = {"pos": np.broadcast_to(np.arange(T), (B, T)).reshape(-1)}
    xv = x.cpu().numpy()
    if cfg.input_type == "continuous":
        flat = xv.reshape(-1)
        lab["value"] = np.digitize(flat, np.quantile(flat, np.linspace(0, 1, 21)[1:-1]))
        lab["rank"] = xv.argsort(-1).argsort(-1).reshape(-1)
    else:
        lab["value"] = xv.reshape(-1)
    return lab


def eta2(v: np.ndarray, lab: np.ndarray) -> float:
    """Share of v's variance between the groups of a categorical label."""
    tot = v.var()
    if tot <= 1e-12 * (v**2).mean() or tot == 0:
        return float("nan")
    n = np.bincount(lab)
    ok = n > 0
    m = np.bincount(lab, weights=v)[ok] / n[ok]
    return float((n[ok] * (m - v.mean()) ** 2).sum() / len(v) / tot)


def _rotation(d: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.sign(np.diag(r))


def basis_privilege(X: np.ndarray, *, n_rot: int = 64, seed: int = 0) -> dict:
    """Coordinate alignment of X's covariance eigenvectors against random rotations.

    score: (IPR - rotated IPR) / (1 - rotated IPR), 0 for a random basis and 1 for axis-aligned
    eigenvectors; p: share of rotations at least as aligned. spread: std of log10 per-coordinate
    variance, the post's first test, beside its mean under rotation."""
    rng = np.random.default_rng(seed)
    lam, U = np.linalg.eigh(np.cov(X, rowvar=False))
    w = np.clip(lam, 0, None)
    w = w / w.sum() if w.sum() > 0 else np.full_like(w, 1 / len(w))
    ipr = lambda V: float((w * (V**4).sum(0)).sum())
    raw = ipr(U)
    rots = [_rotation(X.shape[1], rng) for _ in range(n_rot)]
    null = np.array([ipr(R @ U) for R in rots])
    spread = lambda Y: float(np.log10(Y.var(0) + 1e-30).std())
    return {"score": (raw - null.mean()) / (1 - null.mean() + 1e-12), "p": float((null >= raw).mean()),
            "spread": spread(X), "spread_rotated": float(np.mean([spread(X @ R) for R in rots]))}


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])


def gain_reads(X: np.ndarray, gain: torch.Tensor) -> dict:
    """A norm's gain against the per-coordinate scale its input is stored at (share of x / rms(x))."""
    stored = np.sqrt(((X / (np.sqrt((X**2).mean(1, keepdims=True)) + 1e-30)) ** 2).mean(0))
    g = np.abs(gain.detach().double().cpu().numpy())
    return {"mean_gain": float(g.mean()), "sd_log_gain": float(np.log10(g + 1e-30).std()),
            "sd_log_stored": float(np.log10(stored + 1e-30).std()),
            "rank_corr": _spearman(np.log(g + 1e-30), np.log(stored + 1e-30))}


def _gen_eigh(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve A v = λ B v for symmetric A and positive-definite B; ascending λ, B-orthonormal v."""
    Li = np.linalg.inv(np.linalg.cholesky((B + B.T) / 2))
    C = Li @ A @ Li.T
    lam, V = np.linalg.eigh((C + C.T) / 2)
    return lam, Li.T @ V


def _read_norm(R: np.ndarray, S: np.ndarray) -> float:
    """RMS over an orthonormal basis S of how strongly the rows of R read it."""
    return float(np.sqrt((np.linalg.norm(R @ S, axis=0) ** 2).mean())) if S.shape[1] else float("nan")


def _next_reads(model: BTGATransformer) -> tuple[str, dict[str, np.ndarray]]:
    if len(model.blocks) > 1:
        return "L1 attn", {k: v.detach().double().numpy() for k, v in _attn_reads(model.blocks[1]).items()}
    return "final", {"unembed": (model.unembed.weight * model.final_norm.weight).detach().double().numpy()}


@torch.no_grad()
def held_directions(model: BTGATransformer, x: torch.Tensor, lab: dict[str, np.ndarray], *, table: bool = True) -> dict:
    """Held, written and free directions of the residual across block 0 (see the module docstring)."""
    sites, writes = residual_stream(model, x)
    d = model.cfg.d_model
    r0, o0 = _flat(writes["token"] + writes["pos"]), _flat(next(s["resid"] for s in sites if s["name"] == "L0 out"))
    w0 = _flat(writes["L0 attn"] + writes["L0 mlp"])
    Me, Mw = r0.T @ r0 / len(r0), w0.T @ w0 / len(w0)
    lam, U = np.linalg.eigh(Me)
    lam, U = lam[::-1], U[:, ::-1]
    k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), SPAN_ENERGY) + 1)
    E, F = U[:, :k], U[:, k:]
    gl, gv = _gen_eigh(E.T @ Mw @ E, E.T @ Me @ E + 1e-10 * np.trace(Me) * np.eye(k))
    ratio = np.log10(np.clip(gl, 1e-12, None))
    dirs = [(float(ratio[i]), E @ gv[:, i]) for i in range(k)]
    if F.shape[1]:
        fl, fv = np.linalg.eigh(F.T @ Mw @ F)
        dirs += [(float("inf"), F @ fv[:, i]) for i in np.argsort(-fl)]
    R0 = np.concatenate([v.detach().double().numpy() for v in _attn_reads(model.blocks[0]).values()])
    next_name, next_reads = _next_reads(model)
    R1 = np.concatenate(list(next_reads.values()))
    held = ratio < HELD_BELOW
    Q = np.linalg.qr(E @ gv[:, held])[0] if held.any() else np.zeros((d, 0))
    rest = np.linalg.svd(np.eye(d) - Q @ Q.T)[0][:, : d - Q.shape[1]]
    tw = np.trace(Mw)
    out = {"d": d, "span": k, "n_held": int(held.sum()), "next_reader": next_name, "spectrum": ratio.tolist(),
           "free_share": float(1 - np.trace(E.T @ Mw @ E) / tw) if tw > 0 else float("nan"),
           "held_carries": {n: float(np.nanmean([eta2(o0 @ Q[:, i], l) for i in range(Q.shape[1])])) if held.any() else float("nan")
                            for n, l in lab.items()},
           "L0_read_held_over_rest": _read_norm(R0, Q) / _read_norm(R0, rest) if held.any() and rest.shape[1] else float("nan"),
           "next_read_held_over_rest": _read_norm(R1, Q) / _read_norm(R1, rest) if held.any() and rest.shape[1] else float("nan")}
    if table:
        rms = np.sqrt((o0**2).mean())
        rows = []
        for lr, u in dirs:
            u = u / np.linalg.norm(u)
            rows.append({"log_write_over_embed": lr, "coords": {int(i): float(u[i] ** 2) for i in np.argsort(-u**2) if u[i] ** 2 >= 0.15},
                         "embed": {n: float("nan") if lr == float("inf") else eta2(r0 @ u, l) for n, l in lab.items()},
                         "L0 out": {n: eta2(o0 @ u, l) for n, l in lab.items()},
                         "std_over_rms": float((o0 @ u).std() / rms), "L0_read": float(np.linalg.norm(R0 @ u)),
                         "next_read": {n: float(np.linalg.norm(R @ u)) for n, R in next_reads.items()}})
        out["directions"] = rows
    out["_held_basis"], out["_span"] = Q, E
    return out


@torch.no_grad()
def _answer_from(model: BTGATransformer, h: torch.Tensor, start: int) -> torch.Tensor:
    for blk in model.blocks[start:-1]:
        h = blk(h)
    h = model.blocks[-1](h, last_only=True)[:, 0]
    return model.unembed(model.final_norm(h)).argmax(-1)


@torch.no_grad()
def address_patch(model: BTGATransformer, x: torch.Tensor, y: torch.Tensor, Q: np.ndarray, E: np.ndarray,
                  *, n_rand: int = 8, seed: int = 0) -> dict | None:
    """Copy slot j's projection onto a subspace into answer slot i at block 1's input; share answering j.

    Only inputs the model answers correctly with a slot other than the last (the readout token), and
    j drawn among the other non-last slots. Needs a position-answer task, 2+ blocks and 3+ slots."""
    cfg = model.cfg
    T, d = cfg.seq_len, cfg.d_model
    if cfg.task not in POSITION_TASKS or len(model.blocks) < 2 or T < 3 or Q.shape[1] == 0 or model.pos_embed is None:
        return None
    o0 = model.forward_with_cache(x)[1].layers[0].resid_out
    pred = _answer_from(model, o0, 1)
    idx = ((pred == y) & (y != T - 1)).nonzero()[:, 0]
    if len(idx) == 0:
        return None
    gen = torch.Generator().manual_seed(seed)
    i = y[idx]
    j = torch.randint(0, T - 2, (len(idx),), generator=gen)
    j = j + (j >= i).long()
    O, ar = o0[idx], torch.arange(len(idx))

    def follows(P: np.ndarray | None) -> float:
        Om = O.clone()
        if P is None:
            Om[ar, i] = O[ar, i] + model.pos_embed.weight[j] - model.pos_embed.weight[i]
        else:
            P = torch.tensor(P, dtype=O.dtype)
            Om[ar, i] = O[ar, i] + (O[ar, j] - O[ar, i]) @ P
        return float((_answer_from(model, Om, 1) == j).float().mean())

    rng = np.random.default_rng(seed)
    h, k = Q.shape[1], E.shape[1]
    rand = [np.linalg.qr(E @ rng.standard_normal((k, h)))[0] for _ in range(n_rand)]
    Ph = Q @ Q.T
    return {"n": len(idx), "held": follows(Ph), "random": float(np.mean([follows(R @ R.T) for R in rand])),
            "rest": follows(np.eye(d) - Ph), "position_embedding": follows(None)}


@torch.no_grad()
def residual_report(model: BTGATransformer, cfg: ModelConfig, *, n_samples: int = 8192, seed: int = 0,
                    init_seed: int | None = None) -> dict:
    """All four reads for one bTGA model; with init_seed, the held summary of its untrained initialization."""
    if not isinstance(model, BTGATransformer):
        raise TypeError("residual reads cover the bTGA arch")
    model = model.eval().cpu().float()
    x, y, source = _inputs(cfg, n_samples, seed)
    lab = labels(cfg, x)
    sites, _ = residual_stream(model, x)
    rep = {"task": cfg.task, "seq_len": cfg.seq_len, "d_model": cfg.d_model, "n_layers": cfg.n_layers,
           "mlp_dim": cfg.mlp_dim, "source": source, "labels": list(lab), "sites": []}
    for s in sites:
        X = _flat(s["resid"], s["where"])
        rep["sites"].append({"site": s["name"], "reader": s["reader"], "where": s["where"],
                             "privilege": basis_privilege(X, seed=seed), "gain": gain_reads(X, s["norm"].weight)})
    held = held_directions(model, x, lab)
    Q, E = held.pop("_held_basis"), held.pop("_span")
    rep["held"] = held
    rep["address_patch"] = address_patch(model, x, y, Q, E, seed=seed) if cfg.readout == "last" else None
    if init_seed is not None:
        init = build_model(cfg, seed=init_seed).eval()
        h0 = held_directions(init, x, lab, table=False)
        h0.pop("_held_basis"), h0.pop("_span")
        rep["held_at_init"] = h0
    return rep


def _f(v: float, fmt: str = ".2f") -> str:
    return "  - " if math.isnan(v) else format(v, fmt)


def format_residual_report(rep: dict) -> str:
    labs = rep["labels"]
    lines = [(f"Residual stream: {rep['task']} n={rep['seq_len']} d={rep['d_model']} layers={rep['n_layers']} "
              f"mlp={rep['mlp_dim']} ({rep['source']})"), "",
             ("Coordinate privilege: covariance eigenvectors vs. random rotations (score 0 random, 1 axis-aligned; "
              "p = share of rotations as aligned); spread of log10 per-coordinate variance (rotated).")]
    for s in rep["sites"]:
        p = s["privilege"]
        lines.append(f"  {s['site']:8s} score {p['score']:+.2f}  p={p['p']:.2f}  | spread {p['spread']:.2f} ({p['spread_rotated']:.2f})")
    lines += ["", "Norm gains vs. per-coordinate storage scale (sd of log10; rank correlation of gain with stored scale)."]
    for s in rep["sites"]:
        g = s["gain"]
        lines.append(f"  {s['site']:8s} -> {s['reader']:8s} mean |gain| {g['mean_gain']:5.2f}  sd gain {g['sd_log_gain']:.2f}  "
                     f"sd stored {g['sd_log_stored']:.2f}  corr {_f(g['rank_corr'], '+.2f')}")
    h = rep["held"]
    nl = h["next_reader"]
    lines += ["", (f"Across block 0: embedding span {h['span']}/{h['d']}; held directions (block-0 write / embedding "
                   f"< 10^{HELD_BELOW}) {h['n_held']}; share of block-0 write outside the span {_f(h['free_share'])}."),
              (f"  {'write/emb':>9} | {'coords (u_i^2 >= .15)':24s} | embed: {' '.join(f'{n[:4]:>4}' for n in labs)} | "
               f"L0 out: {' '.join(f'{n[:4]:>4}' for n in labs)} | std/rms | L0 read | {nl} read: ")
              + " ".join(h["directions"][0]["next_read"]) if h.get("directions") else ""]
    for row in h.get("directions", []):
        lr = row["log_write_over_embed"]
        coords = " ".join(f"{i}:{v:.2f}" for i, v in row["coords"].items())
        lines.append(f"  {'free' if lr == float('inf') else format(lr, '+.2f'):>9} | {coords:24s} | "
                     f"       {' '.join(_f(row['embed'][n]).rjust(4) for n in labs)} | "
                     f"        {' '.join(_f(row['L0 out'][n]).rjust(4) for n in labs)} | {row['std_over_rms']:7.2f} | "
                     f"{row['L0_read']:7.2f} | {' '.join(f'{v:.2f}' for v in row['next_read'].values())}")

    def summary(x: dict) -> str:
        car = " ".join(f"{n} {_f(x['held_carries'][n])}" for n in labs)
        return (f"{x['n_held']} held of {x['span']}; held block carries (L0 out) {car}; "
                f"read held/rest: L0 {_f(x['L0_read_held_over_rest'])}, {x['next_reader']} {_f(x['next_read_held_over_rest'])}")
    lines += ["", f"  trained: {summary(h)}"]
    if rep.get("held_at_init"):
        lines.append(f"  at init: {summary(rep['held_at_init'])}")
    ap = rep.get("address_patch")
    if ap:
        lines += ["", (f"Address patch at L1's input (copy slot j into answer slot i; share answering j, n={ap['n']}): "
                       f"held block {ap['held']:.2f} | random same-size subspace {ap['random']:.2f} | "
                       f"rest of the stream {ap['rest']:.2f} | whole position embedding {ap['position_embedding']:.2f}")]
    return "\n".join(lines)
