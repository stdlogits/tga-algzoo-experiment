"""Decompile two-layer TGA `longest_cycle` organisms, checked on every input.

The input x is a function f(i) = x_i on n nodes, so token i carries the pair (i, f(i)), its token
type. For n <= 6 all n^n inputs are enumerated, and every agreement below is exact, not sampled.

1. Each layer-0 head's attention logits form a table over pairs of token types. A least-squares fit
   of the logits to named relations between query node i and key node j (successor j = f(i),
   predecessor f(j) = i, sibling f(j) = f(i), self, second successor j = f(f(i))) plus a bias per
   key type says how relational the head is. Attention mass by relation says where it looks.
2. Within each query token type, a head's write varies across inputs along a few directions.
   Keeping k of them per head reduces each node's state to (i, f(i), c), with k context numbers per
   head. Agreement with the network's answers is reported for k = 0..3.
3. The two leading context numbers are named by how much of each, within its token type, is a
   function of a graph feature of node i: f(f(i)), its in-degree, its set of predecessors, and two
   global features, whether it lies on a cycle and the length of the cycle it reaches. Layer 0
   sees one hop, so a global feature can only be correlated with, never computed.
4. Symbolic states: each node's layer-0 residual is replaced by its mean over all inputs that share
   a tuple of one-hop graph features, such as (i, f(i), f(f(i)), in-degree). The agreement says how
   much of the network's answer those features carry. Only one-hop features are used: a class mean
   keyed by a global feature such as cycle length would carry the answer into the patch. An EOT
   token keeps its real residual.
5. Layer 1 reads a bag of node states. Short cycles are counted by local cycle class. For long
   cycles the readout MLP is tested against stand-ins: a linear and a quadratic read of its input,
   and a linear read plus named quantities, the local class counts and three pair tests
   (`pair_tests`), which settle every long cycle for n <= 6.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .models import ModelConfig, TGATransformer
from .tasks import get_task

FEATURE_SETS = (  # one-hop features only: layer 0 can compute these
    ("i", "f"),
    ("i", "f", "f2"),
    ("i", "f", "indeg"),
    ("i", "f", "f2", "indeg"),
    ("i", "f", "preds"),
    ("i", "f", "f2", "preds"),
)
NAMING_FEATURES = ("f2", "indeg", "preds", "f2+indeg", "on_cycle", "cycle_len")


def _rms(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), None, 1e-6)


def all_functions(n: int) -> torch.Tensor:
    """[n^n, n] every function f: {0..n-1} -> {0..n-1}, as rows x with x_i = f(i)."""
    return torch.cartesian_prod(*[torch.arange(n)] * n).reshape(-1, n)


def graph_features(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-node graph features [N, n] of the functional graph i -> x_i (integer valued). All but
    on_cycle and cycle_len are one hop from node i."""
    N, n = x.shape
    ar = torch.arange(n).expand(N, n)
    indeg = torch.zeros(N, n, dtype=torch.long).scatter_add_(1, x, torch.ones_like(x))
    p = ar.clone()
    for _ in range(n):  # after n steps every walk is on its cycle
        p = x.gather(1, p)
    clen, q = torch.ones_like(p), x.gather(1, p)
    for _ in range(n - 1):
        moving = q != p
        clen, q = clen + moving.long(), torch.where(moving, x.gather(1, q), q)
    walk, on_cycle = ar.clone(), torch.zeros_like(ar, dtype=torch.bool)
    for _ in range(n):
        walk = x.gather(1, walk)
        on_cycle |= walk == ar
    f2 = x.gather(1, x)
    preds = ((x[:, None, :] == torch.arange(n)[:, None]).long() * (2 ** torch.arange(n))).sum(-1)  # bitmask of j with f(j) = i
    return {"i": ar, "f": x, "f2": f2, "indeg": indeg, "preds": preds, "f2+indeg": f2 * (n + 1) + indeg,
            "on_cycle": on_cycle.long(), "cycle_len": clen}


def relation_masks(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """[N, n, n] bool: relations between query node i (dim 1) and key node j (dim 2)."""
    n = x.shape[1]
    ar = torch.arange(n)
    same = (ar[:, None] == ar).expand(len(x), n, n)
    return {
        "successor": x[:, :, None] == ar,
        "predecessor": x[:, None, :] == ar[:, None],
        "sibling": (x[:, :, None] == x[:, None, :]) & ~same,
        "self": same,
        "second successor": x.gather(1, x)[:, :, None] == ar,
    }


def _codes(feats: dict[str, torch.Tensor], names) -> torch.Tensor:
    code, mult = torch.zeros_like(feats["i"]), 1
    for k in names:
        code = code + feats[k] * mult
        mult *= int(feats[k].max()) + 1
    return code


def _class_means(y: torch.Tensor, code: torch.Tensor) -> torch.Tensor:
    """y [M, ...] replaced by its mean over rows sharing code [M]."""
    K = int(code.max()) + 1
    s = torch.zeros(K, *y.shape[1:]).index_add_(0, code, y)
    cnt = torch.zeros(K).index_add_(0, code, torch.ones(len(code)))
    return (s / cnt.clamp(min=1).view(-1, *[1] * (y.dim() - 1)))[code]


def _r2_within(c: torch.Tensor, key: torch.Tensor, typ: torch.Tensor) -> float:
    """Share of c's variance within token types explained by (token type, key) cell means."""
    within = (c - _class_means(c, typ)).pow(2).sum()
    resid = (c - _class_means(c, typ * (int(key.max()) + 1) + key)).pow(2).sum()
    return 1.0 - (resid / within.clamp(min=1e-12)).item()


class GraphLayer0:
    """Layer 0 on every input: logits [N, H, T, T], per-head writes [N, T, H, d], and the rest."""

    @torch.no_grad()
    def __init__(self, model: TGATransformer, cfg: ModelConfig, x: torch.Tensor) -> None:
        self.m, self.cfg, self.n = model, cfg, cfg.seq_len
        self.h = model._embed_inputs(x)
        B, T, _ = self.h.shape
        b0, a0 = model.blocks[0], model.blocks[0].attn
        H, dh = a0.n_heads, a0.head_dim
        z = b0.pre_attn_norm(self.h)
        q = _rms(F.silu(a0.q_proj(z).view(B, T, H, dh))) * a0.q_norm
        k = _rms(F.silu(a0.k_proj(z).view(B, T, a0.n_kv_heads, dh))).repeat_interleave(a0.kv_repeat, -2)
        v = a0.v_proj(z).view(B, T, a0.n_kv_heads, dh).repeat_interleave(a0.kv_repeat, -2)
        g = torch.sigmoid(a0.gate_proj(z)).view(B, T, H, dh)
        self.logits = torch.einsum("bihc,bjhc->bhij", q, k) / math.sqrt(dh)
        o = torch.einsum("bhij,bjhc->bihc", self.logits.softmax(-1), v)
        Wo = a0.o_proj.weight
        self.W = torch.stack([(g[:, :, j] * o[:, :, j]) @ Wo[:, j * dh : (j + 1) * dh].T for j in range(H)], 2)

    def resid(self, W: torch.Tensor | None = None) -> torch.Tensor:
        """Residual after layer 0 (attention and MLP) from per-head writes W."""
        r = self.h + (self.W if W is None else W).sum(2)
        b0 = self.m.blocks[0]
        return r + b0.mlp(b0.pre_mlp_norm(r)) if self.cfg.mlp_dim > 0 else r

    def answer(self, R: torch.Tensor) -> torch.Tensor:
        """The network's answer from a residual after layer 0."""
        r = R
        for blk in self.m.blocks[1:]:
            r = blk(r)
        return self.m.unembed(self.m.final_norm(r[:, -1])).argmax(-1)


def cycle_class(feats: dict[str, torch.Tensor]) -> torch.Tensor:
    """[N, n] what one node's own state (i, f(i), f(f(i)), predecessor set) says about its cycle:
    0 none seen, 1 fixed point (f(i) = i), 2 on a 2-cycle (f(f(i)) = i), 3 on a 3-cycle
    (f(f(i)) is a predecessor of i)."""
    i, f, f2, preds = feats["i"], feats["f"], feats["f2"], feats["preds"]
    c1, c2 = f == i, (f2 == i) & (f != i)
    c3 = ((preds >> f2) & 1).bool() & ~c1 & ~c2
    return torch.where(c1, 1, torch.where(c2, 2, torch.where(c3, 3, 0)))


def pair_tests(feats: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """[N] long-cycle tests from pairs of one-hop node states (i, f(i), f(f(i)), predecessor set).
    Node i reads f(f(j)) from j = f(f(i)): f^4(i) = i with f(f(i)) != i puts i on a 4-cycle, and
    f^4(i) a predecessor of i puts it on a 5-cycle. With every in-degree 1 and no short cycle, f is
    an n-cycle. For n <= 6 these and the largest local cycle class give the longest cycle exactly."""
    i, f2, preds = feats["i"], feats["f2"], feats["preds"]
    f4, moved = f2.gather(1, f2), f2 != i
    return {"four": ((f4 == i) & moved).sum(1), "five": (((preds >> f4) & 1).bool() & moved).sum(1),
            "n_cycle": (feats["indeg"] == 1).all(1) & (cycle_class(feats).amax(-1) == 0)}


def pair_program(feats: dict[str, torch.Tensor]) -> torch.Tensor:
    """[N] longest cycle - 1 from the largest local cycle class and the pair tests (exact for n <= 6)."""
    n, t = feats["i"].shape[1], pair_tests(feats)
    out = cycle_class(feats).amax(-1)
    out = torch.where(t["four"] > 0, 4, out)
    out = torch.where(t["five"] > 0, 5, out)
    return torch.where(t["n_cycle"], n, out) - 1


class GraphReadout:
    """Layer 1 at the readout token over a layer-0 residual R [N, T, d]: the readout's query and
    gate, every token's key and value, then the readout's MLP and unembedding. Any part can be
    swapped for a stand-in."""

    @torch.no_grad()
    def __init__(self, model: TGATransformer, cfg: ModelConfig, R: torch.Tensor) -> None:
        self.m, self.cfg, self.R = model, cfg, R
        b1, a1 = model.blocks[1], model.blocks[1].attn
        self.H, self.dh = a1.n_heads, a1.head_dim
        N, T, _ = R.shape
        z = b1.pre_attn_norm(R)
        self.k = _rms(F.silu(a1.k_proj(z).view(N, T, a1.n_kv_heads, self.dh))).repeat_interleave(a1.kv_repeat, -2)
        self.v = a1.v_proj(z).view(N, T, a1.n_kv_heads, self.dh).repeat_interleave(a1.kv_repeat, -2)
        self.q, self.g = self.query(R[:, -1])

    def query(self, r: torch.Tensor):
        a1, z = self.m.blocks[1].attn, self.m.blocks[1].pre_attn_norm(r)
        q = _rms(F.silu(a1.q_proj(z).view(len(r), self.H, self.dh))) * a1.q_norm
        return q, torch.sigmoid(a1.gate_proj(z)).view(len(r), self.H, self.dh)

    def attention(self, k: torch.Tensor | None = None, q: torch.Tensor | None = None) -> torch.Tensor:
        k, q = self.k if k is None else k, self.q if q is None else q
        return (torch.einsum("bhc,bjhc->bhj", q, k) / math.sqrt(self.dh)).softmax(-1)

    @torch.no_grad()
    def mid(self) -> torch.Tensor:
        """[N, d] the readout's residual after layer-1 attention, before the readout MLP."""
        A, Wo, dh = self.attention(), self.m.blocks[1].attn.o_proj.weight, self.dh
        o = torch.einsum("bhj,bjhc->bhc", A, self.v)
        return self.R[:, -1] + sum((self.g[:, j] * o[:, j]) @ Wo[:, j * dh : (j + 1) * dh].T for j in range(self.H))

    def answer(self, A=None, k=None, v=None, r=None, q=None, g=None) -> torch.Tensor:
        A = self.attention(k, q) if A is None else A
        v, g, r = self.v if v is None else v, self.g if g is None else g, self.R[:, -1] if r is None else r
        b1, Wo, dh = self.m.blocks[1], self.m.blocks[1].attn.o_proj.weight, self.dh
        o = torch.einsum("bhj,bjhc->bhc", A, v)
        r = r + sum((g[:, j] * o[:, j]) @ Wo[:, j * dh : (j + 1) * dh].T for j in range(self.H))
        if self.cfg.mlp_dim > 0:
            r = r + b1.mlp(b1.pre_mlp_norm(r))
        return self.m.unembed(self.m.final_norm(r)).argmax(-1)


def _relation_fit(L: torch.Tensor, rels: dict[str, torch.Tensor], x: torch.Tensor, n_fit: int = 8_000):
    """R^2 and relation weights of a fit of value-token logits L [N, n, n] to relations plus a
    per-key-type bias (logits are compared within each query, since softmax ignores a constant)."""
    n = x.shape[1]
    idx = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:n_fit]
    L, x = L[idx], x[idx]
    keytype = (torch.arange(n) * n + x)[:, None, :].expand(len(x), n, n)
    cols = [r[idx].float() for r in rels.values()] + [(keytype == t).float() for t in range(n * n)]
    X = torch.stack(cols, -1)
    X = (X - X.mean(2, keepdim=True)).reshape(-1, X.shape[-1])
    y = (L - L.mean(-1, keepdim=True)).reshape(-1)
    sol = torch.linalg.lstsq(X, y[:, None]).solution.squeeze(1)
    r2 = 1.0 - (y - X @ sol).pow(2).sum().item() / max(y.pow(2).sum().item(), 1e-12)
    return r2, dict(zip(rels, sol[: len(rels)].tolist()))


@torch.no_grad()
def decompile_graph_report(model: TGATransformer, cfg: ModelConfig, *, max_inputs: int = 50_000) -> dict:
    if cfg.task != "longest_cycle" or cfg.arch != "tga" or cfg.n_layers != 2 or not cfg.pos_embed:
        raise ValueError("graph decompile reads two-layer TGA longest_cycle models with position embeddings")
    n = cfg.seq_len
    if n**n > max_inputs:
        raise ValueError(f"n = {n} has {n**n:,} inputs; the graph decompile enumerates at most {max_inputs:,}")
    model.eval()
    x = all_functions(n)
    N = len(x)
    tgt = get_task("longest_cycle").fn(x)
    G = GraphLayer0(model, cfg, x)
    ref = G.answer(G.resid())
    agree = lambda a: (a == ref).float().mean().item()
    acc = lambda a: (a == tgt).float().mean().item()
    rep: dict = {"task": cfg.task, "seq_len": n, "n_inputs": N, "network_acc": acc(ref)}
    rep["class_acc"] = {c + 1: (ref[tgt == c] == c).float().mean().item() if (tgt == c).any() else None for c in range(n)}

    feats, rels = graph_features(x), relation_masks(x)
    typ = (torch.arange(n) * n + x).reshape(-1)  # token type of each (input, node)
    H, d = G.W.shape[2], G.W.shape[3]
    heads, bases = [], []
    for j in range(H):
        a = G.logits[:, j].softmax(-1)
        mass = {k: (a[:, :n, :n] * r).sum(-1).mean().item() for k, r in rels.items()}
        if cfg.eot_token:
            mass["eot"] = a[:, :n, n:].sum(-1).mean().item()
        r2, coef = _relation_fit(G.logits[:, j, :n, :n], rels, x)
        Wf = G.W[:, :n, j].reshape(-1, d)
        mus, vts, shares = torch.zeros(n * n, d), torch.zeros(n * n, d, d), torch.zeros(n * n, 3)
        for t in range(n * n):
            Z = Wf[typ == t]
            mus[t] = Z.mean(0)
            _, S, Vt = torch.linalg.svd(Z - mus[t], full_matrices=True)
            vts[t, : len(Vt)] = Vt
            ev = torch.zeros(max(d, 3))
            ev[: len(S)] = S.pow(2)
            shares[t] = ev.cumsum(0)[:3] / ev.sum().clamp(min=1e-12)
        bases.append((mus, vts))
        heads.append({
            "head": j,
            "mass_by_relation": mass,
            "relation_fit_r2": r2,
            "relation_weights": coef,
            "context_share_min": shares.min(0).values.tolist(),
            "context_share_median": shares.median(0).values.tolist(),
        })
    rep["l0_heads"] = heads

    def reduced(k: int) -> torch.Tensor:
        Wn = G.W.clone()
        for j, (mus, vts) in enumerate(bases):
            Wf = G.W[:, :n, j].reshape(-1, d)
            U = vts[typ, :k]  # [M, k, d]
            c = torch.einsum("mkd,md->mk", U, Wf - mus[typ])
            Wn[:, :n, j] = (mus[typ] + torch.einsum("mk,mkd->md", c, U)).view(N, n, d)
        return Wn

    rep["context_agree"] = [agree(G.answer(G.resid(reduced(k)))) for k in range(min(3, d) + 1)]

    names = []
    for j, (mus, vts) in enumerate(bases):
        Wf = G.W[:, :n, j].reshape(-1, d)
        for s in range(min(2, d)):
            c = torch.einsum("md,md->m", vts[typ, s], Wf - mus[typ])
            names.append({"head": j, "number": s, "r2_within_type": {k: _r2_within(c, feats[k].reshape(-1), typ) for k in NAMING_FEATURES}})
    rep["context_names"] = names

    R0 = G.resid()
    states = []
    for fs in FEATURE_SETS:
        code = _codes(feats, fs).reshape(-1)
        Rp = R0.clone()
        Rp[:, :n] = _class_means(R0[:, :n].reshape(N * n, -1), code).view(N, n, -1)
        out = G.answer(Rp)
        states.append({"features": list(fs), "classes": int(code.unique().numel()), "agree": agree(out), "acc": acc(out)})
    rep["feature_states"] = states

    # layer 1: the readout over the bag of node states
    Rd = GraphReadout(model, cfg, R0)
    cls = cycle_class(feats)
    short = cls.amax(-1)
    rule = torch.where(short > 0, short, torch.full_like(short, 4)) - 1  # largest local cycle, else 4
    long = tgt >= 3
    A = Rd.attention()
    T = A.shape[-1]
    uni = []
    for j in range(Rd.H):
        Au = A.clone()
        Au[:, j] = 1.0 / T
        uni.append(agree(Rd.answer(A=Au)))
    flat = cls.reshape(-1)
    k2, v2 = Rd.k.clone(), Rd.v.clone()
    k2[:, :n] = _class_means(Rd.k[:, :n].reshape(N * n, -1), flat).view_as(Rd.k[:, :n])
    v2[:, :n] = _class_means(Rd.v[:, :n].reshape(N * n, -1), flat).view_as(Rd.v[:, :n])
    bag = Rd.answer(k=k2, v=v2) == ref
    rd = {
        "rebuilt_agree": agree(Rd.answer()),
        "attention_entropy": (-(A * A.clamp_min(1e-12).log()).sum(-1) / math.log(T)).mean(0).tolist(),
        "uniform_attention_agree_by_head": uni,
        "uniform_attention_agree": agree(Rd.answer(A=torch.full_like(A, 1.0 / T))),
        "cycle_class_bag": {"agree": bag.float().mean().item(), "agree_short": bag[~long].float().mean().item(),
                            "agree_long": bag[long].float().mean().item() if long.any() else None},
        "long_share": long.float().mean().item(),
        "local_rule": {"acc": acc(rule), "agree": agree(rule)},
    }
    pp = pair_program(feats)
    rd["pair_program"] = {"acc": acc(pp), "agree": agree(pp), "agree_long": (pp == ref)[long].float().mean().item() if long.any() else None}
    if cfg.mlp_dim > 0:
        # Each stand-in is fit by least squares on one half of the inputs and scored on the other.
        # linear / quadratic: the answer read straight from the MLP's normed input z (a SwiGLU unit
        # multiplies two linear reads of z). named: the MLP's output replaced by a linear function
        # of z, the local class counts and the pair tests, then read out by the network.
        perm = torch.randperm(N, generator=torch.Generator().manual_seed(0))
        tr, te = perm[: N // 2], perm[N // 2 :]
        b1, mid = model.blocks[1], Rd.mid()
        z = b1.pre_mlp_norm(mid).float()
        iu = torch.triu_indices(z.shape[1], z.shape[1])
        fit = lambda X, Y: torch.cat([X, torch.ones(N, 1)], 1) @ torch.linalg.lstsq(torch.cat([X, torch.ones(N, 1)], 1)[tr], Y[tr]).solution
        Y = F.one_hot(ref, cfg.output_size).float()
        t = pair_tests(feats)
        named = torch.cat([F.one_hot(cls.amax(-1), 4).float(), torch.stack([(cls == k).sum(1) for k in range(4)], 1).float(),
                           torch.stack([(feats["indeg"] == k).sum(1) for k in range(n + 1)], 1).float(),
                           torch.stack([t["four"] > 0, t["five"] > 0, t["n_cycle"]], 1).float()], 1)
        preds = {"linear": fit(z, Y).argmax(-1),
                 "quadratic": fit(torch.cat([z, (z[:, :, None] * z[:, None, :])[:, iu[0], iu[1]]], 1), Y).argmax(-1),
                 "named": model.unembed(model.final_norm(mid + fit(torch.cat([z, named], 1), b1.mlp(z)))).argmax(-1)}
        rd["readout_mlp_stand_in"] = {}
        for name, pred in preds.items():
            hit, lt = (pred == ref)[te], long[te]
            rd["readout_mlp_stand_in"][name] = {"agree_short": hit[~lt].float().mean().item(),
                                                "agree_long": hit[lt].float().mean().item() if lt.any() else None}
    if cfg.eot_token:
        rm = R0[:, -1].mean(0, keepdim=True).expand_as(R0[:, -1])
        qm, gm = Rd.query(rm)
        rd["eot_state_mean_agree"] = agree(Rd.answer(r=rm, q=qm, g=gm))
    rep["readout"] = rd
    return rep


def format_decompile_graph_report(rep: dict) -> str:
    n = rep["seq_len"]
    L = [f"Graph decompile: longest_cycle (n={n}), all {rep['n_inputs']:,} inputs; network acc {rep['network_acc']:.4f}"]
    L.append("  accuracy by longest cycle: " + "  ".join(f"{c}: {'-' if a is None else f'{a:.3f}'}" for c, a in rep["class_acc"].items()))
    for h in rep["l0_heads"]:
        L.append(f"  L0 h{h['head']} attention mass by relation: " + "  ".join(f"{k} {v:.3f}" for k, v in h["mass_by_relation"].items()))
        L.append(f"        logits vs relations + key-type bias: R^2 {h['relation_fit_r2']:.3f}; weights "
                 + "  ".join(f"{k} {v:+.2f}" for k, v in h["relation_weights"].items()))
        L.append("        write within token type, share on top 1/2/3 directions: min "
                 + " ".join(f"{v:.3f}" for v in h["context_share_min"]) + "  median " + " ".join(f"{v:.3f}" for v in h["context_share_median"]))
    L.append("  state (i, f(i), k context numbers per L0 head), agreement for k = 0.."
             f"{len(rep['context_agree']) - 1}: " + " ".join(f"{v:.4f}" for v in rep["context_agree"]))
    for c in rep["context_names"]:
        L.append(f"    h{c['head']} c{c['number']} R^2 within type from: " + "  ".join(f"{k} {v:.2f}" for k, v in c["r2_within_type"].items()))
    L.append("  symbolic states: each node's layer-0 residual -> its mean over inputs sharing these one-hop features")
    for s in rep["feature_states"]:
        L.append(f"    {'+'.join(s['features']):32s} {s['classes']:5d} classes  agree {s['agree']:.4f}  acc {s['acc']:.4f}")
    rd = rep.get("readout")
    if rd:
        L.append("  layer 1 readout over the bag of node states")
        L.append("    attention entropy / log T by head: " + " ".join(f"{e:.3f}" for e in rd["attention_entropy"])
                 + "; uniform attention agrees " + " ".join(f"{a:.4f}" for a in rd["uniform_attention_agree_by_head"])
                 + f" (one head at a time), {rd['uniform_attention_agree']:.4f} (all)")
        if "eot_state_mean_agree" in rd:
            L.append(f"    readout token's own layer-0 state -> its mean: agree {rd['eot_state_mean_agree']:.4f}")
        cb = rd["cycle_class_bag"]
        lo = "-" if cb["agree_long"] is None else f"{cb['agree_long']:.4f}"
        L.append(f"    nodes' layer-1 keys and values -> means by local cycle class (none/1/2/3): agree {cb['agree']:.4f}"
                 f" (longest cycle <= 3: {cb['agree_short']:.4f}; >= 4, {rd['long_share']:.1%} of inputs: {lo})")
        L.append(f"    local rule (largest local cycle class, else 4): acc {rd['local_rule']['acc']:.4f}, agrees with the network {rd['local_rule']['agree']:.4f}")
        if "pair_program" in rd:
            pp = rd["pair_program"]
            lo = "-" if pp["agree_long"] is None else f"{pp['agree_long']:.4f}"
            L.append(f"    pair program (largest local class; f^4(i) = i -> 4; f^4(i) a predecessor of i -> 5; a permutation with no"
                     f" short cycle -> n): acc {pp['acc']:.4f}, agrees {pp['agree']:.4f} (>= 4: {lo})")
        what = {"linear": "answer read linearly from its input", "quadratic": "answer read quadratically from its input",
                "named": "output linear in its input + local counts + pair tests"}
        for name, d in rd.get("readout_mlp_stand_in", {}).items():
            lo = "-" if d["agree_long"] is None else f"{d['agree_long']:.4f}"
            L.append(f"    readout MLP -> {what[name]} (held-out half): agree {d['agree_short']:.4f} (longest cycle <= 3), {lo} (>= 4)")
    return "\n".join(L)
