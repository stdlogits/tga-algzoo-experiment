"""The census: small TGA models trained on tasks chosen for what they show about how a trained
model computes, to inform shrdlu and the catalog of etaoin patterns its forms compile to
(docs/census.md).

Each entry is a task at one length and vocabulary, with the shrdlu question it bears on; each is
trained at two widths (`s`: d 8, `l`: d 32, both with 2 heads) from 3 seeds. Batches grow as the
reading raises new questions.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path

import torch

from .models import ModelConfig
from .train import TrainConfig, evaluate, load_checkpoint, train

WIDTHS = {"s": {"d_model": 8, "n_heads": 2, "mlp_dim": 16}, "l": {"d_model": 32, "n_heads": 2, "mlp_dim": 64}}
SEEDS = 3
TRAIN = {"steps": 10_000, "batch_size": 1024, "eval_every": 1000}


@dataclass(frozen=True)
class Entry:
    task: str
    n: int
    question: str
    vocab: int | None = None   # input range, when not the task's default
    layers: int = 2

    @property
    def name(self) -> str:
        v = "" if self.vocab is None else f"_v{self.vocab}"
        return f"census_{self.task}_n{self.n}{v}_L{self.layers}"

    def config(self, width: str) -> ModelConfig:
        return ModelConfig(task=self.task, seq_len=self.n, n_layers=self.layers, input_range=self.vocab,
                           **WIDTHS[width])

    def run(self, width: str, seed: int) -> str:
        return f"{self.name}_{width}_s{seed}"


BATCHES: dict[int, list[Entry]] = {
    1: [
        # selection: which idioms pick a position, and does `the` see duplicates
        Entry("argmax", 8, "selection"),
        Entry("2nd_argmax", 8, "selection"),
        Entry("argmedian", 7, "selection"),
        Entry("argsort", 6, "selection"),
        Entry("sort", 6, "selection: counting sort when n = vocab"),
        Entry("sort", 6, "selection: counting sort when n > vocab", vocab=4),
        Entry("sort", 6, "selection: counting sort when n < vocab", vocab=9),
        Entry("position_of", 6, "`first` with duplicates and absences"),
        Entry("nearest_smaller", 6, "`last` under a condition mixing position and value"),
        # aggregation: counts, means, soft against hard
        Entry("hist", 6, "aggregation"),
        Entry("count_prev", 6, "aggregation under a causal condition"),
        Entry("mode", 6, "aggregation then selection"),
        Entry("majority", 7, "soft against hard: a threshold on a mean"),
        Entry("count_distinct", 6, "two-level aggregation"),
        Entry("prefix_count", 8, "aggregation under a causal condition"),
        Entry("median", 5, "soft against hard: a value, not a position"),
        # per-position functions
        Entry("prefix_parity", 8, "per-position functions: mod 2 of a count"),
        Entry("modadd", 2, "per-position functions: (a + b) mod 17"),
        Entry("argoutlier", 6, "per-position functions: abs"),
        # gathers and iteration
        Entry("reverse", 6, "gather by position arithmetic"),
        Entry("rotate", 6, "gather by an index mixing position and value"),
        Entry("induction", 6, "gather after a match"),
        Entry("hop2", 6, "`iterate`: one gather by value"),
        Entry("hop4", 6, "`iterate`: doubling in two layers"),
        Entry("hop4", 6, "`iterate`: doubling or one step per layer", layers=3),
        Entry("hop8", 8, "`iterate`: doubling in three layers", layers=3),
        Entry("longest_cycle", 5, "`iterate` over several streams"),
        # causal state
        Entry("dyck", 8, "causal state: a running sum"),
        Entry("dyck2", 8, "causal state: a stack"),
        Entry("flip_flop", 8, "causal state: the latest write"),
        Entry("since_zero", 8, "causal state: distance to the latest reset"),
    ],
}


def entries(batches=None) -> list[Entry]:
    return [e for b, es in sorted(BATCHES.items()) if batches is None or b in batches for e in es]


def find_entry(run: str) -> Entry:
    for e in entries():
        if run.startswith(e.name + "_"):
            return e
    raise KeyError(run)


# ------------------------------------------------------------------------------------- training
_DEVICE = "cpu"


def _init_worker(devices, threads: int) -> None:
    global _DEVICE
    _DEVICE = devices.get()
    torch.set_num_threads(threads)


def train_one(job: tuple[str, str, int, str]) -> str:
    """Train one (entry, width, seed); skipped if its checkpoint exists. Returns the run directory."""
    run, width, seed, runs_dir = job
    e = find_entry(run)
    run_dir = Path(runs_dir) / run
    if (run_dir / "checkpoint.pt").exists():
        return f"{run} (exists)"
    tc = TrainConfig(**TRAIN, seed=seed, data_seed=seed, device=_DEVICE)
    out = train(e.config(width), tc, run_dir, verbose=False)
    m = out["eval_metrics"]
    return f"{run} [{_DEVICE}] " + (f"acc {m['accuracy']:.4f}" if "accuracy" in m else f"rmse {m['rmse']:.4f}")


def train_batches(batches=None, *, mps: int = 6, cpu: int = 10, threads: int = 1, runs_dir: str = "runs") -> None:
    """Train every run of the given batches on a pool of MPS and CPU workers (biggest first)."""
    jobs = [(e.run(w, s), w, s, runs_dir) for e in entries(batches) for w in WIDTHS for s in range(SEEDS)]
    jobs.sort(key=lambda j: (j[1] != "l", -find_entry(j[0]).layers))
    ctx = mp.get_context("spawn")
    devices = ctx.Manager().Queue()
    for d in ["mps"] * mps + ["cpu"] * cpu:
        devices.put(d)
    with ctx.Pool(mps + cpu, initializer=_init_worker, initargs=(devices, threads)) as pool:
        for i, r in enumerate(pool.imap_unordered(train_one, jobs), 1):
            print(f"[{i}/{len(jobs)}] {r}", flush=True)


@torch.no_grad()
def scores(batches=None, *, runs_dir: str = "runs", n_eval: int = 65_536) -> list[dict]:
    """Every trained run's accuracy (or RMSE) on one fixed evaluation set."""
    rows = []
    for e in entries(batches):
        for w in WIDTHS:
            for s in range(SEEDS):
                ck = Path(runs_dir) / e.run(w, s) / "checkpoint.pt"
                if not ck.exists():
                    continue
                model, cfg, payload = load_checkpoint(str(ck), device="cpu")
                ev = evaluate(model, cfg, n_samples=n_eval)
                rows.append({"run": e.run(w, s), "entry": e.name, "task": e.task, "width": w, "seed": s,
                             "question": e.question, "n_params": payload["n_params"],
                             **{k: ev[k] for k in ("accuracy", "rmse", "exact") if k in ev}})
    return rows


def write_scores(path: str, batches=None, runs_dir: str = "runs") -> None:
    rows = scores(batches, runs_dir=runs_dir)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rows, indent=1) + "\n")


# ------------------------------------------------------------------------------------- reading
# What an answer names: a position (attend to it) or a value (attend to a token holding it).
ANSWER_POSITION = {"argmax", "2nd_argmax", "argmedian", "argoutlier", "argsort", "position_of", "nearest_smaller"}
ANSWER_VALUE = {"sort", "reverse", "rotate", "induction", "mode", "flip_flop", "hop2", "hop3", "hop4", "hop8"}
GRAPH = {"hop2", "hop3", "hop4", "hop8", "longest_cycle", "position_of", "rotate"}   # values index positions


def _targets(cfg: ModelConfig, x: torch.Tensor) -> torch.Tensor:
    from .tasks import get_task, task_targets

    return task_targets(get_task(cfg.task), x, cfg.input_range)


@torch.no_grad()
def relations(cfg: ModelConfig, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """Named relations between a query position i and a key position j, as bool [B, n, n] (i, j):
    the conditions a shrdlu binder can state. Positional ones, value comparisons, their
    conjunctions with a side of i, and relations to the task's answer."""
    B, n = x.shape
    i = torch.arange(n)[:, None].expand(n, n)
    j = torch.arange(n)[None, :].expand(n, n)
    E = lambda t: t.expand(B, n, n)
    pos = {"j = i": i == j, "j = i-1": j == i - 1, "j = i+1": j == i + 1, "j < i": j < i, "j <= i": j <= i,
           "j > i": j > i, "j >= i": j >= i, "j = n-1-i": j == n - 1 - i, "j = 0": j == 0, "j = n-1": j == n - 1}
    R = {k: E(v[None]) for k, v in pos.items()}
    xi, xj = x[:, :, None], x[:, None, :]
    val = {"x_j = x_i": xi == xj, "x_j < x_i": xj < xi, "x_j > x_i": xj > xi}
    if cfg.input_type == "discrete":
        V = cfg.input_range
        if V <= 9:
            val.update({f"x_j = {v}": E(xj == v) for v in range(V)})
        if cfg.task in GRAPH:
            p = torch.arange(n).expand(B, n)
            for k in range(1, 8):
                p = x.gather(1, p)
                val[f"j = x^{k}(i)"] = p[:, :, None] == torch.arange(n)
            val["x_j = i"] = xj == torch.arange(n)[None, :, None]
        if cfg.task == "rotate":
            val["j = (i + x_0) mod n"] = ((torch.arange(n)[None, :] + x[:, :1]) % n)[:, :, None] == torch.arange(n)
        if cfg.task == "induction":
            prev = torch.cat([torch.full((B, 1), -1), x[:, :-1]], 1)
            val["x_(j-1) = x_i"] = prev[:, None, :] == xi
        if cfg.task == "flip_flop":
            val["x_j < 2"] = E(xj < 2)
        if V <= 9:  # the latest token at or before i, and the first anywhere, holding each value
            ar = torch.arange(n)
            for v in range(V):
                latest = torch.where(x == v, ar, -1).cummax(-1).values
                val[f"j = latest {v} <= i"] = latest[:, :, None] == ar
                first = torch.where(x == v, ar, n).amin(-1)
                val[f"j = first {v}"] = E((first[:, None] == ar)[:, None, :])
    else:
        val.update({"j = argmax": E(torch.nn.functional.one_hot(x.argmax(-1), n).bool()[:, None, :]),
                    "j = argmin": E(torch.nn.functional.one_hot(x.argmin(-1), n).bool()[:, None, :]),
                    "x_j > 0": E(xj > 0)})
    y = _targets(cfg, x)
    y = y if y.dim() == 2 else y[:, None].expand(B, n)
    if cfg.task in ANSWER_POSITION:
        val["j = answer"] = y.long()[:, :, None] == torch.arange(n)
    if cfg.task in ANSWER_VALUE:
        val["x_j = answer"] = y.long()[:, :, None] == xj
    R.update(val)
    ar = torch.arange(n)
    for p in ("j < i", "j <= i", "j > i", "j >= i"):
        for v, t in val.items():
            if not v.startswith("j = ") or "latest" in v:
                R[f"{p} & {v}"] = r = R[p] & t
                # shrdlu's `last` and `first`: the latest and the earliest key the condition picks
                if p in ("j < i", "j <= i"):
                    latest = torch.where(r, ar, -1).amax(-1, keepdim=True)
                    R[f"j = last ({p} & {v})"] = (ar == latest) & r
                if p in ("j > i", "j >= i"):
                    earliest = torch.where(r, ar, n).amin(-1, keepdim=True)
                    R[f"j = first ({p} & {v})"] = (ar == earliest) & r
    return R


CLIP = 6.0   # logits more than this below a query's best carry under e^-6 of its weight each


@torch.no_grad()
def read_heads(lst, cfg: ModelConfig, x: torch.Tensor, run=None, top: int = 3) -> list[dict]:
    """Each head's attention, read as relations between query and key: how hard it is, how much
    of its attention each relation catches beyond what uniform attention would (lift), how it
    spreads over the keys a relation picks out, and how much of its score depends on the key
    alone (salience) rather than on the pair (matching)."""
    from .asm import interpret

    run = run or interpret(lst, x)
    R = relations(cfg, x)
    n = cfg.seq_len
    out, groups = [], {}
    for l, layer in enumerate(run.layers):
        A = layer["A"]                                   # [B, H, Tq, T]
        Tq = A.shape[2]
        qs = slice(n - Tq, n)
        for h in range(lst.heads):
            a = A[:, h]                                  # [B, Tq, T]
            mx = a.max(-1).values
            ent = -(a.clamp_min(1e-12).log() * a).sum(-1) / math.log(n)
            # the head's logits up to a constant per query, with keys more than CLIP below the
            # best clipped there: softmax gives them nothing, however far below they sit
            la = a.clamp_min(1e-30).log()
            S = torch.maximum(la, la.max(-1, keepdim=True).values - CLIP)
            sal = None
            if Tq > 1:
                Sc = S - S.mean(-1, keepdim=True)
                key = Sc.mean(1, keepdim=True)
                sal = (key.expand_as(Sc).var() / Sc.var().clamp_min(1e-12)).item()
            rels = _rank_relations(a, R, qs, n, top)
            doc = {"layer": l, "head": h, "max_weight": mx.median().item(), "entropy": ent.mean().item(),
                   "salience": sal, "relations": rels}
            doc["score"] = score_anatomy(S, groups.setdefault(Tq, score_groups(cfg, x, Tq)),
                                         {k: v[:, qs] for k, v in R.items()})
            eye = torch.eye(n, dtype=torch.bool)[qs]
            self_mass = a[:, eye].mean().item() if Tq > 1 else a[:, 0, -1].mean().item()
            doc["self"] = self_mass
            if 0.2 < self_mass < 0.95:   # where the rest goes, renormalized
                off = a.masked_fill(eye, 0)
                off = off / off.sum(-1, keepdim=True).clamp_min(1e-12)
                Roff = {k: v & ~eye for k, v in R.items()}
                doc["off_self"] = _rank_relations(off, Roff, qs, n - 1, top)
            out.append(doc)
    return out


@torch.no_grad()
def score_groups(cfg: ModelConfig, x: torch.Tensor, Tq: int) -> dict[str, torch.Tensor]:
    """Pair features a head's score might be built from, each a group of regressors [B, Tq, T, k]
    over (query, key), the queries the last Tq positions: positions, each per-position variable
    at the key (`f_j`) and its equality across the pair (`f_j=f_i`), comparisons of values, and
    keys that hold the answer or that a value points to."""
    B, n = x.shape
    i = torch.arange(n - Tq, n)[:, None].expand(Tq, n)
    j = torch.arange(n)[None, :].expand(Tq, n)
    oh = lambda t, k: torch.nn.functional.one_hot(t.long(), k).double()
    E = lambda t: t.expand(B, Tq, n)[..., None].double()
    G = {"pos_j": oh(j, n)[None].expand(B, Tq, n, n), "j-i": oh(j - i + n - 1, 2 * n - 1)[None].expand(B, Tq, n, 2 * n - 1),
         "self": E(i == j), "j<=i": E(j <= i)}
    F_ = features(cfg, x)
    for name, f in F_.items():
        if name == "pos":
            continue
        fi, fj = f[:, n - Tq:, None].expand(B, Tq, n), f[:, None, :].expand(B, Tq, n)
        G[f"{name}_j"] = oh(fj, int(f.max()) + 1)
        G[f"{name}_j={name}_i"] = E(fj == fi)
    xi, xj = x[:, n - Tq:, None].expand(B, Tq, n), x[:, None, :].expand(B, Tq, n)
    if cfg.input_type == "discrete":
        V = cfg.input_range
        G["(x_i, x_j)"] = oh(xi * V + xj, V * V)
        if cfg.task in GRAPH:
            G.update({"j=x_i": E(j[None] == xi), "x_j=i": E(xj == i[None])})
        if cfg.task == "induction":
            prev = torch.cat([torch.full((B, 1), -1), x[:, :-1]], 1)
            G["x_(j-1)=x_i"] = E(prev[:, None, :] == xi)
    else:
        xi, xj = xi.double(), xj.double()
        G.update({"x_j raw": xj[..., None], "x_i*x_j": (xi * xj)[..., None], "|x_j-x_i|": (xj - xi).abs()[..., None],
                  "x_j>x_i": E(xj > xi)})
    y = _targets(cfg, x)
    yi = (y if y.dim() == 2 else y[:, None].expand(B, n))[:, n - Tq:, None].expand(B, Tq, n)
    if cfg.task in ANSWER_POSITION:
        G["j=answer_i"] = E(j[None] == yi)
    if cfg.task in ANSWER_VALUE:
        G["x_j=answer_i"] = E(xj == yi)
    return G


def score_anatomy(S: torch.Tensor, groups: dict[str, torch.Tensor], rels: dict[str, torch.Tensor] | None = None,
                  top: int = 3) -> dict:
    """How much of a head's score S [B, Tq, T], centered over keys per query (softmax ignores the
    rest), each group of pair features explains alone (R²), and the best pair among the four best
    groups and four best relations. Each relation in rels (bool [B, Tq, T]) is tried as one
    indicator named `[relation]`: a pair such as `j-i + [x_j < 2]` is recency plus a condition."""
    yc = (S - S.mean(-1, keepdim=True)).double()
    y = yc.reshape(-1)
    tot = (y ** 2).sum().clamp_min(1e-12)
    cen = {k: (g - g.mean(-2, keepdim=True)).reshape(-1, g.shape[-1]) for k, g in groups.items()}

    def col(k):
        if k in cen:
            return cen[k]
        r = rels[k[1:-1]].double()
        return (r - r.mean(-1, keepdim=True)).reshape(-1, 1)

    def r2(names):
        X = torch.cat([col(k) for k in names], 1)
        beta = torch.linalg.lstsq(X, y[:, None]).solution
        return float(1 - ((y[:, None] - X @ beta) ** 2).sum() / tot)

    single = [(r2([k]), k) for k in cen]
    width = {k: c.shape[1] for k, c in cen.items()}
    for name, r in (rels or {}).items():
        xc = r.double() - r.double().mean(-1, keepdim=True)
        den = (xc ** 2).sum() * tot
        if den > 0:
            single.append((float((xc * yc).sum() ** 2 / den), f"[{name}]"))
            width[f"[{name}]"] = 1
    single.sort(reverse=True)
    best = [k for _, k in single if k in cen][:4] + [k for _, k in single if k not in cen][:4]
    pair = max(((r2([a, b]), f"{a} + {b}") for m, a in enumerate(best) for b in best[m + 1:]), default=(0.0, ""))
    # the simplest group (fewest regressors) that explains at least 0.8 of what the best does
    simplest = min((k for v, k in single if v >= 0.8 * single[0][0]), key=lambda k: width[k])
    return {"single": single[:top], "pair": pair, "simplest": [{k: v for v, k in single}[simplest], simplest]}


def _rank_relations(a: torch.Tensor, R: dict, qs: slice, n: int, top: int) -> list[dict]:
    """The relations that catch the most of attention a [B, Tq, T] beyond what uniform attention
    over n keys would, each relation's mass, mean size and spread over its keys; relations that
    pick out the same keys as a better-ranked one are left out."""
    rels, seen = [], []
    for name, r in R.items():
        r = r[:, qs]
        size = r.float().sum(-1)
        mass = (a * r).sum(-1)
        lift = (mass - size / n).mean().item()
        rels.append((lift, name, r, mass, size))
    rels.sort(key=lambda t: -t[0])
    out = []
    for lift, name, r, mass, size in rels:
        if any(torch.equal(r, r2) for r2 in seen):
            continue
        seen.append(r)
        many = size >= 2
        spread = None
        if many.any():
            ar = (a * r)[many]
            ar = ar / ar.sum(-1, keepdim=True).clamp_min(1e-12)
            spread = (-(ar.clamp_min(1e-12).log() * ar).sum(-1) / size[many].log()).mean().item()
        out.append({"rel": name, "mass": mass.mean().item(), "size": size.mean().item(), "lift": lift,
                    "spread": spread})
        if len(out) == top:
            break
    return out


def _eta2(a: torch.Tensor, g: torch.Tensor) -> float:
    """Leave-one-out correlation ratio: the share of a's variance that the group means of g explain,
    each sample predicted by the mean of the other members of its group."""
    a, g = a.double().flatten(), g.flatten()
    _, gi = torch.unique(g, return_inverse=True)
    cnt = torch.bincount(gi).double()
    tot = torch.bincount(gi, weights=a)
    c = cnt[gi]
    pred = torch.where(c > 1, (tot[gi] - a) / (c - 1).clamp_min(1), a.mean())
    var = a.var()
    return 0.0 if var <= 0 else float(1 - ((a - pred) ** 2).mean() / var)


@torch.no_grad()
def features(cfg: ModelConfig, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-position variables to explain units by, long [B, n]: the token, its position, its rank or
    count, the running count of ones, and the answer (at every token, or the last token's
    broadcast)."""
    B, n = x.shape
    F_ = {"pos": torch.arange(n).expand(B, n)}
    if cfg.input_type == "discrete":
        F_["x"] = x
        F_["hist"] = (x[:, :, None] == x[:, None, :]).sum(-1)
        earlier = torch.ones(n, n, dtype=torch.bool).tril(-1)
        F_["count_prev"] = ((x[:, :, None] == x[:, None, :]) & earlier).sum(-1)
        F_["ones<=i"] = (x == 1).long().cumsum(-1)
        if cfg.input_range == 2:
            F_["parity<=i"] = F_["ones<=i"] % 2
        if cfg.task in ("dyck", "dyck2"):
            F_["depth"] = torch.where(x % 2 == 0, 1, -1).cumsum(-1) + n   # shifted to be >= 0
        if cfg.task in GRAPH:
            p = torch.arange(n).expand(B, n)
            for k in range(1, 5):
                p = x.gather(1, p)
                if k in (1, 2, 4):
                    F_[f"x^{k}(i)"] = p
    else:
        q = torch.quantile(x.flatten()[:100_000], torch.linspace(0, 1, 11)[1:-1])
        F_["x"] = torch.bucketize(x, q)
        F_["rank"] = x.argsort(-1).argsort(-1)
    y = _targets(cfg, x)
    if y.is_floating_point():
        q = torch.quantile(y.flatten(), torch.linspace(0, 1, 11)[1:-1])
        y = torch.bucketize(y, q)
    F_["answer"] = y if y.dim() == 2 else y[:, None].expand(B, n)
    return F_


@torch.no_grad()
def read_units(lst, cfg: ModelConfig, x: torch.Tensor, names: list[str], run=None) -> dict[str, dict]:
    """For each named OV or MLP unit: its gate's regime (how often fully open or shut) and the
    per-position variables, alone and in pairs, that explain its activation."""
    from .asm import interpret

    run = run or interpret(lst, x)
    F_ = features(cfg, x)
    pairs = [(a, b) for k, a in enumerate(F_) for b in list(F_)[k + 1:]]
    n = cfg.seq_len
    out = {}
    for name in names:
        layer, kind, idx = name.split()
        if kind == "QK":
            continue
        l = int(layer[1:])
        act = run.units[name]                            # [B, Tq]
        Tq = act.shape[1]
        r = run.resid[f"L{l} {'mlp' if kind == 'MLP' else 'attn'}"][:, -Tq:]
        nr = r / torch.sqrt(r.pow(2).mean(-1, keepdim=True) + 1e-6)
        if kind == "MLP":
            g = nr @ torch.as_tensor(lst.mlp[l, int(idx), 0], dtype=nr.dtype)
            regime = {"on": (g > 2).float().mean().item(), "off": (g < -2).float().mean().item()}
        else:
            h, c = map(int, idx.split("."))
            g = nr @ torch.as_tensor(lst.ov[l, h, c, 0], dtype=nr.dtype)
            regime = {"open": (g > 3).float().mean().item(), "shut": (g < -3).float().mean().item()}
        f = {k: v[:, n - Tq:] for k, v in F_.items()}
        single = sorted(((_eta2(act, v), k) for k, v in f.items()), reverse=True)
        double = sorted(((_eta2(act, f[a] * 1000 + f[b]), f"{a}, {b}") for a, b in pairs), reverse=True)
        out[name] = {"regime": regime, "best": single[:2], "pair": double[0]}
    return out


READS = "data/summary/census"


def read_one(job: tuple) -> str:
    """Read one trained run into <out_dir>/<run>.json: its score, heads, circuit and circuit units.
    With redo, an existing read's circuit is kept and everything else is read again."""
    run_name, runs_dir, threads, out_dir, *rest = job
    redo = bool(rest and rest[0])
    torch.set_num_threads(threads)
    out = Path(out_dir) / f"{run_name}.json"
    if out.exists() and not redo:
        return f"{run_name} (exists)"
    import numpy as np

    from .asm import disassemble, interpret
    from .tasks import sample_batch, step_generator
    from .unit_graph import unit_graph

    model, cfg, payload = load_checkpoint(str(Path(runs_dir) / run_name / "checkpoint.pt"), device="cpu")
    lst = disassemble(model, np.eye(cfg.d_model))       # unit names and circuits don't depend on the frame
    x, _ = sample_batch(cfg.task, cfg.seq_len, 4096, generator=step_generator(515_151, 0), input_range=cfg.input_range)
    run = interpret(lst, x)
    old = json.loads(out.read_text()) if out.exists() else {}
    if "circuit" in old:   # the circuit is the slow part, and the reader's changes don't touch it
        circuit, ev = old["circuit"], {k: old[k] for k in ("accuracy", "rmse") if k in old}
    else:
        ev = evaluate(model, cfg, n_samples=65_536)
        g = unit_graph(lst, cfg, x=x[:2048])
        circuit = {k: g[k] for k in ("n_units", "circuit_agree", "nodes", "edges")}
    kept = [nd["name"] for nd in circuit["nodes"]]
    doc = {"run": run_name, "entry": find_entry(run_name).name, "task": cfg.task, "n": cfg.seq_len,
           "vocab": cfg.input_range, "d": cfg.d_model, "layers": cfg.n_layers, "n_params": payload["n_params"],
           **{k: ev[k] for k in ("accuracy", "rmse") if k in ev},
           "heads": read_heads(lst, cfg, x, run), "circuit": circuit, "units": read_units(lst, cfg, x, kept, run)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc) + "\n")
    return run_name


def read_batches(batches=None, *, workers: int = 14, threads: int = 1, runs_dir: str = "runs", out_dir: str = READS,
                 redo: bool = False) -> None:
    jobs = [(e.run(w, s), runs_dir, threads, out_dir, redo) for e in entries(batches) for w in WIDTHS for s in range(SEEDS)
            if (Path(runs_dir) / e.run(w, s) / "checkpoint.pt").exists()]
    jobs.sort(key=lambda j: "_l_" not in j[0])
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(read_one, jobs), 1):
            print(f"[{i}/{len(jobs)}] {r}", flush=True)


def _style(h: dict) -> str:
    """hard (its median query puts over 0.9 on one key), uniform (entropy at least 0.93 of the
    most), or soft."""
    return "hard" if h["max_weight"] > 0.9 else "uniform" if h["entropy"] >= 0.93 else "soft"


def _rels(rs: list[dict]) -> str:
    return " · ".join(f"`{r['rel']}` {r['mass']:.2f} on {r['size']:.1f}"
                      + ("" if r["spread"] is None else f" (spread {r['spread']:.2f})") for r in rs)


def _head_line(h: dict) -> str:
    style = _style(h)
    sal = "" if h["salience"] is None else f", salience {h['salience']:.2f}"
    line = (f"  - L{h['layer']}.{h['head']} {style} (max {h['max_weight']:.2f}, entropy {h['entropy']:.2f}{sal}): "
            f"{_rels(h['relations'])}")
    if "simplest" in h.get("score", {}):
        sc = h["score"]
        line += ("\n    - score: " + " · ".join(f"{k} {v:.2f}" for v, k in sc["single"])
                 + f" · ({sc['pair'][1]}) {sc['pair'][0]:.2f}; simplest {sc['simplest'][1]}; {head_kind(h)}")
    if "off_self" in h:
        line += f"\n    - {h['self']:.2f} on itself; the rest: {_rels(h['off_self'])}"
    return line


def _unit_line(name: str, u: dict, node: dict) -> str:
    reg = ", ".join(f"{k} {v:.2f}" for k, v in u["regime"].items())
    best = " · ".join(f"{f} {e:.2f}" for e, f in u["best"])
    return f"  - {name} (inside {node['inside']:.2f}; {reg}): {best} · ({u['pair'][1]}) {u['pair'][0]:.2f}"


def page(batches=None, *, reads_dir: str = READS, top_units: int = 6) -> str:
    """The batch's reads as markdown, an entry at a time, every seed of each width."""
    lines = []
    for e in entries(batches):
        lines += [f"## {e.name[len('census_'):]}", "", f"*{e.question}*", ""]
        for w in WIDTHS:
            for s in range(SEEDS):
                p = Path(reads_dir) / f"{e.run(w, s)}.json"
                if not p.exists():
                    continue
                d = json.loads(p.read_text())
                c = d["circuit"]
                score = f"acc {d['accuracy']:.4f}" if "accuracy" in d else f"rmse {d['rmse']:.4f}"
                lines.append(f"- **{w} s{s}** (d {d['d']}, {d['n_params']} params): {score}; circuit "
                             f"{len(c['nodes'])} of {c['n_units']} units at {c['circuit_agree']:.3f}")
                lines += [_head_line(h) for h in d["heads"]]
                nodes = sorted((nd for nd in c["nodes"] if "QK" not in nd["name"]), key=lambda nd: -nd["inside"])
                lines += [_unit_line(nd["name"], d["units"][nd["name"]], nd) for nd in nodes[:top_units]]
        lines.append("")
    return "\n".join(lines)


POSITIONAL = {"pos_j", "j-i", "self", "j<=i"}


def _kind_of(g: str) -> str:
    """The kind of computation a score group or relation names, in shrdlu's terms."""
    r = g.strip("[]")
    if g.startswith("["):
        if any(t in r for t in ("x^", "mod n", "answer", "x_j = i")):
            return "address"
        if r.startswith(("j = last", "j = first", "j = latest")):
            return "last/first"
        if "x_j = x_i" in r or "x_(j-1) = x_i" in r:
            return "match"
        if "x_j < x_i" in r or "x_j > x_i" in r:
            return "comparison"
        if "x_j" in r or r.startswith("j = arg"):
            return "salience"
        return "positional"
    if g in POSITIONAL:
        return "positional"
    if g in ("j=x_i", "x_j=i", "j=answer_i", "x_j=answer_i"):
        return "address"
    if g == "|x_j-x_i|" or g.startswith("x decile_j="):
        return "similarity"
    if g in ("x_j>x_i", "x_i*x_j"):
        return "comparison"
    if g == "(x_i, x_j)":
        return "value table"
    if "=" in g:
        return "match"
    return "salience"


def head_kind(h: dict) -> str:
    """A head's kind from its read: how hard it is, and the simplest score group or relation that
    explains at least 0.8 of what the best one does (mixed: nothing explains 0.3)."""
    style = _style(h)
    if style == "uniform":
        return "uniform"
    if "simplest" not in h.get("score", {}):
        return f"{style} unread"
    sc = h["score"]
    if sc["single"][0][0] < 0.3:
        if sc["pair"][0] >= 0.5:   # nothing alone, but two together
            a, b = sc["pair"][1].split(" + ", 1)
            ka, kb = sorted({_kind_of(a), _kind_of(b)})
            return f"{style} {ka} + {kb}" if ka != kb else f"{style} {ka}"
        return f"{style} mixed"
    return f"{style} {_kind_of(sc['simplest'][1])}"


def table(batches=None, *, reads_dir: str = READS) -> str:
    """One row per entry: accuracy (or RMSE) and circuit size at each width over its seeds, and its
    heads' kinds layer by layer, tallied over seeds; then a tally of every head's kind."""
    from collections import Counter

    lines = ["| entry | score s / l | circuit units s / l | heads, d 32 | heads, d 8 |", "|---|---|---|---|---|"]
    tally: Counter = Counter()
    for e in entries(batches):
        score, size, kinds = {}, {}, {}
        for w in WIDTHS:
            docs = [json.loads(p.read_text()) for s in range(SEEDS)
                    if (p := Path(reads_dir) / f"{e.run(w, s)}.json").exists()]
            if not docs:
                continue
            key = "accuracy" if "accuracy" in docs[0] else "rmse"
            vals = [d[key] for d in docs]
            score[w] = f"{min(vals):.3f}" if max(vals) - min(vals) < 0.0015 else f"{min(vals):.3f}–{max(vals):.3f}"
            if key == "rmse":
                score[w] = "RMSE " + score[w]
            size[w] = "/".join(str(len(d["circuit"]["nodes"])) for d in docs) + f" of {docs[0]['circuit']['n_units']}"
            by_layer: dict[int, Counter] = {}
            for d in docs:
                for h in d["heads"]:
                    k = head_kind(h)
                    tally[k] += 1
                    by_layer.setdefault(h["layer"], Counter())[k] += 1
            kinds[w] = "<br>".join(f"L{l}: " + ", ".join(f"{k} {c}" for k, c in by.most_common())
                                   for l, by in sorted(by_layer.items()))
        lines.append(f"| {e.name[len('census_'):]} | {score.get('s', '')} / {score.get('l', '')} "
                     f"| {size.get('s', '')} / {size.get('l', '')} | {kinds.get('l', '')} | {kinds.get('s', '')} |")
    lines += ["", "| kind | heads |", "|---|---|"] + [f"| {k} | {v} |" for k, v in tally.most_common()]
    return "\n".join(lines)
