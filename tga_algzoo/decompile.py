"""Decompile two-layer TGA pointer organisms into short programs.

A selection task (`argmax`, `2nd_argmax`, `argmedian`) answers with a position;
`median` answers with the value at one position, or the mean of two for even n.
Either way the answer is a set of k pointed tokens (k = 2 only for even-n
median). The network's own answer set is its argmax position, or for `median`
the k tokens adjacent in sorted order whose mean is nearest its output.

These reads replace the network piece by piece with simpler stand-ins and check
each one against the network's own answers. No step uses task labels; accuracy
(or RMSE for `median`) is reported alongside agreement only to show what each
stand-in costs.

1. Layer 0 is position-free. Each value token's q, k, v and output gate are
   replaced by their average over the n positions (`Decompiler.l0_parts`); the
   EOT token, if any, stays a layer-0 key (a sink).
2. Each layer-0 head writes one number per token. Within a narrow bin of the
   token's own value x, the head's write varies along one direction u_h(x), so
   the write is a_h(x) + c_h u_h(x). The number c_h is the token's context, a
   kernel average over the other values, and the token's state is (x, pos, c).
3. The readout query is constant (its mean over inputs).
4. The answer is the top-k of one layer-1 head's score, the pointer head: the
   head whose attention argmax is most often in the network's answer set. For
   `median` the program's output is the mean value of the k pointed tokens.
5. With one layer-0 head, the pointer score over (x, c) is a ridge along a line
   c = alpha x + beta. With z = c - (alpha x + beta), the answer is the k tokens
   with the smallest |z_i|.
   With more than one context number (two heads, or a head that writes two), the ridge is a
   unit ridge: z = l . u + beta + sum_k a_k silu(W_k . u + b_k) over u = (c, x), with the fewest
   units K (0 to 3) that match the best K's held-out agreement to within 0.003, fit to the
   network's answers (`fit_unit_ridge`).
6. With one context number, z has a translation-invariant closed form in the gaps d_ij = x_j - x_i:

       z_i = sum_j w_ij psi_ij / sum_j w_ij
       log w_ij = kappa exp(-(d_ij - mu)^2 / (2 sig^2))     (j != i)
       psi_ij   = A tanh(d_ij / tau) + B d_ij + C            (j != i)
       log w_ii = ls,  psi_ii = ps

   fit by least squares to the network's z, weighted toward the ridge, from a
   few starts; the start kept is the one whose argmin |z| agrees most with the
   network's answers on held-out inputs.

`unit_reads` asks the cleanliness question unit by unit: how much of each QK,
OV and MLP unit is a function of the token's value, of its state (x, pos, c),
or (at the readout) of the position the pointer selects.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .models import ModelConfig, TGATransformer
from .tasks import get_task

SELECTION_TASKS = ("argmax", "2nd_argmax", "argmedian")
POINTER_TASKS = SELECTION_TASKS + ("median",)
CLOSED_FORM_INITS = (
    dict(kappa=2.4, mu=0.6, sig=0.7, A=1.0, tau=0.35, B=0.7, C=0.5, ls=0.3, ps=8.0),
    dict(kappa=2.4, mu=0.6, sig=0.7, A=2.0, tau=0.5, B=0.3, C=0.5, ls=0.8, ps=1.0),
    dict(kappa=2.0, mu=0.8, sig=1.0, A=1.0, tau=0.3, B=1.0, C=0.0, ls=1.0, ps=12.0),
)


def _rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), None, eps)


def _with_mlp(block, r: torch.Tensor) -> torch.Tensor:
    """r plus the block's MLP write (attention-only blocks have none)."""
    return r if block.mlp is None else r + block.mlp(block.pre_mlp_norm(r))


def _agree(pred: torch.Tensor, ref: torch.Tensor) -> float:
    """Share of rows where pred equals ref (whole rows for answer-set masks)."""
    eq = pred == ref
    return (eq.all(-1) if eq.dim() > 1 else eq).float().mean().item()


def _rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a - b).pow(2).mean().sqrt().item()


def n_pointed(cfg: ModelConfig) -> int:
    """How many tokens the answer points at: two for even-n median, else one."""
    return 2 if cfg.task == "median" and cfg.seq_len % 2 == 0 else 1


def top_mask(s: torch.Tensor, k: int) -> torch.Tensor:
    """[N, n] bool: the k largest entries of each row of s."""
    return torch.zeros_like(s, dtype=torch.bool).scatter_(1, s.topk(k, 1).indices, True)


def output_tokens(x: torch.Tensor, y: torch.Tensor, k: int) -> torch.Tensor:
    """[N, n] bool: the k tokens adjacent in sorted order whose mean value is nearest y."""
    xs, order = x.sort(-1)
    j = (xs.unfold(-1, k, 1).mean(-1) - y[:, None]).abs().argmin(-1)
    return torch.zeros_like(x, dtype=torch.bool).scatter_(1, order.gather(1, j[:, None] + torch.arange(k)), True)


def binned_r2(y: torch.Tensor, *keys: torch.Tensor, bins: int = 40) -> float:
    """Held-out R^2 of E[y | keys], each float key cut into quantile bins (integer keys used as-is).

    Cell means come from a random half of the samples and are scored on the other half (an empty
    cell predicts the overall mean), so adding variables cannot raise R^2 by fitting noise.
    """
    codes = torch.zeros_like(y, dtype=torch.long)
    mult = 1
    for k in keys:
        if k.dtype in (torch.long, torch.int64):
            c = k - k.min()
            nb = int(c.max()) + 1
        else:
            sub = k[torch.randperm(len(k), generator=torch.Generator().manual_seed(0))[:200_000]].float()
            c = torch.bucketize(k.float().contiguous(), torch.quantile(sub, torch.linspace(0, 1, bins + 1)[1:-1]))
            nb = bins
        codes = codes + c * mult
        mult *= nb
    y = y.float()
    perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(1))
    tr, te = perm[: len(y) // 2], perm[len(y) // 2 :]
    s = torch.zeros(mult).index_add_(0, codes[tr], y[tr])
    cnt = torch.zeros(mult).index_add_(0, codes[tr], torch.ones_like(y[tr]))
    mean = torch.where(cnt > 0, s / cnt.clamp(min=1), y[tr].mean())
    resid = y[te] - mean[codes[te]]
    return 1.0 - resid.pow(2).mean().item() / max(y[te].var().item(), 1e-12)


class Decompiler:
    """Position-free layer 0, per-head context numbers, and a constant readout query.

    Each layer-0 head h keeps k_h directions per value bin: one if its top direction carries at
    least `share_min` of the write's variance in every bin, else two. The context c stacks the
    kept numbers of all heads, `slot_head` naming the head of each.
    """

    @torch.no_grad()
    def __init__(
        self,
        model: TGATransformer,
        cfg: ModelConfig,
        *,
        n_fit: int = 100_000,
        n_bins: int = 160,
        share_min: float = 0.99,
        seed: int = 0,
    ) -> None:
        if cfg.arch != "tga" or cfg.n_layers != 2 or not cfg.pos_embed or cfg.task not in POINTER_TASKS:
            raise ValueError("decompile reads two-layer TGA models with position embeddings on pointer tasks")
        self.m, self.cfg = model, cfg
        self.n, self.d = cfg.seq_len, cfg.d_model
        a0 = model.blocks[0].attn
        self.H0, self.dh = a0.n_heads, a0.head_dim
        self.P = model.pos_embed.weight[: self.n].detach()
        self.w = model.val_embed.weight.detach().squeeze(-1)
        self.Wo = [a0.o_proj.weight[:, h * self.dh : (h + 1) * self.dh] for h in range(self.H0)]

        x = torch.randn(n_fit, self.n, generator=torch.Generator().manual_seed(seed))
        O = self.l0_writes(x)  # [N, n, H0, d]
        X = x.reshape(-1)
        self.edges = torch.quantile(X[:400_000], torch.linspace(0, 1, n_bins + 1)[1:-1])
        b = torch.bucketize(X, self.edges)
        mus = torch.zeros(n_bins, self.H0, self.d)
        dirs = torch.zeros(n_bins, self.H0, 2, self.d)
        self.share = torch.zeros(n_bins, self.H0, 2)  # cumulative share of the top 1 and top 2 directions
        for h in range(self.H0):
            Oh = O[:, :, h].reshape(-1, self.d)
            prev = None
            for k in range(n_bins):
                Z = Oh[b == k]
                mu = Z.mean(0)
                ev, evec = torch.linalg.eigh((Z - mu).T @ (Z - mu))
                u = evec[:, [-1, -2]].T.clone()
                if prev is not None:
                    u = u * torch.sign((u * prev).sum(-1, keepdim=True) + 1e-12)
                prev = u
                mus[k, h], dirs[k, h] = mu, u
                tot = ev.sum().clamp(min=1e-12)
                self.share[k, h] = torch.stack([ev[-1], ev[-1] + ev[-2]]) / tot
        self.k_head = [1 if self.share[:, h, 0].min() >= share_min else 2 for h in range(self.H0)]
        self.slot_head = [h for h in range(self.H0) for _ in range(self.k_head[h])]
        self.U = torch.stack([dirs[:, h, j] for h in range(self.H0) for j in range(self.k_head[h])], 1)  # [NB, S, d]
        self.A = torch.zeros(n_bins, self.d)
        for h in range(self.H0):
            Uh = dirs[:, h, : self.k_head[h]]
            self.A += mus[:, h] - torch.einsum("bkd,bk->bd", Uh, torch.einsum("bkd,bd->bk", Uh, mus[:, h]))
        # sign convention: within each bin, each context number rises with the token's rank index
        c = self.contexts(x)[0]
        rank = _ranks(x).reshape(-1).float()
        for s_ in range(len(self.slot_head)):
            cs = c[..., s_].reshape(-1)
            for k in range(n_bins):
                sel = b == k
                if torch.corrcoef(torch.stack([cs[sel], rank[sel]]))[0, 1] < 0:
                    self.U[k, s_] = -self.U[k, s_]

        _, cache = model.forward_with_cache(x[:50_000])
        q = cache.layers[-1].q[:, cfg.total_seq_len - 1].float()  # [N, H1, dh]
        self.qbar = q.mean(0)
        self.q_spread = (q.std(0).norm(dim=-1) / self.qbar.norm(dim=-1).clamp(min=1e-12)).tolist()

    # ---- layer 0 as a function of values alone ----
    def l0_parts(self, x: torch.Tensor):
        """q, k, v, gate of a value token as functions of its value: averaged over the n positions."""
        a0 = self.m.blocks[0].attn
        h = self.m.blocks[0].pre_attn_norm(x[..., None, None] * self.w + self.P)  # [..., n_pos, d]
        sh = h.shape[:-1]
        q = _rms(F.silu(a0.q_proj(h).view(*sh, self.H0, self.dh))) * a0.q_norm
        k = _rms(F.silu(a0.k_proj(h).view(*sh, a0.n_kv_heads, self.dh))).repeat_interleave(a0.kv_repeat, -2)
        v = a0.v_proj(h).view(*sh, a0.n_kv_heads, self.dh).repeat_interleave(a0.kv_repeat, -2)
        g = torch.sigmoid(a0.gate_proj(h)).view(*sh, self.H0, self.dh)
        return q.mean(-3), k.mean(-3), v.mean(-3), g.mean(-3)

    def _eot_kv(self):
        a0 = self.m.blocks[0].attn
        h = self.m.blocks[0].pre_attn_norm(self.m.eot_embed.reshape(-1) + self.m.pos_embed.weight[self.n])
        k = _rms(F.silu(a0.k_proj(h).view(a0.n_kv_heads, self.dh))).repeat_interleave(a0.kv_repeat, 0)
        v = a0.v_proj(h).view(a0.n_kv_heads, self.dh).repeat_interleave(a0.kv_repeat, 0)
        return k, v

    def l0_writes(self, x: torch.Tensor) -> torch.Tensor:
        """[N, n, H0, d]: each layer-0 head's write to the residual at each value token."""
        q, k, v, g = self.l0_parts(x)
        if self.cfg.eot_token and not self.cfg.eot_hidden:  # a hidden EOT is no key for value tokens
            ke, ve = self._eot_kv()
            k = torch.cat([k, ke.expand(k.shape[0], 1, *ke.shape)], 1)
            v = torch.cat([v, ve.expand(v.shape[0], 1, *ve.shape)], 1)
        p = (torch.einsum("bihc,bjhc->bhij", q, k) / math.sqrt(self.dh)).softmax(-1)
        m = torch.einsum("bhij,bjhc->bihc", p, v)
        return torch.stack([(g[:, :, h] * m[:, :, h]) @ self.Wo[h].T for h in range(self.H0)], 2)

    def contexts(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """c [N, n, S] (each head's write along its kept value-bin directions) and the bin index."""
        O = self.l0_writes(x)
        b = torch.bucketize(x, self.edges)
        c = torch.stack([(O[:, :, h] * self.U[b, s_]).sum(-1) for s_, h in enumerate(self.slot_head)], -1)
        return c, b

    # ---- everything downstream as a function of the state (x, pos, c) ----
    def resid(self, x: torch.Tensor, c: torch.Tensor, b: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        P = self.P[: x.shape[-1]] if pos is None else self.P[pos]
        r = x[..., None] * self.w + P + self.A[b]
        r = r + sum(c[..., s_ : s_ + 1] * self.U[b, s_] for s_ in range(len(self.slot_head)))
        b0 = self.m.blocks[0]
        return _with_mlp(b0, r)

    def eot_resid(self, x: torch.Tensor) -> torch.Tensor:
        """[N, d] the EOT token's residual after layer 0, from position-free layer 0: its constant
        query and gate attend over the value tokens' keys and values and the EOT's own."""
        a0, b0 = self.m.blocks[0].attn, self.m.blocks[0]
        e = self.m.eot_embed.reshape(-1) + self.m.pos_embed.weight[self.n]
        h = b0.pre_attn_norm(e)
        qe = _rms(F.silu(a0.q_proj(h).view(self.H0, self.dh))) * a0.q_norm
        ge = torch.sigmoid(a0.gate_proj(h)).view(self.H0, self.dh)
        _, k, v, _ = self.l0_parts(x)
        ke, ve = self._eot_kv()
        k = torch.cat([k, ke.expand(k.shape[0], 1, *ke.shape)], 1)
        v = torch.cat([v, ve.expand(v.shape[0], 1, *ve.shape)], 1)
        p = (torch.einsum("hc,bjhc->bhj", qe, k) / math.sqrt(self.dh)).softmax(-1)
        m = torch.einsum("bhj,bjhc->bhc", p, v)
        r = e + sum((ge[h] * m[:, h]) @ self.Wo[h].T for h in range(self.H0))
        return _with_mlp(b0, r)

    def stack(self, x: torch.Tensor, c: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """[N, T, d] residuals after layer 0 rebuilt from the reduced states (and the EOT's)."""
        R = self.resid(x, c, b)
        return torch.cat([R, self.eot_resid(x)[:, None]], 1) if self.cfg.eot_token else R

    def readout(self, x: torch.Tensor, c: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """The network's output computed from the reduced states: layer 1 and the readout run on them."""
        return self.m.unembed(self.m.final_norm(self.m.blocks[1](self.stack(x, c, b))[:, -1]))

    def query(self, x: torch.Tensor, c: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """[N, H1, dh] the readout query computed from the readout token's reduced residual."""
        b1, a1 = self.m.blocks[1], self.m.blocks[1].attn
        r = self.stack(x, c, b)[:, -1]
        return _rms(F.silu(a1.q_proj(b1.pre_attn_norm(r)).view(-1, a1.n_heads, a1.head_dim))) * a1.q_norm

    def scores(self, r: torch.Tensor, q: torch.Tensor | None = None) -> torch.Tensor:
        """[..., H1] each layer-1 head's readout score for a token with residual r, under the constant
        query, or under per-input queries q [N, H1, dh] (r then [N, n, d])."""
        b1, a1 = self.m.blocks[1], self.m.blocks[1].attn
        k = _rms(F.silu(a1.k_proj(b1.pre_attn_norm(r)).view(*r.shape[:-1], a1.n_kv_heads, a1.head_dim)))
        k = k.repeat_interleave(a1.kv_repeat, -2)
        q = self.qbar if q is None else q[:, None]
        return (k * q).sum(-1) / math.sqrt(a1.head_dim)


def _ranks(x: torch.Tensor) -> torch.Tensor:
    order = x.argsort(-1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(x.shape[-1]).expand_as(order))
    return rank


@torch.no_grad()
def run_position_free_l0(model: TGATransformer, cfg: ModelConfig, x: torch.Tensor) -> torch.Tensor:
    """The network's logits with layer-0 q, k, v and gate of value tokens averaged over positions."""
    n = cfg.seq_len
    h = model._embed_inputs(x)
    B, T, _ = h.shape
    b0, a0 = model.blocks[0], model.blocks[0].attn
    H, dh = a0.n_heads, a0.head_dim

    def parts(z):
        sh = z.shape[:-1]
        q = _rms(F.silu(a0.q_proj(z).view(*sh, H, dh))) * a0.q_norm
        k = _rms(F.silu(a0.k_proj(z).view(*sh, a0.n_kv_heads, dh))).repeat_interleave(a0.kv_repeat, -2)
        v = a0.v_proj(z).view(*sh, a0.n_kv_heads, dh).repeat_interleave(a0.kv_repeat, -2)
        g = torch.sigmoid(a0.gate_proj(z)).view(*sh, H, dh)
        return [q, k, v, g]

    real = parts(b0.pre_attn_norm(h))
    e = x[..., None, None] * model.val_embed.weight.squeeze(-1) + model.pos_embed.weight[:n]
    marg = [t.mean(2) for t in parts(b0.pre_attn_norm(e))]
    for t, mt in zip(real, marg):
        t[:, :n] = mt
    q, k, v, g = real
    s = torch.einsum("bihc,bjhc->bhij", q, k) / math.sqrt(dh)
    if a0.block is not None:
        s = s.masked_fill(a0.block, float("-inf"))
    p = s.softmax(-1)
    o = torch.einsum("bhij,bjhc->bihc", p, v)
    r = h + a0.o_proj((g * o).reshape(B, T, -1))
    r = _with_mlp(b0, r)
    r = model.blocks[1](r)
    return model.unembed(model.final_norm(r[:, -1]))


@torch.no_grad()
def ridge_line(D: Decompiler, head: int, x: torch.Tensor, c: torch.Tensor, ans: torch.Tensor, *, nx: int = 241, nc: int = 241):
    """Fit the pointer score's ridge c*(x) on a position-averaged (x, c) grid; return alpha, beta.

    The line is fit over the central 95% of the values of the tokens the network answers with
    (`ans`, an [N, n] answer-set mask).
    """
    gx = torch.linspace(-4.0, 4.0, nx)
    lo, hi = torch.quantile(c[..., 0].reshape(-1)[:200_000], torch.tensor([0.0005, 0.9995]))
    gc = torch.linspace(float(lo - 0.1 * (hi - lo)), float(hi + 0.1 * (hi - lo)), nc)
    X, C = torch.meshgrid(gx, gc, indexing="ij")
    xs, cs = X.reshape(-1), C.reshape(-1, 1)
    b = torch.bucketize(xs, D.edges)
    T = torch.stack([D.scores(D.resid(xs, cs, b, pos=torch.full_like(b, p)))[:, head] for p in range(D.n)]).mean(0)
    cstar = gc[T.view(nx, nc).argmax(1)]
    xa = x[ans]
    lo_x, hi_x = torch.quantile(xa[:200_000], torch.tensor([0.025, 0.975]))
    sel = (gx >= lo_x) & (gx <= hi_x)
    A = torch.stack([gx[sel], torch.ones(int(sel.sum()))], 1)
    alpha, beta = torch.linalg.lstsq(A, cstar[sel, None]).solution.squeeze(1).tolist()
    return alpha, beta


def soft_pointer(x: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """The mean value under softmax(logits) over tokens."""
    return (logits.softmax(-1) * x).sum(-1)


def fit_ridge_temperature(x: torch.Tensor, z: torch.Tensor, y: torch.Tensor) -> float:
    """lambda minimizing the squared error of soft_pointer(x, -lambda z^2) to y, by grid search."""
    grid = torch.logspace(-1, 3, 161)
    err = torch.stack([(soft_pointer(x, -lam * z.pow(2)) - y).pow(2).mean() for lam in grid])
    return grid[err.argmin()].item()


def closed_form_z(x: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    """z_i from the nine-number closed form (see module docstring)."""
    d = x[:, None, :] - x[:, :, None]  # d[b, i, j] = x_j - x_i
    eye = torch.eye(x.shape[-1], dtype=torch.bool, device=x.device)
    logw = p["kappa"] * torch.exp(-(d - p["mu"]).pow(2) / (2 * p["sig"].pow(2)))
    psi = p["A"] * torch.tanh(d / p["tau"]) + p["B"] * d + p["C"]
    logw = torch.where(eye, p["ls"], logw)
    psi = torch.where(eye, p["ps"], psi)
    return (logw.softmax(-1) * psi).sum(-1)


def fit_closed_form(
    x: torch.Tensor,
    z: torch.Tensor,
    ref: torch.Tensor,
    *,
    k: int = 1,
    steps: int = 3000,
    batch: int = 4096,
    ridge_width: float = 0.5,
    seed: int = 0,
) -> tuple[dict[str, float], float]:
    """Fit the closed form to z on sequences x from each start in CLOSED_FORM_INITS.

    The loss weights tokens near the ridge (|z| small), where the answer is decided. The start
    kept is the one whose answer, the k tokens of smallest |z|, agrees most with `ref` (the
    network's answer-set mask) on the last fifth of x, which the fit does not see. Returns the
    parameters and that agreement.
    """
    n_hold = max(1, len(x) // 5)
    xf, zf, xh, rh = x[:-n_hold], z[:-n_hold], x[-n_hold:], ref[-n_hold:]
    wf = 1.0 + 4.0 * torch.exp(-zf.pow(2) / (2 * ridge_width**2))
    best: tuple[dict[str, float], float] | None = None
    for start in CLOSED_FORM_INITS:
        raw = {k: torch.tensor(math.log(v) if k in ("sig", "tau") else v, requires_grad=True) for k, v in start.items()}

        def params():
            return {k: (v.exp() if k in ("sig", "tau") else v) for k, v in raw.items()}

        opt = torch.optim.Adam(list(raw.values()), lr=0.02)
        gen = torch.Generator().manual_seed(seed)
        for _ in range(steps):
            idx = torch.randint(0, len(xf), (batch,), generator=gen)
            loss = (wf[idx] * (closed_form_z(xf[idx], params()) - zf[idx]).pow(2)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            p = params()
            agree = _agree(top_mask(-closed_form_z(xh, p).abs(), k), rh)
        if best is None or agree > best[1]:
            best = ({k: v.item() for k, v in p.items()}, agree)
    return best


UNIT_RIDGE_K = (0, 1, 2, 3)


def unit_ridge_z(u: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    """z = l . u + beta + sum_k a_k silu(W_k . u + b_k) for token features u [..., F] = (c, x)."""
    z = u @ p["lin"] + p["beta"]
    return z + F.silu(u @ p["W"].T + p["b"]) @ p["a"] if p["a"].numel() else z


def fit_unit_ridge(
    u: torch.Tensor, ref: torch.Tensor, *, k: int = 1, K: int = 2, steps: int = 3000, starts: int = 3, seed: int = 0
) -> tuple[dict[str, torch.Tensor], float]:
    """Fit a K-unit ridge to the network's answer sets `ref` [N, n] (bool): maximize the softmax mass of
    -lambda z^2 on the answer set. Returns raw-unit parameters and agreement on the last fifth of u."""
    n_hold = max(1, len(u) // 5)
    uf, rf, uh, rh = u[:-n_hold], ref[:-n_hold], u[-n_hold:], ref[-n_hold:]
    flat = uf.reshape(-1, u.shape[-1])
    mu, sd = flat.mean(0), flat.std(0) + 1e-6
    best: tuple[dict[str, torch.Tensor], float] | None = None
    for s_ in range(starts):
        g = torch.Generator().manual_seed(seed + s_)
        prm = {"lin": torch.randn(u.shape[-1], generator=g) * 0.5, "beta": torch.zeros(()), "W": torch.randn(K, u.shape[-1], generator=g) * 0.5,
               "b": torch.zeros(K), "a": torch.randn(K, generator=g) * 0.5, "lt": torch.zeros(())}
        with torch.enable_grad():
            for v in prm.values():
                v.requires_grad_()
            opt = torch.optim.Adam(prm.values(), lr=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
            for _ in range(steps):
                idx = torch.randint(0, len(uf), (4096,), generator=g)
                z = unit_ridge_z((uf[idx] - mu) / sd, prm)
                logits = -z.pow(2) * prm["lt"].exp()
                loss = (logits.logsumexp(-1) - logits.masked_fill(~rf[idx], -torch.inf).logsumexp(-1)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        with torch.no_grad():  # fold the standardization into the parameters
            W = prm["W"] / sd
            raw = {"lin": prm["lin"] / sd, "beta": prm["beta"] - (prm["lin"] * mu / sd).sum(), "W": W,
                   "b": prm["b"] - (W * mu).sum(-1), "a": prm["a"].clone()}
            agree = _agree(top_mask(-unit_ridge_z(uh, raw).abs(), k), rh)
        if best is None or agree > best[1]:
            best = (raw, agree)
    return best


@torch.no_grad()
def unit_reads(
    model: TGATransformer, cfg: ModelConfig, D: Decompiler, x: torch.Tensor, head: int, *, live_tol: float = 1e-3
) -> list[dict]:
    """Per unit group: median binned R^2 of live units from candidate variables.

    Token units (layer-0 q/k/v/gate/OV/MLP, layer-1 k/v) are read from the token's value x,
    from (x, pos), from (x, rank), and from the decompiled state (x, pos, c). Readout units
    (layer-1 q/gate/OV/MLP at the readout slot) are read from the position the pointer head selects.
    """
    N, n = x.shape
    T = cfg.total_seq_len
    _, cache = model.forward_with_cache(x)
    c, _ = D.contexts(x)
    rank, pos = _ranks(x), torch.arange(n).expand(N, n)
    X, P, R = x.reshape(-1), pos.reshape(-1), rank.reshape(-1)
    C = [c[..., s_].reshape(-1) for s_ in range(c.shape[-1])]
    sb = {1: 24, 2: 12}.get(len(C), 6)
    ptr = cache.layers[-1].attn_weights[:, head, T - 1, :n].argmax(-1)
    rows = []
    for li, lc in enumerate(cache.layers):
        H, dh = model.blocks[li].attn.n_heads, model.blocks[li].attn.head_dim
        groups = {
            "q": lc.q,
            "k": lc.k,
            "v": lc.v,
            "gate": lc.attn_gate.view(N, T, H, dh),
            "OV": lc.ov_units.view(N, T, H, dh),
            "MLP": None if lc.mlp_units is None else lc.mlp_units[:, :, None, :],
        }
        for name, t in groups.items():
            if t is None:
                continue
            readout = li == cfg.n_layers - 1 and name in ("q", "gate", "OV", "MLP")
            ys = [t[:, T - 1, h, j] if readout else t[:, :n, h, j].reshape(-1) for h in range(t.shape[2]) for j in range(t.shape[3])]
            live = [y.float() for y in ys if y.float().std() > live_tol * max(1.0, t.float().std().item())]
            row = {"layer": li, "unit": name, "where": "readout" if readout else "tokens", "n_units": len(ys), "n_live": len(live)}
            if live:
                med = lambda vals: float(torch.tensor(vals).median())
                if readout:
                    row["r2_pointer_pos"] = med([binned_r2(y, ptr) for y in live])
                else:
                    row["r2_x"] = med([binned_r2(y, X) for y in live])
                    row["r2_x_pos"] = med([binned_r2(y, X, P) for y in live])
                    row["r2_x_rank"] = med([binned_r2(y, X, R) for y in live])
                    row["r2_state"] = med([binned_r2(y, X, P, *C, bins=sb) for y in live])
            rows.append(row)
    return rows


@torch.no_grad()
def decompile_report(
    model: TGATransformer,
    cfg: ModelConfig,
    *,
    n_eval: int = 200_000,
    n_fit: int = 100_000,
    seed: int = 0,
    fit_steps: int = 3000,
    units: bool = True,
) -> dict:
    model.eval()
    n, T = cfg.seq_len, cfg.total_seq_len
    scalar = cfg.task_type == "scalar"
    k = n_pointed(cfg)
    D = Decompiler(model, cfg, n_fit=n_fit, seed=seed)
    x = torch.randn(n_eval, n, generator=torch.Generator().manual_seed(seed + 1))
    tgt = get_task(cfg.task).fn(x)
    logits, cache = model.forward_with_cache(x)

    if scalar:
        y_net = logits.squeeze(-1)
        ref = output_tokens(x, y_net, k)

        def judge(mask: torch.Tensor) -> dict:
            yp = (x * mask).sum(1) / k
            return {"rmse": _rmse(yp, tgt), "rmse_vs_network": _rmse(yp, y_net), "agree": _agree(mask, ref)}

        def judge_y(yp: torch.Tensor) -> dict:
            return {"rmse": _rmse(yp, tgt), "rmse_vs_network": _rmse(yp, y_net)}

        rep: dict = {"task": cfg.task, "seq_len": n, "n_eval": n_eval, "k": k, "network_rmse": _rmse(y_net, tgt)}
        y_pf = run_position_free_l0(model, cfg, x).squeeze(-1)
        rep["position_free_l0"] = {"rmse": _rmse(y_pf, tgt), "rmse_vs_network": _rmse(y_pf, y_net),
                                   "agree": _agree(output_tokens(x, y_pf, k), ref)}
    else:
        ref = top_mask(logits, 1)
        tmask = top_mask(F.one_hot(tgt, n).float(), 1)

        def judge(mask: torch.Tensor) -> dict:
            return {"acc": _agree(mask, tmask), "agree": _agree(mask, ref)}

        rep = {"task": cfg.task, "seq_len": n, "n_eval": n_eval, "k": k, "network_acc": _agree(ref, tmask)}
        rep["position_free_l0"] = judge(top_mask(run_position_free_l0(model, cfg, x), 1))
    rep["context"] = [
        {
            "head": h,
            "numbers_kept": D.k_head[h],
            "top1_share_min": D.share[:, h, 0].min().item(),
            "top1_share_median": D.share[:, h, 0].median().item(),
            "top2_share_min": D.share[:, h, 1].min().item(),
        }
        for h in range(D.H0)
    ]
    rep["readout_query_spread"] = D.q_spread

    att = cache.layers[-1].attn_weights[:, :, T - 1, :n].float()  # [N, H1, n]
    net_ptr = att.argmax(-1)
    head_agree = [ref.gather(1, net_ptr[:, g : g + 1]).float().mean().item() for g in range(att.shape[1])]
    head = int(torch.tensor(head_agree).argmax())
    c, b = D.contexts(x)
    s = D.scores(D.resid(x, c, b))  # [N, n, H1]
    prog = top_mask(s[..., head], k)
    rep["pointer"] = {
        "head": head,
        "network_pointer_in_answer_by_head": head_agree,
        **judge(prog),
        "agree_with_network_pointer": _agree(prog, top_mask(att[:, head], k)),
    }
    if scalar:
        rep["pointer"]["state_readout"] = judge_y(torch.cat([D.readout(*a).squeeze(-1) for a in zip(x.split(50_000), c.split(50_000), b.split(50_000))]))
        sq = torch.cat([D.scores(D.resid(*a), D.query(*a))[..., head] for a in zip(x.split(50_000), c.split(50_000), b.split(50_000))])
        rep["pointer"]["soft_pointer"] = judge_y(soft_pointer(x, s[..., head]))
        rep["pointer"]["soft_pointer_readout_query"] = judge_y(soft_pointer(x, sq))

    if len(D.slot_head) == 1:
        alpha, beta = ridge_line(D, head, x, c, ref)
        z = c[..., 0] - (alpha * x + beta)
        zr = z.gather(1, x.argsort(-1, descending=True))
        rep["ridge"] = {
            "alpha": alpha,
            "beta": beta,
            "z_by_rank_mean": zr.mean(0).tolist(),
            "z_by_rank_sd": zr.std(0).tolist(),
            **judge(top_mask(-z.abs(), k)),
        }
        xf = torch.randn(75_000, n, generator=torch.Generator().manual_seed(seed + 2))
        cf, _ = D.contexts(xf)
        zf = cf[..., 0] - (alpha * xf + beta)
        out_f = model(xf)
        if scalar:
            lam = fit_ridge_temperature(xf, zf, out_f.squeeze(-1))
            rep["ridge"]["soft"] = {"lambda": lam, **judge_y(soft_pointer(x, -lam * z.pow(2)))}
        ref_f = output_tokens(xf, out_f.squeeze(-1), k) if scalar else top_mask(out_f, 1)
        with torch.enable_grad():
            params, _ = fit_closed_form(xf, zf, ref_f, k=k, steps=fit_steps, seed=seed)
        pt = {kk: torch.tensor(v) for kk, v in params.items()}
        zc = torch.cat([closed_form_z(xb, pt) for xb in x.split(50_000)])
        rep["closed_form"] = {
            "params": params,
            "r2_vs_network_z": 1.0 - ((zc - z).var() / z.var()).item(),
            **judge(top_mask(-zc.abs(), k)),
        }
        if scalar:
            zcf = closed_form_z(xf, pt)
            lam = fit_ridge_temperature(xf, zcf, out_f.squeeze(-1))
            rep["closed_form"]["soft"] = {"lambda": lam, **judge_y(soft_pointer(x, -lam * zc.pow(2)))}

    if len(D.slot_head) > 1:
        xf = torch.randn(75_000, n, generator=torch.Generator().manual_seed(seed + 2))
        cf, _ = D.contexts(xf)
        out_f = model(xf)
        ref_f = output_tokens(xf, out_f.squeeze(-1), k) if scalar else top_mask(out_f, 1)
        uf = torch.cat([cf, xf[..., None]], -1)
        fits = {K: fit_unit_ridge(uf, ref_f, k=k, K=K, steps=fit_steps, seed=seed) for K in UNIT_RIDGE_K}
        top = max(a for _, a in fits.values())
        K = min(K for K, (_, a) in fits.items() if a >= top - 0.003)
        prm = fits[K][0]
        z = unit_ridge_z(torch.cat([c, x[..., None]], -1), prm)
        rep["ridge"] = {
            "form": "units",
            "units": K,
            "held_out_agree_by_units": {str(K_): a for K_, (_, a) in fits.items()},
            "inputs": [f"c{s_}" for s_ in range(len(D.slot_head))] + ["x"],
            "params": {kk: v.tolist() for kk, v in prm.items()},
            **judge(top_mask(-z.abs(), k)),
        }
        if scalar:
            lam = fit_ridge_temperature(xf, unit_ridge_z(uf, prm), out_f.squeeze(-1))
            rep["ridge"]["soft"] = {"lambda": lam, **judge_y(soft_pointer(x, -lam * z.pow(2)))}

    if units:
        rep["units"] = unit_reads(model, cfg, D, x[:100_000], head)
    return rep


def format_decompile_report(rep: dict) -> str:
    net = f"network RMSE {rep['network_rmse']:.4f}" if "network_rmse" in rep else f"network acc {rep['network_acc']:.4f}"
    L = [f"Decompile: {rep['task']} (n={rep['seq_len']}, answer points at {rep['k']}), {rep['n_eval']:,} random inputs; {net}"]

    def g(d):
        return f"RMSE {d['rmse']:.4f}  vs network {d['rmse_vs_network']:.4f}"

    def f(d):
        if "rmse" in d:
            return f"RMSE {d['rmse']:.4f}  vs network {d['rmse_vs_network']:.4f}  agree {d['agree']:.4f}"
        return f"acc {d['acc']:.4f}  agree {d['agree']:.4f}"

    L.append(f"  layer 0 averaged over positions (q, k, v, gate)      {f(rep['position_free_l0'])}")
    L.append("  context numbers per layer-0 head (share of each head's write within value bins on the top 1 / top 2 directions):")
    for s in rep["context"]:
        L.append(f"    h{s['head']}: keeps {s['numbers_kept']}  top-1 min {s['top1_share_min']:.4f} median {s['top1_share_median']:.4f}"
                 f"  top-2 min {s['top2_share_min']:.4f}")
    L.append("  readout query spread (sd / |mean|) by layer-1 head: " + ", ".join(f"{v:.4f}" for v in rep["readout_query_spread"]))
    p = rep["pointer"]
    L.append(f"  pointer head {p['head']} (network attention argmax in its answer: "
             + ", ".join(f"h{g} {a:.4f}" for g, a in enumerate(p["network_pointer_in_answer_by_head"])) + ")")
    L.append(f"  state program: top-{rep['k']} of head {p['head']} score over (x, pos, c)   {f(p)}  "
             f"(agrees with the network's pointer {p['agree_with_network_pointer']:.4f})")
    if "state_readout" in p:
        L.append(f"  state readout: layer 1 and the readout run on the reduced states    {g(p['state_readout'])}")
        L.append(f"  soft pointer: mean value under softmax of head {p['head']} score          {g(p['soft_pointer'])}")
        L.append(f"    with the query from the readout token's state                 {g(p['soft_pointer_readout_query'])}")
    if rep.get("ridge", {}).get("form") == "units":
        r = rep["ridge"]
        L.append(f"  unit ridge over ({', '.join(r['inputs'])}): {r['units']} unit(s); answer = {rep['k']} smallest |z|   {f(r)}")
        L.append("    held-out agreement by units: " + ", ".join(f"{K}: {a:.4f}" for K, a in r["held_out_agree_by_units"].items()))
        if "soft" in r:
            L.append(f"    soft: mean value under softmax(-{r['soft']['lambda']:.2f} z^2)             {g(r['soft'])}")
    elif "ridge" in rep:
        r = rep["ridge"]
        L.append(f"  ridge: z = c - ({r['alpha']:.3f} x {r['beta']:+.3f}); answer = {rep['k']} smallest |z|   {f(r)}")
        L.append("    z by rank, mean: " + " ".join(f"{v:+.2f}" for v in r["z_by_rank_mean"]))
        L.append("               sd: " + " ".join(f"{v:.2f}" for v in r["z_by_rank_sd"]))
        if "soft" in r:
            L.append(f"    soft: mean value under softmax(-{r['soft']['lambda']:.2f} z^2)             {g(r['soft'])}")
        cf = rep["closed_form"]
        L.append(f"  closed form (nine numbers, R^2 {cf['r2_vs_network_z']:.3f} vs network z)        {f(cf)}")
        L.append("    " + ", ".join(f"{k}={v:.3f}" for k, v in cf["params"].items()))
        if "soft" in cf:
            L.append(f"    soft: mean value under softmax(-{cf['soft']['lambda']:.2f} z^2)             {g(cf['soft'])}")
    if "units" in rep:
        L.append("  units: median binned R^2 over live units")
        for u in rep["units"]:
            head = f"    L{u['layer']} {u['unit']:4s} {u['where']:7s} live {u['n_live']:2d}/{u['n_units']:2d}"
            if u["n_live"] == 0:
                L.append(head)
            elif u["where"] == "readout":
                L.append(f"{head}  pointer position {u['r2_pointer_pos']:.3f}")
            else:
                L.append(f"{head}  x {u['r2_x']:.3f}  x,pos {u['r2_x_pos']:.3f}  x,rank {u['r2_x_rank']:.3f}  state {u['r2_state']:.3f}")
    return "\n".join(L)
