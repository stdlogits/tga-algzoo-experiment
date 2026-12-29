"""Stage 4: Hyperball gauge normalization, O(d) frame rotation, realism diagnostics, and optional polish.

Every gauge transformation in `normalize_hyperball_gauge` is an exact mathematical symmetry of
`etaoin` (zero change to model predictions):
1. Exact `NorMuonH` Hyperball norm `||B_h||_F == sqrt(D)` on every head of every layer (`btga` & `bgdn`).
2. Exact bilinear balancing of `btga` `(v, o)` and `SwiGLU` `(up, down)` pairs to minimize `max|W|`.
3. Positive readout scale normalization on classification models (`max|reads| <= 24`, preserving argmax).

Optional post-compilation passes:
- `rotate_to_frame(lst, Q)`: exact orthonormal `O(d)` rotation to realistic dense residual coordinates.
- `polish_hyperball(prog, lst)`: frozen-mask Hyperball-projected calibration pass on `shrdlu.eval_program`.
- `realism_diagnostics(lst)`: compares compiled weights against trained `NorMuonH` `etaoin` invariants.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from ... import shrdlu
from ...etaoin import asm


def normalize_hyperball_gauge(
    lst: asm.Listing,
    *,
    exact_logits: bool = False,
    is_scalar_out: bool = False,
    max_readout_scale: float = 24.0,
) -> asm.Listing:
    """Apply exact, zero-drift `etaoin` gauge symmetries to bring compiled weights onto the
    `NorMuonH` Hyperball manifold (`||B_h||_F == sqrt(D)`) and balance bilinear weight pairs."""
    layers = [ly.copy() for ly in lst.layers]

    for ly in layers:
        lH, lD = ly.heads, ly.head_dim

        # 1. Exact `||B_h||_F == sqrt(D)` on every head, preserving default `eye_D` on dead Q rows
        #    so `asm.format_listing` and `listing_stats` never count dead Q units!
        eye_D = np.eye(lD, dtype=np.float64)
        if ly.mixer == "btga":
            assert ly.gamma is not None
            for h in range(lH):
                B_h = ly.B[h].astype(np.float64)
                live_q = np.abs(ly.q[h]).max(axis=-1) > 1e-12
                n_live = int(live_q.sum())
                if n_live > 0:
                    B_h[~live_q] = eye_D[~live_q]
                    live_frob = float(np.linalg.norm(B_h[live_q]))
                    if live_frob > 1e-12:
                        # ||B_h[dead]||_F^2 = D - n_live, so ||B_h[live]||_F = sqrt(n_live) => ||B_h||_F = sqrt(D)!
                        scale = live_frob / math.sqrt(float(n_live))
                        B_h[live_q] /= scale
                        ly.B[h] = B_h.astype(np.float32)
                        gm_h = ly.gamma[h].astype(np.float64)
                        gm_h[live_q] *= scale
                        gm_h[~live_q] = 1.0
                        ly.gamma[h] = gm_h.astype(np.float32)
                else:
                    ly.B[h] = eye_D.astype(np.float32)
                    ly.gamma[h] = np.ones(lD, dtype=np.float32)
            # 2a. Exact bilinear `(v, o)` balancing on live bTGA OV units
            for h in range(lH):
                for c in range(lD):
                    v_vec = ly.ov[h, c, 1].astype(np.float64)
                    o_vec = ly.ov[h, c, 2].astype(np.float64)
                    nv = float(np.linalg.norm(v_vec))
                    no = float(np.linalg.norm(o_vec))
                    if nv > 1e-10 and no > 1e-10:
                        s = math.sqrt(no / nv)
                        ly.ov[h, c, 1] = (v_vec * s).astype(np.float32)
                        ly.ov[h, c, 2] = (o_vec / s).astype(np.float32)
        else:  # bgdn
            for h in range(lH):
                B_h = ly.B[h].astype(np.float64)
                live_q = np.abs(ly.q[h]).max(axis=-1) > 1e-12
                n_live = int(live_q.sum())
                if n_live > 0:
                    B_h[~live_q] = eye_D[~live_q]
                    live_frob = float(np.linalg.norm(B_h[live_q]))
                    if live_frob > 1e-12:
                        scale = live_frob / math.sqrt(float(n_live))
                        B_h[live_q] /= scale
                        ly.B[h] = B_h.astype(np.float32)
                else:
                    ly.B[h] = eye_D.astype(np.float32)

        # 2b. Exact bilinear `(up, down)` balancing on live SwiGLU MLP units
        for m in range(ly.mlp.shape[0]):
            u_vec = ly.mlp[m, 1].astype(np.float64)
            d_vec = ly.mlp[m, 2].astype(np.float64)
            nu = float(np.linalg.norm(u_vec))
            nd = float(np.linalg.norm(d_vec))
            if nu > 1e-10 and nd > 1e-10:
                s = math.sqrt(nd / nu)
                ly.mlp[m, 1] = (u_vec * s).astype(np.float32)
                ly.mlp[m, 2] = (d_vec / s).astype(np.float32)

    # 3. Positive readout scale normalization for classification (exact argmax invariance)
    reads = lst.reads.copy()
    if (not is_scalar_out) and (not exact_logits) and lst.out >= 2 and reads.size > 0:
        mx = float(np.abs(reads).max())
        if mx > max_readout_scale:
            reads = (reads.astype(np.float64) * (max_readout_scale / mx)).astype(np.float32)

    return asm.Listing(
        arch=lst.arch,
        n=lst.n,
        readout=lst.readout,
        causal=lst.causal,
        pos_embed=lst.pos_embed,
        heads=lst.heads,
        head_dim=lst.head_dim,
        mlp_dim=lst.mlp_dim,
        d=lst.d,
        vocab=lst.vocab,
        out=lst.out,
        embed=lst.embed.copy(),
        pos=lst.pos.copy(),
        layers=layers,
        reads=reads,
        conv_size=lst.conv_size,
        val_bias=None if lst.val_bias is None else lst.val_bias.copy(),
        routing_block_size=lst.routing_block_size,
        readout_router=(
            None
            if lst.readout_router is None
            else (lst.readout_router[0].copy(), lst.readout_router[1].copy())
        ),
    )


def rotate_to_frame(
    lst: asm.Listing,
    Q: np.ndarray | None = None,
    *,
    seed: int = 0,
) -> asm.Listing:
    """Apply an exact orthonormal `O(d)` rotation to all residual coordinates of `lst`.

    Preserves the exact function to float32 rounding while moving from 1-hot compiler coordinates
    to a dense orthonormal frame (matching trained canonical-frame `etaoin` listings).
    """
    d = lst.d
    if Q is None:
        rng = np.random.default_rng(seed)
        A = rng.normal(size=(d, d))
        Q, R = np.linalg.qr(A)
        Q = Q * np.sign(np.diag(R))[None, :]
    else:
        Q = np.asarray(Q, dtype=np.float64)
        if Q.shape != (d, d) or not np.allclose(Q.T @ Q, np.eye(d), atol=1e-6):
            raise ValueError("Q must be an orthonormal (d, d) matrix")

    def _rot(arr: np.ndarray) -> np.ndarray:
        return (arr.astype(np.float64) @ Q).astype(np.float32)

    def _rot_rt(rt: tuple[np.ndarray, np.ndarray] | None) -> tuple[np.ndarray, np.ndarray] | None:
        if rt is None:
            return None
        return (_rot(rt[0]), rt[1].copy())

    new_layers: list[asm.Layer] = []
    for ly in lst.layers:
        ly2 = ly.copy()
        ly2.q = _rot(ly.q)
        ly2.k = _rot(ly.k)
        ly2.ov = _rot(ly.ov)
        ly2.mlp = _rot(ly.mlp)
        if ly2.a_read is not None:
            ly2.a_read = _rot(ly.a_read)
        if ly2.b_read is not None:
            ly2.b_read = _rot(ly.b_read)
        ly2.attn_router = _rot_rt(ly.attn_router)
        ly2.mlp_router = _rot_rt(ly.mlp_router)
        new_layers.append(ly2)

    return asm.Listing(
        arch=lst.arch,
        n=lst.n,
        readout=lst.readout,
        causal=lst.causal,
        pos_embed=lst.pos_embed,
        heads=lst.heads,
        head_dim=lst.head_dim,
        mlp_dim=lst.mlp_dim,
        d=lst.d,
        vocab=lst.vocab,
        out=lst.out,
        embed=_rot(lst.embed),
        pos=_rot(lst.pos),
        layers=new_layers,
        reads=_rot(lst.reads),
        conv_size=lst.conv_size,
        val_bias=None if lst.val_bias is None else _rot(lst.val_bias),
        routing_block_size=lst.routing_block_size,
        readout_router=_rot_rt(lst.readout_router),
    )


def realism_diagnostics(lst: asm.Listing) -> dict[str, float]:
    """Measure how closely a compiled `asm.Listing` matches trained `NorMuonH` `etaoin` invariants."""
    max_w = 0.0
    max_gamma = 0.0
    max_B_frob_err = 0.0
    empty_layers = 0
    n_live_writes = 0
    n_1hot_writes = 0

    for arr in (lst.embed, lst.pos, lst.reads, lst.val_bias):
        if arr is not None and arr.size > 0:
            max_w = max(max_w, float(np.abs(arr).max()))

    for ly in lst.layers:
        lH, lD = ly.heads, ly.head_dim
        sqrt_D = math.sqrt(float(lD))
        for arr in (ly.q, ly.k, ly.B, ly.ov, ly.mlp, ly.a_read, ly.b_read):
            if arr is not None and arr.size > 0:
                max_w = max(max_w, float(np.abs(arr).max()))
        if ly.gamma is not None and ly.gamma.size > 0:
            max_gamma = max(max_gamma, float(np.abs(ly.gamma).max()))
        for h in range(lH):
            frob = float(np.linalg.norm(ly.B[h].astype(np.float64)))
            max_B_frob_err = max(max_B_frob_err, abs(frob / sqrt_D - 1.0))

        ov_w = ly.ov[:, :, 2].reshape(-1, lst.d)
        mlp_w = ly.mlp[:, 2] if ly.mlp.shape[0] > 0 else np.zeros((0, lst.d), dtype=np.float32)
        layer_live = 0
        for row in np.concatenate([ov_w, mlp_w], axis=0):
            nz = int(np.count_nonzero(np.abs(row) > 1e-8))
            if nz > 0:
                layer_live += 1
                n_live_writes += 1
                if nz == 1:
                    n_1hot_writes += 1
        if layer_live == 0:
            empty_layers += 1

    return {
        "max_weight": max_w,
        "max_gamma": max_gamma,
        "max_B_frob_err": max_B_frob_err,
        "max_reads": float(np.abs(lst.reads).max()) if lst.reads.size > 0 else 0.0,
        "empty_layers": float(empty_layers),
        "write_1hot_frac": (n_1hot_writes / n_live_writes) if n_live_writes > 0 else 0.0,
    }


# --- Optional Frozen-Mask Hyperball Polish -------------------------------------------------------

def _build_polish_model(lst: asm.Listing) -> torch.nn.Module:
    """Build a standalone PyTorch model matching `lst` without needing a named `tasks.py` entry."""
    from ...models.arch import ModelConfig, build_model

    L = lst.n_layers
    K_br = max(1, lst.routing_block_size)
    n_blocks = max(1, L // K_br)
    btga_hds = {(ly.heads, ly.head_dim) for ly in lst.layers if ly.mixer == "btga"}
    bgdn_hds = {(ly.heads, ly.head_dim) for ly in lst.layers if ly.mixer == "bgdn"}
    if btga_hds:
        n_heads, d_btga = next(iter(btga_hds))
    else:
        n_heads, d_btga = next(iter(bgdn_hds))
    gdn_heads, gdn_head_dim = next(iter(bgdn_hds)) if bgdn_hds else (None, None)

    # Pick a dummy registered task name whose input/output types match, then override dimensions directly
    cfg = ModelConfig(
        task="hist" if lst.vocab is not None else "2nd_argmax",
        seq_len=lst.n,
        arch=lst.arch,
        d_model=lst.d,
        n_layers=L,
        n_heads=n_heads,
        btga_head_dim=d_btga if n_heads * d_btga != lst.d else None,
        mlp_dim=lst.mlp_dim,
        gdn_heads=gdn_heads,
        gdn_head_dim=gdn_head_dim,
        gdn_conv_size=lst.conv_size if lst.conv_size else 4,
        n_blocks=n_blocks,
        layers_per_block=K_br,
        branch_scale=1.0,
        mup_base_dim=lst.d,
        causal=lst.causal,
        pos_embed=lst.pos_embed,
        readout=lst.readout,
        input_range=lst.vocab,
        eps=asm.EPS,
    )
    # Build and patch output head size if different from dummy task's default
    model = build_model(cfg)
    if model.unembed.out_features != lst.out:
        model.unembed = torch.nn.Linear(lst.d, lst.out, bias=False)
    if lst.vocab is not None and model.embed is not None and model.embed.num_embeddings != lst.vocab:
        model.embed = torch.nn.Embedding(lst.vocab, lst.d)

    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)
    with torch.no_grad():
        if model.embed is not None:
            model.embed.weight.copy_(T(lst.embed))
        else:
            model.val_embed.weight.copy_(T(lst.embed[0])[:, None])
            if model.val_embed.bias is not None and lst.val_bias is not None:
                model.val_embed.bias.copy_(T(lst.val_bias))
        if model.pos_embed is not None:
            model.pos_embed.weight.copy_(T(lst.pos))
        for ly, blk in zip(lst.layers, model.blocks):
            lH, lD = ly.heads, ly.head_dim
            lHD = lH * lD
            a = blk.attn
            blk.pre_attn_norm.weight.fill_(1.0)
            blk.attn_scale.fill_(1.0)
            a.q_proj.weight.copy_(T(ly.q.reshape(lHD, lst.d)))
            a.k_proj.weight.copy_(T(ly.k.reshape(lHD, lst.d)))
            a.v_proj.weight.copy_(T(ly.ov[:, :, 1].reshape(lHD, lst.d)))
            a.o_proj.weight.copy_(T(ly.ov[:, :, 2].reshape(lHD, lst.d)).T)
            a.qk_bilinear.copy_(T(ly.B))
            if ly.mixer == "btga":
                a.q_norm.weight.copy_(T(ly.gamma))
                a.gate_proj.weight.copy_(T(ly.ov[:, :, 0].reshape(lHD, lst.d)))
            else:
                a.g_proj.weight.copy_(T(ly.ov[:, :, 0].reshape(lHD, lst.d)))
                a.q_conv.weight.copy_(T(ly.q_conv.reshape(lHD, 1, lst.conv_size)))
                a.k_conv.weight.copy_(T(ly.k_conv.reshape(lHD, 1, lst.conv_size)))
                a.v_conv.weight.copy_(T(ly.v_conv.reshape(lHD, 1, lst.conv_size)))
                a.a_proj.weight.copy_(T(ly.a_read))
                a.b_proj.weight.copy_(T(ly.b_read))
                a.A_log.copy_(T(ly.A_log))
                a.dt_bias.copy_(T(ly.dt_bias))
                a.output_norm.weight.fill_(1.0)
            if blk.attn_router is not None and ly.attn_router is not None:
                blk.attn_router.query.copy_(T(ly.attn_router[0]))
                blk.attn_router.bias.copy_(T(ly.attn_router[1]))
            if blk.mlp is not None:
                blk.pre_mlp_norm.weight.fill_(1.0)
                blk.mlp_scale.fill_(1.0)
                blk.mlp.gate_proj.weight.copy_(T(ly.mlp[:, 0]))
                blk.mlp.up_proj.weight.copy_(T(ly.mlp[:, 1]))
                blk.mlp.down_proj.weight.copy_(T(ly.mlp[:, 2]).T)
                if blk.mlp_router is not None and ly.mlp_router is not None:
                    blk.mlp_router.query.copy_(T(ly.mlp_router[0]))
                    blk.mlp_router.bias.copy_(T(ly.mlp_router[1]))
        if model.readout_router is not None and lst.readout_router is not None:
            model.readout_router.query.copy_(T(lst.readout_router[0]))
            model.readout_router.bias.copy_(T(lst.readout_router[1]))
        model.final_norm.weight.fill_(1.0)
        model.unembed.weight.copy_(T(lst.reads))
    return model


def _extract_polished_listing(model: torch.nn.Module, ref: asm.Listing) -> asm.Listing:
    """Copy parameters back from a polished PyTorch model into an `asm.Listing`."""
    W = lambda t: t.detach().cpu().numpy().astype(np.float32)
    embed = W(model.embed.weight) if model.embed is not None else W(model.val_embed.weight).T
    val_bias = None if (model.embed is not None or model.val_embed.bias is None) else W(model.val_embed.bias)
    pos = W(model.pos_embed.weight) if model.pos_embed is not None else np.zeros_like(ref.pos)
    layers: list[asm.Layer] = []
    for ref_ly, blk in zip(ref.layers, model.blocks):
        lH, lD = ref_ly.heads, ref_ly.head_dim
        a = blk.attn
        ov = np.zeros_like(ref_ly.ov)
        ov[:, :, 1] = W(a.v_proj.weight).reshape(lH, lD, ref.d)
        ov[:, :, 2] = W(a.o_proj.weight).T.reshape(lH, lD, ref.d)
        if ref_ly.mixer == "btga":
            ov[:, :, 0] = W(a.gate_proj.weight).reshape(lH, lD, ref.d)
            ly = asm.Layer(
                mixer="btga",
                q=W(a.q_proj.weight).reshape(lH, lD, ref.d),
                k=W(a.k_proj.weight).reshape(lH, lD, ref.d),
                B=W(a.qk_bilinear),
                ov=ov,
                mlp=(
                    np.stack([W(blk.mlp.gate_proj.weight), W(blk.mlp.up_proj.weight), W(blk.mlp.down_proj.weight).T], axis=1)
                    if blk.mlp is not None
                    else np.zeros_like(ref_ly.mlp)
                ),
                gamma=W(a.q_norm.weight),
                attn_router=None if blk.attn_router is None else (W(blk.attn_router.query), W(blk.attn_router.bias)),
                mlp_router=None if (blk.mlp is None or blk.mlp_router is None) else (W(blk.mlp_router.query), W(blk.mlp_router.bias)),
            )
        else:
            ov[:, :, 0] = W(a.g_proj.weight).reshape(lH, lD, ref.d)
            ly = asm.Layer(
                mixer="bgdn",
                q=W(a.q_proj.weight).reshape(lH, lD, ref.d),
                k=W(a.k_proj.weight).reshape(lH, lD, ref.d),
                B=W(a.qk_bilinear),
                ov=ov,
                mlp=(
                    np.stack([W(blk.mlp.gate_proj.weight), W(blk.mlp.up_proj.weight), W(blk.mlp.down_proj.weight).T], axis=1)
                    if blk.mlp is not None
                    else np.zeros_like(ref_ly.mlp)
                ),
                q_conv=W(a.q_conv.weight).reshape(lH, lD, ref.conv_size),
                k_conv=W(a.k_conv.weight).reshape(lH, lD, ref.conv_size),
                v_conv=W(a.v_conv.weight).reshape(lH, lD, ref.conv_size),
                a_read=W(a.a_proj.weight),
                b_read=W(a.b_proj.weight),
                A_log=W(a.A_log),
                dt_bias=W(a.dt_bias),
                attn_router=None if blk.attn_router is None else (W(blk.attn_router.query), W(blk.attn_router.bias)),
                mlp_router=None if (blk.mlp is None or blk.mlp_router is None) else (W(blk.mlp_router.query), W(blk.mlp_router.bias)),
            )
        layers.append(ly)

    ro_rt = None if model.readout_router is None else (W(model.readout_router.query), W(model.readout_router.bias))
    return asm.Listing(
        arch=ref.arch,
        n=ref.n,
        readout=ref.readout,
        causal=ref.causal,
        pos_embed=ref.pos_embed,
        heads=ref.heads,
        head_dim=ref.head_dim,
        mlp_dim=ref.mlp_dim,
        d=ref.d,
        vocab=ref.vocab,
        out=ref.out,
        embed=embed,
        pos=pos,
        layers=layers,
        reads=W(model.unembed.weight),
        conv_size=ref.conv_size,
        val_bias=val_bias,
        routing_block_size=ref.routing_block_size,
        readout_router=ro_rt,
    )


def polish_hyperball(
    prog: shrdlu.Program,
    lst: asm.Listing,
    *,
    steps: int = 60,
    n_samples: int = 256,
    lr: float = 2e-2,
    seed: int = 0,
    tokenizer: Any | None = None,
    encode_token: Callable[[str], list[int] | tuple[int, ...] | int | None] | None = None,
    vocab_size: int | None = None,
    weight_soft_cap: float = 20.0,
) -> asm.Listing:
    """Optional frozen-mask Hyperball polish: calibrates exact RMSNorm curvature and pulls
    oversized weights gently toward the `NorMuonH` scale band without changing circuit topology."""
    eff_v = vocab_size if vocab_size is not None else (prog.vocab if prog.vocab is not None else lst.vocab)
    g = torch.Generator().manual_seed(seed)

    def _sample(bs: int) -> torch.Tensor:
        if eff_v is not None:
            return torch.randint(0, eff_v, (bs, prog.n), generator=g)
        return torch.randn(bs, prog.n, generator=g)

    # Validation split to guarantee polish never degrades accuracy
    x_val = _sample(max(256, n_samples))
    ev_val = shrdlu.eval_program(prog, x_val, tokenizer=tokenizer, encode_token=encode_token, vocab_size=eff_v)

    def _score_listing(cand: asm.Listing) -> float:
        run = asm.interpret(cand, x_val, dtype=torch.float32)
        assert run.logits is not None
        if prog.out_kind == "real":
            yv = ev_val.preds.float().reshape(-1)
            mv = run.logits.float().reshape(-1)
            return float(1.0 - ((yv - mv) ** 2).sum().item() / (((yv - yv.mean()) ** 2).sum().item() + 1e-12))
        if ev_val.logits is not None:
            # Preserve exact logits (e.g. LM score algebra): score by negative max logit error
            return -float((ev_val.logits.float() - run.logits.float()).abs().max().item())
        return float((ev_val.preds == run.logits.argmax(-1)).float().mean().item())

    base_score = _score_listing(lst)
    base_max_w = realism_diagnostics(lst)["max_weight"]

    try:
        model = _build_polish_model(lst)
    except Exception:
        return lst

    # Freeze exact sparsity mask and folded 1.0 norm/branch scales (keep `q_norm.weight` = `gamma` trainable!)
    masks: dict[str, torch.Tensor] = {}
    trainable: list[torch.nn.Parameter] = []
    _frozen_norm_suffixes = (
        "pre_attn_norm.weight",
        "pre_mlp_norm.weight",
        "output_norm.weight",
        "final_norm.weight",
    )
    for name, p in model.named_parameters():
        if name.endswith(_frozen_norm_suffixes) or name.endswith("_scale"):
            p.requires_grad_(False)
            continue
        m = (p.detach().abs() > 1e-12).to(p.dtype)
        if m.sum().item() == 0:
            p.requires_grad_(False)
            continue
        masks[name] = m
        trainable.append(p)

    if not trainable:
        return lst

    opt = torch.optim.Adam(trainable, lr=lr)
    best_lst = lst
    best_score = base_score
    best_max_w = base_max_w

    for _step in range(steps):
        x_b = _sample(n_samples)
        ev_b = shrdlu.eval_program(prog, x_b, tokenizer=tokenizer, encode_token=encode_token, vocab_size=eff_v)
        opt.zero_grad()
        logits = model(x_b)
        if prog.out_kind == "real":
            task_loss = F.mse_loss(logits.reshape(-1), ev_b.preds.float().reshape(-1))
        elif ev_b.logits is not None:
            task_loss = F.mse_loss(logits, ev_b.logits.float())
        else:
            task_loss = F.cross_entropy(logits.reshape(-1, lst.out), ev_b.preds.reshape(-1).long())

        # Soft Hyperball scale penalty on weights exceeding `weight_soft_cap`
        reg = torch.zeros((), dtype=logits.dtype)
        for p in trainable:
            excess = F.relu(p.abs() - weight_soft_cap)
            reg = reg + (excess * excess).mean()
        loss = task_loss + 1e-4 * reg
        loss.backward()
        for name, p in model.named_parameters():
            if p.grad is not None and name in masks:
                p.grad.mul_(masks[name])
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        # Re-apply exact sparsity mask and project `||B_h||_F == sqrt(D)`
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in masks:
                    p.mul_(masks[name])
            for blk in model.blocks:
                B_t = blk.attn.qk_bilinear
                D_h = B_t.shape[-1]
                frob = B_t.flatten(1).norm(dim=-1).clamp_min(1e-12)
                B_t.mul_((math.sqrt(float(D_h)) / frob)[:, None, None])

    cand = normalize_hyperball_gauge(
        _extract_polished_listing(model, lst),
        exact_logits=(ev_val.logits is not None),
        is_scalar_out=(prog.out_kind == "real"),
    )
    cand_score = _score_listing(cand)
    cand_max_w = realism_diagnostics(cand)["max_weight"]
    if cand_score >= base_score - 1e-4 and (cand_score > best_score or cand_max_w < best_max_w):
        best_lst = cand
    return best_lst
