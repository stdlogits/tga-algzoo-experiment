"""Unified DecompileState: live stream ledger, remainder peeling, zero-ULP pruning, KL, and checkpoints."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rslens import kl as rslens_kl

from .. import shrdlu
from ..etaoin import asm, interp
from ..shrdlu import opt as shrdlu_opt
from .types import (
    EPS,
    CommittedCircuit,
    DecompileConfig,
    SiteBridge,
    Stream,
    eval_expr_in_env,
    features_from_sym,
    make_program,
    normalize_kind,
    prune_dead_bindings,
    tensor_to_np,
    units_dof,
)


def zero_units_inplace(lst: asm.Listing, units: list[str]) -> int:
    """Zero writer (and optional dep) units in-place on `lst`. Returns number of units zeroed."""
    n = 0
    for u in units:
        parts = str(u).rstrip("+-").split()
        if len(parts) < 2 or not parts[0].startswith("L"):
            continue
        l = int(parts[0][1:])
        if l < 0 or l >= lst.n_layers:
            continue
        ly = lst.layers[l]
        role = parts[1].upper()
        if role == "OV" and len(parts) == 3 and "." in parts[2]:
            h, c = (int(z) for z in parts[2].split(".", 1))
            if 0 <= h < ly.heads and 0 <= c < ly.head_dim:
                if ly.ov[h, c, 2].any():
                    n += 1
                # On bGDN, `out_raw[h, :]` shares a per-head RMSNorm across all D channels, so
                # zeroing `W_v` (`ov[h, c, 1]`) or `v_conv[h, c]` while sibling channels in head `h`
                # stay live corrupts their norm denominator! Zero only W_g + W_o here; `prune_dead_remainder`
                # clears W_v + v_conv once the entire head `h` has zero live OV channels.
                if ly.mixer == "bgdn":
                    ly.ov[h, c, 0] = 0.0
                    ly.ov[h, c, 2] = 0.0
                else:
                    ly.ov[h, c, :] = 0.0
                    if ly.v_conv is not None:
                        ly.v_conv[h, c, :] = 0.0
        elif role == "MLP" and len(parts) == 3:
            m = int(parts[2])
            if 0 <= m < ly.mlp.shape[0]:
                if ly.mlp[m, 2].any():
                    n += 1
                ly.mlp[m, :] = 0.0
        elif role == "Q" and len(parts) == 3 and "." in parts[2]:
            h, c = (int(z) for z in parts[2].split(".", 1))
            if 0 <= h < ly.heads and 0 <= c < ly.head_dim:
                ly.q[h, c, :] = 0.0
                ly.B[h, c, :] = 0.0
                if ly.q_conv is not None:
                    ly.q_conv[h, c, :] = 0.0
        elif role == "K" and len(parts) == 3 and "." in parts[2]:
            h, c = (int(z) for z in parts[2].split(".", 1))
            if 0 <= h < ly.heads and 0 <= c < ly.head_dim:
                ly.k[h, c, :] = 0.0
                ly.B[h, :, c] = 0.0
                if ly.k_conv is not None:
                    ly.k_conv[h, c, :] = 0.0
    return n


def relp_unit_score(scores: dict[str, Any] | None, unit_name: str) -> float:
    """Look up a unit's signed/unsigned RelP score from `unit_graph.trace_listing(..., return_scores=True)`.

    Supports both `trace_listing`'s `{role: np.ndarray}` schema (`'ov'[l,h,c]`, `'mlp'[l,m]`, ...)
    and flat `{unit_name: float}` dicts.
    """
    if not scores:
        return 0.0
    u = str(unit_name).rstrip("+-")
    if u in scores and np.ndim(scores[u]) == 0:
        return float(scores[u])
    parts = u.split()
    if len(parts) < 2 or not parts[0].startswith("L"):
        return 0.0
    try:
        l = int(parts[0][1:])
    except ValueError:
        return 0.0
    role = parts[1].lower()
    arr = scores.get(role)
    if arr is None:
        return 0.0
    try:
        if role in ("ov", "q", "k") and len(parts) == 3 and "." in parts[2]:
            h, c = (int(z) for z in parts[2].split(".", 1))
            if isinstance(arr, list):
                return float(arr[l][h, c])
            return float(arr[l, h, c])
        if role == "mlp" and len(parts) == 3:
            m = int(parts[2])
            if isinstance(arr, list):
                return float(arr[l][m])
            return float(arr[l, m])
        if role in ("alpha", "beta") and len(parts) == 3:
            h = int(parts[2])
            if isinstance(arr, list):
                return float(arr[l][h])
            return float(arr[l, h])
    except (IndexError, TypeError, ValueError):
        return 0.0
    return 0.0


def prune_dead_remainder(
    lst: asm.Listing,
    eps: float = 0.0,
    layers: list[int] | tuple[int, ...] | None = None,
) -> dict[str, int]:
    """Exact 0-ULP structural cascade clearing dead OV/MLP reads and wholly dead heads.

    Note: never zeros individual Q/K channels inside a head that still has live OV channels,
    because Q/K norms and bGDN Householder updates couple all channels within a live head.
    """
    stats = {"ov_cleared": 0, "mlp_cleared": 0, "heads_cleared": 0, "qk_cleared": 0}
    layer_idxs = range(lst.n_layers) if layers is None else layers
    for l in layer_idxs:
        if l < 0 or l >= lst.n_layers:
            continue
        ly = lst.layers[l]
        H, D = ly.heads, ly.head_dim
        if H > 0 and D > 0 and ly.ov.size > 0:
            ov_w_alive = np.abs(ly.ov[:, :, 2]).max(axis=-1) > eps  # [H, D]
            dead_ov = ~ov_w_alive
            if dead_ov.any():
                if ly.mixer == "bgdn":
                    # Preserve `W_v` and `v_conv` on dead channels inside LIVE bGDN heads (exact 0-ULP RMSNorm!)
                    had_g = (np.abs(ly.ov[:, :, 0]).max(axis=-1) > 0.0) & dead_ov
                    stats["ov_cleared"] += int(had_g.sum())
                    ly.ov[dead_ov, 0] = 0.0
                    ly.ov[dead_ov, 2] = 0.0
                else:
                    had_reads = (np.abs(ly.ov[:, :, :2]).max(axis=(-1, -2)) > 0.0) & dead_ov
                    if ly.v_conv is not None:
                        had_reads = had_reads | ((np.abs(ly.v_conv).max(axis=-1) > 0.0) & dead_ov)
                    stats["ov_cleared"] += int(had_reads.sum())
                    ly.ov[dead_ov] = 0.0
                    if ly.v_conv is not None:
                        ly.v_conv[dead_ov] = 0.0
            dead_heads = ~ov_w_alive.any(axis=-1)  # [H]
            for h in np.flatnonzero(dead_heads).tolist():
                had_any = bool(ly.q[h].any() or ly.k[h].any() or ly.B[h].any() or ly.ov[h].any())
                if ly.a_read is not None:
                    had_any = had_any or bool(ly.a_read[h].any())
                if ly.b_read is not None:
                    had_any = had_any or bool(ly.b_read[h].any())
                if had_any:
                    stats["heads_cleared"] += 1
                ly.ov[h] = 0.0
                if ly.v_conv is not None:
                    ly.v_conv[h] = 0.0
                ly.q[h] = 0.0
                ly.k[h] = 0.0
                ly.B[h] = 0.0
                if ly.gamma is not None:
                    ly.gamma[h] = 0.0
                if ly.q_conv is not None:
                    ly.q_conv[h] = 0.0
                if ly.k_conv is not None:
                    ly.k_conv[h] = 0.0
                if ly.a_read is not None:
                    ly.a_read[h] = 0.0
                if ly.b_read is not None:
                    ly.b_read[h] = 0.0
        if ly.mlp.shape[0] > 0:
            mlp_w_alive = np.abs(ly.mlp[:, 2]).max(axis=-1) > eps
            dead_m = ~mlp_w_alive
            if dead_m.any():
                had_m = (np.abs(ly.mlp[:, :2]).max(axis=(-1, -2)) > 0.0) & dead_m
                stats["mlp_cleared"] += int(had_m.sum())
                ly.mlp[dead_m] = 0.0
    return stats


def only_last_active(lst: asm.Listing, layer: int, eps: float = 1e-4) -> bool:
    """True when `readout == 'last'` and no live downstream attention/bGDN exists after `layer`.

    In this exact regime, residual writes at positions `t < T - 1` have zero causal path to the
    final readout (only pointwise MLPs and final readout at `t = T - 1` remain), so bridge
    fitting and local downstream-metric R^2 should evaluate strictly on the live `t = T - 1` slice.
    """
    if lst.readout != "last":
        return False
    for l2 in range(layer + 1, lst.n_layers):
        ly2 = lst.layers[l2]
        if ly2.ov.size > 0 and float(np.abs(ly2.ov[:, :, 2]).max()) > eps:
            return False
    return True


def count_live_writer_units(lst: asm.Listing, eps: float = 1e-4) -> int:
    """Fast vectorized count of active OV + MLP writer units in `lst`."""
    total = 0
    for ly in lst.layers:
        if ly.ov.size > 0:
            total += int(np.count_nonzero(np.abs(ly.ov[:, :, 2]).max(axis=-1) > eps))
        if ly.mlp.shape[0] > 0:
            total += int(np.count_nonzero(np.abs(ly.mlp[:, 2]).max(axis=-1) > eps))
    return total


def live_writer_units(lst: asm.Listing, eps: float = 1e-4) -> list[str]:
    """List all currently active writer units (OV and MLP) in `lst`."""
    out: list[str] = []
    for l, ly in enumerate(lst.layers):
        for h in range(ly.heads):
            for c in range(ly.head_dim):
                if float(np.abs(ly.ov[h, c, 2]).max()) > eps:
                    out.append(f"L{l} OV {h}.{c}")
        if ly.mlp.shape[0] > 0:
            for m in range(ly.mlp.shape[0]):
                if float(np.abs(ly.mlp[m, 2]).max()) > eps:
                    out.append(f"L{l} MLP {m}")
    return out


def kl_and_tail(
    ref_out: torch.Tensor,
    cand_out: torch.Tensor,
    *,
    is_scalar: bool = False,
    pos_mask: torch.Tensor | None = None,
    reads_ref: torch.Tensor | None = None,
    ref_hidden_stats: tuple[torch.Tensor, torch.Tensor] | None = None,
    return_hidden: bool = False,
) -> tuple[float, float, float | None]:
    """Exact mean KL + worst-1% tail KL (or variance-normalized MSE + R^2 for C=1).

    When `return_hidden=True` and `reads_ref` is provided (for `out >= 4096`), computes exact KL
    directly from post-final-norm hidden states via `rslens.kl` without materializing `[B, T, V]`.
    Returns `(mean_kl, tail_kl, agree_or_r2)`.
    """
    if is_scalar:
        yr = ref_out.detach().float().reshape(-1)
        yc = cand_out.detach().to(device=yr.device, dtype=torch.float32).reshape(-1)
        pm_use = pos_mask
        if pm_use is not None:
            pm_t = pm_use.detach().to(device=yr.device, dtype=torch.bool)
            if pm_t.ndim == 2 and ref_out.ndim >= 2 and ref_out.shape[1] == 1 and pm_t.shape[1] > 1:
                pm_t = pm_t[:, -1:]
            pm_f = pm_t.reshape(-1)
            if pm_f.numel() == yr.numel():
                yr, yc = yr[pm_f], yc[pm_f]
                pm_use = pm_t
            else:
                pm_use = None
        if yr.numel() == 0:
            return 0.0, 0.0, 1.0
        var_r = max(float(yr.var(unbiased=False).item()), 1e-8)
        sq = (yr - yc).square()
        div = sq / (2.0 * var_r)
        k_top = max(1, int(math.ceil(0.01 * int(div.numel()))))
        mean_d = float(div.mean().item())
        tail_d = float(div.topk(k_top, sorted=False).values.mean().item())
        r2 = float(rslens_kl.scalar_r2(ref_out, cand_out, pos_mask=pm_use))
        return max(0.0, mean_d), max(0.0, tail_d), r2

    if return_hidden and reads_ref is not None:
        reads_dev = reads_ref.to(ref_out.device)
        if ref_hidden_stats is None:
            ref_ent, ref_expw = rslens_kl.precompute_hidden_kl_ref_from_hidden(
                ref_out.detach(), reads_dev
            )
        else:
            ref_ent, ref_expw = ref_hidden_stats
        mean_kl, tail_kl = rslens_kl.kl_stats_hidden(
            cand_out.detach().to(ref_out.device),
            ref_ent,
            ref_expw,
            reads_dev,
            pos_mask=(None if pos_mask is None else pos_mask.to(ref_out.device)),
        )
        return max(0.0, float(mean_kl)), max(0.0, float(tail_kl)), None

    mean_kl, tail_kl = rslens_kl.kl_stats(
        ref_out.detach(),
        cand_out.detach().to(ref_out.device),
        pos_mask=(None if pos_mask is None else pos_mask.to(ref_out.device)),
    )
    rp = ref_out.detach().argmax(dim=-1)
    cp = cand_out.detach().to(ref_out.device).argmax(dim=-1)
    if pos_mask is not None:
        pm = pos_mask.detach().to(device=rp.device, dtype=torch.bool)
        if pm.shape == rp.shape and pm.any():
            ag = float((rp[pm] == cp[pm]).float().mean().item())
        else:
            ag = float((rp == cp).float().mean().item())
    else:
        ag = float((rp == cp).float().mean().item())
    return max(0.0, float(mean_kl)), max(0.0, float(tail_kl)), ag


class DecompileState:
    """Unified live decompilation state & persistent checkpoint (`M = P_sym + M_rem`).

    Works identically for:
      - One-shot small-model decompilation (`decompile()` runs rounds until convergence), and
      - Multi-session LM-scale iterative peeling (`save()` / `load()` across bands/probes).
    """

    def __init__(
        self,
        orig: asm.Listing,
        *,
        tokenizer: str | None = None,
        decode_token: Any | None = None,
        encode_token: Any | None = None,
    ) -> None:
        # Share immutable read-only tables (`embed`, `pos`, `val_bias`, `reads`) between `orig` and
        # `remainder`; only deep-copy the mutable per-layer weights on `remainder`.
        self.orig = orig
        rem = copy.copy(orig)
        rem.layers = copy.deepcopy(orig.layers)
        self.remainder = rem
        self.tokenizer = tokenizer
        self.decode_token = decode_token
        self.encode_token = encode_token

        self.orig_live_units: list[str] = live_writer_units(self.orig)
        self.orig_bank_dof: int = units_dof(self.orig, self.orig_live_units)

        self.ledger: dict[str, Stream] = {}
        self.ledger_env: dict[str, shrdlu.StreamVal] = {}
        self.circuits: list[CommittedCircuit] = []
        self.committed_units: set[str] = set()
        self.deferred_units: set[str] = set()
        self.round_idx: int = 0
        self._stream_counter: int = 0

        self._prep_orig: interp.PreparedListing | None = None
        self._prep_rem: interp.PreparedListing | None = None
        self._prep_dev: torch.device | None = None
        self._prep_dt: torch.dtype | None = None
        self._base_run: interp.Run | None = None
        self._ledger_x_key: tuple[Any, ...] | None = None
        self._rem_unit_count: int | None = len(self.orig_live_units)
        self._sv_cache: dict[tuple[Any, ...], shrdlu.StreamVal | None] = {}
        self._round_cache: dict[str, Any] | None = None

    @staticmethod
    def _batch_key(x: torch.Tensor) -> tuple[Any, ...]:
        if x.numel() == 0:
            return (id(x), tuple(x.shape), 0.0, 0.0)
        flat = x.reshape(-1)
        return (id(x), tuple(x.shape), float(flat[0].item()), float(flat[-1].item()))

    def next_name(self, prefix: str = "s") -> str:
        existing = {c.name for c in self.circuits}
        while True:
            nm = f"{prefix}{self._stream_counter}"
            self._stream_counter += 1
            if nm not in self.ledger and nm not in existing and nm not in ("in", "x", "pos", "one", "n", "out", "j"):
                return nm

    def _invalidate_rem_cache(self, mutated_layers: list[int] | None = None) -> None:
        self._rem_unit_count = None
        self._round_cache = None
        if self._prep_rem is None:
            return
        if mutated_layers and self._prep_dev is not None and self._prep_dt is not None:
            for l in mutated_layers:
                if 0 <= l < len(self._prep_rem.layers):
                    self._prep_rem.layers[l] = interp.prepare_layer(
                        self.remainder.layers[l],
                        self.remainder.d,
                        self.remainder.conv_size,
                        self._prep_dev,
                        self._prep_dt,
                    )
        else:
            self._prep_rem = None

    def ensure_prepared(
        self,
        dev: torch.device,
        dt: torch.dtype,
    ) -> tuple[interp.PreparedListing, interp.PreparedListing]:
        if self._prep_dev != dev or self._prep_dt != dt:
            self._prep_orig = None
            self._prep_rem = None
            self._prep_dev = dev
            self._prep_dt = dt
        if self._prep_orig is None:
            self._prep_orig = interp.prepare_listing(self.orig, dev, dt)
        if self._prep_rem is None:
            self._prep_rem = interp.prepare_listing(self.remainder, dev, dt)
        return self._prep_orig, self._prep_rem

    def init_input_ledger(self, x: torch.Tensor, dev: torch.device, dt: torch.dtype) -> interp.Run:
        """Initialize Layer-0 input streams (`in`/`x`, `pos` if APE `btga`, `one`) from `orig`."""
        prep_orig, _ = self.ensure_prepared(dev, dt)
        B, T = int(x.shape[0]), int(x.shape[1])
        use_hidden = self.orig.out >= 4096
        base_run = interp.interpret(
            self.orig,
            x.to(dev),
            dtype=dt,
            device=dev,
            prepared=prep_orig,
            logits_only=True,
            return_hidden=use_hidden,
        )
        self._base_run = base_run
        self._ledger_x_key = self._batch_key(x)
        self._sv_cache.clear()
        self._round_cache = None
        d = self.orig.d

        self.ledger.clear()
        self.ledger_env.clear()
        x_np = tensor_to_np(x, np.float64)
        if self.orig.vocab is not None:
            iv = np.clip(np.rint(x_np).astype(np.int64), 0, max(0, self.orig.vocab - 1))
            w_tok = np.asarray(self.orig.embed[iv], dtype=np.float32) if self.orig.embed is not None else np.zeros((B, T, d), dtype=np.float32)
            self.ledger["in"] = Stream(
                name="in",
                kind="int",
                expr="in",
                delta=w_tok,
                sym=x_np,
                domain=self.orig.vocab,
                bank=0,
            )
            self.ledger_env["in"] = shrdlu.StreamVal(x.detach().cpu().long(), "int", domain=self.orig.vocab)
        else:
            if self.orig.embed is not None and self.orig.embed.shape[0] >= 1:
                w_x = (x_np[..., None] * self.orig.embed[0].astype(np.float64)[None, None, :]).astype(np.float32)
            else:
                w_x = np.zeros((B, T, d), dtype=np.float32)
            self.ledger["x"] = Stream(
                name="x",
                kind="real",
                expr="x",
                delta=w_x,
                sym=x_np,
                bank=0,
            )
            self.ledger_env["x"] = shrdlu.StreamVal(x.detach().cpu().double(), "real")

        if self.orig.pos_embed and self.orig.arch == "btga" and self.orig.pos is not None:
            w_pos = np.broadcast_to(self.orig.pos[:T].astype(np.float32)[None, :, :], (B, T, d)).copy()
            pos_sym = np.broadcast_to(np.arange(T, dtype=np.float64)[None, :], (B, T)).copy()
            self.ledger["pos"] = Stream(
                name="pos",
                kind="int",
                expr="pos",
                delta=w_pos,
                sym=pos_sym,
                domain=T,
                is_pos=True,
                is_pos_clock=True,
                bank=0,
            )
            pos_t = torch.arange(T, dtype=torch.long).unsqueeze(0).expand(B, T).clone()
            self.ledger_env["pos"] = shrdlu.StreamVal(pos_t, "int", domain=T)

        if self.orig.val_bias is not None:
            w_one = np.broadcast_to(self.orig.val_bias.astype(np.float32)[None, None, :], (B, T, d)).copy()
        else:
            w_one = np.zeros((B, T, d), dtype=np.float32)
        self.ledger["one"] = Stream(
            name="one",
            kind="real",
            expr=1,
            delta=w_one,
            sym=np.ones((B, T), dtype=np.float64),
            bank=0,
        )
        return base_run

    def current_bindings(self) -> list[tuple[str, Any]]:
        return [(c.name, c.expr) for c in self.circuits]

    def eval_stream_for_batch(
        self,
        expr: Any,
        x: torch.Tensor,
        *,
        env: dict[str, shrdlu.StreamVal] | None = None,
        use_cache: bool = True,
    ) -> shrdlu.StreamVal | None:
        if use_cache and env is not None or (use_cache and env is None):
            ckey = (self._batch_key(x), shrdlu.format_expr(expr, width=10_000))
            if ckey in self._sv_cache:
                return self._sv_cache[ckey]
            sv = eval_expr_in_env(
                self.orig,
                expr,
                x,
                self.current_bindings(),
                initial_env=env if env is not None else self.ledger_env,
                tokenizer=self.tokenizer,
                encode_token=self.encode_token,
            )
            if len(self._sv_cache) < 2048:
                self._sv_cache[ckey] = sv
            return sv
        return eval_expr_in_env(
            self.orig,
            expr,
            x,
            self.current_bindings(),
            initial_env=env if env is not None else self.ledger_env,
            tokenizer=self.tokenizer,
            encode_token=self.encode_token,
        )

    def build_inject_resid(
        self,
        x: torch.Tensor,
        *,
        dev: torch.device,
        dt: torch.dtype,
        extra_circuits: list[tuple[CommittedCircuit, shrdlu.StreamVal]] | None = None,
        b_slice: slice | None = None,
        base_inj: dict[tuple[int, str], torch.Tensor] | None = None,
    ) -> dict[tuple[int, str], torch.Tensor]:
        """Sum committed bridge injections `feat @ W + b` at each `(layer, sublayer)` for `remainder`."""
        B, T = int(x.shape[0]), int(x.shape[1])
        acc: dict[tuple[int, str], np.ndarray] = {}

        def _add_bridge(cc: CommittedCircuit, br: SiteBridge, sv: shrdlu.StreamVal, b_sl: slice | None) -> None:
            sym = sv.data.detach().cpu().numpy().astype(np.float64)
            isn = sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None
            if b_sl is not None:
                sym = sym[b_sl]
                if isn is not None:
                    isn = isn[b_sl]
            fmode = br.feat_kind if br.feat_kind in ("scalar", "onehot", "embed", "clock", "curve") else "auto"
            emb_tab = self.orig.embed if (fmode == "embed" and self.orig.embed is not None) else None
            eff_kind = normalize_kind(cc.kind or sv.kind)
            feats, _, _ = features_from_sym(
                sym,
                eff_kind,
                br.domain if br.domain is not None else sv.domain,
                isn,
                max_one_hot=max(64, int(br.W.shape[0])),
                max_features=max(64, int(br.W.shape[0])),
                feat_mode=fmode,
                embed_table=emb_tab,
                is_pos=cc.is_pos,
                force_has_none=br.has_none,
            )
            # Align feature dimension with fitted bridge W
            F_w = int(br.W.shape[0])
            if feats.shape[-1] < F_w:
                pad = np.zeros((*feats.shape[:-1], F_w - feats.shape[-1]), dtype=np.float64)
                feats = np.concatenate([feats, pad], axis=-1)
            elif feats.shape[-1] > F_w:
                feats = feats[..., :F_w]
            # Align sequence length for readout="last" final layer
            if self.orig.readout == "last" and br.layer == self.orig.n_layers - 1 and feats.shape[1] > 1:
                feats = feats[:, -1:]
            delta = feats @ br.W.astype(np.float64) + br.b.astype(np.float64)
            key = (br.layer, br.sublayer)
            if key in acc:
                if acc[key].shape[1] == delta.shape[1]:
                    acc[key] = acc[key] + delta
                elif acc[key].shape[1] == 1 and delta.shape[1] > 1:
                    acc[key] = acc[key] + delta[:, -1:]
                else:
                    acc[key] = acc[key][:, -1:] + delta
            else:
                acc[key] = delta

        if base_inj is None:
            same_batch = (b_slice is not None) or (self._ledger_x_key == self._batch_key(x))
            fresh_env: dict[str, shrdlu.StreamVal] | None = None
            for c in self.circuits:
                sv = self.ledger_env.get(c.name) if same_batch else None
                ok_sv = (
                    sv is not None
                    and int(sv.data.shape[1]) == T
                    and (
                        (b_slice is None and int(sv.data.shape[0]) == B)
                        or (b_slice is not None and int(sv.data[b_slice].shape[0]) == B)
                    )
                )
                if not ok_sv:
                    if fresh_env is None:
                        fresh_env = {}
                    sv = self.eval_stream_for_batch(c.expr, x, env=fresh_env, use_cache=False)
                    if sv is None:
                        continue
                    fresh_env[c.name] = sv
                    b_use = None
                else:
                    b_use = b_slice
                if not c.bridges:
                    continue
                for br in c.bridges:
                    _add_bridge(c, br, sv, b_use)

        if extra_circuits:
            for c_ex, sv_ex in extra_circuits:
                b_use = b_slice if (b_slice is not None and int(sv_ex.data.shape[0]) > B) else None
                for br in c_ex.bridges:
                    _add_bridge(c_ex, br, sv_ex, b_use)

        out: dict[tuple[int, str], torch.Tensor] = {}
        if base_inj is not None:
            for k, t_b in base_inj.items():
                out[k] = t_b
        for k, v in acc.items():
            t_v = torch.as_tensor(np.ascontiguousarray(v, dtype=np.float32), device=dev, dtype=dt)
            if k in out:
                t_old = out[k]
                if t_old.shape[1] == t_v.shape[1]:
                    out[k] = t_old + t_v
                elif t_old.shape[1] == 1 and t_v.shape[1] > 1:
                    out[k] = t_old + t_v[:, -1:]
                else:
                    out[k] = t_old[:, -1:] + t_v
            else:
                out[k] = t_v
        return out

    def run_hybrid(
        self,
        x: torch.Tensor,
        *,
        dev: torch.device,
        dt: torch.dtype,
        logits_only: bool = True,
        return_hidden: bool | None = None,
        extra_circuits: list[tuple[CommittedCircuit, shrdlu.StreamVal]] | None = None,
        extra_ablate: list[str] | None = None,
        b_slice: slice | None = None,
        inject_resid: dict[tuple[int, str], torch.Tensor] | None = None,
        base_inj: dict[tuple[int, str], torch.Tensor] | None = None,
        cache_layers: set[int] | None = None,
    ) -> interp.Run:
        """Run `M_rem(x) + committed bridges` cleanly."""
        _, prep_rem = self.ensure_prepared(dev, dt)
        use_hidden = (self.orig.out >= 4096) if return_hidden is None else bool(return_hidden)
        if inject_resid is not None and not extra_circuits:
            inj = inject_resid
        else:
            inj = self.build_inject_resid(
                x, dev=dev, dt=dt, extra_circuits=extra_circuits, b_slice=b_slice, base_inj=base_inj,
            )
        ablate_map = {str(u).rstrip("+-"): 0.0 for u in extra_ablate} if extra_ablate else None
        return interp.interpret(
            self.remainder,
            x.to(dev),
            ablate=ablate_map,
            inject_resid=inj or None,
            dtype=dt,
            device=dev,
            prepared=prep_rem,
            logits_only=logits_only,
            return_hidden=use_hidden,
            defer_units=False,
            drop_writes=logits_only,
            cache_layers=cache_layers,
        )

    def commit_circuit(
        self,
        cc: CommittedCircuit,
        sv: shrdlu.StreamVal,
        delta_actual: np.ndarray,
    ) -> None:
        """Commit a verified circuit to the Ledger and peel its units from `remainder`."""
        self.circuits.append(cc)
        sym_np = sv.data.detach().cpu().numpy().astype(np.float64)
        isn_np = sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None

        self.ledger[cc.name] = Stream(
            name=cc.name,
            kind=normalize_kind(cc.kind),
            expr=cc.expr,
            delta=delta_actual.astype(np.float32),
            sym=sym_np,
            domain=cc.domain,
            is_none=isn_np,
            is_pos=cc.is_pos,
            is_pos_clock=cc.is_pos_clock,
            layer=cc.layer,
            sublayer=cc.sublayer,
            bank=cc.bank,
            units=list(cc.units),
            write_dir=None,
            notes=cc.notes,
        )
        self.ledger_env[cc.name] = sv

        for u in cc.units:
            self.committed_units.add(str(u).rstrip("+-"))
        zero_units_inplace(self.remainder, cc.units)
        mut_layers = sorted({cc.layer} | {br.layer for br in cc.bridges}) if cc.layer >= 0 else None
        prune_dead_remainder(self.remainder, layers=mut_layers)
        self._invalidate_rem_cache(mutated_layers=mut_layers)

    @property
    def remainder_units(self) -> int:
        if self._rem_unit_count is None:
            self._rem_unit_count = count_live_writer_units(self.remainder)
        return self._rem_unit_count

    @property
    def hole_fraction(self) -> float:
        total = len(self.orig_live_units)
        if total == 0:
            return 0.0
        return float(self.remainder_units) / float(total)

    def save(self, out_dir: str | Path, *, write_etaoin: bool = True) -> Path:
        """Persist checkpoint (`program.shrdlu`, `remainder.etaoin`, `bridges.npz`, `checkpoint.json`)."""
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        bindings = self.current_bindings()
        body = [["define", nm, ex] for nm, ex in bindings]
        out_type: Any = "real" if self.orig.out == 1 else ["vec", "out"]
        from_refs = [c.name for c in self.circuits[-4:]] or (["in"] if self.orig.vocab is not None else ["x"])
        body.append(["?", ["from", *from_refs], ["type", out_type]])
        prog = make_program(self.orig, self.orig.n, body, tokenizer=self.tokenizer)
        (p / "program.shrdlu").write_text(shrdlu.format_program(prog))
        # Avoid dumping multi-GB ASCII etaoin on 300M-scale models
        if write_etaoin and self.orig_bank_dof <= 200_000:
            (p / "remainder.etaoin").write_text(asm.format_listing(self.remainder))
        br_arrays: dict[str, np.ndarray] = {}
        circ_docs: list[dict[str, Any]] = []
        for ci, c in enumerate(self.circuits):
            b_meta: list[dict[str, Any]] = []
            for bi, br in enumerate(c.bridges):
                wk = f"c{ci}_b{bi}_W"
                bk = f"c{ci}_b{bi}_b"
                br_arrays[wk] = br.W.astype(np.float32)
                br_arrays[bk] = br.b.astype(np.float32)
                b_meta.append({
                    "layer": br.layer,
                    "sublayer": br.sublayer,
                    "feat_kind": br.feat_kind,
                    "domain": br.domain,
                    "has_none": br.has_none,
                    "W_key": wk,
                    "b_key": bk,
                })
            circ_docs.append({
                "name": c.name,
                "kind": c.kind,
                "expr": shrdlu.format_expr(c.expr),
                "score_expr": (shrdlu.format_expr(c.score_expr) if c.score_expr is not None else None),
                "units": c.units,
                "dep_units": c.dep_units,
                "layer": c.layer,
                "sublayer": c.sublayer,
                "bank": c.bank,
                "domain": c.domain,
                "is_pos": c.is_pos,
                "is_pos_clock": c.is_pos_clock,
                "bank_dof": c.bank_dof,
                "expr_dof": c.expr_dof,
                "bridge_dof": c.bridge_dof,
                "local_r2": c.local_r2,
                "causal_kl": c.causal_kl,
                "causal_tail_kl": c.causal_tail_kl,
                "ctrl_kl": c.ctrl_kl,
                "round_added": c.round_added,
                "notes": c.notes,
                "bridges": b_meta,
            })
        np.savez(p / "bridges.npz", **br_arrays)
        meta = {
            "round_idx": self.round_idx,
            "stream_counter": self._stream_counter,
            "tokenizer": self.tokenizer,
            "hole_fraction": self.hole_fraction,
            "remainder_units": self.remainder_units,
            "orig_units": len(self.orig_live_units),
            "circuits": circ_docs,
        }
        (p / "checkpoint.json").write_text(json.dumps(meta, indent=2) + "\n")
        return p

    @classmethod
    def load(
        cls,
        in_dir: str | Path,
        *,
        orig: asm.Listing,
        decode_token: Any | None = None,
        encode_token: Any | None = None,
    ) -> DecompileState:
        p = Path(in_dir)
        meta = json.loads((p / "checkpoint.json").read_text())
        st = cls(orig, tokenizer=meta.get("tokenizer"), decode_token=decode_token, encode_token=encode_token)
        st.round_idx = int(meta.get("round_idx", 0))
        st._stream_counter = int(meta.get("stream_counter", len(meta.get("circuits", []))))
        br_path = p / "bridges.npz"
        br_data: dict[str, np.ndarray] = {}
        if br_path.exists():
            with np.load(br_path) as npz:
                for k in npz.files:
                    br_data[k] = np.asarray(npz[k], dtype=np.float32)
        for cd in meta.get("circuits", []):
            bridges: list[SiteBridge] = []
            for bm in cd.get("bridges", []):
                bridges.append(SiteBridge(
                    layer=int(bm["layer"]),
                    sublayer=str(bm["sublayer"]),
                    feat_kind=str(bm["feat_kind"]),
                    domain=bm.get("domain"),
                    W=br_data[bm["W_key"]],
                    b=br_data[bm["b_key"]],
                    has_none=bool(bm.get("has_none", False)),
                ))
            expr_parsed = shrdlu.ast._read_shrdlu(cd["expr"])[0]
            sc_raw = cd.get("score_expr")
            score_parsed = shrdlu.ast._read_shrdlu(sc_raw)[0] if sc_raw is not None else None
            cc = CommittedCircuit(
                name=str(cd["name"]),
                kind=str(cd["kind"]),
                expr=expr_parsed,
                units=list(cd.get("units", [])),
                dep_units=list(cd.get("dep_units", [])),
                layer=int(cd.get("layer", -1)),
                sublayer=str(cd.get("sublayer", "attn")),
                bank=int(cd.get("bank", 0)),
                domain=cd.get("domain"),
                is_pos=bool(cd.get("is_pos", False)),
                is_pos_clock=bool(cd.get("is_pos_clock", False)),
                bank_dof=int(cd.get("bank_dof", 1)),
                expr_dof=int(cd.get("expr_dof", 1)),
                bridge_dof=int(cd.get("bridge_dof", 0)),
                local_r2=float(cd.get("local_r2", 1.0)),
                causal_kl=float(cd.get("causal_kl", 0.0)),
                causal_tail_kl=float(cd.get("causal_tail_kl", 0.0)),
                ctrl_kl=float(cd.get("ctrl_kl", 0.0)),
                bridges=bridges,
                round_added=int(cd.get("round_added", 0)),
                notes=str(cd.get("notes", "")),
                score_expr=score_parsed,
            )
            st.circuits.append(cc)
            for u in cc.units:
                st.committed_units.add(str(u).rstrip("+-"))
            zero_units_inplace(st.remainder, cc.units)
        prune_dead_remainder(st.remainder)
        st._invalidate_rem_cache()
        return st
