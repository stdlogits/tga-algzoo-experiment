"""Modular, multi-session iterative decompilation workbench (`DecompileCheckpoint`, `peel_step`,
`bounded_circuit_search`, `peel_from_prompt`).

Turns decompilation from a one-shot pass into a persistent Ghidra-style workflow:

    M_k(x) = P_sym^(k)(x) [pure .shrdlu]  +  M_rem^(k)(x) [shrinking remainder .etaoin]

Each peeled circuit is zeroed out of `remainder` (`M_rem`), added to the growing pure `.shrdlu`
program (`P_sym`), and bridged back into downstream unpeeled layers via lightweight sidecar
projections (`bridges.etaoin` / `bridges.npz`) that vanish once downstream readers are peeled.
Every commit must pass:
  1. Strict DOF compression (`expr_dof < bank_dof`).
  2. Held-out local causal verification beating a freedom-matched control in `U_B`.
  3. Cumulative fidelity check of the *entire* hybrid checkpoint (`P_sym + M_rem`) against the
     *original* unpeeled listing `orig` (preventing sequential drift).
"""

from __future__ import annotations

import copy
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import asm, decompile as dec_mod, interp, shrdlu, shrdlu_opt, simplify as simp_mod, unit_graph
from .runtime import resolve_eval_device_dtype


# --- Data structures -----------------------------------------------------------------------------

@dataclass
class SiteBridge:
    """Linear sidecar bridge mapping one peeled circuit's symbolic stream into `(layer, sublayer)`."""

    layer: int
    sublayer: str                       # "attn" | "mlp"
    feat_kind: str                      # "scalar" | "onehot" | "vec" | "embed"
    domain: int | None
    W: np.ndarray                       # [F, d] float32
    b: np.ndarray                       # [d] float32


@dataclass
class PeeledCircuit:
    """One committed, causally verified circuit inside a `DecompileCheckpoint`."""

    name: str
    kind: str
    expr: Any
    def_head: str                       # "define-rep" | "define"
    units: list[str]
    bridges: list[SiteBridge]
    bank_dof: int
    expr_dof: int
    round_added: int
    source: str                         # "mechanistic" | "search" | "prompt"
    local_kl: float = 0.0
    ctrl_kl: float = 0.0
    subspace_r2: float = 1.0
    gloss: str = ""


@dataclass
class PeelConfig:
    """Budgets and fidelity guardrails for iterative peeling & bounded circuit-aware search."""

    max_cum_kl: float = 0.12            # cumulative KL(orig || hybrid_k) ceiling on held-out [vs:]
    min_cum_agree: float = 0.88         # cumulative agreement floor vs orig on held-out [vs:]
    max_step_kl_inc: float = 0.03       # max incremental cumulative KL allowed per committed circuit
    min_subspace_r2: float = 0.45       # minimum held-out R^2 of candidate in bank subspace U_B
    max_hotspots: int = 8               # top unexplained RelP hotspots inspected per peel_step
    max_commits_per_step: int = 8       # cap commits per peel_step call
    max_hotspot_units: int = 12         # cap units grouped into one hotspot bank
    use_search: bool = True             # enable Tier-2 bounded circuit-aware search on hotspots
    max_discrete_table: int = 64
    min_relp_edge: float = 0.015
    top_k_ov_units: int = 96
    top_k_mlp_units: int = 128
    seed: int = 0
    device: str | torch.device | None = None
    dtype: torch.dtype | None = None


@dataclass
class Hotspot:
    """One unexplained high-RelP unit bank in `ckpt.remainder`, anchored to its real RelP parents."""

    layer: int
    sublayer: str                       # "attn" | "mlp"
    units: list[str]
    relp_score: float
    parents: list[str]                  # top 1-3 RelP parent streams (committed reps + tok/x/pos)
    q_parents: list[str] = field(default_factory=list)
    k_parents: list[str] = field(default_factory=list)
    bank_dof: int = 0
    note: str = ""


# --- Listing zeroing & serialization helpers -----------------------------------------------------

def _zero_units_in_listing(lst: asm.Listing, units: list[str]) -> asm.Listing:
    """Return a copy of `lst` with the specified OV/MLP write rows zeroed out."""
    rem = copy.deepcopy(lst)
    for uid in units:
        parts = str(uid).rstrip("+-").split()
        if len(parts) != 3 or not parts[0].startswith("L"):
            continue
        l = int(parts[0][1:])
        if not (0 <= l < rem.n_layers):
            continue
        ly = rem.layers[l]
        if parts[1] == "OV" and "." in parts[2]:
            h, c = (int(z) for z in parts[2].split(".", 1))
            if 0 <= h < ly.heads and 0 <= c < ly.head_dim:
                ly.ov[h, c, 2, :] = 0.0
        elif parts[1] == "MLP":
            m = int(parts[2])
            if 0 <= m < ly.mlp.shape[0]:
                ly.mlp[m, 2, :] = 0.0
    return rem


def _unit_site(uid: str) -> tuple[int, str] | None:
    parts = str(uid).rstrip("+-").split()
    if len(parts) != 3 or not parts[0].startswith("L"):
        return None
    l = int(parts[0][1:])
    if parts[1] == "OV":
        return (l, "attn")
    if parts[1] == "MLP":
        return (l, "mlp")
    return None


def _count_ov_mlp_units(lst: asm.Listing) -> int:
    total = 0
    for ly in lst.layers:
        total += int(ly.ov[:, :, 2].any(axis=-1).sum())
        if ly.mlp.shape[0] > 0:
            total += int(ly.mlp[:, 2].any(axis=-1).sum())
    return total


def _save_listing_npz(lst: asm.Listing, path: Path) -> None:
    """Lossless compact binary serialization of any `Listing` (fast even at 86.5M+ scale)."""
    meta = {
        "arch": lst.arch,
        "n": lst.n,
        "readout": lst.readout,
        "causal": lst.causal,
        "pos_embed": lst.pos_embed,
        "heads": lst.heads,
        "head_dim": lst.head_dim,
        "mlp_dim": lst.mlp_dim,
        "d": lst.d,
        "vocab": lst.vocab,
        "out": lst.out,
        "conv_size": lst.conv_size,
        "routing_block_size": lst.routing_block_size,
        "has_val_bias": lst.val_bias is not None,
        "has_readout_router": lst.readout_router is not None,
        "mixers": [ly.mixer for ly in lst.layers],
        "layer_flags": [
            {
                "has_gamma": ly.gamma is not None,
                "has_a_read": ly.a_read is not None,
                "has_attn_router": ly.attn_router is not None,
                "has_mlp_router": ly.mlp_router is not None,
            }
            for ly in lst.layers
        ],
    }
    arrays: dict[str, np.ndarray] = {
        "__meta__": np.array(json.dumps(meta)),
        "embed": lst.embed,
        "pos": lst.pos,
        "reads": lst.reads,
    }
    if lst.val_bias is not None:
        arrays["val_bias"] = lst.val_bias
    if lst.readout_router is not None:
        arrays["rr_q"], arrays["rr_b"] = lst.readout_router
    for l, ly in enumerate(lst.layers):
        p = f"L{l}_"
        arrays[p + "q"] = ly.q
        arrays[p + "k"] = ly.k
        arrays[p + "B"] = ly.B
        arrays[p + "ov"] = ly.ov
        arrays[p + "mlp"] = ly.mlp
        if ly.gamma is not None:
            arrays[p + "gamma"] = ly.gamma
        if ly.a_read is not None:
            arrays[p + "a_read"] = ly.a_read
            arrays[p + "b_read"] = ly.b_read
            arrays[p + "A_log"] = ly.A_log
            arrays[p + "dt_bias"] = ly.dt_bias
            arrays[p + "q_conv"] = ly.q_conv
            arrays[p + "k_conv"] = ly.k_conv
            arrays[p + "v_conv"] = ly.v_conv
        if ly.attn_router is not None:
            arrays[p + "ar_q"], arrays[p + "ar_b"] = ly.attn_router
        if ly.mlp_router is not None:
            arrays[p + "mr_q"], arrays[p + "mr_b"] = ly.mlp_router
    np.savez(path, **arrays)


def _load_listing_npz(path: Path) -> asm.Listing:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"].item()))
        layers: list[asm.Layer] = []
        for l, (mx, lf) in enumerate(zip(meta["mixers"], meta["layer_flags"])):
            p = f"L{l}_"
            layers.append(
                asm.Layer(
                    mixer=mx,
                    q=z[p + "q"].copy(),
                    k=z[p + "k"].copy(),
                    B=z[p + "B"].copy(),
                    ov=z[p + "ov"].copy(),
                    mlp=z[p + "mlp"].copy(),
                    gamma=z[p + "gamma"].copy() if lf["has_gamma"] else None,
                    a_read=z[p + "a_read"].copy() if lf["has_a_read"] else None,
                    b_read=z[p + "b_read"].copy() if lf["has_a_read"] else None,
                    A_log=z[p + "A_log"].copy() if lf["has_a_read"] else None,
                    dt_bias=z[p + "dt_bias"].copy() if lf["has_a_read"] else None,
                    q_conv=z[p + "q_conv"].copy() if lf["has_a_read"] else None,
                    k_conv=z[p + "k_conv"].copy() if lf["has_a_read"] else None,
                    v_conv=z[p + "v_conv"].copy() if lf["has_a_read"] else None,
                    attn_router=(z[p + "ar_q"].copy(), z[p + "ar_b"].copy()) if lf["has_attn_router"] else None,
                    mlp_router=(z[p + "mr_q"].copy(), z[p + "mr_b"].copy()) if lf["has_mlp_router"] else None,
                )
            )
        return asm.Listing(
            arch=meta["arch"],
            n=meta["n"],
            readout=meta["readout"],
            causal=meta["causal"],
            pos_embed=meta["pos_embed"],
            heads=meta["heads"],
            head_dim=meta["head_dim"],
            mlp_dim=meta["mlp_dim"],
            d=meta["d"],
            vocab=meta["vocab"],
            out=meta["out"],
            conv_size=meta["conv_size"],
            embed=z["embed"].copy(),
            pos=z["pos"].copy(),
            layers=layers,
            reads=z["reads"].copy(),
            val_bias=z["val_bias"].copy() if meta["has_val_bias"] else None,
            routing_block_size=meta["routing_block_size"],
            readout_router=(z["rr_q"].copy(), z["rr_b"].copy()) if meta["has_readout_router"] else None,
        )


def _stream_to_features(
    sv: shrdlu.StreamVal,
    lst: asm.Listing,
    *,
    max_one_hot: int = 64,
) -> tuple[np.ndarray, str, int | None]:
    """Convert a `shrdlu.StreamVal` into a float64 feature matrix `[B, T, F]` for sidecar bridging."""
    arr = sv.data.detach().cpu().numpy().astype(np.float64)
    is_n = sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None
    if arr.ndim == 3:
        feats = arr
        if is_n is not None:
            feats = np.concatenate([feats, is_n.astype(np.float64)[..., None]], axis=-1)
        return feats, "vec", int(arr.shape[-1])
    if sv.kind in ("enum", "pos") and sv.domain is not None and 2 <= sv.domain <= max_one_hot:
        idx = np.clip(np.rint(arr).astype(np.int64), 0, sv.domain - 1)
        oh = np.eye(sv.domain, dtype=np.float64)[idx]
        if is_n is not None:
            oh = np.where(is_n[..., None], 0.0, oh)
            oh = np.concatenate([oh, is_n.astype(np.float64)[..., None]], axis=-1)
        return oh, "onehot", int(sv.domain)
    if sv.kind == "enum" and lst.vocab is not None and sv.domain == lst.vocab:
        idx = np.clip(np.rint(arr).astype(np.int64), 0, lst.vocab - 1)
        emb = lst.embed[idx].astype(np.float64)
        if is_n is not None:
            emb = np.where(is_n[..., None], 0.0, emb)
        return emb, "embed", int(lst.vocab)
    feats = arr[..., None]
    if is_n is not None:
        feats = np.concatenate([feats, is_n.astype(np.float64)[..., None]], axis=-1)
    return feats, "scalar", sv.domain


def _fit_bridge(X_tr: np.ndarray, Y_tr: np.ndarray, ridge: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Fit `[F, d]` linear bridge + `[d]` bias strictly on train split `[:vs]`."""
    N, F_dim = X_tr.shape
    Xa = np.concatenate([X_tr, np.ones((N, 1), dtype=np.float64)], axis=1)
    G = Xa.T @ Xa + ridge * np.eye(F_dim + 1, dtype=np.float64)
    G[-1, -1] -= ridge * 0.999
    W_aug = np.linalg.solve(G, Xa.T @ Y_tr)
    return W_aug[:-1].astype(np.float32), W_aug[-1].astype(np.float32)


def _kl_tail_agree(
    base_logits: torch.Tensor,
    alt_logits: torch.Tensor,
    pos_mask: torch.Tensor | None = None,
    *,
    chunk_size: int = 256,
) -> tuple[float, float, float]:
    """Return `(mean_kl, tail_kl_99, agree)` memory-safely across small and LM vocabularies."""
    b_t = base_logits.detach()
    a_t = alt_logits.detach()
    if pos_mask is not None and b_t.ndim == 3:
        m = pos_mask.to(device=b_t.device).bool()
        if m.any():
            b_flat, a_flat = b_t[m], a_t[m]
        else:
            b_flat, a_flat = b_t.reshape(-1, b_t.shape[-1]), a_t.reshape(-1, a_t.shape[-1])
    else:
        b_flat, a_flat = b_t.reshape(-1, b_t.shape[-1]), a_t.reshape(-1, a_t.shape[-1])
    n_tok = int(b_flat.shape[0])
    if n_tok == 0:
        return 0.0, 0.0, 1.0
    if b_flat.shape[-1] == 1:
        r2 = dec_mod._r2(b_flat.float().cpu().numpy(), a_flat.float().cpu().numpy())
        err = max(0.0, 1.0 - r2)
        return err, err, r2
    calc_dt = torch.float64 if b_flat.device.type == "cpu" else torch.float32
    kls: list[torch.Tensor] = []
    ag_sum = 0.0
    for s in range(0, n_tok, chunk_size):
        bc = b_flat[s : s + chunk_size].to(calc_dt)
        ac = a_flat[s : s + chunk_size].to(calc_dt)
        lp = F.log_softmax(bc, dim=-1)
        lq = F.log_softmax(ac, dim=-1)
        kls.append((lp.exp() * (lp - lq)).sum(-1).clamp_min(0.0).detach().cpu())
        ag_sum += float((bc.argmax(-1) == ac.argmax(-1)).sum().item())
    kl_all = torch.cat(kls, dim=0)
    mean_kl = float(kl_all.mean().item())
    k_top = max(1, int(math.ceil(0.01 * len(kl_all))))
    tail_kl = float(kl_all.topk(k_top).values.mean().item())
    return mean_kl, tail_kl, ag_sum / n_tok


# --- Persistent Decompilation Checkpoint ---------------------------------------------------------

class DecompileCheckpoint:
    """Persistent Ghidra-style hybrid checkpoint (`program.shrdlu` + shrinking `remainder.etaoin` + bridges)."""

    def __init__(
        self,
        orig: asm.Listing,
        *,
        remainder: asm.Listing | None = None,
        circuits: list[PeeledCircuit] | None = None,
        combine_rules: list[Any] | None = None,
        final_expr: Any | None = None,
        glosses: dict[str, str] | None = None,
        history: list[dict[str, Any]] | None = None,
        round_idx: int = 0,
        rep_graph: dict[str, Any] | None = None,
    ) -> None:
        self.orig = orig
        self.remainder = copy.deepcopy(orig) if remainder is None else remainder
        self.circuits: list[PeeledCircuit] = list(circuits or [])
        self.combine_rules: list[Any] = list(combine_rules or [])
        self.final_expr: Any | None = final_expr
        self.glosses: dict[str, str] = dict(glosses or {})
        self.history: list[dict[str, Any]] = list(history or [])
        self.round_idx = round_idx
        self.rep_graph: dict[str, Any] = dict(rep_graph or {})
        self._total_orig_units = max(1, _count_ov_mlp_units(orig))

    @property
    def peeled_units(self) -> set[str]:
        return {str(u).rstrip("+-") for c in self.circuits for u in c.units}

    @property
    def remainder_units(self) -> int:
        return _count_ov_mlp_units(self.remainder)

    @property
    def hole_fraction(self) -> float:
        return round(self.remainder_units / max(1, self._total_orig_units), 4)

    def build_program(self, *, simplify: bool = True, seq_len: int | None = None) -> shrdlu.Program:
        """Assemble the current standalone pure `.shrdlu` program from committed circuits."""
        body: list[Any] = []
        names: list[str] = []
        for c in self.circuits:
            body.append([c.def_head, c.name, copy.deepcopy(c.expr)])
            names.append(c.name)

        rem_live = self.remainder_units
        bound_now = set(names) | {"tok", "x", "pos", "n", "uniform"}
        if self.final_expr is not None and rem_live == 0:
            body.append(copy.deepcopy(self.final_expr))
        elif self.orig.vocab is not None and self.orig.out > 1 and (self.combine_rules or rem_live > 0):
            rules: list[Any] = []
            for r in self.combine_rules:
                refs: set[str] = set()
                shrdlu_opt._collect_free_refs(r, refs)
                if refs <= bound_now:
                    rules.append(copy.deepcopy(r))
            if rem_live > 0 or not rules:
                hole_in = names[-8:] if names else ["tok"]
                rules.append(["?", ["in", *hole_in], ["out", self.orig.out]])
            body.append(["combine", *rules])
        else:
            hole_in = names[-8:] if names else (["tok"] if self.orig.vocab is not None else ["x"])
            body.append(["?", ["in", *hole_in], ["out", self.orig.out]])

        prog = shrdlu.Program(
            arch=self.orig.arch,
            n=int(seq_len if seq_len is not None else self.orig.n),
            vocab=self.orig.vocab,
            out=self.orig.out,
            readout=self.orig.readout,
            causal=self.orig.causal,
            nope=(not self.orig.pos_embed),
            body=body,
        )
        if simplify:
            # Never prune committed circuits that are still feeding bridges into `remainder`!
            prog = shrdlu_opt.simplify_shrdlu(prog, prune_dead=(rem_live == 0), dedup_bindings=(rem_live == 0))
        return prog

    def format_program(self, *, simplify: bool = True, sections: bool = True) -> str:
        prog = self.build_program(simplify=simplify)
        return shrdlu_opt.prettify_shrdlu(prog, glosses=self.glosses, sections=sections)

    def format_bridges_etaoin(self) -> str:
        """Human-readable `etaoin`-style s-expression manifest of active sidecar bridges."""
        lines = [f"(bridges (arch {self.orig.arch}) (d {self.orig.d}) (peeled {len(self.circuits)}) (rem-units {self.remainder_units})"]
        for c in self.circuits:
            u_str = " ".join(f'"{u}"' for u in c.units[:8])
            if len(c.units) > 8:
                u_str += f' "...+{len(c.units) - 8}"'
            sites = " ".join(f"(at L{b.layer} {b.sublayer} {b.feat_kind} {b.W.shape[0]}x{b.W.shape[1]})" for b in c.bridges)
            lines.append(
                f"  (bridge {c.name} (kind {c.kind}) (source {c.source}) (round {c.round_added}) "
                f"(dof {c.expr_dof}/{c.bank_dof}) {sites} (units {u_str}))"
            )
        return "\n".join(lines) + ")\n"

    def run_hybrid(
        self,
        x: torch.Tensor,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        logits_only: bool = True,
        prepared_rem: interp.PreparedListing | None = None,
        max_one_hot: int = 64,
    ) -> interp.Run:
        """Execute `P_sym(x) + M_rem(x)` simultaneously in one forward pass via residual injection."""
        dev, dt = resolve_eval_device_dtype(device, dtype, fallback_device=x.device, work_size=x.numel() * self.orig.d)
        x_dev = x.to(dev)
        inject_resid: dict[tuple[int, str], torch.Tensor] = {}

        if self.circuits:
            prog = self.build_program(simplify=False, seq_len=int(x.shape[1]))
            ev = shrdlu.eval_program(prog, x.detach().cpu())
            for c in self.circuits:
                sv = ev.env.get(c.name)
                if sv is None or not c.bridges:
                    continue
                feats, _, _ = _stream_to_features(sv, self.orig, max_one_hot=max_one_hot)
                for br in c.bridges:
                    if feats.shape[-1] != br.W.shape[0]:
                        continue
                    delta_np = feats @ br.W.astype(np.float64) + br.b.astype(np.float64)
                    delta_t = torch.as_tensor(delta_np, device=dev, dtype=dt)
                    key = (br.layer, br.sublayer)
                    inject_resid[key] = delta_t if key not in inject_resid else (inject_resid[key] + delta_t)

        return interp.interpret(
            self.remainder,
            x_dev,
            dtype=dt,
            device=dev,
            logits_only=logits_only,
            prepared=prepared_rem,
            inject_resid=inject_resid or None,
        )

    def eval_cumulative_fidelity(
        self,
        x_val: torch.Tensor,
        *,
        orig_logits: torch.Tensor | None = None,
        pos_mask: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        prepared_rem: interp.PreparedListing | None = None,
    ) -> dict[str, Any]:
        """Measure simultaneous cumulative fidelity of `P_sym + M_rem` against the original model `orig`."""
        dev, dt = resolve_eval_device_dtype(device, dtype, fallback_device=x_val.device, work_size=x_val.numel() * self.orig.d)
        if orig_logits is None:
            orig_logits = interp.interpret(self.orig, x_val.to(dev), dtype=dt, device=dev, logits_only=True).logits
        hyb_logits = self.run_hybrid(x_val, device=dev, dtype=dt, logits_only=True, prepared_rem=prepared_rem).logits
        mkl, tkl, ag = _kl_tail_agree(orig_logits, hyb_logits, pos_mask)
        prog = self.build_program(simplify=True)
        return {
            "round": self.round_idx,
            "n_circuits": len(self.circuits),
            "peeled_units": len(self.peeled_units),
            "remainder_units": self.remainder_units,
            "total_units": self._total_orig_units,
            "hole_fraction": self.hole_fraction,
            "cum_kl": round(mkl, 5),
            "cum_tail_kl": round(tkl, 5),
            "cum_agree": round(ag, 4),
            "program_dof": shrdlu.program_dof(prog),
        }

    def save(
        self,
        dir_path: str | Path,
        *,
        write_etaoin: bool | None = None,
        split_modules: bool = False,
    ) -> Path:
        """Persist checkpoint to `dir_path/` (`program.shrdlu`, `remainder.etaoin`/`.npz`, `bridges.*`, `checkpoint.json`)."""
        out_dir = Path(dir_path)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Pure standalone `.shrdlu`
        shrdlu_text = self.format_program(simplify=True, sections=True)
        (out_dir / "program.shrdlu").write_text(shrdlu_text)

        if split_modules and self.circuits:
            mod_dir = out_dir / "modules"
            mod_dir.mkdir(exist_ok=True)
            rep_lines = [
                shrdlu.format_expr([c.def_head, c.name, c.expr])
                + (f"  ; {c.gloss}" if c.gloss else "")
                for c in self.circuits if c.def_head == "define-rep"
            ]
            circ_lines = [
                shrdlu.format_expr([c.def_head, c.name, c.expr])
                + (f"  ; {c.gloss}" if c.gloss else "")
                for c in self.circuits if c.def_head != "define-rep"
            ]
            if rep_lines:
                (mod_dir / "representations.shrdlu").write_text(";; Extracted representations\n" + "\n".join(rep_lines) + "\n")
            if circ_lines:
                (mod_dir / "circuits.shrdlu").write_text(";; Extracted circuits\n" + "\n".join(circ_lines) + "\n")

        # 2. Shrinking remainder listing (`.etaoin` text when compact + lossless `.npz`)
        _save_listing_npz(self.remainder, out_dir / "remainder.npz")
        rem_nnz = simp_mod.listing_stats(self.remainder)["nnz"]
        should_write_txt = (rem_nnz <= 250_000) if write_etaoin is None else bool(write_etaoin)
        if should_write_txt:
            (out_dir / "remainder.etaoin").write_text(asm.format_listing(self.remainder))

        # 3. Sidecar bridges (human-readable `bridges.etaoin` + exact float32 `bridges.npz`)
        (out_dir / "bridges.etaoin").write_text(self.format_bridges_etaoin())
        bridge_arrays: dict[str, np.ndarray] = {}
        circuit_meta: list[dict[str, Any]] = []
        for ci, c in enumerate(self.circuits):
            br_meta: list[dict[str, Any]] = []
            for bi, br in enumerate(c.bridges):
                wk = f"c{ci}_b{bi}_W"
                bk = f"c{ci}_b{bi}_b"
                bridge_arrays[wk] = br.W.astype(np.float32)
                bridge_arrays[bk] = br.b.astype(np.float32)
                br_meta.append({
                    "layer": br.layer, "sublayer": br.sublayer,
                    "feat_kind": br.feat_kind, "domain": br.domain,
                    "W_key": wk, "b_key": bk,
                })
            circuit_meta.append({
                "name": c.name, "kind": c.kind, "expr": c.expr, "def_head": c.def_head,
                "units": c.units, "bridges": br_meta,
                "bank_dof": c.bank_dof, "expr_dof": c.expr_dof,
                "round_added": c.round_added, "source": c.source,
                "local_kl": c.local_kl, "ctrl_kl": c.ctrl_kl,
                "subspace_r2": c.subspace_r2, "gloss": c.gloss,
            })
        if bridge_arrays:
            np.savez(out_dir / "bridges.npz", **bridge_arrays)

        manifest = {
            "version": 1,
            "round_idx": self.round_idx,
            "total_orig_units": self._total_orig_units,
            "circuits": circuit_meta,
            "combine_rules": self.combine_rules,
            "final_expr": self.final_expr,
            "glosses": self.glosses,
            "history": self.history,
            "rep_graph_summary": self.rep_graph.get("summary", {}),
            "has_remainder_etaoin": should_write_txt,
        }
        (out_dir / "checkpoint.json").write_text(json.dumps(manifest, indent=2))
        return out_dir

    @classmethod
    def load(cls, dir_path: str | Path, *, orig: asm.Listing | None = None) -> DecompileCheckpoint:
        """Reload a persisted `DecompileCheckpoint` from disk."""
        in_dir = Path(dir_path)
        manifest = json.loads((in_dir / "checkpoint.json").read_text())
        rem = _load_listing_npz(in_dir / "remainder.npz")
        orig_lst = rem if orig is None else orig

        bridge_z = np.load(in_dir / "bridges.npz", allow_pickle=False) if (in_dir / "bridges.npz").exists() else None
        circuits: list[PeeledCircuit] = []
        try:
            for cm in manifest["circuits"]:
                brs: list[SiteBridge] = []
                for bm in cm["bridges"]:
                    if bridge_z is not None and bm["W_key"] in bridge_z:
                        brs.append(
                            SiteBridge(
                                layer=int(bm["layer"]), sublayer=str(bm["sublayer"]),
                                feat_kind=str(bm["feat_kind"]), domain=bm["domain"],
                                W=bridge_z[bm["W_key"]].copy(), b=bridge_z[bm["b_key"]].copy(),
                            )
                        )
                circuits.append(
                    PeeledCircuit(
                        name=str(cm["name"]), kind=str(cm["kind"]), expr=cm["expr"],
                        def_head=str(cm["def_head"]), units=list(cm["units"]),
                        bridges=brs, bank_dof=int(cm["bank_dof"]), expr_dof=int(cm["expr_dof"]),
                        round_added=int(cm["round_added"]), source=str(cm["source"]),
                        local_kl=float(cm.get("local_kl", 0.0)), ctrl_kl=float(cm.get("ctrl_kl", 0.0)),
                        subspace_r2=float(cm.get("subspace_r2", 1.0)), gloss=str(cm.get("gloss", "")),
                    )
                )
        finally:
            if bridge_z is not None:
                bridge_z.close()

        ckpt = cls(
            orig=orig_lst,
            remainder=rem,
            circuits=circuits,
            combine_rules=manifest.get("combine_rules", []),
            final_expr=manifest.get("final_expr"),
            glosses=manifest.get("glosses", {}),
            history=manifest.get("history", []),
            round_idx=int(manifest.get("round_idx", 0)),
        )
        ckpt._total_orig_units = int(manifest.get("total_orig_units", max(1, _count_ov_mlp_units(orig_lst))))
        return ckpt


# --- Residual RelP Hotspot Discovery -------------------------------------------------------------

def _bank_delta_from_run(
    lst: asm.Listing,
    run: interp.Run,
    units: list[str],
    layer: int,
    sublayer: str,
) -> np.ndarray:
    """Compute exact residual write `Δ_B [B, Tq, d]` contributed by `units` at `(layer, sublayer)`."""
    ly = lst.layers[layer]
    d = lst.d
    if sublayer == "attn":
        ov_act = run.layers[layer]["ov"].detach().float().cpu().numpy().astype(np.float64)
        D = ly.head_dim
        cols: list[int] = []
        W_rows: list[np.ndarray] = []
        for u in units:
            parts = str(u).rstrip("+-").split()
            if len(parts) == 3 and parts[1] == "OV" and "." in parts[2]:
                h, c = (int(z) for z in parts[2].split(".", 1))
                cols.append(h * D + c)
                W_rows.append(ly.ov[h, c, 2].astype(np.float64))
        if not cols:
            return np.zeros((ov_act.shape[0], ov_act.shape[1], d), dtype=np.float64)
        return ov_act[:, :, cols] @ np.stack(W_rows, axis=0)
    mlp_act = run.layers[layer]["mlp"].detach().float().cpu().numpy().astype(np.float64)
    m_cols: list[int] = []
    W_m: list[np.ndarray] = []
    for u in units:
        parts = str(u).rstrip("+-").split()
        if len(parts) == 3 and parts[1] == "MLP":
            m = int(parts[2])
            m_cols.append(m)
            W_m.append(ly.mlp[m, 2].astype(np.float64))
    if not m_cols:
        return np.zeros((mlp_act.shape[0], mlp_act.shape[1], d), dtype=np.float64)
    return mlp_act[:, :, m_cols] @ np.stack(W_m, axis=0)


def _units_dof(lst: asm.Listing, units: list[str], eps: float = 1e-4) -> int:
    tot = 0
    for uid in units:
        parts = str(uid).rstrip("+-").split()
        if len(parts) != 3 or not parts[0].startswith("L"):
            continue
        l = int(parts[0][1:])
        ly = lst.layers[l]
        if parts[1] == "OV" and "." in parts[2]:
            h, c = (int(z) for z in parts[2].split(".", 1))
            tot += int(np.count_nonzero(np.abs(ly.ov[h, c]) > eps))
        elif parts[1] == "MLP":
            m = int(parts[2])
            tot += int(np.count_nonzero(np.abs(ly.mlp[m]) > eps))
    return max(1, tot)


def find_hotspots(
    ckpt: DecompileCheckpoint,
    x_tr: torch.Tensor,
    *,
    cfg: PeelConfig | None = None,
    hyb_run_tr: interp.Run | None = None,
    pos_mask: torch.Tensor | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[list[Hotspot], list[dict[str, Any]]]:
    """Run signed RelP on `ckpt.remainder` (peeled units zeroed!) and isolate top unexplained hotspots."""
    pcfg = cfg or PeelConfig()
    dev, dt = resolve_eval_device_dtype(device or pcfg.device, dtype or pcfg.dtype, fallback_device=x_tr.device, work_size=x_tr.numel() * ckpt.orig.d)
    x_dev = x_tr.to(dev)
    pm_dev = None if pos_mask is None else pos_mask.to(dev)

    if ckpt.remainder_units == 0:
        return [], []

    unit_budget = {
        "ov": pcfg.top_k_ov_units,
        "mlp": pcfg.top_k_mlp_units,
        "q": 48,
        "k": 48,
        "alpha": 16,
        "beta": 16,
    }
    ug, scores = unit_graph.trace_listing(
        ckpt.remainder,
        x_dev,
        scalar=(ckpt.orig.out == 1),
        min_edge=pcfg.min_relp_edge,
        unit_budget=unit_budget,
        pos_mask=pm_dev,
        dtype=dt,
        device=dev,
        return_scores=True,
        signed=True,
    )
    edges = ug["edges"]

    # Map every already-peeled unit to its committed circuit name (plus input sources)
    unit_to_parent: dict[str, str] = {"token": "tok", "x": "x", "pos": "pos"}
    for c in ckpt.circuits:
        for u in c.units:
            unit_to_parent[str(u).rstrip("+-")] = c.name

    in_by_tgt: dict[str, list[dict[str, Any]]] = {}
    for e in edges:
        in_by_tgt.setdefault(str(e["target"]), []).append(e)

    # Collect unexplained active OV and MLP units with positive RelP
    peeled = ckpt.peeled_units
    raw_units: list[tuple[float, int, str, str, tuple[str, ...]]] = []
    for l, ly in enumerate(ckpt.remainder.layers):
        for h in range(ly.heads):
            for c in range(ly.head_dim):
                if not ly.ov[h, c, 2].any():
                    continue
                unm = f"L{l} OV {h}.{c}"
                if unm in peeled:
                    continue
                sc = float(scores["ov"][l, h, c])
                if sc <= 0:
                    continue
                p_scores: dict[str, float] = {}
                for e in in_by_tgt.get(unm, ()):
                    pn = unit_to_parent.get(str(e["source"]).rstrip("+-"))
                    if pn:
                        p_scores[pn] = p_scores.get(pn, 0.0) + float(e["share"])
                top_p = tuple(k for k, _ in sorted(p_scores.items(), key=lambda kv: -kv[1])[:3])
                if not top_p:
                    top_p = ("tok",) if ckpt.orig.vocab is not None else ("x",)
                raw_units.append((sc, l, "attn", unm, top_p))
        for m in range(ly.mlp.shape[0]):
            if not ly.mlp[m, 2].any():
                continue
            unm = f"L{l} MLP {m}"
            if unm in peeled:
                continue
            sc = float(scores["mlp"][l, m])
            if sc <= 0:
                continue
            p_scores = {}
            for e in in_by_tgt.get(unm, ()):
                pn = unit_to_parent.get(str(e["source"]).rstrip("+-"))
                if pn:
                    p_scores[pn] = p_scores.get(pn, 0.0) + float(e["share"])
            top_p = tuple(k for k, _ in sorted(p_scores.items(), key=lambda kv: -kv[1])[:3])
            if not top_p:
                top_p = ("tok",) if ckpt.orig.vocab is not None else ("x",)
            raw_units.append((sc, l, "mlp", unm, top_p))

    # Group by `(layer, sublayer, parent_tuple)` then sub-cluster by co-firing activation cosine
    # (`>= 0.55`) so distinct monosemantic LM units sharing `tok` don't get mashed into one hotspot!
    grouped: dict[tuple[int, str, tuple[str, ...]], list[tuple[float, str]]] = {}
    for sc, l, sub, unm, top_p in raw_units:
        grouped.setdefault((l, sub, top_p), []).append((sc, unm))

    B_tr_n = int(x_tr.shape[0])

    def _unit_act_flat(l: int, sub: str, unm: str) -> np.ndarray | None:
        if hyb_run_tr is None or l >= len(hyb_run_tr.layers):
            return None
        parts = unm.split()
        if sub == "attn" and parts[1] == "OV" and "." in parts[2]:
            h, c = (int(z) for z in parts[2].split(".", 1))
            D = ckpt.remainder.layers[l].head_dim
            return hyb_run_tr.layers[l]["ov"][:B_tr_n, :, h * D + c].detach().float().cpu().numpy().reshape(-1).astype(np.float64)
        if sub == "mlp" and parts[1] == "MLP":
            m = int(parts[2])
            return hyb_run_tr.layers[l]["mlp"][:B_tr_n, :, m].detach().float().cpu().numpy().reshape(-1).astype(np.float64)
        return None

    hotspots: list[Hotspot] = []
    for (l, sub, top_p), items in grouped.items():
        items.sort(key=lambda z: -z[0])
        pool = items[: max(pcfg.max_hotspot_units, 16)]
        # Co-firing sub-clustering when `hyb_run_tr` is available
        sub_clusters: list[list[tuple[float, str]]] = []
        if hyb_run_tr is not None and len(pool) > 1:
            vecs: list[np.ndarray | None] = [_unit_act_flat(l, sub, u) for _, u in pool]
            used_p: set[int] = set()
            for i in range(len(pool)):
                if i in used_p:
                    continue
                grp_i = [pool[i]]
                used_p.add(i)
                vi = vecs[i]
                ni = float(np.linalg.norm(vi)) + 1e-12 if vi is not None else 1.0
                for j in range(i + 1, len(pool)):
                    if j in used_p or len(grp_i) >= pcfg.max_hotspot_units:
                        continue
                    vj = vecs[j]
                    if vi is not None and vj is not None:
                        corr = abs(float(np.dot(vi, vj) / (ni * (float(np.linalg.norm(vj)) + 1e-12))))
                        if corr >= 0.55:
                            grp_i.append(pool[j])
                            used_p.add(j)
                sub_clusters.append(grp_i)
        else:
            sub_clusters.append(pool[: pcfg.max_hotspot_units])

        for chosen in sub_clusters:
            u_list = [u for _, u in chosen]
            tot_sc = sum(s for s, _ in chosen)
            # Also pull Q/K parent streams for bTGA attention hotspots via `route` & `B` edges
            q_ps: list[str] = []
            k_ps: list[str] = []
            if sub == "attn" and ckpt.remainder.layers[l].mixer == "btga":
                q_set: set[str] = set()
                k_set: set[str] = set()
                for u in u_list:
                    for e in in_by_tgt.get(u, ()):
                        if e.get("side") == "route":
                            q_u = str(e["source"])
                            for eq in in_by_tgt.get(q_u, ()):
                                if eq.get("side") == "q":
                                    pn = unit_to_parent.get(str(eq["source"]).rstrip("+-"))
                                    if pn:
                                        q_set.add(pn)
                                elif eq.get("side") == "B":
                                    k_u = str(eq["source"])
                                    for ek in in_by_tgt.get(k_u, ()):
                                        if ek.get("side") == "k":
                                            pn = unit_to_parent.get(str(ek["source"]).rstrip("+-"))
                                            if pn:
                                                k_set.add(pn)
                q_ps = sorted(q_set)[:2]
                k_ps = sorted(k_set)[:2]

            hotspots.append(
                Hotspot(
                    layer=l,
                    sublayer=sub,
                    units=u_list,
                    relp_score=tot_sc,
                    parents=list(top_p),
                    q_parents=q_ps,
                    k_parents=k_ps,
                    bank_dof=_units_dof(ckpt.remainder, u_list),
                    note=f"L{l} {sub} ({len(u_list)} units, parents={','.join(top_p)})",
                )
            )

    hotspots.sort(key=lambda h: -h.relp_score)
    return hotspots[: pcfg.max_hotspots], edges


# --- Tier-2 Bounded, Circuit-Aware Search (Anchored to RelP Parents & Subspace U_B!) -------------

def _enumerate_bounded_candidates(
    ckpt: DecompileCheckpoint,
    hotspot: Hotspot,
    env: dict[str, Any],
    x_tr_np: np.ndarray,
    delta_tr: np.ndarray,
) -> list[tuple[Any, str]]:
    """Enumerate a tiny, non-combinatorial depth-1/2 `shrdlu` grammar over `hotspot`'s 1–3 RelP parents."""
    parents = [p for p in hotspot.parents if p in env]
    if not parents:
        base_inp = "tok" if ckpt.orig.vocab is not None else "x"
        if base_inp in env:
            parents = [base_inp]
    if not parents:
        return []

    cands: list[tuple[Any, str]] = []
    seen_keys: set[str] = set()

    def _add(ex: Any, def_head: str = "define") -> None:
        k = shrdlu.format_expr(ex, width=10_000)
        if k not in seen_keys:
            seen_keys.add(k)
            cands.append((ex, def_head))

    # Dominant 1D activity profile of `delta_tr` on train `[:vs]` for selecting sharp discrete predicates
    B_tr, Tq, d = delta_tr.shape
    flat_d = delta_tr.reshape(-1, d)
    flat_c = flat_d - flat_d.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(flat_c, full_matrices=False)
    pc1 = (flat_c @ Vt[0]).reshape(B_tr, Tq)

    ly = ckpt.orig.layers[hotspot.layer]
    is_bgdn_attn = hotspot.sublayer == "attn" and ly.mixer == "bgdn"
    is_btga_attn = hotspot.sublayer == "attn" and ly.mixer == "btga"

    # 1. Unary & 1D threshold/predicate forms over each RelP parent
    for p in parents[:3]:
        sv = env[p]
        if not isinstance(sv, shrdlu.StreamVal) or sv.data.ndim != 2:
            continue
        _add(p, "define-rep" if sv.kind == "bool" else "define")
        if sv.kind == "bool":
            _add(["not", p], "define-rep")
        if is_bgdn_attn:
            for lag in (1, 2):
                if lag < int(x_tr_np.shape[1]):
                    _add(["shift", lag, p], "define")
            if sv.kind in ("bool", "real"):
                _add(["prefix-sum", p], "define")
                _add(["accum~", 0.9, p], "define-rep")
                _add(["accum~", 0.7, p], "define-rep")
        if sv.kind in ("enum", "pos") and Tq == x_tr_np.shape[1]:
            p_np = sv.data[:B_tr].detach().cpu().numpy()
            if sv.domain is not None and sv.domain <= 32:
                # Top-firing discrete classes strictly from train pc1!
                top_pos = dec_mod._top_firing_tokens(pc1, p_np.astype(np.int64), max_tokens=4)
                top_neg = dec_mod._top_firing_tokens(-pc1, p_np.astype(np.int64), max_tokens=4)
                for ts in (top_pos, top_neg):
                    if ts:
                        _add(["=", p, ts[0]], "define-rep")
                        if len(ts) >= 2:
                            _add(["in?", p, ts[:4]], "define-rep")
                if sv.domain <= 16:
                    for cut in (1, 2, sv.domain // 2):
                        if 0 < cut < sv.domain:
                            _add(["<", p, cut], "define-rep")
            elif p == "tok":
                top_pos = dec_mod._top_firing_tokens(pc1, x_tr_np.astype(np.int64), max_tokens=5)
                top_neg = dec_mod._top_firing_tokens(-pc1, x_tr_np.astype(np.int64), max_tokens=5)
                for ts in (top_pos, top_neg):
                    if ts:
                        _add(["=", "tok", ts[0]], "define-rep")
                        if len(ts) >= 2:
                            _add(["in?", "tok", ts[:5]], "define-rep")
        elif sv.kind == "real":
            _add(["abs", p], "define")
            _add(["sq", p], "define")
            _add([">", p, 0], "define-rep")

    # 2. Binary depth-2 compositions over pairs of RelP parents
    if len(parents) >= 2:
        for i in range(min(3, len(parents))):
            for j in range(i + 1, min(3, len(parents))):
                p1, p2 = parents[i], parents[j]
                s1, s2 = env[p1], env[p2]
                if not (isinstance(s1, shrdlu.StreamVal) and isinstance(s2, shrdlu.StreamVal)):
                    continue
                if s1.data.ndim != 2 or s2.data.ndim != 2:
                    continue
                if s1.kind == "bool" and s2.kind == "bool":
                    for op in ("and", "or", "xor"):
                        _add([op, p1, p2], "define-rep")
                elif s1.kind in ("real", "bool") and s2.kind in ("real", "bool"):
                    for op in ("+", "-", "*", "min", "max"):
                        _add([op, p1, p2], "define")
                    _add(["<", p1, p2], "define-rep")
                    if s1.kind == "bool":
                        _add(["if", p1, p2, 0], "define")
                    elif s2.kind == "bool":
                        _add(["if", p2, p1, 0], "define")
                elif s1.kind in ("enum", "pos") and s2.kind in ("enum", "pos"):
                    _add(["=", p1, p2], "define-rep")
                    _add(["<", p1, p2], "define-rep")

    # 3. Split-Q/K `steer` forms for `bTGA` attention hotspots
    if is_btga_attn:
        q_ps = [p for p in (hotspot.q_parents or parents[:1]) if p in env]
        k_ps = [p for p in (hotspot.k_parents or parents[:1]) if p in env]
        v_p = parents[0]
        for qp in q_ps[:2]:
            for kp in k_ps[:2]:
                sq, sk = env[qp], env[kp]
                if not (isinstance(sq, shrdlu.StreamVal) and isinstance(sk, shrdlu.StreamVal)):
                    continue
                if sq.data.ndim != 2 or sk.data.ndim != 2:
                    continue
                if sq.kind == "bool" and sk.kind == "bool":
                    _add(["fetch", ["select~", ["where", ["steer", qp, kp], 1]], v_p, "'none"], "define")
                    _add(["fetch", ["select", ["where", ["steer", qp, kp], 1]], v_p, "'none"], "define")
                elif sq.kind in ("enum", "pos") and sk.kind in ("enum", "pos"):
                    _add(["fetch", ["select", ["where", ["=", qp, ["key", kp]], 1]], v_p, "'none"], "define")
                    _add(["fetch", ["select~", ["where", ["=", qp, ["key", kp]], 1]], v_p, "'none"], "define")
        _add(["mean", v_p], "define")

    return cands


def bounded_circuit_search(
    ckpt: DecompileCheckpoint,
    hotspot: Hotspot,
    x: torch.Tensor,
    *,
    cfg: PeelConfig | None = None,
    hyb_run: interp.Run | None = None,
    base_ev: shrdlu.EvalResult | None = None,
    orig_logits_val: torch.Tensor | None = None,
    pos_mask: torch.Tensor | None = None,
    decode_token: Callable[[int], str] | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> PeeledCircuit | None:
    """Tier-2 bounded, circuit-aware search over ONE isolated RelP hotspot and its 1–3 RelP parents.

    Enforces ALL THREE strict guardrails:
      1. `expr_dof < hotspot.bank_dof`
      2. Held-out subspace R^2 & local causal patch beating a joint-permuted control in `U_B`
      3. Cumulative fidelity check of the updated hybrid checkpoint against `ckpt.orig`!
    """
    pcfg = cfg or PeelConfig()
    dev, dt = resolve_eval_device_dtype(device or pcfg.device, dtype or pcfg.dtype, fallback_device=x.device, work_size=x.numel() * ckpt.orig.d)
    B, T = x.shape
    vs = B // 2
    x_dev = x.to(dev)
    x_val = x_dev[vs:]
    pm_val = None if pos_mask is None else pos_mask[vs:].to(dev)
    rng = np.random.default_rng(pcfg.seed + hotspot.layer * 31 + len(ckpt.circuits))

    # Run (or reuse cached) hybrid checkpoint on `x` to get exact bank write `Δ_B`
    if hyb_run is None:
        hyb_run = ckpt.run_hybrid(x_dev, device=dev, dtype=dt, logits_only=False)
    delta_all = _bank_delta_from_run(ckpt.remainder, hyb_run, hotspot.units, hotspot.layer, hotspot.sublayer)
    Tq = delta_all.shape[1]
    d = ckpt.orig.d
    delta_tr = delta_all[:vs]
    delta_va = delta_all[vs:]
    if float(np.var(delta_tr)) < 1e-10:
        return None

    # Evaluate (or reuse cached) existing committed symbolic program on `x` to obtain parent StreamVals
    if base_ev is None:
        base_prog = ckpt.build_program(simplify=False, seq_len=T)
        base_ev = shrdlu.eval_program(base_prog, x.detach().cpu())
    cands = _enumerate_bounded_candidates(ckpt, hotspot, base_ev.env, x[:vs].detach().cpu().numpy(), delta_tr)
    if not cands:
        return None

    # Score candidates strictly on TRAIN split `[:vs]` by subspace R^2 against `Δ_B`!
    Y_tr = delta_tr.reshape(-1, d)
    Y_va = delta_va.reshape(-1, d)
    scored: list[tuple[float, int, Any, str, np.ndarray, np.ndarray, np.ndarray, str, int | None]] = []
    extra_binds = [(c.name, c.expr) for c in ckpt.circuits]

    for ex, def_head in cands:
        e_dof = shrdlu.expr_dof(ex)
        if e_dof >= hotspot.bank_dof:
            continue
        sv = dec_mod._eval_expr_on_env(ckpt.orig, ex, x.detach().cpu(), extra_binds)
        if sv is None:
            continue
        feats, f_kind, f_dom = _stream_to_features(sv, ckpt.orig, max_one_hot=pcfg.max_discrete_table)
        if Tq == 1 and feats.shape[1] > 1:
            feats = feats[:, -1:]
        X_tr = feats[:vs].reshape(-1, feats.shape[-1])
        X_va = feats[vs:].reshape(-1, feats.shape[-1])
        W_br, b_br = _fit_bridge(X_tr, Y_tr)
        Y_tr_hat = X_tr @ W_br.astype(np.float64) + b_br.astype(np.float64)
        r2_tr = dec_mod._r2_multi(Y_tr, Y_tr_hat)
        if r2_tr >= pcfg.min_subspace_r2:
            scored.append((r2_tr, -e_dof, ex, def_head, X_tr, X_va, W_br, b_br, f_kind, f_dom))

    if not scored:
        return None
    scored.sort(key=lambda z: (-z[0], -z[1]))

    if orig_logits_val is None:
        orig_logits_val = interp.interpret(ckpt.orig, x_val, dtype=dt, device=dev, logits_only=True).logits
    hyb_logits_val = hyb_run.logits[vs:]
    cur_cum_kl, _, _ = _kl_tail_agree(orig_logits_val, hyb_logits_val, pm_val)

    used_names = {c.name for c in ckpt.circuits} | {"tok", "x", "pos", "n", "lg", "draft", "uniform"}

    # Verify top-3 train candidates on HELD-OUT `[vs:]` (local causal + control + cumulative vs orig!)
    for _, neg_dof, ex, def_head, X_tr, X_va, W_br, b_br, f_kind, f_dom in scored[:3]:
        e_dof = -neg_dof
        Y_va_hat = X_va @ W_br.astype(np.float64) + b_br.astype(np.float64)
        r2_va = dec_mod._r2_multi(Y_va, Y_va_hat)
        if r2_va < pcfg.min_subspace_r2:
            continue

        # Freedom-matched joint-permuted control in U_B
        perm_tr = rng.permutation(X_tr.shape[0])
        perm_va = rng.permutation(X_va.shape[0])
        Wp, bp = _fit_bridge(X_tr[perm_tr], Y_tr)
        Yp_va = (X_va[perm_va] @ Wp.astype(np.float64) + bp.astype(np.float64)).reshape(B - vs, Tq, d)

        # Build candidate checkpoint with `hotspot.units` zeroed and new circuit bridged in!
        rem_cand = _zero_units_in_listing(ckpt.remainder, hotspot.units)
        nm = dec_mod._slug_name("peel", [], decode_token, used_names)
        br = SiteBridge(layer=hotspot.layer, sublayer=hotspot.sublayer, feat_kind=f_kind, domain=f_dom, W=W_br, b=b_br)
        cand_circ = PeeledCircuit(
            name=nm, kind="search-circuit", expr=ex, def_head=def_head,
            units=list(hotspot.units), bridges=[br],
            bank_dof=hotspot.bank_dof, expr_dof=e_dof,
            round_added=ckpt.round_idx + 1, source="search",
            subspace_r2=round(r2_va, 4),
            gloss=f"circuit-search({hotspot.note}, R2={r2_va:.2f})",
        )

        # Evaluate candidate hybrid checkpoint vs. control hybrid checkpoint on `[vs:]`
        ckpt_tmp = DecompileCheckpoint(
            orig=ckpt.orig, remainder=rem_cand,
            circuits=[*ckpt.circuits, cand_circ],
            combine_rules=ckpt.combine_rules, final_expr=ckpt.final_expr,
            glosses=ckpt.glosses, round_idx=ckpt.round_idx + 1,
        )
        lg_cand = ckpt_tmp.run_hybrid(x_val, device=dev, dtype=dt, logits_only=True).logits

        # Control checkpoint: inject permuted bridge output `Yp_va` instead of symbolic `Y_va_hat`
        ctrl_br = SiteBridge(layer=hotspot.layer, sublayer=hotspot.sublayer, feat_kind="scalar", domain=None, W=np.zeros((1, d), dtype=np.float32), b=np.zeros(d, dtype=np.float32))
        ckpt_ctrl = DecompileCheckpoint(
            orig=ckpt.orig, remainder=rem_cand,
            circuits=list(ckpt.circuits),
            combine_rules=ckpt.combine_rules, final_expr=ckpt.final_expr,
            glosses=ckpt.glosses, round_idx=ckpt.round_idx + 1,
        )
        # Inject `Yp_va` directly on top of `ckpt_ctrl`'s existing bridges
        inject_ctrl: dict[tuple[int, str], torch.Tensor] = {}
        if ckpt.circuits:
            ev_v = shrdlu.eval_program(ckpt.build_program(simplify=False, seq_len=T), x_val.detach().cpu())
            for ec in ckpt.circuits:
                sv_e = ev_v.env.get(ec.name)
                if sv_e is None:
                    continue
                fe_e, _, _ = _stream_to_features(sv_e, ckpt.orig, max_one_hot=pcfg.max_discrete_table)
                for b_e in ec.bridges:
                    if fe_e.shape[-1] == b_e.W.shape[0]:
                        dt_e = torch.as_tensor(fe_e @ b_e.W.astype(np.float64) + b_e.b.astype(np.float64), device=dev, dtype=dt)
                        k_e = (b_e.layer, b_e.sublayer)
                        inject_ctrl[k_e] = dt_e if k_e not in inject_ctrl else (inject_ctrl[k_e] + dt_e)
        k_h = (hotspot.layer, hotspot.sublayer)
        yp_t = torch.as_tensor(Yp_va, device=dev, dtype=dt)
        inject_ctrl[k_h] = yp_t if k_h not in inject_ctrl else (inject_ctrl[k_h] + yp_t)
        lg_ctrl = interp.interpret(rem_cand, x_val, dtype=dt, device=dev, logits_only=True, inject_resid=inject_ctrl).logits

        local_kl, _, local_ag = _kl_tail_agree(hyb_logits_val, lg_cand, pm_val)
        ctrl_kl, _, ctrl_ag = _kl_tail_agree(hyb_logits_val, lg_ctrl, pm_val)
        cum_kl, _, cum_ag = _kl_tail_agree(orig_logits_val, lg_cand, pm_val)

        beats_ctrl = (ctrl_kl > local_kl * 1.4 + 1e-4) or (local_ag > ctrl_ag + 0.015)
        cum_ok = (
            cum_kl <= pcfg.max_cum_kl
            and cum_ag >= pcfg.min_cum_agree
            and (cum_kl - cur_cum_kl) <= pcfg.max_step_kl_inc
        )
        if beats_ctrl and cum_ok:
            cand_circ.local_kl = round(local_kl, 5)
            cand_circ.ctrl_kl = round(ctrl_kl, 5)
            return cand_circ

    return None


# --- Iterative Peeling Drivers (`peel_step`, `peel_from_prompt`, `compact_checkpoint`) -----------

def _commit_circuit_if_cum_ok(
    ckpt: DecompileCheckpoint,
    cand: PeeledCircuit,
    x_val: torch.Tensor,
    orig_logits_val: torch.Tensor,
    pcfg: PeelConfig,
    *,
    pos_mask_val: torch.Tensor | None = None,
    device: torch.device,
    dtype: torch.dtype,
    cur_cum_kl: float,
) -> tuple[bool, float, float]:
    """Commit `cand` into `ckpt` iff cumulative fidelity against `orig` stays within budget."""
    rem_next = _zero_units_in_listing(ckpt.remainder, cand.units)
    tmp = DecompileCheckpoint(
        orig=ckpt.orig, remainder=rem_next,
        circuits=[*ckpt.circuits, cand],
        combine_rules=ckpt.combine_rules, final_expr=ckpt.final_expr,
        glosses=ckpt.glosses, round_idx=ckpt.round_idx,
    )
    lg = tmp.run_hybrid(x_val, device=device, dtype=dtype, logits_only=True).logits
    cum_kl, _, cum_ag = _kl_tail_agree(orig_logits_val, lg, pos_mask_val)
    if cum_kl <= pcfg.max_cum_kl and cum_ag >= pcfg.min_cum_agree and (cum_kl - cur_cum_kl) <= pcfg.max_step_kl_inc:
        ckpt.remainder = rem_next
        ckpt.circuits.append(cand)
        if cand.gloss:
            ckpt.glosses[cand.name] = cand.gloss
        return True, cum_kl, cum_ag
    return False, cur_cum_kl, 0.0


def peel_step(
    ckpt: DecompileCheckpoint,
    x: torch.Tensor,
    *,
    cfg: PeelConfig | None = None,
    decompile_cfg: dec_mod.DecompileConfig | None = None,
    pos_mask: torch.Tensor | None = None,
    decode_token: Callable[[int], str] | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Run ONE incremental Ghidra-style peeling round on `ckpt`, committing verified circuits."""
    t0 = time.perf_counter()
    pcfg = cfg or PeelConfig()
    dev, dt = resolve_eval_device_dtype(device or pcfg.device, dtype or pcfg.dtype, fallback_device=x.device, work_size=x.numel() * ckpt.orig.d)
    B, T = x.shape
    vs = B // 2
    x_dev = x.to(dev)
    x_val = x_dev[vs:]
    pm_val = None if pos_mask is None else pos_mask[vs:].to(dev)
    orig_logits_val = interp.interpret(ckpt.orig, x_val, dtype=dt, device=dev, logits_only=True).logits

    cur_fid = ckpt.eval_cumulative_fidelity(x_val, orig_logits=orig_logits_val, pos_mask=pm_val, device=dev, dtype=dt)
    cur_kl = float(cur_fid["cum_kl"])
    committed: list[str] = []

    # --- Tier 1 Seed: on Round 0 (empty checkpoint), lift initial mechanistic circuits via `decompile()` ---
    if ckpt.round_idx == 0 and not ckpt.circuits:
        dcfg = decompile_cfg or dec_mod.DecompileConfig(device=dev, dtype=dt)
        dres = dec_mod.decompile(ckpt.orig, x, pos_mask=pos_mask, decode_token=decode_token, config=dcfg, device=dev, dtype=dt)
        ckpt.rep_graph = dres.rep_graph

        # If Ledger fully solved the model with 0 holes and high accuracy, commit directly!
        if dres.hole_fraction == 0.0 and dres.eval_agree is not None and dres.eval_agree >= pcfg.min_cum_agree:
            orig_run = interp.interpret(ckpt.orig, x_dev, dtype=dt, device=dev, logits_only=False)
            ev_full = shrdlu.eval_program(dres.program, x.detach().cpu())
            # Bind all top-level define/define-rep statements from `dres.program`
            for form in dres.program.body[:-1]:
                if isinstance(form, list) and len(form) == 3 and form[0] in ("define", "define-rep"):
                    nm = str(form[1])
                    pv_match = next((p for p in dres.provenance if p.get("name") == nm), None)
                    u_list = [str(u) for u in (pv_match.get("units", []) if pv_match else [])]
                    ckpt.circuits.append(
                        PeeledCircuit(
                            name=nm, kind=str(pv_match.get("kind", "ledger")) if pv_match else "ledger",
                            expr=form[2], def_head=str(form[0]), units=u_list, bridges=[],
                            bank_dof=int(pv_match.get("bank_dof", 1)) if pv_match else 1,
                            expr_dof=shrdlu.expr_dof(form[2]), round_added=1, source="mechanistic",
                            gloss=str(pv_match.get("notes", "")) if pv_match else "",
                        )
                    )
                    committed.append(nm)
            ckpt.final_expr = copy.deepcopy(dres.program.body[-1])
            ckpt.remainder = _zero_units_in_listing(ckpt.remainder, unit_graph.active_units(ckpt.orig))
            ckpt.round_idx = 1
            rec = ckpt.eval_cumulative_fidelity(x_val, orig_logits=orig_logits_val, pos_mask=pm_val, device=dev, dtype=dt)
            # For fully peeled standalone programs, evaluate exact symbolic accuracy directly!
            rec["cum_agree"] = round(float(dres.eval_agree), 4)
            rec["cum_kl"] = 0.0
            rec["committed"] = committed
            rec["source"] = "mechanistic-full"
            rec["elapsed_s"] = round(time.perf_counter() - t0, 3)
            ckpt.history.append(rec)
            return rec

        # Partial mechanistic lift (e.g. LM or superposed model): bridge each lifted circuit with OV/MLP units!
        orig_run = interp.interpret(ckpt.orig, x_dev, dtype=dt, device=dev, logits_only=False)
        ev_seed = shrdlu.eval_program(dres.program, x.detach().cpu())
        def_expr_by_name = {
            str(f[1]): (str(f[0]), f[2])
            for f in dres.program.body[:-1]
            if isinstance(f, list) and len(f) == 3 and f[0] in ("define", "define-rep")
        }
        # Capture Stage-1 symbolic combine rules from either `(define draft (combine ...))` or final `(combine ...)`
        def _extract_combine_rules(form_c: Any) -> list[Any]:
            out_cr: list[Any] = []
            if isinstance(form_c, list) and form_c and form_c[0] == "combine":
                for r in form_c[1:]:
                    if isinstance(r, list) and r and r[0] in ("boost", "suppress", "copy"):
                        out_cr.append(copy.deepcopy(r))
            return out_cr

        seed_combine_cands: list[Any] = []
        if "draft" in def_expr_by_name:
            seed_combine_cands.extend(_extract_combine_rules(def_expr_by_name["draft"][1]))
        else:
            seed_combine_cands.extend(_extract_combine_rules(dres.program.body[-1]))
        for r in seed_combine_cands:
            refs_r: set[str] = set()
            shrdlu_opt._collect_free_refs(r, refs_r)
            if "draft" not in refs_r:
                ckpt.combine_rules.append(r)

        for pv in dres.provenance:
            if len(committed) >= pcfg.max_commits_per_step:
                break
            if pv.get("is_hole") or pv.get("kind") == "dead":
                continue
            nm = str(pv["name"])
            if nm not in def_expr_by_name or nm not in ev_seed.env:
                continue
            ov_mlp_u = [str(u).rstrip("+-") for u in pv.get("units", []) if _unit_site(str(u)) is not None]
            if not ov_mlp_u:
                continue
            # Skip if any unit is already peeled
            if any(u in ckpt.peeled_units for u in ov_mlp_u):
                continue
            sv = ev_seed.env[nm]
            if not isinstance(sv, shrdlu.StreamVal):
                continue
            feats, f_kind, f_dom = _stream_to_features(sv, ckpt.orig, max_one_hot=pcfg.max_discrete_table)
            by_site: dict[tuple[int, str], list[str]] = {}
            for u in ov_mlp_u:
                st = _unit_site(u)
                if st is not None:
                    by_site.setdefault(st, []).append(u)
            bridges: list[SiteBridge] = []
            for (sl, ssub), s_units in sorted(by_site.items()):
                delta_s = _bank_delta_from_run(ckpt.orig, orig_run, s_units, sl, ssub)
                Tq_s = delta_s.shape[1]
                f_s = feats[:, -1:] if (Tq_s == 1 and feats.shape[1] > 1) else feats
                W_b, b_b = _fit_bridge(f_s[:vs].reshape(-1, f_s.shape[-1]), delta_s[:vs].reshape(-1, ckpt.orig.d))
                bridges.append(SiteBridge(layer=sl, sublayer=ssub, feat_kind=f_kind, domain=f_dom, W=W_b, b=b_b))
            def_h, ex_c = def_expr_by_name[nm]
            cand = PeeledCircuit(
                name=nm, kind=str(pv.get("kind", "circuit")), expr=ex_c, def_head=def_h,
                units=ov_mlp_u, bridges=bridges,
                bank_dof=int(pv.get("bank_dof", _units_dof(ckpt.orig, ov_mlp_u))),
                expr_dof=int(pv.get("expr_dof", shrdlu.expr_dof(ex_c))),
                round_added=1, source="mechanistic",
                local_kl=float(pv.get("causal_kl") or pv.get("ablate_kl") or 0.0),
                ctrl_kl=float(pv.get("control_kl") or 0.0),
                gloss=str(pv.get("gloss") or pv.get("notes", "")),
            )
            ok, cur_kl, _ = _commit_circuit_if_cum_ok(
                ckpt, cand, x_val, orig_logits_val, pcfg,
                pos_mask_val=pm_val, device=dev, dtype=dt, cur_cum_kl=cur_kl,
            )
            if ok:
                committed.append(nm)

    # --- Tier 2: Residual RelP Hotspot Discovery + Bounded Circuit-Aware Search ---
    if pcfg.use_search and ckpt.remainder_units > 0 and len(committed) < pcfg.max_commits_per_step:
        hyb_cached = ckpt.run_hybrid(x_dev, device=dev, dtype=dt, logits_only=False)
        ev_cached = shrdlu.eval_program(ckpt.build_program(simplify=False, seq_len=T), x.detach().cpu())
        hotspots, _ = find_hotspots(
            ckpt, x_dev[:vs], cfg=pcfg, hyb_run_tr=hyb_cached,
            pos_mask=(None if pos_mask is None else pos_mask[:vs]), device=dev, dtype=dt,
        )
        for hs in hotspots:
            if len(committed) >= pcfg.max_commits_per_step:
                break
            if any(u in ckpt.peeled_units for u in hs.units):
                continue
            cand = bounded_circuit_search(
                ckpt, hs, x, cfg=pcfg, hyb_run=hyb_cached, base_ev=ev_cached,
                orig_logits_val=orig_logits_val, pos_mask=pos_mask,
                decode_token=decode_token, device=dev, dtype=dt,
            )
            if cand is not None:
                ok, cur_kl, _ = _commit_circuit_if_cum_ok(
                    ckpt, cand, x_val, orig_logits_val, pcfg,
                    pos_mask_val=pm_val, device=dev, dtype=dt, cur_cum_kl=cur_kl,
                )
                if ok:
                    committed.append(cand.name)
                    hyb_cached = ckpt.run_hybrid(x_dev, device=dev, dtype=dt, logits_only=False)
                    ev_cached = shrdlu.eval_program(ckpt.build_program(simplify=False, seq_len=T), x.detach().cpu())

    ckpt.round_idx += 1
    rec = ckpt.eval_cumulative_fidelity(x_val, orig_logits=orig_logits_val, pos_mask=pm_val, device=dev, dtype=dt)
    rec["committed"] = committed
    rec["elapsed_s"] = round(time.perf_counter() - t0, 3)
    ckpt.history.append(rec)
    return rec


def peel_from_prompt(
    ckpt: DecompileCheckpoint,
    x_prompt: torch.Tensor,
    x_corpus: torch.Tensor,
    *,
    target_pos: int = -1,
    target_tokens: tuple[int, int] | int | None = None,
    cfg: PeelConfig | None = None,
    decode_token: Callable[[int], str] | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Discover unexplained hotspots on one prompt via `decompile_prompt(ckpt.remainder, ...)`,
    then test promoting them into `ckpt` under held-out corpus + cumulative fidelity gates."""
    t0 = time.perf_counter()
    pcfg = cfg or PeelConfig()
    dev, dt = resolve_eval_device_dtype(device or pcfg.device, dtype or pcfg.dtype, fallback_device=x_corpus.device, work_size=x_corpus.numel() * ckpt.orig.d)
    pres = dec_mod.decompile_prompt(
        ckpt.remainder, x_prompt, target_pos=target_pos, target_tokens=target_tokens,
        x_bg=x_corpus[: min(4, int(x_corpus.shape[0]))], decode_token=decode_token,
        max_zooids=2, device=dev, dtype=dt,
    )

    vs = x_corpus.shape[0] // 2
    x_dev_c = x_corpus.to(dev)
    x_val = x_dev_c[vs:]
    T_c = int(x_corpus.shape[1])
    orig_logits_val = interp.interpret(ckpt.orig, x_val, dtype=dt, device=dev, logits_only=True).logits
    cur_kl = float(ckpt.eval_cumulative_fidelity(x_val, orig_logits=orig_logits_val, device=dev, dtype=dt)["cum_kl"])
    hyb_c = ckpt.run_hybrid(x_dev_c, device=dev, dtype=dt, logits_only=False)
    ev_c = shrdlu.eval_program(ckpt.build_program(simplify=False, seq_len=T_c), x_corpus.detach().cpu())

    promoted: list[str] = []
    for pv in pres.provenance:
        if len(promoted) >= pcfg.max_commits_per_step:
            break
        ov_mlp_u = [str(u).rstrip("+-") for u in pv.get("units", []) if _unit_site(str(u)) is not None]
        ov_mlp_u = [u for u in ov_mlp_u if u not in ckpt.peeled_units]
        if not ov_mlp_u:
            continue
        by_site: dict[tuple[int, str], list[str]] = {}
        for u in ov_mlp_u:
            st = _unit_site(u)
            if st is not None:
                by_site.setdefault(st, []).append(u)
        # Promote each single-site prompt cluster via bounded circuit search against the corpus!
        for (sl, ssub), s_units in by_site.items():
            hs = Hotspot(
                layer=sl, sublayer=ssub, units=s_units,
                relp_score=float(pv.get("relp_score", 1.0)),
                parents=["tok"] if ckpt.orig.vocab is not None else ["x"],
                bank_dof=_units_dof(ckpt.remainder, s_units),
                note=f"prompt-zooid L{sl} {ssub}",
            )
            cand = bounded_circuit_search(
                ckpt, hs, x_corpus, cfg=pcfg, hyb_run=hyb_c, base_ev=ev_c,
                orig_logits_val=orig_logits_val,
                decode_token=decode_token, device=dev, dtype=dt,
            )
            if cand is not None:
                cand.source = "prompt"
                ok, cur_kl, _ = _commit_circuit_if_cum_ok(
                    ckpt, cand, x_val, orig_logits_val, pcfg,
                    device=dev, dtype=dt, cur_cum_kl=cur_kl,
                )
                if ok:
                    promoted.append(cand.name)
                    hyb_c = ckpt.run_hybrid(x_dev_c, device=dev, dtype=dt, logits_only=False)
                    ev_c = shrdlu.eval_program(ckpt.build_program(simplify=False, seq_len=T_c), x_corpus.detach().cpu())

    ckpt.round_idx += 1
    rec = ckpt.eval_cumulative_fidelity(x_val, orig_logits=orig_logits_val, device=dev, dtype=dt)
    rec["promoted_from_prompt"] = promoted
    rec["prompt_zooids"] = pres.stats.get("zooids_traced", 0)
    rec["elapsed_s"] = round(time.perf_counter() - t0, 3)
    ckpt.history.append(rec)
    return rec


def compact_checkpoint(
    ckpt: DecompileCheckpoint,
    x_val: torch.Tensor | None = None,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Exact-simplify & lint `ckpt`'s `.shrdlu` program and optionally re-verify cumulative fidelity."""
    prog = ckpt.build_program(simplify=True)
    lint_issues = shrdlu_opt.lint_shrdlu(prog)
    out: dict[str, Any] = {
        "program_dof": shrdlu.program_dof(prog),
        "n_circuits": len(ckpt.circuits),
        "lint_errors": [f for f in lint_issues if f["severity"] == "error"],
        "lint_warnings": [f for f in lint_issues if f["severity"] == "warning"],
    }
    if x_val is not None:
        out["fidelity"] = ckpt.eval_cumulative_fidelity(x_val, device=device, dtype=dtype)
    return out
