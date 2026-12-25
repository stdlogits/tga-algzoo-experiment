"""Mechanistic etaoin -> etaoin simplifier for bTGA, Hybrid, and bGDN (docs/shrdlu.md).

Converts a raw etaoin listing into a sparse, legible canonical listing using deterministic weight
and activation passes — no random search or gradient fine-tuning — while reporting the exact
fidelity cost of every pass via `asm.interpret`:

- Stage 0 (`canonicalize`): exact 0-loss gauge normalization (unit-scale balancing, sign alignment,
  bTGA `B_h`/gamma row normalization, bGDN read/conv balancing, dead-by-zero cleanup, and
  classification readout centering).
- Repeat until converged (bounded by `max_rounds`, always checking against the original logits):
  - Stage 1 (`relp`): single forward + RelP backward pass (`relp.py`) scoring every K, Q, B_h
    wire, bGDN alpha/beta control, OV unit, and MLP unit mechanistically.
  - Stage 2a (`coarse_drop`): RelP-ordered removal of unused `pos`, dead sublayers (plus adjacent
    cancelling sublayer pairs), uniform bTGA heads, and dead heads.
  - Stage 2b (`unit_drop`): per-sublayer RelP bisection (MLP, K, Q, individual `B_h` wires, OV).
  - Stage 3a (`snap_units`): snap always-closed OV/MLP/K/Q units to 0, key-constant bTGA K
    channels to 0 (exact softmax invariance), constant-open OV/MLP gates & constant bTGA Q
    queries to 1-term `one_slot`, and constant bGDN `alpha`/`beta` controls & near-lag-0 convs.
  - Stage 3b (`realign_subsets`): kurtosis-guarded SVD realignment of structurally constant-open
    (`one_slot`-snapped) bTGA OV subsets and constant-open MLP subsets.
  - Stage 3c (`merge_heads`): generalized TV-distance twin-head merging on bTGA layers (`A U B`
    with `A U C`: overlap folding, behavioral equivalence `Y_C ~= alpha * Y_B`, constant-open SVD
    merge, and free-slot migration).
  - Stage 3d (`merge_units`): activation-space functional merging of within-head bTGA OV pairs,
    separate K pairs and Q pairs (folding linear combinations into `B_h`), and within-layer MLP
    pairs.
  - Stage 4a (`reframe_slots`): RelP-weighted canonical re-framing and dead-slot elimination.
  - Stage 4b (`sparsify_compact`): relative weight sparsification (including `B_h` and bGDN convs)
    and exact contiguous unit/head compaction (permuting `B_h` rows/columns alongside Q/K).
- Stage 5 (`round`): clean decimal rounding (`sigfigs`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import asm, frame
from .asm import EPS, Layer, Listing, PreparedListing, Run, _causal_depthwise_conv, _is_eye_row, _site_order, interpret, prepare_listing
from .gdn_ops import causal_mask, gdn_decay, gdn_recurrence, gdn_wy_precompute, gdn_wy_query, l2norm
from .inspect import excess_kurtosis, random_orthogonal
from .relp import HALF_RULE_BETA, relp_attribution
from .runtime import resolve_eval_device_dtype


@dataclass
class Simplified:
    """Result of simplifying an etaoin listing, with per-stage fidelity accounting."""

    listing: Listing
    report: dict

    def text(
        self,
        x: torch.Tensor,
        *,
        dtype: torch.dtype | None = torch.float32,
        device: torch.device | str | None = None,
    ) -> str:
        """Commented etaoin source for the simplified listing."""
        return frame.slot_comments(self.listing, x, dtype=dtype, device=device) + asm.format_listing(self.listing)


def _resolve_device_dtype(
    lst: Listing,
    x: torch.Tensor,
    device: torch.device | str | None,
    dtype: torch.dtype | None,
) -> tuple[torch.device, torch.dtype]:
    return resolve_eval_device_dtype(
        device,
        dtype,
        fallback_device=x.device,
        work_size=x.numel() * lst.d,
    )


def _np32(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy()


def _np64(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float64).numpy()


class _FastEval:
    """Device/dtype-aware suffix-caching evaluator for `simplify()`.

    Caches the reference logits/probabilities, the current accepted listing's `PreparedListing`
    (device-resident tensors) and `Run` (prefix residuals), so single-layer edits resume directly
    at `L{l} attn` / `L{l} mlp` and skip unchanged prefix layers and host->device copies.
    """

    def __init__(
        self,
        lst: Listing,
        x: torch.Tensor,
        *,
        keep: float | None,
        max_kl: float | None,
        max_tail_kl: float | None,
        scalar: bool,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.x = x.to(device) if x.device != device else x
        self.keep = keep
        self.max_kl = max_kl
        self.max_tail_kl = max_tail_kl
        self.scalar = scalar
        self.order = _site_order(lst.n_layers, lst.mlp_dim)
        self.sites = list(self.order)

        prep0 = prepare_listing(lst, device=device, dtype=dtype)
        run0 = interpret(lst, self.x, prepared=prep0)
        self._chunked_kl = (not scalar) and (lst.out >= 4096)
        if scalar:
            self.ref_logits = run0.logits.float() if dtype == torch.bfloat16 else run0.logits
            self.ref_sd = float(self.ref_logits[..., 0].std().item())
            self.ref_argmax = None
            self.ref_p = None
            self.ref_ent = None
            self.k_tail = 1
        elif self._chunked_kl:
            # Large-vocab LM path (e.g. V >= 4096): keep ref_logits compact & compute KL in 256-token chunks!
            self.ref_logits = run0.logits.detach()
            self.ref_sd = 0.0
            self.ref_argmax = self.ref_logits.argmax(-1)
            self.ref_p = None
            self.ref_ent = None
            n_pred = self.ref_argmax.numel()
            self.k_tail = max(1, math.ceil(0.01 * n_pred))
        else:
            self.ref_logits = run0.logits.float() if dtype == torch.bfloat16 else run0.logits
            self.ref_sd = 0.0
            self.ref_argmax = self.ref_logits.argmax(-1)
            log_p = F.log_softmax(self.ref_logits, dim=-1)
            self.ref_p = log_p.exp()
            self.ref_ent = (self.ref_p * log_p).sum(dim=-1)
            n_pred = self.ref_ent.numel()
            self.k_tail = max(1, math.ceil(0.01 * n_pred))

        self.cur_lst: Listing = lst
        self.cur_prep: PreparedListing | None = prep0
        self.cur_run: Run | None = run0
        self.cur_resid_valid_upto: int = self.order["output"]
        self.cur_layer_valid_upto: int = self.order["output"]
        self.cur_logits: torch.Tensor | None = run0.logits
        self.cur_metrics: tuple[float, float | None, float | None] = (
            1.0, None if scalar else 0.0, None if scalar else 0.0
        )
        self._last_ok: tuple[
            Listing,
            torch.Tensor,
            tuple[float, float | None, float | None],
            str | None,
            int | None,
            PreparedListing | None,
        ] | None = None

    def _chunked_ag_kl(self, logits: torch.Tensor, chunk: int = 256) -> tuple[float, float, float]:
        rf = self.ref_logits.reshape(-1, self.ref_logits.shape[-1])
        lf = logits.reshape(-1, logits.shape[-1])
        n_tok = rf.shape[0]
        per_pred = torch.empty(n_tok, dtype=torch.float32, device=lf.device)
        ag_hits = 0
        for s in range(0, n_tok, chunk):
            rc = rf[s : s + chunk].float()
            lc = lf[s : s + chunk].float()
            ag_hits += int((lc.argmax(-1) == rc.argmax(-1)).sum().item())
            lp = F.log_softmax(rc, dim=-1)
            lq = F.log_softmax(lc, dim=-1)
            per_pred[s : s + chunk] = (lp.exp() * (lp - lq)).sum(dim=-1).clamp_min(0.0)
        mkl = float(per_pred.mean().item())
        tkl = float(per_pred.topk(self.k_tail, sorted=False).values.mean().item())
        return ag_hits / max(1, n_tok), mkl, tkl

    def metrics(self, logits: torch.Tensor) -> tuple[float, float | None, float | None]:
        if self._chunked_kl:
            return self._chunked_ag_kl(logits)
        lg_f = logits.float() if logits.dtype == torch.bfloat16 else logits
        if self.scalar:
            if self.ref_sd <= 0:
                return 1.0, None, None
            rmse = float((lg_f[..., 0] - self.ref_logits[..., 0]).pow(2).mean().sqrt().item())
            return 1.0 - rmse / self.ref_sd, None, None
        ag_t = (lg_f.argmax(-1) == self.ref_argmax).float().mean()
        per_pred = (self.ref_ent - (self.ref_p * F.log_softmax(lg_f, dim=-1)).sum(dim=-1)).clamp_min(0.0).reshape(-1)
        mkl_t = per_pred.mean()
        tkl_t = per_pred.topk(self.k_tail, sorted=False).values.mean()
        if self.device.type != "cpu":
            ag, mkl, tkl = torch.stack((ag_t, mkl_t, tkl_t)).cpu().tolist()
            return float(ag), float(mkl), float(tkl)
        return float(ag_t.item()), float(mkl_t.item()), float(tkl_t.item())

    def set_current(self, lst: Listing, *, start_site: str | None = None, edit_layer: int | None = None) -> None:
        if lst is self.cur_lst:
            return
        if self._last_ok is not None and self._last_ok[0] is lst:
            _, lg, met, ok_site, ok_layer, ok_prep = self._last_ok
            eff_site = start_site if start_site is not None else ok_site
            self.cur_lst = lst
            self.cur_logits = lg
            self.cur_metrics = met
            self.cur_prep = ok_prep
            if eff_site is not None and self.cur_run is not None:
                si = self.order[eff_site]
                self.cur_resid_valid_upto = min(self.cur_resid_valid_upto, si)
                self.cur_layer_valid_upto = min(self.cur_layer_valid_upto, si - 1)
            else:
                self.cur_run = None
                self.cur_resid_valid_upto = -1
                self.cur_layer_valid_upto = -1
            self._last_ok = None
            return
        # Unchecked update (e.g. exact gauge canonicalization / compaction)
        self.cur_lst = lst
        self.cur_prep = None
        if start_site is not None and self.cur_run is not None:
            si = self.order[start_site]
            self.cur_resid_valid_upto = min(self.cur_resid_valid_upto, si)
            self.cur_layer_valid_upto = min(self.cur_layer_valid_upto, si - 1)
        else:
            self.cur_run = None
            self.cur_resid_valid_upto = -1
            self.cur_layer_valid_upto = -1
        self.cur_logits = None

    def ensure_prep(self, lst: Listing, *, logits_only: bool = True) -> PreparedListing:
        if lst is self.cur_lst:
            need_full = (not logits_only) and (
                self.cur_prep is None or any(pl.B is None for pl in self.cur_prep.layers)
            )
            if self.cur_prep is None or need_full:
                self.cur_prep = prepare_listing(lst, device=self.device, dtype=self.dtype, logits_only=logits_only)
            return self.cur_prep
        return prepare_listing(lst, device=self.device, dtype=self.dtype, logits_only=logits_only)

    def ensure_run(self, lst: Listing, *, resid_site: str | None = None) -> Run:
        """Ensure `cur_run` is valid up to `resid_site` (or full run if `resid_site is None`)."""
        if lst is not self.cur_lst:
            self.set_current(lst)
        if resid_site is not None:
            need = self.order[resid_site]
            if self.cur_run is not None and self.cur_resid_valid_upto >= need:
                return self.cur_run
        elif self.cur_run is not None and self.cur_layer_valid_upto >= self.order["output"]:
            return self.cur_run

        prep = self.ensure_prep(lst, logits_only=False)
        if self.cur_run is not None and self.cur_resid_valid_upto > 0:
            resume_site = self.sites[self.cur_resid_valid_upto]
            run = interpret(lst, self.x, base=self.cur_run, start_site=resume_site, prepared=prep)
        else:
            run = interpret(lst, self.x, prepared=prep)
        self.cur_run = run
        self.cur_resid_valid_upto = self.order["output"]
        self.cur_layer_valid_upto = self.order["output"]
        self.cur_logits = run.logits
        self.cur_metrics = self.metrics(run.logits)
        return run

    def current_metrics(self, lst: Listing) -> tuple[float, float | None, float | None]:
        if lst is not self.cur_lst:
            self.set_current(lst)
        if self.cur_logits is None:
            prep = self.ensure_prep(lst, logits_only=True)
            lg = interpret(lst, self.x, prepared=prep, logits_only=True).logits
            self.cur_logits = lg
            self.cur_metrics = self.metrics(lg)
        return self.cur_metrics

    def _eval_logits(
        self,
        lg: torch.Tensor,
        cand: Listing | None,
        *,
        frac: float,
        start_site: str | None,
        edit_layer: int | None,
        prep_c: PreparedListing | None,
        max_step_kl: float | None = None,
        min_agree: float | None = None,
    ) -> bool:
        cur_kl = self.cur_metrics[1]
        if self._chunked_kl:
            ag, mkl, tkl = self._chunked_ag_kl(lg)
            if self.keep is not None and ag < 1.0 - (1.0 - self.keep) * frac:
                return False
            if min_agree is not None and ag < min_agree:
                return False
            if self.max_kl is not None and mkl > self.max_kl * frac:
                return False
            if max_step_kl is not None and cur_kl is not None and (mkl - cur_kl) > max_step_kl:
                return False
            if self.max_tail_kl is not None and tkl > self.max_tail_kl * frac:
                return False
            if cand is not None:
                self._last_ok = (cand, lg, (ag, mkl, tkl), start_site, edit_layer, prep_c)
            return True

        lg_f = lg.float() if lg.dtype == torch.bfloat16 else lg
        if self.scalar:
            ag = (
                1.0
                if self.ref_sd <= 0
                else 1.0 - float((lg_f[..., 0] - self.ref_logits[..., 0]).pow(2).mean().sqrt().item()) / self.ref_sd
            )
            if self.keep is not None and ag < 1.0 - (1.0 - self.keep) * frac:
                return False
            if cand is not None:
                self._last_ok = (cand, lg, (ag, None, None), start_site, edit_layer, prep_c)
            return True

        if self.device.type != "cpu":
            # Batch all three scalar readouts into a single GPU->CPU synchronization.
            ag_t = (lg_f.argmax(-1) == self.ref_argmax).float().mean()
            per_pred = (self.ref_ent - (self.ref_p * F.log_softmax(lg_f, dim=-1)).sum(dim=-1)).clamp_min(0.0).reshape(-1)
            mkl_t = per_pred.mean()
            tkl_t = per_pred.topk(self.k_tail, sorted=False).values.mean()
            ag, mkl, tkl = (float(v) for v in torch.stack((ag_t, mkl_t, tkl_t)).cpu().tolist())
            if self.keep is not None and ag < 1.0 - (1.0 - self.keep) * frac:
                return False
            if min_agree is not None and ag < min_agree:
                return False
            if self.max_kl is not None and mkl > self.max_kl * frac:
                return False
            if max_step_kl is not None and cur_kl is not None and (mkl - cur_kl) > max_step_kl:
                return False
            if self.max_tail_kl is not None and tkl > self.max_tail_kl * frac:
                return False
            if cand is not None:
                self._last_ok = (cand, lg, (ag, mkl, tkl), start_site, edit_layer, prep_c)
            return True

        ag = float((lg_f.argmax(-1) == self.ref_argmax).float().mean().item())
        if self.keep is not None and ag < 1.0 - (1.0 - self.keep) * frac:
            return False
        if min_agree is not None and ag < min_agree:
            return False

        per_pred = (self.ref_ent - (self.ref_p * F.log_softmax(lg_f, dim=-1)).sum(dim=-1)).clamp_min(0.0).reshape(-1)
        mkl = float(per_pred.mean().item())
        if self.max_kl is not None and mkl > self.max_kl * frac:
            return False
        if max_step_kl is not None and cur_kl is not None and (mkl - cur_kl) > max_step_kl:
            return False
        tkl = float(per_pred.topk(self.k_tail, sorted=False).values.mean().item())
        if self.max_tail_kl is not None and tkl > self.max_tail_kl * frac:
            return False

        if cand is not None:
            self._last_ok = (cand, lg, (ag, mkl, tkl), start_site, edit_layer, prep_c)
        return True

    def check(
        self,
        cand: Listing,
        *,
        frac: float = 1.0,
        start_site: str | None = None,
        edit_layer: int | None = None,
        max_step_kl: float | None = None,
        min_agree: float | None = None,
    ) -> bool:
        prep_c: PreparedListing | None = None
        part = (
            "mlp"
            if (edit_layer is not None and start_site == f"L{edit_layer} mlp")
            else ("attn" if (edit_layer is not None and start_site == f"L{edit_layer} attn") else "both")
        )
        if cand.routing_block_size == 0 and start_site is not None and self.cur_run is not None and self.cur_resid_valid_upto >= self.order[start_site]:
            if edit_layer is not None:
                base_prep = self.ensure_prep(self.cur_lst, logits_only=True)
                prep_c = base_prep.with_layer(edit_layer, cand.layers[edit_layer], cand, part=part, logits_only=True)
            lg = interpret(
                cand,
                self.x,
                base=self.cur_run,
                start_site=start_site,
                logits_only=True,
                prepared=prep_c,
                dtype=self.dtype,
                device=self.device,
            ).logits
        else:
            if edit_layer is not None and self.cur_prep is not None:
                prep_c = self.cur_prep.with_layer(edit_layer, cand.layers[edit_layer], cand, part=part, logits_only=True)
                lg = interpret(cand, self.x, logits_only=True, prepared=prep_c).logits
            else:
                lg = interpret(cand, self.x, dtype=self.dtype, device=self.device, logits_only=True).logits

        return self._eval_logits(
            lg, cand, frac=frac, start_site=start_site, edit_layer=edit_layer, prep_c=prep_c,
            max_step_kl=max_step_kl, min_agree=min_agree,
        )

    def check_from_resid(
        self,
        r_start: torch.Tensor,
        next_site: str,
        *,
        frac: float = 1.0,
    ) -> tuple[bool, torch.Tensor]:
        """Evaluate fidelity from an already-computed post-sublayer residual `r_start` at `next_site`
        with zero weight re-uploads (downstream layers use `cur_prep`). Returns `(passed, logits)`."""
        prep = self.ensure_prep(self.cur_lst, logits_only=True)
        lg = interpret(
            self.cur_lst,
            self.x,
            r_init=r_start,
            start_site=next_site,
            logits_only=True,
            prepared=prep,
        ).logits
        ok = self._eval_logits(
            lg, None, frac=frac, start_site=None, edit_layer=None, prep_c=None
        )
        return ok, lg

    def check_with_slot_mask(
        self,
        cand_base: Listing,
        prep_base: PreparedListing,
        slot_mask: torch.Tensor,
        *,
        frac: float = 1.0,
    ) -> bool:
        """Evaluate dead-slot pruning by masking the residual stream on-device with zero weight copies."""
        lg = interpret(
            cand_base,
            self.x,
            logits_only=True,
            prepared=prep_base,
            slot_mask=slot_mask,
        ).logits
        return self._eval_logits(
            lg, None, frac=frac, start_site=None, edit_layer=None, prep_c=None
        )

    def bind(
        self,
        frac: float,
        *,
        max_step_kl: float | None = None,
        min_agree: float | None = None,
    ) -> _BoundOk:
        return _BoundOk(self, frac, max_step_kl=max_step_kl, min_agree=min_agree)


class _BoundOk:
    """Callable `ok_fn(cand)` bound to a `_FastEval` + budget fraction, also exposing suffix checks."""

    def __init__(
        self,
        ev: _FastEval,
        frac: float,
        *,
        max_step_kl: float | None = None,
        min_agree: float | None = None,
    ) -> None:
        self.ev = ev
        self.frac = frac
        self.max_step_kl = max_step_kl
        self.min_agree = min_agree

    def __call__(self, cand: Listing) -> bool:
        return self.ev.check(cand, frac=self.frac, max_step_kl=self.max_step_kl, min_agree=self.min_agree)

    def at(self, cand: Listing, start_site: str | None = None, edit_layer: int | None = None) -> bool:
        return self.ev.check(
            cand, frac=self.frac, start_site=start_site, edit_layer=edit_layer,
            max_step_kl=self.max_step_kl, min_agree=self.min_agree,
        )

    def accept(self, lst: Listing, *, start_site: str | None = None, edit_layer: int | None = None) -> None:
        self.ev.set_current(lst, start_site=start_site, edit_layer=edit_layer)


def _ok(ok_fn, cand: Listing, *, start_site: str | None = None, edit_layer: int | None = None) -> bool:
    if isinstance(ok_fn, _BoundOk):
        return ok_fn.at(cand, start_site=start_site, edit_layer=edit_layer)
    return bool(ok_fn(cand))


def _accept(ok_fn, lst: Listing, *, start_site: str | None = None, edit_layer: int | None = None) -> None:
    if isinstance(ok_fn, _BoundOk):
        ok_fn.accept(lst, start_site=start_site, edit_layer=edit_layer)


def _get_run(ok_fn, lst: Listing, x: torch.Tensor, *, resid_site: str | None = None) -> Run:
    if isinstance(ok_fn, _BoundOk):
        return ok_fn.ev.ensure_run(lst, resid_site=resid_site)
    return interpret(lst, x)


def _to_like(arr: np.ndarray, ref: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(arr), dtype=ref.dtype, device=ref.device)


# --- Low-level unit / layer helpers --------------------------------------------------------------

def _eye_row(D: int, c: int) -> np.ndarray:
    e = np.zeros(D, dtype=np.float32)
    e[c] = 1.0
    return e


def _zero_q_unit(ly: Layer, h: int, c: int) -> None:
    D = ly.q.shape[1]
    ly.q[h, c] = 0.0
    ly.B[h, c] = _eye_row(D, c)
    if ly.mixer == "btga":
        ly.gamma[h, c] = 1.0
    else:
        ly.q_conv[h, c] = 0.0


def _zero_k_unit(ly: Layer, h: int, c: int) -> None:
    D = ly.k.shape[1]
    ly.k[h, c] = 0.0
    if ly.mixer == "bgdn":
        ly.k_conv[h, c] = 0.0
    for i in range(D):
        if ly.q[h, i].any():
            ly.B[h, i, c] = 0.0


def _zero_ov_unit(ly: Layer, h: int, c: int) -> None:
    ly.ov[h, c] = 0.0
    if ly.mixer == "bgdn":
        ly.v_conv[h, c] = 0.0


def _zero_head(ly: Layer, h: int) -> None:
    D = ly.q.shape[1]
    ly.q[h] = 0.0
    ly.k[h] = 0.0
    ly.B[h] = np.eye(D, dtype=np.float32)
    ly.ov[h] = 0.0
    if ly.mixer == "btga":
        ly.gamma[h] = 1.0
    else:
        ly.q_conv[h] = 0.0
        ly.k_conv[h] = 0.0
        ly.v_conv[h] = 0.0
        ly.a_read[h] = 0.0
        ly.b_read[h] = 0.0
        ly.A_log[h] = 0.0
        ly.dt_bias[h] = 0.0


def _zero_mixer(ly: Layer) -> None:
    for h in range(ly.q.shape[0]):
        _zero_head(ly, h)


def _zero_btga_qk(ly: Layer, h: int) -> None:
    D = ly.q.shape[1]
    ly.q[h] = 0.0
    ly.k[h] = 0.0
    ly.gamma[h] = 1.0
    ly.B[h] = np.eye(D, dtype=np.float32)


def _head_alive(ly: Layer, h: int) -> bool:
    return bool(ly.ov[h, :, 2].any())


def _mixer_alive(ly: Layer) -> bool:
    return bool(ly.ov[:, :, 2].any())


def _cleanup_dead_kq(ly: Layer, h: int) -> None:
    """Clean up dead Q/K units and dead B_h wires inside head `h` (0-loss)."""
    D = ly.q.shape[1]
    eye = np.eye(D, dtype=np.float32)

    q_any = ly.q[h].any(axis=-1)
    b_row_any = ly.B[h].any(axis=-1)
    if ly.mixer == "btga":
        dead_q = (~q_any) | (~b_row_any) | (ly.gamma[h] == 0.0)
    else:
        dead_q = (~q_any) | (~b_row_any) | (~ly.q_conv[h].any(axis=-1))
    if dead_q.any():
        ly.q[h, dead_q] = 0.0
        ly.B[h, dead_q] = eye[dead_q]
        if ly.mixer == "btga":
            ly.gamma[h, dead_q] = 1.0
        else:
            ly.q_conv[h, dead_q] = 0.0
        q_any = q_any & (~dead_q)

    k_any = ly.k[h].any(axis=-1)
    if ly.mixer == "btga":
        dead_k = ~k_any
    else:
        dead_k = (~k_any) | (~ly.k_conv[h].any(axis=-1))
    if dead_k.any():
        ly.k[h, dead_k] = 0.0
        if ly.mixer == "bgdn":
            ly.k_conv[h, dead_k] = 0.0
        if q_any.any():
            ly.B[h][np.ix_(q_any, dead_k)] = 0.0
        k_any = k_any & (~dead_k)

    # Second pass: Q rows that lost all live K targets become dead
    dead_q2 = q_any & (~ly.B[h].any(axis=-1))
    if dead_q2.any():
        ly.q[h, dead_q2] = 0.0
        ly.B[h, dead_q2] = eye[dead_q2]
        if ly.mixer == "btga":
            ly.gamma[h, dead_q2] = 1.0
        else:
            ly.q_conv[h, dead_q2] = 0.0
        q_any = q_any & (~dead_q2)

    # On bTGA, K channels with zero column across all live Q rows never enter scores
    if ly.mixer == "btga" and k_any.any():
        if not q_any.any():
            ly.k[h, k_any] = 0.0
        else:
            dead_k2 = k_any & (~ly.B[h, q_any].any(axis=0))
            if dead_k2.any():
                ly.k[h, dead_k2] = 0.0


def listing_stats(lst: Listing) -> dict[str, int]:
    """Structural size of a listing: active K/Q/OV/MLP units, active B_h wires, heads, layers,
    residual slots, and nonzero parameters."""
    M = lst.mlp_dim
    n_k = n_q = n_ov = n_mlp = n_b = n_heads = n_layers = nnz = 0
    used = np.zeros(lst.d, dtype=bool)

    def _track(arr: np.ndarray | None) -> None:
        nonlocal nnz
        if arr is None:
            return
        nnz += int(np.count_nonzero(arr))
        used[:] |= (arr != 0).any(axis=tuple(range(arr.ndim - 1)))

    _track(lst.embed)
    if lst.pos_embed:
        _track(lst.pos)
    if lst.val_bias is not None:
        _track(lst.val_bias)
    _track(lst.reads)
    if lst.readout_router is not None:
        _track(lst.readout_router[0])
        nnz += int(np.count_nonzero(lst.readout_router[1]))

    for ly in lst.layers:
        lD = ly.head_dim
        eye_D = np.eye(lD, dtype=np.float32)
        if ly.attn_router is not None:
            _track(ly.attn_router[0])
            nnz += int(np.count_nonzero(ly.attn_router[1]))
        if ly.mlp_router is not None:
            _track(ly.mlp_router[0])
            nnz += int(np.count_nonzero(ly.mlp_router[1]))
        _track(ly.q)
        _track(ly.k)
        _track(ly.ov)
        if M > 0:
            _track(ly.mlp)
        if ly.mixer == "bgdn":
            _track(ly.a_read)
            _track(ly.b_read)
            nnz += int(np.count_nonzero(ly.q_conv))
            nnz += int(np.count_nonzero(ly.k_conv))
            nnz += int(np.count_nonzero(ly.v_conv))

        q_any = ly.q.any(axis=-1)           # [H, D]
        k_any = ly.k.any(axis=-1)           # [H, D]
        ov_any = ly.ov.any(axis=(-2, -1))   # [H, D]
        row_eye = (ly.B == eye_D[None, :, :]).all(axis=-1)  # [H, D]
        if (~row_eye).any():
            nnz += int(np.count_nonzero(ly.B[~row_eye]))

        if ly.mixer == "btga":
            head_live = ov_any.any(axis=-1)
            k_live = k_any
            q_live = q_any | (~row_eye) | (ly.gamma != 1.0)
            ov_live = ov_any
        else:
            vc_any = ly.v_conv.any(axis=-1)
            kc_any = ly.k_conv.any(axis=-1)
            qc_any = ly.q_conv.any(axis=-1)
            ov_live = ov_any | vc_any
            head_live = ov_live.any(axis=-1)
            k_live = k_any | kc_any
            q_live = q_any | (~row_eye) | qc_any

        n_heads += int(head_live.sum())
        n_k += int(k_live.sum())
        n_q += int(q_live.sum())
        n_ov += int(ov_live.sum())
        n_b += int(np.count_nonzero(ly.B & (q_any[:, :, None] & k_any[:, None, :]) if ly.B.dtype == bool else (ly.B != 0.0) & q_any[:, :, None] & k_any[:, None, :]))

        mlp_live = ly.mlp.any(axis=(-2, -1)) if M > 0 else np.zeros(0, dtype=bool)
        n_mlp_l = int(mlp_live.sum())
        n_mlp += n_mlp_l
        if bool(head_live.any()) or n_mlp_l > 0:
            n_layers += 1

    return {
        "units": n_k + n_q + n_ov + n_mlp,
        "k": n_k,
        "q": n_q,
        "ov": n_ov,
        "mlp": n_mlp,
        "b_nnz": n_b,
        "heads": n_heads,
        "layers": n_layers,
        "slots": int(used.sum()),
        "nnz": nnz,
    }


def agreement(ref_logits: torch.Tensor, new_logits: torch.Tensor, *, scalar: bool = False) -> float:
    """Fidelity against reference logits: argmax agreement, or `1 - RMSE/sd` for scalar tasks."""
    if scalar:
        sd = float(ref_logits[..., 0].std().item())
        if sd <= 0:
            return 1.0
        rmse = float((new_logits[..., 0] - ref_logits[..., 0]).pow(2).mean().sqrt().item())
        return 1.0 - rmse / sd
    return float((new_logits.argmax(-1) == ref_logits.argmax(-1)).float().mean().item())


def kl_divergence(ref_logits: torch.Tensor, new_logits: torch.Tensor) -> tuple[float, float]:
    """Mean and worst-1% mean (`CVaR_99`) per-prediction `KL(p_ref || p_new)` in nats."""
    log_p = F.log_softmax(ref_logits, dim=-1)
    log_q = F.log_softmax(new_logits, dim=-1)
    p = log_p.exp()
    per_pred = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0).reshape(-1)
    mean_kl = float(per_pred.mean().item())
    k = max(1, math.ceil(0.01 * len(per_pred)))
    tail_kl = float(per_pred.topk(k, sorted=False).values.mean().item())
    return mean_kl, tail_kl


def canonicalize_gauge(lst: Listing, *, center_reads: bool = True) -> Listing:
    """Exact 0-loss gauge normalization:
    - bTGA: `||v||=1` (OV), positive dominant write sign, unit-norm active `B_h` rows absorbed
      into `gamma` (with positive dominant `B` entry), dead-by-zero cleanup.
    - bGDN: positive-scale balancing `||q_read||=1`, `||k_read||=1`, `||v_read||=1` folded into
      `q_conv`/`k_conv`/`v_conv` (never flipping signs across SiLU), dead-by-zero cleanup without
      disturbing `RMSNorm_D(out_raw)` on live heads.
    - MLP: `||up||=1`, positive dominant write sign.
    - Readout: mean-centered rows for classification (`out > 1`).
    """
    out = lst.copy()
    M = out.mlp_dim

    for ly in out.layers:
        H, D = ly.heads, ly.head_dim
        eye_D = np.eye(D, dtype=np.float32)
        for h in range(H):
            if not _head_alive(ly, h):
                _zero_head(ly, h)
                continue

            _cleanup_dead_kq(ly, h)

            if ly.mixer == "btga":
                q_live = ly.q[h].any(axis=-1)
                if q_live.any():
                    B64 = ly.B[h, q_live].astype(np.float64)
                    nb = np.linalg.norm(B64, axis=-1)
                    nz = nb > 0.0
                    if nz.any():
                        q_idx = np.flatnonzero(q_live)[nz]
                        rows = B64[nz]
                        nb_nz = nb[nz]
                        dom = np.argmax(np.abs(rows), axis=-1)
                        sgn = np.where(rows[np.arange(len(q_idx)), dom] >= 0.0, 1.0, -1.0)
                        b_new = ((rows / nb_nz[:, None]) * sgn[:, None]).astype(np.float32)
                        e_rows = eye_D[q_idx]
                        is_one_e = (np.count_nonzero(b_new, axis=-1) == 1) & np.all(
                            np.isclose(b_new, e_rows, atol=1e-6), axis=-1
                        )
                        if is_one_e.any():
                            b_new[is_one_e] = e_rows[is_one_e]
                        ly.B[h, q_idx] = b_new
                        ly.gamma[h, q_idx] = (ly.gamma[h, q_idx].astype(np.float64) * nb_nz * sgn).astype(np.float32)

                v_h = ly.ov[h, :, 1]
                w_h = ly.ov[h, :, 2]
                nv = np.linalg.norm(v_h.astype(np.float64), axis=-1)
                nw = np.linalg.norm(w_h.astype(np.float64), axis=-1)
                dead_ov = (nv == 0.0) | (nw == 0.0)
                if dead_ov.any():
                    ly.ov[h, dead_ov] = 0.0
                live_ov = ~dead_ov
                if live_ov.any():
                    wl = w_h[live_ov]
                    dom = np.argmax(np.abs(wl), axis=-1)
                    sgn = np.where(wl[np.arange(len(wl)), dom] >= 0.0, 1.0, -1.0)
                    nvl = nv[live_ov]
                    ly.ov[h, live_ov, 1] = ((v_h[live_ov].astype(np.float64) / nvl[:, None]) * sgn[:, None]).astype(np.float32)
                    ly.ov[h, live_ov, 2] = ((wl.astype(np.float64) * nvl[:, None]) * sgn[:, None]).astype(np.float32)
                if not _head_alive(ly, h):
                    _zero_head(ly, h)
            else:  # bgdn
                nq = np.linalg.norm(ly.q[h].astype(np.float64), axis=-1)
                ql = nq > 0.0
                if ql.any():
                    ly.q[h, ql] = (ly.q[h, ql].astype(np.float64) / nq[ql, None]).astype(np.float32)
                    ly.q_conv[h, ql] = (ly.q_conv[h, ql].astype(np.float64) * nq[ql, None]).astype(np.float32)
                nk = np.linalg.norm(ly.k[h].astype(np.float64), axis=-1)
                kl = nk > 0.0
                if kl.any():
                    ly.k[h, kl] = (ly.k[h, kl].astype(np.float64) / nk[kl, None]).astype(np.float32)
                    ly.k_conv[h, kl] = (ly.k_conv[h, kl].astype(np.float64) * nk[kl, None]).astype(np.float32)
                nv = np.linalg.norm(ly.ov[h, :, 1].astype(np.float64), axis=-1)
                dead_v = (nv == 0.0) | (~ly.v_conv[h].any(axis=-1))
                if dead_v.any():
                    ly.ov[h, dead_v] = 0.0
                    ly.v_conv[h, dead_v] = 0.0
                live_v = ~dead_v
                if live_v.any():
                    ly.ov[h, live_v, 1] = (ly.ov[h, live_v, 1].astype(np.float64) / nv[live_v, None]).astype(np.float32)
                    ly.v_conv[h, live_v] = (ly.v_conv[h, live_v].astype(np.float64) * nv[live_v, None]).astype(np.float32)
                    zero_w = live_v & (~ly.ov[h, :, 2].any(axis=-1))
                    if zero_w.any():
                        ly.ov[h, zero_w, 0] = 0.0

        if M > 0:
            ng = np.linalg.norm(ly.mlp[:, 0].astype(np.float64), axis=-1)
            nu = np.linalg.norm(ly.mlp[:, 1].astype(np.float64), axis=-1)
            nw = np.linalg.norm(ly.mlp[:, 2].astype(np.float64), axis=-1)
            dead_m = (ng == 0.0) | (nu == 0.0) | (nw == 0.0)
            if dead_m.any():
                ly.mlp[dead_m] = 0.0
            live_m = ~dead_m
            if live_m.any():
                wm = ly.mlp[live_m, 2]
                dom = np.argmax(np.abs(wm), axis=-1)
                sgn = np.where(wm[np.arange(len(wm)), dom] >= 0.0, 1.0, -1.0)
                nul = nu[live_m]
                ly.mlp[live_m, 1] = ((ly.mlp[live_m, 1].astype(np.float64) / nul[:, None]) * sgn[:, None]).astype(np.float32)
                ly.mlp[live_m, 2] = ((wm.astype(np.float64) * nul[:, None]) * sgn[:, None]).astype(np.float32)

    if center_reads and out.out > 1:
        r64 = out.reads.astype(np.float64)
        out.reads = (r64 - r64.mean(axis=0, keepdims=True)).astype(np.float32)
    return out


# --- Helpers: anchor slot, K/Q pruning, kurtosis privilege check, rank-1 merging -----------------

def _constant_anchor_slot(run: Run, d: int) -> int | None:
    """Slot with the largest mean embedding magnitude (`one_slot`), if nonzero."""
    emb = sum(run.writes[s] for s in ("token", "x", "bias", "pos") if s in run.writes).reshape(-1, d)
    one_dir = _np32(emb.mean(0))
    if float(np.linalg.norm(one_dir)) <= 1e-6:
        return None
    return int(np.argmax(np.abs(one_dir)))


def _norm_resid(run: Run, site: str) -> torch.Tensor:
    r = run.resid[site]
    return F.rms_norm(r, (r.shape[-1],), None, EPS)


def _is_snapped_open_gate(gate_vec: np.ndarray, one_slot: int | None, nr_one: float) -> bool:
    """Purely structural check (no extra threshold): True iff `snap_units` snapped this unit's
    gate vector to a single positive-pre-activation entry along `one_slot`."""
    if one_slot is None or abs(nr_one) < 0.05:
        return False
    return int(np.count_nonzero(gate_vec)) == 1 and float(gate_vec[one_slot]) * nr_one > 1.5


def default_cal_samples(cfg) -> int:
    """Default calibration batch size for `simplify`: 4096 for `readout="last"` (so CVaR_99
    averages >= 41 predictions) and 2048 for `readout="all"` (which already has 2048 * T)."""
    return 4096 if getattr(cfg, "readout", "all") == "last" else 2048


def _prune_bgdn_ov_layer(
    lst: Listing,
    run: Run,
    l: int,
    keep_ov: set[tuple[int, int]],
    *,
    compensate: bool = True,
) -> Listing:
    """Keep only `(h, u) in keep_ov` OV units in layer `l`. For bGDN heads where at least one OV
    unit was dropped, optionally compensate surviving `ov_write` vectors for the `RMSNorm_D(out_raw)`
    denominator shift `sqrt(mean(o_kept^2) / mean(o_all^2))`."""
    out = lst.copy(layers={l}, copy_io=False)
    ly = out.layers[l]
    H, D = ly.heads, ly.head_dim
    o_l = run.layers[l]["o"] if (compensate and ly.mixer == "bgdn" and l < len(run.layers)) else None

    was_live_m = ly.ov.any(axis=(-2, -1))
    if ly.mixer == "bgdn":
        was_live_m = was_live_m | ly.v_conv.any(axis=-1)
    keep_m = np.zeros((H, D), dtype=bool)
    for h, u in keep_ov:
        keep_m[h, u] = True
    drop_m = was_live_m & (~keep_m)
    if drop_m.any():
        ly.ov[drop_m] = 0.0
        if ly.mixer == "bgdn":
            ly.v_conv[drop_m] = 0.0

    ov_w_any = ly.ov[:, :, 2].any(axis=-1)
    for h in range(H):
        if not ov_w_any[h].any():
            _zero_head(ly, h)
        elif compensate and ly.mixer == "bgdn" and drop_m[h].any() and o_l is not None:
            kept_h = np.flatnonzero(was_live_m[h] & keep_m[h]).tolist()
            if kept_h:
                was_live_h = np.flatnonzero(was_live_m[h]).tolist()
                o_h = o_l[:, :, h]
                tot = o_h[..., was_live_h].pow(2).sum(dim=-1).mean() * (1.0 / D)
                kept_e = o_h[..., kept_h].pow(2).sum(dim=-1).mean() * (1.0 / D)
                ratio = float(torch.sqrt((kept_e + EPS) / (tot + EPS)).item())
                if ratio != 1.0:
                    w_live = kept_h
                    ly.ov[h, w_live, 2] = (ly.ov[h, w_live, 2].astype(np.float64) * ratio).astype(np.float32)
    return out


def _prune_k_head(
    lst: Listing,
    run: Run,
    l: int,
    h: int,
    keep_idx: list[int],
    *,
    compensate: bool = True,
    nr_a: torch.Tensor | None = None,
) -> Listing:
    """Keep only `keep_idx` K channels in head `(l, h)`, optionally compensating bTGA `gamma` via
    the RMS energy ratio of kept vs. all K channels."""
    out = lst.copy(layers={l}, copy_io=False)
    ly = out.layers[l]
    D = ly.head_dim
    if not keep_idx:
        if ly.mixer == "btga":
            _zero_btga_qk(ly, h)
        else:
            for j in range(D):
                _zero_k_unit(ly, h, j)
            _cleanup_dead_kq(ly, h)
        return out
    if len(keep_idx) == D:
        return out

    comp = 1.0
    if compensate and ly.mixer == "btga":
        nr = _norm_resid(run, f"L{l} attn") if nr_a is None else nr_a
        Wk = _to_like(ly.k[h], nr)
        ks = F.silu(nr @ Wk.T)
        ks_sq = ks.pow(2)
        tot = ks_sq.mean()
        kept_sum = ks_sq[..., keep_idx].sum(dim=-1).mean() * (1.0 / D)
        comp = float(torch.sqrt((kept_sum + EPS) / (tot + EPS)).item())

    keep_set = set(keep_idx)
    for j in range(D):
        if j not in keep_set:
            _zero_k_unit(ly, h, j)
    _cleanup_dead_kq(ly, h)
    if ly.mixer == "btga" and comp != 1.0:
        for i in range(D):
            if ly.q[h, i].any():
                ly.gamma[h, i] = np.float32(float(ly.gamma[h, i]) * comp)
    return out


def _prune_q_head(
    lst: Listing,
    run: Run,
    l: int,
    h: int,
    keep_idx: list[int],
    *,
    compensate: bool = True,
    nr_a: torch.Tensor | None = None,
) -> Listing:
    """Keep only `keep_idx` Q channels in head `(l, h)`, optionally compensating bTGA `gamma` via
    the RMS energy ratio of kept vs. all Q channels."""
    out = lst.copy(layers={l}, copy_io=False)
    ly = out.layers[l]
    D = ly.head_dim
    if not keep_idx:
        if ly.mixer == "btga":
            _zero_btga_qk(ly, h)
        else:
            for i in range(D):
                _zero_q_unit(ly, h, i)
            _cleanup_dead_kq(ly, h)
        return out
    if len(keep_idx) == D:
        return out

    comp = 1.0
    if compensate and ly.mixer == "btga":
        nr = _norm_resid(run, f"L{l} attn") if nr_a is None else nr_a
        at = slice(-1, None) if (out.readout == "last" and l == out.n_layers - 1) else slice(None)
        Wq = _to_like(ly.q[h], nr)
        qs = F.silu(nr[:, at] @ Wq.T)
        qs_sq = qs.pow(2)
        tot = qs_sq.mean()
        kept_sum = qs_sq[..., keep_idx].sum(dim=-1).mean() * (1.0 / D)
        comp = float(torch.sqrt((kept_sum + EPS) / (tot + EPS)).item())

    keep_set = set(keep_idx)
    for i in range(D):
        if i not in keep_set:
            _zero_q_unit(ly, h, i)
    _cleanup_dead_kq(ly, h)
    if ly.mixer == "btga" and comp != 1.0:
        for i in keep_idx:
            if ly.q[h, i].any():
                ly.gamma[h, i] = np.float32(float(ly.gamma[h, i]) * comp)
    return out


def _basis_is_unprivileged(acts: torch.Tensor, *, n_rot: int = 4) -> bool:
    """Return True iff activations `[N, k]` show no excess-kurtosis basis privilege over
    deterministic Haar orthogonal rotations (same metric as `inspect.py`)."""
    k = acts.shape[-1]
    if k <= 1:
        return True
    acts_cpu = acts.detach().cpu().double()
    raw_k = excess_kurtosis(acts_cpu)
    raw_v = raw_k[~torch.isnan(raw_k)]
    if raw_v.numel() == 0:
        return True
    raw_med = float(torch.quantile(raw_v, 0.5).item())
    raw_p90 = float(torch.quantile(raw_v, 0.9).item())
    raw_max = float(raw_v.max().item())

    gen = torch.Generator().manual_seed(0)
    rots = [random_orthogonal(k, gen) for _ in range(n_rot)]
    R_all = torch.cat(rots, dim=1)
    all_rk = excess_kurtosis(acts_cpu @ R_all).reshape(n_rot, k)
    rot_meds, rot_p90s, rot_maxs = [], [], []
    for ri in range(n_rot):
        rv = all_rk[ri][~torch.isnan(all_rk[ri])]
        if rv.numel() == 0:
            continue
        rot_meds.append(float(torch.quantile(rv, 0.5).item()))
        rot_p90s.append(float(torch.quantile(rv, 0.9).item()))
        rot_maxs.append(float(rv.max().item()))
    if not rot_meds:
        return True
    r_med = float(np.mean(rot_meds))
    r_p90 = float(np.mean(rot_p90s))
    r_max = float(np.mean(rot_maxs))
    return (raw_med <= r_med + 0.25) and (raw_p90 <= r_p90 + 0.50) and (raw_max <= max(3.0, r_max + 1.5))


_ov_basis_is_unprivileged = _basis_is_unprivileged  # backwards-compatible alias


def _rank1_merge_err(
    a_new: np.ndarray, w_new: np.ndarray,
    a1: np.ndarray, w1: np.ndarray,
    a2: np.ndarray, w2: np.ndarray,
) -> float:
    """Exact Frobenius relative error `||a_new w_new^T - (a1 w1^T + a2 w2^T)||_F / ||a1 w1^T + a2 w2^T||_F`
    in `O(N + d)` without materializing `[N, d]` matrices."""
    s11, s22, s12 = float(np.dot(a1, a1)), float(np.dot(a2, a2)), float(np.dot(a1, a2))
    t11, t22, t12 = float(np.dot(w1, w1)), float(np.dot(w2, w2)), float(np.dot(w1, w2))
    snn, tnn = float(np.dot(a_new, a_new)), float(np.dot(w_new, w_new))
    sn1, sn2 = float(np.dot(a_new, a1)), float(np.dot(a_new, a2))
    tn1, tn2 = float(np.dot(w_new, w1)), float(np.dot(w_new, w2))
    target_sq = max(0.0, s11 * t11 + s22 * t22 + 2.0 * s12 * t12)
    if target_sq <= 1e-24:
        return 0.0
    diff_sq = max(0.0, snn * tnn + target_sq - 2.0 * (sn1 * tn1 + sn2 * tn2))
    return math.sqrt(diff_sq / target_sq)


def _best_bilinear_merge_vectors(
    g1: np.ndarray, o1: np.ndarray, v1: np.ndarray, w1: np.ndarray,
    g2: np.ndarray, o2: np.ndarray, v2: np.ndarray, w2: np.ndarray,
) -> tuple[float, str, np.ndarray, np.ndarray] | None:
    """Evaluate both exact rank-1 factorizations (shared read vs. shared write) for two bilinear
    units in activation space; return `(rel_err, mode, new_v, new_w)` for the tighter fit."""
    gg = float(np.dot(g1, g1))
    g2_sq = float(np.dot(g2, g2))
    if gg <= 1e-20 or g2_sq <= 1e-20:
        return None
    alpha = float(np.dot(g2, g1) / gg)
    if alpha <= 0.0:
        return None
    g_res = math.sqrt(max(0.0, g2_sq - alpha * alpha * gg) / g2_sq)
    if g_res > 0.30:
        return None

    a1, a2 = g1 * o1, g2 * o2
    best: tuple[float, str, np.ndarray, np.ndarray] | None = None

    o1_sq = float(np.dot(o1, o1))
    if o1_sq > 1e-20:
        beta_v = float(np.dot(o2, o1) / o1_sq)
        w_new = w1 + (alpha * beta_v) * w2
        err_a = _rank1_merge_err(g1 * o1, w_new, a1, w1, a2, w2)
        best = (err_a, "w", v1, w_new)

    w1_sq = float(np.dot(w1, w1))
    if w1_sq > 1e-20:
        beta_w = float(np.dot(w2, w1) / w1_sq)
        v_new = v1 + (alpha * beta_w) * v2
        o_new = o1 + (alpha * beta_w) * o2
        err_b = _rank1_merge_err(g1 * o_new, w1, a1, w1, a2, w2)
        if best is None or err_b < best[0]:
            best = (err_b, "v", v_new, w1)

    return best


def _best_bilinear_pair_merge(
    g_acts: np.ndarray, v_acts: np.ndarray, vs: np.ndarray, ws: np.ndarray, i: int, j: int,
) -> tuple[float, str, np.ndarray, np.ndarray] | None:
    return _best_bilinear_merge_vectors(
        g_acts[:, i], v_acts[:, i], vs[i], ws[i],
        g_acts[:, j], v_acts[:, j], vs[j], ws[j],
    )


def _gram_prefilter_gate(
    g_acts: torch.Tensor | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(iu_pass, ju_pass, alpha_pass)` for pairs with `alpha > 0` and `g_res <= 0.30`.
    Runs `G.T @ G` on-device when `g_acts` is a GPU tensor to avoid copying large `[N, M]` matrices."""
    if isinstance(g_acts, torch.Tensor) and g_acts.device.type != "cpu":
        dev = g_acts.device
        dt = torch.float64 if dev.type == "cuda" else torch.float32
        G_t = g_acts.detach().to(dt)
        GG = G_t.T @ G_t
        k = GG.shape[0]
        g_sq = GG.diagonal()
        tri = torch.triu_indices(k, k, offset=1, device=dev)
        iu, ju = tri[0], tri[1]
        g1_sq, g2_sq, g12 = g_sq[iu], g_sq[ju], GG[iu, ju]
        keep = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (g12 > 0.0)
        if not bool(keep.any().item()):
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, np.empty(0, dtype=np.float64)
        iu_k, ju_k = iu[keep], ju[keep]
        alpha_k = g12[keep] / g1_sq[keep]
        res_sq = (g2_sq[keep] - alpha_k * alpha_k * g1_sq[keep]).clamp_min(0.0) / g2_sq[keep]
        pass_m = res_sq <= 0.0905 if dt == torch.float32 else res_sq <= 0.09
        if not bool(pass_m.any().item()):
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, np.empty(0, dtype=np.float64)
        iu_p, ju_p, a_p, r_p = iu_k[pass_m], ju_k[pass_m], alpha_k[pass_m], res_sq[pass_m]
        if iu_p.numel() > 4096:
            top = torch.topk(r_p, 4096, largest=False).indices
            iu_p, ju_p, a_p = iu_p[top], ju_p[top], a_p[top]
        return (
            iu_p.cpu().numpy(),
            ju_p.cpu().numpy(),
            a_p.cpu().to(torch.float64).numpy(),
        )

    G = _np64(g_acts) if isinstance(g_acts, torch.Tensor) else np.ascontiguousarray(g_acts, dtype=np.float64)
    k = G.shape[1]
    GG = G.T @ G
    g_sq = np.diag(GG)
    if not (g_sq > 1e-20).any():
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0, dtype=np.float64)
    iu, ju = np.triu_indices(k, k=1)
    g1_sq, g2_sq, g12 = g_sq[iu], g_sq[ju], GG[iu, ju]
    keep = (g1_sq > 1e-20) & (g2_sq > 1e-20) & (g12 > 0.0)
    if not keep.any():
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0, dtype=np.float64)
    iu_k, ju_k = iu[keep], ju[keep]
    alpha_k = g12[keep] / g1_sq[keep]
    res_sq = np.maximum(0.0, g2_sq[keep] - alpha_k * alpha_k * g1_sq[keep]) / g2_sq[keep]
    pass_idx = np.flatnonzero(res_sq <= 0.09)
    if len(pass_idx) > 4096:
        top = np.argpartition(res_sq[pass_idx], 4096)[:4096]
        pass_idx = pass_idx[top]
    return iu_k[pass_idx], ju_k[pass_idx], alpha_k[pass_idx]


def _find_bilinear_pair_merges(
    g_acts: torch.Tensor | np.ndarray,
    v_acts: torch.Tensor | np.ndarray,
    vs: np.ndarray,
    ws: np.ndarray,
    act_ids: list[int],
    *,
    max_err: float = 0.35,
) -> list[tuple[float, int, int, np.ndarray, np.ndarray]]:
    """Vectorized Gram-matrix search for mergeable bilinear unit pairs `(c1, c2)`.

    Equivalent to checking `_best_bilinear_pair_merge` over all `i < j`, using BLAS/GPU GEMMs
    to filter the `O(k^2)` pairs down to the small fraction with `g_res <= 0.30` before moving
    only the surviving columns to CPU float64.
    """
    k = len(act_ids)
    if k <= 1:
        return []
    iu_p, ju_p, _ = _gram_prefilter_gate(g_acts)
    if len(iu_p) == 0:
        return []
    needed = np.unique(np.concatenate([iu_p, ju_p]))
    col_map = {int(c): idx for idx, c in enumerate(needed.tolist())}
    if isinstance(g_acts, torch.Tensor):
        idx_t = torch.as_tensor(needed, dtype=torch.long, device=g_acts.device)
        G_sub = _np64(g_acts.index_select(1, idx_t))
    else:
        G_sub = np.ascontiguousarray(g_acts[:, needed], dtype=np.float64)
    if isinstance(v_acts, torch.Tensor):
        idx_t = torch.as_tensor(needed, dtype=torch.long, device=v_acts.device)
        V_sub = _np64(v_acts.index_select(1, idx_t))
    else:
        V_sub = np.ascontiguousarray(v_acts[:, needed], dtype=np.float64)

    cands: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
    for i, j in zip(iu_p.tolist(), ju_p.tolist()):
        ci, cj = col_map[i], col_map[j]
        res = _best_bilinear_merge_vectors(
            G_sub[:, ci], V_sub[:, ci], vs[i], ws[i],
            G_sub[:, cj], V_sub[:, cj], vs[j], ws[j],
        )
        if res is not None and res[0] < max_err:
            cands.append((res[0], act_ids[i], act_ids[j], res[2], res[3]))
    cands.sort(key=lambda t: t[0])
    return cands


def _find_shared_write_merges(
    g_acts: torch.Tensor | np.ndarray,
    o_acts: torch.Tensor | np.ndarray,
    ws: np.ndarray,
    act_ids: list[int],
    *,
    max_err: float = 0.35,
) -> list[tuple[float, int, int, np.ndarray]]:
    """Vectorized Gram-matrix search for mergeable OV pairs in shared-write mode only (valid for
    bGDN, where `v` passes through conv+SiLU and cannot be linearly combined in weight space)."""
    k = len(act_ids)
    if k <= 1:
        return []
    iu_p, ju_p, _ = _gram_prefilter_gate(g_acts)
    if len(iu_p) == 0:
        return []
    needed = np.unique(np.concatenate([iu_p, ju_p]))
    col_map = {int(c): idx for idx, c in enumerate(needed.tolist())}
    if isinstance(g_acts, torch.Tensor):
        idx_t = torch.as_tensor(needed, dtype=torch.long, device=g_acts.device)
        G_sub = _np64(g_acts.index_select(1, idx_t))
    else:
        G_sub = np.ascontiguousarray(g_acts[:, needed], dtype=np.float64)
    if isinstance(o_acts, torch.Tensor):
        idx_t = torch.as_tensor(needed, dtype=torch.long, device=o_acts.device)
        O_sub = _np64(o_acts.index_select(1, idx_t))
    else:
        O_sub = np.ascontiguousarray(o_acts[:, needed], dtype=np.float64)

    cands: list[tuple[float, int, int, np.ndarray]] = []
    for i, j in zip(iu_p.tolist(), ju_p.tolist()):
        ci, cj = col_map[i], col_map[j]
        g1, g2 = G_sub[:, ci], G_sub[:, cj]
        o1, o2 = O_sub[:, ci], O_sub[:, cj]
        gg = float(np.dot(g1, g1))
        g2_sq = float(np.dot(g2, g2))
        if gg <= 1e-20 or g2_sq <= 1e-20:
            continue
        alpha = float(np.dot(g2, g1) / gg)
        if alpha <= 0.0 or math.sqrt(max(0.0, g2_sq - alpha * alpha * gg) / g2_sq) > 0.30:
            continue
        o1_sq = float(np.dot(o1, o1))
        if o1_sq <= 1e-20:
            continue
        beta_o = float(np.dot(o2, o1) / o1_sq)
        w_new = ws[i] + (alpha * beta_o) * ws[j]
        err = _rank1_merge_err(g1 * o1, w_new, g1 * o1, ws[i], g2 * o2, ws[j])
        if err < max_err:
            cands.append((err, act_ids[i], act_ids[j], w_new))
    cands.sort(key=lambda t: t[0])
    return cands


def _find_linear_pair_merges(
    acts: torch.Tensor | np.ndarray,
    act_ids: list[int],
    *,
    max_err: float = 0.25,
) -> list[tuple[float, int, int, float]]:
    """Vectorized Gram-matrix search for collinear K or Q activation pairs `(i, j)`."""
    k = len(act_ids)
    if k <= 1:
        return []
    if isinstance(acts, torch.Tensor) and acts.device.type != "cpu":
        dev = acts.device
        dt = torch.float64 if dev.type == "cuda" else torch.float32
        X_t = acts.detach().to(dt)
        XX = (X_t.T @ X_t).cpu().to(torch.float64).numpy()
    else:
        X = _np64(acts) if isinstance(acts, torch.Tensor) else np.ascontiguousarray(acts, dtype=np.float64)
        XX = X.T @ X
    x_sq = np.diag(XX)
    iu, ju = np.triu_indices(k, k=1)
    x1s, x2s, x12 = x_sq[iu], x_sq[ju], XX[iu, ju]
    valid = (x1s > 1e-20) & (x2s > 1e-20)
    if not valid.any():
        return []
    iu_v, ju_v = iu[valid], ju[valid]
    c_val = x12[valid] / x1s[valid]
    err_sq = np.maximum(0.0, x2s[valid] - c_val * c_val * x1s[valid]) / x2s[valid]
    pass_idx = np.flatnonzero(err_sq < max_err * max_err)
    cands = [
        (math.sqrt(float(err_sq[p])), act_ids[int(iu_v[p])], act_ids[int(ju_v[p])], float(c_val[p]))
        for p in pass_idx.tolist()
    ]
    cands.sort(key=lambda t: t[0])
    return cands


# --- Stage 2a / 2b: coarse drop & RelP unit drop -------------------------------------------------

def _stage_coarse_drop(lst: Listing, scores: dict[str, np.ndarray], ok_fn) -> Listing:
    """Stage 2a: RelP-ordered drop of unused `pos`, dead sublayers (including cancelling pairs),
    uniform bTGA heads, and dead heads."""
    out = lst.copy()
    L, M = out.n_layers, out.mlp_dim

    if out.pos_embed and out.pos.any():
        c = out.copy(layers=(), copy_io=True)
        c.pos[:] = 0.0
        if _ok(ok_fn, c):
            out = c
            _accept(ok_fn, out)
        elif out.vocab is not None:
            # Constant positional bias on a discrete task folds cleanly into token embeddings
            c = out.copy(layers=(), copy_io=True)
            pos_mu = c.pos.astype(np.float64).mean(axis=0, keepdims=True)
            c.embed = (c.embed.astype(np.float64) + pos_mu).astype(np.float32)
            c.pos[:] = 0.0
            if _ok(ok_fn, c):
                out = c
                _accept(ok_fn, out)

    sublayers: list[tuple[float, int, str]] = []
    for l, ly in enumerate(out.layers):
        if _mixer_alive(ly):
            sublayers.append((float(scores["ov"][l].sum()), l, "attn"))
        if M > 0 and ly.mlp.any():
            sublayers.append((float(scores["mlp"][l].sum()), l, "mlp"))
    sublayers.sort(key=lambda t: (t[0], t[1]))

    def _zero_sub(c: Listing, l: int, kind: str) -> None:
        if kind == "mlp":
            c.layers[l].mlp[:] = 0.0
        else:
            _zero_mixer(c.layers[l])

    for _, l, kind in sublayers:
        ly = out.layers[l]
        if (kind == "mlp" and not ly.mlp.any()) or (kind == "attn" and not _mixer_alive(ly)):
            continue
        site = f"L{l} {kind}"
        c = out.copy(layers={l}, copy_io=False)
        _zero_sub(c, l, kind)
        if _ok(ok_fn, c, start_site=site, edit_layer=l):
            out = c
            _accept(ok_fn, out, start_site=site, edit_layer=l)

    # Multi-layer cancelling-pair check on surviving adjacent sublayers (O(L) forwards)
    surv = []
    for l, ly in enumerate(out.layers):
        if _mixer_alive(ly):
            surv.append((l, "attn", float(scores["ov"][l].sum())))
        if M > 0 and ly.mlp.any():
            surv.append((l, "mlp", float(scores["mlp"][l].sum())))
    if len(surv) >= 2:
        med_s = float(np.median([s[2] for s in surv]))
        for i in range(len(surv) - 1):
            l1, k1, s1 = surv[i]
            l2, k2, s2 = surv[i + 1]
            if s1 > med_s and s2 > med_s:
                continue
            ly1, ly2 = out.layers[l1], out.layers[l2]
            if ((k1 == "mlp" and not ly1.mlp.any()) or (k1 == "attn" and not _mixer_alive(ly1)) or
                    (k2 == "mlp" and not ly2.mlp.any()) or (k2 == "attn" and not _mixer_alive(ly2))):
                continue
            site = f"L{l1} {k1}"
            c = out.copy(layers={l1, l2}, copy_io=False)
            _zero_sub(c, l1, k1)
            _zero_sub(c, l2, k2)
            if _ok(ok_fn, c, start_site=site):
                out = c
                _accept(ok_fn, out, start_site=site)

    # Try uniform heads on bTGA layers (all Q/K dropped, B = I, gamma = 1)
    qk_heads = [
        (float(scores["q"][l, h, : ly.head_dim].sum() + scores["k"][l, h, : ly.head_dim].sum()), l, h)
        for l, ly in enumerate(out.layers) if ly.mixer == "btga"
        for h in range(ly.heads)
        if _head_alive(ly, h) and (ly.q[h].any() or ly.k[h].any())
    ]
    qk_heads.sort(key=lambda t: (t[0], t[1]))
    for _, l, h in qk_heads:
        site = f"L{l} attn"
        c = out.copy(layers={l}, copy_io=False)
        _zero_btga_qk(c.layers[l], h)
        if _ok(ok_fn, c, start_site=site, edit_layer=l):
            out = c
            _accept(ok_fn, out, start_site=site, edit_layer=l)

    # Drop dead heads (both bTGA and bGDN)
    live_heads = [
        (float(scores["ov"][l, h, : ly.head_dim].sum()), l, h)
        for l, ly in enumerate(out.layers) for h in range(ly.heads)
        if _head_alive(ly, h)
    ]
    live_heads.sort(key=lambda t: (t[0], t[1]))
    for _, l, h in live_heads:
        if not _head_alive(out.layers[l], h):
            continue
        site = f"L{l} attn"
        c = out.copy(layers={l}, copy_io=False)
        _zero_head(c.layers[l], h)
        if _ok(ok_fn, c, start_site=site, edit_layer=l):
            out = c
            _accept(ok_fn, out, start_site=site, edit_layer=l)

    return out


def _stage_unit_drop(
    lst: Listing, x: torch.Tensor, scores: dict[str, np.ndarray], ok_fn, *, probe_last: bool = False,
) -> Listing:
    """Stage 2b: Per-sublayer RelP bisection (bottom-up: attn K/Q/`B_h`/OV, then MLP).

    Walks `L0 -> L(L-1)` so pruned early units clean the residual stream before later layers
    are tested. When backed by `_FastEval`, caches per-sublayer/per-head activations and
    query-independent bGDN WY chunk factors on-device, refreshing only the suffix from an
    edited sublayer forward when a sublayer actually changes.
    """
    out = lst.copy()
    L, M, d = out.n_layers, out.mlp_dim, out.d
    run_cur = _get_run(ok_fn, out, x)
    ev = ok_fn.ev if (isinstance(ok_fn, _BoundOk) and out.routing_block_size == 0) else None
    frac = ok_fn.frac if isinstance(ok_fn, _BoundOk) else 1.0
    if ev is not None:
        ev.ensure_prep(out, logits_only=False)
    earliest_edit_site: str | None = None

    def _note_edit(site: str) -> None:
        nonlocal earliest_edit_site
        if ev is None:
            return
        if earliest_edit_site is None or ev.order[site] < ev.order[earliest_edit_site]:
            earliest_edit_site = site
        if ev.cur_run is not None:
            si = ev.order[site]
            ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
            ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)

    def _sync_fast_accept(new_out: Listing, lg: torch.Tensor, l_idx: int, site: str, part: str) -> None:
        assert ev is not None
        ev.cur_lst = new_out
        ev.cur_logits = lg
        ev.cur_metrics = ev.metrics(lg)
        if ev.cur_prep is not None:
            ev.cur_prep = ev.cur_prep.with_layer(l_idx, new_out.layers[l_idx], new_out, part=part, logits_only=False)
        _note_edit(site)

    for l in range(L):
        H, D = out.layers[l].heads, out.layers[l].head_dim
        ly = out.layers[l]

        # 1. Per-head K, Q, bilinear B_h wires, and OV units (`resid["L{l} attn"]` is invariant across all h!)
        site_a = f"L{l} attn"
        next_site_a = f"L{l} mlp" if M > 0 else (f"L{l + 1} attn" if l + 1 < L else "output")
        nr_a = _norm_resid(run_cur, site_a) if (out.layers[l].mixer == "btga" or ev is not None) else None
        kqb_changed = False
        attn_changed = False

        if ev is not None and _mixer_alive(out.layers[l]):
            assert nr_a is not None
            r_a = run_cur.resid[site_a]
            at_l = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
            is_last_only = out.readout == "last" and l == L - 1
            B_n, T_n = r_a.shape[0], r_a.shape[1]
            Tq_n = 1 if is_last_only else T_n
            cmask = causal_mask(T_n, r_a.device) if out.causal else None
            r_after_attn = r_a[:, at_l] + run_cur.layers[l]["attn write"]
            ov_run_l = run_cur.layers[l]["ov"]
            head_acts_btga: list[torch.Tensor | None] = [None] * H
            head_out_raw_bgdn: list[torch.Tensor | None] = [None] * H
            head_sig_g_bgdn: list[torch.Tensor | None] = [None] * H
            inv_sqrt_d = 1.0 / math.sqrt(D)
            gate_dt = torch.float32 if r_a.dtype in (torch.float16, torch.bfloat16) else r_a.dtype

            for h in range(H):
                ly = out.layers[l]
                if not _head_alive(ly, h):
                    continue
                Wo_h = _to_like(ly.ov[h, :, 2], r_a)
                act_h_init = ov_run_l[:, :, h * D : (h + 1) * D]
                write_h_cur = act_h_init @ Wo_h
                r_other = r_after_attn - write_h_cur

                if ly.mixer == "btga":
                    v_h = nr_a @ _to_like(ly.ov[h, :, 1], r_a).T
                    sig_g_h = torch.sigmoid(nr_a[:, at_l] @ _to_like(ly.ov[h, :, 0], r_a).T)
                    q_silu_h = F.silu(nr_a[:, at_l] @ _to_like(ly.q[h], r_a).T)
                    k_silu_h = F.silu(nr_a @ _to_like(ly.k[h], r_a).T)
                    head_acts_btga[h] = act_h_init

                    def _eval_btga_h(cand_ly: Layer) -> tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor]:
                        ql = cand_ly.q[h].any(axis=-1)
                        kl = cand_ly.k[h].any(axis=-1)
                        if not ql.any() or not kl.any():
                            if not out.causal or is_last_only:
                                o_h = v_h.mean(dim=1, keepdim=True).expand(B_n, Tq_n, D)
                            else:
                                denom = torch.arange(1, T_n + 1, device=r_a.device, dtype=r_a.dtype).view(1, T_n, 1)
                                o_h = v_h.cumsum(dim=1) / denom
                        else:
                            q_act = q_silu_h if ql.all() else q_silu_h * _to_like(ql.astype(np.float32), r_a)
                            k_act = k_silu_h if kl.all() else k_silu_h * _to_like(kl.astype(np.float32), r_a)
                            q_n = F.rms_norm(q_act, (D,), None, EPS) * _to_like(cand_ly.gamma[h], r_a)
                            k_n = F.rms_norm(k_act, (D,), None, EPS)
                            q_r = q_n @ _to_like(cand_ly.B[h], r_a)
                            sc = torch.bmm(q_r, k_n.transpose(1, 2)) * inv_sqrt_d
                            if cmask is not None:
                                sc = sc.masked_fill(cmask[at_l], float("-inf"))
                            o_h = torch.bmm(sc.softmax(-1), v_h)
                        act_h = sig_g_h * o_h
                        w_h = act_h @ Wo_h
                        ok_h, lg_h = ev.check_from_resid(r_other + w_h, next_site_a, frac=frac)
                        return ok_h, act_h, w_h, lg_h

                    # 2a. K units (bTGA)
                    alive_k = np.flatnonzero(ly.k[h].any(axis=-1)).tolist()
                    if alive_k:
                        order_k = sorted(alive_k, key=lambda u: scores["k"][l, h, u], reverse=True)
                        lo, hi = 0, len(order_k)
                        best_k = None
                        if probe_last and hi - lo >= 2:
                            mid = hi - 1
                            acc_k = None
                            for comp in (True, False):
                                cand = _prune_k_head(out, run_cur, l, h, order_k[:mid], compensate=comp, nr_a=nr_a)
                                ok_h, act_h, w_h, lg_h = _eval_btga_h(cand.layers[l])
                                if ok_h:
                                    acc_k = (cand, act_h, w_h, lg_h)
                                    break
                            if acc_k is not None:
                                best_k = acc_k
                                hi = mid - 1
                            else:
                                lo = hi + 1
                        while lo <= hi:
                            mid = (lo + hi) // 2
                            if mid == len(order_k):
                                hi = mid - 1
                                continue
                            acc_k = None
                            for comp in (True, False):
                                cand = _prune_k_head(out, run_cur, l, h, order_k[:mid], compensate=comp, nr_a=nr_a)
                                ok_h, act_h, w_h, lg_h = _eval_btga_h(cand.layers[l])
                                if ok_h:
                                    acc_k = (cand, act_h, w_h, lg_h)
                                    break
                            if acc_k is not None:
                                best_k = acc_k
                                hi = mid - 1
                            else:
                                lo = mid + 1
                        if best_k is not None:
                            out, head_acts_btga[h], w_h, lg_h = best_k
                            r_after_attn = r_other + w_h
                            ev.cur_lst, ev.cur_logits, ev.cur_metrics = out, lg_h, ev.metrics(lg_h)
                            _note_edit(site_a)
                            kqb_changed = True

                    # 2b. Q units (bTGA)
                    ly = out.layers[l]
                    alive_q = np.flatnonzero(ly.q[h].any(axis=-1)).tolist()
                    if alive_q:
                        order_q = sorted(alive_q, key=lambda u: scores["q"][l, h, u], reverse=True)
                        lo, hi = 0, len(order_q)
                        best_q = None
                        if probe_last and hi - lo >= 2:
                            mid = hi - 1
                            acc_q = None
                            for comp in (True, False):
                                cand = _prune_q_head(out, run_cur, l, h, order_q[:mid], compensate=comp, nr_a=nr_a)
                                ok_h, act_h, w_h, lg_h = _eval_btga_h(cand.layers[l])
                                if ok_h:
                                    acc_q = (cand, act_h, w_h, lg_h)
                                    break
                            if acc_q is not None:
                                best_q = acc_q
                                hi = mid - 1
                            else:
                                lo = hi + 1
                        while lo <= hi:
                            mid = (lo + hi) // 2
                            if mid == len(order_q):
                                hi = mid - 1
                                continue
                            acc_q = None
                            for comp in (True, False):
                                cand = _prune_q_head(out, run_cur, l, h, order_q[:mid], compensate=comp, nr_a=nr_a)
                                ok_h, act_h, w_h, lg_h = _eval_btga_h(cand.layers[l])
                                if ok_h:
                                    acc_q = (cand, act_h, w_h, lg_h)
                                    break
                            if acc_q is not None:
                                best_q = acc_q
                                hi = mid - 1
                            else:
                                lo = mid + 1
                        if best_q is not None:
                            out, head_acts_btga[h], w_h, lg_h = best_q
                            r_after_attn = r_other + w_h
                            ev.cur_lst, ev.cur_logits, ev.cur_metrics = out, lg_h, ev.metrics(lg_h)
                            _note_edit(site_a)
                            kqb_changed = True

                    # 2c. Individual B_h[i, j] wires (bTGA)
                    ly = out.layers[l]
                    q_live_b = ly.q[h].any(axis=-1)
                    k_live_b = ly.k[h].any(axis=-1)
                    wire_m = (ly.B[h] != 0.0) & q_live_b[:, None] & k_live_b[None, :]
                    live_wires = list(zip(*np.nonzero(wire_m)))
                    if len(live_wires) > 1:
                        order_b = sorted(live_wires, key=lambda ij: scores["B"][l, h, ij[0], ij[1]], reverse=True)
                        lo, hi = 0, len(order_b)
                        n_q_before = int(q_live_b.sum())
                        n_k_before = int(k_live_b.sum())
                        qs_sq_b = (q_silu_h * _to_like(q_live_b.astype(np.float32), r_a)).pow(2)
                        ks_sq_b = (k_silu_h * _to_like(k_live_b.astype(np.float32), r_a)).pow(2)
                        q_tot_b = qs_sq_b.mean()
                        k_tot_b = ks_sq_b.mean()

                        def _try_btga_b(drop_wires: list[tuple[int, int]]):
                            c_raw = out.copy(layers={l}, copy_io=False)
                            c_ly = c_raw.layers[l]
                            for i_w, j_w in drop_wires:
                                c_ly.B[h, i_w, j_w] = 0.0
                            _cleanup_dead_kq(c_ly, h)
                            keep_q = np.flatnonzero(c_ly.q[h].any(axis=-1)).tolist()
                            keep_k = np.flatnonzero(c_ly.k[h].any(axis=-1)).tolist()
                            if keep_q and keep_k and (len(keep_q) < n_q_before or len(keep_k) < n_k_before):
                                cq = float(torch.sqrt((qs_sq_b[..., keep_q].sum(-1).mean() / D + EPS) / (q_tot_b + EPS)).item())
                                ck = float(torch.sqrt((ks_sq_b[..., keep_k].sum(-1).mean() / D + EPS) / (k_tot_b + EPS)).item())
                                comp = cq * ck
                                if abs(comp - 1.0) > 1e-4:
                                    c_comp = c_raw.copy(layers={l}, copy_io=False)
                                    c_comp.layers[l].gamma[h, keep_q] = (
                                        c_comp.layers[l].gamma[h, keep_q].astype(np.float64) * comp
                                    ).astype(np.float32)
                                    ok_h, act_h, w_h, lg_h = _eval_btga_h(c_comp.layers[l])
                                    if ok_h:
                                        return (c_comp, act_h, w_h, lg_h)
                            ok_h, act_h, w_h, lg_h = _eval_btga_h(c_ly)
                            if ok_h:
                                return (c_raw, act_h, w_h, lg_h)
                            return None

                        best_b = None
                        if probe_last and hi - lo >= 2:
                            mid = hi - 1
                            acc_b = _try_btga_b([order_b[mid]])
                            if acc_b is not None:
                                best_b = acc_b
                                hi = mid - 1
                            else:
                                lo = hi + 1
                        while lo <= hi:
                            mid = (lo + hi) // 2
                            if mid == len(order_b):
                                hi = mid - 1
                                continue
                            acc_b = _try_btga_b(order_b[mid:])
                            if acc_b is not None:
                                best_b = acc_b
                                hi = mid - 1
                            else:
                                lo = mid + 1
                        if best_b is not None:
                            out, head_acts_btga[h], w_h, lg_h = best_b
                            r_after_attn = r_other + w_h
                            ev.cur_lst, ev.cur_logits, ev.cur_metrics = out, lg_h, ev.metrics(lg_h)
                            _note_edit(site_a)
                            kqb_changed = True
                else:  # bgdn: single-head cached conv/SiLU/decay + query-independent WY cache
                    def _silu_act(pre: torch.Tensor) -> torch.Tensor:
                        if pre.dtype in (torch.float16, torch.bfloat16):
                            return F.silu(pre.float()).to(pre.dtype)
                        return F.silu(pre)

                    q_act_h = _silu_act(_causal_depthwise_conv(nr_a @ _to_like(ly.q[h], r_a).T, _to_like(ly.q_conv[h], r_a)))[:, at_l]
                    k_act_h = _silu_act(_causal_depthwise_conv(nr_a @ _to_like(ly.k[h], r_a).T, _to_like(ly.k_conv[h], r_a)))
                    v_act_h = _silu_act(_causal_depthwise_conv(nr_a @ _to_like(ly.ov[h, :, 1], r_a).T, _to_like(ly.v_conv[h], r_a)))
                    sig_g_h = torch.sigmoid(nr_a[:, at_l] @ _to_like(ly.ov[h, :, 0], r_a).T)
                    raw_a_h = (nr_a @ _to_like(ly.a_read[h], r_a)).unsqueeze(-1)
                    raw_b_h = (nr_a @ _to_like(ly.b_read[h], r_a)).unsqueeze(-1)
                    A_log_h = torch.as_tensor(ly.A_log[h : h + 1], dtype=gate_dt, device=r_a.device)
                    dt_b_h = torch.as_tensor(ly.dt_bias[h : h + 1], dtype=gate_dt, device=r_a.device)
                    decay_h = gdn_decay(raw_a_h, A_log_h, dt_b_h).transpose(1, 2)  # [B, 1, T]
                    beta_h = (2.0 * torch.sigmoid(raw_b_h.to(gate_dt))).transpose(1, 2)
                    v_h4 = v_act_h.unsqueeze(1)
                    head_sig_g_bgdn[h] = sig_g_h

                    def _eval_bgdn_k(cand_ly: Layer) -> tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor]:
                        ql = cand_ly.q[h].any(axis=-1) & cand_ly.q_conv[h].any(axis=-1)
                        kl = cand_ly.k[h].any(axis=-1) & cand_ly.k_conv[h].any(axis=-1)
                        q_a = q_act_h if ql.all() else q_act_h * _to_like(ql.astype(np.float32), r_a)
                        k_a = k_act_h if kl.all() else k_act_h * _to_like(kl.astype(np.float32), r_a)
                        q_u = l2norm(q_a, EPS)
                        k_u = l2norm(k_a, EPS)
                        q_r = ((q_u @ _to_like(cand_ly.B[h], r_a)) * inv_sqrt_d).unsqueeze(1)
                        out_raw_1, _ = gdn_recurrence(
                            q_r,
                            k_u.unsqueeze(1),
                            v_h4,
                            None,
                            beta_h,
                            decay_h=decay_h,
                            b_logits=raw_b_h,
                            raw_decay=raw_a_h,
                            A_log=A_log_h,
                            dt_bias=dt_b_h,
                            last_only=is_last_only,
                        )
                        or_h = out_raw_1[:, :, 0]
                        o_h = F.rms_norm(or_h, (D,), None, EPS).to(r_a.dtype)
                        w_h = (sig_g_h * o_h) @ Wo_h
                        ok_h, lg_h = ev.check_from_resid(r_other + w_h, next_site_a, frac=frac)
                        return ok_h, or_h, w_h, lg_h

                    # 2a. K units (bGDN)
                    alive_k = np.flatnonzero(ly.k[h].any(axis=-1)).tolist()
                    if alive_k:
                        order_k = sorted(alive_k, key=lambda u: scores["k"][l, h, u], reverse=True)
                        lo, hi = 1, len(order_k)
                        best_k = None
                        if probe_last and hi - lo >= 2:
                            mid = hi - 1
                            cand = _prune_k_head(out, run_cur, l, h, order_k[:mid], compensate=False, nr_a=nr_a)
                            ok_h, or_h, w_h, lg_h = _eval_bgdn_k(cand.layers[l])
                            if ok_h:
                                best_k = (cand, or_h, w_h, lg_h)
                                hi = mid - 1
                            else:
                                lo = hi + 1
                        while lo <= hi:
                            mid = (lo + hi) // 2
                            if mid == len(order_k):
                                hi = mid - 1
                                continue
                            cand = _prune_k_head(out, run_cur, l, h, order_k[:mid], compensate=False, nr_a=nr_a)
                            ok_h, or_h, w_h, lg_h = _eval_bgdn_k(cand.layers[l])
                            if ok_h:
                                best_k = (cand, or_h, w_h, lg_h)
                                hi = mid - 1
                            else:
                                lo = mid + 1
                        if best_k is not None:
                            out, head_out_raw_bgdn[h], w_h, lg_h = best_k
                            r_after_attn = r_other + w_h
                            ev.cur_lst, ev.cur_logits, ev.cur_metrics = out, lg_h, ev.metrics(lg_h)
                            _note_edit(site_a)
                            kqb_changed = True

                    # Precompute query-independent WY chunk cache ONCE for all Q and B_h trials on head h!
                    ly = out.layers[l]
                    kl_final = ly.k[h].any(axis=-1) & ly.k_conv[h].any(axis=-1)
                    k_u_final = l2norm(
                        k_act_h if kl_final.all() else k_act_h * _to_like(kl_final.astype(np.float32), r_a), EPS
                    ).unsqueeze(1)
                    wy_cache = gdn_wy_precompute(k_u_final, v_h4, decay_h, beta_h, last_only=is_last_only)

                    def _eval_bgdn_qb(cand_ly: Layer) -> tuple[bool, torch.Tensor, torch.Tensor, torch.Tensor]:
                        ql = cand_ly.q[h].any(axis=-1) & cand_ly.q_conv[h].any(axis=-1)
                        q_a = q_act_h if ql.all() else q_act_h * _to_like(ql.astype(np.float32), r_a)
                        q_u = l2norm(q_a, EPS)
                        q_r = ((q_u @ _to_like(cand_ly.B[h], r_a)) * inv_sqrt_d).unsqueeze(1)
                        out_raw_1 = gdn_wy_query(q_r, wy_cache, last_only=is_last_only)
                        or_h = out_raw_1[:, :, 0]
                        o_h = F.rms_norm(or_h, (D,), None, EPS).to(r_a.dtype)
                        w_h = (sig_g_h * o_h) @ Wo_h
                        ok_h, lg_h = ev.check_from_resid(r_other + w_h, next_site_a, frac=frac)
                        return ok_h, or_h, w_h, lg_h

                    # 2b. Q units (bGDN, zero recurrence!)
                    alive_q = np.flatnonzero(ly.q[h].any(axis=-1)).tolist()
                    if alive_q:
                        order_q = sorted(alive_q, key=lambda u: scores["q"][l, h, u], reverse=True)
                        lo, hi = 1, len(order_q)
                        best_q = None
                        if probe_last and hi - lo >= 2:
                            mid = hi - 1
                            cand = _prune_q_head(out, run_cur, l, h, order_q[:mid], compensate=False, nr_a=nr_a)
                            ok_h, or_h, w_h, lg_h = _eval_bgdn_qb(cand.layers[l])
                            if ok_h:
                                best_q = (cand, or_h, w_h, lg_h)
                                hi = mid - 1
                            else:
                                lo = hi + 1
                        while lo <= hi:
                            mid = (lo + hi) // 2
                            if mid == len(order_q):
                                hi = mid - 1
                                continue
                            cand = _prune_q_head(out, run_cur, l, h, order_q[:mid], compensate=False, nr_a=nr_a)
                            ok_h, or_h, w_h, lg_h = _eval_bgdn_qb(cand.layers[l])
                            if ok_h:
                                best_q = (cand, or_h, w_h, lg_h)
                                hi = mid - 1
                            else:
                                lo = mid + 1
                        if best_q is not None:
                            out, head_out_raw_bgdn[h], w_h, lg_h = best_q
                            r_after_attn = r_other + w_h
                            ev.cur_lst, ev.cur_logits, ev.cur_metrics = out, lg_h, ev.metrics(lg_h)
                            _note_edit(site_a)
                            kqb_changed = True

                    # 2c. Individual B_h[i, j] wires (bGDN, zero recurrence!)
                    ly = out.layers[l]
                    q_live_b = ly.q[h].any(axis=-1)
                    k_live_b = ly.k[h].any(axis=-1)
                    wire_m = (ly.B[h] != 0.0) & q_live_b[:, None] & k_live_b[None, :]
                    live_wires = list(zip(*np.nonzero(wire_m)))
                    if len(live_wires) > 1:
                        order_b = sorted(live_wires, key=lambda ij: scores["B"][l, h, ij[0], ij[1]], reverse=True)
                        lo, hi = 1, len(order_b)

                        def _try_bgdn_b(drop_wires: list[tuple[int, int]]):
                            c_raw = out.copy(layers={l}, copy_io=False)
                            c_ly = c_raw.layers[l]
                            for i_w, j_w in drop_wires:
                                c_ly.B[h, i_w, j_w] = 0.0
                            _cleanup_dead_kq(c_ly, h)
                            ok_h, or_h, w_h, lg_h = _eval_bgdn_qb(c_ly)
                            return (c_raw, or_h, w_h, lg_h) if ok_h else None

                        best_b = None
                        if probe_last and hi - lo >= 2:
                            mid = hi - 1
                            acc_b = _try_bgdn_b([order_b[mid]])
                            if acc_b is not None:
                                best_b = acc_b
                                hi = mid - 1
                            else:
                                lo = hi + 1
                        while lo <= hi:
                            mid = (lo + hi) // 2
                            if mid == len(order_b):
                                hi = mid - 1
                                continue
                            acc_b = _try_bgdn_b(order_b[mid:])
                            if acc_b is not None:
                                best_b = acc_b
                                hi = mid - 1
                            else:
                                lo = mid + 1
                        if best_b is not None:
                            out, head_out_raw_bgdn[h], w_h, lg_h = best_b
                            r_after_attn = r_other + w_h
                            ev.cur_lst, ev.cur_logits, ev.cur_metrics = out, lg_h, ev.metrics(lg_h)
                            _note_edit(site_a)
                            kqb_changed = True

                    # Ensure we have final out_raw for head h for zero-recurrence OV bisection below
                    if head_out_raw_bgdn[h] is None:
                        ly = out.layers[l]
                        ql_f = ly.q[h].any(axis=-1) & ly.q_conv[h].any(axis=-1)
                        q_u_f = l2norm(
                            q_act_h if ql_f.all() else q_act_h * _to_like(ql_f.astype(np.float32), r_a), EPS
                        )
                        q_r_f = ((q_u_f @ _to_like(ly.B[h], r_a)) * inv_sqrt_d).unsqueeze(1)
                        head_out_raw_bgdn[h] = gdn_wy_query(q_r_f, wy_cache, last_only=is_last_only)[:, :, 0]

            # 3. OV units across layer l (GPU-cached, zero attention / zero recurrence!)
            ly = out.layers[l]
            ov_live_m = ly.ov.any(axis=(-2, -1))
            if ly.mixer == "bgdn":
                ov_live_m = ov_live_m | ly.v_conv.any(axis=-1)
            if ov_live_m.any():
                alive_ov = list(zip(*np.nonzero(ov_live_m)))
                order_ov = sorted(alive_ov, key=lambda hu: scores["ov"][l, hu[0], hu[1]], reverse=True)
                lo, hi = 0, len(order_ov)
                best_ov_res: tuple[int, bool, torch.Tensor] | None = None

                if ly.mixer == "btga":
                    act_parts = [
                        head_acts_btga[h] if head_acts_btga[h] is not None else r_a.new_zeros(B_n, Tq_n, D)
                        for h in range(H)
                    ]
                    act_ov_l = torch.cat(act_parts, dim=-1)  # [B, Tq, H*D]
                    Wo_l = _to_like(ly.ov[:, :, 2].reshape(H * D, d), r_a)
                    order_cols = [h * D + u for h, u in order_ov]

                    def _try_btga_ov(mid_k: int) -> tuple[bool, torch.Tensor]:
                        if mid_k == 0:
                            r_after = r_a[:, at_l]
                        else:
                            cols = order_cols[:mid_k]
                            r_after = r_a[:, at_l] + act_ov_l[..., cols] @ Wo_l[cols]
                        return ev.check_from_resid(r_after, next_site_a, frac=frac)

                    if probe_last and hi - lo >= 2:
                        mid = hi - 1
                        ok_o, lg_o = _try_btga_ov(mid)
                        if ok_o:
                            best_ov_res = (mid, False, lg_o)
                            hi = mid - 1
                        else:
                            lo = hi + 1
                    while lo <= hi:
                        mid = (lo + hi) // 2
                        if mid == len(order_ov):
                            hi = mid - 1
                            continue
                        ok_o, lg_o = _try_btga_ov(mid)
                        if ok_o:
                            best_ov_res = (mid, False, lg_o)
                            hi = mid - 1
                        else:
                            lo = mid + 1
                    if best_ov_res is not None:
                        b_mid, _, b_lg = best_ov_res
                        keep_set = set(order_ov[:b_mid])
                        out = _prune_bgdn_ov_layer(out, run_cur, l, keep_set, compensate=False)
                        _sync_fast_accept(out, b_lg, l, site_a, "attn")
                        attn_changed = True
                        kqb_changed = False
                else:  # bgdn: mask out_raw on GPU + exact RMSNorm_D compensation!
                    out_raw_l = torch.stack(
                        [
                            head_out_raw_bgdn[h] if head_out_raw_bgdn[h] is not None else r_a.new_zeros(B_n, Tq_n, D)
                            for h in range(H)
                        ],
                        dim=2,
                    )  # [B, Tq, H, D]
                    sig_g_l = torch.stack(
                        [
                            head_sig_g_bgdn[h] if head_sig_g_bgdn[h] is not None else r_a.new_zeros(B_n, Tq_n, D)
                            for h in range(H)
                        ],
                        dim=2,
                    )  # [B, Tq, H, D]
                    o_norm_l = F.rms_norm(out_raw_l, (D,), None, EPS)
                    o_sq_mean_ch = o_norm_l.pow(2).mean(dim=(0, 1)) * (1.0 / D)  # [H, D]
                    Wo_hd = _to_like(ly.ov[:, :, 2], r_a)                        # [H, D, d]
                    ov_w_live = ly.ov[:, :, 2].any(axis=-1)                      # [H, D]
                    o_sq_tot_h = (o_sq_mean_ch * _to_like(ov_live_m.astype(np.float32), o_sq_mean_ch)).sum(dim=-1)  # [H]

                    def _try_bgdn_ov(mid_k: int) -> tuple[bool, bool, torch.Tensor | None]:
                        keep_m = np.zeros((H, D), dtype=bool)
                        for hh, uu in order_ov[:mid_k]:
                            keep_m[hh, uu] = True
                        head_surv = (keep_m & ov_w_live).any(axis=-1)  # [H]
                        eff_keep = keep_m & head_surv[:, None]
                        if not eff_keep.any():
                            ok_o, lg_o = ev.check_from_resid(r_a[:, at_l], next_site_a, frac=frac)
                            return ok_o, False, lg_o
                        km_t = _to_like(eff_keep.astype(np.float32), out_raw_l)
                        o_m = F.rms_norm(out_raw_l * km_t, (D,), None, EPS).to(r_a.dtype)
                        act_base = sig_g_l * o_m * km_t  # [B, Tq, H, D]
                        # Compute per-head RMSNorm_D compensation ratio on-device
                        dropped_h = (ov_live_m & (~eff_keep)).any(axis=-1) & head_surv
                        if dropped_h.any():
                            kept_e_h = (o_sq_mean_ch * _to_like((ov_live_m & eff_keep).astype(np.float32), o_sq_mean_ch)).sum(dim=-1)
                            ratio_h = torch.sqrt((kept_e_h + EPS) / (o_sq_tot_h + EPS)).to(r_a.dtype)
                            drop_t = _to_like(dropped_h.astype(np.float32), r_a)
                            scale_h = torch.where(drop_t > 0, ratio_h, torch.ones_like(ratio_h))
                            r_comp = r_a[:, at_l] + (act_base * scale_h.view(1, 1, H, 1)).reshape(B_n, Tq_n, H * D) @ Wo_hd.reshape(H * D, d)
                            ok_c, lg_c = ev.check_from_resid(r_comp, next_site_a, frac=frac)
                            if ok_c:
                                return True, True, lg_c
                        r_raw = r_a[:, at_l] + act_base.reshape(B_n, Tq_n, H * D) @ Wo_hd.reshape(H * D, d)
                        ok_r, lg_r = ev.check_from_resid(r_raw, next_site_a, frac=frac)
                        return ok_r, False, lg_r

                    if probe_last and hi - lo >= 2:
                        mid = hi - 1
                        ok_o, comp_o, lg_o = _try_bgdn_ov(mid)
                        if ok_o and lg_o is not None:
                            best_ov_res = (mid, comp_o, lg_o)
                            hi = mid - 1
                        else:
                            lo = hi + 1
                    while lo <= hi:
                        mid = (lo + hi) // 2
                        if mid == len(order_ov):
                            hi = mid - 1
                            continue
                        ok_o, comp_o, lg_o = _try_bgdn_ov(mid)
                        if ok_o and lg_o is not None:
                            best_ov_res = (mid, comp_o, lg_o)
                            hi = mid - 1
                        else:
                            lo = mid + 1
                    if best_ov_res is not None:
                        b_mid, b_comp, b_lg = best_ov_res
                        keep_set = set(order_ov[:b_mid])
                        # Supply post-K/Q/B normalized `o` for exact compensation weights
                        run_fake = Run(layers=[{"o": o_norm_l} if idx_l == l else {} for idx_l in range(L)])
                        out = _prune_bgdn_ov_layer(out, run_fake, l, keep_set, compensate=b_comp)
                        _sync_fast_accept(out, b_lg, l, site_a, "attn")
                        attn_changed = True
                        kqb_changed = False

            if kqb_changed:
                attn_changed = True
                if ev.cur_prep is not None:
                    ev.cur_prep = ev.cur_prep.with_layer(l, out.layers[l], out, part="attn", logits_only=False)
        elif _mixer_alive(out.layers[l]):
            # Fallback path for custom non-_BoundOk callables
            for h in range(H):
                ly = out.layers[l]
                if not _head_alive(ly, h):
                    continue

                # 2a. K units
                alive_k = np.flatnonzero(ly.k[h].any(axis=-1)).tolist()
                if alive_k:
                    order_k = sorted(alive_k, key=lambda u: scores["k"][l, h, u], reverse=True)
                    lo, hi, best_cand = (0 if ly.mixer == "btga" else 1), len(order_k), out
                    comps = (True, False) if ly.mixer == "btga" else (False,)
                    if probe_last and hi - lo >= 2:
                        mid = hi - 1
                        accepted = None
                        for comp in comps:
                            cand = _prune_k_head(out, run_cur, l, h, order_k[:mid], compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                accepted = cand
                                break
                        if accepted is not None:
                            best_cand = accepted
                            hi = mid - 1
                        else:
                            lo = hi + 1
                    while lo <= hi:
                        mid = (lo + hi) // 2
                        accepted = None
                        for comp in comps:
                            cand = _prune_k_head(out, run_cur, l, h, order_k[:mid], compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                accepted = cand
                                break
                        if accepted is not None:
                            best_cand = accepted
                            hi = mid - 1
                        else:
                            lo = mid + 1
                    if best_cand is not out:
                        out = best_cand
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        kqb_changed = True
                        attn_changed = True

                # 2b. Q units
                ly = out.layers[l]
                alive_q = np.flatnonzero(ly.q[h].any(axis=-1)).tolist()
                if alive_q:
                    order_q = sorted(alive_q, key=lambda u: scores["q"][l, h, u], reverse=True)
                    lo, hi, best_cand = (0 if ly.mixer == "btga" else 1), len(order_q), out
                    comps = (True, False) if ly.mixer == "btga" else (False,)
                    if probe_last and hi - lo >= 2:
                        mid = hi - 1
                        accepted = None
                        for comp in comps:
                            cand = _prune_q_head(out, run_cur, l, h, order_q[:mid], compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                accepted = cand
                                break
                        if accepted is not None:
                            best_cand = accepted
                            hi = mid - 1
                        else:
                            lo = hi + 1
                    while lo <= hi:
                        mid = (lo + hi) // 2
                        accepted = None
                        for comp in comps:
                            cand = _prune_q_head(out, run_cur, l, h, order_q[:mid], compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                accepted = cand
                                break
                        if accepted is not None:
                            best_cand = accepted
                            hi = mid - 1
                        else:
                            lo = mid + 1
                    if best_cand is not out:
                        out = best_cand
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        kqb_changed = True
                        attn_changed = True

                # 2c. Individual B_h[i, j] wires
                ly = out.layers[l]
                q_live_b = ly.q[h].any(axis=-1)
                k_live_b = ly.k[h].any(axis=-1)
                live_wires = list(zip(*np.nonzero((ly.B[h] != 0.0) & q_live_b[:, None] & k_live_b[None, :])))
                if len(live_wires) > 1:
                    order_b = sorted(live_wires, key=lambda ij: scores["B"][l, h, ij[0], ij[1]], reverse=True)
                    lo, hi, best_cand = (0 if ly.mixer == "btga" else 1), len(order_b), out
                    at_l = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
                    n_q_before = int(q_live_b.sum())
                    n_k_before = int(k_live_b.sum())
                    qs_sq_b = ks_sq_b = None
                    if ly.mixer == "btga" and nr_a is not None:
                        qs_sq_b = F.silu(nr_a[:, at_l] @ _to_like(ly.q[h], nr_a).T).pow(2)
                        ks_sq_b = F.silu(nr_a @ _to_like(ly.k[h], nr_a).T).pow(2)

                    def _try_b_drop(drop_wires: list[tuple[int, int]]) -> Listing | None:
                        c_raw = out.copy(layers={l}, copy_io=False)
                        c_ly = c_raw.layers[l]
                        for i, j in drop_wires:
                            c_ly.B[h, i, j] = 0.0
                        _cleanup_dead_kq(c_ly, h)
                        if ly.mixer == "btga" and qs_sq_b is not None and ks_sq_b is not None:
                            keep_q = np.flatnonzero(c_ly.q[h].any(axis=-1)).tolist()
                            keep_k = np.flatnonzero(c_ly.k[h].any(axis=-1)).tolist()
                            if keep_q and keep_k and (len(keep_q) < n_q_before or len(keep_k) < n_k_before):
                                cq = float(torch.sqrt((qs_sq_b[..., keep_q].sum(-1).mean() / D + EPS) / (qs_sq_b.mean() + EPS)).item())
                                ck = float(torch.sqrt((ks_sq_b[..., keep_k].sum(-1).mean() / D + EPS) / (ks_sq_b.mean() + EPS)).item())
                                comp = cq * ck
                                if abs(comp - 1.0) > 1e-4:
                                    c_comp = c_raw.copy(layers={l}, copy_io=False)
                                    c_comp.layers[l].gamma[h, keep_q] = (
                                        c_comp.layers[l].gamma[h, keep_q].astype(np.float64) * comp
                                    ).astype(np.float32)
                                    if _ok(ok_fn, c_comp, start_site=site_a, edit_layer=l):
                                        return c_comp
                        if _ok(ok_fn, c_raw, start_site=site_a, edit_layer=l):
                            return c_raw
                        return None

                    if probe_last and hi - lo >= 2:
                        mid = hi - 1
                        accepted = _try_b_drop([order_b[mid]])
                        if accepted is not None:
                            best_cand = accepted
                            hi = mid - 1
                        else:
                            lo = hi + 1
                    while lo <= hi:
                        mid = (lo + hi) // 2
                        accepted = _try_b_drop(order_b[mid:])
                        if accepted is not None:
                            best_cand = accepted
                            hi = mid - 1
                        else:
                            lo = mid + 1
                    if best_cand is not out:
                        out = best_cand
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        kqb_changed = True
                        attn_changed = True

            # 3. OV units across layer l (fallback)
            ly = out.layers[l]
            if ly.ov.any() or (ly.mixer == "bgdn" and ly.v_conv.any()):
                run_ov = _get_run(ok_fn, out, x) if (ly.mixer == "bgdn" and kqb_changed) else run_cur
                ov_live_m = ly.ov.any(axis=(-2, -1))
                if ly.mixer == "bgdn":
                    ov_live_m = ov_live_m | ly.v_conv.any(axis=-1)
                alive_ov = list(zip(*np.nonzero(ov_live_m)))
                order_ov = sorted(alive_ov, key=lambda hu: scores["ov"][l, hu[0], hu[1]], reverse=True)
                lo, hi, best_cand = 0, len(order_ov), out
                ov_comps = (True, False) if ly.mixer == "bgdn" else (False,)
                if probe_last and hi - lo >= 2:
                    mid = hi - 1
                    keep_set = set(order_ov[:mid])
                    accepted = None
                    for comp in ov_comps:
                        cand = _prune_bgdn_ov_layer(out, run_ov, l, keep_set, compensate=comp)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            accepted = cand
                            break
                    if accepted is not None:
                        best_cand = accepted
                        hi = mid - 1
                    else:
                        lo = hi + 1
                while lo <= hi:
                    mid = (lo + hi) // 2
                    keep_set = set(order_ov[:mid])
                    accepted = None
                    for comp in ov_comps:
                        cand = _prune_bgdn_ov_layer(out, run_ov, l, keep_set, compensate=comp)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            accepted = cand
                            break
                    if accepted is not None:
                        best_cand = accepted
                        hi = mid - 1
                    else:
                        lo = mid + 1
                if best_cand is not out:
                    out = best_cand
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    attn_changed = True

        # Refresh post-attention residual stream once if layer l's attn changed, before MLP / layer l+1
        if attn_changed and ((M > 0 and out.layers[l].mlp.any()) or l + 1 < L):
            run_cur = _get_run(ok_fn, out, x)

        # 2. MLP units in layer l (bottom-up: sees post-attn-pruned residual stream!)
        ly = out.layers[l]
        mlp_changed = False
        if M > 0 and ly.mlp.any():
            site_m = f"L{l} mlp"
            alive = np.flatnonzero(ly.mlp.any(axis=(-2, -1))).tolist()
            order = sorted(alive, key=lambda u: scores["mlp"][l, u], reverse=True)
            if ev is not None:
                next_site_m = f"L{l + 1} attn" if l + 1 < L else "output"
                r_m = run_cur.resid[site_m]
                act_m = run_cur.layers[l]["mlp"]
                Wd_m = _to_like(ly.mlp[:, 2], r_m)
                lo, hi = 0, len(order)
                best_mid: int | None = None
                best_lg_m: torch.Tensor | None = None

                def _try_mlp_mid(mid_k: int) -> tuple[bool, torch.Tensor]:
                    if mid_k == 0:
                        r_after = r_m
                    else:
                        keep_t = order[:mid_k]
                        r_after = r_m + act_m[..., keep_t] @ Wd_m[keep_t]
                    return ev.check_from_resid(r_after, next_site_m, frac=frac)

                if probe_last and hi - lo >= 2:
                    mid = hi - 1
                    ok_m, lg_m = _try_mlp_mid(mid)
                    if ok_m:
                        best_mid, best_lg_m = mid, lg_m
                        hi = mid - 1
                    else:
                        lo = hi + 1
                while lo <= hi:
                    mid = (lo + hi) // 2
                    if mid == len(order):
                        hi = mid - 1
                        continue
                    ok_m, lg_m = _try_mlp_mid(mid)
                    if ok_m:
                        best_mid, best_lg_m = mid, lg_m
                        hi = mid - 1
                    else:
                        lo = mid + 1
                if best_mid is not None and best_lg_m is not None:
                    c = out.copy(layers={l}, copy_io=False)
                    c.layers[l].mlp[order[best_mid:]] = 0.0
                    out = c
                    _sync_fast_accept(out, best_lg_m, l, site_m, "mlp")
                    mlp_changed = True
            else:
                lo, hi, best_cand = 0, len(order), out
                if probe_last and hi - lo >= 2:
                    mid = hi - 1
                    c = out.copy(layers={l}, copy_io=False)
                    c.layers[l].mlp[order[mid]] = 0.0
                    if _ok(ok_fn, c, start_site=site_m, edit_layer=l):
                        best_cand = c
                        hi = mid - 1
                    else:
                        lo = hi + 1
                while lo <= hi:
                    mid = (lo + hi) // 2
                    c = out.copy(layers={l}, copy_io=False)
                    c.layers[l].mlp[order[mid:]] = 0.0
                    if _ok(ok_fn, c, start_site=site_m, edit_layer=l):
                        best_cand = c
                        hi = mid - 1
                    else:
                        lo = mid + 1
                if best_cand is not out:
                    out = best_cand
                    _accept(ok_fn, out, start_site=site_m, edit_layer=l)
                    mlp_changed = True

        # Refresh downstream residuals once before layer l+1 if layer l's MLP changed
        if mlp_changed and l + 1 < L:
            run_cur = _get_run(ok_fn, out, x)

    if ev is not None and earliest_edit_site is not None and ev.cur_run is not None:
        si = ev.order[earliest_edit_site]
        ev.cur_resid_valid_upto = min(ev.cur_resid_valid_upto, si)
        ev.cur_layer_valid_upto = min(ev.cur_layer_valid_upto, si - 1)

    return out


# --- Stage 3a: snap units (single owner of constant-open / constant-Q / always-closed criteria) --

def _stage_snap_units(lst: Listing, x: torch.Tensor, ok_fn) -> Listing:
    """Stage 3a:
    1. Always-closed OV (`sigmoid(g) < 0.02`) & MLP (`g < -6.0`) units -> 0.
    2. Always-closed K/Q (`pre < -6.0`) and (for bTGA) key-constant K channels -> 0.
    3. Constant-open OV gates -> 1-term `one_slot`.
    4. Constant-gate MLP units -> 1-term `one_slot`.
    5. Constant-Q bTGA queries -> 1-term `one_slot`.
    6. bGDN constant `alpha` (fold mean into `dt_bias`, zero `a_read`), constant `beta`
       (zero `b_read` if `~1`, else 1-term `one_slot`), and near-lag-0 depthwise conv snapping.
    """
    init_out = out = lst
    run = _get_run(ok_fn, out, x)
    L, M, d = out.n_layers, out.mlp_dim, out.d
    one_slot = _constant_anchor_slot(run, d)

    # 1. Always-closed OV & MLP units -> 0 (vectorized per layer; RMSNorm_D compensation on bGDN OV)
    c = out.copy()
    c_comp = out.copy()
    has_bgdn_closed = False
    n_closed = 0
    first_closed_site: str | None = None
    for l, ly in enumerate(c.layers):
        H, D = ly.heads, ly.head_dim
        nr_a = _norm_resid(run, f"L{l} attn")
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        if ly.ov.any():
            live_ov = [(h, u) for h in range(H) for u in range(D) if ly.ov[h, u].any()]
            if live_ov:
                Wg = _to_like(np.stack([ly.ov[h, u, 0] for h, u in live_ov], axis=0), nr_a)
                gp_all = nr_a[:, at] @ Wg.T  # [B, Tq, K]
                gmax = _np32(torch.sigmoid(gp_all).amax(dim=(0, 1)))
                closed_in_l: set[tuple[int, int]] = set()
                for idx, (h, u) in enumerate(live_ov):
                    if float(gmax[idx]) < 0.02:
                        _zero_ov_unit(ly, h, u)
                        closed_in_l.add((h, u))
                        n_closed += 1
                        if first_closed_site is None:
                            first_closed_site = f"L{l} attn"
                for h in range(H):
                    if not _head_alive(ly, h):
                        _zero_head(ly, h)
                if closed_in_l:
                    keep_ov = {
                        (h, u) for h in range(H) for u in range(D)
                        if (h, u) not in closed_in_l
                        and (out.layers[l].ov[h, u].any() or (ly.mixer == "bgdn" and out.layers[l].v_conv[h, u].any()))
                    }
                    c_comp.layers[l] = _prune_bgdn_ov_layer(c_comp, run, l, keep_ov, compensate=(ly.mixer == "bgdn")).layers[l]
                    if ly.mixer == "bgdn":
                        has_bgdn_closed = True
        if M > 0 and ly.mlp.any():
            nr_m = _norm_resid(run, f"L{l} mlp")
            live_m = [u for u in range(M) if ly.mlp[u].any()]
            if live_m:
                Wg_m = _to_like(ly.mlp[live_m, 0], nr_m)
                gmax_m = _np32((nr_m @ Wg_m.T).amax(dim=(0, 1)))
                for idx, u in enumerate(live_m):
                    if float(gmax_m[idx]) < -6.0:
                        ly.mlp[u] = 0.0
                        c_comp.layers[l].mlp[u] = 0.0
                        n_closed += 1
                        if first_closed_site is None:
                            first_closed_site = f"L{l} mlp"
    if n_closed > 0:
        if has_bgdn_closed and _ok(ok_fn, c_comp, start_site=first_closed_site):
            out = c_comp
            _accept(ok_fn, out, start_site=first_closed_site)
            run = _get_run(ok_fn, out, x)
        elif _ok(ok_fn, c, start_site=first_closed_site):
            out = c
            _accept(ok_fn, out, start_site=first_closed_site)
            run = _get_run(ok_fn, out, x)

    # 2. Always-closed K/Q units (both mixers) and key-constant K channels (bTGA only)
    for l in range(L):
        ly = out.layers[l]
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        for h in range(H):
            if not _head_alive(ly, h):
                continue
            alive_k = [u for u in range(D) if ly.k[h, u].any()]
            if alive_k:
                drop_k: set[int] = set()
                if ly.mixer == "btga":
                    Wk = _to_like(ly.k[h, alive_k], nr_a)
                    k_pre_all = nr_a @ Wk.T
                    kmax = _np32(k_pre_all.amax(dim=(0, 1)))
                    ks_all = F.silu(k_pre_all)
                    k_rms_all = _np32(ks_all.pow(2).mean(dim=(0, 1)).sqrt())
                    if ks_all.shape[1] > 1:
                        k_seq_std_all = _np32(ks_all.std(dim=1).pow(2).mean(dim=0).sqrt())
                    else:
                        k_seq_std_all = np.zeros(len(alive_k))
                    for idx, u in enumerate(alive_k):
                        if float(kmax[idx]) < -6.0:
                            drop_k.add(u)
                        elif float(k_rms_all[idx]) > 1e-8 and float(k_seq_std_all[idx]) < 0.02 * float(k_rms_all[idx]):
                            drop_k.add(u)
                else:
                    k_lin = nr_a @ _to_like(ly.k[h], nr_a).T
                    k_pre_all = _causal_depthwise_conv(k_lin, _to_like(ly.k_conv[h], nr_a))
                    kmax = _np32(k_pre_all.amax(dim=(0, 1)))
                    for u in alive_k:
                        if float(kmax[u]) < -6.0:
                            drop_k.add(u)
                if drop_k:
                    keep_k = [u for u in alive_k if u not in drop_k]
                    comps = (True, False) if ly.mixer == "btga" else (False,)
                    for comp in comps:
                        cand = _prune_k_head(out, run, l, h, keep_k, compensate=comp, nr_a=nr_a)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            out = cand
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]
                            break

            alive_q = [u for u in range(D) if ly.q[h, u].any()]
            if alive_q:
                drop_q: set[int] = set()
                if ly.mixer == "btga":
                    Wq = _to_like(ly.q[h, alive_q], nr_a)
                    qmax = _np32((nr_a[:, at] @ Wq.T).amax(dim=(0, 1)))
                    for idx, u in enumerate(alive_q):
                        if float(qmax[idx]) < -6.0:
                            drop_q.add(u)
                else:
                    q_lin = nr_a @ _to_like(ly.q[h], nr_a).T
                    q_pre_all = _causal_depthwise_conv(q_lin, _to_like(ly.q_conv[h], nr_a))[:, at]
                    qmax = _np32(q_pre_all.amax(dim=(0, 1)))
                    for u in alive_q:
                        if float(qmax[u]) < -6.0:
                            drop_q.add(u)
                if drop_q:
                    keep_q = [u for u in alive_q if u not in drop_q]
                    comps = (True, False) if ly.mixer == "btga" else (False,)
                    for comp in comps:
                        cand = _prune_q_head(out, run, l, h, keep_q, compensate=comp, nr_a=nr_a)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            out = cand
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]
                            break

    run = _get_run(ok_fn, out, x)

    # 3. Constant-open OV gates -> 1-term one_slot
    if one_slot is not None:
        ov_snaps: dict[tuple[int, int], list[tuple[int, float]]] = {}
        for l, ly in enumerate(out.layers):
            H, D = ly.heads, ly.head_dim
            nr_a = _norm_resid(run, f"L{l} attn")
            at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
            nr_one = float(nr_a[:, at, one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            cand_ov = [
                (h, u)
                for h in range(H)
                for u in range(D)
                if ly.ov[h, u, 2].any() and not _is_snapped_open_gate(ly.ov[h, u, 0], one_slot, nr_one)
            ]
            if not cand_ov:
                continue
            Wg = _to_like(np.stack([ly.ov[h, u, 0] for h, u in cand_ov], axis=0), nr_a)
            gp = nr_a[:, at] @ Wg.T
            g = torch.sigmoid(gp)
            g_mu = _np32(g.mean(dim=(0, 1)))
            g_sd = _np32(g.reshape(-1, len(cand_ov)).std(dim=0))
            gp_mu = _np32(gp.mean(dim=(0, 1)))
            for idx, (h, u) in enumerate(cand_ov):
                if float(g_mu[idx]) > 0.90 and float(g_sd[idx]) < 0.03:
                    ov_snaps.setdefault((l, h), []).append((u, float(gp_mu[idx]) / nr_one))
        if ov_snaps:
            min_l = min(l for l, _ in ov_snaps)
            c = out.copy(layers={l for l, _ in ov_snaps}, copy_io=False)
            for (l, h), items in ov_snaps.items():
                for u, val in items:
                    c.layers[l].ov[h, u, 0] = 0.0
                    c.layers[l].ov[h, u, 0, one_slot] = np.float32(val)
            if _ok(ok_fn, c, start_site=f"L{min_l} attn"):
                out = c
                _accept(ok_fn, out, start_site=f"L{min_l} attn")
            else:
                for (l, h), items in ov_snaps.items():
                    c = out.copy(layers={l}, copy_io=False)
                    for u, val in items:
                        c.layers[l].ov[h, u, 0] = 0.0
                        c.layers[l].ov[h, u, 0, one_slot] = np.float32(val)
                    if _ok(ok_fn, c, start_site=f"L{l} attn", edit_layer=l):
                        out = c
                        _accept(ok_fn, out, start_site=f"L{l} attn", edit_layer=l)

        # 4. Constant-gate MLP units -> 1-term one_slot
        mlp_snaps: dict[int, list[tuple[int, float]]] = {}
        for l, ly in enumerate(out.layers):
            if M == 0 or not ly.mlp.any():
                continue
            nr_m = _norm_resid(run, f"L{l} mlp")
            nr_one = float(nr_m[..., one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            cand_m = [
                u for u in range(M)
                if ly.mlp[u].any() and not _is_snapped_open_gate(ly.mlp[u, 0], one_slot, nr_one)
            ]
            if not cand_m:
                continue
            Wg_m = _to_like(ly.mlp[cand_m, 0], nr_m)
            gp = (nr_m @ Wg_m.T).reshape(-1, len(cand_m))
            mu_all = _np32(gp.mean(dim=0))
            sd_all = _np32(gp.std(dim=0))
            for idx, u in enumerate(cand_m):
                mu, sd = float(mu_all[idx]), float(sd_all[idx])
                if mu > 1.5 and sd < 0.03 * mu:
                    mlp_snaps.setdefault(l, []).append((u, mu / nr_one))
        if mlp_snaps:
            min_l = min(mlp_snaps)
            c = out.copy(layers=set(mlp_snaps), copy_io=False)
            for l, items in mlp_snaps.items():
                for u, val in items:
                    c.layers[l].mlp[u, 0] = 0.0
                    c.layers[l].mlp[u, 0, one_slot] = np.float32(val)
            if _ok(ok_fn, c, start_site=f"L{min_l} mlp"):
                out = c
                _accept(ok_fn, out, start_site=f"L{min_l} mlp")
            else:
                for l, items in mlp_snaps.items():
                    c = out.copy(layers={l}, copy_io=False)
                    for u, val in items:
                        c.layers[l].mlp[u, 0] = 0.0
                        c.layers[l].mlp[u, 0, one_slot] = np.float32(val)
                    if _ok(ok_fn, c, start_site=f"L{l} mlp", edit_layer=l):
                        out = c
                        _accept(ok_fn, out, start_site=f"L{l} mlp", edit_layer=l)

        # 5. Constant-Q channels on bTGA layers (`key`-only score factors) -> 1-term one_slot
        q_snaps: list[tuple[int, int, int, float]] = []
        for l, ly in enumerate(out.layers):
            if ly.mixer != "btga":
                continue
            H, D = ly.heads, ly.head_dim
            nr_a = _norm_resid(run, f"L{l} attn")
            at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
            nr_one = float(nr_a[:, at, one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            cand_q = [
                (h, u)
                for h in range(H)
                for u in range(D)
                if ly.q[h, u].any() and not _is_snapped_open_gate(ly.q[h, u], one_slot, nr_one)
            ]
            if not cand_q:
                continue
            Wq = _to_like(np.stack([ly.q[h, u] for h, u in cand_q], axis=0), nr_a)
            qp = (nr_a[:, at] @ Wq.T).reshape(-1, len(cand_q))
            mu_all = _np32(qp.mean(dim=0))
            sd_all = _np32(qp.std(dim=0))
            for idx, (h, u) in enumerate(cand_q):
                mu, sd = float(mu_all[idx]), float(sd_all[idx])
                if mu > 0.5 and sd < 0.03 * mu:
                    q_snaps.append((l, h, u, mu / nr_one))
        if q_snaps:
            ls = {l for l, _, _, _ in q_snaps}
            min_l = min(ls)
            c = out.copy(layers=ls, copy_io=False)
            for l, h, u, val in q_snaps:
                c.layers[l].q[h, u] = 0.0
                c.layers[l].q[h, u, one_slot] = np.float32(val)
            if _ok(ok_fn, c, start_site=f"L{min_l} attn"):
                out = c
                _accept(ok_fn, out, start_site=f"L{min_l} attn")

    # 6. bGDN control & depthwise conv snapping
    if any(ly.mixer == "bgdn" for ly in out.layers):
        run = _get_run(ok_fn, out, x)
        for l, ly in enumerate(out.layers):
            if ly.mixer != "bgdn":
                continue
            H, D = ly.heads, ly.head_dim
            site_a = f"L{l} attn"
            nr_a = _norm_resid(run, site_a)
            nr_one = float(nr_a[..., one_slot].mean().item()) if one_slot is not None else 0.0
            alpha_l = run.layers[l]["alpha"]
            beta_l = run.layers[l]["beta"]

            for h in range(H):
                if not _head_alive(ly, h):
                    continue
                # 6a. Constant alpha -> fold mean(raw_a) into dt_bias and zero a_read
                if ly.a_read[h].any() and float(alpha_l[:, :, h].std().item()) < 0.01:
                    raw_a_mu = float((nr_a @ _to_like(ly.a_read[h], nr_a)).mean().item())
                    c = out.copy(layers={l}, copy_io=False)
                    c.layers[l].a_read[h] = 0.0
                    c.layers[l].dt_bias[h] = np.float32(float(c.layers[l].dt_bias[h]) + raw_a_mu)
                    if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                        out = c
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]

                # 6b. Constant beta -> 0 (exact beta = 1) or 1-term one_slot
                if ly.b_read[h].any() and float(beta_l[:, :, h].std().item()) < 0.01:
                    b_mu = float(beta_l[:, :, h].mean().item())
                    snapped_b = False
                    if abs(b_mu - 1.0) < 0.05:
                        c = out.copy(layers={l}, copy_io=False)
                        c.layers[l].b_read[h] = 0.0
                        if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                            out = c
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]
                            snapped_b = True
                    if not snapped_b and one_slot is not None and abs(nr_one) >= 0.05:
                        if int(np.count_nonzero(ly.b_read[h])) > 1:
                            raw_b_mu = float((nr_a @ _to_like(ly.b_read[h], nr_a)).mean().item())
                            c = out.copy(layers={l}, copy_io=False)
                            c.layers[l].b_read[h] = 0.0
                            c.layers[l].b_read[h, one_slot] = np.float32(raw_b_mu / nr_one)
                            if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                                out = c
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                ly = out.layers[l]

            # 6c. Near-lag-0 depthwise conv snapping
            if out.conv_size > 1:
                c = out.copy(layers={l}, copy_io=False)
                c_ly = c.layers[l]
                n_csnap = 0
                for conv_arr in (c_ly.q_conv, c_ly.k_conv, c_ly.v_conv):
                    for h in range(H):
                        for u in range(D):
                            w = conv_arr[h, u]
                            if w[:-1].any() and abs(float(w[-1])) > 0.0:
                                if float(np.linalg.norm(w[:-1])) < 0.1 * abs(float(w[-1])):
                                    conv_arr[h, u, :-1] = 0.0
                                    n_csnap += 1
                if n_csnap > 0 and _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    ly = out.layers[l]

            # 6d. Constant pre-conv Q / K reads -> 1-term one_slot (keeps conv intact for NoPE ramps)
            if one_slot is not None and abs(nr_one) >= 0.05:
                for attr in ("q", "k"):
                    arr = getattr(ly, attr)
                    cand_u = [
                        (h, u)
                        for h in range(H) if _head_alive(ly, h)
                        for u in range(D)
                        if int(np.count_nonzero(arr[h, u])) > 1
                    ]
                    if not cand_u:
                        continue
                    W_u = _to_like(np.stack([arr[h, u] for h, u in cand_u], axis=0), nr_a)
                    lin_u = (nr_a @ W_u.T).reshape(-1, len(cand_u))
                    mu_all = _np32(lin_u.mean(dim=0))
                    sd_all = _np32(lin_u.std(dim=0))
                    snaps_u: list[tuple[int, int, float]] = []
                    for idx, (h, u) in enumerate(cand_u):
                        mu, sd = float(mu_all[idx]), float(sd_all[idx])
                        if abs(mu) > 0.2 and sd < 0.03 * abs(mu):
                            snaps_u.append((h, u, mu / nr_one))
                    if snaps_u:
                        c = out.copy(layers={l}, copy_io=False)
                        c_arr = getattr(c.layers[l], attr)
                        for h, u, val in snaps_u:
                            c_arr[h, u] = 0.0
                            c_arr[h, u, one_slot] = np.float32(val)
                        if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                            out = c
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]

    return lst if out is init_out else canonicalize_gauge(out, center_reads=False)


# --- Stage 3b: kurtosis-guarded SVD realignment of constant-open OV & MLP subsets ----------------

def _stage_realign_subsets(lst: Listing, x: torch.Tensor, ok_fn, *, allow_same_rank: bool = True) -> Listing:
    """Stage 3b: SVD-realign structurally constant-open (`one_slot`-snapped) bTGA OV subsets
    inside any head and constant-open MLP subsets inside any layer whenever kurtosis vs. Haar
    rotations confirms the subset's basis is unprivileged. Gated units (and bGDN OV units, whose
    value conv/SiLU and RMSNorm make their basis privileged) stay untouched."""
    init_out = out = lst
    run = _get_run(ok_fn, out, x)
    L, M, d = out.n_layers, out.mlp_dim, out.d
    one_slot = _constant_anchor_slot(run, d)
    if one_slot is None:
        return out

    # 1. Constant-open OV subsets within each bTGA head
    for l, ly in enumerate(out.layers):
        if ly.mixer != "btga":
            continue
        H, D = ly.heads, ly.head_dim
        site_a = f"L{l} attn"
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        nr_one = float(nr_a[:, at, one_slot].mean().item())
        if abs(nr_one) < 0.05:
            continue
        A_l = run.layers[l]["A"]
        for h in range(H):
            open_ov = [
                u for u in range(D)
                if ly.ov[h, u].any() and _is_snapped_open_gate(ly.ov[h, u, 0], one_slot, nr_one)
            ]
            if len(open_ov) <= 1:
                continue
            Wg = _to_like(ly.ov[h, open_ov, 0], nr_a)
            Wv = _to_like(ly.ov[h, open_ov, 1], nr_a)
            g_mean = _np32(torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(open_ov)).mean(0))
            o_open = torch.einsum("bij,bjk->bik", A_l[:, h], nr_a @ Wv.T).reshape(-1, len(open_ov))
            if not _basis_is_unprivileged(o_open):
                continue
            M_ov = (ly.ov[h, open_ov, 2].astype(np.float64) * g_mean[:, None]).T @ ly.ov[h, open_ov, 1].astype(np.float64)
            U, S, Vt = np.linalg.svd(M_ov, full_matrices=False)
            nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
            max_r = min(len(open_ov) if allow_same_rank else len(open_ov) - 1, nz_r)
            if max_r <= 0:
                continue
            gv = np.zeros(d, dtype=np.float32)
            gv[one_slot] = np.float32(6.0 / nr_one)
            g_eff = float(1.0 / (1.0 + math.exp(-6.0)))
            lo, hi, best_cand = 1, max_r, None
            while lo <= hi:
                mid = (lo + hi) // 2
                c = out.copy(layers={l}, copy_io=False)
                c_ly = c.layers[l]
                for u in open_ov:
                    c_ly.ov[h, u] = 0.0
                for r_i in range(mid):
                    dst = open_ov[r_i]
                    c_ly.ov[h, dst, 0] = gv
                    c_ly.ov[h, dst, 1] = Vt[r_i].astype(np.float32)
                    c_ly.ov[h, dst, 2] = (U[:, r_i] * (S[r_i] / g_eff)).astype(np.float32)
                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                    best_cand = c
                    hi = mid - 1
                else:
                    lo = mid + 1
            if best_cand is not None:
                out = best_cand
                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                ly = out.layers[l]

    # 2. Constant-open MLP subsets within every layer
    if M > 1:
        run = _get_run(ok_fn, out, x)
        for l, ly in enumerate(out.layers):
            if not ly.mlp.any():
                continue
            site_m = f"L{l} mlp"
            nr_m = _norm_resid(run, site_m)
            nr_one = float(nr_m[..., one_slot].mean().item())
            if abs(nr_one) < 0.05:
                continue
            open_mlp = [
                u for u in range(M)
                if ly.mlp[u].any() and _is_snapped_open_gate(ly.mlp[u, 0], one_slot, nr_one)
            ]
            if len(open_mlp) <= 1:
                continue
            Wg = _to_like(ly.mlp[open_mlp, 0], nr_m)
            Wu = _to_like(ly.mlp[open_mlp, 1], nr_m)
            a_mean = _np32(F.silu(nr_m @ Wg.T).reshape(-1, len(open_mlp)).mean(0))
            u_open = (nr_m @ Wu.T).reshape(-1, len(open_mlp))
            if not _basis_is_unprivileged(u_open):
                continue
            M_mlp = (ly.mlp[open_mlp, 2].astype(np.float64) * a_mean[:, None]).T @ ly.mlp[open_mlp, 1].astype(np.float64)
            U, S, Vt = np.linalg.svd(M_mlp, full_matrices=False)
            nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
            max_r = min(len(open_mlp) if allow_same_rank else len(open_mlp) - 1, nz_r)
            if max_r <= 0:
                continue
            gv = np.zeros(d, dtype=np.float32)
            gv[one_slot] = np.float32(6.0 / nr_one)
            a_eff = float(6.0 / (1.0 + math.exp(-6.0)))
            lo, hi, best_cand = 1, max_r, None
            while lo <= hi:
                mid = (lo + hi) // 2
                c = out.copy(layers={l}, copy_io=False)
                c_ly = c.layers[l]
                for u in open_mlp:
                    c_ly.mlp[u] = 0.0
                for r_i in range(mid):
                    dst = open_mlp[r_i]
                    c_ly.mlp[dst, 0] = gv
                    c_ly.mlp[dst, 1] = Vt[r_i].astype(np.float32)
                    c_ly.mlp[dst, 2] = (U[:, r_i] * (S[r_i] / a_eff)).astype(np.float32)
                if _ok(ok_fn, c, start_site=site_m, edit_layer=l):
                    best_cand = c
                    hi = mid - 1
                else:
                    lo = mid + 1
            if best_cand is not None:
                out = best_cand
                _accept(ok_fn, out, start_site=site_m, edit_layer=l)

    return lst if out is init_out else canonicalize_gauge(out, center_reads=False)


# --- Stage 3c: generalized twin-head merging on bTGA layers --------------------------------------

def _stage_merge_heads(lst: Listing, x: torch.Tensor, ok_fn, *, tv_tol: float = 0.06) -> Listing:
    """Stage 3c: Generalized merging of TV-matched bTGA twin heads `h1 = A U B`, `h2 = A U C`:
    1. Cross-head activation-space folding of overlapping units `A`.
    2. Behavioral-equivalence collapse of unmatched remainders `Y_C ~= alpha * Y_B`.
    3. SVD merging of snapped constant-open unprivileged sub-bundles `B_open + C_open`.
    4. Migration of remaining `C` units into free slots of `h1`, dropping `h2` when empty.
    """
    init_out = out = lst
    if not any(ly.mixer == "btga" for ly in out.layers):
        return out
    run = _get_run(ok_fn, out, x)
    L, d = out.n_layers, out.d
    one_slot = _constant_anchor_slot(run, d)

    def _head_ov_acts(cur: Listing, cur_run: Run, l: int, h: int, units: list[int]):
        ly_c = cur.layers[l]
        nr_a = _norm_resid(cur_run, f"L{l} attn")
        at = slice(-1, None) if (cur.readout == "last" and l == L - 1) else slice(None)
        A_h = cur_run.layers[l]["A"][:, h]
        Wg = _to_like(ly_c.ov[h, units, 0], nr_a)
        Wv = _to_like(ly_c.ov[h, units, 1], nr_a)
        g_acts = _np64(torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(units)))
        o_acts = _np64(torch.einsum("bij,bjk->bik", A_h, nr_a @ Wv.T).reshape(-1, len(units)))
        vs = ly_c.ov[h, units, 1].astype(np.float64)
        ws = ly_c.ov[h, units, 2].astype(np.float64)
        return g_acts, o_acts, vs, ws

    for l in range(L):
        if out.layers[l].mixer != "btga":
            continue
        H, D = out.layers[l].heads, out.layers[l].head_dim
        site_a = f"L{l} attn"
        run = _get_run(ok_fn, out, x)
        A_l = run.layers[l]["A"]
        nr_a = _norm_resid(run, site_a)
        at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
        nr_one = float(nr_a[:, at, one_slot].mean().item()) if one_slot is not None else 0.0

        alive = [h for h in range(H) if _head_alive(out.layers[l], h)]
        pairs = []
        for idx, h1 in enumerate(alive):
            for h2 in alive[idx + 1:]:
                tv = float(0.5 * (A_l[:, h1] - A_l[:, h2]).abs().sum(-1).mean().item())
                if tv < tv_tol:
                    pairs.append((tv, h1, h2))
        pairs.sort(key=lambda t: t[0])

        dead_h: set[int] = set()
        for _, h1, h2 in pairs:
            if h1 in dead_h or h2 in dead_h:
                continue
            ly = out.layers[l]
            a1 = [u for u in range(D) if ly.ov[h1, u].any()]
            a2 = [u for u in range(D) if ly.ov[h2, u].any()]
            if not a1 or not a2:
                continue

            # 1. Cross-head overlap folding (A)
            g1, o1, v1, w1 = _head_ov_acts(out, run, l, h1, a1)
            g2, o2, v2, w2 = _head_ov_acts(out, run, l, h2, a2)
            ov_pairs = []
            for i, u1 in enumerate(a1):
                for j, u2 in enumerate(a2):
                    res = _best_bilinear_merge_vectors(
                        g1[:, i], o1[:, i], v1[i], w1[i],
                        g2[:, j], o2[:, j], v2[j], w2[j],
                    )
                    if res is not None and res[0] < 0.35:
                        ov_pairs.append((res[0], u1, u2, res[2], res[3]))
            ov_pairs.sort(key=lambda t: t[0])
            matched1: set[int] = set()
            matched2: set[int] = set()
            for _, u1, u2, v_new, w_new in ov_pairs:
                if u1 in matched1 or u2 in matched2:
                    continue
                c = out.copy(layers={l}, copy_io=False)
                c_ly = c.layers[l]
                c_ly.ov[h1, u1, 1] = v_new.astype(np.float32)
                c_ly.ov[h1, u1, 2] = w_new.astype(np.float32)
                c_ly.ov[h2, u2] = 0.0
                if not _head_alive(c_ly, h2):
                    _zero_head(c_ly, h2)
                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    matched1.add(u1)
                    matched2.add(u2)

            if not _head_alive(out.layers[l], h2):
                dead_h.add(h2)
                continue

            # 2. Behavioral equivalence of unmatched remainders B (in h1) vs C (in h2)
            ly = out.layers[l]
            B_u = [u for u in range(D) if ly.ov[h1, u].any() and u not in matched1]
            C_u = [u for u in range(D) if ly.ov[h2, u].any()]
            if B_u and C_u:
                gb, ob, _, wb = _head_ov_acts(out, run, l, h1, B_u)
                gc, oc, _, wc = _head_ov_acts(out, run, l, h2, C_u)
                YB = (gb * ob) @ wb
                YC = (gc * oc) @ wc
                yb_sq = float(np.sum(YB * YB))
                yc_sq = float(np.sum(YC * YC))
                if yb_sq > 1e-20 and yc_sq > 1e-20:
                    alpha = float(np.sum(YC * YB) / yb_sq)
                    rel_err = math.sqrt(max(0.0, yc_sq - alpha * alpha * yb_sq) / yc_sq)
                    if rel_err < 0.30 and abs(alpha) > 1e-3:
                        if len(B_u) <= len(C_u):
                            c = out.copy(layers={l}, copy_io=False)
                            c_ly = c.layers[l]
                            for u in B_u:
                                c_ly.ov[h1, u, 2] = (c_ly.ov[h1, u, 2].astype(np.float64) * (1.0 + alpha)).astype(np.float32)
                            for u in C_u:
                                c_ly.ov[h2, u] = 0.0
                            if not _head_alive(c_ly, h2):
                                _zero_head(c_ly, h2)
                            if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                                out = c
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                if not _head_alive(out.layers[l], h2):
                                    dead_h.add(h2)
                                    continue
                        else:
                            free_plus_b = [u for u in range(D) if not ly.ov[h1, u].any()] + B_u
                            if len(C_u) <= len(free_plus_b):
                                c = out.copy(layers={l}, copy_io=False)
                                c_ly = c.layers[l]
                                for u in B_u:
                                    c_ly.ov[h1, u] = 0.0
                                for dst, src in zip(free_plus_b, C_u):
                                    c_ly.ov[h1, dst] = c_ly.ov[h2, src]
                                    c_ly.ov[h1, dst, 2] = (
                                        c_ly.ov[h1, dst, 2].astype(np.float64) * (1.0 + 1.0 / alpha)
                                    ).astype(np.float32)
                                    c_ly.ov[h2, src] = 0.0
                                if not _head_alive(c_ly, h2):
                                    _zero_head(c_ly, h2)
                                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                                    out = c
                                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                    if not _head_alive(out.layers[l], h2):
                                        dead_h.add(h2)
                                        continue

            # 3. SVD-merge structurally constant-open unprivileged sub-bundles B_open + C_open
            ly = out.layers[l]
            if one_slot is not None and abs(nr_one) >= 0.05:
                b_open = [u for u in range(D) if ly.ov[h1, u].any() and _is_snapped_open_gate(ly.ov[h1, u, 0], one_slot, nr_one)]
                c_open = [u for u in range(D) if ly.ov[h2, u].any() and _is_snapped_open_gate(ly.ov[h2, u, 0], one_slot, nr_one)]
                if c_open and len(b_open) + len(c_open) >= 2:
                    gbo, obo, vbo, wbo = (
                        _head_ov_acts(out, run, l, h1, b_open)
                        if b_open
                        else (np.zeros((1, 0)), np.zeros((1, 0)), np.zeros((0, d)), np.zeros((0, d)))
                    )
                    gco, oco, vco, wco = _head_ov_acts(out, run, l, h2, c_open)
                    o_comb = torch.as_tensor(np.concatenate([obo, oco], axis=1) if b_open else oco, dtype=torch.float64)
                    if _basis_is_unprivileged(o_comb):
                        M_comb = (wco * gco.mean(0)[:, None]).T @ vco
                        if b_open:
                            M_comb = M_comb + (wbo * gbo.mean(0)[:, None]).T @ vbo
                        U, S, Vt = np.linalg.svd(M_comb, full_matrices=False)
                        free1 = [u for u in range(D) if not ly.ov[h1, u].any()]
                        avail = b_open + free1
                        nz_r = int((S > S[0] * 1e-6).sum()) if S[0] > 0 else 0
                        max_r = min(len(avail), nz_r)
                        if max_r > 0:
                            gv = np.zeros(d, dtype=np.float32)
                            gv[one_slot] = np.float32(6.0 / nr_one)
                            g_eff = float(1.0 / (1.0 + math.exp(-6.0)))
                            lo, hi, best_cand = 1, max_r, None
                            while lo <= hi:
                                mid = (lo + hi) // 2
                                c = out.copy(layers={l}, copy_io=False)
                                c_ly = c.layers[l]
                                for u in b_open:
                                    c_ly.ov[h1, u] = 0.0
                                for u in c_open:
                                    c_ly.ov[h2, u] = 0.0
                                for r_i in range(mid):
                                    dst = avail[r_i]
                                    c_ly.ov[h1, dst, 0] = gv
                                    c_ly.ov[h1, dst, 1] = Vt[r_i].astype(np.float32)
                                    c_ly.ov[h1, dst, 2] = (U[:, r_i] * (S[r_i] / g_eff)).astype(np.float32)
                                if not _head_alive(c_ly, h2):
                                    _zero_head(c_ly, h2)
                                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                                    best_cand = c
                                    hi = mid - 1
                                else:
                                    lo = mid + 1
                            if best_cand is not None:
                                out = best_cand
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                if not _head_alive(out.layers[l], h2):
                                    dead_h.add(h2)
                                    continue

            # 4. Migrate any remaining units in h2 into free slots of h1
            ly = out.layers[l]
            free1 = [u for u in range(D) if not ly.ov[h1, u].any()]
            rem2 = [u for u in range(D) if ly.ov[h2, u].any()]
            if rem2 and len(rem2) <= len(free1):
                c = out.copy(layers={l}, copy_io=False)
                c_ly = c.layers[l]
                for dc, sc in zip(free1, rem2):
                    c_ly.ov[h1, dc] = c_ly.ov[h2, sc]
                _zero_head(c_ly, h2)
                if _ok(ok_fn, c, start_site=site_a, edit_layer=l):
                    out = c
                    _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                    dead_h.add(h2)

    return lst if out is init_out else canonicalize_gauge(out, center_reads=False)


# --- Stage 3d: activation-space functional unit merging (OV, separate K & Q via B_h, MLP) --------

def _stage_merge_units(lst: Listing, x: torch.Tensor, ok_fn) -> Listing:
    """Stage 3d: Activation-space functional merging of:
    - within-head bTGA OV pairs,
    - within-head bTGA K pairs (folding column `B_h[:, j2]` into `B_h[:, j1]`),
    - within-head bTGA Q pairs (folding row `gamma[i2] * B_h[i2, :]` into `gamma[i1] * B_h[i1, :]`),
    - within-layer MLP pairs (all architectures).
    """
    init_out = out = lst
    L, M = out.n_layers, out.mlp_dim

    for l in range(L):
        ly = out.layers[l]
        H, D = ly.heads, ly.head_dim

        if ly.mixer == "btga":
            site_a = f"L{l} attn"
            run = _get_run(ok_fn, out, x)
            nr_a = _norm_resid(run, site_a)
            at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)
            A_l = run.layers[l]["A"]

            # 1. OV unit merging within each bTGA head
            for h in range(H):
                act = [u for u in range(D) if ly.ov[h, u].any()]
                if len(act) <= 1:
                    continue
                Wg = _to_like(ly.ov[h, act, 0], nr_a)
                Wv = _to_like(ly.ov[h, act, 1], nr_a)
                g_acts = torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(act))
                v_acts = torch.einsum("bij,bjk->bik", A_l[:, h], nr_a @ Wv.T).reshape(-1, len(act))
                vs = ly.ov[h, act, 1].astype(np.float64)
                ws = ly.ov[h, act, 2].astype(np.float64)

                cands = _find_bilinear_pair_merges(g_acts, v_acts, vs, ws, act, max_err=0.35)
                disjoint: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
                touched: set[int] = set()
                for item in cands:
                    _, c1, c2, _, _ = item
                    if c1 not in touched and c2 not in touched:
                        disjoint.append(item)
                        touched.add(c1)
                        touched.add(c2)
                if len(disjoint) <= 16:
                    for _, c1, c2, v_new, w_new in disjoint:
                        cand = out.copy(layers={l}, copy_io=False)
                        cand.layers[l].ov[h, c1, 1] = v_new.astype(np.float32)
                        cand.layers[l].ov[h, c1, 2] = w_new.astype(np.float32)
                        cand.layers[l].ov[h, c2] = 0.0
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            out = cand
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]
                else:
                    lo_o, hi_o, best_o = 1, len(disjoint), None
                    while lo_o <= hi_o:
                        mid_o = (lo_o + hi_o) // 2
                        cand = out.copy(layers={l}, copy_io=False)
                        for _, c1, c2, v_new, w_new in disjoint[:mid_o]:
                            cand.layers[l].ov[h, c1, 1] = v_new.astype(np.float32)
                            cand.layers[l].ov[h, c1, 2] = w_new.astype(np.float32)
                            cand.layers[l].ov[h, c2] = 0.0
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            best_o = cand
                            lo_o = mid_o + 1
                        else:
                            hi_o = mid_o - 1
                    if best_o is not None:
                        out = best_o
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]

            # 2a. Separate K neuron merging within each bTGA head (folding into B_h columns)
            for h in range(H):
                act_k = [u for u in range(D) if ly.k[h, u].any()]
                if len(act_k) <= 1:
                    continue
                Wk = _to_like(ly.k[h, act_k], nr_a)
                ks = F.silu(nr_a @ Wk.T).reshape(-1, len(act_k))

                k_cands = _find_linear_pair_merges(ks, act_k, max_err=0.25)
                touched_k: set[int] = set()
                for _, j1, j2, bk in k_cands:
                    if j1 in touched_k or j2 in touched_k:
                        continue
                    accepted = False
                    c_norm = out.copy(layers={l}, copy_io=False)
                    c_ly = c_norm.layers[l]
                    sk = math.sqrt(1.0 + bk * bk)
                    c_ly.k[h, j1] = (c_ly.k[h, j1].astype(np.float64) * sk).astype(np.float32)
                    for qi in range(D):
                        if c_ly.q[h, qi].any():
                            c_ly.B[h, qi, j1] = np.float32((float(c_ly.B[h, qi, j1]) + bk * float(c_ly.B[h, qi, j2])) / sk)
                            c_ly.B[h, qi, j2] = 0.0
                    c_ly.k[h, j2] = 0.0
                    _cleanup_dead_kq(c_ly, h)
                    if _ok(ok_fn, c_norm, start_site=site_a, edit_layer=l):
                        out = c_norm
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]
                        touched_k.add(j1)
                        touched_k.add(j2)
                        accepted = True
                    if not accepted:
                        base = out.copy(layers={l}, copy_io=False)
                        b_ly = base.layers[l]
                        for qi in range(D):
                            if b_ly.q[h, qi].any():
                                b_ly.B[h, qi, j1] = np.float32(float(b_ly.B[h, qi, j1]) + bk * float(b_ly.B[h, qi, j2]))
                        keep_k = [u for u in range(D) if b_ly.k[h, u].any() and u != j2]
                        for comp in (True, False):
                            cand = _prune_k_head(base, run, l, h, keep_k, compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                out = cand
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                ly = out.layers[l]
                                touched_k.add(j1)
                                touched_k.add(j2)
                                accepted = True
                                break

            # 2b. Separate Q neuron merging within each bTGA head (folding into B_h rows)
            for h in range(H):
                act_q = [u for u in range(D) if ly.q[h, u].any()]
                if len(act_q) <= 1:
                    continue
                Wq = _to_like(ly.q[h, act_q], nr_a)
                qs = F.silu(nr_a[:, at] @ Wq.T).reshape(-1, len(act_q))

                q_cands = _find_linear_pair_merges(qs, act_q, max_err=0.25)
                touched_q: set[int] = set()
                for _, i1, i2, aq in q_cands:
                    if i1 in touched_q or i2 in touched_q:
                        continue
                    accepted = False
                    c_norm = out.copy(layers={l}, copy_io=False)
                    c_ly = c_norm.layers[l]
                    sq = math.sqrt(1.0 + aq * aq)
                    row_comb = (
                        float(c_ly.gamma[h, i1]) * c_ly.B[h, i1].astype(np.float64)
                        + aq * float(c_ly.gamma[h, i2]) * c_ly.B[h, i2].astype(np.float64)
                    )
                    c_ly.q[h, i1] = (c_ly.q[h, i1].astype(np.float64) * sq).astype(np.float32)
                    c_ly.B[h, i1] = row_comb.astype(np.float32)
                    c_ly.gamma[h, i1] = np.float32(1.0 / sq)
                    _zero_q_unit(c_ly, h, i2)
                    _cleanup_dead_kq(c_ly, h)
                    if _ok(ok_fn, c_norm, start_site=site_a, edit_layer=l):
                        out = c_norm
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]
                        touched_q.add(i1)
                        touched_q.add(i2)
                        accepted = True
                    if not accepted:
                        base = out.copy(layers={l}, copy_io=False)
                        b_ly = base.layers[l]
                        row_comb = (
                            float(b_ly.gamma[h, i1]) * b_ly.B[h, i1].astype(np.float64)
                            + aq * float(b_ly.gamma[h, i2]) * b_ly.B[h, i2].astype(np.float64)
                        )
                        b_ly.B[h, i1] = row_comb.astype(np.float32)
                        b_ly.gamma[h, i1] = np.float32(1.0)
                        keep_q = [u for u in range(D) if b_ly.q[h, u].any() and u != i2]
                        for comp in (True, False):
                            cand = _prune_q_head(base, run, l, h, keep_q, compensate=comp, nr_a=nr_a)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                out = cand
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                ly = out.layers[l]
                                touched_q.add(i1)
                                touched_q.add(i2)
                                accepted = True
                                break
        else:  # bgdn: Q merging into B_h rows + shared-write OV merging
            site_a = f"L{l} attn"
            run = _get_run(ok_fn, out, x)
            nr_a = _norm_resid(run, site_a)
            at = slice(-1, None) if (out.readout == "last" and l == L - 1) else slice(None)

            # 1. bGDN Q neuron merging within each head (folding into B_h rows)
            for h in range(H):
                if not _head_alive(ly, h):
                    continue
                act_q = [u for u in range(D) if ly.q[h, u].any() and ly.q_conv[h, u].any()]
                if len(act_q) <= 1:
                    continue
                Wq = _to_like(ly.q[h, act_q], nr_a)
                qc = _to_like(ly.q_conv[h, act_q], nr_a)
                q_pre = _causal_depthwise_conv(nr_a @ Wq.T, qc)[:, at]
                qs = F.silu(q_pre).reshape(-1, len(act_q))

                q_cands = _find_linear_pair_merges(qs, act_q, max_err=0.25)
                touched_q: set[int] = set()
                for _, i1, i2, aq in q_cands:
                    if i1 in touched_q or i2 in touched_q:
                        continue
                    # Try norm-preserving merge first (keeps head L2Norm denominator unchanged),
                    # then direct fold (since RMSNorm_D cancels uniform scale on q_routed).
                    accepted = False
                    sq = math.sqrt(1.0 + aq * aq)
                    for scale_q in (sq, 1.0):
                        cand = out.copy(layers={l}, copy_io=False)
                        c_ly = cand.layers[l]
                        row_comb = (
                            c_ly.B[h, i1].astype(np.float64)
                            + aq * c_ly.B[h, i2].astype(np.float64)
                        ) / scale_q
                        if scale_q != 1.0:
                            c_ly.q_conv[h, i1] = (c_ly.q_conv[h, i1].astype(np.float64) * scale_q).astype(np.float32)
                        c_ly.B[h, i1] = row_comb.astype(np.float32)
                        _zero_q_unit(c_ly, h, i2)
                        _cleanup_dead_kq(c_ly, h)
                        if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                            out = cand
                            _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                            ly = out.layers[l]
                            touched_q.add(i1)
                            touched_q.add(i2)
                            accepted = True
                            break

            # 2. bGDN OV unit merging (shared-write mode with RMSNorm_D write compensation)
            run = _get_run(ok_fn, out, x)
            nr_a = _norm_resid(run, site_a)
            o_l = run.layers[l]["o"]
            for h in range(H):
                if not _head_alive(ly, h):
                    continue
                act = [u for u in range(D) if ly.ov[h, u, 2].any()]
                if len(act) <= 1:
                    continue
                Wg = _to_like(ly.ov[h, act, 0], nr_a)
                g_acts = torch.sigmoid(nr_a[:, at] @ Wg.T).reshape(-1, len(act))
                o_acts = o_l[:, :, h, act].reshape(-1, len(act))
                ws = ly.ov[h, act, 2].astype(np.float64)

                cands = _find_shared_write_merges(g_acts, o_acts, ws, act, max_err=0.35)
                disjoint_o: list[tuple[float, int, int, np.ndarray]] = []
                touched_o: set[int] = set()
                for item in cands:
                    _, c1, c2, _ = item
                    if c1 not in touched_o and c2 not in touched_o:
                        disjoint_o.append(item)
                        touched_o.add(c1)
                        touched_o.add(c2)
                if len(disjoint_o) <= 16:
                    for _, c1, c2, w_new in disjoint_o:
                        keep_ov = {
                            (hh, uu) for hh in range(H) for uu in range(D)
                            if (hh != h or uu != c2)
                            and (ly.ov[hh, uu].any() or ly.v_conv[hh, uu].any())
                        }
                        base_m = out.copy(layers={l}, copy_io=False)
                        base_m.layers[l].ov[h, c1, 2] = w_new.astype(np.float32)
                        for comp in (True, False):
                            cand = _prune_bgdn_ov_layer(base_m, run, l, keep_ov, compensate=comp)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                out = cand
                                _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                                ly = out.layers[l]
                                break
                else:
                    lo_o, hi_o, best_o = 1, len(disjoint_o), None
                    while lo_o <= hi_o:
                        mid_o = (lo_o + hi_o) // 2
                        drop_c2 = {c2 for _, _, c2, _ in disjoint_o[:mid_o]}
                        keep_ov = {
                            (hh, uu) for hh in range(H) for uu in range(D)
                            if (hh != h or uu not in drop_c2)
                            and (ly.ov[hh, uu].any() or ly.v_conv[hh, uu].any())
                        }
                        base_m = out.copy(layers={l}, copy_io=False)
                        for _, c1, _, w_new in disjoint_o[:mid_o]:
                            base_m.layers[l].ov[h, c1, 2] = w_new.astype(np.float32)
                        accepted_o = None
                        for comp in (True, False):
                            cand = _prune_bgdn_ov_layer(base_m, run, l, keep_ov, compensate=comp)
                            if _ok(ok_fn, cand, start_site=site_a, edit_layer=l):
                                accepted_o = cand
                                break
                        if accepted_o is not None:
                            best_o = accepted_o
                            lo_o = mid_o + 1
                        else:
                            hi_o = mid_o - 1
                    if best_o is not None:
                        out = best_o
                        _accept(ok_fn, out, start_site=site_a, edit_layer=l)
                        ly = out.layers[l]

        # 3. MLP unit merging within layer l (all architectures)
        ly = out.layers[l]
        if M > 1 and ly.mlp.any():
            act_m = [u for u in range(M) if ly.mlp[u].any()]
            if len(act_m) > 1:
                site_m = f"L{l} mlp"
                run = _get_run(ok_fn, out, x, resid_site=site_m)
                nr_m = _norm_resid(run, site_m)
                Wg_m = _to_like(ly.mlp[act_m, 0], nr_m)
                Wu_m = _to_like(ly.mlp[act_m, 1], nr_m)
                g_acts = F.silu(nr_m @ Wg_m.T).reshape(-1, len(act_m))
                u_acts = (nr_m @ Wu_m.T).reshape(-1, len(act_m))
                us = ly.mlp[act_m, 1].astype(np.float64)
                ws = ly.mlp[act_m, 2].astype(np.float64)

                m_cands = _find_bilinear_pair_merges(g_acts, u_acts, us, ws, act_m, max_err=0.35)
                disjoint_m: list[tuple[float, int, int, np.ndarray, np.ndarray]] = []
                touched_m: set[int] = set()
                for item in m_cands:
                    _, c1, c2, _, _ = item
                    if c1 not in touched_m and c2 not in touched_m:
                        disjoint_m.append(item)
                        touched_m.add(c1)
                        touched_m.add(c2)
                if len(disjoint_m) <= 16:
                    for _, c1, c2, u_new, w_new in disjoint_m:
                        cand = out.copy(layers={l}, copy_io=False)
                        cand.layers[l].mlp[c1, 1] = u_new.astype(np.float32)
                        cand.layers[l].mlp[c1, 2] = w_new.astype(np.float32)
                        cand.layers[l].mlp[c2] = 0.0
                        if _ok(ok_fn, cand, start_site=site_m, edit_layer=l):
                            out = cand
                            _accept(ok_fn, out, start_site=site_m, edit_layer=l)
                else:
                    lo_m, hi_m, best_m = 1, len(disjoint_m), None
                    while lo_m <= hi_m:
                        mid_m = (lo_m + hi_m) // 2
                        cand = out.copy(layers={l}, copy_io=False)
                        for _, c1, c2, u_new, w_new in disjoint_m[:mid_m]:
                            cand.layers[l].mlp[c1, 1] = u_new.astype(np.float32)
                            cand.layers[l].mlp[c1, 2] = w_new.astype(np.float32)
                            cand.layers[l].mlp[c2] = 0.0
                        if _ok(ok_fn, cand, start_site=site_m, edit_layer=l):
                            best_m = cand
                            lo_m = mid_m + 1
                        else:
                            hi_m = mid_m - 1
                    if best_m is not None:
                        out = best_m
                        _accept(ok_fn, out, start_site=site_m, edit_layer=l)

    return lst if out is init_out else canonicalize_gauge(out, center_reads=False)


# --- Stage 4a / 4b / 5: reframe & drop slots, sparsify & compact, round --------------------------

def _zero_slots(lst: Listing, dead: np.ndarray) -> None:
    """Zero residual coordinates `dead` across every embedding, read, and write vector."""
    lst.embed[..., dead] = 0.0
    if lst.pos_embed:
        lst.pos[..., dead] = 0.0
    if lst.val_bias is not None:
        lst.val_bias[..., dead] = 0.0
    lst.reads[..., dead] = 0.0
    if lst.readout_router is not None:
        lst.readout_router[0][..., dead] = 0.0
    for ly in lst.layers:
        ly.q[..., dead] = 0.0
        ly.k[..., dead] = 0.0
        ly.ov[..., dead] = 0.0
        ly.mlp[..., dead] = 0.0
        if ly.attn_router is not None:
            ly.attn_router[0][..., dead] = 0.0
        if ly.mlp_router is not None:
            ly.mlp_router[0][..., dead] = 0.0
        if ly.mixer == "bgdn":
            ly.a_read[..., dead] = 0.0
            ly.b_read[..., dead] = 0.0


def _stage_reframe_slots(
    lst: Listing,
    x: torch.Tensor,
    ok_fn,
    *,
    force_reframe: bool = True,
    scores: dict[str, np.ndarray] | None = None,
    probe_last: bool = False,
) -> Listing:
    """Stage 4a: RelP-weighted canonical re-framing of the active circuit + dead-slot elimination."""
    out = lst
    d = out.d
    cur_slots = listing_stats(out)["slots"]
    if not force_reframe and cur_slots <= 1:
        return out
    ev = ok_fn.ev if isinstance(ok_fn, _BoundOk) else None
    run = _get_run(ok_fn, out, x)
    dev = ev.device if ev is not None else x.device
    dt = ev.dtype if ev is not None else None
    x_eval = ev.x if ev is not None else x

    Q, W_rot, R_rot = frame.canonical_frame_with_mats(
        out, x_eval, run=run, scores=scores, dtype=dt, device=dev,
    )
    if not W_rot and not R_rot:
        return out
    cand = canonicalize_gauge(asm.reframe(out, Q))
    slot_imp = np.zeros(d)
    for mat in (*W_rot.values(), *R_rot.values()):
        slot_imp += np.diag(mat)
    s_order = np.argsort(-slot_imp)
    lo, hi, best_s, best_cand = 1, d, d, cand

    if ev is not None:
        # Prepare reframed listing ONCE on device and test dead-slot masks with zero re-uploads.
        prep_cand = prepare_listing(cand, device=dev, dtype=ev.dtype, logits_only=True)
        frac_s = ok_fn.frac

        def _check_slots(mid_k: int) -> bool:
            mask_np = np.zeros(d, dtype=np.float32)
            mask_np[s_order[:mid_k]] = 1.0
            mask_t = torch.as_tensor(mask_np, dtype=ev.dtype, device=dev)
            return ev.check_with_slot_mask(cand, prep_cand, mask_t, frac=frac_s)

        if probe_last and not force_reframe and cur_slots > 1:
            mid = cur_slots - 1
            if _check_slots(mid):
                best_s = mid
                hi = mid - 1
            else:
                return out
        while lo <= hi:
            mid = (lo + hi) // 2
            if _check_slots(mid):
                best_s = mid
                hi = mid - 1
            else:
                lo = mid + 1
        if not force_reframe and best_s >= cur_slots:
            return out
        if best_s < d:
            best_cand = cand.copy()
            _zero_slots(best_cand, s_order[best_s:])
        if best_cand is not out:
            ev.set_current(best_cand)
        return best_cand

    if probe_last and not force_reframe and cur_slots > 1:
        mid = cur_slots - 1
        c = cand.copy()
        _zero_slots(c, s_order[mid:])
        if _ok(ok_fn, c):
            best_s = mid
            best_cand = c
            hi = mid - 1
        else:
            return out
    while lo <= hi:
        mid = (lo + hi) // 2
        dead = s_order[mid:]
        c = cand.copy()
        _zero_slots(c, dead)
        if _ok(ok_fn, c):
            best_s = mid
            best_cand = c
            hi = mid - 1
        else:
            lo = mid + 1
    if not force_reframe and best_s >= cur_slots:
        return out
    if best_cand is not out:
        _accept(ok_fn, best_cand)
    return best_cand


def _compact_units(lst: Listing) -> Listing:
    """Exact gauge symmetry: permute live heads, K neurons (and `B_h` columns), Q neurons (and
    `B_h` rows & `gamma`), OV units (and `v_conv`), and MLP units to contiguous indices 0, 1, ..."""
    out = lst.copy()
    M = out.mlp_dim

    for ly in out.layers:
        H, D = ly.heads, ly.head_dim
        eye_D = np.eye(D, dtype=np.float32)
        # 1. Compact live heads
        live_h = np.flatnonzero(ly.ov[:, :, 2].any(axis=(1, 2))).tolist()
        nh_live = len(live_h)
        if nh_live and live_h != list(range(nh_live)):
            q_n = np.zeros_like(ly.q)
            k_n = np.zeros_like(ly.k)
            B_n = np.broadcast_to(eye_D, ly.B.shape).copy()
            ov_n = np.zeros_like(ly.ov)
            q_n[:nh_live] = ly.q[live_h]
            k_n[:nh_live] = ly.k[live_h]
            B_n[:nh_live] = ly.B[live_h]
            ov_n[:nh_live] = ly.ov[live_h]
            ly.q, ly.k, ly.B, ly.ov = q_n, k_n, B_n, ov_n
            if ly.mixer == "btga":
                gm_n = np.ones_like(ly.gamma)
                gm_n[:nh_live] = ly.gamma[live_h]
                ly.gamma = gm_n
            else:
                for attr in ("q_conv", "k_conv", "v_conv", "a_read", "b_read", "A_log", "dt_bias"):
                    arr = getattr(ly, attr)
                    arr_n = np.zeros_like(arr)
                    arr_n[:nh_live] = arr[live_h]
                    setattr(ly, attr, arr_n)

        # 2. Compact K, Q (jointly permuting B_h columns and rows), and OV within each head
        k_any_h = ly.k.any(axis=-1)
        q_any_h = ly.q.any(axis=-1)
        ov_any_h = ly.ov.any(axis=(-2, -1))
        if ly.mixer == "bgdn":
            ov_any_h = ov_any_h | ly.v_conv.any(axis=-1)

        for h in range(H):
            keep_k = np.flatnonzero(k_any_h[h])
            keep_q = np.flatnonzero(q_any_h[h])
            nk, nq = len(keep_k), len(keep_q)

            k_n = np.zeros_like(ly.k[h])
            if nk:
                k_n[:nk] = ly.k[h, keep_k]
            ly.k[h] = k_n

            q_n = np.zeros_like(ly.q[h])
            if nq:
                q_n[:nq] = ly.q[h, keep_q]
            ly.q[h] = q_n

            B_n = eye_D.copy()
            if nq:
                B_n[:nq] = 0.0
                if nk:
                    B_n[:nq, :nk] = ly.B[h][np.ix_(keep_q, keep_k)]
            ly.B[h] = B_n

            if ly.mixer == "btga":
                g_n = np.ones_like(ly.gamma[h])
                if nq:
                    g_n[:nq] = ly.gamma[h, keep_q]
                ly.gamma[h] = g_n
            else:
                kc_n = np.zeros_like(ly.k_conv[h])
                if nk:
                    kc_n[:nk] = ly.k_conv[h, keep_k]
                ly.k_conv[h] = kc_n
                qc_n = np.zeros_like(ly.q_conv[h])
                if nq:
                    qc_n[:nq] = ly.q_conv[h, keep_q]
                ly.q_conv[h] = qc_n

            keep_o = np.flatnonzero(ov_any_h[h])
            no = len(keep_o)
            o_n = np.zeros_like(ly.ov[h])
            if no:
                o_n[:no] = ly.ov[h, keep_o]
            ly.ov[h] = o_n
            if ly.mixer == "bgdn":
                vc_n = np.zeros_like(ly.v_conv[h])
                if no:
                    vc_n[:no] = ly.v_conv[h, keep_o]
                ly.v_conv[h] = vc_n

        # 3. Compact live MLP units
        if M > 0:
            keep_m = np.flatnonzero(ly.mlp.any(axis=(-2, -1)))
            nm = len(keep_m)
            m_n = np.zeros_like(ly.mlp)
            if nm:
                m_n[:nm] = ly.mlp[keep_m]
            ly.mlp = m_n

    return out


def _stage_sparsify_compact(lst: Listing, ok_fn) -> Listing:
    """Stage 4b: Relative weight sparsification (vectors, live `B_h` rows, bGDN convs) + exact
    contiguous unit/head compaction."""
    def _thresh_arr(arr: np.ndarray, w_tol: float) -> None:
        nrm = np.linalg.norm(arr, axis=-1, keepdims=True)
        arr[np.abs(arr) < w_tol * nrm] = 0.0

    def _thresh(base: Listing, w_tol: float) -> Listing:
        c = base.copy()
        _thresh_arr(c.embed, w_tol)
        if c.pos_embed:
            _thresh_arr(c.pos, w_tol)
        if c.val_bias is not None:
            _thresh_arr(c.val_bias, w_tol)
        _thresh_arr(c.reads, w_tol)
        for ly in c.layers:
            _thresh_arr(ly.q, w_tol)
            _thresh_arr(ly.k, w_tol)
            _thresh_arr(ly.ov, w_tol)
            if c.mlp_dim > 0:
                _thresh_arr(ly.mlp, w_tol)
            for h in range(ly.heads):
                live_q = [i for i in range(ly.head_dim) if ly.q[h, i].any()]
                if not live_q:
                    continue
                if ly.mixer == "btga":
                    for i in live_q:
                        _thresh_arr(ly.B[h, i], w_tol)
                else:
                    # bGDN has no per-row gamma, so threshold live B_h rows against head max row norm
                    max_rn = max(float(np.linalg.norm(ly.B[h, i])) for i in live_q)
                    if max_rn > 0.0:
                        thr = w_tol * max_rn
                        for i in live_q:
                            row = ly.B[h, i]
                            row[np.abs(row) < thr] = 0.0
            if ly.mixer == "bgdn":
                _thresh_arr(ly.a_read, w_tol)
                _thresh_arr(ly.b_read, w_tol)
                _thresh_arr(ly.q_conv, w_tol)
                _thresh_arr(ly.k_conv, w_tol)
                _thresh_arr(ly.v_conv, w_tol)
        return c

    lo_w, hi_w, best_w = 0.0, 0.35, lst
    for _ in range(7):
        mid_w = 0.5 * (lo_w + hi_w)
        cand = _thresh(lst, mid_w)
        if _ok(ok_fn, cand):
            best_w = cand
            lo_w = mid_w
        else:
            hi_w = mid_w
    if best_w is not lst:
        best_w = canonicalize_gauge(best_w, center_reads=False)
    return _compact_units(best_w)


def _round_sig(arr: np.ndarray, sig: int) -> np.ndarray:
    out = arr.astype(np.float64).copy()
    nz = out != 0
    if not nz.any():
        return arr.copy()
    vals = out[nz]
    mag = np.floor(np.log10(np.abs(vals)))
    scale = 10.0 ** (sig - 1 - mag)
    out[nz] = np.round(vals * scale) / scale
    return out.astype(np.float32)


def _round_listing(lst: Listing, sf: int) -> Listing:
    c = lst.copy()
    c.embed = _round_sig(c.embed, sf)
    if c.pos_embed:
        c.pos = _round_sig(c.pos, sf)
    if c.val_bias is not None:
        c.val_bias = _round_sig(c.val_bias, sf)
    c.reads = _round_sig(c.reads, sf)
    for ly in c.layers:
        ly.q = _round_sig(ly.q, sf)
        ly.k = _round_sig(ly.k, sf)
        ly.B = _round_sig(ly.B, sf)
        ly.ov = _round_sig(ly.ov, sf)
        ly.mlp = _round_sig(ly.mlp, sf)
        if ly.mixer == "btga":
            ly.gamma = _round_sig(ly.gamma, sf)
        else:
            ly.q_conv = _round_sig(ly.q_conv, sf)
            ly.k_conv = _round_sig(ly.k_conv, sf)
            ly.v_conv = _round_sig(ly.v_conv, sf)
            ly.a_read = _round_sig(ly.a_read, sf)
            ly.b_read = _round_sig(ly.b_read, sf)
            ly.A_log = _round_sig(ly.A_log, sf)
            ly.dt_bias = _round_sig(ly.dt_bias, sf)
    return c


# --- Public entry points -------------------------------------------------------------------------

def simplify(
    lst: Listing,
    x: torch.Tensor,
    *,
    keep: float | None = 0.985,
    max_kl: float | None = 0.05,
    max_tail_kl: float | None = 0.25,
    scalar: bool = False,
    sigfigs: int | None = 2,
    tv_tol: float = 0.06,
    max_rounds: int = 3,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> Simplified:
    """Mechanistically simplify a bTGA, Hybrid, or bGDN etaoin listing to a sparse canonical form.

    Fidelity guards (all active constraints must hold against the ORIGINAL listing on `x`):
    - `keep`: minimum argmax agreement (or `1 - RMSE/sd` when `scalar=True`). Pass `keep=None`
      for probabilistic/LM models where KL divergence alone should govern fidelity.
    - `max_kl`: maximum mean `KL(p_ref || p_new)` in nats (ignored when `scalar=True` or `None`).
    - `max_tail_kl`: maximum worst-1% mean KL (`CVaR_99`) in nats (ignored when `scalar=True` or
      `None`). Protects rare (`<= 1%`) conditional branches and low-frequency edge cases.
    - `dtype`/`device`: compute backend for candidate evaluation & RelP (defaults to `float32` on
      `x.device`; pass `device="auto"`/`"mps"`/`"cuda"` for GPU acceleration).
    """
    dev, dt = _resolve_device_dtype(lst, x, device, dtype)
    ev = _FastEval(
        lst,
        x,
        keep=keep,
        max_kl=max_kl,
        max_tail_kl=max_tail_kl,
        scalar=scalar,
        device=dev,
        dtype=dt,
    )
    raw_stats = listing_stats(lst)
    stages: list[dict] = []

    def record(name: str, cur: Listing) -> dict[str, int]:
        ag, mkl, tkl = ev.current_metrics(cur)
        st = listing_stats(cur)
        row = {"stage": name, "agree": ag, **st}
        if mkl is not None:
            row["kl"] = mkl
            row["tail_kl"] = tkl
        stages.append(row)
        return st

    # Stage 0: Exact gauge canonicalization (0-loss)
    out = canonicalize_gauge(lst)
    ev.cur_lst = out
    ev.cur_prep = None
    # Canonicalization preserves logits exactly; keep cur_metrics/cur_logits without re-running.
    record("0_canonicalize", out)

    # Iterative simplification loop until (units, b_nnz, slots, nnz) converges
    rounds_run = 0
    for rnd in range(max(1, max_rounds)):
        rounds_run = rnd + 1
        before = listing_stats(out)
        key_before = (before["units"], before["b_nnz"], before["slots"], before["nnz"])

        f_coarse = 0.02 if rnd == 0 else 0.95
        f_mid = 0.8 if rnd == 0 else 0.95
        f_late = 0.95
        tag = f"r{rnd + 1}"

        step_kl_cap = (0.01 * max_kl) if (rnd == 0 and max_kl is not None and not scalar) else None
        coarse_min_agree = (ev.current_metrics(out)[0] - 0.005) if (rnd == 0 and not scalar) else ((ev.current_metrics(out)[0] - 0.05) if not scalar else None)
        ok_coarse = ev.bind(f_coarse, max_step_kl=step_kl_cap, min_agree=coarse_min_agree)
        ok_mid = ev.bind(f_mid)
        ok_late = ev.bind(f_late)

        # Stage 1: RelP attribution
        scores = relp_attribution(out, ev.x, scalar=scalar, dtype=dt, device=dev)
        scores_key = key_before

        # Stage 2a: Coarse drop (pos -> sublayers -> uniform bTGA heads -> dead heads)
        out = _stage_coarse_drop(out, scores, ok_coarse)
        st_2a = record(f"{tag}_2a_coarse_drop", out)

        # Stage 2b: Per-sublayer RelP unit drop (MLP, K, Q, B_h wires, OV)
        if st_2a["units"] != before["units"]:
            scores = relp_attribution(out, ev.x, scalar=scalar, dtype=dt, device=dev)
            scores_key = (st_2a["units"], st_2a["b_nnz"], st_2a["slots"], st_2a["nnz"])
        out = _stage_unit_drop(out, ev.x, scores, ok_mid, probe_last=(rnd > 0))
        record(f"{tag}_2b_unit_drop", out)

        # Stage 3a: Snap units (always-closed, key-constant K, constant-open OV/MLP, constant Q,
        # bGDN constant alpha/beta & near-lag-0 convs)
        nxt = _stage_snap_units(out, ev.x, ok_mid)
        if nxt is not out:
            out = nxt
            ev.cur_lst = out
            ev.cur_prep = None
        record(f"{tag}_3a_snap_units", out)

        # Stage 3b: Kurtosis-guarded SVD realignment of structurally constant-open OV & MLP subsets
        nxt = _stage_realign_subsets(out, ev.x, ok_mid, allow_same_rank=(rnd == 0))
        if nxt is not out:
            out = nxt
            ev.cur_lst = out
            ev.cur_prep = None
        record(f"{tag}_3b_realign_subsets", out)

        # Stage 3c: Generalized twin-head merge on bTGA layers
        nxt = _stage_merge_heads(out, ev.x, ok_mid, tv_tol=tv_tol)
        if nxt is not out:
            out = nxt
            ev.cur_lst = out
            ev.cur_prep = None
        record(f"{tag}_3c_merge_heads", out)

        # Stage 3d: Within-head OV / K / Q merges and within-layer MLP merges
        nxt = _stage_merge_units(out, ev.x, ok_mid)
        if nxt is not out:
            out = nxt
            ev.cur_lst = out
            ev.cur_prep = None
        st_3d = record(f"{tag}_3d_merge_units", out)

        # Stage 4a: RelP-weighted reframe & drop dead slots (reuse scores if unchanged since last RelP)
        key_3d = (st_3d["units"], st_3d["b_nnz"], st_3d["slots"], st_3d["nnz"])
        out = _stage_reframe_slots(
            out,
            ev.x,
            ok_late,
            force_reframe=(rnd == 0),
            scores=scores if key_3d == scores_key else None,
            probe_last=(rnd > 0),
        )
        record(f"{tag}_4a_reframe_slots", out)

        # Stage 4b: Weight sparsification & exact index compaction
        out = _stage_sparsify_compact(out, ok_late)
        ev.cur_lst = out
        ev.cur_prep = None
        ev.cur_run = None
        ev.cur_resid_valid_upto = -1
        ev.cur_layer_valid_upto = -1
        after = record(f"{tag}_4b_sparsify_compact", out)

        key_after = (after["units"], after["b_nnz"], after["slots"], after["nnz"])
        if key_after >= key_before:
            break

    # Stage 5: Final decimal rounding (outside the loop)
    used_sigfigs: int | None = None
    if sigfigs is not None:
        ok_final = ev.bind(1.0)
        for sf in (sigfigs, sigfigs + 1, sigfigs + 2):
            c = _round_listing(out, sf)
            if ok_final(c):
                out = c
                ev.set_current(out)
                used_sigfigs = sf
                break
        record("5_round", out)

    if ev.cur_logits is None:
        ev.current_metrics(out)
    final_logits = ev.cur_logits
    assert final_logits is not None
    final_ag, final_kl, final_tail = ev.cur_metrics
    final_stats = listing_stats(out)
    diff = (final_logits - ev.ref_logits).abs()
    report = {
        "keep": keep,
        "max_kl": None if scalar else max_kl,
        "max_tail_kl": None if scalar else max_tail_kl,
        "metric": "1 - RMSE/sd" if scalar else "agreement",
        "agree": final_ag,
        "kl": final_kl,
        "tail_kl": final_tail,
        "logit_mae": float(diff.mean().item()),
        "logit_max": float(diff.max().item()),
        "sigfigs": used_sigfigs,
        "rounds": rounds_run,
        "raw": raw_stats,
        "simplified": final_stats,
        "stages": stages,
    }
    return Simplified(listing=out, report=report)


def simplify_model(
    model,
    *,
    n_samples: int | None = None,
    keep: float | None = 0.985,
    max_kl: float | None = 0.05,
    max_tail_kl: float | None = 0.25,
    sigfigs: int | None = 2,
    x: torch.Tensor | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> tuple[Simplified, torch.Tensor]:
    """Disassemble and simplify a bTGA, Hybrid, or bGDN checkpoint on task inputs."""
    cfg = model.cfg
    n_cal = default_cal_samples(cfg) if n_samples is None else n_samples
    x = frame.inputs(cfg, n_cal) if x is None else x
    lst = asm.disassemble(model, np.eye(cfg.d_model))
    res = simplify(
        lst,
        x,
        keep=keep,
        max_kl=max_kl,
        max_tail_kl=max_tail_kl,
        scalar=(cfg.task_type == "scalar"),
        sigfigs=sigfigs,
        dtype=dtype,
        device=device,
    )
    return res, x
