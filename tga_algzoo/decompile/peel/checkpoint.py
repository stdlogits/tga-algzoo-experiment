"""Persistent hybrid decompilation checkpoint (`DecompileCheckpoint`), bridge recalibration, and compaction."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from collections import ChainMap
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from rslens import kl as rslens_kl

from tga_algzoo import shrdlu
from tga_algzoo.decompile import ledger as ledger_mod, lifters as lifters_mod
from tga_algzoo.etaoin import asm, interp, simplify as simp_mod
from tga_algzoo.runtime import resolve_eval_device_dtype
from tga_algzoo.shrdlu import opt as shrdlu_opt

from .bridges import (
    PeelConfig,
    PeeledCircuit,
    SiteBridge,
    _PostDraftEntry,
    _apply_post_draft_hidden,
    _build_bindings_program,
    _call_eval_bindings_env,
    _draft_stats_from_hidden,
    _draft_top1_and_margin_from_hidden,
    _draft_top1_from_hidden,
    _effective_max_cum_tail_kl,
    _effective_probe_max_kl_inc,
    _effective_simplify_budgets,
    _effective_tail_cap,
    _eval_bridge_delta,
    _eval_bridges_by_site,
    _expand_inject_for_br,
    _fit_bridge,
    _has_site_r_refine_bridges,
    _interpret_logits_chunked,
    _is_large_vec_ema_expr,
    _is_post_draft,
    _is_v4_score_expr,
    _isin_tensor,
    _kl_tail,
    _kl_tail_hidden,
    _load_listing_npz,
    _margin_pred_mask,
    _project_hidden_to_logits,
    _resolve_peel_cfg,
    _save_listing_npz,
    _scalar_r2,
    _slice_tensor_map,
)
from .prune import (
    _count_all_units,
    _count_ov_mlp_units,
    _parse_router_unit,
    _unit_site,
)


def _tensor_content_key(x: torch.Tensor) -> tuple[tuple[bytes, tuple[int, ...], str], torch.Tensor]:
    """Return a fast 16-byte blake2b content key `(digest, shape, dtype)` along with contiguous CPU tensor."""
    x_c = x.detach()
    if x_c.device.type != "cpu":
        x_c = x_c.cpu()
    x_c = x_c.contiguous()
    try:
        raw_b = x_c.numpy().tobytes()
    except TypeError:
        raw_b = x_c.view(torch.uint16).numpy().tobytes()
    digest = hashlib.blake2b(raw_b, digest_size=16).digest()
    return (digest, tuple(x_c.shape), str(x_c.dtype)), x_c


_WEIGHT_ZERO_TOL: float = 1e-5


def _unit_write_row_norm(lst: asm.Listing, uid: str) -> float | None:
    """Return L2 norm of the write row (`ov[h, c, 2]` or `mlp[m, 2]`) for `uid`, or `None` if invalid."""
    parts = str(uid).rstrip("+-").split()
    if len(parts) != 3 or not parts[0].startswith("L"):
        return None
    try:
        l_u = int(parts[0][1:])
    except ValueError:
        return None
    if not (0 <= l_u < lst.n_layers):
        return None
    ly = lst.layers[l_u]
    if parts[1] == "OV" and "." in parts[2]:
        try:
            h_u, c_u = (int(z) for z in parts[2].split(".", 1))
        except ValueError:
            return None
        if 0 <= h_u < ly.heads and 0 <= c_u < ly.head_dim:
            return float(np.linalg.norm(ly.ov[h_u, c_u, 2]))
    elif parts[1] == "MLP":
        try:
            m_u = int(parts[2])
        except ValueError:
            return None
        if 0 <= m_u < ly.mlp.shape[0]:
            return float(np.linalg.norm(ly.mlp[m_u, 2]))
    return None


def _iter_weight_delta_rows(
    lst: asm.Listing,
    weight_deltas: Any,
) -> list[tuple[int, str, int, int | None, np.ndarray]]:
    """Normalize per-unit `(u_name, dw_o [d])` or site-keyed `{(l, sub, idx): dw_o}` into concrete row edits."""
    rows: list[tuple[int, str, int, int | None, np.ndarray]] = []
    if not weight_deltas:
        return rows
    items = list(weight_deltas.items()) if isinstance(weight_deltas, dict) else list(weight_deltas)
    d = int(lst.d)
    for key, val in items:
        arr = np.asarray(val, dtype=np.float32)
        if isinstance(key, str):
            parts = str(key).rstrip("+-").split()
            if len(parts) != 3 or not parts[0].startswith("L"):
                continue
            l_u = int(parts[0][1:])
            if not (0 <= l_u < lst.n_layers):
                continue
            ly = lst.layers[l_u]
            if parts[1] == "OV" and "." in parts[2]:
                h_u, c_u = (int(z) for z in parts[2].split(".", 1))
                if 0 <= h_u < ly.heads and 0 <= c_u < ly.head_dim and arr.size == d:
                    rows.append((l_u, "attn", h_u, c_u, arr.reshape(d)))
            elif parts[1] == "MLP":
                m_u = int(parts[2])
                if 0 <= m_u < ly.mlp.shape[0] and arr.size == d:
                    rows.append((l_u, "mlp", m_u, None, arr.reshape(d)))
        elif isinstance(key, tuple) and len(key) == 3:
            l_u, ssub, sub_idx = int(key[0]), str(key[1]), key[2]
            if not (0 <= l_u < lst.n_layers):
                continue
            ly = lst.layers[l_u]
            if ssub == "attn":
                if sub_idx is not None:
                    h_u = int(sub_idx)
                    if 0 <= h_u < ly.heads and arr.shape == (ly.head_dim, d):
                        for c_u in range(ly.head_dim):
                            rows.append((l_u, "attn", h_u, c_u, arr[c_u]))
                else:
                    if arr.shape == (ly.heads, ly.head_dim, d):
                        for h_u in range(ly.heads):
                            for c_u in range(ly.head_dim):
                                rows.append((l_u, "attn", h_u, c_u, arr[h_u, c_u]))
                    elif arr.shape == (ly.heads * ly.head_dim, d):
                        arr_3d = arr.reshape(ly.heads, ly.head_dim, d)
                        for h_u in range(ly.heads):
                            for c_u in range(ly.head_dim):
                                rows.append((l_u, "attn", h_u, c_u, arr_3d[h_u, c_u]))
            elif ssub == "mlp":
                if sub_idx is not None:
                    m_u = int(sub_idx)
                    if 0 <= m_u < ly.mlp.shape[0] and arr.size == d:
                        rows.append((l_u, "mlp", m_u, None, arr.reshape(d)))
                elif arr.shape == (ly.mlp.shape[0], d):
                    for m_u in range(ly.mlp.shape[0]):
                        rows.append((l_u, "mlp", m_u, None, arr[m_u]))
    return rows


def _apply_weight_deltas_inplace(
    lst: asm.Listing,
    weight_deltas: Any,
    *,
    zero_tol: float = _WEIGHT_ZERO_TOL,
) -> tuple[set[int], list[tuple[int, str, int, int | None, np.ndarray]]]:
    """Subtract `weight_deltas` from `lst` write rows (`ov[h, c, 2]` / `mlp[m, 2]`) in-place.

    Zeroes any residual row with L2 norm `< zero_tol` and returns `(touched_layers, rollback_snapshot)`.
    """
    touched: set[int] = set()
    snapshot: list[tuple[int, str, int, int | None, np.ndarray]] = []
    for l_u, ssub, idx1, idx2, dw_vec in _iter_weight_delta_rows(lst, weight_deltas):
        ly = lst.layers[l_u]
        if ssub == "attn":
            assert idx2 is not None
            old_row = ly.ov[idx1, idx2, 2, :].copy()
            snapshot.append((l_u, "attn", idx1, idx2, old_row))
            new_row = (old_row.astype(np.float64) - dw_vec.astype(np.float64)).astype(np.float32)
            if float(np.linalg.norm(new_row)) < zero_tol:
                new_row[:] = 0.0
            ly.ov[idx1, idx2, 2, :] = new_row
            touched.add(l_u)
        else:
            old_row = ly.mlp[idx1, 2, :].copy()
            snapshot.append((l_u, "mlp", idx1, None, old_row))
            new_row = (old_row.astype(np.float64) - dw_vec.astype(np.float64)).astype(np.float32)
            if float(np.linalg.norm(new_row)) < zero_tol:
                new_row[:] = 0.0
            ly.mlp[idx1, 2, :] = new_row
            touched.add(l_u)
    return touched, snapshot


def _restore_weight_snapshot_inplace(
    lst: asm.Listing,
    snapshot: list[tuple[int, str, int, int | None, np.ndarray]],
) -> set[int]:
    """Bit-exactly restore `W_O` / `W_down` rows from a snapshot returned by `_apply_weight_deltas_inplace`."""
    touched: set[int] = set()
    for l_u, ssub, idx1, idx2, old_row in reversed(snapshot):
        ly = lst.layers[l_u]
        if ssub == "attn":
            assert idx2 is not None
            ly.ov[idx1, idx2, 2, :] = old_row
            touched.add(l_u)
        else:
            ly.mlp[idx1, 2, :] = old_row
            touched.add(l_u)
    return touched


def _array_digest_key(arr: np.ndarray | None) -> tuple[Any, ...]:
    """Lightweight content digest key for numpy arrays (e.g. shared `R_site` `[d, d]` projections)."""
    if arr is None:
        return (None,)
    a32 = np.ascontiguousarray(arr, dtype=np.float32)
    raw = a32.view(np.uint8).ravel()
    n = int(raw.size)
    sample = raw.tobytes() if n <= 8192 else (raw[:4096].tobytes() + raw[-4096:].tobytes())
    return (tuple(a32.shape), hashlib.blake2b(sample, digest_size=16).digest())


_ENV_CACHE_MAX_ENTRIES: int = 4
_ENV_CACHE_MAX_GPU_BYTES: int = 1 * (1024**3)
_ENV_CACHE_MAX_CPU_BYTES: int = 1 * (1024**3)
_BASE_INJECT_MAX_ENTRIES: int = 4
_BASE_INJECT_MAX_GPU_BYTES: int = 3 * (1024**3)
_BASE_INJECT_MAX_CPU_BYTES: int = 8 * (1024**3)
_SITE_RR_MAX_ENTRIES: int = 4
_SITE_RR_MAX_GPU_BYTES: int = 2 * (1024**3)
_SITE_RR_MAX_CPU_BYTES: int = 4 * (1024**3)
_PRED_MASK_CACHE_CAP: int = 2048
_INPUT_ONLY_REFS: frozenset[str] = frozenset({"in", "pos", "x", "n"})


_EXPR_KEY_END = object()


def _expr_dedup_key(expr: Any) -> tuple[Any, ...]:
    """Iterative flat structural key for exact AST deduplication (safe on depth-1200+ ASTs)."""
    out: list[Any] = []
    stack: list[Any] = [expr]
    while stack:
        item = stack.pop()
        if item is _EXPR_KEY_END:
            out.append(")")
        elif isinstance(item, list):
            out.append("(")
            stack.append(_EXPR_KEY_END)
            for sub in reversed(item):
                stack.append(sub)
        elif isinstance(item, bool):
            out.append((0, item))
        elif isinstance(item, int):
            out.append((1, item))
        elif isinstance(item, float):
            out.append((2, repr(item)))
        elif isinstance(item, str):
            out.append((3, item))
        else:
            out.append((4, type(item).__name__, repr(item)))
    return tuple(out)


def _is_input_only_pred(expr: Any) -> bool:
    """Return True iff `expr`'s free variable refs are a subset of `{'in', 'pos', 'x', 'n'}`."""
    refs: set[str] = set()
    shrdlu_opt._collect_free_refs(expr, refs)
    return refs <= _INPUT_ONLY_REFS


def _dict_state_gpu_cpu_bytes(ds: Any, _seen: set[int]) -> tuple[int, int]:
    """Return `(gpu_bytes, cpu_bytes)` of all tensors reachable from a `StreamVal.dict_state`."""
    if ds is None:
        return 0, 0
    if isinstance(ds, (torch.Tensor, shrdlu.StreamVal, Mapping, tuple, list)):
        return _obj_gpu_cpu_bytes(ds, _seen)
    oid = id(ds)
    if oid in _seen:
        return 0, 0
    _seen.add(oid)
    gb = cb = 0
    d_attr = getattr(ds, "__dict__", None)
    if isinstance(d_attr, dict):
        vals: Any = d_attr.values()
    else:
        slots = getattr(type(ds), "__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        vals = (getattr(ds, s, None) for s in slots)
    for v in vals:
        if v is None or isinstance(v, (int, float, bool, str, bytes)):
            continue
        if isinstance(v, (torch.Tensor, shrdlu.StreamVal, Mapping, tuple, list)):
            g, c = _obj_gpu_cpu_bytes(v, _seen)
        else:
            g, c = _dict_state_gpu_cpu_bytes(v, _seen)
        gb += g
        cb += c
    return gb, cb


def _obj_gpu_cpu_bytes(obj: Any, _seen: set[int] | None = None) -> tuple[int, int]:
    """Return `(gpu_bytes, cpu_bytes)` of all `torch.Tensor`s (including `StreamVal`s) reachable from `obj`."""
    if obj is None:
        return 0, 0
    if _seen is None:
        _seen = set()
    if isinstance(obj, torch.Tensor):
        tid = id(obj)
        if tid in _seen:
            return 0, 0
        _seen.add(tid)
        nb = int(obj.numel()) * int(obj.element_size())
        return (nb, 0) if obj.device.type != "cpu" else (0, nb)
    if isinstance(obj, shrdlu.StreamVal):
        gb, cb = _obj_gpu_cpu_bytes(obj.data, _seen)
        if obj.is_none is not None:
            gb2, cb2 = _obj_gpu_cpu_bytes(obj.is_none, _seen)
            gb += gb2
            cb += cb2
        ds = getattr(obj, "dict_state", None)
        if ds is not None:
            gb3, cb3 = _dict_state_gpu_cpu_bytes(ds, _seen)
            gb += gb3
            cb += cb3
        return gb, cb
    if isinstance(obj, ChainMap):
        gb = cb = 0
        for m in obj.maps:
            g, c = _obj_gpu_cpu_bytes(m, _seen)
            gb += g
            cb += c
        return gb, cb
    if isinstance(obj, Mapping):
        gb = cb = 0
        for v in obj.values():
            g, c = _obj_gpu_cpu_bytes(v, _seen)
            gb += g
            cb += c
        return gb, cb
    if isinstance(obj, (tuple, list)):
        gb = cb = 0
        for v in obj:
            g, c = _obj_gpu_cpu_bytes(v, _seen)
            gb += g
            cb += c
        return gb, cb
    return 0, 0


def _evict_byte_budget(
    cache_dict: dict[Any, Any],
    max_entries: int,
    max_gpu_bytes: int,
    max_cpu_bytes: int,
    *,
    exclude_from: Any | None = None,
) -> int:
    """Evict oldest LRU entries from `cache_dict` until entry count and GPU/CPU byte totals fit budgets.

    Never self-evicts the most recently inserted entry (even if a single entry exceeds the byte budget),
    and walks newest-to-oldest with a shared `seen` tensor-id set (optionally seeded from `exclude_from`)
    so shared tensors (such as `env_d` already budgeted in `_env_cache`) are never double-counted.
    """
    evicted = 0
    cap = max(0, int(max_entries))
    while len(cache_dict) > cap:
        cache_dict.pop(next(iter(cache_dict)))
        evicted += 1
    if not cache_dict:
        return evicted
    seen: set[int] = set()
    if exclude_from is not None:
        _obj_gpu_cpu_bytes(exclude_from, seen)
    items = list(cache_dict.items())
    entry_sizes_rev: list[tuple[Any, int, int]] = []
    tot_gpu = 0
    tot_cpu = 0
    for k, v in reversed(items):
        gb, cb = _obj_gpu_cpu_bytes(v, seen)
        entry_sizes_rev.append((k, gb, cb))
        tot_gpu += gb
        tot_cpu += cb
    entry_sizes = list(reversed(entry_sizes_rev))
    idx = 0
    while idx < len(entry_sizes) - 1 and (tot_gpu > max_gpu_bytes or tot_cpu > max_cpu_bytes):
        k_ev, gb_ev, cb_ev = entry_sizes[idx]
        cache_dict.pop(k_ev, None)
        tot_gpu -= gb_ev
        tot_cpu -= cb_ev
        evicted += 1
        idx += 1
    return evicted


def _lru_get(cache: dict[Any, Any], key: Any) -> Any:
    val = cache.get(key)
    if val is not None:
        cache.pop(key)
        cache[key] = val
    return val


def _lru_put(cache: dict[Any, Any], key: Any, val: Any, cap: int) -> None:
    if key in cache:
        cache.pop(key)
    elif len(cache) >= cap:
        cache.pop(next(iter(cache)))
    cache[key] = val


def _compose_stream_val(parts_svs: list[tuple[shrdlu.StreamVal, int, int]]) -> shrdlu.StreamVal | None:
    """Slice and optionally concatenate `StreamVal`s along batch dim 0 without mutating originals."""
    if not parts_svs:
        return None
    if len(parts_svs) == 1:
        sv, s, e = parts_svs[0]
        return shrdlu.StreamVal(
            data=sv.data[s:e],
            kind=sv.kind,
            is_none=(None if sv.is_none is None else sv.is_none[s:e]),
            domain=sv.domain,
            elem=sv.elem,
            dict_state=(None if sv.dict_state is None else sv.dict_state[s:e]),
            dict_val_kind=sv.dict_val_kind,
            dict_val_elem=sv.dict_val_elem,
            dict_val_len=sv.dict_val_len,
            dict_val_domain=sv.dict_val_domain,
            dict_mode=sv.dict_mode,
        )
    sv0 = parts_svs[0][0]
    tail_shape = sv0.data.shape[1:]
    for sv, _, _ in parts_svs:
        if (
            sv.dict_state is not None
            or sv.kind != sv0.kind
            or sv.domain != sv0.domain
            or sv.elem != sv0.elem
            or sv.data.shape[1:] != tail_shape
        ):
            return None
    data = torch.cat([sv.data[s:e] for sv, s, e in parts_svs], dim=0)
    if all(sv.is_none is None for sv, _, _ in parts_svs):
        is_none = None
    else:
        n_parts = [
            sv.is_none[s:e]
            if sv.is_none is not None
            else torch.zeros(sv.data[s:e].shape[:2], dtype=torch.bool, device=sv.data.device)
            for sv, s, e in parts_svs
        ]
        is_none = torch.cat(n_parts, dim=0)
    return shrdlu.StreamVal(
        data=data, kind=sv0.kind, is_none=is_none, domain=sv0.domain, elem=sv0.elem,
    )


class DecompileCheckpoint:
    """Persistent Ghidra-style hybrid checkpoint (`program.shrdlu` + shrinking `remainder.etaoin` + bridges)."""

    def __init__(
        self,
        orig: asm.Listing,
        *,
        remainder: asm.Listing | None = None,
        circuits: list[PeeledCircuit] | None = None,
        score_exprs: list[Any] | None = None,
        combine_rules: list[Any] | None = None,
        final_expr: Any | None = None,
        temp_scale: float | None = None,
        glosses: dict[str, str] | None = None,
        history: list[dict[str, Any]] | None = None,
        round_idx: int = 0,
        rep_graph: dict[str, Any] | None = None,
        tokenizer: str | None = None,
        simplified_removed_units: int = 0,
        simplified_first_done: bool = False,
    ) -> None:
        self.orig = orig
        self._orig_eq_rem: bool = (remainder is None or remainder is orig)
        self._remainder = copy.deepcopy(orig) if self._orig_eq_rem else remainder
        self.circuits: list[PeeledCircuit] = list(circuits or [])
        se_init = list(score_exprs) if score_exprs is not None else list(combine_rules or [])
        self.score_exprs: list[Any] = se_init
        self.final_expr: Any | None = final_expr
        self.temp_scale: float | None = temp_scale
        self.glosses: dict[str, str] = dict(glosses or {})
        self.history: list[dict[str, Any]] = list(history or [])
        self.round_idx = round_idx
        self.rep_graph: dict[str, Any] = dict(rep_graph or {})
        self.tokenizer: str | None = tokenizer
        self.simplified_removed_units: int = int(simplified_removed_units)
        self.simplified_first_done: bool = bool(simplified_first_done)
        self._total_orig_units = max(1, _count_ov_mlp_units(orig))
        self._total_orig_all_units = max(1, _count_all_units(orig))
        self._remainder_units_cache: int | None = None
        self._version: int = 0
        self._circuits_version: int = 0
        self._merge_version: int = 0
        # Bounded additive merge delta log: (cver, mver, target_idx, target_name, copied_bridges)
        self._merge_deltas: list[tuple[int, int, int, str, list[SiteBridge]]] = []
        self._merge_deltas_min_mver: int = 0
        # O(1) circuit lookup indexes & cached peeled unit/router sets
        self._idx_sig: tuple[int, int, int] | None = None
        self._circuit_by_name: dict[str, int] = {}
        self._circuit_by_ck: dict[Any, int] = {}
        self._peeled_sig: tuple[int, int, int, int] | None = None
        self._peeled_units_cache: set[str] = set()
        self._peeled_routers_cache: set[str] = set()
        # Decoupled symbolic env cache keyed by 16-byte blake2b content hash (LRU cap 16).
        # Never invalidated by bridge weight updates or merges; tracks `(name, expr_key)` signatures.
        self._env_cache: dict[
            tuple[bytes, tuple[int, ...], str],
            tuple[tuple[tuple[str, tuple[Any, ...]], ...], dict[str, Any]],
        ] = {}
        # Maps (content_key, max_one_hot, dev, dt) -> (x_cpu, cver, mver, n_circuits, last_cid, env_dict, base_inject)
        self._base_inject_cache: dict[
            tuple[Any, ...],
            tuple[torch.Tensor, int, int, int, int, dict[str, Any], dict[tuple[int, str], torch.Tensor]],
        ] = {}
        # Maps (content_key, circuit_name, circuits_ver) or (content_key, "in_only", canonical_key) -> pred_mask_tensor
        self._pred_mask_cache: dict[
            tuple[Any, ...],
            torch.Tensor,
        ] = {}
        # Maps (content_key, rr_cache_ver, dev, dt) -> site-level r-refine/r-confidence inject map
        self._site_rr_inject_cache: dict[
            tuple[Any, ...],
            dict[tuple[int, str], torch.Tensor],
        ] = {}
        self._rr_cache_version: int = 0
        # Stacked `(W_stack [K, d], b_sum [d])` caches keyed by `(version, site, dev, dt)`
        self._rr_stack_cache: dict[Any, tuple[torch.Tensor, torch.Tensor]] = {}
        self._post_draft_stack_cache: dict[Any, tuple[torch.Tensor, torch.Tensor]] = {}
        # Deduplicated shared projection matrix table (e.g. `R_site` [d, d] matrices)
        self._shared_proj_table: dict[tuple[Any, ...], np.ndarray] = {}
        # Lightweight single-entry expanded AST cache for `eval_inject_chunk`
        self._chunk_prog_cache: tuple[tuple[Any, ...], shrdlu.Program] | None = None

    @staticmethod
    def _pred_mask_key(
        ckey: tuple[bytes, tuple[int, ...], str],
        circ: PeeledCircuit,
        cver: int,
    ) -> tuple[Any, ...]:
        """Cache key for `circ.pred_in_expr`, omitting `cver` when `pred_in_expr` only depends on inputs."""
        if circ.pred_in_expr is not None and _is_input_only_pred(circ.pred_in_expr):
            return (ckey, "in_only", shrdlu_opt._canonical_key(circ.pred_in_expr))
        return (ckey, circ.name, cver)

    def _intern_proj(self, arr: np.ndarray | None) -> np.ndarray | None:
        """Deduplicate immutable projection arrays (e.g. `[d, d]` `R_site`) across committed circuits."""
        if arr is None:
            return None
        a32 = np.ascontiguousarray(arr, dtype=np.float32)
        key = _array_digest_key(a32)
        existing = self._shared_proj_table.get(key)
        if existing is not None and existing.shape == a32.shape and np.array_equal(existing, a32):
            return existing
        if existing is None:
            self._shared_proj_table[key] = a32
        return a32

    def _max_rr_site_idx(self) -> int | None:
        """Return max topological site index across committed site-level `r-refine`/`r-confidence` circuits."""
        order = interp._site_order(self._remainder.n_layers, self._remainder.mlp_dim)
        max_idx: int | None = None
        for c in self.circuits:
            if not _has_site_r_refine_bridges(c):
                continue
            for br in c.bridges:
                if br.sublayer in ("attn", "mlp"):
                    i_s = order.get(f"L{br.layer} {br.sublayer}", br.layer * 2 + (1 if br.sublayer == "mlp" else 0))
                    if max_idx is None or i_s > max_idx:
                        max_idx = i_s
        return max_idx

    def _bump_rr_cache(self) -> None:
        self._rr_cache_version += 1
        self._site_rr_inject_cache.clear()
        self._rr_stack_cache.clear()

    def evict_tensor_caches(self, x: torch.Tensor) -> int:
        """Evict cached `_env_cache`, `_base_inject_cache`, `_site_rr_inject_cache`, and `_pred_mask_cache` entries for `x`."""
        ckey, _ = _tensor_content_key(x)
        removed = 0
        if self._env_cache.pop(ckey, None) is not None:
            removed += 1
        for k in [k for k in self._base_inject_cache if isinstance(k, tuple) and len(k) >= 1 and k[0] == ckey]:
            self._base_inject_cache.pop(k, None)
            removed += 1
        for k in [k for k in self._site_rr_inject_cache if isinstance(k, tuple) and len(k) >= 1 and k[0] == ckey]:
            self._site_rr_inject_cache.pop(k, None)
            removed += 1
        for k in [k for k in self._pred_mask_cache if isinstance(k, tuple) and len(k) >= 1 and k[0] == ckey]:
            self._pred_mask_cache.pop(k, None)
            removed += 1
        return removed

    @property
    def combine_rules(self) -> list[Any]:
        """Backwards-compatible alias for v4 `score_exprs`."""
        return self.score_exprs

    @combine_rules.setter
    def combine_rules(self, val: list[Any]) -> None:
        self.score_exprs = list(val)

    @property
    def remainder(self) -> asm.Listing:
        return self._remainder

    @remainder.setter
    def remainder(self, val: asm.Listing) -> None:
        self._remainder = val
        self._orig_eq_rem = False
        self._remainder_units_cache = None
        self._version += 1
        self._merge_version += 1
        self._merge_deltas.clear()
        self._merge_deltas_min_mver = self._merge_version
        self._bump_rr_cache()

    def invalidate_remainder_units(
        self,
        *,
        invalidate_cache: bool = False,
        touched_layers: set[int] | None = None,
    ) -> None:
        self._remainder_units_cache = None
        self._orig_eq_rem = False
        self._version += 1
        if invalidate_cache:
            self._circuits_version += 1
            self._merge_version += 1
            self._merge_deltas.clear()
            self._merge_deltas_min_mver = self._merge_version
            self._idx_sig = None
            self._circuit_by_name.clear()
            self._circuit_by_ck.clear()
            self._peeled_sig = None
            self._peeled_units_cache.clear()
            self._peeled_routers_cache.clear()
            self._env_cache.clear()
            self._base_inject_cache.clear()
            self._pred_mask_cache.clear()
            self._post_draft_stack_cache.clear()
            self._bump_rr_cache()
            self._chunk_prog_cache = None
        elif self._site_rr_inject_cache:
            if touched_layers is None:
                self._bump_rr_cache()
            elif touched_layers:
                max_rr_idx = self._max_rr_site_idx()
                if max_rr_idx is not None:
                    order = interp._site_order(self._remainder.n_layers, self._remainder.mlp_dim)
                    min_l = min(touched_layers)
                    min_idx = order.get(f"L{min_l} attn", min_l * 2)
                    if min_idx <= max_rr_idx:
                        self._bump_rr_cache()

    def _circuits_sig(self) -> tuple[int, int, int]:
        n = len(self.circuits)
        return (self._circuits_version, n, id(self.circuits[-1]) if n else 0)

    def _peeled_cache_sig(self) -> tuple[int, int, int, int]:
        n = len(self.circuits)
        return (self._circuits_version, n, id(self.circuits[-1]) if n else 0, self._version)

    def _ensure_circuit_indexes(self) -> None:
        sig = self._circuits_sig()
        if self._idx_sig == sig:
            return
        by_name: dict[str, int] = {}
        by_ck: dict[Any, int] = {}
        for idx, c_ex in enumerate(self.circuits):
            is_pd = _is_post_draft(c_ex)
            ck_ex = shrdlu_opt._canonical_key(c_ex.expr)
            if is_pd:
                dt_k = tuple(sorted(set(int(t) for t in c_ex.draft_trig)))
                pr_k = shrdlu_opt._canonical_key(c_ex.pred_in_expr) if c_ex.pred_in_expr is not None else None
                mp_k = (c_ex.draft_stat_kind, c_ex.draft_margin_pred) if c_ex.draft_margin_pred is not None else None
                by_ck.setdefault((True, c_ex.kind, dt_k, pr_k, mp_k, ck_ex), idx)
            else:
                by_name.setdefault(c_ex.name, idx)
                by_ck.setdefault((False, c_ex.peel_mode, ck_ex), idx)
        self._circuit_by_name = by_name
        self._circuit_by_ck = by_ck
        self._idx_sig = sig

    def _ensure_peeled_caches(self) -> None:
        sig = self._peeled_cache_sig()
        if self._peeled_sig == sig:
            return
        p_units: set[str] = set()
        p_routers: set[str] = set()
        for c in self.circuits:
            if c.kind == "router":
                for u in c.units:
                    us = str(u).rstrip("+-")
                    if _parse_router_unit(us) is not None:
                        p_routers.add(us)
            elif c.peel_mode in ("operator", "subspace"):
                # Honest unit accounting: only count partially-subtracted units once residual ||W_O_rem|| < 1e-5!
                for u in c.units:
                    us = str(u).rstrip("+-")
                    if _unit_site(us) is not None:
                        rn = _unit_write_row_norm(self._remainder, us)
                        if rn is not None and rn < _WEIGHT_ZERO_TOL:
                            p_units.add(us)
            else:
                for u in c.units:
                    us = str(u).rstrip("+-")
                    if _unit_site(us) is not None:
                        p_units.add(us)
        self._peeled_units_cache = p_units
        self._peeled_routers_cache = p_routers
        self._peeled_sig = sig

    def _parse_cache_dev_dt(self, dev_s: str, dt_s: str) -> tuple[torch.device, torch.dtype]:
        dev = torch.device(dev_s)
        dt_nm = dt_s.split(".")[-1]
        dt = getattr(torch, dt_nm, torch.float32)
        return dev, dt

    def refresh_site_in_inject_cache(
        self,
        sl: int,
        ssub: str,
        *,
        encode_token: Callable[[str], list[int]] | None = None,
    ) -> None:
        """Recompute ONLY `(sl, ssub)` in live `_base_inject_cache` entries from already-cached `env`."""
        prev_cver = self._circuits_version
        prev_mver = self._merge_version
        self._circuits_version += 1
        self._merge_version += 1
        self._merge_deltas.clear()
        self._merge_deltas_min_mver = self._merge_version
        self._bump_rr_cache()
        cver_cur = self._circuits_version
        mver_cur = self._merge_version
        n_cur = len(self.circuits)
        last_cid = id(self.circuits[-1]) if self.circuits else 0
        site_key = (sl, ssub)
        site_items: list[tuple[str, Any, list[SiteBridge]]] = []
        for c in self.circuits:
            if _is_post_draft(c):
                continue
            brs_s = [br for br in c.bridges if br.layer == sl and br.sublayer == ssub]
            if brs_s:
                site_items.append((c.name, c.expr, brs_s))
        for cache_k, ent in list(self._base_inject_cache.items()):
            x_cpu, cver_old, mver_old, n_old, last_old, env_d, inj_d = ent
            if cver_old != prev_cver or mver_old != prev_mver or n_old != n_cur or last_old != last_cid:
                self._base_inject_cache.pop(cache_k, None)
                continue
            _, max_oh_k, dev_s, dt_s = cache_k
            dev_k, dt_k = self._parse_cache_dev_dt(dev_s, dt_s)
            if not env_d and site_items:
                env_d = self._get_cached_env(x_cpu, encode_token=encode_token)
            new_inj = dict(inj_d)
            if not site_items:
                new_inj.pop(site_key, None)
            else:
                site_out, ok_all = _eval_bridges_by_site(
                    site_items, self.orig, x_cpu, env_d,
                    max_one_hot=max_oh_k, dev_t=dev_k, dt_t=dt_k,
                    encode_token=encode_token, tokenizer=self.tokenizer,
                )
                if not ok_all:
                    self._base_inject_cache.pop(cache_k, None)
                    continue
                if site_key in site_out:
                    new_inj[site_key] = site_out[site_key]
                else:
                    new_inj.pop(site_key, None)
            self._base_inject_cache[cache_k] = (
                x_cpu, cver_cur, mver_cur, n_cur, last_cid, env_d, new_inj,
            )

    def _advance_inject_cache_with_delta(
        self,
        x_val: torch.Tensor,
        extra_inj: dict[tuple[int, str], torch.Tensor] | None,
        *,
        pre_cver: int,
        pre_n: int,
        pre_last_cid: int,
        new_svs: dict[str, shrdlu.StreamVal] | None = None,
    ) -> None:
        """Advance live `_base_inject_cache` entries for `x_val` by adding strictly pre-draft `extra_inj`."""
        if any(_has_site_r_refine_bridges(c) for c in self.circuits[pre_n:]):
            self._bump_rr_cache()
        if not self._base_inject_cache:
            return
        ckey_val, _ = _tensor_content_key(x_val)
        cver_cur = self._circuits_version
        mver_cur = self._merge_version
        n_cur = len(self.circuits)
        last_cid = id(self.circuits[-1]) if self.circuits else 0
        new_pre = [c for c in self.circuits[pre_n:] if not _is_post_draft(c)]
        for cache_k, ent in list(self._base_inject_cache.items()):
            if cache_k[0] != ckey_val:
                continue
            x_cpu, cver_e, mver_e, n_old, last_old, env_d, inj_d = ent
            if cver_e != pre_cver or n_old != pre_n or last_old != pre_last_cid:
                continue
            _, _, dev_s, dt_s = cache_k
            dev_k, dt_k = self._parse_cache_dev_dt(dev_s, dt_s)
            new_inj = dict(inj_d)
            # Only bake pre-draft bridge deltas into `_base_inject_cache` (never site-level r-refine!)
            has_pre_change = bool(new_pre) or (mver_e != mver_cur)
            if extra_inj and has_pre_change:
                for bk, dt_v in extra_inj.items():
                    dt_t = dt_v if (dt_v.device == dev_k and dt_v.dtype == dt_k) else dt_v.to(device=dev_k, dtype=dt_k)
                    new_inj[bk] = dt_t if bk not in new_inj else (new_inj[bk] + dt_t)
            if env_d and new_pre:
                if new_svs and all(
                    (_is_large_vec_ema_expr(c.expr, self.orig.out) or c.name in new_svs)
                    for c in new_pre
                ):
                    env_next = dict(env_d)
                    for c in new_pre:
                        if c.name in new_svs:
                            env_next[c.name] = new_svs[c.name]
                else:
                    env_next = {}
            else:
                env_next = env_d
            self._base_inject_cache[cache_k] = (
                x_cpu, cver_cur, mver_cur, n_cur, last_cid, env_next, new_inj,
            )

    def compose_cached_env_and_inject(
        self,
        x_target: torch.Tensor,
        parts: list[tuple[torch.Tensor, int, int]],
        *,
        max_one_hot: int = 64,
        inj_dev: torch.device | None = None,
        inj_dt: torch.dtype | None = None,
    ) -> bool:
        """Compose `(env, base_inject)` for `x_target` by slicing/concatenating already-cached `parts`
        `(x_part, start_b, end_b)` with 0 symbolic evals and 0 bridge evals."""
        if not parts:
            return False
        dev_t = inj_dev if inj_dev is not None else torch.device("cpu")
        dt_t = inj_dt if inj_dt is not None else torch.float32
        ckey_t, x_cpu_t = _tensor_content_key(x_target)
        n_cur = len(self.circuits)
        last_cid = id(self.circuits[-1]) if self.circuits else 0
        cver_cur = self._circuits_version
        mver_cur = self._merge_version
        cache_k = (ckey_t, max_one_hot, str(dev_t), str(dt_t))

        # Already cached (either exact hit or incrementally updatable) -> nothing to do!
        ent_t = self._base_inject_cache.get(cache_k)
        if ent_t is not None:
            if (ent_t[1] == cver_cur and ent_t[3] == n_cur and ent_t[4] == last_cid) or (
                0 < ent_t[3] <= n_cur
                and id(self.circuits[ent_t[3] - 1]) == ent_t[4]
                and (ent_t[2] == mver_cur or (ent_t[2] < mver_cur and ent_t[2] >= self._merge_deltas_min_mver))
            ):
                return True

        part_keys: list[tuple[tuple[bytes, tuple[int, ...], str], int, int, int]] = []
        for x_p, s_p, e_p in parts:
            ck_p, _ = _tensor_content_key(x_p)
            part_keys.append((ck_p, int(s_p), int(e_p), int(x_p.shape[0])))

        # 1. Compose `_env_cache` for `x_target` if every part is already cached at current `pre_sig`
        pre_sig = self._pre_env_sig()
        env_composed: dict[str, Any] = {}
        env_ent_t = self._env_cache.get(ckey_t)
        if env_ent_t is not None and env_ent_t[0] == pre_sig:
            env_composed = env_ent_t[1]
        else:
            part_envs: list[tuple[dict[str, Any], int, int]] = []
            all_env_ok = True
            for ck_p, s_p, e_p, _ in part_keys:
                pe = self._env_cache.get(ck_p)
                if pe is None or pe[0] != pre_sig:
                    all_env_ok = False
                    break
                part_envs.append((pe[1], s_p, e_p))
            if all_env_ok and part_envs:
                keys0 = set(part_envs[0][0].keys())
                if all(set(pe_d.keys()) == keys0 for pe_d, _, _ in part_envs[1:]):
                    comp_e: dict[str, Any] = {}
                    ok_e = True
                    for k_e in keys0:
                        v0 = part_envs[0][0][k_e]
                        if isinstance(v0, shrdlu.StreamVal):
                            if not all(isinstance(pe_d[k_e], shrdlu.StreamVal) for pe_d, _, _ in part_envs):
                                ok_e = False
                                break
                            sv_c = _compose_stream_val([(pe_d[k_e], s_p, e_p) for pe_d, s_p, e_p in part_envs])
                            if sv_c is None:
                                ok_e = False
                                break
                            comp_e[k_e] = sv_c
                        else:
                            comp_e[k_e] = v0
                    if ok_e:
                        _lru_put(self._env_cache, ckey_t, (pre_sig, comp_e), _ENV_CACHE_MAX_ENTRIES)
                        _evict_byte_budget(
                            self._env_cache,
                            _ENV_CACHE_MAX_ENTRIES,
                            _ENV_CACHE_MAX_GPU_BYTES,
                            _ENV_CACHE_MAX_CPU_BYTES,
                        )
                        env_composed = comp_e

        if not self.circuits:
            return bool(env_composed)

        # 2. Compose `_base_inject_cache` for `x_target` if every part has an up-to-date inject entry
        part_injs: list[tuple[dict[tuple[int, str], torch.Tensor], int, int, int]] = []
        for ck_p, s_p, e_p, b_p in part_keys:
            best_inj: dict[tuple[int, str], torch.Tensor] | None = None
            # Prefer exact (dev_t, dt_t) match first
            exact_ent = self._base_inject_cache.get((ck_p, max_one_hot, str(dev_t), str(dt_t)))
            if (
                exact_ent is not None
                and exact_ent[1] == cver_cur
                and exact_ent[2] == mver_cur
                and exact_ent[3] == n_cur
                and exact_ent[4] == last_cid
            ):
                best_inj = exact_ent[6]
            else:
                for k_cand, e_cand in self._base_inject_cache.items():
                    if (
                        k_cand[0] == ck_p
                        and k_cand[1] == max_one_hot
                        and e_cand[1] == cver_cur
                        and e_cand[2] == mver_cur
                        and e_cand[3] == n_cur
                        and e_cand[4] == last_cid
                    ):
                        best_inj = e_cand[6]
                        break
            if best_inj is None:
                return False
            part_injs.append((best_inj, s_p, e_p, b_p))

        all_sites: set[tuple[int, str]] = set()
        for inj_p, _, _, _ in part_injs:
            all_sites.update(inj_p.keys())

        inj_composed: dict[tuple[int, str], torch.Tensor] = {}
        for sk in all_sites:
            slices: list[torch.Tensor] = []
            for inj_p, s_p, e_p, b_p in part_injs:
                t_p = inj_p.get(sk)
                if t_p is None:
                    return False
                if t_p.ndim >= 1 and int(t_p.shape[0]) == b_p:
                    sl_t = t_p[s_p:e_p]
                elif t_p.ndim >= 1 and int(t_p.shape[0]) == 1:
                    sl_t = t_p.expand(e_p - s_p, *t_p.shape[1:])
                else:
                    return False
                slices.append(sl_t if (sl_t.device == dev_t and sl_t.dtype == dt_t) else sl_t.to(device=dev_t, dtype=dt_t))
            inj_composed[sk] = slices[0].contiguous() if len(slices) == 1 else torch.cat(slices, dim=0)

        _lru_put(
            self._base_inject_cache,
            cache_k,
            (x_cpu_t, cver_cur, mver_cur, n_cur, last_cid, env_composed, inj_composed),
            _BASE_INJECT_MAX_ENTRIES,
        )
        _evict_byte_budget(
            self._base_inject_cache,
            _BASE_INJECT_MAX_ENTRIES,
            _BASE_INJECT_MAX_GPU_BYTES,
            _BASE_INJECT_MAX_CPU_BYTES,
            exclude_from=self._env_cache,
        )
        return True

    def commit_circuit(
        self,
        cand: PeeledCircuit,
        *,
        weight_deltas: dict[tuple[int, str, int | None], np.ndarray] | dict[str, np.ndarray] | list[tuple[str, np.ndarray]] | None = None,
        encode_token: Callable[[str], list[int]] | None = None,
        _update_inject_cache: bool = True,
    ) -> tuple[PeeledCircuit, bool]:
        """Commit `cand` into `self.circuits`, merging cross-layer canonical duplicates cleanly.

        When `weight_deltas` is provided (either `{(l, sub, idx): dw_o}` or per-unit `(u_name, dw_o)`),
        subtracts `dw_o` from `ly.ov[h, ch, 2]` / `ly.mlp[u, 2]` in-place on `self.remainder` (zeroing
        any residual row with L2 norm `< 1e-5`).

        When an existing circuit `c_exist` has identical `shrdlu_opt._canonical_key(expr)` and `peel_mode`,
        merges units, bridges (summing `W` and `b` for matching `(layer, sublayer, feat_kind, W.shape)`),
        `bank_dof`, unit-weighted `subspace_r2`, and renamed `score_exprs` into `c_exist`.
        Returns `(committed_circuit, was_merged)`.
        """
        cand.def_head = "define"
        if weight_deltas:
            touched_wd, _ = _apply_weight_deltas_inplace(self._remainder, weight_deltas)
            self._bump_rr_cache()
            if touched_wd:
                self.invalidate_remainder_units(touched_layers=touched_wd)
        for br_i in cand.bridges:
            if br_i.proj is not None:
                br_i.proj = self._intern_proj(br_i.proj)
        self._ensure_circuit_indexes()
        peeled_valid = self._peeled_sig == self._peeled_cache_sig()
        ck = shrdlu_opt._canonical_key(cand.expr)
        cand_is_pd = _is_post_draft(cand)
        cand_dt_key = tuple(sorted(set(int(t) for t in cand.draft_trig))) if cand_is_pd else ()
        cand_pred_key = shrdlu_opt._canonical_key(cand.pred_in_expr) if (cand_is_pd and cand.pred_in_expr is not None) else None
        cand_mp_key = (cand.draft_stat_kind, cand.draft_margin_pred) if (cand_is_pd and cand.draft_margin_pred is not None) else None
        lookup_ck = (
            (True, cand.kind, cand_dt_key, cand_pred_key, cand_mp_key, ck)
            if cand_is_pd
            else (False, cand.peel_mode, ck)
        )

        def _maybe_invalidate_rr_for_cand() -> None:
            if _has_site_r_refine_bridges(cand):
                self._bump_rr_cache()
                return
            if not self._site_rr_inject_cache:
                return
            max_rr_idx = self._max_rr_site_idx()
            if max_rr_idx is None:
                return
            order = interp._site_order(self._remainder.n_layers, self._remainder.mlp_dim)
            cand_idxs: list[int] = []
            for br_c in cand.bridges:
                if br_c.sublayer in ("attn", "mlp"):
                    cand_idxs.append(order.get(f"L{br_c.layer} {br_c.sublayer}", br_c.layer * 2 + (1 if br_c.sublayer == "mlp" else 0)))
            for u_c in cand.units:
                st_c = _unit_site(u_c, include_routers=True)
                if st_c is not None:
                    cand_idxs.append(order.get(f"L{st_c[0]} {st_c[1]}", st_c[0] * 2 + (1 if st_c[1] == "mlp" else 0)))
            if cand_idxs and min(cand_idxs) <= max_rr_idx:
                self._bump_rr_cache()

        target_idx: int | None = None
        if not cand_is_pd and isinstance(cand.expr, str):
            cand_nm_idx = self._circuit_by_name.get(cand.expr)
            if cand_nm_idx is not None and self.circuits[cand_nm_idx].peel_mode == cand.peel_mode:
                target_idx = cand_nm_idx
        if target_idx is None:
            target_idx = self._circuit_by_ck.get(lookup_ck)
        target: PeeledCircuit | None = self.circuits[target_idx] if target_idx is not None else None

        if target is None:
            new_idx = len(self.circuits)
            self.circuits.append(cand)
            if cand.gloss:
                self.glosses[cand.name] = cand.gloss
            if not cand_is_pd:
                self._circuit_by_name.setdefault(cand.name, new_idx)
            self._circuit_by_ck.setdefault(lookup_ck, new_idx)
            self._version += 1
            self._circuits_version += 1
            _maybe_invalidate_rr_for_cand()
            new_sig = self._circuits_sig()
            self._idx_sig = new_sig
            if peeled_valid:
                if cand.kind == "router":
                    for u in cand.units:
                        us = str(u).rstrip("+-")
                        if _parse_router_unit(us) is not None:
                            self._peeled_routers_cache.add(us)
                elif cand.peel_mode in ("operator", "subspace"):
                    for u in cand.units:
                        us = str(u).rstrip("+-")
                        if _unit_site(us) is not None:
                            rn = _unit_write_row_norm(self._remainder, us)
                            if rn is not None and rn < _WEIGHT_ZERO_TOL:
                                self._peeled_units_cache.add(us)
                else:
                    for u in cand.units:
                        us = str(u).rstrip("+-")
                        if _unit_site(us) is not None:
                            self._peeled_units_cache.add(us)
                self._peeled_sig = self._peeled_cache_sig()
            return cand, False

        assert target_idx is not None
        old_n = len(target.units)
        seen_u = set(target.units)
        new_u = [u for u in cand.units if u not in seen_u]
        target.units.extend(new_u)
        new_n = len(new_u)

        for br in cand.bridges:
            merged_br = False
            for ex_br in target.bridges:
                if (
                    ex_br.layer == br.layer
                    and ex_br.sublayer == br.sublayer
                    and ex_br.feat_kind == br.feat_kind
                    and ex_br.W.shape == br.W.shape
                ):
                    if br.feat_kind == "tok_proj":
                        if (
                            ex_br.basis == br.basis
                            and ex_br.proj is not None
                            and br.proj is not None
                            and ex_br.proj.shape == br.proj.shape
                            and bool(np.allclose(ex_br.proj, br.proj, atol=1e-6))
                        ):
                            ex_br.W = (ex_br.W.astype(np.float32) + br.W.astype(np.float32)).astype(np.float32)
                            ex_br.b = (ex_br.b.astype(np.float32) + br.b.astype(np.float32)).astype(np.float32)
                            ex_br._w_dir_cache = None
                            merged_br = True
                            break
                        continue
                    if br.feat_kind == "tok_scalar":
                        if ex_br.proj is not None and br.proj is not None:
                            if ex_br.proj.shape == br.proj.shape:
                                ex_br.proj = (ex_br.proj.astype(np.float32) + br.proj.astype(np.float32)).astype(np.float32)
                            else:
                                d_p = int(ex_br.b.shape[0])
                                eye_p = np.eye(d_p, dtype=np.float32)
                                p1 = (
                                    np.stack([float(ex_br.proj[0]) * eye_p, (float(ex_br.proj[1]) if ex_br.proj.size > 1 else 0.0) * eye_p], axis=0)
                                    if ex_br.proj.ndim == 1
                                    else ex_br.proj.astype(np.float32)
                                )
                                p2 = (
                                    np.stack([float(br.proj[0]) * eye_p, (float(br.proj[1]) if br.proj.size > 1 else 0.0) * eye_p], axis=0)
                                    if br.proj.ndim == 1
                                    else br.proj.astype(np.float32)
                                )
                                ex_br.proj = (p1 + p2).astype(np.float32)
                            ex_br.W = (ex_br.W.astype(np.float32) + br.W.astype(np.float32)).astype(np.float32)
                            ex_br.b = (ex_br.b.astype(np.float32) + br.b.astype(np.float32)).astype(np.float32)
                            ex_br._w_dir_cache = None
                            merged_br = True
                            break
                        continue
                    if ex_br.proj is not None or br.proj is not None:
                        if not (
                            ex_br.proj is not None
                            and br.proj is not None
                            and ex_br.proj.shape == br.proj.shape
                            and bool(np.allclose(ex_br.proj, br.proj, atol=1e-6))
                        ):
                            continue
                    ex_br.W = (ex_br.W.astype(np.float32) + br.W.astype(np.float32)).astype(np.float32)
                    ex_br.b = (ex_br.b.astype(np.float32) + br.b.astype(np.float32)).astype(np.float32)
                    ex_br._w_dir_cache = None
                    merged_br = True
                    break
            if not merged_br:
                target.bridges.append(
                    SiteBridge(
                        layer=br.layer,
                        sublayer=br.sublayer,
                        feat_kind=br.feat_kind,
                        domain=br.domain,
                        W=br.W.astype(np.float32).copy(),
                        b=br.b.astype(np.float32).copy(),
                        proj=self._intern_proj(br.proj),
                        basis=br.basis,
                    )
                )

        target.bank_dof += int(cand.bank_dof)
        tot_u = old_n + new_n
        if tot_u > 0:
            target.subspace_r2 = round(
                (float(target.subspace_r2) * old_n + float(cand.subspace_r2) * new_n) / float(tot_u),
                4,
            )
            if target.peel_mode != "unit":
                target.peeled_energy_frac = round(
                    min(1.0, (float(target.peeled_energy_frac) * old_n + float(cand.peeled_energy_frac) * len(cand.units)) / float(tot_u)),
                    4,
                )

        if cand.score_exprs:
            rename_map = {cand.name: target.name} if cand.name != target.name else {}
            existing_rks = {_expr_dedup_key(r) for r in target.score_exprs}
            for r in cand.score_exprs:
                r_ren = (
                    shrdlu_opt._rename_expr(shrdlu_opt._deep_copy_expr(r), rename_map)
                    if rename_map
                    else shrdlu_opt._deep_copy_expr(r)
                )
                rk = _expr_dedup_key(r_ren)
                if rk not in existing_rks:
                    existing_rks.add(rk)
                    target.score_exprs.append(r_ren)

        old_cver = self._circuits_version
        self._version += 1
        self._circuits_version += 1
        self._merge_version += 1
        _maybe_invalidate_rr_for_cand()
        cver_new = self._circuits_version
        mver_new = self._merge_version
        n_cur = len(self.circuits)
        last_cid = id(self.circuits[-1])
        new_sig = self._circuits_sig()
        self._idx_sig = new_sig
        if peeled_valid:
            if target.kind == "router":
                for u in new_u:
                    us = str(u).rstrip("+-")
                    if _parse_router_unit(us) is not None:
                        self._peeled_routers_cache.add(us)
            elif target.peel_mode in ("operator", "subspace"):
                for u in cand.units:
                    us = str(u).rstrip("+-")
                    if _unit_site(us) is not None:
                        rn = _unit_write_row_norm(self._remainder, us)
                        if rn is not None and rn < _WEIGHT_ZERO_TOL:
                            self._peeled_units_cache.add(us)
            else:
                for u in new_u:
                    us = str(u).rstrip("+-")
                    if _unit_site(us) is not None:
                        self._peeled_units_cache.add(us)
            self._peeled_sig = self._peeled_cache_sig()

        br_delta_copies: list[SiteBridge] = (
            [
                SiteBridge(
                    layer=br.layer,
                    sublayer=br.sublayer,
                    feat_kind=br.feat_kind,
                    domain=br.domain,
                    W=br.W.astype(np.float32).copy(),
                    b=br.b.astype(np.float32).copy(),
                    proj=(br.proj.astype(np.float32).copy() if br.proj is not None else None),
                    basis=br.basis,
                )
                for br in cand.bridges
            ]
            if (not cand_is_pd and cand.bridges)
            else []
        )
        self._merge_deltas.append((cver_new, mver_new, target_idx, target.name, br_delta_copies))
        if len(self._merge_deltas) > 2048:
            ev_d = self._merge_deltas.pop(0)
            self._merge_deltas_min_mver = max(self._merge_deltas_min_mver, ev_d[1])

        if _update_inject_cache:
            # O(1) additive update on live `_base_inject_cache` entries (no `shrdlu.eval_program` re-run!)
            for cache_k, ent in list(self._base_inject_cache.items()):
                x_cpu, cver_e, _, n_old, last_old, env_d, inj_d = ent
                if cver_e != old_cver or n_old != n_cur or last_old != last_cid:
                    continue
                if not br_delta_copies:
                    self._base_inject_cache[cache_k] = (
                        x_cpu, cver_new, mver_new, n_cur, last_cid, env_d, inj_d,
                    )
                    continue
                _, max_oh_k, dev_s, dt_s = cache_k
                dev_k, dt_k = self._parse_cache_dev_dt(dev_s, dt_s)
                try:
                    if not env_d:
                        env_d = self._get_cached_env(x_cpu, encode_token=encode_token)
                    delta_by_site, ok_add = _eval_bridges_by_site(
                        [(target.name, target.expr, br_delta_copies)],
                        self.orig, x_cpu, env_d,
                        max_one_hot=max_oh_k, dev_t=dev_k, dt_t=dt_k,
                        encode_token=encode_token,
                        tokenizer=self.tokenizer,
                    )
                except ValueError:
                    self._base_inject_cache.pop(cache_k, None)
                    continue
                if ok_add:
                    new_inj = dict(inj_d)
                    for bk, dt_t in delta_by_site.items():
                        new_inj[bk] = dt_t if bk not in new_inj else (new_inj[bk] + dt_t)
                    self._base_inject_cache[cache_k] = (
                        x_cpu, cver_new, mver_new, n_cur, last_cid, env_d, new_inj,
                    )

        return target, True

    @property
    def peeled_units(self) -> set[str]:
        """Strictly counts peeled OV + MLP units (never inflated by non-zeroed router records)."""
        self._ensure_peeled_caches()
        return set(self._peeled_units_cache)

    @property
    def peeled_routers(self) -> set[str]:
        """Set of Block AttnRes router units recorded as symbolic `router` circuits."""
        self._ensure_peeled_caches()
        return set(self._peeled_routers_cache)

    @property
    def router_circuits(self) -> int:
        return sum(1 for c in self.circuits if c.kind == "router")

    @property
    def remainder_units(self) -> int:
        if self._remainder_units_cache is None:
            self._remainder_units_cache = _count_ov_mlp_units(self._remainder)
        return self._remainder_units_cache

    @property
    def live_after_simplify_units(self) -> int:
        return max(1, self._total_orig_units - self.simplified_removed_units)

    @property
    def peeled_fraction(self) -> float:
        self._ensure_peeled_caches()
        return round(len(self._peeled_units_cache) / self.live_after_simplify_units, 4)

    @property
    def peeled_of_orig(self) -> float:
        self._ensure_peeled_caches()
        return round(len(self._peeled_units_cache) / max(1, self._total_orig_units), 4)

    @property
    def explained_fraction(self) -> float:
        self._ensure_peeled_caches()
        return round(
            min(1.0, (self.simplified_removed_units + len(self._peeled_units_cache)) / max(1, self._total_orig_units)),
            4,
        )

    @property
    def total_explained_fraction(self) -> float:
        """Fraction of ALL units (OV + MLP + Q + K + bGDN alpha/beta controls) removed or peeled."""
        rem_all = _count_all_units(self._remainder)
        return round(max(0.0, min(1.0, 1.0 - rem_all / max(1, self._total_orig_all_units))), 4)

    @property
    def hole_fraction(self) -> float:
        return round(self.remainder_units / max(1, self._total_orig_units), 4)

    def stats(self) -> dict[str, Any]:
        """Return honest accounting of unit, operator, and subspace peels in this checkpoint."""
        op_peels = sum(1 for c in self.circuits if c.peel_mode == "operator")
        sub_peels = sum(1 for c in self.circuits if c.peel_mode == "subspace")
        unit_peels = sum(1 for c in self.circuits if c.peel_mode == "unit" and c.kind != "router")
        peeled_energy_units = sum(
            len(c.units) * float(c.peeled_energy_frac)
            for c in self.circuits
            if c.kind != "router"
        )
        return {
            "n_circuits": len(self.circuits),
            "unit_peels": unit_peels,
            "operator_peels": op_peels,
            "subspace_peels": sub_peels,
            "router_circuits": self.router_circuits,
            "peeled_units": len(self.peeled_units),
            "peeled_routers": len(self.peeled_routers),
            "peeled_energy_units": round(float(peeled_energy_units), 4),
            "remainder_units": self.remainder_units,
            "total_units": self._total_orig_units,
            "simplified_removed_units": self.simplified_removed_units,
            "peeled_fraction": self.peeled_fraction,
            "peeled_of_orig": self.peeled_of_orig,
            "explained_fraction": self.explained_fraction,
            "total_explained_fraction": self.total_explained_fraction,
            "hole_fraction": self.hole_fraction,
        }

    def simplify_initial(
        self,
        x_cal: torch.Tensor,
        *,
        cfg: PeelConfig | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        """Run tight `simplify.simplify` on `self.remainder` ONCE before peeling begins.

        Keeps `self.orig` 100% untouched and accounts for `simplified_removed_units` separately
        from `peeled_units` so simplification is never conflated with symbolic `.shrdlu` peeling.
        """
        t0 = time.perf_counter()
        before_u = self.remainder_units
        if (
            self.simplified_first_done
            or self.round_idx != 0
            or self.circuits
            or self.remainder.n_layers == 0
            or before_u == 0
        ):
            self.simplified_first_done = True
            return {
                "skipped": True,
                "raw_units": before_u,
                "simplified_units": before_u,
                "removed_ov_mlp": 0,
                "kl": 0.0,
                "tail_kl": 0.0,
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }

        pcfg = _resolve_peel_cfg(cfg, self.orig)
        dev, dt = resolve_eval_device_dtype(
            device or pcfg.device,
            dtype or pcfg.dtype,
            fallback_device=x_cal.device,
            work_size=x_cal.numel() * self.orig.d,
        )
        max_kl_eff, max_tail_eff = _effective_simplify_budgets(pcfg, self.orig)

        cal_b = min(int(x_cal.shape[0]), max(1, int(pcfg.chunk_size)))
        s_res = simp_mod.simplify(
            self.remainder,
            x_cal[:cal_b],
            max_kl=max_kl_eff,
            max_tail_kl=max_tail_eff,
            min_score=pcfg.simplify_min_score,
            scalar=(self.orig.out == 1),
            max_rounds=max(1, int(pcfg.simplify_max_rounds)),
            prune_width=False,
            device=dev,
            dtype=dt,
        )
        after_u = _count_ov_mlp_units(s_res.listing)
        removed = max(0, before_u - after_u)
        self.remainder = s_res.listing
        self.simplified_removed_units = removed
        self.simplified_first_done = True
        self._base_inject_cache.clear()
        out_s: dict[str, Any] = {
            "skipped": False,
            "raw_units": int(s_res.report["raw"]["units"]),
            "simplified_units": int(s_res.report["simplified"]["units"]),
            "raw_ov_mlp": before_u,
            "simplified_ov_mlp": after_u,
            "removed_ov_mlp": removed,
            "kl": float(s_res.report.get("kl") or 0.0),
            "tail_kl": float(s_res.report.get("tail_kl") or 0.0),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        if self.orig.out == 1 and s_res.report.get("score") is not None:
            out_s["score"] = float(s_res.report["score"])
        return out_s

    def build_program(self, *, simplify: bool = True, seq_len: int | None = None) -> shrdlu.Program:
        """Assemble the current standalone pure shrdlu v4 `.shrdlu` program from committed circuits."""
        body: list[Any] = []
        names: list[str] = []
        base_score_terms: list[Any] = []
        refine_rules_raw: list[Any] = []
        for c in self.circuits:
            if _is_post_draft(c):
                r_list = c.score_exprs if c.score_exprs else (
                    [c.expr] if _is_v4_score_expr(c.expr) else []
                )
                for r in r_list:
                    refine_rules_raw.append(shrdlu_opt._deep_copy_expr(r))
                continue
            body.append(["define", c.name, shrdlu_opt._deep_copy_expr(c.expr)])
            names.append(c.name)
            base_score_terms.extend(c.score_exprs)

        rem_live = self.remainder_units
        bound_now = set(names) | {"in", "out", "x", "pos", "n"}
        all_score_terms = base_score_terms + list(self.score_exprs)

        refine_rules: list[Any] = []
        if refine_rules_raw:
            seen_rrk: set[tuple[Any, ...]] = set()
            bound_ref = bound_now | {"draft", "top", "draft-margin", "draft-entropy"}
            for r in refine_rules_raw:
                refs_r: set[str] = set()
                shrdlu_opt._collect_free_refs(r, refs_r)
                if refs_r <= bound_ref:
                    rk = _expr_dedup_key(r)
                    if rk not in seen_rrk:
                        seen_rrk.add(rk)
                        refine_rules.append(shrdlu_opt._deep_copy_expr(r))

        can_be_none = False
        if self.final_expr is not None and rem_live == 0 and not refine_rules:
            body.append(shrdlu_opt._deep_copy_expr(self.final_expr))
            can_be_none = ledger_mod._expr_may_be_none(self.final_expr)
        elif self.orig.vocab is not None and self.orig.out > 1 and (all_score_terms or refine_rules or rem_live > 0):
            terms: list[Any] = []
            seen_rk: set[tuple[Any, ...]] = set()
            for r in all_score_terms:
                refs: set[str] = set()
                shrdlu_opt._collect_free_refs(r, refs)
                if refs <= bound_now:
                    rk = _expr_dedup_key(r)
                    if rk not in seen_rk:
                        seen_rk.add(rk)
                        terms.append(shrdlu_opt._deep_copy_expr(r))
            if rem_live > 0 or not terms:
                hole_in = names[-16:] if names else ["in"]
                terms.append(ledger_mod._hole_expr(hole_in, ["vec", "out"]))
            draft_expr = ledger_mod._score_sum_expr(terms)
            if refine_rules:
                body.append(["define", "draft", draft_expr])
                body.append(["define", "top", ["argmax", "draft"]])
                ref_refs_all: set[str] = set()
                for rr_ex in refine_rules:
                    shrdlu_opt._collect_free_refs(rr_ex, ref_refs_all)
                if "draft-margin" in ref_refs_all:
                    body.append([
                        "define",
                        "draft-margin",
                        [
                            "-",
                            ["ref", "draft", "top"],
                            [
                                "max",
                                [
                                    "-",
                                    "draft",
                                    ["*", ["one-hot", "top"], ["+", 1, ["-", ["ref", "draft", "top"], ["min", "draft"]]]],
                                ],
                            ],
                        ],
                    ])
                if "draft-entropy" in ref_refs_all:
                    body.append([
                        "define",
                        "draft-entropy",
                        [
                            "let",
                            [["d", ["-", ["ref", "draft", "top"], "draft"]]],
                            ["-", ["+", ["/", 1.0, ["+", 1.0, ["*", "d", "d"]]]], 1.0],
                        ],
                    ])
                final_score = ledger_mod._score_sum_expr(refine_rules, init="draft")
                if self.temp_scale is not None and abs(float(self.temp_scale) - 1.0) > 1e-6:
                    body.append(["*", final_score, float(self.temp_scale)])
                else:
                    body.append(final_score)
            elif self.temp_scale is not None and abs(float(self.temp_scale) - 1.0) > 1e-6:
                body.append(["*", draft_expr, float(self.temp_scale)])
            else:
                body.append(draft_expr)
        else:
            hole_in = names[-16:] if names else (["in"] if self.orig.vocab is not None else ["x"])
            hole_type: Any = "real" if self.orig.out == 1 else ["vec", "out"]
            body.append(ledger_mod._hole_expr(hole_in, hole_type))

        prog = ledger_mod._make_program(
            self.orig,
            int(seq_len if seq_len is not None else self.orig.n),
            body,
            tokenizer=self.tokenizer,
            can_be_none=can_be_none,
        )
        if simplify:
            # Never prune committed circuits that are still feeding sidecar bridges into `remainder`.
            prog = shrdlu_opt.simplify_shrdlu(
                prog,
                prune_dead=(rem_live == 0),
                dedup_bindings=(rem_live == 0),
                fold_constants=True,
            )
        return prog

    def _section_headers_for_program(self, prog: shrdlu.Program) -> dict[str, str]:
        """Build a concrete `{binding_name: section_label}` map for `shrdlu_opt.prettify_shrdlu`."""
        sec_map: dict[str, str] = {}
        first_circuit_marked = False
        for stmt in prog.body:
            if not (isinstance(stmt, list) and len(stmt) == 3 and stmt[0] == "define"):
                continue
            nm = str(stmt[1])
            if nm == "draft":
                sec_map[nm] = "Draft logits"
            elif nm == "top":
                sec_map[nm] = "Post-draft refinement"
            elif not first_circuit_marked:
                sec_map[nm] = "Extracted circuits"
                first_circuit_marked = True
        return sec_map

    def format_program(self, *, simplify: bool = True, sections: bool = True) -> str:
        prog = self.build_program(simplify=simplify)
        sec_dict = self._section_headers_for_program(prog) if sections else None
        return shrdlu_opt.prettify_shrdlu(prog, glosses=self.glosses or None, sections=sec_dict or None)

    def format_bridges_etaoin(self) -> str:
        """Human-readable `etaoin`-style s-expression manifest of active sidecar bridges."""
        lines = [f"(bridges (arch {self.orig.arch}) (d {self.remainder.d}) (peeled {len(self.circuits)}) (rem-units {self.remainder_units})"]
        for c in self.circuits:
            u_str = " ".join(f'"{u}"' for u in c.units[:8])
            if len(c.units) > 8:
                u_str += f' "...+{len(c.units) - 8}"'
            sites = " ".join(
                f"(at L{b.layer} {b.sublayer} {b.feat_kind}"
                f"{(' ' + b.basis) if (b.feat_kind == 'tok_proj' and b.basis != 'W_E') else ''} "
                f"{b.W.shape[0]}x{b.W.shape[1]})"
                for b in c.bridges
            )
            mode_str = f" (mode {c.peel_mode} {c.peeled_energy_frac:.3f})" if c.peel_mode != "unit" else ""
            lines.append(
                f"  (bridge {c.name} (kind {c.kind}) (source {c.source}) (round {c.round_added}){mode_str} "
                f"(dof {c.expr_dof}/{c.bank_dof}) {sites} (units {u_str}))"
            )
        return "\n".join(lines) + ")\n"

    def _pre_env_sig(
        self,
        pre_circs: list[PeeledCircuit] | None = None,
    ) -> tuple[tuple[str, tuple[Any, ...]], ...]:
        """Exact `(name, expr_key)` signature for pre-draft circuits so mutated exprs never hit stale env cache."""
        circs = [c for c in self.circuits if not _is_post_draft(c)] if pre_circs is None else pre_circs
        return tuple((c.name, _expr_dedup_key(c.expr)) for c in circs)

    def _get_cached_env(
        self,
        x: torch.Tensor,
        *,
        encode_token: Callable[[str], list[int]] | None = None,
        _ckey_xcpu: tuple[tuple[bytes, tuple[int, ...], str], torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Return decoupled symbolic `env` for all pre-draft `self.circuits` on `x` (immune to bridge edits/merges)."""
        pre_circs = [c for c in self.circuits if not _is_post_draft(c)]
        pre_sig = self._pre_env_sig(pre_circs)
        v_sz = self.orig.vocab if self.orig.vocab is not None else self.orig.out
        out_sz = self.orig.out
        ek, x_cpu = _ckey_xcpu if _ckey_xcpu is not None else _tensor_content_key(x)
        ent = _lru_get(self._env_cache, ek)
        if ent is not None:
            old_sig, env_old = ent
            if old_sig == pre_sig:
                return env_old
            if len(old_sig) < len(pre_sig) and pre_sig[: len(old_sig)] == old_sig:
                new_circs = pre_circs[len(old_sig) :]
                inc_body: list[Any] = [
                    ["define", c.name, c.expr]
                    for c in new_circs
                    if not _is_large_vec_ema_expr(c.expr, out_sz)
                ]
                if not inc_body:
                    env_new = env_old
                else:
                    inc_body.append(0)
                    p_inc = ledger_mod._make_program(
                        self.orig, int(x_cpu.shape[1]), inc_body, tokenizer=self.tokenizer,
                    )
                    inc_dt = (
                        torch.float32
                        if (int(x_cpu.shape[0]) * int(x_cpu.shape[1]) * int(x_cpu.shape[1]) > 2_000_000)
                        else torch.float64
                    )
                    env_new = shrdlu.eval_program(
                        p_inc, x_cpu, encode_token=encode_token, vocab_size=v_sz,
                        dtype=inc_dt,
                        initial_env=(env_old if env_old else None), skip_check=True,
                    ).env
                _lru_put(self._env_cache, ek, (pre_sig, env_new), _ENV_CACHE_MAX_ENTRIES)
                _evict_byte_budget(
                    self._env_cache,
                    _ENV_CACHE_MAX_ENTRIES,
                    _ENV_CACHE_MAX_GPU_BYTES,
                    _ENV_CACHE_MAX_CPU_BYTES,
                )
                return env_new

        prog = self.build_program(simplify=False, seq_len=int(x_cpu.shape[1]))
        ev = _call_eval_bindings_env(
            prog, x_cpu, encode_token=encode_token, vocab_size=v_sz,
        )
        _lru_put(self._env_cache, ek, (pre_sig, ev.env), _ENV_CACHE_MAX_ENTRIES)
        _evict_byte_budget(
            self._env_cache,
            _ENV_CACHE_MAX_ENTRIES,
            _ENV_CACHE_MAX_GPU_BYTES,
            _ENV_CACHE_MAX_CPU_BYTES,
        )
        return ev.env

    def _get_cached_env_and_inject(
        self,
        x: torch.Tensor,
        *,
        max_one_hot: int = 64,
        encode_token: Callable[[str], list[int]] | None = None,
        inj_dev: torch.device | None = None,
        inj_dt: torch.dtype | None = None,
        need_env: bool = False,
    ) -> tuple[dict[str, Any], dict[tuple[int, str], torch.Tensor]]:
        """Evaluate or reuse cached `(env_dict, base_inject)` for `self.circuits` on `x`."""
        dev_t = inj_dev if inj_dev is not None else torch.device("cpu")
        dt_t = inj_dt if inj_dt is not None else torch.float32
        if not self.circuits:
            if not need_env:
                return {}, {}
            return self._get_cached_env(x, encode_token=encode_token), {}

        ckey, x_cpu = _tensor_content_key(x)
        n_cur = len(self.circuits)
        last_cid = id(self.circuits[-1])
        cver_cur = self._circuits_version
        mver_cur = self._merge_version
        cache_k = (
            ckey,
            max_one_hot,
            str(dev_t),
            str(dt_t),
        )
        cached_ent = _lru_get(self._base_inject_cache, cache_k)
        can_hit = (
            cached_ent is not None
            and cached_ent[1] == cver_cur
            and cached_ent[3] == n_cur
            and cached_ent[4] == last_cid
        )
        can_inc = (
            cached_ent is not None
            and 0 < cached_ent[3] <= n_cur
            and id(self.circuits[cached_ent[3] - 1]) == cached_ent[4]
            and (
                cached_ent[2] == mver_cur
                or (cached_ent[2] < mver_cur and cached_ent[2] >= self._merge_deltas_min_mver)
            )
        )
        if can_hit:
            assert cached_ent is not None
            env_h, inj_h = cached_ent[5], cached_ent[6]
            if need_env and not env_h:
                env_h = self._get_cached_env(x, encode_token=encode_token, _ckey_xcpu=(ckey, x_cpu))
                _lru_put(
                    self._base_inject_cache,
                    cache_k,
                    (x_cpu, cver_cur, mver_cur, n_cur, last_cid, env_h, inj_h),
                    _BASE_INJECT_MAX_ENTRIES,
                )
                _evict_byte_budget(
                    self._base_inject_cache,
                    _BASE_INJECT_MAX_ENTRIES,
                    _BASE_INJECT_MAX_GPU_BYTES,
                    _BASE_INJECT_MAX_CPU_BYTES,
                    exclude_from=self._env_cache,
                )
            return env_h, inj_h

        if can_inc:
            assert cached_ent is not None
            _, _, mver_old, n_old, _, env_old, inj_old = cached_ent
            new_circs = [c for c in self.circuits[n_old:] if not _is_post_draft(c)]
            inc_items: list[tuple[str, Any, list[SiteBridge]]] = [
                (c.name, c.expr, c.bridges) for c in new_circs if c.bridges
            ]
            if mver_old < mver_cur:
                for _, mver_d, t_idx, t_nm, brs_d in self._merge_deltas:
                    if mver_d > mver_old and t_idx < n_old and brs_d:
                        inc_items.append((t_nm, self.circuits[t_idx].expr, brs_d))
            need_env_inc = bool(inc_items) or bool(new_circs) or (need_env and not env_old)
            env_new = (
                self._get_cached_env(x, encode_token=encode_token, _ckey_xcpu=(ckey, x_cpu))
                if need_env_inc
                else env_old
            )
            base_inject: dict[tuple[int, str], torch.Tensor] = dict(inj_old)
            if inc_items:
                delta_by_site, _ = _eval_bridges_by_site(
                    inc_items, self.orig, x_cpu, env_new,
                    max_one_hot=max_one_hot, dev_t=dev_t, dt_t=dt_t,
                    encode_token=encode_token, tokenizer=self.tokenizer,
                )
                for key, delta_t in delta_by_site.items():
                    if key not in base_inject:
                        base_inject[key] = delta_t
                    else:
                        base_inject[key] = base_inject[key] + delta_t
            _lru_put(
                self._base_inject_cache,
                cache_k,
                (x_cpu, cver_cur, mver_cur, n_cur, last_cid, env_new, base_inject),
                _BASE_INJECT_MAX_ENTRIES,
            )
            _evict_byte_budget(
                self._base_inject_cache,
                _BASE_INJECT_MAX_ENTRIES,
                _BASE_INJECT_MAX_GPU_BYTES,
                _BASE_INJECT_MAX_CPU_BYTES,
                exclude_from=self._env_cache,
            )
            return env_new, base_inject

        pre_circs = [c for c in self.circuits if not _is_post_draft(c)]
        env_fresh: dict[str, Any] = {}
        base_inject = {}
        if pre_circs or need_env:
            env_fresh = self._get_cached_env(x, encode_token=encode_token, _ckey_xcpu=(ckey, x_cpu))
            fresh_items = [(c.name, c.expr, c.bridges) for c in pre_circs if c.bridges]
            if fresh_items:
                base_inject, _ = _eval_bridges_by_site(
                    fresh_items, self.orig, x_cpu, env_fresh,
                    max_one_hot=max_one_hot, dev_t=dev_t, dt_t=dt_t,
                    encode_token=encode_token, tokenizer=self.tokenizer,
                )
        _lru_put(
            self._base_inject_cache,
            cache_k,
            (x_cpu, cver_cur, mver_cur, n_cur, last_cid, env_fresh, base_inject),
            _BASE_INJECT_MAX_ENTRIES,
        )
        _evict_byte_budget(
            self._base_inject_cache,
            _BASE_INJECT_MAX_ENTRIES,
            _BASE_INJECT_MAX_GPU_BYTES,
            _BASE_INJECT_MAX_CPU_BYTES,
            exclude_from=self._env_cache,
        )
        return env_fresh, base_inject

    def _eval_site_r_refine_injects(
        self,
        x: torch.Tensor,
        site_rr_circs: list[PeeledCircuit],
        *,
        base_inject: dict[tuple[int, str], torch.Tensor] | None = None,
        ablate: dict[str, torch.Tensor] | None = None,
        extra_inject: dict[tuple[int, str], torch.Tensor] | None = None,
        pred_masks_by_circ: dict[int, torch.Tensor | None] | None = None,
        prepared_rem: interp.PreparedListing | None = None,
        device: torch.device,
        dtype: torch.dtype,
        inj_dev: torch.device,
        inj_dt: torch.dtype,
        chunk_size: int | None = None,
        base_segments: list[tuple[int, int, interp.Run, int, int]] | None = None,
        max_resume_layer: int | None = None,
        max_resume_site: str | None = None,
        use_cache: bool = True,
    ) -> dict[tuple[int, str], torch.Tensor]:
        """Evaluate site-level `r-refine` & `r-confidence` bridges in ONE single `O(L)` pass across all sites.

        Steps site-by-site per chunk `(s:e)` via shallow prefix listings + `start_site` / `r_init` / `br_init`
        so all `S_rr` sites share one forward pass with `O(cs * T * d)` peak memory. Keys `top1_cache`
        by lightweight content digest of `br.proj`, and keys `_site_rr_inject_cache` on upstream-only
        `_rr_cache_version`.
        """
        if not site_rr_circs:
            return {}
        L_rem = self.remainder.n_layers
        order = interp._site_order(L_rem, self.remainder.mlp_dim)
        by_site: dict[tuple[int, str], list[tuple[PeeledCircuit, SiteBridge]]] = {}
        for c in site_rr_circs:
            for br in c.bridges:
                if br.sublayer in ("attn", "mlp"):
                    by_site.setdefault((br.layer, br.sublayer), []).append((c, br))
        if not by_site:
            return {}
        sorted_sites = sorted(
            by_site.keys(),
            key=lambda sk: order.get(f"L{sk[0]} {sk[1]}", sk[0] * 2 + (1 if sk[1] == "mlp" else 0)),
        )
        max_rr_idx = max(
            order.get(f"L{sk[0]} {sk[1]}", sk[0] * 2 + (1 if sk[1] == "mlp" else 0))
            for sk in sorted_sites
        )

        min_interv_idx: int | None = None
        if ablate:
            for k_ab in ablate:
                i_s = order.get(interp._site(str(k_ab)))
                if i_s is not None and (min_interv_idx is None or i_s < min_interv_idx):
                    min_interv_idx = i_s
        if extra_inject:
            for (li, ki) in extra_inject:
                if ki not in ("attn", "mlp"):
                    continue
                s_i = f"L{li} mlp" if (ki == "mlp" and self.remainder.mlp_dim > 0) else f"L{li} attn"
                i_s = order.get(s_i)
                if i_s is not None and (min_interv_idx is None or i_s < min_interv_idx):
                    min_interv_idx = i_s

        # Cacheable iff evaluating committed `self.circuits` with no intervention strictly before any site-rr site.
        self_cids = {id(c0) for c0 in self.circuits}
        rr_cids = tuple(id(c) for c in site_rr_circs)
        is_committed_set = len(site_rr_circs) <= len(self.circuits) and all(cid in self_cids for cid in rr_cids)
        can_cache = use_cache and is_committed_set and (min_interv_idx is None or min_interv_idx >= max_rr_idx)
        cache_k: tuple[Any, ...] | None = None
        if can_cache:
            ckey_rr, _ = _tensor_content_key(x)
            cache_k = (
                ckey_rr,
                self._rr_cache_version,
                rr_cids,
                str(inj_dev),
                str(inj_dt),
            )
            hit = _lru_get(self._site_rr_inject_cache, cache_k)
            if hit is not None:
                return hit

        B = int(x.shape[0])
        T_seq = int(x.shape[1])
        d_m = int(self.remainder.d)
        use_br = self.remainder.routing_block_size > 0
        W_U_dt = (
            prepared_rem.reads
            if prepared_rem is not None
            else torch.as_tensor(np.ascontiguousarray(self.remainder.reads), device=device, dtype=dtype)
        )
        cs = int(chunk_size) if (chunk_size is not None and chunk_size > 0) else B

        # Filter pre-draft `base_inject` to only attn/mlp keys (exclude "output" bridges)
        base_inj_sites: dict[tuple[int, str], torch.Tensor] = {
            k: v for k, v in (base_inject or {}).items() if k[1] in ("attn", "mlp")
        }

        # Check whether any site actually needs a forward pass (vs pure `base_segments` reuse on single site)
        max_site_idx: int | None = None
        if max_resume_layer is not None:
            if max_resume_layer < 0:
                max_site_idx = -1
            elif max_resume_layer < L_rem:
                max_site_idx = order.get(f"L{max_resume_layer} attn", max_resume_layer * 2)
            else:
                max_site_idx = order.get("output", L_rem * 2)
        if max_resume_site is not None:
            mrs_idx = order.get(max_resume_site)
            if mrs_idx is not None:
                max_site_idx = mrs_idx if max_site_idx is None else min(max_site_idx, mrs_idx)
        first_site_idx = order.get(
            f"L{sorted_sites[0][0]} {sorted_sites[0][1]}",
            sorted_sites[0][0] * 2 + (1 if sorted_sites[0][1] == "mlp" else 0),
        )
        need_prep = (len(sorted_sites) > 1) or (base_segments is None) or (
            min_interv_idx is not None and min_interv_idx < first_site_idx
        ) or (max_site_idx is not None and first_site_idx > max_site_idx)
        prep: interp.PreparedListing | None = prepared_rem
        if prep is None and need_prep:
            prep = interp.prepare_listing(self.remainder, device=device, dtype=dtype, logits_only=False)

        # Shallow prefix listing + PreparedListing cache per max layer `sl` (zero weight copies!)
        pref_cache: dict[int, tuple[asm.Listing, interp.PreparedListing]] = {}

        def _get_prefix_lst_prep(sl_end: int) -> tuple[asm.Listing, interp.PreparedListing]:
            nonlocal prep
            ent_p = pref_cache.get(sl_end)
            if ent_p is not None:
                return ent_p
            if prep is None:
                prep = interp.prepare_listing(self.remainder, device=device, dtype=dtype, logits_only=False)
            if sl_end >= L_rem - 1:
                pref_cache[sl_end] = (self.remainder, prep)
                return self.remainder, prep
            lst_p = copy.copy(self.remainder)
            lst_p.layers = self.remainder.layers[: sl_end + 1]
            if lst_p.readout == "last":
                lst_p.readout = "all"
            lst_p.readout_router = None
            prep_p = copy.copy(prep)
            prep_p.layers = prep.layers[: sl_end + 1]
            prep_p.readout_router_q = None
            prep_p.readout_router_q_acc = None
            prep_p.readout_router_b = None
            pref_cache[sl_end] = (lst_p, prep_p)
            return lst_p, prep_p

        def _slice_seg_for_chunk(
            sname_s: str, s_c: int, e_c: int,
        ) -> tuple[torch.Tensor | None, tuple[list[torch.Tensor], torch.Tensor | None] | None]:
            if base_segments is None:
                return None, None
            r_chunks: list[torch.Tensor] = []
            br_banks_chunks: list[list[torch.Tensor]] = []
            br_cp_chunks: list[torch.Tensor | None] = []
            cur_pos = s_c
            for x_s, x_e, seg_run, seg_b0, _seg_b1 in base_segments:
                ov_s = max(cur_pos, x_s)
                ov_e = min(e_c, x_e)
                if ov_e <= ov_s:
                    continue
                if sname_s not in seg_run.resid:
                    return None, None
                rb0 = seg_b0 + (ov_s - x_s)
                rb1 = seg_b0 + (ov_e - x_s)
                r_chunks.append(seg_run.resid[sname_s][rb0:rb1].detach().to(device=device, dtype=dtype))
                if use_br:
                    br_st = getattr(seg_run, "br_state", None)
                    br_bk = getattr(seg_run, "br_banks", None)
                    if br_st is None or br_bk is None or sname_s not in br_st:
                        return None, None
                    n_fin_s, cp_s = br_st[sname_s]
                    br_banks_chunks.append([br_bk[k][rb0:rb1].detach().to(device=device, dtype=dtype) for k in range(n_fin_s)])
                    br_cp_chunks.append(None if cp_s is None else cp_s[rb0:rb1].detach().to(device=device, dtype=dtype))
                cur_pos = ov_e
                if cur_pos >= e_c:
                    break
            if cur_pos < e_c or not r_chunks:
                return None, None
            r_cat = r_chunks[0] if len(r_chunks) == 1 else torch.cat(r_chunks, dim=0)
            if not use_br:
                return r_cat, None
            n_bk = len(br_banks_chunks[0])
            banks_cat = [
                (br_banks_chunks[0][k] if len(br_banks_chunks) == 1 else torch.cat([bc[k] for bc in br_banks_chunks], dim=0))
                for k in range(n_bk)
            ]
            if all(cp is None for cp in br_cp_chunks):
                cp_cat = None
            elif any(cp is None for cp in br_cp_chunks):
                return None, None
            else:
                cp_cat = br_cp_chunks[0] if len(br_cp_chunks) == 1 else torch.cat(br_cp_chunks, dim=0)  # type: ignore[arg-type]
            return r_cat, (banks_cat, cp_cat)

        # Precompute projection digest keys, R tensors, and stacked `(W_stack [K, d], b_sum [d])` per site
        proj_info_by_site: dict[
            tuple[int, str],
            tuple[
                bool,
                bool,
                list[tuple[PeeledCircuit, SiteBridge, tuple[Any, ...], torch.Tensor | None]],
                torch.Tensor | None,
                torch.Tensor | None,
            ],
        ] = {}
        proj_tensor_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        for sk in sorted_sites:
            entries_sk: list[
                tuple[PeeledCircuit, SiteBridge, tuple[Any, ...], torch.Tensor | None]
            ] = []
            need_mar_sk = False
            need_ent_sk = False
            brs_sk: list[SiteBridge] = []
            cids_sk: list[int] = []
            for c, br in by_site[sk]:
                if br.W.shape[0] != 1 or br.W.shape[1] != d_m:
                    continue
                if c.draft_margin_pred is not None:
                    if c.draft_stat_kind == "entropy":
                        need_ent_sk = True
                    else:
                        need_mar_sk = True
                if br.proj is not None and br.proj.ndim == 2 and br.proj.shape == (d_m, d_m):
                    pk = _array_digest_key(br.proj)
                    R_t = proj_tensor_cache.get(pk)
                    if R_t is None:
                        R_t = torch.as_tensor(np.ascontiguousarray(br.proj, dtype=np.float32), device=device, dtype=dtype)
                        proj_tensor_cache[pk] = R_t
                else:
                    pk = (None,)
                    R_t = None
                entries_sk.append((c, br, pk, R_t))
                brs_sk.append(br)
                cids_sk.append(id(c))
            W_stack_sk: torch.Tensor | None = None
            b_sum_sk: torch.Tensor | None = None
            if brs_sk:
                st_key = (
                    (
                        self._version,
                        self._circuits_version,
                        self._merge_version,
                        sk[0],
                        sk[1],
                        tuple(cids_sk),
                        str(device),
                        str(dtype),
                    )
                    if is_committed_set
                    else None
                )
                cached_st = _lru_get(self._rr_stack_cache, st_key) if st_key is not None else None
                if cached_st is not None and cached_st[0].shape == (len(brs_sk), d_m):
                    W_stack_sk, b_sum_sk = cached_st
                else:
                    if len(brs_sk) == 1:
                        W_stack_sk = torch.as_tensor(
                            np.ascontiguousarray(brs_sk[0].W, dtype=np.float32), device=device, dtype=dtype
                        )
                        b_sum_sk = torch.as_tensor(
                            np.ascontiguousarray(brs_sk[0].b, dtype=np.float32), device=device, dtype=dtype
                        )
                    else:
                        W_np = np.concatenate([br.W.astype(np.float32, copy=False) for br in brs_sk], axis=0)
                        b_np = np.sum([br.b.astype(np.float32, copy=False) for br in brs_sk], axis=0, dtype=np.float32)
                        W_stack_sk = torch.as_tensor(
                            np.ascontiguousarray(W_np, dtype=np.float32), device=device, dtype=dtype
                        )
                        b_sum_sk = torch.as_tensor(
                            np.ascontiguousarray(b_np, dtype=np.float32), device=device, dtype=dtype
                        )
                    if st_key is not None:
                        _lru_put(self._rr_stack_cache, st_key, (W_stack_sk, b_sum_sk), 128)
            proj_info_by_site[sk] = (need_mar_sk, need_ent_sk, entries_sk, W_stack_sk, b_sum_sk)

        rr_parts: dict[tuple[int, str], list[torch.Tensor]] = {sk: [] for sk in sorted_sites}

        # Outer loop over chunks (O(cs * T * d) peak GPU RAM), inner loop steps site-by-site in ONE O(L) pass!
        for s in range(0, B, cs):
            e = min(B, s + cs)
            B_c = e - s
            x_c = x[s:e].to(device)
            running_inj_c: dict[tuple[int, str], torch.Tensor] = (
                _slice_tensor_map(base_inj_sites, s, e, B, device, dtype) or {}
            )
            if extra_inject:
                ei_c = _slice_tensor_map(extra_inject, s, e, B, device, dtype) or {}
            else:
                ei_c = {}
            ab_c_all = _slice_tensor_map(ablate, s, e, B, device, dtype) if ablate else None

            prev_site: str | None = None
            prev_site_idx: int = -1
            prev_r: torch.Tensor | None = None
            prev_br: tuple[list[torch.Tensor], torch.Tensor | None] | None = None
            injected_rr_before = False

            for sl, ssub in sorted_sites:
                sname = f"L{sl} {ssub}"
                site_idx = order.get(sname, sl * 2 + (1 if ssub == "mlp" else 0))

                r_site_c: torch.Tensor | None = None
                can_use_segs = (
                    base_segments is not None
                    and not injected_rr_before
                    and (min_interv_idx is None or min_interv_idx >= site_idx)
                    and (max_site_idx is None or site_idx <= max_site_idx)
                )
                if can_use_segs:
                    r_seg, br_seg = _slice_seg_for_chunk(sname, s, e)
                    if r_seg is not None:
                        r_site_c = r_seg
                        prev_site = sname
                        prev_site_idx = site_idx
                        prev_r = None if use_br else r_seg
                        prev_br = br_seg if use_br else None

                if r_site_c is None:
                    # Step forward ONLY from `prev_site` (or layer 0) to layer `sl`!
                    lst_pref, prep_pref = _get_prefix_lst_prep(sl)
                    ab_step: dict[str, torch.Tensor] | None = None
                    if ab_c_all:
                        ab_step = {
                            k_a: v_a for k_a, v_a in ab_c_all.items()
                            if (i_a := order.get(interp._site(str(k_a)))) is not None
                            and prev_site_idx <= i_a < site_idx
                        } or None
                    inj_step: dict[tuple[int, str], torch.Tensor] = {}
                    for k_r, v_r in running_inj_c.items():
                        s_r = f"L{k_r[0]} mlp" if (k_r[1] == "mlp" and self.remainder.mlp_dim > 0) else f"L{k_r[0]} attn"
                        i_r = order.get(s_r)
                        if i_r is not None and prev_site_idx <= i_r < site_idx:
                            inj_step[k_r] = v_r
                    if ei_c:
                        for k_e, v_e in ei_c.items():
                            if k_e[1] not in ("attn", "mlp"):
                                continue
                            s_e = f"L{k_e[0]} mlp" if (k_e[1] == "mlp" and self.remainder.mlp_dim > 0) else f"L{k_e[0]} attn"
                            i_e = order.get(s_e)
                            if i_e is not None and prev_site_idx <= i_e < site_idx:
                                inj_step[k_e] = v_e if k_e not in inj_step else (inj_step[k_e] + v_e)
                    run_c = interp.interpret(
                        lst_pref, x_c, dtype=dtype, device=device,
                        logits_only=False, return_hidden=True, defer_units=False, slim_cache=True,
                        cache_layers=frozenset(),
                        prepared=prep_pref,
                        ablate=ab_step,
                        inject_resid=_expand_inject_for_br(inj_step or None, lst_pref, B_c, T_seq),
                        start_site=prev_site,
                        r_init=(prev_r if (prev_site is not None and not use_br) else None),
                        br_init=(prev_br if (prev_site is not None and use_br) else None),
                    )
                    if sname in run_c.resid:
                        r_site_c = run_c.resid[sname].detach().to(device=device, dtype=dtype)
                        prev_site = sname
                        prev_site_idx = site_idx
                        if use_br:
                            br_st_c = getattr(run_c, "br_state", None)
                            br_bk_c = getattr(run_c, "br_banks", None)
                            if br_st_c is not None and br_bk_c is not None and sname in br_st_c:
                                n_fin_c, cp_c = br_st_c[sname]
                                prev_br = (
                                    [br_bk_c[k].detach().to(device=device, dtype=dtype) for k in range(n_fin_c)],
                                    (None if cp_c is None else cp_c.detach().to(device=device, dtype=dtype)),
                                )
                            else:
                                prev_site = None
                                prev_site_idx = -1
                                prev_br = None
                        else:
                            prev_r = r_site_c
                    del run_c

                if r_site_c is None:
                    continue

                # Handle `readout == "last"` at the final layer cleanly (`Tq == 1`)
                r_eval = (
                    r_site_c[:, -1:]
                    if (sl == L_rem - 1 and self.remainder.readout == "last" and int(r_site_c.shape[1]) > 1)
                    else r_site_c
                )
                need_mar_sk, need_ent_sk, entries_sk, W_stack_sk, b_sum_sk = proj_info_by_site[(sl, ssub)]
                top1_mar_cache: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = {}
                m_list_sk: list[torch.Tensor] = []
                for c, _br, pk, R_t in entries_sk:
                    cached_tm = top1_mar_cache.get(pk)
                    if cached_tm is None:
                        r_eff = (r_eval @ R_t.T) if R_t is not None else r_eval
                        if need_ent_sk:
                            dt1_c, dmar_c, dent_c = _draft_stats_from_hidden(r_eff, W_U_dt)
                        elif need_mar_sk:
                            dt1_c, dmar_c = _draft_top1_and_margin_from_hidden(r_eff, W_U_dt)
                            dent_c = None
                        else:
                            dt1_c = _draft_top1_from_hidden(r_eff, W_U_dt)
                            dmar_c = None
                            dent_c = None
                        top1_mar_cache[pk] = (dt1_c, dmar_c, dent_c)
                    else:
                        dt1_c, dmar_c, dent_c = cached_tm

                    if c.draft_margin_pred is not None:
                        stat_c = dent_c if c.draft_stat_kind == "entropy" else dmar_c
                        assert stat_c is not None
                        m = _margin_pred_mask(stat_c, c.draft_margin_pred).to(dtype=dtype)
                        if c.draft_trig:
                            m = m * _isin_tensor(dt1_c, c.draft_trig).to(dtype=dtype)
                    else:
                        m = _isin_tensor(dt1_c, c.draft_trig).to(dtype=dtype)

                    pm_c = pred_masks_by_circ.get(id(c)) if pred_masks_by_circ is not None else None
                    if pm_c is not None:
                        pm_sl = pm_c[s:e] if (pm_c.ndim >= 1 and int(pm_c.shape[0]) == B and (s != 0 or e != B)) else pm_c
                        pm_t = pm_sl.to(device=device, dtype=dtype)
                        if pm_t.ndim == 2:
                            pm_t = pm_t.unsqueeze(-1)
                        if pm_t.shape[1] != m.shape[1] and m.shape[1] == 1:
                            pm_t = pm_t[:, -1:]
                        m = m * pm_t
                    m_list_sk.append(m.squeeze(-1))

                site_delta_c: torch.Tensor | None = None
                if m_list_sk and W_stack_sk is not None and b_sum_sk is not None:
                    Tq_ev = int(r_eval.shape[1])
                    M_cat = torch.stack(m_list_sk, dim=-1).reshape(B_c * Tq_ev, len(m_list_sk))
                    site_delta_c = (M_cat @ W_stack_sk + b_sum_sk).reshape(B_c, Tq_ev, d_m)

                if site_delta_c is not None:
                    prev_inj_s = running_inj_c.get((sl, ssub))
                    if prev_inj_s is None:
                        running_inj_c[(sl, ssub)] = site_delta_c
                    elif prev_inj_s.shape[1] == site_delta_c.shape[1]:
                        running_inj_c[(sl, ssub)] = prev_inj_s + site_delta_c
                    elif site_delta_c.shape[1] == 1 and prev_inj_s.shape[1] > 1:
                        merged_inj = prev_inj_s.clone()
                        merged_inj[:, -1:] = merged_inj[:, -1:] + site_delta_c
                        running_inj_c[(sl, ssub)] = merged_inj
                    else:
                        running_inj_c[(sl, ssub)] = prev_inj_s[:, -1:] + site_delta_c
                    sd_store = (
                        site_delta_c
                        if (site_delta_c.device == inj_dev and site_delta_c.dtype == inj_dt)
                        else site_delta_c.to(device=inj_dev, dtype=inj_dt)
                    )
                    rr_parts[(sl, ssub)].append(sd_store)
                    injected_rr_before = True

        rr_out: dict[tuple[int, str], torch.Tensor] = {}
        for sk, parts_k in rr_parts.items():
            if len(parts_k) == 1:
                rr_out[sk] = parts_k[0]
            elif parts_k:
                rr_out[sk] = torch.cat(parts_k, dim=0)

        if can_cache and cache_k is not None:
            _lru_put(self._site_rr_inject_cache, cache_k, rr_out, _SITE_RR_MAX_ENTRIES)
            _evict_byte_budget(
                self._site_rr_inject_cache,
                _SITE_RR_MAX_ENTRIES,
                _SITE_RR_MAX_GPU_BYTES,
                _SITE_RR_MAX_CPU_BYTES,
            )
        return rr_out

    def eval_inject_chunk(
        self,
        x_chunk: torch.Tensor,
        *,
        max_one_hot: int = 64,
        encode_token: Callable[[str], list[int]] | None = None,
        inj_dev: torch.device | None = None,
        inj_dt: torch.dtype | None = None,
        prog: shrdlu.Program | None = None,
        prepared_rem: interp.PreparedListing | None = None,
    ) -> dict[tuple[int, str], torch.Tensor]:
        """Evaluate committed pre-draft & site-level `r-refine`/`r-confidence` bridge injections on `x_chunk`."""
        pre_circs = [c for c in self.circuits if not _is_post_draft(c)]
        pre_items = [
            (c.name, c.expr, [br for br in c.bridges if br.sublayer in ("attn", "mlp")])
            for c in pre_circs
        ]
        pre_items = [(nm, ex, brs) for nm, ex, brs in pre_items if brs]
        site_rr_circs = [c for c in self.circuits if _has_site_r_refine_bridges(c)]
        if not pre_items and not site_rr_circs:
            return {}
        dev_t = inj_dev if inj_dev is not None else torch.device("cpu")
        dt_t = inj_dt if inj_dt is not None else torch.float32
        x_cpu = x_chunk.detach().cpu()
        seq_len = int(x_cpu.shape[1])
        need_env = bool(pre_items) or any(c.pred_in_expr is not None for c in site_rr_circs)
        inject_out: dict[tuple[int, str], torch.Tensor] = {}
        pred_masks_rr: dict[int, torch.Tensor | None] = {}
        if need_env:
            prog_key = (
                self._circuits_version,
                self._merge_version,
                len(self.circuits),
                id(self.circuits[-1]) if self.circuits else 0,
                self.round_idx,
                seq_len,
                id(prog) if prog is not None else 0,
            )
            v_sz = self.orig.vocab if self.orig.vocab is not None else self.orig.out
            cached_p = self._chunk_prog_cache
            if cached_p is not None and cached_p[0] == prog_key:
                exp_prog = cached_p[1]
            else:
                raw_prog = prog if prog is not None else self.build_program(simplify=False, seq_len=seq_len)
                bind_prog = _build_bindings_program(raw_prog, seq_len, vocab_size=v_sz)
                exp_prog = shrdlu.expand_macros(bind_prog)
                self._chunk_prog_cache = (prog_key, exp_prog)
            ev = _call_eval_bindings_env(
                exp_prog, x_cpu, encode_token=encode_token, vocab_size=v_sz, already_expanded=True,
            )
            env_c = ev.env
            try:
                if pre_items:
                    inject_out, _ = _eval_bridges_by_site(
                        pre_items, self.orig, x_cpu, env_c,
                        max_one_hot=max_one_hot, dev_t=dev_t, dt_t=dt_t,
                        encode_token=encode_token, tokenizer=self.tokenizer,
                    )
                for c_rr in site_rr_circs:
                    if c_rr.pred_in_expr is not None:
                        sv_pm = ledger_mod._eval_expr_on_env(
                            self.orig, c_rr.pred_in_expr, x_cpu, [],
                            tokenizer=self.tokenizer, encode_token=encode_token, initial_env=env_c,
                        )
                        pred_masks_rr[id(c_rr)] = (
                            sv_pm.data.bool()
                            if sv_pm is not None
                            else torch.zeros((int(x_cpu.shape[0]), seq_len), dtype=torch.bool)
                        )
            finally:
                env_c.clear()
                del env_c, ev
        if site_rr_circs:
            run_dev = prepared_rem.reads.device if prepared_rem is not None else dev_t
            run_dt = prepared_rem.reads.dtype if prepared_rem is not None else dt_t
            rr_inj = self._eval_site_r_refine_injects(
                x_chunk, site_rr_circs,
                base_inject=inject_out,
                pred_masks_by_circ=pred_masks_rr,
                prepared_rem=prepared_rem,
                device=run_dev, dtype=run_dt, inj_dev=dev_t, inj_dt=dt_t,
                use_cache=False,
            )
            for k_r, v_r in rr_inj.items():
                inject_out[k_r] = v_r if k_r not in inject_out else (inject_out[k_r] + v_r)
        return inject_out

    def run_hybrid(
        self,
        x: torch.Tensor,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        logits_only: bool = True,
        return_hidden: bool = False,
        prepared_rem: interp.PreparedListing | None = None,
        ablate: dict[str, torch.Tensor] | None = None,
        extra_inject: dict[tuple[int, str], torch.Tensor] | None = None,
        extra_post_draft: list[Any] | None = None,
        max_one_hot: int = 64,
        encode_token: Callable[[str], list[int]] | None = None,
        chunk_size: int | None = None,
        base_segments: list[tuple[int, int, interp.Run, int, int]] | None = None,
        max_resume_layer: int | None = None,
        max_resume_site: str | None = None,
        resid_only: bool = False,
        cache_layers: set[int] | None = None,
        drop_writes: bool = True,
    ) -> interp.Run:
        """Execute `P_sym(x) + M_rem(x)` simultaneously in one forward pass via residual injection."""
        dev, dt = resolve_eval_device_dtype(device, dtype, fallback_device=x.device, work_size=x.numel() * self.orig.d)
        B = int(x.shape[0])
        T_seq = int(x.shape[1])
        keep_on_dev = (dev.type in ("cuda", "mps")) and (B * T_seq <= 8192)
        cs_run: int | None = chunk_size
        if (not logits_only) and (not keep_on_dev):
            tok_cap_cs = max(1, 8192 // max(1, T_seq))
            cs_run = tok_cap_cs if (cs_run is None or cs_run <= 0) else max(1, min(int(cs_run), tok_cap_cs))
        do_chunk = cs_run is not None and cs_run > 0 and B > cs_run
        inj_dev = dev if keep_on_dev else torch.device("cpu")
        inj_dt = dt

        cver_pd = self._circuits_version
        ckey_pd: tuple[bytes, tuple[int, ...], str] | None = None
        x_cpu_pd: torch.Tensor | None = None
        need_env_pd = False
        for c in self.circuits:
            if (
                _is_post_draft(c)
                and c.bridges
                and c.kind != "copy-suppress"
                and (c.draft_trig or c.draft_margin_pred is not None)
                and c.pred_in_expr is not None
            ):
                if ckey_pd is None:
                    ckey_pd, x_cpu_pd = _tensor_content_key(x)
                pk_c = self._pred_mask_key(ckey_pd, c, cver_pd)
                if pk_c not in self._pred_mask_cache:
                    need_env_pd = True
                    break
        env_cur, base_inject = self._get_cached_env_and_inject(
            x, max_one_hot=max_one_hot, encode_token=encode_token,
            inj_dev=inj_dev, inj_dt=inj_dt, need_env=need_env_pd,
        )

        # Separate output-space post-draft (`sublayer == "output"`) and intermediate-site `r-refine`/`r-confidence`
        # (`sublayer in ("attn", "mlp")`) circuits cleanly!
        active_post_draft: list[Any] = []
        site_rr_circs: list[PeeledCircuit] = []
        pred_masks_rr: dict[int, torch.Tensor | None] = {}
        for c in self.circuits:
            if not _is_post_draft(c) or not c.bridges:
                continue
            if c.kind == "copy-suppress":
                for br in c.bridges:
                    active_post_draft.append(_PostDraftEntry(draft_trig=[], bridge=br, is_copy_suppress=True))
                continue
            if not c.draft_trig and c.draft_margin_pred is None:
                continue
            pm_c: torch.Tensor | None = None
            if c.pred_in_expr is not None:
                if ckey_pd is None:
                    ckey_pd, x_cpu_pd = _tensor_content_key(x)
                pk_c = self._pred_mask_key(ckey_pd, c, cver_pd)
                pm_cached = _lru_get(self._pred_mask_cache, pk_c)
                if pm_cached is not None:
                    pm_c = pm_cached
                else:
                    assert x_cpu_pd is not None
                    sv_pm = ledger_mod._eval_expr_on_env(
                        self.orig, c.pred_in_expr, x_cpu_pd, [],
                        tokenizer=self.tokenizer, encode_token=encode_token, initial_env=env_cur,
                    )
                    if sv_pm is not None:
                        pm_c = sv_pm.data.bool()
                    else:
                        pm_c = torch.zeros((B, T_seq), dtype=torch.bool)
                    _lru_put(self._pred_mask_cache, pk_c, pm_c, _PRED_MASK_CACHE_CAP)
            has_site_br = False
            for br in c.bridges:
                if br.sublayer == "output":
                    active_post_draft.append(
                        _PostDraftEntry(
                            draft_trig=c.draft_trig,
                            bridge=br,
                            pred_mask=pm_c,
                            draft_margin_pred=c.draft_margin_pred,
                            draft_stat_kind=c.draft_stat_kind,
                        )
                    )
                elif br.sublayer in ("attn", "mlp"):
                    has_site_br = True
            if has_site_br:
                site_rr_circs.append(c)
                pred_masks_rr[id(c)] = pm_c

        # Extract any pre-draft output-space bridges (`sublayer == "output"`, e.g. final-layer ind-copy `tok_scalar`)
        # before `interp.interpret`, so `interp.interpret` only sees `"attn"`/`"mlp"` injections while
        # `pre_output_delta` is applied to post-final-norm `draft_hidden` BEFORE `_apply_post_draft_hidden`!
        pre_output_delta: torch.Tensor | None = None
        if base_inject and any(k[1] == "output" for k in base_inject):
            base_inject_sites: dict[tuple[int, str], torch.Tensor] = {}
            for k_b, v_b in base_inject.items():
                if k_b[1] == "output":
                    vt = v_b if (v_b.device == dev and v_b.dtype == dt) else v_b.to(device=dev, dtype=dt)
                    pre_output_delta = vt if pre_output_delta is None else (pre_output_delta + vt)
                else:
                    base_inject_sites[k_b] = v_b
            base_inject = base_inject_sites
        if extra_inject and any(k[1] == "output" for k in extra_inject):
            extra_inject_sites: dict[tuple[int, str], torch.Tensor] = {}
            for k_e, v_e in extra_inject.items():
                if k_e[1] == "output":
                    vt = v_e if (v_e.device == dev and v_e.dtype == dt) else v_e.to(device=dev, dtype=dt)
                    pre_output_delta = vt if pre_output_delta is None else (pre_output_delta + vt)
                else:
                    extra_inject_sites[k_e] = v_e
            extra_inject = extra_inject_sites or None

        if site_rr_circs:
            site_rr_inj = self._eval_site_r_refine_injects(
                x, site_rr_circs,
                base_inject=base_inject,
                ablate=ablate,
                extra_inject=extra_inject,
                pred_masks_by_circ=pred_masks_rr,
                prepared_rem=prepared_rem,
                device=dev, dtype=dt, inj_dev=inj_dev, inj_dt=inj_dt,
                chunk_size=chunk_size,
                base_segments=base_segments,
                max_resume_layer=max_resume_layer,
                max_resume_site=max_resume_site,
            )
            if site_rr_inj:
                merged_bi = dict(base_inject)
                for k_rr, v_rr in site_rr_inj.items():
                    merged_bi[k_rr] = v_rr if k_rr not in merged_bi else (merged_bi[k_rr] + v_rr)
                base_inject = merged_bi
        if extra_post_draft:
            active_post_draft.extend(extra_post_draft)
        has_post_draft = bool(active_post_draft)
        has_output_mod = has_post_draft or (pre_output_delta is not None)
        W_U_post: torch.Tensor | None = None
        W_E_post: torch.Tensor | None = None
        if has_output_mod:
            W_U_post = (
                prepared_rem.reads
                if prepared_rem is not None
                else torch.as_tensor(np.ascontiguousarray(self.remainder.reads), device=dev, dtype=dt)
            )
            if has_post_draft and any(isinstance(ep, _PostDraftEntry) and ep.is_copy_suppress for ep in active_post_draft):
                W_E_post = (
                    prepared_rem.embed
                    if (prepared_rem is not None and getattr(prepared_rem, "embed", None) is not None)
                    else torch.as_tensor(np.ascontiguousarray(self.orig.embed), device=dev, dtype=dt)
                )
        need_hidden_inner = return_hidden or has_output_mod

        def _apply_output_mods(hid_in: torch.Tensor) -> torch.Tensor:
            h_cur = hid_in if (hid_in.device == dev and hid_in.dtype == dt) else hid_in.to(device=dev, dtype=dt)
            if pre_output_delta is not None:
                po = pre_output_delta
                if po.ndim == 3 and h_cur.ndim == 3 and int(po.shape[1]) > 1 and int(h_cur.shape[1]) == 1:
                    po = po[:, -1:]
                h_cur = h_cur + po
            if has_post_draft:
                assert W_U_post is not None
                pd_ck = (
                    (
                        self._version,
                        self._circuits_version,
                        self._merge_version,
                        len(active_post_draft),
                        str(dev),
                        str(dt),
                    )
                    if not extra_post_draft
                    else None
                )
                h_cur = _apply_post_draft_hidden(
                    h_cur, active_post_draft, W_U_post, x_tok=x, W_E_dt=W_E_post,
                    stack_cache=(self._post_draft_stack_cache if pd_ck is not None else None),
                    cache_key=pd_ck,
                )
            return h_cur

        def _finalize_logits_only(raw_out: torch.Tensor) -> interp.Run:
            if not has_output_mod:
                return interp.Run(logits=raw_out)
            assert W_U_post is not None
            final_hid = _apply_output_mods(raw_out)
            if return_hidden:
                return interp.Run(logits=final_hid)
            final_lg = _project_hidden_to_logits(
                final_hid, W_U_post, readout=self.remainder.readout,
                chunk_size=(chunk_size if chunk_size is not None and chunk_size > 0 else 32),
            )
            return interp.Run(logits=final_lg)

        # Fast rank-k single-site delta skip or exact start_site resume using cached `base_segments`!
        if logits_only and base_segments:
            prep = prepared_rem if prepared_rem is not None else interp.prepare_listing(self.remainder, device=dev, dtype=dt, logits_only=False)
            spec_d = lifters_mod._try_single_site_delta_spec(self.remainder, ablate, extra_inject)
            cs_seg = int(chunk_size) if (chunk_size is not None and chunk_size > 0) else B
            order = interp._site_order(self.remainder.n_layers, self.remainder.mlp_dim)
            site_names = list(order)
            use_br = self.remainder.routing_block_size > 0
            if max_resume_layer is not None:
                max_site_idx = -1 if max_resume_layer < 0 else order.get(f"L{max_resume_layer} attn")
            else:
                max_site_idx = None
            if max_resume_site is not None:
                mrs_idx = order.get(max_resume_site)
                if mrs_idx is not None:
                    max_site_idx = mrs_idx if max_site_idx is None else min(max_site_idx, mrs_idx)
            if spec_d is not None and max_site_idx is not None:
                spec_site_idx = order.get(f"L{spec_d[0]} {spec_d[1]}")
                if spec_site_idx is None or (spec_site_idx + 1) > max_site_idx:
                    spec_d = None
            st_site: str | None = None
            st_idx = 0
            if spec_d is None:
                min_idx: int | None = None
                if ablate:
                    for k_ab in ablate:
                        i_s = order.get(interp._site(str(k_ab)))
                        if i_s is not None and (min_idx is None or i_s < min_idx):
                            min_idx = i_s
                if extra_inject:
                    for (li, ki) in extra_inject:
                        s_i = f"L{li} mlp" if (ki == "mlp" and self.remainder.mlp_dim > 0) else f"L{li} attn"
                        i_s = order.get(s_i)
                        if i_s is not None and (min_idx is None or i_s < min_idx):
                            min_idx = i_s
                if max_site_idx is not None:
                    min_idx = max_site_idx if min_idx is None else min(min_idx, max_site_idx)
                if min_idx is not None and min_idx > 0:
                    st_site = site_names[min_idx]
                    st_idx = min_idx

            if need_hidden_inner:
                lg_dev = dev
            else:
                elem_bytes = 2 if dt in (torch.bfloat16, torch.float16) else 4
                est_bytes = B * T_seq * int(self.remainder.out) * elem_bytes
                lg_dev = dev if (dev.type != "cpu" and est_bytes <= 1_500_000_000) else torch.device("cpu")
            lg_parts_s: list[torch.Tensor] = []

            for x_s, x_e, seg_run, seg_b0, _seg_b1 in base_segments:
                for s in range(x_s, x_e, cs_seg):
                    e = min(x_e, s + cs_seg)
                    rb0 = seg_b0 + (s - x_s)
                    rb1 = seg_b0 + (e - x_s)
                    x_c = x[s:e].to(dev)
                    ab_c = _slice_tensor_map(ablate, s, e, B, dev, dt)
                    bi_c = _slice_tensor_map(base_inject or None, s, e, B, dev, dt)
                    ei_c = _slice_tensor_map(extra_inject, s, e, B, dev, dt)
                    lg_c: torch.Tensor | None = None
                    if spec_d is not None:
                        spec_c = lifters_mod._try_single_site_delta_spec(self.remainder, ab_c, ei_c)
                        if spec_c is not None:
                            ei_t = ei_c.get((spec_c[0], spec_c[1])) if ei_c else None
                            lg_c = lifters_mod._run_single_site_delta_chunk(
                                self.remainder, prep, x_c, seg_run, rb0, rb1, spec_c,
                                extra_inj_chunk=ei_t, base_inject_chunk=bi_c, dev=dev, dt=dt,
                                return_hidden=need_hidden_inner,
                            )
                    if lg_c is None:
                        inj_c: dict[tuple[int, str], torch.Tensor] = dict(bi_c) if bi_c else {}
                        if ei_c:
                            for k_e, v_e in ei_c.items():
                                inj_c[k_e] = v_e if k_e not in inj_c else (inj_c[k_e] + v_e)
                        if st_site is not None:
                            down_inj = lifters_mod._filter_downstream_inject(self.remainder, inj_c or None, st_idx)
                            if use_br:
                                br_st = getattr(seg_run, "br_state", None)
                                if getattr(seg_run, "br_banks", None) is not None and br_st is not None and st_site in br_st:
                                    base_c = ledger_mod._slice_br_run(seg_run, rb0, rb1, dev, dt, (st_site,))
                                    lg_c = interp.interpret(
                                        self.remainder, x_c, dtype=dt, device=dev, logits_only=True,
                                        return_hidden=need_hidden_inner, prepared=prep, ablate=ab_c,
                                        inject_resid=_expand_inject_for_br(down_inj, self.remainder, e - s, T_seq),
                                        base=base_c, start_site=st_site,
                                    ).logits
                            elif st_site in seg_run.resid:
                                lg_c = interp.interpret(
                                    self.remainder, x_c, dtype=dt, device=dev, logits_only=True,
                                    return_hidden=need_hidden_inner, prepared=prep, ablate=ab_c,
                                    inject_resid=down_inj, start_site=st_site,
                                    r_init=seg_run.resid[st_site][rb0:rb1].to(device=dev, dtype=dt),
                                ).logits
                        if lg_c is None:
                            lg_c = interp.interpret(
                                self.remainder, x_c, dtype=dt, device=dev, logits_only=True,
                                return_hidden=need_hidden_inner, prepared=prep, ablate=ab_c,
                                inject_resid=_expand_inject_for_br(inj_c or None, self.remainder, e - s, T_seq),
                            ).logits
                    lg_cd = lg_c.detach()
                    lg_parts_s.append(lg_cd if lg_cd.device == lg_dev else lg_cd.to(lg_dev))
            cat_out = lg_parts_s[0] if len(lg_parts_s) == 1 else torch.cat(lg_parts_s, dim=0)
            return _finalize_logits_only(cat_out)

        inject_resid: dict[tuple[int, str], torch.Tensor] = dict(base_inject)
        if extra_inject:
            for key, delta_t in extra_inject.items():
                dt_t = delta_t if (delta_t.device == inj_dev and delta_t.dtype == inj_dt) else delta_t.to(device=inj_dev, dtype=inj_dt)
                inject_resid[key] = dt_t if key not in inject_resid else (inject_resid[key] + dt_t)

        eff_cache_layers: frozenset[int] | None = (
            frozenset()
            if resid_only
            else (frozenset(cache_layers) if cache_layers is not None else None)
        )

        def _detach_move_br(obj: Any, tdev: torch.device) -> Any:
            if obj is None:
                return None
            if isinstance(obj, torch.Tensor):
                d_t = obj.detach()
                return d_t if d_t.device == tdev else d_t.to(tdev)
            if isinstance(obj, list):
                return [_detach_move_br(o, tdev) for o in obj]
            if isinstance(obj, tuple):
                return tuple(_detach_move_br(o, tdev) for o in obj)
            if isinstance(obj, dict):
                return {k: _detach_move_br(v, tdev) for k, v in obj.items()}
            return obj

        if do_chunk:
            assert cs_run is not None
            if logits_only:
                lg_all = _interpret_logits_chunked(
                    self.remainder, x, chunk_size=cs_run, device=dev, dtype=dt,
                    prepared=prepared_rem, ablate=ablate, inject_resid=inject_resid or None,
                    return_hidden=need_hidden_inner,
                )
                return _finalize_logits_only(lg_all)
            prep = prepared_rem if prepared_rem is not None else interp.prepare_listing(self.remainder, device=dev, dtype=dt, logits_only=False)
            if need_hidden_inner:
                lg_dev = dev
            else:
                elem_bytes = 2 if dt in (torch.bfloat16, torch.float16) else 4
                est_bytes = B * T_seq * int(self.remainder.out) * elem_bytes
                lg_dev = dev if (dev.type != "cpu" and est_bytes <= 1_500_000_000) else torch.device("cpu")
            store_dev = dev if keep_on_dev else torch.device("cpu")
            use_br_out = self.remainder.routing_block_size > 0
            lg_parts: list[torch.Tensor] = []
            resid_parts: dict[str, list[torch.Tensor]] = {}
            layer_tensor_parts: list[dict[str, list[torch.Tensor]]] = (
                [] if resid_only else [{} for _ in range(self.remainder.n_layers)]
            )
            layer_meta: list[dict[str, Any]] = (
                [] if resid_only else [{} for _ in range(self.remainder.n_layers)]
            )
            br_banks_parts: list[Any] = []
            br_state_parts: list[Any] = []
            for s in range(0, B, cs_run):
                e = min(B, s + cs_run)
                ab_c = _slice_tensor_map(ablate, s, e, B, dev, dt)
                inj_c = _expand_inject_for_br(
                    _slice_tensor_map(inject_resid or None, s, e, B, dev, dt), self.remainder, e - s, T_seq
                )
                r_c = interp.interpret(
                    self.remainder, x[s:e].to(dev), dtype=dt, device=dev, logits_only=False,
                    return_hidden=need_hidden_inner, defer_units=False, slim_cache=resid_only,
                    cache_layers=eff_cache_layers, drop_writes=drop_writes,
                    prepared=prep, ablate=ab_c, inject_resid=inj_c,
                )
                lg_d = r_c.logits.detach()
                lg_parts.append(lg_d if lg_d.device == lg_dev else lg_d.to(lg_dev))
                for rk, rv in r_c.resid.items():
                    rv_d = rv.detach()
                    resid_parts.setdefault(rk, []).append(rv_d if rv_d.device == store_dev else rv_d.to(store_dev))
                if not resid_only:
                    for l_i in range(self.remainder.n_layers):
                        lt_l = layer_tensor_parts[l_i]
                        lm_l = layer_meta[l_i]
                        for kk, vv in r_c.layers[l_i].items():
                            if isinstance(vv, torch.Tensor):
                                vv_d = vv.detach()
                                lt_l.setdefault(kk, []).append(
                                    vv_d if vv_d.device == store_dev else vv_d.to(store_dev)
                                )
                            elif kk not in lm_l:
                                lm_l[kk] = vv
                if use_br_out:
                    br_bk_c = getattr(r_c, "br_banks", None)
                    if br_bk_c is not None:
                        br_banks_parts.append(_detach_move_br(br_bk_c, store_dev))
                    br_st_c = getattr(r_c, "br_state", None)
                    if br_st_c is not None:
                        br_state_parts.append(_detach_move_br(br_st_c, store_dev))
                del r_c
            res_all: dict[str, torch.Tensor] = {}
            for rk in list(resid_parts.keys()):
                parts = resid_parts.pop(rk)
                res_all[rk] = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                del parts
            if resid_only:
                layers_cat: list[dict[str, Any]] = []
            else:
                layers_cat = []
                for l_i in range(self.remainder.n_layers):
                    ly_d: dict[str, Any] = dict(layer_meta[l_i])
                    lt_l = layer_tensor_parts[l_i]
                    for kk in list(lt_l.keys()):
                        parts = lt_l.pop(kk)
                        ly_d[kk] = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                        del parts
                    layers_cat.append(ly_d)
            lg_cat = lg_parts[0] if len(lg_parts) == 1 else torch.cat(lg_parts, dim=0)
            lg_parts.clear()
            out_run = interp.Run(
                logits=lg_cat,
                resid=res_all,
                layers=layers_cat,
            )
            out_run._cache_layers = eff_cache_layers  # type: ignore[attr-defined]
            if use_br_out:
                if br_banks_parts:
                    out_run.br_banks = ledger_mod._concat_br_objs(br_banks_parts, target_dev=store_dev)
                    br_banks_parts.clear()
                if br_state_parts:
                    out_run.br_state = ledger_mod._concat_br_objs(br_state_parts, target_dev=store_dev)
                    br_state_parts.clear()
            if has_output_mod and "output" in out_run.resid:
                assert W_U_post is not None
                r_o = out_run.resid["output"]
                if self.remainder.readout == "last" and r_o.shape[1] > 1:
                    r_o = r_o[:, -1:]
                draft_h = F.rms_norm(r_o.to(device=dev, dtype=dt), (self.remainder.d,), None, asm.EPS)
                final_h = _apply_output_mods(draft_h)
                if return_hidden:
                    out_run.logits = final_h.to(out_run.logits.device)
                else:
                    elem_bytes_o = 2 if dt in (torch.bfloat16, torch.float16) else 4
                    est_bytes_o = B * T_seq * int(self.remainder.out) * elem_bytes_o
                    lg_out_dev = dev if (dev.type != "cpu" and est_bytes_o <= 1_500_000_000) else torch.device("cpu")
                    final_lg = _project_hidden_to_logits(
                        final_h, W_U_post, readout=self.remainder.readout, chunk_size=cs_run,
                    )
                    out_run.logits = final_lg if final_lg.device == lg_out_dev else final_lg.to(lg_out_dev)
            return out_run

        if logits_only:
            raw_r = interp.interpret(
                self.remainder,
                x.to(dev),
                dtype=dt,
                device=dev,
                logits_only=True,
                return_hidden=need_hidden_inner,
                defer_units=False,
                prepared=prepared_rem,
                ablate=ablate,
                inject_resid=_expand_inject_for_br(inject_resid or None, self.remainder, B, T_seq),
            )
            return _finalize_logits_only(raw_r.logits)

        full_r = interp.interpret(
            self.remainder,
            x.to(dev),
            dtype=dt,
            device=dev,
            logits_only=False,
            return_hidden=need_hidden_inner,
            defer_units=False,
            slim_cache=resid_only,
            cache_layers=eff_cache_layers,
            drop_writes=drop_writes,
            prepared=prepared_rem,
            ablate=ablate,
            inject_resid=_expand_inject_for_br(inject_resid or None, self.remainder, B, T_seq),
        )
        if resid_only:
            full_r.layers = []
        full_r._cache_layers = eff_cache_layers  # type: ignore[attr-defined]
        if has_output_mod and "output" in full_r.resid:
            assert W_U_post is not None
            r_o = full_r.resid["output"]
            if self.remainder.readout == "last" and r_o.shape[1] > 1:
                r_o = r_o[:, -1:]
            draft_h = F.rms_norm(r_o.to(device=dev, dtype=dt), (self.remainder.d,), None, asm.EPS)
            final_h = _apply_output_mods(draft_h)
            if return_hidden:
                full_r.logits = final_h
            else:
                final_lg = _project_hidden_to_logits(
                    final_h, W_U_post, readout=self.remainder.readout,
                    chunk_size=(chunk_size if chunk_size is not None and chunk_size > 0 else 32),
                )
                full_r.logits = final_lg.to(full_r.logits.device)
        if not keep_on_dev and dev.type != "cpu":
            store_dev_u = torch.device("cpu")
            for rk in list(full_r.resid.keys()):
                rv = full_r.resid[rk].detach()
                full_r.resid[rk] = rv if rv.device == store_dev_u else rv.to(store_dev_u)
            for ly_d in full_r.layers:
                for kk in list(ly_d.keys()):
                    vv = ly_d[kk]
                    if isinstance(vv, torch.Tensor):
                        vv_d = vv.detach()
                        ly_d[kk] = vv_d if vv_d.device == store_dev_u else vv_d.to(store_dev_u)
            if getattr(full_r, "br_banks", None) is not None:
                full_r.br_banks = _detach_move_br(full_r.br_banks, store_dev_u)
            if getattr(full_r, "br_state", None) is not None:
                full_r.br_state = _detach_move_br(full_r.br_state, store_dev_u)
            if return_hidden:
                lg_dev_u = dev
            else:
                elem_bytes_u = 2 if dt in (torch.bfloat16, torch.float16) else 4
                est_bytes_u = B * T_seq * int(self.remainder.out) * elem_bytes_u
                lg_dev_u = dev if (est_bytes_u <= 1_500_000_000) else store_dev_u
            lg_u = full_r.logits.detach()
            full_r.logits = lg_u if lg_u.device == lg_dev_u else lg_u.to(lg_dev_u)
        return full_r

    def eval_cumulative_fidelity(
        self,
        x_val: torch.Tensor,
        *,
        orig_logits: torch.Tensor | None = None,
        orig_lse: torch.Tensor | None = None,
        orig_ent: torch.Tensor | None = None,
        orig_expw: torch.Tensor | None = None,
        hyb_logits: torch.Tensor | None = None,
        hyb_hidden: torch.Tensor | None = None,
        pos_mask: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        prepared_rem: interp.PreparedListing | None = None,
        prepared_orig: interp.PreparedListing | None = None,
        encode_token: Callable[[str], list[int]] | None = None,
        chunk_size: int = 32,
        compute_program_dof: bool = True,
    ) -> dict[str, Any]:
        """Measure simultaneous cumulative fidelity of `P_sym + M_rem` against the original model `orig`.

        When `self.orig.out >= 4096`, NEVER allocates `[B, T, V]` logits (uses `return_hidden=True`
        and `rslens_kl.kl_stats_hidden` exclusively).
        """
        dev, dt = resolve_eval_device_dtype(device, dtype, fallback_device=x_val.device, work_size=x_val.numel() * self.orig.d)
        use_hid = self.orig.out >= 4096 and hyb_logits is None
        cum_r2: float | None = None
        if use_hid:
            prep_e = prepared_rem if prepared_rem is not None else interp.prepare_listing(self.remainder, device=dev, dtype=dt, logits_only=True)
            if orig_ent is None or orig_expw is None:
                if orig_logits is not None:
                    orig_ent, orig_expw = rslens_kl.precompute_hidden_kl_ref(orig_logits, prep_e.reads)
                else:
                    prep_o = prepared_orig if prepared_orig is not None else interp.prepare_listing(self.orig, device=dev, dtype=dt, logits_only=True)
                    orig_hid = _interpret_logits_chunked(
                        self.orig, x_val, chunk_size=chunk_size, device=dev, dtype=dt,
                        prepared=prep_o, return_hidden=True,
                    )
                    orig_ent, orig_expw = rslens_kl.precompute_hidden_kl_ref_from_hidden(
                        orig_hid, prep_o.reads, cand_reads=prep_e.reads,
                    )
            if hyb_hidden is None:
                hyb_hidden = self.run_hybrid(
                    x_val, device=dev, dtype=dt, logits_only=True, return_hidden=True,
                    prepared_rem=prep_e, encode_token=encode_token, chunk_size=chunk_size,
                ).logits
            mkl, tkl = _kl_tail_hidden(orig_ent, orig_expw, hyb_hidden, prep_e.reads, pos_mask)
        else:
            if orig_logits is None:
                orig_logits = _interpret_logits_chunked(
                    self.orig, x_val, chunk_size=chunk_size, device=dev, dtype=dt, prepared=prepared_orig,
                )
            if hyb_logits is None:
                hyb_logits = self.run_hybrid(
                    x_val, device=dev, dtype=dt, logits_only=True, prepared_rem=prepared_rem,
                    encode_token=encode_token, chunk_size=chunk_size,
                ).logits
            if self.orig.out == 1:
                cum_r2 = _scalar_r2(orig_logits, hyb_logits, pos_mask)
                mkl = max(0.0, 1.0 - cum_r2)
                tkl = mkl
            else:
                mkl, tkl = _kl_tail(orig_logits, hyb_logits, pos_mask, base_lse=orig_lse)
        if compute_program_dof:
            prog = self.build_program(simplify=True)
            prog_dof = shrdlu.program_dof(prog)
        else:
            prog_dof = int(sum(int(c.expr_dof) for c in self.circuits))
        out: dict[str, Any] = {
            "round": self.round_idx,
            "n_circuits": len(self.circuits),
            "simplified_removed_units": self.simplified_removed_units,
            "live_after_simplify_units": self.live_after_simplify_units,
            "peeled_units": len(self.peeled_units),
            "peeled_routers": len(self.peeled_routers),
            "router_circuits": self.router_circuits,
            "remainder_units": self.remainder_units,
            "total_units": self._total_orig_units,
            "peeled_fraction": self.peeled_fraction,
            "peeled_of_orig": self.peeled_of_orig,
            "explained_fraction": self.explained_fraction,
            "total_explained_fraction": self.total_explained_fraction,
            "hole_fraction": self.hole_fraction,
            "cum_kl": round(mkl, 5),
            "cum_tail_kl": round(tkl, 5),
            "program_dof": prog_dof,
        }
        if cum_r2 is not None:
            out["cum_r2"] = round(cum_r2, 4)
        return out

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

        # 1. Pure standalone v4 `.shrdlu`
        shrdlu_text = self.format_program(simplify=True, sections=True)
        (out_dir / "program.shrdlu").write_text(shrdlu_text)

        if split_modules and self.circuits:
            mod_dir = out_dir / "modules"
            mod_dir.mkdir(exist_ok=True)
            circ_lines = [
                shrdlu.format_expr(["define", c.name, c.expr])
                + (f"  ; {c.gloss}" if c.gloss else "")
                for c in self.circuits if not _is_post_draft(c)
            ]
            refine_lines = [
                shrdlu.format_expr(r) + (f"  ; {c.gloss}" if c.gloss else "")
                for c in self.circuits if _is_post_draft(c)
                for r in (c.score_exprs if c.score_exprs else [c.expr])
            ]
            if circ_lines:
                (mod_dir / "circuits.shrdlu").write_text(";; Extracted circuits\n" + "\n".join(circ_lines) + "\n")
            if refine_lines:
                (mod_dir / "refinements.shrdlu").write_text(";; Post-draft refinements\n" + "\n".join(refine_lines) + "\n")

        # 2. Shrinking remainder listing (`.etaoin` text when compact + lossless `.npz`)
        _save_listing_npz(self.remainder, out_dir / "remainder.npz")
        rem_nnz = simp_mod.listing_stats(self.remainder)["nnz"]
        should_write_txt = (rem_nnz <= 250_000) if write_etaoin is None else bool(write_etaoin)
        if should_write_txt:
            (out_dir / "remainder.etaoin").write_text(asm.format_listing(self.remainder))

        # 3. Sidecar bridges (human-readable `bridges.etaoin` + exact float32 `bridges.npz` with deduplicated `proj`)
        (out_dir / "bridges.etaoin").write_text(self.format_bridges_etaoin())
        bridge_arrays: dict[str, np.ndarray] = {}
        proj_dedup: dict[tuple[Any, ...], list[tuple[str, np.ndarray]]] = {}
        next_shared_proj = 0
        circuit_meta: list[dict[str, Any]] = []
        for ci, c in enumerate(self.circuits):
            br_meta: list[dict[str, Any]] = []
            for bi, br in enumerate(c.bridges):
                wk = f"c{ci}_b{bi}_W"
                bk = f"c{ci}_b{bi}_b"
                bridge_arrays[wk] = br.W.astype(np.float32)
                bridge_arrays[bk] = br.b.astype(np.float32)
                bm_entry: dict[str, Any] = {
                    "layer": br.layer, "sublayer": br.sublayer,
                    "feat_kind": br.feat_kind, "domain": br.domain,
                    "W_key": wk, "b_key": bk,
                }
                if br.proj is not None:
                    p32 = np.ascontiguousarray(br.proj, dtype=np.float32)
                    pdig = _array_digest_key(p32)
                    matched_pk: str | None = None
                    for ex_pk, ex_arr in proj_dedup.get(pdig, ()):
                        if ex_arr.shape == p32.shape and np.array_equal(ex_arr, p32):
                            matched_pk = ex_pk
                            break
                    if matched_pk is None:
                        matched_pk = f"shared_proj_{next_shared_proj}"
                        next_shared_proj += 1
                        bridge_arrays[matched_pk] = p32
                        proj_dedup.setdefault(pdig, []).append((matched_pk, p32))
                    bm_entry["proj_key"] = matched_pk
                if br.feat_kind == "tok_proj" or br.basis != "W_E":
                    bm_entry["basis"] = br.basis
                br_meta.append(bm_entry)
            cm_entry: dict[str, Any] = {
                "name": c.name, "kind": c.kind, "expr": c.expr, "def_head": "define",
                "units": c.units, "bridges": br_meta,
                "bank_dof": c.bank_dof, "expr_dof": c.expr_dof,
                "round_added": c.round_added, "source": c.source,
                "local_kl": c.local_kl, "ctrl_kl": c.ctrl_kl,
                "subspace_r2": c.subspace_r2, "gloss": c.gloss,
                "score_exprs": c.score_exprs,
                "draft_trig": [int(t) for t in c.draft_trig],
                "peel_mode": c.peel_mode,
                "peeled_energy_frac": float(c.peeled_energy_frac),
            }
            if c.pred_in_expr is not None:
                cm_entry["pred_in_expr"] = c.pred_in_expr
            if c.draft_margin_pred is not None:
                cm_entry["draft_margin_pred"] = [str(c.draft_margin_pred[0]), float(c.draft_margin_pred[1])]
                if c.draft_stat_kind != "margin":
                    cm_entry["draft_stat_kind"] = str(c.draft_stat_kind)
            circuit_meta.append(cm_entry)
        if bridge_arrays:
            np.savez(out_dir / "bridges.npz", **bridge_arrays)

        manifest = {
            "version": 2,
            "round_idx": self.round_idx,
            "total_orig_units": self._total_orig_units,
            "total_orig_all_units": self._total_orig_all_units,
            "simplified_removed_units": self.simplified_removed_units,
            "simplified_first_done": self.simplified_first_done,
            "tokenizer": self.tokenizer,
            "circuits": circuit_meta,
            "score_exprs": self.score_exprs,
            "final_expr": self.final_expr,
            "temp_scale": self.temp_scale,
            "glosses": self.glosses,
            "history": self.history,
            "rep_graph_summary": self.rep_graph.get("summary", {}),
            "has_remainder_etaoin": should_write_txt,
        }
        (out_dir / "checkpoint.json").write_text(json.dumps(manifest, indent=2))
        return out_dir

    @classmethod
    def load(cls, dir_path: str | Path, *, orig: asm.Listing | None = None) -> DecompileCheckpoint:
        """Reload a persisted `DecompileCheckpoint` from disk.

        Pass `orig` to measure subsequent sessions' cumulative fidelity against the original
        unpeeled model; when omitted, `orig` defaults to an independent snapshot of `remainder`.
        """
        in_dir = Path(dir_path)
        manifest = json.loads((in_dir / "checkpoint.json").read_text())
        rem = _load_listing_npz(in_dir / "remainder.npz")
        orig_lst = copy.deepcopy(rem) if orig is None else orig

        bridge_z = np.load(in_dir / "bridges.npz", allow_pickle=False) if (in_dir / "bridges.npz").exists() else None
        loaded_projs: dict[str, np.ndarray] = {}
        circuits: list[PeeledCircuit] = []
        try:
            for cm in manifest["circuits"]:
                brs: list[SiteBridge] = []
                for bm in cm["bridges"]:
                    if bridge_z is not None and bm["W_key"] in bridge_z:
                        pk = bm.get("proj_key")
                        proj_arr: np.ndarray | None = None
                        if pk and pk in bridge_z:
                            proj_arr = loaded_projs.get(pk)
                            if proj_arr is None:
                                proj_arr = bridge_z[pk].copy()
                                loaded_projs[pk] = proj_arr
                        brs.append(
                            SiteBridge(
                                layer=int(bm["layer"]), sublayer=str(bm["sublayer"]),
                                feat_kind=str(bm["feat_kind"]), domain=bm["domain"],
                                W=bridge_z[bm["W_key"]].copy(), b=bridge_z[bm["b_key"]].copy(),
                                proj=proj_arr,
                                basis=str(bm.get("basis", "W_E")),
                            )
                        )
                se_raw = cm.get("score_exprs")
                if se_raw is None:
                    se_raw = cm.get("combine_rules", [])
                dmp_raw = cm.get("draft_margin_pred")
                dmp_val = (str(dmp_raw[0]), float(dmp_raw[1])) if dmp_raw is not None else None
                circuits.append(
                    PeeledCircuit(
                        name=str(cm["name"]), kind=str(cm["kind"]), expr=cm["expr"],
                        def_head=str(cm.get("def_head", "define")), units=list(cm["units"]),
                        bridges=brs, bank_dof=int(cm["bank_dof"]), expr_dof=int(cm["expr_dof"]),
                        round_added=int(cm["round_added"]), source=str(cm["source"]),
                        local_kl=float(cm.get("local_kl", 0.0)), ctrl_kl=float(cm.get("ctrl_kl", 0.0)),
                        subspace_r2=float(cm.get("subspace_r2", 1.0)), gloss=str(cm.get("gloss", "")),
                        score_exprs=list(se_raw),
                        draft_trig=[int(t) for t in cm.get("draft_trig", [])],
                        pred_in_expr=cm.get("pred_in_expr"),
                        draft_margin_pred=dmp_val,
                        draft_stat_kind=str(cm.get("draft_stat_kind", "margin")),
                        peel_mode=str(cm.get("peel_mode", "unit")),
                        peeled_energy_frac=float(cm.get("peeled_energy_frac", 0.0)),
                    )
                )
        finally:
            if bridge_z is not None:
                bridge_z.close()

        se_top = manifest.get("score_exprs")
        if se_top is None:
            se_top = manifest.get("combine_rules", [])
        ckpt = cls(
            orig=orig_lst,
            remainder=rem,
            circuits=circuits,
            score_exprs=list(se_top),
            final_expr=manifest.get("final_expr"),
            temp_scale=manifest.get("temp_scale"),
            glosses=manifest.get("glosses", {}),
            history=manifest.get("history", []),
            round_idx=int(manifest.get("round_idx", 0)),
            tokenizer=manifest.get("tokenizer"),
            simplified_removed_units=int(manifest.get("simplified_removed_units", 0)),
            simplified_first_done=bool(manifest.get("simplified_first_done", False)),
        )
        for c_l in ckpt.circuits:
            for br_l in c_l.bridges:
                if br_l.proj is not None:
                    br_l.proj = ckpt._intern_proj(br_l.proj)
        ckpt._total_orig_units = int(manifest.get("total_orig_units", max(1, _count_ov_mlp_units(orig_lst))))
        ckpt._total_orig_all_units = int(manifest.get("total_orig_all_units", max(1, _count_all_units(orig_lst))))
        return ckpt


def _recalibrate_site_bridges(
    ckpt: DecompileCheckpoint,
    site_records: dict[tuple[int, str], list[tuple[Any, ...]]],
    x_val: torch.Tensor,
    *,
    orig_logits_val: torch.Tensor | None,
    orig_lse_val: torch.Tensor | None,
    orig_ent_val: torch.Tensor | None,
    orig_expw_val: torch.Tensor | None,
    cur_kl: float,
    cur_tail_kl: float | None,
    cur_r2: float | None,
    pcfg: PeelConfig,
    pos_mask_val: torch.Tensor | None,
    prepared_rem: interp.PreparedListing | None,
    site_metrics: dict[tuple[int, str], tuple[np.ndarray, np.ndarray] | None] | None = None,
    pre_step_site_bridges: dict[Any, tuple[np.ndarray, np.ndarray]] | None = None,
    hyb_run: interp.Run | None = None,
    vs_tr: int = 0,
    probe_base_kl: float | None = None,
    n_probe_val: int | None = None,
    cur_guard_kl: float | None = None,
    cur_guard_tail_kl: float | None = None,
    cur_probe_kl: float | None = None,
    _out_split: dict[str, float | None] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[int, float, float | None, float | None]:
    """End-of-band per-site joint bridge recalibration strictly on train split `[:vs]`.

    Accepts either compact weight-snapshot records `(circ, f_tr, cols, W_k_f32)` (reconstructed from
    `hyb_run.layers[sl]` ONLY for sites with `>= 2` committed circuits, eliminating `[vs, T, d]`
    RAM spikes!) or legacy `(circ, f_tr, d_tr)` records. Enforces split probe/guard budgets when
    `probe_base_kl is not None` and skips ambiguous multi-basis `tok_proj` sites.
    """
    if not site_records:
        return 0, cur_kl, cur_tail_kl, cur_r2
    use_hidden_kl = (
        ckpt.orig.out >= 4096
        and orig_ent_val is not None
        and orig_expw_val is not None
        and prepared_rem is not None
    )
    d = ckpt.remainder.d
    n_recal = 0
    best_kl = float(cur_kl)
    best_tail = cur_tail_kl
    best_r2 = cur_r2
    best_guard_kl = cur_guard_kl
    best_guard_tail_kl = cur_guard_tail_kl
    best_probe_kl = cur_probe_kl

    for (sl, ssub), recs in sorted(site_records.items()):
        # Group records by distinct committed circuit id
        by_cid: dict[int, tuple[PeeledCircuit, np.ndarray, list[Any]]] = {}
        for rec_t in recs:
            circ_obj = rec_t[0]
            f_tr = rec_t[1]
            cid = id(circ_obj)
            if cid not in by_cid:
                by_cid[cid] = (circ_obj, f_tr, [rec_t])
            else:
                by_cid[cid][2].append(rec_t)
        if len(by_cid) < 2:
            continue

        act_site_tr: torch.Tensor | None = None
        if hyb_run is not None and vs_tr > 0 and 0 <= sl < len(hyb_run.layers):
            ak = "ov" if ssub == "attn" else "mlp"
            if ak in hyb_run.layers[sl]:
                act_site_tr = hyb_run.layers[sl][ak][:vs_tr]

        entries: list[tuple[int, SiteBridge, np.ndarray, int]] = []
        Y_sum: np.ndarray | None = None
        for cid, (circ_obj, f_tr, rec_list) in by_cid.items():
            f_dim = int(f_tr.shape[-1])
            site_brs_c = [
                br for br in circ_obj.bridges
                if br.layer == sl and br.sublayer == ssub and br.feat_kind != "tok_scalar"
            ]
            # Skip when multiple `tok_proj` bridges exist at the same `(cid, sl, ssub)` to prevent basis collision
            if sum(1 for br in site_brs_c if br.feat_kind == "tok_proj") > 1:
                continue
            matches_br = [br for br in site_brs_c if br.W.shape[0] == f_dim]
            if len(matches_br) != 1:
                continue
            br_match = matches_br[0]

            d_circ_flat: np.ndarray | None = None
            for rec_t in rec_list:
                if len(rec_t) == 3:
                    d_tr = rec_t[2]
                    d_f = d_tr.reshape(-1, d).astype(np.float64)
                elif len(rec_t) == 4:
                    cols_r, W_k_r = rec_t[2], rec_t[3]
                    if act_site_tr is None or not cols_r or W_k_r.shape[0] == 0:
                        d_circ_flat = None
                        break
                    act_k = act_site_tr[:, :, cols_r].detach().float()
                    W_k_t = torch.as_tensor(W_k_r, device=act_k.device, dtype=torch.float32)
                    d_f = (act_k @ W_k_t).cpu().numpy().reshape(-1, d).astype(np.float64)
                else:
                    d_circ_flat = None
                    break
                d_circ_flat = d_f if d_circ_flat is None else (d_circ_flat + d_f)
            if d_circ_flat is None:
                continue
            Tq_rec = int(d_circ_flat.shape[0] // max(1, int(f_tr.shape[0])))
            f_use = f_tr[:, -1:] if (Tq_rec == 1 and f_tr.ndim == 3 and f_tr.shape[1] > 1) else f_tr
            if int(f_use.shape[0] * (f_use.shape[1] if f_use.ndim == 3 else 1)) != int(d_circ_flat.shape[0]):
                continue
            entries.append((cid, br_match, f_use.reshape(-1, f_dim).astype(np.float64), f_dim))
            Y_sum = d_circ_flat if Y_sum is None else (Y_sum + d_circ_flat)
        if len(entries) < 2 or Y_sum is None:
            continue

        N_tr = int(Y_sum.shape[0])
        F_tot = sum(e[3] for e in entries)
        if F_tot <= 0 or F_tot > min(768, max(8, N_tr // 3)):
            continue
        X_stack = np.concatenate([e[2] for e in entries], axis=1)
        s_metric = site_metrics.get((sl, ssub)) if site_metrics is not None else None
        ridge_rec = 1e-4 * (1.0 + float(F_tot) / 64.0)
        W_joint, b_joint = _fit_bridge(X_stack, Y_sum, ridge=ridge_rec, site_metric=s_metric)

        # Snapshot current bridges, tentatively install joint fit (preserving any pre-step merged W_old/b_old!),
        # and recompute ONLY `(sl, ssub)` in live `_base_inject_cache` entries!
        saved = [(br, br.W.copy(), br.b.copy()) for _, br, _, _ in entries]
        col_off = 0
        b_share = (b_joint / float(len(entries))).astype(np.float32)
        for cid, br, _, f_dim in entries:
            W_new_sl = W_joint[col_off : col_off + f_dim].astype(np.float32)
            b_new_sl = b_share
            pre_wb = None
            if pre_step_site_bridges:
                pre_wb = pre_step_site_bridges.get(id(br))
                if pre_wb is None:
                    pre_wb = pre_step_site_bridges.get((cid, sl, ssub))
            if pre_wb is not None and pre_wb[0].shape == W_new_sl.shape:
                br.W = (pre_wb[0].astype(np.float32) + W_new_sl).astype(np.float32)
                br.b = (pre_wb[1].astype(np.float32) + b_new_sl).astype(np.float32)
            else:
                br.W = W_new_sl.copy()
                br.b = b_new_sl.copy()
            br._w_dir_cache = None
            col_off += f_dim
        ckpt.refresh_site_in_inject_cache(sl, ssub, encode_token=encode_token)

        cand_out = ckpt.run_hybrid(
            x_val, device=device, dtype=dtype, logits_only=True, return_hidden=use_hidden_kl,
            prepared_rem=prepared_rem, max_one_hot=pcfg.max_discrete_table,
            encode_token=encode_token, chunk_size=pcfg.chunk_size,
        ).logits
        new_r2: float | None = None
        if use_hidden_kl:
            assert orig_ent_val is not None and orig_expw_val is not None and prepared_rem is not None
            new_kl, new_tail = _kl_tail_hidden(
                orig_ent_val, orig_expw_val, cand_out, prepared_rem.reads, pos_mask_val,
            )
        elif ckpt.orig.out == 1:
            assert orig_logits_val is not None
            new_r2 = _scalar_r2(orig_logits_val, cand_out, pos_mask_val)
            new_kl = max(0.0, 1.0 - new_r2)
            new_tail = new_kl
        else:
            assert orig_logits_val is not None
            new_kl, new_tail = _kl_tail(
                orig_logits_val, cand_out, pos_mask_val, base_lse=orig_lse_val,
            )

        new_guard_kl: float | None = None
        new_guard_tail_kl: float | None = None
        new_probe_kl: float | None = None
        split_ok = True
        if probe_base_kl is not None:
            has_split_r = n_probe_val is not None and 0 < int(n_probe_val) < int(cand_out.shape[0])
            if has_split_r:
                n_p = int(n_probe_val)  # type: ignore[arg-type]
                pm_p = None if pos_mask_val is None else pos_mask_val[:n_p]
                pm_g = None if pos_mask_val is None else pos_mask_val[n_p:]
                if use_hidden_kl:
                    assert orig_ent_val is not None and orig_expw_val is not None and prepared_rem is not None
                    new_probe_kl, _ = _kl_tail_hidden(
                        orig_ent_val[:n_p], orig_expw_val[:n_p], cand_out[:n_p], prepared_rem.reads, pm_p,
                    )
                    new_guard_kl, new_guard_tail_kl = _kl_tail_hidden(
                        orig_ent_val[n_p:], orig_expw_val[n_p:], cand_out[n_p:], prepared_rem.reads, pm_g,
                    )
                elif ckpt.orig.out == 1:
                    assert orig_logits_val is not None
                    new_probe_kl = max(0.0, 1.0 - _scalar_r2(orig_logits_val[:n_p], cand_out[:n_p], pm_p))
                    g_r2 = _scalar_r2(orig_logits_val[n_p:], cand_out[n_p:], pm_g)
                    new_guard_kl = max(0.0, 1.0 - g_r2)
                    new_guard_tail_kl = new_guard_kl
                else:
                    assert orig_logits_val is not None
                    new_probe_kl, _ = _kl_tail(
                        orig_logits_val[:n_p], cand_out[:n_p], pm_p,
                        base_lse=(None if orig_lse_val is None else orig_lse_val[:n_p]),
                    )
                    new_guard_kl, new_guard_tail_kl = _kl_tail(
                        orig_logits_val[n_p:], cand_out[n_p:], pm_g,
                        base_lse=(None if orig_lse_val is None else orig_lse_val[n_p:]),
                    )
                if ckpt.orig.out == 1:
                    split_ok = (1.0 - new_guard_kl) >= pcfg.min_cum_r2
                else:
                    eff_tail_r = _effective_max_cum_tail_kl(pcfg)
                    eff_probe_inc_r = _effective_probe_max_kl_inc(pcfg)
                    g_tail_cap = _effective_tail_cap(eff_tail_r, best_guard_tail_kl)
                    split_ok = (
                        new_guard_kl <= float(pcfg.max_cum_kl) + 1e-12
                        and new_guard_tail_kl <= g_tail_cap + 1e-12
                        and new_probe_kl <= float(probe_base_kl) + eff_probe_inc_r + 1e-12
                    )
            else:
                new_probe_kl = new_kl
                if ckpt.orig.out > 1:
                    split_ok = new_probe_kl <= float(probe_base_kl) + _effective_probe_max_kl_inc(pcfg) + 1e-12

        if ckpt.orig.out == 1:
            assert new_r2 is not None
            prev_r2 = best_r2 if best_r2 is not None else (1.0 - best_kl)
            improved = (new_r2 > prev_r2 + 1e-7) and split_ok
        else:
            eff_tail_r2 = _effective_max_cum_tail_kl(pcfg)
            tail_cap_r = max(
                eff_tail_r2,
                (float(best_tail) + 1e-4) if best_tail is not None else eff_tail_r2,
            )
            improved = (new_kl < best_kl - 1e-7) and (new_tail <= tail_cap_r) and split_ok

        if improved:
            n_recal += 1
            best_kl = float(new_kl)
            best_tail = float(new_tail)
            if new_r2 is not None:
                best_r2 = float(new_r2)
            if new_guard_kl is not None:
                best_guard_kl = float(new_guard_kl)
            if new_guard_tail_kl is not None:
                best_guard_tail_kl = float(new_guard_tail_kl)
            if new_probe_kl is not None:
                best_probe_kl = float(new_probe_kl)
        else:
            for br, old_W, old_b in saved:
                br.W = old_W
                br.b = old_b
                br._w_dir_cache = None
            ckpt.refresh_site_in_inject_cache(sl, ssub, encode_token=encode_token)

    if _out_split is not None:
        _out_split["guard_kl"] = best_guard_kl
        _out_split["guard_tail_kl"] = best_guard_tail_kl
        _out_split["probe_kl"] = best_probe_kl
    return n_recal, best_kl, best_tail, best_r2


def _build_ckpt_seed_streams_and_inject(
    ckpt: DecompileCheckpoint,
    x: torch.Tensor,
    *,
    max_one_hot: int = 64,
    encode_token: Callable[[str], list[int]] | None = None,
    inj_dev: torch.device | None = None,
    inj_dt: torch.dtype | None = None,
    prepared_rem: interp.PreparedListing | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    chunk_size: int | None = None,
) -> tuple[dict[str, ledger_mod.LedgerStream], dict[tuple[int, str], torch.Tensor]]:
    """Reuse cached `(env, base_inject)` for committed `ckpt.circuits` on `x`, merging any committed
    site-level `r-refine` / `r-confidence` injects into a fresh copy of `inject_resid` so next-band
    `decompile(ckpt.remainder, ...)` sees exact hybrid residuals without polluting `_base_inject_cache`."""
    if not ckpt.circuits:
        return {}, {}
    B, T = int(x.shape[0]), int(x.shape[1])
    env_c, base_inj = ckpt._get_cached_env_and_inject(
        x, max_one_hot=max_one_hot, encode_token=encode_token,
        inj_dev=inj_dev, inj_dt=inj_dt, need_env=True,
    )
    # Copy & filter out `"output"` keys so `_base_inject_cache` is never mutated and `interp.interpret` only gets attn/mlp
    inject_resid: dict[tuple[int, str], torch.Tensor] = {
        k: v for k, v in base_inj.items() if k[1] in ("attn", "mlp")
    }
    site_rr_circs = [c for c in ckpt.circuits if _has_site_r_refine_bridges(c)]
    if site_rr_circs:
        dev_i = inj_dev if inj_dev is not None else torch.device("cpu")
        dt_i = inj_dt if inj_dt is not None else torch.float32
        ev_dev = device if device is not None else (prepared_rem.device if prepared_rem is not None else dev_i)
        ev_dt = dtype if dtype is not None else (prepared_rem.dtype if prepared_rem is not None else dt_i)
        pred_masks_rr: dict[int, torch.Tensor | None] = {}
        ckey_s: tuple[bytes, tuple[int, ...], str] | None = None
        x_cpu_s: torch.Tensor | None = None
        cver_s = ckpt._circuits_version
        for c_rr in site_rr_circs:
            if c_rr.pred_in_expr is not None:
                if ckey_s is None:
                    ckey_s, x_cpu_s = _tensor_content_key(x)
                pk_s = ckpt._pred_mask_key(ckey_s, c_rr, cver_s)
                pm_cached = _lru_get(ckpt._pred_mask_cache, pk_s)
                if pm_cached is not None:
                    pred_masks_rr[id(c_rr)] = pm_cached
                else:
                    assert x_cpu_s is not None
                    sv_pm = ledger_mod._eval_expr_on_env(
                        ckpt.orig, c_rr.pred_in_expr, x_cpu_s, [],
                        tokenizer=ckpt.tokenizer, encode_token=encode_token, initial_env=env_c,
                    )
                    pm_t = sv_pm.data.bool() if sv_pm is not None else torch.zeros((B, T), dtype=torch.bool)
                    _lru_put(ckpt._pred_mask_cache, pk_s, pm_t, _PRED_MASK_CACHE_CAP)
                    pred_masks_rr[id(c_rr)] = pm_t
        rr_inj = ckpt._eval_site_r_refine_injects(
            x, site_rr_circs,
            base_inject=inject_resid,
            pred_masks_by_circ=pred_masks_rr,
            prepared_rem=prepared_rem,
            device=ev_dev, dtype=ev_dt, inj_dev=dev_i, inj_dt=dt_i,
            chunk_size=chunk_size,
        )
        for k_rr, v_rr in rr_inj.items():
            inject_resid[k_rr] = v_rr if k_rr not in inject_resid else (inject_resid[k_rr] + v_rr)

    seed_streams: dict[str, ledger_mod.LedgerStream] = {}
    shared_zero_delta = np.broadcast_to(np.zeros((1, 1, 1), dtype=np.float32), (B, T, 1))

    for c in ckpt.circuits:
        if _is_post_draft(c):
            continue
        sv = env_c.get(c.name)
        if not isinstance(sv, shrdlu.StreamVal) or sv.data.ndim != 2:
            continue
        w_dir: np.ndarray | None = None
        max_l = -1
        sub_l = "attn"
        if not c.bridges and c.units:
            _sub_ord = {"attn": 0, "mlp": 1, "readout": 2}
            best_key = (-1, -1)
            for u in c.units:
                rp = _parse_router_unit(u)
                site_u: tuple[int, str] | None = None
                if rp is not None:
                    l_r, kind_r = rp
                    if l_r is None and kind_r == "readout_router":
                        site_u = (ckpt.orig.n_layers, "readout")
                    elif l_r is not None and kind_r == "mlp_router":
                        site_u = (l_r, "mlp")
                    elif l_r is not None and kind_r == "attn_router":
                        site_u = (l_r, "attn")
                else:
                    site_u = _unit_site(u)
                if site_u is not None:
                    k_u = (site_u[0], _sub_ord.get(site_u[1], 0))
                    if k_u >= best_key:
                        best_key = k_u
                        max_l, sub_l = site_u
        for br in c.bridges:
            if br.layer >= max_l:
                max_l = br.layer
                sub_l = br.sublayer
            w_row = br.get_w_dir()
            if w_row is not None:
                w_dir = w_row if w_dir is None else (w_dir + w_row)
        sym_np = sv.data.detach().to(dtype=torch.float32, device="cpu").numpy()
        seed_streams[c.name] = ledger_mod.LedgerStream(
            name=c.name,
            kind=sv.kind,
            expr=c.expr,
            delta=shared_zero_delta,
            sym=sym_np,
            units=list(c.units),
            bank_dof=c.bank_dof,
            expr_dof=c.expr_dof,
            causal_kl=c.local_kl,
            control_kl=c.ctrl_kl,
            subspace_r2=c.subspace_r2,
            layer=max_l,
            sublayer=sub_l,
            notes=c.gloss or c.name,
            write_dir=w_dir,
            external=True,
        )
    return seed_streams, inject_resid


def compact_checkpoint(
    ckpt: DecompileCheckpoint,
    x_val: torch.Tensor | None = None,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Exact-simplify & lint `ckpt`'s v4 `.shrdlu` program and optionally re-verify cumulative fidelity."""
    prog = ckpt.build_program(simplify=True)
    lint_issues = shrdlu_opt.lint_shrdlu(prog, vocab_size=ckpt.orig.vocab if ckpt.tokenizer else None)
    lint_warnings = [msg for msg in lint_issues if msg.startswith("unused binding ")]
    lint_errors = [msg for msg in lint_issues if not msg.startswith("unused binding ")]
    out: dict[str, Any] = {
        "program_dof": shrdlu.program_dof(prog),
        "n_circuits": len(ckpt.circuits),
        "lint_errors": lint_errors,
        "lint_warnings": lint_warnings,
    }
    if x_val is not None:
        out["fidelity"] = ckpt.eval_cumulative_fidelity(x_val, device=device, dtype=dtype)
    return out
