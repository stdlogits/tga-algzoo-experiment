"""Persistent hybrid decompilation checkpoint (`DecompileCheckpoint`), bridge recalibration, and compaction."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from collections.abc import Callable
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
    _eval_bridge_delta,
    _eval_bridges_by_site,
    _expand_inject_for_br,
    _fit_bridge,
    _interpret_logits_chunked,
    _is_large_vec_ema_expr,
    _is_post_draft,
    _is_v4_score_expr,
    _kl_tail,
    _kl_tail_hidden,
    _load_listing_npz,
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
        self._remainder = copy.deepcopy(orig) if (remainder is None or remainder is orig) else remainder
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
        self._peeled_sig: tuple[int, int, int] | None = None
        self._peeled_units_cache: set[str] = set()
        self._peeled_routers_cache: set[str] = set()
        # Decoupled symbolic env cache keyed by 16-byte blake2b content hash (LRU cap 16).
        # Never invalidated by bridge weight updates or merges!
        self._env_cache: dict[
            tuple[bytes, tuple[int, ...], str],
            tuple[tuple[str, ...], dict[str, Any]],
        ] = {}
        # Maps (content_key, max_one_hot, dev, dt) -> (x_cpu, cver, mver, n_circuits, last_cid, env_dict, base_inject)
        self._base_inject_cache: dict[
            tuple[Any, ...],
            tuple[torch.Tensor, int, int, int, int, dict[str, Any], dict[tuple[int, str], torch.Tensor]],
        ] = {}
        # Maps (content_key, circuit_name, circuits_ver) -> pred_mask_tensor
        self._pred_mask_cache: dict[
            tuple[Any, ...],
            torch.Tensor,
        ] = {}
        # Lightweight single-entry expanded AST cache for `eval_inject_chunk`
        self._chunk_prog_cache: tuple[tuple[Any, ...], shrdlu.Program] | None = None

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
        self._remainder_units_cache = None
        self._version += 1
        self._merge_version += 1
        self._merge_deltas.clear()
        self._merge_deltas_min_mver = self._merge_version

    def invalidate_remainder_units(self, *, invalidate_cache: bool = False) -> None:
        self._remainder_units_cache = None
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
            self._base_inject_cache.clear()
            self._pred_mask_cache.clear()
            self._chunk_prog_cache = None

    def _circuits_sig(self) -> tuple[int, int, int]:
        n = len(self.circuits)
        return (self._circuits_version, n, id(self.circuits[-1]) if n else 0)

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
                by_ck.setdefault((True, c_ex.kind, dt_k, pr_k, ck_ex), idx)
            else:
                by_name.setdefault(c_ex.name, idx)
                by_ck.setdefault((False, ck_ex), idx)
        self._circuit_by_name = by_name
        self._circuit_by_ck = by_ck
        self._idx_sig = sig

    def _ensure_peeled_caches(self) -> None:
        sig = self._circuits_sig()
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
        self._circuits_version += 1
        self._merge_version += 1
        self._merge_deltas.clear()
        self._merge_deltas_min_mver = self._merge_version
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
            x_cpu, _, _, n_old, last_old, env_d, inj_d = ent
            if n_old != n_cur or last_old != last_cid:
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
        """Advance live `_base_inject_cache` entries for `x_val` by adding already-computed `extra_inj`."""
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
            x_cpu, cver_e, _, n_old, last_old, env_d, inj_d = ent
            if cver_e != pre_cver or n_old != pre_n or last_old != pre_last_cid:
                continue
            _, _, dev_s, dt_s = cache_k
            dev_k, dt_k = self._parse_cache_dev_dt(dev_s, dt_s)
            new_inj = dict(inj_d)
            if extra_inj:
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

        # 1. Compose `_env_cache` for `x_target` if every part is already cached at current `pre_names`
        pre_names = tuple(c.name for c in self.circuits if not _is_post_draft(c))
        env_composed: dict[str, Any] = {}
        env_ent_t = self._env_cache.get(ckey_t)
        if env_ent_t is not None and env_ent_t[0] == pre_names:
            env_composed = env_ent_t[1]
        else:
            part_envs: list[tuple[dict[str, Any], int, int]] = []
            all_env_ok = True
            for ck_p, s_p, e_p, _ in part_keys:
                pe = self._env_cache.get(ck_p)
                if pe is None or pe[0] != pre_names:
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
                        _lru_put(self._env_cache, ckey_t, (pre_names, comp_e), 16)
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
            16,
        )
        return True

    def commit_circuit(
        self,
        cand: PeeledCircuit,
        *,
        _update_inject_cache: bool = True,
    ) -> tuple[PeeledCircuit, bool]:
        """Commit `cand` into `self.circuits`, merging cross-layer canonical duplicates cleanly.

        When an existing circuit `c_exist` has identical `shrdlu_opt._canonical_key(expr)`,
        merges units, bridges (summing `W` and `b` for matching `(layer, sublayer, feat_kind, W.shape)`),
        `bank_dof`, unit-weighted `subspace_r2`, and renamed `score_exprs` into `c_exist`.
        Returns `(committed_circuit, was_merged)`.
        """
        cand.def_head = "define"
        self._ensure_circuit_indexes()
        peeled_valid = self._peeled_sig == self._circuits_sig()
        ck = shrdlu_opt._canonical_key(cand.expr)
        cand_is_pd = _is_post_draft(cand)
        cand_dt_key = tuple(sorted(set(int(t) for t in cand.draft_trig))) if cand_is_pd else ()
        cand_pred_key = shrdlu_opt._canonical_key(cand.pred_in_expr) if (cand_is_pd and cand.pred_in_expr is not None) else None
        lookup_ck = (True, cand.kind, cand_dt_key, cand_pred_key, ck) if cand_is_pd else (False, ck)

        target_idx: int | None = None
        if not cand_is_pd and isinstance(cand.expr, str):
            target_idx = self._circuit_by_name.get(cand.expr)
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
            new_sig = self._circuits_sig()
            self._idx_sig = new_sig
            if peeled_valid:
                if cand.kind == "router":
                    for u in cand.units:
                        us = str(u).rstrip("+-")
                        if _parse_router_unit(us) is not None:
                            self._peeled_routers_cache.add(us)
                else:
                    for u in cand.units:
                        us = str(u).rstrip("+-")
                        if _unit_site(us) is not None:
                            self._peeled_units_cache.add(us)
                self._peeled_sig = new_sig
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
                            ex_br.proj is not None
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
                        proj=(br.proj.astype(np.float32).copy() if br.proj is not None else None),
                    )
                )

        target.bank_dof += int(cand.bank_dof)
        tot_u = old_n + new_n
        if tot_u > 0:
            target.subspace_r2 = round(
                (float(target.subspace_r2) * old_n + float(cand.subspace_r2) * new_n) / float(tot_u),
                4,
            )

        if cand.score_exprs:
            rename_map = {cand.name: target.name} if cand.name != target.name else {}
            existing_rks = {shrdlu.format_expr(r, width=10_000) for r in target.score_exprs}
            for r in cand.score_exprs:
                r_ren = shrdlu_opt._rename_expr(copy.deepcopy(r), rename_map) if rename_map else copy.deepcopy(r)
                rk = shrdlu.format_expr(r_ren, width=10_000)
                if rk not in existing_rks:
                    existing_rks.add(rk)
                    target.score_exprs.append(r_ren)

        old_cver = self._circuits_version
        self._version += 1
        self._circuits_version += 1
        self._merge_version += 1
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
            else:
                for u in new_u:
                    us = str(u).rstrip("+-")
                    if _unit_site(us) is not None:
                        self._peeled_units_cache.add(us)
            self._peeled_sig = new_sig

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
                if not env_d:
                    env_d = self._get_cached_env(x_cpu)
                delta_by_site, ok_add = _eval_bridges_by_site(
                    [(target.name, target.expr, br_delta_copies)],
                    self.orig, x_cpu, env_d,
                    max_one_hot=max_oh_k, dev_t=dev_k, dt_t=dt_k,
                    tokenizer=self.tokenizer,
                )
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
        max_kl_eff = pcfg.simplify_max_kl
        max_tail_eff = pcfg.simplify_max_tail_kl
        if self.orig.out < 256:
            # Auto-tighten on small/exact tasks so exact behavior stays preserved.
            max_kl_eff = min(float(max_kl_eff), 0.005)
            max_tail_eff = min(float(max_tail_eff), 0.02)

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
                    refine_rules_raw.append(copy.deepcopy(r))
                continue
            body.append(["define", c.name, copy.deepcopy(c.expr)])
            names.append(c.name)
            base_score_terms.extend(c.score_exprs)

        rem_live = self.remainder_units
        bound_now = set(names) | {"in", "out", "x", "pos", "n"}
        all_score_terms = base_score_terms + list(self.score_exprs)

        refine_rules: list[Any] = []
        if refine_rules_raw:
            seen_rrk: set[str] = set()
            bound_ref = bound_now | {"draft", "top"}
            for r in refine_rules_raw:
                refs_r: set[str] = set()
                shrdlu_opt._collect_free_refs(r, refs_r)
                if refs_r <= bound_ref:
                    rk = shrdlu.format_expr(r, width=10_000)
                    if rk not in seen_rrk:
                        seen_rrk.add(rk)
                        refine_rules.append(copy.deepcopy(r))

        can_be_none = False
        if self.final_expr is not None and rem_live == 0 and not refine_rules:
            body.append(copy.deepcopy(self.final_expr))
            can_be_none = ledger_mod._expr_may_be_none(self.final_expr)
        elif self.orig.vocab is not None and self.orig.out > 1 and (all_score_terms or refine_rules or rem_live > 0):
            terms: list[Any] = []
            seen_rk: set[str] = set()
            for r in all_score_terms:
                refs: set[str] = set()
                shrdlu_opt._collect_free_refs(r, refs)
                if refs <= bound_now:
                    rk = shrdlu.format_expr(r, width=10_000)
                    if rk not in seen_rk:
                        seen_rk.add(rk)
                        terms.append(copy.deepcopy(r))
            if rem_live > 0 or not terms:
                hole_in = names[-16:] if names else ["in"]
                terms.append(ledger_mod._hole_expr(hole_in, ["vec", "out"]))
            draft_expr = ledger_mod._score_sum_expr(terms)
            if refine_rules:
                body.append(["define", "draft", draft_expr])
                body.append(["define", "top", ["argmax", "draft"]])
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
            sites = " ".join(f"(at L{b.layer} {b.sublayer} {b.feat_kind} {b.W.shape[0]}x{b.W.shape[1]})" for b in c.bridges)
            lines.append(
                f"  (bridge {c.name} (kind {c.kind}) (source {c.source}) (round {c.round_added}) "
                f"(dof {c.expr_dof}/{c.bank_dof}) {sites} (units {u_str}))"
            )
        return "\n".join(lines) + ")\n"

    def _get_cached_env(
        self,
        x: torch.Tensor,
        *,
        encode_token: Callable[[str], list[int]] | None = None,
        _ckey_xcpu: tuple[tuple[bytes, tuple[int, ...], str], torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Return decoupled symbolic `env` for all pre-draft `self.circuits` on `x` (immune to bridge edits/merges)."""
        pre_circs = [c for c in self.circuits if not _is_post_draft(c)]
        pre_names = tuple(c.name for c in pre_circs)
        ek, x_cpu = _ckey_xcpu if _ckey_xcpu is not None else _tensor_content_key(x)
        ent = _lru_get(self._env_cache, ek)
        if ent is not None:
            old_names, env_old = ent
            if old_names == pre_names:
                return env_old
            if len(old_names) < len(pre_names) and pre_names[: len(old_names)] == old_names:
                new_circs = pre_circs[len(old_names) :]
                inc_body: list[Any] = [
                    ["define", c.name, c.expr]
                    for c in new_circs
                    if not _is_large_vec_ema_expr(c.expr, self.orig.out)
                ]
                if not inc_body:
                    env_new = env_old
                else:
                    inc_body.append(0)
                    p_inc = ledger_mod._make_program(
                        self.orig, int(x_cpu.shape[1]), inc_body, tokenizer=self.tokenizer,
                    )
                    env_new = shrdlu.eval_program(
                        p_inc, x_cpu, encode_token=encode_token, vocab_size=self.orig.out,
                        initial_env=(env_old if env_old else None), skip_check=True,
                    ).env
                _lru_put(self._env_cache, ek, (pre_names, env_new), 16)
                return env_new

        prog = self.build_program(simplify=False, seq_len=int(x_cpu.shape[1]))
        ev = _call_eval_bindings_env(
            prog, x_cpu, encode_token=encode_token, vocab_size=self.orig.out,
        )
        _lru_put(self._env_cache, ek, (pre_names, ev.env), 16)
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
                    16,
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
                16,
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
            16,
        )
        return env_fresh, base_inject

    def eval_inject_chunk(
        self,
        x_chunk: torch.Tensor,
        *,
        max_one_hot: int = 64,
        encode_token: Callable[[str], list[int]] | None = None,
        inj_dev: torch.device | None = None,
        inj_dt: torch.dtype | None = None,
        prog: shrdlu.Program | None = None,
    ) -> dict[tuple[int, str], torch.Tensor]:
        """Evaluate committed pre-draft bridge injections on `x_chunk` without populating tensor caches."""
        pre_circs = [c for c in self.circuits if not _is_post_draft(c)]
        pre_items = [(c.name, c.expr, c.bridges) for c in pre_circs if c.bridges]
        if not pre_items:
            return {}
        dev_t = inj_dev if inj_dev is not None else torch.device("cpu")
        dt_t = inj_dt if inj_dt is not None else torch.float32
        x_cpu = x_chunk.detach().cpu()
        seq_len = int(x_cpu.shape[1])
        prog_key = (
            self._circuits_version,
            self._merge_version,
            len(self.circuits),
            id(self.circuits[-1]) if self.circuits else 0,
            self.round_idx,
            seq_len,
            id(prog) if prog is not None else 0,
        )
        cached_p = self._chunk_prog_cache
        if cached_p is not None and cached_p[0] == prog_key:
            exp_prog = cached_p[1]
        else:
            raw_prog = prog if prog is not None else self.build_program(simplify=False, seq_len=seq_len)
            bind_prog = _build_bindings_program(raw_prog, seq_len, vocab_size=self.orig.out)
            exp_prog = shrdlu.expand_macros(bind_prog)
            self._chunk_prog_cache = (prog_key, exp_prog)
        ev = _call_eval_bindings_env(
            exp_prog, x_cpu, encode_token=encode_token, vocab_size=self.orig.out, already_expanded=True,
        )
        env_c = ev.env
        try:
            inject_out, _ = _eval_bridges_by_site(
                pre_items, self.orig, x_cpu, env_c,
                max_one_hot=max_one_hot, dev_t=dev_t, dt_t=dt_t,
                encode_token=encode_token, tokenizer=self.tokenizer,
            )
        finally:
            env_c.clear()
            del env_c, ev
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
    ) -> interp.Run:
        """Execute `P_sym(x) + M_rem(x)` simultaneously in one forward pass via residual injection."""
        dev, dt = resolve_eval_device_dtype(device, dtype, fallback_device=x.device, work_size=x.numel() * self.orig.d)
        B = int(x.shape[0])
        T_seq = int(x.shape[1])
        do_chunk = chunk_size is not None and chunk_size > 0 and B > chunk_size
        keep_on_dev = (dev.type in ("cuda", "mps")) and (B * T_seq <= 8192)
        inj_dev = dev if (keep_on_dev or not (do_chunk or base_segments is not None)) else torch.device("cpu")
        inj_dt = dt if (keep_on_dev or not (do_chunk or base_segments is not None)) else torch.float32

        cver_pd = self._circuits_version
        ckey_pd: tuple[bytes, tuple[int, ...], str] | None = None
        x_cpu_pd: torch.Tensor | None = None
        need_env_pd = False
        for c in self.circuits:
            if (
                _is_post_draft(c)
                and c.bridges
                and c.kind != "copy-suppress"
                and c.draft_trig
                and c.pred_in_expr is not None
            ):
                if ckey_pd is None:
                    ckey_pd, x_cpu_pd = _tensor_content_key(x)
                pk_c = (ckey_pd, c.name, cver_pd)
                if pk_c not in self._pred_mask_cache:
                    need_env_pd = True
                    break
        env_cur, base_inject = self._get_cached_env_and_inject(
            x, max_one_hot=max_one_hot, encode_token=encode_token,
            inj_dev=inj_dev, inj_dt=inj_dt, need_env=need_env_pd,
        )

        # Separate post-draft `r-refine` & `copy-suppress` circuits from pre-draft `base_inject` circuits!
        active_post_draft: list[Any] = []
        for c in self.circuits:
            if not _is_post_draft(c) or not c.bridges:
                continue
            if c.kind == "copy-suppress":
                for br in c.bridges:
                    active_post_draft.append(_PostDraftEntry(draft_trig=[], bridge=br, is_copy_suppress=True))
                continue
            if not c.draft_trig:
                continue
            pm_c: torch.Tensor | None = None
            if c.pred_in_expr is not None:
                if ckey_pd is None:
                    ckey_pd, x_cpu_pd = _tensor_content_key(x)
                pk_c = (ckey_pd, c.name, cver_pd)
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
                    _lru_put(self._pred_mask_cache, pk_c, pm_c, 64)
            for br in c.bridges:
                active_post_draft.append(_PostDraftEntry(draft_trig=c.draft_trig, bridge=br, pred_mask=pm_c))
        if extra_post_draft:
            active_post_draft.extend(extra_post_draft)
        has_post_draft = bool(active_post_draft)
        W_U_post: torch.Tensor | None = None
        W_E_post: torch.Tensor | None = None
        if has_post_draft:
            W_U_post = (
                prepared_rem.reads
                if prepared_rem is not None
                else torch.as_tensor(np.ascontiguousarray(self.remainder.reads), device=dev, dtype=dt)
            )
            if any(isinstance(ep, _PostDraftEntry) and ep.is_copy_suppress for ep in active_post_draft):
                W_E_post = (
                    prepared_rem.embed
                    if (prepared_rem is not None and getattr(prepared_rem, "embed", None) is not None)
                    else torch.as_tensor(np.ascontiguousarray(self.orig.embed), device=dev, dtype=dt)
                )
        need_hidden_inner = return_hidden or has_post_draft

        def _finalize_logits_only(raw_out: torch.Tensor) -> interp.Run:
            if not has_post_draft:
                return interp.Run(logits=raw_out)
            assert W_U_post is not None
            final_hid = _apply_post_draft_hidden(
                raw_out, active_post_draft, W_U_post, x_tok=x, W_E_dt=W_E_post,
            )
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
            max_site_idx = order.get(f"L{max_resume_layer} attn") if max_resume_layer is not None else None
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

        if do_chunk:
            assert chunk_size is not None
            if logits_only:
                lg_all = _interpret_logits_chunked(
                    self.remainder, x, chunk_size=chunk_size, device=dev, dtype=dt,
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
            lg_parts: list[torch.Tensor] = []
            sub_runs: list[interp.Run] = []
            for s in range(0, B, chunk_size):
                e = min(B, s + chunk_size)
                ab_c = _slice_tensor_map(ablate, s, e, B, dev, dt)
                inj_c = _expand_inject_for_br(
                    _slice_tensor_map(inject_resid or None, s, e, B, dev, dt), self.remainder, e - s, T_seq
                )
                r_c = interp.interpret(
                    self.remainder, x[s:e].to(dev), dtype=dt, device=dev, logits_only=False,
                    return_hidden=need_hidden_inner, defer_units=False, prepared=prep,
                    ablate=ab_c, inject_resid=inj_c,
                )
                lg_d = r_c.logits.detach()
                lg_parts.append(lg_d if lg_d.device == lg_dev else lg_d.to(lg_dev))
                sub_runs.append(r_c)
            br_dev = dev if dev.type in ("cuda", "mps") else torch.device("cpu")
            if keep_on_dev:
                res_all = {k: torch.cat([r.resid[k].detach() for r in sub_runs], dim=0) for k in sub_runs[0].resid}
                layers_cat = [
                    {
                        kk: (
                            torch.cat([r.layers[l_i][kk].detach() for r in sub_runs], dim=0)
                            if isinstance(vv, torch.Tensor)
                            else vv
                        )
                        for kk, vv in sub_runs[0].layers[l_i].items()
                    }
                    for l_i in range(self.remainder.n_layers)
                ]
            else:
                res_all = {k: torch.cat([r.resid[k].detach().cpu() for r in sub_runs], dim=0) for k in sub_runs[0].resid}
                layers_cat = [
                    {
                        kk: (
                            torch.cat([r.layers[l_i][kk].detach().cpu() for r in sub_runs], dim=0)
                            if isinstance(vv, torch.Tensor)
                            else vv
                        )
                        for kk, vv in sub_runs[0].layers[l_i].items()
                    }
                    for l_i in range(self.remainder.n_layers)
                ]
            out_run = interp.Run(logits=torch.cat(lg_parts, dim=0), resid=res_all, layers=layers_cat)
            if self.remainder.routing_block_size > 0:
                if getattr(sub_runs[0], "br_banks", None) is not None:
                    out_run.br_banks = ledger_mod._concat_br_objs([r.br_banks for r in sub_runs], target_dev=br_dev)
                if getattr(sub_runs[0], "br_state", None) is not None:
                    out_run.br_state = ledger_mod._concat_br_objs([r.br_state for r in sub_runs], target_dev=br_dev)
            if has_post_draft and "output" in out_run.resid:
                assert W_U_post is not None
                r_o = out_run.resid["output"]
                if self.remainder.readout == "last" and r_o.shape[1] > 1:
                    r_o = r_o[:, -1:]
                draft_h = F.rms_norm(r_o.to(device=dev, dtype=dt), (self.remainder.d,), None, asm.EPS)
                final_h = _apply_post_draft_hidden(
                    draft_h, active_post_draft, W_U_post, x_tok=x, W_E_dt=W_E_post,
                )
                if return_hidden:
                    out_run.logits = final_h.to(out_run.logits.device)
                else:
                    final_lg = _project_hidden_to_logits(
                        final_h, W_U_post, readout=self.remainder.readout, chunk_size=chunk_size,
                    )
                    out_run.logits = final_lg.to(out_run.logits.device)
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
            prepared=prepared_rem,
            ablate=ablate,
            inject_resid=_expand_inject_for_br(inject_resid or None, self.remainder, B, T_seq),
        )
        if has_post_draft and "output" in full_r.resid:
            assert W_U_post is not None
            r_o = full_r.resid["output"]
            if self.remainder.readout == "last" and r_o.shape[1] > 1:
                r_o = r_o[:, -1:]
            draft_h = F.rms_norm(r_o.to(device=dev, dtype=dt), (self.remainder.d,), None, asm.EPS)
            final_h = _apply_post_draft_hidden(
                draft_h, active_post_draft, W_U_post, x_tok=x, W_E_dt=W_E_post,
            )
            if return_hidden:
                full_r.logits = final_h
            else:
                final_lg = _project_hidden_to_logits(
                    final_h, W_U_post, readout=self.remainder.readout,
                    chunk_size=(chunk_size if chunk_size is not None and chunk_size > 0 else 32),
                )
                full_r.logits = final_lg.to(full_r.logits.device)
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
                bm_entry: dict[str, Any] = {
                    "layer": br.layer, "sublayer": br.sublayer,
                    "feat_kind": br.feat_kind, "domain": br.domain,
                    "W_key": wk, "b_key": bk,
                }
                if br.proj is not None:
                    pk = f"c{ci}_b{bi}_proj"
                    bridge_arrays[pk] = br.proj.astype(np.float32)
                    bm_entry["proj_key"] = pk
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
            }
            if c.pred_in_expr is not None:
                cm_entry["pred_in_expr"] = c.pred_in_expr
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
        circuits: list[PeeledCircuit] = []
        try:
            for cm in manifest["circuits"]:
                brs: list[SiteBridge] = []
                for bm in cm["bridges"]:
                    if bridge_z is not None and bm["W_key"] in bridge_z:
                        pk = bm.get("proj_key")
                        proj_arr = bridge_z[pk].copy() if (pk and pk in bridge_z) else None
                        brs.append(
                            SiteBridge(
                                layer=int(bm["layer"]), sublayer=str(bm["sublayer"]),
                                feat_kind=str(bm["feat_kind"]), domain=bm["domain"],
                                W=bridge_z[bm["W_key"]].copy(), b=bridge_z[bm["b_key"]].copy(),
                                proj=proj_arr,
                            )
                        )
                se_raw = cm.get("score_exprs")
                if se_raw is None:
                    se_raw = cm.get("combine_rules", [])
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
        ckpt._total_orig_units = int(manifest.get("total_orig_units", max(1, _count_ov_mlp_units(orig_lst))))
        ckpt._total_orig_all_units = int(manifest.get("total_orig_all_units", max(1, _count_all_units(orig_lst))))
        return ckpt


def _recalibrate_site_bridges(
    ckpt: DecompileCheckpoint,
    site_records: dict[tuple[int, str], list[tuple[PeeledCircuit, np.ndarray, np.ndarray]]],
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
    pre_step_site_bridges: dict[tuple[int, int, str], tuple[np.ndarray, np.ndarray]] | None = None,
    encode_token: Callable[[str], list[int]] | None = None,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[int, float, float | None, float | None]:
    """End-of-band per-site joint bridge recalibration strictly on train split `[:vs]`.

    For each `(layer, sublayer)` that received >= 2 newly committed pre-draft circuits in a band,
    jointly refits the stacked `[sum F_i, d]` bridge matrix against the exact summed train target
    delta of those circuits' units (weighted by `site_metrics[(layer, sublayer)]` when available),
    preserving any pre-step merged bridge weights `(W_old, b_old)` intact.
    Keeps the updated bridges ONLY if held-out cumulative KL (or scalar R^2) strictly improves!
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

    for (sl, ssub), recs in sorted(site_records.items()):
        # Aggregate per distinct committed circuit (merging delta_tr if a circuit merged multiple commits)
        by_cid: dict[int, tuple[PeeledCircuit, np.ndarray, np.ndarray]] = {}
        for circ_obj, f_tr, d_tr in recs:
            cid = id(circ_obj)
            if cid not in by_cid:
                by_cid[cid] = (circ_obj, f_tr, d_tr.copy())
            else:
                c0, f0, d0 = by_cid[cid]
                if d0.shape == d_tr.shape:
                    by_cid[cid] = (c0, f0, d0 + d_tr)
        if len(by_cid) < 2:
            continue

        entries: list[tuple[int, SiteBridge, np.ndarray, int]] = []
        Y_sum: np.ndarray | None = None
        for cid, (circ_obj, f_tr, d_tr) in by_cid.items():
            f_dim = int(f_tr.shape[-1])
            br_match = next(
                (
                    br for br in circ_obj.bridges
                    if br.layer == sl and br.sublayer == ssub
                    and br.feat_kind != "tok_scalar"
                    and br.W.shape[0] == f_dim
                ),
                None,
            )
            if br_match is None:
                continue
            entries.append((cid, br_match, f_tr.reshape(-1, f_dim).astype(np.float64), f_dim))
            d_flat = d_tr.reshape(-1, d).astype(np.float64)
            Y_sum = d_flat if Y_sum is None else (Y_sum + d_flat)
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
            pre_wb = pre_step_site_bridges.get((cid, sl, ssub)) if pre_step_site_bridges else None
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

        if ckpt.orig.out == 1:
            assert new_r2 is not None
            prev_r2 = best_r2 if best_r2 is not None else (1.0 - best_kl)
            improved = new_r2 > prev_r2 + 1e-7
        else:
            tail_cap_r = max(
                float(pcfg.max_cum_tail_kl),
                (float(best_tail) + 1e-4) if best_tail is not None else float(pcfg.max_cum_tail_kl),
            )
            improved = (new_kl < best_kl - 1e-7) and (new_tail <= tail_cap_r)

        if improved:
            n_recal += 1
            best_kl = float(new_kl)
            best_tail = float(new_tail)
            if new_r2 is not None:
                best_r2 = float(new_r2)
        else:
            for br, old_W, old_b in saved:
                br.W = old_W
                br.b = old_b
                br._w_dir_cache = None
            ckpt.refresh_site_in_inject_cache(sl, ssub, encode_token=encode_token)

    return n_recal, best_kl, best_tail, best_r2


def _build_ckpt_seed_streams_and_inject(
    ckpt: DecompileCheckpoint,
    x: torch.Tensor,
    *,
    max_one_hot: int = 64,
    encode_token: Callable[[str], list[int]] | None = None,
    inj_dev: torch.device | None = None,
    inj_dt: torch.dtype | None = None,
) -> tuple[dict[str, ledger_mod.LedgerStream], dict[tuple[int, str], torch.Tensor]]:
    """Reuse cached `(env, base_inject)` for committed `ckpt.circuits` on `x` and return:
      - `seed_streams`: external `LedgerStream`s carrying symbolic streams + bridge write directions
      - `inject_resid`: exact `[B, T, d]` residual injection map for `decompile(ckpt.remainder, ...)`
    """
    if not ckpt.circuits:
        return {}, {}
    B, T = int(x.shape[0]), int(x.shape[1])
    env_c, inject_resid = ckpt._get_cached_env_and_inject(
        x, max_one_hot=max_one_hot, encode_token=encode_token,
        inj_dev=inj_dev, inj_dt=inj_dt, need_env=True,
    )
    seed_streams: dict[str, ledger_mod.LedgerStream] = {}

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
        sym_np = sv.data.detach().float().cpu().numpy().astype(np.float64)
        seed_streams[c.name] = ledger_mod.LedgerStream(
            name=c.name,
            kind=sv.kind,
            expr=c.expr,
            delta=np.zeros((B, T, 1), dtype=np.float32),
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
