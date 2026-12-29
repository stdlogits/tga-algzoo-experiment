"""Post-lowering optimization passes, finalization into `asm.Listing`, and LM target projection."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any

import numpy as np

from ...etaoin import asm
from .gauge import normalize_hyperball_gauge
from .ir import (
    WRITE_SCALE,
    _HeadSpec,
    _LayerBuilder,
    _pad_vec,
    _scipy_cho_factor,
    _scipy_cho_solve,
)


class _PassesMixin:
    # --- Block AttnRes static overwrite router analysis ---
    def _maybe_enable_overwrite_routers(self, reads: np.ndarray) -> None:
        """Detect when readout depends ONLY on slots written in the final routing block (no `bank_0` / anchor read!)
        so a static overwrite router `(router 0 (bias -15 ... 15))` lets final-block outputs reuse `bank_0` slots
        at 0 unit cost and 0 interference across `btga`, `hybrid`, AND `bgdn`!"""
        if self._custom_readout_router is not None or self._scalar_readout or self.out_dim < 2:
            return
        if not self.layers or self.prog.blocks is not None:
            return
        ro_cols = set(np.flatnonzero(np.abs(reads).max(axis=0) > 1e-12).tolist())
        if not ro_cols or any(s < self._n_embed_slots for s in ro_cols):
            return
        # Determine the final routing block boundaries!
        n_l = len(self.layers)
        if self.prog.arch == "hybrid":
            if self._hybrid_period is None:
                K_est = n_l + 1
                last_blk_start = 0
            else:
                K_est = self._hybrid_period
                last_blk_start = ((n_l - 1) // K_est) * K_est
        elif self.prog.arch == "btga":
            last_blk_start = n_l - 1
        else:  # bgdn
            last_blk_start = 0

        final_written: set[int] = set()
        earlier_written: set[int] = set()
        for li, lb in enumerate(self.layers):
            wset = final_written if li >= last_blk_start else earlier_written
            for hd in lb.heads:
                for _, _, w_v in hd.ov_units:
                    wset.update(np.flatnonzero(np.abs(w_v) > 1e-12).tolist())
            for _, _, d_v in lb.mlps:
                wset.update(np.flatnonzero(np.abs(d_v) > 1e-12).tolist())
        # Ensure no later layer inside the final block writes on top of a readout slot or reads `bank_0`
        # if `ro_cols` were written before the final layer `n_l - 1`.
        if ro_cols.issubset(final_written) and not (ro_cols & earlier_written):
            self._overwrite_readout_bank_only = True
            if self.prog.arch == "btga" and n_l >= 2:
                self._use_per_layer_blocks = True

    # --- Head packing, Q/K fusion & liveness-based slot packing ---
    def _merge_compatible_heads(self) -> None:
        # Compute cross-layer `(max_H, max_nonunif_D)` for `btga` so merging uniform heads
        # never inflates `D_btga` beyond the non-uniform heads when spare head slots exist!
        btga_layers = [lb for lb in self.layers if lb.mixer == "btga"]
        max_btga_H = max((len(lb.heads) for lb in btga_layers), default=1)
        max_btga_nonunif_D = 1
        for lb in btga_layers:
            for hd in lb.heads:
                if hd.q_reads or hd.k_reads:
                    max_btga_nonunif_D = max(max_btga_nonunif_D, len(hd.q_reads), len(hd.k_reads), len(hd.ov_units))

        for lb in self.layers:
            if len(lb.heads) <= 1:
                continue
            is_bgdn = lb.mixer == "bgdn"
            merged: list[_HeadSpec] = []
            buckets: dict[tuple[Any, ...], list[Any]] = {}
            zero_d = np.zeros(self.d, dtype=np.float64)
            for hd in lb.heads:
                # For bGDN heads, allow true multi-channel head multiplexing whenever both heads
                # carry an explicit norm-reference channel (`bgdn_ref_ch`) or use non-normed writes!
                if is_bgdn and any(r == 100 for r in hd.ov_rho_pow) and hd.bgdn_ref_ch is None:
                    merged.append(hd)
                    continue
                q_pad = [_pad_vec(a, self.d) for a in hd.q_reads]
                k_pad = [_pad_vec(a, self.d) for a in hd.k_reads]
                is_unif_btga = (not is_bgdn) and (not q_pad) and (not k_pad)
                ar_h = (zero_d if hd.a_read is None else _pad_vec(hd.a_read, self.d)) if is_bgdn else None
                br_h = (zero_d if hd.b_read is None else _pad_vec(hd.b_read, self.d)) if is_bgdn else None
                b_key = tuple(sorted((qi, ki, round(bv, 6)) for qi, ki, bv in hd.B_entries))
                sig = (len(q_pad), len(k_pad), len(b_key), b_key, hd.bgdn_ref_ch is not None)
                cands = buckets.get(sig)
                placed = False
                if cands is not None:
                    for tgt, t_qpad, t_kpad, ar_t, br_t in cands:
                        if is_unif_btga and max_btga_H > 1 and len(lb.heads) <= max_btga_H:
                            if len(tgt.ov_units) + len(hd.ov_units) > max_btga_nonunif_D:
                                continue
                        if is_bgdn:
                            if abs(tgt.A_log - hd.A_log) > 1e-6 or abs(tgt.dt_bias - hd.dt_bias) > 1e-6:
                                continue
                            if not (np.allclose(ar_t, ar_h, atol=1e-6) and np.allclose(br_t, br_h, atol=1e-6)):
                                continue
                        else:
                            if len(tgt.gammas) != len(hd.gammas) or not np.allclose(tgt.gammas, hd.gammas, atol=1e-6):
                                continue
                            if tgt.gamma_inv_sqrt_D != hd.gamma_inv_sqrt_D:
                                continue
                        if not (
                            all(np.allclose(a, b, atol=1e-6) for a, b in zip(t_qpad, q_pad))
                            and all(np.allclose(a, b, atol=1e-6) for a, b in zip(t_kpad, k_pad))
                        ):
                            continue
                        if is_bgdn and not (
                            all(np.allclose(a, b, atol=1e-6) for a, b in zip(tgt.q_convs, hd.q_convs))
                            and all(np.allclose(a, b, atol=1e-6) for a, b in zip(tgt.k_convs, hd.k_convs))
                        ):
                            continue
                        if is_bgdn and hd.bgdn_ref_ch is not None and tgt.bgdn_ref_ch is not None:
                            # Deduplicate the shared norm-reference OV channel and rescale incoming writes!
                            # Cap multiplexed channels per head (<= 5 signal channels) so shared ref_amp stays accurate.
                            if len(tgt.ov_units) + len(hd.ov_units) - 1 > 6:
                                continue
                            ref_t = tgt.bgdn_ref_amp or 1.0
                            ref_h = hd.bgdn_ref_amp or 1.0
                            # Ensure matching ref conv kernel before deduplicating
                            if not np.allclose(tgt.v_convs[tgt.bgdn_ref_ch], hd.v_convs[hd.bgdn_ref_ch], atol=1e-5):
                                continue
                            w_sc = ref_t / max(ref_h, 1e-9)
                            for ci, ((g_v, v_v, w_v), rp) in enumerate(zip(hd.ov_units, hd.ov_rho_pow)):
                                if ci == hd.bgdn_ref_ch:
                                    continue
                                tgt.ov_units.append((g_v.copy(), v_v.copy(), w_v * w_sc))
                                tgt.ov_rho_pow.append(rp)
                                tgt.v_convs.append(hd.v_convs[ci].copy())
                            placed = True
                            break
                        tgt.ov_units.extend(hd.ov_units)
                        tgt.ov_rho_pow.extend(hd.ov_rho_pow)
                        if is_bgdn:
                            tgt.v_convs.extend(hd.v_convs)
                        placed = True
                        break
                if not placed:
                    merged.append(hd)
                    entry = (hd, q_pad, k_pad, ar_h, br_h)
                    buckets.setdefault(sig, []).append(entry)
            lb.heads = merged
            # Z-transform inverse-filter merge: fold stateless spherical-code lag-`k` bGDN shift head(s)
            # into an existing constant-decay (`r = 1 - beta`) bGDN head ONLY when the shifted slots are
            # read exclusively by scale-invariant attention Q/K (never by linear OV/MLP/if/readout)!
            if is_bgdn and len(lb.heads) >= 2:
                decay_targets = [h for h in lb.heads if h.z_decay_beta is not None]
                if decay_targets:
                    tgt = decay_targets[0]
                    beta_d = float(tgt.z_decay_beta)
                    r_d = 1.0 - beta_d
                    alpha_z = 0.002
                    # Collect every slot read by non-QK consumers (OV gate/v, MLP gate/up, a_read/b_read)
                    non_qk_slots: set[int] = set()
                    for lb2 in self.layers:
                        for h2 in lb2.heads:
                            for rv in (h2.a_read, h2.b_read):
                                if rv is not None:
                                    non_qk_slots.update(np.flatnonzero(np.abs(rv) > 1e-12).tolist())
                            for g_v, v_v, _ in h2.ov_units:
                                non_qk_slots.update(np.flatnonzero(np.abs(g_v) > 1e-12).tolist())
                                non_qk_slots.update(np.flatnonzero(np.abs(v_v) > 1e-12).tolist())
                        for g_v, u_v, _ in lb2.mlps:
                            non_qk_slots.update(np.flatnonzero(np.abs(g_v) > 1e-12).tolist())
                            non_qk_slots.update(np.flatnonzero(np.abs(u_v) > 1e-12).tolist())
                    kept: list[_HeadSpec] = []
                    for hd in lb.heads:
                        if hd is not tgt and hd.z_shift_meta is not None:
                            k_sh, alpha_old = hd.z_shift_meta
                            wr_slots: set[int] = set()
                            for _, _, w_v in hd.ov_units:
                                wr_slots.update(np.flatnonzero(np.abs(w_v) > 1e-12).tolist())
                            if k_sh + 1 < self.conv_size and wr_slots and not (wr_slots & non_qk_slots):
                                c_z = np.zeros(self.conv_size, dtype=np.float64)
                                c_z[self.conv_size - 1 - k_sh] = 1.0
                                c_z[self.conv_size - 1 - (k_sh + 1)] = -r_d
                                v_scale = alpha_z / max(alpha_old, 1e-9)
                                w_scale = 2.0 / max(0.5 * beta_d * alpha_z, 1e-12)
                                for (g_v, v_v, w_v), rp in zip(hd.ov_units, hd.ov_rho_pow):
                                    tgt.ov_units.append((g_v.copy(), v_v * v_scale, w_v * w_scale))
                                    tgt.ov_rho_pow.append(rp)
                                    tgt.v_convs.append(c_z.copy())
                                continue
                        kept.append(hd)
                    lb.heads = kept

    def _fuse_head_qk(self) -> None:
        for lb in self.layers:
            is_bgdn = lb.mixer == "bgdn"
            for hd in lb.heads:
                if not hd.q_reads and not hd.k_reads:
                    continue
                new_k: list[np.ndarray] = []
                new_kc: list[np.ndarray] = []
                new_k_refs: set[int] = set()
                new_k_amps: list[float] = []
                k_buckets: dict[Any, list[int]] = {}
                k_map: dict[int, int] = {}
                for ki, kr in enumerate(hd.k_reads):
                    kr_p = _pad_vec(kr, self.d)
                    kc = hd.k_convs[ki] if is_bgdn else None
                    bk = (np.round(kr_p, 4).tobytes(), np.round(kc, 4).tobytes() if (is_bgdn and kc is not None) else None)
                    found = -1
                    for nk_i in k_buckets.get(bk, ()):
                        if np.allclose(kr_p, new_k[nk_i], atol=1e-6) and ((not is_bgdn) or np.allclose(kc, new_kc[nk_i], atol=1e-6)):
                            found = nk_i
                            break
                    if found >= 0:
                        k_map[ki] = found
                        if ki in hd.k_ref_channels:
                            new_k_refs.add(found)
                    else:
                        nk_idx = len(new_k)
                        k_map[ki] = nk_idx
                        new_k.append(kr_p)
                        if ki in hd.k_ref_channels:
                            new_k_refs.add(nk_idx)
                        if ki < len(hd.k_amps):
                            new_k_amps.append(hd.k_amps[ki])
                        elif new_k_amps:
                            new_k_amps.append(0.0)
                        if is_bgdn and kc is not None:
                            new_kc.append(kc)
                        k_buckets.setdefault(bk, []).append(nk_idx)

                new_q: list[np.ndarray] = []
                new_qc: list[np.ndarray] = []
                new_gm: list[float] = []
                new_gflag: list[bool] = []
                new_q_refs: set[int] = set()
                new_q_amps: list[float] = []
                q_buckets: dict[Any, list[int]] = {}
                q_map: dict[int, tuple[int, float]] = {}
                for qi, qr in enumerate(hd.q_reads):
                    qr_p = _pad_vec(qr, self.d)
                    qc = hd.q_convs[qi] if is_bgdn else None
                    gm = hd.gammas[qi] if (not is_bgdn and qi < len(hd.gammas)) else 1.0
                    gf = hd.gamma_inv_sqrt_D[qi] if (not is_bgdn and qi < len(hd.gamma_inv_sqrt_D)) else False
                    bq = (np.round(qr_p, 4).tobytes(), np.round(qc, 4).tobytes() if (is_bgdn and qc is not None) else None, gf)
                    found = -1
                    q_sc = 1.0
                    for nq_i in q_buckets.get(bq, ()):
                        if np.allclose(qr_p, new_q[nq_i], atol=1e-6):
                            if is_bgdn:
                                if np.allclose(qc, new_qc[nq_i], atol=1e-6):
                                    found = nq_i
                                    break
                            else:
                                ngm = new_gm[nq_i]
                                if abs(ngm) > 1e-8:
                                    found = nq_i
                                    q_sc = gm / ngm
                                    break
                                if abs(gm) <= 1e-8:
                                    found = nq_i
                                    break
                    if found >= 0:
                        q_map[qi] = (found, q_sc)
                        if qi in hd.q_ref_channels:
                            new_q_refs.add(found)
                    else:
                        nq_idx = len(new_q)
                        q_map[qi] = (nq_idx, 1.0)
                        new_q.append(qr_p)
                        if qi in hd.q_ref_channels:
                            new_q_refs.add(nq_idx)
                        if qi < len(hd.q_amps):
                            new_q_amps.append(hd.q_amps[qi])
                        elif new_q_amps:
                            new_q_amps.append(0.0)
                        if is_bgdn and qc is not None:
                            new_qc.append(qc)
                        elif not is_bgdn:
                            new_gm.append(gm)
                            new_gflag.append(gf)
                        q_buckets.setdefault(bq, []).append(nq_idx)

                b_acc: dict[tuple[int, int], float] = {}
                for qi, ki, bv in hd.B_entries:
                    if qi not in q_map or ki not in k_map:
                        continue
                    nqi, qsc = q_map[qi]
                    nki = k_map[ki]
                    b_acc[(nqi, nki)] = b_acc.get((nqi, nki), 0.0) + bv * qsc
                hd.k_reads = new_k
                hd.q_reads = new_q
                hd.k_ref_channels = new_k_refs
                hd.q_ref_channels = new_q_refs
                if hd.k_amps:
                    hd.k_amps = new_k_amps
                if hd.q_amps:
                    hd.q_amps = new_q_amps
                if is_bgdn:
                    hd.k_convs = new_kc
                    hd.q_convs = new_qc
                else:
                    hd.gammas = new_gm
                    hd.gamma_inv_sqrt_D = new_gflag
                hd.B_entries = [(qi, ki, bv) for (qi, ki), bv in b_acc.items() if abs(bv) > 1e-12]

    def _prune_dead_units(self) -> None:
        """Principled dead-unit pruning: strip zero-write OVs/MLPs (preserving bGDN output_norm
        reference channels) and non-reference Q/K channels whose `B_h` row/col is identically zero."""
        for l_idx, lb in enumerate(self.layers):
            is_bgdn = lb.mixer == "bgdn"
            # 1. Strip dead MLPs (`||down|| == 0`), updating `_rho_scale_mlps` indices
            if lb.mlps:
                new_mlps: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                new_rp: list[int] = []
                m_remap: dict[int, int] = {}
                for mi, (u_tup, rp) in enumerate(zip(lb.mlps, lb.mlp_rho_pow)):
                    if float(np.abs(u_tup[2]).max()) <= 1e-12:
                        continue
                    m_remap[mi] = len(new_mlps)
                    new_mlps.append(u_tup)
                    new_rp.append(rp)
                lb.mlps = new_mlps
                lb.mlp_rho_pow = new_rp
                self._rho_scale_mlps = [
                    (li, m_remap[mi], fac)
                    for (li, mi, fac) in self._rho_scale_mlps
                    if li != l_idx or mi in m_remap
                ]

            # 2. Strip dead OVs, dead heads, and zero-row/col non-reference Q/K channels
            live_heads: list[_HeadSpec] = []
            for hd in lb.heads:
                has_any_live_ov = any(float(np.abs(w_v).max()) > 1e-12 for _, _, w_v in hd.ov_units)
                if not has_any_live_ov:
                    continue
                new_ov: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                new_orp: list[int] = []
                new_vc: list[np.ndarray] = []
                for ci, (ov_t, rp) in enumerate(zip(hd.ov_units, hd.ov_rho_pow)):
                    is_ref_ov = is_bgdn and rp == 100
                    if float(np.abs(ov_t[2]).max()) <= 1e-12 and not is_ref_ov:
                        continue
                    new_ov.append(ov_t)
                    new_orp.append(rp)
                    if is_bgdn and ci < len(hd.v_convs):
                        new_vc.append(hd.v_convs[ci])
                hd.ov_units = new_ov
                hd.ov_rho_pow = new_orp
                if is_bgdn:
                    hd.v_convs = new_vc

                # Prune Q/K channels with zero B_h row/col (except explicit norm-reference channels)
                if hd.q_reads or hd.k_reads:
                    live_b = [(qi, ki, bv) for (qi, ki, bv) in hd.B_entries if abs(bv) > 1e-12]
                    if not live_b and not is_bgdn:
                        hd.q_reads = []
                        hd.k_reads = []
                        hd.gammas = []
                        hd.gamma_inv_sqrt_D = []
                        hd.B_entries = []
                        hd.q_ref_channels.clear()
                        hd.k_ref_channels.clear()
                        hd.q_amps = []
                        hd.k_amps = []
                    else:
                        used_q = {qi for qi, _, _ in live_b} | (hd.q_ref_channels if live_b else set())
                        used_k = {ki for _, ki, _ in live_b} | (hd.k_ref_channels if live_b else set())
                        keep_q = [qi for qi in range(len(hd.q_reads)) if qi in used_q and float(np.abs(hd.q_reads[qi]).max()) > 1e-12]
                        keep_k = [ki for ki in range(len(hd.k_reads)) if ki in used_k and float(np.abs(hd.k_reads[ki]).max()) > 1e-12]
                        q_re = {old: new for new, old in enumerate(keep_q)}
                        k_re = {old: new for new, old in enumerate(keep_k)}
                        hd.q_reads = [hd.q_reads[i] for i in keep_q]
                        hd.k_reads = [hd.k_reads[i] for i in keep_k]
                        hd.q_ref_channels = {q_re[i] for i in hd.q_ref_channels if i in q_re}
                        hd.k_ref_channels = {k_re[i] for i in hd.k_ref_channels if i in k_re}
                        if hd.q_amps:
                            hd.q_amps = [hd.q_amps[i] for i in keep_q if i < len(hd.q_amps)]
                        if hd.k_amps:
                            hd.k_amps = [hd.k_amps[i] for i in keep_k if i < len(hd.k_amps)]
                        if is_bgdn:
                            hd.q_convs = [hd.q_convs[i] for i in keep_q if i < len(hd.q_convs)]
                            hd.k_convs = [hd.k_convs[i] for i in keep_k if i < len(hd.k_convs)]
                        else:
                            hd.gammas = [hd.gammas[i] for i in keep_q if i < len(hd.gammas)]
                            hd.gamma_inv_sqrt_D = [hd.gamma_inv_sqrt_D[i] for i in keep_q if i < len(hd.gamma_inv_sqrt_D)]
                        hd.B_entries = [
                            (q_re[qi], k_re[ki], bv)
                            for (qi, ki, bv) in live_b
                            if qi in q_re and ki in k_re
                        ]
                live_heads.append(hd)
            lb.heads = live_heads

    def _pack_residual_slots(self, reads: np.ndarray, routing_block_size: int = 0) -> tuple[np.ndarray, int]:
        """Exact post-lowering liveness analysis, dead-slot elimination, and Block-AttnRes-aware slot reuse."""
        if self._skip_pack_for_custom_router:
            return _pad_vec(reads, self.d).copy(), self.d

        d_v = self.d
        L = len(self.layers)
        t_ro = 2 * L + 1
        reads_v = _pad_vec(reads, d_v).copy()

        def_t: list[int | None] = [0 if s < self._n_embed_slots else None for s in range(d_v)]
        use_sites: list[set[int]] = [set() for _ in range(d_v)]

        def _mark_read(vec: np.ndarray | None, ts: int) -> None:
            if vec is None:
                return
            for s in np.flatnonzero(np.abs(vec) > 1e-12).tolist():
                use_sites[s].add(ts)

        def _mark_write(vec: np.ndarray | None, ts: int) -> None:
            if vec is None:
                return
            for s in np.flatnonzero(np.abs(vec) > 1e-12).tolist():
                if def_t[s] is None or ts < def_t[s]:
                    def_t[s] = ts

        for l, lb in enumerate(self.layers):
            ta, tm = 2 * l + 1, 2 * l + 2
            for hd in lb.heads:
                for qr in hd.q_reads:
                    _mark_read(qr, ta)
                for kr in hd.k_reads:
                    _mark_read(kr, ta)
                _mark_read(hd.a_read, ta)
                _mark_read(hd.b_read, ta)
                for g_v, v_v, w_v in hd.ov_units:
                    _mark_read(g_v, ta)
                    _mark_read(v_v, ta)
                    _mark_write(w_v, ta)
            for g_v, u_v, d_v_w in lb.mlps:
                _mark_read(g_v, tm)
                _mark_read(u_v, tm)
                _mark_write(d_v_w, tm)
        if reads_v.shape[0] > 0:
            for s in np.flatnonzero(np.abs(reads_v).max(axis=0) > 1e-12).tolist():
                use_sites[s].add(t_ro)

        live: list[bool] = [True] * d_v
        for s in range(self._n_embed_slots, d_v):
            if not use_sites[s] and s not in self._null_temp_slots:
                live[s] = False

        phys_of: dict[int, int] = {}
        w_scale_of: dict[int, float] = {}
        phys_last_use: list[int] = []
        phys_bg_amp: list[float] = []
        phys_locked: list[bool] = []
        phys_bank: list[int] = []

        # Drop dead `slot 0` anchor when unused and non-anchor embeddings have positive constant norm!
        drop_anchor = False
        if (
            not use_sites[0]
            and self.eff_vocab is not None
            and self.embed_vecs is not None
            and not self.val_bias_slots
            and self._n_embed_slots >= 2
        ):
            e_sq = (self.embed_vecs[:, 1 : self._n_embed_slots] ** 2).sum(axis=1)
            if self.pos_vecs is not None:
                p_sq = (self.pos_vecs[:, 1 : self._n_embed_slots] ** 2).sum(axis=1)
                tot_sq = e_sq[:, None] + p_sq[None, :]
            else:
                tot_sq = e_sq
            min_sq = float(tot_sq.min())
            max_sq = float(tot_sq.max())
            if min_sq > 1e-3 and (max_sq / min_sq) < 1.05:
                drop_anchor = True
                self._r_sq_embed = max(1e-4, self._r_sq_embed - (self._bias_amp ** 2))

        for s in range(self._n_embed_slots):
            if s == 0 and drop_anchor:
                continue
            p = len(phys_last_use)
            phys_of[s] = p
            w_scale_of[s] = 1.0
            phys_last_use.append(max(use_sites[s]) if use_sites[s] else 0)
            bg_s = 0.0
            if self.embed_vecs is not None and s < self.embed_vecs.shape[1]:
                bg_s += float(np.abs(self.embed_vecs[:, s]).max())
            if self.pos_vecs is not None and s < self.pos_vecs.shape[1]:
                bg_s += float(np.abs(self.pos_vecs[:, s]).max())
            if s in self.val_embed_slots:
                bg_s += 3.0 * abs(self.val_embed_slots[s])
            phys_bg_amp.append(max(bg_s, 0.05))
            phys_locked.append((s == 0) or (s in self._null_temp_slots))
            phys_bank.append(0)
        n_live_embed = len(phys_last_use)

        is_cls_readout = (
            (not self._scalar_readout)
            and (not getattr(self, "_exact_logits_readout", False))
            and (not getattr(self, "_has_small_tiebreak_readout", False))
            and (self.out_dim >= 2)
        )
        ro_coalesced: list[tuple[int, float, float]] = []

        def _ro_worst_pert_le(cand_list: list[tuple[int, float, float]], limit: float) -> bool:
            if not cand_list:
                return True
            cols = [b for b, _, _ in cand_list]
            eps_v = np.array([bg / wb for _, bg, wb in cand_list], dtype=np.float64)
            R_sub = reads_v[:, cols]
            if float(np.dot(R_sub.max(axis=0) - R_sub.min(axis=0), eps_v)) <= limit:
                return True
            U = np.unique(R_sub, axis=0)
            if U.shape[0] <= 1:
                return True
            for i in range(U.shape[0] - 1):
                if float((np.abs(U[i + 1 :] - U[i]) @ eps_v).max()) > limit:
                    return False
            return True

        in_grp: set[int] = set()
        groups: list[list[int]] = []
        for g in self._slot_groups:
            gl = [s for s in g if s >= self._n_embed_slots and live[s]]
            if gl:
                groups.append(gl)
                in_grp.update(gl)
        for s in range(self._n_embed_slots, d_v):
            if live[s] and s not in in_grp:
                groups.append([s])
        groups.sort(key=lambda gl: (min(def_t[s] if def_t[s] is not None else 0 for s in gl), gl[0]))

        # With static overwrite readout router (`_overwrite_readout_bank_only`), final-layer readout slots
        # live in their own clean bank (`bank_B`) and can reuse ANY `bank_0` slots (even slot 0!) with ZERO interference!
        ro_overwrite_next_p = 0

        for gl in groups:
            if any(s in self._null_temp_slots for s in gl):
                for s in gl:
                    p = len(phys_last_use)
                    phys_of[s] = p
                    w_scale_of[s] = 1.0 if s in self._null_temp_slots else WRITE_SCALE
                    phys_last_use.append(max(use_sites[s]) if use_sites[s] else t_ro)
                    phys_bg_amp.append(w_scale_of[s])
                    phys_locked.append(s in self._null_temp_slots)
                    phys_bank.append(-1)
                continue

            dt_g = min(def_t[s] if def_t[s] is not None else 1 for s in gl)
            is_ro_grp = (
                is_cls_readout
                and all(use_sites[s] == {t_ro} for s in gl)
                and not any(s in self._soft_margin_slots for s in gl)
            )
            is_final_sublayer = dt_g >= max(1, 2 * L - 1) or (
                self._overwrite_readout_bank_only and is_ro_grp and all(not (use_sites[s] - {t_ro}) for s in gl)
            )

            placed_grp = False
            if self._overwrite_readout_bank_only and is_ro_grp and is_final_sublayer:
                # Only overwrite `bank_0` slots that are dead by `dt_g` (never clobber slots read at `dt_g`!)
                free_b0_all = [p for p in range(ro_overwrite_next_p, n_live_embed) if phys_last_use[p] <= dt_g]
                if len(free_b0_all) >= len(gl):
                    # Exact 0-interference full-width overwrite into `bank_B`!
                    for s, p in zip(gl, free_b0_all[: len(gl)]):
                        phys_of[s] = p
                        w_scale_of[s] = 1.0
                        ro_overwrite_next_p = max(ro_overwrite_next_p, p + 1)
                    placed_grp = True
                else:
                    # Spill remaining slots into dead small-write slots of the final block (e.g. `argmax`!)
                    free_b0 = free_b0_all
                    dead_mid = [
                        p for p in range(n_live_embed, len(phys_last_use))
                        if (not phys_locked[p]) and phys_last_use[p] <= dt_g and phys_bg_amp[p] <= 0.02
                    ]
                    dead_mid.sort(key=lambda p: (phys_bg_amp[p], p))
                    if len(free_b0) + len(dead_mid) >= len(gl):
                        chosen_p = (free_b0 + dead_mid)[: len(gl)]
                        w_g = 2.0
                        for s, p in zip(gl, chosen_p):
                            phys_of[s] = p
                            w_scale_of[s] = w_g
                            if p < n_live_embed:
                                ro_overwrite_next_p = max(ro_overwrite_next_p, p + 1)
                            else:
                                phys_last_use[p] = t_ro
                                phys_locked[p] = True
                        placed_grp = True
            elif is_ro_grp and is_final_sublayer and not self._overwrite_readout_bank_only:
                cands_p = [
                    p for p in range(0 if drop_anchor else 1, len(phys_last_use))
                    if (not phys_locked[p]) and phys_last_use[p] <= dt_g
                ]
                cands_p.sort(key=lambda p: (phys_bg_amp[p], p))
                k_fit = min(len(gl), len(cands_p))
                if k_fit > 0:
                    gl_sorted = sorted(gl, key=lambda s: float(reads_v[:, s].max() - reads_v[:, s].min()))
                    gl_fit = gl_sorted[:k_fit]
                    gl_rest = gl_sorted[k_fit:]
                    chosen_p = cands_p[:k_fit]
                    max_bg = max(phys_bg_amp[p] for p in chosen_p)
                    is_int_grp = any(s in self._int_margin_slots for s in gl_fit)
                    max_sens = max(float(reads_v[:, s].max() - reads_v[:, s].min()) for s in gl_fit)
                    # For 1-slot integer-margin quadratic readouts (`hist`, `count_prev`), adjacent classes
                    # differ by `step = max_c |R[c+1] - R[c]|` against margin `6.0`, so `step * bg / w_g <= 1.8`
                    # guarantees count error <= 0.15 << 0.5!
                    quad_ok = False
                    if is_int_grp and len(gl_fit) == 1 and reads_v.shape[0] >= 3:
                        col_s = reads_v[:, gl_fit[0]]
                        diffs_c = np.diff(col_s)
                        if np.allclose(diffs_c, diffs_c[0], atol=1e-4) and abs(float(diffs_c[0])) > 1e-6:
                            step_adj = abs(float(diffs_c[0]))
                            w_g = min(20.0, max(1.5, step_adj * max_bg / 1.5))
                            quad_ok = (step_adj * max_bg / w_g) <= 2.0
                    if quad_ok:
                        for s, p in zip(gl_fit, chosen_p):
                            phys_of[s] = p
                            w_scale_of[s] = w_g
                            phys_last_use[p] = t_ro
                            phys_bg_amp[p] += w_g
                            phys_locked[p] = True
                        ro_coalesced.append((gl_fit[0], max_bg, w_g))
                        placed_grp = True
                    else:
                        w_cap = 20.0 if is_int_grp else 15.0
                        w_g = min(w_cap, max(1.5, max_bg * max_sens / 0.25))
                        trial = [(s, phys_bg_amp[p], w_g) for s, p in zip(gl_fit, chosen_p)]
                        if (max_bg * max_sens / w_g) <= 1.6 and _ro_worst_pert_le(ro_coalesced + trial, 2.4):
                            for s, p in zip(gl_fit, chosen_p):
                                phys_of[s] = p
                                w_scale_of[s] = w_g
                                phys_last_use[p] = t_ro
                                phys_bg_amp[p] += w_g
                                phys_locked[p] = True
                            ro_coalesced.extend(trial)
                            if gl_rest:
                                w_layer_r = (dt_g - 1) // 2
                                K_br_r = routing_block_size if routing_block_size > 0 else L
                                w_bank_r = 1 + (w_layer_r // K_br_r) if K_br_r > 0 else 1
                                for s in gl_rest:
                                    p_new = len(phys_last_use)
                                    phys_of[s] = p_new
                                    ws_r = 0.008 if s in self._small_write_slots else WRITE_SCALE
                                    w_scale_of[s] = ws_r
                                    phys_last_use.append(t_ro)
                                    phys_bg_amp.append(ws_r)
                                    phys_locked.append(False)
                                    phys_bank.append(w_bank_r)
                            placed_grp = True

            # Multi-block dead-slot reuse (supports `K = 1` per-layer blocks AND multi-block models with MLPs!):
            # 1. Partial-bank dropping: reuse physical slots from any earlier bank `1 <= b_old < w_bank` whose
            #    slots are ALL dead at or before `dt_g`, dropping `b_old` via `-15.0` router bias on `w_layer` MLP,
            #    all future layers, and `readout_router` (keeps `bank_0` live -> `rank: d = 9`!).
            # 2. High-gain dead `bank_0` reuse: under overwrite readout routers, intermediate discrete/hypercube
            #    outputs reuse dead `bank_0` slots at `w = 15.0`, then subsequent hops drop intermediate banks
            #    `1..li-1` via `attn_router` (`hop4`/`hop8`/`hopK` stay at constant `d = 6`!).
            K_br_eff = routing_block_size if routing_block_size > 0 else L
            n_blks_eff = L // K_br_eff if K_br_eff > 0 else 1
            if (not placed_grp) and n_blks_eff >= 2 and (not is_ro_grp):
                w_layer = (dt_g - 1) // 2
                w_blk = w_layer // K_br_eff
                w_bank = 1 + w_blk
                # Find banks `1 <= b_old < w_bank` whose slots are ALL dead by `dt_g`
                dead_banks: set[int] = set()
                for b_cand in range(1, w_bank):
                    b_slots = [p for p in range(0, len(phys_last_use)) if phys_bank[p] == b_cand]
                    if b_slots and all((not phys_locked[p]) and phys_last_use[p] <= dt_g for p in b_slots):
                        dead_banks.add(b_cand)
                dead_p = [
                    p for p in range(0, len(phys_last_use))
                    if phys_bank[p] in dead_banks and (not phys_locked[p]) and phys_last_use[p] <= dt_g
                ]
                if len(dead_p) >= len(gl):
                    chosen_p = dead_p[: len(gl)]
                    dropped_banks = {phys_bank[p] for p in chosen_p}
                    lu_g = max((max(use_sites[s]) for s in gl if use_sites[s]), default=t_ro)
                    reuses_b0 = any(p < n_live_embed for p in chosen_p)
                    ws_g = 15.0 if reuses_b0 else (0.01 if any(s in self._small_write_slots for s in gl) else WRITE_SCALE)
                    for s, p in zip(gl, chosen_p):
                        phys_of[s] = p
                        w_scale_of[s] = ws_g
                        phys_last_use[p] = lu_g
                        phys_bg_amp[p] = ws_g
                        phys_bank[p] = w_bank
                        if ws_g > 1.0:
                            self._high_gain_write_slots.add(p)
                    # If written by `w_layer` attn (`dt_g == 2*w_layer + 1`), drop `dropped_banks` at `w_layer` MLP too!
                    if dt_g == 2 * w_layer + 1:
                        n_b_w = 1 + (w_layer // K_br_eff)
                        if self.layers[w_layer].mlp_router_bias is None:
                            self.layers[w_layer].mlp_router_bias = [0.0] * (n_b_w + 1)
                        for b_old in dropped_banks:
                            if b_old < len(self.layers[w_layer].mlp_router_bias):
                                self.layers[w_layer].mlp_router_bias[b_old] = -15.0
                    first_future_l = w_layer + 1
                    for li_future in range(first_future_l, L):
                        n_b_f = 1 + (li_future // K_br_eff)
                        n_src_a_f = n_b_f if (li_future % K_br_eff == 0) else (n_b_f + 1)
                        if self.layers[li_future].attn_router_bias is None:
                            self.layers[li_future].attn_router_bias = [0.0] * n_src_a_f
                        for b_old in dropped_banks:
                            if b_old < len(self.layers[li_future].attn_router_bias):
                                self.layers[li_future].attn_router_bias[b_old] = -15.0
                        if self.layers[li_future].mlp_router_bias is None:
                            self.layers[li_future].mlp_router_bias = [0.0] * (n_b_f + 1)
                        for b_old in dropped_banks:
                            if b_old < len(self.layers[li_future].mlp_router_bias):
                                self.layers[li_future].mlp_router_bias[b_old] = -15.0
                    self._dropped_ro_banks.update(dropped_banks)
                    placed_grp = True
                elif (
                    self._overwrite_readout_bank_only
                    and K_br_eff == 1
                    and w_layer == 0
                    and not any(
                        s in self._small_write_slots or s in self._soft_margin_slots or s in self._int_margin_slots
                        for s in gl
                    )
                ):
                    dead_b0 = [
                        p for p in range(0 if drop_anchor else 1, n_live_embed)
                        if (not phys_locked[p]) and phys_last_use[p] <= dt_g and phys_bank[p] == 0
                    ]
                    if len(dead_b0) >= len(gl):
                        chosen_p = dead_b0[: len(gl)]
                        lu_g = max((max(use_sites[s]) for s in gl if use_sites[s]), default=t_ro)
                        ws_g = 15.0
                        for s, p in zip(gl, chosen_p):
                            phys_of[s] = p
                            w_scale_of[s] = ws_g
                            phys_last_use[p] = lu_g
                            phys_bg_amp[p] = ws_g
                            phys_bank[p] = w_bank
                            self._high_gain_write_slots.add(p)
                        placed_grp = True

            if not placed_grp:
                w_layer_n = (dt_g - 1) // 2
                w_bank_n = 1 + (w_layer_n // K_br_eff) if K_br_eff > 0 else 1
                for s in gl:
                    lu_s = max(use_sites[s]) if use_sites[s] else t_ro
                    p = len(phys_last_use)
                    phys_of[s] = p
                    if s in self._small_write_slots:
                        ws = 0.01
                    elif self._scalar_readout and use_sites[s] == {t_ro}:
                        ws = 0.03
                    else:
                        ws = WRITE_SCALE
                    w_scale_of[s] = ws
                    phys_last_use.append(lu_s)
                    phys_bg_amp.append(ws)
                    phys_locked.append(False)
                    phys_bank.append(w_bank_n)

        d_new = len(phys_last_use)

        def _remap_read(vec: np.ndarray | None) -> np.ndarray | None:
            if vec is None:
                return None
            out = np.zeros(d_new, dtype=np.float64)
            vp = _pad_vec(vec, d_v)
            for s in np.flatnonzero(np.abs(vp) > 1e-12).tolist():
                if s in phys_of:
                    out[phys_of[s]] += vp[s] / w_scale_of[s]
            return out

        def _remap_write(vec: np.ndarray | None) -> np.ndarray | None:
            if vec is None:
                return None
            out = np.zeros(d_new, dtype=np.float64)
            vp = _pad_vec(vec, d_v)
            for s in np.flatnonzero(np.abs(vp) > 1e-12).tolist():
                if s in phys_of:
                    out[phys_of[s]] += vp[s] * w_scale_of[s]
            return out

        if self.embed_vecs is not None:
            e_new = np.zeros((self.embed_vecs.shape[0], d_new), dtype=np.float64)
            for s in range(min(self.embed_vecs.shape[1], self._n_embed_slots)):
                if s in phys_of:
                    e_new[:, phys_of[s]] = self.embed_vecs[:, s]
            self.embed_vecs = e_new
        if self.pos_vecs is not None:
            p_new = np.zeros((self.pos_vecs.shape[0], d_new), dtype=np.float64)
            for s in range(min(self.pos_vecs.shape[1], self._n_embed_slots)):
                if s in phys_of:
                    p_new[:, phys_of[s]] = self.pos_vecs[:, s]
            self.pos_vecs = p_new
        self.val_embed_slots = {phys_of[s]: v for s, v in self.val_embed_slots.items() if s in phys_of}
        self.val_bias_slots = {phys_of[s]: v for s, v in self.val_bias_slots.items() if s in phys_of}
        self._null_temp_slots = {phys_of[s] for s in self._null_temp_slots if s in phys_of}

        for lb in self.layers:
            for hd in lb.heads:
                hd.q_reads = [_remap_read(qr) for qr in hd.q_reads]
                hd.k_reads = [_remap_read(kr) for kr in hd.k_reads]
                hd.a_read = _remap_read(hd.a_read)
                hd.b_read = _remap_read(hd.b_read)
                hd.ov_units = [(_remap_read(g_v), _remap_read(v_v), _remap_write(w_v)) for g_v, v_v, w_v in hd.ov_units]
            lb.mlps = [(_remap_read(g_v), _remap_read(u_v), _remap_write(d_v_w)) for g_v, u_v, d_v_w in lb.mlps]

        reads_new = np.zeros((reads_v.shape[0], d_new), dtype=np.float64)
        if reads_v.shape[0] > 0:
            for s, p in phys_of.items():
                if s < reads_v.shape[1]:
                    col = reads_v[:, s]
                    nz_m = np.abs(col) > 1e-12
                    if nz_m.any():
                        reads_new[nz_m, p] += col[nz_m] / w_scale_of[s]

        self.d = d_new
        return reads_new, d_new

    # --- Finalization into multi-block `asm.Listing` ---
    def _finalize(self, reads: np.ndarray) -> asm.Listing:
        # 1. Pad layers to a valid `(B, K)` periodic schedule for `hybrid` / `btga` / `bgdn`!
        if not self.layers:
            mx = "btga" if self.prog.arch == "btga" else "bgdn"
            self.layers.append(_LayerBuilder(mixer=mx))

        if self.prog.arch == "hybrid":
            if self._hybrid_period is None:
                # Only `bgdn` layers emitted so far -> append 1 `btga` to close a single block of period `K = len + 1`!
                self.layers.append(_LayerBuilder(mixer="btga"))
                routing_block_size = len(self.layers)
            else:
                K_hyb = self._hybrid_period
                # Pad to complete the last block of length `K_hyb`
                rem = len(self.layers) % K_hyb
                if rem != 0:
                    for _ in range(K_hyb - rem):
                        idx = len(self.layers)
                        mx = "btga" if (idx + 1) % K_hyb == 0 else "bgdn"
                        self.layers.append(_LayerBuilder(mixer=mx))
                routing_block_size = K_hyb
        elif self.prog.blocks is not None:
            B_req, K_req = self.prog.blocks
            while len(self.layers) < B_req * K_req:
                self.layers.append(_LayerBuilder(mixer=self.prog.arch))
            routing_block_size = K_req
        elif self._use_per_layer_blocks or (self.prog.arch == "btga" and len(self.layers) >= 2):
            routing_block_size = 1
        else:
            routing_block_size = len(self.layers)

        # 2. Head packing + Q/K fusion + dead-unit pruning + liveness-based slot packing + post-pack pruning
        self._merge_compatible_heads()
        self._fuse_head_qk()
        self._prune_dead_units()
        reads, packed_d = self._pack_residual_slots(reads, routing_block_size=routing_block_size)
        self._prune_dead_units()

        # 3. Independent minimal `(H, D)` per mixer kind (`bgdn` vs `btga`) and minimal `d = packed_d`!
        d = max(1, packed_d)
        M = max((len(lb.mlps) for lb in self.layers), default=0)

        def _mixer_geom(mx: str) -> tuple[int, int]:
            m_layers = [lb for lb in self.layers if lb.mixer == mx]
            if not m_layers:
                return 1, 1
            H_m = max(1, max((len(lb.heads) for lb in m_layers), default=1))
            D_m = 1
            for lb in m_layers:
                for hd in lb.heads:
                    D_m = max(D_m, len(hd.q_reads), len(hd.k_reads), len(hd.ov_units))
            return H_m, D_m

        H_btga, D_btga = _mixer_geom("btga")
        H_bgdn, D_bgdn = _mixer_geom("bgdn")
        H_hdr, D_hdr = (H_btga, D_btga) if any(lb.mixer == "btga" for lb in self.layers) else (H_bgdn, D_bgdn)

        # 4. Build embeddings & pos padded to `d`
        if self.eff_vocab is not None:
            embed = _pad_vec(self.embed_vecs, d).astype(np.float32)
            val_bias = None
        else:
            embed = np.zeros((1, d), dtype=np.float32)
            for s, v in self.val_embed_slots.items():
                embed[0, s] = np.float32(v)
            val_bias = None
            if not self.prog.ape:
                val_bias = np.zeros(d, dtype=np.float32)
                for s, v in self.val_bias_slots.items():
                    val_bias[s] = np.float32(v)

        pos = np.zeros((self.prog.n, d), dtype=np.float32)
        if self.pos_vecs is not None:
            pos[:, : self.pos_vecs.shape[1]] = self.pos_vecs.astype(np.float32)

        # 5. Calibrate each layer's reads/writes for exact `RMSNorm` `rho` and `bGDN` `sqrt(D_bgdn)`
        r_sq = float(self._r_sq_embed)
        bank_sq: list[float] = [float(self._r_sq_embed)]
        use_bank_sq = bool(self._high_gain_write_slots) and routing_block_size == 1
        sqrt_D_bgdn = math.sqrt(D_bgdn)
        sqrt_D_btga = math.sqrt(D_btga)

        out_layers: list[asm.Layer] = []
        rho_scale_map = {(li, mi): fac for li, mi, fac in self._rho_scale_mlps}
        rho_scale_deferred: list[tuple[int, int, float, float]] = []  # (l, mi, factor, rho_mlp)

        for l_idx, lb in enumerate(self.layers):
            lH, lD = (H_btga, D_btga) if lb.mixer == "btga" else (H_bgdn, D_bgdn)
            if use_bank_sq:
                arb = lb.attn_router_bias
                r_sq_eff = sum(
                    bank_sq[bi] for bi in range(len(bank_sq))
                    if arb is None or bi >= len(arb) or arb[bi] > -5.0
                )
            else:
                r_sq_eff = r_sq
            rho_attn = math.sqrt(max(1e-6, r_sq_eff) / d)
            q = np.zeros((lH, lD, d), dtype=np.float32)
            k = np.zeros((lH, lD, d), dtype=np.float32)
            B_arr = np.broadcast_to(np.eye(lD, dtype=np.float32), (lH, lD, lD)).copy()
            ov = np.zeros((lH, lD, 3, d), dtype=np.float32)
            mlp = np.zeros((M, 3, d), dtype=np.float32)

            attn_write_sq = 0.0
            if lb.mixer == "btga":
                gamma = np.ones((lH, lD), dtype=np.float32)
                for h_i, hd in enumerate(lb.heads):
                    if hd.q_reads or hd.k_reads:
                        B_arr[h_i, : len(hd.q_reads)] = 0.0
                    # Equalize mixed small-α vs O(1) channel amplitudes inside non-soft bTGA heads!
                    is_soft_hd = any(hd.gamma_inv_sqrt_D)
                    q_amps = [hd.q_amps[i] if i < len(hd.q_amps) and hd.q_amps[i] > 0 else 4.0 for i in range(len(hd.q_reads))]
                    k_amps = [hd.k_amps[i] if i < len(hd.k_amps) and hd.k_amps[i] > 0 else 4.0 for i in range(len(hd.k_reads))]
                    max_qa = max(q_amps) if q_amps else 1.0
                    max_ka = max(k_amps) if k_amps else 1.0
                    for qi, qr in enumerate(hd.q_reads):
                        q[h_i, qi] = _pad_vec(qr, d) * rho_attn
                        gm = hd.gammas[qi] if qi < len(hd.gammas) else 1.0
                        if qi < len(hd.gamma_inv_sqrt_D) and hd.gamma_inv_sqrt_D[qi]:
                            gm = gm / sqrt_D_btga
                        gamma[h_i, qi] = gm
                    for ki, kr in enumerate(hd.k_reads):
                        k[h_i, ki] = _pad_vec(kr, d) * rho_attn
                    for qi, ki, bv in hd.B_entries:
                        eq_sc = 1.0
                        if not is_soft_hd and q_amps and k_amps:
                            qa = q_amps[qi]
                            ka = k_amps[ki]
                            if max_qa > 2.5 * qa or max_ka > 2.5 * ka:
                                eq_sc = (max_qa / qa) * (max_ka / ka)
                        B_arr[h_i, qi, ki] = bv * eq_sc
                    for ci, ((g_v, v_v, w_v), rp) in enumerate(zip(hd.ov_units, hd.ov_rho_pow)):
                        ov[h_i, ci, 0] = _pad_vec(g_v, d) * rho_attn
                        ov[h_i, ci, 1] = _pad_vec(v_v, d)
                        ov[h_i, ci, 2] = _pad_vec(w_v, d) * (rho_attn ** rp)
                    non_small_ovs = sum(1 for _, _, w_v in hd.ov_units if float(np.abs(w_v).max()) > 0.06)
                    if non_small_ovs:
                        attn_write_sq += (WRITE_SCALE ** 2) * max(1, non_small_ovs // 4)
                ly = asm.Layer(mixer="btga", q=q, k=k, B=B_arr, ov=ov, mlp=mlp, gamma=gamma)
            else:
                K_c = self.conv_size
                q_conv = np.zeros((lH, lD, K_c), dtype=np.float32)
                k_conv = np.zeros((lH, lD, K_c), dtype=np.float32)
                v_conv = np.zeros((lH, lD, K_c), dtype=np.float32)
                a_read = np.zeros((lH, d), dtype=np.float32)
                b_read = np.zeros((lH, d), dtype=np.float32)
                A_log = np.zeros(lH, dtype=np.float32)
                dt_bias = np.full(lH, -15.0, dtype=np.float32)
                for h_i, hd in enumerate(lb.heads):
                    if hd.q_reads or hd.k_reads:
                        B_arr[h_i, : len(hd.q_reads)] = 0.0
                    if hd.a_read is not None:
                        a_read[h_i] = _pad_vec(hd.a_read, d) * rho_attn
                    if hd.b_read is not None:
                        b_read[h_i] = _pad_vec(hd.b_read, d) * rho_attn
                    A_log[h_i] = hd.A_log
                    dt_bias[h_i] = hd.dt_bias
                    for qi, (qr, qc) in enumerate(zip(hd.q_reads, hd.q_convs)):
                        q[h_i, qi] = _pad_vec(qr, d) * rho_attn
                        q_conv[h_i, qi] = qc
                    for ki, (kr, kc) in enumerate(zip(hd.k_reads, hd.k_convs)):
                        k[h_i, ki] = _pad_vec(kr, d) * rho_attn
                        k_conv[h_i, ki] = kc
                    for qi, ki, bv in hd.B_entries:
                        B_arr[h_i, qi, ki] = bv
                    for ci, ((g_v, v_v, w_v), vc, rp) in enumerate(zip(hd.ov_units, hd.v_convs, hd.ov_rho_pow)):
                        ov[h_i, ci, 0] = _pad_vec(g_v, d) * rho_attn
                        ov[h_i, ci, 1] = _pad_vec(v_v, d) * rho_attn
                        if rp == 100:
                            ov[h_i, ci, 2] = _pad_vec(w_v, d) / sqrt_D_bgdn
                        else:
                            ov[h_i, ci, 2] = _pad_vec(w_v, d) * (rho_attn ** rp)
                        v_conv[h_i, ci] = vc
                    non_small_ovs = sum(1 for _, _, w_v in hd.ov_units if float(np.abs(w_v).max()) > 0.06)
                    if non_small_ovs:
                        attn_write_sq += (WRITE_SCALE ** 2) * max(1, non_small_ovs // 4)
                ly = asm.Layer(
                    mixer="bgdn", q=q, k=k, B=B_arr, ov=ov, mlp=mlp,
                    q_conv=q_conv, k_conv=k_conv, v_conv=v_conv,
                    a_read=a_read, b_read=b_read, A_log=A_log, dt_bias=dt_bias,
                )

            r_sq_mlp = r_sq_eff + attn_write_sq
            rho_mlp = math.sqrt(max(1e-6, r_sq_mlp) / d)
            for mi, ((g_v, u_v, d_v_w), rp) in enumerate(zip(lb.mlps, lb.mlp_rho_pow)):
                ly.mlp[mi, 0] = _pad_vec(g_v, d)
                ly.mlp[mi, 1] = _pad_vec(u_v, d)
                ly.mlp[mi, 2] = _pad_vec(d_v_w, d) * (rho_mlp ** rp)
                if (l_idx, mi) in rho_scale_map:
                    rho_scale_deferred.append((l_idx, mi, rho_scale_map[(l_idx, mi)], rho_mlp))
            # Exclude null-space `ρ`-modulation and small-write threshold bank units from `r_sq` baseline!
            non_null_mlps = sum(
                1 for mi in range(len(lb.mlps))
                if (l_idx, mi) not in rho_scale_map and float(np.abs(lb.mlps[mi][2]).max()) > 0.025
            )
            r_sq = r_sq_mlp + ((WRITE_SCALE ** 2) * max(1, non_null_mlps // 4) if non_null_mlps else 0.0)
            if use_bank_sq:
                cur_bsq = 0.0
                for hd in lb.heads:
                    for g_v, _, w_v in hd.ov_units:
                        eff_w = (0.5 if float(np.abs(g_v).max()) <= 1e-12 else 1.0) * float(np.linalg.norm(w_v))
                        cur_bsq += eff_w * eff_w
                bank_sq.append(cur_bsq)
            out_layers.append(ly)

        # Calibrate deferred `W_U`-null-space `ρ`-modulation MLPs using exact final `sqrt(r_sq)`!
        r_norm_out = math.sqrt(max(1e-6, r_sq))
        for l_idx, mi, factor, _ in rho_scale_deferred:
            out_layers[l_idx].mlp[mi, 2] *= np.float32(factor * r_norm_out)

        rho_out = math.sqrt(max(1e-6, r_sq) / d)
        reads_pad = _pad_vec(reads, d) * rho_out

        # 6. Build Block AttnRes routers (`attn_router`, `mlp_router`, `readout_router`)
        L_tot = len(out_layers)
        K_br = routing_block_size
        n_blocks = L_tot // K_br
        z_q = np.zeros(d, dtype=np.float32)

        for li, ly in enumerate(out_layers):
            n_banks = 1 + (li // K_br)
            n_src_a = n_banks if (li % K_br == 0) else (n_banks + 1)
            if n_src_a >= 2:
                b_a = np.zeros(n_src_a, dtype=np.float32)
                if self.layers[li].attn_router_bias is not None:
                    b_a = np.array(self.layers[li].attn_router_bias, dtype=np.float32)
                ly.attn_router = (z_q.copy(), b_a)
            if M > 0:
                n_src_m = n_banks + 1
                b_m = np.zeros(n_src_m, dtype=np.float32)
                if self.layers[li].mlp_router_bias is not None:
                    b_m = np.array(self.layers[li].mlp_router_bias, dtype=np.float32)
                ly.mlp_router = (z_q.copy(), b_m)

        n_ro_banks = 1 + n_blocks
        if self._custom_readout_router is not None:
            rq, rb = self._custom_readout_router
            if len(rb) == n_ro_banks:
                ro_router = (_pad_vec(rq, d).astype(np.float32), rb.astype(np.float32))
            else:
                rb_pad = np.full(n_ro_banks, -15.0, dtype=np.float32)
                rb_pad[: len(rb)] = rb
                ro_router = (_pad_vec(rq, d).astype(np.float32), rb_pad)
        elif self._overwrite_readout_bank_only:
            # Static overwrite router `(router 0 (bias -15 ... 15))`: selects ONLY the final block!
            rb_ow = np.full(n_ro_banks, -15.0, dtype=np.float32)
            rb_ow[-1] = 15.0
            ro_router = (z_q.copy(), rb_ow)
        elif self._dropped_ro_banks:
            rb_dr = np.zeros(n_ro_banks, dtype=np.float32)
            for b_old in self._dropped_ro_banks:
                if 0 <= b_old < n_ro_banks:
                    rb_dr[b_old] = -15.0
            ro_router = (z_q.copy(), rb_dr)
        else:
            ro_router = (z_q.copy(), np.zeros(n_ro_banks, dtype=np.float32))

        raw_lst = asm.Listing(
            arch=self.prog.arch,
            n=self.prog.n,
            readout=self.prog.readout,
            causal=self.prog.causal,
            pos_embed=self.prog.ape,
            heads=H_hdr,
            head_dim=D_hdr,
            mlp_dim=M,
            d=d,
            vocab=self.eff_vocab,
            out=self.out_dim,
            embed=embed,
            pos=pos,
            layers=out_layers,
            reads=reads_pad.astype(np.float32),
            conv_size=self.conv_size if self.prog.arch in ("hybrid", "bgdn") else 0,
            val_bias=val_bias,
            routing_block_size=K_br,
            readout_router=ro_router,
        )
        return normalize_hyperball_gauge(
            raw_lst,
            exact_logits=bool(getattr(self, "_exact_logits_readout", False)),
            is_scalar_out=self._scalar_readout,
        )


# --- Fixed-W_U sparse target projection (LM score algebra) ---------------------------------------

_PROJ_CHOL_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, tuple[float, ...]]] = OrderedDict()
_PROJ_CHOL_CACHE_MAX = 8


def _array_fp(arr: np.ndarray) -> tuple[float, ...]:
    n = arr.size
    if n == 0:
        return ()
    flat = arr.ravel()
    if n <= 8:
        return tuple(float(flat[i]) for i in range(n))
    step = (n - 1) / 7.0
    return tuple(float(flat[int(round(i * step))]) for i in range(8))


def project_combine_targets(
    W_U: np.ndarray,
    targets: list[int],
    weight: float = 1.0,
    *,
    ridge: float = 1e-3,
) -> np.ndarray:
    """Project sparse `(vote cond targets weight)` target boosts onto a fixed unembedding
    matrix `W_U [C, d]`, returning the minimum-norm residual write direction `u [d]` such that
    `W_U @ u` concentrates `weight` on `targets`."""
    d = W_U.shape[1]
    if not targets:
        return np.zeros(d, dtype=np.float64)
    rhs = W_U[targets].astype(np.float64, copy=False).sum(axis=0) * float(weight)
    key = (id(W_U), W_U.ctypes.data, W_U.shape, str(W_U.dtype), float(ridge))
    fp = _array_fp(W_U)
    cached = _PROJ_CHOL_CACHE.get(key)
    if cached is not None and cached[1] == fp:
        _PROJ_CHOL_CACHE.move_to_end(key)
        fac = cached[0]
    else:
        W64 = W_U.astype(np.float64, copy=False)
        G = W64.T @ W64 + ridge * np.eye(d, dtype=np.float64)
        try:
            if _scipy_cho_factor is not None:
                fac = ("scipy", _scipy_cho_factor(G, lower=True, check_finite=False))
            else:
                fac = ("numpy", np.linalg.cholesky(G))
        except np.linalg.LinAlgError:
            return np.linalg.solve(G, rhs)
        _PROJ_CHOL_CACHE[key] = (fac, fp)
        if len(_PROJ_CHOL_CACHE) > _PROJ_CHOL_CACHE_MAX:
            _PROJ_CHOL_CACHE.popitem(last=False)
    if fac[0] == "scipy":
        return _scipy_cho_solve(fac[1], rhs, check_finite=False)
    L = fac[1]
    return np.linalg.solve(L.T, np.linalg.solve(L, rhs))

