"""Dead-unit, dead-head, and dead-router remainder pruning and listing unit-zeroing helpers."""

from __future__ import annotations

import copy

import numpy as np
import torch

from tga_algzoo.etaoin import asm, interp, simplify as simp_mod


def _parse_router_unit(uid: str) -> tuple[int | None, str] | None:
    """Parse a Block AttnRes router unit name (`'L{l} attn_router'`, `'L{l} mlp_router'`, `'readout_router'`)."""
    s = str(uid).strip().rstrip("+-")
    if s == "readout_router":
        return (None, "readout_router")
    parts = s.split()
    if len(parts) == 2 and parts[0].startswith("L") and parts[1] in ("attn_router", "mlp_router"):
        try:
            return (int(parts[0][1:]), parts[1])
        except ValueError:
            return None
    return None


def _zero_units_inplace(lst: asm.Listing, units: list[str]) -> set[int]:
    """Zero the specified OV/MLP write rows (or Block AttnRes router queries) in-place and return touched layers."""
    touched: set[int] = set()
    for uid in units:
        rt = _parse_router_unit(uid)
        if rt is not None:
            l_rt, kind_rt = rt
            if kind_rt == "readout_router":
                if lst.readout_router is not None:
                    lst.readout_router[0][:] = 0.0
                    if lst.n_layers > 0:
                        touched.add(lst.n_layers - 1)
            elif l_rt is not None and 0 <= l_rt < lst.n_layers:
                ly_rt = lst.layers[l_rt]
                if kind_rt == "attn_router" and ly_rt.attn_router is not None:
                    ly_rt.attn_router[0][:] = 0.0
                    touched.add(l_rt)
                elif kind_rt == "mlp_router" and ly_rt.mlp_router is not None:
                    ly_rt.mlp_router[0][:] = 0.0
                    touched.add(l_rt)
            continue
        parts = str(uid).rstrip("+-").split()
        if len(parts) != 3 or not parts[0].startswith("L"):
            continue
        l = int(parts[0][1:])
        if not (0 <= l < lst.n_layers):
            continue
        ly = lst.layers[l]
        if parts[1] == "OV" and "." in parts[2]:
            h, c = (int(z) for z in parts[2].split(".", 1))
            if 0 <= h < ly.heads and 0 <= c < ly.head_dim:
                ly.ov[h, c, 2, :] = 0.0
                touched.add(l)
        elif parts[1] == "MLP":
            m = int(parts[2])
            if 0 <= m < ly.mlp.shape[0]:
                ly.mlp[m, 2, :] = 0.0
                touched.add(l)
    return touched


def _zero_units_in_listing(lst: asm.Listing, units: list[str]) -> asm.Listing:
    """Return a copy of `lst` with the specified OV/MLP write rows zeroed out."""
    rem = copy.deepcopy(lst)
    _zero_units_inplace(rem, units)
    return rem


def prune_dead_remainder(
    lst: asm.Listing,
    *,
    eps: float = 1e-12,
    touched_out: set[int] | None = None,
    keep_router_sites: set[tuple[int, str]] | None = None,
) -> dict[str, int]:
    """Exact lossless dead-unit, dead-head & dead-sublayer router cascade on `ckpt.remainder` (in-place).

    Once peeled circuits zero out OV/MLP write rows, their upstream `gate`/`v` (and `v_conv`),
    `gate`/`up`, entire heads whose OV writes are all zero (including `Q`, `K`, `B`, `gamma`,
    `a_read`, `b_read`, `A_log`, `dt_bias`, and causal convs), and Block AttnRes routers feeding
    completely dead sublayers contribute zero to the residual stream and clear at 0 ULP.
    """
    dead_ov = 0
    dead_mlp = 0
    dead_heads = 0
    dead_routers = 0
    for l_idx, ly in enumerate(lst.layers):
        H, D = ly.heads, ly.head_dim
        w_alive = np.max(np.abs(ly.ov[:, :, 2, :]), axis=-1) > eps  # [H, D]
        head_alive = w_alive.any(axis=-1)                           # [H]

        # 1. Dead heads (all OV write rows are zero)
        dead_h_idx = np.flatnonzero(~head_alive)
        if dead_h_idx.size > 0:
            eye_D = np.eye(D, dtype=np.float32)
            for h in dead_h_idx.tolist():
                had_any = (
                    bool(np.max(np.abs(ly.ov[h])) > eps)
                    or bool(np.max(np.abs(ly.q[h])) > eps)
                    or bool(np.max(np.abs(ly.k[h])) > eps)
                    or bool(np.max(np.abs(ly.B[h] - eye_D)) > eps)
                    or (ly.gamma is not None and bool(np.max(np.abs(ly.gamma[h] - 1.0)) > eps))
                    or (ly.a_read is not None and bool(np.max(np.abs(ly.a_read[h])) > eps))
                    or (ly.b_read is not None and bool(np.max(np.abs(ly.b_read[h])) > eps))
                    or (ly.q_conv is not None and bool(np.max(np.abs(ly.q_conv[h])) > eps))
                    or (ly.k_conv is not None and bool(np.max(np.abs(ly.k_conv[h])) > eps))
                    or (ly.v_conv is not None and bool(np.max(np.abs(ly.v_conv[h])) > eps))
                )
                if had_any:
                    simp_mod._zero_head(ly, h)
                    dead_heads += 1
                    if touched_out is not None:
                        touched_out.add(l_idx)

        # 2. Vectorized dead OV channels inside alive heads
        # Note: on `bgdn`, `o = rms_norm(out_raw, (D,))` couples all `D` value channels inside
        # an alive head, so only `gate` (`ov[:, :, 0]`, applied after RMSNorm) is 0-ULP lossless
        # to zero while the head still has live channels; `v` and `v_conv` clear once the whole
        # head dies in step 1 above.
        dead_c_mask = (~w_alive) & head_alive[:, None]
        if dead_c_mask.any():
            if ly.mixer == "bgdn":
                had_g = np.max(np.abs(ly.ov[:, :, 0, :]), axis=-1) > eps
                to_zero_ov = dead_c_mask & had_g
                n_z_ov = int(to_zero_ov.sum())
                if n_z_ov > 0:
                    ly.ov[to_zero_ov, 0, :] = 0.0
                    dead_ov += n_z_ov
                    if touched_out is not None:
                        touched_out.add(l_idx)
            else:
                had_ov = np.max(np.abs(ly.ov[:, :, :2, :]), axis=(-2, -1)) > eps
                if ly.v_conv is not None:
                    had_ov = had_ov | (np.max(np.abs(ly.v_conv), axis=-1) > eps)
                to_zero_ov = dead_c_mask & had_ov
                n_z_ov = int(to_zero_ov.sum())
                if n_z_ov > 0:
                    ly.ov[to_zero_ov] = 0.0
                    if ly.v_conv is not None:
                        ly.v_conv[to_zero_ov] = 0.0
                    dead_ov += n_z_ov
                    if touched_out is not None:
                        touched_out.add(l_idx)

        # 3. Vectorized dead MLP units
        mlp_any_alive = False
        if ly.mlp.shape[0] > 0:
            m_alive = np.max(np.abs(ly.mlp[:, 2, :]), axis=-1) > eps
            mlp_any_alive = bool(m_alive.any())
            m_dead = ~m_alive
            if m_dead.any():
                m_had = np.max(np.abs(ly.mlp[:, :2, :]), axis=(-2, -1)) > eps
                to_zero_m = m_dead & m_had
                n_z_m = int(to_zero_m.sum())
                if n_z_m > 0:
                    ly.mlp[to_zero_m] = 0.0
                    dead_mlp += n_z_m
                    if touched_out is not None:
                        touched_out.add(l_idx)

        # 4. Exact 0-ULP dead-sublayer Block AttnRes router cleanup
        # Skip sites whose router is still read by a committed site-level `r-refine`/`r-confidence` bridge.
        if (
            ly.attn_router is not None
            and not head_alive.any()
            and (keep_router_sites is None or (l_idx, "attn") not in keep_router_sites)
        ):
            rq, rb = ly.attn_router
            if float(np.max(np.abs(rq))) > eps or float(np.max(np.abs(rb))) > eps:
                ly.attn_router = (np.zeros_like(rq), np.zeros_like(rb))
                dead_routers += 1
                if touched_out is not None:
                    touched_out.add(l_idx)
        if (
            ly.mlp_router is not None
            and not mlp_any_alive
            and (keep_router_sites is None or (l_idx, "mlp") not in keep_router_sites)
        ):
            rq, rb = ly.mlp_router
            if float(np.max(np.abs(rq))) > eps or float(np.max(np.abs(rb))) > eps:
                ly.mlp_router = (np.zeros_like(rq), np.zeros_like(rb))
                dead_routers += 1
                if touched_out is not None:
                    touched_out.add(l_idx)

    return {
        "dead_ov_channels": dead_ov,
        "dead_mlp_units": dead_mlp,
        "dead_heads": dead_heads,
        "dead_routers": dead_routers,
    }


def _unit_site(uid: str, *, include_routers: bool = False) -> tuple[int, str] | None:
    if include_routers:
        rt = _parse_router_unit(uid)
        if rt is not None:
            l_rt, kind_rt = rt
            if l_rt is not None:
                return (l_rt, "attn" if kind_rt == "attn_router" else "mlp")
            return None
    parts = str(uid).rstrip("+-").split()
    if len(parts) != 3 or not parts[0].startswith("L"):
        return None
    l = int(parts[0][1:])
    if parts[1] == "OV":
        return (l, "attn")
    if parts[1] == "MLP":
        return (l, "mlp")
    return None


def _zero_ablate_map(lst: asm.Listing, units: list[str], T: int, dev: torch.device, dt: torch.dtype) -> dict[str, torch.Tensor]:
    """Build zero-ablation dict `{unit_name: zeros}` for fast GPU-resident candidate checks (0 deepcopy!)."""
    out: dict[str, torch.Tensor] = {}
    for uid in units:
        u = str(uid).rstrip("+-")
        st = _unit_site(u)
        if st is None:
            continue
        l, _ = st
        Tq = 1 if (lst.readout == "last" and l == lst.n_layers - 1) else T
        out[u] = torch.zeros((1, Tq), device=dev, dtype=dt)
    return out


def _count_ov_mlp_units(lst: asm.Listing) -> int:
    total = 0
    for ly in lst.layers:
        total += int(ly.ov[:, :, 2].any(axis=-1).sum())
        if ly.mlp.shape[0] > 0:
            total += int(ly.mlp[:, 2].any(axis=-1).sum())
    return total


def _count_all_units(lst: asm.Listing) -> int:
    """Count all live OV, MLP, Q, K, and bGDN alpha/beta control units in `lst`."""
    total = 0
    for ly in lst.layers:
        total += int(ly.ov[:, :, 2].any(axis=-1).sum())
        if ly.mlp.shape[0] > 0:
            total += int(ly.mlp[:, 2].any(axis=-1).sum())
        total += int(ly.q.any(axis=-1).sum())
        total += int(ly.k.any(axis=-1).sum())
        if ly.a_read is not None:
            total += int(ly.a_read.any(axis=-1).sum())
        if ly.b_read is not None:
            total += int(ly.b_read.any(axis=-1).sum())
    return total


def _units_dof(lst: asm.Listing, units: list[str], eps: float = 1e-4) -> int:
    tot = 0
    for uid in units:
        rt = _parse_router_unit(uid)
        if rt is not None:
            l_rt, kind_rt = rt
            pair = None
            if kind_rt == "readout_router":
                pair = lst.readout_router
            elif l_rt is not None and 0 <= l_rt < lst.n_layers:
                ly_rt = lst.layers[l_rt]
                pair = ly_rt.attn_router if kind_rt == "attn_router" else ly_rt.mlp_router
            if pair is not None:
                tot += int(np.count_nonzero(np.abs(pair[0]) > eps)) + int(len(pair[1]))
            continue
        parts = str(uid).rstrip("+-").split()
        if len(parts) != 3 or not parts[0].startswith("L"):
            continue
        l = int(parts[0][1:])
        if not (0 <= l < lst.n_layers):
            continue
        ly = lst.layers[l]
        if parts[1] == "OV" and "." in parts[2]:
            h, c = (int(z) for z in parts[2].split(".", 1))
            tot += int(np.count_nonzero(np.abs(ly.ov[h, c]) > eps))
        elif parts[1] == "MLP":
            m = int(parts[2])
            tot += int(np.count_nonzero(np.abs(ly.mlp[m]) > eps))
    return max(1, tot)


def _refresh_prep_rem_layers(
    prepared_rem: interp.PreparedListing | None,
    rem: asm.Listing,
    units: list[str],
    touched: set[int],
) -> None:
    """Refresh only the touched `(layer, sublayer)` slices and readout router in `prepared_rem` in-place."""
    if prepared_rem is None:
        return
    has_readout_router = False
    edit_parts: dict[int, str] = {}
    for u in units:
        rt = _parse_router_unit(u)
        if rt is not None and rt[1] == "readout_router":
            has_readout_router = True
            continue
        st_u = _unit_site(u, include_routers=True)
        if st_u is None or st_u[0] not in touched:
            continue
        lu, subu = st_u
        prev_p = edit_parts.get(lu)
        edit_parts[lu] = subu if prev_p is None else (prev_p if prev_p == subu else "both")
    for tl in touched:
        edit_parts.setdefault(tl, "both")
    if edit_parts:
        new_prep = prepared_rem.with_layers(edit_parts, rem, logits_only=False)
        for tl in edit_parts:
            prepared_rem.layers[tl] = new_prep.layers[tl]
    if has_readout_router:
        new_rr = prepared_rem.with_readout_router(rem.readout_router)
        prepared_rem.readout_router_q = new_rr.readout_router_q
        prepared_rem.readout_router_q_acc = new_rr.readout_router_q_acc
        prepared_rem.readout_router_b = new_rr.readout_router_b
