"""Pre-naming circuit discovery (anti-FM3): frontier selection, port attribution, sub-head split, cross-head merge."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from ..analysis import lens
from ..etaoin import asm, interp
from .state import DecompileState, relp_unit_score
from .types import (
    EPS,
    CircuitCandidate,
    DecompileConfig,
    Stream,
    tensor_to_np,
    units_dof,
)


def compute_router_weights(
    run: interp.Run,
    site_name: str,
    router: tuple[np.ndarray, np.ndarray] | None,
    b_slice: slice | None = None,
) -> np.ndarray | None:
    """Compute exact Block AttnRes softmax weights `[N_bank, B, T]` at `site_name`."""
    if router is None or not run.br_state or site_name not in run.br_state:
        return None
    n_fin, cp = run.br_state[site_name]
    srcs: list[torch.Tensor] = [run.br_banks[k] for k in range(int(n_fin)) if k in run.br_banks]
    if cp is not None:
        srcs.append(cp)
    if not srcs:
        return None
    q_np, b_np = router
    q_v = np.asarray(q_np, dtype=np.float64)
    b_v = np.asarray(b_np, dtype=np.float64)
    min_t = min(int(s_t.shape[1]) for s_t in srcs)
    logits = []
    for i, s_t in enumerate(srcs):
        s_sl = s_t[b_slice] if b_slice is not None else s_t
        if int(s_sl.shape[1]) > min_t and min_t == 1:
            s_sl = s_sl[:, -1:]
        s = tensor_to_np(s_sl, np.float64)
        rms = np.sqrt(np.mean(s * s, axis=-1) + EPS)
        logits.append((s @ q_v) / rms + (float(b_v[i]) if i < len(b_v) else 0.0))
    L_arr = np.stack(logits, axis=0)  # [N_bank, B, T]
    L_arr = L_arr - L_arr.max(axis=0, keepdims=True)
    ex = np.exp(L_arr)
    return ex / np.maximum(ex.sum(axis=0, keepdims=True), 1e-12)


def build_downstream_metric(
    lst: asm.Listing,
    layer: int,
    sublayer: str,
    *,
    rs_lenses: lens.RSLenses | None = None,
    eps: float = 1e-4,
) -> np.ndarray:
    """Build factored downstream-reader PSD metric `M_sqrt [r, d]` for writes at `(layer, sublayer)`.

    Combines RelP-linearized R-lens readout transport (`R_attn[l]` / `R_mlp[l]`), centered readout
    `W_U`, and all still-live downstream unit read vectors (`q`, `k`, `v`, `g`, `a`, `b`, `gate`, `up`).
    Accumulates directly in `[d, d]` Gram space so large layers/vocabs never materialize `[N, d]` matrices.
    """
    d = lst.d
    G = np.zeros((d, d), dtype=np.float64)

    def _add_rows(M_rows: np.ndarray) -> None:
        nonlocal G
        if M_rows.size == 0:
            return
        A = np.asarray(M_rows, dtype=np.float64)
        if A.ndim == 1:
            A = A[None, :]
        G += A.T @ A

    # 1. R-lens readout transport (`R_attn[l]` / `R_mlp[l]`) if available
    if rs_lenses is not None and 0 <= layer < lst.n_layers:
        R_arr = rs_lenses.R_attn if sublayer == "attn" else rs_lenses.R_mlp
        if R_arr is not None and layer < int(R_arr.shape[0]):
            R_mat = np.asarray(R_arr[layer], dtype=np.float64)
            if R_mat.ndim == 2 and R_mat.shape == (d, d):
                # Compose with readout Gram when available so R-lens projects onto logit-relevant directions
                if lst.out >= 2 and lst.reads.size > 0:
                    try:
                        G_out = rs_lenses.readout_gram_for(lst.reads)
                        G_r = R_mat.T @ G_out @ R_mat
                        tr = float(np.trace(G_r))
                        if tr > 1e-12:
                            G += G_r * (float(d) / tr)
                    except Exception:
                        nrm_r = float(np.linalg.norm(R_mat))
                        if nrm_r > 1e-8:
                            _add_rows(R_mat / nrm_r)
                else:
                    nrm_r = float(np.linalg.norm(R_mat))
                    if nrm_r > 1e-8:
                        _add_rows(R_mat / nrm_r)

    # 2. Direct readout W_U (centered for C >= 2 so constant logit shift is nullspace!)
    if lst.out >= 2 and lst.out <= 256:
        W_U = lst.reads.astype(np.float64)
        W_Uc = W_U - W_U.mean(axis=0, keepdims=True)
        nrm = float(np.linalg.norm(W_Uc))
        if nrm > 1e-8:
            _add_rows(W_Uc / max(1.0, math.sqrt(float(lst.out))))
    elif lst.out == 1:
        _add_rows(lst.reads.astype(np.float64))
    elif lst.out > 256 and rs_lenses is None and lst.reads.size > 0:
        # Chunked centered Gram of W_U for large vocab without materializing float64 [V, d]
        W_f = lst.reads
        mu_u = W_f.mean(axis=0, dtype=np.float64)
        G_u = np.zeros((d, d), dtype=np.float64)
        for i0 in range(0, W_f.shape[0], 4096):
            blk = W_f[i0 : i0 + 4096].astype(np.float64) - mu_u[None, :]
            G_u += blk.T @ blk
        tr_u = float(np.trace(G_u))
        if tr_u > 1e-12:
            G += G_u / float(lst.out)

    # 3. Direct downstream active unit read vectors in later sites (vectorized BLAS)
    for l2 in range(layer, lst.n_layers):
        ly2 = lst.layers[l2]
        include_attn = l2 > layer
        include_mlp = (l2 > layer) or (l2 == layer and sublayer == "attn")
        if include_attn and ly2.heads > 0 and ly2.ov.size > 0:
            ov_alive = np.abs(ly2.ov[:, :, 2]).max(axis=-1) > eps  # [H, D]
            head_alive = ov_alive.any(axis=-1)  # [H]
            if head_alive.any():
                if ov_alive.any():
                    _add_rows(ly2.ov[ov_alive, :2].reshape(-1, d))
                q_live = ly2.q[head_alive].reshape(-1, d)
                k_live = ly2.k[head_alive].reshape(-1, d)
                _add_rows(q_live[np.abs(q_live).max(axis=-1) > eps])
                _add_rows(k_live[np.abs(k_live).max(axis=-1) > eps])
                if ly2.a_read is not None:
                    ar = ly2.a_read[head_alive]
                    _add_rows(ar[np.abs(ar).max(axis=-1) > eps])
                if ly2.b_read is not None:
                    br = ly2.b_read[head_alive]
                    _add_rows(br[np.abs(br).max(axis=-1) > eps])
        if include_mlp and ly2.mlp.shape[0] > 0:
            m_alive = np.abs(ly2.mlp[:, 2]).max(axis=-1) > eps
            if m_alive.any():
                _add_rows(ly2.mlp[m_alive, :2].reshape(-1, d))

    evals, evecs = np.linalg.eigh(0.5 * (G + G.T))
    max_ev = float(evals.max()) if evals.size else 0.0
    if max_ev <= 1e-12:
        return np.eye(d, dtype=np.float64)
    keep = evals > 1e-5 * max_ev
    vals = np.sqrt(evals[keep] / max_ev)
    return (vals[:, None] * evecs[:, keep].T).astype(np.float64)


def build_nr_map_tr(
    lst: asm.Listing,
    run: interp.Run,
    ledger: dict[str, Stream],
    vs: int,
    r_tensor: torch.Tensor,
    *,
    site_name: str | None = None,
    router: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Build centered, Block-AttnRes-weighted `Δ_s / ρ` strictly on train split `[:vs]`."""
    r_np = tensor_to_np(r_tensor[:vs], np.float64)
    rho = np.sqrt(np.mean(r_np * r_np, axis=-1, keepdims=True) + EPS)
    nr_tot = r_np / rho
    Tq = r_np.shape[1]

    rw_tr = (
        compute_router_weights(run, site_name, router, b_slice=slice(0, vs))
        if (lst.routing_block_size > 0 and site_name is not None and router is not None)
        else None
    )
    dead_banks: set[int] = set()
    if rw_tr is not None and rw_tr.shape[0] >= 2:
        mw = rw_tr.mean(axis=(1, 2))
        if float(mw[-1]) > 0.99:
            for bi in range(len(mw) - 1):
                if float(mw[bi]) < 0.01:
                    dead_banks.add(bi)

    # Parse target `(layer, sublayer)` from `site_name` (e.g. "L0 mlp") to enforce strict causal precedence!
    tgt_layer: int | None = None
    tgt_sub: str | None = None
    if site_name is not None:
        ps = site_name.split()
        if len(ps) >= 2 and ps[0].startswith("L"):
            try:
                tgt_layer = int(ps[0][1:])
                tgt_sub = ps[1].lower()
            except ValueError:
                tgt_layer = None

    nr_map: dict[str, np.ndarray] = {}
    for nm, st in ledger.items():
        if st.bank < 0 or st.bank in dead_banks:
            continue
        # Strict causal precedence: a site at `(tgt_layer, tgt_sub)` can only read strictly upstream streams!
        if tgt_layer is not None and st.layer >= 0:
            if st.layer > tgt_layer:
                continue
            if st.layer == tgt_layer:
                if tgt_sub == "attn" or st.sublayer != "attn":
                    continue
        ds = st.delta[:vs, -1:] if (Tq == 1 and st.delta.shape[1] > 1) else st.delta[:vs]
        if ds.shape[1] != Tq:
            continue
        ds64 = ds.astype(np.float64)
        if rw_tr is not None and 0 <= st.bank < rw_tr.shape[0]:
            wb = rw_tr[st.bank]
            if wb.shape[1] > Tq and Tq == 1:
                wb = wb[:, -1:]
            ds64 = ds64 * wb[..., None]
        ds_c = ds64 - ds64.mean(axis=(0, 1), keepdims=True)
        nr_map[nm] = ds_c / rho
    return nr_map, nr_tot


def attribute_vector(
    w: np.ndarray,
    nr_map: dict[str, np.ndarray],
    nr_tot: np.ndarray,
    *,
    read_var_frac: float = 0.08,
    W_E: np.ndarray | None = None,
) -> list[tuple[str, float]]:
    """Attribute weight vector `w ∈ R^d` to the 1–3 Ledger streams carrying its read variance."""
    wv = np.asarray(w, dtype=np.float64)
    if float(np.linalg.norm(wv)) < 1e-6:
        return []
    tot_act = nr_tot @ wv
    tot_var = float(np.var(tot_act))
    if tot_var < 1e-10:
        return []
    # Greedy subspace-orthogonal attribution: select up to 3 streams by incremental variance
    # explained on `tot_act`, orthogonalizing against already-selected streams so correlated
    # upstream inputs do not mask a newly-peeled derived stream's unique contribution!
    cand_vecs: dict[str, np.ndarray] = {}
    for nm, nr_s in nr_map.items():
        if nm == "one":
            continue
        p_s = (nr_s @ wv).reshape(-1)
        p_s = p_s - p_s.mean()
        v = float(np.dot(p_s, p_s)) / max(1, p_s.size)
        if v / max(tot_var, 1e-12) >= read_var_frac:
            cand_vecs[nm] = p_s

    scored: list[tuple[str, float]] = []
    res_act = (tot_act.reshape(-1) - float(tot_act.mean())).copy()
    tot_ss = max(float(np.dot(res_act, res_act)), 1e-12)
    basis: list[np.ndarray] = []
    for _ in range(3):
        best_nm: str | None = None
        best_inc = 0.0
        best_u: np.ndarray | None = None
        for nm, vec in cand_vecs.items():
            if any(nm == s_nm for s_nm, _ in scored):
                continue
            u = vec.copy()
            for q_b in basis:
                u = u - float(np.dot(u, q_b)) * q_b
            nrm = float(np.linalg.norm(u))
            if nrm < 1e-8:
                continue
            u_hat = u / nrm
            proj = float(np.dot(res_act, u_hat))
            inc = (proj * proj) / tot_ss
            if inc > best_inc:
                best_inc = inc
                best_nm = nm
                best_u = u_hat
        if best_nm is None or best_inc < read_var_frac or best_u is None:
            break
        scored.append((best_nm, best_inc))
        basis.append(best_u)
        res_act = res_act - float(np.dot(res_act, best_u)) * best_u

    if not scored and W_E is not None and "in" in nr_map:
        # Large-vocab sparse lexical fallback via direct embedding projection kurtosis (no float64 copy of W_E!)
        proj = (W_E @ wv.astype(W_E.dtype)).astype(np.float64)
        sd = float(np.std(proj))
        if sd > 1e-6:
            z_max = float(np.max(np.abs(proj - proj.mean())) / sd)
            if z_max >= 4.0:
                scored.append(("in", 1.0))
    return scored[:3]


def classify_conv_taps(taps: np.ndarray, eps: float = 1e-4) -> tuple[str, tuple[int, ...]]:
    """Classify a `K`-tap causal conv vector `c[0..K-1]` (indexed `[t-(K-1) .. t]`).

    Returns `(kind, lags)` where `lags` are `0..K-1` (0 = current token, 1 = lag 1, ...):
      - `("zero", ())`
      - `("single", (k,))` when one tap carries >= 80% of L2 energy
      - `("diff", (k1, k2))` when two opposite-signed taps carry >= 80% of energy
      - `("sum", (k1, k2))` when two same-signed taps carry >= 80% of energy
      - `("multi", (k_active...))` for general multi-tap filters (e.g. 4-tap window contrast)
    """
    K = int(taps.shape[-1])
    e = np.asarray(taps, dtype=np.float64) ** 2
    tot = float(e.sum())
    if tot <= eps * eps:
        return "zero", ()
    # Convert array index i -> lag (K - 1 - i)
    # Note: e = taps**2, so 0.92 energy corresponds to 2nd tap < ~29% of 1st tap's amplitude
    order = np.argsort(e)[::-1]
    if float(e[order[0]]) >= 0.92 * tot:
        return "single", (int(K - 1 - order[0]),)
    if K >= 2 and float(e[order[0]] + e[order[1]]) >= 0.80 * tot:
        l1, l2 = int(K - 1 - order[0]), int(K - 1 - order[1])
        pair = (min(l1, l2), max(l1, l2))
        if float(taps[order[0]] * taps[order[1]]) < 0.0:
            return "diff", pair
        return "sum", pair
    active = tuple(sorted(int(K - 1 - i) for i in range(K) if float(e[i]) >= 0.05 * tot))
    return "multi", active


def _subspace_cos(W1: np.ndarray, W2: np.ndarray, M_sqrt: np.ndarray) -> float:
    """Maximum principal cosine between two write-vector sets `W1 [k1, d]` and `W2 [k2, d]` in metric `M`."""
    if W1.size == 0 or W2.size == 0:
        return 0.0
    A1 = (W1 @ M_sqrt.T).astype(np.float64)
    A2 = (W2 @ M_sqrt.T).astype(np.float64)
    # Orthonormalize non-zero row spaces
    def _orth(A: np.ndarray) -> np.ndarray | None:
        if float(np.sum(A * A)) < 1e-12:
            return None
        U, s, Vt = np.linalg.svd(A, full_matrices=False)
        keep = s > 1e-4 * float(s[0])
        return Vt[keep] if keep.any() else None

    Q1 = _orth(A1)
    Q2 = _orth(A2)
    if Q1 is None or Q2 is None:
        return 0.0
    s_vals = np.linalg.svd(Q1 @ Q2.T, compute_uv=False)
    return float(s_vals[0]) if s_vals.size else 0.0


def _cluster_indices_by_subspace(
    W_rows: np.ndarray,
    M_sqrt: np.ndarray,
    cos_thresh: float,
    relp_targets: list[set[str]] | None = None,
) -> list[list[int]]:
    """Connected-component clustering of unit write vectors in `M_down` (plus shared RelP downstream targets)."""
    n = int(W_rows.shape[0])
    if n <= 1:
        return [list(range(n))] if n == 1 else []
    WM = W_rows.astype(np.float64) @ M_sqrt.T
    norms = np.linalg.norm(WM, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-8
    Wn = np.where(norms > 1e-8, WM / np.maximum(norms, 1e-8), 0.0)
    C = np.abs(Wn @ Wn.T)

    parent = list(range(n))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    # Vectorized cosine adjacency (avoids O(n^2) Python loop when n is large!)
    valid_pair = valid[:, None] & valid[None, :]
    cos_edges = np.argwhere(np.triu((C >= cos_thresh) & valid_pair, k=1))
    for i_e, j_e in cos_edges.tolist():
        _union(i_e, j_e)
    if relp_targets is not None:
        non_empty = [(i, relp_targets[i] - {"output"}) for i in range(n) if relp_targets[i]]
        non_empty = [(i, t) for i, t in non_empty if t]
        for ai in range(len(non_empty)):
            i, ti = non_empty[ai]
            for bi in range(ai + 1, len(non_empty)):
                j, tj = non_empty[bi]
                if (len(ti & tj) / max(1, min(len(ti), len(tj)))) >= 0.5:
                    _union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(i)
    return list(groups.values())


def _bank_for_layer(lst: asm.Listing, l: int) -> int:
    if lst.routing_block_size <= 0:
        return 0
    return 1 + (l // lst.routing_block_size)


def discover_frontier_circuits(
    state: DecompileState,
    run: interp.Run,
    vs: int,
    *,
    cfg: DecompileConfig,
    relp_scores: dict[str, np.ndarray] | None = None,
    ug_edges: list[dict[str, Any]] | None = None,
    rs_lenses: lens.RSLenses | None = None,
    layer_range: tuple[int, int] | None = None,
    metric_cache: dict[tuple[int, str], np.ndarray] | None = None,
) -> list[CircuitCandidate]:
    """Discover pre-naming `CircuitCandidate`s on the current frontier of `state.remainder`.

    Enforces FM3 from both sides:
      - Splits multiplexed heads into coherent sub-head channel circuits before lifting,
      - Merges cooperating units across heads (and MLP banks) sharing inputs + downstream M_down subspace.
    """
    lst = state.remainder
    L = lst.n_layers
    eps = cfg.active_eps
    lo_l = 0 if layer_range is None else max(0, int(layer_range[0]))
    hi_l = L if layer_range is None else min(L, int(layer_range[1]))

    # Index RelP edges for frontier gating and downstream-target clustering
    in_edges: dict[str, list[dict[str, Any]]] = {}
    out_targets: dict[str, set[str]] = {}
    for e in ug_edges or ():
        src = str(e["source"]).rstrip("+-")
        tgt = str(e["target"]).rstrip("+-")
        in_edges.setdefault(tgt, []).append(e)
        out_targets.setdefault(src, set()).add(tgt)

    known_sources: set[str] = {"token", "x", "pos", "bias"} | set(state.committed_units)

    def _unit_relp(u: str) -> float:
        if relp_scores is None:
            return 1.0
        return abs(relp_unit_score(relp_scores, u))

    def _is_known_src(src: str, tgt_layer: int) -> bool:
        if src in known_sources or src.startswith("bridge:"):
            return True
        # Intra-head / same-layer Q, K, ALPHA, BETA deps belong to this layer's own circuit,
        # not an unpeeled upstream layer.
        if src.startswith(f"L{tgt_layer} "):
            parts_s = src.split()
            if len(parts_s) >= 2 and parts_s[1].upper() in ("Q", "K", "ALPHA", "BETA"):
                return True
        return False

    def _is_frontier_unit(u: str, l_i: int, earliest_live_l: int) -> bool:
        if u in state.deferred_units:
            return False
        if l_i == earliest_live_l:
            return True
        eds = in_edges.get(u, ())
        if not eds:
            return True
        tot = sum(float(e.get("share", 0.0)) for e in eds)
        if tot <= 1e-8:
            return True
        known = sum(
            float(e.get("share", 0.0))
            for e in eds
            if _is_known_src(str(e["source"]).rstrip("+-"), l_i)
        )
        return (known / tot) >= cfg.frontier_known_frac

    # Find earliest layer in [lo_l, hi_l) that still has any non-deferred active writer units
    earliest_live_l = hi_l
    for l in range(lo_l, hi_l):
        ly = lst.layers[l]
        has_ov = any(
            float(np.abs(ly.ov[h, c, 2]).max()) > eps and f"L{l} OV {h}.{c}" not in state.deferred_units
            for h in range(ly.heads)
            for c in range(ly.head_dim)
        )
        has_mlp = ly.mlp.shape[0] > 0 and any(
            float(np.abs(ly.mlp[m, 2]).max()) > eps and f"L{l} MLP {m}" not in state.deferred_units
            for m in range(ly.mlp.shape[0])
        )
        if has_ov or has_mlp:
            earliest_live_l = l
            break

    if earliest_live_l >= hi_l:
        return []

    W_E = lst.embed if lst.vocab is not None else None

    candidates: list[CircuitCandidate] = []
    cid_counter = 0

    def _next_cid(prefix: str) -> str:
        nonlocal cid_counter
        cid_counter += 1
        return f"{prefix}_{cid_counter}"

    m_cache = metric_cache if metric_cache is not None else {}

    def _m_for(layer_i: int, sub_i: str) -> np.ndarray:
        mk = (layer_i, sub_i)
        if mk not in m_cache:
            m_cache[mk] = build_downstream_metric(lst, layer_i, sub_i, rs_lenses=rs_lenses, eps=eps)
        return m_cache[mk]

    # Sweep layers from earliest_live_l up to hi_l (prioritizing earliest layers first)
    for l in range(earliest_live_l, hi_l):
        ly = lst.layers[l]
        l_run = run.layers[l]
        if l_run is None:
            continue
        bank_l = _bank_for_layer(lst, l)
        site_attn = f"L{l} attn"
        site_mlp = f"L{l} mlp"
        r_attn = run.resid.get(site_attn)
        r_mlp = run.resid.get(site_mlp)

        M_attn = _m_for(l, "attn")
        M_mlp = _m_for(l, "mlp")

        ejected_local_ov: list[tuple[int, int, str, list[str]]] = []

        # --- A. Dynamic Block AttnRes routers ---
        for r_sub, rt_pair, site_r in (
            ("attn", ly.attn_router, site_attn),
            ("mlp", ly.mlp_router, site_mlp),
        ):
            if rt_pair is None or lst.routing_block_size <= 0:
                continue
            r_uid = f"L{l} {r_sub}_router"
            if r_uid in state.committed_units or r_uid in state.deferred_units:
                continue
            rw = compute_router_weights(run, site_r, rt_pair, b_slice=slice(0, vs))
            if rw is not None and float(rw.std(axis=(1, 2)).max()) > 0.05:
                r_ten = r_attn if r_sub == "attn" else r_mlp
                if r_ten is not None:
                    nr_m, nr_t = build_nr_map_tr(lst, run, state.ledger, vs, r_ten, site_name=site_r)
                    q_attr = attribute_vector(rt_pair[0], nr_m, nr_t, read_var_frac=cfg.read_var_frac, W_E=W_E)
                    if q_attr:
                        candidates.append(CircuitCandidate(
                            cid=_next_cid(f"L{l}_{r_sub}_router"),
                            layer=l,
                            sublayer="router",
                            mixer="router",
                            units=[r_uid],
                            read_streams=[nm for nm, _ in q_attr],
                            port_reads={"router_q": q_attr},
                            bank_dof=units_dof(lst, [r_uid], eps=eps),
                            relp_score=1.0,
                            bank=bank_l,
                            granularity="router",
                            notes=f"dynamic {r_sub}_router",
                        ))

        # --- B. Attention / Mixer Frontier Units (`bgdn` or `btga`) ---
        if r_attn is not None:
            nr_map_a, nr_tot_a = build_nr_map_tr(
                lst, run, state.ledger, vs, r_attn, site_name=site_attn, router=ly.attn_router,
            )

            if ly.mixer == "bgdn":
                # Collect active frontier OV channels per head with their full conv/read/write profiles
                o_all = tensor_to_np(l_run["o"][:vs], np.float64)            # [B, T, H, D]
                ov_all = tensor_to_np(l_run["ov"][:vs], np.float64)          # [B, T, H*D]
                out_raw_all = tensor_to_np(l_run["out_raw"][:vs], np.float64) if "out_raw" in l_run else None

                head_entries: list[dict[str, Any]] = []
                for h in range(ly.heads):
                    active_cs = [
                        c for c in range(ly.head_dim)
                        if float(np.abs(ly.ov[h, c, 2]).max()) > eps
                        and _is_frontier_unit(f"L{l} OV {h}.{c}", l, earliest_live_l)
                    ]
                    if not active_cs:
                        continue

                    # Collect active Q, K, ALPHA, BETA deps for head h
                    deps_h: list[str] = []
                    q_reads_h: list[tuple[str, float]] = []
                    k_reads_h: list[tuple[str, float]] = []
                    a_reads_h: list[tuple[str, float]] = []
                    b_reads_h: list[tuple[str, float]] = []
                    if ly.a_read is not None and float(np.abs(ly.a_read[h]).max()) > eps:
                        deps_h.append(f"L{l} ALPHA {h}")
                        a_reads_h = attribute_vector(ly.a_read[h], nr_map_a, nr_tot_a, read_var_frac=cfg.read_var_frac, W_E=W_E)
                    if ly.b_read is not None and float(np.abs(ly.b_read[h]).max()) > eps:
                        deps_h.append(f"L{l} BETA {h}")
                        b_reads_h = attribute_vector(ly.b_read[h], nr_map_a, nr_tot_a, read_var_frac=cfg.read_var_frac, W_E=W_E)
                    for c_q in range(ly.head_dim):
                        if float(np.abs(ly.q[h, c_q]).max()) > eps and (ly.q_conv is None or float(np.abs(ly.q_conv[h, c_q]).max()) > eps):
                            deps_h.append(f"L{l} Q {h}.{c_q}")
                            q_reads_h.extend(attribute_vector(ly.q[h, c_q], nr_map_a, nr_tot_a, read_var_frac=cfg.read_var_frac, W_E=W_E))
                        if float(np.abs(ly.k[h, c_q]).max()) > eps and (ly.k_conv is None or float(np.abs(ly.k_conv[h, c_q]).max()) > eps):
                            deps_h.append(f"L{l} K {h}.{c_q}")
                            k_reads_h.extend(attribute_vector(ly.k[h, c_q], nr_map_a, nr_tot_a, read_var_frac=cfg.read_var_frac, W_E=W_E))

                    # Per-channel profile: pos_R2, conv signature, v_read, g_read, write vector
                    ch_info: list[dict[str, Any]] = []
                    for c in active_cs:
                        uid = f"L{l} OV {h}.{c}"
                        sig = out_raw_all[:, :, h, c] if out_raw_all is not None else o_all[:, :, h, c]
                        # Batch invariance (pos_R2) on NoPE models
                        tot_v = float(np.var(sig))
                        pos_r2 = 0.0
                        if tot_v > 1e-10 and sig.shape[1] > 1:
                            pos_mean = sig.mean(axis=0, keepdims=True)
                            pos_r2 = float(np.var(pos_mean) / tot_v)
                        conv_sig = classify_conv_taps(ly.v_conv[h, c], eps) if ly.v_conv is not None else ("single", (0,))
                        vr = attribute_vector(ly.ov[h, c, 1], nr_map_a, nr_tot_a, read_var_frac=cfg.read_var_frac, W_E=W_E)
                        gr = attribute_vector(ly.ov[h, c, 0], nr_map_a, nr_tot_a, read_var_frac=cfg.read_var_frac, W_E=W_E)
                        ch_info.append({
                            "c": c,
                            "uid": uid,
                            "pos_r2": pos_r2,
                            "conv_sig": conv_sig,
                            "v_reads": vr,
                            "g_reads": gr,
                            "w_o": ly.ov[h, c, 2].astype(np.float64),
                            "targets": out_targets.get(uid, set()),
                            "relp": _unit_relp(uid),
                        })

                    # Sub-head splitting: separate positional clock channels from dynamic channels,
                    # and cluster dynamic channels by M_down write subspace + conv/read signature
                    pos_ch = [ci for ci in ch_info if (not lst.pos_embed) and ci["pos_r2"] >= 0.82]
                    dyn_ch = [ci for ci in ch_info if ci not in pos_ch]

                    sub_groups: list[tuple[str, list[dict[str, Any]]]] = []
                    if pos_ch:
                        sub_groups.append(("subhead_pos", pos_ch))
                    if dyn_ch:
                        if len(dyn_ch) >= 2:
                            W_dyn = np.stack([ci["w_o"] for ci in dyn_ch], axis=0)
                            tgts_dyn = [ci["targets"] for ci in dyn_ch]
                            # Cluster by write subspace in M_down; only split if channels diverge cleanly
                            cls_list = _cluster_indices_by_subspace(W_dyn, M_attn, cfg.split_subspace_cos, tgts_dyn)
                            if len(cls_list) > 1:
                                for idxs in cls_list:
                                    sub_groups.append(("subhead_split", [dyn_ch[i] for i in idxs]))
                            # Also split by conv-tap dynamical regime (pure 0-lag recurrence vs multi-tap conv filter)
                            by_ck: dict[str, list[dict[str, Any]]] = {}
                            for ci in dyn_ch:
                                ck_key = "recur" if ci["conv_sig"] in (("single", (0,)), ("zero", ())) else "conv"
                                by_ck.setdefault(ck_key, []).append(ci)
                            if len(by_ck) > 1:
                                for ck_k, grp_ck in by_ck.items():
                                    sub_groups.append((f"subhead_{ck_k}", grp_ck))
                            # Also check individual channels when distinct v_read or distinct single-token peaks
                            if len(dyn_ch) <= 4 and len(cls_list) == 1:
                                # Emit per-channel candidates too if channels have low pairwise activation corr
                                ch_acts = np.stack([ov_all[:, :, h * ly.head_dim + ci["c"]].ravel() for ci in dyn_ch], axis=0)
                                c_stds = np.std(ch_acts, axis=1, keepdims=True)
                                ca_n = (ch_acts - ch_acts.mean(axis=1, keepdims=True)) / np.maximum(c_stds, 1e-8)
                                corr_m = np.abs((ca_n @ ca_n.T) / max(1, ca_n.shape[1]))
                                off_max = float(np.max(corr_m - np.eye(len(dyn_ch))))
                                if off_max < 0.45:
                                    for ci in dyn_ch:
                                        sub_groups.append(("subhead_chan", [ci]))
                        sub_groups.append(("head_dyn", dyn_ch))
                    if pos_ch and dyn_ch:
                        # Also offer full head if needed
                        sub_groups.append(("head_full", ch_info))

                    head_dep_dof = units_dof(lst, [], deps_h, eps=eps)
                    n_head_live = max(1, len(ch_info))

                    def _make_bgdn_cand(tag: str, grp: list[dict[str, Any]], hs: list[int], extra_deps: list[str] | None = None) -> CircuitCandidate:
                        ov_chs = [(h, ci["c"]) for ci in grp] if len(hs) == 1 else []
                        u_list = [ci["uid"] for ci in grp]
                        v_all = [x for ci in grp for x in ci["v_reads"]]
                        g_all = [x for ci in grp for x in ci["g_reads"]]
                        r_streams: list[str] = []
                        for lst_r in (v_all, q_reads_h, k_reads_h, g_all, a_reads_h, b_reads_h):
                            for nm_s, _ in lst_r:
                                if nm_s not in r_streams:
                                    r_streams.append(nm_s)
                        deps_use = list(deps_h) + list(extra_deps or ())
                        # Prorate shared head dep DOF across sub-head splits (prevents multi-counting Q/K/alpha/beta!)
                        ov_only_dof = units_dof(lst, u_list, eps=eps)
                        prorated_dep = int(round(head_dep_dof * (len(grp) / float(n_head_live))))
                        cand_dof = ov_only_dof + prorated_dep
                        return CircuitCandidate(
                            cid=_next_cid(f"L{l}_bgdn_{tag}"),
                            layer=l,
                            sublayer="attn",
                            mixer="bgdn",
                            units=u_list,
                            dep_units=deps_use,
                            heads=list(hs),
                            ov_channels=ov_chs,
                            read_streams=r_streams,
                            port_reads={
                                "v": v_all[:4], "g": g_all[:4], "q": q_reads_h[:4],
                                "k": k_reads_h[:4], "a": a_reads_h[:2], "b": b_reads_h[:2],
                            },
                            bank_dof=max(1, cand_dof),
                            relp_score=sum(ci["relp"] for ci in grp),
                            bank=bank_l,
                            granularity=tag,
                            notes=f"bgdn {tag} h={hs} chs={[ci['c'] for ci in grp]}",
                        )

                    seen_u_sets: set[tuple[str, ...]] = set()
                    for tag, grp in sub_groups:
                        key_u = tuple(sorted(ci["uid"] for ci in grp))
                        if key_u in seen_u_sets:
                            continue
                        seen_u_sets.add(key_u)
                        candidates.append(_make_bgdn_cand(tag, grp, [h]))

                    head_entries.append({
                        "h": h,
                        "ch_info": ch_info,
                        "deps": deps_h,
                        "W": np.stack([ci["w_o"] for ci in ch_info], axis=0),
                        "streams": {nm for ci in ch_info for nm, _ in ci["v_reads"]}
                                   | {nm for nm, _ in q_reads_h} | {nm for nm, _ in k_reads_h},
                        "targets": set().union(*(ci["targets"] for ci in ch_info)),
                    })

                # Cross-head bGDN merging (e.g. induction/h32_n6 splitting keys across 3 heads!)
                if len(head_entries) >= 2:
                    n_he = len(head_entries)
                    parent_h = list(range(n_he))

                    def _fh(a: int) -> int:
                        while parent_h[a] != a:
                            parent_h[a] = parent_h[parent_h[a]]
                            a = parent_h[a]
                        return a

                    for i in range(n_he):
                        for j in range(i + 1, n_he):
                            hi_e, hj_e = head_entries[i], head_entries[j]
                            shared_in = bool(hi_e["streams"] & hj_e["streams"]) or (not hi_e["streams"] and not hj_e["streams"])
                            cos_w = _subspace_cos(hi_e["W"], hj_e["W"], M_attn)
                            ti, tj = hi_e["targets"] - {"output"}, hj_e["targets"] - {"output"}
                            shared_tgt = bool(ti & tj)
                            if shared_in and (cos_w >= cfg.merge_subspace_cos or shared_tgt):
                                ri, rj = _fh(i), _fh(j)
                                if ri != rj:
                                    parent_h[rj] = ri

                    merged_h: dict[int, list[dict[str, Any]]] = {}
                    for i in range(n_he):
                        merged_h.setdefault(_fh(i), []).append(head_entries[i])
                    for grp_he in merged_h.values():
                        if len(grp_he) < 2:
                            continue
                        hs_m = [e["h"] for e in grp_he]
                        ov_chs_m = [(e["h"], ci["c"]) for e in grp_he for ci in e["ch_info"]]
                        u_m = [ci["uid"] for e in grp_he for ci in e["ch_info"]]
                        deps_m = [d_u for e in grp_he for d_u in e["deps"]]
                        rs_m = sorted(set().union(*(e["streams"] for e in grp_he)))
                        candidates.append(CircuitCandidate(
                            cid=_next_cid(f"L{l}_bgdn_xhead"),
                            layer=l,
                            sublayer="attn",
                            mixer="bgdn",
                            units=u_m,
                            dep_units=deps_m,
                            heads=hs_m,
                            ov_channels=ov_chs_m,
                            read_streams=rs_m,
                            bank_dof=units_dof(lst, u_m, deps_m, eps=eps),
                            relp_score=sum(ci["relp"] for e in grp_he for ci in e["ch_info"]),
                            bank=bank_l,
                            granularity="cross_head",
                            notes=f"bgdn cross-head h={hs_m}",
                        ))

            else:
                # --- bTGA Frontier Discovery ---
                o_all = tensor_to_np(l_run["o"][:vs], np.float64)    # [B, Tq, H, D]
                ov_all = tensor_to_np(l_run["ov"][:vs], np.float64)  # [B, Tq, H*D]
                btga_head_entries: list[dict[str, Any]] = []

                # Hoist local-input subspace basis `U_loc` once per layer (outside `for h in range(ly.heads)`)
                U_loc_layer: np.ndarray | None = None
                if nr_map_a:
                    local_keys = [k for k in ("in", "pos", "x") if k in nr_map_a]
                    if local_keys:
                        Tq_ov = ov_all.shape[1]
                        X_loc = np.concatenate(
                            [
                                (nr_map_a[k][:, -1:] if (Tq_ov == 1 and nr_map_a[k].shape[1] > 1) else nr_map_a[k]).reshape(-1, lst.d)
                                for k in local_keys
                            ],
                            axis=-1,
                        )
                        try:
                            U_l, S_l, _ = np.linalg.svd(X_loc, full_matrices=False)
                            keep_r = int(np.sum(S_l > 1e-4 * max(float(S_l[0]), 1e-8)))
                            if keep_r > 0:
                                U_loc_layer = U_l[:, : min(keep_r, 16)]
                        except np.linalg.LinAlgError:
                            U_loc_layer = None

                for h in range(ly.heads):
                    active_cs = [
                        c for c in range(ly.head_dim)
                        if float(np.abs(ly.ov[h, c, 2]).max()) > eps
                        and _is_frontier_unit(f"L{l} OV {h}.{c}", l, earliest_live_l)
                    ]
                    if not active_cs:
                        continue

                    # Eject constant-v OV units (local sigmoids!) into local MLP pool
                    attn_cs: list[int] = []
                    for c in active_cs:
                        oc = o_all[:, :, h, c]
                        ovc = ov_all[:, :, h * ly.head_dim + c]
                        v_oc = float(np.var(oc))
                        v_ovc = float(np.var(ovc))
                        if v_oc < 1e-4 * max(v_ovc, 1e-8) and v_ovc > 1e-8:
                            gr = attribute_vector(ly.ov[h, c, 0], nr_map_a, nr_tot_a, read_var_frac=cfg.read_var_frac, W_E=W_E)
                            ejected_local_ov.append((h, c, f"L{l} OV {h}.{c}", [nm for nm, _ in gr]))
                        else:
                            attn_cs.append(c)

                    if not attn_cs:
                        continue

                    # Active Q/K deps for head h
                    deps_h: list[str] = []
                    q_reads_h: list[tuple[str, float]] = []
                    k_reads_h: list[tuple[str, float]] = []
                    for c_q in range(ly.head_dim):
                        if float(np.abs(ly.q[h, c_q]).max()) > eps and float(np.abs(ly.B[h, c_q]).max()) > eps:
                            deps_h.append(f"L{l} Q {h}.{c_q}")
                            q_reads_h.extend(attribute_vector(ly.q[h, c_q], nr_map_a, nr_tot_a, read_var_frac=cfg.read_var_frac, W_E=W_E))
                        if float(np.abs(ly.k[h, c_q]).max()) > eps and float(np.abs(ly.B[h, :, c_q]).max()) > eps:
                            deps_h.append(f"L{l} K {h}.{c_q}")
                            k_reads_h.extend(attribute_vector(ly.k[h, c_q], nr_map_a, nr_tot_a, read_var_frac=cfg.read_var_frac, W_E=W_E))

                    # Attribute OV channels and cluster by (v_stream, gate_regime, M_down write subspace)
                    ch_meta: list[dict[str, Any]] = []
                    for c in attn_cs:
                        uid = f"L{l} OV {h}.{c}"
                        vr = attribute_vector(ly.ov[h, c, 1], nr_map_a, nr_tot_a, read_var_frac=cfg.read_var_frac, W_E=W_E)
                        gr = attribute_vector(ly.ov[h, c, 0], nr_map_a, nr_tot_a, read_var_frac=cfg.read_var_frac, W_E=W_E)
                        g_act = nr_tot_a @ ly.ov[h, c, 0].astype(np.float64)
                        g_sig = 1.0 / (1.0 + np.exp(-np.clip(g_act, -30.0, 30.0)))
                        is_open = float(np.std(g_sig)) < 0.05
                        ch_meta.append({
                            "c": c,
                            "uid": uid,
                            "v_reads": vr,
                            "g_reads": gr,
                            "is_open": is_open,
                            "w_o": ly.ov[h, c, 2].astype(np.float64),
                            "targets": out_targets.get(uid, set()),
                            "relp": _unit_relp(uid),
                        })

                    # Whole-head OV bank + sub-head splits when open/gated, pass-through vs routing, or orthogonal M_down writes exist
                    sub_b: list[tuple[str, list[dict[str, Any]]]] = [("head", ch_meta)]
                    open_ch = [cm for cm in ch_meta if cm["is_open"]]
                    gated_ch = [cm for cm in ch_meta if not cm["is_open"]]
                    if open_ch and gated_ch:
                        sub_b.append(("subhead_open", open_ch))
                        sub_b.append(("subhead_gated", gated_ch))
                    elif len(ch_meta) >= 2:
                        W_m = np.stack([cm["w_o"] for cm in ch_meta], axis=0)
                        cls_m = _cluster_indices_by_subspace(W_m, M_attn, cfg.split_subspace_cos, [cm["targets"] for cm in ch_meta])
                        if len(cls_m) > 1:
                            for idxs in cls_m:
                                sub_b.append(("subhead_split", [ch_meta[i] for i in idxs]))

                    # Mixed-head pass-through vs routing split (uses hoisted layer-level `U_loc_layer`)
                    if len(ch_meta) >= 3 and U_loc_layer is not None and U_loc_layer.shape[1] > 0:
                        pass_ch: list[dict[str, Any]] = []
                        route_ch: list[dict[str, Any]] = []
                        for cm in ch_meta:
                            y_c = ov_all[:, :, h * ly.head_dim + cm["c"]].reshape(-1)
                            yc = y_c - y_c.mean()
                            v_tot = float(np.dot(yc, yc))
                            if v_tot < 1e-12:
                                route_ch.append(cm)
                                continue
                            proj = U_loc_layer @ (U_loc_layer.T @ yc)
                            r2_loc = float(np.dot(proj, proj) / v_tot)
                            if r2_loc >= 0.78:
                                pass_ch.append(cm)
                            elif r2_loc < 0.65:
                                route_ch.append(cm)
                        if pass_ch and route_ch:
                            sub_b.append(("subhead_route", route_ch))
                            sub_b.append(("subhead_pass", pass_ch))

                    btga_dep_dof = units_dof(lst, [], deps_h, eps=eps)
                    n_btga_live = max(1, len(ch_meta))
                    seen_bu: set[tuple[str, ...]] = set()
                    for tag, grp in sub_b:
                        ku = tuple(sorted(cm["uid"] for cm in grp))
                        if ku in seen_bu:
                            continue
                        seen_bu.add(ku)
                        u_list = [cm["uid"] for cm in grp]
                        v_all = [x for cm in grp for x in cm["v_reads"]]
                        g_all = [x for cm in grp for x in cm["g_reads"]]
                        r_streams: list[str] = []
                        for lr in (q_reads_h, k_reads_h, v_all, g_all):
                            for nm_s, _ in lr:
                                if nm_s not in r_streams:
                                    r_streams.append(nm_s)
                        ov_only_dof = units_dof(lst, u_list, eps=eps)
                        prorated_dep = int(round(btga_dep_dof * (len(grp) / float(n_btga_live))))
                        candidates.append(CircuitCandidate(
                            cid=_next_cid(f"L{l}_btga_{tag}"),
                            layer=l,
                            sublayer="attn",
                            mixer="btga",
                            units=u_list,
                            dep_units=list(deps_h),
                            heads=[h],
                            ov_channels=[(h, cm["c"]) for cm in grp],
                            read_streams=r_streams,
                            port_reads={"q": q_reads_h[:4], "k": k_reads_h[:4], "v": v_all[:4], "g": g_all[:4]},
                            bank_dof=max(1, ov_only_dof + prorated_dep),
                            relp_score=sum(cm["relp"] for cm in grp),
                            bank=bank_l,
                            granularity=tag,
                            notes=f"btga {tag} h={h} chs={[cm['c'] for cm in grp]}",
                        ))

                    btga_head_entries.append({
                        "h": h,
                        "ch_meta": ch_meta,
                        "deps": deps_h,
                        "W": np.stack([cm["w_o"] for cm in ch_meta], axis=0),
                        "q_reads": q_reads_h,
                        "k_reads": k_reads_h,
                        "streams": {nm for nm, _ in q_reads_h} | {nm for nm, _ in k_reads_h}
                                   | {nm for cm in ch_meta for nm, _ in cm["v_reads"]}
                                   | {nm for cm in ch_meta for nm, _ in cm["g_reads"]},
                        "targets": set().union(*(cm["targets"] for cm in ch_meta)),
                    })

                # Cross-head bTGA merging (unifies 2-head split lookups like hop2/h8, position_of/h8, kth_one/h8, modadd/h32!)
                if len(btga_head_entries) >= 2:
                    n_bh = len(btga_head_entries)
                    par_b = list(range(n_bh))

                    def _fb(a: int) -> int:
                        while par_b[a] != a:
                            par_b[a] = par_b[par_b[a]]
                            a = par_b[a]
                        return a

                    for i in range(n_bh):
                        for j in range(i + 1, n_bh):
                            ei, ej = btga_head_entries[i], btga_head_entries[j]
                            shared_in = bool(ei["streams"] & ej["streams"]) or (not ei["streams"] and not ej["streams"])
                            cos_w = _subspace_cos(ei["W"], ej["W"], M_attn)
                            ti, tj = ei["targets"] - {"output"}, ej["targets"] - {"output"}
                            # Require write-subspace alignment in M_down or a shared concrete downstream unit (not generic "output")
                            shared_tgt = bool(ti & tj)
                            if shared_in and (cos_w >= cfg.merge_subspace_cos or shared_tgt):
                                ri, rj = _fb(i), _fb(j)
                                if ri != rj:
                                    par_b[rj] = ri

                    mg_b: dict[int, list[dict[str, Any]]] = {}
                    for i in range(n_bh):
                        mg_b.setdefault(_fb(i), []).append(btga_head_entries[i])
                    for grp_bh in mg_b.values():
                        if len(grp_bh) < 2:
                            continue
                        hs_m = [e["h"] for e in grp_bh]
                        ov_chs_m = [(e["h"], cm["c"]) for e in grp_bh for cm in e["ch_meta"]]
                        u_m = [cm["uid"] for e in grp_bh for cm in e["ch_meta"]]
                        deps_m = [du for e in grp_bh for du in e["deps"]]
                        q_m = [x for e in grp_bh for x in e["q_reads"]]
                        k_m = [x for e in grp_bh for x in e["k_reads"]]
                        v_m = [x for e in grp_bh for cm in e["ch_meta"] for x in cm["v_reads"]]
                        g_m = [x for e in grp_bh for cm in e["ch_meta"] for x in cm["g_reads"]]
                        rs_m = sorted(set().union(*(e["streams"] for e in grp_bh)))
                        candidates.append(CircuitCandidate(
                            cid=_next_cid(f"L{l}_btga_xhead"),
                            layer=l,
                            sublayer="attn",
                            mixer="btga",
                            units=u_m,
                            dep_units=deps_m,
                            heads=hs_m,
                            ov_channels=ov_chs_m,
                            read_streams=rs_m,
                            port_reads={"q": q_m[:6], "k": k_m[:6], "v": v_m[:6], "g": g_m[:6]},
                            bank_dof=units_dof(lst, u_m, deps_m, eps=eps),
                            relp_score=sum(cm["relp"] for e in grp_bh for cm in e["ch_meta"]),
                            bank=bank_l,
                            granularity="cross_head",
                            notes=f"btga cross-head h={hs_m}",
                        ))

        # --- C0. Ejected Constant-v OV units (independent of whether layer has MLPs!) ---
        if ejected_local_ov:
            by_er: dict[tuple[str, ...], list[tuple[int, int, str]]] = {}
            for h_e, c_e, u_e, rs_e in ejected_local_ov:
                by_er.setdefault(tuple(sorted(rs_e)), []).append((h_e, c_e, u_e))
            for r_key, grp_e in by_er.items():
                u_e_list = [u for _, _, u in grp_e]
                candidates.append(CircuitCandidate(
                    cid=_next_cid(f"L{l}_constv_ov"),
                    layer=l,
                    sublayer="attn",
                    mixer="mlp",
                    units=u_e_list,
                    ov_channels=[(h_e, c_e) for h_e, c_e, _ in grp_e],
                    read_streams=list(r_key),
                    bank_dof=units_dof(lst, u_e_list, eps=eps),
                    relp_score=sum(_unit_relp(u) for u in u_e_list),
                    bank=bank_l,
                    granularity="const_v_local",
                    notes=f"ejected constant-v OV local bank ({len(u_e_list)} units, reads={list(r_key)})",
                ))

        # --- C. Local MLP Frontier Discovery ---
        if r_mlp is not None and ly.mlp.shape[0] > 0:
            nr_map_m, nr_tot_m = build_nr_map_tr(
                lst, run, state.ledger, vs, r_mlp, site_name=site_mlp, router=ly.mlp_router,
            )
            mlp_items: list[dict[str, Any]] = []

            m_alive_idxs = np.flatnonzero(np.abs(ly.mlp[:, 2]).max(axis=-1) > eps).tolist()
            m_frontier = [m for m in m_alive_idxs if _is_frontier_unit(f"L{l} MLP {m}", l, earliest_live_l)]
            # Respect RelP top-k MLP budget on large layers (prevents O(M^2) clustering blowups at 300M!)
            if len(m_frontier) > cfg.top_k_mlp_units and relp_scores is not None:
                m_frontier.sort(key=lambda m: -_unit_relp(f"L{l} MLP {m}"))
                m_frontier = m_frontier[: cfg.top_k_mlp_units]

            if m_frontier:
                mlp_act = tensor_to_np(l_run["mlp"][:vs], np.float64)  # [B, Tq, M]
                for m in m_frontier:
                    uid = f"L{l} MLP {m}"
                    w_o = ly.mlp[m, 2].astype(np.float64)
                    rg = attribute_vector(ly.mlp[m, 0], nr_map_m, nr_tot_m, read_var_frac=cfg.read_var_frac, W_E=W_E)
                    ru = attribute_vector(ly.mlp[m, 1], nr_map_m, nr_tot_m, read_var_frac=cfg.read_var_frac, W_E=W_E)
                    r_set = sorted({nm for nm, _ in rg} | {nm for nm, _ in ru})
                    # Bipolar pole check
                    am = mlp_act[:, :, m]
                    p_hi, p_lo = float(am.max()), float(abs(am.min()))
                    poles_m = [(m, 1)] if p_hi >= p_lo else [(m, -1)]
                    if min(p_hi, p_lo) >= max(0.15, 0.25 * max(p_hi, p_lo)):
                        poles_m = [(m, 1), (m, -1)]
                    mlp_items.append({
                        "m": m,
                        "uid": uid,
                        "reads": r_set,
                        "poles": poles_m,
                        "w_o": w_o,
                        "targets": out_targets.get(uid, set()),
                        "relp": _unit_relp(uid),
                    })

            # Group MLP units by shared read-stream signature, then cluster by M_down write subspace
            by_reads: dict[tuple[str, ...], list[dict[str, Any]]] = {}
            for it in mlp_items:
                by_reads.setdefault(tuple(it["reads"]), []).append(it)

            # Cooperative write-subspace MLP bank across compatible read sets (e.g. SwiGLU bilinear
            # product units reading {a, b} plus a linear-cancellation unit reading {a}, all writing
            # into the same downstream subspace in M_mlp!).
            if len(by_reads) >= 2 and len(mlp_items) >= 2:
                W_all_m = np.stack([it["w_o"] for it in mlp_items], axis=0)
                cls_joint = _cluster_indices_by_subspace(
                    W_all_m, M_mlp, cfg.merge_subspace_cos, [it["targets"] for it in mlp_items],
                )
                for idxs in cls_joint:
                    if len(idxs) < 2:
                        continue
                    sub_its = [mlp_items[i] for i in idxs]
                    read_sets = {tuple(it["reads"]) for it in sub_its}
                    if len(read_sets) < 2:
                        continue
                    # Require non-empty shared read stream across the merged group
                    union_r = sorted(set().union(*(it["reads"] for it in sub_its)))
                    if not union_r:
                        continue
                    ju = [it["uid"] for it in sub_its]
                    candidates.append(CircuitCandidate(
                        cid=_next_cid(f"L{l}_mlp_joint"),
                        layer=l,
                        sublayer="mlp",
                        mixer="mlp",
                        units=ju,
                        mlp_units=[it["m"] for it in sub_its],
                        poles=[p for it in sub_its for p in it["poles"]],
                        read_streams=union_r,
                        bank_dof=units_dof(lst, ju, eps=eps),
                        relp_score=sum(it["relp"] for it in sub_its),
                        bank=bank_l,
                        granularity="mlp_joint",
                        notes=f"mlp write-subspace joint bank ({len(sub_its)} units, reads={union_r})",
                    ))

            for r_key, items in by_reads.items():
                if len(items) == 1:
                    it = items[0]
                    candidates.append(CircuitCandidate(
                        cid=_next_cid(f"L{l}_mlp"),
                        layer=l,
                        sublayer="mlp",
                        mixer="mlp",
                        units=[it["uid"]],
                        mlp_units=[it["m"]],
                        poles=list(it["poles"]),
                        read_streams=list(r_key),
                        bank_dof=units_dof(lst, [it["uid"]], eps=eps),
                        relp_score=it["relp"],
                        bank=bank_l,
                        granularity="mlp_bank",
                        notes=f"mlp bank reads={list(r_key)}",
                    ))
                else:
                    W_it = np.stack([it["w_o"] for it in items], axis=0)
                    cls_it = _cluster_indices_by_subspace(W_it, M_mlp, cfg.merge_subspace_cos, [it["targets"] for it in items])
                    # Emit whole read-signature bank (for cooperative multi-MLP surfaces like bin/sorter/Fourier!)
                    all_u = [it["uid"] for it in items]
                    candidates.append(CircuitCandidate(
                        cid=_next_cid(f"L{l}_mlp_bank"),
                        layer=l,
                        sublayer="mlp",
                        mixer="mlp",
                        units=all_u,
                        mlp_units=[it["m"] for it in items],
                        poles=[p for it in items for p in it["poles"]],
                        read_streams=list(r_key),
                        bank_dof=units_dof(lst, all_u, eps=eps),
                        relp_score=sum(it["relp"] for it in items),
                        bank=bank_l,
                        granularity="mlp_bank",
                        notes=f"mlp cooperative bank ({len(items)} units, reads={list(r_key)})",
                    ))
                    if len(cls_it) > 1:
                        for idxs in cls_it:
                            sub_its = [items[i] for i in idxs]
                            su = [it["uid"] for it in sub_its]
                            candidates.append(CircuitCandidate(
                                cid=_next_cid(f"L{l}_mlp_sub"),
                                layer=l,
                                sublayer="mlp",
                                mixer="mlp",
                                units=su,
                                mlp_units=[it["m"] for it in sub_its],
                                poles=[p for it in sub_its for p in it["poles"]],
                                read_streams=list(r_key),
                                bank_dof=units_dof(lst, su, eps=eps),
                                relp_score=sum(it["relp"] for it in sub_its),
                                bank=bank_l,
                                granularity="mlp_subbank",
                                notes=f"mlp write-cluster ({len(sub_its)} units, reads={list(r_key)})",
                            ))

            # --- D. Coupled `(L attn + L mlp)` Joint Frontier Circuits (anti-FM3 across sublayers!) ---
            # When an attention circuit writes a soft/curved representation and layer `l`'s MLP bank
            # immediately sharpens or decodes it, neither lifts cleanly alone; verifying them jointly
            # with two SiteBridges and combined bank_dof solves soft-attn + cleanup-MLP blocks cleanly.
            if mlp_items:
                attn_cands_l = [
                    c for c in candidates
                    if c.layer == l and c.sublayer == "attn" and c.ov_channels
                    and c.granularity in ("cross_head", "head", "head_dyn", "subhead_route", "subhead_open", "subhead_gated")
                ]
                attn_cands_l.sort(key=lambda c: (-len(c.units), -c.relp_score))
                seen_joint: set[tuple[str, ...]] = set()
                for ac in attn_cands_l[:2]:
                    ac_u_set = set(ac.units)
                    W_ac = np.stack([ly.ov[h_i, c_i, 2].astype(np.float64) for h_i, c_i in ac.ov_channels], axis=0)
                    # Orthonormal basis of attn write subspace
                    try:
                        _, s_ac, Vt_ac = np.linalg.svd(W_ac, full_matrices=False)
                        r_ac = max(1, int(np.sum(s_ac > 1e-4 * max(float(s_ac[0]), 1e-8))))
                        Q_ac = Vt_ac[:r_ac]
                    except np.linalg.LinAlgError:
                        Q_ac = np.zeros((0, lst.d), dtype=np.float64)
                    coupled_mlps: list[dict[str, Any]] = []
                    for it in mlp_items:
                        m_idx = it["m"]
                        has_edge = any(it["uid"] in out_targets.get(u_a, ()) for u_a in ac_u_set)
                        has_align = False
                        if Q_ac.shape[0] > 0:
                            for p_idx in (0, 1):
                                wm = ly.mlp[m_idx, p_idx].astype(np.float64)
                                wn = float(np.linalg.norm(wm))
                                if wn > 1e-6 and float(np.linalg.norm(Q_ac @ wm)) / wn >= 0.22:
                                    has_align = True
                                    break
                        if has_edge or has_align:
                            coupled_mlps.append(it)
                    if coupled_mlps:
                        ju_all = list(ac.units) + [it["uid"] for it in coupled_mlps]
                        jk = tuple(sorted(ju_all))
                        if jk not in seen_joint:
                            seen_joint.add(jk)
                            j_reads = sorted(set(ac.read_streams) | set().union(*(it["reads"] for it in coupled_mlps)))
                            candidates.append(CircuitCandidate(
                                cid=_next_cid(f"L{l}_joint_am"),
                                layer=l,
                                sublayer="joint",
                                mixer=ly.mixer,
                                units=ju_all,
                                dep_units=list(ac.dep_units),
                                heads=list(ac.heads),
                                ov_channels=list(ac.ov_channels),
                                mlp_units=[it["m"] for it in coupled_mlps],
                                poles=[p for it in coupled_mlps for p in it["poles"]],
                                read_streams=j_reads,
                                port_reads=dict(ac.port_reads),
                                bank_dof=units_dof(lst, ju_all, ac.dep_units, eps=eps),
                                relp_score=ac.relp_score + sum(it["relp"] for it in coupled_mlps),
                                bank=bank_l,
                                granularity="joint_attn_mlp",
                                notes=f"coupled L{l} attn({len(ac.ov_channels)})+mlp({len(coupled_mlps)}) circuit",
                            ))

    # Order candidates: earliest layer first, attn before mlp; try cross-head / clean sub-head splits
    # before coarse whole-head fits (anti-FM3: prevents noisy whole-head fits from swallowing clean sub-heads!)
    gran_prio = {
        "router": 0, "nullspace_temp": 0, "cross_head": 1, "mlp_joint": 1,
        "subhead_pos": 2, "subhead_route": 2, "subhead_open": 2, "subhead_gated": 2, "subhead_pass": 2,
        "subhead_recur": 2, "subhead_conv": 2, "const_v_local": 2,
        "mlp_bank": 2,
        "head": 3, "head_dyn": 3, "subhead_split": 4, "mlp_subbank": 4,
        "subhead_chan": 5, "head_full": 5,
        "joint_attn_mlp": 6,
    }
    sub_order = {"router": 0, "attn": 1, "mlp": 2, "joint": 3}
    candidates.sort(key=lambda c: (c.layer, sub_order.get(c.sublayer, 2), gran_prio.get(c.granularity, 5), -c.relp_score))
    return candidates
