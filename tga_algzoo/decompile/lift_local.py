"""Unified local lifter: SwiGLU MLP banks, ejected constant-v OV, dynamic routers, and final readout extraction."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from .. import shrdlu
from ..etaoin import asm, interp
from .discover import compute_router_weights
from .lift_bgdn import _derive_binary_pred_on_stream
from .state import DecompileState, only_last_active
from .types import (
    CircuitCandidate,
    DecompileConfig,
    LiftProposal,
    Stream,
    corr_1d,
    eval_expr_in_env,
    features_from_sym,
    fit_linear_map,
    hole_expr,
    in_set_expr,
    r2_1d,
    r2_multi,
    round_clean,
    slice_env,
    tensor_to_np,
    tok_lit,
)


def _cand_local_delta_tr(
    lst: asm.Listing,
    run: interp.Run,
    cand: CircuitCandidate,
    vs: int,
) -> np.ndarray:
    ly = lst.layers[cand.layer]
    l_run = run.layers[cand.layer]
    total: np.ndarray | None = None
    if cand.ov_channels:
        D = ly.head_dim
        cols = [h * D + c for h, c in cand.ov_channels]
        act = tensor_to_np(l_run["ov"][:vs, :, cols], np.float64)
        W_o = np.stack([ly.ov[h, c, 2].astype(np.float64) for h, c in cand.ov_channels], axis=0)
        total = act @ W_o
    if cand.mlp_units:
        act_m = tensor_to_np(l_run["mlp"][:vs, :, cand.mlp_units], np.float64)
        W_m = np.stack([ly.mlp[m, 2].astype(np.float64) for m in cand.mlp_units], axis=0)
        d_m = act_m @ W_m
        total = d_m if total is None else (total + d_m)
    return total if total is not None else np.zeros((vs, 1, lst.d), dtype=np.float64)


def _derive_1d_curve_proposals(
    s_name: str,
    sv: np.ndarray,
    y_1d: np.ndarray,
) -> list[tuple[Any, str, int | None, str]]:
    """Derive 1D response geometry (`<`, `>`, `between?`, `abs`, `sq`) from `(sv, y_1d)`."""
    xf = sv.ravel().astype(np.float64)
    yf = y_1d.ravel().astype(np.float64)
    if xf.size < 16 or float(np.std(xf)) < 1e-6 or float(np.std(yf)) < 1e-6:
        return []
    out: list[tuple[Any, str, int | None, str]] = []

    # 1. Monotone step `(< s θ)` / `(> s θ)`
    order = np.argsort(xf)
    xs, ys = xf[order], yf[order]
    n = len(xs)
    # Bin into 16 quantile means to read crossing / extremum cleanly
    bins = np.array_split(np.arange(n), min(16, max(4, n // 8)))
    bx = np.array([xs[b].mean() for b in bins])
    by = np.array([ys[b].mean() for b in bins])
    y_lo, y_hi = float(by.min()), float(by.max())
    if y_hi - y_lo > 1e-6:
        mid = 0.5 * (y_lo + y_hi)
        # Find threshold maximizing R^2 of step indicator
        best_step: tuple[float, Any, str] | None = None
        for th in np.quantile(xf, np.linspace(0.10, 0.90, 17)):
            ind = (xf > th).astype(np.float64)
            c = corr_1d(ind, yf)
            if abs(c) >= 0.80 and (best_step is None or abs(c) > best_step[0]):
                op = ">" if c > 0 else "<"
                best_step = (abs(c), [op, s_name, round_clean(float(th))], f"1d-step({op})")
        if best_step is not None:
            out.append((best_step[1], "bool", 2, best_step[2]))

        # 2. Symmetric U-shape (`sq`) vs V-shape (`abs`) around interior extremum `c`
        i_min = int(np.argmin(by))
        i_max = int(np.argmax(by))
        for i_ext, sign_tag in ((i_min, "U"), (i_max, "invU")):
            if 2 <= i_ext <= len(bx) - 3:
                c0 = float(bx[i_ext])
                r_abs = abs(corr_1d(np.abs(xf - c0), yf))
                r_sq = abs(corr_1d((xf - c0) ** 2, yf))
                c_r = round_clean(c0)
                diff_e: Any = s_name if c_r == 0 else ["-", s_name, c_r]
                if max(r_abs, r_sq) >= 0.82:
                    if r_sq >= r_abs + 0.02:
                        out.append((["*", diff_e, diff_e], "real", None, f"1d-{sign_tag}-sq(c={c_r})"))
                    else:
                        out.append((["abs", diff_e], "real", None, f"1d-{sign_tag}-abs(c={c_r})"))
                # Bump/notch `(between? lo s hi)` when sharp interior peak/trough
                above = np.where((by >= mid) if sign_tag == "invU" else (by <= mid))[0]
                if len(above) >= 2 and above[0] > 0 and above[-1] < len(bx) - 1:
                    lo_v = round_clean(float(0.5 * (bx[above[0] - 1] + bx[above[0]])))
                    hi_v = round_clean(float(0.5 * (bx[above[-1]] + bx[above[-1] + 1])))
                    m_b = ((xf >= lo_v) & (xf <= hi_v)).astype(np.float64)
                    if abs(corr_1d(m_b, yf)) >= 0.80:
                        out.append((["between?", lo_v, s_name, hi_v], "bool", 2, f"1d-bump({lo_v},{hi_v})"))
    return out


def _derive_1d_bin_readout(
    sv_tr: np.ndarray,
    logits_tr: np.ndarray,
    s_expr: Any,
    C: int,
) -> tuple[Any, float] | None:
    """Derive `(bin s (vec c1 ... c_{C-1}))` directly from adjacent class-logit crossover points."""
    if C < 2 or C > 32:
        return None
    xf = sv_tr.ravel().astype(np.float64)
    lg = logits_tr.reshape(-1, C).astype(np.float64)
    if xf.size < C * 4 or float(np.std(xf)) < 1e-6:
        return None
    pred = lg.argmax(axis=-1)
    # Check monotonicity of class means along x
    cls_means = []
    seen_cls = []
    for c in range(C):
        mc = pred == c
        if int(mc.sum()) >= 3:
            cls_means.append(float(xf[mc].mean()))
            seen_cls.append(c)
    if len(seen_cls) < 2:
        return None
    diffs = np.diff(cls_means)
    inc = bool(np.all(diffs > 0))
    dec = bool(np.all(diffs < 0))
    if not (inc or dec):
        return None
    x_use = xf if inc else -xf
    x_ex: Any = s_expr if inc else ["-", s_expr]
    # Find crossover cutpoints between consecutive classes
    cuts: list[float | int] = []
    for c in range(C - 1):
        m0 = pred == c
        m1 = pred == (c + 1)
        if m0.any() and m1.any():
            cut = 0.5 * (float(np.quantile(x_use[m0], 0.85)) + float(np.quantile(x_use[m1], 0.15)))
            cuts.append(round_clean(cut))
        elif cuts:
            cuts.append(round_clean(float(cuts[-1]) + 1.0))
        else:
            cuts.append(round_clean(float(np.min(x_use)) - 1.0))
    if not all(float(cuts[i]) < float(cuts[i + 1]) for i in range(len(cuts) - 1)):
        return None
    binned = np.digitize(x_use, np.asarray(cuts, dtype=np.float64))
    ag = float((binned == pred).mean())
    if ag < 0.88:
        return None
    return ["bin", x_ex, ["vec", *cuts]], ag


def lift_local_candidate(
    state: DecompileState,
    run: interp.Run,
    cand: CircuitCandidate,
    x_tr: torch.Tensor,
    M_sqrt: np.ndarray,
    *,
    cfg: DecompileConfig,
) -> list[LiftProposal]:
    """Derive symbolic `shrdlu v4` proposals for an MLP bank, ejected constant-v OV, or dynamic router."""
    lst = state.remainder
    ly = lst.layers[cand.layer]
    vs = int(x_tr.shape[0])
    T = int(x_tr.shape[1])
    C = lst.out
    use_str = bool(state.tokenizer and state.decode_token is not None)
    _tlit = lambda tid: tok_lit(tid, use_str=use_str, decode_token=state.decode_token, encode_token=state.encode_token)

    # --- A. Dynamic Block AttnRes router ---
    if cand.sublayer == "router":
        r_uid = cand.units[0]
        is_attn_r = "attn_router" in r_uid
        rt_pair = ly.attn_router if is_attn_r else ly.mlp_router
        site_r = f"L{cand.layer} {'attn' if is_attn_r else 'mlp'}"
        rw = compute_router_weights(run, site_r, rt_pair, b_slice=slice(0, vs))
        if rw is None or rw.shape[0] < 2:
            return []
        w_last = rw[-1]  # [B, Tq]
        mask_r = w_last > 0.5
        out_r: list[LiftProposal] = []
        for nm in cand.read_streams:
            st = state.ledger.get(nm)
            if st is None:
                continue
            if w_last.shape[1] == 1 and st.sym.shape[1] > 1:
                st_use = Stream(
                    name=st.name, kind=st.kind, expr=st.expr, delta=st.delta,
                    sym=st.sym[:, -1:], domain=st.domain,
                    is_none=(st.is_none[:, -1:] if st.is_none is not None else None),
                    is_pos=st.is_pos, is_pos_clock=st.is_pos_clock,
                )
            else:
                st_use = st
            rp = _derive_binary_pred_on_stream(
                mask_r, st_use, vs, use_str=use_str,
                decode_token=state.decode_token, encode_token=state.encode_token,
                max_set=cfg.max_set_tokens,
            )
            if rp is not None:
                out_r.append(LiftProposal(expr=rp[0], kind="bool", domain=2, notes=f"dynamic router gate on {nm}"))
        return out_r

    # --- B. Final-layer W_U-nullspace temperature scaling bank ---
    if cand.granularity == "nullspace_temp":
        # Nullspace MLPs scale final logits via RMSNorm rho without changing argmax direction.
        # Only emit if final layer and readout has discrete classes.
        return []

    delta_tr = _cand_local_delta_tr(lst, run, cand, vs)
    if float(np.var(delta_tr)) < 1e-10:
        return []
    if only_last_active(lst, cand.layer) and delta_tr.shape[1] > 1:
        delta_tr = delta_tr[:, -1:]
    Tq = delta_tr.shape[1]

    # Top 1D principal direction of delta_tr in M_down metric (for 1D curve & discrete peak analysis)
    flat_m = (delta_tr.reshape(-1, lst.d) @ M_sqrt.T)
    flat_mc = flat_m - flat_m.mean(axis=0, keepdims=True)
    try:
        _, s_pc, Vt_pc = np.linalg.svd(flat_mc, full_matrices=False)
        pc1 = (flat_mc @ Vt_pc[0]).reshape(vs, Tq)
    except np.linalg.LinAlgError:
        pc1 = delta_tr[:, :, 0]

    # Collect attributed parent streams (strictly upstream of `cand`!)
    def _is_upstream_st(st: Stream) -> bool:
        if st.layer < 0:
            return True
        if st.layer < cand.layer:
            return True
        if st.layer == cand.layer and cand.sublayer == "mlp" and st.sublayer == "attn":
            return True
        return False

    parents: list[Stream] = [
        state.ledger[nm] for nm in cand.read_streams
        if nm in state.ledger and nm != "one" and _is_upstream_st(state.ledger[nm])
    ]
    if not parents:
        # Fallback to most recent strictly upstream non-trivial ledger streams if read_streams was empty
        for st in reversed(list(state.ledger.values())):
            if st.name != "one" and st.bank <= cand.bank and _is_upstream_st(st):
                parents.append(st)
                if len(parents) >= 3:
                    break

    proposals: list[LiftProposal] = []
    seen_ex: set[str] = set()

    def _propose(
        ex: Any,
        kind: str,
        dom: int | None = None,
        *,
        notes: str = "",
        score_expr: Any = None,
        feat_mode: str = "auto",
    ) -> None:
        key = shrdlu.format_expr(ex, width=10_000) + f"|{feat_mode}"
        if key in seen_ex:
            return
        seen_ex.add(key)
        proposals.append(LiftProposal(
            expr=ex, kind=kind, domain=dom, notes=notes, score_expr=score_expr, feat_mode=feat_mode,
        ))

    W_U_small: np.ndarray | None = lst.reads.astype(np.float64) if (2 <= C <= 32) else None

    # --- C. 1-Stream Local Geometry ---
    for st in parents[:4]:
        sym = st.sym[:vs, -1:] if (Tq == 1 and st.sym.shape[1] > 1) else st.sym[:vs]
        if sym.shape[:2] != (vs, Tq):
            continue
        if st.kind == "vec" and sym.ndim == 3:
            K = sym.shape[-1]
            _propose(["argmax", st.name], "int", K, notes=f"mlp argmax({st.name})")
            _propose(["argmin", st.name], "int", K, notes=f"mlp argmin({st.name})")
            _propose(["+", st.name], "real", None, notes=f"mlp vec-sum({st.name})")
            if K <= 16 and float(np.max(np.abs(sym - np.rint(sym)))) < 1e-4 and float(sym.min()) >= 0.0 and float(sym.max()) <= 1.0:
                _propose(["int", ["+", st.name]], "int", K + 1, notes=f"mlp vec-int-sum({st.name})")
            _propose(["max", st.name], "real", None, notes=f"mlp vec-max({st.name})")
            _propose(["min", st.name], "real", None, notes=f"mlp vec-min({st.name})")
            # `cumsum` sort when strictly upstream `pos` is in ledger and `st` is a histogram of length C
            pos_st = next((p for p in state.ledger.values() if p.is_pos_clock and _is_upstream_st(p)), None)
            if pos_st is not None and K == C and Tq == T and C <= cfg.max_discrete_table:
                clauses = [[["<", pos_st.name, ["*", ["ref", "_cdf", k], "n"]], k] for k in range(C - 1)]
                clauses.append(["else", C - 1])
                _propose(["let", [["_cdf", ["cumsum", st.name]]], ["cond", *clauses]], "int", C, notes=f"mlp cumsum-sort({st.name})")
            continue

        if sym.ndim != 2:
            continue

        # 1. Identity readout / smooth 1D calibration decoding of an already-known stream
        _propose(st.name, st.kind, st.domain, notes=f"mlp cleanup/pass({st.name})")
        if st.kind == "real" or (st.kind == "int" and (st.domain is None or st.domain >= 3)):
            _propose(st.name, st.kind, st.domain, notes=f"mlp 1d-curve calibration({st.name})", feat_mode="curve")

        # 2. Continuous `real` (and unbounded signed `int`) 1D curves + crossover binning
        if st.kind == "real" or (st.kind == "int" and st.domain is None):
            for ex_c, kd_c, dm_c, nt_c in _derive_1d_curve_proposals(st.name, sym, pc1):
                _propose(ex_c, kd_c, dm_c, notes=nt_c)
            if float(sym.min()) < 0.0 < float(sym.max()):
                _propose(["<", st.name, 0], "bool", 2, notes=f"mlp zero-lt({st.name})")
                _propose([">", st.name, 0], "bool", 2, notes=f"mlp zero-gt({st.name})")
                _propose(["=", st.name, 0], "bool", 2, notes=f"mlp zero-eq({st.name})")
            if cand.layer == lst.n_layers - 1 and W_U_small is not None:
                lg_d = delta_tr @ W_U_small.T
                br = _derive_1d_bin_readout(sym, lg_d, st.name, C)
                if br is not None:
                    _propose(br[0], "int", C, notes=f"mlp 1d-bin({st.name}, ag={br[1]:.2f})")

        # 3. Discrete `int` indicators / token sets / sparse LM votes
        elif st.kind == "int":
            if st.domain is not None and 2 <= st.domain <= cfg.max_discrete_table:
                # Derive binary indicator from pc1 threshold
                for sgn in (1.0, -1.0):
                    z = sgn * pc1
                    thr = float(0.5 * (z.min() + z.max()))
                    bp = _derive_binary_pred_on_stream(
                        z > thr, st, vs, use_str=use_str,
                        decode_token=state.decode_token, encode_token=state.encode_token,
                        max_set=cfg.max_set_tokens,
                    )
                    if bp is not None:
                        _propose(bp[0], "bool", 2, notes=f"mlp discrete-pred({st.name})")
                if cand.layer == lst.n_layers - 1 and W_U_small is not None:
                    lg_d = delta_tr @ W_U_small.T
                    br = _derive_1d_bin_readout(sym, lg_d, st.name, C)
                    if br is not None:
                        _propose(br[0], "int", C, notes=f"mlp int-bin({st.name}, ag={br[1]:.2f})")
            elif st.name == "in" and st.domain is not None and st.domain > cfg.max_discrete_table:
                # Large-vocab sparse token-set detector (LM scale, zero V x V table!)
                iv = np.rint(sym).astype(np.int64)
                for sgn in (1.0, -1.0):
                    z = sgn * pc1
                    q98 = float(np.quantile(z, 0.98))
                    hi_m = z >= q98
                    if int(hi_m.sum()) < 4:
                        continue
                    toks, cnts = np.unique(iv[hi_m], return_counts=True)
                    ord_t = np.argsort(cnts)[::-1]
                    top_ts = [int(toks[i]) for i in ord_t[: cfg.max_set_tokens] if int(cnts[i]) >= 2]
                    if top_ts:
                        pred_t = in_set_expr("in", top_ts, use_str=use_str, decode_token=state.decode_token, encode_token=state.encode_token)
                        # Exact average logit shift on active sites (`W_U @ mean(delta_tr[hi_m])`, O(V*d) float32)
                        sc_v = None
                        if C <= 131072 and len(cand.mlp_units) >= 1 and lst.reads.size > 0:
                            mean_d = delta_tr[hi_m].mean(axis=0).astype(lst.reads.dtype)
                            lg_w = (lst.reads @ mean_d).astype(np.float64)
                            top_o = np.argsort(lg_w)[::-1][: min(8, C)]
                            sd_l = float(np.std(lg_w))
                            mu_l = float(lg_w.mean())
                            sharp_o = [int(t) for t in top_o if float(lg_w[t] - mu_l) > 4.0 * max(sd_l, 1e-6)]
                            if sharp_o:
                                w_mag = round_clean(float(lg_w[sharp_o[0]] - mu_l), 2)
                                sc_v = ["vote", pred_t, ["vec", *(_tlit(t) for t in sharp_o)], w_mag]
                        _propose(pred_t, "bool", 2, notes=f"mlp sparse token-set ({len(top_ts)} toks)", score_expr=sc_v)

        elif st.kind == "bool":
            _propose(["not", st.name], "bool", 2, notes=f"mlp not({st.name})")

    # --- D. 2-Stream Local Geometry (`f(s1, s2)`) ---
    for i in range(min(4, len(parents))):
        for j in range(i + 1, min(4, len(parents))):
            sa, sb = parents[i], parents[j]
            qa = sa.sym[:vs, -1:] if (Tq == 1 and sa.sym.shape[1] > 1) else sa.sym[:vs]
            qb = sb.sym[:vs, -1:] if (Tq == 1 and sb.sym.shape[1] > 1) else sb.sym[:vs]
            if qa.shape[:2] != (vs, Tq) or qb.shape[:2] != (vs, Tq):
                continue

            # Vec indexing `(ref vec idx)`
            if sa.kind == "vec" and sb.kind == "int" and qa.ndim == 3 and qb.ndim == 2 and sa.domain == sb.domain:
                _propose(["ref", sa.name, sb.name], "real", None, notes=f"mlp ref({sa.name},{sb.name})")
                continue
            if sb.kind == "vec" and sa.kind == "int" and qb.ndim == 3 and qa.ndim == 2 and sb.domain == sa.domain:
                _propose(["ref", sb.name, sa.name], "real", None, notes=f"mlp ref({sb.name},{sa.name})")
                continue

            if qa.ndim != 2 or qb.ndim != 2:
                continue

            # Boolean pair
            if sa.kind == "bool" and sb.kind == "bool":
                for op in ("and", "or", "<>", "="):
                    _propose([op, sa.name, sb.name], "bool", 2, notes=f"mlp 2-bool {op}")
            # Bool × Real/Int gating
            elif sa.kind == "bool" and sb.kind in ("real", "int"):
                def_g: Any = 0.0 if sb.kind == "real" else 0
                _propose(["if", sa.name, sb.name, def_g], sb.kind, sb.domain, notes=f"mlp if({sa.name},{sb.name})")
                _propose(["if", ["not", sa.name], sb.name, def_g], sb.kind, sb.domain, notes=f"mlp if(not {sa.name},{sb.name})")
            elif sb.kind == "bool" and sa.kind in ("real", "int"):
                def_g = 0.0 if sa.kind == "real" else 0
                _propose(["if", sb.name, sa.name, def_g], sa.kind, sa.domain, notes=f"mlp if({sb.name},{sa.name})")
                _propose(["if", ["not", sb.name], sa.name, def_g], sa.kind, sa.domain, notes=f"mlp if(not {sb.name},{sa.name})")
            # Real × Real (affine, product, min, max, compare)
            elif sa.kind == "real" and sb.kind == "real":
                _propose(["+", sa.name, sb.name], "real", notes="mlp 2-real +")
                _propose(["-", sa.name, sb.name], "real", notes="mlp 2-real -")
                _propose(["*", sa.name, sb.name], "real", notes="mlp 2-real *")
                _propose(["max", sa.name, sb.name], "real", notes="mlp 2-real max")
                _propose(["min", sa.name, sb.name], "real", notes="mlp 2-real min")
                _propose(["<", sa.name, sb.name], "bool", 2, notes="mlp 2-real <")
            # Int × Int (equality, order, modular harmonic synthesis `(% (+ a b) p)`!)
            elif sa.kind == "int" and sb.kind == "int":
                _propose(["=", sa.name, sb.name], "bool", 2, notes="mlp 2-int =")
                _propose(["<", sa.name, sb.name], "bool", 2, notes="mlp 2-int <")
                _propose(["+", sa.name, sb.name], "int", None, notes="mlp 2-int +")
                _propose(["-", sa.name, sb.name], "int", None, notes="mlp 2-int -")
                if sa.domain is not None and sa.domain == sb.domain and 3 <= sa.domain <= cfg.max_discrete_table:
                    p = int(sa.domain)
                    _propose(["%", ["+", sa.name, sb.name], p], "int", p, notes=f"mlp Z_{p} sum")
                    _propose(["%", ["-", sa.name, sb.name], p], "int", p, notes=f"mlp Z_{p} diff")
                    # Optional none-fallback merge `(if (none? a) b a)`
                    if sa.is_none is not None:
                        _propose(["if", ["none?", sa.name], sb.name, sa.name], "int", p, notes="mlp none-merge")
                    if sb.is_none is not None:
                        _propose(["if", ["none?", sb.name], sa.name, sb.name], "int", p, notes="mlp none-merge")

    # Rank proposals strictly on train split in M_down metric
    scored: list[tuple[float, LiftProposal]] = []
    half = max(1, vs // 2)
    Y0 = delta_tr[:half].reshape(-1, lst.d)
    # Rank proposals on train split in M_down metric (reusing sliced `env_tr` + state AST cache!)
    scored: list[tuple[float, LiftProposal]] = []
    use_split = vs >= 2
    half = vs // 2 if use_split else vs
    Y0 = (delta_tr[:half] if use_split else delta_tr).reshape(-1, lst.d)
    Y1 = (delta_tr[half:] if use_split else delta_tr).reshape(-1, lst.d)
    env_tr = slice_env(state.ledger_env, slice(0, vs)) if state.ledger_env else None
    for prop in proposals:
        sv = state.eval_stream_for_batch(prop.expr, x_tr, env=env_tr)
        if sv is None:
            continue
        sym = sv.data.detach().cpu().numpy().astype(np.float64)
        isn = sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None
        if Tq == 1 and sym.shape[1] > 1:
            sym = sym[:, -1:]
            if isn is not None:
                isn = isn[:, -1:]
        if sym.shape[:2] != (vs, Tq):
            continue
        feats, _, _ = features_from_sym(
            sym, prop.kind, prop.domain if prop.domain is not None else sv.domain, isn,
            max_one_hot=cfg.max_discrete_table, max_features=cfg.max_bridge_features,
            feat_mode=prop.feat_mode, embed_table=lst.embed, is_pos=prop.is_pos,
            fit_slice=(half if use_split else None),
        )
        X0 = (feats[:half] if use_split else feats).reshape(-1, feats.shape[-1])
        X1 = (feats[half:] if use_split else feats).reshape(-1, feats.shape[-1])
        W, b = fit_linear_map(X0, Y0)
        r2_s = r2_multi(Y1, X1 @ W + b, M_sqrt)
        if r2_s >= 0.45:
            scored.append((r2_s, prop))

    scored.sort(key=lambda z: (-z[0], shrdlu.expr_dof(z[1].expr)))
    return [p for _, p in scored[:6]]


def extract_final_readout(
    state: DecompileState,
    base_logits: torch.Tensor,
    x: torch.Tensor,
    vs: int,
    *,
    cfg: DecompileConfig,
) -> tuple[Any, str, float | None, bool]:
    """Derive the final symbolic output expression from verified Ledger streams strictly on `[:vs]`,
    and evaluate agreement / R^2 on held-out `[vs:]`.

    Never uses task recipes or `feeder` masking: if the verified streams cannot cleanly reproduce
    `base_logits` on `[vs:]` (or if significant unexplained remainder units remain), emits an honest
    `(? (from ...) (type ...))` hole (or LM score-vec sum + hole).
    """
    lst = state.orig
    C = lst.out
    B, T = int(x.shape[0]), int(x.shape[1])
    is_scalar = C == 1
    out_type: Any = "real" if is_scalar else ["vec", "out"]

    # Large-vocab LM readout: emit score-vec sum of lifted `(vote ...)` terms + honest hole if remainder lives
    if C > cfg.max_discrete_table:
        score_terms = [c.score_expr for c in state.circuits if c.score_expr is not None]
        from_refs = [c.name for c in state.circuits[-6:]] or (["in"] if lst.vocab is not None else ["x"])
        h_ex = hole_expr(from_refs, out_type)
        if not score_terms:
            return h_ex, "vec", None, False
        if state.remainder_units > 0:
            score_terms.append(h_ex)
        if len(score_terms) == 1:
            return score_terms[0], "vec", None, False
        return ["->", score_terms[0], *[["+", t] for t in score_terms[1:]]], "vec", None, False

    lg_np = tensor_to_np(base_logits, np.float64)
    if is_scalar:
        base_pred = lg_np[..., 0] if lg_np.ndim >= 2 else lg_np
        if lst.readout == "last" and base_pred.ndim == 1:
            base_pred = base_pred[:, None]
    else:
        base_pred = np.argmax(lg_np, axis=-1)
        if lst.readout == "last" and base_pred.ndim == 1:
            base_pred = base_pred[:, None]
    Tq = base_pred.shape[1]

    tr_sl = slice(0, vs)
    va_sl = slice(vs, B)
    W_U = lst.reads.astype(np.float64)

    # Rank verified ledger streams by their direct readout energy ||delta @ W_U.T||
    stream_list: list[tuple[float, Stream]] = []
    for nm, st in state.ledger.items():
        if nm == "one":
            continue
        ds = st.delta[:vs, -1:] if (Tq == 1 and st.delta.shape[1] > 1) else st.delta[:vs]
        if ds.shape[1] != Tq:
            continue
        en = float(np.var(ds.astype(np.float64) @ W_U.T))
        stream_list.append((en, st))
    stream_list.sort(key=lambda z: -z[0])
    live_streams = [st for _, st in stream_list]

    def _sym_sl(st: Stream, sl: slice) -> tuple[np.ndarray, np.ndarray | None]:
        s = st.sym[sl]
        isn = st.is_none[sl] if st.is_none is not None else None
        if Tq == 1 and s.shape[1] > 1:
            s = s[:, -1:]
            if isn is not None:
                isn = isn[:, -1:]
        return s, isn

    def _eval_cand(expr: Any, kind: str) -> tuple[float, float, bool] | None:
        sv = state.eval_stream_for_batch(expr, x)
        if sv is None:
            return None
        arr = sv.data.detach().cpu().numpy().astype(np.float64)
        isn = sv.is_none.detach().cpu().numpy() if sv.is_none is not None else None
        if Tq == 1 and arr.shape[1] > 1:
            arr = arr[:, -1:]
            if isn is not None:
                isn = isn[:, -1:]
        if arr.ndim != 2 or arr.shape != (B, Tq):
            return None
        has_n = isn is not None and bool(np.any(isn))
        if is_scalar:
            s_tr = r2_1d(base_pred[tr_sl], arr[tr_sl])
            s_va = r2_1d(base_pred[va_sl], arr[va_sl])
            return s_tr, s_va, False
        pred = np.rint(np.nan_to_num(arr)).astype(np.int64)
        if has_n:
            pred = np.where(isn, C - 1, pred)
        s_tr = float((pred[tr_sl] == base_pred[tr_sl]).mean())
        s_va = float((pred[va_sl] == base_pred[va_sl]).mean())
        return s_tr, s_va, has_n

    best: tuple[float, int, Any, str, float, bool] | None = None

    def _consider(expr: Any, kind: str) -> None:
        nonlocal best
        res = _eval_cand(expr, kind)
        if res is None:
            return
        s_tr, s_va, has_n = res
        if s_tr < cfg.min_causal_agree:
            return
        dof = shrdlu.expr_dof(expr)
        key = (round(s_tr, 4), -dof)
        if best is None or key > (round(best[0], 4), -best[1]):
            best = (s_tr, dof, expr, kind, s_va, has_n)

    # 1. Single-stream readouts
    for st in live_streams[:8]:
        s_tr, isn_tr = _sym_sl(st, tr_sl)
        if st.kind == "vec" and s_tr.ndim == 3:
            K = s_tr.shape[-1]
            if not is_scalar and K == C:
                _consider(["argmax", st.name], "int")
                _consider(["argmin", st.name], "int")
            if is_scalar:
                _consider(["+", st.name], "real")
                _consider(["max", st.name], "real")
                _consider(["min", st.name], "real")
            else:
                _consider(["int", ["+", st.name]], "int")
                # Check `cumsum` sort if `pos` is present
                pos_st = next((p for p in state.ledger.values() if p.is_pos_clock), None)
                if pos_st is not None and K == C and Tq == T:
                    clauses = [[["<", pos_st.name, ["*", ["ref", "_cdf", k], "n"]], k] for k in range(C - 1)]
                    clauses.append(["else", C - 1])
                    _consider(["let", [["_cdf", ["cumsum", st.name]]], ["cond", *clauses]], "int")
            continue

        if s_tr.ndim != 2:
            continue
        # Only emit a stream directly as output when its type matches the task (avoid raw `real` on discrete tasks!)
        if is_scalar or st.kind in ("int", "bool"):
            _consider(st.name, st.kind)
        if not is_scalar:
            if st.kind == "bool" and C == 2:
                _consider(["not", st.name], "bool")
            if st.kind == "int":
                _consider(["-", st.name, 1], "int")
                _consider(["+", st.name, 1], "int")
                if st.domain is not None and st.domain > C and (st.domain - C) > 0:
                    _consider(["-", st.name, st.domain - C], "int")
            if st.kind in ("real", "int"):
                lg_tr_3 = lg_np[tr_sl]
                if lg_tr_3.ndim == 2:
                    lg_tr_3 = lg_tr_3[:, None, :]
                br = _derive_1d_bin_readout(s_tr, lg_tr_3, st.name, C)
                if br is not None:
                    _consider(br[0], "int")
        else:
            # Affine 1D scalar fit `a * s + b` (handles sign flips and linear calibration!)
            W1, b1 = fit_linear_map(s_tr.ravel()[:, None], base_pred[tr_sl].ravel()[:, None], ridge=1e-9)
            a_c = round_clean(float(W1[0, 0]), 4)
            b_c = round_clean(float(b1[0]), 4)
            ex_aff: Any = st.name if a_c == 1 else (["-", st.name] if a_c == -1 else ["*", a_c, st.name])
            if b_c != 0:
                ex_aff = ["+", ex_aff, b_c]
            _consider(ex_aff, "real")

    # 2. Multi-stream readouts (including general affine scalar combination -> fixes `median/h2_n2`!)
    if best is None and len(live_streams) >= 2:
        top_s = live_streams[:6]
        for i in range(len(top_s)):
            for j in range(i + 1, len(top_s)):
                sa, sb = top_s[i], top_s[j]
                qa_tr, _ = _sym_sl(sa, tr_sl)
                qb_tr, _ = _sym_sl(sb, tr_sl)
                if sa.kind == "vec" and sb.kind == "int" and qa_tr.ndim == 3 and qb_tr.ndim == 2 and sa.domain == sb.domain:
                    if not is_scalar:
                        _consider(["int", ["ref", sa.name, sb.name]], "int")
                        if (not lst.causal) or Tq == 1 or lst.arch != "btga" or lst.pos_embed:
                            len_e: Any = ["cur-len"] if (lst.causal and Tq > 1) else "n"
                            _consider(["int", ["*", ["ref", sa.name, sb.name], len_e]], "int")
                    continue
                if sb.kind == "vec" and sa.kind == "int" and qb_tr.ndim == 3 and qa_tr.ndim == 2 and sb.domain == sa.domain:
                    if not is_scalar:
                        _consider(["int", ["ref", sb.name, sa.name]], "int")
                        if (not lst.causal) or Tq == 1 or lst.arch != "btga" or lst.pos_embed:
                            len_e = ["cur-len"] if (lst.causal and Tq > 1) else "n"
                            _consider(["int", ["*", ["ref", sb.name, sa.name], len_e]], "int")
                    continue
                if qa_tr.ndim != 2 or qb_tr.ndim != 2:
                    continue
                if is_scalar:
                    # General 2-stream affine fit `a*sa + b*sb + c` (handles `0.5*(x + s0)` cleanly!)
                    X2 = np.column_stack([qa_tr.ravel(), qb_tr.ravel()])
                    W2, b2 = fit_linear_map(X2, base_pred[tr_sl].ravel()[:, None], ridge=1e-9)
                    c_a, c_b, c_0 = float(W2[0, 0]), float(W2[1, 0]), float(b2[0])
                    if abs(c_a) > 0.05 and abs(c_b) > 0.05:
                        if abs(c_a - c_b) < 0.03 * max(abs(c_a), abs(c_b)) and abs(c_0) < 0.02:
                            k_s = round_clean(0.5 * (c_a + c_b), 3)
                            ex2: Any = ["+", sa.name, sb.name] if k_s == 1 else ["*", k_s, ["+", sa.name, sb.name]]
                        else:
                            ta = sa.name if round_clean(c_a, 3) == 1 else ["*", round_clean(c_a, 3), sa.name]
                            tb = sb.name if round_clean(c_b, 3) == 1 else ["*", round_clean(c_b, 3), sb.name]
                            ex2 = ["+", ta, tb]
                            if abs(c_0) >= 0.02:
                                ex2 = ["+", ex2, round_clean(c_0, 3)]
                        _consider(ex2, "real")
                    _consider(["max", sa.name, sb.name], "real")
                    _consider(["min", sa.name, sb.name], "real")
                else:
                    if sa.kind == "bool" and sb.kind == "bool" and C == 2:
                        for op in ("and", "or", "<>", "="):
                            _consider([op, sa.name, sb.name], "bool")
                    if sa.kind == "int" and sb.kind == "int":
                        for ex_i in (
                            ["+", sa.name, sb.name],
                            ["-", sa.name, sb.name],
                            ["-", sb.name, sa.name],
                            ["%", ["+", sa.name, sb.name], C],
                            ["max", sa.name, sb.name],
                            ["min", sa.name, sb.name],
                        ):
                            _consider(ex_i, "int")
                        if sa.is_none is not None:
                            _consider(["if", ["none?", sa.name], sb.name, sa.name], "int")
                        if sb.is_none is not None:
                            _consider(["if", ["none?", sb.name], sa.name, sb.name], "int")
                    # General 2-bool -> 3-state cond (any 3-class decision tree over 2 lifted booleans!)
                    if sa.kind == "bool" and sb.kind == "bool" and C == 3:
                        ba_t, _ = _sym_sl(sa, tr_sl)
                        bb_t, _ = _sym_sl(sb, tr_sl)
                        ma = ba_t > 0.5
                        mb = (~ma) & (bb_t > 0.5)
                        mc = (~ma) & (~mb)
                        if ma.any() and mb.any() and mc.any():
                            ca = int(np.bincount(base_pred[tr_sl][ma].ravel(), minlength=3).argmax())
                            cb = int(np.bincount(base_pred[tr_sl][mb].ravel(), minlength=3).argmax())
                            cc = int(np.bincount(base_pred[tr_sl][mc].ravel(), minlength=3).argmax())
                            if len({ca, cb, cc}) == 3:
                                _consider(["cond", [sa.name, ca], [sb.name, cb], ["else", cc]], "int")
                    # Bool × Int -> 3-state cond (e.g. lifted depth + lifted `prefix-any? (< depth 0)`!)
                    if C == 3:
                        for b_st, i_st in ((sa, sb), (sb, sa)):
                            if b_st.kind == "bool" and i_st.kind in ("int", "real"):
                                bv_t, _ = _sym_sl(b_st, tr_sl)
                                iv_t, _ = _sym_sl(i_st, tr_sl)
                                m_b = bv_t > 0.5
                                m_z = (~m_b) & (np.abs(iv_t) < 0.5)
                                m_p = (~m_b) & (iv_t >= 0.5)
                                if m_b.any() and m_z.any() and m_p.any():
                                    cb = int(np.bincount(base_pred[tr_sl][m_b].ravel(), minlength=3).argmax())
                                    cz = int(np.bincount(base_pred[tr_sl][m_z].ravel(), minlength=3).argmax())
                                    cp = int(np.bincount(base_pred[tr_sl][m_p].ravel(), minlength=3).argmax())
                                    if len({cb, cz, cp}) == 3:
                                        _consider(["cond", [b_st.name, cb], [["=", i_st.name, 0], cz], ["else", cp]], "int")

    if best is not None:
        _, _, expr, kind, s_va, has_n = best
        if s_va >= cfg.min_causal_agree:
            return expr, kind, float(s_va), has_n

    # Honest hole fallback: cite only the top verified streams + remaining unlifted inputs
    from_refs = [st.name for st in live_streams[:4]]
    return hole_expr(from_refs, out_type), ("real" if is_scalar else "vec"), None, False
