"""The canonical frame for etaoin listings, and what each slot is for (docs/etaoin.md, "Gauges and
the canonical frame").

The residual can be written in any orthonormal frame (every read and write rotated alike), so the
disassembler picks one by structure. Every writer group (the constant, the token or value,
position, each layer's mixer and MLP) has a write matrix, and every reader group (each layer's q,
k, bGDN alpha/beta controls, OV gate and v, MLP gate and up reads, Block AttnRes router queries,
and the readout) a read matrix.
By default, unit weights come from the shared RelP attribution engine (`relp.py`), so dead or
readout-orthogonal units do not twist the canonical frame (falling back to forward activation RMS
when the readout is zero or scores are unavailable).

The canonical frame is the rotation that makes all channel matrices as diagonal as possible at once
(Jacobi joint diagonalization, after Cardoso and Souloumiac), so each slot is, as far as one
rotation allows, a line between a few writers and readers. `slot_comments` says, for each slot,
which writers and readers hold the most of their energy or read there.

A frame Q is in the listing's own slot coordinates: pass it to `asm.reframe`, or to
`asm.disassemble` of the model the listing was disassembled from in the model's own coordinates.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

try:
    import numba as _numba

    _HAS_NUMBA = not bool(_numba.config.DISABLE_JIT)
    _njit = _numba.njit(cache=True)
    _njit_par = _numba.njit(parallel=True, fastmath=True, cache=True)
    _prange = _numba.prange
except ImportError:  # pragma: no cover
    _HAS_NUMBA = False

    def _njit(fn):
        return fn

    def _njit_par(fn):
        return fn

    _prange = range

try:
    import triton as _triton
    import triton.language as _tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _triton = None
    _tl = None
    _HAS_TRITON = False

from .asm import EPS, Listing, PreparedListing, Run, disassemble, format_listing, interpret
from tga_algzoo.models.arch import ModelConfig
from tga_algzoo.analysis.relp import relp_attribution
from tga_algzoo.models.tasks import sample_batch, step_generator


def default_frame_samples(cfg: ModelConfig) -> int:
    """Default batch size for canonical-frame measurement.

    Returns 4096 for small AlgZoo/census models, and scales down for wide or long-sequence models
    (large `d_model`, `seq_len`, `mlp_dim`, or `output_size`) so CPU/GPU `interpret` + RelP stay
    within a safe memory budget.
    """
    T = max(1, int(cfg.seq_len))
    L = max(1, int(cfg.n_layers))
    width = max(int(cfg.d_model), int(cfg.mlp_dim), int(cfg.n_heads) * int(cfg.head_dim))
    out_w = int(cfg.output_size) if cfg.readout == "all" else 0
    per_sample = T * max(width * L, out_w)
    if per_sample <= 4096:
        return 4096
    min_n = max(8, 2048 // T)
    return min(4096, max(min_n, (8 * 1024 * 1024) // per_sample))


def inputs(cfg: ModelConfig, n: int | None = None) -> torch.Tensor:
    """The fixed inputs the canonical frame is measured on, for a model's task."""
    n_eff = default_frame_samples(cfg) if n is None else n
    x, _ = sample_batch(cfg.task, cfg.seq_len, n_eff, generator=step_generator(11, 0), input_range=cfg.input_range)
    return x


def _np64(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().to(torch.float64).numpy()


def _compute_slot_imp_weights(meta: list[tuple[str, float]]) -> np.ndarray:
    """Compute non-equalized per-group weights for `slot_imp` from `(kind, raw_weight)` pairs.

    Layer groups keep their raw RelP-squared (or raw energy) weights so a weak 1-unit group
    cannot rival load-bearing OV/MLP groups; embedding writers share a commensurate reference
    weight `e_ref` in proportion to their actual residual energies, and readout receives `e_ref`.
    """
    layer_ws = [w for kind, w in meta if kind == "layer" and math.isfinite(w) and w > 0.0]
    e_ref = max(layer_ws) if layer_ws else 1.0
    emb_tot = sum(w for kind, w in meta if kind == "emb" and math.isfinite(w) and w > 0.0)
    out = np.empty(len(meta), dtype=np.float64)
    for i, (kind, w) in enumerate(meta):
        if not (math.isfinite(w) and w > 0.0):
            out[i] = 0.0
        elif kind == "layer":
            out[i] = w
        elif kind == "emb":
            out[i] = e_ref * (w / emb_tot) if emb_tot > 0.0 else 0.0
        else:  # "out"
            out[i] = e_ref * w
    return out


def _max_channel_matrices(lst: Listing, run: Run) -> int:
    """Upper bound on the number of writer + reader channel matrices for `lst`."""
    n = 1 + sum(1 for s in ("token", "x", "pos") if s in run.writes)
    for ly_cfg in lst.layers:
        n += 1 + (1 if lst.mlp_dim else 0)  # writers: mixer + optional mlp
        n += 4  # readers: q, k, gate, v
        if ly_cfg.mixer in ("bgdn", "bkda"):
            n += 2  # alpha, beta
        if ly_cfg.attn_router is not None:
            n += 1
        if lst.mlp_dim:
            n += 2 + (1 if ly_cfg.mlp_router is not None else 0)
    n += 1 + (1 if lst.readout_router is not None else 0)
    return n


def _iter_channel_matrices_gpu(
    lst: Listing,
    run: Run,
    scores: dict[str, np.ndarray] | None,
    use_relp: bool,
    eff_dev: torch.device,
    vt_dt: torch.dtype,
    prepared: PreparedListing | None,
    *,
    writers_only: bool = False,
):
    """Stream `(is_writer, kind, name, mat_gpu, raw_weight)` one `[d, d]` GPU matrix at a time.

    Yields all writers first, then all readers. Each matrix is normalized in-place to trace 1
    before yielding; invalid/zero matrices are skipped so peak VRAM stays minimal.
    """
    d = lst.d

    def _norm_yield(is_writer: bool, kind: str, name: str, m: torch.Tensor, raw_w: float | None):
        tr = float(torch.diagonal(m).sum().item())
        if math.isfinite(tr) and tr > 0.0 and bool(torch.isfinite(m).all().item()):
            m.div_(tr)
            rw = tr if raw_w is None else raw_w
            return (is_writer, kind, name, m, rw)
        del m
        return None

    def _make_mat_gpu(vecs: np.ndarray | torch.Tensor, imps: np.ndarray) -> tuple[torch.Tensor, float] | None:
        V_t = (
            vecs.to(device=eff_dev, dtype=vt_dt).reshape(-1, d)
            if isinstance(vecs, torch.Tensor)
            else torch.as_tensor(np.ascontiguousarray(vecs), dtype=vt_dt, device=eff_dev).reshape(-1, d)
        )
        imp_t = torch.as_tensor(np.ascontiguousarray(imps), dtype=vt_dt, device=eff_dev).reshape(-1)
        n_t = torch.linalg.vector_norm(V_t, dim=1)
        ok = (n_t > 0) & (imp_t > 0) & torch.isfinite(imp_t) & torch.isfinite(n_t)
        imp_clean = torch.where(ok, imp_t, torch.zeros_like(imp_t))
        imp_max = float(imp_clean.amax().item()) if imp_clean.numel() > 0 else 0.0
        if not (math.isfinite(imp_max) and imp_max > 0.0):
            return None
        imp_rel = imp_clean / imp_max
        raw_w = float(imp_rel.square().sum().item()) * (imp_max * imp_max)
        scale = torch.where(ok, imp_rel / n_t.clamp_min(1e-30), torch.zeros_like(imp_t))
        V_w = V_t * scale.unsqueeze(1)
        return V_w.T @ V_w, raw_w

    # --- Writers ---
    emb_parts = [run.writes[s] for s in ("token", "x", "bias", "pos") if s in run.writes]
    if emb_parts:
        emb = sum(emb_parts[1:], emb_parts[0]).reshape(-1, d).to(device=eff_dev, dtype=vt_dt)
        m_t = emb.mean(0)
        res = _norm_yield(True, "emb", "one", torch.outer(m_t, m_t), None)
        if res is not None:
            yield res
    for s in ("token", "x", "pos"):
        if s in run.writes:
            w = (run.writes[s][0] if s == "pos" else run.writes[s].reshape(-1, d)).to(device=eff_dev, dtype=vt_dt)
            w = w - w.mean(0)
            res = _norm_yield(True, "emb", s, (w.T @ w) / float(len(w)), None)
            if res is not None:
                yield res

    if use_relp:
        assert scores is not None
        for layer, ly_cfg in enumerate(lst.layers):
            lH, lD = ly_cfg.heads, ly_cfg.head_dim
            ov_s = scores["ov"][layer, :lH, :lD]
            built = _make_mat_gpu(ly_cfg.ov[:, :, 2], ov_s)
            if built is not None:
                res = _norm_yield(True, "layer", f"L{layer} {ly_cfg.mixer}", built[0], built[1])
                if res is not None:
                    yield res
            if lst.mlp_dim:
                built = _make_mat_gpu(ly_cfg.mlp[:, 2], scores["mlp"][layer])
                if built is not None:
                    res = _norm_yield(True, "layer", f"L{layer} mlp", built[0], built[1])
                    if res is not None:
                        yield res
        if writers_only:
            return

        # --- Readers (RelP) ---
        for layer, ly_cfg in enumerate(lst.layers):
            lH, lD = ly_cfg.heads, ly_cfg.head_dim
            ov_s = scores["ov"][layer, :lH, :lD]
            reader_specs: list[tuple[str, np.ndarray, np.ndarray]] = [
                (f"L{layer} q", ly_cfg.q, scores["q"][layer, :lH, :lD]),
                (f"L{layer} k", ly_cfg.k, scores["k"][layer, :lH, :lD]),
            ]
            if ly_cfg.mixer == "bgdn":
                reader_specs.append((f"L{layer} alpha", ly_cfg.a_read, scores["alpha"][layer, :lH]))
                reader_specs.append((f"L{layer} beta", ly_cfg.b_read, scores["beta"][layer, :lH]))
            reader_specs.append((f"L{layer} gate", ly_cfg.ov[:, :, 0], ov_s))
            reader_specs.append((f"L{layer} v", ly_cfg.ov[:, :, 1], ov_s))
            if ly_cfg.attn_router is not None:
                reader_specs.append((
                    f"L{layer} attn_router",
                    ly_cfg.attn_router[0],
                    np.array([float(np.linalg.norm(ov_s))], dtype=np.float64),
                ))
            if lst.mlp_dim:
                mlp_s = scores["mlp"][layer]
                reader_specs.append((f"L{layer} mlp gate", ly_cfg.mlp[:, 0], mlp_s))
                reader_specs.append((f"L{layer} up", ly_cfg.mlp[:, 1], mlp_s))
                if ly_cfg.mlp_router is not None:
                    reader_specs.append((
                        f"L{layer} mlp_router",
                        ly_cfg.mlp_router[0],
                        np.array([float(np.linalg.norm(mlp_s))], dtype=np.float64),
                    ))
            for rname, rvecs, rimps in reader_specs:
                built = _make_mat_gpu(rvecs, rimps)
                if built is not None:
                    res = _norm_yield(False, "layer", rname, built[0], built[1])
                    if res is not None:
                        yield res
    else:
        def rms_g(act: torch.Tensor) -> np.ndarray:
            return _np64(act.float().pow(2).reshape(-1, act.shape[-1]).mean(0).sqrt())

        def rms_hd_g(act: torch.Tensor) -> np.ndarray:
            return _np64(act.float().pow(2).reshape(-1, act.shape[-2] * act.shape[-1]).mean(0).sqrt())

        for layer, (ly_cfg, ly) in enumerate(zip(lst.layers, run.layers)):
            if "attn write" in ly:
                w = ly["attn write"].reshape(-1, d).to(device=eff_dev, dtype=vt_dt)
                res = _norm_yield(True, "layer", f"L{layer} {ly_cfg.mixer}", (w.T @ w) / float(len(w)), None)
                if res is not None:
                    yield res
            if "mlp write" in ly:
                w = ly["mlp write"].reshape(-1, d).to(device=eff_dev, dtype=vt_dt)
                res = _norm_yield(True, "layer", f"L{layer} mlp", (w.T @ w) / float(len(w)), None)
                if res is not None:
                    yield res
        if writers_only:
            return

        # --- Readers (fallback RMS; slim_cache-safe) ---
        for layer, (ly_cfg, ly) in enumerate(zip(lst.layers, run.layers)):
            B_row_norm = np.linalg.norm(ly_cfg.B.astype(np.float64), axis=2).reshape(-1)
            B_col_norm = np.linalg.norm(ly_cfg.B.astype(np.float64), axis=1).reshape(-1)
            if "q" in ly and "k" in ly:
                q_rms = rms_hd_g(ly["q"])
                k_rms = rms_hd_g(ly["k"])
            else:
                q_rms = (np.linalg.norm(ly_cfg.q.reshape(-1, d), axis=1) > 0).astype(np.float64)
                k_rms = (np.linalg.norm(ly_cfg.k.reshape(-1, d), axis=1) > 0).astype(np.float64)
            qi = q_rms * B_row_norm
            ki = k_rms * (np.maximum(B_col_norm, 1.0) if ly_cfg.mixer in ("bgdn", "bkda") else B_col_norm)
            oi = rms_g(ly["ov"]) * np.linalg.norm(ly_cfg.ov[:, :, 2].reshape(-1, d), axis=1)
            reader_specs_fb: list[tuple[str, np.ndarray, np.ndarray]] = [
                (f"L{layer} q", ly_cfg.q, qi),
                (f"L{layer} k", ly_cfg.k, ki),
            ]
            if ly_cfg.mixer == "bgdn":
                ai = _np64(ly["alpha"].float().reshape(-1, ly_cfg.heads).std(0))
                bi = _np64(ly["beta"].float().reshape(-1, ly_cfg.heads).std(0))
                reader_specs_fb.append((f"L{layer} alpha", ly_cfg.a_read, ai))
                reader_specs_fb.append((f"L{layer} beta", ly_cfg.b_read, bi))
            elif ly_cfg.mixer == "bkda":
                ai = _np64(ly["alpha"].float().reshape(-1, ly_cfg.heads * ly_cfg.head_dim).std(0))
                bi = _np64(ly["beta"].float().reshape(-1, ly_cfg.heads).std(0))
                reader_specs_fb.append((f"L{layer} alpha", ly_cfg.a_read, ai))
                reader_specs_fb.append((f"L{layer} beta", ly_cfg.b_read, bi))
            reader_specs_fb.append((f"L{layer} gate", ly_cfg.ov[:, :, 0], oi))
            reader_specs_fb.append((f"L{layer} v", ly_cfg.ov[:, :, 1], oi))
            if ly_cfg.attn_router is not None:
                reader_specs_fb.append((
                    f"L{layer} attn_router",
                    ly_cfg.attn_router[0],
                    np.array([float(np.linalg.norm(oi))], dtype=np.float64),
                ))
            if lst.mlp_dim:
                if "mlp" in ly:
                    m_rms = rms_g(ly["mlp"])
                elif "mlp_mu" in ly and "mlp_sd" in ly:
                    m_rms = _np64((ly["mlp_mu"].float().square() + ly["mlp_sd"].float().square()).sqrt())
                else:
                    m_rms = np.ones(lst.mlp_dim, dtype=np.float64)
                mi = m_rms * np.linalg.norm(ly_cfg.mlp[:, 2], axis=1)
                reader_specs_fb.append((f"L{layer} mlp gate", ly_cfg.mlp[:, 0], mi))
                reader_specs_fb.append((f"L{layer} up", ly_cfg.mlp[:, 1], mi))
                if ly_cfg.mlp_router is not None:
                    reader_specs_fb.append((
                        f"L{layer} mlp_router",
                        ly_cfg.mlp_router[0],
                        np.array([float(np.linalg.norm(mi))], dtype=np.float64),
                    ))
            for rname, rvecs, rimps in reader_specs_fb:
                built = _make_mat_gpu(rvecs, rimps)
                if built is not None:
                    res = _norm_yield(False, "layer", rname, built[0], built[1])
                    if res is not None:
                        yield res

    # --- Readout readers ---
    reads_src = prepared.reads if (prepared is not None and prepared.reads.device == eff_dev) else lst.reads
    if lst.out > 1 and lst.reads.any():
        if isinstance(reads_src, torch.Tensor):
            mu_dt = torch.float64 if eff_dev.type == "cuda" else torch.float32
            mu_t = reads_src.reshape(-1, d).mean(dim=0, dtype=mu_dt).to(vt_dt)
        else:
            mu_t = torch.as_tensor(lst.reads.mean(axis=0, dtype=np.float64), dtype=vt_dt, device=eff_dev)
        acc_r = torch.zeros((d, d), dtype=vt_dt, device=eff_dev)
        n_rows = len(lst.reads)
        for i0 in range(0, n_rows, 4096):
            chunk_s = reads_src[i0 : i0 + 4096]
            V_t = (
                chunk_s.to(device=eff_dev, dtype=vt_dt).reshape(-1, d)
                if isinstance(chunk_s, torch.Tensor)
                else torch.as_tensor(np.ascontiguousarray(chunk_s), dtype=vt_dt, device=eff_dev).reshape(-1, d)
            )
            V_t = V_t - mu_t
            n_t = torch.linalg.vector_norm(V_t, dim=1)
            ok = (n_t > 0) & torch.isfinite(n_t)
            scale = torch.where(ok, 1.0 / n_t.clamp_min(1e-30), torch.zeros_like(n_t))
            V_w = V_t * scale.unsqueeze(1)
            acc_r.addmm_(V_w.T, V_w)
        res = _norm_yield(False, "out", "out", acc_r, 1.0)
        if res is not None:
            yield res
    else:
        built = _make_mat_gpu(reads_src, np.ones(len(lst.reads), dtype=np.float64))
        if built is not None:
            res = _norm_yield(False, "out", "out", built[0], 1.0)
            if res is not None:
                yield res
    if lst.readout_router is not None and lst.reads.any():
        built = _make_mat_gpu(lst.readout_router[0], np.ones(1, dtype=np.float64))
        if built is not None:
            res = _norm_yield(False, "out", "readout_router", built[0], 1.0)
            if res is not None:
                yield res


def _channel_matrices_with_meta(
    lst: Listing,
    run: Run,
    *,
    x: torch.Tensor | None = None,
    scores: dict[str, np.ndarray] | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    prepared: PreparedListing | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[tuple[str, float]], list[tuple[str, float]]]:
    """Build trace-1 `(W, R)` channel matrices together with `(kind, raw_weight)` metadata for
    non-equalized `slot_imp` scoring."""
    d = lst.d
    has_bkda = any(ly.mixer == "bkda" for ly in lst.layers)
    if scores is None and x is not None and lst.reads.any() and not has_bkda:
        scores = relp_attribution(lst, x, scalar=(lst.out == 1), dtype=dtype, device=device, prepared=prepared)
    use_relp = (not has_bkda) and scores is not None and any(
        float(scores[k].sum()) > 0.0 for k in ("q", "k", "ov", "mlp", "alpha", "beta")
    )

    eff_dev = (
        torch.device(device)
        if device is not None
        else (
            prepared.device
            if prepared is not None
            else (next(iter(run.resid.values())).device if run.resid else torch.device("cpu"))
        )
    )
    use_gpu_cm = eff_dev.type == "cuda"

    if use_gpu_cm:
        vt_dt = torch.float32 if d >= 128 else torch.float64
        W_out: dict[str, np.ndarray] = {}
        R_out: dict[str, np.ndarray] = {}
        w_meta: list[tuple[str, float]] = []
        r_meta: list[tuple[str, float]] = []
        for is_writer, kind, name, m, raw_w in _iter_channel_matrices_gpu(
            lst, run, scores, use_relp, eff_dev, vt_dt, prepared
        ):
            arr = m.cpu().numpy().astype(np.float64, copy=False)
            del m
            if is_writer:
                W_out[name] = arr
                w_meta.append((kind, raw_w))
            else:
                R_out[name] = arr
                r_meta.append((kind, raw_w))
        return W_out, R_out, w_meta, r_meta

    W_raw: dict[str, tuple[str, np.ndarray, float | None]] = {}
    R_raw: dict[str, tuple[str, np.ndarray, float | None]] = {}
    emb_parts = [run.writes[s] for s in ("token", "x", "bias", "pos") if s in run.writes]
    if emb_parts:
        emb = sum(emb_parts[1:], emb_parts[0]).reshape(-1, d)
        m = _np64(emb.mean(0))
        W_raw["one"] = ("emb", np.outer(m, m), None)
    for s in ("token", "x", "pos"):
        if s in run.writes:
            w = run.writes[s][0] if s == "pos" else run.writes[s].reshape(-1, d)
            w = w - w.mean(0)
            W_raw[s] = ("emb", _np64(w.T @ w) / len(w), None)

    def add_mat(
        dst: dict[str, tuple[str, np.ndarray, float | None]],
        kind: str,
        name: str,
        vecs: np.ndarray,
        imps: np.ndarray,
        raw_override: float | None = None,
    ) -> None:
        V = np.asarray(vecs, dtype=np.float64).reshape(-1, d)
        imp = np.asarray(imps, dtype=np.float64).reshape(-1)
        n = np.linalg.norm(V, axis=1)
        ok = (n > 0) & (imp > 0) & np.isfinite(imp) & np.isfinite(n)
        if not ok.any():
            return
        imp_ok = imp[ok]
        imp_max = float(imp_ok.max())
        if imp_max <= 0.0:
            return
        imp_rel = imp_ok / imp_max
        raw_w = float(np.sum(imp_rel * imp_rel)) * (imp_max * imp_max) if raw_override is None else raw_override
        V = V[ok] / n[ok, None] * imp_rel[:, None]
        dst[name] = (kind, V.T @ V, raw_w)

    if use_relp:
        assert scores is not None
        for layer, ly_cfg in enumerate(lst.layers):
            lH, lD = ly_cfg.heads, ly_cfg.head_dim
            ov_s = scores["ov"][layer, :lH, :lD]
            add_mat(W_raw, "layer", f"L{layer} {ly_cfg.mixer}", ly_cfg.ov[:, :, 2], ov_s)
            if lst.mlp_dim:
                add_mat(W_raw, "layer", f"L{layer} mlp", ly_cfg.mlp[:, 2], scores["mlp"][layer])

            add_mat(R_raw, "layer", f"L{layer} q", ly_cfg.q, scores["q"][layer, :lH, :lD])
            add_mat(R_raw, "layer", f"L{layer} k", ly_cfg.k, scores["k"][layer, :lH, :lD])
            if ly_cfg.mixer == "bgdn":
                add_mat(R_raw, "layer", f"L{layer} alpha", ly_cfg.a_read, scores["alpha"][layer, :lH])
                add_mat(R_raw, "layer", f"L{layer} beta", ly_cfg.b_read, scores["beta"][layer, :lH])
            add_mat(R_raw, "layer", f"L{layer} gate", ly_cfg.ov[:, :, 0], ov_s)
            add_mat(R_raw, "layer", f"L{layer} v", ly_cfg.ov[:, :, 1], ov_s)
            if ly_cfg.attn_router is not None:
                add_mat(R_raw, "layer", f"L{layer} attn_router", ly_cfg.attn_router[0], np.array([float(np.linalg.norm(ov_s))]))
            if lst.mlp_dim:
                mlp_s = scores["mlp"][layer]
                add_mat(R_raw, "layer", f"L{layer} mlp gate", ly_cfg.mlp[:, 0], mlp_s)
                add_mat(R_raw, "layer", f"L{layer} up", ly_cfg.mlp[:, 1], mlp_s)
                if ly_cfg.mlp_router is not None:
                    add_mat(R_raw, "layer", f"L{layer} mlp_router", ly_cfg.mlp_router[0], np.array([float(np.linalg.norm(mlp_s))]))
    else:
        def rms(act: torch.Tensor) -> np.ndarray:   # [B, T, ...] -> flat RMS per channel
            return _np64(act.float().pow(2).reshape(-1, act.shape[-1]).mean(0).sqrt())

        def rms_hd(act: torch.Tensor) -> np.ndarray:  # [B, T, H, D] -> [H * D]
            return _np64(act.float().pow(2).reshape(-1, act.shape[-2] * act.shape[-1]).mean(0).sqrt())

        for layer, (ly_cfg, ly) in enumerate(zip(lst.layers, run.layers)):
            if "attn write" in ly:
                w = ly["attn write"].reshape(-1, d)
                W_raw[f"L{layer} {ly_cfg.mixer}"] = ("layer", _np64(w.T @ w) / len(w), None)
            if "mlp write" in ly:
                w = ly["mlp write"].reshape(-1, d)
                W_raw[f"L{layer} mlp"] = ("layer", _np64(w.T @ w) / len(w), None)

            B_row_norm = np.linalg.norm(ly_cfg.B.astype(np.float64), axis=2).reshape(-1)
            B_col_norm = np.linalg.norm(ly_cfg.B.astype(np.float64), axis=1).reshape(-1)
            if "q" in ly and "k" in ly:
                q_rms = rms_hd(ly["q"])
                k_rms = rms_hd(ly["k"])
            else:
                q_rms = (np.linalg.norm(ly_cfg.q.reshape(-1, d), axis=1) > 0).astype(np.float64)
                k_rms = (np.linalg.norm(ly_cfg.k.reshape(-1, d), axis=1) > 0).astype(np.float64)
            qi = q_rms * B_row_norm
            ki = k_rms * (np.maximum(B_col_norm, 1.0) if ly_cfg.mixer in ("bgdn", "bkda") else B_col_norm)
            oi = rms(ly["ov"]) * np.linalg.norm(ly_cfg.ov[:, :, 2].reshape(-1, d), axis=1)
            add_mat(R_raw, "layer", f"L{layer} q", ly_cfg.q, qi)
            add_mat(R_raw, "layer", f"L{layer} k", ly_cfg.k, ki)
            if ly_cfg.mixer == "bgdn":
                ai = _np64(ly["alpha"].float().reshape(-1, ly_cfg.heads).std(0))
                bi = _np64(ly["beta"].float().reshape(-1, ly_cfg.heads).std(0))
                add_mat(R_raw, "layer", f"L{layer} alpha", ly_cfg.a_read, ai)
                add_mat(R_raw, "layer", f"L{layer} beta", ly_cfg.b_read, bi)
            elif ly_cfg.mixer == "bkda":
                ai = _np64(ly["alpha"].float().reshape(-1, ly_cfg.heads * ly_cfg.head_dim).std(0))
                bi = _np64(ly["beta"].float().reshape(-1, ly_cfg.heads).std(0))
                add_mat(R_raw, "layer", f"L{layer} alpha", ly_cfg.a_read, ai)
                add_mat(R_raw, "layer", f"L{layer} beta", ly_cfg.b_read, bi)
            add_mat(R_raw, "layer", f"L{layer} gate", ly_cfg.ov[:, :, 0], oi)
            add_mat(R_raw, "layer", f"L{layer} v", ly_cfg.ov[:, :, 1], oi)
            if ly_cfg.attn_router is not None:
                add_mat(R_raw, "layer", f"L{layer} attn_router", ly_cfg.attn_router[0], np.array([float(np.linalg.norm(oi))]))
            if lst.mlp_dim:
                if "mlp" in ly:
                    m_rms = rms(ly["mlp"])
                elif "mlp_mu" in ly and "mlp_sd" in ly:
                    m_rms = _np64((ly["mlp_mu"].float().square() + ly["mlp_sd"].float().square()).sqrt())
                else:
                    m_rms = np.ones(lst.mlp_dim, dtype=np.float64)
                mi = m_rms * np.linalg.norm(ly_cfg.mlp[:, 2], axis=1)
                add_mat(R_raw, "layer", f"L{layer} mlp gate", ly_cfg.mlp[:, 0], mi)
                add_mat(R_raw, "layer", f"L{layer} up", ly_cfg.mlp[:, 1], mi)
                if ly_cfg.mlp_router is not None:
                    add_mat(R_raw, "layer", f"L{layer} mlp_router", ly_cfg.mlp_router[0], np.array([float(np.linalg.norm(mi))]))

    if lst.out > 1 and lst.reads.any():
        mu_r = lst.reads.mean(axis=0, dtype=np.float64)
        acc_r = np.zeros((d, d), dtype=np.float64)
        any_ok = False
        for i0 in range(0, len(lst.reads), 4096):
            V_c = np.asarray(lst.reads[i0 : i0 + 4096], dtype=np.float64).reshape(-1, d) - mu_r
            n_c = np.linalg.norm(V_c, axis=1)
            ok_c = (n_c > 0) & np.isfinite(n_c)
            if ok_c.any():
                any_ok = True
                V_u = V_c[ok_c] / n_c[ok_c, None]
                acc_r += V_u.T @ V_u
        if any_ok:
            R_raw["out"] = ("out", acc_r, 1.0)
    else:
        add_mat(R_raw, "out", "out", lst.reads, np.ones(len(lst.reads)), raw_override=1.0)
    if lst.readout_router is not None and lst.reads.any():
        add_mat(R_raw, "out", "readout_router", lst.readout_router[0], np.ones(1), raw_override=1.0)

    def _norm(
        ms: dict[str, tuple[str, np.ndarray, float | None]],
    ) -> tuple[dict[str, np.ndarray], list[tuple[str, float]]]:
        out: dict[str, np.ndarray] = {}
        meta: list[tuple[str, float]] = []
        for k, (kind, v, rw) in ms.items():
            tr = float(np.trace(v))
            if np.isfinite(tr) and tr > 0.0 and np.isfinite(v).all():
                out[k] = v / tr
                meta.append((kind, tr if rw is None else rw))
        return out, meta

    W_out, w_meta = _norm(W_raw)
    R_out, r_meta = _norm(R_raw)
    return W_out, R_out, w_meta, r_meta


def channel_matrices(
    lst: Listing,
    run: Run,
    *,
    x: torch.Tensor | None = None,
    scores: dict[str, np.ndarray] | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    prepared: PreparedListing | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Writers' and readers' d × d matrices, each normalized to trace 1.

    Writers: the constant (the embedding's mean, rank 1), the token or value and position
    (centered), and each layer's mixer (`btga`/`bgdn`) and MLP.
    Readers: each layer's q, k, (bGDN alpha/beta), OV gate and v, MLP gate and up reads, Block
    AttnRes router queries (`attn_router`, `mlp_router`, `readout_router`), and the readout, as
    Σ imp² v̂ v̂ᵀ over unit-length vectors weighted by unit importance.

    When `scores` (or `x`, with a nonzero readout) is given, unit importances come from
    `relp.relp_attribution` (strictly rotation-invariant and scale-invariant), so dead or
    null-space junk units do not distort the canonical frame. Otherwise falls back to forward
    activation RMS weighting.
    """
    W, R, _, _ = _channel_matrices_with_meta(
        lst, run, x=x, scores=scores, dtype=dtype, device=device, prepared=prepared
    )
    return W, R


def _jacobi_numpy(A: np.ndarray, Q: np.ndarray, sweeps: int, gain: float) -> None:
    """Vectorized NumPy fallback for joint diagonalization when numba is not installed."""
    d = A.shape[0]
    for _ in range(sweeps):
        rotated = False
        for p in range(d - 1):
            for q in range(p + 1, d):
                h0 = A[p, p] - A[q, q]
                h1 = 2.0 * A[p, q]
                g00 = float(np.dot(h0, h0))
                g01 = float(np.dot(h0, h1))
                g11 = float(np.dot(h1, h1))
                t = (g00 - g11) * 0.5
                rho = math.hypot(t, g01)
                if not ((rho - t) * 0.5 > gain):
                    continue
                if t >= 0.0:
                    x, y = rho + t, g01
                elif g01 >= 0.0:
                    x, y = g01, rho - t
                else:
                    x, y = -g01, t - rho
                r = math.hypot(x, y)
                c = math.sqrt((x + r) / (2.0 * r))
                s = y / math.sqrt(2.0 * r * (x + r))
                ap, aq = A[:, p].copy(), A[:, q].copy()
                A[:, p] = c * ap + s * aq
                A[:, q] = -s * ap + c * aq
                ap, aq = A[p, :].copy(), A[q, :].copy()
                A[p, :] = c * ap + s * aq
                A[q, :] = -s * ap + c * aq
                qp, qq = Q[:, p].copy(), Q[:, q].copy()
                Q[:, p] = c * qp + s * qq
                Q[:, q] = -s * qp + c * qq
                rotated = True
        if not rotated:
            break


def _jacobi_numpy_rr(A: np.ndarray, Q: np.ndarray, sweeps: int, gain: float, rel_tol: float = 0.0) -> None:
    """Vectorized round-robin tournament Jacobi fallback for large d when numba is unavailable."""
    d = A.shape[0]
    n_even = d if (d & 1) == 0 else d + 1
    half = n_even // 2
    ring = np.arange(n_even, dtype=np.int64)
    idx_d = np.arange(d, dtype=np.int64)
    prev_obj = float(np.sum(A[idx_d, idx_d] ** 2)) if rel_tol > 0.0 else 0.0
    for _ in range(sweeps):
        any_rot = False
        for _rnd in range(n_even - 1):
            p = ring[:half]
            q = ring[n_even - 1 : half - 1 : -1]
            valid = (p < d) & (q < d)
            p, q = p[valid], q[valid]
            h0 = A[p, p] - A[q, q]
            h1 = 2.0 * A[p, q]
            g00 = np.einsum("pk,pk->p", h0, h0)
            g01 = np.einsum("pk,pk->p", h0, h1)
            g11 = np.einsum("pk,pk->p", h1, h1)
            t = (g00 - g11) * 0.5
            rho = np.hypot(t, g01)
            rot = (rho - t) * 0.5 > gain
            if rot.any():
                any_rot = True
                pa, qa = p[rot], q[rot]
                ta, ga, ra = t[rot], g01[rot], rho[rot]
                x = np.where(ta >= 0.0, ra + ta, np.where(ga >= 0.0, ga, -ga))
                y = np.where(ta >= 0.0, ga, np.where(ga >= 0.0, ra - ta, ta - ra))
                r = np.hypot(x, y)
                c = np.sqrt((x + r) / (2.0 * r))
                s = y / np.sqrt(2.0 * r * (x + r))
                c3, s3 = c[:, None, None], s[:, None, None]
                ap, aq = A[pa].copy(), A[qa].copy()
                A[pa] = c3 * ap + s3 * aq
                A[qa] = -s3 * ap + c3 * aq
                c3c, s3c = c[None, :, None], s[None, :, None]
                ap, aq = A[:, pa].copy(), A[:, qa].copy()
                A[:, pa] = c3c * ap + s3c * aq
                A[:, qa] = -s3c * ap + c3c * aq
                qp, qq = Q[:, pa].copy(), Q[:, qa].copy()
                Q[:, pa] = c[None, :] * qp + s[None, :] * qq
                Q[:, qa] = -s[None, :] * qp + c[None, :] * qq
            last_v = ring[-1]
            ring[2:] = ring[1:-1]
            ring[1] = last_v
        if not any_rot:
            break
        if rel_tol > 0.0:
            cur_obj = float(np.sum(A[idx_d, idx_d] ** 2))
            rel_gain = (cur_obj - prev_obj) / max(prev_obj, 1e-300)
            prev_obj = cur_obj
            if rel_gain < rel_tol:
                break


@torch.no_grad()
def _compress_k_cuda(As: list[np.ndarray], max_k: int = 32, *, dt: torch.dtype = torch.float32) -> torch.Tensor:
    """Upload `As` (`[K, d, d]`) to CUDA and compress `K > max_k` via top-`max_k` Gram eigenmodes.
    Returns `[d, d, K_eff]` symmetric tensor on CUDA."""
    dev = torch.device("cuda")
    M = torch.as_tensor(np.ascontiguousarray(np.array(As, dtype=np.float32 if dt == torch.float32 else np.float64)), dtype=dt, device=dev)
    K, d, _ = M.shape
    if K > max_k:
        M_flat = M.reshape(K, d * d)
        G = (M_flat @ M_flat.T).to(torch.float64)
        evals, evecs = torch.linalg.eigh(G)
        k_eff = min(max_k, int((evals > 0.0).sum().item()))
        if k_eff > 0:
            U_top = evecs[:, -k_eff:].to(dt)
            M = (U_top.T @ M_flat).reshape(k_eff, d, d)
            M = 0.5 * (M + M.transpose(-1, -2))
    return M.permute(1, 2, 0).contiguous()


def _compress_k_cpu(As: list[np.ndarray], max_k: int = 32) -> np.ndarray:
    """Compress `As` (`K > max_k`) via top-`max_k` Gram eigenmodes on CPU, returning `[d, d, K_eff]`."""
    M = np.array(As, dtype=np.float64)
    K, d, _ = M.shape
    if K > max_k:
        M_flat = M.reshape(K, d * d)
        G = M_flat @ M_flat.T
        evals, evecs = np.linalg.eigh(G)
        k_eff = min(max_k, int((evals > 0.0).sum()))
        if k_eff > 0:
            U_top = evecs[:, -k_eff:]
            M = (U_top.T @ M_flat).reshape(k_eff, d, d)
            M = 0.5 * (M + np.swapaxes(M, -1, -2))
    return np.ascontiguousarray(np.moveaxis(M, 0, -1))


if _HAS_TRITON:  # pragma: no cover (CUDA-only Triton kernels)

    @_triton.jit
    def _jacobi_angles_kernel(
        A_ptr,
        p_ptr,
        q_ptr,
        c_ptr,
        s_ptr,
        rot_flag_ptr,
        stride_row,
        K,
        gain,
        eps_r,
        BLOCK_K: _tl.constexpr,
    ):
        pid = _tl.program_id(0)
        p = _tl.load(p_ptr + pid).to(_tl.int64)
        q = _tl.load(q_ptr + pid).to(_tl.int64)
        ks = _tl.arange(0, BLOCK_K)
        kmask = ks < K
        app = _tl.load(A_ptr + p * stride_row + p * K + ks, mask=kmask, other=0.0)
        aqq = _tl.load(A_ptr + q * stride_row + q * K + ks, mask=kmask, other=0.0)
        apq = _tl.load(A_ptr + p * stride_row + q * K + ks, mask=kmask, other=0.0)
        h0 = app - aqq
        h1 = 2.0 * apq
        g00 = _tl.sum(h0 * h0, axis=0)
        g01 = _tl.sum(h0 * h1, axis=0)
        g11 = _tl.sum(h1 * h1, axis=0)
        t = (g00 - g11) * 0.5
        at = _tl.abs(t)
        ag = _tl.abs(g01)
        m = _tl.maximum(at, ag)
        m_safe = _tl.where(m > 0.0, m, 1.0)
        rt = t / m_safe
        rg = g01 / m_safe
        rho = _tl.where(m > 0.0, m * _tl.sqrt(rt * rt + rg * rg), 0.0)
        do_rot = (rho - t) * 0.5 > gain
        x = _tl.where(t >= 0.0, rho + t, _tl.where(g01 >= 0.0, g01, -g01))
        y = _tl.where(t >= 0.0, g01, _tl.where(g01 >= 0.0, rho - t, t - rho))
        ax = _tl.abs(x)
        ay = _tl.abs(y)
        mxy = _tl.maximum(ax, ay)
        mxy_safe = _tl.where(mxy > 0.0, mxy, 1.0)
        rx = x / mxy_safe
        ry = y / mxy_safe
        r = _tl.maximum(_tl.where(mxy > 0.0, mxy * _tl.sqrt(rx * rx + ry * ry), 0.0), eps_r)
        xp = _tl.maximum(x + r, eps_r)
        c_rot = _tl.sqrt(xp / (2.0 * r))
        s_rot = y / _tl.sqrt(2.0 * r * xp)
        c = _tl.where(do_rot, c_rot, 1.0)
        s = _tl.where(do_rot, s_rot, 0.0)
        _tl.store(c_ptr + pid, c)
        _tl.store(s_ptr + pid, s)
        _tl.store(rot_flag_ptr, _tl.full((), 1, _tl.int32), mask=do_rot)

    @_triton.jit
    def _jacobi_rotate_rows_kernel(
        A_ptr,
        p_ptr,
        q_ptr,
        c_ptr,
        s_ptr,
        N,
        BLOCK_N: _tl.constexpr,
    ):
        pid_p = _tl.program_id(0)
        s = _tl.load(s_ptr + pid_p)
        if s != 0.0:
            c = _tl.load(c_ptr + pid_p)
            p = _tl.load(p_ptr + pid_p).to(_tl.int64)
            q = _tl.load(q_ptr + pid_p).to(_tl.int64)
            pid_n = _tl.program_id(1)
            offs = pid_n * BLOCK_N + _tl.arange(0, BLOCK_N)
            mask = offs < N
            ap = _tl.load(A_ptr + p * N + offs, mask=mask)
            aq = _tl.load(A_ptr + q * N + offs, mask=mask)
            _tl.store(A_ptr + p * N + offs, c * ap + s * aq, mask=mask)
            _tl.store(A_ptr + q * N + offs, -s * ap + c * aq, mask=mask)

    @_triton.jit
    def _jacobi_rotate_cols_Q_kernel(
        A_ptr,
        QT_ptr,
        p_ptr,
        q_ptr,
        c_ptr,
        s_ptr,
        d,
        K,
        stride_row,
        BLOCK_I: _tl.constexpr,
        BLOCK_K: _tl.constexpr,
    ):
        pid_p = _tl.program_id(0)
        s = _tl.load(s_ptr + pid_p)
        if s != 0.0:
            c = _tl.load(c_ptr + pid_p)
            p = _tl.load(p_ptr + pid_p).to(_tl.int64)
            q = _tl.load(q_ptr + pid_p).to(_tl.int64)
            pid_i = _tl.program_id(1)
            is_ = pid_i * BLOCK_I + _tl.arange(0, BLOCK_I)
            imask = is_ < d
            ks = _tl.arange(0, BLOCK_K)
            kmask = ks < K
            mask2d = imask[:, None] & kmask[None, :]
            is64 = is_.to(_tl.int64)
            base_p = is64[:, None] * stride_row + p * K + ks[None, :]
            base_q = is64[:, None] * stride_row + q * K + ks[None, :]
            ap = _tl.load(A_ptr + base_p, mask=mask2d)
            aq = _tl.load(A_ptr + base_q, mask=mask2d)
            _tl.store(A_ptr + base_p, c * ap + s * aq, mask=mask2d)
            _tl.store(A_ptr + base_q, -s * ap + c * aq, mask=mask2d)
            qp = _tl.load(QT_ptr + p * d + is64, mask=imask)
            qq = _tl.load(QT_ptr + q * d + is64, mask=imask)
            _tl.store(QT_ptr + p * d + is64, c * qp + s * qq, mask=imask)
            _tl.store(QT_ptr + q * d + is64, -s * qp + c * qq, mask=imask)


@torch.no_grad()
def _jacobi_cuda(
    As: list[np.ndarray] | None,
    sweeps: int,
    gain: float,
    *,
    fp32: bool = False,
    rel_tol: float = 0.0,
    max_k: int | None = None,
    A_gpu: torch.Tensor | None = None,
) -> np.ndarray:
    """Vectorized round-robin tournament Jacobi on CUDA (Triton fused kernels + optional CUDA
    graph capture for FP32 large `d`, with exact PyTorch fallback)."""
    dev = torch.device("cuda")
    dt = torch.float32 if fp32 else torch.float64
    eps_r = 1e-30 if fp32 else 1e-300
    if A_gpu is not None:
        A = A_gpu.to(device=dev, dtype=dt).contiguous()
    elif max_k is not None and As is not None and len(As) > max_k:
        A = _compress_k_cuda(As, max_k=max_k, dt=dt)
    else:
        assert As is not None
        A = torch.as_tensor(
            np.ascontiguousarray(np.moveaxis(np.array(As, dtype=np.float32 if fp32 else np.float64), 0, -1)),
            dtype=dt,
            device=dev,
        )  # [d, d, K]
    d, _, K = A.shape
    n_even = d if (d & 1) == 0 else d + 1
    half = n_even // 2
    ring = list(range(n_even))
    # Precompute all round-robin pair schedules on GPU once
    round_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    idx_dt = torch.int32 if (fp32 and _HAS_TRITON) else torch.long
    for _ in range(n_even - 1):
        ps, qs = [], []
        for idx in range(half):
            a, b = ring[idx], ring[n_even - 1 - idx]
            if a < d and b < d:
                ps.append(a)
                qs.append(b)
        round_pairs.append((
            torch.tensor(ps, dtype=idx_dt, device=dev),
            torch.tensor(qs, dtype=idx_dt, device=dev),
        ))
        ring = [ring[0], ring[-1], *ring[1:-1]]

    prev_obj = A.diagonal(dim1=0, dim2=1).pow(2).sum() if rel_tol > 0.0 else None

    if dev.type == "cuda" and fp32 and _HAS_TRITON and K > 0:
        QT = torch.eye(d, dtype=dt, device=dev)
        max_p = max(int(p.numel()) for p, _ in round_pairs)
        c_buf = torch.empty(max_p, dtype=dt, device=dev)
        s_buf = torch.empty(max_p, dtype=dt, device=dev)
        rot_flag = torch.zeros(1, dtype=torch.int32, device=dev)
        BLOCK_K = max(16, int(_triton.next_power_of_2(K)))
        BLOCK_N = 256
        BLOCK_I = 16
        N_row = d * K
        grid_n = _triton.cdiv(N_row, BLOCK_N)
        grid_i = _triton.cdiv(d, BLOCK_I)

        def _run_triton_sweep() -> None:
            for p_t, q_t in round_pairs:
                P = int(p_t.numel())
                _jacobi_angles_kernel[(P,)](
                    A, p_t, q_t, c_buf, s_buf, rot_flag, N_row, K, float(gain), float(eps_r), BLOCK_K=BLOCK_K
                )
                _jacobi_rotate_rows_kernel[(P, grid_n)](
                    A, p_t, q_t, c_buf, s_buf, N_row, BLOCK_N=BLOCK_N
                )
                _jacobi_rotate_cols_Q_kernel[(P, grid_i)](
                    A, QT, p_t, q_t, c_buf, s_buf, d, K, N_row, BLOCK_I=BLOCK_I, BLOCK_K=BLOCK_K
                )

        graph = None
        for sw in range(sweeps):
            rot_flag.zero_()
            if graph is not None:
                graph.replay()
            else:
                _run_triton_sweep()
            if int(rot_flag.item()) == 0:
                break
            if rel_tol > 0.0 and prev_obj is not None:
                cur_obj = A.diagonal(dim1=0, dim2=1).pow(2).sum()
                rel_gain = float(((cur_obj - prev_obj) / prev_obj.clamp_min(eps_r)).item())
                prev_obj = cur_obj
                if rel_gain < rel_tol:
                    break
            if sw == 0 and sweeps > 2:
                try:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        _run_triton_sweep()
                    graph = g
                except Exception:
                    graph = None

        Q64, R64 = torch.linalg.qr(QT.T.to(torch.float64))
        signs = torch.sign(torch.diagonal(R64))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        return (Q64 * signs.unsqueeze(0)).cpu().numpy()

    Q = torch.eye(d, dtype=dt, device=dev)
    for _ in range(sweeps):
        sweep_rot = torch.zeros((), dtype=torch.bool, device=dev)
        for p, q in round_pairs:
            h0 = A[p, p] - A[q, q]       # [P, K]
            h1 = 2.0 * A[p, q]           # [P, K]
            g00 = (h0 * h0).sum(dim=-1)
            g01 = (h0 * h1).sum(dim=-1)
            g11 = (h1 * h1).sum(dim=-1)
            t = (g00 - g11) * 0.5
            rho = torch.hypot(t, g01)
            rot = (rho - t) * 0.5 > gain
            sweep_rot |= rot.any()
            x = torch.where(t >= 0.0, rho + t, torch.where(g01 >= 0.0, g01, -g01))
            y = torch.where(t >= 0.0, g01, torch.where(g01 >= 0.0, rho - t, t - rho))
            r = torch.hypot(x, y).clamp_min(eps_r)
            denom = (2.0 * r * (x + r).clamp_min(eps_r)).sqrt()
            c_rot = ((x + r).clamp_min(0.0) / (2.0 * r)).sqrt()
            s_rot = y / denom
            c = torch.where(rot, c_rot, torch.ones_like(c_rot))
            s = torch.where(rot, s_rot, torch.zeros_like(s_rot))
            c3, s3 = c[:, None, None], s[:, None, None]
            ap, aq = A[p], A[q]
            A[p] = c3 * ap + s3 * aq
            A[q] = -s3 * ap + c3 * aq
            c3c, s3c = c[None, :, None], s[None, :, None]
            ap, aq = A[:, p], A[:, q]
            A[:, p] = c3c * ap + s3c * aq
            A[:, q] = -s3c * ap + c3c * aq
            qp, qq = Q[:, p], Q[:, q]
            Q[:, p] = c[None, :] * qp + s[None, :] * qq
            Q[:, q] = -s[None, :] * qp + c[None, :] * qq
        if not bool(sweep_rot.item()):
            break
        if rel_tol > 0.0 and prev_obj is not None:
            cur_obj = A.diagonal(dim1=0, dim2=1).pow(2).sum()
            rel_gain = float(((cur_obj - prev_obj) / prev_obj.clamp_min(eps_r)).item())
            prev_obj = cur_obj
            if rel_gain < rel_tol:
                break

    if fp32:
        # QR re-orthogonalization in FP64 eliminates accumulated FP32 drift while preserving Q == I.
        Q64, R64 = torch.linalg.qr(Q.to(torch.float64))
        signs = torch.sign(torch.diagonal(R64))
        signs = torch.where(signs == 0, torch.ones_like(signs), signs)
        return (Q64 * signs.unsqueeze(0)).cpu().numpy()
    return Q.cpu().numpy()


def joint_diagonalize(As: list[np.ndarray], *, sweeps: int = 200, gain: float = 1e-7) -> np.ndarray:
    """The orthogonal Q that makes every symmetric A_k as diagonal as possible at once (maximizing
    Σ_k Σ_i (Qᵀ A_k Q)_ii²), by cyclic Jacobi sweeps with each pair's angle in closed form. A pair
    is rotated only when that raises the objective by more than `gain`, so slots that are already
    jointly diagonal, or interchangeable, stay where they are."""
    d = As[0].shape[0]
    if d >= 128:
        if torch.cuda.is_available():
            return _jacobi_cuda(As, sweeps, gain, fp32=True, rel_tol=1e-4, max_k=32)
        if _HAS_NUMBA:
            A = (
                _compress_k_cpu(As, max_k=32)
                if len(As) > 32
                else np.ascontiguousarray(np.moveaxis(np.array(As, dtype=np.float32), 0, -1))
            )
            return _jacobi_numba_fp32_rr(np.ascontiguousarray(A, dtype=np.float32), sweeps, gain, rel_tol=1e-4)
        A = _compress_k_cpu(As, max_k=32) if len(As) > 32 else np.ascontiguousarray(np.moveaxis(np.array(As, dtype=np.float64), 0, -1))
        Q = np.eye(d, dtype=np.float64)
        _jacobi_numpy_rr(A, Q, sweeps, gain, rel_tol=1e-4)
        return Q
    if d >= 64:
        if _HAS_NUMBA:
            A32 = np.ascontiguousarray(np.moveaxis(np.array(As, dtype=np.float32), 0, -1))
            return _jacobi_numba_fp32_rr(A32, sweeps, gain, rel_tol=1e-6)
        if torch.cuda.is_available():
            return _jacobi_cuda(As, sweeps, gain)
        A = np.ascontiguousarray(np.moveaxis(np.array(As, dtype=np.float64), 0, -1))
        Q = np.eye(d, dtype=np.float64)
        _jacobi_numpy_rr(A, Q, sweeps, gain)
        return Q
    A = np.ascontiguousarray(np.moveaxis(np.array(As, dtype=np.float64), 0, -1))   # [d, d, K]
    if _HAS_NUMBA:
        QT = np.eye(d, dtype=np.float64)
        _jacobi(A, QT, sweeps, gain, 0.0)
        return np.ascontiguousarray(QT.T)
    Q = np.eye(d, dtype=np.float64)
    _jacobi_numpy(A, Q, sweeps, gain)
    return Q


@_njit_par
def _jacobi_rr_fp32_sweeps(
    A: np.ndarray,
    QT: np.ndarray,
    sweeps: int,
    gain: float,
    rel_tol: float,
    prev_obj: float,
) -> tuple[bool, bool, float]:  # pragma: no cover (compiled)
    """Parallel round-robin FP32 Jacobi sweeps on contiguous `[d, d, K]` in place.

    Each round-robin step computes closed-form angles for `d // 2` pairwise-disjoint `(p, q)`
    pairs, compacts active rotations, then rotates contiguous rows of `A` and `QT` in parallel
    across disjoint pairs and rotates columns of `A` in parallel across independent rows
    (cache-local, zero false sharing).
    """
    d = A.shape[0]
    K = A.shape[2]
    N = d * K
    A2 = A.reshape(d, N)
    n_even = d if (d & 1) == 0 else d + 1
    half = n_even // 2
    ring = np.arange(n_even, dtype=np.int32)
    act_p = np.empty(half, dtype=np.int32)
    act_q = np.empty(half, dtype=np.int32)
    act_c = np.empty(half, dtype=np.float32)
    act_s = np.empty(half, dtype=np.float32)

    ever_rot = False
    stopped = False
    for _ in range(sweeps):
        sweep_rot = False
        for _rnd in range(n_even - 1):
            # Phase 1: closed-form angles in float64 + active pair compaction (<= d//2 pairs).
            n_act = 0
            for idx in range(half):
                p = ring[idx]
                q = ring[n_even - 1 - idx]
                if p < d and q < d:
                    g00 = 0.0
                    g01 = 0.0
                    g11 = 0.0
                    for k in range(K):
                        h0 = float(A[p, p, k]) - float(A[q, q, k])
                        h1 = 2.0 * float(A[p, q, k])
                        g00 += h0 * h0
                        g01 += h0 * h1
                        g11 += h1 * h1
                    t = (g00 - g11) * 0.5
                    at = abs(t)
                    ag = abs(g01)
                    mx = at if at > ag else ag
                    if mx > 0.0:
                        rt = t / mx
                        rg = g01 / mx
                        rho = mx * math.sqrt(rt * rt + rg * rg)
                    else:
                        rho = 0.0
                    if (rho - t) * 0.5 > gain:
                        if t >= 0.0:
                            x = rho + t
                            y = g01
                        elif g01 >= 0.0:
                            x = g01
                            y = rho - t
                        else:
                            x = -g01
                            y = t - rho
                        ax = abs(x)
                        ay = abs(y)
                        mxy = ax if ax > ay else ay
                        if mxy > 0.0:
                            rx = x / mxy
                            ry = y / mxy
                            r = mxy * math.sqrt(rx * rx + ry * ry)
                        else:
                            r = 1e-30
                        if r < 1e-30:
                            r = 1e-30
                        xp = x + r
                        if xp < 1e-30:
                            xp = 1e-30
                        act_p[n_act] = p
                        act_q[n_act] = q
                        act_c[n_act] = np.float32(math.sqrt(xp / (2.0 * r)))
                        act_s[n_act] = np.float32(y / math.sqrt(2.0 * r * xp))
                        n_act += 1

            if n_act > 0:
                sweep_rot = True
                ever_rot = True
                # Phase 2: contiguous 1D row rotations of A2 and QT across disjoint (p, q) pairs.
                for idx in _prange(n_act):
                    p = act_p[idx]
                    q = act_q[idx]
                    c = act_c[idx]
                    s = act_s[idx]
                    for j in range(N):
                        ap = A2[p, j]
                        aq = A2[q, j]
                        A2[p, j] = c * ap + s * aq
                        A2[q, j] = -s * ap + c * aq
                    for i in range(d):
                        qp = QT[p, i]
                        qq = QT[q, i]
                        QT[p, i] = c * qp + s * qq
                        QT[q, i] = -s * qp + c * qq

                # Phase 3: column rotations of A across independent rows i (L1/L2 cache-local).
                for i in _prange(d):
                    for idx in range(n_act):
                        p = act_p[idx]
                        q = act_q[idx]
                        c = act_c[idx]
                        s = act_s[idx]
                        for k in range(K):
                            ap = A[i, p, k]
                            aq = A[i, q, k]
                            A[i, p, k] = c * ap + s * aq
                            A[i, q, k] = -s * ap + c * aq

            # Advance round-robin ring (keep ring[0] fixed).
            last_v = ring[n_even - 1]
            for idx in range(n_even - 1, 1, -1):
                ring[idx] = ring[idx - 1]
            ring[1] = last_v

        if not sweep_rot:
            stopped = True
            break
        if rel_tol > 0.0:
            cur_obj = 0.0
            for i in range(d):
                for k in range(K):
                    v = float(A[i, i, k])
                    cur_obj += v * v
            denom = prev_obj if prev_obj > 1e-30 else 1e-30
            rel_gain = (cur_obj - prev_obj) / denom
            prev_obj = cur_obj
            if rel_gain < rel_tol:
                stopped = True
                break
    return ever_rot, stopped, prev_obj


def _jacobi_numba_fp32_rr(
    A32: np.ndarray,
    sweeps: int,
    gain: float,
    *,
    rel_tol: float = 0.0,
    reorth_every: int = 20,
) -> np.ndarray:
    """Driver for parallel Numba FP32 round-robin Jacobi with periodic FP64 QR re-orthogonalization."""
    d = A32.shape[0]
    QT = np.eye(d, dtype=np.float32)
    prev_obj = float(np.sum(np.diagonal(A32, axis1=0, axis2=1).astype(np.float64) ** 2)) if rel_tol > 0.0 else 0.0
    ever_rot = False
    rem = sweeps
    Q64 = np.eye(d, dtype=np.float64)
    while rem > 0:
        step = min(rem, reorth_every)
        rot_c, stopped, prev_obj = _jacobi_rr_fp32_sweeps(A32, QT, step, float(gain), float(rel_tol), prev_obj)
        rem -= step
        ever_rot = ever_rot or rot_c
        if not ever_rot:
            return np.eye(d, dtype=np.float64)
        Q64, R64 = np.linalg.qr(QT.T.astype(np.float64))
        signs = np.sign(np.diag(R64))
        signs[signs == 0.0] = 1.0
        Q64 *= signs[None, :]
        if stopped or rem <= 0:
            return Q64
        QT[:] = Q64.T.astype(np.float32)
        A32[:] = 0.5 * (A32 + np.swapaxes(A32, 0, 1))
    return Q64


@_njit
def _jacobi(A: np.ndarray, QT: np.ndarray, sweeps: int, gain: float, rel_tol: float = 0.0) -> None:   # pragma: no cover (compiled)
    """Symmetric [d, d, K] cyclic Jacobi sweeps in place, accumulating Q^T with contiguous row updates."""
    d, K = A.shape[0], A.shape[2]
    prev_obj = 0.0
    if rel_tol > 0.0:
        for i in range(d):
            for k in range(K):
                v = A[i, i, k]
                prev_obj += v * v
    for _ in range(sweeps):
        rotated = False
        for p in range(d - 1):
            for q in range(p + 1, d):
                g00, g01, g11 = 0.0, 0.0, 0.0
                for k in range(K):
                    h0, h1 = A[p, p, k] - A[q, q, k], 2.0 * A[p, q, k]
                    g00 += h0 * h0
                    g01 += h0 * h1
                    g11 += h1 * h1
                t = (g00 - g11) * 0.5
                rho = math.hypot(t, g01)
                if not ((rho - t) * 0.5 > gain):
                    continue
                if t >= 0.0:
                    x, y = rho + t, g01
                elif g01 >= 0.0:
                    x, y = g01, rho - t
                else:
                    x, y = -g01, t - rho
                r = math.hypot(x, y)
                c, s = math.sqrt((x + r) / (2.0 * r)), y / math.sqrt(2.0 * r * (x + r))
                for j in range(d):
                    for k in range(K):
                        mp, mq = A[p, j, k], A[q, j, k]
                        A[p, j, k] = c * mp + s * mq
                        A[q, j, k] = -s * mp + c * mq
                for k in range(K):
                    app, apq = A[p, p, k], A[p, q, k]
                    aqp, aqq = A[q, p, k], A[q, q, k]
                    A[p, p, k] = c * app + s * apq
                    v_pq = -s * app + c * apq
                    A[p, q, k] = v_pq
                    A[q, p, k] = v_pq
                    A[q, q, k] = -s * aqp + c * aqq
                for i in range(d):
                    if i != p and i != q:
                        for k in range(K):
                            A[i, p, k] = A[p, i, k]
                            A[i, q, k] = A[q, i, k]
                for i in range(d):
                    qp, qq = QT[p, i], QT[q, i]
                    QT[p, i] = c * qp + s * qq
                    QT[q, i] = -s * qp + c * qq
                rotated = True
        if not rotated:
            break
        if rel_tol > 0.0:
            cur_obj = 0.0
            for i in range(d):
                for k in range(K):
                    v = A[i, i, k]
                    cur_obj += v * v
            denom = prev_obj if prev_obj > 1e-300 else 1e-300
            rel_gain = (cur_obj - prev_obj) / denom
            prev_obj = cur_obj
            if rel_gain < rel_tol:
                break


def _shares(Q: np.ndarray, mats: dict[str, np.ndarray]) -> np.ndarray:
    """[d, K]: each (trace-1) matrix's share on each slot of Q, q_iᵀ A q_i."""
    if not mats:
        return np.zeros((Q.shape[1], 0), dtype=np.float64)
    return (Q * (np.array(list(mats.values())) @ Q)).sum(1).T


def _order(Q: np.ndarray, run: Run, W: dict[str, np.ndarray] | torch.Tensor | np.ndarray, d: int) -> np.ndarray:
    """Slots ordered by their first writer (the earliest writer group holding at least a tenth of
    the slot's writer shares), then by the residual's energy along them, and each signed so the
    residual's mean (or, if that is ~0, its skew) along it is positive."""
    if isinstance(W, np.ndarray):
        if W.shape[1] > 0:
            S = W / np.maximum(W.sum(1, keepdims=True), 1e-300)
            first = np.array([np.flatnonzero(row >= 0.1)[0] if (row >= 0.1).any() else row.argmax() for row in S])
        else:
            first = np.zeros(Q.shape[1], dtype=int)
    elif isinstance(W, torch.Tensor):
        if W.shape[0] > 0:
            n_w = int(W.shape[0])
            Q_w = torch.as_tensor(np.ascontiguousarray(Q), dtype=W.dtype, device=W.device)
            S_g = torch.empty((d, n_w), dtype=W.dtype, device=W.device)
            for i in range(n_w):
                S_g[:, i] = (Q_w * (W[i] @ Q_w)).sum(dim=0)
            S = S_g.cpu().to(torch.float64).numpy()
            S = S / np.maximum(S.sum(1, keepdims=True), 1e-300)
            first = np.array([np.flatnonzero(row >= 0.1)[0] if (row >= 0.1).any() else row.argmax() for row in S])
        else:
            first = np.zeros(Q.shape[1], dtype=int)
    elif W:
        S = _shares(Q, W)
        S = S / np.maximum(S.sum(1, keepdims=True), 1e-300)
        first = np.array([np.flatnonzero(row >= 0.1)[0] if (row >= 0.1).any() else row.argmax() for row in S])
    else:
        first = np.zeros(Q.shape[1], dtype=int)

    # Stream column moments (mean, second moment, centered third moment) per site in PyTorch
    # without materializing a pooled [N_total, d] float64 NumPy copy.
    first_r = next(iter(run.resid.values()))
    dev = first_r.device
    dt = torch.float32 if dev.type == "mps" else torch.float64
    Q_t = torch.as_tensor(np.ascontiguousarray(Q), dtype=dt, device=dev)
    s1 = torch.zeros(d, dtype=dt, device=dev)
    s2 = torch.zeros(d, dtype=dt, device=dev)
    s3 = torch.zeros(d, dtype=dt, device=dev)
    n_tot = 0
    for r in run.resid.values():
        nr = F.rms_norm(r, (d,), None, EPS).reshape(-1, d).to(dt)
        y = nr @ Q_t
        y2 = y * y
        s1 += y.sum(0)
        s2 += y2.sum(0)
        s3 += (y2 * y).sum(0)
        n_tot += y.shape[0]
    inv_n = 1.0 / max(1, n_tot)
    m_t = s1 * inv_n
    e_t = s2 * inv_n
    sk_t = s3 * inv_n - 3.0 * m_t * e_t + 2.0 * m_t * m_t * m_t
    m = m_t.detach().cpu().to(torch.float64).numpy()
    energy = e_t.detach().cpu().to(torch.float64).numpy()
    sk = sk_t.detach().cpu().to(torch.float64).numpy()

    energy = np.nan_to_num(energy, nan=0.0, posinf=0.0, neginf=0.0)
    perm = np.lexsort((-energy, first))
    m, sk = m[perm], sk[perm]
    sign = np.where(np.abs(m) > 1e-3, np.sign(m), np.sign(sk))
    return Q[:, perm] * np.where((sign == 0) | (~np.isfinite(sign)), 1.0, sign)


@torch.no_grad()
def _canonical_frame_with_imp_gpu_packed(
    lst: Listing,
    run: Run,
    *,
    x: torch.Tensor | None,
    scores: dict[str, np.ndarray] | None,
    dtype: torch.dtype | None,
    eff_dev: torch.device,
    prepared: PreparedListing | None,
) -> tuple[np.ndarray, np.ndarray]:
    """GPU-packed `canonical_frame_with_imp` for `d >= 128` on CUDA/MPS using streaming
    block-incremental rank-32 Gram compression (`<= 64` `[d, d]` fp32 matrices on GPU, `<= 256 MB`
    at `d=1024`), on-the-fly overflow-safe `A_raw_sum` accumulation, and a lightweight writer-only
    projection pass for `_order` (zero stored `W_gpu` buffer)."""
    d = lst.d
    has_bkda = any(ly.mixer == "bkda" for ly in lst.layers)
    if scores is None and x is not None and lst.reads.any() and not has_bkda:
        with torch.enable_grad():
            scores = relp_attribution(lst, x, scalar=(lst.out == 1), dtype=dtype, device=eff_dev, prepared=prepared)
    use_relp = (not has_bkda) and scores is not None and any(
        float(scores[k].sum()) > 0.0 for k in ("q", "k", "ov", "mlp", "alpha", "beta")
    )

    k_max = max(1, _max_channel_matrices(lst, run))
    buf_cap = min(64, k_max)
    B_cur = torch.empty((buf_cap, d, d), dtype=torch.float32, device=eff_dev)
    buf_n = 0
    total_k = 0
    n_w = 0

    A_emb = torch.zeros((d, d), dtype=torch.float32, device=eff_dev)
    A_layer = torch.zeros((d, d), dtype=torch.float32, device=eff_dev)
    A_out = torch.zeros((d, d), dtype=torch.float32, device=eff_dev)
    emb_scale = 0.0
    emb_tot = 0.0
    layer_scale = 0.0
    out_scale = 0.0

    def _accum_scaled(dst: torch.Tensor, scale: float, m: torch.Tensor, w: float) -> float:
        if math.isfinite(w) and w > 0.0:
            if scale == 0.0:
                dst.copy_(m)
                return w
            if w > scale:
                dst.mul_(scale / w)
                dst.add_(m)
                return w
            dst.add_(m, alpha=w / scale)
        return scale

    def _compress_inplace(count: int, max_k: int = 32) -> int:
        M_flat = B_cur[:count].reshape(count, d * d)
        G = M_flat @ M_flat.T
        if eff_dev.type == "cuda":
            evals, evecs = torch.linalg.eigh(G.to(torch.float64))
        else:
            evals, evecs = torch.linalg.eigh(G.cpu().to(torch.float64))
        k_eff = min(max_k, int((evals > 0.0).sum().item()))
        if k_eff > 0:
            U_top_T = evecs[:, -k_eff:].T.to(device=eff_dev, dtype=torch.float32).contiguous()
            col_chunk = max(1, (2 * 1024 * 1024) // max(1, 4 * k_eff))
            n_cols = d * d
            for c0 in range(0, n_cols, col_chunk):
                c1 = min(n_cols, c0 + col_chunk)
                tmp = U_top_T @ M_flat[:, c0:c1]
                M_flat[:k_eff, c0:c1].copy_(tmp)
            for i in range(k_eff):
                sym = 0.5 * (B_cur[i] + B_cur[i].T)
                B_cur[i].copy_(sym)
        return k_eff

    for is_writer, kind, _name, m, raw_w in _iter_channel_matrices_gpu(
        lst, run, scores, use_relp, eff_dev, torch.float32, prepared
    ):
        if kind == "layer":
            layer_scale = _accum_scaled(A_layer, layer_scale, m, raw_w)
        elif kind == "emb":
            if math.isfinite(raw_w) and raw_w > 0.0:
                emb_tot += raw_w
            emb_scale = _accum_scaled(A_emb, emb_scale, m, raw_w)
        else:  # "out"
            out_scale = _accum_scaled(A_out, out_scale, m, raw_w)

        if is_writer:
            n_w += 1
        if buf_n >= buf_cap:
            buf_n = _compress_inplace(buf_n, max_k=32)
        B_cur[buf_n].copy_(m)
        del m
        buf_n += 1
        total_k += 1

    if total_k == 0:
        del B_cur, A_emb, A_layer, A_out
        return np.eye(d, dtype=np.float32), np.zeros(d, dtype=np.float64)

    if buf_n > 32:
        buf_n = _compress_inplace(buf_n, max_k=32)

    e_ref = layer_scale if layer_scale > 0.0 else 1.0
    c_emb = (e_ref * emb_scale / emb_tot) if (emb_tot > 0.0 and emb_scale > 0.0) else 0.0
    c_layer = layer_scale
    c_out = e_ref * out_scale
    c_max = max(c_emb, c_layer, c_out)
    A_raw_sum = torch.zeros((d, d), dtype=torch.float32, device=eff_dev)
    if c_max > 0.0:
        if c_emb > 0.0:
            A_raw_sum.add_(A_emb, alpha=c_emb / c_max)
        if c_layer > 0.0:
            A_raw_sum.add_(A_layer, alpha=c_layer / c_max)
        if c_out > 0.0:
            A_raw_sum.add_(A_out, alpha=c_out / c_max)
    del A_emb, A_layer, A_out

    if buf_n == 0:
        Q = np.eye(d, dtype=np.float64)
        del B_cur
    elif eff_dev.type == "cuda":
        A_gpu = B_cur[:buf_n].permute(1, 2, 0).contiguous()
        del B_cur
        Q = _jacobi_cuda(None, 200, 1e-7, fp32=True, rel_tol=1e-4, A_gpu=A_gpu)
        del A_gpu
    else:
        if _HAS_NUMBA:
            A32 = np.ascontiguousarray(B_cur[:buf_n].permute(1, 2, 0).contiguous().cpu().numpy())
            del B_cur
            Q = _jacobi_numba_fp32_rr(A32, 200, 1e-7, rel_tol=1e-4)
        else:
            A_cpu = np.ascontiguousarray(B_cur[:buf_n].permute(1, 2, 0).contiguous().cpu().to(torch.float64).numpy())
            del B_cur
            Q = np.eye(d, dtype=np.float64)
            _jacobi_numpy_rr(A_cpu, Q, 200, 1e-7, rel_tol=1e-4)

    if n_w > 0:
        Q_w = torch.as_tensor(np.ascontiguousarray(Q), dtype=torch.float32, device=eff_dev)
        S_cols: list[torch.Tensor] = []
        for _is_w, _kind, _name, m, _raw_w in _iter_channel_matrices_gpu(
            lst, run, scores, use_relp, eff_dev, torch.float32, prepared, writers_only=True
        ):
            S_cols.append((Q_w * (m @ Q_w)).sum(dim=0))
            del m
        S_writer = (
            torch.stack(S_cols, dim=1).cpu().to(torch.float64).numpy()
            if S_cols
            else np.zeros((d, 0), dtype=np.float64)
        )
    else:
        S_writer = np.zeros((d, 0), dtype=np.float64)

    Q = _order(Q, run, S_writer, d)

    Q_t = torch.as_tensor(np.ascontiguousarray(Q), dtype=torch.float32, device=eff_dev)
    slot_imp = (Q_t * (A_raw_sum @ Q_t)).sum(dim=0).cpu().to(torch.float64).numpy() * c_max
    return Q, slot_imp


def canonical_frame_with_imp(
    lst: Listing,
    x: torch.Tensor,
    *,
    run: Run | None = None,
    scores: dict[str, np.ndarray] | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    prepared: PreparedListing | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute canonical frame `Q` (from trace-1 equalized channel matrices) together with
    non-equalized RelP-weighted per-slot importance `slot_imp = diag(Q^T A_raw_sum Q)`."""
    if run is None:
        run = interpret(lst, x, dtype=dtype, device=device, defer_units=False, prepared=prepared)
    eff_dev = (
        torch.device(device)
        if device is not None
        else (
            prepared.device
            if prepared is not None
            else (next(iter(run.resid.values())).device if run.resid else torch.device("cpu"))
        )
    )
    if lst.d >= 128 and eff_dev.type in ("cuda", "mps"):
        return _canonical_frame_with_imp_gpu_packed(
            lst, run, x=x, scores=scores, dtype=dtype, eff_dev=eff_dev, prepared=prepared
        )
    W, R, w_meta, r_meta = _channel_matrices_with_meta(
        lst, run, x=x, scores=scores, dtype=dtype, device=device, prepared=prepared
    )
    As = [*W.values(), *R.values()]
    if not As:
        return np.eye(lst.d, dtype=np.float32), np.zeros(lst.d, dtype=np.float64)
    Q = joint_diagonalize(As)
    Q = _order(Q, run, W, lst.d)
    weights = _compute_slot_imp_weights([*w_meta, *r_meta])
    A_raw_sum = np.zeros((lst.d, lst.d), dtype=np.float64)
    for w, A in zip(weights, As):
        if w > 0.0:
            A_raw_sum += w * A
    slot_imp = (Q * (A_raw_sum @ Q)).sum(axis=0)
    return Q, slot_imp


def canonical_frame_with_mats(
    lst: Listing,
    x: torch.Tensor,
    *,
    scores: dict[str, np.ndarray] | None = None,
    run: Run | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    prepared: PreparedListing | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute canonical frame `Q` together with rotated `(W_rot, R_rot)` in one pass.

    For `d >= 128`, delegates `Q` to `canonical_frame_with_imp` (using GPU-packed streaming on
    CUDA/MPS) and streams 1D diagonal slot shares `q_i^T A q_i` per writer/reader instead of
    allocating `[K, d, d]` rotated matrices.
    """
    if run is None:
        run = interpret(lst, x, dtype=dtype, device=device, defer_units=False, prepared=prepared)
    eff_dev = (
        torch.device(device)
        if device is not None
        else (
            prepared.device
            if prepared is not None
            else (next(iter(run.resid.values())).device if run.resid else torch.device("cpu"))
        )
    )
    if lst.d >= 128:
        has_bkda = any(ly.mixer == "bkda" for ly in lst.layers)
        if scores is None and x is not None and lst.reads.any() and not has_bkda:
            with torch.enable_grad():
                scores = relp_attribution(
                    lst, x, scalar=(lst.out == 1), dtype=dtype, device=eff_dev, prepared=prepared
                )
        use_relp = (not has_bkda) and scores is not None and any(
            float(scores[k].sum()) > 0.0 for k in ("q", "k", "ov", "mlp", "alpha", "beta")
        )
        Q, _ = canonical_frame_with_imp(
            lst, x, run=run, scores=scores, dtype=dtype, device=eff_dev, prepared=prepared
        )
        vt_dt = torch.float32 if eff_dev.type in ("cuda", "mps") else torch.float64
        W_rot: dict[str, np.ndarray] = {}
        R_rot: dict[str, np.ndarray] = {}
        with torch.no_grad():
            Q_w = torch.as_tensor(np.ascontiguousarray(Q), dtype=vt_dt, device=eff_dev)
            for is_writer, _kind, name, m, _raw_w in _iter_channel_matrices_gpu(
                lst, run, scores, use_relp, eff_dev, vt_dt, prepared
            ):
                share = (Q_w * (m @ Q_w)).sum(dim=0).cpu().to(torch.float64).numpy()
                del m
                if is_writer:
                    W_rot[name] = share
                else:
                    R_rot[name] = share
        return Q, W_rot, R_rot

    W, R = channel_matrices(lst, run, x=x, scores=scores, dtype=dtype, device=device, prepared=prepared)
    As = [*W.values(), *R.values()]
    Q = joint_diagonalize(As) if As else np.eye(lst.d)
    Q = _order(Q, run, W, lst.d)
    all_items = [*W.items(), *R.items()]
    if all_items and eff_dev.type == "cuda":
        Q_t = torch.as_tensor(np.ascontiguousarray(Q), dtype=torch.float64, device=eff_dev)
        M_st = torch.as_tensor(
            np.ascontiguousarray(np.stack([v for _, v in all_items], axis=0)),
            dtype=torch.float64,
            device=eff_dev,
        )
        M_rot = (Q_t.T @ M_st @ Q_t).cpu().numpy()
        n_w = len(W)
        W_rot = {k: M_rot[i] for i, (k, _) in enumerate(all_items[:n_w])}
        R_rot = {k: M_rot[n_w + i] for i, (k, _) in enumerate(all_items[n_w:])}
    else:
        W_rot = {k: Q.T @ v @ Q for k, v in W.items()}
        R_rot = {k: Q.T @ v @ Q for k, v in R.items()}
    return Q, W_rot, R_rot


def canonical_frame(
    lst: Listing,
    x: torch.Tensor,
    *,
    scores: dict[str, np.ndarray] | None = None,
    run: Run | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    prepared: PreparedListing | None = None,
) -> np.ndarray:
    """The rotation whose slots make every writer's write matrix and every reader's read matrix as
    diagonal as possible at once, ordered by first writer, then by the residual's energy, and
    signed so the residual's mean (or skew) along each is positive."""
    return canonical_frame_with_imp(
        lst, x, run=run, scores=scores, dtype=dtype, device=device, prepared=prepared
    )[0]


def slot_map(
    lst: Listing,
    x: torch.Tensor,
    *,
    scores: dict[str, np.ndarray] | None = None,
    run: Run | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
    prepared: PreparedListing | None = None,
) -> tuple[list[str], int, np.ndarray]:
    """For each of the listing's own slots, each writer's and reader's share there: (names,
    number of writers, shares [d, K]); each column sums to 1 over the slots."""
    if run is None:
        run = interpret(lst, x, dtype=dtype, device=device, defer_units=False, prepared=prepared)
    W, R = channel_matrices(lst, run, x=x, scores=scores, dtype=dtype, device=device, prepared=prepared)
    return [*W, *R], len(W), _shares(np.eye(lst.d), {**W, **R})


def _slot_comments_from_mats(
    W: dict[str, np.ndarray],
    R: dict[str, np.ndarray],
    d: int,
    *,
    floor: float | None = None,
    top: int = 4,
) -> str:
    names = [*W, *R]
    n_w = len(W)
    cols = [
        v.astype(np.float64, copy=False) if v.ndim == 1 else np.diag(v).astype(np.float64, copy=False)
        for v in (*W.values(), *R.values())
    ]
    M = np.stack(cols, axis=1) if cols else np.zeros((d, 0), dtype=np.float64)
    floor = min(0.1, 4 / d) if floor is None else floor
    lines = []
    for i, row in enumerate(M):
        best = [k for k in np.argsort(-row, kind="stable") if row[k] >= floor]
        say = [" ".join(f"{names[k]} {row[k]:.2f}" for k in ks[:top]) or "-"
               for ks in ([k for k in best if k < n_w], [k for k in best if k >= n_w])]
        lines.append(f"; (d {i})  w: {say[0]}  r: {say[1]}")
    return "\n".join(lines) + "\n"


def slot_comments(
    lst: Listing,
    x: torch.Tensor,
    *,
    floor: float | None = None,
    top: int = 4,
    scores: dict[str, np.ndarray] | None = None,
    run: Run | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> str:
    """A comment line per slot naming the writers (w) and readers (r) with the most of their energy
    or read there, each at least `floor` (default min(0.1, 4/d)) of its whole."""
    names, n_w, M = slot_map(lst, x, scores=scores, run=run, dtype=dtype, device=device)
    floor = min(0.1, 4 / lst.d) if floor is None else floor
    lines = []
    for i, row in enumerate(M):
        best = [k for k in np.argsort(-row, kind="stable") if row[k] >= floor]
        say = [" ".join(f"{names[k]} {row[k]:.2f}" for k in ks[:top]) or "-"
               for ks in ([k for k in best if k < n_w], [k for k in best if k >= n_w])]
        lines.append(f"; (d {i})  w: {say[0]}  r: {say[1]}")
    return "\n".join(lines) + "\n"


def disassembly(
    model,
    *,
    n_samples: int | None = None,
    x: torch.Tensor | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> str:
    """A model's etaoin source, in the canonical frame with each slot commented (what
    `tga-algzoo disasm` writes)."""
    x = inputs(model.cfg, n_samples) if x is None else x
    own = disassemble(model, np.eye(model.cfg.d_model))
    Q, W_rot, R_rot = canonical_frame_with_mats(own, x, dtype=dtype, device=device)
    lst = disassemble(model, Q)
    return _slot_comments_from_mats(W_rot, R_rot, lst.d) + format_listing(lst)
