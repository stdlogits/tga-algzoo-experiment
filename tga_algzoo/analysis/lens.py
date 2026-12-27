"""RelP R-lens, S-lens, bGDN delta-rule unrolling, and bTGA pair credits for etaoin Listings.

Delegates all core math to ``stdlogits/core``:
- ``sprout.diagnostics``: :class:`UnrolledBGDN`, :func:`unroll_bgdn`,
  :func:`bgdn_slot_to_ov_energy`, and :func:`btga_pair_credits`.
- ``relp``: zero-copy :func:`listing_to_spec` adapter producing a :class:`relp.StackSpec`.
- ``rslens``: :func:`rslens.transport.fit_rs_lenses` for RelP-linearized forward (**S-lens**) and
  reverse (**R-lens**) Jacobian transport and residual covariances, plus ``rslens.metric`` for
  :func:`polar_matrix`, :func:`readout_gram`, and :func:`read_metric_matrix`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from relp.spec import (
    AttentionSpec,
    BlockSpec,
    DeltaNetSpec,
    DenseMLPSpec,
    NormSpec,
    RouterSpec,
    StackSpec,
)
from rslens import hessian as rslens_hessian
from rslens import metric as rslens_metric
from rslens import transport as rslens_transport
from sprout.diagnostics import (
    UnrolledBGDN,
    bgdn_slot_to_ov_energy,
    unroll_bgdn,
)
from sprout.diagnostics import btga_pair_credits as _sprout_btga_pair_credits
from sprout.gdn_ops import causal_depthwise_conv, gdn_decay

from tga_algzoo.etaoin import asm
from tga_algzoo.runtime import configure_cuda_backend

EPS = asm.EPS


@torch.no_grad()
def unroll_bgdn_layer(
    ly: asm.Layer,
    r_in: torch.Tensor,
    *,
    eps: float = EPS,
) -> UnrolledBGDN:
    """Unroll one etaoin ``bGDN`` layer via :func:`sprout.diagnostics.unroll_bgdn`."""
    assert ly.mixer == "bgdn"
    dev = r_in.device
    calc_dt = torch.float64 if (r_in.dtype == torch.float64 and dev.type != "mps") else torch.float32
    B, T, d = r_in.shape
    H, D = ly.heads, ly.head_dim
    HD = H * D

    def T_(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(a), dtype=calc_dt, device=dev)

    nr = F.rms_norm(r_in.to(calc_dt), (d,), None, eps)
    W_qkv = torch.cat(
        [
            T_(ly.q.reshape(HD, d)),
            T_(ly.k.reshape(HD, d)),
            T_(ly.ov[:, :, 1].reshape(HD, d)),
        ],
        dim=0,
    )
    qkv_conv = torch.cat(
        [
            T_(ly.q_conv.reshape(HD, -1)),
            T_(ly.k_conv.reshape(HD, -1)),
            T_(ly.v_conv.reshape(HD, -1)),
        ],
        dim=0,
    )
    qkv_pre = causal_depthwise_conv(nr @ W_qkv.T, qkv_conv)
    q_pre, k_pre, v_pre = qkv_pre.split(HD, dim=-1)
    q_act = F.silu(q_pre).reshape(B, T, H, D)
    k_act = F.silu(k_pre).reshape(B, T, H, D)
    v_act = F.silu(v_pre).reshape(B, T, H, D)

    q_u = q_act * torch.rsqrt(q_act.square().sum(dim=-1, keepdim=True) + eps)
    k_u = k_act * torch.rsqrt(k_act.square().sum(dim=-1, keepdim=True) + eps)
    q_routed = torch.matmul(q_u.transpose(1, 2), T_(ly.B))
    k_h = k_u.transpose(1, 2)
    v_h = v_act.transpose(1, 2)

    raw_a = nr @ T_(ly.a_read).T
    raw_b = nr @ T_(ly.b_read).T
    decay = gdn_decay(raw_a, T_(ly.A_log), T_(ly.dt_bias)).transpose(1, 2)
    beta = 2.0 * torch.sigmoid(raw_b).transpose(1, 2)
    g_pre = nr @ T_(ly.ov[:, :, 0].reshape(HD, d)).T

    return unroll_bgdn(q_routed, k_h, v_h, decay, beta, g_pre=g_pre, eps=eps)


@torch.no_grad()
def btga_pair_credits(
    ly: asm.Layer,
    q: torch.Tensor,
    k: torch.Tensor,
    A: torch.Tensor,
    *,
    causal: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact per-``(Q_i, K_j)`` attention-neuron pair credits ``[H, D, D]`` via ``sprout.diagnostics``."""
    assert ly.mixer == "btga"
    B_h = torch.as_tensor(np.ascontiguousarray(ly.B), dtype=q.dtype, device=A.device)
    return _sprout_btga_pair_credits(q, k, A, qk_bilinear=B_h, causal=causal)


def embed_gram(W_E: np.ndarray | torch.Tensor, *, chunk: int = 16384) -> np.ndarray:
    """``[d, d]`` float64 centred embedding Gram ``W_bar_E^T W_bar_E`` via ``rslens.metric.embed_gram``."""
    Wt = W_E if isinstance(W_E, torch.Tensor) else torch.as_tensor(np.ascontiguousarray(W_E), dtype=torch.float64)
    return rslens_metric.embed_gram(Wt, chunk=chunk).cpu().numpy()


def polar_matrix(
    K: np.ndarray,
    gram: np.ndarray,
    sigma_out: np.ndarray,
    *,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """``[d, d]`` float64 zero-tuning Hessian-floored polar whitener via ``rslens.metric.polar_matrix``."""
    Kt = torch.as_tensor(np.ascontiguousarray(K), dtype=torch.float64)
    Gt = torch.as_tensor(np.ascontiguousarray(gram), dtype=torch.float64)
    St = torch.as_tensor(np.ascontiguousarray(sigma_out), dtype=torch.float64)
    return rslens_metric.polar_matrix(Kt, Gt, St, device=device).cpu().numpy()


def readout_gram(W_U: np.ndarray | torch.Tensor, *, chunk: int = 16384) -> np.ndarray:
    """``[d, d]`` float64 centred unembedding Gram ``W_bar_U^T W_bar_U`` via ``rslens.metric.readout_gram``."""
    Wt = W_U if isinstance(W_U, torch.Tensor) else torch.as_tensor(np.ascontiguousarray(W_U), dtype=torch.float64)
    return rslens_metric.readout_gram(Wt, chunk=chunk).cpu().numpy()


def read_metric_matrix(
    J: np.ndarray,
    S_cov: np.ndarray,
    gram: np.ndarray,
    sigma_in: np.ndarray,
    *,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """``[d, d]`` float64 zero-tuning Hessian-floored R-lens read metric via ``rslens.metric.read_metric_matrix``.

    Rescales ``G`` to unit mean diagonal (``tr(G)/d == 1``) so the metric stays strictly
    equivariant under arbitrary orthogonal reframings ``Q``.
    """
    Jt = torch.as_tensor(np.ascontiguousarray(J), dtype=torch.float64)
    St = torch.as_tensor(np.ascontiguousarray(S_cov), dtype=torch.float64)
    Gt = torch.as_tensor(np.ascontiguousarray(gram), dtype=torch.float64)
    Ht = torch.as_tensor(np.ascontiguousarray(sigma_in), dtype=torch.float64)
    # Apply the 1e-4 * mean floor to covariance S_cov for numerical stability on rank-deficient sites,
    # then delegate the Hessian-floored SPD read metric to rslens.metric.read_metric_matrix.
    St = 0.5 * (St + St.T)
    mean_eig = float(St.diagonal().mean().item())
    St_reg = St + max(1e-12, 1e-4 * max(mean_eig, 0.0)) * torch.eye(St.shape[0], dtype=torch.float64)
    G = rslens_metric.read_metric_matrix(Jt, St_reg, Gt, Ht, device=device)
    md = G.diagonal().mean()
    if float(md.item()) > 1e-12:
        G = G / md
    return G.cpu().numpy()


def listing_to_spec(
    lst: asm.Listing,
    prepared: asm.PreparedListing | None = None,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> StackSpec:
    """Zero-copy adapter from an etaoin :class:`Listing` (+ optional :class:`PreparedListing`) to :class:`relp.StackSpec`."""
    if prepared is not None and device is None:
        dev = prepared.device
    else:
        dev = torch.device("cpu") if device is None else torch.device(device)
    if dtype is None:
        dt = prepared.dtype if prepared is not None else torch.float32
    else:
        dt = dtype
    if dev.type == "mps" and dt == torch.float64:
        dt = torch.float32

    use_prep = prepared is not None and prepared.device == dev and prepared.dtype == dt

    def T_(a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=dev)

    L, d = lst.n_layers, lst.d
    use_br = lst.routing_block_size > 0
    K_br = lst.routing_block_size
    unit_norm = NormSpec(weight=None, eps=EPS)

    def _router_spec(
        rt: tuple[np.ndarray, np.ndarray] | None,
        prep_q: torch.Tensor | None = None,
        prep_b: torch.Tensor | None = None,
    ) -> RouterSpec | None:
        if not use_br or rt is None:
            return None
        q_t = prep_q if (use_prep and prep_q is not None) else T_(rt[0])
        b_t = prep_b if (use_prep and prep_b is not None) else T_(rt[1])
        return RouterSpec(query=q_t, bias=b_t, eps=EPS)

    blocks: list[BlockSpec] = []
    for l, ly in enumerate(lst.layers):
        pl = prepared.layers[l] if use_prep and prepared is not None else None
        H, D = ly.heads, ly.head_dim
        lh = list(pl.live_heads) if pl is not None else [h for h in range(H) if ly.ov[h, :, 2].any()]

        mixer: AttentionSpec | DeltaNetSpec | None
        if not lh:
            mixer = None
        elif ly.mixer == "btga":
            Hl = len(lh)
            HlD = Hl * D
            if (
                pl is not None
                and Hl == H
                and pl.W_qg is not None
                and pl.W_kv is not None
                and pl.Wo is not None
                and pl.gamma is not None
                and pl.B is not None
            ):
                wq, w_gate = pl.W_qg.split(HlD, dim=0)
                wk, wv = pl.W_kv.split(HlD, dim=0)
                wo = pl.Wo.T
                gamma_t = pl.gamma
                B_t = pl.B
            else:
                wq = T_(ly.q[lh].reshape(HlD, d))
                wk = T_(ly.k[lh].reshape(HlD, d))
                w_gate = T_(ly.ov[lh, :, 0].reshape(HlD, d))
                wv = T_(ly.ov[lh, :, 1].reshape(HlD, d))
                wo = T_(ly.ov[lh, :, 2].reshape(HlD, d)).T
                gamma_t = T_(ly.gamma[lh])
                B_t = T_(ly.B[lh])
            mixer = AttentionSpec(
                wo=wo,
                n_heads=Hl,
                n_kv_heads=Hl,
                head_dim=D,
                scaling=D**-0.5,
                wq=wq,
                wk=wk,
                wv=wv,
                w_gate=w_gate,
                q_norm=NormSpec(weight=gamma_t, eps=EPS),
                k_norm=unit_norm,
                qk_silu=True,
                B=B_t,
                causal=lst.causal,
            )
        else:
            Hl = len(lh)
            HlD = Hl * D
            if (
                pl is not None
                and pl.W_all_sub is not None
                and pl.W_g_sub is not None
                and pl.Wo_sub is not None
                and pl.qkv_conv_sub is not None
                and pl.A_log_sub is not None
                and pl.dt_bias_sub is not None
                and pl.B_sub is not None
            ):
                w_qkv = pl.W_all_sub[: 3 * HlD]
                w_a = pl.W_all_sub[3 * HlD : 3 * HlD + Hl]
                w_b = pl.W_all_sub[3 * HlD + Hl :]
                w_z = pl.W_g_sub
                w_out = pl.Wo_sub.T
                conv_w = pl.qkv_conv_sub
                A_log_t = pl.A_log_sub
                dt_bias_t = pl.dt_bias_sub
                B_t = pl.B_sub
            else:
                w_qkv = T_(
                    np.concatenate(
                        [
                            ly.q[lh].reshape(HlD, d),
                            ly.k[lh].reshape(HlD, d),
                            ly.ov[lh, :, 1].reshape(HlD, d),
                        ],
                        axis=0,
                    )
                )
                w_a = T_(ly.a_read[lh])
                w_b = T_(ly.b_read[lh])
                w_z = T_(ly.ov[lh, :, 0].reshape(HlD, d))
                w_out = T_(ly.ov[lh, :, 2].reshape(HlD, d)).T
                conv_w = T_(
                    np.concatenate(
                        [
                            ly.q_conv[lh].reshape(HlD, lst.conv_size),
                            ly.k_conv[lh].reshape(HlD, lst.conv_size),
                            ly.v_conv[lh].reshape(HlD, lst.conv_size),
                        ],
                        axis=0,
                    )
                )
                A_log_t = T_(ly.A_log[lh])
                dt_bias_t = T_(ly.dt_bias[lh])
                B_t = T_(ly.B[lh])
            mixer = DeltaNetSpec(
                w_qkv=w_qkv,
                w_z=w_z,
                w_a=w_a,
                w_b=w_b,
                w_out=w_out,
                conv_w=conv_w,
                A_log=A_log_t,
                dt_bias=dt_bias_t,
                num_k_heads=Hl,
                num_v_heads=Hl,
                head_k_dim=D,
                head_v_dim=D,
                out_norm=unit_norm,
                B=B_t,
                gate_act="sigmoid",
                beta_scale=2.0,
                eps=EPS,
            )

        lm = (
            list(pl.live_mlp)
            if pl is not None
            else ([u for u in range(lst.mlp_dim) if ly.mlp[u, 2].any()] if lst.mlp_dim else [])
        )
        mlp: DenseMLPSpec | None
        if not lm:
            mlp = None
        elif pl is not None and pl.W_mlp_gu_sub is not None and pl.W_mlp_d_sub is not None:
            Ml = len(lm)
            wg, wu = pl.W_mlp_gu_sub.split(Ml, dim=0)
            wd = pl.W_mlp_d_sub.T
            mlp = DenseMLPSpec(wg=wg, wu=wu, wd=wd, act_name="silu")
        else:
            mlp = DenseMLPSpec(
                wg=T_(ly.mlp[lm, 0]),
                wu=T_(ly.mlp[lm, 1]),
                wd=T_(ly.mlp[lm, 2]).T,
                act_name="silu",
            )

        opens = use_br and (l % K_br == 0)
        closes = use_br and ((l + 1) % K_br == 0 or l == L - 1)
        attn_rt = _router_spec(
            ly.attn_router,
            None if pl is None else pl.attn_router_q,
            None if pl is None else pl.attn_router_b,
        )
        mlp_rt = _router_spec(
            ly.mlp_router,
            None if pl is None else pl.mlp_router_q,
            None if pl is None else pl.mlp_router_b,
        )
        blocks.append(
            BlockSpec(
                layer_idx=l,
                mixer=mixer,
                mlp=mlp,
                n1=unit_norm,
                n2=unit_norm,
                attn_router=attn_rt,
                mlp_router=mlp_rt,
                opens_cell=opens,
                closes_cell=closes,
            )
        )

    embed_w = (
        (prepared.embed if (use_prep and prepared is not None) else T_(lst.embed))
        if lst.vocab is not None
        else None
    )
    pos_w = (
        (prepared.pos if (use_prep and prepared is not None and prepared.pos is not None) else T_(lst.pos))
        if lst.pos_embed
        else None
    )
    reads_w = prepared.reads if (use_prep and prepared is not None) else T_(lst.reads)
    ro_rt = _router_spec(
        lst.readout_router,
        None if prepared is None else prepared.readout_router_q,
        None if prepared is None else prepared.readout_router_b,
    )
    return StackSpec(
        blocks=tuple(blocks),
        d_model=d,
        embed_weight=embed_w,
        embed_pos_weight=pos_w,
        final_norm=unit_norm,
        unembed_weight=reads_w,
        readout_router=ro_rt,
        routing_block_size=K_br if use_br else 0,
    )


@dataclass
class RSLenses:
    """RelP-linearized dual S-lens (input space) and R-lens (output space) per sublayer.

    Exposes float64 NumPy Jacobian/covariance arrays matching ``tga_algzoo``'s decompiler/peeler
    conventions while delegating all polar, Gram, and read-metric math to ``rslens.metric``:
    - ``S_attn[l]`` / ``S_mlp[l]``: forward Jacobians ``embed -> L attn/mlp input``
    - ``R_attn[l]`` / ``R_mlp[l]``: reverse Jacobians ``L attn/mlp output -> final pre-norm``
    """

    S_attn: np.ndarray
    S_mlp: np.ndarray
    R_attn: np.ndarray
    R_mlp: np.ndarray
    s2_attn: np.ndarray
    s2_mlp: np.ndarray
    s2_out: np.ndarray
    cov_attn: np.ndarray | None = None
    cov_mlp: np.ndarray | None = None
    cov_out: np.ndarray | None = None
    S_out: np.ndarray | None = None
    HR_attn_out: np.ndarray | None = None
    HR_attn_in: np.ndarray | None = None
    HR_mlp_out: np.ndarray | None = None
    HR_mlp_in: np.ndarray | None = None
    HS_attn_out: np.ndarray | None = None
    HS_attn_in: np.ndarray | None = None
    HS_mlp_out: np.ndarray | None = None
    HS_mlp_in: np.ndarray | None = None
    HS_out_out: np.ndarray | None = None
    HS_out_in: np.ndarray | None = None
    mean_readout_rw: np.ndarray | None = None
    mean_attn_rw: list[np.ndarray | None] = field(default_factory=list)
    mean_mlp_rw: list[np.ndarray | None] = field(default_factory=list)
    _core: rslens_metric.RSLenses | None = field(default=None, repr=False)
    _s_cond_cache: dict[tuple[int, str], np.ndarray] = field(default_factory=dict, repr=False)
    _r_cond_cache: dict[tuple[int, str], np.ndarray] = field(default_factory=dict, repr=False)
    _polar_cache: dict[tuple[int, str, Any], np.ndarray] = field(default_factory=dict, repr=False)
    _gram_cache: dict[Any, np.ndarray] = field(default_factory=dict, repr=False)
    _embed_gram_cache: dict[Any, np.ndarray] = field(default_factory=dict, repr=False)
    _read_metric_cache: dict[tuple[int, str, Any], np.ndarray] = field(default_factory=dict, repr=False)

    @staticmethod
    def _w_cache_key(W: np.ndarray | torch.Tensor) -> tuple[Any, ...]:
        if isinstance(W, torch.Tensor):
            return (id(W), int(W.data_ptr()), int(W._version), tuple(int(s) for s in W.shape), str(W.device), str(W.dtype))
        if isinstance(W, np.ndarray):
            return (id(W), int(W.ctypes.data), tuple(int(s) for s in W.shape), str(W.dtype))
        return (id(W),)

    def _mat_pair(self, l: int, site: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if site == "attn":
            return self.S_attn[l], self.R_attn[l], (None if self.cov_attn is None else self.cov_attn[l])
        return self.S_mlp[l], self.R_mlp[l], (None if self.cov_mlp is None else self.cov_mlp[l])

    def _hs_pair(self, l: int, site: str) -> tuple[np.ndarray, np.ndarray]:
        d = int(self.S_attn.shape[-1])
        z = np.zeros((d, d), dtype=np.float64)
        if site == "attn":
            so = z if self.HS_attn_out is None else self.HS_attn_out[l]
            si = z if self.HS_attn_in is None else self.HS_attn_in[l]
            return so, si
        so = z if self.HS_mlp_out is None else self.HS_mlp_out[l]
        si = z if self.HS_mlp_in is None else self.HS_mlp_in[l]
        return so, si

    def _hr_pair(self, l: int, site: str) -> tuple[np.ndarray, np.ndarray]:
        d = int(self.R_attn.shape[-1])
        z = np.zeros((d, d), dtype=np.float64)
        if site == "attn":
            so = z if self.HR_attn_out is None else self.HR_attn_out[l]
            si = z if self.HR_attn_in is None else self.HR_attn_in[l]
            return so, si
        so = z if self.HR_mlp_out is None else self.HR_mlp_out[l]
        si = z if self.HR_mlp_in is None else self.HR_mlp_in[l]
        return so, si

    def _s_cond_for(self, l: int, site: str, W_ref: np.ndarray | torch.Tensor) -> np.ndarray:
        key = (l, site)
        Sc = self._s_cond_cache.get(key)
        if Sc is None:
            S, _, _ = self._mat_pair(l, site)
            so, si = self._hs_pair(l, site)
            eigh_dev = W_ref.device if (isinstance(W_ref, torch.Tensor) and W_ref.device.type == "cuda") else None
            Sc = rslens_hessian.condition_trace_floor(
                torch.as_tensor(np.ascontiguousarray(S), dtype=torch.float64),
                torch.as_tensor(np.ascontiguousarray(so), dtype=torch.float64),
                torch.as_tensor(np.ascontiguousarray(si), dtype=torch.float64),
                sides="both",
                power=0.5,
                device=eigh_dev,
            ).cpu().numpy()
            self._s_cond_cache[key] = Sc
        return Sc

    def _r_cond_for(self, l: int, site: str, W_ref: np.ndarray | torch.Tensor) -> np.ndarray:
        key = (l, site)
        Rc = self._r_cond_cache.get(key)
        if Rc is None:
            _, R, _ = self._mat_pair(l, site)
            so, si = self._hr_pair(l, site)
            eigh_dev = W_ref.device if (isinstance(W_ref, torch.Tensor) and W_ref.device.type == "cuda") else None
            Rc = rslens_hessian.condition_trace_floor(
                torch.as_tensor(np.ascontiguousarray(R), dtype=torch.float64),
                torch.as_tensor(np.ascontiguousarray(so), dtype=torch.float64),
                torch.as_tensor(np.ascontiguousarray(si), dtype=torch.float64),
                sides="both",
                power=0.5,
                device=eigh_dev,
            ).cpu().numpy()
            self._r_cond_cache[key] = Rc
        return Rc

    def _polar_for(self, l: int, site: str, W_E: np.ndarray | torch.Tensor) -> np.ndarray:
        w_key = self._w_cache_key(W_E)
        gE = self._embed_gram_cache.get(w_key)
        if gE is None:
            gE = embed_gram(W_E)
            self._embed_gram_cache[w_key] = gE
        p_key = (l, site, w_key)
        P = self._polar_cache.get(p_key)
        if P is None:
            S, _, _ = self._mat_pair(l, site)
            so, _ = self._hs_pair(l, site)
            eigh_dev = W_E.device if (isinstance(W_E, torch.Tensor) and W_E.device.type == "cuda") else None
            P = polar_matrix(S, gE, so, device=eigh_dev)
            self._polar_cache[p_key] = P
        return P

    def _read_metric_for(self, l: int, site: str, W_U: np.ndarray | torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        _, R, cov = self._mat_pair(l, site)
        w_key = self._w_cache_key(W_U)
        gram = self._gram_cache.get(w_key)
        if gram is None:
            gram = readout_gram(W_U)
            self._gram_cache[w_key] = gram
        m_key = (l, site, w_key)
        G = self._read_metric_cache.get(m_key)
        if G is None:
            S_cov = cov if cov is not None else np.diag((self.s2_attn[l] if site == "attn" else self.s2_mlp[l]) ** 2)
            _, si = self._hr_pair(l, site)
            eigh_dev = W_U.device if (isinstance(W_U, torch.Tensor) and W_U.device.type == "cuda") else None
            G = read_metric_matrix(R, S_cov, gram, si, device=eigh_dev)
            self._read_metric_cache[m_key] = G
        return R, G

    @staticmethod
    def _proj(W: np.ndarray | torch.Tensor, v: np.ndarray) -> np.ndarray:
        if isinstance(W, torch.Tensor):
            vt = torch.as_tensor(v.astype(np.float32), device=W.device, dtype=W.dtype)
            return (W @ vt).detach().float().cpu().numpy()
        return (W.astype(np.float64) @ v.astype(np.float64)).astype(np.float32)

    @staticmethod
    def _proj_batch(W: np.ndarray | torch.Tensor, V: np.ndarray) -> np.ndarray:
        if V.shape[0] == 0:
            return np.empty((0, int(W.shape[0])), dtype=np.float32)
        if isinstance(W, torch.Tensor):
            vt = torch.as_tensor(np.ascontiguousarray(V, dtype=np.float32), device=W.device, dtype=W.dtype)
            return (vt @ W.T).detach().float().cpu().numpy()
        return (V.astype(np.float64) @ W.astype(np.float64).T).astype(np.float32)

    @staticmethod
    def _proj_batch_tensor(W: np.ndarray | torch.Tensor, V: np.ndarray) -> torch.Tensor:
        if isinstance(W, torch.Tensor):
            if V.shape[0] == 0:
                return torch.empty((0, int(W.shape[0])), dtype=W.dtype, device=W.device)
            vt = torch.as_tensor(np.ascontiguousarray(V, dtype=np.float32), device=W.device, dtype=W.dtype)
            return vt @ W.T
        if V.shape[0] == 0:
            return torch.empty((0, int(W.shape[0])), dtype=torch.float32)
        return torch.from_numpy((V.astype(np.float64) @ W.astype(np.float64).T).astype(np.float32))

    def s_read(self, l: int, site: str, w_read: np.ndarray, W_E: np.ndarray | torch.Tensor) -> np.ndarray:
        Sc = self._s_cond_for(l, site, W_E)
        return self._proj(W_E, Sc.T @ w_read.astype(np.float64))

    def s_read_batch(self, l: int, site: str, W_read: np.ndarray, W_E: np.ndarray | torch.Tensor) -> np.ndarray:
        Sc = self._s_cond_for(l, site, W_E)
        return self._proj_batch(W_E, np.asarray(W_read, dtype=np.float64) @ Sc)

    def s_read_batch_tensor(self, l: int, site: str, W_read: np.ndarray, W_E: np.ndarray | torch.Tensor) -> torch.Tensor:
        Sc = self._s_cond_for(l, site, W_E)
        return self._proj_batch_tensor(W_E, np.asarray(W_read, dtype=np.float64) @ Sc)

    def s_write(self, l: int, site: str, w_write: np.ndarray, W_E: np.ndarray | torch.Tensor) -> np.ndarray:
        S, _, _ = self._mat_pair(l, site)
        P = self._polar_for(l, site, W_E)
        return self._proj(W_E, S.T @ (P @ w_write.astype(np.float64)))

    def s_write_batch(self, l: int, site: str, W_write: np.ndarray, W_E: np.ndarray | torch.Tensor) -> np.ndarray:
        S, _, _ = self._mat_pair(l, site)
        P = self._polar_for(l, site, W_E)
        return self._proj_batch(W_E, (np.asarray(W_write, dtype=np.float64) @ P.T) @ S)

    def s_write_batch_tensor(self, l: int, site: str, W_write: np.ndarray, W_E: np.ndarray | torch.Tensor) -> torch.Tensor:
        S, _, _ = self._mat_pair(l, site)
        P = self._polar_for(l, site, W_E)
        return self._proj_batch_tensor(W_E, (np.asarray(W_write, dtype=np.float64) @ P.T) @ S)

    def r_read(self, l: int, site: str, w_read: np.ndarray, W_U: np.ndarray | torch.Tensor) -> np.ndarray:
        R, G = self._read_metric_for(l, site, W_U)
        return self._proj(W_U, R @ (G @ w_read.astype(np.float64)))

    def r_read_batch_tensor(
        self,
        l: int,
        site: str,
        W_read: np.ndarray,
        W_U: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        R, G = self._read_metric_for(l, site, W_U)
        return self._proj_batch_tensor(W_U, (np.asarray(W_read, dtype=np.float64) @ G.T) @ R.T)

    def r_write(self, l: int, site: str, w_write: np.ndarray, W_U: np.ndarray | torch.Tensor) -> np.ndarray:
        Rc = self._r_cond_for(l, site, W_U)
        return self._proj(W_U, Rc @ w_write.astype(np.float64))

    def r_write_batch(self, l: int, site: str, W_write: np.ndarray, W_U: np.ndarray | torch.Tensor) -> np.ndarray:
        Rc = self._r_cond_for(l, site, W_U)
        return self._proj_batch(W_U, np.asarray(W_write, dtype=np.float64) @ Rc.T)

    def r_write_batch_tensor(self, l: int, site: str, W_write: np.ndarray, W_U: np.ndarray | torch.Tensor) -> torch.Tensor:
        Rc = self._r_cond_for(l, site, W_U)
        return self._proj_batch_tensor(W_U, np.asarray(W_write, dtype=np.float64) @ Rc.T)

    def s_read_router(
        self,
        l: int | None,
        sub: str,
        router_q: np.ndarray,
        W_E: np.ndarray | torch.Tensor,
    ) -> np.ndarray:
        if sub == "readout" or l is None or l < 0:
            key = (-1, "readout")
            Sc = self._s_cond_cache.get(key)
            if Sc is None:
                S = self.S_out if self.S_out is not None else self.S_mlp[-1]
                d = int(S.shape[-1])
                z = np.zeros((d, d), dtype=np.float64)
                so = z if self.HS_out_out is None else self.HS_out_out
                si = z if self.HS_out_in is None else self.HS_out_in
                eigh_dev = W_E.device if (isinstance(W_E, torch.Tensor) and W_E.device.type == "cuda") else None
                Sc = rslens_hessian.condition_trace_floor(
                    torch.as_tensor(np.ascontiguousarray(S), dtype=torch.float64),
                    torch.as_tensor(np.ascontiguousarray(so), dtype=torch.float64),
                    torch.as_tensor(np.ascontiguousarray(si), dtype=torch.float64),
                    sides="both",
                    power=0.5,
                    device=eigh_dev,
                ).cpu().numpy()
                self._s_cond_cache[key] = Sc
            return self._proj(W_E, Sc.T @ router_q.astype(np.float64))
        return self.s_read(l, "attn" if sub == "attn" else "mlp", router_q, W_E)

    def r_read_router(
        self,
        l: int | None,
        sub: str,
        router_q: np.ndarray,
        W_U: np.ndarray | torch.Tensor,
    ) -> np.ndarray:
        if sub == "readout" or l is None or l < 0:
            d = int(self.s2_out.shape[0])
            w_key = self._w_cache_key(W_U)
            gram = self._gram_cache.get(w_key)
            if gram is None:
                gram = readout_gram(W_U)
                self._gram_cache[w_key] = gram
            m_key = (-1, "readout", w_key)
            G = self._read_metric_cache.get(m_key)
            if G is None:
                S_cov = self.cov_out if self.cov_out is not None else np.diag(self.s2_out**2)
                eigh_dev = W_U.device if (isinstance(W_U, torch.Tensor) and W_U.device.type == "cuda") else None
                G = read_metric_matrix(
                    np.eye(d, dtype=np.float64), S_cov, gram, np.zeros((d, d), dtype=np.float64), device=eigh_dev
                )
                self._read_metric_cache[m_key] = G
            return self._proj(W_U, G @ router_q.astype(np.float64))
        return self.r_read(l, "attn" if sub == "attn" else "mlp", router_q, W_U)


@torch.no_grad()
def fit_rs_lenses(
    lst: asm.Listing,
    x: torch.Tensor,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    skip_first: int = 0,
    max_docs: int = 16,
    max_seq: int = 128,
    penultimate_r: bool = True,
    inject_resid: Mapping[tuple[int | None, str], torch.Tensor] | None = None,
    n_probes: int | None = None,
    prepared: asm.PreparedListing | None = None,
) -> RSLenses:
    """Fit exact RelP-linearized S-lens and R-lens matrices via ``rslens.transport.fit_rs_lenses``."""
    dev = x.device if device is None else torch.device(device)
    if dev.type == "cuda":
        configure_cuda_backend(dev)
    eff_dt = torch.float32 if (dev.type == "mps" and dtype == torch.float64) else dtype
    if n_probes is not None and int(n_probes) <= 0:
        raise ValueError(f"n_probes must be >= 1, got {n_probes}")

    x_sub = x[:max_docs, :max_seq].to(dev)
    B, T = int(x_sub.shape[0]), int(x_sub.shape[1])
    d = lst.d
    # For causal models, dropping the final token before the primal is exact and saves work.
    # For bidirectional models, earlier tokens attend to position T-1, so run the full primal
    # and mask position T-1 out of the Jacobian source/target/seed/read rows instead.
    drop_last = lst.causal and (T > 1)
    T_eff = (T - 1) if (T > 1) else T
    eff_skip = min(int(skip_first), max(0, T_eff - 1))
    bidir_row_mask: torch.Tensor | None = None
    if not lst.causal and T > 1:
        bidir_row_mask = torch.ones(T - eff_skip, dtype=torch.bool, device=dev)
        bidir_row_mask[-1] = False

    spec = listing_to_spec(lst, prepared=prepared, device=dev, dtype=eff_dt)

    # Continuous listings embed x * val + val_bias (+ pos) before handing off to StackSpec.
    embeds: torch.Tensor | None = None
    if lst.vocab is None:
        emb_w = torch.as_tensor(np.ascontiguousarray(lst.embed[0]), dtype=eff_dt, device=dev)
        h = x_sub.to(eff_dt).unsqueeze(-1) * emb_w
        if lst.val_bias is not None:
            h = h + torch.as_tensor(np.ascontiguousarray(lst.val_bias), dtype=eff_dt, device=dev)
        if lst.pos_embed:
            h = h + torch.as_tensor(np.ascontiguousarray(lst.pos[:T]), dtype=eff_dt, device=dev).unsqueeze(0)
        embeds = h

    inj_clean: dict[tuple[int, str], torch.Tensor] | None = None
    if inject_resid:
        inj_clean = {}
        for (l_i, sub_i), val in inject_resid.items():
            if l_i is None:
                continue
            vt = val.detach().to(device=dev, dtype=eff_dt)
            if vt.ndim == 1:
                vt = vt.view(1, 1, d).expand(B, T, d)
            elif vt.ndim == 2:
                vt = vt[:T].unsqueeze(0).expand(B, -1, -1)
            elif vt.ndim == 3:
                vt = vt[:B, :T]
                if vt.shape[0] == 1 and B > 1:
                    vt = vt.expand(B, -1, -1)
            inj_clean[(int(l_i), str(sub_i))] = vt

    core_rs = rslens_transport.fit_rs_lenses(
        spec,
        embeds if embeds is not None else x_sub,
        rules="relp",
        skip_first=eff_skip,
        drop_last=drop_last,
        penultimate_r=penultimate_r,
        inject_resid=inj_clean,
        n_probes=n_probes,
        source_rows=bidir_row_mask,
        target_rows=bidir_row_mask,
        seed_rows=bidir_row_mask,
        read_rows=bidir_row_mask,
        acc_device="cpu",
    )

    S_attn = core_rs.S_attn.detach().cpu().numpy().astype(np.float64)
    S_mlp = core_rs.S_mid.detach().cpu().numpy().astype(np.float64)
    S_out = core_rs.S_out[-1].detach().cpu().numpy().astype(np.float64)
    R_attn_t = core_rs.R_attn if core_rs.R_attn is not None else core_rs.R_mid
    R_attn = R_attn_t.detach().cpu().numpy().astype(np.float64)
    R_mlp = core_rs.R_out.detach().cpu().numpy().astype(np.float64)

    def _np64(t: torch.Tensor) -> np.ndarray:
        return t.detach().cpu().numpy().astype(np.float64)

    HR_attn_out = _np64(core_rs.HR_attn_out if core_rs.HR_attn_out is not None else core_rs.HR_mid_out)
    HR_attn_in = _np64(core_rs.HR_attn_in if core_rs.HR_attn_in is not None else core_rs.HR_mid_in)
    HR_mlp_out = _np64(core_rs.HR_out_out)
    HR_mlp_in = _np64(core_rs.HR_out_in)

    z0 = np.zeros((1, d, d), dtype=np.float64)
    HS_out_all_out = _np64(core_rs.HS_out_out)
    HS_out_all_in = _np64(core_rs.HS_out_in)
    HS_attn_out = np.concatenate((z0, HS_out_all_out[:-1]), axis=0) if lst.n_layers > 1 else z0
    HS_attn_in = np.concatenate((z0, HS_out_all_in[:-1]), axis=0) if lst.n_layers > 1 else z0
    HS_mlp_out = _np64(core_rs.HS_mid_out)
    HS_mlp_in = _np64(core_rs.HS_mid_in)
    HS_out_out = HS_out_all_out[-1]
    HS_out_in = HS_out_all_in[-1]

    cov_in = core_rs.cov_in.detach().cpu().numpy().astype(np.float64)
    cov_attn = cov_in[:-1]
    cov_out = cov_in[-1]
    cov_mlp = core_rs.cov_mid.detach().cpu().numpy().astype(np.float64)
    s2_attn = np.sqrt(np.maximum(np.diagonal(cov_attn, axis1=-2, axis2=-1), 0.0))
    s2_mlp = np.sqrt(np.maximum(np.diagonal(cov_mlp, axis1=-2, axis2=-1), 0.0))
    s2_out = np.sqrt(np.maximum(np.diag(cov_out), 0.0))

    mean_ro_rw = (
        None
        if core_rs.mean_readout_rw is None
        else core_rs.mean_readout_rw.detach().cpu().numpy().astype(np.float64)
    )
    mean_attn_rw = [
        None if t is None else t.detach().cpu().numpy().astype(np.float64)
        for t in core_rs.mean_attn_rw
    ]
    mean_mlp_rw = [
        None if t is None else t.detach().cpu().numpy().astype(np.float64)
        for t in core_rs.mean_mlp_rw
    ]

    return RSLenses(
        S_attn=S_attn,
        S_mlp=S_mlp,
        R_attn=R_attn,
        R_mlp=R_mlp,
        s2_attn=s2_attn,
        s2_mlp=s2_mlp,
        s2_out=s2_out,
        cov_attn=cov_attn,
        cov_mlp=cov_mlp,
        cov_out=cov_out,
        S_out=S_out,
        HR_attn_out=HR_attn_out,
        HR_attn_in=HR_attn_in,
        HR_mlp_out=HR_mlp_out,
        HR_mlp_in=HR_mlp_in,
        HS_attn_out=HS_attn_out,
        HS_attn_in=HS_attn_in,
        HS_mlp_out=HS_mlp_out,
        HS_mlp_in=HS_mlp_in,
        HS_out_out=HS_out_out,
        HS_out_in=HS_out_in,
        mean_readout_rw=mean_ro_rw,
        mean_attn_rw=mean_attn_rw,
        mean_mlp_rw=mean_mlp_rw,
        _core=core_rs,
    )


__all__ = [
    "EPS",
    "RSLenses",
    "UnrolledBGDN",
    "bgdn_slot_to_ov_energy",
    "btga_pair_credits",
    "embed_gram",
    "fit_rs_lenses",
    "listing_to_spec",
    "polar_matrix",
    "read_metric_matrix",
    "readout_gram",
    "unroll_bgdn_layer",
]
