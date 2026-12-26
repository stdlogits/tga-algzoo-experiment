"""Optimizer stack and WSD schedule matching pretrain-experiment.

- NorMuonH: Nesterov momentum (0.95), 5-step quintic Newton-Schulz
  orthogonalization, longer-axis second-moment adaptation (0.95), and
  spectrally scaled updates (3 power iterations with strongest-row restart).
  Hyperball groups take tangent steps retracted onto each matrix's initial
  FP32 Frobenius sphere; free-norm control groups (output gates, RNN
  recurrent matrices) take the full step so their norm can set temperatures.
- NAdam: constant-momentum Nesterov Adam (momentum=0.95, beta2=0.95, no
  momentum-warming ramp). O(1)-scale parameters (embeddings, norm gains,
  query gains) run at the NorMuonH rate (20 * lr); the 0.02-scale readout
  runs at base lr.
- No weight decay in any group.
- WSD schedule: linear warmup -> constant stable phase -> 1 - sqrt(u) cooldown
  reaching zero at the final step.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import torch
from torch import Tensor

NS_COEFFS = (3.4445, -4.7750, 2.0315)
SPECTRAL_POWER_STEPS = 3

DEFAULT_LR = 5e-4
NORMUONH_LR_RATIO = 20.0
BASE_NORMAL_INIT_STD = 0.02
MUP_BASE_DIM = 1536
MUP_READOUT_BASE_DIM = 16
CONTROL_LR_SCALE = BASE_NORMAL_INIT_STD * math.sqrt(MUP_BASE_DIM)

FREE_CONTROL_GROUP = "normuon_control"

_GAIN_EXACT_NAMES = frozenset(
    {
        "embed.weight",
        "pos_embed.weight",
        "val_embed.weight",
        "val_embed.bias",
        "rnn.weight_ih_l0",
    }
)
_GAIN_SUFFIXES = (
    ".pre_attn_norm.weight",
    ".pre_mlp_norm.weight",
    "final_norm.weight",
    ".attn.q_norm",
    ".attn.output_norm",
    ".attn.A_log",
    ".attn.dt_bias",
    ".attn.q_conv.weight",
    ".attn.k_conv.weight",
    ".attn.v_conv.weight",
    ".attn_scale",
    ".mlp_scale",
    "_router.bias",
)


def is_control_matrix(name: str) -> bool:
    """Free-norm 2D matrices whose scale sets sigmoid/softplus temperature or RNN gain."""
    return (
        name.endswith(
            (".attn.gate_proj.weight", ".attn.a_proj.weight", ".attn.b_proj.weight", ".attn.g_proj.weight")
        )
        or name == "rnn.weight_hh_l0"
    )


def matrix_rate_name(name: str, parameter: Tensor) -> str | None:
    """NorMuonH rate group for a trainable 2D matrix, or None if NAdam owns it."""
    if (
        not parameter.requires_grad
        or parameter.ndim != 2
        or name in ("unembed.weight", "linear.weight")
        or name in _GAIN_EXACT_NAMES
        or name.endswith(_GAIN_SUFFIXES)
    ):
        return None
    if is_control_matrix(name):
        return FREE_CONTROL_GROUP
    return "normuonh"


def nadam_rate_name(name: str) -> str:
    """NAdam rate group for parameters not owned by NorMuonH."""
    if name.endswith("_router.query"):
        return "nadam_router"
    if name in _GAIN_EXACT_NAMES or name.endswith(_GAIN_SUFFIXES):
        return "nadam_gain"
    return "nadam"


def is_hyperball_group(rate_name: str) -> bool:
    return rate_name.startswith("normuonh")


def _spectral_norm_batched(
    matrix: Tensor,
    vector: Tensor,
    eps: float,
    steps: int = SPECTRAL_POWER_STEPS,
) -> tuple[Tensor, Tensor]:
    """Estimate spectral norms of batched 2D matrices [N, R, C] via power iteration.

    Uses elementwise mul+sum instead of ``bmm(..., [N, C, 1])`` to avoid a severe
    batched-matvec stall on MPS while staying SIMD-friendly on CPU and CUDA.
    """
    row = matrix.square().sum(dim=-1).argmax(dim=-1)
    idx = row[:, None, None].expand(-1, 1, matrix.shape[-1])
    restart = matrix.gather(1, idx).squeeze(1)
    restart = restart / restart.norm(dim=-1, keepdim=True).clamp_min(eps)

    warm_image = (matrix * vector.unsqueeze(-2)).sum(dim=-1)
    restart_image = (matrix * restart.unsqueeze(-2)).sum(dim=-1)
    use_warm = warm_image.square().sum(dim=-1, keepdim=True) > restart_image.square().sum(
        dim=-1, keepdim=True
    )
    image = torch.where(use_warm, warm_image, restart_image)
    cur_vec = vector
    for iteration in range(steps):
        if iteration:
            image = (matrix * cur_vec.unsqueeze(-2)).sum(dim=-1)
        left = image / image.norm(dim=-1, keepdim=True).clamp_min(eps)
        cur_vec = (matrix * left.unsqueeze(-1)).sum(dim=-2)
        cur_vec = cur_vec / cur_vec.norm(dim=-1, keepdim=True).clamp_min(eps)
    image = (matrix * cur_vec.unsqueeze(-2)).sum(dim=-1)
    return image.norm(dim=-1, keepdim=True).unsqueeze(-1), cur_vec


def _padded_normuonh_step(
    master: Tensor,
    grad: Tensor,
    mom: Tensor,
    sec: Tensor,
    radius: Tensor,
    vec: Tensor,
    step_scale: Tensor,
    short_inv: Tensor,
    hyperball_mask: Tensor,
    valid_mask: Tensor,
    mu: float,
    beta2: float,
    eps: float,
    ns_steps: int,
    bf16_ns: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Branchless, sync-free padded NorMuonH update for canonical tall-or-square [N, L_max, S_max] matrices."""
    updated_mom = torch.lerp(mom, grad, 1.0 - mu)
    direction = torch.lerp(grad, updated_mom, mu)

    a, b, c = NS_COEFFS
    x = direction.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    if bf16_ns:
        x_ns = x.bfloat16()
        for _ in range(ns_steps):
            gram = torch.bmm(x_ns, x_ns.mT)
            x_ns = a * x_ns + torch.bmm(b * gram + c * torch.bmm(gram, gram), x_ns)
        update = x_ns.float().mT * valid_mask
    else:
        for _ in range(ns_steps):
            gram = torch.bmm(x, x.mT)
            x = a * x + torch.bmm(b * gram + c * torch.bmm(gram, gram), x)
        update = x.mT * valid_mask

    updated_sec = torch.lerp(
        sec, update.square().sum(dim=-1, keepdim=True) * short_inv, 1.0 - beta2
    )
    adapted = (update / (updated_sec.sqrt() + eps)) * valid_mask

    tiny = 32.0 * torch.finfo(master.dtype).eps
    u_norm = adapted.norm(dim=(-2, -1), keepdim=True)
    u = adapted / u_norm.clamp_min(eps)

    weight_sq = master.square().sum(dim=(-2, -1), keepdim=True)
    radial = (master * u).sum(dim=(-2, -1), keepdim=True) / weight_sq.clamp_min(eps)
    tangent = u - radial * master
    t_norm = tangent.norm(dim=(-2, -1), keepdim=True)

    d_norm = torch.where(hyperball_mask, t_norm, u_norm)
    moving = (d_norm > tiny) & (step_scale > 0.0)
    d_unit = torch.where(hyperball_mask, tangent / t_norm.clamp_min(eps), u)

    sigma, cand_vec = _spectral_norm_batched(d_unit, vec, eps)
    trial = master - step_scale * d_unit / sigma.clamp_min(eps)
    projected = radius * trial / trial.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
    cand = torch.where(hyperball_mask, projected, trial)
    new_master = torch.where(moving, cand, master)
    new_vec = torch.where(moving.squeeze(-1), cand_vec, vec)
    return new_master, updated_mom, updated_sec, new_vec


def _padded_normuonh_step_inplace(
    master: Tensor,
    grad: Tensor,
    mom: Tensor,
    sec: Tensor,
    radius: Tensor,
    vec: Tensor,
    step_scale: Tensor,
    short_inv: Tensor,
    hyperball_mask: Tensor,
    valid_mask: Tensor,
    mu: float,
    beta2: float,
    eps: float,
    ns_steps: int,
    bf16_ns: bool = False,
) -> None:
    """In-place eager variant of `_padded_normuonh_step` avoiding 4 state buffer copies per step."""
    mom.lerp_(grad, 1.0 - mu)
    direction = torch.lerp(grad, mom, mu)

    a, b, c = NS_COEFFS
    x = direction.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    if bf16_ns:
        x_ns = x.bfloat16()
        for _ in range(ns_steps):
            gram = torch.bmm(x_ns, x_ns.mT)
            x_ns = a * x_ns + torch.bmm(b * gram + c * torch.bmm(gram, gram), x_ns)
        update = x_ns.float().mT.mul_(valid_mask)
    else:
        for _ in range(ns_steps):
            gram = torch.bmm(x, x.mT)
            x = a * x + torch.bmm(b * gram + c * torch.bmm(gram, gram), x)
        update = x.mT.mul_(valid_mask)

    sec.lerp_(update.square().sum(dim=-1, keepdim=True).mul_(short_inv), 1.0 - beta2)
    adapted = update.div_(sec.sqrt().add_(eps)).mul_(valid_mask)

    tiny = 32.0 * torch.finfo(master.dtype).eps
    u_norm = adapted.norm(dim=(-2, -1), keepdim=True)
    u = adapted.div_(u_norm.clamp_min(eps))

    weight_sq = master.square().sum(dim=(-2, -1), keepdim=True)
    radial = (master * u).sum(dim=(-2, -1), keepdim=True).div_(weight_sq.clamp_min(eps))
    tangent = u - radial * master
    t_norm = tangent.norm(dim=(-2, -1), keepdim=True)

    d_norm = torch.where(hyperball_mask, t_norm, u_norm)
    moving = (d_norm > tiny) & (step_scale > 0.0)
    d_unit = torch.where(hyperball_mask, tangent.div_(t_norm.clamp_min(eps)), u)

    sigma, cand_vec = _spectral_norm_batched(d_unit, vec, eps)
    trial = master - (step_scale / sigma.clamp_min(eps)) * d_unit
    projected = radius * trial / trial.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
    cand = torch.where(hyperball_mask, projected, trial)
    master.copy_(torch.where(moving, cand, master))
    vec.copy_(torch.where(moving.squeeze(-1), cand_vec, vec))


def _padded_normuonh_moments_only(
    grad: Tensor,
    mom: Tensor,
    sec: Tensor,
    short_inv: Tensor,
    valid_mask: Tensor,
    mu: float,
    beta2: float,
    ns_steps: int,
) -> tuple[Tensor, Tensor]:
    """Update momentum and second moment when lr == 0 (preserves weights byte-for-byte)."""
    updated_mom = torch.lerp(mom, grad, 1.0 - mu)
    direction = torch.lerp(grad, updated_mom, mu)
    a, b, c = NS_COEFFS
    x = direction.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(ns_steps):
        gram = torch.bmm(x, x.mT)
        x = a * x + torch.bmm(b * gram + c * torch.bmm(gram, gram), x)
    update = x.mT * valid_mask
    updated_sec = torch.lerp(
        sec, update.square().sum(dim=-1, keepdim=True) * short_inv, 1.0 - beta2
    )
    return updated_mom, updated_sec


@dataclass
class _PaddedBucket:
    params: list[Tensor]
    shapes: list[tuple[int, ...]]
    # (slot_start, slot_end, p_start, p_end, long_dim, short_dim, transposed, is_3d)
    shape_runs: list[tuple[int, int, int, int, int, int, bool, bool]]
    group_indices: list[int]
    unpadded_views: list[Tensor]
    master: Tensor
    grad_buf: Tensor
    momentum: Tensor
    second_moment: Tensor
    radius: Tensor
    spectral_vector: Tensor
    aspect_factors: Tensor
    short_inv: Tensor
    hyperball_mask: Tensor
    valid_mask: Tensor
    base_step_scale: Tensor
    dtype: torch.dtype
    device: torch.device
    mu: float
    beta2: float
    eps: float
    ns_steps: int
    uniform_untransposed_2d: bool
    base_lrs: tuple[float, ...] | None = None


class NorMuonH(torch.optim.Optimizer):
    """Spectrally scaled NorMuon with Hyperball sphere retraction or free norm.

    Packs all 2D ``(R, C)`` and stacked 3D ``(S, R, C)`` matrices across parameter
    groups into ONE canonical tall-or-square padded batch ``[N, L_max, S_max]`` per
    device/dtype/hyperparameter set (storing wide ``R < C`` matrices transposed) so
    MPS, CUDA, and CPU execute a single set of batched kernels per step.
    """

    def __init__(
        self,
        params,
        lr: float = DEFAULT_LR * NORMUONH_LR_RATIO,
        momentum: float = 0.95,
        beta2: float = 0.95,
        eps: float = 1e-8,
        ns_steps: int = 5,
        hyperball: bool = True,
        compile: bool = False,
        compile_mode: str = "default",
        bf16_ns: bool = False,
    ) -> None:
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "beta2": beta2,
            "eps": eps,
            "ns_steps": ns_steps,
            "hyperball": hyperball,
        }
        super().__init__(params, defaults)
        self._bucket_cache: dict[tuple, _PaddedBucket] = {}
        self._fast_plan: tuple[list[Tensor], list[_PaddedBucket]] | None = None
        self._bf16_ns = bool(bf16_ns)
        self._compiled = bool(compile)
        self._step_fn = (
            torch.compile(_padded_normuonh_step, mode=compile_mode)
            if compile
            else _padded_normuonh_step
        )

    def _get_or_build_bucket(
        self,
        cache_key: tuple,
        entries: list[tuple[Tensor, int, bool]],
        dev: torch.device,
        dtype: torch.dtype,
        mu: float,
        beta2: float,
        eps: float,
        ns_steps: int,
    ) -> _PaddedBucket:
        bucket = self._bucket_cache.get(cache_key)
        if bucket is not None:
            first_p = bucket.params[0]
            first_state = self.state.get(first_p)
            if (
                first_state
                and first_state["master"].data_ptr() == bucket.master.data_ptr()
                and first_state["master"].device == first_p.device
            ):
                return bucket

        # Sort by (ndim, rows, cols) so same-shape matrices form contiguous slices for grad packing.
        sorted_entries = sorted(
            entries, key=lambda item: (item[0].ndim, item[0].shape[-2], item[0].shape[-1])
        )
        params = [item[0] for item in sorted_entries]
        shapes = [tuple(p.shape) for p in params]

        n_slots = sum(1 if p.ndim == 2 else p.shape[0] for p in params)
        l_max = max(max(p.shape[-2], p.shape[-1]) for p in params)
        s_max = max(min(p.shape[-2], p.shape[-1]) for p in params)

        master = torch.zeros((n_slots, l_max, s_max), dtype=torch.float32, device=dev)
        grad_buf = torch.zeros((n_slots, l_max, s_max), dtype=torch.float32, device=dev)
        mom = torch.zeros((n_slots, l_max, s_max), dtype=torch.float32, device=dev)
        sec = torch.zeros((n_slots, l_max, 1), dtype=torch.float32, device=dev)
        radius = torch.empty((n_slots, 1, 1), dtype=torch.float32, device=dev)
        vec = torch.zeros((n_slots, s_max), dtype=torch.float32, device=dev)
        vec[:, 0] = 1.0
        aspect_factors = torch.empty((n_slots, 1, 1), dtype=torch.float32, device=dev)
        short_inv = torch.empty((n_slots, 1, 1), dtype=torch.float32, device=dev)
        hyperballs_flat: list[bool] = []
        group_indices: list[int] = []
        valid_mask = torch.zeros((n_slots, l_max, s_max), dtype=torch.float32, device=dev)

        unpadded_views: list[Tensor] = []
        slot_offsets: list[tuple[int, int]] = []
        off = 0
        for p, gi, hb in sorted_entries:
            is_3d = p.ndim == 3
            count = p.shape[0] if is_3d else 1
            r, c = p.shape[-2], p.shape[-1]
            transposed = r < c
            long_d, short_d = (c, r) if transposed else (r, c)
            st = self.state[p]

            if st:
                m_src = st["master"].to(dev, dtype=torch.float32)
                mom_src = st["momentum"].to(dev, dtype=torch.float32)
                sec_src = st["second_moment"].to(dev, dtype=torch.float32)
                if is_3d:
                    master[off : off + count, :long_d, :short_d].copy_(m_src.mT if transposed else m_src)
                    mom[off : off + count, :long_d, :short_d].copy_(mom_src.mT if transposed else mom_src)
                    sec[off : off + count, :long_d, :1].copy_(sec_src.mT if transposed else sec_src)
                    radius[off : off + count].copy_(
                        st["radius"].to(dev, dtype=torch.float32).reshape(count, 1, 1)
                    )
                    v_src = st["spectral_vector"].to(dev, dtype=torch.float32)
                    if v_src.shape == (count, short_d):
                        vec[off : off + count, :short_d].copy_(v_src)
                else:
                    master[off, :long_d, :short_d].copy_(m_src.T if transposed else m_src)
                    mom[off, :long_d, :short_d].copy_(mom_src.T if transposed else mom_src)
                    sec[off, :long_d, :1].copy_(sec_src.T if transposed else sec_src)
                    radius[off].copy_(st["radius"].to(dev, dtype=torch.float32).reshape(1, 1))
                    v_src = st["spectral_vector"].to(dev, dtype=torch.float32)
                    if v_src.numel() == short_d:
                        vec[off, :short_d].copy_(v_src)
            else:
                p_f = p.detach().float()
                if is_3d:
                    master[off : off + count, :long_d, :short_d].copy_(p_f.mT if transposed else p_f)
                    radius[off : off + count].copy_(
                        master[off : off + count, :long_d, :short_d].norm(dim=(-2, -1), keepdim=True)
                    )
                else:
                    master[off, :long_d, :short_d].copy_(p_f.T if transposed else p_f)
                    radius[off].fill_(master[off, :long_d, :short_d].norm())

            aspect_factors[off : off + count].fill_(math.sqrt(r / c))
            short_inv[off : off + count].fill_(1.0 / short_d)
            valid_mask[off : off + count, :long_d, :short_d].fill_(1.0)
            hyperballs_flat.extend([hb] * count)
            group_indices.extend([gi] * count)

            if is_3d:
                view = (
                    master[off : off + count, :long_d, :short_d].mT
                    if transposed
                    else master[off : off + count, :long_d, :short_d]
                )
                st["master"] = view
                st["momentum"] = (
                    mom[off : off + count, :long_d, :short_d].mT
                    if transposed
                    else mom[off : off + count, :long_d, :short_d]
                )
                st["second_moment"] = (
                    sec[off : off + count, :long_d, :1].mT
                    if transposed
                    else sec[off : off + count, :long_d, :1]
                )
                st["radius"] = radius[off : off + count].reshape(count)
                st["spectral_vector"] = vec[off : off + count, :short_d]
            else:
                view = (
                    master[off, :long_d, :short_d].T if transposed else master[off, :long_d, :short_d]
                )
                st["master"] = view
                st["momentum"] = (
                    mom[off, :long_d, :short_d].T if transposed else mom[off, :long_d, :short_d]
                )
                st["second_moment"] = (
                    sec[off, :long_d, :1].T if transposed else sec[off, :long_d, :1]
                )
                st["radius"] = radius[off].squeeze()
                st["spectral_vector"] = vec[off, :short_d]

            unpadded_views.append(view)
            slot_offsets.append((off, off + count))
            off += count

        hyperball_mask = torch.tensor(hyperballs_flat, dtype=torch.bool, device=dev).view(n_slots, 1, 1)

        shape_runs: list[tuple[int, int, int, int, int, int, bool, bool]] = []
        i = 0
        while i < len(params):
            is_3d = params[i].ndim == 3
            r, c = params[i].shape[-2], params[i].shape[-1]
            j = i + 1
            while (
                j < len(params)
                and (params[j].ndim == 3) == is_3d
                and params[j].shape[-2] == r
                and params[j].shape[-1] == c
            ):
                j += 1
            transposed = r < c
            long_d, short_d = (c, r) if transposed else (r, c)
            shape_runs.append(
                (slot_offsets[i][0], slot_offsets[j - 1][1], i, j, long_d, short_d, transposed, is_3d)
            )
            i = j

        bucket = _PaddedBucket(
            params=params,
            shapes=shapes,
            shape_runs=shape_runs,
            group_indices=group_indices,
            unpadded_views=unpadded_views,
            master=master,
            grad_buf=grad_buf,
            momentum=mom,
            second_moment=sec,
            radius=radius,
            spectral_vector=vec,
            aspect_factors=aspect_factors,
            short_inv=short_inv,
            hyperball_mask=hyperball_mask,
            valid_mask=valid_mask,
            base_step_scale=torch.zeros((n_slots, 1, 1), dtype=torch.float32, device=dev),
            dtype=dtype,
            device=dev,
            mu=mu,
            beta2=beta2,
            eps=eps,
            ns_steps=ns_steps,
            uniform_untransposed_2d=(
                len(shape_runs) == 1 and not shape_runs[0][6] and not shape_runs[0][7]
            ),
        )
        self._bucket_cache[cache_key] = bucket
        return bucket

    def _step_bucket(self, bucket: _PaddedBucket, group_lrs: list[float]) -> None:
        dtype = bucket.dtype
        if bucket.uniform_untransposed_2d:
            if dtype == torch.float32:
                grad = torch.stack([p.grad.detach() for p in bucket.params])
            else:
                grad = torch.stack([p.grad.detach().float() for p in bucket.params])
        else:
            # Padded entries of grad_buf stay zero from initialization; only valid slices are written.
            for s_start, s_end, p_start, p_end, long_d, short_d, transposed, is_3d in bucket.shape_runs:
                if p_end - p_start == 1:
                    g_raw = bucket.params[p_start].grad.detach()
                    g_f = g_raw if dtype == torch.float32 else g_raw.float()
                    if is_3d:
                        bucket.grad_buf[s_start:s_end, :long_d, :short_d].copy_(
                            g_f.mT if transposed else g_f
                        )
                    else:
                        bucket.grad_buf[s_start, :long_d, :short_d].copy_(
                            g_f.T if transposed else g_f
                        )
                elif is_3d:
                    if dtype == torch.float32:
                        cat_g = torch.cat([p.grad.detach() for p in bucket.params[p_start:p_end]], dim=0)
                    else:
                        cat_g = torch.cat(
                            [p.grad.detach().float() for p in bucket.params[p_start:p_end]], dim=0
                        )
                    bucket.grad_buf[s_start:s_end, :long_d, :short_d].copy_(
                        cat_g.mT if transposed else cat_g
                    )
                else:
                    if dtype == torch.float32:
                        stacked = torch.stack([p.grad.detach() for p in bucket.params[p_start:p_end]])
                    else:
                        stacked = torch.stack(
                            [p.grad.detach().float() for p in bucket.params[p_start:p_end]]
                        )
                    bucket.grad_buf[s_start:s_end, :long_d, :short_d].copy_(
                        stacked.mT if transposed else stacked
                    )
            grad = bucket.grad_buf

        lrs_tuple = tuple(group_lrs[gi] for gi in bucket.group_indices)
        if all(lr == 0.0 for lr in lrs_tuple):
            updated_mom, updated_sec = _padded_normuonh_moments_only(
                grad,
                bucket.momentum,
                bucket.second_moment,
                bucket.short_inv,
                bucket.valid_mask,
                bucket.mu,
                bucket.beta2,
                bucket.ns_steps,
            )
            bucket.momentum.copy_(updated_mom)
            bucket.second_moment.copy_(updated_sec)
            return

        # Avoid host->device tensor copies during WSD warmup/cooldown by factoring out a shared scalar multiplier.
        lr_mult = 1.0
        if bucket.base_lrs is not None:
            ratio: float | None = None
            uniform_scale = True
            for cur, base in zip(lrs_tuple, bucket.base_lrs):
                if base == 0.0:
                    if cur != 0.0:
                        uniform_scale = False
                        break
                else:
                    r = cur / base
                    if ratio is None:
                        ratio = r
                    elif abs(r - ratio) > 1e-12 * max(1.0, abs(ratio)):
                        uniform_scale = False
                        break
            if uniform_scale and ratio is not None:
                lr_mult = ratio
            else:
                lrs_t = torch.tensor(lrs_tuple, dtype=torch.float32, device=bucket.device).view(-1, 1, 1)
                bucket.base_step_scale.copy_(lrs_t * bucket.aspect_factors)
                bucket.base_lrs = lrs_tuple
        else:
            lrs_t = torch.tensor(lrs_tuple, dtype=torch.float32, device=bucket.device).view(-1, 1, 1)
            bucket.base_step_scale.copy_(lrs_t * bucket.aspect_factors)
            bucket.base_lrs = lrs_tuple

        step_scale = (
            bucket.base_step_scale if lr_mult == 1.0 else bucket.base_step_scale * lr_mult
        )
        use_bf16_ns = self._bf16_ns and bucket.device.type == "cuda"
        if not self._compiled:
            _padded_normuonh_step_inplace(
                bucket.master,
                grad,
                bucket.momentum,
                bucket.second_moment,
                bucket.radius,
                bucket.spectral_vector,
                step_scale,
                bucket.short_inv,
                bucket.hyperball_mask,
                bucket.valid_mask,
                bucket.mu,
                bucket.beta2,
                bucket.eps,
                bucket.ns_steps,
                use_bf16_ns,
            )
            new_master = bucket.master
        else:
            new_master, updated_mom, updated_sec, new_vec = self._step_fn(
                bucket.master,
                grad,
                bucket.momentum,
                bucket.second_moment,
                bucket.radius,
                bucket.spectral_vector,
                step_scale,
                bucket.short_inv,
                bucket.hyperball_mask,
                bucket.valid_mask,
                bucket.mu,
                bucket.beta2,
                bucket.eps,
                bucket.ns_steps,
                use_bf16_ns,
            )
            bucket.momentum.copy_(updated_mom)
            bucket.second_moment.copy_(updated_sec)
            bucket.spectral_vector.copy_(new_vec)
            bucket.master.copy_(new_master)

        if dtype == torch.float32:
            torch._foreach_copy_(bucket.params, bucket.unpadded_views)
        else:
            cast = new_master.to(dtype)
            cast_views = []
            off = 0
            for shape in bucket.shapes:
                if len(shape) == 3:
                    cnt, r, c = shape
                    cast_views.append(
                        cast[off : off + cnt, :c, :r].mT if r < c else cast[off : off + cnt, :r, :c]
                    )
                    off += cnt
                else:
                    r, c = shape
                    cast_views.append(cast[off, :c, :r].T if r < c else cast[off, :r, :c])
                    off += 1
            torch._foreach_copy_(bucket.params, cast_views)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        group_lrs = [float(group["lr"]) for group in self.param_groups]

        if self._fast_plan is not None:
            tracked, buckets = self._fast_plan
            first_p = buckets[0].params[0]
            first_st = self.state.get(first_p)
            if (
                first_st
                and first_st["master"].data_ptr() == buckets[0].master.data_ptr()
                and first_st["master"].device == first_p.device
                and all(p.grad is not None for p in tracked)
            ):
                for bucket in buckets:
                    self._step_bucket(bucket, group_lrs)
                return loss
            self._fast_plan = None

        grouped: dict[tuple, list[tuple[Tensor, int, bool]]] = defaultdict(list)
        all_params: list[Tensor] = []
        all_have_grad = True
        for gi, group in enumerate(self.param_groups):
            mu = float(group["momentum"])
            beta2 = float(group["beta2"])
            eps = float(group["eps"])
            ns_steps = int(group["ns_steps"])
            hyperball = bool(group["hyperball"])
            for p in group["params"]:
                all_params.append(p)
                if p.grad is not None:
                    grouped[(p.device, p.dtype, mu, beta2, eps, ns_steps)].append(
                        (p, gi, hyperball)
                    )
                else:
                    all_have_grad = False

        built_buckets: list[_PaddedBucket] = []
        for (dev, dtype, mu, beta2, eps, ns_steps), entries in grouped.items():
            cache_key = (dev, dtype, mu, beta2, eps, ns_steps, tuple(id(e[0]) for e in entries))
            bucket = self._get_or_build_bucket(cache_key, entries, dev, dtype, mu, beta2, eps, ns_steps)
            built_buckets.append(bucket)
            self._step_bucket(bucket, group_lrs)

        if all_have_grad and built_buckets:
            self._fast_plan = (all_params, built_buckets)
        return loss


@dataclass
class _NAdamFlatBucket:
    params: list[Tensor]
    states: list[dict]
    group_indices: list[int]
    numels: tuple[int, ...]
    shapes: tuple[tuple[int, ...], ...]
    exp_avg: Tensor
    exp_avg_sq: Tensor
    base_lr_vec: Tensor
    dtype: torch.dtype
    device: torch.device
    mu: float
    beta2: float
    eps: float
    step: int
    base_lrs: tuple[float, ...] | None = None


class NAdam(torch.optim.Optimizer):
    """Constant-momentum Nesterov Adam matching pretrain-experiment (no warming ramp).

    Packs all same-device/dtype/hyperparameter parameters across param groups into one
    contiguous 1D FP32 state buffer so MPS, CUDA, and CPU run a single fused set of
    elementwise kernels per step instead of launching kernels per parameter tensor.
    """

    def __init__(
        self,
        params,
        lr: float = DEFAULT_LR,
        momentum: float = 0.95,
        beta2: float = 0.95,
        eps: float = 1e-8,
    ) -> None:
        defaults = {"lr": lr, "momentum": momentum, "beta2": beta2, "eps": eps}
        super().__init__(params, defaults)
        self._bucket_cache: dict[tuple, _NAdamFlatBucket] = {}
        self._fast_plan: tuple[list[Tensor], list[_NAdamFlatBucket]] | None = None

    def _get_or_build_bucket(
        self,
        cache_key: tuple,
        entries: list[tuple[Tensor, int]],
        dev: torch.device,
        dtype: torch.dtype,
        mu: float,
        beta2: float,
        eps: float,
        step: int,
    ) -> _NAdamFlatBucket:
        bucket = self._bucket_cache.get(cache_key)
        if bucket is not None:
            first_p = bucket.params[0]
            first_st = self.state.get(first_p)
            if (
                first_st
                and first_st["exp_avg"].data_ptr() == bucket.exp_avg.data_ptr()
                and first_st["exp_avg"].device == first_p.device
                and first_st["step"] == bucket.step
            ):
                return bucket

        params = [e[0] for e in entries]
        group_indices = [e[1] for e in entries]
        numels = tuple(p.numel() for p in params)
        shapes = tuple(tuple(p.shape) for p in params)
        total = sum(numels)

        exp_avg = torch.zeros(total, dtype=torch.float32, device=dev)
        exp_avg_sq = torch.zeros(total, dtype=torch.float32, device=dev)
        base_lr_vec = torch.zeros(total, dtype=torch.float32, device=dev)

        states: list[dict] = []
        off = 0
        for p, n in zip(params, numels):
            st = self.state[p]
            if st:
                exp_avg[off : off + n].copy_(st["exp_avg"].to(dev, dtype=torch.float32).reshape(-1))
                exp_avg_sq[off : off + n].copy_(st["exp_avg_sq"].to(dev, dtype=torch.float32).reshape(-1))
            else:
                st["step"] = step
            st["exp_avg"] = exp_avg[off : off + n].view(p.shape)
            st["exp_avg_sq"] = exp_avg_sq[off : off + n].view(p.shape)
            states.append(st)
            off += n

        bucket = _NAdamFlatBucket(
            params=params,
            states=states,
            group_indices=group_indices,
            numels=numels,
            shapes=shapes,
            exp_avg=exp_avg,
            exp_avg_sq=exp_avg_sq,
            base_lr_vec=base_lr_vec,
            dtype=dtype,
            device=dev,
            mu=mu,
            beta2=beta2,
            eps=eps,
            step=step,
        )
        self._bucket_cache[cache_key] = bucket
        return bucket

    def _step_bucket(self, bucket: _NAdamFlatBucket, group_lrs: list[float]) -> None:
        bucket.step += 1
        step = bucket.step
        mu = bucket.mu
        beta2 = bucket.beta2
        eps = bucket.eps
        dtype = bucket.dtype

        if len(bucket.params) == 1:
            g0 = bucket.params[0].grad.detach().reshape(-1)
            flat_g = g0 if dtype == torch.float32 else g0.float()
        elif dtype == torch.float32:
            flat_g = torch.cat([p.grad.detach().reshape(-1) for p in bucket.params])
        else:
            flat_g = torch.cat([p.grad.detach().float().reshape(-1) for p in bucket.params])

        bucket.exp_avg.lerp_(flat_g, 1.0 - mu)
        bucket.exp_avg_sq.mul_(beta2).addcmul_(flat_g, flat_g, value=1.0 - beta2)

        lrs_tuple = tuple(group_lrs[gi] for gi in bucket.group_indices)
        if not all(lr == 0.0 for lr in lrs_tuple):
            lr_mult = 1.0
            if bucket.base_lrs is not None:
                ratio: float | None = None
                uniform_scale = True
                for cur, base in zip(lrs_tuple, bucket.base_lrs):
                    if base == 0.0:
                        if cur != 0.0:
                            uniform_scale = False
                            break
                    else:
                        r = cur / base
                        if ratio is None:
                            ratio = r
                        elif abs(r - ratio) > 1e-12 * max(1.0, abs(ratio)):
                            uniform_scale = False
                            break
                if uniform_scale and ratio is not None:
                    lr_mult = ratio
                else:
                    bucket.base_lrs = None

            if bucket.base_lrs is None:
                off = 0
                for lr_val, n in zip(lrs_tuple, bucket.numels):
                    bucket.base_lr_vec[off : off + n].fill_(lr_val)
                    off += n
                bucket.base_lrs = lrs_tuple

            denom = (bucket.exp_avg_sq / (1.0 - beta2**step)).sqrt_().add_(eps)
            g_coeff = -lr_mult * (1.0 - mu) / (1.0 - mu**step)
            m_coeff = -lr_mult * mu / (1.0 - mu ** (step + 1))
            delta = (g_coeff * flat_g + m_coeff * bucket.exp_avg).mul_(bucket.base_lr_vec).div_(denom)

            if len(bucket.params) == 1:
                d0 = delta.view(bucket.shapes[0])
                bucket.params[0].add_(d0 if dtype == torch.float32 else d0.to(dtype))
            else:
                chunks = delta.split(bucket.numels)
                if dtype == torch.float32:
                    torch._foreach_add_(
                        bucket.params,
                        [c.view(sh) for c, sh in zip(chunks, bucket.shapes)],
                    )
                else:
                    for p, c, sh in zip(bucket.params, chunks, bucket.shapes):
                        p.add_(c.view(sh).to(dtype))

        for s in bucket.states:
            s["step"] = step

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        group_lrs = [float(group["lr"]) for group in self.param_groups]

        if self._fast_plan is not None:
            tracked, buckets = self._fast_plan
            first_p = buckets[0].params[0]
            first_st = self.state.get(first_p)
            if (
                first_st
                and first_st["exp_avg"].data_ptr() == buckets[0].exp_avg.data_ptr()
                and first_st["exp_avg"].device == first_p.device
                and first_st["step"] == buckets[0].step
                and all(p.grad is not None for p in tracked)
            ):
                for bucket in buckets:
                    self._step_bucket(bucket, group_lrs)
                return loss
            self._fast_plan = None

        grouped: dict[tuple, list[tuple[Tensor, int]]] = defaultdict(list)
        all_params: list[Tensor] = []
        all_have_grad = True
        for gi, group in enumerate(self.param_groups):
            mu = float(group["momentum"])
            beta2 = float(group["beta2"])
            eps = float(group["eps"])
            for p in group["params"]:
                all_params.append(p)
                if p.grad is not None:
                    st = self.state.get(p)
                    step = int(st["step"]) if st else 0
                    grouped[(p.device, p.dtype, mu, beta2, eps, step)].append((p, gi))
                else:
                    all_have_grad = False

        built_buckets: list[_NAdamFlatBucket] = []
        for (dev, dtype, mu, beta2, eps, step), entries in grouped.items():
            cache_key = (dev, dtype, mu, beta2, eps, tuple(id(e[0]) for e in entries))
            bucket = self._get_or_build_bucket(cache_key, entries, dev, dtype, mu, beta2, eps, step)
            built_buckets.append(bucket)
            self._step_bucket(bucket, group_lrs)

        if all_have_grad and built_buckets:
            self._fast_plan = (all_params, built_buckets)
        return loss


@dataclass(frozen=True)
class WSDSchedule:
    """Warmup -> Stable -> Cooldown (1 - sqrt(u)) schedule over 1..total_steps."""

    total_steps: int
    warmup_frac: float = 0.02
    cooldown_frac: float = 0.25

    def __post_init__(self) -> None:
        if self.total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {self.total_steps}")
        if not 0.0 <= self.warmup_frac <= 1.0:
            raise ValueError(f"warmup_frac must be in [0, 1], got {self.warmup_frac}")
        if not 0.0 <= self.cooldown_frac <= 1.0:
            raise ValueError(f"cooldown_frac must be in [0, 1], got {self.cooldown_frac}")
        if self.warmup_steps + self.cooldown_steps > self.total_steps:
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) + cooldown_steps ({self.cooldown_steps}) "
                f"exceeds total_steps ({self.total_steps})"
            )

    @property
    def warmup_steps(self) -> int:
        return round(self.warmup_frac * self.total_steps)

    @property
    def cooldown_steps(self) -> int:
        return round(self.cooldown_frac * self.total_steps)

    @property
    def stable_end(self) -> int:
        return self.total_steps - self.cooldown_steps

    def multiplier(self, step: int) -> float:
        """Pure function of 1-indexed global step in 1..total_steps."""
        if not 1 <= step <= self.total_steps:
            raise ValueError(f"step {step} outside 1..{self.total_steps}")
        w = self.warmup_steps
        if w > 0 and step <= w:
            return step / w
        if step <= self.stable_end:
            return 1.0
        u = (step - self.stable_end) / self.cooldown_steps
        return 1.0 - math.sqrt(u)

    def phase(self, step: int) -> str:
        if not 1 <= step <= self.total_steps:
            raise ValueError(f"step {step} outside 1..{self.total_steps}")
        if self.warmup_steps > 0 and step <= self.warmup_steps:
            return "warmup"
        if step <= self.stable_end:
            return "stable"
        return "cooldown"


OPTIMIZER_GROUPS = (
    ("normuonh", FREE_CONTROL_GROUP),
    ("nadam", "nadam_router", "nadam_gain"),
)


def split_parameters(model: torch.nn.Module) -> dict[str, list[torch.nn.Parameter]]:
    groups = {name: [] for names in OPTIMIZER_GROUPS for name in names}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        rate_name = matrix_rate_name(name, parameter) or nadam_rate_name(name)
        groups[rate_name].append(parameter)
    return groups


def build_optimizers_from_named(
    named_params,
    *,
    lr: float = DEFAULT_LR,
    mup_ratio: float = 1.0,
    compile: bool = False,
    compile_mode: str = "default",
    bf16_ns: bool = False,
    batched_dim: bool = False,
) -> list[torch.optim.Optimizer]:
    """Build NorMuonH + NAdam from `(name, param)` pairs (shared by single-seed and batched models)."""
    groups: dict[str, list[torch.nn.Parameter]] = {
        name: [] for names in OPTIMIZER_GROUPS for name in names
    }
    for name, parameter in named_params:
        if not parameter.requires_grad:
            continue
        probe = parameter[0] if batched_dim else parameter
        rate_name = matrix_rate_name(name, probe) or nadam_rate_name(name)
        groups[rate_name].append(parameter)

    budget = lr * NORMUONH_LR_RATIO
    rates = {
        "normuonh": budget,
        FREE_CONTROL_GROUP: budget * CONTROL_LR_SCALE,
        "nadam": lr,
        "nadam_router": lr * mup_ratio,
        "nadam_gain": budget,
    }

    def make_group(name: str, **extra) -> dict:
        return {
            "params": groups[name],
            "lr": rates[name],
            "rate_name": name,
            "stable_lr": rates[name],
            **extra,
        }

    normuonh = NorMuonH(
        [make_group(name, hyperball=is_hyperball_group(name)) for name in OPTIMIZER_GROUPS[0]],
        lr=budget,
        compile=compile,
        compile_mode=compile_mode,
        bf16_ns=bf16_ns,
    )
    nadam = NAdam([make_group(name) for name in OPTIMIZER_GROUPS[1]], lr=lr)
    return [normuonh, nadam]


def build_optimizers(
    model: torch.nn.Module,
    *,
    lr: float = DEFAULT_LR,
    mup_ratio: float | None = None,
    compile: bool = False,
    compile_mode: str = "default",
    bf16_ns: bool = False,
) -> list[torch.optim.Optimizer]:
    """Build the NorMuonH + NAdam stack with stable rates keyed to one base lr."""
    if mup_ratio is None:
        cfg = getattr(model, "cfg", None)
        mup_ratio = float(getattr(cfg, "mup_ratio", 1.0))
    return build_optimizers_from_named(
        model.named_parameters(),
        lr=lr,
        mup_ratio=mup_ratio,
        compile=compile,
        compile_mode=compile_mode,
        bf16_ns=bf16_ns,
        batched_dim=False,
    )


def apply_schedule(
    optimizers: list[torch.optim.Optimizer],
    schedule: WSDSchedule,
    step: int,
) -> dict[str, float]:
    """Set every parameter group's lr from the shared WSD multiplier at 1-indexed step."""
    mult = schedule.multiplier(step)
    rates: dict[str, float] = {}
    for optimizer in optimizers:
        for group in optimizer.param_groups:
            rate = group["stable_lr"] * mult
            group["lr"] = rate
            rates[group["rate_name"]] = rate
    return rates
