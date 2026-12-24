"""Shared device, CUDA/Hopper backend configuration, checkpointing, and worker-pool utilities."""

from __future__ import annotations

import contextlib
import multiprocessing as mp
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

ETAOIN_DOC = "https://github.com/stdlogits/tga-algzoo-experiment/blob/main/docs/etaoin.md"

_CUDA_CONFIGURED = False
_WORKER_DEVICE: str | None = None


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve `"auto"` to CUDA -> MPS -> CPU, or wrap an explicit device spec."""
    if isinstance(device, torch.device):
        return device
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_eval_device_dtype(
    device: str | torch.device | None,
    dtype: torch.dtype | None,
    *,
    fallback_device: torch.device,
    work_size: int = 0,
    default_dtype: torch.dtype = torch.float32,
) -> tuple[torch.device, torch.dtype]:
    """Resolve `(device, dtype)` for mechanistic evaluation passes (`simplify`, `unit_graph`).

    When `device="auto"`, selects CUDA when available, MPS for sufficiently large workloads
    (`work_size >= 32768`), else CPU. Clamps unsupported `float64` on MPS to `float32`.
    """
    if device == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif torch.backends.mps.is_available() and work_size >= 32768:
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    elif device is None:
        dev = fallback_device
    else:
        dev = torch.device(device)

    if dtype is None:
        dt = default_dtype
    elif dev.type == "mps" and dtype == torch.float64:
        dt = torch.float32
    else:
        dt = dtype

    if dev.type == "cuda":
        configure_cuda_backend(dev)
    return dev, dt


def configure_cuda_backend(device: torch.device | str | None = None) -> None:
    """Idempotently enable Hopper/Ampere Tensor Core fast paths (TF32 + Flash/MemEff SDPA)."""
    global _CUDA_CONFIGURED
    if _CUDA_CONFIGURED:
        return
    if device is not None and torch.device(device).type != "cuda":
        return
    if not torch.cuda.is_available():
        return
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(True)
    if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    _CUDA_CONFIGURED = True


def parse_amp_dtype(amp_dtype: str | torch.dtype | None) -> torch.dtype | None:
    if amp_dtype is None or amp_dtype in ("none", "fp32", "float32", torch.float32):
        return None
    if amp_dtype in ("bf16", "bfloat16", torch.bfloat16):
        return torch.bfloat16
    if amp_dtype in ("fp16", "float16", torch.float16):
        return torch.float16
    raise ValueError(f"Unsupported amp_dtype: {amp_dtype!r}")


def parse_eval_dtype(dtype: str | torch.dtype | None) -> torch.dtype | None:
    if dtype is None:
        return None
    if isinstance(dtype, torch.dtype):
        return dtype
    table = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp64": torch.float64,
        "float64": torch.float64,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if dtype not in table:
        raise ValueError(f"Unsupported eval dtype: {dtype!r}")
    return table[dtype]


def autocast_ctx(
    device: torch.device, amp_dtype: str | torch.dtype | None = None
) -> contextlib.AbstractContextManager:
    """Autocast context for CUDA BF16/FP16 execution; nullcontext on CPU/MPS or when disabled."""
    dt = parse_amp_dtype(amp_dtype)
    if dt is not None and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=dt)
    return contextlib.nullcontext()


def to_device_async(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Move a CPU tensor to `device`, using pinned memory + non-blocking H2D on CUDA."""
    if tensor.device == device:
        return tensor
    if device.type == "cuda" and tensor.device.type == "cpu":
        return tensor.pin_memory().to(device, non_blocking=True)
    return tensor.to(device)


def save_state_dict_checkpoint(
    path: Path,
    state_dict: dict[str, torch.Tensor],
    model_cfg,
    train_cfg,
    *,
    n_params: int,
    step: int,
    eval_metrics: dict,
) -> None:
    """Atomically write a standard checkpoint payload."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "step": step,
        "n_params": n_params,
        "model_config": model_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "eval_metrics": eval_metrics,
        "state_dict": state_dict,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _init_device_worker(device_queue, threads: int) -> None:
    global _WORKER_DEVICE
    _WORKER_DEVICE = device_queue.get()
    torch.set_num_threads(threads)
    if _WORKER_DEVICE.startswith("cuda"):
        configure_cuda_backend(_WORKER_DEVICE)


def worker_device(default: str = "cpu") -> str:
    """Return the device assigned to the current worker process (or `default`)."""
    return _WORKER_DEVICE if _WORKER_DEVICE is not None else default


def run_device_pool(
    worker_fn: Callable[[Any], Any],
    jobs: Sequence[Any],
    *,
    devices: list[str] | None = None,
    workers: int = 1,
    threads: int = 1,
    on_result: Callable[[int, int, Any], None] | None = None,
) -> list[Any]:
    """Run `worker_fn` across a spawn pool with optional heterogeneous device assignment."""
    if not jobs:
        return []
    n_total = len(jobs)
    results: list[Any] = []
    ctx = mp.get_context("spawn")
    if devices:
        with ctx.Manager() as mgr:
            q = mgr.Queue()
            for dev in devices:
                q.put(dev)
            with ctx.Pool(len(devices), initializer=_init_device_worker, initargs=(q, threads)) as pool:
                for i, r in enumerate(pool.imap_unordered(worker_fn, jobs), 1):
                    results.append(r)
                    if on_result is not None:
                        on_result(i, n_total, r)
    else:
        with ctx.Pool(workers) as pool:
            for i, r in enumerate(pool.imap_unordered(worker_fn, jobs), 1):
                results.append(r)
                if on_result is not None:
                    on_result(i, n_total, r)
    return results
