"""Model architectures, optimizers, tasks, training loops, and zoo/census runners."""

from .arch import (
    AlgZooRNN,
    BGDNTransformer,
    BTGAAttention,
    BTGATransformer,
    GatedDeltaNet,
    HybridTransformer,
    ModelConfig,
    build_model,
    count_parameters,
    fla_gdn_available,
)
from .batched import BatchedModel, train_batched
from .optim import (
    DEFAULT_LR,
    NORMUONH_LR_RATIO,
    NAdam,
    NorMuonH,
    WSDSchedule,
    apply_schedule,
    build_optimizers,
    split_parameters,
)
from .tasks import TASK_REGISTRY, TaskSpec, enumerate_discrete, get_task, sample_batch
from .train import TrainConfig, evaluate, evaluate_weight_noise, load_checkpoint, train

__all__ = [
    "DEFAULT_LR",
    "NORMUONH_LR_RATIO",
    "TASK_REGISTRY",
    "AlgZooRNN",
    "BGDNTransformer",
    "BTGAAttention",
    "BTGATransformer",
    "BatchedModel",
    "GatedDeltaNet",
    "HybridTransformer",
    "ModelConfig",
    "NAdam",
    "NorMuonH",
    "TaskSpec",
    "TrainConfig",
    "WSDSchedule",
    "apply_schedule",
    "build_model",
    "build_optimizers",
    "count_parameters",
    "enumerate_discrete",
    "evaluate",
    "evaluate_weight_noise",
    "fla_gdn_available",
    "get_task",
    "load_checkpoint",
    "sample_batch",
    "split_parameters",
    "train",
    "train_batched",
]
