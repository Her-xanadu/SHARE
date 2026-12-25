"""SHARE 来源感知分层加权方法与主实验接口。"""

from .experiment import (
    PreparedDataset,
    TrainConfig,
    TrainingResult,
    load_prepared_dataset,
    run_share_experiment,
    train_weighted_detector,
)
from .loss import weighted_cross_entropy
from .method import SHAREInputs, SHAREResult, compute_share_weights
from .metrics import evaluate_predictions
from .model import Detector, predict_probabilities

__all__ = [
    "Detector",
    "PreparedDataset",
    "SHAREInputs",
    "SHAREResult",
    "TrainConfig",
    "TrainingResult",
    "compute_share_weights",
    "evaluate_predictions",
    "load_prepared_dataset",
    "predict_probabilities",
    "run_share_experiment",
    "train_weighted_detector",
    "weighted_cross_entropy",
]
