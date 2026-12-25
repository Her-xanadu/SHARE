"""SHARE 主实验训练与端到端运行流程。"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .loss import weighted_cross_entropy
from .method import SHAREInputs, SHAREResult, compute_share_weights
from .metrics import evaluate_predictions
from .model import Detector, predict_probabilities
from .preprocessing import apply_standardizer, fit_standardizer

DEFAULT_TRAIN_SEED = 97802
DEFAULT_SEED_OFFSET = 17
DEFAULT_EPOCHS = 30
DEFAULT_BATCH_SIZE = 2048
DEFAULT_LEARNING_RATE = 1e-3
BENIGN_CLASS_NAMES = frozenset({"BENIGN", "benign", "normal", "Normal"})


@dataclass(frozen=True)
class TrainConfig:
    """SHARE 主实验加权交叉熵训练配置。"""

    epochs: int = DEFAULT_EPOCHS
    batch_size: int = DEFAULT_BATCH_SIZE
    learning_rate: float = DEFAULT_LEARNING_RATE
    base_seed: int = DEFAULT_TRAIN_SEED
    offset: int = DEFAULT_SEED_OFFSET
    variance_floor: float = 1e-8
    device: str = "cpu"


@dataclass(frozen=True)
class TrainingResult:
    """单次 SHARE 主实验训练与测试结果。"""

    model: Detector
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    probabilities: np.ndarray
    metrics: dict[str, float] | None
    train_seed: int
    init_state_sha256: str
    epoch0_order_sha256: str


@dataclass(frozen=True)
class PreparedDataset:
    """从预处理目录加载的主实验数据结构。"""

    dataset_name: str
    class_count: int
    class_names: tuple[str, ...]
    benign_class: int
    train_features: np.ndarray
    observed_labels: np.ndarray
    train_source_ids: np.ndarray
    test_features: np.ndarray
    test_indices: np.ndarray
    test_clean_labels: np.ndarray | None


def _state_dict_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _infer_benign_class(class_names: tuple[str, ...]) -> int:
    matches = [idx for idx, name in enumerate(class_names) if name in BENIGN_CLASS_NAMES]
    if len(matches) == 1:
        return matches[0]
    return 0


def _load_feature_rows(method_dir: Path, row_indices: np.ndarray) -> np.ndarray:
    single_path = method_dir / "features.npy"
    split_a = method_dir / "features_a.npy"
    split_b = method_dir / "features_b.npy"
    if split_a.exists() and split_b.exists():
        xa = np.load(split_a, mmap_mode="r", allow_pickle=False)
        xb = np.load(split_b, mmap_mode="r", allow_pickle=False)
        return np.concatenate(
            [
                np.asarray(xa[row_indices], dtype=np.float32),
                np.asarray(xb[row_indices], dtype=np.float32),
            ],
            axis=1,
        )
    if single_path.exists():
        x = np.load(single_path, mmap_mode="r", allow_pickle=False)
        return np.asarray(x[row_indices], dtype=np.float32)
    raise FileNotFoundError(
        f"Expected either features.npy or (features_a.npy, features_b.npy) under {method_dir}"
    )


def load_prepared_dataset(
    data_root: str | Path,
    noise_root: str | Path | None = None,
    *,
    benign_class: int | None = None,
    load_test_labels: bool = True,
) -> PreparedDataset:
    """加载主实验预处理目录与观测噪声包。

    目录约定：
      - `<data_root>/object_manifest.json`: 含 `class_count`、`class_names`（及可选 `dataset_name`）
      - `<data_root>/method/features.npy` 或 (`features_a.npy` + `features_b.npy`)
      - `<data_root>/method/group_id.npy`、`test_indices.npy`
      - `<noise_root>/package/train_rows.npy`、`y_observed.npy`（省略 noise_root 时读取 `<data_root>/package/`）
      - 可选 `<data_root>/audit/test_indices.npy`、`test_clean_labels.npy`（仅用于训练后评估）
    """
    data_dir = Path(data_root)
    package_dir = (Path(noise_root) / "package") if noise_root is not None else (data_dir / "package")
    method_dir = data_dir / "method"

    manifest = json.loads((data_dir / "object_manifest.json").read_text(encoding="utf-8"))
    class_count = int(manifest["class_count"])
    class_names = tuple(manifest.get("class_names", [f"class_{i}" for i in range(class_count)]))
    resolved_benign = _infer_benign_class(class_names) if benign_class is None else int(benign_class)

    train_rows = np.load(package_dir / "train_rows.npy", allow_pickle=False).astype(np.int64)
    observed_labels = np.load(package_dir / "y_observed.npy", allow_pickle=False).astype(np.int64)
    group_all = np.load(method_dir / "group_id.npy", mmap_mode="r", allow_pickle=False)
    test_indices = np.load(method_dir / "test_indices.npy", allow_pickle=False).astype(np.int64)

    if train_rows.ndim != 1 or observed_labels.ndim != 1 or len(train_rows) != len(observed_labels):
        raise ValueError("train_rows and y_observed must be aligned one-dimensional arrays")

    train_features = _load_feature_rows(method_dir, train_rows)
    train_source_ids = np.asarray(group_all[train_rows], dtype=np.int64)
    test_features = _load_feature_rows(method_dir, test_indices)

    test_clean_labels = None
    audit_idx_path = data_dir / "audit" / "test_indices.npy"
    audit_lbl_path = data_dir / "audit" / "test_clean_labels.npy"
    if load_test_labels and audit_idx_path.exists() and audit_lbl_path.exists():
        audit_rows = np.load(audit_idx_path, allow_pickle=False).astype(np.int64)
        clean_all = np.load(audit_lbl_path, allow_pickle=False).astype(np.int64)
        if np.any(audit_rows[1:] < audit_rows[:-1]):
            raise ValueError("audit/test_indices.npy must be sorted in nondecreasing order")
        positions = np.searchsorted(audit_rows, test_indices)
        valid = positions < len(audit_rows)
        if not np.all(valid) or not np.array_equal(audit_rows[positions[valid]], test_indices[valid]):
            raise ValueError("method/test_indices.npy does not match audit/test_indices.npy")
        test_clean_labels = clean_all[positions]

    return PreparedDataset(
        dataset_name=str(manifest.get("dataset_name", data_dir.name)),
        class_count=class_count,
        class_names=class_names,
        benign_class=resolved_benign,
        train_features=train_features,
        observed_labels=observed_labels,
        train_source_ids=train_source_ids,
        test_features=test_features,
        test_indices=test_indices,
        test_clean_labels=test_clean_labels,
    )


def train_weighted_detector(
    train_features: np.ndarray,
    observed_labels: np.ndarray,
    weights: np.ndarray,
    test_features: np.ndarray,
    class_count: int,
    config: TrainConfig = TrainConfig(),
    *,
    test_labels: np.ndarray | None = None,
    benign_class: int = 0,
) -> TrainingResult:
    """使用预先生成的 SHARE 固定权重训练 Detector 并在测试集上输出概率与指标。"""
    x_train = np.asarray(train_features, dtype=np.float32)
    y_obs = np.asarray(observed_labels, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float32)
    x_test = np.asarray(test_features, dtype=np.float32)

    if x_train.ndim != 2 or x_test.ndim != 2 or x_train.shape[1] != x_test.shape[1]:
        raise ValueError("train_features and test_features must be 2D arrays with matching feature dim")
    if y_obs.ndim != 1 or w.ndim != 1 or len(y_obs) != len(x_train) or len(w) != len(x_train):
        raise ValueError("train_features, observed_labels, and weights must have matching lengths")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("weights must be finite and nonnegative")
    if config.epochs < 1 or config.batch_size < 1 or config.learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive")
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    device = torch.device(config.device)
    mean, scale = fit_standardizer(x_train, config.variance_floor)
    x_train_std = np.ascontiguousarray(apply_standardizer(x_train, mean, scale), dtype=np.float32)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    seed = int(config.base_seed + config.offset)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = Detector(x_train.shape[1], class_count).to(device)
    init_state_sha = _state_dict_sha256(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    x_tensor = torch.from_numpy(x_train_std)
    y_tensor = torch.from_numpy(np.ascontiguousarray(y_obs, dtype=np.int64))
    w_tensor = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32))

    rng = np.random.default_rng(seed)
    epoch0_order_sha = ""
    num_train = len(x_train)
    model.train()
    for epoch in range(config.epochs):
        order = rng.permutation(num_train)
        if epoch == 0:
            epoch0_order_sha = hashlib.sha256(
                np.ascontiguousarray(order, dtype=np.int64).tobytes()
            ).hexdigest()
        for start in range(0, num_train, config.batch_size):
            idx = order[start : start + config.batch_size]
            batch_x = x_tensor[idx].to(device)
            batch_y = y_tensor[idx].to(device)
            batch_w = w_tensor[idx].to(device)
            logits = model(batch_x)
            loss = weighted_cross_entropy(logits, batch_y, batch_w)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    probabilities = predict_probabilities(
        model, x_test, mean, scale, device=device, batch_size=config.batch_size
    )
    metrics = (
        evaluate_predictions(test_labels, probabilities, class_count, benign_class=benign_class)
        if test_labels is not None
        else None
    )
    return TrainingResult(
        model=model,
        feature_mean=mean,
        feature_scale=scale,
        probabilities=probabilities,
        metrics=metrics,
        train_seed=seed,
        init_state_sha256=init_state_sha,
        epoch0_order_sha256=epoch0_order_sha,
    )


def run_share_experiment(
    train_features: np.ndarray,
    observed_labels: np.ndarray,
    source_ids: np.ndarray,
    test_features: np.ndarray,
    share_settings: SHAREInputs,
    train_config: TrainConfig = TrainConfig(),
    *,
    test_labels: np.ndarray | None = None,
    benign_class: int = 0,
    allow_degenerate: bool = True,
) -> tuple[SHAREResult, TrainingResult]:
    """端到端运行 SHARE 主实验：离线统一算法 1 构权 -> 加权交叉熵训练 -> 测试集评估。"""
    share_result = compute_share_weights(
        train_features,
        observed_labels,
        source_ids,
        share_settings,
        allow_degenerate=allow_degenerate,
    )
    train_result = train_weighted_detector(
        train_features,
        observed_labels,
        share_result.weights,
        test_features,
        share_settings.class_count,
        train_config,
        test_labels=test_labels,
        benign_class=benign_class,
    )
    return share_result, train_result
