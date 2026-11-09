"""组合论文中的训练前构权步骤。"""

from dataclasses import dataclass

import numpy as np

from .allocation import allocate_source_weights
from .neighborhood import external_support
from .preprocessing import source_statistics, standardize
from .source_budget import estimate_source_budget


@dataclass(frozen=True)
class SHAREInputs:
    """方法计算所需的设置；使用者根据具体场景提供。"""

    class_count: int
    variance_floor: float
    minimum_pure_sources: int
    minimum_positive_conflicts: int
    minimum_weight_ratio: float
    low_weight_threshold: float
    maximum_low_weight_fraction: float
    minimum_changed_mixed_sources: int
    minimum_source_change: float
    neighbor_cap: int
    neighbor_chunk_size: int
    tie_break_scale: float
    exponent: float
    device: str


@dataclass(frozen=True)
class SHAREResult:
    """与训练样本和来源一一对应的权重及中间计算结果。"""

    weights: np.ndarray
    source_row_weight: np.ndarray
    support: np.ndarray
    source_inverse: np.ndarray
    source_counts: np.ndarray
    label_histogram: np.ndarray
    source_means: np.ndarray
    budget_failures: tuple[str, ...]


def _validate_inputs(features, observed_labels, source_ids, settings):
    """检查行对齐、类别范围和影响运算定义的输入条件。"""
    x = np.asarray(features)
    labels = np.asarray(observed_labels)
    groups = np.asarray(source_ids)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1]:
        raise ValueError("features must be a nonempty two-dimensional array")
    if labels.ndim != 1 or groups.ndim != 1:
        raise ValueError("observed_labels and source_ids must be one-dimensional")
    if len(labels) != len(x) or len(groups) != len(x):
        raise ValueError("features, observed_labels and source_ids must be aligned")
    if labels.dtype.kind not in "iu" or groups.dtype.kind not in "iu":
        raise ValueError("observed_labels and source_ids must contain integers")
    if not np.isfinite(x).all():
        raise ValueError("features must contain finite values")
    if settings.class_count < 2 or np.any(labels < 0) or np.any(labels >= settings.class_count):
        raise ValueError("observed labels must be in the class range")
    if len(np.unique(groups)) < 2:
        raise ValueError("at least two training sources are required")
    if not np.isfinite(settings.variance_floor) or settings.variance_floor <= 0:
        raise ValueError("variance_floor must be finite and positive")
    if settings.minimum_pure_sources < 1 or settings.minimum_positive_conflicts < 1:
        raise ValueError("source count thresholds must be positive")
    if settings.neighbor_cap < 1 or settings.neighbor_chunk_size < 1:
        raise ValueError("neighbor count and chunk size must be positive")
    if not np.isfinite(settings.exponent) or settings.exponent <= 0:
        raise ValueError("exponent must be finite and positive")
    if not np.isfinite(settings.tie_break_scale) or settings.tie_break_scale < 0:
        raise ValueError("tie_break_scale must be finite and nonnegative")
    checks = (settings.minimum_weight_ratio, settings.low_weight_threshold,
              settings.maximum_low_weight_fraction, settings.minimum_source_change)
    if not np.isfinite(checks).all() or any(value < 0 for value in checks):
        raise ValueError("budget diagnostic thresholds must be finite and nonnegative")
    if settings.minimum_changed_mixed_sources < 0:
        raise ValueError("minimum_changed_mixed_sources must be nonnegative")
    return x, labels, groups


def compute_share_weights(features, observed_labels, source_ids, settings, *, allow_degenerate):
    """根据训练特征与观测标签生成 SHARE 权重。

    先计算来源预算，再计算跨来源邻域支持，最后在保留每个来源总权重的
    条件下分配样本权重。来源预算自检未通过时，由 allow_degenerate 决定
    是否继续。训练和推理均不需要改写观测标签。
    """
    x, labels, groups = _validate_inputs(features, observed_labels, source_ids, settings)
    standardized = standardize(x, settings.variance_floor)
    inverse, counts, histogram, means = source_statistics(
        standardized, labels, groups, settings.class_count
    )
    budget, failures = estimate_source_budget(
        means, histogram, inverse, settings.minimum_pure_sources,
        settings.minimum_positive_conflicts, settings.minimum_weight_ratio,
        settings.low_weight_threshold, settings.maximum_low_weight_fraction,
        settings.minimum_changed_mixed_sources, settings.minimum_source_change,
    )
    if failures and not allow_degenerate:
        raise ValueError("source budget self-check failed: " + ", ".join(failures))
    support = external_support(
        means, histogram, settings.neighbor_cap, settings.neighbor_chunk_size,
        settings.tie_break_scale, settings.device,
    )
    weights = allocate_source_weights(budget, support, labels, inverse, settings.exponent)
    return SHAREResult(
        weights, budget, support, inverse, counts, histogram, means, tuple(failures)
    )
