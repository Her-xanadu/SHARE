"""组合 SHARE 统一算法 1 的离线构权步骤。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .allocation import allocate_source_weights, detect_sparse_sources
from .neighborhood import external_support
from .preprocessing import source_statistics, standardize
from .source_budget import estimate_source_budget_with_diagnostics


@dataclass(frozen=True)
class SHAREInputs:
    """SHARE 离线构权配置；默认参数对应论文统一默认配置（m=16, α_s=1, γ=2）。"""

    class_count: int
    variance_floor: float = 1e-8
    minimum_pure_sources: int = 3
    minimum_positive_conflicts: int = 30
    minimum_weight_ratio: float = 1.05
    low_weight_threshold: float = 0.5
    maximum_low_weight_fraction: float = 0.5
    minimum_changed_mixed_sources: int = 1
    minimum_source_change: float = 1e-12
    neighbor_cap: int = 16
    neighbor_chunk_size: int = 256
    tie_break_scale: float = 1e-9
    exponent: float = 2.0
    device: str = "cpu"
    smoothing: float = 1.0
    anchor_self_consistency_cutoff: float = 0.5
    max_anchor_guard_iters: int = 3
    enable_per_class_guards: bool = True


@dataclass(frozen=True)
class SHAREResult:
    """与训练样本和来源一一对应的权重、中间统计及安全退化保护诊断。"""

    weights: np.ndarray
    source_row_weight: np.ndarray
    support: np.ndarray
    source_inverse: np.ndarray
    source_counts: np.ndarray
    label_histogram: np.ndarray
    source_means: np.ndarray
    budget_failures: tuple[str, ...]
    guard1_invalidated_classes: tuple[int, ...] = ()
    guard2_sparse_classes: tuple[int, ...] = ()
    guard2_triggered_mixed: bool = False
    global_fallback_triggered: bool = False


def _validate_inputs(features, observed_labels, source_ids, settings: SHAREInputs):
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
    if not np.isfinite(settings.smoothing) or settings.smoothing <= 0:
        raise ValueError("smoothing must be finite and positive")
    if not np.isfinite(settings.tie_break_scale) or settings.tie_break_scale < 0:
        raise ValueError("tie_break_scale must be finite and nonnegative")
    if not np.isfinite(settings.anchor_self_consistency_cutoff) or not (
        0.0 < settings.anchor_self_consistency_cutoff < 1.0
    ):
        raise ValueError("anchor_self_consistency_cutoff must lie in (0, 1)")
    if settings.max_anchor_guard_iters < 0:
        raise ValueError("max_anchor_guard_iters must be nonnegative")
    checks = (
        settings.minimum_weight_ratio,
        settings.low_weight_threshold,
        settings.maximum_low_weight_fraction,
        settings.minimum_source_change,
    )
    if not np.isfinite(checks).all() or any(value < 0 for value in checks):
        raise ValueError("budget diagnostic thresholds must be finite and nonnegative")
    if settings.minimum_changed_mixed_sources < 0:
        raise ValueError("minimum_changed_mixed_sources must be nonnegative")
    return x, labels, groups


def compute_share_weights(
    features,
    observed_labels,
    source_ids,
    settings: SHAREInputs,
    *,
    allow_degenerate: bool = True,
) -> SHAREResult:
    """根据训练特征与观测标签生成 SHARE 统一算法 1 样本权重。

    1. 仅在训练集上执行特征标准化并聚合来源统计；
    2. 估计来源层预算（内置逐类中心自洽保护与全局退化回退至中性权重 1.0）；
    3. 检索跨来源外部近邻并计算平滑标签支持度；
    4. 在保持每个来源总预算的条件下执行来源内分配与幂次锐化（内置逐类来源稀疏保护）。

    当来源预算全局自检触发退化保护且 allow_degenerate=False 时抛出 ValueError；
    默认 allow_degenerate=True，严格按统一算法 1 自动回退至中性来源预算继续执行。
    全流程仅使用训练特征、观测标签与来源标识，不访问干净标签，也不改写观测标签。
    """
    x, labels, groups = _validate_inputs(features, observed_labels, source_ids, settings)
    standardized = standardize(x, settings.variance_floor)
    inverse, counts, histogram, means = source_statistics(
        standardized, labels, groups, settings.class_count
    )
    budget_result = estimate_source_budget_with_diagnostics(
        means,
        histogram,
        inverse,
        settings.minimum_pure_sources,
        settings.minimum_positive_conflicts,
        settings.minimum_weight_ratio,
        settings.low_weight_threshold,
        settings.maximum_low_weight_fraction,
        settings.minimum_changed_mixed_sources,
        settings.minimum_source_change,
        anchor_self_consistency_cutoff=settings.anchor_self_consistency_cutoff,
        max_anchor_guard_iters=settings.max_anchor_guard_iters,
        enable_anchor_guard=settings.enable_per_class_guards,
    )
    if budget_result.failures and not allow_degenerate:
        raise ValueError("source budget self-check failed: " + ", ".join(budget_result.failures))

    support = external_support(
        means,
        histogram,
        settings.neighbor_cap,
        settings.neighbor_chunk_size,
        settings.tie_break_scale,
        settings.device,
        smoothing=settings.smoothing,
    )
    _, sparse_mixed_group, sparse_classes = detect_sparse_sources(histogram, settings.neighbor_cap)
    weights = allocate_source_weights(
        budget_result.row_weight,
        support,
        labels,
        inverse,
        settings.exponent,
        histogram=histogram,
        neighbor_cap=settings.neighbor_cap,
        enable_sparsity_guard=settings.enable_per_class_guards,
    )
    return SHAREResult(
        weights=weights,
        source_row_weight=budget_result.row_weight,
        support=support,
        source_inverse=inverse,
        source_counts=counts,
        label_histogram=histogram,
        source_means=means,
        budget_failures=budget_result.failures,
        guard1_invalidated_classes=budget_result.guard1_invalidated_classes,
        guard2_sparse_classes=sparse_classes if settings.enable_per_class_guards else (),
        guard2_triggered_mixed=bool(np.any(sparse_mixed_group)) if settings.enable_per_class_guards else False,
        global_fallback_triggered=budget_result.global_fallback_triggered,
    )
