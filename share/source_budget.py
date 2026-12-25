"""依据来源表示与观测类别中心的冲突估计来源总权重（含逐类中心自洽保护与全局退化回退）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SourceBudgetResult:
    """来源层权重预算及保护/自检诊断结果。"""

    row_weight: np.ndarray
    failures: tuple[str, ...]
    guard1_invalidated_classes: tuple[int, ...]
    global_fallback_triggered: bool


def _score_from_centers(
    source_means: np.ndarray,
    majority: np.ndarray,
    centers: np.ndarray,
    has_center: np.ndarray,
    minimum_positive_conflicts: int,
):
    """基于当前有效类别中心计算来源冲突度与原始指数权重。"""
    class_count = len(centers)
    source_count = len(source_means)
    scored = has_center[majority].copy()
    if int(has_center.sum()) < 2:
        scored[:] = False
    conflict = np.full(source_count, np.nan, dtype=np.float64)
    for label in range(class_count):
        if not bool(has_center[label]):
            continue
        mask = scored & (majority == label)
        if not np.any(mask):
            continue
        own = np.linalg.norm(source_means[mask] - centers[label], axis=1)
        other = np.full(int(mask.sum()), np.inf, dtype=np.float64)
        for other_label in range(class_count):
            if other_label == label or not bool(has_center[other_label]):
                continue
            distance = np.linalg.norm(source_means[mask] - centers[other_label], axis=1)
            other = np.minimum(other, distance)
        finite = np.isfinite(other)
        indices = np.flatnonzero(mask)
        conflict[indices[finite]] = own[finite] - other[finite]
        scored[indices[~finite]] = False

    positive = np.isfinite(conflict) & (conflict > 0)
    n_positive = int(positive.sum())
    scale = float(np.median(conflict[positive])) if n_positive else float("nan")
    raw = np.ones(source_count, dtype=np.float64)
    measurable = n_positive >= minimum_positive_conflicts and np.isfinite(scale) and scale > 0
    if measurable:
        raw[scored] = np.exp(-np.maximum(conflict[scored], 0.0) / scale)
    return scored, conflict, n_positive, scale, measurable, raw


def estimate_source_budget_with_diagnostics(
    source_means,
    histogram,
    inverse,
    minimum_pure_sources: int = 3,
    minimum_positive_conflicts: int = 30,
    minimum_weight_ratio: float = 1.05,
    low_weight_threshold: float = 0.5,
    maximum_low_weight_fraction: float = 0.5,
    minimum_changed_mixed_sources: int = 1,
    minimum_source_change: float = 1e-12,
    *,
    anchor_self_consistency_cutoff: float = 0.5,
    max_anchor_guard_iters: int = 3,
    enable_anchor_guard: bool = True,
) -> SourceBudgetResult:
    """根据来源类别冲突分配来源层行权，并返回完整保护与自检状态。

    1. 使用观测纯来源构造逐坐标中位数类别中心，计算每个来源到自身众数类中心与
       最近异类中心的距离差（冲突分数），并以正冲突中位数为尺度执行指数衰减。
    2. 逐类中心自洽保护（无标签、零新增超参）：若某有效类别的纯来源锚点中有超过
       50% 的原始权重低于阈值（默认 0.5），说明该类中位数中心可能已被批量错标劫持；
       移除该类中心并重算，使该类来源保持中性来源预算 1.0（最多迭代 max_anchor_guard_iters 轮）。
    3. 全局退化自检（Algorithm 1 Step 4）：若正冲突数不足、权重比过小、低权样本占比
       过高或混合来源权重未发生变化，则将来源层权重安全回退为全 1.0。
    """
    class_count = histogram.shape[1]
    present = histogram > 0
    pure = present.sum(axis=1) == 1
    mixed = present.sum(axis=1) > 1
    majority = histogram.argmax(axis=1)

    centers = np.full((class_count, source_means.shape[1]), np.nan, dtype=np.float64)
    for label in range(class_count):
        candidates = source_means[pure & (majority == label)]
        if len(candidates) >= minimum_pure_sources:
            centers[label] = np.median(candidates, axis=0)

    has_center = np.isfinite(centers).all(axis=1)
    _, _, _, _, measurable, raw = _score_from_centers(
        source_means, majority, centers, has_center, minimum_positive_conflicts
    )

    invalidated: list[int] = []
    if enable_anchor_guard and max_anchor_guard_iters > 0:
        for _ in range(max_anchor_guard_iters):
            bad_classes = []
            for label in range(class_count):
                if not bool(has_center[label]):
                    continue
                anchor_mask = pure & (majority == label)
                anchor_low_fraction = float(np.mean(raw[anchor_mask] < anchor_self_consistency_cutoff))
                if anchor_low_fraction > anchor_self_consistency_cutoff:
                    bad_classes.append(label)
            if not bad_classes:
                break
            for label in bad_classes:
                has_center[label] = False
                invalidated.append(int(label))
            _, _, _, _, measurable, raw = _score_from_centers(
                source_means, majority, centers, has_center, minimum_positive_conflicts
            )

    row_raw = raw[inverse]
    row_weight = row_raw / row_raw.mean()
    weight_min = float(row_weight.min())
    weight_max = float(row_weight.max())
    low_fraction = float(np.mean(row_weight < low_weight_threshold))
    mixed_not_one = int(np.count_nonzero(mixed & (np.abs(raw - 1.0) > minimum_source_change)))

    failures: list[str] = []
    if not measurable:
        failures.append("positive_conflicts_or_scale")
    if not np.isfinite(row_weight).all() or weight_min <= 0 or weight_max / weight_min < minimum_weight_ratio:
        failures.append("weight_ratio")
    if low_fraction > maximum_low_weight_fraction:
        failures.append("low_weight_mass")
    if mixed_not_one < minimum_changed_mixed_sources:
        failures.append("mixed_weight_unchanged")

    global_fallback = bool(failures)
    if global_fallback:
        row_weight = np.ones(len(inverse), dtype=np.float64)

    return SourceBudgetResult(
        row_weight=row_weight.astype(np.float32),
        failures=tuple(failures),
        guard1_invalidated_classes=tuple(invalidated),
        global_fallback_triggered=global_fallback,
    )


def estimate_source_budget(
    source_means,
    histogram,
    inverse,
    minimum_pure_sources: int = 3,
    minimum_positive_conflicts: int = 30,
    minimum_weight_ratio: float = 1.05,
    low_weight_threshold: float = 0.5,
    maximum_low_weight_fraction: float = 0.5,
    minimum_changed_mixed_sources: int = 1,
    minimum_source_change: float = 1e-12,
    *,
    anchor_self_consistency_cutoff: float = 0.5,
    max_anchor_guard_iters: int = 3,
    enable_anchor_guard: bool = True,
):
    """兼容接口：返回 (row_weight, failures)。"""
    result = estimate_source_budget_with_diagnostics(
        source_means,
        histogram,
        inverse,
        minimum_pure_sources,
        minimum_positive_conflicts,
        minimum_weight_ratio,
        low_weight_threshold,
        maximum_low_weight_fraction,
        minimum_changed_mixed_sources,
        minimum_source_change,
        anchor_self_consistency_cutoff=anchor_self_consistency_cutoff,
        max_anchor_guard_iters=max_anchor_guard_iters,
        enable_anchor_guard=enable_anchor_guard,
    )
    return result.row_weight, list(result.failures)
