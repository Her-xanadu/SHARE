"""依据来源表示与观测类别中心的冲突估计来源总权重。"""

import numpy as np


def estimate_source_budget(source_means, histogram, inverse, minimum_pure_sources,
                           minimum_positive_conflicts, minimum_weight_ratio,
                           low_weight_threshold, maximum_low_weight_fraction,
                           minimum_changed_mixed_sources, minimum_source_change):
    """根据来源类别冲突分配来源层行权。

    观测纯来源用于构造逐坐标中位数类别中心。来源均值到自身观测众数
    类别中心的距离，减去到其他有效类别中心的最小距离，得到冲突分数。
    正冲突的中位数用于指数衰减；再按训练样本行数归一化。

    返回逐行来源权重及自检结果。无有效冲突尺度时，不施加指数衰减；
    上层流程负责根据自检结果决定是否继续。
    """
    class_count = histogram.shape[1]
    present = histogram > 0
    pure = present.sum(axis=1) == 1
    mixed = present.sum(axis=1) > 1
    majority = histogram.argmax(axis=1)
    centers = np.full((class_count, source_means.shape[1]), np.nan)
    for label in range(class_count):
        candidates = source_means[pure & (majority == label)]
        if len(candidates) >= minimum_pure_sources:
            centers[label] = np.median(candidates, axis=0)

    valid_centers = np.isfinite(centers).all(axis=1)
    scored = valid_centers[majority].copy()
    if valid_centers.sum() < 2:
        scored[:] = False
    conflict = np.full(len(histogram), np.nan)
    for label in range(class_count):
        mask = scored & (majority == label)
        if not valid_centers[label] or not np.any(mask):
            continue
        own = np.linalg.norm(source_means[mask] - centers[label], axis=1)
        other_centers = centers[valid_centers & (np.arange(class_count) != label)]
        distances = np.linalg.norm(source_means[mask, None, :] - other_centers[None, :, :], axis=2)
        conflict[mask] = own - distances.min(axis=1)

    positive = np.isfinite(conflict) & (conflict > 0)
    raw = np.ones(len(histogram), dtype=np.float64)
    scale = np.median(conflict[positive]) if positive.any() else float('nan')
    measurable = positive.sum() >= minimum_positive_conflicts and np.isfinite(scale) and scale > 0
    if measurable:
        raw[scored] = np.exp(-np.maximum(conflict[scored], 0) / scale)
    row_weight = raw[inverse] / raw[inverse].mean()

    # 与原主实验入口一致，返回来源预算自检状态，调用方决定是否继续。
    failures = []
    if not measurable:
        failures.append('positive_conflicts_or_scale')
    if not np.isfinite(row_weight).all() or row_weight.min() <= 0 or row_weight.max() / row_weight.min() < minimum_weight_ratio:
        failures.append('weight_ratio')
    if np.mean(row_weight < low_weight_threshold) > maximum_low_weight_fraction:
        failures.append('low_weight_mass')
    if np.count_nonzero(mixed & (np.abs(raw - 1) > minimum_source_change)) < minimum_changed_mixed_sources:
        failures.append('mixed_weight_unchanged')
    return row_weight.astype(np.float32), failures
