"""保持来源总权重的来源内样本权重分配（含逐类来源稀疏保护）。"""

from __future__ import annotations

import numpy as np


def detect_sparse_sources(histogram: np.ndarray, neighbor_cap: int):
    """识别众数类对应来源数小于近邻上限 m 的稀疏来源与类别。

    记 c_hat(g) 为来源 g 的观测众数类，G_c 为以类别 c 为众数类的训练来源总数。
    当 G_{c_hat(g)} < m 时，来源 g 在外部 m 近邻中无法避免跨类邻居溢出，
    因此应跳过来源内二次重分配，保持其第一层来源预算不变。
    """
    class_count = histogram.shape[1]
    majority = histogram.argmax(axis=1)
    mixed = (histogram > 0).sum(axis=1) > 1
    sources_per_majority_class = np.bincount(majority, minlength=class_count)
    sparse_group = sources_per_majority_class[majority] < neighbor_cap
    sparse_mixed_group = sparse_group & mixed
    sparse_classes = tuple(
        int(c)
        for c in range(class_count)
        if 0 < int(sources_per_majority_class[c]) < neighbor_cap
    )
    return sparse_group, sparse_mixed_group, sparse_classes


def allocate_source_weights(
    source_row_weight,
    support,
    observed_labels,
    inverse,
    exponent: float = 2.0,
    *,
    histogram=None,
    neighbor_cap: int | None = None,
    enable_sparsity_guard: bool = True,
) -> np.ndarray:
    """将来源总权重分配给来源内的训练样本。

    先以样本观测标签的邻域支持构造中间权重，再进行来源内幂次锐化（默认 γ=2）。
    当启用逐类来源稀疏保护且提供 histogram 与 neighbor_cap 时，对于众数类总来源数
    G_{c_hat(g)} < m 的稀疏来源，跳过来源内邻域重分配，直接保留其来源层预算。
    每个来源变换后的权重总和与中间权重总和保持一致；来源内原本相同的中间权重保持不变。
    """
    source_count = len(support)
    row_support = support[inverse, np.asarray(observed_labels, dtype=np.int64)]

    if enable_sparsity_guard and histogram is not None and neighbor_cap is not None:
        sparse_group, sparse_mixed_group, _ = detect_sparse_sources(histogram, neighbor_cap)
        if np.any(sparse_mixed_group):
            row_support = np.where(sparse_group[inverse], 1.0, row_support)

    counts = np.bincount(inverse, minlength=source_count)
    mean_support = np.bincount(inverse, weights=row_support, minlength=source_count) / counts
    source_weight = np.zeros(source_count, dtype=np.float64)
    np.maximum.at(source_weight, inverse, source_row_weight)
    intermediate = source_weight[inverse] * row_support / mean_support[inverse]
    intermediate = (intermediate / intermediate.mean()).astype(np.float32)

    # 按来源内幂变换锐化权重分布，同时严格保持每个来源的中间权重总和。
    base = intermediate.astype(np.float64)
    mass = np.bincount(inverse, weights=base, minlength=source_count)
    powered = np.power(base, exponent)
    powered_mass = np.bincount(inverse, weights=powered, minlength=source_count)
    factor = np.zeros(source_count, dtype=np.float64)
    np.divide(mass, powered_mass, out=factor, where=powered_mass > 0)
    weights = (powered * factor[inverse]).astype(np.float32)
    minimum = np.full(source_count, np.inf)
    maximum = np.full(source_count, -np.inf)
    np.minimum.at(minimum, inverse, base)
    np.maximum.at(maximum, inverse, base)
    constant_rows = (minimum == maximum)[inverse]
    weights[constant_rows] = intermediate[constant_rows]
    return weights
