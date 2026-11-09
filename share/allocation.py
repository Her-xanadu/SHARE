"""保持来源总权重的来源内样本权重分配。"""

import numpy as np


def allocate_source_weights(source_row_weight, support, observed_labels, inverse, exponent):
    """将来源总权重分配给来源内的训练样本。

    先以样本观测标签的邻域支持构造中间权重，再进行来源内幂次变换。
    每个来源变换后的权重总和与中间权重总和保持一致；来源内原本相同
    的中间权重保持不变。返回的行顺序与观测标签一致。
    """
    source_count = len(support)
    row_support = support[inverse, np.asarray(observed_labels, dtype=np.int64)]
    counts = np.bincount(inverse, minlength=source_count)
    mean_support = np.bincount(inverse, weights=row_support, minlength=source_count) / counts
    source_weight = np.zeros(source_count, dtype=np.float64)
    np.maximum.at(source_weight, inverse, source_row_weight)
    intermediate = source_weight[inverse] * row_support / mean_support[inverse]
    intermediate = (intermediate / intermediate.mean()).astype(np.float32)

    # 按原实现的数值路径进行来源内幂变换，保持每个来源的中间权重总和。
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
