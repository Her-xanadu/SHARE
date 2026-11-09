"""训练集特征标准化与来源统计。"""

import numpy as np


def standardize(features, variance_floor):
    """用训练样本计算特征均值和总体标准差。

    features 的行对应训练样本，列对应特征维度；variance_floor 是方差
    下限。测试样本不参与统计。输出与输入具有相同的行列顺序。
    """
    x = np.asarray(features, dtype=np.float32)
    mean64 = x.mean(axis=0, dtype=np.float64)
    mean = mean64.astype(np.float32)
    square_mean = np.square(x, dtype=np.float64).mean(axis=0)
    variance = np.maximum(square_mean - np.square(mean64), variance_floor)
    scale = np.sqrt(variance).astype(np.float32)
    return (x - mean) / scale


def source_statistics(standardized, observed_labels, source_ids, class_count):
    """将逐行训练数据聚合到来源层面。

    inverse 把每一行映射至来源索引；counts 是来源行数；histogram 记录
    来源内各观测类别的行数；最后返回每个来源的标准化特征均值。
    """
    labels = np.asarray(observed_labels, dtype=np.int64)
    sources, inverse = np.unique(source_ids, return_inverse=True)
    counts = np.bincount(inverse, minlength=len(sources))
    histogram = np.zeros((len(sources), class_count), dtype=np.int64)
    np.add.at(histogram, (inverse, labels), 1)
    sums = np.zeros((len(sources), standardized.shape[1]), dtype=np.float64)
    np.add.at(sums, inverse, np.asarray(standardized, dtype=np.float64))
    return inverse, counts, histogram, sums / counts[:, None]
