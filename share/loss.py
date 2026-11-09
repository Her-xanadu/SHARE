"""用于检测模型训练的固定权重交叉熵。"""

import torch.nn.functional as F


def weighted_cross_entropy(logits, observed_labels, weights):
    """计算按批次样本数归一化的加权交叉熵。

    logits 是检测模型输出，observed_labels 与 weights 分别是同批次的
    观测标签和预先计算好的固定权重。返回值可用于模型参数更新。
    """
    losses = F.cross_entropy(logits, observed_labels, reduction='none')
    return (losses * weights).sum() / logits.shape[0]
