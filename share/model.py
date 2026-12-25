"""主实验恶意流量检测模型与批量推理工具。"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .preprocessing import apply_standardizer


class Detector(nn.Module):
    """三层全连接恶意流量检测器（Input -> 256 -> 128 -> C）。

    离线完成 SHARE 样本构权后，在线推理仅需单流前向传播，不引入额外结构或来源聚合开销。
    """

    def __init__(self, input_dim: int, class_count: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, class_count),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    features: np.ndarray,
    feature_mean: np.ndarray,
    feature_scale: np.ndarray,
    device: str | torch.device = "cpu",
    batch_size: int = 2048,
) -> np.ndarray:
    """使用训练集拟合的标准化参数对测试特征分批输出类别预测概率。"""
    model.eval()
    target_device = torch.device(device)
    total_rows = len(features)
    class_count = int(model.net[-1].out_features)
    if total_rows == 0:
        return np.empty((0, class_count), dtype=np.float32)

    chunks = []
    for start in range(0, total_rows, batch_size):
        batch = apply_standardizer(features[start : start + batch_size], feature_mean, feature_scale)
        logits = model(torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).to(target_device))
        chunks.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
