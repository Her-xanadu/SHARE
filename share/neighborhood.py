"""跨来源近邻检索与平滑的标签支持度。"""

from __future__ import annotations

import numpy as np
import torch


def external_support(
    source_means,
    histogram,
    neighbor_cap: int = 16,
    neighbor_chunk_size: int = 256,
    tie_break_scale: float = 1e-9,
    device: str = "cpu",
    smoothing: float = 1.0,
) -> np.ndarray:
    """在来源特征均值空间检索外部邻居并计算标签支持度。

    每个邻居贡献自身的观测类别比例，不因来源行数不同而改变总贡献。
    对累积比例采用平滑系数 alpha_s（默认 1.0，即加一平滑），并按照类别数和
    邻居数归一化。支持度的每一行对应一个来源，每一列对应一个观测类别。
    """
    source_count, class_count = histogram.shape
    if source_count < 2:
        raise ValueError("at least two training sources are required")
    neighbor_count = min(neighbor_cap, source_count - 1)
    means = torch.as_tensor(np.asarray(source_means, dtype=np.float32), dtype=torch.float32, device=device)
    norms = (means * means).sum(dim=1)
    source_indices = torch.arange(source_count, dtype=torch.float32, device=device)
    rates = torch.as_tensor(
        (histogram / histogram.sum(axis=1, keepdims=True)).astype(np.float32),
        dtype=torch.float32,
        device=device,
    )
    support = np.empty((source_count, class_count), dtype=np.float64)
    denom = smoothing * class_count + neighbor_count
    for start in range(0, source_count, neighbor_chunk_size):
        end = min(start + neighbor_chunk_size, source_count)
        block = means[start:end]
        distance = (block * block).sum(dim=1, keepdim=True) - 2.0 * block @ means.T + norms[None, :]
        distance += source_indices[None, :] * tie_break_scale
        distance[torch.arange(end - start, device=device), torch.arange(start, end, device=device)] = float("inf")
        neighbors = torch.topk(distance, k=neighbor_count, dim=1, largest=False).indices
        neighbor_sum = rates[neighbors].sum(dim=1).to(torch.float64).cpu().numpy()
        support[start:end] = (smoothing + neighbor_sum) / denom
    return support
