# SHARE

SHARE（Source-aware Hierarchical Allocation and REweighting）是一种面向来源相关标签噪声的分层样本加权方法，用于恶意流量检测。

该方法首先结合来源特征与观测标签分布，估计不同来源的权重预算；随后利用跨来源近邻的标签分布构造局部支持，在保持来源预算的同时分配来源内样本权重。生成的权重用于加权交叉熵训练检测模型。

## 文件结构

```text
.
├── README.md                 # 项目说明
├── LICENSE                   # MIT 许可证
└── share/
    ├── __init__.py           # 方法接口
    ├── method.py             # 方法流程及输入检查
    ├── preprocessing.py      # 特征标准化与来源统计
    ├── source_budget.py      # 来源预算估计与自检
    ├── neighborhood.py       # 跨来源近邻与标签支持
    ├── allocation.py         # 来源内权重分配
    └── loss.py               # 加权交叉熵
```
