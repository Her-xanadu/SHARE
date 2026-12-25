# SHARE

SHARE（**S**ource-aware **H**ierarchical **A**llocation and **RE**weighting）是一种面向来源相关标签噪声（source-correlated label noise）的分层离线样本加权方法，用于恶意流量检测。

本仓库提供 **SHARE 统一算法 1 与主实验完整实现**（离线构权、固定权重加权交叉熵训练及测试集多分类/安全指标评估）。构权与训练全程仅访问训练特征、观测标签与来源标识，不访问干净标签，也不改写观测标签；在线推理仅为单流检测器前向传播，无额外延迟开销。

## 方法概述（统一算法 1）

1. **训练集标准化与来源聚合**（`share/preprocessing.py`）  
   仅在训练样本上拟合均值与总体标准差（方差下限 `1e-8`），将样本按来源标识聚合为来源特征均值与观测类别直方图。
2. **第一层：来源层权重预算与自洽保护**（`share/source_budget.py`）  
   - 利用观测纯来源（单一观测类别，每类至少 3 个纯来源）构造逐坐标中位数类别中心，计算每个来源到自身众数类中心与最近异类中心的距离差（冲突分数），以正冲突中位数为尺度执行指数衰减并归一化。
   - **逐类中心自洽保护（无标签、零新增超参）**：若某有效类别的纯来源锚点中有超过 50% 的原始权重低于 `0.5`，说明该类中位数中心可能已被批量错标劫持；移除该类中心并重算（最多 3 轮），使该类来源保持中性预算 `1.0`。
   - **全局退化保护（Step 4）**：若全局正冲突数不足、权重比过小、低权样本占比超过 50% 或混合来源权重未发生变化，则自动将来源层权重安全回退至中性权重 `1.0`。
3. **第二层：跨来源外部近邻支持与来源内锐化分配**（`share/neighborhood.py`、`share/allocation.py`）  
   - 在标准化来源均值空间中检索外部最近邻（默认 `m=16`，排除自身），以各邻居的观测类别比例累加并执行平滑（默认 `α_s=1.0`）得到局部标签支持度。
   - **逐类来源稀疏保护（无标签、零新增超参）**：当某来源众数类在训练集中的总来源数 $G_{\hat{c}_g} < m$ 时，跳过该来源的跨类近邻二次重分配，保持其第一层来源预算不变。
   - 在严格保持每个来源总权重预算不变的前提下，对来源内样本执行幂次锐化（默认 `γ=2.0`）；观测纯来源天然保持恒定权重。
4. **检测器训练与评估**（`share/model.py`、`share/loss.py`、`share/experiment.py`、`share/metrics.py`）  
   使用固定 SHARE 权重训练三层全连接恶意流量检测器（`Input -> 256 -> 128 -> C`，`ReLU`，`Adam lr=1e-3`，`batch_size=2048`，`epochs=30`），并在测试集上评估多分类指标（`accuracy`、`macro_precision`、`macro_recall` / `balanced_accuracy`、`weighted_f1`、`macro_f1`）与安全关键二元指标（`attack_macro_recall`、`attack_fnr`、`benign_fpr`）。

## 环境依赖

- Python >= 3.10
- `numpy >= 1.24`
- `torch >= 2.0`

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. Python 接口

```python
import numpy as np
from share import SHAREInputs, TrainConfig, run_share_experiment

# train_features: (N_train, D), observed_labels: (N_train,), source_ids: (N_train,)
# test_features:  (N_test, D),  test_labels: (N_test,)  # 仅用于训练后评估
share_settings = SHAREInputs(
    class_count=15,
    neighbor_cap=16,   # m
    smoothing=1.0,     # alpha_s
    exponent=2.0,      # gamma
    device="cuda:0",   # 或 "cpu"
)
train_config = TrainConfig(
    epochs=30,
    batch_size=2048,
    learning_rate=1e-3,
    base_seed=97802,
    offset=17,
    device="cuda:0",
)

share_result, train_result = run_share_experiment(
    train_features,
    observed_labels,
    source_ids,
    test_features,
    share_settings,
    train_config,
    test_labels=test_labels,
    benign_class=0,
)
print(train_result.metrics)
```

若仅需计算离线样本权重，可直接调用 `compute_share_weights(train_features, observed_labels, source_ids, share_settings)`。

### 2. 主实验命令行入口

```bash
python run_main.py \
  --data-root /path/to/prepared_dataset \
  --noise-root /path/to/noise_pack \
  --output /path/to/run_output \
  --device cuda:0
```

仅生成离线权重与诊断摘要（不训练检测器）：

```bash
python run_main.py \
  --data-root /path/to/prepared_dataset \
  --noise-root /path/to/noise_pack \
  --output /path/to/weights_output \
  --weights-only
```

#### 预处理数据目录约定

```text
<data_root>/
├── object_manifest.json          # {"dataset_name": "...", "class_count": C, "class_names": [...]}
├── method/
│   ├── features.npy              # 或拆分为 features_a.npy 与 features_b.npy
│   ├── group_id.npy              # 逐行来源 ID（整数）
│   └── test_indices.npy          # 测试样本行索引
└── audit/                        # 可选，仅在训练完成后用于测试集评估
    ├── test_indices.npy
    └── test_clean_labels.npy

<noise_root>/
└── package/
    ├── train_rows.npy            # 训练样本行索引
    └── y_observed.npy            # 与 train_rows 对齐的观测标签
```

## 运行测试

```bash
pytest -v
```

## 文件结构

```text
.
├── README.md                 # 项目说明
├── LICENSE                   # MIT 许可证
├── pyproject.toml            # 项目与测试配置
├── requirements.txt          # 运行依赖
├── run_main.py               # SHARE 主实验命令行入口
├── share/
│   ├── __init__.py           # 公开方法与实验接口
│   ├── method.py             # SHARE 统一算法 1 构权编排与输入校验
│   ├── preprocessing.py      # 训练集特征标准化与来源统计
│   ├── source_budget.py      # 第一层来源预算、逐类中心自洽保护与全局退化回退
│   ├── neighborhood.py       # 跨来源外部近邻检索与平滑标签支持度
│   ├── allocation.py         # 第二层来源内锐化分配与逐类来源稀疏保护
│   ├── loss.py               # 固定权重加权交叉熵损失
│   ├── model.py              # 三层全连接检测器与批量推理
│   ├── metrics.py            # 多分类指标与二元攻击漏报率/误报率评估
│   └── experiment.py         # 主实验数据加载、确定性训练与端到端流程
└── tests/
    └── test_share.py         # 统一算法 1、保护机制、指标与主实验端到端测试
```
