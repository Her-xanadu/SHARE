"""主实验多分类与二元安全评价指标。"""

from __future__ import annotations

import numpy as np


def evaluate_predictions(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_count: int,
    benign_class: int = 0,
) -> dict[str, float]:
    """根据测试集真实标签与模型预测概率计算多分类及安全关键指标。

    多分类指标：
      - accuracy: 总体准确率
      - macro_precision: 宏平均精确率（全类别固定词表，零除记 0）
      - macro_recall / balanced_accuracy: 宏平均召回率（平衡准确率）
      - weighted_f1: 加权 F1
      - macro_f1: 宏平均 F1

    二元安全指标（以 benign_class 为良性类，其余类别合为攻击类）：
      - attack_macro_recall: 攻击类宏平均召回率
      - attack_fnr: 二元攻击漏报率，仅统计真实攻击被误判为良性的比例
      - benign_fpr: 良性误报率，统计真实良性被误判为任意攻击类的比例
    """
    true_labels = np.asarray(y_true, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if true_labels.ndim != 1 or len(true_labels) == 0:
        raise ValueError("y_true must be a nonempty one-dimensional array")
    if probs.ndim != 2 or probs.shape != (len(true_labels), class_count):
        raise ValueError("probabilities shape must match (len(y_true), class_count)")
    if class_count < 2 or not (0 <= benign_class < class_count):
        raise ValueError("benign_class must be within [0, class_count)")
    if int(true_labels.min()) < 0 or int(true_labels.max()) >= class_count:
        raise ValueError("y_true contains class IDs outside [0, class_count)")

    preds = np.argmax(probs, axis=1)
    precisions = []
    recalls = []
    f1s = []
    supports = []
    tp_total = 0

    for cls in range(class_count):
        is_true = true_labels == cls
        is_pred = preds == cls
        tp = int(np.count_nonzero(is_true & is_pred))
        pred_count = int(np.count_nonzero(is_pred))
        support = int(np.count_nonzero(is_true))
        tp_total += tp

        precision = tp / pred_count if pred_count > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)

    total = len(true_labels)
    accuracy = tp_total / total
    macro_precision = float(np.mean(precisions))
    macro_recall = float(np.mean(recalls))
    weighted_f1 = float(sum(s * f for s, f in zip(supports, f1s)) / total)
    macro_f1 = float(np.mean(f1s))

    is_benign = true_labels == benign_class
    is_attack = ~is_benign
    pred_benign = preds == benign_class

    benign_count = int(np.count_nonzero(is_benign))
    attack_count = int(np.count_nonzero(is_attack))
    benign_fpr = float(np.count_nonzero(is_benign & ~pred_benign) / benign_count) if benign_count > 0 else 0.0
    attack_fnr = float(np.count_nonzero(is_attack & pred_benign) / attack_count) if attack_count > 0 else 0.0

    attack_recalls = [recalls[cls] for cls in range(class_count) if cls != benign_class]
    attack_macro_recall = float(np.mean(attack_recalls))

    return {
        "accuracy": float(accuracy),
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "balanced_accuracy": macro_recall,
        "weighted_f1": weighted_f1,
        "macro_f1": macro_f1,
        "attack_macro_recall": attack_macro_recall,
        "attack_fnr": attack_fnr,
        "benign_fpr": benign_fpr,
    }
