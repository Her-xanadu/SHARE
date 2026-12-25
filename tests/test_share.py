"""SHARE 统一算法 1 构权、主实验训练与评价指标单元测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from run_main import main as run_main_cli
from share import (
    Detector,
    SHAREInputs,
    TrainConfig,
    compute_share_weights,
    evaluate_predictions,
    run_share_experiment,
    weighted_cross_entropy,
)
from share.source_budget import estimate_source_budget


def _make_clustered_dataset(
    *,
    rng: np.random.Generator,
    class_count: int = 3,
    sources_per_class: int = 24,
    rows_per_source: int = 8,
    dim: int = 6,
    corrupt_sources_per_class: int = 12,
    mixed_sources_per_class: int = 4,
):
    """构造多类别、多来源且包含来源相关噪声的合成数据集。"""
    centers = np.eye(class_count, dim, dtype=np.float32) * 8.0
    features = []
    labels = []
    source_ids = []
    sid = 0
    for c in range(class_count):
        other_c = (c + 1) % class_count
        for j in range(sources_per_class):
            if j < mixed_sources_per_class:
                # 混合来源：特征属于类别 c，部分样本被错标为 other_c
                x = centers[c] + rng.normal(0.0, 0.35, size=(rows_per_source, dim)).astype(np.float32)
                y = np.full(rows_per_source, c, dtype=np.int64)
                y[: rows_per_source // 4] = other_c
            elif j < mixed_sources_per_class + corrupt_sources_per_class:
                # 整源错标：特征靠近 other_c，但观测标签全为 c（产生正冲突）
                x = centers[other_c] + rng.normal(0.0, 0.4, size=(rows_per_source, dim)).astype(np.float32)
                y = np.full(rows_per_source, c, dtype=np.int64)
            else:
                # 干净纯来源
                x = centers[c] + rng.normal(0.0, 0.35, size=(rows_per_source, dim)).astype(np.float32)
                y = np.full(rows_per_source, c, dtype=np.int64)
            features.append(x)
            labels.append(y)
            source_ids.append(np.full(rows_per_source, sid, dtype=np.int64))
            sid += 1
    return (
        np.concatenate(features, axis=0),
        np.concatenate(labels, axis=0),
        np.concatenate(source_ids, axis=0),
    )


def test_normal_regime_budget_conservation_and_pure_fixed_point():
    rng = np.random.default_rng(42)
    x, y, s = _make_clustered_dataset(
        rng=rng,
        class_count=3,
        sources_per_class=28,
        rows_per_source=10,
        corrupt_sources_per_class=12,
        mixed_sources_per_class=4,
    )
    settings = SHAREInputs(class_count=3, device="cpu")
    res = compute_share_weights(x, y, s, settings, allow_degenerate=False)

    assert res.budget_failures == ()
    assert res.global_fallback_triggered is False
    assert res.guard1_invalidated_classes == ()
    assert res.guard2_triggered_mixed is False
    assert np.isfinite(res.weights).all()
    assert np.all(res.weights > 0)
    assert np.isclose(res.weights.mean(dtype=np.float64), 1.0, atol=1e-5)

    # 验证来源总预算守恒与纯来源不动点性质
    inv = res.source_inverse
    pure_mask = (res.label_histogram > 0).sum(axis=1) == 1
    for g in range(len(res.source_counts)):
        rows = inv == g
        budget_sum = res.source_row_weight[rows].sum(dtype=np.float64)
        final_sum = res.weights[rows].sum(dtype=np.float64)
        assert np.isclose(final_sum, budget_sum, rtol=1e-5, atol=1e-5)
        if pure_mask[g]:
            assert np.allclose(res.weights[rows], res.weights[rows][0], atol=1e-6)

    # 正常场景下关闭逐类保护应完全逐比特一致（零回归）
    settings_no_guard = SHAREInputs(class_count=3, device="cpu", enable_per_class_guards=False)
    res_no_guard = compute_share_weights(x, y, s, settings_no_guard, allow_degenerate=False)
    assert np.array_equal(res.weights, res_no_guard.weights)
    assert np.array_equal(res.source_row_weight, res_no_guard.source_row_weight)


def test_backward_compatible_positional_share_inputs_and_budget_api():
    rng = np.random.default_rng(7)
    x, y, s = _make_clustered_dataset(rng=rng, sources_per_class=26, corrupt_sources_per_class=12)
    settings = SHAREInputs(3, 1e-8, 3, 30, 1.05, 0.5, 0.5, 1, 1e-12, 16, 256, 1e-9, 2.0, "cpu")
    res = compute_share_weights(x, y, s, settings, allow_degenerate=False)
    assert res.weights.shape == (len(x),)

    budget, failures = estimate_source_budget(
        res.source_means, res.label_histogram, res.source_inverse
    )
    assert failures == []
    assert np.array_equal(budget, res.source_row_weight)


def test_guard1_anchor_self_consistency_rescues_hijacked_class():
    rng = np.random.default_rng(123)
    dim = 6
    c0 = np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    c1 = np.array([0.0, 10.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    c2 = np.array([0.0, 0.0, 10.0, 0.0, 0.0, 0.0], dtype=np.float32)

    features, labels, source_ids = [], [], []
    sid = 0

    def add_source(center, label, n=8, spread=0.2, mixed_label=None):
        nonlocal sid
        x = center + rng.normal(0.0, spread, size=(n, dim)).astype(np.float32)
        y = np.full(n, label, dtype=np.int64)
        if mixed_label is not None:
            y[:2] = mixed_label
        features.append(x)
        labels.append(y)
        source_ids.append(np.full(n, sid, dtype=np.int64))
        sid += 1

    # 类别 0、1 拥有充足的干净纯源、中等冲突纯源（设定合理的正冲突尺度 tau）与冲突混合源
    for _ in range(30):
        add_source(c0, 0)
        add_source(c1, 1)
    for _ in range(18):
        add_source(0.35 * c0 + 0.65 * c1, 0)  # 正冲突适中，使尺度 tau 处于合理量级
        add_source(0.65 * c0 + 0.35 * c1, 1)
    for _ in range(4):
        add_source(0.35 * c0 + 0.65 * c1, 0, mixed_label=1)
        add_source(0.65 * c0 + 0.35 * c1, 1, mixed_label=0)

    # 类别 2：17 个纯源中，5 个被串标到 c0 附近、5 个被串标到 c1 附近、7 个位于真实 c2。
    # 逐坐标中位数中心被劫持到原点附近，导致 10/17 (>50%) 的类 2 纯源锚点 raw < 0.5，触发 Guard 1。
    for _ in range(5):
        add_source(c0, 2, spread=0.15)
        add_source(c1, 2, spread=0.15)
    for _ in range(7):
        add_source(c2, 2, spread=0.2)

    x_all = np.concatenate(features, axis=0)
    y_all = np.concatenate(labels, axis=0)
    s_all = np.concatenate(source_ids, axis=0)

    res_guarded = compute_share_weights(
        x_all, y_all, s_all, SHAREInputs(class_count=3, device="cpu", enable_per_class_guards=True)
    )
    res_unguarded = compute_share_weights(
        x_all, y_all, s_all, SHAREInputs(class_count=3, device="cpu", enable_per_class_guards=False)
    )

    assert 2 in res_guarded.guard1_invalidated_classes
    assert res_guarded.global_fallback_triggered is False

    # 未加保护时类 2 真实纯源权重会大幅坍塌；启用 Guard 1 后应恢复为中性高权
    c2_rows = y_all == 2
    assert float(res_guarded.source_row_weight[c2_rows].min()) > float(
        res_unguarded.source_row_weight[c2_rows].min()
    )
    # 被撤销中心的类 2 所有来源应获得相同的中性来源层预算
    assert np.allclose(
        res_guarded.source_row_weight[c2_rows], res_guarded.source_row_weight[c2_rows][0], atol=1e-6
    )


def test_step4_global_fallback_resets_layer1_to_neutral_ones():
    rng = np.random.default_rng(99)
    # 仅有极少量正冲突（远小于 30），必然触发全局退化保护
    x, y, s = _make_clustered_dataset(
        rng=rng,
        class_count=3,
        sources_per_class=6,
        rows_per_source=6,
        corrupt_sources_per_class=1,
        mixed_sources_per_class=1,
    )
    settings = SHAREInputs(class_count=3, device="cpu")
    res = compute_share_weights(x, y, s, settings, allow_degenerate=True)
    assert res.global_fallback_triggered is True
    assert "positive_conflicts_or_scale" in res.budget_failures
    assert np.array_equal(res.source_row_weight, np.ones(len(x), dtype=np.float32))

    with pytest.raises(ValueError, match="source budget self-check failed"):
        compute_share_weights(x, y, s, settings, allow_degenerate=False)


def test_guard2_source_sparsity_protects_rare_mixed_source():
    rng = np.random.default_rng(2026)
    dim = 6
    c0 = np.array([8.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    c1 = np.array([0.0, 8.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    c2 = np.array([0.0, 0.0, 8.0, 0.0, 0.0, 0.0], dtype=np.float32)

    features, labels, source_ids = [], [], []
    sid = 0

    def add_source(center, label, n=10, mixed_label=None, mixed_count=3):
        nonlocal sid
        x = center + rng.normal(0.0, 0.3, size=(n, dim)).astype(np.float32)
        y = np.full(n, label, dtype=np.int64)
        if mixed_label is not None:
            y[:mixed_count] = mixed_label
        features.append(x)
        labels.append(y)
        source_ids.append(np.full(n, sid, dtype=np.int64))
        sid += 1

    # 类 0、1 均有 >= 16 个来源（非稀疏）
    for _ in range(22):
        add_source(c0, 0)
        add_source(c1, 1)
    for _ in range(16):
        add_source(c1, 0)
        add_source(c0, 1)
    dense_mixed_sid = sid
    add_source(c0, 0, mixed_label=1)

    # 类 2 仅有 4 个来源（< m=16），且包含 1 个混合来源（众数类为 2，含少量错标 0）
    for _ in range(3):
        add_source(c2, 2)
    sparse_mixed_sid = sid
    add_source(c2, 2, mixed_label=0)

    x_all = np.concatenate(features, axis=0)
    y_all = np.concatenate(labels, axis=0)
    s_all = np.concatenate(source_ids, axis=0)

    res_guarded = compute_share_weights(
        x_all, y_all, s_all, SHAREInputs(class_count=3, neighbor_cap=16, device="cpu", enable_per_class_guards=True)
    )
    assert res_guarded.guard2_triggered_mixed is True
    assert 2 in res_guarded.guard2_sparse_classes

    # 稀疏混合来源内各样本保持统一权重（跳过跨类溢出重分配）
    sparse_rows = s_all == sparse_mixed_sid
    assert np.allclose(res_guarded.weights[sparse_rows], res_guarded.weights[sparse_rows][0], atol=1e-6)

    # 稠密混合来源仍正常执行 γ=2 来源内区分，干净众数类样本权重大于异类噪声样本
    dense_rows = s_all == dense_mixed_sid
    w_dense_clean = res_guarded.weights[dense_rows & (y_all == 0)].mean()
    w_dense_noisy = res_guarded.weights[dense_rows & (y_all == 1)].mean()
    assert w_dense_clean > w_dense_noisy


def test_metrics_binary_fnr_excludes_attack_to_attack_confusion():
    # 类别 0=Benign, 1=AttackA, 2=AttackB
    # 样本:
    #   0: true=0, pred=0 (TN)
    #   1: true=0, pred=1 (FP)
    #   2: true=1, pred=1 (TP)
    #   3: true=1, pred=2 (attack->attack 错分，不应计入二元攻击漏报 attack_fnr)
    #   4: true=2, pred=0 (attack->benign，计入 attack_fnr)
    #   5: true=2, pred=2 (TP)
    y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    preds = np.array([0, 1, 1, 2, 0, 2], dtype=np.int64)
    probs = np.eye(3, dtype=np.float32)[preds]

    metrics = evaluate_predictions(y_true, probs, class_count=3, benign_class=0)
    assert np.isclose(metrics["accuracy"], 3 / 6)
    assert np.isclose(metrics["benign_fpr"], 1 / 2)
    assert np.isclose(metrics["attack_fnr"], 1 / 4)  # 仅样本 4 漏报，不是 2/4
    assert np.isclose(metrics["macro_recall"], metrics["balanced_accuracy"])
    assert np.isclose(metrics["macro_recall"], 0.5)
    assert np.isclose(metrics["attack_macro_recall"], 0.5)


def test_weighted_cross_entropy_and_detector_forward():
    model = Detector(input_dim=8, class_count=4)
    x = torch.randn(12, 8)
    y = torch.randint(0, 4, (12,))
    w = torch.ones(12)
    logits = model(x)
    assert logits.shape == (12, 4)
    loss = weighted_cross_entropy(logits, y, w)
    assert torch.isfinite(loss)
    assert loss.ndim == 0


def test_end_to_end_experiment_and_cli_reproducibility(tmp_path: Path):
    rng = np.random.default_rng(314)
    x_train, y_obs, s_train = _make_clustered_dataset(
        rng=rng,
        class_count=3,
        sources_per_class=20,
        rows_per_source=6,
        dim=8,
        corrupt_sources_per_class=8,
        mixed_sources_per_class=3,
    )
    centers = np.eye(3, 8, dtype=np.float32) * 8.0
    x_test = np.concatenate(
        [centers[c] + rng.normal(0.0, 0.4, size=(20, 8)).astype(np.float32) for c in range(3)],
        axis=0,
    )
    y_test = np.concatenate([np.full(20, c, dtype=np.int64) for c in range(3)], axis=0)

    share_cfg = SHAREInputs(class_count=3, device="cpu")
    train_cfg = TrainConfig(epochs=5, batch_size=64, device="cpu", offset=17)

    _, res1 = run_share_experiment(
        x_train, y_obs, s_train, x_test, share_cfg, train_cfg, test_labels=y_test, benign_class=0
    )
    _, res2 = run_share_experiment(
        x_train, y_obs, s_train, x_test, share_cfg, train_cfg, test_labels=y_test, benign_class=0
    )
    assert res1.metrics is not None
    assert res1.metrics["macro_f1"] > 0.85
    assert res1.init_state_sha256 == res2.init_state_sha256
    assert res1.epoch0_order_sha256 == res2.epoch0_order_sha256
    assert np.allclose(res1.probabilities, res2.probabilities, atol=1e-6)

    # 准备磁盘目录，验证 run_main.py 的 --weights-only 与完整主实验流程
    data_root = tmp_path / "dataset"
    noise_root = tmp_path / "noise"
    (data_root / "method").mkdir(parents=True)
    (data_root / "audit").mkdir(parents=True)
    (noise_root / "package").mkdir(parents=True)

    x_all = np.concatenate([x_train, x_test], axis=0)
    groups_all = np.concatenate([s_train, np.full(len(x_test), -1, dtype=np.int64)], axis=0)
    train_rows = np.arange(len(x_train), dtype=np.int64)
    test_indices = np.arange(len(x_train), len(x_all), dtype=np.int64)

    np.save(data_root / "method" / "features_a.npy", x_all[:, :4])
    np.save(data_root / "method" / "features_b.npy", x_all[:, 4:])
    np.save(data_root / "method" / "group_id.npy", groups_all)
    np.save(data_root / "method" / "test_indices.npy", test_indices)
    np.save(data_root / "audit" / "test_indices.npy", test_indices)
    np.save(data_root / "audit" / "test_clean_labels.npy", y_test)
    np.save(noise_root / "package" / "train_rows.npy", train_rows)
    np.save(noise_root / "package" / "y_observed.npy", y_obs)
    (data_root / "object_manifest.json").write_text(
        json.dumps({"dataset_name": "synthetic_demo", "class_count": 3, "class_names": ["BENIGN", "AttackA", "AttackB"]}),
        encoding="utf-8",
    )

    out_weights = tmp_path / "out_weights"
    rc_w = run_main_cli(
        [
            "--data-root", str(data_root),
            "--noise-root", str(noise_root),
            "--output", str(out_weights),
            "--device", "cpu",
            "--weights-only",
        ]
    )
    assert rc_w == 0
    assert (out_weights / "share_weights.npy").exists()
    assert (out_weights / "weight_summary.json").exists()
    assert not (out_weights / "model.pt").exists()

    out_full = tmp_path / "out_full"
    rc_full = run_main_cli(
        [
            "--data-root", str(data_root),
            "--noise-root", str(noise_root),
            "--output", str(out_full),
            "--device", "cpu",
            "--epochs", "5",
            "--batch-size", "64",
        ]
    )
    assert rc_full == 0
    for name in (
        "share_weights.npy",
        "source_budget_weights.npy",
        "weight_summary.json",
        "probabilities.npy",
        "test_rows.npy",
        "feature_mean.npy",
        "feature_scale.npy",
        "model.pt",
        "metrics.json",
        "receipt.json",
    ):
        assert (out_full / name).exists(), f"missing {name}"

    metrics_loaded = json.loads((out_full / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_loaded["macro_f1"] > 0.85
