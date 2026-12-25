#!/usr/bin/env python3
"""SHARE 主实验命令行入口：离线构权（统一算法 1）-> 加权交叉熵训练 -> 测试评估。"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch

from share import (
    SHAREInputs,
    TrainConfig,
    compute_share_weights,
    load_prepared_dataset,
    train_weighted_detector,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the SHARE main experiment (Unified Algorithm 1 weighting + weighted-CE training)."
    )
    parser.add_argument("--data-root", required=True, type=Path, help="预处理数据集根目录")
    parser.add_argument(
        "--noise-root",
        type=Path,
        default=None,
        help="噪声包根目录（含 package/train_rows.npy 与 y_observed.npy；默认读取 data-root/package）",
    )
    parser.add_argument("--output", required=True, type=Path, help="主实验输出目录")
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="计算设备（默认自动检测 cuda:0 / cpu）",
    )
    parser.add_argument("--benign-class", type=int, default=None, help="良性类别 ID（默认从 manifest 推断）")
    parser.add_argument("--neighbor-cap", type=int, default=16, help="跨来源外部近邻数上限 m（默认 16）")
    parser.add_argument("--smoothing", type=float, default=1.0, help="邻域标签平滑系数 alpha_s（默认 1.0）")
    parser.add_argument("--exponent", type=float, default=2.0, help="来源内幂次锐化指数 gamma（默认 2.0）")
    parser.add_argument("--epochs", type=int, default=30, help="检测器训练轮数（默认 30）")
    parser.add_argument("--batch-size", type=int, default=2048, help="训练与推理批大小（默认 2048）")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam 学习率（默认 1e-3）")
    parser.add_argument("--base-seed", type=int, default=97802, help="基础随机种子（默认 97802）")
    parser.add_argument("--offset", type=int, default=17, help="种子偏移量（默认 17）")
    parser.add_argument(
        "--strict-budget",
        action="store_true",
        help="若来源预算全局自检未通过则直接报错退出，而不是按统一算法 1 自动回退至中性权重 1.0",
    )
    parser.add_argument(
        "--weights-only",
        action="store_true",
        help="仅计算并保存 SHARE 离线样本权重与诊断摘要，不执行检测器训练",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_prepared_dataset(
        args.data_root,
        args.noise_root,
        benign_class=args.benign_class,
        load_test_labels=not args.weights_only,
    )

    share_settings = SHAREInputs(
        class_count=dataset.class_count,
        neighbor_cap=args.neighbor_cap,
        smoothing=args.smoothing,
        exponent=args.exponent,
        device=args.device,
    )
    share_result = compute_share_weights(
        dataset.train_features,
        dataset.observed_labels,
        dataset.train_source_ids,
        share_settings,
        allow_degenerate=not args.strict_budget,
    )

    weights_path = out_dir / "share_weights.npy"
    source_budget_path = out_dir / "source_budget_weights.npy"
    np.save(weights_path, share_result.weights, allow_pickle=False)
    np.save(source_budget_path, share_result.source_row_weight, allow_pickle=False)

    weight_summary = {
        "dataset": dataset.dataset_name,
        "class_count": dataset.class_count,
        "train_rows": int(len(dataset.train_features)),
        "source_count": int(len(share_result.source_counts)),
        "neighbor_cap": int(args.neighbor_cap),
        "smoothing": float(args.smoothing),
        "exponent": float(args.exponent),
        "clean_labels_opened_during_weighting": False,
        "budget_failures": list(share_result.budget_failures),
        "global_fallback_triggered": bool(share_result.global_fallback_triggered),
        "guard1_invalidated_classes": list(share_result.guard1_invalidated_classes),
        "guard2_sparse_classes": list(share_result.guard2_sparse_classes),
        "guard2_triggered_mixed": bool(share_result.guard2_triggered_mixed),
        "weight_mean": float(share_result.weights.mean(dtype=np.float64)),
        "weight_min": float(share_result.weights.min()),
        "weight_max": float(share_result.weights.max()),
        "weights_sha256": _sha256_file(weights_path),
        "source_budget_sha256": _sha256_file(source_budget_path),
    }
    (out_dir / "weight_summary.json").write_text(
        json.dumps(weight_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if args.weights_only:
        print(json.dumps({"output": str(out_dir), "weight_summary": weight_summary}, ensure_ascii=False))
        return 0

    train_config = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        base_seed=args.base_seed,
        offset=args.offset,
        device=args.device,
    )
    train_result = train_weighted_detector(
        dataset.train_features,
        dataset.observed_labels,
        share_result.weights,
        dataset.test_features,
        dataset.class_count,
        train_config,
        test_labels=dataset.test_clean_labels,
        benign_class=dataset.benign_class,
    )

    probs_path = out_dir / "probabilities.npy"
    test_rows_path = out_dir / "test_rows.npy"
    mean_path = out_dir / "feature_mean.npy"
    scale_path = out_dir / "feature_scale.npy"
    model_path = out_dir / "model.pt"

    np.save(probs_path, train_result.probabilities, allow_pickle=False)
    np.save(test_rows_path, dataset.test_indices, allow_pickle=False)
    np.save(mean_path, train_result.feature_mean, allow_pickle=False)
    np.save(scale_path, train_result.feature_scale, allow_pickle=False)
    torch.save(train_result.model.state_dict(), model_path)

    if train_result.metrics is not None:
        (out_dir / "metrics.json").write_text(
            json.dumps(train_result.metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    receipt = {
        "dataset": dataset.dataset_name,
        "train_seed": train_result.train_seed,
        "base_seed": int(args.base_seed),
        "offset": int(args.offset),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.lr),
        "loss_formula": "sum(w * CE) / batch_rows",
        "device": str(args.device),
        "clean_labels_opened_during_training": False,
        "train_rows": int(len(dataset.train_features)),
        "test_rows": int(len(dataset.test_features)),
        "weights_sha256": weight_summary["weights_sha256"],
        "init_state_sha256": train_result.init_state_sha256,
        "epoch0_order_sha256": train_result.epoch0_order_sha256,
        "feature_mean_sha256": _sha256_file(mean_path),
        "feature_scale_sha256": _sha256_file(scale_path),
        "probabilities_sha256": _sha256_file(probs_path),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    (out_dir / "receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(out_dir),
                "weight_summary": weight_summary,
                "metrics": train_result.metrics,
                "receipt": receipt,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
