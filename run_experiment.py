"""
一键运行全部实验：MNIST 预训练 -> 三种微调 -> 模型改进对比 -> 生成汇总报告
运行: python run_experiment.py [--device CPU] [--epochs 10]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import CKPT_DIR, EPOCHS, FINETUNE_LR, PRETRAIN_CKPT, RESULT_DIR
from src.trainer import setup_context


def run_step(desc, func):
    print("\n" + "#" * 60)
    print(f"# {desc}")
    print("#" * 60)
    func()


def main():
    parser = argparse.ArgumentParser(description="Run all experiments")
    parser.add_argument("--device", type=str, default="CPU", choices=["CPU", "GPU"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--skip_mnist", action="store_true", help="跳过 MNIST 预训练（已有权重时）")
    args = parser.parse_args()

    setup_context(args.device)
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    if not args.skip_mnist or not os.path.exists(PRETRAIN_CKPT):
        from train_mnist import main as train_mnist_main
        run_step("Step 1: MNIST 预训练 LeNet5", train_mnist_main)
    else:
        print(f"跳过 MNIST 预训练，使用已有权重: {PRETRAIN_CKPT}")

    from finetune import build_network
    from src.config import BATCH_SIZE, DATA_DIR
    from src.dataset import create_garbage_dataset
    from src.trainer import save_result, train_and_evaluate

    all_results = {}

    for mode, lr in [("freeze", 0.01), ("full", FINETUNE_LR), ("lora", FINETUNE_LR)]:
        print(f"\n>>> 运行 {mode} 微调...")
        ds_train = create_garbage_dataset(DATA_DIR, batch_size=BATCH_SIZE, train=True)
        ds_test = create_garbage_dataset(DATA_DIR, batch_size=BATCH_SIZE, train=False)
        network, trainable, extra = build_network(mode)
        result = train_and_evaluate(
            network, ds_train, ds_test, lr=lr, epochs=args.epochs,
            trainable_params=trainable, ckpt_prefix=f"garbage_{mode}",
        )
        result["mode"] = mode
        result["lr"] = lr
        save_result(f"finetune_{mode}", result, extra)
        all_results[mode] = {**result, **extra}

    from compare_models import run_baseline, run_improved
    print("\n>>> 运行模型改进对比...")
    baseline = run_baseline(FINETUNE_LR, args.epochs)
    improved = run_improved(FINETUNE_LR, args.epochs)
    save_result("model_baseline", baseline, {"model": "LeNet5"})
    save_result("model_improved", improved, {"model": "LeNet5Plus"})
    all_results["model_comparison"] = {
        "baseline_acc": baseline["accuracy"],
        "improved_acc": improved["accuracy"],
        "delta": improved["accuracy"] - baseline["accuracy"],
    }

    summary_path = os.path.join(RESULT_DIR, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("全部实验完成！汇总结果:")
    print("=" * 60)
    for mode in ("freeze", "full", "lora"):
        r = all_results[mode]
        print(
            f"  [{mode:6s}] acc={r['accuracy']:.4f}  "
            f"time={r['train_time_sec']}s  mem={r['memory_after_mb']}MB  "
            f"trainable={r['trainable_params']:,}"
        )
    mc = all_results["model_comparison"]
    print(f"  [baseline] acc={mc['baseline_acc']:.4f}")
    print(f"  [improved] acc={mc['improved_acc']:.4f}  (提升 {mc['delta']:+.4f})")
    print(f"\n详细结果目录: {RESULT_DIR}")


if __name__ == "__main__":
    main()
