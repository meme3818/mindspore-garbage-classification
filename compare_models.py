"""
改进模型 LeNet5Plus 微调与对比实验。
在相同超参数下对比基础 LeNet5 与改进 LeNet5Plus 的准确率。
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import BATCH_SIZE, DATA_DIR, EPOCHS, FINETUNE_LR, NUM_CHANNELS, NUM_CLASSES, PRETRAIN_CKPT
from src.dataset import create_garbage_dataset
from src.lenet import LeNet5, LeNet5Plus
from src.trainer import (
    load_pretrained_matching,
    save_result,
    setup_context,
    train_and_evaluate,
)


def run_baseline(lr, epochs):
    network = LeNet5(num_class=NUM_CLASSES, num_channel=NUM_CHANNELS)
    load_pretrained_matching(network, PRETRAIN_CKPT, skip_prefixes=("fc3",))
    ds_train = create_garbage_dataset(DATA_DIR, batch_size=BATCH_SIZE, train=True)
    ds_test = create_garbage_dataset(DATA_DIR, batch_size=BATCH_SIZE, train=False)
    return train_and_evaluate(network, ds_train, ds_test, lr=lr, epochs=epochs, ckpt_prefix="baseline")


def run_improved(lr, epochs):
    network = LeNet5Plus(num_class=NUM_CLASSES, num_channel=NUM_CHANNELS)
    # 仅加载与 LeNet5 同名的 conv/fc 权重；bn 与 fc3 随机初始化
    load_pretrained_matching(
        network, PRETRAIN_CKPT,
        skip_prefixes=("fc3",),
        skip_name_contains=("bn",),
    )
    ds_train = create_garbage_dataset(DATA_DIR, batch_size=BATCH_SIZE, train=True)
    ds_test = create_garbage_dataset(DATA_DIR, batch_size=BATCH_SIZE, train=False)
    return train_and_evaluate(network, ds_train, ds_test, lr=lr, epochs=epochs, ckpt_prefix="improved")


def main():
    parser = argparse.ArgumentParser(description="Compare baseline vs improved LeNet5")
    parser.add_argument("--device", type=str, default="CPU", choices=["CPU", "GPU"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=FINETUNE_LR)
    args = parser.parse_args()

    if not os.path.exists(PRETRAIN_CKPT):
        print("请先运行 python train_mnist.py 生成预训练权重")
        sys.exit(1)

    setup_context(args.device)

    print("=" * 50)
    print("对比实验: LeNet5 (baseline) vs LeNet5Plus (improved)")
    print(f"超参数: lr={args.lr}, epochs={args.epochs}, batch_size={BATCH_SIZE}, seed=42")
    print("=" * 50)

    baseline = run_baseline(args.lr, args.epochs)
    save_result("model_baseline", baseline, {"model": "LeNet5", "improvements": "无"})

    improved = run_improved(args.lr, args.epochs)
    save_result("model_improved", improved, {
        "model": "LeNet5Plus",
        "improvements": "BatchNorm2d + Dropout(0.3, fc3前)",
    })

    print("\n" + "=" * 50)
    print("模型改进对比结果")
    print("=" * 50)
    print(f"LeNet5 (baseline)  准确率: {baseline['accuracy']:.4f}  耗时: {baseline['train_time_sec']}s")
    print(f"LeNet5Plus (改进)  准确率: {improved['accuracy']:.4f}  耗时: {improved['train_time_sec']}s")
    delta = improved["accuracy"] - baseline["accuracy"]
    print(f"准确率变化: {delta:+.4f} ({delta * 100:+.2f}%)")


if __name__ == "__main__":
    main()
