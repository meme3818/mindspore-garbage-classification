"""
垃圾分类微调脚本，支持三种策略：freeze / full / lora
运行示例:
  python finetune.py --mode freeze
  python finetune.py --mode full
  python finetune.py --mode lora
"""

import argparse
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import (
    BATCH_SIZE, DATA_DIR, EPOCHS, FINETUNE_LR, NUM_CHANNELS, NUM_CLASSES, PRETRAIN_CKPT,
)
from src.dataset import create_garbage_dataset
from src.lenet import LeNet5
from src.lora import apply_lora_to_lenet, describe_lora_config, get_lora_trainable_params
from src.trainer import (
    count_parameters,
    freeze_backbone,
    get_classifier_params,
    load_pretrained_except_head,
    save_result,
    setup_context,
    train_and_evaluate,
)


def build_network(mode):
    """根据微调模式构建网络并配置可训练参数。"""
    network = LeNet5(num_class=NUM_CLASSES, num_channel=NUM_CHANNELS)
    load_pretrained_except_head(network, PRETRAIN_CKPT, skip_prefixes=("fc3",))

    extra_info = {}

    if mode == "freeze":
        freeze_backbone(network, network.backbone_layers)
        trainable = get_classifier_params(network)
        extra_info = {
            "frozen_layers": list(network.backbone_layers),
            "trainable_layers": [network.classifier_layer],
            "strategy": "冻结 conv1/conv2/fc1/fc2，仅训练 fc3 分类头",
        }

    elif mode == "full":
        trainable = network.trainable_params()
        extra_info = {
            "frozen_layers": [],
            "trainable_layers": ["conv1", "conv2", "fc1", "fc2", "fc3"],
            "strategy": "全量微调，所有层参与训练，学习率应较小",
        }

    elif mode == "lora":
        network = apply_lora_to_lenet(network)
        trainable = get_lora_trainable_params(network)
        extra_info = describe_lora_config()

    else:
        raise ValueError(f"未知微调模式: {mode}")

    total, trainable_count = count_parameters(network)
    print(f"总参数量: {total:,} | 可训练参数量: {trainable_count:,}")
    return network, trainable, extra_info


def main():
    parser = argparse.ArgumentParser(description="Fine-tune LeNet5 on garbage classification")
    parser.add_argument("--mode", type=str, required=True, choices=["freeze", "full", "lora"])
    parser.add_argument("--device", type=str, default="CPU", choices=["CPU", "GPU"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=None, help="默认: freeze=0.01, full/lora=0.001")
    args = parser.parse_args()

    if not os.path.exists(PRETRAIN_CKPT):
        print(f"未找到预训练权重 {PRETRAIN_CKPT}，请先运行 python train_mnist.py")
        sys.exit(1)

    setup_context(args.device)

    lr = args.lr
    if lr is None:
        lr = 0.01 if args.mode == "freeze" else FINETUNE_LR

    ds_train = create_garbage_dataset(DATA_DIR, batch_size=BATCH_SIZE, train=True)
    ds_test = create_garbage_dataset(DATA_DIR, batch_size=BATCH_SIZE, train=False)

    network, trainable_params, extra_info = build_network(args.mode)

    print("=" * 50)
    print(f"微调模式: {args.mode.upper()} | lr={lr} | epochs={args.epochs}")
    print("=" * 50)

    result = train_and_evaluate(
        network=network,
        train_dataset=ds_train,
        eval_dataset=ds_test,
        lr=lr,
        epochs=args.epochs,
        trainable_params=trainable_params,
        ckpt_prefix=f"garbage_{args.mode}",
    )
    result["mode"] = args.mode
    save_result(f"finetune_{args.mode}", result, extra_info)

    print(f"\n[{args.mode}] 测试准确率: {result['accuracy']:.4f}")
    print(f"[{args.mode}] 训练耗时: {result['train_time_sec']}s")
    print(f"[{args.mode}] 内存占用: {result['memory_after_mb']} MB")


if __name__ == "__main__":
    main()
