# 垃圾分类微调：python finetune.py --mode freeze|full|lora

import argparse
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
    net = LeNet5(num_class=NUM_CLASSES, num_channel=NUM_CHANNELS)
    load_pretrained_except_head(net, PRETRAIN_CKPT, skip_prefixes=("fc3",))

    if mode == "freeze":
        freeze_backbone(net, net.backbone_layers)
        trainable = get_classifier_params(net)
        extra = {
            "frozen_layers": list(net.backbone_layers),
            "trainable_layers": ["fc3"],
            "strategy": "只训最后一层 fc3",
        }
    elif mode == "full":
        trainable = net.trainable_params()
        extra = {
            "frozen_layers": [],
            "trainable_layers": ["conv1", "conv2", "fc1", "fc2", "fc3"],
            "strategy": "全部层一起训",
        }
    elif mode == "lora":
        net = apply_lora_to_lenet(net)
        trainable = get_lora_trainable_params(net)
        extra = describe_lora_config()
    else:
        raise ValueError("mode 只能是 freeze / full / lora")

    total, n_train = count_parameters(net)
    print(f"总参数量: {total:,} | 可训练参数量: {n_train:,}")
    return net, trainable, extra


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["freeze", "full", "lora"])
    parser.add_argument("--device", default="CPU", choices=["CPU", "GPU"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=None)
    args = parser.parse_args()

    if not os.path.exists(PRETRAIN_CKPT):
        print(f"未找到预训练权重 {PRETRAIN_CKPT}，请先运行 python train_mnist.py")
        sys.exit(1)

    setup_context(args.device)
    lr = args.lr if args.lr is not None else (0.01 if args.mode == "freeze" else FINETUNE_LR)

    ds_train = create_garbage_dataset(DATA_DIR, batch_size=BATCH_SIZE, train=True)
    ds_test = create_garbage_dataset(DATA_DIR, batch_size=BATCH_SIZE, train=False)

    net, trainable, extra = build_network(args.mode)

    print("=" * 50)
    print(f"微调模式: {args.mode.upper()} | lr={lr} | epochs={args.epochs}")
    print("=" * 50)

    result = train_and_evaluate(
        net, ds_train, ds_test, lr=lr, epochs=args.epochs,
        trainable_params=trainable, ckpt_prefix="garbage_" + args.mode,
    )
    result["mode"] = args.mode
    save_result("finetune_" + args.mode, result, extra)

    print(f"\n[{args.mode}] 测试准确率: {result['accuracy']:.4f}")
    print(f"[{args.mode}] 训练耗时: {result['train_time_sec']}s")
    print(f"[{args.mode}] 内存占用: {result['memory_after_mb']} MB")


if __name__ == "__main__":
    main()
