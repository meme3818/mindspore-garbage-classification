"""
在 MNIST 上训练 LeNet5 预训练模型。
运行: python train_mnist.py [--device CPU]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mindspore as ms
import mindspore.nn as nn
from mindspore.train import Model, Accuracy, LossMonitor
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig

from src.config import BATCH_SIZE, CKPT_DIR, MNIST_DIR, MNIST_EPOCHS, MNIST_LR, MOMENTUM, PRETRAIN_CKPT
from src.dataset import create_mnist_dataset, download_mnist
from src.lenet import LeNet5
from src.trainer import setup_context


def main():
    parser = argparse.ArgumentParser(description="Train LeNet5 on MNIST")
    parser.add_argument("--device", type=str, default="CPU", choices=["CPU", "GPU"])
    args = parser.parse_args()

    setup_context(args.device)
    os.makedirs(CKPT_DIR, exist_ok=True)

    download_mnist(MNIST_DIR)
    ds_train = create_mnist_dataset(MNIST_DIR, train=True)
    ds_test = create_mnist_dataset(MNIST_DIR, train=False)

    network = LeNet5(num_class=10, num_channel=1)
    loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")
    opt = nn.Momentum(network.trainable_params(), learning_rate=MNIST_LR, momentum=MOMENTUM)
    model = Model(network, loss_fn=loss, optimizer=opt, metrics={"Accuracy": Accuracy()})

    config_ck = CheckpointConfig(save_checkpoint_steps=ds_train.get_dataset_size(), keep_checkpoint_max=5)
    ckpt_cb = ModelCheckpoint(prefix="lenet_mnist", directory=CKPT_DIR, config=config_ck)

    print("=" * 50)
    print("开始在 MNIST 上训练 LeNet5 预训练模型")
    print("=" * 50)
    model.train(MNIST_EPOCHS, ds_train, callbacks=[ckpt_cb, LossMonitor()], dataset_sink_mode=False)

    acc = model.eval(ds_test, dataset_sink_mode=False)
    print(f"MNIST 测试准确率: {acc}")

    # 保存为固定文件名供微调使用
    ms.save_checkpoint(network, PRETRAIN_CKPT)
    print(f"预训练权重已保存: {PRETRAIN_CKPT}")


if __name__ == "__main__":
    main()
