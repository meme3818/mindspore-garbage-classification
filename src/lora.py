"""LoRA（Low-Rank Adaptation）层实现，用于参数高效微调。"""

import mindspore.nn as nn
from mindspore.common.initializer import HeUniform


class LoRADense(nn.Cell):
    """
    对全连接层施加 LoRA 微调。
    原始权重 W 冻结，新增低秩分解 ΔW = B @ A，输出 y = Wx + (α/r) * B(Ax)。
    """

    def __init__(self, dense_layer, rank=4, alpha=8):
        super().__init__()
        self.original = dense_layer
        in_features = dense_layer.in_channels
        out_features = dense_layer.out_channels
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_a = nn.Dense(in_features, rank, has_bias=False, weight_init=HeUniform())
        self.lora_b = nn.Dense(rank, out_features, has_bias=False, weight_init=HeUniform())

    def construct(self, x):
        return self.original(x) + self.lora_b(self.lora_a(x)) * self.scaling

    def lora_params(self):
        return self.lora_a.trainable_params() + self.lora_b.trainable_params()


def _freeze_cell(cell):
    for param in cell.get_parameters():
        param.requires_grad = False


def apply_lora_to_lenet(network, rank=4, alpha=8):
    """
    在 LeNet5 的 fc1、fc2 上应用 LoRA。
    冻结 conv1、conv2 的卷积权重；fc1/fc2 原始权重冻结，仅训练 LoRA 分支与 fc3。
    """
    _freeze_cell(network.conv1)
    _freeze_cell(network.conv2)

    fc1_orig = network.fc1
    fc2_orig = network.fc2
    _freeze_cell(fc1_orig)
    _freeze_cell(fc2_orig)
    network.fc1 = LoRADense(fc1_orig, rank=rank, alpha=alpha)
    network.fc2 = LoRADense(fc2_orig, rank=rank, alpha=alpha)

    return network


def get_lora_trainable_params(network):
    """收集 LoRA 可训练参数 + 分类头 fc3。"""
    params = []
    for name in ("fc1", "fc2"):
        layer = getattr(network, name)
        if isinstance(layer, LoRADense):
            params.extend(layer.lora_params())
    params.extend(network.fc3.trainable_params())
    return params


def describe_lora_config():
    return {
        "frozen_layers": ["conv1", "conv2"],
        "lora_layers": ["fc1", "fc2"],
        "trainable_layers": ["fc1.lora_a", "fc1.lora_b", "fc2.lora_a", "fc2.lora_b", "fc3"],
        "description": (
            "conv1/conv2 完全冻结保留 MNIST 低级特征；"
            "fc1/fc2 原始权重冻结，通过 rank=4 的 LoRA 分支学习任务相关的高层特征；"
            "fc3 随机初始化并全量训练以适配 26 类输出。"
        ),
    }
