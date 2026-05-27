# LoRA 微调，在 fc 层旁边加个小分支，参数少训得快

import mindspore.nn as nn
from mindspore.common.initializer import HeUniform


class LoRADense(nn.Cell):
    # 原 Dense 不动，多加 lora_a、lora_b 两条支路

    def __init__(self, dense_layer, rank=4, alpha=8):
        super().__init__()
        self.original = dense_layer
        in_features = dense_layer.in_channels
        out_features = dense_layer.out_channels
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
    params = []
    for name in ("fc1", "fc2"):
        layer = getattr(network, name)
        if isinstance(layer, LoRADense):
            params.extend(layer.lora_params())
    params.extend(network.fc3.trainable_params())
    return params


def describe_lora_config():
    # 写实验报告时抄这段说明即可
    return {
        "frozen_layers": ["conv1", "conv2"],
        "lora_layers": ["fc1", "fc2"],
        "trainable_layers": ["fc1.lora_a", "fc1.lora_b", "fc2.lora_a", "fc2.lora_b", "fc3"],
        "strategy": "conv 冻住；fc1/fc2 用 LoRA；fc3 重新训（26类）",
    }
