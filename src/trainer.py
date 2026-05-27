"""训练、评估与资源统计工具。"""

import json
import os
import time

import psutil
import mindspore as ms
import mindspore.nn as nn
from mindspore import context
from mindspore.train import Model, Accuracy, LossMonitor, TimeMonitor
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig

from src.config import CKPT_DIR, MOMENTUM, RESULT_DIR, SEED


def set_seed(seed=SEED):
    """固定随机种子，减少多次调试时准确率波动。"""
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    ms.set_seed(seed)


def setup_context(device_target="CPU"):
    """配置运行设备与计算模式（使用新 API，避免弃用警告）。"""
    set_seed()
    ms.set_device(device_target)
    context.set_context(mode=context.GRAPH_MODE)


def count_parameters(network):
    """统计总参数量与可训练参数量。"""
    total = 0
    trainable = 0
    for param in network.get_parameters():
        num = param.size
        total += num
        if param.requires_grad:
            trainable += num
    return total, trainable


def get_process_memory_mb():
    """获取当前进程 RSS 内存（MB）。"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def load_pretrained_matching(
    network,
    ckpt_path,
    skip_prefixes=("fc3",),
    skip_name_contains=None,
    verbose=True,
):
    """
    按名称与形状匹配加载预训练权重，避免 load_param_into_net 的误报警告。

    微调时 fc3（10 类→26 类）及 LeNet5Plus 的 bn 层不在预训练 ckpt 中，属正常现象。
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"预训练权重不存在: {ckpt_path}")

    if skip_name_contains is None:
        skip_name_contains = ()

    ckpt_dict = ms.load_checkpoint(ckpt_path)
    net_params = {p.name: p for p in network.get_parameters()}

    loaded, skipped_by_rule, shape_mismatch = [], [], []

    for key, value in ckpt_dict.items():
        if any(key.startswith(p) for p in skip_prefixes):
            skipped_by_rule.append(key)
            continue
        if any(part in key for part in skip_name_contains):
            skipped_by_rule.append(key)
            continue
        if key not in net_params:
            continue
        if net_params[key].shape != value.shape:
            shape_mismatch.append(key)
            continue
        net_params[key].set_data(value)
        loaded.append(key)

    expected_new = [
        n for n in net_params
        if n not in loaded
        and (n.startswith("fc3") or "bn" in n or "lora" in n)
    ]

    if verbose:
        print(f"[预训练加载] 已加载 {len(loaded)} 个参数: conv/fc 主干权重")
        if skipped_by_rule:
            print(f"[预训练加载] 按设计跳过 ckpt 中分类头: {[k for k in skipped_by_rule if k.startswith('fc3')]}")
        if expected_new:
            print(f"[预训练加载] 随机初始化新层（正常）: {expected_new[:6]}{'...' if len(expected_new) > 6 else ''}")
        if shape_mismatch:
            print(f"[预训练加载] 形状不匹配已忽略: {shape_mismatch}")

    return {
        "loaded": loaded,
        "skipped": skipped_by_rule,
        "expected_new": expected_new,
    }


def load_pretrained_except_head(network, ckpt_path, skip_prefixes=("fc3",)):
    """加载预训练权重，跳过分类头（兼容旧调用）。"""
    return load_pretrained_matching(network, ckpt_path, skip_prefixes=skip_prefixes)


def freeze_backbone(network, backbone_layers):
    """冻结 backbone 层参数。"""
    for layer_name in backbone_layers:
        layer = getattr(network, layer_name)
        for param in layer.get_parameters():
            param.requires_grad = False


def get_classifier_params(network, classifier_layer="fc3"):
    """仅返回分类头可训练参数。"""
    return getattr(network, classifier_layer).trainable_params()


def build_model(network, lr, trainable_params=None):
    """构建 MindSpore Model 对象。"""
    if trainable_params is None:
        trainable_params = network.trainable_params()
    loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")
    opt = nn.Momentum(trainable_params, learning_rate=lr, momentum=MOMENTUM)
    return Model(network, loss_fn=loss, optimizer=opt, metrics={"Accuracy": Accuracy()})


def train_and_evaluate(
    network,
    train_dataset,
    eval_dataset,
    lr,
    epochs,
    trainable_params=None,
    ckpt_prefix="model",
    save_ckpt=False,
):
    """训练并评估，返回指标字典。"""
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    mem_before = get_process_memory_mb()
    total_params, trainable_params_count = count_parameters(network)

    model = build_model(network, lr, trainable_params)
    callbacks = [LossMonitor(per_print_times=10), TimeMonitor()]

    if save_ckpt:
        config_ck = CheckpointConfig(save_checkpoint_steps=1000, keep_checkpoint_max=3)
        callbacks.append(ModelCheckpoint(prefix=ckpt_prefix, directory=CKPT_DIR, config=config_ck))

    start = time.time()
    model.train(epochs, train_dataset, callbacks=callbacks, dataset_sink_mode=False)
    train_time = time.time() - start

    mem_peak = get_process_memory_mb()
    acc_dict = model.eval(eval_dataset, dataset_sink_mode=False)
    accuracy = acc_dict.get("Accuracy", 0.0)

    return {
        "accuracy": float(accuracy),
        "train_time_sec": round(train_time, 2),
        "memory_before_mb": round(mem_before, 2),
        "memory_after_mb": round(mem_peak, 2),
        "total_params": total_params,
        "trainable_params": trainable_params_count,
        "epochs": epochs,
        "lr": lr,
    }


def save_result(name, result, extra=None):
    """保存实验结果到 JSON。"""
    os.makedirs(RESULT_DIR, exist_ok=True)
    payload = {"experiment": name, **result}
    if extra:
        payload.update(extra)
    path = os.path.join(RESULT_DIR, f"{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"结果已保存: {path}")
    return path
