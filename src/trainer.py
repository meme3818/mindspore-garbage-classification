# 训练、加载权重、记一下时间和内存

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
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    ms.set_seed(seed)


def setup_context(device_target="CPU"):
    set_seed()
    ms.set_device(device_target)
    context.set_context(mode=context.GRAPH_MODE)


def count_parameters(network):
    total, trainable = 0, 0
    for param in network.get_parameters():
        total += param.size
        if param.requires_grad:
            trainable += param.size
    return total, trainable


def get_process_memory_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def load_pretrained_matching(network, ckpt_path, skip_prefixes=("fc3",), skip_name_contains=None, verbose=True):
    # 从 MNIST 的 ckpt 加载能对的上的层；fc3 是 10 类，垃圾是 26 类，故意不加载
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError("找不到预训练文件: " + ckpt_path)

    if skip_name_contains is None:
        skip_name_contains = ()

    ckpt_dict = ms.load_checkpoint(ckpt_path)
    net_params = {p.name: p for p in network.get_parameters()}
    loaded = []

    for key, value in ckpt_dict.items():
        if any(key.startswith(p) for p in skip_prefixes):
            continue
        if any(part in key for part in skip_name_contains):
            continue
        if key not in net_params:
            continue
        if net_params[key].shape != value.shape:
            continue
        net_params[key].set_data(value)
        loaded.append(key)

    if verbose:
        print(f"[预训练加载] 已加载 {len(loaded)} 个参数（conv/fc 主干）")
        print("[预训练加载] fc3 未加载（MNIST 10 类 -> 垃圾 26 类，属正常）")

    return loaded


def load_pretrained_except_head(network, ckpt_path, skip_prefixes=("fc3",)):
    load_pretrained_matching(network, ckpt_path, skip_prefixes=skip_prefixes)
    return [k for k in ("fc3.weight", "fc3.bias")]


def freeze_backbone(network, backbone_layers):
    for layer_name in backbone_layers:
        layer = getattr(network, layer_name)
        for param in layer.get_parameters():
            param.requires_grad = False


def get_classifier_params(network, classifier_layer="fc3"):
    return getattr(network, classifier_layer).trainable_params()


def build_model(network, lr, trainable_params=None):
    if trainable_params is None:
        trainable_params = network.trainable_params()
    loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")
    opt = nn.Momentum(trainable_params, learning_rate=lr, momentum=MOMENTUM)
    return Model(network, loss_fn=loss, optimizer=opt, metrics={"Accuracy": Accuracy()})


def train_and_evaluate(network, train_dataset, eval_dataset, lr, epochs,
                       trainable_params=None, ckpt_prefix="model", save_ckpt=False):
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    mem_before = get_process_memory_mb()
    total_params, trainable_params_count = count_parameters(network)

    model = build_model(network, lr, trainable_params)
    callbacks = [LossMonitor(per_print_times=10), TimeMonitor()]
    if save_ckpt:
        config_ck = CheckpointConfig(save_checkpoint_steps=1000, keep_checkpoint_max=3)
        callbacks.append(ModelCheckpoint(prefix=ckpt_prefix, directory=CKPT_DIR, config=config_ck))

    t0 = time.time()
    model.train(epochs, train_dataset, callbacks=callbacks, dataset_sink_mode=False)
    train_time = time.time() - t0

    acc_dict = model.eval(eval_dataset, dataset_sink_mode=False)
    accuracy = acc_dict.get("Accuracy", 0.0)

    return {
        "accuracy": float(accuracy),
        "train_time_sec": round(train_time, 2),
        "memory_before_mb": round(mem_before, 2),
        "memory_after_mb": round(get_process_memory_mb(), 2),
        "total_params": total_params,
        "trainable_params": trainable_params_count,
        "epochs": epochs,
        "lr": lr,
    }


def save_result(name, result, extra=None):
    os.makedirs(RESULT_DIR, exist_ok=True)
    data = {"experiment": name, **result}
    if extra:
        data.update(extra)
    path = os.path.join(RESULT_DIR, name + ".json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"结果已保存: {path}")
