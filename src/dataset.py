"""MNIST 与垃圾分类数据集加载。"""

import os

import numpy as np
import mindspore.dataset as ds
import mindspore.dataset.vision as vision
import mindspore.dataset.transforms as transforms
from mindspore import dtype as mstype

from src.config import BATCH_SIZE, GARBAGE_CLASSES, IMAGE_SIZE, MNIST_DIR, NUM_CHANNELS


def _garbage_preprocess_train(image):
    """训练集预处理：灰度化 + 随机水平翻转增强。"""
    import random
    from PIL import Image

    if image.ndim == 2:
        pil = Image.fromarray(image.astype(np.uint8), mode="L")
    else:
        pil = Image.fromarray(image.astype(np.uint8)).convert("L")
    if random.random() > 0.5:
        pil = pil.transpose(Image.FLIP_LEFT_RIGHT)
    pil = pil.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    arr = np.array(pil, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return arr[np.newaxis, ...]


def _garbage_preprocess_eval(image):
    """测试集预处理：无随机增强，保证评估稳定可复现。"""
    from PIL import Image

    if image.ndim == 2:
        pil = Image.fromarray(image.astype(np.uint8), mode="L")
    else:
        pil = Image.fromarray(image.astype(np.uint8)).convert("L")
    pil = pil.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    arr = np.array(pil, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return arr[np.newaxis, ...]


def create_mnist_dataset(data_path, batch_size=BATCH_SIZE, train=True, repeat_size=1):
    """加载 MNIST 数据集（28x28 灰度 -> 32x32）。"""
    if train:
        dataset = ds.MnistDataset(data_path, usage="train", shuffle=True)
    else:
        dataset = ds.MnistDataset(data_path, usage="test", shuffle=False)

    resize_op = vision.Resize((IMAGE_SIZE, IMAGE_SIZE))
    rescale_op = vision.Rescale(1.0 / 255.0, 0.0)
    normalize_op = vision.Normalize(mean=[0.1307], std=[0.3081])
    hwc2chw_op = vision.HWC2CHW()
    type_cast_op = transforms.TypeCast(mstype.int32)

    dataset = dataset.map(type_cast_op, "label")
    dataset = dataset.map(
        operations=[resize_op, rescale_op, normalize_op, hwc2chw_op],
        input_columns="image",
    )
    if train:
        dataset = dataset.shuffle(buffer_size=10000)
    dataset = dataset.batch(batch_size, drop_remainder=True)
    dataset = dataset.repeat(repeat_size)
    return dataset


def download_mnist(target_dir=MNIST_DIR):
    """下载 MNIST 数据集到本地。"""
    import gzip
    import urllib.request

    os.makedirs(target_dir, exist_ok=True)
    base_url = "https://ossci-datasets.s3.amazonaws.com/mnist/"
    files = [
        "train-images-idx3-ubyte", "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte",
    ]
    for name in files:
        gz_path = os.path.join(target_dir, name + ".gz")
        out_path = os.path.join(target_dir, name)
        if not os.path.exists(out_path):
            print(f"Downloading {name}...")
            urllib.request.urlretrieve(base_url + name + ".gz", gz_path)
            with gzip.open(gz_path, "rb") as f_in:
                with open(out_path, "wb") as f_out:
                    f_out.write(f_in.read())
            os.remove(gz_path)
    print(f"MNIST dataset ready at {target_dir}")


def create_garbage_dataset(data_path, batch_size=BATCH_SIZE, train=True):
    """加载 26 类垃圾分类 RGB 图像，转灰度并缩放到 32x32。"""
    split = "train" if train else "test"
    path = os.path.join(data_path, split)
    class_index = {name: idx for idx, name in enumerate(GARBAGE_CLASSES)}

    dataset = ds.ImageFolderDataset(
        path, shuffle=train, class_indexing=class_index, num_parallel_workers=4,
    )

    type_cast_op = transforms.TypeCast(mstype.int32)
    dataset = dataset.map(type_cast_op, "label")
    preprocess_fn = _garbage_preprocess_train if train else _garbage_preprocess_eval
    dataset = dataset.map(
        operations=[vision.Decode(), preprocess_fn],
        input_columns="image",
        num_parallel_workers=4,
    )
    if train:
        dataset = dataset.shuffle(buffer_size=500)
    # 测试集保留尾批，避免丢弃样本导致准确率波动
    dataset = dataset.batch(batch_size, drop_remainder=train)
    return dataset
