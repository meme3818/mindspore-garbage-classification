# 路径和训练参数，改这里就行

import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data_en")
MNIST_DIR = os.path.join(ROOT_DIR, "MNIST_Data")
CKPT_DIR = os.path.join(ROOT_DIR, "checkpoints")
RESULT_DIR = os.path.join(ROOT_DIR, "results")

NUM_CLASSES = 26      # 垃圾数据集 26 类
IMAGE_SIZE = 32
NUM_CHANNELS = 1      # 转成灰度图输入
SEED = 42             # 固定种子，不然每次跑准确率差很多

BATCH_SIZE = 32
EPOCHS = 50
LR = 0.01
FINETUNE_LR = 0.003   # 全量/LoRA 用这个，比预训练小一点
MOMENTUM = 0.9
LORA_RANK = 4
LORA_ALPHA = 8

MNIST_EPOCHS = 1
MNIST_LR = 0.01

PRETRAIN_CKPT = os.path.join(CKPT_DIR, "lenet_mnist.ckpt")

# 类别名要和 data_en 文件夹名一致
GARBAGE_CLASSES = [
    "Banana Peel", "Basketball", "Battery", "Broom", "Cans", "Cardboard",
    "Ceramic Bowl", "Dirty Cloth", "Disposable Chopsticks", "Eggshell",
    "Fluorescent lamp", "Glass Bottle", "Glassware", "Hats", "Lighter",
    "Metalware", "Newspaper", "Old Mirror", "Orange Peel", "Paint bucket",
    "Paper", "Plastic Bottle", "Seashell", "Tablet capsules", "Toothbrush",
    "Vegetable Leaf",
]
