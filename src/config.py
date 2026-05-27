"""实验全局配置与超参数（各对比实验保持一致）。"""

import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data_en")
MNIST_DIR = os.path.join(ROOT_DIR, "MNIST_Data")
CKPT_DIR = os.path.join(ROOT_DIR, "checkpoints")
RESULT_DIR = os.path.join(ROOT_DIR, "results")

NUM_CLASSES = 26
IMAGE_SIZE = 32
NUM_CHANNELS = 1
SEED = 42

# 统一超参数（改进模型对比时使用相同设置）
BATCH_SIZE = 32
EPOCHS = 50
LR = 0.01
# 全量/LoRA 微调学习率（较预训练 lr 降低，避免破坏已学特征）
FINETUNE_LR = 0.003
MOMENTUM = 0.9
LORA_RANK = 4
LORA_ALPHA = 8

MNIST_EPOCHS = 1
MNIST_LR = 0.01

PRETRAIN_CKPT = os.path.join(CKPT_DIR, "lenet_mnist.ckpt")

GARBAGE_CLASSES = [
    "Banana Peel", "Basketball", "Battery", "Broom", "Cans", "Cardboard",
    "Ceramic Bowl", "Dirty Cloth", "Disposable Chopsticks", "Eggshell",
    "Fluorescent lamp", "Glass Bottle", "Glassware", "Hats", "Lighter",
    "Metalware", "Newspaper", "Old Mirror", "Orange Peel", "Paint bucket",
    "Paper", "Plastic Bottle", "Seashell", "Tablet capsules", "Toothbrush",
    "Vegetable Leaf",
]
