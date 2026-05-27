# 深度学习实验：手写数字识别与垃圾分类

基于 **MindSpore** 框架，使用 **LeNet5** 在 MNIST 上预训练，再在 26 类垃圾分类数据集上进行迁移学习（Fine-Tune）。

## 环境要求

| 项目 | 说明 |
|------|------|
| Conda 环境 | **mindspore_env**（推荐） |
| Python | 3.9+ |
| MindSpore | 2.7+ / 2.9+（CPU/GPU） |

```bash
conda activate mindspore_env
cd d:\code\pycharm\mindspore_test
pip install -r requirements.txt
```

Windows 下一键运行（已配置 mindspore_env 路径）：

```bat
run.bat
```

或手动指定解释器：

```bat
D:\code\Anaconda\App\envs\mindspore_env\python.exe run_experiment.py --device CPU --skip_mnist
```

## 数据集

1. **MNIST**：运行 `train_mnist.py` 时自动下载
2. **垃圾分类（26 类）**：下载 [data_en.zip](https://ascend-professional-construction-dataset.obs.cn-north-4.myhuaweicloud.com/MindStudio-pc/data_en.zip) 解压到 `data_en/`

## 运行方式

```bash
conda activate mindspore_env

# 1. MNIST 预训练
python train_mnist.py --device CPU

# 2. 单独微调
python finetune.py --mode freeze
python finetune.py --mode full
python finetune.py --mode lora

# 3. 模型改进对比
python compare_models.py --device CPU

# 4. 一键全部实验
python run_experiment.py --device CPU --epochs 50 --skip_mnist
```

## 常见问题

### 1. `device_target` 弃用警告

已改用 `mindspore.set_device()`，不应再出现该警告。若仍看到，请拉取最新 `src/trainer.py`。

### 2. `fc3.weight / fc3.bias are not loaded`

**正常现象。** MNIST 预训练为 10 类，垃圾分类为 26 类，分类头形状不同，微调时故意不加载 `fc3`，由代码随机初始化并训练。

### 3. `bn1/bn2... are not loaded`（LeNet5Plus）

**正常现象。** 改进模型新增的 BatchNorm 层在 MNIST 预训练 ckpt 中不存在，会随机初始化。

当前版本使用 `load_pretrained_matching()` 按名称加载，并以 `[预训练加载]` 日志说明，**不再触发** `load_param_into_net` 的误报警告。

### 4. 调试时准确率下降 / 波动

可能原因与对策：

| 原因 | 对策（已实现） |
|------|----------------|
| 未固定随机种子 | `SEED=42`，`setup_context()` 内调用 `set_seed()` |
| 测试集 `drop_remainder=True` 丢样本 | 测试集改为 `drop_remainder=False` |
| 学习率过大破坏预训练 | 全量/LoRA 使用 `FINETUNE_LR=0.003` |
| 无数据增强 | 训练集增加随机水平翻转 |
| LeNet5Plus Dropout 过强 | 降为 0.3，且仅在 fc3 前使用 |

多次对比实验请使用相同 `--epochs` 与 `--device`，并固定 `mindspore_env` 环境。

## 微调策略

| 策略 | 冻结层 | 可训练层 |
|------|--------|----------|
| freeze | conv1~fc2 | fc3 |
| full | 无 | 全部 |
| lora | conv1/2 + fc1/fc2 原权重 | LoRA 分支 + fc3 |

## 项目结构

见 `实验报告.md` 与 `src/` 目录说明。
