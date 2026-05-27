# 手写数字 + 垃圾分类（MindSpore 实验）

课程实验：MNIST 上训 LeNet5，再微调到 26 类垃圾数据。

环境：`conda activate mindspore_env`

## 数据

1. MNIST：跑 `train_mnist.py` 会自动下  
2. 垃圾数据：下载 [data_en.zip](https://ascend-professional-construction-dataset.obs.cn-north-4.myhuaweicloud.com/MindStudio-pc/data_en.zip)，解压到 `data_en/`

## 运行说明

```bash
# 1. 预训练
python train_mnist.py

# 2. 微调（三选一）
python finetune.py --mode freeze
python finetune.py --mode full
python finetune.py --mode lora

# 3. 改进模型对比
python compare_models.py

# 4. 全跑一遍
python run_experiment.py --skip_mnist
```

Windows 也可以双击 `run.bat`（先改里面的 python 路径）。

## 目录说明

- `src/` 模型、数据、训练工具  
- `checkpoints/` 权重（本地生成，不上传 git）  
- `results/` 实验 json 结果  
- `实验报告.md` 报告正文  

## 说明

- 加载预训练时 **fc3 不会加载**，因为 MNIST 10 类、垃圾 26 类，最后一层要重训。  
- 参数在 `src/config.py` 里改。  
- 详细原理见 `实验报告.md`。
