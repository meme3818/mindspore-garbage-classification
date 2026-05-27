@echo off
REM 使用 conda 环境 mindspore_env 运行（请按本机路径修改 PYTHON）
cd /d %~dp0
set PYTHON=%CONDA_PREFIX%\python.exe
if not exist "%PYTHON%" set PYTHON=D:\code\Anaconda\App\envs\mindspore_env\python.exe

if not exist "%PYTHON%" (
    echo 未找到 Python，请先执行: conda activate mindspore_env
    exit /b 1
)

echo Using: %PYTHON%
"%PYTHON%" --version

if not exist "checkpoints\lenet_mnist.ckpt" (
    echo [1/2] MNIST 预训练...
    "%PYTHON%" train_mnist.py --device CPU
)

echo [2/2] 垃圾分类微调与对比实验...
"%PYTHON%" run_experiment.py --device CPU --skip_mnist
pause
