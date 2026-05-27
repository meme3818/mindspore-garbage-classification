@echo off
cd /d %~dp0
set PYTHON=%CONDA_PREFIX%\python.exe
if not exist "%PYTHON%" set PYTHON=D:\code\Anaconda\App\envs\mindspore_env\python.exe

if not exist "%PYTHON%" (
    echo 先 conda activate mindspore_env
    pause
    exit /b 1
)

if not exist "checkpoints\lenet_mnist.ckpt" (
    "%PYTHON%" train_mnist.py --device CPU
)

"%PYTHON%" run_experiment.py --device CPU --skip_mnist
pause
