# 运行、复核和继续研究

## 最短路径

在项目目录双击 [IsingLab.html](../IsingLab.html)。浏览器版已经内嵌模型权重和结果表，不读取硬盘上的 Python 文件。它回放真实网络的模拟反演结果，二维、三维和四维的自旋实验则在浏览器里实时计算。

选择「剪断 / 接回」改变连边，点击「+ 512 次」增加观测。用「导出 CSV」记录完整的图、自旋、固定点、温度、每点随机簇计数和预测。三维与四维导出全图。坐标按行优先，轴 0 对应最慢变化的下标，每个 `axis_k` 表示通向第 k 轴正向周期邻居的边。导出的只有当前快照与累计量，不能据此恢复完整随机轨迹。

```bash
python -m isinglab.exchange path/to/isinglab_2d_16_n576.csv --out replays/capture.npz
```

命令独立运行 Python 模型，输出网页和 Python 的最大数值差、相对于导出采样图的 MAE。前者检查实现一致性，后者包含有限采样误差。

## 环境

已验证的数值环境使用 Python 3.9.25 和 PyTorch 2.8.0。新建环境推荐 Python 3.12。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python scripts/build_native.py
python -m unittest discover -s tests -v
```

- macOS 使用系统 C++17 编译器，Linux 可使用 GCC。若没有编译器，`simulate(..., backend="python")` 和通用 MH 仍可运行。Win32 的原生构建没有在这次实测中验证，Windows GPU 训练不依赖本地动态库。
- 不在已导入原生库的同一个 Python 进程里重新编译它。开发时先结束旧进程，再运行构建命令。
- 需要 Streamlit 时，执行 `python -m pip install -e '.[studio]'`，然后运行 `streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats=false`。
- 运行笔记本需要 Jupyter 和 ipykernel。批量执行另需 nbformat 与 nbclient，使用 `python scripts/run_notebooks.py --kernel python3`，内核中需要装有项目依赖。

## 快速实验

```bash
python -m isinglab --help
python -m isinglab simulate --method exact --L 4 --T 2.2691853142
python -m isinglab simulate --method wolff --dim 4 --L 6 --T 6.68 --samples 2048
python -m isinglab predict --model BP --L 12 --source 65 --steps 64
python -m isinglab predict --model recurrent --L 32 --drop 0.1 --steps 72 --out replays/y.npz
python -m isinglab sample --block 4 --T 2.269 --samples 2048 --warm 1024 --autoregressive
python -m isinglab simulate --kind karate --T 4 --samples 1000 --thin 8 --out replays/data.npz
python -m isinglab infer replays/data.npz --T 4 --out replays/inverse.npz
```

`predict` 默认只在终端展示最多 64 个点，`--out` 保存整个数组。`infer` 只读取 NPZ 中的 `spins`。也支持每行为一次完整快照的数值 CSV 或 NPY，元素必须是 ±1。它不会把网页导出的单张图误认成一批独立观测。`--T` 让反演使用已知单位耦合的留出规则，否则使用固定阈值。一般图的 `--L` 指节点数，karate 固定使用 34 个节点。

## 复现实验

```bash
python scripts/reproduce.py --profile smoke --workers 1
python scripts/reproduce.py --profile research --device cpu --workers 2
python scripts/reproduce.py --profile research --device cpu --workers 2 --resume
```

- 精简流程只检查主要程序能否串起来，默认写入 `replays/smoke`。完整流程默认写入 `replays/research`，重新训练并生成新表、新图、新网页，不会改写随附的论文数字。
- 通过 `--folder` 指向单独目录。中断后保持配置、设备和路径不变并加 `--resume`。整阶段记录在 `run.json`，模型断点含优化器、学习率与随机数状态，恢复测试比较了中断重启和连续训练的最终参数。
- 阶段日志写在各自的 `.log` 中。把上次复现留下的结果当作只读基线。要修改训练代码或参数，选新的输出目录。个别底层模块若未设置 `--out` 会写到默认结果目录，优先用完整驱动脚本。
- 在同一机器上跑完整流程时，`--device cuda` 控制模型训练。Python/C++ 物理采样、统计分析和页面生成仍在 CPU。完整流程还会使用无网络的本地投票文件。
- 另行验证页面时，先在测试环境安装 Playwright 和 Chromium，再运行 `python scripts/check_browser.py`，最后在数值环境运行 `python scripts/check_parity.py`。检查范围包括五个视口、格点操作、正负桥、表决档案和导出的 CSV。

## 使用远端 GPU

项目已用 SSH 别名 `rog` 在 Windows 的 RTX 4070 Laptop GPU 上完成训练。脚本要求已登记的主机密钥，远端使用现成 CUDA 环境。它不会写入代理设置，不安装远端依赖，不启停其他人的任务。第一次运行前，确保本地有 `data/base_train.npz`、`base_val.npz`、`three_train.npz`、`three_val.npz`。可用 `python -m isinglab.data` 和 `python -m isinglab.data --three --name three` 重新生成。

```bash
export ISING_REMOTE_HOST=rog
export ISING_REMOTE_PYTHON='D:/path/to/python.exe'
export ISING_REMOTE_ROOT='D:/dev/IsingLab/study_02'
python scripts/compute.py rog stage
python scripts/compute.py rog run train --device cuda
python scripts/compute.py rog run train --device cuda --tag tuned --models neuralbp recurrent
python scripts/compute.py rog run train --device cuda --tag mixed --models neuralbp recurrent
python scripts/compute.py rog fetch
```

使用实际 Python 路径替换示例。输入包只收集项目源码、配置和合成训练数据。脚本依赖 Windows 的 `cmd.exe`，用 SSH 标准输入传输，避免 SFTP 未开启导致中断。GPU 进程上限取总显存 40% 与可用显存 60% 的较小者。空闲不足 1 GiB 时跳过该次启动。若仍遇到显存不足，使用新的试验目录和更小的 `--batch`，并记录训练协议改变。复用同一目录、同一参数重跑可以恢复检查点。

`fetch` 会合并同名结果到项目的 `artifacts`。想保留发布数字时请在项目副本中做新的远端运行。远程环境与新安装的 CUDA 版本可能存在浮点差异。

## 使用 Colab

本轮用独立的 T4 运行下面这份小系统 GPU 校验。只上传独立 Python 文件，不读取工作区里的原始投票记录。Colab CLI 的 `run` 结束后回收此次临时会话。已有计算额度可能被消耗。

```bash
colab usage
REQUEST_TIMEOUT=75 colab run --gpu T4 --timeout 150 isinglab/gpucheck.py
```

上面是一次性检查，输出五个种子、三个温度、完整枚举真值与 GPU 估计。用量不足时，直接采用本地 CPU 和 ROG 的路径。需要长训练时，脚本也提供 `colab stage`、`colab run train --device cuda`、`colab fetch`、`colab stop`，均通过 `python scripts/compute.py` 调用。长训练会话需要自行确认结果已完整取回后再关闭。此分支未在本轮跑长任务。

## 重新生成图、页面和报告

```bash
python -m isinglab.statistics
python -m isinglab.figures
python -m isinglab.publish
python scripts/build_report.py
```

图表与离线页面从已保存的模型和原始记录生成。报告排版需要 TeX Live 的 XeLaTeX、ctex、Fandol 字体和 TeX Gyre 字体，导出检查需要 Poppler。论文正文对应随附结果。更换实验数据后，应重新审核数值、区间和文字。
