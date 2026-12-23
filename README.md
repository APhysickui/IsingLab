# Ising Lab · 伊辛实验室

[在线实验室](https://aphysickui.github.io/IsingLab/)　/　[12 页中文研究报告](output/pdf/IsingLab.pdf)　/　[教学笔记](notebooks/01_first_gnn.ipynb)　/　[学习路线](docs/READING.md)

[![Ising Lab · 封面上的墨点随自旋场变化](docs/cover.png)](https://aphysickui.github.io/IsingLab/)

固定一颗自旋，关联能传多远？只给一叠快照，能找回多少条看不见的边？

Ising Lab 把模拟、预测和反演放在同一组实验里。网页用原生 JavaScript 运行，核心图网络用 PyTorch 手写。随库的模型、实验表和笔记可以直接使用。

## 从四个实验开始

在封面上拖动墨点可以旋转视角。拉动温标，观察规则的区域如何碎裂。封面的起伏是 72 × 72 晶格的艺术投影，定量分析在下面的四个实验里。点击编号可直接到相应位置。

1. [自旋关联](https://aphysickui.github.io/IsingLab/#spin)　点左图任一格点，切到「平均响应」。试试低温、临界参照和高温。再剪掉一些边，观察长程关联如何改变。右图在浏览器里实际运行导出的模型权重。
2. [单桥实验](https://aphysickui.github.io/IsingLab/#bridge)　选 4×4 精确模式。把耦合从 1 调到 0，再调成 −1。另一侧的响应先消失再反向，左侧保持不变。换成 16×16 后，区内关联由图网络估计。
3. [关系反演](https://aphysickui.github.io/IsingLab/#network)　从 1,000 张快照、温度 4 开始，试着揭晓朋友关系。再换到 0.8，看看“所有人都一致”会让反演犯什么错。这里回放实际运行的种子 11，图结构来自真实俱乐部，快照是模拟的。
4. [研究档案](https://aphysickui.github.io/IsingLab/#archive)　查看相变、消融、跨维度和真实投票预测。页面中的误差与成功率来自已保存的实验表。

在自旋实验中点「导出 CSV」可以保存自己编辑的图。用 `python -m isinglab.exchange 文件名.csv` 即可在 Python 里重新计算并检查网页输出。

下载 [IsingLab.html](https://raw.githubusercontent.com/APhysickui/IsingLab/main/IsingLab.html) 后可离线使用，页面不收集或上传你的实验数据。

![自旋快照和模型的关联预测](docs/studio.png)

## 实验结果

| 问题 | 结果 | 限制 |
|---|---|---|
| 普通 GNN 能学到远端吗 | 新二维组合中，12 层 GNN 的 MAE 为 0.1195，加入标度关系与消息传递后为 0.0234 | 改进同时用到了全局距离、物理先验和局部结构 |
| 预测一张响应图能否更快 | 225 次大图查询，中位 1.99 ms，128 次随机簇测量为 6.98 ms，平均误差分别为 0.0212 和 0.0216 | 已加载模型的单线程计时。更多采样可达到更高精度 |
| 生成平衡样本能否更快 | 8×8 临界区，Wolff 约 13.16 万个有效能量样本/秒，神经并行四点提议约 3,143 个/秒 | 神经采样在本实验里没有速度优势 |
| 反演隐藏的边 | 50 张快照时，GNN 的平均精确率比 L1 伪似然高 0.069。5,000 张时低 0.012 | 相同训练集，五个种子。快照有时间相关性 |
| 社会数据能否应用 | 真实参议院留票补全，GNN 选边模型的准确率约 95.40%，逻辑回归 95.52% | 能看到同一议案的其他票，不能据此声称预测未来或证明因果 |

![在新图上比较响应图误差，以及单次 CPU 查询的成本](figures/03_transfer.png)

## 学习顺序

| 用时参考 | 动手内容 | 入口 |
|---|---|---|
| 15 分钟 | 四点方环、`index_add_`、手写循环 GNN、超出传播半径会怎样 | [笔记本 01](notebooks/01_first_gnn.ipynb) |
| 20 分钟 | 单桥公式、隐藏网络、留出法选边、穷举详细平衡 | [笔记本 02](notebooks/02_bridges_and_inference.ipynb) |
| 一次实验 | 修改温度、删边率或传播深度，观察模型失效 | [可运行命令与配置](docs/RUNNING.md) |
| 独立研究 | 对照物理公式、复现实验、检验结论 | [方法与结果索引](docs/PROTOCOL.md) |

## 本地开始

在项目根目录运行。若已有含 NumPy、SciPy、Pandas、Matplotlib、NetworkX 和 PyTorch 的环境，可以直接使用。新环境建议 Python 3.12。项目按源码目录使用，模型和数据保存在源码包外，使用可编辑安装可保留它们的相对路径。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python scripts/build_native.py
python -m unittest discover -s tests -v
```

编译器需要支持 C++17。基础模拟、前向预测、反演、教学代码都有 Python 路径。成套基准计时和完整复现需要编译原生采样器。Windows 训练节点仅依赖 PyTorch、NumPy、NetworkX 和标准库，不要求编译。

```bash
python -m isinglab simulate --L 4 --method exact
python -m isinglab predict --L 16 --T 2.25 --source 136 --model scale
python -m isinglab sample --L 4 --block 8 --autoregressive --samples 4096
python -m isinglab simulate --kind karate --T 4 --samples 1000 --thin 8 --out replays/club.npz
python -m isinglab infer replays/club.npz --T 4 --out replays/recovered.npz
python -m isinglab benchmark --config smoke
```

需要 Streamlit 窗口时，可选安装 `python -m pip install -e '.[studio]'` 并运行 `streamlit run app.py --server.address 127.0.0.1`。不需要服务器时直接使用上面的离线文件。

## 从空目录重做实验

```bash
python scripts/reproduce.py --profile smoke
python scripts/reproduce.py --profile research --workers 2
```

两个命令分别写入 `replays/smoke` 和 `replays/research`，不覆盖随附结果。第一条可快速检查流程，不能用来报告性能。第二条包含多种子训练、双链参考、额外高维扫描、独立验证集、临界长链复核、结果统计和网页重建，CPU 上需要较长时间。中断后在原命令末尾加 `--resume`。GPU、SSH、Colab 和独立复现注意事项见[运行说明](docs/RUNNING.md)。

## 方法与记录

[实验协议](docs/PROTOCOL.md)　/　[研究日志](docs/RESEARCH_LOG.md)　/　[公开数据来源](data/README.md)　/　[浏览器数值核对](artifacts/browser_parity.json)

## 目录速查

| 位置 | 内容 |
|---|---|
| [isinglab/](isinglab/) | 物理求解器、手写网络、神经 MH、反演、统计和科研绘图 |
| [configs/](configs/) | 快速实验、正式训练、独立确认、高维、长链和单桥实验参数 |
| [artifacts/](artifacts/) | 实测模型、曲线、参考图、置信区间和设备记录 |
| [figures/](figures/) | 10 组可缩放矢量图与 300 dpi PNG |
| [data/](data/) | 公开投票表、模拟训练数据和生成记录 |
| [tests/](tests/) | 物理、概率、数值、掩码泄漏与断点恢复测试 |
| [web/](web/) | 可读的浏览器引擎、界面与导出脚本输入 |

模型、图表和计时来自本次研究运行。其他平台可能因编译器、后端、随机数实现和硬件负载产生差异。引用数据时请区分真实拓扑、合成快照和真实投票。

[运行记录与环境](artifacts/statistics/run_record.json) · [跨设备逐列差异](artifacts/statistics/cpu_replay.csv) · [完整性校验](artifacts/audit.json) · [公开数据来源](data/README.md)

封面字标由 Libertinus Serif Display 和 Libertinus Serif Italic 字形排印，[字体授权说明](docs/Libertinus-OFL.txt)。网页动效和图形由项目代码生成。
