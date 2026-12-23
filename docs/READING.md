# 先读哪个 GitHub 仓库

如果只想读三个，按 **手写网络 → 传统模拟 → 物理推断** 的顺序，选下面的第 1、4、5 个。先用本项目的 [四点方环笔记](../notebooks/01_first_gnn.ipynb) 写出最小例子，再对照原项目。链接于 2026-12-23 核对过，未逐个安装这些外部仓库。

| 顺序 | 仓库 | 建议读法 | 在 IsingLab 里对应什么 |
|---|---|---|---|
| 1 | [HAYDARKILIC/graph_neural_networks](https://github.com/HAYDARKILIC/graph_neural_networks) | 从手写邻居聚合开始，跟踪节点和边的张量维度 | [模型定义](../isinglab/models.py) 中的 `reduce_sum` |
| 2 | [pyg-team/pytorch_geometric](https://github.com/pyg-team/pytorch_geometric) | 认识 MessagePassing、批处理、图数据接口 | 将无向边展开成两个方向，核对哪一端负责聚合 |
| 3 | [datawhalechina/team-learning-nlp](https://github.com/datawhalechina/team-learning-nlp/tree/master/GNN) | 选读中文图网络教程，补充消息函数、聚合函数与更新函数 | 对照第一本笔记的 `TinySpinNet` |
| 4 | [julian-urban/ising](https://github.com/julian-urban/ising) | 看单点更新与簇更新有什么差异 | [Python 采样器](../isinglab/physics.py) 和 [加速器](../isinglab/native.cpp) |
| 5 | [jkuck/BPNN](https://github.com/jkuck/BPNN) | 找到原始 Ising 实验，区分配分函数估计和节点边缘推断 | 阅读神经 BP 的腔场更新与反向边排除 |
| 6 | [wdphy16/stat-mech-van](https://github.com/wdphy16/stat-mech-van) | 看自回归分解、变分分布、对数密度 | [提议与接受率](../isinglab/proposals.py) 如何分别计算新旧构型的概率 |
| 7 | [lanl-ansi/GraphicalModelLearning.jl](https://github.com/lanl-ansi/GraphicalModelLearning.jl) | 阅读图结构学习的经典方法。Julia 代码只用于参考 | [反演](../isinglab/inverse.py) 的对称伪似然和候选边图 |
| 8 | [networkx/networkx](https://github.com/networkx/networkx) | 用 `karate_club_graph`、`bridges`、连通分量给模型做独立检查 | [单桥求解](../isinglab/bridges.py) 和 [真实拓扑实验](../isinglab/blind.py) |

## 带着问题读原论文

1. **局部作用为什么出现长程关联？** [Yang 的自发磁化公式](https://doi.org/10.1103/PhysRev.85.808) 和 [平面临界 Ising 自旋关联](https://arxiv.org/abs/1202.2838) 给出标度模型的两个极限。对稀释图的有效温度和有限距离插值是这里的经验设计。
2. **为什么簇更新仍是强对照？** [Wolff 1989](https://doi.org/10.1103/PhysRevLett.62.361) 给出单簇更新。做基准时把一个簇和一次全扫描分开记录。
3. **能不能让物理算法自己学修正？** [Neural Enhanced Belief Propagation on Factor Graphs](https://proceedings.mlr.press/v130/garcia-satorras21a.html) 提供重要先例。本项目的实现只修正腔场与读出尺度，任务、训练集和模型结构各有差异。
4. **神经网络如何生成平衡样本？** [变分自回归网络](https://doi.org/10.1103/PhysRevLett.122.080602) 与 [神经簇提议的无偏更新](https://doi.org/10.1103/PhysRevResearch.3.L042024) 解决相邻但不同的问题。区分变分近似偏差、MH 校正和有限链混合。
5. **推断网络的最佳温度在哪里？** [Inferring couplings in networks across order-disorder phase transitions](https://doi.org/10.1103/PhysRevResearch.4.023240) 是重点阅读材料。本项目额外测量相同图上的远端响应、混合困难和边恢复分数，把样本预算纳入比较。
6. **社会数据可以得出什么结论？** [美国最高法院的统计物理建模](https://arxiv.org/abs/1306.5004) 是相关先例。本项目使用 [Voteview 的参议院记录](https://voteview.com/articles/data_help_votes)，研究留票补全，群体与任务都不同。

## 和另外两个想法的关系

**紧束缚模型**也适合图表示。格点可带轨道自由度，边可以承载跃迁矩阵。一个自然的下一步是预测小型图的局域态密度并以精确对角化验算，尤其要检查哈密顿量的厄米性。材料学实现可看 [DeepH-pack](https://github.com/mzjb/DeepH-pack)，它从电子结构计算中学习哈密顿矩阵。

**德州扑克**可以把信息集、动作和公共状态组织成图，GNN 负责共享表示。隐藏信息、混合策略和反事实价值仍需显式的博弈求解设置。[Deep CFR](https://proceedings.mlr.press/v97/brown19b.html) 是适合比较的原始论文。图表示本身不提供纳什均衡的闭式解。本项目选择 Ising，是因为它有可枚举的小系统、严格对称性和可直接放进网页的单桥公式。
