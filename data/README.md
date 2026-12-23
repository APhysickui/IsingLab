# 数据来源

## 公开投票

- [Voteview 第 117 届参议院个人投票 CSV](https://voteview.com/static/data/out/votes/S117_votes.csv) 对应 `S117_votes.csv`，共 95,238 行个人记录。
- [Voteview 表决日期与议案 CSV](https://voteview.com/static/data/out/rollcalls/S117_rollcalls.csv) 对应 `S117_rollcalls.csv`，共 949 次表决。
- [字段编码](https://voteview.com/articles/data_help_votes)。只使用明确的赞成 1 和反对 6。此版含代码 9 的 3,610 条、代码 7 的 5 条，均记为缺失。
- 本地快照于 2026-12-23 下载，覆盖 2021-01-06 至 2022-12-22。文件 SHA-256 和实际切分保存在 [votes.json](../artifacts/social/votes.json)。
- 数据所有权及引用方式遵循 Voteview 的说明。再发布前请核对数据源当前的使用条件。生成的展示不包含个人姓名、党派标签或因果关系推断。

## 空手道俱乐部

由 [NetworkX 的 karate_club_graph](https://networkx.org/documentation/stable/reference/generated/networkx.generators.social.karate_club_graph.html) 提供固定拓扑，原始研究为 W. W. Zachary, *An Information Flow Model for Conflict and Fission in Small Groups* (1977)。实验忽略原图边上的权重和俱乐部标签，全部连接取单位耦合。34 个成员和 78 条边来自实际网络，所有自旋快照都由本项目模拟。

## 合成数据

`base`、`three`、`inverse` 三组 NPZ 分别由 `isinglab.data`、`isinglab.data --three`、`isinglab.invdata` 生成。存档中的时间戳是生成时刻，不是观测日期。运行复现脚本无需下载训练数据。

- 前向数据按尺寸打包。`edges` 是唯一无向边，`K` 是耦合除以温度，断键置零。`obs[:,0]` 对应一个固定点，`target[:,0]` 是 FK 估计。其余槽位为遮挡任务。
- 反演训练数据的 `X` 是快照统计量，`Y` 是有效耦合真值。独立测试快照存放在 `artifacts/inverse_data`，推断只读自旋列，真实边用于评分。
- `artifacts/reference` 和 `artifacts/confirm_ref` 含两个独立随机簇估计、首次分歧、最终样本数和距离。完整参考结果可从指定种子再生成。
