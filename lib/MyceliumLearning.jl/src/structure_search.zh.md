#implementation

> 一个适用于所有结构的搜索循环：移入移出方案、一次拟合与一个评分，输出最好的结构。贪婪或带束，拟合之前有廉价的筛查，结尾有重启。

> 来源：本仓库原创；束来自 `lib/Lenticulum.jl/examples/structure_clusters.jl`（[structure_clusters](../../Lenticulum.jl/examples/structure_clusters.md)），[[The Regulariser and the Loss]] §6；代码：`structure_search.jl`；测试：Lenticulum 的 `test/structure_search.jl`；测量：`bench/structure_search.jl`

## 各部分

```julia
search = structure_search(m -> [name => (() -> build_model(set)) for (name, set) in subset_moves(m.set, candidates)],
                          fit,                     # 候选 -> (拟合好的模型, 得分)
                          build_model(Symbol[]); key = m -> m.set, beam = 3, patience = 1)
```

驱动器不知道模型是什么。这让各搜索之间的差异都留在它之外：图如何构建或编辑、新部分如何热启动、如何拟合。它确实需要 `key`，因为多个移动可以通向同一结构，而同一结构的热启动争夺同一个位置。

- **移动。**对作为部件集合（比如边）的模型用 `subset_moves`：加、删、换。图的编辑用 `GraphBuilder(g)` 与 `transfer`（[[edits]]），参数用 `without_edge`（[[edge_diagnostics]]）。一个移动可以一次改多件事。
- **评分。**BIC，或更锐利的（[[structure_scores]]）。
- **筛查。**每个候选的一个廉价估计，只有全部移动与束中最好的 `keep` 个被拟合。`edge_gates`（[[edge_gates]]）的后验概率或 `edge_diagnostics` 的净值可用。加与删的估计必须在同一尺度上：一个总把删除排前面的估计没给加法留下空间，在下述基准里平均损失超过半个 nat。
- **重拟合。**拟合有多个最优。`refit` 从别处重新开始所选的结构；它不改变结构的选择。带 `refit_rounds = true` 时它对每轮的每个保留结构运行，所以会（S9，2026-12-25）。起因是 `structure_clusters.jl` 的束：它把结构 (3, 2) 停在糟糕的局部最优（BIC 1438 而非 1299）并继续到 (3, 3)。那次运行未带该选项重跑。它每轮花费 `beam` 乘起点数的拟合。

## 一个结构的多次估值

一个结构只被扩展一次，但可以在后面一轮被再次*拟合*，起点来自另一个父代、从而另一个热启动；算较好的那次。对不依赖起点的拟合，`repeat_fits = false` 省下这些。拟合出的结构若恰好是已被扩展的（一个消失的部件）则被丢弃。

## 束与交换

10 个候选列、60 个数据的线性回归，评分 BIC/2，枚举全部 1024 个结构作比较，每块 500 个随机问题（`bench/structure_search.jl`，2026-12-25）。*差距*：得分比最优差多少。

| | 独立列：找到率, 拟合数 | 相关列：找到率 | 差距 (nats) | 拟合数 |
|---|---|---|---|---|
| 贪婪，仅加 | 99.4 %, 36 | 75.4 % | 0.448 | 34 |
| 贪婪 | 99.6 %, 39 | 83.8 % | 0.258 | 38 |
| 贪婪，筛查到 3 | 99.6 %, 14 | 83.2 % | 0.274 | 14 |
| 贪婪带交换 | 99.6 %, 68 | 87.0 % | 0.214 | 63 |
| 束 3 | 99.6 %, 80 | 94.6 % | 0.057 | 76 |
| 束 3, patience 1 | 100 %, 99 | 97.8 % | 0.030 | 97 |
| 束 3 带交换 | 99.6 %, 127 | 96.0 % | 0.046 | 119 |

相关列下，相近拟合数时束比交换找到的更多。这里的筛查近乎精确，隐变量情形不会如此。*找到*指最优得分，非真结构。

## 限制

- 没有保证：搜索是局部的，其好坏取决于拟合。`structure_clusters.md` 中起决定作用的是热启动而非移动。
- 多个得分中最好的那个向下有偏：比较的结构越多，越可能有一个凭运气显得好。用搜索没见过的数据评判结果。
- Mycelium 聚类节点的合并不是现成的移动。它们改变的是近似而非模型，所以其自由能与带参数惩罚的不在一个尺度上。
- `map = OhMyThreads.tmap` 并行跑一轮的拟合；未测量，且拟合不得共享状态（随机数发生器、存储）。
