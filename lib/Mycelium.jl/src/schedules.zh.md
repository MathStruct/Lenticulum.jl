#implementation

> 信念消息调度及其图约束；实现调度的参数导数单独定义。

> 来源：代码：`schedules.jl`
>
> 理论（CT-ML wiki）：[Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens)

实现：调度类型及其从图结构的生成。纯组合——本文件计算*哪些*消息按
*什么*次序、别无其他。理论：[[Schedules]]。

## 两个原子任务

边 $e$ 上的 `:to_factor`（合法当且仅当边吸收）与 $e$ 上的
`:to_variable`（合法当且仅当它发射）。`islegal(g, task)` 是谓词；每个生成器在其上过滤。

## 生成器

| 生成器 | 前提 | 产出 |
|---|---|---|
| `flooding_schedule` | 无 | 全部合法任务、双缓冲 |
| `tree_schedule` | `istree` | 向内（反向 BFS）+ 向外（BFS） |
| `forward_backward_schedule` | `isdag` 或 `istree` | DAG 的拓扑扫；否则树的向内/向外扫 |
| `spanning_tree_schedule` | 无 | 森林外的消息，然后原地执行一个或多个森林的向内/向外扫（BFS 或加权 Kruskal） |
| `AndersonSchedule(inner; m)` | 静态的 `inner` | `inner` 的轮、带最近 $m + 1$ 轮的 Anderson 混合（`anderson.md`） |

`flooding_schedule(g; scheduler)` 与
`FloodingSchedule(tasks; scheduler)` 默认
`OhMyThreads.SerialScheduler()`。线程化调度器决定同一任务列表如何在默认池上接受探询。状态回退与有序提交见 `passing.md` 的
"Threaded flooding (Q10a)"。

`tree_schedule` 以叶为根，用 BFS 记录每条边的哪个端点是*子*，然后按反向 BFS
次序发送子→父消息，按 BFS 次序发送父→子。这种次序使每条消息都能恰好一次从已经确定的输入计算出来。

## 历史梯度限制（2026-10-26；下面取代）

调度文档字符串描述的是计划中的余切传递过程，而不是已实现的过程。图构造只接受
`DiagonalCoupling()`；其他注解抛 `ArgumentError`（Mycelium 的
`LP-011 graph construction guards` 测试集）。这些守卫不改变调度和消息执行；见 [[graph]] 与 [[statistical_game]]。

## 实现困难

### 1. 修剪——测试找到的缺陷

第一版发送全部 $2|E|$ 个树任务，并在损失节点抛出 `PolarityError`：
`Absorbing` 边不能带因子 → 变量消息。现在生成器会过滤，并由
`TreeSchedule.pruned` 统计被丢弃的任务。

关键在于是浮出该计数，而不是吞掉它。`pruned > 0` 是*正常的*——它意味着图的一部分是显式而非隐式，且损失因子就信念而言确实对其输入无话可说。但它也恰是**接错线**的图的样子（隐式因子意外给了单向边），没有该数字时两者无法区分。

在监督测试图中，12 条消息中有 4 条被修剪：两条 `Emitting` 数据边与两条
`Absorbing` 损失边各丢一个方向。

### 2. `forward_backward_schedule` 的 DAG 反向表为空

`isdag` 排除任何带双向边的图，而反向扫只覆盖双向边。因此 DAG 分支总返回
`backward = []`。

这是**正确的**，也最明确地划清了 Lux/Lenticulum 边界：严格单向的 DAG 没有反向*信念*流，只有余切流。但这确实意味着 DAG 分支不能使用那个字段。单独的树回退包装 `tree_schedule(g).inward` 与 `.outward`，因此双向树可以有非空反向表。之前笔记声称它在每个可达情形都为空，这一说法已过期；
`forward_backward_schedule` 显式包含该回退。

### 3. 残差调度：优先队列（I4）

`passing.jl` 提交残差最大的任务，平局时按最旧消息（然后按任务次序）决胜，并在残差为零时提前停止。一轮至多提交 `min(maxtasks, length(all_tasks(g)))` 个任务。I4
（2026-11-20）之前，它每次提交前探询每个合法任务，导致每完整轮的消息求值呈二次增长。新队列每任务探询一次。每次提交后只探询受影响的任务。I31 可以把这些键带进下一轮，并产生相同的提交（[[passing]]、"The residual schedule's
queue"）。不支持的距离会返回 `Inf`，这会阻止给出数值收敛证明。探询状态更新会被丢弃；因子必须使用函数式状态。

### 4. 树的扎根是任意的且要紧

`tree_schedule` 扎在 `first(leaves(g))`。监督图上那是 `DataFactor`，它不能吸收——因此整个朝它进行的向内扫都是浪费，有用的消息全发生在向外扫或远端。

扎在**汇**（损失）更好：信息会向消费它的东西向内流。没有实现原则性规则，`leaves` 按节点编号次序返回节点，因此实际选择就是"先声明的那个"。
`root = :loss` 关键字受到支持，但调用点没有文档，选择良好默认根仍是开放问题。

### 5. `tasks(::TreeSchedule)` 每轮分配一个 `vcat`

`sweep!` 调用 `tasks(sched)`，而后者对 `TreeSchedule` 与
`ForwardBackwardSchedule` 每次构建一个新的拼接向量。修复很直接（迭代两个向量），这里记录它是因为它位于内循环中。

相关：[[Schedules]]、[[passing]]、[[graph]]

## LP-011 实现（2026-10-27）

静态顺序/树/前后向调度可被参数梯度驱动重放，并支持混合边界切割。
Flooding/残差的重放目前会抛出异常，而不是改变其更新语义。普通调度不变；认为非默认注解会在构造时失败的旧说法已成为历史。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、代价与不支持的组合在
[[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。


## 批 C 调度导数（2026-10-28）

[[gradient_couplings]] 现在以不可变的轮快照重放 flooding，并以记录的提交任务选择重放残差调度。阻尼在每个重放的出向更新内。残差导数是分片定义的：其选中的序列与停止决定固定。[[graph_adjoint]] 的隐式伴随只用这些调度查找并验证 BP 不动点。测试：`test/graph_adjoint.jl`、
`test/graph_adjoint_devices.jl`。

最终 API 构建暴露了一个位置错误的文档字符串：`tree_schedule` 的帮助文本块在
`_resolve_tree_root` 之前，因此 Documenter 把它附着到那个内部辅助器，且无法解析对公共生成器的引用。该块现在位于 `tree_schedule` 自己之前。这修正了文档/API 渲染，且不改变两个函数体。

`ResidualSchedule` 拒绝 `maxtasks < 1`（LP-019 项 9）：无任务的轮不计算消息，残差为 0，`propagate!` 将其读作收敛，于是一元 `DataFactor` 图带着收敛报告返回 `TrivialBelief()`。

`ResidualSchedule(; reuse = true)` 在可重复图上跨轮携带残差键（I31）。与 `AndersonSchedule` 一样，它把每个存储区的内存放在 `WeakKeyDict`
中。其快照持有图、消息引用、pin 值、参数与状态树、及残差设置。失效与
`reuse = false` 的比较见
[[passing#Keeping the heap between sweeps (I31, 2026-11-23)]]。

## 分量扫（2026-11-02）

`tree_schedule` 的广度优先向内/向外构造现在是 `_tree_sweeps(g, root)`，它覆盖含 `root` 的分量；`tree_schedule` 检查整个图是树并调用它。
`plate_schedule(g)`（`plates.jl`）逐分量调用它。

## 混合调度（2026-11-03）

`hybrid_schedule(g)`（[[L-SPEC-007 Hybrid Schedules]]）：信念传播聚类（图去掉其 `MeanField()` 节点的分量、由 `_cluster` 找）各得
`_tree_sweeps(g, root; skip)` 的向内与向外扫——它现在可以跳过因子节点；一轮先运行每个聚类，然后运行每个平均场节点的合法消息，各跟随其目标的聚类。
`_hybrid_tasks` 为一组变量构建它，因此 `plate_schedule(g)` 可为副本 1 的分量构建它。`HybridSchedule` 如 `SequentialSchedule` 一样扫；它唯一的区别是
`propagate!` 的默认收敛判据（`_default_criterion`）。

每轮开头重复每个聚类的扫描，每轮因此多花一遍，但保持调度无状态：新存储区上的第一遍从聚类自己的因子出发，后面的遍对已收敛的部分不改变任何东西。

## 生成树调度（2026-11-09）

`spanning_tree_schedule(g; root)` 是除 flooding 外第一个适用于环状图的静态调度。它从根（以及其他每个分量的一个节点；`_tree_sweeps` 已忽略闭环的边，因为其远端已被访问过）取得 `_tree_sweeps`，先放入被略去边的消息，然后放入每个分量的向内扫，再放入每个向外扫，最后返回一个 `SequentialSchedule`。树上它是
`tree_schedule` 的列表（已测），但 `propagate!` 会迭代它而非一轮后停止，因为它不是 `TreeSchedule`。

为什么：在电阻分压器（六条边的一个环）上，flooding 轮的每个慢特征值的模均为
$\rho$，一条消息需要六轮绕环一周；一轮绕环一遍的原地次序每轮以相同的 18 次求值按 $\rho^6$ 收敛。在 `bench/bp_schedules.jl` 中测量（库笔记：Composing
Optimisers §4.2）：在四种电阻设置中，达到 $10^{-10}$ 误差所用的消息求值是 flooding 的 0.17 到 0.18 倍；在测试的分压器上，`infer!` 带 `tol = 1e-11` 时为 82 轮，对
flooding 的 463 轮（`test/runtests.jl`、"a spanning-tree schedule"，其中断言轮数少于四分之一且边际相同）。

它做不到什么：
- **无保证。**环状 BP 仍是环状的；不动点是 flooding 的，而它在 flooding
  不收敛处是否收敛尚未测量。
- **树选择与交替树**由 I3 添加（2026-11-18），见下文。默认仍是一个广度优先树。
- **平均场节点不分开**：其消息如其他一样被调度。那些图的调度是
  `hybrid_schedule`。
- **盘**：`plate_schedule` 不建在其上。


## 树的选择与交替树（2026-11-18）

启发式是把强耦合放进树内，使向内/向外扫在回到较弱的非树连接之前跨分量传播这些依赖。这是启发式，不是关于收敛速度最优性的主张。最大权森林最大化其边权之和；它不最小化 BP 轮的谱半径。对于这里测量的 Gaussian 约束，提议的权是耦合精度 `1/q`；`q` 表示相反的偏好，作为对照纳入。

基于树的重参数化（Wainwright、Jaakkola & Willsky、2003、
`docs/src/refs.bib`、`wainwright2003trp`）把树更新看作重组同一分布的局部因子并经选中的树精确传播信息。这里的实现只在静态树次序中组合普通 BP
消息更新。它不引入树出现概率、分数计数数或树重加权目标。

`_spanning_forests` 返回结构性边掩码，并独立于消息合法性。树 1 是无权的原始广度优先森林；否则，Kruskal 使用带路径压缩的并查集选择最大权森林。边继承其因子的权。等权时优先选择索引较小的边。后面的森林按此前使用次数从少到多、权从大到小、索引从小到大排列边。`:cover` 添加森林，直到每条边都被覆盖：每个 Kruskal 次序中第一条未用的边连接不同的单元素集合并被接受，因此保证进展。无环图上，第一个森林已覆盖每条边。

每个森林先以解析后的 `root` 扎根，再以最低索引的未见变量扎根，最后以其他分量中最低索引的未见因子扎根。`_tree_sweeps` 接受 `edge_in` 谓词；其默认值使树、盘子与混合调用者不变。返回的顺序任务列表以每个森林外的合法任务开始，接着是每个森林全部分量的向内任务，然后是其向外任务。共享任务在每个森林中出现一次。现有的
`sweep!` 仍对全部求值取最大值；后来的小更新不能掩盖早先的大残差。K 棵树约需 K 个树扫；更少的轮不必意味着更少的消息求值或更短的墙钟时间。

**测量**（`julia --project=bench bench/bp_trees.jl`、2026-11-18；输出在
`~/.cache/lenticulum/i3/bp_trees.out`）。10 × 10 Gaussian 网格，先验方差
为 100，每个网格约束带自己的噪声 `q`：各向同性 `q = 1`；"horizontal" 水平边 `q = 0.01`，垂直边为 1；"vertical" 为其转置；"random"
为 `log10 q ~ U[-2, 1]`（种子 20261118）。`infer!` 到残差 `1e-11`，至多 20 000 轮。消息求值 = 轮 × 调度的任务数（同时属于两棵树的任务计两次）；"precision" 是 `weights = 1/q`（先验权 1），"q" 是最小权对照
`weights = q`，"2" 是 `ntrees = 2`。这些网格上 `ntrees = 2` 已覆盖每条边，因此 `:cover` 给出相同的行。

| message evaluations (sweeps) | isotropic | horizontal | vertical | random |
|---|---:|---:|---:|---:|
| flooding | 6 472 200 (7 035) | > 18.4 M (not conv.) | > 18.4 M (not conv.) | > 18.4 M (not conv.) |
| BFS | 1 017 520 (1 106) | 5 882 480 (6 394) | 2 186 840 (2 377) | 4 063 640 (4 417) |
| precision | = BFS | 2 139 000 (2 325) | = BFS | 2 369 920 (2 576) |
| q (control) | = BFS | = BFS | 6 376 520 (6 931) | 5 761 960 (6 263) |
| BFS, 2 trees | 1 631 216 (1 076) | 10 980 388 (7 243) | 2 994 100 (1 975) | 5 289 324 (3 489) |
| precision, 2 trees | = BFS, 2 trees | 2 862 208 (1 888) | = BFS, 2 trees | 3 191 180 (2 105) |
| flooding + A(3) | 686 320 (746) | 4 278 000 (4 650) | 6 060 960 (6 588) | 2 150 040 (2 337) |
| BFS + A(3) | 107 640 (117) | 792 120 (861) | 161 920 (176) | 196 880 (214) |
| precision + A(3) | = BFS + A(3) | **147 200 (160)** | = BFS + A(3) | **67 160 (73)** |
| q + A(3) | = BFS + A(3) | = BFS + A(3) | 1 128 840 (1 227) | 327 520 (356) |
| precision, 2 trees + A(3) | 213 756 (141) | 191 016 (126) | 174 340 (115) | 86 412 (57) |

每个收敛运行对稠密求解的最大均值误差低于 `6e-10`。"= BFS" 行表示同一个森林，而不是计数上的巧合：等权（各向同性）时，Kruskal 的最低索引平局判定在这个网格选择广度优先树；垂直网格上，角根的 BFS 树已持有每条强（垂直）边，因此它是最大权树（通过比较 `_spanning_forests` 掩码检查，2026-11-18）。水平网格上
BFS 持有弱方向（树权 10 180 对最大 18 199），其消息求值是精度树的 2.8 倍（普通）和
5.4 倍（带 Anderson）；最小权对照从未优于 BFS。

因此：**按耦合强度给树加权**（在 BFS 选得差的地方，所需求值的缩小倍数为 1.7–5.4，这里从不更差）；**交替树并不划算**：它们至多减少 20 % 的轮数（在水平网格上与 BFS 合用时反而增加轮数），但每轮所需求值是一棵树的 1.65 倍，因此在每种设置下，无论带还是不带
Anderson，按求值计它们都输给一棵树。20 × 20 随机网格曾经启动后又停止（flooding 单独 20 000 轮需要
250 s），因此未测量。墙钟时间虽在输出文件中，但测量时旁边还运行着测试套件，所以这里不记录。

验证：`test/runtests.jl`（"weighted and alternating spanning forests"）检查中继图、权与其错误、扎根、非连通分量、覆盖与任务数。
`lib/Lenticulum.jl/test/i3_spanning_trees.jl` 检查随机 Gaussian 树上的一轮（精确均值与协方差）、非树约束不携带信息的环状图上加权树的一轮（精确；加权树的次序被换成 BFS 次序时该测试失败）、及带每个选项与 Anderson
的对角占优环状图上的 `infer!`（精确均值）。

困难：连通性必须在合法任务修剪前对结构跟踪（从幸存消息重建的森林会丢失任务都非法的边）。权排序直接比较而不是取负，因此无符号权保持降序。

默认权（I25）：Mycelium 不知道因子的耦合强度；Lenticulum 的
`coupling_weights(g, ps)` 为其线性 Gaussian 因子计算一个（`lib/Lenticulum.jl/src/coupling.md`）。其局限是：推断中树不自适应；没有树出现概率或树重加权目标（不动点是普通 BP 的；TRP 仅作为动机引用，没有使用任何定理）；没有收敛保证；盘子和平均场节点与前面相同（`plate_schedule`、
`hybrid_schedule` 不接受权）。未测量：BP 振荡的图、非 Gaussian 图。

两个树调度构造器对空图返回空任务列表，包括提供根时。

残差快照持有三个可变边缓冲的浅拷贝。存储区保留其行布局。
