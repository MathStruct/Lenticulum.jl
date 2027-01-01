#implementation

> 信念消息调度及其图约束；实现调度的参数导数单独定义。

> 来源：代码：`schedules.jl`
>
> 理论（CT-ML wiki）：[Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens)

实现：调度类型及其从图结构的生成。纯组合——本文件计算*哪些*消息按
*什么*次序、别无其他。理论：[[Schedules]]。

## 两个原子任务

边 $e$ 上的 `:to_factor`（合法当且仅当边吸收）与 $e$ 上的
`:to_variable`（合法当且仅当它发射）。`islegal(g, task)` 是谓词；每个
生成器在其上过滤。

## 生成器

| generator | requires | produces |
|---|---|---|
| `flooding_schedule` | 无 | 全部合法任务、双缓冲 |
| `tree_schedule` | `istree` | 向内（反向 BFS）+ 向外（BFS） |
| `forward_backward_schedule` | `isdag` 或 `istree` | DAG 的拓扑扫；否则树的向内/向外扫 |
| `spanning_tree_schedule` | 无 | 非林消息、然后一个或多个林的向内/向外扫原地（BFS 或加权 Kruskal） |
| `AndersonSchedule(inner; m)` | 静态的 `inner` | `inner` 的轮、带最近 $m + 1$ 轮的 Anderson 混合（`anderson.md`） |

`flooding_schedule(g; scheduler)` 与
`FloodingSchedule(tasks; scheduler)` 默认
`OhMyThreads.SerialScheduler()`。线程化调度器选择同一
任务列表在默认池上如何探询。状态回退与有序提交见 `passing.md` 的
"Threaded flooding (Q10a)"。

`tree_schedule` 以叶为根、BFS 记录每条边的哪个端点是*子*、然后按反向 BFS
次序发子→父消息、按 BFS 次序发父→子。那个排序使每条消息恰从已定输入计
算一次。

## 历史梯度限制（2026-10-26；下面取代）

调度 docstring 描述的是计划中的余切 pass、非已实现的。图构造只接受
`DiagonalCoupling()`；其他注解抛 `ArgumentError`（Mycelium 的
`LP-011 graph construction guards` testset）。这些守卫不改调度与消息执
行；见 [[graph]] 与 [[statistical_game]]。

## 实现困难

### 1. 修剪——测试找到的缺陷

第一版发全部 $2|E|$ 个树任务、在损失节点抛 `PolarityError`：
`Absorbing` 边不能带因子 → 变量消息。现在生成器过滤、
`TreeSchedule.pruned` 计数被丢的。

浮出计数而非吞掉它是关键。`pruned > 0` 是*正常的*——它意味着图的一部分
是显式而非隐式、损失因子在信念上确实对它的输入无话可说。但它也恰是**接错
线**的图的样子（隐式因子意外给了单向边）、没有数字两者不可分辨。

监督测试图中、12 条消息的 4 条被修剪：两条 `Emitting` 数据边与两条
`Absorbing` 损失边各丢一个方向。

### 2. `forward_backward_schedule` 的 DAG 反向表为空

`isdag` 排除任何带双向边的图、而反向扫只覆盖双向边。所以 DAG 分支总返回
`backward = []`。

那是**对的**、且是 Lux/Lenticulum 边界的最尖锐陈述：严格单向的 DAG 没有
反向*信念*流、只有余切流。但它确实意味着 DAG 分支不能用那个字段。单独
的树回退包装 `tree_schedule(g).inward` 与 `.outward`、所以双向树可以有非
空反向表。之前笔记说它在每个可达情形为空是过期的；
`forward_backward_schedule` 显式含该回退。

### 3. 残差调度：优先队列（I4）

`passing.jl` 提交最大残差、平局按最旧消息（然后任务次序）、零残差处提
前停。一轮至多提交 `min(maxtasks, length(all_tasks(g)))` 个任务。I4
（2026-11-20）之前它每次提交前探询每个合法任务、每完整轮消息求值是二次
的。新队列每任务探询一次。每次提交后只探询受影响的任务。I31 可以把这些
键带进下一轮、提交相同（[[passing]]、"The residual schedule's
queue"）。不支持的距离返回 `Inf` 阻止数值收敛证明。探询状态更新被丢
弃；因子必须用功能式状态。

### 4. 树的扎根是任意的且要紧

`tree_schedule` 扎在 `first(leaves(g))`。监督图上那是 `DataFactor`、它
不能吸收——所以整个朝它的向内扫是浪费、有用的消息全发生在向外扫或远
端。

扎在**汇**（损失）更好：信息会向消费它的东西向内流。没有实现的原则性
规则、`leaves` 按 id 次序返回节点、所以选择实际是"先声明的那个"。
`root = :loss` 关键字被支持但调用点未记录、选好默认根是开放问题。

### 5. `tasks(::TreeSchedule)` 每轮分配一个 `vcat`

`sweep!` 调 `tasks(sched)`、它对 `TreeSchedule` 与
`ForwardBackwardSchedule` 每次建一个新的拼接向量。修起来平凡（迭代两个
向量）、记录因为它在内循环里。

相关：[[Schedules]]、[[passing]]、[[graph]]

## LP-011 实现（2026-10-27）

静态顺序/树/前后向调度可被参数梯度驱动重放、带混合边界切割。
Flooding/残差的重放目前抛出而非改其更新语义。普通调度不变；非默认注解在
构造处失败的旧陈述是历史。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、代价与不支持的组合在
[[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。


## 批 C 调度导数（2026-10-28）

[[gradient_couplings]] 现在以不可变的轮快照重放 flooding、以记录的提交任
务选择重放残差调度。阻尼在每个重放的出向更新内。残差导数是分片定义的：
其选中的序列与停止决定固定。[[graph_adjoint]] 的隐式伴随只用这些调度找
并验证 BP 不动点。测试：`test/graph_adjoint.jl`、
`test/graph_adjoint_devices.jl`。

最终 API 构建暴露了一个错位的 docstring：`tree_schedule` 帮助块在
`_resolve_tree_root` 之前、所以 Documenter 把它附着到那个内部辅助器、且
解析不了对公共生成器的引用。块现在在 `tree_schedule` 自己之前。这修正
帮助/API 渲染而不改两个函数体。

`ResidualSchedule` 拒绝 `maxtasks < 1`（LP-019 项 9）：无任务的轮不计算
消息、残差为 0、`propagate!` 读作收敛、于是一元 `DataFactor` 图带着收
敛报告返回 `TrivialBelief()`。

`ResidualSchedule(; reuse = true)` 在可重复图上把残差键在轮间携带
（I31）。如 `AndersonSchedule`、它把每 store 的内存放在 `WeakKeyDict`
中。其快照持有图、消息引用、pin 值、参数与状态树、及残差设置。失效与
`reuse = false` 的比较见
[[passing#Keeping the heap between sweeps (I31, 2026-11-23)]]。

## 分量扫（2026-11-02）

`tree_schedule` 的广度优先向内/向外构造现在是 `_tree_sweeps(g, root)`、
它覆盖含 `root` 的分量；`tree_schedule` 检查整个图是树并调它。
`plate_schedule(g)`（`plates.jl`）逐分量调它。

## 混合调度（2026-11-03）

`hybrid_schedule(g)`（[[L-SPEC-007 Hybrid Schedules]]）：信念传播聚类
（图去掉其 `MeanField()` 节点的分量、由 `_cluster` 找）各得
`_tree_sweeps(g, root; skip)` 的向内与向外扫——它现在可以跳过因子节点；
一轮跑每个聚类、然后每个平均场节点的合法消息、各跟其目标的聚类。
`_hybrid_tasks` 为一组变量建它、所以 `plate_schedule(g)` 可为副本 1 的分
量建它。`HybridSchedule` 如 `SequentialSchedule` 一样扫；它唯一的区别是
`propagate!` 的默认收敛判据（`_default_criterion`）。

每轮开头重复每个聚类的扫花每轮一遍但保持调度无状态：新 store 上的第一
遍是从聚类自己的因子出发的起点、后面的对已收敛的不改变什么。

## 生成树调度（2026-11-09）

`spanning_tree_schedule(g; root)` 是 flooding 之外第一个环状图的静态调度。
它从根（及其他每个分量的一个节点；`_tree_sweeps` 已忽略闭环的边、因为其
远端已被见过）取 `_tree_sweeps`、先放被略去的边的消息、然后每个分量的向
内扫、然后每个向外扫、返回一个 `SequentialSchedule`。树上它是
`tree_schedule` 的列表（已测）、但 `propagate!` 迭代它而非一轮后停、因
为它不是 `TreeSchedule`。

为什么：电阻分压器（六条边的一个环）上 flooding 轮的每个慢特征值模
$\rho$、一条消息要六轮绕环一周；一轮绕环一遍的原地次序以相同 18 次求值
每轮按 $\rho^6$ 收敛。在 `bench/bp_schedules.jl` 中测（vault：Composing
Optimisers §4.2）：四个电阻设置中误差到 $10^{-10}$ 用 flooding 消息求值
的 0.17 到 0.18；测试的分压器上 `infer!` 带 `tol = 1e-11`、82 轮对
flooding 的 463（`test/runtests.jl`、"a spanning-tree schedule"、断言少
于四分之一与相同边际）。

它做不到什么：
- **无保证。**环状 BP 仍是环状的；不动点是 flooding 的、它在 flooding
  不收敛处是否收敛未测。
- **树选择与交替树**由 I3 加（2026-11-18）、下面描述。默认仍是一个广度
  优先树。
- **平均场节点不分开**：其消息如其他一样被调度。那些图的调度是
  `hybrid_schedule`。
- **盘**：`plate_schedule` 不建在其上。


## 树的选择与交替树（2026-11-18）

启发式是把强耦合放进树内、使向内/向外扫在回到较弱的非树连接之前跨分量
传播那些依赖。这是启发式、非收敛速度的最优性主张。最大权森林最大化其边
权之和；它不最小化 BP 轮的谱半径。对这里测量的 Gaussian 约束、提议的权
是耦合精度 `1/q`；`q` 是相反的偏好、作为对照纳入。

基于树的重参数化（Wainwright、Jaakkola & Willsky、2003、
`docs/src/refs.bib`、`wainwright2003trp`）把树更新看作重组同一分布的局
部因子并经选中的树精确传播信息。这里的实现只在静态树次序中组合普通 BP
消息更新。它不引入树出现概率、分数计数、或树重加权目标。

`_spanning_forests` 返回结构性边掩码、独立于消息合法性。树 1 是无权的原
始广度优先森林；否则带路径压缩 union-find 的 Kruskal 选最大权森林。边继
承其因子的权。等权偏较低边索引。后面的森林按早先使用数递增、权递减、然
后索引递增排边。`:cover` 加森林直到每条边被覆盖：每个 Kruskal 次序中第
一条未用的边连接不同的单例集并被接受、所以保证进展。无环图上第一个森林
已覆盖每条边。

每个森林以解析的 `root` 扎根、然后最低索引未见变量、然后其他分量中最低
索引未见因子。`_tree_sweeps` 接受 `edge_in` 谓词；其默认使树、盘、与混
合调用者不变。返回的顺序任务列表以每个森林外的合法任务开始、跟每个森林
全部分量的向内任务、然后其向外任务。共享任务每森林出现一次。既有的
`sweep!` 对全部求值取最大不变；后来的小更新不能藏起早先的大残差。K 棵
树花约 K 个树扫；更少的轮不必意味着更少的消息求值或更少的墙时间。

**测量**（`julia --project=bench bench/bp_trees.jl`、2026-11-18；输出在
`~/.cache/lenticulum/i3/bp_trees.out`）。10 × 10 Gaussian 网格、先验方差
100、每个网格约束带自己的噪声 `q`：各向同性 `q = 1`；"horizontal" 水平
边 `q = 0.01` 垂直 1；"vertical" 其转置；"random"
`log10 q ~ U[-2, 1]`（种子 20261118）。`infer!` 到残差 `1e-11`、
至多 20 000 轮。消息求值 = 轮 × 调度的任务数（两个树中的任务数两
次）；"precision" 是 `weights = 1/q`（先验权 1）、"q" 是最小权对照
`weights = q`、"2" 是 `ntrees = 2`。这些网格上 `ntrees = 2` 已覆盖每条
边、所以 `:cover` 给相同的行。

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

每个收敛运行对稠密求解的最大均值误差低于 `6e-10`。"= BFS" 行是同一个森
林、非计数巧合：等权（各向同性）时 Kruskal 的最低索引平局判定在这个网格
选广度优先树、垂直网格上角根的 BFS 树已持有每条强（垂直）边、所以它是
最大权树（比较 `_spanning_forests` 掩码检查、2026-11-18）。水平网格上
BFS 持弱方向（树权 10 180 对最大 18 199）、比精度树慢 2.8 倍（普通）与
5.4 倍（带 Anderson）；最小权对照从不好于 BFS。

所以：**按耦合强度给树加权**（BFS 选得差处少 1.7–5.4 倍求值、这里从不更
差）；**交替树没付**：它们至多砍 20 % 的轮（水平网格上带 BFS 它们加了
轮）但每轮花 1.65 倍求值、所以求值上它们在每个设置输给一棵树、带与不带
Anderson 都是。20 × 20 随机网格起了又停（flooding 单独 20 000 轮要
250 s）；未测。墙时间在输出文件中、但跑在测试套件旁、所以不记录在这
里。

验证：`test/runtests.jl`（"weighted and alternating spanning forests"）
检查中继图、权与其错误、扎根、非连通分量、覆盖与任务数。
`lib/Lenticulum.jl/test/i3_spanning_trees.jl` 检查随机 Gaussian 树上的一
轮（精确均值与协方差）、非树约束不携带信息的环状图上加权树的一轮（精
确；加权树的次序被换成 BFS 次序时该测试失败）、及带每个选项与 Anderson
的对角占优环状图上的 `infer!`（精确均值）。

困难：连通性必须在合法任务修剪前对结构跟踪（从幸存消息重建的森林会丢任
务都非法的边）。权排序直接比较而非取负、所以无符号权保持降序。

默认权（I25）：Mycelium 不知道因子的耦合强度；Lenticulum 的
`coupling_weights(g, ps)` 为其线性 Gaussian 因子算一个
（`lib/Lenticulum.jl/src/coupling.md`）。这做不到什么：推断中树不自适
应；无树出现概率或树重加权目标（不动点是普通 BP 的；TRP 被引用为动机、
无定理被用）；无收敛保证；盘与平均场节点如前（`plate_schedule`、
`hybrid_schedule` 不取权）。未测：BP 振荡的图、非 Gaussian 图。

两个树调度构造器对空图返回空任务列表、包括给了根时。

残差快照持有三个可变边缓冲的浅拷贝。store 保留其行布局。
