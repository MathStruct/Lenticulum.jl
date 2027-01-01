#implementation

> 传递点而非信念。Rao-Blackwell 化的 Gibbs 采样器从其精确条件分布抽取选
> 定的变量（典型为离散开关）、其余经把已抽取的钉住的信念传播积分掉。
> 样本缓冲保持样本、以过滤器加权、遗忘旧的、并在不丢失多变量能量结构的
> 情况下平均能量、残差矩与 Monte Carlo EM 梯度。

> 来源：Wei & Tanner, *A Monte Carlo Implementation of the EM Algorithm and the Poor Man's Data Augmentation Algorithms*, JASA 85(411), 1990（Monte Carlo EM）；Delyon, Lavielle & Moulines, *Convergence of a Stochastic Approximation Version of the EM Algorithm*, Ann. Statist. 27(1), 1999（衰减过滤器）。代码：`sampling.jl`、`messages.jl`（pin）、`free_energy.jl`；测试：`test/sampling.jl`、Lenticulum 的 `test/switching_constraint.jl`、`test/gibbs_incremental.jl` 与 `test/lp020.jl`；基准：`bench/gibbs_profile.jl`
>
> 文献：[[Bibliography#^wei1990montecarlo|Wei & Tanner 1990]] · [[Bibliography#^delyon1999saem|Delyon et al. 1999]]
>
> 理论（CT-ML wiki）：[Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

实现 [[Extending Mycelium]] 的 §6b。

## Pin

`pin!(store, g, :v, value)` 使变量 `v` 暂时被观测：其边际、及它发给每
个因子的消息、都是 `DiracBelief(value)`、无论因子发它什么。Pin 住在
`MessageStore` 中、所以采样器在更新之间移动它们而无需重建图。`reset!`
清消息并保留 pin。只有 `marginal` 与 `excluded_marginal` 读它们、且每
个信念的读者都经过那两个（变量 → 因子消息、Bethe 变量项、读出）。自由
能函数把被钉的变量看作被钳的数据。

## 采样器

`GibbsSampler(g, sampled)` 命名要抽取的变量。变量 $v$ 的一次更新：

1. 把其他每个被采样变量钉在其当前点并释放 $v$；
2. 清消息并跑调度（默认树调度）；
3. 从其边际抽取 $v$（`sample_belief`：Dirac、类别、正常 Gaussian、混
   合）。

钉住的变量之外的图是带闭式消息的树时、$v$ 的边际是给定 pin 的精确条件
分布。离散变量被采样的条件 Gaussian 图中就是这种情形、且连续变量被精确
积分掉、从不采样（Rao-Blackwell 化）。块通过变成一个变量联合采样、例如
$B$ 个重叠开关的一个带 $2^B$ 个结果的切换因子。那是互相解释掉的开关的
混合补救、与修复因子化信念的成对矩偏置的同一块结构。

`gibbs_init` 按序抽第一个点、每个从钉住先前点的边际。后面的那些边际只
是近似的；它启动链、仅此而已。

## 增量更新（I38）

每次更新全重跑花每个被采样变量一次推断、所以 $T$ 个开关的链的一轮是
$O(T^2)$ 条消息。树上大部分是浪费。边上的有向消息只依赖它后面的东西：
变量到因子的消息依赖变量的 pin、或它自由时来自它其他因子的进入消息；因
子到变量的消息依赖因子其他边上进入它的消息。$v$ 的条件只读朝向 $v$ 的
消息、它们没有一个依赖 $v$ 自己的 pin。所以 $v$ 的一次更新

1. 释放 $v$ 而不清任何东西；
2. 按需且从后向前地（`_demand!`、显式栈、深度是树的）计算缺失的朝向
   $v$ 的消息、及其后面缺失的；
3. 抽取 $v$ 并钉住它；若点变了、清除 $v$ 发送的消息及其下游的一切
   （`_invalidate_from!`）。

store 的保持使一条消息恰在它对 pin 是最新时存在。被清除消息的依赖也总
被清除、所以清除停在第一条已缺失的消息、每条消息每次计算至多清一次。重
复旧点的抽取（保持其值的开关）什么也不清。链上的前向扫描中、一次更新重
算前一个开关与这个之间的少数消息、及每次一轮来自另一端的消息：每轮
$O(T)$。每条消息由 `_step!` 从与完整树轮相同的输入计算、条件以相同次序
组合相同消息、所以条件与全重跑逐位一致、一个随机流给同一链（都测
试）。缺失的消息也使因子的腔（其规则在这些图上忽略的 `prior`）只是当前
消息的乘积、所以过期的点质量不能与新鲜的矛盾。

`GibbsSampler(g, sampled; incremental = nothing)` 在它与全重跑相等时走
这条路：树上计算每条合法消息一次的 `TreeSchedule`、带不读目标腔的
`BeliefPropagation` 或 `MixtureReduction` 节点（`_tree_exact`）、其全部
因子声明 `repeatable_messages`（复用的消息就是重跑会算的那条）。
`incremental = true` 在这些不成立处抛出、`false` 总重跑。

每个 pass（`gibbs_init`、`gibbs_sweep!`）从空 store 开始：`ps` 与
`st` 可能自上次调用后已变（Monte Carlo EM 步）、且原地改的参数检测不
到。这花每轮一次推断的消息、即扫描的右手消息。pass 之后 store 只持有对
pin 最新的消息、非完整运行；`record!` 反正重跑推断。

## 缓冲：保留、过滤、遗忘

`SampleBuffer(filter; horizon)` 每样本存：

- pin；
- 每个因子的分级局部自由能与变量修正；
- 总量（被钉图的标量自由能）；
- 每个因子的残差均值与协方差（`factor_residual_moments`、由 Lenticulum
  的约束因子实现）；
- 可选权；
- 抽取时的参数步。

**过滤器**按龄加样本权：

- `WindowFilter(n)`：最近 $n$ 个、等权；
- `DecayFilter(λ)`：$\lambda^{\text{age}}$、把 $\lambda$ 移向 1 就是随
  机近似 EM。

`advance!` 计一次参数步并遗忘老于 `horizon` 步的样本、因为旧参数的样本
偏置梯度。

查询遵循 [[Extending Mycelium]] §6b 的平均要求：

- `energy_moments`：每样本*已标量化*的局部能量的每个分级分量的加权均值
  与方差。标量化之前无东西被平均。
- `residual_moments(buffer, factor)`：按全方差律（样本内协方差的均值加
  样本内均值的协方差）因子残差向量的均值与完整协方差。对平方范数标量化
  这些是精确充分统计量、
  $\mathbb E\lVert r\rVert^2_W = \lVert \bar r\rVert^2_W + \operatorname{tr}(W \operatorname{Cov} r)$。
- `free_energy_mean`：总量的加权均值、精确被钉图上每个
  $-\log p(\text{data}, \text{pins})$。
- （`sample_gradient` 自 2026-11-10 起在 `MyceliumLearning` 中、
  [[sample_gradient]]。）
- `sample_gradient`：每样本的总量在当前参数处梯度的加权均值。

## 梯度

`sample_gradient` 钉住每个存储的样本、在当前参数重跑推断、取那些参数处
总量（$-\log p(\text{data}, \text{pins})$）的梯度。带精确后验权时它等于
精确 $-\log p(\text{data})$ 的梯度（Lenticulum 的测试、对枚举似然的有限差
分）。带后验样本时它是 Monte Carlo EM 梯度。

默认（自 2026-11-01）每个样本的被钉推断后跟 `free_energy_gradient`、它
保持因子信念固定（[[LP-020 The fixed-message parameter gradient is not
the free-energy gradient]]）。那是每样本一次推断、推断收敛后精确、如被钉
的树上。第一版改为对推断求导：每样本一次推断、且带参考差分时每参数坐标
一次。它保持为 `through_inference = true`、不需要因子钩子、是默认被对照
的。

## Gibbs 一轮把时间花在哪（2026-11-29）

`bench/gibbs_profile.jl`：$d = 2$ 的切换链（$x_{t+1} = x_t + u_t +
\varepsilon$、$u_t$ 是二元 `SwitchingConstraintFactor`、$x_t$ 经
`LinearConstraintFactor` 观测）、全部 $T - 1$ 个开关被采样、状态被积分
掉。Julia 1.13.1、单线程、Ryzen 7 7800X3D；一次 `gibbs_sweep!`、3 次的
最优、带增量更新（默认）与每更新全重跑（`incremental = false`）：

| T | factors | tasks of a full rerun | incremental (ms) | (MiB) | full rerun (ms) | (MiB) | ratio |
|---|---|---|---|---|---|---|---|
| 25 | 99 | 342 | 0.90 | 1.1 | 21.9 | 28.3 | 24 |
| 50 | 199 | 692 | 1.77 | 2.3 | 90.5 | 118.3 | 51 |
| 100 | 399 | 1 392 | 3.63 | 4.7 | 397.2 | 477.2 | 109 |
| 200 | 799 | 2 792 | 7.29 | 9.6 | 1 589.8 | 1 949.3 | 218 |

**增量轮对链长是线性的**（每翻倍 ×2.0）；全重跑是二次的
（×4.1、×4.4、×4.0）、因为它的 $T - 1$ 次更新每个清空 store 并重跑整个
树调度（`propagate!` 是一次更新的 100 %；`reset!`、`marginal` 与抽取在
0.1 % 下）。I38 之前全重跑是唯一路径（22.0、92.3、408.3、1 607.7 ms、
噪声内相同）。

消息内部、$T = 200$ 的剖析（100 次增量轮、6 549 个样本；5 次全轮、
60 463 个样本；帧在栈上时样本的份额、所以行有重叠）：

| frame | incremental | full rerun |
|---|---|---|
| `grow_to!`：在 `_message`（`constraint.jl`）与 `_switch_message`（`switching.jl`）中收集输入部分、其元素类型 `Tuple{Symbol,Tuple{Vector,Matrix,Any}}` 在运行时被加宽；含 `_split_moments` | 36.9 % | 32.4 % |
| `jl_f__compute_sparams`：运行时算的静态参数、在该收集中 | 15.2 % | 14.7 % |
| `svdvals`：`_projected_rank(At, At)`、每条消息上系数的秩检查、尽管它只依赖参数 | 17.8 % | 20.1 % |
| `_split_moments`：输入的矩、收集的真正工作 | 16.0 % | 11.6 % |
| `ijl_apply_generic`：每次动态分发、含擦除 store 的 | 8.4 % | 10.5 % |
| 垃圾回收 | 11.0 % | 7.2 % |
| `cholesky` | 5.6 % | 5.3 % |
| `_invalidate_from!`（清除） | 0.2 % | — |

重跑消失后、剩下的是每条消息的代价：输入收集（真正工作之外约 21 %）与
秩检查（18 %）是因子的（Q27）；类型化消息 store 至多移除 8 % 分发的一
部分。剖析：`~/.cache/lenticulum/gibbs_profile/`（`flat-*.txt`、
`tree-*.txt`）。

**Q27 之后（2026-11-29）。**输入部分是其他通道上的元组、系数的秩检查走
`_rank_deficient` 的 memo
（`lib/Lenticulum.jl/src/constraint.md`、"The input parts and the
rank check per message"）；消息与链逐位与之前相同。同一机器、3 次的最
优、之前 → 之后：

| T | incremental (ms) | (MiB) | full rerun (ms) | (MiB) |
|---|---|---|---|---|
| 25 | 0.89 → 0.56 | 1.12 → 0.71 | 22.1 → 13.2 | 28.3 → 18.2 |
| 50 | 1.81 → 1.07 | 2.33 → 1.48 | 92.6 → 54.9 | 118.3 → 76.3 |
| 100 | 3.72 → 2.23 | 4.66 → 2.94 | 397.3 → 248.6 | 477.2 → 306.2 |
| 200 | 7.50 → 4.54 | 9.57 → 6.10 | 1 614 → 1 004 | 1 949 → 1 259 |

（上表旁的"之前"运行给出轮间的散布：7.50 对 7.29 ms。）$T = 200$ 的增
量剖析中（3 612 个样本对 6 108）：`grow_to!` 31.5 → 0.3 %、运行时静态
参数 13.9 → 0 %、`svdvals` 20.0 → 4.4 %（剩下的是切换因子的
`_projected_rank(Ta, Ta)`、其 `Ta` 一般依赖输入）；`_split_moments` 现在
20.1 %、动态分发 12.2 %、`cholesky` 8.4 %（相同的分发、更短轮的更大份
额；I37、Q23）。日志：`~/.cache/lenticulum/q27/`。

**Q28 之后（2026-12-21）。**小的 CPU Cholesky 操作在无 OpenBLAS 的普通
Julia 循环中跑
（`lib/LenticulumCore.jl/src/small_cholesky.jl`、[[small_cholesky]]）、
`_precision_isproper` 在 $d \le 2$ 分配 0 字节、`_split_moments` 对正常
信念用 `LenticulumCore._mean_cov`。同一机器（Ryzen 7 7800X3D、Julia
1.13.1、单线程、安静运行、3 次的最优；Q28 之前 $T \le 100$ 来自
`~/.cache/lenticulum/q28/gibbs_before.log`、$T = 200$ 来自上面的 Q27）：

| T | incremental (ms) | (MiB) | full rerun (ms) | (MiB) |
|---|---|---|---|---|
| 25 | 0.57 → 0.46 | 0.71 → 0.57 | 13.39 → 10.77 | 18.22 → 14.87 |
| 50 | 1.15 → 0.90 | 1.48 → 1.20 | 56.82 → 45.32 | 76.34 → 62.45 |
| 100 | 2.24 → 1.84 | 2.94 → 2.38 | 244.97 → 205.97 | 306.20 → 249.65 |
| 200 | 4.54 → 3.83 | 6.10 → 4.96 | 1 004 → 821.68 | 1 259 → 1 030.97 |

每个 $T$ 分配降 19 %。$T = 200$ 的增量剖析中（3 049 个样本）：
`cholesky` 8.4 → 0.0 %、`_split_moments` 20.1 → 10.3 %（全重跑：
19.7 → 4.1 %）、动态分发 15.5 %、垃圾回收 8.3 %、`svdvals` 3.7 %。日
志：`~/.cache/lenticulum/q28/gibbs_quiet.log`。

## 已测试

- 增量更新（I38）：Mycelium 的 `test/sampling.jl` 在 `TableFactor` 的
  40 棵随机树上（对与三元组、类别先验、随机子集被采样）：三轮的每次更新
  处条件与 store 中留下的每条消息与全重跑逐位相等；一个随机流在两种模式
  给同一链；全采样链上的频率匹配枚举；各拒绝。Lenticulum 的
  `test/gibbs_incremental.jl` 在 12 棵随机条件 Gaussian 树上（切换与线性
  约束因子、单向边上的数据）：条件在全重跑的 $10^{-12}$ 内（它们相
  等）、同一链、及增量轮后的 `record!` 与来自新 store 的相等。

- Mycelium 的 `test/sampling.jl`：pin（边际、自由能、`reset!` 保留它
  们、`unpin!`）；`sample_belief` 对其分布；类别先验上的采样器；窗与衰
  减权；逐分量能量矩；按 horizon 遗忘；各错误。
- Lenticulum 的 `test/switching_constraint.jl`、在进和节点的两个重叠开
  关上：
  - 采样器频率对枚举后验；
  - 每个配置在精确权时、每个总量是 $-\log p(x, k)$、残差矩匹配 Gaussian
    条件化、梯度匹配 `c`、`b` 与 `logw` 中 $-\log p(x)$ 的有限差分。默认
    与 `through_inference = true` 一致到 $10^{-6}$。

## 未做

- 环状图、其他调度、或消息读腔的节点（期望传播、平均场）上的增量更新：
  那些全重跑。`ps` 不变时轮间保持 store 会省每轮那一次推断；它需要说出
  `ps` 与 `st` 没变的方式、含原地。
- 无收敛诊断（有效样本量、多链）与无回火。
- 连续变量的采样经 `sample_belief` 工作、但被钉的连续变量使其邻居的消息
  Dirac 驱动、这里没有东西检查这混合。
- 缓冲为梯度对每个存储样本重跑推断；缓存被钉的 store 会以内存换时间。
- 无 `parameter_step` 式驱动：调用方用优化器应用梯度。

缓冲条目对每个因子求值一次。其总量把每个因子的标量化应用到其记录的能
量、并加变量计数项。

每个 Gibbs pass 检查给定的状态树。非空状态叶选择完整调度、使每个状态转
移按序发生。

Gaussian 抽取用矩的设备上均值元素类型的正态噪声。对角协方差逐元素缩放噪
声。
