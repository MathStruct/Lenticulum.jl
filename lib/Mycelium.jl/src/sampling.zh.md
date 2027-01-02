#implementation

> 传递采样点而非信念。Rao-Blackwell 化的 Gibbs 采样器从选定变量（通常是离散开关）的精确条件分布中抽取它们，并将已抽取的变量钉住，再用信念传播积分掉其余变量。样本缓冲保存样本，按过滤器加权，遗忘旧样本，并在不损失多变量能量结构的情况下平均能量、残差矩和 Monte Carlo EM 梯度。

> 来源：Wei & Tanner, *A Monte Carlo Implementation of the EM Algorithm and the Poor Man's Data Augmentation Algorithms*, JASA 85(411), 1990（Monte Carlo EM）；Delyon, Lavielle & Moulines, *Convergence of a Stochastic Approximation Version of the EM Algorithm*, Ann. Statist. 27(1), 1999（衰减过滤器）。代码：`sampling.jl`、`messages.jl`（钉住）、`free_energy.jl`；测试：`test/sampling.jl`、Lenticulum 的 `test/switching_constraint.jl`、`test/gibbs_incremental.jl` 与 `test/lp020.jl`；基准：`bench/gibbs_profile.jl`
>
> 文献：[[Bibliography#^wei1990montecarlo|Wei & Tanner 1990]] · [[Bibliography#^delyon1999saem|Delyon et al. 1999]]
>
> 理论（CT-ML wiki）：[Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

实现 [[Extending Mycelium]] 的 §6b。

## 钉住变量

`pin!(store, g, :v, value)` 将变量 `v` 暂时视为已观测：其边际以及它发给每个因子的消息都是 `DiracBelief(value)`，无论因子发回什么。钉住信息保存在 `MessageStore` 中，因此采样器可以在更新之间移动它们，而无需重建图。`reset!` 清除消息并保留钉住。只有 `marginal` 与 `excluded_marginal` 读取它们，所有信念读取路径都经由这两个函数（变量 → 因子消息、Bethe 变量项、结果读取）。自由能函数把被钉住的变量视为钳制数据。

## 采样器

`GibbsSampler(g, sampled)` 指定要抽取的变量。变量 $v$ 的一次更新如下：

1. 把其他每个采样变量钉在其当前点，并释放 $v$；
2. 清除消息并运行调度（默认为树调度）；
3. 从其边际抽取 $v$（`sample_belief`：Dirac、类别、正常 Gaussian、混合）。

去掉钉住变量后的图是具有闭式消息的树时，$v$ 的边际就是给定钉住值的精确条件分布。在离散变量已采样的条件 Gaussian 图中正是这样，连续变量会被精确积分掉，从不采样（Rao-Blackwell 化）。通过把一个块合并成单个变量可以对该块联合采样，例如用一个具有 $2^B$ 个结果的切换因子表示 $B$ 个重叠开关。这正是解决会相互“解释掉”的开关之混合问题的办法；同样的块结构也修正了因子化信念的成对矩偏差。

`gibbs_init` 按顺序抽取初始点，每个点都从将其之前的点钉住后的边际中抽取。对后续点而言，这个边际只是近似；初始化仅用于启动链，没有其他作用。

## 增量更新（I38）

若每次更新都完整重跑，则需要对每个采样变量运行一次推断，因此含 $T$ 个开关的链在一次扫描中需要 $O(T^2)$ 条消息。在树上，其中大部分是浪费。边上的有向消息只依赖其上游内容：变量到因子的消息依赖该变量的钉住值；变量未被钉住时，则依赖来自其其他因子的进入消息。因子到变量的消息依赖该因子其他边上的进入消息。$v$ 的条件分布只读取朝向 $v$ 的消息，而这些消息都不依赖 $v$ 自身的钉住值。因此，$v$ 的一次更新如下：

1. 释放 $v$，但不清除任何消息；
2. 按需计算缺失的朝向 $v$ 的消息，以及它们上游缺失的消息，并上游优先（`_demand!` 使用显式栈，因为递归深度等于树深）；
3. 抽取 $v$ 并钉住它；如果点变了，清除 $v$ 发送的消息及其全部下游消息（`_invalidate_from!`）。

维护消息存储，使一条消息存在于其中，当且仅当它对当前钉住值仍有效。被清除消息的依赖方也总会被清除，所以清除会在第一条已经缺失的消息处停止，每条消息在每次计算期间至多被清除一次。重复抽到旧点（开关保持原值）不会清除任何消息。链上前向扫描时，每次更新只重算前一个开关与当前开关之间的少数消息；来自另一端的消息每轮扫描重算一次，因此每轮重算的消息数为 $O(T)$。每条消息都由 `_step!` 从与完整树扫描相同的输入计算，条件分布也以相同顺序组合相同的消息，因此条件分布与完整重跑的结果逐位一致，同一个随机流也会生成同一链（两项都有测试）。缺失消息时，因子的腔（其规则在这些图上忽略的 `prior`）也只由当前消息相乘得到，因此过期的点质量不会与新点质量矛盾。

`GibbsSampler(g, sampled; incremental = nothing)` 只在下列条件保证增量结果与完整重跑一致时采用此路径：调度器是在树上计算每条合法消息一次的 `TreeSchedule`，`BeliefPropagation` 或 `MixtureReduction` 节点的消息不读取目标的腔（`_tree_exact`），且所有因子都声明 `repeatable_messages`（复用的消息正是重跑会计算的消息）。不满足这些条件时，`incremental = true` 会抛出异常；`false` 则始终完整重跑。

每轮执行（`gibbs_init`、`gibbs_sweep!`）都从空消息存储开始：`ps` 与 `st` 可能自上次调用后已变（Monte Carlo EM 步），且原地修改的参数无法被检测到。这使每轮扫描需要计算相当于一次推断的消息量，即扫描中向右传递的那些消息。调用之后，消息存储只保存对当前钉住值有效的消息，并非完整运行的结果；`record!` 也会重新运行推断。

## 缓冲：保留、过滤、遗忘

`SampleBuffer(filter; horizon)` 对每个样本保存以下内容：

- 钉住的变量；
- 每个因子的分级局部自由能与变量修正；
- 总量（钉住后的图的标量自由能）；
- 每个因子的残差均值与协方差（`factor_residual_moments`，由 Lenticulum 的约束因子实现）；
- 可选的权重；
- 抽取时的参数步。

**过滤器**按样本年龄确定权重：

- `WindowFilter(n)`：最近 $n$ 个样本，权重相同；
- `DecayFilter(λ)`：$\lambda^{\text{age}}$；将 $\lambda$ 向 1 靠近，即得到随机逼近 EM。

`advance!` 将参数步计数加一，并遗忘年龄超过 `horizon` 步的样本，因为旧参数下的样本会使梯度产生偏差。

查询遵循 [[Extending Mycelium]] §6b 的平均要求：

- `energy_moments`：每个样本的局部能量*已经标量化*，对其中每个分级分量计算加权均值和方差。标量化之前不进行任何平均。
- `residual_moments(buffer, factor)`：根据全方差定律（样本内协方差的均值，加上样本内均值的协方差），计算因子残差向量的均值和完整协方差。对于平方范数标量化，这些是精确充分统计量：$\mathbb E\lVert r\rVert^2_W = \lVert \bar r\rVert^2_W + \operatorname{tr}(W \operatorname{Cov} r)$。
- `free_energy_mean`：各总量的加权均值；在精确的钉住图上，每个总量都是 $-\log p(\text{data}, \text{pins})$。
- （`sample_gradient` 自 2026-11-10 起位于 `MyceliumLearning` 中，见 [[sample_gradient]]。）
- `sample_gradient`：对每个样本，求其总量在当前参数处的梯度，再取加权均值。

## 梯度

`sample_gradient` 按每个存储的样本钉住相应变量，在当前参数下重新运行推断，并求总量（$-\log p(\text{data}, \text{pins})$）在这些参数处的梯度。使用精确后验权重时，它等于精确 $-\log p(\text{data})$ 的梯度（Lenticulum 的测试将其与枚举似然的有限差分比较）。使用后验样本时，它是 Monte Carlo EM 梯度。

默认（自 2026-11-01 起），每个样本的钉住推断之后都会调用 `free_energy_gradient`，它保持因子信念固定（[[LP-020 The fixed-message parameter gradient is not the free-energy gradient]]）。即每个样本推断一次；推断收敛后结果精确，例如在钉住的树上。第一版则穿过推断过程求导：每个样本推断一次；若用差分作参考，还需对每个参数坐标分别推断。该路径保留为 `through_inference = true`，不需要因子钩子，默认路径就以它为对照。

## Gibbs 一轮把时间花在哪（2026-11-29）

`bench/gibbs_profile.jl`：含 $d = 2$ 的切换链（$x_{t+1} = x_t + u_t + \varepsilon$，$u_t$ 是二元 `SwitchingConstraintFactor`，$x_t$ 经 `LinearConstraintFactor` 观测），采样全部 $T - 1$ 个开关并积分掉状态。环境为 Julia 1.13.1、单线程、Ryzen 7 7800X3D；每次测量单次 `gibbs_sweep!`，取 3 次测量中的最优值，分别使用增量更新（默认）和每次更新完整重跑（`incremental = false`）：

| T | factors | tasks of a full rerun | incremental (ms) | (MiB) | full rerun (ms) | (MiB) | ratio |
|---|---|---|---|---|---|---|---|
| 25 | 99 | 342 | 0.90 | 1.1 | 21.9 | 28.3 | 24 |
| 50 | 199 | 692 | 1.77 | 2.3 | 90.5 | 118.3 | 51 |
| 100 | 399 | 1 392 | 3.63 | 4.7 | 397.2 | 477.2 | 109 |
| 200 | 799 | 2 792 | 7.29 | 9.6 | 1 589.8 | 1 949.3 | 218 |

**增量扫描的耗时随链长线性增长**（链长每翻倍时的耗时比为 ×2.0）；完整重跑的耗时则呈二次增长（×4.1、×4.4、×4.0），因为它的 $T - 1$ 次更新每次都会清空消息存储并重新运行整个树调度（`propagate!` 占一次更新的 100 %；`reset!`、`marginal` 和抽取均不足 0.1 %）。I38 之前，完整重跑是唯一路径（22.0、92.3、408.3、1 607.7 ms，在噪声范围内相同）。

消息内部，$T = 200$ 的剖析如下（100 次增量扫描，共 6 549 个样本；5 次完整扫描，共 60 463 个样本；统计的是帧位于栈上时的样本占比，因此各行会重叠）：

| frame | incremental | full rerun |
|---|---|---|
| `grow_to!`：在 `_message`（`constraint.jl`）与 `_switch_message`（`switching.jl`）中收集输入部分，其元素类型 `Tuple{Symbol,Tuple{Vector,Matrix,Any}}` 在运行时被加宽；含 `_split_moments` | 36.9 % | 32.4 % |
| `jl_f__compute_sparams`：运行时计算的静态参数，在该收集中 | 15.2 % | 14.7 % |
| `svdvals`：`_projected_rank(At, At)`，即每条消息都检查系数的秩，尽管它只依赖参数 | 17.8 % | 20.1 % |
| `_split_moments`：输入的矩，即收集的真正工作 | 16.0 % | 11.6 % |
| `ijl_apply_generic`：所有动态分发，其中包括类型擦除后消息存储的分发 | 8.4 % | 10.5 % |
| 垃圾回收 | 11.0 % | 7.2 % |
| `cholesky` | 5.6 % | 5.3 % |
| `_invalidate_from!`（清除） | 0.2 % | — |

重跑消除后，剩下的是每条消息的开销：输入收集（超出实际工作约 21 %）和秩检查（18 %）来自因子（Q27）；类型化消息存储最多只能消除 8 % 动态分发中的一部分。剖析文件：`~/.cache/lenticulum/gibbs_profile/`（`flat-*.txt`、`tree-*.txt`）。

**Q27 之后（2026-11-29）。**输入部分改为其他通道上的元组，系数的秩检查改经 `_rank_deficient` 的缓存（`lib/Lenticulum.jl/src/constraint.md`，“每条消息的输入部分与秩检查”）；消息和链与之前逐位相同。同一机器，取 3 次中的最优值，之前 → 之后：

| T | incremental (ms) | (MiB) | full rerun (ms) | (MiB) |
|---|---|---|---|---|
| 25 | 0.89 → 0.56 | 1.12 → 0.71 | 22.1 → 13.2 | 28.3 → 18.2 |
| 50 | 1.81 → 1.07 | 2.33 → 1.48 | 92.6 → 54.9 | 118.3 → 76.3 |
| 100 | 3.72 → 2.23 | 4.66 → 2.94 | 397.3 → 248.6 | 477.2 → 306.2 |
| 200 | 7.50 → 4.54 | 9.57 → 6.10 | 1 614 → 1 004 | 1 949 → 1 259 |

（Q27 的“之前”运行与更上方的表格并列，显示了运行间的差异：7.50 对 7.29 ms。）在 $T = 200$ 的增量剖析中（3 612 个样本，而之前为 6 108 个）：`grow_to!` 为 31.5 → 0.3 %，运行时静态参数为 13.9 → 0 %，`svdvals` 为 20.0 → 4.4 %（剩下的是切换因子的 `_projected_rank(Ta, Ta)`；一般而言，其 `Ta` 依赖输入）；`_split_moments` 现为 20.1 %，动态分发为 12.2 %，`cholesky` 为 8.4 %（涉及的动态分发相同，但扫描更短，因此占比更大；I37、Q23）。日志：`~/.cache/lenticulum/q27/`。

**Q28 之后（2026-12-21）。**小型 CPU Cholesky 操作改为在不使用 OpenBLAS 的普通 Julia 循环中运行（`lib/LenticulumCore.jl/src/small_cholesky.jl`、[[small_cholesky]]），`_precision_isproper` 在 $d \le 2$ 时分配 0 字节，`_split_moments` 对正常信念使用 `LenticulumCore._mean_cov`。同一机器（Ryzen 7 7800X3D、Julia 1.13.1、单线程、系统空闲时运行、取 3 次中的最优值；Q28 之前的 $T \le 100$ 数据来自 `~/.cache/lenticulum/q28/gibbs_before.log`，$T = 200$ 数据来自上面的 Q27）：

| T | incremental (ms) | (MiB) | full rerun (ms) | (MiB) |
|---|---|---|---|---|
| 25 | 0.57 → 0.46 | 0.71 → 0.57 | 13.39 → 10.77 | 18.22 → 14.87 |
| 50 | 1.15 → 0.90 | 1.48 → 1.20 | 56.82 → 45.32 | 76.34 → 62.45 |
| 100 | 2.24 → 1.84 | 2.94 → 2.38 | 244.97 → 205.97 | 306.20 → 249.65 |
| 200 | 4.54 → 3.83 | 6.10 → 4.96 | 1 004 → 821.68 | 1 259 → 1 030.97 |

每个 $T$ 下，分配都减少 19 %。在 $T = 200$ 的增量剖析中（3 049 个样本）：`cholesky` 为 8.4 → 0.0 %，`_split_moments` 为 20.1 → 10.3 %（完整重跑：19.7 → 4.1 %），动态分发为 15.5 %，垃圾回收为 8.3 %，`svdvals` 为 3.7 %。日志：`~/.cache/lenticulum/q28/gibbs_quiet.log`。

## 已测试

- 增量更新（I38）：Mycelium 的 `test/sampling.jl` 在 `TableFactor` 的 40 棵随机树上测试（二元组和三元组、类别先验、随机子集采样）：三轮扫描的每次更新中，条件分布以及消息存储中保留的每条消息都与完整重跑的结果逐位相等；同一个随机流在两种模式下得到同一链；所有变量均采样的链上的频率与枚举一致；各项拒绝情形也通过。Lenticulum 的 `test/gibbs_incremental.jl` 在 12 棵随机条件 Gaussian 树上测试（切换和线性约束因子、单向边上的数据）：条件分布与完整重跑的结果在 $10^{-12}$ 内（实际上相等），两者得到同一链，且增量扫描后调用 `record!` 的结果，与从全新消息存储得到的结果相等。

- Mycelium 的 `test/sampling.jl`：钉住（边际、自由能、`reset!` 保留钉住、`unpin!`）；`sample_belief` 的抽取结果与相应分布比较；类别先验上的采样器；窗口和衰减权重；逐分量能量矩；按 horizon 遗忘；各项错误。
- Lenticulum 的 `test/switching_constraint.jl`，在通向求和节点的两个重叠开关上测试：
  - 采样器频率与枚举后验比较；
  - 每个配置都使用精确权重时，每个总量都是 $-\log p(x, k)$，残差矩与 Gaussian 条件化的结果一致，梯度与 `c`、`b` 和 `logw` 方向上的 $-\log p(x)$ 有限差分一致。默认路径与 `through_inference = true` 在 $10^{-6}$ 内一致。

## 未做

- 在含环图、其他调度或消息会读取腔的节点（期望传播、平均场）上，增量更新不适用，这些情况会完整重跑。若 `ps` 不变，在扫描之间保留消息存储可以省去每次扫描的一次推断；但需要能够判断 `ps` 和 `st` 是否未变，包括原地修改的情形。
- 没有收敛诊断（有效样本量、多条链），也没有退火。
- 连续变量可以通过 `sample_belief` 采样，但钉住的连续变量会使其邻居的消息由 Dirac 驱动，这里没有检查这种设置下的混合性。
- 缓冲区在计算梯度时会对每个存储的样本重新运行推断；缓存这些钉住后的消息存储可以用内存换取时间。
- 没有 `parameter_step` 风格的驱动：调用方需用优化器应用梯度。

每个缓冲条目都会对各因子求值一次。其总量对每个因子记录的能量应用相应的标量化，并加上变量计数项。

每次 Gibbs 调用都检查给定的状态树。非空状态叶会选择完整调度，以保证每个状态转移都按顺序发生。

Gaussian 抽取在矩所在的设备上使用与均值相同元素类型的正态噪声。对角协方差对噪声逐元素缩放。
