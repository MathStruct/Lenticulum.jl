#implementation #derivation

> 在因子信念固定时计算图自由能的参数梯度，以及使用该梯度的优化器步骤。

> 来源：代码：`gradient.jl`；推导及其历史在 Mycelium 的 [[free_energy]]（§"Fixed beliefs, not fixed messages"）与 [[LP-020 The fixed-message parameter gradient is not the free-energy gradient]]、[[LP-021 The coupled gradient drivers cut diagonal edges at fixed messages]] 中；测试：`lib/Lenticulum.jl/test/lp020.jl`、`lp021.jl`、`gaussian_oracle.jl`

## 它计算什么

在消息传递的不动点处，信念是 Bethe 自由能的驻点，所以其对参数的导数是

$$
\frac{dF}{d\theta} \;=\; \sum_f \partial_\theta F_f(b_f, \theta),
$$

每个因子的项都在各自信念保持固定的情况下求导（`Mycelium.factor_belief`、`Mycelium.belief_free_energy`）。绑定节点的贡献相加，冻结坐标的导数为零。没有 `factor_belief` 的因子在传入消息固定时求导；当这些消息是点时结果一致，否则得到的不是自由能梯度（会发出相应警告）。

在消息精确的树上，它就是 $-\log p$ 的梯度（[[Bethe Free Energy]] 的 "What exact requires"）。`gaussian_oracle.jl` 在随机树上将其与稠密证据的中心差分比较。

## 选择驱动器的统一规则

`_uses_coupled_driver(g, adjoint, schedule)` 为 `free_energy_gradient` 和 `parameter_step` 作出同一判定：耦合驱动器（`gradient_couplings.jl`、`graph_adjoint.jl`）在满足以下任一条件时运行：`adjoint = :implicit`；某条边具有非对角耦合**且**给定 `schedule`；耦合是得分估计器；存在直通因子。未提供 schedule 时，精确和路径耦合不改变不动点处的梯度，此时返回包络梯度。2026-11-10 之前，`parameter_step` 用较旧的判定方式，会在 `free_energy_gradient` 能给出结果的地方抛出异常（[[LP-024 Findings of the review of 2026-11-09]]）。

隐式驱动器通过 `:dense` 支持稠密 LU，通过 `:gmres` 支持无矩阵 GMRES。`:krylov` 是 `:gmres` 的别名，供现有调用方使用。两个公开驱动器都转发这一选择。见 [[graph_adjoint]] 与 `lib/MyceliumLearning.jl/test/graph_adjoint.jl`。

## 没有可训练内容的键（L33）

在读取因子信念或对其能量求导之前，`_envelope_gradient` 会为没有活动坐标的参数键返回零。这正是冻结宿主的适用情形：新增一个因子所需的导数数量不随冻结因子数量增长。但仍有其他工作：下文的自由能检查会评估每个因子，而且仍需构建每个冻结键的零值。

- 保留：可学习因子所拒绝的后端（`_check_factor_ad`）在因子冻结时同样拒绝，并且自由能必须有限。
- 对这类键不再出现：缺少 `factor_belief` 的因子的 LP-020 警告，以及其信念或导数本会抛出的任何错误。二者都与按定义为零的梯度无关。
- 部分冻结的键仍先整体求导，再应用掩码。

测试：`test/frozen_gradient.jl` 将完全冻结和部分冻结的随机链与开放图逐位比较，覆盖有限差分、ForwardDiff 和 Zygote，并统计对偶数上的求值次数。时间：`bench/appended_factor.jl work`，[[Composition Experiments]] §11。

## 自由能必须有限（I27）

在固定信念处，包络梯度只读取每个因子的 `belief_free_energy`：既不读取变量项（精确消息的重叠在那里会被拒绝，LP-071），也不读取因子在其消息处对自身能量的检查（`HardConstraintFactor` 对其腔支撑集的秩检查）。一个自由能为无穷的模型，即对同一方向的两次精确观测（$Y_2 = 2Y_1$），曾从每个后端得到有限且非零的梯度，而 `scalar_free_energy` 会抛出异常。`free_energy_gradient` 现在会在包络驱动器之后，于存储上求值一次 `scalar_free_energy`（`_check_finite_free_energy`），并拒绝非有限的值；自由能自身的拒绝仍然有效。它在驱动器之后运行，因此驱动器自身的拒绝会先发生：因子不支持的 AD 后端会在对因子进行任何求值之前被拒绝（ImplicitLayers 的 `lp002_followups.jl` 统计右端调用）。耦合驱动器微分各自的存储，因此检查它们实际微分的量：重放检查其损失值（对于得分边，则检查每次抽取；若在重放的存储上调用 `scalar_free_energy`，它会拒绝带状态的绑定因子，而重放支持这些因子），隐式伴随检查其收敛不动点处的自由能（LP-075 评审：常量 `Inf` 代价曾通过二者给出有限导数）。Nesterov 的 `parameter_step` 在计算梯度所用的前瞻参数处进行检查。测试：`lib/Lenticulum.jl/test/hard_overlap.jl` 中的 "I27, I28: review of I26"。该检查每次调用需要一次自由能前向传播（未测量）。

## 它不会做什么

- 它不检查存储是否位于不动点。远离不动点时，结果只是局部项在存储当前信念处的导数。
- `parameter_step` 每步会多次将每个参数子树展平为向量，并且每次调用都构建一个索引字典；这在大型网络中可以测出开销。
- 优化器规则为 `GradientDescent`、`Momentum` 和 `Nesterov`（位于 Mycelium）；没有自适应规则，也没有驱动器循环。
