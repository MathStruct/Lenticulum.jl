#implementation #derivation

> 固定因子信念处图自由能的参数梯度，以及使用它的优化器步。

> 来源：代码：`gradient.jl`；推导及其历史在 Mycelium 的 [[free_energy]]（§"Fixed beliefs, not fixed messages"）与 [[LP-020 The fixed-message parameter gradient is not the free-energy gradient]]、[[LP-021 The coupled gradient drivers cut diagonal edges at fixed messages]] 中；测试：`lib/Lenticulum.jl/test/lp020.jl`、`lp021.jl`、`gaussian_oracle.jl`

## 它计算什么

在消息传递的不动点处，信念是 Bethe 自由能的驻点，所以其对参数的导数是

$$
\frac{dF}{d\theta} \;=\; \sum_f \partial_\theta F_f(b_f, \theta),
$$

每个因子的项在其自己的信念固定处求微分（`Mycelium.factor_belief`、
`Mycelium.belief_free_energy`）。绑定的节点相加。被冻结的坐标得零。没有
`factor_belief` 的因子在固定传入消息处求微分，当那些消息是点时一致，否则不是自由能梯度（一条警告如是说）。

什么时候这是 $-\log p$ 的梯度：在消息精确的树上
（[[Bethe Free Energy]] 的 "What exact requires"）。`gaussian_oracle.jl` 在随机树上把它对稠密证据的中心差分检查。

## 哪个驱动器运行的一条规则

`_uses_coupled_driver(g, adjoint, schedule)` 对 `free_energy_gradient` 与
`parameter_step` 一并判定：耦合驱动器（`gradient_couplings.jl`、`graph_adjoint.jl`）在
`adjoint = :implicit` 时运行，或当某条边有非对角耦合**且**给了 `schedule` 时（或耦合是得分估计器，或存在直通因子）。没有
schedule 时，精确与路径耦合不改变不动点处的梯度，返回包络梯度。2026-11-10 之前
`parameter_step` 用较旧的测试做这个决定，在 `free_energy_gradient` 能回答的地方抛出异常
（[[LP-024 Findings of the review of 2026-11-09]]）。

隐式驱动器经 `:dense` 接受稠密 LU、经 `:gmres` 接受免矩阵的 GMRES。`:krylov` 拼写是 `:gmres` 的别名，服务既有调用者。
两个公开驱动器转发该选择。见 [[graph_adjoint]] 与
`lib/MyceliumLearning.jl/test/graph_adjoint.jl`。

## 没有可训练内容的键（L33）

`_envelope_gradient` 在读因子信念或微分其能量之前，对没有活动坐标的参数键返回零。冻结的宿主正是为此设计的情形：一个新因子的导数数目不随冻结因子数增长。其余工作仍在：下文的自由能检查求值每个因子，且每个冻结键的零都要构建。

- 保留：可学习因子拒绝的后端（`_check_factor_ad`）在因子被冻结时也拒绝，自由能必须有限。
- 对这样的键免除：没有 `factor_belief` 的因子的 LP-020 警告，及其
  信念或导数本会抛出的任何错误。两者都与按定义为零的梯度无关。
- 部分冻结的键照旧整体求微分再掩码。

测试：`test/frozen_gradient.jl` 把全冻结与部分冻结的随机链与开放图逐位比较，覆盖有限差分、ForwardDiff 与 Zygote，并计数对偶数上的求值。时间：`bench/appended_factor.jl work`，[[Composition Experiments]] §11。

## 自由能必须有限（I27）

固定信念处包络梯度只读每个因子的 `belief_free_energy`：既不读变量项（精确消息的重叠在那里被拒绝，LP-071），也不读因子在其消息处对自身能量的检查（`HardConstraintFactor` 对其腔支集的秩检查）。一个自由能为无穷的模型——对同一方向的两次精确观测（$Y_2 = 2Y_1$）——从每个后端得到有限且非零的梯度，而 `scalar_free_energy` 抛出异常。`free_energy_gradient` 现在在包络驱动器之后于存储处求值一次 `scalar_free_energy`（`_check_finite_free_energy`），拒绝非有限的值；自由能自身的拒绝依然成立。它在驱动器之后运行，使驱动器自身的拒绝先到：因子不支持的 AD 后端在对因子的任何求值之前被拒绝（ImplicitLayers 的 `lp002_followups.jl` 计数右端调用）。耦合驱动器微分它们自己的存储，所以检查它们微分的东西：重放检查其损失值（score 边为每次抽取；重放存储处的 `scalar_free_energy` 会拒绝带状态的绑定因子，而重放支持它们），隐式伴随检查其收敛不动点处的自由能（评审 LP-075：常量 `Inf` 代价曾透过两者给出有限导数）。Nesterov 的 `parameter_step` 在其取梯度的前瞻参数处检查。测试：`lib/Lenticulum.jl/test/hard_overlap.jl` 的 "I27, I28: review of I26"。该检查每次调用花一次自由能的前向传播（未测量）。

## 它做不到什么

- 它不检查存储是否在不动点。离开不动点时，结果是局部项在存储所持信念处的导数。
- `parameter_step` 每步把每个参数子树展平成向量若干次，且每次调用构建一个索引字典；对大网络这是可测的。
- 优化器规则是 `GradientDescent`、`Momentum` 与 `Nesterov`（在 Mycelium 里）；没有自适应规则、没有驱动器循环。
