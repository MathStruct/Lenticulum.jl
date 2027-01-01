# [Mycelium](@id mycelium)

```@meta
CurrentModule = Mycelium
```

因子**图**与**消息传递**——因子如何接线、按什么顺序说话。这是 Lux 中没有对应物的一层，因为在 Lux 中接线是 DAG，顺序由它蕴含。

每个导出名称的 docstring 在 [Mycelium API](@ref mycelium-api)页。

## 构建一张图

```julia
b = GraphBuilder()
variable!(b, :x, 1)
variable!(b, :y, 1)
factor!(b, :f, some_factor)
connect!(b, :f, :in, :x; direction = Bidirectional())
connect!(b, :f, :out, :y; direction = Bidirectional())
g = validate(build(b))
```

`validate` 检查结构：每条边都命名其因子确实声明的通道，
没有孤立的东西，悬空的输出会被报告。这是一个独立的、可选的步骤。

`connect!(...; coupling, detach=false)` 接受全部四种内建耦合。
`factor!(...; freeze=(:encoder,))` 固定一个子树，多个元组路径固定多个，
`freeze=:all` 固定整棵树。被固定的坐标图梯度为零
且没有优化器状态；对输入的导数被保留。`isfrozen=true` 为本次运行固定全部
参数；`islearnable=false` 把一个内在不可训练的因子从 `learnable_factors` 中排除。被固定的可学习因子仍留在该候选列表中。

边是**有向的**，方向限制了哪些消息是合法的：

| 方向 | 因子可以 |
|---|---|
| `Bidirectional()` | 既发送又接收 |
| `Emitting()` | 只发送（数据钳制） |
| `Absorbing()` | 只接收（一个损失） |

## 两个无环性概念

不要混淆它们：

| 谓词 | 关于 | 判定 |
|---|---|---|
| `istree(g)` | **无向**图 | 消息传递是否**精确** |
| `isdag(g)` | **有向**多重图 | 该图是否与 Lux 兼容 |

它们相互独立。

## 运行推断

```julia
marg, report, st, store = infer!(g, tree_schedule(g), ps, st)
```

`marg` 是以变量名为键的边缘信念 `NamedTuple`；`report` 说明消息
是否收敛；`store` 保存消息，也就是自由能函数所读取的东西。

调度：`tree_schedule`（树上精确）、`flooding_schedule`（通用、迭代）、
`forward_backward_schedule`（链——Kalman/RTS 平滑器）、`SequentialSchedule`。

除非以 `factor!(b, name, f; rule = MeanField())` 添加，因子节点用信念传播计算其消息。这样的节点在其他变量当前边缘上发送 ``\exp \mathbb E_q[\log f]``
（`mean_field_message`，由因子实现）。与信念传播节点混合即为 Riegler 等人（2013）的 BP/平均场混合方案。
[`hybrid_schedule`](@ref) 由这些规则构建迭代（每个信念传播簇
围绕平均场节点扫掠，后者再轮流更新），`propagate!` 把它跑到以边缘度量的
不动点；手写的 `SequentialSchedule` 也可以。图自由能即那篇
论文的合并自由能，式 (17)：平均场节点贡献 `mean_field_energy`，即其在
边缘乘积下的平均能量，而变量的计数数只统计信念传播
邻居。

另外两个规则处理消息离开高斯族的因子，比如消息是混合的切换
因子。[`ExpectationPropagationRule`](@ref) 发送按 EP 方式投影的
信念传播消息：目标的腔乘以该消息，矩匹配到一个高斯，再除以腔（[`ep_message`](@ref)）；没有
正常腔的更新被跳过，图迭代到不动点，其自由能
（按信念传播的方式计数）在该处平稳。[`MixtureReduction`](@ref)`(M)` 保留
混合：混合输入被精确展开（[`mixture_message`](@ref)，由
Lenticulum 的线性与切换约束因子实现），消息经 Runnals 合并被归约到 `M` 个
分量（[`reduce_message`](@ref)）。在一条切换链上，预算让答案从假定密度滤波
移动到精确后验；这样的节点没有自由能。

[`cluster`](@ref)`(g, name, factors)` 把若干因子节点替换为一个内部做精确推断的节点：
其离散状态被枚举、连续变量被消去，适用于把自身表述为
带高斯噪声与结果权重的残差的因子（[`cluster_form`](@ref)：约束因子与高斯或分类先验）。在外部它是一个带精确
消息与闭式局部自由能的因子；[`cluster_parameters`](@ref) 重排
参数，[`cluster_marginal`](@ref) 读取其内部变量。整个模型放进一个
聚类即精确（其自由能是数据的 ``-\log p``），而把一个混合变量与其
开关聚类，就给了它普通信念传播所缺的自由能。一次调用可以建多个
聚类，用 `params` 绑定（一个模型的每个数据点一个）；
[`overlap_groups`](@ref) 按 Lenticulum 的 `switch_overlaps` 给开关分组，如同 E7 所做，
而 Lenticulum 的 `partial_sums` 把 E7 的每组部分和作为一个编辑加入。
[`TableFactor`](@ref) 是跨若干离散变量的固定因子；其 `-Inf` 条目把它们
绑在一起（一个开关的结果到一个聚类标签），聚类节点在其高斯部分之前丢弃被它们
排除的指派。在盘子上，`cluster(g, plate, name, factors)` 为每个
副本建一个绑定的节点并保留盘子，绑定的聚类节点随后共享其消息与
自由能的工作；[`as_plate`](@ref) 把编辑过的图的盘子还给它。一个因子的
系数与噪声可以依赖其结果（每类指派一个精度，如
Lenticulum 的 `RegimeFactor`），而 [`as_cluster`](@ref) 把单个因子变成自己的聚类节点。

建好的图可以作为 builder 打开来编辑：`GraphBuilder(g)`，然后按名字 `variable!`、
`factor!`、`connect!`、[`remove_factor!`](@ref)、[`remove_variable!`](@ref)、[`disconnect!`](@ref) 与
[`replace_factor!`](@ref)，最后 `build`。[`transfer`](@ref) 把两图共享的边的消息
搬进新图的存储，作为热启动。`lib/Lenticulum.jl/examples/structure_edits.jl`
以此方式在开关接线上跑一个贪婪结构搜索，以精确自由能评分。

可以传点而非信念。`GibbsSampler(g, sampled)` 从命名变量（例如离散开关）的精确
条件分布中抽取，其他变量在抽出的被钉住（`pin!`）的情况下由信念传播积分掉。`SampleBuffer` 保存样本，用
`WindowFilter` 或 `DecayFilter` 加权，忘记早于若干参数步的样本
（`advance!`），并报告逐分量的能量矩、每个因子的残差均值与完整
协方差，以及 Monte Carlo EM 梯度（`sample_gradient`：每个样本一次推断，再取固定信念的梯度）。

## 结构因子

数据、先验、损失与优化器在这里都是因子，而非专门的机制：

`DataFactor`、`InputFactor`（每次调用时给的数据，[`with_data`](@ref)）、`PriorFactor`、`LossFactor`、`RelayFactor`、`OptimiserFactor`，以及更新
规则 `GradientDescent`、`Momentum`、`Nesterov`。

## 自由能

`scalar_free_energy`、`bethe_free_energy`、`factor_free_energies` 与
`variable_corrections` 计算图的目标——逐因子能量之和加上逐
变量的熵修正。在收敛的线性高斯树上它等于精确的
负对数边际似然；带环的图使用 Bethe 近似；见[入门示例](@ref getting-started)。

`uses_cavity(factor)` 默认为 `false`；只要
`local_free_energy` 读取传入的变量到因子消息，就把它实现为 `true`。所有图自由能入口
对这些因子上的 `Emitting()` 边抛出 `ArgumentError`，指明
因子、通道与变量并建议 `Bidirectional()`（LP-014）。`Absorbing()` 或
`Bidirectional()` 边上缺失的消息保留其既有行为。`PriorFactor` 与
`LossFactor` 返回 `true`；`DataFactor`、
`RelayFactor` 与 `OptimiserFactor` 的恒零局部自由能保留 `false`。

`combine_with_overlap(c,d)` 为分类与高斯对返回合并后的信念与对数重叠。高斯的第一个参数必须正常；
只依赖自身的反常第二参数允许到加性常数。不相交的分类支集返回
`(c,-Inf)`。混合权重与 AlgebraicFactors 的同伦扩展使用这条公开规则。

## 参数步

在推断填好了传入消息之后：

```julia
using DifferentiationInterface, ADTypes, ForwardDiff
ad = AutoForwardDiff()
grad = LenticulumCore.free_energy_gradient(store, g, ps, st; ad)
ps, st, optstate = parameter_step(store, g, ps, st; ad, rule=GradientDescent(0.01))
# 后续步请传 optimiser_state=optstate（Momentum/Nesterov 需要）。
```

目标是标量化的局部自由能之和，信念固定。
在该约定下 Bethe 变量修正的参数导数为零。
只有可学习的因子被更新。推断调度与 `OptimiserFactor` 保持
分离；没有梯度穿过可变的推断调度传播。
LuxFactor 需要 `residual=true` 才能在该模式下从端点评分学习。
ImplicitLayers 的 AD 测试拟合一个已知的 ODE 系数，并用
ForwardDiff 与 Zygote 检查 Nesterov 前瞻
更新。对角参数驱动器还有
带状态的 SciML 端点闭式测试，覆盖 ForwardDiff、Zygote、
Mooncake 与运行时活动的 Enzyme 反向。NeuralODE 因子选择开启
`state_policy=:fixed`，在每次求解中保持传入 Lux 状态为常量，并由一次
最终端点求值获得返回状态。因子在求微分之前验证其
求解器/后端组合；已测试的求解器与受护栏保护的 Kvaerno3/InterpolatingAdjoint
限制见 `ImplicitLayers` 包页。这扩展了端点覆盖而不改变调度导数。

## 图调度伴随（LP-002 批次 C）

对 Exact/Pathwise 边，有限重放现在支持顺序、树、
前向/后向、flooding 与残差调度，包括 `damping`：

```julia
grad = LenticulumCore.free_energy_gradient(store, g, ps, st;
    ad=AutoForwardDiff(), schedule=flooding_schedule(g), nsweeps=20, damping=0.3)
```

重放从空消息开始。Flooding 每次扫掠读取一个快照。
残差重放在一次参考遍历中记录所选的任务序列，然后
对那个固定序列求微分。这是已实现分段调度的导数；argmax、并列与收敛决策没有导数。
原始的 Zygote `infer!` 规则也重放其实际的次数/选择与阻尼。
得分估计保留单次无阻尼静态扫掠的限制。

在收敛的 BP 根处，可选择开启消息空间的隐式伴随：

```julia
using Zygote
grad = LenticulumCore.free_energy_gradient(store, g, ps, st;
    ad=AutoZygote(), schedule=flooding_schedule(g), adjoint=:implicit,
    maxsweeps=1000, tol=1e-10, damping=0.0,
    linear_solver=:dense, linear_tol=1e-10, linear_maxiter=1000)
# linear_solver=:gmres 选择免矩阵 GMRES。:krylov 别名仍可用。
# parameter_step 转发同样的关键字。
```

参考调度从空消息找一个根；`nsweeps` 只控制
未展开的驱动器。隐式映射是带外向阻尼的同步 BP。
它求解 `(I-DT)'λ = ∂L/∂m` 并返回 `∂L/∂ps + (Dps T)'λ`，`L` 中包括 Bethe
修正。这要求可微分的局部根与可逆的
`I-DT`；压缩映射即可。收敛对每条 BP 行检查，每次
线性求解都检查其原始残差。这些检查不证明
唯一性或条件数良好。

对角/detach 边保持其合法的有向更新行为常量：其消息
变差在线性方程组中为零。被固定的参数坐标被
钉住，而穿过因子的消息导数存活。混合切断时，
它与切断重放在导数收敛时的极限一致。
仅限 Exact/Pathwise，配 CPU 实数值的
Dirac 或高斯消息（稠密或对角精度）与递归为空的消息状态。测试了
参考差分、ForwardDiff 与 Zygote。
原生 Enzyme/Mooncake、隐式得分采样、设备坐标、演化的
消息状态与高阶图伴随不受支持。

稠密求解存储二次的消息 Jacobian，分解代价为立方。GMRES 避开该矩阵，
至多保留 30 个 Krylov 向量，对每个转置乘积用一次
后端梯度。对 ForwardDiff 该梯度仍随消息维数增长。两种
方法都要付出参考推断与函数式存储拷贝的代价；都不对参考迭代求微分。
有限重放保留其随扫掠增长的 tape/拷贝代价。

`lib/MyceliumLearning.jl/test/graph_adjoint.jl` 提供稠密高斯树 oracle、
重收敛的带环 Bethe 差分与未展开的收敛测量。
`graph_adjoint_devices.jl` 在 Float32/Float64、禁用标量索引下测试新的重放，配对角高斯 JLArrays；
隐式设备调用拒绝两种线性求解器，因为坐标适配器仅限 CPU。不声称任何硬件
GPU 结果。LP-002 与实现笔记记录了测量结果及
原生后端与度量/散度的复现脚本。

## 盘子：许多观测，共享参数

盘子把一个模板在一张图里复制到观测上。其中的因子是**绑定**的：
每个副本读 `ps` 的一个条目，其梯度是各副本之和。模板未
声明的名字是盘子外的节点，被每个副本共享。

```julia
b = GraphBuilder()
plate!(b, :obs, N) do p, i
    variable!(p, :z, k); variable!(p, :x, d)
    factor!(p, :prior, GaussianPrior(:z, zeros(k), Matrix(1.0I, k, k)))
    factor!(p, :lik, LinearConstraintFactor((x = d, z = k), d; noise = 0.7))   # ps.lik，共享
    factor!(p, :data, DataFactor(:x, X[:, i]))
    connect!(p, :prior, :z, :z); connect!(p, :lik, :z, :z)
    connect!(p, :lik, :x, :x; direction = Absorbing()); connect!(p, :data, :x, :x; direction = Emitting())
end
g = build(b)                                  # 节点 :z[1], …, :z[N]; parameter_keys(g) == (:prior, :lik, :data)
sched = plate_schedule(g)                     # 每个模板任务一次作用于全部副本
_, st = propagate!(MessageStore(g), g, sched, ps, st)
```

盘子外也可以绑定任何节点，用 `factor!(b, name, f; params = key)`。绑定的节点
需要相同的因子类型与 `freeze`。`plate_schedule(g, replica_tasks)` 把为副本 1 手写的
调度提升；含平均场节点的模板默认获得其 [`hybrid_schedule`](@ref)。盘子调度的一次扫掠给出
同样任务逐个运行的消息。存储把每个模板边的消息保存为
一个 [`BeliefBlock`](@ref)（高斯信息向量作为 ``d \times N`` 矩阵配共享精度，点作为矩阵）；读 `store.to_variable[e]` 仍返回该边的
消息。因子通过 [`factor_messages`](@ref) 在块上计算一组消息，通过 [`local_free_energies`](@ref)、[`factor_beliefs`](@ref)
与 [`belief_free_energies`](@ref) 计算盘子的自由能与梯度；`LinearConstraintFactor` 与 `GaussianPrior` 实现了它们，
`SwitchingConstraintFactor` 也实现了，其发给结果的消息作为一个
[`CategoricalBlock`](@ref)（1000 个点上的高斯混合 E 步：约为闭式解的 2.3 倍），
其混合消息作为一个 [`MixtureBlock`](@ref)；期望传播节点的
盘子把其 site 作为一个块发送（[`ep_block`](@ref)）。

## 已知缺口

- `combine` 是部分的：粒子可被一个密度或
  `AbstractPotentialBelief` 重加权。`LogPotentialBelief` 包装一个可调用的对数密度；两个
  势以对数密度相加合并。两个粒子云仍无法直接
  合并。高斯、分类与混合和任意势的乘积会抛出异常而
  非重采样；结构化的信念对保留其显式规则。
- 势的距离比较可调用对象的同一性（否则为 `Inf`）；对势做阻尼是
  一个可通过 `can_damp` 检查的空操作。
- 盘子对高斯、点、分类与混合消息做批处理（因子分析：在 ``N = 1000`` 时约为手写
  E 步的 9 倍；高斯混合的 E 步约 2.3 倍；
  `blocks.md`），块上的期望传播节点同样。精度各异的混合、其他信念与 `MixtureReduction` 节点逐副本运行。
- 边缘是高斯混合的信念传播图没有自由能（没有闭式的混合熵），除非那些变量在聚类节点
  内部；`MixtureReduction` 节点也没有。聚类节点枚举其离散状态（至多 ``2^{16}``）且只接受条件线性高斯的因子。
- 在耦合驱动器中（`adjoint = :implicit`、非对角耦合），所有边都被切断的因子
  被固定在其信念上，如同默认驱动器（LP-021）；部分边被切断、部分未切的因子
  在其消息处被求微分，切断的为常量。
- `free_energy_gradient` 与 `parameter_step` 把每个因子的信念固定（包络
  梯度，在信念传播不动点处精确），仅对实现了
  `factor_belief` 的因子：Lenticulum 的高斯、约束与切换因子，以及 AlgebraicFactors 的
  环面与一次多项式因子。其他因子（神经与扩散的）保留
  固定消息导数，它只在点消息下精确，否则给出警告（LP-020）。
- 含 `MeanField()` 节点的图有 Riegler 等人（2013）式 (17) 的合并自由能
  （L-SPEC-005），`parameter_step` 可以训练它们；穿过推断的微分
  （非对角耦合、`adjoint = :implicit`）与样本缓冲仍拒绝它们。
- 带环的消息传递没有收敛保证，`report.converged` 只意味着
  *消息*停止了移动，不代表答案正确。

## 博弈量与一致性

Data 与 Relay 的博弈自由能与熵为零。Prior 支持精确的 Dirac 与
分类博弈；任意的高斯 `nlogp` 期望仍抛出异常。Loss 是一个终端
博弈：把每个通道作为点或 Dirac 传入命名观测 `y`；其熵
为零，形状与损失一致。Optimiser 是更新规则，两个博弈方法都抛出
`ArgumentError`。结构因子使用 `test/conformance.jl` 中的共享检查器：
发射因子的直接消息（Relay 的两个方向）、Optimiser 的显式逐点/博弈退出与 Loss 的 sink/消息/逐点退出。其受支持的博弈
方法以选项 1 与 `local_free_energy` 比较。

## 有限调度梯度与直通值

```julia
connect!(builder, :model, :out, :y; coupling=ExactCoupling(), detach=false)
factor!(builder, :encoder, encoder; freeze=(:pretrained,))
grad = free_energy_gradient(store, graph, ps, st;
    ad=AutoForwardDiff(), schedule=tree_schedule(graph), nsweeps=1)
```

对角默认把每个因子的信念固定（LP-020）：对实现了
`factor_belief` 的因子（包括 Lenticulum 的高斯因子），它是固定后验的 EM
导数，且在不动点处是 Bethe 自由能的梯度。其他选择从空消息重放，带显式的
有限扫掠数。一条导数路径只有当每个穿过的附件允许时才存活：
exact/pathwise 保留其局部 Jacobian，diagonal 把它切断，detach 覆盖一切。
Pathwise 支持 Dirac 与解析的高斯矩传播；其他有信息的
族抛出异常。Exact 对迭代求微分（包括 Bethe 修正），但不
承诺带环图中收敛/精确的推断。

支持静态的顺序/树/前向后向调度与 DI 的 ForwardDiff/Zygote 或参考
差分。反向 `infer!` 重放其实际实现的静态扫掠数且阻尼
为零。状态/报告没有余切。Flooding/残差重放、其他调度
后端与 GPU 不受支持。重放的存储/拷贝随任务数乘边数增长。

`ScoreFunctionCoupling(; baseline=nothing)` 支持在全吸收因子上的采样终端高斯/分类
消息，一次扫掠。请提供显式的 `rng` 与
`nsamples >= 2`；`GradientEstimate` 含 `.value`、逐分量的 `.standard_error`
与 `.nsamples`。其目标是期望的终端点代价加上其他解析的局部/Bethe
项；采样终端 Dirac 并不估计分布熵。
分类概率必须严格为正。基线是一个固定的有限标量。Score `parameter_step` 返回四个条目，
包括估计；确定性步保留 `(ps_new, st_new, optimiser_state)`。
耦合步提交第一个副本的推断状态加一次局部能量推进；
其他副本不累积状态变化。双向的得分采样抛出异常，因为用样本替换 BP 密度会改变
自由能目标。混合的终端得分与上游解析/切断规则可组合。

`StraightThroughFactor(round, identity)` 有 `(:in,:out)` 通道，前向为舍入值，
恒等输入 Jacobian，局部代价为零。其固定的可调用对象接受标量/数组输入。
支持 ForwardDiff 与 ChainRules 反向模式；图导数入口
拒绝其他后端，包括前向函数的差分。

这些类型与函数列在 [API 参考](@ref mycelium-api)的[梯度耦合](@ref mycelium-api-couplings)下。


## 设备图梯度

JLArrays 测试覆盖 Float32/Float64 下 Dirac 与对角高斯消息的
ForwardDiff/Zygote 静态重放：exact/pathwise/diagonal 耦合、detach、
子集/全部 freeze、原始静态推断 AD 与 `parameter_step`。活动坐标
辅助器使用设备 gather 与广播掩码。GradientDescent/Momentum/Nesterov
把配置系数转换为设备参数精度；CPU 规则照旧。终端对角高斯的
得分估计与标准误在共同宿主 RNG 抽样批量拷贝到
设备后与 CPU 一致。稠密高斯设备、
分类得分设备、其他调度后端与硬件 GPU 仍未测试。


显式后端重放中的隐式 DEQ 消息使用 IFT 求解，包括带空状态的
反向输入消息。DEQ 与 Euler 的两个消息方向都有
非零下游损失的测试；原始的 Zygote 重放也会选择隐式规则。
对 ForwardDiff 的隐式图，请使用显式的 `free_energy_gradient` 驱动器，
而不是依赖原始 `infer!` 去选择 IFT。带非空 Lux 状态的反向输入 DEQ 重放被拒绝，因为原始穿线与固定状态的 IFT 不同。

原始的 ForwardDiff DEQ 消息现在拒绝带对偶值且未注解的求解，抛出
指向显式图梯度驱动器的 ArgumentError，防止意外的
求根迭代微分。普通的原始消息不变。


既有的 GaussianFactor、GaussianPrior 与 GaussianComposite 重放适配器
也接受该后端上下文，保留其函数式的矩阵求逆
公式与闭式的 CPU 边际似然梯度检查。
