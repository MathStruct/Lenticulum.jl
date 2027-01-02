#implementation

> 显式的有限调度导数、逐边割、参数子集冻结、终局得分估计器与一个独立的直通因子。对角默认把每个因子的信念固定（自 LP-020，2026-11-01；此前固定的是腔）。受支持的域与限制在下文明确。

> 来源：原始实现；AutoBayes Definition 29 与 Remark 30；代码：
> `gradient_couplings.jl`、`free_energy.jl`、`graph.jl`；测试：
> `lib/MyceliumLearning.jl/test/gradient_couplings.jl`、`test/gradient_couplings.jl`。
>
> 文献：[[Bibliography#^stclere2025autobayes|St Clere Smithe & Perin 2025]]
>
> 理论（CT-ML wiki）：[Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Automatic Differentiation of Expected Values](https://mathstruct.org/CategoryTheory-ML-Wiki/Automatic-Differentiation-of-Expected-Values)

## API 与域（2026-10-27）

`connect!(...; coupling=DiagonalCoupling(), detach=false)` 标注一次因子-端口连接，两个消息方向均包含在内。`factor!(...; freeze=())` 接受 `:all`、一条子树路径 `(:encoder,)`，或多条路径 `((:encoder,), (:decoder, :bias))`。元组分量可用整数索引。缺失路径在提供 `ps` 时抛出异常。

`free_energy_gradient(store,g,ps,st; ad, schedule, nsweeps=1)` 在每条边都是对角时保留旧的固定存储驱动。否则它对指定调度的一次全新空存储重放求导。提供的存储不是推断历史的记录，也不被重放。顺序、树、forward/backward、
flooding 与残差调度都受支持，包括 `damping`（下面 batch C 的契约）。一次有限展开计算那次迭代的导数，包括局部自由能和 Bethe 变量修正。它不是不动点导数，也不保证在带环图中精确推断。

参考差分、DI 的 `AutoForwardDiff()` 与 `AutoZygote()` 在测试过的标量/数组
Dirac 与 Gaussian 情形下受支持。其他调度后端和非正扫掠次数会抛出
`ArgumentError`。现有的对角驱动保留其 LP-002 因子后端支持。

## 混合 Jacobian

将每个被调度的消息表示为较早消息和参数的函数。一条 Jacobian 路径是其局部
Jacobian 的乘积，不同路径相加。在每个被跨越的边界处：

1. `detach=true` 使整个边界的导数为零，与耦合无关。
2. 对角把该消息固定在参考值。局部显式参数导数保留；经该消息进入的导数被丢弃。
3. 精确耦合保留所计算信念表示的完整导数。
4. 路径耦合保留 Gaussian/Dirac 表示的导数。Gaussian 矩按解析方式传播：这是
   Rao–Blackwell 化的 Gaussian 重参数化规则，不对随机数生成器求导。其他信息性分布族会抛出异常；允许无信息的恒等消息。
5. 得分耦合将一个进入的终局 Gaussian/类别分布替换为固定的采样 Dirac，并加上按其终局因子代价加权的密度得分。

因此，同时跨越精确和路径边界的路径会保留；跨越对角或 detach 边界的路径会被切断。这是在调度层面实现 AutoBayes Definition 29 中省略的块，而不是单个全图开关。每个因子-端口连接都是一个边界：一个因子-变量-因子连接有两个连接，若要得到所需导数，两者都必须允许。

## 得分估计

`ScoreFunctionCoupling(; baseline=nothing)` 用固定的有限标量基线（省略时为零）。需提供显式的 `rng` 和 `nsamples >= 2`。样本在 AD 之外抽取；每个被求导的重复包含直接损失导数和
`(reference_terminal_loss - baseline) * (logq - reference_logq)`。该得分项计入依赖参数的概率，包括类别消息。基线与参数及当前抽取都无关，因此其期望得分为零。

该实现支持一次扫掠，且终局因子的端口全部是 `Absorbing`。类别概率必须严格为正；支集变化的边界没有给定导数。被采样终局因子中对同一变量的重复端口需要联合采样规则，否则抛出异常。双向采样会用粒子替换 BP 密度与熵并改变目标，因此被拒绝。不支持的采样器或密度会抛出异常。估计的目标是这些被采样消息下终局**点**代价的期望，加上其他解析局部项与 Bethe 变量修正。将终局分布替换为 Dirac 不会估计其熵。多个终局得分边可以与上游的精确/路径/对角边界共存。

`GradientEstimate.value` 与 `.standard_error` 具有 `ps` 的形状，并包含逐分量样本标准误和 `.nsamples`。得分的 `parameter_step` 返回包含该估计的第四项；确定性步保留其三项。不对采样值声称置信保证或精确性。带耦合的参数步提交第一个重复的推断及一次局部能量状态推进；其他重复从同一初始状态出发，不累积状态更新。对角步保留其此前固定存储的状态推进。

## 冻结与直通值

`islearnable=false` 标记一个本质上不可训练的因子；`isfrozen=true` 为本次运行钉住全部参数而不改 `learnable_factors`。两者都保留输入导数。图局部的
`freeze` 选择参数子集。被冻结坐标的图参数梯度为零，且在优化器向量中没有对应项；完全被钉住的因子没有优化器键。前瞻和更新只在其余坐标上进行。输入余切仍穿过该因子，即使所有参数都被钉住时也如此。

部分坐标被冻结的因子由 `_replace_active` 根据其参考值和活跃坐标重建。
ForwardDiff 下，活跃坐标是对偶，冻结坐标是 `Float64`，重建向量取它们的提升类型：I29（2026-11-21）之前它是 `Vector{Real}`，而 `GaussianFactor` 秩检查中的 `svdvals` 拒绝它，因此带 `freeze = (:b,)` 的重放在 ForwardDiff 下会抛出异常，而 Zygote 和参考差分正常。测试：
`lib/MyceliumLearning.jl/test/gradient_couplings.jl`（"I29"）与
`lib/Lenticulum.jl/test/coupled_keys.jl` 的冻结键种子用例，其中 ForwardDiff 与
Zygote 现在一致到 1e-16。

`StraightThroughFactor(forward,surrogate; channels=(:in,:out))` 是一个无参数的有向因子，局部博弈代价为零。其消息是前向值，带代理输入 Jacobian。这两个可调用对象都是接收单个标量或数组输入的固定函数。核心的 `straight_through` 具有使用代理拉回的 ChainRules 反向规则，以及保留代理对偶偏导数的 ForwardDiff 扩展。其他图导数后端（包括参考差分）会抛出异常：`round` 的差分无法恢复恒等代理。任意外层 AD 调用都必须选择受支持的后端。

## 验证与困难

测试独立推导了线性链导数与 Gaussian 边际似然导数。它们检查割、混合边界、子集/全部冻结、可学习性、优化器状态、类别/Gaussian 得分均值与方差缩减，以及
round 与恒等代理的导数同代理差分比较的结果。

遗留的对角梯度固定的是**腔**而非完整的因子后验。Gaussian 的
`local_free_energy` 从这些腔和自身参数重新计算其后验。因此，即使在 BP 解处，它也与真正的 EM 不同。Gaussian 测试单独推导该局部导数，并检查真正的固定后验 EM 等于边际似然导数（包络恒等式）。保留这一区分是为了兼容，而不是把遗留结果称为 EM 梯度。

穿过可变推断存储的反向 AD 会造成别名余切累积；重放使用带有已复制消息向量的不可变存储。图结构与冻结索引是常数。普通的 `infer!` 反向规则重放其实际执行的扫掠次数与任务选择，忽略状态/报告的余切；它不对收敛决策求导。图描述（含其中存储的数据）在反向规则中固定；通过参数树暴露一个可微分的来源。不声称提供任何图/数据余切接口。Gaussian 调度消息使用函数式矩阵求逆，`belief_cov` 具有逆矩阵拉回，避免 Cholesky 求逆的原地改动。普通推断算术保持不变。Gaussian 联合精度组装现在保留提升后的元素类型。

重放每个任务保留一条消息（一个版本，下面的 I17），不逐任务拷贝；Zygote 下其反向为 O(tasks × degree + edges + keys)。I17 之前它逐任务拷贝一条边大小的向量，对 K 个任务、E 条边是 O(K E)。前向模式的代价也随参数维度增长。可选启用的隐式图伴随在 [[graph_adjoint]] 中。不声称支持通用设备、高阶得分规则或随机求解器求逆导数。

### LP-002 batch A 终点状态策略（2026-10-27）

NeuralODE 因子可以选择启用 `state_policy=:fixed`：每次求解时使用恒定的输入 Lux 状态，并进行最后一次终点更新。现有的对角图参数梯度与 `parameter_step` 驱动使用该因子的策略和固定状态子树。`lib/ImplicitLayers.jl/test/lp002_batch_a.jl` 用
ForwardDiff、Zygote、Mooncake 与 runtime-activity 的 Enzyme 反向，将这些梯度与依赖状态的仿射闭式进行核对。默认的求值状态穿线保持不变；状态导数、调度重放后端与图伴随子范围不变。[[flow]] 记录求解器/后端限制。

## LP-002 batch B 设备重放（2026-10-27）

`lib/ImplicitLayers.jl/test/device_arrays.jl` 把有限静态重放扩展到
JLArrays Float32/Float64，禁用标量索引，用 ForwardDiff/Zygote。Dirac 与对角 Gaussian 消息覆盖精确/路径/对角耦合、连接 detach、子集/全部冻结、原始静态 `infer!` AD 与参数步。一个二次终局因子具有闭式 Gaussian 期望：其中包含其方差项，也包含图的 Bethe 变量熵修正。只比较终局期望会在这个暴露图中遗漏一个精度导数。

活跃坐标的收集操作一次上传宿主整数元数据，并使用设备数组索引。冻结替换从拼接的旧坐标和活跃坐标中收集；掩码和钉住操作进行广播。整数元数据没有切向量。此前的标量宿主推导式同时破坏了重放和对角步。

终局对角 Gaussian 得分测试使用显式宿主 RNG，把噪声批量拷到设备，并使用共同抽取与 CPU 上的梯度估计和逐分量标准误比较。这里测试的是有限估计器，而不是其统计收敛或原生 GPU RNG。设备 Gaussian 密度和熵使用逐元素代数。稠密 Gaussian 消息因子分解、类别得分的设备支持、非终局得分规则、其他调度/后端与硬件 GPU 不在本次覆盖范围内。Enzyme/Mooncake 重放继续抛出后端错误。

原始推断还暴露了一个元组/向量余切不匹配，发生在最终重放消息向量通过展开转换为
`Any[...]` 的时候。普通的向量拷贝保留向量切向量表示。设备 Gaussian 收敛距离会剥离对偶（报告是元数据），并使用类型化归约初值；Float64 初值无法容纳 Float32 对偶的最大值。将池化的对角 Gaussian 消息与解析的池化均值、方差和熵导数核对。

### 隐式消息选择其导数后端

重放现在把 `ad` 作为常数上下文带进 `_gradient_message`。ImplicitLayers 的
DI 扩展使 DEQ 消息通过 `solve_state/solve_input` 使用该后端，因此非零下游图损失使用 IFT 原语，而不是根迭代 AD。普通推断与对角（固定信念）训练保留其原有的原始/默认行为。原始的 ChainRules 推断重放器使用同一个钩子，并带有一个选择
AutoZygote 的反向模式哨兵。

设备测试将 DEQ 和 Euler 流的两个消息方向、图梯度及参数步与稠密闭式核对；原始 Zygote 静态推断也被核对。隐式 `infer!` 上的原始 ForwardDiff 不是自动的
IFT 接口：如需显式选择后端，请使用
`free_energy_gradient(...; ad=AutoForwardDiff(), schedule=...)`。具有非空
Lux 状态的反向输入 DEQ 重放会被拒绝：其普通求逆会穿线求值状态，而显式 IFT 方程固定它。前向状态的 DEQ 消息保留固定状态求解。不引入通用图不动点伴随或新的原生重放后端。

原始 ForwardDiff 的 DEQ 消息现在会拒绝对偶值的无注记求解，并抛出指向显式图梯度驱动的 `ArgumentError`，以防止意外的根迭代求导。普通原始消息不变。

后端上下文迁移还包括顶层的 GaussianFactor、GaussianPrior 与
GaussianComposite 特化。它们原有的矩阵求逆公式仍保留为重放路径；漏掉新参数会绕过这些规则，并在第一次完整 CPU 回归中暴露 Cholesky 求逆的原地改动。现有的顶层闭式边际似然 oracle 检测到了这一失败。

## Batch C：实际实现的调度（2026-10-28）

`free_energy_gradient(...; schedule, nsweeps, damping=0.0)` 从空消息出发，恰好对那个有限计算求导，可使用参考差分、ForwardDiff 或 Zygote。全对角默认仍使用其固定存储偏导数。`adjoint=:implicit` 显式选择 [[graph_adjoint]] 中的收敛消息方程，包括全对角图。

顺序/树/forward-backward 任务读取此前的全部更新。flooding 在每个扫掠边界捕获一个存储快照：每个候选读取该快照，而函数式 Lux 状态按任务顺序穿线，如同普通的 `sweep!`。残差调度在 AD 之外运行真正的优先级执行器，按顺序记录每个被提交的任务（含平局裁决与提前退出）。重放随后使用相同初始状态执行**那个固定序列**。仅用于探测的状态更新会被丢弃，如同普通残差调度。因子不得修改输入状态或隐藏随机性/副作用：重放假设因子求值是确定性的函数式求值。原始的 ChainRules
`infer!` 规则在其参考遍历中记录残差选择。其现有规则在每个任务后对状态执行 detach，不返回状态/报告余切。参数驱动与之前一样，在其有限计算中包含函数式状态依赖；因此，对有状态因子，这两个状态契约不同。

这是**实际实现的调度**——一个分段定义的计算——的导数。任务选择、收敛计数、消息族与极性分支在求导期间固定。在残差平局或停止阈值处，它是所选分支的导数，而不是 argmax 的导数，也不保证受扰推断会选出相同任务。残差测试的参考差分也会冻结所记录的序列。重收敛差分是隐式路径的另一个 oracle。

对每个 `:to_variable` 更新，先计算候选，然后仅在存在旧消息且 damping 为正时恰好调用一次 `damp(candidate, old, 1-damping)`。变量到因子的池化不进行阻尼；不支持的信念阻尼仍是可检查的普通空操作。测试了 Gaussian 典范参数和数值 Dirac。设备阻尼权重转换为载荷精度以避免 Float32 加宽；CPU 原始算术不变。得分估计器仍限于一次无阻尼静态扫掠。

`test/graph_adjoint.jl` 将带环和树 Gaussian 重放与普通推断及固定序列差分对照，覆盖精确/路径耦合、阻尼与原始 Zygote 推断。
`test/graph_adjoint_devices.jl` 使用禁用标量索引的 JLArrays 检查 Float32/Float64
对角 Gaussian 树/环重放，并与同一组记录运算的 CPU 导数对照。这是模拟，不是硬件
GPU 验证。隐式坐标适配器仅限 CPU。带耦合的驱动将 `:krylov` 作为隐式伴随的 `:gmres` 别名转发（见 [[graph_adjoint]]）。

Enzyme/Mooncake 重放仍明确拒绝。独立复现脚本
`lib/MyceliumLearning.jl/examples/lp002_replay_backends.jl` 绕过该守卫，使用
runtime-activity 的 Enzyme 模式和 Mooncake 探测实际实现。Mooncake 在最小
Dirac 探针上成功，但在 `_improper_check` 的 `try/catch` 处的 Gaussian
Bethe 熵上失败。Runtime-activity 的 Enzyme 前向在 `messages_into` 中失败；反向在 Base 的 `setindex_widen_up_to` 中失败。带日期的 LP-002 小节记录版本与命令。公开后端守卫保留；不能由 Dirac 探针或因子局部终点规则推断出任何通用原生后端支持。

## 固定信念处被完全割掉的因子（LP-021，2026-11-02）

带耦合驱动的目标（`_graph_scalar`，被展开重放与隐式伴随的损失使用）在其消息处计算每个因子的局部自由能。边全为对角或 detach 的因子有常量消息，因此其参数导数是固定消息下的导数，而 LP-020 表明这不是自由能梯度：默认耦合下
`adjoint = :implicit` 在三变量树上的误差为 0.58，而任何一条 `ExactCoupling` 边都会使每个完全割掉的因子从默认驱动的固定信念梯度切换为该梯度。`_frozen_beliefs`
现在在参考消息处、AD 之外为这些因子计算 `factor_belief`，
`_graph_scalar` 在该信念处对 `belief_free_energy` 求导。有导数路径的因子和没有 `factor_belief` 的因子保持不变。`test/lp021.jl` 用中心差分检查全对角、一条精确边与全精确的情形。

## 混合割：耦合只存在于重放中（LP-021 选项 3，2026-11-04）

在不动点处自由能梯度就是包络梯度，与耦合无关；耦合只能改变一个不在其不动点的计算或另一损失的导数。因此，不带 `schedule` 的 `free_energy_gradient`
对具有对角、精确或路径耦合的图使用包络驱动（`_deterministic_couplings`；此前非对角边要求重放）。当图是**混合**的（`_mixed_cuts`：一条被割的边与一条被求导的边，两者都承载依赖参数的消息；数据因子的边与被观测变量的不算）时，`adjoint = :implicit` 在其收敛不动点返回包络梯度。在非混合图上仍保留隐式伴随，且其结果等于包络梯度（`test/lp021.jl`、`test/graph_adjoint.jl`）。带
`schedule` 的重放仍对重放的扫掠求导，并对混合图发出警告：在收敛处（LP-021
笔记有该表）将一条依赖参数的消息固定在被求导的消息旁边，会对自由能梯度产生
0.18–0.73 的误差。得分函数耦合与 `StraightThroughFactor` 保留重放语义。

## 按消息版本的反向模式（I17，2026-11-21）

**代价。**三条路径通过消息传递求导：展开重放（`_replay`、带 `schedule` 的
`free_energy_gradient`）、穿过 `infer!` 的 Zygote（`_functional_infer`，由
`infer!` 的 `rrule` 求导）与隐式伴随（[[graph_adjoint]]）。在 I17 之前，每条路径都是对任务的折叠，每个任务整体读取 `ps` 和消息存储，并逐任务拷贝存储（`_with_message`）。Zygote 下，一次读取会产生与其容器同样宽的余切（I16，
`passing.md` "The backward pass by key"），因此余切按 O(tasks × keys +
tasks × edges) 累加。`_functional_infer` 还会在折叠内重建每个键的钉住参数，每个任务按名称读取 O(keys) 次。

**所做的改动。**
- *一个任务读一个局部存储。*`_task_reads(g, t)` 说明一个任务读取什么：to-
  factor 任务读取其变量的 to-variable 消息；to-variable 任务读取其因子的
  to-factor 消息与其变量的 to-variable 消息（包括目标边，阻尼会读取它）。
  `_candidate` 在这些消息的 `_LocalStore` 上原样运行，其 `_EdgeSlice` 会对范围外的边抛出异常：这就是检查读取是否完整的方式。它取因子的参数和状态子树，而不是整棵树，返回新状态 `Some(state)`；不写状态的 to-factor 任务返回
  `nothing`。
- *重放是一个带一条规则的函数。*`_replay_forward` 是普通循环：任务 $i$ 写消息版本 $i$，一张表保存每个槽的活跃版本（没有则为 0），被缓冲（flooding）的任务读取其扫掠开始时槽的版本。状态按参数键版本化（初始状态使用负数），因此绑定因子共享版本。`_replay_run` 运行它；其 `rrule`
  （`MyceliumLearningChainRulesCoreExt`）逐任务获取拉回（`rrule_via_ad` 于
  `_task_step`，其模式保存折叠体所做的操作：detach 消息与 `infer!` 中状态的
  `stop_gradient`、割边上的磁带信念、重放中的得分项），然后逆序遍历任务：一个任务的消息获得其版本的累积余切，其拉回的输入余切加到各版本和它读取过的子树上。O(tasks × degree + edges + keys)。在无 AD、ForwardDiff 和参考差分下，该循环就是原始计算。`_reference_tape` 使用同一循环。
- *`_graph_scalar` 只读一次*，与 I16 以来的自由能相同（`_subtrees`、
  `_states`、`_local_stores`）；保留其两个 `sum`，因此其值逐位不变（`_sum_onto` 会重组：LP-073）。
- *`_pinned_parameters` 按位置处理*，键→节点的查找从 `_key_groups`
  （`_parameter_nodes`）只取一次；在 `_functional_infer` 中，它在循环外计算一次。

**首版之后的测量发现。**第一版（Codex，按上面的设计）使展开梯度变为线性，但
Krylov 乘积仍每翻倍增长 2.5–3.1×；反向是线性的，但 Zygote 拉回的前向不是。三个原因分别通过一次分配剖析（`Profile.Allocs`，在 61 和 241 个因子处）发现：
- `_subtrees` 的 I16 规则在特化于 `ps`（每因子一个字段的 `NamedTuple`）的代码里读 `getfield(ps, i)`；运行时的 `i` 使该读取代价为 O(keys)，因此规则的前向代价为 O(nodes × keys)：在 241 个键和 722 个节点处为 10.7 MB，原始计算为 0.1 MB。单独使用 `@nospecialize` 辅助器，或通过 `_IndexedTree` 读取，都会被内联回特化调用方；使用 `@noinline @nospecialize` 的读器（`_read_slots`）可降至 0.13 MB。该规则也服务于 I16 的自由能；
- `_same_message_layout` 这一检查会被 Zygote 追踪，并在运行时逐任务生成拉回（241 个因子处 139.8 MB 中的 45.6）；它与 `_check_pathwise` 现在标为
  `@non_differentiable`；
- `_graph_update` 中对任务的 `map` 捕获 `ctx`，其类型持有 `ps` 的类型；每个任务的动态分发调用随它产生 O(keys) 开销。逐任务的函数体现在是接收小参数的函数（`_update_part`），闭包捕获 `g`、阻尼和后端。展开重放本就逐任务传入小参数。

**实测。**`bench/coupled_scaling.jl`（Zygote 在 `state_scaling.jl` 的链上，每条边 `ExactCoupling()`，树调度，重放一次扫掠；取 3 次中的最优；"first" 是为新
`ps` 类型编译拉回的那次调用）。之前是 `3ff93526` 自己工作树中的代码，之后为本改动；同一脚本在同一机器上先后运行（日志：
`~/.cache/lenticulum/i17/`）。

展开重放，`free_energy_gradient(…; ad = AutoZygote(), schedule)`
（`clean-{old,new}-unrolled.log`）：

| factors | gradient before (ms) | gradient (ms) | allocated before (MB) | allocated (MB) | first call before (s) | first call (s) |
|---|---|---|---|---|---|---|
| 31 | 64.9 | 29.8 | 46.8 | 26.6 | 126.8 | 66.9 |
| 61 | 190.1 | 57.0 | 247.9 | 57.2 | 156.2 | 13.9 |
| 121 | 478.7 | 114.8 | 418.8 | 120.8 | 766.8 | 20.9 |

隐式伴随子，一次 Krylov 乘积（`_graph_map_dot` 在消息与 `ps` 上的 Zygote）与损失的 Zygote（`clean-{old,new}-implicit.log`）：

| factors | product before (ms) | product (ms) | allocated before (MB) | allocated (MB) | loss gradient before (ms) | loss gradient (ms) | first product before (s) | first product (s) |
|---|---|---|---|---|---|---|---|---|
| 31 | 53.4 | 19.7 | 42.9 | 22.1 | 37.0 | 15.3 | 79.8 | 31.4 |
| 61 | 178.7 | 38.9 | 168.1 | 44.5 | 100.8 | 28.7 | 106.3 | 8.0 |
| 121 | 747.2 | 76.4 | 699.3 | 89.6 | 361.6 | 56.8 | 588.1 | 16.7 |

改动后，每一列每翻倍增长 1.9–2.1×；之前梯度增长 2.5–4.2×，首次调用最高 5.5×。在 121 个因子处，展开梯度的速度是改动前的 4.2 倍，Krylov 乘积的速度是改动前的 9.8 倍。第一行的首次调用包括加载 Zygote。在 241 个因子处（`bench-final-*.log`，同一脚本，旁边有评审在运行），新代码的展开梯度为 273 ms、250 MB，乘积为 169 ms、181 MB；之前的代码（`unrolled.log`，旁边有其他运行在测量）展开梯度为 3.3 s、1.31 GB。参考差分每个坐标重放一次，仍为二次：之前 156 → 671 → 2 965 ms，之后 98 → 432 → 1 632 ms。

**测试。**
- `lib/Lenticulum.jl/test/coupled_keys.jl`（Codex，实现者的检查）：旧函数复制为 `_old_*`，并与新函数在随机树和环、flooding、残差和树调度、`nsweeps` 1–3、阻尼、detach 与对角边、绑定与冻结键、打乱的、缺失与多余的键上比较；比较值
  `==`，将 Zygote 与旧 Zygote 和 ForwardDiff 对照；状态版本和带种子的得分重放；坐标拉回的布局（稠密与对角精度、Dirac、Float32）；以及在 10 和 40 步时一次展开梯度和一次 Krylov 乘积的分配量，均小于 5×（4.5× 和 4.1×；之前展开梯度为
  8.9×，第一版乘积为 5.9×）。
- `lib/Lenticulum.jl/test/coupled_spec.jl`（Mistral，在改动前根据规范编写，对照代码但未查看实现）：在三条路径上检查 Zygote = ForwardDiff = 参考差分，绑定键等于未绑定键之和，键序和多余键，detach 和混合割，隐式伴随的稠密 = Krylov =
  收敛重放，以及三个固定实例的梯度和旧代码上按字面记录的得分估计。其中四处错误由会话修复（文件中标注）。

**它做不到什么。**
- ForwardDiff 和参考差分仍每个参数坐标花费一次重放（本质上是二次的），稠密隐式求解每个坐标一次反向；本改动使每次通过都线性。
- 拉回的编译仍随键数增长（I1）；241 因子处 20–45 s。
- 盘子和块行不在这些路径上；设备数组按此前方式测试（Mycelium 和
  MyceliumLearning 的设备测试，由 Codex 运行）。

## 图级树移出 Zygote 的签名（I30）：设计（2026-11-22）

工作包的规范按原文保留；所做的改动见下一节。

**代价。**I1 之后，在新结构上计算第一次梯度仍会按结构大小编译（`bench/structure_compile.jl`；I1 的数字在 `passing.md` "The AD paths
(I1)"：穿过重放的 Zygote 在 31、61、121 因子处 2.5、5.3、13.4 s）。Zygote 的
`Pullback{Tuple{typeof(f), A...}}` 保存它变换的每个函数的每个参数的类型，而 `ps`、`st`（每个参数键一个字段）和偏移树一路向下都作为参数传递：`_parameter_loss`、
`_coupled_loss`、`_pinned_parameters` 及其闭包、`_replay`、`_graph_scalar`
及其闭包；隐式伴随子的 `_graph_loss`、`_graph_update`、`_graph_map_dot`、
`_graph_adjoint_loss` 经 `ctx`（持有 `ps` 与 `st` 的 `NamedTuple`）。仅推断
`Pullback` 类型时，`(y, back)` 上的 `indexed_iterate` 就占 61 个因子处 5.7 s
中的 1.5 s（SnoopCompile，I1）。图（`FactorGraph`、`MessageStore`、任务向量）对每种结构的类型相同，不是问题；逐因子调用（`_task_step` 经
`rrule_via_ad`、一个因子子树上的闭包）也不是，其类型只是单个因子的类型。

**想法。**在被求导区域内，`ps`、`st` 与偏移树放入一个类型不依赖结构的盒子，只由带 ChainRules 规则的函数读取。因此 Zygote 对所有结构只变换一次胶水代码；规则是普通 Julia 函数，随原始代码按结构编译（I1 测得原始部分占比很小：61 个因子处 `_indexed` 0.06 s、`_keypositions` 0.04 s）。

1. *盒子。*`LenticulumCore._Erased`，`struct _Erased; tree::Any; end`，非参数化类型。其自身的 `_flatten`、`offset_tree`、`_unflatten`、`keys`、
   `isempty` 均未定义：每次使用都必须显式，因此忘记解箱的路径会明显失败，而不是静默穿过 `getfield` 求导。
2. *边界。*`_graph_parameter_gradient(ad, fun, ps, args...)` 对
   `θ -> fun(_unflatten_erased(θ, _Erased(offs), _Erased(ps)), args...)` 求导：损失接收装箱后的树。
   `_unflatten_erased(θ, offs::_Erased, like::_Erased) = _Erased(_unflatten(θ, offs.tree, like.tree))`，其规则的拉回会解箱余切（`Tangent{_Erased}`，`NamedTuple` `(tree = Δ,)`，或零）并调用 `_unflatten` 的规则（I1，`LenticulumCoreChainRulesCoreExt`）。调用方装箱自己的上下文（参考树用 `_Erased(ps)`，`_Erased(st)`）。
   `_graph_ad` 的守卫必须能够看穿盒子（它本来就遍历字段，测试也如此说明）。非图的
   `_parameter_gradient` 不变。
3. *平坦坐标中的钉住。*`_pinned_parameters(ps, reference_ps, g)` 使 `ps`
   保留每个键的活跃坐标（该键第一个节点的 `_active_indices`），其余取参考值。驱动器中参考值与 `ps` 相同，因此钉住只是把非活跃坐标的梯度置零。活跃位置在 AD 之外，针对图级 θ（通过偏移树）只构建一次，并对
   `θ -> L(unflatten(_replace_coordinates(θref, active_positions, θ[active_positions])))`
   求导：整个向量使用一种元素类型，
   `promote_type(eltype(θref), eltype(θ))`，因此 ForwardDiff 下被冻结坐标是带零偏导的对偶，与旧的逐键钉住相同，绝不是 `Vector{Real}`（根据 Codex 的探针修订，见下文：直接使用 `ifelse.(mask, θ, θref)` 会得到 `Float64` 的冻结叶和
   `Vector{Real}`）。`_replace_coordinates` 每次调用都构建一个 `Dict`；对图级向量应使用预计算的位置映射或带 `convert` 的掩码，而不是每次求值都构建一个 `Dict`。
   `_pinned_parameters` 移出被求导区域；`_functional_infer` 保留自己的钉住。
   **一个刻意的值变化。**旧钉住按键展平参考值，因此混合元素类型的键被舍入到该键的提升类型：Codex 的探针（Codex 工作树中的
   `scratch/i30/flat-mask-probe.jl`）有一个键包含活跃的 `Float32` 和冻结的整数 `16_777_217`，旧代码传给因子的是 `16_777_216`。图级 θ 保留该值。旧值是缺陷（冻结值被相邻键的类型改变），因此采用新值；一个测试记录该情形。其余一切都必须与旧值完全相等。
4. *按规则读取。*`Mycelium._subtrees(ps::_Erased, nodes)`、
   `Mycelium._states(st::_Erased, nodes, absent)` 返回与 `NamedTuple` 方法相同的内容（每节点一个 `Vector{Any}`），其规则在函数屏障后对解箱后的树调用
   `_by_key_rrule`（拉回闭包的类型不得由树的类型推断：其捕获为 `Any`），返回 `Tangent{_Erased}(tree = Δ)`。这些路径上 `ps` 与 `st` 的其他读取（`_replay_forward` 中的 `_indexed`、`_subtree`、`keys(st)`、
   `_keypositions`）要么移出区域，要么同样处理。
5. *重放的状态。*`_replay_run` 接受 `st::_Erased` 并返回装箱后的最终状态；其规则解箱输入的状态余切。`_replay_forward` 本来就接受 `@nospecialize(st)`。
6. *隐式伴随。*`ctx.ps` 和 `ctx.st` 是盒子；`_graph_update`、
   `_graph_loss`、`_graph_map_dot`、`_graph_adjoint_loss` 接受 `ps::_Erased`；
   Krylov 乘积和稠密求解的反向在装箱后的 `ps` 中求导。它们在 `ps` 中返回的余切在驱动器将其转换为梯度树时解箱一次。
7. *不变的。*值：每个梯度与当前值在舍入意义内相同（重放按相同顺序求和，Zygote 与
   ForwardDiff 预期逐位相等，不等之处需要说明）。包络驱动、EM、`infer!` 的规则、非图梯度保持不变。ForwardDiff 与参考差分运行相同的装箱代码（对它们而言，盒子是普通
   struct）。

**之前（Codex，2026-11-22，`bench/structure_compile.jl`，每进程一个模式，安静机器）：**首次调用 / 最佳热调用，秒。31、61、121 因子处 Zygote 2.72 /
0.032、5.55 / 0.060、13.75 / 0.116；ForwardDiff 1.61 / 0.0071、2.60 /
0.023、5.81 / 0.087。隐式模式在这些规模下七分钟内没跑完（稠密求解：每坐标一次反向）；在 `TS="5 10"` 处测它。

**测量是验收关卡。**在改动前后运行 `bench/structure_compile.jl` 的全部三种模式，
`TS="10 20 40"`（31、61、121 个因子），安静机器，每进程一种模式。如果 121 个因子处 Zygote 的首次调用没有至少降低一半，则在步骤 1–5 后停止，并给出 SnoopCompile 剖析（61 个因子首次调用的 `@snoop_inference`，按独占时间排序的顶部方法），而不是继续。

**测试。**改动后的梯度与改动前在随机链和树上相等，覆盖 Zygote、
ForwardDiff、参考差分与隐式伴随，带冻结键（`freeze`）、绑定键（两个因子读一个键）、带状态因子、得分耦合与混合割（以旧代码作为 oracle：改动前记录的值，或将旧函数复制进测试）。一个结构测试：一个结构编译后，新结构上的第一次 Zygote 梯度低于某个界（与热时间的比值不稳定，因此改用 Pullback 类型：两个结构上 `_coupled_loss` 胶水代码的 `Zygote.pullback` 给出相等的 `Pullback` 类型）。守卫能够看见盒内调用方的对偶。

## 图级树移出 Zygote 的签名（I30）：做了什么（2026-11-22）

由 Mistral 实现（步骤 1–6），会话补充（剖析发现的另外三个修复和测试）。

**按规范。**`LenticulumCore._Erased` 装箱 `ps`、`st` 与偏移树；
`_graph_parameter_gradient` 对
`θ -> fun(_unflatten_erased(pin(θ), offs_box, like_box), args...)` 求导（关键字 `pin`）；`Mycelium._subtrees` 与 `_states` 有盒子上的方法与规则；
`_replay_run` 装箱取并返回状态（不装箱状态的方法在它周围装/解箱）；
`_replay`、`_coupled_loss`、`_graph_update`、`_graph_loss`、
`_graph_map_dot`、`_graph_adjoint_loss` 接受盒子（并装箱传入的树）；隐式伴随的 `ctx` 持有盒子。钉住：`_graph_pin(g, ps)` 一次建好活跃坐标的位置（`_graph_posmap`，逐键经其第一个节点的 `_active_indices`），无冻结时返回
`identity`，否则
`θ -> _pin_coordinates_wide(θref, mask, θ)`（一个元素类型）。
`_functional_infer` 保留其逐因子钉住。

**超出规范，来自步骤 1–6 之后的 SnoopCompile 剖析**（工作包的
`scratch/i30/snoop.jl`：61 个因子处首次调用 3.4 s，其中 3.0 s 用于推断，
2.56 s 位于类型持有树的实例上）：
- *拉回也装箱。*Zygote 的 `Pullback{T,S}` 保存它所持拉回的运行时类型，闭包的类型保存其捕获的类型：拉回捕获未装箱树的规则会使外层 `Pullback` 类型连同反向重新依赖结构。盒子上的规则返回
  `LenticulumCore._ErasedPullback(back)`，一个非参数化的可调用对象。
- *重放中 `ps` 只读一次。*`_replay` 只读取一次子树并交给
  `_graph_scalar_of`；两次读取会让 Zygote 累加整棵树的余切（树类型的
  `NamedTuple` 上的 `accum!!`）。
- *不对抽取使用 `map`。*`_coupled_gradient` 曾用 `map` 和 `only` 收集每次抽取的结果，其对梯度树（叶是视图）的推断耗时 0.65 s；现在改为写入 `Vector{Any}` 的循环。
- *各种形式的状态余切。*Zygote 将装箱状态的余切以
  `Tangent{_Erased}`、`Tangent{Any}` 或 `NamedTuple` `(tree = Δ,)` 形式交给重放规则；
  Mistral 的版本只读取第一种，因此状态余切被丢弃：带状态因子的 Zygote 梯度为 13.80 而非 66.36，带种子的得分估计为 0.49 而非 6.33（见下文基线）。
  `_part_erased` 三种都接受。

**值。**基线中的 39 个梯度（两条链、两棵随机树、绑定与冻结键、混合割、带状态因子、带种子的得分估计；展开与稠密隐式；Zygote、ForwardDiff、参考差分），由 Codex 在旧代码上记录，除两条 Zygote 记录外均逐位相等：一个被冻结坐标的梯度是 `-0.0` 而非 `0.0`，一个绑定键的梯度在最后一位不同（0.17676345868005777 而非 …5780：两次读取的余切现在先按子树相加，再按键求和）。步骤 3 的刻意值变化（被逐键钉住舍入的冻结值）有测试记录。

**实测**（`bench/structure_compile.jl`，每进程一个模式，新结构上的首次调用
/ 最佳热调用，秒；之前：Codex 的运行，隐式模式由会话测）：

| factors | Zygote before | Zygote after | ForwardDiff before | ForwardDiff after |
|---|---|---|---|---|
| 31 | 2.72 / 0.032 | 1.01 / 0.025 | 1.61 / 0.0071 | 0.94 / 0.0065 |
| 61 | 5.55 / 0.060 | 1.18 / 0.047 | 2.60 / 0.023 | 0.87 / 0.022 |
| 121 | 13.75 / 0.116 | 1.61 / 0.090 | 5.81 / 0.087 | 0.98 / 0.086 |

31 个因子处的隐式伴随（Zygote）：之前为 18.0 / 6.9 s，之后为 6.6 / 4.8 s；
61 个因子处之后为 20.9 / 18.7 s（其热时间由稠密求解主导，每坐标一次反向，运行间相差一秒以上）。仅完成步骤 1–6，尚未加入剖析修复时，121 个因子处 Zygote 为 7.03 s：参数盒子使成本减半，拉回盒子完成了其余大部分优化。

**测试。**`lib/Lenticulum.jl/test/erased_trees.jl`（慢层）：重放胶水代码的
`Pullback` 类型对两个结构相同，其梯度与驱动器的梯度相同；步骤 3 的钉住情形在三个后端下均使被冻结坐标的梯度为零；ForwardDiff 下被冻结坐标是带零偏导的对偶，且向量使用一种元素类型；固定标签的守卫能够看见盒内的对偶；盒子没有通用的树方法；
`_unflatten_erased` 的规则；`nothing` 盒子上读取的规则（GLM 的评审发现其回退在 `_states` 中也读取了 `_subtrees`，[[LP-077 Findings of the review of I30]]）。作为 oracle 的旧函数保留在 `coupled_keys.jl` 与 `coupled_spec.jl`。

### I30 后续（2026-11-22）

**隐式伴随。**一次试验在 `_graph_adjoint_loss` 中只读取一次因子子树，并按因子 ID 收集更新的任务子树。一条规则将任务余切一次散射回因子槽。
`MODE=implicit TS="10 20" julia --project=bench bench/structure_compile.jl`，首次 / 最佳热调用（秒），每次运行使用一个进程。

| factors | two reads, run 1 | two reads, run 2 | one read, run 1 | one read, run 2 |
|---|---|---|---|---|
| 31 | 6.38 / 4.7198 | 6.29 / 4.6692 | 6.19 / 4.7532 | 6.18 / 4.6832 |
| 61 | 20.98 / 18.4023 | 20.57 / 18.0857 | 20.53 / 18.5500 | 20.08 / 18.1731 |

61 个因子的首次调用降了 2.1–2.4%，未达到 20% 的关卡。保留 `_graph_loss` 与
`_graph_update` 中的两次读取。稠密 Jacobian 和求解主导热调用时间。梯度记录器（`scratch/i30open/record-implicit.jl`，用 `julia --project=bench` 运行）在 20 个梯度中发现一个发生变化的坐标。Zygote 下的一个绑定键因余切重组而移动了
`2.7755575615628914e-17`。其余 581 个坐标逐位相等。

`julia --project=scratch/i30open/snoop-env scratch/i30open/snoop.jl` 在预热 16 和 31 后，对 61 个因子的恢复代码进行剖析。首次调用 20.24 s。SnoopCompile
记录推断耗时 2.121 s，其中 1.703 s 位于匹配图级树签名过滤器的实例上。独占时间最高的是 `_by_key_rrule`（0.229 s）、`Tangent` 构造器（0.162 s）与 Zygote 的
`NamedTuple` `accum!!`（0.147 s）。剖析结果位于 `scratch/i30open/snoop-61.log`。

**穿过 `infer!` 的 Zygote。**`MODE=infer TS="10 20 40" julia --project=bench bench/structure_compile.jl` 对最终状态边际均值的平方范数求导。在 31、61 和 121 个因子处，首次 / 最佳热调用（秒）分别为 2.04 / 0.0105、2.62 / 0.0201
与 4.53 / 0.0385。首次调用跨这些规模增长 2.2×。同一链上带自由能损失时，
I30 之前的 Zygote 重放增长 5.1×（2.72、5.55 与 13.75 s）。`_functional_infer`
仍用逐因子钉住。见 `bench/structure_compile.md` 与
`scratch/i30open/infer.log`。

**设备钉住。**`lib/MyceliumLearning.jl/test/graph_adjoint_devices.jl` 中的门控测试使用禁用标量索引的 JLArrays。它检查提升后的原始计算、Zygote 余切，以及 ForwardDiff 在冻结坐标处的零偏导。在 JLArrays 0.4.2 上，旧的混合精度
`convert` 广播在 Zygote 下会抛出
`ArgumentError: Broadcast operation resulting in Union{} is not GPU compatible`。设备广播现在通过类型化的零提升被选值，因此 Zygote 的对偶值保留其偏导。聚焦运行通过了全部七项检查（`scratch/i30open/device-pin.log`）。
JLArrays 0.5.0 的 POCL 后端在此环境中对普通的递增广播也会失败（`scratch/i30open/jlarray-probe.log`）。

**拉回测试。**`_unflatten_erased`、装箱读取与重放的规则曾一度返回裸拉回。
`lib/Lenticulum.jl/test/erased_trees.jl` 的现有测试在 `B3 === B4` 上失败，而梯度断言通过。恢复包装后，该文件通过了全部 19 项检查。见
`scratch/i30open/erased-bare.log` 与
`scratch/i30open/erased-restored.log`。

`_functional_infer` 内部的编译时间分解与 JLArrays 0.5.0 上的验证仍未解决。

## Q20 设备消息路径

Gaussian 得分抽取保留所提供的 RNG 流，并在 Cholesky 乘法之前把其正态向量移到信念的设备上。类别抽取为宿主累积搜索传输一次概率向量，返回结构索引或标签。

空因子或变量的归约会向重放目标贡献一个强零。

反向模式的原始计算把每个残差任务转发给调用方的记录器，同时保留自己的重放磁带。

推断执行零次扫掠时，该规则对空磁带求导。

反向模式推断会对 `PlateSchedule`、`HybridSchedule` 与 `GroupedSchedule` 抛出
`ArgumentError`（传入它所分组的那个调度）。如需收敛图目标的包络梯度，请传入其存储并调用 `free_energy_gradient`，同时省略 schedule。

得分采样器按协方差的工作精度抽取 Gaussian 噪声。

多余的参数键会被图钉住映射拒绝（`ArgumentError`，I17-3），而包络驱动会将其从结果中丢弃。LP-114 的 ML-L8 要求两者一致；因此保留拒绝，使拼错的键被捕获，而不是得到零梯度。
