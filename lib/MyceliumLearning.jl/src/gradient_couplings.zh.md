#implementation

> 显式的有限调度导数、逐边割、参数子集冻结、终局得分估计器与一个独立的直通
> 因子。对角默认把每个因子的信念固定（自 LP-020，2026-11-01；此前固定的是腔）。
> 受支持的域与限制在下文明确。

> 来源：原始实现；AutoBayes Definition 29 与 Remark 30；代码：
> `gradient_couplings.jl`、`free_energy.jl`、`graph.jl`；测试：
> `lib/MyceliumLearning.jl/test/gradient_couplings.jl`、`test/gradient_couplings.jl`。
>
> 文献：[[Bibliography#^stclere2025autobayes|St Clere Smithe & Perin 2025]]
>
> 理论（CT-ML wiki）：[Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Automatic Differentiation of Expected Values](https://mathstruct.org/CategoryTheory-ML-Wiki/Automatic-Differentiation-of-Expected-Values)

## API 与域（2026-10-27）

`connect!(...; coupling=DiagonalCoupling(), detach=false)` 标注一次因子-端口
连接，两个消息方向都算。`factor!(...; freeze=())` 接受 `:all`、
一条子树路径 `(:encoder,)`，或多条路径 `((:encoder,), (:decoder, :bias))`。
元组分量可用整数索引。缺路径在提供 `ps` 时抛出。

`free_energy_gradient(store,g,ps,st; ad, schedule, nsweeps=1)` 在每条边都
是对角时保留旧的固定存储驱动。否则它对指定调度的一次全新、空存储的重放求
导。提供的存储不是推断历史的记录，也不被重放。顺序、树、forward/backward、
flooding 与残差调度都受支持，包括 `damping`（下面 batch C 的契约）。一次有
限展开计算的就是那次迭代的导数，含局部自由能与 Bethe 变量修正。它不是不动
点导数，也不保证在带环图中精确推断。

参考差分、DI 的 `AutoForwardDiff()` 与 `AutoZygote()` 在测试过的标量/数组
Dirac 与 Gaussian 情形下受支持。其他调度后端与非正的扫掠次数抛出
`ArgumentError`。既有的对角驱动保留其 LP-002 因子后端支持。

## 混合 Jacobian

把每个被调度的消息写成较早消息与参数的函数。一条 Jacobian 路径是其局部
Jacobian 的乘积；不同路径相加。在每个被跨越的边界处：

1. `detach=true` 使整个边界的导数为零，与耦合无关。
2. 对角把该消息固定在参考值。局部的显式参数导数保留；经该消息进入的导数被
   丢弃。
3. 精确保留所算信念表示的完整导数。
4. 路径保留 Gaussian/Dirac 表示的导数。Gaussian 矩解析传播：这是
   Rao–Blackwell 化的 Gaussian 重参数化规则，不对随机数生成器求导。其他信息
   性族抛出；无信息的恒等消息允许。
5. 得分把一个进入的终局 Gaussian/类别分布换成固定的采样 Dirac，并加上以其
   终局因子代价加权的密度得分。

于是同时跨越精确与路径边界的路径存活；跨越对角或 detach 边界的一条被割
掉。这是 AutoBayes Definition 29 中被省略的块在调度层面的实现，而不是单个
全图开关。每个因子-端口连接都是一个边界：一个因子-变量-因子连接有两个连
接，欲得到期望的导数两者都必须允许。

## 得分估计

`ScoreFunctionCoupling(; baseline=nothing)` 用固定的有限标量基线
（省略时为零）。提供显式的 `rng` 与 `nsamples >= 2`。样本在 AD 之外抽取；
每个被求导的重复含直接损失导数与
`(reference_terminal_loss - baseline) * (logq - reference_logq)`。该得分
解释了依赖参数的概率，包括类别消息。基线与参数和当前抽取都无关，所以其期
望得分为零。

该实现支持一次扫掠，且终局因子的端口全部是 `Absorbing`。类别概率必须严格
为正；支持变化的边界没有提供的导数。被采样终局因子中对同一变量的重复端口
需要联合采样规则，抛出。双向采样会用粒子替换 BP 密度与熵并改变目标；它被
拒绝。不支持的采样器/密度抛出。估计的目标是这些被采样消息下终局**点**代
价的期望，加上其他解析局部项与 Bethe 变量修正。把终局分布换成 Dirac 不估
计其熵。多个终局得分边可以与上游的精确/路径/对角边界共存。

`GradientEstimate.value` 与 `.standard_error` 有 `ps` 的形状，带逐分量的
样本标准误与 `.nsamples`。得分的 `parameter_step` 返回含该估计的第四项；
确定性步保留其三项。对采样值不主张置信保证或精确性。带耦合的参数步从第一
个重复提交推断加上一次局部能量状态推进；其他重复从同一初始状态出发，不累
积状态更新。对角步保留其此前固定存储的状态推进。

## 冻结与直通值

`islearnable=false` 标识一个本质上不可训练的因子；`isfrozen=true` 为本次
运行钉住全部参数而不改 `learnable_factors`。两者都保留输入导数。图局部的
`freeze` 选择一个子集。被冻结的坐标图参数梯度为零、优化器向量中没有表项；
完全被钉住的因子没有优化器键。前瞻与更新在其余坐标上进行。输入余切仍穿过
该因子，包括每个参数都被钉住时。

一个部分坐标被冻结的因子由 `_replace_active` 从其参考值与活跃坐标重建。
ForwardDiff 下活跃的是对偶、冻结的是 `Float64`，重建的取向它们的提升类
型：I29（2026-11-21）之前它是 `Vector{Real}`，而 `GaussianFactor` 秩检查中
的 `svdvals` 拒绝它，所以带 `freeze = (:b,)` 的重放在 ForwardDiff 下抛
出，Zygote 与参考差分正常。测试：
`lib/MyceliumLearning.jl/test/gradient_couplings.jl`（"I29"）与
`lib/Lenticulum.jl/test/coupled_keys.jl` 的冻结键种子，那里 ForwardDiff 与
Zygote 现在一致到 1e-16。

`StraightThroughFactor(forward,surrogate; channels=(:in,:out))` 是一个无参
数的有向因子，局部博弈代价为零。其消息是前向值，带代理输入 Jacobian。这两
个可调用物是一个标量/数组输入的固定函数。Core 的 `straight_through` 有用代
理拉回的 ChainRules 反向规则，以及保留代理对偶偏导数的 ForwardDiff 扩展。
其他图导数后端，包括参考差分，抛出：`round` 的差分无法恢复恒等代理。任意
的外层 AD 调用必须选择一个受支持的后端。

## 验证与困难

测试独立推导线性链导数与 Gaussian 边际似然导数。它们检查割、混合边界、子
集/全部冻结、可学习性、优化器状态、类别/Gaussian 得分均值与方差缩减，以及
round/恒等代理导数对代理差分的结果。

遗留的对角梯度固定的是**腔**而非完整的因子后验。Gaussian 的
`local_free_energy` 从这些腔与自己的参数重算其后验。所以即便在 BP 解处它
也与真正的 EM 不同。Gaussian 测试单独推导该局部导数，并检查真正的固定后
验 EM 等于边际似然导数（包络恒等式）。保留这一区分是为了兼容，而不是把遗
留结果称为 EM 梯度。

穿过可变推断存储的反向 AD 造成别名余切累积；重放用带被拷贝消息向量的不可
变存储。图结构与冻结索引是常数。普通的 `infer!` 反向规则重放其实际实现的
扫掠次数与任务选择，忽略状态/报告的余切；它不对收敛决策求导。图描述（含
其中存储的数据）在反向规则中固定；经参数树暴露一个可微分的来源。不主张任
何图/数据余切接口。Gaussian 调度消息用函数式矩阵求逆，`belief_cov` 有逆
矩阵拉回，避免 Cholesky 求逆的原地改动。普通推断算术保留。Gaussian 联合
精度组装现在保留提升后的元素类型。

重放每个任务保留一条消息（一个版本，下面的 I17），不逐任务拷贝；Zygote 下
其反向为 O(tasks × degree + edges + keys)。I17 之前它逐任务拷贝一条边大小
的向量，对 K 个任务、E 条边是 O(K E)。前向模式的代价也随参数维度增长。选
式的隐式图伴随子在 [[graph_adjoint]] 中。不主张通用设备支持、高阶得分规则
与随机求解器求逆导数。

### LP-002 batch A 终点状态策略（2026-10-27）

NeuralODE 因子可以选入 `state_policy=:fixed`：每次求解常数进入的 Lux 状态，
最后一次终点更新。既有的对角图参数梯度与 `parameter_step` 驱动用该因子的
策略与固定状态子树。`lib/ImplicitLayers.jl/test/lp002_batch_a.jl` 用
ForwardDiff、Zygote、Mooncake 与 runtime-activity 的 Enzyme 反向，把这些梯
度对照一个依赖状态的仿射闭式核对。默认的求值状态穿线不变；状态导数、调度
重放后端与图伴随子范围不变。[[flow]] 记录求解器/后端限制。

## LP-002 batch B 设备重放（2026-10-27）

`lib/ImplicitLayers.jl/test/device_arrays.jl` 把有限静态重放扩展到
JLArrays Float32/Float64，禁用标量索引，用 ForwardDiff/Zygote。Dirac 与
对角 Gaussian 消息覆盖精确/路径/对角耦合、连接 detach、子集/全部冻结、原始
静态 `infer!` AD 与参数步。一个二次终局因子有闭式 Gaussian 期望：包含其方
差项，也含图的 Bethe 变量熵修正。只比较终局期望会在这个暴露的图中漏掉一个
精度导数。

活跃坐标的 gather 一次上传宿主整数元数据并用设备数组索引。冻结替换从拼接
的旧/活跃坐标 gather；掩码与钉住广播。整数元数据没有切向量。此前参数值的
标量宿主推导同时破坏重放与对角步。

终局对角 Gaussian 得分测试用显式的宿主 RNG，把噪声批量拷到设备，并用共同的
抽取与 CPU 比较梯度估计与逐分量标准误。这测试的是有限估计器，不是其统计
收敛或原生 GPU RNG。设备 Gaussian 密度/熵用逐元素代数。稠密 Gaussian 消息
因子分解、类别得分设备、非终局得分规则、其他调度/后端与硬件 GPU 不在此覆
盖内。Enzyme/Mooncake 重放继续抛出后端错误。

原始推断还暴露了一个元组/向量余切不匹配：最终重放消息向量被 splat 进
`Any[...]` 时。普通的向量拷贝保留向量切向量表示。设备 Gaussian 收敛距离剥
掉对偶（报告是元数据）并用类型化归约初值；Float64 初值装不下 Float32 的对
偶最大值。池化的对角 Gaussian 消息与解析的池化均值/方差/熵导数核对。

### 隐式消息选择其导数后端

重放现在把 `ad` 作为常数上下文带进 `_gradient_message`。ImplicitLayers 的
DI 扩展让 DEQ 消息带着该后端经 `solve_state/solve_input` 走，所以非零的
下游图损失用 IFT 原语而非根迭代 AD。普通推断与对角（固定信念）训练保留其
既有的原始/默认行为。原始的 ChainRules 推断重放器用同一个钩子，带一个选择
AutoZygote 的反向模式哨兵。

设备测试对照稠密闭式核对 DEQ 与 Euler 流两个消息方向、图梯度与参数步；原
始 Zygote 静态推断也被核对。隐式 `infer!` 上的原始 ForwardDiff 不是自动的
IFT 接口：显式选择后端请用
`free_energy_gradient(...; ad=AutoForwardDiff(), schedule=...)`。带非空
Lux 状态的反向输入 DEQ 重放被拒绝：其普通求逆穿线求值状态，而显式 IFT 方
程固定它。前向状态的 DEQ 消息保留固定状态求解。不引入通用图不动点伴随子
或新的原生重放后端。

原始 ForwardDiff 的 DEQ 消息现在以指向显式图梯度驱动的 ArgumentError 拒
绝对偶值的无注记求解，防止意外的根迭代求导。普通原始消息不变。

后端上下文迁移还包括顶层的 GaussianFactor、GaussianPrior 与
GaussianComposite 特化。它们既有的矩阵求逆公式保留为重放路径；漏掉新参数
会绕过这些规则，并在第一次完整的 CPU 回归中暴露 Cholesky 求逆的原地改动。
既有的顶层闭式边际似然 oracle 检测到该失败。

## Batch C：实际实现的调度（2026-10-28）

`free_energy_gradient(...; schedule, nsweeps, damping=0.0)` 从空消息出
发，对恰好那个有限计算求导，可用参考差分、ForwardDiff 或 Zygote。全对角默
认仍用其固定存储偏导数。`adjoint=:implicit` 显式选择 [[graph_adjoint]] 中
的收敛消息方程，包括对全对角图。

顺序/树/forward-backward 任务读取之前全部更新。flooding 在每个扫掠边界抓
一个存储快照：每个候选读该快照，而函数式 Lux 状态按任务顺序穿线，如同普通
的 `sweep!`。残差调度在 AD 之外跑真正的优先级执行器，按顺序记录每个被提交
的任务（含平局裁决与提前退出）。重放然后执行**那个固定的序列**，带同样的初
始状态。仅探测的状态更新被丢弃，如同普通残差调度。因子不得改动进入的状态
或隐藏随机性/副作用：重放假设确定性的函数式因子求值。原始的 ChainRules
`infer!` 规则在其参考遍中记录残差选择。其既有规则在每个任务后 detach 状态，
不返回状态/报告余切。参数驱动如同之前在其有限计算中包含函数式状态依赖；
于是对有状态的因子这两个状态契约不同。

这是**实际实现的调度**——一个分段定义的计算——的导数。任务选择、收敛计
数、消息族与极性分支在求导期间固定。在残差平局或停止阈值处它是被选分支的
导数，不是 argmax 的导数，也不保证受扰推断选出同样的任务。残差测试的参考
差分也冻结被记录的序列。重收敛差分是隐式路径的另一个 oracle。

对每个 `:to_variable` 更新，先算候选，再在存在旧消息且 damping 为正时恰好调
用一次 `damp(candidate, old, 1-damping)`。变量到因子的池化不做阻尼；不支持
的信念阻尼保持普通的可检查空操作。测试了 Gaussian 典范参数与数值 Dirac。
设备阻尼权重转换到载荷精度以避免 Float32 加宽；CPU 原始算术不变。得分估计
器保留其一次无阻尼静态扫掠的限制。

`test/graph_adjoint.jl` 把带环与树 Gaussian 重放对照普通推断与固定序列差
分，覆盖精确/路径耦合、阻尼与原始 Zygote 推断。
`test/graph_adjoint_devices.jl` 用禁用标量索引的 JLArrays 检查 Float32/Float64
对角 Gaussian 树/环重放，对照同一被记录运算的 CPU 导数。这是模拟，不是硬件
GPU 验证。隐式坐标适配器仅限 CPU。带耦合的驱动把 `:krylov` 作为隐式伴随子
的 `:gmres` 别名转发（见 [[graph_adjoint]]）。

Enzyme/Mooncake 重放保持显式拒绝。独立复现脚本
`lib/MyceliumLearning.jl/examples/lp002_replay_backends.jl` 绕过该守卫，用
runtime-activity 的 Enzyme 模式与 Mooncake 探测实际实现。Mooncake 在最小
Dirac 探针上成功，但在 `_improper_check` 的 `try/catch` 处的 Gaussian
Bethe 熵上失败。Runtime-activity 的 Enzyme 前向在 `messages_into` 中失
败；反向在 Base 的 `setindex_widen_up_to` 中失败。带日期的 LP-002 节记录
版本与命令。公开的后端守卫保留；Dirac 探针或因子局部终点规则不推出任何通用
的原生后端支持。

## 固定信念处被完全割掉的因子（LP-021，2026-11-02）

带耦合驱动的目标（`_graph_scalar`，被展开重放与隐式伴随子的损失使用）在
其消息处求值每个因子的局部自由能。边全为对角或 detach 的因子有常量消息，
所以其参数导数是固定消息的，而 LP-020 表明这不是自由能梯度：默认耦合下
`adjoint = :implicit` 在三变量树上偏差 0.58，而任何一条 `ExactCoupling` 边
把每个被完全割掉的因子从默认驱动的固定信念梯度切到这个。`_frozen_beliefs`
现在在参考消息处、在 AD 之外为这些因子求值 `factor_belief`，
`_graph_scalar` 在该信念处对 `belief_free_energy` 求导。有导数路径的因子，
以及没有 `factor_belief` 的因子，不变。`test/lp021.jl` 用中心差分检查全对
角、一条精确边与全精确的情形。

## 混合割：耦合只存在于重放中（LP-021 选项 3，2026-11-04）

在不动点处自由能梯度就是包络的，与耦合无关；耦合只能改变一个不在其不动点
的计算、或另一个损失的导数。所以不带 `schedule` 的 `free_energy_gradient`
对带对角、精确或路径耦合的图用包络驱动（`_deterministic_couplings`；此前
非对角边要求重放），而 `adjoint = :implicit` 在图是**混合**的（`_mixed_cuts`：
一条被割的边与一条被求导的边，两者都承载依赖参数的消息；数据因子的边与被
观测变量的不算）时在其收敛不动点返回包络梯度。在不是混合的图上隐式伴随子
保留；那里它等于包络梯度（`test/lp021.jl`、`test/graph_adjoint.jl`）。带
`schedule` 的重放仍对被重放的扫掠求导，并对混合图发出警告：在收敛处（LP-021
笔记有该表）把一条依赖参数的消息固定在被求导的消息旁边，对自由能梯度给出
0.18–0.73 的误差。得分函数耦合与 `StraightThroughFactor` 保留重放语义。

## 按消息版本的反向模式（I17，2026-11-21）

**代价。**三条路径穿过消息传递求导：展开重放（`_replay`、带 `schedule` 的
`free_energy_gradient`）、穿过 `infer!` 的 Zygote（`_functional_infer`，由
`infer!` 的 `rrule` 求导）与隐式伴随子（[[graph_adjoint]]）。每一个都是对
任务的折叠，逐任务整体读 `ps` 与消息存储，并逐任务拷贝存储
（`_with_message`）。Zygote 下一次读给出与其容器一样宽的余切（I16，
`passing.md` "The backward pass by key"），于是余切按 O(tasks × keys +
tasks × edges) 累加。`_functional_infer` 还在折叠内重建每个键的被钉参数，
逐任务 O(keys) 按名读。

**做了什么。**
- *一个任务读一个局部存储。*`_task_reads(g, t)` 指名一个任务读什么：to-
  factor 任务读其变量的 to-variable 消息；to-variable 任务读其因子的
  to-factor 消息与其变量的 to-variable 消息（含目标边，阻尼读它）。
  `_candidate` 在这些消息的 `_LocalStore` 上原样运行，其 `_EdgeSlice` 对范
  围外的边抛出：这就是读是否完整的检查。它取因子的参数与状态子树而非整
  棵树，返回新状态为 `Some(state)`，或不写状态的 to-factor 任务为
  `nothing`。
- *重放是带一条规则的一个函数。*`_replay_forward` 是普通循环：任务 $i$ 写
  消息版本 $i$，一张表持有每个槽的活跃版本（无则 0），被缓冲（flooding）的
  任务读其扫掠开始时槽的版本。状态按参数键有版本（初始状态用负数），所以被
  绑定的因子共享之。`_replay_run` 运行它；其 `rrule`
  （`MyceliumLearningChainRulesCoreExt`）逐任务取拉回（`rrule_via_ad` 于
  `_task_step`，其模式持有折叠体做过的事：detach 消息与 `infer!` 中状态的
  `stop_gradient`、割边上的磁带信念、重放中的得分项），然后倒序走任务：
  一个任务的消息得到其版本的累积余切，其拉回的输入余切加到各版本与它读过
  的子树上。O(tasks × degree + edges + keys)。无 AD、ForwardDiff 与参考差
  分下该循环就是原始计算。`_reference_tape` 用同一循环。
- *`_graph_scalar` 读一次*，如同 I16 以来的自由能（`_subtrees`、
  `_states`、`_local_stores`）；其两个 `sum` 保留，所以其值逐位不变
  （`_sum_onto` 会重组：LP-073）。
- *`_pinned_parameters` 按位置*，键→节点的查找从 `_key_groups`
  （`_parameter_nodes`）取一次；`_functional_infer` 中它在循环外算一次。

**第一版之后靠测量发现。**第一版（Codex，按上面的设计）使展开梯度线性，但
Krylov 乘积仍每翻倍增长 2.5–3.1×；反向是线性的，Zygote 拉回的前向不是。
三个原因，各由一次分配剖析（`Profile.Allocs`，在 61 与 241 个因子处）发现：
- `_subtrees` 的 I16 规则在特化于 `ps`（每因子一个字段的 `NamedTuple`）的
  代码里读 `getfield(ps, i)`；运行时的 `i` 使该读 O(keys)，于是规则的前向
  是 O(nodes × keys)：241 个键、722 个节点处 10.7 MB，原始计算 0.1 MB。单
  靠 `@nospecialize` 辅助器、或经 `_IndexedTree` 的读，都被内联回特化的调用
  方；`@noinline @nospecialize` 的读器（`_read_slots`）给 0.13 MB。该规则也
  服务 I16 的自由能；
- `_same_message_layout`，一个检查，被 Zygote 追踪并在运行时逐任务生成拉
  回（241 因子处 139.8 MB 中的 45.6）；它与 `_check_pathwise` 现在是
  `@non_differentiable`；
- `_graph_update` 中对任务的 `map` 捕获 `ctx`，其类型持有 `ps` 的类型；每
  个任务的动态派发调用随它 O(keys)。逐任务体现在是小参数的函数
  （`_update_part`），闭包捕获 `g`、阻尼与后端。展开重放本就逐任务传小参
  数。

**实测。**`bench/coupled_scaling.jl`（Zygote 于 `state_scaling.jl` 的链，
每条边 `ExactCoupling()`，树调度，重放一次扫掠；3 次取最优；"first" 是为新
`ps` 类型编译拉回的那次调用）。之前：`3ff93526` 处的代码，在自己的工作树
中；之后：本改动；同一脚本在同一机器上先后运行（日志：
`~/.cache/lenticulum/i17/`）。

展开重放，`free_energy_gradient(…; ad = AutoZygote(), schedule)`
（`clean-{old,new}-unrolled.log`）：

| factors | gradient before (ms) | gradient (ms) | allocated before (MB) | allocated (MB) | first call before (s) | first call (s) |
|---|---|---|---|---|---|---|
| 31 | 64.9 | 29.8 | 46.8 | 26.6 | 126.8 | 66.9 |
| 61 | 190.1 | 57.0 | 247.9 | 57.2 | 156.2 | 13.9 |
| 121 | 478.7 | 114.8 | 418.8 | 120.8 | 766.8 | 20.9 |

隐式伴随子，一次 Krylov 乘积（`_graph_map_dot` 在消息与 `ps` 上的 Zygote）
与损失的 Zygote（`clean-{old,new}-implicit.log`）：

| factors | product before (ms) | product (ms) | allocated before (MB) | allocated (MB) | loss gradient before (ms) | loss gradient (ms) | first product before (s) | first product (s) |
|---|---|---|---|---|---|---|---|---|
| 31 | 53.4 | 19.7 | 42.9 | 22.1 | 37.0 | 15.3 | 79.8 | 31.4 |
| 61 | 178.7 | 38.9 | 168.1 | 44.5 | 100.8 | 28.7 | 106.3 | 8.0 |
| 121 | 747.2 | 76.4 | 699.3 | 89.6 | 361.6 | 56.8 | 588.1 | 16.7 |

改动后每列每翻倍增长 1.9–2.1×；之前梯度增长 2.5–4.2×、首次调用最高 5.5×。
在 121 因子处展开梯度快 4.2 倍、Krylov 乘积快 9.8 倍。第一行的首次调用含
加载 Zygote。在 241 因子处（`bench-final-*.log`，同一脚本、旁边有评审在
跑）新代码展开梯度 273 ms、250 MB，乘积 169 ms、181 MB；之前的代码（旁边有
其他运行时测的，`unrolled.log`）展开梯度 3.3 s、1.31 GB。参考差分每坐标一
次重放，保持二次：之前 156 → 671 → 2 965 ms，之后 98 → 432 → 1 632 ms。

**测试。**
- `lib/Lenticulum.jl/test/coupled_keys.jl`（Codex，实现者的检查）：旧函数拷
  为 `_old_*`，与新的在随机树与环、flooding、残差与树调度、`nsweeps` 1–3、
  阻尼、detach 与对角边、绑定与冻结键、打乱的、缺失与多余的键上比较；值
  `==`，Zygote 对照旧 Zygote 与 ForwardDiff；状态版本与带种子的得分重放；
  坐标拉回的布局（稠密与对角精度、Dirac、Float32）；以及 10 与 40 步处一次
  展开梯度与一次 Krylov 乘积的分配，小于 5×（4.5× 与 4.1×；之前展开梯度
  8.9×，第一版乘积 5.9×）。
- `lib/Lenticulum.jl/test/coupled_spec.jl`（Mistral，在改动前从规范对着代
  码写，不看实现）：三条路径上 Zygote = ForwardDiff = 参考差分，绑定键为
  未绑定者之和，键序与多余键，detach 与混合割，隐式伴随子稠密 = Krylov =
  收敛重放，三个固定实例的梯度与旧代码上按字面记录的得分估计。其四个错误
  由会话修复（文件中标注）。

**它做不到什么。**
- ForwardDiff 与参考差分仍每参数坐标花一次重放（本质上是二次的），稠密隐式
  求解每坐标一次反向；本改动使每次都线性。
- 拉回的编译仍随键数增长（I1）；241 因子处 20–45 s。
- 盘子与块行不在这些路径上；设备数组按之前测试（Mycelium 与
  MyceliumLearning 的设备测试，由 Codex 运行）。

## 图级树移出 Zygote 的签名（I30）：设计（2026-11-22）

工作包的规范，按原文保留；做了什么在下一节。

**代价。**I1 之后，新结构上的第一次梯度仍按结构大小编译
（`bench/structure_compile.jl`；I1 的数字在 `passing.md` "The AD paths
(I1)"：穿过重放的 Zygote 在 31、61、121 因子处 2.5、5.3、13.4 s）。Zygote 的
`Pullback{Tuple{typeof(f), A...}}` 持有它变换的每个函数每个参数的类型，
而 `ps`、`st`（每参数键一个字段）与偏移树一路都是参数：`_parameter_loss`、
`_coupled_loss`、`_pinned_parameters` 及其闭包、`_replay`、`_graph_scalar`
及其闭包；隐式伴随子的 `_graph_loss`、`_graph_update`、`_graph_map_dot`、
`_graph_adjoint_loss` 经 `ctx`（持有 `ps` 与 `st` 的 `NamedTuple`）。仅推断
`Pullback` 类型，`(y, back)` 上的 `indexed_iterate`，就是 61 因子处 5.7 s
中的 1.5 s（SnoopCompile，I1）。图（`FactorGraph`、`MessageStore`、任务向
量）对每个结构类型相同，不是问题；逐因子的调用（`_task_step` 经
`rrule_via_ad`、一个因子子树上的闭包）也不是，其类型是一个因子的类型。

**想法。**在被求导区域内，`ps`、`st` 与偏移树装进一个类型不依赖结构的盒
子，只被带 ChainRules 规则的函数读取。Zygote 于是对所有结构只变换一次胶水；
规则是普通的 Julia 函数，随原始代码逐结构编译（I1 测得原始部分的份额很
小：61 因子处 `_indexed` 0.06 s、`_keypositions` 0.04 s）。

1. *盒子。*`LenticulumCore._Erased`，`struct _Erased; tree::Any; end`，非参
   数化。它自己的 `_flatten`、`offset_tree`、`_unflatten`、`keys`、
   `isempty` 不定义：每次使用都是显式的，所以忘记解箱的路径响亮失败而非静
   默穿过 `getfield` 求导。
2. *边界。*`_graph_parameter_gradient(ad, fun, ps, args...)` 对
   `θ -> fun(_unflatten_erased(θ, _Erased(offs), _Erased(ps)), args...)` 求
   导：损失收到装箱的树。
   `_unflatten_erased(θ, offs::_Erased, like::_Erased) = _Erased(_unflatten(θ, offs.tree, like.tree))`，
   其规则的拉回解箱余切（`Tangent{_Erased}`，`NamedTuple` `(tree = Δ,)`，
   或零）并调 `_unflatten` 的规则（I1，`LenticulumCoreChainRulesCoreExt`）。
   调用方装自己的上下文（参考树用 `_Erased(ps)`，`_Erased(st)`）。
   `_graph_ad` 的守卫必须看穿盒子（它本就遍历字段；有测试这么说）。非图的
   `_parameter_gradient` 不变。
3. *平坦坐标中的钉住。*`_pinned_parameters(ps, reference_ps, g)` 让 `ps`
   在每个键的活跃坐标（该键第一个节点的 `_active_indices`）上，其余在参考
   值。驱动器中参考与 `ps` 同值，所以钉住只是把非活跃坐标的梯度置零。活跃
   位置在 AD 之外、对图级 θ（经偏移树）一次建好，并对
   `θ -> L(unflatten(_replace_coordinates(θref, active_positions, θ[active_positions])))`
   求导：整个向量一个元素类型，
   `promote_type(eltype(θref), eltype(θ))`，所以 ForwardDiff 下被冻结坐标是
   带零偏导的对偶，如旧的逐键钉住所给，绝不是 `Vector{Real}`（按 Codex 的
   探针修订，见下：朴素的 `ifelse.(mask, θ, θref)` 给出 `Float64` 的冻结叶与
   `Vector{Real}`）。`_replace_coordinates` 每次调用建一个 `Dict`；对图级向
   量用预计算的位置映射或带 `convert` 的掩码，而非每次求值一个 `Dict`。
   `_pinned_parameters` 离开被求导区域；`_functional_infer` 保留自己的钉
   住。
   **一个刻意的值变化。**旧钉住按键展平参考，所以混合元素类型的键被舍入到
   该键的提升类型：Codex 的探针（Codex 工作树中的
   `scratch/i30/flat-mask-probe.jl`）有一个键带活跃的 `Float32` 与冻结的整
   数 `16_777_217`，旧代码喂给因子的是 `16_777_216`。图级 θ 保留它。旧值是
   缺陷（一个被冻结的值被邻居的类型改变），所以取新的；一个测试记录该情
   形。其余一切都必须与旧值完全相等。
4. *按规则读取。*`Mycelium._subtrees(ps::_Erased, nodes)`、
   `Mycelium._states(st::_Erased, nodes, absent)` 返回 `NamedTuple` 方法所
   返回的（每节点一个 `Vector{Any}`），其规则在函数屏障后对解箱的树调
   `_by_key_rrule`（拉回闭包的类型不得由树的类型推断出：其捕获为 `Any`），
   返回 `Tangent{_Erased}(tree = Δ)`。这些路径上 `ps` 与 `st` 的其他读
   （`_replay_forward` 中的 `_indexed`、`_subtree`、`keys(st)`、
   `_keypositions`）要么移出区域，要么同样处理。
5. *重放的状态。*`_replay_run` 取 `st::_Erased` 并装箱返回最终状态；其规
   则解箱进入的状态余切。`_replay_forward` 本就取 `@nospecialize(st)`。
6. *隐式伴随子。*`ctx.ps`、`ctx.st` 是盒子；`_graph_update`、
   `_graph_loss`、`_graph_map_dot`、`_graph_adjoint_loss` 取 `ps::_Erased`；
   Krylov 乘积与稠密求解的反向在装箱的 `ps` 中求导。它们在 `ps` 中返回的
   余切在驱动器把它变成梯度树处一次解箱。
7. *不变的。*值：每个梯度与今天到舍入相同（重放是同序同和，Zygote 与
   ForwardDiff 预期逐位相等；不等处说明）。包络驱动、EM、`infer!` 的规则、
   非图梯度。ForwardDiff 与参考差分跑同样的装箱代码（对它们盒子是普通
   struct）。

**之前（Codex，2026-11-22，`bench/structure_compile.jl`，每进程一个模式，
安静机器）：**首次调用 / 最佳热调用，秒。31、61、121 因子处 Zygote 2.72 /
0.032、5.55 / 0.060、13.75 / 0.116；ForwardDiff 1.61 / 0.0071、2.60 /
0.023、5.81 / 0.087。隐式模式在这些规模下七分钟内没跑完（稠密求解：每坐
标一次反向）；在 `TS="5 10"` 处测它。

**测量是关卡。**改动前后的 `bench/structure_compile.jl`，全部三个模式，
`TS="10 20 40"`（31、61、121 因子），安静机器，每进程一个模式。若 121 因子
处 Zygote 的首次调用不降到至少一半，在步骤 1–5 后停下并给出 SnoopCompile 剖
析（61 因子首次调用的 `@snoop_inference`，按独占时间排序的顶部方法），而不
是继续。

**测试。**改动后的梯度与改动前在随机链与树上相等，覆盖 Zygote、
ForwardDiff、参考差分与隐式伴随子，带冻结键（`freeze`）、绑定键（两个因子
读一个键）、带状态因子、得分耦合与混合割（旧代码作 oracle：改动前记录的
值，或把旧函数拷进测试）。一个结构测试：一个结构编译过之后，新结构上第一
次 Zygote 梯度低于一个界（与热时间的比不稳定；改用 Pullback 类型：两个结构
上 `_coupled_loss` 胶水的 `Zygote.pullback` 给出相等的 `Pullback` 类型）。
守卫看见盒内调用方的对偶。

## 图级树移出 Zygote 的签名（I30）：做了什么（2026-11-22）

由 Mistral 实现（步骤 1–6）与会话（剖析出的另外三个修复、测试）。

**按规范。**`LenticulumCore._Erased` 装箱 `ps`、`st` 与偏移树；
`_graph_parameter_gradient` 对
`θ -> fun(_unflatten_erased(pin(θ), offs_box, like_box), args...)` 求导（关
键字 `pin`）；`Mycelium._subtrees` 与 `_states` 有盒子上的方法与规则；
`_replay_run` 装箱取并返回状态（不装箱状态的方法在它周围装/解箱）；
`_replay`、`_coupled_loss`、`_graph_update`、`_graph_loss`、
`_graph_map_dot`、`_graph_adjoint_loss` 取盒子（并把被给的树装箱）；隐式伴
随子的 `ctx` 持有盒子。钉住：`_graph_pin(g, ps)` 一次建好活跃坐标的位置
（`_graph_posmap`，逐键经其第一个节点的 `_active_indices`），无冻结时返回
`identity`，否则
`θ -> _pin_coordinates_wide(θref, mask, θ)`（一个元素类型）。
`_functional_infer` 保留其逐因子钉住。

**超出规范、来自步骤 1–6 之后的 SnoopCompile 剖析**（工作包的
`scratch/i30/snoop.jl`：61 因子处 3.4 s 首次调用中 3.0 s 是推断，其中
2.56 s 在类型持有树的实例上）：
- *拉回也装箱。*Zygote 的 `Pullback{T,S}` 存它所持拉回的运行时类型，闭包
  的类型持有其捕获的类型：拉回捕获了未装箱树的规则让外层 `Pullback` 类型
  连同反向又依赖结构。盒子上的规则返回
  `LenticulumCore._ErasedPullback(back)`，一个非参数化的可调用物。
- *重放中 `ps` 只读一次。*`_replay` 读子树一次并交给
  `_graph_scalar_of`；两次读让 Zygote 累加整棵树的余切（树类型的
  `NamedTuple` 上的 `accum!!`）。
- *不对抽取做 `map`。*`_coupled_gradient` 用 `map` 与 `only` 收集逐抽取结
  果，其对梯度树（叶是视图）的推断是 0.65 s；现在是进 `Vector{Any}` 的循
  环。
- *每种形式下的状态余切。*Zygote 把装箱状态的余切交给重放规则，形如
  `Tangent{_Erased}`、`Tangent{Any}` 或 `NamedTuple` `(tree = Δ,)`；
  Mistral 的版本只读第一种，于是状态的余切被丢：带状态因子的 Zygote 梯度是
  13.80 而非 66.36，带种子的得分估计是 0.49 而非 6.33（下面的基线）。
  `_part_erased` 三种都取。

**值。**基线的 39 个梯度（两条链、两棵随机树、绑定与冻结键、混合割、带状
态因子、带种子的得分估计；展开与稠密隐式；Zygote、ForwardDiff、参考差
分），由 Codex 在旧代码上记录，除两条 Zygote 记录外逐位相等：一个被冻结坐
标的梯度是 `-0.0` 而非 `0.0`，一个绑定键的梯度差在最后一位
（0.17676345868005777 而非 …5780：两次读的余切现在按子树先加、再按键求
和）。步骤 3 刻意的值变化（被逐键钉住舍入的冻结值）是一个测试。

**实测**（`bench/structure_compile.jl`，每进程一个模式，新结构上的首次调用
/ 最佳热调用，秒；之前：Codex 的运行，隐式模式由会话测）：

| factors | Zygote before | Zygote after | ForwardDiff before | ForwardDiff after |
|---|---|---|---|---|
| 31 | 2.72 / 0.032 | 1.01 / 0.025 | 1.61 / 0.0071 | 0.94 / 0.0065 |
| 61 | 5.55 / 0.060 | 1.18 / 0.047 | 2.60 / 0.023 | 0.87 / 0.022 |
| 121 | 13.75 / 0.116 | 1.61 / 0.090 | 5.81 / 0.087 | 0.98 / 0.086 |

31 因子处的隐式伴随子（Zygote）：之前 18.0 / 6.9 s，之后 6.6 / 4.8 s；
61 处之后 20.9 / 18.7 s（其热时间是稠密求解，每坐标一次反向，运行间相差
一秒以上）。仅步骤 1–6、剖析的修复之前，121 因子处 Zygote 7.03 s：参数的
盒子减半了成本，拉回的盒子做了其余的大部分。

**测试。**`lib/Lenticulum.jl/test/erased_trees.jl`（慢层）：重放胶水的
`Pullback` 类型对两个结构相同，其梯度等于驱动器的；步骤 3 的钉住情形在三个
后端下，被冻结坐标的梯度为零；ForwardDiff 下被冻结坐标是带零偏导的对偶、
向量一个元素类型；固定标签的守卫看见盒内的对偶；盒子没有通用的树方法；
`_unflatten_erased` 的规则；`nothing` 盒子上读取的规则（GLM 的评审发现其
回退对 `_states` 也读了 `_subtrees`，[[LP-077 Findings of the review of
I30]]）。作为 oracle 的旧函数留在 `coupled_keys.jl` 与 `coupled_spec.jl`。

### I30 后续（2026-11-22）

**隐式伴随子。**一次试验在 `_graph_adjoint_loss` 中一次读因子子树，并按因
子 ID gather 更新的任务子树。一条规则把任务余切一遍散射回因子槽。
`MODE=implicit TS="10 20" julia --project=bench bench/structure_compile.jl`，
首次 / 最佳热，秒，每次运行一个进程。

| factors | two reads, run 1 | two reads, run 2 | one read, run 1 | one read, run 2 |
|---|---|---|---|---|
| 31 | 6.38 / 4.7198 | 6.29 / 4.6692 | 6.19 / 4.7532 | 6.18 / 4.6832 |
| 61 | 20.98 / 18.4023 | 20.57 / 18.0857 | 20.53 / 18.5500 | 20.08 / 18.1731 |

61 因子的首次调用降了 2.1–2.4%，未达 20% 的关卡。`_graph_loss` 与
`_graph_update` 中的两次读保留。稠密 Jacobian 与求解主导热时间。梯度记录
器（`scratch/i30open/record-implicit.jl`，用 `julia --project=bench` 运行）
在 20 个梯度中找到一个改变的坐标。Zygote 下的一个绑定键，余切重组移动了它
`2.7755575615628914e-17`。其余 581 个坐标逐位相等。

`julia --project=scratch/i30open/snoop-env scratch/i30open/snoop.jl` 在预
热 16 与 31 之后对 61 因子的恢复代码做剖析。首次调用 20.24 s。SnoopCompile
记录 2.121 s 推断，其中 1.703 s 在匹配图级树签名过滤器的实例上。独占时间最
高的是 `_by_key_rrule`（0.229 s）、`Tangent` 构造器（0.162 s）与 Zygote 的
`NamedTuple` `accum!!`（0.147 s）。剖析在 `scratch/i30open/snoop-61.log`。

**穿过 `infer!` 的 Zygote。**`MODE=infer TS="10 20 40" julia
--project=bench bench/structure_compile.jl` 对最终状态边际均值的平方范数求
导。31、61 与 121 因子处的首次 / 最佳热，秒：2.04 / 0.0105、2.62 / 0.0201
与 4.53 / 0.0385。首次调用跨这些规模增长 2.2×。同一链上带自由能损失的
I30 之前 Zygote 重放增长 5.1×（2.72、5.55 与 13.75 s）。`_functional_infer`
仍用逐因子钉住。见 `bench/structure_compile.md` 与
`scratch/i30open/infer.log`。

**设备钉住。**`lib/MyceliumLearning.jl/test/graph_adjoint_devices.jl` 中
的门控测试用禁用标量索引的 JLArrays。它检查提升后的原始计算、Zygote 余切
与 ForwardDiff 在被冻结坐标处的零偏导。在 JLArrays 0.4.2 上，旧的混合精度
`convert` 广播在 Zygote 下抛
`ArgumentError: Broadcast operation resulting in Union{} is not GPU
compatible`。设备广播现在用类型化的零提升被选值，所以 Zygote 的对偶值保留
其偏导。聚焦运行通过全部七项检查（`scratch/i30open/device-pin.log`）。
JLArrays 0.5.0 的 POCL 后端在此环境对一个普通的递增广播也失败
（`scratch/i30open/jlarray-probe.log`）。

**拉回测试。**`_unflatten_erased`、装箱读取与重放的规则一度返回裸拉回。
`lib/Lenticulum.jl/test/erased_trees.jl` 的既有测试在 `B3 === B4` 上失败而
梯度断言通过。恢复包装后该文件通过全部 19 项检查。见
`scratch/i30open/erased-bare.log` 与
`scratch/i30open/erased-restored.log`。

`_functional_infer` 内部的编译时间分解与 JLArrays 0.5.0 上的验证保持开
放。

## Q20 设备消息路径

Gaussian 得分抽取保留提供的 RNG 流，并在 Cholesky 乘法之前把其正态向量移到
信念的设备上。类别抽取为宿主累积搜索一次传输概率向量，返回结构索引或标签。

空的因子或变量归约给重放目标贡献一个强零。

反向模式的原始计算把每个残差任务转发给调用方的记录器，同时保留自己的重放
磁带。

推断做零次扫掠时该规则对空磁带求导。

反向模式推断对 `PlateSchedule`、`HybridSchedule` 与 `GroupedSchedule` 抛出
`ArgumentError`（传它所分组的那个调度）。收敛图目标的包络梯度，请带其存储
调用 `free_energy_gradient` 并省略 schedule。

得分采样器按协方差的工作精度抽取 Gaussian 噪声。

多余的参数键被图钉住映射拒绝（`ArgumentError`，I17-3），而包络驱动把其从结
果中丢弃。LP-114 的 ML-L8 要求两者一致；拒绝保留，所以拼错的键被抓住而非
得到零梯度。
