#implementation

> 消息 store 在每条边上保留两个方向。池化和公共重叠规则支持类别及混合信念，并带有显式排除。似然势添加对数密度，并对显式粒子重加权。

> 来源：代码：`messages.jl`、`gaussian.jl`、`../test/overlap.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

实现内容：消息 store、信念池化和**两个**排除原则。理论：[[Messages are Inversions]]。

## store 在每条边上保留两个方向

使用期间，每个消息 store 由一个任务独占，如 [[Thread Safety]] 所述。

`to_variable[e]` 和 `to_factor[e]` 之外，还用 `nothing` 表示“尚未计算”——它与
“已计算但无信息”（`TrivialBelief()`）不同。分别保留两个方向是*除掉*消息的替代做法；密度表示可以除掉，但一般信念不支持这一操作。

`excluded_marginal` 会对其他边**重新计算**乘积，而不是把完整边际除以被跳过的消息。除法需要密度且数值脆弱；重算每条消息耗时 $O(d_v)$，且总有定义。

## 两个排除

1. **变量侧**——`excluded_marginal`：$\mu_{v\to f}$ 略去 $\mu_{f\to v}$。没有它，因子先前的主张会作为独立证据返回，导致信念指数级过度自信。
2. **因子侧**——在 [[passing|`step!`]] 中：计算 $\mu_{f\to v}$ 时，将同一边上的进入消息从观测通道中排除。

第二个原则**不**在原设计中；是测试套件发现的。见 [[Mycelium]] §1。

## 实现困难

### 1. `combine` 刻意部分（样本–势池化已解决）

| 情形 | 结果 |
|---|---|
| `TrivialBelief` 与任意输入 | 另一个 |
| 一致的 `DiracBelief` | 那个 Dirac |
| **不一致的** `DiracBelief` | **抛出** |
| `DiracBelief` 与任意输入 | 那个 Dirac |
| `CategoricalBelief` 与 `CategoricalBelief` | 逐元素相乘并重归一；支撑不相交时抛出异常 |
| `SampleBelief` 与有 `belief_logdensity` 的信念 | 返回样本并重加权（有效样本量塌缩时警告） |
| 势与势 | 对数密度为其和的 `LogPotentialBelief` |
| `SampleBelief` 与势 | 通过 `belief_logdensity` 作重要性重加权，不重采样 |
| Gaussian、类别（有或无标签）、或混合与势 | 抛出异常：不存在精确的任意可调用乘积规则；请提供粒子或更丰富的势类型 |
| `MixtureBelief` 与另一个受支持的信念 | 逐分量相乘，权重按各重叠缩放（`combine_with_overlap` 规则：类别规则在此，Gaussian 规则见 Mycelium 的 `gaussian.jl`） |
| 两个 `SampleBelief` | 抛出异常：两者都没有密度 |
| 其他任意输入 | 抛出含说明信息的异常 |

样本和混合规则位于 catch-all 方法中，而不在新的双参数方法中：既有的
`(Abstract, Dirac)` 与 `(Abstract, Trivial)` 旁任何
`(Specific, Abstract)` 方法都会造成分发歧义（§1b）；catch-all 只在没有具体规则适用时才会执行。

不一致的 Dirac 会抛出异常而不是选其中一个，因为互相矛盾的两个硬钳是*接线*错误，而非数值错误；错误消息会说明如何改用想要的表达（有限的 `Observed` 精度——软钳，见 [[Channels and Polarity]]）。

两个 `SampleBelief` 仍不能池化，因为两者都没有密度。现在，样本信念*可以*通过重要性重加权，与任何具有密度的信念（Gaussian、类别、混合）池化；`moment_match`
（在 `Lenticulum` 中）把样本投影到 Gaussian 上后，两个粒子集就可以相遇。下面 §1c 的两个担忧处理如下：每次重加权都计算有效样本量，塌缩时**警告**（大样本集低于 10，中等样本集低于样本数的 1 %，小样本集低于 1.5）；乘积不具有幂等性是正确行为（同一证据池化两次就会计算两次），所以记录这一点而不阻止。见
[[Belief Algebra]]、[[Categorical Belief]]、[[Mixture Belief]]。

### 1b. 单位律对唯一可池化的类型不可达

三个单位律方法原来是

```julia
combine(::TrivialBelief, b) = b
combine(a, ::TrivialBelief) = a
combine(a::TrivialBelief, ::TrivialBelief) = a
```

未类型化的第二参数覆盖“任意输入”。对于文件底部的 catch-all：

```julia
combine(a::AbstractBelief, b::AbstractBelief) = throw(ArgumentError(...))
```

对 `(TrivialBelief, GaussianBelief)`，`(TrivialBelief, Any)` 和
`(AbstractBelief, AbstractBelief)` 两者都匹配，且**两者没有一个比另一个更具体**：第一个在左边更窄，第二个在右边更窄。Julia 报 `MethodError: combine(...) is ambiguous`，错误在 `excluded_marginal` 内部抛出，发生在第一轮——因此，用累加器的
`TrivialBelief` 种子池化消息时，`GaussianBelief` 会失败，而它是项目中 `combine` 实际能池化的唯一信念类型。

修复方法是把单位律下移一级，在 `AbstractBelief` 处重新陈述：

```julia
combine(::TrivialBelief, b::AbstractBelief) = b
combine(a::AbstractBelief, ::TrivialBelief) = a
```

它*确实*比 catch-all 严格更具体，所以单位律总会胜出。未类型化方法保留，用于根本不是 `AbstractBelief` 的载荷。

> [!warning] 它之所以大声失败只是碰巧
> catch-all 会抛出异常。如果它返回某个值——例如 `TrivialBelief` 或“尽力”池化的结果——歧义就会按方法定义的次序被静默解决，`marginal` 会悄悄丢掉每条与种子池化的消息。**抛出异常的 catch-all 把具体性缺陷变成了栈迹。**
>
> 本文件的一般教训：上表的每条规则都在类型层级的两个层级上陈述（`Any` 用于外来载荷，`AbstractBelief` 用于信念）；只在其中一个层级陈述的规则，会留下等待第一个下游信念类型出现的潜伏歧义。问题不是新增信念类型会暴露它，而是新增会被*池化*的信念类型才会暴露它。

问题由 [[The Linear Gaussian Chain]] 和 `Lenticulum` 测试套件中的双因子模型发现，而不是由该包当时的测试发现；那些测试只使用 `DiracBelief` 和
`TrivialBelief`，而且每对都有显式方法。当前套件还检查结构化信念、粒子加权和可调用势。**中心操作是“组合两个信念”的包，不能只用一种信念类型测试该操作。**

### 1c. 密度*比率*就足够，分类器负责估计它

当一个操作数提供势时，最老的样本池化障碍就解决了。
`AdversarialFactors.RatioFactor` 发出 `LogPotentialBelief(x -> log r(x))`；现有的 `belief_logdensity` 重加权路径将它应用到粒子腔。两条这样的消息会相加其对数势。这里不要求粒子云的密度，也不会为两个云发明密度估计器。

Mycelium 报告严重的 ESS 塌缩。重复应用同一证据会把它乘两次；乘积不幂等，但这不违反结合律或交换律。`test/runtests.jl` 检查一个粒子变量上两个比率势的两种次序和括号，包括矩阵和向量之向量的粒子。AdversarialFactors 的
`test/conformance.jl` 通过含两个 RatioFactor 的图检查同一代数。

任意可调用对象并不指定精确的 Gaussian 或混合后验。本实现还拒绝类别乘积，包括带标签的情形，而不是假设标签如何映射到求值点。更丰富的似然子类型以后可以提供这些规则。

### 1d. 表述为类型问题

部分性是困难本身的形状，而非附带特征。`combine` 接受的参数对集合是**类型上的关系**，由方法查找和错误分支动态检查；§1b 记录的歧义缺陷，正是要求对称多重分发在类型格上解析部分二元运算时发生的问题。

按支持的操作给信念建索引的纪律会把
`combine(SampleBelief, SampleBelief)` 从运行时抛出改为编译期拒绝，并使
*新*信念类型的条件显式，而不是等到第一次崩溃才发现。见 [[The Type Discipline of a Factor Graph]] §3.1。

### 1e. 已有 Julia 包实现了这一功能

`IncrementalInference.jl`（与 `Caesar.jl`、`KernelDensityEstimate.jl`）执行**非参数信念传播**：信念表示为核密度估计，信念函数的*乘积*通过多尺度
Gibbs 采样估计，计算在 Bayes/联合树上进行。

这正好填补了这个缺口，而且已在生产机器人学中使用——走的是第三条路，既非 §1c 的密度比率，也非 §1d 的 NCE。这里构建的任何东西都应先与它比较测量。见 [[Related Julia Projects]] §6。

### 2. `combine` 并非天生满足结合律，而折叠假定它满足

`marginal` 在关联边上从左到右折叠 `combine`。密度乘积满足结合律和交换律，所以*原则上*没有问题；但已实现的 `DiracBelief` 支配规则，只因为不一致的 Dirac 对会抛出异常才满足结合律。如果加入一个组合对次序敏感的信念类型（例如矩匹配的 Gaussian 投影），`marginal` 就会静默变为次序依赖。

LP-016 测试对照显式归一化权重，检查粒子/势的结合律和交换律；这些是有限支撑上的代数检查，不是对重要性采样精度的保证。

### 3. `belief_distance` 对未知对返回 `Inf`，而不是 `0`

这是刻意设计。无法验证的残差会使 [[passing|`propagate!`]] 运行到 `maxsweeps`，并报告无法检查收敛。返回 `0` 虽然更方便，却会产生静默的假“收敛”报告。浪费一轮扫掠比给出错误答案的代价低得多。

`LogPotentialBelief` 只在两个包装的可调用对象相同（`===`）时返回零距离，否则返回 `Inf`。其他势子类型保留保守回退。这里不尝试识别相差常数的函数，并假设消息使用期间被捕获的可变数据不变。

### 4. 阻尼常是空操作

`can_damp` 为 false 时，`damp` 原样返回新消息。这包括势：归一化未知，所以凸混合没有选定的解释。调度器可以检查 `can_damp`，但目前不会自动报告不支持的阻尼。早先笔记夸大了该报告。数值 Dirac、同支撑上的类别信念、相同粒子上的样本、Gaussian 和分量匹配的混合已有阻尼规则。

### 5. store 的 `Vector{Any}`

消息是异构的（每条边的信念类型不同），所以 store 使用 `Vector{Any}`，每次访问都是动态分发。这是正确且简单的做法；替代方案——逐边类型参数化的 store——会使 `MessageStore`
依赖整个图的信念类型，而这些类型直到第一轮才会知道。在这个规模上，这大概是合理的权衡，但它意味着消息传递不会很快；假装相反会误导读者。

**测量**：在相同访问模式下对比有无具体类型，`Vector{Any}` **耗时是具体类型版本的 130 倍**，并使原本无分配的循环产生 19 MB 分配。旁边还有第二个独立发现——一轮扫掠的复杂度随因子数**二次增长**，因为 `ps` 是用运行时 `Symbol` 查找的 `NamedTuple`，查找复杂度随字段数线性增长。两者都见 [[Parallelism and Compilation]] §2，基准见
`bench/scaling.jl`。

相关：[[Messages are Inversions]]、[[passing]]、[[Loopy Message Passing]]、[[Parallelism and Compilation]]、
[[The Linear Gaussian Chain]]

## 公共重叠规则

`combine_with_overlap(c,d)` 返回池化信念和 log ∫p_c p_d。类别对使用
log-sum-exp；支撑不相交时返回 `(c,-Inf)` 作占位，混合池化会丢掉这个零质量对。Gaussian 对在 Mycelium 的 `gaussian.jl` 中实现，要求 c 正常，并允许 d 非正常，但只相差一个只依赖 d 的加性常数。没有额外的 `log_overlap` 包装：只需要质量的调用者使用 `last`。`test/overlap.jl` 对照闭式检查类别求和、Gaussian 卷积和非正常 Gaussian 重叠差。同伦分支加权使用这条公共规则，混合池化的可用性检查也使用它。

## LP-011 实现（2026-10-27）

只读消息操作接受内部抽象 store，允许普通可变的
MessageStore 与不可变重放元组并存。即使在外部填充的 store 上，边际和排除边际的读取也强制 detach。
Gaussian 信念协方差的 ChainRules 规则使用逆矩阵导数，避免穿过会原地修改的
Cholesky 逆求导。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 和
`test/gradient_couplings.jl`。API、混合 Jacobian、代价和不支持的组合见
[[gradient_couplings]] 和 [[L-SPEC-002 Stop Gradient]]。

## LP-018 有限粒子权（2026-10-29）

粒子距离的归一化因子在求和前将权除以其最大值。原始和会溢出的有限权，现在会得到与同比例普通权相同的收敛残差。既有的全零回退不变；重要性重加权已经归一化最大移位后的对数权。证据：`test/lp018.jl`，“LP-018.9 particle distance
normalises finite overflowing weights”，检查等权，以及 `(2/3,1/3)` 和
`(1/2,1/2)` 之间的独立总变差 `1/6`，使用向量和元组权。两条原始向量断言在修复前的 `Mycelium-final.log` 中失败。缩放使用非原地除法，因此不可变权容器仍受支持。

## store 中的块行（2026-11-03）

`MessageStore` 的字段 `to_variable` 和 `to_factor` 是 `EdgeMessages` 而非
`Vector{Any}`。它们的索引方式相同；带盘的图给每个模板边一个块行，可为所有副本持有一个 `BeliefBlock`，并逐边作为视图读取（`blocks.md`）。
`has_to_variable` 和 `has_to_factor` 查询存储（`_isset`），而不是构建视图。


## 两个非正常混合分量（2026-11-03）

Gaussian 对的 `combine_with_overlap` 现在也接受两个非正常操作数：其乘积在典范形式中精确（`gaussian.md`，“Products of improper
components”）。非正常的 `c` 与正常的 `d` 仍会抛出异常；`_mixture_product` 仍像以前一样把正常操作数放前面。`combine(site, mix)` 不再抛出异常的 LP-019 测试继续通过。

## 点对类别信念（2026-11-04，LP-023）

`combine(DiracBelief(k), b::CategoricalBelief)` 以前无论 `b` 是什么都返回点。在 `b` 下概率为零的点是矛盾（零质量），所以现在会抛出异常，与两个不同点的情形相同。测试：Mycelium `test/runtests.jl`。

## 元素类型

P32 让混合乘积权遵循分量权重和重叠的类型提升规则。单个信念贡献精确的中性对数权
`false`，替代 `0.0`。权缓冲不是以固定数值类型开始，而是在读取每对重叠时按类型提升加宽。不会收窄权重或参数；Float64 算术次序不变。Lenticulum 的
`test/p31_element_type.jl` 覆盖 Float32 切换似然和 Float32 Gaussian 先验的组合。这不会改变样本重加权、残差比较或支撑不相交时的规则。

## 元素类型（P33）

样本重加权时，无权对数权从被求值对数密度类型的零开始。给定权重通过 Julia
类型提升与这些密度组合；样本和参数不作转换。归一化是函数式的，因此同一算术在
Zygote 和 ForwardDiff 下可微。未提供权重时，`_sample_weights` 使用样本数值元素的浮点提升类型，否则使用给定权重的浮点类型。阻尼会提升这些归一权重及其系数，因此
Float64 系数可以加宽 Float32 权重。样本距离的点约简使用中性零。

证据：`test/element_type.jl`，“P33 sample reweighting and damping”，检查加权和未加权的 Float32 样本、混合 Gaussian 精度、向量和矩阵样本、阻尼，以及匹配的 ForwardDiff/Zygote 重加权梯度。样本矩仍由
`../../LenticulumCore.jl/test/sample_moments.jl` 覆盖（GH-21）。任意密度选择自己的返回类型；该改动不会把它们强行转换为样本的类型。其他信念距离、残差容差和重要性权警告阈值不属于 P33。

## 设备数组（Q7）

Adapt 遍历两个消息方向和被钉的值。边和副本索引留在宿主。混合乘积在宿主侧分量循环中读取标量权重，并把归一化输出权重放在与分量数组相同的后端。

## Q20 设备消息路径

混合对数密度收集标量分量求值，将它们移到对数权重的后端，再相加和约简。返回的对数密度是标量。

LP-125 R3。同一值上的两个钳是一个钳。在 ForwardDiff 下，它们也必须一起移动：偏导在舍入误差内比较（`LenticulumCore._same_tangents`）。如果它们不同——例如数据 $x=1$ 与 $\theta=1$ 处算出的 $x=\theta$——$\theta$ 的任何改变都会使两个钳互相矛盾。那里没有导数，`combine` 会说明这一点，而不是返回其中一个。每个偏导都单独比较，覆盖每个坐标、参数和阶，容差相对于两个偏导（`sqrt(eps)`）。某个偏导在一个钳中为零，在另一个中仅为舍入误差，也因此会被拒绝：这里没有任何信息说明相消项有多大。

LP-113 ML-H7。按位置的类别支撑以前会把对偶钳直接转换成整数。现在查找取
原始值，乘积返回原钳。`LP-113 ML-H7` 用标量和单元素对偶钳练习两种参数次序。

Dirac 阻尼接受数值标量和数值数组。两个值都是数组时，其轴必须匹配。

设备阻尼将系数转换为两个输入的提升元素类型。
