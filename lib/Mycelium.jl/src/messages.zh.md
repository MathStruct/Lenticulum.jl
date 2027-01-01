#implementation

> 消息 store 在每条边上保持两个方向。池化与公共重叠规则支持类别与混合
> 信念、带显式排除。似然势加对数密度并给显式粒子重加权。

> 来源：代码：`messages.jl`、`gaussian.jl`、`../test/overlap.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)

实现：消息 store、信念池化、与**两个**排除原则。理论：[[Messages are
Inversions]]。

## store 每条边保持两个方向

使用期间一个任务拥有每个消息 store、如 [[Thread Safety]] 所述。

`to_variable[e]` 与 `to_factor[e]`、加表示"尚未计算"的 `nothing`——它与
"计算了且无信息"（`TrivialBelief()`）不同。分开保持两个方向是*除掉*的替
代——密度表示会做除掉、而一般信念没有它。

`excluded_marginal` 对其他边**重算**乘积、而非把完整边际除以跳过的消
息。除需要密度且数值脆弱；重算每消息花 $O(d_v)$ 且总有定义。

## 两个排除

1. **变量侧**——`excluded_marginal`：$\mu_{v\to f}$ 略去 $\mu_{f\to v}$。
   没有它、因子自己先前的主张作为独立证据回到它、信念指数地过度自信。
2. **因子侧**——在 [[passing|`step!`]] 中：计算 $\mu_{f\to v}$ 时、同一
   边上的进入消息从观测通道中排除。

第二个**不**在设计里；测试套件找到它。见 [[Mycelium]] §1。

## 实现困难

### 1. `combine` 刻意部分（样本–势池化已解决）

| case | result |
|---|---|
| `TrivialBelief` 与任何东西 | 另一个 |
| 一致的 `DiracBelief` | 那个 Dirac |
| **不一致的** `DiracBelief` | **抛出** |
| `DiracBelief` 与任何东西 | 那个 Dirac |
| `CategoricalBelief` 与 `CategoricalBelief` | 逐元素乘积、重归一；不相交支撑抛出 |
| `SampleBelief` 与有 `belief_logdensity` 的信念 | 样本、重加权（有效样本量塌缩时警告） |
| 势与势 | 对数密度为其和的 `LogPotentialBelief` |
| `SampleBelief` 与势 | 经 `belief_logdensity` 的重要性重加权、无重采样 |
| Gaussian、类别（有或无标签）、或混合与势 | 抛出：无精确的任意可调用乘积规则；给粒子或更丰富的势类型 |
| `MixtureBelief` 与另一个受支持的信念 | 逐分量乘积、权按各重叠缩放（`combine_with_overlap` 规则：类别在此、Gaussian 在 Mycelium 的 `gaussian.jl`） |
| 两个 `SampleBelief` | 抛出：都没有密度 |
| 其他任何 | 有信息地抛出 |

样本与混合规则住在 catch-all 方法中、不在新的双参数方法中：既有的
`(Abstract, Dirac)` 与 `(Abstract, Trivial)` 旁任何
`(Specific, Abstract)` 方法都会造成分发歧义（§1b）、而 catch-all 只在无具体规则适
用时到达。

不一致的 Dirac 抛出而非挑一个、因为矛盾的两个硬钳是*接线*错误而非数值
的、错误消息说如何改为表达想要的东西（有限的 `Observed` 精度——软钳、
按 [[Channels and Polarity]]）。

两个 `SampleBelief` 仍不能池化：都没有密度。样本信念现在*可以*与任何
有密度的（Gaussian、类别、混合）经重要性重加权池化、且 `moment_match`
（在 `Lenticulum` 中）把样本投到 Gaussian 上、之后两个粒子集可以相遇。
下面 §1c 的两个担忧如此处理：每次重加权都计算有效样本量、塌缩**警
告**（大样本集低于 10、中等低于样本的 1 %、小的低于 1.5）；缺失的幂等性
是乘积的正确行为（同一证据池化两次就数两次）、所以被记录而非阻止。见
[[Belief Algebra]]、[[Categorical Belief]]、[[Mixture Belief]]。

### 1b. 单位律对唯一可池化的类型不可达

三个单位律方法原来是

```julia
combine(::TrivialBelief, b) = b
combine(a, ::TrivialBelief) = a
combine(a::TrivialBelief, ::TrivialBelief) = a
```

未类型化的第二参数覆盖"任何东西"。对文件底部的 catch-all、

```julia
combine(a::AbstractBelief, b::AbstractBelief) = throw(ArgumentError(...))
```

对 `(TrivialBelief, GaussianBelief)` 匹配 `(TrivialBelief, Any)` 与
`(AbstractBelief, AbstractBelief)` 两者、且**没有一个比另一个更具体**：
第一个左边更窄、第二个右边更窄。Julia 报 `MethodError: combine(...) is
ambiguous`, thrown from inside `excluded_marginal` 第一轮——所以用累加器的
`TrivialBelief` 种子池化一条消息对 `GaussianBelief` 失败、而那是项目中 `combine` 实际能池化的唯一信念类
型。

修复是把单位律在下一级、`AbstractBelief` 处重述：

```julia
combine(::TrivialBelief, b::AbstractBelief) = b
combine(a::AbstractBelief, ::TrivialBelief) = a
```

它*确实*比 catch-all 严格更具体、所以单位总赢。未类型化方法保留、给根
本不是 `AbstractBelief` 的载荷。

> [!warning] 它只是碰巧大声失败
> catch-all 抛出。要是它返回什么——比如 `TrivialBelief`、或"尽力"的池
> 化——歧义就会按方法定义的次序被静默解决、`marginal` 会悄悄丢掉对种
> 子池化的每条消息。**抛出的 catch-all 是把具体性缺陷变成栈迹的东西。**
>
> 本文件的一般教训：上表的每条规则在类型_hierarchy_ 的两个层陈述
> （`Any` 给外来载荷、`AbstractBelief` 给信念）、且只在一层陈述的规则是
> 等着第一个下游信念类型的潜伏歧义。加信念类型不是暴露它的东西——加
> 会被*池化*的信念类型才是。

被 [[The Linear Gaussian Chain]] 与 `Lenticulum` 测试套件中的双因子模型
抓住、而非该包自己的测试（当时那些只用 `DiracBelief` 与
`TrivialBelief`、每个这样的对都有显式方法）。当前套件还检查结构化信
念、粒子加权、与可调用势。**中心操作是"组合两个信念"的包不能用一个信
念类型测试该操作。**

### 1c. 密度*比率*就够、分类器估计一个

一个操作数给势时、最老的样本池化障碍解决了。
`AdversarialFactors.RatioFactor` 发 `LogPotentialBelief(x -> log r(x))`；
既有的 `belief_logdensity` 重加权路径把它应用到粒子腔。两条这样的消息加
其对数势。不要求粒子云的密度、也不为两个云发明密度估计器。

Mycelium 报告严重 ESS 塌缩。重复应用同一证据把它乘两次；乘积不幂等、这
不违反结合或交换。`test/runtests.jl` 检查一个粒子变量上两个比率势的两种
次序与括号、含矩阵与向量之向量的粒子。AdversarialFactors 的
`test/conformance.jl` 经带两个 RatioFactor 的图检查同一代数。

任意可调用不指定精确 Gaussian 或混合后验。本实现还拒绝类别乘积、含带标
签的、而非假设标签如何映射到求值点。更丰富的似然子类型以后可提供那些规
则。

### 1d. 作为类型问题陈述

部分性是困难的形状、非其附带特征。`combine` 接受的对集合是**类型上的关
系**、由方法查找与错误分支动态检查——§1b 记录的歧义缺陷就是把对称多重
分发放到类型格上的部分二元运算时发生的东西。

按支持什么给信念建索引的纪律会把
`combine(SampleBelief, SampleBelief)` 从运行时抛出变成编译期拒绝、并使
*新*信念类型上的条件显式而非由第一次崩溃发现。见 [[The Type
Discipline of a Factor Graph]] §3.1。

### 1e. 有一个已做此事的 Julia 包

`IncrementalInference.jl`（与 `Caesar.jl`、`KernelDensityEstimate.jl`）
执行**非参数信念传播**：信念作为核密度估计、信念函数的*乘积*由多尺度
Gibbs 采样估计、在 Bayes/联合树上。

那就是这个缺口、在生产机器人学中被关闭——经第三条路、既非 §1c 的密度
比率、也非 §1d 的 NCE。这里建的任何东西应先对它测量。见 [[Related
Julia Projects]] §6。

### 2. `combine` 非构造性地结合、而 fold 假设它结合

`marginal` 在关联边上从左到右折 `combine`。密度乘积结合且交换、所以*原
则上*没事；但已实现的 `DiracBelief` 支配规则只因 Dirac 对 Dirac 不一致时
抛出而结合。加一个组合次序敏感的信念类型（比如矩匹配的 Gaussian 投
影）、`marginal` 就静默变成次序依赖。

LP-016 测试对显式归一权检查粒子/势的结合与交换；这些是有限支撑上的代数
检查、非重要性采样精度的保证。

### 3. `belief_distance` 对未知对返回 `Inf`、非 `0`

刻意的。不可验证的残差使 [[passing|`propagate!`]] 跑到 `maxsweeps` 并报
告无法检查收敛。返回 `0` 更方便、会产生静默的假"收敛"报告。浪费的一轮比
错误的答案便宜得多。

`LogPotentialBelief` 只在两个包装的可调用相同（`===`）时返回距离零、否
则 `Inf`。其他势子类型保留保守回退。这不试图认出相差常数的函数、并假设
消息使用期间被捕获的可变数据不变。

### 4. 阻尼常是 no-op

`can_damp` 为 false 时 `damp` 原样返回新消息。这包括势：归一未知、所以凸
混合没有选定的解释。调度器可查 `can_damp`、但当前不自动报告不支持的阻
尼。早先笔记夸大了那个报告。数值 Dirac、同一支撑上的类别信念、相同粒子
上的样本、Gaussian、与分量匹配的混合有既有的阻尼规则。

### 5. store 的 `Vector{Any}`

消息异构（每条边不同信念类型）、所以 store 是 `Vector{Any}`、每次访问是
动态分发。对且简单；替代——逐边类型参数化的 store——会使 `MessageStore`
依赖整个图的信念类型、它们直到第一轮才知道。这个规模上大概是对的权
衡、但它意味着消息传递不会快、假装相反会是误导。

**测量**、同一访问模式带与不带具体类型：`Vector{Any}` **慢 130 倍**、把
无分配的循环变成 19 MB。旁边还有第二个独立发现——一轮对因子数是**二次
的**、因为 `ps` 是用运行时 `Symbol` 查的 `NamedTuple`、对其字段数是线性
的。两者都在 [[Parallelism and Compilation]] §2、基准在
`bench/scaling.jl`。

相关：[[Messages are Inversions]]、[[passing]]、[[Loopy Message
Passing]]、[[Parallelism and Compilation]]、
[[The Linear Gaussian Chain]]

## 公共重叠规则

`combine_with_overlap(c,d)` 返回池化信念与 log ∫p_c p_d。类别对用
log-sum-exp；不相交支撑返回 `(c,-Inf)` 作占位、混合池化丢掉那个零质量
对。Gaussian 对在 Mycelium 的 `gaussian.jl` 中实现、要求正常的 c、并允
许只依赖 d 的加性常数内非正常的 d。没有额外的 `log_overlap` 包装：只要
质量的调用者用 `last`。`test/overlap.jl` 对闭式检查类别和、Gaussian 卷
积、与非正常 Gaussian 重叠差。同伦分支加权用这条公共规则、混合池化的可
用性检查也是。

## LP-011 实现（2026-10-27）

只读消息操作接受内部抽象 store、允许不可变重放元组旁的普通可变
MessageStore。边际与排除边际的读在外部填充的 store 上也强制 detach。
Gaussian 信念协方差的 ChainRules 规则用逆矩阵导数、避免穿过改变原位的
Cholesky 逆求导。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、代价与不支持的组合在
[[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。

## LP-018 有限粒子权（2026-10-29）

粒子距离归一化因子在求和前把权除以其最大值。原始和溢出的有限权现在给与
同比例普通权相同的收敛残差。既有的全零回退不变；重要性重加权已归一最大
移位的对数权。证据：`test/lp018.jl`、"LP-018.9 particle distance
normalises finite overflowing weights"、检查等权与 `(2/3,1/3)` 与
`(1/2,1/2)` 间的独立总变差 `1/6`、带向量与元组权。两条原始向量断言在该
修复前的 `Mycelium-final.log` 中失败。缩放用非改变的除法、所以不可变权
容器仍受支持。

## store 中的块行（2026-11-03）

`MessageStore` 的字段 `to_variable` 与 `to_factor` 是 `EdgeMessages` 而非
`Vector{Any}`。它们以相同方式索引；带盘的图给每个模板边一个块行、可为全
部副本持有一个 `BeliefBlock`、逐边作为视图读（`blocks.md`）。
`has_to_variable` 与 `has_to_factor` 问存储（`_isset`）而非建视图。


## 两个非正常混合分量（2026-11-03）

Gaussian 对的 `combine_with_overlap` 现在也取两个非正常操作数：其乘积
在典范形式中精确（`gaussian.md`、"Products of improper
components"）。非正常的 `c` 与正常的 `d` 仍抛出；`_mixture_product` 如前
把正常操作数放前。`combine(site, mix)` 不再抛出的 LP-019 测试保持通
过。

## 点对类别信念（2026-11-04、LP-023）

`combine(DiracBelief(k), b::CategoricalBelief)` 曾不管 `b` 说什么都返回
点。`b` 下概率为零的点是矛盾（零质量）、所以现在抛出、如两个不同的点。
测试：Mycelium `test/runtests.jl`。

## 元素类型

P32 使混合乘积权跟随分量权与重叠的提升。单个信念贡献精确的中性对数权
`false`、替代 `0.0`。权缓冲不以固定数值类型开始、读每对的重叠时按提升加
宽。无权或参数被收窄；Float64 算术次序不变。Lenticulum 的
`test/p31_element_type.jl` 覆盖 Float32 切换似然与 Float32 Gaussian 先验
的组合。这不改样本重加权、残差比较或不相交支撑的规则。

## 元素类型（P33）

样本重加权从被求值对数密度类型的零开始无权的对数权。给定的权经 Julia
提升与那些密度组合；样本与参数不被转换。归一是功能式的、所以同一算术在
Zygote 与 ForwardDiff 下可微。无权时 `_sample_weights` 用样本数值元素的
浮点提升、否则用给定权的浮点类型。阻尼把那些归一权与其系数提升；所以
Float64 系数可以加宽 Float32 权。样本距离其点约简用中性零。

证据：`test/element_type.jl`、"P33 sample reweighting and damping"、检
查加权与不加权的 Float32 样本、混合 Gaussian 精度、向量与矩阵样本、阻
尼、与匹配的 ForwardDiff/Zygote 重加权梯度。样本矩仍由
`../../LenticulumCore.jl/test/sample_moments.jl` 覆盖（GH-21）。任意密度
选自己的返回类型；该改动不把它们强推进样本的类型。其他信念距离、残差容
差与重要性权警告阈值在 P33 之外。

## 设备数组（Q7）

Adapt 遍历两个消息方向与被钉的值。边与副本索引留在宿主。混合乘积为宿主
侧分量循环读标量权、并把归一输出权放在分量数组的同一后端。

## Q20 设备消息路径

混合对数密度收集标量分量求值、把它们移到对数权的后端再加与约简。返回的
对数密度是标量。

LP-125 R3。同一值上的两个钳是一个钳。ForwardDiff 下它们也必须一起移
动：偏导在舍入内比较（`LenticulumCore._same_tangents`）。若它们不同——
如数据 $x=1$ 与 $\theta=1$ 处算出的 $x=\theta$——$\theta$ 的任何改变使
两个钳互相矛盾。那里没有导数、`combine` 说出这一点而非返回两个之一。每
个偏导独自比较、对每个坐标、参数与阶、带相对两个偏导的容差（`sqrt(eps)`）。
一个钳中为零另一个中是舍入的偏导也因此被拒：这里没有东西说相消的项有多
大。

LP-113 ML-H7。按位置的类别支撑曾把对偶钳直接转换成整数。查找现在取
primal 值、乘积返回原钳。`LP-113 ML-H7` 用标量与单元素对偶钳练习两个参数
次序。

Dirac 阻尼接受数值标量与数值数组。两个值都是数组时其轴必须匹配。

设备阻尼把系数转换到两个输入的提升元素类型。
