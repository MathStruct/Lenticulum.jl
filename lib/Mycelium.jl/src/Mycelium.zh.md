#implementation

> [!note] 2026 年 11 月拆分
> 梯度、耦合、图伴随与 EM 在 [[MyceliumLearning]]；本包只做
> 推断。下文凡描述它们的小节，描述的是现在位于那里的代码。

> 来源：代码：`Mycelium.jl`、`factors.jl`、`free_energy.jl`、`gaussian.jl`、`graph.jl`、`messages.jl`、`passing.jl`、`polarity_resolution.jl`、`schedules.jl`
>
> 理论（CT-ML wiki）：[Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens)

实现：Lenticulum 的因子图与消息传递。这是 **Lux 中没有对应物** 的一层，因为在 Lux 中接线是 DAG，消息顺序由它蕴含。

概念笔记：[[Factor Graphs]]、[[Everything is a Factor]]、[[Messages are Inversions]]、
[[Polarity Resolution]]、[[Schedules]]、[[Bethe Free Energy]]、[[Loopy Message Passing]]。

## 文件地图

| 文件 | 笔记 | 内容 |
|---|---|---|
| `graph.jl` | [[graph]] | 二部结构、边方向、`istree` / `isdag` |
| `polarity_resolution.jl` | [[polarity_resolution]] | 目标 + 可用消息 → `Polarity`；合法性 |
| `messages.jl` | [[messages]] | 存储、`combine`、两条排斥原则 |
| `schedules.jl` | [[schedules]] | 树 / flooding / 前向-后向 / 残差 |
| `passing.jl` | [[passing]] | 执行调度；收敛报告 |
| `free_energy.jl` | [[free_energy]] | 计数数、Bethe、分级能量 |
| `factors.jl` | [[factors]] | 数据、先验、损失、优化器、中继 |
| `gaussian.jl` | [[lib/Mycelium.jl/src/gaussian|gaussian]] | 高斯规则：加法汇聚、密度、熵、阻尼、乘积 |

## 依赖

`LenticulumCore`（因子接口与信念/能量类型）、`LuxCore`（参数
树）、`Random`、`DispatchDoctor`，以及用于高斯规则的标准库 `LinearAlgebra`。**没有图库**：这里需要的邻接结构
小、二部、带通道标签，任何图库都需要改造而非直接
可用。没有求解器、没有 AD、没有分布——与 `LenticulumCore` 同样的纪律。

## 状态

可用且已测试（`test/runtests.jl`）：图结构与它的两个无环性概念、
极性解析与合法性、两条排斥原则、全部调度生成器、
带阻尼与收敛报告的消息循环、计数数算术、
分级/Bethe 自由能，以及包括三个优化器规则在内的五个结构因子。

仍部分可用：一般的 `belief_logdensity` / `combine` 支持与跨多个
通道的联合消息。`ResidualSchedule` 的执行在 `passing.jl` 中实现；测试集
`ResidualSchedule, uninformative available_channels, PriorFactor, and Check 4`
在中继链上检查收敛。

## 为此对 `LenticulumCore` 所做的三项修正

它们属于接口包而非下游，所以加在了那里：

- `supported_polarities(factor)`——`supports_polarity` 的*可列表*形式。可列表时它必须完整，超过文档规定的上限可以抛出异常。结构
  谓词可以不列出而覆盖。极性解析本身从目标与可用消息构造
  指派并测试 `supports_polarity`。
- `isunidirectional(factor)`——恰好一个受支持的极性。
- `islearnable(factor)` / `isfrozen(factor)`——把用户的"不可学习因子"做成
  trait。`islearnable` 默认为 `parameterlength > 0`，识别优化器候选。
  `isfrozen` 为本次运行固定全部参数，同时保留对输入的导数。
  图局部的 `freeze` 选择子树；优化器状态排除被冻结的坐标。

`Mycelium` 在本地加了第四个：`issink(factor)`——受支持的极性为**零**。损失与
监视器是汇（sink），这是单向与双向之外的第三种情形。

## 实现中的困难

### 1. 测试发现的两个设计未曾预料的 bug

两者都给出貌似合理的错误答案而非报错，所以都值得记录。

**树调度必须按边方向剪枝。**第一版生成全部 $2|E|$
条消息，在损失节点抛出 `PolarityError`：`Absorbing` 边不能承载
因子 → 变量消息。修复是过滤，且 `TreeSchedule.pruned` 计数被丢弃的部分——
浮出而非吞掉，这样接线真的错误的图能被看见。见 [[schedules]] §1。

**排斥原则必须执行两次。**变量一侧的排斥
（$\mu_{v\to f}$ 省略 $\mu_{f\to v}$）是设计好的；**因子**一侧没有。在计算 $\mu_{f\to v}$ 时，*同一条边*上的传入消息不得计入
观测通道，否则目标同时被解析为 `Observed` 与 `Unobserved`。

它*抛出*而非静默算错，这份运气来自一个出于别的原因所做的设计决定：`Polarity{names}` 把通道名放在它的**类型**里，于是重复
指派是构造错误。若用 `Dict`，一个会覆盖另一个，因子会悄悄地以自己的
预测为条件。类型域表示的性能论证（[[channels]] §"Why the polarity is in the type"）结果
只是次要的理由。

### 2. 又两次命名冲突

`Mycelium.scalar_free_energy` 与 `LenticulumCore.scalar_free_energy` 冲突。处理：
**扩展**既有函数而非另定义一个——图与因子的标量自由能
是同一概念的两个尺度，两个同名的导出绑定会迫使每个用户消歧。

此后，把 `names(Mycelium)` 对照 `Base` 与 `LenticulumCore` 做穷举扫描，
剩余冲突为零。每个包值得做一次，而不是在测试里一个个发现——这是项目里
第三、第四次这样的冲突（`Channel`、`precision` 是头两次）。

### 3. `combine` 才是真正的缺口

汇聚两条一般信念需要密度。已实现：`TrivialBelief` 作单位元、
`DiracBelief` 幂等、`DiracBelief` 支配（$\rho_{in}=\infty$ 钳制）、以及
矛盾的 Dirac **抛出异常**——两个不一致的硬钳制是接线错误，不是
数值错误。其余一切都有带信息的抛出。

这与 `open_model.md` §4 记录的是同一个开放问题：信念表示无法在
有一个能跑的因子可供对照之前设计。每个下游特性（粒子
消息、共轭消息、矩匹配）都被它挡住，这是下一个最需要
解锁的东西。

### 4. 收敛不总是可验证

`belief_distance` 对无法比较的对返回 `Inf`，使 `propagate!` 跑满
`maxsweeps` 并报告收敛不可验证。返回 `0` 会更方便，并产生静默的假"已收敛"
报告。**浪费一次扫掠远比错误答案便宜**，所以用 `Inf`；原因字符串明确说明这一点。

### 5. 参数：隐藏还是暴露，由图决定

一个因子的参数可以放在 `ps` 里（Lux 风格，隐藏），或被**暴露为通道**
从而成为变量——这正是让优化器成为普通因子的机制
（[[Everything is a Factor]]）。两者都支持，但还没有东西*检查*一张
图对此是否一致：把一个参数暴露、同时又经 `ps` 穿线，会静默地
重复计数。缺一个针对此的验证。

### 6. 未实现的东西，以及为何不实现

- **联合消息**，即一次跨多个通道。一条消息只面向一个变量，于是
  耦合多个未观测通道的因子丢弃它们之间的关联——这是
  [评注 16](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens#parallel-composition-is-lax) 的平均场松弛在消息层面的体现。不是
  疏忽；修复它意味着决定在哪里为联合表示付出代价。
- **一般的残差诊断。**`ResidualSchedule` 能执行，但其收敛报告
  度量消息变化，而非带环后验的正确性。
- **图伴随。**有限的已实现调度重放在 [[gradient_couplings]] 中实现；
  [[graph_adjoint]] 实现了选择开启的 CPU 消息不动点伴随。原生
  Enzyme/Mooncake 重放与设备隐式坐标仍是开放问题。信念与
  参数更新保持分离。

相关：[[LenticulumCore]]、[[AutoBayes to Lenticulum]]、[[Factor Graphs]]

## LP-011 实现（2026-10-27）

逐边耦合、detach、图局部子集冻结与独立的
StraightThroughFactor 已在文档规定的静态 CPU 领域实现。混合
语义、不确定性返回与显式限制见
[[gradient_couplings]]。上文的原选项 2 限制已成历史。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、代价与不受支持的组合
在 [[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。

## 设备数组（Q7）

Adapt 是直接依赖。Mycelium 为其图数据与高斯代数复用核心的存储与分解钩子。
