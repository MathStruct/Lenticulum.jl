#implementation

> 结构因子及其局部自由能契约、包括它们是否读腔消息。

> 来源：代码：`factors.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Parametric Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Parametric-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens) · [Gradient Based Learning with Parametric Lenses](https://mathstruct.org/CategoryTheory-ML-Wiki/Gradient-Based-Learning-with-Parametric-Lenses)

实现：结构因子——数据、先验、损失、优化器、中继。理论：[[Everything is
a Factor]]。

## 为什么这些是因子

由 AutoBayes 评注 24 强制：复合损失是真正的变分自由能、只当**先验是单独
的因子**、带平凡求逆、能量 $-\log p_\pi$、零熵。先验如此后、数据
（Dirac 先验）、损失（能量、无求逆）、以及——参数可作为通道暴露
后——优化器也都如此。

| type | edges | learnable | polarities | energy |
|---|---|---|---|---|
| `DataFactor` | `Emitting` | 否 | 1 | $0$ |
| `InputFactor` | `Emitting` | 否（从*状态*读其值） | 1 | $0$ |
| `PriorFactor` | 图自由能须 `Bidirectional` | 可选 | 1 | $-\log p_\pi(x)$ |
| `LossFactor` | `Absorbing` | 否 | **0**（汇） | $f(\ldots)$ |
| `RelayFactor` | 图自由能须 `Bidirectional` | 否 | 2 | $0$（自由能 $-H(q)$） |
| `OptimiserFactor` | `Bidirectional` | 否（持*状态*） | 1 | $0$ |

`LossFactor` 有**零**个极性是单向与双向之外的第三种情形：一个**汇**、恰
对应 Cruttwell 等人的学习率帽——终止一条线的透镜 $(L,L')\to(1,1)$。

`issink(f)` 委托给 `LenticulumCore.hasnopolarity(f)`。其默认仍检查
`supported_polarities(f)` 是否为空。列表高昂的因子覆盖核心谓词、所以结
构汇检查无需枚举（LP-017）。

## 腔消息 trait

`uses_cavity` 默认 `false`。`PriorFactor` 以 `true` 覆盖、因为其因子信
念把先验与进入腔组合。`LossFactor` 也返回 `true`：它读进入点来求值损
失。`DataFactor`、`InputFactor`、`RelayFactor` 与 `OptimiserFactor` 在
`local_free_energy` 中忽略进入消息并返回零、所以保持 `false`。

`uses_cavity == true` 的因子、图自由能求值以 `ArgumentError` 拒绝
`Emitting()` 边；因子也要发送时用 `Bidirectional()`。这与支持的消息极性
无关：先验仍只发射自己的信念。允许边上的 `nothing` 仍是局部方法的有效
输入。Mycelium testset "LP-014: cavity messages and edge directions" 检
查 trait 值与守卫；见 [[free_energy]] 与 [[LP-014 Emitting edges drop
the cavity message from the free energy]]。

## 优化器规则是 Cruttwell 的表的逐字翻译

| rule | `get` $U(s,p)$ | `put` $U^*(s,p,\bar p)$ |
|---|---|---|
| `GradientDescent(η)` | $p$ | $(s,\ p - \eta\bar p)$ |
| `Momentum(η,γ)` | $p$ | $s' = \gamma s - \eta\bar p$；$(s',\ p+s')$ |
| `Nesterov(η,γ)` | $p + \gamma s$ | 如动量 |

**Nesterov 是唯一有非平凡 `get` 的**——优化器必须是透镜而非函数的原
因。测试套件断言 `rule_get(nesterov, s, p) != p` 而
`rule_get(gd, s, p) == p`、因为那个不等式*就是*
[Learning Components as Parametric Lenses](https://mathstruct.org/CategoryTheory-ML-Wiki/Gradient-Based-Learning-with-Parametric-Lenses)
§3.4 的内容。

## 先验的精确博弈量

`PriorFactor` 对 Dirac 与类别信念有博弈级 `free_energy` 与 `entropy`、
都是标量：`nlogp`（有限和）的期望减熵、与熵。任意 `nlogp` 的 Gaussian
信念没有精确期望、所以它们抛出而非复用 `local_free_energy` 中的近似。在
"PriorFactor exact game free energy and entropy" 中测试。

## 实现困难

### 1. 到处 `NamedTuple{(f.channel,)}` 类型不稳定

`DataFactor`、`PriorFactor` 与 `OptimiserFactor` 把通道名存为**字段**、
所以每个 `channels`、`supported_polarities` 与 `supports_polarity` 调用
从运行时 `Symbol` 建 `NamedTuple`。编译器不能特化、极性的类型在调用点未
知、尽管建好后具体。

把通道变成**类型参数**（`DataFactor{ch,T}`）会修复它、并使 [[channels]]
的极性进类型论证真正兑现。未做、因为它会经每个结构因子传播类型参数、人
机工程学变差。这与 [[polarity_resolution]] §3 是同一抱怨、共享一个修
复。

### 2. `local_free_energy` 是第二个自由能入口

`LenticulumCore.free_energy(factor, π, y, ps, st)` 把先验从观测分开；
`Mycelium.local_free_energy(factor, beliefs, ps, st)` 一次取全部通道。
一个概念两个函数。

理由是真实的——图中没有区分的划分直到选定极性、且自由能是因子的性质、
非任何一条消息的——但两个入口仍是坏味道、调用方可实现一个不实现另一个
而得到令人困惑的 `ArgumentError` 而非缺方法错误。从选定极性的
`free_energy` 推导的通用 `local_free_energy` 更好、且不一定良定义。

### 3. `LossFactor` 要求 Dirac 信念

能量是逐点的
（[Definition 20](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)）、
所以需要样本。`point` 从 `DiracBelief` 提取一个、对其他**抛出**、而非静
默取均值。

抛出是对的——均值不是样本、且对任何非线性 $l$ 有
$\mathbb{E}[l(x)] \ne l(\mathbb{E}[x])$、与 [[Scalar and Multivariate
Energy]] §5 量化的同一 Jensen 间隙。这把 `LossFactor` 限制在进入 Dirac
信念。`PriorFactor` 直接处理类别期望、Gaussian 期望带其 docstring 中的
限定。

### 4. `OptimiserFactor.factor_message` 按约定读 `st.p` 与 `st.state`

没有声明的状态模式。`factor_message` 显式检查两个字段都存在、缺任一时
抛 `ArgumentError`；状态值本身保持未类型化。

### 5. `optimiser_step` 与消息传递分开、刻意

参数更新每**训练**步一次；消息每**推断**轮一次。合并它们（在信念轮内更
新参数）是静默缺陷的经典来源、所以 `optimiser_step` 根本不可从 `step!`
到达。代价是训练循环须交错两个调度：`MyceliumLearning.train!` 做到
（[[train]]）。

### 6. `PriorFactor.learnable` 是 `Bool` 字段、非 trait 分发

`islearnable(f) = f.learnable`、所以是运行时值。其他每个因子从其类型回
答。不一致、且意味着先验的 `islearnable` 不能常量折叠。它存在是因为以自
然参数参数化的先验是最可能可学的结构因子
（[[AutoBayes Examples as Factor Graphs|Example 1]] 的混合概率）、为它强
制新类型 seemed 更差。值得重新审视。

相关：[[Everything is a Factor]]、
[Learning Components as Parametric Lenses](https://mathstruct.org/CategoryTheory-ML-Wiki/Gradient-Based-Learning-with-Parametric-Lenses)、
[[passing]]、[[Factors are Parameterized Statistical Games]]

## 博弈量与合规（2026-10-26）

`DataFactor` 是被钳的源：其博弈能量与熵为零、匹配其常量图贡献。
`RelayFactor` 是同一零对的恒等博弈。它们的逐点能量现在暴露该约定。
`PriorFactor.energy` 求值 `nlogp(x)`；其既有精确 Dirac/类别博弈方法不
变。

`LossFactor` 是无推断变量的终端博弈。把全部观测作为 `y` 放进
`NamedTuple`、点或 Dirac 信念。`free_energy` 求值损失、`entropy` 返回
同形状的零（标量或向量）。没有装配的透镜、极性或典范逐点 `x/a/y` 划
分。非点信念被 `point` 拒绝。`OptimiserFactor` 是有状态的更新规则而非推
断博弈：两个博弈方法都抛 `ArgumentError`。其图贡献保持零、无逐点能量。

`test/conformance.jl` 按相对路径包含唯一的仓库检查器；无需生产依赖或重
复检查器。Data、Prior 与 Optimiser 在其一元极性用其直接消息路径、
Relay 两个极性都用。Optimiser 显式退出逐点与博弈检查。Loss 用
`p = nothing`（汇）带逐点/消息退出；其标量与向量终端博弈仍检查博弈/图
一致。Fixture 用固定钳、独立归一的类别概率与初等损失。这检查声明的记账
约定、而非数据源的分布熵。


## 设备优化器系数（2026-10-27）

GradientDescent、Momentum 与 Nesterov 的 GPUArraysCore 方法把学习率/
动量系数转换到参数元素类型。这防止 Float64 配置标量加宽 Float32 设备参
数。CPU 方法与全部公共规则签名不变。JLArrays 测试对 CPU 公式比较
get/put 并断言设备/元素类型保持；图测试也练习默认学习率。见
`lib/ImplicitLayers.jl/test/device_arrays.jl`。

## 中继的熵（2026-10-29、LP-019 项 1）

中继是等式因子。其能量为零、但其 Bethe 信念 $q(a)\,\delta(a = b)$、$q$
为池化的进入消息、有 $q$ 相对对角上测度的熵。图自由能给中继变量多计一
个自由度、中继的 $-H(q)$ 消掉它。用之前的零贡献、中继到第二个变量的类
别先验 `[0.3, 0.7]` 给 $F = H(p) = 0.6109$ 而非 $0$；Gaussian 先验给其微
分熵。`local_free_energy(::RelayFactor)` 现返回 $-H(q)$、`uses_cavity`
是 `true`、所以图自由能求值需要其边携带变量到因子消息：有向中继
（`Absorbing()` 进、`Emitting()` 出）——之前零贡献下接受——现在抛出
LP-014 错误要求 `Bidirectional()`。博弈量（`energy`、恒等博弈）不变。
在 `test/lp019.jl` 测试。

## 块上的 `DataFactor`（2026-11-03）

块上的 `factor_messages` 在副本数据是同一长度的实向量时返回一个
`PointBlock`、`local_free_energies` 如 `local_free_energy` 返回零
（`blocks.md`）。

## 设备数组（Q7）

Adapt 遍历点观测、先验信念、损失标量化与优化器规则。先验能量在决定离散
状态是否有贡献时经约简读标量概率。用户给的损失或先验密度提供自己的设备
兼容算术。
