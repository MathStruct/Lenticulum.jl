#implementation

> 结构因子及其局部自由能契约，包括它们是否读取腔消息。

> 来源：代码 `factors.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Parametric Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Parametric-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens) · [Gradient Based Learning with Parametric Lenses](https://mathstruct.org/CategoryTheory-ML-Wiki/Gradient-Based-Learning-with-Parametric-Lenses)

实现：结构因子——数据、先验、损失、优化器、中继。理论：[[Everything is a Factor]]。

## 为什么这些是因子

AutoBayes 评注 24 强制要求：只有当**先验是独立因子**，具有平凡求逆、能量 $-\log p_\pi$ 和零熵时，复合损失才是真正的变分自由能。先验满足这一条件后，数据（Dirac 先验）、损失（有能量、无求逆），以及参数可暴露为通道后的优化器也都满足同一条件。

| 类型 | 边 | 可学习 | 极性 | 能量 |
|---|---|---|---|---|
| `DataFactor` | `Emitting` | 否 | 1 | $0$ |
| `InputFactor` | `Emitting` | 否（从*状态*读其值） | 1 | $0$ |
| `PriorFactor` | 图自由能要求 `Bidirectional` | 可选 | 1 | $-\log p_\pi(x)$ |
| `LossFactor` | `Absorbing` | 否 | **0**（汇） | $f(\ldots)$ |
| `RelayFactor` | 图自由能要求 `Bidirectional` | 否 | 2 | $0$（自由能 $-H(q)$） |
| `OptimiserFactor` | `Bidirectional` | 否（持*状态*） | 1 | $0$ |

`LossFactor` 有**零**个极性，是单向和双向之外的第三种情形：它是一个**汇**，恰好对应 Cruttwell 等人的学习率上限，即终止一条连线的透镜 $(L,L')\to(1,1)$。

`issink(f)` 委托给 `LenticulumCore.hasnopolarity(f)`。其默认仍检查
`supported_polarities(f)` 是否为空。若枚举支持极性列表的开销过高，因子会覆盖该核心谓词，因此结构汇检查无需枚举（LP-017）。

## 腔消息 trait

`uses_cavity` 默认为 `false`。`PriorFactor` 将其覆盖为 `true`，因为其因子信念会合并先验与传入的腔消息。`LossFactor` 也返回 `true`：它读取传入的点来计算损失。`DataFactor`、`InputFactor`、`RelayFactor` 与 `OptimiserFactor` 在
`local_free_energy` 中忽略传入消息并返回零，因此保持 `false`。

对于 `uses_cavity == true` 的因子，图自由能求值会以 `ArgumentError` 拒绝
`Emitting()` 边；若因子还需发送消息，请使用 `Bidirectional()`。这与支持的消息极性无关：先验仍只发射自己的信念。允许的边上的 `nothing` 仍是局部方法的有效输入。Mycelium 测试集 "LP-014: cavity messages and edge directions" 检查 trait 值与守卫；见 [[free_energy]] 与 [[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 优化器规则是 Cruttwell 的表的逐字翻译

| 规则 | `get` $U(s,p)$ | `put` $U^*(s,p,\bar p)$ |
|---|---|---|
| `GradientDescent(η)` | $p$ | $(s,\ p - \eta\bar p)$ |
| `Momentum(η,γ)` | $p$ | $s' = \gamma s - \eta\bar p$；$(s',\ p+s')$ |
| `Nesterov(η,γ)` | $p + \gamma s$ | 如动量 |

**Nesterov 是唯一具有非平凡 `get` 的规则**——这也正是优化器必须是透镜而非函数的原因。测试套件断言 `rule_get(nesterov, s, p) != p`，而
`rule_get(gd, s, p) == p`，因为那个不等式*就是*
[Learning Components as Parametric Lenses](https://mathstruct.org/CategoryTheory-ML-Wiki/Gradient-Based-Learning-with-Parametric-Lenses)
§3.4 的内容。

## 先验的精确博弈量

对于 Dirac 和类别信念，`PriorFactor` 提供博弈级的 `free_energy` 和 `entropy`，两者都是标量：`free_energy` 是 `nlogp`（有限和）的期望减去熵，`entropy` 是熵。对于具有任意 `nlogp` 的 Gaussian
信念，不存在精确期望，因此这两个方法会抛出异常，而不是复用 `local_free_energy` 中的近似。测试见
"PriorFactor exact game free energy and entropy"。

## 实现困难

### 1. 到处 `NamedTuple{(f.channel,)}` 类型不稳定

`DataFactor`、`PriorFactor` 与 `OptimiserFactor` 将通道名存储为**字段**，因此每次调用 `channels`、`supported_polarities` 与 `supports_polarity` 都会从运行时的 `Symbol` 构造 `NamedTuple`。编译器无法特化，极性类型在调用点未知，尽管构造完成后它是具体的。

把通道变成**类型参数**（`DataFactor{ch,T}`）会修复它，并使 [[channels]]
中“将极性放入类型”这一论证真正成立。之所以未这样做，是因为这会使类型参数传播到每个结构因子，并降低使用便利性。这与 [[polarity_resolution]] §3 是同一个问题，二者共用同一个修复方案。

### 2. `local_free_energy` 是第二个自由能入口

`LenticulumCore.free_energy(factor, π, y, ps, st)` 把先验从观测分开；
`Mycelium.local_free_energy(factor, beliefs, ps, st)` 一次性接收全部通道。一个概念用了两个函数。

这么设计是有理由的：在图中，直到选定极性才会出现区分先验与观测的划分，而且自由能是因子的属性，而不是某一条消息的属性。但两个入口仍是设计上的坏味道：调用方可能只实现其中一个，从而得到令人困惑的 `ArgumentError`，而不是方法缺失错误。由选定极性下的
`free_energy` 推导出通用的 `local_free_energy` 会更好，但这种定义未必良定义。

### 3. `LossFactor` 要求 Dirac 信念

能量是逐点的（[Definition 20](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)），因此需要样本。`point` 从 `DiracBelief` 中提取样本，对其他信念**抛出异常**，而不是静默地取均值。

抛出异常是正确的：均值不是样本，而且对于任何非线性 $l$ 都有
$\mathbb{E}[l(x)] \ne l(\mathbb{E}[x])$，这正是 [[Scalar and Multivariate Energy]] §5 量化的同一 Jensen 间隙。因此，这会将 `LossFactor` 限制为只能接收 Dirac
信念。`PriorFactor` 直接处理类别期望，处理 Gaussian 期望时则受其文档字符串中的限定约束。

### 4. `OptimiserFactor.factor_message` 按约定读 `st.p` 与 `st.state`

状态模式尚未声明。`factor_message` 显式检查两个字段是否都存在，任一缺失时抛出 `ArgumentError`；状态值本身仍没有声明类型。

### 5. `optimiser_step` 与消息传递分开、刻意

每**训练**步更新一次参数；每**推断**遍历发送一次消息。合并它们（在信念遍历内更新参数）是静默错误的经典来源，因此 `optimiser_step` 根本无法从 `step!`
到达。代价是训练循环必须交错这两种调度，而 `MyceliumLearning.train!` 已经这样做了（[[train]]）。

### 6. `PriorFactor.learnable` 是 `Bool` 字段、非 trait 分发

`islearnable(f) = f.learnable`，因此它是运行时值。其他所有因子都根据其类型确定该值。这并不一致，而且意味着先验的 `islearnable` 不能常量折叠。之所以这样设计，是因为按自然参数参数化的先验是最有可能可学习的结构因子（[[AutoBayes Examples as Factor Graphs|Example 1]] 的混合概率），而为它强制引入新类型似乎更差。值得重新审视。

相关：[[Everything is a Factor]]、
[Learning Components as Parametric Lenses](https://mathstruct.org/CategoryTheory-ML-Wiki/Gradient-Based-Learning-with-Parametric-Lenses)、
[[passing]]、[[Factors are Parameterized Statistical Games]]

## 博弈量与合规（2026-10-26）

`DataFactor` 是被钳制的源：其博弈能量和熵都为零，与其常量图贡献一致。
`RelayFactor` 是具有同样一对零值的恒等博弈。二者的逐点能量现在都体现这一约定。
`PriorFactor.energy` 计算 `nlogp(x)`；其现有的精确 Dirac 和类别博弈方法保持不变。

`LossFactor` 是无推断变量的终端博弈。将全部观测放入 `NamedTuple` 并作为 `y` 传入，观测可以是点或 Dirac 信念。`free_energy` 求值损失，`entropy` 返回同形状的零（标量或向量）。没有组装后的透镜、极性或规范的逐点 `x/a/y` 划分。非点信念会被 `point` 拒绝。`OptimiserFactor` 是有状态的更新规则，而非推断博弈：两个博弈方法都抛出 `ArgumentError`。其图贡献保持为零，且没有逐点能量。

`test/conformance.jl` 按相对路径包含仓库中唯一的检查器；无需生产依赖，也无需复制一份检查器。Data、Prior 与 Optimiser 在各自的一元极性下使用直接消息路径，Relay 则在两种极性下都使用。Optimiser 显式跳过逐点与博弈检查。Loss 使用
`p = nothing`（汇），并跳过逐点和消息检查；其标量与向量终端博弈仍检查博弈与图之间的一致性。测试夹具使用固定的钳制值、各自独立归一化的类别概率与初等损失。这检查声明的记账约定，而不是数据源的分布熵。


## 设备优化器系数（2026-10-27）

GradientDescent、Momentum 与 Nesterov 的 GPUArraysCore 方法把学习率和
动量系数转换为参数元素类型。这可以防止 Float64 配置标量拓宽 Float32 设备参数的类型。CPU 方法与全部公共规则签名不变。JLArrays 测试将 get/put 与 CPU 公式比较，并断言设备和元素类型保持不变；图测试也会使用默认学习率。见
`lib/ImplicitLayers.jl/test/device_arrays.jl`。

## 中继的熵（2026-10-29、LP-019 项 1）

中继是等式因子。其能量为零，但其 Bethe 信念 $q(a)\,\delta(a = b)$（其中 $q$
为汇集后的传入消息）具有 $q$ 相对于对角线上测度的熵。图自由能会把被中继的变量多计一个自由度，而中继的 $-H(q)$ 正好抵消这一多计。若沿用之前的零贡献，中继到第二个变量的类别先验 `[0.3, 0.7]` 会得到 $F = H(p) = 0.6109$ 而非 $0$；Gaussian 先验则会得到相应的微分熵。`local_free_energy(::RelayFactor)` 现返回 $-H(q)$，且 `uses_cavity`
为 `true`，因此图自由能求值需要其边携带变量到因子消息：有向中继（`Absorbing()` 进、`Emitting()` 出）以前在零贡献下会被接受，现在却会抛出
LP-014 错误，要求使用 `Bidirectional()`。博弈量（`energy`、恒等博弈）不变。在 `test/lp019.jl` 中测试。

## 块上的 `DataFactor`（2026-11-03）

当副本数据是长度相同的实向量时，块上的 `factor_messages` 返回一个
`PointBlock`；`local_free_energies` 返回若干零值，`local_free_energy` 则返回零（`blocks.md`）。

## 设备数组（Q7）

Adapt 遍历点观测、先验信念、损失标量化函数与优化器规则。先验能量在决定离散状态是否有贡献时，通过归约读取标量概率。用户提供的损失或先验密度会提供各自设备兼容的算术。
