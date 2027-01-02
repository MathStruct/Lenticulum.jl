# [LenticulumCore](@id lenticulumcore)

```@meta
CurrentModule = LenticulumCore
```

定义**因子是什么**。没有图、没有消息传递、没有具体的因子——只有每个因子都必须实现的接口，以及这些因子使用的类型。

它对应 `LuxCore`：一个供其他包共同遵循的小包。如果你要写一个新因子，这就是你要实现的接口。

## 这里有什么

| 组 | 类型 |
|---|---|
| 因子接口 | `AbstractLenticulumFactor`, `channels`, `supports_polarity`, `assemble` |
| 通道与角色 | `Channel`, `Polarity`, `Observed`, `Unobserved`, `Latent` |
| 信念 | `AbstractBelief`, `DiracBelief`, `SampleBelief`, `TrivialBelief`, `AbstractPotentialBelief`, `LogPotentialBelief` |
| 前向的一半 | `AbstractOpenModel`, `forward`, `pushforward`, `logdensity` |
| 反向的一半 | `BayesianLens`, `invert`，以及下面列出的各种求逆 |
| 能量 | `AbstractEnergySpace`, `GradedEnergy`，各种标量化 |

`LogPotentialBelief(logφ)` 是一条反常似然消息，其对数密度 `logφ(x)` 只相差一个加性常数。它没有采样、均值或熵的契约。Mycelium 通过重要性加权将它与粒子池化，通过对数密度相加将它与另一个势池化。更丰富的似然可以通过子类型化 `AbstractPotentialBelief` 暴露梯度、参数结构或批量求值。

## 写一个因子

一个因子必须提供 `LuxCore.initialparameters` / `initialstates`（与 Lux 层完全一致），此外还有：

```julia
LenticulumCore.channels(f)               # 命名的端口
LenticulumCore.supports_polarity(f, p)   # 它能这样运行吗？
LenticulumCore.supported_polarities(f)   # ……并列出所有方式
LenticulumCore.assemble(f, p, ps, st)    # 为一个极性构建透镜
LenticulumCore.energy(f, x, a, y, ps, st)
```

`assemble` 是 Lux 中没有对应操作的运算。Lux 层*本身*就是一对前向/反向运算；一个因子只有在你选定方向*之后*才成为这样一对。

## 各种求逆

`assemble` 返回一个 `BayesianLens`，将模型与一种求逆配对；求逆种类说明反向如何计算：

| 种类 | 含义 | 使用者 |
|---|---|---|
| `ExactInversion` | 精确的模型求逆，精度以数值求解容差为限 | `GaussianFactor`；网格匹配时对称定步长的 `NeuralODEFactor` |
| `SolverInversion` | 近似的数值求逆 | `DEQFactor`；显式/自适应的 `NeuralODEFactor` |
| `ProximalInversion` | 一个近端/优化步 | `DiffusionFactor` |
| `AmortisedInversion` | 一个单独训练的网络 | `RatioFactor` |
| `TrivialInversion` | 没有什么可求逆的 | `LuxFactor`，先验 |

不要求求逆必须精确。近似求逆也是合法的；自由能会记录其代价。

## 参数导数

```julia
using LenticulumCore, DifferentiationInterface, ADTypes, ForwardDiff
ad = AutoForwardDiff()     # 或加载 Zygote 并使用 AutoZygote()
J = energy_jacobian(f, x, a, y, ps, st; wrt=:ps, ad)
G = gauss_newton_metric(f, x, a, y, ps, st; wrt=:ps, ad)
grad = energy_gradient(f, x, a, y, ps, st; ad)
grad_free = free_energy_gradient(f, prior, observation, ps, st; ad)
```

`J` 的每一列对应一个展平后的参数（字段按深度优先排列，数组按列主序排列）。标量梯度的数值树结构与 `ps` 相同。省略 `ad` 时仍使用中心差分。DI 是弱依赖，后端由用户加载。
`parameter_gradient(loss, ps; ad)` 支持自定义标量目标。状态和数据保持固定；不提供随机期望估计量。ForwardDiff、
Zygote 和 Enzyme 均已对照闭式解测试；其他后端是否可用取决于它们对所选模型的支持。不覆盖穿过有限差分 Sampson 局部化的 AD。

## 梯度语义与遗留缺口

- 支持四种内建梯度耦合。梯度求值需要已实现的族/定义域。Mycelium 提供有限的静态图重放和终端得分估计；Lenticulum 提供塌缩高斯复合梯度。
- `isfrozen=true` 冻结参数更新，同时保留输入导数。在图局部选择子集时使用 `factor!(...; freeze)`。`islearnable=false` 表示因子本身不是优化器候选；它同样保留输入导数。
- `stop_gradient` 具有 ForwardDiff/ChainRules 的零导数规则。
  `straight_through(forward,surrogate,x)` 在这些后端下使用前向值和替代函数在输入处的
  Jacobian；对前向函数作差分不会实现该规则。

- `SampleBelief` 没有 `belief_logdensity`，因此两个 `SampleBelief` 无法池化。绕过这一限制的路径见
  `AdversarialFactors`。
- `GaussianBelief` 也在这里（典范形式，`gaussian_belief.jl`）；它的消息规则在
  `Mycelium`。迄今为止，只有 `VariationalDiffusion` 的隐式求解器会发出这种信念（`ImplicitProx(…; message = :gaussian)`）；平衡因子仍返回点。

## API

```@index
Modules = [LenticulumCore]
```

### 抽象类型

```@autodocs
Modules = [LenticulumCore]
Pages = ["abstract_types.jl"]
```

### 通道与极性

```@autodocs
Modules = [LenticulumCore]
Pages = ["channels.jl"]
```

### 信念与开放模型

```@autodocs
Modules = [LenticulumCore]
Pages = ["open_model.jl", "gaussian_belief.jl", "extended_gaussian.jl", "interop.jl"]
```

### Bayesian 透镜

```@autodocs
Modules = [LenticulumCore]
Pages = ["lens.jl"]
```

### 能量与标量化

`AbstractPointScalarisation` 表示一个度量场。`scalar_energy` 在应用该度量场之前先调用
`localise(σ, f, x, a, y, ps, st)`。`SampsonNorm` 从推前后的噪声协方差局部化到一个
`SquaredNorm`；带残差规范的因子提供按 `B*R*B'` 变换的 `sampson_damping`。奇异协方差会抛出异常，而不是使用伪逆。包含依赖于点的部分的分级标量化，必须先在各自语境中局部化这些部分。`jensen_gap` 要求固定的标量化；`gauss_newton_metric` 的因子形式会冻结局部化后的度量。


```@autodocs
Modules = [LenticulumCore]
Pages = ["energy.jl", "parameter_tree.jl"]
```

### 统计博弈

```@autodocs
Modules = [LenticulumCore]
Pages = ["statistical_game.jl"]
```

### 报告属性检查

```@autodocs
Modules = [LenticulumCore]
Pages = ["checks.jl"]
```

### 其余

```@autodocs
Modules = [LenticulumCore]
Pages = ["LenticulumCore.jl"]
```

Lenticulum 对一对 GaussianFactor 扩展了 `ComposedFactor`，做法是积分掉共享通道。它暴露端点通道，以及精确的塌缩高斯消息、熵和博弈/图自由能。其他组合会抛出说明精确推前问题的异常。
`TensorFactor` 组合独立的线性高斯博弈：`π` 和 `y` 必须是键与 `parts` 完全相同的 NamedTuple；其条目描述各分量的完整通道博弈。结果保留分支分级，并标量化为总和。相关联合信念和不支持的分量会抛出异常。张量图的接线/求逆仍然缺失。

辅助函数 `compose_energy`、`compose_entropy` 和 `compose_free_energy` 保留取值层面的路径能量语义，与塌缩高斯边际博弈不同。
`FreeEnergyUpperBound` 和 `FreeEnergyBoundEstimate` 分别是变分界和估计的独立包装；两者都不会进入精确的 `free_energy` 或 `scalarise`。扩散部分提供显式归一化的有限链实例（[Factors](@ref vd-factors)）。


## 设备上的参数导数与信念

可选的 GPUArraysCore 扩展使 JLArrays 的 Float32/Float64 参数数组叶子能够通过现有的
`parameter_gradient`、`energy_gradient` 和 `free_energy_gradient` API，支持 Zygote 和方向性 ForwardDiff。直接
ForwardDiff 向量 API 仍保留上游的标量种子限制。设备有限差分和 Enzyme/Mooncake 参数 AD 不受支持，会抛出异常。函数式设备展平保留空子树和全空设备数组，而不选择在宿主上拼接。CPU 算术不变。

`GaussianBelief(η, Diagonal(λ))` 和 `Gaussian(μ, Diagonal(σ²))` 支持在设备上以对角形式计算矩、密度、熵和对数配分，无需分解。显式拒绝稠密设备协方差/精度。测试见
`lib/ImplicitLayers.jl/test/device_arrays.jl` 中的 JLArrays 测试；不声称支持硬件 GPU。


## Sampson 局部化的导数边界（LP-002 批次 C）

这个待办项指的是对完整的变度量能量
$\frac12r^\top A^{-1}r$ 求微分（包括协方差的导数），而不是修改冻结度量的 `gauss_newton_metric`。令 $w=A^{-1}r$，其微分为
$w^\top dr-\frac12w^\top(dA)w$。除非因子覆盖该实现，局部化仍使用默认的可变中心差分
Jacobian；给外层参数导数传入 `ad` 并不会替换那个内层算法。穿过有限差分局部化的通用 AD 仍不受支持。探针
`lib/ImplicitLayers.jl/examples/lp002_metric_divergence_limits.jl` 使用
$r=a y^2-b$ 及其解析标量能量/梯度，区分参考相消误差和后端失败。LP-002 记录测得的结果。批次 C 不改变任何 Sampson 度量、秩阈值或 Gauss–Newton 默认值。
