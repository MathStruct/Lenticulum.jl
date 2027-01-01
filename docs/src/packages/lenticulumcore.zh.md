# [LenticulumCore](@id lenticulumcore)

```@meta
CurrentModule = LenticulumCore
```

定义**因子是什么**。没有图、没有消息传递、没有具体的因子——只有每个因子都要实现的接口，以及它所经手的类型。

它对应 `LuxCore`：一个其他东西共同认可的小包。如果你要写一个新因子，这就是你要实现的接口。

## 这里有什么

| 组 | 类型 |
|---|---|
| 因子接口 | `AbstractLenticulumFactor`, `channels`, `supports_polarity`, `assemble` |
| 通道与角色 | `Channel`, `Polarity`, `Observed`, `Unobserved`, `Latent` |
| 信念 | `AbstractBelief`, `DiracBelief`, `SampleBelief`, `TrivialBelief`, `AbstractPotentialBelief`, `LogPotentialBelief` |
| 前向的一半 | `AbstractOpenModel`, `forward`, `pushforward`, `logdensity` |
| 反向的一半 | `BayesianLens`, `invert`，以及下面列出的各种求逆 |
| 能量 | `AbstractEnergySpace`, `GradedEnergy`，各种标量化 |

`LogPotentialBelief(logφ)` 是一条反常似然消息，其对数密度 `logφ(x)` 精确到加性常数。它没有采样、均值或熵的契约。Mycelium 用重要性权重把它与粒子汇聚，用对数密度相加把它与另一个势汇聚。更丰富的似然可以子类型化 `AbstractPotentialBelief`，以暴露梯度、参数结构或批量求值。

## 写一个因子

一个因子必须提供 `LuxCore.initialparameters` / `initialstates`（与 Lux 层完全一致），此外还有：

```julia
LenticulumCore.channels(f)               # 命名的端口
LenticulumCore.supports_polarity(f, p)   # 它能这样运行吗？
LenticulumCore.supported_polarities(f)   # ……并列出所有方式
LenticulumCore.assemble(f, p, ps, st)    # 为一个极性构建透镜
LenticulumCore.energy(f, x, a, y, ps, st)
```

`assemble` 是 Lux 中没有对应的操作。Lux 层*本身*就是一对前向/反向；一个因子只有在你选定方向*之后*才成为这样一对。

## 各种求逆

`assemble` 返回一个 `BayesianLens`，把模型与一个求逆配对，而求逆的种类说明反向方向如何计算：

| 种类 | 含义 | 使用者 |
|---|---|---|
| `ExactInversion` | 精确的模型求逆，精确到数值求解容差 | `GaussianFactor`；网格匹配时对称定步长的 `NeuralODEFactor` |
| `SolverInversion` | 近似的数值求逆 | `DEQFactor`；显式/自适应的 `NeuralODEFactor` |
| `ProximalInversion` | 一个近端/优化步 | `DiffusionFactor` |
| `AmortisedInversion` | 一个单独训练的网络 | `RatioFactor` |
| `TrivialInversion` | 没有什么可求逆的 | `LuxFactor`，先验 |

没有任何东西要求求逆必须是精确的。近似的求逆是合法的；自由能记录了它的代价。

## 参数导数

```julia
using LenticulumCore, DifferentiationInterface, ADTypes, ForwardDiff
ad = AutoForwardDiff()     # 或加载 Zygote 并使用 AutoZygote()
J = energy_jacobian(f, x, a, y, ps, st; wrt=:ps, ad)
G = gauss_newton_metric(f, x, a, y, ps, st; wrt=:ps, ad)
grad = energy_gradient(f, x, a, y, ps, st; ad)
grad_free = free_energy_gradient(f, prior, observation, ps, st; ad)
```

`J` 的每一列对应一个展平后的参数（按深度优先的字段、列主序数组）。
标量梯度的数值树结构与 `ps` 相同。省略 `ad` 则保持中心差分。DI 是弱依赖，由用户加载后端。
`parameter_gradient(loss, ps; ad)` 支持自定义的标量目标。状态/数据保持固定；不提供随机期望的估计量。ForwardDiff、
Zygote 与 Enzyme 都对照闭式解测试过；其他后端取决于它们对所选模型的支持。不覆盖穿过有限差分 Sampson 局部化的 AD。

## 梯度语义与遗留缺口

- 四种内建的梯度耦合都被接受。梯度求值需要一个已实现的族/定义域。Mycelium 提供有限的静态图重放与终端得分估计；Lenticulum 提供塌缩高斯的复合梯度。
- `isfrozen=true` 固定参数更新，同时保留对输入的导数。图局部的子集选择是 `factor!(...; freeze)`。`islearnable=false` 是内在的优化器候选特征；它同样保留对输入的导数。
- `stop_gradient` 有 ForwardDiff/ChainRules 的零导数规则。
  `straight_through(forward,surrogate,x)` 在这些后端下使用前向值与替代输入的
  Jacobian；前向函数的差分不实现它。

- `SampleBelief` 没有 `belief_logdensity`，因此两个 `SampleBelief` 无法汇聚。绕过它的路径见
  `AdversarialFactors`。
- `GaussianBelief` 也在这里（典范形式，`gaussian_belief.jl`）；它的消息规则在
  `Mycelium`。到目前为止只有 `VariationalDiffusion` 的隐式求解器会发出它
  （`ImplicitProx(…; message = :gaussian)`）；平衡类因子仍然返回点。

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

`AbstractPointScalarisation` 表示一个度量场。`scalar_energy` 在应用它之前先调用
`localise(σ, f, x, a, y, ps, st)`。`SampsonNorm` 从推前后的噪声协方差局部化到一个
`SquaredNorm`；带残差规范的因子提供按 `B*R*B'` 变换的 `sampson_damping`。奇异协方差会抛出异常，而不是使用伪逆。包含依赖点的部分的分级标量化必须先在各自的语境中把这些部分局部化。`jensen_gap` 要求固定的标量化；`gauss_newton_metric` 的因子形式会冻结局部化后的度量。


```@autodocs
Modules = [LenticulumCore]
Pages = ["energy.jl", "parameter_tree.jl"]
```

### 统计博弈

```@autodocs
Modules = [LenticulumCore]
Pages = ["statistical_game.jl"]
```

### 其余

```@autodocs
Modules = [LenticulumCore]
Pages = ["LenticulumCore.jl"]
```

Lenticulum 对一对 GaussianFactor 扩展了 `ComposedFactor`，做法是积分掉共享的通道。它暴露端点通道与精确的塌缩高斯消息、熵以及博弈/图自由能。其他组合会以精确推前的理由抛出异常。
`TensorFactor` 组合独立的线性高斯博弈：`π` 与 `y` 必须是以 `parts` 中的键为键的 NamedTuple；它们的条目描述每个分量的完整通道博弈。
结果保留分支的分级，并标量化为求和。相关的联合信念与不支持的分量会抛出异常。张量图的接线/求逆仍然缺失。

辅助函数 `compose_energy`、`compose_entropy` 与 `compose_free_energy` 保留其取值层面的路径能量语义，区别于塌缩高斯的边际博弈。
`FreeEnergyUpperBound` 与 `FreeEnergyBoundEstimate` 是变分界与估计的各自独立的包装；两者都不进入精确的 `free_energy` 或 `scalarise`。扩散部分提供了显式归一化的有限链实例（[Factors](@ref vd-factors)）。


## 设备上的参数导数与信念

可选的 GPUArraysCore 扩展支持 JLArrays 的 Float32/Float64 参数数组叶子，在 Zygote 与方向性 ForwardDiff 下穿过既有的
`parameter_gradient`、`energy_gradient` 与 `free_energy_gradient` API。直接的
ForwardDiff 向量 API 保留其上游的标量种子限制。设备上的有限差分与 Enzyme/Mooncake 参数 AD 不受支持，会抛出异常。
功能性的设备展平保留空子树与全空的设备数组，而不选择宿主上的拼接。CPU 上的算术不变。

`GaussianBelief(η, Diagonal(λ))` 与 `Gaussian(μ, Diagonal(σ²))` 支持对角设备上的矩/密度/熵与对数配分运算，无需分解。稠密的设备协方差/精度会被显式拒绝。测试见
`lib/ImplicitLayers.jl/test/device_arrays.jl` 中的 JLArrays 测试；不声称支持硬件 GPU。


## Sampson 局部化的导数边界（LP-002 批次 C）

这个待办项指的是对总的变度量能量
$\frac12r^\top A^{-1}r$ 求微分（包括协方差的导数），而不是修改冻结度量的 `gauss_newton_metric`。令 $w=A^{-1}r$，其微分为
$w^\top dr-\frac12w^\top(dA)w$。除非因子覆盖，局部化仍使用默认的可变中心差分
Jacobian；给外层的参数导数传入 `ad` 并不会替换那个内层算法。
穿过有限差分局部化的通用 AD 仍不受支持。探针
`lib/ImplicitLayers.jl/examples/lp002_metric_divergence_limits.jl` 使用
$r=a y^2-b$ 及其解析的标量能量/梯度，把参考消去误差与后端失败区分开。LP-002 记录了测得的结果。批次 C 不改变任何 Sampson 度量、秩阈值或 Gauss–Newton 默认值。
