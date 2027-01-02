# [Lenticulum](@id lenticulum)

```@meta
CurrentModule = Lenticulum
```

面向用户的包：**高斯信念**，以及建立在它们之上的**线性高斯因子**。如果你想实际试用这个框架，从这里开始——包内所有内容都有闭式解，因此可以核对答案。

## 高斯信念

`GaussianBelief` 以**典范形式**存储一个高斯——信息向量 `η = Λμ` 与精度 `Λ = Σ⁻¹`——而不是均值加协方差。两个原因：

1. **池化变成加法。** 池化两个信念就是将它们的典范参数相加，这是精确的，满足结合律和交换律，且对所有输入都有定义。
2. **反常信念是可表示的。** 因子 → 变量的消息是一个*似然*，而一个只约束部分方向的似然有奇异的 `Λ`。矩形式完全无法表示它。

```julia
g = Gaussian([1.0], fill(2.0, 1, 1))   # 由均值和协方差构造
belief_mean(g), belief_cov(g)           # 再变回去
uninformative(1)                        # η = 0, Λ = 0
isproper(g)                             # Λ 是否正定？
```

对反常信念调用 `belief_mean` 会抛出异常，而不是返回一个看似合理的伪均值。

## 各个因子

| 因子 | 是什么 | 通道 |
|---|---|---|
| `GaussianFactor` | ``p(y \mid x) = \mathcal{N}(y; Ax+b, Q)`` | 两个，命名 |
| `GaussianPrior` | 一个通道上的 ``\mathcal{N}(\mu, \Sigma)`` | 一个 |
| `LinearConstraintFactor` | ``0 = \sum_i A_i x_i - c + \varepsilon`` | **任意多个** |
| `HardConstraintFactor` | ``\sum_i A_i x_i = c`` **精确成立**；消息是 `ExtendedGaussian` | 任意多个 |
| `SwitchingConstraintFactor` | ``0 = \sum_i A_i x_i - b_k + \varepsilon``，权重 ``w_k`` 的结果 ``k`` | 任意多个，再加结果 |
| `RegimeFactor` | ``0 = \sum_i A_{i,k} x_i - b_k + \varepsilon_k``，``\varepsilon_k \sim \mathcal{N}(0, Q_k)``：系数与噪声逐结果给出 | 任意多个，再加结果 |
| `NonlinearFactor` | ``p(y \mid x) = \mathcal{N}(y; f(x), Q)``，``f`` 给定 | 两个，命名 |
| `LikelihoodFactor` | ``p(y \mid x) = L(y \mid Ax + b)``，``L`` 非高斯（计数、有序类别） | 两个，命名 |

`GaussianFactor` 是*双向的*：`(x 观测, y 未观测)` 与其反向都精确支持。默认情况下参数是 `(A, b)`，`noise` 固定。启用
`learn_noise=true`（完整协方差）、`:diagonal` 或 `:isotropic`（所有维度一个方差）会添加正精度的噪声坐标；训练时应使用归一化自由能，而不能只用残差范数。
GaussianPrior 在均值固定时支持相同的协方差学习选项。
`lib/Lenticulum.jl/test/learnable_noise.jl` 对照参考检查这些参数导数。

`LinearConstraintFactor` 是**非因果**推广：一个方程涉及 `n` 个通道，没有特殊通道，每通道支持一种极性。它精确涵盖
`GaussianFactor`（消息和能量相同），且适合守恒律、平衡方程，以及任何写成关系而非赋值的东西：

```julia
# 三岔节点处的基尔霍夫电流定律：i₁ + i₂ + i₃ = 0
f  = LinearConstraintFactor((i1 = 1, i2 = 1, i3 = 1), 1; noise = 1e-8)
ps = (A = (i1 = ones(1,1), i2 = ones(1,1), i3 = ones(1,1)), c = [0.0])
```

这里的 `noise = 1e-8` 用于近似一个精确成立的关系。`HardConstraintFactor`
则精确成立：其消息为 `ExtendedGaussian`（LenticulumCore），在方程固定的方向上是硬约束，在方程无法约束的方向上是平坦的。因此，使用相同参数的 `HardConstraintFactor((i1 = 1, i2 = 1, i3 = 1), 1)`
就是基尔霍夫定律本身。它的自由能是带噪关系的自由能在噪声趋于零时的有限极限（`hard_constraint.md` 的"Free energy"一节）；在树上，包含该因子的图的 Bethe
自由能为 ``-\log Z``。

`SwitchingConstraintFactor` 让一个离散结果选择右端，表示对线性可观测 ``\sum_i A_i x_i`` 的一次量测。它是离开高斯族的最小因子。发送到连续通道的消息是 ``K`` 个高斯的混合，发送到结果通道的消息是 `CategoricalBelief`，局部自由能有闭式。当
`K = 1` 时它就是 `LinearConstraintFactor`。两个约束因子还提供平均场消息（`Mycelium.mean_field_message`），在以 `rule = MeanField()` 添加节点时使用，以及针对混合输入的精确消息（`Mycelium.mixture_message`），由 `rule = MixtureReduction(M)` 使用；在
`rule = ExpectationPropagationRule()` 下，切换节点发送高斯 site 而非混合。在盘子中，绑定的切换因子将结果消息作为一个块发送，并在单次调用中计算自由能（`FrozenSwitchingBeliefs`）。
`RegimeFactor` 让结果同时选择系数和噪声（回归混合、因子分析混合、每分量一个协方差的高斯混合）。它在 Mycelium 聚类节点内部计算精确，在节点外部则构成单因子聚类。教程[由切换因子构造混合](@ref tutorial-switching)同时演示了这两种用法。其设计和实验分别见
vault 笔记《Switching Constraint Factors》（理论）和《Composing Stochastic Factors》（实验）：

```julia
# 平面上的三分量混合，z = b_k + ε
f  = SwitchingConstraintFactor((z = 2,), 3, 2; noise = 0.1)
ps = (A = (z = Matrix(1.0I, 2, 2),), b = [-1.0 1.0 0.0; 0.0 0.0 2.0], logw = zeros(3))
```

`NonlinearFactor` 接受手写函数（量测模型、已知动力学），并用局部线性模型近似消息：使用 Jacobian（`Linearization()`，扩展 Kalman 滤波）或 sigma 点（`Unscented()`，无迹 Kalman 滤波）。反向消息在腔信念处线性化；`iterations > 1` 时，`invert` 会重新线性化后验，即在 MAP 上执行 Gauss–Newton：

```julia
f = NonlinearFactor(x -> [hypot(x[1], x[2])], 2 => 1; noise = 0.01, method = Unscented())
```

`LikelihoodFactor` 通过线性预测子 ``z = Ax + b`` 的非高斯似然观测高斯隐变量：`PoissonLikelihood`（计数，对数链接）、`BivariatePoissonLikelihood`
（带共同冲击的两个计数）或 `OrdinalProbitLikelihood`（有序类别；单切口即二元 probit），或任何自定义的 `AbstractLikelihood`。发送到 ``x`` 的消息是高斯消息，由 `Laplace()` 或 `ExpectationPropagation()`（自适应 Gauss–Hermite 矩）在腔处计算；发送到 ``y`` 的消息是预测分布，即结果上的 `CategoricalBelief`：

```julia
f = LikelihoodFactor(OrdinalProbitLikelihood([-1.0, 1.0]), 2; A = [1.0 -1.0],
                     method = ExpectationPropagation())
p = predictive(f, Gaussian([0.3, 0.0], [1.0 0.2; 0.2 0.5]))
probabilities(p)            # P(y = 1), P(y = 2), P(y = 3)
```

## 已知缺口

- 协方差学习对 GaussianFactor/GaussianPrior 是可选功能；其他因子族仍保持各自的噪声限制。
- 若每个变量都没有弱先验，由约束因子构成的带环图就无法自举。

## API

```@index
Modules = [Lenticulum]
```

```@autodocs
Modules = [Lenticulum]
```


## 精确高斯博弈复合（LP-009）

`ComposedFactor(first,second)` 支持两个 GaussianFactor 共享一个维度匹配的中间通道。中间通道被积分掉；端点博弈/自由能等于具有协方差 `B*Q₁*B' + Q₂` 的塌缩 GaussianFactor 的相应量，其中包含传播的第一级噪声。两个端点极性、消息和高斯推前都是精确的。分量的噪声超先验和其他组合不受支持。独立的 TensorFactor 博弈使用以 `parts` 为键的 NamedTuple 乘积，保留各分支的通道博弈和分级；标量自由能相加。相关信念会被拒绝。

## 复合参数梯度

高斯 `ComposedFactor(a,b; coupling)` 是一个塌缩的端点博弈。它历史上对角、精确和解析的路径梯度均对该塌缩律求微分；没有暴露的内层消息可供切断。Score 耦合目前要求 Dirac
输入/端点信念、显式的 `rng` 与 `nsamples >= 2`，以及一个固定的标量基线。它从精确的内层后验采样，并返回带逐分量标准误的 `MyceliumLearning.GradientEstimate`。取参考端点 NLL 作为基线会抵消后验得分噪声。ForwardDiff/Zygote 和参考差分支持这些解析梯度；得分估计器使用文档列出的调度后端白名单。需要不同的切断点时，显式 Mycelium 图会暴露内部边界。


GaussianFactor、GaussianPrior 和 GaussianComposite 的私有静态重放消息适配器携带所选 AD 后端上下文，同时保留原有的函数式逆公式。当 ImplicitLayers 重放并选择其 IFT 后端时，这使 CPU 上的 ForwardDiff/Zygote 边际似然梯度得以保留。它不添加任何稠密设备高斯因子分解；JLArrays 对角消息子集见 [Mycelium](@ref mycelium) 下的说明。
