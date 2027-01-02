#implementation

> 来源：代码：`interop.jl`、`ext/LenticulumCoreExponentialFamilyExt.jl`；Bagaev, Podusenko & de Vries, *RxInfer: A Julia package for reactive real-time Bayesian inference*, JOSS 2023
>
> 文献：[[Bibliography#^bagaev2023rxinfer|Bagaev et al. 2023]]
>
> 理论：[[RxInfer as a Backend]] · [[Belief Algebra]] · [[Beliefs]]

实现：[[RxInfer as a Backend]] §4 的第 1 步。每条信念都能转换为 RxInfer.jl 作为消息传递的分布类型，也能从该类型转换回来。

## 1. 函数

`as_distribution(b)` 与 `as_belief(d)`。桩函数在 `interop.jl` 中；方法位于包扩展中，会在 ExponentialFamily.jl、BayesBase.jl 和 Distributions.jl 加载时一并加载；`using RxInfer` 正会触发这一加载。`LenticulumCore` 本身不增加依赖。

| 信念 | 分布 | 精确？ |
|---|---|---|
| `GaussianBelief(η, Λ)` | `MvNormalWeightedMeanPrecision(η, Λ)`（`univariate = true` 时为 `NormalWeightedMeanPrecision`） | 是：双方都是典范 |
| `DiracBelief` | `PointMass` | 是 |
| `CategoricalBelief` | `Categorical` | 概率是；标签被丢弃 |
| `MixtureBelief` | `MixtureModel` | 是，逐分量 |
| `SampleBelief` | `SampleList` | 是；权重归一化 |
| `TrivialBelief` | — | 抛出异常 |

另一方向，**任意高斯分布**（Distributions 的 `Normal` 与 `MvNormal`，ExponentialFamily 的每种参数化）都通过 BayesBase 的 `weightedmean_precision` 转换，因此得到典范形式，无需对协方差求逆。`Bernoulli` 转换为具有两个状态的
`CategoricalBelief`。

## 2. 设计决定

- **典范到典范。**RxInfer 的 `MvNormalWeightedMeanPrecision` 恰是 $(\eta, \Lambda)$。通过矩形式转换，对于作为似然消息的非正常高斯会失败，且每个方向都要一次求逆。
- **扩展基于 ExponentialFamily，而不是 RxInfer。**消息类型位于
  ExponentialFamily 与 BayesBase 里；RxInfer 是引擎。依赖这些较小的包，意味着只要使用这些类型，转换就对任何人有效，无论是否使用 RxInfer。
- **使用函数，而不是 `convert` 方法。**转换不总是无损的（标签、
  `TrivialBelief`），且 `convert` 会被隐式调用。

## 3. 如何测试

在顶层 `Lenticulum` 测试套件（"interop"）里，因为检查需要 `Mycelium` 的
`combine`：

- 每种类型的往返转换，包括一个非正常高斯；
- 将 Lenticulum 的汇聚（`combine`）与 BayesBase 针对高斯和分类分布的 `prod` 比较；
- 一步共轭模型的后验，$x \sim \mathcal N(0, 4)$、$y \mid x \sim \mathcal N(2x + 1, 0.5)$、
  $y = 3$，分别用 RxInfer 的 `infer` 和与先验合并后的 `GaussianFactor` 消息计算，结果相同。

## 4. 它做不到什么

BayesBase 对混合和高斯使用的 `prod` 是惰性的 `ProductOf`，而 `combine`
则闭式计算乘积混合；转换使两者可互换，但不给 RxInfer 添加规则。[[RxInfer as a Backend]] §4 的第 3 步——将学得的关系作为 RxInfer
节点——以此为基础，尚未完成。

相关：[[gaussian_belief]]、[[open_model]]、[[messages]]

## LP-018 有限粒子权重（2026-10-29）

SampleList 转换在求和前将权重除以其最大值。`1e308` 下的有限等权仍保留其均值，而不是因归一化常数溢出而变成零。全零的粒子权重被拒绝。证据：顶层
`test/lp018_interop.jl` 中的 "LP-018.9 finite particle weights across interop and AD"，与双粒子均值 2 比较。可选扩展仍不会给核心增加依赖成本。

## 标量粒子（2026-10-29，LP-019 第 8 项）

`as_belief(::SampleList)` 曾收集每个样本，把标量变成零维数组：`SampleBelief([1, 3])` 返回为 `[fill(1), fill(3)]`，与分类信念合并时抛出异常。现在会解包标量，只收集数组样本。测试位于顶层 `test/lp019_interop.jl`。
