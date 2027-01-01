#implementation

> 来源：代码：`interop.jl`、`ext/LenticulumCoreExponentialFamilyExt.jl`；Bagaev, Podusenko & de Vries, *RxInfer: A Julia package for reactive real-time Bayesian inference*, JOSS 2023
>
> 文献：[[Bibliography#^bagaev2023rxinfer|Bagaev et al. 2023]]
>
> 理论：[[RxInfer as a Backend]] · [[Belief Algebra]] · [[Beliefs]]

实现：[[RxInfer as a Backend]] §4 的第 1 步。每条信念都能转换为 RxInfer.jl 作为消息传递的
分布类型，也能转换回来。

## 1. 函数

`as_distribution(b)` 与 `as_belief(d)`。桩在 `interop.jl` 中；方法在一个
包扩展里，当 ExponentialFamily.jl、BayesBase.jl 与 Distributions.jl 被加载时
加载——`using RxInfer` 正是这么做的。`LenticulumCore` 本身不增加依赖。

| 信念 | 分布 | 精确？ |
|---|---|---|
| `GaussianBelief(η, Λ)` | `MvNormalWeightedMeanPrecision(η, Λ)`（`univariate = true` 时为 `NormalWeightedMeanPrecision`） | 是：双方都是典范 |
| `DiracBelief` | `PointMass` | 是 |
| `CategoricalBelief` | `Categorical` | 概率是；标签被丢弃 |
| `MixtureBelief` | `MixtureModel` | 是，逐分量 |
| `SampleBelief` | `SampleList` | 是；权重归一化 |
| `TrivialBelief` | — | 抛出异常 |

另一方向，**任何正常的**高斯（Distributions 的 `Normal` 与 `MvNormal`，ExponentialFamily 的每种
参数化）都经 BayesBase 的 `weightedmean_precision`，所以
落地为典范形式而无需对协方差求逆。`Bernoulli` 变成两状态的
`CategoricalBelief`。

## 2. 设计决定

- **典范到典范。**RxInfer 的 `MvNormalWeightedMeanPrecision` 恰是 $(\eta, \Lambda)$。
  经矩形式的转换对作为似然消息的反常高斯会失败，且每方向都要
  一次求逆。
- **扩展建在 ExponentialFamily 上，而非 RxInfer 上。**消息类型住在
  ExponentialFamily 与 BayesBase 里；RxInfer 是引擎。依赖较小的包意味着
  转换对任何使用这些类型的人有效，无论用不用 RxInfer。
- **用函数，而非 `convert` 方法。**转换不总是无损的（标签、
  `TrivialBelief`），而 `convert` 会被隐式调用。

## 3. 如何测试

在顶层 `Lenticulum` 测试套件（"interop"）里，因为检查需要 `Mycelium` 的
`combine`：

- 每个类型的往返，含一个反常高斯；
- Lenticulum 的汇聚（`combine`）对 BayesBase 的高斯与分类的 `prod`；
- 一步共轭模型的后验，$x \sim \mathcal N(0, 4)$、$y \mid x \sim \mathcal N(2x + 1, 0.5)$、
  $y = 3$，分别由 RxInfer 的 `infer` 与被先验合并的 `GaussianFactor` 消息
  计算：相同。

## 4. 它做不到什么

BayesBase 对混合与高斯的 `prod` 是惰性的 `ProductOf`，而 `combine`
闭式计算乘积混合；转换使两者可互换，但不给 RxInfer 添加规则。[[RxInfer as a Backend]] §4 的第 3 步——学得关系作为 RxInfer
节点——建立在此之上，尚未完成。

相关：[[gaussian_belief]]、[[open_model]]、[[messages]]

## LP-018 有限粒子权重（2026-10-29）

SampleList 转换在求和前用最大值除权重。`1e308` 的有限等权
保留其均值，而不是经溢出的归一化常数变成零。全零的粒子权重被拒绝。证据：顶层
`test/lp018_interop.jl` 的 "LP-018.9 finite particle weights across interop and AD"，对
双粒子均值 2 比较。可选扩展依旧不给 core 增加依赖成本。

## 标量粒子（2026-10-29，LP-019 第 8 项）

`as_belief(::SampleList)` 曾收集每个样本，把标量变成零维
数组：`SampleBelief([1, 3])` 回来是 `[fill(1), fill(3)]`，与分类
信念合并时抛出异常。现在标量被解开，只收集数组样本。
测试在顶层 `test/lp019_interop.jl`。
