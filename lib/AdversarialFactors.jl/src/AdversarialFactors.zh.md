#implementation

> 作为因子的隐式**生成**模型——Mohamed & Lakshminarayanan
> （[arXiv:1610.03483](https://arxiv.org/pdf/1610.03483)）——以及把 GAN 图读作因子图。

> 来源：代码：`AdversarialFactors.jl`
>
> 理论（CT-ML wiki）：[Open Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Game) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 三个因子，全部单向

| 因子 | 是什么 | 注 |
|---|---|---|
| `NoiseSource` | 隐变量先验 $q(z)$，作为发射因子 | [[generator]] |
| `GeneratorFactor` | $x = G_\theta(z)$ —— 出来的是样本，没有密度 | [[generator]] |
| `RatioFactor` | $\log r(x) = \log p(x) - \log q(x)$ | [[ratio]] |

每个因子都恰好有一个极性，所以 **GAN 图是一个 DAG**——采用 Lux 的形状，没有使用 Mycelium 的任何双向性。这是一个发现，而非缺陷：生成器函数背后没有残差。见 [[Three Senses of Implicit]]。

## 它填补了什么

`LenticulumCore` 声明过但从未有人填补的两个空位：

- **`SampleBelief`**——被声明为*"只要没有共轭结构就退回的默认选择，而多数时候正是如此"*，但此前从未被构造过。
- **`pushforward`**——与 `forward` 和 `logdensity` 一起声明，从未实现。对粒子而言，它其实是*很便宜的*，这与其声明附带的警告相反；见 [[generator]] §2。

## 它暴露了什么

- **`combine` 的缺口现在已经可以触发。** 已经可以构造两个 `SampleBelief` 值，而 `Mycelium.combine` 作用其上会抛出异常——这是 `messages.md` §1 中记录的最早阻塞项，不再是假设性的。
- **而判别器是绕过它的一条路。** 重要性重加权需要的是对数密度*比*，而分类器无需知道任何一个密度就能估计它。`reweight` 执行显式后验重加权。RatioFactor 发出似然势，由 `Mycelium.combine` 施加到粒子上；严重集中时会发出 ESS 警告。两条比值消息相加时，对数势也相加；[[ratio]] §4 记录了闭式测试。
- **估计出的能量是一种新的不精确。** `Bayesian Lens.md` 允许不精确的*求逆*；该因子的*能量*是不精确的，但自由能中没有对应的项，因为自由能本身正是被估计的量。[[ratio]] §5。
- **`AmortisedInversion` 这一名称第一次名副其实。** 判别器是一个有自己的参数、并单独训练的网络——`lens.md` 称这就是因子不能成为 Lux 层的结构性原因。

## 它做不到什么

**对抗式训练。** 生成器下降的目标正是判别器上升的目标，而 Bethe 自由能只有一个符号。该图精确保留了 GAN 的*连接方式*，却完全没有保留其*目标*——[[GANs as Two Factors]] §4 论证所缺的结构是 Ghani–Hedges–Winschel–Zahn 的**开博弈**，也就是参数化透镜和统计博弈之外的第三种透镜形对象。

依赖：`LuxCore`、`Random`、`LinearAlgebra`。没有 `Lux`，没有 AD，没有训练循环。

概念笔记：[[Implicit Generative Models]]、[[GANs as Two Factors]]、[[Three Senses of Implicit]]。

## 传输律（2026-10-27，LP-009）

该模块在 [[generator]] 之后加载 [[transport]]，导出 `AffineGenerator`、`InvertibleGenerator`、`EntropyEstimate`、`pushforward_entropy` 与 `estimate_pushforward_entropy`。这里新增了精确的高斯仿射熵，以及通过显式采样估计非线性 Jacobian 期望的功能，且不依赖 Lux 或 AD 后端。
