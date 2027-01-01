#implementation

> 作为因子的隐式**生成**模型——Mohamed & Lakshminarayanan
> （[arXiv:1610.03483](https://arxiv.org/pdf/1610.03483)）——以及把 GAN 图读作因子
> 图。

> 来源：代码：`AdversarialFactors.jl`
>
> 理论（CT-ML wiki）：[Open Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Game) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 三个因子，全部单向

| 因子 | 是什么 | 注 |
|---|---|---|
| `NoiseSource` | 隐变量先验 $q(z)$，作为发射因子 | [[generator]] |
| `GeneratorFactor` | $x = G_\theta(z)$ —— 出来的是样本，没有密度 | [[generator]] |
| `RatioFactor` | $\log r(x) = \log p(x) - \log q(x)$ | [[ratio]] |

每个都恰好有一个极性，所以 **GAN 图是一个 DAG**——Lux 形状，完全没有用
Mycelium 的双向性。这是发现，不是缺陷：生成器是一个背后没有残差的
函数。见 [[Three Senses of Implicit]]。

## 它填补了什么

`LenticulumCore` 声明过、但从未有人占据的两个空位：

- **`SampleBelief`**——被声明为*"只要没有共轭结构就退回的默认选择，而多数时候正是如此"*，直到现在都从未被构造过。
- **`pushforward`**——与 `forward` 和 `logdensity` 一起声明，从未实现。对
  粒子它其实是*便宜的*，与其声明处的警告相反；见
  [[generator]] §2。

## 它暴露了什么

- **`combine` 的缺口现在够得着了。** 两个 `SampleBelief` 已经存在，而 `Mycelium.combine`
  在它们上面抛出异常——`messages.md` §1 记录最早的阻塞项，不再是假设性的。
- **而判别器是绕过它的一条路。** 重要性重加权需要的是对数密度*比*，而分类器无需任何一个密度就能估计它。`reweight` 做显式的后验重加权。RatioFactor 发出一个
  `Mycelium.combine` 施加到粒子上的似然势，严重集中时给出 ESS 警告。
  两条 ratio 消息相加即对数势相加；[[ratio]] §4 记录了闭式测试。
- **估计出的能量是一种新的不精确。** `Bayesian Lens.md` 许可不精确的*求逆*；这个因子的*能量*不精确，而自由能没有为它设项，因为自由能正是被估计的那个东西。[[ratio]] §5。
- **`AmortisedInversion` 第一次是字面为真的。** 判别器是一个有自己参数、单独训练的网络——`lens.md` 称之为因子不能是 Lux 层的结构性原因。

## 它做不到什么

**对抗式训练。** 生成器下降的量正是判别器上升的量，
而 Bethe 自由能只有一个符号。该图精确地持有 GAN 的*接线*，而完全不持有其*目标*——[[GANs as Two Factors]] §4 论证所缺的结构是
Ghani–Hedges–Winschel–Zahn 的**开博弈**（open game），即参数化透镜与统计博弈之外的第三种透镜形对象。

依赖：`LuxCore`、`Random`、`LinearAlgebra`。没有 `Lux`，没有 AD，没有训练循环。

概念笔记：[[Implicit Generative Models]]、[[GANs as Two Factors]]、
[[Three Senses of Implicit]]。

## 传输律（2026-10-27，LP-009）

该模块在 [[generator]] 之后加载 [[transport]]，导出 `AffineGenerator`、
`InvertibleGenerator`、`EntropyEstimate`、`pushforward_entropy` 与
`estimate_pushforward_entropy`。这加入精确的高斯仿射熵与显式
采样的非线性 Jacobian 期望，而不依赖 Lux 或任何 AD 后端。
