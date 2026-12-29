---
title: 切换约束因子
aliases:
  - zh/切换约束因子
---

#definition #theorem

> **中文翻译。** 术语以英文原文为准，译文可能落后于原文。

> **切换约束因子**是这样的线性约束：其右端由一个离散结果选择：$0 = \sum_i A_i x_i - b_k + \varepsilon$，且 $P(k) = w_k$。线性高斯因子无论怎么接线都不会产生第二个模。这是在保持每条消息与每个局部自由能均有闭式的前提下能做到这一点的最小添加，且其复合恰好表示有限高斯混合。在 Lenticulum 中它是 `SwitchingConstraintFactor`。

> Sources: original to this vault（本库原创，命题与证明；在分支 `experiment-qm` 上推导，见 [[Composing Stochastic Factors]]）。Conditional-Gaussian distributions: Lauritzen & Wermuth, *Graphical Models for Associations between Variables, some of which are Qualitative and some Quantitative*, Ann. Statist. 17(1), 1989; Lauritzen, *Propagation of Probabilities, Means, and Variances in Mixed Graphical Association Models*, JASA 87(420), 1992. Gaussian sums in filtering: Sorenson & Alspach, *Recursive Bayesian Estimation Using Gaussian Sums*, Automatica 7(4), 1971. Switching models: Ghahramani & Hinton, *Variational Learning for Switching State-Space Models*, Neural Comput. 12(4), 2000. Factorial models and their mean-field E-step: Ghahramani & Jordan, *Factorial Hidden Markov Models*, Machine Learning 29, 1997. Hybrid belief propagation and mean field: Riegler, Kirkelund, Manchon, Badiu & Fleury, *Merging Belief Propagation and the Mean Field Approximation: A Free Energy Approach*, IEEE Trans. Inf. Theory 59(1), 2013. code: `lib/Lenticulum.jl/src/switching.jl`, `lib/Lenticulum.jl/src/constraint.jl`, `lib/Lenticulum.jl/src/gaussian.jl`, `lib/Mycelium.jl/src/passing.jl`
>
> Bibliography: [[Bibliography#^lauritzen1989graphical|Lauritzen & Wermuth 1989]] · [[Bibliography#^lauritzen1996graphical|Lauritzen 1996]] · [[Bibliography#^lauritzen1992propagation|Lauritzen 1992]] · [[Bibliography#^sorenson1971recursive|Sorenson & Alspach 1971]] · [[Bibliography#^ghahramani2000variational|Ghahramani & Hinton 2000]] · [[Bibliography#^ghahramani1997factorial|Ghahramani & Jordan 1997]] · [[Bibliography#^riegler2013merging|Riegler et al. 2013]]
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Gaussian Relations](https://mathstruct.org/CategoryTheory-ML-Wiki/Gaussian-Relations) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## 1. 为什么必须加点东西

`LinearConstraintFactor` 是软线性关系 $\mathcal N(\sum_i A_i x_i; c, Q)$，配上高斯先验它就是本库的整个线性高斯片段（[[The Linear Gaussian Chain]]）。

> **命题 1.** 任何由线性高斯势与高斯先验组成的因子图，无论极性与接线如何，只要约束相容且乘积可归一化，其联合分布就是高斯（可能退化）。每个边缘分布与条件分布都是高斯，所以任何接线、深度或查询选择都造不出第二个模。
>
> *证明。* 联合密度是二次型指数的乘积，因而是一个二次型的指数。高斯的边缘分布与条件分布都是高斯。$\square$

所以由简单因子搭出的生成模型需要一味非高斯配料。候选有几种：

- 离散结果选择约束；
- 约束零空间上的非高斯律（Student-$t$、Laplace）；
- 半空间约束（截断高斯）；
- 带 POVM 的 Born 规则测量。

第一种使每个信念、消息与精确边缘都留在有限的**条件高斯**族（Lauritzen & Wermuth 1989）中，不需要特殊函数。其余几种需要 Gamma 型信念、正态 CDF $\Phi$，或一个新的信念类型。下一条引理把"最小"说精确。

> **引理 2（封闭性）。** 设一个因子有离散通道 $k$ 与连续通道 $z$，其势为 $\psi(k, \cdot)$。对 $k$ 上的任何范畴消息与其余通道上的任何高斯消息，它发给连续通道的消息是（可能反常的典范）高斯的有限混合，当且仅当每个 $\psi(k, \cdot)$ 是 $z$ 的（可能退化的）二次型指数的有限和。
>
> *证明。* 若如此，与高斯的每个乘积与每个高斯积分都保持该形式，而 $k$ 上的和有限。反之，取 $z$ 为唯一连续通道且 $k$ 上的消息为集中于一个结果的点质量，消息就是 $\psi(k, \cdot)$ 本身。$\square$

因此每个结果带一个高斯位点的因子就是一般的封闭情形（至多拆分结果）。归一化的 softmax 门 $p(k \mid z)$ 在族外（其归一化子不是高斯位点的和）；未归一化的对数线性门 $\exp(a_k^\top z)$ 在族内。

## 2. 这个因子

> **定义（切换约束因子）。** 连续通道 $x_1, \dots, x_n$，离散通道 $k \in \{1, \dots, K\}$，势为
>
> $$
> f(x, k) = w_k\, \mathcal N\Bigl(\sum_i A_{k,i} x_i - b_k;\ 0,\ Q_k\Bigr), \qquad \textstyle\sum_k w_k = 1,\ Q_k \succ 0.
> $$
>
> **共享形式**每个通道一个 $A_i$、所有结果共用一个 $Q$："可观测量 $\sum_i A_i x_i$ 被测量，而结果是 $b_1, \dots, b_K$ 之一"。**一般形式**有逐结果的 $A_{k,i}$ 与 $Q_k$。

`SwitchingConstraintFactor(dims, K, m; switch = :k, noise)` 是共享形式，参数为 `(A, b, logw)` 而 $Q$ 固定，如同 `LinearConstraintFactor`。当 $K = 1$ 时它恰是一个 $c = b_1$ 的 `LinearConstraintFactor`（测试逐消息断言了这一点）。它的解集是 $A$ 的零空间的 $K$ 个平行副本配一个协方差，所以它表示平移型混合；非平行的模（过原点、角度不同的直线）需要一般形式，尚未实现。

与 `LinearConstraintFactor` 一样，$f$ 是**势**而非归一化密度：沿零空间平坦，归一化来自图的其余部分。

## 3. 消息

连续通道 $i \ne t$ 上有入消息 $\mathcal N(m_i, S_i)$、结果通道上有 $\pi_k$ 时，记

$$
d_k = b_k - \sum_{i \ne t} A_i m_i, \qquad R = Q + \sum_{i \ne t} A_i S_i A_i^\top .
$$

- **发给结果**（"量测"）：$\mu(k) \propto w_k\, \mathcal N(d_k; 0, R)$，即每个结果的证据。这是一个 `CategoricalBelief`，是似然而非后验（[[L-ADR-0006 Separate likelihood_message from invert]]）。
- **发给连续通道 $t$：**

$$
\mu(x_t) \;\propto\; \sum_k \pi_k w_k\, \mathcal N(A_t x_t;\ d_k,\ R),
$$

  这是典范高斯 $\mathcal N^{-1}(A_t^\top R^{-1} d_k,\ A_t^\top R^{-1} A_t)$ 的一个 `MixtureBelief`。所有分量共用一个精度。**逐结果的常数是消息的一部分**：它们是各分量的相对质量。若 $A_t$ 列满秩，分量是归一化高斯，结果 $k$ 的权重为 $\pi_k w_k \exp(-\tfrac12 d_k^\top R^{-1} d_k + \tfrac12 \eta_k^\top \Lambda^{-1} \eta_k)$。若不满秩，它们是反常位点，按 Mycelium 混合乘积所期望的未归一化指数加权。

高斯混合*输入*先被塌缩为其均值与协方差（`lib/Lenticulum.jl/src/gaussian.md`，"Mixture inputs"）。那是假定密度滤波，§6 说清了它的代价。

## 4. 局部自由能

因子的信念 $b(x, k) \propto f(x, k)\,\pi(k) \prod_i \mu_i(x_i)$ 对每个结果都是自由通道上的高斯，且在共享形式下它们共用一个精度。因为 $k$ 是因子的通道，它的熵是精确的：

$$
H(b) = H(q) + H(x \mid k), \qquad q = b(k).
$$

> **命题 3.** 局部泛函 $F = \mathbb E_b[-\log f] - H(b)$ 为
>
> $$
> F = \underbrace{\sum_k q_k\, \tfrac12 \bigl(\bar r_k^\top Q^{-1} \bar r_k + \operatorname{tr} Q^{-1}\operatorname{Cov} r\bigr)}_{\text{fit}}
> \;+\; \underbrace{\tfrac12 \log\det 2\pi Q - \sum_k q_k \log w_k}_{\text{complexity}}
> \; \underbrace{-\,H(q) - H(x \mid k)}_{\text{negentropy}},
> $$
>
> 每一项都有闭式。仅当 $f$ 可归一化（所有 $A$ 可逆）时它才是 KL 散度：此时 $F = \mathrm{KL}(b \,\|\, f / Z_f) - \log Z_f$。
>
> *证明。* $-\log f = \tfrac12 r_k^\top Q^{-1} r_k + \tfrac12\log\det 2\pi Q - \log w_k$，其在高斯 $b(x \mid k)$ 下的期望是均值项加迹项，而 $b$ 的熵是熵的链式法则。$Z_f < \infty$ 时 Gibbs 不等式给出 KL 形式。$\square$

在带精确消息的树上，图的 Bethe 自由能是 $-\log p(\text{data})$。测试对范畴先验、该因子与钳制数据检查了这一点，对照混合的对数密度。障碍在**变量**处：边缘为混合的连续变量没有闭式熵，所以 Bethe 和只有在这样的变量度为 1 或被钳制时才可用。

## 5. 复合恰好给出有限混合

> **命题 4.** 由切换约束因子（各带结果 $k_1, \dots, k_L$，每个 $K_l$ 个状态）、任何线性高斯因子与高斯先验组成的图，其连续变量的联合分布是至多 $\prod_l K_l$ 个分量的有限高斯混合。反之，每个 $K$ 分量高斯混合都是一个切换因子（一般形式中带逐结果协方差）。
>
> *证明。* 对每个结果构型，联合是高斯势的乘积，由命题 1 是高斯，权重为 $\prod_l w_{l,k_l}$ 乘其归一化子。对构型求和得到混合。$\square$

所以**复合买到的是参数效率，不是更大的类。**$L$ 个二元切换用 $O(L)$ 个参数给出至多 $2^L$ 个分量，但它们是有排布的：切换喂进一个求和节点时，$z = c + \sum_l k_l \delta_l + \varepsilon$，分量均值构成一个乘积网格。在分支上的测量（E3，[[Composing Stochastic Factors]]）：

- 恰好当数据具有这种排布时才划算；
- 接线方式要紧：喂进**求和节点**的切换相加，而一个共享变量上的多个约束**相交**；当切换数超过维数时有些构型无法满足。

## 6. 复合中的推断，以及消息规则

对 $L$ 个切换的精确推断要枚举 $2^L$ 个构型。消息传递是可扩展的路线，分支上的实验找到了它在哪里出错、什么能修复（E6、E7）。

- **输入塌缩的信念传播对学习有偏。**在切换喂入的求和节点处，BP 把其他切换的混合塌缩为其*先验*矩（一轮假定密度滤波）。平均场迭代，但后验被因子化。在切换重叠时，两者学到的参数离真值 0.4–1.1 nats，而精确 EM 是 0.01–0.05。原因是**成对矩** $\mathbb E[k_l k_m]$：精确边缘分布配因子化的成对矩时偏倚几乎一样大。在真参数处 $\mathbb E_z[q_l q_m]$ 错过了 explaining-away 协方差，所以真值不是 M 步的不动点。
- **精确块加迭代消掉大部分偏倚。**$B$ 个切换的块是一个有 $2^B$ 个结果（其构型）的切换因子，内部精确。把重叠的切换保持在同一块中、块轮流以其他块的当前均值更新（结构化平均场），平均达到 0.14–0.16 nats，对照逐切换图的 0.59–0.61。仅靠这些块、单轮信念传播，只能达到 0.30–0.44。

这个迭代是 Mycelium 中的**平均场节点**（`factor!(b, name, f; rule = MeanField())`，[[L-ADR-0009 Factor nodes carry a message rule]]）。这样的节点对邻居的*当前边缘*（而非腔分布）发送 $\exp \mathbb E_q[\log f]$。对切换因子，这个期望只需要均值。取 $\bar s = \sum_{i \ne t} A_i \mathbb E_q[x_i]$ 与结果的边缘 $q$：

$$
\mu(x_t) = \mathcal N^{-1}\Bigl(A_t^\top Q^{-1}\bigl(\textstyle\sum_k q_k b_k - \bar s\bigr),\ A_t^\top Q^{-1} A_t\Bigr), \qquad
\mu(k) \propto w_k \exp\bigl(-\tfrac12 (b_k - \bar s)^\top Q^{-1} (b_k - \bar s)\bigr).
$$

`LinearConstraintFactor` 有同一规则的单结果版本：把其信念传播消息的每个输入换成其均值处的点质量。求和节点在 `MeanField()` 上、块因子在信念传播上的图就是 Riegler 等（2013）的混合方案，其不动点是块结构化平均场。测试搭了一个两块的图，对照独立的坐标上升实现检查到 $10^{-6}$。在分支上，穿过这种图的 EM 以 $3 \cdot 10^{-8}$ 的精度复现了结构化平均场拟合。

## 7. 用法

```julia
using Lenticulum, Mycelium, LenticulumCore, LinearAlgebra, LuxCore, Random

# 平面上一个三分量混合，z = b_k + ε，结果带先验
f  = SwitchingConstraintFactor((z = 2,), 3, 2; noise = 0.1)
ps = (A = (z = Matrix(1.0I, 2, 2),), b = [-1.0 1.0 0.0; 0.0 0.0 2.0], logw = zeros(3))

b = GraphBuilder()
variable!(b, :z, 2); variable!(b, :k, 3)
factor!(b, :data, DataFactor(:z, [0.9, 0.2])); factor!(b, :sw, f)
factor!(b, :pk, PriorFactor(:k, CategoricalBelief([0.5, 0.3, 0.2]), k -> -log([0.5, 0.3, 0.2][k])))
connect!(b, :data, :z, :z; direction = Emitting()); connect!(b, :sw, :z, :z; direction = Absorbing())
connect!(b, :sw, :k, :k); connect!(b, :pk, :k, :k)
g = build(b)
marg, _, st, store = infer!(g, tree_schedule(g), merge(LuxCore.initialparameters(Xoshiro(0), g), (sw = ps,)), NamedTuple())
probabilities(marg.k)        # P(k | z)
```

API 文档中的教程 *Mixtures from switching factors* 完整演算了单个因子、喂进求和节点的切换网格，以及三条消息规则的并排对比。

## 8. 尚未完成

- 一般形式（逐结果的 $A_k$、$Q_k$）。其分量精度不同，而精度不同的反常分量无法一致地加权，所以反常情形需要先做一个决策。
- 有向变体——由 $Z(x)$ 归一化的切换核，反向扩散链需要它（其门依赖状态，所以它们的链不是有限混合）。
- 变量处的混合熵，从而带度为 2 及以上混合边缘的图的 Bethe 自由能，以及带平均场节点的图的自由能。两者都在 [[Extending Mycelium]] 的计划中。

Related: [[Composing Stochastic Factors]], [[Mixture Belief]], [[Categorical Belief]], [[Bethe Free Energy]], [[Hierarchical Models]], [[Extending Mycelium]]
