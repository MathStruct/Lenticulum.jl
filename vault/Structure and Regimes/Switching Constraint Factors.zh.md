---
title: 切换约束因子
aliases:
  - zh/切换约束因子
---

#definition #theorem

> **中文翻译。** 术语以英文原文为准，译文可能落后于原文。

> **切换约束因子**是这样的线性约束：其右端由一个离散结果选择：$0 = \sum_i A_i x_i - b_k + \varepsilon$，且 $P(k) = w_k$。线性高斯因子无论怎样接线都不会产生第二个模。这是在保持每条消息和每个局部自由能都有闭式表达的前提下，做到这一点的最小扩展；复合后，它恰好能表示有限高斯混合。在 Lenticulum 中它是 `SwitchingConstraintFactor`。

> 来源：本库原创（命题与证明；在分支 `experiment-qm` 上推导，见 [[Composing Stochastic Factors]]）。条件高斯分布：Lauritzen & Wermuth, *Graphical Models for Associations between Variables, some of which are Qualitative and some Quantitative*, Ann. Statist. 17(1), 1989; Lauritzen, *Propagation of Probabilities, Means, and Variances in Mixed Graphical Association Models*, JASA 87(420), 1992. 滤波中的高斯和：Sorenson & Alspach, *Recursive Bayesian Estimation Using Gaussian Sums*, Automatica 7(4), 1971. 切换模型：Ghahramani & Hinton, *Variational Learning for Switching State-Space Models*, Neural Comput. 12(4), 2000. 因子模型及其平均场 E 步：Ghahramani & Jordan, *Factorial Hidden Markov Models*, Machine Learning 29, 1997. 混合信念传播与平均场：Riegler, Kirkelund, Manchon, Badiu & Fleury, *Merging Belief Propagation and the Mean Field Approximation: A Free Energy Approach*, IEEE Trans. Inf. Theory 59(1), 2013；代码：`lib/Lenticulum.jl/src/switching.jl`, `lib/Lenticulum.jl/src/constraint.jl`, `lib/Lenticulum.jl/src/gaussian.jl`, `lib/Mycelium.jl/src/passing.jl`
>
> 参考文献：[[Bibliography#^lauritzen1989graphical|Lauritzen & Wermuth 1989]] · [[Bibliography#^lauritzen1996graphical|Lauritzen 1996]] · [[Bibliography#^lauritzen1992propagation|Lauritzen 1992]] · [[Bibliography#^sorenson1971recursive|Sorenson & Alspach 1971]] · [[Bibliography#^ghahramani2000variational|Ghahramani & Hinton 2000]] · [[Bibliography#^ghahramani1997factorial|Ghahramani & Jordan 1997]] · [[Bibliography#^riegler2013merging|Riegler et al. 2013]]
>
> 理论（CT-ML wiki）：[Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Gaussian Relations](https://mathstruct.org/CategoryTheory-ML-Wiki/Gaussian-Relations) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## 1. 为什么必须加点东西

`LinearConstraintFactor` 是软线性关系 $\mathcal N(\sum_i A_i x_i; c, Q)$，配上高斯先验它就是本库的整个线性高斯片段（[[The Linear Gaussian Chain]]）。

> **命题 1.** 任何由线性高斯势与高斯先验组成的因子图，无论极性与接线如何，只要约束相容且乘积可归一化，其联合分布就是高斯（可能退化）。每个边缘分布和条件分布都是高斯，因此，无论接线方式、图的深度或查询选择如何，都不会产生第二个模。
>
> *证明。* 联合密度是二次型指数的乘积，因而是一个二次型的指数。高斯的边缘分布与条件分布都是高斯。$\square$

因此，由简单因子搭建的生成模型必须引入一种非高斯成分。候选有几种：

- 离散结果选择约束；
- 约束零空间上的非高斯律（Student-$t$、Laplace）；
- 半空间约束（截断高斯）；
- 带 POVM 的 Born 规则测量。

第一种方法能让每个信念、消息和精确边缘都留在有限的**条件高斯**族（Lauritzen & Wermuth 1989）中，且不需要特殊函数。其余几种需要 Gamma 型信念、正态 CDF $\Phi$，或一个新的信念类型。下一条引理会明确“最小”的含义。

> **引理 2（封闭性）。** 设因子有离散通道 $k$、连续通道 $z$ 和势 $\psi(k, \cdot)$。对 $k$ 上的任意范畴消息和其余通道上的任意高斯消息，它发往连续通道的消息都是（可能反常的典范）高斯的有限混合，当且仅当每个 $\psi(k, \cdot)$ 都是 $z$ 的（可能退化的）二次型指数的有限和。
>
> *证明。* 若条件成立，与高斯消息相乘以及作高斯积分都保持这种形式，且 $k$ 上的求和是有限的。反过来，令 $z$ 为唯一连续通道，并取 $k$ 上的消息为集中于一个结果的点质量，则消息就是 $\psi(k, \cdot)$ 本身。$\square$

因此，在至多需要拆分结果的意义下，每个结果对应一个高斯位点的因子就是一般的封闭情形。归一化的 softmax 门 $p(k \mid z)$ 在族外（其归一化因子不是高斯位点之和）；未归一化的对数线性门 $\exp(a_k^\top z)$ 在族内。

## 2. 这个因子

> **定义（切换约束因子）。** 连续通道 $x_1, \dots, x_n$，离散通道 $k \in \{1, \dots, K\}$，势为
>
> $$
> f(x, k) = w_k\, \mathcal N\Bigl(\sum_i A_{k,i} x_i - b_k;\ 0,\ Q_k\Bigr), \qquad \textstyle\sum_k w_k = 1,\ Q_k \succ 0.
> $$
>
> **共享形式**为每个通道配置一个 $A_i$，并让所有结果共用一个 $Q$，即“测量可观测量 $\sum_i A_i x_i$，结果为 $b_1, \dots, b_K$ 之一”。**一般形式**则使用逐结果的 $A_{k,i}$ 与 $Q_k$。

`SwitchingConstraintFactor(dims, K, m; switch = :k, noise)` 是共享形式，参数为 `(A, b, logw)`，且 $Q$ 固定，如同 `LinearConstraintFactor`。当 $K = 1$ 时，它恰好是一个 $c = b_1$ 的 `LinearConstraintFactor`（测试已逐条消息断言这一点）。它的解集是 $A$ 的零空间的 $K$ 个平行副本，且共用一个协方差，因此它表示平移型混合；非平行的模（过原点、角度不同的直线）需要一般形式，尚未实现。

与 `LinearConstraintFactor` 一样，$f$ 是**势**而非归一化密度：沿零空间平坦，归一化来自图的其余部分。

## 3. 消息

当连续通道 $i \ne t$ 上的入消息为 $\mathcal N(m_i, S_i)$，结果通道上的消息为 $\pi_k$ 时，记

$$
d_k = b_k - \sum_{i \ne t} A_i m_i, \qquad R = Q + \sum_{i \ne t} A_i S_i A_i^\top .
$$

- **发给结果**（"量测"）：$\mu(k) \propto w_k\, \mathcal N(d_k; 0, R)$，即每个结果的证据。这是一个 `CategoricalBelief`，表示似然而非后验（[[L-ADR-0006 Separate likelihood_message from invert]]）。
- **发给连续通道 $t$：**

$$
\mu(x_t) \;\propto\; \sum_k \pi_k w_k\, \mathcal N(A_t x_t;\ d_k,\ R),
$$

  这是由典范高斯 $\mathcal N^{-1}(A_t^\top R^{-1} d_k,\ A_t^\top R^{-1} A_t)$ 组成的一个 `MixtureBelief`。所有分量共用一个精度。**逐结果的常数是消息的一部分**：它们是各分量的相对质量。若 $A_t$ 列满秩，分量是归一化高斯，结果 $k$ 的权重为 $\pi_k w_k \exp(-\tfrac12 d_k^\top R^{-1} d_k + \tfrac12 \eta_k^\top \Lambda^{-1} \eta_k)$。若不满秩，它们是反常位点，并按 Mycelium 混合乘积所要求的方式以未归一化指数加权。

高斯混合*输入*会先塌缩为均值和协方差（`lib/Lenticulum.jl/src/gaussian.md`，"Mixture inputs"）。这是假定密度滤波，§6 说明了其代价。

## 4. 局部自由能

因子的信念 $b(x, k) \propto f(x, k)\,\pi(k) \prod_i \mu_i(x_i)$ 对每个结果都是自由通道上的高斯，且在共享形式下它们共用一个精度。由于 $k$ 是因子的一个通道，该信念的熵可以精确计算：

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
> 各项均有闭式表达。只有当 $f$ 可归一化（所有 $A$ 可逆）时，它才是 KL 散度：此时 $F = \mathrm{KL}(b \,\|\, f / Z_f) - \log Z_f$。
>
> *证明。* $-\log f = \tfrac12 r_k^\top Q^{-1} r_k + \tfrac12\log\det 2\pi Q - \log w_k$；在高斯 $b(x \mid k)$ 下求期望，得到均值项与迹项，$b$ 的熵则由熵的链式法则得到。$Z_f < \infty$ 时 Gibbs 不等式给出 KL 形式。$\square$

在消息精确的树上，图的 Bethe 自由能是 $-\log p(\text{data})$。测试针对范畴先验、该因子和钳制数据检查了这一点，并以混合的对数密度作对照。困难出在**变量**上：边缘分布为混合的连续变量没有闭式熵，因此只有当这类变量的度为 1 或被钳制时，Bethe 和才能使用。

## 5. 复合恰好给出有限混合

> **命题 4.** 由切换约束因子（各带结果 $k_1, \dots, k_L$，每个 $K_l$ 个状态）、任意线性高斯因子和高斯先验组成的图中，连续变量的联合分布是至多 $\prod_l K_l$ 个分量的有限高斯混合。反过来，每个 $K$ 分量高斯混合都是一个切换因子（一般形式中带逐结果协方差）。
>
> *证明。* 对于每种结果构型，联合分布是高斯势的乘积，由命题 1 可知其为高斯，权重为 $\prod_l w_{l,k_l}$ 与其归一化子的乘积；对所有构型求和即得混合。$\square$

因此，**复合带来的是参数效率，而不是更大的模型类。**$L$ 个二元切换用 $O(L)$ 个参数给出至多 $2^L$ 个分量，但这些分量是有规律排布的：切换喂进一个求和节点时，$z = c + \sum_l k_l \delta_l + \varepsilon$，分量均值构成一个乘积网格。在分支上的测量（E3，[[Composing Stochastic Factors]]）：

- 划算与否恰好取决于数据是否具有这种排布；
- 接线方式要紧：喂进**求和节点**的切换相加，而一个共享变量上的多个约束**相交**；当切换数超过维数时有些构型无法满足。

## 6. 复合中的推断，以及消息规则

对 $L$ 个切换进行精确推断需要枚举 $2^L$ 个构型。消息传递是可扩展的途径，分支上的实验找到了它在哪里出错，以及什么方法能修复（E6、E7）。

- **输入塌缩的信念传播对学习有偏。**在由切换供输入的求和节点处，BP 会把其他切换的混合塌缩为其*先验*矩（进行一轮假定密度滤波）。平均场会迭代，但后验被因子化。当切换相互重叠时，两者学到的参数与真值相差 0.4–1.1 nats，而精确 EM 的偏差为 0.01–0.05。原因在于**成对矩** $\mathbb E[k_l k_m]$：即使边缘分布精确而成对矩被因子化，偏倚也几乎同样大。在真参数处，$\mathbb E_z[q_l q_m]$ 漏掉了由“解释掉”效应产生的协方差，因此真值不是 M 步的不动点。
- **精确块加迭代能消除大部分偏倚。**$B$ 个切换组成的块相当于一个具有 $2^B$ 个结果（即各种构型）的切换因子，块内计算精确。将相互重叠的切换放在同一块中，各块轮流使用其他块的当前均值更新（结构化平均场），平均误差达到 0.14–0.16 nats，而逐切换图的误差为 0.59–0.61。仅靠这些块进行单轮信念传播，误差也只能达到 0.30–0.44。

这种迭代对应 Mycelium 中的**平均场节点**（`factor!(b, name, f; rule = MeanField())`，[[L-ADR-0009 Factor nodes carry a message rule]]）。这样的节点根据邻居的*当前边缘*（而非腔分布）计算并发送 $\exp \mathbb E_q[\log f]$。对切换因子，计算该期望只需均值。令 $\bar s = \sum_{i \ne t} A_i \mathbb E_q[x_i]$，并令 $q$ 为结果的边缘分布：

$$
\mu(x_t) = \mathcal N^{-1}\Bigl(A_t^\top Q^{-1}\bigl(\textstyle\sum_k q_k b_k - \bar s\bigr),\ A_t^\top Q^{-1} A_t\Bigr), \qquad
\mu(k) \propto w_k \exp\bigl(-\tfrac12 (b_k - \bar s)^\top Q^{-1} (b_k - \bar s)\bigr).
$$

`LinearConstraintFactor` 使用同一规则的单结果版本：将其信念传播消息的每个输入替换为其均值处的点质量。将求和节点设为 `MeanField()`，将块因子设为信念传播，所得图就是 Riegler 等（2013）的混合方案，其不动点对应块结构化平均场。测试构建了一个含两块的图，并与独立的坐标上升实现对照，精度达到 $10^{-6}$。在分支上，穿过这种图运行 EM，能够以 $3 \cdot 10^{-8}$ 的精度复现结构化平均场拟合。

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

API 文档中的教程 *Mixtures from switching factors* 逐步演示了单个因子、向求和节点输入切换的网格，以及三条消息规则的并排对比。

## 8. 尚未完成

- 一般形式（各结果使用自己的 $A_k$、$Q_k$）。其分量的精度不同，而精度不同的反常分量无法一致加权，因此必须先决定如何处理反常情形。
- 有向变体，即由 $Z(x)$ 归一化的切换核；反向扩散链需要它（其门依赖状态，因此这样的链不是有限混合）。
- 变量上的混合熵，以及由此需要的两种自由能：具有度为 2 及以上混合边缘的图的 Bethe 自由能，和含平均场节点的图的自由能。这两种自由能都列在 [[Extending Mycelium]] 的计划中。

相关：[[Composing Stochastic Factors]], [[Mixture Belief]], [[Categorical Belief]], [[Bethe Free Energy]], [[Hierarchical Models]], [[Extending Mycelium]]
