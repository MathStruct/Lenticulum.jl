---
title: Bethe 自由能
aliases:
  - zh/Bethe 自由能
---

#theorem #algorithm

> **中文翻译。** 术语以英文原文为准，译文可能落后于原文。

> 因子图的自由能：因子的局部自由能，加上变量处的一个计数修正。在树上、在精确信念处，它是数据的 $-\log p$。在有环图上它是 Bethe 近似，其驻点即信念传播的不动点。

> Sources: Yedidia, Freeman & Weiss, *Constructing Free-Energy Approximations and Generalized Belief Propagation Algorithms*, IEEE Trans. Inf. Theory 51(7), 2005（Bethe 自由能及其驻点）; Riegler, Kirkelund, Manchon, Badiu & Fleury, IEEE Trans. Inf. Theory 59(1), 2013, eq. (17)（带平均场节点的合并自由能）; code: `lib/Mycelium.jl/src/free_energy.jl`, tests: `test/runtests.jl`（"the chain is exact at every length"）, `lib/Lenticulum.jl/test/gaussian_oracle.jl`, `lib/Lenticulum.jl/test/lp020.jl`
>
> Bibliography: [[Bibliography#^yedidia2005bethe|Yedidia et al. 2005]] · [[Bibliography#^riegler2013merging|Riegler et al. 2013]]
>
> Theory (CT-ML wiki): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## 公式

每个因子 $f$ 在它自己的变量上有一个信念 $b_f \propto f\,\prod_{i \in f}\mu_{i\to f}$，和一个局部自由能

$$
F_f \;=\; \mathbb E_{b_f}[-\log f] \;-\; H(b_f).
$$

每个变量 $v$ 有边缘分布 $b_v$ 和项 $F_v = -H(b_v)$。取计数数 $\kappa_f = 1$、$\kappa_v = 1 - d_v$（$d_v$ 数 $v$ 处的因子个数），

$$
F_{\text{Bethe}} \;=\; \sum_f F_f \;+\; \sum_v (1 - d_v)\,F_v
\;=\; \sum_f \mathbb E_{b_f}[-\log f] \;-\; \Bigl(\sum_f H(b_f) - \sum_v (d_v - 1)\,H(b_v)\Bigr).
$$

能量相加。熵带一个修正相加：度为 $d_v$ 的变量出现在 $d_v$ 个因子信念中，所以它的熵被计了 $d_v$ 次，要去掉 $d_v - 1$ 份。

因子信念由*进入*该因子的消息构成，而非由变量的边缘分布构成。用边缘分布会把该因子自己发出的消息再乘回去（`messages_into`，`free_energy.md` §7）。

## 为什么在树上精确

在带精确信念的树上，联合分布分解为

$$
p(x) \;=\; \frac{\prod_f b_f(x_f)}{\prod_v b_v(x_v)^{d_v - 1}},
$$

即联合树分解。把它代入 $\mathbb E_p[-\log \prod_f f] - H(p)$ 就得到上面的公式，而这个量是 $-\log Z$。AutoBayes 的链式法则（定理 23）沿树的任何消元次序折叠后，伸缩成同一个和：链式法则与 Bethe 形式是同一计算写成的两种次序。`chain_free_energy` 是前者，`bethe_free_energy` 是后者；后者不含次序，是应当报告的那个。

计数数的总和是图的欧拉示性数，

$$
\sum_f 1 + \sum_v (1 - d_v) \;=\; |F| + |V| - |E| ,
$$

连通树为 1，带 $L$ 个独立环为 $1 - L$。它数环；它不度量近似的误差——那取决于势（[[Finding a Factor Graph]] 对高斯耦合测了它）。测试套件对信念传播节点的图断言 `total_counting_number(g) == euler_characteristic(g)`。

## "精确"需要什么

树上精确成立的前提是**每条消息都恰好属于其接收者能无损接受的族**。

| 情形 | 精确？ |
|---|---|
| 高斯、Dirac 与范畴消息在 Gaussian、约束与表格因子之间 | 是（`lib/Lenticulum.jl/test/gaussian_oracle.jl`：随机树对照稠密联合求解，均值、协方差、自由能与梯度） |
| 秩亏（平坦）高斯消息，例如来自部分观测 | 是，自 2026-11-10 起；此前 `GaussianFactor` 抛错或返回错误的边缘分布（[[LP-024 Findings of the review of 2026-11-09]]） |
| 来自切换因子的混合消息进入高斯或约束因子 | **否**：接收方把混合塌缩为其各阶矩。此时的不动点是假定密度滤波（assumed-density filtering）的不动点之一，不是这个自由能的驻点 |
| 把切换与它的混合触及的变量放进同一个簇节点的同一张图 | 是（[[cluster]]；`lib/Lenticulum.jl/test/cluster.jl` 对照枚举） |
| `NonlinearFactor` | 否：其消息与自由能是局部线性模型的（[[nonlinear]]） |
| `MixtureReduction` 节点 | 未定义自由能；被拒绝 |

`propagate!` 在运行时检查这张表（P13）：在一次树调度的扫动之后，仅当每个发消息的节点都声明其消息精确、没有 `MixtureReduction` 节点、也没有因子在一条边上收到混合的同时在另一条边上发送时，才置 `report.exact`；否则其 `reason` 逐项指明（`lib/Mycelium.jl/src/passing.md`，"Exactness checked at run time"；测试 `lib/Lenticulum.jl/test/exact_report.jl`）。它在一处是保守的：没有任何消息超过的 `MixtureReduction` 预算是精确的，但会被报告为不精确。

## 在有环图上

同一个公式就是 Bethe 近似。loopy 信念传播的不动点是它的驻点（Yedidia、Freeman & Weiss），未必是极小点，而且信念传播未必收敛（[[Loopy Message Passing]]、[[Composing Optimisers]]）。对高斯图，不动点处的均值精确而方差不精确（Weiss & Freeman 2001；`test/runtests.jl`，"acausal and loopy"）。

## 梯度

在不动点处信念是驻定的，所以 $F_{\text{Bethe}}$ 对参数的导数是各因子在固定信念处的偏导数之和（信封定理）：

$$
\frac{dF_{\text{Bethe}}}{d\theta} \;=\; \sum_f \partial_\theta F_f(b_f, \theta).
$$

`free_energy_gradient` 计算它（`factor_belief`、`belief_free_energy`；[[LP-020 The fixed-message parameter gradient is not the free-energy gradient]]）。在树上、当上表说"是"时，它是 $-\log p$ 的梯度。当上表说"否"时，信念不是所报告自由能的驻点，信封论证不适用；`fit_em` 便不必下降。

## 其他节点规则

- **平均场节点**贡献平均能量 $\mathbb E_{\prod_i q_i}[-\log f]$ 而无熵项，且变量的计数数只数信念传播邻居：$\kappa_v = 1 - |N_{\mathrm{BP}}(v)|$（Riegler 等，eq. 17；[[L-SPEC-005 The Hybrid Free Energy]]）。此时总和不再是欧拉示性数。
- **期望传播节点**与信念传播节点同样计数（[[L-SPEC-008 Expectation Propagation and Mixture Reduction]]）。
- **`RelayFactor`**（两变量间的相等关系）能量为零、熵为合并信念的熵，$F = -H(q)$：没有它，被中继变量的额外自由度就未被计入（[[LP-019 Defects found in the review of the core packages]]）。

## 熵的约定

`variable_entropy` 对高斯是相对 Lebesgue 测度的微分熵，对范畴分布是 Shannon 熵，对 `DiracBelief` 是 0（[[LP-006 Gaussian entropies are relative to Lebesgue measure]]）。点取 0 是钳制变量的约定：因子信念于是只遍历其余变量，而这个和是被钳制值的 $-\log p$（在 `lib/Lenticulum.jl/test/gaussian_oracle.jl` 中检查）。

同一约定推广到关系只在某些方向上固定的信念（带硬方向的 `ExtendedGaussian`，来自 `HardConstraintFactor`）：每个熵相对该信念自身支撑集上的 Lebesgue 测度取（`support_entropy`），点照旧取 0。关系自己的项是带噪关系项的有限极限，$\tfrac12\log\det\tilde G\tilde G^\top - H_R(b_f)$。有了这些，树上之和是 $-\log Z$（`lib/Lenticulum.jl/test/hard_free_energy.jl`；[[hard_constraint]] "Free energy"）。

两个推论：

- 只有钳制同样的变量时，自由能才能跨图比较。一张图里钳制的变量在另一张图里换成窄高斯，两者之差在高斯变窄时无界增长。比较自由能的结构搜索（[[Finding a Factor Graph]]、[[RQ-004 Is the Bethe Criterion Consistent for Structure Learning]]）必须在每个候选中钳住数据。
- 在未钳制变量上传送点的因子（扩散因子的 `message = :point`）是在为温度一写的公式里以温度零运行：熵项消失，剩下的就是 [[Energy-Based Factor Graphs]] §3.2 的能量。

## 评分

`factor_free_energies` 返回以因子名为键的逐因子项，且每个因子自己的标量化作用在它自己的项上（[[Scalar and Multivariate Energy]]）。高斯族把每项评分为 `(fit, complexity, negentropy)`。

Related: [[Loopy Message Passing]], [[free_energy]], [[Energy-Based Factor Graphs]],
[[Finding a Factor Graph]], [[The Linear Gaussian Chain]]
