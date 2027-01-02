---
title: Bethe 自由能
aliases:
  - zh/Bethe 自由能
---

#theorem #algorithm

> 因子图的自由能：各因子的局部自由能，加上变量处的计数修正。树上且信念精确时，它是数据的 $-\log p$。有环图上它是 Bethe 近似，其驻点是信念传播的不动点。

> 来源：Yedidia, Freeman & Weiss, *Constructing Free-Energy Approximations and Generalized Belief Propagation Algorithms*, IEEE Trans. Inf. Theory 51(7), 2005（Bethe 自由能及其驻点）；Riegler, Kirkelund, Manchon, Badiu & Fleury, IEEE Trans. Inf. Theory 59(1), 2013，式 (17)（带平均场节点的合并自由能）；代码：`lib/Mycelium.jl/src/free_energy.jl`；测试：`test/runtests.jl`（"the chain is exact at every length"）、`lib/Lenticulum.jl/test/gaussian_oracle.jl`、`lib/Lenticulum.jl/test/lp020.jl`
>
> 文献：[[Bibliography#^yedidia2005bethe|Yedidia et al. 2005]] · [[Bibliography#^riegler2013merging|Riegler et al. 2013]]
>
> 理论（CT-ML wiki）：[Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## 公式

每个因子 $f$ 在其自身变量上有信念 $b_f \propto f\,\prod_{i \in f}\mu_{i\to f}$ 和局部自由能

$$
F_f \;=\; \mathbb E_{b_f}[-\log f] \;-\; H(b_f).
$$

每个变量 $v$ 有边缘分布 $b_v$ 和项 $F_v = -H(b_v)$。计数数取 $\kappa_f = 1$ 和 $\kappa_v = 1 - d_v$，其中 $d_v$ 表示 $v$ 处因子的数量，

$$
F_{\text{Bethe}} \;=\; \sum_f F_f \;+\; \sum_v (1 - d_v)\,F_v
\;=\; \sum_f \mathbb E_{b_f}[-\log f] \;-\; \Bigl(\sum_f H(b_f) - \sum_v (d_v - 1)\,H(b_v)\Bigr).
$$

能量直接相加。熵相加时需要修正：度为 $d_v$ 的变量出现在 $d_v$ 个因子信念中，因此其熵被计算 $d_v$ 次，须减去 $d_v - 1$ 份。

因子信念由*进入*该因子的消息构建，而不是由变量的边缘分布构建。若使用边缘分布，会把该因子自身发出的消息再次乘入（`messages_into`，`free_energy.md` §7）。

## 为什么在树上精确

树上且信念精确时，联合分布分解为

$$
p(x) \;=\; \frac{\prod_f b_f(x_f)}{\prod_v b_v(x_v)^{d_v - 1}},
$$

这是联合树分解（每个变量至少属于一个因子，且没有 $b_v(x_v)$ 为 0；将变量上的指数取为 $1 - d_v$ 时，该式一般成立）。把它代入 $\mathbb E_p[-\log \prod_f f] - H(p)$ 就得到上面的公式，而该量是 $-\log Z$。AutoBayes 的链式法则（定理 23）沿树的任意消元次序递推后，逐项相消得到同一个和：链式法则与 Bethe 形式是同一个计算按两种次序写出的形式。`chain_free_energy` 对应前者，`bethe_free_energy` 对应后者；后者不含次序，是应当报告的形式。

对于有限离散变量，上述两个步骤均已在 Lean 中证明，适用于任意无环因子图（连通与否均可），且势可以为 0（`lean/Lenticulum/BetheTree.lean` 中的 `junction_tree` 和 `betheFreeEnergy_eq_neg_log`；[[Formal Verification in Lean]]）。那里的信念按定义就是精确边缘分布。

**消息计算出这些信念。**对于有限离散变量，若势 $> 0$ 且图无环，以下结论也已在 Lean 中证明（`lean/Lenticulum/BetheTreeFixed.lean`）：

- 每个具有正消息的不动点的信念都是精确边缘分布（`beliefs_eq_marginals`），因此其 Bethe 自由能为 $-\log Z$；
- 从任意正消息开始 flooding，至多 $2|E|$ 次扫掠后即到达不动点（`floodSweep_eq_marginals`）。这个界很粗略：相互依赖的消息所成的最长链本身就足以作为所需扫掠次数的界。

第一部分比较 $F_{\text{Bethe}}$ 的两个驻点。设 $J_f$ 和 $J_v$ 为二者信念的对称散度，则 $\sum_f J_f + \sum_v (1 - d_v) J_v = 0$；边缘分布比对应的因子表更接近另一个驻点，即 $J_v \le J_f$，而在无环图上，该和又不小于每一个单独的 $J$（`le_countingSum`）。因此所有这些散度都为 0。有环图上最后一步失效，可能存在多个不动点。

计数数的总数是图的欧拉示性数，

$$
\sum_f 1 + \sum_v (1 - d_v) \;=\; |F| + |V| - |E| ,
$$

该总数在连通树上为 1，有 $L$ 个独立环时为 $1 - L$。它统计环的数量，但不度量近似误差；误差取决于势（[[Finding a Factor Graph]] 对高斯耦合测量了它）。测试套件对信念传播节点的图断言 `total_counting_number(g) == euler_characteristic(g)`。

## "精确"需要什么

树上精确成立的前提是**每条消息都属于接收者能够精确接受的族**。

| 情形 | 精确？ |
|---|---|
| 高斯、Dirac 与分类消息在 Gaussian、约束和表格因子之间 | 是（`lib/Lenticulum.jl/test/gaussian_oracle.jl`：随机树对照稠密联合求解，检查均值、协方差、自由能和梯度） |
| 秩亏（平坦）Gaussian 消息，例如来自部分观测 | 是，自 2026-11-10 起；此前 `GaussianFactor` 会抛出异常或返回错误边缘分布（[[LP-024 Findings of the review of 2026-11-09]]） |
| 切换因子进入 Gaussian 或约束因子的混合消息 | **否**：接收者把混合塌缩为矩。此时的不动点是假定密度滤波所得不动点之一，而不是该自由能的驻点 |
| 将开关及混合消息所及变量放在同一个簇节点中的同一张图 | 是（[[cluster]]；`lib/Lenticulum.jl/test/cluster.jl` 对照枚举） |
| `NonlinearFactor` | 否：其消息和自由能来自局部线性模型（[[nonlinear]]） |
| `MixtureReduction` 节点 | 未定义自由能；拒绝 |

`propagate!` 在运行时检查此表（P13）：树调度的一次扫掠后，只有在以下条件全部成立时才设置 `report.exact`：每个发送消息的节点都声明消息精确；发送消息的节点中没有 `MixtureReduction` 节点；没有因子在一条边上收到混合消息的同时在另一条边上发送消息。否则，`reason` 会列出这些原因（`lib/Mycelium.jl/src/passing.md`，“运行时检查精确性”；测试 `lib/Lenticulum.jl/test/exact_report.jl`）。它在一种情形下保持保守：没有任何消息超过 `MixtureReduction` 预算时，结果实际上是精确的，但会报告为不精确。

## 在有环图上

同一公式即 Bethe 近似。有环信念传播的不动点是其驻点（Yedidia、Freeman & Weiss），不一定是极小点，而且信念传播不一定收敛（[[Loopy Message Passing]]、[[Composing Optimisers]]）。对于 Gaussian 图，不动点处的均值精确，但方差不精确（Weiss & Freeman 2001；`test/runtests.jl`，"acausal and loopy"）。

对于有限离散变量，这一结论已在 Lean 中证明，适用于势 $> 0$ 的任意因子图（`lean/Lenticulum/BetheStationary.lean` 中的 `isStationary_iff_exists_isFixedPoint`）。如果每个信念的总和都为 1，且对每个因子 $f$ 的每个变量 $v$ 都有 $\sum_{x_f \setminus x_v} b_f(x_f) = b_v(x_v)$，则称信念为*局部一致*。它们不一定是某个联合律的边缘分布。

- 正的局部一致信念是 $F_{\text{Bethe}}$ 在局部一致信念中的驻点，当且仅当它们是具有正消息的信念传播不动点的信念。
- 这些信念唯一确定该不动点，唯一性允许每条消息各乘一个常数因子（`IsFixedPoint.unique`）。

消息 $\mu_{v \to f}$ 的对数是一致性方程的 Lagrange 乘子。这里“驻点”是在这些方程范围内而言；其他方向的导数不一定为零。

**这样的不动点总是存在**（`lean/Lenticulum/BetheExistence.lean` 中的 `exists_isFixedPoint`，条件相同）。$F_{\text{Bethe}}$ 在局部一致信念这一紧集中有全局极小值，每个全局极小值的信念都为正（`pos_of_isMinOn`），因此每个全局极小值都给出一个不动点。正性的原因如下：如果 $b_v(t) = 0$，将 $v$ 的质量中的一部分 $r$ 移到取值 $t$，并在 $v$ 的所有因子中同样移动。在这 $d_v$ 个因子中，每个因子的自由能变化均为 $r \log r$，变量处的变化为 $(1 - d_v)\, r \log r$，均只差 $r$ 阶项；总和为 $r \log r < 0$。一次扫掠是否到达不动点，以及会到达哪一个，这是另一个问题：可能有多个不动点，且不都是极小值。

**势可以为零**（禁止某些组合的表）。如果因子信念恰好在势为正的位置为正，变量信念处处为正，且没有哪个势恒为 0，上述等价仍成立（`isStationary_iff_exists_isFixedPoint_of_nonneg`）。直接禁止的取值不在覆盖范围内：单变量上的势 $(1, 0)$ 具有驻点信念 $(1, 0)$，但不存在具有正消息的不动点。此时消息也不一定唯一：两个都强制 $x = y$ 的因子只确定其消息的乘积。

**有零时可能不存在正不动点**（`lean/Lenticulum/BetheNoFixed.lean`）。取两个二元变量和两个都强制 $x = y$ 的因子；一个因子在 $x = y = 0, 1$ 处的取值分别为 $1, 2$，另一个为 $1, 1$。$x = y$ 上的均匀律是局部一致的，且在势为正处为正。但绕环一周后，每条消息的赔率都翻倍，因此没有正消息能够重现自身：扫掠会永远把信念推向 $x = y = 1$。（所有消息都为 $(0, 1)$ 这一极限确实能够重现自身，但会禁止取值 0。）由上述等价，具有该支撑的驻点也不存在。因此，存在性定理只适用于正势。Gaussian 变量不在覆盖范围内。

## 梯度

在不动点处信念是驻定的，因此 $F_{\text{Bethe}}$ 对参数的导数是各因子在固定信念处的偏导数之和（包络定理）：

$$
\frac{dF_{\text{Bethe}}}{d\theta} \;=\; \sum_f \partial_\theta F_f(b_f, \theta).
$$

`free_energy_gradient` 计算该式（`factor_belief`、`belief_free_energy`；[[LP-020 The fixed-message parameter gradient is not the free-energy gradient]]）。这一步要求信念可微地随 $\theta$ 变化，并保持局部一致。这一导数结论对于有限离散变量也已在 Lean 中证明（`lean/Lenticulum/BetheStationary.lean` 中的 `hasDerivAt_betheFreeEnergy_of_isStationary`），有环图同样适用；此时它是 $F_{\text{Bethe}}$ 的梯度，而不是 $-\log Z$ 的梯度。若势为正，在 $\theta_0$ 处严格可微，并且该处的一个不动点使 $F_{\text{Bethe}}$ 沿局部一致方向的二阶导数非退化，则在 $\theta_0$ 附近的 $\theta$ 上存在一族不动点，该族经过上述不动点，并且在 $\theta_0$ 处**可微**（`lean/Lenticulum/BetheImplicit.lean` 中的 `exists_stationary_family`、`exists_hasDerivAt_betheFreeEnergy`）。退化时，不动点可能合并或消失，梯度也可能不存在。若势关于任意多个参数为 $C^k$，$k\ge1$，则该族也具有相应的光滑性，是该不动点附近唯一的一族，并且梯度式在附近所有参数处成立，平均场节点也一样（`lean/Lenticulum/HybridImplicit.lean` 中的 `exists_hybrid_family`、`contDiffAt_of_continuousAt`；[[L-SPEC-005 The Hybrid Free Energy]]）。

**扫掠能显示何时发生**（`lean/Lenticulum/BetheSpectrum.lean` 中的 `not_betheNondegenerate_iff`，条件相同）。在不动点处，二阶导数退化当且仅当线性化 flooding 扫掠具有特征值 1；这里消息与归一化扫掠一样，只计到常数因子。因此，扫掠以线性速率收敛的不动点（[[Loopy Message Passing]]，“局部收敛”）是非退化的，并具有上述梯度；`bench/bp_spectrum.jl` 中接近 1 的特征值会同时警告梯度和收敛速率可能出现问题。小于 $-1$ 的特征值会使扫掠发散，但本身不提供关于梯度的信息：同一不动点也可能具有特征值 1，仍须另行检查。阻尼不会使特征值 1 移位。线性化扫掠取条件均值；消息取对数时，

$$
\delta\mu_{f \to v}(t) = \sum_{w \in f,\, w \ne v} \mathbb E_{b_f}\bigl[\delta\mu_{w \to f}(x_w) \mid x_v = t\bigr], \qquad
\delta\mu_{v \to f}(t) = \sum_{g \ni v,\, g \ne f} \delta\mu_{g \to v}(t) .
$$

Lean 定理说的是任意正的局部一致信念上的这个算子；它只是在能产生这些信念的消息处才是线性化扫掠。例如，取四个二元变量，全部六对上的势都为 1，变量信念均匀，且配对表的对角线为 $\tfrac38$，非对角线为 $\tfrac18$。该算子有特征值 1，但这些势下没有消息能产生这些信念，而扫掠本身的输出始终相同，只允许相差常数因子。

例：四个二元变量，全部六对由 $e^{J x_u x_v}$ 耦合，没有场。在单变量信念均匀的不动点处，二者同时在 $\tanh J = \tfrac12$ 时发生（已作数值检查）。

在上表答案为“是”的树上，它是 $-\log p$ 的梯度。上表答案为“否”时，信念不是所报告自由能的驻点，包络论证不适用；`fit_em` 因而不一定下降。

## 其他节点规则

- **平均场节点**贡献平均能量 $\mathbb E_{\prod_i q_i}[-\log f]$，没有熵项；变量计数数只计算信念传播邻居：$\kappa_v = 1 - |N_{\mathrm{BP}}(v)|$（Riegler 等，式 17；[[L-SPEC-005 The Hybrid Free Energy]]）。此时计数数的总数不再是欧拉示性数。
- **期望传播节点**与信念传播节点同样计数（[[L-SPEC-008 Expectation Propagation and Mixture Reduction]]）。
- **`RelayFactor`**（两个变量之间的相等关系）能量为零，熵为合并信念的熵，$F = -H(q)$：没有它，被中继变量的额外度数就无法计数（[[LP-019 Defects found in the review of the core packages]]）。

## 熵的约定

`variable_entropy` 对 Gaussian 取相对于 Lebesgue 测度的微分熵，对分类分布取 Shannon 熵，对 `DiracBelief` 取 0（[[LP-006 Gaussian entropies are relative to Lebesgue measure]]）。点取 0 是钳制变量的约定：此时因子信念只遍历其他变量，总和为钳制值的 $-\log p$（已在 `lib/Lenticulum.jl/test/gaussian_oracle.jl` 中检查）。

同一约定也推广到关系仅在部分方向固定的信念（具有硬方向的 `ExtendedGaussian`，来自 `HardConstraintFactor`）：每个熵都相对于信念自身支撑上的 Lebesgue 测度计算（`support_entropy`），点仍取 0。关系自身的项是带噪关系项的有限极限，$\tfrac12\log\det\tilde G\tilde G^\top - H_R(b_f)$。有了这些约定，树上的总和为 $-\log Z$（`lib/Lenticulum.jl/test/hard_free_energy.jl`；[[hard_constraint]] “自由能”）。

两个推论：

- 只有钳制相同变量时，不同图的自由能才可比较。同一变量在图甲中被钳制，在图乙中则给定一个窄 Gaussian，两者造成的自由能之差会随着 Gaussian 变窄而无界增长。会比较含数据各图自由能的结构搜索，必须在每个候选图中都钳住数据。[[Finding a Factor Graph]] 和 [[RQ-004 Is the Bethe Criterion Consistent for Structure Learning]] 的评分则采用另一种构造：每个候选都使用*没有钳制任何变量*的图的自由能，即其对数归一化子，再加入数据的能量。
- 在未钳制变量上传递点的因子（扩散因子的 `message = :point`）在为温度 1 写出的公式内以温度 0 运行：熵项消失，剩下的是 [[Energy-Based Factor Graphs]] §3.2 的能量。

## 评分

`factor_free_energies` 返回按因子名索引的逐因子项，每个因子自己的标量化作用于自己的项（[[Scalar and Multivariate Energy]]）。Gaussian 族把每一项评分为 `(fit, complexity, negentropy)`。

相关：[[Loopy Message Passing]]、[[free_energy]]、[[Energy-Based Factor Graphs]]、[[Finding a Factor Graph]]、[[The Linear Gaussian Chain]]
