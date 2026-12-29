---
title: 隐式扩散学习器
aliases:
  - zh/隐式扩散学习器
---

#definition #theorem #derivation #design

> **中文翻译。** 术语以英文原文为准，译文可能落后于原文。

> **[[ImplicitREDDiff]] 背后的推导，完整推演。** 扩散模型把一个关系 $R_\theta \subseteq Z$ 定义为残差场的零点集。推断是在该场上求根，反向传播是根的伴随。经 Tweedie 公式读出：RED-Diff 的 stop-gradient 场是某个势的**精确梯度**——带噪边缘分布的负对数密度的加权平均，在节点移位后的点处求值。于是最初素描中的标量能量与多变量能量是同一个对象，而推断是一个近端步（proximal step）。这个势比数据密度平滑，且当节点带噪时平滑两次（§5）。
>
> 实现于 `lib/VariationalDiffusion.jl/src/implicit.jl` 与 `analytic.jl`；见 [[implicit]]、[[analytic]]。

> Sources: original to this vault（本库原创，设计与分析）; builds on Song et al., *Score-Based Generative Modeling through Stochastic Differential Equations*, ICLR 2021, [arXiv:2011.13456](https://arxiv.org/abs/2011.13456); Mardani, Song, Kautz & Vahdat, *A Variational Perspective on Solving Inverse Problems with Diffusion Models*, [arXiv:2305.04391](https://arxiv.org/abs/2305.04391), Proposition 2; Efron, *Tweedie's Formula and Selection Bias*, JASA 2011; code: `implicit.jl`, `analytic.jl`
>
> Bibliography: [[Bibliography#^song2021sde|Song et al. 2021]] · [[Bibliography#^mardani2024reddiff|Mardani et al. 2024]] · [[Bibliography#^efron2011tweedie|Efron 2011]]
>
> Theory (CT-ML wiki): [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Least Fixed Point](https://mathstruct.org/CategoryTheory-ML-Wiki/Least-Fixed-Point) · [Bisimulation](https://mathstruct.org/CategoryTheory-ML-Wiki/Bisimulation)

## 1. 从函数到关系

显式学习拟合 $f_\theta : X \to Y$。隐式学习通过残差 $r_\theta : Z \to E$ 拟合关系 $R_\theta \subseteq Z = Z_1 \times \dots \times Z_n$：

$$
z \in R_\theta \quad:\Longleftrightarrow\quad r_\theta(z) = 0 .
$$

方向（什么是输入、什么是输出）不是模型的一部分。它在推断时选择——正是这一点让一个模型服务于每一个条件分布。对扩散模型，残差来自分数（score），本节的其余部分推导它。

## 2. 极性是一个精度向量

把 $z \in \mathbb R^n$ 的坐标分为输入 $X$、输出 $Y$ 与潜变量 $U$，配对角选择矩阵 $P_x + P_y + P_u = \mathrm{Id}$（两两正交），并加权，$P = \rho_x P_x + \rho_y P_y + \rho_u P_u$。在代码中这是一个**精度向量** $\rho \in [0, \infty]^n$，也是 `precision_vector(f, polarity)` 对一个 [[The Diffusion Factor|DiffusionFactor]] 返回的东西：

| $\rho_i$ | 坐标 $i$ 是 | 约束 |
|---|---|---|
| $\infty$ | **硬**输入 | $z_i = z_{0,i}$，由投影施加 |
| 大而有限 | **软**输入（带噪证据） | 惩罚 $\tfrac12\rho_i^2(z_i - z_{0,i})^2$ |
| 小、$> 0$ | **锚定**在先前值上的输出 | 拉向 $z_{0,i}$ 的近端项 |
| $0$ | 自由输出或潜变量 | 无 |

对最初素描的两处修正：
- 典型的排序是 $\rho_x \gg \rho_u \geq \rho_y \approx 0$，而非反过来：输入被钉得最紧。
- *非零*的 $\rho_y$ 不是麻烦。它把输出锚定在先前的值 $y_0$ 上，正是它让推断**可热启动、可选分支**（§6）。

记 $F = \{i : \rho_i < \infty\}$ 为自由坐标集，$C$ 为钳制坐标集。

## 3. 残差，以及使它成为梯度的定理

RED-Diff 的正则项梯度（Mardani 等，命题 2），权重 $\lambda_t = \lambda\sigma_t/\alpha_t$，为

$$
g_\theta(z) \;=\; \mathbb E_{t,\varepsilon}\bigl[\lambda_t\,(\varepsilon_\theta(\alpha_t z + \sigma_t\varepsilon, t) - \varepsilon)\bigr],
$$

即丢掉网络 Jacobi 阵（"stop-gradient"）后的分数匹配项的梯度。加上极性项，得到自由坐标上的**残差**：

$$
r(z) \;=\; g_\theta(z) + \rho^2 \odot (z - z_0), \qquad r_F(z) = 0,\quad z_C = z_{0,C}.
$$

这是 [[ImplicitREDDiff]] 中"多变量能量"的正确形式。与素描相比：数据项以 $\rho^2$ 而非 $\rho$ 进入，因为它是 $\tfrac12\lVert P(z_0 - z)\rVert^2$ 的*梯度*；重参数化中的因子 $\alpha_t$ 被吸进 $\lambda_t$；残差不在期望内部平方。

> **定理（stop-gradient 场是保守的）。** 若 $\varepsilon_\theta = \varepsilon^\ast$ 是最优噪声预测器，则
> $$
> g(z) \;=\; \nabla_z\,\Phi(z), \qquad \Phi(z) \;=\; -\,\mathbb E_{t,\varepsilon}\Bigl[\lambda_t\tfrac{\sigma_t}{\alpha_t}\,\log p_t(\alpha_t z + \sigma_t\varepsilon)\Bigr],
> $$
> 且对任何固定的噪声节点集，同一恒等式逐节点成立，至多差一个常向量 $-\sum_k w_k\lambda_{t_k}\varepsilon_k$（一个线性函数的梯度）。

*证明。* 对高斯扰动核的 Tweedie 公式给出
$\varepsilon^\ast(x, t) = \mathbb E[\varepsilon \mid x_t = x] = -\sigma_t\nabla_x\log p_t(x)$。
固定 $\varepsilon$ 时，链式法则给出
$\nabla_z \log p_t(\alpha_t z + \sigma_t\varepsilon) = \alpha_t \nabla\log p_t(\alpha_t z + \sigma_t\varepsilon)$。
于是 $\lambda_t\varepsilon^\ast(\alpha_t z + \sigma_t\varepsilon, t) = -\lambda_t\tfrac{\sigma_t}{\alpha_t}\nabla_z\log p_t(\alpha_t z+\sigma_t\varepsilon)$。
对节点取平均或在 $(t, \varepsilon)$ 上积分与 $\nabla_z$ 交换，而 $-\lambda_t\varepsilon$ 项不依赖 $z$。$\square$

推论：

1. **标量能量与向量能量是同一个对象。** 推断最小化
   $$
   \mathcal E(z) \;=\; \Phi(z) + \tfrac12\lVert P(z - z_0)\rVert^2,
   $$
   而残差是它的梯度。$\Phi$ 是带噪边缘分布的负对数密度的加权*平均*：每个节点以权重 $\lambda\sigma_t^2/\alpha_t^2$ 贡献 $-\log p_t(\alpha_t z + \sigma_t\varepsilon_k)$。作为 $z$ 的函数，$p_t(\alpha_t z)$ 是在尺度 $\sigma_t/\alpha_t$ 上平滑过的数据密度；其在移位 $\sigma_t\varepsilon_k/\alpha_t$ 上的对数平均又平滑一次（§5）。$e^{-\Phi}$ 是这些密度的几何平均，比其中任何一个都平，且仅当 $\lambda = $ `density_lambda` 时才是密度尺度（[[implicit]] §5）。
2. **RED-Diff 并非 vault 从前所说的那种"有偏"。** 它的场不是它出发的那个正则项的梯度。它*是* $\Phi$——一个不同的、良定义的先验——的精确梯度。（[[RED-Diff as a Statistical Game]] §6 曾称之为"在其不动点处近似"；精确的陈述是"对一个平滑先验精确"。）该笔记 §4 的高斯校准是 $\Phi$ 为二次的特殊情形。
3. **对学习到的网络，这个场不必是梯度。** 此时 $\partial_z g$ 不对称，$\Phi$ 不存在，只有残差有意义。所以*向量*表述是基本的：它对每个网络都有定义，且恰在网络是真正的分数时退化为标量表述。

这个恒等式对高斯混合做了数值检查（其 $\varepsilon^\ast$ 有闭式，`analytic.jl`）：场与 $\nabla\Phi$ 符合到 $3\times10^{-12}$，Jacobi 阵对称到机器精度（测试套件，"the deterministic field is the gradient of a smoothed log-density"）。

## 4. 推断是一个近端点

取 $\mathcal E = \Phi + \tfrac12\lVert P(z - z_0)\rVert^2$，一个满足 $r_F$ 为零、$z_C = z_{0,C}$ 的根是问题

$$
\min_{z_C = z_{0,C}}\; \Phi(z) + \tfrac12 \lVert P(z - z_0)\rVert^2 ,
$$

的驻点，其极小点是 $\operatorname{prox}^{P^2}_{\Phi}(z_0)$ 限制在钳制上：**以 $P^2$ 为度量的、平滑对数先验的近端算子**。$\Phi$ 不凸，所以近端算子是集值的，根未必是极小点；稳定根（§5）是局部极小点，求解器返回其起点通向的那个。这把 [[The Diffusion Family]] 的口号（"反演是近端算子的统计博弈"）说精确了，并把它与 [[ProxDM and Proximal Alternatives]] 连接起来。ProxDM *学习*一个近端；这里近端由学习到的分数诱导。

## 5. 根、稳定根与关系

$\mathcal E$ 的极大点与鞍点处也有 $r(z) = 0$。这些点在零点集上，却不是可信的构型。想要的关系是**稳定**根的集合，

$$
R_\theta \;=\; \{ z : r_F(z) = 0,\ z_C = z_{0,C},\ \operatorname{sym}(\partial_{z_F} r_F) \succ 0 \},
$$

而 `implicit_infer` 同时报告 `converged` 与 `stable` 两个标志。当场是梯度时，稳定性是局部极小的二阶条件。

### 平滑尺度决定你得到什么关系

$\Phi$ 在尺度 $\sigma_t/\alpha_t$ 上平滑数据密度，所以恢复出的关系是**平滑密度的脊**，不是数据的支撑集。平滑多少取决于节点。

*无噪节点*（$\varepsilon = 0$，`noisefree_nodes`）求值 $-\log p_t(\alpha_t z)$，即平滑一次的密度。对半径 $R$ 的细圆环（宽度 $s$ 的混合分量），径向模一阶地向内移动到

$$
r^\star \;\approx\; R - \frac{s^2 + \sigma_t^2/\alpha_t^2}{2R}.
$$

*带噪节点*（`field_nodes`，默认）对移位取**对数**平均。到二阶

$$
\mathbb E_\varepsilon\bigl[-\log p_t(\alpha_t z + \sigma_t\varepsilon)\bigr] \;\approx\; -\log p_t(\alpha_t z) \;-\; \frac{\sigma_t^2}{2\alpha_t^2}\,\Delta_z \log p_t(\alpha_t z),
$$

这是同等大小的第二次平滑，对圆环给出

$$
r^\star \;\approx\; R - \frac{s^2 + 2\sigma_t^2/\alpha_t^2}{2R}.
$$

所以在同一水平上，带噪节点的偏置约为无噪节点的两倍。在单位圆上测量（$s = 0.05$，400 个分量，在 $x = 0$ 处推断 $y$，同一水平 2 000 对对偶（antithetic）采样，五个种子；`lib/VariationalDiffusion.jl/examples/ring_bias.jl`）：

| 水平 $t$ | $\sigma_t^2/\alpha_t^2$ | 无噪节点 | 第一个公式 | 带噪节点 | 第二个公式 |
|---|---|---|---|---|---|
| 0.03 | 0.0120 | 0.9927 | 0.9927 | 0.9863 ± 0.0005 | 0.9867 |
| 0.06 | 0.0427 | 0.9766 | 0.9774 | 0.9509 ± 0.0014 | 0.9560 |

节点少时第二项是 Laplace 算子的 Hutchinson 型估计：无偏，质量集中在节点张成的方向上，方差随 $n/K$ 增长；`field_nodes(…; orthogonal = true)` 降低该方差。

跨多个水平（带噪节点，本包的 `field_nodes`），在 $x = 0$ 处推断 $y$：

| 所用噪声水平 | 最大 $\sigma_t$ | 推断出的半径 |
|---|---|---|
| $t \le 0.01$ | 0.045 | 0.997 |
| $t \le 0.05$（本包默认） | 0.172 | 0.980 |
| $t \le 0.1$ | 0.322 | 0.924 |
| $t \le 0.2$ | 0.584 | 0.658 |
| $t \le 1$（RED-Diff 的训练范围） | 1.000 | **0.000** |

对默认水平，$\sigma_t^2/\alpha_t^2$ 的能量加权平均是 0.020，第二个公式给出 0.979。

**RED-Diff 自己的权重，即 $t\in[t_{\min},1]$ 上 $\lambda_t \propto \sigma_t/\alpha_t$，会把圆平滑到其密度峰值落在圆心**，于是关系缩成一个点。对隐式学习，*推断时*使用的噪声水平必须保持在关系的曲率尺度之下。那是一个设计参数（`field_nodes` 的 `levels`），是一个偏置–条件数的权衡：小 $\sigma_t$ 意味着偏置小，但场刚硬、病态（$\varepsilon^\ast$ 在数据附近以 $1/\sigma_t$ 的量级增长）。无噪节点在给定水平上（$\sigma_t^2/\alpha_t^2 \gg s^2$ 处）把偏置减半，但放弃了平滑场的平均。

在校准基准上（学习到的模型，非闭式；每水平一个节点的 `noisefree_nodes(n; levels)` 对照 16 个节点的 `field_nodes`，同样的水平；`lib/VariationalDiffusion.jl/examples/nodes_calibration.md`）无噪节点在圆上偏置更小（$t \le 0.05$ 时径向 −0.0085 对 −0.019；其中 89% 来自 $t \le 0.01$，那里的水平相对数据宽度很小，上述比值趋于 1），在全部九个关系与水平设定中召回相同或更多，且快 4 到 25 倍。在 $t \le 0.05$ 的两个同心圆上它们的偏置更大（−0.0135 对 −0.0104）：学习到的预测器不是本节假设的精确分数。它们是根查询的推荐节点。

## 6. 多值关系与分支

在圆上，硬输入 $x = 0.6$ 有两个稳定输出 $y \approx \pm 0.78$。推断返回其盆地包含起点的那个；先前 $y_0$ 处的小 $\rho_y$ 锚会偏置这个选择。在 $x = 1$ 附近两个分支合流：平滑把 [[Branches and the Discriminant]] 的判别轨迹变成只剩一个根的区域，从两侧出发都会落上去。在支撑集外（$x = 1.05$）推断仍以脊附近的点作答：[[README]] 的表为隐式学习器预言的"到簇的最近点"行为。

三条注意事项，均已观察到：
- 噪声样本少时，确定性场破坏 $y \mapsto -y$ 对称，于是合流后的根略偏离轴线。这是样本平均的伪影，节点越多越小。
- 在远离数据的平坦区域，场极小，下降可能停滞而不收敛。求解器报告这一点，而不是掩盖它。
- 穿过推断的训练（见 [[Backpropagation through Implicit Inference]] §7）只移动推断经过的分支。旧关系的其余部分作为别的分支存留。

## 7. 各个部件，及其推演所在

| 问题 | 笔记 |
|---|---|
| 推断*是什么*，它的全部签名 | [[Inference Signatures]] |
| 拉格朗日量、伴随与梯度，完整推演 | [[Backpropagation through Implicit Inference]] |
| 确定性极限，以及它为什么是 DEQ | [[Deterministic Relaxation]] |
| 统计博弈解读，以及缺什么 | [[The Implicit Diffusion Factor as a Statistical Game]] |

````tabs
tab: Julia
**Docs:** [VariationalDiffusion API](https://mathstruct.org/Lenticulum.jl/api/dev/packages/variationaldiffusion/)
```julia
using VariationalDiffusion, LuxCore, Random, LinearAlgebra
sched = VPSDE()
θ = range(0, 2π; length = 49)[1:48]
ring = NoisePredictor(GaussianMixtureEps(sched, vcat(cos.(θ)', sin.(θ)'); s = 0.05), sched)  # 圆的精确分数
ps, st = LuxCore.setup(Xoshiro(0), ring)
m = ImplicitDiffusion(ring, field_nodes(Xoshiro(1), 2; samples = 8))   # 水平 t ∈ [0.002, 0.05]
ρ = [Inf, 0.0]                              # x 硬输入，y 自由输出
up, _ = implicit_infer(m, [0.6, 0.5], ρ, ps, st)     # 从轴上方出发
dn, _ = implicit_infer(m, [0.6, -0.5], ρ, ps, st)    # 从轴下方出发
(up.z[2], dn.z[2])                          # ≈ (0.78, -0.78)：一个关系的两个分支
(up.converged, up.stable)                   # (true, true)
```
````
