---
title: 隐式扩散学习器
aliases:
  - zh/隐式扩散学习器
---

#definition #theorem #derivation #design

> **中文翻译。** 术语以英文原文为准，译文可能落后于原文。

> **[[ImplicitREDDiff]] 背后的完整推导。** 扩散模型将关系 $R_\theta \subseteq Z$ 定义为残差场的零点集。推断是在该场上求根，反向传播则取根的伴随。按 Tweedie 公式理解，RED-Diff 的 stop-gradient 场是某个势的**精确梯度**：该势是带噪边缘分布负对数密度的加权平均，在节点移位后的点处取值。因此，最初素描中的标量能量与多变量能量是同一个对象，推断也是一个近端步（proximal step）。该势比数据密度更平滑；节点带噪时会经历两次平滑（§5）。
>
> 实现于 `lib/VariationalDiffusion.jl/src/implicit.jl` 与 `analytic.jl`；见 [[implicit]]、[[analytic]]。

> 来源：本库原创（设计与分析）；基于 Song et al., *Score-Based Generative Modeling through Stochastic Differential Equations*, ICLR 2021, [arXiv:2011.13456](https://arxiv.org/abs/2011.13456)；Mardani, Song, Kautz & Vahdat, *A Variational Perspective on Solving Inverse Problems with Diffusion Models*, [arXiv:2305.04391](https://arxiv.org/abs/2305.04391), 命题 2；Efron, *Tweedie's Formula and Selection Bias*, JASA 2011；代码：`implicit.jl`、`analytic.jl`
>
> 文献：[[Bibliography#^song2021sde|Song et al. 2021]] · [[Bibliography#^mardani2024reddiff|Mardani et al. 2024]] · [[Bibliography#^efron2011tweedie|Efron 2011]]
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Least Fixed Point](https://mathstruct.org/CategoryTheory-ML-Wiki/Least-Fixed-Point) · [Bisimulation](https://mathstruct.org/CategoryTheory-ML-Wiki/Bisimulation)

## 1. 从函数到关系

显式学习拟合 $f_\theta : X \to Y$。隐式学习通过残差 $r_\theta : Z \to E$ 拟合关系 $R_\theta \subseteq Z = Z_1 \times \dots \times Z_n$：

$$
z \in R_\theta \quad:\Longleftrightarrow\quad r_\theta(z) = 0 .
$$

方向（哪些是输入、哪些是输出）不属于模型，而是在推断时选择；这正是同一个模型能够服务于每个条件分布的原因。对于扩散模型，残差来自分数（score），本节其余部分将推导这一点。

## 2. 极性是一个精度向量

将 $z \in \mathbb R^n$ 的坐标划分为输入 $X$、输出 $Y$ 和潜变量 $U$，配以对角选择矩阵 $P_x + P_y + P_u = \mathrm{Id}$（两两正交），并加权得到 $P = \rho_x P_x + \rho_y P_y + \rho_u P_u$。在代码中，这是一个**精度向量** $\rho \in [0, \infty]^n$，也是 `precision_vector(f, polarity)` 对 [[The Diffusion Factor|DiffusionFactor]] 的返回值：

| $\rho_i$ | 坐标 $i$ 是 | 约束 |
|---|---|---|
| $\infty$ | **硬**输入 | $z_i = z_{0,i}$，由投影施加 |
| 大而有限 | **软**输入（带噪证据） | 惩罚 $\tfrac12\rho_i^2(z_i - z_{0,i})^2$ |
| 较小且 $> 0$ | **锚定**在先前值上的输出 | 拉向 $z_{0,i}$ 的近端项 |
| $0$ | 自由输出或潜变量 | 无 |

对最初素描的两点修正：
- 典型的大小顺序为 $\rho_x \gg \rho_u \geq \rho_y \approx 0$，而不是反过来：输入被固定得最紧。
- *非零*的 $\rho_y$ 并不是累赘。它把输出锚定在先前值 $y_0$ 上，正是这一锚定使推断能够**热启动并选择分支**（§6）。

记 $F = \{i : \rho_i < \infty\}$ 为自由坐标集，$C$ 为钳制坐标集。

## 3. 残差，以及使它成为梯度的定理

RED-Diff 的正则项梯度（Mardani 等，命题 2）在权重为 $\lambda_t = \lambda\sigma_t/\alpha_t$ 时为

$$
g_\theta(z) \;=\; \mathbb E_{t,\varepsilon}\bigl[\lambda_t\,(\varepsilon_\theta(\alpha_t z + \sigma_t\varepsilon, t) - \varepsilon)\bigr],
$$

即省略网络 Jacobi 矩阵（“stop-gradient”）后，分数匹配项的梯度。加上极性项，就得到自由坐标上的**残差**：

$$
r(z) \;=\; g_\theta(z) + \rho^2 \odot (z - z_0), \qquad r_F(z) = 0,\quad z_C = z_{0,C}.
$$

这是 [[ImplicitREDDiff]] 中“多变量能量”的正确形式。与素描相比，数据项以 $\rho^2$ 而非 $\rho$ 进入，因为它是 $\tfrac12\lVert P(z_0 - z)\rVert^2$ 的*梯度*；重参数化中的因子 $\alpha_t$ 被吸收到 $\lambda_t$ 中；残差也不在期望内部平方。

> **定理（stop-gradient 场是保守的）。** 若 $\varepsilon_\theta = \varepsilon^\ast$ 是最优噪声预测器，且相应期望有限，并可在积分号下求导（节点有限时总是如此；见下文），则
> $$
> g(z) \;=\; \nabla_z\,\Phi(z), \qquad \Phi(z) \;=\; -\,\mathbb E_{t,\varepsilon}\Bigl[\lambda_t\tfrac{\sigma_t}{\alpha_t}\,\log p_t(\alpha_t z + \sigma_t\varepsilon)\Bigr],
> $$
> 且对任何固定的噪声节点集，同一恒等式逐节点成立，至多差一个常向量 $-\sum_k w_k\lambda_{t_k}\varepsilon_k$（一个线性函数的梯度）。

*证明。* 对高斯扰动核应用 Tweedie 公式可得
$\varepsilon^\ast(x, t) = \mathbb E[\varepsilon \mid x_t = x] = -\sigma_t\nabla_x\log p_t(x)$。固定 $\varepsilon$ 时，链式法则给出
$\nabla_z \log p_t(\alpha_t z + \sigma_t\varepsilon) = \alpha_t \nabla\log p_t(\alpha_t z + \sigma_t\varepsilon)$。于是 $\lambda_t\varepsilon^\ast(\alpha_t z + \sigma_t\varepsilon, t) = -\lambda_t\tfrac{\sigma_t}{\alpha_t}\nabla_z\log p_t(\alpha_t z+\sigma_t\varepsilon)$。对节点取平均，或在 $(t, \varepsilon)$ 上积分，都可以与 $\nabla_z$ 交换，而 $-\lambda_t\varepsilon$ 项不依赖 $z$。$\square$

推论：

1. **标量能量与向量能量是同一个对象。** 推断通过最小化
   $$
   \mathcal E(z) \;=\; \Phi(z) + \tfrac12\lVert P(z - z_0)\rVert^2,
   $$
   残差就是它的梯度。$\Phi$ 是带噪边缘分布负对数密度的加权*平均*：每个节点以权重 $\lambda\sigma_t^2/\alpha_t^2$ 贡献 $-\log p_t(\alpha_t z + \sigma_t\varepsilon_k)$。就 $z$ 而言，$p_t(\alpha_t z)$ 是数据密度在尺度 $\sigma_t/\alpha_t$ 上的平滑；再对移位 $\sigma_t\varepsilon_k/\alpha_t$ 取对数平均，会再平滑一次（§5）。$e^{-\Phi}$ 是这些密度的几何平均，比其中任何一个都更平坦，并且只有在 $\lambda = $ `density_lambda` 时才具有密度尺度（[[implicit]] §5）。
2. **RED-Diff 并非 vault 从前所说的那种"有偏"。** 它的场不是出发时那个正则项的梯度；它*是* $\Phi$（一个不同且良定义的先验）的精确梯度。（[[RED-Diff as a Statistical Game]] §6 曾称之为"在其不动点处近似"；精确的陈述是"对一个平滑先验精确"。）该笔记 §4 的高斯校准对应 $\Phi$ 为二次函数的特殊情形。
3. **对于学习到的网络，这个场不一定是梯度。** 此时 $\partial_z g$ 不对称，$\Phi$ 不存在，只有残差有意义。因此，*向量*表述是基本形式：它对每个网络都有定义，并且恰好当网络是真正的分数时退化为标量形式。

这个恒等式已对高斯混合作数值检查（其 $\varepsilon^\ast$ 有闭式，`analytic.jl`）：场与 $\nabla\Phi$ 一致到 $3\times10^{-12}$，Jacobi 矩阵对称到机器精度（测试套件，"the deterministic field is the gradient of a smoothed log-density"）。

## 4. 推断是一个近端点

取 $\mathcal E = \Phi + \tfrac12\lVert P(z - z_0)\rVert^2$，一个满足 $r_F$ 为零且 $z_C = z_{0,C}$ 的根是问题

$$
\min_{z_C = z_{0,C}}\; \Phi(z) + \tfrac12 \lVert P(z - z_0)\rVert^2 ,
$$

的驻点；其极小点是 $\operatorname{prox}^{P^2}_{\Phi}(z_0)$ 限制在钳制上：**以 $P^2$ 为度量的平滑对数先验的近端算子**。$\Phi$ 通常并不凸，因此近端算子可能是集值的，根也不一定是极小点；稳定根（§5）是严格局部极小点，求解器返回其起点所通向的那个。这使 [[The Diffusion Family]] 的口号（“反演是近端算子的统计博弈”）变得精确，并与 [[ProxDM and Proximal Alternatives]] 连接起来。ProxDM *学习*一个近端；这里的近端则由学习到的分数诱导。

## 5. 根、稳定根与关系

$\mathcal E$ 的极大点与鞍点处也有 $r(z) = 0$。这些点位于零点集上，却不是合理的构型。想要的关系是**稳定**根的集合，

$$
R_\theta \;=\; \{ z : r_F(z) = 0,\ z_C = z_{0,C},\ \operatorname{sym}(\partial_{z_F} r_F) \succ 0 \},
$$

而 `implicit_infer` 同时报告 `converged` 和 `stable` 两个标志。当场是梯度时，稳定性是局部极小的二阶条件。

### 平滑尺度决定你得到什么关系

$\Phi$ 在尺度 $\sigma_t/\alpha_t$ 上平滑数据密度，因此恢复出的关系是**平滑密度的脊**，而不是数据的支撑集。平滑程度取决于节点。

*无噪节点*（$\varepsilon = 0$，`noisefree_nodes`）计算 $-\log p_t(\alpha_t z)$，即平滑一次后的密度。对于半径为 $R$ 的细圆环（混合分量的宽度为 $s$），径向模一阶近似向内移动到

$$
r^\star \;\approx\; R - \frac{s^2 + \sigma_t^2/\alpha_t^2}{2R}.
$$

*带噪节点*（`field_nodes`，默认）对移位后的**对数**取平均。展开到二阶

$$
\mathbb E_\varepsilon\bigl[-\log p_t(\alpha_t z + \sigma_t\varepsilon)\bigr] \;\approx\; -\log p_t(\alpha_t z) \;-\; \frac{\sigma_t^2}{2\alpha_t^2}\,\Delta_z \log p_t(\alpha_t z),
$$

这相当于大小相同的第二次平滑；对圆环而言

$$
r^\star \;\approx\; R - \frac{s^2 + 2\sigma_t^2/\alpha_t^2}{2R}.
$$

因此，在同一水平上，带噪节点的偏置约为无噪节点的两倍。在单位圆上测量得到（$s = 0.05$，400 个分量，在 $x = 0$ 处推断 $y$，同一水平 2 000 对对偶（antithetic）采样，五个种子；`lib/VariationalDiffusion.jl/examples/ring_bias.jl`）：

| 水平 $t$ | $\sigma_t^2/\alpha_t^2$ | 无噪节点 | 第一个公式 | 带噪节点 | 第二个公式 |
|---|---|---|---|---|---|
| 0.03 | 0.0120 | 0.9927 | 0.9927 | 0.9863 ± 0.0005 | 0.9867 |
| 0.06 | 0.0427 | 0.9766 | 0.9774 | 0.9509 ± 0.0014 | 0.9560 |

节点较少时，第二项是 Laplace 算子的 Hutchinson 型估计：它无偏，质量集中在节点张成的方向上，方差随 $n/K$ 增长；`field_nodes(…; orthogonal = true)` 会降低该方差。

跨多个水平（使用带噪节点，即本包的 `field_nodes`），在 $x = 0$ 处推断 $y$：

| 所用噪声水平 | 最大 $\sigma_t$ | 推断出的半径 |
|---|---|---|
| $t \le 0.01$ | 0.045 | 0.997 |
| $t \le 0.05$（本包默认） | 0.172 | 0.980 |
| $t \le 0.1$ | 0.322 | 0.924 |
| $t \le 0.2$ | 0.584 | 0.658 |
| $t \le 1$（RED-Diff 的训练范围） | 1.000 | **0.000** |

对默认水平，$\sigma_t^2/\alpha_t^2$ 的能量加权平均是 0.020，第二个公式给出 0.979。

**RED-Diff 自身的权重，即在 $t\in[t_{\min},1]$ 上取 $\lambda_t \propto \sigma_t/\alpha_t$，会把圆平滑到密度峰值落在圆心**，于是关系缩成一个点。对于隐式学习，*推断时*使用的噪声水平必须低于关系的曲率尺度。这是一个设计参数（`field_nodes` 的 `levels`），需要在偏置和条件数之间权衡：较小的 $\sigma_t$ 意味着较小的偏置，但场会变得僵硬、病态（$\varepsilon^\ast$ 在数据附近按 $1/\sigma_t$ 的量级增长）。无噪节点在给定水平上（$\sigma_t^2/\alpha_t^2 \gg s^2$ 处）会把偏置减半，但会放弃对平滑场取平均。

在校准基准上（学习到的模型，非闭式；每水平一个节点的 `noisefree_nodes(n; levels)` 对照 16 个节点的 `field_nodes`，使用相同的水平；`lib/VariationalDiffusion.jl/examples/nodes_calibration.md`），无噪节点在圆上的偏置更小（$t \le 0.05$ 时径向为 −0.0085 对 −0.019；其中 89% 对应 $t \le 0.01$ 时的二者之比，那里的水平相对数据宽度很小，上述比值趋于 1），在全部九种关系与水平组合中召回率相同或更高，且速度是有噪节点的 4 到 25 倍。在 $t \le 0.05$ 的两个同心圆上，无噪节点的偏置更大（−0.0135 对 −0.0104）：学习到的预测器并不是本节假设的精确分数。因此推荐将无噪节点用于根查询。

## 6. 多值关系与分支

在圆上，硬输入 $x = 0.6$ 有两个稳定输出 $y \approx \pm 0.78$。推断返回其吸引域包含起点的那个输出；先前值 $y_0$ 上的较小 $\rho_y$ 锚会使这一选择产生偏差。在 $x = 1$ 附近，两个分支合流：平滑把 [[Branches and the Discriminant]] 的判别轨迹变成只剩一个根的区域，从任一侧出发都会落到该根上。在支撑集外（$x = 1.05$），推断仍返回脊附近的点：[[README]] 中的表预言了隐式学习器的“到簇的最近点”行为。

三条注意事项，均已观察到：
- 噪声样本较少时，确定性场会破坏 $y \mapsto -y$ 对称，因此合流后的根会略微偏离轴线。这是样本平均造成的伪影，节点越多，伪影越小。
- 在远离数据的平坦区域，场的值极小，下降可能停滞而不收敛。求解器会报告这一点，而不是掩盖它。
- 穿过推断的训练（见 [[Backpropagation through Implicit Inference]] §7）只会移动推断访问过的分支；旧关系的其余部分会作为其他分支保留下来。

## 7. 各个部件，及其推演所在

| 问题 | 笔记 |
|---|---|
| 推断*是什么*，以及它的全部签名 | [[Inference Signatures]] |
| 拉格朗日量、伴随与梯度，完整推演 | [[Backpropagation through Implicit Inference]] |
| 确定性极限，以及它为什么是 DEQ | [[Deterministic Relaxation]] |
| 统计博弈式的解读，以及缺少什么 | [[The Implicit Diffusion Factor as a Statistical Game]] |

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
