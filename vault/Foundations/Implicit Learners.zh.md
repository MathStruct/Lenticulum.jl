---
title: 隐式学习器
aliases:
  - zh/隐式学习器
---

#definition #overview

> **中文翻译。** 术语以英文原文为准，译文可能落后于原文。

> 神经网络学习一个**函数**并沿一个方向运行。**隐式学习器**学习一个**关系**——一个可行构型的集合——并在查询时决定哪些变量是输入、哪些是输出。推断是求根（如同在深度平衡模型中），训练经隐函数定理对其求微分，而关系由三个模型族提供：代数族、平衡族、扩散族。

> Sources: original to this vault（本库原创，设计与分析）; LeCun et al., *A Tutorial on Energy-Based Learning*, 2006; Bai, Kolter & Koltun, *Deep Equilibrium Models*, NeurIPS 2019; Mardani et al., *A Variational Perspective on Solving Inverse Problems with Diffusion Models*, ICLR 2024; St Clere Smithe & Perin, *AutoBayes*, [arXiv:2503.18608](https://arxiv.org/abs/2503.18608)（仅 §6）; full entries in [[Bibliography]]
>
> Bibliography: [[Bibliography#^lecun2006tutorial|LeCun et al. 2006]] · [[Bibliography#^bai2019deq|Bai et al. 2019]] · [[Bibliography#^mardani2024reddiff|Mardani et al. 2024]] · [[Bibliography#^stclere2025autobayes|St Clere Smithe & Perin 2025]]
>
> Theory (CT-ML wiki, for §6): [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model)

## 1. 论断：函数对关系

回归模型学习 $f_\theta : X \to Y$。反过来问它"哪个 $x$ 给出这个 $y$？"，它答不上来；问它一个有两个正确答案的问题，最小二乘会返回两者的平均。许多问题不是函数：

- **逆运动学**：一个手部位置，两个手臂姿态（肘上抬与肘下垂）；
- **物理定律**：$pV = nRT$ 由另外两个量决定任何一个量；
- **缺失数据**：缺哪几列，哪几列就是输出，而每行都不同。

隐式学习器对所有变量建模**联合空间**，

$$
Z = X \times Y \times U, \qquad z = (x, y, u),
$$

并学习一个**残差** $r_\theta : Z \to \mathbb{R}^m$，其零点即可行构型：

$$
R_\theta = \{\, z \in Z : r_\theta(z) = 0 \,\}.
$$

$r_\theta$ 里没有任何东西说明哪个坐标是输入。**查询**才说明：它钳制一些坐标（输入 $X$），放开另一些（输出 $Y$），还可以有被推断但不被报告的潜坐标（$U$）。记号在 [[Channels and Polarity]] §"Notation" 中全库统一。

![作为关系的圆上点扩散模型：其场（左）与由一个模型回答的三个查询（右）](https://raw.githubusercontent.com/MathStruct/Lenticulum.jl/master/docs/src/assets/readme_circle.png)

圆是最小的例子：$Z = \mathbb{R}^2$，一个模型，而问题有"给定 $x = 0.6$，求 $y$"（两个答案）、"给定 $y = 0.6$，求 $x$"（同一个模型反着用）与"给定 $x = 1.05$"（刚好在圆外）。文档的[教程](https://mathstruct.org/Lenticulum.jl/api/dev/tutorials/01_circle/)先构建这幅图，再构建训练出的网络，然后是机械臂。

## 2. 推断与训练

**推断是求根。** 给定被钳制的输入，对自由坐标解 $r_\theta(z) = 0$，例如从某个猜测出发用牛顿法。关系有几个分支时，起点选定其一。查询没有精确答案时（关系外的一点），改为最小化能量 $\tfrac12\lVert r_\theta(z)\rVert^2$：**能量最小化是求根的总量版本**，它返回最近的可行点。这就是 LeCun 等人的基于能量的学习（[[Energy-Based Learning]]）：一个能量、一个 argmin，没有归一化。

**训练对推断求微分。** 答案 $z^\star(\theta)$ 由 $r_\theta(z^\star) = 0$ 隐式定义，所以它的导数来自隐函数定理：在解处做一次带 Jacobi 阵的线性求解，不展开求解器迭代，内存恒定。这正是深度平衡模型的训练方式（[[Backpropagation by the Implicit Function Theorem]]）。

有两件事让关系比函数更难训练。平凡残差 $r_\theta \equiv 0$ 拟合任何数据集，所以模型类或损失必须排除它；而穿过推断的任务损失只塑造推断所经过的分支。各族对此的处理不同。

## 3. 三个族

| 族 | 残差来自 | 推断 | 反向传播 | 适用场景 |
|---|---|---|---|---|
| **代数** | 多项式；其零点集是代数簇 | 牛顿法、同伦延拓、Gröbner 基 | 隐函数定理 | 低维、精确结构 |
| **平衡** | 学习到的层 $g_\theta$；DEQ 与神经 ODE | 不动点迭代、ODE 求解 | 隐函数定理；伴随 ODE | 需要收敛保证 |
| **扩散** | 扩散模型的去噪场 | 钳制输入下的求根；RED-Diff、ProxDM | 穿过求解的隐函数定理 | 几到多个坐标；小网络 |

三者都接入同一个因子接口，所以因子图可以混用它们。

### 代数族

$r_\theta$ 是多项式向量，$R_\theta$ 是它们的零点集。拟合是线性代数（零空间问题），万能逼近是 Nash–Tognoli 定理：紧光滑流形可由实代数簇逼近——Weierstraß 的隐式对应物。（扩散族的对应物是一条关于"答案"的定理：[[Universal Approximation for Implicit Diffusion Learners]]。）隐函数定理恰在分支点——判别式——处失效。完整推演见 [[Algebraic Implicit Learners]] 及其索引的各笔记。

### 平衡族

深度平衡模型的层 $g_\theta$ 定义 $r_\theta(x, u) = u - g_\theta(u, x)$，隐状态即潜变量 $u$；推断解出不动点 $u^\star$。导数是 $\partial u^\star/\partial\theta = (I - \partial_u g)^{-1}\partial_\theta g$，一次线性求解。要紧的警告：*仅当迭代收敛时这才奏效，而无约束的 DEQ 未必收敛。*补救是架构上的（压缩或单调层），或带阻尼的正则化求解。见 [[DEQ as a Relation]] 与 [[The Equilibrium Family]]。

### 扩散族

在 $Z$ 的样本上训练的扩散模型定义一个向量场
$g_\theta(z) = \sum_k w_k\lambda_k\bigl(\varepsilon_\theta(\alpha_k z + \sigma_k\varepsilon_k, t_k) - \varepsilon_k\bigr)$，即其去噪残差在固定噪声水平与抽样上的平均。对理想模型，它是平滑后的负对数密度的梯度，所以其稳定零点是数据分布的脊：学习到的关系。查询加上逐坐标精度 $\rho$ 的钳制（∞ = 输入，0 = 输出，之间 = 软证据）：

$$
r(z) = g_\theta(z) + \rho^2 \odot (z - z_0) = 0 .
$$

这是 RED-Diff 目标函数（Mardani 等）的确定性形式。该模型是单一关系的少数几个坐标上的扩散模型，所以小网络就够。完整叙述是 [[Implicit Diffusion Learners]]，反向传播是 [[Backpropagation through Implicit Inference]]，代码在 `lib/VariationalDiffusion.jl`。

## 4. 代价

| | 显式（函数） | 隐式（关系） |
|---|---|---|
| 推断 | 一次前向传播 | 一次求根：牛顿、不动点或退火 |
| 接线 | 有向无环图 | 任意图；没有拓扑序 |
| 方向 | 建模时固定 | 每次查询选择（[[Channels and Polarity]]） |
| 答案 | 一个 | 可能有多个，或没有（此时是最近的点） |

第二行是 `Mycelium.jl` 存在的原因：没有拓扑序，"运行网络"就变成"传递消息直到它们一致"。第三行是因子不是 Lux 层的原因。仍然开放的问题收集在 [[Open Problems in Implicit Diffusion Learning]] 与 [[Open Problems in Algebraic Implicit Learning]]。

## 5. 不要与隐式生成模型混淆

`lib/AdversarialFactors.jl` 加入的是隐式**生成**模型（GAN）。它们的"隐式"是另一种意义：缺失的是*密度*，不是方向，而且它们的因子单向运行。"隐式"一词指三件独立的性质；见 [[Three Senses of Implicit]]。

## 6. 给来自范畴论的读者（可选）

vault 的其余部分把每个因子读作 AutoBayes（St Clere Smithe & Perin）意义上的**统计博弈**：一个带反演、能量与熵的生成模型，在选定查询方向后成为贝叶斯透镜。对隐式学习器：

- **前向核**不是直接给出的，只是在选定一个 [[Channels and Polarity|极性]] 之后作为 $r_\theta = 0$ 的解集给出；
- **反演**是求解器；
- **能量**是残差，$\mathbf l = r_\theta$，以 $\tfrac12\lVert\cdot\rVert^2$ 为标量化（[[Scalar and Multivariate Energy]]）；
- 对扩散族，分数匹配项是**先验博弈的能量**，熵槽放反演输出的熵；vault 最初把分数项读作熵，后来在 [[The Implicit Diffusion Factor as a Statistical Game]] §2 中修正。

三个族于是都是同一个统计博弈配不同的反演——这正是让它们在一个接口后可互换的原因。见 [[Factors are Parameterized Statistical Games]] 与 [[Inversions and Bayesian Lenses]]。

Related: [[Implicit Diffusion Learners]], [[Algebraic Implicit Learners]], [[DEQ as a Relation]],
[[The Table Revisited]], [[Depth in Implicit Learning]], [[Channels and Polarity]],
[[Scalar and Multivariate Energy]], [[Energy-Based Learning]], [[Three Senses of Implicit]],
[[Implicit Generative Models]], [[Factors are Parameterized Statistical Games]]
