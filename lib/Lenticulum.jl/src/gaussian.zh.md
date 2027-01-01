#implementation

> `GaussianFactor` 与 `GaussianPrior`：线性 Gaussian 条件
> $p(y \mid x) = \mathcal{N}(y;\, Ax + b,\, Q)$ 与 AutoBayes 评注 24 的先验因
> 子 $\pi : 1 \multimap X$。整个统计博弈与 Bethe 自由能接口的参考 oracle。

> 来源：代码：`gaussian.jl`、`beliefs.jl`、`constraint.jl`；St Clere Smithe & Perin, *AutoBayes*, arXiv:2503.18608, 2025；Yedidia, Freeman & Weiss, *Constructing Free-Energy Approximations and Generalized Belief Propagation Algorithms*, IEEE Trans. IT 2005
>
> 文献：[[Bibliography#^stclere2025autobayes|St Clere Smithe & Perin 2025]] · [[Bibliography#^yedidia2005bethe|Yedidia et al. 2005]]
>
> 理论：[[Factors are Parameterized Statistical Games]] · [[Scalar and Multivariate Energy]] · [[Bethe Free Energy]] · [[Messages are Inversions]]

## 图自由能的边方向

`GaussianFactor` 与 `GaussianPrior` 声明 `Mycelium.uses_cavity == true`：其局
部自由能由进入消息形成联合/后验 Gaussian 信念。图自由能求值以
`ArgumentError` 拒绝附着的 `Emitting()` 边；若该通道还须发消息、用
`Bidirectional()`。允许边上缺失的消息保持其现有局部行为。见
[[free_energy]] 与
[[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 1. 作为参考 oracle 的角色

`GaussianFactor` 是仓库中第一个无近似地实现完整 `LenticulumCore` 与
`Mycelium` 接口的因子：

1. **开模型**：`LinearGaussianModel(factor, polarity)`、
   $\llbracket c \rrbracket \cong 1$。
2. **精确 Bayesian 求逆**：`ExactInversion()`、其中 `likelihood_message`
   算无腔似然消息 $\mu_{c \to t}$、`invert` 返回后验
   $c^\dagger_\pi(y) = \pi \odot \mu_{c \to t}$。
3. **双向极性**：`(x = Observed(), y = Unobserved())`（正向前推）与
   `(x = Unobserved(), y = Observed())`（反向似然）都支持。
4. **对偶能量空间**：
   - `pointwise_energyspace(f)` 是带
     `pointwise_scalarisation(f) = SquaredNorm(Q⁻¹)` 的
     `EuclideanEnergySpace(nout)`、作用于残差向量 $r = y - Ax - b$。
   - `energyspace(f)` 是
     `GradedEnergySpace((fit, complexity, negentropy))`、每个分量上线性
     的 `IdentityScalarisation()`。

## 2. 严格与宽松复合及 Jensen 间隙

在因子信念
$b_c(x, y) \propto \mathcal{N}(y;\, Ax+b,\, Q)\,\mu_{x\to c}(x)\,\mu_{y\to c}(y)$
下、`residual_statistics(f, msgs, ps)` 返回平均残差 $\bar{r}$、残差协方差
$\operatorname{Cov}(r)$、及因子信念熵 $H(b_c)$。

期望二次拟合项分成两块：

$$
\underbrace{\mathbb{E}_{b_c}\bigl[\tfrac{1}{2} r^\top Q^{-1} r\bigr]}_{\text{exact (`fit` summand)}}
\;=\;
\underbrace{\tfrac{1}{2} \bar{r}^\top Q^{-1} \bar{r}}_{\text{pointwise at mean}}
\;+\;
\underbrace{\tfrac{1}{2} \operatorname{tr}\bigl(Q^{-1} \operatorname{Cov}(r)\bigr)}_{\text{Jensen gap}}
$$

把迹项放进 `GradedEnergy` 的 `fit` 分量并用线性
`IdentityScalarisation`、`GaussianFactor` 使复合严格、同时仍经
`pointwise_energyspace` 与 `pointwise_scalarisation` 暴露逐点残差几何。

## 3. 选择性协方差学习（LP-005、2026-10-26）

`GaussianFactor(...; learn_noise=true)`（也是 `:full`）加 `ps.noise`、带
精度 Cholesky 的 `log_diagonal` 与打包的严格 `lower` 项：
$Q^{-1}=LL^\top$、下限前 $\log\det Q=-2\sum_i\log L_{ii}$。
`learn_noise=:diagonal` 只存 `noise.log_precision`、对角精度的对数；
`learn_noise=:isotropic` 全维一个项（L8、[[m_steps]]）。`noise` 提供初始协
方差、在设置时精确重构；对角模式下带非对角项的完整协方差被拒绝。
`GaussianPrior(:x, μ, Σ; learn_noise=...)` 对 `Σ` 用同一选项、保持 `μ` 固
定。`noise_covariance(f, ps)` 读当前协方差；结构体字段仍是初始值。默认参数
与固定噪声计算保持其契约。

`GaussianFactor.energy` 仍是残差。其默认逐点标量化依赖参数并局部化到当前
精度的 `SquaredNorm`。`scalar_energy` 仍略去归一化因子。**用自由能训练噪
声**：单独的 fit 随协方差增长而下降、所以不是有效的噪声似然目标。
`local_free_energy` 与 `free_energy` 把 $\tfrac12\log\det(2\pi Q)$ 放进
`complexity`。`GaussianPrior.energy` 已含其归一化因子、对固定与学得协方差
都继续如此。噪声超先验只进自由能。这保持
[[L-ADR-0003 Pointwise energy and free energy are separate levels]]。

无噪声先验时、`eigenvalue_floor`（默认 `1e-6`）在其倒数处截精度特征值、
等价于给协方差特征值下限。对角模式截对数精度。初始协方差必须满足下限。
下限是硬的、有折点：饱和特征值导数为零、优化可能卡在那里。完整精度上的
Wishart 先验（`WishartPrecisionPrior(df, scale)`）或对角方差上的独立对数
正态先验（`LogNormalVariancePrior(logmean, logstd)`）替代下限。它们的归
一化负对数密度进 `complexity`。密度坐标、数据集重数、公式与 AD 规则见
[[noise]]。

## 4. `likelihood_message` 与 `invert`

信念传播中、因子到变量的消息必须是**似然**（排除目标变量的进入先验
$\pi$）、而 AutoBayes 定义 10 把透镜求逆 $c^\dagger_\pi(y)$ 定义为**后验**
（含 $\pi$）。`GaussianFactor` 对似然 $\mu_{c\to t}$ 实现
`LenticulumCore.likelihood_message`、并把 `LenticulumCore.invert` 定义为
`Mycelium.combine(π, μ_{c→t})`、干净地满足两个契约。

## 5. 它做不到什么

- **无精度形式（`Q = 0`）的确定性极限。**`Q` 必须严格正定；无线性等式约
  束需要非零正则化 `Q = εI`（见 [[constraint]] 中的
  `LinearConstraintFactor`）。
- **先验均值固定。**协方差学习不把 `GaussianPrior.μ` 变成参数。
- **AD 覆盖。**ForwardDiff 与 Zygote 在 CPU 上测试过、且固定信念下自由能
  的参数梯度在设备数组上测试过（`free_energy_gradient`、
  `test/device_gradients.jl`、Q53）；设备上的消息重放与高阶 AD 未建立。
  拒绝设备有限差分。

## 6. 实现困难

- **非正常反向消息。**$A$ 行少于列（$n_{\text{out}} < n_{\text{in}}$）或秩
  亏时、反向精度 $A^\top (Q + S_y)^{-1} A$ 正半定但奇异。消息被声明非正
  常（`GaussianBelief(η, Λ, true)`、`_rank_deficient`）：留给舍入、这种
  精度的 Cholesky 分解有时成功、接收方于是用 $1/\varepsilon$ 阶的协方差
  计算。收到部分平坦消息的因子不把它转换成矩；见下面 "Improper
  inputs"。
- **`residual_statistics` 中被钳通道（`DiracBelief`）。**`DiracBelief` 有
  无穷精度、不能转换成典范参数 `(η, Λ)`。`residual_statistics` 所以显式
  在 `(xd, yd)` 的四个组合上分支、被钳通道被替换进仿射偏移而非加进联合
  精度矩阵。

## 7. 博弈级熵与源透镜

`entropy` 返回能量空间的一个元素
`GradedEnergy((fit = 0, complexity = 0, negentropy = H))`；`free_energy` 减
去它、于是其 `negentropy = -H`。约束、非线性与似然因子遵循同一约定。
`GaussianPrior` 也是源透镜（`assemble`）：其 `likelihood_message` 是源
Gaussian、`invert` 把它与腔组合、其逐点能量是分级负对数密度（二次拟合；
Gaussian 归一化因子作 `complexity`）。两者由 `check_factor_conformance`
检查（`lib/LenticulumCore.jl/test/support/factor_conformance.jl`）。

相关：[[constraint]]、[[nonlinear]]、[[likelihood]]、[[beliefs]]

## 可选参数 AD（LP-002、2026-10-26）

固定噪声下、`energy_jacobian(...; wrt=:ps, ad)` 与 `energy_gradient` 对残
差及其固定精度范数求导。固定噪声的 Dirac 端点信念下、`free_energy_gradient`
有同一参数导数：归一化因子是常数且熵为零。学噪声下两个梯度差归一化因子
与可选超先验、在 `test/learnable_noise.jl` 中对照有限差分检查。
ImplicitLayers AD 测试用 ForwardDiff 与 Zygote 对照 `-(x' ⊗ I)`、`-I` 与
精度加权残差梯度检查这些事实。顶层套件也检查其有限差分参考。固定 `Q` 精
度由 `inv(Symmetric(Q))` 形成、避免 Zygote 下改变原位的 Cholesky 逆路
径。`test/learnable_noise.jl` 另外覆盖 Dirac/Gaussian 端点全部四种组合的
学得协方差局部自由能、及 `GaussianPrior` 上的 Gaussian 进入信念。学习路
径用矩阵逆与矩阵对数行列式做后验统计、避免 Zygote 中改变原位的 Cholesky
逆与不支持的对称分解路径。求逆导数未建立。

## LP-011 实现（2026-10-27）

功能调度消息用矩阵逆而非改变原位的 Cholesky 逆；普通消息传递保持其算
术。联合块精度组装现在拼接提升的数值块、允许 ForwardDiff/Zygote 下活动
的 Gaussian 腔精度。梯度测试比较完整有限树重放到闭式边际似然导数、并分开
推导旧的固定腔局部后验导数；后者不是真正的 EM M 步。（自 LP-020 起对角
默认改为保持因子信念固定、那才是真的。）

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、代价与不支持的组合在
[[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。

## LP-002 批 B 重放上下文（2026-10-27）

私有梯度消息钩子现在把选定的 AD 后端作为第一个参数接收。
GaussianFactor、GaussianPrior 与 GaussianComposite 保持其现有功能消息
公式并转发该常量上下文。第一次完整顶层运行发现、留下旧签名会绕过这些方
法并把普通 Cholesky 逆消息在 Zygote 下追踪进 LAPACK。更新全部三个特化恢
复既定的矩阵逆重放路径而不改变普通推断算术。`test/gradient_couplings.jl`
对照闭式检查 Gaussian 边际似然梯度并练习塌缩复合；未加稠密 Gaussian 设备
分解。

## 混合输入（2026-10-31）

输入是 Gaussians 的 `MixtureBelief` 的消息曾以 `MethodError` 失败：
`_moments` 对它没有方法。现在混合在 Gaussian 公式运行前**塌缩到其总均值
与协方差**（`moment_match`）。这覆盖 `GaussianFactor`、
`LinearConstraintFactor` 与线性化因子、因为它们都经 `_moments` 读输入。这
是假设密度滤波、不是精确消息传递。带 $K$ 分量输入的线性因子的精确消息本
身是 $K$ 分量混合、多个混合输入时数目相乘。塌缩消息只对塌缩输入精确。近
似花多少在实验 E6 中量
（[[Composing Stochastic Factors]]；分支 `experiment-qm` 上的
[`examples/factorial_inference.md`](https://github.com/MathStruct/Lenticulum.jl/blob/experiment-qm/examples/factorial_inference.md)）。第一次使用是切换因
子（二元结果）喂和节点、那里精确消息会有 $2^{L-1}$ 个分量。

## 因子信念保持固定（LP-020、2026-11-01）

图参数导数在因子信念而非进入消息保持固定时对每个因子的自由能求导。那是
信念传播不动点处 Bethe 自由能的包络梯度（[[free_energy]]、"Fixed
beliefs, not fixed messages"；[[LP-020 The fixed-message parameter
gradient is not the free-energy gradient]]）。Mycelium 要两个方法、
`factor_belief` 与 `belief_free_energy`。本文件为 `GaussianFactor` 与
`GaussianPrior` 实现它们。`constraint.jl`、`switching.jl` 与
`composition.jl` 为其因子加上。

**一个构造覆盖全部。**这些因子各有权 $W$（$Q^{-1}$、或先验的精度）的仿
射残差 $r = \sum_i R_i x_i + r_0$：

| factor | blocks $R_i$ | $r_0$ |
|---|---|---|
| `GaussianFactor` | $R_x = -A$、$R_y = I$ | $-b$ |
| `GaussianPrior` | $I$ | $-\mu$ |
| `LinearConstraintFactor` | $A_i$ | $-c$ |
| `SwitchingConstraintFactor` | $A_i$ | $-b_k$、每结果一列 |

`_affine_gaussian_belief` 把点通道移进 $r_0$ 并建其余的联合：
$\Lambda = G^\top W G + \operatorname{blockdiag}(\Lambda_i)$、
$\eta = \operatorname{vcat}(\eta_i) - G^\top W r_0$、$G$ 是非点通道的块。
它返回 `FrozenGaussianBelief`（点、均值、协方差、熵、切换因子还有结果后
验）。`_frozen_residual` 在其下用当前参数重算残差均值 $G m + r_0$ 与协方
差 $G \Sigma G^\top$。每个 `belief_free_energy` 然后应用其因子自己的
`(fit, complexity, negentropy)` 公式、只有 `negentropy` 保持常数。

**它做不到什么。**混合消息塌缩到其矩、如因子自己的消息、所以混合输入下
冻结信念是塌缩的。先验均值不是参数、所以只有可学噪声移动。

## 非正常输入、拆分（2026-11-02）

`_split_moments(b, n)` 返回输入为 `(mean, covariance, N)`：一个 Gaussian
部分与平坦方向、`N` 的列（无则 `nothing`）。`_moments` 不变、仍服务
`GaussianFactor`、复合与非线性因子；只有关系因子
（`LinearConstraintFactor`、`SwitchingConstraintFactor`）读拆分。正常
Gaussian 走与 `_moments` 相同的路径、`isproper` 不可微、所以对正常输入微
分代码不变。理论与容差在 `constraint.md` §4.1。

自 2026-11-10 起非正常输入的拆分是输入作为
`LenticulumCore.ExtendedGaussian`（`_improper_split` 调 `extended`、后者有
那里描述的容差与拒绝）：均值与协方差是其 Gaussian 部分、`N` 其平坦方向的
正交归一基。关系因子仍用元组计算；自 2026-11-11 起它们也接受扩展 Gaussian
作输入（下面）。

**`GaussianFactor` 接受部分平坦输入（2026-11-10）。**`GaussianFactor` 是
关系 $-Ax + y = b + \varepsilon$、`LinearConstraintFactor` 的双通道情形。
当其输入某些方向有信息、另一些平坦（`_partly_flat`：非零精度的声明非正
常或奇异 Gaussian）时、`_message` 调 `_flat_message`、后者把关系与输入的
拆分交给 `_linear_message`。正常输入走旧路径、算术相同。`NonlinearFactor`
经其局部线性模型对 `y` 上部分平坦输入做同样的事。全平坦输入（无消息）仍
给 `TrivialBelief()`。

这之前、带部分观测向量状态的链（只有位置测量的 Kalman 平滑器）抛出
`belief_mean needs a proper belief`、或当舍入让秩亏精度的 Cholesky 分解通
过时、无错误地返回错误边际（$H = [0.1\ \ 0.3]$ 时 $x_0$ 的均值差
0.049）。`test/gaussian_oracle.jl` 把带矩形系数的随机树、与该平滑器、和
稠密联合求解比较（[[LP-024 Findings of the review of 2026-11-09]]）。

**检查的代价。**两者在每条消息上运行。`_partly_flat` 是一次 `isproper`
（对称测试与输入精度的一次 Cholesky 分解）：维 2 处 0.19 μs、维 6 处
0.41 μs、对前向消息的 1.6 与 3.8 μs。`_rank_deficient` 是每条反向消息上
`A` 的一次 SVD：0.71 与 2.6 μs、对整条消息的 2.4 与 6.6 μs。它先调
`_projected_rank(A, A)`——那把奇异值算两次、是反向消息代价的一半
（`bench/gaussian_message_cost.jl`、2026-11-10、20 000 次调用五次运行的
最优、一台机器）。`A` 是参数、所以秩可以按参数树缓存。

自 2026-11-12（I18）起它按数组缓存。
`_rank_deficient(A::Matrix{Float64})` 把答案存进以 `objectid(A)` 为键的
memo。一个条目持有数组的弱引用、其拷贝与答案、且只在引用仍指向 `A` 且拷
贝仍等于它时使用、所以复用 id 或原地改变会重算。memo 由锁保护、4 096 条
时清空。命中花 21 ns 而非维 2 处 SVD 的 0.63 μs（Chairmarks、一台机
器）。`bench/gaussian_message_cost.jl`（复用一个 `A`、如推断所做）现在给
维 2 处前向 0.95 μs、反向 1.06 μs、维 6 处 2.82 与 2.94 μs、
`_rank_deficient` 在 0.02 与 0.03 μs。其他元素类型（对偶数、`Float32`）
与设备数组每次取 SVD（`_rank_deficient_svd`）。它是全局 memo、不是图中
的、因为 `factor_message` 看不到图也看不到因子在其中的位置。造新数组的参
数步以 miss 开始并重新填 memo。同一改动使 `_moments` 把输入精度分解一次
而非两次（`LenticulumCore._mean_cov`；LenticulumCore 的
`gaussian_belief.md`、"Per-message costs"）。在 `test/i18.jl` 测试：2 000
次调用对原地改变的 SVD、满 memo、丢掉的数组、植入的过期条目与多线程的
4 000 次调用。由 Mistral 评审（[[LP-026 Findings of the review of
I18]]）。

**构造器接受舍入内对称的协方差**（`LenticulumCore._nearly_symmetric` 的容
差）并用其对称部分。复合的塌缩因子有噪声 $B Q_a B^\top + Q_b$、它不严格
对称；$Q_a$ 非对角时精确测试对大多数参数拒绝它。

## 扩展 Gaussian 输入（2026-11-11）

每个关系因子接受 `LenticulumCore.ExtendedGaussian` 作输入——那是
`HardConstraintFactor` 发的、也是 Mycelium 的 `combine` 从它造的。之前、到
达 `GaussianFactor`、`LinearConstraintFactor`、`SwitchingConstraintFactor`
或 `NonlinearFactor` 的扩展 Gaussian 抛
`MethodError: no method matching _moments(::ExtendedGaussian, ::Int64)`、
所以硬关系不能与它们共享变量。四个方法做到：

- `_split_moments(b::ExtendedGaussian, n)` 是 `(μ, Σ, D)`、它自己的表示：
  元组本来就是该对象。`Σ` 可沿硬方向奇异；每个关系因子的噪声正定、
  所以残差度量 $Q + \sum_i A_i S_i A_i^\top$ 保持正定。
- `_moments` 取无平坦方向的扩展 Gaussian（其 `μ`、`Σ`）、或处处平坦的
  （无信息）；部分平坦的抛出、因为 `_partly_flat` 后没有调用方到达它。
- `_partly_flat(b::ExtendedGaussian)` 对**任何**平坦方向为真、包括处处平
  坦、所以 `GaussianFactor` 精确计算该消息。$n_{\text{in}} <
  n_{\text{out}}$ 时 $x$ 上处处平坦的输入仍把 $y$ 固定在
  $\operatorname{range}(A)$ 外、在噪声内。`TrivialBelief()` 输入（无消
  息）保持旧捷径——返回 `TrivialBelief()` 并丢掉那个信息——直到 P3（下
  面 "No input on x"）。
- `_canon(b::ExtendedGaussian, n)`、为自由能、经 `GaussianBelief(b)`：平
  坦方向上零精度、硬方向上 `ArgumentError`——它们没有典范形式（backlog
  的熵行）。`_mf_split` 为平均场节点取它。

这一步未改消息；下一节改它们。

**测量**（`test/extended_inputs.jl`）：带随机扩展 Gaussian 输入的
`LinearConstraintFactor`（混合平坦、硬与 Gaussian 方向；80 个因子、2–3 个
维 1–3 的通道、1–3 个方程；208 条消息）与两个方向的 `GaussianFactor`
（60 个因子、120 条消息）与带相同正定噪声的 `HardConstraintFactor`——一
条独立路径（前推与原像）——一致到 $10^{-7}$ 绝对与 $10^{-9}$ 相对。对全部
四个关系因子、以点、正常或非正常 Gaussian 给的输入与同一输入作
`extended(b)` 给同一消息（40 试、279 检查）。先验、`GaussianFactor` 与
`HardConstraintFactor` 的树（20 个随机实例）在树调度的 `infer!` 下匹配关
系条件下条件化的稠密 Gaussian。对照改动前代码、第一个 testset 以那个
`MethodError` 失败。

**盘子中（P4、2026-11-16）。**盘中的扩展消息堆叠为 `VectorBlock`
（`belief_block`）、其 `_block_parts` 是 `nothing`、所以
`LinearConstraintFactor` 与 `SwitchingConstraintFactor` 的块方法走逐副本路
径、而 `GaussianFactor` 没有块方法、总是如此。
`test/extended_plates.jl`：四副本的盘、每个带观测、`GaussianFactor` 与硬
关系（10 个随机实例、硬消息到达 `GaussianFactor`）、匹配每副本按其观测与
关系条件化的稠密 Gaussian 到 $10^{-7}$ 绝对与 $10^{-9}$ 相对；五副本的
盘、其中每个 `LinearConstraintFactor` 收到扩展输入（8 实例）给出同一任务
逐个发送的消息到 $10^{-8}$、每副本的边际作为它自己的图到 $10^{-10}$。无
代码改动：逐副本回退本来就对；只缺测试。

路上发现的两个限制、该文件中 `@test_broken`：

- 硬关系也到达的变量上的 `SwitchingConstraintFactor`：其混合消息（或
  `ExpectationPropagationRule` 下腔的 EP 投影）在 Mycelium 的混合乘积中遇
  到扩展消息、后者对扩展分量没有规则
  （`ArgumentError: no product rule for mixture components`）、盘中与单图中
  都一样。P27（2026-11-17）完成：Mycelium `gaussian.md`、"Mixtures meeting
  extended Gaussians"；`test/mixture_extended.jl` 对照结果枚举检查；
- ForwardDiff 与 Zygote 下穿过 `HardConstraintFactor` 的耦合重放
  （带 `schedule` 的 `free_energy_gradient`、`ExactCoupling` 边）：硬因子
  的输入带对偶数（上游 $A$ 的导数）、而 `ExtendedGaussian` 只持有
  `AbstractFloat`；Zygote 下 `_independent_join` 收到元组。参考差与稠密模
  型的 $-\log Z$ 一致到 $10^{-9}$（5 棵随机树、scratch 探针、非测试）。
  这是 P4 的 AD 半边、仍开放。

未检查：`_expansion` 经 `_moments` 拒绝的部分平坦腔的扩展输入到
`NonlinearFactor`。

## x 上无输入（P3、2026-11-17）

**理论。**$x$ 一无所知时、关系 $y = Ax + b + \varepsilon$ 仍对 $y$ 说
了些东西：$x$ 在平先验下积分掉（$\mathcal N(0, \tau I)$ 的 $\tau \to
\infty$ 极限）留下 $y$ 沿 $\operatorname{range}(A)$ 平坦、其外 Gaussian。
以 $U$ 为 $\operatorname{null}(A^\top)$ 的正交归一基、消息是

$$
\Lambda = U (U^\top Q U)^{-1} U^\top, \qquad \eta = \Lambda b,
$$

秩 $n_{\text{out}} - \operatorname{rank}(A)$：只要 $A$ 欠满行秩就有信
息、如每个 $n_{\text{in}} < n_{\text{out}}$ 的 $A$。$y$ 上无输入的反向消
息精确地是 `TrivialBelief()`、因为 $A$ 的每列都够得到。

**实现。**两个改动。

- `_message` 与 `_gradient_message` 把输入不携带信息的前向消息（无消
  息、`TrivialBelief()`、零精度、每个分量都不携带信息的混合——
  `_moments` 现在把它报为无输入而非传给 `moment_match`）送进
  `_no_input_forward`、后者取关系因子的平坦路径（`_flat_message`、
  `constraint.md` §4.1；`_split_moments` 已把这种输入变成
  `_flat_part(n)`）。满秩方阵 $A$ 由 memo 化秩测试回答
  `TrivialBelief()`、不经平坦路径。之前这些输入返回
  `TrivialBelief()`；处处平坦的 `ExtendedGaussian` 已走平坦路径、所以
  "无信息"的两种形式现在一致。
- 图中、除非因子支持结果极性（`_make_plan`、`passing.jl`）、没有输入有
  信息时 Mycelium 不调用因子：$x$ `Latent()`、$y$ 是目标。所以
  `GaussianFactor` 现在支持该极性（并列入 `supported_polarities`）、如
  `LinearConstraintFactor` 支持带一个目标的每个极性。镜像——$y$ 隐、
  $x$ 目标——保持不支持：其消息是 `TrivialBelief()`、Mycelium 反正会为
  它发。

**测量**（`test/p3_no_input.jl`）：80 个随机因子、
$n_{\text{in}}, n_{\text{out}} \in 1{:}4$、随机秩（含亏的）、空输入的七种
形式（两种是混合、评审前在 `moment_match` 中抛出、[[LP-048 Findings of
the review of P3]]）、`factor_message` 与 `_gradient_message`：1 120 条消
息、全部等于上面的闭式（经扩展消息的 `GaussianBelief`）到 $10^{-8}$ 相
对、$U$ 空时精确 `TrivialBelief()`。$x$ 无其他因子的图、一个
`GaussianFactor` 与 $y$ 上先验（20 实例、$n_{\text{in}} < n_{\text{out}}$）：
树调度 `infer!` 下 $y$ 的边际匹配 `BigFloat` 中 $x \sim \mathcal N(0, \tau
I)$、$\tau = 10^{30}$ 的稠密后验到 $10^{-8}$ 相对。改动前那 20 个边际每
个都是先验单独。

**对现有调度的改变。**调度的第一轮中、输入尚无消息的 `GaussianFactor`
现在在 $A$ 非满行秩时对 $y$ 发有信息的消息、原来发 `TrivialBelief()`。树
的不动点不变（后来的消息替换它）；环状调度可能走不同路径到其不动点（一
个预期、未测）。在现有测试上测量：整个 Lenticulum 套件随改动通过、唯一
须改的断言是 `GaussianFactor` 的极性计数（2 → 3、`runtests.jl`）。

**不做的。**无输入的 `NonlinearFactor` 对其 `x0` 处的线性化发这条消
息、无 `x0` 时 `TrivialBelief()`（P28、[[lib/Lenticulum.jl/src/nonlinear|nonlinear]]
"No input on x"）。空输入的 `GaussianFactor` 盘未测试（它没有块方法、所
以副本逐个走）。$x$ 无信息的 `GaussianFactor` 的自由能未覆盖（平坦边际无
熵；backlog 的熵行）。

## 非正常消息作为扩展 Gaussians（2026-11-11）

秩测试发现某些方向平坦的似然消息返回为 `ExtendedGaussian`、沿
$\operatorname{null}(\Lambda)$ 平坦、而非带 `improper = true` 的
`GaussianBelief`（`_likelihood_message`）。这覆盖 `GaussianFactor` 与
`NonlinearFactor` 局部线性模型在 $A$ 秩亏时的反向消息、及
`LinearConstraintFactor` 的消息（也从 `MeanField()` 节点、它们共享
`_linear_message`）在投影 $A_t$ 秩亏时。正常消息保持 `GaussianBelief`。
如前、秩测试决定、转换是 `LenticulumCore.extended`、所以平坦方向是其容
差处 $\Lambda$ 的。

**标志留在哪。**四条路径仍返回 `GaussianBelief(η, Λ, true)`：

- ForwardDiff 路径、值为对偶数。`_likelihood_message` 检查 η 与 Λ 的元素
  类型（两者都自 P1 起）、因为扩展形式需要特征分解、后者对它们没有方
  法；
- `_gradient_message`、调度 AD 的功能消息；
- 盘的块消息（`factor_messages`、`GaussianBlock` 的 `improper` 向量）；
- `SwitchingConstraintFactor` 混合消息的分量、Mycelium 的混合乘积按似然
  加权。

标志留下（2026-11-11）：`ExtendedGaussian` 只持有 `AbstractFloat` 值、以
对偶数没有方法的特征分解找其平坦方向、盘块跨副本共享一个 $\Lambda$、混合
权依赖典范形式的常数。带标志的典范形式服务 AD、批与混合；扩展形式是精确
的宿主形式、唯一带硬方向的。两者间的交叉自 2026-11-12 起测试（P1、下一
节）。

**下游改变：只有三个测试。**带改动运行、VariationalDiffusion 通过、
Lenticulum 套件恰在两处失败、都是读旧表示的测试：平滑器测试断言
`msg.improper`、`test/extended_inputs.jl` 的比较辅助器读 `η`。当时未运行
的 AlgebraicFactors 有第三个：其多项式测试经 `η` 与 `Λ` 与
`LinearConstraintFactor` 的消息比较、现在先把扩展 oracle 消息转成
`GaussianBelief`（2026-11-11 发现）。这些消息的每个消费者已接受扩展
Gaussians：`combine`、store 的距离与阻尼、关系因子的输入、与自由能。
`test/gaussian_oracle.jl` 的带矩形系数的随机树仍匹配稠密联合求解、边际与
自由能、反向边上带这些消息：其第一个 testset 中 336 条似然消息的 152 条
是扩展 Gaussians（2026-11-11 数过一次）。
`test/extended_inputs.jl`、"improper messages are extended Gaussians"：
带秩亏 $A$ 的 60 个随机因子上、反向消息恰沿 $\operatorname{null}(A)$ 平
坦、其外的精度与 $\eta$ 是典范公式的、到 $10^{-7}$；满秩方阵 $A$ 仍给正
常 `GaussianBelief`、对偶数保持标志。

## 两种形式相遇处（P1、2026-11-12）

一条边在值上带平坦似然作 `ExtendedGaussian`、ForwardDiff 下带标志的
`GaussianBelief`。`test/forms_crossing.jl` 检查交叉、Mycelium 的
`test/forms_crossing.jl` 检查其信念接口的：

- **对偶路径对值路径。**`GaussianFactor` 与 `LinearConstraintFactor` 每
  个参数沿一个方向移动（系数沿保持其秩的一个）、与三个关系因子只有 $\eta$
  移动（`b`、`c` 或输入均值；`A` 是普通 `Float64`）时、对偶消息带标志、
  由 `extended` 读回的值是值路径的消息、其导数是典范形式值路径的中心差分
  （100 例、761 检查、$h = 10^{-4}$ 到 $10^{-5}$；$h = 10^{-6}$ 处一个带
  饱和 `tanh` 的案例——消息有 $10^9$ 阶方差——经扩展到典范往返的舍入差
  $7.6 \cdot 10^{-5}$、而非对偶路径的、后者与自身值的中心差分一致到
  $3 \cdot 10^{-11}$）。
- **一个拆分规则。**带标志信念与 `extended(b)` 的 `_split_moments` 在均
  值、协方差与平坦子空间上一致、对正常、带标志、带标志但满秩与零精度
  （100 例）。
- **穿过推断。**$A$ 秩亏的 `GaussianFactor` 树上、$x$ 边际均值对 `b` 的
  `ForwardDiff.derivative` 等于稠密联合的闭式 $-K b_1$（10 个随机实例）。

**它发现的。**`_likelihood_message` 曾只按 `eltype(Λ)` 在形式间决定。只
有 $\eta$ 是对偶时——`b`、`c` 或观测的导数就是这种——$\Lambda$ 是
`Float64`、而对偶 $\eta$ 的扩展形式被构造、抛出
`MethodError: no method matching svd!(::Matrix{ForwardDiff.Dual...})`。所
自扩展消息出现（2026-11-11）起、`b` 的 ForwardDiff 导数穿过秩亏反向消息
就抛出：对照修复前代码、推断 testset 在全部 10 个实例出错
（`GaussianFactor`；其他因子共享 `_likelihood_message`、未单独运行）。它
现在测试两种元素类型。Mycelium 的 `damp` 在混合对上曾是静默 no-op、Mistral
的评审发现变量听到对偶带标志消息与普通扩展消息时 `combine` 抛出、如变量上
有两个秩亏因子其中一个被求导（Mycelium 的 `gaussian.md`、"Extended
Gaussians"；[[LP-028 Findings of the review of P1]]）。推断 testset 以 $x$
上两个因子覆盖该案例（40 检查）。

**这里发现的已知限制**、都被 P21 关闭（下一节）：带标志消息进关系因子的
平坦输入路径抛 `MethodError`、`NonlinearFactor` 在对偶展开点处的反向消息
也是。

## 平坦路径上的对偶输入（P21、2026-11-16）

带标志输入 $(\eta, \Lambda)$ 经 `_split_moments` 进关系因子的平坦路径
（`_flat_message`、`_linear_message`）：均值 $\Lambda^+\eta$ 与协方差
$\Lambda^+$ 在 $\operatorname{range}\Lambda$ 上、及 $\operatorname{null}\Lambda$ 的正交归一基
$N$。值路径把它构造为 `ExtendedGaussian`、其类型只持浮点、所以对偶
$\eta$ 抛出。

**理论。**$\Lambda$ 不依赖参数时、$N$ 与 $\Lambda^+$ 也不依赖；拆分的导
数是 $(\Lambda^+\dot\eta, 0, 0)$、平坦路径之后每步（残差度量 $T$、投影
秩）只依赖 $\Lambda$、因子的系数与输入的协方差。所以只有 $\eta$ 对偶时
平坦路径在对偶中线性、把它们带过
$d = c - \sum_i A_i m_i$ 给出精确导数。这是 `b`、`c` 或观测的导数的情形
（反向消息的精度 $A^\top R^{-1} A$ 看不到它们）。

**实现。**`_improper_split` 把带对偶元素类型的输入送给
`_improper_split_dual`、后者在 $\Lambda$ 的值上取拆分（`stop_gradient`）、
经 `LenticulumCore._flat_split`——`extended` 现在也用的规则（一条规则、
一个容差）。它接受浮点的 $\Lambda$、或偏导全零的对偶（如整个参数向量被
变成对偶时）、否则抛 `ArgumentError`。`_jacobian`（`nonlinear.jl`）在提
升元素类型中分配、其步长 $h$ 取自值、所以对偶展开点处 Jacobian 的偏导是
$f$ 导数的中心差分；给定的 `jacobian` 函数转换到提升类型、而非
`Float64`。

**它做不到什么。**$\Lambda$ 带导数的平坦输入（上游对偶系数、如 $A$ 的
导数）移动其平坦方向；P25 处理它（下一节）。$\eta$ 沿
$\operatorname{null}\Lambda$ 的偏导无错误地被丢（均值是 $\Lambda^+\eta$）：
这种输入一阶离开 $\operatorname{range}\Lambda$、值路径在每个 $t \ne 0$
会拒绝它。因子自己的消息不做这个
（$\eta = A^\top R^{-1}(m - b)$ 对每个 $t$ 留在
$\operatorname{range} A^\top R^{-1} A$）；手造的可以（评审探针中见过、未
测试）。未测试：`Unscented` 方法自己的平坦输入情形。

**遇到的困难。**值域检查
$\lVert N^\top\eta\rVert \le \sqrt{\epsilon}\,\lVert\eta\rVert$ 在对偶上返
回 false：$N^\top\eta$ 的分量值为恰 $0$ 但偏导非零使 `LinearAlgebra.norm` 返回
`NaN`（其缩放用 $0$ 除 $0$）。检查现在在 $\eta$ 的值上。

**测试**（`test/forms_crossing.jl`、oracle 是 $t$ 与 $t \pm h$ 处的值路
径、典范形式读回）：平坦源（秩亏反向消息、其 `b` 移动）进 `GaussianFactor`
前向与反向、与进三通道 `LinearConstraintFactor`、90 个随机实例、一半带
零偏导对偶的 $\Lambda$、值到 $10^{-7}$、导数到 $10^{-5}$、平坦、正常与平
凡结果都到达（614 检查）；平坦输入进 `SwitchingConstraintFactor`、到其连
续通道（混合）与到其结果、与两个平坦输入进一个 `LinearConstraintFactor`
（271 检查、评审后加、[[LP-038 Findings of the review of P21]]）；平坦消
息穿过关系因子的推断的边际均值的 `ForwardDiff.derivative`、15 实例
（30）；对偶展开点处的 `NonlinearFactor`、`Linearization` 与
`Unscented`、有限差分与给定 Jacobian、40 实例（160）。修复前运行、前两
个抛 `MethodError`（对偶的 `svd!`）、第三个 `Float64(::Dual)`（P1 的
`@test_broken` 案例）。

## 移动的平坦方向（P25、2026-11-16）

ForwardDiff 下、带标志输入的精度 $\Lambda$ 是对偶（上游 $A$ 的导数：反向
消息的 $A^\top R^{-1}A$）、或进残差度量的系数或协方差是对偶时、平坦路径
的平坦方向移动。两者需要对偶数的分解：拆分中 $\Lambda$ 的特征分解、与残差
度量中 $B = L^{-1}G$ 的 SVD（`_residual_metric`、与切换因子的
`_residual_metric_logdet`、它还需要
$\log\operatorname{pdet}(B^\top B)$）。

**理论。**常数秩处这些是光滑的、其导数由值处的分解得到、不微分特征向量
或奇异向量、如 P26 对聚类的联合精度所做的（[[lib/Mycelium.jl/src/cluster|cluster]]、"Flat
directions under a derivative"）。对零空间 $N$ 与切向 $D$ 的
$\Lambda = U\lambda U^\top$：

$$
U(\varepsilon) = U + \varepsilon NN^\top DU\lambda^{-1}, \qquad
N(\varepsilon) = N - \varepsilon U\lambda^{-1}U^\top DN, \qquad
\Lambda^+(\varepsilon) = U(\varepsilon)\,(U^\top\Lambda U)^{-1}\,U(\varepsilon)^\top ,
$$

一阶项是 $-\Lambda^+D\Lambda^+ + NN^\top D\Lambda^{+2} +
\Lambda^{+2}DNN^\top$、常数秩处伪逆的导数。均值是
$\Lambda^+(\varepsilon)\eta$。对左补 $W$ 的 $B = U_rSV_r^\top$：
$W(\varepsilon) = W - \varepsilon (B^+)^\top D^\top W$ 一阶张成
$\operatorname{range}B(\varepsilon)$ 的补并保持正交归一（$B^+W = 0$）、且
$d\log\operatorname{pdet}(B^\top B) = 2\operatorname{tr}(B^+D)$。度量
$T^\top T$ 只进 $WW^\top$、所以基的选择无关。秩恰在
$L^\top DR = 0$ 时一阶常数、$L$、$R$ 是值处的左右零空间（$\Lambda$ 的
$N^\top DN = 0$）；否则平坦方向极限在两侧丢不同常数、消息没有导数。

**实现。**`_improper_split_dual` 把带非零偏导的 $\Lambda$ 送给
`_moving_flat_split`、`_residual_metric` 从 `_range_complement` 取其补；
两者在 `LenticulumForwardDiffExt` 中有浮点一阶对偶的方法、它按值路径的
规则在值上决定秩（`_flat_split` 的容差、`_range_svd` 的）、拒绝任何偏导
$k$ 满足
$\lVert L^\top D_kR\rVert > \sqrt{\epsilon}\max(\lVert D_k\rVert_\infty, s_{\max})$
的切向、并用 $D = M - M_0$（值零的对偶）构造上面的公式。回退（嵌套对
偶、其他数类型）抛 `ArgumentError`；`_range_complement` 的回退起初缺失、
嵌套对偶碰到 `svd` 的 `MethodError`
（[[LP-042 Findings of the review of P25]]）。

**它做不到什么。**只在二阶改变秩的切向通过检查、并在值不连续处得到常数
秩导数。反向消息本身就是这种情形：$AN = 0$ 的
$\Lambda = A^\top R^{-1}A$ 总有 $N^\top DN = 0$、所以留下秩亏值的对偶 $A$
（如秩亏 $A_0$ 出发的 $A = A_0 + tE$）不被拒绝、如 P26（scratch 探针中以
$A_0 = 0$ 见过、不在套件中）。Zygote 未覆盖（`_complement` 保持不可微、
P23）。高阶导数被拒绝。

**测试**（`test/forms_crossing.jl`、"P25: …"、oracle 是 $t$ 与 $t \pm h$
处的值路径）：$A(t)$ 保持其秩而其值域、零空间或两者移动的反向消息、进
`GaussianFactor` 前向与反向、三通道 `LinearConstraintFactor`、
`SwitchingConstraintFactor` 到其连续通道与结果、与两个这种输入进一个
`LinearConstraintFactor`；带因子系数对偶的固定平坦输入；平坦、正常、平
凡、混合与类别消息都到达（281 检查）。拒绝与恒等式：带 $N^\top DN$ 部分
的切向被拒、无它的被接受、$N(\varepsilon)$ 正交归一且
$\Lambda(\varepsilon)N(\varepsilon) = 0$ 一阶、嵌套对偶被拒（拆分中与
`_range_complement` 中）、被切向分开的两相等列的 $B$ 被拒、保持平行的被
接受、$\log\operatorname{pdet}$ 对中心差分（200 检查）。对 P25 之前代码运
行、第一个 testset 抛出（拆分的 `ArgumentError`、对偶的 `svd`）。前者 P21
的 `@test_broken` 是其案例之一。

## 带硬输入的自由能（2026-11-11）

来自 `HardConstraintFactor` 的消息可有硬方向：关系沿它们固定变量。
`GaussianFactor`、`GaussianPrior` 与 `LinearConstraintFactor` 的自由能取
这种消息。它们替换掉其硬方向、如替换点（`_reduced_relation`、
`constraint.jl`）：输入变成 $x = x_0 + U s$、$U$ 沿其余方向正交归一、因子
的残差变成 $\tilde G s - \tilde c$。因子信念的熵然后在 $s$ 中取、相对其
支撑上的 Lebesgue 测度、如变量那样
（`lib/LenticulumCore.jl/src/extended_gaussian.md`、"Entropy"）。

`LinearConstraintFactor.residual_statistics` 是对每个输入的这一计算
（`_reduced_residual_statistics`）。它与旧算术逐项一致：点被替换、其他任
何以 $U = I$ 进入。`GaussianFactor` 与 `GaussianPrior` 保持自己的代码、只
在消息是硬的时调它（`_is_hard`）。学噪声或协方差下它们在自由能中拒绝硬
消息。由 `test/hard_free_energy.jl` 的树 oracle 检查、硬消息到达两者
（`hard_constraint.md`、"Measured"）。

**其余（P2、2026-11-17）。**`SwitchingConstraintFactor` 的
`switch_statistics` 也建在 `_reduced_relation` 上、所以其项取硬输入
（`switching.md`）。梯度的冻结因子信念、`_affine_gaussian_belief`
（`GaussianFactor`、`GaussianPrior`、`LinearConstraintFactor`、
`SwitchingConstraintFactor`）、同样替换硬方向：它在 $s$ 中解信念、在那里
取熵、并把均值与协方差提回 $x$
（$x_0 + U m_s$、$U \Sigma_s U^\top$、硬方向上奇异）、使
`_frozen_residual` 不变地读它；每方向都硬的通道作为点 $x_0$ 持有。学噪声
或协方差下 `factor_belief` 拒绝硬消息、如 `local_free_energy`。盘路径无
需代码：持有扩展 Gaussians 的块消息（`VectorBlock`）使批 `factor_beliefs`
返回 `nothing`、自由能与梯度经上面的方法逐副本走。

测试（`test/hard_inputs.jl`；对改动前代码每个 testset 失败或出错）：每边
上带 `DiagonalCoupling` 的包络梯度与重放对稠密模型的
d$(-\log Z)$（12 棵随机树、到 $10^{-7}$）；硬关系旁带观测结果的切换因
子、$F = -\log Z$ 及其对 `(A, b, logw)` 的梯度（15 棵树）；切换项对软化极
限、与 $K = 1$ 时对 `LinearConstraintFactor` 的（60 个随机因子）；四个因
子的 `belief_free_energy ∘ factor_belief` 对 `local_free_energy`；盘的自
由能与梯度对其副本的和（6 个 4 副本盘）；带硬输入的切换项上 Zygote 对
ForwardDiff（28 检查、评审后加、LP-045）。

未处理：暴露参数规则与学噪声带硬消息。硬关系到达的变量上带隐结果的切换
因子自 P27（2026-11-17）运行：推断与参数梯度；标量自由能只在
`ExpectationPropagationRule()` 下（混合边际无 `variable_entropy`）。自由能
与梯度在一个探针图上跑过、未对 oracle 检查。

## 批因子信念（2026-11-03）

`FrozenGaussianBeliefs` 是盘行 $n$ 个副本的 `FrozenGaussianBelief`：点为
$d \times n$ 矩阵、自由通道的联合均值为 `M` 的列、与所有人共享的一个协方
差与熵——每个自由输入是带一个共享精度的 Gaussian 块时成立
（`lib/Mycelium.jl/src/blocks.md`）。`_affine_gaussian_beliefs` 如
`_affine_gaussian_belief` 那样建它、每副本一列；`_frozen_residuals` 返回
列为残差均值与共享协方差、`_column_fits` 返回 $n$ 个拟合。
`GaussianPrior` 与 `LinearConstraintFactor` 用它们实现 `factor_beliefs`、
`belief_free_energies` 与 `local_free_energies`；其他输入返回 `nothing` 走
逐副本路径。`GaussianPrior` 还有块 `factor_messages`：副本共享均值与协方
差时一个共享 `GaussianBlock`。在 `test/plates.jl` 中对同样消息逐边检查。

## 批先验消息（2026-11-02）

绑定的 `GaussianPrior` 向量（盘）的 `Mycelium.factor_messages` 在副本共享
均值与协方差时把均值与协方差一次转换成典范形式、给每副本那条消息；否则
每副本单独转换。协方差经 `noise_covariance(f, ps)` 读、所以学得协方差被处
理；把信念缓存在因子中就不会。由 `test/plates.jl` 检查（分组扫对顺序扫）。

## 秩容差跟随元素类型（GH-17、2026-11-17）

`_rank_deficient_svd` 曾对 Float32 中算的奇异值用 `eps(Float64)`、所以
Float32 舍入内奇异的 Float32 映射（如 `Float32[1 2; 2 4]`、第二奇异值
`6.6e-8`）被叫满秩、无输入前向消息丢掉输出仍携带的正交于 `range(A)` 的约
束。阈值现在用 `_eps_eltype(eltype(s))`：Float32 分解的 `eps(Float32)`、
否则 `eps(Float64)`（含对偶）。同一审计修复了 `constraint.jl` 中的
`_range_svd` 与 `_projected_rank`（投影 `Li * At` 提升到更宽元素类型、所
以其容差是该类型的）与 `HardConstraintFactor` 自由能的秩测试；
`exposure.jl` 已显式提升到 Float64、`LenticulumCore._eig_tol` 已用元素类
型、所以它们保持原样。测试：Lenticulum
`test/p29_rank_tolerance.jl`、"GH-17"——Float32 亏的对保持同一舍入级奇
异值的 Float64 oracle、满秩 Float32 映射、与无输入前向消息沿
`[-2, 1]/sqrt(5)` 的精度。

## 元素类型（P30、2026-11-18）

消息、边际与自由能项在 Julia 提升给计算所读值（`A`、`b`、噪声、先验的
`μ` 与 `Σ`、进入消息、数据）的类型中；无转换。Float32 参数、噪声与数据
端到端给出 Float32 图；Float32 参数配 Float64 数据给出 Float64。P30 之
前、零缓冲（`zeros(n)`）、恒等
（`Matrix{Float64}(I, …)`、`Matrix(1.0I, …)`）、`log(2π)`、`2π .* Q`、
`0.0` 能量与 `FrozenGaussianBelief(s)` 中的 `Vector{Float64}` 拷贝把
Float64 放进每条消息。它们现在取其输入的元素类型；`log(2π)` 是
`LenticulumCore._log2π(T)`；恒为零的能量或熵是 `false`、如 Mycelium 中
（`free_energy.md`、"Element type in, element type out"）、其取负保持
`false`（`_negentropy`；`-false` 是 Int `0`）。可学噪声的默认
`eigenvalue_floor` 是噪声浮点类型的 `one(T) / 1000000`（Float64 下与之前
同值）。秩 memo（`_RANK_MEMO`）持 `Matrix{Float32}` 与 `Matrix{Float64}`、
带同样的弱引用与拷贝检查。

三个 Float64 来源在 LenticulumCore 的扩展 Gaussian 代数中——每个部分平
坦或硬消息都穿过它——随它修复：乘积 `_conjoin` 取其 Int 默认权重的
`sqrt`、`preimage` 浮点其 Int 默认偏移、而
`extended(::TrivialBelief, n)` 无元素类型可取（现在有可选第三参数、由
`HardConstraintFactor` 使用）；还有 `_logsum`、`_scale` 与 `marginalise`
（`extended_gaussian.md`、"Element type"）。

结构体改动：`FrozenGaussianBelief{P,M,S,H,Q}` 与
`FrozenGaussianBeliefs{P,M,S,H}` 取其点与熵的类型；
`LinearConstraintFactor` 其固定输出系数的（`C`）；`HardConstraintFactor`
其噪声矩阵的（`Q`）。

测试：`test/p30_element_type.jl`。`GaussianPrior` 与 `GaussianFactor`
（方与矩形 `A`、于是有扩展消息；固定与可学噪声；一个观测叶子）的随机
树、从一次抽取在 Float32 与 Float64 中建：Float32 图的每条消息与边际是
Float32、其边际与自由能与 Float64 图一致到 `rtol = 1e-3`、Float64 图与
稠密联合求解一致到 `1e-9`；`factor_free_energies` 与 `variable_corrections`
的每部分是 Float32 或 `false`。同样对由 `GaussianFactor`、
`LinearConstraintFactor` 与 `HardConstraintFactor` 连接的两个先验、逐节
点与作 3 副本的盘、对闭式条件化；冻结信念、平均场消息与能量、逐节点消息
对逐副本批约束核、两个噪声超先验、Int 输入、Float32 中 ForwardDiff 与
Zygote 导数、提升情形、与 memo（一次命中、与原地改过的矩阵重算）。

P31 把该规则扩展到其余 Lenticulum 因子与共享的硬约束盘核；见它们的实现笔
记与 `test/p31_element_type.jl`。上游聚类推断、混合重叠权与 EM 统计仍注
入 Float64；那些限制记录在那里。Float32 参数的设备数组未在既有设备测试
之外测试。

## 元素类型（Q4）

协方差与归一化因子在从参数与进入信念提升的类型中求值。源先验的出向消息
只有其存储数据与任何学得噪声参数决定其类型。残差与块对角缓冲用提供其元
素类型的数组。标量与一行一列的秩检查在 LAPACK 不可用时可用通用范数。一
般 SVD 仍用 LAPACK。秩 memo 对 CPU Float32 与 Float64 特化、默认 Lux 偏
置初始化器保持 Float64、因为它在数据可用前运行。
嵌套对偶偏移把固定协方差留在其存储类型。这保持既有值路径上的静态平坦子
空间并在 `test/p9_relative_tol.jl`、
"I23: iterated inference with dual parameters" 中保持电路 Hessian。
LP-113 直接对嵌套 ForwardDiff 对偶检查输入类型。之前的检查依赖被
`stop_gradient` 移除的那一层。`_improper_split_dual` 同样依赖它、现在也检
查 `_has_nested_duals`（GLM 对 Q29 的评审：零偏导的嵌套对偶精度取值路径
而非 P25 的拒绝）；`test/lp113.jl`、"Q29 (LC-H2 follow-up)"。

一阶对偶下零偏导的精度仍取提升类型。
`test/forms_crossing.jl` 检查那些零偏导、并对常进入精度练习 primal 与
dual 两种存储。

## 设备数组（Q7）

固定与学得协方差跟随数值输入、先验与塌缩仿射博弈中也是。稠密 Cholesky 求
解、逆与归一化因子用核心核。仿射系数的秩测试用宿主谱辅助器取其奇异值。
链测试把推断与标量自由能与 CPU 图比较。

冻结 Gaussian 先验在工作协方差类型中构造恒等关系与存储均值
（`_prior_relation`）。单条与批自由能在形成残差前从冻结信念与当前参数取
该类型。带导数的存储均值提升该类型（LP-094 发现 1 与 4、下面）。
`test/eltypes.jl` 的学习先验 fixture 保持 Float64 配置的均值并练习
Float32、BigFloat、Dual 与混合调用。

整数系数的 Gaussian 因子、联合残差矩阵对其恒等块用工作协方差类型。这保
持整数系数 fixture 的 Float32 局部自由能在 Float32 中。

## LP-094 part 2（2026-11-27、Q19 评审的元素类型）

**发现 4。**因子的存储数只有当带导数时进入调用的工作类型
（`_derivative_carrier`：建进因子的对偶）；普通配置、浮点或整数、转换到
输入给的类型、如 Q4 对存储协方差决定的。之前 `_prior_relation` 用
`float(eltype(f.μ))` 提升、所以整数均值把 Float32 冻结信念加宽到
Float64（4a）、且 `energy` 与 `local_free_energy` 把对偶均值转换到
Float64 并抛出（4b）。现在 `_prior_relation` 与 `energy` 及
`local_free_energy` 的 `_covariance_at` 调用只经 `_derivative_carrier` 取
均值、有无学噪声都是。该修复的第一版把均值本身加进那些调用、使 Float32
数据上带 Float64 均值的 Float32 先验加宽到 Float64（会话探针；
`dev-danielb` 给 Float32）。固定协方差消息保持存储类型（`_prior_mean`、
LP-091）、所以该混合情形它仍返回 Float32 协方差旁的 Float64 均值。测
试：`test/lp094.jl`、发现 1 与 4。

## Q20 设备消息路径

反向 Gaussian 梯度消息用设备对称逆。冻结 Gaussian 先验信念在设备上建恒等
关系与工作精度、含学得对角精度。盘能量一次传输拷回逐副本标量、以包成分
级能量。

评审与 CUDA 上发现（LP-095）：学噪声 `GaussianPrior` 构造器在宿主上检查
`isposdef`（设备数组上的 LAPACK、被 JLArrays 0.5 与 CUDA 拒绝）；它用设
备上的 `_precision_isproper`。带硬输入的冻结信念在宿主上建其提升 `L`；
它现在用 `_eye` 与均值的设备。

## 类型稳定性（T3、2026-11-28）

JET 的优化分析（`report_opt`）——以具体宿主 Float64 类型调用内层核——是
一个测试：`lib/Lenticulum.jl/test/jet.jl`。只数 Lenticulum、
LenticulumCore 或 Mycelium 帧中的动态分发、所以错误消息的打印——它在
`throw` 途中在 Base 内动态分发——被略去。无报告的核由 `@test_opt` 检
查；其余有预算、带原因的报告数、如分配预算那样。

Gaussian 消息的平坦路径曾在运行时分发、如 T3 行所说：`_flat_message` 把
关系的系数建为以因子通道名为键的 NamedTuple——通道名是值（字段）、非类
型参数——并把输入的部分（其平坦方向是矩阵或 `nothing`）放进非具体元素
类型的向量。它现在把两个通道命名为 `:i` 与 `:o`、并经
`_flat_parts_message` 传部分——一个拆分小 union 的调用。Gaussian 消息
——前向、反向与平坦输入上——从此无报告。线性约束因子的盘块核
（`constraint.jl`）现在有两个只在运行时知道的值后有函数屏障
`_block_messages`：其他通道（`target` 是值）与系数（`_merge_output`、其
`output` 是值）：入口处之前 85 个报告、之后 50 个。

值得多少（`bench/t3_dispatch.jl`、2 000 次调用 30 批的最小、一台机器、前
后各两轮、一致到 0.13 μs）：

| kernel | d | before | after |
|---|---|---|---|
| Gaussian message, flat input | 2 | 10.72–10.85 μs | 10.12–10.13 μs |
| Gaussian message, flat input | 8 | 38.95–38.96 μs | 38.48–38.49 μs |
| linear constraint on a Gaussian block, N = 64 | 2 | 5.71–5.79 μs | 5.27–5.31 μs |
| linear constraint on a Gaussian block, N = 64 | 8 | 18.64–18.66 μs | 18.21 μs |

所以 d = 2 处 6 到 8 %、d = 8 处 1 到 2 %：一次动态分发约花一次小分配的
代价、核的时间是其线性代数。这就是 T3 中剩下的分发没被移除而给预算的原
因：线性约束消息（2：`_merge_output` 与进 `_linear_message` 的屏障、后者
自身没有）、硬约束消息（8）、盘块核（50、与副本方法的 48）、先验与数据
的块（各 16、在 `belief_block` 中、非绑定副本的回退）、与线性约束的 EM
统计（独立运行中 3）。

Q23 用同样的 T3 输入测量当前入口。Gaussian 与点块入口各从 48 个报告降到
4。共享路径收窄可选部分并把它作为元组携带。逐精度路径收集均值与协方差的
元组、带同样的提前退出。共享度量在折前有一个绑定、失败的逐精度矩计算对
整对返回 `nothing`。块入口仍报告系数合并、目标与系数屏障、与经副本回退
的分发。副本入口本身从 46 降到 2、通过在目标上特化协方差与部分的推导、
并在消息循环中用合并系数。

硬约束的消息从 8 个报告降到 1、目标屏障。它把其他通道作为元组映射。最后
的系数拼接在元素类型不同时用向量归约一起提升全部列。Gaussian 先验与数据
块回退保持类型化信念向量、块分类器在每个分支用单独的维度绑定。两个块入
口各从 16 个报告到零。

标量线性约束消息保持其来自运行时输出键与其核调用的两个报告。线性残差统
计在一个系数屏障上约简并求值关系。关系归约按通道次序在通道元组上折。具
体系数的统计核在 Julia 1.13.1 独立探针中无报告。入口计数在独立运行中从
3 到 2。带 JET 0.12.3 的 Julia 1.13.1 套件从 4 到 3、包括 JET 在抽象 GPU
精度上够到的正常性检查。

Julia 1.13.1 上 `bench/t3_dispatch.jl` 的 Q23 运行中、N = 64 的 Gaussian
盘块在 d = 2 从 3.96–4.01 μs 到 2.86–2.98 μs、d = 8 从 8.94–8.99 μs 到
7.67–7.87 μs。这些是钉在一个 CPU、一个 BLAS 线程上三轮的范围。每轮取
2 000 次调用 30 批的最小。

未检查：设备数组、Float32 与对偶数（分析只在宿主 Float64 上跑）；切换、
非线性、regime 与聚类因子；`moment_statistics`（MyceliumLearning）、其参
数按设计是 `@nospecialize`。

LP-114 LT-L3 在自己的尺度上分解协方差、并把维数乘 `log(2π)` 加到其对数
行列式。以 `2π` 缩放协方差会溢出时归一化因子仍有限。

LP-114 LT-M9 在工作协方差类型中建硬先验恒等。梯度消息把系数与矩对齐到
工作协方差的设备。冻结仿射信念在形成残差前对齐点与硬坐标以及典范块。

LP-114 LT-L2 检查固定 Gaussian 先验协方差与其均值有相同维数、与学习路径
一样抛 DimensionMismatch。

LP-114 LT-L1b 用 isequal 比较 memo 快照、于是未变的 NaN 在秩测试绕过 SVD
的形状上复用结果。LP-114 LT-L1a 评审未测量全局秩 memo 锁的吞吐代价、锁
保持原位。
