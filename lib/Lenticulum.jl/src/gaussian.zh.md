#implementation

> `GaussianFactor` 与 `GaussianPrior`：线性 Gaussian 条件
> $p(y \mid x) = \mathcal{N}(y;\, Ax + b,\, Q)$ 与 AutoBayes 评注 24 的先验因子 $\pi : 1 \multimap X$。整个统计博弈与 Bethe 自由能接口的参考 oracle。

> 来源：代码：`gaussian.jl`、`beliefs.jl`、`constraint.jl`；St Clere Smithe & Perin, *AutoBayes*, arXiv:2503.18608, 2025；Yedidia, Freeman & Weiss, *Constructing Free-Energy Approximations and Generalized Belief Propagation Algorithms*, IEEE Trans. IT 2005
>
> 文献：[[Bibliography#^stclere2025autobayes|St Clere Smithe & Perin 2025]] · [[Bibliography#^yedidia2005bethe|Yedidia et al. 2005]]
>
> 理论：[[Factors are Parameterized Statistical Games]] · [[Scalar and Multivariate Energy]] · [[Bethe Free Energy]] · [[Messages are Inversions]]

## 图自由能的边方向

`GaussianFactor` 与 `GaussianPrior` 声明 `Mycelium.uses_cavity == true`：其局部自由能会由传入消息形成联合/后验 Gaussian 信念。图自由能求值若遇到附着的 `Emitting()` 边，会抛出
`ArgumentError`；若该通道还须发送消息，则使用
`Bidirectional()`。允许的边上若缺失消息，局部行为保持不变。见
[[free_energy]] 与
[[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 1. 作为参考 oracle 的角色

`GaussianFactor` 是仓库中第一个无近似地实现完整 `LenticulumCore` 与
`Mycelium` 接口的因子：

1. **开放模型**：`LinearGaussianModel(factor, polarity)`，其中
   $\llbracket c \rrbracket \cong 1$。
2. **精确 Bayesian 求逆**：`ExactInversion()`，其中 `likelihood_message`
   计算无腔似然消息 $\mu_{c \to t}$，`invert` 返回后验
   $c^\dagger_\pi(y) = \pi \odot \mu_{c \to t}$。
3. **双向极性**：`(x = Observed(), y = Unobserved())`（正向推前）与
   `(x = Unobserved(), y = Observed())`（反向似然）都支持。
4. **两套能量空间**：
   - `pointwise_energyspace(f)` 是带
     `pointwise_scalarisation(f) = SquaredNorm(Q⁻¹)` 的
     `EuclideanEnergySpace(nout)`，作用于残差向量 $r = y - Ax - b$。
   - `energyspace(f)` 是
     `GradedEnergySpace((fit, complexity, negentropy))`，并在每个分量上使用线性的 `IdentityScalarisation()`。

## 2. 严格与宽松复合及 Jensen 间隙

在因子信念
$b_c(x, y) \propto \mathcal{N}(y;\, Ax+b,\, Q)\,\mu_{x\to c}(x)\,\mu_{y\to c}(y)$
下，`residual_statistics(f, msgs, ps)` 返回平均残差 $\bar{r}$、残差协方差
$\operatorname{Cov}(r)$ 和因子信念熵 $H(b_c)$。

期望二次拟合项分成两部分：

$$
\underbrace{\mathbb{E}_{b_c}\bigl[\tfrac{1}{2} r^\top Q^{-1} r\bigr]}_{\text{exact (`fit` summand)}}
\;=\;
\underbrace{\tfrac{1}{2} \bar{r}^\top Q^{-1} \bar{r}}_{\text{pointwise at mean}}
\;+\;
\underbrace{\tfrac{1}{2} \operatorname{tr}\bigl(Q^{-1} \operatorname{Cov}(r)\bigr)}_{\text{Jensen gap}}
$$

把迹项放进 `GradedEnergy` 的 `fit` 分量并用线性
`IdentityScalarisation`，`GaussianFactor` 便使复合严格，同时仍通过
`pointwise_energyspace` 与 `pointwise_scalarisation` 暴露逐点残差几何。

## 3. 选择性协方差学习（LP-005、2026-10-26）

`GaussianFactor(...; learn_noise=true)`（`:full` 亦可）添加 `ps.noise`，其中包含精度 Cholesky 的 `log_diagonal` 和打包的严格下三角 `lower` 项：
$Q^{-1}=LL^\top$，在执行下限截断前 $\log\det Q=-2\sum_i\log L_{ii}$。
`learn_noise=:diagonal` 只存储 `noise.log_precision`，即对角精度的对数；
`learn_noise=:isotropic` 则所有维度共用一个项（L8、[[m_steps]]）。`noise` 提供初始协方差，设置时会精确重建该协方差；对角模式下，带非对角项的完整协方差会被拒绝。
`GaussianPrior(:x, μ, Σ; learn_noise=...)` 对 `Σ` 使用相同选项，并保持 `μ` 固定。`noise_covariance(f, ps)` 读取当前协方差；结构体字段仍是初始值。默认参数和固定噪声计算仍遵守原有契约。

`GaussianFactor.energy` 仍是残差。其默认逐点标量化依赖参数，并归结为当前精度的 `SquaredNorm`。`scalar_energy` 仍略去归一化因子。**用自由能训练噪声**：只看拟合项时，它会随协方差增大而下降，因此不能作为噪声似然的合法目标函数。
`local_free_energy` 与 `free_energy` 把 $\tfrac12\log\det(2\pi Q)$ 放进
`complexity`。`GaussianPrior.energy` 已包含其归一化因子，对固定和学得的协方差都继续如此。噪声超先验只进入自由能。这维持了
[[L-ADR-0003 Pointwise energy and free energy are separate levels]] 所述的区分。

无噪声先验时，`eigenvalue_floor`（默认 `1e-6`）以该参数的倒数为界截断精度特征值，等价于为协方差特征值设置下限。对角模式则截断对数精度。初始协方差必须满足下限。这种截断是硬性的，且有折点：饱和特征值的导数为零，优化可能停在那里。完整精度上的
Wishart 先验（`WishartPrecisionPrior(df, scale)`）或对角方差上的独立对数正态先验（`LogNormalVariancePrior(logmean, logstd)`）替代下限。它们的归一化负对数密度进入 `complexity`。密度坐标、数据集重数、公式和 AD 规则见
[[noise]]。

## 4. `likelihood_message` 与 `invert`

在信念传播中，因子到变量的消息必须是**似然**（排除目标变量传入的先验
$\pi$）；而 AutoBayes 定义 10 把透镜求逆 $c^\dagger_\pi(y)$ 定义为**后验**
（含 $\pi$）。`GaussianFactor` 对似然 $\mu_{c\to t}$ 实现
`LenticulumCore.likelihood_message`，并把 `LenticulumCore.invert` 定义为
`Mycelium.combine(π, μ_{c→t})`，从而同时满足两个契约。

## 5. 它做不到什么

- **不支持精度形式（`Q = 0`）的确定性极限。** `Q` 必须严格正定；无噪声的线性等式约束需要非零正则项 `Q = εI`（见 [[constraint]] 中的
  `LinearConstraintFactor`）。
- **先验均值固定。**协方差学习不把 `GaussianPrior.μ` 变成参数。
- **AD 覆盖。**ForwardDiff 与 Zygote 已在 CPU 上测试，固定信念下自由能的参数梯度也已在设备数组上测试（`free_energy_gradient`、
  `test/device_gradients.jl`、Q53）；设备上的消息重放和高阶 AD 尚未验证。设备有限差分会被拒绝。

## 6. 实现困难

- **非正常反向消息。**$A$ 的行少于列（$n_{\text{out}} < n_{\text{in}}$）或秩亏时，反向精度 $A^\top (Q + S_y)^{-1} A$ 正半定但奇异。消息会被声明为非正常（`GaussianBelief(η, Λ, true)`、`_rank_deficient`），但舍入可能使这种精度的 Cholesky 分解有时成功，接收方于是会用 $1/\varepsilon$ 阶的协方差计算。收到部分平坦消息的因子不会将其转换成矩；见下面 "Improper
  inputs"。
- **`residual_statistics` 中的钳制通道（`DiracBelief`）。**`DiracBelief` 具有无穷精度，不能转换成典范参数 `(η, Λ)`。`residual_statistics` 因此按 `(xd, yd)` 的四种组合显式分支，将钳制通道代入仿射偏移，而不是加进联合精度矩阵。

## 7. 博弈级熵与源透镜

`entropy` 返回能量空间的一个元素
`GradedEnergy((fit = 0, complexity = 0, negentropy = H))`；`free_energy` 减去它，因此其 `negentropy = -H`。约束、非线性与似然因子遵循同一约定。
`GaussianPrior` 也是源透镜（`assemble`）：其 `likelihood_message` 是源
Gaussian，`invert` 将它与腔组合，其逐点能量是分级负对数密度（二次拟合；
Gaussian 归一化因子作 `complexity`）。这两点由 `check_factor_conformance`
检查（`lib/LenticulumCore.jl/test/support/factor_conformance.jl`）。

相关：[[constraint]]、[[nonlinear]]、[[likelihood]]、[[beliefs]]

## 可选参数 AD（LP-002、2026-10-26）

固定噪声时，`energy_jacobian(...; wrt=:ps, ad)` 和 `energy_gradient` 对残差及其固定精度范数求导。对于固定噪声下的 Dirac 端点信念，`free_energy_gradient`
具有相同的参数导数：归一化因子是常数，且熵为零。学习噪声时，两个梯度相差归一化因子和可选超先验，已在 `test/learnable_noise.jl` 中对照有限差分检查。
ImplicitLayers AD 测试用 ForwardDiff 和 Zygote 对照 `-(x' ⊗ I)`、`-I` 和精度加权残差梯度检查这些事实。顶层测试套件也检查相应的有限差分参考结果。固定 `Q` 时的精度由 `inv(Symmetric(Q))` 形成，避免 Zygote 下会原地修改的 Cholesky 求逆路径。`test/learnable_noise.jl` 还覆盖 Dirac/Gaussian 端点全部四种组合下学习协方差的局部自由能，以及 `GaussianPrior` 上的传入 Gaussian 信念。学习路径用矩阵逆和矩阵对数行列式计算后验统计，避免 Zygote 中会原地修改的 Cholesky
求逆与不支持的对称分解路径。矩阵求逆的导数尚未验证。

## LP-011 实现（2026-10-27）

函数式调度消息使用矩阵逆，而不是会原地修改的 Cholesky 求逆；普通消息传递保持原有算术。联合块精度的组装现在会拼接类型提升后的数值块，从而允许 ForwardDiff/Zygote 下出现活动的 Gaussian 腔精度。梯度测试将完整有限树重放与闭式边际似然导数比较，并单独推导旧的固定腔局部后验导数；后者不是真正的 EM M 步。（自 LP-020 起，对角默认值改为保持因子信念固定，相应的导数才是真正的 EM M 步导数。）

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、开销与不支持的组合在
[[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。

## LP-002 批 B 重放上下文（2026-10-27）

私有梯度消息钩子现在以选定的 AD 后端作为第一个参数。
GaussianFactor、GaussianPrior 与 GaussianComposite 保持其现有函数式消息公式，并转发该常量上下文。首次完整运行顶层测试套件时发现，保留旧签名会绕过这些方法，并使普通 Cholesky 求逆消息在 Zygote 下被追踪进 LAPACK。更新这三个特化后，恢复了既定的矩阵逆重放路径，且不改变普通推断的算术。`test/gradient_couplings.jl`
与闭式结果对照，检查 Gaussian 边际似然梯度，并测试坍缩复合；未添加稠密 Gaussian 的设备端分解。

## 混合输入（2026-10-31）

输入为由 Gaussian 组成的 `MixtureBelief` 的消息过去会因 `MethodError` 失败：
`_moments` 没有对应的方法。现在会在运行 Gaussian 公式前，将混合**坍缩为总体均值和协方差**（`moment_match`）。这覆盖 `GaussianFactor`、
`LinearConstraintFactor` 和线性化因子，因为它们都经 `_moments` 读取输入。这是假设密度滤波，不是精确消息传递。线性因子在具有 $K$ 个分量的输入下，其精确消息本身也是具有 $K$ 个分量的混合；有多个混合输入时，分量数会相乘。坍缩后的消息仅对坍缩后的输入精确。近似带来的开销在实验 E6 中测量（[[Composing Stochastic Factors]]；分支 `experiment-qm` 上的
[`examples/factorial_inference.md`](https://github.com/MathStruct/Lenticulum.jl/blob/experiment-qm/examples/factorial_inference.md)）。第一次使用场景是切换因子（二元结果）向求和节点供消息，此时精确消息会有 $2^{L-1}$ 个分量。

## 因子信念保持固定（LP-020、2026-11-01）

图参数梯度对每个因子的自由能求导时，保持因子信念固定，而不是保持其传入消息固定。这是信念传播不动点处 Bethe 自由能的包络梯度（[[free_energy]]，"Fixed
beliefs, not fixed messages"；[[LP-020 The fixed-message parameter gradient is not the free-energy gradient]]）。Mycelium 要求提供两个方法：
`factor_belief` 和 `belief_free_energy`。本文件为 `GaussianFactor` 和
`GaussianPrior` 实现它们。`constraint.jl`、`switching.jl` 和
`composition.jl` 也为各自的因子实现它们。

**一套构造适用于所有这些因子。**这些因子各有权重 $W$（$Q^{-1}$ 或先验的精度）的仿射残差 $r = \sum_i R_i x_i + r_0$：

| 因子 | 块 $R_i$ | $r_0$ |
|---|---|---|
| `GaussianFactor` | $R_x = -A$、$R_y = I$ | $-b$ |
| `GaussianPrior` | $I$ | $-\mu$ |
| `LinearConstraintFactor` | $A_i$ | $-c$ |
| `SwitchingConstraintFactor` | $A_i$ | $-b_k$，每种结果一列 |

`_affine_gaussian_belief` 将点通道移入 $r_0$，并构建其余通道的联合分布：
$\Lambda = G^\top W G + \operatorname{blockdiag}(\Lambda_i)$，
$\eta = \operatorname{vcat}(\eta_i) - G^\top W r_0$，其中 $G$ 由非点通道的块组成。它返回 `FrozenGaussianBelief`（点、均值、协方差、熵，以及切换因子的结果后验）。`_frozen_residual` 会在该信念下，用当前参数重新计算残差均值 $G m + r_0$ 和协方差 $G \Sigma G^\top$。每个 `belief_free_energy` 随后应用相应因子自己的
`(fit, complexity, negentropy)` 公式，只有 `negentropy` 保持常数。

**它不支持什么。**混合消息会像因子自身的消息一样坍缩到其矩，因此使用混合输入时，冻结信念也是坍缩后的信念。先验均值不是参数，所以只有可学习的噪声会变化。

## 非正常输入、拆分（2026-11-02）

`_split_moments(b, n)` 将输入拆成 `(mean, covariance, N)`：一个 Gaussian
部分，以及使其平坦的方向，即 `N` 的列（没有则为 `nothing`）。`_moments` 保持不变，仍服务于
`GaussianFactor`、复合因子和非线性因子；只有关系因子（`LinearConstraintFactor`、`SwitchingConstraintFactor`）读取拆分。正常
Gaussian 走与 `_moments` 相同的路径；`isproper` 不可微，所以正常输入的微分代码不变。理论与容差见 `constraint.md` §4.1。

自 2026-11-10 起，非正常输入的拆分结果是一个
`LenticulumCore.ExtendedGaussian`（`_improper_split` 调用 `extended`，后者具有相应文档所述的容差和拒绝行为）：均值和协方差取自其 Gaussian 部分，`N` 则是其平坦方向的标准正交基。关系因子仍使用元组计算；自 2026-11-11 起，它们也接受扩展 Gaussian
作为输入（见下文）。

**`GaussianFactor` 接受部分平坦输入（2026-11-10）。** `GaussianFactor` 表示关系 $-Ax + y = b + \varepsilon$，是 `LinearConstraintFactor` 的双通道情形。当输入在某些方向有信息，而在另一些方向平坦（`_partly_flat`：具有非零精度、被声明为非正常或奇异的 Gaussian）时，`_message` 调用 `_flat_message`，后者将关系和输入的拆分传给 `_linear_message`。正常输入走旧路径，算术相同。`NonlinearFactor`
则通过其局部线性模型，对 `y` 上的部分平坦输入做同样处理。全平坦输入（无消息）仍返回 `TrivialBelief()`。

在此以前，向量状态仅部分被观测的链（只有位置观测的 Kalman 平滑器）会抛出
`belief_mean needs a proper belief`；否则，若舍入让秩亏精度的 Cholesky 分解通过，则会返回错误的边际且不报错（$H = [0.1\ \ 0.3]$ 时，$x_0$ 的均值偏离
0.049）。`test/gaussian_oracle.jl` 将带矩形系数的随机树和该平滑器与稠密联合求解比较（[[LP-024 Findings of the review of 2026-11-09]]）。

**检查的开销。**两项检查都在每条消息上运行。`_partly_flat` 包含一次 `isproper`
（对称性测试和对输入精度的一次 Cholesky 分解）：维数 2 时为 0.19 μs，维数 6 时为
0.41 μs；前向消息则分别为 1.6 和 3.8 μs。`_rank_deficient` 在每条反向消息上对
`A` 做一次 SVD：分别为 0.71 和 2.6 μs；整条消息则为 2.4 和 6.6 μs。它最初调用
`_projected_rank(A, A)`；该调用会计算两次奇异值，该检查的耗时是反向消息的一半（`bench/gaussian_message_cost.jl`，2026-11-10，五次运行、每轮 20 000 次调用，取耗时最短的运行，同一台机器）。`A` 是参数，因此可以按参数树缓存秩。

自 2026-11-12（I18）起，它按数组缓存。
`_rank_deficient(A::Matrix{Float64})` 把答案存进以 `objectid(A)` 为键的
缓存。每个条目保存数组的弱引用、数组副本和答案，仅当引用仍指向 `A` 且副本仍与当前数组相等时才使用；因此，若标识符被复用或数组被原地修改，就会重新计算。缓存由锁保护，并在达到 4 096 条时清空。缓存命中耗时 21 ns，而维数 2 时的 SVD 为 0.63 μs（Chairmarks、同一台机器）。`bench/gaussian_message_cost.jl`（如推断中那样复用一个 `A`）现在给出：维数 2 时，前向 0.95 μs、反向 1.06 μs；维数 6 时，分别为 2.82 和 2.94 μs，
`_rank_deficient` 则为 0.02 和 0.03 μs。其他元素类型（对偶数、`Float32`）和设备数组每次都执行 SVD（`_rank_deficient_svd`）。这是全局缓存，而不是图中的缓存，因为 `factor_message` 看不到图，也看不到因子在其中的位置。会创建新数组的参数更新起初会未命中，并重新填充缓存。同一改动还使 `_moments` 对输入精度只分解一次，而不是两次（`LenticulumCore._mean_cov`；LenticulumCore 的
`gaussian_belief.md`，"Per-message costs"）。在 `test/i18.jl` 中测试：2 000
次调用与 SVD 比较，并覆盖原地修改、缓存已满、数组被丢弃、植入的过期条目，以及多个线程发出的
4 000 次调用。由 Mistral 评审（[[LP-026 Findings of the review of I18]]）。

**构造器接受在舍入误差内对称的协方差**（`LenticulumCore._nearly_symmetric` 的容差），并使用其对称部分。复合因子坍缩后的噪声为 $B Q_a B^\top + Q_b$，它并非精确对称；当 $Q_a$ 非对角时，精确对称性检查在大多数参数下都会拒绝它。

## 扩展 Gaussian 输入（2026-11-11）

每个关系因子都接受 `LenticulumCore.ExtendedGaussian` 作为输入——即
`HardConstraintFactor` 发送的形式，也是 Mycelium 的 `combine` 由该输入构造的形式。此前，传给 `GaussianFactor`、`LinearConstraintFactor`、`SwitchingConstraintFactor`
或 `NonlinearFactor` 的扩展 Gaussian 会抛出
`MethodError: no method matching _moments(::ExtendedGaussian, ::Int64)`，因此硬关系不能与它们共享变量。现在由四个方法处理：

- `_split_moments(b::ExtendedGaussian, n)` 返回 `(μ, Σ, D)`，即该输入自身的表示：这个元组本来就是该对象。`Σ` 可沿硬方向奇异；每个关系因子的噪声都正定，因此残差度量 $Q + \sum_i A_i S_i A_i^\top$ 保持正定。
- `_moments` 接受没有平坦方向的扩展 Gaussian（其 `μ`、`Σ`），或处处平坦（无信息）的输入；若输入部分平坦，则抛出异常，因为经过 `_partly_flat` 后没有调用方会到达这里。
- `_partly_flat(b::ExtendedGaussian)` 只要存在**任何**平坦方向就为真，即使处处平坦也如此，因此 `GaussianFactor` 会精确计算该消息。当 $n_{\text{in}} < n_{\text{out}}$ 时，$x$ 上处处平坦的输入仍会确定 $y$ 在
  $\operatorname{range}(A)$ 之外的分量，最多相差噪声。`TrivialBelief()` 输入（无消息）仍走旧捷径——返回 `TrivialBelief()` 并丢失该信息——直到 P3（见下文 "No input on x"）。
- `_canon(b::ExtendedGaussian, n)` 用于自由能，经由 `GaussianBelief(b)` 转换：平坦方向上的精度为零；若存在硬方向，则抛出 `ArgumentError`，因为硬方向没有典范形式（功能待办中
  熵对应的行）。`_mf_split` 将其用于平均场节点。

这一步没有改变消息；下一节才会改变。

**测量**（`test/extended_inputs.jl`）：对于带随机扩展 Gaussian 输入的
`LinearConstraintFactor`（输入混合了平坦、硬和 Gaussian 方向；80 个因子，每个因子有 2–3 个维数为 1–3 的通道和 1–3 个方程；共 208 条消息），以及两个方向上的 `GaussianFactor`
（60 个因子、120 条消息），结果都与使用相同正定噪声的 `HardConstraintFactor` 一致；后者是一条独立路径（前推和原像），绝对误差不超过 $10^{-7}$，相对误差不超过 $10^{-9}$。对全部四个关系因子，以点、正常或非正常 Gaussian 给出的输入，与同一输入经 `extended(b)` 给出的形式产生相同消息（40 次试验、279 项检查）。先验、`GaussianFactor` 和
`HardConstraintFactor` 组成的树（20 个随机实例）在树调度的 `infer!` 下，匹配按关系条件化的稠密 Gaussian。在改动前的代码上运行时，第一个测试集会因上述
`MethodError` 失败。

**盘子中（P4、2026-11-16）。**盘中的扩展消息会堆叠为 `VectorBlock`
（`belief_block`），其 `_block_parts` 为 `nothing`，因此
`LinearConstraintFactor` 和 `SwitchingConstraintFactor` 的块方法走逐副本路径；`GaussianFactor` 没有块方法，则总是走该路径。
`test/extended_plates.jl`：包含四个副本的盘，每个副本带一个观测、一个 `GaussianFactor` 和一个硬关系（10 个随机实例，硬消息到达 `GaussianFactor`），匹配每个副本按其观测和关系条件化的稠密 Gaussian，绝对误差不超过 $10^{-7}$，相对误差不超过 $10^{-9}$；包含五个副本的盘中，每个 `LinearConstraintFactor` 都收到扩展输入（8 个实例），所得消息与逐个发送同一任务所得的消息相比，误差不超过 $10^{-8}$，每个副本的边际与其自身图上的结果相比，误差不超过 $10^{-10}$。没有代码改动：逐副本回退本来就正确，只缺少测试。

路上发现的两个限制已在该文件中标记为 `@test_broken`：

- 硬关系也到达的变量上的 `SwitchingConstraintFactor`：其混合消息（或
  `ExpectationPropagationRule` 下腔的 EP 投影）在 Mycelium 的混合乘积中与扩展消息相遇，而该乘积对扩展分量没有规则（`ArgumentError: no product rule for mixture components`），盘中和单图中都会如此。P27（2026-11-17）已完成：见 Mycelium `gaussian.md` 的 "Mixtures meeting
  extended Gaussians"；`test/mixture_extended.jl` 与结果枚举对照检查；
- 在 ForwardDiff 和 Zygote 下，穿过 `HardConstraintFactor` 的耦合重放（带 `schedule` 的 `free_energy_gradient`、`ExactCoupling` 边）：硬因子的输入带对偶数（上游 $A$ 的导数），而 `ExtendedGaussian` 只能持有
  `AbstractFloat`；在 Zygote 下，`_independent_join` 会收到元组。参考差分与稠密模型的 $-\log Z$ 相比，误差不超过 $10^{-9}$（5 棵随机树、临时探针，不是测试）。这是 P4 中 AD 部分的限制，仍未解决。

未检查：`NonlinearFactor` 在部分平坦腔下的扩展输入；`_expansion` 会经 `_moments` 拒绝这类输入。

## x 上无输入（P3、2026-11-17）

**理论。**对 $x$ 一无所知时，关系 $y = Ax + b + \varepsilon$ 仍包含关于 $y$ 的信息：在平先验下积分掉 $x$（取 $\mathcal N(0, \tau I)$ 的 $\tau \to \infty$ 极限）后，$y$ 沿 $\operatorname{range}(A)$ 平坦，而在其外为 Gaussian。设 $U$ 为 $\operatorname{null}(A^\top)$ 的标准正交基，消息为

$$
\Lambda = U (U^\top Q U)^{-1} U^\top, \qquad \eta = \Lambda b,
$$

其秩为 $n_{\text{out}} - \operatorname{rank}(A)$：只要 $A$ 不满行秩，该消息就有信息，例如所有满足 $n_{\text{in}} < n_{\text{out}}$ 的 $A$。$y$ 上没有输入时，反向消息恰好是 `TrivialBelief()`，因为 $A$ 的每一列都可达。

**实现。**两个改动。

- `_message` 和 `_gradient_message` 在输入不携带信息（无消息、`TrivialBelief()`、零精度，或每个分量都不携带信息的混合——
  `_moments` 现在将其报告为无输入，而不是传给 `moment_match`）时，通过
  `_no_input_forward` 发送前向消息，后者走关系因子的平坦路径（`_flat_message`、
  `constraint.md` §4.1；`_split_moments` 已将这种输入变成
  `_flat_part(n)`）。对于满秩方阵 $A$，缓存的秩测试会直接返回
  `TrivialBelief()`，不经平坦路径。之前这些输入返回
  `TrivialBelief()`；处处平坦的 `ExtendedGaussian` 已经走平坦路径，因此
  "无信息"的两种形式现在一致。
- 在图中，如果没有输入携带信息，Mycelium 就不会调用因子，除非因子支持由此产生的极性（`_make_plan`、`passing.jl`）：$x$ 为 `Latent()`，$y$ 是目标。因此
  `GaussianFactor` 现在支持该极性（并列入 `supported_polarities`），就像
  `LinearConstraintFactor` 支持具有一个目标的每种极性。镜像情形——$y$ 为隐变量，
  $x$ 为目标——仍不支持：其消息是 `TrivialBelief()`，而 Mycelium 反正也会发送这条消息。

**测量**（`test/p3_no_input.jl`）：80 个随机因子，
$n_{\text{in}}, n_{\text{out}} \in 1{:}4$ 且秩随机（包括秩亏情形），空输入有七种形式（其中两种是混合，评审前会在 `moment_match` 中抛出，[[LP-048 Findings of the review of P3]]），分别测试 `factor_message` 和 `_gradient_message`：共 1 120 条消息，全部等于上述闭式（通过扩展消息的 `GaussianBelief` 转换），相对误差不超过 $10^{-8}$；$U$ 为空时精确返回 `TrivialBelief()`。对于 $x$ 上没有其他因子，且包含一个
`GaussianFactor` 和 $y$ 上先验的图（20 个实例、$n_{\text{in}} < n_{\text{out}}$），树调度 `infer!` 下 $y$ 的边际匹配 `BigFloat` 中 $x \sim \mathcal N(0, \tau I)$、$\tau = 10^{30}$ 的稠密后验，相对误差不超过 $10^{-8}$。改动前，这 20 个边际全都只是先验。

**对现有调度的改变。**在调度的第一轮中，输入尚无消息的 `GaussianFactor`
现在会在 $A$ 不满行秩时向 $y$ 发送有信息的消息，原来发送 `TrivialBelief()`。树的不动点不变（后面的消息会替换它）；环状调度可能走不同路径到达其不动点（这是预期，尚未测量）。加入该改动后，整个 Lenticulum 测试套件通过，唯一必须修改的断言是 `GaussianFactor` 的极性计数（2 → 3，见 `runtests.jl`）。

**不支持的情形。**无输入时，`NonlinearFactor` 会针对其在 `x0` 处的线性化发送这条消息，没有 `x0` 时发送 `TrivialBelief()`（P28，见 [[lib/Lenticulum.jl/src/nonlinear|nonlinear]]
"No input on x"）。空输入的 `GaussianFactor` 盘尚未测试（它没有块方法，因此副本逐个处理）。$x$ 无信息时，`GaussianFactor` 的自由能未覆盖（平坦边际没有熵；功能待办中熵对应的行）。

## 非正常消息作为扩展 Gaussians（2026-11-11）

秩测试发现某些方向平坦的似然消息会以 `ExtendedGaussian` 的形式返回，沿
$\operatorname{null}(\Lambda)$ 平坦，而不是带 `improper = true` 的
`GaussianBelief`（`_likelihood_message`）。这覆盖 `GaussianFactor` 和
`NonlinearFactor` 局部线性模型在 $A$ 秩亏时的反向消息，以及
`LinearConstraintFactor` 的消息（也来自 `MeanField()` 节点，它们共享
`_linear_message`）；这里要求投影 $A_t$ 秩亏。正常消息保持 `GaussianBelief`。秩测试仍像以前一样判断是否平坦，转换使用 `LenticulumCore.extended`，因此平坦方向是在 $\Lambda$ 自身的容差下确定的方向。

**标志留在哪。**四条路径仍返回 `GaussianBelief(η, Λ, true)`：

- ForwardDiff 路径，值为对偶数。`_likelihood_message` 检查 η 和 Λ 的元素类型（自 P1 起会同时检查两者），因为扩展形式需要特征分解，而后者没有适用于它们的方法；
- `_gradient_message`，即调度 AD 的函数式消息；
- 盘的块消息（`factor_messages`、`GaussianBlock` 的 `improper` 向量）；
- `SwitchingConstraintFactor` 混合消息的分量，Mycelium 的混合乘积会按似然对其加权。

标志仍然保留（2026-11-11）：`ExtendedGaussian` 只能持有 `AbstractFloat` 值，而查找平坦方向所需的特征分解没有适用于对偶数的方法；盘块跨副本共享一个 $\Lambda$，混合权重则依赖典范形式的常数。带标志的典范形式服务于 AD、批处理和混合；扩展形式是精确的宿主形式，也是唯一带硬方向的形式。两者之间的转换自 2026-11-12 起接受测试（P1，见下一节）。

**下游的变化只有三个测试。**加入该改动后运行测试，VariationalDiffusion 通过，
Lenticulum 套件恰在两处失败，两个测试都读取旧表示：平滑器测试断言
`msg.improper`，`test/extended_inputs.jl` 的比较辅助器读取 `η`。当时未运行的 AlgebraicFactors 有第三个：其多项式测试通过 `η` 和 `Λ` 与
`LinearConstraintFactor` 的消息比较，现在先用 `GaussianBelief` 转换扩展 oracle 消息（2026-11-11 发现）。这些消息的每个消费者都已接受扩展
Gaussian：`combine`、存储器的距离和阻尼、关系因子的输入，以及自由能。
`test/gaussian_oracle.jl` 中带矩形系数的随机树仍匹配稠密联合求解、边际和自由能，反向边上带这些消息：其第一个测试集中，336 条似然消息中有 152 条是扩展 Gaussian（2026-11-11 统计过一次）。
`test/extended_inputs.jl`、"improper messages are extended Gaussians"：在带秩亏 $A$ 的 60 个随机因子上，反向消息恰沿 $\operatorname{null}(A)$ 平坦，在该子空间之外，精度和 $\eta$ 符合典范公式，误差不超过 $10^{-7}$；满秩方阵 $A$ 仍会产生正常 `GaussianBelief`，对偶数则保留标志。

## 两种形式相遇处（P1、2026-11-12）

一条边上的平坦似然在值路径中使用 `ExtendedGaussian`，在 ForwardDiff 下使用带标志的
`GaussianBelief`。`test/forms_crossing.jl` 检查这些转换，Mycelium 的
`test/forms_crossing.jl` 检查其信念接口的转换：

- **对偶路径对值路径。**对于 `GaussianFactor` 和 `LinearConstraintFactor`，每个参数沿一个方向移动（系数沿保持其秩的方向移动）；对于三个关系因子，则只有 $\eta$
  移动（`b`、`c` 或输入均值；`A` 是普通 `Float64`）。此时对偶消息带标志，由 `extended` 读回的值与值路径的消息相同，其导数是典范形式下值路径的中心差分（100 例、761 项检查，$h = 10^{-4}$ 时误差不超过 $10^{-5}$；在 $h = 10^{-6}$ 时，一个带饱和 `tanh` 的案例——消息具有 $10^9$ 阶方差——由于扩展形式与典范形式之间往返转换的舍入而偏离
  $7.6 \cdot 10^{-5}$，而非对偶路径本身的误差；对偶路径与自身取值的中心差分相差不超过
  $3 \cdot 10^{-11}$）。
- **一条拆分规则。**对带标志信念和 `extended(b)`，`_split_moments` 在均值、协方差和平坦子空间上一致，覆盖正常、带标志、带标志但满秩，以及零精度的情形（100 例）。
- **穿过推断。**在 $A$ 秩亏的 `GaussianFactor` 树上，$x$ 的边际均值对 `b` 的
  `ForwardDiff.derivative` 等于稠密联合的闭式 $-K b_1$（10 个随机实例）。

**它发现的问题。**`_likelihood_message` 曾只按 `eltype(Λ)` 决定使用哪种形式。只有 $\eta$ 是对偶时——`b`、`c` 或观测的导数就是这种情形——$\Lambda$ 是
`Float64`，而对偶 $\eta$ 的扩展形式仍被构造，抛出
`MethodError: no method matching svd!(::Matrix{ForwardDiff.Dual...})`。因此自扩展消息出现（2026-11-11）起，`b` 的 ForwardDiff 导数穿过秩亏反向消息就会抛出：在修复前的代码上运行，推断测试集的全部 10 个实例都会出错（`GaussianFactor`；其他因子共享 `_likelihood_message`，未单独运行）。现在会检查两种元素类型。Mycelium 的 `damp` 在混合对上曾是静默空操作，Mistral
的评审发现，变量同时收到带标志的对偶消息和普通扩展消息时 `combine` 会抛出，例如变量上有两个秩亏因子，其中一个被求导（Mycelium 的 `gaussian.md`、"Extended
Gaussians"；[[LP-028 Findings of the review of P1]]）。推断测试集用 $x$
上的两个因子覆盖该案例（40 项检查）。

**这里发现的已知限制**都已被 P21 关闭（见下一节）：带标志的对偶消息进入关系因子的平坦输入路径过去会抛出 `MethodError`，`NonlinearFactor` 在对偶展开点处的反向消息过去也会如此。

## 平坦路径上的对偶输入（P21、2026-11-16）

带标志输入 $(\eta, \Lambda)$ 经 `_split_moments` 进入关系因子的平坦路径（`_flat_message`、`_linear_message`）：均值为 $\Lambda^+\eta$，协方差为
$\Lambda^+$，二者位于 $\operatorname{range}\Lambda$ 上；另一部分是 $\operatorname{null}\Lambda$ 的标准正交基
$N$。值路径把它构造为 `ExtendedGaussian`，其类型只能持有浮点数，因此传入对偶
$\eta$ 时会抛出异常。

**理论。**$\Lambda$ 不依赖参数时，$N$ 和 $\Lambda^+$ 也不依赖；拆分的导数是 $(\Lambda^+\dot\eta, 0, 0)$，平坦路径之后的每一步（残差度量 $T$、投影秩）只依赖 $\Lambda$、因子的系数和输入的协方差。因此，只有 $\eta$ 对偶时，平坦路径对这些对偶分量是线性的，将它们带过
$d = c - \sum_i A_i m_i$ 就能得到精确导数。这是对 `b`、`c` 或观测求导的情形（反向消息的精度 $A^\top R^{-1} A$ 不依赖它们）。

**实现。**`_improper_split` 将带对偶元素类型的输入送给
`_improper_split_dual`，后者对 $\Lambda$ 的取值作拆分（`stop_gradient`），经由 `LenticulumCore._flat_split`——这是 `extended` 现在也使用的规则（一条规则、一个容差）。它接受浮点的 $\Lambda$，或其偏导全零的对偶形式（例如整个参数向量被转换为对偶时），否则抛出 `ArgumentError`。`_jacobian`（`nonlinear.jl`）按提升后的元素类型分配内存，其步长 $h$ 取自值，因此在对偶展开点处，Jacobian 的偏导是
$f$ 导数的中心差分；给定的 `jacobian` 函数转换为提升后的类型，而不是
`Float64`。

**它不支持什么。**$\Lambda$ 带导数的平坦输入（上游对偶系数，如对 $A$ 求导）会移动其平坦方向；P25 处理这种情况（见下一节）。$\eta$ 沿
$\operatorname{null}\Lambda$ 的偏导会被直接丢弃，而不报错（均值是 $\Lambda^+\eta$）：这种输入会一阶离开 $\operatorname{range}\Lambda$，而值路径在每个 $t \ne 0$
都会拒绝它。因子自身的消息不会这样（$\eta = A^\top R^{-1}(m - b)$ 对每个 $t$ 都留在
$\operatorname{range} A^\top R^{-1} A$）；手工构造的消息可以这样（在评审探针中见过，但未测试）。尚未测试：`Unscented` 方法自身的平坦输入情形。

**遇到的困难。**范围检查
$\lVert N^\top\eta\rVert \le \sqrt{\epsilon}\,\lVert\eta\rVert$ 在对偶数上返回 false：$N^\top\eta$ 的某个分量值恰好为 $0$ 但偏导非零，会使 `LinearAlgebra.norm` 返回
`NaN`（其缩放计算会用 $0$ 除 $0$）。现在改为检查 $\eta$ 的值。

**测试**（`test/forms_crossing.jl`；oracle 是 $t$ 和 $t \pm h$ 处的值路径，以典范形式读回）：平坦源（秩亏反向消息，其 `b` 移动）分别进入 `GaussianFactor`
的前向和反向路径，以及三通道 `LinearConstraintFactor`；共 90 个随机实例，一半的 $\Lambda$ 使用偏导全零的对偶数，值误差不超过 $10^{-7}$，导数误差不超过 $10^{-5}$，平坦、正常和平凡结果都已覆盖（614 项检查）。平坦输入进入 `SwitchingConstraintFactor` 的连续通道（混合）和结果；另向同一个 `LinearConstraintFactor` 输入两个平坦输入
（271 项检查，评审后添加，[[LP-038 Findings of the review of P21]]）。另有一个推断，其中平坦消息穿过关系因子；对其边际均值求 `ForwardDiff.derivative`，共 15 个实例（30 项）；对偶展开点处的 `NonlinearFactor`、`Linearization` 和
`Unscented`，覆盖有限差分和给定 Jacobian，40 个实例（160 项）。在修复前的代码上运行时，前两个抛出 `MethodError`（对偶的 `svd!`），第三个抛出 `Float64(::Dual)`（P1 的
`@test_broken` 案例）。

## 移动的平坦方向（P25、2026-11-16）

在 ForwardDiff 下，当带标志输入的精度 $\Lambda$ 的元素为对偶数（上游对 $A$ 求导：反向消息的 $A^\top R^{-1}A$），或进入残差度量的系数或协方差的元素为对偶数时，平坦路径的平坦方向会移动。两者都需要对偶数的分解：拆分中 $\Lambda$ 的特征分解，以及残差度量中 $B = L^{-1}G$ 的 SVD（`_residual_metric`，以及切换因子的
`_residual_metric_logdet`；它还需要
$\log\operatorname{pdet}(B^\top B)$）。

**理论。**秩保持不变时，这些量是光滑的，其导数可由值处的分解得到，无需微分特征向量或奇异向量，如 P26 对聚类联合精度所做的（[[lib/Mycelium.jl/src/cluster|cluster]]，"Flat
directions under a derivative"）。对于具有零空间 $N$ 和切向 $D$ 的
$\Lambda = U\lambda U^\top$：

$$
U(\varepsilon) = U + \varepsilon NN^\top DU\lambda^{-1}, \qquad
N(\varepsilon) = N - \varepsilon U\lambda^{-1}U^\top DN, \qquad
\Lambda^+(\varepsilon) = U(\varepsilon)\,(U^\top\Lambda U)^{-1}\,U(\varepsilon)^\top ,
$$

一阶项是 $-\Lambda^+D\Lambda^+ + NN^\top D\Lambda^{+2} + \Lambda^{+2}DNN^\top$，即常数秩处伪逆的导数。均值是
$\Lambda^+(\varepsilon)\eta$。对于具有左补 $W$ 的 $B = U_rSV_r^\top$：
$W(\varepsilon) = W - \varepsilon (B^+)^\top D^\top W$ 在一阶张成
$\operatorname{range}B(\varepsilon)$ 的补空间并保持标准正交（$B^+W = 0$），且
$d\log\operatorname{pdet}(B^\top B) = 2\operatorname{tr}(B^+D)$。度量
$T^\top T$ 只涉及 $WW^\top$，因此基的选择无关紧要。秩恰好能在
$L^\top DR = 0$ 时一阶保持不变，其中 $L$、$R$ 是值处的左右零空间（对于 $\Lambda$，有
$N^\top DN = 0$）；否则，平坦方向极限在两侧会丢失不同的常数，消息没有导数。

**实现。**`_improper_split_dual` 将带非零偏导的 $\Lambda$ 送给
`_moving_flat_split`，`_residual_metric` 则从 `_range_complement` 取其补；两者在 `LenticulumForwardDiffExt` 中都有适用于浮点一阶对偶的方法。这些方法按值路径的规则在值上决定秩（`_flat_split` 的容差、`_range_svd` 的），只要某个偏导
$k$ 满足
$\lVert L^\top D_kR\rVert > \sqrt{\epsilon}\max(\lVert D_k\rVert_\infty, s_{\max})$，
就拒绝该切向，并用 $D = M - M_0$（值为零的对偶）构造上述公式。回退情形（嵌套对偶、其他数值类型）会抛出 `ArgumentError`；`_range_complement` 的回退起初缺失，嵌套对偶会碰到 `svd` 的 `MethodError`
（[[LP-042 Findings of the review of P25]]）。

**它不支持什么。**只在二阶改变秩的切向会通过检查，并在值不连续处得到常数秩导数。反向消息本身就是这种情形：满足 $AN = 0$ 的
$\Lambda = A^\top R^{-1}A$ 总有 $N^\top DN = 0$，因此，那些仍取秩亏值的对偶 $A$
（例如从秩亏 $A_0$ 出发的 $A = A_0 + tE$）不会被拒绝，如 P26（在临时探针中以
$A_0 = 0$ 见过，不在套件中）。Zygote 未覆盖（`_complement` 保持不可微，
P23）。高阶导数会被拒绝。

**测试**（`test/forms_crossing.jl`、"P25: …"；oracle 是 $t$ 和 $t \pm h$
处的值路径）：反向消息的 $A(t)$ 保持秩，而其值域、零空间或两者移动；将该消息分别送入
`GaussianFactor` 的前向和反向路径、三通道 `LinearConstraintFactor`、
`SwitchingConstraintFactor` 的连续通道和结果，再向同一个
`LinearConstraintFactor` 输入两个这样的消息；另测因子系数为对偶数的固定平坦输入。平坦、正常、平凡、混合和类别消息都已覆盖（281 项检查）。拒绝与恒等式：带 $N^\top DN$ 部分的切向被拒，没有该部分的被接受；$N(\varepsilon)$ 标准正交，且
$\Lambda(\varepsilon)N(\varepsilon) = 0$ 一阶成立；嵌套对偶被拒（拆分中和
`_range_complement` 中）；被切向分开的两个相等的列所组成的 $B$ 被拒，保持平行的被接受；$\log\operatorname{pdet}$ 与中心差分比较（200 项检查）。在 P25 之前的代码上运行时，第一个测试集会抛出（拆分的 `ArgumentError`、对偶的 `svd`）。原来的 P21
`@test_broken` 是其中一个案例。

## 混合输入下的自由能（LP-130、2026-12-31）

`GaussianPrior` 或 `GaussianFactor` 收到 `MixtureBelief`（来自 `RegimeFactor` 或 `SwitchingConstraintFactor`）时，其信念是混合，而混合的熵没有闭式。其局部自由能以及图的 `scalar_free_energy` 曾从 `_canon` 抛出 `MethodError`。现在改为抛出指明解决办法的 `ArgumentError`：`cluster` 将该因子与切换因子连入同一个聚类，聚类的自由能会枚举结果。关系因子若会把混合坍缩到其矩，仍会像以前一样在 `_canon` 前完成。测试：`test/lp130.jl`。

## 带硬输入的自由能（2026-11-11）

来自 `HardConstraintFactor` 的消息可以有硬方向：关系会沿这些方向固定变量。
`GaussianFactor`、`GaussianPrior` 和 `LinearConstraintFactor` 的自由能接受这种消息。它们会像替换点那样代入并消去硬方向（`_reduced_relation`、
`constraint.jl`）：输入变为 $x = x_0 + U s$，其中 $U$ 沿其余方向标准正交，因子的残差变为 $\tilde G s - \tilde c$。然后相对于其支撑上的 Lebesgue 测度计算因子信念在 $s$ 中的熵，与变量的处理相同（`lib/LenticulumCore.jl/src/extended_gaussian.md`、"Entropy"）。

`LinearConstraintFactor.residual_statistics` 对每个输入都执行这一计算（`_reduced_residual_statistics`）。它与旧算术逐项一致：点会被替换，其他输入则以 $U = I$ 进入计算。`GaussianFactor` 和 `GaussianPrior` 保留自己的代码，只在消息为硬消息时调用它（`_is_hard`）。学习噪声或协方差时，它们会在自由能中拒绝硬消息。此行为由 `test/hard_free_energy.jl` 的树 oracle 检查；硬消息会到达上述两个因子（`hard_constraint.md`、"Measured"）。

**其余（P2、2026-11-17）。**`SwitchingConstraintFactor` 的
`switch_statistics` 也建在 `_reduced_relation` 上，因此其项接受硬输入（`switching.md`）。梯度使用的冻结因子信念 `_affine_gaussian_belief`
（`GaussianFactor`、`GaussianPrior`、`LinearConstraintFactor`、
`SwitchingConstraintFactor`）同样消去硬方向：它在 $s$ 中求解信念，在那里取熵，并把均值和协方差映射回 $x$
（$x_0 + U m_s$、$U \Sigma_s U^\top$，沿硬方向奇异），使
`_frozen_residual` 无需改动即可读取它；每个方向都为硬方向的通道则保存为点 $x_0$。学习噪声或协方差时，`factor_belief` 会像 `local_free_energy` 一样拒绝硬消息。盘路径无需改动代码：持有扩展 Gaussian 的块消息（`VectorBlock`）会使批量 `factor_beliefs`
返回 `nothing`，自由能和梯度则通过上述方法逐副本计算。

测试（`test/hard_inputs.jl`；在改动前的代码上运行时，每个测试集都会失败或出错）：每条边上带 `DiagonalCoupling` 的包络梯度和重放与稠密模型的
d$(-\log Z)$ 比较（12 棵随机树，误差不超过 $10^{-7}$）；硬关系旁具有观测结果的切换因子的 $F = -\log Z$ 及其对 `(A, b, logw)` 的梯度（15 棵树）；切换项与软化极限，以及 $K = 1$ 时与 `LinearConstraintFactor` 的对应项比较（60 个随机因子）；四个因子的 `belief_free_energy ∘ factor_belief` 与 `local_free_energy` 比较；盘的自由能和梯度与各副本之和比较（6 个含 4 个副本的盘）；在带硬输入的切换项上比较 Zygote 与
ForwardDiff（28 项检查，评审后添加，LP-045）。

未处理：暴露参数规则，以及带硬消息的噪声学习。硬关系到达的变量上具有隐结果的切换因子自 P27（2026-11-17）起可以运行：推断和参数梯度；标量自由能只在
`ExpectationPropagationRule()` 下可用（混合边际没有 `variable_entropy`）。自由能和梯度只在一个探针图上运行过，未对照 oracle 检查。

## 批因子信念（2026-11-03）

`FrozenGaussianBeliefs` 是盘行中 $n$ 个副本的 `FrozenGaussianBelief`：点为
$d \times n$ 矩阵，自由通道的联合均值位于 `M` 的列中，所有副本共享一个协方差和熵——当每个自由输入都是具有同一个共享精度的 Gaussian 块时成立（`lib/Mycelium.jl/src/blocks.md`）。`_affine_gaussian_beliefs` 以
`_affine_gaussian_belief` 的方式构建，每副本一列；`_frozen_residuals` 返回以列表示的残差均值和共享协方差，`_column_fits` 返回 $n$ 个拟合项。
`GaussianPrior` 和 `LinearConstraintFactor` 用它们实现 `factor_beliefs`、
`belief_free_energies` 和 `local_free_energies`；其他输入返回 `nothing`，走逐副本路径。`GaussianPrior` 还有块 `factor_messages`：副本共享均值和协方差时返回一个共享 `GaussianBlock`。在 `test/plates.jl` 中将批量结果与逐边计算的消息逐一对照检查。

## 批先验消息（2026-11-02）

绑定的 `GaussianPrior` 向量（盘）使用 `Mycelium.factor_messages` 时，如果副本共享均值和协方差，会一次性将两者转换为典范形式，并把这一消息给每个副本；否则每个副本单独转换。协方差通过 `noise_covariance(f, ps)` 读取，因此可以处理学习得到的协方差；若把信念缓存在因子中，则无法这样处理。由 `test/plates.jl` 检查（分组扫掠与顺序扫掠比较）。

## 秩容差跟随元素类型（GH-17、2026-11-17）

`_rank_deficient_svd` 过去对 Float32 中计算的奇异值使用 `eps(Float64)`，因此
在 Float32 舍入意义下奇异的 Float32 映射（如 `Float32[1 2; 2 4]`，第二奇异值为
`6.6e-8`）会被称作满秩，无输入前向消息会丢掉输出仍携带且正交于 `range(A)` 的约束。阈值现在使用 `_eps_eltype(eltype(s))`：Float32 分解使用 `eps(Float32)`，否则使用 `eps(Float64)`（包括对偶）。同一审计还修复了 `constraint.jl` 中的
`_range_svd` 和 `_projected_rank`（投影 `Li * At` 会提升到更宽的元素类型，因此其容差也使用该类型的 epsilon）以及 `HardConstraintFactor` 自由能的秩测试；
`exposure.jl` 已显式提升到 Float64，`LenticulumCore._eig_tol` 已使用元素类型，所以它们保持原样。测试：Lenticulum
`test/p29_rank_tolerance.jl`、"GH-17"——Float32 秩亏情形对照保持相同舍入量级奇异值的 Float64 oracle、满秩 Float32 映射，以及无输入前向消息沿
`[-2, 1]/sqrt(5)` 的精度。

## 元素类型（P30、2026-11-18）

消息、边际和自由能项使用计算读取的各值（`A`、`b`、噪声、先验的
`μ` 和 `Σ`、传入消息、数据）经 Julia 类型提升后得到的类型，不作任何转换。Float32 参数、噪声和数据会端到端得到 Float32 图；Float32 参数搭配 Float64 数据则得到 Float64。P30 之前，零缓冲（`zeros(n)`）、单位矩阵（`Matrix{Float64}(I, …)`、`Matrix(1.0I, …)`）、`log(2π)`、`2π .* Q`、
`0.0` 能量，以及 `FrozenGaussianBelief(s)` 中的 `Vector{Float64}` 副本会把
Float64 引入每条消息。它们现在取其输入的元素类型；`log(2π)` 即
`LenticulumCore._log2π(T)`；恒为零的能量或熵取值为 `false`，与 Mycelium 中相同（`free_energy.md`、"Element type in, element type out"），其取负仍为
`false`（`_negentropy`；`-false` 是 Int `0`）。可学习噪声的默认
`eigenvalue_floor` 在噪声的浮点类型中为 `one(T) / 1000000`（Float64 下与之前相同）。秩缓存（`_RANK_MEMO`）保存 `Matrix{Float32}` 和 `Matrix{Float64}`，并进行同样的弱引用和副本检查。

LenticulumCore 的扩展 Gaussian 代数中有三个 Float64 来源，每个部分平坦或硬消息都会经过这里，已随之一并修复：乘积 `_conjoin` 对其 Int 默认权重取
`sqrt`，`preimage` 将其 Int 默认偏移转换为浮点，而
`extended(::TrivialBelief, n)` 原来没有可取的元素类型（现在有一个可选的第三参数，由
`HardConstraintFactor` 使用）；此外还有 `_logsum`、`_scale` 和 `marginalise`
（`extended_gaussian.md`、"Element type"）。

结构体改动：`FrozenGaussianBelief{P,M,S,H,Q}` 和
`FrozenGaussianBeliefs{P,M,S,H}` 以其点和熵的类型作为类型参数；
`LinearConstraintFactor` 以其固定输出系数的类型作为类型参数（`C`）；`HardConstraintFactor`
以其噪声矩阵的类型作为类型参数（`Q`）。

测试：`test/p30_element_type.jl`。`GaussianPrior` 和 `GaussianFactor`
（方阵和矩形 `A`，因此会出现扩展消息；固定和可学习噪声；一个观测叶子）的随机树，从一次抽取分别在 Float32 和 Float64 中构建：Float32 图的每条消息和边际都是
Float32，其边际和自由能与 Float64 图的相对误差不超过 `rtol = 1e-3`，Float64 图与稠密联合求解的误差不超过 `1e-9`；`factor_free_energies` 和 `variable_corrections`
的每个部分都是 Float32 或 `false`。由 `GaussianFactor`、
`LinearConstraintFactor` 和 `HardConstraintFactor` 连接的两个先验也有同样检查，逐节点并作为含 3 个副本的盘，对照闭式条件化；还覆盖冻结信念、平均场消息和能量、逐副本批量约束内核与逐节点消息的比较、两种噪声超先验、Int 输入、Float32 下的 ForwardDiff 和
Zygote 导数、类型提升情形，以及缓存（一次命中，以及原地修改的矩阵会重新计算）。

P31 将该规则扩展到其余 Lenticulum 因子和共享的硬约束盘内核；见它们的实现笔记和 `test/p31_element_type.jl`。上游聚类推断、混合重叠权和 EM 统计仍会注入 Float64；这些限制记录在那里。除现有设备测试外，未使用 Float32 参数测试设备数组。

## 元素类型（Q4）

协方差和归一化因子按从参数和传入信念提升得到的类型求值。源先验的出向消息只由其存储数据和任何学习得到的噪声参数决定类型。残差和块对角缓冲使用提供其元素类型的数组。标量以及单行或单列的秩检查在 LAPACK 不可用时可以使用通用范数。一般 SVD 仍使用 LAPACK。秩缓存针对 CPU Float32 和 Float64 特化，Lux 的默认偏置初始化器保持 Float64，因为它在数据可用前运行。嵌套对偶偏移使固定协方差保留其存储类型。这保持了既有值路径上的静态平坦子空间，并保持 `test/p9_relative_tol.jl`、
"I23: iterated inference with dual parameters" 中的电路 Hessian。
LP-113 直接检查嵌套 ForwardDiff 对偶的输入类型。之前的检查依赖被
`stop_gradient` 移除的那一层。`_improper_split_dual` 过去也同样依赖它，现在还会检查 `_has_nested_duals`（GLM 对 Q29 的评审：零偏导的嵌套对偶精度过去会走值路径，而不是按 P25 规则拒绝）；`test/lp113.jl`、"Q29 (LC-H2 follow-up)"。

一阶对偶下，零偏导的精度仍使用提升后的类型。
`test/forms_crossing.jl` 检查这些零偏导，并对恒定的传入精度分别练习
原始存储和对偶存储。

## 设备数组（Q7）

固定和学习得到的协方差跟随数值输入，先验和坍缩仿射博弈中也是如此。稠密 Cholesky 求解、逆和归一化因子使用核心内核。仿射系数的秩测试使用主机谱辅助函数计算其奇异值。链测试将推断和标量自由能与 CPU 图比较。

冻结 Gaussian 先验在工作协方差类型中构造恒等关系和存储均值（`_prior_relation`）。单个和批量自由能在形成残差前，从冻结信念和当前参数取得该类型。带导数的存储均值会提升该类型（LP-094 发现 1 和 4，见下文）。
`test/eltypes.jl` 中可学习先验的测试夹具保持 Float64 配置的均值，并练习
Float32、BigFloat、Dual 和混合调用。

对于整数系数的 Gaussian 因子，联合残差矩阵的单位块使用工作协方差类型。这使整数系数测试夹具的 Float32 局部自由能保持为 Float32。

## LP-094 part 2（2026-11-27、Q19 评审的元素类型）

**发现 4。**因子的存储数值只有在携带导数时才进入调用的工作类型（`_derivative_carrier`：构建进因子的对偶）；普通配置、浮点数或整数会转换为输入给定的类型，如 Q4 对存储协方差所决定的。之前，`_prior_relation` 用
`float(eltype(f.μ))` 提升类型，因此整数均值会把 Float32 冻结信念加宽到
Float64（4a），且 `energy` 和 `local_free_energy` 会把对偶均值转换为
Float64 并抛出异常（4b）。现在，`_prior_relation` 以及 `energy` 和
`local_free_energy` 的 `_covariance_at` 调用都只经 `_derivative_carrier` 取得均值，无论是否使用可学习噪声。该修复的第一版把均值本身加入这些调用，导致 Float32
数据上带 Float64 均值的 Float32 先验被加宽到 Float64（本次会话的探针；
`dev-danielb` 给出 Float32）。固定协方差消息保持存储类型（`_prior_mean`、
LP-091），因此在该混合情形下，它仍返回 Float32 协方差旁的 Float64 均值。测试：`test/lp094.jl`、发现 1 和 4。

## Q20 设备消息路径

反向 Gaussian 梯度消息使用设备上的对称求逆。冻结 Gaussian 先验信念在设备上构建恒等关系和工作精度，包括学习得到的对角精度。盘能量通过一次传输把逐副本标量传回，再将它们封装为分级能量。

评审和 CUDA 上发现（LP-095）：可学习噪声的 `GaussianPrior` 构造器曾在主机上检查
`isposdef`（设备数组上的 LAPACK，被 JLArrays 0.5 和 CUDA 拒绝）；现在改用设备上的 `_precision_isproper`。带硬输入的冻结信念曾在主机上构建其提升 `L`；现在改用 `_eye` 和均值所在的设备。

## 类型稳定性（T3、2026-11-28）

JET 的优化分析（`report_opt`）以具体主机 Float64 类型调用内层内核，本身就是一项测试：`lib/Lenticulum.jl/test/jet.jl`。只统计 Lenticulum、
LenticulumCore 或 Mycelium 帧中的动态分发，因此略去错误消息的打印——它在
`throw` 过程中会在 Base 内动态分发。没有报告的内核由 `@test_opt` 检查；其余内核则按带原因的报告数量设置预算，与分配预算类似。

如 T3 行所述，Gaussian 消息的平坦路径过去在运行时分发：`_flat_message` 将关系的系数构建为以因子通道名为键的 NamedTuple——通道名是值（字段），不是类型参数——并把输入的部分（其平坦方向是矩阵或 `nothing`）放入非具体元素类型的向量。现在将两个通道命名为 `:i` 和 `:o`，并经
`_flat_parts_message` 传递这些部分——这是一个拆分小型联合类型的调用。Gaussian 消息在前向、反向和平坦输入上都不再有报告。线性约束因子的盘块内核（`constraint.jl`）现在在这两个仅在运行时已知的值之后设有函数屏障
`_block_messages`：其他通道（`target` 是值）和系数（`_merge_output`，其
`output` 是值）；入口处此前有 85 个报告，之后有 50 个。

性能收益（`bench/t3_dispatch.jl`：在 2 000 次调用规模的 30 批中取最小值；同一台机器；前后各两轮，结果相差不超过 0.13 μs）：

| kernel | d | before | after |
|---|---|---|---|
| Gaussian message, flat input | 2 | 10.72–10.85 μs | 10.12–10.13 μs |
| Gaussian message, flat input | 8 | 38.95–38.96 μs | 38.48–38.49 μs |
| linear constraint on a Gaussian block, N = 64 | 2 | 5.71–5.79 μs | 5.27–5.31 μs |
| linear constraint on a Gaussian block, N = 64 | 8 | 18.64–18.66 μs | 18.21 μs |

因此，d = 2 处减少 6 到 8 %，d = 8 处减少 1 到 2 %：一次动态分发的开销约相当于一次小分配，而内核的时间主要用于线性代数。这就是 T3 中剩余分发没有被移除，而是给予预算的原因：线性约束消息（2 个：`_merge_output` 和进入 `_linear_message` 的屏障，后者自身没有）、硬约束消息（8 个）、盘块内核（50 个；副本方法 48 个）、先验和数据的块（各 16 个，位于 `belief_block` 中，用于未绑定副本的回退），以及线性约束的 EM
统计（独立运行中 3 个）。

Q23 使用相同的 T3 输入测量当前入口。Gaussian 和点块入口的报告数都从 48 降到
4。共享路径收窄可选部分的类型，并作为元组传递。逐精度路径收集均值和协方差的元组，并保留同样的提前退出。共享度量在折叠前有一个绑定；失败的逐精度矩计算会使整对返回 `nothing`。块入口仍报告系数合并、目标与系数的屏障，以及经副本回退的分发。副本入口本身从 46 降到 2，方法是按目标特化协方差和部分的推导式，并在消息循环中使用合并后的系数。

硬约束的消息从 8 个报告降到 1 个，即目标屏障。它在其他通道组成的元组上执行映射。最后的系数拼接在元素类型不同时使用向量归约，一起提升所有列。Gaussian 先验和数据块回退保持类型化信念向量，块分类器在每个分支使用单独的维度绑定。两个块入口的报告数都从 16 降到零。

标量线性约束消息保留来自运行时输出键及其内核调用的两个报告。线性残差统计通过一个系数屏障对关系作归约并求值。关系归约按通道顺序遍历通道元组。具有具体系数的统计内核在 Julia 1.13.1 独立探针中没有报告。独立运行中的入口计数从
3 降到 2。带 JET 0.12.3 的 Julia 1.13.1 套件从 4 降到 3，包括 JET 在抽象 GPU
精度上能够分析到的正常性检查。

在 Julia 1.13.1 上，`bench/t3_dispatch.jl` 的 Q23 运行显示，N = 64 的 Gaussian
盘块在 d = 2 时从 3.96–4.01 μs 降到 2.86–2.98 μs，在 d = 8 时从 8.94–8.99 μs 降到
7.67–7.87 μs。这些范围来自三轮运行；每轮都绑定到同一个 CPU，并只使用一个 BLAS 线程。每轮在
2 000 次调用规模的 30 批中取最小值。

未检查：设备数组、Float32 和对偶数（分析只在主机 Float64 上运行）；切换、非线性、regime 和聚类因子；`moment_statistics`（MyceliumLearning），其参数按设计标有 `@nospecialize`。

LP-114 LT-L3 按其自身尺度分解协方差，并把维数乘 `log(2π)` 加到其对数行列式。当按 `2π` 缩放协方差会溢出时，归一化因子仍保持有限。

LP-114 LT-M9 在工作协方差类型中构建硬先验的单位矩阵。梯度消息将系数和矩对齐到工作协方差所在的设备。冻结仿射信念在形成残差前对齐点、硬坐标和典范块。

LP-114 LT-L2 检查固定 Gaussian 先验协方差与其均值是否具有相同维数，并像学习路径一样抛出 DimensionMismatch。

LP-114 LT-L1b 使用 isequal 比较缓存快照，因此对于秩测试绕过 SVD 的形状，NaN 未变时会复用结果。LP-114 LT-L1a 评审未测量全局秩缓存锁的吞吐开销，该锁仍保留。
