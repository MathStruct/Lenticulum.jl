#implementation

> `ExtendedGaussian(μ, Σ, D)`（`extended_gaussian.jl`）：沿某子空间被压平的高斯，线性关系的信念类型。一个对象里有三种方向：**平坦**（`D`，在那里什么都不说的似然）、**硬**（`D` 之外的 `null(Σ)`，被精确施加的线性约束）与**高斯**。经仿射映射的推前与乘积都精确；`GaussianBelief`、`DiracBelief` 与 `TrivialBelief` 是其特例并可转换为它。

> 来源：Stein & Samuelson, *A Category for unifying Gaussian Probability and Nondeterminism*, CALCO 2023（arXiv:2204.14024：子空间 $D \subseteq X$ 被接受为广义均匀分布）；Stein & Samuelson, *A Categorical Treatment of Open Linear Systems*, LMCS 21(3), 2025（arXiv:2403.03934：扩展高斯分布即 Willems 的高斯线性系统）。代码：`extended_gaussian.jl`；Mycelium 的 `combine` 方法在 `lib/Mycelium.jl/src/gaussian.jl`；首个消费者 `_improper_split` 在 `lib/Lenticulum.jl/src/gaussian.jl`。测试：`test/extended_gaussian.jl`、Mycelium 的 `test/runtests.jl`（"combine with extended Gaussians"）。
>
> 文献：[[Bibliography#^stein2023gaussian|Stein & Samuelson 2023]] · [[Bibliography#^stein2025openlinear|Stein & Samuelson 2025]]
>
> 理论（CT-ML wiki）：[Gaussian Relations](https://mathstruct.org/CategoryTheory-ML-Wiki/Gaussian-Relations)

## 理论

$\mathbb R^n$ 上的扩展高斯 $\mathcal{N}(\mu, \Sigma) + D$ 是 $\mu + \varepsilon + d$ 的律，其中 $\varepsilon \sim \mathcal{N}(0, \Sigma)$，$d$ 在子空间 $D$ 上"均匀"：商空间 $\mathbb R^n / D$ 上的高斯。它是协方差为 $\Sigma + \tau P_D$ 的正常高斯在 $\tau \to \infty$ 时的极限（$P_D$ 是到 $D$ 的正交投影）。允许 $\Sigma$ 奇异加上另一个极限：沿 $\operatorname{null}(\Sigma) \cap D^\perp$ 没有方差，信念精确施加 $H^\top x = H^\top \mu$（$H$ 是那些**硬**方向的一组基）。

高斯代码处理的每条信念都是其中之一：

| 信念 | $\Sigma$ | $D$ |
|---|---|---|
| 正常的 `GaussianBelief` | $\Lambda^{-1}$，满秩 | $\{0\}$ |
| 反常的 `GaussianBelief`（沿 $\operatorname{null}\Lambda$ 平坦的似然） | $\Lambda^+$ | $\operatorname{null}\Lambda$ |
| `DiracBelief(v)` | $0$（每个方向都硬） | $\{0\}$ |
| `TrivialBelief()` | $0$ | $\mathbb R^n$ |
| 硬线性约束 $Cx = c$，无其他 | $\operatorname{range} C^\top$ 上为 $0$ | $\operatorname{null} C$ |

典范形式 $(\eta, \Lambda)$ 覆盖前两种与零精度；它装不下硬方向（无穷精度）。矩形式 $(\mu, \Sigma)$ 覆盖硬方向而不覆盖平坦方向。扩展形式两者都装，这正是线性关系的因子图所需：约束 $n$ 个坐标中 $k$ 个的关系在 $n - k$ 个方向上发送平坦消息，而无噪声的关系精确施加其 $k$ 个方向。

**推前。**对 $y = Mx + c + \varepsilon'$，$\varepsilon' \sim \mathcal{N}(0, Q)$ 独立，$y$ 的律是 $\mathcal{N}(M\mu + c, M\Sigma M^\top + Q) + MD$。$D$ 上均匀律的像在 $MD$ 上均匀，所以这对任何矩阵 $M$（矩形或秩亏）都精确。向坐标边缘化就是穿过选择矩阵的推前。

**原像。**对关于 $y = Mx + c$ 的信念 $b$，似然 $x \mapsto b(Mx + c)$ 仍是 $x$ 上的扩展高斯：在 $Mx + c$ 必须落在 $b$ 的硬方向处硬（$H^\top M x = H^\top(\mu - c)$），精度为 $M^\top\Sigma^+M$、信息为 $M^\top\Sigma^+(\mu - c)$ 的高斯，沿 $\operatorname{null}(M)$ 与 $b$ 平坦方向的原像平坦。与推前一起，它给出每个线性关系的消息（`HardConstraintFactor`，`lib/Lenticulum.jl/src/hard_constraint.md`）。

**乘积。**两个扩展高斯作为 $\mathbb R^n$ 上的势：每个支撑在一个仿射子空间（其硬约束）上，且在那里是 $\exp(-\tfrac12 (x-\mu)^\top \Sigma^+ (x-\mu))$，沿 $D$ 恒定。乘积支撑在交集上：把约束堆叠成 $Cx = c$，取一个特解 $x_0$（不存在时拒绝该乘积：矛盾的约束）与 $\operatorname{null} C$ 的正交基 $N$，写 $x = x_0 + Nz$。精度相加，$\Lambda = \Sigma_a^+ + \Sigma_b^+$，$\eta = \Sigma_a^+\mu_a + \Sigma_b^+\mu_b$，在 $z$ 中二次部分是 $\Lambda_z = N^\top \Lambda N$、$\eta_z = N^\top(\eta - \Lambda x_0)$。沿 $\operatorname{null}\Lambda_z$ 乘积平坦；其余处是均值为 $\Lambda_z^+\eta_z$、协方差为 $\Lambda_z^+$ 的高斯。映回：$\mu = x_0 + N\Lambda_z^+\eta_z$、$\Sigma = N\Lambda_z^+N^\top$、$D = N\operatorname{null}(\Lambda_z)$。$\eta_z$ 的任何分量都不可能沿 $\operatorname{null}\Lambda_z$：那里的向量 $v$ 有 $\Lambda_a N v = \Lambda_b N v = 0$（两者都半正定），所以 $\eta_z^\top v = \mu_a^\top\Lambda_a Nv + \mu_b^\top\Lambda_b Nv - x_0^\top\Lambda N v = 0$。因此两个扩展高斯的乘积总还是一个，或是一个矛盾。

## 实现

- **归一化代表。**构造器把 $D$ 正交化（一次 SVD，丢弃相关列）并把 $\mu$ 与 $\Sigma$ 投影到 $D^\perp$，因为 $D$ 上的任何东西都不可观测。同一律的两个代表随后到 $D$ 的基为止一致；测试比较 $P_D$。内部构造器 `ExtendedGaussian(Val(:normalised), μ, Σ, D)` 存储已归一化而不检查的部分：Lenticulum 的 `HardConstraintFactor` 盘子方法（P6）由副本 1 的 $\Sigma$ 与 $D$ 加一个自己投影到 $D^\perp$ 的均值构建每个副本的消息（`hard_constraint.md` 的 "Plates"）。没有其他使用者。
- **容差。**低于 $16\,n\,\\epsilon\,\lambda_{\max}$ 的特征值或奇异值算作零，即 `_split_moments` 从前的规则。于是方差低于最大值约 $10^{-14}$ 的方向是硬的：这是一个刻意的选择，那么小的协方差除名字外就是约束，把它当高斯正是 LP-024 的秩亏消息出错的原因。矛盾的约束是指其最小二乘残差超过 $\sqrt\epsilon$ 乘以均值的尺度的那些。
- **转换。**`extended(::GaussianBelief)` 按 $\Lambda$ 的特征分解拆分（并拒绝 $\Lambda$ 有超出舍入的负特征值、或 $\eta$ 沿 $\operatorname{null}\Lambda$ 有分量：平坦方向上的 $\exp(\eta^\top x)$ 不是任何高斯的极限）。`GaussianBelief(::ExtendedGaussian)` 在没有硬方向时转换回去，$D \ne \{0\}$ 时声明结果反常。
- **乘积与原像共用一个例程。**`_from_potential(C, c, η, Λ)` 构建 $[Cx = c]\cdot\exp(\eta^\top x - \tfrac12 x^\top\Lambda x)$ 的扩展高斯；乘积与 `preimage` 都归约到它。`_independent_join` 堆叠独立信念（均值、块对角协方差与平坦方向）。
- **阻尼**（Mycelium 的 `damp`）是几何混合 $a^\alpha b^{1-\alpha}$，`GaussianBelief` 的典范阻尼遵循的规则：带权的 `_conjoin`，精度按比例缩放。两侧对同一方向的硬约束在那里不构成矛盾：`strict = false` 时其值为加权最小二乘拟合，即精度 $\alpha/\varepsilon$ 与 $(1-\alpha)/\varepsilon$ 的极限，所以硬值像其他值一样按阻尼权重移动。
- **矩。**信念无处平坦时（硬方向方差为零）`belief_mean` 与 `belief_cov` 返回 $\mu$ 与 $\Sigma$；沿平坦方向没有均值。
- **乘积住在哪里。**代数在这里，紧邻类型（`_conjoin`）；Mycelium 的 `combine` 方法调用它，用于两个扩展高斯或一个扩展高斯与一个 `GaussianBelief`。`DiracBelief` 仍像对高斯那样支配，但先对照另一侧的硬约束检查。
- **首个消费者。**Lenticulum `gaussian.jl` 中的 `_improper_split`（为约束、切换、非线性与高斯因子拆分部分平坦的输入）现在是 `extended(b)`。其输出到平坦方向的基为止相同，调用者只经其张成使用。拆分本身是 `_flat_split(η, Λ)`，它返回各部分而不构造类型：Lenticulum 对带对偶 $\eta$ 与普通值精度、被标记的输入的拆分直接调用它，均值携带对偶（P21）。其范围检查读 $\eta$ 的值（`stop_gradient`）：值恰为零的对偶的 `norm` 是 `NaN`。

## 熵（2026-11-11）

带硬方向的信念没有关于 $\mathbb R^n$ 上 Lebesgue 测度的密度，但在其支撑——仿射子空间 $\mu + \operatorname{range}\Sigma$——上有。`support_entropy(b)` 是相对那里 Lebesgue 测度、在正交坐标中的熵：

$$
H(b) \;=\; \tfrac r2 (1 + \log 2\pi) + \tfrac12 \textstyle\sum_{i \le r} \log \lambda_i ,
$$

对 $\Sigma$ 的 $r$ 个非零特征值求和。它是 $\mathcal{N}(\mu, \Sigma + \varepsilon I)$ 的熵的有限部分，其发散部分是 $\tfrac{n-r}{2}\log(2\pi e\varepsilon)$。点得到 $0$，即 [[Bethe Free Energy]] 已为被钳制变量使用的约定。带平坦方向的信念反常、没有熵；`support_entropy` 抛出异常。

这是一个约定，Bethe 和仅当每一项都遵循它才有意义：每条信念相对自己支撑的熵。输入带硬方向而自身有光滑密度的因子沿其余方向在输入的坐标中工作。`_hard_reduction(b)` 返回 $x = x_0 + U s$，$x_0$ 是沿硬方向固定的点，$U$ 是其余方向的正交基，高斯部分以典范形式在 $s$ 中给出，$(U^\top\eta,\ U^\top\Lambda U)$，沿平坦方向为零。硬关系自己的项在 `HardConstraintFactor` 的笔记中。树上结果是 $-\log Z$（Lenticulum `test/hard_free_energy.jl`），这正是在那里使该约定成为正确约定的东西。

## 实测

`test/extended_gaussian.jl`：

- **乘积对正常高斯的极限**，135 个随机对（维数 2–5，两者之间 0 到 $n-1$ 个平坦方向、至多 $n-1$ 个硬方向，随机基）。参考是协方差为 $\Sigma + \varepsilon I + \tau P_D$（$\varepsilon = 10^{-20}$、$\tau = 10^{20}$）的高斯之积，512 位算术。乘积平坦方向之外均值与协方差一致到 $10^{-9}$；沿其上参考方差超过 $10^{15}$。
- **律**：交换律、结合律、平坦信念作单位元、推前的复合（`pushforward(pushforward(b, M₁), M₂) = pushforward(b, M₂M₁)`）、`marginalise` 作为推前。
- **`support_entropy` 对极限**，60 个随机信念（维数 1–5，0 到 $n$ 个硬方向）：$\mathcal{N}(\mu, \Sigma + \varepsilon I)$ 的熵减去 $\tfrac h2\log(2\pi e\varepsilon)$，$\varepsilon = 10^{-20}$、512 位算术，$\Sigma = GWG^\top$ 在那里由生成器的因子构造（秩恰为 $n - h$），一致到 $10^{-9}$。**`_hard_reduction`**，40 个带平坦与硬方向的随机信念：$U$ 正交且垂直于硬方向，$x_0$ 是沿它们的定点，精度 $U^\top\Sigma^+U$，沿平坦方向为零。
- **转换与拒绝**：与 `GaussianBelief` 的往返、钳制、矛盾的约束、$\operatorname{range}\Lambda$ 之外的 $\eta$、非半正定的协方差。

## 导数（P4，2026-11-16）

类型持有任何 `Real`（`ExtendedGaussian{T<:Real}`），所以 ForwardDiff 对偶或 Zygote 跟踪的浮点穿过每个操作。之前它只持浮点，带 `HardConstraintFactor` 的图的耦合重放在两者下都失败（ForwardDiff 死在类型界，Zygote 死在 `_independent_join`，它写进零数组且不收元组）。

**规则。**每个子空间（平坦方向的基、其补的基、硬方向的基、协方差或精度的值域的基、堆叠约束的解集的基）都来自值的分解，其秩在那里由 `_eig_tol` 判定。导数是常秩处的那个。以 $X_0$ 为矩阵 $X$ 的值、$\Delta = X - \texttt{stop\_gradient}(X)$（值为零、导数为切量），基只相互移动：

- 值域为 $V_0$（特征值 $\lambda$）、零空间为 $N_0$ 的半正定 $S$：$V = V_0 + N_0 N_0^\top \Delta V_0 \lambda^{-1}$，$N = N_0 - V_0 \lambda^{-1} V_0^\top \Delta N_0$，且 $S^+ = V (V_0^\top S V_0)^{-1} V^\top$，其导数是常秩的那个，$-S^+\Delta S^+ + N_0N_0^\top\Delta S^{+2} + S^{+2}\Delta N_0N_0^\top$（`_psd_split`、`_split_pinv`）；
- $M = U_r S V_r^\top$ 的列空间：$B = B_0 + (I - B_0B_0^\top)\Delta V_r S^{-1}$（`_orth`）；$B$ 列空间的补：$W = W_0 - (B^+)^\top\Delta^\top W_0$（`_complement`）；
- 堆叠约束 $Cx = c$ 的最小二乘解与零空间，值处 $P = C^+$：$x_0 = Pc - P\Delta Pc + PP^\top\Delta^\top(I - U_rU_r^\top)c + N_0N_0^\top\Delta^\top P^\top Pc$，$N = N_0 - P\Delta N_0$（`_from_potential`）；
- 支撑熵用 $\\log\det(V_0^\top\Sigma V_0)$，其一阶变化即非零特征值的变化。

没有对任何特征向量或奇异向量求微分，所以重合的特征值不构成困难；这些是 P25（`LenticulumForwardDiffExt`）与 P26 的公式，为两个 AD 写了一次：分解作用于值（`_value_eigen`、`_value_svd`，为 ChainRules 标记为不可微分），$\Delta$ 经 `stop_gradient` 携带导数，它剥离对偶且 pullback 为零。浮点下 $\Delta$ 精确为零，每个结果都是分解的。

**拒绝。**满足 $L^\top\Delta R \ne 0$ 的切量（$L$、$R$ 为值处的左右零空间）一阶改变秩：值在那里跳变、没有导数。`_check_constant_rank`（`LenticulumCoreForwardDiffExt`）在 ForwardDiff 下拒绝它，每个 partial 的容差是 $\sqrt\epsilon\,\|\Delta_k\|_\infty$——相对切量自身的大小与其元素类型的精度，而非原始值的最大特征值（LP-114, LC-M1：谱尺度曾让 Float32 下 $\operatorname{diag}(5000, t)$ 切量的真实秩变化通过；同尺度的常秩切量仍被接受）。Zygote 余切看不见切量，所以 Zygote 下不加检查地返回常秩导数。

**用在哪里。**Mycelium 的 `combine`、`damp` 与带硬方向的对偶 `GaussianBelief` 和扩展高斯之间的 `belief_distance`，现在取对偶一侧的扩展形式（之前是 `ArgumentError`，因为没有典范形式）。对软的扩展高斯它们保持典范形式，它不需要分解并接受秩一阶变化的精度（P25 的极限），而扩展形式拒绝它。`HardConstraintFactor` 的自由能按同一规则取 $\tfrac12\log\det GG^\top = \sum\log\sigma_i + \operatorname{tr}(G^+\Delta)$ 与 $G$ 的零空间（`hard_constraint.md`）。

**实测。**`test/extended_gaussian_ad.jl`：信念 $b(t) = \operatorname{pushforward}(b_0, I + tK)$，其平坦、硬与高斯方向随 $t$ 以恒定数目转动（30 次随机抽取，维数 2–4）；推前、原像、硬方向投影子、典范部分、乘积、乘积的支撑熵与零空间转动的反常高斯的 `extended`，各经无基输出（$\mu$、$\Sigma$、$DD^\top$）：ForwardDiff 与 Zygote 对中心差分，$10^{-6}$ 绝对、$10^{-5}$ 相对（305 项检查）。基固定时（`_psd_split` 的移动项乘以零）其中 182 项失败。拒绝：一阶获得秩的精度与协方差、嵌套对偶；零空间只转动的精度被接受。Lenticulum `test/hard_gradient.jl`：12 棵带硬关系（有些把 $u$ 与 $v$ 全部固定）的随机树上的耦合重放，对稠密 $-\log Z$ 的 ForwardDiff 梯度。没有高斯方向（只有硬或平坦）的信念单独测试：上面的循环至少抽到一个，评审（LP-043）发现 Zygote 在那里失败。

## 元素类型（P30，2026-11-18）

代数保留其信念的元素类型：`_conjoin` 在 `sqrt` 前把 Int 权重（默认 1）转换为信念的浮点类型，`preimage` 转换其 Int 偏移（默认 0），`marginalise` 以信念的类型构建其选择矩阵，`_logsum` 与 `_scale` 从谱类型的零出发。之前各自把 Float64 放进 Float32 消息。`extended(::TrivialBelief, n, T = Float64)` 与 `extended(nothing, n, T)` 接受不携带信息的信念的类型——它自己没有类型。浮点权重（阻尼）不转换：Float32 信念上的 Float64 阻尼权重按提升加宽乘积。测试：Lenticulum 的 `test/p30_element_type.jl`。

## 它做不到什么

- **密度与对数配分。**带平坦或硬方向的信念没有关于 $\mathbb R^n$ 上 Lebesgue 测度的密度；`belief_logdensity` 不接受它。其熵相对其支撑（见上）；带平坦方向则没有。
- **因子。**`HardConstraintFactor` 发出它；消息存储的距离与阻尼接受它（Mycelium `gaussian.jl`）；每个关系因子接受它作为输入，`GaussianFactor`、`GaussianPrior`、`LinearConstraintFactor`、`SwitchingConstraintFactor` 与 `HardConstraintFactor` 在其自由能中接受硬输入，前四者也在梯度的冻结信念中（P2）。`GaussianFactor`、`NonlinearFactor` 与 `LinearConstraintFactor` 为反常消息发出它；`GaussianBelief` 的 `improper` 标志按决定保留给 AD、盘子与混合（[[Backlog Done 2026-11]]，2026-11-11）。
- **秩变化处的梯度。**一阶改变平坦、硬或高斯方向数目的切量没有导数（值跳变）；ForwardDiff 拒绝它，Zygote 不加标记地返回常秩导数（见下）。只在二阶改变的秩不被检测。嵌套对偶（二阶导数）被拒绝。
- **设备数组。**仅宿主 `Matrix`。

## 困难

构造器最初用 $I - DD^\top$ 投影 $\mu$ 与 $\Sigma$。当 $D$ 张满一切（关系的每个输入都无信息）时，它留下 $10^{-30}$ 的残余而非零，相对容差把它当作微小方差：本应平坦的消息变硬。现在经 $D$ 之补的正交基投影，该基此时为空。

Zygote 下，带两个以上硬方向而无高斯方向的信念的 `hard_directions` 抛出 `DimensionMismatch`：拆分没有非零特征值，空 $\lambda_0$ 的广播 pullback 无法投影到它上面。`_psd_split` 现在在 $\lambda_0$ 为空时先于它们返回；常秩下 $S$ 保持 0、$N_0$ 张满一切，所以什么也不动（[[LP-043 Findings of the review of P4]]）。

oracle 的第一版在半数情形失败，协方差的数量级是 $10^{12}$。两个错误都在测试里：$\tau/\varepsilon = 10^{60}$ 时两次求逆耗尽 256 位精度，且在 `Float64` 中构成的投影子 $P_D$ 带有 $10^{-16}$ 的舍入，$\tau$ 把它变成非平坦方向上 $10^4$ 的方差。参考现在用 $\tau = 10^{20}$、512 位，并在 `BigFloat` 中构成 $P_D$。以 $D^\top\Lambda D \approx 0$ 检验平坦性因同一原因在另一处失败（硬方向的精度是 $1/\varepsilon$）；平坦性改为沿 $D$ 用参考方差检验。

## 元素类型（Q4）

双参数构造器从均值数组取空的平坦基缓冲。空的特征值容差取其谱的类型。该表示存储稠密的
CPU 向量与矩阵，并用 LAPACK 做其一般谱分解。BigFloat 极限由 Lenticulum 的 `test/eltypes.jl` 中
的硬约束、拆分与尺度平移情形练习。无类型的平凡信念的便捷转换用 Float64，除非调用者
提供类型。

## 设备数组（Q7）

Adapt 拷贝存储的归一化代表而不重新投影。协方差与
平坦方向代数使用该代表的后端，并在那里实体化任何常量基。宿主谱辅助器分解小的
值矩阵并返回所选的基与特征值或奇异值。乘积、投影与逆随后在
设备上使用这些数组。

## 零精度与设备对角协方差（LP-113）

零精度处的转换以与奇异拆分相同的错误拒绝非零信息。零精度处的一阶信息切量也必须消失，平坦
信念才有定义；不消失者被常秩检查拒绝（"information at zero precision: a derivative that
changes its rank at first order"），而非被范围错误拒绝。谱代码显式检查嵌套对偶类型，因为
`stop_gradient` 现在移除全部对偶层。设备对角在其存储的条目上检查，并在向平坦
子空间之补投影时在设备上实体化。这些情形由 `LP-113 LC-H1`、`LP-113 LC-H2` 与 `LP-113 LC-H3` 覆盖。
