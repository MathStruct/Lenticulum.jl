#implementation

> `LikelihoodFactor`：Gaussian 隐变量 $x$ 经线性预测器的**非 Gaussian 似然**被观测，$p(y \mid x) = L(y \mid Ax + b)$，用于计数、相依计数与有序类别。到 $x$ 的消息保持 Gaussian——经 Laplace 近似或期望传播；到 $y$ 的消息是离散结果上的预测分布，即一个 `CategoricalBelief`。

> 来源：代码：`likelihood.jl`、`nonlinear.jl`、`beliefs.jl`；Minka, *Expectation Propagation for approximate Bayesian inference*, UAI 2001；Tierney & Kadane, *Accurate Approximations for Posterior Moments and Marginal Densities*, JASA 1986（Laplace 近似）；Liu & Pierce, *A Note on Gauss–Hermite Quadrature*, Biometrika 1994（自适应规则）；Golub & Welsch, *Calculation of Gauss Quadrature Rules*, Math. Comp. 1969；McCullagh, *Regression Models for Ordinal Data*, JRSS B 1980；Holgate, *Estimation for the Bivariate Poisson Distribution*, Biometrika 1964
>
> 文献：[[Bibliography#^minka2001ep|Minka 2001]] · [[Bibliography#^tierney1986laplace|Tierney & Kadane 1986]] · [[Bibliography#^liu1994gausshermite|Liu & Pierce 1994]] · [[Bibliography#^golub1969gauss|Golub & Welsch 1969]] · [[Bibliography#^mccullagh1980ordinal|McCullagh 1980]] · [[Bibliography#^holgate1964bivariate|Holgate 1964]]
>
> 理论：[[Belief Algebra]] §4 · [[Beliefs]] · [[Categorical Belief]] · [[nonlinear]]

## 图自由能的边方向

`LikelihoodFactor` 声明 `Mycelium.uses_cavity == true`：会为其观测和预测局部自由能读取进入的证据与输入信念。图自由能求值以 `ArgumentError` 拒绝附接的
`Emitting()` 边；若该通道也必须发消息，请使用 `Bidirectional()`。允许边上缺失的消息仍保留既有局部行为。见 [[free_energy]] 与
[[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 1. 因子

似然只经线性预测器 $z = Ax + b \in \mathbb R^k$ 读 $x$：

$$
p(y \mid x) = L(y \mid Ax + b).
$$

`A`（$k \times n$）与 `b` 固定。这正是广义线性模型的结构，也正是让近似计算廉价的原因：无论 $x$ 的维数如何，非 Gaussian 部分都只存在于 $k$ 维空间中。

| 似然 | $y$ | $z$ | $L(y \mid z)$ | 对数凹 |
|---|---|---|---|---|
| `PoissonLikelihood(k)` | $k$ 个计数 | $k$ 个对数率 | $\prod_j \mathrm{Poisson}(y_j; e^{z_j})$ | 是 |
| `BivariatePoissonLikelihood()` | 2 个计数 | $\log\lambda_{1,2,3}$ | $y_1 = w_1 + w_3$、$y_2 = w_2 + w_3$、$w_i \sim \mathrm{Poisson}(\lambda_i)$ | 否 |
| `OrdinalProbitLikelihood(c; scale)` | 类别 $1 \dots K$ | 1 | $\Phi\bigl(\tfrac{c_k - z}{\sigma}\bigr) - \Phi\bigl(\tfrac{c_{k-1} - z}{\sigma}\bigr)$ | 是 |

二元 Poisson 有 $\operatorname{Cov}(y_1, y_2) = \lambda_3$，因此，共享同一原因的两个计数无需离开该族即可建模。单切点的序数 probit 是二元 probit。

新似然是 `AbstractLikelihood` 的子类型，并带 `npredictors`、`obsdim` 与
`loglikelihood`。导数默认采用中心差分，EP 矩默认采用求积，因此每种规则都足以使用；闭式导数与 `outcomes`（供预测）可选。

## 2. 到 $x$ 的消息：腔乘似然，做 Gaussian

反向传播时，因子收到**腔**（`prior` 参数：进入 $x$ 的其他消息之积）与观测的
$y$。精确后验 $\text{cavity}(x)\, L(y \mid Ax+b)$ 不是 Gaussian；消息是用来近似它的 Gaussian $q$ 除以腔的结果。

**在预测器坐标中工作。**腔 $\mathcal N(m, S)$ 给出
$z \sim \mathcal N(\mu_z, \Sigma_z)$，其中 $\Sigma_z = ASA^\top$。在 $\Sigma_z$
的值域上写成 $z = \mu_z + U\zeta$，且 $\zeta \sim \mathcal N(0, D)$（特征分解，所以奇异的 $\Sigma_z$ 也行：被偏置固定的预测器、或多于隐变量的预测器）。似然只经 $\zeta$ 依赖 $x$，所以精确后验是腔的条件 $x \mid \zeta$ 乘
$\zeta$ 的倾斜分布。于是，满足
$\mathcal N(\zeta; 0, D)\, s(\zeta) = q(\zeta)$ 的 Gaussian 位 $s(\zeta)$ 经 $\zeta = U^\top(Ax + b - \mu_z)$ 映回后，给出 $\zeta$-边际为 $q(\zeta)$ 且条件精确的 $q(x)$。消息就是那个位，即 $x$ 上精度
$A^\top U \Lambda_s U^\top A$ 的 Gaussian：秩至多 $k$，且只在 $A$ 的行方向有信息。

两个方法在 $q(\zeta)$ 上不同：

| 方法 | $q(\zeta)$ | 方式 |
|---|---|---|
| `Laplace()` | 倾斜密度的模式与曲率 | 带回溯的 Newton（密度非对数凹处 Levenberg 阻尼） |
| `ExpectationPropagation()` | 其均值与协方差（KL 投影） | 自适应 Gauss–Hermite：每维 `order` 个点的张量规则、以 Laplace 近似为中心与尺度；序数 probit 有闭式 |

自适应规则很重要。宽腔下的大计数具有比腔窄得多的似然，以腔为中心设置的规则几乎不会在质量集中的位置放置节点。以模式为中心后就可以做到：在对数率空间 $\mathcal N(0, 4)$ 下
$y = 50$ 时，矩与蛮力计算结果匹配到 $10^{-7}$（测试套件）。节点处只读倾斜对数密度的值，每节点只调用一次 `loglikelihood`（`_tilted_logdensity`）；而过去还会在那里计算梯度与 Hessian，对有限差分导数的似然每节点需要 $4k^2 + 2k + 1$ 次调用（LP-113，LT-H2；`test/lp113.jl` 数调用）。

**各自的精度**如下：单 Poisson 观测、$x \sim \mathcal N(0.5, 0.3)$、$y = 3$，与
400 001 个点上的蛮力求积对照（`test/runtests.jl`）：

| | posterior mean error | variance error | $\log p(y)$ error | Bethe $F + \log p(y)$ |
|---|---|---|---|---|
| Laplace | $3.5 \times 10^{-2}$ | $1.4 \times 10^{-3}$ | $3.0 \times 10^{-3}$ | $6.2 \times 10^{-3}$ |
| EP | $1 \times 10^{-11}$ | $4 \times 10^{-11}$ | $6 \times 10^{-13}$ | $2.4 \times 10^{-3}$ |

EP 的矩与证据在求积精度内精确；末列剩余的缺口来自变分近似，因为 Bethe 自由能在真后验的位置对 Gaussian $q$ 求值，且该值为正，正如界所要求的。

**无腔。**腔缺席或非正常时，没有合适的位置设置近似。部分平坦的
`ExtendedGaussian` 腔被视为非正常（LP-113，LT-H7：之前抛出）。与
`NonlinearFactor` 一样，若给定 `x0`，因子随后发送 $\log L$ 在该点的二阶展开（从该点执行一步 Newton），否则发送无信息消息。图中使用
`SequentialSchedule(tasks(tree_schedule(g)))`，以便腔到达后重算消息（先验、观测与数据三遍扫掠）。

**对数凹性。**对于对数凹似然，倾斜方差不超过腔方差，且曲率为负，因此每条消息的精度半正定。二元 Poisson 不是对数凹的：其 Hessian 为
$v\, s s^\top - \operatorname{diag}(\lambda)$，其中 $v$ 是共享部分 $w_3$ 的后验方差，因此消息的精度可能为不定矩阵。这在 EP 中合法（后验保持正常），但此时单独一条消息不是信念。

## 3. 到 $y$ 的消息：结果上的预测

前向传播时，因子将 $x$ 上的信念通过似然传播：对 `outcomes(lik)` 中的每个结果 $o$，计算
$P(y = o) = \mathbb E\, L(o \mid Ax + b)$，得到按结果标注的 `CategoricalBelief`。计算经
$\operatorname{Cov}(Ax + b)$ 值域上的 Gauss–Hermite 求积完成（在点处精确；序数 probit 有闭式，其预测使用同一公式，只需将 $\sigma^2$ 换成
$\sigma^2 + a^\top S a$）。

计数似然的结果构成网格 $\{0, \dots, N\}^k$（`maxcount = N`），每坐标的顶值代表"$N$ 或更多"：尾部被合并而非丢弃，因此预测保留全部质量，且总和为一。二元
Poisson 的合并边际使用
$y_1 \sim \mathrm{Poisson}(\lambda_1 + \lambda_3)$，而联合尾部为剩余部分。

`predictive(f, belief)` 是图外的同一计算，`log_evidence(f, cavity, y)` 则是倾斜分布的对数归一化因子（Laplace 证据、或 EP 的求积）；其梯度是按证据拟合超参数时使用的量。

## 4. Bethe 贡献

`local_free_energy` 以 $q$ 替换因子信念求值因子项：
`fit` $= \mathbb E_q[-\log L(y \mid Ax+b)]$ 按求积、
`negentropy` $= -H(q)$、`complexity` $= 0$。在点 $x$ 处，它精确等于 $-\log L$。
$x$ 上有 Gaussian 先验时，图的自由能于是是
$\mathbb E_q[-\log \pi] + \mathbb E_q[-\log L] - H(q) \ge -\log p(y)$，即变分界；测试套件检查该界及其大小（§2 的表）。

## 5. 设计决策

- **一个因子、一个似然参数。**近似只需要 $\ell$、其在 $z$ 中的导数与结果；因此似然是小类型，因子只需编写一次。只有 `loglikelihood` 的似然就能工作（中心差分、求积），测试套件以两种方式运行序数 probit，以互相检查。
- **固定 $A$ 与 $b$。**学习它们是单独的一步，与 `NonlinearFactor` 相同。
- **`SpecialFunctions` 作为依赖**，为 `erfc`、`erfcx`（正态 CDF 的深低尾部，即 $\log\Phi$ 不能下溢的地方）、`logfactorial` 与不完全 Gamma 函数（Poisson
  尾）。$\log(\Phi(a) - \Phi(b))$ 在能够避免抵消的尾部计算。
- **腔从不被乘进来。**与这里每个因子一样，先验参数只用于确定近似的位置；消息是 $q$
  除以它。

## 6. 怎么测试

`test/runtests.jl`，对细网格上的蛮力求积：Poisson 的 EP 矩与证据（到
$10^{-8}$）与 Laplace 模式和曲率；大计数情形；序数 probit 每类别的闭式
EP 矩与证据，有限差分导数的求积路径与它们对照，其闭式导数与中心差分对照；尾部深处的有限梯度；经一个预测器读出的二维隐变量（沿 $A$ 的行的秩一消息、后验的精确条件结构）；闭式与求积的预测、合并的 Poisson 尾、点处的精确概率；二元 Poisson 的归一化、均值与协方差 $\lambda_3$、其精确导数、其预测网格、其 EP 均值对二维网格（Laplace 在模式处，那里与均值相差超过
0.05）；无腔的消息；图中（先验、Poisson 观测、数据）收敛到单因子答案与自由能界。

## 7. 缺失

- **阻尼与重复 EP 扫掠**，为带环图提供，因为多个似然位会互相精化对方的腔；目前调度会重算消息，但无阻尼。
- **一个隐变量的多个独立观测**作为分开的位。大 $k$ 的
  `PoissonLikelihood(k)` 在 Laplace 下可行，在 EP 下不可行（张量网格有
  $\texttt{order}^k$ 个点）；可每观测使用一个因子，或改用 Laplace。
- **可学的 $A$、$b$、切点与尺度**，及 `log_evidence` 对它们的梯度。
- **更多似然**：logit 链接、负二项（过散计数）、零膨胀、删失与截断观测。
- **软观测**：$y$ 必须是点（`DiracBelief`）。
- **求积规则**（稀疏网格），给 $k > 4$。

## 8. 预测自由能

$y$ 未观测时，`local_free_energy` 保留两个坐标：
`fit` $= \mathbb E_x\,H(Y \mid x)$、
`negentropy` $= -\mathbb E_x\,H(Y \mid x) - H(x)$。其和同前是 $-H(x)$，但现在，除简单求和外的标量化能够看到真实的拟合与熵（此前两者都置 0，因为它们相消）。序数熵精确地对其类别求和。计数似然在其整个支撑上求和——而非合并的预测网格——使用几何尾界与硬工作上限（见下面 LP-018 节）。Gaussian $x$ 上的期望使用 Gauss–Hermite 求积，因而是近似。没有 `_conditional_entropy` 方法的似然会抛出异常。在 "predictive free energy retains conditional entropy" 中测试。

相关：[[nonlinear]]、[[constraint]]、[[Belief Algebra]]、[[Categorical Belief]]

## LP-018：有界熵与稳定的序数区间（2026-10-29）

Poisson 熵使用以模式为中心的相对概率，并在求和后归一化。模式之外
$p_{n+k}\le p_n r^k$，其中 $r=\lambda/(n+1)<1$。一旦 $p_n<e^{-1}$，
$-p\log p$ 的单调性以
$-p_n\log(p_n)/(1-r)-p_n\log(r)r/(1-r)^2$ 界住剩余熵。两个停止规则都不会从一中扣除舍入后的累积质量。`maxterms` 会抛出异常，而不是无限循环。二元熵用同样的几何界选择每个边际的支撑，并在求值联合网格前检查 `maxcells`；它可以拒绝过大的网格。

序数概率用对称尾与 `expm1` 做对数差。LP-114（Q42、LT-M2）把远尾的逆
Mills 比计算为到端点的距离加一个连分数。该分数的负导数给出条件方差。对数密度变化小的有限类别在宽度缩放的坐标中用 Gauss–Legendre 积分。其他有限尾类别使用以近端点为中心的矩移除远尾。先计算宽度，再中心化区间。溢出的端点或宽度视为无穷：类别那时是半无限的。EP 方差采用条件 Gaussian 方差与缩放截断方差之和。
Q42 回归检查两个符号、有限区间和半无限区间，以及均值、尺度和切点中的导数，并与 256 位参考对照。

证据：`test/lp018.jl` 的 "LP-018.1 bounded Poisson predictive entropy"
（独立 256 位 Poisson 递归与二元卷积）、"LP-018.8 ordinal narrow
intervals and both tails"（256 位正态区间概率与导数、含被报告的类别与
$[8,9]$、$[-9,-8]$、带零与平移的预测器）。2026-10-29 的完整顶层运行测得
在 32 个速率上，Poisson 熵的最大绝对误差为
`8.881784197001252e-16`，且 `H(500) = 4.526075748658402`。

## 元素类型

计算跟随它所读的参数、噪声、进入消息与数据的 Julia 提升；不会为强行指定结果类型而转换数据和参数。常数与数值超参数在使用处转换。

因子矩阵、序数切点/尺度与倾斜矩是泛型的。默认值是中性的恒等/零，或跟随所给切点；所给浮点参数保持不变。阶乘常数、Gaussian 常数、Newton 阻尼与求积节点/
权重以相应的标量类型参与算术。Q4 按下述改变构造精度。精确能量的零值以
`false` 表示。Float32 下，预测器秩检测取既有相对阈值与按 epsilon 缩放的维度阈值中的较大者（Float64 保留既有阈值），因此 Float32 秩亏协方差不会保留舍入产生的特征值。这不会为特征分解、Newton 或求积算法添加新的 AD 支持。

检查：`lib/Lenticulum.jl/test/p31_element_type.jl`。本实现并不声称覆盖每一种混合精度、导数或设备配置。

## 元素类型（Q4）

Laplace 与求积草稿数组从倾斜问题取类型。Gauss–Hermite 节点与权重以原始精度生成，并在与对偶一起使用时带零切量。阶大于一时，三对角求解器仍需 LAPACK。标量预测器可直接用其方差作为特征值。无穷的序数端点在标准化坐标中是常数，且带零切量。概率尾与线搜索阈值保留其绝对含义，并在使用前转换。秩截断保留其
`1e-12` 的既有相对下限，并可在舍入需要时按维数与原始 epsilon 的乘积增长。离散计数标签保留其既有 Float64 表示。

只对预测器均值求导时，协方差特征系统保留协方差的类型。这保持了
`test/ad_matrix.jl` 中二维 Poisson Laplace 情形固定的重复谱。精确的默认恒等和零偏置保留其布尔存储。

## 设备数组（Q7）

预测器与倾斜用适配的缓冲。预测器协方差的特征分解通过宿主谱辅助器完成。与数据无关的 Gauss–Hermite 网格在宿主上生成，并放到预测器后端。计数、类别决策与标量特殊函数求值用标量约简。预测器、位、预测权重与残差能量保留数组后端。

## LP-094 part 2（2026-11-27，Q19 评审的元素类型）

**发现 9。**存储的 `A`/`b` 曾被转换到输入的元素类型（`_predictor_parameter(eltype(v), f.A)`），当因子里存储对偶时会抛出
`Float64(::Dual)`。`_predictor`、`_tilted`、`_site_message` 与
`_expansion_message` 现在转换到
`_predictor_eltype(eltype(x), f)`：取输入的类型，仅在 `f.A`/`f.b` 有对偶类元素类型时加宽（`stop_gradient(zero(E)) isa E` 区分普通浮点与对偶）。普通
Float64 的 `A` 配 Float32 输入仍转 Float32，与存储常数的行为相同。测试：
`test/lp094.jl`，发现 9（对偶情形与中心差分对照）。

## Q20 设备消息路径

直接序数 probit 构造器在宿主拷贝上检查递增切点，并把验证过的浮点切点存到输入设备上。

仿射似然构造器保留其设备预测器矩阵，并为省略的偏置使用该存储。

## LP-114 倾斜模式

回溯下限处的候选未通过接受时，Newton 求解器保留其当前模式与曲率。接受一步后，若步长位于原始 epsilon 与迭代最大绝对坐标的乘积范围内，它也会停止。相对目标松量取原松量与原始 epsilon 中的较大者，因此舍入余量在 Float32 中可表示。

## LP-114 默认导数

数值回退按一加上绝对原始值缩放每个坐标的步长。一阶差分使用机器精度的立方根。直接对称二阶差分使用其四次方根，包括用于混合偏导的四点模板。回退对设备输入则在宿主值上运行模板，并把梯度与 Hessian 返回到工作设备。
