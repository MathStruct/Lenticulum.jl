#implementation

> `LikelihoodFactor`：Gaussian 隐变量 $x$ 经线性预测器的**非 Gaussian 似
> 然**被观测，$p(y \mid x) = L(y \mid Ax + b)$，用于计数、相依计数与有序类
> 别。到 $x$ 的消息保持 Gaussian——经 Laplace 近似或期望传播；到 $y$ 的消
> 息是离散结果上的预测分布、一个 `CategoricalBelief`。

> 来源：代码：`likelihood.jl`、`nonlinear.jl`、`beliefs.jl`；Minka, *Expectation Propagation for approximate Bayesian inference*, UAI 2001；Tierney & Kadane, *Accurate Approximations for Posterior Moments and Marginal Densities*, JASA 1986（Laplace 近似）；Liu & Pierce, *A Note on Gauss–Hermite Quadrature*, Biometrika 1994（自适应规则）；Golub & Welsch, *Calculation of Gauss Quadrature Rules*, Math. Comp. 1969；McCullagh, *Regression Models for Ordinal Data*, JRSS B 1980；Holgate, *Estimation for the Bivariate Poisson Distribution*, Biometrika 1964
>
> 文献：[[Bibliography#^minka2001ep|Minka 2001]] · [[Bibliography#^tierney1986laplace|Tierney & Kadane 1986]] · [[Bibliography#^liu1994gausshermite|Liu & Pierce 1994]] · [[Bibliography#^golub1969gauss|Golub & Welsch 1969]] · [[Bibliography#^mccullagh1980ordinal|McCullagh 1980]] · [[Bibliography#^holgate1964bivariate|Holgate 1964]]
>
> 理论：[[Belief Algebra]] §4 · [[Beliefs]] · [[Categorical Belief]] · [[nonlinear]]

## 图自由能的边方向

`LikelihoodFactor` 声明 `Mycelium.uses_cavity == true`：为其观测与预测局部
自由能读进入的证据与输入信念。图自由能求值以 `ArgumentError` 拒绝附接的
`Emitting()` 边；若该通道也必须发消息请用 `Bidirectional()`。被允许边上缺
失的消息保留既有局部行为。见 [[free_energy]] 与
[[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 1. 因子

似然只经线性预测器 $z = Ax + b \in \mathbb R^k$ 读 $x$：

$$
p(y \mid x) = L(y \mid Ax + b).
$$

`A`（$k \times n$）与 `b` 固定。这是广义线性模型的结构，也是使近似便宜的
东西：无论 $x$ 的维数，非 Gaussian 部分住在 $k$ 维里。

| likelihood | $y$ | $z$ | $L(y \mid z)$ | log-concave |
|---|---|---|---|---|
| `PoissonLikelihood(k)` | $k$ 个计数 | $k$ 个对数率 | $\prod_j \mathrm{Poisson}(y_j; e^{z_j})$ | yes |
| `BivariatePoissonLikelihood()` | 2 个计数 | $\log\lambda_{1,2,3}$ | $y_1 = w_1 + w_3$、$y_2 = w_2 + w_3$、$w_i \sim \mathrm{Poisson}(\lambda_i)$ | no |
| `OrdinalProbitLikelihood(c; scale)` | 类别 $1 \dots K$ | 1 | $\Phi\bigl(\tfrac{c_k - z}{\sigma}\bigr) - \Phi\bigl(\tfrac{c_{k-1} - z}{\sigma}\bigr)$ | yes |

二元 Poisson 有 $\operatorname{Cov}(y_1, y_2) = \lambda_3$，所以共享一个原因的两个计
数可以不出族地建模。单切点的序数 probit 是二元 probit。

新似然是 `AbstractLikelihood` 的子类型、带 `npredictors`、`obsdim` 与
`loglikelihood`。导数默认中心差分、EP 矩默认求积，所以对每个规则够了；闭
式导数与 `outcomes`（供预测）可选。

## 2. 到 $x$ 的消息：腔乘似然，做 Gaussian

反向，因子收到**腔**（`prior` 参数：进入 $x$ 的其他消息之积）与观测的
$y$。精确后验 $\text{cavity}(x)\, L(y \mid Ax+b)$ 不是 Gaussian；消息是近似
它的 Gaussian $q$、除以腔。

**在预测器坐标中工作。**腔 $\mathcal N(m, S)$ 给
$z \sim \mathcal N(\mu_z, \Sigma_z)$、$\Sigma_z = ASA^\top$。在 $\Sigma_z$
的值域上写 $z = \mu_z + U\zeta$、$\zeta \sim \mathcal N(0, D)$（特征分
解，所以奇异的 $\Sigma_z$ 也行：被偏置固定的预测器、或多于隐变量的预测
器）。似然只经 $\zeta$ 依赖 $x$，所以精确后验是腔的条件 $x \mid \zeta$ 乘
$\zeta$ 的倾斜分布。于是满足
$\mathcal N(\zeta; 0, D)\, s(\zeta) = q(\zeta)$ 的 Gaussian 位 $s(\zeta)$、
经 $\zeta = U^\top(Ax + b - \mu_z)$ 映回，给出 $\zeta$-边际为 $q(\zeta)$、
条件精确的 $q(x)$。消息就是那个位、$x$ 上精度
$A^\top U \Lambda_s U^\top A$ 的 Gaussian：秩至多 $k$、只在 $A$ 的行方向有
信息。

两个方法在 $q(\zeta)$ 上不同：

| method | $q(\zeta)$ | how |
|---|---|---|
| `Laplace()` | 倾斜密度的模式与曲率 | 带回溯的 Newton（密度非对数凹处 Levenberg 阻尼） |
| `ExpectationPropagation()` | 其均值与协方差（KL 投影） | 自适应 Gauss–Hermite：每维 `order` 个点的张量规则、以 Laplace 近似为中心与尺度；序数 probit 有闭式 |

自适应规则要紧。宽腔下的大计数其似然远窄于腔，放在腔上的规则几乎不在质量
处放节点。以模式为中心后就在：log-rate 空间 $\mathcal N(0, 4)$ 下
$y = 50$ 时、矩匹配蛮力到 $10^{-7}$（测试套件）。节点处只读倾斜对数密度的
值、每节点一次 `loglikelihood` 调用（`_tilted_logdensity`）；它曾在那里
也求梯度与 Hessian、对有限差分导数的似然每节点 $4k^2 + 2k + 1$ 次调用
（LP-113，LT-H2；`test/lp113.jl` 数调用）。

**各自多好**，单 Poisson 观测、$x \sim \mathcal N(0.5, 0.3)$、$y = 3$，对
400 001 个点上的蛮力求积（`test/runtests.jl`）：

| | posterior mean error | variance error | $\log p(y)$ error | Bethe $F + \log p(y)$ |
|---|---|---|---|---|
| Laplace | $3.5 \times 10^{-2}$ | $1.4 \times 10^{-3}$ | $3.0 \times 10^{-3}$ | $6.2 \times 10^{-3}$ |
| EP | $1 \times 10^{-11}$ | $4 \times 10^{-11}$ | $6 \times 10^{-13}$ | $2.4 \times 10^{-3}$ |

EP 的矩与证据到求积精度精确；末列剩下的缺口是变分的，因为 Bethe 自由能
在真后验的位置求值 Gaussian $q$、且它为正，恰如界必须的。

**无腔。**腔缺席或非正常时没有可以安放近似的地方。部分平坦的
`ExtendedGaussian` 腔算非正常（LP-113，LT-H7：之前抛出）。与
`NonlinearFactor` 一样，因子在给了 `x0` 时发 $\log L$ 在其处的二阶展开
（从那里一步 Newton）、否则无信息消息。图中用
`SequentialSchedule(tasks(tree_schedule(g)))`，使腔到达后重算消息（先验、
观测与数据三遍扫掠）。

**对数凹性。**对数凹似然，倾斜方差不超腔方差、曲率为负，所以每条消息有半
正定精度。二元 Poisson 非对数凹：其 Hessian 是
$v\, s s^\top - \operatorname{diag}(\lambda)$、$v$ 是共享部分 $w_3$ 的后验
方差，消息可以有不定精度。EP 中这合法（后验保持正常），但单独一条消息那
时不是信念。

## 3. 到 $y$ 的消息：结果上的预测

前向，因子把 $x$ 上的信念穿过似然推：
$P(y = o) = \mathbb E\, L(o \mid Ax + b)$、对 `outcomes(lik)` 的每个结果
$o$、按结果标注的 `CategoricalBelief`，经
$\operatorname{Cov}(Ax + b)$ 值域上的 Gauss–Hermite 求积（点处精确；序数
probit 闭式，其预测是同一公式配 $\sigma^2$ 换成
$\sigma^2 + a^\top S a$）。

计数似然的结果是网格 $\{0, \dots, N\}^k$（`maxcount = N`）、每坐标的顶
值代表"$N$ 或更多"：尾部被合并而非丢弃，预测保留全部质量、和为一。二元
Poisson 的合并边际用
$y_1 \sim \mathrm{Poisson}(\lambda_1 + \lambda_3)$、联合尾部是剩余部分。

`predictive(f, belief)` 是图外的同一计算，`log_evidence(f, cavity, y)` 是倾
斜分布的对数归一化因子（Laplace 证据、或 EP 的求积）：其梯度按证据拟合超
参数的量。

## 4. Bethe 贡献

`local_free_energy` 以 $q$ 替换因子信念求值因子项：
`fit` $= \mathbb E_q[-\log L(y \mid Ax+b)]$ 按求积、
`negentropy` $= -H(q)$、`complexity` $= 0$。点 $x$ 处它是 $-\log L$ 精确。
$x$ 上有 Gaussian 先验时图的自由能于是是
$\mathbb E_q[-\log \pi] + \mathbb E_q[-\log L] - H(q) \ge -\log p(y)$、变分
界，测试套件检查界与其大小（§2 的表）。

## 5. 设计决策

- **一个因子、一个似然参数。**近似只需要 $\ell$、其在 $z$ 中的导数与结
  果；所以似然是小类型、因子写一次。只有 `loglikelihood` 的似然就能工作
  （中心差分、求积），测试套件把序数 probit 两种方式都跑以互相检查。
- **固定 $A$ 与 $b$。**学它们是单独一步、同 `NonlinearFactor`。
- **`SpecialFunctions` 作为依赖**，为 `erfc`、`erfcx`（正常 CDF 的低尾部
  深处、$\log\Phi$ 不能下溢的地方）、`logfactorial` 与不完全 Gamma（Poisson
  尾）。$\log(\Phi(a) - \Phi(b))$ 在避免抵消的那条尾中计算。
- **腔从不被乘进来。**与这里每个因子一样，先验参数只安放近似；消息是 $q$
  除以它。

## 6. 怎么测试

`test/runtests.jl`，对细网格上的蛮力求积：Poisson 的 EP 矩与证据（到
$10^{-8}$）与 Laplace 模式和曲率；大计数情形；序数 probit 每类别的闭式
EP 矩与证据、有限差分导数的求积路径对照它们、其闭式导数对照中心差分；尾
部深处的有限梯度；经一个预测器读出的二维隐变量（沿 $A$ 的行的秩一消
息、后验的精确条件结构）；闭式与求积的预测、合并的 Poisson 尾、点处的精
确概率；二元 Poisson 的归一化、均值与协方差 $\lambda_3$、其精确导数、其
预测网格、其 EP 均值对二维网格（Laplace 在模式处、那里与均值差超
0.05）；无腔的消息；图中（先验、Poisson 观测、数据）收敛到单因子答案与自
由能界。

## 7. 缺失

- **阻尼与重复 EP 扫掠**，给带环图——多个似然位互相精化对方的腔；今天调
  度重算消息、无阻尼。
- **一个隐变量的多个独立观测**作为分开的位。大 $k$ 的
  `PoissonLikelihood(k)` Laplace 下可行、EP 下不行（张量网格有
  $\texttt{order}^k$ 个点）；每观测一个因子、或用 Laplace。
- **可学的 $A$、$b$、切点与尺度**，及 `log_evidence` 对它们的梯度。
- **更多似然**：logit 链接、负二项（过散计数）、零膨胀、删失与截断观测。
- **软观测**：$y$ 必须是点（`DiracBelief`）。
- **求积规则**（稀疏网格），给 $k > 4$。

## 8. 预测自由能

$y$ 未观测时，`local_free_energy` 保留两个坐标：
`fit` $= \mathbb E_x\,H(Y \mid x)$、
`negentropy` $= -\mathbb E_x\,H(Y \mid x) - H(x)$。其和同前是 $-H(x)$，但
现在非平凡求和之外的标量化看到真实的拟合与熵（此前两者都置 0，因为它们
相消）。序数熵精确对其类别求和。计数似然对其整个支撑求和——而非合并的预
测网格——用几何尾界与硬工作上限（见下面 LP-018 节）。Gaussian $x$ 上的期
望用 Gauss–Hermite 求积、是近似。没有 `_conditional_entropy` 方法的似然抛
出。在 "predictive free energy retains conditional entropy" 中测试。

相关：[[nonlinear]]、[[constraint]]、[[Belief Algebra]]、[[Categorical Belief]]

## LP-018：有界熵与稳定的序数区间（2026-10-29）

Poisson 熵用以模式为中心的相对概率、求和后归一。模式之外
$p_{n+k}\le p_n r^k$、$r=\lambda/(n+1)<1$。一旦 $p_n<e^{-1}$，
$-p\log p$ 的单调性以
$-p_n\log(p_n)/(1-r)-p_n\log(r)r/(1-r)^2$ 界住剩余熵。两个停止规则都不
从一减去舍入的累积质量。`maxterms` 抛出而非无限循环。二元熵用同样的几何
界选每个边际的支撑、求值联合网格前检查 `maxcells`；它可以拒绝过大的网
格。

序数概率用对称尾与 `expm1` 做对数差。LP-114（Q42、LT-M2）把远尾的逆
Mills 比算作到端点的距离加一个连分数。该分数的负导数给条件方差。对数密度
变化小的有限类别在宽度缩放的坐标中用 Gauss–Legendre 积分。其他有限尾类别
以近端点为中心的矩移除远尾。宽度在中心化区间之前算。溢出的端点或宽度算
无穷：类别那时是半无限的。EP 方差用条件 Gaussian 方差与缩放截断方差的和。
Q42 回归检查两个符号、有限与半无限区间、以及均值、尺度与切点中的导数对
照 256 位参考。

证据：`test/lp018.jl` 的 "LP-018.1 bounded Poisson predictive entropy"
（独立 256 位 Poisson 递归与二元卷积）、"LP-018.8 ordinal narrow
intervals and both tails"（256 位正态区间概率与导数、含被报告的类别与
$[8,9]$、$[-9,-8]$、带零与平移的预测器）。2026-10-29 的完整顶层运行测得
32 个速率上 Poisson 熵的最大绝对误差
`8.881784197001252e-16`、`H(500) = 4.526075748658402`。

## 元素类型

计算跟随它所读的参数、噪声、进入消息与数据的 Julia 提升；不转换数据与参数
以强求结果类型。常数与数值超参数在使用处转换。

因子矩阵、序数切点/尺度与倾斜矩是泛型的。默认是中性的恒等/零或跟随所给切
点；所给浮点参数被保留。阶乘常数、Gaussian 常数、Newton 阻尼与求积节点/
权重以其标量类型进入算术。Q4 按下述改变构造精度。精确能量的零是
`false`。Float32 下，预测器秩检测取既有相对阈值与按 epsilon 缩放的维度阈
值中的大者（Float64 保留既有阈值），所以 Float32 秩亏协方差不保留舍入特征
值。这不给特征/Newton/求积算法加新 AD 支持。

检查：`lib/Lenticulum.jl/test/p31_element_type.jl`。本实现不主张覆盖每一
种混合精度、导数或设备配置。

## 元素类型（Q4）

Laplace 与求积草稿数组从倾斜问题取类型。Gauss–Hermite 节点与权重以原始精
度生成、与对偶一起用时带零切量。阶大于一时三对角求解器仍需 LAPACK。标量
预测器可直接用其方差作为特征值。无穷的序数端点在标准化坐标中是常数、带零
切量。概率尾与线搜索阈值保留其绝对含义、使用前转换。秩截断保留其
`1e-12` 的既有相对下限、在舍入需要时按维数乘原始 epsilon 增长。离散计数标
签保留其既有 Float64 表示。

只对预测器均值求导时协方差特征系统保留协方差的类型。这保留了
`test/ad_matrix.jl` 中二维 Poisson Laplace 情形固定的重复谱。精确的默认恒
等与零偏置保留其布尔存储。

## 设备数组（Q7）

预测器与倾斜用适配的缓冲。预测器协方差的特征分解走宿主谱辅助器。与数据无
关的 Gauss–Hermite 网格在宿主上生成、放到预测器后端。计数、类别决策与标
量特殊函数求值用标量约简。预测器、位、预测权重与残差能量保留数组后端。

## LP-094 part 2（2026-11-27，Q19 评审的元素类型）

**发现 9。**存储的 `A`/`b` 曾被转换到输入的元素类型
（`_predictor_parameter(eltype(v), f.A)`）、因子里存对偶时抛
`Float64(::Dual)`。`_predictor`、`_tilted`、`_site_message` 与
`_expansion_message` 现在转换到
`_predictor_eltype(eltype(x), f)`：输入的类型、仅在 `f.A`/`f.b` 有对偶类
元素类型时加宽（`stop_gradient(zero(E)) isa E` 区分普通浮点与对偶）。普通
Float64 的 `A` 配 Float32 输入仍转 Float32、如存储常数那样。测试：
`test/lp094.jl`，发现 9（对偶情形对照中心差分）。

## Q20 设备消息路径

直接序数 probit 构造器在宿主拷贝上检查递增切点、把验证过的浮点切点存到输
入设备上。

仿射似然构造器保留其设备预测器矩阵、并为省略的偏置用该存储。

## LP-114 倾斜模式

回溯下限处的候选未通过接受时，Newton 求解器保留其当前模式与曲率。接受一步
后，步长在原始 epsilon 乘迭代最大绝对坐标内时它也停。相对目标松量取原松量
与原始 epsilon 的大者，所以舍入余量在 Float32 中可表示。

## LP-114 默认导数

数值回退按一加绝对原始值缩放每坐标的步。一阶差分用机器 epsilon 的立方
根。直接对称二阶差分用其四次方根、含混合偏导的四点模板。回退对设备输入在
宿主值上跑模板、把梯度与 Hessian 返回到工作设备。
