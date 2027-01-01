#implementation

> `NonlinearFactor`：对手写 $f$ 的 $p(y\mid x) = \mathcal N(y; f(x), Q)$，经
> 线性化（扩展 Kalman 滤波）或无迹变换（unscented Kalman 滤波）给出
> Gaussian 消息。已知物理需要的因子：一个量测模型或已知动力学，与同一张
> 图里学得的关系并排。

> 来源：代码：`nonlinear.jl`、`gaussian.jl`；Julier & Uhlmann, *A New Extension of the Kalman Filter to Nonlinear Systems*, 1997；Wan & van der Merwe, *The Unscented Kalman Filter for Nonlinear Estimation*, 2000；Bell & Cathey, *The iterated Kalman filter update as a Gauss–Newton method*, IEEE TAC 1993；García-Fernández, Svensson & Särkkä, *Iterated Posterior Linearization Smoother*, IEEE TAC 2017；RxInfer 的 delta 节点近似（[[Sharing Types with RxInfer]] §4）
>
> 文献：[[Bibliography#^julier1997ukf|Julier & Uhlmann 1997]] · [[Bibliography#^wan2000ukf|Wan & van der Merwe 2000]] · [[Bibliography#^bell1993iekf|Bell & Cathey 1993]] · [[Bibliography#^garciafernandez2017iterated|García-Fernández et al. 2017]]
>
> 理论：[[Belief Algebra]] · [[RxInfer as a Backend]] · [[Open Problems in Implicit Diffusion Learning]]

## 图自由能的边方向

`NonlinearFactor` 声明 `Mycelium.uses_cavity == true`：它在进入的信念处线性
化，然后把那些消息传给 Gaussian 局部自由能。图自由能求值以 `ArgumentError`
拒绝附接的 `Emitting()` 边；若该通道也必须发消息请用 `Bidirectional()`。被
允许边上缺失的消息保留既有局部行为。见 [[free_energy]] 与
[[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 1. 一个局部线性模型，然后 GaussianFactor 的代数

每条消息经局部模型
$y \approx Ax + b + \nu$、$\nu \sim \mathcal N(0, Q + \Omega)$，围绕 $x$
上的展开信念 $\mathcal N(\bar x, P)$（`linearize`）：

| method | $A$ | $b$ | $\Omega$ |
|---|---|---|---|
| `Linearization()` | $\partial f(\bar x)$ | $f(\bar x) - A\bar x$ | 0 |
| `Unscented()` | $2n+1$ 个 sigma 点上的 $C_{xy}^\top P^{-1}$ | $\bar y - A\bar x$ | $S_{yy} - APA^\top$ |

无迹那一行是统计线性回归：在信念上最好解释 $f$ 的直线、加上它解释不了的散
布。之后消息是 $(A, b, Q + \Omega)$ 的 `GaussianFactor` 的：前向
$\mathcal N(Am + b, ASA^\top + \Omega + Q)$、反向似然
$\mathcal N^{-1}(A^\top R^{-1}(m_y - b), A^\top R^{-1}A)$、
$R = Q + \Omega + S_y$。

## 2. 在哪里线性化

- **前向**围绕 $x$ 上的进入信念。点输入精确：$\mathcal N(f(x), Q)$。
- **反向**围绕**腔**——`factor_message` 的 `prior` 参数（进入 $x$ 的其他消
  息之积），Mycelium 本就传它。它只用作展开点、从不被乘进来，所以没有东西
  被数两次；且调度再扫掠时腔变尖、线性化改善（期望传播的模式）。无腔时消
  息无信息，除非因子被给了 `x0`。这使消息依赖调度：`TreeSchedule` 跑一遍
  扫掠、可能在腔到达之前到因子，所以用
  `SequentialSchedule(tasks(tree_schedule(g)))`、扫到消息不再变（先验、
  量测与数据三遍）。
- **`invert`** 把后验重线性化 `iterations` 次：`Linearization` 下那是迭代
  EKF、即 MAP 上的 Gauss–Newton；`Unscented` 下是迭代后验线性化。在
  $x \sim \mathcal N(1, 0.5^2)$、$y = x^3 + \mathcal N(0, 0.1^2)$、$y = 2$
  上，三十次迭代到 MAP 达 $10^{-5}$、协方差是那里的 Gauss–Newton 曲率；
  一步 EKF 明显偏。

## 3. 设计决策

- **无 AD 依赖。**Jacobian 是用户的 `jacobian(x)` 或中心差分，如扩散包的
  回退；传 `x -> ForwardDiff.jacobian(f, x)` 得精确的。两者对元素类型泛
  型：对偶展开点（ForwardDiff）下 Jacobian 是对偶矩阵、有限差分步取自值
  （P21；`gaussian.md` 的 "Dual inputs on the flat path"；
  `test/forms_crossing.jl`）。
- **写在这里、不借。**ReactiveMP 有这些近似，但导入它会使 `Lenticulum` 为
  约 150 行依赖 RxInfer 的引擎（[[Sharing Types with RxInfer]] §4）。
- **不可学习。**`f` 固定、`ps` 为空。带梯度的参数化 $f(x, \theta)$ 是单独
  一步。
- **自由能是线性模型的。**`local_free_energy` 围绕 $x$ 上的进入信念建局部
  模型的 `GaussianFactor`；仿射 $f$ 精确、其余是通常的 EKF/UKF 证据近似。

## 4. 怎么测试

`test/runtests.jl`：仿射 $f$ 下两个方法两个方向都精确给出 `GaussianFactor`
的消息与自由能；$y = x^2$ 下无迹前向消息有精确均值 $m^2 + s^2$ 与方差
$4m^2s^2 + 2s^4$、线性化的没有；有限差分 Jacobian 匹配所给的；迭代求逆到
MAP；图中（先验、$x^3$ 量测、数据）重复扫掠收敛到一个 EKF 更新。

## 5. 缺失

$f$ 中可学的参数；Gauss–Hermite 与求积规则；CVI；以及跨多个通道的多输入
函数 $y = f(x_1, \dots, x_k)$（今天一个输入通道、可以是堆叠向量）。

## 6. 迭代消息

`iterations > 1` 时，`likelihood_message` 跑后验重线性化循环、返回最终的
Gaussian 位；`invert` 是该位与 $\pi$ 的一次合并，图消息（`factor_message`）
用同一例程。所以 BP 消息是后验 `invert` 返回的位（L-ADR-0006）。两个方法、
$y = x^2$、四次迭代测试，并在公共一致性检查器中。缺席的腔当平凡的用、其
后验是位本身。带平坦方向的迭代后验没有可重线性化的矩、循环返回当前位
（LP-114，`test/lp114.jl` 的 LT-M1a 与 LT-M1b）。

相关：[[constraint]]、[[likelihood]]（非 Gaussian 观测）、[[Belief
Algebra]]、[[Sharing Types with RxInfer]]

## LP-018 协方差验证（2026-10-29）

与 Gaussian 因子相同：先对 `nout` 检查噪声形状、再对称性、再正定性。这防
止二维残差上的一维度量、防止 `Symmetric(Q)` 读一个三角就接受非对称协方
差。形状与对称性失败是带清楚消息的 `ArgumentError`。证据：
`test/lp018.jl` 的 "LP-018.7 residual covariance validation"，对约束与
非线性构造器。

## 2026-11-10 的评审

**`Unscented` 的默认散布是 `α = 1`。**sigma 点在
$\bar x \pm \alpha\sqrt{n + \kappa}$ 个标准差处。Wan & van der Merwe 的
$\alpha = 10^{-3}$（旧默认）把它们放在距均值千分之一个标准差处、中心权约
$-10^6$：回归只在 $f$ 局部二次的地方看到它，所以线性模型及其残差协方差
$\Omega$ 在信念尺度上对非线性一无所载、权在抵消上花掉约六位。$\alpha =
1$、$\kappa = 0$、$\beta = 2$ 时均值的中心权为 0、协方差的为 2、$\Omega$
无需钳制即半正定。套件的检查（$y = x^2$：$\mathbb E y = m^2 + s^2$、
$\operatorname{Var} y = 4m^2s^2 + 2s^4$）两种设置都成立。

**自由能是线性模型的。**`local_free_energy` 返回噪声
$Q + \Omega$ 的局部线性模型的自由能、含
$\tfrac12\log\det 2\pi(Q + \Omega)$：近似模型的证据、如扩展或 unscented
Kalman 滤波所报告的。它既不是
$\mathbb E_b[-\log\mathcal N(y; f(x), Q)] - H(b)$ 的界也不是其估计。它在
$x$ 上的进入消息处线性化、而 `iterations > 1` 的反向消息在后验处线性化；
多于一次迭代时消息与自由能描述两个线性模型、自由能在消息到达的不动点处不
稳定。

**部分平坦输入。**`y` 上部分平坦的消息（来自图更深处秩亏的似然）经线性模
型的关系与平坦方向极限，如 `GaussianFactor`（[[lib/Lenticulum.jl/src/gaussian|gaussian]] 的
"Improper inputs"）；线性模型系数秩亏时反向消息声明非正常。

## x 上无输入（P28，2026-11-17）

**理论。**$x$ 什么都不知道时，$y = f(x) + \varepsilon$ 仍说 $y$ 在 $f$
的像附近，$n_{\text{in}} < n_{\text{out}}$ 时那是真子流形。该消息不是
Gaussian。它在点 $x_0$ 的局部线性版本是线性模型
$y \approx Ax + b + \varepsilon$ 的消息、
$A = \partial f/\partial x\,(x_0)$、$b = f(x_0) - Ax_0$、$x$ 平：
$y$ 沿 $\operatorname{range}(A)$ 平、离开它 Gaussian，
[[lib/Lenticulum.jl/src/gaussian|gaussian]] "No input on x" 的闭式。它描述 $f(x_0)$ 处的切平
面，所以只在 $f$ 靠近平面的地方好。

**实现。**平坦的 $x$ 没有可线性化的点，所以用因子的 `x0`——无腔反向消息
已经用的那个点。`_nl_no_input_forward` 在那里线性化（点的无迹变换就是
Jacobian、两方法同一消息）并发 $(A, b, Q)$ 的 `GaussianFactor` 平路消
息。没有 `x0` 消息保持 `TrivialBelief()`。$x$ `Latent()`、$y$ 为目标——
Mycelium 在 $x$ 无消息时调用因子所需的极性（P3）——只在 `x0` 被设时由
`supported_polarities` 列出，所以无 `x0` 的因子行为如前。P3 "no
information" 的每种输入形式都被处理（无消息、`TrivialBelief()`、零精
度、处处平的扩展 Gaussian、它们的混合）。

**实测**（`test/p28_no_input.jl`）：$f(x) = \tanh(Wx + c)$、随机秩的随机
$W$、$n_{\text{in}}, n_{\text{out}} \in 1{:}4$、60 个因子、两方法、七种空
输入形式：精确 Jacobian 时每条消息等于手写 Jacobian 在 $x_0$ 处的闭式到
$10^{-8}$、且恰在 $\operatorname{null}(A^\top)$ 非空时为
`TrivialBelief()`；中心差分配满秩 $W$ 时到 $10^{-5}$。无 `x0` 时每条消息
是 `TrivialBelief()`。仿射 $f$ 给 `GaussianFactor` 的消息到 $10^{-10}$、
图中（$x$ 无其他因子、$y$ 上先验、20 个实例、
$n_{\text{in}} < n_{\text{out}}$）`infer!` 下 $y$ 的边际匹配
$x \sim \mathcal N(0, \tau I)$、`BigFloat` 中 $\tau = 10^{30}$ 的稠密后验
到 $10^{-8}$。

**困难：中心差分与秩。**$f$ 依赖的方向少于 $x$ 有的时候（$W$ 秩亏），
差分 Jacobian 带约 $10^{-10}$ 的误差、远高于秩测试的阈值
（$\max(n_{\text{in}}, n_{\text{out}})\,\varepsilon\,s_1$），所以它有满数
值秩、消息丢掉 $\operatorname{null}(A^\top)$ 的方向（测试抽取中的 21 个）。
自 P29 起差分 Jacobian 被截到其精度支持的秩（下一节）；测试现在也要求那些
抽取中的精确消息。

## 差分 Jacobian 的秩（P29，2026-11-17）

**问题。**消息的每个秩测试（`_rank_deficient`、平路的 $A^\top$ 零空间）
相对 $\varepsilon$。中心差分的 Jacobian 相对精确到约 $10^{-10}$，所以当
$\operatorname{rank}(\partial f/\partial x) = r < \min(n_{\text{in}}, n_{\text{out}})$
时其 $\min - r$ 个最小奇异值是该量级而非零。无输入的前向消息于是丢方向
（保守）、反向消息不被声明非正常：它作为精度有量级 $10^{-20}$ 特征值的
`GaussianBelief` 被发送、被后面的因子求逆。

**做了什么**（`nonlinear.jl` 的 `_rank_clean`）。$J$ 的每个表项得到误差界
$B_{ji} = R_{ji} + \tfrac13 \lvert J(h) - J(2h)\rvert_{ji}$：$f$ 的值在步上
与在平移点处的舍入，
$R_{ji} = \varepsilon\bigl((\lvert f^+_j\rvert + \lvert f^-_j\rvert)/2h_i + \lvert x_i\rvert\lvert J_{ji}\rvert/h_i\bigr)$，
加 Richardson 估计的截断误差。秩在每个表项的界至多 1 处决定：取对角二的
幂 $D_r$、$D_c$ 使 $B \le r c^\top$，

$$
\tilde J = D_r^{-1} J D_c^{-1}, \qquad \lVert \operatorname{error}(\tilde J)\rVert_2 \le \sqrt{n_{\text{out}} n_{\text{in}}},
$$

低于 $\kappa\sqrt{n_{\text{out}} n_{\text{in}}}$、$\kappa = 10$ 的 $\tilde
J$ 的奇异值经右侧的斜投影
$P = D_c^{-1}\tilde V_r \tilde V_r^\top D_c$ 截去：
$D_r^{-1}(JP)D_c^{-1}$ 是 $\tilde J$ 的截断 SVD、$JP$ 对下游的
$\varepsilon$-相对测试秩恰为 $r$。第一版用一个全局界（$\max\lvert
f\rvert$、最小步）；评审发现大小极不同的行
（$[10^{-3}x_1,\ 10^7 + x_2]$）或步（$x = [0, 10^6]$）会藏掉一个其自己
表项解析到 $10^{-12}$ 的 $10^{-3}$ 奇异值。

对偶数（ForwardDiff）下、从值算出的 $P$ 是常数，加上值为恰零的
$(J - \operatorname{value}(J))(I - P)$：它还回 $J$ 在被截方向的导数。没
有它，秩在点处改变的地方（$x_1 = 0$ 处的 $f(x) = x^2$）$J$ 的导数丢失那
些方向的表项（评审）。非有限的 $J$ 原样返回。

$J(2h)$ 花多 $2 n_{\text{in}}$ 次 $f$ 求值、只在灰色地带算：$J$ 的一个奇
异值低于 $10^{-3} s_1$、或舍入缩放的 $\tilde J$ 的低于
$10^3\sqrt{mn}$；良态的 $J$ 不多花。

由 `bench/p29_difference_rank.jl` 实测（20 000 个随机
$f = g(Wx + c)$、$g$ 为 $\tanh$、仿射、$\sin+$ 二次之一、按 $10^{\pm 2}$
缩放的随机秩 $W$；2026-11-17）：只有舍入界不够，1% 的抽取中原始误差超
它 94 倍以上、最高 $3 \cdot 10^4$，来自 $h^2 f'''$、它还离开 $J$ 的真值
域。带 Richardson 项时清理后的秩在 19 663 个抽取中等于精确的、从不超过
它、在 337 个中低于它——那里至多 $1.7 \cdot 10^{-8}$（18.7 个舍入界）的
精确奇异值被截、多为 $\tanh$ 的饱和坐标。截断使消息更自信（
$\operatorname{null}(A^\top)$ 多一个方向）；它被误差估计约束、没有被移除。
$\kappa$ 未调。

**测试**（`test/p29_rank_tolerance.jl`）：三个映射的 400 个抽取上、奇异
值可解析的每个实例（$(10^{-12} s_1, 10^{-5} s_1)$ 中没有、$10^{-6}$ 以下没
有）有精确秩、与精确 Jacobian 一致到 $10^{-5}$；秩低于
$n_{\text{in}}$ 的 $W$ 的反向消息是沿 $\operatorname{null}(A)$ 平的
`ExtendedGaussian`、等于精确 Jacobian 的消息；$f$ 的求值数（$2n_{\text{in}}$、灰区
$4n_{\text{in}}$）；穿过前向消息的 ForwardDiff 对照中心差分、秩 1 的
$W$；评审的三个发现（[[LP-050 Findings of the review of P29]]）；以及 P28
无输入测试去掉其 `@test_broken`。P29 之前的代码上第一测试集在 2344 项检查
中的 393 项失败。

**做不到。**整个落在差分误差之下的 Jacobian（饱和的 $\tanh$）被截为零、
如同 $f$ 在那里是常数；差分辨不出它、请传 `jacobian`。靠近误差界的奇异
值由 $\kappa$ 保留或截、不由 $f$；界是逐表项的，所以混合精度极不同的表项
的奇异值由粗的那些裁决。$S \ne 0$ 的无迹变换按回归拟合其 $A$、不被截。
穿过 `_jacobian` 的 Zygote 不变（它以改动建 $J$）。用户给的 Jacobian
原样使用。

**做不到。**在 `x0` 之外的地方线性化（平的 $x$ 没有均值；不使用 $y$ 的腔
来选点）。在 Jacobian 丢秩的 `x0` 处消息与线性模型一样自信：
$x_0 = 0$ 处的 $f(x) = x^2$ 给 $\mathcal N(f(x_0), Q)$、尽管 $y$ 取遍
$[0, \infty)$（[[LP-049 Findings of the review of P28]]，探针 7）；请把
`x0` 选在离临界点远处。$x$ 上部分平坦的输入前向（带平坦方向的扩展
Gaussian）仍无前向路径：`_moments` 像之前一样拒绝它。该极性的带环调度与
盘子未测试。

## 树捷径与腔（GH-15，2026-11-17）

反向消息在目标的腔处线性化，所以一遍树扫掠在 BP 下也未必是不动点；
`NonlinearFactor` 现在声明
`Mycelium.message_uses_cavity(::NonlinearFactor) = true`，使这样的树避开
`propagate!` 的单扫掠捷径（Mycelium `passing.md`）。测试：
`test/gh15_nonlinear_tree.jl`。

## 元素类型

计算跟随它所读的参数、噪声、进入消息与数据的 Julia 提升；不转换数据与参数
以强求结果类型。常数与数值超参数在使用处转换。

用户 Jacobian 与差分 Jacobian 保留其所读值的类型。差分规则保留既有 Float64
步；其他浮点类型用立方根 epsilon 步以避免相减几乎相同的函数值。秩误差缓冲
用原始类型。sigma 点调节字段保持 Float64、但以展开计算类型转换进入算术；
协方差分解与零残差协方差保留类型。用户函数与 Jacobian 决定自己的输出类
型。这不给之前不支持的分解加求导支持。

检查：`lib/Lenticulum.jl/test/p31_element_type.jl`。本实现不主张覆盖每一
种混合精度、导数或设备配置。

## 元素类型（Q4）

有限差分缓冲以展开点为其数组锚。误差尺度用原始 epsilon、保留历史的
Float64 差分步。无迹权重取展开矩的类型。一维时谱步可直接用标量方差。残差
协方差警告保留其相对 `1e-10` 阈值、在协方差类型中求值。存储的调节字段保
持 Float64 配置值、施加时转换。

## 设备数组（Q7）

Adapt 移动协方差与存储的展开点。无迹变换在其展开点的后端上建权重、经
core 宿主辅助器取其谱数据。用户给的映射或 Jacobian 为自己的计算提供设备
兼容的操作。

## Q20 设备构造器

直接构造器保留设备协方差存储、用感知存储的正定性检查。

LP-114 LT-M11g 在求值非线性函数及其 Jacobian 之后、在工作协方差的设备
上跑局部仿射乘积。观测可以供给设备、即便初始展开点在宿主上。

LP-114 LT-M17 验证有限非零的 alpha、在输入维数已知时要求正的
n + κ。任一符号的 alpha 给同一 sigma 点集。点与权的平方散布直接算作
alpha 平方乘 n + κ、避免 n 的减与再加。

LP-114 LT-L1c 从新鲜的 Jacobian 算反向位的秩、不给 Gaussian 秩备忘加表
项。
