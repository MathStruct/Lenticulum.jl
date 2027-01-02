#implementation

> `NonlinearFactor`：针对手写 $f$ 定义 $p(y\mid x) = \mathcal N(y; f(x), Q)$，通过线性化（扩展 Kalman 滤波）或无迹变换（无迹 Kalman 滤波）给出
> Gaussian 消息。这是已知物理所需的因子：一个量测模型或已知动力学，与同一张图中的学习关系并列。

> 来源：代码：`nonlinear.jl`、`gaussian.jl`；Julier & Uhlmann, *A New Extension of the Kalman Filter to Nonlinear Systems*, 1997；Wan & van der Merwe, *The Unscented Kalman Filter for Nonlinear Estimation*, 2000；Bell & Cathey, *The iterated Kalman filter update as a Gauss–Newton method*, IEEE TAC 1993；García-Fernández, Svensson & Särkkä, *Iterated Posterior Linearization Smoother*, IEEE TAC 2017；RxInfer 的 delta 节点近似（[[Sharing Types with RxInfer]] §4）
>
> 文献：[[Bibliography#^julier1997ukf|Julier & Uhlmann 1997]] · [[Bibliography#^wan2000ukf|Wan & van der Merwe 2000]] · [[Bibliography#^bell1993iekf|Bell & Cathey 1993]] · [[Bibliography#^garciafernandez2017iterated|García-Fernández et al. 2017]]
>
> 理论：[[Belief Algebra]] · [[RxInfer as a Backend]] · [[Open Problems in Implicit Diffusion Learning]]

## 图自由能的边方向

`NonlinearFactor` 声明 `Mycelium.uses_cavity == true`：它在输入信念处线性化，再把得到的消息传给 Gaussian 局部自由能计算。图自由能求值会以 `ArgumentError`
拒绝附接的 `Emitting()` 边；如果该通道还需要发送消息，请使用 `Bidirectional()`。允许的边上缺失消息时，保留现有的局部行为。见 [[free_energy]] 与
[[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 1. 一个局部线性模型，然后 GaussianFactor 的代数

每条消息经局部模型
$y \approx Ax + b + \nu$、$\nu \sim \mathcal N(0, Q + \Omega)$，围绕 $x$
上的展开信念 $\mathcal N(\bar x, P)$（`linearize`）：

| method | $A$ | $b$ | $\Omega$ |
|---|---|---|---|
| `Linearization()` | $\partial f(\bar x)$ | $f(\bar x) - A\bar x$ | 0 |
| `Unscented()` | $2n+1$ 个 sigma 点上的 $C_{xy}^\top P^{-1}$ | $\bar y - A\bar x$ | $S_{yy} - APA^\top$ |

无迹变换那一行是统计线性回归：它给出在信念下最佳解释 $f$ 的直线，以及无法解释的散布。之后，消息沿用 $(A, b, Q + \Omega)$ 下 `GaussianFactor` 的结果：前向为
$\mathcal N(Am + b, ASA^\top + \Omega + Q)$，反向似然为
$\mathcal N^{-1}(A^\top R^{-1}(m_y - b), A^\top R^{-1}A)$，其中
$R = Q + \Omega + S_y$。

## 2. 在哪里线性化

- **前向**围绕 $x$ 上的进入信念。点输入精确：$\mathcal N(f(x), Q)$。
- **反向**围绕**腔**——`factor_message` 的 `prior` 参数（进入 $x$ 的其他消息之积），Mycelium 本就传入它。腔只用作展开点，从不被乘入，因此不会重复计数；随着调度再次扫描，腔分布变得更集中，线性化也随之改善（期望传播的模式）。没有腔时消息不提供信息，除非给因子指定了 `x0`。这使消息依赖调度：`TreeSchedule` 只执行一遍扫描，可能在腔到达前就处理到该因子，因此应使用
  `SequentialSchedule(tasks(tree_schedule(g)))`，它会持续扫描直到消息不再变化（先验、量测和数据需要三遍）。
- **`invert`** 对后验进行 `iterations` 次重线性化：`Linearization` 下即迭代
  EKF，也就是 MAP 上的 Gauss–Newton；`Unscented` 下是迭代后验线性化。在
  $x \sim \mathcal N(1, 0.5^2)$、$y = x^3 + \mathcal N(0, 0.1^2)$、$y = 2$
  上，三十次迭代使 MAP 的误差达到 $10^{-5}$，协方差为该点的 Gauss–Newton 曲率；一步 EKF 则明显偏离。

## 3. 设计决策

- **无 AD 依赖。**Jacobian 是用户的 `jacobian(x)` 或中心差分，如扩散包的回退；传入 `x -> ForwardDiff.jacobian(f, x)` 可得到精确 Jacobian。两者都对元素类型是泛型的：在对偶展开点（ForwardDiff）下，Jacobian 是对偶矩阵，有限差分步长则根据值选取（P21；`gaussian.md` 的 "Dual inputs on the flat path"；
  `test/forms_crossing.jl`）。
- **在这里实现，不借用。**ReactiveMP 有这些近似，但导入它会让 `Lenticulum` 仅为约 150 行代码就依赖 RxInfer 的引擎（[[Sharing Types with RxInfer]] §4）。
- **不可学习。**`f` 固定、`ps` 为空。带梯度的参数化 $f(x, \theta)$ 是单独一步。
- **自由能属于线性模型。**`local_free_energy` 围绕 $x$ 上的输入信念构建局部模型的 `GaussianFactor`；对仿射 $f$ 是精确的，否则采用通常的 EKF/UKF 证据近似。

## 4. 如何测试

`test/runtests.jl`：对于仿射 $f$，两种方法在两个方向上都精确给出 `GaussianFactor`
的消息和自由能；对于 $y = x^2$，无迹前向消息具有精确均值 $m^2 + s^2$ 和方差
$4m^2s^2 + 2s^4$，线性化消息则没有；有限差分 Jacobian 与所提供的 Jacobian 一致；迭代求逆达到
MAP；在图（先验、$x^3$ 量测、数据）中，重复扫描收敛到一次 EKF 更新。

## 5. 尚未实现

尚未实现 $f$ 中的可学参数、Gauss–Hermite 和求积规则、CVI，以及跨多个通道的多输入函数 $y = f(x_1, \dots, x_k)$（目前只有一个输入通道，可以是堆叠向量）。

## 6. 迭代消息

`iterations > 1` 时，`likelihood_message` 运行后验重线性化循环并返回最终的
Gaussian 位点；`invert` 将该位点与 $\pi$ 合并一次，图消息（`factor_message`）使用同一例程。因此，BP 消息就是后验 `invert` 返回的位点（L-ADR-0006）。两个方法均在
$y = x^2$、四次迭代下测试，并通过一致性检查器。缺失的腔按平凡腔处理，因此其后验就是位点本身。带平坦方向的迭代后验没有可供重线性化的矩，因此循环返回当前位点（LP-114，`test/lp114.jl` 的 LT-M1a 与 LT-M1b）。

相关：[[constraint]]、[[likelihood]]（非 Gaussian 观测）、[[Belief Algebra]]、[[Sharing Types with RxInfer]]

## LP-018 协方差验证（2026-10-29）

与 Gaussian 因子相同：先根据 `nout` 检查噪声形状，再检查对称性，最后检查正定性。这可以避免在二维残差上使用一维度量，也可以避免 `Symmetric(Q)` 因读取一个三角形而接受非对称协方差。形状或对称性检查失败会抛出带明确消息的 `ArgumentError`。证据：
`test/lp018.jl` 中的 "LP-018.7 residual covariance validation"，同时覆盖约束和非线性构造器。

## 2026-11-10 的评审

**`Unscented` 的默认散布是 `α = 1`。**sigma 点位于
$\bar x \pm \alpha\sqrt{n + \kappa}$ 个标准差处。Wan & van der Merwe 的
$\alpha = 10^{-3}$（旧默认值）把它们放在距均值千分之一个标准差处，中心权约为
$-10^6$：回归只能看到 $f$ 的局部二次行为，因此线性模型及其残差协方差
$\Omega$ 在信念尺度上无法携带非线性信息，而权重相消会损失约六位数字。$\alpha = 1$、$\kappa = 0$、$\beta = 2$ 时，均值的中心权为 0，协方差的中心权为 2，$\Omega$
无需钳制即为半正定。套件中的检查（$y = x^2$：$\mathbb E y = m^2 + s^2$、
$\operatorname{Var} y = 4m^2s^2 + 2s^4$）在两种设置下都成立。

**自由能属于线性模型。**`local_free_energy` 返回噪声为
$Q + \Omega$ 的局部线性模型的自由能，其中包含
$\tfrac12\log\det 2\pi(Q + \Omega)$：这是近似模型的证据，与扩展或无迹
Kalman 滤波报告的方式相同。它既不是
$\mathbb E_b[-\log\mathcal N(y; f(x), Q)] - H(b)$ 的界，也不是其估计。它在
$x$ 上的输入消息处线性化，而 `iterations > 1` 的反向消息在后验处线性化；因此，多于一次迭代时，消息和自由能描述两个不同的线性模型，自由能在消息到达的不动点处不是驻点。

**部分平坦输入。**`y` 上部分平坦的消息（来自图下游的秩亏似然）经过线性模型的关系和平坦方向极限处理，与 `GaussianFactor` 相同（[[lib/Lenticulum.jl/src/gaussian|gaussian]] 的
"Improper inputs"）；线性模型的系数秩亏时，反向消息会声明为非正常。

## x 上无输入（P28，2026-11-17）

**理论。**对 $x$ 一无所知时，$y = f(x) + \varepsilon$ 仍表明 $y$ 的取值接近 $f$
的像；当 $n_{\text{in}} < n_{\text{out}}$ 时，该像是真子流形。相应的消息不是
Gaussian。它在点 $x_0$ 处的局部线性版本是线性模型
$y \approx Ax + b + \varepsilon$ 的消息，其中
$A = \partial f/\partial x\,(x_0)$，$b = f(x_0) - Ax_0$，且 $x$ 平坦：
$y$ 在 $\operatorname{range}(A)$ 上平坦，而在其以外为 Gaussian，
即 [[lib/Lenticulum.jl/src/gaussian|gaussian]] "No input on x" 的闭式。它描述 $f(x_0)$ 处的切平面，因此只在 $f$ 接近该平面的区域有效。

**实现。**平坦的 $x$ 没有可供线性化的点，因此使用因子的 `x0`，也就是无腔反向消息已经使用的点。`_nl_no_input_forward` 在该点线性化（点的无迹变换就是
Jacobian，因此两种方法给出相同消息），并发送 $(A, b, Q)$ 下 `GaussianFactor` 的平坦路径消息。没有 `x0` 时，消息保持 `TrivialBelief()`。$x$ 为 `Latent()`、$y$ 为目标——
这是 Mycelium 在 $x$ 无消息时调用因子所需的极性（P3）——只有设置 `x0` 时才由
`supported_polarities` 列出，因此没有 `x0` 的因子行为不变。P3 "no
information" 的每种输入形式都会处理（无消息、`TrivialBelief()`、零精度、处处平坦的扩展 Gaussian 及它们的混合）。

**实测**（`test/p28_no_input.jl`）：$f(x) = \tanh(Wx + c)$、秩随机的随机
$W$、$n_{\text{in}}, n_{\text{out}} \in 1{:}4$、共 60 个因子、两种方法、七种空输入形式：使用精确 Jacobian 时，每条消息都等于手写 Jacobian 在 $x_0$ 处的闭式，误差到
$10^{-8}$，且仅在 $\operatorname{null}(A^\top)$ 为空时恰好为
`TrivialBelief()`；使用中心差分且 $W$ 满秩时，误差到 $10^{-5}$。没有 `x0` 时，每条消息都是 `TrivialBelief()`。仿射 $f$ 给出 `GaussianFactor` 的消息，误差到 $10^{-10}$；图中（$x$ 无其他因子、$y$ 上先验、20 个实例、
$n_{\text{in}} < n_{\text{out}}$）`infer!` 下 $y$ 的边际与
$x \sim \mathcal N(0, \tau I)$、`BigFloat` 中 $\tau = 10^{30}$ 的稠密后验匹配，误差到 $10^{-8}$。

**困难：中心差分与秩。**当 $f$ 依赖的方向少于 $x$ 的方向数时（$W$ 秩亏），差分 Jacobian 带有约 $10^{-10}$ 的误差，远高于秩测试的阈值（$\max(n_{\text{in}}, n_{\text{out}})\,\varepsilon\,s_1$），所以它曾具有满数值秩，消息丢失了 $\operatorname{null}(A^\top)$ 的方向（测试的 21 次抽取中）。自 P29 起，差分 Jacobian 会截到其精度支持的秩（下一节）；测试现在也要求这些抽取给出精确消息。

## 差分 Jacobian 的秩（P29，2026-11-17）

**问题。**消息的每个秩测试（`_rank_deficient`、平坦路径的 $A^\top$ 零空间）都相对于 $\varepsilon$。中心差分的 Jacobian 相对误差约為 $10^{-10}$，所以当
$\operatorname{rank}(\partial f/\partial x) = r < \min(n_{\text{in}}, n_{\text{out}})$
时，其 $\min - r$ 个最小奇异值具有该量级而非零。此时，在 $x$ 上无输入的前向消息会丢失方向（较保守），而反向消息不会声明为非正常：它会作为精度特征值量级为 $10^{-20}$ 的
`GaussianBelief` 发送，并被后面的因子求逆。

**做了什么**（`nonlinear.jl` 的 `_rank_clean`）。$J$ 的每个元素都有误差界
$B_{ji} = R_{ji} + \tfrac13 \lvert J(h) - J(2h)\rvert_{ji}$：$f$ 的值在步长和平移点处的舍入，
$R_{ji} = \varepsilon\bigl((\lvert f^+_j\rvert + \lvert f^-_j\rvert)/2h_i + \lvert x_i\rvert\lvert J_{ji}\rvert/h_i\bigr)$，另加 Richardson 估计给出的截断误差。在每个元素的误差界都至多为 1 时决定秩：取对角线为二的幂的 $D_r$ 和 $D_c$，使 $B \le r c^\top$，

$$
\tilde J = D_r^{-1} J D_c^{-1}, \qquad \lVert \operatorname{error}(\tilde J)\rVert_2 \le \sqrt{n_{\text{out}} n_{\text{in}}},
$$

将低于 $\kappa\sqrt{n_{\text{out}} n_{\text{in}}}$、$\kappa = 10$ 的 $\tilde J$ 奇异值，通过右侧的斜投影
$P = D_c^{-1}\tilde V_r \tilde V_r^\top D_c$ 截去：
$D_r^{-1}(JP)D_c^{-1}$ 是 $\tilde J$ 的截断 SVD，$JP$ 在下游的
$\varepsilon$ 相对测试中秩恰好为 $r$。第一版使用一个全局界（$\max\lvert f\rvert$ 和最小步长）；评审发现，大小差异很大的行（$[10^{-3}x_1,\ 10^7 + x_2]$）或步长（$x = [0, 10^6]$）会掩盖一个其自身元素可解析到 $10^{-12}$ 的 $10^{-3}$ 奇异值。

对偶数（ForwardDiff）下，从值计算出的 $P$ 是常数，并加上值为恰好为零的
$(J - \operatorname{value}(J))(I - P)$：它会还回 $J$ 在被截方向上的导数。没有这一项时，在秩于该点改变的地方（$x_1 = 0$ 处的 $f(x) = x^2$），$J$ 的导数会丢失这些方向上的元素（评审）。非有限的 $J$ 原样返回。

$J(2h)$ 需要多 $2 n_{\text{in}}$ 次 $f$ 求值，只在灰色地带计算：$J$ 的某个奇异值低于 $10^{-3} s_1$，或舍入缩放后的 $\tilde J$ 的某个奇异值低于
$10^3\sqrt{mn}$；良态的 $J$ 不需要额外求值。

由 `bench/p29_difference_rank.jl` 实测（20 000 个随机
$f = g(Wx + c)$、$g$ 为 $\tanh$、仿射、$\sin+$ 二次之一、按 $10^{\pm 2}$
缩放的随机秩 $W$；2026-11-17）：仅有舍入界是不够的：1% 的抽取中，原始误差是该界的 94 倍还多，最高可达 $3 \cdot 10^4$ 倍；该误差来自 $h^2 f'''$，还会使结果超出 $J$ 的真实值域。带 Richardson 项时，清理后的秩在 19 663 次抽取中等于精确秩，从不高于精确秩，并在 337 次中低于精确秩——这些情况中，至多 $1.7 \cdot 10^{-8}$（18.7 个舍入界）的精确奇异值被截去，多为 $\tanh$ 的饱和坐标。截断会使消息更自信（
$\operatorname{null}(A^\top)$ 多一个方向）；多出的自信受误差估计限制，并没有被消除。
$\kappa$ 未经调优。

**测试**（`test/p29_rank_tolerance.jl`）：在三个映射的 400 次抽取上，每个奇异值可解析的实例（在 $(10^{-12} s_1, 10^{-5} s_1)$ 中没有、低于 $10^{-6}$ 的也没有）都有精确秩，并与精确 Jacobian 一致到 $10^{-5}$；秩低于
$n_{\text{in}}$ 的 $W$ 的反向消息是沿 $\operatorname{null}(A)$ 平坦的
`ExtendedGaussian`，并等于精确 Jacobian 的消息；检查 $f$ 的求值次数（$2n_{\text{in}}$，灰区为
$4n_{\text{in}}$）；穿过前向消息的 ForwardDiff 与中心差分对照，$W$ 的秩为 1；评审的三个发现（[[LP-050 Findings of the review of P29]]）；以及去掉 `@test_broken` 的 P28
无输入测试。P29 之前的代码中，第一测试集在 2344 项检查中的 393 项失败。

**做不到。**完全落在差分误差之下的 Jacobian（饱和的 $\tanh$）会被截为零，如同 $f$ 在那里是常数；差分无法分辨它，请传入 `jacobian`。靠近误差界的奇异值由 $\kappa$ 决定保留或截去，而不是由 $f$ 决定；误差界按元素给出，因此混合精度差异很大的元素时，奇异值由较粗略的元素裁决。$S \ne 0$ 的无迹变换按回归拟合其 $A$，不进行截断。穿过 `_jacobian` 的 Zygote 保持不变（它通过修改构建 $J$）。用户提供的 Jacobian
原样使用。

**做不到。**不支持在 `x0` 以外的点线性化（平坦的 $x$ 没有均值；不使用 $y$ 的腔来选点）。在 Jacobian 丢失秩的 `x0` 处，消息与线性模型一样自信：
$x_0 = 0$ 处的 $f(x) = x^2$ 给出 $\mathcal N(f(x_0), Q)$，尽管 $y$ 取遍
$[0, \infty)$（[[LP-049 Findings of the review of P28]]，探针 7）；请把
`x0` 选在远离临界点处。$x$ 上部分平坦的输入前向（带平坦方向的扩展
Gaussian）仍然没有前向路径：`_moments` 像之前一样拒绝它。该极性的带环调度和盘子未测试。

## 树捷径与腔（GH-15，2026-11-17）

反向消息在目标的腔处线性化，因此即使在 BP 下，一遍树扫描也未必到达不动点；
`NonlinearFactor` 现在声明
`Mycelium.message_uses_cavity(::NonlinearFactor) = true`，使这样的树避开
`propagate!` 的单次扫描捷径（Mycelium `passing.md`）。测试：
`test/gh15_nonlinear_tree.jl`。

## 元素类型

计算遵循所读取的参数、噪声、输入消息和数据之间的 Julia 类型提升；不会转换数据或参数来强行指定结果类型。常数和数值超参数在使用时转换。

用户 Jacobian 和差分 Jacobian 保留其所读取值的类型。差分规则保留既有的 Float64
步长；其他浮点类型按 epsilon 的立方根选取步长，以避免相减几乎相同的函数值。秩误差缓冲使用原始类型。sigma 点调节字段保持 Float64，但进入算术时转换为展开计算类型；协方差分解和零残差协方差保留类型。用户函数和 Jacobian 各自决定输出类型。这不会为此前就不支持的特征分解增加求导支持。

检查：`lib/Lenticulum.jl/test/p31_element_type.jl`。本实现并不声称覆盖所有混合精度、导数或设备配置。

## 元素类型（Q4）

有限差分缓冲以展开点作为数组锚。误差尺度使用原始 epsilon，并保留历史的
Float64 差分步长。无迹权重采用展开矩的类型。一维时，谱步骤可以直接使用标量方差。残差协方差警告保留其相对 `1e-10` 阈值，并在协方差类型中求值。存储的调节字段保持 Float64 配置值，应用时转换。

## 设备数组（Q7）

Adapt 移动协方差和存储的展开点。无迹变换在其展开点的后端上构建权重，并经
核心主机辅助器获取谱数据。用户提供的映射或 Jacobian 为自己的计算提供设备兼容的操作。

## Q20 设备构造器

直接构造器保留设备协方差存储，并使用感知存储的正定性检查。

LP-114 LT-M11g 在求值非线性函数及其 Jacobian 之后，在工作协方差所在的设备上运行局部仿射乘积。观测可以提供设备，即使初始展开点在主机上。

LP-114 LT-M17 验证 alpha 有限且非零，并在输入维数已知时要求正的
n + κ。alpha 的任一符号都给出同一 sigma 点集。点和权的平方散布直接计算为
alpha 平方乘 n + κ，避免对 n 作减后再加。

LP-114 LT-L1c 从新计算的 Jacobian 算反向位点的秩，不向 Gaussian 秩缓存添加元素。
