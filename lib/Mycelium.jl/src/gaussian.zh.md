#implementation

> Mycelium 在类别与混合规则旁提供 Gaussian 信念池化、密度、熵、阻尼和公开的对数重叠。

> 来源：代码：`gaussian.jl`、`../test/overlap.jl`
>
> 理论：[[Gaussian Belief]] · [[Belief Algebra]] · [[Bethe Free Energy]]

这里实现 `LenticulumCore.GaussianBelief` 的 Mycelium 信念接口。

## 1. 规则

| 函数 | Gaussian 情形 |
|---|---|
| `combine` | 典范参数相加：精确且满足结合律，对所有输入都有定义；仅在零精度旁保留 `improper` 标志（`gaussian_belief.md`，“Declared improper”） |
| `combine` 与 `DiracBelief` | Dirac 占主导（$\Lambda \to \infty$ 极限） |
| `belief_logdensity` | 闭式表达；仅适用于正常信念 |
| `variable_entropy` | $\tfrac n2(1 + \log 2\pi) - \tfrac12\log\det\Lambda$，可为负 |
| `belief_distance` | $(\eta, \Lambda)$ 上的最大范数，对非正常信念也有定义 |
| `can_damp`、`_damp` | 典范参数的凸组合 |
| `combine_with_overlap` | 池化后的 Gaussian 及其对数重叠；第一个参数必须正常，第二个可以非正常 |

## 2. 历史

这些方法过去与类型一起位于顶层 `Lenticulum` 包中，作为 Mycelium 函数的扩展。类型移到 `LenticulumCore` 时，它们也移到这里（[[gaussian_belief]] §2），使规则与 [[messages]] 中的类别和混合规则放在一起。数值规则不变；重叠规则现在公开。

相关：[[messages]]、[[free_energy]]、[[gaussian_belief]]

c、d 正常时，logZ 是 log N(μ_c;μ_d,Σ_c+Σ_d)。d 非正常时，它是
A(c⊙d)−A(c)，略去其中未定义的归一化常数。该常数只依赖 d，并在混合分量间相消。`test/overlap.jl` 检查正常公式，以及秩一非正常似然在两个正常第一参数下的差值。


## 设备对角消息（2026-10-27）

Gaussian 熵和密度使用 Core 的精度 logdet 辅助器。CPU 路径仍对 Cholesky
因子调用 `logdet`；设备上的 Diagonal 则使用 `sum(log, diag)`。Julia 通用的对角
logabsdet 约简没有适用于对偶对的 GPU 中性元素，即使计数系数为零也会破坏
ForwardDiff 重放。逐元素的正对角代数可避免这次约简。`lib/ImplicitLayers.jl/test/device_arrays.jl` 中的 JLArrays 精确与路径导数测试、终端分数测试，将结果与 CPU 和闭式导数比较。Q7 添加了 [[gaussian_belief]] 中描述的稠密精度路径；对角重放规则见 [[gradient_couplings]]。

设备上的密度/熵特化只使用对角字段和类型化标量常数。原生对角矩阵乘积的拉回与直接读取 `diag` 字段混用，会产生不兼容的 Zygote 余切；逐元素二次型避免了这种混用。通用 `inv(Diagonal(device))` 在这个栈上也会进行标量索引，因此 Core 的设备矩构造器和协方差访问器改为广播计算倒数。这些操作的导数和分数估计都有显式测试。


## 批 C 阻尼精度（2026-10-28）

GPUArraysCore 扩展在广播前，将阻尼权转换为对角 Gaussian 或 Dirac 载荷的精度。否则，Float64 关键字权会把 Float32 设备消息加宽。CPU 阻尼算术不变。新增并实际执行的洪泛与残差重放测试在禁用标量索引的情况下，将 Float32/Float64
对角 Gaussian 树/环上的消息和导数与 CPU 参考比较。见
`test/graph_adjoint_devices.jl` 与 [[gradient_couplings]]。

## 无相消的重叠（2026-10-29、LP-019 项 2 与 6）

`combine_with_overlap` 曾返回 $A(c \odot d) - A(c) - A(d)$。每个对数划分都含一项 $\mu^\top\Lambda\mu/2$；在 $|\mu| \sim 10^8$ 时，两者相减会丢失所有有效数字：两个相同的 $\mathcal N(10^8, 1)$ 得到 $-4$，而不是 $-\tfrac12\log 4\pi$；混合的乘积权在平移 $10^8$ 后变成 `[0.5, 0.5]`，而不是 `[0.5312, 0.4688]`。正常对现在使用卷积
$\log\mathcal N(\mu_c - \mu_d;\, 0,\, \Sigma_c + \Sigma_d)$，它只依赖均值之差。$d$ 非正常时，值仍为
$\log\int p_c(x)\exp(\eta^\top x - x^\top\Lambda x/2)\,dx$
（`overlap.jl` 测试的约定），并围绕 $\mu_c$ 展开。该值的量级确实是
$\eta^\top\mu_c$，但在混合权归一化时无害。

平移不变性一直成立，直到典范形式本身失效：超过 $|\mu| \sim 10^{12}$ 后，
$\mu = \Lambda^{-1}\eta$ 只能恢复到 $\sim 10^{-16}|\mu|$ 的精度，任何重叠公式都无法修复。

规则要求第一个参数正常。`_mixture_product` 现在总是把正常 Gaussian 放在前面，无论它来自乘积的哪一侧，因此混合与非正常位置的池化不再依赖因子的插入次序。已在 `test/lp019.jl` 中测试。

### 评审后（2026-10-30）

Codex 对该修复的评审发现了四个缺口，现已关闭：正常情形曾对 Cholesky 因子调用 `inv`（没有 Zygote 规则），并标量索引对角设备数组，因此现在经
`belief_cov` 和 LenticulumCore 的
`_precision_factor`/`_solve`/`_logdet` 处理；有限协方差在相加时若接近 floatmax 会溢出，因此 $\Sigma_c + \Sigma_d$ 按其最大对角项缩放；远离原点的非正常位置会留下量级为 $10^{16}$ 的对数质量，因此混合乘积把每个非正常位置重定心到一个参考点（另一侧第一个正常分量的均值；`_overlap(c, d, ref)`），并先减去最大值再归一。`combine_with_overlap(c, d)` 本身保持 `overlap.jl` 测试的未移位约定。

第二次评审（2026-10-30）：正常情形按坐标缩放，即
$D^{-1}(\Sigma_c + \Sigma_d)D^{-1}$，其中
$D = \operatorname{diag}(\sqrt{\max(\Sigma_{c,ii}, \Sigma_{d,ii})})$
（`_scaled_sum` 保持对角形式，因此巨大和微小方差可以共存，设备/Zygote 路径也使用广播）；混合乘积只在另一侧恰好有一个非正常位置时重定心，因为丢掉的常数在不同位置间不同。

## 期望传播（2026-11-03）

`ExpectationPropagationRule()` 的 Gaussian 部分如下（`passing.md`）：

- `ep_project(m::MixtureBelief{<:GaussianBelief})`：计算总均值
  $\mu = \sum_k w_k \mu_k$ 和协方差
  $\sum_k w_k(\Sigma_k + (\mu_k - \mu)(\mu_k - \mu)^\top)$，与 Lenticulum 的 `moment_match` 相同；但若分量非正常或协方差不正定，则返回
  `nothing` 而不抛出异常，规则随后跳过更新。
- `ep_divide(p, c)`：$(\eta_p - \eta_c, \Lambda_p - \Lambda_c)$；除非差值正定，否则声明为非正常。EP 位置经常不正定：在杂波问题中，对于腔已经解释的离群点，位置的精度为负。
- `_indefinite(b)`：精度的特征值低于
  $-16\, d\, \varepsilon\, \max|\lambda|$；若因子会收到这种腔，EP 节点会跳过更新，因为因子只接受正半定输入。


## 非正常分量的乘积（2026-11-03）

`combine_with_overlap(c, d)` 曾要求 `c` 正常。当两者都非正常时，似然混合携带的非归一指数为
$\exp(\eta^\top x - \tfrac12 x^\top \Lambda x)$，此时乘积精确：指数相乘，得到 $(\eta_c + \eta_d, \Lambda_c + \Lambda_d)$，无需计算重叠积分。若和正常，则将其归一，质量
$\tfrac12 \eta^\top \Lambda^{-1} \eta + \tfrac d2 \log 2\pi - \tfrac12 \log\det \Lambda$
进入 $\log Z$；否则它仍是 $\log Z = 0$ 的非归一指数。带重定心点 `ref`
（LP-019）时，`d` 的同一常数如正常情形一样被丢弃，$d$ 在 `ref` 处求值。两个似然混合——即两个数据点到同一变量的消息——现在可以池化；杂波问题的精确信念传播需要它（`test/mixture_rules.jl` 还在一维对和非正常情形上检查公式）。

归一化不会把对数划分相互相减，但确实会直接计算
$\tfrac12 \eta^\top \Lambda^{-1} \eta$，乘积远离原点时该值很大；LP-019 对正常对采用的处理（卷积形式）这里没有对应方法。

## 扩展 Gaussians（2026-11-10）

`combine` 取 `LenticulumCore.ExtendedGaussian`
（`lib/LenticulumCore.jl/src/extended_gaussian.md`）：两个、或一个与
`GaussianBelief`、经精确乘积组合（`_conjoin`、类型旁）、它堆叠硬约束、在其留自由的之上加精度、并保持两者中都平的方向。`DiracBelief` 仍支配、如对 Gaussian、但先对照另一侧的硬约束检查：违反其中一个的钳是
`ArgumentError`、如两个不同的钳。与扩展 Gaussian 的乘积的结果是扩展
Gaussian、即使两个输入都能以典范形式表示。

**store 接受它们（2026-11-11）。**`belief_distance` 比较 $\mu$、$\Sigma$
与到平坦方向的投影子（与其基无关）；对 `GaussianBelief`、`DiracBelief`
或 `TrivialBelief` 比较另一个的扩展形式、所以改变种类的消息收敛。
`damp` 是几何混合 `LenticulumCore._damp_extended`：Gaussian 方向上的典型规则、一侧平坦方向上渐变、两个硬值的加权平均。自 2026-11-12（P1）起这对混合对也成立——扩展 Gaussian 与 `GaussianBelief` 任意次序：
`GaussianBelief` 作为其扩展形式被阻尼。之前 `can_damp` 对该对无方法、
`damp` 无信号地返回未阻尼的新消息——似然在轮间改变形式时发生（输入缺时平坦、到达后正常）。对对偶数（ForwardDiff）的 `GaussianBelief`、
`combine`、`belief_distance` 与 `damp` 在扩展侧无硬方向时取其典范形式；有硬方向时无典范形式、自 P4（2026-11-16）起对偶侧取其扩展形式、它在常数秩处移动（LenticulumCore `extended_gaussian.md`、"Derivatives"）。
P4 之前该对是 `ArgumentError`（`can_damp` 为 false）。更早、`combine` 在那里抛 `MethodError`、`infer!` 内、在听到对偶带标志消息与普通扩展消息的变量上（[[LP-028 Findings of the review of P1]]、F1）。
`test/forms_crossing.jl` 在正常、带标志与零精度信念的 150 个随机对上检查 `combine`、`belief_distance` 与 `damp`、每侧任一形式、对两侧都取典范形式的操作（3 003 检查）；阻尼检查对修复前代码失败；对偶对在 60 个随机实例上（1 080 检查）。未检查：秩阈值附近的距离。精度在轮间穿过它的消息改变形式、其扩展形式中的距离然后计平坦子空间的改变（至 1）与大方差、而典范距离会小。这来自定义、未在运行中测。
`HardConstraintFactor`（Lenticulum）在任何调度下发扩展 Gaussians。测试：`test/runtests.jl`、"combine with extended Gaussians" 与 "the
message store takes extended Gaussians"。

**熵（2026-11-11）。**扩展 Gaussian 的 `variable_entropy` 是
`LenticulumCore.support_entropy`：相对信念支撑上 Lebesgue 测度的熵、点为 `0`、如 `DiracBelief`。硬约束在某些方向固定的变量因此有有限计数项、平坦方向（非正常边际）抛出。带硬关系的树上 Bethe 自由能于是是
$-\log Z$（Lenticulum `test/hard_free_energy.jl`；约定在
`lib/LenticulumCore.jl/src/extended_gaussian.md`、"Entropy"）。

## 混合遇到扩展 Gaussians（2026-11-17、P27）

`HardConstraintFactor` 也到达的变量上的 `SwitchingConstraintFactor` 发
Gaussian 混合、其中关系发带硬方向的扩展 Gaussian。混合乘积（`_mixture_product`、`messages.jl`）需要该对的 `combine_with_overlap`、而它没有：`ArgumentError: no product rule for mixture components`。

**重叠。**设 $d$ 固定 $H^\top x = h$（其硬方向 $H$、正交归一）并在其支撑
$S$ 上 Gaussian 或平坦、写作 $x = x_0 + U s$、$U$ 是 $H^\perp$ 的正交归一基（LenticulumCore `_hard_reduction`）、其中其 Gaussian 部分是典范对
$(\eta_s,\Lambda_s)$。分量 $c$ 的权是

$$
Z \;=\; \int_S p_c(x)\, p_d(x)\, d\sigma(x),
$$

$\sigma$ 是坐标 $s$ 中 $S$ 上的 Lebesgue 测度。它是
$\int p_c(x)\,\mathcal N(x;\mu_d,\Sigma_d+\varepsilon I)\,dx$ 当
$\varepsilon\to0$ 的极限、且有限：$d$ 处处不平时它是
$\mathbb E_{x\sim d}[p_c(x)]$、$S$ 上概率测度下的期望、所以分量对任何维数支撑的权可比较。正常的 $c$ 在 $S$ 上分解为其边际 $H^\top x$ 在 $h$
处的密度与其给定 $H^\top x = h$ 的条件、后者的 $s$ 中典范形式是
$(U^\top(\eta_c-\Lambda_c x_0),\, U^\top\Lambda_c U)$：

$$
\log Z \;=\; \log\mathcal N\bigl(h;\, H^\top\mu_c,\, H^\top\Sigma_c H\bigr) \;+\; \log\int c_s(s)\, d_s(s)\, ds .
$$

第二项是上面的 Gaussian 重叠（`_overlap`）、$d$ 在 $S$ 上正常时精确、
$d$ 某处平坦时差一个只依赖 $d$ 的常数（如非正常 Gaussian 位置：一个混合对那一个位置的权是对的）。两项都不减大对数划分。非正常 $c$（非归一指数）没有边际；其项是它在 $x_0$ 的值加其限制的重叠。无硬方向时规则是
Gaussian 对的。都有硬方向的两个扩展 Gaussians 被拒绝：低维支撑上的两个律在两者测度零的集合中相遇、其重叠不有限。代码：`_extended_overlap`。

**期望传播。**切换节点上带 `ExpectationPropagationRule()` 时腔是扩展的、倾斜信念（腔 × 混合）是共享腔硬方向的扩展 Gaussians 的混合。它的
`ep_project` 是总矩的扩展 Gaussian、那些方向上方差零、所以它们保持硬（分量某处平坦时 `nothing`）。`ep_divide(p, cavity)` 只在腔的支撑上定义、其中两者都是 Gaussian、对数密度为
$\eta^\top x - \tfrac12 x^\top\Lambda x + \text{const}$（其典范部分：硬与平坦方向上零精度）：位置是 `GaussianBelief`
$(\eta_p-\eta_c,\,\Lambda_p-\Lambda_c)$、沿硬方向平坦、声明非正常、且如任何 Gaussian 位置可能不定。硬方向或硬值与腔不同的投影给
`nothing`（更新被跳过；评审前值未检查、[[LP-046 Findings of the review of P27]]、F1）。

**非正常 Gaussian 乘扩展的。**
`combine(a::GaussianBelief, b::ExtendedGaussian)` 曾经 `extended(a)`、后者拒绝负方向、所以上面的位置不能再与腔相遇。非正常 `a`
（`_indefinite`）时乘积现在是势的乘积
$[H_b^\top x = H_b^\top\mu_b]\cdot\exp((\eta_a+\eta_b)^\top x - \tfrac12 x^\top(\Lambda_a+\Lambda_b)x)$、经 LenticulumCore `_from_potential`（`_potential_conjoin`）。它检查和的精度在 $b$ 留自由的上正半定、因为 `_psd_split` 会把负特征值当零的并在乘积不可归一处返回平坦方向。它还检查零精度的方向上没剩东西。其他
Gaussians 不变地走旧路径。

**Lenticulum 侧。**离开变量的消息把混合带进关系因子：
`HardConstraintFactor` 曾拒绝混合输入、`LinearConstraintFactor` 只塌缩
Gaussian 混合。两者现在把混合——也含扩展分量——塌缩到其总矩（`moment_match`）、如它们塌缩 Gaussian 混合（假设密度滤波、
Lenticulum `gaussian.md`、"Mixture inputs"）。

**测试。**`test/overlap.jl`、"P27: combine_with_overlap of a Gaussian
and an extended Gaussian"：60 个随机实例（2 到 4 维、1 到 $n$ 个硬方向、平坦方向、正常与非正常分量）对 $x = \mu_d + Gz + Ft$（z 标准正态、t Lebesgue）上闭式 $\log\int c\,dd$、到 $10^{-9}$、加 $10^6$ 的平移、点、拒绝与软情形（383 检查）。
"P27: expectation propagation with an extended cavity"：
`combine(ep_divide(p, cavity), cavity)` 在 40 个随机实例上给回 $p$、含非正常位置、非正常 Gaussian 与硬关系的乘积对支撑上稠密求解、与 F1 的拒绝（285 检查）。Lenticulum `test/mixture_extended.jl`：切换因子与硬关系在一个变量上、盘中、两种调度与两种规则下、对结果枚举（1152 检查、最大误差 $1.4\times10^{-11}$）。

**它做不到什么。**两个带硬方向的扩展分量：被拒（上面）。远离原点的非正常分量无重定心（LP-019 的参考点只用于非正常 Gaussian 位置）、所以那里可能丢数字；未测。正常的不丢：两侧平移 $10^6$ 改 `logZ` 少于
$10^{-7}$（已测）。穿过新重叠与 `_potential_conjoin` 的导数（ForwardDiff、Zygote）未测。变量边际是混合的图的 Bethe 自由能无
`variable_entropy`（Gaussian 混合也没有：混合的熵无闭式）、所以
`scalar_free_energy` 在 `BeliefPropagation()` 下拒绝它；
`ExpectationPropagationRule()` 下边际是投影、它运行（探针、非测试）。

**困难。**第一个 oracle——极限 $\Sigma_d + \varepsilon HH^\top$ 与
$L\cdot FF^\top$——只一致到 $10^{-6}$（大 $\varepsilon$ 处截断、小处舍入）；$x = \mu_d + Gz + Ft$ 上的闭式替换了它。`_potential_conjoin` 的静默平坦方向被其拒绝测试发现。

## 混合约化（2026-11-12、P17）

`reduce_mixture(m; max_components, prune)` 与
`reduce_message(::MixtureBelief{<:GaussianBelief}, M)`——
`MixtureReduction(M)` 节点的消息——定义在这里。它们曾在 Lenticulum 的
`beliefs.jl` 中、其中 `reduce_message` 方法是类型盗用（Mycelium 的函数在 LenticulumCore 的类型上）、且无 Lenticulum 的 Mycelium 拒绝约化
Gaussian 混合。代码不变；Lenticulum 重导出 `reduce_mixture`。理论（Runnalls 的合并 KL 散度上界、它保持总均值与协方差）与超预算的非正常分量的拒绝在 Lenticulum 的 `beliefs.md`、"The reduction of a
message"。

在 `test/mixture_reduction.jl` 中只用 Mycelium 与 LenticulumCore 测试：
2–6 个分量的 30 个随机混合上、从 1 到 K + 1 的每个预算给预算内的混合不变、一处的矩匹配 Gaussian、否则请求数目的分量、总均值与协方差保持到
$10^{-10}$。Mistral 在 40 个随机混合上把移动的函数与移动前代码比较并发现相同（[[LP-029 Findings of the review of P17 and P18]]）。

## 阻尼与非正常标志（GH-18、2026-11-17）

`_damp` 曾把元数据组合为 `a.improper && b.improper`、所以互补零空间的两个非正常位置——其加权精度和正定——保持结果非正常、`belief_cov` 拒绝它。被阻尼对的标志现在从组合支撑决定（`_damped_improper`）：两侧都带标志时、只在每个精度数值上秩亏（标志的主张、谱中可见）且和满秩时结果正常；重合零空间、被满秩侧反驳的标志、与奇异的和保持非正常、端点归约为带标志侧自己的。秩在值上算（`stop_gradient`）、用分解元素类型的容差（`_numerical_rank`）、所以 Float32 精度按 `eps(Float32)` 判。设备
`_damp`（对角精度）只经约简应用同一规则。测试：`test/runtests.jl`、
"GH-18"（互补、重合、被反驳的标志、端点、稠密与对角精度、Float32）、与 `LENTICULUM_DEVICE_TESTS=true` 下的 `test/device_improper.jl`。

## 元素类型

P32 从 Gaussian 对数密度与重叠权中移除 Float64 归一化因子、含非正常/
非正常与 Gaussian/硬扩展乘积。每个 `log(2π)` 以提升计算的类型用
`LenticulumCore._log2π(T)` 求值；缺席的参考移位是类型化的零。输入不被收窄或转换到固定精度：混合输入提升。Float64 算术次序保留。
`test/element_type.jl` 对闭式检查正常重叠并练习对数密度、非正常乘积与硬点。比较容差、秩决定与混合约化策略不变；这些不是能量或消息存储类型。扩展/扩展代数属于 LenticulumCore、这里不改。

## 设备数组（Q7）

混合投影每宿主侧分量读一个权并在分量后端上构造总协方差。Gaussian 投影以共享 SPD 例程分解该协方差。

## Q20 设备消息路径

混合约化用宿主权做修剪与对选择、把分量矩与协方差分解留在设备上、上传最终权。EP 投影为分量循环一次下载其归一权、把投影矩留在设备上。

EP 位置除法为定性检查把设备精度留在设备上。

两个扩展 Gaussians 的 `belief_distance` 在一个在宿主上时把两者移到公共设备（`TrivialBelief` 的扩展形式、CUDA 上平均场轮中遇到；LP-095）。

平坦方向倾斜测试与 EP 的两个支撑测试（硬空间投影子、与均值的硬值）用工作元素类型（对偶的值类型）的 $\sqrt{\epsilon}$、如前被
$\max(\lVert\eta\rVert, 1)$ 与 $\max(\lVert\mu_c\rVert, 1)$ 缩放（LP-114、ML-M2）。它们曾用
$\sqrt{\epsilon_{\text{Float64}}}$、拒绝受支持的 Float32 输入；Float64
结果不变。

`_indefinite` 的负特征值阈值用谱的元素类型的 $\epsilon$。

绝对与相对扩展信念残差在比较均值、协方差与投影子前把两个信念对齐到第一个设备。
