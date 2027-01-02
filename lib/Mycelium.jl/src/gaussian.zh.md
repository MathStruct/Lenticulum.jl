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

当 c、d 均为正常信念时，logZ 是 log N(μ_c;μ_d,Σ_c+Σ_d)。当 d 非正常时，其值为
A(c⊙d)−A(c)，略去其中未定义的归一化常数。该常数只依赖 d，并在混合分量间相消。`test/overlap.jl` 检查正常情形的公式，以及秩一非正常似然在两个正常的第一参数下所得的差值。


## 设备对角消息（2026-10-27）

Gaussian 熵和密度使用 Core 的精度 logdet 辅助器。CPU 路径仍对 Cholesky
因子调用 `logdet`；设备上的 Diagonal 则使用 `sum(log, diag)`。Julia 通用的对角
logabsdet 约简在 GPU 上没有适用于对偶对的中性元素，即使计数系数为零也会破坏
ForwardDiff 重放。逐元素的正对角代数可避免该约简。`lib/ImplicitLayers.jl/test/device_arrays.jl` 中使用 JLArrays 的精确与路径导数测试以及终端分数测试，会将结果与 CPU 和闭式导数比较。Q7 添加了 [[gaussian_belief]] 中描述的稠密精度路径；对角重放规则见 [[gradient_couplings]]。

设备上的密度/熵特化只使用对角字段和类型化标量常数。原生对角矩阵乘积的拉回与直接读取 `diag` 字段混用，会产生不兼容的 Zygote 余切；逐元素二次型避免了这种混用。通用 `inv(Diagonal(device))` 在这个栈上也会进行标量索引，因此 Core 的设备矩构造器和协方差访问器改为广播计算倒数。这些操作的导数和分数估计都有显式测试。


## 批 C 阻尼精度（2026-10-28）

GPUArraysCore 扩展在广播前，将阻尼权重转换为对角 Gaussian 或 Dirac 载荷所用的精度。否则，Float64 关键字参数权重会把 Float32 设备消息加宽。CPU 阻尼算术不变。新增且实际执行的洪泛与残差重放测试会在禁用标量索引的情况下，将 Float32/Float64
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

规则要求第一个参数正常。`_mixture_product` 现在总是把正常 Gaussian 放在前面，无论它来自乘积的哪一侧，因此混合与非正常位点的池化不再依赖因子的插入次序。已在 `test/lp019.jl` 中测试。

### 评审后（2026-10-30）

Codex 对该修复的评审发现了四个缺口，现已关闭：正常情形曾对 Cholesky 因子调用 `inv`（没有 Zygote 规则），也曾通过标量索引访问对角设备数组，因此现在经
`belief_cov` 和 LenticulumCore 的
`_precision_factor`/`_solve`/`_logdet` 处理；接近 floatmax 的有限协方差在相加时曾溢出，因此 $\Sigma_c + \Sigma_d$ 按其最大对角项缩放；远离原点的非正常位点曾留下量级为 $10^{16}$ 的对数质量，因此混合乘积把每个非正常位点重定心到一个参考点（另一侧第一个正常分量的均值；`_overlap(c, d, ref)`），并先减去最大值再归一。`combine_with_overlap(c, d)` 本身保持 `overlap.jl` 测试的未移位约定。

第二次评审（2026-10-30）：正常情形按坐标缩放，即
$D^{-1}(\Sigma_c + \Sigma_d)D^{-1}$，其中
$D = \operatorname{diag}(\sqrt{\max(\Sigma_{c,ii}, \Sigma_{d,ii})})$
（`_scaled_sum` 保持对角形式，因此巨大和微小方差可以共存，设备/Zygote 路径也使用广播）；混合乘积只在另一侧恰好有一个非正常位点时重定心，因为丢掉的常数在不同位点间不同。

## 期望传播（2026-11-03）

`ExpectationPropagationRule()` 的 Gaussian 部分如下（`passing.md`）：

- `ep_project(m::MixtureBelief{<:GaussianBelief})`：计算总均值
  $\mu = \sum_k w_k \mu_k$ 和协方差
  $\sum_k w_k(\Sigma_k + (\mu_k - \mu)(\mu_k - \mu)^\top)$，与 Lenticulum 的 `moment_match` 相同；但若任一分量非正常，或协方差不正定，则返回
  `nothing` 而不抛出异常，规则随后跳过更新。
- `ep_divide(p, c)`：$(\eta_p - \eta_c, \Lambda_p - \Lambda_c)$；除非差值正定，否则声明为非正常。EP 位点经常不正定：在杂波问题中，腔已经解释的离群点会使该位点的精度为负。
- `_indefinite(b)`：精度的某个特征值低于
  $-16\, d\, \varepsilon\, \max|\lambda|$；若因子会收到这种腔，EP 节点会跳过更新，因为因子只接受正半定输入。


## 非正常分量的乘积（2026-11-03）

`combine_with_overlap(c, d)` 曾要求 `c` 正常。当两者都非正常时，似然混合以非归一指数
$\exp(\eta^\top x - \tfrac12 x^\top \Lambda x)$ 表示它们，此时乘积是精确的：指数相乘，得到 $(\eta_c + \eta_d, \Lambda_c + \Lambda_d)$，无需计算重叠积分。若和正常，则将其归一化，质量
$\tfrac12 \eta^\top \Lambda^{-1} \eta + \tfrac d2 \log 2\pi - \tfrac12 \log\det \Lambda$
进入 $\log Z$；否则它仍是 $\log Z = 0$ 的非归一指数。带重定心点 `ref`
（LP-019）时，与正常情形一样丢弃 `d` 的常数，并将 $d$ 在 `ref` 处求值。两个似然混合——即两个数据点到同一变量的消息——现在可以池化；杂波问题的精确信念传播需要它（`test/mixture_rules.jl` 还在一维对和非正常情形上检查公式）。

归一化不会把对数划分相互相减，但确实会直接计算
$\tfrac12 \eta^\top \Lambda^{-1} \eta$，乘积远离原点时该值很大；LP-019 对正常对采用的处理（卷积形式）这里没有对应方法。

## 扩展 Gaussians（2026-11-10）

`combine` 接受 `LenticulumCore.ExtendedGaussian`
（`lib/LenticulumCore.jl/src/extended_gaussian.md`）：两个扩展 Gaussian，或一个扩展 Gaussian 与一个
`GaussianBelief`，都通过精确乘积（`_conjoin`，位于类型旁边）组合。该运算堆叠硬约束，在二者留下的自由部分上相加精度，并保持两者共有的平坦方向。`DiracBelief` 仍像对 Gaussian 一样占主导，但会先根据另一侧的硬约束检查：违反其中一个约束的钳会抛出
`ArgumentError`，两个不相等的钳也会这样。与扩展 Gaussian 相乘的结果仍是扩展
Gaussian，即使两个输入本来都能用典范形式表示。

**消息存储接受它们（2026-11-11）。**`belief_distance` 比较 $\mu$、$\Sigma$
与到平坦方向的投影子（与基的选择无关）；当另一侧是 `GaussianBelief`、`DiracBelief`
或 `TrivialBelief` 时，比较另一侧的扩展形式，因此改变种类的消息也能收敛。
`damp` 是几何混合 `LenticulumCore._damp_extended`：在 Gaussian 方向上使用典范规则，在仅一侧平坦的方向上逐渐过渡，对两个硬值取加权平均。自 2026-11-12（P1）起，混合对（一个扩展 Gaussian 与一个 `GaussianBelief`，顺序不限）也适用此规则：
`GaussianBelief` 按其扩展形式参与阻尼。此前，`can_damp` 没有适用于该组合的方法，
`damp` 会静默返回未阻尼的新消息；当似然在轮间改变形式时就会发生这种情况（输入缺失时平坦，输入到达后变为正常）。当另一侧是对偶数（ForwardDiff）的 `GaussianBelief` 时，
`combine`、`belief_distance` 与 `damp` 在扩展侧无硬方向时取其典范形式；有硬方向时不存在典范形式，自 P4（2026-11-16）起对偶侧取其扩展形式，其秩保持恒定（LenticulumCore `extended_gaussian.md`、"Derivatives"）。
P4 之前，该组合会抛出 `ArgumentError`（`can_damp` 为 false）。更早之前，`combine` 会在 `infer!` 内，在一个同时收到对偶带标志消息和普通扩展消息的变量上抛出 `MethodError`（[[LP-028 Findings of the review of P1]]、F1）。
`test/forms_crossing.jl` 在正常、带标志与零精度信念的 150 个随机对上检查 `combine`、`belief_distance` 与 `damp`，每侧均可采用任一形式，并与两侧都取典范形式时的运算结果比较（3 003 检查）；阻尼检查在修复前的代码上会失败；还在 60 个随机实例上检查对偶对（1 080 检查）。未检查：秩阈值附近的距离。若消息的精度在轮间跨过该阈值，消息就会改变形式，其扩展形式的距离随后会计入平坦子空间的改变（至 1）和较大的方差，而典范距离则会很小。这按定义可以预期，但未在运行中测量。
`HardConstraintFactor`（Lenticulum）在任何调度下发出扩展 Gaussian。测试：`test/runtests.jl`、"combine with extended Gaussians" 与 "the
message store takes extended Gaussians"。

**熵（2026-11-11）。**扩展 Gaussian 的 `variable_entropy` 是
`LenticulumCore.support_entropy`：相对于信念支撑上 Lebesgue 测度的熵，点为 `0`，与 `DiracBelief` 相同。若硬约束在某些方向上固定了变量，该变量因此具有有限的计数项；若存在平坦方向（非正常边际），则会抛出异常。在带有硬关系的树上，Bethe 自由能此时为
$-\log Z$（Lenticulum `test/hard_free_energy.jl`；约定在
`lib/LenticulumCore.jl/src/extended_gaussian.md`、"Entropy"）。

## 混合遇到扩展 Gaussians（2026-11-17、P27）

在 `HardConstraintFactor` 也会到达的变量上，`SwitchingConstraintFactor` 发送
Gaussian 混合，而该关系发送的是带硬方向的扩展 Gaussian。混合乘积（`_mixture_product`、`messages.jl`）需要该组合的 `combine_with_overlap`，但此前没有对应方法：`ArgumentError: no product rule for mixture components`。

**重叠。**设 $d$ 固定 $H^\top x = h$（其硬方向 $H$ 为标准正交），并在其支撑
$S$ 上为 Gaussian 或平坦，写成 $x = x_0 + U s$，其中 $U$ 是 $H^\perp$ 的标准正交基（LenticulumCore `_hard_reduction`），其 Gaussian 部分是典范对
$(\eta_s,\Lambda_s)$。分量 $c$ 的权重为

$$
Z \;=\; \int_S p_c(x)\, p_d(x)\, d\sigma(x),
$$

$\sigma$ 是坐标 $s$ 下 $S$ 上的 Lebesgue 测度。它是
$\int p_c(x)\,\mathcal N(x;\mu_d,\Sigma_d+\varepsilon I)\,dx$ 在
$\varepsilon\to0$ 时的极限，并且有限：若 $d$ 没有平坦方向，它就是
$\mathbb E_{x\sim d}[p_c(x)]$，即 $S$ 上概率测度下的期望，因此可以比较分量在任意维数支撑上的权重。正常的 $c$ 在 $S$ 上分解为其边际 $H^\top x$ 在 $h$
处的密度，以及给定 $H^\top x = h$ 时的条件密度；条件密度在 $s$ 坐标下的典范形式为
$(U^\top(\eta_c-\Lambda_c x_0),\, U^\top\Lambda_c U)$：

$$
\log Z \;=\; \log\mathcal N\bigl(h;\, H^\top\mu_c,\, H^\top\Sigma_c H\bigr) \;+\; \log\int c_s(s)\, d_s(s)\, ds .
$$

第二项是上面的 Gaussian 重叠（`_overlap`）：$d$ 在 $S$ 上正常时精确，
$d$ 某处平坦时则差一个只依赖 $d$ 的常数（例如非正常 Gaussian 位点：一个混合相对那一个位点的权重是正确的）。两项都不会减去很大的对数划分。非正常 $c$（非归一指数）没有边际；其项是它在 $x_0$ 的值加上其限制上的重叠。无硬方向时，规则与
Gaussian 对相同。两个都有硬方向的扩展 Gaussian 会被拒绝：两个低维支撑上的律相交于一个对两者都为零测度的集合，因此它们的重叠不是有限的。代码：`_extended_overlap`。

**期望传播。**在切换节点上使用 `ExpectationPropagationRule()` 时，腔是扩展的，倾斜信念（腔 × 混合）是共享腔硬方向的扩展 Gaussian 的混合。对其调用 `ep_project`
后，得到总矩对应的扩展 Gaussian，这些方向上的方差为零，因此它们仍保持为硬方向（若某个分量在某处平坦，则返回 `nothing`）。`ep_divide(p, cavity)` 只在腔的支撑上有定义，其中两者都是 Gaussian，对数密度为
$\eta^\top x - \tfrac12 x^\top\Lambda x + \text{const}$（其典范部分在硬方向和平坦方向上的精度为零）：该位点是 `GaussianBelief`
$(\eta_p-\eta_c,\,\Lambda_p-\Lambda_c)$，沿硬方向平坦，声明为非正常，并且与任何 Gaussian 位点一样可能不定。若投影的硬方向或硬值与腔不同，则返回
`nothing`（更新被跳过；这些值在评审前未检查，[[LP-046 Findings of the review of P27]]，F1）。

**不定 Gaussian 乘以扩展 Gaussian。**
`combine(a::GaussianBelief, b::ExtendedGaussian)` 此前会经过 `extended(a)`，而后者会拒绝负方向，因此上面的位点无法再次与腔相遇。对于不定 `a`
（`_indefinite`），现在通过 LenticulumCore `_from_potential`（`_potential_conjoin`）计算势的乘积
$[H_b^\top x = H_b^\top\mu_b]\cdot\exp((\eta_a+\eta_b)^\top x - \tfrac12 x^\top(\Lambda_a+\Lambda_b)x)$。它检查相加后的精度在 $b$ 留下的自由部分上是否正半定，因为 `_psd_split` 会把负特征值计为零特征值，并在乘积不可归一化的地方返回平坦方向。它还检查精度为零的方向上是否没有任何剩余成分。其他
Gaussian 仍按原路径处理，行为不变。

**Lenticulum 侧。**离开变量的消息把混合带入关系因子：
`HardConstraintFactor` 曾拒绝混合输入，`LinearConstraintFactor` 只塌缩
Gaussian 混合。两者现在都会将混合（也包括扩展分量）归约为其总矩（`moment_match`），就像处理 Gaussian 混合一样（假设密度滤波，
Lenticulum `gaussian.md`、"Mixture inputs"）。

**测试。**`test/overlap.jl`、"P27: combine_with_overlap of a Gaussian
and an extended Gaussian"：在 60 个随机实例（2 到 4 维、1 到 $n$ 个硬方向、平坦方向、正常与非正常分量）上，将结果与 $x = \mu_d + Gz + Ft$（z 服从标准正态分布，t 取 Lebesgue 测度）上的闭式 $\log\int c\,dd$ 比较，精度到 $10^{-9}$，并包括 $10^6$ 的平移、点情形、拒绝情形和软情形（383 检查）。
"P27: expectation propagation with an extended cavity"：
`combine(ep_divide(p, cavity), cavity)` 在 40 个随机实例（其中包含不定位点）上恢复 $p$；不定 Gaussian 与硬关系的乘积与支撑上的稠密求解比较；还检查 F1 的拒绝情形（285 检查）。Lenticulum 的 `test/mixture_extended.jl` 在盘中，对同一变量上的切换因子与硬关系，在两种调度和两种规则下与结果枚举比较（1152 检查，最大误差 $1.4\times10^{-11}$）。

**它做不到什么。**两个带硬方向的扩展分量会被拒绝（见上）。远离原点的非正常分量没有重定心（LP-019 的参考点只用于非正常 Gaussian 位点），所以那里可能丢失数字；未测量。正常分量则不会丢失数字：两侧同时平移 $10^6$ 时，`logZ` 的变化小于
$10^{-7}$（已测试）。通过新重叠与 `_potential_conjoin` 计算的导数（ForwardDiff、Zygote）未测试。若图的变量边际是混合，则 Bethe 自由能没有对应的
`variable_entropy`（Gaussian 混合也没有：混合的熵没有闭式），因此
`scalar_free_energy` 在 `BeliefPropagation()` 下会拒绝它；在
`ExpectationPropagationRule()` 下，边际是投影，能够运行（探针，不是测试）。

**困难。**第一个 oracle，即极限 $\Sigma_d + \varepsilon HH^\top$ 与
$L\cdot FF^\top$，仅一致到 $10^{-6}$（$\varepsilon$ 较大时是截断误差，较小时是舍入误差）；后来改用 $x = \mu_d + Gz + Ft$ 上的闭式。`_potential_conjoin` 的静默平坦方向由其拒绝测试发现。

## 混合约化（2026-11-12、P17）

`reduce_mixture(m; max_components, prune)` 与
`reduce_message(::MixtureBelief{<:GaussianBelief}, M)`（即
`MixtureReduction(M)` 节点的消息）定义在这里。它们过去位于 Lenticulum 的
`beliefs.jl` 中；那里的 `reduce_message` 方法属于类型盗用（Mycelium 的函数作用于 LenticulumCore 的类型），而没有 Lenticulum 的 Mycelium 会拒绝约化
Gaussian 混合。代码不变；Lenticulum 重新导出 `reduce_mixture`。理论（Runnalls 关于合并的 KL 散度上界，该合并保持总均值和协方差）以及超出预算时拒绝非正常分量的规则，见 Lenticulum 的 `beliefs.md` 中的 "The reduction of a
message"。

在 `test/mixture_reduction.jl` 中只用 Mycelium 与 LenticulumCore 测试：
对于 2–6 个分量的 30 个随机混合，从 1 到 K + 1 的每种预算下都检查：混合在预算范围内保持不变；预算为 1 时得到矩匹配的 Gaussian；否则得到所请求数量的分量，并使总均值与协方差保持到
$10^{-10}$。Mistral 在 40 个随机混合上将移动后的函数与移动前的代码比较，发现二者相同（[[LP-029 Findings of the review of P17 and P18]]）。

## 阻尼与非正常标志（GH-18、2026-11-17）

`_damp` 曾把元数据组合为 `a.improper && b.improper`，所以具有互补零空间的两个非正常位点——其加权精度和为正定——会使结果保持非正常，`belief_cov` 随后拒绝它。阻尼结果的标志现在根据组合支撑决定（`_damped_improper`）：当两侧都带标志时，仅当每个精度都在数值上秩亏（这是标志的主张，可在谱中看到）且和为满秩时，结果才为正常；若零空间重合，或某一侧满秩从而与标志矛盾，或和为奇异，结果仍为非正常，端点处则退化为带标志那一侧自身的标志。计算秩时对值使用 `stop_gradient`，并采用分解元素类型对应的容差（`_numerical_rank`），所以 Float32 精度按 `eps(Float32)` 判定。设备
`_damp`（对角精度）仅通过约简操作应用同一规则。测试：`test/runtests.jl` 中的
"GH-18"（互补、重合、被反驳的标志、端点、稠密与对角精度、Float32），以及 `LENTICULUM_DEVICE_TESTS=true` 下的 `test/device_improper.jl`。

## 元素类型

P32 从 Gaussian 对数密度与重叠权中移除 Float64 归一化因子，包括非正常/
非正常与 Gaussian/硬扩展乘积。每个 `log(2π)` 都在提升后的计算类型中使用
`LenticulumCore._log2π(T)` 求值；若参考移位缺失，则使用类型化的零。输入不会被收窄或转换为固定精度：混合输入会提升。Float64 算术次序保留。
`test/element_type.jl` 将正常重叠与闭式结果比较，并测试对数密度、非正常乘积与硬点。比较容差、秩决定与混合约化策略不变；这些不是能量或消息存储类型。扩展/扩展代数属于 LenticulumCore，且这里不作修改。

## 设备数组（Q7）

混合投影为主机侧的每个分量读取一个权重，并在分量所在的后端上构造总协方差。Gaussian 投影使用共享的 SPD 例程分解该协方差。

## Q20 设备消息路径

混合约化使用主机权重进行修剪和配对选择，将分量矩与协方差分解保留在设备上，并上传最终权重。EP 投影在分量循环中只下载一次归一化权重，并将投影后的矩保留在设备上。

EP 位点除法在正定性检查时将设备精度保留在设备上。

两个扩展 Gaussian 的 `belief_distance` 在其中一个位于主机时，将两者移到同一个设备（`TrivialBelief` 的扩展形式，在 CUDA 上的平均场轮中遇到；LP-095）。

平坦方向倾斜测试与 EP 的两个支撑测试（硬空间投影子，以及均值的硬值）使用工作元素类型（对偶的值类型）的 $\sqrt{\epsilon}$，仍像以前一样按
$\max(\lVert\eta\rVert, 1)$ 与 $\max(\lVert\mu_c\rVert, 1)$ 缩放（LP-114、ML-M2）。它们过去使用
$\sqrt{\epsilon_{\text{Float64}}}$，导致受支持的 Float32 输入被拒绝；Float64
结果不变。

`_indefinite` 的负特征值阈值使用谱元素类型对应的 $\epsilon$。

绝对与相对扩展信念残差将两个信念统一到第一个设备后，再比较均值、协方差与投影子。
