#implementation

> Gaussian 信念池化、密度、熵、阻尼与公共对数重叠住在 Mycelium 中、
> 类别与混合规则旁。

> 来源：代码：`gaussian.jl`、`../test/overlap.jl`
>
> 理论：[[Gaussian Belief]] · [[Belief Algebra]] · [[Bethe Free Energy]]

实现：`LenticulumCore.GaussianBelief` 的 Mycelium 信念接口。

## 1. 规则

| function | for Gaussians |
|---|---|
| `combine` | 典范参数的加法：精确、结合、全；只在零精度旁保留 `improper` 标志（`gaussian_belief.md`、"Declared improper"） |
| `combine` 与 `DiracBelief` | Dirac 赢（$\Lambda \to \infty$ 极限） |
| `belief_logdensity` | 闭式；仅正常信念 |
| `variable_entropy` | $\tfrac n2(1 + \log 2\pi) - \tfrac12\log\det\Lambda$、可为负 |
| `belief_distance` | $(\eta, \Lambda)$ 上的最大范数、对非正常信念也有定义 |
| `can_damp`、`_damp` | 典范参数的凸组合 |
| `combine_with_overlap` | 池化 Gaussian 及其对数重叠；第一参数正常、第二个可非正常 |

## 2. 历史

这些方法曾与类型一起在顶层 `Lenticulum` 包中、作为 Mycelium 函数的扩
展。类型移到 `LenticulumCore` 时它们移到这里（[[gaussian_belief]] §2）、
使规则坐在 [[messages]] 的类别与混合规则旁。数值规则不变；重叠规则现在
公共。

相关：[[messages]]、[[free_energy]]、[[gaussian_belief]]

正常的 c、d、logZ 是 log N(μ_c;μ_d,Σ_c+Σ_d)。非正常的 d 时它是
A(c⊙d)−A(c)、略去其未定义的归一化常数。该常数只依赖 d、且在混合分量
间相消。`test/overlap.jl` 检查正常公式与秩一非正常似然的两个正常第一参
数上的差。


## 设备对角消息（2026-10-27）

Gaussian 熵/密度用 Core 的精度 logdet 辅助器。CPU 路径仍用其 Cholesky
因子的 `logdet`；设备 Diagonal 用 `sum(log, diag)`。Julia 的通用对角
logabsdet 约简对对偶对没有 GPU 中性元素、即使计数系数为零也破坏
ForwardDiff 重放。逐元素正对角代数避免该约简。带 JLArrays 的精确/逐点
与终端分数测试在 `lib/ImplicitLayers.jl/test/device_arrays.jl` 中对
CPU 与闭式导数比较。Q7 加上 [[gaussian_belief]] 中描述的稠密精度路
径。对角重放规则见 [[gradient_couplings]]。

设备密度/熵特化只用对角字段与类型化标量常数。原生对角矩阵乘积拉回与直
接 `diag` 字段读的混合产生不兼容的 Zygote 余切；逐元素二次型避免该混
合。通用 `inv(Diagonal(device))` 在这个栈上也标量索引：Core 的设备矩构
造器/协方差访问器改为广播倒数。它们的导数与分数估计被显式测试。


## 批 C 阻尼精度（2026-10-28）

GPUArraysCore 扩展在广播前把阻尼权转换到对角 Gaussian 或 Dirac 载荷精
度。否则 Float64 关键字权加宽 Float32 设备消息。CPU 阻尼算术不变。新的
实现 flooding/残差重放测试在禁用标量索引下对 CPU 参考比较 Float32/Float64
对角 Gaussian 树/环消息与导数。见
`test/graph_adjoint_devices.jl` 与 [[gradient_couplings]]。

## 无相消的重叠（2026-10-29、LP-019 项 2 与 6）

`combine_with_overlap` 曾返回 $A(c \odot d) - A(c) - A(d)$。每个对数划
分持有项 $\mu^\top\Lambda\mu/2$、$|\mu| \sim 10^8$ 处差丢掉每个数字：两
个相同的 $\mathcal N(10^8, 1)$ 给 $-4$ 而非 $-\tfrac12\log 4\pi$、混合
的乘积权移 $10^8$ 后成为 `[0.5, 0.5]` 而非 `[0.5312, 0.4688]`。正常对
现在用卷积
$\log\mathcal N(\mu_c - \mu_d;\, 0,\, \Sigma_c + \Sigma_d)$、它只依
赖均值之差。非正常 $d$ 时值仍是
$\log\int p_c(x)\exp(\eta^\top x - x^\top\Lambda x/2)\,dx$
（`overlap.jl` 测试的约定）、关于 $\mu_c$ 展开。该值确实是
$\eta^\top\mu_c$ 大小的、混合权归一时无害。

平移不变性保持到典范形式本身失败：$|\mu| \sim 10^{12}$ 之外、
$\mu = \Lambda^{-1}\eta$ 只恢复到 $\sim 10^{-16}|\mu|$、没有重叠公式修
得了。

规则需要正常的第一参数。`_mixture_product` 现在把正常 Gaussian 放前、
无论它来自乘积哪侧、所以混合与非正常位置的池化不再依赖因子插入次序。
在 `test/lp019.jl` 测试。

### 评审后（2026-10-30）

Codex 对该修复的评审找到四个缺口、现已关闭：正常情形曾对 Cholesky 因
子调 `inv`（无 Zygote 规则）且标量索引对角设备数组、所以现在经
`belief_cov` 与 LenticulumCore 的
`_precision_factor`/`_solve`/`_logdet`；相加时接近 floatmax 的有限协方
差溢出、所以 $\Sigma_c + \Sigma_d$ 按其最大对角项缩放；远离原点的非正
常位置留下 $10^{16}$ 大小的对数质量、所以混合乘积把每个非正常位置重定
心到一个参考点（另一侧第一个正常分量的均值；`_overlap(c, d, ref)`）并先
减最大值归一。`combine_with_overlap(c, d)` 自己保持 `overlap.jl` 测试的
未移位约定。

第二次评审（2026-10-30）：正常情形按坐标缩放、
$D^{-1}(\Sigma_c + \Sigma_d)D^{-1}$、
$D = \operatorname{diag}(\sqrt{\max(\Sigma_{c,ii}, \Sigma_{d,ii})})$
（`_scaled_sum`、保持对角、所以巨大与微小方差共存、设备/Zygote 路径广
播）；混合乘积只在另一侧恰有一个非正常位置时重定心、因为丢掉的常数在位
置间不同。

## 期望传播（2026-11-03）

`ExpectationPropagationRule()` 的 Gaussian 部分（`passing.md`）：

- `ep_project(m::MixtureBelief{<:GaussianBelief})`：总均值
  $\mu = \sum_k w_k \mu_k$ 与协方差
  $\sum_k w_k(\Sigma_k + (\mu_k - \mu)(\mu_k - \mu)^\top)$、如
  Lenticulum 的 `moment_match`、但分量非正常或协方差不正定时返回
  `nothing` 而非抛出：规则然后跳过更新。
- `ep_divide(p, c)`：$(\eta_p - \eta_c, \Lambda_p - \Lambda_c)$、差非
  正定时声明非正常。EP 位置常非正常：clutter 问题上腔已解释的离群点的位
  置精度是负的。
- `_indefinite(b)`：特征值低于
  $-16\, d\, \varepsilon\, \max|\lambda|$ 的精度；EP 节点跳过其因子会收到
  这种腔的更新、因为因子只取正半定输入。


## 非正常分量的乘积（2026-11-03）

`combine_with_overlap(c, d)` 曾要求正常的 `c`。两者都非正常——似然混
合携带的非归一指数
$\exp(\eta^\top x - \tfrac12 x^\top \Lambda x)$——时、乘积精确：指数相
乘、$(\eta_c + \eta_d, \Lambda_c + \Lambda_d)$、没有要取的重叠积分。和
正常时它被归一、其质量
$\tfrac12 \eta^\top \Lambda^{-1} \eta + \tfrac d2 \log 2\pi - \tfrac12 \log\det \Lambda$
进 $\log Z$；否则它是 $\log Z = 0$ 的非归一指数。带重定心点 `ref`
（LP-019）时、`d` 的同一常数如正常情形一样被丢、$d$ 在 `ref` 处求值。
两个似然的混合——两个数据点到同一变量的消息——现在可以池化；clutter 问
题上的精确信念传播需要它（`test/mixture_rules.jl`、它还在一维对与非正常
情形上检查公式）。

归一化不从彼此减对数划分、但它确实直接算
$\tfrac12 \eta^\top \Lambda^{-1} \eta$、乘积远离原点时大；LP-019 对正
常对的照顾（卷积形式）在这里没有对应。

## 扩展 Gaussians（2026-11-10）

`combine` 取 `LenticulumCore.ExtendedGaussian`
（`lib/LenticulumCore.jl/src/extended_gaussian.md`）：两个、或一个与
`GaussianBelief`、经精确乘积组合（`_conjoin`、类型旁）、它堆叠硬约束、
在其留自由的之上加精度、并保持两者中都平的方向。`DiracBelief` 仍支
配、如对 Gaussian、但先对照另一侧的硬约束检查：违反其中一个的钳是
`ArgumentError`、如两个不同的钳。与扩展 Gaussian 的乘积的结果是扩展
Gaussian、即使两个输入都能以典范形式表示。

**store 接受它们（2026-11-11）。**`belief_distance` 比较 $\mu$、$\Sigma$
与到平坦方向的投影子（与其基无关）；对 `GaussianBelief`、`DiracBelief`
或 `TrivialBelief` 比较另一个的扩展形式、所以改变种类的消息收敛。
`damp` 是几何混合 `LenticulumCore._damp_extended`：Gaussian 方向上的典
型规则、一侧平坦方向上渐变、两个硬值的加权平均。自 2026-11-12（P1）起
这对混合对也成立——扩展 Gaussian 与 `GaussianBelief` 任意次序：
`GaussianBelief` 作为其扩展形式被阻尼。之前 `can_damp` 对该对无方法、
`damp` 无信号地返回未阻尼的新消息——似然在轮间改变形式时发生（输入缺
时平坦、到达后正常）。对对偶数（ForwardDiff）的 `GaussianBelief`、
`combine`、`belief_distance` 与 `damp` 在扩展侧无硬方向时取其典范形
式；有硬方向时无典范形式、自 P4（2026-11-16）起对偶侧取其扩展形式、它
在常数秩处移动（LenticulumCore `extended_gaussian.md`、"Derivatives"）。
P4 之前该对是 `ArgumentError`（`can_damp` 为 false）。更早、`combine` 在
那里抛 `MethodError`、`infer!` 内、在听到对偶带标志消息与普通扩展消息
的变量上（[[LP-028 Findings of the review of P1]]、F1）。
`test/forms_crossing.jl` 在正常、带标志与零精度信念的 150 个随机对上检
查 `combine`、`belief_distance` 与 `damp`、每侧任一形式、对两侧都取典
范形式的操作（3 003 检查）；阻尼检查对修复前代码失败；对偶对在 60 个随
机实例上（1 080 检查）。未检查：秩阈值附近的距离。精度在轮间穿过它的消
息改变形式、其扩展形式中的距离然后计平坦子空间的改变（至 1）与大方
差、而典范距离会小。这来自定义、未在运行中测。
`HardConstraintFactor`（Lenticulum）在任何调度下发扩展 Gaussians。测
试：`test/runtests.jl`、"combine with extended Gaussians" 与 "the
message store takes extended Gaussians"。

**熵（2026-11-11）。**扩展 Gaussian 的 `variable_entropy` 是
`LenticulumCore.support_entropy`：相对信念支撑上 Lebesgue 测度的熵、点
为 `0`、如 `DiracBelief`。硬约束在某些方向固定的变量因此有有限计数
项、平坦方向（非正常边际）抛出。带硬关系的树上 Bethe 自由能于是是
$-\log Z$（Lenticulum `test/hard_free_energy.jl`；约定在
`lib/LenticulumCore.jl/src/extended_gaussian.md`、"Entropy"）。

## 混合遇到扩展 Gaussians（2026-11-17、P27）

`HardConstraintFactor` 也到达的变量上的 `SwitchingConstraintFactor` 发
Gaussian 混合、其中关系发带硬方向的扩展 Gaussian。混合乘积
（`_mixture_product`、`messages.jl`）需要该对的 `combine_with_overlap`、
而它没有：`ArgumentError: no product rule for mixture components`。

**重叠。**设 $d$ 固定 $H^\top x = h$（其硬方向 $H$、正交归一）并在其支撑
$S$ 上 Gaussian 或平坦、写作 $x = x_0 + U s$、$U$ 是 $H^\perp$ 的正交归
一基（LenticulumCore `_hard_reduction`）、其中其 Gaussian 部分是典范对
$(\eta_s,\Lambda_s)$。分量 $c$ 的权是

$$
Z \;=\; \int_S p_c(x)\, p_d(x)\, d\sigma(x),
$$

$\sigma$ 是坐标 $s$ 中 $S$ 上的 Lebesgue 测度。它是
$\int p_c(x)\,\mathcal N(x;\mu_d,\Sigma_d+\varepsilon I)\,dx$ 当
$\varepsilon\to0$ 的极限、且有限：$d$ 处处不平时它是
$\mathbb E_{x\sim d}[p_c(x)]$、$S$ 上概率测度下的期望、所以分量对任何维
数支撑的权可比较。正常的 $c$ 在 $S$ 上分解为其边际 $H^\top x$ 在 $h$
处的密度与其给定 $H^\top x = h$ 的条件、后者的 $s$ 中典范形式是
$(U^\top(\eta_c-\Lambda_c x_0),\, U^\top\Lambda_c U)$：

$$
\log Z \;=\; \log\mathcal N\bigl(h;\, H^\top\mu_c,\, H^\top\Sigma_c H\bigr) \;+\; \log\int c_s(s)\, d_s(s)\, ds .
$$

第二项是上面的 Gaussian 重叠（`_overlap`）、$d$ 在 $S$ 上正常时精确、
$d$ 某处平坦时差一个只依赖 $d$ 的常数（如非正常 Gaussian 位置：一个混合
对那一个位置的权是对的）。两项都不减大对数划分。非正常 $c$（非归一指
数）没有边际；其项是它在 $x_0$ 的值加其限制的重叠。无硬方向时规则是
Gaussian 对的。都有硬方向的两个扩展 Gaussians 被拒绝：低维支撑上的两个
律在两者测度零的集合中相遇、其重叠不有限。代码：`_extended_overlap`。

**期望传播。**切换节点上带 `ExpectationPropagationRule()` 时腔是扩展
的、倾斜信念（腔 × 混合）是共享腔硬方向的扩展 Gaussians 的混合。它的
`ep_project` 是总矩的扩展 Gaussian、那些方向上方差零、所以它们保持硬
（分量某处平坦时 `nothing`）。`ep_divide(p, cavity)` 只在腔的支撑上定
义、其中两者都是 Gaussian、对数密度为
$\eta^\top x - \tfrac12 x^\top\Lambda x + \text{const}$（其典范部分：硬与
平坦方向上零精度）：位置是 `GaussianBelief`
$(\eta_p-\eta_c,\,\Lambda_p-\Lambda_c)$、沿硬方向平坦、声明非正常、且如
任何 Gaussian 位置可能不定。硬方向或硬值与腔不同的投影给
`nothing`（更新被跳过；评审前值未检查、[[LP-046 Findings of the review
of P27]]、F1）。

**非正常 Gaussian 乘扩展的。**
`combine(a::GaussianBelief, b::ExtendedGaussian)` 曾经 `extended(a)`、
后者拒绝负方向、所以上面的位置不能再与腔相遇。非正常 `a`
（`_indefinite`）时乘积现在是势的乘积
$[H_b^\top x = H_b^\top\mu_b]\cdot\exp((\eta_a+\eta_b)^\top x - \tfrac12 x^\top(\Lambda_a+\Lambda_b)x)$、
经 LenticulumCore `_from_potential`（`_potential_conjoin`）。它检查和
的精度在 $b$ 留自由的上正半定、因为 `_psd_split` 会把负特征值当零的并
在乘积不可归一处返回平坦方向。它还检查零精度的方向上没剩东西。其他
Gaussians 不变地走旧路径。

**Lenticulum 侧。**离开变量的消息把混合带进关系因子：
`HardConstraintFactor` 曾拒绝混合输入、`LinearConstraintFactor` 只塌缩
Gaussian 混合。两者现在把混合——也含扩展分量——塌缩到其总矩
（`moment_match`）、如它们塌缩 Gaussian 混合（假设密度滤波、
Lenticulum `gaussian.md`、"Mixture inputs"）。

**测试。**`test/overlap.jl`、"P27: combine_with_overlap of a Gaussian
and an extended Gaussian"：60 个随机实例（2 到 4 维、1 到 $n$ 个硬方
向、平坦方向、正常与非正常分量）对 $x = \mu_d + Gz + Ft$（z 标准正
态、t Lebesgue）上闭式 $\log\int c\,dd$、到 $10^{-9}$、加 $10^6$ 的平
移、点、拒绝与软情形（383 检查）。
"P27: expectation propagation with an extended cavity"：
`combine(ep_divide(p, cavity), cavity)` 在 40 个随机实例上给回 $p$、含
非正常位置、非正常 Gaussian 与硬关系的乘积对支撑上稠密求解、与 F1 的拒
绝（285 检查）。Lenticulum `test/mixture_extended.jl`：切换因子与硬关
系在一个变量上、盘中、两种调度与两种规则下、对结果枚举（1152 检查、最
大误差 $1.4\times10^{-11}$）。

**它做不到什么。**两个带硬方向的扩展分量：被拒（上面）。远离原点的非正
常分量无重定心（LP-019 的参考点只用于非正常 Gaussian 位置）、所以那里
可能丢数字；未测。正常的不丢：两侧平移 $10^6$ 改 `logZ` 少于
$10^{-7}$（已测）。穿过新重叠与 `_potential_conjoin` 的导数
（ForwardDiff、Zygote）未测。变量边际是混合的图的 Bethe 自由能无
`variable_entropy`（Gaussian 混合也没有：混合的熵无闭式）、所以
`scalar_free_energy` 在 `BeliefPropagation()` 下拒绝它；
`ExpectationPropagationRule()` 下边际是投影、它运行（探针、非测试）。

**困难。**第一个 oracle——极限 $\Sigma_d + \varepsilon HH^\top$ 与
$L\cdot FF^\top$——只一致到 $10^{-6}$（大 $\varepsilon$ 处截断、小处
舍入）；$x = \mu_d + Gz + Ft$ 上的闭式替换了它。`_potential_conjoin` 的
静默平坦方向被其拒绝测试发现。

## 混合约化（2026-11-12、P17）

`reduce_mixture(m; max_components, prune)` 与
`reduce_message(::MixtureBelief{<:GaussianBelief}, M)`——
`MixtureReduction(M)` 节点的消息——定义在这里。它们曾在 Lenticulum 的
`beliefs.jl` 中、其中 `reduce_message` 方法是类型盗用（Mycelium 的函数
在 LenticulumCore 的类型上）、且无 Lenticulum 的 Mycelium 拒绝约化
Gaussian 混合。代码不变；Lenticulum 重导出 `reduce_mixture`。理论
（Runnalls 的合并 KL 散度上界、它保持总均值与协方差）与超预算的非正常
分量的拒绝在 Lenticulum 的 `beliefs.md`、"The reduction of a
message"。

在 `test/mixture_reduction.jl` 中只用 Mycelium 与 LenticulumCore 测试：
2–6 个分量的 30 个随机混合上、从 1 到 K + 1 的每个预算给预算内的混合不
变、一处的矩匹配 Gaussian、否则请求数目的分量、总均值与协方差保持到
$10^{-10}$。Mistral 在 40 个随机混合上把移动的函数与移动前代码比较并
发现相同（[[LP-029 Findings of the review of P17 and P18]]）。

## 阻尼与非正常标志（GH-18、2026-11-17）

`_damp` 曾把元数据组合为 `a.improper && b.improper`、所以互补零空间的
两个非正常位置——其加权精度和正定——保持结果非正常、`belief_cov` 拒绝
它。被阻尼对的标志现在从组合支撑决定（`_damped_improper`）：两侧都带
标志时、只在每个精度数值上秩亏（标志的主张、谱中可见）且和满秩时结果正
常；重合零空间、被满秩侧反驳的标志、与奇异的和保持非正常、端点归约为带
标志侧自己的。秩在值上算（`stop_gradient`）、用分解元素类型的容差
（`_numerical_rank`）、所以 Float32 精度按 `eps(Float32)` 判。设备
`_damp`（对角精度）只经约简应用同一规则。测试：`test/runtests.jl`、
"GH-18"（互补、重合、被反驳的标志、端点、稠密与对角精度、Float32）、
与 `LENTICULUM_DEVICE_TESTS=true` 下的 `test/device_improper.jl`。

## 元素类型

P32 从 Gaussian 对数密度与重叠权中移除 Float64 归一化因子、含非正常/
非正常与 Gaussian/硬扩展乘积。每个 `log(2π)` 以提升计算的类型用
`LenticulumCore._log2π(T)` 求值；缺席的参考移位是类型化的零。输入不被收
窄或转换到固定精度：混合输入提升。Float64 算术次序保留。
`test/element_type.jl` 对闭式检查正常重叠并练习对数密度、非正常乘积与
硬点。比较容差、秩决定与混合约化策略不变；这些不是能量或消息存储类型。
扩展/扩展代数属于 LenticulumCore、这里不改。

## 设备数组（Q7）

混合投影每宿主侧分量读一个权并在分量后端上构造总协方差。Gaussian 投影
以共享 SPD 例程分解该协方差。

## Q20 设备消息路径

混合约化用宿主权做修剪与对选择、把分量矩与协方差分解留在设备上、上传最
终权。EP 投影为分量循环一次下载其归一权、把投影矩留在设备上。

EP 位置除法为定性检查把设备精度留在设备上。

两个扩展 Gaussians 的 `belief_distance` 在一个在宿主上时把两者移到公共
设备（`TrivialBelief` 的扩展形式、CUDA 上平均场轮中遇到；LP-095）。

平坦方向倾斜测试与 EP 的两个支撑测试（硬空间投影子、与均值的硬值）用工
作元素类型（对偶的值类型）的 $\sqrt{\epsilon}$、如前被
$\max(\lVert\eta\rVert, 1)$ 与 $\max(\lVert\mu_c\rVert, 1)$ 缩放
（LP-114、ML-M2）。它们曾用
$\sqrt{\epsilon_{\text{Float64}}}$、拒绝受支持的 Float32 输入；Float64
结果不变。

`_indefinite` 的负特征值阈值用谱的元素类型的 $\epsilon$。

绝对与相对扩展信念残差在比较均值、协方差与投影子前把两个信念对齐到第
一个设备。
