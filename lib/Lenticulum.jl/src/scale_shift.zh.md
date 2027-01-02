#implementation

> `ScaleShiftFactor(x, z, dim; groups)`（`scale_shift.jl`）：精确的归一化变量代换 $z = (x - b) \oslash s$，即给定 $z$ 时 $x$ 的密度
> $\delta(x - s \odot z - b)$，其对数 Jacobian $\sum_i \log s_i$ 进入自由能，参数梯度即自由能的梯度。数据通道标准化（`scale_shift_parameters`）与 Glow 的
> ActNorm。待办清单第 U3 行。

> 来源：Kingma & Dhariwal, *Glow: Generative Flow with Invertible 1x1 Convolutions*, NeurIPS 2018, §3.1（ActNorm、依赖数据的初始化）；Yedidia, Freeman & Weiss, *Constructing free-energy approximations and generalized belief propagation algorithms*, IEEE Trans. Inf. Theory 51 (2005)（Bethe 自由能与 BP 不动点）。代码：`scale_shift.jl`、`hard_constraint.jl`（消息、Bethe 项）、`lib/MyceliumLearning.jl/src/gradient.jl`（包络梯度）；测试：`test/scale_shift.jl`。
>
> 文献：[[Bibliography#^kingma2018glow|Kingma & Dhariwal 2018]] · [[Bibliography#^yedidia2005bethe|Yedidia et al. 2005]]
>
> 理论（CT-ML wiki）：[Gaussian Relations](https://mathstruct.org/CategoryTheory-ML-Wiki/Gaussian-Relations)

## 理论

因子为 $f(x, z) = \delta(x - s \odot z - b)$；给定 $z$ 时，它是相对 $x$ 上 Lebesgue 测度定义的 $x$ 条件密度，其中 $s = \exp(\text{logs})$，$b$ 每组坐标一项。$x$
在 $x_0$ 处被观测，且 $z$ 上有密度 $p_z$ 时，

$$
p(x_0) \;=\; \int p_z(z)\, \delta(x_0 - s \odot z - b)\, dz \;=\; \frac{p_z\bigl((x_0 - b) \oslash s\bigr)}{\prod_i s_i},
$$

即变量代换公式。另一种读法是 $\delta(z - (x - b) \oslash s)$，即给定 $x$ 时
$z$ 的密度——其中没有 $\prod_i s_i$：这样学得的尺度会缩小 $x$ 以提高 $z$ 的密度，而自由能会在没有拟合的情况下下降（LP-022 的坍缩）。

它是 `HardConstraintFactor` 的关系
$x - \operatorname{diag}(s)\, z = b$（$A_x = I$、
$A_z = -\operatorname{diag}(s)$、$c = b$）。其消息是通过两个仿射映射得到的推前，其 Bethe 项为
$\tfrac12 \log\det(\tilde G \tilde G^\top) - H_R(b_f)$
（`hard_constraint.md` 的 "Free energy"）。当 $x$ 是点时，$\tilde G = -\operatorname{diag}(s)$，该项为 $\sum_i \log s_i$，即对数 Jacobian。输入中没有硬方向时，$R$ 是 $z \mapsto s \odot z + b$ 的图，
$\tfrac12\log\det(GG^\top) = \tfrac12 \sum_i \log(1 + s_i^2)$，且
$H_R = H(q_z) + \tfrac12 \sum_i \log(1 + s_i^2)$，所以该项为
$-H(q_z) = -H(q_x) + \sum_i \log s_i$。

## 参数梯度

Mycelium 的包络梯度在固定信念的情况下对每个因子项求导（`gradient.md`）。确定性因子没有这样的导数：其信念位于随 $(b, s)$ 移动的关系上；观测 $x$ 时，它会拖着
$z$ 的信念一起移动，后者成为点 $z^* = (x_0 - b) \oslash s$。回退方案——固定进入消息时的局部项——只给出对数 Jacobian 的导数：三维链（$z$ 上先验、$x$ 观测）上它对
$\partial(b, \text{logs})$ 返回 $(0, 0, 1, 2)$，而证据的梯度是
$(-0.28, -3.17, 0.89, -11.09)$（`ScaleShiftFactor` 的第一个原型，
2026-11-20）。

固定消息时，正确的量是 Bethe 自由能消息形式中的因子项
$-\log Z_f(m, \theta) = -\log \int f_\theta\, m_x m_z$：该形式在不动点处关于消息取驻值，且变量与边项不依赖 $\theta$，因此

$$
\frac{dF}{d\theta} \;=\; -\,\partial_\theta \log Z_f(m^*, \theta).
$$

对于有密度的因子，该式为 $\mathbb E_{b_f}[-\partial_\theta \log f]$，即包络梯度（LP-020 中的）。对于本因子，只要自由能有限，
$Z_f = \int m_x(s \odot z + b)\, m_z(z)\, dz$ 就有限。代码用恒等式

$$
-\log Z_f \;=\; F_f \;+\; \mathbb E_{b_f}\bigl[-\log m_x(x) - \log m_z(z)\bigr] \;+\; \text{const},
$$

其中只计入每个输入的 Gaussian 方向：
$\tfrac12\operatorname{tr}(\Lambda C) + \tfrac12 \delta^\top\Lambda\delta$，
其中 $\Lambda$ 是输入在这些方向上的精度，$(\mu, C)$ 是因子信念的边际，
$\delta = \mu - \mu_m$ 是相对输入均值的偏移。第一版用非中心的
$\tfrac12 \mu^\top\Lambda\mu - \eta^\top\mu$。均值 $10^8$ 处能量的变化因抵消而丢失，默认梯度对 $-1$ 给出 $5\cdot10^5$（[[LP-070 Findings of the review of U3]]，发现 3）。输入的点、硬方向和平坦方向都只贡献一个常数。
`factor_belief` 返回消息与当前参数处该能量的值（`ScaleShiftBelief`）。
`belief_free_energy` 在 `fit` 之内返回 $F_f$ 加能量减该值。其值为 $F_f$，且其在固定消息处的导数为 $-\partial_\theta \log Z_f$。

在原型链上，由此得到的证据梯度为：ForwardDiff 与 Zygote 可到 $10^{-15}$，默认有限差分可到 $10^{-9}$。测试在随机树上检查它（`test/scale_shift.jl`）。

## 实现

消息按坐标映射输入的均值、协方差与平坦方向（`_scale_shift_message`）：向 $z$ 方向映射为 $\mu \mapsto (\mu - b) \oslash s$、
$\Sigma \mapsto S^{-1}\Sigma S^{-1}$、$D \mapsto S^{-1} D$，向 $x$ 方向则取逆映射。`ExtendedGaussian` 构造器把结果重归一化。可逆对角映射对三者都精确，复杂度为 $O(d^2)$。第一版经过 `HardConstraintFactor` 的推前与原像。其特征值截断会使 Float32 下 1 附近的 $10^{-6}$ 方差在一个方向被视为硬方向，另一个方向被视为平方向（LP-070，发现
2）。Bethe 项与平均场拒绝均来自 `HardConstraintFactor`。因子持有一个
`HardConstraintFactor((x = d, z = d), d)`，每次调用从 $(b, \text{logs})$
构建其参数 $(A, c)$（`_scale_shift_relation`，不作改动以让 ForwardDiff 与
Zygote 穿过），并在 Float32 时用参数浮点类型的零噪声重建它（噪声决定该因子的元素类型）。`scale_shift_parameters(f, X)` 根据数据 `X`（`dim × N`）把 $b$
设为每组的均值，把 $s$ 设为其标准差（按计数归一）。它从一开始就在浮点数中计算，平方前按最大偏差缩放，并拒绝所有元素相等的组（LP-070，发现 5）。对于
$z$ 上具有标准正态先验的 i.i.d. 数据，这些估计是最大似然估计。

## 它做不到什么

- **代价。**消息是 $O(d^2)$ 加 `ExtendedGaussian` 构造器的归一化。自由能与梯度走通用 `HardConstraintFactor` 路径（$2d$ 维关系的 SVD 与特征分解）。未测量。
- **通过它遇到但未修改的限制**（LP-070）：
  - **转换输入。**精度在 1 附近具有 $10^{-16}$ 特征值的正常 Gaussian，在转换为扩展 Gaussian 时会在该方向变平。
  - **Float32 扩展 Gaussian。**Float32 扩展 Gaussian 把低于最大者的
    $32\,\varepsilon_{32}$ 的方差取为硬方向（LP-069）。在 $s = 10^{-3}$ 且两侧为单位先验时，Float32 树得到错误的边际与自由能，但消息却是正确的。
  - **点的混合。**`moment_match` 没有对 `DiracBelief` 混合的方法，本因子与
    `HardConstraintFactor` 都调用它。
  - **默认梯度。**`ad = nothing` 采用固定步长的中心差分。在 Float32 数据上误差为
    2–5%；在均值 $10^8$ 处误差为 $2\cdot10^{-3}$，而 ForwardDiff 与 Zygote 则是精确的。
- **一个变量的两个精确观测**（I26 修复，2026-11-20）。一个变量的两个斜向精确投影给出正确的边际和错误的 Bethe 自由能，无论是否有本因子都如此（LP-070，发现 1）。变量项现在加入硬消息的重叠部分（Mycelium `free_energy.md` 的
  "Exact messages that meet at a variable"），测试本因子的一个消息与另一个精确消息相遇的情形及其梯度（`test/hard_overlap.jl`）。
- **盘子。**没有批量 `factor_messages`；盘子对每个副本调用 `factor_message`。副本间共享参数通过 `params = :key` 生效。
- **隐式伴随。**`adjoint = :implicit` 拒绝带扩展 Gaussian 消息的图（"no coordinates for ExtendedGaussian"），所以因子只能通过包络梯度学习。
- **负尺度。**$s = \exp(\text{logs}) > 0$。反射不是参数。
- **共享统计。**`scale_shift_parameters` 是一次性初始化，而不是批归一化的滑动统计；相应的概率版本是待办清单第 U4 行。

## 元素类型（Q4）

依赖数据的初始化在输入矩阵所属的数组族和浮点类型中分配结果。因子信念下的能量从参数与输入信念提升类型后的零值开始。无数据的参数初始化器保留 Float64
默认值。精确关系的一般谱路径与硬约束有同样的 BigFloat 限制。

## 设备数组（Q7）

Adapt 移动存储的硬关系，并把组索引留在宿主上。恒等与对角系数与平移和尺度参数一起构建。

冻结的输入能量在停止梯度后保留其工作标量类型。所以 ForwardDiff 值在冻结能量中带零偏导数。单个和批量的冻结信念在 `test/eltypes.jl` 中检查。

## LP-094 part 2（2026-11-27，Q19 评审的元素类型）

**发现 7。**`_scale_shift_map` 曾从
`float(promote_type(eltype(ps.b), eltype(ps.logs)))` 取类型，因此整数的
`b`/`logs` 会把 Float32 调用拓宽为 Float64。现在是
`_scale_shift_map(f, ps, inputs...)`、
`T = _compute_eltype(Float64, ps.b, ps.logs, inputs...)`，
`_scale_shift_relation`/`_scale_shift_message` 传入消息（以及相应的信念）；`local_free_energy` 与 `mean_field_message` 传入各自的消息。测试：
`test/lp094.jl`，发现 7。

## Q20 设备消息路径

从设备样本初始化时，按每组的整数行索引收集该组，在设备上归约均值与散布，并一起上传组偏置与对数尺度。组索引和标量初始化循环仍留在宿主上。

LP-114 LT-M11e 与 LT-M11f 将尺度和平移与输入信念对齐，并把该位置用于其矩映射。类型化的零噪声协方差从现有硬关系或输入关系的工作设备获取存储。
