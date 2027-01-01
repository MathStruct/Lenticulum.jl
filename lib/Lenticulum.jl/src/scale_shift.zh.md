#implementation

> `ScaleShiftFactor(x, z, dim; groups)`（`scale_shift.jl`）：归一化的变量代
> 换 $z = (x - b) \oslash s$，精确地，作为给定 $z$ 时 $x$ 的密度
> $\delta(x - s \odot z - b)$，其对数 Jacobian $\sum_i \log s_i$ 进自由能、
> 参数梯度是自由能的。数据通道标准化（`scale_shift_parameters`）与 Glow 的
> ActNorm。Backlog 行 U3。

> 来源：Kingma & Dhariwal, *Glow: Generative Flow with Invertible 1x1 Convolutions*, NeurIPS 2018, §3.1（ActNorm、依赖数据的初始化）；Yedidia, Freeman & Weiss, *Constructing free-energy approximations and generalized belief propagation algorithms*, IEEE Trans. Inf. Theory 51 (2005)（Bethe 自由能与 BP 不动点）。代码：`scale_shift.jl`、`hard_constraint.jl`（消息、Bethe 项）、`lib/MyceliumLearning.jl/src/gradient.jl`（包络梯度）；测试：`test/scale_shift.jl`。
>
> 文献：[[Bibliography#^kingma2018glow|Kingma & Dhariwal 2018]] · [[Bibliography#^yedidia2005bethe|Yedidia et al. 2005]]
>
> 理论（CT-ML wiki）：[Gaussian Relations](https://mathstruct.org/CategoryTheory-ML-Wiki/Gaussian-Relations)

## 理论

因子是 $f(x, z) = \delta(x - s \odot z - b)$、相对 $x$ 上 Lebesgue 测度的
给定 $z$ 时 $x$ 的条件密度，$s = \exp(\text{logs})$、$b$ 每组坐标一项。$x$
观测在 $x_0$、$z$ 上密度 $p_z$ 时，

$$
p(x_0) \;=\; \int p_z(z)\, \delta(x_0 - s \odot z - b)\, dz \;=\; \frac{p_z\bigl((x_0 - b) \oslash s\bigr)}{\prod_i s_i},
$$

即变量代换公式。另一种读法 $\delta(z - (x - b) \oslash s)$、给定 $x$ 时
$z$ 的密度——没有 $\prod_i s_i$：学得的尺度会缩小 $x$ 以提高 $z$ 的密度、
自由能不拟合而下降（LP-022 的坍缩）。

它是 `HardConstraintFactor` 的关系
$x - \operatorname{diag}(s)\, z = b$（$A_x = I$、
$A_z = -\operatorname{diag}(s)$、$c = b$）。其消息是穿过两个仿射映射的推
前，其 Bethe 项是
$\tfrac12 \log\det(\tilde G \tilde G^\top) - H_R(b_f)$
（`hard_constraint.md` 的 "Free energy"）。$x$ 是点时 $\tilde G =
-\operatorname{diag}(s)$、项是 $\sum_i \log s_i$、即对数 Jacobian。输入中
无硬方向时 $R$ 是 $z \mapsto s \odot z + b$ 的图、
$\tfrac12\log\det(GG^\top) = \tfrac12 \sum_i \log(1 + s_i^2)$、
$H_R = H(q_z) + \tfrac12 \sum_i \log(1 + s_i^2)$，所以项是
$-H(q_z) = -H(q_x) + \sum_i \log s_i$。

## 参数梯度

Mycelium 的包络梯度在信念固定处对每因子项求导（`gradient.md`）。确定性
因子没有那样的导数：其信念住在随 $(b, s)$ 移动的关系上，$x$ 观测时它拖着
$z$ 的信念走、点 $z^* = (x_0 - b) \oslash s$。回退——固定进入消息处的局
部项——只给对数 Jacobian 的导数：三维链（$z$ 上先验、$x$ 观测）上它对
$\partial(b, \text{logs})$ 返回 $(0, 0, 1, 2)$，而证据的梯度是
$(-0.28, -3.17, 0.89, -11.09)$（`ScaleShiftFactor` 的第一个原型，
2026-11-20）。

固定消息处正确的是 Bethe 自由能消息形式中的因子项
$-\log Z_f(m, \theta) = -\log \int f_\theta\, m_x m_z$：该形式在不动点处对
消息稳定、变量与边项不依赖 $\theta$，所以

$$
\frac{dF}{d\theta} \;=\; -\,\partial_\theta \log Z_f(m^*, \theta).
$$

对有密度的因子这是 $\mathbb E_{b_f}[-\partial_\theta \log f]$、包络梯度
（LP-020 的）。对本因子，自由能有限处
$Z_f = \int m_x(s \odot z + b)\, m_z(z)\, dz$ 有限。代码用恒等式

$$
-\log Z_f \;=\; F_f \;+\; \mathbb E_{b_f}\bigl[-\log m_x(x) - \log m_z(z)\bigr] \;+\; \text{const},
$$

其中每个输入只数其 Gaussian 方向：
$\tfrac12\operatorname{tr}(\Lambda C) + \tfrac12 \delta^\top\Lambda\delta$，
$\Lambda$ 是输入在其上的精度、$(\mu, C)$ 是因子信念的边际、
$\delta = \mu - \mu_m$ 是对输入均值的偏移。第一版用非中心的
$\tfrac12 \mu^\top\Lambda\mu - \eta^\top\mu$。均值 $10^8$ 处能量的变化被
抵消吃掉、默认梯度对 $-1$ 给出 $5\cdot10^5$（[[LP-070 Findings of the
review of U3]]，发现 3）。输入的点、硬方向与平坦方向加常数。
`factor_belief` 返回消息与当前参数处该能量的值（`ScaleShiftBelief`）。
`belief_free_energy` 在 `fit` 之内返回 $F_f$ 加能量减该值。其值是 $F_f$、
其在固定消息处的导数是 $-\partial_\theta \log Z_f$。

在原型链上这给出证据的梯度：ForwardDiff 与 Zygote 到 $10^{-15}$、默认有
限差分到 $10^{-9}$。测试在随机树上检查它（`test/scale_shift.jl`）。

## 实现

消息按坐标映射输入的均值、协方差与平坦方向（`_scale_shift_message`）：
朝 $z$ 是 $\mu \mapsto (\mu - b) \oslash s$、
$\Sigma \mapsto S^{-1}\Sigma S^{-1}$、$D \mapsto S^{-1} D$，朝 $x$ 反过
来。`ExtendedGaussian` 构造器把结果重归一化。可逆对角映射对三者都精
确、$O(d^2)$。第一版走 `HardConstraintFactor` 的推前与原像。其特征值截断
使 Float32 的 $10^{-6}$ 方差在 1 旁一个方向硬、另一个方向平（LP-070，发现
2）。Bethe 项与平均场拒绝是 `HardConstraintFactor` 的。因子持有一个
`HardConstraintFactor((x = d, z = d), d)`、每次调用从 $(b, \text{logs})$
构建其参数 $(A, c)$（`_scale_shift_relation`、无改动以让 ForwardDiff 与
Zygote 穿过）、Float32 时用参数浮点类型的零噪声重建它（噪声定该因子的元
素类型）。`scale_shift_parameters(f, X)` 在数据 `X`（`dim × N`）上把 $b$
设为每组的均值、$s$ 设为其（按计数归一的）标准差。它从一开始就在浮点中
工作、平方前按最大偏差缩放、拒绝全部元素相等的组（LP-070，发现 5）。对
$z$ 上标准正态先验下的 i.i.d. 数据这些是最大似然估计。

## 它做不到什么

- **代价。**消息是 $O(d^2)$ 加 `ExtendedGaussian` 构造器的归一化。自由能
  与梯度走一般 `HardConstraintFactor` 路径（$2d$ 维关系的 SVD 与特征分
  解）。未测。
- **经它遇到的限制、未改**（LP-070）：
  - **转换输入。**精度有 $10^{-16}$ 特征值挨着 1 的正常 Gaussian 在转换
    成扩展 Gaussian 时该方向变平。
  - **Float32 扩展 Gaussian。**Float32 扩展 Gaussian 把低于最大者的
    $32\,\varepsilon_{32}$ 的方差取为硬方向（LP-069）。$s = 10^{-3}$、两
    侧单位先验的 Float32 树得到错的边际与自由能、消息却对。
  - **点的混合。**`moment_match` 没有对 `DiracBelief` 混合的方法，本因子与
    `HardConstraintFactor` 都调用它。
  - **默认梯度。**`ad = nothing` 用固定步长的中心差分。Float32 数据上偏
    2–5%、均值 $10^8$ 处偏 $2\cdot10^{-3}$，ForwardDiff 与 Zygote 则精
    确。
- **一个变量的两个精确观测**（I26 修复，2026-11-20）。一个变量的两个斜的
  精确投影给出对的边际与错的 Bethe 自由能，有本因子与否都一样（LP-070，
  发现 1）。变量项现在加上硬消息的交叠（Mycelium `free_energy.md` 的
  "Exact messages that meet at a variable"），本因子的消息遇到另一个精确
  消息的情形与梯度一起测试（`test/hard_overlap.jl`）。
- **盘子。**无批 `factor_messages`；盘子逐副本调 `factor_message`。副本间
  的共享参数经 `params = :key` 工作。
- **隐式伴随。**`adjoint = :implicit` 拒绝带扩展 Gaussian 消息的图
  （"no coordinates for ExtendedGaussian"），所以因子只能经包络梯度学
  习。
- **负尺度。**$s = \exp(\text{logs}) > 0$。反射不是参数。
- **共享统计。**`scale_shift_parameters` 是一次性初始化、不是批归一化的滑
  动统计；它们的概率版本是行 U4。

## 元素类型（Q4）

依赖数据的初始化在输入矩阵的数组族与浮点类型中分配其结果。因子信念下的能
量从参数与进入信念的提升类型中的零出发。无数据的参数初始化器保留 Float64
默认。精确关系的一般谱路径与硬约束有同样的 BigFloat 限制。

## 设备数组（Q7）

Adapt 移动存储的硬关系、把组索引留在宿主。恒等与对角系数在平移与尺度参数
旁构建。

冻结的输入能量在停止梯度后保留其工作标量类型。所以 ForwardDiff 值在冻结能
量中带零偏导。单个与批的冻结信念在 `test/eltypes.jl` 中检查。

## LP-094 part 2（2026-11-27，Q19 评审的元素类型）

**发现 7。**`_scale_shift_map` 曾从
`float(promote_type(eltype(ps.b), eltype(ps.logs)))` 取类型，所以整数的
`b`/`logs` 把 Float32 调用加宽到 Float64。现在是
`_scale_shift_map(f, ps, inputs...)`、
`T = _compute_eltype(Float64, ps.b, ps.logs, inputs...)`，
`_scale_shift_relation`/`_scale_shift_message` 把消息（相应地信念）传过
去；`local_free_energy` 与 `mean_field_message` 传它们的。测试：
`test/lp094.jl`，发现 7。

## Q20 设备消息路径

从设备样本初始化按每组的整数行索引 gather 该组、在设备上约简均值与散布、
一起上传组偏置与对数尺度。组索引与标量初始化循环留在宿主。

LP-114 LT-M11e 与 LT-M11f 把尺度与平移对齐到进入信念、并把该放置用于其矩
映射。类型化的零噪声协方差从既有硬关系或进入关系的工作设备取存储。
