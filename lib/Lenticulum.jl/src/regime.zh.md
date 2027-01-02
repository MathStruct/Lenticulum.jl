#implementation

> `RegimeFactor`：系数、噪声和右端都依赖结果的切换线性约束，
> $0 = \sum_i A_{i,k} x_i - b_k + \varepsilon_k$，
  $\varepsilon_k \sim \mathcal N(0, Q_k)$，$P(k) = w_k$。它仅通过具有逐结果 $A$
> 和 $Q$ 的聚类形式定义；在聚类节点内是精确的，在节点外则是一个单因子聚类。

> 来源：代码：`regime.jl`、`switching.jl`；Mycelium `lib/Mycelium.jl/src/cluster.jl`（`as_cluster`、逐结果形式）；测试：`test/regime.jl`
>
> 理论（CT-ML wiki）：[[Switching Constraint Factors]]、[[Composing Stochastic Factors]]

## 1. 因子

$$
f(x_1, \ldots, x_n, k) = w_k\, \mathcal N\Bigl(\textstyle\sum_i A_{i,k} x_i - b_k;\ 0,\ Q_k\Bigr), \qquad k \in \{1, \dots, K\}.
$$

`SwitchingConstraintFactor`（`switching.md`）对应 $A_{i,k} = A_i$ 且
$Q_k = Q$ 的"位置平移"情形；一般情形则列在它不支持的功能中：当 $A_k$ 或
$Q_k$ 依赖结果时，各结果的 Gaussian 具有不同精度。实例包括回归混合（实验 E1 的两条交叉线，$A_{z,k} = [-a_k\ \ 1]$）、每分量一个协方差的 Gaussian 混合、因子分析器混合，以及每 regime 一个转移矩阵的切换线性动力学。

参数为 `A`（由 $m \times d_i \times K$ 数组组成的 `NamedTuple`）、`b`（$m \times K$）和 `logw`。噪声要么固定（每 regime 一个协方差，或共享一个），要么在
`learn_noise = true` 时由参数 `L`（$m \times m \times K$）给出，
其中 $Q_k = L_k L_k^\top$，而 $L_k$ 是 `L[:, :, k]` 的严格下三角加上其对角线的指数；严格上三角不使用，梯度为零。`regime_covariances(f, ps)` 返回 $Q_k$。

**输出通道。**`output = :y` 将每个 regime 中 `y` 的系数固定为
`output_coeff`，并从参数中移除。此时因子成为 `y` 的归一化条件密度，即一个回归混合。没有这一固定时，`learn_noise` 下学习所有系数会使自由能无下界（LP-022，
`test/lp022.jl`）。

## 2. 如何计算

因子只实现 `Mycelium.cluster_form`，即残差
$\sum_i A_{i,k} x_i - b_k$ 使用逐结果的 `A` 和 `Q` 数组（`cluster.md` 的 "Per-outcome coefficients and
noise"）。由此得到：

- **聚类节点内**，可精确推断：将指派按精度类分组，每个类对应变化因子结果的一种组合，每个类进行一次 Gaussian 消元。
- **聚类之外**，其消息、信念和 Bethe 自由能与单因子聚类
  `Mycelium.as_cluster(f)` 在自身通道上的结果相同（参数包装为 `(factor = ps,)`）。发往结果的消息为 $\propto w_k \int f$；发往连续通道的消息是消除其他输入后、精度为
  $\Lambda_k = A_{t,k}^\top \bar Q_k^{-1} A_{t,k}$ 的 $K$ 个 Gaussian 的混合。自由能沿用聚类的定义：给定结果时，$b$ 为因子与输入消息的乘积，此时
  $\mathbb E_b[-\log f] - H(b)$ 具有闭式。

## 3. 它不支持什么

- **平坦输入**自 2026-11-04 起在漫射极限下积分掉（`cluster.md` 的
  "Flat directions"），前提是每个 regime 留下的平坦方向数量相同；否则拒绝消息。混合输入会塌缩为其矩。
- **带多个精度的非正常消息**会发送（自 2026-11-04；之前被拒绝）：每个非正常分量都是一个未归一化指数，并由其权重加权；Mycelium 的乘积按这种方式读取它们，因此不同精度的分量能够一致加权（`test/cluster_flat.jl`）。
- **没有平均场、混合展开或 EP 规则，也不支持盘上的块运算**：一行 regime 因子（或包含它们的聚类节点）通过绑定的单因子聚类批处理（对由 `RegimeFactor` 组成的向量使用
  `factor_messages`、`factor_beliefs`、
  `belief_free_energies`、`local_free_energies`；`cluster.md` 的
  "Per-outcome coefficients and noise"），虽然共享逐类分解，但仍把每个副本的消息构建为信念，而不是块。
- **没有博弈接口**（`assemble`、`invert`）：仅提供 Mycelium 因子方法。

## 4. 检查内容

`test/regime.jl`：

- 单个聚类中的因子分析器混合（$x \sim \mathcal N(0, I)$，三个 regime 具有不同的 $W_k$、
  $\mu_k$ 和 $Q_k$）：$F = -\log p(z)$ 的相对误差到 $10^{-12}$，
  regime 后验以及各 regime 下 $x$ 的后验均值和协方差到 $10^{-12}$；
- 自由能关于 $A$、$b$、$\log w$ 和 $L$ 的梯度，与 $-\log p(z)$ 的中心差分对照到
  $10^{-6}$，并使用 ForwardDiff 和 Zygote；
- 聚类之外：检查每分量一个协方差的 Gaussian 混合（自由能、发往 $k$ 的消息，以及 $b$ 对照闭式的梯度）、发往连续通道的消息（各分量的 $\Lambda_k$、$\eta_k$ 和权重对照闭式）、对不同精度非正常分量的拒绝，以及具有逐 regime 噪声时发往 $z$ 的消息；
- 在四个点的盘上：检查批路径、$F = -\sum_i \log p(z_i)$ 和 $b$ 的梯度。

`test/regime_plate.jl`：在随机实例上，将批处理与逐副本的消息、信念、能量和梯度比较；将带盘的聚类因子分析器混合与闭式比较；将无聚类的带盘回归混合与无盘图比较，并包含 EM
（容差见 `cluster.md`）。

`examples/regime_lines.jl`（`regime_lines.md`）：E1 的交叉线，每条线有一个噪声水平，共 300 个点；通过图上的自由能梯度拟合，在 $-\log p$ 中达到 EM 的最大似然，误差为
$2 \cdot 10^{-8}$；只共享一个噪声水平时，结果劣化 53.5。

## 5. 困难

1. **无法完成的自由能检查。**第一个测试把 $x$ 的先验放在聚类外，并把图的
   Bethe 自由能与 $-\log p(z)$ 比较。聚类发往 $x$ 的消息是混合分布，而 Mycelium
   没有混合变量信念的熵（`switching.md` §5），所以图在那里没有自由能。改为直接测试消息。
2. **Zygote 与生成器。**协方差最初用生成器构建，并展开后传入 `cat`，但 Zygote 没有对应的伴随；改用 `map` 即可。
3. **`noise` 含义歧义。**实数向量表示对角矩阵（与其他因子相同），因此逐 regime
   噪声必须是矩阵向量或 $m \times m \times K$ 数组，而不是标量向量。

## 元素类型

计算遵循所读取的参数、噪声、输入消息和数据之间的 Julia 类型提升；不会转换数据或参数来强行指定结果类型。常数和数值超参数在使用时转换。

给定精确值（`I`）时，输出系数按精确值存储，使用时采用参数的浮点类型（P34：
`constraint.md` 的 "The fixed output coefficient"），因此
`learn_noise = true` 时，默认的 `noise = 0.1` 不再加宽 Float32 因子。噪声张量遵循其 regime 协方差的类型提升，初始噪声坐标和对数权使用噪声类型。下三角掩码为布尔类型。消息和能量委托给 Mycelium 聚类推断，后者自 P32 起保留其形式和消息的元素类型。初始系数和偏移回调仍各自决定输出类型。

检查：`lib/Lenticulum.jl/test/p31_element_type.jl`。本实现并不声称覆盖所有混合精度、导数或设备配置。

## 元素类型（Q4）

固定的 regime 协方差在构建聚类形式前转换为参数树的类型。聚类在提升该形式时使用输入信念。所有连续通道均为隐变量的 BigFloat 情形仍需要 Mycelium 的漫射聚类特征分解，如 `test/eltypes.jl` 所记录。

## 设备数组（Q7）

Adapt 移动逐结果协方差和任何固定系数。Regime 消息和局部自由能使用 Mycelium
的连续变量设备缓冲和漫射主机谱辅助器。

## LP-094 第 2 部分（2026-11-27，Q19 评审中的元素类型）

**发现 5 和 6。**regime 因子与约束因子共享 `_logweights` 和
`_coeffs`/`_fixed_at`：`cluster_form` 现在将 `regime_covariances(f, ps)`
传给 `_logweights`（整数 `logw` 不再加宽），而 `_fixed_output` 遵循新的
`_fixed_at(C, f, ps)` 签名，因此带声明 `output` 的整数参数集采用存储噪声的浮点类型，而不是 Float64。测试：`lib/Lenticulum.jl/test/lp094.jl`，发现 5 和
6。

## Q20 设备构造器

直接构造器在数值输入所在的设备上打包逐 regime 协方差，并在写入各切片前验证每个协方差。

LP-114 LT-M16 使用协方差的元素类型抽取默认系数和偏移，并保留自定义初始化器的类型。Cholesky 初始化使用主机协方差切片，因此学得的噪声坐标与因子的其他默认参数数组一样使用主机存储——即使存储的协方差位于设备上。
