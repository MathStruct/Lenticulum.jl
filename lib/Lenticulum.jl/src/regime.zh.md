#implementation

> `RegimeFactor`：系数与噪声和右端一样依赖结果的切换线性约束，
> $0 = \sum_i A_{i,k} x_i - b_k + \varepsilon_k$、
  $\varepsilon_k \sim \mathcal N(0, Q_k)$、$P(k) = w_k$。它只经带逐结果 $A$
> 与 $Q$ 的聚类形式陈述，聚类节点内精确、节点外是单因子聚类。

> 来源：代码：`regime.jl`、`switching.jl`；Mycelium `lib/Mycelium.jl/src/cluster.jl`（`as_cluster`、逐结果形式）；测试：`test/regime.jl`
>
> 理论（CT-ML wiki）：[[Switching Constraint Factors]]、[[Composing Stochastic Factors]]

## 1. 因子

$$
f(x_1, \ldots, x_n, k) = w_k\, \mathcal N\Bigl(\textstyle\sum_i A_{i,k} x_i - b_k;\ 0,\ Q_k\Bigr), \qquad k \in \{1, \dots, K\}.
$$

`SwitchingConstraintFactor`（`switching.md`）是 $A_{i,k} = A_i$、
$Q_k = Q$ 的情形，即"位置平移"情形，并把一般情形列在不做之下：$A_k$ 或
$Q_k$ 依赖结果时各结果的 Gaussian 有不同精度。实例有回归混合（实验 E1 的
两条交叉线，$A_{z,k} = [-a_k\ \ 1]$）、每分量一个协方差的 Gaussian 混合、
因子分析混合、以及每 regime 一个转移矩阵的切换线性动力学。

参数是 `A`（$m \times d_i \times K$ 数组的 `NamedTuple`）、`b`（$m \times
K$）与 `logw`。噪声固定（每 regime 一个协方差、或共享一个），或
`learn_noise = true` 时是参数 `L`（$m \times m \times K$），
$Q_k = L_k L_k^\top$、$L_k$ 是 `L[:, :, k]` 的严格下三角加其指数化的对角；
严格上三角未用、梯度为零。`regime_covariances(f, ps)` 返回 $Q_k$。

**输出通道。**`output = :y` 把每个 regime 中 `y` 的系数固定在
`output_coeff` 并从参数中删去。因子于是成为 `y` 的归一化条件密度、一个回
归混合。没有它，`learn_noise` 下学每个系数没有下界（LP-022，
`test/lp022.jl`）。

## 2. 怎么算

因子只实现 `Mycelium.cluster_form`：带逐结果 `A` 与 `Q` 数组的残差
$\sum_i A_{i,k} x_i - b_k$（`cluster.md` 的 "Per-outcome coefficients and
noise"）。这给出：

- **聚类节点内**，精确推断：指派按精度类分组、每类对应变化因子结果的一个
  组合，每类一次 Gaussian 消去。
- **聚类之外**，其消息、信念与 Bethe 自由能是单因子聚类
  `Mycelium.as_cluster(f)` 在自己通道上的（参数包成 `(factor = ps,)`）。
  到结果的消息 $\propto w_k \int f$；到连续通道是消除其他输入后精度
  $\Lambda_k = A_{t,k}^\top \bar Q_k^{-1} A_{t,k}$ 的 $K$ 个 Gaussian 的混
  合。自由能是聚类的：给定结果时 $b$ 为因子乘进入消息的
  $\mathbb E_b[-\log f] - H(b)$ 闭式。

## 3. 它做不到什么

- **平坦输入**自 2026-11-04 起在漫射极限中被积分掉（`cluster.md` 的
  "Flat directions"），条件是每个 regime 留下同样多的平坦方向；否则消息
  被拒绝。混合输入被塌缩到其矩。
- **带多个精度的非正常消息**被发送（自 2026-11-04；之前被拒绝）：每个非
  正常分量是其权乘的非归一化指数，Mycelium 的乘积就这样读它，所以不同精
  度的分量被一致加权（`test/cluster_flat.jl`）。
- **无平均场、混合展开或 EP 规则**，无盘上的块算术：一行 regime 因子
  （或持有它们的聚类节点）经绑定的单因子聚类批处理（向量
  `RegimeFactor` 的 `factor_messages`、`factor_beliefs`、
  `belief_free_energies`、`local_free_energies`；`cluster.md` 的
  "Per-outcome coefficients and noise"），共享逐类的分解但仍把每个副本的消
  息建为信念、不是块。
- **无博弈接口**（`assemble`、`invert`）：只有 Mycelium 因子方法。

## 4. 由谁检查

`test/regime.jl`：

- 一个聚类中的因子分析混合（$x \sim \mathcal N(0, I)$、三个不同 $W_k$、
  $\mu_k$、$Q_k$ 的 regime）：$F = -\log p(z)$ 相对到 $10^{-12}$、
  regime 后验与各 regime 的 $x$ 后验均值和协方差到 $10^{-12}$；
- $A$、$b$、$\log w$ 与 $L$ 中的自由能梯度对照 $-\log p(z)$ 的中心差分、到
  $10^{-6}$，ForwardDiff 与 Zygote；
- 聚类之外：带分量协方差的 Gaussian 混合（自由能、到 $k$ 的消息、$b$ 的
  梯度对照闭式）、到连续通道的消息（各分量的 $\Lambda_k$、$\eta_k$ 与权对
  照闭式）、不同精度非正常分量的拒绝、以及带逐 regime 噪声的到 $z$ 的消
  息；
- 四个点的盘上：批路径、$F = -\sum_i \log p(z_i)$、$b$ 的梯度。

`test/regime_plate.jl`：随机实例上批对逐副本的消息、信念、能量与梯度；带
盘的聚类因子分析混合对照闭式；无聚类的带盘回归混合对照无盘图、含 EM
（`cluster.md` 给容差）。

`examples/regime_lines.jl`（`regime_lines.md`）：E1 的交叉线、每线一个噪
声水平、300 个点，图上自由能梯度拟合，在 $-\log p$ 中到 EM 的最大似然
$2 \cdot 10^{-8}$；一个共享噪声水平差 53.5。

## 5. 困难

1. **一个做不出的自由能检查。**第一个测试把 $x$ 的先验放在聚类外、把图的
   Bethe 自由能与 $-\log p(z)$ 比较。聚类到 $x$ 的消息是混合，而 Mycelium
   对混合变量信念没有熵（`switching.md` §5），所以图在那里没有自由能。改
   为直接测试消息。
2. **Zygote 与生成器。**协方差先由 splat 进 `cat` 的生成器构建，Zygote 没
   有其伴随；`map` 可行。
3. **一个歧义的 `noise`。**实数向量是对角的（同其他因子），所以逐 regime
   噪声是矩阵向量或 $m \times m \times K$ 数组，不是标量向量。

## 元素类型

计算跟随它所读的参数、噪声、进入消息与数据的 Julia 提升；不转换数据与参数
以强求结果类型。常数与数值超参数在使用处转换。

输出系数在给精确时（`I`）精确存储、使用处取参数的浮点类型（P34：
`constraint.md` 的 "The fixed output coefficient"），所以
`learn_noise = true` 时默认的 `noise = 0.1` 不再加宽 Float32 因子。噪声张
量跟随其 regime 协方差的提升，初始噪声坐标/对数权用噪声类型。下三角掩码是
布尔。消息与能量委托给 Mycelium 聚类推断，其自 P32 起保留其形式与消息的元
素类型。初始系数/偏置回调继续决定自己的输出类型。

检查：`lib/Lenticulum.jl/test/p31_element_type.jl`。本实现不主张覆盖每一
种混合精度、导数或设备配置。

## 元素类型（Q4）

固定的 regime 协方差在建聚类形式前转换到参数树的类型。聚类在提升该形式时
用进入信念。全部连续通道隐的 BigFloat 情形仍需 Mycelium 的漫射聚类特征分
解，如 `test/eltypes.jl` 所记。

## 设备数组（Q7）

Adapt 移动逐结果协方差与任何固定系数。Regime 消息与局部自由能用 Mycelium
的连续设备缓冲与漫射宿主谱辅助器。

## LP-094 part 2（2026-11-27，Q19 评审的元素类型）

**发现 5 与 6。**regime 因子与约束因子共享 `_logweights` 与
`_coeffs`/`_fixed_at`：`cluster_form` 现在把 `regime_covariances(f, ps)`
传给 `_logweights`（整数的 `logw` 不再加宽），`_fixed_output` 跟随新的
`_fixed_at(C, f, ps)` 签名，所以带声明 `output` 的整数参数集取存储噪声的
浮点类型而非 Float64。测试：`lib/Lenticulum.jl/test/lp094.jl`，发现 5 与
6。

## Q20 设备构造器

直接构造器在其数值输入的设备上打包逐 regime 协方差。写各切片之前验证每个
协方差。

LP-114 LT-M16 用协方差的元素类型做默认系数与偏置的抽取、保留自定义初始化
器的类型。Cholesky 初始化用宿主协方差切片，所以学得噪声坐标与因子其他默认
参数数组有同样的宿主存储——即便存的协方差在设备上。
