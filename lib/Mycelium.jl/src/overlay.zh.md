#implementation

> `OverlayFactor`：同一变量上的几个不同因子、各带自己的参数、作为
> 一个节点。非归一时是它们的乘积、等于成员的聚类节点。带
> `normalise = (:y, …)` 时、对成员开关的每个联合结果、该乘积作为 `y`
> 的密度归一：Gaussian 专家的乘积、带开关时是专家混合。数据上学的
> 关系那时不会塌缩。

> 来源：本仓库原创（[[RQ-008 Overlays, Mixtures and Tropical Limits]]、Feature Backlog 的 "mirrored factors"）。代码：`overlay.jl`；测试：Lenticulum `test/overlay.jl`

## 1. 它是什么

`OverlayFactor(:a => f₁, :b => f₂, …)` 持有由 `cluster_form` 陈述的成
员。其通道是它们通道的并；带同名通道的成员共享该变量、包括 switch 通
道。其参数是以成员名为键的 `NamedTuple`、每个成员带自己的。

**非归一**时能量是 $\sum_i E_i$。以聚类形式的话、overlay 是一个形式：
- 成员的残差堆叠；
- 它们的噪声形成块对角 $Q$；
- 其结果是全部成员 switch 通道的联合结果、按其顺序列主序；
- 其对数权是成员对该联合结果的和。

任何成员的系数或噪声依赖其结果时、overlay 的也依赖。

在通道 $y$ 中**归一**、对每个联合结果 $k$：

$$
f(y, x, k) = w_k\, \mathcal N\bigl(y;\ P_k^{-1} A_y^\top Q^{-1}(C_k - A_x x),\ P_k^{-1}\bigr), \qquad P_k = A_y^\top Q^{-1} A_y,
$$

$A$、$C$、$Q$ 是堆叠形式、$w_k$ 是成员权的乘积。它是
$\prod_i f_i / \int \prod_i f_i\, dy$ 逐结果：求和能量的 $y$ 二次项、配
方。所以不涉及 $y$ 的成员相消。$P_k$ 必须可逆（成员须确定 $y$）、否则
该形式拒绝。系数与噪声的公共缩放使 $P_k^{-1}$ 与均值不变。

**聚类外**其消息与自由能是单因子聚类的（`as_cluster`）。**聚类内**它
是其聚类形式。

## 2. 归一化因子与 LP-022

每个系数都学的约束因子在数据上塌缩（A = 0）。在其数据通道归一时它是那里
的条件密度：归一化的关系是
$\mathcal N(y;\ -A_y^{-1}(A_x x - c),\ A_y^{-1} Q A_y^{-\top})$、所以其系
数与尺度是条件均值与方差。`learns_unnormalised` 对归一 overlay 为
false、所以不报警。`test/overlay.jl` 用
$y = 2x + 0.5 + 0.3\varepsilon$ 的 100 个点上全学的
`LinearConstraintFactor` 检查：
- $A = 0$ 被拒绝（奇异 $P$）；
- 最大似然点处（最小二乘、其残差方差）自由能等于
  $-\sum_i \log \mathcal N(y_i;\ a x_i + c, v)$ 到 $10^{-10}$；
- 它在该处比在扰动参数处低；
- 梯度在该处消失。

## 3. 逐结果归一

带开关时归一化按联合结果：
$\sum_k w_k\, p_k(y \mid x)$、权不依赖 $x$ 的专家混合。整个乘积的精确归
一化、$\prod_i f_i / \sum_k w_k Z_k(x)$、用 $x$ 门控结果。那是另一个模
型、由于除以和而不是聚类形式。无开关时两者一致。

## 4. 检查方式

`test/overlay.jl`：
- **非归一 overlay**：一个线性约束与一个开关、等于相同成员作单独节点的
  聚类节点（自由能与结果后验到 $10^{-12}$）。其到聚类外的结果的消息匹
  配闭式。
- **归一：**
  - 两个线性专家给出精度加权的 Gaussian；
  - 一个线性专家与一个开关给出专家混合
    $\sum_k w_k \mathcal N(y; m_k, 1/P)$；
  - overlay 中 $x$ 上的先验相消；
  - 全部到 $10^{-12}$。
- §2 的 **LP-022 案例**。

## 5. 它做不到什么

- **没有 `cluster_form` 的成员**（非线性能量、凸 $\varphi$）不支持。
  它们需要 Laplace 或 EP 消息（RQ-008、leads）。
- **overlay 无闭式 M 步**（`m_step`）；EM 保留其参数、梯度学它们。
- 带开关时**只逐结果归一**（§3）。
- **盘子上的批处理**不超过其聚类形式作为聚类节点得到的。

## 设备数组（Q7）

Adapt 遍历成员因子。Overlay 结构留在宿主。

Overlay 堆叠为空行、缺失系数、对数权与条件归一中用的恒等提升成员形式的
工作类型。
