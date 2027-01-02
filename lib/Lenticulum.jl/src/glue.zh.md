#implementation

> `SumFactor(total, terms, dim; weights)` 与 `FunctionFactor(g, nin => nout)`
> （`glue.jl`）：精确关系 $y = \sum_i w_i x_i$ 与 $y = g(x)$，无噪声、无参数。两者都是调用时构建的
> [[hard_constraint|`HardConstraintFactor`]]。Backlog 行 U5。

> 来源：Bell & Cathey, *The Iterated Kalman Filter Update as a Gauss–Newton Method*, IEEE Trans. Automatic Control 38(2), 1993（迭代线性化）。代码：`glue.jl`、`hard_constraint.jl`、`nonlinear.jl`；测试：`test/glue.jl`。
>
> 文献：[[Bibliography#^bell1993iekf|Bell & Cathey 1993]]

## 哪个关系用哪个因子

| 关系 | 因子 |
|---|---|
| $y = \sum_i w_i x_i$：和、差、平均（`weights = :mean`） | `SumFactor` |
| 给定函数的 $y = g(x)$ | `FunctionFactor`；带噪声用 [[nonlinear\|`NonlinearFactor`]] |
| 置换、选择、拼接 | [[split\|`SplitFactor`]] |
| 重整 | 无：变量是向量，而 `vec` 不移动其元素 |
| 带对数 Jacobian 的 $z = (x - b)\oslash s$ | [[scale_shift\|`ScaleShiftFactor`]] |
| 带矩阵的 $\sum_i A_i x_i = c$ | `HardConstraintFactor` |
| 常量 | `DataFactor`、`InputFactor`（外来的值），或存储上的 `pin!` |

## 消息与自由能

`SumFactor` 是关系 $y - \sum_i w_i x_i = 0$。其消息与 Bethe 项是
`HardConstraintFactor` 的，对点、Gaussian 与扩展 Gaussian 精确。

`FunctionFactor` 在点 $\bar x$ 附近把 $g$ 换成 $Ax + b$，并使用关系 $y - Ax = b$。线性化点取进入的 $x$ 信念的均值（用于到 $y$ 的消息和自由能）；到 $x$ 的消息则取腔的均值，没有腔时取 `x0`。因此，在 $x\sim\mathcal N(m,S)$ 下，$y$ 密度的归一化因子与
$\mathcal N(g(m), ASA^\top)$ 的相同，其 Jacobian $A$ 取在 $m$ 处，而不是
$g(x) = y$ 的解处。

使用 `Linearization(iterations = k)` 时，到 $x$ 的消息被线性化 $k$ 次，每次都在前一次的后验均值处。对于点 $y$ 和可逆的 $g$，这就是求解 $g(x) = y$ 的 Newton 法。方程少于未知量时，它是在腔下求集合 $\{x : g(x) = y\}$ 中最可能点的 Gauss–Newton 法。没有腔时，下一个点取线性化解集中离上一个点最近的点。

## 限制

- 迭代不必收敛。半径 2 的圆（一个方程、两个未知量）上，六个随机起点中三个在 60 步后仍未收敛；起点到圆的距离小于 0.4 时，六个全部收敛。
- 落在 $g$ 的线性模型像之外的 $y$ 会导致精确关系矛盾，因此抛出异常。
- 拒绝 `Unscented()`：其线性模型带误差协方差，这相当于噪声。
- 无批式盘子核：盘子的每个副本单独计算。
- 无平均场消息。

## 检查

`test/glue.jl`：十二棵含一到三项的随机树与稠密联合 Gaussian、边际和证据对照；十二个仿射 $g$ 也同样对照；极坐标反向计算到 $10^{-9}$；以及 `NonlinearFactor` 在噪声
$10^{-9}$ 时的极限、消息与自由能；$e^x = y$ 的 Newton 步骤逐项写出。可检测出四个突变体。元素类型与 JLArrays 由其他因子的夹具覆盖。
