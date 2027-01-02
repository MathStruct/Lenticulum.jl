#implementation

> `SplitFactor(whole, pieces; dim)`（`split.jl`）：通道 $z$ 与其片段
> $x_k = z[I_k]$，精确施加。拼接、拆分、置换与坐标选择在一个因子里，带
> [[extended_gaussian|扩展 Gaussian]] 消息与 `RelayFactor` 的自由能。
> 待办清单中的 U2 行。

> 来源：Stein & Samuelson, *A Category for unifying Gaussian Probability and Nondeterminism*, CALCO 2023（信念代数）。代码：`split.jl`、`lib/LenticulumCore.jl/src/extended_gaussian.jl`（`preimage`、`marginalise`）、`lib/Mycelium.jl/src/gaussian.jl`（`combine`、`variable_entropy`）；测试：`test/split.jl`。
>
> 文献：[[Bibliography#^stein2023gaussian|Stein & Samuelson 2023]]
>
> 理论（CT-ML wiki）：[Gaussian Relations](https://mathstruct.org/CategoryTheory-ML-Wiki/Gaussian-Relations)

## 理论

因子是 $f(z, x_1, \dots, x_K) = \prod_k \delta(x_k - S_k z)$、$S_k$ 是索引集 $I_k \subseteq \{1, \dots, d\}$ 的选择矩阵（$S_k z = z[I_k]$）。每个片段都是
$z$ 的函数，所以每条和积消息都是对 $z$ 的操作：

$$
\mu_{f \to z}(z) = \prod_k \mu_{k \to f}(S_k z), \qquad
\mu_{f \to x_k}(x_k) = \int \mu_{z \to f}(z) \prod_{j \ne k} \mu_{j \to f}(S_j z)\; \delta(x_k - S_k z)\, dz .
$$

第一个是**原像** $z \mapsto \mu_j(S_j z)$（$I_j$ 外平）的乘积；第二个是
$\mu_{z\to f}$ 乘其他片原像后在 $I_k$ 上的边际。原像、乘积（`combine`）与边际对扩展 Gaussian 精确，因此，对于点、Gaussian、扩展 Gaussian 和无信息输入，消息都是精确的（非正常 Gaussian 仅在其本身属于扩展 Gaussian 的范围内适用；见下面的限制）。上述结论都不要求 $I_k$ 互斥或覆盖 $\{1, \dots, d\}$：重叠片段会在 $z$ 上的乘积中相互作用（共享坐标上不一致的两个点会构成矛盾，并抛出 `ArgumentError`），未覆盖坐标对应的方向在
$\mu_{f\to z}$ 中平。

## 自由能

因子是线性关系 $G\,(z, x) = 0$、$G = [S\;\; -I]$（$S$ 是堆叠的 $S_k$、
$m$ 行），其 Bethe 项与 `HardConstraintFactor` 对该关系的定义相同，即噪声趋零时带噪关系项的极限，

$$
F_f \;=\; \tfrac12 \log\det\bigl(\tilde G \tilde G^\top\bigr) \;-\; H_R(b_f),
$$

$\tilde G$ 是输入保持自由的坐标上的关系（点和硬方向已被消去）、$H_R$ 是相对解集 $R$ 上 Lebesgue 测度的因子信念熵（`hard_constraint.md` 的 "Free
energy"）。

**输入中无硬方向时**这是 $-H(q)$、$q$ 是 $z$ 上归一化的乘积
$\mu_{z\to f}(z)\prod_k \mu_{k\to f}(S_k z)$：`RelayFactor` 的项（LP-019）。$R$ 是 $z \mapsto (z, Sz)$ 的像、其 Jacobian $J$ 有
$J^\top J = I + S^\top S = \operatorname{diag}(1 + c_i)$、$c_i$ 是持有坐标 $i$ 的片数；所以
$H_R = H(q) + \tfrac12 \sum_i \log(1 + c_i)$。而 $GG^\top = I + SS^\top$
有同一行列式（Sylvester：
$\det(I_m + SS^\top) = \det(I_d + S^\top S)$），两个半对数行列式相消——对任意重叠与未覆盖坐标。代码此时走这条路，从协方差形式的 $q$ 出发。

**有硬方向时**（一个点、或带硬方向的扩展 Gaussian）相消可能失败：当硬方向斜于坐标，且 $z$ 的各坐标被不同数量的片段持有时，会留下 $-H(q)$ 没有的 Jacobian。评审找到了一个反例（LP-069，发现 8）：线 $z = (T, T)$ 上的先验，且 $x = z_1$ 钳在
0，$-H(q)$ 给 $-\log Z + \log\sqrt2$。代码然后以 $A_z = S$、
$A_{x_k} = -I$（各行）、$c = 0$ 调 `HardConstraintFactor` 的
`local_free_energy`。两个输入固定同一方向（共享坐标上的两个点，或一片上的点与 $z$ 在那里的硬方向）时该项为无穷，并抛出异常：证据中出现 $\delta(0)$。在某个方向上为平坦的因子信念是非正常的，也会抛出异常。分级沿用 `HardConstraintFactor` 的定义（`fit`、
`complexity`、`negentropy`）；在第一条路径上，`complexity` 为 0。

## 实现

`_split_on_whole` 把每个参与的输入转换为扩展 Gaussian（`_as_extended`、像 `HardConstraintFactor` 那样把混合塌缩到其矩），使用这些输入提升后的浮点类型（无信息时 `Float64`，P30；被排除的输入不参与类型提升）。不含信息的片段会被跳过。当剩余片段的索引集两两不交时，其消息在协方差形式下按块对角拼接，未覆盖坐标使用平块，再经 `pushforward` 置换到位。这里不做乘法，因此不会损失精度。重叠片段经 `preimage(e, S_k)` 拉回，再用 `combine` 相乘。$z$ 自身的输入（除非它是目标）随后也乘入。每个片段的消息都是该乘积在 $I_k$ 上的边际。

该边际（`_split_marginal`）的硬方向是相对于 $q$ 判定的，而不是相对于它自身。只有
`marginalise` 使用边际自身的尺度；而仅通过观测固定的坐标到达的片段，其协方差纯粹来自舍入——在 $q$ 的尺度为 1 时约为 $10^{-31}$。相对容差会将其当作方差处理（oracle 测试遇到过这个问题，见 `test/split.jl` 的树 6）。舍入误差是二阶的（$q$ 的自由方向偏离
$\varepsilon$ 的基在其硬坐标上留 $\varepsilon^2$），因此，只对值将边际中低于 $q$
容差平方除以其尺度的特征值置零。第一版直接按 $q$ 的容差本身截断，还删去了相对于 1 的真实方差 $10^{-16}$（LP-069，发现 2）。边际沿其硬方向和平坦方向都为零，因此只裁剪这两种方向之外的小特征值；如果也把硬方向计入，会裁掉每个带平坦方向的边际，并丢失其 ForwardDiff 切量（LP-113，LT-H4）。保留部分是边际自己 $\Sigma$ 的
$V V^\top \Sigma V V^\top$（$V$ 是保留的特征向量，且只对值进行上述操作），因此保留子空间内的切量能够通过（`test/lp113.jl`）；而旋转子空间本身的切量会在发生截断的位置丢失（$V$
固定；Q31 的评审在 $10^{-20}$ 尺度显示它）。

测试发现因子之外的一个缺陷：`LenticulumCore.pushforward` 曾把默认整数偏移做成 `Float64` 向量，所以 `Float32` 信念的 `marginalise` 返回
`Float64`。`pushforward` 与 `preimage` 的整数偏移现在采用信念与映射提升后的浮点类型（P30；LenticulumCore `test/extended_gaussian.jl` 的回归测试）。

因子没有参数，不可学习，并声明 `exact_messages`（P13）与
`coupling_precision(f, ps) === :hard`（I25）。每个构造器都会检查传入参数。

## 它做不到什么

- **代价。**每条消息都要经过 $d$ 维扩展 Gaussian 操作（基于特征分解与 SVD 的归一化），而不是只对均值与协方差做索引算术。该条目的动机是认为带选择矩阵的
  `HardConstraintFactor` 会更昂贵。两者都未测量。
- **盘子。**没有批 `factor_messages` 方法：盘子扫掠会逐副本调用
  `factor_message`（Mycelium 默认）。
- **平均场。**没有 `mean_field_message`；`MeanField` 节点上的
  `SplitFactor` 会抛出 Mycelium 的默认错误。
- **导数。**未在 ForwardDiff 下测试。使用 Zygote 时不可微：消息路径会发生改动（`combine` 折叠、`marginalise` 的选择矩阵），而且评审者的探针在拉回中失败（LP-069，发现 12）。在 `_split_marginal` 截断舍入特征值的位置，切量会丢失；穿过边际的 ForwardDiff 只做了函数级测试（`test/lp113.jl`，LT-H4）。
- **`RelayFactor` 等价**对正常、非混合输入成立。`RelayFactor` 原样传递混合而本因子塌缩它；每个输入都无信息时 `RelayFactor` 返回 0，而本因子抛出（非正常因子信念）。
- **扩展 Gaussian 核心的限制**，即通过本因子遇到且未作修改的限制（LP-069）：
  - 矛盾点按相对于均值尺度的容差检测，因此在 $10^{10}$ 坐标旁出现 1 的分歧会被当作一致而通过（发现 1）。
  - 不属于扩展 Gaussian 的非正常 Gaussian 位点（线性势的精度为零而信息非零，或精度为负）会在转换中丢失信息或被拒绝（发现 4）。
  - `Float32` 扩展 Gaussian 把低于最大者的
    $32\,\varepsilon_{32} \approx 3.8\cdot10^{-6}$ 的方差取为硬方向：方差
    1 与 $10^6$ 的两片给到 $z$ 的消息对、但其熵、因而 $F$、丢掉单位方向（`test/split.jl` 的 `@test_broken`）。
- **非 Gaussian 输入。**类别与其他非 Gaussian 信念在转换为扩展 Gaussian
  时被拒绝。

## 设备数组（Q7）

选择索引留在宿主。选择算子与平消息跟随输入或目标腔。边际协方差的秩截断使用
核心的宿主谱辅助器。

LP-114 LT-M15 从参与的信念存储选择拆分操作的工作类型。实际的转换与验证发生在形成拆分乘积时。省略的通道与缺席或平凡的消息仍不参与类型选择。
