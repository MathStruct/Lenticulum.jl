#implementation

> `SplitFactor(whole, pieces; dim)`（`split.jl`）：通道 $z$ 与其片段
> $x_k = z[I_k]$，精确施加。拼接、拆分、置换与坐标选择在一个因子里，带
> [[extended_gaussian|扩展 Gaussian]] 消息与 `RelayFactor` 的自由能。
> Backlog 行 U2。

> 来源：Stein & Samuelson, *A Category for unifying Gaussian Probability and Nondeterminism*, CALCO 2023（信念代数）。代码：`split.jl`、`lib/LenticulumCore.jl/src/extended_gaussian.jl`（`preimage`、`marginalise`）、`lib/Mycelium.jl/src/gaussian.jl`（`combine`、`variable_entropy`）；测试：`test/split.jl`。
>
> 文献：[[Bibliography#^stein2023gaussian|Stein & Samuelson 2023]]
>
> 理论（CT-ML wiki）：[Gaussian Relations](https://mathstruct.org/CategoryTheory-ML-Wiki/Gaussian-Relations)

## 理论

因子是 $f(z, x_1, \dots, x_K) = \prod_k \delta(x_k - S_k z)$、$S_k$ 是索引
集 $I_k \subseteq \{1, \dots, d\}$ 的选择矩阵（$S_k z = z[I_k]$）。每片是
$z$ 的函数，所以每条和积消息都是对 $z$ 的操作：

$$
\mu_{f \to z}(z) = \prod_k \mu_{k \to f}(S_k z), \qquad
\mu_{f \to x_k}(x_k) = \int \mu_{z \to f}(z) \prod_{j \ne k} \mu_{j \to f}(S_j z)\; \delta(x_k - S_k z)\, dz .
$$

第一个是**原像** $z \mapsto \mu_j(S_j z)$（$I_j$ 外平）的乘积；第二个是
$\mu_{z\to f}$ 乘其他片原像后在 $I_k$ 上的边际。原像、乘积（`combine`）与
边际对扩展 Gaussian 精确，所以消息对点、Gaussian、扩展 Gaussian 与无信息
精确（非正常 Gaussian 到其是扩展 Gaussian 的程度；见下面的限制）。这些都不
需要 $I_k$ 互斥或覆盖 $\{1, \dots, d\}$：重叠的片在 $z$ 上的乘积中相遇
（对共享坐标不一致的两个点是矛盾、`ArgumentError`），未覆盖的坐标在
$\mu_{f\to z}$ 中平。

## 自由能

因子是线性关系 $G\,(z, x) = 0$、$G = [S\;\; -I]$（$S$ 是堆叠的 $S_k$、
$m$ 行），其 Bethe 项是 `HardConstraintFactor` 对该关系的：噪声趋零时带噪
关系项的极限，

$$
F_f \;=\; \tfrac12 \log\det\bigl(\tilde G \tilde G^\top\bigr) \;-\; H_R(b_f),
$$

$\tilde G$ 是输入留自由的坐标上的关系（点与硬方向被替换掉）、$H_R$ 是相对
解集 $R$ 上 Lebesgue 测度的因子信念熵（`hard_constraint.md` 的 "Free
energy"）。

**输入中无硬方向时**这是 $-H(q)$、$q$ 是 $z$ 上归一化的乘积
$\mu_{z\to f}(z)\prod_k \mu_{k\to f}(S_k z)$：`RelayFactor` 的项
（LP-019）。$R$ 是 $z \mapsto (z, Sz)$ 的像、其 Jacobian $J$ 有
$J^\top J = I + S^\top S = \operatorname{diag}(1 + c_i)$、$c_i$ 是持有坐
标 $i$ 的片数；所以
$H_R = H(q) + \tfrac12 \sum_i \log(1 + c_i)$。而 $GG^\top = I + SS^\top$
有同一行列式（Sylvester：
$\det(I_m + SS^\top) = \det(I_d + S^\top S)$），两个半对数行列式相消——
对任意重叠与未覆盖坐标。代码此时走这条路、从协方差形式的 $q$ 出发。

**有硬方向时**（一个点、或带硬方向的扩展 Gaussian）相消可以失败：斜于坐标
的硬方向、在坐标被不同片数持有的 $z$ 中，留下 $-H(q)$ 没有的 Jacobian。评
审找到一个（LP-069，发现 8）：线 $z = (T, T)$ 上的先验、$x = z_1$ 钳在
0，$-H(q)$ 给 $-\log Z + \log\sqrt2$。代码然后以 $A_z = S$、
$A_{x_k} = -I$（各行）、$c = 0$ 调 `HardConstraintFactor` 的
`local_free_energy`。两个输入固定同一方向（共享坐标上的两个点、或一片上
的点与 $z$ 在那里的硬方向）时该项无穷、抛出：证据有 $\delta(0)$。某方向平
的因子信念非正常、也抛出。分级是 `HardConstraintFactor` 的（`fit`、
`complexity`、`negentropy`）；第一条路上 `complexity` 为 0。

## 实现

`_split_on_whole` 把每个参与的输入转换成扩展 Gaussian（`_as_extended`、
像 `HardConstraintFactor` 那样把混合塌缩到其矩），用那些输入提升后的浮点
类型（无信息时 `Float64`，P30；被排除的输入不算数）。无信息的片被跳
过。剩下的片索引集两两不交时，其消息在协方差形式中按块对角拼接、未覆盖
坐标给平块、经 `pushforward` 置换到位。这不做乘法、所以不损失精度。重叠
的片经 `preimage(e, S_k)` 拉回、用 `combine` 相乘。$z$ 自己的输入（除非
它是目标）然后乘进来。一片的消息是乘积在 $I_k$ 上的边际。

那个边际（`_split_marginal`）的硬方向相对 $q$ 判、不相对自身。仅
`marginalise` 用边际自己的尺度，而只被观测固定的坐标达到的片其协方差是纯
舍入——$q$ 尺度 1 时约 $10^{-31}$。相对容差把那当方差（oracle 测试遇到
它，`test/split.jl` 的树 6）。舍入是二阶的（$q$ 的自由方向偏离
$\varepsilon$ 的基在其硬坐标上留 $\varepsilon^2$），所以边际中低于 $q$
容差平方除以其尺度的特征值只对值置零。第一版在 $q$ 的容差本身截断、也把
对 1 的真实方差 $10^{-16}$ 删了（LP-069，发现 2）。边际沿其硬与平坦方向为
零，所以只数那之外的小特征值；把硬的也算上会切掉每个带平坦方向的边际并丢
其 ForwardDiff 切量（LP-113，LT-H4）。保留部分是边际自己 $\Sigma$ 的
$V V^\top \Sigma V V^\top$（$V$ 是保留的特征向量、对值），所以保留子空间内
的切量通过（`test/lp113.jl`）；旋转子空间本身的切量在发生截断处被丢（$V$
固定；Q31 的评审在 $10^{-20}$ 尺度显示它）。

测试发现因子之外的一个缺陷：`LenticulumCore.pushforward` 曾把默认整数偏移
做成 `Float64` 向量，所以 `Float32` 信念的 `marginalise` 返回
`Float64`。`pushforward` 与 `preimage` 的整数偏移现在取信念与映射提升后的
浮点类型（P30；LenticulumCore `test/extended_gaussian.jl` 的回归测试）。

因子无参数、不可学习、声明 `exact_messages`（P13）与
`coupling_precision(f, ps) === :hard`（I25）。每个构造器检查其参数。

## 它做不到什么

- **代价。**每条消息走 $d$ 维扩展 Gaussian 操作（基于特征分解与 SVD 的归
  一化），不只用均值与协方差的索引算术。该行的动机是选择矩阵的
  `HardConstraintFactor` 会更贵。两者都未测。
- **盘子。**没有批 `factor_messages` 方法：盘子扫掠逐副本调
  `factor_message`（Mycelium 默认）。
- **平均场。**没有 `mean_field_message`；`MeanField` 节点上的
  `SplitFactor` 抛 Mycelium 的默认错误。
- **导数。**未在 ForwardDiff 下测试。Zygote 不可微：消息路径有改动
  （`combine` 折叠、`marginalise` 的选择矩阵）、评审者的探针在拉回中失败
  （LP-069，发现 12）。`_split_marginal` 截舍入特征值处切量被丢；穿过边
  际的 ForwardDiff 只在函数级测试（`test/lp113.jl`，LT-H4）。
- **`RelayFactor` 等价**对正常、非混合输入成立。`RelayFactor` 原样传递混
  合而本因子塌缩它；每个输入都无信息时 `RelayFactor` 给 0、本因子抛出
  （非正常因子信念）。
- **扩展 Gaussian core 的限制**，经本因子遇到、未改（LP-069）：
  - 矛盾点以相对均值尺度的容差检测，所以 $10^{10}$ 坐标旁的 1 的分歧当作
    一致通过（发现 1）。
  - 不是扩展 Gaussian 的非正常 Gaussian 位（零精度非零信息的线性势、或负
    精度）在转换中丢信息或被拒绝（发现 4）。
  - `Float32` 扩展 Gaussian 把低于最大者的
    $32\,\varepsilon_{32} \approx 3.8\cdot10^{-6}$ 的方差取为硬方向：方差
    1 与 $10^6$ 的两片给到 $z$ 的消息对、但其熵、因而 $F$、丢掉单位方向
    （`test/split.jl` 的 `@test_broken`）。
- **非 Gaussian 输入。**类别与其他非 Gaussian 信念在转换成扩展 Gaussian
  时被拒绝。

## 设备数组（Q7）

选择索引留在宿主。选择算子与平消息跟随输入或目标腔。边际协方差的秩截断用
core 的宿主谱辅助器。

LP-114 LT-M15 从参与的信念存储选 split 的工作类型。实际的转换与验证发生在
形成 split 乘积时。省略的通道与缺席或平凡的消息仍不参与选型。
