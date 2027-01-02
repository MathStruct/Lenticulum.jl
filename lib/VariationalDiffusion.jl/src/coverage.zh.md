#implementation

> 推断永远给出答案，也包括模型从未见过数据的地方。`coverage` 说一个答案对数据有多典型，用三个得分对参考点转成 p 值：这是开放问题 T5 的一个标志，不是证书。

> 来源：代码：`coverage.jl`；Bates et al., *Testing for Outliers with Conformal p-values*, Ann. Statist. 2023（p 值）；Sun et al., *Out-of-Distribution Detection with Deep Nearest Neighbors*, ICML 2022（距离）；Graham et al., *Denoising Diffusion Models for Out-of-Distribution Detection*, CVPRW 2023（重建）；Liu et al., *Energy-based Out-of-distribution Detection*, NeurIPS 2020（能量）
>
> 文献：[[Bibliography#^bates2023conformal|Bates et al. 2023]] · [[Bibliography#^sun2022knn|Sun et al. 2022]] · [[Bibliography#^graham2023ddpmood|Graham et al. 2023]] · [[Bibliography#^liu2020energyood|Liu et al. 2020]]
>
> 理论：[[Open Problems in Implicit Diffusion Learning]]（T4、T5、I9）· [[Implicit Diffusion Learners]] · [[energy_network]]

## 1. 问题

远离训练数据的查询仍有根：网络会外推，`implicit_infer` 收敛到某个结果。求解器报告（残差、稳定性）无法把它与数据支持的根区分开。两种情形很重要：

- **查询**在关系之外（T4）：数据从未将任何补全与该钳制配对过，比如单位圆上的
  $x = 1.3$；
- **关系**在答案落点处未被支持（T5）：网络从未在那里训练，所以根是网络的猜测。

两者都把答案留在数据密度低的区域，这正是得分所测量的。

## 2. 三个得分

对答案 $z$，取小水平 $t$ 处 $K$ 个固定噪声抽取 $\xi_k$：

| 得分 | 定义 | 需要 |
|---|---|---|
| distance | 对数据 $x_j$ 取 $\min_j \lVert (z - x_j) / s\rVert$，逐坐标以 $s$ 缩放 | 数据 |
| reconstruction | $\tfrac1K\sum_k\lVert\hat x_0(\alpha_t z + \sigma_t\xi_k) - z\rVert^2$，Tweedie 的去噪器 | 任意预测器 |
| energy | $\tfrac1K\sum_k E(\alpha_t z + \sigma_t\xi_k, t)$，$E = -\log p_t$ | 能量网络、闭式混合或 KDE |

- **距离**不依赖模型：它直接查询数据。其代价是每次查询扫描一遍数据；高维下，原始距离会失去对比度，因此 `scale`（或之后，学得的嵌入）很重要。
- **重建**读取模型。在数据上，去噪器几乎不移动点；离开数据时，它把点拉向数据，因此平方位移很大。它是 ε 网络唯一基于模型的得分。
- **能量**是模型的密度（存在时）。它无法看到被密度平滑掉的特征（$t = 0.05$
  处环内部 $r = 0.8$ 有中等能量）。

构建参考时固定噪声抽取，并为每个查询复用（共同随机数），因此得分确定且可比。

## 3. 从得分到 p 值

得分没有天然阈值；其在分布内点上的分布提供了一个阈值。
`coverage_reference` 给 $N_c$ 个校准点打分，`coverage` 对每个得分 $s$ 返回

$$
p = \frac{1 + \#\{j : s_j \ge s\}}{1 + N_c},
$$

即 Bates et al. 的共形 p 值：若答案与校准点可交换，$p$ 服从均匀分布，且
$\Pr(p \le \alpha) \le \alpha$。合并的 `p` 是最小 p 值乘以得分数量（Bonferroni），对"任一得分非典型"的标志保持该保证。

校准点应当留出。若取自训练数据，拟合好的网络会将它们重建得过好，使每个答案都略显非典型；`coverage_reference` 至少会将每个点从其自身的最近邻搜索中排除。

**对答案该保证是近似的。**平滑关系的根不是数据分布的抽取：它坐在模式上，并略微偏离数据（T2）。对于密度得分，模式比抽取更典型，而这种偏差会在距离上把它们移动一点。在圆环上效应很小（§4）；通常应将 `p` 解读为排名，当 $p$ 到达下界 $1/(1 + N_c)$
时，表示"超过每个参考点"。

## 4. 验证

单位圆、48 分量、宽 0.05 的环（测试套件的 `RING`），2000 个数据点，500 个留出校准点，$t = 0.05$、$K = 8$：

| point | p (distance, reconstruction, energy) | combined p |
|---|---|---|
| 400 个新数据点 | $\alpha = 0.05$ 下被标志：5.3%、5.0%、4.3% | 4.3% |
| 原点 | 0.002, 0.002, 0.002 | 0.006 |
| $r = 1.3$ | 0.002, 0.002, 0.002 | 0.006 |
| $r = 0.8$（环内） | 0.002, 0.002, 0.24 | 0.006 |
| $x = 0.6$ 的答案：$z = (0.6, 0.772)$ | 0.86, 0.99, 0.16 | 0.49 |
| $x = 1.3$ 的答案：$z = (1.3, 0.011)$ | 0.002, 0.002, 0.002 | 0.006 |

查询 $x = 1.3$ 收敛（[[implicit]]：推断以脊附近的点作答），并被全部三个得分标记。噪声水平要紧：$t = 0.2$ 时，去噪器和密度被平滑到跨过环的空洞，原点通过两个基于模型的得分（只有距离标记它）；$t = 0.01$ 时，每个得分都标记 $r = 1.15$。应把
$t$ 选择得低于应视为"数据之外"的细节尺度。

由混合自身的 $-\log p_t$ 构建的能量网络将混合的能量得分复现到 1e-10，将重建得分复现到
1e-8；批量与非批量调用在 1e-12 内一致。

## 5. 用法

```julia
ref = coverage_reference(m, data, ps, st; calibration = heldout, t = 0.05)
sol, _ = implicit_infer(m, z₀, ρ, ps, st)
c = coverage(ref, sol)          # (distance, reconstruction, energy, p_distance, …, p)
c.p < 0.05 && @warn "answer outside the data" c
```

参考保存参数；训练后重建之。`coverage(ref, Z)` 给矩阵的列打分，比如
[[sampler|implicit_sample]] 的输出。

对分类答案，`coverage(ref, z; unassigned = a.unassigned)` 返回
`categorical_answer` 中位于类别码之间的质量，并在 `p < alpha`（默认 0.05）或至少一半答案未指派时将 `flagged` 设为真：位于两个码之间的根会被标记，而不是读作某个类别（[[implicit]] §10）。

## 6. 未做

- **只对自由坐标打分。**钳制是给定的，不是推断的；在给定钳制下对自由块打分可以区分"查询异常"（T4）与"答案异常"（T5）。当前得分将两者混合。
- **高维。**原始最近邻距离和像素空间重建在图像上的效果较差；嵌入（网络的特征）与多水平重建（Graham et al. 使用很多噪声水平）是已知的补救方法。尚未尝试；MNIST 是测试对象（[[MNIST in Both Directions]]）。
- **将覆盖用作信念。**因子可以在覆盖较低时加宽其消息，而不只是发出标志。

相关：[[implicit]]、[[energy_network]]、[[sampler]]、[[krylov]]

## 无校准点（LP-109，2026-11-29）

没有校准点时（`ncal = 0`、空 `data`、空 `calibration`），
`coverage_reference` 抛出 `ArgumentError`。Q25 之前它在那里意外抛出
`MethodError`：装箱的 `idx` 与 `C` 使空距离向量成为 `Vector{Any}`，而
`CoverageReference` 不接受。如果没有装箱，它本会返回空参考，但没有得分能与之比较。测试：`test/runtests.jl` 的覆盖测试集。

校准点和查询点会为模型得分转换到参考类型。最近邻查找会检查查询维度，并在需要留出一个点时要求至少两个存储点。
