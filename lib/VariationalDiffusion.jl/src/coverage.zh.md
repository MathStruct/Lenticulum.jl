#implementation

> 推断永远给出答案，也包括模型从未见过数据的地方。`coverage` 说一个答案对
> 数据有多典型，用三个得分对参考点转成 p 值：这是开放问题 T5 的一个标志，
> 不是证书。

> 来源：代码：`coverage.jl`；Bates et al., *Testing for Outliers with Conformal p-values*, Ann. Statist. 2023（p 值）；Sun et al., *Out-of-Distribution Detection with Deep Nearest Neighbors*, ICML 2022（距离）；Graham et al., *Denoising Diffusion Models for Out-of-Distribution Detection*, CVPRW 2023（重建）；Liu et al., *Energy-based Out-of-distribution Detection*, NeurIPS 2020（能量）
>
> 文献：[[Bibliography#^bates2023conformal|Bates et al. 2023]] · [[Bibliography#^sun2022knn|Sun et al. 2022]] · [[Bibliography#^graham2023ddpmood|Graham et al. 2023]] · [[Bibliography#^liu2020energyood|Liu et al. 2020]]
>
> 理论：[[Open Problems in Implicit Diffusion Learning]]（T4、T5、I9）· [[Implicit Diffusion Learners]] · [[energy_network]]

## 1. 问题

远离训练数据的查询仍有根：网络外推，`implicit_infer` 收敛到某个东西。求解
器报告（残差、稳定性）中没有东西把它与数据支持的根区分开。两种情形要紧：

- **查询**在关系之外（T4）：数据从未与任何补全配过的钳制，比如单位圆上的
  $x = 1.3$；
- **关系**在答案落点处未被支持（T5）：网络从未在那里训练，所以根是网络的
  猜测。

两者都把答案留在数据密度低的区域，这正是得分所测量的。

## 2. 三个得分

对答案 $z$，取小水平 $t$ 处 $K$ 个固定噪声抽取 $\xi_k$：

| score | definition | needs |
|---|---|---|
| distance | 对数据 $x_j$ 取 $\min_j \lVert (z - x_j) / s\rVert$，逐坐标以 $s$ 缩放 | 数据 |
| reconstruction | $\tfrac1K\sum_k\lVert\hat x_0(\alpha_t z + \sigma_t\xi_k) - z\rVert^2$，Tweedie 的去噪器 | 任意预测器 |
| energy | $\tfrac1K\sum_k E(\alpha_t z + \sigma_t\xi_k, t)$，$E = -\log p_t$ | 能量网络、闭式混合或 KDE |

- **距离**不依赖模型：它直接问数据。其代价是每查询扫一遍数据，且高维下
  朴素距离失去对比度，所以 `scale`（或之后，学得的嵌入）要紧。
- **重建**读模型。数据上去噪器几乎不动点；离开数据，它把点拉向数据，平方
  位移就大。它是 ε 网络唯一的基于模型的得分。
- **能量**是模型的密度（存在时）。它看不见密度平滑掉的东西（$t = 0.05$
  处环内部 $r = 0.8$ 有中等能量）。

参考建立时固定噪声抽取、对每个查询复用（共同随机数），所以得分确定且可比。

## 3. 从得分到 p 值

得分没有天然阈值；其在分布内点上的分布提供一个。
`coverage_reference` 给 $N_c$ 个校准点打分，`coverage` 对每个得分 $s$ 返回

$$
p = \frac{1 + \#\{j : s_j \ge s\}}{1 + N_c},
$$

即 Bates et al. 的 conformal p 值：若答案与校准点可交换，$p$ 均匀且
$\Pr(p \le \alpha) \le \alpha$。合并的 `p` 是最小 p 值乘得分数
（Bonferroni），对标志"任一得分非典型"保持该保证。

校准点应当留出。取自训练数据时，拟合好的网络把它们重建得太好、每个答案都
略显非典型；`coverage_reference` 至少把每点从自己的最近邻搜索中排除。

**对答案该保证是近似的。**平滑关系的根不是数据分布的抽取：它坐在模式上、
略微偏离数据（T2）。对密度得分，模式比抽取更典型，偏差在距离上把它们移动一
点。在圆环上效应很小（§4）；一般把 `p` 读作排名，$p$ 到达下界 $1/(1 + N_c)$
意为"越过每个参考点"。

## 4. 验证

单位圆、48 分量、宽 0.05 的环（测试套件的 `RING`），2000 个数据点，500 个
留出校准点，$t = 0.05$、$K = 8$：

| point | p (distance, reconstruction, energy) | combined p |
|---|---|---|
| 400 个新数据点 | $\alpha = 0.05$ 下被标志：5.3%、5.0%、4.3% | 4.3% |
| 原点 | 0.002, 0.002, 0.002 | 0.006 |
| $r = 1.3$ | 0.002, 0.002, 0.002 | 0.006 |
| $r = 0.8$（环内） | 0.002, 0.002, 0.24 | 0.006 |
| $x = 0.6$ 的答案：$z = (0.6, 0.772)$ | 0.86, 0.99, 0.16 | 0.49 |
| $x = 1.3$ 的答案：$z = (1.3, 0.011)$ | 0.002, 0.002, 0.002 | 0.006 |

查询 $x = 1.3$ 收敛（[[implicit]]：推断以脊附近的点作答）并被全部三个得分标
志。噪声水平要紧：$t = 0.2$ 时去噪器与密度被平滑越过环的洞，原点通过两个
模型得分（只有距离标志它）；$t = 0.01$ 时每个得分都标志 $r = 1.15$。把
$t$ 选在应算作"数据之外"的细节尺度之下。

由混合自己的 $-\log p_t$ 建的能量网络把混合的能量分复现到 1e-10、重建分到
1e-8；批与非批调用一致到 1e-12。

## 5. 用法

```julia
ref = coverage_reference(m, data, ps, st; calibration = heldout, t = 0.05)
sol, _ = implicit_infer(m, z₀, ρ, ps, st)
c = coverage(ref, sol)          # (distance, reconstruction, energy, p_distance, …, p)
c.p < 0.05 && @warn "answer outside the data" c
```

参考存参数；训练后重建之。`coverage(ref, Z)` 给矩阵的列打分，比如
[[sampler|implicit_sample]] 的输出。

对分类答案，`coverage(ref, z; unassigned = a.unassigned)` 携带
`categorical_answer` 中落在类别码之间的质量，且 `p < alpha`（默认 0.05）或至
少一半答案未指派时 `flagged` 为真：两个码之间的根被标志而非读作类别
（[[implicit]] §10）。

## 6. 未做

- **只对自由坐标打分。**钳制是给定的、不是推断的；给定钳制下对自由块打分
  能分开"查询异常"（T4）与"答案异常"（T5）。现在的得分混着两者。
- **高维。**朴素最近邻距离与像素空间重建在图像上弱；嵌入（网络的特征）与
  多水平重建（Graham et al. 用很多噪声水平）是已知的补救。未试；MNIST 是
  测试（[[MNIST in Both Directions]]）。
- **把覆盖当作信念。**因子可以在覆盖低处加宽其消息，而不只是标志。

相关：[[implicit]]、[[energy_network]]、[[sampler]]、[[krylov]]

## 无校准点（LP-109，2026-11-29）

没有校准点时（`ncal = 0`、空 `data`、空 `calibration`），
`coverage_reference` 抛 `ArgumentError`。Q25 之前它在那里意外抛
`MethodError`：装箱的 `idx` 与 `C` 使空距离向量成为 `Vector{Any}`，而
`CoverageReference` 不接受。不装箱的话它会返回空参考，没有得分能与之比较。
测试：`test/runtests.jl` 的覆盖 testset。

校准与查询点为模型得分转换到参考类型。最近邻查找检查查询维度，并在需要留
出一点时要求至少两个存储点。
