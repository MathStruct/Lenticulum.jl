# [隐式推断](@id vd-implicit)

```@meta
CurrentModule = VariationalDiffusion
```

隐式学习器把噪声预测器变成一个**关系**：一组固定的场节点
使 RED-Diff 的正则化梯度成为确定的场 ``g_\theta``，而一次查询钳制
某些坐标（`ρ = Inf`）、软地锚定其他坐标（有限 `ρ`），并在其余坐标上解
``g_\theta(z) + \rho^2 \odot (z - z_0) = 0``。

```julia
nodes = field_nodes(rng, n)                       # 固定的 (t, ε, w)
m     = ImplicitDiffusion(pred, nodes; batched = true)
sol, st = implicit_infer(m, z₀, ρ, ps, st)        # 一个根，带 converged / stable 标志
b = implicit_pullback(m, sol, z₀, ρ, z̄, ps, st)   # 由伴随给出的梯度
```

## 所有答案，以及可信程度

`implicit_roots` 从多个起点求解并保留互异的稳定答案；
`implicit_laplace` 与 `laplace_belief` 给出答案处的 Laplace 协方差；
`implicit_mixture` 把所有答案合并成一个 `MixtureBelief`，当模型有能量时
其权重是 Laplace 质量估计。要得到数据单位下的协方差，请用
`λ = density_lambda(schedule, nodes)` 构建模型。`round_trip` 把答案对照关系检查：
它放开被钳制的坐标，把其余坐标钳制在答案处再解回去；关系上的答案
不动，关系外查询的投影会移动其钳制。
`ridge_residual` 只用答案处的场做检查：场在关系横截方向上的分量
（Jacobian 最大曲率的特征向量，个数等于余维数）除以
那些曲率，即一阶下到脊的距离（数据单位）。与往返不同，
当关系与某个被钳制坐标平行时，它不会拒绝答案。

## 多个自由坐标

每个求解步、Laplace 协方差与伴随只需要**自由**坐标上的
Jacobian 块，它们也只计算这些。配 `ImplicitDiffusion(pred, nodes;
batched = true)` 时，同一噪声水平的全部节点在一次调用中穿过网络。当大部分
状态自由时（生成图像），给 `implicit_infer`、
`implicit_pullback`、`laplace_belief`、`implicit_mixture` 或 `ImplicitProx` 传
`linsolve = KrylovSolve()`。Newton 步与
伴随对能量模型（`EnergyNetwork` 或闭式混合，其自由块对称）用 MINRES，
否则用 GMRES（`KrylovSolve(method = :auto)`）。MINRES 的两次
求解都用 `prior_vjp`。GMRES 的 Newton 用 `prior_jvp`、伴随用 `prior_vjp`。选择
`method = :gmres` 恒用 GMRES，`method = :minres` 则要求合格的
对称块。`restart` 只控制 GMRES。稳定性使用 Lanczos，Laplace
协方差只在被要求的坐标上计算。在 794 维、784 个
自由坐标的 MLP 上，`implicit_infer` 约用 1 秒；一个稠密的 784 × 784 块要 33 秒。

## 多个查询，与分类

`implicit_infer_many(m, Z₀, ρ, ps, st)` 把 `Z₀` 的各列作为带同一
极性的独立查询求解，并在每次网络调用中一起求值：场每个
噪声水平一次调用，自由坐标块再一次。答案与 `implicit_infer`
逐查询一致。`implicit_classify(m, z₀, ρ, ps, st; label, classes)` 放开标签
坐标，从每个类别码出发，返回一个 `CategoricalBelief`。离所有码都远的
根的质量被报告为 `unassigned`，而读取该信念所用的高斯混合被保留。给定
一个查询矩阵，它一次全部求解。在闭式模型的三个类上，类
概率与精确后验相差不超过 0.04。

对带噪声块的预测器，`ImplicitDiffusion(pred, nodes; levels =
conditional_levels(pred, ρ))` 在每个节点处保持被钳制块干净，
于是自由坐标上的场是平滑后的条件得分。在单位圆上这把答案从
半径 0.978 移到 0.993（场水平至 0.05）。当查询有单一根时，
`categorical_answer(…; temperature, cov_scale)` 由根的位置与
协方差读出类概率，两者都由 `calibrate_temperature` 在留出的
答案上拟合（MNIST 上校准误差 0.009）。求解器的默认
容差跟随算术精度（`default_tolerance`）。对有能量的关系，
`implicit_infer` 用查询能量上的信赖域方法（`method = :auto`；
[nocedal2006numopt](@cite), [steihaug1983cg](@cite)）：在
圆上 160 个起点全部收敛（Newton 或下降为 122 个），MNIST 上 784 个
自由像素时 20 个模式找到 19 个，每个约 6 秒，而 Newton 或下降
一个也没找到。
`implicit_infer_many` 用同一方法一次处理多个查询。`pass_costs`、`root_cost` 与
`classifier_cost` 由实测的逐列代价预测求根与扩散分类器
（[li2023diffclassifier](@cite)）每次查询的时间；MNIST 上比值在 10% 内，配紧凑的
类别码时 `break_even_classes` 给出求根开始更省的类数。

## 数据之外

推断回答每个查询，包括数据从未覆盖的。`coverage_reference(m, data,
ps, st; calibration)` 给留出的点评分；`coverage(ref, sol)` 随后按
答案到数据的距离、去噪器的重建误差，以及（有能量时）$-\log p_t$ 对答案排序，
每项都作为共形 p 值（[bates2023conformal](@cite)）。在单位圆上约 5% 的
新数据点得到 `p < 0.05`，而收敛的钳制 $x = 1.3$ 的答案得到
0.006。

## 答案能信多远

`query_report(m, z₀, ρ, ps, st)` 回答查询并把下列检查汇入一份
`QueryReport`：求解是否收敛到稳定的根、从随机起点到达的其他
稳定根以及答案在其中的位置、自由坐标 Jacobian 的条件数
（`implicit_pullback` 所做的检验，以及最小曲率）、往返、
脊距离（配稠密求解器），以及带
`reference = coverage_reference(...)` 时的覆盖 p 值。`r.flags` 列出失败项
（`:not_converged`、`:unstable`、`:other_roots`、`:not_lowest`、`:ill_conditioned`、
`:round_trip`、`:off_ridge`、`:atypical`）；`trusted(r)` 在其为空时为真。找不到
稳定点的往返与 `Inf` 的脊距离总是被标记；有限距离只对照调用者
提供的、数据单位下的 `round_trip_tol` 或 `ridge_tol`。

## 样本，不只是众数

求根器返回众数。`implicit_sample(m, z₀, ρ, ps, st; n, steps, resample)` 在
硬钳制坐标（`ρ = Inf`）给定的条件下，用反向
扩散抽取自由坐标的 `n` 个样本，每一步替换被钳制的
坐标；`resample > 0` 加入 RePaint 的协调，强耦合的钳制需要它。带噪声
块时，`clamp_level = tmin` 改为保持被钳制块干净，`guidance = w` 加入无分类器
引导（[ho2022cfg](@cite)）。在 MNIST 上，保持标签干净正是
让标签 → 图像样本依赖标签的原因（85.5% 被识别，替换时为 10.5%）。

两个选项让采样器工作在关系的乘积上，其得分之和不是
加噪乘积的得分（[du2023reduce](@cite)）。`corrector = :langevin` 或
`:mala` 在每个噪声水平加入马尔可夫链步（[roberts1996mala](@cite)）；它们修正每个
模式的形状。`smc = true` 还对链加权并重采样，即噪声水平上的
序贯 Monte Carlo 采样器（[delmoral2006smc](@cite), [skreta2025fkc](@cite)）；它修正
质量在模式间的分配，这是局部移动做不到的。`:mala` 与
`smc` 都需要对数密度（混合、核估计、能量网络）。

## 穿过推断求微分

加载 ChainRulesCore 后（Zygote 会加载它），`implicit_infer` 有一个 `rrule`，
其 pullback 是 `implicit_pullback`：`Zygote.gradient(ps -> loss(first(implicit_infer(m, z₀, ρ, ps, st)).z), ps)`
无需展开求解器即可工作，并为 `z₀` 与 `ρ` 也给出梯度。

## 关系的乘积

`ProductRelation(m₁, m₂; weights)` 合并同一组变量上的关系：其场是
加权和，其稳定根是所有关系同时成立的地方，例如学得的
圆与学得的直线的交点。每个查询函数与伴随都接受它。

不同变量上的关系用 `关系 => 坐标` 对组合，而**分隔符**是
共享坐标上权重为 ``-1`` 的关系：
`ProductRelation(mA => [1, 2], mB => [2, 3], mS => [2]; weights = [1, 1, -1])` 即
``p_A(x, y)\,p_B(y, z)/p_S(y)``。没有分隔符时共享边际被计两次：在
两个模式权重为 0.8 与 0.2 的链上，Laplace 混合带它时给
0.80 / 0.20，不带时给 0.94 / 0.06。

更长的链在每个内部变量上都需要分隔符。在 `examples/chain.jl` 中，沿三到
五条链传递的比特（外部关系不共享变量）以该比特每条
路径的精确概率被回答。穿过三到五条曲线链的
伴随与求解的有限差分一致，平滑偏差沿链累加。

## API

### 关系、求解器与伴随

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["implicit.jl"]
```

### 对称轨道上的答案

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["orbits.jl"]
```

### 答案与不确定性

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["answers.jl"]
```

### 免矩阵线性代数

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["krylov.jl"]
```

### 一次多个查询

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["many.jl"]
```

### 一次查询的代价

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["cost.jl"]
```

### 覆盖

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["coverage.jl"]
```

### 查询报告

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["report.jl"]
```

### 采样

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["sampler.jl"]
```

### 乘积

```@autodocs
Modules = [VariationalDiffusion]
Pages = ["product.jl"]
```
