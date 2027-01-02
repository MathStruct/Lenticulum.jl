# [隐式推断](@id vd-implicit)

```@meta
CurrentModule = VariationalDiffusion
```

隐式学习器将噪声预测器变为**关系**：固定的场节点使 RED-Diff 的正则化梯度成为确定性场 ``g_\theta``。一次查询会钳制某些坐标（`ρ = Inf`），软锚定另一些坐标（有限 `ρ`），并在其余坐标上求解
``g_\theta(z) + \rho^2 \odot (z - z_0) = 0``。

```julia
nodes = field_nodes(rng, n)                       # 固定的 (t, ε, w)
m     = ImplicitDiffusion(pred, nodes; batched = true)
sol, st = implicit_infer(m, z₀, ρ, ps, st)        # 一个根，带 converged / stable 标志
b = implicit_pullback(m, sol, z₀, ρ, z̄, ps, st)   # 由伴随给出的梯度
```

## 所有答案，以及可信程度

`implicit_roots` 从多个起点求解，并保留互不相同的稳定答案；
`implicit_laplace` 和 `laplace_belief` 给出答案处的 Laplace 协方差；
`implicit_mixture` 将所有答案合并为 `MixtureBelief`，模型有能量时，其权重为 Laplace 质量估计。如需数据单位下的协方差，请使用
`λ = density_lambda(schedule, nodes)` 构建模型。`round_trip` 对照关系检查答案：先释放被钳制坐标，再将其余坐标钳制在答案处并重新求解；关系上的答案保持不动，而关系外查询的投影会移动其钳制。
`ridge_residual` 仅根据答案处的场检查：场在关系横截方向上的分量（Jacobian 最大曲率对应的特征向量，数量等于余维数）除以这些曲率，得到一阶脊距离（数据单位）。与往返检查不同，当关系与某个被钳制坐标平行时，它不会拒绝答案。

## 多个自由坐标

每一步求解、Laplace 协方差和伴随都只需要**自由**坐标上的
Jacobian 块，也只计算这些块。使用 `ImplicitDiffusion(pred, nodes; batched = true)` 时，同一噪声水平的所有节点在单次调用中通过网络。当大部分状态自由时（例如生成图像），给 `implicit_infer`、
`implicit_pullback`、`laplace_belief`、`implicit_mixture` 或 `ImplicitProx` 传入
`linsolve = KrylovSolve()`。对于能量模型（`EnergyNetwork` 或闭式混合，其自由块对称），Newton 步和伴随使用 MINRES，否则使用 GMRES（`KrylovSolve(method = :auto)`）。MINRES 的两次求解均使用 `prior_vjp`。GMRES 的 Newton 步使用 `prior_jvp`，伴随使用 `prior_vjp`。选择
`method = :gmres` 强制使用 GMRES，`method = :minres` 则要求合格的对称块。`restart` 仅控制 GMRES。稳定性检查使用 Lanczos，Laplace
协方差仅在指定坐标上计算。在 794 维、784 个自由坐标的 MLP 上，`implicit_infer` 约需 1 秒；一个稠密的 784 × 784 块需 33 秒。

## 多个查询，与分类

`implicit_infer_many(m, Z₀, ρ, ps, st)` 将 `Z₀` 的各列作为具有相同极性的独立查询求解，并在每次网络调用中一并求值：场在每个噪声水平调用一次，自由坐标块再调用一次。答案与 `implicit_infer`
逐查询一致。`implicit_classify(m, z₀, ρ, ps, st; label, classes)` 释放标签坐标，从每个类别码出发，并返回 `CategoricalBelief`。远离所有类别码的根的质量报告为 `unassigned`，同时保留读取该信念所用的高斯混合。给定查询矩阵时，它会一次全部求解。在闭式模型的三个类别上，类概率与精确后验之差不超过 0.04。

对于带噪声块的预测器，`ImplicitDiffusion(pred, nodes; levels = conditional_levels(pred, ρ))` 会在每个节点保持被钳制块干净，因此自由坐标上的场是平滑后的条件得分。在单位圆上，这把答案半径从 0.978 移到 0.993（场水平最高至 0.05）。单根查询时，
`categorical_answer(…; temperature, cov_scale)` 根据根的位置和协方差读出类概率，两者均由 `calibrate_temperature` 在留出答案上拟合（MNIST 校准误差 0.009）。求解器默认容差跟随算术精度（`default_tolerance`）。对于有能量的关系，
`implicit_infer` 在查询能量上使用信赖域方法（`method = :auto`；
[nocedal2006numopt](@cite), [steihaug1983cg](@cite)）：在圆上，160 个起点全部收敛，而 Newton 或下降方法只有 122 个起点收敛；在 MNIST 的 784 个自由像素上，20 个模式中找到 19 个，每个模式约耗时 6 秒，而 Newton 或下降方法一个也未找到。
`implicit_infer_many` 用相同方法一次处理多个查询。`pass_costs`、`root_cost` 和
`classifier_cost` 根据实测逐列代价预测求根和扩散分类器（[li2023diffclassifier](@cite)）每次查询的耗时；MNIST 上比值的偏差在 10% 内。使用紧凑类别码时，`break_even_classes` 给出求根开始更省时的类别数阈值。

## 数据之外

推断回答每个查询，包括数据未覆盖的查询。`coverage_reference(m, data, ps, st; calibration)` 对留出点评分；`coverage(ref, sol)` 随后按答案到数据的距离、去噪器重建误差，以及（有能量时）$-\log p_t$ 对答案排序，每项都作为共形 p 值（[bates2023conformal](@cite)）。在单位圆上，约 5% 的新数据点得到 `p < 0.05`，而收敛的钳制 $x = 1.3$ 的答案得到
0.006。

## 答案能信多远

`query_report(m, z₀, ρ, ps, st)` 回答查询，并将下列检查汇总到
`QueryReport`：求解是否收敛到稳定根；从随机起点到达的其他稳定根及答案在其中的位置；自由坐标 Jacobian 的条件数（`implicit_pullback` 所做的检验和最小曲率）；往返；脊距离（使用稠密求解器）；以及
`reference = coverage_reference(...)` 时的覆盖 p 值。`r.flags` 列出失败检查（`:not_converged`、`:unstable`、`:other_roots`、`:not_lowest`、`:ill_conditioned`、
`:round_trip`、`:off_ridge`、`:atypical`）；`trusted(r)` 在该列表为空时为真。找不到稳定点的往返和为 `Inf` 的脊距离总会被标记；有限距离只与调用者提供的、以数据单位为准的 `round_trip_tol` 或 `ridge_tol` 对照。

## 样本，不只是众数

求根器返回众数。`implicit_sample(m, z₀, ρ, ps, st; n, steps, resample)` 在给定硬钳制坐标（`ρ = Inf`）的条件下，用反向扩散抽取自由坐标的 `n` 个样本，每步替换被钳制坐标；`resample > 0` 加入 RePaint 协调，强耦合钳制需要它。带噪声块时，`clamp_level = tmin` 改为保持被钳制块干净，`guidance = w` 加入无分类器引导（[ho2022cfg](@cite)）。在 MNIST 上，保持标签干净正是标签 → 图像样本依赖标签的原因（85.5% 被识别，替换时为 10.5%）。

两个选项使采样器能够处理关系乘积，而各关系得分之和并不是加噪乘积的得分（[du2023reduce](@cite)）。`corrector = :langevin` 或
`:mala` 在每个噪声水平加入马尔可夫链步（[roberts1996mala](@cite)）；它们修正每个模式的形状。`smc = true` 还对链加权和重采样，即在噪声水平上进行序贯 Monte Carlo 采样（[delmoral2006smc](@cite), [skreta2025fkc](@cite)）；它修正质量在模式间的分配，这是局部移动无法做到的。`:mala` 和
`smc` 都需要对数密度（混合、核估计、能量网络）。

## 穿过推断求微分

加载 ChainRulesCore 后（Zygote 会加载它），`implicit_infer` 具有 `rrule`，其 pullback 为 `implicit_pullback`：`Zygote.gradient(ps -> loss(first(implicit_infer(m, z₀, ρ, ps, st)).z), ps)`
无需展开求解器即可工作，还给出 `z₀` 和 `ρ` 的梯度。

## 关系的乘积

`ProductRelation(m₁, m₂; weights)` 池化同一组变量上的关系：其场为加权和，稳定根是所有关系同时成立的位置，例如学得圆与学得直线的交点。每个查询函数和伴随都接受它。

不同变量上的关系通过 `relation => coordinates` 对组合，**分隔符**则是共享坐标上权重为 ``-1`` 的关系：
`ProductRelation(mA => [1, 2], mB => [2, 3], mS => [2]; weights = [1, 1, -1])` 即
``p_A(x, y)\,p_B(y, z)/p_S(y)``。没有分隔符时，共享边际会被计算两次：在两个模式权重分别为 0.8 和 0.2 的链上，Laplace 混合带分隔符时权重为
0.80 / 0.20，不带时为 0.94 / 0.06。

更长的链在每个内部变量上都需要分隔符。在 `examples/chain.jl` 中，沿三到五个链节传递的比特（外部关系不共享变量）会按比特的每条路径给出精确概率。穿过三到五条曲线链的伴随与求解的有限差分一致，平滑偏差沿链累加。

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
