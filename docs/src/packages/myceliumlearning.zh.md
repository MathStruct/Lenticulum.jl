# [MyceliumLearning](@id myceliumlearning)

本包实现在 `Mycelium` 图上的学习，即更新参数。推断（图、消息、调度、自由能）见 [Mycelium](@ref mycelium-api)；Mycelium 不依赖本包。

| 什么 | 函数 |
|---|---|
| 在固定的因子信念处图自由能的梯度（包络梯度） | `free_energy_gradient(store, g, ps, st)` |
| 一步优化器 | [`parameter_step`](@ref) |
| 训练循环，单个数据集或小批量 | [`train!`](@ref), [`check_rule`](@ref) |
| 穿过有限调度的微分、得分估计 | 边耦合；[`GradientEstimate`](@ref), [`StraightThroughFactor`](@ref) |
| 收敛的消息不动点的隐式伴随 | `free_energy_gradient(...; adjoint = :implicit)` |
| 带闭式 M 步的期望最大化 | [`em_step`](@ref), [`fit_em`](@ref), [`m_step`](@ref) |
| 小批量随机 EM，使用平均统计量 | [`em_step!`](@ref), [`RunningStatistics`](@ref) |
| EM 的问题/缓存形式（`fit_em` 即 `solve(EMProblem(...), EM(...))`；动词来自 CommonSolve：`using CommonSolve: init, solve!`） | [`EMProblem`](@ref), [`EM`](@ref), [`EMCache`](@ref) |
| 结构比较得分：用 Laplace 方法积分参数，并预测留出数据 | [`laplace_evidence`](@ref), [`predictive_free_energy`](@ref) |
| 样本平均梯度（Monte Carlo EM） | [`sample_gradient`](@ref) |
| 为学得能量设计的损失；该能量并不是其数据的归一化密度 | [`energy_discrepancy`](@ref), [`perturbed_points`](@ref) |
| 能量缺少的常数，以密度已知的参考为基准 | [`energy_level`](@ref) |

在消息精确的树上，消息传递不动点处的包络梯度就是数据
``-\log p`` 的梯度；条件见 vault 的《Bethe Free Energy》。

## 梯度与优化器步

```@autodocs
Modules = [MyceliumLearning]
Pages = ["src/gradient.jl", "src/train.jl"]
```

## [梯度耦合](@id mycelium-api-couplings)

```@autodocs
Modules = [MyceliumLearning]
Pages = ["src/gradient_couplings.jl", "src/graph_adjoint.jl", "src/gradient_semantics.jl"]
```

## 期望最大化

`fit_em` 是问题/缓存形式的包装：`fit_em(g, ps, st; kw...)` 等价于
`solve(EMProblem(g, ps, st), EM(schedule; sweeps, accelerate, mstep); iters, tol, store)`，其中
`step!` 执行缓存的一次 EM 迭代。

```@autodocs
Modules = [MyceliumLearning]
Pages = ["src/em.jl", "src/collapsed_em.jl"]
```

## 结构得分

```@autodocs
Modules = [MyceliumLearning]
Pages = ["src/structure_scores.jl"]
```

## 超梯度

```@autodocs
Modules = [MyceliumLearning]
Pages = ["src/hypergradient.jl"]
```

## 结构搜索与边

```@autodocs
Modules = [MyceliumLearning]
Pages = ["src/structure_search.jl", "src/edge_gates.jl", "src/edge_diagnostics.jl"]
```

## 能量：一个损失，和一个常数

```@autodocs
Modules = [MyceliumLearning]
Pages = ["src/energy_discrepancy.jl", "src/energy_level.jl"]
```

## 样本梯度

```@autodocs
Modules = [MyceliumLearning]
Pages = ["src/sample_gradient.jl", "src/MyceliumLearning.jl"]
```
