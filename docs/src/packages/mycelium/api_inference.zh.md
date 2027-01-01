# [Mycelium API：调度与推断](@id mycelium-api-inference)

```@meta
CurrentModule = Mycelium
```

调度、一个调度的执行（`step!`、`sweep!`、`propagate!`、`infer!`）、消息规则的
钩子（期望传播、混合归约、平均场）、聚类节点与结构编辑。规则类型
本身与图一起放在 [Mycelium API](@ref mycelium-api)页。

动词 `init`、`solve`、`solve!` 与 `step!` 属于 [CommonSolve.jl](https://github.com/SciML/CommonSolve.jl)；
只有 `step!` 被导出，其余请以 `using CommonSolve: init, solve!` 调用：`init(InferenceProblem(g, ps, st), sched; kw...)` 构建缓存（一个新建的
`MessageStore` 加上关键字），`solve!(cache)` 在缓存的存储上运行 `propagate!`，
`marginals(cache)` 读取每个变量的边缘，`reinit!(cache; ps, st, reset)` 为下一轮运行
替换数据，而 `solve(InferenceProblem(g, ps, st), sched; kw...)` 即 `infer!`。

## 调度

```@autodocs
Modules = [Mycelium]
Pages = ["schedules.jl", "anderson.jl"]
```

## 对数深度的链

```@autodocs
Modules = [Mycelium]
Pages = ["chain.jl", "kalman.jl", "trajectory.jl"]
```

## 同构的许多图，与一次扫掠的谱

```@autodocs
Modules = [Mycelium]
Pages = ["graph_batch.jl", "spectrum.jl"]
```

## 设备上的分组消息

```@autodocs
Modules = [Mycelium]
Pages = ["grouped.jl"]
```

## 运行推断

```@autodocs
Modules = [Mycelium]
Pages = ["passing.jl"]
```

## 聚类节点

```@autodocs
Modules = [Mycelium]
Pages = ["cluster.jl", "cluster_batch.jl", "overlay.jl"]
```

## 结构编辑

```@autodocs
Modules = [Mycelium]
Pages = ["edits.jl"]
```
