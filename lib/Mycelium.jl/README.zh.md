# Mycelium.jl

[Lenticulum.jl](../../README.md) 的因子图与消息传递。

`LenticulumCore` 说**因子**是什么（一个参数化统计博弈，AutoBayes
定义 27）。`Mycelium` 说因子如何**接线**、按什么**顺序**说话。
这是 Lux 中没有对应物的一层，因为在 Lux 中接线是 DAG，消息
顺序由它蕴含。

```
FactorGraph(3 variables, 4 factors, 6 edges; χ=1, tree, cyclic)
istree = true   isdag = false   χ = 1
tree schedule: 8 messages, 4 pruned by direction
ConvergenceReport(converged after 1 sweep(s), residual 0.0; tree schedule: one sweep is exact)
marginals: x=2.0 y=2.0 t=5.0
graded energy E_G = ⊕_f E_f: (data_x = 0.0, model = 0.0, data_t = 0.0, loss = 4.5)
counting numbers: (x = -1, y = -1, t = -1)  total = 1
scalar Bethe free energy = 4.5
```

## 五个想法

1. **二部。** 变量是导线；因子是节点。*凡有内容的东西都是
   因子*——数据、先验、损失与优化器在内，这是 AutoBayes
   评注 24 所强制的。→ `factors.jl`
2. **边是有向的**，`Emitting` / `Absorbing` / `Bidirectional` 三者之一。一条双向
   边正是"隐式"的含义。→ `graph.jl`
3. **因子 → 变量的消息*就是*一次求逆** $c'_\pi$：目标通道变为
   `Unobserved()`，有消息到来的通道变为 `Observed()`，其余为 `Latent()`。
   → `polarity_resolution.jl`、`passing.jl`
4. **调度就是全部问题。** 在树上两次扫掠精确；离开树你跑的就是带环 BP。→ `schedules.jl`
5. **图的自由能是 Bethe 形式**：能量相加，熵得到一个计数
   修正 $(1-d_v)$——与 AutoBayes 在低一层所识别的同一个不对称性。
   → `free_energy.jl`

## 两个无环性概念，而非一个

| 谓词 | 作用在 | 判定 |
|---|---|---|
| `istree(g)` | **无向**二部图 | 消息传递是否**精确** |
| `isdag(g)` | **有向**多重图 | 该图是否与 **Lux 兼容** |

它们相互独立。上面的例子是一棵**不是 DAG 的树**，正是
这个库为之存在的那种组合。

## 文档

概念笔记：`vault/Factor Graphs/` —— [[Factor Graphs]]、[[Everything is a Factor]]、
[[Messages are Inversions]]、[[Polarity Resolution]]、[[Schedules]]、[[Bethe Free Energy]]、
[[Loopy Message Passing]]。

实现笔记位于每个源文件旁，按 [[Start Here]]。

## 测试

```
julia --project=lib/Mycelium.jl/test -e 'include("lib/Mycelium.jl/test/runtests.jl")'
```
