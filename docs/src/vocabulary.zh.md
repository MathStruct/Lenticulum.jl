# [词汇表](@id vocabulary)

六个词。读懂 API 靠它们；其余的可以以后再说。

本页有意写得很浅——只说每个词*做什么*，不解释为什么它是恰当的词。理由在 vault 里（`vault/Map of Content.md`）。

## 因子（Factor）

计算单元，对应 Lux 中的层。一个因子是命名通道之间的一个**关系**：某一组值要么与它相容，要么不相容。

具体地说，一个因子是 `LenticulumCore.AbstractLenticulumFactor` 的子类型结构体，它知道自己的通道、可运行的方向，以及如何计算一条消息。它的参数放在单独的 `ps` 对象里，与 Lux 完全一致：

```julia
f = GaussianFactor(2 => 3; noise = 0.5)      # 描述
ps, st = LuxCore.setup(rng, f)               # 一个实例
```

精确施加线性关系的因子，即 `HardConstraintFactor`，发送 `ExtendedGaussian`
消息（见下文"信念"）：关系的硬方向是信念的一部分，而不是 `1e-8` 的噪声。

## 通道（Channel）

一个命名的端口。`LenticulumCore.Channel(:x, 2)` 是一个名为 `:x`、承载二维值的通道。因子声明自己的通道；图把它们连到变量上。

通道正是因子得以没有"输入"和"输出"的机制——它只有端口，而端口的角色是稍后才指派的。

## 极性（Polarity）

给通道指派角色，且**只针对因子的一次特定使用**。三种角色：

| 角色 | 含义 | 可以理解为 |
|---|---|---|
| `Observed()` | 钳制在你手上的值 | 输入 |
| `Unobserved()` | 你要求解的东西 | 输出 |
| `Latent()` | 内部的；既不给定也不求解 | 辅助变量 |

```julia
Polarity(; x = Observed(), y = Unobserved())   # "由 x 预测 y"
Polarity(; x = Unobserved(), y = Observed())   # "由 y 推断 x"——同一个因子
```

每个因子声明自己支持哪些极性。`supported_polarities(f)` 列出它们，而**这个列表的长度才是有意思的数字**：`1` 意味着这个因子其实只是一个函数；`n` 意味着它是一个可以从任意方向求解的关系。

每个通道还携带一个精度 `ρ`，`Observed()` 默认为 `Inf`——硬钳制。有限值是软钳制。

## 信念（Belief）

沿边传播的东西：通道取值上的一个分布。具体类型：

| 类型 | 是什么 | 来自哪里 |
|---|---|---|
| `DiracBelief` | 一个点 | 钳制的数据；任何返回点的求解器 |
| `GaussianBelief` | 一个高斯，采用**典范形式**（`η`, `Λ`） | `LenticulumCore`（类型）、`Mycelium`（规则） |
| `ExtendedGaussian` | 沿某子空间被压平的高斯，允许硬（零方差）方向：线性关系的信念；精确的 `pushforward`、`marginalise` 与乘积（`combine`） | `LenticulumCore`；`extended(b)` 转换其他类型 |
| `SampleBelief` | 带权粒子集 | `AdversarialFactors` 生成器 |
| `TrivialBelief` | "无信息" | 汇聚的单位元 |

`GaussianBelief` 存的是信息形式而非均值/协方差，这让两条信念汇聚成一个变成简单的加法，并允许信念是*反常的*（improper，`Λ` 奇异）——一个只约束部分方向的似然正是这个样子。它不能承载零方差的方向（硬约束）；`ExtendedGaussian` 两种都能承载。

## 消息（Message）

沿一条边传播的一条信念。**因子 → 变量**的消息通过选择一个极性并求因子的逆来计算：

```
目标通道                    → Unobserved()
有消息到来的通道            → Observed()
其余                        → Latent()
```

然后 `assemble(factor, polarity)` 搭起机器，消息便随之而出。对正确性而言关键的是**排斥原则**：变量发给因子的消息要汇聚*除*该因子上次所说之外的一切，否则信念会被重复计入。`Mycelium` 替你处理这件事；你不用管。

## 调度（Schedule）

消息的计算顺序。这是 Lux 中没有对应物的部分，因为带环的图没有拓扑序。

| 调度 | 用于 |
|---|---|
| `tree_schedule(g)` | 树——**两次扫掠即得精确解** |
| `flooding_schedule(g)` | 任何图——迭代至收敛，无保证 |
| `spanning_tree_schedule(g)` | 带环的图——每次迭代做一棵生成树的两次扫掠；不动点与 flooding 相同，扫掠次数往往少得多，无保证 |
| `AndersonSchedule(sched; m = 3)` | 收敛缓慢——混合 `sched` 最近几次的扫掠；不动点相同；在 `spanning_tree_schedule` 附近效果最好 |
| `sweep_spectrum(store, g, sched, ps, st)` | 诊断收敛为什么慢——不动点处一次扫掠的特征值：收敛速率，以及阻尼、动量或混合是否有帮助 |
| `forward_backward_schedule(g)` | 链——这就是 Kalman/RTS 平滑器 |

`graph_batch(graphs)` 把许多同构的独立问题合并成一张图，而 `plate_schedule(gb, schedule)` 把对第一个问题的调度提升到所有问题。

`istree(g)` 告诉你你有权用哪一种。若为 `true`，用 `tree_schedule`，答案是精确的。若为 `false`，你跑的是带环的信念传播，而
`ConvergenceReport` 告诉你消息是否已停止移动——这不等同于答案正确。

---

用这个库，这些就够了。其余的——为什么因子是一个"参数化统计博弈"、自由能量度的是什么、为什么典范形式是承重墙——在 vault 里。
