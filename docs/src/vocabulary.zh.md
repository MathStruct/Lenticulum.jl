# [词汇表](@id vocabulary)

六个词。读懂 API 需要它们，其余内容可以以后再看。

本页故意只作简要介绍——只说明每个词*做什么*，不解释为什么应使用该词。原因见 vault（`vault/Map of Content.md`）。

## 因子（Factor）

计算单元，对应 Lux 中的层。因子是命名通道之间的**关系**：一组值要么与它相容，要么不相容。

具体来说，因子是一个结构体，其类型是 `LenticulumCore.AbstractLenticulumFactor` 的子类型，知道自己的通道、支持的运行方向，以及如何计算消息。参数放在独立的 `ps` 对象中，与 Lux 完全一致：

```julia
f = GaussianFactor(2 => 3; noise = 0.5)      # 描述
ps, st = LuxCore.setup(rng, f)               # 一个实例
```

精确施加线性关系的因子 `HardConstraintFactor` 发送 `ExtendedGaussian`
消息（见下文"信念"）：关系的硬方向属于信念，而不是强度为 `1e-8` 的噪声。

## 通道（Channel）

带名称的端口。`LenticulumCore.Channel(:x, 2)` 表示名为 `:x`、承载二维值的通道。因子声明通道，图将它们连接到变量。

通道使因子无需区分"输入"和"输出"：因子只有端口，端口角色稍后指派。

## 极性（Polarity）

为通道指派角色，且**仅针对因子的某一次使用**。角色有三种：

| 角色 | 含义 | 可以理解为 |
|---|---|---|
| `Observed()` | 钳制在你手上的值 | 输入 |
| `Unobserved()` | 你要求解的东西 | 输出 |
| `Latent()` | 内部的；既不给定也不求解 | 暂存变量 |

```julia
Polarity(; x = Observed(), y = Unobserved())   # "由 x 预测 y"
Polarity(; x = Unobserved(), y = Observed())   # "由 y 推断 x"——同一个因子
```

每个因子声明支持的极性。`supported_polarities(f)` 列出这些极性，**列表长度才是关键数字**：`1` 表示因子实际上只是函数；`n` 表示它是可从任意方向求解的关系。

每个通道还携带一个精度 `ρ`，`Observed()` 默认为 `Inf`——硬钳制。有限值是软钳制。

## 信念（Belief）

沿边传播的对象，即通道取值上的分布。具体类型如下：

| 类型 | 是什么 | 来自哪里 |
|---|---|---|
| `DiracBelief` | 一个点 | 钳制的数据；任何返回点的求解器 |
| `GaussianBelief` | 一个高斯，采用**典范形式**（`η`, `Λ`） | `LenticulumCore`（类型）、`Mycelium`（规则） |
| `ExtendedGaussian` | 在某子空间上展平的高斯，允许硬（零方差）方向：线性关系的信念；精确的 `pushforward`、`marginalise` 和乘积（`combine`） | `LenticulumCore`；`extended(b)` 转换其他类型 |
| `SampleBelief` | 带权粒子集 | `AdversarialFactors` 生成器 |
| `TrivialBelief` | "无信息" | 池化的单位元 |

`GaussianBelief` 存储信息形式而非均值/协方差，因此两个信念池化为一个时只是简单加法，也允许信念为*反常的*（improper，`Λ` 奇异）——只约束部分方向的似然正是如此。它不能承载零方差的方向（硬约束）；`ExtendedGaussian` 两种都能承载。

## 消息（Message）

沿一条边传播的一个信念。计算**因子 → 变量**消息时，先选择极性并求因子的逆：

```
目标通道                    → Unobserved()
有消息到来的通道            → Observed()
其余                        → Latent()
```

随后 `assemble(factor, polarity)` 构建计算结构，从而得到消息。对正确性而言，关键的是**排除原则**：变量发给因子的消息要池化*除*该因子上次发送的消息之外的一切，否则信念会被重复计入。`Mycelium` 会处理这一点，你无需处理。

## 调度（Schedule）

消息的计算顺序。Lux 没有对应概念，因为带环图没有拓扑序。

| 调度 | 用于 |
|---|---|
| `tree_schedule(g)` | 树——**两次扫掠即得精确解** |
| `flooding_schedule(g)` | 任何图——迭代至收敛，无保证 |
| `spanning_tree_schedule(g)` | 带环图——每次迭代对一棵生成树做两次扫掠；不动点与 flooding 相同，通常扫掠次数少得多，无保证 |
| `AndersonSchedule(sched; m = 3)` | 收敛缓慢——混合 `sched` 最近几次的扫掠；不动点相同；在 `spanning_tree_schedule` 附近效果最好 |
| `sweep_spectrum(store, g, sched, ps, st)` | 诊断收敛缓慢的原因——不动点处单次扫掠的特征值：收敛速率，以及阻尼、动量或混合是否有帮助 |
| `forward_backward_schedule(g)` | 链——这就是 Kalman/RTS 平滑器 |

`graph_batch(graphs)` 将许多结构相同的独立问题合并为一张图，`plate_schedule(gb, schedule)` 则把第一个问题的调度提升到所有问题。

`istree(g)` 告诉你应使用哪种调度。若为 `true`，使用 `tree_schedule`，答案精确。若为 `false`，你运行的是带环信念传播，
`ConvergenceReport` 报告消息是否已停止移动——这并不意味着答案正确。

---

使用这个库，这些内容就足够了。其余内容——为什么因子是"参数化统计博弈"、自由能度量什么、为什么典范形式如此关键——见 vault。
