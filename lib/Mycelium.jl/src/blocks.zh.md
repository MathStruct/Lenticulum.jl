#implementation

> 消息块：store 将盘的一个模板边在全部副本上的消息保存为一个值，盘扫掠读写整块；任何其他读者仍像以前一样索引一条边并得到其列。块上的因子分析盘一轮耗时约为手写 E 步的 9 倍，而非约 240 倍，且盘上的自由能及其梯度对每个模板因子只需一次调用（`bench/plates.jl`）。

> 来源：本仓库原创（决定：[[L-ADR-0010 Plates get batched message blocks]]）。代码：`blocks.jl`、`messages.jl`（`MessageStore`）、`plates.jl`（`_step_blocks!`、`_step_cavity!`）、`passing.jl`（块上的 `factor_messages`）、`free_energy.jl`（`local_free_energies`、`factor_beliefs`、`belief_free_energies`）、`factors.jl`（`DataFactor`）、`../../../src/constraint.jl`、`../../../src/gaussian.jl`；测试：`../../../test/plates.jl`；基准：`../../../bench/plates.jl`
>
> 理论（CT-ML wiki）：[Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

实现：[[L-SPEC-006 Plates]] §5–§6。

## 块

`BeliefBlock` 是同一种类的 $n$ 个信念：

| 块 | 保存内容 | 第 $i$ 列 |
|---|---|---|
| `TrivialBlock(n)` | 无 | `TrivialBelief()` |
| `PointBlock(X)` | $X \in \mathbb R^{d \times n}$ | `DiracBelief(X[:, i])` |
| `GaussianBlock(η, Λ, improper)` | $\eta \in \mathbb R^{d \times n}$；$\Lambda$ 共享（$d \times d$）或长度为 $n$ 的向量 | `GaussianBelief(η[:, i], Λᵢ, improper[i])` |
| `CategoricalBlock(logp, labels)` | $\log p \in \mathbb R^{K \times n}$、列归一 | `CategoricalBelief(logp[:, i])` |
| `MixtureBlock(η, Λ, logw, improper)` | $\eta \in \mathbb R^{d \times K \times n}$、每分量一个 $\Lambda$、$\log w \in \mathbb R^{K \times n}$ | `GaussianBelief(η[:, k, i], Λ, improper)` 的 `MixtureBelief` |
| `ComponentMixtureBlock(η, Λs, logw, improper)` | 如 `MixtureBlock`，但分量 $k$ 有自己的 $\Lambda_k$ 与标志，每个副本中相同 | `GaussianBelief(η[:, k, i], Λs[k], improper[k])` 的 `MixtureBelief` |
| `VectorBlock(beliefs)` | 任意内容 | `beliefs[i]` |

`belief_block(beliefs)` 为信念向量选择最具体的块，当每个信念持有同一个精度对象时保持精度共享。这种共享是关键。在数据为点的绑定因子盘中，每个副本的消息具有相同精度（先验的精度，或绑定线性因子的 $K A_t$），因此块由一个
$d \times n$ 矩阵和一个 $d \times d$ 矩阵组成。

`GaussianBlock`（共享或逐副本精度）、`ComponentMixtureBlock`、与
`belief_block` 可在 Zygote 梯度内构造。向量构造器通过数组构造器的微分规则复制标志和回退信念列表。自然参数上的损失与 ForwardDiff 在
`rtol = 1e-10` 下一致，包含正常和非正常条目（`lib/Mycelium.jl/test/block_ad.jl`、LP-044）。

一轮所需的操作逐列进行，与逐信念规则相同：

- `combine_blocks`：Gaussian 块相加典范参数（共享加共享仍保持共享），点支配
  Gaussian，平凡块是单位，非正常标志则逐列跟随 `combine`。其他任意一对都逐列用 `combine` 组合，并保留其错误。
- 类别块逐列相乘（对数概率相加，且每列归一）；`block_distance` 是各列总变差的最大值，而变量行的熵是一个向量化求和。
- 混合块乘一个具有正常共享精度的 Gaussian 块，任意次序都得到带其重叠的
  `_mixture_product` 的逐分量乘积，并批处理（`_mixture_gaussian`）：正常分量经 `_overlap` 的卷积形式，非正常分量经其关于 Gaussian 均值的展开，全部 $Kn$ 对只进行一次分解。$K = 1$ 时可以进入重定心点，因此那种情况及任何其他配对都逐列处理。
- `block_distance`：各列 `belief_distance` 的最大值（Gaussian 为
  $\max(\|\Delta\eta\|_\infty, \|\Delta\Lambda\|_\infty)$，点为差的范数），不产生临时量。

## store

`MessageStore` 的两个方向都是 `EdgeMessages`，一种像它所替换的 `Vector{Any}`
一样索引的 `AbstractVector{Any}`。`MessageStore(g)` 给每个盘的每个模板边一个*块行*（边 `pl.edges[k, :]`，副本 $i$ 在列 $i$）。一行要么持有一个
`Message`（其信念是块），要么其边持有各自的消息：

- 块行的边上 `s.to_variable[e]` 返回 `Message(replica(block, i), iteration)`，即按需构建的视图。边际、自由能、两个梯度驱动、采样器和测试都这样读边，行为不变。
- 这种边上 `s.to_variable[e] = m` 先把每列写回为边消息（`_unblock!`），因此逐边写绝不会与过期块混合。
- `fill!`（供 `reset!` 使用）清除两者。`copy` 返回由视图组成的普通 `Vector{Any}`；由向量构建的 store（`MessageStore(tv, tf, iteration)`，如耦合驱动所做）没有行，因此所有块路径都会跳过它。

### 擦除的消息 store（Q2）

`EdgeMessages.msgs` 与 `blocks` 刻意保持 `Vector{Any}`
（`tools/type_audit_exceptions.toml`）：一条边的消息在运行中改变类型（`nothing`、然后 `TrivialBelief()`、然后 Gaussian、扩展 Gaussian 或混合），一个图的各条边又彼此不同，因此除非使用开放 union，否则没有元素类型能容纳它们。屏障位于因子的核：发出计划（`_EmitPlan`，由其因子类型化）把核所读取的信念递给核，核在具体类型上运行。

其代价在 Q12 预算网格上测量（单位先验与线性约束、flooding、第七轮；
`~/.cache/lenticulum/q2/store_cost.jl`、2026-11-28、Julia 1.13）：

| grid | edges | one sweep | bytes | `Message` allocations | their bytes | time samples in dynamic dispatch |
|---|---|---|---|---|---|---|
| $10 \times 10$ | 460 | 2.52 ms | 3,224,808 | 5,936 | 284,928 (8.8 %) | 2.7 % |
| $20 \times 20$ | 1,920 | 11.08 ms | 13,761,352 | 25,456 | 1,221,888 (8.9 %) | 2.9 % |

`Message` 分配不仅来自 store 的写入（每边两个）：从 `Vector{Any}` 中读取的
`Message` 在读取 `m.belief` 时分配 80 B
（`~/.cache/lenticulum/q2/read_cost.jl`），因为 `Message{B}` 内联持有其信念，所以信念离开未类型化的 `Message` 时再次装箱。最大的分配位置位于
`excluded_marginal`（5,936 中的 3,376，每条进入边一个）、`_step!`、
`sweep!` 的写入和 `_available_mask`
（`~/.cache/lenticulum/q2/box_sites.jl`）。`jl_apply_generic` 中的时间采样只计数分发本身，而不计数其周围类型不稳定的代码。

### 无 `Message` 的信念（Q22）

自 Q22 起 store 把每条边的信念本身保存在 `beliefs::Vector{Any}`（已装箱），旁边另有 `iterations::Vector{Int}`。扫掠经 `_belief(m, e)`、
`_iteration(m, e)` 与 `_put!(m, e, belief, iteration)` 读写，这些函数不构建
`Message`；索引（`store.to_variable[e]`）仍返回读取时构建的 `Message` 或
`nothing`，赋值时接受 `Message` 或 `nothing`（其他值被拒；旧 `Vector{Any}` 接受任意值）。访问器在其他 store 上回退到索引（`_EdgeSlice`、图伴随的坐标
store、普通向量），这些 store 持有 `Message`。块行不变：以块保存的行仍然是一个
包含 `BeliefBlock` 的 `Message`。

用相同脚本测量（`~/.cache/lenticulum/q22/`、2026-11-28、Julia 1.13）：

| grid | one sweep | bytes | `Message` allocations | time samples in dynamic dispatch |
|---|---|---|---|---|
| $10 \times 10$ | 2.29 ms | 2,779,368（−13.8 %） | 0 | 1.7 % |
| $20 \times 20$ | 10.10 ms | 11,847,752（−13.9 %） | 0 | 1.4 % |

字节减少量超过箱子的 285 kB；其余开销来自每次读取携带的未类型化 `Message` 上的动态分发（未逐位置归因）。时间来自单次运行，不是基准比较。

AD 下，`EdgeMessages` 的 `_belief` 读取像它所替换的读取一样被求导（`MyceliumChainRulesCoreExt` 的 `rrule` 通过 AD 运行 `m[e]`，然后访问
`.belief`），因此 store 的余切保持 `_local_messages`、`EdgeMessages(v)`
和 `_replay_run` 的规则所读取的形式：每条边一个条目，即一个 `Message` 的余切。
store 的 `beliefs` 若出现结构性余切，会被转换为该形式（`_edge_tangent`、
`_store_messages`）。

### 类型化 store 能省什么（I37）

store 可取声明的信念类型并保持一个小 union 而非 `Any`。
`bench/typed_store.jl` 测量 flooding 扫掠的两部分，但不构建它：变量侧（读取和组合消息）以及两轮消息之间的残差；分别在 `Vector{Any}` 和
`Vector{Union{Nothing,B,TrivialBelief}}` 上各测一次，并在每条消息都具有类型 $B$
的 `GaussianFactor` 的 $12 \times 12$ 网格上测量：无 pin、无块行、无第二类型。

| $d$ | one sweep, ms | variable side, `Any` / typed, ms | residual, `Any` / typed, ms | saved in these two parts, share of a sweep | second run |
|---|---|---|---|---|---|
| 1 | 2.2 | 0.145 / 0.111 | 0.047 / 0.027 | 2.4 % | 1.4 % |
| 2 | 2.3 | 0.139 / 0.115 | 0.056 / 0.041 | 1.7 % | 1.9 % |
| 4 | 2.9 | 0.149 / 0.123 | 0.075 / 0.051 | 1.7 % | 1.7 % |
| 16 | 10.5 | 0.613 / 0.562 | 0.363 / 0.329 | 0.8 % | 0.8 % |

时间来自第一次运行（2026-12-27、Julia 1.13.4、单线程、Xeon 2.1 GHz）。两种形式的字节数相同。

**这不是整轮的界限**（本笔记的早先版本这么说；LP-124、57）。未测：因子侧的读取（`messages_into`、消息的输入）——类型化 store 也会类型化它们——以及已知输入类型在其后调用中能节省什么。那里因子及其计划的分发会持续到因子循环被类型化（I2），因此 I37 推迟到那之后；这是关于次序的判断，不是测得的结果。也未测：带 pin 的 Gibbs 运行、与信念类型的混合。

## 块上的轮

`plate_schedule` 按提升的组记录每个通道的边的块行（`_GroupPlan.rows`），变量 → 因子消息的组还有一个 `_CavityPlan`：即每个成员变量处其他边的行，且每个成员的次序相同。

- **因子 → 变量**（`_step_blocks!`）：输入是各行的块（逐边填充的行被收集成块）。调用为
  `factor_messages(factors, target, polarity, inputs::NamedTuple, priors, ps, st)`，返回一个块，并将块写入目标行。默认方法取每列并调用逐副本的
  `factor_messages`，因此没有块算术的因子仍工作。存在阻尼或目标边被
  detach 时，结果逐边提交。
- **变量 → 因子**（`_step_cavity!`）：每个成员的排除边际是其他行上的
  `combine_blocks`，每行执行一次块操作。

变量被钉住，输入行部分填充，或某行仅在某些列无信息时，组走此前的逐边路径。测试检查分组扫掠仍能得到顺序调度的消息，精度到 $10^{-12}$，且因子分析盘一轮后全部六个活行都是块：四个共享精度的 Gaussian 块与两个点块。

批方法：`LinearConstraintFactor`（输入为点、平凡，或带一个共享精度的正常 Gaussian：一次分解，然后
$H = Kc\,\mathbf 1^\top - \sum_n (K A_n) M_n$）、`GaussianPrior`（副本共享均值与协方差时一次转换）、`DataFactor`（数据作为一个点块），以及
`SwitchingConstraintFactor` 到其结果（与线性因子相同的输入：一个度量，然后
$\log P_i(k) = \log w_k - \tfrac12\lVert T(b_k - s_i)\rVert^2$ 作为
`CategoricalBlock`；2026-11-03、`switching.md` §10）。

## 块上的能量

消息以块保存的盘因子行（一个键上的信念传播节点、行中的边、无 detach）由三个钩子求值。每个默认为副本循环：

- `local_free_energies(factors, msgs, ps, st)`：每个副本的局部自由能，供
  `factor_free_energies` 和 `scalar_free_energy` 使用；
- `factor_beliefs(factors, msgs, ps, st)`（AD 外）与
  `belief_free_energies(factors, beliefs, ps, st)`（可对 `ps` 微分）：参数梯度的冻结信念及其能量（LP-020）。`free_energy_gradient` 每行微分一项，而非 $n$ 项。

`SwitchingConstraintFactor` 通过 `FrozenSwitchingBeliefs` 实现它们（一个精度、协方差和 $H(x \mid k)$，每种结果和每个副本一个均值，结果后验作为
$K \times n$ 矩阵；`switching.md` §10）。`LinearConstraintFactor` 和
`GaussianPrior` 通过 `FrozenGaussianBeliefs` 实现它们（位于 Lenticulum 的
`gaussian.jl` 中）：当每个自由输入都是共享精度的 Gaussian 块时，因子信念共享一个协方差和熵，只有均值不同，每列一个。Bethe 自由能的变量项也按行计算：变量行的边际块及其熵，共享精度只求值一次熵。

`test/plates.jl` 将带块的 store 与逐边保存相同消息的 store（由拷贝向量构建）比较：标量自由能一致到 $10^{-13}$（相对），每个因子的分级项到 $10^{-12}$，绑定条目的梯度在使用 ForwardDiff 和 Zygote 时一致到 $10^{-10}$
（参考差分为 $10^{-6}$，其步长为 $10^{-6}$）。

## 速度

`bench/plates.jl`、因子分析 $d = 3$、$k = 2$（五次运行的最小；新
store 与一轮）：

| $N$ | plate, grouped, before | plate, grouped, on blocks | by hand |
|---|---|---|---|
| 100 | 0.24 ms | 0.02 ms | 0.0015 ms |
| 300 | 0.71 ms | 0.04 ms | 0.0037 ms |
| 1000 | 2.39 ms | 0.09 ms | 0.0102 ms |

"Before" 是 `plates.md` 的表（提交 600a1c28）。块上分组盘的耗时约为闭式的 9 到
13 倍。L-ADR-0010 的预期是 2 到 10；$N = 1000$ 处它落在上端。

一轮后，比较消息为块与逐边保存相同消息时的标量自由能及其梯度（参考差分、默认后端）：

| $N$ | $F$, blocks | $F$, per edge | $\nabla F$, blocks | $\nabla F$, per edge |
|---|---|---|---|---|
| 100 | 0.12 ms | 1.09 ms | 0.30 ms | 5.23 ms |
| 1000 | 1.14 ms | 10.67 ms | 2.06 ms | 57.40 ms |
| 3000 | 3.49 ms | 32.88 ms | 5.51 ms | 166.47 ms |

切换因子的盘，即每点一个副本的 Gaussian 混合（`bench/mixture_plates.jl`、$d = 2$、$K = 3$；同样取五次运行的最小值）：E 步是到结果的消息。

| $N$ | sequential | grouped, on blocks | both directions | by hand | $F$, blocks | $F$, per edge | $\nabla F$, blocks | $\nabla F$, per edge |
|---|---|---|---|---|---|---|---|---|
| 100 | 1.02 ms | 0.021 ms | 0.56 ms | 0.0061 ms | 0.12 ms | 0.53 ms | 0.43 ms | 2.89 ms |
| 1000 | 9.69 ms | 0.10 ms | 5.02 ms (0.22 ms with mixture blocks) | 0.044 ms | 1.09 ms | 5.14 ms | 2.86 ms | 28.99 ms |
| 3000 | 29.36 ms | 0.27 ms | 15.25 ms | 0.13 ms | 3.59 ms | 15.89 ms | 8.45 ms | 87.12 ms |

"Sequential" 逐边；"both directions" 把到观测 $z$ 的边变为双向，因此每个副本也逐副本发回其混合消息。块上的 E 步耗时约为闭式的 2.3 倍；计算 $F$ 的速度约为逐边计算的 4.7
倍，计算 $\nabla F$ 的速度约为逐边计算的 10 倍；采用下面的混合块之前，混合消息的耗时是整个 E 步的 50 倍。

## 混合块与块上的 EP（2026-11-03）

绑定切换因子的盘在其输入与结果方法所需相同且每个结果都可能时（`_switch_mixture_block`、
`switching.md` §12）把其混合消息作为一个 `MixtureBlock` 发到连续通道。
`ExpectationPropagationRule()` 节点的盘也分组：`_group_plan` 记录目标腔的行；块上的组计算消息块、腔块（这些行的组合，如 `excluded_marginal`）和 `ep_block`：混合块乘共享精度 Gaussian 腔，逐副本投影并相除，得到带逐副本精度的位点的一个 `GaussianBlock`；其他块逐列通过 `ep_message`。任何列的更新会被跳过，变量被钉住，或输入有负方向时，组走逐边路径，并恰好跳过这些情况。EP 组从不走信念传播的向量批路径，后者会发送未投影的消息。

`test/plates.jl`（"Mixture blocks"）：将混合发回观测点的盘，以及隐变量将
Gaussian 先验与混合池化的盘（腔因此是一个混合块乘一个 Gaussian 块），与顺序调度的消息比较到 $10^{-10}$，两个方向都有混合块；在正常和非正常分量以及两种次序下，块乘积都与逐列 `combine` 在 $10^{-12}$ 内一致。"Plates of switching
factors on message blocks" 的 EP 盘现在在块上运行（断言带逐副本精度的位点块），30 轮后仍与顺序调度在 $10^{-10}$ 内匹配。

`bench/mixture_plates.jl` 中 EP 节点上的隐混合（$x_i = z_i + \delta$ 观测，$z_i$ 上的混合），暖 store 的一轮：

| $N$ | EP edge by edge | EP grouped, on blocks | max $\lvert\Delta\mu\rvert$ |
|---|---|---|---|
| 100 | 4.43 ms | 0.13 ms | $1.1 \cdot 10^{-15}$ |
| 1000 | 44.2 ms | 0.85 ms | $2.2 \cdot 10^{-15}$ |
| 3000 | 137.8 ms | 2.99 ms | $1.8 \cdot 10^{-15}$ |

此外，Gaussian 混合盘在 $N = 1000$ 处的 "both directions" 扫掠从 5.02 ms 降到
0.22 ms。

两层时（$z$ 上的 EP 位点喂一个线性因子，$y = z + \delta_1$ 隐，
$x = y + \delta_2$ 观测），线性因子收到带逐副本精度的输入。其块方法在一个循环中处理它们（`_linear_block_each`、L-SPEC-006 §8.4）：

| $N$ | edge by edge | grouped, on blocks |
|---|---|---|
| 100 | 6.39 ms | 0.26 ms |
| 1000 | 67.3 ms | 1.66 ms |
| 3000 | 226.1 ms | 5.44 ms |

该循环的第一版不比逐副本路径快（$N = 1000$ 处为 2.29 ms，禁用循环时相同）；加入缓冲和原地分解后为 1.66 ms。

## 逐分量精度的混合（2026-11-15、I21）

绑定聚类节点的盘（每点一个 `RegimeFactor`、`cluster.md` "Block
inputs"）向连续通道发送一个混合，其分量是它的结果。M 步给结果指定不同的噪声或系数后，每个结果的分量拥有自己的精度，且每个副本中相同；
`MixtureBlock` 持有一个精度，因此这些消息曾堆叠为 `MixtureBelief` 的
`VectorBlock`。`ComponentMixtureBlock(η, Λs, logw, improper)` 持有它们：`η` 为 $d \times K \times n$，`Λs[k]` 和 `improper[k]` 是分量 $k$
在每个副本中的值。它有自己的 `block_distance`（每列取权重总变差、精度差和均值差中的最大值，与两个混合的 `belief_distance` 相同）和
`_uninformative`（false）；点块乘以任一混合块仍得到点（`DiracBelief` 与任何东西的 `combine`）。其他每个操作都逐列处理它，如同处理向量块。
`belief_block` 不构建它，因此从信念堆叠得到的块与之前相同。测试：Lenticulum 的
`test/regime_plate.jl`，"ComponentMixtureBlock: columns, distance and
products against the per-belief rules"，以及 I20 的块输入测试集；它现在也返回这个块（含非正常分量）。

## 它做不到什么

- 混合块需要每个分量与副本一个精度，且每个副本中每个结果可能（不可能的结果会从该副本的混合中丢弃，因此副本在 $K$ 上会不同）；否则混合使用
  `VectorBlock`，逐副本计算。
- 混合乘以混合（$K^2$ 个分量）逐列计算。
- EP 位点有逐副本精度；`LinearConstraintFactor` 的块方法在一个循环中处理它们（以及点），但具有逐副本平坦方向的输入则逐个处理。
- `MixtureReduction(M)` 节点走逐边路径：其分量计数在副本间不同。
- 逐副本精度（`Λ` 为向量）逐列组合与比较；没有因子方法批量生产或消费它们，因此它们在 `LinearConstraintFactor` 内使用逐副本回退。
- 平坦方向并非整个 $\mathbb R^d$ 的非正常 Gaussian 输入采用逐副本路径。
- 穿过推断的 AD 路径（`adjoint = :implicit`、非对角耦合）在无行的
  store 上重放，因此不批处理。
- 自由能的合法性检查（边方向、绑定状态）仍访问每个节点；在 $N = 1000$ 处，它们占剩余 1.1 ms 的大半。

## 困难

1. **调用自身的构造器。**`MessageStore` 接受向量或 `EdgeMessages`，而
   `AbstractVector` 上的外层方法也匹配 `EdgeMessages`，因此它递归。结构体在 `EdgeMessages` 上有更具体的内构造器。
2. **第一版之后的耗时原因。**第一版块扫掠在 $N = 1000$ 处耗时 0.24 ms；每组的代价来自对抽象类型字段的小型逐副本循环：每成员的 pin 检查（空
   pin 的捷径）、每成员的 detach 检查（移进计划）、短向量的 `repeat`（广播到 `similar`），以及残差的临时量。起初，自由能计算的速度仅为原来的 4 倍：一个行检查对每个成员调用 `findfirst`（二次），盘记录是 `Vector{Any}`，所以行循环是动态类型的（函数屏障），且 `scalarisation(f.factor)` 逐节点分发（类型化的行求和）。
3. **Zygote 对从向量构建的 store 求导。**耦合驱动在 AD 内构建
   `MessageStore(tv, tf, iteration)`（`_functional_infer`），它曾直接持有向量，现在把它们包装在 `EdgeMessages` 中。Zygote 对包装器无伴随（`gradient_couplings.jl` 的 LP-011 测试抓到它），其行检测调用
   `sum(...; init)`，没有规则。ChainRulesCore 扩展为
   `EdgeMessages(v)` 提供一个传递被包装向量切向的 `rrule`，并把 `_energy_rows`
   与 `_has_rows` 标为不可微（它们是结构性的，如该处的其他图查询）。
4. **批信念类型化为 `Float64`**（评审中发现，2026-11-03，
   `switching.md` §11）。`FrozenGaussianBeliefs` 把其熵存为
   `Float64`，因此块上的标量自由能不能被 ForwardDiff 对 `ps` 求导，尽管逐边路径可以，且测试只微分 `free_energy_gradient` 的项（AD 外构建）。字段现在参数化，`test/plates.jl` 微分块上的自由能。
5. **一个比它替换的广播更慢的循环。**第一版 `ep_block` 在 $N = 1000$
   处每轮耗时 3.1 ms，其中大部分位于逐副本矩循环；无临时量重写循环后变为 4.4 ms。
   `combine_blocks` 返回的块不被具体推断，因此循环中每次访问都是动态的。函数屏障（`_ep_sites`）将其降至 0.85 ms。

## 设备数组（Q7）

Adapt 移动点、自然参数、权与递归存储的信念。副本索引与非正常标志仍保留在宿主上。块列与逐边消息保留适配后的载荷后端。

## Q20 设备消息路径

点、类别与 Gaussian 混合块残差对设备后端消息使用设备归约。标量最大值返回宿主上的调度器。

LP-113 ML-H7。快速相等检查曾在点块中接受匹配的 NaN。它现在使用普通相等，然后让逐副本 Dirac 乘积应用其舍入容差并拒绝矛盾。
`LP-113 ML-H7` 覆盖 NaN、舍入值和矛盾钳制。

LP-113 ML-H1。混合–Gaussian 重叠现在在重叠的元素类型中求值其 Gaussian
归一化因子，以保持 Float32 的倾斜权和 EP 位点仍为 Float32。

点–Gaussian 与 Gaussian–Gaussian 乘积要求相等维数与副本数，不匹配时抛出
`DimensionMismatch`。

安装行块会释放此前的逐边信念。读取时从已安装的块获取副本与迭代。
