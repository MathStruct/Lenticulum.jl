#implementation

> 消息块：store 把盘的一个模板边的消息对全部副本保持为一个值、盘轮读写
> 整块；任何其他读者如前索引一条边并得到其列。块上的因子分析盘一轮约
> 是手写 E 步的 9 倍而非约 240 倍、且盘上的自由能及其梯度每个模板因子
> 一次调用（`bench/plates.jl`）。

> 来源：本仓库原创（决定：[[L-ADR-0010 Plates get batched message blocks]]）。代码：`blocks.jl`、`messages.jl`（`MessageStore`）、`plates.jl`（`_step_blocks!`、`_step_cavity!`）、`passing.jl`（块上的 `factor_messages`）、`free_energy.jl`（`local_free_energies`、`factor_beliefs`、`belief_free_energies`）、`factors.jl`（`DataFactor`）、`../../../src/constraint.jl`、`../../../src/gaussian.jl`；测试：`../../../test/plates.jl`；基准：`../../../bench/plates.jl`
>
> 理论（CT-ML wiki）：[Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

实现：[[L-SPEC-006 Plates]] §5–§6。

## 块

`BeliefBlock` 是同一种类的 $n$ 个信念：

| block | holds | column $i$ |
|---|---|---|
| `TrivialBlock(n)` | 无 | `TrivialBelief()` |
| `PointBlock(X)` | $X \in \mathbb R^{d \times n}$ | `DiracBelief(X[:, i])` |
| `GaussianBlock(η, Λ, improper)` | $\eta \in \mathbb R^{d \times n}$；$\Lambda$ 共享（$d \times d$）或 $n$ 个的向量 | `GaussianBelief(η[:, i], Λᵢ, improper[i])` |
| `CategoricalBlock(logp, labels)` | $\log p \in \mathbb R^{K \times n}$、列归一 | `CategoricalBelief(logp[:, i])` |
| `MixtureBlock(η, Λ, logw, improper)` | $\eta \in \mathbb R^{d \times K \times n}$、每分量一个 $\Lambda$、$\log w \in \mathbb R^{K \times n}$ | `GaussianBelief(η[:, k, i], Λ, improper)` 的 `MixtureBelief` |
| `ComponentMixtureBlock(η, Λs, logw, improper)` | 如 `MixtureBlock`、但分量 $k$ 有自己的 $\Lambda_k$ 与标志、每个副本中相同 | `GaussianBelief(η[:, k, i], Λs[k], improper[k])` 的 `MixtureBelief` |
| `VectorBlock(beliefs)` | 任何东西 | `beliefs[i]` |

`belief_block(beliefs)` 为信念的向量挑最具体的块、每个信念持有同一精度对
象时保持精度共享。那个共享是关键。数据为点的绑定因子盘中、每个副本的消
息有同一精度（先验的、或绑定线性因子的 $K A_t$）、所以块是一个
$d \times n$ 矩阵与一个 $d \times d$ 矩阵。

`GaussianBlock`（共享或逐副本精度）、`ComponentMixtureBlock`、与
`belief_block` 可在 Zygote 梯度内构造。向量构造器经数组构造器的微分规则
拷贝标志与回退信念列表。自然参数上的损失与 ForwardDiff 一致到
`rtol = 1e-10`、带正常与非正常条目
（`lib/Mycelium.jl/test/block_ad.jl`、LP-044）。

一轮需要的操作逐列工作、如逐信念规则那样：

- `combine_blocks`：Gaussian 块加典范参数（共享加共享保持共享）、点支配
  Gaussian、平凡块是单位、非正常标志逐列跟随 `combine`。其他任何对逐列
  用 `combine` 组合、带其错误。
- 类别块逐列相乘（对数概率相加、每列归一）；`block_distance` 是最大总变
  差、变量行的熵是一个向量化求和。
- 混合块乘一个正常共享精度的 Gaussian 块、任意次序、是带其重叠的
  `_mixture_product` 的逐分量乘积、批处理（`_mixture_gaussian`）：正常
  分量经 `_overlap` 的卷积形式、非正常的经其关于 Gaussian 均值的展开、
  全部 $Kn$ 对一个分解。$K = 1$ 时可进重定心点、所以那种、及任何其他
  对、逐列走。
- `block_distance`：列上最大的 `belief_distance`（Gaussians 的
  $\max(\|\Delta\eta\|_\infty, \|\Delta\Lambda\|_\infty)$、点的差的范
  数）、无临时量。

## store

`MessageStore` 的两个方向是 `EdgeMessages`、一个像它替换的 `Vector{Any}`
一样索引的 `AbstractVector{Any}`。`MessageStore(g)` 给每个盘的每个模板边
一个*块行*（边 `pl.edges[k, :]`、副本 $i$ 在列 $i$）。一行要么持有一个
`Message`、其信念是块、要么其边持有各自的消息：

- 块行的边上 `s.to_variable[e]` 返回 `Message(replica(block, i),
  iteration)`、一个按需建的视图。边际、自由能、两个梯度驱动、采样器与测
  试这样读边、没变。
- 这种边上 `s.to_variable[e] = m` 先把每列写回为边消息（`_unblock!`）、所
  以逐边写从不与过期块混合。
- `fill!`（`reset!` 用）清两者。`copy` 返回视图的普通 `Vector{Any}`、由
  向量建的 store（`MessageStore(tv, tf, iteration)`、如耦合驱动做的）没
  有行、所以块路径对它全部跳过。

### 擦除的消息 store（Q2）

`EdgeMessages.msgs` 与 `blocks` 刻意保持 `Vector{Any}`
（`tools/type_audit_exceptions.toml`）：一条边的消息在运行中改变类型
（`nothing`、然后 `TrivialBelief()`、然后 Gaussian、扩展 Gaussian 或混
合）、一个图的边彼此不同、所以没有元素类型装得下、除非开放 union。屏障
是因子的核：emit 计划（`_EmitPlan`、由其因子类型化）把核它读的信念递给
核、核在具体类型上跑。

代价、在 Q12 预算网格上测量（单位先验与线性约束、flooding、第七轮；
`~/.cache/lenticulum/q2/store_cost.jl`、2026-11-28、Julia 1.13）：

| grid | edges | one sweep | bytes | `Message` allocations | their bytes | time samples in dynamic dispatch |
|---|---|---|---|---|---|---|
| $10 \times 10$ | 460 | 2.52 ms | 3,224,808 | 5,936 | 284,928 (8.8 %) | 2.7 % |
| $20 \times 20$ | 1,920 | 11.08 ms | 13,761,352 | 25,456 | 1,221,888 (8.9 %) | 2.9 % |

`Message` 分配不只来自 store 的写（每边两个）：从 `Vector{Any}` 出来的
`Message` 读 `m.belief` 分配 80 B
（`~/.cache/lenticulum/q2/read_cost.jl`）、因为 `Message{B}` 内联持有其信
念、所以信念离开未类型化的 `Message` 时再次装箱。最大位置是
`excluded_marginal`（5,936 中的 3,376、每进入边一个）、`_step!`、
`sweep!` 的写与 `_available_mask`
（`~/.cache/lenticulum/q2/box_sites.jl`）。`jl_apply_generic` 中的时间采
样只数分发本身、不数它周围类型不稳定的代码。

### 无 `Message` 的信念（Q22）

自 Q22 起 store 把每条边的信念本身保存在 `beliefs::Vector{Any}`（已装
箱）、旁有 `iterations::Vector{Int}`。轮经 `_belief(m, e)`、
`_iteration(m, e)` 与 `_put!(m, e, belief, iteration)` 读写、它们不建
`Message`；索引（`store.to_variable[e]`）仍返回读上建的 `Message` 或
`nothing`、赋值取 `Message` 或 `nothing`（其他被拒、旧 `Vector{Any}` 取
任何值）。访问器在其他 store 上回退到索引（`_EdgeSlice`、图伴随的坐标
store、普通向量）、它们持有 `Message`。块行不变：块持的行仍是一个
`BeliefBlock` 的一个 `Message`。

用相同脚本测量（`~/.cache/lenticulum/q22/`、2026-11-28、Julia 1.13）：

| grid | one sweep | bytes | `Message` allocations | time samples in dynamic dispatch |
|---|---|---|---|---|
| $10 \times 10$ | 2.29 ms | 2,779,368（−13.8 %） | 0 | 1.7 % |
| $20 \times 20$ | 10.10 ms | 11,847,752（−13.9 %） | 0 | 1.4 % |

字节降超过箱子的 285 kB；其余是每次读携带的未类型化 `Message` 上的动态
分发（未逐位置归因）。时间是单次运行、非基准比较。

AD 下、`EdgeMessages` 的 `_belief` 读作为它替换的读被求导
（`MyceliumChainRulesCoreExt` 的 `rrule` 经 AD 跑 `m[e]`、然后
`.belief`）、所以 store 的余切保持 `_local_messages`、`EdgeMessages(v)`
与 `_replay_run` 的规则读的形式：每边一个条目、一个 `Message` 的余切。
store 的 `beliefs` 的结构性余切、若出现、被转为该形式（`_edge_tangent`、
`_store_messages`）。

### 类型化 store 能省什么（I37）

store 可取声明的信念类型并保持一个小 union 而非 `Any`。
`bench/typed_store.jl` 测量 flooding 轮的两部分、不建它：变量侧（读与组
合消息）与两轮消息间的残差、一次在 `Vector{Any}` 上、一次在
`Vector{Union{Nothing,B,TrivialBelief}}` 上、在每条消息有一个类型 $B$
的 `GaussianFactor` 的 $12 \times 12$ 网格上：无 pin、无块行、无第二类
型。

| $d$ | one sweep, ms | variable side, `Any` / typed, ms | residual, `Any` / typed, ms | saved in these two parts, share of a sweep | second run |
|---|---|---|---|---|---|
| 1 | 2.2 | 0.145 / 0.111 | 0.047 / 0.027 | 2.4 % | 1.4 % |
| 2 | 2.3 | 0.139 / 0.115 | 0.056 / 0.041 | 1.7 % | 1.9 % |
| 4 | 2.9 | 0.149 / 0.123 | 0.075 / 0.051 | 1.7 % | 1.7 % |
| 16 | 10.5 | 0.613 / 0.562 | 0.363 / 0.329 | 0.8 % | 0.8 % |

第一次运行的时间、2026-12-27、Julia 1.13.4、单线程、Xeon 2.1 GHz。字节
在两个形式中相同。

**这不是整轮的界限**（本笔记的早先版本这么说；LP-124、57）。未测：因
子侧的读（`messages_into`、消息的输入）——类型化 store 也会类型化它们
——以及已知输入类型在其后调用中省什么。那里对因子及其计划的分发保持
到因子循环被类型化（I2）、所以 I37 推迟到那之后；那是关于次序的判断、
非测得结果。也未测：带 pin 的 Gibbs 运行、与信念类型的混合。

## 块上的轮

`plate_schedule` 按提升的组记录每个通道的边的块行（`_GroupPlan.rows`）、
变量 → 因子消息的组还有一个 `_CavityPlan`：每个成员变量处其他边的行、
对每个成员同一次序。

- **因子 → 变量**（`_step_blocks!`）：输入是各行的块（逐边填的行被收集
  成块）。调用是
  `factor_messages(factors, target, polarity, inputs::NamedTuple, priors, ps, st)`、
  返回一个块、块写进目标行。默认方法取每列并调逐副本的
  `factor_messages`、所以没有块算术的因子仍工作。阻尼或目标边被
  detach 时结果逐边提交。
- **变量 → 因子**（`_step_cavity!`）：每个成员的排除边际是其他行上的
  `combine_blocks`、每行一次块操作。

变量被钉、输入行部分填、或某行只在某些列无信息时、组走之前的逐边路
径。测试检查分组轮仍给顺序调度的消息到 $10^{-12}$、且因子分析盘一轮后
全部六个活行是块：四个共享精度的 Gaussian 块与两个点块。

批方法：`LinearConstraintFactor`（输入为点、平凡、或带一个共享精度的正
常 Gaussians：一次分解、然后
$H = Kc\,\mathbf 1^\top - \sum_n (K A_n) M_n$）、`GaussianPrior`（副本共
享均值与协方差时一次转换）、`DataFactor`（数据作一个点块）、与
`SwitchingConstraintFactor` 到其结果（与线性因子相同的输入：一个度量、
然后
$\log P_i(k) = \log w_k - \tfrac12\lVert T(b_k - s_i)\rVert^2$ 作
`CategoricalBlock`；2026-11-03、`switching.md` §10）。

## 块上的能量

消息为块的盘因子行（一个键上的信念传播节点、行中的边、无 detach）由三
个钩子求值。每个默认为副本循环：

- `local_free_energies(factors, msgs, ps, st)`：每个副本的局部自由能、
  `factor_free_energies` 与 `scalar_free_energy` 用；
- `factor_beliefs(factors, msgs, ps, st)`、AD 外、与
  `belief_free_energies(factors,
  beliefs, ps, st)`, differentiable in `ps`：参数梯度的冻结信念及其能
  量（LP-020）。`free_energy_gradient` 每行微分一项
  而非 $n$ 项。

`SwitchingConstraintFactor` 经 `FrozenSwitchingBeliefs` 实现它们（一个精
度、协方差与 $H(x \mid k)$、每结果与副本一个均值、结果后验作
$K \times n$ 矩阵；`switching.md` §10）。`LinearConstraintFactor` 与
`GaussianPrior` 经 `FrozenGaussianBeliefs` 实现它们（在 Lenticulum 的
`gaussian.jl` 中）：每个自由输入是共享精度的 Gaussian 块时、因子信念共
享一个协方差与熵、只有均值不同、每列一个。Bethe 自由能的变量项也按行
走：变量行的边际块及其熵、共享精度的一次熵求值。

`test/plates.jl` 把带块的 store 对逐边持有相同消息的 store（从拷贝向量
建的 store）比较：标量自由能一致到 $10^{-13}$（相对）、每个因子的分级
项到 $10^{-12}$、绑定条目的梯度带 ForwardDiff 与 Zygote 到 $10^{-10}$
（带参考差分 $10^{-6}$、其步长 $10^{-6}$）。

## 速度

`bench/plates.jl`、因子分析 $d = 3$、$k = 2$（五次运行的最小；新
store 与一轮）：

| $N$ | plate, grouped, before | plate, grouped, on blocks | by hand |
|---|---|---|---|
| 100 | 0.24 ms | 0.02 ms | 0.0015 ms |
| 300 | 0.71 ms | 0.04 ms | 0.0037 ms |
| 1000 | 2.39 ms | 0.09 ms | 0.0102 ms |

"Before" 是 `plates.md` 的表（提交 600a1c28）。块上分组盘约是闭式的 9 到
13 倍。L-ADR-0010 的预期是 2 到 10；$N = 1000$ 处它落在上端。

一轮后、消息为块对逐边相同消息的标量自由能及其梯度（参考差分、默认后
端）：

| $N$ | $F$, blocks | $F$, per edge | $\nabla F$, blocks | $\nabla F$, per edge |
|---|---|---|---|---|
| 100 | 0.12 ms | 1.09 ms | 0.30 ms | 5.23 ms |
| 1000 | 1.14 ms | 10.67 ms | 2.06 ms | 57.40 ms |
| 3000 | 3.49 ms | 32.88 ms | 5.51 ms | 166.47 ms |

切换因子的盘、每点一个副本的 Gaussian 混合
（`bench/mixture_plates.jl`、$d = 2$、$K = 3$；同样的五次最小）：E 步是
到结果的消息。

| $N$ | sequential | grouped, on blocks | both directions | by hand | $F$, blocks | $F$, per edge | $\nabla F$, blocks | $\nabla F$, per edge |
|---|---|---|---|---|---|---|---|---|
| 100 | 1.02 ms | 0.021 ms | 0.56 ms | 0.0061 ms | 0.12 ms | 0.53 ms | 0.43 ms | 2.89 ms |
| 1000 | 9.69 ms | 0.10 ms | 5.02 ms（带混合块 0.22 ms） | 0.044 ms | 1.09 ms | 5.14 ms | 2.86 ms | 28.99 ms |
| 3000 | 29.36 ms | 0.27 ms | 15.25 ms | 0.13 ms | 3.59 ms | 15.89 ms | 8.45 ms | 87.12 ms |

"Sequential" 逐边；"both directions" 把到观测 $z$ 的边变为双向、所以每
个副本也逐副本发回其混合消息。块上 E 步约是闭式的 2.3 倍、$F$ 约 4.7
倍与 $\nabla F$ 约 10 倍快于逐边；混合消息花整个 E 步的 50 倍、直到下面
的混合块。

## 混合块与块上的 EP（2026-11-03）

绑定切换因子的盘在其输入如其结果方法且每个结果可能时（`_switch_mixture_block`、
`switching.md` §12）把其混合消息作为一个 `MixtureBlock` 发到连续通道。
`ExpectationPropagationRule()` 节点的盘也分组：`_group_plan` 记录目标腔
的行、块上组计算消息块、腔块（那些行的组合、如 `excluded_marginal`）、
与 `ep_block`：混合块乘共享精度 Gaussian 腔、逐副本投影并相除、给出带
逐副本精度的位点的一个 `GaussianBlock`；其他块逐列经 `ep_message`。任
何列的更新会被跳过、变量被钉、或输入有负方向时、组走逐边路径、它恰跳过
那些。EP 组从不走信念传播的向量批路径、那会发未投影的消息。

`test/plates.jl`（"Mixture blocks"）：把混合发回观测点的盘与隐变量把
Gaussian 先验与混合池化的盘（腔于是是一个混合块乘一个 Gaussian 块）给
顺序调度的消息到 $10^{-10}$、两个方向都有混合块；块乘积对正常与非正常
分量、两个次序、等于逐列 `combine` 到 $10^{-12}$。"Plates of switching
factors on message blocks" 的 EP 盘现在在块上跑（断言了带逐副本精度的位
置块）、30 轮后仍匹配顺序调度到 $10^{-10}$。

`bench/mixture_plates.jl`、EP 节点上的隐混合（$x_i = z_i + \delta$ 观
测、$z_i$ 上的混合）、暖 store 的一轮：

| $N$ | EP edge by edge | EP grouped, on blocks | max $\lvert\Delta\mu\rvert$ |
|---|---|---|---|
| 100 | 4.43 ms | 0.13 ms | $1.1 \cdot 10^{-15}$ |
| 1000 | 44.2 ms | 0.85 ms | $2.2 \cdot 10^{-15}$ |
| 3000 | 137.8 ms | 2.99 ms | $1.8 \cdot 10^{-15}$ |

且 Gaussian 混合盘的 $N = 1000$ 处 "both directions" 轮从 5.02 ms 到
0.22 ms。

两层时（$z$ 上的 EP 位置喂一个线性因子、$y = z + \delta_1$ 隐、
$x = y + \delta_2$ 观测）、线性因子收到带逐副本精度的输入。其块方法在
一个循环中处理它们（`_linear_block_each`、L-SPEC-006 §8.4）：

| $N$ | edge by edge | grouped, on blocks |
|---|---|---|
| 100 | 6.39 ms | 0.26 ms |
| 1000 | 67.3 ms | 1.66 ms |
| 3000 | 226.1 ms | 5.44 ms |

该循环的第一版不比逐副本路径快（$N = 1000$ 处 2.29 ms、禁用循环相
同）；带缓冲与原地分解后是 1.66 ms。

## 逐分量精度的混合（2026-11-15、I21）

绑定聚类节点的盘（每点一个 `RegimeFactor`、`cluster.md` "Block
inputs"）发到连续通道一个混合、其分量是它的结果。M 步给结果不同的噪声
或系数后、每个结果的分量有自己的精度、每个副本中相同；
`MixtureBlock` 持有一个精度、所以这些消息曾堆叠为 `MixtureBelief` 的
`VectorBlock`。`ComponentMixtureBlock(η, Λs, logw, improper)` 持有它
们：`η` 是 $d \times K \times n$、`Λs[k]` 与 `improper[k]` 是分量 $k$
在每个副本中的。它有自己的 `block_distance`（权的总变差、精度的与均
值的差、逐列的最大、如两个混合的 `belief_distance`）与
`_uninformative`（false）；点块乘任一混合块是点（`DiracBelief` 与任何
东西的 `combine`）。其他每个操作逐列取它、如它取向量块。
`belief_block` 不建它、所以从信念堆叠的块与之前一样。测试：Lenticulum
`test/regime_plate.jl`、"ComponentMixtureBlock: columns, distance and
products against the per-belief rules"、与 I20 的块输入 testset、它现在也
返回这个块（含非正常分量）。

## 它做不到什么

- 混合块需要每个分量与副本一个精度、且每个副本中每个结果可能（不可能
  的从该副本的混合中被丢、所以副本会在 $K$ 上不同）；否则混合是
  `VectorBlock`、逐副本算。
- 混合乘混合（$K^2$ 个分量）逐列。
- EP 位置有逐副本精度；`LinearConstraintFactor` 的块方法在一个循环中取
  它们（与点）、但带逐副本平坦方向的输入逐个走。
- `MixtureReduction(M)` 节点走逐边路径：其分量计数在副本间不同。
- 逐副本精度（`Λ` 为向量）逐列组合与比较；没有因子方法批量生产或消费它
  们、所以它们在 `LinearConstraintFactor` 内走逐副本回退。
- 带 $\mathbb R^d$ 之外平坦方向的非正常 Gaussian 输入走逐副本路径。
- 穿过推断的 AD 路径（`adjoint = :implicit`、非对角耦合）在无行的
  store 上重放、所以不批。
- 自由能的合法性检查（边方向、绑定状态）仍访问每个节点；$N = 1000$ 处
  它们是剩余 1.1 ms 的大半。

## 困难

1. **调用自身的构造器。**`MessageStore` 取向量或 `EdgeMessages`、而
   `AbstractVector` 上的外层方法也匹配 `EdgeMessages`、所以它递归。结构
   体在 `EdgeMessages` 上有内构造器、更具体。
2. **第一版之后花了时间的。**第一版块轮在 $N = 1000$ 处花 0.24 ms；
   每组的代价是对抽象类型字段的小逐副本循环：每成员的 pin 检查（空
   pin 捷径）、每成员的 detach 检查（移进计划）、短向量的 `repeat`（广
   播进 `similar`）、与残差的临时量。自由能起初只快 4 倍：一个行检查
   每成员调 `findfirst`（二次）、盘记录是 `Vector{Any}` 所以行循环动态
   类型（函数屏障）、且 `scalarisation(f.factor)` 逐节点分发（类型化行
   和）。
3. **Zygote 穿过从向量建的 store 求导。**耦合驱动在 AD 内建
   `MessageStore(tv, tf, iteration)`（`_functional_infer`）、它曾直接持
   有向量、现在把它们包在 `EdgeMessages` 中。Zygote 对包装器无伴随
   （`gradient_couplings.jl` 的 LP-011 测试抓到它）、其行检测调
   `sum(...; init)`、无规则。ChainRulesCore 扩展给
   `EdgeMessages(v)` 一个传递被包向量切向的 `rrule`、并把 `_energy_rows`
   与 `_has_rows` 标为不可微（它们是结构性的、如那里其他图查询）。
4. **批信念类型化为 `Float64`**（评审中发现、2026-11-03、
   `switching.md` §11）。`FrozenGaussianBeliefs` 把其熵存为
   `Float64`、所以块上的标量自由能不能被 ForwardDiff 对 `ps` 求
   导、尽管逐边路径可以且测试只微分 `free_energy_gradient` 的项（AD 外
   建）。字段现在参数化、`test/plates.jl` 微分块上的自由能。
5. **一个比它替换的广播更慢的循环。**第一版 `ep_block` 在 $N = 1000$
   处每轮 3.1 ms、大部分在逐副本矩循环；无临时量重写循环后 4.4 ms。
   `combine_blocks` 返回的块不被具体推断、所以循环中每次访问是动态
   的。函数屏障（`_ep_sites`）把它带到 0.85 ms。

## 设备数组（Q7）

Adapt 移动点、自然参数、权与递归存储的信念。副本索引与非正常标志保持
宿主数据。块列与逐边消息保持适配的载荷后端。

## Q20 设备消息路径

点、类别与 Gaussian 混合块残差对设备后端消息用设备约简。标量最大值回
到宿主上的调度器。

LP-113 ML-H7。快速相等检查曾在点块中接受匹配的 NaN。它现在用普通相
等、然后让逐副本 Dirac 乘积应用其舍入容差并拒绝矛盾。
`LP-113 ML-H7` 覆盖 NaN、舍入值与矛盾的钳。

LP-113 ML-H1。混合–Gaussian 重叠现在在重叠的元素类型中求值其 Gaussian
归一化因子、保持 Float32 的倾斜权与 EP 位置在 Float32 中。

点–Gaussian 与 Gaussian–Gaussian 乘积要求相等维数与副本数、不匹配时抛
`DimensionMismatch`。

安装行块释放之前的逐边信念。读取从安装的块取副本与迭代。
