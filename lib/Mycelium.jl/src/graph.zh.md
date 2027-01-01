#implementation

> 图构造与拓扑；不支持的梯度与冻结因子声明在消息传递前失败。

> 来源：代码：`graph.jl`
>
> 理论（CT-ML wiki）：[Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model)

实现：二部因子图、边方向、与两个无环谓词。理论：[[Factor Graphs]]。

## 结构

```
VariableNode(id, name, space)        -- a wire; no behaviour
FactorNode(id, name, factor)         -- an AbstractLenticulumFactor
Edge(factor, channel, variable, direction, coupling)
```

一条边把一个**命名通道**接到一个变量。通道命名而非按位、因为因子没
有区分的输入——那由 [[Polarity Resolution]] 逐消息决定。

经可变的 `GraphBuilder`（`variable!`、`factor!`、`connect!`、`build`）
构建、所以邻接索引不会与边列表失同步。

带复用的第一次残差轮对每个因子检查 `repeatable_messages`。图在
`polarity_lock` 下缓存该决定、它也守其极性与消息计划缓存。编辑后建的图
从空决定开始（I31、[[passing]]）。

多个任务可在 [[Thread Safety]] 下共享建好的图与其守卫的缓存。

`Emitting()` 边不携带变量到因子的消息。其 `local_free_energy` 读这些消
息的因子声明 `uses_cavity == true`；图自由能然后要求每条附着的边是
`Absorbing()` 或 `Bidirectional()`。特别地、也发射的先验在自由能求值时
需要 `Bidirectional()`；见 [[free_energy]]。

## 两个谓词

| | on | decides |
|---|---|---|
| `istree(g)` | **无向**二部图 | 消息传递**精确** |
| `isdag(g)` | **有向**多重图 | 图 **Lux 兼容** |

`isdag` 从方向建弧：emitting 给因子 → 变量、absorbing 给变量 → 因子、
**bidirectional 给两者**——所以单条双向边已是 2 环。那不是缺陷；
`isdag(g)` 正是"这个图本可以写成 Lux"、而双向边恰是 "implicit" 的意
思。

监督测试图是**不是 DAG 的树**——整个库为之存在的组合。在测试套件中断
言、使该区分不会悄悄塌缩。

## `euler_characteristic`

$\chi = |F| + |V| - |E|$；连通树时为 `1`。它在 [[free_energy]] 中再现
为 Bethe 计数的和、测试套件断言两个计算一致——图与自由能记账未漂移的
最廉价检查。

## 实现困难

### 1. `isdag` 用递归 DFS

`visit` 递归、所以深于栈的图会溢出。对为此建的尺寸没问题（因子图宽而不
深）、但那是无守卫的假设；显式栈严格更好、是五行改动。

### 2. `FactorGraph` 带两个残留类型参数（2026-11-02 移除）

它们使图的类型随图增长、所以每个大小的盘重编译每个取图为参数的方法
（`plates.md`、"What changed after the review"）；`FactorGraph` 现在是一
个具体类型。原笔记：

`_v` 与 `_f` 持有节点名的元组、给出 `FactorGraph{V,F}` 的类型参数、目
前没有东西在其上分发。意图是使图级 `NamedTuple` 构造类型稳定；收益未实
现、因为 `variables` 与 `factors` 是
`Vector{VariableNode}` / `Vector{FactorNode}`（抽象类型元素）、所以整个
结构反正动态类型。

**要么提交要么移除。**提交意味着把节点向量变元组、整个图变编译期对象、
那会使 `infer!` 类型稳定、小图上大概对、大图上坏。移除意味着删除
`_v`/`_f`。像现在这样半做、是最差的选项、记录以免被当成可用的优化。

### 3. 通道是端口、不是总线

`connect!` 拒绝两次接同一 `(factor, channel)`。扇出由把*多个因子*接到一
个变量实现——[[Open Models and Latent Channels]] 的 copier 的图级形
式——且度为 $d$ 的变量**就是**一个 copier。这就是 Bethe 计数恰好按
$d_v - 1$ 修正的原因：额外消费者的数目。

### 4. `isconnected` 假设至少一个变量

遍历从 `(:variable, 1)` 开始。无变量的因子图由特例处理、但变量在一个
分量、因子在另一个的图只被最终的 `all(seen_v) && all(seen_f)` 抓住。对、
但特例化难看得值得标记。

### 5. 历史构造守卫（2026-10-26；下面取代）

`connect!` 与 `Edge` 内构造器只接受 `DiagonalCoupling()`。其他耦合值抛
`ArgumentError`、解释逐边梯度耦合未实现（LP-011、L-SPEC-002）、所以其设
置会被静默忽略。内构造器也守直接与显式参数化的构造。字段与类型保留。

`build` 不调 `validate`；结构验证保持可选。两者调共享的冻结因子检查、
抛出点名每个 `isfrozen` 为真的图因子的 `ArgumentError`。这包括不可学
因子：`islearnable` 只过滤 `learnable_factors`、该过滤与参数/状态设置都
不建立冻结反向语义。允许该组合意味着支持图未实现的行为。

`../test/runtests.jl` 的 `LP-011 graph construction guards` testset 覆
盖两个可学值、独立的 build/validate 拒绝、点名错误、默认图、全部三个非
默认内建耦合族、分数函数基线、自定义子类型与直接/参数化 `Edge` 拒绝。
失败的 `connect!` 保持 builder 可用。这些只是构造/验证检查：消息传递不
变、且接受默认耦合本身不把 stop-gradient 插进 AD。

相关：[[Factor Graphs]]、[[polarity_resolution]]、[[free_energy]]

## LP-011 实现（2026-10-27）

`Edge` 现含 `detach::Bool`。`connect!` 接受全部四个内建耦合。
`FactorNode` 含图级 `freeze` 路径；其旧的三参数构造器仍有效。`factor!`
检查路径语法、梯度/更新入口对实际参数检查路径。Build/validate 不再拒绝
`isfrozen=true`。上面的构造期拒绝描述的是 2026-10-26 的选项 2 状态。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、代价与不支持的组合在
[[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。


## 设备冻结掩码（2026-10-27）

`_factor_parameters` 把坐标钉住委托给存储特定的辅助器。CPU 保持其先前
的推导；GPUArraysCore 用广播掩码与冻结项的 `stop_gradient`。这避免原始静
态推断 AD 期间的宿主标量读取。冻结索引是常量元数据。JLArrays 重放与
subset/all 冻结测试在 `lib/ImplicitLayers.jl/test/device_arrays.jl`；
覆盖限制见 [[gradient_couplings]]。

## 参数键与盘（2026-11-02）

每个 `FactorNode` 现带一个参数键 `params`——它读的 `ps` 与 `st` 的条
目：其名字、除非 `factor!(...; params = key)` 把它绑到其他节点。
`parameter_keys(g)` 按首次出现次序列出不同键；
`LuxCore.initialparameters`、`initialstates` 与 `parameterlength` 每键一
个条目、来自读它的第一个节点（`_key_node`）。`tied_factors(g, key)` 列
一个键的节点。`build` 调 `_check_ties`：绑定的节点须有相同因子类型与
`freeze`、且键不可是读另一键的节点的名字。3、4、5 参数的
`FactorNode` 构造器把键设为名字、所以手工建节点的代码不变。

`FactorGraph` 与 `GraphBuilder` 也持有图的盘（`plates.jl`、
`plates.md`）。`connect!` 在集合（`GraphBuilder.ports`）中查重复端口、而
非扫边、所以构建对边数是线性的。`show` 现在对分量是树的非连通图说
"forest"（`_ncomponents`）——只共享参数的盘的通常形状；之前说
"loopy"。

## 未冻结节点的参数（2026-11-04、LP-023）

`_factor_parameters` 对无冻结的可学节点直接返回 `ps`。之前它在每条消
息上建每个参数坐标的偏移树与索引、只为发现全部活动。冻结与不可学节点
走旧路径。未计时。

## 钉住冻结坐标（2026-11-04）

`_pin_coordinates` 与 `_mask_gradient` 曾对每个坐标测 `i in indices`
——索引向量的搜索——所以冻结节点每条消息上的钉住对参数数是二次的。它
们现在建掩码（`_active_mask`、AD 外）、`_active_indices` 按冻结与参数树
形状缓存索引。该每进程缓存随不同的（冻结规范、参数形状）对增长。
`examples/structure_edits.jl` 中（每节点几十个参数）两者都测不出：
192.5 s 带冻结和、195.0 s 不带。

## 设备数组（Q7）

Adapt 移动变量、因子与耦合并重建图的推断缓存、因为缓存的 emit 计划可
能闭合原因子。接线、标识符与盘索引矩阵留在宿主。随图传适配的参数与状
态树。

## 图按引用传递（Q57、2026-12-28）

`FactorGraph` 是字段全部 `const` 的 `mutable struct`：无东西可重绑定。

作为不可变结构体、它在每个传递它的调用处被拷贝到堆（112 字节、带头
128）并在运行时分发。顺序轮中那是计划规则的调用
`_emit(plan, s, g, …)`、每因子 → 变量消息一次：计划来自
`g.emit_plans`、任意类型值的字典。路径 A 的 800 步 Kalman 链（7202 个任
务）上、`sample_rate = 1` 的 `Profile.Allocs` 在该行看到 4001 个
`FactorGraph` 对象（500 KiB）、一轮 8.59 MiB 中的；改动后少 4001 次分配
（0.49 MiB）。消息逐位一致。时间在 `bench/path_profiles.md`、"After
Q57: the graph"。
