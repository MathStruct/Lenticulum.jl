#implementation

> 图构造与拓扑；不支持的梯度与冻结因子声明在消息传递前失败。

> 来源：代码：`graph.jl`
>
> 理论（CT-ML wiki）：[Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model)

这里实现了二部因子图、边方向和两个无环谓词。理论：[[Factor Graphs]]。

## 结构

```
VariableNode(id, name, space)        -- a wire; no behaviour
FactorNode(id, name, factor)         -- an AbstractLenticulumFactor
Edge(factor, channel, variable, direction, coupling)
```

一条边把一个**命名通道**接到一个变量。通道按名称而非位置标识，因为因子没有固定的区分输入——由哪个输入承担这一角色，会由 [[Polarity Resolution]] 逐条消息决定。

通过可变的 `GraphBuilder`（`variable!`、`factor!`、`connect!`、`build`）构建，因此邻接索引不会与边列表失去同步。

启用复用时，第一次残差遍历会检查每个因子的 `repeatable_messages`。图在 `polarity_lock` 下缓存该决定，该锁也保护其极性与消息计划缓存。编辑后构建的图会将该决定初始化为空（I31、[[passing]]）。

多个任务可在 [[Thread Safety]] 下共享建好的图及其受保护的缓存。

`Emitting()` 边不携带变量到因子的消息。若因子的 `local_free_energy` 会读取这些消息，该因子就声明 `uses_cavity == true`；图自由能随后要求每条附着的边为 `Absorbing()` 或 `Bidirectional()`。特别地，本身也会发射的先验在自由能求值时需要 `Bidirectional()`；见 [[free_energy]]。

## 两个谓词

| | 作用对象 | 判定内容 |
|---|---|---|
| `istree(g)` | **无向**二部图 | 消息传递**精确** |
| `isdag(g)` | **有向**多重图 | 图 **Lux 兼容** |

`isdag` 根据方向建弧：发射方向给因子 → 变量，吸收方向给变量 → 因子，**双向给两者**——因此单条双向边已经是 2 环。那不是缺陷；`isdag(g)` 正是"这个图本可以写成 Lux"，而双向边恰是“隐式”的意思。

有监督的测试图是一棵**不是 DAG 的树**——这正是整个库设计所针对的组合。测试套件中已对这一点断言，以免该区分悄悄消失。

## `euler_characteristic`

$\chi = |F| + |V| - |E|$；当且仅当图是连通树时为 `1`。它在 [[free_energy]] 中再现为 Bethe 计数的和，测试套件断言两种计算一致——这是检查图与自由能核算是否发生偏移的开销最小的方法。

## 实现困难

### 1. `isdag` 用递归 DFS

`visit` 递归，因此深度超过栈容量的图会导致栈溢出。对于本实现所针对的规模没有问题（因子图宽而不深），但那是没有防护的假设；显式栈严格更好，而且只需五行改动。

### 2. `FactorGraph` 带两个残留类型参数（2026-11-02 移除）

它们使图的类型随图增长，因此每种大小的盘都会重新编译所有以图为参数的方法（`plates.md`、"What changed after the review"）；`FactorGraph` 现在是单一具体类型。原笔记：

`_v` 与 `_f` 持有节点名的元组，给出 `FactorGraph{V,F}` 的类型参数，目前没有代码基于它们分发。意图是使图级 `NamedTuple` 的构造类型稳定；但这一预期收益并未实现，因为 `variables` 与 `factors` 是 `Vector{VariableNode}` / `Vector{FactorNode}`（抽象类型元素），所以整个结构反正都是动态类型。

**要么彻底采用，要么移除。**彻底采用意味着把节点向量改为元组，并把整个图改为编译期对象，这会使 `infer!` 类型稳定，对小图可能合适，对大图则不利。移除意味着删除 `_v`/`_f`。当时只做一半是最差的选项；记录这一点，以免它被误认为可用的优化。

### 3. 通道是端口，不是总线

`connect!` 拒绝将同一个 `(factor, channel)` 连接两次。扇出通过将*多个因子*连接到一个变量来实现——这是 [[Open Models and Latent Channels]] 的 copier 的图级形式——且度为 $d$ 的变量**就是**一个 copier。这正是 Bethe 计数的修正量恰好为 $d_v - 1$ 的原因，即额外消费者的数目。

### 4. `isconnected` 假设至少一个变量

遍历从 `(:variable, 1)` 开始。没有变量的因子图由特例处理；但如果变量位于一个分量，因子位于另一个分量，则只能在最后的 `all(seen_v) && all(seen_f)` 检查中发现。这样写正确，但特例处理不够优雅，值得标注。

### 5. 历史构造守卫（2026-10-26；下面取代）

`connect!` 与 `Edge` 内构造器只接受 `DiagonalCoupling()`。其他耦合值会抛出 `ArgumentError`，解释逐边梯度耦合尚未实现（LP-011、L-SPEC-002），若接受这些值，其设置会被静默忽略。内构造器也会检查直接构造和显式参数化构造。字段与类型保留。

`build` 不调用 `validate`；结构验证保持可选。两者都会调用共享的冻结因子检查，并抛出 `ArgumentError`，在错误中点名每个 `isfrozen` 为真的图因子。这包括不可学因子：`islearnable` 只过滤 `learnable_factors`，该过滤与参数/状态设置都没有为冻结反向传播定义语义。若允许该组合，就等于声称支持图尚未实现的行为。

`../test/runtests.jl` 的 `LP-011 graph construction guards` 测试集覆盖两种可学性取值、build/validate 分别拒绝的情况、点名具体对象的错误、默认图、全部三个非默认内建耦合族、分数函数基线、自定义子类型与直接/参数化 `Edge` 拒绝。失败的 `connect!` 调用后，构建器仍可继续使用。这些只是构造/验证检查：消息传递不变，且接受默认耦合本身不会把 stop-gradient 插入 AD。

相关：[[Factor Graphs]]、[[polarity_resolution]]、[[free_energy]]

## LP-011 实现（2026-10-27）

`Edge` 现含 `detach::Bool`。`connect!` 接受全部四个内建耦合。`FactorNode` 含图局部 `freeze` 路径；其旧的三参数构造器仍有效。`factor!` 检查路径语法，梯度/更新入口会根据实际参数检查路径。build/validate 不再拒绝 `isfrozen=true`。上述构造时拒绝的说明对应于 2026-10-26 的选项 2 状态。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与 `test/gradient_couplings.jl`。API、混合 Jacobian、代价与不支持的组合在 [[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。


## 设备冻结掩码（2026-10-27）

`_factor_parameters` 把坐标固定委托给存储特定的辅助器。CPU 保持其先前的推导式；GPUArraysCore 使用广播掩码与冻结项的 `stop_gradient`。这避免了原始静态推断期间 AD 中的宿主标量读取。冻结索引是常量元数据。JLArrays 重放与子集/全量冻结测试位于 `lib/ImplicitLayers.jl/test/device_arrays.jl`；覆盖限制见 [[gradient_couplings]]。

## 参数键与盘（2026-11-02）

每个 `FactorNode` 现带一个参数键 `params`——它读取的 `ps` 与 `st` 的条目：默认为其名字；除非 `factor!(...; params = key)` 把它绑到其他节点。`parameter_keys(g)` 按首次出现次序列出不同键；`LuxCore.initialparameters`、`initialstates` 与 `parameterlength` 每键一个条目，条目来自读取它的第一个节点（`_key_node`）。`tied_factors(g, key)` 列出使用某个键的节点。`build` 调用 `_check_ties`：绑定的节点须有相同因子类型与 `freeze`，且键不能是读取另一键的节点的名字。3、4、5 个参数的 `FactorNode` 构造器把键设为名字，因此手工构建节点的代码不变。

`FactorGraph` 与 `GraphBuilder` 也持有图的盘（`plates.jl`、`plates.md`）。`connect!` 在集合（`GraphBuilder.ports`）中检查重复端口，而非扫描边，因此构建复杂度与边数成线性关系。`show` 现在会将分量都是树的非连通图显示为 "forest"（`_ncomponents`），这是仅共享参数的盘的通常形状；之前显示为 "loopy"。

## 未冻结节点的参数（2026-11-04、LP-023）

`_factor_parameters` 对没有冻结坐标的可学节点直接返回 `ps`。之前它在每条消息上都构建每个参数坐标的偏移树与索引，只为了发现所有坐标都处于活动状态。冻结与不可学节点仍走旧路径。未进行计时。

## 钉住冻结坐标（2026-11-04）

`_pin_coordinates` 与 `_mask_gradient` 曾对每个坐标执行 `i in indices`——即搜索索引向量——因此冻结节点每条消息上坐标固定的复杂度对参数数是二次的。它们现在构建掩码（`_active_mask`，在 AD 外），并由 `_active_indices` 根据冻结规范和参数树形状缓存索引。该进程级缓存会随不同（冻结规范，参数形状）组合的数量增长。`examples/structure_edits.jl` 中（每节点几十个参数）两者没有可测量的差异：带冻结求和时为 192.5 s，不带时为 195.0 s。

## 设备数组（Q7）

Adapt 移动变量、因子与耦合，并重建图的推断缓存，因为缓存的发射计划可能在闭包中捕获原因子。接线、标识符与盘索引矩阵留在宿主。请同时传入随图适配的参数和状态树。

## 图按引用传递（Q57、2026-12-28）

`FactorGraph` 是字段全部 `const` 的 `mutable struct`：没有任何字段可以重新绑定。

过去作为不可变结构体时，每次传递它都会在调用处拷贝到堆（112 字节，含头部为 128 字节），并在运行时分发。在顺序遍历中，这是计划规则调用 `_emit(plan, s, g, …)` 的开销，每条因子 → 变量消息调用一次：计划来自 `g.emit_plans`，即一个存储任意类型值的字典。在路径 A 的 800 步 Kalman 链（7202 个任务）上，`sample_rate = 1` 的 `Profile.Allocs` 在该行观察到 4001 个 `FactorGraph` 对象（500 KiB），占一轮总计 8.59 MiB 中的一部分；改动后减少了 4001 次分配（0.49 MiB）。消息与改动前逐位相同。时间数据见 `bench/path_profiles.md`、"After Q57: the graph"。
