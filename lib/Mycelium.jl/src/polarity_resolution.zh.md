#implementation

> 结构验证和消息极性解析，包括拒绝不受支持的冻结因子。

> 来源：代码：`polarity_resolution.jl`
>
> 理论（CT-ML wiki）：[Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens) · [Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Functor)

实现：Lux 中没有对应的一步——逐消息决定因子往哪个方向跑。理论：
[[Polarity Resolution]]、[[Channels and Polarity]]。

## 规则

```
target channel                              -> Unobserved()
channels with a message (excluding target)  -> Observed()
all other declared channels                 -> Latent()
```

然后 `LenticulumCore.assemble(factor, polarity)` 返回一个透镜，消息就是一次求逆（[[Messages are Inversions]]）。

## 两个真正不同的合法性检查

- **`check_legal`** 检查*边方向*：`Emitting` 边不能为 `Observed()`，`Absorbing` 边不能为 `Unobserved()`。这是**接线**的性质。
- **`supports_polarity`** 检查*因子*：因子能否以这种方式运行？这是**因子**的性质。

方向检查会先触发并指出通道，这对错误质量很重要："edge is `Absorbing`, so
channel `:pred` cannot be `Unobserved`" 说明接线错在哪里；
`supports_polarity` 返回 `false` 则只说明有地方出错。

二者合起来取代了 Lux 的无环限制：Lux `Chain` 良构当且仅当接线是有向无环图（DAG）；
Mycelium 图良构当且仅当每个调度的消息都通过这两项检查。

## `validate`

预检查包括：检查已声明的通道、确保没有孤立因子或变量，以及在多条发射边没有读取者时发出警告。结构验证是可选的，并与 `build` 分开。两者都接受冻结因子：参数驱动会固定选定坐标并保留输入导数。旧的选项 2 拒绝记录在 LP-011 的历史部分。冻结路径在使用时根据实际参数树检查。

## 实现困难

### 1. 缺失的 `channels` 方法被跳过

`validate` 在查询 `LenticulumCore.channels(fn.factor)` 之前先调用
`hasmethod`。没有方法时跳过声明通道检查；已有方法抛出的异常会继续传播。早先声称裸
`try` 会吞掉这些错误的笔记已经过时。要求每个因子声明通道仍是另一项接口决定。

### 2. 每条消息恰好一个 `Unobserved()`

这是刻意的 v0 限制。当因子的求逆耦合多个未观测通道时，分开发送会**丢弃相关性**——这正是
[Remark 16](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens#parallel-composition-is-lax)
的平均场松弛在消息层面的体现，由相同的互信息度量。

推广后的形式是向复合变量发送一个覆盖通道*集合*的联合消息。尚未实现，而且不是疏漏：修复它意味着要决定在哪里为联合信念表示付出代价，这正是
[Composition of Bayesian Lenses](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens#the-chain-rule-bayesian-inversion-is-functorial)
所说的应在图层级暴露、而不是隐藏的决定。

### 3. `NamedTuple{decl}(vals)` 类型不稳定

`decl` 在运行时来自 `LenticulumCore.channels(factor)`，因此极性的类型在调用点对编译器是未知的，尽管构建后它*确实*是具体的。每条消息因此都需要一次动态分发来构造极性。

修复方法是让 `channels` 成为因子类型的编译期属性（例如类型参数，`AbstractLenticulumContainerFactor{factors}` 已经为其子因子这样做），而不是运行时字段。这需要改动 `LenticulumCore`，而且很可能是正确的，因为如果名称是动态得到的，把极性放入类型域的整个论证（[[channels]]）就会被削弱。

**按图缓存（2026-11-12）。**对 `bench/state_scaling.jl` 中链的一次扫描剖析（800 步、2 401 个因子、50 次扫描、8 267 个样本）显示，约四分之一时间用于
`resolve_polarity`。仅用运行时名称构建 `NamedTuple{decl}` 的那一行就占 997
个样本，从 `channels(factor)` 重建 `decl` 占 909 个。`FactorGraph` 现在按因子保存从 `(target, available)` 到极性的 `Dict`，并由锁保护。图及其因子不可变，因此条目不会过期。只保存成功的解析，因此无效键每次调用都会抛出异常。改动后，`resolve_polarity` 占 6 296 个样本中的约 100 个，扫描耗时 14.0 ms，而不是
18.9 ms（5 次中的最优值，同一台机器）。`_rule_message` 中针对极性类型的动态分发仍然存在；上述类型级修复也会消除它。测试：`test/runtests.jl` 中的
"polarity resolution"，它对每个目标以及其他通道的每个子集，将缓存的极性与新计算的 `_resolve_polarity` 比较，输入分别以元组、向量和集合给出。Mistral 评审未发现缺陷；它还检查了图编辑路径、八个任务同时解析，以及穿过 `step!` 的
Zygote 和 ForwardDiff。

**按图计划（2026-11-12，I18 的其余部分）。**有了缓存之后，`_step!` 仍需为缓存未保存的信息逐条消息付出开销：`available_channels` 从 `Vector` 构建 `Tuple`，缓存键是名称元组，`check_legal` 会运行（对极性类型分发、循环边并调用
`supports_polarity`），`_inputs` 按名称查找每条输入的边，而且
`FactorNode` 的每个字段都通过动态 `getproperty` 读取。这些工作所依赖的只有图、边以及哪些输入提供信息。`_step!` 现在在 `g.emit_plans` 中、由同一把锁保护，按（边、因子边中有信息输入的位掩码）保存 `_EmitPlan`：因子、规则、检查过的极性、类型中的输入名，以及输入边。每条消息计算掩码（不分配内存）、查找计划，然后 `_emit` 在除信念外的所有信息都为编译器已知的情况下调用规则。`nothing` 计划对应 `TrivialBelief()` 情形；非法键不保存，每次调用都会抛出异常；超过 64 条边的因子会为每条消息重新制定计划。平均场节点保留旧路径。这并不是上述类型级修复：
store 中的信念仍是类型擦除的，因此每条消息仍需一次进入 `factor_message` 的动态分发，`channels` 仍是运行时属性。

用 `bench/sweep_profile.jl` 测量（T = 800、2 401 个因子、5 次中的最优值、同一台机器）：每次扫描 9.94 ms，而不是 12.02 ms；分配 13.2 MB，而不是 14.6 MB；`_step!`
占 1 367 个剖析样本，而不是 1 686 个。因子自身工作之外剩下的开销，是读取类型擦除的消息（`Message` 上的 `getproperty`，约 100 个样本）以及进入因子的分发。新的有信息输入集合会产生新的 `NamedTuple` 类型，两条路径都只编译一次；一次
临时比较（未保留在仓库中）在 20 通道因子上得到每个新集合相同的编译时间，约为 70 ms，前后一致。测试：`test/emit_plan.jl`，它在随机接线、边方向、store
内容和规则上，将 `step!` 与旧序列（解析、检查、按名收集、调用规则）比较，因子具有 1 到 70 个通道；检查非法计划不会保存；并在一个图上用各自的
store 运行 8 个任务。Mistral 评审未发现缺陷（[[LP-027 Findings of the review of the I18 plans]]）。

### 4. `check_legal` 的错误挑任意通道

`supports_polarity` 返回 `false` 时，错误会点名
`first(unobserved_channels(p))`——即目标——这通常正确，但毕竟只是猜测。因子知道*为什么*拒绝，却无法说明。返回原因（是则为 `nothing`，否则为 `String`）的
`supports_polarity` 会严格更好，而且只是一个小的接口改动。

相关：[[Polarity Resolution]]、[[Channels and Polarity]]、
[[messages]]

## LP-011 实现（2026-10-27）

冻结因子现在在 build 和 validate 中都合法；参数冻结由参数和梯度驱动处理，并保留输入余切。上面描述的 2026-10-26 冻结因子拒绝已成为历史。极性合法性与方向检查保持不变。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、代价和不支持的组合由
[[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 说明。
