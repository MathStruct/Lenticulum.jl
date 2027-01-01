#implementation

> 结构验证与消息极性解析、包括不支持冻结因子的拒绝。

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

然后 `LenticulumCore.assemble(factor, polarity)` 给一个透镜、消息是一次
求逆（[[Messages are Inversions]]）。

## 两个真正不同的合法性检查

- **`check_legal`** 在*边方向*上：`Emitting` 边不可 `Observed()`、
  `Absorbing` 边不可 `Unobserved()`。**接线**的性质。
- **`supports_polarity`** 在*因子*上：它到底能不能这样跑？**因子**的性
  质。

方向检查先触发并点名通道、这对错误质量要紧："edge is `Absorbing`, so
channel `:pred` cannot be `Unobserved`" 说出接线错在哪；
`supports_polarity` 返回 `false` 只说有东西错了。

合起来它们替换 Lux 的无环限制：Lux `Chain` 良构当且仅当接线是 DAG；
Mycelium 图良构当且仅当每个调度的消息通过两者。

## `validate`

飞行前检查：声明的通道、无孤立因子或变量、与无读者的多条 emitting 边
的警告。结构验证可选、与 `build` 分开。两者接受冻结因子：参数驱动钉住
选定的坐标并保留输入导数。旧的选项 2 拒绝记录在 LP-011 的历史节。冻结
路径在使用处对实际参数树检查。

## 实现困难

### 1. 缺失的 `channels` 方法被跳过

`validate` 在查 `LenticulumCore.channels(fn.factor)` 前用
`hasmethod`。无方法时跳过声明通道检查；已有方法的异常传播。早先声称裸
`try` 吞掉这些错误的笔记过期了。要求每个因子声明通道仍是单独的接口决
定。

### 2. 每条消息恰好一个 `Unobserved()`

刻意的 v0 限制。因子的求逆耦合多个未观测通道时、分开发送**丢弃相关**
——那是
[Remark 16](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens#parallel-composition-is-lax)
的平均场松弛在消息级出现、由同一互信息度量。

推广是发给复合变量的通道*集合*上的联合消息。未实现、且非疏漏：修它意味
着决定在哪里为联合信念表示付钱、那是
[Composition of Bayesian Lenses](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens#the-chain-rule-bayesian-inversion-is-functorial)
说的应在图级暴露而非隐藏的决定。

### 3. `NamedTuple{decl}(vals)` 类型不稳定

`decl` 运行时来自 `LenticulumCore.channels(factor)`、所以极性的类型在
调用点对编译器未知、尽管建好后它*是*具体的。每条消息因此为构造其极性
付一次动态分发。

修复是让 `channels` 成为因子类型的编译期属性（类型参数、如
`AbstractLenticulumContainerFactor{factors}` 已为其子因子做的）而非运行
时字段。那是 `LenticulumCore` 的改动、而且大概是对的、因为把极性放进类
型域的全部论证（[[channels]]）被动态到达的名字破坏。

**按图缓存（2026-11-12）。**`bench/state_scaling.jl` 的链上一轮的剖析
（800 步、2 401 个因子、50 轮、8 267 个样本）把约四分之一放在
`resolve_polarity`。用运行时名字建 `NamedTuple{decl}` 单在那行就花 997
个样本、从 `channels(factor)` 重建 `decl` 花 909。`FactorGraph` 现在
按因子保持从 `(target, available)` 到极性的 `Dict`、锁后。图与其因子
不可变、所以条目从不过期。只存成功的解析、所以无效键每次调用都抛。改动
后 `resolve_polarity` 取 6 296 个样本中的约 100、轮花 14.0 ms 而非
18.9（5 次的最优、一台机器）。`_rule_message` 中对极性类型的动态分发仍
在；上面的类型级修复也会移除它。测试：`test/runtests.jl` 的
"polarity resolution"、它对每个目标与每个其他通道子集把缓存极性与新算
的 `_resolve_polarity` 比较、给的是元组、向量与集合。由 Mistral 评审
（无缺陷；它还检查了图编辑路径、一次解析八个任务、与穿过 `step!` 的
Zygote 和 ForwardDiff）。

**按图计划（2026-11-12、I18 的其余）。**缓存之后、`_step!` 仍为缓存不
持有的东西逐消息付：`available_channels` 从 `Vector` 建 `Tuple`、缓存
键是名字的元组、`check_legal` 跑（对极性类型的分发、边循环与
`supports_polarity`）、`_inputs` 按名查每条输入的边、且
`FactorNode` 的每个字段经动态 `getproperty` 读。这些都不依赖比图、边与
哪些输入有信息更多的东西。`_step!` 现在在 `g.emit_plans` 中、同一把锁
后、按（边、有信息输入的因子边的位掩码）持有 `_EmitPlan`：因子、规则、
检查过的极性与在其类型中的输入名、及输入边。一条消息算掩码（无分
配）、查计划、`_emit` 以编译器已知除信念外的一切调规则。`nothing` 的
计划是 `TrivialBelief()` 情形；非法的键不存、每次调用抛；多于 64 条边
的因子每条消息重新计划。平均场节点保持旧路径。这不是上面的类型级修复：
store 中的信念仍类型擦除、所以每消息一次进 `factor_message` 的动态分发
仍在、`channels` 仍是运行时属性。

用 `bench/sweep_profile.jl` 测量（T = 800、2 401 个因子、5 次的最优、一
台机器）：每轮 9.94 ms 而非 12.02、分配 13.2 MB 而非 14.6；`_step!`
持 1 367 个剖析样本而非 1 686。因子自己的工作周围剩下的是读类型擦除的
消息（`Message` 上的 `getproperty`、约 100 个样本）与进因子的分发。新
的有信息输入集是新的 `NamedTuple` 类型、两条路径上都编译一次；一次
scratch 比较（未留在仓库）在 20 通道因子上给出每个新集合相同的编译时、
约 70 ms、前后一样。测试：`test/emit_plan.jl`、它在随机接线上把
`step!` 与旧序列（解析、检查、按名收集、调规则）比较——边方向、store
内容与规则、1 到 70 通道的因子；检查非法计划不存；并在一个图上用各自的
store 跑 8 个任务。由 Mistral 评审：无缺陷
（[[LP-027 Findings of the review of the I18 plans]]）。

### 4. `check_legal` 的错误挑任意通道

`supports_polarity` 返回 `false` 时错误点名
`first(unobserved_channels(p))`——目标——通常对但是猜。因子知道它
*为什么*拒绝却无法说。返回原因（是则 `nothing`、否则 `String`）的
`supports_polarity` 严格更好、是个小接口改动。

相关：[[Polarity Resolution]]、[[Channels and Polarity]]、
[[messages]]

## LP-011 实现（2026-10-27）

冻结因子现在在 build 与 validate 中都合法；参数冻结在参数/梯度驱动中、
保留输入余切。上面描述的 2026-10-26 冻结因子拒绝是历史。极性合法性与
方向检查保持不变。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、代价与不支持的组合在
[[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。
