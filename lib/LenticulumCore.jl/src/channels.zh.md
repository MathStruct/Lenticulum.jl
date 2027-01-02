#implementation

> 通道的角色、精度与完备支持，列表过大时提供惰性遍历。

> 来源：代码：`channels.jl`
>
> 理论（CT-ML wiki）：[Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

这里实现了[定义 1](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model) 中的 $X / \llbracket c \rrbracket / Y$ 三分法：将其作为运行时可选择的**极性**，并与 [[ImplicitREDDiff]] 的 $P_{in} + P_{out} + P_{latent} = \mathrm{Id}$ 统一。

理论：[[Channels and Polarity]]。

## 映射，重述

| 代码 | AutoBayes | ImplicitREDDiff | 含义 |
|---|---|---|---|
| `Observed()` | $Y$ | $P_{in}$ | 钳制到数据 |
| `Unobserved()` | $X$ | $P_{out}$ | 被推断的；后验在它上面取值 |
| `Latent()` | $\llbracket c \rrbracket$ | $P_{latent}$ | 内部临时量 |

**这里的命名是交叉对应的。**"Unobserved"正是推断所*输出*的。这一点已在 `Unobserved` 的文档字符串中用 `!!! warning` 标注，因为每个人都会犯一次这个错误。

## 为什么极性在类型里

`Polarity{names,T,R}` 包装两个 `NamedTuple`。由于 `names` 是类型参数，

- `select(p, Observed)` 在编译期折叠成一个 `Symbol` 元组；
- `assemble(factor, polarity)` 能返回具体类型的透镜，因此组装好的前向核会特化，而不是每条消息都经 `Dict` 分派。

`Dict{Symbol,ChannelPolarity}` 更简单，但代价是每条消息的每个通道都有一次动态分派。既然消息传递是最内层循环，将极性放在类型中的版本是更合适的默认选择。代价是图里极性种类很多时的编译时间——要留意。

## 精度：$P = \rho_{in}P_{in} + \rho_{out}P_{out} + \rho_{latent}P_{latent}$

`Polarity` 在指派旁携带一个 `precisions` 的 `NamedTuple`，通过 `default_precision` 取得默认值：`Observed` 为 `Inf`，其余为 `1.0`。两种构造形式都验证其内容（LP-114, LC-L4）：每个指派值必须是 `AbstractChannelPolarity`，每个精度必须是实数（如 `default_precision` 所返回），因此无关值的命名元组不能存进需要极性的位置。

`Inf` 是*硬*钳制——范畴论的 [cup](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model#copiers-cups-and-caps-remark-8)："这个通道恰好是数据"。**有限**的 `Observed` 精度是软钳制，能够表达这一点正是关键：带噪观测、退火条件化、扩散采样器的引导强度，都是"我只部分相信的观测"。只有硬钳制的框架就得为每种情形单独设置机制。

`ispartition` 目前恒为 `true`——`NamedTuple` 表示使通道不可能有两个极性或没有极性。保留这个命名谓词，因为对应的*全图*一致性检查（每条消息中，每个变量节点都恰好有一个因子将其断言为 `Unobserved`，且没有矛盾的钳制）并非平凡，将来也希望沿用这一名字。

## 实现中的困难

### 1. `Channel` 遮蔽 `Base.Channel`

在模块内定义 `struct Channel` 是合法的（Julia 只在该绑定已解析为 `Base.Channel` 时报错），并已验证可以加载。但**导出**它会给每个下游 `using LenticulumCore` 带来歧义。

决定：定义，不导出。以 `LenticulumCore.Channel` 访问或显式导入。考虑过的备选名——`Port`、`FactorChannel`、`Chan`——都会丢掉 [[README]] 的词汇，而词汇比导出带来的便利更重要。

### 2. `precision` 改名为 `channel_precision`

`Base.precision(::AbstractFloat)` 存在，所以导出自己的 `precision` 会产生带歧义提示的 `UndefVarError: precision not defined`——测试套件第一次运行就捕获了它。与 `Channel` 不同，`precision` 与这里的概念没有特别必然的对应关系，因此改名是改动较小的解决办法。之所以记录这一改动，是为了避免它看起来像任意起的名字。

### 3. `supports_polarity` 是谓词而非计算——目前

前向核是可逆映射的因子原则上可以*推导*自己支持哪些极性。由残差 $r_\theta$ 构建的因子可以从 Jacobian 的秩结构推导出支持的极性。两者都未尝试：谓词由因子声明。

保持声明式的原因是，合法性不纯粹是数学属性：某个极性可能在*数学上*可逆，但在计算上完全不现实，而只有因子作者清楚这一点。将来出现由求解器支持的因子时，预期会增加一个 `supports_polarity(f, p) = rank_condition(...)` 辅助函数，而不是改变接口。

### 4. 隐通道尚未与可揭示的区分开

[Composition of Open Models](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model#composition-without-integration-definition-4) 把 `reveal` 描述为把 $\llbracket c \rrbracket$ 提升进 $Y$ 的自由重定型。代码里目前没有 `reveal`，`Latent()` 把"隐藏且将被边际化"与"隐藏但可取回"混为一谈。两者代价悬殊。`reveal` 实现时，`Latent` 可能应拆成 `Latent()` 与 `Revealed()`，或增加一个标志。

相关：[[Channels and Polarity]]、[[Open Models and Latent Channels]]、[[Open Models and Latent Channels]]、[[abstract_types]]

## 无需急切列表的完备支持（LP-017）

以 `supports_polarity` 为准。能够以列表形式枚举时，`supported_polarities` 必须列出每个被接受的 Observed/Unobserved/Latent 指派及其默认精度；超过规模上限时可以抛出说明清楚的错误。`polarities(f)` 用谓词惰性过滤笛卡尔积，第一个通道的取值变化最快，依次遍历 Observed、Unobserved、Latent。它不会分配指数规模的集合。遍历仍是指数级且类型不稳定：每个指派有自己的 `Polarity` 类型。

默认时，`hasnopolarity` 检查现有列表是否有零个条目，`isunidirectional` 检查是否有一个条目。支持数量有上限的因子重载两者，以较低成本回答。Mycelium 的 `issink` 委托给 `hasnopolarity`。这些问题不需要计数 API。核心测试 "Lazy polarity enumeration (LP-017)" 检查顺序、默认精度、谓词调用、元数为 20 时的提前停止、空支持集与不依赖预先构建列表的重载。
