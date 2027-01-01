#implementation

> 通道的角色、精度与完备支持，列表过大时提供惰性遍历。

> 来源：代码：`channels.jl`
>
> 理论（CT-ML wiki）：[Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

实现：[定义 1](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model) 的 $X / \llbracket c \rrbracket / Y$ 三分，
做成运行时可选的**极性**，并与
[[ImplicitREDDiff]] 的 $P_{in} + P_{out} + P_{latent} = \mathrm{Id}$ 统一。

理论：[[Channels and Polarity]]。

## 映射，重述

| 代码 | AutoBayes | ImplicitREDDiff | 含义 |
|---|---|---|---|
| `Observed()` | $Y$ | $P_{in}$ | 钳制到数据 |
| `Unobserved()` | $X$ | $P_{out}$ | 被推断的；后验在它上面取值 |
| `Latent()` | $\llbracket c \rrbracket$ | $P_{latent}$ | 内部辅助 |

**名字是交叉的。**"Unobserved"正是推断所*输出*的。这一点带
`!!! warning` 写在 `Unobserved` 的 docstring 上，因为它是每个人都会犯
一次的错误。

## 为什么极性在类型里

`Polarity{names,T,R}` 包装两个 `NamedTuple`。`names` 是类型参数意味着

- `select(p, Observed)` 在编译期折叠成一个 `Symbol` 元组；
- `assemble(factor, polarity)` 能返回具体类型的透镜，于是组装好的前向
  核特化，而不是每条消息都经 `Dict` 分派。

`Dict{Symbol,ChannelPolarity}` 更简单，但代价是每条消息每个通道一次
动态分派。既然消息传递是最内层循环，类型域的版本是正确的
默认。代价是图里极性种类很多时的编译时间——要留意。

## 精度：$P = \rho_{in}P_{in} + \rho_{out}P_{out} + \rho_{latent}P_{latent}$

`Polarity` 在指派旁携带一个 `precisions` 的 `NamedTuple`，经
`default_precision` 取默认：`Observed` 为 `Inf`，其余为 `1.0`。两种
构造形式都验证其内容（LP-114, LC-L4）：每个指派值必须是
`AbstractChannelPolarity`，每个精度必须是实数（如 `default_precision`
所产），所以无关值的命名元组不能被存进期待极性的地方。

`Inf` 是*硬*钳制——范畴论的 [cup](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model#copiers-cups-and-caps-remark-8)："这个通道
恰好是数据"。**有限**的 `Observed` 精度是软钳制，而让它可表达正是
要点：带噪观测、退火条件化、扩散采样器的引导强度，都是"我只部分相信的
观测"。只有硬钳制的框架就得为每种情形单设机制。

`ispartition` 目前平凡地为 `true`——`NamedTuple` 表示使通道不可能有
两个极性或没有极性。保留这个命名谓词，因为对应的*全图*一致性检查
（每个变量节点每条消息恰有一个因子断言它为 `Unobserved`，没有矛盾的
钳制）不是平凡的，将来会想用同一个名字。

## 实现中的困难

### 1. `Channel` 遮蔽 `Base.Channel`

在模块内定义 `struct Channel` 是合法的（Julia 只在该绑定已解析为
`Base.Channel` 时报错），并已验证可以加载。但**导出**它会给每个
下游 `using LenticulumCore` 带来歧义。

决定：定义，不导出。以 `LenticulumCore.Channel` 访问或显式导入。
考虑过的备选名——`Port`、`FactorChannel`、`Chan`——都丢掉
[[README]] 的词汇，而词汇比导出的便利更值钱。

### 2. `precision` 改名为 `channel_precision`

`Base.precision(::AbstractFloat)` 存在，所以导出自己的 `precision` 产生
带歧义提示的 `UndefVarError: precision not defined`——测试套件第一次
运行就抓到了。与 `Channel` 不同，`precision` 对这里的概念没有强
主张，改名是便宜的修法。记录下来，否则它看起来像个任意的名字。

### 3. `supports_polarity` 是谓词而非计算——目前

前向核是可逆映射的因子原则上可以*推导*自己支持哪些
极性。由残差 $r_\theta$ 构建的因子可以从
Jacobian 的秩结构推导。两者都未尝试：谓词由因子声明。

保持声明式的理由是合法性不纯粹是数学属性——某个极性可以
在*数学上*可逆而在计算上无望，而因子作者才知道。当有求解器
支撑的因子出现时，期待一个
`supports_polarity(f, p) = rank_condition(...)` 辅助器，而不是接口
的变化。

### 4. 隐通道尚未与可揭示的区分开

[Composition of Open Models](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model#composition-without-integration-definition-4) 把 `reveal` 描述为把
$\llbracket c \rrbracket$ 提升进 $Y$ 的自由重定型。代码里目前没有 `reveal`，
`Latent()` 把"隐藏且将被边缘化"与"隐藏但可取回"混为一谈。两者
代价悬殊。`reveal` 落地时，`Latent` 大概应拆成
`Latent()` 与 `Revealed()`，或加一个标志。

相关：[[Channels and Polarity]]、[[Open Models and Latent Channels]]、[[Open Models and Latent Channels]]、[[abstract_types]]

## 无需急切列表的完备支持（LP-017）

`supports_polarity` 是权威。可列表时 `supported_polarities` 必须列出每个被
接受的 Observed/Unobserved/Latent 指派及其默认精度；超过规模上限
可以抛出带信息的错误。`polarities(f)` 用谓词惰性过滤笛卡尔积，第一
个通道最快地在 Observed、Unobserved、Latent 之间循环。它不分配
指数级的集合。遍历仍是指数级且类型不稳定：每个指派有自己的
`Polarity` 类型。

`hasnopolarity` 与 `isunidirectional` 默认测试既有列表的零个与一个
条目。带上限的因子重载两者以廉价作答。Mycelium 的 `issink` 委托给
`hasnopolarity`。这些问题不需要计数 API。core 测试
"Lazy polarity enumeration (LP-017)" 检查顺序、默认精度、谓词调用、
20 元处的提前停止、空支集与独立于急切列表的重载。
