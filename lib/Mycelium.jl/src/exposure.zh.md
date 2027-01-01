#implementation

> `expose(f, names)` 把因子的参数块移进通道、使图变量可以持有一个权重：
> 权重上的先验、权重绑定与对权重的推断成为普通的接线与消息传递。块为点
> 时通用；块上的精确信念需要逐因子方法。

> 来源：代码：`exposure.jl`；线性 Gaussian 方法在顶层 `src/exposure.jl`；测试在顶层 `test/exposure.jl`
>
> 理论（CT-ML wiki）：[Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)

实现 [[L-SPEC-003 Exposed Parameters and Energy Channels]] 的 §1。理论：
[[Unusual Wirings]]、[[Hierarchical Models]] §1。

## 包装器

`ExposedFactor` 持有因子、暴露的参数名、它们的通道名（块可重命名、
`:A => :w`）与块尺寸、构造时从 `initialparameters` 读一次。其通道是
`f` 的加上每块一个、长 `length(block)`；通道携带 `vec(block)`、列主
序。其 `initialparameters` 是 `f` 的去掉暴露块、所以图级参数树、冻结与
优化器只看到剩下的。能量空间与标量化被转发。

消息或自由能走两条路之一：

| exposed inputs | target | what runs |
|---|---|---|
| 全部 `DiracBelief` | `f` 的一个通道 | `f` 自己的 `factor_message` / `local_free_energy`、块替换进 `ps`（§1.1、每个因子） |
| 任何信念、缺失、或目标是块 | 任意 | `f` 的 `parameter_message` / `parameter_free_energy`、默认抛出 |

交给 `f` 的极性与消息重命名到它的视图：自己的通道原样、暴露的通道用其参
数名。`supports_polarity` 接受 `f` 的带全部块 `Observed()` 的极性、与
`supports_parameter_polarity(f, ·)` 接受的任何；`supported_polarities`
对每个块加上以该块为目标的极性、被支持时。

`uses_cavity` 是 `true`：替换读暴露边上的进入消息。

`supported_polarities` 列出全部至多五个通道的每个接受的指派；超过则抛
出、如 L-SPEC-001 允许的、因为每个指派是单独的 `Polarity` 类型、列
$3^n$ 个就要编译那么多（六通道 21.9 秒、Codex 测量、2026-10-30）。
`hasnopolarity` 与 `isunidirectional` 精确、由惰性
`LenticulumCore.polarities` 搜索在第一个（分别第二个）接受的指派处停
止；对自定义钩子一个结构性捷径是错的（Codex、2026-10-30）。找不到或恰
找到一个的搜索访问全部 $3^n$ 个候选、所以这些谓词对多通道因子慢。

带与暴露块同名通道的因子可以被暴露、但只在被钳路径上：
`parameter_message` 在一个命名空间中看通道与暴露参数、所以信念路径拒绝
它。信念规则读更多参数名的因子自己检查那些（`GaussianFactor` 在那里拒
绝名为 `:A` 或 `:b` 的通道；`:noise` 没问题）。

## 它做不到什么

- **近似消息。**没有这三个方法的因子在其块上只支持点；无 Laplace 或采样
  回退存在。这保持每个结果精确或被拒绝。
- **博弈级转发。**`assemble`、`energy`、`free_energy` 与 `entropy` 未为
  包装器定义；它是为图的。
- **嵌套块。**只有 `ps` 的顶层数组条目可被暴露、所以 Lux 网络的权重
  （嵌套 `NamedTuple`）还不行。
- **穿过暴露的梯度。**图梯度驱动（LP-002、LP-011）未在暴露因子上测试。

## 困难

- 边为 `Bidirectional()` 的被钳权重仍在树的外向 pass 中收到一条消息、
  且带不确定输入时该消息是双线性的并抛出。像数据一样给被钳块接线、
  `Absorbing()`。
- 叶预测加一个输出无进入消息的因子；因子信念仍积分到一、所以树的 Bethe
  自由能保持 $-\log p(y)$（已测）。

## 设备数组（Q7）

Adapt 移动被包装的因子。暴露的参数名、通道与形状是宿主元数据。

数组值的 Dirac 钳在其原存储内拷贝并重塑。没有该拷贝（Q41、直到
2026-12-22）Enzyme 拒绝暴露因子的 `local_free_energy`：钳的常量内存坐
在活动参数中间（AD 矩阵的 `local_free_energy/ExposedFactor` 行、慢
档）。
