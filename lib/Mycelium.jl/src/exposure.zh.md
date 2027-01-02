#implementation

> `expose(f, names)` 把因子的参数块移进通道，使图变量可以持有一个权重：权重上的先验、权重绑定与对权重的推断成为普通的接线与消息传递。当这些块为点时，该操作是通用的；块上的精确信念需要逐因子方法。

> 来源：代码：`exposure.jl`；线性 Gaussian 方法在顶层 `src/exposure.jl`；测试在顶层 `test/exposure.jl`
>
> 理论（CT-ML wiki）：[Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)

实现 [[L-SPEC-003 Exposed Parameters and Energy Channels]] 的 §1。理论：
[[Unusual Wirings]]、[[Hierarchical Models]] §1。

## 包装器

`ExposedFactor` 持有因子、暴露的参数名、它们的通道名（块可重命名，
`:A => :w`）与块尺寸，并在构造时从 `initialparameters` 读取一次。其通道包括 `f` 的通道，以及每个块对应的一个通道；新增通道的长度为 `length(block)`，携带按列主序排列的 `vec(block)`。其 `initialparameters` 是 `f` 的参数去掉暴露块后的结果，因此图级参数树、冻结与优化器只看到剩下的部分。能量空间与标量化操作会转发给原因子。

消息或自由能走两条路之一：

| 暴露的输入 | 目标 | 执行内容 |
|---|---|---|
| 全部 `DiracBelief` | `f` 的一个通道 | `f` 自己的 `factor_message` / `local_free_energy`，将块替换进 `ps`（§1.1、每个因子） |
| 任意信念、缺失或目标为块 | 任意 | `f` 的 `parameter_message` / `parameter_free_energy`，默认抛出 |

传给 `f` 的极性和消息会按它的视图重命名：自有通道保持原名，暴露通道使用其参数名。`supports_polarity` 在所有块都为 `Observed()` 时接受 `f` 的极性，也接受 `supports_parameter_polarity(f, ·)` 所接受的任何极性；`supported_polarities` 则会在受支持时，为每个块加入以该块为目标的极性。

`uses_cavity` 为 `true`：替换操作会读取暴露边上的输入消息。

在通道总数不超过五个时，`supported_polarities` 列出所有接受的指派；超过五个时抛出异常，这是 L-SPEC-001 允许的，因为每个指派都是独立的 `Polarity` 类型，列出 $3^n$ 个指派就需要编译同样多的类型（六通道时耗时 21.9 秒，Codex 于 2026-10-30 测量）。
`hasnopolarity` 与 `isunidirectional` 的结果精确，它们通过惰性的 `LenticulumCore.polarities` 搜索，并在第一个（分别为第二个）接受的指派处停止；对于自定义钩子，结构性捷径是错误的（Codex，2026-10-30）。如果搜索找不到接受指派，或恰好找到一个，就会访问全部 $3^n$ 个候选，因此这些谓词在多通道因子上很慢。

带有与暴露块同名通道的因子可以被暴露，但仅限于被钳路径：`parameter_message` 在同一个命名空间中处理通道和暴露参数，因此信念路径会拒绝这种情况。信念规则会读取更多参数名的因子会自行检查这些名称（`GaussianFactor` 会在该路径拒绝名为 `:A` 或 `:b` 的通道；`:noise` 没有问题）。

## 它做不到什么

- **近似消息。**没有这三个方法的因子在其块上只支持点，不存在 Laplace 或采样回退。因此每个结果要么精确，要么被拒绝。
- **博弈级转发。**`assemble`、`energy`、`free_energy` 与 `entropy` 尚未为包装器定义；该包装器用于图。
- **嵌套块。**只有 `ps` 的顶层数组条目可被暴露，因此 Lux 网络的权重（嵌套 `NamedTuple`）目前无法暴露。
- **穿过暴露的梯度。**图梯度驱动（LP-002、LP-011）未在暴露因子上测试。

## 困难

- 边为 `Bidirectional()` 的被钳权重仍会在树的外向传递中收到一条消息；如果输入不确定，该消息是双线性的并会抛出异常。被钳块应像数据一样接线，使用 `Absorbing()`。
- 叶预测会添加一个因子，其输出没有传入消息；因子信念仍积分为一，因此树的 Bethe 自由能保持为 $-\log p(y)$（已测试）。

## 设备数组（Q7）

Adapt 移动被包装的因子。暴露的参数名、通道与形状是宿主元数据。

数组值的 Dirac 钳制会在原有存储内复制并重塑。在没有该副本时（Q41，直到 2026-12-22），Enzyme 会拒绝暴露因子的 `local_free_energy`：钳制的常量内存位于活动参数之间（AD 矩阵的 `local_free_energy/ExposedFactor` 行、慢速层级）。
