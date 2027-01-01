#implementation

> ChainRules 扩展把元数据查询与零缓冲构造登记为离散操作。
>
> 来源：代码：`LenticulumCoreChainRulesCoreExt.jl`、`../src/gaussian_belief.jl`

## 元素类型

`_compute_eltype` 与 `_zeros_like` 的输入决定数值类型与数组族。
其结果与这些输入的数值无关，所以这些辅助器在反向 AD 下
切量为零。

## 被擦除余切的包装（LP-114, LC-L3）

`_unflatten_erased` 的 pullback 接受三种形式的余切：`Tangent{_Erased}`、
其支撑 `NamedTuple` `(tree = Δ,)`，或直接交来的原始树余切。前
两种是被擦除树的盒子，第三种是树自身的余切——当原始树本身是名为
`tree` 的单字段 `NamedTuple` 时，原始余切与盒子有相同
形状。因此 pullback 按原始值判定（`like` 被穿线给
`_erased_cotangent`）：除非原始值是那种形状、或余切比原始值多嵌一层
`tree`（这正是这种原始值被正确装盒的余切的样子；层数经 thunk
计数；Q40 评审），包装才被拆开。原始值
`(tree = [1.0, 2.0],)` 的原始余切 `(tree = [1.0, 2.0],)` 过去被拆成
裸向量并散进零梯度；`test/lp114.jl` 在该原始值与普通树上检查两种
形式。

## 小型 CPU Cholesky 的 pullback（Q28，2026-12-21）

由于 `SmallCholesky` 的分解、求解、求逆与三角求逆改动局部
缓冲区（`../src/small_cholesky.jl`，[[small_cholesky]]），该扩展为
`_small_cholesky_sym`、`_small_cholesky`（`Matrix` 与
`Symmetric`）、`\`、`inv`、`logdet`、`_triangular_inverse`、`_lower_matrix`、`_cholesky_pivots`
及 `SmallCholesky` 上的 `getproperty` 定义了解析的
`ChainRulesCore.rrule` 方法，并把 `_small_isposdef`、`_precision_isproper` 与
`_well_conditioned_cholesky` 标为 `@non_differentiable`。分解 pullback 在
非活动（零/`nothing`）余切上返回 `ZeroTangent()`，在失败的
分解（`check = false`）收到活动余切时抛出 `PosDefException`。`_dense_cotangent` 拆开三角与伴随/转置
包装的结构 `Tangent`（含空的 `Tangent{...}()`），`\`
的 pullback 用 `ProjectTo` 投影 RHS 余切。在
`_SMALL_CHOLESKY_MAX = 24` 的两侧对照 ForwardDiff 测试于
`test/small_cholesky.jl`。
