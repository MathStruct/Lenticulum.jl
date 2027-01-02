#implementation

> ChainRules 扩展把元数据查询与零缓冲构造注册为独立操作。
>
> 来源：代码：`LenticulumCoreChainRulesCoreExt.jl`、`../src/gaussian_belief.jl`

## 元素类型

`_compute_eltype` 与 `_zeros_like` 的输入决定数值类型与数组族。其结果与这些输入的数值无关，所以这些辅助器在反向 AD 下的切向量均为零。

## 被擦除余切的包装（LP-114, LC-L3）

`_unflatten_erased` 的 pullback 接受三种形式的余切：`Tangent{_Erased}`、其底层 `NamedTuple` `(tree = Δ,)`，或直接传入的原始树余切。前两种是被擦除树的包装，第三种是树自身的余切——当原始树本身是名为
`tree` 的单字段 `NamedTuple` 时，原始余切与包装的形状相同。因此 pullback 根据原始值判定（`like` 会传递给
`_erased_cotangent`）：仅当原始值不属于那种形状，或余切比原始值多嵌一层
`tree` 时，才拆开包装；正确装盒后的这种原始值的余切正是多嵌一层（计算层数时会先展开 thunk；Q40 评审）。原始值
`(tree = [1.0, 2.0],)` 的原始余切 `(tree = [1.0, 2.0],)` 过去会被拆成裸向量，再填入零梯度；`test/lp114.jl` 在该原始值和普通树上检查两种形式。

## 小型 CPU Cholesky 的 pullback（Q28，2026-12-21）

由于 `SmallCholesky` 的分解、求解、求逆与三角矩阵求逆会修改局部缓冲区（`../src/small_cholesky.jl`，[[small_cholesky]]），该扩展为
`_small_cholesky_sym`、`_small_cholesky`（`Matrix` 与
`Symmetric`）、`\`、`inv`、`logdet`、`_triangular_inverse`、`_lower_matrix`、`_cholesky_pivots`
及 `SmallCholesky` 上的 `getproperty` 定义了解析式
`ChainRulesCore.rrule` 方法，并把 `_small_isposdef`、`_precision_isproper` 与
`_well_conditioned_cholesky` 标为 `@non_differentiable`。当余切非活动（零/`nothing`）时，分解 pullback 返回 `ZeroTangent()`；若失败的分解（`check = false`）收到活动余切，则抛出 `PosDefException`。`_dense_cotangent` 拆开三角矩阵及伴随/转置包装器的结构 `Tangent`（含空的 `Tangent{...}()`），`\`
的 pullback 用 `ProjectTo` 投影右端余切。已在
`_SMALL_CHOLESKY_MAX = 24` 的上下两侧与 ForwardDiff 对照测试，测试位于
`test/small_cholesky.jl`。
