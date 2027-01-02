#implementation

> 每个查询都返回一个根，而仅凭根本身无法知道对它检查了什么。`query_report` 回答查询、运行包的诊断，并把每项属性记录在 `checks::Vector{PropertyCheck}` 中，状态为 `:verified`、`:violated`、`:unknown` 或 `:inapplicable`，同时记录其方法、容差、证据来源、假设和原因。功能 P11 和 Q63。

> 来源：代码：`lib/LenticulumCore.jl/src/checks.jl`、`report.jl`、`answers.jl`（`implicit_roots`、`round_trip`、`ridge_residual`）、`coverage.jl`、`implicit.jl`（`_adjoint_solve` 的奇异性测试）、`krylov.jl`（`_lambda_min`）；测试：`test/runtests.jl`（"query report: what an answer can be trusted for (P11)"）、`test/q63_report_checks.jl`
>
> 理论：[[Open Problems in Implicit Diffusion Learning]]（T1、T4、T5）· [[LP-127 Production readiness and compositional learning]] #4 · [[implicit]] §5 · [[coverage]] · [calibration](https://github.com/MathStruct/Lenticulum.jl/blob/master/lib/VariationalDiffusion.jl/examples/calibration.md) "Remedies"

## 1. 报告什么

每个 `QueryReport` 都在 `r.checks` 中记录八个 `PropertyCheck`（通过 `property_checks`、`property_check`、`property_status`、`all_verified`、`has_violations`、`properties_with_status` 读取），并保留旧版 `r.flags` 向量：

| 属性 | 旧版标志 | 已验证 | 已违反 | 未知 | 不适用 |
|---|---|---|---|---|---|
| `:converged` | `:not_converged` | `sol.converged` 且状态/残差有限（若为调用方提供的 `solution`，还要求计算出的自由残差满足 `<= tol * (1 + ||z||)`） | `!sol.converged`，或调用方 `solution` 不满足残差界 | 状态/残差非有限 | — |
| `:stable` | `:unstable` | `sol.stable` 且 `λ_min(sym J_FF) > 0`（稠密情形，或 `KrylovSolve` 且 `nfree <= lanczos`，或求解器在提供 `generators` 时进行跨轨道检查） | `!sol.stable`，或计算得到的 `λ_min <= 0` | 非有限 `λ_min`、`KrylovSolve` 且 `nfree > lanczos`，或调用方 `solution` 提供 `generators` | — |
| `:unique` | `:other_roots` | `require_unique` 且全部坐标被钳制，或找到单个根且有 ≥ 2 个互异收敛起点（无 `generators`） | `require_unique` 且找到多个互异稳定根/轨道 | `require_unique` 但互异收敛起点 < 2 个、`generators` 下轨道 ≤ 1 个，或答案不匹配/未收敛 | `!require_unique`（默认） |
| `:lowest_energy` | `:not_lowest` | 有能量、有自由坐标、答案收敛且稳定、能量有限、≥ 2 个互异收敛起点、没有更低的根 | 另一个找到的根的查询能量比答案低，相对差值 > √ε | 能量非有限、答案不是根、没有根或互异收敛起点 < 2 个 | 无能量或无自由坐标 |
| `:conditioning` | `:ill_conditioned` | 稠密 `cond₁(J_FF) * eps(T) < 1e-2`（无 `generators`） | 稠密 `cond₁(J_FF) * eps(T) >= 1e-2` 或非有限 | `KrylovSolve`（无法估计 `cond₁`）或给定 `generators` | 无自由坐标 |
| `:round_trip` | `:round_trip` | 有限距离 `<= round_trip_tol` | 非有限距离，或 `> round_trip_tol` | 求解未收敛/不稳定，或有限距离且 `round_trip_tol === nothing` | 无硬钳制 |
| `:ridge` | `:off_ridge` | 稠密有限距离 `<= ridge_tol`（无 `generators`） | 非有限距离，或 `> ridge_tol` | 求解未收敛/不稳定、`KrylovSolve`、给定 `generators`，或有限距离且 `ridge_tol === nothing` | 无自由坐标 |
| `:coverage` | `:atypical` | 给定 `reference`、`!cov.flagged`、`p` 有限，且 `n_scores / (1 + ncal) < alpha` | 给定 `reference` 且 `cov.flagged` | `reference === nothing`、`p` 非有限，或校准集太小，无法在 `alpha` 下拒绝 | — |

## 2. 从 `trusted` 迁移

`trusted(r)`（`isempty(r.flags)`）作为旧版谓词保留，以兼容旧代码，但存在 [[LP-127 Production readiness and compositional learning]] #4 指出的两个结构性盲点：

1. **未检查的属性可能看起来已通过。**在缺少 `reference`、`round_trip_tol` 或 `ridge_tol` 中的任何一项时，或在 `KrylovSolve` 下（没有 `cond₁` 或脊检查），只要没有其他旧版标志触发，`r.flags` 就可能保持为空，使 `trusted(r)` 返回 `true`。在 Q63 下，这些属性为 `:unknown`，而 `all_verified(r)` 返回 `false`。注意，没有 `reference` 时，或在 `KrylovSolve` 下只要还有任意坐标是自由的，或在适用这些检查却未设置 `round_trip_tol`/`ridge_tol` 时，`all_verified(r)` 都不可能为 `true`。
2. **多个有效根过去看起来像失败。**多值关系（如圆环）会把 `:other_roots` 放入 `r.flags`，即使每个分支都有效，也会使 `trusted(r)` 返回 `false`。Q63 下，除非调用方传入 `require_unique = true`，`:unique` 为 `:inapplicable`。

| 旧写法 | Q63 替代写法 |
|---|---|
| `trusted(r)`（严格，无未检查空隙） | `all_verified(r)` |
| 针对所选检查子集使用 `trusted(r)` | `all_verified(r, (:converged, :stable, :conditioning))` |
| 检查是否有任何检查失败 | `has_violations(r)` / `properties_with_status(r, :violated)` |
| 找出未检查的项目 | `properties_with_status(r, :unknown)` |
| 检查单个属性及其证据/假设 | `property_status(r, prop)` / `property_check(r, prop)` |
| 要求根唯一 | `query_report(...; require_unique = true)`，然后使用 `property_status(r, :unique)` 或 `all_verified(r)` |

## 3. 设计决策

1. **一条记录，明确假设。**每项检查都记录 `method`、`tolerance`、`evidence`、`assumptions` 和 `reason`。有限多起点搜索（`:unique`、`:lowest_energy`）会跟踪互异的收敛起点（因此重复起点、`spread = 0` 或未收敛的尝试会保持 `:unknown`），并在 `assumptions` 中记录：有限多起点搜索不能证明全局唯一性或全局最优性。
2. **奇异性测试与拉回相同。**`:conditioning` 使用 `_near_singular`，它与 `implicit_pullback` 共享，因此 `:conditioning => :verified` 表示稠密拉回不会因条件数而拒绝该答案。
3. **未设置的容差保持 `:unknown`，无效容差会抛出异常。**`unique_tol`、`round_trip_tol` 和 `ridge_tol`（若给定）必须有限且非负，`alpha` 必须位于 `(0, 1)`。若调用方未提供 `round_trip_tol` 或 `ridge_tol`，有限距离保持 `:unknown`，而非有限距离（反向没有稳定根，或法曲率非正）为 `:violated`。
4. **检查调用方提供的解，而不是盲目信任。**`query_report(...; solution)` 会计算自由残差和 `λ_min(sym J_FF)`，因此矛盾的标志（例如把非根或鞍点声称收敛/稳定）会报告为 `:violated` 或 `:unknown`。
5. **`:unique` 需要调用方的明确意图。**多值关系是一等公民；只有 `require_unique = true` 时，多个有效根才违反 `:unique`。

## 4. 它做不到什么

- 它不证明全局唯一性或全局最优性：`implicit_roots` 只搜索有限多个起点。
- `KrylovSolve` 下没有脊残差或条件数（两者都保持 `:unknown`；当 Lanczos 步数少于自由维数时，`:stable` 也保持 `:unknown`）。
- 提供 `generators` 时不做跨轨道条件数或脊检查（`:conditioning`、`:ridge` 和单轨道 `:unique` 保持 `:unknown`）。
- 没有能量阈值，没有退火。

## 5. 困难

Mistral 对 P11 的评审发现四个标志的含义与文档字符串不符（[[LP-031 Findings of the review of the query report]]）：ε 取自状态而非 $J_{FF}$，rank 被用于能量（两次），以及没有容差时 `Inf` 往返不会被标记。Codex 和 Claude 对 Q63 的评审（[[LP-128 Findings of the reviews of Q63]]）发现了矛盾的调用方解、重复/不收敛的起点、样本量不足的共形校准集、高维鞍点上不完整的 Krylov Lanczos 界、`generators` 的交互作用、`NaN` 能量和容差，以及迭代器/对偶输入回归。Q63 将检查构造器保留在 `_query_checks` 背后，使 `query_report` 仍处于现有 JET 预算（`<= 20`）内，并新增零个类型审计例外。

## 6. 怎么测试

- `test/runtests.jl` 中的闭式 P11 检查（"query report: what an answer can be trusted for (P11)"）。
- `test/q63_report_checks.jl` 中的 Q63 属性状态测试：缺少 `reference`、校准集样本量不足、未设置 `round_trip_tol`/`ridge_tol`、无效容差（`NaN`、`Inf`、`< 0`、`alpha` 超出 `(0, 1)`）、`KrylovSolve` 没有 `cond₁`/脊检查以及在高维鞍点上（`nfree > lanczos`）、`require_unique = false` 与 `true` 下的多个有效根、`nstarts = 0`、`spread = 0`、重复 `starts`、不收敛的起点、过滤后的迭代器 `starts`、`ForwardDiff.Dual` 容差、`rank == 0` 的自定义起点、对称性 `generators`、`NaN` 能量、全钳制和纯软查询、非能量预测器、矛盾的调用方解，以及与 `trusted` 的显式迁移对比。
- 未测试：真实折叠上的 `:ill_conditioned`（只有共享的 `_near_singular` 规则在数值上经过测试）、非保守训练网络，以及 Float32 网络下 `:lowest_energy` 的 $\sqrt\epsilon$ 裕度。
