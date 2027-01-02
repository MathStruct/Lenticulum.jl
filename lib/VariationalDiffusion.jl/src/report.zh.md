#implementation

> 每个查询返回一个根，而仅凭根本身无法判断它在多大程度上可信。`query_report` 回答查询，并对答案运行包中已有的检查：求解器自己的标志、从其他起点到达的根、自由坐标 Jacobian 的条件数、往返、脊残差，以及在有数据时覆盖率。失败项以 flags 列出。功能 P11。

> 来源：代码：`report.jl`、`answers.jl`（`implicit_roots`、`round_trip`、`ridge_residual`）、`coverage.jl`、`implicit.jl`（`_adjoint_solve` 的奇异性测试）、`krylov.jl`（`_lambda_min`）；测试：`test/runtests.jl`、测试集 "query report: what an answer can be trusted for (P11)"
>
> 理论：[[Open Problems in Implicit Diffusion Learning]]（T1、T4、T5）· [[implicit]] §5 · [[coverage]] · [calibration](https://github.com/MathStruct/Lenticulum.jl/blob/master/lib/VariationalDiffusion.jl/examples/calibration.md) "Remedies"

## 1. 报告什么

| 检查 | 方式 | 标志 |
|---|---|---|
| 求解 | `ImplicitSolution.converged`、`.stable` | `:not_converged`、`:unstable` |
| 其他起点 | `implicit_roots`，带 `z₀` 周围（含 `z₀` 本身）的 `nstarts` 个随机起点；`rank` 是答案在互异稳定根中的序号，缺席为 0 | 找到多于一个根时 `:other_roots`；关系有能量且某个找到的根的查询能量低于答案的超过相对 $\sqrt\epsilon$ 时 `:not_lowest` |
| 条件数 | 稠密：$\operatorname{cond}_1 J_{FF}$ 与 $\lambda_{\min}(\operatorname{sym}J_{FF})$；`KrylovSolve`：Lanczos 的 $\lambda_{\min}$，无条件数 | $\operatorname{cond}_1 J_{FF}\,\epsilon \ge 10^{-2}$ 时 `:ill_conditioned`，ε 取 $J_{FF}$ 的元素类型 |
| 在关系上 | `round_trip`，仅对收敛且稳定的答案 | 反查询找不到稳定点，或距离超过 `round_trip_tol`（默认无）时 `:round_trip` |
| 在脊上 | `ridge_residual`，余维为自由坐标数，仅对收敛稳定答案与 `DenseSolve`（它形成完整 Jacobian） | 距离为 `Inf`（某法曲率非正）或超过 `ridge_tol`（默认无）时 `:off_ridge` |
| 覆盖率 | 传入 `CoverageReference` 时 `coverage(reference, sol; alpha)` | `coverage` 标记时 `:atypical` |

`trusted(r)` 即 `isempty(r.flags)`。

## 2. 设计决策

1. **一条记录，没有新检查。**每个检查都已存在；缺少的是将它们一起运行并说明哪一项失败的机制。报告不添加自己的启发式。
2. **奇异性测试与拉回使用相同规则。**`:ill_conditioned` 使用 `implicit_pullback` 拒绝答案时的同一规则（`_near_singular`，现在两者共享），因此没有该标志的报告意味着穿过答案的梯度在数值上存在。
3. **有限的往返距离只按调用方的容差判断。**返回途中没有稳定点时永远会被标记。距离以数据为单位，校准基准表明，在关系平行于被钳坐标的真根上它也会失败（`calibration.md` "Remedies"，第 3 点）。默认容差会隐含对数据尺度的假设，而库不能作出这一假设。脊距离同理，原因相同。
4. **`:not_lowest` 按能量，且只在有能量时。**比较的是答案与各根的查询能量，不是排名：答案可能不在根集合中，并列的根无特定次序（LP-031）。没有能量时，`implicit_roots` 按发现的次序排根，没有任何东西说明哪个更可信。
5. **`:other_roots` 是标志，不是答案的失败。**多值关系（给定 $x$ 查 $y$ 的圆）有多个正确答案；标志说答案是多个之一，需要单值的调用方必须知道这一点（T1）。`implicit_mixture` 返回全部根。

## 3. 它做不到什么

- 它不会找出每个根：`implicit_roots` 没有保证，因此 `:other_roots` 的缺席不是唯一性的证明。
- `KrylovSolve` 下没有脊残差：它需要完整 Jacobian。
- 没有能量阈值，没有退火。
- 条件数不是以无矩阵方式计算的。

## 4. 困难

Mistral 的评审发现四个含义与文档字符串所述不同的标志（[[LP-031 Findings of the review of the query report]]）：ε 取自状态而非 $J_{FF}$（因此 Float32 状态搭配
Float64 精度时，在拉回能够工作的地方仍被标记）、rank 被用于能量（两次），以及没有容差时 `Inf` 往返未被标记。需要了解的成本是：约 `nstarts + 3` 次求解（答案、各起点、往返），另加一个 Jacobian 块；`DenseSolve` 下再加用于脊残差的完整
Jacobian，以及覆盖率得分。

## 5. 怎么测试

在存在闭式处用闭式（`test/runtests.jl`，上述测试集）：

- 单个 Gaussian：一个根，$J_{FF} = \kappa + \rho^2$，因此
  $\operatorname{cond}_1 = 1$，且 $\lambda_{\min} = \kappa + 4$ 到 $10^{-10}$；
  Lanczos 值一致到 $10^{-8}$；往返将钳制 $x = 0.3$ 映射到切片模式
  $x = 0$，标志随容差变化；
- 圆环：给定 $x$ 查 $y$ 有两个根，标记为 `:other_roots`，没有其他标志；查询
  $x = 1.3$ 标记为 `:round_trip`，带覆盖率参考时为 `:atypical`，环上的答案则不是；查询 $x = 1.3$ 的脊距离超过 0.25，仅在提供 `ridge_tol` 时标记为
  `:off_ridge`；在顶部（$x = 0$），往返会标记一个真根，而脊残差不会；
- 权重为 0.8 和 0.2 的两个分量：从较轻分量附近的起点出发，答案的 rank 为 2 并带
  `:not_lowest`；从较重分量出发则 rank 为 1；答案不在根中（rank 0）时仍为
  `:not_lowest`；等权且答案第二个被找到时则不是；
- Float32 状态搭配 Float64 精度，$\operatorname{cond}_1 \approx 6\cdot10^7$：没有 `:ill_conditioned`，拉回可以运行；反查询没有稳定点：即使没有容差也有
  `:round_trip`；
- 给定一个未收敛、不稳定的解：两个标志，没有往返；不可达到的容差会给出
  `:not_converged`。

未测试：真实折叠上的 `:ill_conditioned`（只有共享规则在数值上被测试）、非保守网络，以及 Float32 网络下 `:not_lowest` 的 $\sqrt\epsilon$ 裕度。

Krylov 报告以其算术的原始类型探测自由块。

往返与脊标志包含任何非有限距离，无论是否提供有限距离容差。
