# ImplicitSolvers

ImplicitSolvers 提供线性求解、求根，以及隐函数伴随所用的线性方程组。求解返回一个解和一个
`SolverReport`；报告中的残差是返回迭代点处的原始欧几里得范数。

```julia
using ImplicitSolvers

u, report = solve_root(u -> u .- cos.(u), [0.5], Picard(damping=0.5))
A = [2.0 1.0; 0.0 3.0]
x, report = linsolve(v -> A * v, [1.0, 2.0], GMRES())
```

重复求解同样规模、相同元素类型的问题时，请使用缓存。

```julia
using CommonSolve: init, solve!   # ImplicitSolvers 不再导出它
using ImplicitSolvers: reinit!    # 未导出：Mycelium 导出自己的
cache = init(LinearSystem(A, [1.0, 2.0]), GMRES())
x, report = solve!(cache)
saved = copy(x)
reinit!(cache; b=[2.0, 1.0])
x, report = solve!(cache)
```

每次 `solve!` 都覆写同一个解缓冲区，并从配置的 `u0` 或零开始。`solve(LinearSystem(A, b), alg)` 返回使用新缓存求得的解。对于会写入第一个参数的动作使用 `InPlace(f!)`，对于以 `P` 求解的预条件子使用 `Ldiv(P)`，对于 `I - J'` 的作用使用
`FixedPointOperator(vjp)`。`eltype` 关键字设置工作区精度。

`Tolerance(; atol, rtol)` 在求根时使用迭代点范数，在线性方程组中使用右端项范数。`DenseSolve` 使用宿主分解，设备输入也不例外。GMRES 将向量运算保留在输入数组的后端上，仅将小型 Krylov 最小二乘问题的存储放在宿主。它支持实方程组和复方程组。近似逆动作分别通过 `left=v -> M*v` 和
`right=v -> N*v` 传入。`adjoint_solve` 和 `fixed_point_adjoint` 上的相同关键字会对这些辅助函数所求的方程组应用预条件。每轮结束后，GMRES 用原始算子检查
`norm(b - A*x)` 并报告该残差。
`MINRES(; maxiters = 200)` 针对 Hermitian 方程组（包括实对称不定方程组）使用短递推，同样检查真实残差。

加载 `Krylov` 后，可将 [`KrylovJL`](@ref) 与 `:gmres`、`:minres` 或 `:cg` 搭配使用。该后端接受以近似逆动作或矩阵形式给出的预条件子。`ldiv=true` 时，它接受通过 `ldiv!` 应用预条件子的对象。
MINRES 和 CG 使用 Hermitian 正定左预条件子。报告对三种方法都使用真实原始残差。Krylov.jl 0.10
要求 Krylov 工作区为浮点类型。该扩展为后端求解剥离 ForwardDiff 对偶数，并单独计算切量修正。

[`solve_columns`](@ref) 用
[`NewtonDescent`](@ref) 或 [`TrustRegion`](@ref) 求解相互独立的根方程。调用者提供每列的残差和尺度，以及 Newton 方程组，或信赖域的效益函数、模型和稳定性检验。每列返回一个 `SolverReport` 和一个稳定性标志。

ForwardDiff 可以微分求解器经过的步骤。若原始根作为初始猜测给出，零步求解返回初始猜测的切量。使用伴随辅助函数，并结合调用者提供的 Jacobian 乘积和参数导数，计算隐式方程的敏感度。

## API

```@index
Modules = [ImplicitSolvers]
```

```@autodocs
Modules = [ImplicitSolvers]
```
