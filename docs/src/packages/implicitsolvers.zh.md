# ImplicitSolvers

ImplicitSolvers 提供线性求解、求根，以及隐函数伴随所用的线性方程组。求解返回一个解和一个
`SolverReport`。其残差是返回迭代点处的原始欧几里得范数。

```julia
using ImplicitSolvers

u, report = solve_root(u -> u .- cos.(u), [0.5], Picard(damping=0.5))
A = [2.0 1.0; 0.0 3.0]
x, report = linsolve(v -> A * v, [1.0, 2.0], GMRES())
```

对同样规模与元素类型的重复求解，请使用缓存。

```julia
using CommonSolve: init, solve!   # ImplicitSolvers 不再导出它
using ImplicitSolvers: reinit!    # 未导出：Mycelium 导出自己的
cache = init(LinearSystem(A, [1.0, 2.0]), GMRES())
x, report = solve!(cache)
saved = copy(x)
reinit!(cache; b=[2.0, 1.0])
x, report = solve!(cache)
```

每次 `solve!` 都覆写同一个解缓冲区，并从配置的 `u0` 或零开始。`solve(LinearSystem(A, b), alg)` 返回一个新建缓存的解。动作写入其第一个参数的用 `InPlace(f!)`；以 `P` 求解的预条件子用 `Ldiv(P)`；`I - J'` 的作用用
`FixedPointOperator(vjp)`。`eltype` 关键字设定工作区精度。

`Tolerance(; atol, rtol)` 对求根使用迭代点范数，对线性方程组使用右端项范数。`DenseSolve` 使用宿主分解，设备输入也不例外。GMRES 把向量运算留在输入数组后端上，只把小型 Krylov 最小二乘问题的存储放在宿主。它支持实与复的方程组。近似逆动作分别以 `left=v -> M*v` 与
`right=v -> N*v` 传入。`adjoint_solve` 与 `fixed_point_adjoint` 上的同样关键字会预条件化这些辅助函数所求解的方程组。GMRES 每轮结束后用原始算子检查
`norm(b - A*x)` 并报告该残差。
`MINRES(; maxiters = 200)` 对 Hermitian 方程组（包括实对称不定方程组）使用短递推。它同样检查真实残差。

加载 `Krylov` 后可用 [`KrylovJL`](@ref) 配 `:gmres`、`:minres` 或 `:cg`。
该后端接受以近似逆动作或矩阵形式给出的预条件子。
当 `ldiv=true` 时，它接受通过 `ldiv!` 施加预条件子的对象。
MINRES 与 CG 取 Hermitian 正定左预条件子。
报告对三种方法都使用真实的原始残差。Krylov.jl 0.10
要求浮点型的 Krylov 工作区。该扩展为后端求解剥离 ForwardDiff 对偶数，并单独计算其切量修正。

[`solve_columns`](@ref) 用
[`NewtonDescent`](@ref) 或 [`TrustRegion`](@ref) 求解相互独立的方程组根。调用者提供每一列的残差与尺度，以及 Newton 方程组或信赖域的效益函数、模型与稳定性检验。它为每一列返回一个 `SolverReport` 与一个稳定性标志。

ForwardDiff 可以对求解器走过的步做微分。在作为初始猜测给出的原始根处，零步求解返回初始猜测的切量。
用伴随辅助函数，配合调用者的 Jacobian 乘积与参数导数，计算隐式方程的敏感度。

## API

```@index
Modules = [ImplicitSolvers]
```

```@autodocs
Modules = [ImplicitSolvers]
```
