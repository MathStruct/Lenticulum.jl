#algorithm #implementation

> 重启的 GMRES 求解一般方阵方程组，MINRES 求解 Hermitian 方程组，稠密 LU 与 Cholesky 处理直接求解。两个 Krylov 求解器均使用所提供的算子作用，并在每轮之后检查真实残差。
>
> 来源：[[Shared Solver Layer]]，D2 与 D4，[[Solver Caches]]；代码：`lib/ImplicitSolvers.jl/src/linsolve.jl`、`lib/ImplicitSolvers.jl/ext/ImplicitSolversForwardDiffExt.jl`、`lib/ImplicitSolvers.jl/ext/ImplicitSolversKrylovExt.jl`、`lib/VariationalDiffusion.jl/src/krylov.jl`；测试：`lib/ImplicitSolvers.jl/test/linsolve.jl`、`lib/ImplicitSolvers.jl/test/device.jl`、`lib/ImplicitSolvers.jl/test/krylov_oracle.jl`、`lib/ImplicitSolvers.jl/test/krylovjl.jl`、`lib/ImplicitSolvers.jl/test/linear_caches.jl`
>
> 理论（CT-ML wiki）：—

GMRES 在当前仿射 Krylov 空间上最小化残差。它通过两遍
Gram–Schmidt 构建 Arnoldi 基，并用 Givens 旋转求解小型最小二乘问题。估计残差可以结束一轮，但收敛与否由更新后迭代点处的真实残差决定。

左近似逆 $M$ 把一轮开始时的残差映射为
$M(b-Ax)$。右近似逆 $N$ 把本轮修正映射回原始坐标。Arnoldi 算子为 $MAN$，省略的任一侧都视为恒等算子。对于左预条件子，轮内估计在轮开始时按
$\lVert M(b-Ax)\rVert/\lVert b-Ax\rVert$ 缩放 D2 界。更新后，用一次原算子乘积重新计算 $b-Ax$，将其范数写入报告，并与尺度为 $\lVert b\rVert$ 的 D2 界比较。因此，达到目标的估计仍可能触发再一次重启。原来的无预条件路径使用与之前相同的乘积。

Arnoldi 分解中止的判据按正交化前的算子乘积作相对度量，因此方程组重缩放不会改变这一检验。奇异的三角步返回该轮已完成列中最优的迭代点。

GMRES 将基保存为后端向量，并通过广播施加更新。只有 Hessenberg 矩阵、旋转和最小二乘右端项是宿主数组。JLArrays 在禁用标量索引的情况下测试向量路径。

稠密求解在宿主上分解。设备上的矩阵整块拷贝到宿主。对于可调用对象，基向量跟随右端项的后端，其像则拷贝到宿主；返回的解也跟随右端项的后端。Cholesky 将正定性和对称性视为调用者的断言。稠密求解拒绝预条件子，使用宿主直接分解。分解成功后，稠密报告的 `iterations = 1`；矩阵含非有限条目或分解失败时为 `0`。此时返回零向量（即使调用方提供了热启动），报告的残差也针对该零向量度量（LP-114
IS-L1；此前失败分支保留起点）。MyceliumLearning 的图伴随据此区分奇异的
$I - D^\top$ 与未达到容差的情形（LP-081）。

复 GMRES 使用共轭内积和酉 Givens 旋转。对于每对 $(a,b)$，旋转的第一行为
$(c,s)=(\overline a,\overline b)/\operatorname{hypot}(|a|,|b|)$，第二行为
$(-\overline s,\overline c)$。它把该对映射为一个实非负对角元，并将其下方的元素变为零。这覆盖了 W1 评审发现 2 中的复对角方程组，以及 W5 oracle 中的复矩阵和函数夹具。预条件残差为零时不作除法，直接结束一轮；真实残差决定求解器是收敛还是停滞。

## MINRES

Paige–Saunders MINRES 在实对称或复 Hermitian 算子（包括不定方程组）的
Krylov 空间上最小化残差。三项 Lanczos 递推使用共轭内积的实部计算三对角矩阵的对角元。每一新列由前两个
Givens 旋转和一个新旋转约化；所得的两个上对角元和对角元再与前两个方向一起给出下一个搜索方向。当前 Givens 旋转既对该方向上的步加权，也更新残差估计。只有当前的 Lanczos 向量、搜索方向和迭代点使用右端项后端上的向量存储。

对于非零右端项，在起始迭代点作一次算子乘积来初始化残差。在每轮结束时，如果估计满足 D2 界，或 Lanczos 分解中止，或步数预算耗尽，求解器会再作一次乘积来检查真实残差。若真实残差未达到该界，只要预算尚存，改变后的迭代点就会以该残差开始新一轮；迭代点不变则判定为停滞。报告分别统计 Lanczos 步数和全部乘积次数，标量决策使用原始值。

MINRES 假设算子具有 Hermitian 对称性；若假设不成立，则由真实残差评判所得迭代点。当前实现只支持无预条件方程组；预条件变体要求预条件子对称正定。

## 分解处的切量

在 ForwardDiff 下，GMRES 和 MINRES 的算术会对 Krylov
迭代点求微分，包括基向量；停机决策使用原始值。若被微分的迭代点满足切量方程组，其 `partial`
按计算结果返回。在精确分解中止处，原始方程组可能在不变
Krylov 空间中收敛，而某个切量需要该空间之外的方向。例如，右端项可以是特征向量，也可以是原始值为零而切量非零的向量。LP-083 的回归测试将两者与
`DenseSolve` 的导数比较。

原始收敛后，ForwardDiff 扩展从已有的残差中提取每个 `partial`。对于方向 $i$，切量残差为

$$
\dot r_i = \dot b_i - \dot A_i x - A\dot x_i.
$$

此检查的 D2 尺度为
$\max(\lVert\dot b_i\rVert, \lVert\operatorname{partials}_i(Ax)\rVert, \lVert Ax\rVert\,\lVert\dot x_i\rVert/\lVert x\rVert)$。已有的乘积 $Ax$ 提供第二个和第三个范数；第三个范数估计
$\lVert A\dot x_i\rVert$，即解处切量方程组右端项的大小。没有这一项时，若切量只来自 $A$（$b$ 为普通值），则
$\operatorname{partials}_i(Ax) = -\dot r_i$，尺度就是残差本身；而在 `atol = 0` 时，过去每次求解都会进行修正（[[LP-084 Findings of the review of P38|LP-084]]）。通过检查的方向只需执行检查所用的广播和归约。对于每个未通过的方向，修正缓存使用相同的算法、容差和预条件子求解
$A\delta_i=\dot r_i$，这些求解的作用会从输出中剥离当前对偶标签。扩展把 $\delta_i$ 加到 $x$ 相应的 `partial` 上；提取和重构都使用后端广播。对于对偶输入，MINRES 在原始值为零的提前退出路径上求值一次乘积，并计入
`nfe`。在复 Arnoldi 分解中止处，Givens 范数直接使用剩余条目的模，因为对零条目的模求微分会在残差检查前引入 NaN `partial`。若缩放后的对偶范数使 MINRES 得到非有限值，它会检查原始向量的范数，以区分零 Lanczos 方向和非有限乘积。

嵌套对偶保留内层标签。扩展先检查内层值的切量，再检查外层
`partial`（包括混合系数）。内层修正可以通过
$\dot A_i$ 改变混合残差，因此会触发一次新的乘积。递归修正求解处理未通过检查的外层 `partial` 的内层标签，即使该 `partial` 的原始值为零。

保留原始迭代点和报告中的原始残差。每次修正都有自己的迭代预算，其工作量计入报告；若某次修正失败，报告状态取第一次失败。该检查只在带对偶值的 Krylov 求解收敛后进行；稠密求解和失败的原始求解直接返回。精度由残差容差和方程组的条件数决定。

## Krylov.jl 后端（P41）

`KrylovJL(:gmres; memory=40, maxiters=200)` 在 `using Krylov` 后选择
Krylov.jl 的重启 GMRES；同一算法类型对 Hermitian
方程组选择 `:minres`，对 Hermitian 正定方程组选择 `:cg`。Krylov.jl 将左右近似逆作用作为其 `M` 和 `N`。矩阵使用
`mul!`，可调用作用则把输出拷入 Krylov.jl 的缓冲区。
`ldiv=true` 时，预条件子直接交给 Krylov.jl 作 `ldiv!`。MINRES
和 CG 只接受 Hermitian 正定左预条件子。

第一次 Krylov 尝试使用原始实类型，其中 `atol` 等于尺度为 $\lVert b\rVert$ 时的 D2 界，`rtol=0`。包装器在每次尝试后计算 $b-Ax$，用其原始范数判定收敛。若残差未达到 D2 界但正在下降，包装器会以剩余迭代预算热启动，再尝试一次。它把 D2 界乘以 Krylov.jl 最终残差估计与真实范数之比，并限制下一个目标不超过上一个。预算尚存时，迭代点不变或残差不下降都会判定停滞。`krylovjl.jl` 中的二维 Jacobi 测试覆盖未包装的 GMRES 的提前停止和热启动后的收敛。

迭代次数来自 Krylov.jl；包装器直接统计算子乘积，因此内部重启、热启动和真实残差检查都计入
`nfe`。工作区跟随向量后端，供每次尝试及同一缓存的后续求解复用。

评审发现了两个困难（[[LP-086 Findings of the review of P41|LP-086]]）。Krylov.jl 的
`cg` 在 $r^\top M r$ 为负或 NaN 时调用 `error`，因此非有限算子乘积会在
GMRES 和 MINRES 报告 `:nonfinite` 的地方抛出异常。包装器在
`CgWorkspace` 上运行 CG，并读取错误后其中保存的残差：非有限时给出最后迭代点处的 `:nonfinite` 报告，有限时（预条件子不正定）给出
`ArgumentError`。`UniformScaling` 预条件子（`I`、`2.0I`）原样传给
Krylov.jl；它既不是矩阵也不是可调用对象，最初被误当作函数。

### Krylov.jl 与 ForwardDiff（P42）

Krylov.jl 0.10.12 要求工作实标量为 `AbstractFloat`。当工作类型带有对偶标签时，包装器会让 ForwardDiff
扩展从算子、右端项和预条件子中剥离该标签；Krylov
扩展本身不依赖 ForwardDiff。普通矩阵保留其存储和原生矩阵乘积；对偶矩阵通过广播剥离标签，可调用对象则从输出中剥离标签。剥离后的方程组使用同一个 `KrylovJL` 方法和
D2 真实残差检查。

包装器把结果提升为带零 `partial` 的工作类型。收敛后，它计算对偶残差，并用 P38 修正每个超出容差的 `partial`。每次剥离会从实对偶以及
`Complex{Dual}` 的两个分量中去掉一个标签；嵌套值则带着内层标签重新进入同一求解器。若数值求解失败，其原因会随提升后的迭代点传播，包装器跳过切量修正。
`ldiv=true` 的对偶输入仍抛出 `ArgumentError`，因为标签剥离作用于预条件子的作用及其值。若预条件子带有对偶，而 `A` 和 `b` 不带（评审的 F1，
[[LP-087 Findings of the review of P42|LP-087]]），该预条件子会在 Krylov.jl 调用内部约化为原始值：解不依赖它，因此其导数为零。这种分解配合 `ldiv=true` 会抛出同样的 `ArgumentError`。

报告的 `iterations` 累计数值求解和每次修正求解的次数。
`nfe` 累计它们的全部算子乘积、数值收敛后计算对偶残差的一次乘积，以及 P38 在该层完成内层修正后刷新该残差时的又一次乘积。可调用对象在零处的初始作用用于发现工作元素类型，也计入 `nfe`；预条件子的施加不计入。报告的残差来自数值求解。`krylovjl.jl` 的 P42 测试用可调用对象的计数器核对这些计数，并把实与复切量与稠密 LU 比较。

## AD 后端矩阵（Q5）

使用 `lib/ImplicitSolvers.jl/test/ad_matrix.jl` 实测。Q11a 缓存会使
MINRES 改动其向量，因此 Zygote 行记录为失败测试。

| 入口 | Zygote | ForwardDiff | Enzyme | Mooncake |
|---|---|---|---|---|
| `linsolve/DenseSolve` | broken: mutation/unsupported construct | pass | broken: mutation/unsupported construct | pass |
| `linsolve/GMRES` | broken: mutation/unsupported construct | pass | broken: mutation/unsupported construct | pass |
| `linsolve/MINRES` | broken: mutation/unsupported construct | pass | broken: mutation/unsupported construct | pass |
| `linsolve/KrylovJL` | broken: mutation/unsupported construct | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `solve_root/Picard` | broken: mutation/unsupported construct (since the Q11b cache) | pass | broken: mutation/unsupported construct | pass |
| `solve_root/Broyden` | broken: differentiates through a solver loop | pass | broken: mutation/unsupported construct | pass |
| `solve_columns/NewtonDescent` | broken: differentiates through a solver loop | pass | broken: mutation/unsupported construct | pass |

DenseSolve 上的 Enzyme 前向模式也会因运行时活跃性错误而失败。仅靠数值一致性不能选择微分规则，具体选择留待 Q6 检查。

这些行通过直接的 DI 梯度检查得到。DifferentiationInterfaceTest 0.11 在存在 JLArrays 时要求其版本不高于
0.3，而设备测试要求 JLArrays 0.5（Q21）；自 Q21 起，仓库没有测试环境使用
DifferentiationInterfaceTest。

拆分前，独立矩阵耗时 5m13s。KrylovJL 和列驱动器通过 `LENTICULUM_SLOW_TESTS=true` 或
`only` 运行。

## 线性缓存

`init(LinearSystem(A, b), alg)` 固定向量后端和工作类型，并预留求解器存储。矩阵方程组将矩阵元素类型和浮点右端项类型提升为共同类型；可调用方程组默认使用后者。显式预条件子也将自己的元素类型加入这次类型提升——矩阵、`UniformScaling` 或 `Ldiv` 分解只要带有对偶，就会加宽算术，使其乘积能够运行（LP-114 IS-M1；内置 GMRES 随后将解的导数按舍入精度报告，而预条件子不会改变该导数——
`krylovjl.jl` 记录了过去会抛出异常的情形）。可调用和就地预条件子不声明元素类型，因此由 ForwardDiff 扩展发现其元素类型。`eltype` 关键字显式设置工作类型。`solve!(cache)` 返回缓存的解向量和一份数值报告。每次调用都覆写同一向量，并从零或配置的 `u0` 出发；要保留解，请拷贝该向量。`reinit!` 接受维度和元素类型相同的新数据；替换算子时，新旧算子的具体类型必须相同。就地修改矩阵后，请把 `A` 传给
`reinit!`，让 DenseSolve 刷新其分解。每个缓存属于一个任务。

GMRES 将 Arnoldi 向量保存在向量后端上一个矩阵的各列中；其 Hessenberg 矩阵、旋转和三角求解留在宿主上。Arnoldi 乘积、双重 Gram–Schmidt 和迭代更新保持原有顺序，内积时按列查看基。非就地作用会通过既有缓存存储获得一个持有所有权的向量，因此准备好的 DifferentiationInterface 回调看到的是它准备时的向量类型（ImplicitLayers LP-002）。右预条件子作用于从零出发的修正，该修正加到当前迭代点后再检查真实残差。MINRES 轮换使用其
Lanczos 向量和更新向量。两个方法都在一轮内单独保留上一个迭代点，因此出现非有限乘积时能够返回最后接受的迭代点。

DenseSolve 在设置算子时分解宿主上的矩阵副本；可调用算子在每个坐标向量上求值一次，以填充该副本。只修改右端项时复用分解。设置可调用算子后的第一份报告把坐标向量上的算子作用计入工作量。Julia 1.13 上，稠密 LU 在算子变化时复用其主元存储；Julia 1.12 上，重新分解复用矩阵并新建主元。KrylovJL 保留 Krylov.jl 的工作区，并在单独的缓冲区检查真实残差；对于对偶方程组，它以剥离后的类型运行 Krylov.jl，并在对偶结果中修复切量。

矩阵使用 `mul!`。`InPlace(f!)` 表示显式就地作用，
`Ldiv(P)` 表示由 `ldiv!` 实现的逆作用。求解器在确认工作类型能表示非就地乘积后拷贝这些乘积；这类回调仍分配自己的输出。`FixedPointOperator(vjp)`
把 Jacobian 伴随作用施加进缓冲区，并从输入中减去该作用。ForwardDiff 为修正求解使用单独的剥离工作区；嵌套对偶在计算外层修正前修复内层解。

MINRES 沿用其无预条件递推。求根求解器也有缓存（Q11b，`roots.md`）；列求解器保持接口不变。

## 复数求解（LP-113）

ForwardDiff 的复 GMRES 旋转由两个条目的模的平方构成缩放范数，因此原始值为零的条目不会引入 NaN 导数。`LP-113 IS-H1`
将实部和虚部 `partial` 与稠密求解比较。稠密 Cholesky 对复输入使用 Hermitian 包装，以便正确处理存储三角元素的共轭。非 Hermitian 复矩阵（例如复对称矩阵）仍会被拒绝：分解失败、`x = 0`，报告不是 `:converged`；没有该防护时，按其中一个三角作 Hermitian 读取会完成分解，并返回调用者从未传入的矩阵的解（GLM 对
Q29 的评审）。`LP-113 IS-H3` 将复 HPD 和实 SPD
求解与稠密参考比较，并检查对 `[2 im; im 2]` 的拒绝。
