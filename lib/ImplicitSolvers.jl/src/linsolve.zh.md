#algorithm #implementation

> 重启的 GMRES 求解一般方阵方程组，MINRES 求解 Hermitian 方程组，
> 稠密 LU 与 Cholesky 处理直接求解。两个 Krylov 求解器都用
> 所给的算子作用，并在每轮之后检查真实残差。
>
> 来源：[[Shared Solver Layer]]，D2 与 D4，[[Solver Caches]]；代码：`lib/ImplicitSolvers.jl/src/linsolve.jl`、`lib/ImplicitSolvers.jl/ext/ImplicitSolversForwardDiffExt.jl`、`lib/ImplicitSolvers.jl/ext/ImplicitSolversKrylovExt.jl`、`lib/VariationalDiffusion.jl/src/krylov.jl`；测试：`lib/ImplicitSolvers.jl/test/linsolve.jl`、`lib/ImplicitSolvers.jl/test/device.jl`、`lib/ImplicitSolvers.jl/test/krylov_oracle.jl`、`lib/ImplicitSolvers.jl/test/krylovjl.jl`、`lib/ImplicitSolvers.jl/test/linear_caches.jl`
>
> 理论（CT-ML wiki）：—

GMRES 在当前仿射 Krylov 空间上最小化残差。它用两轮
Gram–Schmidt 构建 Arnoldi 基，用 Givens 旋转解小型
最小二乘问题。估计残差可以结束一轮。更新迭代点处的
真实残差决定收敛。

左近似逆 $M$ 把一轮起点的残差映射为
$M(b-Ax)$。右近似逆 $N$ 把本轮修正映射回
原始坐标。Arnoldi 算子是 $MAN$，省略的一侧按恒等作用。左预条件子的轮内估计在轮起点按
$\\lVert M(b-Ax)\rVert/\\lVert b-Ax\rVert$ 缩放 D2 的界。
更新之后，一次原始算子乘积重新计算 $b-Ax$。其范数
进报告，并与以尺度 $\\lVert b\rVert$ 的 D2 界比较。于是
一个达到目标的估计可能触发再一次重启。原始无预条件路径使用与之前相同的乘积。

Arnoldi 分解相对于正交化之前的算子乘积来度量，
这使检验在方程组重缩放下保持不变。奇异的三角
步返回该轮已完成列中最优的迭代点。

GMRES 把基保留为后端向量，用广播施加更新。
只有 Hessenberg 矩阵、旋转与最小二乘右端项是
宿主数组。JLArrays 在禁用标量索引下练习向量路径。

稠密求解用宿主分解。设备上的矩阵被整块拷入。
对可调用对象，基向量跟随右端项的后端，其
像被拷到宿主。返回的解跟随右端项
的后端。Cholesky 把正定与对称当作调用者的
断言。稠密求解拒绝预条件子，用宿主直接分解。
稠密报告在分解成功后 `iterations = 1`，矩阵有
非有限条目或分解失败时为 `0`；此时返回零向量——也替代
所给的热启动——报告的残差对它度量（LP-114
IS-L1；之前失败的分支保留起点）。MyceliumLearning 的图伴随据此区分奇异的
$I - D^\top$ 与未达容差（LP-081）。

复 GMRES 用共轭内积与酉 Givens 旋转。
对每对 $(a,b)$，旋转的第一行是
$(c,s)=(\overline a,\overline b)/\operatorname{hypot}(|a|,|b|)$，第二行是
$(-\overline s,\overline c)$。它把该对映射到一个实非负对角
条目与它下面的零。这覆盖 W1 评审发现 2 的复对角
方程组，以及 W5 oracle 中的复矩阵与函数夹具。
零的预条件残差不做除法即结束一轮。真实残差
决定求解器是收敛还是停滞。

## MINRES

Paige–Saunders MINRES 在实对称或复 Hermitian 算子（含不定方程组）的
Krylov 空间上最小化残差。三项 Lanczos 递推对三对角对角元用
共轭内积的实部。每一新列由前两个
Givens 旋转与一个新旋转约化。所得的两个上对角条目
与对角元从前两个方向给出下一个搜索方向。
当前的 Givens 旋转既加权该方向上的步，也更新
残差估计。只有运行中的 Lanczos 向量、搜索方向与
迭代点用右端项后端上的向量存储。

非零右端项时，起点迭代处的一次算子乘积初始化残差。求解器
在每轮结束时（当估计满足 D2 界、Lanczos 分解或步预算
耗尽时）再用一次乘积检查真实残差。若真实残差
未达界，变更后的迭代点在该残差上开始新一轮，预算允许的话。
不变的迭代点停滞。报告分别计数 Lanczos 步与全部乘积。标量
决策用原始值。

MINRES 假定 Hermitian 对称。若该假定不成立，由
真实残差评判所得迭代点。当前实现只支持
无预条件的方程组。预条件变体需要对称正定的
预条件子。

## 分解处的切量

ForwardDiff 下，GMRES 与 MINRES 的算术对 Krylov
迭代点求微分，包括基向量。停机决策用原始值。当
被微分的迭代点满足切量方程组时，其 partial
按计算返回。在精确分解处，原始方程组可以在一个不变
Krylov 空间中收敛，而某个切量需要其外的方向。两个例子是
特征向量右端项，以及原始值为零而切量非零的
右端项。LP-083 的回归测试把两者与
`DenseSolve` 的导数比较。

原始收敛之后，ForwardDiff 扩展从已经可用的
残差提取每个 partial。对方向 $i$，切量残差是

$$
\dot r_i = \dot b_i - \dot A_i x - A\dot x_i.
$$

此检查的 D2 尺度是
$\\max(\\lVert\dot b_i\rVert, \\lVert\operatorname{partials}_i(Ax)\rVert, \\lVert Ax\rVert\,\\lVert\dot x_i\rVert/\\lVert x\rVert)$。
既有的乘积 $Ax$ 提供第二、三个范数。第三个估计
$\\lVert A\dot x_i\rVert$，即解处切量方程组右端项的
大小：没有它，只在 $A$ 上的切量（普通 $b$）有
$\\operatorname{partials}_i(Ax) = -\dot r_i$，尺度就是
残差本身，而 `atol = 0` 时每次求解都跑修正
（[[LP-084 Findings of the review of P38|LP-084]]）。通过的方向
只需要检查的广播与归约。对每个失败的方向，
修正缓存用同样的算法、容差与预条件子解
$A\\delta_i=\dot r_i$。其作用从输出剥离当前的对偶
标签。扩展把 $\\delta_i$ 加到 $x$ 相应的 partial 上。
提取与重构都用后端广播。MINRES 在对偶输入的零原始
提前退出时求值一次乘积并计入
`nfe`。复 Arnoldi 分解处，Givens 范数直接用
剩余条目的模，因为对零条目的模求微分会在
残差检查前引入 NaN partial。若缩放后的对偶
范数给 MINRES 一个非有限值，它检查原始向量的
范数以区分零 Lanczos 方向与非有限乘积。

嵌套对偶保留其内层标签。扩展先检查内层
值的切量，再检查包括混合系数在内的外层
partial。内层修正可以通过
$\\dot A_i$ 改变混合残差，所以它触发一次新的乘积。递归的修正
求解处理失败外层 partial 的内层标签，即便该 partial 的
原始值为零。

原始迭代点与报告的原始残差保留。每次修正有
自己的迭代预算，其工作量计入报告。若某次
修正失败，第一次失败给出报告的状态。该检查只在
带对偶值的 Krylov 求解收敛之后进行。稠密求解与失败的
原始求解直接返回。精度由残差容差与方程组的条件数决定。

## Krylov.jl 后端（P41）

`KrylovJL(:gmres; memory=40, maxiters=200)` 在 `using Krylov` 之后选择
Krylov.jl 的重启 GMRES。同一算法类型对 Hermitian
方程组选 `:minres`，对 Hermitian 正定方程组选 `:cg`。Krylov.jl 把
左右近似逆作用当作它的 `M` 与 `N`。矩阵用
`mul!`，可调用作用把其输出拷入 Krylov.jl 的缓冲区。
`ldiv=true` 时，预条件子直接交给 Krylov.jl 做 `ldiv!`。MINRES
与 CG 只接受 Hermitian 正定左预条件子。

第一次 Krylov 尝试用等于尺度 $\\lVert b\rVert$ 下 D2 界的
`atol` 与 `rtol=0`，取原始实类型。包装器在每次
尝试后求值 $b-Ax$，用其原始范数判定收敛。若残差
未达 D2 且在下降，包装器以剩余迭代预算热启动
再一次尝试。它把 D2 界乘以 Krylov.jl 最终
残差估计与真实范数之比，并让下一个目标不超过
上一个。预算尚存时，不变的迭代点或不降的
残差停滞。`krylovjl.jl` 中的二维 Jacobi 测试练习
裸 GMRES 的提前停止与热启动后的收敛。

迭代数来自 Krylov.jl。包装器直接计数算子乘积，
所以内部重启、热启动与真实残差检查都计入
`nfe`。工作区跟随向量后端，每次尝试与同一缓存的后续
求解都复用。

评审发现的两个困难（[[LP-086 Findings of the review of P41|LP-086]]）。Krylov.jl 的
`cg` 在 $r^\top M r$ 为负或 NaN 时调用 `error`，所以非有限的算子乘积在
GMRES 与 MINRES 报告 `:nonfinite` 的地方抛出异常。包装器在
`CgWorkspace` 上跑 CG，读取错误后其中保存的
残差：非有限给出最后迭代点处的 `:nonfinite` 报告，有限（预条件子不正定）给出
`ArgumentError`。`UniformScaling` 预条件子（`I`、`2.0I`）原样传给
Krylov.jl；它既非矩阵也非可调用，最初被当成了函数。

### Krylov.jl 与 ForwardDiff（P42）

Krylov.jl 0.10.12 要求其工作实标量是 `AbstractFloat`。
当工作类型带对偶标签时，包装器请 ForwardDiff
扩展从算子、右端项与预条件子剥离该标签。Krylov
扩展不依赖 ForwardDiff。普通矩阵保留其存储与原生
矩阵乘积。对偶矩阵用广播剥离，可调用对象从其输出
剥离标签。剥离后的方程组用同一 `KrylovJL` 方法与
D2 真实残差检查。

包装器把结果提升为带零 partial 的工作类型。
收敛后它计算对偶残差，用 P38 修正每个
超出容差的 partial。剥离每次从实对偶以及
`Complex{Dual}` 的两个分量上去掉一个标签。嵌套值
带着内层标签重新进入同一求解器。若数值求解
失败，其原因随提升后的迭代点传播，包装器跳过切量修正。
`ldiv=true` 的对偶输入仍抛出 `ArgumentError`，因为标签剥离
作用于预条件子的作用及其值。
带 `A` 与 `b` 所不带的对偶的预条件子（评审的 F1，
[[LP-087 Findings of the review of P42|LP-087]]）在 Krylov.jl 调用内部约化为
其原始值：解不依赖它，所以其导数为零。这种
分解配 `ldiv=true` 抛出同样的 `ArgumentError`。

报告的 `iterations` 加上数值求解与每次修正求解。
`nfe` 加上它们的全部算子乘积、数值收敛后
对偶残差的一次乘积，以及当 P38 在该层内层修正后
刷新该残差时的又一次。可调用对象在零处的初始
作用发现工作元素类型，也计入 `nfe`。预条件子的
施加不在此计数内。报告的残差来自
数值求解。`krylovjl.jl` 的 P42 测试用可调用对象的
计数器核对计数，并把实与复切量与稠密 LU 比较。

## AD 后端矩阵（Q5）

用 `lib/ImplicitSolvers.jl/test/ad_matrix.jl` 实测。Q11a 缓存使
MINRES 改动其向量，Zygote 行记录为失败测试。

| 入口 | Zygote | ForwardDiff | Enzyme | Mooncake |
|---|---|---|---|---|
| `linsolve/DenseSolve` | broken: mutation/unsupported construct | pass | broken: mutation/unsupported construct | pass |
| `linsolve/GMRES` | broken: mutation/unsupported construct | pass | broken: mutation/unsupported construct | pass |
| `linsolve/MINRES` | broken: mutation/unsupported construct | pass | broken: mutation/unsupported construct | pass |
| `linsolve/KrylovJL` | broken: mutation/unsupported construct | pass | broken: mutation/unsupported construct | broken: mutation/unsupported construct |
| `solve_root/Picard` | broken: mutation/unsupported construct（自 Q11b 缓存起） | pass | broken: mutation/unsupported construct | pass |
| `solve_root/Broyden` | broken: differentiates through a solver loop | pass | broken: mutation/unsupported construct | pass |
| `solve_columns/NewtonDescent` | broken: differentiates through a solver loop | pass | broken: mutation/unsupported construct | pass |

DenseSolve 上 Enzyme 前向模式也因运行时活动错误失败。数值一致性把微分规则的选择留给 Q6 检查。

这些行用直接的 DI 梯度检查。DifferentiationInterfaceTest 0.11 要求存在时 JLArrays 在
0.3 或以下，而设备测试要求 JLArrays 0.5（Q21）；自 Q21 起仓库没有测试环境使用
DifferentiationInterfaceTest。

拆分前的独立矩阵用时 5m13s。KrylovJL 与列驱动器以 `LENTICULUM_SLOW_TESTS=true` 或
`only` 运行。

## 线性缓存

`init(LinearSystem(A, b), alg)` 固定向量后端与工作类型并
预留求解器存储。矩阵方程组把矩阵元素类型与浮点
右端项类型提升。可调用方程组默认取后者。
显式预条件子把其元素类型加入同一提升——
带对偶的矩阵、`UniformScaling` 或 `Ldiv` 分解会加宽
算术使其乘积能跑（LP-114 IS-M1；自家 GMRES 随后把
解的导数报告到舍入——预条件子改变不了它——
`krylovjl.jl` 记录了以前抛出异常的情形）。可调用与就地
预条件子没有声明元素类型，由 ForwardDiff 扩展发现。`eltype` 关键字显式设定工作类型。`solve!(cache)` 返回
缓存的解向量与一份值报告。每次调用覆写同一向量，从零或配置的 `u0` 出发。要保留解请拷贝该向量。`reinit!` 接受
相同维度与元素类型的新数据。替换算子需要
相同的具体类型。就地改动矩阵后请把 `A` 传给
`reinit!`，让 DenseSolve 刷新其分解。每个缓存属于一个任务。

GMRES 把其 Arnoldi 向量保存在向量后端上的一张
矩阵的列中。其 Hessenberg 矩阵、旋转与三角求解留在
宿主上。Arnoldi 乘积、双重 Gram–Schmidt 与迭代更新保持
原有顺序。内积时按列查看基。非就地
作用通过既有缓存存储收到一个持有所有权的向量，所以
准备好的 DifferentiationInterface 回调看到它准备时的
向量类型（ImplicitLayers LP-002）。右预条件子作用于从零出发的修正，该修正加到
当前迭代点上再检查真实残差。MINRES 旋转其
Lanczos 与更新向量。两个方法都在一轮内单独保留
上一个迭代点，使非有限乘积能返回最后被接受的
迭代点。

DenseSolve 在算子设置时分解宿主上的矩阵副本。可调用
算子在每个坐标向量上求值一次来填充该副本。只改
右端项时复用分解。设置可调用算子后的第一份报告把
坐标施加计入工作量。Julia 1.13 上，稠密 LU 在算子
变化时复用其主元存储。Julia 1.12 上，重新分解复用
矩阵并新建主元。KrylovJL 保留 Krylov.jl 的工作区并在
单独的缓冲区检查真实残差。对偶方程组它以剥离
的类型跑 Krylov.jl，并在对偶结果中修复
切量。

矩阵用 `mul!`。`InPlace(f!)` 表示显式就地作用，
`Ldiv(P)` 表示由 `ldiv!` 实现的逆作用。求解器在
确认工作类型能表示非就地乘积后拷贝
它们。这类回调仍分配自己的输出。`FixedPointOperator(vjp)`
把 Jacobian 伴随作用施加进缓冲区并从输入减去
该作用。ForwardDiff 为修正求解使用单独的剥离
工作区。嵌套对偶在计算外层修正前修复内层
解。

MINRES 保留其无预条件的递推。求根求解器也有缓存
（Q11b，`roots.md`）；列求解器保持其接口。

## 复数求解（LP-113）

ForwardDiff 的复 GMRES 旋转由两个条目模的平方构成缩放
范数，所以原始值为零的条目不会引入 NaN 导数。`LP-113 IS-H1`
把实部与虚部 partial 对稠密求解比较。稠密 Cholesky 对
复输入用 Hermitian 包装，使存储的三角被正确
共轭。非 Hermitian 的复矩阵（如复对称）仍被
拒绝：分解失败、`x = 0`、报告不是 `:converged`；
没有该防护，一个三角的 Hermitian 读法会分解并
返回调用者从未传入的矩阵的解（GLM 对
Q29 的评审）。`LP-113 IS-H3` 把复 HPD 与实 SPD
求解对稠密参考检查，并检查对 `[2 im; im 2]` 的
拒绝。
