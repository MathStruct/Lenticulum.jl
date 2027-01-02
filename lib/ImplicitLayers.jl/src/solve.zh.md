#implementation

> 一个根求解器即可处理 DEQ 的两个方向，因为两个方向都是对*同一个残差*中的不同变量求解。这正是把 DEQ 表达为因子的全部理由。

> 来源：[[Shared Solver Layer]]（D2–D7）；Montoison and Orban (2023), *Krylov.jl*，第 1 页（算子乘积）；Saad and Schultz (1986)，GMRES；代码：`solve.jl`、`deq.jl`、`../ext/ImplicitLayersEnzymeCoreExt.jl`、`../ext/ImplicitLayersMooncakeExt.jl`、`../test/parameter_ad.jl`、`../test/solver_numerics.jl`
>
> 文献：[[Bibliography#^montoison2023krylov|Montoison & Orban 2023]] · [[Bibliography#^saad1986gmres|Saad & Schultz 1986]]
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 1. 根求解器与收敛警告

$$
\text{Picard: } u \leftarrow u - \beta F(u)
\qquad\qquad
\text{Broyden: } u \leftarrow u - H F(u),\quad H \approx J^{-1}
$$

对 DEQ 残差 $F(z) = z - g(z,x)$，Picard *就是*"不断施加该层"：
$z \leftarrow (1-\beta)z + \beta g(z,x)$。收缩是**收敛的充分条件**，这是
[[Implicit Learners]] 记录的警告——*"这只在迭代收敛时有效，而未受约束的
DEQ 未必收敛"*——测试套件给出了具体例子：$\rho(W) = 1.6$ 的线性 cell 具有良好的唯一不动点，但 Picard 无法到达，而 Broyden 只需几步即可到达。

Broyden 以 $H_0 = I$ 初始化，所以其第一步

$$
u_1 = u_0 - I\cdot F(u_0) = u_0 - (u_0 - g(u_0)) = g(u_0)
$$

**恰好是一个 Picard 步**，之后的一切都是 Picard 从不进行的修正。
`init_scale=1` 时，测试会断言这一点；其他尺度给出阻尼 Picard。该等式对后续收敛没有任何说明。

三个根算法都不需要导数，因此推断没有硬性 AD 依赖。对解出状态求可选的 AD 是另一套独立的
IFT 计算。`DeepEquilibriumNetworks.jl` 也采用这些算法——Broyden 和有限内存
Broyden 是其主要方法。

## 2. `SolveReport`

`SolveReport` 是 `ImplicitSolvers.SolverReport` 的别名。它以其原始精度记录残差范数，并附上结果的 `reason`。

不收敛的求解返回 `converged = false`，如何处理由调用方决定。这里直接引用 [[Inversions and Bayesian Lenses]] 的立场：*提前停下的求解器只是一个不精确的求逆，损失记录其代价。*抛出异常会把合法但质量较差的求逆变成错误。

`nfe` 与 `iterations` 一并报告，因为当 Broyden 步和 Picard 步的代价不同时，单看迭代数没有意义——`DeepEquilibriumNetworks.jl` 也在 `DeepEquilibriumSolution`
中出于同样原因报告这些信息。

## 3. 隐函数定理

$$
(I - \partial_z g)\frac{\partial z^\ast}{\partial x} = \partial_x g
\qquad \Longrightarrow \qquad
\frac{\partial z^\ast}{\partial x} = (I - \partial_z g)^{-1}\partial_x g
$$

**一次线性求解、不展开**——这使隐式层的内存为 $O(1)$，也是
[[Implicit Learners]] 把 IFT 列为该族反向传播的原因。见
[[Backpropagation by the Implicit Function Theorem]]。

$I - \partial_z g$ 奇异时 `ift_sensitivity` 抛 `SingularException`，这值得强调：

> [!important] 奇异的 $I - \partial_z g$ 阻止应用 IFT
> 这意味着 IFT 不建立局部可微的逆；关系在那里可能分支，但唯一性本身没有被排除。代数族把该点集称为判别式（[[Branches and the Discriminant]]）；这实际上是另一个模型类中的同一现象，并产生相同的失败。因此
> [[Implicit Learners]] 三族中的两族因同样的原因在同样的地方失败，而
> 仓库笔记此前没有建立这一联系。

## 4. 实现困难

### 4.1 可选的 AD 用隐函数定理

`fd_jacobian` 是共享的中心差分参考。`deq_sensitivity(...; wrt=:ps, ad)` 与可微分的 `solve_state(...; ad)` 改用可选的 DI 导数。对残差 $r(z,u)=0$ 它们解

$$
D_u z^* = -(D_z r)^{-1} D_u r.
$$

ChainRulesCore 弱扩展为内部解出状态原语提供 `rrule`。余切 $v$ 经
$(D_z r)^\top\lambda=v$ 给出 $\lambda$，再经后端 VJP 得
$\bar u=-(D_u r)^\top\lambda$。ForwardDiff 弱扩展在根求解前去除对偶，沿其种子方向得到残差 JVP，并求解同一线性系统以重建根的对偶。各规则在解出点处对残差求导。输入和参数都是活动的。初始猜测、求解报告与返回的 Lux 状态仅作簿记，不参与求导。

CPU 上，`DenseIFT` 把残差 Jacobian 或其转置包进 `DenseIFTSystem`：其第一次求解会创建一个 `ImplicitSolvers` 的 `DenseSolve` 缓存（一次分解）；之后每个右端都在锁下对它执行 `reinit!(cache; b)` 和 `solve!`，并返回副本；元素类型不同的右端会获得新缓存。于是 ForwardDiff Jacobian 每个偏导块分解一次而非每偏导一次，反向模式的 Jacobian 总共只分解一次，而非每行一次；每次求解的结果与新调用的
`adjoint_solve` 逐位相同（Q11d，`test/ift_cache.jl`；`bench/deq_ift.md`：从 $n = 32$ 起，速度提高 10–30%）。状态极性下残差已含恒等项。输入极性直接用输入残差 Jacobian。专用的 HVP 在一个 `DenseIFTSystem` 上解其两个伴随系统，且只沿方向求导两次（L19，见下文“不形成 Hessian”）。参考 API
`ift_sensitivity` 与 `deq_sensitivity` 使用一次分解求解矩阵右端。

AD 要求收敛的根与非奇异的残差 Jacobian。奇异 Jacobian 意味着 IFT 不给出局部逆；它**不**证明非唯一性（例如 $r(z)=z^3$ 有唯一的根且导数在那里为零）。默认的 `DenseIFT()` 求解是稠密的：ChainRules 规则里的反向后端 VJP 可以避免参数 Jacobian 存储，但 Enzyme/Mooncake 规则用稠密 ForwardDiff VJP。状态
Jacobian 及其分解需要二次规模的存储和三次规模的分解工作量。可选的 `KrylovIFT()` 路径见下。这些原语规则是一阶的。`solve_input(...; ad)` 现在在另一极性中复用它们。专用的稠密二阶伴随见下；GPU 与更多后端未测试。

EnzymeCore 扩展在 `_implicit_state` 上提供原生 `EnzymeRules.forward`、
`augmented_primal` 与 `reverse` 规则。这些规则**只有一阶**：稠密模式下内层
IFT 线性化使用 `AutoForwardDiff()`，因此活动参数中出现 ForwardDiff `Dual` 元素类型就意味着 AD 嵌套，会在规则入口被拒绝，并给出专用 HVP 使用的消息（IL-L1-enzyme；对偶输入向量会更早被拒，在 Julia 分发处由 ForwardDiff 扩展自身的嵌套守卫完成）。二阶请用 `deq_hvp`。DI 的默认 `AutoEnzyme()` Jacobian 用批前向模式；其标量梯度用反向模式。Mooncake 扩展以 `@is_primitive` 注册原生反向 `rrule!!`；它在 Mooncake 的可变前向数据中累积联合向量余切。两者都不用
`@from_rrule`。两个扩展还要求 ForwardDiff 已加载。稠密模式下它们经 DI 使用
`AutoForwardDiff()` 计算残差状态 Jacobian、JVP 与 VJP：这些只求值
`_joint_residual`，从不访问求解原语。Enzyme/Mooncake 的 `deq_sensitivity` 用同一内层后端。这里的 ForwardDiff VJP 形成稠密残差 Jacobian；这是小系统参考，不是无矩阵实现。反向规则每次原始求解只分解一次转置后的状态 Jacobian。

只有联合向量是活动的。`_solve_metadata` 将后端、模型、参数模板、状态与初始猜测视为 Enzyme 中的常数。模板提供形状而非参数值。`_joint_vector` 分别拷贝输入与展平参数：对 `vcat(constant_input, active_parameters)` 进行追踪会在 Julia
的拷贝循环中合并二者的活动性，导致 Enzyme 的静态活动分析失败。ChainRules 为该打包辅助器提供相应的切片拉回。数组参数叶在打包前实体化以避免数组/视图联合类型。即便只有初始猜测活动，ForwardDiff 也会从初始猜测去除对偶。

`test/parameter_ad.jl` 将全部四个后端与线性 cell 闭式和中心差分对照检查，包括活动热启动、仅对热启动求导时为零的 Jacobian，以及非零的下游标量损失。非线性标量参数、非空 Lux 状态、终点梯度与图参数步有单独检查。

### 4.2 稠密与有限内存 Broyden

默认 `BroydenSolver` 仍存储 $O(n^2)$ 规模的逆。可选的
`LimitedBroydenSolver(memory=m)` 存储经变换的割线对 $(a_i,b_i)$：

$$
H_k=\alpha I+\sum_i a_i b_i^\top,\qquad
 a_k=\frac{s_k-H_k y_k}{s_k^\top H_k y_k},\qquad b_k=H_k^\top s_k.
$$

这里 $s_k=u_{k+1}-u_k$、$y_k=F(u_{k+1})-F(u_k)$、$\alpha$ 是 `init_scale`。这与稠密求解器使用相同的 good Broyden 逆更新。与 $H_k$ 及 $H_k^\top$ 相乘的代价为
$O(mn)$。两个求解器在共享更新中用相对守卫
$\sqrt{\epsilon_T}\lVert s_k\rVert\lVert H_k y_k\rVert$。容量满时最老的秩一修正被移除，不重算保留的修正。这些是经变换的割线对，而不是最后 $(s,y)$ 原始对的多割线插值：淘汰未必保留最新的割线方程，并可能减慢收敛。没有线搜索或全局收敛保证。

未发生淘汰时，迭代与稠密 Broyden 在舍入误差内一致；由于算术顺序不同，并不主张逐位相等。第一步是 $u_1=u_0-\alpha F(u_0)$，恰是阻尼 Picard（$\alpha=1$ 为普通
Picard）。共享报告区分非有限残差与耗尽的迭代预算，并记录残差求值的次数。测试覆盖完整迭代轨迹、有限内存、退化更新与非有限残差。

Anderson 加速同样未提供，而它是 DEQ 实现常用的另一种求解器。

### 4.3 根容差

`PicardSolver`、`BroydenSolver` 与 `LimitedBroydenSolver` 保留其构造器关键字并把 `solve_root` 委托给 `ImplicitSolvers`。设置在构造时验证（IL-L1-solvers）：`maxiters` 必须非负（零仍允许）；`memory` 不能少于一个；
`init_scale` 有限且非零；`damping` 是有限实数——这是 `ImplicitSolvers.Picard` 文档中的域，并不限制在 $(0,1]$。默认 `Tolerance()` 检验

$$
\lVert F(u)\rVert_2 \le \text{atol} + \text{rtol}\lVert u\rVert_2.
$$

每个默认分量是残差原始精度下的 $\max(10^{-9},30\epsilon_T)$。如需旧的绝对停止界，请传入实数 `tol`。构造器将其转换为 `Tolerance(atol=tol, rtol=0)`。

### 4.4 `solve_state` 中根状态是固定的

不动点求解必须求值一个固定的残差，包括其进入的 Lux 状态。`solve_state`
现在在整个根迭代过程中保持该状态固定，并只在最终根处将其前进一次。这也定义了 IFT 使用的方程。状态不是额外的隐变量。在其进入状态中原地改动数组的 cell 违反该函数式契约。`solve_input(...; ad)` 使用同一契约；不带 `ad` 时，它保留遗留的 `Ref` 状态穿线，以维持既有 API。对有状态的 cell，二者是刻意设计的不同方程，因此遗留轨迹不是 AD 求解的导数 oracle。

相关：[[deq]]、[[flow]]、[[neuralode]]、[[The Equilibrium Family]]、
[[Backpropagation by the Implicit Function Theorem]]、[[Branches and the Discriminant]]

解出状态 IFT AD 接受 `AutoForwardDiff()`、`AutoZygote()`、`AutoEnzyme()` 与
`AutoMooncake()`。普通的 `AutoEnzyme()` 无需 runtime activity 即适用于这些
DEQ 规则；内置的 ODE 阶段折叠要求显式 runtime-activity 模式（见
[[neuralode]]）。其他求解后端会被显式拒绝。缺失的 Enzyme/Mooncake 扩展也会在求解前报错；请加载 DI、后端和 ForwardDiff。将后端连同外层导数一起传给
`solve_state`。

对捕获数组的 Enzyme 外层函数，请使用 DI 常数上下文（测试就这样做），或显式设置 `AutoEnzyme(function_annotation=Enzyme.Const)`。未添加注记时，Enzyme 可能抛出 `EnzymeMutabilityException`；哪些闭包会被拒绝取决于 Enzyme 版本（见下文*外层 Enzyme 闭包边界*）。这种拒绝在求解规则之外。使用 `test/runtests.jl` 中的线性 cell 测试用例：

```julia
using Enzyme, ADTypes, DifferentiationInterface, ForwardDiff
function closure_probe(f, x, ps, st)
    θ, off = LenticulumCore._flatten(ps), LenticulumCore.offset_tree(ps)
    ad = AutoEnzyme()
    loss = θ -> first(solve_state(f, x,
        LenticulumCore._unflatten(θ, off, ps), st; ad))
    DifferentiationInterface.jacobian(loss, ad, θ) # Enzyme ≤ 0.13.242: EnzymeMutabilityException
end
# f = DEQFactor(CELL, (x=2,z=2)); ps, st = LuxCore.setup(Xoshiro(3), f)
# closure_probe(f, [0.7, -0.3], ps, st)
```

包含 runtime-activity 流后续的验证（2026-10-26，Julia 1.13.1，CPU）：
`julia --project=<package> -e 'using Pkg; @time Pkg.test()'` 已通过，计数和
`Pkg.test()` 墙钟时间如下（顶层测试摘要之和）：

| Package | Passed | Time |
|---|---:|---:|
| ImplicitLayers | 995 | 255.1 s |
| LenticulumCore | 316 | 46.8 s |
| Mycelium | 494 | 11.2 s |

隐式环境解析得到 DI 0.7.21、Enzyme 0.13.216、EnzymeCore 0.8.26、Mooncake
0.5.65 与 ForwardDiff 1.4.6。求解测试还练习显式选择的 Enzyme 前向梯度与反向 Jacobian，此外也覆盖 DI 的默认模式。DEQ 图学习保持消息固定；它对终点残差求导，不对消息调度求导。其最终的 `solve_state` 检查是对学得参数的原始验证，与解出状态导数 oracle 分开。

两个 runtime-activity Enzyme 模式都通过 Euler/RK4 与 ODE 图学习检查；普通的
`AutoEnzyme()` 仍通过 DEQ 与计分 LuxFactor 检查。单独的 activity 扩展只需要
DI 和 EnzymeCore。仓库笔记构建以 246 个 HTML 页面且无 KaTeX 错误通过；
`julia --project=docs docs/make.jl` 在 435.9 s 内通过（含教程执行与
仓库笔记）。它报告核心 API 页与搜索索引的大小警告。两个构建都使用一次性的
`QUARTZ_DIR` 拷贝，并移除其检出与清理用的 EXIT 钩子。

## 无矩阵一阶 IFT（LP-002 后续）

```julia
using DifferentiationInterface
f = DEQFactor(cell, (x=200, z=200); solver=PicardSolver(tol=1e-12),
              ift=KrylovIFT(rtol=1e-10, atol=1e-12, itmax=400, memory=20))
z, report, stnew = solve_state(f, x, ps, st; ad)
```

IFT 选项选择 AD 规则内部使用的线性求解器。对 $r(z,u)=0$，前向规则用残差 JVP 解
$D_z r\,\delta z=-D_u r\,\delta u$。反向规则用残差 VJP 解
$(D_z r)^\top v=\bar z$ 并返回 $-(D_u r)^\top v$。ChainRules 使用提供的反向后端；原生 Enzyme 与 Mooncake 规则在 Krylov 模式下使用各自的反向后端。
Enzyme 的内层 VJP 启用 runtime activity 与常数函数注记以处理混合常数/活动的 cell 输入；用户仍可为外层 DEQ 规则选普通 `AutoEnzyme()`。Enzyme 前向规则的内层 JVP 后端仍是 ForwardDiff。稠密模式为原生 Enzyme/Mooncake 规则保留既有 ForwardDiff 线性化。

DifferentiationInterface 扩展准备无矩阵乘积，并连同 `GMRES` 一起传给 `ImplicitSolvers.adjoint_solve`。这覆盖实数、复数与预条件线性系统。`memory` 是重启长度，`itmax` 为零时选择线性系统维数的两倍。`on_solve`
会收到迭代次数、真残差和收敛标志。求解失败时抛出 `ArgumentError`。

`test/lp002_followups.jl` 在二维线性 oracle 上检查全部四个既有后端以及显式的
Enzyme 前向/反向模式，包括强制的非收敛。一个 200 维随机收缩 cell 将标量梯度与 $(I-W)^{-\top}z^*$ 对照，并重写 `_root_jacobian`，使其被调用时抛出异常。这会独立于 AD 块大小检查状态 Jacobian 的入口。`deq_sensitivity` 与
`ift_sensitivity` 仍是稠密参考 API；在因子上选择 Krylov 会改变可微分的
`solve_state`，但不改那些 API。如需不含稠密逆的原始计算，请选择 Picard 或
LimitedBroydenSolver。硬件 GPU 与复参数未测试。专用二阶规则的范围见下。

## 求解器数值后续（2026-10-27）

### 预条件与测量

`KrylovIFT(precond=...)` 接受左算子，或返回算子或 `(; left=M, right=N)` 的工厂。省略的一侧按恒等算子处理。工厂收到当前 `operator`、`transposed`、`factor`、
`solved`（通道名）、`joint`、`root`、`template`、`offsets` 和进入的
`state`。联合向量先是观测通道，后是参数，两个极性都一样。求解器使用带缓冲的
`mul!` 施加算子，`ldiv=true` 时使用 `ldiv!`。默认 `ldiv=false` 下请提供近似逆：GMRES 作用在 $MAN$ 上，并经 $N$ 恢复未知量。工厂负责方向约定，包括为反向求解转置其预条件子。以普通 `AbstractMatrix` 给出的预条件子在入口分解一次（`LinearAlgebra.factorize`），因为 `ldiv!` 需要分解而非原始矩阵，且
`ldiv!`/`mul!` 缓冲使用右端与预条件子提升后的元素类型，因此 Float64 预条件子不会缩窄 Float32 系统（IL-M5-preconditioner）。预条件子构造仅作簿记，不带参数导数。

`JacobiIFT()` 在左侧提供逆对角。它使用每个坐标基向量探查当前算子：前向 $n$
次 JVP 或反向 $n$ 次 VJP、$O(n)$ 存储、无矩阵。该初始化可能昂贵，且不是随机对角估计器。非有限或较小的对角项会抛出异常；将该逆预条件子与 `ldiv=true` 搭配使用也会抛出异常。不复用前向 Broyden 历史：那样做需要在原语中保留求解器工作区，并为其两个极性定义方向。

`on_solve = report -> ...` 会针对每个 RHS 收到迭代次数、实际残差和求解状态。
GMRES 在每个循环后检查原始残差；如果估计值提前达到该循环的目标，则可以重启。该检查使用一次原始算子乘积和共享的容差规则。默认仍是 `DenseIFT()` 和
`BroydenSolver()`。

### 反向输入一阶 IFT

LP-002 的历史与 [[deq]] 描述为“固定的是另一个变量”。我们把“反向输入求解
规则”解读为对带观测 $z$ 的 `solve_input` 求导，而不是 `solve_state` 的输入余切（后者已测过）。考虑 $r(x,z,\theta)=0$，其中 $r_x$ 为方形且非奇异：

$$
\delta x=-r_x^{-1}(r_z\delta z+r_\theta\delta\theta),\qquad
r_x^\top\lambda=\bar x,\qquad
(\bar z,\bar\theta)=-(r_z,r_\theta)^\top\lambda.
$$

一个内部的问题适配器交换既有原语所求解的残差坐标。因此 ForwardDiff、
ChainRules/Zygote、原生 Enzyme 前向/反向与 Mooncake 使用同一套规则，无论稠密或
Krylov 模式。没有重复的 AD 规则会追踪根迭代。初始猜测导数为零，包括活动热启动。非收敛的根与奇异残差 Jacobian 如在 `solve_state` 中一样失败。仅是方形并不保证局部可逆。

### 专用二阶伴随

`deq_hvp(loss, f, x, ps, st, direction; wrt=:ps, ad=AutoForwardDiff())` 返回 `loss(zstar)` 的展平后 Hessian-向量乘积。`:x` 选择输入块；`:joint` 选择输入后接展平参数所组成的块，并包含混合块。损失没有直接的输入/参数依赖。要求使用 `DenseIFT()` 和
CPU 实浮点数组。其他后端选择会以 `ArgumentError` 拒绝。这是显式的二阶 API，不是求解原语的任意嵌套导数规则。

写 $u=(x,\theta)$、$J=r_z$、$B=r_u$、$Jt=-Bv$ 与 $J^\top\lambda=L_z$。在固定的 $\lambda$ 处计算

$$
c=\nabla^2_{(z,u)}(\lambda^\top r)\begin{pmatrix}t\\v\end{pmatrix},\qquad
J^\top\dot\lambda=L_{zz}t-c_z,\qquad
\nabla_u^2 L(z^*(u))v=-B^\top\dot\lambda-c_u.
$$

不形成 Hessian（L19）。ForwardDiff 构建 $J$，并把 $Bv$ 作为一个方向导数构建。曲率 $c$ 是 $\partial_\epsilon\,\lambda^\top r(z+\epsilon t,u+\epsilon v)$
在 $\epsilon=0$ 处的梯度，最后一行则只是在所选 $u$ 坐标上计算的一个梯度。因此，输入方向大约需要 $2n$ 个坐标的嵌套对偶，参数方向所需数量等于参数个数，每块最多包含 12 个。只有残差和损失会被求导两次；根查找器从不被追踪。稠密状态 Jacobian 及其分解仍保留，且穿过大参数树时仍使用前向模式：其代价为参数数除以 12 后的残差求值次数。状态与热启动固定，且不带切向量。HVP API 本身没有更高阶规则。

方向可以是任意实向量：整数基向量在赋值时转换到原始浮点类型（IL-M4-integer-direction）；ForwardDiff 对偶或非实方向会被拒绝。解出状态重建中的零偏导 ForwardDiff 对偶使用类型化的空偏导元组显式处理（IL-M4-zero-partials）。每个活动输入——输入向量、参数树、方向与初始状态——都会在展平与求解前接受设备检查，因此设备参数会得到只能在 CPU 上使用的 HVP 错误，而不是在更深处失败（IL-M4-device-checks）。

求解原语的 ForwardDiff 嵌套，以及在其余三个求解后端之上使用 ForwardDiff，都会被拒绝。
ChainRules 拉回也有显式的嵌套反向守卫。请使用专用伴随，而不是组合后端磁带；其他原生的混合/嵌套 Enzyme/Mooncake 磁带不在受支持的 API 内。

`test/solver_numerics.jl` 记录迭代次数，并检查线性问题的完整轨迹 Broyden 一致性、反向输入闭式与非线性分支、固定状态、左/右与逆/求解预条件子约定，以及对照解析线性解、标量二阶导数与一阶 IFT 梯度中心差分的 HVP。测量与完整验证记录在
[[LP-002 The Jacobian side is not implemented]]。

## Batch A：保留的 Broyden 历史（2026-10-27）

`KrylovIFT(precond=BroydenIFT())` 选择实际前向 `LimitedBroydenSolver` 的逆历史。每次求解都有自己的修正向量，没有全局缓存，也不重复求解。一个私有报告携带历史穿过 AD 原语；公开返回仍是 `SolveReport`。每个后端都把该历史传入线性求解的准备阶段。重复的拉回只读取它。

对 `H = scale*I + sum(aᵢ*bᵢ')`，左逆预条件子在前向求解中施加 H，在转置求解中施加 H'（交换两个向量列表）。这也处理反向极性：历史近似实际所求解坐标（含其符号）的残差 Jacobian 的逆。它要求使用 `LimitedBroydenSolver` 且
`ldiv=false`；不支持的选择会抛出异常。根热启动可能不产生割线，此时只剩初始的缩放恒等矩阵。淘汰或劣质的割线信息可能降低质量；不保证加速。收敛由原始残差决定。若带重启的 GMRES 停滞，`BroydenIFT` 可以从真残差进行至多两次额外修正求解。它们共享线性迭代预算，`on_solve.iterations` 包含修正。若修正求解得到非有限值，则在接受前拒绝该修正：保留有限的迭代及其自身残差，并报告非有限（IL-M5-nonfinite）。精化后仍失败则抛出异常。

`test/lp002_batch_a.jl` 在一个旋转后、非对称且病态的线性问题上测量
GMRES 计数：无预条件、Jacobi 与保留 Broyden。它在四个后端上将梯度与
DenseIFT 对照，显式检查 H/H' 的施加，并检查两个求解极性。计数不含前向根工作与
Jacobi 初始化；这些计数不能证明墙钟时间加速。

### 外层 Enzyme 闭包边界

Enzyme 在隐式规则运行前决定外层函数的活动性，因此捕获数组的外层闭包可能因 `EnzymeMutabilityException` 而被拒绝。该规则无法为这个闭包添加注记。修改任意 DI 调用意味着拦截 DI 和 Enzyme 拥有的方法，而把每个捕获数组都视为常数可能丢弃有意保持活动的闭包数据，所以没有安装全局规则。库自有的导数将其可调用对象和上下文放入 `DI.Constant`。

哪些闭包会被拒绝取决于 Enzyme 版本（测量于 2027-01-02，Julia 1.13.4，CPU，DI 0.7.22，ForwardDiff 1.5.1；维数 1 到 5 的随机 `tanh` 和线性 cell，12 个种子，普通、Reverse、Forward 和 runtime-activity 的 `AutoEnzyme()`，每个值都与 ForwardDiff 比较，线性 cell 还与手工计算的梯度比较）：

| the closure captures the arrays and differentiates | 0.13.242 | 0.13.244, 0.13.247 |
|---|---|---|
| the parameters through `solve_state` (gradient, Jacobian) | refused | right |
| the observed input through `solve_state` | refused | refused |
| the parameters through `solve_input` | refused | refused |
| through a captured buffer that the closure writes first | refused | refused |

三个版本中没有任何调用返回错误值，且 `function_annotation=Enzyme.Duplicated` 在所有情况下都得到正确结果。因此仍可能被拒绝，应继续使用 `AutoEnzyme(function_annotation=Enzyme.Const)` 或 DI 常数上下文来编写可在所有版本上工作的外层闭包（仅适用于不携带导数的捕获数据）。`test/lp002_batch_a.jl` 接受拒绝或正确值；`examples/lp002_enzyme_limits.jl` 打印已安装版本会给出哪一种。

## 设备数组：LP-002 batch B（2026-10-27）

共享求解器把原始向量、稠密 Broyden 的逆与有限内存 Broyden 的割线向量保持在输入后端上。其系数使用问题的精度。GPUArraysCore 扩展使用 `similar(observed, n)` 分配缺失的设备初始猜测。缺失的 CPU 初始猜测使用观测实参的浮点类型。

Jacobi 初始化使用广播构造基向量，并读取对角切片而不做宿主标量索引。GMRES 容差转换到其 RHS 实元素类型：之前的 Float64 关键字在 Float32 RHS 上引发类型错误。用户提供的左/右逆算子、左侧 `ldiv=true`、Jacobi 和保留 Broyden 预条件均在非对称二维残差上检查。原始残差检查和收敛失败处理仍然有效。非常严格的默认容差在 Float32
下需要放宽；API 不会静默改变用户的收敛判据。

`test/device_arrays.jl` 使用具有 `allowscalar(false)` 的 JLArrays、Float32/Float64、闭式线性根与 IFT 乘积。两个求解极性都覆盖 Zygote 和 ForwardDiff。
ForwardDiff 对偶重建按整列广播，而不是对每个根分量进行标量索引。核心的设备 ForwardDiff 入口组装方向性 DI 推前，避免对原生向量进行种子初始化。这需要每个活动坐标使用一个方向，是面向小问题的参考实现，并不主张可扩展的前向参数求导。

被测栈上的 JLArrays 没有设备 LU。DenseIFT 尝试后端分解，并在失败时报告指向
KrylovIFT 的 ArgumentError；它从不将 Jacobian 复制到 CPU。DenseIFT 在硬件
GPU 上的成功未测试。Enzyme/Mooncake 设备求解/参数入口明确不受支持。二阶伴随与有限差分参考导数需要 CPU 数组。不主张任何 CUDA/ROCm 执行或性能结果。

### AD 规则中保留的历史

`BroydenIFT` 保留来自共享 `solve_root(...; history)` 的修正向量。内部报告把历史保存在其类型参数之外，因此即使残差决定历史数组的类型，原生 Enzyme 规则也具有具体的返回类型。公开求解返回共享报告。保留历史不增加根或残差求值。

`test/lp002_batch_a.jl` 中既有的非对角历史 oracle 检查反向与批前向导数、两个方向、淘汰与热启动。针对性的复现还使用显式边界检查。这不增加 Enzyme 设备或嵌套 AD 规则。

## 有限差分步长与残差范数（2026-10-29，LP-019 项 4 与 10）

`fd_jacobian` 曾在元素类型中给 $u_j$ 加 $h = \varepsilon\max(1, |u_j|)$ 并除以未舍入的 $h$。Float32 中探针 $1 + 10^{-7}$ 舍入到 $1 + 2^{-23}$，因此恒等映射的 Jacobian 得到 1.1920929；Float16 中探针消失，Jacobian 为 0。即便在
Float64 下，恒等映射也给出 $1 + 5.8\cdot10^{-10}$。共享的 `fd_jacobian` 现在用两个被舍入探针之间的实际距离。其 `step` 关键字默认
$\sqrt[3]{\epsilon_T}$，再按坐标缩放。`flow.jl` 的 `_divergence` 仍用带
`_fd_step` 与相对步 $\max(10^{-7}, \sqrt{\varepsilon_T})$ 的前向探针。

`_norm` 曾是 `sqrt(sum(abs2, v))`，会下溢：常数残差 `[1e-200]` 在
`tol = 1e-210` 下被 Picard、Broyden 与有限内存 Broyden 在第 0 次迭代时报告收敛，尽管没有根。现在使用会重缩放的 `LinearAlgebra.norm`。已在 `test/lp019.jl`
中测试。

评审后（2026-10-30）：默认步长在元素类型定义了 `eps` 时使用它；对 ForwardDiff 对偶而言，它取自原始类型（Float16 对偶曾保持 $10^{-7}$ 与零增量）；不改变 $x$ 的步长会抛出异常。`_norm` 以残差自身精度返回范数：转换到 Float64 曾导致 $10^{-400}$ 的
BigFloat 残差下溢。

LP-114（Q44）：`_fd_step` 从原始值选择增量（`LenticulumCore.stop_gradient`
去除 ForwardDiff 对偶），且返回的增量不带导数：AD 下被扰动的点恰好保留输入的偏导，而不是由步长注入一个虚假的偏导。值路径逐位保持不变——原始输入给出与之前相同的舍入增量。

`_flow_times` 在宿主与设备上用状态的原始实浮点类型提升两个显式端点。
NeuralODE 在调用该辅助器之前以状态精度解析省略的端点。SciML 用解析后的端点提升初始状态。
