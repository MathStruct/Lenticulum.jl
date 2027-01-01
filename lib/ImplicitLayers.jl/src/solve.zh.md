#implementation

> 一个根求解器服务 DEQ 的两个方向，因为两个方向都是*同一个残差*对不同变量求
> 解。这就是把 DEQ 表达为因子的全部理由。

> 来源：[[Shared Solver Layer]]（D2–D7）；Montoison and Orban (2023), *Krylov.jl*, p. 1（算子乘积）；Saad and Schultz (1986)，GMRES；代码：`solve.jl`、`deq.jl`、`../ext/ImplicitLayersEnzymeCoreExt.jl`、`../ext/ImplicitLayersMooncakeExt.jl`、`../test/parameter_ad.jl`、`../test/solver_numerics.jl`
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
DEQ 未必收敛"*——测试套件把它做实：$\rho(W) = 1.6$ 的线性 cell 有一个完
全好的唯一不动点，Picard 够不着而 Broyden 几步就到。

Broyden 以 $H_0 = I$ 初始化，所以其第一步

$$
u_1 = u_0 - I\cdot F(u_0) = u_0 - (u_0 - g(u_0)) = g(u_0)
$$

**恰是一个 Picard 步**，其后的一切是 Picard 从不做出的修正。
`init_scale=1` 时测试断言之；其他尺度给阻尼 Picard。该等式不保证之后的收
敛。

三个根算法都无导数，所以推断没有硬性 AD 依赖。可选的解出状态 AD 是单独的
IFT 计算。这些也是 `DeepEquilibriumNetworks.jl` 做的——Broyden 与有限内存
Broyden 是其主力。

## 2. `SolveReport`

`SolveReport` 是 `ImplicitSolvers.SolverReport` 的别名。它以其原始精度记录
残差范数并加上结果的 `reason`。

不收敛的求解返回 `converged = false`，调用方决定。这是 [[Inversions and
Bayesian Lenses]] 的立场直引：*提前停下的求解器只是一个不精确的求逆，损失
记录其代价。*抛出会把合法但差的求逆变成错误。

`nfe` 与 `iterations` 一并报告，因为当 Broyden 步与 Picard 步代价不同时迭
代数没有意义——`DeepEquilibriumNetworks.jl` 在其 `DeepEquilibriumSolution`
里报告它，理由相同。

## 3. 隐函数定理

$$
(I - \partial_z g)\frac{\partial z^\ast}{\partial x} = \partial_x g
\qquad \Longrightarrow \qquad
\frac{\partial z^\ast}{\partial x} = (I - \partial_z g)^{-1}\partial_x g
$$

**一次线性求解、不展开**——使隐式层内存 $O(1)$ 的性质，也是
[[Implicit Learners]] 把 IFT 列为该族反向传播的原因。见
[[Backpropagation by the Implicit Function Theorem]]。

$I - \partial_z g$ 奇异时 `ift_sensitivity` 抛 `SingularException`，这值得
强调：

> [!important] 奇异的 $I - \partial_z g$ 阻止应用 IFT
> 这意味着 IFT 不建立局部可微的逆；关系在那里可能分支，但唯一性本身没有被
> 排除。代数族把该轨迹称为判别式（[[Branches and the Discriminant]]）；这
> 就是在另一个模型类里的同一现象，产生同样的失败。于是
> [[Implicit Learners]] 三族中的两族因同样的原因在同样的地方失败，而
> vault 此前没有把这点连起来。

## 4. 实现困难

### 4.1 可选的 AD 用隐函数定理

`fd_jacobian` 是共享的中心差分参考。`deq_sensitivity(...; wrt=:ps, ad)` 与
可微分的 `solve_state(...; ad)` 改用可选的 DI 导数。对残差 $r(z,u)=0$ 它们
解

$$
D_u z^* = -(D_z r)^{-1} D_u r.
$$

ChainRulesCore 弱扩展为内部解出状态原语提供 `rrule`。余切 $v$ 经
$(D_z r)^\top\lambda=v$ 给出 $\lambda$，再经后端 VJP 得
$\bar u=-(D_u r)^\top\lambda$。ForwardDiff 弱扩展在根求解前剥掉对偶，在其
播种方向得到残差 JVP，并解同一线性系统以重建根的对偶。各规则在解出点处对
残差求导。输入与参数都是活动的。初始猜测、求解报告与返回的 Lux 状态是不求
导的簿记。

CPU 上，`DenseIFT` 把残差 Jacobian 或其转置包进 `DenseIFTSystem`：其第一
次求解建一个 `ImplicitSolvers` 的 `DenseSolve` 缓存（一次分解），之后每个
右端都是在锁下对它 `reinit!(cache; b)` 与 `solve!`，返回副本；另一元素类
型的右端获得新缓存。于是 ForwardDiff Jacobian 每个偏导块分解一次而非每偏
导一次，反向模式的 Jacobian 总共一次而非每行一次；每次求解的结果与新鲜的
`adjoint_solve` 逐位相同（Q11d，`test/ift_cache.jl`；`bench/deq_ift.md`：
从 $n = 32$ 起快 10–30%）。状态极性下残差已含恒等项。输入极性直接用输入残
差 Jacobian。专用的 HVP 在一个 `DenseIFTSystem` 上解其两个伴随系统，且只沿
方向求导两次（L19，见下文 "No Hessian is formed"）。参考 API
`ift_sensitivity` 与 `deq_sensitivity` 用一次分解解矩阵右端。

AD 要求收敛的根与非奇异的残差 Jacobian。奇异 Jacobian 意味着 IFT 不给局部
逆；它**不**证明非唯一性（例如 $r(z)=z^3$ 有唯一的根且导数在那里为零）。
默认的 `DenseIFT()` 求解是稠密的：ChainRules 规则里的反向后端 VJP 可以避免
参数 Jacobian 存储，但 Enzyme/Mooncake 规则用稠密 ForwardDiff VJP。状态
Jacobian 及其分解花费二次存储与三次分解工作量。选入的 `KrylovIFT()` 路径
见下。这些原语规则是一阶的。`solve_input(...; ad)` 现在在另一极性中复用
它们。专用的稠密二阶伴随见下；GPU 与更多后端未测试。

EnzymeCore 扩展在 `_implicit_state` 上提供原生 `EnzymeRules.forward`、
`augmented_primal` 与 `reverse` 规则。这些规则**只有一阶**：稠密模式下内层
IFT 线性化是 `AutoForwardDiff()`，所以活动参数里的 ForwardDiff `Dual` 元素类
型意味着 AD 嵌套，在规则入口被拒绝并给出专用 HVP 用的消息（IL-L1-enzyme；
对偶输入向量更早被拒，在 Julia 分发处由 ForwardDiff 扩展自己的嵌套守卫）。
二阶请用 `deq_hvp`。DI 的默认 `AutoEnzyme()` Jacobian 用批前向模式；其标量
梯度用反向模式。Mooncake 扩展以 `@is_primitive` 注册原生反向 `rrule!!`；
它在 Mooncake 的可变前向数据中累积联合向量余切。两者都不用
`@from_rrule`。两个扩展还要求 ForwardDiff 已加载。稠密模式下它们经 DI 用
`AutoForwardDiff()` 做残差状态 Jacobian、JVP 与 VJP：这些只求值
`_joint_residual`、从不碰求解原语。Enzyme/Mooncake 的 `deq_sensitivity` 用
同一内层后端。这里的 ForwardDiff VJP 形成稠密残差 Jacobian；这是小系统参
考，不是无矩阵实现。反向规则对每次原始求解分解转置的状态 Jacobian 一次。

只有联合向量是活动的。`_solve_metadata` 使后端、模型、参数模板、状态与初
始猜测对 Enzyme 为常数。模板提供形状而非参数值。`_joint_vector` 分别拷贝
输入与展平参数：追踪 `vcat(constant_input, active_parameters)` 会在 Julia
的拷贝循环里合并它们的活动性并使 Enzyme 的静态活动分析失败。ChainRules 为
该打包辅助器提供相应的切片拉回。数组参数叶在打包前实体化以避免
数组/视图联合类型。即便只有初始猜测活动，ForwardDiff 也从初始猜测剥掉对
偶。

`test/parameter_ad.jl` 把全部四个后端对照线性 cell 闭式与中心差分检查，包
括活动热启动、仅热启动为零的 Jacobian 与非零的下游标量损失。非线性标量参
数、非空 Lux 状态、终点梯度与图参数步有单独检查。

### 4.2 稠密与有限内存 Broyden

默认 `BroydenSolver` 仍存 $O(n^2)$ 逆。选入的
`LimitedBroydenSolver(memory=m)` 存变换过的割线对 $(a_i,b_i)$：

$$
H_k=\alpha I+\sum_i a_i b_i^\top,\qquad
 a_k=\frac{s_k-H_k y_k}{s_k^\top H_k y_k},\qquad b_k=H_k^\top s_k.
$$

这里 $s_k=u_{k+1}-u_k$、$y_k=F(u_{k+1})-F(u_k)$、$\alpha$ 是 `init_scale`。
这与稠密求解器是同一个好的逆 Broyden 更新。与 $H_k$ 及 $H_k^\top$ 的乘积花
$O(mn)$。两个求解器在共享更新中用相对守卫
$\sqrt{\epsilon_T}\lVert s_k\rVert\lVert H_k y_k\rVert$。容量满时最老的秩一
修正被移除，不重算保留的修正。这些是变换过的割线对，不是最后 $(s,y)$ 对
的多割线插值：淘汰不必保留最新割线方程、可能减慢收敛。没有线搜索或全局收
敛保证。

不淘汰时，迭代与稠密 Broyden 到舍入一致；算术次序不同，所以不主张逐位相
等。第一步是 $u_1=u_0-\alpha F(u_0)$，恰是阻尼 Picard（$\alpha=1$ 为普通
Picard）。共享报告区分非有限残差与耗尽的迭代预算，并记录发生了多少次残差
求值。测试覆盖完整迭代轨迹、有限内存、退化更新与非有限残差。

Anderson 加速同样缺席，而它是 DEQ 实现常用的另一个求解器。

### 4.3 根容差

`PicardSolver`、`BroydenSolver` 与 `LimitedBroydenSolver` 保留其构造器关键
字并把 `solve_root` 委托给 `ImplicitSolvers`。设置在构造时验证
（IL-L1-solvers）：`maxiters` 必须非负（零仍允许）、`memory` 至少一、
`init_scale` 有限非零、`damping` 是有限实数——`ImplicitSolvers.Picard` 文
档的域，不限制在 $(0,1]$。默认 `Tolerance()` 检验

$$
\lVert F(u)\rVert_2 \le \text{atol} + \text{rtol}\lVert u\rVert_2.
$$

每个默认分量是残差原始精度下的 $\max(10^{-9},30\epsilon_T)$。要旧的绝对停
止界就传实数 `tol`。构造器把它翻译成 `Tolerance(atol=tol, rtol=0)`。

### 4.4 `solve_state` 中根状态是固定的

不动点求解必须求值一个固定的残差，包括其进入的 Lux 状态。`solve_state`
现在在根迭代中保持该状态固定、在最终根处前进一次。这也定义 IFT 用的方
程。状态不是额外的隐变量。在其进入状态中原地改动数组的 cell 违反该函数式
契约。`solve_input(...; ad)` 用同一契约；不带 `ad` 时它保留遗留的 `Ref` 状
态穿线以保留既有 API。对有状态的 cell 这些是刻意不同的方程，所以遗留轨迹
不是 AD 求解的导数 oracle。

相关：[[deq]]、[[flow]]、[[neuralode]]、[[The Equilibrium Family]]、
[[Backpropagation by the Implicit Function Theorem]]、[[Branches and the
Discriminant]]

解出状态 IFT AD 接受 `AutoForwardDiff()`、`AutoZygote()`、`AutoEnzyme()` 与
`AutoMooncake()`。普通的 `AutoEnzyme()` 无需 runtime activity 即适用于这些
DEQ 规则；内置的 ODE 阶段折叠要求显式 runtime-activity 模式（见
[[neuralode]]）。其他求解后端被显式拒绝。缺失的 Enzyme/Mooncake 扩展也在
求解前报错；加载 DI、后端与 ForwardDiff。把后端与外层导数一起传给
`solve_state`。

对捕获数组的 Enzyme 外层函数，用 DI 常数上下文（测试就这样做），或显式设
`AutoEnzyme(function_annotation=Enzyme.Const)`。自动的闭包活动性在该栈上可
能抛 `EnzymeMutabilityException`；它在求解规则之外。用
`test/runtests.jl` 的线性 cell 夹具可复现：

```julia
using Enzyme, ADTypes, DifferentiationInterface, ForwardDiff
function closure_probe(f, x, ps, st)
    θ, off = LenticulumCore._flatten(ps), LenticulumCore.offset_tree(ps)
    ad = AutoEnzyme()
    loss = θ -> first(solve_state(f, x,
        LenticulumCore._unflatten(θ, off, ps), st; ad))
    DifferentiationInterface.jacobian(loss, ad, θ) # EnzymeMutabilityException
end
# f = DEQFactor(CELL, (x=2,z=2)); ps, st = LuxCore.setup(Xoshiro(3), f)
# closure_probe(f, [0.7, -0.3], ps, st)
```

含 runtime-activity 流后续的验证（2026-10-26，Julia 1.13.1，CPU）：
`julia --project=<package> -e 'using Pkg; @time Pkg.test()'` 通过，计数与
`Pkg.test()` 墙钟时间如下（顶层测试摘要之和）：

| Package | Passed | Time |
|---|---:|---:|
| ImplicitLayers | 995 | 255.1 s |
| LenticulumCore | 316 | 46.8 s |
| Mycelium | 494 | 11.2 s |

隐式环境解析 DI 0.7.21、Enzyme 0.13.216、EnzymeCore 0.8.26、Mooncake
0.5.65 与 ForwardDiff 1.4.6。求解测试还练习显式选择的 Enzyme 前向梯度与反
向 Jacobian，除 DI 的默认模式。DEQ 图学习保持消息固定；它对终点残差求导，
不对消息调度求导。其最终的 `solve_state` 检查是学得参数的原始验证，与解出
状态导数 oracle 分开。

两个 runtime-activity Enzyme 模式都通过 Euler/RK4 与 ODE 图学习检查；普通的
`AutoEnzyme()` 仍通过 DEQ 与计分 LuxFactor 检查。单独的 activity 扩展只要
DI 与 EnzymeCore。vault 构建以 246 个 HTML 页面、无 KaTeX 错误通过；
`julia --project=docs docs/make.jl` 在 435.9 s 内通过（含教程执行与
vault）。它报告 core API 页与搜索索引的大小警告。两个构建都用一次性的
`QUARTZ_DIR` 拷贝并移除其 checkout/clean EXIT 钩子。

## 无矩阵一阶 IFT（LP-002 后续）

```julia
using DifferentiationInterface
f = DEQFactor(cell, (x=200, z=200); solver=PicardSolver(tol=1e-12),
              ift=KrylovIFT(rtol=1e-10, atol=1e-12, itmax=400, memory=20))
z, report, stnew = solve_state(f, x, ps, st; ad)
```

IFT 选项选择 AD 规则内部的线性求解。对 $r(z,u)=0$，前向规则用残差 JVP 解
$D_z r\,\delta z=-D_u r\,\delta u$。反向规则用残差 VJP 解
$(D_z r)^\top v=\bar z$ 并返回 $-(D_u r)^\top v$。ChainRules 用提供的反向
后端；原生 Enzyme 与 Mooncake 规则在 Krylov 模式下用自己的反向后端。
Enzyme 的内层 VJP 启用 runtime activity 与常数函数注记以处理混合常数/活动
的 cell 输入；用户仍可为外层 DEQ 规则选普通 `AutoEnzyme()`。Enzyme 前向规
则的内层 JVP 后端仍是 ForwardDiff。稠密模式为原生 Enzyme/Mooncake 规则保留
既有 ForwardDiff 线性化。

DifferentiationInterface 扩展准备无矩阵乘积并传给
`ImplicitSolvers.adjoint_solve` 与 `GMRES`。这覆盖实数、复数与预条件线性系
统。`memory` 是重启长度，零 `itmax` 选择线性系统维数的两倍。`on_solve`
收到迭代数、真残差与收敛标志。失败的求解抛 `ArgumentError`。

`test/lp002_followups.jl` 在二维线性 oracle 上检查全部四个既有后端加显式
Enzyme 前向/反向模式，包括强制的非收敛。一个 200 维随机收缩 cell 把标量梯
度对照 $(I-W)^{-\top}z^*$ 并重写 `_root_jacobian` 使其被调用时抛出。这与
AD 块大小无关地守卫状态 Jacobian 入口。`deq_sensitivity` 与
`ift_sensitivity` 仍是稠密参考 API；在因子上选 Krylov 改变可微分的
`solve_state`，不改那些 API。要无稠密逆的原始计算请选 Picard 或
LimitedBroydenSolver。硬件 GPU 与复参数未测试。专用二阶规则的范围见下。

## 求解器数值后续（2026-10-27）

### 预条件与测量

`KrylovIFT(precond=...)` 接受左算子，或返回算子或 `(; left=M, right=N)` 的
工厂。省略的侧当恒等。工厂收到当前 `operator`、`transposed`、`factor`、
`solved`（通道名）、`joint`、`root`、`template`、`offsets` 与进入的
`state`。联合向量是观测通道加参数，两个极性都一样。求解器用带缓冲的
`mul!` 施加算子，`ldiv=true` 时用 `ldiv!`。默认 `ldiv=false` 下请提供近似
逆：GMRES 作用在 $MAN$ 上并经 $N$ 恢复未知量。工厂负责朝向，包括为反向求解
转置其预条件子。以普通 `AbstractMatrix` 给出的预条件子在入口分解一次
（`LinearAlgebra.factorize`），因为 `ldiv!` 需要分解而非原始矩阵，且
`ldiv!`/`mul!` 缓冲取右端与预条件子提升后的元素类型，所以 Float64 预条件子
不缩窄 Float32 系统（IL-M5-preconditioner）。预条件子构造是不带参数导数的
簿记。

`JacobiIFT()` 在左侧提供逆对角。它用每个坐标基向量探查当前算子：前向 $n$
次 JVP 或反向 $n$ 次 VJP、$O(n)$ 存储、无矩阵。该 setup 可能昂贵，且不是随
机对角估计器。非有限或过小的对角项抛出；该逆预条件子配 `ldiv=true` 也抛
出。不复用前向 Broyden 历史：那样做需要在原语中保留求解器工作区并为其两个
极性定义朝向。

`on_solve = report -> ...` 对每个 RHS 收到迭代数、实际残差与求解状态。
GMRES 在每个循环后检查原始残差，若其估计提前达到循环目标可以重启。该检查
用一次原始算子乘积与共享的容差规则。默认仍是 `DenseIFT()` 与
`BroydenSolver()`。

### 反向输入一阶 IFT

LP-002 的历史与 [[deq]] 描述"固定的变量不同"。我们把"reverse-input solve
rules"解读为对带观测 $z$ 的 `solve_input` 求导，不是 `solve_state` 的输入
余切（那已测过）。对方形非奇异 $r_x$ 的 $r(x,z,\theta)=0$：

$$
\delta x=-r_x^{-1}(r_z\delta z+r_\theta\delta\theta),\qquad
r_x^\top\lambda=\bar x,\qquad
(\bar z,\bar\theta)=-(r_z,r_\theta)^\top\lambda.
$$

一个内部的问题适配器交换既有原语所解的残差坐标。于是 ForwardDiff、
ChainRules/Zygote、原生 Enzyme 前向/反向与 Mooncake 用同一套规则，稠密或
Krylov。没有重复的 AD 规则追踪根迭代。初始猜测导数为零，包括活动热启动。
非收敛的根与奇异残差 Jacobian 如在 `solve_state` 中一样失败。仅方形的形
状不保证局部可逆。

### 专用二阶伴随

`deq_hvp(loss, f, x, ps, st, direction; wrt=:ps, ad=AutoForwardDiff())` 返
回 `loss(zstar)` 的平坦 Hessian-向量乘积。`:x` 选输入块；`:joint` 选先输入
后展平参数并含混合块。损失无直接的输入/参数依赖。要求 `DenseIFT()` 与
CPU 实浮点数组。其他后端选择以 `ArgumentError` 拒绝。这是显式的二阶 API，
不是求解原语的任意嵌套导数规则。

写 $u=(x,\theta)$、$J=r_z$、$B=r_u$、$Jt=-Bv$ 与 $J^\top\lambda=L_z$。在固定
的 $\lambda$ 处计算

$$
c=\nabla^2_{(z,u)}(\lambda^\top r)\begin{pmatrix}t\\v\end{pmatrix},\qquad
J^\top\dot\lambda=L_{zz}t-c_z,\qquad
\nabla_u^2 L(z^*(u))v=-B^\top\dot\lambda-c_u.
$$

不形成 Hessian（L19）。ForwardDiff 把 $J$ 与 $Bv$ 作为一个方向导数构建。
曲率 $c$ 是 $\partial_\epsilon\,\lambda^\top r(z+\epsilon t,u+\epsilon v)$
在 $\epsilon=0$ 处的梯度，最后一行是只在所选 $u$ 坐标中的一个梯度。于是输
入方向约花 $2n$ 个坐标的嵌套对偶，参数方向花参数个数，每块至多 12。只有残
差与损失被求导两次；根查找器从不被追踪。稠密状态 Jacobian 及其分解保留，
且穿过大参数树仍是前向模式：其代价是参数数除以 12 次残差求值。状态与热启
动固定、不带切向量。HVP API 本身没有更高阶规则。

方向可以是任意实向量：整数基向量在赋值时转换到原始浮点类型
（IL-M4-integer-direction）；ForwardDiff 对偶或非实方向被拒绝。解出状态重建
中的零偏导 ForwardDiff 对偶用类型化的空偏导元组显式处理
（IL-M4-zero-partials）。每个活动输入——输入向量、参数树、方向与初始状
态——在展平与求解前做设备检查，所以设备参数得到 CPU-only HVP 错误而非更深
处的失败（IL-M4-device-checks）。

求解原语的 ForwardDiff 嵌套与其余三个求解后端之上的 ForwardDiff 被拒绝。
ChainRules 拉回也有显式的嵌套反向守卫。请用专用伴随而非组合后端磁带；其他
原生的混合/嵌套 Enzyme/Mooncake 磁带不在受支持的 API 内。

`test/solver_numerics.jl` 记录迭代数并检查线性全轨迹 Broyden 一致、反向输
入闭式与非线性分支、固定状态、左/右与逆/求解预条件子约定，以及对照解析线
性解、标量二阶导数与一阶 IFT 梯度中心差分的 HVP。测量与完整验证记录在
[[LP-002 The Jacobian side is not implemented]]。

## Batch A：保留的 Broyden 历史（2026-10-27）

`KrylovIFT(precond=BroydenIFT())` 选入实际前向 `LimitedBroydenSolver` 的逆
历史。每次求解拥有自己的修正向量；没有全局缓存、没有重复求解。一个私有报
告把历史带过 AD 原语；公开返回仍是 `SolveReport`。每个后端把该历史传入线
性准备。重复的拉回只读它。

对 `H = scale*I + sum(aᵢ*bᵢ')`，左逆预条件子在前向求解中施加 H、在转置求
解中施加 H'（交换两个向量列表）。这也处理反向极性：历史近似实际所解坐标
（含其符号）的残差 Jacobian 的逆。它要求 `LimitedBroydenSolver` 与
`ldiv=false`；不支持的选择抛出。根热启动可能没有割线，只剩初始的缩放恒等。
淘汰或差的割线信息可能降低质量；不保证加速。收敛由原始残差决定。若重启的
GMRES 停滞，`BroydenIFT` 可以从真残差做至多两次额外修正求解。它们共享线性
迭代预算，`on_solve.iterations` 含修正。解非有限的修正在被接受之前被拒
绝：保留有限迭代与它自己的残差，报告说非有限（IL-M5-nonfinite）。精化之后
仍失败则抛出。

`test/lp002_batch_a.jl` 在一个旋转的、非对称的、病态的线性问题上测量
GMRES 计数：无预条件、Jacobi 与保留 Broyden。它在四个后端上把梯度对照
DenseIFT，显式检查 H/H' 的施加，并检查两个求解极性。计数不含前向根工作与
Jacobi setup；它们不建立墙钟加速。

### 外层 Enzyme 闭包边界

`examples/lp002_enzyme_limits.jl` 复现捕获数组的 DI 外层闭包的
`EnzymeMutabilityException`，然后以
`AutoEnzyme(function_annotation=Enzyme.Const)` 成功。隐式规则只在 Enzyme
选好外层函数的活动性之后运行。它无法回溯地注记那个闭包。自动改变任意 DI
调用需要拦截 DI/Enzyme 拥有的方法，且把每个捕获数组当常数可能丢弃有意活动
的闭包数据。没有安装这样的全局规则。库自己的导数已把其可调用物/上下文放
进 `DI.Constant`；任意外层 DI 函数的调用方必须自行选择注记或显式常数上下
文。这仍是上游/API 边界，可行的显式注记在 `test/lp002_batch_a.jl` 中测
试。

## 设备数组：LP-002 batch B（2026-10-27）

共享求解器把原始向量、稠密 Broyden 的逆与 limited Broyden 的割线向量保持
在输入后端上。其系数用问题的精度。GPUArraysCore 扩展用 `similar(observed,
n)` 分配缺失的设备初始猜测。缺失的 CPU 猜测用观测参数的浮点类型。

Jacobi setup 用广播构造基向量并读对角切片而不做宿主标量索引。GMRES 容差转
换到其 RHS 实元素类型：之前的 Float64 关键字在 Float32 RHS 上引发类型错
误。用户左/右逆算子、左 `ldiv=true`、Jacobi 与保留 Broyden 预条件在非对称
二维残差上检查。原始残差检查与收敛失败仍然有效。非常紧的默认容差在 Float32
下需要放松；API 不静默改变用户的收敛判据。

`test/device_arrays.jl` 用 `allowscalar(false)` 的 JLArrays、Float32/Float64、
闭式线性根与 IFT 乘积。两个求解极性都覆盖 Zygote 与 ForwardDiff。
ForwardDiff 对偶重建对整列广播而非逐根分量标量索引。Core 的设备 ForwardDiff
入口组装方向 DI 推前，避免原生向量播种。这每个活动坐标花一个方向，是小问
题参考，不是可扩展前向参数求导的主张。

被测栈上的 JLArrays 没有设备 LU。DenseIFT 尝试后端分解并在失败时报指向
KrylovIFT 的 ArgumentError；它从不把 Jacobian 拷到 CPU。DenseIFT 在硬件
GPU 上的成功未测试。Enzyme/Mooncake 设备求解/参数入口显式不支持。二阶伴
随与有限差分参考导数要 CPU 数组。不主张任何 CUDA/ROCm 执行或性能结果。

### AD 规则中保留的历史

`BroydenIFT` 保留来自共享 `solve_root(...; history)` 的修正向量。内部报告把
历史保存在其类型参数之外，所以即便残差控制历史数组类型，原生 Enzyme 规则
也有具体的返回类型。公开求解返回共享报告。保留历史不增加根或残差求值。

`test/lp002_batch_a.jl` 中既有的非对角历史 oracle 检查反向与批前向导数、
两个朝向、淘汰与热启动。聚焦复现还用显式越界检查。这不增加 Enzyme 设备或
嵌套 AD 规则。

## 有限差分步长与残差范数（2026-10-29，LP-019 项 4 与 10）

`fd_jacobian` 曾在元素类型中给 $u_j$ 加 $h = \varepsilon\max(1, |u_j|)$ 并除
以未舍入的 $h$。Float32 中探针 $1 + 10^{-7}$ 舍入到 $1 + 2^{-23}$，所以恒
等的 Jacobian 得出 1.1920929；Float16 中探针消失、Jacobian 为 0。即便
Float64 下恒等也给出 $1 + 5.8\cdot10^{-10}$。共享的 `fd_jacobian` 现在用两
个被舍入探针之间的实际距离。其 `step` 关键字默认
$\sqrt[3]{\epsilon_T}$，再按坐标缩放。`flow.jl` 的 `_divergence` 仍用带
`_fd_step` 与相对步 $\max(10^{-7}, \sqrt{\varepsilon_T})$ 的前向探针。

`_norm` 曾是 `sqrt(sum(abs2, v))`，会下溢：常残差 `[1e-200]` 配
`tol = 1e-210` 被 Picard、Broyden 与 limited Broyden 在第 0 次迭代报告收
敛，尽管没有根。现在是会重缩放的 `LinearAlgebra.norm`。在 `test/lp019.jl`
中测试。

评审后（2026-10-30）：默认步在元素类型定义 `eps` 时用它，对 ForwardDiff 对
偶即其原始类型的（Float16 对偶曾保持 $10^{-7}$ 与零增量）；不改变 $x$ 的步
抛出。`_norm` 以残差自身精度返回范数：转换到 Float64 曾使 $10^{-400}$ 的
BigFloat 残差下溢。

LP-114（Q44）：`_fd_step` 从原始值选增量（`LenticulumCore.stop_gradient`
剥 ForwardDiff 对偶），且返回的增量不带导数：AD 下被扰动的点恰好保留输入
的偏导，而不是步长注入一个假的。值路径逐位不变——原始输入给出与之前相同
的舍入增量。

`_flow_times` 在宿主与设备上用状态的原始实浮点类型提升两个显式端点。
NeuralODE 在调用该辅助器之前以状态精度解析省略的端点。SciML 用解析后的端
点提升初始状态。
