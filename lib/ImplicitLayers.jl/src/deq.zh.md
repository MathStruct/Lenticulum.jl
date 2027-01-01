#implementation

> `DEQFactor`：把不动点条件 $z = g_\theta(z,x)$ 保留为**残差**，于是极性
> 决定求解哪个通道。

> 来源：原始残差/伴随推导；代码：`deq.jl`、`../test/solver_numerics.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 图自由能的边方向

`DEQFactor` 声明 `Mycelium.uses_cavity == true`：其局部自由能在进入的点处求
值残差，即便点缺席时返回零。图自由能求值以 `ArgumentError` 拒绝附接的
`Emitting()` 边；若该通道也必须发消息请用 `Bidirectional()`。被允许边上缺
失的消息保留既有局部行为。见 [[free_energy]] 与
[[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 1. SciML 给你什么，又藏起什么

`DeepEquilibriumNetworks.jl` 构造一个 Lux 层。你交给它一个 cell 与一个
`NonlinearSolve.jl` 求解器，得到 `x ↦ z★(x)`——向一个方向解出的关系，求解
被封在函数里，诊断塞进 `st` 里的一个 `DeepEquilibriumSolution`。

那句话里的一切都是好工程，而没有一样还是关系。*是*关系的对象是残差：

$$r(x,z) = z - g_\theta(z,x), \qquad R_\theta = \{(x,z) : r(x,z) = 0\}$$

这正是 [[README]] 对隐式学习器的定义，逐字。`DEQFactor` 保留它，于是从一
个求解器得到两个方向：

| polarity | solves | who can do this |
|---|---|---|
| `x` observed, `z` unobserved | $z = g(z,x)$ for $z$ | SciML 的 DEQ，以及本包 |
| `z` observed, `x` unobserved | $z = g(z,x)$ for $x$ | **只有本包** |

同一残差、同一个 `BroydenSolver`、固定的变量不同。测试套件对线性 cell 用
闭式检查两者，并检查它们互为逆。

## 2. 能量是真正的向量能量

`pointwise_energyspace` 是 `EuclideanEnergySpace(dim z)`、
`pointwise_scalarisation` 是 `SquaredNorm`——残差作为取值于 $\mathbb{R}^n$
的对象返回，不塌缩成一个数。

这是 [[Scalar and Multivariate Energy]] 对每个隐式因子的要求，也是
`VariationalDiffusion.jl` 的因子给不出的（其 `predictor.md` §4.3 记录了该不
一致）。这里它免费到来，且恰是 IFT 需要的——那篇笔记的 §6.3 讲的就是需要
*向量*残差的 Jacobian。

博弈能量则是 `ScalarEnergySpace()` 与 `IdentityScalarisation()`：它装的是
平方残差，不是残差向量。

## 3. 反方向需要方残差

对 `x` 解 $z = g(z,x)$ 是 $\dim z$ 个方程、$\dim x$ 个未知量。除非
$\dim x = \dim z$，否则超定或欠定，根查找问的不是适定问题。

维度不同时 `supports_polarity` 拒绝该极性，`supported_polarities` 返回一个
元素而非两个——于是非方 DEQ 正确地报告 `isunidirectional == true`，即
*它真的只是一个 Lux 层*。测试断言了这点。

> 诚实的解读：DEQ 因子的双向性以形状巧合为条件。输入与状态宽度不同的
> DEQ——实践中是常态，因为输入通常是嵌入——是单向的，相对 `LuxFactor` 从本
> 包一无所获。有帮助的会是超定情形的最小二乘求解与欠定情形的正则化求解；
> 两者都未实现。

## 4. 实现困难

### 4.1 每条消息都是 `DiracBelief`

根查找返回一个点。传播*分布*需要 `deq_sensitivity` 已经算出的线性化——把协
方差推过 $\partial z^\ast/\partial x$——以及安放它的地方，即
`GaussianBelief`。

**`GaussianBelief` 过去住在顶层 `Lenticulum` 包**，所有 `lib/` 包都够不着。
它已移到 `LenticulumCore`（2026 年 10 月，[[The Equilibrium Family]] §5），
`VariationalDiffusion` 已经返回 Laplace Gaussian。本因子同样可行，从
`deq_sensitivity` 得
$\Sigma_y = (\partial z^\ast/\partial x)\,\Sigma_x\,(\partial z^\ast/\partial x)^\top$，
但未构建。

### 4.2 先验热启动求解

`prior` 参数提供求解器的初始猜测。返回的 Dirac 点不以该先验为条件；
`likelihood_message` 因此用默认的点透镜路径。冲突的硬先验无法与该点合并。
下面的透镜博弈把该不兼容记作无穷锚代价；它不把求解变成 Bayesian 条件化。
不提供分布式后验。

### 4.3 点信念熵约定

`local_free_energy` 返回 $\tfrac12\|r\|^2$ 而无熵项。博弈采用与 Mycelium 的
计数修正相同的零点信念熵约定；这不是 Dirac 相对 Lebesgue 测度的微分熵。图方
法也可以读 Gaussian 的均值，但不提供联合的分布式因子熵。于是，把这些残差
诊断与 Gaussian 因子混用不为所得的 Bethe 目标建立归一化边际似然解释。

### 4.4 初始猜测是零

除非热启动，`solve_state` 从 $z_0 = 0$ 出发。`SkipDeepEquilibriumNetwork` 的
存在恰是因为*学得的*初始猜测 $z_0 = h_\phi(x)$ 收敛快得多并正则化训练。那是
求逆上的第二棵参数树——[[Inversions and Bayesian Lenses]] 的
`AmortisedInversion` 情形——实现它会使本因子成为项目里第一个真正有两个参
数化一半的因子。未做。

### 4.5 灵敏度与训练

`deq_sensitivity(f, x, zstar, ps, st; wrt=:x, ad=nothing)` 默认中心差分；
`wrt=:ps` 选展平参数。提供 ADTypes 后端则用 DI 残差导数。
`solve_state(...; ad)` 还有可选的 ChainRulesCore、ForwardDiff、EnzymeCore
与 Mooncake 扩展，经解出状态实现 IFT；见 [[solve]]。
`DEQFactor(...; ift=DenseIFT())` 保留稠密 LU 为默认。
`DenseIFT(state_ad=AutoForwardDiff())` 在 Zygote 对参数求导时取状态 Jacobian
为前向（Q57；数字在 `bench/path_profiles.md`）。
`ift=KrylovIFT(; rtol, atol, itmax, memory, precond)` 在全部解出状态 AD 规则
中经 ImplicitSolvers 选择无矩阵 GMRES。加载 DifferentiationInterface 以准备
残差乘积。不收敛则抛出。
不管该选项，`deq_sensitivity` 仍是稠密参考。算子乘积、存储、后端选择与 200
维 oracle 见 [[solve]]。其进入状态在迭代中固定、在根处前进一次。

对 $z^*=(I-W)^{-1}(Ux+b)$，扰动满足

$$
\delta z^*=(I-W)^{-1}(\delta W z^*+\delta Ux+\delta b).
$$

`test/parameter_ad.jl` 把该参数 Jacobian 对照 ForwardDiff、Zygote、Enzyme、
Mooncake 与中心差分，并检查解出状态上的标量损失。`energy_gradient` 与
`free_energy_gradient` 则给固定的进入终点计分，所以其 DEQ 参数导数不需要根
求解。图 `parameter_step` 用后者目标与固定消息；它不穿过消息调度反向传播。

相关：[[solve]]、[[luxfactor]]、[[neuralode]]、[[DEQ as a Relation]]、
[[The Equilibrium Family]]、[[Scalar and Multivariate Energy]]、[[Implicit Learners]]

## 进入因子博弈与解出点透镜博弈（LP-009）

`free_energy(f, π, y, ps, st)` 沿用 `GaussianFactor` 的固定通道顺序：
`π` 是第一通道（`x`）上的进入点，`y` 是第二通道（`z`）上的点。这对应反向拆
分，`x` 未观测、`z` 观测；因子方法不取极性，也不为前向求解重释参数。两者都
必须是 `DiracBelief`。方法把它们传给 `local_free_energy`；熵是标量零。其他
信念抛出，因为没有定义分布式残差期望。

`lens = first(assemble(f, p, ps, st))` 把关系限制到极性 `p`。
`free_energy(lens, π, inputs, ps, st)` 运行该求逆并在其返回点处求值残差，加
上未观测通道上的先验代价。这里 `inputs` 是命名的 Dirac 观测（或直接那个
Dirac）。平凡先验代价为零，Dirac 只在同一点为零、其余处无穷，真正的
Gaussian 收其相对均值的二次惩罚。不收取归一化常数。这就是 Definition 20 的
期望在求逆之下所在之处，带零点信念熵。有限的通道精度不软化 Dirac 先验；软观
测与奇异 Gaussian 锚抛出。求解器仍只用先验作热启动。

对未知量 `u` 仿射的残差，根为 `u*`，

$$
\tfrac12\|r(x,u_0)\|^2 = \tfrac12\|J_u(u_0-u^*)\|^2.
$$

于是进入因子能量等于解出残差能量（根处为零）加一个精度 `J_u'J_u` 的锚。
`energy_jacobian` 提供该度量；调用方选择它，透镜博弈不发明先验。对
`g(z,x)=z/2+x`，在 `x=1,z₀=3`，根是 `z*=2`、`Jz=1/2`，两侧都是
`½(1/2)²=1/8`。反向在 `z=3,x₀=1`，根是 `x*=3/2`、`Jx=-1`，再次给出
`½(1/2)²=1/8`。

`test/conformance.jl` 检查两个完整因子博弈（无 `game_gap`）、解出点透镜博
弈、硬先验无穷与精确线性恒等式。其非线性 cell 有 `r= z+z²/4-x`，`x=3` 处根
`z*=2`，`Jz=2`。在 `z₀=2+h` 处进入能量是 `2h²+h³/2+h⁴/32`；Gaussian 锚代价
`2h²`。间隙 `h³/2+h⁴/32`，在四个减半步长处检查。残差近似是一阶的
（Gauss–Newton），绝对能量误差为立方、在根附近一般相对能量误差为一阶。

给任意点计分用 `energy`/`scalar_energy`，即
[[L-ADR-0003 Pointwise energy and free energy are separate levels]] 的逐点
层，不是 `free_energy` 上的关键字。共享的实现与限制：[[point_game]]。

解出状态 IFT AD 接受 `AutoForwardDiff()`、`AutoZygote()`、`AutoEnzyme()` 与
`AutoMooncake()`。普通的 `AutoEnzyme()` 无需 runtime activity 即适用于这些
DEQ 规则；内置的 ODE 阶段折叠要求显式的 runtime-activity 模式（见
[[neuralode]]）。加载 DI、后端与（Enzyme/Mooncake 的）ForwardDiff；缺失扩
展与其他求解后端在求解前被拒绝。把后端传给 `solve_state` 与外层导数。捕获
数组的 Enzyme 外层闭包需要 DI 常数上下文或
`function_annotation=Enzyme.Const`；限制与复现见 [[solve]]。硬件 GPU 执行未
测试；JLArrays 子集见下文。二阶用下面专用的稠密 `deq_hvp` API。

## 求解器数值与另一个极性（2026-10-27）

`LimitedBroydenSolver(; memory=20, maxiters=100, tol=Tolerance(), init_scale=1)`
是选入的原始计算，$O(mn)$ 存储。默认仍是稠密 `BroydenSolver()`。无淘汰时
到舍入为止复现其迭代；有限内存丢弃最老的秩一修正。第一步是单位
`init_scale` 的 Picard，否则是阻尼 Picard。紧凑更新及其限制见 [[solve]]。

LP-002 的“reverse-input”项指 `solve_input(...; ad)`：固定 $z$、对 $x$ 求
解，然后对观测的 $z$ 与参数对该解求导。`solve_state` 的输入导数已被覆盖。
对线性 cell：

$$
x^*=U^{-1}((I-W)z-b),\qquad
\delta x^*=U^{-1}((I-W)\delta z-\delta Wz-\delta Ux^*-\delta b).
$$

ForwardDiff、ChainRules/Zygote、Enzyme 前向/反向与 Mooncake 现在经共享的求
解原语实现该一阶 IFT，包括稠密与预条件 Krylov 求解。一个内部的问题适配器
改变哪个残差坐标是未知量。热启动、报告与返回的 Lux 状态没有切向量。AD 方
程固定进入状态、在根处前进一次。既有的无 AD 反向求解保留遗留状态穿线，所以
有状态的 AD 与无 AD 求解不必一致。分支选择仍是求解器的事；导数局部于其收敛
的、非奇异的分支。非方系统、不收敛与奇异残差 Jacobian 在 AD 中仍是错误。

`KrylovIFT` 接受左算子，或返回算子或 `(; left, right)` 的工厂。`ldiv=false`
用 `mul!` 施加逆预条件子，`ldiv=true` 用 `ldiv!`。工厂收到 `transposed` 标志
必须尊重之。内置的 `JacobiIFT()` 用 $n$ 次乘积探查当前算子对角并存 $n$ 个表
项。`on_solve` 记录每个 RHS 的迭代数与实际残差。完整契约、setup 代价与最终
残差策略在 [[solve]]。

对只依赖前向不动点的标量损失，用
`deq_hvp(loss, f, x, ps, st, v; wrt=:ps, ad=AutoForwardDiff())`。`:x` 选输入
Hessian 块，`:joint` 以先输入后参数的次序含输入/参数混合块。结果是指定坐标
中的平坦向量。一个专用的二阶伴随在一个根处对残差与损失求导两次；不对求解
器轨迹求导。只支持稠密 CPU 实数的 ForwardDiff 残差/损失导数。导数只沿方向
并在选定坐标中取（L19，[[solve]]）；稠密状态 Jacobian 保留。反向极性用下
面的 `solve_input_hvp`。Krylov HVP 与任意 AD 嵌套仍不支持。不支持的后端选
择与检测到的嵌套原语导数抛 `ArgumentError`；请用专用 API。

`test/solver_numerics.jl` 把反向导数对照上面的闭式、一个非线性被选分支与参
考差分。HVP 测试对照解析线性解（含混合块）、解析标量二阶导数与一阶 IFT 梯
度的有限差分。运行测量见 LP-002。

## Batch A：反向输入二阶（2026-10-27）

`solve_input_hvp(loss, f, z, ps, st, v; wrt=:ps, ad=AutoForwardDiff(), x₀=...)`
经输入问题适配器用同一个稠密二阶伴随。`:z` 选观测状态；`:joint` 把观测状态
排在展平参数之前。损失只是解出输入的函数。进入状态固定；分支选择用
`x₀`。要求方形维度、收敛的根与非奇异的输入残差 Jacobian。后端、稠密存储与
嵌套限制与 `deq_hvp` 相同。

在 [[solve]] 的推导中把未知量换成 x、观测坐标换成 z；方程与符号不变。
`test/lp002_batch_a.jl` 把线性混合 Hessian 块对照闭式逆与一阶 IFT 梯度的有
限差分。对 `x=sqrt(z-a*z²-b-bias)` 检查解析二阶状态导数与完整联合 Hessian
乘积。不对根迭代求导。

## 设备一阶规则（2026-10-27）

`test/device_arrays.jl` 用禁用标量索引的 JLArrays 覆盖两个极性下 Picard、稠
密 Broyden 与 limited Broyden 的根。设备默认热启动跟随观测数组的存储与精
度；显式猜测仍选择自己的存储。CPU 默认不变。观测通道与参数的 IFT 梯度都和
线性闭式匹配（含选入的 KrylovIFT，包括保留的 Broyden 与 Jacobi 预条件）。
活跃热启动导数为零。DenseIFT 在 JLArrays 上没有可用的 LU 并给出清楚错误；
不提供宿主回退。Enzyme/Mooncake 设备规则、设备 HVP 与复数规则不支持。存
储、容差与 ForwardDiff 方向代价见 [[solve]]。

耦合的 Mycelium 重放经 DI 扩展的私有 gradient-message 钩子把所选 AD 后端传
给 DEQ 消息求解。两个消息方向现在都用 IFT 规则，在 JLArrays 上以非零的下游
线性损失检查。原始的 ChainRules/Zygote 推断重放同一原语。ForwardDiff 请用
带显式 `ad` 的图梯度入口；原始隐式 `infer!` 不是自动的后端选择接口。带非空
Lux 状态的反向输入消息重放抛出，因为遗留原始状态穿线与固定状态 IFT 定义不
同的方程。普通推断/默认对角训练不变。

原始 ForwardDiff 的 DEQ 消息现在以指向显式图梯度驱动的 ArgumentError 拒绝
对偶值的无注记求解，防止意外的根迭代求导。普通原始消息不变。

## 以其残差训练且状态被观测（2026-11-05，LP-022）

$\tfrac12\lVert z - g(z, x)\rVert^2$ 不是 $z$ 的密度：$z$ 观测时，一个在 $z$
上是恒等的 cell 满足每一对。`test/lp022.jl`（50 对
$z = 2x + 0.3 + 0.1\varepsilon$，线性 cell）：生成关系处 $F = 0.237$，恒等
cell 处 0，两点连线上损失是 $(1-t)^2F$。仅 $W$ 中的梯度是 0.62（等于闭式与
有限差分），所以该坐标先离开 1。
`Mycelium.learns_unnormalised(f::DEQFactor, observed)` 在状态通道被观测时为
真，所以 `free_energy_gradient` 发出警告；仅输入被观测则不。选项：把残差
写成 $z - h(x)$ 且 $z$ 在 $h$ 之外、对解出状态取损失、或会使其成为 $z$ 的密
度的对数行列式 $\log\lvert\det(I - \partial_z g)\rvert$（未实现）。见
[[Why Learned Relations Do Not Collapse]]。

自 2026-12-27（L13）起，还有一个给残差能量本身的损失：只扰动状态的
[[energy_discrepancy]]。线性 cell 于是学会回归并经 $1-W$ 学会其噪声的精度；
恒等 cell 的损失是 $\log\frac{1+M}{M}$，高于拟合的
（`lib/ImplicitLayers.jl/test/energy_discrepancy.jl`）。只对该 cell 测试。

## LP-113 回归检查

原始求解、DI 求解与 ForwardDiff HVP 在使用前验证观测输入长度。这防止坏的
输入长度在 IFT 规则中移动输入/参数的分界，包括 ChainRules 与 ForwardDiff 之
下。同一检查也用于反向极性。参数为空时，联合向量是作为浮点向量的输入（数组
是 `vec(float.(x))`，元组或标量是 `float(eltype(x))`），于是保留输入的元素
类型与数组后端；矩阵输入仍给向量。检查在 `test/lp113.jl`（IL-H1 与 IL-H7，
含 Q33 评审的各情形）。

每个准备好的 Krylov 系统在用其可变 DI 准备的求解周围有一把锁。这重用准备
残差乘积的工作，同时防止并发拉回同时共享其缓冲。求解观察器在释放锁之后运
行。`test/lp113.jl`（IL-H2）把一个保存的拉回的并发调用与串行调用比较。

## 对照 DeepEquilibriumNetworks.jl（Q17）

`bench/ecosystem_layers/layers.jl`，第 1 与第 3 部分（2026-12-28；
DeepEquilibriumNetworks 2.8.3，Julia 1.12，仅 CPU，单 BLAS 线程；完整输出在
旁边的 `results.txt`）。cell 是 $z=\tanh(Wz+Ux+b)$，$\lVert W\rVert_2=0.9$，
损失 $\tfrac12\lVert z^*\rVert^2$，Zygote 取 $W$、$U$、$b$ 的梯度。两者都在
残差 2-范数 $10^{-10}$ 停止。误差相对闭式；时间是编译后重复调用的最小值，
ms；字节是梯度的。他们的求解器取 `alpha = -1`：其残差是 $g(u)-u$，用恒等而
非负恒等时其有限内存 Broyden 不收敛。

| $n$, inputs | | solve | gradient | allocated | error of the gradient |
|---|---|---|---|---|---|
| 10, 1 | ours, ForwardDiff state Jacobian | 0.014 | 0.061 | 0.07 MB | 7e-11 |
| | theirs, Broyden | 0.014 | 0.59 | 0.18 MB | 6e-11 |
| 100, 1 | ours, ForwardDiff state Jacobian | 0.66 (dense adjoint: 0.40) | 2.1 | 3 MB | 1e-11 |
| | theirs, limited-memory Broyden | **0.11** | 3.5 | 4 MB | 1e-08 |
| | theirs, Broyden with GMRES adjoint | 0.53 | 4.0 | 5 MB | 6e-11 |
| 100, 32 | ours, limited Broyden, ForwardDiff Jacobian | 7.4 | 51 | 98 MB | 2e-11 |
| | theirs, limited-memory Broyden | **4.2** | **14** | 13 MB | 2e-08 |
| | theirs, Broyden | 1343 | 1418 | 586 MB | 2e-08 |
| | theirs, limited Broyden, one input at a time | 4.0 | 86 | 112 MB | 2e-08 |
| 300, 1 | ours, limited Broyden, ForwardDiff Jacobian | 1.9 | 26 | 26 MB | 2e-11 |
| | theirs, limited-memory Broyden | **0.74** | **11** | 26 MB | 1e-08 |

**我们更差之处。**他们的有限内存 Broyden 在单系统上从 $n=100$ 起快约 2 到
4 倍（以及 $n=10$ 的批），批 32 或 $n=300$ 时其梯度比我们最好的便宜 2 到 4
倍，精度更松（其默认伴随停在误差 $10^{-8}$；紧容差的 GMRES 伴随给
$10^{-10}$ 到 $10^{-11}$，且只测了稠密 Broyden）。`DEQFactor` 一次解批的一
列；他们把它当一个系统解，有限内存下快、稠密 Broyden 或 Newton 下不快
（$n=100$、32 输入时以秒计）。我们的默认 `DenseIFT()` 从 Zygote 取状态
Jacobian、在那里分配 640 MB；`DenseIFT(; state_ad = AutoForwardDiff())` 要
100 MB，是小状态该用的。我们的 GMRES 伴随为何分配 600 MB 未查。

**我们更好之处。**小状态单输入时梯度最多便宜 10 倍。后端与数组（$n=4$，第
3 部分）：

| | ours | theirs |
|---|---|---|
| Zygote, ForwardDiff | yes | yes |
| Enzyme reverse, Mooncake | yes | no（这些版本里按脚本调用时报错） |
| JLArrays, solve and gradient | yes with `KrylovIFT()`; `DenseIFT()` no | solve with Broyden yes; gradient only with a GMRES adjoint; Newton no |

JLArrays 拒绝 BLAS 与 LAPACK，所以稠密分解的“no”未必是 CUDA 上的
“no”。未用 GPU。

**为何保留自己的。**不是为了速度，小状态除外。`DeepEquilibriumNetwork`
向一个方向求解；因子保留残差并对任一通道求解（§1、§3），两者同一套规则。
Enzyme 与 Mooncake 能对它求导。有二阶伴随（`deq_hvp`；他们的未试二阶）。
求解器与伴随子是 [[roots]] 与 [[adjoint]]，其他包共享。写成 `(z, x)` 的 Lux
层的 cell 两边都能跑，脚本的正是。

留开放：把批当一个系统求解并求导（其有限内存数字显示其价值）。未测：
GPU、Float32、带保持状态的层的 cell、收缩常数接近或超过 1。
