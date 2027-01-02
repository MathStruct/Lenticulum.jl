# [ImplicitLayers](@id implicitlayers)

```@meta
CurrentModule = ImplicitLayers
```

SciML 的隐式层——**深度平衡网络（DEQ）**与**神经 ODE**——作为因子。

不硬依赖 SciML：既不需要
`DeepEquilibriumNetworks.jl`，也不需要 `DiffEqFlux.jl`，因为这些包装器需要的是内层 Lux 网络，而不是组装好的层。

## 三个包装器，差别是实质性的

| 包装器 | 你提供什么 | 极性 |
|---|---|---|
| `LuxFactor` | **组装好的** `DeepEquilibriumNetwork` / `NeuralODE` | 1 |
| `DEQFactor` | **单元** ``g_\theta(z,x)`` | 2，当残差为方阵时 |
| `NeuralODEFactor` | **动力学** ``f_\theta(z,t)`` | 2，总是 |

`LuxFactor` 目前支持 SciML 生态中的任意对象，且不向它提出要求。它提供图成员资格、参数管理和自由能记账——以及一个方向，因为 Lux 层早已选定哪一侧是输入。

另外两个包装器保留*关系*，而不是已经求解出的函数，因此支持两个方向：

```julia
# 一个 DEQ：保留残差 r(x,z) = z - g(z,x)
f = DEQFactor(my_cell, (x = 4, z = 4); solver = BroydenSolver())
solve_state(f, x, ps, st)     # 解出 z —— SciML 的 DEQ 所做的
solve_input(f, z, ps, st)     # 解出 x —— 它无法被要求做的
```

反向求解需要 ``\dim x = \dim z``；否则残差不是方阵，`supports_polarity` 会拒绝那个方向，而不是勉强求解该方向。

## 可选的自动微分

加载 `DifferentiationInterface`、`ADTypes` 与你的后端包。对 DEQ 求解，把 `ad=AutoForwardDiff()`、`AutoZygote()`、`AutoEnzyme()` 或 `AutoMooncake()` 传给
`solve_state` 或 `solve_input`。EnzymeCore/Mooncake 扩展还需加载 ForwardDiff。这些弱扩展实现 IFT（隐函数定理），不对求根迭代本身求微分。输入和参数导数都已用线性单元
的闭式解及有限差分检验。要求根已经收敛；残差
Jacobian 奇异时会抛出异常。两个求解极性都有一阶规则。在 AD 求根过程中，Lux 状态始终固定，只在最终根处更新一次。求解报告、初始猜测和状态都没有切量。

`deq_sensitivity(...; wrt=:ps, ad)` 直接给出稠密的参数敏感度。
`DEQFactor(...; ift=DenseIFT())` 默认为稠密 LU。要使用免矩阵的 IFT
规则，加载 DifferentiationInterface 并选择 `ift=KrylovIFT(rtol=1e-10, atol=1e-12, itmax=400, memory=20, precond=JacobiIFT())`。ImplicitSolvers 的 GMRES
在前向模式用残差 JVP、反向模式用 VJP。它每轮重启后检查原始残差，不收敛则抛出异常。四个后端都已对照线性精确解检验，包括一个禁止稠密状态-Jacobian API 的
200 维压缩例子。
`deq_sensitivity` 始终采用稠密形式。原生 Enzyme/Mooncake 规则在稠密模式下保留原有的内层 ForwardDiff 路径；在 Krylov 反向模式下，二者分别使用各自的反向后端。硬件 GPU 执行仍未测试；见下文的 JLArrays 子集。下文介绍专用的稠密二阶乘积。捕获数组的 Enzyme 外层闭包需要 DI 常量上下文或
`AutoEnzyme(function_annotation=Enzyme.Const)`；复现脚本见 `solve.md`。

Core 的 `energy_jacobian(...; wrt=:ps, ad)`、`energy_gradient` 与
`free_energy_gradient` 适用于 DEQ、NeuralODE 和带评分的 Lux 因子。内建
Euler/RK4 端点流以函数式方式传递 Lux 状态，并用
ForwardDiff、Zygote、Mooncake 与 Enzyme 对离散映射求微分。对 Enzyme，请传
`AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))`（或 Forward）：常量模型和阶段内存会穿过一个活动的 fold，因此需要运行时活动性。因子导数和图训练入口会在 AD 前检查模式；缺失时，针对该配置抛出
`ArgumentError`。任意外层 DI 调用必须自行选择运行时活动性。普通的 `AutoEnzyme()` 适用于 DEQ 和带评分的
LuxFactor 路径。ODE 的活动性检查不要求 ForwardDiff，但 DEQ IFT 要求。
`neuralode.md` 描述了这一活动性要求。测试推导两种标量离散导数，检查非空 Lux 状态，并用 Mycelium 的图
`parameter_step` 拟合已知的 ODE 参数。`LuxFactor(...; dims=(nin,nout), residual=true)` 启用平方端点残差评分；默认包装器仍将能量计算委托给下游损失。

## 预条件与二阶

`KrylovIFT(precond=M)` 使用左算子。工厂
`precond=ctx -> (; left=M, right=N)` 可根据当前问题构造任意一侧；
`ctx.transposed` 用于区分反向求解。省略的一侧视为恒等算子。默认 `ldiv=false` 时，通过 `mul!` 应用近似逆；`ldiv=true`
应用 `ldiv!`。工厂也可以只返回单个左算子。`JacobiIFT()` 用 n 次算子探测和 O(n) 存储提供对角逆；对角元过小或非有限时抛出异常。`on_solve=r -> ...` 会针对每个右端项分别收到一个包含 `iterations`、
`residual` 和 `solved` 的命名元组。即使使用预条件，也会检查最终原始残差。内建逆要求 `ldiv=false`。

`BroydenIFT()` 将实际的 `LimitedBroydenSolver` 前向逆历史复用作左预条件子，并在伴随求解时取转置。选择
`DEQFactor(...; solver=LimitedBroydenSolver(), ift=KrylovIFT(precond=BroydenIFT()))`。历史只属于单次求解，没有共享缓存，也不会额外求根。其他求根求解器会抛出异常。热启动可能不产生割线，有限的存储可能丢失有用的信息；性能因问题而异。

```julia
using ForwardDiff, DifferentiationInterface, ADTypes
hv = deq_hvp(z -> sum(abs2,z)/2, f, x, ps, st, v;
             wrt=:ps, ad=AutoForwardDiff())
```

这一专用二阶伴随使用稠密残差和损失导数计算
`loss(zstar)` 的展平 Hessian-向量积，且不微分求根迭代。`wrt=:x` 选择输入；`:joint` 依次选择输入和展平后的参数，并包含混合块。损失只能通过求解出的状态依赖输入和参数。仅支持 `DenseIFT()`、CPU 实浮点数组和 `AutoForwardDiff()`。状态 Jacobian 为稠密矩阵。参数采用前向模式微分，且仅在 `wrt` 选中参数时微分。不支持的后端选择会抛出
`ArgumentError`；一阶求解规则的任意嵌套不受支持。测试将线性乘积与闭式解对照，并检查非线性标量二阶导数及一阶 IFT 梯度的有限差分。

`solve_input_hvp(loss, f, z, ps, st, v; wrt=:ps, ad=AutoForwardDiff(), x₀=...)`
将同样的稠密伴随扩展到 `loss(xstar)`。`wrt=:z` 选择观测状态；
`:joint` 依次选择观测状态和参数，并包含混合块。它与 `deq_hvp` 在稠密计算、CPU、后端和损失方面的限制相同。

不带 AD 的 `solve_input` 保留遗留的状态传递方式。其 AD 路径固定传入状态，并在根处更新一次；有状态的单元在这两条路径中可能得到不同的根。两种求解极性的 AD 规则都将热启动的导数设为零。仅维度构成方阵并不能保证根非奇异。

## 神经 ODE 的端点积分

只要解在两个方向上唯一存在，连续流就有逆。数值反向积分近似这个逆；Euler/RK4 并不反转其离散前向映射，即使在精确算术下也是如此。两个端点极性都受支持：

```julia
f = NeuralODEFactor(my_net, 4; tspan=(0.0,1.0), integrator=RK4Integrator())
flow_forward(f, z₀, ps, st)
flow_reverse(f, z₁, ps, st)
flow_logdet(f, z₀, ps, st)
```

`RK4Integrator(steps=50)` 仍是默认。Euler 的往返误差是 ``O(h)``。
RK4 的前向误差为四阶，对光滑动力学有 ``O(h^4)`` 的往返界；标量线性情形的往返界更紧，为 ``O(h^5)``。标量线性情形下，步长减半时，往返误差比为 32；前向误差比为 16。`lib/ImplicitLayers.jl/examples/flow_roundtrip.jl` 复现了实现笔记中的表：在 ``a=-5,T=1,N=50`` 时，Euler 的残差是 0.394994，起点误差
20.9%；RK4 的是 ``6.953127\times10^{-7}``。在 ``N=1`` 时 RK4 的是 895.18。单独反演压缩流会将绝对端点扰动放大
``e^{|a|T}``；更好的积分器无法消除这一条件数问题。

## 可选的 OrdinaryDiffEq 扩展

安装求解器子包，然后与 `ImplicitLayers` 一起加载：

```julia
using ImplicitLayers, OrdinaryDiffEqCore, OrdinaryDiffEqTsit5, OrdinaryDiffEqSDIRK
adaptive = SciMLIntegrator(Tsit5(); reltol=1e-9, abstol=1e-12)
fixed = SciMLIntegrator(ImplicitMidpoint(); adaptive=false, dt=0.02,
                       reltol=1e-12, abstol=1e-12)
f = NeuralODEFactor(my_net, 4; integrator=fixed)
```

Core/SciMLBase 提供求解接口；Tsit5 与 SDIRK 提供所选算法。它们是弱依赖，因此无需安装完整的 OrdinaryDiffEq 总包或其他求解器。测试环境解析的版本为 Core 4.19.0、Tsit5 2.1.5 和 SDIRK 2.9.8。

该扩展求解任一时间方向上的非原地 `ODEProblem`，只返回最终状态。扩展会自动给正的 `dt` 配上相应时间方向的符号，禁用中间存储，并拒绝失败或不完整的求解。CNF 的散度是有限差分迹，作为增广状态积分；内建求积方式不变。每次 RHS 求值都会传递 Lux 状态，包括被拒绝的阶段和散度探测。

`inversion_kind` 对 Euler/RK4 和自适应 Tsit5 返回 `SolverInversion(integrator)`。中点法和梯形法是对称方法（[Hairer–Lubich–Wanner II.3](https://doi.org/10.1007/3-540-30666-8)）；当 `adaptive=false`，网格匹配（`dt` 整除区间），使用默认步长限制器，且只设置 `dt`、`adaptive`、`abstol`、`reltol`、`maxiters` 这些选项时，该类型特征允许使用 `ExactInversion`，精度达到非线性求解容差和舍入误差。`assemble` 还要求空的
Lux 状态。这里指离散逆，并不表示对连续 ODE 的精确性。测试用 `abstol=reltol=1e-12` 并检查相对往返残差低于 ``10^{-10}``。

加载 SciMLSensitivity 以启用 SciML 端点参数 AD：

```julia
using SciMLSensitivity, OrdinaryDiffEqTsit5
itg = SciMLIntegrator(Tsit5(); abstol=1e-12, reltol=1e-10)
# 可选的连续伴随：
adjoint_itg = SciMLIntegrator(Tsit5(); abstol=1e-12, reltol=1e-10,
    sensealg=GaussAdjoint(autojacvec=ZygoteVJP()))
f = NeuralODEFactor(my_net, 4; integrator=itg)
J = energy_jacobian(f, z0, nothing, y, ps, st; wrt=:ps, ad=AutoZygote())
```

参数量较小时，默认的 `sensealg=nothing` 会解析为 `ForwardDiffSensitivity()`，与 [SciMLSensitivity 手册](https://docs.sciml.ai/SciMLSensitivity/stable/manual/differential_equation_sensitivities/#Choosing-a-Sensitivity-Algorithm) 的建议一致。展平后的 Lux 参数通过 `ODEProblem.p` 传入，RHS 中另带一个零值形状模板。在默认的 `state_policy=:threaded` 下，敏感度路径要求传入和返回的 Lux 状态递归为空。非空状态的原始求值和参考差分保留原有的状态传递方式；因子/图 AD 在追踪前拒绝这一组合。

启用 `NeuralODEFactor(...; state_policy=:fixed)` 可对非空状态作函数式处理。所有 RHS 求值都将传入状态视为常量；积分成功后，在最终端点/时间再求值一次以产生返回状态。
Euler/RK4 也实现这一可选策略，但默认仍在各阶段之间传递状态。状态本身不求微分。就地状态变更和固定状态下的
`flow_logdet` 不受支持。

测试在两个方向上覆盖 Tsit5、Vern7（`OrdinaryDiffEqVerner`）和刚性 Kvaerno3/KenCarp4
（`OrdinaryDiffEqSDIRK`），并包含默认敏感度、
`InterpolatingAdjoint` 和 `GaussAdjoint`（`ZygoteVJP`）。ForwardDiff、Zygote 和
Mooncake 的梯度与仿射闭式解及固定状态 RK4 对照。反向的 Kvaerno3/InterpolatingAdjoint 组合在测试栈上无法通过闭式
oracle，并在因子/图 AD 入口抛出异常。请改用 GaussAdjoint、
KenCarp4 或直接的 AutoForwardDiff。原始求值仍可用；
`examples/lp002_sciml_adjoint_limit.jl` 直接展示失败的梯度。还在默认 Tsit5 敏感度下测试了具有运行时活动性的 Enzyme 反向标量损失梯度：
`AutoEnzyme(mode=Enzyme.set_runtime_activity(Enzyme.Reverse))`。不支持返回向量的 Enzyme split-reverse Jacobian（`energy_jacobian`
抛出异常；计算 Jacobian 请改用其他后端）。Enzyme 前向模式在测试栈的 OrdinaryDiffEq 回调初始化中会失败，并在因子/图入口报告配置错误。
`examples/lp002_enzyme_limits.jl` 复现这一失败及外层闭包注解的边界（捕获数组的外层闭包可能抛出 `EnzymeMutabilityException`，具体取决于该闭包和 Enzyme 版本；`function_annotation=Enzyme.Const` 或 DI 常量上下文可行）。不声称支持其他求解器/sensealg 组合下的 Enzyme。任意外层 DI 调用必须自行执行这些限制。

敏感度选择不改变求逆标签和反向语义。
CNF/散度 AD、回调、GPU 和更高阶流导数均未测试。连续伴随内部可能保留中间轨迹。Backsolve
的反向条件数问题仍然存在。

## 求解器

`PicardSolver` 反复应用该层，并在压缩区域收敛。
`BroydenSolver` 是免导数拟牛顿法，在许多 Picard 发散的问题上收敛；它是默认值，
`DeepEquilibriumNetworks.jl` 也使用它。

`LimitedBroydenSolver(memory=20)` 可启用 good inverse Broyden，最多进行 20 次秩一修正，存储和工作量均为 O(memory*n)，且不构造稠密逆。不淘汰修正时，其迭代与稠密 Broyden 在舍入误差内一致。`init_scale=1` 时第一步为
Picard，否则为阻尼 Picard。丢弃旧修正可能减慢收敛；没有线搜索。

求根求解器默认使用 `ImplicitSolvers.Tolerance()`，绝对和相对分量按原始残差的精度选择。相对分量随当前迭代点的范数缩放。实数 `tol` 表示要求使用绝对界。共享的 `SolveReport` 记录收敛性、迭代次数、原始残差、函数求值次数和终止原因。

`ift_sensitivity` 实现隐函数定理，
``\partial z^\ast/\partial x = (I - \partial_z g)^{-1}\partial_x g``——只需一次线性求解，无需展开。

## 已知缺口

- 稠密 IFT 仍是默认。Jacobi 的构建每个坐标需要一次算子探测。
- SciML 支持限于上面测试过的求解器/后端/状态策略组合；散度 AD 与 Enzyme 前向端点 AD 仍是开放问题。
- 二阶 IFT 限于上述两个极性的专用稠密伴随。
- 内建的显式方法没有误差估计，在粗糙或刚性的问题上可能发散。可选求解器既不消除逆的条件数问题，也不提供 GPU 支持。
- 每个求逆都返回 `DiracBelief`。

## API

```@index
Modules = [ImplicitLayers]
```

```@autodocs
Modules = [ImplicitLayers]
```

## 博弈量与一致性

默认的 LuxFactor 要求 Dirac 输入观测 `y`，博弈能量和熵的贡献均为零。`residual=true` 时，其博弈改为按第一/第二通道的顺序对 Dirac 端点评分，点信念熵为零。DEQFactor 和 NeuralODEFactor 实现两种博弈：

- `free_energy(f, π, y, ps, st)` 对传入的 Dirac 点评分：`π` 位于第一通道
  （`x` 或起点），`y` 位于第二通道（`z` 或终点），遵循 GaussianFactor 的固定顺序。对这些消息，它等于 `Mycelium.local_free_energy`。熵为标量零；非 Dirac 参数会抛出异常。
- `lens = first(assemble(f, p, ps, st))` 把关系限制到一个极性上。
  `free_energy(lens, π, inputs, ps, st)` 执行该求逆，并对返回的点评分：评分由残差能量和未观测通道上的一个锚组成。`inputs` 包含一个命名 Dirac
  观测，或直接包含该 Dirac。平凡先验的代价为零；不相容的硬
  Dirac 先验代价为无穷；正常高斯先验的代价是相对于其均值的
  ``\tfrac12(u^*-\mu)^\top\Lambda(u^*-\mu)``，不含归一化常数。求逆仍只将先验用作热启动（DEQ），或忽略先验（ODE）。软观测、奇异的高斯锚和其他先验族会抛出异常。通道精度不会软化 Dirac 先验。

透镜博弈是在点求逆下取定义 20 中的期望，点信念熵为零。两种博弈都在 `ScalarEnergySpace()` 中返回 `(F, st)`；
`scalar_free_energy` 也接受这些透镜和标量化覆盖 `σ`。对任意点评分应使用 `energy`/`scalar_energy`（L-ADR-0003），而不是 `free_energy`
关键字。

若残差关于未知量仿射，且在解出的点处为零，则传入能量等于解出的残差能量，再加一个高斯锚，其精度为 ``J_u^\top J_u``，中心为传入未知量。`energy_jacobian` 提供这个度量。测试在 `x=1,z=3` 的两个方向上对 `g(z,x)=z/2+x` 推导出
`1/8`，并在端点 `1,3` 的两个方向上对零 ODE 动力学推导出 `2`。一个非线性二次 DEQ 检查一阶 Gauss–Newton 近似的三阶绝对能量误差。通用因子检查器现在覆盖两个因子的完整点博弈，没有 LP-009 豁免。

已解出状态的 IFT AD 接受 `AutoForwardDiff()`、`AutoZygote()`、`AutoEnzyme()` 和
`AutoMooncake()`。加载 DI、后端以及（Enzyme/Mooncake 所需的）ForwardDiff；缺失的扩展和其他求解后端会在求解前被拒绝。将后端传给
`solve_state` 和外层导数。捕获数组的 Enzyme 外层闭包需要 DI 常量上下文或 `function_annotation=Enzyme.Const`；限制和复现脚本见实现笔记 `solve.md`。硬件 GPU 执行仍未测试，见下文的 JLArrays 子集。二阶仅限于上述专用稠密伴随。


## 设备数组（LP-002 批次 B）

JLArrays 测试在 Float32 和 Float64 下禁用标量索引后运行。Picard、
Broyden 和 LimitedBroyden 求解两个 DEQ 极性。一阶 ForwardDiff/Zygote
IFT 梯度使用 `KrylovIFT`，可搭配 Jacobi、保留的 Broyden 或给定的左/右预条件子。请选择适合 Float32 的求根/线性容差。默认猜测和求解器存储跟随观测数组的精度。在设备上，DenseIFT 需要后端 LU；后端缺少 LU 时（JLArrays 即如此）抛出 ArgumentError，并建议使用
KrylovIFT。

Euler/RK4 的正/反向端点、输入/参数导数以及参数能量/自由能/图入口，都与离散闭式解及 CPU 结果对照。设备时间系数保持 Float32；两种 Lux 状态策略均在空状态和函数式更新状态下测试过。时间相关夹具对照增广线性方程组 oracle，检查阶段和最终状态更新时间精度。一个 ChainRules 循环辅助器正确传播状态传递流的 Zygote 输入余切，同时为原生后端保留原来的 fold 原始值。

Core 的 ForwardDiff 设备适配器使用 DI 方向推前；原生
ForwardDiff 向量种子仍会进行标量索引。代价随活动参数数量增长。硬件 GPU 执行、SciML 设备、散度、设备 HVP 和
Enzyme/Mooncake 设备规则不属于本次测试覆盖范围。这些 Enzyme/Mooncake 规则和设备参考差分会明确报告不支持的组合。


## 散度敏感度边界（LP-002 批次 C）

端点敏感度不会自动覆盖 CNF 密度修正。穿过 `integrate_with_divergence` 的 AD 必须同时微分迹对参数的显式依赖和对轨迹的依赖。原始迹是可变的稠密前向差分计算；对这些探测做 AD（若可行）得到的是有限探测的导数。有状态的探测调用还会推进默认的 Lux 求值状态，而 `state_policy=:fixed` 仍拒绝 logdet。自适应 SciML、设备和一般原生后端的散度敏感度仍是开放问题。`examples/lp002_metric_divergence_limits.jl` 将原始迹、积分线性修正和 Sampson 度量局部化分别与独立闭式解对照。LP-002 记录观测到的后端结果和剩余工作。

图级别的实际调度梯度和收敛消息梯度是 Mycelium 的 API；见 [Mycelium](@ref mycelium)。新的隐式图伴随不依赖
ImplicitLayers，目前要求消息状态为空，并使用 CPU 数值高斯/Dirac 坐标。因子级 IFT 和图不动点方程是两个不同的微分问题。
