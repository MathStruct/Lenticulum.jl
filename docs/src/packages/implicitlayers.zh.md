# [ImplicitLayers](@id implicitlayers)

```@meta
CurrentModule = ImplicitLayers
```

SciML 的隐式层——**深度平衡网络（DEQ）**与**神经 ODE**——作为因子。

没有对 SciML 的硬依赖：既不需要
`DeepEquilibriumNetworks.jl` 也不需要 `DiffEqFlux.jl`，因为这些包装器需要的是内层的 Lux 网络，而不是组装好的层。

## 三个包装器，差别是实质性的

| 包装器 | 你提供什么 | 极性 |
|---|---|---|
| `LuxFactor` | **组装好的** `DeepEquilibriumNetwork` / `NeuralODE` | 1 |
| `DEQFactor` | **cell** ``g_\theta(z,x)`` | 2，当残差为方阵时 |
| `NeuralODEFactor` | **动力学** ``f_\theta(z,t)`` | 2，总是 |

`LuxFactor` 今天就能用于 SciML 生态中的任何东西，且对它没有任何要求。它给你的是图成员资格、参数管理与自由能记账——以及一个方向，因为 Lux 层早已选定了哪一侧是输入。

另外两个保留的是*关系*而非解出的函数，因此获得两个方向：

```julia
# 一个 DEQ：保留残差 r(x,z) = z - g(z,x)
f = DEQFactor(my_cell, (x = 4, z = 4); solver = BroydenSolver())
solve_state(f, x, ps, st)     # 解出 z —— SciML 的 DEQ 所做的
solve_input(f, z, ps, st)     # 解出 x —— 它无法被要求做的
```

反向求解需要 ``\dim x = \dim z``；否则残差不是方阵，`supports_polarity` 会拒绝那个方向，而不是给出一个糟糕的解。

## 可选的自动微分

加载 `DifferentiationInterface`、`ADTypes` 与你的后端包。对 DEQ 求解，
把 `ad=AutoForwardDiff()`、`AutoZygote()`、`AutoEnzyme()` 或 `AutoMooncake()` 传给
`solve_state` 或 `solve_input`。EnzymeCore/Mooncake 扩展还需加载 ForwardDiff。
这些弱扩展实现 IFT（隐函数定理），不对求根迭代本身求微分。输入与参数导数都对照线性 cell
的闭式解和有限差分测试过。要求根收敛；奇异残差
Jacobian 抛出异常。两个求解极性都有一阶规则。Lux 状态在 AD 求根全程保持固定，
只在最终根处前进一次。求解报告、初始猜测与状态没有切量。

`deq_sensitivity(...; wrt=:ps, ad)` 直接给出稠密的参数敏感度。
`DEQFactor(...; ift=DenseIFT())` 默认为稠密 LU。要使用免矩阵的 IFT
规则，加载 DifferentiationInterface 并选择 `ift=KrylovIFT(rtol=1e-10,
atol=1e-12, itmax=400, memory=20, precond=JacobiIFT())`。ImplicitSolvers 的 GMRES
在前向模式用残差 JVP、反向模式用 VJP。它每轮重启后检查
原始残差，不收敛则抛出异常。
四个后端都对照线性精确解检查过，包括一个禁止稠密状态-Jacobian API 的
200 维压缩例子。
`deq_sensitivity` 保持稠密。原生 Enzyme/Mooncake 规则在稠密模式保留其既有的
内层 ForwardDiff 路径；在 Krylov 反向模式各自使用其自己的
反向后端。硬件 GPU 执行仍未测试；见下文的 JLArrays 子集。专用的稠密二阶乘积在下文描述。捕获数组的 Enzyme 外层
闭包需要 DI 常量上下文或
`AutoEnzyme(functionAnnotation=Enzyme.Const)`；复现脚本见 `solve.md`。

Core 的 `energy_jacobian(...; wrt=:ps, ad)`、`energy_gradient` 与
`free_energy_gradient` 适用于 DEQ、NeuralODE 与带得分评定的 Lux 因子。内建
Euler/RK4 端点流使用函数式的 Lux 状态穿线，并用
ForwardDiff、Zygote、Mooncake 与 Enzyme 对离散映射求微分。对 Enzyme，请传
`AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))`（或 Forward）：
常量模型/阶段内存穿过一个活动的 fold，需要运行时活动。
因子导数与图训练入口会在 AD 之前检查模式，缺失时对该配置抛出
`ArgumentError`。任意外层 DI 调用必须自行选择它。普通的 `AutoEnzyme()` 适用于 DEQ 与带得分评定的
LuxFactor 路径。ODE 的活动检查不要求 ForwardDiff；DEQ IFT 要求。
`neuralode.md` 描述了这一活动性要求。测试推导了两种标量离散导数、
检查非空 Lux 状态，并用 Mycelium 的图
`parameter_step` 拟合一个已知的 ODE 参数。`LuxFactor(...; dims=(nin,nout), residual=true)` 选择开启平方端点残差的评分评定；默认包装器仍把能量委托给下游损失。

## 预条件与二阶

`KrylovIFT(precond=M)` 使用左算子。工厂
`precond=ctx -> (; left=M, right=N)` 可由当前问题构造任意一侧；
`ctx.transposed` 区分反向求解。省略的一侧是恒等。
默认 `ldiv=false` 用近似逆施加 `mul!`；`ldiv=true`
施加 `ldiv!`。工厂也可以只返回单个左算子。`JacobiIFT()` 用 n 次算子探测与 O(n) 存储给出
逆对角；过小/非有限的对角元抛出异常。`on_solve=r -> ...` 收到含 `iterations`、
`residual` 与 `solved` 的命名元组，对每个右端项各一份。即使有
预条件，最终的原始残差也会被检查。内建的逆要求 `ldiv=false`。

`BroydenIFT()` 把实际的 `LimitedBroydenSolver` 前向逆历史复用为
左预条件子，伴随求解时取转置。选择
`DEQFactor(...; solver=LimitedBroydenSolver(), ift=KrylovIFT(precond=BroydenIFT()))`。
历史属于单次求解；没有共享缓存，也没有额外的求根求解。
其他求根求解器抛出异常。热启动可能不产生割线，有限的存储
可能丢失有用的信息；性能因问题而异。

```julia
using ForwardDiff, DifferentiationInterface, ADTypes
hv = deq_hvp(z -> sum(abs2,z)/2, f, x, ps, st, v;
             wrt=:ps, ad=AutoForwardDiff())
```

这个专用的二阶伴随用稠密的残差与损失导数计算
`loss(zstar)` 的扁平 Hessian-向量乘积，不对
求根迭代求微分。`wrt=:x` 选择输入；`:joint` 选择输入后跟
展平参数，并包含混合块。损失只能通过求解出的状态依赖输入与
参数。只支持 `DenseIFT()`、CPU 实浮点
数组与 `AutoForwardDiff()`。状态 Jacobian 是稠密的。
参数以前向模式求微分，且仅当 `wrt` 选中它们。不支持的后端选择抛出
`ArgumentError`；一阶求解规则的任意嵌套不受支持。
测试把线性乘积对照闭式解，还有非线性标量
二阶导数，以及一阶 IFT 梯度的有限差分。

`solve_input_hvp(loss, f, z, ps, st, v; wrt=:ps, ad=AutoForwardDiff(), x₀=...)`
把同样的稠密伴随扩展到 `loss(xstar)`。`wrt=:z` 选择观测状态；
`:joint` 选择观测状态后跟参数，包含混合块。
它与 `deq_hvp` 有同样的稠密 CPU/后端/损失限制。

不带 AD 的 `solve_input` 保留遗留的状态穿线。其 AD 路径固定传入的
状态，并在根处前进一次；有状态的 cell 在这两条路径中可能产生
不同的根。两种求解极性的 AD 规则中，热启动的导数为零。维度为方阵本身并不保证根非奇异。

## 神经 ODE 的端点积分

只要解在两个方向上唯一存在，连续流就有逆。
数值上的反向积分近似这个逆；Euler/RK4 并不反转其
离散前向映射，即使在精确算术下也是如此。两个端点极性都受支持：

```julia
f = NeuralODEFactor(my_net, 4; tspan=(0.0,1.0), integrator=RK4Integrator())
flow_forward(f, z₀, ps, st)
flow_reverse(f, z₁, ps, st)
flow_logdet(f, z₀, ps, st)
```

`RK4Integrator(steps=50)` 仍是默认。Euler 的往返误差是 ``O(h)``。
RK4 的前向误差是四阶，对光滑动力学有 ``O(h^4)`` 的往返
界；标量线性的往返更锐，``O(h^5)``。其倍增比是 32，而
前向误差比是 16。`lib/ImplicitLayers.jl/examples/flow_roundtrip.jl` 复现了
实现笔记中的表：在 ``a=-5,T=1,N=50`` 时，Euler 的残差是 0.394994，起点误差
20.9%；RK4 的是 ``6.953127\times10^{-7}``。在 ``N=1`` 时 RK4 的是 895.18。
单独反演一个压缩流会把绝对端点扰动放大
``e^{|a|T}``；更好的积分器无法消除这种条件数问题。

## 可选的 OrdinaryDiffEq 扩展

安装求解器子包，然后与 `ImplicitLayers` 一起加载：

```julia
using ImplicitLayers, OrdinaryDiffEqCore, OrdinaryDiffEqTsit5, OrdinaryDiffEqSDIRK
adaptive = SciMLIntegrator(Tsit5(); reltol=1e-9, abstol=1e-12)
fixed = SciMLIntegrator(ImplicitMidpoint(); adaptive=false, dt=0.02,
                       reltol=1e-12, abstol=1e-12)
f = NeuralODEFactor(my_net, 4; integrator=fixed)
```

Core/SciMLBase 提供 solve 接口；Tsit5 与 SDIRK 提供所选算法。
它们是弱依赖，所以完整的 OrdinaryDiffEq 总包及其其他求解器
并不必要。测试环境解析到 Core 4.19.0、Tsit5 2.1.5 与 SDIRK 2.9.8。

该扩展求解任一时间方向上的非就地 `ODEProblem`，只返回
最终状态。它自动为正的 `dt` 加符号、禁用中间存储，
并拒绝失败/不完整的求解。CNF 的散度是作为增广状态积分的
有限差分迹；内建的求积不变。Lux 状态穿过
每次 RHS 求值，包括被拒绝的阶段与散度探测。

`inversion_kind` 给 Euler/RK4 与自适应 Tsit5 `SolverInversion(integrator)`。
中点与梯形法是对称方法（[Hairer–Lubich–Wanner II.3](https://doi.org/10.1007/3-540-30666-8)）；
在 `adaptive=false`、网格匹配（`dt` 整除区间）、默认步长限制器，
且只有 `dt`、`adaptive`、`abstol`、`reltol`、`maxiters` 这些选项时，该 trait 允许
到非线性求解容差与舍入误差为止的 `ExactInversion`。`assemble` 还要求空的
Lux 状态。这说的是离散逆，不是相对连续 ODE 的精确。
测试用 `abstol=reltol=1e-12` 并检查相对往返残差低于 ``10^{-10}``。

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

默认的 `sensealg=nothing` 在参数量小时解析为 `ForwardDiffSensitivity()`，
正如 [SciMLSensitivity 手册](https://docs.sciml.ai/SciMLSensitivity/stable/manual/differential_equation_sensitivities/#Choosing-a-Sensitivity-Algorithm)所建议的那样。
展平的 Lux 参数作为 `ODEProblem.p` 传入，RHS 中带一个零值的形状
模板。默认的 `state_policy=:threaded` 下，敏感度
路径要求递归为空的传入/返回 Lux 状态。非空状态的
原始求值与参考差分保留其原有穿线；
因子/图 AD 在追踪前拒绝该组合。

选择开启 `NeuralODEFactor(...; state_policy=:fixed)` 可获得函数式的非空
状态。所有 RHS 求值都把传入状态当作常量；积分成功后，
在最终端点/时间做一次求值产生返回状态。
Euler/RK4 实现同样的可选策略，而其默认仍做阶段
穿线。状态本身不被求微分。就地状态变更与
fixed-state 的 `flow_logdet` 不受支持。

测试覆盖 Tsit5、Vern7（`OrdinaryDiffEqVerner`）与刚性 Kvaerno3/KenCarp4
（`OrdinaryDiffEqSDIRK`），两个方向，含默认敏感度、
`InterpolatingAdjoint` 与 `GaussAdjoint`（`ZygoteVJP`）。ForwardDiff、Zygote 与
Mooncake 梯度对照仿射闭式解与 fixed-state RK4。
反向的 Kvaerno3/InterpolatingAdjoint 组合在测试栈上无法通过其闭式
oracle，在因子/图 AD 入口抛出异常。请改用 GaussAdjoint、
KenCarp4，或直接的 AutoForwardDiff。原始求值仍可用；
`examples/lp002_sciml_adjoint_limit.jl` 直接暴露失败的梯度。
默认 Tsit5 敏感度下测试了运行时活动的 Enzyme 反向标量损失梯度：
`AutoEnzyme(mode=Enzyme.set_runtime_activity(Enzyme.Reverse))`。
向量返回的 Enzyme split-reverse Jacobian 不受支持（`energy_jacobian`
抛出异常；Jacobian 请用其他后端）。Enzyme 前向在测试栈上的 OrdinaryDiffEq 回调初始化中失败，
在因子/图入口给出配置错误。
`examples/lp002_enzyme_limits.jl` 复现这一点及外层闭包注解
边界。对其他求解器/sensealg 组合不声称任何 Enzyme 支持。
任意外层 DI 调用必须自行执行这些限制。

敏感度的选择不改变求逆标签与反向语义。
CNF/散度 AD、回调、GPU 与更高阶流导数未测试。
连续伴随内部可能保留中间轨迹。Backsolve
的反向条件数问题仍然存在。

## 求解器

`PicardSolver` 反复施加该层，在压缩区收敛。
`BroydenSolver` 是免微分的拟牛顿，在许多 Picard 发散的
问题上收敛——它是默认值，也是
`DeepEquilibriumNetworks.jl` 使用的求解器。

`LimitedBroydenSolver(memory=20)` 选择开启带至多 20 次
秩一修正的 good inverse Broyden，O(memory*n) 的存储与工作量，且没有稠密逆。无
淘汰时其迭代与稠密 Broyden 到舍入误差一致。第一步在 `init_scale=1` 时是
Picard，否则是阻尼 Picard。丢弃旧的修正可能
减慢收敛；没有线搜索。

求根求解器默认使用 `ImplicitSolvers.Tolerance()`，绝对与
相对分量按原始残差的精度选取。相对
分量随当前迭代点的范数缩放。实数的 `tol` 请求
绝对界。共享的 `SolveReport` 记录收敛性、迭代数、
原始残差、函数求值次数与终止原因。

`ift_sensitivity` 实现隐函数定理，
``\partial z^\ast/\partial x = (I - \partial_z g)^{-1}\partial_x g``——一次线性求解，不做
展开。

## 已知缺口

- 稠密 IFT 仍是默认。Jacobi 的构建每个坐标需要一次算子探测。
- SciML 支持限于上面测试过的求解器/后端/状态策略组合；
  散度 AD 与 Enzyme 前向端点 AD 仍是开放问题。
- 二阶 IFT 限于上述两个极性的专用稠密伴随。
- 内建的显式方法没有误差估计，在粗糙或刚性的
  问题上可能发散。可选求解器既不消除逆的条件数问题，也不建立 GPU 支持。
- 每个求逆都返回 `DiracBelief`。

## API

```@index
Modules = [ImplicitLayers]
```

```@autodocs
Modules = [ImplicitLayers]
```

## 博弈量与一致性

默认的 LuxFactor 要求 Dirac 输入观测 `y`，博弈能量与熵的贡献为零。
当 `residual=true` 时，其博弈改为按第一/第二通道的顺序给 Dirac 端点
评分，点信念熵为零。DEQFactor 与 NeuralODEFactor 实现两种博弈：

- `free_energy(f, π, y, ps, st)` 给传入的 Dirac 点评分：第一通道上的 `π`
  （`x` 或起点）、第二通道上的 `y`（`z` 或终点），遵循 GaussianFactor 的固定顺序。
  对那些消息它等于 `Mycelium.local_free_energy`。熵是标量零；
  非 Dirac 参数抛出异常。
- `lens = first(assemble(f, p, ps, st))` 把关系限制到一个极性上。
  `free_energy(lens, π, inputs, ps, st)` 运行该求逆并对其返回的点评分：
  残差能量加未观测通道上的一个锚。`inputs` 含一个命名的 Dirac
  观测（或直接给出那个 Dirac）。平凡先验的代价为零；不相容的硬
  Dirac 先验代价为无穷；正常的高斯代价是相对其均值的
  ``\tfrac12(u^*-\mu)^\top\Lambda(u^*-\mu)``，不含归一化常数。求逆仍只把先验
  当作热启动（DEQ），或忽略它（ODE）。软观测、奇异的高斯
  锚与其他先验族抛出异常。通道精度不会软化 Dirac 先验。

透镜博弈是定义 20 的期望取在点求逆之下，点信念熵为零。两种博弈都在 `ScalarEnergySpace()` 中返回 `(F, st)`；
`scalar_free_energy` 也接受这些透镜与一个标量化覆盖 `σ`。
给任意点评分用的是 `energy`/`scalar_energy`（L-ADR-0003），而不是 `free_energy`
关键字。

若残差对未知量是仿射的且在解出的点处为零，则传入
能量等于解出的残差能量加一个精度为 ``J_u^\top J_u``、
以传入的未知量为中心的高斯锚。`energy_jacobian` 提供这个度量。测试对 `g(z,x)=z/2+x` 在 `x=1,z=3` 两个方向推导出
`1/8`，对零 ODE 动力学在端点 `1,3` 两个方向推导出 `2`。一个非线性二次 DEQ 检查一阶 Gauss–Newton 近似的立方绝对
能量误差。公共因子检查器现在覆盖两个因子的完整点博弈，无 LP-009 豁免。

解出状态的 IFT AD 接受 `AutoForwardDiff()`、`AutoZygote()`、`AutoEnzyme()` 与
`AutoMooncake()`。加载 DI、后端，以及（Enzyme/Mooncake 所需的）ForwardDiff；缺失的
扩展与其他求解后端在求解前被拒绝。把后端传给
`solve_state` 与外层导数。捕获数组的 Enzyme 外层
闭包需要 DI 常量上下文或 `functionAnnotation=Enzyme.Const`；限制与复现脚本见实现笔记 `solve.md`。硬件 GPU 执行仍未测试；见下文 JLArrays 子集。二阶限于上面的专用稠密伴随。


## 设备数组（LP-002 批次 B）

JLArrays 测试在 Float32 与 Float64 下禁用标量索引运行。Picard、
Broyden 与 LimitedBroyden 求解两个 DEQ 极性。一阶 ForwardDiff/Zygote
IFT 梯度使用 `KrylovIFT`，可选配 Jacobi、保留的 Broyden 或提供的
左/右预条件子。请选择适合 Float32 的求根/线性容差。
默认猜测与求解器存储跟随观测数组的精度。
在设备上，DenseIFT 需要后端 LU，后端缺乏时（JLArrays 即如此）抛出 ArgumentError 并建议
KrylovIFT。

Euler/RK4 的正/反端点、输入/参数导数与参数
能量/自由能/图入口都对照离散闭式解
与 CPU 测试。设备时间系数保持 Float32；两种 Lux 状态策略都
在空状态与函数式更新状态下测试过。时间相关的测试夹具
对照一个增广线性方程组 oracle 检查阶段与最终状态更新时间的精度。
一个 ChainRules 循环辅助器正确传播穿线流的 Zygote 输入余切，
同时为原生后端保留原始的 fold 原始值。

Core 的 ForwardDiff 设备适配器使用 DI 方向推前；原生的
ForwardDiff 向量种子仍会做标量索引。代价随活动参数
数增长。硬件 GPU 执行、SciML 设备、散度、设备 HVP 与
Enzyme/Mooncake 设备规则不在覆盖范围内。后述规则与
设备参考差分会给出显式的不受支持组合错误。


## 散度敏感度边界（LP-002 批次 C）

端点敏感度并不自动覆盖 CNF 的密度修正。
穿过 `integrate_with_divergence` 的 AD 必须同时微分迹的显式
参数依赖与其轨迹依赖。原始的迹是一个
可变的稠密前向差分计算；对这些探测的 AD（若可行）给出的是
有限探测的导数。有状态的探测调用还会推进
默认的 Lux 求值状态，而 `state_policy=:fixed` 仍拒绝 logdet。
自适应 SciML、设备与一般原生后端的散度敏感度仍是开放
问题。`examples/lp002_metric_divergence_limits.jl` 把原始迹、积分的
线性修正与 Sampson 度量局部化对照独立的闭式
解分离开。LP-002 记录了观测到的后端结果与遗留工作。

图级别的已实现调度与收敛消息梯度是 Mycelium 的 API；
见 [Mycelium](@ref mycelium)。新的隐式图伴随不依赖
ImplicitLayers，目前要求空的消息状态与 CPU 数值
高斯/Dirac 坐标。因子级的 IFT 与图不动点方程
是两个不同的微分问题。
