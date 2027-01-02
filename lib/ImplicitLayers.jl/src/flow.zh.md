#implementation

> 两个时间方向的数值流：内置的固定步长 Euler/RK4 和可选的 OrdinaryDiffEq 扩展。时间反演逼近连续逆；只有在匹配网格上，对称方法才会得到离散前向映射的逆。

> 来源：Rackauckas et al. (2020), *Universal Differential Equations for Scientific Machine Learning*（SciMLSensitivity 软件引用）；Hairer, Lubich, Wanner, *Geometric Numerical Integration*, 2nd ed., II.3（伴随与对称方法）；[OrdinaryDiffEqSDIRK solver documentation](https://docs.sciml.ai/OrdinaryDiffEq/stable/implicit/SDIRK/)；代码：`flow.jl`、`../ext/ImplicitLayersOrdinaryDiffEqExt.jl`、`../ext/ImplicitLayersOrdinaryDiffEqSDIRKExt.jl`、`../examples/flow_roundtrip.jl`、`../test/roundtrip.jl`、`../test/sciml.jl`
>
> 文献：[[Bibliography#^rackauckas2020universal|Rackauckas et al. 2020]] · [[Bibliography#^hairer2006geometric|Hairer et al. 2006]]
>
> 理论（CT-ML wiki）：[Reverse Derivative Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Reverse-Derivative-Category)

## 1. 连续逆与离散逆

若 ODE 在整个区间上沿两个时间方向都有唯一解，其连续流就是微分同胚。数值格式逼近该流。对 Euler 或 RK4 使用负步长，即使在精确算术中也**不**能求离散前向映射的逆。

对 $z'=az$，Euler 前向步乘以 $1+ah$，反向步乘以 $1-ah$，而不是离散逆 $(1+ah)^{-1}$。全局往返误差为 $O(h)$。RK4 的前向全局误差为四阶；在光滑性和放大有界的假设下，往返误差界为 $O(h^4)$；标量线性情形的往返误差具有更高的 $O(h^5)$ 阶，因为 $R(x)R(-x)=1+x^6/72+x^8/576$。因此，当 $h$ 减半时，往返误差之比趋于 32，而前向误差之比趋于 16。推导、实测表与复现命令见 [[neuralode]] §4.3。`test/roundtrip.jl` 检查上述两个阶数和单步公式。

`RK4Integrator(steps=50)` 仍是默认。两个内置积分器都拒绝非正步数，数值算法和散度求积均不变。它们使用 `SolverInversion(integrator)` 这一核心模块已有的非精确求解器标签。

## 2. 可选的 SciML 求解器与可逆性

不强制依赖 SciML。`SciMLIntegrator(alg; kwargs...)` 位于基础包中；其积分实现在 `ext/ImplicitLayersOrdinaryDiffEqExt.jl`，由 `OrdinaryDiffEqCore` 和 `SciMLBase` 激活。独立的 SDIRK 扩展提供对称性特征。求解器子包会间接引入 Core 和 SciMLBase，无需安装整个 `OrdinaryDiffEq` 总包。测试环境解析出 Core 4.19.0、Tsit5 2.1.5 和 SDIRK 2.9.8（Julia 1.13.1）；受支持的 Core/SDIRK 主版本范围也允许较早的拆分包生态。测试会核验这里实际解析出的版本。

```julia
using ImplicitLayers, OrdinaryDiffEqCore, OrdinaryDiffEqTsit5, OrdinaryDiffEqSDIRK
adaptive = SciMLIntegrator(Tsit5(); reltol=1e-9, abstol=1e-12)
symmetric = SciMLIntegrator(ImplicitMidpoint(); adaptive=false, dt=0.02,
                           reltol=1e-12, abstol=1e-12)
u1 = integrate((u,t) -> -5 .* u, [3.0], 0.0, 1.0, symmetric)
u0 = integrate((u,t) -> -5 .* u, u1, 1.0, 0.0, symmetric)
```

每次调用构造一个非原地 `ODEProblem`，在 `(t₀,t₁)` 上求解（允许反转），只返回最终状态。区间由 `_flow_times` 构建，这是内置积分器也使用的同一个辅助函数。它在宿主和设备上都使用状态的原始实浮点类型提升端点。初始状态也提升为与区间相同的精度。正的 `dt` 表示步长大小；实际符号随时间方向而定。存储被强制为 `save_everystep=false`、`save_start=false`、`save_end=true`、空 `saveat`、全状态的 `save_idxs=nothing` 和 `dense=false`。求解失败或提前终止时会抛出异常，而不是返回不完整的终点。没有扩展时，状态求解和散度求解都会报错，并指明需要加载的包。其他求解器关键字则原样传递。

`isreversible` 默认为 false。固定步长的 `ImplicitMidpoint` 与 `Trapezoid` 实现对称的单步映射（Hairer–Lubich–Wanner, II.3）：

$$
\Phi_{-h} = \Phi_h^{-1}.
$$

仅当 `adaptive=false`，正的 `dt` 在舍入误差内整除区间，步长限制器为默认值，且求解选项仅限 `dt`、`adaptive`、`abstol`、`reltol`、`maxiters` 时，`inversion_kind(integrator,t₀,t₁)` 才返回 `ExactInversion`。区间检查可防止反转时被缩短的最后一步改变网格，这对非自治动力学很重要。其他选项则保守地保留 `SolverInversion`。`assemble` 在使用精确标签前还要求 Lux 状态为空。

这种精确性**仅限于非线性阶段收敛及舍入精度**，描述的是离散映射，而非连续解。例如，中点法仍有二阶全局截断误差。`test/sciml.jl` 检查两个标量线性速率 $a=0.5,-5$，使用 `dt=0.02` 且 `abstol=reltol=1e-12`（默认 `NLNewton` 的缩放收敛因子 $\kappa=0.01$），并要求相对残差低于 $10^{-10}$，以容纳累积的阶段误差和舍入误差。它也检查非线性时间依赖动力学。Tsit5 标记为 `SolverInversion`；测试在 `reltol=10^{-3},10^{-6},10^{-9}`、`abstol=10^{-3}reltol` 下测量其残差。容差控制的是局部积分误差，而不是严格的全局往返误差界。

`test/sciml.jl`（Julia 1.13.1，版本如上）从终点 3 出发，在 $[0,1]$ 上先反向再前向，测得以下终点残差：

| algorithm/configuration | $a=0.5$ | $a=-5$ |
|---|---:|---:|
| midpoint, fixed $dt=0.02$, tolerances $10^{-12}$ | 0.0 | 8.881784e-16 |
| trapezoid, same configuration | 7.401487e-16 | 8.881784e-16 |
| Tsit5, `reltol=1e-3` | 2.720915e-8 | 5.005610e-5 |
| Tsit5, `reltol=1e-6` | 4.980462e-10 | 1.270538e-7 |
| Tsit5, `reltol=1e-9` | 5.648075e-12 | 1.649269e-10 |

这次运行中的零表示相消到了 Float64 精度，并不承诺其他问题的残差也为零。Tsit5 测试检查残差是否递减，并要求每次将容差细化三个数量级时的对数斜率介于 0.5 和 1.5 之间，以容纳非渐近行为。

## 3. 连续归一化流

`integrate_with_divergence` 计算连续变量代换的瞬时变化：

$$
\frac{d}{dt}\log p(u(t))=-\operatorname{tr}\partial_u f,
\qquad
\log p(u_1)=\log p(u_0)-\underbrace{\int_{t_0}^{t_1}\operatorname{tr}\partial_u f\,dt}_{\Delta\log\det}.
$$

内置方法保留原有的梯形散度求积。每一步的结束时刻只计算一次，即 `t₀ + k·dt`，状态更新和求积点共用它，因此两者不再看到舍入不同的时刻（IL-L1-flow-time；二者只差最后一位，只有通过放大的时间依赖场才能观察到）。SciML 下，`[u; logdet]` 作为增广状态积分，其 RHS 为 `[vf(u,t); divergence(vf,u,t)]`。两个方向均与 $u_1=e^{A(t_1-t_0)}u_0$ 和 $\Delta\log\det=\operatorname{tr}(A)(t_1-t_0)$ 对照检查。这是对连续流的修正，不是任意离散数值映射的精确行列式。它还不能通过因子传输非 Gaussian 信念。

## 4. 困难与限制

### 4.1 稠密有限差分散度

每次散度求值使用 $n$ 个前向差分探针，扰动为 $10^{-7}\max(1,|u_j|)$。这只适用于小系统。SciML 的增广求解也对累积器应用误差控制器，但有限差分噪声限制了可有效使用的容差。线性测试的迹为常数，因此不能证明非线性求积的精度。即使状态使用 RK4，内置的 logdet 求积仍为二阶。

### 4.2 Lux 状态是求值状态

在默认的 `:threaded` 策略下，若 Lux 状态非空，`vectorfield` 闭包会在每次 RHS 调用时更新其 `Ref`，加载 SciMLSensitivity 时也不例外。被拒绝的自适应试验、非线性阶段迭代和 Jacobian 求值都可能更新它。测试独立统计调用次数，并核验返回的状态。若这些更新改变了向量场，结果就未必代表确定的 ODE 或可逆流；`assemble` 会将非空状态保守地标记为非精确求逆。

### 4.3 刚性与条件数

内置显式积分器没有误差估计或失败报告，在粗网格或刚性问题上可能发散。可选扩展提供自适应和隐式算法，并检查求解是否完成，但不能改善逆问题的条件数。对收缩标量流 $a<0$ 求逆时，绝对终点误差会放大为原来的 $e^{|a|T}$ 倍。这与离散化无关，即使使用对称方法也仍然存在。见 [[neuralode]] §4.3。

### 4.4 可选的终点灵敏度

与求解器包一起加载 SciMLSensitivity 以激活 `ImplicitLayersSciMLSensitivityExt`。`SciMLIntegrator(alg; sensealg=nothing, kwargs...)` 将灵敏度选择与求解器关键字分开；它不改变 `inversion_kind` 或时间反演。默认解析为 `ForwardDiffSensitivity()`：[SciMLSensitivity 手册](https://docs.sciml.ai/SciMLSensitivity/stable/manual/differential_equation_sensitivities/#Choosing-a-Sensitivity-Algorithm) 建议在参数量较少（约 100 以下）时使用它，通过原生 Julia 求解器直接作 AD。它可以为外层反向 AD 提供拉回。要使用连续伴随，请显式选择：

```julia
using SciMLSensitivity, OrdinaryDiffEqTsit5
itg = SciMLIntegrator(Tsit5(); reltol=1e-10, abstol=1e-12,
    sensealg=GaussAdjoint(autojacvec=ZygoteVJP()))
```

扩展构造非原地 ODE，并把展平的 Lux 参数作为 `ODEProblem.p`。其 RHS 捕获零值形状模板、模型、偏移和常量传入状态。学习到的值只来自 `p`。

默认的 `NeuralODEFactor(...; state_policy=:threaded)` 保持不变：Euler/RK4 在每个阶段推进状态，非空状态的 SciML 使用旧的求值状态传递方式，包括被拒绝的试验。其 SciML AD 路径仍要求传入状态和返回状态递归为空。参考差分仍可使用。

选入 `NeuralODEFactor(...; state_policy=:fixed)` 可获得有状态的灵敏度。每次 RHS 调用都收到同一个传入状态，并丢弃返回状态。求解成功后，在最终端点和最终时刻以传入状态对动力学求值一次，以得到返回状态。同一策略也适用于 Euler/RK4。当状态影响向量场时，这与阶段状态传递定义的是不同方程；切换策略始终是显式的。层必须函数式地对待传入状态：不支持原地修改捕获的状态。状态本身属于常数上下文，不是求导坐标。`flow_logdet` 拒绝该策略；其散度/状态语义需要另行处理。

`test/lp002_batch_a.jl` 将两个方向上仿射且依赖状态的流与闭式及固定状态 RK4 比较。测试覆盖 Tsit5、Vern7 和 SDIRK 的 Kvaerno3/KenCarp4，使用 `ForwardDiffSensitivity`（默认）、`InterpolatingAdjoint` 和 `GaussAdjoint`（`ZygoteVJP`），外层后端为 ForwardDiff、Zygote 和 Mooncake。ForwardDiff 独立于所选 `sensealg` 使用对偶求解。系数为 -50 的快速标量模式还会额外测试 Kvaerno3。

在该栈上，Kvaerno3 配合 InterpolatingAdjoint 即使求解容差很紧，也无法通过仿射闭式反向梯度检查。对于反向后端，因子/图 AD 入口会拒绝这一组合，并抛出 `ArgumentError`；直接 ForwardDiff 会忽略 `sensealg`，仍受支持。KenCarp4 配合 InterpolatingAdjoint 以及 Kvaerno3 配合 GaussAdjoint 都通过了同一 oracle。诊断运行中，收紧 Newton 收敛容差、改用有限差分 Newton Jacobian 或减小 `dtmax` 都无法修复失败的组合。`examples/lp002_sciml_adjoint_limit.jl` 绕过验证以复现该问题；任意外层 DI 调用方必须自行施加这一限制。类型化守卫位于可选的 SDIRK/SciMLSensitivity/DI 扩展中，并保留所有原问题调用。这是实测的依赖栈限制，并不意味着所有隐式求解器伴随都会失败。

启用运行时活跃性分析的 Enzyme **反向**已在 Tsit5 的默认终点灵敏度路径上测试，范围包括固定状态，以及关于输入和参数的标量损失梯度。返回向量的拆分反向 Jacobian 在该栈上会在 Enzyme 的 ABI 包装中失败；`energy_jacobian` 会明确拒绝该配置。因子/图入口会拒绝普通的 `AutoEnzyme()` 和前向模式，并给出配置提示。直接运行时前向 AD 在受测栈上会在 OrdinaryDiffEq 回调初始化时失败，此时尚未进行第一次 RHS 求值；见 `examples/lp002_enzyme_limits.jl`。EnzymeVJP（内层 RHS 的 VJP 选择）与外层后端不同。不声称其他求解器/`sensealg` 组合支持 Enzyme。任意外层 DI 调用都会绕过包的验证。

对于固定状态的显式灵敏度，以及时间递减时的显式灵敏度，包装器都会在内部保留稠密前向轨迹。SciML 的仅终点检查点重建在批次 A 中于反向时间上失败；保留轨迹可避免这一失败。公开返回值仍只有终点。默认灵敏度选项和原问题默认结果不变。

连续伴随可以在内部存储或重建前向轨迹，即使本包装器只返回终点。公开的积分存储不变量仍然适用。BacksolveAdjoint 可能放大反向求解中由病态条件导致的误差；SciML 并未消除该问题。穿过 `flow_logdet`、回调、GPU 和高阶导数的 AD 没有新增覆盖。

相关：[[neuralode]]、[[solve]]、[[NeuralODE as an Invertible Factor]]、[[The Equilibrium Family]]

## 设备显式流（2026-10-27）

`test/device_arrays.jl` 中的 Euler/RK4 终点测试使用禁用标量索引的 JLArrays，覆盖两种精度和两个积分方向。对于线性场，测试将结果与精确的**离散**多项式映射的步数次幂比较，并把输入和参数梯度与该映射的梯度比较。这些测试覆盖两种 Lux 状态策略，空状态和函数式状态更新均与 CPU 比较。默认时间和步长系数使用状态精度，因此 Float64 的默认 `tspan` 不会加宽 Float32 的阶段。自 Q48 起，显式区间在宿主和设备上都按状态的原始实浮点类型提升（Float32 设备流请使用 Float32 区间；精度较低的显式区间搭配 Float64 状态时会提升到 Float64）。本批没有新增 SciML 设备、散度/logdet 或硬件 GPU 覆盖。

## LP-002 批次 C：“穿过散度的 AD”意味着什么（2026-10-28）

“Remaining” 项首次出现在 LP-002 的提交 `6e0bbbb6`（2026-10-26）。它涉及依赖 `integrate_with_divergence` / `flow_logdet` 返回的密度修正的损失，而不是已经测试过的仅含终点的残差。对于固定的确定性向量场，新导数既包含 $\operatorname{tr}D_u f_\theta$ 的显式参数依赖，也包含其通过 $u(t)$ 产生的轨迹依赖，因此需要向量场的混合导数。只对终点求导，或阻断散度的梯度，都是在针对另一个目标。

默认的 `_divergence` 是可变的前向差分循环，$h_j=10^{-7}\max(1,|u_j|)$。若 AD 可用，它会对**有限探针计算**求导，包括分段步长公式；不会把它替换成解析迹。内置积分器沿用原有的梯形迹求积。SciML 的增广状态实现使用单独捕获向量场的 RHS；终点灵敏度扩展不为该密度修正提供参数感知的灵敏度规则。

`examples/lp002_metric_divergence_limits.jl` 将原始迹与积分修正分开。其非线性场 $f_\theta(u)=a u^2$ 的解析迹为 $2a\sum_j u_j$；线性场 $f_\theta(u)=a u$ 的修正为 $naT$。这些闭式用于区分探针误差与 AD/后端失败。带日期的 LP-002 批次 C 节记录实际探针结果。这些小型确定性 CPU 探针不能证明支持通用 CNF 灵敏度。

函数式前向差分探针或解析/后端迹需要单独制定显式选用的契约，验证混合导数，并确定状态策略。在默认的线程化策略下，有状态的 `flow_logdet` 调用的各个阶段和每次基础求值都会推进 Lux 状态。LP-113 IL-H8 会冻结每次基础求值的所有有限差分探针所用的传入状态。内置积分器返回迹的最后一次基础求值所得到的状态。SciML 每次增广 RHS 求值都会推进一次状态，并返回最后一次求值所得的状态。`test/lp113.jl` 用不断演化的状态计数器和保留的状态更新次数检查仿射动力学的迹。`state_policy=:fixed` 仍会拒绝 `flow_logdet`。有状态、自适应 SciML、设备和通用原生后端的散度灵敏度仍待解决。

`_divergence` 保留前向探针，并使用实际舍入后的增量（LP-019 项 4，`solve.md`）。修复之前，$u' = u$ 在 $[0, 1]$ 上以 50 步计算时，Float32 RK4 的对数行列式为 0.9758，而不是 1。
