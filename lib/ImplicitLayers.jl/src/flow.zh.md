#implementation

> 两个时间方向的数值流：内置的固定步长 Euler/RK4 与可选的
> OrdinaryDiffEq 扩展。时间反演近似连续逆；只有对称方法在匹配网格上求逆其离
> 散前向映射。

> 来源：Rackauckas et al. (2020), *Universal Differential Equations for Scientific Machine Learning*（SciMLSensitivity 软件引用）；Hairer, Lubich, Wanner, *Geometric Numerical Integration*, 2nd ed., II.3（伴随与对称方法）；[OrdinaryDiffEqSDIRK solver documentation](https://docs.sciml.ai/OrdinaryDiffEq/stable/implicit/SDIRK/)；代码：`flow.jl`、`../ext/ImplicitLayersOrdinaryDiffEqExt.jl`、`../ext/ImplicitLayersOrdinaryDiffEqSDIRKExt.jl`、`../examples/flow_roundtrip.jl`、`../test/roundtrip.jl`、`../test/sciml.jl`
>
> 文献：[[Bibliography#^rackauckas2020universal|Rackauckas et al. 2020]] · [[Bibliography#^hairer2006geometric|Hairer et al. 2006]]
>
> 理论（CT-ML wiki）：[Reverse Derivative Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Reverse-Derivative-Category)

## 1. 连续逆与离散逆

当 ODE 在区间两个方向上都有唯一解时，其连续流是微分同胚。数值格式近似那个
流。用负步长跑 Euler 或 RK4 **不**求逆离散前向映射，即便在精确算术中。

对 $z'=az$，Euler 前向乘 $1+ah$、反向乘 $1-ah$，而非离散逆
$(1+ah)^{-1}$。其往返是 $O(h)$。RK4 有四阶前向全局误差，在光滑与有界放大
假设下往返界为 $O(h^4)$；标量线性往返有更尖的 $O(h^5)$ 阶，因为
$R(x)R(-x)=1+x^6/72+x^8/576$。于是其往返比在 $h$ 减半时趋于 32，而其前向误
差比趋于 16。推导、实测表与复现命令在 [[neuralode]] §4.3。
`test/roundtrip.jl` 检查两个阶与单步公式。

`RK4Integrator(steps=50)` 仍是默认。两个内置都拒绝非正步数；其数值算法与
散度求积不变。它们接受 `SolverInversion(integrator)`，用 core 既有的非精确
求解器标签。

## 2. 可选的 SciML 求解器与可逆性

没有硬性 SciML 依赖。`SciMLIntegrator(alg; kwargs...)` 住在基础包里；其积分
实现是 `ext/ImplicitLayersOrdinaryDiffEqExt.jl`，由 `OrdinaryDiffEqCore` 与
`SciMLBase` 激活。单独的 SDIRK 扩展提供对称性 trait。求解器子包传递带入
Core 与 SciMLBase；装整个 `OrdinaryDiffEq` 伞包是不必要的。测试环境解析出
Core 4.19.0、Tsit5 2.1.5 与 SDIRK 2.9.8（Julia 1.13.1）；受支持的
Core/SDIRK 主版本范围也允许更早的拆分生态。测试核验这里解析的版本。

```julia
using ImplicitLayers, OrdinaryDiffEqCore, OrdinaryDiffEqTsit5, OrdinaryDiffEqSDIRK
adaptive = SciMLIntegrator(Tsit5(); reltol=1e-9, abstol=1e-12)
symmetric = SciMLIntegrator(ImplicitMidpoint(); adaptive=false, dt=0.02,
                           reltol=1e-12, abstol=1e-12)
u1 = integrate((u,t) -> -5 .* u, [3.0], 0.0, 1.0, symmetric)
u0 = integrate((u,t) -> -5 .* u, u1, 1.0, 0.0, symmetric)
```

每次调用构造一个非原地 `ODEProblem`，在 `(t₀,t₁)` 上求解（允许反转），
只返回最终状态。区间经 `_flow_times` 构建——内置积分器用的同一个辅助器。
它在宿主与设备上都用状态的原始实浮点类型提升端点。初始状态被提升到区间精
度。正的 `dt` 是大小；其符号跟时间方向。存储被强制为 `save_everystep=false`、
`save_start=false`、`save_end=true`、空 `saveat`、全状态的
`save_idxs=nothing` 与 `dense=false`。失败或提前终止的求解抛出而不是返回不完
整的终点。没有扩展时，状态与散度求解都给出指名要加载的包的错误。其他任意
求解器关键字照直通过。

`isreversible` 默认为 false。固定步长的 `ImplicitMidpoint` 与 `Trapezoid` 实
现对称的单步映射（Hairer–Lubich–Wanner, II.3）：

$$
\Phi_{-h} = \Phi_h^{-1}.
$$

仅当 `adaptive=false`、正的 `dt` 在舍入内整除区间、步长限制器是默认、且求解
选项仅限 `dt`、`adaptive`、`abstol`、`reltol`、`maxiters` 时，
`inversion_kind(integrator,t₀,t₁)` 才返回 `ExactInversion`。区间检查防止反
转下被缩短的最后一步改变网格，这对非自治动力学要紧。其他选项保守地保留
`SolverInversion`。`assemble` 在使用精确标签前还要求空的 Lux 状态。

这个精确性**到收敛的非线性阶段与舍入为止**，关乎离散映射而非连续解。特别
地，midpoint 仍有二阶全局截断误差。`test/sciml.jl` 检查两个标量线性速率
$a=0.5,-5$，`dt=0.02` 且 `abstol=reltol=1e-12`（默认 `NLNewton` 的缩放收敛因
子 $\kappa=0.01$），要求相对残差低于 $10^{-10}$ 以容纳累积的阶段与舍入误
差。它也检查非线性时间依赖动力学。Tsit5 收到 `SolverInversion`；测试在
`reltol=10^{-3},10^{-6},10^{-9}`、`abstol=10^{-3}reltol` 下测其残差。容差
控制局部积分误差，不是严格的全局往返界。

`test/sciml.jl`（Julia 1.13.1，版本如上）从终点 3 出发、在 $[0,1]$ 上先反向
再前向，实测以下终点残差：

| algorithm/configuration | $a=0.5$ | $a=-5$ |
|---|---:|---:|
| midpoint, fixed $dt=0.02$, tolerances $10^{-12}$ | 0.0 | 8.881784e-16 |
| trapezoid, same configuration | 7.401487e-16 | 8.881784e-16 |
| Tsit5, `reltol=1e-3` | 2.720915e-8 | 5.005610e-5 |
| Tsit5, `reltol=1e-6` | 4.980462e-10 | 1.270538e-7 |
| Tsit5, `reltol=1e-9` | 5.648075e-12 | 1.649269e-10 |

这次运行里的零意味着抵消到 Float64 精度，不是对其他问题零残差的承诺。Tsit5
测试检查残差递减，对每三个数量级的加密要求对数斜率在 0.5 与 1.5 之间，以容
纳非渐近行为。

## 3. 连续归一化流

`integrate_with_divergence` 计算瞬时的连续变量代换：

$$
\frac{d}{dt}\log p(u(t))=-\operatorname{tr}\partial_u f,
\qquad
\log p(u_1)=\log p(u_0)-\underbrace{\int_{t_0}^{t_1}\operatorname{tr}\partial_u f\,dt}_{\Delta\log\det}.
$$

内置方法保留既有的梯形散度求积。每一步的终点算一次——`t₀ + k·dt`——由状
态更新与求积点共享，所以两者不再看到不同舍入的时间（IL-L1-flow-time；差
在最后一位，只能经放大的时间依赖场观察到）。SciML 下，`[u; logdet]` 作为
增广状态积分，RHS 为 `[vf(u,t); divergence(vf,u,t)]`。两个方向都对照
$u_1=e^{A(t_1-t_0)}u_0$ 与 $\Delta\log\det=\operatorname{tr}(A)(t_1-t_0)$ 检
查。这是连续流的修正，不是任意离散数值映射的精确行列式。它还不能把非
Gaussian 信念穿过因子传输。

## 4. 困难与限制

### 4.1 稠密有限差分散度

散度每次求值用 $n$ 个前向差分探针，扰动 $10^{-7}\max(1,|u_j|)$。这是小系统
工具。SciML 的增广求解把误差控制器也用在累积器上，但有限差分噪声限制了有用
的容差。线性测试有常数迹，因此不建立非线性求积精度。状态用 RK4 时内置的
logdet 求积也是二阶。

### 4.2 Lux 状态是求值状态

默认 `:threaded` 策略下，带非空 Lux 状态时 `vectorfield` 闭包在每次 RHS 调
用上更新其 `Ref`，包括 SciMLSensitivity 加载时。被拒绝的自适应试验、非线
性阶段迭代与 Jacobian 求值都可能更新它。测试独立计数调用并核验返回的状
态。若这些更新改变了向量场，结果就未必代表确定的 ODE 或可逆的流；
`assemble` 保守地给非空状态非精确的求逆标签。

### 4.3 刚性与条件数

内置显式积分器没有误差估计或失败报告，在粗糙或刚性问题可能发散。可选扩展
提供自适应与隐式算法并检查求解完成，但不能修复逆的条件数。收缩的标量流
$a<0$ 被求逆时把绝对终点误差放大 $e^{|a|T}$。这与离散化无关，即便用对称方法
也在。见 [[neuralode]] §4.3。

### 4.4 可选的终点灵敏度

在求解器包旁边加载 SciMLSensitivity 以激活
`ImplicitLayersSciMLSensitivityExt`。`SciMLIntegrator(alg; sensealg=nothing,
kwargs...)` 把灵敏度选择与求解器关键字分开；它不改 `inversion_kind` 或时间
反演。默认解析为 `ForwardDiffSensitivity()`：[SciMLSensitivity 手册](https://docs.sciml.ai/SciMLSensitivity/stable/manual/differential_equation_sensitivities/#Choosing-a-Sensitivity-Algorithm)
推荐它用于小参数量（约 100 以下），用穿过原生 Julia 求解器的直接 AD。它可
以给外层反向 AD 提供拉回。要连续伴随请显式选择：

```julia
using SciMLSensitivity, OrdinaryDiffEqTsit5
itg = SciMLIntegrator(Tsit5(); reltol=1e-10, abstol=1e-12,
    sensealg=GaussAdjoint(autojacvec=ZygoteVJP()))
```

扩展构造非原地 ODE，把展平的 Lux 参数作为 `ODEProblem.p`。其 RHS 捕获零值形
状模板、模型、偏移与常数进入状态。学习到的值只来自 `p`。

默认的 `NeuralODEFactor(...; state_policy=:threaded)` 不变：Euler/RK4 每个阶
段推进状态，非空状态的 SciML 用遗留的求值状态穿线，包括被拒绝的试验。其
SciML AD 路径仍要求递归空的进入与返回状态。参考差分仍可用。

选入 `NeuralODEFactor(...; state_policy=:fixed)` 以得到有状态的灵敏度。每次
RHS 调用收到同一个进入状态并丢弃返回状态。求解成功后，在最终终点与最终时
间以进入状态求值一次动力学以得到返回状态。同一策略也适用于 Euler/RK4。当状
态影响场时，这与阶段穿线是不同的方程；切换策略永远是显式的。层必须函数式
地对待进入状态：不支持对捕获状态的原地改动。状态本身是常数上下文，不是被
求导的坐标。`flow_logdet` 拒绝该策略；其散度/状态语义需要另行处理。

`test/lp002_batch_a.jl` 把两个方向的仿射、依赖状态的流对照闭式与固定状态
RK4。覆盖 Tsit5、Vern7 与 SDIRK 的 Kvaerno3/KenCarp4，用默认的
`ForwardDiffSensitivity`、`InterpolatingAdjoint` 与 `GaussAdjoint`
（`ZygoteVJP`），外层是 ForwardDiff、Zygote 与 Mooncake。ForwardDiff 独立于
所选 sensealg 用对偶求解。一个系数 -50 的快速标量模式额外练习 Kvaerno3。

在该栈上，Kvaerno3 配 InterpolatingAdjoint 即便求解容差很紧也过不了仿射闭
式反向梯度。因子/图 AD 入口对该对在反向后端抛 `ArgumentError` 拒绝；直接
ForwardDiff 忽略 sensealg 仍受支持。KenCarp4 配 InterpolatingAdjoint 与
Kvaerno3 配 GaussAdjoint 通过同一 oracle。收紧 Newton 收敛、用有限差分
Newton Jacobian、减小 `dtmax` 在诊断运行中都修不好失败的对。
`examples/lp002_sciml_adjoint_limit.jl` 绕过验证以复现；任意的外层 DI 调用
方必须自行施加该限制。类型化守卫住在可选的 SDIRK/SciMLSensitivity/DI 扩展
里，保留全部原始调用。这是实测的依赖栈限制，不是说所有隐式求解器伴随都失
败。

Runtime-activity 的 Enzyme **反向**在 Tsit5 的默认终点灵敏度路径上被测试，
包括固定状态与关于输入和参数的标量损失梯度。向量返回的 split-reverse
Jacobian 在该栈上失败于 Enzyme 的 ABI 包装；`energy_jacobian` 清楚地拒绝该配
置。普通的 `AutoEnzyme()` 与前向模式被因子/图入口以配置提示拒绝。直接的运
行时前向 AD 在被测栈上失败于 OrdinaryDiffEq 回调初始化，在第一次 RHS 求值
之前；见 `examples/lp002_enzyme_limits.jl`。EnzymeVJP（内层 RHS 的 VJP 选
择）与外层后端是两回事。不对其他求解器/sensealg 组合主张任何 Enzyme 支持。
任意的外层 DI 调用绕过包的验证。

对固定状态的显式灵敏度、以及时间递减的显式灵敏度，包装器在内部保留稠密的
前向轨迹。SciML 的仅终点检查点重建在 batch A 中失败于反向时间；保留轨迹避
免了那个失败。公开返回仍只是终点。默认灵敏度选项与原始默认结果不变。

连续伴随可以在内部存储/重建前向轨迹，尽管本包装器只返回终点。公开的积分
存储不变量仍适用。BacksolveAdjoint 会放大反向条件数误差；SciML 没有消除该
问题。穿过 `flow_logdet`、回调、GPU、高阶导数的 AD 没有新覆盖。

相关：[[neuralode]]、[[solve]]、[[NeuralODE as an Invertible Factor]]、
[[The Equilibrium Family]]

## 设备显式流（2026-10-27）

`test/device_arrays.jl` 的 Euler/RK4 终点测试用禁用标量索引的 JLArrays，两种
精度与两个积分方向。对线性场，它们与精确的**离散**多项式映射的步数次幂比
较，并把输入与参数梯度与该映射比较。这些测试练习两种 Lux 状态策略，空状态
与函数式状态更新都和 CPU 比较。默认时间与步长系数用状态精度，所以 Float64
的默认 tspan 不会加宽 Float32 的阶段。自 Q48 起，显式区间在宿主与设备上都用
状态的原始实浮点类型提升（Float32 设备流请写 Float32 区间；带 Float64 状态
的更窄显式区间提升到 Float64）。本批不新增 SciML 设备、散度/logdet 或硬件
GPU 覆盖。

## LP-002 batch C：“穿过散度的 AD”意味着什么（2026-10-28）

这个 Remaining 项首次出现在 LP-002 提交 `6e0bbbb6`（2026-10-26）。它关乎依
赖 `integrate_with_divergence` / `flow_logdet` 返回的密度修正的损失，不是已
测过的仅终点残差。对固定的确定性向量场，新的导数既包含
$\operatorname{tr}D_u f_\theta$ 的显式参数依赖、也包含其经 $u(t)$ 的轨迹依
赖。所以它需要向量场的混合导数。只对终点求导或 detach 散度是另一个目标。

默认的 `_divergence` 是可变的前向差分循环，
$h_j=10^{-7}\max(1,|u_j|)$。该程序的 AD，在可行时，对**有限探针计算**求
导，包括分段的步长公式；它不把它替换成解析迹。内置积分器加上既有的梯形
迹求积。SciML 的增广状态实现用其单独的捕获向量场 RHS；终点灵敏度扩展不为
该密度修正提供参数感知的灵敏度规则。

`examples/lp002_metric_divergence_limits.jl` 把原始迹与积分修正分开。其非线
性场 $f_\theta(u)=a u^2$ 的解析迹是 $2a\sum_j u_j$；线性场
$f_\theta(u)=a u$ 的修正是 $naT$。这些闭式把探针误差与 AD/后端失败区分开。
带日期的 LP-002 batch C 节记录实际探针结果。这些小的确定性 CPU 探针不建立
通用 CNF 灵敏度支持。

函数式的前向差分探针或解析/后端迹需要单独的选入契约、混合导数的验证与一
个状态策略。默认 threaded 策略下，有状态的 `flow_logdet` 调用的各阶段与各
次基础求值推进 Lux 状态。LP-113 IL-H8 把每次基础求值的全部有限差分探针的
进入状态冻结。内置积分器返回迹最后一次基础求值的状态。SciML 每次增广 RHS
求值推进一次状态并返回其最终求值的状态。`test/lp113.jl` 用演化的状态计数器
与保留的状态更新数检查仿射动力学的迹。`state_policy=:fixed` 仍拒绝
`flow_logdet`。有状态的、自适应 SciML 的、设备的与通用原生后端的散度灵敏度
保持开放。

`_divergence` 保留其前向探针并使用实际舍入后的增量（LP-019 项 4，
`solve.md`）。该修复之前，$u' = u$ 在 $[0, 1]$、50 步的 Float32 RK4 对数行
列式是 0.9758 而非 1。
