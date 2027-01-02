#implementation

> `NeuralODEFactor` 暴露数值流的两个端点。反向积分近似连续逆；离散精确性依赖积分器。

> 来源：Hairer, Lubich, Wanner, *Geometric Numerical Integration*, 2nd ed., II.3（伴随与对称方法）；代码：`neuralode.jl`、`flow.jl`、`../examples/flow_roundtrip.jl`、`../test/roundtrip.jl`、`../test/sciml.jl`、`../test/parameter_ad.jl`、`../ext/ImplicitLayersEnzymeCoreActivityExt.jl`
>
> 文献：[[Bibliography#^hairer2006geometric|Hairer et al. 2006]]
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Reverse Derivative Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Reverse-Derivative-Category) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 图自由能的边方向

`NeuralODEFactor` 声明 `Mycelium.uses_cavity == true`：其局部自由能根据进入的点计算终点残差，端点缺席时返回零。图自由能求值会抛出 `ArgumentError`，拒绝附接的 `Emitting()` 边；若该通道还必须发送消息，请改用 `Bidirectional()`。允许边上缺失消息时，仍保留既有的局部行为。见 [[free_energy]] 与
[[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 1. 两个方向，都是积分

$$
z_0 \text{ observed} \;\Rightarrow\; z_1 = \Phi_{t_0\to t_1}(z_0)
\qquad\qquad
z_1 \text{ observed} \;\Rightarrow\; z_0 = \Phi_{t_1\to t_0}(z_1)
$$

两者使用同一个积分器，只是端点互换（[[flow]] §1）。与项目里其他双向因子比较：

| 因子 | 方向 A | 方向 B | 方向 B 的代价 |
|---|---|---|---|
| `GaussianFactor` | 推前 | 似然 | 不同的算术，均闭式 |
| `LinearConstraintFactor` | 求解 $x_t$ | 求解 $x_s$ | 相同；构造上非因果 |
| `DEQFactor` | 求 $z$ 的根 | 求 $x$ 的根 | 可能不收敛；要求方残差 |
| **`NeuralODEFactor`** | 积分 | 积分 | 同一格式；工作量与精度随方向 |

`supported_polarities` 永远返回两个元素，无维度条件。这是接口能力，不是精度或收敛保证。

## 2. 求逆标签描述的是离散映射

残差用数值前向映射，$r = z_1 - \Phi_h(z_0)$。只要 ODE 在区间的两个方向上都有唯一解，精确连续流就可逆；但这并不意味着离散化可逆。

`assemble` 用 `inversion_kind(integrator, t₀, t₁)`。Euler、RK4 与自适应
SciML 求解都会得到 `SolverInversion(integrator)`，即既有的非精确求解器标签。没有改变任何共享核心类型。两种求逆标签都使用相同的终点积分和点透镜博弈。

固定步长的 `ImplicitMidpoint` 与 `Trapezoid` 是对称的：反演一步就是求其逆（Hairer–Lubich–Wanner, II.3）。`ExactInversion` 仅在以下条件全部满足时使用：`adaptive=false`；正的
`dt` 能整除区间；没有自定义步长限制器；求解选项仅限白名单
`dt`、`adaptive`、`abstol`、`reltol`、`maxiters`。匹配的网格对时间依赖场很重要：反演后，被缩短的最后一步会出现在另一端。这里的精确性仅达到非线性求解容差与舍入误差的水平，**不是**连续流精度，并假设各阶段均收敛且动力学是确定的。非空
Lux 状态仍保守地强制使用 `SolverInversion`，因为状态更新可能改变场。扩展见
[[flow]]。

透镜博弈给实际的终点残差计分。前向积分得到的端点即使积分器很差也满足自身残差；反向积分得到的端点则未必。

## 3. 流不能改变维度

`NeuralODEFactor` 只取**一个** `dim`，不是两个，因为 $z(t)$ 对所有 $t$ 都位于同一空间。因此 `channels` 给两个通道分配同一空间，这是真实的建模限制：
NeuralODE 不能用作会压缩维度的编码器。`DEQFactor` 的两个通道相互独立；本因子的两个通道则是同一空间在两个时刻的表示。

这也是 [[flow]] §3 的密度推导能够成立的原因——变量代换需要等维空间之间的双射。

## 4. 实现困难

### 4.1 状态穿线依赖积分路径

内置 Euler/RK4 的终点流使用函数式折叠，逐步携带 `(z, st)`。RK4 按顺序让状态穿过四个阶段。这条路径上不会改动 `Ref`，所以 Zygote 能对实际的离散映射求导。公开的 `vectorfield`、自适应 SciML 与散度路径则保留既有的 `Ref` 接口。

这对无状态动力学层是正确的；对带有运行统计的层则是任意的——而且这里比
[[deq]] §4.1 更糟，因为 RK4 每步都会在轨迹之外的*中间*点对场求值四次。NeuralODE
里的 `BatchNorm` 会累积来自解从未访问的点的统计。自适应求解还会让状态穿过被拒绝的试验和隐式求解器的求值。依赖状态的动力学未必定义确定的 ODE 或可逆映射。

### 4.2 `flow_logdet` 存在而什么都用不了它

它计算传输密度时的散度修正，但求逆仍返回 `DiracBelief`。`GaussianBelief` 在
`LenticulumCore` 里可用；一般的非 Gaussian 推前信念未实现，因此该修正还不能通过本因子传输信念。

LP-113 IL-H8 修复了状态穿线的有状态动力学的散度计算。每个扰动都会收到传给其基础求值的状态。对于采用函数式 Lux 更新的层，探针状态会被丢弃。返回的状态只随阶段和基础求值变化。SciML 下，增广 RHS 中，速度与迹共享一次基础求值。`test/lp113.jl` 使用依赖计数器的仿射动力学检查迹和返回状态。

### 4.3 截断误差与逆条件数是两回事

对 Euler 或 RK4 作反演，即使在精确算术中也不会求逆其前向步。对 $z'=az$，$h=T/N$，
Euler 的前向乘子是 $1+ah$，反向乘子是 $1-ah$，而离散逆是 $(1+ah)^{-1}$。于是相对终点往返残差是

$$
\left|1-(1-a^2h^2)^N\right| = a^2Th + O(h^2).
$$

Euler 往返误差为 $O(h)$。在光滑动力学、固定区间和有界误差放大的条件下，RK4 的前向全局误差为 $O(h^4)$，往返界也是 $O(h^4)$。对于这一**标量线性往返，尖锐阶数为五**而不是四。其多项式 $R(x)=1+x+x^2/2+x^3/6+x^4/24$ 满足

$$
R(x)R(-x)=1+\frac{x^6}{72}+\frac{x^8}{576},
\qquad
\left|[R(ah)R(-ah)]^N-1\right| = \frac{a^6T}{72}h^5 + O(h^7).
$$

于是 $N$ 加倍得到的比值趋近 2（Euler 往返）、32（线性 RK4 往返）与 16（RK4
对 $e^{aT}$ 的前向误差）。`test/roundtrip.jl` 断言这三项：Euler 在
$N=400,800,1600$ 时的误差在 4% 内，RK4 在 $N=100,200,400$ 的往返误差在 2% 内，前向误差在
4% 内。这些网格保持 $|a|h$ 较小；裕度足以容纳有限步修正。256 位 BigFloat 可避免
Float64 的抵消误差下限。

用以下命令复现该表：

```sh
julia --project=lib/ImplicitLayers.jl lib/ImplicitLayers.jl/examples/flow_roundtrip.jl
```

脚本从 $[0,1]$ 上的端点 3 出发，再反向，然后测量 $|3-\Phi_h(z_0)|/3$ 与
$|z_0-3e^{-a}|/|3e^{-a}|$。下面的值是它的 256 位结果，舍入到六位；测试还检查其精确离散多项式公式。

| scheme | a | N | relative residual | relative start error |
|---|---:|---:|---:|---:|
| Euler | 0.5 | 1 | 2.500000e-01 | 1.756394e-01 |
| Euler | 0.5 | 25 | 9.952147e-03 | 5.054864e-03 |
| Euler | 0.5 | 50 | 4.987770e-03 | 2.513628e-03 |
| Euler | 0.5 | 100 | 2.496909e-03 | 1.253396e-03 |
| Euler | 0.5 | 200 | 1.249223e-03 | 6.258477e-04 |
| Euler | -5.0 | 1 | 2.500000e+01 | 9.595723e-01 |
| Euler | -5.0 | 25 | 6.396033e-01 | 3.572253e-01 |
| Euler | -5.0 | 50 | 3.949939e-01 | 2.090267e-01 |
| Euler | -5.0 | 100 | 2.214430e-01 | 1.139515e-01 |
| Euler | -5.0 | 200 | 1.175376e-01 | 5.962588e-02 |
| RK4 | 0.5 | 1 | 2.237956e-04 | 3.959794e-04 |
| RK4 | 0.5 | 25 | 2.222333e-11 | 6.778736e-10 |
| RK4 | 0.5 | 50 | 6.944531e-13 | 4.201538e-11 |
| RK4 | 0.5 | 100 | 2.170146e-14 | 2.615041e-12 |
| RK4 | 0.5 | 200 | 6.781689e-16 | 1.630999e-13 |
| RK4 | -5.0 | 1 | 8.951823e+02 | 5.595067e-01 |
| RK4 | -5.0 | 25 | 2.233357e-05 | 5.645323e-05 |
| RK4 | -5.0 | 50 | 6.953127e-07 | 3.833894e-06 |
| RK4 | -5.0 | 100 | 2.170817e-08 | 2.497951e-07 |
| RK4 | -5.0 | 200 | 6.782214e-10 | 1.594056e-08 |

默认 $N=50$ 下，$a=-5$ 的 Euler 残差 0.395、起点误差 20.9%。RK4 在那里给出
$6.953127\times10^{-7}$，但 $N=1$ 时残差为 895.18。无论是标签还是固定步长，都不能使这些差异变得无害。

独立于离散化，对收缩连续流求逆会将绝对终点扰动放大 $e^{|a|T}$（标量 $a<0$
时逆导数的范数）。$a=-5,T=1$ 时约 148.4。这是绝对误差放大，不是标量的相对条件数 148.4。对称积分器能求逆自己的离散映射，却不保证准确恢复连续起点或消除该条件数。`test/sciml.jl` 在 `abstol=reltol=1e-12` 验证对称往返，并随容差收紧测量 Tsit5 残差；两者都不承诺全局残差界。

### 4.4 `local_free_energy` 在关系上恒为零

$r = z_1 - \Phi(z_0)$，若 $z_1$ *来自* $\Phi(z_0)$，则按构造有 $r=0$。因此自由能是一个良好的不变量（测试将其用作不变量），却是一个无用的诊断：它无法区分积分良好的流和积分不良的流，因为两者都满足自身残差。

反向求解得到的终点可能因往返误差而具有非零前向残差。透镜博弈保留该残差。与更细的积分结果比较可以估计离散化误差；博弈不进行该比较。

### 4.5 `prior` 参数真的未被使用

与 [[deq]] 不同——那里它热启动求解器——流没有可热启动的对象。求逆接受该参数并忽略它。透镜博弈在返回点处单独计算锚代价；它不会为以先验为条件而改变流。

相关：[[flow]]、[[deq]]、[[luxfactor]]、[[NeuralODE as an Invertible Factor]]、
[[The Equilibrium Family]]、[[Inversions and Bayesian Lenses]]

## 进入因子博弈与解出点透镜博弈（LP-009）

`free_energy(f, π, y, ps, st)` 沿用 `GaussianFactor`：`π` 是第一（起点）通道的进入 Dirac，`y` 是第二（终点）通道的进入 Dirac。该固定次序对应“起点未观测，终点已观测”这一情况；它不依赖求逆极性。它委托给 `local_free_energy`，熵为标量零。非 Dirac 参数会抛出异常。

`lens = first(assemble(f, p, ps, st))` 将流关系限制为极性 `p`。
`free_energy(lens, π, inputs, ps, st)` 计算 `invert` 输出处的终点残差，并加上未观测终点上的锚代价。`inputs` 是具名的 Dirac 观测，或直接是该 Dirac。这是定义 20 在该点求逆下的期望。熵为标量零。平凡先验代价为零；Dirac
先验在解出点不同时代价无穷，相同时为零；正常 Gaussian 的代价为
`½(u*-μ)'Λ(u*-μ)`（相对于其均值，不含归一化常数）。通道精度不会软化 Dirac。软观测、奇异 Gaussian 锚与其他信念族都会抛出异常。求逆本身仍忽略先验，所以这是给其输出计分，不是以先验为条件的后验流。

对 `dz/dt=0`，端点 `1,3` 给出进入能量 `½(3-1)²=2`。求解任一端点都得到零残差。未知端点的 Jacobian 是 `+1` 或 `-1`，因此以进入的未知量为中心、精度为 `J'J=1` 的
Gaussian 锚在解处的代价为 `½(3-1)²=2`。`test/conformance.jl` 在两个极性下检查该恒等式、无 `game_gap` 的完整因子一致性、透镜能量与不兼容的硬先验。对于任何关于未知量的仿射残差，同一恒等式都精确成立，精度为 `J'J`；非线性残差则给出 [[deq]] 中描述并测试的一阶 Gauss–Newton 近似。它假设解出点处残差为零；有限的积分误差未必满足该前提。

对任意终点计分应使用 `energy`/`scalar_energy`（[[L-ADR-0003 Pointwise energy and free energy are separate levels]] 的逐点层），而不是 `free_energy` 上的关键字。共享的实现与限制：[[point_game]]。

## 参数导数（LP-002，2026-10-26）

可选的核心 DI 扩展使用用户选择的后端，对内置 Euler/RK4 的终点能量求导。这是先离散后求导，包括函数式 Lux 状态更新，不是连续伴随。`test/parameter_ad.jl`
用标量线性动力学检查 ForwardDiff、Zygote、Mooncake、runtime-activity 的
Enzyme（Reverse 与 Forward）与 FD：$h=T/N$、乘子 $P(ah)$，

$$
z_1=P(ah)^N z_0,\qquad D_a z_1=N h P(ah)^{N-1}P'(ah)z_0.
$$

Euler 的 $P(q)=1+q$；RK4 的 $P(q)=1+q+q^2/2+q^3/6+q^4/24$。测试还针对依赖状态的阶段动力学比较 AD 与 FD，并通过图的局部自由能之和，用每个 AD 后端拟合一个已知的 Euler 参数。

加载 SciMLSensitivity 会激活 `SciMLIntegrator` 的终点扩展；其灵敏度算法与状态策略见 [[flow]]。参数向量是显式的 `ODEProblem.p`，使用核心的树辅助器重建，因此伴随能够看到每个 Lux 参数。默认 `:threaded` 策略下支持递归空状态。非空状态的原始回退及其对 AD 的拒绝保持不变。`state_policy=:fixed` 把灵敏度扩展到函数式的非空状态，在求解期间保持常数，并在最终终点前进一次。内置 Euler/RK4 支持同一可选策略；其默认仍把状态穿过每个阶段。这一区分纠正了 A 批次请求中的歧义：前进一次是 DEQ 的契约，不是内置流的契约。

[[flow]] 记录求解器/后端矩阵、状态语义与限制。`test/lp002_batch_a.jl` 使用的状态会影响场，并在更新时改变，因此采用阶段穿线的实现无法意外通过。它比较两个时间方向、终点的输入/参数导数、状态更新与高精度的 RK4 参考流。固定状态下的 `flow_logdet`
明确不受支持。默认 Tsit5 灵敏度覆盖 runtime-activity Enzyme 反向；Enzyme 前向会在上游回调初始化中失败。GPU 与二阶流灵敏度未测试。

内置终点流需要 Enzyme 的 **runtime activity**（SciML 只支持测试过的反向配置）：

```julia
using Enzyme, ADTypes, DifferentiationInterface
ad = AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))
# 或者：AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Forward))
J = energy_jacobian(f, z0, nothing, y, ps, st; wrt = :ps, ad)
g = energy_gradient(f, z0, nothing, y, ps, st; ad)
```

函数式阶段折叠会让常量模型/阶段内存在活跃计算中传递。静态活动分析不一定能区分该内存与活动存储；若没有 runtime activity，流可能抛出
`EnzymeRuntimeActivityError`。这是活动配置要求，不是不支持的流导数。Enzyme
的 [runtime-activity 文档](https://enzyme.mit.edu/julia/stable/faq/#faq-runtime-activity)
解释该模式启用的内存检查。

可选的 EnzymeCore activity 扩展使用 `EnzymeCore.runtime_activity` 检查
`ad.mode`（已在 EnzymeCore 0.8.26 中验证）。核心的因子导数入口与 Mycelium 的图梯度在进入 AD 前调用 `_check_factor_ad`。对内置 Euler/RK4，默认或显式的非
runtime 模式会抛出包含上述两种配置的 `ArgumentError`。该检查不需要 ForwardDiff；单独的 DEQ IFT 扩展仍需要。没有自定义的 `_flow` Enzyme 规则：普通求导处理阶段。任意外层 DI 函数都会绕过这些因子入口检查，因此必须自行选择 runtime activity。

`test/parameter_ad.jl` 针对 Euler/RK4 Jacobian、标量能量与自由能梯度的离散闭式检查两种 Enzyme 模式；针对带阶段依赖状态的 `ADCountingDynamics` 检查有限差分；还检查带 Nesterov 前瞻的图 `parameter_step` 学习。它还验证配置错误。DEQ
IFT 与计分的 LuxFactor 路径保留其通过普通 `AutoEnzyme()` 的检查；它们不需要该 runtime-activity 设置。

## 设备覆盖与输入梯度修复（2026-10-27）

内置穿线流曾使用 `foldl(...; init=(u,st))`。在被测的 Zygote 栈上，该初始化器中的输入无法接收到余切，尽管参数闭包梯度正常。一个 ChainRules 反向辅助器现在会在普通循环中执行相同序列的函数式 `_lux_step` 调用，并保留输入导数。原折叠仍保留为原生后端使用的原始计算。测试将 CPU 原始结果与原折叠逐位比较，并把输入导数与离散线性映射核对。阶段顺序和状态穿线均保持不变。

在宿主与设备上，默认区间使用状态精度，包括固定策略下的最终状态求值。一个时间依赖的测试用例会在每次求值时断言传入的时间精度，并与增广常量线性系统（$t'=1$，带一个额外常量坐标）的 Euler/RK4 稳定性多项式比较。JLArrays 测试覆盖前向/反向流、
Zygote 与 ForwardDiff 的输入/参数梯度、能量/自由能梯度与图参数驱动器，涵盖 Float32
与 Float64。函数式非空状态的阶段穿线与固定状态终点更新也会与 CPU 参考进行比较。
SciML 设备求解器与散度不在此覆盖内。Enzyme/Mooncake 的设备参数 AD 会被拒绝；其
CPU 流支持则保留。见 [[flow]] 与 [[solve]]。

最初的完整运行暴露了一个问题：当循环用作通用原始计算时，会出现 Enzyme 前向 runtime-activity
BLAS 错误。保留既有折叠作为原始计算，且只在 ChainRules 反向中使用循环，从而保留了此前测过的原生 Enzyme/Mooncake 路径；既有的 80 断言流测试集按原样重跑。

## 时间区间与求逆标签（Q44，LP-114）

`tspan` 必须恰有两个实数、有限且互不相同的端点；其他情况——NaN 或 Inf 端点、三元素区间、相等端点、复数端点或单元素区间——都会在构造时抛出 `ArgumentError`（IL-M6）。反向区间保留其文档中的含义：`t₁ < t₀` 表示向后积分。

默认 `(0.0, 1.0)` 并不暗中采用 Float64 类型。因子会记录使用了默认值，求解时默认时间取状态的元素类型，所以 `Float16`/`Float32` 状态给出 `Float16`/`Float32` 的端点、状态与对数行列式（IL-M1-cpu；旧实现中存储的 Float64 对会加宽每个默认流）。显式区间在宿主与设备上都按状态的原始实浮点类型提升。传给 `integrate` 的时间在
[[solve]] 中遵循同一规则。SciML 在构造问题前也提升初始状态。当区间使状态类型变宽时，灵敏度扩展也会提升类型较窄的展平参数，因此 ForwardDiffSensitivity 按求解精度初始化对偶数。

`assemble` 使用 `_empty_flow_state`——递归的空性测试——决定精确性标签：嵌套的全空 Lux 状态——即 `st isa NamedTuple` 且只有空叶——与平坦空状态一样视为无状态，对匹配网格上的对称固定步长积分器保留 `ExactInversion`（IL-M2）。非空状态仍保守地强制 `SolverInversion`。

解出点透镜博弈现在在进入状态处计算残差能量，并返回求逆得到的状态；见
[[point_game]]（IL-M3）。

## 对照 SciMLSensitivity（Q17）

`bench/ecosystem_layers/layers.jl`，第 2 与第 3 部分（2026-12-28；
SciMLSensitivity 7.119，Julia 1.12，仅 CPU，单 BLAS 线程）。
$\dot z=\tanh(Wz+b)$ 从 0 到 1，损失 $\tfrac12\lVert z(1)\rVert^2$，使用 Zygote 计算
$W$ 与 $b$ 的梯度。“我们的实现”是 `RK4Integrator`（先离散后求导）；其余使用经由
`SciMLIntegrator` 的 Tsit5，即我们对 OrdinaryDiffEq 与 SciMLSensitivity 的封装扩展。误差以 2000 步的 RK4 为基准，它与 Tsit5 在 $10^{-13}$ 到 $2\cdot10^{-14}$
内一致。时间单位为编译后的 ms，`solve / gradient`。

| | $n=2$ | $n=10$ | $n=100$ | error of the gradient |
|---|---|---|---|---|
| RK4, 10 steps | 0.006 / 0.08 | 0.015 / 0.14 | 0.10 / 1.5 | 3e-6 to 6e-6 |
| RK4, 100 steps | 0.04 / 0.79 | 0.12 / 1.4 | 0.97 / 11.7 | 3e-10 to 6e-10 |
| Tsit5 $10^{-6}$, `ForwardDiffSensitivity`（默认） | 0.10 / 0.36 | 0.07 / 2.8 | not run | 5e-8 to 9e-8 |
| Tsit5 $10^{-6}$, `InterpolatingAdjoint` | 0.04 / 1.4 | 0.06 / 1.9 | 0.35 / 9.0 | 4e-8 to 7e-8 |
| Tsit5 $10^{-10}$, `ForwardDiffSensitivity` | 0.08 / 0.70 | 0.16 / 8.4 | not run | 2e-11 to 3e-11 |
| Tsit5 $10^{-10}$, `InterpolatingAdjoint` | 0.08 / 4.0 | 0.24 / 7.6 | 1.2 / 42 | 6e-12 to 3e-11 |

`GaussAdjoint` 在这里比 `InterpolatingAdjoint` 慢 10 到 50%，分配的内存也更多（`results.txt`）。$n=100$ 时一次梯度的字节数：RK4 10 步为 5 MB，100 步为 45 MB；伴随为 23 到 137 MB。

后端（$n=4$）：Zygote、ForwardDiff、Enzyme 反向（带 runtime activity）与
Mooncake 能对试过的全部路线（RK4、Tsit5 默认与 `GaussAdjoint`）求导。对于没有标量索引的 JLArrays：RK4 与 `GaussAdjoint` 可以；**`SciMLIntegrator` 的默认灵敏度不行**（需要标量索引），因此在设备上必须选择一个伴随。未使用 GPU。

**这对我们自己的积分器说明什么。**在相同误差下，它们通常并不更快：容差
$10^{-6}$ 的 Tsit5 能达到远低于 10 步 RK4 的误差，但代价是后者的几倍；而 $n=2$ 处其
$10^{-10}$ 的前向模式梯度比 100 步的 RK4 便宜且更准。保留它们是因为它们不需要依赖（SciML 是扩展），能被每个试过的后端求导，能在 JLArrays 上运行，并且在误差
$10^{-6}$ 已足够的场合很便宜。刚性问题和自适应步长由 SciML 提供，我们直接使用而不重写。

未测量：GPU、刚性或光滑性较差的场、长时间区间、反方向、`BacksolveAdjoint`、不带我们包装器的直接 `ODEProblem`（因此包装器的代价未被单独分离）。
