#implementation

> `NeuralODEFactor` 暴露数值流的两个端点。反向积分近似连续逆；离散精确性
> 依赖积分器。

> 来源：Hairer, Lubich, Wanner, *Geometric Numerical Integration*, 2nd ed., II.3（伴随与对称方法）；代码：`neuralode.jl`、`flow.jl`、`../examples/flow_roundtrip.jl`、`../test/roundtrip.jl`、`../test/sciml.jl`、`../test/parameter_ad.jl`、`../ext/ImplicitLayersEnzymeCoreActivityExt.jl`
>
> 文献：[[Bibliography#^hairer2006geometric|Hairer et al. 2006]]
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Reverse Derivative Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Reverse-Derivative-Category) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 图自由能的边方向

`NeuralODEFactor` 声明 `Mycelium.uses_cavity == true`：其局部自由能从进入
的点求值终点残差，端点缺席时返回零。图自由能求值以 `ArgumentError` 拒绝附
接的 `Emitting()` 边；若该通道也必须发消息请用 `Bidirectional()`。被允许边上
缺失的消息保留既有局部行为。见 [[free_energy]] 与
[[LP-014 Emitting edges drop the cavity message from the free energy]]。

## 1. 两个方向，都是积分

$$
z_0 \text{ observed} \;\Rightarrow\; z_1 = \Phi_{t_0\to t_1}(z_0)
\qquad\qquad
z_1 \text{ observed} \;\Rightarrow\; z_0 = \Phi_{t_1\to t_0}(z_1)
$$

两者是同一个积分器、端点互换（[[flow]] §1）。与项目里其他双向因子比较：

| factor | direction A | direction B | cost of B |
|---|---|---|---|
| `GaussianFactor` | pushforward | likelihood | 不同的算术，均闭式 |
| `LinearConstraintFactor` | solve for $x_t$ | solve for $x_s$ | 相同；构造上非因果 |
| `DEQFactor` | root-find for $z$ | root-find for $x$ | 可能不收敛；需要方残差 |
| **`NeuralODEFactor`** | integrate | integrate | 同一格式；工作量与精度随方向 |

`supported_polarities` 永远返回两个元素，无维度条件。这是接口能力，不是精度
或收敛保证。

## 2. 求逆标签描述的是离散映射

残差用数值前向映射，$r = z_1 - \Phi_h(z_0)$。只要 ODE 在区间两个方向上有唯
一解，精确连续流就可逆；这不让离散化可逆。

`assemble` 用 `inversion_kind(integrator, t₀, t₁)`。Euler、RK4 与自适应
SciML 求解收到 `SolverInversion(integrator)`，既有的非精确求解器标签。没有共
享 core 类型改变。两个求逆标签用同一终点积分与点透镜博弈。

固定步长的 `ImplicitMidpoint` 与 `Trapezoid` 是对称的：反演一步就是求其逆
（Hairer–Lubich–Wanner, II.3）。`ExactInversion` 只在 `adaptive=false`、正的
`dt` 整除区间、无自定义步长限制器、且只有白名单求解选项
`dt`、`adaptive`、`abstol`、`reltol`、`maxiters` 时使用。匹配的网格对时间依
赖场要紧：被缩短的最后一步在反演下会出现在另一端。这里的精确性到非线性求解
容差与舍入为止，**不是**连续流精度，并假设收敛的阶段与确定的动力学。非空
Lux 状态保守地强制 `SolverInversion`，因为状态更新可能改变场。扩展见
[[flow]]。

透镜博弈给实际的终点残差计分。前向产生的端点即便积分器很差也满足自己的残
差；反向产生的不必。

## 3. 流不能改变维度

`NeuralODEFactor` 只取**一个** `dim`，不是两个，因为 $z(t)$ 对所有 $t$ 都住在
同一空间。所以 `channels` 给两个通道同一空间，而这是真实的建模限制：
NeuralODE 不能做压缩的编码器。`DEQFactor` 的两个通道独立；本因子的是同一空
间在两个时刻。

这也是 [[flow]] §3 的密度故事能成立的原因——变量代换需要等维空间之间的双
射。

## 4. 实现困难

### 4.1 状态穿线依赖积分路径

内置 Euler/RK4 的终点流用函数式折叠，逐步携带 `(z, st)`。RK4 按序把状态穿过
四个阶段。这条路径上没有 `Ref` 改动，所以 Zygote 能对实际的离散映射求导。公
开的 `vectorfield`、自适应 SciML 与散度路径保留既有的 `Ref` 接口。

对无状态的动力学层这是对的。对带运行统计的则是任意的——而且这里比
[[deq]] §4.1 更糟，因为 RK4 每步在轨迹之外的*中间*点求值场四次。NeuralODE
里的 `BatchNorm` 会从解从未访问的点累积统计。自适应求解还把状态穿过被拒绝的
试验与隐式求解器求值。依赖状态的动力学未必定义确定的 ODE 或可逆映射。

### 4.2 `flow_logdet` 存在而什么都用不了它

它计算传输密度的散度修正，但求逆仍返回 `DiracBelief`。`GaussianBelief` 在
`LenticulumCore` 里可用；一般的非 Gaussian 推前信念未实现，所以该修正还不能
经本因子传输信念。

LP-113 IL-H8 修复了穿线的有状态动力学的散度。每个扰动收到传给其基础求值的
状态。对函数式 Lux 更新的层，探针状态被丢弃。返回的状态只跟阶段与基础求值
走。SciML 下，增广 RHS 为速度与迹共享一次基础求值。`test/lp113.jl` 用依赖
计数器的仿射动力学检查迹与返回状态。

### 4.3 截断误差与逆条件数是两回事

反演 Euler 或 RK4 即便在精确算术中也不求逆其前向步。对 $z'=az$，$h=T/N$，
Euler 的前向乘子是 $1+ah$、反向乘子是 $1-ah$，而离散逆是 $(1+ah)^{-1}$。于是
相对终点往返残差是

$$
\left|1-(1-a^2h^2)^N\right| = a^2Th + O(h^2).
$$

Euler 往返是 $O(h)$。RK4 有 $O(h^4)$ 前向全局误差，对光滑动力学、固定区间、
有界误差放大有 $O(h^4)$ 往返界。对该**标量线性往返，尖锐的阶是五**而非四。
其多项式 $R(x)=1+x+x^2/2+x^3/6+x^4/24$ 满足

$$
R(x)R(-x)=1+\frac{x^6}{72}+\frac{x^8}{576},
\qquad
\left|[R(ah)R(-ah)]^N-1\right| = \frac{a^6T}{72}h^5 + O(h^7).
$$

于是 $N$ 加倍给出的比值趋近 2（Euler 往返）、32（线性 RK4 往返）与 16（RK4
对 $e^{aT}$ 的前向误差）。`test/roundtrip.jl` 断言全部三个：Euler 在
$N=400,800,1600$ 于 4% 内，RK4 在 $N=100,200,400$ 往返于 2% 内、前向误差于
4% 内。这些网格保持 $|a|h$ 小；裕度容纳有限步修正。256 位 BigFloat 避免
Float64 的抵消下限。

用以下命令复现该表：

```sh
julia --project=lib/ImplicitLayers.jl lib/ImplicitLayers.jl/examples/flow_roundtrip.jl
```

脚本从 $[0,1]$ 上的端点 3 出发、反向，然后测 $|3-\Phi_h(z_0)|/3$ 与
$|z_0-3e^{-a}|/|3e^{-a}|$。下面的值是它的 256 位结果，舍入到六位；测试还检查
其精确离散多项式公式。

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

默认 $N=50$ 下，$a=-5$ 的 Euler 残差 0.395、起点误差 20.9%。RK4 在那里给
$6.953127\times10^{-7}$，但 $N=1$ 时残差 895.18。无论标签还是固定步长都
不能使这些差异无害。

与离散化无关地，对收缩连续流求逆把绝对终点扰动放大 $e^{|a|T}$（标量 $a<0$
时逆导数的范数）。$a=-5,T=1$ 时约 148.4。这是绝对误差放大，不是标量的相对
条件数 148.4。对称积分器能求逆自己的离散映射，却不保证准确恢复连续起点或消
除该条件数。`test/sciml.jl` 在 `abstol=reltol=1e-12` 验证对称往返，并随容差
收紧测 Tsit5 残差；两者都不承诺全局残差界。

### 4.4 `local_free_energy` 在关系上恒为零

$r = z_1 - \Phi(z_0)$，若 $z_1$ *来自* $\Phi(z_0)$，则 $r=0$ 由构造。所以自
由能是个好不变量（测试用它当不变量）而是个无用的诊断：它分不出积分好的流与
积分坏的流，因为两者都满足自己的残差。

反向解出的终点可能因往返误差有非零前向残差。透镜博弈保留该残差。与更细的积
分比较能估计离散化误差；博弈不做该比较。

### 4.5 `prior` 参数真的未被使用

与 [[deq]] 不同——那里它热启动求解器——流没有可热启动的东西。求逆接受并忽略
它。透镜博弈在返回点处单独给锚代价计分；它不为以先验为条件而改变流。

相关：[[flow]]、[[deq]]、[[luxfactor]]、[[NeuralODE as an Invertible Factor]]、
[[The Equilibrium Family]]、[[Inversions and Bayesian Lenses]]

## 进入因子博弈与解出点透镜博弈（LP-009）

`free_energy(f, π, y, ps, st)` 沿用 `GaussianFactor`：`π` 是第一（起点）通道
的进入 Dirac，`y` 是第二（终点）通道的进入 Dirac。该固定次序对应起点未观
测、终点观测；它不依赖求逆极性。它委托给 `local_free_energy`，熵是标量零。
非 Dirac 参数抛出。

`lens = first(assemble(f, p, ps, st))` 把流关系限制到极性 `p`。
`free_energy(lens, π, inputs, ps, st)` 在 `invert` 的输出处求值终点残差，
加上未观测终点上的锚代价。`inputs` 是命名的 Dirac 观测或直接那个 Dirac。这
是 Definition 20 的期望在该点求逆之下。熵是标量零。平凡先验代价为零；Dirac
先验在解出点不同时代价无穷、相同时为零；真正的 Gaussian 代价
`½(u*-μ)'Λ(u*-μ)`，相对其均值，不含归一化常数。通道精度不软化 Dirac。软观
测、奇异 Gaussian 锚与其他信念族抛出。求逆本身仍忽略先验，所以这是给其输出
计分，不是以先验为条件的后验流。

对 `dz/dt=0`，端点 `1,3` 给进入能量 `½(3-1)²=2`。解任一端点给残差零。未知
端点的 Jacobian 是 `+1` 或 `-1`，所以中心在进入的未知量、精度 `J'J=1` 的
Gaussian 锚在解处代价 `½(3-1)²=2`。`test/conformance.jl` 在两个极性下检查
该恒等式、无 `game_gap` 的完整因子一致性、透镜能量与不兼容的硬先验。同一恒
等式对任何未知量的仿射残差精确成立，精度 `J'J`；非线性残差给出 [[deq]] 中描
述并测试的一阶 Gauss–Newton 近似。它假设解出点处残差为零；有限的积分误差未
必满足该前提。

给任意终点计分用 `energy`/`scalar_energy`（[[L-ADR-0003 Pointwise energy and
free energy are separate levels]] 的逐点层），不是 `free_energy` 上的关键
字。共享的实现与限制：[[point_game]]。

## 参数导数（LP-002，2026-10-26）

可选的 core DI 扩展以用户选择的后端对内置 Euler/RK4 的终点能量求导。这是先
离散后求导，包括函数式 Lux 状态更新，不是连续伴随。`test/parameter_ad.jl`
用标量线性动力学检查 ForwardDiff、Zygote、Mooncake、runtime-activity 的
Enzyme（Reverse 与 Forward）与 FD：$h=T/N$、乘子 $P(ah)$，

$$
z_1=P(ah)^N z_0,\qquad D_a z_1=N h P(ah)^{N-1}P'(ah)z_0.
$$

Euler 的 $P(q)=1+q$；RK4 的 $P(q)=1+q+q^2/2+q^3/6+q^4/24$。测试还对照
依赖状态的动力学的 AD 与 FD，并用每个 AD 后端经图的局部自由能之和拟合一个已
知的 Euler 参数。

加载 SciMLSensitivity 激活 `SciMLIntegrator` 的终点扩展；其灵敏度算法与状
态策略见 [[flow]]。参数向量是显式的 `ODEProblem.p`，用 core 的树辅助器重
建，所以伴随看到每个 Lux 参数。默认 `:threaded` 策略下支持递归空状态。非空
状态的原始回退及其 AD 拒绝不变。`state_policy=:fixed` 把灵敏度扩展到函数式
的非空状态，在求解中保持常数、在最终终点前进一次。内置 Euler/RK4 支持同一选
入策略；其默认仍把状态穿过每个阶段。这一区分纠正了 batch A 请求中的歧义：
前进一次是 DEQ 的契约，不是内置流的契约。

[[flow]] 记录求解器/后端矩阵、状态语义与限制。`test/lp002_batch_a.jl` 用的
状态影响场且在更新时改变，所以阶段穿线的实现无法意外通过。它比较两个时间方
向、终点的输入/参数导数、状态更新与紧的 RK4 参考流。固定状态的 `flow_logdet`
显式不支持。默认 Tsit5 灵敏度覆盖 runtime-activity Enzyme 反向；Enzyme 前向
失败于上游的回调初始化。GPU 与二阶流灵敏度未测试。

内置终点流需要 Enzyme 的 **runtime activity**（SciML 只支持测试过的反向配
置）：

```julia
using Enzyme, ADTypes, DifferentiationInterface
ad = AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))
# 或者：AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Forward))
J = energy_jacobian(f, z0, nothing, y, ps, st; wrt = :ps, ad)
g = energy_gradient(f, z0, nothing, y, ps, st; ad)
```

函数式的阶段折叠把常数模型/阶段内存带过一个活动的计算。静态活动分析不一定
能区分该内存与活动存储；没有 runtime activity，流可能抛
`EnzymeRuntimeActivityError`。这是活动配置要求，不是不支持的流导数。Enzyme
的 [runtime-activity 文档](https://enzyme.mit.edu/julia/stable/faq/#faq-runtime-activity)
解释该模式启用的内存检查。

可选的 EnzymeCore activity 扩展用 `EnzymeCore.runtime_activity` 检查
`ad.mode`（以 EnzymeCore 0.8.26 验证）。Core 的因子导数入口与 Mycelium 的图
梯度在进入 AD 前调 `_check_factor_ad`。对内置 Euler/RK4，默认或显式非
runtime 模式抛出含上述两种配置的 `ArgumentError`。该检查不需要 ForwardDiff；
单独的 DEQ IFT 扩展仍需要。没有自定义的 `_flow` Enzyme 规则：普通求导处理阶
段。任意的外层 DI 函数绕过这些因子入口检查，必须自行选择 runtime activity。

`test/parameter_ad.jl` 用 Euler/RK4 Jacobian 的离散闭式检查两个 Enzyme 模
式、标量能量与自由能梯度、带阶段依赖状态的 `ADCountingDynamics` 的有限差
分、以及带 Nesterov 前瞻的图 `parameter_step` 学习。它还验证配置错误。DEQ
IFT 与计分的 LuxFactor 路径保留其通过普通 `AutoEnzyme()` 的检查；它们不需要
该 runtime-activity 设置。

## 设备覆盖与输入梯度修复（2026-10-27）

内置穿线流曾用 `foldl(...; init=(u,st))`。在被测的 Zygote 栈上，该初始化器
中的输入收不到余切，尽管参数闭包梯度正常。一个 ChainRules 反向辅助器现在在
普通循环中执行同一序列的函数式 `_lux_step` 调用并保留输入导数。原折叠保留为
原生后端用的原始计算。测试把 CPU 原始结果与原折叠逐位比较，并把输入导数与离
散线性映射核对。阶段次序与状态穿线都不变。

宿主与设备上，默认区间用状态精度，包括固定策略的最终状态求值。一个时间依赖
夹具在每次求值断言进入的时间精度，并与增广常数线性系统（$t'=1$，带一个额外
常数坐标）的 Euler/RK4 稳定性多项式比较。JLArrays 测试覆盖前向/反向流、
Zygote 与 ForwardDiff 的输入/参数梯度、能量/自由能梯度与图参数驱动器，Float32
与 Float64。函数式非空状态的阶段穿线与固定状态终点更新也与 CPU 参考比较。
SciML 设备求解器与散度不在此覆盖内。Enzyme/Mooncake 设备参数 AD 被拒绝；其
CPU 流支持保留。见 [[flow]] 与 [[solve]]。

最初的完整运行暴露了把循环当一般原始计算时的 Enzyme 前向 runtime-activity
BLAS 错误。保留既有折叠原始计算、只在 ChainRules 反向中用循环，保留了此前测
过的原生 Enzyme/Mooncake 路径；既有的 80 断言流测试集原样重跑。

## 时间区间与求逆标签（Q44，LP-114）

`tspan` 必须恰有两个实的、有限的、不同的端点；其余——NaN 或 Inf 端点、三元
素区间、相等端点、复数或单元素区间——在构造时抛 `ArgumentError`（IL-M6）。
反区间保留其文档化的含义：`t₁ < t₀` 向后积分。

默认 `(0.0, 1.0)` 不是伪装的 Float64 对。因子记录默认被使用，求解时默认时间
取状态的元素类型，所以 `Float16`/`Float32` 状态给出 `Float16`/`Float32` 的端
点、状态与 logdet（IL-M1-cpu；旧的存储 Float64 对曾加宽每个默认流）。显式区
间在宿主与设备上都用状态的原始实浮点类型提升。传给 `integrate` 的时间在
[[solve]] 中遵循同一规则。SciML 在构造问题前也提升初始状态。当区间加宽状态
时，灵敏度扩展也加宽更窄的展平参数，所以 ForwardDiffSensitivity 以求解精度
播种对偶。

`assemble` 用 `_empty_flow_state`——递归的空性测试——决定精确性标签：嵌套
的全空 Lux 状态——只有空叶的 `st isa NamedTuple`——与平坦的空状态一样无形
式，对匹配网格上的对称固定步长积分器保留 `ExactInversion`（IL-M2）。非空状
态仍保守地强制 `SolverInversion`。

解出点透镜博弈现在在进入状态处求值残差能量并返回求逆的状态；见
[[point_game]]（IL-M3）。

## 对照 SciMLSensitivity（Q17）

`bench/ecosystem_layers/layers.jl`，第 2 与第 3 部分（2026-12-28；
SciMLSensitivity 7.119，Julia 1.12，仅 CPU，单 BLAS 线程）。
$\dot z=\tanh(Wz+b)$ 从 0 到 1，损失 $\tfrac12\lVert z(1)\rVert^2$，Zygote 取
$W$ 与 $b$ 的梯度。“Ours” 是 `RK4Integrator`（先离散后求导）；其余是经
`SciMLIntegrator` 的 Tsit5，即我们围绕 OrdinaryDiffEq 与 SciMLSensitivity 的
扩展。误差相对 2000 步的 RK4，它与 Tsit5 在 $10^{-13}$ 到 $2\cdot10^{-14}$
一致。时间为编译后的 ms，`solve / gradient`。

| | $n=2$ | $n=10$ | $n=100$ | error of the gradient |
|---|---|---|---|---|
| RK4, 10 steps | 0.006 / 0.08 | 0.015 / 0.14 | 0.10 / 1.5 | 3e-6 to 6e-6 |
| RK4, 100 steps | 0.04 / 0.79 | 0.12 / 1.4 | 0.97 / 11.7 | 3e-10 to 6e-10 |
| Tsit5 $10^{-6}$, `ForwardDiffSensitivity`（默认） | 0.10 / 0.36 | 0.07 / 2.8 | not run | 5e-8 to 9e-8 |
| Tsit5 $10^{-6}$, `InterpolatingAdjoint` | 0.04 / 1.4 | 0.06 / 1.9 | 0.35 / 9.0 | 4e-8 to 7e-8 |
| Tsit5 $10^{-10}$, `ForwardDiffSensitivity` | 0.08 / 0.70 | 0.16 / 8.4 | not run | 2e-11 to 3e-11 |
| Tsit5 $10^{-10}$, `InterpolatingAdjoint` | 0.08 / 4.0 | 0.24 / 7.6 | 1.2 / 42 | 6e-12 to 3e-11 |

`GaussAdjoint` 在这里比 `InterpolatingAdjoint` 慢 10 到 50%，分配更多
（`results.txt`）。$n=100$ 处一次梯度的字节：RK4 10 步 5 MB、100 步 45 MB；
伴随 23 到 137 MB。

后端（$n=4$）：Zygote、ForwardDiff、Enzyme 反向（带 runtime activity）与
Mooncake 对试过的全部路线（RK4、Tsit5 默认与 `GaussAdjoint`）求导。无标量
索引的 JLArrays：RK4 与 `GaussAdjoint` 可以；**`SciMLIntegrator` 的默认灵敏
度不行**（标量索引），所以设备上必须选一个伴随。未用 GPU。

**这对我们自己的积分器说明什么。**同样的误差下它们一般不更快：容差
$10^{-6}$ 的 Tsit5 以几倍代价达到远小于 10 步 RK4 的误差，而 $n=2$ 处其
$10^{-10}$ 的前向模式梯度比 100 步的 RK4 便宜且更准。它们留下是因为不需要依
赖（SciML 是扩展）、被每个试过的后端求导、在 JLArrays 上运行、且在误差
$10^{-6}$ 就够的地方便宜。刚性问题与自适应步长是 SciML 的，我们用而不重写。

未测：GPU、刚性或欠光滑的场、长时间区间、反方向、`BacksolveAdjoint`、不带
我们包装器的直接 `ODEProblem`（所以包装器的代价没有被分离）。
