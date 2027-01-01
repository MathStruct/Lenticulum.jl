#implementation

> SciML 的隐式层作为 Lenticulum 因子：[[Implicit Learners]] 的**平衡**族，
> 与 `VariationalDiffusion.jl` 的扩散族并列。

> 来源：代码：`ImplicitLayers.jl`、`deq.jl`、`flow.jl`、`luxfactor.jl`、`neuralode.jl`、`solve.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Parametric Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Parametric-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 论点，一张表

`DeepEquilibriumNetworks.jl` 与 `DiffEqFlux.jl` 都交给你一个 `AbstractLuxLayer`——
一个方向在构造时固定的函数。两者都是*由*一个关系构建的。所以有两种包装方式：

| 包装器 | 你提供什么 | 极性 | 你得到什么 |
|---|---|---|---|
| [[luxfactor\|`LuxFactor`]] | 组装好的 `DeepEquilibriumNetwork` / `NeuralODE` | **1** | 图成员资格；一个多绕了几步的 Lux 层 |
| [[deq\|`DEQFactor`]] | *cell* $g_\theta(z,x)$ | **2**（方阵时） | 关系，两个方向都可解 |
| [[neuralode\|`NeuralODEFactor`]] | *动力学* $f_\theta(z,t)$ | **2**，总是 | 两个端点积分；数值逆取决于方法 |

测试套件在同一个对象上做比较：同一个 cell 作为 `LuxFactor` 包装有
一个极性，作为 `DEQFactor` 有两个，参数完全相同。

## 文件

| 文件 | 笔记 |
|---|---|
| `solve.jl` | [[solve]]——Picard、稠密/有限 Broyden、`SolveReport`、预条件 IFT |
| `deq.jl` | [[deq]]——两个求解极性、一阶 AD 与稠密 HVP |
| `flow.jl` | [[flow]]——定步长 RK 的**正**向与**反**向、CNF 散度 |
| `neuralode.jl` | [[neuralode]]——流关系 |
| `luxfactor.jl` | [[luxfactor]]——任意 Lux 层，单极性 |

概念笔记：[[The Equilibrium Family]]、[[DEQ as a Relation]]、
[[NeuralODE as an Invertible Factor]]。

## 依赖，以及 AD 的一条线

**没有对 SciML 的硬依赖**。该包依赖 `LenticulumCore`、`Mycelium`、
`LuxCore`、`Random`、`LinearAlgebra` 与 `DispatchDoctor`。内建求根器与 Euler/RK4
没有 SciML 也可用。可选的 `SciMLIntegrator` 通过包扩展加载；
`OrdinaryDiffEqTsit5` 提供 Tsit5，`OrdinaryDiffEqSDIRK` 提供中点/梯形，两者
都带入 `OrdinaryDiffEqCore` 与 `SciMLBase`，而没有总包里无关的求解器。
加载、可逆条件、CNF 增广与测试见 [[flow]]。

可选 AD 现在使用 DifferentiationInterface 配用户提供的 ADTypes 后端。
DEQ 的两个求解极性都有 ForwardDiff、Zygote、
Enzyme 与 Mooncake 的一阶 IFT 规则，默认稠密 LU，或选择开启免矩阵的 GMRES，配共享的预条件
与经 `KrylovIFT` 的真实残差检查。
`LimitedBroydenSolver` 限制原始存储。`deq_hvp` 与 `solve_input_hvp` 提供专用的稠密
二阶伴随，使用 ForwardDiff 的残差与损失导数。
Euler/RK4 的端点 AD 也支持运行时活动的 Enzyme；SciMLSensitivity
支持测试过的 Tsit5/Vern7/Kvaerno3/KenCarp4 端点算法，配 ForwardDiff/Zygote/Mooncake
与选择开启的固定非空 Lux 状态；运行时活动的 Enzyme 反向覆盖默认 Tsit5；见 [[neuralode]]。基础
包在导数信息上仍使用有限差分：

> RED-Diff 的停止梯度意味着扩散族**完全不需要网络的导数**，所以避开 AD 对它毫无代价。平衡族的反向传播**就是**一个由 Jacobian 构建的
> 线性方程组——IFT 不是可以跳过的近似。
> 在这里避开 AD 付出的是可扩展性：`fd_jacobian` 是 $O(n)$ 次前向传播，并被如实地
> 标注为测试规模的工具。

基础导数工具适合小系统。可选的端点敏感度
具有上述测试范围；不为这个包装器建立一般的设备支持。

## 它暴露了什么

- **求逆仍返回点。**`GaussianBelief` 现在在 `LenticulumCore` 里，但
  这些因子仍返回 `DiracBelief`。一般非高斯的推前信念没有
  实现；`flow_logdet` 计算连续的密度修正而不
  搬运信念。见 [[The Equilibrium Family]] §5。
- **Dirac 值的求逆没有 Bethe 自由能。**这里的两个因子都贡献
  能量而无熵，所以 [[Bethe Free Energy]] 的计数修正无物可
  修正，混合图的总和不等于 $-\log p(y)$。与 `VariationalDiffusion`
  得出的结论相同。
- **DEQ 的奇异 Jacobian 就是代数族的判别式。**[[Implicit Learners]] 三个族中的两个在同一个地方因同一个原因失败——见
  [[solve]] §3。

相关：[[Implicit Learners]]、[[The Equilibrium Family]]、[[Lux as a Parametric Lens]]、
[[Factors are Parameterized Statistical Games]]


批次 A（2026-10-27）加入 `BroydenIFT()` 用于逐次求解保留的逆历史，
带显式的转置取向，以及 `state_policy=:fixed` 用于每次求解恒定的
流状态加一次最终更新。默认仍为 `DenseIFT`、稠密 Broyden 与
阶段/求值状态穿线。[[solve]]、[[deq]] 与 [[flow]] 给出测试范围
与不受支持的组合；`test/lp002_batch_a.jl` 提供 oracle。


## JLArrays 覆盖（2026-10-27）

`test/device_arrays.jl` 在禁用标量索引下检查设备子集：
两个 DEQ 极性配三个原始求解器与选择开启的 KrylovIFT，以及 Euler/RK4
流/梯度。默认的 DEQ 初始猜测跟随观测精度。设备的 DenseIFT 需要后端 LU，
JLArrays 没有。硬件 GPU、SciML 设备敏感度、设备二阶
与 Enzyme/Mooncake 设备规则未测试/不受支持；见 [[solve]] 与 [[flow]]。

## 信念-点辅助器（Q44，LP-114）

`_point` 从传入消息读出一个点：直接读 Dirac 值，对带 `η` 属性的信念
回退到典范均值。该回退只捕获两种意味着"这个信念没有均值"的
失败——反常信念的 `ArgumentError` 与缺失的 `belief_mean` 方法——
其余一律重新抛出，这样调用者 `belief_mean` 方法内部无关的错误
得以传播，而不是静默地变成 `nothing`（IL-L1-catch）。
