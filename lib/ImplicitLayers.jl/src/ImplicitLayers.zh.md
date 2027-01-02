#implementation

> SciML 的隐式层作为 Lenticulum 因子：[[Implicit Learners]] 的**平衡**族，与 `VariationalDiffusion.jl` 的扩散族并列。

> 来源：代码：`ImplicitLayers.jl`、`deq.jl`、`flow.jl`、`luxfactor.jl`、`neuralode.jl`、`solve.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Parametric Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Parametric-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 论点，一张表

`DeepEquilibriumNetworks.jl` 与 `DiffEqFlux.jl` 都交给你一个 `AbstractLuxLayer`——一个方向在构造时固定的函数。两者都是*由*一个关系构建的。所以有两种包装方式：

| 包装器 | 你提供什么 | 极性 | 你得到什么 |
|---|---|---|---|
| [[luxfactor\|`LuxFactor`]] | 组装好的 `DeepEquilibriumNetwork` / `NeuralODE` | **1** | 图成员资格；一个带有额外计算步骤的 Lux 层 |
| [[deq\|`DEQFactor`]] | *cell* $g_\theta(z,x)$ | **2**（方阵时） | 关系，两个方向都可解 |
| [[neuralode\|`NeuralODEFactor`]] | *动力学* $f_\theta(z,t)$ | **2**，总是 | 两个端点的积分；数值求逆取决于方法 |

测试套件在同一个对象上比较：同一个 cell 包装为 `LuxFactor` 时有一个极性，包装为 `DEQFactor` 时有两个，参数完全相同。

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
`OrdinaryDiffEqTsit5` 提供 Tsit5，`OrdinaryDiffEqSDIRK` 提供中点/梯形，两者都引入 `OrdinaryDiffEqCore` 与 `SciMLBase`，但不引入总包中无关的求解器。加载、可逆条件、CNF 增广与测试见 [[flow]]。

可选 AD 现在使用 DifferentiationInterface，搭配用户提供的 ADTypes 后端。
DEQ 的两个求解极性都有 ForwardDiff、Zygote、
Enzyme 与 Mooncake 的一阶 IFT 规则，默认使用稠密 LU，或可选择启用免矩阵的 GMRES，并通过共享预条件与经 `KrylovIFT` 的真实残差检查。
`LimitedBroydenSolver` 限制原问题的存储。`deq_hvp` 与 `solve_input_hvp` 提供专用的稠密二阶伴随，使用 ForwardDiff 的残差与损失导数。
Euler/RK4 的端点 AD 也支持运行时活动的 Enzyme；SciMLSensitivity
支持已测试的 Tsit5/Vern7/Kvaerno3/KenCarp4 端点算法，搭配 ForwardDiff/Zygote/Mooncake
与可选择启用的固定非空 Lux 状态；运行时活动的 Enzyme 反向覆盖默认 Tsit5；见 [[neuralode]]。基础包在导数信息上仍使用有限差分：

> RED-Diff 的停止梯度意味着扩散族**完全不需要网络的导数**，因此避免使用 AD 对它没有任何代价。平衡族的反向传播**就是**一个由 Jacobian 构建的线性方程组——IFT 不是可以跳过的近似。在这里避免 AD 的代价是可扩展性：`fd_jacobian` 需要 $O(n)$ 次前向传播，并被如实标注为测试规模的工具。

基础导数工具适合小系统。可选的端点敏感度具有上述测试范围；没有为这个包装器建立通用的设备支持。

## 它暴露了什么

- **求逆仍返回点。**`GaussianBelief` 现在在 `LenticulumCore` 里，但这些因子仍返回 `DiracBelief`。一般非高斯的推前信念尚未实现；`flow_logdet` 计算连续密度修正，而不传输信念。见 [[The Equilibrium Family]] §5。
- **Dirac 值的求逆没有 Bethe 自由能。**这里的两个因子都贡献能量而不贡献熵，因此 [[Bethe Free Energy]] 的计数修正没有可修正的对象，混合图的总和不等于 $-\log p(y)$。与 `VariationalDiffusion`
  得出的结论相同。
- **DEQ 的奇异 Jacobian 就是代数族的判别式。**[[Implicit Learners]] 三个族中的两个在同一个地方因同一个原因失败——见
  [[solve]] §3。

相关：[[Implicit Learners]]、[[The Equilibrium Family]]、[[Lux as a Parametric Lens]]、
[[Factors are Parameterized Statistical Games]]


批次 A（2026-10-27）加入 `BroydenIFT()`，用于每次求解保留逆历史，并显式规定转置方向；还加入 `state_policy=:fixed`，使流状态在每次求解内保持恒定，并只在最后更新一次。默认仍为 `DenseIFT`、稠密 Broyden 与阶段/求值状态传递。[[solve]]、[[deq]] 与 [[flow]] 给出测试范围与不受支持的组合；`test/lp002_batch_a.jl` 提供 oracle。


## JLArrays 覆盖（2026-10-27）

`test/device_arrays.jl` 在禁用标量索引下检查设备子集：两个 DEQ 极性搭配三个原始求解器与可选择启用的 KrylovIFT，以及 Euler/RK4
流/梯度。默认的 DEQ 初始猜测采用观测值的精度。设备上的 DenseIFT 需要后端提供 LU，而 JLArrays 没有。硬件 GPU、SciML 设备敏感度、设备二阶与 Enzyme/Mooncake 设备规则尚未测试或不受支持；见 [[solve]] 与 [[flow]]。

## 信念-点辅助器（Q44，LP-114）

`_point` 从传入消息读出一个点：直接读取 Dirac 值；对于带 `η` 属性的信念，则回退到典范均值。该回退只捕获两种表示"这个信念没有均值"的失败——反常信念的 `ArgumentError` 与缺失的 `belief_mean` 方法——其余一律重新抛出。因此，调用者 `belief_mean` 方法内部的无关错误会继续传播，而不会被静默转换成 `nothing`（IL-L1-catch）。
