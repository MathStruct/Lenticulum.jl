#implementation

> 学得网络的导数怎么算：经**用户选择的任何 AD 后端**、在任何设备上，而包本
> 身不持有任何 AD 依赖。`NoisePredictor` 上一个字段、五个钩子、两个包扩展。
> 以及这是为哪种模型准备的：低维联合空间上的**小**扩散模型，不是图像
> U-Net。

> 来源：代码：`predictor.jl`（`ad`、`_apply`）、`analytic.jl`（`epsilon_jacobian`、`epsilon_vjp_params`）、`ext/VariationalDiffusionDifferentiationInterfaceExt.jl`、`ext/VariationalDiffusionReactantExt.jl`、`examples/circle_mlp.jl`；ADTypes.jl、DifferentiationInterface.jl 与 Reactant.jl 的文档；Moses & Churavy, *Instead of Rewriting Foreign Code for Machine Learning, Automatically Synthesize Fast Gradients*, NeurIPS 2020（Enzyme）
>
> 文献：[[Bibliography#^moses2020enzyme|Moses & Churavy 2020]]
>
> 理论：[[Backpropagation through Implicit Inference]] §8 说需要哪些导数、为什么。

## 1. 什么需要导数，什么不需要

| quantity | used by | how it is computed |
|---|---|---|
| $\varepsilon_\theta(x, t)$ | 一切 | `epsilon` → `_apply(ad, …)`：普通 Lux，或编译 |
| 自由坐标上的 $\partial_x\varepsilon_\theta$，一个 $\lvert F\rvert\times\lvert F\rvert$ 块 | `implicit_infer`（Newton、稳定性）、`implicit_laplace`、`implicit_pullback`（伴随求解） | `epsilon_jacobian_block`：后端，或无后端时沿自由坐标的有限差分（[[implicit]] §6） |
| $(\partial_x\varepsilon_\theta)^\top w$，输入 VJP | `implicit_pullback`（被钳输入的余切）；`KrylovSolve`（伴随 GMRES、Lanczos） | `epsilon_vjp_input`：后端，或有限差分 Jacobian |
| $(\partial_x\varepsilon_\theta)\,v$，输入 JVP | `KrylovSolve`（Newton GMRES、Lanczos、共轭梯度） | `epsilon_jvp_input`：经后端的前向模式；仅反向的后端与无后端时一次方向差分（[[krylov]]） |
| 完整的 $\partial_x\varepsilon_\theta$ | 测试、教程、逐节点 Jacobian | `epsilon_jacobian` |
| $(\partial_\theta\varepsilon_\theta)^\top w$，参数 VJP | 仅 `implicit_pullback` | `epsilon_vjp_params`：后端；无后端时报错 |

采样、RED-Diff 与闭式预测器的推断不需要其中任何东西。学得的网络需要
Jacobian 做快速推断、需要 VJP 才能穿过自己的推断被训练。从没有东西穿过*求
解器*求导：求解器循环留在普通 Julia 里，隐函数定理把反向传播变成一次线性求
解加每个场节点一次 VJP（[[Parallelism and Compilation]] §6，"never trace
through a solver"）。

## 2. 设计：一个 `ad` 字段与六个钩子

```julia
pred = NoisePredictor(model, VPSDE(); input, ad = AutoZygote())
```

`ad` 是任意 ADTypes 对象，或 `nothing`（默认）。core 定义六个内部函数，扩
展为它们加方法：

| hook | default (no extension) | `DifferentiationInterface` loaded | `Reactant` loaded, `ad = AutoReactant()` |
|---|---|---|---|
| `_apply(ad, pred, x, t, ps, st)` | `LuxCore.apply` | 不变 | 编译前向，按形状缓存 |
| `_ad_jacobian(ad, …)` | 不被调：有限差分 | `DI.jacobian` | 编译的 Enzyme 输入-VJP，每个输出行一次调用 |
| `_ad_jacobian_block(ad, …, idx, w)` | 不被调：有限差分 | 受限映射的 `DI.jacobian` | 编译的输入-VJP，每个自由坐标一次调用 |
| `_ad_vjp_input(ad, …, W)` | 不被调：有限差分 | `DI.pullback` | 编译的输入-VJP |
| `_ad_jvp_input(ad, …, V)` | 不被调：一次方向差分 | `DI.pushforward`；反向后端用方向差分 | 经编译前向的方向差分 |
| `_ad_vjp_params(ad, …, w)` | 指名修复方法的 `ArgumentError` | `DI.pullback` | 编译的 Enzyme 参数-VJP |

所以包自己的依赖清单不变（`LuxCore`、`Random`、`LinearAlgebra`、…）。
ADTypes、DifferentiationInterface 与 Reactant 是**弱依赖**：加载它们的用户得
到扩展，不加载的用户什么也不付出。

## 3. 后端

| `ad =` | status | notes |
|---|---|---|
| `AutoZygote()` | 已测试 | CPU 上通常的 Lux 选择 |
| `AutoForwardDiff()` | 已测试 | 前向模式；$n\times n$ Jacobian 便宜，大网络的参数 VJP 贵 |
| `AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))` | 已测试 | 普通 `AutoEnzyme()` 在 CPU 的 Lux 层上抛 `EnzymeRuntimeActivityError`；需要 runtime activity |
| `AutoMooncake()` | 预期可用 | 与其他一样经 DI；不在测试套件里 |
| `AutoReactant()` | 已测试（CPU），单独套件 | XLA 编译的前向与 Enzyme VJP；同一代码可在 GPU 上跑 |

后端包本身（Zygote、Enzyme、…）由用户加载，与任何 DI 调用一样。

## 4. DifferentiationInterface 扩展

三个细节使其跨后端工作：

- **展平参数。**Lux 参数树是嵌套 `NamedTuple`，不是每个后端都接受它作求导变
  量。它被展平成一个向量并在被求导函数内部重建，用该向量的元素类型，所以
  ForwardDiff 的对偶穿过。重建不改状态（Zygote），偏移在被求导函数之外算
  好并传入。
- **常数而非闭包。**模型、输入、时间与状态作为 `DI.Constant` 进入，这正是
  Enzyme 想要的。
- **展平输出。**模型可能对向量输入返回 $n\times1$ 列（批式 `input` 函数就
  这样）。输出与余切都被 `vec`，所以 VJP 从不见不匹配的形状。没有它
  Zygote 在 LuxLib 的 matmul 规则里失败；Reactant 下同样的不匹配会静默地
  *广播*成 $n\times n$ 乘积，更糟。两者都有回归测试。

## 5. Reactant 扩展

DifferentiationInterface 没有 Reactant 后端，所以 `AutoReactant()` 有自己的
扩展，沿用 `EITDenoiser.jl` 的模式：每个参数形状一次 `Reactant.@compile`，
把编译好的 thunk 存在缓存里，用设备数组调用。

- **前向、参数 VJP、输入 VJP** 是三个编译好的程序。VJP 是被追踪函数内部的
  `Enzyme.gradient`，所以 XLA 看到一个融合的前向+反向图。
- **时间是被追踪的数**（`ConcreteRNumber`），所以 `FieldNodes` 集里的几十个
  噪声水平复用一个编译程序。只有新的*形状*才重编译。
- **宿主数组进、宿主数组出。**求解器是普通的 Julia 循环，每次迭代调网络几
  次。每次调用把参数移到设备、把结果移回。对这里的小模型这代价很小且让每
  个求解器不变；对大模型，正确的下一步是把全部场节点批进一次调用（一个编
  译程序在每个节点求值 $\varepsilon_\theta$），场的结构允许。
- **Jacobian** 是编译输入-VJP 的 $m$ 次调用，每个输出坐标一次。$n = \dim Z$
  小时便宜；编译的 `Enzyme.jacobian` 能让它一次调用。

测试（`test/reactant/runtests.jl`）有自己的环境，因为 Reactant 下载 XLA。它
在几个 $t$ 处把编译前向对照普通 Lux、把两个导数对照有限差分、并把穿过编译
网络的完整 `implicit_infer` + `implicit_pullback` 对照普通版。

## 6. 小模型

这里的扩散模型是**单因子联合空间**上的先验：几个坐标（一个位姿、几个传感
器读数、一个低维隐变量），不是图像。这改变了什么是好架构：

- **容量便宜，调用不便宜。**一次推断迭代在每个场节点求值网络，加
  Jacobian；一次反向传播每节点加一个 VJP。每查询被求值数千次的模型应当
  小。
- **合适的架构。**带正弦时间嵌入的 MLP 是基线、也是被测试的。残差 MLP、
  FiLM 时间条件、因子通道上的小 transformer、无参数闭式
  （`GaussianMixtureEps`）都适配同一接口。`input` 把 $(x, t)$ 适配成模型
  期望的任何东西；包从不往里看。
- **在推断用的噪声水平上训练。**隐式学习器在其 `FieldNodes` 的水平（默认小
  $t$）读场。在 $t \sim U(10^{-3}, 0.2)$ 上训练的去噪器比铺满 $[0,1]$ 的
  更适合它。

`examples/circle_mlp.jl` 是端到端检查。它在单位圆的点上训练一个 **5,122 参
数**的三层 MLP，6,000 步 Adam（笔记本 CPU 约 20 s），然后把它当关系用：

| query | answer | radius |
|---|---|---|
| $x = 0.6$，起点 $y = +0.5$ | $y = +0.780$ | 0.984 |
| $x = 0.6$，起点 $y = -0.5$ | $y = -0.774$ | 0.979 |
| $x = 0$，起点 $y = +0.7$ | $y = +0.991$ | 0.991 |

两个分支都被找到，每次求解都报告 `converged` 与 `stable`。半径比 1 小约
2%，这是场在节点水平的平滑偏置（[[Implicit Diffusion Learners]] §5）。
$(y-0.7)^2/2$ 对被钳 $x$ 与一个隐层权重的伴随导数与有限差分一致到 8 位。
学得的场不是梯度（18k 参数变体的 Jacobian 不对称约 5%），所以伴随用
$J^\top$ 而非 $J$。

## 7. 实现困难

- **Enzyme 在 CPU 的 Lux 上需要 runtime activity**，即便对直接的
  `NamedTuple` 梯度；上文记载而非绕过。
- **Zygote 拒绝改动**，所以参数重建与时间嵌入用广播与切片写（推导式曾产生
  Zygote 处理不了的 `Matrix{Any}`）。
- **未加载 Reactant 的 `ad = AutoReactant()`** 对前向静默用普通 Lux、对导数
  用 DI（随后失败）。结果正确但未编译。
- **能量网络需要二阶导数**（Hessian 与混合导数），DifferentiationInterface
  扩展用 Hessian-向量乘积计算。Zygote（单独或 ForwardDiff 之下）与 Mooncake
  的 forward-over-reverse 给出它们；CPU 上的 Enzyme 不行。Reactant 扩展在
  编译程序内部用嵌套 Enzyme 计算，可行；见 [[energy_network]] §4、§7。
- **`ProxNetwork` 有自己的 `ad` 字段**，仅被 `prox_infer` 的伴随
  （`prox_pullback`）使用：经 DifferentiationInterface 的网络残差输入 VJP
  与 Jacobian，及其参数 VJP（[[proxdm]] §5）。Reactant 未为它接线。

相关：[[predictor]]、[[analytic]]、[[implicit]]、[[proxdm]]、
[[Backpropagation through Implicit Inference]]、[[Parallelism and
Compilation]]、[[Lux as a Parametric Lens]]

Reactant 编译备忘串行化缓存查找与编译。调用在缓存锁之外用返回的可执行物与
当前调用的参数。
