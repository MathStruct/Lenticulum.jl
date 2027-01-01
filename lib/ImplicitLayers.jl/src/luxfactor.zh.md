#implementation

> `LuxFactor`：任何 `AbstractLuxLayer` 都能作为一个因子。**只有一种极性。**这个包装
> 器今天能套住 SciML 生态里的一切，也示范了为什么这还不够。

> 来源：代码：`luxfactor.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Parametric Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Parametric-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

## 1. 它确实能包住任何东西

`DeepEquilibriumNetwork`、`NeuralODE`、`NeuralDSDE`、`Chain`、Boltz 主干——都是
`AbstractLuxLayer`，所以全都满足这个包装器用的唯一接口。包装一个 SciML 模型不
需要 SciML 依赖，因为 `LuxCore` 就是它们都已满足的契约。

`postprocess` 处理唯一的皱褶：其中一些层返回的是解对象而非数组。

```julia
LuxFactor(NeuralODE(net, (0.0,1.0), Tsit5()), :x => :y;
          postprocess = sol -> Array(sol)[:, end])
LuxFactor(DeepEquilibriumNetwork(cell, NewtonRaphson()), :x => :z)
```

## 2. 而它只给你一种极性

`isunidirectional(::LuxFactor) == true`，永远。[[Lux as a Parametric Lens]] 解释了
原因：

> Lux 层*就是*透镜，而因子只有在选定方向之后才*成为*透镜。

层已经选过了。所以 `assemble` 返回带 `TrivialInversion` 的透镜——与 `lens.md`
给先验的是同一种求逆，理由也一样，*没有东西可推断*——而输入通道上的
`factor_message` 抛出，消息里指名 `DEQFactor` 与 `NeuralODEFactor` 作为替代。

包装*确实*买到的东西：图的成员资格、经 `LuxCore` 接口的参数与状态管理、参
与自由能记账、以及在 `FactorGraph` 中一个按通道命名的位置。这不是没有价
值。只是不是双向性。

测试套件在同一个对象上做比较——同一个 `LinearCell` 两种方式包装：

```julia
length(supported_polarities(LuxFactor(CELL, :in => :out))) == 1
length(supported_polarities(DEQFactor(CELL, (x = 2, z = 2)))) == 2
```

同一个网络、同一个参数量、两倍的方向。这对数字就是本包目的的最短陈述。

## 3. 实现困难

### 3.1 零能量是兼容的默认；终点计分是选入的

默认包装器把损失委托给其他因子并报告零能量。
`LuxFactor(layer, :x=>:y; dims=(nin,nout), residual=true)` 则给出逐点向量能量
$y-\mathrm{layer}_\theta(x)$，以其范数平方之半标量化。其自由能用同一标量能量
给进入的终点点计分，点信念熵为零。要求显式的输出维度。这样的图节点需要
absorbing/双向边来读取终点信念。

这个选入保留既有的下游损失图，同时允许固定消息的参数学习。零能量下图的
参数偏导数为零：经推断调度训练下游损失是另一个未实现的操作。用户可以在
`parameter_gradient` 内直接对 `apply_layer` 求导。被包装求解器的后端兼容性是被
包装层的责任。`test/parameter_ad.jl` 在一个标量 Lux 参数上检查了 ForwardDiff
与 Zygote。

### 3.2 `dims` 可选且不检查

`LenticulumCore.Channel` 的空间接受 `nothing`，所以 `LuxFactor` 把两个维度都默
认为 `nothing`，从不验证它放行的形状。于是 `validate(g)` 会接受一个把 4-向量
接进期望 10 维的层的图，错误出现在用户的模型内部。

### 3.3 `postprocess` 只在输出上运行

没有 `preprocess`。想要 `NamedTuple` 或元组输入的层得由调用方在到达因子之前
适配。不对称，而原因只是输出这边的情形（SciML 解对象）才是实际出现的。

相关：[[deq]]、[[neuralode]]、[[DEQ as a Relation]]、[[Lux as a Parametric Lens]]、
[[The Equilibrium Family]]

## 博弈量与公共检查器（2026-10-26）

默认下，条件点博弈在 `ScalarEnergySpace` 中有 `free_energy = 0` 与
`entropy = 0`，恰如 `energy` 与 `local_free_energy`：包装器把损失记账委托给
其他因子。`test/conformance.jl` 以其唯一极性跑共享的默认透镜路径，用独立映射
`y = 2x`，并检查选项 1 的博弈/图一致性。标量参数测试层提供自己的 LuxCore 参数
计数；LuxCore 的默认参数计数期望数组参数。

博弈观测 `y` 必须是 Dirac 输入信念；其他观测抛出 `ArgumentError`。不从层 API
推断任何分布式求逆熵。

计分博弈的两个端点是命名的：前向计分博弈中 `π` 提供输入、`y` 提供输出，每个
错误指名失败的那个参数——带有效 Dirac `y` 的非 Dirac `π` 是关于 `π` 的错误，
非 Dirac `y` 是关于 `y` 的错误（IL-L1-lux-message；此前这两个错误用两个不同的
词描述同一个 Dirac 要求而不说哪一侧失败）。
