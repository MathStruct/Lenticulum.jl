#implementation

> 统计博弈的组合子与参数容器；梯度注解受守卫保护，待 L-SPEC-002。

> 来源：代码：`statistical_game.jl`
>
> 理论（CT-ML wiki）：[Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Para Construction](https://mathstruct.org/CategoryTheory-ML-Wiki/Para-Construction) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

实现：[[Factors are Parameterized Statistical Games]]（定义 20）、[Composition of Statistical Games](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22)（定义 22、
25）、[[Factors are Parameterized Statistical Games]]（定义 27、28）——即因子接口本身。

`free_energy` 与 `entropy` 也是具体组装透镜的扩展点。
`scalar_free_energy` 在其族提供博弈
与标量化时接受因子或透镜；没有通用的透镜博弈。在 ImplicitLayers 中，因子博弈
给传入的 Dirac 点评分，透镜博弈给其求逆的点加先验
锚评分。该透镜层是定义 20 在求逆之下的期望；见 [[point_game]]。
任意点用 `energy`/`scalar_energy`（L-ADR-0003）评分，而不是
`free_energy` 上的关键字。

## 组合律，并排

|  | AutoBayes 定义 22 | 这里 |
|---|---|---|
| 能量 | $l^{dc} = l^c + l^d$ | `compose_energy` → 一对 `GradedEnergy` |
| 熵 | $H^{dc} = \mathbb{E}_{(y,b)\sim d'_{c_*\pi}(z)}[H^c] + H^d(c_*\pi,z)$ | `compose_entropy`，同形状，进一个加数 |
| 损失 | 定理 23：$F^{dc} = \mathbb{E}[F^c] + F^d$ | `compose_free_energy`，同 |
| 亏差 | — | `chain_rule_defect` = Jensen 间隙 |

论文的能量 `+` 变成了直和。其余形状不变。
应用 `GradedScalarisation` 在 $\\sigma$ 线性时精确恢复论文，
凸时相差 `chain_rule_defect`。见 [[Scalar and Multivariate Energy]]。

## 两个形容词，即定义 22 的全部内容

`compose_entropy(Hc_samples, Hd)` 取 $(y,b)$ 处的 $\\mathbf{H}^c(\pi, y)$ 样本，
$(y,b)$ 抽自**下游**的求逆、先验是**推前**的。弄错任何一个
形容词，你就得到一个貌似合理却不是自由能的数字。docstring
这么说了；函数内部无法检查它，因为收到的是已抽好的
样本。**正确性的负担在调用者**——也就是尚不存在的图遍历器。现在
点名，免得日后才发现。

## `ComposedFactor` 是一个 `ContainerFactor`

```julia
struct ComposedFactor{A,B,C} <: AbstractLenticulumContainerFactor{(:first, :second)}
```

于是 `initialparameters` 产生 `(; first = ..., second = ...)`——定义 28 的积
$\\Phi \times \\Theta$，实现为 Lux 给 `Chain` 用的同一种 `NamedTuple`
结构。这不是值得隐藏的巧合；它是两个库都在做
`Para` 的最清晰证据。

## 继承 LuxCore 接口

`for op in (:initialparameters, :initialstates)` 循环为三个
因子抽象类型扩展 `LuxCore.$op`，镜像 LuxCore 自己的定义。有意**不**
子类型化 `AbstractLuxLayer`——见 [[abstract_types]] §"为什么因子不是子类型"。

## 实现中的困难

### 1. 通用接口不实现复合求值

通用的博弈/透镜接口是具体因子族的扩展点。
core 提供领域检查的回退；Lenticulum 把高斯对实现为
塌缩的端点博弈。Mycelium 计算图 Bethe 自由能与显式
耦合重放。一般的非高斯组合仍需要推前律与
求逆规则；仅有参数/状态容器无法提供。

### 2. `compose_entropy` 与 `compose_free_energy` 收取普通样本集合

它们以 `reduce(+, samples) * (1/length(samples))` 平均，假定无权的
Monte Carlo 估计。带权粒子集、求积规则、或共轭情形的解析
期望都需要别的东西。签名最终应取信念加
泛函，而非取值向量——但那需要 [[open_model]] §4 所说仍属开放
问题的信念接口。过渡：当前签名对基于采样的求逆够用，对其余是错的。

### 3. `TensorFactor` 没有实现能量/熵律

定义 25 说两半跨被加项相加。`TensorFactor` 目前只推导
`energyspace` 与 `scalarisation`；没有 `compose_tensor_energy`。直截了当，
但缺失——且它继承 [[lens]] §3 的平均场松弛，所以在决定如何报告它之前不应添加。

### 4. `chain_rule_defect` 度量一条边而非一条路径

`chain_rule_defect(σ, Fc_samples)` 给出单次组合的 Jensen 间隙。对
$n$ 个因子的链，总差值是逐边间隙之和，每个取在不同的
下游后验下——它**不**叠合成一个方差。任何"总松弛"诊断必须在
遍历中逐边累积，而不是在最后算一次。目前没有
遍历器，所以这是给未来写它的人的笔记。

### 5. `setup` 定义在这里而非重导出

`LuxCore.setup` 原样可用，但为 `AbstractLenticulumFactor` 定义
`LenticulumCore.setup` 让因子接口自足，用户设置因子不需要
`using LuxCore`。代价是一个不遮蔽任何东西却重复了某个东西
的名字。若 `Lenticulum.jl` 最终重导出 LuxCore，再考虑。

### 6. 历史梯度守卫（2026-10-26；已被下文取代）

`ComposedFactor` 保留其 `coupling` 字段供计划中的设计，但只接受
`DiagonalCoupling()`。关键字、位置与显式参数化构造器对其他
值抛出 `ArgumentError`。内构造器关掉直接构造的旁路；推断的外构造器
也在选类型参数之前检查，所以像 `nothing` 这样的非法值产生同样的
错误。检查只在构造时。`../test/runtests.jl` 的 `LP-011 composition coupling
guard` 测试集覆盖这些路径、全部三个非默认内建耦合族、基线、一个
自定义子类型与默认。这实现 [[LP-011 Gradient couplings and isfrozen are declared but unused]] 的选项 2；选项 1，即梯度语义，仍归 [[L-SPEC-002 Stop Gradient]]。

`isfrozen` 仍默认为假。Mycelium 在 `build` 与 `validate` 中拒绝真，包括不可
学习的因子：`islearnable == false` 只把节点排除出优化器列表，不保证冻结
输入余切语义。此处不添加反向行为，默认的耦合注解不插入 AD 停止。

相关：[[Factors are Parameterized Statistical Games]]、[Composition of Statistical Games](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22)、[Composition of Gradients](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#parameterized-statistical-games-and-their-gradients)、[[energy]]、[[LenticulumCore]]

## 容器一致性的范围（2026-10-26）

`ComposedFactor` 与 `TensorFactor` 仍提供参数/状态树与能量空间，
不是接好线的统计博弈：两者都未实现 `channels`、组装、逐点能量、
博弈自由能或熵。其默认极性枚举为空。因此公共
因子检查器不适用；把它们当作汇会掩盖缺失的
接线。`test/runtests.jl` 的 "Container conformance scope (LP-008/009)" 检查这些缺失。组合需要推前先验与下游
求逆律；张量在其分量律可求值之前需要联合
信念/输入约定。此处不添加任意期望或平均场近似。原先的
LP-011 守卫后被下文的实现取代。

## 界与精确的容器博弈（2026-10-27，LP-009）

本节取代"全部容器博弈律缺席"的较早说法。
`FreeEnergyUpperBound(value)` 承载解析求值的标量变分界；
`FreeEnergyBoundEstimate(value,standard_error,nsamples)` 承载界的
期望的采样估计。两者都不是数字，也不被普通标量化 API 接受。
它们把 `free_energy` 与 `entropy` 留作新受支持域中的精确博弈接口。
生产者必须定义归一化模型、变分律与参考测度；
[[bound]] 提供有限 VP 链实例。估计可以落在负对数
证据之下，所以只标明不等方向的包装是不够的。

TensorFactor 现在实现精确的独立**乘积博弈**：`π` 与 `y` 是以
`parts` 为键的 NamedTuple，每个描述该分量的通道。结果保留
分支分级与分量状态更新。精确乘积 trait 默认为假；
Lenticulum 对其线性高斯因子与受支持的成对组合启用。相关
联合信念与未声明的分量抛出异常。张量图的接线与
求逆仍缺席，因此不声称接线好的公共检查器。

Lenticulum 为一对 GaussianFactor 实现 ComposedFactor：积分掉
共享通道并委托给精确的塌缩高斯条件。其能量
空间是塌缩高斯的分级，而非通用
容器的路径 `(first,second)` 分级。[[composition]] 记录该区别、限制与
`test/game_composition.jl` 中的闭式/公共一致性测试。一般的组合仍以
精确推前的理由抛出异常。取值层面的 `compose_*` 采样组合子不变。

## LP-011 实现（2026-10-27）

`isfrozen=true` 固定全部参数，同时保留对输入的导数。
`islearnable=false` 识别内在不可训练的因子；图局部子集
冻结用 `factor!(...; freeze)`。复合梯度求值按耦合分派，
族没有已实现规则时抛出异常。`straight_through` 有可选的
ForwardDiff 与 ChainRules 扩展。上面的旧选项 2 一节已成历史。
`free_energy_gradient(f::ComposedFactor, ...)` 在求微分之前用 `_check_factor_ad`
与它的那部分状态（`(first = ..., second = ...)`；不拆分时用整个
状态）检查每个成员（LP-114, LC-L4；之前它跳过该钩子）。它不运行复合自身的
双参数规则：那条规则关乎把复合嵌进图梯度（Lenticulum 的塌缩高斯对在那里
拒绝 score 耦合，并把此入口点名
为该用的那个）。图梯度调用的三参数
`_check_factor_ad(ad, f::ComposedFactor, st)` 运行复合的
规则，然后各成员的。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、代价与不受支持的组合
在 [[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。

## 设备数组（Q7）

Adapt 遍历复合因子的两半与张量因子的每个分量。独立
乘积博弈经分量方法使用分量后端。线性高斯
乘积夹具由 Lenticulum 的设备矩阵练习。
