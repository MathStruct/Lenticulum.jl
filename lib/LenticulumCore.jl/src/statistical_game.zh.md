#implementation

> 统计博弈的组合子与参数容器；梯度注解有守卫保护，等待 L-SPEC-002。

> 来源：代码：`statistical_game.jl`
>
> 理论（CT-ML wiki）：[Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Para Construction](https://mathstruct.org/CategoryTheory-ML-Wiki/Para-Construction) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens)

实现：[[Factors are Parameterized Statistical Games]]（定义 20）、[Composition of Statistical Games](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22)（定义 22、
25）、[[Factors are Parameterized Statistical Games]]（定义 27、28）——即因子接口本身。

`free_energy` 与 `entropy` 也是具体组装透镜的扩展点。
`scalar_free_energy` 在其族提供博弈与标量化时接受因子或透镜；没有通用的透镜博弈。在 ImplicitLayers 中，因子博弈对传入的 Dirac 点评分，透镜博弈则对其求逆得到的点和先验锚评分。该透镜层是定义 20 在求逆之下的期望；见 [[point_game]]。对任意点应使用 `energy`/`scalar_energy`（L-ADR-0003）评分，而不是
`free_energy` 上的关键字。

## 组合律，并排

|  | AutoBayes 定义 22 | 这里 |
|---|---|---|
| 能量 | $l^{dc} = l^c + l^d$ | `compose_energy` → 一对 `GradedEnergy` |
| 熵 | $H^{dc} = \mathbb{E}_{(y,b)\sim d'_{c_*\pi}(z)}[H^c] + H^d(c_*\pi,z)$ | `compose_entropy`，形状相同，作为一个加数 |
| 损失 | 定理 23：$F^{dc} = \mathbb{E}[F^c] + F^d$ | `compose_free_energy`，同 |
| 缺陷 | — | `chain_rule_defect` = Jensen 间隙 |

论文的能量 `+` 变成了直和。其余方面的形状不变。应用 `GradedScalarisation` 可在 $\sigma$ 线性时精确恢复论文，在凸时相差 `chain_rule_defect`。见 [[Scalar and Multivariate Energy]]。

## 两个形容词，即定义 22 的全部内容

`compose_entropy(Hc_samples, Hd)` 抽取 $\mathbf{H}^c(\pi, y)$ 在 $(y,b)$ 处的样本，样本来自**下游**的求逆，先验则是**推前**的。若弄错其中任何一个限定，就会得到一个貌似合理却不是自由能的数字。文档字符串
中已经说明；函数内部无法检查它，因为收到的是已抽好的样本。**正确性由调用者负责**——也就是尚不存在的图遍历器。现在明确指出，以免日后才发现。

## `ComposedFactor` 是一个 `ContainerFactor`

```julia
struct ComposedFactor{A,B,C} <: AbstractLenticulumContainerFactor{(:first, :second)}
```

于是 `initialparameters` 产生 `(; first = ..., second = ...)`——定义 28 的积
$\Phi \times \Theta$，实现为与 Lux 给 `Chain` 使用的完全相同的 `NamedTuple`
结构。这并非可以掩盖的巧合；这是两个库都在使用
`Para` 的最清晰证据。

## 继承 LuxCore 接口

`for op in (:initialparameters, :initialstates)` 循环为三个因子抽象类型扩展 `LuxCore.$op`，模仿 LuxCore 自己的定义。但有意**不**
继承 `AbstractLuxLayer`——见 [[abstract_types]] §"为什么因子不是子类型"。

## 实现中的困难

### 1. 通用接口不实现复合求值

通用的博弈/透镜接口是具体因子族的扩展点。
核心提供领域检查的回退；Lenticulum 把高斯对实现为塌缩的端点博弈。Mycelium 计算图 Bethe 自由能与显式耦合重放。一般的非高斯组合仍需要推前律与求逆规则；仅靠参数/状态容器无法提供它们。

### 2. `compose_entropy` 与 `compose_free_energy` 收取普通样本集合

它们以 `reduce(+, samples) * (1/length(samples))` 平均，这里假定是无权的
Monte Carlo 估计。带权粒子集、求积规则，或共轭情形下的解析期望，都需要其他方式。签名最终应接受信念加泛函，而不是取值向量——但这需要 [[open_model]] §4 所述仍未解决的信念接口。过渡期间：当前签名对基于采样的求逆足够，对其他情形则是错误的。

### 3. `TensorFactor` 没有实现能量/熵律

定义 25 说两半在各被加项上相加。`TensorFactor` 目前只导出
`energyspace` 与 `scalarisation`；没有 `compose_tensor_energy`。本应直接实现，但目前缺失——且它继承 [[lens]] §3 的平均场宽松性，因此在决定如何报告这种宽松性之前，不应添加该律。

### 4. `chain_rule_defect` 度量一条边而非一条路径

`chain_rule_defect(σ, Fc_samples)` 给出单次组合的 Jensen 间隙。对
$n$ 个因子的链，总差值是逐边间隙之和，每个取在不同的下游后验下——它**不**会像望远镜求和那样合并成一个方差。任何“总宽松性”诊断必须在遍历中逐边累积，而不是在最后算一次。目前没有遍历器，因此这里只记录给未来实现它的人。

### 5. `setup` 定义在这里而非重导出

`LuxCore.setup` 原样可用，但为 `AbstractLenticulumFactor` 定义
`LenticulumCore.setup` 可使因子接口自包含，用户设置因子时无需
`using LuxCore`。代价是这个名字不遮蔽任何既有名称，却重复了另一个名称。如果 `Lenticulum.jl` 最终还是重导出 LuxCore，则再重新考虑。

### 6. 历史梯度守卫（2026-10-26；已被下文取代）

`ComposedFactor` 保留其 `coupling` 字段供计划中的设计使用，但只接受
`DiagonalCoupling()`。关键字、位置与显式参数化构造器在遇到其他值时抛出 `ArgumentError`。内构造器堵上直接构造的旁路；推断出的外构造器也会在选择类型参数之前检查，因此像 `nothing` 这样的非法值会产生同样的错误。检查只在构造时。`../test/runtests.jl` 的 `LP-011 composition coupling guard` 测试集覆盖这些路径、全部三个非默认内建耦合族、基线、一个自定义子类型和默认情形。这实现了 [[LP-011 Gradient couplings and isfrozen are declared but unused]] 的选项 2；选项 1（梯度语义）仍由 [[L-SPEC-002 Stop Gradient]] 负责。

`isfrozen` 仍默认为假。Mycelium 在 `build` 与 `validate` 中拒绝取真值，包括不可学习的因子：`islearnable == false` 只会把节点排除在优化器列表之外，并不保证输入余切的冻结语义。此处不添加反向行为，默认的耦合注解也不插入 AD 停止。

相关：[[Factors are Parameterized Statistical Games]]、[Composition of Statistical Games](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22)、[Composition of Gradients](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#parameterized-statistical-games-and-their-gradients)、[[energy]]、[[LenticulumCore]]

## 容器一致性的范围（2026-10-26）

`ComposedFactor` 与 `TensorFactor` 仍提供参数/状态树与能量空间，而不是接线好的统计博弈：两者都未实现 `channels`、组装、逐点能量、博弈自由能或熵。其默认极性枚举为空。因此公共因子检查器不适用；把它们当作汇点会掩盖缺失的接线。`test/runtests.jl` 的 "Container conformance scope (LP-008/009)" 检查这些未实现项。组合需要推前先验与下游求逆律；张量则需要联合信念/输入约定，才能求值其分量律。此处不添加任意期望或平均场近似。原先的
LP-011 守卫后来已被下文的实现取代。

## 界与精确的容器博弈（2026-10-27，LP-009）

本节取代"全部容器博弈律缺席"的较早说法。
`FreeEnergyUpperBound(value)` 表示解析求值的标量变分界；
`FreeEnergyBoundEstimate(value,standard_error,nsamples)` 表示对界的期望的采样估计。两者都不是数字，也不会被普通标量化 API 接受。它们使 `free_energy` 和 `entropy` 在新受支持的域中仍是精确博弈接口。生产者必须定义归一化模型、变分律与参考测度；
[[bound]] 提供有限 VP 链实例。估计可能低于负对数证据，因此，只标明不等式方向的包装并不够。

TensorFactor 现在实现精确的独立**乘积博弈**：`π` 与 `y` 是以
`parts` 为键的 NamedTuple，每个都描述相应分量的通道。结果保留分支分级与分量状态更新。精确乘积 trait 默认为假；
Lenticulum 为其线性高斯因子和受支持的成对组合启用该 trait。相关的联合信念和未声明的分量会抛出异常。张量图的接线与求逆仍缺席，因此不声称接线好的公共检查器适用于它们。

Lenticulum 为一对 GaussianFactor 实现 ComposedFactor：积分掉共享通道并委托给精确的塌缩高斯条件。其能量空间是塌缩高斯的分级，而非通用容器的路径 `(first,second)` 分级。[[composition]] 记录该区别、限制，以及
`test/game_composition.jl` 中的闭式/公共一致性测试。一般的组合仍以精确推前的理由抛出异常。取值层面的 `compose_*` 采样组合子不变。

## LP-011 实现（2026-10-27）

`isfrozen=true` 固定全部参数，同时保留对输入的导数。
`islearnable=false` 用于标识内在不可训练的因子；图局部子集的冻结使用 `factor!(...; freeze)`。复合梯度求值按耦合分派，当族没有已实现的规则时抛出异常。`straight_through` 有可选的
ForwardDiff 与 ChainRules 扩展。上面的旧选项 2 一节仅作历史记录。
`free_energy_gradient(f::ComposedFactor, ...)` 在求微分之前，使用 `_check_factor_ad`
和每个成员对应的那部分状态（`(first = ..., second = ...)`；不拆分时用整个状态）检查每个成员（LP-114，LC-L4；之前它跳过该钩子）。它不运行复合自身的双参数规则：那条规则关乎把复合嵌进图梯度（Lenticulum 的塌缩高斯对在那里拒绝评分耦合，并指出应使用此入口点）。图梯度调用的三参数
`_check_factor_ad(ad, f::ComposedFactor, st)` 先运行复合的规则，再运行各成员的规则。

证据见：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、代价与不受支持的组合在 [[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。

## 设备数组（Q7）

Adapt 遍历复合因子的两半与张量因子的每个分量。独立乘积博弈经分量方法使用分量后端。线性高斯乘积测试用例由 Lenticulum 的设备矩阵执行。
