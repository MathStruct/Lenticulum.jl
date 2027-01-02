#implementation

> 因子与梯度耦合的类型层级；四种内建耦合都有受支持的实现，带显式的定义域限制（LP-011）。

> 来源：代码：`abstract_types.jl`
>
> 理论（CT-ML wiki）：[Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens) · [Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Functor)

实现：[[Open Models and Latent Channels]]（定义 1）、[[Inversions and Bayesian Lenses]]（定义 9）、
[[Factors are Parameterized Statistical Games]]（定义 20）、[[Factors are Parameterized Statistical Games]]（定义 27）与
[Composition of Gradients](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#parameterized-statistical-games-and-their-gradients)（定义 29）的类型层级。

## 三个族

```
AbstractLenticulumFactor                      ← 参数化统计博弈（定义 27）
├─ AbstractLenticulumContainerFactor{factors} ← ps/st 嵌套在字段名之下
└─ AbstractLenticulumWrapperFactor{factor}    ← ps/st 原样穿传

AbstractOpenModel        ← 定义 1:  c : X ⇝ ⟦c⟧ × Y
AbstractBelief           ← 𝒫X 的一个元素
AbstractInversion        ← 定义 9:  c' : 𝒫X → {Y ⇝ X × ⟦c⟧}
AbstractBayesianLens     ← 定义 9:  对 (c, c')

AbstractEnergySpace      ← E_c        （我们的，非论文的）
AbstractScalarisation    ← σ : E → ℝ  （我们的）

AbstractGradientCoupling ← 定义 29 的松弛，做成逐边选择
```

第一个族的命名逐一对应 `LuxCore`——`AbstractLuxContainerLayer{layers}` 与
`AbstractLuxWrapperLayer{layer}` 变成 `...ContainerFactor{factors}` 与
`...WrapperFactor{factor}`，并用相同的技巧把 `{names}` 放进类型参数，从字段名推导参数树。

## 为什么因子不是 `AbstractLuxLayer` 的子类型

这样做很诱人，但这是错误的。`LuxCore.apply(layer, x, ps, st)` 预设了方向：`x` 进，`y` 出。因子在选定 [[Channels and Polarity|极性]]之前没有方向，而提供一个静默选定方向的
`apply` 是个陷阱。子类型化还会继承 `outputsize`，它对关系毫无意义。

我们改为**扩展函数**（`initialparameters`、`initialstates`、
`parameterlength`、`statelength`），而不子类型化那个抽象类型。这样既得到互操作——因子可以包含 Lux 层，初始化流程统一可用——又不继承方向性假设。这是最可能日后被质疑的一个设计决定，所以值得说明理由：*参数接口无方向，值得共享；应用接口有方向，绝不能共享。*

## `AbstractGradientCoupling`——将论文的"语义函子"实现为类型

[定义 29](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#parameterized-statistical-games-and-their-gradients) 以块对角方式组合梯度，论文明确说结果只是松弛的，且"这可以通过实现的机制来解释"。结尾段落还预测"Laplace 方法、delta 规则以及各种采样方案——将对应不同的**语义函子**"。

`DiagonalCoupling` / `PathwiseCoupling` / `ScoreFunctionCoupling` / `ExactCoupling`
按边界选择导数规则；受支持的定义域见 [[gradient_couplings]]。

历史状态，2026-10-26（被下文的实现取代）：一个共享的构造时守卫在
`ComposedFactor`、`connect!` 与 `Edge` 中只接受 `DiagonalCoupling()`；其他值抛出 `ArgumentError` 并指明 LP-011 与 L-SPEC-002。类型与字段为将来的梯度实现保留。接受默认值会保持现有行为，也不会插入 AD 停止梯度。LenticulumCore 与 Mycelium 的
`LP-011` 测试集检查三个非默认内建族（含得分函数的基线）、一个自定义子类型、绕过构造器的调用与默认构造。消息传递分派没有变化。

## 实现中的困难

### 1. 信念是最难的抽象，而且有意没有完全指定

`AbstractBelief` 在这里除 `isexact` 外没有接口。它最终应支持类似 `logdensity`、`sample`、`mean`、`marginal`、`project(family)` 的操作——但正确的集合取决于三种情形（[[Implicit Learners]]）中哪一种适用，过早选择会固化一种表示。LuxCore 的先例值得借鉴：它完全没有数组接口，反而因此设计更好。

唯一明确的约定是：`DiracBelief`、`SampleBelief`、`TrivialBelief` 的存在让下游代码有所分派，也让重要的退化情形——被钳制的通道、粒子集、单位空间——从一开始就能命名。

### 2. `isexact` 默认为 `false`，是有意的

不声明不应被视为精确。否则，任何未来的诊断都会把未声明自身近似性的近似推前当作真值。默认 `false` 使失败模式变成"我们报告的近似比实际更多"，这是安全的方向。

### 3. `supports_polarity` 默认为 `false`

同理，只是方向相反：因子在明确声明之前不支持任何极性。若改为默认 `true`，图可能编译通过，随后却在消息传递时失败，而且错误位置远离真正原因。

相关：[[LenticulumCore]]、[[channels]]、[[statistical_game]]

## LP-011 实现（2026-10-27）

四种内建梯度耦合都被接受；未知子类型仍抛出异常。图参数梯度按边界分派，非对角边则显式进行有限重放。上文所述的旧选项 2 守卫仅具有历史意义。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、代价与不受支持的组合在 [[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。

## 设备数组（Q7）

适配得分函数耦合时，会通过 Adapt 适配其基线。若自定义可调用对象自己管理数值存储，就可以实现各自的适配。
