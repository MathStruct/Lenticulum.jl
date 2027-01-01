#implementation

> 因子与梯度耦合的类型层级；四种内建耦合都有受支持的实现，带显式的领域限制（LP-011）。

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

第一个族逐一镜像 `LuxCore` 的名字——`AbstractLuxContainerLayer{layers}` 与
`AbstractLuxWrapperLayer{layer}` 变成 `...ContainerFactor{factors}` 与
`...WrapperFactor{factor}`，用同一个把 `{names}` 放进类型参数的技巧从
字段名推导参数树。

## 为什么因子不是 `AbstractLuxLayer` 的子类型

诱人，但是错的。`LuxCore.apply(layer, x, ps, st)` 预设了
方向：`x` 进，`y` 出。因子在选定 [[Channels and Polarity|极性]]之前没有方向，而提供一个静默选定方向的
`apply` 是个陷阱。子类型化还会继承 `outputsize`，它对关系毫无
意义。

我们改为**扩展函数**（`initialparameters`、`initialstates`、
`parameterlength`、`statelength`）而不子类型化那个抽象类型。这样
既得到互操作——因子可以包含 Lux 层，setup 统一工作——又不继承
方向性假设。这是最可能日后被质疑的一个设计决定，所以值得说明
理由：*参数接口是无方向的、值得共享；应用接口是有方向的、绝不能
共享。*

## `AbstractGradientCoupling`——论文的"语义函子"，做成类型

[定义 29](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#parameterized-statistical-games-and-their-gradients) 按块对角组合梯度，论文明确说结果
只是松弛的，且"这可以由实现以机械的方式记账"。其结尾段落
进而预言" Laplace 方法、delta 规则以及各种采样方案——将对应
不同的**语义函子**"。

`DiagonalCoupling` / `PathwiseCoupling` / `ScoreFunctionCoupling` / `ExactCoupling`
按边界选择导数规则；受支持的领域见 [[gradient_couplings]]。

历史状态，2026-10-26（被下文的实现取代）：一个共享的构造时守卫在
`ComposedFactor`、`connect!` 与 `Edge` 中只接受 `DiagonalCoupling()`；
其他值抛出 `ArgumentError` 并指明 LP-011 与 L-SPEC-002。类型与字段为将来的
梯度实现保留。接受默认保持既有行为；它不插入 AD 的停止梯度。LenticulumCore 与 Mycelium 的
`LP-011` 测试集检查三个非默认内建族（含得分函数的基线）、一个自定义子类型、
构造器旁路与默认构造。没有消息传递分派的变化。

## 实现中的困难

### 1. 信念是最难的抽象，且被有意欠规格化

`AbstractBelief` 在这里除 `isexact` 外没有接口。它最终应支持
类似 `logdensity`、`sample`、`mean`、`marginal`、`project(family)` 的
东西——但正确的集合取决于三个体制（[[Implicit Learners]]）中哪一个在
起作用，过早选择会把表示烤死。LuxCore 的先例有启发：它
完全没有数组接口，反而因此更好。

唯一做出的承诺：`DiracBelief`、`SampleBelief`、`TrivialBelief` 存在，让
下游代码有可分派的东西，让重要的退化情形——被钳制的通道、
粒子集、单位空间——从第一天起就有名字。

### 2. `isexact` 默认为 `false`，是有意的

沉默不应暗示精确。一个忘记声明自己的近似推前否则会被任何
未来的诊断当作真值。默认 `false` 让失败模式变成"我们报告了
比实际更多的近似"，这是安全的方向。

### 3. `supports_polarity` 默认为 `false`

同样的理由反过来：因子在自己声明之前不支持任何极性。否则——
默认 `true`——图会编译通过，然后在消息传递时刻在离原因很远的地方
失败。

相关：[[LenticulumCore]]、[[channels]]、[[statistical_game]]

## LP-011 实现（2026-10-27）

四种内建梯度耦合都被接受；未知子类型仍抛出异常。
图参数梯度按边界分派，对非对角边有显式的有限重放。
上文所述的旧选项 2 守卫已成历史。

证据：`lib/MyceliumLearning.jl/test/gradient_couplings.jl` 与
`test/gradient_couplings.jl`。API、混合 Jacobian、代价与不受支持的组合
在 [[gradient_couplings]] 与 [[L-SPEC-002 Stop Gradient]] 中规定。

## 设备数组（Q7）

适配一个得分函数耦合经 Adapt 适配其基线。自定义可调用对象在
拥有数值存储时可以实现自己的适配。
