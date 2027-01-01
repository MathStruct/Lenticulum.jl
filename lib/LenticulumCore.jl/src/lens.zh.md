#implementation

> 来源：代码：`lens.jl`
>
> 理论（CT-ML wiki）：[Dagger Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Dagger-Category) · [Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Reverse Derivative Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Reverse-Derivative-Category) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens) · [Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Functor) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)

实现：[[Inversions and Bayesian Lenses]]（定义 9、10），[Composition of Bayesian Lenses](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens#the-chain-rule-bayesian-inversion-is-functorial)（定义 12、15）。

## 一个比较讲清思想

$$\text{autodiff:}\quad (g \circ f)^*(a, \bar c) = f^*\bigl(a,\ g^*(f(a), \bar c)\bigr)$$
$$\text{Bayes:}\quad\ \ (d \circ\!\!\!\bullet\; c)'_\pi = c'_\pi \circ\!\!\!\bullet\; d'_{c_*\pi}$$

**先验就是线性化点。**`put` 需要缓存的前向值；`invert`
需要它被条件化的先验。`BayesianLens(model, inversion)` 就是这一对。

## 求逆动物园

| 类型 | 实现 | 族 |
|---|---|---|
| `ExactInversion` | Bayes 定律 | 共轭 |
| `AmortisedInversion(net)` | 一个 Lux 层 | VAE 编码器 |
| `SolverInversion(solver)` | 求根 | 代数、DEQ、NeuralODE |
| `ProximalInversion(prox)` | 去噪步 | RED-Diff、ProxDM |
| `TrivialInversion` | 无可推断 | 先验、被钳制的通道 |

五个都住在同一个槽里。这正是[定义 9](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens)的要点：$c'$ 是
*任意*正确类型的函数，其质量由自由能度量，而非由类型
强制。三个带求解器味道的正是 [[Implicit Learners]] 的三
个族。

## 实现中的困难

### 1. 一个因子有两个独立参数化的两半

`AmortisedInversion` 持有一个有自己 `ps` 的 Lux 层。前向模型
也是。这就是因子不能是 `AbstractLuxLayer` 的结构性原因：Lux 层有一个
方向、一棵参数树；Bayesian 透镜有两个方向且（常常）两棵树。

实践后果：一个因子的参数树自然是
`(; model = ..., inversion = ...)`，而两半可能想要**不同的优化器**——
VAE 里编码器与解码器通常一起训练，但在 wake-sleep 或生成模型固定
的摊销推断里不是。接口不得假定单一的 `ps`。

### 2. `invert` 必须返回 $X \times \llbracket c \rrbracket$，而不只是 $X$

容易弄错，且静默失败：丢掉隐变量部分会给出*类型*正确
却破坏链式法则的信念，因为上游的下一个因子消费的恰是那个
隐变量。写在 `invert` 的 docstring 里；一旦有具体的求逆就需要
一个测试。

### 3. `TensorLens` 有损，且没有办法绕过

[评注 16](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens#parallel-composition-is-lax)：求逆的并行组合只能
给每个分支喂联合先验的**边缘**，所以 $(c \otimes d)^\dagger \neq c^\dagger \otimes d^\dagger$，
复合物是平均场的。缺口是分支之间的互信息
（[评注 26](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22)）。

这不是要修的缺陷。它是"平均场 VI 是错的，且错这么多"的形式内容。
诚实的选择是 (a) 接受它并报告缺口，或 (b) 拒绝跨相关分支
分解、保留联合求逆。两种都应在图层面可用。目前
`TensorLens` 只是持有各部分并在 docstring 中警告；缺口没有被
计算。

### 4. 精确求逆只是*几乎必然*良定义

论文脚注 3：求逆可以不是全支集的，且只到几乎必然（a.s.）相等为
止有定义，所以 $(-)^\dagger$ 只是 a.s. 的伪函子。数值上这就是
"在零测集上条件化"——Bayes 定律里分母为零。`ExactInversion` 在
做任何事之前需要支集检查与一个策略（抛出？返回 `TrivialBelief`？用地板
加宽？）。未解决。

### 5. `compose` 的参数顺序

`compose(c, d)` 构造 $d \diamond c$——参数跟随**接线**（先 `c` 后
`d`），而数学记号是从右往左写的。这会困扰任何一边读论文
一边看代码的人，所以 docstring 明确说明。反过来匹配
记号会困扰其余所有人。

相关：[[Inversions and Bayesian Lenses]]、[Composition of Bayesian Lenses](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens#the-chain-rule-bayesian-inversion-is-functorial)、[[Implicit Learners]]、[[open_model]]

## `likelihood_message` 的默认是选择加入的（2026-11-04，LP-023）

`likelihood_message` 曾对每个透镜默认到 `invert`，这只在 `invert`
不乘入腔时是对的。现在它只对声明
`invert_is_extrinsic(lens) = true` 的透镜这样做：这里的
`BayesianLens{<:Any,TrivialInversion}`，以及 ImplicitLayers 中的
DEQ 与 neural-ODE 透镜（它们只用 `π` 作热启动）。任何其他没有
`likelihood_message` 的透镜抛出异常，消息点名两条出路。依赖该默认的
每个透镜都是这几类之一，所以没有结果改变。测试：LenticulumCore 的
`test/runtests.jl`。

## 设备数组（Q7）

Adapt 遍历开放模型、求逆以及复合与张量透镜的分量。自定义
求逆负责适配它拥有的任何存储。
