#implementation

> 来源：代码：`lens.jl`
>
> 理论（CT-ML wiki）：[Dagger Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Dagger-Category) · [Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy) · [Reverse Derivative Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Reverse-Derivative-Category) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens) · [Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Functor) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)

实现：[[Inversions and Bayesian Lenses]]（定义 9、10），[Composition of Bayesian Lenses](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens#the-chain-rule-bayesian-inversion-is-functorial)（定义 12、15）。

## 通过一个比较理解思想

$$\text{autodiff:}\quad (g \circ f)^*(a, \bar c) = f^*\bigl(a,\ g^*(f(a), \bar c)\bigr)$$
$$\text{Bayes:}\quad\ \ (d \circ\!\!\!\bullet\; c)'_\pi = c'_\pi \circ\!\!\!\bullet\; d'_{c_*\pi}$$

**先验就是线性化点。**`put` 需要缓存的前向值；`invert`
需要当初用于条件化的先验。`BayesianLens(model, inversion)` 就是这个二元组。

## 求逆的各种实现

| 类型 | 实现 | 族 |
|---|---|---|
| `ExactInversion` | Bayes 定律 | 共轭 |
| `AmortisedInversion(net)` | 一个 Lux 层 | VAE 编码器 |
| `SolverInversion(solver)` | 求根 | 代数、DEQ、NeuralODE |
| `ProximalInversion(prox)` | 去噪步 | RED-Diff、ProxDM |
| `TrivialInversion` | 无可推断 | 先验、被钳制的通道 |

五种都放在同一个接口位置上。这正是[定义 9](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens)的要点：$c'$ 是
*任意*正确类型的函数，其质量由自由能衡量，而不是由类型强制保证。其中三种带求解器色彩的实现，正是 [[Implicit Learners]] 的三个族。

## 实现中的困难

### 1. 一个因子的两部分独立参数化

`AmortisedInversion` 内部持有一个 Lux 层，并拥有自己的 `ps`。前向模型也是如此。这就是因子不能是 `AbstractLuxLayer` 的结构性原因：Lux 层只有一个方向和一棵参数树；Bayesian 透镜有两个方向，并且通常有两棵参数树。

实际后果：一个因子的参数树自然是
`(; model = ..., inversion = ...)`，而两部分可能需要**不同的优化器**——
在 VAE 中，编码器和解码器通常一起训练；但在 wake-sleep 或生成模型固定的摊销推断中并非一起训练。接口不能假定只有一个 `ps`。

### 2. `invert` 必须返回 $X \times \llbracket c \rrbracket$，而不只是 $X$

这里很容易出错，而且会静默失败：丢掉隐变量部分会给出*类型*正确却破坏链式法则的信念，因为上游的下一个因子恰好需要这个隐变量。这一点写在 `invert` 的文档字符串中；一旦存在具体的求逆实现，就需要一个测试。

### 3. `TensorLens` 会丢失信息，且无法避免

[评注 16](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens#parallel-composition-is-lax)：求逆的并行组合只能把联合先验的**边缘分布**分别传给每个分支，所以 $(c \otimes d)^\dagger \neq c^\dagger \otimes d^\dagger$，组合结果是平均场的。这一差距就是分支之间的互信息（[评注 26](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22)）。

这不是需要修复的缺陷。它形式化地说明了"平均场 VI 是错误的，误差就是这么多"。诚实的做法是 (a) 接受这一误差并报告差距，或 (b) 拒绝跨相关分支分解，保留联合求逆。图层面应同时支持这两种做法。目前
`TensorLens` 只保存各部分，并在文档字符串中给出警告；差距尚未计算。

### 4. 精确求逆仅在*几乎必然*意义下定义良好

论文脚注 3：求逆可能并未在整个支撑集上定义，而且只在几乎必然（a.s.）相等的意义下有定义，因此 $(-)^\dagger$ 也只是在 a.s. 意义上满足伪函子性。数值上，这就是
"在零测集上取条件"——即 Bayes 定律中的分母为零。`ExactInversion` 在做任何事之前需要支撑集检查和一个策略（抛出？返回 `TrivialBelief`？用下限拓宽？）。尚未解决。

### 5. `compose` 的参数顺序

`compose(c, d)` 构造 $d \diamond c$——参数跟随**连线**（先 `c` 后
`d`），而数学记号是从右往左写的。这会让同时阅读论文和代码的人感到困惑，因此文档字符串中作了明确说明。若改为匹配记号，则会让其他人感到困惑。

相关：[[Inversions and Bayesian Lenses]]、[Composition of Bayesian Lenses](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens#the-chain-rule-bayesian-inversion-is-functorial)、[[Implicit Learners]]、[[open_model]]

## `likelihood_message` 默认需要显式启用（2026-11-04，LP-023）

`likelihood_message` 过去对每个透镜都默认使用 `invert`，这只在 `invert`
不乘入腔时才正确。现在只有声明了
`invert_is_extrinsic(lens) = true` 的透镜才使用这一默认：这里的
`BayesianLens{<:Any,TrivialInversion}`，以及 ImplicitLayers 中的
DEQ 与 neural-ODE 透镜（它们只用 `π` 作热启动）。任何其他未实现
`likelihood_message` 的透镜都会抛出异常，错误消息会点名两种处理方式。所有依赖该默认值的透镜都属于上述类别，因此没有结果改变。测试：LenticulumCore 的
`test/runtests.jl`。

## 设备数组（Q7）

Adapt 遍历开放模型、求逆，以及复合透镜和张量透镜的分量。自定义求逆负责适配其拥有的所有存储。
