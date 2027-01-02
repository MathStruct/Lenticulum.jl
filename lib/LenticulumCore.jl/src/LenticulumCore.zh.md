#implementation

> 来源：代码：`LenticulumCore.jl`、`abstract_types.jl`、`channels.jl`、`energy.jl`、`lens.jl`、`open_model.jl`、`gaussian_belief.jl`、`interop.jl`、`statistical_game.jl`、`ext/LenticulumCoreExponentialFamilyExt.jl`
>
> 理论（CT-ML wiki）：[Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model) · [Parametric Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Parametric-Lens) · [Para Construction](https://mathstruct.org/CategoryTheory-ML-Wiki/Para-Construction) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens) · [Bicategory](https://mathstruct.org/CategoryTheory-ML-Wiki/Bicategory) · [Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Functor)

实现 [[Factors are Parameterized Statistical Games]]（AutoBayes 定义 27），即 `LuxCore.AbstractLuxLayer` 的 Julia 对应物。

源码：`LenticulumCore.jl`（模块）+ 六个包含在内的文件。

## 这个包是什么

`LuxCore.jl : Lux.jl :: LenticulumCore.jl : Lenticulum.jl`。它定义抽象类型与一个接口，除能量代数中的少量值类型外没有具体实现。它必须保持轻量：没有 AD 后端、没有求解器、没有分布包。

$$
\underbrace{\mathbf{Para}(\mathbf{Lens}(\mathcal{C}))}_{\texttt{LuxCore}}
\qquad\longrightarrow\qquad
\underbrace{\mathbf{Para}(\mathbf{StatGame})}_{\texttt{LenticulumCore}}
$$

见 [[Lux as a Parametric Lens]] 与 [[AutoBayes to Lenticulum]]。

## 文件地图

| 文件 | 论文 | 笔记 |
|---|---|---|
| `abstract_types.jl` | 定义 1, 9, 20, 27, 29 | 类型层级——[[abstract_types]] |
| `channels.jl` | 定义 1 的 $X/\llbracket c\rrbracket/Y$ | 端口与极性——[[channels]] |
| `energy.jl` | 定义 20 的 $l^c$，经调整 | 两种能量——[[energy]] |
| `open_model.jl` | 定义 1, 4, 6 | 带隐空间的核——[[open_model]] |
| `gaussian_belief.jl` | — | 典范形式的高斯——[[gaussian_belief]] |
| `interop.jl` + `ext/` | — | 信念 ↔ RxInfer / ExponentialFamily 分布——[[interop]] |
| `lens.jl` | 定义 9, 10, 12, 15 | 模型 + 求逆——[[lens]] |
| `statistical_game.jl` | 定义 20, 22, 25, 27, 28 | 因子接口——[[statistical_game]] |

## 依赖，以及为什么恰好是它们

- **`LuxCore`**——我们*扩展* `initialparameters` / `initialstates` / `parameterlength` /
  `statelength`，而不是另行定义一套函数。一个因子的参数树由与 Lux 层相同的机制构建，所以因子可以包含 Lux 层，而 Lux
  层的 `ps` 也可以直接嵌套在因子的参数树中，无需任何适配器。这是这个包中最重要的互操作决策。
- **`Random`**——`initialparameters(rng, factor)`；参数是被*构造*出来的，不是给定的。
- **`LinearAlgebra`**（标准库）——用于 `GaussianBelief` 的 Cholesky 分解，在该类型移到此处时加入（[[gaussian_belief]]）。
- **`DispatchDoctor`**——类型稳定性检查，与 LuxCore 相同。目前已导入，但尚未实际应用；等出现具体因子后，应为 `assemble` 启用 `@stable`，因为组装好的透镜若进入类型不稳定的区域，会使把极性放入类型域毫无意义。

有意**缺席**：`Distributions`、`Functors`、`ChainRulesCore`、任何 AD 后端、任何求解器。**弱**依赖，按需加载：`ExponentialFamily`、`BayesBase` 与
`Distributions`，用于 [[interop]] 的转换。具体信念类型之所以放在这里，是因为每个因子包都必须能发出它们；它们的代数（汇聚、密度、乘积）在 `Mycelium` 里。

## 状态

抽象类型、通道/极性代数、能量代数与组合子都已实现并测试。`forward`、`invert`、`pushforward`、`logdensity`、
`assemble`、`energy`、`entropy`、`free_energy` 是**接口桩**（`function f end`）——它们存在是为了被扩展，目前还没有具体因子。这是有意为之：下一步应该是一个完整的端到端例子，而不是更多抽象。

`test/runtests.jl` 覆盖已有实际内容的部分：极性划分、直和能量代数，以及——其中值得用数值验证的断言是——
`F_scalar == F_multi + chain_rule_defect`，其中平方范数标量化下的链式法则缺陷等于 $\tfrac12\operatorname{tr}\operatorname{Cov}$，线性标量化下恰为零。

## 实现中的困难

### 1. 与 `Base` 的两次命名冲突

`Channel` 遮蔽 `Base.Channel`（并发原语），`precision` 遮蔽
`Base.precision`（浮点精度那个）。两者都是我们想保留的*领域*词汇。

采取的处理：
- `Channel` 被定义但**不导出**。请用 `LenticulumCore.Channel` 或显式导入。在模块内定义它是合法的；但导出它会让所有同时执行 `using Base` 的用户遇到命名冲突。
- `precision` 被**改名**为 `channel_precision`。测试套件发现了这一点——无限定调用无法解析到任何一个绑定，并报告歧义提示。这里改名是对的，因为与 `Channel` 不同，`precision` 是个像动词的名字，与该概念的关联不强。

### 2. 对无名操作数的 `⊕` 只能发明名字

对于两个无分级能量，`oplus(a, b)` 将它们包装为 `(; left = a, right = b)`。这是任意的，而重复作用会让 `((a ⊕ b) ⊕ c)` 呈 `(left = (left=…, right=…), right = …)`
的形状，而不是扁平的三元分级。因此结合律仅在重命名意义下成立——这很*诚实*（开放模型的组合同样只构成双范畴，仅在同构意义下结合），但实际使用中很麻烦。

等图结构层存在后，应从**因子图**而不是组合算子获取名字：`E_G = ⊕_{f ∈ Factors(G)} E_f` 应从以节点名为键的 `NamedTuple` 一步构造，绝不能通过折叠二元 `⊕` 得到。将二元 `oplus` 视为测试的实现细节。

### 3. 期望迫使 $E$ 是向量空间而非幺半群

[定义 22](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22) 的熵律要求在下游求逆的作用下对 $\mathbf{H}^c$ 求平均，因此 $E$ 必须支持重心运算。一个交换幺半群——论文的 `+` 所需的最小结构——是不够的。因此 `GradedEnergy` 具有 `+`、`-`、标量 `*` 与 `zero`，也因此 [[Scalar and Multivariate Energy]] 的定义要求带锥的拓扑向量空间而非仅仅一个幺半群。

后果：能量是*锥* $K$ 中的值，但*损失* $\mathbf{F} = \mathbb{E}[\mathbf{l}] - \mathbf{H}$
可以离开锥。论文给出的类型是 $F : \mathcal{P}X \times Y \to [0,\infty]$，这悄悄假设了 $H^c \le \mathbb{E}[l^c]$。我们不作这一假设；`free_energy` 返回
$E$ 中的元素，而非 $K$ 中的元素。若调用者需要非负性，必须检查，而不是由类型保证。

### 4. 及早与推迟标量化是正确性问题，不是优化问题

对于线性 $\sigma$，你可以沿图逐因子累加标量损失。对于凸 $\sigma$ 则不行：你算出的是 $\mathbb{E}[\sigma(\mathbf{F})]$，而你要的是 $\sigma(\mathbb{E}[\mathbf{F}])$，两者相差 [`jensen_gap`](#)。这就是 `islinear` 作为
`AbstractScalarisation` 的 trait 而不是注释中的说明存在的原因。任何未来的图遍历器都必须据此分支处理。

### 5. 包布局

`[workspace] projects = ["test"]` 模式（Lux 所用的）意味着 `test/` 共享父目录的
`Manifest.toml`。运行测试使用 `julia --project=lib/LenticulumCore.jl/test`，多余的 `test/Manifest.toml` 会破坏它——若出现请删除。另外：`Project.toml` 里的包名曾是 `LentriculumCore`（笔误）；已更正为 `LenticulumCore`，模块声明和项目 UUID 现在都与这个包名对应。

相关：[[Map of Content]]、[[AutoBayes to Lenticulum]]、[[Scalar and Multivariate Energy]]

## Bound API（2026-10-27，LP-009）

该模块导出 `FreeEnergyUpperBound`、`FreeEnergyBoundEstimate`、
`free_energy_upper_bound` 与 `estimate_free_energy_upper_bound`。它们与精确博弈自由能和标量化是分离的；[[statistical_game]] 与 [[bound]] 记录了包装器的区别与有限扩散链实例。

## 元素类型（Q4）

一次因子调用会对其参数、传入信念与观测中的数值元素类型作类型提升。在应用于该次调用时，转换已存储的常量和默认值。当输入数组确定了存储数组族时，用
`similar(x, T, dims)` 分配数值缓冲区。当只有类型可用时，显式在 `zeros(T, dims)` 或 `fill(zero(T), dims)` 中使用该类型。依赖精度的容差使用原始浮点类型的 epsilon。离散标签与结构标志保留各自的类型。若调用没有数值输入，使用存储配置的类型或文档给出的默认值。三个 `test/eltypes.jl` 文件共用同一组测试矩阵，包括 Float32、Float64、BigFloat、一阶 ForwardDiff 与混合输入的情形。

## 设备数组（Q7）

Adapt 是直接依赖。核心存储钩子通过 GPUArraysCore 扩展分派设备上的数值操作。
