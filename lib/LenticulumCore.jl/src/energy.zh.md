#implementation

> 固定标量化作用于能量向量；依赖点的标量化先在因子与点处局部化为一个度量。自由能层保留其固定标量化。

> 来源：代码：`energy.jl`、`../test/runtests.jl`、`../../AlgebraicFactors.jl/test/runtests.jl`
>
> 理论（CT-ML wiki）：[Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model) · [Bicategory](https://mathstruct.org/CategoryTheory-ML-Wiki/Bicategory)

实现：[[Scalar and Multivariate Energy]]——双能量设计，以及使 AutoBayes 的定义 22 成为我们的*推论*而非竞争者的代数。

## 实现了什么

| 概念 | 类型 |
|---|---|
| $(E, K)$ 能量空间 | `ScalarEnergySpace`、`EuclideanEnergySpace`、`GradedEnergySpace` |
| $E_{dc} = E_c \oplus E_d$ | `oplus` / `⊕`、`GradedEnergySpace` |
| $E_G$ 的一个元素 | `GradedEnergy`（以因子为键的 `NamedTuple`） |
| $\sigma : E \to \mathbb{R}$ | `IdentityScalarisation`、`WeightedSum`、`SquaredNorm`、`GradedScalarisation` |
| 逐点度量的场 | `AbstractPointScalarisation`、`SampsonNorm`、`localise`、`sampson_damping` |
| 线性与非线性（固定标量化） | `islinear` |
| Jensen 间隙 | `jensen_gap` |
| 逐点层 | `pointwise_energyspace`、`pointwise_scalarisation`、`scalar_energy(...; polarity, σ)` |

`GradedEnergy` 带有 `+`、`-`、标量 `*` 与 `zero`，因为
[定义 22](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game#composition-energies-add-entropies-chain-definition-22) 的熵律取能量的**期望**，裸幺半群无法支持。

## 两条定理，写成代码

**线性 $\sigma$ 下严格。**`jensen_gap(σ, samples) == 0.0` 在 `islinear(σ)` 上短路，测试断言
`scalarise(σ, mean(Fc)) ≈ mean(scalarise.(Ref(σ), Fc))`。

**凸 $\sigma$ 下松弛，且恰差一个方差。**对 `SquaredNorm()`，测试断言

$$\texttt{jensen\_gap} \;=\; \tfrac12 \operatorname{tr}\operatorname{Cov}(\mathbf{F}^c)$$

对 `Statistics.cov(...; corrected=false)`，以及

$$F^{dc}_{\text{scalar}} \;=\; \sigma\bigl(\mathbf{F}^{dc}\bigr) \;+\; \texttt{chain\_rule\_defect}$$

且 $\sigma(\mathbf{F}^{dc}) \le F^{dc}$。整个设计就靠这两条断言，所以它们用数值测试而非论证。

## 精确恢复论文

```julia
energyspace(f)    = ScalarEnergySpace()
scalarisation(f)  = IdentityScalarisation()
```

是 `AbstractLenticulumFactor` 上的默认。忽略向量机制的因子行为恰如
AutoBayes 定义 20 所规定。**推广是选择加入的**，这是唯一可接受的发布方式——论文的读者必须能不先学我们的扩展就写出一个因子。

## 两层：逐点与自由能

`energy` 返回**逐点**能量，`free_energy`（及图的 `local_free_energy`）返回**自由**能量。AutoBayes 把它们放在一个空间，默认下每个因子也如此：

```julia
pointwise_energyspace(f)   = energyspace(f)
pointwise_scalarisation(f) = scalarisation(f)
```

残差因子重载逐点对：其 `energy` 是
`EuclideanEnergySpace(k)` 中的带符号残差，由 `SquaredNorm(Q⁻¹)` 标量化，而其自由能保持分级
`(fit, complexity, negentropy)`，每个加项上都取恒等标量化。标量化残差的期望就是 `fit` 加项，测试在单个点上对 `GaussianFactor`、`LinearConstraintFactor`、`NonlinearFactor` 与 `LikelihoodFactor` 检查这一点（后者把负对数似然作为单元素向量，由 `WeightedSum([1.0])` 求和）。

拆分之前，`energyspace`/`scalarisation` 两个层共用，对残差因子它们只描述自由能：`scalar_energy` 把分级标量化施加到残差向量上并抛出 `MethodError`（问题 #8）。图的标量自由能一直是对的，所以套件没有察觉。

标量化是一个参数：`scalar_energy(f, x, a, y, ps, st; σ = SquaredNorm())` 与 `scalar_free_energy(f, π, y, ps, st; σ)` 为一次调用覆盖因子的默认。四个空间/标量化函数都接受可选极性，并回退到无极性方法；尚无因子定义依赖极性的版本。这留下的开放选择（一个空间还是两个、锥还是规范、哪个 σ 与度量、归一化与否、按极性）见 [[Scalar and Multivariate Energy]] §8。

## 度量场的局部化

按 [[L-ADR-0007 Point-dependent scalarisations are localised before use]]（2026-10-25 接受），点标量化是场 $p \mapsto \sigma_p$，不是能量空间上的单个映射。`localise(σ, f, x, a, y, ps, st)` 返回普通标量化。每个固定标量化返回自身（`===`）。`scalar_energy` 用传入状态局部化，然后求值残差并返回能量的输出状态。未局部化的点标量化上 `scalarise` 抛出异常；`islinear` 为假。

对 `SampsonNorm(wrt=:y, Σ=nothing, λ=0)`，设 $u$ 为所选的 `:x` 或 `:y` 数据坐标，并设 $J=D_u r$。局部化返回 `SquaredNorm(M)`，其中

$$
A=J\Sigma J^\top+\lambda R,\qquad M=A^{-1},\qquad
\sigma_p(r)=\tfrac12 r^\top M r.
$$

`Σ=nothing` 表示数据空间中的恒等；提供的实协方差按 `SquaredNorm` 的检查约定检查有限性、形状、对称与 PSD。非零阻尼还检查因子的 `R`。`λ` 必须有限且非负。数值 SPD 策略是 $\lambda_{\min}(A)>n\operatorname{eps}(T)\lambda_{\max}(A)$，其中 $n$ 是残差维数，$T$ 是浮点元素类型。非有限、空、奇异或数值亏秩的协方差抛出 `ArgumentError`；没有伪逆或自动阻尼。验证过的协方差被求逆并以 `SquaredNorm(...; check=false)` 包装。稠密实 CPU 数组是受支持的
Sampson 路径；Jacobian 与所给系数为 Float32 时也保持该类型。

默认的 `energy_jacobian` 用中心有限差分。因子可以精确重载它。`gauss_newton_metric(f, ...; σ=SampsonNorm())` 先局部化再构成 $J_{\mathrm{pull}}^\top M J_{\mathrm{pull}}$。这**把度量冻结在点处**：它忽略 $M$ 的导数，不是变度量能量的 Hessian。拉回的 `wrt` 与 `SampsonNorm.wrt` 无关，后者选择噪声空间。有限差分局部化不提供穿过度量的 AD。

分级标量化可以含不同因子的度量。把整个复合语境传给每个部分是不健全的：`TensorFactor` 与 `ComposedFactor` 的各部分需要各自的因子、调用参数、模型参数与状态。在该路由被规定之前，`localise` 递归地拒绝任何含依赖点部分的分级标量化。调用者可以在自己的语境中局部化各部分再构造普通分级标量化。固定的分级标量化仍返回自身。

`jensen_gap` 拒绝依赖点的标量化（分级内部也一样，即便样本为空）。不同的点用不同的映射；固定映射的 Jensen 恒等式无法描述它们的期望。可以对单个冻结的度量施加 `jensen_gap`，那度量的是另一个量。`scalar_free_energy` 与 Mycelium 的 Bethe 和中的自由能标量化不变：它作用于自由能而非点残差。

### 规范相容的阻尼

对残差 $r_\Theta(z)=\Theta v(z)$，写 $D=D_zv$，则 $J=\Theta D$。在 $\Theta\mapsto B\Theta$ 下，$r\mapsto Br$ 且 $J\mapsto BJ$。要在阻尼时保留不变性，因子用满足 $R\mapsto BRB^\top$ 的 PSD 矩阵重载 `sampson_damping`。特别地 $R=\Theta\Theta^\top$ 给出

$$
J\Sigma J^\top+\lambda\Theta\Theta^\top
=\Theta(D\Sigma D^\top+\lambda I_m)\Theta^\top.
$$

这里 $m$ 是基函数个数。该恒等式对**任何**尺寸合适的数据协方差 $\Sigma$ 成立，不只 $\Sigma=I$；那时其中间因子是 $DD^\top+\lambda I_m$。对满行秩的 $\Theta$、PSD 的 $\Sigma$ 与 $\lambda>0$，即便 $J$ 亏秩结果也是 SPD。由于 $A\mapsto BAB^\top$，$(Br)^\top(BAB^\top)^{-1}(Br)=r^\top A^{-1}r$。恒等阻尼一般不满足该变换律。精确的规范不变性不意味着对任意病态 $B$ 的数值接受：SPD 阈值依赖代表元。

### 已检查的例子与限制

core 的 `Point-dependent scalarisation localisation` 测试集用仅测试的圆 $r(y)=y_1^2+y_2^2-1$。半径 $\rho>0$ 处其能量是 $(\rho^2-1)^2/(8\rho^2)$（相对容差 `2e-10`）。与几何能量 $(\rho-1)^2/2$ 的比值趋于一：对 $\rho-1$ 的两种符号，并取量级 `1e-2, 1e-3, 1e-4, 1e-5`，比值误差递减且低于 `1.1*abs(ρ-1)`，最终低于 `1.1e-5`。协方差 $s^2I$ 把能量按 $1/s^2$ 缩放。中心处零阻尼抛出异常，正阻尼给出有限值。测试还检查固定标量化的恒等局部化、旧的标量能量、输入状态的使用、验证、Float32 度量类型、求逆溢出的拒绝、大的有限协方差，以及冻结 Gauss–Newton 公式中互异的噪声/拉回坐标。

AlgebraicFactors 的 `Sampson gauge obligation (§2.3)` 测试集检查一个仅用于测试的双方程残差，其中包含六个单项式。用 `Xoshiro(2307)`、20 个随机点与奇异值 `0.7, 1.8` 的 $B$，能量在 $B$ 与 QR 行正交化下一致到 `rtol=1e-10`，阻尼 `0, 0.3`。$B$ 测试覆盖恒等协方差与非各向同性协方差。精确 Jacobian 与有限差分默认一致（`rtol=2e-10, atol=2e-9`）。在 $B$ 变换下，恒等阻尼与普通代数距离各自产生的能量差，均在某个测试点超过 `1e-3`。原点处的两个二次式有秩零的 $J$：零阻尼抛出异常，$\Theta\Theta^\top$ 阻尼保持有限且规范不变。这是 §2.3 的义务，**不是** §3 的多项式因子、拟合、IRLS、推断方法或一般数值不变性保证。

## 实现中的困难

### 1. 及早累加只对线性 $\sigma$ 有效

这是 `islinear` 存在的原因。边走图边累加标量损失算的是 $\mathbb{E}[\sigma(\mathbf{F})]$。多变量链式法则要的是 $\sigma(\mathbb{E}[\mathbf{F}])$。线性 $\sigma$ 下两者一致，及早累加没有额外代价；凸 $\sigma$ 下不一致，必须先组装向量损失。

事后无法在运行时检测——两个都是有限数，都貌似合理，且对凸标量化，及早标量化按 Jensen 不等式给出*更大*的值。所以要有 trait。

### 2. 无名操作数上的 `oplus` 发明 `:left` / `:right`

折叠二元 `⊕` 给出嵌套而非扁平的分级，所以结合律仅在改名意义下成立。可接受（开放模型的组合同样是双范畴的）但是陷阱。**图这一层存在后，从以节点为键的 `NamedTuple` 一步构建 $E_G$**；把二元 `oplus` 当作测试与原型便利。

### 3. 必须告诉熵*正则化哪个坐标*

$\mathbf{H}^c$ 定型进 $K_c$，但熵天然是标量。习惯是对固定方向 `u ∈ K_c` 返回 `h * u`。这不是无用功——正是它使正则化因子的一个块而不正则化另一个块成为可能，这是逐坐标精度的全部意义。但它*是*强加给每个因子作者的额外决定，等有了人们实际选什么方向的证据，加一个对默认方向广播的 `ScalarEntropy` 包装是值得的。

### 4. 度量验证

`SquaredNorm(M)` 检查对称（复度量的 Hermitian 对称）与半正定，含结构化与非跨步矩阵。`Diagonal` 度量只需实的非负对角条目；其他表示对半定度量用 Cholesky 加特征值回退。`check = false` 为已知度量有效的 AD/GPU 调用者跳过数值验证。

自 LP-114（LC-M2）起检查覆盖每个元素类型，而非静默放过复数、有理数或对偶度量。PSD 容差相对元素类型的精度与矩阵尺度，$\lambda_{\min}\ge -n\cdot\operatorname{eps}(T)\cdot\max_i|\lambda_i|$，$n$ 为矩阵尺寸：尺度 2 处舍入级秩一 Float32 Gram 矩阵（最小特征值 $\approx-1.7\cdot10^{-7}$）被接受，而 $-I$ 在每个受支持类型中被拒绝。对偶条目按其原始值检查（`stop_gradient`，设备数组在宿主上，无标量索引），所以对偶的不定度量被拒绝，而 PSD 与奇异的保持不变。实数与复数以外的元素类型抛出 `ArgumentError`。`test/runtests.jl` 的验证测试覆盖不定与半定的对角、对称、Hermitian 与索引视图度量，`test/lp114.jl` 覆盖上述元素类型情形。

### 5. `GradedScalarisation` 上的 `scalarise` 要求名字匹配

`scalarise(σ::GradedScalarisation{names}, e::GradedEnergy{names})` 被约束到相同的 `names`。不匹配是 `MethodError`——正确的失败（响亮，在对的地方），但消息无用。一个解释"标量化的分级与能量的不匹配"的自定义错误值得加。问题 #8 就是这个错误的另一种形式：分级标量化施加到普通向量上。

### 6. 参数导数与可选 AD（LP-002，2026-10-26）

`energy_jacobian(...; wrt=:ps, ad)` 返回逐点向量能量的参数 Jacobian。扩展现有函数使输入与参数拉回共用同一 API；`wrt=:x` 保持兼容默认。`wrt=:y` 也受支持。`gauss_newton_metric` 接受同样的后端与坐标。无后端时，中心差分仍是参考/默认。

`energy_gradient` 微分 `scalar_energy`；`free_energy_gradient` 微分 `scalar_free_energy`。它们返回与 `ps` 相同的数值树结构，含空子树、标量叶子与数组形状。`parameter_gradient(loss, ps; ad)` 为用户标量损失提供同一机制。传入状态固定；导数求值不提交状态。使用随机性的族必须自己提供合适的可微期望/估计器；这些 API 不会代为发明一个。默认的中心差分 `_jacobian` 把标量输入当标量扰动，所以标量回调不会收到零维数组（LP-114 LC-L4）；标量 `wrt` 给出期望的 $1\times n$ Jacobian。

加载 `DifferentiationInterface` 与后端包，然后传一个 ADTypes 对象，例如 `ad=AutoForwardDiff()` 或 `ad=AutoZygote()`。DI 是弱依赖；没有其扩展而传后端会给出加载提示。后端兼容性仍取决于模型的操作。`_check_factor_ad(ad, f, st)` 是在追踪因子 Jacobian 与能量/自由能梯度之前调用的可选兼容钩子。其默认委托 `_check_factor_ad(ad, f)`，保留既有的双参数重载与调用者。ImplicitLayers 用带状态的钩子拒绝带非空 Lux 状态的 SciML AD——原始求值与参考差分仍可用——并用后端钩子为 Enzyme Euler/RK4 要求运行时活动；见 [[neuralode]] 及其参数 AD 测试。core 的 `test/parameter_ad.jl` 检查两个后端、Enzyme 与有限差分对照线性残差 Jacobian 与二次梯度。其 Enzyme Jacobian 用 `AutoEnzyme(; mode = Enzyme.Reverse)`：DI 默认的 `AutoEnzyme()` Jacobian 跑前向模式，在 Enzyme 0.13.216 下对常量 `A`、`x` 的 `u .- A*x` 约 5% 的调用返回 NaN 条目。缺陷在上游（[Enzyme.jl#3884](https://github.com/EnzymeAD/Enzyme.jl/issues/3884)）；`examples/lp002_enzyme_endpoint_limit.jl` 不用 Lenticulum 即可复现。顶层 `test/runtests.jl` 还把 GaussianFactor 的参数 Jacobian、精度加权梯度与 Gauss–Newton 度量对闭式解检查。

分级标量化用显式的空情形而非被测栈上不受支持的 Zygote `sum(::Tuple; init)` 规则；常量目标即便后端对非活动导数返回 `nothing` 也重建零树。两种情形都有解析梯度测试。

坐标选择在 AD 追踪前分派，为 Enzyme 的静态活动分析保持活动与常量数组分离。既有的精确 Jacobian 重载在没有后端的调用上仍可省略 `ad` 关键字。在已经实例化的项目中添加弱扩展后，在该环境中运行 `Pkg.resolve()`，刷新其清单的扩展元数据。

共享的树实现是 [[parameter_tree]]。穿过有限差分 Sampson 局部化的后端 AD 不受支持；本添加不提供该度量的高阶规则。Gauss–Newton 照旧冻结局部度量。

相关：[[Scalar and Multivariate Energy]]、[[Factors are Parameterized Statistical Games]]、[[statistical_game]]


## 设备参数导数（2026-10-27）

GPUArraysCore/DI 可选扩展支持 Float32/Float64 数值数组叶子配 Zygote 与 ForwardDiff；证据是 `lib/ImplicitLayers.jl/test/device_arrays.jl`。`energy_gradient`、`free_energy_gradient` 与 `parameter_gradient` 把梯度数组留在参数的设备上。ForwardDiff 的原生向量 API 在 JLArrays 上对其种子数组做标量索引。core 的适配器改为经 `DI.pushforward` 按广播播撒整条方向向量，组装 Jacobian 列或标量梯度条目而不做宿主标量索引。代价是每坐标一次求值；这面向小型参考问题。设备向量上直接的 `ForwardDiff.gradient/jacobian` 仍有上游限制。CPU 的 DI 分派不变。

设备有限差分与 Enzyme/Mooncake 的参数 AD 给出 ArgumentError；本批次不为这些后端添加原生设备规则。实数值数组叶子已测试；设备树中的标量参数叶子被拒绝（请用单元素设备数组）。高阶嵌套未测试。


设备的功能式展平也处理空参数子树与全空的数组叶子；见 [[parameter_tree]]。DEQ 嵌套求解测试在两个受支持后端下保留存储与精度。CPU 拼接不变。


## LP-002 批次 C：对局部化求微分（2026-10-28）

历史：`b4d77ab0` 于 2026-10-25 引入有限差分 Sampson 局部化；LP-002 的 `6e0bbbb6` Remaining 清单于 2026-10-26 点名其 AD 跟进。这指逐点标量能量的**总**导数，包括局部协方差 $A=J\Sigma J^\top+\lambda R$，$J=D_u r$。不是要改变刻意冻结度量的 Gauss–Newton 拉回。设 $M=A^{-1}$，$w=Mr$，

$$
d\bigl(\tfrac12r^\top Mr\bigr)=w^\top dr-\tfrac12w^\top(dA)w.
$$

第二项需要 $r$ 的混合导数与因子阻尼协方差的任何导数。`energy_jacobian(...; ad=...)` 不自动改变 `SampsonNorm.localise` 构造的 Jacobian：除非因子重载，后者仍调用默认的中心差分参考。通用参考改动扰动与 Jacobian 列；数值 SPD 验证在求逆前做谱检验。把它包进外层 AD 不是受支持的高阶度量接口。一个成功的标量端点梯度或 `J' * M * J` 测试对该总导数不说明任何东西。

`lib/ImplicitLayers.jl/examples/lp002_metric_divergence_limits.jl` 在 $r=a y^2-b$（$y=1.3$，无阻尼）上复现局部化路径。其独立闭式是 $(a y^2-b)^2/(8a^2y^2)$。LP-002 的批次 C 一节把原始值、参考差分与后端观察分开记录。嵌套的参考差分可以放大内层 Jacobian 的相消误差；它们不构成 AD 实现。选择加入的功能式 Jacobian/度量路径或因子特定的解析局部化仍需要自己经核对的导数契约，含秩/接受边界。本批次不改变任何度量或 SPD 默认。

## 图驱动器的单一对偶类型（I1，2026-11-22）

`_graph_gradient`、`_graph_jacobian` 与 `_graph_parameter_gradient` 是把后端经 `_graph_ad(ad, u, contexts)` 传入的 `_gradient`、`_jacobian` 与 `_parameter_gradient`，除 `ext/LenticulumCoreForwardDiffDIExt.jl` 外该函数是恒等：当 `AutoForwardDiff()` 没有调用者标签，且坐标为 `Float32` 或 `Float64` 时，取标签 `Tag{_GraphTag, eltype(u)}` 与 12 的块（更短时取长度；调用者给的块保留）。DifferentiationInterface 的默认标签持有被微分的闭包的类型，其 contexts 持有全图的树，所以每个结构都产生新的对偶类型并重新编译每个因子的代码（31 因子链上每结构 11 s，`Mycelium/src/passing.md` 的 "Compilation per structure"）。固定标签创建一次，ForwardDiff 按创建排序嵌套标签，所以只有当没有对偶从被微分的函数或 contexts 可达时才用它（`_has_dual`，一个在类型声明处读类型的遍历，跳过锁、任务、IO、模块与类型）；否则用默认标签。自 LP-076 起函数也被遍历：捕获了调用者对偶的闭包曾使 ForwardDiff 拒绝调用。只有 MyceliumLearning 的图驱动器调用这些；逐因子梯度保持默认，其闭包小。测试：`test/i1.jl`；图层面的 `lib/Lenticulum.jl/test/structure_compile.jl`。

**调用者 ForwardDiff 之下不依赖坐标的损失（LP-076，发现 2）。**ForwardDiff 的 `extract_gradient!` 遍历所给值的 partial。当损失带着调用者的对偶而不带本次调用的（它不依赖坐标）时，那是调用者的对偶，只有它有 partial 那么多的坐标被写入；缓冲区其余部分保持未初始化。对 `AutoForwardDiff`，`_gradient` 包装损失（`_LiftToInner`，在 `ext/LenticulumCoreForwardDiffDIExt.jl`），使这样的值被加上本次调用的零：其内层 partial 为零、梯度为零，本该如何。带本次调用标签的值或普通数原样返回。设备坐标有自己的方法（`LenticulumCoreGPUArraysCoreDIExt`），本改动不动它，也未在调用者 ForwardDiff 下测试。测试：`test/i1.jl` 的 "LP-076 finding 2"。

## AD 后端矩阵（Q5）

2026-11-24 用 `lib/LenticulumCore.jl/test/ad_matrix.jl` 实测。

| 入口 | Zygote | ForwardDiff | Enzyme | Mooncake |
|---|---|---|---|---|
| `energy/ParameterResidual` | pass | pass | pass | pass |
| `energy_gradient` | pass | pass | pass | pass |
| `energy_jacobian` | pass | pass | pass | pass |
| `parameter_gradient` | pass | pass | pass | pass |
| `energy/ComposedFactor` | skip | skip | skip | skip |
| `energy/TensorFactor` | skip | skip | skip | skip |

逐点损失用测试夹具中的参数残差。core 容器没有逐点 `energy` 方法。三个公开导数方法用其 `ad=nothing` 参考。

Enzyme 前向模式在逐点参数残差损失上也一致。

## 设备数组（Q7）

适配标量化会移动其度量、权重与分量标量化。验证过的度量保留其验证状态。加权和与二次度量把操作数放到一个后端上再归约成标量。

## Q20 设备消息路径

Sampson 局部化接受设备点输入、协方差与阻尼。其参考点 Jacobian 从输入的一份宿主副本选步长，在设备上求值扰动并返回设备 Jacobian。正定性检查用宿主谱算术，精度在设备上构成。设备参数坐标中的默认有限差分仍需要 AD 后端。

LP-113 中，`scalarise(IdentityScalarisation(), e)` 经归约读取单元素设备向量，避免标量索引。`LP-113 LC-H3` 在禁用标量索引下练习它。ForwardDiff 脱离也下探到分级能量的各部分，由 `LP-113 LC-H2` 检查。
