#implementation

> 开放模型的结果保留隐变量值；信念类型包括概率表示与非正常的可调用似然势。

> 来源：代码：`open_model.jl`
>
> 理论（CT-ML wiki）：[Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model) · [Reverse Derivative Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Reverse-Derivative-Category) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)

实现：[[Open Models and Latent Channels]]（AutoBayes 定义 1）与沿图流动的信念类型。

## 唯一的思想

$$c : X \rightsquigarrow \llbracket c \rrbracket \times Y$$

隐空间 $\llbracket c \rrbracket$ 的存在使[组合](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model#composition-without-integration-definition-4)能把中间值*存档*，而不是积分掉：

$$(q \circ\!\!\!\bullet\; p)(ds,dy,dt,dz \mid x) = q(dt,dz\mid y)\,p(ds,dy\mid x)$$

没有积分。`OpenModelResult(observed, latent)` 就是这一点的运行时证据：一次前向传播会同时返回两者，而 `latent` 字段恰好是自动微分记录带中的一个条目。这里同样是以内存换取可处理性，并遵循[同一条链式法则](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)。

## 接口

| 函数 | 论文 | 注 |
|---|---|---|
| `forward(m, x, ps, st)` | 采样 $c$ | 返回 `OpenModelResult` |
| `logdensity(m, x, a, y, ps, st)` | $\log p_c(a,y\mid x)$ | 能量是 NLL 时需要 |
| `pushforward(m, π, ps, st)` | $c_*\pi$ | **昂贵**——见下文 |
| `latentspace` / `observedspace` / `unobservedspace` | $\llbracket c\rrbracket$ / $Y$ / $X$ | |
| `ispure(m)` | $\llbracket c \rrbracket \cong 1$ | **不被组合保留** |

信念：`DiracBelief`（钳制或“杯”）、`SampleBelief`（粒子）、`TrivialBelief`（单位空间）。

## 实现中的困难

### 1. `pushforward` 是使这件事变难的两件事之一

论文自己的结语这么说：计算 $c_*\pi$ 是边缘化，“与计算精确求逆同样昂贵”，推荐的补救是信念传播或变分消息传递。Mycelium 提供图与消息传递机制。

对本文件而言，`pushforward` 必须允许返回不精确的结果。它返回 `AbstractBelief`，不承诺精确性；调用者通过 `isexact`（默认 `false`）了解这一点。返回矩匹配的高斯信念是合法的；如果返回该结果却声称 `isexact() == true`，则是实现错误。

### 2. 共轭族不被推前保留

同样出自论文结语：共轭模型使计算很便宜，但推前通常不保持该族，因此需要用矩匹配投影回该族——而把“这条连线携带哪个族”编进博弈数据，“需要给博弈标注谓词，这可以组合地完成，但只是松式的”。

本文件尚未实现这一点。将来加入时，需要一个 `family(belief)` 特征和一个 `project(belief, family)` 操作；标注的松式性也需要与这里的其他内容同样处理：跟踪并报告它，不要隐藏它。

### 3. `ispure` 默认 `false`，组合不得天真地覆盖它

纯性（$\llbracket c \rrbracket \cong 1$）是实实在在的优化：纯模型不需要隐变量簿记。但它也会被**组合破坏**——组合两个纯模型后，所得模型的隐空间是中间空间。将来的任何 `ispure(::ComposedModel)` 都必须无条件返回 `false`，而不是 `all(ispure, parts)`。按直觉那样写会出错，所以这里特别指出。

### 4. 信念的表示才是真正的开放问题

`GaussianBelief` 现在提供典范参数，分类信念存储归一化的对数概率，样本提供有限近似。`AbstractPotentialBelief` 将仅通过对数密度已知的似然与归一化概率表示区分开。这些类型没有共享的指数族或自然梯度接口；添加这样的接口仍需要声明族和投影契约。

### 权重归一化

分类概率与混合权重在对数空间归一化，先检查输入有限、非负且具有正质量。这避免多个有限权重接近浮点最大值时求和溢出，保持零权重项仍为零，并使正权重的对数概率在整个浮点范围内保持有限。构造测试覆盖 Float32 和 Float64 中的大权重和次正规权重。

### 5. 非归一化测度上的 `logdensity`

[[Open Models and Latent Channels]] 指出，带环模型需要非归一化测度，因此 `logdensity` 可以是对数*势*而非对数密度，二者相差一个未知常数。对能量计算而言这是可以接受的（常数不影响梯度），但不适用于跨模型比较密度的情形。目前没有标记。任何模型比较功能都需要先加入 `isnormalised(m)` 特征。

相关：[[Open Models and Latent Channels]]、[Composition of Open Models](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model#composition-without-integration-definition-4)、[[lens]]、[[Inversions and Bayesian Lenses]]

## 似然势（LP-016）

`AbstractPotentialBelief <: AbstractBelief` 表示一个非正常、非归一化的似然，通过 `Mycelium.belief_logdensity(b, x)` 已知，只确定到与 $x$ 无关的加性常数。`LogPotentialBelief(logφ)` 包装可调用对象 `logφ(x)`。它预期用作因子→变量的消息，没有采样、均值、协方差或熵的契约。

抽象类型为具有梯度、参数形式或批量求值的似然预留了空间。这些类型提供各自的对数密度，并可添加精确的乘积规则。Mycelium 对对数势求和，并重新加权显式粒子；但拒绝任意参数形式的乘积。核心构造测试检查表示；Mycelium 与 AdversarialFactors 的测试对照闭式检查汇集和目标排除。

## LP-011 正权重的反向导数（2026-10-27）

可选的 ChainRules 扩展为严格正权重提供精确的归一化对数权重 pullback `dy ./ weights - sum(dy)/sum(weights)`。这避免了构造分类得分消息时已测试的 Zygote/Julia 广播失败。零权重下会改变支撑的导数会抛出异常。原始值上的零权重信念仍然合法。证据：Mycelium `test/gradient_couplings.jl` 中的分类得分估计器测试。

## LP-018 归一化 pullback（2026-10-29）

归一化对数权重的 pullback 公式不变，但其共享分母按 `(sum(dy)/maximum(weights))/sum(weights/maximum(weights))` 求值。这避免有限权重求和时溢出，并保留均匀余切下的相消。证据：顶层 `test/lp018_interop.jl` 中的 "LP-018.9 finite particle weights across interop and AD" 检查 `[1e308,1e308]` 处的无量纲缩放梯度是否为零。

## 权重归一化的 pullback（2026-10-29，LP-019 第 7 项）

`_normalised_logweights` 的 ChainRulesCore 规则曾计算 $D_j/w_j - (\sum D/m)/\sum(w/m)$，其中 $m = \max w$。第二项在权重很小时会溢出：在 `[1e-308, 1e-308]` 处，`sum(logp)` 的梯度是 `[-Inf, -Inf]`；在 `[1e-320, 1e-320]` 处是 NaN，尽管真实梯度精确为零。现在使用 $(D_j - p_j\sum D)/w_j$，其中 $p = w/\sum w$ 先按 $m$ 缩放再计算，因此先形成会相消的分子，再作除法。在顶层 `test/lp019_interop.jl` 中测试（该扩展不会在 LenticulumCore 自身的测试环境中加载）。

评审后（2026-10-30）：在 $p_j$ 下溢时（$w_j \ll \max w$，例如 `[1e-200, 1e200]`），分子优先的形式会丢失 $-1/\sum w$；此时规则改用 $D_j/w_j - \sum D/\sum w$，这是安全的，因为 $\sum w \ge \max w$，该和不会很小。

## 空样本信念（2026-11-04，LP-023）

`SampleBelief` 拒绝空样本集和全零权重，此前下游操作对这两种情况的处理不一致（除以零总量，或进行空归约）。

## 样本的矩（2026-11-12，P18）

`SampleBelief` 的 `belief_mean` 与 `belief_cov` 定义在 LenticulumCore（`gaussian_belief.jl` 中，在通用函数之后）：加权均值和加权协方差 $\sum_i w_i (x_i - \bar x)(x_i - \bar x)^\top$，权重先除以最大值，再除以其和（无权重时使用均匀权重）。样本是矩阵的列或向量的元素。这些函数曾定义在 AdversarialFactors（`ratio.jl`），属于类型盗用：只有加载 AdversarialFactors 时才存在这些矩。AdversarialFactors 的 `weighted_mean` 与 `weighted_cov` 保留名称，并调用这些函数。在 `test/sample_moments.jl` 中，与显式写出的求和以及 Statistics 的 `mean` 和未校正 `cov` 对照测试（40 个随机实例，矩阵与向量样本，权重按 1e300 缩放，标量与整数样本，单个样本）。

未完成：Lenticulum 的 `moment_match(::SampleBelief)` 仍用自己的代码计算相同的矩（并拒绝奇异协方差），保持原样。

## 元素类型（Q4）

省略权重的混合使用统一权重，其类型为各分量提升后的数值类型。只有离散标签或平凡信念的分量不贡献数值类型。完全没有类型信息的混合，其权重保留 Float64 默认值。

## 设备数组（Q7）

分类的对数概率与混合的对数权重接受抽象向量存储。Adapt 遍历分量信念，并把标签留在主机上。样本数组与可选权重随其信念移动，包括主机上样本点集合里的各个向量。

## 脱离信念值（LP-113）

ForwardDiff 扩展分离分类的对数概率、混合分量与对数权重，以及样本值与权重。它保留分类标签，把存储的对数概率与权重直接传给受信任的构造器。`LP-113 LC-H2` 检查分离后的值产生零梯度。
