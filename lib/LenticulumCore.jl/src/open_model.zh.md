#implementation

> 开放模型的结果保留隐变量值；信念类型包括概率表示与反常的可调用似然势。

> 来源：代码：`open_model.jl`
>
> 理论（CT-ML wiki）：[Lax Functor](https://mathstruct.org/CategoryTheory-ML-Wiki/Lax-Functor) · [Bayesian Inversion](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Open Model](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model) · [Reverse Derivative Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Reverse-Derivative-Category) · [Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Lens) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game)

实现：[[Open Models and Latent Channels]]（AutoBayes 定义 1）与沿图流动的信念类型。

## 唯一的思想

$$c : X \rightsquigarrow \llbracket c \rrbracket \times Y$$

隐空间 $\llbracket c \rrbracket$ 的存在使
[组合](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model#composition-without-integration-definition-4)能把中间值*归档*而非积分掉：

$$(q \circ\!\!\!\bullet\; p)(ds,dy,dt,dz \mid x) = q(dt,dz\mid y)\,p(ds,dy\mid x)$$

没有积分。`OpenModelResult(observed, latent)` 就是这一点的运行时证据：一次前向
传播两者都返回，而 `latent` 字段恰是一个自动微分的 tape
条目。以内存换可解性的同一交易，在[同一条链式法则](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Inversion)之下。

## 接口

| 函数 | 论文 | 注 |
|---|---|---|
| `forward(m, x, ps, st)` | 采样 $c$ | 返回 `OpenModelResult` |
| `logdensity(m, x, a, y, ps, st)` | $\\log p_c(a,y\mid x)$ | 能量是 NLL 时需要 |
| `pushforward(m, π, ps, st)` | $c_*\pi$ | **昂贵**——见下文 |
| `latentspace` / `observedspace` / `unobservedspace` | $\llbracket c\rrbracket$ / $Y$ / $X$ | |
| `ispure(m)` | $\llbracket c\rrbracket \cong 1$ | **不被组合保留** |

信念：`DiracBelief`（钳制 / cup）、`SampleBelief`（粒子）、`TrivialBelief`（单位
空间）。

## 实现中的困难

### 1. `pushforward` 是使这件事变难的两件事之一

论文自己的结语这么说：计算 $c_*\pi$ 是边缘化，"与计算精确求逆同样
昂贵"，推荐的补救是信念传播或变分消息传递。Mycelium 提供图与
消息传递机制。

对本文件的后果是 `pushforward` 必须被允许撒谎。它返回
`AbstractBelief` 而不承诺精确，`isexact`（默认 `false`）是调用者
获知的方式。返回矩匹配高斯的实现是合法的；一边返回它
一边声称 `isexact() == true` 是 bug。

### 2. 共轭族不被推前保留

同样出自论文结语：共轭模型让一切便宜，但
推前一般不保留族，所以需要矩匹配投影回
族里——而把"这根线承载哪个族"编进博弈数据
"需要给博弈标注谓词，这可以复合地做，但是松弛的"。

本文件还没有做这件事。落地时它将想要一个 `family(belief)` trait 和
一个 `project(belief, family)` 操作，而标注的松弛需要与这里
其他一切相同的处理：跟踪它、报告它、不隐藏它。

### 3. `ispure` 默认 `false`，组合不得天真地覆盖它

纯性（$\llbracket c \rrbracket \cong 1$）是真正的优化：纯模型不需要
隐变量记账。它也被**组合摧毁**——组合两个纯模型给出
隐空间为中间空间的模型。任何未来的 `ispure(::ComposedModel)`
必须无条件返回 `false`，而不是 `all(ispure, parts)`。自然地写
会写错，所以在这里点名。

### 4. 信念的表示才是真正的开放问题

`GaussianBelief` 现在提供典范参数，分类信念存储归一化的
对数概率，样本给出有限近似。`AbstractPotentialBelief`
把只经对数密度已知的似然与归一化的概率表示分开。这些类型
没有共享的指数族或自然梯度接口；添加一个仍需要声明的族与投影
契约。

### 权重归一化

分类概率与混合权重的归一化在对数空间进行，先检查
输入有限、非负且有正质量。这避免了几个有限权重接近
浮点最大值时的溢出，保留零支集，并使正权重的
对数概率在整个浮点范围内保持有限。
构造测试覆盖 Float32 与 Float64 的大权重与次正规权重。

### 5. 非归一化测度上的 `logdensity`

[[Open Models and Latent Channels]] 指出带环模型需要非归一化测度，所以
`logdensity` 可以是对数*势*而非对数密度，差一个未知
常数。对能量目的这没问题（常数与梯度无关），但对任何
跨模型比较密度的东西则不然。目前未标记。任何模型比较
特性之前都需要 `isnormalised(m)` trait。

相关：[[Open Models and Latent Channels]]、[Composition of Open Models](https://mathstruct.org/CategoryTheory-ML-Wiki/Open-Model#composition-without-integration-definition-4)、[[lens]]、[[Inversions and Bayesian Lenses]]

## 似然势（LP-016）

`AbstractPotentialBelief <: AbstractBelief` 表示一个反常、非归一化的
似然，经 `Mycelium.belief_logdensity(b, x)` 已知，精确到与 $x$
无关的加性常数。`LogPotentialBelief(logφ)` 包装可调用对象 `logφ(x)`。它
作为因子→变量的消息使用，没有采样、均值、协方差或熵的
契约。

抽象类型为带梯度、参数形式或批量求值的似然留出空间。那些
类型提供自己的对数密度并可添加精确的乘积规则。
Mycelium 对对数势求和并重加权显式的粒子；它拒绝任意的
参数化乘积。core 的构造测试检查表示；Mycelium 与
AdversarialFactors 的测试对照闭式检查汇聚与目标排斥。

## LP-011 正权重的反向导数（2026-10-27）

可选的 ChainRules 扩展为严格正的权重提供精确的归一化对数权重
pullback `dy ./ weights - sum(dy)/sum(weights)`。这避免了构造分类得分
消息时测试过的 Zygote/Julia 广播失败。改变支集的零权重导数
抛出异常。原始的零权重信念保持合法。
证据：Mycelium `test/gradient_couplings.jl` 中的分类得分估计器测试。

## LP-018 归一化 pullback（2026-10-29）

归一化对数权重的 pullback 公式不变，但其共享分母
按 `(sum(dy)/maximum(weights))/sum(weights/maximum(weights))`
求值。这避免了有限权重的溢出之和，并为一致的余切保留
相消。证据：顶层 `test/lp018_interop.jl` 的 "LP-018.9 finite particle
weights across interop and AD" 在 `[1e308,1e308]` 上对零检查无量纲
的缩放梯度。

## 权重归一化的 pullback（2026-10-29，LP-019 第 7 项）

`_normalised_logweights` 的 ChainRulesCore 规则曾计算 $D_j/w_j - (\sum D/m)/\sum(w/m)$，
其中 $m = \max w$。第二项对微小权重溢出：在 `[1e-308, 1e-308]` 处 `sum(logp)` 的
梯度是 `[-Inf, -Inf]`，`[1e-320, 1e-320]` 处是 NaN，尽管它精确为零。现在
它是 $(D_j - p_j\sum D)/w_j$，其中 $p = w/\sum w$ 先用 $m$ 归一化，所以相消的
分子先于任何除法形成。在顶层 `test/lp019_interop.jl` 中测试（该扩展
在 LenticulumCore 自己的测试环境中不加载）。

评审后（2026-10-30）：在 $p_j$ 下溢处（$w_j \ll \max w$，如
`[1e-200, 1e200]`），分子先行的形式丢失 $-1/\sum w$；该处规则用
$D_j/w_j - \sum D/\sum w$，它是安全的，因为 $\sum w \ge \max w$ 不小。

## 空样本信念（2026-11-04，LP-023）

`SampleBelief` 拒绝零样本与全零权重，此前下游操作对其处理
不一致（被零总量除，或空归约）。

## 样本的矩（2026-11-12，P18）

`SampleBelief` 的 `belief_mean` 与 `belief_cov` 定义在 LenticulumCore
（`gaussian_belief.jl` 中，在通用函数之后）：加权的均值与加权协方差
$\\sum_i w_i (x_i - \bar x)(x_i - \bar x)^\top$，权重先除以最大值再
除以其和（无权重时一致）。样本是矩阵的列或向量的元素。它们
曾定义在 AdversarialFactors（`ratio.jl`），那是类型盗用：样本信念的
矩只在加载 AdversarialFactors 时存在。AdversarialFactors 的
`weighted_mean` 与 `weighted_cov` 保留其名字并调用这些。在
`test/sample_moments.jl` 中对照写出的求和及 Statistics 的
`mean` 与无偏 `cov` 测试（40 个随机实例，矩阵与向量样本，权重
按 1e300 缩放，标量与整数样本，单样本）。

未做：Lenticulum 的 `moment_match(::SampleBelief)` 用自己的代码
计算同样的矩（并拒绝奇异的协方差）；保持原样。

## 元素类型（Q4）

省略权重的混合使用分量提升后数值类型的等权重。只有
离散标签或平凡信念的分量不贡献数值类型。完全没有类型的
混合为其权重保留 Float64 默认。

## 设备数组（Q7）

分类的对数概率与混合的对数权重接受抽象向量存储。Adapt
遍历分量信念并把标签留在宿主上。样本数组与可选权重
随其信念移动，包括宿主样本点集合中的各个向量。

## 脱离信念值（LP-113）

ForwardDiff 扩展脱离分类的对数概率、混合分量与
对数权重，以及样本值与权重。它保留分类标签，把
存储的对数概率与权重直接传给可信的构造器。
`LP-113 LC-H2` 检查脱离后的值给出零梯度。
