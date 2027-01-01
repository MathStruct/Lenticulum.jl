#implementation

> `beliefs.jl`：Gaussian 信念投影（`moment_match`）与 `kl_divergence`。
> `reduce_mixture` 移到了 Mycelium（P17，2026-11-12）并在这里重新导出。

> 来源：代码：`beliefs.jl`、`lib/LenticulumCore.jl/src/gaussian_belief.jl`、`lib/Mycelium.jl/src/gaussian.jl`；Minka, *Expectation Propagation for Approximate Bayesian Inference*, UAI 2001；Runnalls, *Kullback–Leibler Approach to Gaussian Mixture Reduction*, IEEE TAES 2007
>
> 文献：[[Bibliography#^minka2001ep|Minka 2001]] · [[Bibliography#^runnalls2007kl|Runnalls 2007]]
>
> 理论：[[Gaussian Belief]] · [[Belief Algebra]] · [[Mixture Belief]]

## 1. Gaussian 信念的各部分住在哪里

Gaussian 信念的实现按各包所需分在三层：

| Layer | File | Contents |
|---|---|---|
| `LenticulumCore` | `src/gaussian_belief.jl` | `GaussianBelief(η, Λ)`、`Gaussian(μ, Σ)`、`uninformative`、`isuninformative`、`isproper`、`belief_mean`、`belief_cov`、`logpartition` |
| `Mycelium` | `src/gaussian.jl` | `combine`、`belief_logdensity`、`variable_entropy`、`belief_distance`、`can_damp`、`_damp`、`combine_with_overlap`、`reduce_mixture`、`reduce_message` |
| `Lenticulum` | `src/beliefs.jl` | `kl_divergence`、`moment_match` |

## 2. 到 Gaussian 族的投影

- **`kl_divergence(q, p)`**：用两个正常 `GaussianBelief` 的 Cholesky 因子计算
  $\mathrm{KL}(q \,\|\, p)$。
- **`moment_match(b)`**：对 `SampleBelief` 或
  `MixtureBelief{<:GaussianBelief}` 匹配前两矩，计算包含式 KL 投影
  $\arg\min_{q \in \mathcal{G}} \mathrm{KL}(b \,\|\, q)$。
- **`reduce_mixture(m; max_components, prune)`**（自 P17 起在 Mycelium）：
  剪掉可忽略的分量，并贪心合并使 Runnalls 的每次合并引入的 KL 上界最小：
  $$\frac{1}{2}\Bigl[(w_i + w_j)\log\det\Sigma_{ij} - w_i\log\det\Sigma_i - w_j\log\det\Sigma_j\Bigr]$$
  同时保留未剪混合的总均值与协方差。

## 3. 它做不到什么

- **只收正常分量。**`kl_divergence`、`moment_match(::MixtureBelief)` 与
  `reduce_mixture` 要求每个输入 `GaussianBelief` 分量正常（$\Lambda \succ
  0$）以使其均值、协方差与对数行列式存在。非正常的似然消息必须先与正常
  先验合并再投影或约简混合。
- **只有包含式 KL（`moment_match`）。**排他的 M-投影
  （$\arg\min_q \mathrm{KL}(q \,\|\, p)$）未在此实现。

## 4. 实现困难

- **小 `N` 时样本协方差奇异。**当 `SampleBelief` 的互异样本少于 $d + 1$
  （或粒子共线），加权经验协方差 $\Sigma$ 秩亏、精度
  $\Lambda = \Sigma^{-1}$ 不存在。`moment_match(s::SampleBelief)` 检查
  `isposdef(Symmetric(Σ))` 并抛 `ArgumentError`，而非编造任意的正则化器。
- **`reduce_mixture` 中剪权与保矩的取舍。**贪心合并前剪掉
  $w_i < \text{prune} \cdot \max_k w_k$ 的分量，重归一化后总变差至多差被
  移除的概率质量。没有分量位置与协方差的界就没有矩界；设
  `prune = 0.0` 在全部合并间保留精确的前两矩。

相关：[[Gaussian Belief]]、[[Mixture Belief]]、[[Belief Algebra]]、[[lib/Lenticulum.jl/src/gaussian|gaussian]]

## LP-018 投影与剪枝（2026-10-29）

粒子权重在求和前除以其最大值，所以 `[1e308,1e308]` 与 `[1,1]` 有同样的
矩。全零权重被显式拒绝。剪枝移除的质量界的是总变差、不是矩：0 与
`1e12` 处的分量、移除质量 `1e-10`，均值偏 100。不剪的合并且保留矩。证
据：`test/lp018.jl`，"LP-018.9 finite particle weights in moment matching"
与 "LP-018.13 pruning bounds mass, not moments"。

## 消息的约简（2026-11-03）

**移到 Mycelium（2026-11-12，P17）。**该方法与 `reduce_mixture` 现在在
`lib/Mycelium.jl/src/gaussian.jl`。定义在这里时该方法是类型盗用（Mycelium
的函数作用于 LenticulumCore 的类型，`test/aqua.jl` 中声明），且不带
Lenticulum 的 Mycelium 拒绝约简 Gaussian 混合。Lenticulum 重新导出
`reduce_mixture`；代码不变。Mycelium 的 `test/mixture_reduction.jl` 只用
Mycelium 检查它（合并保留总均值与协方差、30 个随机混合）。

`Mycelium.reduce_message(m::MixtureBelief{<:GaussianBelief}, M)` 是
`MixtureReduction(M)` 节点发送的：`m` 的分量多于 `M` 时
`reduce_mixture(m; max_components = M)`（Runnalls 2007），剩一个分量时是
那个分量本身，所以预算为一时发送一个 Gaussian。Runnalls 的合并需要分量的
矩，所以带超预算非正常（似然）分量的混合以该理由被拒绝；预算之下通过。剪
枝（权重低于最大者的 $10^{-8}$）只在需要约简时发生。在
`test/mixture_rules.jl` 中测试。

## 元素类型（Q4）

矩匹配从样本与权重取工作类型。矩阵形式的样本保留其数组族，均匀权重从该矩
阵分配。只有整数坐标、无数值权重的样本默认是 Float64。

## 设备数组（Q7）

矩匹配用样本或分量的权重存储。分量由宿主循环求值时，标量约简供给其权
重。LP-114 LT-M7 在进入样本、分量或权重的设备上求值矩匹配。它在那里组装
协方差、并对样本矩用设备感知的正定性检查。
