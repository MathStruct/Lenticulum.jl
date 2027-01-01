#implementation

> `hypergradient(build, ps, λ; outer, schedule, ad)`：一个外层目标（比如留出数据的自由能）如何经拟合到的参数依赖图的超参数 $\\lambda$，由隐函数定理给出。

> 来源：Lorraine, Vicol & Duvenaud, *Optimizing Millions of Hyperparameters by Implicit Differentiation*, AISTATS 2020（公式）；信念与未定向量的处理是本仓库原创；代码：`hypergradient.jl`；测试：`lib/Lenticulum.jl/test/hypergradient.jl`
>
> 文献：[[Bibliography#^lorraine2020hyperparameters|Lorraine et al. 2020]]

## 公式

设 $F(\theta,\lambda)$ 为信念已被最小化掉（即消息收敛后）的图自由能，$\theta^\star(\lambda)$ 为被学习参数上的一个极小。则（[[The Regulariser and the Loss]] §5）

$$
\frac{d}{d\lambda}\,\mathcal L\bigl(\theta^\star(\lambda),\lambda\bigr) = \partial_\lambda\mathcal L + \Bigl(\frac{d\theta^\star}{d\lambda}\Bigr)^{\!\top}\partial_\theta\mathcal L,
\qquad \frac{d\theta^\star}{d\lambda} = -\bigl(\nabla^2_{\theta\theta}F\bigr)^{-1}\nabla^2_{\theta\lambda}F .
$$

收敛消息处的梯度 $\\nabla_\theta F$ 是包络梯度：消息可以保持。它的*导数*不能保持消息，因为信念随 $\theta$ 与 $\lambda$ 移动。所以两个二阶导数都是"建图、把消息跑至不动点、取包络梯度"的前向导数。带环图上对 Bethe 能量同样成立，因为信念传播的不动点是它的驻点。

代价是每几个 $(\theta,\lambda)$ 条目一次这样的求值，加一次 Hessian 的特征分解：面向几十到几百个参数。论文的公式用 Neumann 级数避开 Hessian；这里没有构建。

## 它检查什么

公式只在孤立极小处成立，却在任何地方都给出数字。每个会出错的情形都是一个错误：

- **`ps` 不在极小处。**到极小的 Newton 步作为 `step` 返回，每个参数上至多 `tol` 倍的 $1+|\theta_i|$。停在宽松容差的 `fit_em` 在这里失败。
- **鞍点或极大点**：Hessian 有超出其误差（见下）的负特征值。
- **未定的方向。**权重的 logits 只到加性常数固定，所以 Hessian 沿它是奇异的。一个特征值到 Hessian 的误差（见下）为止算作零。方向在 Hessian 被缩放到单位对角之后寻找，所以自身曲率小的参数不被误认（LP-124, 88）；`Float32` 中这止于最大曲率的 $5\cdot10^{-7}$。该方向被剔除，前提是 $\mathcal L$ 不依赖它、且没有 $\lambda$ 沿它推动极小。这两者相对整个向量，带舍入余量的容差（$10^{-8}$ 到 $10^{-4}$，按保留的最小曲率，`Float32` 中至少 $3.5\cdot10^{-4}$；按差分 $10^{-4}$，Hessian 的不准确能解释更大部分处报错）。$F$ 自身沿这种方向也不得有斜率：恰好在其线上的一点给 $F$ 在 $\log\sigma$ 上永久的斜率 $-1/2$ 而无曲率。
- **未收敛的消息的导数。**扫掠中没有任何东西显示它们：在零消息处，$m\leftarrow0.99\,m+\lambda$ 一次就"收敛"了，导数是 1 而非 100。所以二阶导数分别在再 $n$ 次与再 $2n$ 次扫掠之后取（$n$ 从消息所用次数开始），并把 $n$ 翻倍直到两者在每列上都一致到 $\delta=\sqrt\epsilon$，各列与自己比较，使弱的 $\lambda$ 不被 Hessian 淹没（89；按差分到 $10^{-3}$，带舍入余量）。最慢部分几何收缩时，第二次差约 $\delta^2$。
- **不是驻点的推断**，或一个自行其是、挡住导数的因子：Hessian 必须对称。单参数下与混合块 $\\nabla^2_{\theta\lambda}F$ 中都不显示。
- **与自由能的导数不同的东西**：`StraightThroughFactor`，以及项在固定消息处取的因子（[[gradient_semantics]] 中的 `held`）。

## Hessian 的误差

对称矩阵的特征值至多移动矩阵变化的范数（Weyl），所以什么算作零取决于 Hessian 的计算方式（LP-124, 93）。界限取 `rtol`、$10n\epsilon$（按差分 $10^{-6}$）乘最大特征值、与实测误差的十倍中的最大者，全部在缩放之后。测量的是

- Hessian 的不对称性——驻点处精确对称；
- 按差分还测步长翻倍时 Hessian 的逐条变化，以及至少自由能的舍入 $\\epsilon|F|/(h_ih_j)$。

这些是估计而非界，故有十倍这个因子。**按差分仍剩两个漏洞。**两步相同的误差看不见：一个为此制造的自由能——含在比较中相消的 $t^4$ 与 $t^6$ 项——其极大点冒充极小点。带内的负特征值——按上述界限至多最大的 $10^{-4}$、下述混合上约 $10^{-6}$——算作零。ForwardDiff 两者都没有。按差分时斜率本身是差分，再差一次留下约 $\\epsilon F/h^2$ 的舍入与 $h^2$ 的截断。一阶导数的步 $10^{-6}$ 会给 Hessian 留下 $10^{-4}$；所以二阶导数的步是 $\\varepsilon^{2/3}$，默认 $10^{-4}$，近 $\\epsilon^{1/4}$。
下述混合上误差约 $10^{-7}$。超过最大特征值的 $10^{-3}$ 时调用被拒绝，且只要有方向算作未定，超过 $10^{-5}$ 就拒绝：十倍误差的带否则会藏住鞍点或缓慢的斜率
（PR 268 的评审 L-006：误差 $6\cdot10^{-4}$ 旁边的 $0.004$ 负特征值曾通过）。曲率低于界限的方向算作未定，所以非常弱地确定的参数需要 ForwardDiff。按差分时 `build` 在移动最多 $2\cdot10^{-4}(1+|\lambda|)$ 的 $\lambda$ 处被调用：小于它的方差需要更小的 `ε` 或 ForwardDiff。

有多个极小时（如混合），结果属于 `ps` 所在的那个。

冻结的参数可以当超参数：`build` 那时返回 `(graph, ps′)`。推断之内，冻结会挡住从一个因子到另一个的消息中的导数，所以推断里把冻结摘掉（下面那个环上没有这一步结果就是错的），边的 `detach` 标记也一并摘掉，因为其后的数据可以依赖 $\lambda$；哪些参数被学习在此之前读取。`outer` 跑用户自己的代码，所以其中的图不得冻结依赖 $\lambda$ 的参数。

## 路上发现的两个缺陷

- **熵的二阶导数曾为无穷。**分类信念的熵写成 $p\log p$，而 $\log$ 的二阶导 $-1/p^2$ 在 $p<10^{-154}$ 溢出。离两条回归线中的另一条约 26 个标准差的点就有这样的概率。
  五处现在都用 `LenticulumCore._plogp`，它在最小正规数平方根的 16 倍以下保持对数不变。于是它在 $p=0$ 处的斜率是该对数，`Float64` 中的 $-351$，而真是 $-\infty$。
- **ForwardDiff 下冻结参数与学习参数并存**曾在消息路径（`_pin_coordinates`）产生 `Vector{Real}`，在 `RegimeFactor` 中以 `MethodError` 失败。现在它们有一个元素类型。

## 测试

Lenticulum 的 `test/hypergradient.jl`，除说明外都用 ForwardDiff：

- 两条回归线的混合，四个随机数据集，$\lambda$ 是一个输入与三个观测，$\mathcal L$ 是也依赖 $\lambda$ 的留出数据自由能：梯度与响应对以 Newton 法在 $\lambda\pm h$ 处重复拟合（相对误差低于 $10^{-5}$）；
- 该混合的冻结噪声作为 $\lambda$，同样方式，以及各种拒绝；
- 隐变量的先验均值与方差，对概率主成分的闭式（$10^{-8}$）；
- 四个变量的环，三个随机模型，以先验均值、先验方差与关系的冻结噪声作为 $\lambda$，对 Bethe 能量的重复拟合（$10^{-5}$），以及对 50 倍扫掠（$10^{-12}$）；
- 熵项及其两个导数对精确值，以及点的自由能的 Hessian 对其闭式，直到它曾为无穷的距离。

- Codex 对第一版的七条发现（LP-124, 81 到 87），各在一个小图上：与图顺序不同的参数、无曲率的斜率、`Float32`、被 detach 的边与直通因子、消息不动的环、尺度、零处的 $p\log p$；
- 其第二次阅读的三条（88 到 90）：`Float32` 中曲率 1 与 $10^{-6}$ 的截距、经 $10^{-8}$ 系数看的那个环、整数的 $\lambda$。

不带 `ad` 时导数是推断的中心差分，需要 `Float64`。四个混合上它们与 ForwardDiff 一致到 $10^{-5}$（实测 $10^{-7}$，十六个种子），拒绝的工作方式与 ForwardDiff 相同；Hessian 有特征值 $\\pm10^{-3}$、$\\pm10^{-4}$ 或 0 的二次式测试界限，带选定四阶项的自由能测试误差决定不了的拒绝。消息上的界限 $10^{-10}$ 对步长 $10^{-4}$ 限定精度，消息收敛慢时更甚。带 ForwardDiff 的 `Float32` 中，上述混合与
`Float64` 一致到 $10^{-3}$。未覆盖：自带状态的因子（拒绝）、反向模式后端、设备数组。

相关：[[em]]、[[graph_adjoint]]、[[structure_scores]]、[[The Regulariser and the Loss]]
