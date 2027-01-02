#implementation

> 典范高斯信念、其矩访问器与正定性检查。

> 来源：代码：`gaussian_belief.jl`
>
> 理论：[[Gaussian Belief]] · [[Beliefs]] · [[Belief Algebra]]

实现：典范形式的高斯信念类型，$\mathcal{N}^{-1}(\eta, \Lambda)$，其中
$\Lambda = \Sigma^{-1}$、$\eta = \Lambda\mu$，及其访问器。

## 1. 文件里有什么

| 名称 | 是什么 |
|---|---|
| `GaussianBelief(η, Λ)`、`GaussianBelief(η, Λ, improper)` | 该类型；`Λ` 可以奇异（似然消息），`improper = true` 则无论舍入对 `Λ` 有什么影响，都声明它反常 |
| `Gaussian(μ, Σ)` | 由矩构造；`Σ` 必须正定 |
| `uninformative(n)` | $\eta = 0$、$\Lambda = 0$：汇聚的单位元 |
| `isproper`、`belief_mean`、`belief_cov`、`logpartition` | 要求信念正常，并如实说明 |
| `dimension` | 扩展所在包的 `dimension` |

## 2. 为什么在这里

它过去位于顶层 `Lenticulum` 包里，任何 `lib/` 包都无法访问它。因此，均衡与扩散因子即使能够计算高斯也只返回点，四条笔记记录了同样的障碍（[[The Equilibrium Family]] §5）。它于
2026 年 10 月搬到此处，紧邻其余五个信念类型。现在的分工是：

| 层 | 高斯代码 |
|---|---|
| `LenticulumCore`（`gaussian_belief.jl`） | 类型及其访问器 |
| `Mycelium`（`gaussian.jl`） | 消息规则：`combine`、密度、熵、距离、阻尼、`combine_with_overlap`；混合归约（`reduce_mixture`，自 P17 起） |
| `Lenticulum`（`beliefs.jl`） | 投影：`moment_match` 与 `kl_divergence` |

`Lenticulum` 重导出每个名字，因此用户代码无需改变。这次移动为
核心依赖添加了标准库 `LinearAlgebra`。

## 3. 随搬动而来的一个修复

`VariationalDiffusion` 与 `ImplicitLayers` 曾通过
`Mycelium.belief_mean` 读取先验的点——一个从未存在过的函数。该调用位于
`try` 块中，所以每个高斯先验都被静默视为没有点。现在它调用
`LenticulumCore.belief_mean`，高斯先验的均值成为锚点和热启动，如同文档所述。这在 VariationalDiffusion 的 "answers as beliefs" 测试集中测试。

相关：[[open_model]]、[[lib/Mycelium.jl/src/gaussian|gaussian]]、[[messages]]


## 设备数组（Q7）

设备的对角精度与协方差（自 2026-10-27 起）使用有限且为正的检查、逐元素除法和倒数，以及对数之和；对角的对数配分使用带类型的常数与逐元素二次型，在值与导数中保留 Float32。协方差的反向规则返回结构化的 `diag` 余切：当同一信念同时贡献矩项和方差项时，稠密的精度余切与 Zygote 中的直接对角读取冲突。解析规则是 $\bar\eta=\bar\mu/\lambda$、$\bar\lambda=-\bar\eta\,\mu$ 与
$\bar\lambda=-\operatorname{diag}(\bar\Sigma)/\lambda^2$，均逐元素计算。测试在
`lib/ImplicitLayers.jl/test/device_arrays.jl` 中将高斯图期望导数与闭式解和 CPU 参考比较。奇异的对角信念仍可作为似然，矩和密度请求会拒绝它们。

稠密的设备信念使用对切片进行广播的右视 Cholesky。一次主元归约读取用于报告第一个非正主元所需的值。前代与回代更新行切片与尾块。逆通过求解同一后端上的恒等矩阵得到，对数行列式对
Cholesky 主元的对数作归约。后端特定的实现可以特化内部
Cholesky 入口。稠密高斯分解不进行任何宿主矩阵传输。

`test/device_arrays.jl` 的默认测试在禁用标量索引的
JLArrays 上比较小型随机高斯系统和不定错误路径。秩判定的宿主谱边界见 `extended_gaussian.md`。硬件分解和稠密设备 AD 的覆盖范围与这些值测试分开。

## 批次 C 的图极性检查（2026-10-28）

一个使用高斯的设备因子暴露了 GPUArrays 与
LinearAlgebra/SparseArrays 之间的歧义：`isuninformative` 在整个设备支撑的
`Diagonal` 包装上作归约。GPUArraysCore 扩展现在直接检查其存储的对角向量和信息向量。这等价于检查完整的对角矩阵，并保持 CPU 行为不变。`Mycelium/test/graph_adjoint_devices.jl`
检查零、仅精度、仅信息的信念，然后在禁用标量索引下进行树和带环高斯调度重放。更早的仅终端设备高斯测试用例没有覆盖这个极性解析路径。

## 对称性被检查（2026-10-29，LP-019 第 3 项）

`Symmetric(M)` 只读一个三角，所以 `Gaussian(μ, [1 0.2; 10 1])` 被按
`[1 0.2; 0.2 1]` 接受，而同一矩阵作为精度通过了 `isproper`，尽管其对称部分的特征值是 −4.1 与 6.1。`Gaussian`、矩访问器背后的精度分解以及 `isproper` 现在首先检查 $\max|M - M^\top| \le \sqrt{\varepsilon_{\text{Float32}}}\,\max|M|$：舍入级的不对称（如
$A\Lambda A^\top$ 留下的）会通过。`GaussianBelief(η, Λ)` 本身仍接受任何方阵 `Λ`，因为它可以是似然；不对称矩阵只是不正常。测试在 `test/lp019.jl`。

评审后（2026-10-30）：$\sqrt{\varepsilon_{\text{Float32}}}$ 的容差仍放行了
`[1 0.9999; 1.0002 1]`——上三角为定，对称部分为不定。容差现在是元素类型的 $\sqrt\varepsilon$，且正定性检查与分解都使用对称部分 $M/2 + M^\top/2$（`_symmetric_part`；形式
$(M + M^\top)/2$ 在接近 floatmax 的条目上会溢出）。

第二次评审（2026-10-30）：容差又对所有元素类型恢复为
$\sqrt{\varepsilon_{\text{Float32}}}$。在基于对称部分判断正定性时，它只拒绝严重的不对称；依赖类型的容差曾在 ForwardDiff 对偶下变化，并拒绝了 LP-002 的有限差分伴随扰动。对称部分是 $M + (M^\top - M)/2$，对于对称的 $M$ 精确（次正规对角得以保留），且不会溢出。

## 声明的反常（2026-11-02）

`isproper` 过去只是对称部分的 `isposdef`，没有其他检查。以 $A^\top W A$ 构造的秩
$r < n$ 的精度经舍入后常常会成为正定矩阵。Mycelium 的混合乘积根据 `isproper` 判定分量是分布还是似然，而两种加权方式相差 $\tfrac12 \eta^\top \Lambda^{-1} \eta$；对于秩亏的 $\Lambda$，该差值是舍入噪声。切换因子曾通过把分量零空间特征值压到零以下来绕过这个问题（`switching.md` §6）。

第三个字段 `improper::Bool` 现在记录生产者已知的信息。`improper = true` 时
`isproper` 为 `false`，`belief_mean`、`belief_cov`、`logpartition` 及其他访问器拒绝该信念，不管特征值如何。默认为 `false`，此时其他行为不变：正常性仍根据 `Λ` 判断，因此一百多个既有构造不受影响。

该标志存活的地方：

- `Mycelium.combine` 仅在另一操作数的精度为零时保留它。两个反常的
  位点可以合成正常信念（对一个平面的两次秩一量测），因此与任何有信息的对象求和时，又恢复根据 `Λ` 判断。
- 阻尼丢弃它，理由同上。
- `stop_gradient`（ForwardDiff 扩展）保留它。

该标志是 `Bool` 字段而非类型参数，因此类型的参数、ChainRules 扩展的余切与设备分派都不变。`isproper` 被标记为不可微分。测试在 Mycelium 的
`test/overlap.jl`（"A declared-improper Gaussian is improper whatever the
rounding"）：该标志优先于舍入后仍能分解的精度；它只在与零精度汇聚时保留；混合乘积将声明的位点按似然加权，因此两个共用一个精度的位点相差精确的对数比。

该标志做不到的是：它无法让稠密 Float64 精度承载高于
$1/\epsilon$ 的条件数。在某个位点的零方向上弱于 $\epsilon\,\lambda_{\max}$ 的正常先验（2026-11-01 评审提出的情形）在两者合并时给出这样的精度，无论是否带标志都会失败。

## 每条消息的代价（2026-11-12，I18）

每条高斯消息都读取其输入的矩，因此这里的访问器每条消息都会运行好几次。三项改动让它们更便宜，而不改变任何结果：

- `_nearly_symmetric` 对稠密的 `Float32` 或 `Float64` 矩阵有循环方法，避免通用方法的两次拷贝（维数 2 处 72 → 34 ns）。只要某个
  `A[i,j] - A[j,i]` 为 NaN，就返回 false（NaN 条目、无穷对角条目、镜像位置上相等的无穷），通用方法则通过 `maximum` 得到 NaN。差值在元素类型中计算，与 `A - A'` 相同。
- `_symmetric_part` 是一次融合广播 `A .+ (A' .- A) ./ 2`：每元素的操作与之前相同，因此位完全相同，但只使用一个数组而不是三个（99 → 64 ns）。
- `_mean_cov(b)` 通过对 $\Lambda$ 的一次分解给出 `(belief_mean(b), belief_cov(b))`，而不是两次；关系因子的 `_moments`（Lenticulum 的 `gaussian.jl`）使用它（0.64 → 0.34 μs）。它只为由 `Array` 支撑的信念定义；其他信念（包括设备信念）则使用那两个函数。反向模式无法看到融合代码：ChainRules 规则调用那两个函数各自的规则（`rrule_via_ad`）并相加其余切，因此 Zygote 的梯度与之前相同。ForwardDiff 和 Enzyme 穿过融合代码，执行与那两个函数相同的操作。

时间来自一台机器，是 Chairmarks `@b` 的中位数（临时脚本，不在仓库中）。测试在 `test/i18.jl`：循环方法与通用方法在 6 000 个生成矩阵上对照，含
NaN、±Inf、带符号零、次正规与近阈值不对称；广播结果逐位一致；`_mean_cov` 的相等性、错误，以及其 Zygote 和 ForwardDiff 梯度均与那两个函数对照。对扫掠的影响见 Mycelium 的 `passing.md` 中的“I18 之后”。

## `_spd_inv`（P23，2026-11-16）

`_spd_inv(M, name)` 是 `inv(_chol(M, name))`，带 `_chol` 的检查与消息，并在
`LenticulumCoreChainRulesCoreExt` 中具有 rrule：Zygote 没有
`inv(::Cholesky)` 的规则。pullback 是 $-P^\top \bar P P^\top$ 的对称部分（$P = M^{-1}$），因为 `_chol` 分解 $(M + M^\top)/2$：只有
$M$ 的切量的对称部分到达结果。`Gaussian(μ, Σ)` 使用它，Lenticulum 在原先对 Cholesky 因子求逆的所有位置都使用它。同一扩展把
`_complement`（扩展高斯硬方向补空间的一组基）标记为不可微分。测试：Lenticulum 的 `test/zygote_cavity.jl`，使用非对称余切与 ForwardDiff 对照。


## 样本的矩（GH-21，2026-11-17）

`SampleBelief` 的 `belief_mean`/`belief_cov` 曾使用宿主 Float64 累加器和就地
`+=`，因此连均值都不可微分（ForwardDiff 下 `Float64(::Dual)` 的
MethodError，Zygote 下的改动错误），且 Float32 样本被加宽。现在改为纯归约：样本合成为一个矩阵（向量之向量或标量使用 `hcat`），均值为 `S * w`，且协方差为 `(X .* w') * X'`（$X = S .- m$），无权时权重的类型取自样本的浮点类型。两个后端都能穿过 cat、matmul 和广播求微分；无权 Float32 样本得到
Float32 矩，整数样本转换为浮点数。GPU 粒子矩未经验证（复现使用 CPU）；这里不会从 `AbstractArray` 签名推断设备支持。测试：`test/sample_moments.jl`
的 "GH-21"——针对矩阵列、向量之向量和标量，将梯度与闭式加权和核对，覆盖带权与无权情形以及标量类型。

## 元素类型（Q4）

数值输入类型取自参数元组的叶子与信念的数值字段。统一的样本权重采用样本的标量类型，包括一阶 ForwardDiff 对偶。有锚点时，数值零缓冲保留输入的数组族。稠密对称性验证仍在 Float64 中累积其最大值，以保留最初的接受测试，包括次正规极限。无输入的 `uninformative(n)` 便捷方法仍默认 Float64。

## 设备对角高斯的显示与归一化常数（LP-113）

设备支撑的对角精度显示其存储的对角向量。这避免了
CPU 显示路径的标量索引，同时保留对角表示。设备归一化常数采用浮点对数行列式的类型计算 2π 的对数，与
CPU 路径一致。`LP-113 LC-H3` 覆盖显示、整数对角输入与
Float32 输出。

## 不用 LAPACK 的小型 CPU Cholesky（Q28，2026-12-21）

对 `T <: Union{Float32,Float64}` 的 CPU `Matrix{T}` 与
`Symmetric{T,<:Matrix{T}}`，`_chol`、`_precision_factor`、`_improper_check` 与
`_precision_isproper` 现在经 `SmallCholesky{T}` 分派（`small_cholesky.jl`，[[small_cholesky]]）：纯 Julia 实现的 Cholesky 分解、求解、逆与对数行列式最高到 `_SMALL_CHOLESKY_MAX = 24`（超过 24 时在同一
`SmallCholesky{T}` 包装内委托给 LAPACK），对 $n \le 2$ 进行零分配正定性检查，且浮点精度路径上不使用 `try`/`catch`。ForwardDiff 对偶、`BigFloat`、`Complex`、
`Rational` 与设备数组保持既有路径。交叉点测量、条件数/对称守卫、AD 规则与测试见 [[small_cholesky]]。
