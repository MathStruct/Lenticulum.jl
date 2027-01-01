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
| `GaussianBelief(η, Λ)`、`GaussianBelief(η, Λ, improper)` | 该类型；`Λ` 可以奇异（似然消息），`improper = true` 则不管舍入对 `Λ` 做了什么都说它反常 |
| `Gaussian(μ, Σ)` | 由矩构造；`Σ` 必须正定 |
| `uninformative(n)` | $\eta = 0$、$\Lambda = 0$：汇聚的单位元 |
| `isproper`、`belief_mean`、`belief_cov`、`logpartition` | 要求信念正常，并如实说明 |
| `dimension` | 扩展包的 `dimension` |

## 2. 为什么在这里

它过去住在顶层 `Lenticulum` 包里，任何 `lib/` 包都够不着。
于是平衡与扩散因子即便能算出高斯也返回点，四条笔记记下了同一堵墙（[[The Equilibrium Family]] §5）。它于
2026 年 10 月搬到此处，紧邻其余五个信念类型。现在的分工是：

| 层 | 高斯代码 |
|---|---|
| `LenticulumCore`（`gaussian_belief.jl`） | 类型及其访问器 |
| `Mycelium`（`gaussian.jl`） | 消息规则：`combine`、密度、熵、距离、阻尼、`combine_with_overlap`；混合归约（`reduce_mixture`，自 P17 起） |
| `Lenticulum`（`beliefs.jl`） | 投影：`moment_match` 与 `kl_divergence` |

`Lenticulum` 重导出每个名字，所以用户代码没有变。这次搬动给
core 依赖加上了标准库 `LinearAlgebra`。

## 3. 随搬动而来的一个修复

`VariationalDiffusion` 与 `ImplicitLayers` 曾经由
`Mycelium.belief_mean` 读取先验的点——一个从未存在过的函数。该调用坐在
`try` 块里，所以每个高斯先验都被静默当作没有点。现在它调用
`LenticulumCore.belief_mean`，高斯先验的均值成为锚与热启动，如同
文档所述。这在 VariationalDiffusion 的 "answers as beliefs" 测试集中测试。

相关：[[open_model]]、[[lib/Mycelium.jl/src/gaussian|gaussian]]、[[messages]]


## 设备数组（Q7）

设备的对角精度与协方差（自 2026-10-27 起）使用有限正检查、
逐元素除法与倒数、以及对数之和；对角的
对数配分用带类型的常数与逐元素二次型，在值与导数中保留 Float32。协方差的
反向规则返回结构化的 `diag` 余切：当同一信念同时贡献矩项与方差项时，
稠密的精度余切与 Zygote 中的直接对角读取冲突。解析
规则是 $\\bar\eta=\bar\mu/\lambda$、$\\bar\lambda=-\bar\eta\,\mu$ 与
$\\bar\lambda=-\operatorname{diag}(\bar\Sigma)/\lambda^2$，逐元素。测试在
`lib/ImplicitLayers.jl/test/device_arrays.jl` 中把高斯图期望导数与闭式
解及 CPU 参考比较。奇异的对角信念仍作为似然，矩与密度
请求拒绝它们。

稠密的设备信念用广播过切片的右视 Cholesky。
一次主元归约读取报告第一个非正主元所需的值。
前代与回代更新行切片与尾块。逆
对同一后端上的恒等矩阵求解，对数行列式归约
Cholesky 主元的对数。后端特定的实现可以特化内部
Cholesky 入口。稠密高斯分解不用
任何宿主矩阵转移。

`test/device_arrays.jl` 的默认测试在禁用标量索引的
JLArrays 上比较小型随机高斯系统与不定错误路径。
秩判定的宿主谱边界见 `extended_gaussian.md`。
硬件分解与稠密设备 AD 覆盖与这些
值测试分开。

## 批次 C 的图极性检查（2026-10-28）

一个消费高斯的设备因子暴露了 GPUArrays 与
LinearAlgebra/SparseArrays 之间的歧义：`isuninformative` 对整个设备支撑的
`Diagonal` 包装归约。GPUArraysCore 扩展现在直接检查其存储的对角
与信息向量。这等价于检查完整的对角
矩阵，并保持 CPU 行为不变。`Mycelium/test/graph_adjoint_devices.jl`
检查零/仅精度/仅信息的信念，然后在禁用标量索引下做树/带环高斯
调度重放。更早的仅终端设备
高斯夹具没有练习这个极性解析路径。

## 对称性被检查（2026-10-29，LP-019 第 3 项）

`Symmetric(M)` 只读一个三角，所以 `Gaussian(μ, [1 0.2; 10 1])` 被当作
`[1 0.2; 0.2 1]` 接受，而同一矩阵作为精度通过了 `isproper`，尽管其对称
部分的特征值是 −4.1 与 6.1。`Gaussian`、矩访问器背后的
精度分解以及 `isproper` 现在先检查 $\\max|M - M^\top| \le \sqrt{\\varepsilon_{\text{Float32}}}\\,\\max|M|$：舍入级的不对称（如
$A\Lambda A^\top$ 留下的）通过。`GaussianBelief(η, Λ)` 本身仍接受任何方阵 `Λ`，因为它可以是似然；不对称的只是不正常。测试在 `test/lp019.jl`。

评审后（2026-10-30）：$\\sqrt{\\varepsilon_{\text{Float32}}}$ 的容差仍放行了
`[1 0.9999; 1.0002 1]`——上三角定、对称部分不定。容差
现在是元素类型的 $\\sqrt\\varepsilon$，且定性检查与
分解都用对称部分 $M/2 + M^\top/2$（`_symmetric_part`；形式
$(M + M^\top)/2$ 对接近 floatmax 的条目溢出）。

第二次评审（2026-10-30）：容差对每个元素类型又回到
$\\sqrt{\\varepsilon_{\text{Float32}}}$。在以对称部分判定的前提下它只拒绝严重
的不对称，且依赖类型的容差曾在 ForwardDiff 对偶下变化并拒绝了 LP-002 的
有限差分伴随扰动。对称部分是 $M + (M^\top - M)/2$，对对称的 $M$ 精确（次正规对角存活）且不溢出。

## 声明的反常（2026-11-02）

`isproper` 过去只是对称部分的 `isposdef`。以 $A^\top W A$ 构造的秩
$r < n$ 的精度经舍入后常常就是正定的。Mycelium 的混合
乘积以 `isproper` 判定分量是分布还是似然，而两种
加权相差 $\\tfrac12 \eta^\top \Lambda^{-1} \eta$，对秩亏的 $\Lambda$ 这是舍入噪声。切换
因子曾通过把分量零空间特征值压到零以下绕过这一点
（`switching.md` §6）。

第三个字段 `improper::Bool` 现在承载生产者知道的东西。`improper = true` 时
`isproper` 为 `false`，`belief_mean`、`belief_cov`、`logpartition` 及其他访问器
拒绝该信念，不管特征值如何。默认是 `false`，那时什么
都不变：正常性仍从 `Λ` 读出，所以一百多个既有构造不受
影响。

该标志存活的地方：

- `Mycelium.combine` 只当另一操作数的精度为零时保留它。两个反常的
  site 可以合成正常信念（对一个平面的两次秩一量测），所以与任何有
  信息的东西之和回到从 `Λ` 读出。
- 阻尼丢弃它，理由同上。
- `stop_gradient`（ForwardDiff 扩展）保留它。

该标志是 `Bool` 字段而非类型参数，所以类型的参数、ChainRules 扩展的
余切与设备分派都不变。`isproper` 被标记为不可微分。测试在 Mycelium 的
`test/overlap.jl`（"A declared-improper Gaussian is improper whatever the
rounding"）：标志压过舍入后能分解的精度；它只在配零精度时活过汇聚；混合
乘积把声明的 site 按似然加权，所以两个共用一个精度的 site 相差精确的对数比。

该标志做不到的：它无法让稠密 Float64 精度承载高于
$1/\epsilon$ 的条件数。沿某个 site 零方向弱于 $\epsilon\,\lambda_{\max}$ 的正常
先验（2026-11-01 评审提出的情形）在两者合并时给出这样的精度，带不带
标志都失败。

## 每条消息的代价（2026-11-12，I18）

每条高斯消息都读其输入的矩，所以这里的访问器每条消息跑好几次。
三项改动让它们更便宜而不改变任何结果：

- `_nearly_symmetric` 对稠密的 `Float32` 或 `Float64` 矩阵有循环方法，
  不做通用方法的两次拷贝（维数 2 处 72 → 34 ns）。只要某个
  `A[i,j] - A[j,i]` 是 NaN 就返回 false（NaN 条目、无穷对角条目、镜像
  位置上相等的无穷），通用方法从 `maximum` 得到 NaN。差在
  元素类型中取，如同 `A - A'` 那样。
- `_symmetric_part` 是一次融合广播 `A .+ (A' .- A) ./ 2`：每元素
  与之前相同的操作，所以相同的位，但一个数组而非三个（99 → 64 ns）。
- `_mean_cov(b)` 由 $\Lambda$ 的一次分解给出 `(belief_mean(b), belief_cov(b))` 而非
  两次；关系因子的 `_moments`（Lenticulum 的 `gaussian.jl`）用它（0.64 → 0.34 μs）。它只为 `Array` 支撑的信念定义；其余的（设备
  的在其中）走那两个函数。反向模式看不见融合代码：ChainRules 规则
  调用那两个函数的规则（`rrule_via_ad`）并加其余切，所以 Zygote 的梯度
  与之前相同。ForwardDiff 与 Enzyme 穿过融合代码，与那两个
  函数相同的操作。

时间来自一台机器，Chairmarks `@b` 的中位数（临时脚本，不在仓库中）。
测试在 `test/i18.jl`：循环对通用方法在 6 000 个生成矩阵上，含
NaN、±Inf、带符号零、次正规与近阈值不对称；广播逐位
一致；`_mean_cov` 的相等性、其错误、其 Zygote 与 ForwardDiff 梯度对那两个
函数。对扫掠的影响在 Mycelium 的 `passing.md` 的 "After I18"。

## `_spd_inv`（P23，2026-11-16）

`_spd_inv(M, name)` 是 `inv(_chol(M, name))`，带 `_chol` 的检查与消息，并在
`LenticulumCoreChainRulesCoreExt` 中有 rrule：Zygote 没有
`inv(::Cholesky)` 的规则。pullback 是 $-P^\top \bar P P^\top$ 的对称部分
（$P = M^{-1}$），因为 `_chol` 分解 $(M + M^\top)/2$：只有
$M$ 切量的对称部分到达结果。`Gaussian(μ, Σ)` 用它，Lenticulum 在
原先对 Cholesky 因子求逆的地方都用它。同一扩展把
`_complement`（扩展高斯硬方向补空间的一组基）标记为不可
微分。测试：Lenticulum 的 `test/zygote_cavity.jl`，以非对称余切
对 ForwardDiff。


## 样本的矩（GH-21，2026-11-17）

`SampleBelief` 的 `belief_mean`/`belief_cov` 曾是宿主 Float64 累加器配就地
`+=`，所以连均值都不可微分（ForwardDiff 下 `Float64(::Dual)` 的
MethodError，Zygote 下的改动错误），且 Float32 样本被加宽。现在是纯
归约：样本合成一个矩阵（向量之向量或标量用 `hcat`），均值 `S * w`、
协方差 `(X .* w') * X'`（$X = S .- m$），无权时权重的类型取自样本的浮点
类型。两个后端都穿过 cat、matmul 与广播求微分；无权 Float32 样本给
Float32 矩，整数样本被浮点化。GPU 粒子矩未验证（复现是 CPU 的）；这里
没有从 `AbstractArray` 签名推断设备支持。测试：`test/sample_moments.jl`
的 "GH-21"——对矩阵列、向量之向量与标量的闭式加权和核对梯度，带权
与无权，以及标量类型。

## 元素类型（Q4）

数值输入类型取自参数元组的叶子与信念的数值
字段。一致的样本权重取样本的标量类型，包括
一阶 ForwardDiff 对偶。有锚时数值零缓冲保留输入的
数组族。稠密对称性验证仍在 Float64 中累
积其最大值，以保住最初的接受测试，包括次正规
极限。无输入的 `uninformative(n)` 便捷方法仍默认 Float64。

## 设备对角高斯的显示与归一化常数（LP-113）

设备支撑的对角精度显示其存储的对角向量。这避免了
CPU 显示路径的标量索引，同时保留对角表示。设备
归一化常数用浮点对数行列式的类型取 2π 的对数，与
CPU 路径一致。`LP-113 LC-H3` 覆盖显示、整数对角输入与
Float32 输出。

## 不用 LAPACK 的小型 CPU Cholesky（Q28，2026-12-21）

对 `T <: Union{Float32,Float64}` 的 CPU `Matrix{T}` 与
`Symmetric{T,<:Matrix{T}}`，`_chol`、`_precision_factor`、`_improper_check` 与
`_precision_isproper` 现在经 `SmallCholesky{T}` 分派
（`small_cholesky.jl`，[[small_cholesky]]）：纯 Julia 的 Cholesky 分解、
求解、逆与对数行列式直到 `_SMALL_CHOLESKY_MAX = 24`（超过 24 在同一
`SmallCholesky{T}` 包装内委托 LAPACK），$n \le 2$ 的零分配正定性检查，且
浮点精度路径上没有 `try`/`catch`。ForwardDiff 对偶、`BigFloat`、`Complex`、
`Rational` 与设备数组保持既有路径。交叉测量、条件数/对称
守卫、AD 规则与测试见 [[small_cholesky]]。
