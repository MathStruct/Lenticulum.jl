#implementation #derivation

> 精确的仿射高斯传输熵，以及分别标注的非线性估计。
> 所有连续熵用 Lebesgue 坐标（LP-006）；仅有样本不提供密度。

> 来源：原始的变量替换计算，在 `../test/transport.jl` 中检查；代码：`transport.jl`、`generator.jl`。
>
> 理论（CT-ML wiki）：[Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## 律与 API（2026-10-27，LP-009）

对等维欧几里得空间之间的全局可微双射，$-\\int p\log p$ 中的
变量替换给出

$$
H(g_*p)=H(p)+\mathbb E_p[\log|\det J_g|].
$$

`AffineGenerator(A,b)` 是参数为 `(A,b)` 的 Lux 层。GeneratorFactor
必须用恒等输入适配器。对正常的隐变量高斯信念，
`pushforward_entropy` 检查方阵非奇异的有限参数并计算
$H(p)+\log|\det A|$。`pushforward` 返回协方差为
$A\Sigma A^\top$、均值为 $A\mu+b$ 的精确高斯。矩形与
奇异映射在这些 Lebesgue 密度 API 上抛出异常，尽管其
既有的点/粒子搬运仍可用。

分布博弈把 `y` 当作隐高斯，要求输出先验 `π` 缺席/平凡。
它映射能量为零、熵为 $H(g_*p)$、自由能为 $-H(g_*p)$。
传入的输出信念会条件化输出、需要另一条律；它抛出异常。
`local_free_energy` 对高斯输入消息用同一律。这些是显式的
无条件前向博弈，不是 GAN 似然，也不是逆生成器。较早的
条件 Dirac 博弈保留其零对与点约定。

`InvertibleGenerator(net,logabsdet)` 显式断言全局双射，包括
任何 GeneratorFactor 输入适配器。调用者提供其精确的对数
Jacobian 行列式绝对值。局部的行列式测试不能证明全局可逆。对
已知的正常高斯源，`estimate_pushforward_entropy(...;rng,nsamples)`
把其精确熵加到 Monte Carlo Jacobian 期望上，返回
`EntropyEstimate(value,standard_error,nsamples)`。它绝不作为
精确值进入 `entropy` 或 `free_energy`。每次抽取都要求有限的对数
行列式。

Dirac 或有限支集律下的 Jacobian 期望本可以是有限的精确
和。但这些源相对 Lebesgue 是奇异的：把该和加到 Shannon
熵上算不出微分熵。这些 API 拒绝它们。不提供无标注的
求积、有限差分的 Jacobian 认证或来自粒子的熵。估计的
标准误描述采样误差，不描述错误的双射断言或 Jacobian
回调。

内建的 NoiseSource 采样器有已知的律 $N(0,I_d)$，所以其无条件
`entropy(f,TrivialBelief(),nothing,ps,st)` 是 $d(1+\log(2\pi))/2$，
自由能为其相反数，与粒子数无关且不重新采样。没有传入
信息的图求值用同一常数。自定义采样器不提供律，无条件博弈
熵继续抛出异常。它们既有的固定 Dirac 博弈要求一个
样本。来自粒子消息的图贡献保留原先的零约定；它们不是完整的
微分熵博弈。

## 检查与限制

`../test/transport.jl` 把仿射熵与推前对闭式
高斯律比较，含负的行列式。公共检查器覆盖无输出
条件化的高斯前向生成器博弈。奇异/矩形映射、反常
源、粒子与 Dirac 的微分熵、以及输出条件化都被拒绝。
非线性 oracle 是全局双射
$g(z_1,z_2)=(z_1,\exp(cz_1)z_2)$，其对数行列式是 $cz_1$；估计的
期望与标准误对高斯闭式检查。NoiseSource 的精确
标准正态熵与对自定义未知律的拒绝独立于样本生成
检查。其随机透镜不是公共检查器的确定性
夹具；其固定抽取一致性仍在 `conformance.jl` 中。

## Neon 评审的发现，已修复（Q44，LP-114）

**ADV-M5——源熵把 Float32 加宽、要求精确对称、并在设备上失败。**`_source_gaussian_entropy`
用了 Float64 字面量 `log(2π)`、Julia 精确的
`issymmetric`，并直接调用 `logdet(Symmetric(Λ))`（其 `Symmetric` 包装
JLArray 进不去）。常数现在来自 core 的
`_log2π(typeof(logdet))`，所以 Float32 精度给 Float32 熵；对称检查是 core 对
高斯精度的 `_nearly_symmetric` 约定（LP-019：舍入级的不对称
被接受并使用其对称部分，严重的不对称被拒绝）；对数行列式走 core 的
设备安全 `_symmetric_logdet(_symmetric_part(Λ))`，设备上取
core 的设备 Cholesky。对精确对称的 CPU 输入，值与之前
逐位相同：对称矩阵的对称部分就是它自己。参考：
恒等精度、维数 2 给 `1 + log(2π)`，在 Float32 与 JLArray 上
（`test/lp114.jl`）。

**ADV-L1-randn——熵估计器不管源一律以 Float64 抽取。**`estimate_pushforward_entropy`
无类型地抽 `randn(rng, n)`，所以 Float32 高斯把
Float64 样本交给调用者的 Jacobian 回调。抽取类型现在是源均值
元素类型的原始值（`stop_gradient` 剥离对偶），所以 Float32 源给
Float32 抽取，AD 嵌套的源仍以其原始算术抽取。

证据：`scratch/q44-evidence/ANSWER.md`（ADV-M5-*、ADV-L1-randn）；两个修复都在
`test/lp114.jl` 中有回归测试。
