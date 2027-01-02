#implementation #derivation

> 精确的仿射高斯传输熵，以及分别标注的非线性估计。所有连续熵用 Lebesgue 坐标（LP-006）；仅有样本不提供密度。

> 来源：原始的变量替换计算，在 `../test/transport.jl` 中检查；代码：`transport.jl`、`generator.jl`。
>
> 理论（CT-ML wiki）：[Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## 律与 API（2026-10-27，LP-009）

对等维欧几里得空间之间的全局可微双射，$-\int p\log p$ 中的变量替换给出

$$
H(g_*p)=H(p)+\mathbb E_p[\log|\det J_g|].
$$

`AffineGenerator(A,b)` 是参数为 `(A,b)` 的 Lux 层。GeneratorFactor
必须使用恒等输入适配器。对于非退化的隐变量高斯信念，
`pushforward_entropy` 检查方阵非奇异的有限参数，并计算
$H(p)+\log|\det A|$。`pushforward` 返回协方差为
$A\Sigma A^\top$、均值为 $A\mu+b$ 的精确高斯。矩形与奇异映射在这些 Lebesgue 密度 API 上会抛出异常，尽管其现有的点/粒子传输仍可用。

分布博弈把 `y` 当作隐高斯，并要求输出先验 `π` 缺席或平凡。其映射能量为零、熵为 $H(g_*p)$、自由能为 $-H(g_*p)$。传入的输出信念会对输出作条件化，并需要另一条律；当前实现会抛出异常。
`local_free_energy` 对高斯输入消息使用同一律。这些是显式的无条件前向博弈，不是 GAN 似然，也不是逆生成器。较早的条件 Dirac 博弈保留其零值对与点约定。

`InvertibleGenerator(net,logabsdet)` 显式断言全局双射，包括任何 GeneratorFactor 输入适配器。调用者提供精确的 Jacobian 行列式绝对值的对数。局部行列式测试不能证明全局可逆。对于已知的非退化高斯源，`estimate_pushforward_entropy(...;rng,nsamples)`
将精确熵与 Monte Carlo Jacobian 期望相加，返回
`EntropyEstimate(value,standard_error,nsamples)`。它绝不会作为精确值进入 `entropy` 或 `free_energy`。每次抽取都要求有限的对数行列式。

Dirac 或有限支集律下的 Jacobian 期望本可以是有限的精确和。但这些源相对于 Lebesgue 是奇异的：把该和加到 Shannon
熵上算不出微分熵。这些 API 会拒绝它们。这里不提供无标注求积、有限差分 Jacobian 认证或来自粒子的熵。估计的标准误描述采样误差，不描述双射断言或 Jacobian
回调中的错误。

内建的 NoiseSource 采样器具有已知律 $N(0,I_d)$，因此其无条件
`entropy(f,TrivialBelief(),nothing,ps,st)` 为 $d(1+\log(2\pi))/2$，自由能为其相反数，与粒子数无关且不重新采样。没有传入信息的图求值使用同一常数。自定义采样器不提供律，因此无条件博弈熵仍会抛出异常。它们现有的固定 Dirac 博弈要求一个样本。来自粒子消息的图贡献保留原先的零约定；这些贡献不是完整的微分熵博弈。

## 检查与限制

`../test/transport.jl` 将仿射熵与推前结果同闭式高斯律比较，包括负行列式。公共检查器覆盖无输出条件化的高斯前向生成器博弈。奇异/矩形映射、非正常源、粒子与 Dirac 的微分熵以及输出条件化都会被拒绝。非线性 oracle 是全局双射
$g(z_1,z_2)=(z_1,\exp(cz_1)z_2)$，其对数行列式为 $cz_1$；估计的期望与标准误同高斯闭式结果比较。NoiseSource 的精确标准正态熵与对自定义未知律的拒绝独立于样本生成进行检查。其随机透镜不能作为公共检查器的确定性夹具；固定随机抽取下的一致性仍在 `conformance.jl` 中检查。

## Neon 评审的发现，已修复（Q44，LP-114）

**ADV-M5——源熵把 Float32 加宽、要求精确对称、并在设备上失败。**`_source_gaussian_entropy`
使用了 Float64 字面量 `log(2π)`、Julia 精确的
`issymmetric`，并直接调用 `logdet(Symmetric(Λ))`（JLArray 无法通过其 `Symmetric` 包装传入）。常数现在来自 core 的
`_log2π(typeof(logdet))`，因此 Float32 精度得到 Float32 熵；对称检查采用 core 对高斯精度的 `_nearly_symmetric` 约定（LP-019：接受舍入级不对称并使用其对称部分，拒绝严重不对称）；对数行列式则通过 core 的设备安全 `_symmetric_logdet(_symmetric_part(Λ))` 计算，在设备上调用
core 的设备 Cholesky。对于精确对称的 CPU 输入，值与之前逐位相同：对称矩阵的对称部分就是它自己。参考：单位精度矩阵、维数 2 时得到 `1 + log(2π)`（Float32 与 JLArray 上，`test/lp114.jl`）。

**ADV-L1-randn——熵估计器不管源一律以 Float64 抽取。**`estimate_pushforward_entropy`
无类型地调用 `randn(rng, n)`，因此 Float32 高斯会把
Float64 样本交给调用者的 Jacobian 回调。现在抽取类型采用源均值元素类型的原初类型（`stop_gradient` 剥离对偶），因此 Float32 源抽取
Float32 样本，AD 嵌套的源仍以其原初算术抽取。

证据：`scratch/q44-evidence/ANSWER.md`（ADV-M5-*、ADV-L1-randn）；两个修复都在
`test/lp114.jl` 中有回归测试。
