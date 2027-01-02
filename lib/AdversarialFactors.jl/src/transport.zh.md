#implementation #derivation

> 仿射高斯传输的精确熵，以及分别标注的非线性估计。所有连续熵都使用 Lebesgue 坐标（LP-006）；样本本身不提供密度。

> 来源：原创的变量替换计算，已在 `../test/transport.jl` 中核对；代码：`transport.jl`、`generator.jl`。
>
> 理论（CT-ML wiki）：[Variational Free Energy](https://mathstruct.org/CategoryTheory-ML-Wiki/Variational-Free-Energy)

## 定律与 API（2026-10-27，LP-009）

对于等维欧几里得空间之间的全局可微双射，在 $-\int p\log p$ 中作变量替换，可得

$$
H(g_*p)=H(p)+\mathbb E_p[\log|\det J_g|].
$$

`AffineGenerator(A,b)` 是参数为 `(A,b)` 的 Lux 层。GeneratorFactor 必须使用恒等输入适配器。对于作为可归一化分布而非似然的隐变量高斯信念，`pushforward_entropy` 检查所有参数是否有限，以及 $A$ 是否为非奇异方阵，并计算 $H(p)+\log|\det A|$。`pushforward` 返回协方差为 $A\Sigma A^\top$、均值为 $A\mu+b$ 的精确高斯分布。矩形与奇异映射在这些基于 Lebesgue 密度的 API 上会抛出异常，尽管其现有的点和粒子传输仍可用。

分布博弈把 `y` 作为隐变量高斯分布，并要求输出先验 `π` 缺失或平凡。其映射能量为零、熵为 $H(g_*p)$、自由能为 $-H(g_*p)$。传入的输出信念会引入输出条件，并需要另一个分布；这种情况会抛出异常。`local_free_energy` 对高斯输入消息使用同一分布。这些是显式的无条件前向博弈，不是 GAN 似然，也不是逆生成器。较早的条件 Dirac 博弈保留其零值二元组和点情形的约定。

`InvertibleGenerator(net,logabsdet)` 显式断言整个映射（包括任何 GeneratorFactor 输入适配器）是全局双射。调用者提供其精确的 Jacobian 行列式绝对值的对数。局部行列式测试不能证明全局可逆。对于已知的可归一化高斯源，`estimate_pushforward_entropy(...;rng,nsamples)` 将精确熵与 Monte Carlo Jacobian 期望相加，返回 `EntropyEstimate(value,standard_error,nsamples)`。它绝不会作为精确值进入 `entropy` 或 `free_energy`。每次抽取都要求有限的对数行列式。

Dirac 或有限支集分布下的 Jacobian 期望本可以是有限的精确和。但这些源分布相对于 Lebesgue 测度是奇异的：把该和加到 Shannon 熵上算不出微分熵。这些 API 会拒绝这些源。这里不提供无标注求积、通过有限差分得到的 Jacobian 认证，或从粒子计算熵的功能。估计的标准误描述采样误差，不描述双射断言或 Jacobian 回调中的错误。

内建的 NoiseSource 采样器具有已知分布 $N(0,I_d)$，因此其无条件 `entropy(f,TrivialBelief(),nothing,ps,st)` 为 $d(1+\log(2\pi))/2$，自由能为其相反数，与粒子数无关且不重新采样。没有传入信息的图求值使用同一常数。自定义采样器不提供分布信息，因此计算无条件博弈熵时仍会抛出异常。它们现有的固定 Dirac 博弈要求一个样本。来自粒子消息的图贡献保留原先的零约定；这些贡献不是完整的微分熵博弈。

## 检查与限制

`../test/transport.jl` 将仿射熵和推前结果与闭式高斯分布比较，包括负行列式情形。通用检查器覆盖无输出条件的高斯前向生成器博弈。奇异/矩形映射、不可归一化的源、粒子和 Dirac 情形的微分熵以及输出条件都会被拒绝。非线性 oracle 是全局双射 $g(z_1,z_2)=(z_1,\exp(cz_1)z_2)$，其对数行列式为 $cz_1$；估计的期望与标准误同高斯闭式结果比较。NoiseSource 在标准正态分布下的精确熵，以及对自定义未知分布的拒绝，二者都有独立于样本生成的检查。其随机透镜不能作为通用检查器的确定性测试夹具；固定抽取下的一致性测试仍保留在 `conformance.jl` 中。

## Neon 评审的发现，已修复（Q44，LP-114）

**ADV-M5——源熵计算会把 Float32 提升为 Float64、要求精确对称，并在设备上失败。**`_source_gaussian_entropy` 使用了 Float64 字面量 `log(2π)`、Julia 精确的 `issymmetric`，并直接调用 `logdet(Symmetric(Λ))`（`JLArray` 无法进入该 `Symmetric` 包装）。常数现在来自核心模块的 `_log2π(typeof(logdet))`，因此 Float32 精度下得到的熵也是 Float32；对称检查采用核心模块对高斯精度矩阵的 `_nearly_symmetric` 约定（LP-019：接受舍入误差级别的不对称并使用其对称部分，拒绝严重不对称）；对数行列式则通过核心模块中设备安全的 `_symmetric_logdet(_symmetric_part(Λ))` 计算，在设备上则调用核心模块的设备 Cholesky。对于精确对称的 CPU 输入，值与之前逐位相同：对称矩阵的对称部分就是它自己。参考：当精度矩阵为单位矩阵且维数为 2 时，得到 `1 + log(2π)`（分别在 Float32 和 JLArray 上，`test/lp114.jl`）。

**ADV-L1-randn——无论源的类型如何，熵估计器都以 Float64 抽样。**`estimate_pushforward_entropy` 调用 `randn(rng, n)` 时未指定类型，因此 Float32 高斯会把 Float64 样本交给调用者的 Jacobian 回调。现在按源均值元素类型的原始数值类型抽样（`stop_gradient` 会剥离对偶数），因此 Float32 源抽取 Float32 样本，AD 嵌套的源也按其原始数值类型抽取。

证据：`scratch/q44-evidence/ANSWER.md`（ADV-M5-*、ADV-L1-randn）；两项修复均由 `test/lp114.jl` 中的回归测试覆盖。
