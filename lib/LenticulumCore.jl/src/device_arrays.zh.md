# 设备数组存储

## 设备数组（Q7）

`device_arrays.jl` 持有因子代码调用的存储钩子，而非假定 `Array`：
`_device_leaf` 在一次调用的数值输入（参数、消息、观测）中找到第一个设备数组，`_on_device` 把主机常量放到它旁边，`_eye`、`_matrix` 与 `_vector`
在同一后端上分配。CPU 方法就是旧代码路径，所以 `Array` 输入给出与之前逐位相同的结果（Codex 对 Q4 的 99 个一维夹具操作的记录，以及会话对宽夹具 102 个操作的记录，`lib/Lenticulum.jl/test/support/wide_fixtures.jl`，对 `dev-danielb` 的 `7e6a6659`）。设备方法位于 `ext/LenticulumCoreGPUArraysCoreExt.jl`。

**设备上的稠密 SPD 代数。**一种按列切片、按右视方式更新的
Cholesky（`DeviceCholesky`）、按行切片的前代和回代、在同一后端上对恒等矩阵求解得到的逆，以及主元对数之和形式的对数行列式。只使用广播和视图实现，因此能在任何
GPUArrays 后端上运行；$n\times n$ 的分解需要 $O(n)$ 次
kernel 启动，另加每列一次主元读取（像 LAPACK 那样报告第一个非正主元）。因子维度较小，因此目标是在所有后端上正确，而不是追求速度。因子是
`DeviceCholesky`（`device_arrays.jl` 中：稠密下三角因子和 LAPACK 的 `info`），其求解经钩子 `_device_triangular_solve`，因此具有原生
kernel 的后端可以同时替换分解和求解。

**反向模式（Q53）。**Zygote 无法追踪会写入数组或调用
cuSOLVER 的分解和求解。`ext/LenticulumCoreGPUArraysCoreChainRulesExt.jl` 按
`SmallCholesky` 的约定给它们规则：分解的余切就是其下三角因子的余切，且
$\bar A = \operatorname{sym}(L^{-\top}\Phi(L^\top \bar L)L^{-1})$，$\Phi$ 是对角线减半的下三角部分，并折叠到实际读取的三角形上。`\`、`inv`、`logdet` 与 `_triangular_inverse` 返回 $L$ 的余切；`Symmetric` 的 `_matrix` 与 `_device_diag` 有规则，因为通用规则会逐元素索引；`_identity` 是常量。`_trace` 替代 `tr`，因为 tr 的伴随同样会逐元素索引。一切都是设备乘积或 kernel，所以规则对
JLArrays 和 CUDA 都成立。测试：`lib/Lenticulum.jl/test/device_gradients.jl`。

**CUDA（Q8）。**`ext/LenticulumCoreCUDAExt.jl`（弱依赖 CUDA）对
`CuMatrix{Float32}` 与 `CuMatrix{Float64}` 做到这一点：cuSOLVER 的
`potrf` 在上三角、cuBLAS 的 `trsm`。cuSOLVER 会报告非正主元，但不会报告 NaN 主元，而通用 kernel 会报告（与参考 LAPACK 的
`dpotrf2` 相同），所以扩展用一次归约检查因子的对角，使两条设备路径一致。CPU 路径不是这样：OpenBLAS 的 `potrf` 对含
NaN 的矩阵返回 `info = 0`（Mistral 的评审发现，LP-093），因此，含 NaN 的精度矩阵在设备分解中会失败，但在 CPU 分解中会通过。这一差异在
Q8 之前就已存在，目前保留不变。其他元素类型（对偶数、整数）保留通用 kernel。在 RTX 3080 上，从 n = 8 起，通用 kernel 的耗时是 CUDA 路径的 3–36
倍，只有在 n = 2 时更快（通用 kernel 为 38 µs，CUDA 路径为 48 µs；通用路径中的 NaN 检查占 13 µs；
`gpu/device_benchmarks.md`）。`test/cuda_ext.jl` 在随机正定、不定、奇异、NaN 和 Inf 矩阵上相互比较，并与 LAPACK 比较；该比较发现通用 kernel 把无穷主元对应的对角元素算成 Inf/√Inf = NaN，而 LAPACK 得到 Inf（已修复：主元设为其平方根）。包在 `Symmetric`、`Adjoint` 或 `Transpose` 包装中的设备矩阵在这些 kernel 之前先在设备上物化（LP-092；此前 CPU 回退的
`Matrix(M)` 会静默地把它复制到主机）。

**哪些操作显式转移到主机。**
- 谱决策（eigen、SVD：硬约束、`ExtendedGaussian`、平坦残差度量、扩散聚类积分）通过 `_host_spectral` 处理：将小矩阵复制一次到主机，在那里分解，再将结果转回输入的数组类型。被包装的设备矩阵（`Diagonal`、`Adjoint`）改为复制其底层存储数组（LP-092）。通用稠密逆 `_dense_inv` 也进行同样的主机往返（LP-114, LC-M5）：对主机副本执行 `inv`，与 CPU 相同；此前设备方法使用
  Cholesky 逆，因此会读取非对称矩阵的一个三角形。SPD 辅助器仍为
  `_symmetric_inv`（明确知道矩阵是 SPD 的调用点保留分解路径）。
- `_entry(A, i)` 通过单元素归约读取一个元素。它用于标量作为控制流或元数据的地方（根据计数分支、活动 regime 的集合、乘以分量的混合权重），`lib/*/src` 中有 57 个调用点。每次读取都会同步设备一次：虽然在所有后端上都正确，但会逐元素产生开销，因此循环遍历 regime 或求积节点时，每一项都需要一次同步。在 RTX 3080 上实测（Q8）：每次读取 5 µs，广播 kernel 为 7 µs，`dot` 为 15 µs，因此它们不在任何实测路径中占主导（`gpu/device_benchmarks.md`）。
- Poisson 似然的观测计数在主机上验证并计算对数阶乘（`loglikelihood_derivatives`，LP-092），因为 `_count` 的错误消息无法编译进
  kernel。

**在硬件上（Q8）。**`gpu/runtests.jl` 在 CUDA 上运行每个包的设备测试文件（文件从 `Main.LENTICULUM_DEVICE_ARRAY` 读取其设备数组类型，未设置时为
JLArray）；测试仅在本地运行（`gpu/check.sh` 可在最新的 `master` 上运行它们，也可按你的选择由每周定时器触发）。JLArrays 的 kernel 在 CPU 上运行，所以它接受混合主机和设备数组的广播；CUDA 不接受。第一次硬件运行发现了两个此类广播，而所有 JLArray 测试都已通过：`ScaleShiftFactor` 在没有信息时的消息（主机 `extended(nothing, …)` 与设备参数混合）和
`NonlinearFactor` 对差分 Jacobian 的秩清理（主机尺度与设备舍入界混合）；两者都已修复。对于维数不超过 256 的单因子，设备比
CPU 慢（`gpu/device_benchmarks.md`）。

**JLArrays 对 CUDA（Q21）。**每个测试环境都要求
JLArrays 0.5，但 ImplicitLayers 的环境也接受 0.4，因为 0.5 需要 KernelAbstractions 0.10，而
LinearSolve 经 SciMLSensitivity 仍限制在 0.9。DifferentiationInterfaceTest
0.11 将 JLArrays 限制在 0.3，因此该包不再进入任何测试环境：AD 矩阵的两个场景行改为与有限差分参考进行普通比较，如 LP-089。JLArrays 0.5 拒绝在设备数组上使用 BLAS 和 LAPACK。不过，其 kernel 仍在 CPU 上运行，因此广播中的主机数组在那里可以使用。每个包的 `runtests.jl` 都包含
`test/support/strict_jlarrays.jl`，其中定义了一个仅用于测试的
`Adapt.adapt_storage(::JLArrays.Adaptor, ::Array)` 方法；该方法会抛出异常，因此到达 JLArray
kernel 的主机数组会像在 CUDA 上一样失败。`gpu/jlarrays_vs_cuda.jl` 在两者上运行
22 个操作（JLArrays 0.5.0、CUDA 6.5.1、RTX 3080、关闭标量索引；`strict` 则加上钩子）：

| 操作 | JLArrays 0.5 | 带钩子 | CUDA |
|---|---|---|---|
| 设备 `.+`/`.*` 主机矩阵、向量或 `Bool` 矩阵 | 接受 | 拒绝 | 拒绝 |
| 设备矩阵 `*` 主机向量 | 接受 | 接受 | 拒绝 |
| `dot(device, host)` | 接受 | 接受 | 拒绝 |
| 设备 `*` 主机矩阵（任一侧）、`mul!` 进主机矩阵、`det`、标量索引 | 拒绝 | 拒绝 | 拒绝 |
| 设备 `Symmetric` 矩阵的 `isposdef`、`cholesky`、`eigen`、`inv`、`\` | 拒绝 | 拒绝 | 接受（cuSOLVER） |
| `copyto!` 来自主机、`Matrix(device)`、`hcat(device, host)`、`tr`、`diag`、视图乘设备矩阵、混合元素类型 | 接受 | 接受 | 接受 |

因此，矩阵向量乘积中的主机向量，以及设备向量与主机向量的 `dot`，仍只在
GPU 上暴露问题（`gpu/runtests.jl`）。JLArrays 拒绝 CUDA 通过 cuSOLVER 提供的分解，而库本来就会在设备上避开这些分解（`_precision_isproper`、设备 Cholesky）。有钩子时，全部七个包的设备文件通过（`gpu/runtests.jl` 的文件清单中将 `CuArray` 替换为
`JLArray`：25,265 通过、2 个预期失败、2026-11-26）。

钩子能捕获只有 CUDA 才能捕获的问题吗？为了检查，我们在运行时撤销了两项 LP-095 修复，
并让 Lenticulum 的 `device_inference.jl` 在 JLArrays 0.5 上分别带钩子和不带钩子各运行一次。撤销修复 2
（切换盘消息中缺失通道的主机占位符，随后在 BLAS 乘积中与设备块相遇）时，两种情形都产生 9 个错误：仅 0.5 就能捕获它。撤销修复 3
（`_switch_mixture_block` 中设备权重与主机对数权重块的广播）时，不带钩子有
2,520 个通过。带钩子时出现 6 个错误，位于 `plate_message_block_*` 夹具中，与 Q20 的
CUDA 运行显示的 6 个相同。脚本未保留；测试 "a host array in a device broadcast is
refused"（`test/device_arrays.jl`）在钩子缺失时失败。

**未做。**Eigen 和 SVD 没有设备算法。此处未测试穿过设备路径的 AD（Mycelium、MyceliumLearning 和 ImplicitLayers 的设备 AD 测试仍受
`LENTICULUM_DEVICE_TESTS` 控制，并在 `gpu/runtests.jl` 中于 CUDA 上运行）。VariationalDiffusion 的设备测试内联写在其 `runtests.jl` 中，只在 JLArrays 上运行。视图和 `SArray` 只检查值，不对结果的数组类型作限制。

**测试。**`test/support/device_matrix.jl` 在 `Array`、视图、`SArray`（维数至
4）与 `allowscalar(false)` 下的 Float64 和 Float32 `JLArray` 上运行每个包的元素类型夹具（以及 Lenticulum 的 M 步夹具），对照 `Array` 调用检查值，并在
`JLArray` 上检查结果的每个数值数组都是 `JLArray`（在 CUDA 上是
`CuArray`：`device_array()`）。Lenticulum 的宽夹具（维数 2 和 3、多个通道、对角和稠密噪声）在慢速层级运行（`test/device_wide.jl`）。

**困难。**一维夹具掩盖了三个缺陷，Mistral 更宽的夹具和探针显示出来（LP-092）：`Array(::Diagonal{<:JLArray})` 会逐元素索引，对设备数据广播一个会抛出异常的辅助器无法编译进 kernel，设备矩阵的 `Symmetric` 会静默走 CPU
路径。CPU 路径保持逐位相等，但耗时最多变为原来的 1.65 倍（基准测试，LP-092），完全由于类型推断退化：一个会给外层函数中的名称赋值的 `_host_spectral` 闭包（这会装箱该名称）、未经特化就传给 `_first_device` 的可变参数，以及
`_first_device` 中对异构元组的循环；还有 Mycelium 的 `_ClusterJoint`，现在已参数化，但会通过 `@nospecialize` 参数读取（`_batch_joint` 中的函数屏障）。传给 `_host_spectral` 的闭包使用新的局部名称；
`lib/Lenticulum.jl/test/lp092.jl` 检查这些路径的推断。

## Q20 设备消息路径

主机侧的混合选择和能量包装器组装通过 `_host_values` 一次传输下载数值工作数组。CPU 方法直接返回其参数。

Q48 让设备上的对角操作、跨步视图操作和嵌套包装的对称操作经设备物化（与主机 `_symmetric_part` 返回稠密结果一致）。直接对角对数行列式使用对角精度因子；对角求解和求逆在对角元为零时抛出 `SingularException`，并把主机右端移到设备上。存储发现还会沿 reshape、permute、reinterpret、
Hermitian、三角以及双对角和三对角包装追溯到父数组。
