# 设备数组存储

## 设备数组（Q7）

`device_arrays.jl` 持有因子代码调用的存储钩子，而非假定 `Array`：
`_device_leaf` 在一次调用的数值输入（参数、消息、
观测）中找到第一个设备数组，`_on_device` 把宿主常量放到它旁边，`_eye`、`_matrix` 与 `_vector`
在同一后端上分配。CPU 方法就是旧代码路径，所以 `Array` 输入给出与之前
逐位相同的结果（Codex 对 Q4 的 99 个一维夹具操作的记录，以及会话对
宽夹具 102 个操作的记录，`lib/Lenticulum.jl/test/support/wide_fixtures.jl`，
对 `dev-danielb` 的 `7e6a6659`）。设备方法住在 `ext/LenticulumCoreGPUArraysCoreExt.jl`。

**设备上的稠密 SPD 代数。**一个按列切片的右视
Cholesky（`DeviceCholesky`）、按行切片的
前代与回代、在同一后端上对恒等矩阵求解得到的逆，以及作为对角元
对数之和的对数行列式。只用广播与视图写成，所以在任何
GPUArrays 后端上都能跑；$n\times n$ 的分解是 $O(n)$ 次
kernel 启动加每列一次主元读取（像 LAPACK 那样报告第一个非正
主元）。因子维度小，所以这意在处处正确而非快速。因子是
`DeviceCholesky`（`device_arrays.jl` 中：稠密的下因子与 LAPACK 的 `info`），其
求解经钩子 `_device_triangular_solve`，所以有原生
kernel 的后端可以把两者都替换掉。

**反向模式（Q53）。**Zygote 无法跟随写入数组或调用
cuSOLVER 的分解与求解。`ext/LenticulumCoreGPUArraysCoreChainRulesExt.jl` 按
`SmallCholesky` 的约定给它们规则：分解的
余切是其下因子的余切，且
$\\bar A = \operatorname{sym}(L^{-\top}\Phi(L^\top \bar L)L^{-1})$，$\\Phi$ 是
对角取半的下三角，折叠到被读取的三角上。`\`、`inv`、`logdet` 与 `_triangular_inverse` 返回 $L$ 的
余切；`Symmetric` 的 `_matrix` 与 `_device_diag` 有
规则，因为通用规则逐元素索引；`_identity` 是常量。`_trace` 代替 `tr`，其伴随也
如此。一切都是设备乘积或 kernel，所以规则对
JLArrays 与 CUDA 都成立。测试：`lib/Lenticulum.jl/test/device_gradients.jl`。

**CUDA（Q8）。**`ext/LenticulumCoreCUDAExt.jl`（弱依赖 CUDA）对
`CuMatrix{Float32}` 与 `CuMatrix{Float64}` 做到这一点：cuSOLVER 的
`potrf` 在上三角、cuBLAS 的 `trsm`。cuSOLVER 报告非正
主元但不报告 NaN 的，而通用 kernel 会（与参考 LAPACK 的
`dpotrf2` 一样），所以扩展用一次归约检查因子的
对角，两条设备路径一致。CPU 路径不是这样：OpenBLAS 的 `potrf` 对含
NaN 的矩阵返回 `info = 0`（Mistral 的评审发现，LP-093），所以 NaN 精度
在设备分解上失败、在 CPU 上通过。该差异早于
Q8，保持原样。其他元素类型（对偶数、
整数）保留通用 kernel。在 RTX 3080 上，通用 kernel 从 n = 8 起慢 3–36
倍，只在 n = 2 更快（38 对 48 µs，其中 NaN 检查占 13 µs；
`gpu/device_benchmarks.md`）。`test/cuda_ext.jl` 把两者互比并与 LAPACK 在随机正定、
不定、奇异、NaN 与 Inf 矩阵上比较；该比较发现通用 kernel 把无穷主元的对角
条目算成 Inf/√Inf = NaN，而 LAPACK 给 Inf（已修复：主元设为其
平方根）。包在 `Symmetric`、`Adjoint` 或 `Transpose` 包装中的设备
矩阵在这些 kernel 之前先在设备上实体化（LP-092；此前 CPU 回退的
`Matrix(M)` 一言不发地把它拷到宿主）。

**显式列出哪些东西去宿主。**
- 谱决策（eigen、SVD：硬约束、`ExtendedGaussian`、平坦残差度量、
  扩散聚类积分）经 `_host_spectral`：把小矩阵拷一次到
  宿主，在那里分解，把结果放回输入的数组类型。被包装的设备
  矩阵（`Diagonal`、`Adjoint`）按其存储数组拷贝（LP-092）。一般的稠密逆 `_dense_inv` 走同样的
  宿主往返（LP-114, LC-M5）：它是宿主副本的 `inv`，如同 CPU 上；此前设备方法用
  Cholesky 逆，因而读了非对称矩阵的一个三角；SPD 辅助器保持
  `_symmetric_inv`（知道自己矩阵是 SPD 的调用点保留分解路径）。
- `_entry(A, i)` 经单元素归约读一个元素。它用于标量是
  控制流或元数据的地方（对计数的分支、活动体制的集合、乘以
  分量的混合权重），`lib/*/src` 中有 57 个调用点。每次读取是一次
  设备同步：在每个后端上都正确，但是逐元素的，所以对体制或求积
  节点的循环每项付一次同步。在 RTX 3080 上实测（Q8）：每次读取 5 µs，
  对广播 kernel 7 µs、`dot` 15 µs，所以它们在任何被测路径上都不占主导
  （`gpu/device_benchmarks.md`）。
- Poisson 似然的观测计数在宿主上验证并取对数阶乘
  （`loglikelihood_derivatives`，LP-092），因为 `_count` 的错误消息编译不进
  kernel。

**在硬件上（Q8）。**`gpu/runtests.jl` 在 CUDA 上运行每个包的设备测试
文件（文件从 `Main.LENTICULUM_DEVICE_ARRAY` 读其设备数组类型，未设时是
JLArray）；测试只在本地跑（`gpu/check.sh` 在最新的 `master` 上运行，愿意的话由每周定时器触发）。JLArrays 的 kernel 在 CPU 上运行，所以
它接受混合宿主与设备数组的广播；CUDA 不接受。第一次硬件运行发现了两个
所有 JLArray 测试都放过的此类广播：`ScaleShiftFactor` 无信息时的消息
（宿主 `extended(nothing, …)` 对设备参数）与
`NonlinearFactor` 对差分 Jacobian 的秩清理（宿主尺度对设备舍入界）；两者都已修复。对单因子直到维数 256，设备比
CPU 慢（`gpu/device_benchmarks.md`）。

**JLArrays 对 CUDA（Q21）。**除 ImplicitLayers 的环境外，每个测试环境要求
JLArrays 0.5（它也接受 0.4，因为 0.5 需要 KernelAbstractions 0.10，而
LinearSolve 经 SciMLSensitivity 仍限制在 0.9）。DifferentiationInterfaceTest
0.11 把 JLArrays 限在 0.3，所以它退出了每个测试环境：AD 矩阵的两行场景
改为对照有限差分参考的普通检查，如 LP-089。JLArrays 0.5 拒绝在设备数组上
用 BLAS 与 LAPACK。但其 kernel 仍在 CPU 上运行，所以广播里的宿主
数组在那里可行。每个包的 `runtests.jl` 都包含
`test/support/strict_jlarrays.jl`，一个测试专用的
`Adapt.adapt_storage(::JLArrays.Adaptor, ::Array)` 方法，它抛出，于是到达 JLArray
kernel 的宿主数组像在 CUDA 上那样失败。`gpu/jlarrays_vs_cuda.jl` 在两者上运行
22 个操作（JLArrays 0.5.0、CUDA 6.5.1、RTX 3080、关闭标量索引；`strict` 加上钩子）：

| 操作 | JLArrays 0.5 | 带钩子 | CUDA |
|---|---|---|---|
| 设备 `.+`/`.*` 宿主矩阵、向量或 `Bool` 矩阵 | 接受 | 拒绝 | 拒绝 |
| 设备矩阵 `*` 宿主向量 | 接受 | 接受 | 拒绝 |
| `dot(设备, 宿主)` | 接受 | 接受 | 拒绝 |
| 设备 `*` 宿主矩阵（任一侧）、`mul!` 进宿主矩阵、`det`、标量索引 | 拒绝 | 拒绝 | 拒绝 |
| 设备 `Symmetric` 矩阵的 `isposdef`、`cholesky`、`eigen`、`inv`、`\` | 拒绝 | 拒绝 | 接受（cuSOLVER） |
| `copyto!` 来自宿主、`Matrix(设备)`、`hcat(设备, 宿主)`、`tr`、`diag`、视图乘设备矩阵、混合元素类型 | 接受 | 接受 | 接受 |

所以矩阵-向量乘积中的宿主向量、设备与宿主向量的 `dot` 仍然只在
GPU 上显形（`gpu/runtests.jl`）。JLArrays 拒绝 CUDA 从 cuSOLVER 得到的分解，而库
本来就在设备上避开它们（`_precision_isproper`、设备 Cholesky）。钩子之下，全部
七个包的设备文件通过（`gpu/runtests.jl` 的文件清单把 `CuArray` 换成
`JLArray`：25,265 通过、2 失败、2026-11-26）。

钩子能抓住只有 CUDA 抓住的东西吗？为检查，两个 LP-095 的修复在运行时被撤销，
Lenticulum 的 `device_inference.jl` 在 JLArrays 0.5 上带与不带钩子各跑一遍。撤销修复 2
（切换盘子消息中缺席通道的宿主占位符，随后在 BLAS 乘积中遇设备块）两种
情形都给 9 个错误：0.5 单独就能抓住它。撤销修复 3
（`_switch_mixture_block` 中设备权重对宿主对数权重块的广播）不带钩子给
2,520 个通过。带钩子给 6 个错误，在 `plate_message_block_*` 夹具中，与 Q20 的
CUDA 运行显示的 6 个相同。脚本未保留；测试 "a host array in a device broadcast is
refused"（`test/device_arrays.jl`）在钩子缺失时失败。

**未做。**Eigen 与 SVD 没有设备算法。穿过设备路径的 AD 未在此测试
（Mycelium、MyceliumLearning 与 ImplicitLayers 的设备 AD 测试仍在
`LENTICULUM_DEVICE_TESTS` 之后，并在 `gpu/runtests.jl` 中跑在 CUDA 上）。VariationalDiffusion 的设备
测试内联在其 `runtests.jl` 中，只在 JLArrays 上运行。视图与 `SArray` 只检查
值；其结果的数组类型是自由的。

**测试。**`test/support/device_matrix.jl` 在 `Array`、视图、`SArray`（维数至
4）与 `allowscalar(false)` 下的 Float64 和 Float32 `JLArray` 上运行每个包的
元素类型夹具（以及 Lenticulum 的 M 步夹具），对照 `Array` 调用检查值，并在
`JLArray` 上检查结果的每个数值数组都是 `JLArray`（在 CUDA 上是
`CuArray`：`device_array()`）。Lenticulum 的宽夹具（维数 2 与 3、多个
通道、对角与稠密噪声）在慢档运行（`test/device_wide.jl`）。

**困难。**一维夹具掩盖了三个缺陷，Mistral 更宽的夹具与探针
显示出来（LP-092）：`Array(::Diagonal{<:JLArray})` 逐元素索引、一个会抛出异常的
辅助器对设备数据的广播编译不进 kernel、设备矩阵的 `Symmetric` 静默走了 CPU
路径。CPU 路径保持逐位相等但慢了最多 1.65 倍（基准测试，LP-092），全部由
推断退化造成：一个给外层函数名字赋值的 `_host_spectral` 闭包（它装箱了
该名字）、不经特化传给 `_first_device` 的 varargs、以及
`_first_device` 中对异构元组的循环；还有 Mycelium 的 `_ClusterJoint`，
现在参数化了，但经 `@nospecialize` 参数读取（`_batch_joint` 中的函数
屏障）。交给 `_host_spectral` 的闭包使用新鲜的局部名；
`lib/Lenticulum.jl/test/lp092.jl` 检查这些路径的推断。

## Q20 设备消息路径

宿主侧的混合选择与能量包装器的组装用 `_host_values` 以一次传输下载一个数值
工作数组。CPU 方法直接返回其参数。

Q48 让设备的对角、跨步视图与嵌套包装的对称操作经设备
实体化（与宿主 `_symmetric_part` 的稠密返回一致）。
直接的对角对数行列式用对角精度因子，对角
求解/求逆在零对角元上抛出 `SingularException` 并把宿主
右端移到设备上。存储的发现也穿过 reshape、permute、reinterpret、
Hermitian、三角与双/三对角包装跟随其父。
