#implementation

> 纯 Julia 的 Cholesky 分解、求解、求逆、对数行列式与三角求逆，面向小型 CPU `Float32`/`Float64` 矩阵，避免 OpenBLAS 争用。

> 来源：代码：`small_cholesky.jl`、`gaussian_belief.jl`、`device_arrays.jl`、`../ext/LenticulumCoreChainRulesCoreExt.jl`
>
> 待办：[[Backlog Done 2026-12|Q28]] · [[Thread Safety]] · [[LP-112 Findings of the review of Q10a|LP-112]] · [[LP-116 Findings of the reviews of Q28|LP-116]]

实现：`SmallCholesky{T}`、`_small_potrf_u!`、`_small_cholesky!`、`_small_cholesky`、`_small_cholesky_sym`、`_small_isposdef`、`_well_conditioned_cholesky`，以及纯 Julia 的 `\`、`ldiv!`、`inv`、`logdet`、`_triangular_inverse`、`_cholesky_pivots` 与 `_lower_matrix`，面向 CPU `_SmallFloat = Union{Float32,Float64}`，尺寸不超过 `_SMALL_CHOLESKY_MAX = 24` 的矩阵。

## 1. 为什么存在

在 Q10a（`bench/lapack_contention.jl`、`bench/parallel_flooding.jl`）中，即使设置 `BLAS.set_num_threads(1)`，将 flooding 扫掠并行到 8 核，加速比也只能接近 2×：OpenBLAS 的小型 LAPACK 例程（`potrf!`、`potrs!`、`potri!`、`trtri!`）的内部实现在 Julia 线程之间存在争用。在 8 线程、30 × 30 高斯网格、$d = 1$ 时，`potrf!`、`potri!` 和 `potrs!` 占了工作线程样本的一半以上（3,020 中的 1,705）；$d = 8$ 时约 45%。在单线程 Gibbs 扫掠中（`bench/gibbs_profile.jl`，$d = 2$），`cholesky` 占 8.1%，`_split_moments` 占 24.7%（每条消息都对同一精度执行三次 Cholesky 分解：`isproper`、`belief_mean`、`belief_cov`）。

## 2. 设计

### 因子类型

`SmallCholesky{T<:_SmallFloat}` 持有 `factors::Matrix{T}`（上三角 Cholesky 因子 $U$，其中 $U^\top U = A$ 存于上三角；严格下三角用作内部存储，其内容未指定）和 `info::Int`（成功时为 `0`，否则为第一个非正或 NaN 主元的索引（从 1 开始））。调用者使用 `.U`、`.L`、`\`、`ldiv!`、`inv`、`logdet`、`issuccess`、`_triangular_inverse`、`_lower_matrix` 和 `_cholesky_pivots`。

- **所有尺寸下都返回具体类型。**对每个 CPU `Matrix{T}` 与 `Symmetric{T,Matrix{T}}`（`T <: _SmallFloat`），`_chol`、`_precision_factor` 与 `_symmetric_cholesky` 在 `_SMALL_CHOLESKY_MAX` 阈值两侧均返回 `SmallCholesky{T}`。返回 `Union{SmallCholesky{T}, Cholesky{T,Matrix{T}}}` 会在传递或返回因子的调用点引入联合类型拆分，并导致 JET 回归。超过阈值时，`_small_potrf_u!` 调用 `cholesky!(Symmetric(A); check = false)` 写入同一个 `factors` 缓冲区，并扫描 `A[i, i] > 0` 直至 `info == 0 ? n : info - 1`，因此即使 OpenBLAS 接受 `NaN` 主元，也仍会报告首个失败索引；`\`、`ldiv!`、`inv` 与 `_triangular_inverse` 通过零分配的 `Cholesky(C.factors, 'U', C.info)` 视图委托（在 `_as_cholesky` 和 `inv` 中对 `Float64`/`Float32` 作具体分支，使 JET 检查不产生报告）。
- **上三角存储。**在 Julia 的列主序布局下，Cholesky-$U$ 的分解（`A[k, j] * A[k, i]`）、前代和回代（`U[k, j] * x[k]`）、单缓冲 SPD 求逆（上三角中的 `U⁻¹`，然后原地计算 `M * M'`，再作镜像以获得精确对称），以及下三角逆 `L⁻¹ = U⁻ᵀ`，其内层循环都以步长 1 连续访问内存。
- **未改动的路径与混合设备策略。**非 `_SmallFloat` 的 CPU 矩阵（ForwardDiff 对偶、`BigFloat`、`Complex`、`Rational`）留在 `LinearAlgebra.cholesky`。设备数组（`AbstractGPUArray`、`DeviceSubMatrix`、`DeviceWrapped`、设备 `Diagonal`）留在 `LenticulumCoreGPUArraysCoreExt` / `LenticulumCoreCUDAExt`（`DeviceCholesky`）。`SmallCholesky` 的 `\` 和 `ldiv!` 拒绝设备右端并抛出 `ArgumentError`（避免 GPU 标量索引），而 `_symmetric_solve(host_A, device_b)` 通过 `_on_device` 将 `A` 适配到 `b` 所在设备。
- **别名防护。**`ldiv!(C, b)` 通过 `_shares_storage` 拒绝底层存储与 `C.factors` 重叠的右端（迭代解包 `parent`，然后检查 `DenseArray` 的字节范围是否重叠，使视图、`vec`、`reshape` 和形状调整后数组的视图都能被检测到，而无需调用非公开的 `Base.mightalias`）。
- **`_symmetric_*` 中的对称与近奇异防护。**`_symmetric_solve` 与 `_symmetric_logdet` 在尝试 Cholesky 之前对普通 `Matrix` 输入检查 `LinearAlgebra.issymmetric(A)`（使矩形或不对称输入保持精确的 `A \ b` / `logdet(A)` 语义）。三个辅助器（`_symmetric_solve`、`_symmetric_logdet`、`_symmetric_inv`）都检查具有尺度不变性的 `_well_conditioned_cholesky(C, A)`（要求每个 $i$ 都满足 $U_{ii} > \sqrt{4n\,\varepsilon_T}\sqrt{A_{ii}}$），并在秩亏或严重病态时回退到 `A \ b` / `logdet(A)` / `Matrix(inv(Symmetric(A)))`（避免奇异矩阵舍入出微小正主元时错误地按 SPD 求解）。`_symmetric_inv` 在两条路径上都返回具体的 `Matrix{T}`。注意：如果调用者将一个恰好在原始值点对称的非结构化 `Matrix` 连同 $w \neq b$ 传给 `_symmetric_solve(A, b)`，Zygote 会对对称 Cholesky 分解求导（对称化非对角梯度），而 `Matrix{Dual}` 上的 ForwardDiff 走通用的 `A \ b` 回退；对称参数化的结果一致。
- **正定性检查与中点舍入。**`_small_isposdef` 与 `_precision_isproper` 对 $n \le 2$ 分配 0 字节，并对至 `_SMALL_CHOLESKY_MAX` 运行 `_small_potrf_u!`。$n = 2$ 处的 `_symmetrise_upper` 与 `_precision_isproper` 共享考虑符号的中点（同号元素使用 `a + (b - a) / 2`，异号元素使用 `(a + b) / 2`，在 `(floatmax, -floatmax)` 避免溢出，并保持相等次正规数的计算精确）与 `a12 / sqrt(a11)` 的主元算术，所以正定性检查与分解一致。`_symmetric_part` 保持 `A .+ (A' .- A) ./ 2`，与 `test/i18.jl` 逐位一致。
- **极端尺度与 NaN 主元。**`n == 1` 的求逆计算 `inv_u = inv(U[1, 1]); inv_u * inv_u`，求解计算 `(b[1] / u) / u`，避免在 `floatmax(T)` 附近平方时溢出，同时保留次正规数求逆时的溢出。主元检查使用 `s > zero(T)`，在 `_SMALL_CHOLESKY_MAX` 两侧都拒绝 `NaN` 和非正主元。
- **与 OpenBLAS 的数值差异。**纯 Julia 的求和与除法与 OpenBLAS 的分块内核在最后几个 ULP 上的舍入不同，因此 CPU 浮点输出可与 LAPACK 的最后几位不同；串行和线程运行执行相同的循环，并保持逐位相等。

### 实测的交叉阈值（`_SMALL_CHOLESKY_MAX = 24`）

在 AMD Ryzen 7 7800X3D 上实测（Julia 1.13.1、`BLAS.set_num_threads(1)`、比较 1 与 8 线程、采样维数 $d \in \{1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64\}$；下表为 Float64）：

| $d$ | `potrf` 1t (LAP/Jul) | `potrf` 8t (LAP/Jul) | `solve_v` 1t | `solve_v` 8t | `inv` 1t | `inv` 8t | `trtri` 1t | `trtri` 8t |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 56 / 15 ns | 164 / 9 ns | 89 / 14 ns | 326 / 10 ns | 71 / 13 ns | 278 / 13 ns | 34 / 14 ns | 15 / 13 ns |
| 2 | 62 / 14 ns | 183 / 8 ns | 99 / 20 ns | 331 / 11 ns | 82 / 13 ns | 317 / 11 ns | 79 / 18 ns | 195 / 31 ns |
| 8 | 194 / 108 ns | 256 / 39 ns | 161 / 98 ns | 391 / 36 ns | 336 / 187 ns | 447 / 63 ns | 245 / 168 ns | 253 / 58 ns |
| 16 | 654 / 364 ns | 559 / 223 ns | 313 / 201 ns | 489 / 36 ns | 1316 / 900 ns | 752 / 330 ns | 1050 / 877 ns | 449 / 235 ns |
| 24 | 1036 / 760 ns | 504 / 201 ns | 480 / 352 ns | 543 / 52 ns | 2687 / 2139 ns | 720 / 571 ns | 2486 / 2080 ns | 761 / 477 ns |
| 32 | 2014 / 1648 ns | 956 / 392 ns | 693 / 418 ns | 539 / 470 ns | 4542 / 4092 ns | 1145 / 770 ns | 4347 / 3481 ns | 1099 / 870 ns |
| 48 | 5652 / 3781 ns | 1062 / 739 ns | 1300 / 655 ns | 586 / 244 ns | 10194 / 11627 ns | 2137 / 1885 ns | 10176 / 8225 ns | 1713 / 1479 ns |

Float32 的单线程 `inv` 交叉点位于 $d = 24$（2392 与 2158 ns）和 $d = 32$（4084 与 4355 ns）之间。根据这些采样负载选择 `_SMALL_CHOLESKY_MAX = 24`，使纯 Julia 在到 $d = 24$ 为止的所有采样单右端项和求逆维数上耗时更短。矩阵右端 `C \ B`（`m = size(B, 2)`）在 `n <= 4 || (n <= 24 && m <= 24)` 时使用纯 Julia 计算，更宽的右端矩阵（`5 <= n <= 24` 且 `m > 24`，或 `n > 24`）则委托给 BLAS3 `trsm`。

## 3. 反向 AD（`LenticulumCoreChainRulesCoreExt`）

由于 `_small_potrf_u!`、`_small_potrs_*`、`_small_potri_u` 和 `_small_trtri_l` 会原地修改缓冲区，`LenticulumCoreChainRulesCoreExt` 为 `_small_cholesky_sym`、`_small_cholesky`（`Matrix` 和 `Symmetric`）、`\`、`inv`、`logdet`、`_triangular_inverse`、`_lower_matrix`、`_cholesky_pivots` 以及 `SmallCholesky` 上的 `getproperty` 定义解析的 `ChainRulesCore.rrule` 方法，并把 `_small_isposdef`、`_precision_isproper` 和 `_well_conditioned_cholesky` 标为 `@non_differentiable`。纯 Julia（$n \le 24$）和委托给 LAPACK（$n > 24$）的维数共用这些规则。分解的 pullback 对非活动的零/`nothing` 余切返回 `ZeroTangent()`；如果活动余切传到分解失败（`check = false`）的因子，则抛出 `PosDefException`。`_dense_cotangent` 展开结构化三角以及伴随/转置的 `Tangent`（包括空的 `Tangent{...}()`）；`\` 通过 `ProjectTo` 投影右端余切。

移除 `_chol`/`_improper_check` 上的 `try`/`catch` 和小 CPU 矩阵上的 LAPACK `dpotri`，还使 `Mycelium/test/ad_matrix.jl`（7 项）和 `Lenticulum/test/ad_matrix.jl`（9 项）中先前标为 `@test_broken` 的 16 行 Enzyme 和 Mooncake 测试得以运行。

## 4. `LenticulumCore` 之外接线的调用点

- `Mycelium`：`plates.jl`（`_ep_sites` 中的 `_small_cholesky!`、`_small_isposdef`）、`gaussian.jl`（`_ep_posdef`）、`overlay.jl`（`_symmetric_cholesky`）。
- `Lenticulum`：`constraint.jl`（`_block_moments_each` 与 `_linear_block_loop` 中的 `_small_cholesky!`）、`gaussian.jl`（`_split_moments` 现在使用 `LenticulumCore._mean_cov`，避免两次分解 $\Lambda$）、`switching.jl`（`switch_overlaps`）、`regime.jl`（`initialparameters`）。

## 5. 端到端测量（安静机器，2026-12-21，Ryzen 7 7800X3D）

- **多线程 flooding（`bench/parallel_flooding.jl`，8 线程，`BLAS.set_num_threads(1)`）：**8 线程的性能分析中 LAPACK 采样数为 0；在 $30 \times 30, d = 1$ 上，串行变化为 $72.7 \to 91.4$ sweeps/s，动态变化为 $118.1 \to 304.6$ sweeps/s（$1.62\times \to 3.33\times$，动态方案的速度变为优化前的 $2.58\times$）；在 $100 \times 100, d = 1$ 上，动态变化为 $9.30 \to 17.18$ sweeps/s（$1.91\times \to 2.94\times$）；在 $30 \times 30, d = 8$ 上，串行变化为 $32.0 \to 40.1$，动态变化为 $66.8 \to 123.3$ sweeps/s（$2.09\times \to 3.08\times$）。完整的 1/2/4/8 线程表见 `lib/Mycelium.jl/src/passing.md`。
- **单线程 Gibbs（`bench/gibbs_profile.jl`，$d = 2$）：**增量扫掠耗时下降：$0.57 \to 0.46\text{ ms}$（$T = 25$）、$1.15 \to 0.90\text{ ms}$（$T = 50$）、$2.24 \to 1.84\text{ ms}$（$T = 100$）、$4.54 \to 3.83\text{ ms}$（$T = 200$，与 Q27 相比），每个 $T$ 下字节数的相对变化均为 $-19\%$；$T = 200$ 时，`cholesky` 占样本的比例从 $8.1\%$ 降到 $0.0\%$，`_split_moments` 从 $20.1\%$ 降到 $10.3\%$。完整表见 `lib/Mycelium.jl/src/sampling.md`。

## 6. 测试

`lib/LenticulumCore.jl/test/small_cholesky.jl`（1,502 项断言）：在 $n \in \{0, 1, 2, 3, 4, 8, 16, 24, 25, 32\}$ 下，以 `Float64` 和 `Float32` 对随机 SPD 情形与 LAPACK 对照（值、对称性、有效三角部分、对称辅助器和不定矩阵的回退），并覆盖错误路径与极端尺度、$n = 1, 2$ 处的零分配正定性检查、包括 ForwardDiff 对偶的右端类型提升、在阈值两侧用非对称余切将 Zygote 规则与 ForwardDiff 对照、JET `@test_opt`、多线程逐位确定性，以及全部 Codex/Claude 评审回归测试（[[LP-116 Findings of the reviews of Q28|LP-116]]）。
