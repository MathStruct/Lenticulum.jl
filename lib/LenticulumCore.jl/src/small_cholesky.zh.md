#implementation

> 纯 Julia 的 Cholesky 分解、求解、求逆、对数行列式与三角求逆，面向小型 CPU `Float32`/`Float64` 矩阵，避开 OpenBLAS 争用。

> 来源：代码：`small_cholesky.jl`、`gaussian_belief.jl`、`device_arrays.jl`、`../ext/LenticulumCoreChainRulesCoreExt.jl`
>
> 待办：[[Backlog Done 2026-12|Q28]] · [[Thread Safety]] · [[LP-112 Findings of the review of Q10a|LP-112]] · [[LP-116 Findings of the reviews of Q28|LP-116]]

实现：`SmallCholesky{T}`、`_small_potrf_u!`、`_small_cholesky!`、`_small_cholesky`、`_small_cholesky_sym`、`_small_isposdef`、`_well_conditioned_cholesky`，以及纯 Julia 的 `\`、`ldiv!`、`inv`、`logdet`、`_triangular_inverse`、`_cholesky_pivots` 与 `_lower_matrix`，面向 CPU `_SmallFloat = Union{Float32,Float64}`、至 `_SMALL_CHOLESKY_MAX = 24` 的矩阵。

## 1. 为什么存在

Q10a 中（`bench/lapack_contention.jl`、`bench/parallel_flooding.jl`），即便 `BLAS.set_num_threads(1)`，把 flooding 扫掠多线程到 8 核也停在约 2×：OpenBLAS 的小 LAPACK 例程（`potrf!`、`potrs!`、`potri!`、`trtri!`）在 Julia 线程之间内部争用。8 线程、30 × 30 高斯网格、$d = 1$ 时，`potrf!`、`potri!` 与 `potrs!` 占了工作线程样本的一半以上（3,020 中的 1,705）；$d = 8$ 时约 45%。在单线程 Gibbs 扫掠中（`bench/gibbs_profile.jl`，$d = 2$），`cholesky` 占 8.1%、`_split_moments` 占 24.7%（每条消息对同一精度跑了三次 Cholesky 分解：`isproper`、`belief_mean`、`belief_cov`）。

## 2. 设计

### 因子类型

`SmallCholesky{T<:_SmallFloat}` 持有 `factors::Matrix{T}`（上三角的 Cholesky 因子 $U$，$U^\top U = A$ 存于上三角；严格下三角是内部存储、未指明）与 `info::Int`（成功为 `0`，否则是第一个非正或 NaN 主元的 1 基索引）。调用者使用 `.U`、`.L`、`\`、`ldiv!`、`inv`、`logdet`、`issuccess`、`_triangular_inverse`、`_lower_matrix` 与 `_cholesky_pivots`。

- **所有尺寸下都具体的返回类型。**对每个 CPU `Matrix{T}` 与 `Symmetric{T,Matrix{T}}`（`T <: _SmallFloat`），`_chol`、`_precision_factor` 与 `_symmetric_cholesky` 在 `_SMALL_CHOLESKY_MAX` 两侧都返回 `SmallCholesky{T}`。返回 `Union{SmallCholesky{T}, Cholesky{T,Matrix{T}}}` 会在传递或返回因子的调用点引入 union 拆分与 JET 回归。阈值之上，`_small_potrf_u!` 调用 `cholesky!(Symmetric(A); check = false)` 写进同一 `factors` 缓冲区，并扫描 `A[i, i] > 0` 直到 `info == 0 ? n : info - 1`，使 OpenBLAS 接受的 `NaN` 主元仍报告其第一个失败索引；`\`、`ldiv!`、`inv` 与 `_triangular_inverse` 经零分配的 `Cholesky(C.factors, 'U', C.info)` 视图委托（在 `_as_cholesky` 与 `inv` 中对 `Float64`/`Float32` 具体分支，使 JET 保持干净）。
- **上三角存储。**在 Julia 的列主序布局下，Cholesky-$U$ 的分解（`A[k, j] * A[k, i]`）、前代与回代（`U[k, j] * x[k]`）、单缓冲 SPD 求逆（上三角的 $U^{-1}$，然后原地的 $M * M'$，镜像以求精确对称）以及下三角逆 $L^{-1} = U^{-\top}$ 的内层循环都是步长 1 连续的。
- **未触碰的路径与混合设备策略。**非 `_SmallFloat` 的 CPU 矩阵（ForwardDiff 对偶、`BigFloat`、`Complex`、`Rational`）留在 `LinearAlgebra.cholesky`。设备数组（`AbstractGPUArray`、`DeviceSubMatrix`、`DeviceWrapped`、设备 `Diagonal`）留在 `LenticulumCoreGPUArraysCoreExt` / `LenticulumCoreCUDAExt`（`DeviceCholesky`）。`SmallCholesky` 的 `\` 与 `ldiv!` 对设备右端抛出 `ArgumentError`（避免 GPU 标量索引），而 `_symmetric_solve(host_A, device_b)` 经 `_on_device` 把 `A` 适配到 `b` 的设备上。
- **别名防护。**`ldiv!(C, b)` 经 `_shares_storage` 拒绝支撑存储与 `C.factors` 重叠的右端（迭代解包 `parent`，然后检查 `DenseArray` 的字节范围重叠，使视图、`vec`、`reshape` 与重塑数组的视图都被抓住，而无需调用非公开的 `Base.mightalias`）。
- **`_symmetric_*` 中的对称与近奇异防护。**`_symmetric_solve` 与 `_symmetric_logdet` 在尝试 Cholesky 之前对普通 `Matrix` 输入检查 `LinearAlgebra.issymmetric(A)`（使矩形或不对称输入保持精确的 `A \ b` / `logdet(A)` 语义）。三个辅助器（`_symmetric_solve`、`_symmetric_logdet`、`_symmetric_inv`）都检查尺度不变的 `_well_conditioned_cholesky(C, A)`（每个 $i$ 有 $U_{ii} > \sqrt{4n\,\\varepsilon_T}\sqrt{A_{ii}}$），在秩亏或严重病态的输入上回退到 `A \ b` / `logdet(A)` / `Matrix(inv(Symmetric(A)))`（避免奇异矩阵舍入到微小正主元时的假 SPD 求解）。`_symmetric_inv` 在两条路径上都返回具体的 `Matrix{T}`。注意：若调用者把一个恰好在原始点对称的非结构化 `Matrix` 连同 $w \neq b$ 传给 `_symmetric_solve(A, b)`，Zygote 微分对称的 Cholesky 分解（对称化非对角梯度），而 `Matrix{Dual}` 上的 ForwardDiff 走通用的 `A \ b` 回退；对称的参数化两者一致。
- **正定性检查与中点舍入。**`_small_isposdef` 与 `_precision_isproper` 对 $n \le 2$ 分配 0 字节，并对至 `_SMALL_CHOLESKY_MAX` 运行 `_small_potrf_u!`。$n = 2$ 处的 `_symmetrise_upper` 与 `_precision_isproper` 共享带符号的中点（同符号条目用 `a + (b - a) / 2`，异符号用 `(a + b) / 2`，在 `(floatmax, -floatmax)` 上避免溢出且保持相等的次正规精确）与 `a12 / sqrt(a11)` 的主元算术，所以正定性检查与分解一致。`_symmetric_part` 保持 `A .+ (A' .- A) ./ 2`，与 `test/i18.jl` 逐位一致。
- **极端尺度与 NaN 主元。**`n == 1` 的求逆计算 `inv_u = inv(U[1, 1]); inv_u * inv_u`，求解计算 `(b[1] / u) / u`，避免在 `floatmax(T)` 附近的平方溢出并保留次正规逆的溢出。主元检查用 `s > zero(T)`，在 `_SMALL_CHOLESKY_MAX` 两侧都同时拒绝 `NaN` 主元与非正主元。
- **与 OpenBLAS 的数值差异。**纯 Julia 的求和与除法的舍入与 OpenBLAS 的分块 kernel 在最后几个 ULP 上不同，所以 CPU 浮点输出可与 LAPACK 在最后几位上不同；串行与线程运行执行相同的循环、保持逐位相等。

### 实测的交叉阈值（`_SMALL_CHOLESKY_MAX = 24`）

在 AMD Ryzen 7 7800X3D 上实测（Julia 1.13.1、`BLAS.set_num_threads(1)`、1 对 8 线程、采样维数 $d \in \{1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64\}$；下表为 Float64）：

| $d$ | `potrf` 1t (LAP/Jul) | `potrf` 8t (LAP/Jul) | `solve_v` 1t | `solve_v` 8t | `inv` 1t | `inv` 8t | `trtri` 1t | `trtri` 8t |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 56 / 15 ns | 164 / 9 ns | 89 / 14 ns | 326 / 10 ns | 71 / 13 ns | 278 / 13 ns | 34 / 14 ns | 15 / 13 ns |
| 2 | 62 / 14 ns | 183 / 8 ns | 99 / 20 ns | 331 / 11 ns | 82 / 13 ns | 317 / 11 ns | 79 / 18 ns | 195 / 31 ns |
| 8 | 194 / 108 ns | 256 / 39 ns | 161 / 98 ns | 391 / 36 ns | 336 / 187 ns | 447 / 63 ns | 245 / 168 ns | 253 / 58 ns |
| 16 | 654 / 364 ns | 559 / 223 ns | 313 / 201 ns | 489 / 36 ns | 1316 / 900 ns | 752 / 330 ns | 1050 / 877 ns | 449 / 235 ns |
| 24 | 1036 / 760 ns | 504 / 201 ns | 480 / 352 ns | 543 / 52 ns | 2687 / 2139 ns | 720 / 571 ns | 2486 / 2080 ns | 761 / 477 ns |
| 32 | 2014 / 1648 ns | 956 / 392 ns | 693 / 418 ns | 539 / 470 ns | 4542 / 4092 ns | 1145 / 770 ns | 4347 / 3481 ns | 1099 / 870 ns |
| 48 | 5652 / 3781 ns | 1062 / 739 ns | 1300 / 655 ns | 586 / 244 ns | 10194 / 11627 ns | 2137 / 1885 ns | 10176 / 8225 ns | 1713 / 1479 ns |

Float32 的单线程 `inv` 交叉在 $d = 24$（2392 对 2158 ns）与 $d = 32$（4084 对 4355 ns）之间。`_SMALL_CHOLESKY_MAX = 24` 由这些采样负载选出，使纯 Julia 在所有采样的单右端与求逆维数上到 $d = 24$ 都领先。矩阵右端 `C \ B`（`m = size(B, 2)`）在 `n <= 4 || (n <= 24 && m <= 24)` 时跑纯 Julia，把更宽的右端矩阵（`5 <= n <= 24` 且 `m > 24`，或 `n > 24`）委托给 BLAS3 `trsm`。

## 3. 反向 AD（`LenticulumCoreChainRulesCoreExt`）

由于 `_small_potrf_u!`、`_small_potrs_*`、`_small_potri_u` 与 `_small_trtri_l` 就地改动缓冲区，`LenticulumCoreChainRulesCoreExt` 为 `_small_cholesky_sym`、`_small_cholesky`（`Matrix` 与 `Symmetric`）、`\`、`inv`、`logdet`、`_triangular_inverse`、`_lower_matrix`、`_cholesky_pivots` 与 `SmallCholesky` 上的 `getproperty` 定义了解析的 `ChainRulesCore.rrule` 方法，并把 `_small_isposdef`、`_precision_isproper` 与 `_well_conditioned_cholesky` 标为 `@non_differentiable`。纯 Julia（$n \le 24$）与委托 LAPACK（$n > 24$）的维数共享这些规则。分解 pullback 对非活动的零/`nothing` 余切返回 `ZeroTangent()`，活动余切到达失败的（`check = false`）因子时抛出 `PosDefException`；`_dense_cotangent` 拆开结构化三角与伴随/转置的 `Tangent`（含空的 `Tangent{...}()`）；`\` 经 `ProjectTo` 投影右端余切。

移除 `_chol`/`_improper_check` 上的 `try`/`catch` 与小 CPU 矩阵上的 LAPACK `dpotri` 还解除了 `Mycelium/test/ad_matrix.jl`（7 项）与 `Lenticulum/test/ad_matrix.jl`（9 项）中 16 项先前 `@test_broken` 的 Enzyme 与 Mooncake 行。

## 4. `LenticulumCore` 之外接线的调用点

- `Mycelium`：`plates.jl`（`_ep_sites` 中的 `_small_cholesky!`、`_small_isposdef`）、`gaussian.jl`（`_ep_posdef`）、`overlay.jl`（`_symmetric_cholesky`）。
- `Lenticulum`：`constraint.jl`（`_block_moments_each` 与 `_linear_block_loop` 中的 `_small_cholesky!`）、`gaussian.jl`（`_split_moments` 现用 `LenticulumCore._mean_cov` 避免两次分解 $\\Lambda$）、`switching.jl`（`switch_overlaps`）、`regime.jl`（`initialparameters`）。

## 5. 端到端测量（安静机器，2026-12-21，Ryzen 7 7800X3D）

- **线程化 flooding（`bench/parallel_flooding.jl`，8 线程，`BLAS.set_num_threads(1)`）：**8 线程 profile 上不再有 LAPACK 样本；在 $30 \times 30, d = 1$ 上，串行从 $72.7 \to 91.4$ sweeps/s、动态从 $118.1 \to 304.6$ sweeps/s（$1.62\times \to 3.33\times$，快 $2.58\times$）；在 $100 \times 100, d = 1$ 上，动态 $9.30 \to 17.18$ sweeps/s（$1.91\times \to 2.94\times$）；在 $30 \times 30, d = 8$ 上，串行 $32.0 \to 40.1$、动态 $66.8 \to 123.3$ sweeps/s（$2.09\times \to 3.08\times$）。完整的 1/2/4/8 线程表在 `lib/Mycelium.jl/src/passing.md`。
- **单线程 Gibbs（`bench/gibbs_profile.jl`，$d = 2$）：**增量扫掠降 $0.57 \to 0.46\text{ ms}$（$T = 25$）、$1.15 \to 0.90\text{ ms}$（$T = 50$）、$2.24 \to 1.84\text{ ms}$（$T = 100$）、$4.54 \to 3.83\text{ ms}$（$T = 200$，对 Q27），每个 $T$ 处字节 $-19\%$；$T = 200$ 时 `cholesky` 从样本的 $8.1\%$ 降到 $0.0\%$、`_split_moments` 从 $20.1\%$ 降到 $10.3\%$。完整表在 `lib/Mycelium.jl/src/sampling.md`。

## 6. 测试

`lib/LenticulumCore.jl/test/small_cholesky.jl`（1,502 项断言）：对 $n \in \{0, 1, 2, 3, 4, 8, 16, 24, 25, 32\}$、`Float64` 与 `Float32` 下的随机 SPD oracle 对照 LAPACK（值、对称性、活动三角、对称辅助器与不定回退）、错误路径与极端尺度、$n = 1, 2$ 处的零分配正定性检查、含 ForwardDiff 对偶的右端提升、阈值两侧非对称余切下 Zygote 规则对 ForwardDiff、JET `@test_opt`、多线程的逐位确定性，以及全部 Codex/Claude 评审回归（[[LP-116 Findings of the reviews of Q28|LP-116]]）。
