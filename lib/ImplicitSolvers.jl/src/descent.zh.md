#algorithm #implementation

> Newton 下降与信赖域方法在独立列上求根。每列有自己的步、收敛检验与求解报告。
>
> 来源：[[Shared Solver Layer]] D8–D11，Nocedal 与 Wright，《Numerical Optimization》（2006），算法 4.1 与定理 4.1，Moré 与 Sorensen，《Computing a Trust Region Step》（1983），Steihaug，《The Conjugate Gradient Method and Trust Regions in Large Scale Optimization》（1983）。代码：`lib/ImplicitSolvers.jl/src/descent.jl`。测试：`lib/ImplicitSolvers.jl/test/descent.jl`、`lib/ImplicitSolvers.jl/test/device.jl`。
>
> 文献：[[Bibliography#^nocedal2006numopt|Nocedal & Wright 2006]] · [[Bibliography#^more1983trustregion|Moré & Sorensen 1983]] · [[Bibliography#^steihaug1983cg|Steihaug 1983]]
>
> 理论（CT-ML wiki）：—

`solve_columns` 把未完成列的矩阵及其原始索引传给一个命名元组的回调。残差与尺度回调确立 D2 的界。调用者按需提供稳定性检验、逆 Jacobian 作用、merit 函数与二次模型。驱动器在各列之间共享求值，并让每列独立结束。其报告统计该列的每次残差求值，包括被拒绝的试探。零迭代预算仍会在初始点求值并检验残差。

当所提供的线性化稳定时，Newton 下降按残差范数回溯。它把阻尼减半直到
Armijo 检验通过或阻尼到达下界。此时采用第一个满足阻尼不超过阈值的更新。对于不稳定的列，则沿负残差方向走一步。单独的试探残差回调可在回溯期间丢弃模型状态。

信赖域方法最小化二次模型
$$
g^\top p + \tfrac12 p^\top H p,\qquad \lVert p\rVert\leq\Delta.
$$
稠密步通过特征分解和二分法求解 Moré–Sorensen 最优性条件。在困难情形下，它沿最低特征向量把移位解延拓到边界。对于设备上的 Hessian 和梯度，稠密分解使用主机存储并批量传输数据。Steihaug CG 使用数组后端上所提供的 Hessian 作用，在到达边界、出现负曲率或非有限曲率，或线性残差满足相对判据时停止。显式 `radius` 必须有限且为正。

二分法的未知量是位于最小特征值之上的移位 $s=\lambda+\lambda_{\min}$，所以分母 $(\lambda_i-\lambda_{\min})+s$
是非负项之和。若改用 $\lambda$ 本身，这些项会在极点附近相消，在 `Float32` 下曾出现上坡的步（LP-125, R1）。困难情形是指梯度在最低特征向量上完全没有分量；微小的分量给出微小的 $s$，二分法会以几何方式找到它。在下一个间隙附近，若 $s$ 已低于舍入分辨率，就不再搜索它，因为它可能小于最小可表示数：其余系数取 $s=0$，再根据梯度在最低特征向量上的分量，把步长补足到边界。在 $\lambda_{\min}=0$ 时，步是具有最小范数的最小化子。

当实际降幅与预测降幅之比低于 $1/4$ 时，把半径缩到步范数的四分之一。比值高于 $3/4$ 且步至少到达边界的 $99\%$ 时把半径加倍。比值高于 $10^{-4}$ 时接受该步。当预测降幅至多
$100\epsilon_a\max(|f|,1)$ 时，merit 函数值的舍入可以主导比值。此时若残差范数下降，就接受该试探。算术精度
$\epsilon_a$ 可以来自 merit 求值器，例如网络使用 Float32，而求解器坐标使用 Float64。半径低于
$10\epsilon_a(1+s)$（$s$ 为调用者的尺度）时求解器停止，因为进一步的进展低于该工作分辨率。只要残差仍超出容差，就报告为 `:stalled`，包括 Gauss–Newton 的非根极小点。

若试探点的残差不有限，则比值按 0 计：步被拒绝，半径缩到步的四分之一，所以迭代从关系未定义的区域退开（LP-085；P39 之前 VariationalDiffusion 的循环得到 NaN 比值，保留半径并反复尝试同一步，直到 `maxiters`）。若步本身不有限，试探残差也不有限，但该列会按下面的情形标记，因此以 `:nonfinite` 而非 `:stalled` 结束（Q40 评审）。若步、预测降幅或试探的 merit 函数值不有限，而试探残差有限，则根本没有比值：试探被拒绝，将*前一个*半径除以四，所以下一次试探不同，且从不存储非有限的半径（LP-114 IS-M2；NaN
merit 函数值曾让半径不变并重复同一试探，直到 `maxiters`）。仍无法摆脱这类试探的列，在半径达到下限或预算耗尽时报告 `:nonfinite`；普通拒绝则在那里停滞为 `:stalled`。

Steihaug CG 在到达边界、出现负曲率或非有限曲率时停止（LP-114 IS-M2：它返回至今累积的步——这是有限的截断 Steihaug 步，驱动器像评判任何其他步一样评判它；若没有完成任何迭代，则返回 NaN 步，驱动器将其按非有限步拒绝并报告 `:nonfinite`；Q40 的评审发现，它最初返回的零步会停滞为 `:stalled`），或在其线性残差满足相对判据时停止。边界延拓 $\tau$ 通过求解 $\lVert p+\tau d\rVert=\Delta$ 得到，并采用数值稳定的形式：$a\tau^2+b\tau+c$ 的正根在 $b\ge 0$ 时为 $c/q$，$b<0$ 时为 $q/a$，其中 $q=-(b+\operatorname{sign}(b) \sqrt{\operatorname{disc}})/2$，避免相减任何近乎相等的数（LP-114 IS-L3；普通二次公式在相消占主导时会丢失根，例如从紧挨边界的点得到 $\tau\approx 10^{-26}$）。零 $d$ 不提供方向，因此返回 $\tau=0$。

驱动器要求列相互独立，且信赖域模型为实值。调用者负责提供导数、选择 merit 函数，并定义稳定性的含义。根收敛以残差为判据，因此可以在不稳定的点报告收敛。Steihaug 步在由模型梯度生成的 Krylov 空间中搜索，可能漏掉与之正交的负曲率方向。

## 停止范数（Q58）

单一残差范数无法区分一个坐标上的舍入和另一个坐标上的误差。可选回调 `stopping_norms(U, R, cols)` 返回用于决策的范数，分别用于收敛检验、线搜索，以及在 merit 比值接近其舍入下限时替代该比值的比较。后两种用途与第一种同样重要：当一个坐标的舍入在 $\lVert r\rVert$ 中占主导时，其他坐标上的进展在其中不可见。容差及其尺度不变；报告仍记录 $\lVert r\rVert$，并可能显示一个已收敛列的该值高于界限；残差范数非有限的列则保留该范数。不提供回调时，所有决策仍像以前一样使用残差范数。VariationalDiffusion 的回调见 [[implicit]] §10。测试：`lib/ImplicitSolvers.jl/test/descent.jl`，"Q58 stopping norms"。

## 缓存接口（Q11b）

`init(ColumnRoots(problem, U0), alg; tol, maxiters)` 检查选项并保留问题；
`solve!(cache)` 即 `solve_columns`，每次调用返回新数组；`reinit!(cache; problem, U0)`
替换回调（同类型）或起点（同尺寸同元素类型）。驱动器自己的缓冲区不缓存：在对 VariationalDiffusion 查询的实测中，驱动器分配的字节不到一次查询的 0.2%，其余由回调分配（[[Solver Caches]]，C7，含数字）。下一步可以支持就地回调，条件是 VariationalDiffusion 的回调也改为就地形式。测试：`lib/ImplicitSolvers.jl/test/root_caches.jl` 的 "ColumnRoots"。

## 退化的稠密信赖域模型（LP-113）

空模型返回空步。零梯度且曲率半正定时返回零，与 Steihaug CG 一致。零空间位移的预测降幅为零。当预测降幅可忽略时，调用者切换到残差改进判据，因此即使模型没有提供移动的理由，任意位移也可能被接受。负曲率仍允许边界步。当移位上界溢出时，求解器沿负梯度方向取边界步，先缩放再归一化。`LP-113 IS-H2` 检查这些情形。

## 为什么不用 NonlinearSolve.jl（Q17）

这些列对应一个能量的驻点，而要找的是*极小点*。求根器会在任意根处停止。`bench/ecosystem/roots.jl` 第 3 部分（2026-12-28，Julia 1.12，CPU）：能量 $\sum_i(u_i^2-1)^2/4+u^\top Cu/2-x^\top u$，512 列，$x$ 与起点随机，所有列都使用精确 Hessian，界限为 $10^{-9}$，至多 200 步：

| | $n$ | 驻点 | 极小 | 每列求值 | 时间 | 分配 |
|---|---|---|---|---|---|---|
| `NewtonDescent` | 2 | 100 % | 100 % | 41 | 8 ms | 20 MB |
| `TrustRegion` | 2 | 100 % | 100 % | 9 | 22 ms | 52 MB |
| NonlinearSolve, Newton | 2 | 99 % | 50 % | 12 | 1.0 ms | 0.1 MB |
| NonlinearSolve, trust region | 2 | 83 % | 28 % | 16 | 3.5 ms | 0.1 MB |
| Optim, `NewtonTrustRegion` | 2 | 100 % | 100 % | 8 | 6 ms | 8 MB |
| Optim, `Newton` | 2 | 100 % | 100 % | 11 | 4 ms | 4 MB |
| Optim, `LBFGS` | 2 | 100 % | 100 % | 16 | 10 ms | 7 MB |
| `NewtonDescent` | 10 | 97 % | 97 % | 81 | 79 ms | 162 MB |
| `TrustRegion` | 10 | 100 % | 100 % | 13 | 215 ms | 228 MB |
| NonlinearSolve, Newton | 10 | 97 % | 67 % | 46 | 18 ms | 0.2 MB |
| NonlinearSolve, trust region | 10 | 10 % | 0 % | 92 | 242 ms | 0.2 MB |
| Optim, `NewtonTrustRegion` | 10 | 99 % | 99 % | 12 | 136 ms | 78 MB |
| Optim, `Newton` | 10 | 100 % | 100 % | 42 | 17 ms | 10 MB |
| Optim, `LBFGS` | 10 | 99 % | 99 % | 38 | 32 ms | 15 MB |

NonlinearSolve 的信赖域方法最小化 $\lVert F\rVert^2$，其中有些极小点并不是根；我们的方法直接以能量本身作为 merit 函数。

这里残差求值的成本几乎可以忽略，所以测得的时间主要反映驱动器的开销：我们的耗时是 NonlinearSolve 的 Newton 的 4 到 22 倍，因为回调会分配内存，且 `TrustRegion` 每列每步都要分解一个 Hessian。求值计数只统计残差（Optim 统计梯度），不统计能量或 Hessian；误差在 $10^{-8}$ 内的点即算作驻点。

## 为什么不用 Optim.jl（Q17）

Optim.jl 直接最小化能量。在这里，它在 99% 到 100% 的列中找到极小点，`TrustRegion` 则在 100% 的列中找到；它的信赖域所需的求值次数相当，而且在这台主机上**它更快，分配也更少**，单列时也一样（$n=10$：Optim 的信赖域方法为 0.33 ms，我们的方法为 0.39 ms；Optim 的 `Newton` 为 0.03 ms）。对于带 $h$ 个隐藏单元的能量（第 4 部分；512 列，$n=10$，单 BLAS 线程；所有列都达到极小点）：

| | $h$ | 每列求值 | 时间 | 分配 |
|---|---|---|---|---|
| `TrustRegion` | 256 | 7 | 213 ms | 232 MB |
| Optim, `NewtonTrustRegion` | 256 | 6 | 127 ms | 113 MB |
| Optim, `LBFGS` | 256 | 11 | 53 ms | 9 MB |
| `TrustRegion` | 2048 | 7 | 805 ms | 1034 MB |
| Optim, `NewtonTrustRegion` | 2048 | 6 | 537 ms | 598 MB |
| Optim, `LBFGS` | 2048 | 8 | 281 ms | 8 MB |

把所有列的残差一起求值，在这些规模下且单线程时仍弥补不了差距。仍保留自有求解器的原因是：

- 一次调用即可求所有未完成列的残差。Optim 每次只解一列，因此在设备上，每一步都需要为每一列启动一个核。预期这会让我们在 GPU 上更快，但**尚未测量**。
- `NewtonDescent` 不需要能量，只需要残差和一个线性方程组。
- 求解器的接口：每列一份报告，以及低精度的步（`precision`）。

如果主机上的能量计算廉价且列数很少，用 Optim 更合适。这里没有做过调优：我们的回调直接使用脚本中的回调，且会分配内存。批处理的有限内存方法不需要 Hessian；这只是一个设想，尚未在本库中试过。未比较：Optimization.jl、设备、Float32。
