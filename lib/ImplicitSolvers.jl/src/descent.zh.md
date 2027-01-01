#algorithm #implementation

> Newton 下降与信赖域方法在独立列上求根。每列有自己的步、收敛检验与求解报告。
>
> 来源：[[Shared Solver Layer]] D8–D11，Nocedal 与 Wright，《Numerical Optimization》（2006），算法 4.1 与定理 4.1，Moré 与 Sorensen，《Computing a Trust Region Step》（1983），Steihaug，《The Conjugate Gradient Method and Trust Regions in Large Scale Optimization》（1983）。代码：`lib/ImplicitSolvers.jl/src/descent.jl`。测试：`lib/ImplicitSolvers.jl/test/descent.jl`、`lib/ImplicitSolvers.jl/test/device.jl`。
>
> 文献：[[Bibliography#^nocedal2006numopt|Nocedal & Wright 2006]] · [[Bibliography#^more1983trustregion|Moré & Sorensen 1983]] · [[Bibliography#^steihaug1983cg|Steihaug 1983]]
>
> 理论（CT-ML wiki）：—

`solve_columns` 把未完成列的矩阵及其原始索引传给
一个命名元组的回调。残差与尺度回调确立 D2 的界。调用者按需提供
稳定性检验、逆 Jacobian 作用、效益函数
与二次模型。驱动器在各列之间共享求值，并让每列独立退役。其
报告对该列计数每次残差求值，包括被拒绝的试探。零迭代预算
仍会在初始点求值并检验残差。

当所给的线性化稳定时，Newton 下降按残差范数回溯。它把阻尼减半直到
Armijo 检验通过或阻尼到达下界。后一种情形它取阻尼阈值及以下
的第一次更新。不稳定的列沿负残差走一步。单独的试探残差回调可在
回溯期间丢弃模型状态。

信赖域方法最小化二次模型
$$
g^\top p + \tfrac12 p^\top H p,\qquad \lVert p\rVert\leq\Delta.
$$
稠密步用特征分解与对 Moré–Sorensen 最优性条件的二分。
在 hard case 中它沿最低特征向量把移位解延拓到边界。稠密分解对
设备的 Hessian 与梯度用宿主存储加批量传输。Steihaug CG 用数组
后端上所给的 Hessian 作用，在边界、负或非有限曲率、或其线性残差满足
相对判据时停止。显式 `radius` 必须有限且为正。

二分的未知量是最小特征值之上的移位 $s=\lambda+\lambda_{\min}$，所以分母 $(\lambda_i-\lambda_{\min})+s$
是非负项之和。用 $\\lambda$ 本身它们会在极点附近相消，`Float32` 的步曾
上坡（LP-125, R1）。hard case 是梯度沿最低特征向量完全
没有分量；微小分量给出微小的 $s$，二分以几何方式找到它。当 $s$ 低于舍入、挨着下一个间隙时不找
它，因为它可能比最小数还小：其余系数取 $s=0$，步沿
最低特征向量方向按梯度分量补到边界。
在 $\\lambda_{\min}=0$ 时步是最小范数的最小化子。

实际降幅与预测降幅之比在低于 $1/4$ 时把半径缩到步范数的
四分之一。高于 $3/4$ 且步到达边界的 $99\%$ 以上时把半径加倍。比值高于 $10^{-4}$ 接受
该步。当预测降幅至多
$100\\epsilon_a\max(|f|,1)$ 时，效益的舍入可以主导比值。此时残差范数的
下降即接受该试探。算术 epsilon
$\\epsilon_a$ 可以来自效益求值器，例如 Float32 网络配 Float64 的求解器坐标。半径低于
$10\\epsilon_a(1+s)$（$s$ 为调用者的尺度）时求解器停止，因为进一步
的进展低于该工作分辨率。残差仍在容差之外时报告为 `:stalled`，包括 Gauss–Newton 的非根极小点。

试探点残差不有限时按比值
0 计：步被拒绝、半径缩到步的四分之一，所以迭代从关系未定义的区域
退开（LP-085；P39 之前 VariationalDiffusion 的循环得到 NaN 比值、保留
半径并反复试同一步直到 `maxiters`）。当步本身不
有限时试探残差也不有限，但该列按下面的情形标记，于是以 `:nonfinite` 而非 `:stalled` 结束（Q40 评审）。当步、预测降幅或试探
效益在试探残差有限时不有限，则根本没有比值：试探被拒绝、*前一个*半径缩小四倍，所以
下一次试探不同，且从不存储非有限的半径（LP-114 IS-M2；NaN
效益曾让半径不变并重复同一试探直到 `maxiters`）。仍无法离开这类
试探的列在半径到地板或预算耗尽时报告 `:nonfinite`，
普通拒绝在那里停滞为 `:stalled`。

Steihaug CG 在边界、负曲率、非有限曲率处停止（LP-114 IS-M2：它返回
到目前为止累积的步——一个由驱动器像任何其他步一样评判的有限截断
Steihaug 步；没有迭代完成时返回 NaN 步，驱动器按非有限步拒绝
并报告 `:nonfinite`；Q40 的评审发现它最初返回的零步停滞为
`:stalled`），或其线性残差满足相对判据时停止。边界延拓 $\\tau$ 求解 $\\lVert p+\\tau d\rVert=\\Delta$，
用数值稳定的形式：$a\\tau^2+b\\tau+c$ 的正根在 $b\\ge 0$ 时为
$c/q$，$b<0$ 时为 $q/a$，其中 $q=-(b+\\operatorname{sign}(b)
\\sqrt{\\operatorname{disc}})/2$，不相减任何
近乎相等的数（LP-114 IS-L3；直接二次公式在相消主导时丢失
根，例如从紧挨边界的点得到 $\\tau\approx 10^{-26}$）。
零 $d$ 没有方向，返回 $\\tau=0$。

驱动器要求独立列与实的信赖域模型。调用者拥有
导数与效益的选择，并决定稳定性意味着什么。根收敛是关于
残差的陈述，可以在不稳定的点上报告。Steihaug 步在由
模型梯度生成的 Krylov 空间中搜索，可能漏掉与之正交的负曲率方向。

## 缓存接口（Q11b）

`init(ColumnRoots(problem, U0), alg; tol, maxiters)` 检查选项并保留问题；
`solve!(cache)` 即 `solve_columns`，每次调用返回新数组；`reinit!(cache; problem, U0)`
替换回调（同类型）或起点（同尺寸同元素类型）。驱动器自己的缓冲区
不做缓存：在 VariationalDiffusion 的查询上实测，驱动器分配的
字节不到一次查询的 0.2%，其余在回调（[[Solver Caches]]，C7，含数字）。就地回调是
下一步，等 VariationalDiffusion 的回调就位之后。测试：`lib/ImplicitSolvers.jl/test/root_caches.jl` 的 "ColumnRoots"。

## 退化的稠密信赖域模型（LP-113）

空模型返回空步。零梯度配半正定曲率返回零，与 Steihaug CG 一致。零空间位移的预测降幅为零。当预测降幅可忽略时调用者
切换到残差改进检验，所以任意位移都可能被接受，尽管模型没有给出移动的
理由。负曲率仍允许边界步。当移位上界溢出时，求解器沿
负梯度方向取边界步，先缩放再归一化。`LP-113 IS-H2` 检查这些情形。

## 为什么不用 NonlinearSolve.jl（Q17）

这些列是一个能量的驻点，而要的是*极小点*。求根器在任何根处都停。`bench/ecosystem/roots.jl` 第 3 部分（2026-12-28，Julia 1.12，CPU）：能量 $\sum_i(u_i^2-1)^2/4+u^\top Cu/2-x^\top u$，512 列，随机 $x$ 与起点，全部用精确 Hessian，界 $10^{-9}$，至多 200 步：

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

NonlinearSolve 的信赖域最小化 $\lVert F\rVert^2$，其极小点不是根；我们的把能量本身作为效益函数。

这里残差几乎不花代价，所以时间是驱动器的：我们的比 NonlinearSolve 的 Newton 慢 4 到 22 倍：回调
分配，且 `TrustRegion` 每列每步分解一个 Hessian。计数只算
残差（Optim 算梯度），不算能量与 Hessian；一个点在 $10^{-8}$ 内即算驻点。

## 为什么不用 Optim.jl（Q17）

Optim.jl 最小化能量本身。这里它在 99% 到 100% 的列找到极小，`TrustRegion` 在 100% 找到；它的信赖域求值数相当，且在这台主机上**它更快、分配更少**，单列也一样（$n=10$：对两个信赖域 0.33 ms 对 0.39 ms，Optim 的 `Newton` 0.03 ms）。对带 $h$ 个隐藏单元的能量（第 4 部分；512 列，$n=10$，单 BLAS 线程；每列都到达极小）：

| | $h$ | 每列求值 | 时间 | 分配 |
|---|---|---|---|---|
| `TrustRegion` | 256 | 7 | 213 ms | 232 MB |
| Optim, `NewtonTrustRegion` | 256 | 6 | 127 ms | 113 MB |
| Optim, `LBFGS` | 256 | 11 | 53 ms | 9 MB |
| `TrustRegion` | 2048 | 7 | 805 ms | 1034 MB |
| Optim, `NewtonTrustRegion` | 2048 | 6 | 537 ms | 598 MB |
| Optim, `LBFGS` | 2048 | 8 | 281 ms | 8 MB |

全部列一起求值的残差在这些规模、单线程上补不回差距。留下自有求解器的原因：

- 一次调用求全部未完成列的残差。Optim 一次解一列，所以在设备上每步将是每列一个核。这使我们在 GPU 上更快是预期中的，且**未测量**。
- `NewtonDescent` 不需要能量，只要残差与一个线性方程组。
- 求解器的接口：每列一份报告，以及低精度的步（`precision`）。

宿主上能量便宜、列少的人用 Optim 更合适。这里没有调过：我们的回调就是脚本的回调，带分配。批处理的有限内存方法不需要 Hessian；这是一个想法，未在此库尝试。未比较：Optimization.jl、设备、Float32。
