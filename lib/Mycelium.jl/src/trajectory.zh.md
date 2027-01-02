#implementation

> `smooth_trajectory`：非线性状态空间模型的最可能轨迹、由每次都是一次
> `kalman_smoother` 运行（[[kalman]]）的 Gauss–Newton 步给出、顺序或作并行扫描。

> 来源：[[Bibliography#^yaghoobi2021parallel|Yaghoobi et al. 2021]]（arXiv:2102.00514；元数据查过、论文未读）的并行迭代扩展平滑器、不带其 sigma 点。线搜索、停止规则与测量来自此处。代码：`trajectory.jl`、`ext/MyceliumForwardDiffFlatExt.jl`（Jacobians）、`bench/trajectory.jl`；测试：`lib/Lenticulum.jl/test/trajectory.jl`。
>
> 文献：[[Bibliography#^yaghoobi2021parallel|Yaghoobi et al. 2021]]

## 理论

对 $x_{k+1}=f_k(x_k)+\mathcal N(0,Q)$、
$y_k=h_k(x_k)+\mathcal N(0,R)$、$x_1\sim\mathcal N(m_0,P_0)$、负对数后验（差一个常数）是

$$
E(x)=\tfrac12\|x_1-m_0\|^2_{P_0^{-1}}+\tfrac12\sum_k\|x_{k+1}-f_k(x_k)\|^2_{Q^{-1}}+\tfrac12\sum_k\|y_k-h_k(x_k)\|^2_{R^{-1}} .
$$

$f$ 与 $h$ 在 $x$ 处线性化时，步 $\delta$ 是以 $m_0$、$b_k$、$y_k$ 为残差 $m_0-x_1$、$f_k(x_k)-x_{k+1}$、$y_k-h_k(x_k)$ 的线性模型的平滑均值，即 $E$ 的 Gauss–Newton 步。其斜率满足 $-E'(x)\delta=\delta^\top\Lambda\delta$，其中
$\Lambda$ 是线性化模型的后验精度。

**线搜索。**步长不断减半，直到 $E$ 的下降量达到斜率所承诺量的 $10^{-4}$；然后还会尝试通过两个函数值和斜率确定的抛物线的最小值。没有抛物线时，过冲的全步会被反复接受：在从远处开始的 200 个随机模型中，50 次迭代后有 9 个尚未完成；有抛物线时为 3 个（最多需要
74 次）。

**结束。**当全步对任何状态的移动都不超过 `tol` 个标准差，或
$\delta^\top\Lambda\delta$ 低于 $E$ 的舍入误差（根据 $E$ 的大小以及状态相对于噪声的大小估计）时，迭代结束。`Float32` 中通常用第二条规则。超出该误差的正斜率会使迭代在不收敛的情况下结束。结果只有在 $E$ 的上升不超过舍入误差时才采用最后这一全步；否则线搜索从那里继续，并且协方差与 $\log Z$ 属于返回的轨迹。报告的最后一条目就是该目标。仅凭斜率不能判断存在最小值：$h(x)=x^2$ 从 $3\cdot10^{-7}$ 开始时，斜率在 `Float32` 中消失，未经检查的步最终停在 $E=362$ 而非 $2\cdot10^{-6}$（LP-124、14）。

**起点。**默认使用扩展 Kalman 滤波的均值——滤波器在到达每一步时，在当前已知的最佳状态处线性化——对于 `Float32` 输入则在 `Float64` 中计算。

**`Float32`。**扫描在 I51 之前使用的协方差形式会在噪声远低于 $P_0$ 时丢失 `Float32` 中的协方差（[[kalman]]），而且对结果的廉价检查无法找出所有这种情形。因此先在 `Float32` 中逐步计算，直到无法再改善，再在 `Float64` 中继续，直到再次无法改善，通常只需一两次求解。没有这一做法时，噪声偏差为 0.001 处的扫描最多偏离 2.8 个标准差（由编排器发现该故障）；平方根使这种情况更罕见，但仍否需要尚未测量。有这一做法时，两种方法的全部 640 次运行（$d$ = 4、6；噪声方差 $10^{-4}$ 到
$10^{-6}$）都在 `Float64` 的 0.0023 内。

## 实现

- `f` 与 `h` 作用于每步一列的矩阵，因此一次调用即可求值整条轨迹，设备上也是。对于时间相关系数，它们以各列对应的步作为第二个参数。
- Jacobian 需要使用对偶数计算 $d$ 次，每个状态坐标一次，因为各列互不影响。传入
  `jacobian` 可使用手写实现。
- `cov`、`cross` 与 `logZ` 属于结果处线性化的模型（带 Gauss–Newton 矩阵的 Laplace 近似）。

## 测量

`bench/trajectory.jl`、2026-12-27、单 CPU 线程：测量一个具有 4 个状态的车辆，观测其到信标的距离和一个坐标，噪声为 0.1。"dead reckoning" 从无噪声模型开始，
"filter" 从默认起点；误差是相对于真实位置的均方根误差。协方差平方根上的平滑器（I51）的耗时约为此前协方差形式的两倍；迭代与误差相同。

| N | start | type | method | iterations | converged | ms | rms error of the position | of dead reckoning |
|---|---|---|---|---|---|---|---|---|
| 1000 | dead reckoning | Float64 | sequential | 7 | true | 297.8 | 0.092 | 1.91 |
| 1000 | dead reckoning | Float64 | scan | 7 | true | 243.1 | 0.092 | 1.91 |
| 1000 | dead reckoning | Float32 | sequential | 4 | true | 185.4 | 0.092 | 1.91 |
| 1000 | dead reckoning | Float32 | scan | 4 | true | 142.3 | 0.092 | 1.91 |
| 1000 | filter | Float64 | sequential | 6 | true | 269.5 | 0.092 | 1.91 |
| 1000 | filter | Float64 | scan | 6 | true | 207.6 | 0.092 | 1.91 |
| 1000 | filter | Float32 | sequential | 2 | true | 119.6 | 0.092 | 1.91 |
| 1000 | filter | Float32 | scan | 2 | true | 111.4 | 0.092 | 1.91 |
| 10000 | dead reckoning | Float64 | scan | 30 | false | 10696.7 | 13.413 | 9.40 |
| 10000 | filter | Float64 | sequential | 9 | true | 3804.9 | 0.088 | 9.40 |
| 10000 | filter | Float64 | scan | 9 | true | 3715.1 | 0.088 | 9.40 |

GPU 上、2026-12-27 于 `aab2c27d1`、平滑器改为平方根之前：同一车辆使用
Float32，数据与起点移到 RTX 3080，并与 Ryzen 7 7800X3D 的单线程对比；取三次中的最短时间。全部从航位推算得到的起点开始，因为设备数组需要起点。

| N | iterations | converged | scan on the host, ms | sequential on the host, ms | scan on the GPU, ms |
|---|---|---|---|---|---|
| 1000 | 4 | true | 30.6 | 37.2 | 95.0 |
| 10000 | 30 | false | 2004 | 2354 | 760 |
| 100000 | 30 | false | 20947 | 28111 | 1660 |

误差与宿主结果在三位小数上一致。不收敛的运行会如后所述停滞，因此只比较一次迭代的时间：GPU 的速度分别是宿主扫描的 2.6 倍和 12.6 倍。以滤波结果为起点时，宿主计算 100000 步需要 2 次迭代和 4 s。

I51 之后的 GPU 上（平方根平滑器）、2026-12-28 于 `54fee5d603`：同一
RTX 3080 上 `Float32` 的同一车辆（CUDA.jl 6.6.0、CUDA 运行时 13.5.0、
驱动 620.85.2、Julia 1.13.1）与 Ryzen 7 7800X3D 单线程对比，取三次中的最短时间，且无其他运行：

| N | iterations | converged | scan on the host, ms | sequential on the host, ms | scan on the GPU, ms |
|---|---|---|---|---|---|
| 1000 | 4 | true | 65.0 | 97.9 | 311.4 |
| 10000 | 30 | false | 3597 | 6204 | 3053 |
| 100000 | 30 | false | 37282 | 65619 | 9664 |

RMS 位置误差与宿主在四位小数上一致（`0.0920`、`13.4147`、`28.5411`；最大均值差 `1.9e-6`、`4.2e-5`、`7.1e-4`）。平方根平滑器在 GPU 上的耗时是协方差形式的 3.3 到 5.8 倍（宿主扫描的耗时为其 1.8 到 2.1 倍，宿主顺序的耗时为其 2.3 到 2.6
倍）；在 $N=10^4$ 与 $N=10^5$ 处，GPU 的速度是宿主扫描的 1.2 倍和 3.9 倍（是宿主顺序的 2.0 倍和 6.8 倍）。

## 限制

- 局部：结果依赖 `start`，且 Gauss–Newton 可在远处停滞；那时
  `report.converged` 为 false。从航位推算得到的起点计算 $N=10^4$ 步（偏离 9.4）时，它在 13.4 处停滞。曾在原型中尝试 Levenberg–Marquardt 阻尼（带协方差
  $P_0/\lambda$ 的额外观测 $\delta_k\approx0$、60 次迭代），但它在同一处停滞，因此未保留。
- 使用 `Float32` 数组时，设备必须支持 `Float64`。
- 为起点执行的滤波在宿主上顺序运行；使用设备数组时必须提供 `start`。
- $Q$ 与 $R$ 必须正定，与 `kalman_smoother` 不同，因为 $E$ 需要它们的逆。
- 无 sigma 点、无稳健噪声、无流形上的状态（角是普通数）。
- 没有穿过迭代的导数。设备路径的测试在 JLArrays 上运行；CUDA 上只计时（见上文）。
