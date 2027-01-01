#implementation

> `smooth_trajectory`：非线性状态空间模型的最可能轨迹、由每次都是一次
> `kalman_smoother` 运行（[[kalman]]）的 Gauss–Newton 步给出、顺序或作
> 并行扫描。

> 来源：[[Bibliography#^yaghoobi2021parallel|Yaghoobi et al. 2021]]（arXiv:2102.00514；元数据查过、论文未读）的并行迭代扩展平滑器、不带其 sigma 点。线搜索、停止规则与测量来自此处。代码：`trajectory.jl`、`ext/MyceliumForwardDiffFlatExt.jl`（Jacobians）、`bench/trajectory.jl`；测试：`lib/Lenticulum.jl/test/trajectory.jl`。
>
> 文献：[[Bibliography#^yaghoobi2021parallel|Yaghoobi et al. 2021]]

## 理论

对 $x_{k+1}=f_k(x_k)+\mathcal N(0,Q)$、
$y_k=h_k(x_k)+\mathcal N(0,R)$、$x_1\sim\mathcal N(m_0,P_0)$、负对数
后验（差一个常数）是

$$
E(x)=\tfrac12\|x_1-m_0\|^2_{P_0^{-1}}+\tfrac12\sum_k\|x_{k+1}-f_k(x_k)\|^2_{Q^{-1}}+\tfrac12\sum_k\|y_k-h_k(x_k)\|^2_{R^{-1}} .
$$

$f$ 与 $h$ 在 $x$ 处线性化时、步 $\delta$ 是 $m_0$、$b_k$、$y_k$ 为
残差 $m_0-x_1$、$f_k(x_k)-x_{k+1}$、$y_k-h_k(x_k)$ 的线性模型的平滑均
值：$E$ 的 Gauss–Newton 步。其斜率满足 $-E'(x)\delta=\delta^\top\Lambda\delta$、
$\Lambda$ 是线性化模型的后验精度。

**线搜索。**步减半直到 $E$ 降了斜率承诺的 $10^{-4}$；然后也试过两值
与斜率的抛物线的最小。没有抛物线时、过冲的全步一次次被接受：从远处
开始的 200 个随机模型中、9 个 50 次迭代后未完成、有它 3 个（至多需要
74 次）。

**结束。**全步不把任何状态移动超过 `tol` 个标准差、或
$\delta^\top\Lambda\delta$ 低于 $E$ 的舍入误差（由其大小与状态对噪声的
大小估计）时。`Float32` 中通常用第二条规则。超出该误差的正斜率结束迭代
而不收敛。结果只在 $E$ 不升超过舍入时取这最后的全步；否则线搜索从那里
继续、且协方差与 $\log Z$ 属于返回的轨迹。其目标是报告的最后一条。斜率
单独不显示最小值：$h(x)=x^2$ 从 $3\cdot10^{-7}$ 开始时它在 `Float32` 中
消失、未检查的步结束在 $E=362$ 而非 $2\cdot10^{-6}$（LP-124、14）。

**起点。**默认是扩展 Kalman 滤波的均值——它在到达时于已知最佳状态处
线性化每步——`Float32` 输入时在 `Float64` 中。

**`Float32`。**扫描直到 I51 之前的协方差形式在噪声远低于 $P_0$ 处丢
失 `Float32` 中的协方差（[[kalman]]）、且结果的廉价检查未找到每个这种情
形。所以它在 `Float32` 中取步直到无可再得、再在 `Float64` 中继续直到又
如此、通常一两解。没有它、噪声偏差 0.001 处的扫描偏最多 2.8 个标准差
（orchestrator 发现了该故障）；平方根使这更罕见、是否仍需要未测。有
它、两种方法的全部 640 次运行（$d$ = 4、6；噪声方差 $10^{-4}$ 到
$10^{-6}$）都在 `Float64` 的 0.0023 内。

## 实现

- `f` 与 `h` 作用于每步一列的矩阵、所以一次调用求值整条轨迹、设备上也
  是。时间相关系数时它们以列的步为第二参数。
- Jacobian 是带对偶数的 $d$ 次通过、每状态坐标一次、因为列不交互。传
  `jacobian` 用手写的。
- `cov`、`cross` 与 `logZ` 属于结果处线性化的模型（带 Gauss–Newton 矩
  阵的 Laplace 近似）。

## 测量

`bench/trajectory.jl`、2026-12-27、单 CPU 线程：4 状态的车辆、到信标的
距离与一个坐标以噪声 0.1 观测。"dead reckoning" 从无噪声模型开始、
"filter" 从默认起点；误差是对真实位置的均方根。协方差平方根上的平滑器
（I51）花其前协方差形式约两倍的时间；迭代与误差相同。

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

GPU 上、2026-12-27 于 `aab2c27d1`、平滑器改为平方根之前：同一车辆在
Float32、数据与起点移到 RTX 3080、对 Ryzen 7 7800X3D 单线程；三次的
最短。全部从 dead reckoning 开始、因为设备数组需要起点。

| N | iterations | converged | scan on the host, ms | sequential on the host, ms | scan on the GPU, ms |
|---|---|---|---|---|---|
| 1000 | 4 | true | 30.6 | 37.2 | 95.0 |
| 10000 | 30 | false | 2004 | 2354 | 760 |
| 100000 | 30 | false | 20947 | 28111 | 1660 |

误差与宿主的一致到三位小数。不收敛的运行如下述停滞、只比较一次迭代的时
间：GPU 快 2.6 与 12.6 倍。filter 作起点时宿主 100000 步需要 2 次迭代
与 4 s。

I51 之后的 GPU 上（平方根平滑器）、2026-12-28 于 `54fee5d603`：同一
RTX 3080 上 `Float32` 的同一车辆（CUDA.jl 6.6.0、CUDA runtime 13.5.0、
driver 620.85.2、Julia 1.13.1）对 Ryzen 7 7800X3D 单线程、三次的最
短、无其他运行：

| N | iterations | converged | scan on the host, ms | sequential on the host, ms | scan on the GPU, ms |
|---|---|---|---|---|---|
| 1000 | 4 | true | 65.0 | 97.9 | 311.4 |
| 10000 | 30 | false | 3597 | 6204 | 3053 |
| 100000 | 30 | false | 37282 | 65619 | 9664 |

RMS 位置误差与宿主一致到四位小数（`0.0920`、`13.4147`、`28.5411`；最
大均值差 `1.9e-6`、`4.2e-5`、`7.1e-4`）。平方根平滑器在 GPU 上花协方
差形式的 3.3 到 5.8 倍（宿主扫描 1.8 到 2.1 倍、宿主顺序 2.3 到 2.6
倍）；$N=10^4$ 与 $N=10^5$ 处 GPU 比宿主扫描快 1.2 与 3.9 倍（比宿主顺
序快 2.0 与 6.8 倍）。

## 限制

- 局部：结果依赖 `start`、Gauss–Newton 可在远处停滞；那时
  `report.converged` 为 false。$N=10^4$ 步从 dead reckoning（偏 9.4）
  它在 13.4 处停滞。Levenberg–Marquardt 阻尼、在原型中试过（带协方差
  $P_0/\lambda$ 的额外观测 $\delta_k\approx0$、60 次迭代）在同一处停
  滞、未保留。
- `Float32` 数组时设备必须支持 `Float64`。
- 起点的滤波在宿主上顺序跑；设备数组须给 `start`。
- $Q$ 与 $R$ 必须正定、与 `kalman_smoother` 不同、因为 $E$ 需要它们的
  逆。
- 无 sigma 点、无稳健噪声、无流形上的状态（角是普通数）。
- 无穿过迭代的导数。设备路径的测试在 JLArrays 上跑；CUDA 上只计时
  （上面）。
