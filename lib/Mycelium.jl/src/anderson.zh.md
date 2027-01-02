#implementation

> `AndersonSchedule(inner; m = 3)`（`anderson.jl`）：任意静态调度的
> Anderson 加速。`inner` 的一轮是存储消息上的映射 $G$；加速轮用最好地抵消残差 $G(x) - x$ 的最近 $m + 1$ 个像的组合替换 $G(x_k)$。与
> `inner` 相同的不动点、每轮执行一次 `inner` 扫掠、无收敛保证。

> 来源：Walker & Ni, *Anderson Acceleration for Fixed-Point Iterations*, SIAM J. Numer. Anal. 49(4), 2011（此处用的更新、及其与线性问题上 GMRES 的关系）。代码：`anderson.jl`、`bench/bp_anderson.jl`；
> vault：Composing Optimisers §4.3。
>
> 文献：[[Bibliography#^walker2011anderson|Walker & Ni 2011]]

## 理论

把存储消息写成一个向量 $x$、一轮写成 $x \mapsto G(x)$、残差
$f = G(x) - x$。以最近 $m + 1$ 个迭代，并设 $\Delta F$ 与 $\Delta G$ 分别保存相邻残差和像的差。Anderson（type II、无阻尼）的迭代为

$$
x^+ = G(x_k) - \Delta G\,\gamma, \qquad \gamma = \arg\min_\gamma \lVert f_k - \Delta F\,\gamma\rVert_2 .
$$

不动点处 $f_k = 0$，因此 $\gamma = 0$ 且 $x^+ = G(x_k) = x_k$：这些不动点也就是
$G$ 的不动点。对于无界内存的线性映射，它本质上就是 $(I - J)x = b$ 上的 GMRES
（Walker & Ni），这也就是短内存能够抵消具有少量不同特征值的 Jacobian 的原因；有限内存时，以及在线性区域之外，均无保证。

## 实现

- **混合什么。**混合宿主 `Float64` 数组或基于 `Float64` 的 ForwardDiff 对偶的宿主数组中的每个存储 Gaussian 消息的自然参数（$\eta$ 与 $\Lambda$
  的下三角）。如果任何存储消息属于其他种类，本轮就使用 `inner` 的扫掠。尚未发送的消息略去；存储消息的集合变化时（冷启动、出现的消息）清空内存。
- **缩放。**最小二乘在按最大 $\lvert\eta\rvert$ 与最大 $\lvert\Lambda\rvert$ 缩放的坐标中求解，缩放比例在内存开始时固定，使精度（分压器上约为 $10^3$）和均值（约为 1）不会单独决定拟合。未缩放混合没有测量。
- **脊。**$\gamma$ 的解为
  $(\Delta F^\top \Delta F + r\,\mathrm{tr}(\Delta F^\top \Delta F)\,I)\gamma = \Delta F^\top f_k$，默认 $r = 10^{-14}$：收敛附近 $\Delta F$ 的列几乎线性相关。
- **ForwardDiff。**缩放、$\gamma$ 的拟合和重启检查都使用 primal 值。存储的像保留其切向，更新时将相同系数应用于完整像。每轮使用 `inner` 的任务次序。在 I23 分压器上，对偶与浮点运行在 `tol = 1e-12` 时分别需要 51 和 51 轮，在
  `rtol = 1e-12, tol = 0` 时分别需要 55 和 56 轮，在
  `criterion = :marginals, tol = 1e-12` 时分别需要 50 和 50 轮，命令来自
  `julia -t auto --project=scratch/small/env scratch/small/anderson-snapshot.jl`。收敛均值的 Jacobian 与稠密求解在 `rtol = 1e-6` 下一致
  （`lib/Lenticulum.jl/test/p9_relative_tol.jl`，"I23"）。轮数一致并不普遍。对偶运行时，内层扫掠使用通用线性代数，舍入方式也不同；在重启检查的边界附近，这会翻转重启判断，Anderson 则会放大这一差异。在同一分压器上，
  `flooding_schedule` 周围、`tol = 1e-12` 时轮数分别为 1193（浮点）和 949
  （对偶）；源为 $10^4$ 且 `rtol = 1e-12` 时分别为 849 和 888。Jacobian 仍与稠密求解在 $4.4\cdot10^{-13}$ 内一致（Mistral 的评审探针，
  [[LP-078 Findings of the reviews of the Mycelium coverage tests and the Anderson and block AD fixes|LP-078]]）。
- **一个 store 中的对偶与浮点运行。**store 会在后续浮点运行不重写的每条边上保留对偶运行产生的对偶消息，浮点运行的因子会读取它们，因此它们的过期切向会在任何调度下继续传播（普通内层调度也一样）。Anderson 现在会将它们一并混合，而不是关闭自身。对偶运行之后，浮点运行应使用新的 store。
- **重启。**非有限的步，或会使精度失去正半定性的步（其最小特征值低于
  $G$ 的 $\min(0, \lambda_{\min}$ 的$)$ 减舍入裕量），会被 $G(x_k)$ 替换并清空内存。`anderson_restarts(sched, store)` 计数它们。每条消息的非正常标志保持。
- **每 store 的内存。**历史记录保存在以 `MessageStore` 为键的 `WeakKeyDict`
  中，因此调度可跨 store 复用（每次 `infer!` 重新开始），丢弃的 store
  会释放它。
- **残差。**`sweep!` 返回 `inner` 的残差，即存储消息到其像的距离，也就是
  `belief_distance` 中的不动点残差 $\lVert G(x) - x\rVert$。因此
  `propagate!` 的 `tol` 含义与 `inner` 中相同，默认判据也使用 `inner`
  的。
- `ResidualSchedule` 被拒绝：其扫掠依赖残差的次序，而不是固定映射。

## 测量

电阻分压器上（`bench/bp_anderson.jl`、`infer!` 带 `tol = 1e-11`）：

| $R_1, R_2$ | flooding | spanning tree | + Anderson(2) | + Anderson(3) | flooding + Anderson(3) |
|---|---|---|---|---|---|
| 2, 3 | 463 | 82 | 51 | 51 | 1 168 |
| 1, 3 | 187 | 34 | 25 | 25 | 307 |
| 3, 2 | 463 | 80 | 32 | 34 | 920 |
| 2, 2 | 116 509 | 20 881 | 31 | 24 | > 20 000 |

在至多 20 × 20 的 Gaussian 网格上（`bench/bp_grid.jl`），Anderson(3) 在生成树次序周围需要 67–296 轮，普通次序需要 894–1 425 轮（$p_v = 100$）；在普通次序 20 000 轮不收敛的情况下需要 124 轮（$p_v = 10^4$）。短内存为什么足够：生成树扫掠经由其非树消息分解，因此其 Jacobian 每个独立环至多有两个非零特征值（vault：Composing Optimisers §4.4）。

均值与普通生成树次序得到的均值一致到 $10^{-14}$（$2, 2$ 处到
$8\cdot 10^{-12}$，那里普通次序的停止点是精度较低的那个）。bench 自身的实现带参考不动点，在消息求值次数上得到相同的结论（vault：Composing
Optimisers §4.3）。

## 它做不到什么

- **不能可靠地包装 flooding。**flooding 周围它在上面每个分压器设置中都更慢，且 $m \ge 5$ 时可失败（§4.3）；Gaussian 网格上它加速 flooding
  （轮数为原来的 0.08–0.73，`bench/bp_grid.jl`，§4.4）。
  `spanning_tree_schedule` 周围它在每个测量处都有帮助，且网格上没有重启。尚不清楚分压器为何不同（其 flooding 谱是等模的环）。
- **梯度。**ForwardDiff 路径在拟合系数固定的情况下对迭代求导。调度重放与隐式伴随不支持 Anderson 混合。
- **非 Gaussian 消息**、在设备上批处理的盘、与混合步的阻尼（Walker & Ni 的
  $\beta$）：未实现。`damping` 会传给 `inner`。
- **正定性之外的安全措施。**无残差下降检查（有安全保护的 Anderson）；使残差增加的步会被保留。

## 困难

bench 按参考不动点的块最大值缩放，但库没有这一参考；尺度取自第一个像 $G(x)$
并冻结，因为迭代间改它们会使存储的差不一致。库与 bench 因此在略不同的坐标中混合；两者都得到上述结果。

正定精度的外推必须保持正定。奇异或不定输入的最小特征值可能不降。
