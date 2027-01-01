#implementation

> `AndersonSchedule(inner; m = 3)`（`anderson.jl`）：任意静态调度的
> Anderson 加速。`inner` 的一轮是存储消息上的映射 $G$；加速轮用最好
> 地抵消残差 $G(x) - x$ 的最近 $m + 1$ 个像的组合替换 $G(x_k)$。与
> `inner` 相同的不动点、每轮一次 `inner` 的一轮、无收敛保证。

> 来源：Walker & Ni, *Anderson Acceleration for Fixed-Point Iterations*, SIAM J. Numer. Anal. 49(4), 2011（此处用的更新、及其与线性问题上 GMRES 的关系）。代码：`anderson.jl`、`bench/bp_anderson.jl`；
> vault：Composing Optimisers §4.3。
>
> 文献：[[Bibliography#^walker2011anderson|Walker & Ni 2011]]

## 理论

把存储消息写成一个向量 $x$、一轮写成 $x \mapsto G(x)$、残差
$f = G(x) - x$。以最近 $m + 1$ 个迭代、设 $\Delta F$ 与 $\Delta G$ 持有
相继残差与像的差。Anderson（type II、无阻尼）走到

$$
x^+ = G(x_k) - \Delta G\,\gamma, \qquad \gamma = \arg\min_\gamma \lVert f_k - \Delta F\,\gamma\rVert_2 .
$$

不动点处 $f_k = 0$、所以 $\gamma = 0$ 且 $x^+ = G(x_k) = x_k$：不动点是
$G$ 的。无界内存的线性映射上它本质是 $(I - J)x = b$ 上的 GMRES
（Walker & Ni）、这就是短内存能抵消少特征值的 Jacobian 的原因；有限内
存与线性区之外无保证。

## 实现

- **混合什么。**宿主 `Float64` 数组或基于 `Float64` 的 ForwardDiff 对偶
  的宿主数组中的每个存储 Gaussian 消息、自然参数（$\eta$ 与 $\Lambda$
  的下三角）。任何存储消息是其他种类时、轮是 `inner` 的。尚未发送的消
  息略去；存储消息的集合变化时（冷启动、出现的消息）内存清空。
- **缩放。**最小二乘在以最大 $\lvert\eta\rvert$ 与最大 $\lvert\Lambda\rvert$ 缩放的坐标中
  取、内存开始时固定、使精度（分压器上约 $10^3$、均值约 1）不独自决定
  拟合。未缩放的混合未测。
- **脊。**$\gamma$ 解
  $(\Delta F^\top \Delta F + r\,\mathrm{tr}(\Delta F^\top \Delta F)\,I)\gamma = \Delta F^\top f_k$、
  默认 $r = 10^{-14}$：收敛附近 $\Delta F$ 的列几乎相关。
- **ForwardDiff。**缩放、$\gamma$ 的拟合、与重启检查用 primal 值。存储
  的像保留其切向、更新把同样系数应用到完整像。每轮用 `inner` 的任务次
  序。I23 分压器上对偶与浮点跑取 `tol = 1e-12` 时各 51 与 51 轮、
  `rtol = 1e-12, tol = 0` 时 55 与 56、
  `criterion = :marginals, tol = 1e-12` 时 50 与 50、来自
  `julia -t auto --project=scratch/small/env scratch/small/anderson-snapshot.jl`。
  收敛均值的 Jacobian 与稠密求解一致到 `rtol = 1e-6`
  （`lib/Lenticulum.jl/test/p9_relative_tol.jl`、"I23"）。
  轮数的一致不一般。对偶下内层轮取通用线性代数并不同地舍入；重启检查
  边界附近那翻转重启、Anderson 放大它。同一分压器上
  `flooding_schedule` 周围 `tol = 1e-12` 时轮数是 1193（浮点）与 949
  （对偶）、源 $10^4$ 与 `rtol = 1e-12` 时 849 与 888；Jacobian 仍与稠
  密求解一致到 $4.4\cdot10^{-13}$ 内（Mistral 的评审探针、
  [[LP-078 Findings of the reviews of the Mycelium coverage tests and the Anderson and block AD fixes|LP-078]]）。
- **一个 store、对偶与浮点跑。**store 在后面的浮点跑不重写的每条边上保
  持对偶跑的对偶消息、浮点跑的因子读它们、所以它们的过期切向在任何调
  度下继续传播（普通内层的也是）。Anderson 现在顺带混合它们、而非关掉
  自己。对偶跑之后浮点跑用新 store。
- **重启。**非有限的步、或会使精度失去正半定性的步（其最小特征值低于
  $G$ 的 $\min(0, \lambda_{\min}$ 的$)$ 减舍入裕量）被 $G(x_k)$ 替换且内存清
  空。`anderson_restarts(sched, store)` 计数它们。每条消息的非正常标志
  保持。
- **每 store 的内存。**历史住在以 `MessageStore` 为键的 `WeakKeyDict`
  中、所以调度跨 store 可复用（每个 `infer!` 重新开始）、丢弃的 store
  释放它。
- **残差。**`sweep!` 返回 `inner` 的残差、存储消息到其像的距离、即
  `belief_distance` 中的不动点残差 $\lVert G(x) - x\rVert$。所以
  `propagate!` 的 `tol` 意味着它对 `inner` 意味的、默认判据是 `inner`
  的。
- `ResidualSchedule` 被拒绝：其轮依赖残差的次序、不是固定映射。

## 测量

电阻分压器上（`bench/bp_anderson.jl`、`infer!` 带 `tol = 1e-11`）：

| $R_1, R_2$ | flooding | spanning tree | + Anderson(2) | + Anderson(3) | flooding + Anderson(3) |
|---|---|---|---|---|---|
| 2, 3 | 463 | 82 | 51 | 51 | 1 168 |
| 1, 3 | 187 | 34 | 25 | 25 | 307 |
| 3, 2 | 463 | 80 | 32 | 34 | 920 |
| 2, 2 | 116 509 | 20 881 | 31 | 24 | > 20 000 |

至 20 × 20 的 Gaussian 网格上（`bench/bp_grid.jl`）、生成树次序周围
的 Anderson(3) 需要 67–296 轮、普通次序需要 894–1 425（$p_v = 100$）、
普通 20 000 轮不收敛处需要 124（$p_v = 10^4$）。为什么短内存够：生成树
轮穿过其非树消息分解、所以其 Jacobian 每独立环至多两个非零特征值
（vault：Composing Optimisers §4.4）。

均值与普通生成树次序的一致到 $10^{-14}$（$2, 2$ 处到
$8\cdot 10^{-12}$、那里普通次序的停止点是较不精确的那个）。bench 自己
的实现、带参考不动点、在消息求值上给出同样的图（vault：Composing
Optimisers §4.3）。

## 它做不到什么

- **不可靠地包 flooding。**flooding 周围它在上面每个分压器设置中都更
  慢、且 $m \ge 5$ 时可失败（§4.3）；Gaussian 网格上它加速 flooding
  （其轮的 0.08–0.73、`bench/bp_grid.jl`、§4.4）。
  `spanning_tree_schedule` 周围它在每个测量处都有帮助、网格上无重启。
  分压器为何不同不知道（其 flooding 谱是等模的环）。
- **梯度。**ForwardDiff 路径以拟合系数保持固定对迭代求导。调度重放与
  隐式伴随不支持 Anderson 混合。
- **非 Gaussian 消息**、设备上批的盘、与混合步的阻尼（Walker & Ni 的
  $\beta$）：未实现。`damping` 传给 `inner`。
- **正定性之外的安全措施。**无残差下降检查（safeguarded Anderson）；增
  加残差的步被保留。

## 困难

bench 按参考不动点的块最大值缩放、库没有它；尺度取自第一个像 $G(x)$
并冻结、因为迭代间改它们会使存储的差不一致。库与 bench 所以在略不同的
坐标中混合；两者都给出上面的图。

正定精度的外推必须保持正定。奇异或不定输入的最小特征值可能不降。
