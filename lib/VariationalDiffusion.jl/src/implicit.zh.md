#implementation

> 扩散模型的隐式推断及其反向传播：一个确定性的残差场、一个只报告它信得过
> 的根的求解器、以及把一次线性求解变成参数、输入、锚与精度的梯度的伴随。
> 理论在 [[Implicit Diffusion Learners]] 与 [[Backpropagation through Implicit Inference]]。

> 来源：代码：`implicit.jl`；信赖域求解器（§11）：Nocedal & Wright, *Numerical Optimization*, 2nd ed., 第 4 与 7 章；Steihaug 1983；脊残差（§5）：Genovese et al. 2014、Ozertem & Erdogmus 2011（脊是梯度在 Hessian 法特征向量上的投影消失的集合；SCMS 沿均值漂移向量的同一投影移动，这里是 Newton 步）
>
> 文献：[[Bibliography#^nocedal2006numopt|Nocedal & Wright 2006]] · [[Bibliography#^steihaug1983cg|Steihaug 1983]] · [[Bibliography#^genovese2014ridge|Genovese et al. 2014]] · [[Bibliography#^ozertem2011scms|Ozertem & Erdogmus 2011]] · [[Bibliography#^li2023diffclassifier|Li et al. 2023]]
>
> 理论（CT-ML wiki）：[Least Fixed Point](https://mathstruct.org/CategoryTheory-ML-Wiki/Least-Fixed-Point) · [Statistical Game](https://mathstruct.org/CategoryTheory-ML-Wiki/Statistical-Game) · [Bayesian Lens](https://mathstruct.org/CategoryTheory-ML-Wiki/Bayesian-Lens) · [Reverse Derivative Category](https://mathstruct.org/CategoryTheory-ML-Wiki/Reverse-Derivative-Category)

## 1. 文件里有什么

| name | is |
|---|---|
| `FieldNodes`、`field_nodes`、`noisefree_nodes` | 使场确定性的固定 $(t_k, \varepsilon_k, w_k)$；根查询推荐 `noisefree_nodes(n)`（无噪声、每水平一个节点）（P10，`examples/nodes_calibration.md`）。构造器拒绝 $(0, 1]$ 之外的水平与非正非有限的权重：场除以 $\alpha_t$、加权用 $\lambda_t = \lambda\sigma_t/\alpha_t$，它在 $t = 0$ 处消失（Q46；[[Universal Approximation for Implicit Diffusion Learners]] §1） |
| `ImplicitDiffusion` | 关系：一个 `NoisePredictor` 加节点集加 λ；`batched = true` 每次网络调用求值一个噪声水平 |
| `prior_field`、`prior_jacobian`、`prior_vjp`、`prior_jvp` | $g_\theta(z)$、$\partial g/\partial z$ 在所选坐标（`coords`）上的块、$(\partial g/\partial z)^\top w$ 与 $(\partial g/\partial z)\,v$ |
| `implicit_residual` | 自由坐标上的 $r = g + \rho^2\odot(z - z_0)$ |
| `implicit_infer` → `ImplicitSolution` | 带原始残差诊断、`iters`、`converged`、`stable` 的根，以及 `DenseSolve()` 或 `KrylovSolve()` 的选择（[[krylov]]） |
| `implicit_pullback` | 伴随：`(z₀ = …, ρ = …, ps = …)` |

## 2. 设计决策

- **构造上确定。**RED-Diff 每步重抽 $(t, \varepsilon)$；这里节点固定，所以推
  断是函数、隐函数定理适用。`field_nodes` 用对偶对使 $-\varepsilon$ 控制变
  量恰相消。
- **极性作为精度向量**，与 `precision_vector(f, polarity)` 同一编码：
  `Inf` 是硬钳，由投影施加、绝不用惩罚。
- **求解器只在应信 Newton 处信它。**$J_{FF}$ 的对称部分正定时取 Newton
  步、在 $\lVert r_F\rVert$ 上回溯；否则沿场取固定下降步。Newton 被每个根
  吸引，包括鞍点与最大值；把它限制在局部凸区域使其停在稳定根上。
- **两个标志、不是一个。**`converged`（残差小）与 `stable`
  （$\operatorname{sym}J_{FF}\succ0$）分开，因为收敛的不稳定根在零集上、
  但不在想要的关系上。
- **拉回拒绝未收敛状态。**IFT 对非根什么也不说，在那里静默返回梯度是第一
  个原型发散的原因。
- **无 AD 依赖。**输入 Jacobian 有有限差分回退（`epsilon_jacobian`）；参数
  VJP 是接口方法（`epsilon_vjp_params`），闭式预测器精确实现、Lux 网络从其
  `ad` 字段的 AD 后端获得（[[backends]]）。无参数的模型跳过它。

## 3. 实现困难

1. **容差下限。**窄混合在小 $t$ 处的场有约 $10^{-11}$ 的浮点噪声底（按
   $1/\sigma_t$ 尺度）。绝对容差 $10^{-11}$ 使三分之一的求解"失败"；容差是
   相对的，`tol * (1 + ‖z‖)`。
2. **原型的求解器。**非凸区固定下降步加能量线搜索的版本在训练中丢掉约
   60% 的求解、训练停在 RMSE 0.15。包的求解器（凸处 Newton、残差回溯）一
   个不丢、到达 0.012。
3. **平滑水平。**用 RED-Diff 的噪声水平训练范围，圆的确定性场唯一的根在中
   心。默认 `levels` 停在 $t = 0.05$；权衡在 [[Implicit Diffusion
   Learners]] §5 中测量。
4. **稠密 Jacobian。**块 $J_{FF}$ 默认稠密形成，自由坐标少时没问题（§6）、
   整幅图像自由时不行。`linsolve = KrylovSolve()` 用共享的 GMRES 或
   MINRES 做 Newton 步与伴随、Lanczos 做稳定性（[[krylov]]）。

## 4. 怎么测试

`test/runtests.jl`，对照 [[analytic]] 的闭式混合与 Gaussian oracle：
- 场等于 $\nabla\Phi$、其 Jacobian 对称；
- 圆的两个分支都被找到，且在分支点附近合并；
- 平滑偏置对水平单调、匹配 $R - (s^2+\sigma^2/\alpha^2)/(2R)$；
- 无噪声的根是 Tweedie 不动点；
- 多个水平上的无噪声节点给一次平滑势的梯度，环上约是同水平 200 对
  `field_nodes` 径向偏置的一半（比率 0.4–0.6；校准基准的 8 对下，P10 的评
  审者在 $t \le 0.1$ 测得 0.38）；
- Gaussian 根及其导数匹配闭式；
- 每个伴随余切匹配完整求解的有限差分；
- 穿过推断的训练把损失降 50× 以上；
- Krylov 求解器、伴随、Laplace 边际与混合与稠密的一致，`prior_jvp` 在每
  个后端等于 $Jv$；
- 穿过 `implicit_infer` 的 Zygote（其 `rrule`）等于 `implicit_pullback`
  与有限差分；
- 自由坐标块等于完整 Jacobian 的切片、`prior_vjp` 等于 $J^\top w$，覆盖
  闭式、有限差分、Zygote、ForwardDiff、Enzyme、能量网络、乘积与（单独套
  件）Reactant；批与非批节点给同样的场、Jacobian、答案与梯度；
- `implicit_roots` 找到圆的两个分支，Gaussian 查询的 Laplace 协方差等于闭
  式 $1/(\kappa + \rho^2)$。

## 5. 全部答案与置信度（`answers.jl`）

两个函数建立在 `implicit_infer` 之上而不改它。

**`implicit_roots`** 从 `z₀` 与扰动起点（自由坐标上正态、被钳的固定）求
解，保留收敛且稳定的答案并去重。能量参数化的预测器下答案按查询能量排序。
圆上，"$y$ given $x = 0.6$" 返回两个分支；$x = \pm 1$ 附近它们合并为一。
它只找起点够得着的：无完整性保证（[[Open Problems in Implicit Diffusion
Learning]] T1）。要在有多个有效答案的目标上训练，取离它最近的根并在那里
调 `implicit_pullback`；起点漏掉的分支会带来偏差（[[branch_exploration]]）。

**`implicit_laplace`** 求 $J_{FF}$ 的对称部分——答案处自由坐标上残差的
Jacobian，即查询能量的曲率——的逆。微妙处是单位。取
$x_k = \alpha_k z + \sigma_k\varepsilon_k$ 与
$\varepsilon_\theta = -\sigma_t\nabla_x\log p_t$，

$$
g(z) = \nabla_z\Bigl[\sum_k w_k\,\lambda\,\frac{\sigma_k^2}{\alpha_k^2}\bigl(-\log p_{t_k}(x_k)\bigr)\Bigr] + (\text{对 } z \text{ 线性的项}),
$$

所以先验项是权为 $\lambda\sigma_k^2/\alpha_k^2$ 的被平滑负对数密度之和。恰
当 $\lambda = 1/\sum_k w_k\sigma_k^2/\alpha_k^2$、即
`density_lambda(schedule, nodes)` 时它们和为一，能量是钳的 Gaussian 似然单
位下的真负对数密度、协方差以数据为单位。线性项来自噪声抽取、对对偶节点
相消。只有硬输入与自由输出的查询中，λ 缩放曲率、不改变答案。

用该 λ 在圆上，$y$ 的标准差在 $x = 0$ 处是 0.135（被平滑环的宽：数据宽
0.05 加噪声水平给约 0.12）、$x = 0.6$ 处 0.17（竖线斜穿环）、朝分支点增长
（0.31，然后 0.41）、离圆更远（0.53）。校准对**在场的噪声水平处平滑**的密
度，所以比数据自己的散布宽——与把答案向内偏置的是同一次平滑（[[Implicit
Diffusion Learners]] §5）。

**`laplace_belief`** 把该协方差作为 `GaussianBelief` 返回（边际化到所选自
由坐标），**`implicit_mixture`** 把全部答案合并成 `MixtureBelief`。其权是每
个答案概率质量的 Laplace 估计，
$w_k \propto e^{-E(z_k)}\,\det(\Sigma_k)^{1/2}$，$E$ 是查询的能量。这需要
能量：能量网络有、闭式混合也有，其能量是同一公式配闭式的
$E_\theta = -\log p_t$（`implicit_roots` 的排序也用它）。上半承载三倍数据
的圆上取 $x = 0.3$，上面的答案得权 0.78。无权的圆给 0.54 而非 0.5，因为
场的随机噪声抽取不对称；两个赔率比是 3.0。朴素 ε 网络的权相等。

**`coverage`**（`coverage.jl`）说答案是否躺在模型见过数据的地方：到最近数
据点的距离、去噪器的重建误差与能量，各作为对留出点的 p 值。关系外的钳仍收
敛、在那里被标志（[[coverage]]）。

**`round_trip`**（F3）对模型本身问同一问题，以数据为单位。它反转查询：硬钳
坐标 $C$ 被释放、其他每个都在答案处钳住，`implicit_infer` 从答案解回去。结
果是 $\lVert z'_C - z_{0,C}\rVert$、钳移动多远。关系上的答案已是反查询的根、
留下；关系外的查询（圆上 $x = 1.3$）的根在被平滑密度的脊上，反查询把 $x$
走回关系上。径向对称密度下两个切片的模式在同一模式圆上，所以闭式环上关系
内答案的距离到场的离散度为止为零，从 $x = 1.3$ 出发是 $1.3 - R'$，
$R' \approx 0.99$ 是被平滑环的模式半径（测试 "round trip: …"）。不收敛到稳
定根的反求解给 `Inf`。

它每答案多花一次求解、不需要数据与参考集，与 `coverage` 不同。它看不见
的：错分支上的答案在关系上、通过（T1）；平滑偏置大于容差时关系上的答案失
败。它也使关系与被钳坐标平行的答案失败（"$y$ given $x$" 的圆顶）：反查询
在那里病态、不回到钳，所以该检查既问成员资格、也问反方向的局部可逆性。
它在校准基准上的效果在 `examples/calibration.md`。

**`ridge_residual`**（F3）只从答案处的场测成员资格，无需进一步求解。关系
是被平滑密度的脊（Genovese et al. 2014；Ozertem & Erdogmus 2011）：横向
场拉回，纵向场在密度沿关系变化处仍可漂移。取 $S$ 为完整 Jacobian
$\partial g/\partial z$（含被钳坐标）的对称部分、$V$ 为其最大 $k$ 个特征值
$\Lambda$ 的特征向量（$k$ 为余维，默认自由坐标数）、$g$ 为场，法向 Newton
步

$$
\delta = V\Lambda^{-1}V^\top g(z)
$$

是一阶的到脊位移，$\lVert\delta\rVert$ 是其以数据为单位的距离。$g$ 的切向
部分被丢弃，这就是与完整得分范数的差别。Gaussian 的场是仿射、带与协方差
共享特征向量的对称 Jacobian，所以该步精确：到穿过根的主轴（余维 1）或根本
身（余维 2）到 $10^{-8}$；权 λ 同样缩放 $g$ 与 $S$、相消（测试 "ridge
residual: …"）。闭式环上 $x = 0$ 与 $x = 0.6$ 的答案在径向法向下距脊
$2\cdot10^{-3}$ 内，从 $x = 1.3$ 的投影距 $1.3 - R'$ 到 0.01，而在 $x =
0$ 的顶点、往返把钳移动约 0.2 的地方脊残差通过。法曲率非正时场不横向拉
回、距离是 `Inf`（环心）。结果还带法向与切向曲率之间的特征间隙：间隙小处
（两分支的交叉、各向同性 blob）法向、因而距离——不被良好确定。

它做不到的：Jacobian 完整形成、每坐标每水平一次导数遍，所以 MNIST 大小的
状态没有无矩阵版（`query_report` 在 `KrylovSolve` 下跳过它）；余维必须已知
或假设；非保守场（训练的 ε 网络）按其 Jacobian 的对称部分判断；且与往返一
样，错分支上的答案通过。它在校准基准上的效果在
`examples/calibration.md`。

还缺的：为校准选的 λ 不总是平衡软证据想要的 λ。

## 6. 代价：自由坐标块与批节点

Jacobian 的每个消费者只需要它的一个块：求解器及其稳定性检查要 $J_{FF}$、
Laplace 协方差要 $J_{FF}$、伴随要 $J_{FF}$ 与 $J_{FC}^\top\lambda$。所以
`prior_jacobian(m, z, ps, st; coords = free)` 只算 $J_{FF}$，`prior_vjp` 不
形成 $J$ 就算 $J^\top\lambda$（因而 $J_{FC}^\top\lambda$）。于是代价随**自
由**坐标数增长、不随维数：

| backend | the block $J_{FF}$, per noise level | $J^\top w$ |
|---|---|---|
| 无（有限差分） | 沿自由坐标 $2\lvert F\rvert$ 次前向 | 从逐节点 Jacobian（慢；仅小 $n$） |
| `GaussianMixtureEps` | 闭式、受限 | 闭式 |
| DifferentiationInterface | $u \mapsto (\sum_b w_b\,\varepsilon(x_b + Pu))_F$、一个 $\mathbb R^{\lvert F\rvert}\to\mathbb R^{\lvert F\rvert}$ 映射的 Jacobian：$\lvert F\rvert$ 次 JVP 或 VJP | 一次输入 VJP |
| 能量网络 | $\sum_b w_b E(x_b + Pu)$ 的 Hessian：$\lvert F\rvert$ 次 Hessian-向量乘积 | 一次 HVP |
| Reactant | $\lvert F\rvert$ 次编译的输入 VJP | 一次编译 VJP |

所有列随 $z$ 一起移动（$x_b = \alpha z + \sigma\varepsilon_b$），所以对一
个噪声水平节点加权和的一次导数覆盖全部。

**批处理。**`batched = true` 时一个噪声水平的节点作为一个矩阵的列过网络，
场、块、VJP 与参数余切都一样：默认节点下 8 次调用代替 64 次。它是选入的，
因为预测器必须在标量时间接受矩阵；闭式混合不行。

**实测**（MLP $802 \to 256 \to 256 \to 794$、64 节点、Zygote、CPU），794 个
坐标中 10 个自由的查询，如 [[MNIST in Both Directions]] 的 MNIST 分类：

| | time |
|---|---|
| 完整 $794\times794$ Jacobian，求解器每次迭代曾算它 | ≈ 26 s（批；非批更慢） |
| $10\times10$ 块，非批 | 0.74 s |
| $10\times10$ 块，批 | 0.04 s |
| 场，非批 / 批 | 3.1 ms / 1.0 ms |

ForwardDiff 下块两边都是 0.04 s：前向模式本就按自由坐标付钱。

**很多自由坐标**（生成图像、钳标签：794 中 784 自由）使块本身成为代价：一
个稠密 $784\times784$ 块 33 s。`KrylovSolve` 下整次 `implicit_infer` 1.1 s
（两次 Newton 迭代）、伴随 0.24 s、十个坐标的 Laplace 边际 0.8 s；一次
Jacobian-向量乘积 3.2 ms、一次向量-Jacobian 乘积 5.7 ms（[[krylov]]
§4）。

## 7. 一次很多查询（`many.jl`）

每列的解把残差存在其坐标的原始类型中。状态向量仍可带 AD 切量。构造器对单
个解用同一规则（`test/runtests.jl`，"ImplicitSolution keeps a primal
residual"）。

`implicit_infer_many(m, Z₀, ρ, ps, st)` 把 `Z₀` 的列作为带同一极性的独立查
询求解。每个查询在 ImplicitSolvers 的 `solve_columns` 里保留自己的 Newton
或下降步、回溯、稳定性测试与停止规则。两个推断入口都调那个驱动器。批式适
配器从活跃自由坐标建全状态并提供场、尺度、Jacobian 块、以及信赖域的效
益。每次迭代，每噪声水平一次调用求值全部未完成查询的场。它们全部的自由坐
标块来自每水平再多一次调用，它把 $\lvert F\rvert$ 个方向作为输入的拷贝并排
堆叠：一般用 JVP、预测器有 AD 后端时用 VJP（行）。块是稠密的，所以适合少
自由坐标——分类的形状。

答案是 `implicit_infer` 的、逐查询：圆上到 $10^{-10}$、迭代数相同；Lux 网
络每个后端、批或不批到 $10^{-6}$（测试）。CPU 上收益小：有限差分下 100 个
查询 1.9 s 对逐个的 2.6 s，网络成本主导。GPU 上这是每查询每迭代 24 ms 与
1.8 ms 的差别（[[energy_network]] §8）。

## 8. 分类：类别答案

`implicit_classify(m, z₀, ρ, ps, st; label, classes)` 释放标签坐标、从每个
类别码（`classes` 的列，如 one-hot 向量）启动求解器、并用
`categorical_answer` 读标签坐标上的 `implicit_mixture` 作为类别。每个根去
它最近的码，一个类的各根的 Laplace 质量相加。离每个码至少两码间最小距离
一半远的根被报告为 `unassigned` 质量，不丢弃也不归一化掉。答案保留它被读出
的混合。查询是矩阵时，`implicit_classify` 在一次 `implicit_infer_many` 中从
全部码解全部查询，还把根的 Jacobian 块与能量批处理。

**实测**，平面上三个类配 one-hot 标签（闭式混合、宽 0.15、
`density_lambda`），对照数据的精确后验 $p(\text{class}\mid x)$：

| $x$ | answer | exact |
|---|---|---|
| 一个类中心 | 1.000 | 1.000 |
| 两类边界上 | 0.500 / 0.500 | 0.500 / 0.500 |
| 边界外 0.02 | 0.713 / 0.287 | 0.744 / 0.256 |
| 外 0.04 | 0.860 / 0.140 | 0.895 / 0.105 |
| 外 0.06 | 0.939 / 0.061 | 0.961 / 0.039 |

处处 0.04 内、比数据略不自信。这是平滑：答案是场的噪声水平处平滑的密度的
后验、比数据的宽。远离每个类的查询（$x = (3, 3)$）仍被确定地回答（类 3、
最近的）。分类继承外推问题，`coverage` 是其标志（[[coverage]]）。

## 9. 条件场：块水平

对带噪声块的预测器（[[predictor]] §6），
`ImplicitDiffusion(pred, nodes; levels)` 按块说它随节点退火（`nothing`）还
是固定在一个水平。`conditional_levels(pred, ρ)` 把每个全钳块保持在
`tmin`：网络在每个节点看到干净的钳、自由坐标上的场是被平滑的条件得分而非
公共水平上的联合得分。节点输入是
$\alpha_k\odot z + \sigma_k\odot\varepsilon_k$，$\alpha$、$\sigma$ 逐坐标。
水平 $t$ 的节点上坐标 $i$ 的权是
$\lambda\,(\sigma_t^2/\alpha_t^2)\,\alpha_i/\sigma_i$：退火块上是
RED-Diff 的 $\lambda\sigma_t/\alpha_t$，选得使能量网络的场仍是

$$
U(z) = \sum_k w_k\Bigl[\lambda\tfrac{\sigma_k^2}{\alpha_k^2}\,E(x_k, \tau_k) - \varepsilon_k^\top(\lambda_\cdot\odot z)\Bigr]
$$

的梯度，`implicit_energy` 返回它。自由坐标上的 Jacobian 块获得因子
$\lambda_i\alpha_j$；VJP 在网络前用 $\lambda$ 缩放余切、网络后用
$\alpha$。没有 `levels` 时每个公式退化为标量版，测试检查每块退火的块预测
器给无块关系。

**它改变什么：对条件化的偏置（T2）。**单位圆（48 个窄分量）上，查询
$y$ given $x$、$[-0.9, 0.9]$ 中 19 个 $x$ 值，稳定答案的半径（精确：1）：

| field levels | joint field（x 也被平滑） | x held clean |
|---|---|---|
| 0.002–0.05 | 0.978 ± 0.008（18/19 稳定） | 0.993 ± 0.011（19/19） |
| 0.05–0.2 | 0.637 ± 0.135（18/19） | 0.775 ± 0.048（19/19） |

把 $x$ 也平滑会把联合答案向内拉；保持钳干净只留下 $y$ 中的平滑。它不消除
偏置，现在偏置只来自自由坐标。测试了：场 = $\nabla U$、Jacobian 对照有限
差分、伴随在钳与混合均值处对照有限差分、批对非批、多查询对单查询、
JLArrays 上的 Lux 能量网络。

## 10. 单根、容差、延拓

标量与批的得分求解器从场的算术选默认容差。它们把
`Tolerance(atol = tol, rtol = tol)` 连同全状态范数作为尺度传给
`solve_columns`。驱动器与 `tol + tol * norm(z)` 比较。Krylov Newton 步用共
享 GMRES 或 MINRES。

在 MNIST 上发现（[[MNIST in Both Directions]] §6；Open Problems I13）：

- **单根出的概率。**分类查询只有一个稳定根时，Laplace 混合给类别概率 0 与
  1。`categorical_answer(mix, classes; temperature = τ, cov_scale = κ)` 改
  为把每个根的 Gaussian 读作关于码的证据：
  $p(k) = \sum_j w_j\,\mathcal N(c_k;\ \mu_j, \kappa\Sigma_j + \tau^2 I)/\sum_l \mathcal N(c_l;\ \mu_j, \kappa\Sigma_j + \tau^2 I)$。
  两码之间的根把质量分给两者。
  `calibrate_temperature(answers, classes, truth)` 在留出答案上以最大似然
  拟合 τ 与 κ（$\log\tau$ 与 $\log\kappa$ 上交替黄金分割）。测试：对按
  $\mathcal N(c_k, 0.7^2 I)$ 抽取的答案它恢复 $\tau = 0.7$、对标准差宽两
  倍的协方差 $\kappa = 1/4$。MNIST 上 Laplace 协方差太宽（κ = 0.45），带
  两参数的概率有 0.009 的校准误差（[[MNIST in Both Directions]] §7）。
  `implicit_classify` 把两者传上。
- **未指派质量作为覆盖标志。**`coverage(ref, z; unassigned)` 返回质量并在
  $p < \alpha$ 或至少一半答案在码之间时置 `flagged`。
- **跟随算术的容差。**`tol` 默认为
  `default_tolerance(m, z, ps)`，对场计算所用类型是
  $\max(10^{-9}, 30\,\epsilon)$：设备上是参数的类型（GPU 的 Float32 给约
  $3.6\cdot10^{-6}$），CPU 上是参数与状态的提升（Float32 权重配 Float64 状
  态在 Float64 中算，所以 $10^{-9}$）。Float32 场的舍入底是相对 10 到 15
  个 $\epsilon$，10 个与 784 个自由坐标都一样（§11）；第一版 $10\,\epsilon$
  坐在它上面、求解恰好停在之上。比场粗的状态决定容差（Q54）。
  `ImplicitProx`、`ProxDM` 与 `prox_infer` 用同一默认；Q54 之前它们是固定
  的 $10^{-9}$，Float32 没有求解能达到。测试：`test/q54_float32.jl`。在
  CUDA 的 `Float32` 上检查过（2026-12-28，`54fee5d603`，RTX 3080，CUDA.jl
  6.6.0，CUDA 运行时 13.5.0，Julia 1.13.1）：带 `ImplicitProx` 与默认容差
  （`tol = nothing`）的 `DiffusionFactor` 消息对带参考的
  `EnergyNetwork`（`:polarity` 与 `:belief`、`:point` / `:gaussian` /
  `:mixture`、单与混合证据、`Float32` 与 `Float64` 信念；14 例，最大差
  $4.6\cdot10^{-6}$）与得分 `MLP`（`AutoZygote`、12 个单证据例，最大差
  $2.2\cdot10^{-4}$）匹配 CPU `Float64`，并为 `Float32` 证据保持
  `Float32` 信念（`104/104` 断言）；`GaussianMixtureEps` 是宿主解析 oracle、
  其 `epsilon` 绕过 `DeviceTransfer`。
- **噪声水平中的延拓。**`implicit_infer(…; continuation = (8, 3))` 先解每
  个节点水平乘 8（封顶 1）、再乘 3、各从上一个答案出发、最后解真正的关
  系。更平滑的场有更少更宽的盆。Newton-or-descent 下它不是通用的解药：圆上
  高水平把两分支平滑成中心在原点的一个 blob，延拓停在它们之间的对称点
  （从 $x = 0.6$、$y = 3$ 出发，朴素求解 5 次迭代找到分支 $y = 0.78$；延
  拓止于 $y = 0.06$、不稳定）。配信赖域（§11）它走出该点到分支上。它适用
  于离每个盆都远、而单一答案可信的起点，如被钳标签配空白图像：MNIST 上
  10 个模式中 3–4 个随它收敛、没有它一个也不，代价五到九倍（[[MNIST in
  Both Directions]] §7）。

## 11. 信赖域求解器

Newton-or-descent 在 $\operatorname{sym}J_{FF}$ 正定时取 Newton 步、其余处沿
残差取固定下降步。离盆远、在非凸区时下降步太短、Newton 步不被取，迭代停
滞。`implicit_infer(…; method = :trust_region)` 是效益函数上的信赖域法
（Nocedal & Wright 2006，第 4 章）：

- **有能量时**，查询能量
  $Q(z) = U(z) + \tfrac12\lVert\rho_F(z_F - z_{0,F})\rVert^2$，其梯度是残
  差、Hessian 是 $\operatorname{sym}J_{FF}$。不定的模型可以沿负曲率走。起点
  已满足根容差时，求解器返回该点并报告其稳定性。
- **无能量时**，$\tfrac12\lVert r_F\rVert^2$ 配 Gauss–Newton 模型
  （Levenberg–Marquardt），可以停在不是根的残差最小处；`converged` 如实
  说。

迭代与二次步住在 ImplicitSolvers（[[descent]]）。VariationalDiffusion 提供
效益选择、`DenseSolve` 的对称自由坐标模型或 `KrylovSolve` 的 Hessian-向量
乘积、以及稳定性检查。驱动器按实际与预测下降的比把半径缩到步范数的四分之
一或翻倍。它用 `_arith_eps` 提供的算术 epsilon 在效益舍入主导时切换到残差
比较、在半径落到精度底以下时停止。

`method = :auto`（默认）对有能量的关系（能量网络、混合、其乘积）用它、其余
用 Newton-or-descent。`implicit_infer_many` 对多查询有同一方法：每个查询保
留自己的半径与接受测试，全部未完成查询及其试验点的残差、Jacobian 块与能
量一起求值。每个查询的答案与迭代数是 `implicit_infer` 的（一个测试，圆上
28 个起点含远的）。

**实测。**圆上（y given x，20 个 $x$、各 8 个起点，至多 50 次迭代）：

| | converged and stable | mean iterations |
|---|---|---|
| Newton-or-descent | 122/160 | 18.3 |
| trust region（稠密或 Krylov，相同） | **160/160** | **6.6** |

MNIST 上，钳标签、784 个自由像素（[[MNIST in Both Directions]] §7，至多
50 次迭代）：

| start | method | converged and stable | median residual | iterations | time per mode |
|---|---|---|---|---|---|
| 空白图像 | Newton-or-descent | 0/10 | 2.9 | 50 | 22 s |
| 空白图像 | trust region | **10/10** | $6\cdot10^{-5}$ | 16 | **6 s** |
| 一个样本 | Newton-or-descent | 0/10 | 16 | 50 | 19 s |
| 一个样本 | trust region | **9/10** | $6\cdot10^{-5}$ | 37 | 6 s |

Newton-or-descent 配噪声水平延拓在每模式 120–220 s 下到达 10 个中的
3–4 个；信赖域既不需要它也不需要那时间。

容易的查询上它多花一点。MNIST 分类（每查询一个起点、批 1000、1000 张调优
图）两种方法每个查询都收敛、精度相同；信赖域每查询 15.7–67.7 ms 对
Newton-or-descent 的 13.1–66.4 ms（多 2–20%，来自每个试验点求值的能量）。
大批容易查询用 `method = :newton` 更快。到达那里需要 §10 的容差修复：求解
先停在残差 $5\cdot10^{-5}$、恰好在一个 $10\,\epsilon$ 的容差之上。

## 12. 一次查询的代价（`cost.jl`）

根查找与扩散分类器（Li et al. 2023）读同一个网络。数它们每查询的网络通
道数、按实测的每列成本加权，预测哪个更便宜：

$$
\text{root finding} \approx S\bigl[(I+1)\,N\,(|F|\,c_d + c_\varepsilon) + (I+1)\,N\,c_E\bigr],\qquad
\text{classifier} \approx K\,M\,c_\varepsilon,
$$

$S$ 个起点、$I$ 次迭代、$N$ 个场节点、$|F|$ 个自由坐标（每节点每个一次输入
导数、为 Jacobian 块）、$K$ 个类、$M$ 次噪声抽取；信赖域在每个试验点加能
量 $c_E$，Newton-or-descent 改为试验残差。
`pass_costs(pred, X, t, ps, st; directions)` 在求解器用的批宽测 $c_\varepsilon$、
$c_E$ 与 $c_d$；`root_cost`、`classifier_cost` 与 `break_even_classes` 求
值公式。

**在 MNIST 上实测**（块模型、图像保持干净、水平 0.05–0.2、16 个节点、
1000 张调优图、RTX 3080）：每列 $c_\varepsilon$ = 2.9 µs、$c_E$ = 1.1 µs、
$c_d$ = 15.1 µs（一次 Hessian-向量乘积，forward over reverse、约五次 ε 求
值）。

| | measured | predicted | accuracy |
|---|---|---|---|
| 根查找，Newton-or-descent（3.0 次迭代） | 15.1 ms | 10.0 ms | 95.0% |
| 根查找，trust region（3.8 次迭代） | 18.5 ms | 11.9 ms | 95.0% |
| 扩散分类器，10 × 32 次抽取 | 3.1 ms | 2.0 ms | 93.9% |
| 扩散分类器，10 × 128 | 10.7 ms | 8.1 ms | 94.2% |
| 扩散分类器，10 × 256 | 21.5 ms | 16.2 ms | 93.7% |

预测低 1.3 到 1.6 倍：宿主侧工作（组装节点输入、传输、查询离开批时的窄调
用）没算。两种方法都差不多，所以**比值**在 10% 内是对的（Newton 32 次抽取
预测 5.0 对实测 4.9，信赖域 6.0 对 6.0），而比值决定用哪个。

**这说明什么。**
- one-hot 标签下 $|F| = K$：根查找的成本随类别与分类器一样快地增长、常数
  更大（每类 $N(I+1)\,c_d$ 对 $M\,c_\varepsilon$）。它从不更便宜；这里
  32 次抽取时贵 5–6 倍。
- 固定维 $d$ 的标签码（嵌入而非 one-hot）下，根查找的成本固定、分类器的随
  $K$ 增长。以这些单位（分类器宽批调用、每 ε 2.9 µs；如上按 100 一块实测
  则两倍）它在 $K^\ast \approx 10d + 4$ 个类之上更便宜（Newton-or-descent；
  信赖域 $12d + 3$）：4 维码约 45 个类、10 维约 110。
- 分类器的精度不随抽取数增长（32 到 256 为 93.7–94.2%），比根查找低一
  点。精度要紧处，比较根本不在等精度上。
- 导数遍主导：$|F|\,c_d$ 约是 $c_\varepsilon$ 的 50 倍。节点减半成本减
  半；容易查询上 Newton-or-descent 比信赖域便宜；更便宜的 Jacobian 块
  （Krylov 少方向、或反向模式的 Hessian）是根查找收益最大的地方。

相关：[[analytic]]、[[reddiff]]、[[factor]]、[[energy_network]]、[[krylov]]、[[sampler]]、[[Deterministic Relaxation]]、[[Inference Signatures]]、[[The Implicit Diffusion Factor as a Statistical Game]]

## 拉回中的奇异 Jacobian；非保守的 Laplace（2026-11-04，LP-023）

- 稠密 `implicit_pullback` 求解拒绝对工作精度奇异的自由块 Jacobian
  （$\mathrm{cond}_1 \cdot \varepsilon \ge 10^{-2}$，在宿主拷贝上；AD 数类型跳
  过）。折叠或分支点处隐函数定理不适用，求解曾返回 Inf/NaN。一篇评审提议
  的 Tikhonov 阻尼会静默返回另一个问题的梯度。求解在条件数检查之后用
  `ImplicitSolvers.adjoint_solve`。Krylov 路径把转置 Jacobian 作用传给共享
  GMRES 或 MINRES、提前停下时警告。
- 非梯度场（不是能量网络的噪声预测器）的 `implicit_laplace` 返回
  $\operatorname{sym} J_{FF}$ 的逆，那是局部曲率度量、不是后验协方差；文
  档串说明且 $\lVert J - J^\top \rVert > 2 \cdot 10^{-6} \lVert J \rVert$
  时发警告。

测试：`test/review_singular.jl`（一个桩关系提供 Jacobian）。

## 查询驱动器中的装箱变量（Q25，2026-11-29）

对被多次赋值的变量捕获的闭包把它装进 `Core.Box`：每次读是动态派发加分
配，JET 在那里停止推断。`implicit_infer` 有三个：`st`（被延拓循环与
Newton 残差重赋）、`z`（延拓分支中赋值、其下又赋）以及经它们的列驱动器
返回的一切。现在 `implicit_infer` 只检查参数并跑延拓；每个阶段是
`_implicit_solve`，其中每个被捕获变量只赋一次。Newton 残差更新状态，所以
状态住在 `Ref`（`_state_cell`）里：当
`Base.promote_op(implicit_residual, …)` 说残差以该类型返回时用状态类型，
否则 `Ref{Any}`，它像箱子那样保留关系返回的任何状态。仅有类型的 `Ref` 是
错的：调用间改状态类型的关系（Float64 之后的 Float32 缓存）被转换状态或
得 `InexactError`（Mistral 的评审，LP-109；`test/q25_state_type.jl`）。同
类箱子也从 `implicit_roots` 与 `implicit_mixture`
（`answers.jl`：`_distinct_roots`、`_root_energies`、`_roots_mixture`）、
`coverage_reference`（`idx` 与 `C` 只赋一次）、`implicit_infer_many`（
Newton 系统的局部 Jacobian 是信赖域捕获的 `J`、所以两者被装箱）以及
`blockranges` 与 `_prior_ranges`（`factor.jl`：区间来自块尺寸的
`cumsum`、无运行偏移）中移除。`_coarsest_type` 对参数树折叠而非收集进向
量。

全部与旧代码逐位相同：42 个结果（稠密与 Krylov、Newton 与信赖域、带与不带
延拓、多查询、根、混合、分类、覆盖参考、区间；Float64 与 Float32）前后比
较，Mistral 的探针（`blockranges`、`_prior_ranges`、`_coarsest_type`、
`implicit_infer`、answers）无差异；会话的脚本随评审保留。一个刻意的差异：
无校准点的 `coverage_reference`（`ncal = 0`、或空 `data` 或空
`calibration`）曾因空 `Vector{Any}` 抛 `MethodError`、现在本会返回空参考；
它抛 `ArgumentError`。

JET 报告（`test/jet.jl`，Julia 1.13.1 与 1.12.7）：`default_tolerance`
6 → 0、`implicit_infer` 19 → 1、`implicit_infer_many` 16（Float32 22）→ 1、
`implicit_roots` 9 → 3、`implicit_mixture` 19 → 4、`query_report` 40 →
20、`blockranges`、`precision_vector`、`assemble_state` 与
`coverage_reference` 5、6、10、15 → 0、`implicit_solution` 30 → 1、
`factor_message` 60 → 21、`implicit_factor_pullback` 38 → 3、`round_trip`
24 → 1、`implicit_classify` 23 → 6。箱子消失后，JET 看得进 Krylov 路径的列
驱动器，它从 20 → 21（Float32 29）：Krylov 信赖域模型被抽象推断
（`ImplicitSolvers/descent.jl` 184–293）。几乎每个查询上剩下的一个报告是从
驱动器报告构建的解——报告是 `Vector{SolverReport}`（抽象元素类型；使其具
体会改 ImplicitSolvers 的接口、未做）。

运行时间（Q13 的基准，`benchmark/compare.jl --base HEAD --packages
VariationalDiffusion --interleave`，2026-11-29，一台机器，两次运行取快
的）：`relation/implicit_infer` 611 → 579 µs、11 483 → 11 255 次分配，
`relation/implicit_infer_many` 654 → 619 µs，`relation/zygote_gradient`
1 259 → 1 216 µs；约 5%，来自几十次迭代的查询。

## LP-114 模型状态

残差与效益求值即便在试验点也推进关系状态。Jacobian 与无矩阵导数求值把状
态保持在求解器所给的值。求解返回最后更新的状态。

伴随缓冲用解与种子的提升，包括每个坐标都被硬钳时。

ChainRules 拉回对目标、有限精度与模型参数求导解。关系、模型状态与求解器
选项固定。

伴随缓冲用被解出的余切、解、目标、精度与进入种子的提升类型。更宽的精度算
术与 ForwardDiff 精度切量因此能穿过求解与写回。
